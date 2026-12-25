#include <ecc_placeopt/ops/buffer_insertion/virtual_cell_density.h>

#include <torch/cuda.h>
#include <cmath>
#include <iostream>

using namespace ecc_placeopt::ops;

namespace {
void same(const torch::Tensor& actual, const torch::Tensor& expected, double tolerance) {
  TORCH_CHECK(actual.sizes() == expected.sizes() && torch::allclose(actual, expected, tolerance, tolerance),
              "virtual density mismatch: ", actual, " expected ", expected);
}
void check(torch::ScalarType dtype, torch::Device device) {
  auto options = torch::TensorOptions().dtype(dtype).device(device);
  const double tolerance = dtype == torch::kFloat32 ? 1e-5 : 1e-10;
  auto counts = torch::tensor({1., 0., 2.}, options.requires_grad(true));
  auto parent = torch::tensor({2, 0, 1}, torch::kLong), child = torch::tensor({0, 2, 3}, torch::kLong);
  auto ex = torch::tensor({1., 7., 5., 9.}, options.requires_grad(true));
  auto ey = torch::tensor({2., 6., 4., 8.}, options.requires_grad(true));
  auto sizes = torch::tensor({2., 2., 1., 1., 1.}, options);
  auto pos = torch::tensor({1., 5., 8., 0., 2., 1., 6., 8., 0., 3.}, options.requires_grad(true));
  auto bins = (torch::arange(8, options) + .5) * 1.25;
  auto target = torch::tensor({.6}, options);
  int builds = 0;
  auto factory = [&](const VirtualDensityLayout& layout) {
    ++builds;
    return std::make_shared<ElectricPotential>(layout.size_x, layout.size_y, bins, bins, target,
        0., 0., 10., 10., 1.25, 1.25, layout.num_movable, 1, 1, 0, 1,
        layout.sorted_node_map, layout.movable_macro_mask, 1, 3.0);
  };
  VirtualCellDensity view(counts, parent, child, sizes, sizes.clone(), torch::zeros({2}, torch::kBool),
                           2, 2, 1, .8, 1.2, factory);
  TORCH_CHECK(view.active(pos));
  TORCH_CHECK(std::abs(view.area(pos) - 3 * .8 * 1.2) < 1e-12);
  TORCH_CHECK(view.metadata["active_virtual_cell_count"] == 3 && view.metadata["active_segment_count"] == 2);
  // Warm-up must not cache a detached geometry/gradient graph.
  {
    torch::NoGradGuard guard;
    view.forward(pos, ex, ey);
  }
  auto energy = view.forward(pos, ex, ey);
  auto overflow = view.overflow(pos, ex, ey);
  TORCH_CHECK(builds == 1 && overflow.first.sizes() == torch::IntArrayRef({1}));
  auto gradients = torch::autograd::grad({energy}, {pos, ex, ey, counts}, {}, false, false, true);
  TORCH_CHECK(!gradients[3].defined(), "density must not differentiate through integer count selection");

  // Independent physical layout: two original movable nodes, three repeaters,
  // two fixed nodes (including a terminal-NI), then the original filler.
  // The repeater centers are the midpoint and thirds of the selected edges.
  auto combined = torch::tensor({1., 5., 2.6, 7. + 2./3. - .4, 7. + 4./3. - .4, 8., 0., 2.,
                                 1., 6., 2.4, 6. + 2./3. - .6, 6. + 4./3. - .6, 8., 0., 3.}, options.requires_grad(true));
  VirtualDensityLayout layout;
  layout.size_x = torch::tensor({2.,2.,.8,.8,.8,1.,1.,1.}, options);
  layout.size_y = torch::tensor({2.,2.,1.2,1.2,1.2,1.,1.,1.}, options);
  layout.num_movable = 5;
  layout.sorted_node_map = torch::argsort(layout.size_x.slice(0, 0, 5)).to(torch::kInt32);
  layout.movable_macro_mask = torch::zeros({5}, options.dtype(torch::kBool));
  auto reference = factory(layout);
  auto reference_energy = reference->forward(combined);
  same(energy, reference_energy, tolerance);
  auto expected_overflow = reference->overflow(combined);
  same(overflow.first, expected_overflow.first.reshape({1}), tolerance);
  auto field = torch::autograd::grad({reference_energy}, {combined})[0];
  auto physical_ids = torch::tensor({0,1,5,6,7,8,9,13,14,15}, torch::kLong);
  same(gradients[0], field.index_select(0, physical_ids.to(device)), tolerance);
  auto gx = torch::zeros({4}, options), gy = torch::zeros({4}, options);
  gx[0] = field[2] * .5; gx[2] = field[2] * .5;
  gy[0] = field[10] * .5; gy[2] = field[10] * .5;
  gx[1] = field[3] * (2./3.) + field[4] / 3.;
  gx[3] = field[3] / 3. + field[4] * (2./3.);
  gy[1] = field[11] * (2./3.) + field[12] / 3.;
  gy[3] = field[11] / 3. + field[12] * (2./3.);
  same(gradients[1], gx, tolerance); same(gradients[2], gy, tolerance);
  TORCH_CHECK(gradients[1].abs().sum().item<double>() > 0, "virtual endpoints need a GP density force");

  // Count mutation must invalidate only the layout; moving endpoints must
  // rebuild the geometry graph while reusing the density operator.
  {
    torch::NoGradGuard guard;
    counts.copy_(torch::tensor({2.,0.,1.}, options));
    ex.add_(.1);
  }
  view.forward(pos, ex, ey);
  TORCH_CHECK(builds == 3);  // original, independent reference, updated layout
  view.forward(pos, ex, ey);
  TORCH_CHECK(builds == 3);
  view.reset();
  view.forward(pos, ex, ey);
  TORCH_CHECK(builds == 4);
  {
    torch::NoGradGuard guard;
    counts.zero_();
  }
  TORCH_CHECK(!view.active(pos) && view.metadata["active_virtual_cell_count"] == 0);
  TORCH_CHECK(view.area(pos) == 0.0);
}
}  // namespace

int main(int argc, char** argv) {
  const bool cuda = argc == 2 && std::string(argv[1]) == "--cuda";
  if (cuda && !torch::cuda::is_available()) return 77;
  const torch::Device device(cuda ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU));
  try {
    torch::set_num_threads(2);
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) check(dtype, device);
    std::cout << "Virtual density values, endpoint VJP and count/layout lifecycle passed on " << device << "\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
