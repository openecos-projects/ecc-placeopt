#include <ecc_placeopt/ops/macro_exclusion/macro_exclusion_field.h>
#include <ecc_placeopt/ops/macro_exclusion/row_gap_blockage.h>

#include <cmath>
#include <iostream>
#include <vector>

namespace {
using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

void near(double got, double want, double tol = 1e-4) {
  TORCH_CHECK(std::abs(got - want) <= tol, "expected ", want, ", got ", got,
              " (diff=", std::abs(got - want), ")");
}

void check_row_gap_boxes() {
  // 4 rows spanning [0, 100] x [0, 40], site_width=1, row_height=10:
  // rows 0, 1: [20, 100] (left gap of 20 sites)
  // rows 2, 3: [0, 80]   (right gap of 20 sites)
  std::vector<float> rows = {
      20.f, 0.f, 100.f, 10.f,
      20.f, 10.f, 100.f, 20.f,
      0.f, 20.f, 80.f, 30.f,
      0.f, 30.f, 80.f, 40.f,
  };
  auto boxes = row_gap_boxes(rows, 0.0, 0.0, 100.0, 40.0, 1.0, 10.0);
  TORCH_CHECK(boxes.size() == 2, "expected 2 merged row-gap boxes, got ", boxes.size());
  near(boxes[0].xl, -0.25, 1e-9);
  near(boxes[0].yl, 2.5, 1e-9);
  near(boxes[0].xh, 19.75, 1e-9);
  near(boxes[0].yh, 17.5, 1e-9);
  near(boxes[1].xl, 80.25, 1e-9);
  near(boxes[1].yl, 22.5, 1e-9);
  near(boxes[1].xh, 100.25, 1e-9);
  near(boxes[1].yh, 37.5, 1e-9);

  // Full rectangular rows -> empty (zero-cost no-op)
  std::vector<float> full_rows = {
      0.f, 0.f, 100.f, 10.f,
      0.f, 10.f, 100.f, 20.f,
  };
  auto empty_boxes = row_gap_boxes(full_rows, 0.0, 0.0, 100.0, 20.0, 1.0, 10.0);
  TORCH_CHECK(empty_boxes.empty(), "full rectangular rows must yield zero row-gap boxes");
}

void check_exact_edt_2d() {
  // 11x11 grid with single obstacle pixel at center (5, 5), h_g = 2.0
  const int64_t ny = 11, nx = 11;
  std::vector<uint8_t> mask(static_cast<size_t>(ny * nx), 0);
  mask[static_cast<size_t>(5 * nx + 5)] = 1;
  const auto s = exact_signed_distance_2d(mask, ny, nx, 2.0);
  // Inside (5,5): d_in=1 pixel => 2.0 - 1.0 = +1.0
  near(s[static_cast<size_t>(5 * nx + 5)], 1.0, 1e-9);
  // Adjacent (5,6): d_out=1 pixel => -(2.0 - 1.0) = -1.0
  near(s[static_cast<size_t>(5 * nx + 6)], -1.0, 1e-9);
  // Corner (2,1): dx=4, dy=3 => dist=5 pixels => -(10.0 - 1.0) = -9.0
  near(s[static_cast<size_t>(2 * nx + 1)], -9.0, 1e-9);
}

void check_macro_field_and_autograd(const torch::Device& device) {
  const auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

  // Macro-free no-op check
  auto empty_sx = torch::ones({2}, f32_opts);
  auto empty_sy = torch::ones({2}, f32_opts);
  MacroExclusionField noop({}, 0.0, 0.0, 100.0, 100.0, 2.0, 2, 2, empty_sx, empty_sy, device);
  TORCH_CHECK(!noop.has_obstacles(), "macro-free design must set has_obstacles=false");
  auto pos_noop = torch::tensor({10.0, 50.0, 10.0, 50.0}, opts);
  near(noop.objective(pos_noop, 0.05, 500, 100, 1.0).item<double>(), 0.0, 1e-12);

  // Single 20x20 macro centered at [40, 60] x [40, 60] inside [0, 100] x [0, 100], row_height = 2.0
  std::vector<RowGapBox> boxes = {{40.0, 40.0, 60.0, 60.0}};
  auto mov_sx = torch::full({4}, 2.0f, f32_opts);
  auto mov_sy = torch::full({4}, 2.0f, f32_opts);
  MacroExclusionField field(boxes, 0.0, 0.0, 100.0, 100.0, 2.0, /*num_nodes=*/4, /*num_movable=*/4,
                            mov_sx, mov_sy, device);
  TORCH_CHECK(field.has_obstacles() && field.psi_max() > 5.0,
              "tent_rim field must build positive interior potential (psi_max=", field.psi_max(), ")");

  // 4 test movable cells:
  //   0: near right flank inside macro (center at 56, 50) -> outward gradient points +x (so dPsi/dx < 0)
  //   1: near top-left corner inside macro (center at 44, 56) -> dPsi/dx > 0, dPsi/dy < 0
  //   2: far outside macro (center at 10, 10) -> exact 0 potential & 0 gradient!
  //   3: inside macro collar (center at 50, 39) -> dPsi/dy > 0 (pushes down -y!)
  auto pos = torch::tensor({55.0, 43.0, 9.0, 49.0,
                            49.0, 55.0, 9.0, 38.0}, opts).requires_grad_(true);
  auto active_idx = torch::tensor({0, 1, 2, 3}, torch::TensorOptions().dtype(torch::kLong).device(device));
  auto weights = torch::tensor({1.5, 2.0, 1.0, 1.2}, opts);

  auto obj = field.eval_weighted_objective(pos, active_idx, weights);
  auto grad = torch::autograd::grad({obj}, {pos})[0];

  // Finite-difference gradient parity check (double precision!)
  const double eps = 1.0e-5;
  auto grad_cpu = grad.detach().to(torch::kCPU);
  const double* gp = grad_cpu.data_ptr<double>();
  for (int64_t i = 0; i < 8; ++i) {
    auto p_plus = pos.detach().clone();
    auto p_minus = pos.detach().clone();
    p_plus[i] = p_plus[i] + eps;
    p_minus[i] = p_minus[i] - eps;
    const double f_plus = field.eval_weighted_objective(p_plus, active_idx, weights).item<double>();
    const double f_minus = field.eval_weighted_objective(p_minus, active_idx, weights).item<double>();
    const double fd = (f_plus - f_minus) / (2.0 * eps);
    near(gp[i], fd, 1.0e-4);
  }

  // Direction sanity:
  // Cell 0 (x=56, y=50): closer to right wall x=60 => descending Psi moves +x => dPsi/dx < 0
  TORCH_CHECK(gp[0] < -0.5, "right-flank cell must be pushed outward (+x), got dPsi/dx=", gp[0]);
  // Cell 1 (x=44, y=56): closer to left wall x=40 & top wall y=60 => dPsi/dx > 0, dPsi/dy < 0
  TORCH_CHECK(gp[1] > 0.3 && gp[4 + 1] < -0.3,
              "top-left cell must be pushed toward top-left corner, got (", gp[1], ", ", gp[5], ")");
  // Cell 2 (x=10, y=10): far outside => exact zero
  near(gp[2], 0.0, 1e-12);
  near(gp[4 + 2], 0.0, 1e-12);

  // K5a schedule beta ramp checks
  near(field.compute_beta(0.25, 500, 100), 0.0, 1e-12);   // ov >= 0.20 => 0
  near(field.compute_beta(0.05, 150, 100), 0.0, 1e-12);   // iter <= first + 110 => 0
  near(field.compute_beta(0.05, 300, 100), 1.10, 1e-12);  // ov <= 0.085 & past ramp => beta_max

  // CPU-vs-CUDA exact numerical parity when running on CUDA
  if (device.is_cuda()) {
    MacroExclusionField field_cpu(boxes, 0.0, 0.0, 100.0, 100.0, 2.0, 4, 4,
                                  mov_sx.cpu(), mov_sy.cpu(), torch::Device(torch::kCPU));
    auto pos_cpu = pos.detach().cpu().requires_grad_(true);
    auto obj_cpu = field_cpu.eval_weighted_objective(pos_cpu, active_idx.cpu(), weights.cpu());
    auto g_cpu_ref = torch::autograd::grad({obj_cpu}, {pos_cpu})[0];
    near(obj.item<double>(), obj_cpu.item<double>(), 1.0e-3);
    TORCH_CHECK(torch::allclose(grad_cpu, g_cpu_ref, 1e-3, 1e-3),
                "CUDA vs CPU cubic B-spline macro exclusion parity mismatch");
  }
}

}  // namespace

int main(int argc, char**) {
  try {
    if (argc > 1 && !torch::cuda::is_available()) return 77;
    torch::set_num_threads(2);
    const auto device = argc > 1 ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    check_row_gap_boxes();
    check_exact_edt_2d();
    check_macro_field_and_autograd(device);
    std::cout << (argc > 1 ? "CUDA_MACRO_EXCLUSION_PASSED\n" : "CPU_MACRO_EXCLUSION_PASSED\n");
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
