#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/hpwl/hpwl.h>
#include <ecc_placeopt/ops/weighted_average_wirelength/weighted_average_wirelength.h>
#include <ecc_placeopt/ops/logsumexp_wirelength/logsumexp_wirelength.h>
#include <ecc_placeopt/ops/dct/dct2_fft2.h>
#include <ecc_placeopt/ops/draw_place/draw_place.h>
#include <ecc_placeopt/ops/electric_potential/electric_potential.h>
#include <torch/cuda.h>
#include <filesystem>
#include <iostream>

using namespace ecc_placeopt::ops;

namespace {
void close(const torch::Tensor& cpu, const torch::Tensor& gpu, double tolerance, const char* name) {
  TORCH_CHECK(gpu.is_cuda(), name, " did not execute on CUDA");
  TORCH_CHECK(torch::isfinite(gpu).all().item<bool>(), name, " is not finite");
  TORCH_CHECK(torch::allclose(cpu, gpu.cpu(), tolerance, tolerance), name, " CPU/CUDA mismatch: ", cpu, " / ", gpu.cpu());
}

std::pair<torch::Tensor, torch::Tensor> wire(torch::ScalarType dtype, torch::Device device, bool lse) {
  auto f = torch::TensorOptions().dtype(dtype).device(device);
  auto i = torch::TensorOptions().dtype(torch::kInt).device(device);
  auto pos = torch::tensor({1., 4., 7., 1., 5., 2.}, f).requires_grad_(true);
  auto pin_node = torch::tensor({0, 1, 1, 2}, i);
  PinPos pin(torch::tensor({0., .2, .4, .1}, f), torch::tensor({.1, .3, .2, 0.}, f),
             pin_node, torch::tensor({0, 1, 2, 3}, i), torch::tensor({0, 1, 3, 4}, i), 3);
  auto pins = pin.forward(pos);
  auto flat = torch::tensor({0, 1, 2, 3}, i), starts = torch::tensor({0, 2, 4}, i);
  auto pin_net = torch::tensor({0, 0, 1, 1}, i);
  auto weights = torch::tensor({1., 2.}, f);
  auto nets = torch::ones({2}, f.dtype(torch::kUInt8));
  auto masked = torch::zeros({4}, f.dtype(torch::kBool));
  auto gamma = torch::tensor({1.2}, f);
  torch::Tensor value;
  if (lse) value = LogSumExpWirelength(flat, starts, pin_net, weights, nets, masked, gamma, "merged").forward(pins);
  else value = WeightedAverageWirelength(flat, starts, pin_net, weights, nets, masked, gamma, "merged").forward(pins);
  auto hpwl = HPWL(flat, starts, pin_net, weights, nets).forward(pins);
  TORCH_CHECK(hpwl.device() == device && hpwl.item<double>() > 0., "HPWL device/value");
  value.backward();
  TORCH_CHECK(pos.grad().abs().sum().item<double>() > 0., "wirelength gradient vanished");
  return {value.detach(), pos.grad()};
}

std::pair<torch::Tensor, torch::Tensor> density(torch::ScalarType dtype, torch::Device device) {
  auto f = torch::TensorOptions().dtype(dtype).device(device);
  auto sx = torch::tensor({1.3, 1.7}, f), sy = torch::tensor({1.4, 1.2}, f);
  auto centers = torch::arange(8, f) + .5;
  auto pos = torch::tensor({1.2, 4.3, 1.5, 4.1}, f).requires_grad_(true);
  ElectricPotential potential(sx, sy, centers, centers, torch::tensor({.7}, f),
      0, 0, 8, 8, 1, 1, 2, 0, 0, 0, 1,
      torch::tensor({0, 1}, f.dtype(torch::kInt)));
  auto value = potential.forward(pos);
  value.backward();
  TORCH_CHECK(pos.grad().abs().sum().item<double>() > 0., "electric-force gradient vanished");
  return {value.detach(), pos.grad()};
}
}

int main() {
  if (!torch::cuda::is_available()) return 77;
  try {
    torch::set_num_threads(2);
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
      const double tol = dtype == torch::kFloat64 ? 1e-8 : 2e-4;
      for (bool lse : {false, true}) {
        auto a = wire(dtype, torch::kCPU, lse), b = wire(dtype, torch::Device(torch::kCUDA, 0), lse);
        close(a.first, b.first, tol, "wirelength"); close(a.second, b.second, tol, "position gradient");
      }
      auto a = density(dtype, torch::kCPU), b = density(dtype, torch::Device(torch::kCUDA, 0));
      close(a.first, b.first, tol, "density energy"); close(a.second, b.second, tol, "electric force");
      dct::DCT2 transform;
      auto x = torch::arange(64, torch::TensorOptions().dtype(dtype)).reshape({8, 8}) / 64;
      auto expected = transform.forward(x).clone();
      auto actual = transform.forward(x.cuda()).clone();
      close(expected, actual, tol, "DCT device switch");
      TORCH_CHECK(torch::allclose(expected, transform.forward(x), tol, tol), "DCT CPU restore");
      {
        ecc_placeopt::FloorplanInfo fp{0., 0., 8., 8., 1., 1., 1.};
        auto gpu = torch::Device(torch::kCUDA, 0);
        auto fg = torch::TensorOptions().dtype(dtype).device(gpu);
        auto ig = torch::TensorOptions().dtype(torch::kInt).device(gpu);
        auto sx = torch::tensor({1., 1., 1.}, fg), sy = torch::tensor({1., 1., 1.}, fg);
        auto pin_ox = torch::tensor({.1, .2, .3, .1}, fg), pin_oy = torch::tensor({.1, .2, .1, .3}, fg);
        auto pin_node = torch::tensor({0, 1, 1, 2}, ig);
        auto pos_cuda = torch::tensor({1., 3., 5., 1., 4., 2.}, fg);
        DrawPlace draw(sx, sy, pin_ox, pin_oy, pin_node, fp, 1., 1., 2, 0);
        auto png = std::filesystem::temp_directory_path() / "ecc_placeopt_cuda_draw_place.png";
        std::filesystem::remove(png);
        const bool ok = draw.forward(pos_cuda, png.string());
        TORCH_CHECK(ok && std::filesystem::exists(png) && std::filesystem::file_size(png) > 0,
                    "CUDA DrawPlace failed");
        std::filesystem::remove(png);
      }
    }
    std::cout << "CUDA placement values and nonzero gradients passed for float32/float64\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
