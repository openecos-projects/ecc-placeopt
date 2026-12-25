// Behavioral cases from test_steiner_topo_wrapper.py and test_frozen_nets.py.
// Real FLUTE trees replace the Python monkeypatch fixtures.

#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#if ECC_PLACEOPT_HAS_CUDA
#include <torch/cuda.h>
#endif

#include <iostream>
#include <stdexcept>

namespace {

template <typename F>
void expect_error(F action, const char* message) {
  try {
    action();
  } catch (const std::exception& e) {
    TORCH_CHECK(std::string(e.what()).find(message) != std::string::npos, e.what());
    return;
  }
  TORCH_CHECK(false, "expected: ", message);
}

void check_retained_tree(torch::ScalarType dtype, bool deterministic) {
  using ecc_placeopt::ops::SteinerTopo;
  SteinerTopo topo(torch::arange(6, torch::kInt), torch::tensor({0, 3, 6}, torch::kInt),
                    std::nullopt, "FLUTE", deterministic);
  auto pos = torch::tensor({0., 1., 2., 10., 11., 12., 0., 0., 0., 0., 2., 0.}, dtype);
  expect_error([&] { topo.freeze_topology(); }, "uninitialized topology");
  topo.rebuild_tree(pos);
  TORCH_CHECK(torch::equal(topo.net_steiner_start, torch::tensor({6, 6, 7}, torch::kInt)));
  auto old_vertices = topo.net_flat_topo_sort.slice(0, 3).clone();
  auto old_parents = topo.pin_fa.index({old_vertices.to(torch::kLong)}).clone();
  auto old_relate_x = topo.pin_relate_x.index({old_vertices.to(torch::kLong)}).clone();
  auto old_relate_y = topo.pin_relate_y.index({old_vertices.to(torch::kLong)}).clone();
  TORCH_CHECK(topo.freeze_topology() == 1 && topo.freeze_topology() == 1);
  expect_error([&] { topo.rebuild_tree(pos); }, "topology is frozen");
  topo.topology_generation = 2;
  expect_error([&] { topo(pos); }, "frozen topology generation changed");
  topo.topology_generation = 1;
  TORCH_CHECK(topo.unfreeze_topology() == 1 && !topo.topology_frozen());
  topo.freeze_nets({1, 1});
  pos[7] = 3.;
  pos[10] = 0.;
  pos[4] += 0.25;
  topo.rebuild_tree(pos);
  TORCH_CHECK(torch::equal(topo.net_steiner_start, torch::tensor({6, 7, 8}, torch::kInt)));
  TORCH_CHECK(torch::equal(topo.frozen_nets.vertex_map, torch::tensor({0, 1, 2, 3, 4, 5, 7}, torch::kInt)));
  auto mapped = topo.frozen_nets.remap(old_vertices);
  TORCH_CHECK(torch::equal(topo.net_flat_topo_sort.slice(0, 4), mapped));
  auto nonroot = old_parents >= 0;
  auto expected_parents = old_parents.clone();
  expected_parents.index_put_({nonroot}, topo.frozen_nets.remap(old_parents.index({nonroot})));
  TORCH_CHECK(torch::equal(topo.pin_fa.index({mapped.to(torch::kLong)}), expected_parents));

  pos.requires_grad_(true);
  auto [x, y] = topo(pos);
  TORCH_CHECK(torch::equal(x.index({mapped.to(torch::kLong)}), pos.index({old_relate_x.to(torch::kLong)})));
  TORCH_CHECK(torch::equal(y.index({mapped.to(torch::kLong)}), pos.index({6 + old_relate_y.to(torch::kLong)})));
  auto child = mapped[-1].to(torch::kLong);
  auto parent = topo.pin_fa.index({child}).to(torch::kLong);
  auto energy = (0.5 * (x.index({parent}) + x.index({child}))).square();
  auto grad = torch::autograd::grad({energy}, {pos})[0];
  auto expected = torch::zeros_like(pos);
  auto force = 0.5 * (x.index({parent}) + x.index({child}));
  expected.index_put_({topo.pin_relate_x.index({parent}).to(torch::kLong)}, force, true);
  expected.index_put_({topo.pin_relate_x.index({child}).to(torch::kLong)}, force, true);
  TORCH_CHECK(torch::equal(grad, expected));
  topo.rebuild_tree(pos.detach());
  TORCH_CHECK(torch::equal(topo.frozen_nets.remap(mapped), mapped));

  // A corrupt retained tree must fail before changing the published cache.
  const auto generation = topo.topology_generation;
  auto parents = topo.pin_fa;
  topo.pin_fa[4] = 0;
  expect_error([&] { topo.rebuild_tree(pos.detach()); }, "another net");
  TORCH_CHECK(topo.topology_generation == generation && topo.pin_fa.is_same(parents));
}

void check_witness_repair(torch::ScalarType dtype) {
  ecc_placeopt::ops::SteinerTopo topo(torch::arange(6, torch::kInt), torch::tensor({0, 3, 6}, torch::kInt),
                                      std::nullopt, "FLUTE", true);
  auto pos = torch::tensor({0., 1., 2., 10., 11., 12., 0., 3., 0., 0., 2., 0.}, dtype);
  topo.rebuild_tree(pos);
  TORCH_CHECK(torch::equal(topo.net_steiner_start, torch::tensor({6, 7, 8}, torch::kInt)));
  auto cache = topo.cache();
  cache[2] = cache[2].clone();
  cache[3] = cache[3].clone();
  cache[2][0] = -1;  // A physical pin falls back to its own identity.
  cache[2][6] = 7;   // A chain resolves against the original, unmodified values.
  cache[2][7] = 3;
  cache[3][6] = 6;   // A cycle selects a witness by axis, other axis, then pin ID.
  cache[3][7] = -1;
  topo.update_cache(cache);
  TORCH_CHECK(torch::equal(topo.pin_relate_x, torch::tensor({0, 1, 2, 3, 4, 5, 3, 3}, torch::kInt)));
  TORCH_CHECK(torch::equal(topo.pin_relate_y, torch::tensor({0, 1, 2, 3, 4, 5, 0, 3}, torch::kInt)));
}

void check_ignored_nets(torch::ScalarType dtype, bool deterministic) {
  ecc_placeopt::ops::SteinerTopo topo(
      torch::arange(6, torch::kInt),
      torch::tensor({0, 3, 6}, torch::kInt),
      std::nullopt,
      "FLUTE",
      deterministic,
      false,
      {0});
  auto pos = torch::tensor({0., 1., 2., 10., 11., 12., 0., 3., 0., 0., 2., 0.}, dtype);
  topo.rebuild_tree(pos);
  // Net 0 is ignored (clock net): 0 Steiner points, pin_fa == -1, self witness.
  // Net 1 still builds its normal 1-Steiner-point FLUTE tree.
  TORCH_CHECK(torch::equal(topo.net_steiner_start, torch::tensor({6, 6, 7}, torch::kInt)));
  TORCH_CHECK(torch::equal(topo.pin_fa.slice(0, 0, 3), torch::tensor({-1, -1, -1}, torch::kInt)));
  TORCH_CHECK(torch::equal(topo.pin_relate_x.slice(0, 0, 3), torch::tensor({0, 1, 2}, torch::kInt)));
  TORCH_CHECK(torch::equal(topo.pin_relate_y.slice(0, 0, 3), torch::tensor({0, 1, 2}, torch::kInt)));
  auto [x, y] = topo(pos);
  TORCH_CHECK(x.numel() == 7 && y.numel() == 7);
}

#if ECC_PLACEOPT_HAS_CUDA
void check_cuda_frozen_forward(torch::ScalarType dtype, bool deterministic) {
  if (!torch::cuda::is_available()) return;
  ecc_placeopt::ops::SteinerTopo topo(
      torch::arange(6, torch::kInt),
      torch::tensor({0, 3, 6}, torch::kInt),
      std::nullopt,
      "FLUTE",
      deterministic);
  auto pos_cpu = torch::tensor({0., 1., 2., 10., 11., 12., 0., 3., 0., 0., 2., 0.}, dtype).requires_grad_(true);
  topo.rebuild_tree(pos_cpu.detach());
  topo.freeze_topology();

  auto [cx, cy] = topo(pos_cpu);
  auto c_loss = (cx.square() + 2.0 * cy).sum();
  auto c_grad = torch::autograd::grad({c_loss}, {pos_cpu})[0];

  auto pos_gpu = pos_cpu.detach().to(torch::kCUDA).requires_grad_(true);
  auto [gx, gy] = topo(pos_gpu);
  TORCH_CHECK(gx.is_cuda() && gy.is_cuda(), "CUDA SteinerTopo forward must remain on CUDA");
  auto g_loss = (gx.square() + 2.0 * gy).sum();
  auto g_grad = torch::autograd::grad({g_loss}, {pos_gpu})[0];
  TORCH_CHECK(g_grad.is_cuda(), "CUDA SteinerTopo gradient must remain on CUDA");
  const double tol = dtype == torch::kFloat64 ? 1e-12 : 1e-5;
  TORCH_CHECK(torch::allclose(cx, gx.cpu(), tol, tol));
  TORCH_CHECK(torch::allclose(cy, gy.cpu(), tol, tol));
  TORCH_CHECK(torch::allclose(c_grad, g_grad.cpu(), tol, tol));

  // Verify update_cache invalidates GPU relate index cache.
  topo.unfreeze_topology();
  auto c = topo.cache();
  c[2] = torch::tensor({5, 4, 3, 2, 1, 0, 0, 0}, torch::kInt);
  c[3] = torch::tensor({5, 4, 3, 2, 1, 0, 0, 0}, torch::kInt);
  topo.update_cache(c, false);
  auto [cx2, cy2] = topo(pos_cpu);
  auto [gx2, gy2] = topo(pos_gpu);
  TORCH_CHECK(torch::allclose(cx2, gx2.cpu(), tol, tol), "SteinerTopo::update_cache left stale GPU x indices");
  TORCH_CHECK(torch::allclose(cy2, gy2.cpu(), tol, tol), "SteinerTopo::update_cache left stale GPU y indices");
  expect_error([&] { topo(torch::zeros({11}, pos_gpu.options())); }, "1-D floating tensor");
}
#endif

}  // namespace

int main() {
  try {
    torch::set_num_threads(2);
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
      for (bool deterministic : {false, true}) {
        check_retained_tree(dtype, deterministic);
        check_ignored_nets(dtype, deterministic);
#if ECC_PLACEOPT_HAS_CUDA
        check_cuda_frozen_forward(dtype, deterministic);
#endif
      }
      check_witness_repair(dtype);
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
