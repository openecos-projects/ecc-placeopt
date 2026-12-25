// Independent chain moments and analytical capacitance/resistance gradients;
// live geometry covers horizontal, vertical, diagonal and zero-length edges.

#include <ecc_placeopt/ops/net_subgraph_timing/segment_count_live_geometry.h>
#include <ecc_placeopt/ops/rc_timing/rc_timing.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#if ECC_PLACEOPT_HAS_CUDA
#include <torch/cuda.h>
#endif

#include <iostream>
#include <tuple>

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

void check_chain(torch::ScalarType dtype, bool cap_grad, bool res_grad) {
  auto cap = torch::tensor({0., 1., 4.}, dtype).requires_grad_(cap_grad);
  auto resistance = torch::tensor({0., 2., 3.}, dtype).requires_grad_(res_grad);
  auto values = ecc_placeopt::ops::evaluate_rc_tree(
      cap, resistance, torch::tensor({-1, 0, 1}, torch::kInt), torch::tensor({0, 1, 2, 2}, torch::kInt),
      torch::tensor({1, 2}, torch::kInt), torch::tensor({0, 1, 2}, torch::kInt), torch::tensor({0, 3}, torch::kInt));
  auto actual = torch::stack({values.load, values.delay, values.ldelay, values.beta, values.impulse});
  auto expected = torch::tensor({{5., 5., 4.}, {0., 10., 22.}, {98., 98., 88.},
                                  {0., 196., 460.}, {0., 292., 436.}}, dtype);
  TORCH_CHECK(torch::equal(actual, expected));
  if (!cap_grad && !res_grad) return;
  std::vector<torch::Tensor> inputs, expected_delay, expected_beta, expected_impulse;
  if (cap_grad) {
    inputs.push_back(cap);
    expected_delay.push_back(torch::tensor({0., 2., 5.}, dtype));
    expected_beta.push_back(torch::tensor({0., 64., 214.}, dtype));
    expected_impulse.push_back(torch::tensor({0., 40., 208.}, dtype));
  }
  if (res_grad) {
    inputs.push_back(resistance);
    expected_delay.push_back(torch::tensor({0., 5., 4.}, dtype));
    expected_beta.push_back(torch::tensor({0., 208., 168.}, dtype));
    expected_impulse.push_back(torch::tensor({0., 196., 160.}, dtype));
  }
  auto delay_grad = torch::autograd::grad({values.delay[2]}, inputs, {}, true);
  auto beta_grad = torch::autograd::grad({values.beta[2]}, inputs, {}, true);
  auto impulse_grad = torch::autograd::grad({values.impulse[2]}, inputs);
  TORCH_CHECK(torch::equal(torch::stack(delay_grad), torch::stack(expected_delay)));
  TORCH_CHECK(torch::equal(torch::stack(beta_grad), torch::stack(expected_beta)));
  TORCH_CHECK(torch::equal(torch::stack(impulse_grad), torch::stack(expected_impulse)));
}

void check_geometry(torch::ScalarType dtype) {
  auto x = torch::tensor({0., 2., 2., 3.}, dtype).requires_grad_(true);
  auto y = torch::tensor({0., 0., 3., 4.}, dtype).requires_grad_(true);
  auto geometry = ecc_placeopt::ops::build_live_edge_geometry(
      x, y, torch::tensor({0, 1, 2, 3}, torch::kInt), torch::tensor({1, 2, 3, 3}, torch::kInt), 2., 0.5, 0.5, 2.);
  auto expected = torch::tensor({{2., 3., 2., 0.}, {4., 6., 4., 0.}, {1., 1.5, 1., 0.}}, dtype);
  TORCH_CHECK(torch::equal(torch::stack({geometry.length, geometry.edge_resistance, geometry.edge_capacitance}), expected));
  auto gradients = torch::autograd::grad({geometry.length.sum()}, {x, y});
  TORCH_CHECK(torch::equal(torch::stack(gradients), torch::tensor({{-1., 1., -1., 1.}, {0., -1., 0., 1.}}, dtype)));
  const auto& census = geometry.census;
  TORCH_CHECK(std::tie(census.edge_count, census.horizontal_edge_count, census.vertical_edge_count,
                       census.diagonal_edge_count, census.zero_length_edge_count) == std::make_tuple(4, 1, 1, 1, 1));
  expect_error([&] {
    ecc_placeopt::ops::build_live_edge_geometry(x, y, torch::tensor({2}), torch::tensor({3}),
                                                2., 0.5, 0.5, 2., true);
  }, "diagonal edge");
  expect_error([&] {
    ecc_placeopt::ops::build_live_edge_geometry(x, y, torch::tensor({0}), torch::tensor({4}), 2., 0.5, 0.5, 2.);
  }, "coordinate domain");
}

#if ECC_PLACEOPT_HAS_CUDA
void check_chain_cuda(torch::ScalarType dtype, bool cap_grad, bool res_grad) {
  auto dev = torch::Device(torch::kCUDA, 0);
  auto cap = torch::tensor({0., 1., 4.}, torch::TensorOptions().dtype(dtype).device(dev)).requires_grad_(cap_grad);
  auto resistance = torch::tensor({0., 2., 3.}, torch::TensorOptions().dtype(dtype).device(dev)).requires_grad_(res_grad);
  auto values = ecc_placeopt::ops::evaluate_rc_tree(
      cap, resistance, torch::tensor({-1, 0, 1}, torch::kInt), torch::tensor({0, 1, 2, 2}, torch::kInt),
      torch::tensor({1, 2}, torch::kInt), torch::tensor({0, 1, 2}, torch::kInt), torch::tensor({0, 3}, torch::kInt));
  TORCH_CHECK(values.load.is_cuda() && values.delay.is_cuda() && values.impulse.is_cuda(), "CUDA RC output device");
  auto actual = torch::stack({values.load, values.delay, values.ldelay, values.beta, values.impulse}).cpu();
  auto expected = torch::tensor({{5., 5., 4.}, {0., 10., 22.}, {98., 98., 88.},
                                 {0., 196., 460.}, {0., 292., 436.}}, dtype);
  const double tol = dtype == torch::kFloat64 ? 1e-12 : 1e-5;
  TORCH_CHECK(torch::allclose(actual, expected, tol, tol));
  if (!cap_grad && !res_grad) return;
  std::vector<torch::Tensor> inputs, expected_delay, expected_beta, expected_impulse;
  if (cap_grad) {
    inputs.push_back(cap);
    expected_delay.push_back(torch::tensor({0., 2., 5.}, dtype));
    expected_beta.push_back(torch::tensor({0., 64., 214.}, dtype));
    expected_impulse.push_back(torch::tensor({0., 40., 208.}, dtype));
  }
  if (res_grad) {
    inputs.push_back(resistance);
    expected_delay.push_back(torch::tensor({0., 5., 4.}, dtype));
    expected_beta.push_back(torch::tensor({0., 208., 168.}, dtype));
    expected_impulse.push_back(torch::tensor({0., 196., 160.}, dtype));
  }
  auto delay_grad = torch::autograd::grad({values.delay[2]}, inputs, {}, true);
  auto beta_grad = torch::autograd::grad({values.beta[2]}, inputs, {}, true);
  auto impulse_grad = torch::autograd::grad({values.impulse[2]}, inputs);
  TORCH_CHECK(torch::allclose(torch::stack(delay_grad).cpu(), torch::stack(expected_delay), tol, tol));
  TORCH_CHECK(torch::allclose(torch::stack(beta_grad).cpu(), torch::stack(expected_beta), tol, tol));
  TORCH_CHECK(torch::allclose(torch::stack(impulse_grad).cpu(), torch::stack(expected_impulse), tol, tol));
}

void check_mixed_large_and_steiner_cuda(torch::ScalarType dtype) {
  // Net 0: 80-node large tree (> 64 threshold -> exercises depth-level CUDA kernels)
  // Net 1: 4-node small tree (exercises small-net CUDA kernels)
  const int n_large = 80;
  const int n_small = 4;
  const int total = n_large + n_small;
  std::vector<int32_t> parent(total, -1), child_start(total + 1, 0), children, topo, topo_start{0, n_large, total};
  std::vector<std::vector<int32_t>> adj(total);
  for (int i = 0; i < n_large; ++i) {
    topo.push_back(i);
    if (i > 0) {
      int p = (i - 1) / 3;
      parent[i] = p;
      adj[p].push_back(i);
    }
  }
  for (int i = n_large; i < total; ++i) {
    topo.push_back(i);
    if (i > n_large) {
      int p = i - 1;
      parent[i] = p;
      adj[p].push_back(i);
    }
  }
  for (int u = 0; u < total; ++u) {
    for (int v : adj[u]) children.push_back(v);
    child_start[u + 1] = static_cast<int32_t>(children.size());
  }
  auto t_parent = torch::tensor(parent, torch::kInt);
  auto t_child_start = torch::tensor(child_start, torch::kInt);
  auto t_children = torch::tensor(children, torch::kInt);
  auto t_topo = torch::tensor(topo, torch::kInt);
  auto t_topo_start = torch::tensor(topo_start, torch::kInt);

  auto cap_cpu = (torch::arange(total, dtype) * 0.01 + 0.1).requires_grad_(true);
  auto res_cpu = (torch::arange(total, dtype) * 0.02 + 0.05).requires_grad_(true);
  auto rc_cpu = ecc_placeopt::ops::evaluate_rc_tree(cap_cpu, res_cpu, t_parent, t_child_start, t_children, t_topo, t_topo_start);
  auto loss_cpu = (rc_cpu.delay.sum() + 0.1 * rc_cpu.impulse.sum());
  auto g_cpu = torch::autograd::grad({loss_cpu}, {cap_cpu, res_cpu});

  auto cap_gpu = cap_cpu.detach().to(torch::kCUDA).requires_grad_(true);
  auto res_gpu = res_cpu.detach().to(torch::kCUDA).requires_grad_(true);
  auto rc_gpu = ecc_placeopt::ops::evaluate_rc_tree(cap_gpu, res_gpu, t_parent, t_child_start, t_children, t_topo, t_topo_start);
  auto loss_gpu = (rc_gpu.delay.sum() + 0.1 * rc_gpu.impulse.sum());
  auto g_gpu = torch::autograd::grad({loss_gpu}, {cap_gpu, res_gpu});
  const double tol = dtype == torch::kFloat64 ? 1e-10 : 1e-3;
  TORCH_CHECK(torch::allclose(rc_cpu.load, rc_gpu.load.cpu(), tol, tol));
  TORCH_CHECK(torch::allclose(rc_cpu.delay, rc_gpu.delay.cpu(), tol, tol));
  TORCH_CHECK(torch::allclose(rc_cpu.impulse, rc_gpu.impulse.cpu(), tol, tol));
  TORCH_CHECK(torch::allclose(g_cpu[0], g_gpu[0].cpu(), tol, tol));
  TORCH_CHECK(torch::allclose(g_cpu[1], g_gpu[1].cpu(), tol, tol));

  // Full Frozen-Steiner + RCTiming::forward end-to-end on CUDA vs CPU
  ecc_placeopt::ops::SteinerTopo st(torch::arange(6, torch::kInt), torch::tensor({0, 3, 6}, torch::kInt),
                                    std::nullopt, "FLUTE", true);
  auto pos_cpu = torch::tensor({0., 2., 5., 10., 13., 15., 0., 4., 1., 2., 6., 3.}, dtype).requires_grad_(true);
  st.rebuild_tree(pos_cpu.detach());
  st.freeze_topology();

  auto run_rc = [&](const torch::Tensor& pos_in) {
    auto [nx, ny] = st(pos_in);
    const auto nv = nx.numel();
    auto base_cap = torch::full({nv}, 0.2, pos_in.options());
    auto base_rcap = torch::full({nv}, 0.25, pos_in.options());
    auto base_fcap = torch::full({nv}, 0.3, pos_in.options());
    ecc_placeopt::ops::RCTiming rc_op(0.5, 0.2, 1.0, 1.0);
    auto out = rc_op.forward(nx, ny, st.net_flat_topo_sort, st.net_flat_topo_sort_start, st.pin_fa,
                             st.flat_pin_to_start, st.flat_pin_to, st.flat_pin_from,
                             base_cap, base_rcap, base_fcap);
    auto total_obj = out.delays[1].sum() + 0.01 * out.impulses[2].sum();
    auto g = torch::autograd::grad({total_obj}, {pos_in})[0];
    return std::tuple{out.delays[1], out.impulses[2], out.loads[1], g};
  };
  auto [cd, ci, cl, cg] = run_rc(pos_cpu);
  auto pos_gpu = pos_cpu.detach().to(torch::kCUDA).requires_grad_(true);
  auto [gd, gi, gl, gg] = run_rc(pos_gpu);
  TORCH_CHECK(gd.is_cuda() && gi.is_cuda() && gl.is_cuda() && gg.is_cuda());
  TORCH_CHECK(torch::allclose(cd, gd.cpu(), tol, tol));
  TORCH_CHECK(torch::allclose(ci, gi.cpu(), tol, tol));
  TORCH_CHECK(torch::allclose(cl, gl.cpu(), tol, tol));
  TORCH_CHECK(torch::allclose(cg, gg.cpu(), tol, tol));

  // Verify RcCudaPlan invalidates when pin_to changes even if pin_start/topo/topo_start stay fixed,
  // and verify ldelay_forward_cuda leaves isolated nodes at 0 matching CPU.
  {
    const int n_nodes = 132;  // > kSmallNetThreshold (64) to exercise large-net plan caching
    std::vector<int32_t> ps(n_nodes + 1, 0);
    std::vector<int32_t> pt_a, pt_b;
    // Net 0 spans nodes 0..129 (130 nodes, isolated nodes 130, 131).
    // Tree A: chain 0 -> 1 -> ... -> 129.
    // Tree B: star from 0 -> 1, 2 (degree 2) and 1 -> 3..129? Keep exact same out-degrees by swapping leaf roles:
    // Swap node 1 and node 128 in pin_to while keeping pin_start/topo/topo_start identical.
    std::vector<int32_t> topo_vec(130);
    for (int i = 0; i < 130; ++i) topo_vec[i] = i;
    for (int i = 0; i < 129; ++i) {
      ps[i + 1] = i + 1;
      pt_a.push_back(i + 1);
    }
    ps[130] = 129;
    ps[131] = 129;
    ps[132] = 129;
    pt_b = pt_a;
    // Reconnect edge from 0->1 and 127->128? Simpler: two-branch tree where 0->1,2; 1->3; 2->4..129
    // vs 0->1,2; 1->4; 2->3,5..129 (identical pin_start!).
    std::fill(ps.begin(), ps.end(), 0);
    pt_a.clear();
    // Node 0 has 2 children; nodes 1..64 have 2 children? No, simple star+chain:
    // 0 -> {1, 2}; 1 -> {3}; 2 -> {4}; 3 -> {5}; ...; 127 -> {129}; 128, 129 leaves.
    // Wait: swap children of 1 and 2 -> {1 -> 4, 2 -> 3} keeps pin_start, topo, topo_start identical!
    std::vector<std::vector<int32_t>> adj_a(n_nodes), adj_b(n_nodes);
    adj_a[0] = {1, 2};
    adj_a[1] = {3};
    adj_a[2] = {4};
    for (int i = 3; i < 128; ++i) adj_a[i] = {i + 2};
    adj_b = adj_a;
    adj_b[1] = {4};
    adj_b[2] = {3};
    int cur = 0;
    pt_a.clear();
    pt_b.clear();
    for (int u = 0; u < n_nodes; ++u) {
      ps[u] = cur;
      for (int v : adj_a[u]) pt_a.push_back(v);
      for (int v : adj_b[u]) pt_b.push_back(v);
      cur += static_cast<int>(adj_a[u].size());
    }
    ps[n_nodes] = cur;

    auto cap_cpu = torch::arange(1, n_nodes + 1, dtype) * 0.1;
    auto delay_cpu = torch::arange(1, n_nodes + 1, dtype) * 0.2;
    auto ps_cpu = torch::tensor(ps, torch::kInt);
    auto pt_a_cpu = torch::tensor(pt_a, torch::kInt);
    auto pt_b_cpu = torch::tensor(pt_b, torch::kInt);
    auto topo_cpu = torch::tensor(topo_vec, torch::kInt);
    auto topo_start_cpu = torch::tensor({0, 130}, torch::kInt);

    auto cap_gpu = cap_cpu.to(torch::kCUDA);
    auto delay_gpu = delay_cpu.to(torch::kCUDA);
    auto ps_gpu = ps_cpu.to(torch::kCUDA);
    auto pt_a_gpu = pt_a_cpu.to(torch::kCUDA);
    auto pt_b_gpu = pt_b_cpu.to(torch::kCUDA);
    auto topo_gpu = topo_cpu.to(torch::kCUDA);
    auto topo_start_gpu = topo_start_cpu.to(torch::kCUDA);

    auto ld_a_cpu = ecc_placeopt::ops::LDelayOpFunction::apply(cap_cpu, delay_cpu, ps_cpu, pt_a_cpu, topo_cpu, topo_start_cpu);
    auto ld_a_gpu = ecc_placeopt::ops::LDelayOpFunction::apply(cap_gpu, delay_gpu, ps_gpu, pt_a_gpu, topo_gpu, topo_start_gpu);
    TORCH_CHECK(torch::allclose(ld_a_cpu, ld_a_gpu.cpu(), tol, tol), "ldelay isolated-node / tree-A CUDA mismatch");
    TORCH_CHECK(ld_a_gpu[130].item<double>() == 0.0 && ld_a_gpu[131].item<double>() == 0.0,
                "ldelay_forward_cuda must keep isolated nodes at zero");

    auto ld_b_cpu = ecc_placeopt::ops::LDelayOpFunction::apply(cap_cpu, delay_cpu, ps_cpu, pt_b_cpu, topo_cpu, topo_start_cpu);
    auto ld_b_gpu = ecc_placeopt::ops::LDelayOpFunction::apply(cap_gpu, delay_gpu, ps_gpu, pt_b_gpu, topo_gpu, topo_start_gpu);
    TORCH_CHECK(torch::allclose(ld_b_cpu, ld_b_gpu.cpu(), tol, tol),
                "RcCudaPlan missed pin_to_tensor change with identical pin_start/topo");
  }
}
#endif

}  // namespace

int main() {
  try {
    torch::set_num_threads(2);
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
      for (bool cap_grad : {false, true}) {
        for (bool res_grad : {false, true}) {
          check_chain(dtype, cap_grad, res_grad);
#if ECC_PLACEOPT_HAS_CUDA
          if (torch::cuda::is_available()) check_chain_cuda(dtype, cap_grad, res_grad);
#endif
        }
      }
      check_geometry(dtype);
#if ECC_PLACEOPT_HAS_CUDA
      if (torch::cuda::is_available()) check_mixed_large_and_steiner_cuda(dtype);
#endif
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
