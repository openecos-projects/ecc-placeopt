#include <ecc_placeopt/flows/star_tdp.h>
#include <ecc_placeopt/ops/star_tdp/star_timing_adjoint.h>

#include <cmath>
#include <iostream>

namespace {
using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

void near(double got, double want, double tol = 1e-6) {
  TORCH_CHECK(std::abs(got - want) <= tol, "expected ", want, ", got ", got, " (diff=", std::abs(got - want), ")");
}

void check_step_normalized_drift_tau(const torch::Device& device) {
  // With step_normalize=true and min_horizon=15.0, a 5-step window with gap drift 10ps
  // has sigma_step = 10*1.4826/5, so over eff_horizon=15 it equals a 15-step window with drift 30ps!
  const auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  const auto idx = torch::zeros({1}, opts.dtype(torch::kLong));
  auto eval_step = [&](StarTimingAdjoint& adj, int64_t iter, double gap) {
    adj.set_schedule_context(iter, 0.20, 15.0, 15.0);
    adj.begin();
    auto a = torch::zeros({1}, opts).requires_grad_(true);
    auto b = torch::full({1}, gap, opts).requires_grad_(true);
    const auto z = torch::zeros({1}, opts);
    auto merged = adj.merge(0, idx, {a, a, z, z}, {b, b, z, z});
    (void)torch::autograd::grad({merged[0].sum()}, {a, b});
    adj.finish();
  };
  auto short_adj = std::make_shared<StarTimingAdjoint>(1.0, true, true, 15.0);
  auto ref_adj = std::make_shared<StarTimingAdjoint>(1.0, true, true, 15.0);
  eval_step(*short_adj, 100, 10.0);
  eval_step(*short_adj, 105, 20.0);  // dt=5, |delta|=10 => rate 2/step => 15*2 = 30
  eval_step(*ref_adj, 100, 10.0);
  eval_step(*ref_adj, 115, 40.0);    // dt=15, |delta|=30 => rate 2/step => 15*2 = 30
  near(short_adj->tau(), ref_adj->tau(), 1e-9);
  near(short_adj->tau(), 30.0 * 1.4826 / 1.70, 1e-9);
}

void check_dynamic_endpoint_margin(const torch::Device& device) {
  const auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  DynamicEndpointMargin dem(/*scale=*/1.0, /*max_mass_ratio=*/1.0, /*step_normalize=*/true, 15.0);

  // Window 0: empty sigma history => added_mass == 0, exact base softplus derivative!
  dem.set_context(100, 0.15, 15.0, 15.0);
  auto s0 = torch::tensor({-20.0, -5.0, 2.0, 15.0, 40.0, 80.0}, opts).requires_grad_(true);
  EndpointMarginRecord r0;
  auto l0 = dem.compute_soft_tns(s0, 1.0, &r0);
  near(r0.alpha, 0.0);
  near(r0.added_mass, 0.0);
  auto g0 = torch::autograd::grad({l0}, {s0})[0];
  auto g0_base = -torch::sigmoid(-s0.detach());
  TORCH_CHECK(torch::allclose(g0, g0_base, 1e-9, 1e-9), "Window-0 boundary margin must be bit-identical no-op");

  // Window 1 at ov=0.10 (late GP): slack shifted by ~20ps => boundary layer activates on positive slacks
  // and total added mass respects 1:1 horizontal mass cap!
  dem.set_context(115, 0.10, 15.0, 15.0);
  auto s1 = torch::tensor({-15.0, -2.0, 1.0, 8.0, 25.0, 55.0}, opts).requires_grad_(true);
  EndpointMarginRecord r1;
  auto l1 = dem.compute_soft_tns(s1, 1.0, &r1);
  TORCH_CHECK(r1.alpha > 0.9 && r1.margin_eff > 1.0 && r1.added_mass > 0.0,
              "drift_c1 boundary margin should activate at ov=0.10 after slack shock");
  TORCH_CHECK(r1.added_mass_share <= 1.0 + 1e-3,
              "1:1 horizontal mass cap violated: added_mass_share=", r1.added_mass_share);
  auto g1 = torch::autograd::grad({l1}, {s1})[0];
  auto g1_base = -torch::sigmoid(-s1.detach());
  // Positive near-zero slack endpoints (s1[2]=1.0) must receive strictly stronger restoring pull (-g1 > -g1_base)
  TORCH_CHECK((-g1[2]).item<double>() > (-g1_base[2]).item<double>() + 1e-2,
              "near-zero positive slack endpoint must get boundary-layer restoring gradient");
  TORCH_CHECK((-g1[3]).item<double>() > (-g1_base[3]).item<double>(),
              "tail positive slack endpoint must still receive non-negative boundary-layer restoring pull");
  // Deep violating endpoints (s < 0) should be practically unchanged
  near(g1[0].item<double>(), g1_base[0].item<double>(), 1e-4);
}

void check_fossil_kkt_and_decoherence_pi(const torch::Device& device) {
  const auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  // 4 pins:
  //   pin 0: actively violating (s = -50, fresh > 0) -> MUST NOT release
  //   pin 1: newly satisfied with huge rebound risk (s_prev=-20, s=+250 => 4*|ds| > s_min) -> MUST NOT release
  //   pin 2: persistent deep positive fossil (s_prev=1000, s=1000, fresh=0, H=10) -> MUST release
  //   pin 3: persistent positive fossil with tiny softmax tail (q=0.001, H=10, 0.2*q <= 0.01*H) -> MUST release
  std::array<torch::Tensor, 4> fresh = {
      torch::tensor({5.0, 0.0, 0.0, 0.001}, opts),
      torch::zeros({4}, opts),
      torch::tensor({1.0, 0.0, 0.0, 0.0}, opts),
      torch::zeros({4}, opts),
  };
  std::array<torch::Tensor, 4> committed = {
      torch::tensor({10.0, 10.0, 10.0, 10.0}, opts),
      torch::zeros({4}, opts),
      torch::tensor({4.0, 4.0, 4.0, 4.0}, opts),
      torch::zeros({4}, opts),
  };
  std::array<torch::Tensor, 2> nodrain = {committed[0].clone(), committed[1].clone()};
  const auto cur_slack = torch::tensor({-50.0, 250.0, 1000.0, 1200.0}, opts);
  const auto prev_slack = torch::tensor({-60.0, -20.0, 1000.0, 1200.0}, opts);

  // Early overflow gate (>= 0.35): must not release anything
  auto early = apply_fossil_kkt_release(fresh, committed, cur_slack, prev_slack, 0.40, 2.0, 45.0, 15.0, 0.2, 15.0, 1000.0);
  TORCH_CHECK(!early.active && early.released_pins == 0, "fossil_kkt must stay off when overflow >= 0.35");

  // Late overflow (0.10 => alpha_ov = 1.0): pins 2 & 3 release, pins 0 & 1 intact
  auto late = apply_fossil_kkt_release(fresh, committed, cur_slack, prev_slack, 0.10, 2.0, 45.0, 15.0, 0.2, 15.0, 1000.0);
  TORCH_CHECK(late.active && late.released_pins == 2 && late.released_delay_share > 0.05 && late.released_cap_share > 0.05,
              "fossil_kkt should release exactly the 2 true fossil pins");
  near(committed[0][0].item<double>(), 10.0, 1e-12);
  near(committed[0][1].item<double>(), 10.0, 1e-12);
  TORCH_CHECK(committed[0][2].item<double>() < 9.0 && committed[0][3].item<double>() < 9.0,
              "true fossils must decay smoothly");

  // Decoherence PI=2:
  //   Case A: stationary alignment (fresh parallel to nodrain) => cos ~ 1 => k_p == 0!
  std::array<torch::Tensor, 4> aligned_fresh = {nodrain[0].clone(), nodrain[1].clone(),
                                                torch::zeros({4}, opts), torch::zeros({4}, opts)};
  auto [pub_aligned, pi_aligned] = apply_decoherence_pi_damping(aligned_fresh, committed, nodrain, 0.2, 0.2, 2.0, 1.0);
  TORCH_CHECK(!pi_aligned.active && pi_aligned.k_p == 0.0 && pi_aligned.pi_l1_boost_ratio == 1.0,
              "stationary design (cos=1) must get zero PI boost");

  //   Case B: decorrelated boundary shock (fresh concentrated on pin 0 while nodrain is spread on pins 0..3)
  std::array<torch::Tensor, 4> decoh_fresh = {
      torch::tensor({1.0, 0.0, 0.0, 0.0}, opts),
      torch::zeros({4}, opts),
      torch::zeros({4}, opts),
      torch::zeros({4}, opts),
  };
  const auto committed_before = committed[0].clone();
  auto [pub_decoh, pi_decoh] = apply_decoherence_pi_damping(decoh_fresh, committed, nodrain, 0.2, 0.2, 2.0, 1.0);
  TORCH_CHECK(pi_decoh.active && pi_decoh.k_p > 0.0 && pi_decoh.pi_l1_boost_ratio > 1.0,
              "decorrelated boundary shock must activate Decoherence PI=2 boost");
  // Committed history must NOT be mutated by PI damping!
  TORCH_CHECK(torch::equal(committed[0], committed_before), "Decoherence PI=2 must not mutate committed history");
  TORCH_CHECK(pub_decoh[0][0].item<double>() > committed_before[0].item<double>(),
              "Published delay weight on shocked pin must exceed committed weight");
}

void check_stiffness_bridge_sync(const torch::Device& device) {
  auto arcs = torch::tensor({{0, 1}}, torch::kLong);
  auto starts = torch::tensor({0, 1}, torch::kLong);
  auto drivers = torch::tensor({0}, torch::kLong);
  auto pin2net = torch::tensor({0, 0}, torch::kLong);
  auto pstarts = torch::tensor({0, 2}, torch::kLong);
  StarPinPair pairs(arcs, starts, drivers, pin2net, pstarts, 100, 1.0, 0.1, 1.0);
  StarTdpConfig cfg;
  cfg.stiffness_bridge = true;
  cfg.stiffness_bridge_max_multiplier = 2.0;
  cfg.fixed_lambda = 3.0;
  auto p2n = torch::tensor({0, 1}, torch::kLong).to(device);
  flows::StarTdp tdp(std::move(pairs), cfg, p2n, 2, 2);

  // Before any snapshot, stiffness sync is a safe no-op returning 1.0
  near(tdp.update_stiffness_sync(10.0), 1.0);
  near(tdp.sync_multiplier(), 1.0);
  near(tdp.intra_window_sync_ratio(), 1.0);
}

}  // namespace

int main(int argc, char**) {
  try {
    if (argc > 1 && !torch::cuda::is_available()) return 77;
    torch::set_num_threads(2);
    const auto device = argc > 1 ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    check_step_normalized_drift_tau(device);
    check_dynamic_endpoint_margin(device);
    check_fossil_kkt_and_decoherence_pi(device);
    check_stiffness_bridge_sync(device);
    std::cout << (argc > 1 ? "CUDA_STAR_BOUNDARY_DAMPING_PASSED\n" : "CPU_STAR_BOUNDARY_DAMPING_PASSED\n");
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
