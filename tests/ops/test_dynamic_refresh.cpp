#include <ecc_placeopt/ops/star_tdp/coalesced_steiner.h>
#include <ecc_placeopt/ops/star_tdp/dynamic_refresh.h>
#include <ecc_placeopt/ops/star_tdp/lcb_ff_clock.h>
#include <ecc_placeopt/ops/star_tdp/star_pin_pair.h>

#include <cmath>
#include <iostream>

namespace {
using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

void near(double got, double want, double tol = 1e-5) {
  TORCH_CHECK(std::abs(got - want) <= tol, "expected ", want, ", got ", got,
              " (diff=", std::abs(got - want), ")");
}

void check_bottom_up_descendant_sum(const torch::Device& device) {
  // 4-pin net: root 0 -> steiner 4 -> {pin 1, steiner 5 -> {pin 2, pin 3}}
  auto arcs = torch::tensor({{0, 1}, {0, 2}, {0, 3}}, torch::kLong);
  auto starts = torch::tensor({0, 3}, torch::kLong);
  auto drivers = torch::tensor({0}, torch::kLong);
  auto pin2net = torch::tensor({0, 0, 0, 0}, torch::kLong);
  auto pstarts = torch::tensor({0, 4}, torch::kLong);
  StarPinPair star(arcs, starts, drivers, pin2net, pstarts, 100, 0.2, 0.1, 1.0);
  star.to(device);

  auto topo = torch::tensor({0, 4, 1, 5, 2, 3}, torch::kLong);
  auto tstart = torch::tensor({0, 6}, torch::kLong);
  auto pin_fa = torch::tensor({-1, 4, 5, 5, 0, 4}, torch::kLong);
  auto rel_x = torch::tensor({0, 1, 2, 3, 1, 2}, torch::kLong);
  auto rel_y = torch::tensor({0, 1, 2, 3, 0, 1}, torch::kLong);
  const auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  auto pin_pos = torch::tensor({0.f, 10.f, 20.f, 30.f, 0.f, 5.f, 15.f, 25.f}, opts);
  auto caps = torch::tensor({0.f, 1.f, 1.f, 1.f}, opts);

  auto st = CoalescedSteiner::build_from_tensors(
      star, topo, tstart, pin_fa, rel_x, rel_y, pstarts, pin_pos, caps, 100, 0.0);
  TORCH_CHECK(st.num_edges() == 5, "expected 5 Steiner edges");
  // Edges in topo order: e0=(0->4), e1=(4->1), e2=(4->5), e3=(5->2), e4=(5->3)
  auto vals = torch::tensor({1.f, 2.f, 3.f, 4.f, 5.f}, opts);
  auto desc = st.bottom_up_descendant_sum(vals).to(torch::kCPU);
  const float* dp = desc.data_ptr<float>();
  // Strict descendant sums:
  // e3, e4, e1 are leaves => 0
  // e2 (4->5) has strict descendants e3(4) + e4(5) = 9
  // e0 (0->4) has strict descendants e1(2) + e2(3) + e3(4) + e4(5) = 14
  near(dp[0], 14.0, 1e-5);
  near(dp[1], 0.0, 1e-5);
  near(dp[2], 9.0, 1e-5);
  near(dp[3], 0.0, 1e-5);
  near(dp[4], 0.0, 1e-5);
}

void check_stiffness_coupled_dtr(const torch::Device& device) {
  // 2 movable cells (0=driver, 1=sink), 1 pair, units_per_um=1.0, r_unit=0.2, c_unit=0.1
  // sink_cap=2.0 => sink_cap/c_unit = 20um; length=10um; load=0 => L_elec = 30um.
  // With geom_rows=0.25 => threshold = 0.25 * 30um = 7.5um RMS displacement!
  auto arcs = torch::tensor({{0, 1}}, torch::kLong);
  auto starts = torch::tensor({0, 1}, torch::kLong);
  auto drivers = torch::tensor({0}, torch::kLong);
  auto pin2net = torch::tensor({0, 0}, torch::kLong);
  auto pstarts = torch::tensor({0, 2}, torch::kLong);
  StarPinPair star(arcs, starts, drivers, pin2net, pstarts, 100, 0.2, 0.1, 1.0);
  star.to(device);

  const auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  const auto p2n = torch::tensor({0, 1}, torch::kLong).to(device);
  const auto caps = torch::tensor({0.0f, 2.0f}, opts);
  const auto delay_w = torch::tensor({1.0f}, opts);
  const auto load_w = torch::tensor({0.0f}, opts);

  auto pos0 = torch::tensor({0.0f, 10.0f, 0.0f, 0.0f}, opts);
  DynamicRefreshController ctrl(/*min_interval=*/5, /*max_interval=*/22, /*geom_rows=*/0.25);

  // Initial check before any snapshot -> due
  auto d_init = ctrl.check_due(pos0, 100, 1.0, 1.0);
  TORCH_CHECK(d_init.due && d_init.reason == "dynamic_initial", "initial check must trigger refresh");

  ctrl.on_snapshot_published(100, 1, pos0, pos0, star, delay_w, load_w, caps, p2n,
                             /*num_nodes=*/2, /*num_movable=*/2, /*row_height=*/1.0, /*coeff=*/1.0);
  near(ctrl.mean_char_len_um(), 30.0, 1e-4);

  // Same iteration -> hold
  auto d_same = ctrl.check_due(pos0, 100, 1.0, 1.0);
  TORCH_CHECK(!d_same.due && d_same.reason == "dynamic_same_iteration");

  // Cooldown (< 5 steps) even with huge displacement -> hold!
  auto pos_big = torch::tensor({0.0f, 100.0f, 0.0f, 0.0f}, opts);
  auto d_cool = ctrl.check_due(pos_big, 104, 1.0, 1.0);
  TORCH_CHECK(!d_cool.due && d_cool.reason == "dynamic_cooldown");

  // Small displacement (each cell moves 5um => RMS=5um => r_geom = 5 / 7.5 = 2/3 < 1.0)
  // At intra_sync_ratio=1.0 -> hold; at intra_sync_ratio=1.6 -> r_coupled = 1.067 >= 1.0 -> trigger!
  auto pos_mid = torch::tensor({5.0f, 15.0f, 0.0f, 0.0f}, opts);
  auto d_hold = ctrl.check_due(pos_mid, 106, 1.0, 1.0);
  TORCH_CHECK(!d_hold.due && d_hold.reason == "dynamic_hold", "r_geom=2/3 at ratio=1 must hold");
  near(d_hold.r_geom, 5.0 / 7.5, 1e-4);
  near(d_hold.crit_disp_rms_um, 5.0, 1e-4);

  auto d_coupled = ctrl.check_due(pos_mid, 106, 1.6, 1.6);
  TORCH_CHECK(d_coupled.due && d_coupled.reason == "dynamic_stiffness_geom",
              "stiffness-coupled r_coupled=1.6*2/3 >= 1 must trigger refresh");
  near(d_coupled.r_coupled, 1.6 * (5.0 / 7.5), 1e-4);

  // Max interval cap (>= 22 steps) even with zero displacement -> trigger!
  auto d_max = ctrl.check_due(pos0, 122, 1.0, 1.0);
  TORCH_CHECK(d_max.due && d_max.reason == "dynamic_max_interval", "elapsed >= max_interval must trigger");

  // Reset clears anchor so next check triggers dynamic_initial again
  ctrl.reset();
  auto d_reset = ctrl.check_due(pos0, 130, 1.0, 1.0);
  TORCH_CHECK(d_reset.due && d_reset.reason == "dynamic_initial");
}

}  // namespace

int main(int argc, char**) {
  try {
    if (argc > 1 && !torch::cuda::is_available()) return 77;
    torch::set_num_threads(2);
    const auto device = argc > 1 ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    check_bottom_up_descendant_sum(device);
    check_stiffness_coupled_dtr(device);
    std::cout << (argc > 1 ? "CUDA_DYNAMIC_REFRESH_PASSED\n" : "CPU_DYNAMIC_REFRESH_PASSED\n");
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
