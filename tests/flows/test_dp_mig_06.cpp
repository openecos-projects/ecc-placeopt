#include <ecc_placeopt/flows/l_shape_iteration.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>
#include <ecc_placeopt/ops/routability/l_shape_routability.h>

#include "FastEgr.hpp"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

using namespace ecc_placeopt;

void test_ignored_nets_high_degree_filter() {
  MacroPlaceDB db;
  db.net_names = {"clk_main", "data_deg100", "reset_deg150", "data_deg4"};
  db.clock_net_names = {"clk_main"};
  // net 0: deg 8, net 1: deg 100, net 2: deg 150, net 3: deg 4
  db.flat_net2pin_start_map = {0, 8, 108, 258, 262};

  // Without degree limit (L-shape mode): only clock net excluded.
  auto lshape_ignored = ops::collect_fast_egr_ignored_net_ids(db, /*max_net_degree=*/0);
  TORCH_CHECK(lshape_ignored == std::vector<int32_t>({0}),
              "L-shape ignored nets must exclude only clock net 0");

  // With max_net_degree=100 (2D FastEGR area-adjust mode): excludes clock net 0 and
  // 150-pin net 2 while keeping 100-pin net 1 and 4-pin net 3.
  auto area_ignored = ops::collect_fast_egr_ignored_net_ids(db, /*max_net_degree=*/100);
  TORCH_CHECK(area_ignored == std::vector<int32_t>({0, 2}),
              "area-adjust ignored nets must exclude clock net 0 and deg>100 net 2, keeping deg==100 net 1");
}

void test_pin_movable_mask() {
  MacroPlaceDB db;
  // 3 movable cells (0,1,2), 1 fixed macro (3), 1 fixed IO (4).
  db.num_physical_nodes = 5;
  db.num_terminals = 1;
  db.num_terminal_NIs = 1;
  db.pin2node_map = {0, 2, 3, 4, 1};

  auto mask = ops::build_fast_egr_pin_movable_mask(db, 5);
  TORCH_CHECK(mask == std::vector<uint8_t>({1, 1, 0, 0, 1}),
              "movable cell pins must be 1 and fixed macro / IO pins must be 0");

  // Truncated pin2node_map -> graceful empty fallback.
  auto empty_mask = ops::build_fast_egr_pin_movable_mask(db, 10);
  TORCH_CHECK(empty_mask.empty(), "insufficient pin2node_map must return empty mask");
}

void test_soft_z_default_iterations() {
  irt::FastEgrRefreshConfig rc;
  rc.enable_soft_z = true;
  TORCH_CHECK(!rc.num_iters.has_value(), "num_iters must default to unset");
  TORCH_CHECK(rc.resolvedNumIters() == irt::kFastEgrDefaultSoftZIters && rc.resolvedNumIters() == 5,
              "Soft-Z default iterations must resolve to 5");
}

void test_clamp_initial_density_to_capacity() {
  // 1. compute_track_rho_components with clamp_initial_density_to_capacity=true vs false.
  auto cap = torch::tensor({{10.0f, 10.0f}, {10.0f, 10.0f}});
  auto fix = torch::tensor({{20.0f, 2.0f}, {4.0f, 3.0f}});
  auto seg = torch::zeros({2, 2});

  auto unclamped = ops::compute_track_rho_components(
      seg, cap, fix, /*bin_area=*/1.0, torch::Tensor(),
      /*physical_calibration_flag=*/true, /*clamp_initial_density_to_capacity=*/false);
  auto clamped = ops::compute_track_rho_components(
      seg, cap, fix, /*bin_area=*/1.0, torch::Tensor(),
      /*physical_calibration_flag=*/true, /*clamp_initial_density_to_capacity=*/true);

  TORCH_CHECK(std::abs(unclamped.overflow_map[0][0].item<float>() - 10.0f) < 1e-5f,
              "unclamped fix_usage=20 > cap=10 should report overflow=10");
  TORCH_CHECK(std::abs(clamped.overflow_map[0][0].item<float>() - 0.0f) < 1e-5f,
              "clamped fix_usage=20 > cap=10 with zero segments must report overflow=0");
  TORCH_CHECK(std::abs(clamped.initial_density_tracks[0][0].item<float>() - 10.0f) < 1e-5f,
              "clamped initial_density_tracks must be capped at capacity=10");

  // Also test non-physical-calibration branch.
  auto clamped_non_phys = ops::compute_track_rho_components(
      seg, cap, fix, /*bin_area=*/1.0, torch::Tensor(),
      /*physical_calibration_flag=*/false, /*clamp_initial_density_to_capacity=*/true);
  TORCH_CHECK(std::abs(clamped_non_phys.overflow_map[0][0].item<float>() - 0.0f) < 1e-5f,
              "clamped non-physical-calibration mode must report overflow=0 for zero segments");

  // 2. compute_l_shape_overflow_ratio (used by flows::update_overflow).
  MacroPlaceDB db;
  db.xl = 0.0;
  db.yl = 0.0;
  db.xh = 2.0;
  db.yh = 2.0;
  ops::LShapeTargets targets;
  targets.supply_original_h = torch::full({2, 2}, 10.0f);
  targets.supply_original_v = torch::full({2, 2}, 10.0f);
  targets.fix_usage_map_h = torch::tensor({{20.0f, 0.0f}, {0.0f, 0.0f}});
  targets.fix_usage_map_v = torch::tensor({{25.0f, 0.0f}, {0.0f, 0.0f}});

  ops::LShapeElectricPotential pot_clamped(
      db, 2, 2, targets, /*deterministic=*/true, /*prefix=*/true,
      /*physical_calibration=*/true, /*clamp_initial_density_to_capacity=*/true);
  ops::LShapeElectricPotential pot_unclamped(
      db, 2, 2, targets, /*deterministic=*/true, /*prefix=*/true,
      /*physical_calibration=*/true, /*clamp_initial_density_to_capacity=*/false);

  auto zero_dens = torch::zeros({2, 2}, torch::kFloat32);
  const double ratio_clamped = flows::compute_l_shape_overflow_ratio(pot_clamped, zero_dens, zero_dens);
  const double ratio_unclamped = flows::compute_l_shape_overflow_ratio(pot_unclamped, zero_dens, zero_dens);
  TORCH_CHECK(std::abs(ratio_clamped) < 1e-6,
              "update_overflow with clamp_initial_density_to_capacity=true must ignore excess fixed usage, got ",
              ratio_clamped);
  TORCH_CHECK(std::abs(ratio_unclamped - (10.0 + 15.0) / 80.0) < 1e-6,
              "update_overflow with clamp_initial_density_to_capacity=false should retain unclamped excess, got ",
              ratio_unclamped);

  // With actual routed segment density (+3 tracks on bin (0,0) H), clamped overflow sees ONLY the 3 wire tracks.
  auto wire_dens_h = torch::tensor({{3.0f, 0.0f}, {0.0f, 0.0f}});
  const double ratio_with_wire = flows::compute_l_shape_overflow_ratio(pot_clamped, wire_dens_h, zero_dens);
  TORCH_CHECK(std::abs(ratio_with_wire - 3.0 / 80.0) < 1e-6,
              "clamped overflow ratio with 3 wire tracks on saturated bin must equal 3/80, got ", ratio_with_wire);
}

void test_invalidate_fast_egr_sessions_safe() {
  MacroPlaceDB db;
  // Safe no-op when state is null.
  ops::invalidate_fast_egr_sessions(db);
  TORCH_CHECK(!ops::query_cached_exact_egr_congestion(db).has_value());
}

}  // namespace

int main() {
  torch::set_num_threads(2);
  test_ignored_nets_high_degree_filter();
  test_pin_movable_mask();
  test_soft_z_default_iterations();
  test_clamp_initial_density_to_capacity();
  test_invalidate_fast_egr_sessions_safe();
  std::cout << "test_dp_mig_06 PASSED\n";
  return 0;
}
