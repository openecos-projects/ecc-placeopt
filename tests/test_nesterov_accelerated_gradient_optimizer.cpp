// Port of dreamplace:tests/test_nesterov_objective_rebase.py
// test_zero_curvature_keeps_steps_finite: with zero or constant curvature the
// Barzilai-Borwein/line-search step is 0/0 or x/0, and _bound_step_size must
// fall back to the learning rate. The refresh/rebase checks below keep the
// objective-state lease usable for topology-changing flows.

#include <ecc_placeopt/nesterov_accelerated_gradient_optimizer.h>
#include <ecc_placeopt/non_linear_place.h>

#include <cstdio>
#include <limits>

using ecc_placeopt::NesterovAcceleratedGradientOptimizer;

namespace {

int check(bool use_bb, double slope) {
  auto position = torch::tensor({2.0f}).requires_grad_(true);
  auto objective_and_gradient = [slope](const torch::Tensor& probe) {
    auto objective = slope * probe.sum();
    auto gradient = torch::autograd::grad({objective}, {probe}, {}, false, false, true)[0];
    if (!gradient.defined()) gradient = torch::zeros_like(probe);
    return std::make_pair(objective, gradient);
  };
  NesterovAcceleratedGradientOptimizer optimizer(position, 0.1, objective_and_gradient, [](const torch::Tensor&) {},
                                                 use_bb);
  position.mutable_grad() = torch::zeros_like(position);
  const auto initial = position.detach().clone();
  for (int i = 0; i < 3; ++i) {
    optimizer.step();
    if (!torch::isfinite(position).all().item<bool>() || !torch::isfinite(optimizer.alpha_k).all().item<bool>()) {
      std::fprintf(stderr, "use_bb=%d slope=%g: non-finite step\n", use_bb, slope);
      return 1;
    }
  }
  const bool ok = slope == 0 ? torch::allclose(position.detach(), initial)
                             : position.item<double>() < initial.item<double>();
  if (!ok) {
    std::fprintf(stderr, "use_bb=%d slope=%g: position %g from %g\n", use_bb, slope, position.item<double>(),
                 initial.item<double>());
    return 1;
  }
  return 0;
}

int check_rebase_and_refresh(bool use_bb) {
  auto target = torch::tensor({0.0f, 0.0f});
  auto position = torch::tensor({2.0f, -1.0f}).requires_grad_(true);
  auto objective_and_gradient = [target](const torch::Tensor& probe) {
    auto objective = (probe - target.to(probe)).pow(2).sum();
    auto gradient = torch::autograd::grad({objective}, {probe}, {}, false, false, true)[0];
    return std::make_pair(objective, gradient);
  };
  NesterovAcceleratedGradientOptimizer optimizer(position, 0.1, objective_and_gradient,
                                                 [](const torch::Tensor&) {}, use_bb);
  position.mutable_grad() = torch::ones_like(position);
  optimizer.step();
  const auto position_before = position.detach().clone();
  const auto eval_count = optimizer.obj_eval_count;
  TORCH_CHECK(optimizer.u_k.defined() && optimizer.v_k.defined() && optimizer.v_k_1.defined(),
              "optimizer did not initialize objective history before rebase");

  const auto rebase = optimizer.rebase_objective_state("fixture_objective_change");
  TORCH_CHECK(rebase.reason == "fixture_objective_change" && rebase.parameter_count == 1
                  && rebase.obj_eval_count == eval_count,
              "unexpected rebase summary");
  TORCH_CHECK(torch::equal(position.detach(), position_before), "rebase moved the live position");
  TORCH_CHECK(torch::equal(optimizer.u_k, position_before) && optimizer.v_k.is_same(position),
              "rebase did not anchor u_k/v_k at the live position");
  TORCH_CHECK(!optimizer.g_k.defined() && !optimizer.obj_k.defined() && !optimizer.a_k.defined()
                  && !optimizer.alpha_k.defined() && !optimizer.v_k_1.defined()
                  && !optimizer.g_k_1.defined() && !optimizer.obj_k_1.defined()
                  && !optimizer.v_kp1.defined(),
              "rebase retained stale objective state");
  TORCH_CHECK(position.grad().defined() && torch::allclose(position.grad(), torch::zeros_like(position.grad())),
              "rebase did not install the zero gradient sentinel");

  auto changed_target = torch::tensor({1.0f, 1.0f});
  optimizer.obj_and_grad_fn = [changed_target](const torch::Tensor& probe) {
    auto objective = (probe - changed_target.to(probe)).pow(2).sum();
    auto gradient = torch::autograd::grad({objective}, {probe}, {}, false, false, true)[0];
    return std::make_pair(objective, gradient);
  };
  // Rebase intentionally cleared g_k.  The no-BB path stores that cache as
  // state, while the BB path keeps the current gradient local to step_bb;
  // mirror Python's empty refresh summary for the latter.
  optimizer.step();
  if (use_bb) {
    const auto refresh = optimizer.refresh_objective_state("bb_without_cached_history");
    TORCH_CHECK(refresh.reason == "bb_without_cached_history" && refresh.relative_gradient_changes.empty(),
                "BB refresh should be a no-op without cached g_k");
    return 0;
  }
  TORCH_CHECK(optimizer.g_k.defined() && optimizer.obj_k.defined(),
              "post-rebase step did not reconstruct objective history");
  auto stale = optimizer.g_k.clone();
  optimizer.obj_and_grad_fn = [target](const torch::Tensor& probe) {
    auto objective = (probe - target.to(probe)).pow(2).sum();
    auto gradient = torch::autograd::grad({objective}, {probe}, {}, false, false, true)[0];
    return std::make_pair(objective, gradient);
  };
  const auto refresh = optimizer.refresh_objective_state("restore_fixture_objective");
  TORCH_CHECK(refresh.reason == "restore_fixture_objective"
                  && refresh.relative_gradient_changes.size() == 1
                  && refresh.relative_gradient_changes[0] > 0.0,
              "refresh did not report the changed objective");
  TORCH_CHECK(!torch::equal(stale, optimizer.g_k), "refresh retained the stale gradient");
  return 0;
}

int check_gp_divergence_guard() {
  using ecc_placeopt::GpDivergenceReason;
  using ecc_placeopt::detect_gp_divergence;

  // 1. Post-IO-PinAssign reset window shorter than window (50 iters): never diverges.
  {
    std::vector<std::array<double, 2>> short_hist = {
        {5.4e7, 0.348}, {4.9e7, 0.296}, {4.3e7, 0.246}, {4.1e7, 0.238}};
    TORCH_CHECK(detect_gp_divergence(short_hist, 50, 0.238, 4.1e7, 0.238, 0.1, false) == GpDivergenceReason::kNone,
                "post-reset history shorter than window must not trigger divergence");
  }

  // 2. Rapid monotonic descent across a full 50-iter window: trailing mean exceeds the
  //    brand-new best (hpwl, overflow), yet the current iterate IS the best.
  {
    std::vector<std::array<double, 2>> rapid_descent;
    for (int i = 0; i < 46; ++i) {
      rapid_descent.push_back({5.4e7, 0.38 - 0.0005 * i});
    }
    rapid_descent.push_back({5.0e7, 0.30});
    rapid_descent.push_back({4.6e7, 0.27});
    rapid_descent.push_back({4.3e7, 0.25});
    rapid_descent.push_back({4.1e7, 0.238});
    TORCH_CHECK(detect_gp_divergence(rapid_descent, 50, 0.238, 4.1e7, 0.238, 0.1, false) == GpDivergenceReason::kNone,
                "monotonic descent reaching a new best (hpwl, overflow) must not trigger false divergence");
  }

  // 3. Genuine divergence: both HPWL and overflow rise substantially above best_metric.
  {
    std::vector<std::array<double, 2>> diverging;
    for (int i = 0; i < 50; ++i) {
      diverging.push_back({6.5e7 + 1e5 * i, 0.35 + 0.002 * i});
    }
    TORCH_CHECK(detect_gp_divergence(diverging, 50, 0.25, 4.0e7, 0.20, 0.1, false)
                    == GpDivergenceReason::kOverflowIncrease,
                "genuine overflow + HPWL increase above best_metric must trigger kOverflowIncrease");
  }

  // 4. Genuine plateau with elevated HPWL (under routability mode where kOverflowIncrease is skipped).
  {
    std::vector<std::array<double, 2>> plateau(50, {6.5e7, 0.35});
    TORCH_CHECK(detect_gp_divergence(plateau, 50, 0.25, 4.0e7, 0.20, 0.1, true)
                    == GpDivergenceReason::kOverflowPlateau,
                "genuine overflow plateau with elevated HPWL must trigger kOverflowPlateau");
  }

  // 5. Genuine oscillation with elevated HPWL.
  {
    std::vector<std::array<double, 2>> oscillating;
    for (int i = 0; i < 50; ++i) {
      oscillating.push_back({6.5e7, (i % 3 == 0) ? 0.22 : (0.30 + 0.05 * (i % 3))});
    }
    TORCH_CHECK(detect_gp_divergence(oscillating, 50, 0.25, 4.0e7, 0.20, 0.1, true)
                    == GpDivergenceReason::kOverflowFluctuate,
                "genuine overflow fluctuation with elevated HPWL must trigger kOverflowFluctuate");
  }

  return 0;
}

int check_lgamma_divergence_guard() {
  using ecc_placeopt::kMaxEarlyRescueDiscontinuityRefreshes;
  using ecc_placeopt::record_early_rescue_lgamma_discontinuity;
  using ecc_placeopt::should_stop_lgamma_divergence;

  // 1. Right after an early-stage entropy-injection / quad-penalty rescue at step 66,
  //    overflow is still above the 50-step-earlier value and HPWL jumped >2x above
  //    the pre-rescue clumped best_hpwl. Must NOT abort during the 50-step settling window.
  TORCH_CHECK(!should_stop_lgamma_divergence(68, 50, 67, 66, 0.9562, 0.9236, 1.582e8, 7.357e7),
              "must not abort on the first step after entropy-injection / quad-penalty rescue");
  TORCH_CHECK(!should_stop_lgamma_divergence(117, 50, 116, 66, 0.9562, 0.9236, 1.582e8, 7.357e7),
              "must enforce the full 50-step settling window after a mid-GP discontinuity");

  // 2. Once more than 50 Lgamma steps have elapsed since the discontinuity, genuine
  //    divergence (overflow rising above 50 steps ago AND HPWL > 2x best) must still stop.
  TORCH_CHECK(should_stop_lgamma_divergence(118, 50, 117, 66, 0.9562, 0.9236, 1.582e8, 7.357e7),
              "genuine post-settling divergence must still trigger early stop");

  // 3. Non-finite cur_hpwl or cur_overflow (+inf / NaN) must NEVER be suppressed,
  //    even during a post-discontinuity settling window.
  const double pos_inf = std::numeric_limits<double>::infinity();
  const double quiet_nan = std::numeric_limits<double>::quiet_NaN();
  TORCH_CHECK(should_stop_lgamma_divergence(68, 50, 67, 66, 0.9562, 0.9236, pos_inf, 7.357e7),
              "non-finite cur_hpwl (+inf) must immediately trigger early stop");
  TORCH_CHECK(should_stop_lgamma_divergence(68, 50, 67, 66, 0.9562, 0.9236, quiet_nan, 7.357e7),
              "non-finite cur_hpwl (NaN) must immediately trigger early stop");
  TORCH_CHECK(should_stop_lgamma_divergence(68, 50, 67, 66, pos_inf, 0.9236, 1.0e8, 7.357e7),
              "non-finite cur_overflow (+inf) must immediately trigger early stop");
  TORCH_CHECK(should_stop_lgamma_divergence(68, 50, 67, 66, quiet_nan, 0.9236, 1.0e8, 7.357e7),
              "non-finite cur_overflow (NaN) must immediately trigger early stop");

  // 4. With no discontinuity (-1), normal early-stop semantics are preserved.
  TORCH_CHECK(should_stop_lgamma_divergence(68, 50, 67, -1, 0.9562, 0.9236, 1.582e8, 7.357e7),
              "genuine divergence without a prior discontinuity must trigger early stop");
  TORCH_CHECK(!should_stop_lgamma_divergence(50, 50, 49, -1, 0.9562, 0.9236, 1.582e8, 7.357e7),
              "metrics_size <= lookback must not trigger early stop");
  TORCH_CHECK(!should_stop_lgamma_divergence(68, 50, 67, -1, 0.9000, 0.9236, 1.582e8, 7.357e7),
              "decreasing overflow must not trigger early stop");
  TORCH_CHECK(!should_stop_lgamma_divergence(68, 50, 67, -1, 0.9562, 0.9236, 1.40e8, 7.357e7),
              "HPWL <= 2x best_hpwl must not trigger early stop");
  TORCH_CHECK(!should_stop_lgamma_divergence(68, 50, 67, -1, 0.9562, 0.9236, 1.582e8, 0.0),
              "non-positive best_hpwl must not trigger early stop");
  TORCH_CHECK(!should_stop_lgamma_divergence(68, 50, 67, -1, 0.9562, quiet_nan, 1.582e8, 7.357e7),
              "non-finite prev_overflow reference must not falsely trigger early stop");

  // 5. Early-stage rescue discontinuity refresh cap: at most 2 refreshes per stage so
  //    repeated rescues on a hopeless design cannot defer divergence stop indefinitely.
  int64_t last_disc = -1;
  int64_t refresh_count = 0;
  TORCH_CHECK(kMaxEarlyRescueDiscontinuityRefreshes == 2, "expected default rescue refresh cap of 2");
  TORCH_CHECK(record_early_rescue_lgamma_discontinuity(66, last_disc, refresh_count)
                  && last_disc == 66 && refresh_count == 1,
              "first rescue must refresh discontinuity step");
  TORCH_CHECK(record_early_rescue_lgamma_discontinuity(117, last_disc, refresh_count)
                  && last_disc == 117 && refresh_count == 2,
              "second rescue must refresh discontinuity step");
  TORCH_CHECK(!record_early_rescue_lgamma_discontinuity(168, last_disc, refresh_count)
                  && last_disc == 117 && refresh_count == 2,
              "third rescue must be capped and keep previous discontinuity step");
  TORCH_CHECK(should_stop_lgamma_divergence(169, 50, 168, last_disc, 0.96, 0.92, 1.6e8, 7.3e7),
              "after rescue refresh cap is exhausted, divergence stop must fire");

  return 0;
}

}  // namespace

int main() {
  int failures = 0;
  for (bool use_bb : {false, true}) {
    for (double slope : {0.0, 0.05, 1.0}) failures += check(use_bb, slope);
    try {
      failures += check_rebase_and_refresh(use_bb);
    } catch (const std::exception& error) {
      std::fprintf(stderr, "use_bb=%d: rebase/refresh failure: %s\n", use_bb, error.what());
      ++failures;
    }
  }
  try {
    failures += check_gp_divergence_guard();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "gp divergence guard failure: %s\n", error.what());
    ++failures;
  }
  try {
    failures += check_lgamma_divergence_guard();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "lgamma divergence guard failure: %s\n", error.what());
    ++failures;
  }
  return failures != 0;
}
