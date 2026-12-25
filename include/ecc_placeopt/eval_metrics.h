#pragma once

/// @file eval_metrics.h
/// @brief dreamplace/EvalMetrics.py, placement and fixed-master timing fields.
///
/// Fields that are None in Python are undefined tensors or empty optionals. Routability,
/// L-shape and sizing observability fields are not migrated yet; they belong
/// to the phases that produce them.

#include <torch/torch.h>
#include <ecc_placeopt/params.h>

#include <array>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace ecc_placeopt {

/// PlaceObj.timing_metric_snapshot and EvalMetrics' timing fields.
struct TimingMetricSnapshot {
  std::optional<double> wns, tns, ws, ts, max_slew_violation, max_load_cap_violation;
  std::optional<double> timing_grad_ratio, timing_grad_raw_ratio, timing_grad_weight, timing_grad_target_ratio;
  std::optional<double> timing_objective, slew_violation, cap_violation, leakage;
  Params::Json hold_timing;
  Params::Json to_json() const;
  void update(const TimingMetricSnapshot& snapshot);
};

struct EvalMetrics {
  using Op = std::function<torch::Tensor(const torch::Tensor&)>;
  using OverflowOp = std::function<std::pair<torch::Tensor, torch::Tensor>(const torch::Tensor&)>;

  explicit EvalMetrics(std::optional<int64_t> iteration = std::nullopt,
                       std::optional<std::array<int64_t, 3>> detailed_step = std::nullopt)
      : iteration(iteration), detailed_step(detailed_step) {}

  /// evaluate(placedb, ops, var, data_collections) under no_grad. Only the
  /// ops present are evaluated, as with the Python dict. movable_area is
  /// movable_area_for_metrics(data_collections, placedb).
  void evaluate(const std::map<std::string, Op>& ops, const OverflowOp& overflow_op, const torch::Tensor& var,
                double movable_area);

  /// __str__ for the fields above.
  std::string str() const;

  std::optional<int64_t> iteration;
  std::optional<std::array<int64_t, 3>> detailed_step;
  torch::Tensor objective, wirelength, density, density_weight, hpwl, overflow, max_density, gamma;
  TimingMetricSnapshot timing;
  std::optional<int64_t> nvp;
  double eval_time = 0;
};

}  // namespace ecc_placeopt
