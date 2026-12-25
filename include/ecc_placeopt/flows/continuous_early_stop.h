#pragma once

#include <torch/torch.h>

#include <optional>

namespace ecc_placeopt::flows {

/// Continuous size-only state associated with an evaluated objective.
/// Masters remain fixed in this flow; discrete sizing/buffering owners keep
/// their own commit and rollback state.
struct ContinuousSizingState {
  torch::Tensor size_parameter, vt_logits, effective_initial_size;
  ContinuousSizingState snapshot() const;
};

/// continuous_early_stop.py's restore-best policy without patience stopping.
/// Adam supplies the state before its update, since that state produced the
/// recorded loss. Restore is required even when the iteration budget expires.
class ContinuousBestState {
 public:
  ContinuousBestState(bool restore_best, double min_delta);
  bool enabled() const { return restore_best_; }
  void observe(std::optional<double> loss, int64_t iteration, ContinuousSizingState evaluated_state);
  bool restore(const ContinuousSizingState& live) const;
  std::optional<double> best_loss() const { return best_loss_; }
  std::optional<int64_t> best_iteration() const { return best_iteration_; }

 private:
  bool restore_best_;
  double min_delta_;
  std::optional<double> best_loss_;
  std::optional<int64_t> best_iteration_;
  std::optional<ContinuousSizingState> best_state_;
};

}  // namespace ecc_placeopt::flows
