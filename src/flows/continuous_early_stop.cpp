// Port of flows/continuous_early_stop.py: fixed-master continuous size-only
// best-state selection and restore. Patience/discrete-state restore remain
// guarded by the flow that owns them.
#include <ecc_placeopt/flows/continuous_early_stop.h>

#include <algorithm>
#include <cmath>

namespace ecc_placeopt::flows {

ContinuousSizingState ContinuousSizingState::snapshot() const {
  const auto copy = [](const torch::Tensor& tensor) {
    return tensor.defined() ? tensor.detach().clone() : torch::Tensor();
  };
  return {copy(size_parameter), copy(vt_logits), copy(effective_initial_size)};
}

ContinuousBestState::ContinuousBestState(bool restore_best, double min_delta)
    : restore_best_(restore_best), min_delta_(std::max(0., min_delta)) {}

void ContinuousBestState::observe(std::optional<double> loss, int64_t iteration,
                                  ContinuousSizingState evaluated_state) {
  if (!restore_best_ || !loss || !std::isfinite(*loss)) return;
  if (!best_loss_ || *loss < *best_loss_ - min_delta_) {
    best_loss_ = loss;
    best_iteration_ = iteration;
    best_state_ = std::move(evaluated_state);
  }
}

bool ContinuousBestState::restore(const ContinuousSizingState& live) const {
  if (!restore_best_ || !best_state_) return false;
  torch::NoGradGuard no_grad;
  const auto copy = [](const torch::Tensor& target, const torch::Tensor& source) {
    if (!target.defined() || !source.defined()) return;
    TORCH_CHECK(target.sizes() == source.sizes(), "continuous best-state tensor shape changed");
    target.copy_(source.to(target.options()));
  };
  copy(live.size_parameter, best_state_->size_parameter);
  copy(live.vt_logits, best_state_->vt_logits);
  copy(live.effective_initial_size, best_state_->effective_initial_size);
  return true;
}

}  // namespace ecc_placeopt::flows
