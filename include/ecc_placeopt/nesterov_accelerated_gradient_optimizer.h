#pragma once

/// @file nesterov_accelerated_gradient_optimizer.h
/// @brief dreamplace/NesterovAcceleratedGradientOptimizer.py: e-place
/// algorithm 2 (Nesterov with line search), with or without
/// Barzilai-Borwein step sizes.
///
/// Python keeps the state in torch.optim param_groups with one list entry
/// per parameter; ECC always optimizes a single position tensor
/// ("Only parameters with single tensor is supported"), so the state here
/// holds one tensor per field. Undefined tensors stand for empty lists.
/// Objective-state rebase/refresh is kept as an explicit lease operation for
/// flows that replace timing/topology data while retaining the live position.

#include <torch/torch.h>

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ecc_placeopt {

class NesterovAcceleratedGradientOptimizer {
 public:
  /// (objective, gradient) of a position; the gradient is pos.grad.
  using ObjAndGradFn = std::function<std::pair<torch::Tensor, torch::Tensor>(const torch::Tensor&)>;
  using ConstraintFn = std::function<void(const torch::Tensor&)>;

  NesterovAcceleratedGradientOptimizer(torch::Tensor param, double lr, ObjAndGradFn obj_and_grad_fn,
                                       ConstraintFn constraint_fn, bool use_bb = true,
                                       std::optional<double> max_step_size = std::nullopt);

  void step();
  void step_nobb();
  void step_bb();

  /// optimizer.zero_grad(set_to_none=False)
  void zero_grad();

  /// copy.deepcopy(optimizer.state_dict()) and optimizer.load_state_dict(state):
  /// the param group fields (lr and the Nesterov lists), cloned.
  struct State {
    std::optional<double> lr_value;
    torch::Tensor lr_tensor, u_k, v_k, g_k, obj_k, a_k, alpha_k, v_k_1, g_k_1, obj_k_1, v_kp1;
    int64_t obj_eval_count = 0;
  };

  /// Summary returned by rebase_objective_state. ECC owns one position
  /// tensor, so parameter_count is either one or zero.
  struct RebaseSummary {
    std::string reason;
    int64_t parameter_count = 0;
    int64_t obj_eval_count = 0;
  };

  /// Summary returned by refresh_objective_state. One entry is emitted when
  /// cached objective history exists; an uninitialized optimizer returns an
  /// empty vector without evaluating the objective.
  struct RefreshSummary {
    std::string reason;
    std::vector<double> relative_gradient_changes;
  };

  /// Re-anchor the Nesterov history at the current position after the
  /// objective/topology has changed. The position itself is not moved.
  RebaseSummary rebase_objective_state(const std::string& reason);

  /// Refresh the cached gradient/objective at the current Nesterov reference
  /// point while retaining momentum and step-size state.
  RefreshSummary refresh_objective_state(const std::string& reason);

  State state_dict() const;
  void load_state_dict(const State& state);

  /// param_groups[0]: lr is a Python float until the learning-rate
  /// estimate replaces it with a 0-dim tensor.
  torch::Tensor param;
  std::optional<double> lr_value;
  torch::Tensor lr_tensor;
  torch::Tensor u_k, v_k, g_k, obj_k, a_k, alpha_k, v_k_1, g_k_1, obj_k_1, v_kp1;
  int64_t obj_eval_count = 0;

  ObjAndGradFn obj_and_grad_fn;
  ConstraintFn constraint_fn;
  bool use_bb;
  std::optional<double> max_step_size;

 private:
  /// Bound the scalar Nesterov/BB step while preserving its device/dtype.
  torch::Tensor bound_step_size(const torch::Tensor& step_size) const;
  /// group['lr'] as a scalar for tensor arithmetic.
  torch::Tensor lr() const;
};

}  // namespace ecc_placeopt
