// Port of dreamplace/NesterovAcceleratedGradientOptimizer.py:
//   __init__, _bound_step_size, step, step_nobb, step_bb   :25-355
// Not ported: rebase_objective_state, refresh_objective_state (joint and
// alternating flows), __setstate__ (pickling).
//
// Python group['lr'] starts as the Python float lr and becomes a 0-dim
// tensor once NonLinearPlace sets the estimated learning rate. Arithmetic
// with a float and with a 0-dim tensor gives the same float32 results, but
// both forms are kept so _bound_step_size builds initial_step from the same
// value Python does. Tensor.norm(p) on CPU calls torch.linalg.vector_norm,
// so norm() below does too.

#include <ecc_placeopt/nesterov_accelerated_gradient_optimizer.h>

#include <cmath>
#include <stdexcept>

namespace ecc_placeopt {

namespace {

torch::Tensor norm(const torch::Tensor& x, double p) {
  return torch::linalg_vector_norm(x, p, c10::nullopt, false, c10::nullopt);
}

}  // namespace

NesterovAcceleratedGradientOptimizer::NesterovAcceleratedGradientOptimizer(torch::Tensor param_, double lr,
                                                                           ObjAndGradFn obj_and_grad_fn_,
                                                                           ConstraintFn constraint_fn_, bool use_bb_,
                                                                           std::optional<double> max_step_size_)
    : param(std::move(param_)),
      lr_value(lr),
      obj_and_grad_fn(std::move(obj_and_grad_fn_)),
      constraint_fn(std::move(constraint_fn_)),
      use_bb(use_bb_),
      max_step_size(max_step_size_) {
  if (lr < 0.0) throw std::invalid_argument("Invalid learning rate: " + std::to_string(lr));
  if (max_step_size && *max_step_size <= 0.0) {
    throw std::invalid_argument("Invalid max_step_size: " + std::to_string(*max_step_size));
  }
}

torch::Tensor NesterovAcceleratedGradientOptimizer::lr() const {
  return lr_tensor.defined() ? lr_tensor : torch::scalar_tensor(*lr_value, torch::kDouble);
}

torch::Tensor NesterovAcceleratedGradientOptimizer::bound_step_size(const torch::Tensor& step_size) const {
  // torch.as_tensor(group["lr"], dtype=step_size.dtype)
  auto initial_step =
      lr_tensor.defined() ? lr_tensor.to(step_size.options()) : torch::scalar_tensor(*lr_value, step_size.options());
  auto bounded = torch::where(torch::isfinite(step_size) & (step_size > 0), step_size, initial_step);
  if (max_step_size) bounded = torch::clamp(bounded, 0.0, *max_step_size);
  return bounded;
}

void NesterovAcceleratedGradientOptimizer::zero_grad() {
  if (param.grad().defined()) {
    param.mutable_grad().detach_();
    param.mutable_grad().zero_();
  }
}

NesterovAcceleratedGradientOptimizer::RebaseSummary
NesterovAcceleratedGradientOptimizer::rebase_objective_state(const std::string& reason) {
  // Python's optimizer has one list entry per parameter.  ECC deliberately
  // keeps one live position tensor, so rebase the same fields directly.
  RebaseSummary summary{reason, param.defined() ? 1 : 0, obj_eval_count};
  if (!param.defined()) return summary;

  torch::NoGradGuard no_grad;
  u_k = param.detach().clone();
  // Keep the live parameter as the new reference point.  This alias is
  // intentional: the next step must update the caller's position tensor.
  v_k = param;
  g_k = torch::Tensor();
  obj_k = torch::Tensor();
  a_k = torch::Tensor();
  alpha_k = torch::Tensor();
  v_k_1 = torch::Tensor();
  g_k_1 = torch::Tensor();
  obj_k_1 = torch::Tensor();
  v_kp1 = torch::Tensor();

  // Python creates a zero gradient sentinel when the parameter has no grad;
  // this keeps the next optimizer step eligible after a topology/objective
  // lease change.
  if (!param.grad().defined()) {
    param.mutable_grad() = torch::zeros_like(param);
  } else {
    param.mutable_grad().detach_();
    param.mutable_grad().zero_();
  }
  return summary;
}

NesterovAcceleratedGradientOptimizer::RefreshSummary
NesterovAcceleratedGradientOptimizer::refresh_objective_state(const std::string& reason) {
  RefreshSummary summary{reason, {}};
  if (!g_k.defined()) return summary;
  auto reference = v_k.defined() ? v_k : param;
  TORCH_CHECK(reference.defined(), "cannot refresh an undefined Nesterov reference point");
  auto [objective, gradient] = obj_and_grad_fn(reference);
  TORCH_CHECK(gradient.defined(), "objective refresh returned an undefined gradient");
  auto previous_norm = torch::linalg_vector_norm(g_k, 2).clamp_min(1e-12);
  auto relative = torch::linalg_vector_norm(gradient.detach() - g_k, 2) / previous_norm;
  summary.relative_gradient_changes.push_back(relative.item<double>());
  {
    torch::NoGradGuard no_grad;
    g_k.copy_(gradient.detach());
    obj_k.copy_(objective.detach());
  }
  ++obj_eval_count;
  return summary;
}

namespace {

torch::Tensor clone_defined(const torch::Tensor& t) { return t.defined() ? t.detach().clone() : torch::Tensor(); }

}  // namespace

NesterovAcceleratedGradientOptimizer::State NesterovAcceleratedGradientOptimizer::state_dict() const {
  return {lr_value, clone_defined(lr_tensor), clone_defined(u_k), clone_defined(v_k), clone_defined(g_k),
          clone_defined(obj_k), clone_defined(a_k), clone_defined(alpha_k), clone_defined(v_k_1), clone_defined(g_k_1),
          clone_defined(obj_k_1), clone_defined(v_kp1), obj_eval_count};
}

void NesterovAcceleratedGradientOptimizer::load_state_dict(const State& state) {
  // load_state_dict deep-copies the saved groups and keeps the live params.
  if (state.v_k.defined()) throw std::invalid_argument("loading a Nesterov state with v_k is not migrated");
  lr_value = state.lr_value;
  lr_tensor = clone_defined(state.lr_tensor);
  u_k = clone_defined(state.u_k);
  v_k = torch::Tensor();
  g_k = clone_defined(state.g_k);
  obj_k = clone_defined(state.obj_k);
  a_k = clone_defined(state.a_k);
  alpha_k = clone_defined(state.alpha_k);
  v_k_1 = clone_defined(state.v_k_1);
  g_k_1 = clone_defined(state.g_k_1);
  obj_k_1 = clone_defined(state.obj_k_1);
  v_kp1 = clone_defined(state.v_kp1);
  obj_eval_count = state.obj_eval_count;
}

void NesterovAcceleratedGradientOptimizer::step() {
  if (use_bb) {
    step_bb();
  } else {
    step_nobb();
  }
}

void NesterovAcceleratedGradientOptimizer::step_nobb() {
  if (!param.grad().defined()) return;
  if (!u_k.defined()) u_k = param.detach().clone();
  // Directly use p as v_k to save memory.
  if (!v_k.defined()) v_k = param;
  if (!g_k.defined()) {
    auto [obj, grad] = obj_and_grad_fn(v_k);
    g_k = grad.detach().clone();  // must clone
    obj_k = obj.detach().clone();
  }
  if (!a_k.defined()) {
    a_k = torch::ones({1}, g_k.options());
    v_k_1 = torch::zeros_like(v_k).requires_grad_(true);
    {
      torch::NoGradGuard no_grad;
      v_k_1.copy_(v_k.detach() - (lr_tensor.defined() ? lr_tensor * g_k : g_k * *lr_value));
    }
    auto [obj, grad] = obj_and_grad_fn(v_k_1);
    g_k_1 = grad.detach();
    obj_k_1 = obj.detach().clone();
  }
  torch::NoGradGuard no_grad;
  if (!alpha_k.defined()) {
    alpha_k = bound_step_size(norm(v_k.detach() - v_k_1.detach(), 2) / norm(g_k - g_k_1, 2));
  }
  alpha_k.copy_(bound_step_size(alpha_k));

  if (!v_kp1.defined()) v_kp1 = torch::zeros_like(v_k).requires_grad_(true);

  // line search with alpha_k as hint
  auto a_kp1 = (1 + (4 * a_k.pow(2) + 1).sqrt()) / 2;
  auto coef = (a_k - 1) / a_kp1;
  int backtrack_cnt = 0;
  const int max_backtrack_cnt = 10;

  torch::Tensor u_kp1, f_kp1, g_kp1;
  while (true) {
    u_kp1 = v_k.detach() - alpha_k * g_k;
    v_kp1.detach().copy_(u_kp1 + coef * (u_kp1 - u_k));
    // make sure v_kp1 subjects to constraints
    // g_kp1 must correspond to v_kp1
    constraint_fn(v_kp1);

    {
      torch::AutoGradMode enable_grad(true);
      std::tie(f_kp1, g_kp1) = obj_and_grad_fn(v_kp1);
    }

    auto alpha_kp1 =
        torch::sqrt(torch::sum((v_kp1.detach() - v_k.detach()).pow(2)) / torch::sum((g_kp1.detach() - g_k).pow(2)));
    alpha_kp1 = bound_step_size(alpha_kp1);
    backtrack_cnt += 1;
    obj_eval_count += 1;
    if ((alpha_kp1 > 0.95 * alpha_k).item<bool>() || backtrack_cnt >= max_backtrack_cnt) {
      alpha_k.copy_(alpha_kp1);
      break;
    }
    alpha_k.copy_(alpha_kp1);
  }

  v_k_1.detach().copy_(v_k.detach());
  g_k_1.copy_(g_k);
  obj_k_1.copy_(obj_k);

  u_k.copy_(u_kp1);
  v_k.detach().copy_(v_kp1.detach());
  g_k.copy_(g_kp1.detach());
  obj_k.copy_(f_kp1.detach());
  a_k.copy_(a_kp1);
}

void NesterovAcceleratedGradientOptimizer::step_bb() {
  if (!param.grad().defined()) return;
  if (!u_k.defined()) {
    u_k = param.detach().clone();
    v_k = param;
  }
  // g_k and g_k_1 are locals here; Python does not store them in the group.
  auto [obj_k_new, g_k] = obj_and_grad_fn(v_k);
  obj_k = obj_k_new.detach().clone();
  if (!a_k.defined()) {
    a_k = torch::ones({1}, g_k.options());
    v_k_1 = torch::zeros_like(v_k).requires_grad_(true);
    torch::NoGradGuard no_grad;
    v_k_1.copy_(v_k.detach() - (lr_tensor.defined() ? lr_tensor * g_k : g_k * *lr_value));
  }
  auto [obj_k_1_new, g_k_1] = obj_and_grad_fn(v_k_1);
  obj_k_1 = obj_k_1_new.detach().clone();
  torch::NoGradGuard no_grad;
  if (!v_kp1.defined()) v_kp1 = torch::zeros_like(v_k).requires_grad_(true);
  if (!alpha_k.defined()) {
    alpha_k = bound_step_size(norm(v_k.detach() - v_k_1.detach(), 2) / norm(g_k - g_k_1, 2));
  }
  alpha_k.copy_(bound_step_size(alpha_k));
  // line search with alpha_k as hint
  auto a_kp1 = (1 + (4 * a_k.pow(2) + 1).sqrt()) / 2;
  auto coef = (a_k - 1) / a_kp1;
  auto s_k = v_k.detach() - v_k_1.detach();
  auto y_k = g_k - g_k_1;
  // bb_long_step_size is computed but unused in Python.
  auto bb_short_step_size = s_k.dot(y_k) / y_k.dot(y_k);
  auto lip_step_size = norm(s_k, 2) / norm(y_k, 2);
  // bb_short if > 0 else min(lip, alpha_k): Python min() keeps the first
  // argument on ties.
  torch::Tensor step_size;
  if ((bb_short_step_size > 0).item<bool>()) {
    step_size = bb_short_step_size;
  } else {
    step_size = (alpha_k < lip_step_size).item<bool>() ? alpha_k : lip_step_size;
  }
  step_size = bound_step_size(step_size);

  // one step
  auto u_kp1 = v_k.detach() - step_size * g_k;
  v_kp1.detach().copy_(u_kp1 + coef * (u_kp1 - u_k));
  constraint_fn(v_kp1);
  obj_eval_count += 1;

  v_k_1.detach().copy_(v_k.detach());
  alpha_k.copy_(step_size);
  u_k.copy_(u_kp1);
  v_k.detach().copy_(v_kp1.detach());
  a_k.copy_(a_kp1);
}

}  // namespace ecc_placeopt
