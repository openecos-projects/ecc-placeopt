// Port of the L-shape part of dreamplace/PlaceObj.py and of
// ops/routability/l_shape_gradient.py:
//   PlaceObj.__init__ L-shape members                       :1180-1232
//   reset_l_shape_weight_state / start_l_shape_weight_controller /
//     _compute_l_shape_target_weight / init_l_shape_routability
//     / l_shape_routability_obj                              :2401-2660
//   PreconditionOp.apply_components / _apply_gradient_masks_only (no fence
//     regions)                                               :777-794, 9258-9348
//   apply_l_shape_gradient (no filler reverse force / pseudo wire)
// The telemetry and gradient diagnostics are not ported.

#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/runtime_profile.h>

#include <iostream>
#include <stdexcept>

namespace ecc_placeopt {

namespace {

torch::Tensor norm2(const torch::Tensor& x) {
  return torch::linalg_vector_norm(x, 2, c10::nullopt, false, c10::nullopt);
}

}  // namespace

void PlaceObj::reset_l_shape_weight_state() {
  l_shape_routability_weight.fill_(l_shape_routability_weight_init);
  l_shape_weight_initialized = false;
  l_shape_weight_last_update_iter.reset();
  if (!cfg_.l_shape.l_shape_preserve_weight_anchor) {
    l_shape_weight_anchor.reset();
  }
}

void PlaceObj::start_l_shape_weight_controller(int64_t iteration) {
  l_shape_outer_iteration = iteration;
  l_shape_weight_initialized = false;
  l_shape_weight_last_update_iter.reset();
  if (!cfg_.l_shape.l_shape_preserve_weight_anchor) {
    l_shape_weight_anchor.reset();
  }
  l_shape_routability_weight.fill_(l_shape_routability_weight_init);
}

void PlaceObj::init_l_shape_routability(double wire_width, int64_t num_bins_x_, int64_t num_bins_y_,
                                        const ops::LShapeTargets& targets) {
  if (l_shape_routability_op) {
    l_shape_routability_op->update_targets(targets);
    use_l_shape_routability = true;
    return;
  }
  l_shape_routability_op = std::make_unique<ops::LShapeRoutabilityOp>(placedb_, cfg_, wire_width, num_bins_x_, num_bins_y_, targets);
  use_l_shape_routability = true;
}

torch::Tensor PlaceObj::apply_l_shape_gradient(const torch::Tensor& pos, torch::Tensor obj, const torch::Tensor& wirelength_grad_raw) {
  ECC_PLACEOPT_PROFILE_SCOPE("gp.obj.l_shape");
  if (l_shape_grad_target_ratio <= 1e-9) {
    (*precondition)(pos.mutable_grad(), density_weight, star_curvature(pos));
    return obj;
  }
  auto& grad = pos.mutable_grad();
  auto base_grad_raw = grad.detach().clone();
  std::optional<double> wirelength_grad_norm_value;
  if (wirelength_grad_raw.defined()) wirelength_grad_norm_value = norm2(wirelength_grad_raw.detach().to(torch::kFloat32)).item<double>();
  grad.zero_();
  // l_shape_routability_obj
  torch::Tensor l_shape_cost;
  {
    ECC_PLACEOPT_PROFILE_SCOPE("gp.l_shape.forward");
    l_shape_cost = l_shape_routability_op->forward(pos, *op_collections_.steiner_topo_op, *op_collections_.pin_pos_op);
  }
  {
    ECC_PLACEOPT_PROFILE_SCOPE("gp.l_shape.backward");
    l_shape_cost.backward();
  }
  auto l_shape_grad_raw = grad.detach().clone();
  {
    torch::NoGradGuard no_grad;
    const int64_t num_mov_g = placedb_.num_movable_nodes();
    const int64_t num_all_g = placedb_.num_nodes();
    if (l_shape_grad_raw.numel() >= num_all_g + num_mov_g && num_mov_g > 0) {
      last_l_shape_mov_raw_grad_norm =
          torch::hypot(l_shape_grad_raw.slice(0, 0, num_mov_g),
                       l_shape_grad_raw.slice(0, num_all_g, num_all_g + num_mov_g))
              .detach();
    }
  }
  const double l_shape_grad_raw_norm_value = norm2(l_shape_grad_raw).item<double>();
  // precondition_op.apply_components([base, l_shape], density_weight): one
  // shared preconditioner and one state step
  torch::Tensor base_grad, l_shape_grad;
  {
    ECC_PLACEOPT_PROFILE_SCOPE("gp.l_shape.precondition");
    torch::NoGradGuard no_grad;
    base_grad = base_grad_raw.clone();
    l_shape_grad = l_shape_grad_raw.clone();
    precondition->apply_components({&base_grad, &l_shape_grad}, density_weight, star_curvature(pos));
  }
  const double base_grad_norm_value = norm2(base_grad).item<double>();
  const double reference_grad_norm_value = wirelength_grad_norm_value.value_or(base_grad_norm_value);
  grad.detach().copy_(l_shape_grad);

  double current_weight = l_shape_routability_weight.item<double>();
  double weight_max = l_shape_weight_max;
  if (l_shape_weight_anchor && l_shape_weight_max_multiplier > 0.0) {
    weight_max = std::min(weight_max, *l_shape_weight_anchor * l_shape_weight_max_multiplier);
  }
  // raw l_shape_grad_norm * weight ~ target_ratio * raw wirelength_grad_norm.
  // Adapt at most once per accepted outer iteration so line-search backtracking
  // and LR finite-difference probes evaluate a stationary objective.
  const bool already_updated_this_iter =
      l_shape_weight_initialized &&
      (!l_shape_outer_iteration.has_value() ||
       (l_shape_weight_last_update_iter.has_value() &&
        *l_shape_weight_last_update_iter == *l_shape_outer_iteration));
  if (!already_updated_this_iter && l_shape_grad_raw_norm_value > 1e-10 && reference_grad_norm_value > 1e-10) {
    // _compute_l_shape_target_weight
    const double target_weight =
        (reference_grad_norm_value <= 1e-10 || l_shape_grad_raw_norm_value <= 1e-10)
            ? 0.0
            : l_shape_grad_target_ratio * reference_grad_norm_value / (l_shape_grad_raw_norm_value + 1e-12);
    const double old_weight = current_weight;
    const bool initializing = !l_shape_weight_initialized;
    double new_weight;
    if (initializing) {
      new_weight = target_weight;
      l_shape_weight_initialized = true;
      std::clog << "L-shape weight auto-initialized: " << new_weight << " (wirelength_grad=" << reference_grad_norm_value
                << ", l_shape_grad=" << l_shape_grad_raw_norm_value << ")\n";
    } else {
      new_weight = (1 - l_shape_weight_momentum) * old_weight + l_shape_weight_momentum * target_weight;
    }
    if (new_weight > target_weight) new_weight = target_weight;
    if (new_weight > weight_max) new_weight = weight_max;
    new_weight = std::max(l_shape_weight_min, std::min(weight_max, new_weight));
    if (initializing) {
      if (!l_shape_weight_anchor || !cfg_.l_shape.l_shape_preserve_weight_anchor) {
        l_shape_weight_anchor = new_weight;
      } else {
        l_shape_weight_anchor = std::min(*l_shape_weight_anchor, new_weight);
      }
    }
    if (l_shape_outer_iteration.has_value()) {
      l_shape_weight_last_update_iter = *l_shape_outer_iteration;
    }
    current_weight = new_weight;
    l_shape_routability_weight.fill_(current_weight);
    grad.detach().mul_(current_weight);
  } else {
    grad.detach().mul_(current_weight);
  }
  // l_shape_cost * weight.item(): a Python float factor
  auto l_shape_weighted = l_shape_cost * l_shape_routability_weight.item<double>();
  obj = obj + l_shape_weighted;
  grad.detach().add_(base_grad);
  // _apply_gradient_masks_only: keep fixed physical nodes zero
  {
    torch::NoGradGuard no_grad;
    const int64_t num_nodes = placedb_.num_nodes();
    const int64_t num_movable = placedb_.num_movable_nodes();
    const int64_t num_physical = placedb_.num_physical_nodes;
    grad.slice(0, num_movable, num_physical).fill_(0);
    grad.slice(0, num_nodes + num_movable, num_nodes + num_physical).fill_(0);
  }
  return obj;
}

}  // namespace ecc_placeopt
