// ops/timing_propagation/action_cell_aat.py (_ActionCellAatContribution,
// _deferred_action_values, _target_rows, apply_action_cell_aat,
// refresh_action_valid_instances) and action_non_unate.py
// (interpolate_non_unate). CPU kernels: cell_aat_action_backward_cpu and
// cell_aat_action_values_cpu.

#include <ecc_placeopt/ops/timing_propagation/action_cell_aat.h>
#include <ecc_placeopt/ops/timing_propagation/discrete_actions.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include "timing_propagation/src/timing_cpu_bindings.h"

namespace ecc_placeopt::ops {

namespace {

using torch::indexing::Slice;

/// _ActionCellAatContribution: zero-valued forward whose backward queries
/// only active adjoint arcs.
struct ActionCellAatContribution : torch::autograd::Function<ActionCellAatContribution> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& arcs, const torch::Tensor& beta,
                                const torch::Tensor& current, const torch::Tensor& target_arc_ids, const torch::Tensor& target_senses,
                                const torch::Tensor& valid_arcs, const torch::Tensor& inst_ids,
                                const std::array<torch::Tensor, 6>& pins, const std::vector<torch::Tensor>& tables, bool smooth,
                                double alpha, int64_t num_instances, DiscreteActionContext* context, const torch::Tensor& global_rows,
                                const torch::Tensor& cap_delta_r, const torch::Tensor& cap_delta_f) {
    std::vector<torch::Tensor> saved{arcs, beta, current, target_arc_ids, target_senses, valid_arcs, inst_ids,
                                     pins[0], pins[1], pins[2], pins[3], pins[4], pins[5], global_rows, cap_delta_r, cap_delta_f};
    saved.insert(saved.end(), tables.begin(), tables.end());
    ctx->save_for_backward(saved);
    ctx->saved_data["smooth"] = smooth;
    ctx->saved_data["alpha"] = alpha;
    ctx->saved_data["num_instances"] = num_instances;
    ctx->saved_data["context"] = reinterpret_cast<int64_t>(context);
    ctx->saved_data["has_rows"] = global_rows.defined();
    return torch::zeros_like(current);
  }

  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list gradients) {
    auto s = ctx->get_saved_variables();
    std::vector<torch::Tensor> tables(s.begin() + 16, s.begin() + 36);
    auto result = ::cell_aat_action_backward_cpu(
        s[0].to(torch::kLong).contiguous(), s[3].to(torch::kLong).contiguous(), s[4].to(torch::kLong).contiguous(),
        s[5].to(torch::kBool).contiguous(), s[6].to(torch::kLong).contiguous(), s[2].contiguous(), gradients[0].contiguous(),
        s[7].contiguous(), s[8].contiguous(), s[9].contiguous(), s[10].contiguous(), s[11].contiguous(), s[12].contiguous(),
        s[14].contiguous(), s[15].contiguous(), tables, ctx->saved_data["num_instances"].toInt(),
        ctx->saved_data["smooth"].toBool(), ctx->saved_data["alpha"].toDouble());
    auto* context = reinterpret_cast<DiscreteActionContext*>(ctx->saved_data["context"].toInt());
    if (context) {
      context->native_action_backward_used = true;
      if (ctx->saved_data["has_rows"].toBool()) {
        auto rows = s[13].to(result[1].device(), torch::kLong);
        context->valid_arcs.index_put_({rows}, context->valid_arcs.index({rows}) & result[1]);
      }
    }
    torch::autograd::variable_list grads(21);
    grads[1] = result[0];
    return grads;
  }
};

/// Python's autograd Function takes the 20 table tensors as one tuple; the
/// C++ Function above saves them the same way. The pins are passed through
/// apply() individually so the saved tensors keep their version checks.
torch::Tensor contribution(const torch::Tensor& arcs, const torch::Tensor& beta, const torch::Tensor& current,
                           const torch::Tensor& target_arc_ids, const torch::Tensor& target_senses, const torch::Tensor& valid_arcs,
                           const torch::Tensor& inst_ids, const std::array<torch::Tensor, 6>& pins,
                           const std::vector<torch::Tensor>& tables, bool smooth, double alpha, DiscreteActionContext* context,
                           const torch::Tensor& global_rows, const torch::Tensor& cap_delta_r, const torch::Tensor& cap_delta_f) {
  return ActionCellAatContribution::apply(arcs, beta, current, target_arc_ids, target_senses, valid_arcs, inst_ids, pins, tables,
                                          smooth, alpha, beta.size(0), context, global_rows, cap_delta_r, cap_delta_f);
}

torch::Tensor cell(const torch::Tensor& arcs, const std::array<torch::Tensor, 6>& pins, const std::vector<torch::Tensor>& tables,
                   bool smooth, double alpha) {
  return cell_aat_native(arcs, pins, tables, smooth, alpha);
}

/// _target_rows
torch::Tensor target_rows(const torch::Tensor& arcs, const torch::Tensor& target_arc_ids, const torch::Tensor& target_senses) {
  const int64_t actions = target_arc_ids.size(1), n = arcs.size(0), cols = arcs.size(1);
  if (n == 0) return arcs.unsqueeze(1).expand({0, actions, cols}).reshape({0, cols});
  auto rows = arcs.unsqueeze(1).expand({n, actions, cols}).clone();
  auto valid = target_arc_ids >= 0;
  rows.index_put_({Slice(), Slice(), 3}, torch::where(valid, target_arc_ids.to(torch::kLong), arcs.select(1, 3).unsqueeze(1)));
  rows.index_put_({Slice(), Slice(), 4}, torch::where(valid, target_senses.to(torch::kLong), arcs.select(1, 4).unsqueeze(1)));
  return rows.reshape({-1, cols});
}

/// action_non_unate.interpolate_non_unate
torch::Tensor interpolate_non_unate(const torch::Tensor& arcs, const std::array<torch::Tensor, 6>& pins,
                                    const std::vector<torch::Tensor>& tables, bool smooth, double alpha,
                                    const torch::Tensor& target_rows_ids, const torch::Tensor& valid, const torch::Tensor& inst,
                                    const torch::Tensor& beta, bool base_point) {
  std::vector<torch::Tensor> branches;
  for (const int64_t sense : {1, -1}) {
    auto signed_arcs = arcs.clone();
    signed_arcs.select(1, 4).fill_(sense);
    auto current = cell(signed_arcs, pins, tables, smooth, alpha);
    auto result = current.slice(1, 0, 4);
    for (int64_t action = 0; action < beta.size(1); ++action) {
      auto target = signed_arcs.clone();
      target.select(1, 3).copy_(torch::where(valid.select(1, action), target_rows_ids.select(1, action), arcs.select(1, 3)));
      auto values = cell(target, pins, tables, smooth, alpha);
      auto weight = beta.index({inst.clamp_min(0), action}) * valid.select(1, action) * (inst >= 0);
      result = result + weight.unsqueeze(1) * (values.slice(1, 0, 4) - current.slice(1, 0, 4));
    }
    branches.push_back(result);
  }
  auto merged = smooth ? torch::logaddexp(branches[0] * alpha, branches[1] * alpha) / alpha : torch::maximum(branches[0], branches[1]);
  auto fixed = cell(arcs, pins, tables, smooth, alpha);
  // Match native floating-point forward values exactly at beta=0.
  if (base_point) merged = fixed.slice(1, 0, 4).detach() + (merged - merged.detach());
  return torch::cat({merged, fixed.slice(1, 4)}, 1);
}

}  // namespace

torch::Tensor apply_action_cell_aat(const torch::Tensor& arcs, const std::array<torch::Tensor, 6>& pins,
                                    const std::vector<torch::Tensor>& tables, bool smooth, double alpha,
                                    const torch::Tensor& target_arc_ids, const torch::Tensor& target_senses,
                                    const torch::Tensor& valid_arcs, const torch::Tensor& inst_ids, const torch::Tensor& beta,
                                    DiscreteActionContext* context, const torch::Tensor& global_rows, torch::Tensor cap_delta_r,
                                    torch::Tensor cap_delta_f, bool need_delays, bool defer_target_queries) {
  if (arcs.size(0) == 0) return pins[0].new_zeros({0, 8});
  if (context) ++context->action_cell_aat_calls;
  // evaluate_targets is the debug switch for explicit target forwards; the
  // native context never sets it.
  constexpr bool evaluate_targets = false;
  auto non_unate = (arcs.select(1, 4) != 1) & (arcs.select(1, 4) != -1);
  non_unate &= ((target_senses == arcs.select(1, 4).unsqueeze(1)) | ~valid_arcs).all(1);
  if (non_unate.any().item<bool>()) {
    auto rows = torch::nonzero(non_unate).flatten();
    auto result = pins[0].new_zeros({arcs.size(0), 8});
    auto values = interpolate_non_unate(arcs.index({rows}), pins, tables, smooth, alpha, target_arc_ids.index({rows}),
                                        valid_arcs.index({rows}), inst_ids.index({rows}), beta, defer_target_queries && !evaluate_targets);
    result = result.index_copy(0, rows, values);
    auto other = torch::nonzero(~non_unate).flatten();
    if (other.numel()) {
      auto rest = apply_action_cell_aat(arcs.index({other}), pins, tables, smooth, alpha, target_arc_ids.index({other}),
                                        target_senses.index({other}), valid_arcs.index({other}), inst_ids.index({other}), beta, context,
                                        global_rows.defined() ? global_rows.index({other}) : torch::Tensor(),
                                        cap_delta_r.defined() ? cap_delta_r.index({other}) : torch::Tensor(),
                                        cap_delta_f.defined() ? cap_delta_f.index({other}) : torch::Tensor(), need_delays,
                                        defer_target_queries);
      result = result.index_copy(0, other, rest);
    }
    return result;
  }
  if (!cap_delta_r.defined()) cap_delta_r = torch::zeros({arcs.size(0), target_arc_ids.size(1)}, pins[0].options());
  if (!cap_delta_f.defined()) cap_delta_f = torch::zeros_like(cap_delta_r);
  if (context && pins[0].is_cpu() && defer_target_queries && !evaluate_targets && global_rows.defined()) {
    context->native_values_used = true;
    context->native_action_values_used = false;
    // At beta=0 the current master supplies the state Jacobian; the direct
    // master difference is the separate contribution's partial derivative.
    auto current = cell(arcs, pins, tables, smooth, alpha);
    return current + contribution(arcs, beta, current, target_arc_ids, target_senses, valid_arcs, inst_ids, pins, tables, smooth,
                                  alpha, context, global_rows, cap_delta_r, cap_delta_f);
  }
  torch::Tensor current, delta, effective_valid;
  if (context && pins[0].is_cpu()) {
    context->native_values_used = true;
    context->native_action_values_used = true;
    // One fused pass: current 8 lanes and the four target arrival/slew deltas.
    auto fused = ::cell_aat_action_values_cpu(arcs.to(torch::kLong).contiguous(), target_arc_ids.to(torch::kLong).contiguous(),
                                              target_senses.to(torch::kLong).contiguous(), valid_arcs.to(torch::kBool).contiguous(),
                                              pins[0].contiguous(), pins[1].contiguous(), pins[2].contiguous(), pins[3].contiguous(),
                                              pins[4].contiguous(), pins[5].contiguous(), tables, need_delays, smooth, alpha);
    current = cell(arcs, pins, tables, smooth, alpha);
    delta = fused[1].detach();
    effective_valid = valid_arcs.to(torch::kBool) & fused[2].to(torch::kBool);
  } else {
    torch::Tensor target;
    auto targets = target_rows(arcs, target_arc_ids, target_senses);
    if (context) {
      // The reference CUDA module has no fused action kernel. Its production
      // path queries current and target masters together on the live GPU
      // operating point, retaining the state and beta Jacobians.
      auto values = cell(torch::cat({arcs, targets}, 0), pins, tables, smooth, alpha);
      current = values.slice(0, 0, arcs.size(0));
      target = values.slice(0, arcs.size(0)).reshape({arcs.size(0), target_arc_ids.size(1), 8});
      context->native_values_used = true;
      context->native_action_values_used = false;
    } else {
      current = cell(arcs, pins, tables, smooth, alpha);
      target = cell(targets, pins, tables, smooth, alpha).reshape({arcs.size(0), target_arc_ids.size(1), 8});
    }
    auto finite = (torch::isfinite(current.slice(1, 0, 4)).unsqueeze(1) & torch::isfinite(target.slice(2, 0, 4))).all(-1);
    effective_valid = valid_arcs.to(torch::kBool) & finite;
    delta = torch::where(effective_valid.unsqueeze(-1), target - current.unsqueeze(1), torch::zeros_like(target));
    delta = torch::nan_to_num(delta, 0.0, 0.0, 0.0);
    delta.index_put_({Slice(), Slice(), Slice(4)}, 0.0);
  }
  if (context && global_rows.defined()) {
    auto rows = global_rows.to(effective_valid.device(), torch::kLong);
    context->valid_arcs.index_put_({rows}, context->valid_arcs.index({rows}) & effective_valid);
  }
  auto inst = inst_ids.to(torch::kLong);
  auto weights = beta.index({inst.clamp_min(0)}) * effective_valid.to(beta.scalar_type()) * (inst >= 0).to(beta.scalar_type()).unsqueeze(1);
  return current + (weights.unsqueeze(-1) * delta).sum(1);
}

std::array<torch::Tensor, 4> apply_action_clk2q_aat(
    TimingPropagation& timing, const torch::Tensor& level_inst_arcs, int64_t start, int64_t end,
    const std::array<torch::Tensor, 4>& pin_lanes, const std::array<torch::Tensor, 4>& clock_inputs,
    const std::array<torch::Tensor, 2>& pin_caps, const torch::Tensor& clock_pins, bool use_surrogate) {
  if (start >= end) return pin_lanes;
  TORCH_CHECK(!use_surrogate, "lut_action requires the fixed-master native cell LUT path");
  const auto tables = cell_lut_tables(timing.arcs_info);
  TORCH_CHECK(tables.has_value(),
              "lut_action requires raw 2D LUT tables; cached coefficient tables are not supported by the action path");
  auto* action_context = timing.active_discrete_action_context;
  TORCH_CHECK(action_context != nullptr, "apply_action_clk2q_aat requires an active discrete action context");

  const auto device = pin_lanes[0].device();
  const int64_t num_pins = pin_lanes[0].numel();
  auto clk_arcs = level_inst_arcs.clone();
  if (clock_pins.defined() && clock_pins.numel() > 0) {
    clk_arcs.select(1, 0).copy_(
        clock_pins.to(device, clk_arcs.scalar_type()).index_select(0, level_inst_arcs.select(1, 0).to(torch::kLong)));
  }
  const auto in_pins = clk_arcs.select(1, 0).to(torch::kLong);
  const auto out_pins = level_inst_arcs.select(1, 1);
  auto clk_ra = pin_lanes[0].new_zeros({num_pins});
  auto clk_fa = pin_lanes[1].new_zeros({num_pins});
  if (clock_inputs[0].defined() && clock_inputs[1].defined()) {
    clk_ra = clk_ra.index_put({in_pins}, clock_inputs[0], /*accumulate=*/false);
    clk_fa = clk_fa.index_put({in_pins}, clock_inputs[1], /*accumulate=*/false);
  }
  auto clk_rs = pin_lanes[2].new_zeros({num_pins}).index_put({in_pins}, clock_inputs[2], /*accumulate=*/false);
  auto clk_fs = pin_lanes[3].new_zeros({num_pins}).index_put({in_pins}, clock_inputs[3], /*accumulate=*/false);
  auto global_rows = torch::arange(start, end, torch::TensorOptions().dtype(torch::kLong).device(device));
  auto updates = apply_action_cell_aat(
      clk_arcs,
      {clk_ra, clk_fa, clk_rs, clk_fs, pin_caps[0].slice(0, 0, num_pins), pin_caps[1].slice(0, 0, num_pins)},
      *tables, SMOOTH_MAX_ENABLED && !force_hard_pairwise_max_enabled(), SMOOTH_MAX_ALPHA,
      action_context->target_arc_ids.index_select(0, global_rows),
      action_context->target_senses.index_select(0, global_rows),
      action_context->valid_arcs.index_select(0, global_rows),
      action_context->inst_ids.index_select(0, global_rows),
      action_context->beta, action_context, global_rows,
      action_context->output_rcap_delta.defined()
          ? action_context->output_rcap_delta.index_select(0, global_rows) : torch::Tensor(),
      action_context->output_fcap_delta.defined()
          ? action_context->output_fcap_delta.index_select(0, global_rows) : torch::Tensor(),
      /*need_delays=*/false, /*defer_target_queries=*/true);
  auto r_trans = torch::where(updates.select(1, 2) > -1e8, updates.select(1, 2), torch::zeros_like(updates.select(1, 2)));
  auto f_trans = torch::where(updates.select(1, 3) > -1e8, updates.select(1, 3), torch::zeros_like(updates.select(1, 3)));
  return {
      scatter_timing_max(pin_lanes[0], out_pins, updates.select(1, 0), false,
                         timing.timing_aggregation_mode, timing.timing_aggregation_tau_ps),
      scatter_timing_max(pin_lanes[1], out_pins, updates.select(1, 1), false,
                         timing.timing_aggregation_mode, timing.timing_aggregation_tau_ps),
      scatter_slew_max(pin_lanes[2], out_pins.to(torch::kLong), r_trans, false),
      scatter_slew_max(pin_lanes[3], out_pins.to(torch::kLong), f_trans, false),
  };
}

torch::Tensor refresh_action_valid_instances(DiscreteActionContext& context) {
  const int64_t num_instances = context.beta.size(0), num_actions = context.beta.size(1);
  auto rows = context.inst_ids >= 0;
  if (!rows.any().item<bool>()) {
    context.valid_instances.zero_();
    return context.valid_instances;
  }
  auto ids = context.inst_ids.index({rows});
  auto counts = torch::zeros({num_instances, num_actions}, torch::TensorOptions().dtype(torch::kLong).device(context.valid_instances.device()));
  auto bad = torch::zeros_like(counts);
  for (int64_t action = 0; action < num_actions; ++action) {
    counts.select(1, action).scatter_add_(0, ids, torch::ones_like(ids));
    bad.select(1, action).scatter_add_(0, ids, (~context.valid_arcs.index({rows, action})).to(torch::kLong));
  }
  auto previous_valid = context.valid_instances.clone();
  context.valid_instances.copy_(((counts > 0) & (bad == 0)) & context.valid_instances);
  auto timing_invalid = previous_valid & ~context.valid_instances;
  for (int64_t action = 0; action < num_actions && action < static_cast<int64_t>(kActionNames.size()); ++action) {
    auto it = context.mapping_actions.find(kActionNames[action]);
    if (it == context.mapping_actions.end()) continue;
    (*it)["timing_invalid_instance_count"] = timing_invalid.select(1, action).sum().item<int64_t>();
    (*it)["timing_valid_instance_count"] = context.valid_instances.select(1, action).sum().item<int64_t>();
  }
  return context.valid_instances;
}

}  // namespace ecc_placeopt::ops
