#pragma once

/// @file action_cell_aat.h
/// @brief ops/timing_propagation/action_cell_aat.py and action_non_unate.py:
/// current plus four target-LUT queries for discrete action gradients.

#include <torch/torch.h>

#include <array>
#include <vector>

namespace ecc_placeopt::ops {

struct DiscreteActionContext;
class TimingPropagation;

/// apply_action_cell_aat(arcs, pins, tables, smooth, alpha, target_arc_ids,
/// target_senses, valid_arcs, inst_ids, beta, context, global_rows,
/// cap_delta_r, cap_delta_f, need_delays, use_native_action=True,
/// defer_target_queries). Returns the (n, 8) cell AAT updates.
torch::Tensor apply_action_cell_aat(const torch::Tensor& arcs, const std::array<torch::Tensor, 6>& pins,
                                    const std::vector<torch::Tensor>& tables, bool smooth, double alpha,
                                    const torch::Tensor& target_arc_ids, const torch::Tensor& target_senses,
                                    const torch::Tensor& valid_arcs, const torch::Tensor& inst_ids, const torch::Tensor& beta,
                                    DiscreteActionContext* context, const torch::Tensor& global_rows,
                                    torch::Tensor cap_delta_r, torch::Tensor cap_delta_f, bool need_delays,
                                    bool defer_target_queries);

/// apply_action_clk2q_aat: attach discrete-action LUT probes to level-0
/// clock-to-Q arcs on the non-sparse scalar path.
std::array<torch::Tensor, 4> apply_action_clk2q_aat(
    TimingPropagation& timing, const torch::Tensor& level_inst_arcs, int64_t start, int64_t end,
    const std::array<torch::Tensor, 4>& pin_lanes, const std::array<torch::Tensor, 4>& clock_inputs,
    const std::array<torch::Tensor, 2>& pin_caps, const torch::Tensor& clock_pins, bool use_surrogate);

/// refresh_action_valid_instances: recompute the all-arcs mask after
/// target-value finiteness is known.
torch::Tensor refresh_action_valid_instances(DiscreteActionContext& context);

}  // namespace ecc_placeopt::ops
