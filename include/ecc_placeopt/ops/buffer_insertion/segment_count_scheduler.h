#pragma once

/// @file segment_count_scheduler.h
/// @brief Native Route-B one-step count scheduler.

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace ecc_placeopt::ops {

struct SegmentCountScheduleTransition {
  torch::Tensor next_counts;
  torch::Tensor selected_segment_indices;
  torch::Tensor selected_net_indices;
  torch::Tensor selected_segment_ids;
  torch::Tensor selected_raw_grads;
  torch::Tensor selected_predicted_improvements;
  int64_t affected_net_count = 0;
  int64_t eligible_net_count = 0;
  int64_t prefix_size = 0;
  int64_t positive_prefix_count = 0;

  int64_t accepted_count() const { return selected_segment_indices.numel(); }
};

/// Python discrete_virtual_scheduler.schedule_net_gradient_actions with a
/// CPU native owner.  One eligible segment is selected per compact net, ties
/// use the smallest stable segment id, and the selected net rows are sorted by
/// predicted improvement, segment id and net id before the positive prefix is
/// accepted.
SegmentCountScheduleTransition schedule_segment_count_gradient_actions(
    const torch::Tensor& segment_net_index, const torch::Tensor& net_ids,
    const torch::Tensor& segment_ids, const torch::Tensor& counts,
    const torch::Tensor& raw_grad, int64_t max_count,
    double selection_fraction = 1.0 / 1000.0);

/// Restrict an already ranked transition to its largest prefix.
SegmentCountScheduleTransition take_segment_count_transition_prefix(
    const SegmentCountScheduleTransition& transition, const torch::Tensor& counts,
    int64_t selected_count);

/// Deterministic largest-prefix-first trial sizes used by Route-B backtracking.
std::vector<int64_t> segment_count_transition_backtracking_sizes(int64_t selected_count);

}  // namespace ecc_placeopt::ops
