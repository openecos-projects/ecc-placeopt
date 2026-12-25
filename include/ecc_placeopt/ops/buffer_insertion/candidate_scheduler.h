#pragma once

/// @file candidate_scheduler.h
/// @brief Discrete typed candidate action selection (P7.4).

#include <torch/torch.h>

#include <cstdint>

namespace ecc_placeopt::ops {

struct CandidateScheduleTransition {
  torch::Tensor next_activations;
  torch::Tensor selected_candidate_indices;
  torch::Tensor selected_drive_type_ids;
  torch::Tensor selected_net_indices;
  torch::Tensor selected_candidate_ids;
  torch::Tensor selected_raw_grads;
  torch::Tensor selected_predicted_improvements;
  int64_t affected_net_count = 0;
  int64_t eligible_net_count = 0;
  int64_t prefix_size = 0;
  int64_t positive_prefix_count = 0;

  int64_t accepted_count() const { return selected_candidate_indices.numel(); }
};

/// Select one positive inactive position/type action per compact candidate net.
///
/// Rank a detached CPU snapshot of CPU/CUDA input tensors. The next activation
/// retains the original device. The tie order matches
/// schedule_typed_candidate_gradient_actions: predicted improvement descending,
/// then drive type, candidate id, and compact net id ascending.
CandidateScheduleTransition schedule_typed_candidate_gradient_actions(
    const torch::Tensor& candidate_net_index, const torch::Tensor& net_ids,
    const torch::Tensor& candidate_ids, const torch::Tensor& activations,
    const torch::Tensor& raw_grad, double selection_fraction = 0.001,
    const torch::Tensor& allowed_mask = {});

/// The single-drive convenience path used by the non-typed candidate lane.
CandidateScheduleTransition schedule_candidate_gradient_actions(
    const torch::Tensor& candidate_net_index, const torch::Tensor& net_ids,
    const torch::Tensor& candidate_ids, const torch::Tensor& activations,
    const torch::Tensor& raw_grad, double selection_fraction = 0.001);

}  // namespace ecc_placeopt::ops
