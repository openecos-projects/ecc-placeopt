#pragma once

/// @file discrete_actions.h
/// @brief ops/timing_propagation/discrete_actions.py: the beta probe and
/// all-arcs mapping that lut_action attaches to fixed-master LUT timing.

#include <ecc_placeopt/ops/discrete_gradient_topk/action_tables.h>
#include <ecc_placeopt/tensor_identity.h>

#include <torch/torch.h>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt {
struct PlaceDataCollection;
}

namespace ecc_placeopt::ops {

/// DiscreteActionContext
struct DiscreteActionContext {
  torch::Tensor beta;  ///< (N, 4), requires grad
  torch::Tensor valid_instances, target_cell_ids, target_arc_ids, target_senses, valid_arcs, inst_ids;
  torch::Tensor current_cell_ids;
  torch::Tensor check_target_arc_ids, check_inst_ids, constraint_target_arc_ids, constraint_inst_ids;
  torch::Tensor output_rcap_delta, output_fcap_delta;
  torch::Tensor drive_load_rcap, drive_load_fcap, drive_load_node, drive_load_pin_net, drive_load_driver_mask;
  int64_t drive_load_net_count = 0;
  /// PlaceObj feeds action pin caps through Elmore; timing must not add them again.
  bool rc_includes_action_cap = false;
  bool native_values_used = false, native_action_values_used = false, native_action_backward_used = false;
  int64_t action_cell_aat_calls = 0;
  bool cache_hit = false;
  ActionArcTable table;  ///< mapping summary source (runtime arcs)
  /// mapping_summary["actions"]: per-action counts, rates and failures;
  /// refresh_action_valid_instances adds the timing (in)valid counts.
  Params::Json mapping_actions = Params::Json::object();
  int64_t check_arc_count = -1, constraint_arc_count = -1;

  /// action_scores: finite dL/dbeta, zero for invalid instance/actions.
  torch::Tensor action_scores(const torch::Tensor& gradient) const;
  /// apply_drive_load / maybe_apply_drive_load
  std::pair<torch::Tensor, torch::Tensor> apply_drive_load(const torch::Tensor& cap_rise, const torch::Tensor& cap_fall) const;
  std::pair<torch::Tensor, torch::Tensor> maybe_apply_drive_load(const torch::Tensor& cap_rise, const torch::Tensor& cap_fall) const;
  void validate(torch::Device device, torch::ScalarType dtype) const;
};

/// The detached mapping cache build_discrete_action_context keeps per owner.
struct DiscreteActionCache {
  std::vector<TensorIdentity> tensor_keys;
  std::vector<int64_t> key;
  std::optional<ActionArcTable> table;
  std::map<std::string, ActionArcTable> endpoint_tables;
  bool drive_ready = false;
  torch::Tensor drive_rcap, drive_fcap, drive_node, drive_pin_net, drive_driver_mask;
  int64_t drive_net_count = 0;
  ActionArcCache arc_cache;
};

/// build_discrete_action_context(data, candidate_table, action_names=ACTION_NAMES,
/// pin_names, device, dtype, requires_grad, load_delta=False, drive_load_feedback, cache)
std::shared_ptr<DiscreteActionContext> build_discrete_action_context(
    const PlaceDataCollection& data, const QuadCandidateTable& candidates, const std::vector<std::string>& pin_names,
    torch::Device device, torch::ScalarType dtype, bool requires_grad, bool drive_load_feedback, DiscreteActionCache* cache);

}  // namespace ecc_placeopt::ops
