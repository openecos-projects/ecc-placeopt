#pragma once

/// @file action_tables.h
/// @brief ops/discrete_gradient_topk: the four-action candidate lattice
/// (quad_gradient_topk.build_quad_candidate_table), the runtime-arc to
/// target-arc mapping (action_arcs.build_action_arc_table) and the lut_action
/// selection (quad_gradient_topk.apply_quad_gradient_from_action_scores).

#include <ecc_placeopt/params.h>
#include <ecc_placeopt/tensor_identity.h>

#include <torch/torch.h>

#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt {
struct PlaceDataCollection;
}

namespace ecc_placeopt::ops {

/// ACTION_NAMES = ("size_up", "size_down", "vt_slowdown", "vt_speedup")
inline const std::array<std::string, 4> kActionNames{"size_up", "size_down", "vt_slowdown", "vt_speedup"};
enum Action { kSizeUp = 0, kSizeDown = 1, kVtSlowdown = 2, kVtSpeedup = 3 };

/// QuadCandidateTable: one-step neighbors of every library cell, -1 for none.
struct QuadCandidateTable {
  torch::Tensor target_cell_ids;  ///< (num_cells, 4) int64

  /// with_action_mask: columns whose mask entry is false become -1.
  QuadCandidateTable with_action_mask(const std::array<bool, 4>& mask) const;
};

/// build_quad_candidate_table(flat_libcell_info, flat_libcell_leakage, flat_libcell_names,
/// flat_libcell_dont_use)
/// When flat_libcell_names is provided, dedicated delay cells (DLY*/DELAY*/DEL*)
/// are excluded from all resize/VT target slots so BUF upsizing/downsizing never
/// steps into a hold delay cell. When flat_libcell_dont_use is provided, cells
/// marked true (Liberty dont_use/dont_touch or config patterns) are excluded
/// from all candidate target slots.
QuadCandidateTable build_quad_candidate_table(const torch::Tensor& flat_libcell_info,
                                              const torch::Tensor& flat_libcell_leakage = {},
                                              const std::vector<std::string>& flat_libcell_names = {},
                                              const torch::Tensor& flat_libcell_dont_use = {});

/// ActionArcTable. summary keeps the deterministic fields (no timings).
struct ActionArcTable {
  torch::Tensor target_arc_ids, target_senses, valid_arcs, inst_ids, target_cell_ids, valid_instances;
  struct ActionSummary {
    int64_t valid_arc_count = 0, active_arc_count = 0, valid_instance_count = 0, mapped_arc_count = 0;
    int64_t sizeable_instance_count = 0;
    std::map<std::string, int64_t> failures;
  };
  int64_t num_instances = 0, num_arcs = 0;
  bool pin_identity_checked = false;
  std::string pin_identity_unavailable_reason;  ///< empty for None
  std::map<std::string, ActionSummary> actions;
};

/// Per-PlaceDataCollection cache of the library-side arc mapping
/// (data._lut_action_arc_table_cache and the pair cache).
struct ActionArcCache {
  std::vector<TensorIdentity> library_tensors;
  int64_t pin_names_hash = 0;
  int64_t action_count = -1, flat_arc_count = -1, cell_count = -1;
  std::vector<std::vector<int64_t>> mapped_arc_ids, mapping_target;
  std::vector<std::map<std::string, std::vector<bool>>> bad_reason;
};

/// build_action_arc_table(data, candidate_table, action_names, pin_names,
/// runtime_arcs). runtime_arcs defaults to flat_inst_arcs_by_level.
ActionArcTable build_action_arc_table(const PlaceDataCollection& data, const QuadCandidateTable& candidates,
                                      const std::vector<std::string>& pin_names, ActionArcCache& cache,
                                      const torch::Tensor& runtime_arcs = {});

/// _target_vt_logits: fill VT logits with log(eps) and 0 at target vt index.
torch::Tensor target_vt_logits(const torch::Tensor& vt_ids, int64_t num_vts, torch::ScalarType dtype,
                               torch::Device device, double eps = 1.0e-6);

/// apply_quad_gradient_from_action_scores result: the next size/VT
/// parameters and the summary dict. applied_* repeat the summary lists.
struct QuadActionUpdate {
  torch::Tensor next_size, next_vt;
  Params::Json summary;
  std::vector<int64_t> applied_instance_ids, applied_cell_ids;
};

/// apply_quad_gradient_from_action_scores(action_scores, valid_instances,
/// data_collections, size_logits, vt_logits, candidate_table,
/// shared_budget_percent, blocked_instances, size_up/down/vt_percent, eps,
/// size_parameterization). Only real_size is ported; CPU uses the native
/// select_quad_actions and CUDA uses the reference's stable Tensor selector.
QuadActionUpdate apply_quad_gradient_from_action_scores(
    const torch::Tensor& action_scores, const torch::Tensor& valid_instances, const PlaceDataCollection& data,
    const torch::Tensor& size_logits, const torch::Tensor& vt_logits, const QuadCandidateTable& candidates,
    std::optional<double> shared_budget_percent, const torch::Tensor& blocked_instances = {},
    double size_up_percent = 0.0, double size_down_percent = 0.0, double vt_percent = 0.0, double eps = 1.0e-6,
    const std::string& size_parameterization = "real_size");

}  // namespace ecc_placeopt::ops
