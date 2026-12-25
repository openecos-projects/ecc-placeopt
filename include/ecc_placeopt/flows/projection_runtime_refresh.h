#pragma once

#include <ecc_placeopt/ops/gate_projection/gate_projection.h>

namespace ecc_placeopt::flows {

/// Mutable views of the owners updated by projection_runtime_refresh.py.
/// Position is deliberately absent: final projection preserves the placement.
struct ProjectionRuntimeView {
  torch::Tensor inst_cell_id, inst_libcell_offset, inst_size_init;
  torch::Tensor real_size, vt_logits;
  torch::Tensor node_size_x, node_size_y, node_areas;
  torch::Tensor original_node_size_x, original_node_size_y;
  torch::Tensor flat_libcell_width, flat_libcell_height;
  ops::GateProjectionPinOffsetData pins;
  torch::Tensor original_pin_offset_x, original_pin_offset_y;
};

struct ProjectionRuntimeUpdate {
  torch::Tensor changed_inst_ids, changed_pin_ids;
  Params::Json summary;
};

/// Apply a completed projection frame to its runtime views. Candidate scoring,
/// topology/cache refresh, host snapshots and physical writeback belong to the
/// caller. Only legal rows can update state; the frame is validated first.
ProjectionRuntimeUpdate apply_projected_runtime_refresh(
    const ops::GateProjectionResult& projection, const ProjectionRuntimeView& view,
    double cell_padding_x, bool single_side_cell_padding = false);

}  // namespace ecc_placeopt::flows
