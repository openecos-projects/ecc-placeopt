#pragma once

/// @file gate_projection.h
/// @brief Native core of gate_projection.py's candidate enumeration and
/// discrete size/VT projection.

#include <torch/torch.h>

#include <map>
#include <string>

#include <ecc_placeopt/params.h>

namespace ecc_placeopt::ops {

/// Tensor payload consumed by the projection owner.  All tensors use one
/// global instance/cell index space; `inst_ids` selects the rows projected by
/// one call.
struct GateProjectionData {
  torch::Tensor inst_main_id;
  torch::Tensor inst_cell_id;
  torch::Tensor inst_libcell_offset;
  torch::Tensor inst_is_sizeable;
  torch::Tensor inst_size_lower;
  torch::Tensor inst_size_upper;
  torch::Tensor inst_vt_mask;
  torch::Tensor main_id_2_cell_id_start;
  torch::Tensor flat_libcell_info;
  torch::Tensor flat_libcell_leakage;
  torch::Tensor flat_libcell_dont_use;
};

struct GateProjectionCandidates {
  torch::Tensor inst_ids;
  torch::Tensor main_ids;
  torch::Tensor current_cell_ids;
  torch::Tensor current_offsets;
  torch::Tensor candidate_cell_ids;
  torch::Tensor candidate_libcell_offsets;
  torch::Tensor candidate_name_ids;
  torch::Tensor candidate_sizes;
  torch::Tensor candidate_vts;
  torch::Tensor candidate_leakages;
  torch::Tensor candidate_mask;
  torch::Tensor candidate_legal_mask;
};

/// Candidate-row terms supplied by a timing/area/density projection context.
/// Each tensor is [instance, padded_candidate] in the same row space as the
/// candidate table.  Terms are added to the default distance score with the
/// supplied weight, or weight 1.0 when no entry is present.
struct GateProjectionScoringContext {
  std::map<std::string, torch::Tensor> candidate_terms;
  std::map<std::string, double> term_weights;
  Params::Json metadata = Params::Json::object();
};

struct GateProjectionResult {
  torch::Tensor inst_ids;
  torch::Tensor main_ids;
  torch::Tensor current_cell_ids;
  torch::Tensor current_offsets;
  torch::Tensor current_leakage;
  torch::Tensor continuous_sizes;
  torch::Tensor continuous_vt_expectation;
  torch::Tensor projected_cell_ids;
  torch::Tensor projected_offsets;
  torch::Tensor projected_sizes;
  torch::Tensor projected_vts;
  torch::Tensor projected_leakages;
  torch::Tensor leakage_delta;
  torch::Tensor has_candidate, has_legal_candidate;
  torch::Tensor selected_candidate_index;
  torch::Tensor projection_cost;
  torch::Tensor current_name_ids, current_sizes, current_vts;
  std::map<std::string, torch::Tensor> score_terms;
  std::map<std::string, torch::Tensor> resolution_tensors;
  std::string resolver;
};

/// Pin/node metadata used to materialize the projected library pin offsets.
/// All tensors use the global node/pin/libpin index spaces from PlaceData.
struct GateProjectionPinOffsetData {
  torch::Tensor pin_offset_x, pin_offset_y;
  torch::Tensor flat_node2pin_map, flat_node2pin_start_map;
  torch::Tensor pin_2_libpin_offset, cell_id_2_libpin_id_start;
  torch::Tensor flat_lib_pin_offset_x, flat_lib_pin_offset_y;
};

struct GateProjectionPinOffsetArtifact {
  Params::Json records = Params::Json::array();
  Params::Json fieldnames = Params::Json::array();
  Params::Json summary = Params::Json::object();
};

struct GateProjectionArtifact {
  Params::Json records = Params::Json::array();
  Params::Json fieldnames = Params::Json::array();
  Params::Json summary = Params::Json::object();
};

/// Match MainIdCandidateProvider/VectorizedMainIdCandidateProvider.  Invalid
/// main ids on sizeable rows and malformed tensor shapes are rejected before
/// any padded candidate row is exposed.
GateProjectionCandidates enumerate_gate_projection_candidates(
    const GateProjectionData& data, const torch::Tensor& inst_ids = {});

/// Aggregate rise/fall pin-limit excess in the same way as Python's
/// ``aggregate_violation_per_instance``.  The returned rows are selected by
/// ``inst_ids`` and normalized by the mean positive row, so the owner can be
/// compared independently of projection candidate selection.
torch::Tensor aggregate_pin_violation_per_instance(
    const torch::Tensor& rise_values, const torch::Tensor& fall_values,
    const torch::Tensor& pin_mask, const torch::Tensor& limits,
    const torch::Tensor& pin2node_map, const torch::Tensor& inst_ids,
    int64_t num_instances);

/// Project continuous size/VT values with the Python default distance score.
/// `resolver` accepts `argmin`, `stable_current_cell`, and
/// `nearest_size_round`; the latter is the production real_size resolver.
GateProjectionResult project_gate_projection(
    const GateProjectionData& data, const torch::Tensor& size_var,
    const torch::Tensor& vt_var, const torch::Tensor& inst_ids = {},
    const std::string& resolver = "argmin", double size_weight = 1.0,
    double vt_weight = 1.0, double offset_weight = 1e-3,
    double tie_epsilon = 1e-9,
    const GateProjectionScoringContext* context = nullptr);

/// Build the projection pin-offset artifact from the selected result.  The
/// routine keeps records in physical pin space and leaves rows without a
/// valid projected library pin explicitly marked as unavailable.
GateProjectionPinOffsetArtifact build_gate_projection_pin_offset_artifact(
    const GateProjectionData& data, const GateProjectionResult& result,
    const GateProjectionPinOffsetData& pin_data);

/// Build the JSONL/CSV-equivalent records and summary used by the Python
/// projection artifact writer.  No file or Python object is needed; callers
/// decide where to persist the returned JSON.
GateProjectionArtifact build_gate_projection_artifact(
    const GateProjectionData& data, const GateProjectionResult& result,
    const GateProjectionScoringContext* context = nullptr,
    const GateProjectionPinOffsetArtifact* pin_offsets = nullptr);

}  // namespace ecc_placeopt::ops
