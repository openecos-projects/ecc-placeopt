#pragma once

/// @file candidate_set.h
/// @brief Segment buffer candidates on the frozen live timing topology and
/// their candidate-expanded RC forest (P7 refactor, decision 48).
///
/// Replaces, for the diff_opt candidate lane, the Python chain
/// real_design_adapter.build_buffering_nets_from_pydb ->
/// buffering_state_builder._generate_candidates_from_nets (candidates.
/// sample_buffer_candidates, _contextual_candidate) -> _bounded_candidates ->
/// candidate_native_packer.pack_candidate_topology (segment_count_packer.cpp
/// without pybind types). Candidates are plain structs; the packed forest is
/// the tensor payload the timing provider consumes.

#include <ecc_placeopt/config/placeopt_config.h>
#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {

/// One sampled split of a rooted topology edge.
struct BufferCandidate {
  int64_t candidate_id = -1;  ///< global row, also the activation row
  int64_t net_id = -1;
  int64_t parent_node_id = -1, child_node_id = -1;  ///< the split topology edge
  int64_t split_index = 0;    ///< one-based sample number on the edge
  double split_ratio = 0.0;   ///< fraction of the edge upstream of the buffer
  int64_t tree_depth = 0;     ///< BFS depth of parent_node_id from the driver
  int64_t x_dbu = 0, y_dbu = 0;
  int64_t synthetic_node_id = -1;  ///< negative id of the split node in the packed forest
  std::vector<int64_t> downstream_pin_ids;  ///< sink pins below the split, ascending
};

/// Rebuffer sites in edge order. Pin children omit the site near the child.
std::vector<double> rebuffer_site_ratios(double length_dbu, bool child_is_pin);

/// A candidate-bearing net.
struct CandidateNet {
  int64_t net_id = -1;
  std::string net_name;
  int64_t driver_pin_id = -1;
  std::string driver_pin_name;
};

/// The candidate-expanded forest of the candidate-bearing nets, in ascending
/// net order. Node ids are compact forest rows; synthetic split nodes have no
/// original id (flat_topo_node_id < 0).
struct PackedCandidateTopology {
  int64_t topology_generation = -1;
  torch::Tensor net_ids, net_topo_start, net_edge_start, net_sink_start;
  torch::Tensor flat_topo_node_id, edge_start, net_flat_topo_sort, pin_fa, flat_pin_to;
  torch::Tensor node_level, node_net_index;  ///< compact forest level and net row
  torch::Tensor edge_parent_node_id, edge_child_node_id, edge_parent_compact_id, edge_child_compact_id, edge_net_index;
  torch::Tensor edge_resistance, edge_capacitance, node_capacitance;  ///< pin_capacitance dtype
  torch::Tensor driver_arrival, driver_slew;
  // The production packer retains physical net IDs in sink_net_index;
  // provider subviews may use local indices. Kernel ownership is always
  // node_net_index[sink_node_id], independent of this metadata convention.
  torch::Tensor sink_node_id, sink_net_index, sink_pin_id, driver_pin_id;
  torch::Tensor candidate_node_id, candidate_net_id, net_candidate_start, flat_candidate_by_net;
  /// Original live endpoints and ratio for each synthetic candidate node.
  torch::Tensor candidate_parent_node_id, candidate_child_node_id, candidate_split_ratio;
  /// Nodes whose refreshed local-FLUTE RC should remain static during live geometry binding.
  torch::Tensor static_rc_edge_mask;
  PackedCandidateTopology to(torch::Device device) const;
};

/// Inputs of the candidate set: design maps, the live (frozen) topology and
/// the current pin capacitance.
struct CandidateSetInputs {
  const std::vector<int32_t>* flat_net2pin = nullptr;
  const std::vector<int32_t>* flat_net2pin_start = nullptr;
  const std::vector<int32_t>* net2driver = nullptr;
  const std::vector<int32_t>* pin2node = nullptr;
  const std::vector<int32_t>* pin2net = nullptr;
  const std::vector<std::string>* net_names = nullptr;
  const std::vector<std::string>* pin_names = nullptr;
  const std::vector<std::string>* clock_net_names = nullptr;
  const std::vector<int32_t>* clock_pins = nullptr;
  const std::vector<std::string>* pin_direct = nullptr;
  const std::vector<std::string>* dont_touch_net_names = nullptr;
  const std::vector<int32_t>* dont_touch_net_ids = nullptr;
  int64_t num_movable_nodes = 0, num_terminals = 0;
  /// live topology: per-net slices of topology nodes, parent per node, node
  /// coordinates in placement units and rounded DBU
  torch::Tensor net_flat_topo_sort, net_flat_topo_sort_start, pin_fa;
  torch::Tensor node_x, node_y, node_x_dbu, node_y_dbu;
  torch::Tensor pin_capacitance;  ///< current rise pin capacitance (pin_caps_op base)
  torch::Tensor pin_capacitance_fall;  ///< optional fall pin capacitance for phase-specific Route-B timing
  double dbu = 1000.0, scale_factor = 1.0, r_unit = 0.0, c_unit = 0.0;
  int64_t max_candidates_per_segment = 3;
  CandidateSitePolicy candidate_site_policy = CandidateSitePolicy::SegmentOnly;
  double default_driver_arrival = 0.0, default_driver_slew = 0.1;
  int64_t topology_generation = -1;
};

struct CandidateSet {
  std::vector<BufferCandidate> candidates;
  std::vector<CandidateNet> nets;  ///< candidate-bearing nets, ascending net id
  torch::Tensor candidate_net_index;  ///< row of nets for each candidate
  PackedCandidateTopology packed;

  const CandidateNet& net_of(const BufferCandidate& candidate) const {
    return nets.at(static_cast<size_t>(candidate_net_index[candidate.candidate_id].item<int64_t>()));
  }
};

CandidateSet build_candidate_set(const CandidateSetInputs& inputs);

/// Refresh a retained candidate domain after a live geometry/cell-state
/// publication.  Candidate rows, ids, net ordering and downstream pin lists
/// are retained; only their current coordinates and the packed RC/cap forest
/// are rebuilt from the supplied live topology and pin capacitance.  The
/// function is intended for the frozen-topology diff_opt sizing -> buffering
/// boundary, where regenerating candidates would make coordinate de-duplication
/// change the candidate ids.
void refresh_candidate_set(CandidateSet& set, const CandidateSetInputs& inputs);

/// candidate_maintenance.refresh_candidate_geometry (all rows) and
/// apply_candidate_geometry_rows: each split point at its ratio between the
/// current DBU coordinates of its edge endpoints, rounded half to even.
void refresh_candidate_coordinates(CandidateSet& set, const torch::Tensor& node_x_dbu, const torch::Tensor& node_y_dbu);

}  // namespace ecc_placeopt::ops
