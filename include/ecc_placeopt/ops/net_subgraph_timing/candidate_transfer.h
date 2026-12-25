#pragma once

#include <torch/torch.h>

namespace ecc_placeopt::ops {

/// CandidateNativeAutogradFunction's CPU/CUDA forest and device payload. Node ids
/// use one compact space; topo/start describe disjoint driver-rooted trees.
/// Activation/device tensors may be vectors or [candidate, drive] matrices.
struct CandidateTransferInput {
  torch::Tensor topo, starts, parents, child_starts, children;
  torch::Tensor resistance, node_cap, edge_cap, driver_arrival, driver_slew;
  torch::Tensor candidate_nodes, activation, input_cap, delay, output_slew;
  torch::Tensor sinks, sink_nets;  ///< sink_nets indexes starts/drivers, using compact net rows.
};

struct CandidateTransferResult {
  torch::Tensor lout, lin, effective_node_cap;
  torch::Tensor arrival_in, arrival_out, slew_in, slew_out;
  torch::Tensor sink_arrival, sink_slew, sink_load, sink_cap;
  torch::Tensor sink_net_delay, sink_net_impulse;
};

/// Native CPU traversal or original CUDA kernels and explicit VJP, including typed inactive tangents,
/// selected active masters, RC/source gradients and padded-node coverage.
CandidateTransferResult candidate_transfer_apply(const CandidateTransferInput& input);

}  // namespace ecc_placeopt::ops
