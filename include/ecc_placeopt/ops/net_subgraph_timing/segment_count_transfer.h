#pragma once

// CPU segment-transfer arithmetic from the copied net_subgraph_timing kernel.
// The Python binding dictionary is replaced by typed tensor payloads. These
// interfaces evaluate a packed, topologically ordered forest; they do not own
// timing callbacks, geometry leases, count scheduling or physical mutation.
#include <torch/torch.h>

namespace ecc_placeopt::ops {

struct SegmentTransferInput {
  torch::Tensor net_topo_start;
  torch::Tensor flat_topo_node_id;
  torch::Tensor edge_start;
  torch::Tensor edge_parent_compact_id;
  torch::Tensor edge_child_compact_id;
  torch::Tensor edge_resistance;
  torch::Tensor edge_capacitance;
  torch::Tensor node_capacitance;
  torch::Tensor edge_to_segment_id;
  torch::Tensor driver_arrival;
  torch::Tensor driver_slew;
  torch::Tensor z_value;
  torch::Tensor bsu_index;
  torch::Tensor load_input_cap;
  torch::Tensor buffer_input_cap_by_size;
  torch::Tensor buffer_slew_axis;
  torch::Tensor buffer_load_axis;
  torch::Tensor buffer_delay_lut;
  torch::Tensor buffer_output_slew_lut;
  torch::Tensor parent_cap_fraction;
  torch::Tensor child_cap_fraction;
  torch::Tensor segment_sub_resistance_fraction;
  torch::Tensor segment_retained_upstream_cap;
  torch::Tensor sink_node_id;
  torch::Tensor sink_net_index;
  torch::Tensor sink_node_compact_id;
  torch::Tensor buffer_slew_limits;
  torch::Tensor buffer_cap_limits;
  bool count_gradient_enabled = true;
};

struct SegmentTransferResult {
  torch::Tensor buffer_cap_violation;
  torch::Tensor buffer_slew_violation;
  torch::Tensor effective_node_cap;
  torch::Tensor node_arrival;
  torch::Tensor node_load;
  torch::Tensor node_slew;
  torch::Tensor segment_delay;
  torch::Tensor segment_output_slew;
  torch::Tensor segment_upstream_visible_input_cap;
  torch::Tensor sink_arrival;
  torch::Tensor sink_load;
  torch::Tensor sink_net_index;
  torch::Tensor sink_node_id;
  torch::Tensor sink_slew;
};

struct SegmentTransferAdjoints {
  torch::Tensor grad_segment_delay;
  torch::Tensor grad_segment_output_slew;
  torch::Tensor grad_segment_upstream_cap;
  torch::Tensor grad_sink_arrival;
  torch::Tensor grad_sink_slew;
  torch::Tensor grad_sink_load;
  torch::Tensor grad_buffer_slew_violation;
  torch::Tensor grad_buffer_cap_violation;
};

struct SegmentTransferGradients {
  torch::Tensor grad_bsu;
  torch::Tensor grad_driver_arrival;
  torch::Tensor grad_driver_slew;
  torch::Tensor grad_edge_capacitance;
  torch::Tensor grad_edge_resistance;
  torch::Tensor grad_load_input_cap;
  torch::Tensor grad_node_capacitance;
  torch::Tensor grad_z;
};

SegmentTransferResult segment_count_transfer_forward(const SegmentTransferInput& input);
SegmentTransferGradients segment_count_transfer_backward(const SegmentTransferInput& input,
    const SegmentTransferResult& state, const SegmentTransferAdjoints& adjoints);


/// The node arrays are diagnostic snapshots. Sink/segment values and the
/// explicit root-load vector retain the reference primitive's VJP contract.
struct SegmentTransferBufferState {
  torch::Tensor input_slew, output_load, delay, output_slew;
};

struct SegmentTransferAutogradResult {
  SegmentTransferResult values;
  torch::Tensor driver_net_cap;
  SegmentTransferBufferState buffers;
};
SegmentTransferAutogradResult segment_count_transfer_apply(const SegmentTransferInput& input);

}  // namespace ecc_placeopt::ops
