#pragma once

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/ops/net_subgraph_timing/segment_count_transfer.h>

/// @file segment_count_timing_provider.h
/// @brief Native owner for S5B1 Route-B segment-count timing.
///
/// The Python S5B1 lane represents one integer repeater count per live tree
/// edge.  This owner keeps that count as a differentiable tensor and performs
/// the same count-state interpolation in native LibTorch expressions.  It is
/// intentionally independent of the S5B1 scheduler and physical commit
/// owner; those owners share the same live topology/state lease in the flow.

#include <ecc_placeopt/ops/timing_propagation/timing_net_provider.h>
#include <ecc_placeopt/tensor_identity.h>

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ecc_placeopt::ops {

/// Compact, driver-rooted RC forest for segment-count timing.  Node and edge
/// tensors use one global compact index space; each net occupies the slice
/// [net_topo_start[i], net_topo_start[i + 1]).
struct SegmentCountTopology {
  int64_t topology_generation = -1;
  torch::Tensor net_ids;
  torch::Tensor net_topo_start;
  torch::Tensor net_flat_topo_sort;
  torch::Tensor node_level;
  torch::Tensor node_net_index;
  torch::Tensor node_global_id;  ///< compact node -> live pin/Steiner coordinate
  torch::Tensor pin_fa;
  torch::Tensor edge_start;
  torch::Tensor flat_pin_to;
  torch::Tensor edge_parent_node_id;
  torch::Tensor edge_child_node_id;
  torch::Tensor edge_net_index;
  torch::Tensor edge_parent_compact_id;
  torch::Tensor edge_child_compact_id;
  torch::Tensor edge_resistance;
  torch::Tensor edge_capacitance;
  torch::Tensor node_capacitance;
  torch::Tensor node_capacitance_fall;
  torch::Tensor edge_to_segment_id;

  torch::Tensor segment_ids;
  /// Compact net row for each segment.  `segment_net_id` below remains the
  /// stable physical net id used for retention and physical projection.
  torch::Tensor segment_net_index;
  torch::Tensor segment_net_id;
  torch::Tensor segment_parent_node_id;
  torch::Tensor segment_child_node_id;
  torch::Tensor segment_parent_x_dbu;
  torch::Tensor segment_parent_y_dbu;
  torch::Tensor segment_child_x_dbu;
  torch::Tensor segment_child_y_dbu;
  /// Raw live DBU endpoint coordinates used only for terminal projection.
  /// The integer fields above remain the stable rounded geometry identity for
  /// retention and provider diagnostics; Python's live projection keeps the
  /// fractional endpoint values until the final action coordinate is rounded.
  torch::Tensor segment_parent_x_dbu_real;
  torch::Tensor segment_parent_y_dbu_real;
  torch::Tensor segment_child_x_dbu_real;
  torch::Tensor segment_child_y_dbu_real;
  torch::Tensor parent_cap_fraction;
  torch::Tensor child_cap_fraction;
  /// [segment, count, subedge] fractions.  The last dimension is
  /// max_count + 1 and is padded for lower count states.
  torch::Tensor segment_sub_resistance_fraction;

  torch::Tensor sink_node_id;
  torch::Tensor sink_net_index;
  torch::Tensor sink_pin_id;
  torch::Tensor net_sink_start;
  torch::Tensor driver_pin_id;
  torch::Tensor driver_arrival;
  torch::Tensor driver_slew;
  /// Fall-lane driver snapshots.  The legacy fields above are the rise lane;
  /// keeping both avoids using rise slew as the default for fall callbacks
  /// when the sparse source state has no stronger value.
  torch::Tensor driver_fall_arrival;
  torch::Tensor driver_fall_slew;
  SegmentCountTopology to(torch::Device device) const;
};

/// One fixed-buffer Route-B state.  `z` is the relaxed repeater count per
/// segment.  The three per-segment device values already include the selected
/// fixed BUFX master (S5B1's discrete_net_gradient contract).
struct SegmentCountState {
  torch::Tensor z;
  torch::Tensor buffer_input_cap;
  torch::Tensor buffer_delay;
  torch::Tensor buffer_output_slew;
  double buffer_slew_limit_ps = std::numeric_limits<double>::infinity();
  double buffer_cap_limit_pf = std::numeric_limits<double>::infinity();
  /// Full timing_sense=None device LUT used by Python's
  /// cpp_cpu_segment_transfer_explicit_autograd path.  The fixed-value fields
  /// above remain as a standalone-owner fallback for fixtures that do not
  /// provide a device LUT.
  torch::Tensor buffer_input_cap_by_size;
  torch::Tensor buffer_slew_axis;
  torch::Tensor buffer_load_axis;
  torch::Tensor buffer_delay_lut;
  torch::Tensor buffer_output_slew_lut;
  /// Optional phase-specific device LUTs.  Python's segment provider selects
  /// rise/fall rows independently for the two timing lanes; the averaged
  /// fields above remain the base/synthetic fallback.
  torch::Tensor buffer_input_cap_by_size_rise;
  torch::Tensor buffer_slew_axis_rise, buffer_load_axis_rise;
  torch::Tensor buffer_delay_lut_rise, buffer_output_slew_lut_rise;
  torch::Tensor buffer_input_cap_by_size_fall;
  torch::Tensor buffer_slew_axis_fall, buffer_load_axis_fall;
  torch::Tensor buffer_delay_lut_fall, buffer_output_slew_lut_fall;
  /// Legal-table row selected by the fixed buffer master.  Python's
  /// fixed-bsu path keeps the complete legal table and evaluates this row;
  /// synthetic fixtures with a one-row LUT use the default zero value.
  int64_t fixed_bsu_index = 0;
  int64_t max_repeater_count = 0;
  SegmentCountState to(torch::Device device) const;
};

struct SegmentCountTimingResult {
  torch::Tensor lout, lin, effective_node_cap;
  torch::Tensor arrival_in, arrival_out, slew_in, slew_out;
  torch::Tensor sink_arrival, sink_slew, sink_load, sink_cap;
  torch::Tensor sink_pin_id, sink_net_index;
  // Optional per-segment forward values.  They are populated for every call
  // so the gated Route-B device probe can compare the native owner with the
  // Python prepared-timing contract without rebuilding the recurrence in a
  // second diagnostic path.
  torch::Tensor segment_delay, segment_output_slew;
  torch::Tensor segment_upstream_visible_input_cap, segment_downstream_load;
  torch::Tensor segment_parent_arrival, segment_parent_slew;
  torch::Tensor segment_buffer_input_cap, segment_buffer_input_slew;
  torch::Tensor segment_buffer_output_load, segment_buffer_delay,
      segment_buffer_output_slew;
  torch::Tensor buffer_slew_violation, buffer_cap_violation;  ///< [active segment, repeater], ps/pF
};

/// CPU native owner for the segment-count dynamic net provider.
class SegmentCountTimingProvider : public TimingNetProvider {
 public:
  SegmentCountTimingProvider(SegmentCountTopology topology, SegmentCountState state,
                             torch::Tensor state_pin = {}, torch::Tensor pin_net = {},
                             bool smooth_static_arrivals = false, double aggregation_tau_ps = 2.);
  ~SegmentCountTimingProvider() override;

  void bind_live_geometry(const TimingNetGeometry& geometry) override;
  void clear_live_geometry() noexcept override;
  void begin_forward() override;
  TimingPair virtual_buffer_violations() const override { return {virtual_buffer_drv_[0], virtual_buffer_drv_[1] * 1000.}; }

  SegmentCountTimingResult forward(const torch::Tensor& driver_arrival,
                                   const torch::Tensor& driver_slew) const;

  /// Replace the driver pin's static cap by the count-aware root load.  Both
  /// rise and fall lanes share the same electrical load in the S5B1 contract.
  TimingPair overlay_driver_caps(const TimingPair& base_caps) const override;

  /// Replace candidate-bearing sparse net rows while preserving the static
  /// fallback for all other rows.
  TimingLanes update_level(const SparseTimingLevel& level, const TimingLanes& lanes,
                           const TimingPair& delays, const TimingPair& impulses,
                           const TimingLanes& base) const override;

  void set_state(SegmentCountState state) {
    TORCH_CHECK(state.z.defined() && state.z.device() == state_.z.device(),
                "segment-count state device changes require a new provider");
    state_ = state.to(state_.z.device());
    validate();
    begin_forward();
  }
  const SegmentCountState& state() const { return state_; }
  const SegmentCountTopology& topology() const { return topology_; }
  /// B evaluates every candidate net, including fixed-count acceptance
  /// trials. Ordinary GP retains the nets containing accepted repeaters.
  void set_timing_active_only(bool enabled) { timing_active_only_ = enabled; begin_forward(); }
  bool timing_active_only() const { return timing_active_only_; }

 private:
  struct ElectricalSnapshot {
    torch::Tensor edge_r, edge_c, node_cap, node_cap_fall;
  };
  std::optional<ElectricalSnapshot> saved_electrical_;
  mutable TimingPair virtual_buffer_drv_;  ///< accumulated ps/pF; publish ps/fF
  struct BufferTransferValues {
    torch::Tensor input_slew, output_load, delay, output_slew, slew_violation, cap_violation;
    torch::Tensor violation_row;  ///< global segment -> compact violation row
  };
  enum class TimingSense { Base, Rise, Fall };
  struct DeviceLutView {
    torch::Tensor input_cap_by_size, slew_axis, load_axis, delay_lut, output_slew_lut;
    bool defined() const { return delay_lut.defined(); }
  };
  struct NetInfo {
    int64_t net_index = -1;
    int64_t net_id = -1;
    int64_t root = -1;
    std::vector<int64_t> nodes;
    std::vector<int64_t> edges;
    std::vector<int64_t> sinks;
  };

  struct TransferView {
    SegmentTransferInput indices;
    torch::Tensor nodes, edges, segments, sinks, nets, roots;
    torch::Tensor segment_parents, segment_children, segment_edges;
  };

  /// Complete RC trees for the nets needed by one sparse callback.  Global
  /// node/edge/segment ids and per-level reduction order remain unchanged;
  /// actual/zero forwards share this view and the original source tensors.
  struct ActiveNetView {
    torch::Tensor edge_indices;
    torch::Tensor segment_ids;
    torch::Tensor segment_to_local;
    torch::Tensor root_indices;
    torch::Tensor root_net_indices;
    std::vector<torch::Tensor> edge_level_indices;
    mutable std::optional<TransferView> transfer;
  };

  void validate() const;
  torch::Tensor interpolate_count_states(const torch::Tensor& states_by_count,
                                         const torch::Tensor& z) const;
  torch::Tensor interpolate_fraction(const torch::Tensor& table, int64_t segment,
                                     const torch::Tensor& z) const;
  std::pair<torch::Tensor, torch::Tensor> edge_delay_slew_batch(
      const torch::Tensor& edge_indices, const torch::Tensor& child_load,
      const torch::Tensor& parent_slew, const torch::Tensor& z,
      const DeviceLutView& device, BufferTransferValues& buffers) const;
  torch::Tensor lookup_device_lut(const torch::Tensor& table,
                                  const torch::Tensor& input_slew,
                                  const torch::Tensor& output_load,
                                  const DeviceLutView& device) const;
  DeviceLutView device_lut(TimingSense sense) const;
  ActiveNetView build_active_net_view(const std::vector<int64_t>& net_indices) const;
  TransferView build_transfer_view(const std::vector<int64_t>& net_indices,
                                  const torch::Tensor& segments) const;
  SegmentCountTimingResult forward_native_transfer(const torch::Tensor& driver_arrival,
      const torch::Tensor& driver_slew, const torch::Tensor& z, TimingSense sense,
      const ActiveNetView* active_view, bool collect_buffer_drv) const;
  mutable std::optional<TransferView> full_transfer_view_;
  std::optional<std::vector<bool>> fixed_count_net_mask() const;
  SegmentCountTimingResult forward_impl(const torch::Tensor& driver_arrival,
                                        const torch::Tensor& driver_slew,
                                        const torch::Tensor& z,
                                        TimingSense sense = TimingSense::Base,
                                        bool zero_z_call = false,
                                        const ActiveNetView* active_view = nullptr,
                                        bool collect_buffer_drv = true) const;
  void maybe_write_device_probe(const torch::Tensor& rise_driver_arrival,
                                const torch::Tensor& rise_driver_slew,
                                const SegmentCountTimingResult& rise,
                                const torch::Tensor& fall_driver_arrival,
                                const torch::Tensor& fall_driver_slew,
                                const SegmentCountTimingResult& fall,
                                bool partial_result = false) const;
  void maybe_write_profile() const;

  struct ProfileState {
    std::string path;
    bool enabled = false;
    std::uint64_t update_level_calls = 0;
    std::uint64_t update_level_net_rows = 0;
    std::uint64_t update_level_target_net_rows = 0;
    std::uint64_t overlay_driver_caps_calls = 0;
    std::uint64_t forward_calls = 0;
    std::uint64_t forward_actual_z_calls = 0;
    std::uint64_t forward_zero_z_calls = 0;
    std::uint64_t forward_edge_count = 0;
    std::uint64_t forward_segment_count = 0;
    std::uint64_t forward_max_edge_count = 0;
    std::uint64_t forward_max_segment_count = 0;
    double update_level_wall_ms = 0.0;
    double overlay_driver_caps_wall_ms = 0.0;
    double forward_wall_ms = 0.0;
    double forward_actual_z_wall_ms = 0.0;
    double forward_zero_z_wall_ms = 0.0;
    double index_cache_construction_ms = 0.0;
    double forward_rise_wall_ms = 0.0;
    double forward_fall_wall_ms = 0.0;
    std::uint64_t forward_rise_calls = 0;
    std::uint64_t forward_fall_calls = 0;
    std::unordered_set<std::int64_t> target_net_ids;
    std::unordered_map<std::int64_t, std::uint64_t> target_net_row_counts;
  };

  SegmentCountTopology topology_;
  SegmentCountState state_;
  bool timing_active_only_ = true;
  torch::Tensor state_pin_, pin_net_;
  bool smooth_static_arrivals_;
  double aggregation_tau_ps_;
  std::vector<NetInfo> nets_;
  std::vector<std::vector<int64_t>> edges_by_parent_level_;
  std::unordered_map<int64_t, int64_t> net_index_by_id_;
  std::unordered_map<int64_t, int64_t> sink_index_by_pin_;
  std::vector<int64_t> pin_net_cpu_, net_index_dense_, sink_index_dense_;
  int64_t lookup_net_index(int64_t net_id) const {
    if (net_id >= 0 && static_cast<size_t>(net_id) < net_index_dense_.size()) {
      return net_index_dense_[static_cast<size_t>(net_id)];
    }
    const auto it = net_index_by_id_.find(net_id);
    return it == net_index_by_id_.end() ? -1 : it->second;
  }
  int64_t lookup_sink_index(int64_t pin_id) const {
    if (pin_id >= 0 && static_cast<size_t>(pin_id) < sink_index_dense_.size()) {
      return sink_index_dense_[static_cast<size_t>(pin_id)];
    }
    const auto it = sink_index_by_pin_.find(pin_id);
    return it == sink_index_by_pin_.end() ? -1 : it->second;
  }
  // Immutable CPU index tensors are shared by every forward.  Keeping these
  // in the provider removes repeated values_i64()/torch::tensor materializing
  // from the sparse callback without changing the autograd expressions.
  torch::Tensor edge_parent_index_, edge_child_index_, edge_to_segment_index_;
  std::vector<int64_t> edge_to_segment_ids_cpu_, edge_level_cpu_;
  torch::Tensor segment_positions_, segment_ids_;
  torch::Tensor root_indices_, root_net_indices_, sink_node_indices_;
  std::vector<torch::Tensor> edge_level_indices_;
  mutable ProfileState profile_;
  mutable bool profile_written_ = false;
  mutable bool device_probe_written_ = false;
};

}  // namespace ecc_placeopt::ops
