#pragma once

/// @file candidate_timing_provider.h
/// @brief Buffer-candidate timing provider for the sparse timing net lane.
///
/// The provider owns the fixed candidate-expanded RC forest produced by
/// CandidateSet and evaluates it with one typed BufferState.  It is deliberately
/// independent of the buffering scheduler: activation is an input tensor and
/// the returned tensors remain connected to that tensor for the raw gradient
/// used by CandidateScheduler (P7.4).

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/ops/buffer_insertion/buffer_state.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_set.h>
#include <ecc_placeopt/ops/timing_propagation/timing_net_provider.h>
#include <ecc_placeopt/tensor_identity.h>

#include <memory>
#include <map>
#include <optional>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ecc_placeopt::ops {

/// Values at the physical sinks of the packed candidate forest.  The node
/// vectors are exposed for diagnostics and for the scheduler's optional
/// coordinate probe; the sparse callback only consumes the sink vectors.
struct CandidateTimingResult {
  torch::Tensor lout, lin, effective_node_cap;
  torch::Tensor arrival_in, arrival_out, slew_in, slew_out;
  torch::Tensor sink_arrival, sink_slew, sink_load, sink_cap;
  torch::Tensor sink_pin_id, sink_net_index;
};

/// Fixed-topology timing owner for the candidate buffering lane.
class CandidateTimingProvider : public TimingNetProvider {
 public:
  enum class TimingSense { Rise, Fall };
  CandidateTimingProvider(PackedCandidateTopology topology, BufferState state,
                          BufferDriveLibrary drive_library,
                          torch::Tensor state_pin = {}, torch::Tensor pin_net = {});
  ~CandidateTimingProvider() override;

  /// Evaluate all candidate-bearing nets.  Driver vectors are indexed by the
  /// packed topology's net order (not by global net id).
  CandidateTimingResult forward(const torch::Tensor& driver_arrival,
                                const torch::Tensor& driver_slew,
                                TimingSense sense = TimingSense::Rise) const;

  void bind_live_geometry(const TimingNetGeometry& geometry) override;
  void clear_live_geometry() noexcept override;
  void begin_forward() override;
  /// Outside a candidate gradient probe, ordinary timing owns unbuffered nets.
  void set_timing_active_only(bool enabled) { timing_active_only_ = enabled; begin_forward(); }

  /// Apply the dynamic provider's driver-net-cap overlay to the two pin-net
  /// cap lanes used by TimingPropagation's cap violation and cell LUT path.
  /// The returned tensors retain the activation autograd graph.
  TimingPair overlay_driver_caps(const TimingPair& base_caps) const override;

  /// Replace candidate-bearing rows in a sparse timing level.  `base` is the
  /// ordinary net AAT result and is returned unchanged for rows that are not
  /// represented by this provider.
  TimingLanes update_level(const SparseTimingLevel& level, const TimingLanes& lanes,
                           const TimingPair& delays, const TimingPair& impulses,
                           const TimingLanes& base) const override;

  void set_state(const BufferState& state) {
    TORCH_CHECK(state.activation.defined() && state.activation.device() == state_.activation.device(),
                "candidate state device changes require a new provider");
    state_ = state;
    validate();
    begin_forward();
  }
  /// Match Python's typed_candidate_gradient probe.  During one typed pass,
  /// inactive rows use only this drive type while already active one-hot rows
  /// retain their selected type.  The mode is cleared after the pass.
  void set_gradient_drive_type(std::optional<int64_t> drive_type) {
    if (drive_type) {
      TORCH_CHECK(*drive_type >= 0 && *drive_type < state_.activation.size(1),
                  "candidate timing gradient drive type is out of range");
    }
    gradient_drive_type_ = drive_type;
    shared_gradient_probe_ = false;
    begin_forward();
  }
  void clear_gradient_drive_type() { gradient_drive_type_.reset(); begin_forward(); }
  /// Match the reference CPU native candidate extension's shared typed pass:
  /// the inactive forward is evaluated at drive type 0, while the activation
  /// graph carries a per-type cap/delay/slew tangent for every column.
  void set_shared_gradient_probe(bool enabled = true) {
    shared_gradient_probe_ = enabled;
    if (enabled) gradient_drive_type_.reset();
    begin_forward();
  }
  void clear_shared_gradient_probe() { shared_gradient_probe_ = false; begin_forward(); }
  const BufferState& state() const { return state_; }
  const PackedCandidateTopology& topology() const { return topology_; }
  const BufferDriveLibrary& drive_library() const { return drive_library_; }

 private:
  struct ActiveNetView {
    torch::Tensor net_indices, candidate_indices, node_indices;
    std::unordered_map<int64_t, int64_t> sink_local_by_global;
    std::unique_ptr<CandidateTimingProvider> provider;
  };

  struct LevelUpdatePlan {
    bool empty = true;
    const ActiveNetView* view = nullptr;
    int64_t target_net_count = 0;
    size_t active_net_count = 0;
    torch::Tensor row_index;
    torch::Tensor source_index;
    torch::Tensor sink_index;
    torch::Tensor drv_src_tensor;
    torch::Tensor drv_net_tensor;
  };

  struct LevelCacheKey {
    const void* net_ptr = nullptr;
    int64_t net_rows = 0;
    const void* pins_ptr = nullptr;
    int64_t pins_numel = 0;
    uint64_t mask_version = 0;
    int8_t device_type = 0;
    int8_t device_index = -1;
    bool active_nets_enabled = true;
    bool operator==(const LevelCacheKey& o) const {
      return net_ptr == o.net_ptr && net_rows == o.net_rows
             && pins_ptr == o.pins_ptr && pins_numel == o.pins_numel
             && mask_version == o.mask_version
             && device_type == o.device_type && device_index == o.device_index
             && active_nets_enabled == o.active_nets_enabled;
    }
  };
  struct LevelCacheKeyHash {
    size_t operator()(const LevelCacheKey& k) const noexcept {
      size_t h = std::hash<const void*>{}(k.net_ptr);
      h ^= std::hash<int64_t>{}(k.net_rows) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= std::hash<const void*>{}(k.pins_ptr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= std::hash<uint64_t>{}(k.mask_version) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= static_cast<size_t>((k.device_type << 8) ^ k.device_index ^ (k.active_nets_enabled ? 0x10000 : 0))
           + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return h;
    }
  };

  struct NetworkResult {
    torch::Tensor lout, lin, effective_node_cap, arrival_in, arrival_out, slew_in, slew_out;
  };

  NetworkResult run_network(const torch::Tensor& driver_arrival,
                            const torch::Tensor& driver_slew,
                            const torch::Tensor& candidate_bu,
                            const torch::Tensor& candidate_input_cap,
                            const torch::Tensor& candidate_delay,
                            const torch::Tensor& candidate_output_slew,
                            const torch::Tensor& typed_activation = {},
                            const torch::Tensor& typed_input_cap = {},
                            const torch::Tensor& typed_delay = {},
                            const torch::Tensor& typed_output_slew = {},
                            TimingSense sense = TimingSense::Rise) const;
  torch::Tensor lookup_device_lut(const torch::Tensor& input_slew,
                                  const torch::Tensor& output_load,
                                  const torch::Tensor& table) const;
  torch::Tensor candidate_node_values(const torch::Tensor& values,
                                      const torch::Tensor& candidate_node_id,
                                      int64_t node_count) const;
  void validate() const;
  void build_index_cache();
  const ActiveNetView& active_net_view(const std::vector<int64_t>& net_indices) const;
  CandidateTimingResult forward_view(const ActiveNetView& view, const torch::Tensor& arrival,
                                    const torch::Tensor& slew, TimingSense sense,
                                    bool inputs_already_compact = false) const;
  void write_profile() const;

  struct Profile {
    bool enabled = false;
    std::string path;
    std::uint64_t update_calls = 0, active_update_calls = 0, active_net_count_sum = 0;
    std::uint64_t forward_calls = 0, shared_gradient_forwards = 0, network_calls = 0;
    std::uint64_t typed_network_calls = 0, native_network_calls = 0;
    std::uint64_t network_node_visits = 0, lut_calls = 0, lut_row_visits = 0;
    std::uint64_t overlay_calls = 0;
    std::uint64_t active_view_builds = 0, active_view_hits = 0;
    double update_ms = 0.0, forward_ms = 0.0, network_ms = 0.0, lut_ms = 0.0;
    double network_prepare_ms = 0.0, network_load_ms = 0.0, network_arrival_slew_ms = 0.0;
    double overlay_ms = 0.0;
  };

  PackedCandidateTopology topology_;
  BufferState state_;
  BufferDriveLibrary drive_library_;
  // buffer_library's nominal cap/delay/slew for the coordinate probe.
  std::array<torch::Tensor, 3> nominal_device_values_;
  torch::Tensor state_pin_, pin_net_;
  std::optional<int64_t> gradient_drive_type_;
  bool shared_gradient_probe_ = false;
  bool timing_active_only_ = false;
  std::vector<uint8_t> timing_net_mask_;
  uint64_t timing_net_mask_version_ = 0;
  int64_t driver_pin_min_ = 0;
  int64_t driver_pin_max_ = -1;
  bool has_driver_pin_range_ = false;
  std::shared_ptr<Profile> profile_ = std::make_shared<Profile>();
  struct LiveElectrical {
    torch::Tensor edge_r, edge_c;
    TimingPair pin_caps;
  };
  std::optional<LiveElectrical> live_electrical_;
  bool profile_owner_ = true;
  std::vector<torch::Tensor> level_nodes_, level_edge_parents_, level_edge_children_;
  torch::Tensor root_nodes_, root_nets_;
  // Cached host-side topology & per-net CSRs so active_net_view() is O(|active_nodes|) with zero D2H.
  std::vector<int64_t> host_net_topo_start_, host_topo_, host_parents_, host_node_nets_;
  std::vector<int64_t> host_edge_starts_, host_children_;
  std::vector<int64_t> host_edge_parents_, host_edge_children_;
  std::vector<int64_t> host_candidates_, host_sinks_;
  std::vector<int64_t> net_edges_start_, net_edges_ids_;
  std::vector<int64_t> net_cands_start_, net_cands_rows_;
  std::vector<int64_t> net_sinks_start_, net_sinks_rows_;
  mutable std::vector<int64_t> net_local_scratch_, node_local_scratch_;
  mutable std::map<std::vector<int64_t>, ActiveNetView> active_views_;
  mutable std::unordered_map<LevelCacheKey, LevelUpdatePlan, LevelCacheKeyHash> level_update_cache_;
  std::unordered_map<int64_t, int64_t> net_index_by_id_;
  std::unordered_map<int64_t, int64_t> sink_index_by_pin_;
  std::unordered_map<int64_t, int64_t> driver_net_by_pin_;
  std::vector<int64_t> pin_net_cpu_, net_index_dense_, sink_index_dense_, driver_net_dense_;
  int64_t lookup_driver_net_index(int64_t pin_id) const {
    if (pin_id >= 0 && static_cast<size_t>(pin_id) < driver_net_dense_.size()) {
      return driver_net_dense_[static_cast<size_t>(pin_id)];
    }
    const auto it = driver_net_by_pin_.find(pin_id);
    return it == driver_net_by_pin_.end() ? -1 : it->second;
  }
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
};

}  // namespace ecc_placeopt::ops
