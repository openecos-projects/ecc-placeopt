#include <ecc_placeopt/runtime_profile.h>
// Candidate timing provider for the P7 candidate buffering lane.
//
// The implementation keeps the candidate forest in its packed form and uses
// ordinary LibTorch tensor expressions for the scalar state values.  This is
// intentional at P7.3: the expressions preserve the autograd graph from the
// sparse net callback to BufferState::activation.  A later performance change
// may replace run_network with a fused kernel without changing this owner or
// its structures.

#include <ecc_placeopt/ops/buffer_insertion/candidate_timing_provider.h>
#include <ecc_placeopt/ops/net_subgraph_timing/candidate_transfer.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>
#include <ecc_placeopt/ops/net_subgraph_timing/segment_count_live_geometry.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

namespace ecc_placeopt::ops {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point started) {
  return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
}

class ProfileTimer {
 public:
  ProfileTimer(bool enabled, double& total)
      : total_(enabled ? &total : nullptr), started_(enabled ? Clock::now() : Clock::time_point{}) {}
  ~ProfileTimer() { if (total_) *total_ += elapsed_ms(started_); }

 private:
  double* total_;
  Clock::time_point started_;
};

torch::Tensor cpu_long(const torch::Tensor& value) {
  return value.detach().to(torch::kCPU, torch::kLong).contiguous();
}

std::vector<int64_t> values_i64(const torch::Tensor& value) {
  auto x = cpu_long(value);
  const auto* ptr = x.data_ptr<int64_t>();
  return std::vector<int64_t>(ptr, ptr + x.numel());
}

torch::Tensor scalar_zero(const torch::TensorOptions& options) {
  return torch::zeros({}, options);
}

}  // namespace

CandidateTimingProvider::CandidateTimingProvider(PackedCandidateTopology topology, BufferState state,
                                                 BufferDriveLibrary drive_library, torch::Tensor state_pin,
                                                 torch::Tensor pin_net)
    : topology_(std::move(topology)), state_(std::move(state)), drive_library_(std::move(drive_library)),
      state_pin_(std::move(state_pin)), pin_net_(std::move(pin_net)) {
  const auto& env = runtime_env();
  if (!env.candidate_profile_json.empty()) {
    profile_->enabled = true;
    profile_->path = env.candidate_profile_json;
  }
  const auto topo_net_ids = values_i64(topology_.net_ids);
  net_index_by_id_.reserve(topo_net_ids.size());
  int64_t max_net_id = -1;
  for (const auto net : topo_net_ids) {
    if (net > max_net_id) max_net_id = net;
  }
  if (max_net_id >= 0 && max_net_id <= 2000000) {
    net_index_dense_.assign(static_cast<size_t>(max_net_id + 1), -1);
  }
  for (const auto net : topo_net_ids) {
    if (net_index_by_id_.count(net)) throw std::invalid_argument("candidate timing topology has duplicate net id");
    const int64_t idx = static_cast<int64_t>(net_index_by_id_.size());
    net_index_by_id_.emplace(net, idx);
    if (net >= 0 && static_cast<size_t>(net) < net_index_dense_.size()) {
      net_index_dense_[static_cast<size_t>(net)] = idx;
    }
  }
  const auto sink_pins = values_i64(topology_.sink_pin_id);
  sink_index_by_pin_.reserve(sink_pins.size());
  int64_t max_sink_pin = -1;
  for (const auto sp : sink_pins) {
    if (sp > max_sink_pin) max_sink_pin = sp;
  }
  if (max_sink_pin >= 0 && max_sink_pin <= 2000000) {
    sink_index_dense_.assign(static_cast<size_t>(max_sink_pin + 1), -1);
  }
  if (pin_net_.defined()) pin_net_cpu_ = values_i64(pin_net_);
  for (int64_t i = 0; i < static_cast<int64_t>(sink_pins.size()); ++i) {
    if (sink_index_by_pin_.count(sink_pins[i])) throw std::invalid_argument("candidate timing topology has duplicate sink pin");
    sink_index_by_pin_.emplace(sink_pins[i], i);
    if (sink_pins[i] >= 0 && static_cast<size_t>(sink_pins[i]) < sink_index_dense_.size()) {
      sink_index_dense_[static_cast<size_t>(sink_pins[i])] = i;
    }
  }
  if (topology_.driver_pin_id.defined() && topology_.driver_pin_id.numel() > 0) {
    const auto drv_pins = values_i64(topology_.driver_pin_id);
    driver_net_by_pin_.reserve(drv_pins.size());
    int64_t min_drv_pin = drv_pins.front();
    int64_t max_drv_pin = drv_pins.front();
    for (const auto dp : drv_pins) {
      if (dp < min_drv_pin) min_drv_pin = dp;
      if (dp > max_drv_pin) max_drv_pin = dp;
    }
    driver_pin_min_ = min_drv_pin;
    driver_pin_max_ = max_drv_pin;
    has_driver_pin_range_ = true;
    if (max_drv_pin >= 0 && max_drv_pin <= 2000000) {
      driver_net_dense_.assign(static_cast<size_t>(max_drv_pin + 1), -1);
    }
    for (int64_t i = 0; i < static_cast<int64_t>(drv_pins.size()); ++i) {
      const auto dp = drv_pins[static_cast<size_t>(i)];
      driver_net_by_pin_[dp] = i;
      if (dp >= 0 && static_cast<size_t>(dp) < driver_net_dense_.size()) {
        driver_net_dense_[static_cast<size_t>(dp)] = i;
      }
    }
  }
  validate();
  const auto& caps = drive_library_.device_lut.input_cap_by_size;
  if (!drive_library_.drives.empty()) {
    TORCH_CHECK(static_cast<int64_t>(drive_library_.drives.size()) == caps.numel(),
                "candidate nominal drive table does not match device LUT types");
    std::array<std::vector<double>, 3> nominal;
    for (const auto& drive : drive_library_.drives) {
      nominal[0].push_back(drive.input_cap);
      nominal[1].push_back(drive.delay);
      nominal[2].push_back(drive.output_slew);
    }
    for (size_t i = 0; i < nominal.size(); ++i) nominal_device_values_[i] = torch::tensor(nominal[i], caps.options());
  } else {
    // Synthetic device-only fixtures use the same nominal query point as
    // buffer_library: zero input slew and load equal to that type's cap.
    nominal_device_values_[0] = caps;
    nominal_device_values_[1] = lookup_device_lut(torch::zeros_like(caps), caps,
        drive_library_.device_lut.delay_lut).diagonal().clone();
    nominal_device_values_[2] = lookup_device_lut(torch::zeros_like(caps), caps,
        drive_library_.device_lut.output_slew_lut).diagonal().clone();
  }
  build_index_cache();
  const auto device = state_.activation.device();
  topology_ = topology_.to(device);
  for (auto* levels : {&level_nodes_, &level_edge_parents_, &level_edge_children_}) {
    for (auto& index : *levels) index = index.to(device);
  }
  root_nodes_ = root_nodes_.to(device);
  root_nets_ = root_nets_.to(device);
}

CandidateTimingProvider::~CandidateTimingProvider() {
  write_profile();
}

void CandidateTimingProvider::bind_live_geometry(const TimingNetGeometry& geometry) {
  TORCH_CHECK(!live_electrical_, "candidate live geometry is already bound");
  TORCH_CHECK(topology_.topology_generation < 0 || topology_.topology_generation == geometry.topology_generation,
              "candidate provider belongs to a stale Steiner topology generation");
  const auto& originals = topology_.flat_topo_node_id;
  const auto& splits = topology_.candidate_node_id;
  TORCH_CHECK(originals.defined() && originals.numel() == topology_.node_capacitance.numel()
      && topology_.candidate_parent_node_id.defined() && topology_.candidate_child_node_id.defined()
      && topology_.candidate_split_ratio.defined()
      && topology_.candidate_parent_node_id.numel() == splits.numel()
      && topology_.candidate_child_node_id.numel() == splits.numel()
      && topology_.candidate_split_ratio.numel() == splits.numel(),
      "candidate live geometry requires original nodes and split endpoints");
  const bool has_static_mask = topology_.static_rc_edge_mask.defined()
      && topology_.static_rc_edge_mask.numel() > 0;
  torch::Tensor static_mask;
  if (has_static_mask) {
    TORCH_CHECK(topology_.static_rc_edge_mask.numel() == originals.numel(),
                "candidate static_rc_edge_mask length must match compact node count");
    static_mask = topology_.static_rc_edge_mask.to(geometry.x.device(), torch::kBool);
    if (!static_mask.any().item<bool>()) static_mask = torch::Tensor{};
  }
  const auto checked_originals =
      static_mask.defined() ? originals.to(geometry.x.device(), torch::kLong).masked_fill(static_mask, 0)
                            : originals;
  TORCH_CHECK((checked_originals < geometry.x.numel()).all().item<bool>(),
              "candidate original node exceeds live coordinates");
  auto covered = (originals.to(geometry.x.device(), torch::kLong) >= 0);
  if (static_mask.defined()) covered = covered | static_mask;
  covered.index_fill_(0, splits.to(geometry.x.device(), torch::kLong), true);
  TORCH_CHECK(covered.all().item<bool>(), "candidate live geometry contains an unmapped node");
  // Discrete probes hold geometry and cell state fixed. Sizing forwards keep
  // the current pin-cap graph so actions affect accepted buffer trees.
  const bool probe = shared_gradient_probe_ || gradient_drive_type_.has_value();
  const auto x = probe ? geometry.x.detach() : geometry.x;
  const auto y = probe ? geometry.y.detach() : geometry.y;
  auto source = originals.to(x.device(), torch::kLong).clamp_min(0);
  if (static_mask.defined()) source = source.masked_fill(static_mask, 0);
  auto splits_dev = splits.to(x.device(), torch::kLong);
  auto parent = topology_.candidate_parent_node_id.to(x.device(), torch::kLong);
  auto child = topology_.candidate_child_node_id.to(x.device(), torch::kLong);
  auto ratio = topology_.candidate_split_ratio.to(x.options());
  if (static_mask.defined() && splits_dev.numel() > 0) {
    const auto keep_splits = ~static_mask.index_select(0, splits_dev);
    splits_dev = splits_dev.index({keep_splits});
    parent = parent.index({keep_splits});
    child = child.index({keep_splits});
    ratio = ratio.index({keep_splits});
  }
  const auto coordinates = [&](const torch::Tensor& values) {
    auto compact = values.index_select(0, source);
    if (splits_dev.numel() == 0) return compact;
    auto split = (1. - ratio) * values.index_select(0, parent) + ratio * values.index_select(0, child);
    return compact.index_copy(0, splits_dev, split);
  };
  auto compact_x = coordinates(x), compact_y = coordinates(y);
  const auto parents = topology_.pin_fa.to(x.device(), torch::kLong);
  auto live = build_live_edge_geometry(compact_x, compact_y, parents.clamp_min(0),
      torch::arange(parents.numel(), parents.options()), geometry.r_unit, geometry.c_unit,
      geometry.scale_factor, geometry.dbu);
  const auto nonroot = parents >= 0;
  TimingPair caps;
  for (int phase = 0; phase < 2; ++phase) {
    const auto pin_caps = probe ? geometry.pin_caps[phase].detach() : geometry.pin_caps[phase];
    caps[phase] = torch::zeros_like(topology_.node_capacitance, pin_caps.options()).index_copy(0,
        topology_.sink_node_id.to(pin_caps.device(), torch::kLong),
        pin_caps.index_select(0, topology_.sink_pin_id.to(pin_caps.device(), torch::kLong)));
  }
  const auto options = state_.activation.options();
  auto edge_r = torch::where(nonroot, live.edge_resistance, 0.).to(options);
  auto edge_c = torch::where(nonroot, live.edge_capacitance, 0.).to(options);
  if (static_mask.defined()) {
    edge_r = torch::where(static_mask.to(edge_r.device()), topology_.edge_resistance.to(options), edge_r);
    if (topology_.edge_capacitance.defined() && topology_.edge_capacitance.numel() == edge_c.numel()) {
      edge_c = torch::where(static_mask.to(edge_c.device()), topology_.edge_capacitance.to(options), edge_c);
    }
  }
  live_electrical_ = LiveElectrical{std::move(edge_r), std::move(edge_c),
      {caps[0].to(options), caps[1].to(options)}};
}

void CandidateTimingProvider::clear_live_geometry() noexcept {
  live_electrical_.reset();
}

void CandidateTimingProvider::begin_forward() {
  std::vector<uint8_t> new_mask;
  if (timing_active_only_ && !shared_gradient_probe_ && !gradient_drive_type_) {
    new_mask.resize(static_cast<size_t>(topology_.net_ids.numel()), 0);
    const auto active = (state_.activation.detach().sum(1) > 0.).to(torch::kCPU).contiguous();
    const auto* flags = active.data_ptr<bool>();
    for (size_t row = 0; row < host_candidates_.size(); ++row) {
      if (flags[row]) {
        const auto net = host_node_nets_[static_cast<size_t>(host_candidates_[row])];
        new_mask.at(static_cast<size_t>(net)) = 1;
      }
    }
  }
  if (new_mask != timing_net_mask_) {
    timing_net_mask_ = std::move(new_mask);
    ++timing_net_mask_version_;
    level_update_cache_.clear();
  }
}

void CandidateTimingProvider::write_profile() const {
  if (!profile_owner_ || !profile_->enabled) return;
  try {
    nlohmann::ordered_json document = {
        {"artifact", "candidate_timing_provider_profile"}, {"artifact_version", 1},
        {"topology", {{"nets", topology_.net_ids.numel()},
                      {"nodes", topology_.node_capacitance.numel()},
                      {"candidates", topology_.candidate_node_id.numel()}}},
        {"update_level", {{"calls", profile_->update_calls},
                          {"active_calls", profile_->active_update_calls},
                          {"active_net_count_sum", profile_->active_net_count_sum},
                          {"wall_ms", profile_->update_ms}}},
        {"active_views", {{"builds", profile_->active_view_builds}, {"hits", profile_->active_view_hits}}},
        {"forward", {{"calls", profile_->forward_calls},
                     {"shared_gradient_calls", profile_->shared_gradient_forwards},
                     {"wall_ms", profile_->forward_ms}}},
        {"network", {{"calls", profile_->network_calls},
                     {"typed_calls", profile_->typed_network_calls},
                     {"native_calls", profile_->native_network_calls},
                     {"node_visits", profile_->network_node_visits},
                     {"wall_ms", profile_->network_ms},
                     {"prepare_ms", profile_->network_prepare_ms},
                     {"load_ms", profile_->network_load_ms},
                     {"arrival_slew_ms", profile_->network_arrival_slew_ms}}},
        {"lut", {{"calls", profile_->lut_calls}, {"row_visits", profile_->lut_row_visits},
                 {"wall_ms", profile_->lut_ms}}},
        {"overlay_driver_caps", {{"calls", profile_->overlay_calls}, {"wall_ms", profile_->overlay_ms}}},
    };
    std::ofstream output(profile_->path);
    if (output) output << document.dump(2) << '\n';
    std::ofstream history(profile_->path + ".jsonl", std::ios::app);
    if (history) history << document.dump() << '\n';
  } catch (...) {
    // Diagnostic output must not change the production failure boundary.
  }
}

void CandidateTimingProvider::validate() const {
  TORCH_CHECK(topology_.net_ids.defined() && topology_.net_topo_start.defined(),
              "candidate timing provider needs packed net topology");
  TORCH_CHECK(topology_.net_flat_topo_sort.defined() && topology_.pin_fa.defined() &&
                  topology_.edge_start.defined() && topology_.flat_pin_to.defined(),
              "candidate timing provider needs packed forest CSR");
  TORCH_CHECK(topology_.edge_resistance.defined() && topology_.node_capacitance.defined(),
              "candidate timing provider needs packed RC vectors");
  TORCH_CHECK(topology_.candidate_node_id.defined(), "candidate timing provider needs candidate node ids");
  TORCH_CHECK(state_.activation.defined() && state_.activation.dim() == 2,
              "candidate timing activation must be a [candidate, drive] matrix");
  TORCH_CHECK(state_.activation.size(0) == topology_.candidate_node_id.numel(),
              "candidate timing activation/candidate count mismatch");
  TORCH_CHECK(drive_library_.device_lut.input_cap_by_size.defined() &&
                  drive_library_.device_lut.input_slew_axis.defined() &&
                  drive_library_.device_lut.output_load_axis.defined() &&
                  drive_library_.device_lut.delay_lut.defined() &&
                  drive_library_.device_lut.output_slew_lut.defined(),
              "candidate timing provider needs a complete device LUT");
  const auto types = state_.activation.size(1);
  TORCH_CHECK(drive_library_.device_lut.input_cap_by_size.numel() == types &&
                  drive_library_.device_lut.delay_lut.size(0) == types &&
                  drive_library_.device_lut.output_slew_lut.size(0) == types,
              "candidate timing drive type count does not match the device LUT");
  TORCH_CHECK(topology_.pin_fa.numel() == topology_.node_capacitance.numel() &&
                  topology_.edge_resistance.numel() == topology_.node_capacitance.numel() &&
                  topology_.edge_start.numel() == topology_.node_capacitance.numel() + 1,
              "candidate timing packed forest node vectors have inconsistent sizes");
  TORCH_CHECK(topology_.net_topo_start.numel() == topology_.net_ids.numel() + 1,
              "candidate timing net offsets have inconsistent size");
  TORCH_CHECK(topology_.driver_arrival.numel() == topology_.net_ids.numel() &&
                  topology_.driver_slew.numel() == topology_.net_ids.numel(),
              "candidate timing driver defaults have inconsistent size");
  TORCH_CHECK(topology_.sink_node_id.defined() && topology_.sink_net_index.defined() &&
                  topology_.sink_pin_id.defined() && topology_.sink_node_id.numel() == topology_.sink_net_index.numel() &&
                  topology_.sink_node_id.numel() == topology_.sink_pin_id.numel(),
              "candidate timing sink vectors have inconsistent sizes");
  if (topology_.edge_capacitance.defined() && topology_.edge_capacitance.numel()) {
    TORCH_CHECK(topology_.edge_capacitance.numel() == topology_.node_capacitance.numel(),
                "candidate timing edge capacitance has inconsistent size");
  }
}

void CandidateTimingProvider::build_index_cache() {
  const auto options = torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
  topology_.pin_fa = cpu_long(topology_.pin_fa);
  const auto parents = values_i64(topology_.pin_fa);
  if (!topology_.edge_parent_compact_id.defined() || !topology_.edge_child_compact_id.defined()) {
    const auto starts = values_i64(topology_.edge_start);
    const auto children = values_i64(topology_.flat_pin_to);
    std::vector<int64_t> edge_parents, edge_children;
    for (int64_t node = 0; node < static_cast<int64_t>(parents.size()); ++node) {
      for (int64_t edge = starts[node]; edge < starts[node + 1]; ++edge) {
        edge_parents.push_back(node);
        edge_children.push_back(children[edge]);
      }
    }
    topology_.edge_parent_compact_id = torch::tensor(edge_parents, options);
    topology_.edge_child_compact_id = torch::tensor(edge_children, options);
  }
  topology_.edge_parent_compact_id = cpu_long(topology_.edge_parent_compact_id);
  topology_.edge_child_compact_id = cpu_long(topology_.edge_child_compact_id);
  if (!topology_.node_level.defined() || !topology_.node_net_index.defined()) {
    const auto topo = values_i64(topology_.net_flat_topo_sort);
    const auto starts = values_i64(topology_.net_topo_start);
    std::vector<int64_t> levels(parents.size(), 0), nets(parents.size(), -1);
    for (int64_t net = 0; net + 1 < static_cast<int64_t>(starts.size()); ++net) {
      for (int64_t i = starts[net]; i < starts[net + 1]; ++i) {
        const auto node = topo[i];
        nets[node] = net;
        if (parents[node] >= 0) levels[node] = levels[parents[node]] + 1;
      }
    }
    topology_.node_level = torch::tensor(levels, options);
    topology_.node_net_index = torch::tensor(nets, options);
  }
  topology_.node_level = cpu_long(topology_.node_level);
  topology_.node_net_index = cpu_long(topology_.node_net_index);
  const auto levels = values_i64(topology_.node_level);
  const auto edge_parents = values_i64(topology_.edge_parent_compact_id);
  const auto edge_children = values_i64(topology_.edge_child_compact_id);
  std::vector<std::vector<int64_t>> nodes_by_level, parents_by_level, children_by_level;
  for (int64_t node = 0; node < static_cast<int64_t>(levels.size()); ++node) {
    TORCH_CHECK(levels[node] >= 0, "candidate forest has a negative node level");
    if (levels[node] >= static_cast<int64_t>(nodes_by_level.size())) nodes_by_level.resize(levels[node] + 1);
    nodes_by_level[levels[node]].push_back(node);
  }
  parents_by_level.resize(nodes_by_level.size());
  children_by_level.resize(nodes_by_level.size());
  for (size_t edge = 0; edge < edge_parents.size(); ++edge) {
    const auto level = levels[edge_parents[edge]];
    parents_by_level[level].push_back(edge_parents[edge]);
    children_by_level[level].push_back(edge_children[edge]);
  }
  for (size_t level = 0; level < nodes_by_level.size(); ++level) {
    level_nodes_.push_back(torch::tensor(nodes_by_level[level], options));
    level_edge_parents_.push_back(torch::tensor(parents_by_level[level], options));
    level_edge_children_.push_back(torch::tensor(children_by_level[level], options));
  }
  root_nodes_ = level_nodes_.empty() ? torch::empty({0}, options) : level_nodes_[0];
  root_nets_ = topology_.node_net_index.index_select(0, root_nodes_);

  // Cache host-side topology & per-net CSRs once so active_net_view() runs in O(|active_nodes|)
  // without copying full-chip tensors from GPU or scanning all edges/candidates/sinks per level.
  host_net_topo_start_ = values_i64(topology_.net_topo_start);
  host_topo_ = values_i64(topology_.net_flat_topo_sort);
  host_parents_ = std::move(parents);
  host_node_nets_ = values_i64(topology_.node_net_index);
  host_edge_starts_ = values_i64(topology_.edge_start);
  host_children_ = values_i64(topology_.flat_pin_to);
  host_edge_parents_ = std::move(edge_parents);
  host_edge_children_ = std::move(edge_children);
  host_candidates_ = values_i64(topology_.candidate_node_id);
  host_sinks_ = values_i64(topology_.sink_node_id);

  const size_t num_nets = static_cast<size_t>(topology_.net_ids.numel());
  auto build_net_csr = [&](const std::vector<int64_t>& node_ids,
                           std::vector<int64_t>& starts_out,
                           std::vector<int64_t>& rows_out) {
    starts_out.assign(num_nets + 1, 0);
    for (const int64_t node : node_ids) {
      const auto net = host_node_nets_[static_cast<size_t>(node)];
      if (net >= 0 && static_cast<size_t>(net) < num_nets) {
        ++starts_out[static_cast<size_t>(net) + 1];
      }
    }
    for (size_t n = 0; n < num_nets; ++n) starts_out[n + 1] += starts_out[n];
    rows_out.resize(static_cast<size_t>(starts_out.back()));
    std::vector<int64_t> cursor = starts_out;
    for (size_t row = 0; row < node_ids.size(); ++row) {
      const auto net = host_node_nets_[static_cast<size_t>(node_ids[row])];
      if (net >= 0 && static_cast<size_t>(net) < num_nets) {
        rows_out[static_cast<size_t>(cursor[static_cast<size_t>(net)]++)] = static_cast<int64_t>(row);
      }
    }
  };
  build_net_csr(host_edge_parents_, net_edges_start_, net_edges_ids_);
  build_net_csr(host_candidates_, net_cands_start_, net_cands_rows_);
  build_net_csr(host_sinks_, net_sinks_start_, net_sinks_rows_);
  net_local_scratch_.assign(num_nets, -1);
  node_local_scratch_.assign(host_parents_.size(), -1);
}

const CandidateTimingProvider::ActiveNetView& CandidateTimingProvider::active_net_view(
    const std::vector<int64_t>& net_indices) const {
  if (const auto found = active_views_.find(net_indices); found != active_views_.end()) {
    if (profile_->enabled) ++profile_->active_view_hits;
    return found->second;
  }
  const auto options = torch::TensorOptions().dtype(torch::kLong).device(state_.activation.device());
  const auto& starts = host_net_topo_start_;
  const auto& topo = host_topo_;
  const auto& parents = host_parents_;
  const auto& node_nets = host_node_nets_;
  const auto& edge_starts = host_edge_starts_;
  const auto& children = host_children_;
  const auto& edge_parents = host_edge_parents_;
  const auto& edge_children = host_edge_children_;
  auto& net_local = net_local_scratch_;
  auto& node_local = node_local_scratch_;

  size_t total_nodes = 0, total_edges = 0, total_cands = 0, total_sinks = 0;
  for (const auto net : net_indices) {
    const size_t nu = static_cast<size_t>(net);
    total_nodes += static_cast<size_t>(starts[nu + 1] - starts[nu]);
    total_edges += static_cast<size_t>(net_edges_start_[nu + 1] - net_edges_start_[nu]);
    total_cands += static_cast<size_t>(net_cands_start_[nu + 1] - net_cands_start_[nu]);
    total_sinks += static_cast<size_t>(net_sinks_start_[nu + 1] - net_sinks_start_[nu]);
  }

  std::vector<int64_t> nodes, flat_topo, net_starts;
  flat_topo.reserve(total_nodes);
  net_starts.reserve(net_indices.size() + 1);
  net_starts.push_back(0);
  for (size_t local = 0; local < net_indices.size(); ++local) {
    const auto net = net_indices[local];
    net_local[static_cast<size_t>(net)] = static_cast<int64_t>(local);
    flat_topo.insert(flat_topo.end(), topo.begin() + starts[net], topo.begin() + starts[net + 1]);
    net_starts.push_back(static_cast<int64_t>(flat_topo.size()));
  }
  nodes = flat_topo;
  // Preserve the original ascending node and edge order within each level.
  // Entire net trees remain present, including sibling loads not in the callback.
  std::sort(nodes.begin(), nodes.end());
  for (size_t i = 0; i < nodes.size(); ++i) node_local[static_cast<size_t>(nodes[i])] = static_cast<int64_t>(i);
  for (auto& node : flat_topo) node = node_local[static_cast<size_t>(node)];

  std::vector<int64_t> local_parents, local_nets, local_edge_starts, local_children;
  local_parents.reserve(nodes.size());
  local_nets.reserve(nodes.size());
  local_edge_starts.reserve(nodes.size() + 1);
  local_edge_starts.push_back(0);
  local_children.reserve(total_edges);
  for (const auto node : nodes) {
    local_parents.push_back(parents[node] < 0 ? -1 : node_local[static_cast<size_t>(parents[node])]);
    local_nets.push_back(net_local[static_cast<size_t>(node_nets[node])]);
    for (auto edge = edge_starts[node]; edge < edge_starts[node + 1]; ++edge) {
      TORCH_CHECK(node_local[static_cast<size_t>(children[edge])] >= 0, "candidate active view omitted a sibling load");
      local_children.push_back(node_local[static_cast<size_t>(children[edge])]);
    }
    local_edge_starts.push_back(static_cast<int64_t>(local_children.size()));
  }

  std::vector<int64_t> edges, local_edge_parents, local_edge_children, local_edge_nets;
  edges.reserve(total_edges);
  local_edge_parents.reserve(total_edges);
  local_edge_children.reserve(total_edges);
  local_edge_nets.reserve(total_edges);
  std::vector<int64_t> edge_counts(net_indices.size(), 0), sink_counts(net_indices.size(), 0);
  for (size_t local = 0; local < net_indices.size(); ++local) {
    const size_t nu = static_cast<size_t>(net_indices[local]);
    for (int64_t ei = net_edges_start_[nu]; ei < net_edges_start_[nu + 1]; ++ei) {
      edges.push_back(net_edges_ids_[static_cast<size_t>(ei)]);
    }
  }
  std::sort(edges.begin(), edges.end());
  for (const int64_t edge : edges) {
    const auto ep = edge_parents[static_cast<size_t>(edge)];
    const auto ec = edge_children[static_cast<size_t>(edge)];
    local_edge_parents.push_back(node_local[static_cast<size_t>(ep)]);
    local_edge_children.push_back(node_local[static_cast<size_t>(ec)]);
    const auto net = net_local[static_cast<size_t>(node_nets[static_cast<size_t>(ep)])];
    local_edge_nets.push_back(net);
    ++edge_counts[static_cast<size_t>(net)];
  }

  const auto& candidates = host_candidates_;
  std::vector<int64_t> candidate_indices, candidate_nodes;
  candidate_indices.reserve(total_cands);
  candidate_nodes.reserve(total_cands);
  for (size_t local = 0; local < net_indices.size(); ++local) {
    const size_t nu = static_cast<size_t>(net_indices[local]);
    for (int64_t ci = net_cands_start_[nu]; ci < net_cands_start_[nu + 1]; ++ci) {
      candidate_indices.push_back(net_cands_rows_[static_cast<size_t>(ci)]);
    }
  }
  std::sort(candidate_indices.begin(), candidate_indices.end());
  std::vector<std::vector<int64_t>> candidates_by_net(net_indices.size());
  for (size_t pos = 0; pos < candidate_indices.size(); ++pos) {
    const int64_t row = candidate_indices[pos];
    const int64_t cnode = candidates[static_cast<size_t>(row)];
    candidates_by_net[static_cast<size_t>(net_local[static_cast<size_t>(node_nets[static_cast<size_t>(cnode)])])]
        .push_back(static_cast<int64_t>(pos));
    candidate_nodes.push_back(node_local[static_cast<size_t>(cnode)]);
  }

  ActiveNetView view;
  const auto& sinks = host_sinks_;
  std::vector<int64_t> sink_indices, sink_nodes, sink_nets;
  sink_indices.reserve(total_sinks);
  sink_nodes.reserve(total_sinks);
  sink_nets.reserve(total_sinks);
  for (size_t local = 0; local < net_indices.size(); ++local) {
    const size_t nu = static_cast<size_t>(net_indices[local]);
    for (int64_t si = net_sinks_start_[nu]; si < net_sinks_start_[nu + 1]; ++si) {
      sink_indices.push_back(net_sinks_rows_[static_cast<size_t>(si)]);
    }
  }
  std::sort(sink_indices.begin(), sink_indices.end());
  view.sink_local_by_global.reserve(sink_indices.size() * 2 + 1);
  for (size_t pos = 0; pos < sink_indices.size(); ++pos) {
    const int64_t row = sink_indices[pos];
    const int64_t snode = sinks[static_cast<size_t>(row)];
    view.sink_local_by_global.emplace(row, static_cast<int64_t>(pos));
    sink_nodes.push_back(node_local[static_cast<size_t>(snode)]);
    const auto net = net_local[static_cast<size_t>(node_nets[static_cast<size_t>(snode)])];
    sink_nets.push_back(net);
    ++sink_counts[static_cast<size_t>(net)];
  }

  // Clear only the entries we touched in scratch arrays (O(|active_nodes|)).
  for (const auto node : nodes) node_local[static_cast<size_t>(node)] = -1;
  for (const auto net : net_indices) net_local[static_cast<size_t>(net)] = -1;
  view.net_indices = torch::tensor(net_indices, options);
  view.candidate_indices = torch::tensor(candidate_indices, options);
  const auto node_index = torch::tensor(nodes, options);
  view.node_indices = node_index;
  const auto edge_index = torch::tensor(edges, options);
  const auto sink_index = torch::tensor(sink_indices, options);
  const auto gather = [](const torch::Tensor& values, const torch::Tensor& index) {
    return values.defined() && values.numel() ? values.index_select(0, index) : values;
  };
  const auto offsets = [&](const std::vector<int64_t>& counts) {
    std::vector<int64_t> result{0};
    for (const auto count : counts) result.push_back(result.back() + count);
    return torch::tensor(result, options);
  };
  PackedCandidateTopology compact;
  compact.net_ids = topology_.net_ids.index_select(0, view.net_indices);
  compact.net_topo_start = torch::tensor(net_starts, options);
  compact.net_edge_start = offsets(edge_counts);
  compact.net_sink_start = offsets(sink_counts);
  compact.flat_topo_node_id = gather(topology_.flat_topo_node_id, node_index);
  compact.edge_start = torch::tensor(local_edge_starts, options);
  compact.flat_pin_to = torch::tensor(local_children, options);
  compact.net_flat_topo_sort = torch::tensor(flat_topo, options);
  compact.pin_fa = torch::tensor(local_parents, options);
  compact.node_level = topology_.node_level.index_select(0, node_index);
  compact.node_net_index = torch::tensor(local_nets, options);
  compact.edge_parent_node_id = gather(topology_.edge_parent_node_id, edge_index);
  compact.edge_child_node_id = gather(topology_.edge_child_node_id, edge_index);
  compact.edge_parent_compact_id = torch::tensor(local_edge_parents, options);
  compact.edge_child_compact_id = torch::tensor(local_edge_children, options);
  compact.edge_net_index = torch::tensor(local_edge_nets, options);
  compact.edge_resistance = topology_.edge_resistance.index_select(0, node_index);
  compact.edge_capacitance = gather(topology_.edge_capacitance, node_index);
  compact.node_capacitance = topology_.node_capacitance.index_select(0, node_index);
  compact.static_rc_edge_mask = gather(topology_.static_rc_edge_mask, node_index);
  compact.driver_arrival = topology_.driver_arrival.index_select(0, view.net_indices);
  compact.driver_slew = topology_.driver_slew.index_select(0, view.net_indices);
  compact.driver_pin_id = gather(topology_.driver_pin_id, view.net_indices);
  compact.sink_node_id = torch::tensor(sink_nodes, options);
  compact.sink_net_index = torch::tensor(sink_nets, options);
  compact.sink_pin_id = topology_.sink_pin_id.index_select(0, sink_index);
  compact.candidate_node_id = torch::tensor(candidate_nodes, options);
  compact.candidate_net_id = gather(topology_.candidate_net_id, view.candidate_indices);
  std::vector<int64_t> candidate_counts, flat_candidates;
  for (const auto& rows : candidates_by_net) {
    candidate_counts.push_back(static_cast<int64_t>(rows.size()));
    flat_candidates.insert(flat_candidates.end(), rows.begin(), rows.end());
  }
  compact.net_candidate_start = offsets(candidate_counts);
  compact.flat_candidate_by_net = torch::tensor(flat_candidates, options);
  view.provider = std::make_unique<CandidateTimingProvider>(
      std::move(compact), BufferState{state_.activation.index_select(0, view.candidate_indices)}, drive_library_);
  view.provider->profile_ = profile_;
  view.provider->profile_owner_ = false;
  if (profile_->enabled) ++profile_->active_view_builds;
  return active_views_.emplace(net_indices, std::move(view)).first->second;
}

CandidateTimingResult CandidateTimingProvider::forward_view(const ActiveNetView& view,
    const torch::Tensor& arrival, const torch::Tensor& slew, TimingSense sense,
    bool inputs_already_compact) const {
  view.provider->set_state(BufferState{state_.activation.index_select(0, view.candidate_indices)});
  if (shared_gradient_probe_) view.provider->set_shared_gradient_probe();
  else view.provider->set_gradient_drive_type(gradient_drive_type_);
  // Cached views own immutable indices; electrical values belong to this call.
  if (live_electrical_) {
    const auto& nodes = view.node_indices;
    view.provider->live_electrical_ = LiveElectrical{live_electrical_->edge_r.index_select(0, nodes),
        live_electrical_->edge_c.index_select(0, nodes),
        {live_electrical_->pin_caps[0].index_select(0, nodes), live_electrical_->pin_caps[1].index_select(0, nodes)}};
  }
  struct ClearView {
    CandidateTimingProvider* provider;
    ~ClearView() { provider->clear_live_geometry(); }
  } clear{view.provider.get()};
  if (inputs_already_compact) {
    return view.provider->forward(arrival, slew, sense);
  }
  return view.provider->forward(arrival.index_select(0, view.net_indices),
                                 slew.index_select(0, view.net_indices), sense);
}

torch::Tensor CandidateTimingProvider::candidate_node_values(const torch::Tensor& values,
                                                             const torch::Tensor& candidate_node_id,
                                                             int64_t node_count) const {
  TORCH_CHECK(values.dim() == 1 && values.numel() == candidate_node_id.numel(),
              "candidate timing node scatter shape mismatch");
  auto index = candidate_node_id.to(values.device(), torch::kLong).contiguous();
  TORCH_CHECK((index >= 0).all().item<bool>() && (index < node_count).all().item<bool>(),
              "candidate timing node id is out of range");
  return torch::zeros({node_count}, values.options()).index_copy(0, index, values);
}

CandidateTimingProvider::NetworkResult CandidateTimingProvider::run_network(
    const torch::Tensor& driver_arrival, const torch::Tensor& driver_slew,
    const torch::Tensor& candidate_bu, const torch::Tensor& candidate_input_cap,
    const torch::Tensor& candidate_delay, const torch::Tensor& candidate_output_slew,
    const torch::Tensor& typed_activation, const torch::Tensor& typed_input_cap,
    const torch::Tensor& typed_delay, const torch::Tensor& typed_output_slew, TimingSense sense) const {
  ProfileTimer timer(profile_->enabled, profile_->network_ms);
  auto stage_started = profile_->enabled ? Clock::now() : Clock::time_point{};
  const auto node_count = topology_.node_capacitance.numel();
  const auto net_count = topology_.net_ids.numel();
  TORCH_CHECK(driver_arrival.dim() == 1 && driver_arrival.numel() == net_count &&
                  driver_slew.dim() == 1 && driver_slew.numel() == net_count,
              "candidate timing driver vectors have the wrong size");
  const auto options = driver_arrival.options();
  const bool typed = typed_activation.defined();
  if (profile_->enabled) {
    ++profile_->network_calls;
    profile_->network_node_visits += static_cast<std::uint64_t>(node_count);
    if (typed) ++profile_->typed_network_calls;
  }
  if (typed) {
    TORCH_CHECK(typed_activation.dim() == 2 && typed_activation.size(0) == candidate_bu.numel()
                    && typed_input_cap.sizes() == typed_activation.sizes()
                    && typed_delay.sizes() == typed_activation.sizes()
                    && typed_output_slew.sizes() == typed_activation.sizes(),
                "candidate timing shared typed payload shape mismatch");
  }
  if (runtime_env().candidate_native_transfer) {
    if (profile_->enabled) ++profile_->native_network_calls;
    CandidateTransferInput input;
    input.topo = topology_.net_flat_topo_sort;
    input.starts = topology_.net_topo_start;
    input.parents = topology_.pin_fa;
    input.child_starts = topology_.edge_start;
    input.children = topology_.flat_pin_to;
    input.resistance = (live_electrical_ ? live_electrical_->edge_r : topology_.edge_resistance).to(options).contiguous();
    input.node_cap = (live_electrical_ ? live_electrical_->pin_caps[sense == TimingSense::Fall ? 1 : 0]
                                     : topology_.node_capacitance).to(options).contiguous();
    input.edge_cap = (live_electrical_ ? live_electrical_->edge_c : topology_.edge_capacitance);
    input.edge_cap = input.edge_cap.defined() ? input.edge_cap.to(options).contiguous() : torch::empty({0}, options);
    input.driver_arrival = driver_arrival.contiguous();
    input.driver_slew = driver_slew.contiguous();
    input.candidate_nodes = topology_.candidate_node_id.to(torch::kLong).contiguous();
    input.activation = (typed ? typed_activation : candidate_bu).to(options).contiguous();
    input.input_cap = (typed ? typed_input_cap : candidate_input_cap).to(options).contiguous();
    input.delay = (typed ? typed_delay : candidate_delay).to(options).contiguous();
    input.output_slew = (typed ? typed_output_slew : candidate_output_slew).to(options).contiguous();
    input.sinks = topology_.sink_node_id.to(torch::kLong).contiguous();
    // Packed metadata retains physical net IDs. The CUDA kernel indexes the
    // compact starts/driver arrays, so derive ownership from compact nodes.
    input.sink_nets = topology_.node_net_index.index_select(0, topology_.sink_node_id.to(torch::kLong)).contiguous();
    const auto values = candidate_transfer_apply(input);
    return {values.lout, values.lin, values.effective_node_cap, values.arrival_in,
            values.arrival_out, values.slew_in, values.slew_out};
  }
  const auto& parents = topology_.pin_fa;
  const auto& edge_parent = topology_.edge_parent_compact_id;
  const auto& edge_child = topology_.edge_child_compact_id;

  // Batch each forest level; live electrical values belong to this forward.
  auto effective = (live_electrical_ ? live_electrical_->pin_caps[sense == TimingSense::Fall ? 1 : 0]
                                   : topology_.node_capacitance).to(options).contiguous().clone();
  const auto& edge_cap_values = live_electrical_ ? live_electrical_->edge_c : topology_.edge_capacitance;
  if (edge_cap_values.defined() && edge_cap_values.numel()) {
    auto edge_cap = edge_cap_values.to(options).contiguous();
    effective.index_add_(0, edge_parent, 0.5 * edge_cap.index_select(0, edge_child));
    effective.index_add_(0, edge_child, 0.5 * edge_cap.index_select(0, edge_child));
  }

  auto candidate_nodes = topology_.candidate_node_id.to(options.device(), torch::kLong).contiguous();
  auto bu_by_node = candidate_node_values(candidate_bu, candidate_nodes, node_count);
  auto cap_by_node = candidate_node_values(candidate_input_cap, candidate_nodes, node_count);
  auto delay_by_node = candidate_node_values(candidate_delay, candidate_nodes, node_count);
  auto slew_by_node = candidate_node_values(candidate_output_slew, candidate_nodes, node_count);
  torch::Tensor activation_by_node, typed_cap_by_node, typed_delay_by_node, typed_slew_by_node;
  if (typed) {
    auto scatter_matrix = [&](const torch::Tensor& values) {
      return torch::zeros({node_count, values.size(1)}, values.options()).index_copy(
          0, candidate_nodes, values.to(options));
    };
    activation_by_node = scatter_matrix(typed_activation);
    typed_cap_by_node = scatter_matrix(typed_input_cap);
    typed_delay_by_node = scatter_matrix(typed_delay);
    typed_slew_by_node = scatter_matrix(typed_output_slew);
  }

  torch::Tensor lout = effective.clone();
  torch::Tensor lin = effective.clone();
  const auto max_level = static_cast<int64_t>(level_nodes_.size()) - 1;
  if (profile_->enabled) {
    profile_->network_prepare_ms += elapsed_ms(stage_started);
    stage_started = Clock::now();
  }
  for (int64_t level = max_level; level >= 0; --level) {
    const auto& nodes = level_nodes_[static_cast<size_t>(level)];
    if (!nodes.numel()) continue;
    const auto& edge_parent_at_level = level_edge_parents_[static_cast<size_t>(level)];
    const auto& edge_child_values = level_edge_children_[static_cast<size_t>(level)];
    auto child_load = torch::zeros({node_count}, options);
    if (edge_parent_at_level.numel()) {
      child_load.index_add_(0, edge_parent_at_level, lin.index_select(0, edge_child_values));
    }
    auto node_lout = effective.index_select(0, nodes) + child_load.index_select(0, nodes);
    auto node_bu = bu_by_node.index_select(0, nodes);
    torch::Tensor node_lin;
    if (typed) {
      const auto node_activation = activation_by_node.index_select(0, nodes);
      const auto node_cap = typed_cap_by_node.index_select(0, nodes);
      // Accepted rows keep the scalar selected-master recurrence used by
      // CandidateNativeAutogradFunction. Rewriting it as lout + (cap-lout)
      // loses a small input cap when the downstream load is much larger.
      // Inactive rows still expose each drive type's independent tangent.
      const auto selected_lin = (1. - node_bu) * node_lout
                                + node_bu * cap_by_node.index_select(0, nodes);
      const auto inactive_lin = node_lout
          + (node_activation * (node_cap - node_lout.unsqueeze(1))).sum(1);
      node_lin = torch::where(node_bu.detach() > 0., selected_lin, inactive_lin);
    } else {
      node_lin = (1. - node_bu) * node_lout + node_bu * cap_by_node.index_select(0, nodes);
    }
    lout = lout.index_copy(0, nodes, node_lout);
    lin = lin.index_copy(0, nodes, node_lin);
  }

  if (profile_->enabled) {
    profile_->network_load_ms += elapsed_ms(stage_started);
    stage_started = Clock::now();
  }
  torch::Tensor arrival_in = torch::zeros({node_count}, options);
  torch::Tensor arrival_out = torch::zeros({node_count}, options);
  torch::Tensor slew_in = torch::zeros({node_count}, options);
  torch::Tensor slew_out = torch::zeros({node_count}, options);
  const auto& roots = root_nodes_;
  if (roots.numel()) {
    const auto& root_net = root_nets_;
    arrival_in = arrival_in.index_copy(0, roots, driver_arrival.index_select(0, root_net));
    slew_in = slew_in.index_copy(0, roots, driver_slew.index_select(0, root_net));
  }
  const auto log10 = std::log(10.0);
  auto edge_resistance = (live_electrical_ ? live_electrical_->edge_r : topology_.edge_resistance).to(options);
  for (int64_t level = 0; level <= max_level; ++level) {
    const auto& nodes = level_nodes_[static_cast<size_t>(level)];
    if (!nodes.numel()) continue;
    auto parent = parents.index_select(0, nodes);
    auto has_parent = parent >= 0;
    auto safe_parent = parent.clamp_min(0);
    auto wire_delta = edge_resistance.index_select(0, nodes) * lin.index_select(0, nodes);
    auto parent_arrival = arrival_out.index_select(0, safe_parent);
    auto parent_slew = slew_out.index_select(0, safe_parent);
    auto node_arrival_in = torch::where(has_parent, parent_arrival + wire_delta, arrival_in.index_select(0, nodes));
    auto node_slew_in = torch::where(
        has_parent,
        torch::sqrt(torch::clamp_min(parent_slew * parent_slew
                                         + (log10 * wire_delta) * (log10 * wire_delta),
                                     1e-24)),
        slew_in.index_select(0, nodes));
    auto node_bu = bu_by_node.index_select(0, nodes);
    torch::Tensor node_arrival_out, node_slew_out;
    if (typed) {
      const auto node_activation = activation_by_node.index_select(0, nodes);
      const auto node_delay = typed_delay_by_node.index_select(0, nodes);
      const auto node_slew = typed_slew_by_node.index_select(0, nodes);
      const auto active = node_bu.detach() > 0.;
      const auto selected_arrival = node_arrival_in + node_bu * delay_by_node.index_select(0, nodes);
      const auto selected_slew = (1. - node_bu) * node_slew_in
                                + node_bu * slew_by_node.index_select(0, nodes);
      node_arrival_out = torch::where(active, selected_arrival,
          node_arrival_in + (node_activation * node_delay).sum(1));
      node_slew_out = torch::where(active, selected_slew,
          node_slew_in + (node_activation * (node_slew - node_slew_in.unsqueeze(1))).sum(1));
    } else {
      node_arrival_out = node_arrival_in + node_bu * delay_by_node.index_select(0, nodes);
      node_slew_out = (1. - node_bu) * node_slew_in + node_bu * slew_by_node.index_select(0, nodes);
    }
    arrival_in = arrival_in.index_copy(0, nodes, node_arrival_in);
    arrival_out = arrival_out.index_copy(0, nodes, node_arrival_out);
    slew_in = slew_in.index_copy(0, nodes, node_slew_in);
    slew_out = slew_out.index_copy(0, nodes, node_slew_out);
  }
  if (profile_->enabled) profile_->network_arrival_slew_ms += elapsed_ms(stage_started);
  return {lout, lin, effective, arrival_in, arrival_out, slew_in, slew_out};
}

torch::Tensor CandidateTimingProvider::lookup_device_lut(const torch::Tensor& input_slew,
                                                         const torch::Tensor& output_load,
                                                         const torch::Tensor& table) const {
  ProfileTimer timer(profile_->enabled, profile_->lut_ms);
  if (profile_->enabled) {
    ++profile_->lut_calls;
    profile_->lut_row_visits += static_cast<std::uint64_t>(input_slew.numel());
  }
  TORCH_CHECK(input_slew.dim() == 1 && output_load.dim() == 1 && input_slew.sizes() == output_load.sizes(),
              "candidate timing LUT query vectors must have the same shape");
  const auto count = input_slew.numel();
  const auto types = table.size(0);
  TORCH_CHECK(table.dim() == 3 && table.size(1) > 0 && table.size(2) > 0,
              "candidate timing device LUT must be [type, slew, load]");
  auto options = input_slew.options();
  auto x = input_slew.clamp_min(0).reshape({count, 1}).expand({count, types}).contiguous();
  auto y = output_load.to(options).clamp_min(0).reshape({count, 1}).expand({count, types}).contiguous();
  auto slew_axis = drive_library_.device_lut.input_slew_axis.to(options).contiguous();
  auto load_axis = drive_library_.device_lut.output_load_axis.to(options).contiguous();
  auto value_table = table.to(options).contiguous();
  auto make_bracket = [](const torch::Tensor& axis, const torch::Tensor& point) {
    if (axis.numel() <= 1) {
      auto zeros = torch::zeros_like(point, point.options().dtype(torch::kLong));
      return std::pair<torch::Tensor, torch::Tensor>{zeros, torch::zeros_like(point)};
    }
    auto high = torch::searchsorted(axis.detach(), point.detach(), false, true)
                    .clamp(1, axis.numel() - 1).to(torch::kLong);
    auto low = high - 1;
    auto axis_low = axis.index({low});
    auto axis_high = axis.index({high});
    return std::pair<torch::Tensor, torch::Tensor>{low, (point - axis_low) / (axis_high - axis_low)};
  };
  const auto [slew_low, slew_alpha] = make_bracket(slew_axis, x);
  const auto [load_low, load_alpha] = make_bracket(load_axis, y);
  torch::Tensor slew_high = slew_low, load_high = load_low;
  if (slew_axis.numel() > 1) slew_high = slew_low + 1;
  if (load_axis.numel() > 1) load_high = load_low + 1;
  auto type_index = torch::arange(types, options.dtype(torch::kLong)).reshape({1, types}).expand({count, types});
  auto at = [&](const torch::Tensor& si, const torch::Tensor& li) {
    return value_table.index({type_index, si, li});
  };
  auto v00 = at(slew_low, load_low), v01 = at(slew_low, load_high);
  auto v10 = at(slew_high, load_low), v11 = at(slew_high, load_high);
  auto v0 = (1. - load_alpha) * v00 + load_alpha * v01;
  auto v1 = (1. - load_alpha) * v10 + load_alpha * v11;
  return (1. - slew_alpha) * v0 + slew_alpha * v1;
}

CandidateTimingResult CandidateTimingProvider::forward(const torch::Tensor& driver_arrival,
                                                       const torch::Tensor& driver_slew, TimingSense sense) const {
  ProfileTimer timer(profile_->enabled, profile_->forward_ms);
  if (profile_->enabled) {
    ++profile_->forward_calls;
    if (shared_gradient_probe_) ++profile_->shared_gradient_forwards;
  }
  validate();
  TORCH_CHECK(driver_arrival.device() == driver_slew.device() && driver_arrival.device() == state_.activation.device(),
              "candidate timing driver vectors must match the activation device");
  TORCH_CHECK(driver_arrival.scalar_type() == torch::kFloat32 || driver_arrival.scalar_type() == torch::kFloat64,
              "candidate timing provider needs float driver vectors");
  auto activation = state_.activation.to(driver_arrival.options());
  const auto candidate_count = activation.size(0);
  const auto types = activation.size(1);
  if (gradient_drive_type_) {
    // Python's typed_candidate_gradient does one forward/backward pass per
    // drive type.  For inactive rows that pass exposes only the probed type;
    // rows that already contain an accepted one-hot action keep their
    // selected type.  Build that view with detached control masks so the
    // gradient still flows through the probed activation column.
    const auto type = *gradient_drive_type_;
    auto active = (activation.detach().sum(1) > 0.).to(activation.options()).unsqueeze(1);
    auto type_mask = torch::zeros({types}, activation.options());
    type_mask.index_put_({type}, 1.);
    auto typed = activation.select(1, type).unsqueeze(1) * type_mask.reshape({1, types});
    activation = active * activation + (1. - active) * typed;
  }
  auto candidate_nodes = topology_.candidate_node_id.to(driver_arrival.device(), torch::kLong);
  auto bu = activation.sum(1);
  auto input_caps = drive_library_.device_lut.input_cap_by_size.to(driver_arrival.options());
  const auto& edge_cap_values = live_electrical_ ? live_electrical_->edge_c : topology_.edge_capacitance;
  auto edge_cap = edge_cap_values.defined() && edge_cap_values.numel()
                      ? edge_cap_values.to(driver_arrival.options())
                      : torch::zeros({topology_.node_capacitance.numel()}, driver_arrival.options());
  auto parent = topology_.pin_fa.to(driver_arrival.device(), torch::kLong);
  auto incoming = 0.5 * edge_cap.index_select(0, candidate_nodes);
  incoming = torch::where(parent.index_select(0, candidate_nodes) >= 0, incoming, torch::zeros_like(incoming));
  auto active = (activation.detach().sum(1) > 0);
  auto selected_type = activation.detach().argmax(1).to(torch::kLong);
  if (gradient_drive_type_) {
    selected_type = torch::where(active, selected_type,
                                 torch::full_like(selected_type, *gradient_drive_type_));
    bu = torch::where(active, activation.sum(1), activation.select(1, *gradient_drive_type_));
  }
  const auto nominal_cap = nominal_device_values_[0].to(driver_arrival.options());
  const auto nominal_delay = nominal_device_values_[1].to(driver_arrival.options());
  const auto nominal_slew = nominal_device_values_[2].to(driver_arrival.options());
  const auto probe_caps = nominal_cap.reshape({1, types}).expand({candidate_count, types}) + incoming.unsqueeze(1);
  const auto probe_delays = nominal_delay.reshape({1, types}).expand({candidate_count, types});
  const auto probe_slews = nominal_slew.reshape({1, types}).expand({candidate_count, types});
  // net_subgraph_forward_relaxed characterizes LUT coordinates with the
  // current activation and nominal device values. Accepted upstream buffers
  // change both the downstream slew/load and its activation derivatives.
  auto probe = run_network(driver_arrival, driver_slew, bu,
      nominal_cap.index_select(0, selected_type) + incoming,
      nominal_delay.index_select(0, selected_type), nominal_slew.index_select(0, selected_type),
      shared_gradient_probe_ ? activation : torch::Tensor(), shared_gradient_probe_ ? probe_caps : torch::Tensor(),
      shared_gradient_probe_ ? probe_delays : torch::Tensor(), shared_gradient_probe_ ? probe_slews : torch::Tensor(), sense);
  auto candidate_input_slew = probe.slew_in.index_select(0, candidate_nodes);
  auto candidate_output_load = (probe.lout.index_select(0, candidate_nodes) - incoming).clamp_min(0.);
  auto per_type_delay = lookup_device_lut(candidate_input_slew, candidate_output_load,
                                          drive_library_.device_lut.delay_lut);
  auto per_type_slew = lookup_device_lut(candidate_input_slew, candidate_output_load,
                                         drive_library_.device_lut.output_slew_lut);
  auto selected_type_column = selected_type.reshape({candidate_count, 1});
  auto selected_input_cap = input_caps.index_select(0, selected_type) + incoming;
  auto selected_delay = per_type_delay.gather(1, selected_type_column).squeeze(1);
  auto selected_output_slew = per_type_slew.gather(1, selected_type_column).squeeze(1);
  auto candidate_input_cap = selected_input_cap;
  auto candidate_delay = selected_delay;
  auto candidate_output_slew = selected_output_slew;
  torch::Tensor typed_activation, typed_input_cap, typed_delay, typed_output_slew;
  if (shared_gradient_probe_) {
    // CandidateNativeAutogradFunction in the reference implementation keeps
    // the inactive forward at argmax(type)=0, but its custom backward gives
    // every typed activation column the corresponding device tangent.  Carry
    // the typed activation and characterization tensors into run_network so
    // the scalar recurrence has exactly that local derivative at BU=0.
    typed_activation = activation;
    typed_input_cap = input_caps.reshape({1, types}).expand({candidate_count, types})
                      + incoming.reshape({candidate_count, 1});
    typed_delay = per_type_delay;
    typed_output_slew = per_type_slew;
  }
  auto result = run_network(driver_arrival, driver_slew, bu, candidate_input_cap,
                            candidate_delay, candidate_output_slew, typed_activation,
                            typed_input_cap, typed_delay, typed_output_slew, sense);
  auto sink_nodes = topology_.sink_node_id.to(driver_arrival.device(), torch::kLong);
  auto sink_net = topology_.sink_net_index.to(driver_arrival.device(), torch::kLong);
  auto sink_pins = topology_.sink_pin_id.to(driver_arrival.device(), torch::kLong);
  return {result.lout, result.lin, result.effective_node_cap, result.arrival_in, result.arrival_out,
          result.slew_in, result.slew_out, result.arrival_out.index_select(0, sink_nodes),
          result.slew_out.index_select(0, sink_nodes), result.lin.index_select(0, sink_nodes),
          result.effective_node_cap.index_select(0, sink_nodes),
          sink_pins, sink_net};
}

TimingPair CandidateTimingProvider::overlay_driver_caps(const TimingPair& base_caps) const {
  ECC_PLACEOPT_PROFILE_SCOPE("buffering.root_cap");
  ProfileTimer timer(profile_->enabled, profile_->overlay_ms);
  if (profile_->enabled) ++profile_->overlay_calls;
  TORCH_CHECK(base_caps[0].defined() && base_caps[1].defined()
                  && base_caps[0].dim() == 1 && base_caps[1].dim() == 1
                  && base_caps[0].numel() == base_caps[1].numel(),
              "candidate timing driver-cap overlay needs two equal pin vectors");
  const auto net_count = topology_.net_ids.numel();
  if (!net_count) return base_caps;
  auto options = base_caps[0].options();
  auto zeros = torch::zeros({net_count}, options);
  const ActiveNetView* view = nullptr;
  if (!timing_net_mask_.empty()) {
    std::vector<int64_t> active;
    for (int64_t net = 0; net < net_count; ++net) if (timing_net_mask_[net]) active.push_back(net);
    if (active.empty()) return base_caps;
    if (active.size() < static_cast<size_t>(net_count)) view = &active_net_view(active);
  }
  const auto& topology = view ? view->provider->topology_ : topology_;
  auto starts = topology.net_topo_start.to(options.device(), torch::kLong).slice(0, 0, topology.net_ids.numel());
  auto roots = topology.net_flat_topo_sort.to(options.device(), torch::kLong).index_select(0, starts);
  auto drivers = topology.driver_pin_id.to(options.device(), torch::kLong);
  const auto& range_owner = view ? *view->provider : *this;
  if (range_owner.has_driver_pin_range_) {
    TORCH_CHECK(range_owner.driver_pin_min_ >= 0 && range_owner.driver_pin_max_ < base_caps[0].numel(),
                "candidate timing driver pin id is out of range");
  } else {
    TORCH_CHECK((drivers >= 0).all().item<bool>() && (drivers < base_caps[0].numel()).all().item<bool>(),
                "candidate timing driver pin id is out of range");
  }
  auto rise = view ? forward_view(*view, zeros, zeros, TimingSense::Rise) : forward(zeros, zeros);
  auto fall = live_electrical_ ? (view ? forward_view(*view, zeros, zeros, TimingSense::Fall)
      : forward(zeros, zeros, TimingSense::Fall)) : rise;
  return {base_caps[0].index_copy(0, drivers, rise.lin.index_select(0, roots).to(base_caps[0].options())),
          base_caps[1].index_copy(0, drivers, fall.lin.index_select(0, roots).to(base_caps[1].options()))};
}

TimingLanes CandidateTimingProvider::update_level(const SparseTimingLevel& level, const TimingLanes& lanes,
                                                  const TimingPair& delays, const TimingPair& impulses,
                                                  const TimingLanes& base) const {
  ECC_PLACEOPT_PROFILE_SCOPE("buffering.provider");
  ProfileTimer timer(profile_->enabled, profile_->update_ms);
  if (profile_->enabled) ++profile_->update_calls;
  (void)delays;
  (void)impulses;
  if (!state_pin_.defined() || !pin_net_.defined() || !level.net.numel()) return base;
  TORCH_CHECK(level.net.dim() == 2 && level.net.size(1) == 2, "sparse net level must be [rows, 2]");

  const auto dev = lanes[0].device();
  const bool active_nets_enabled = runtime_env().candidate_active_nets;
  const LevelCacheKey cache_key{
      level.net.data_ptr(),
      level.net.size(0),
      level.pins.defined() ? level.pins.data_ptr() : nullptr,
      level.pins.defined() ? level.pins.numel() : 0,
      timing_net_mask_version_,
      static_cast<int8_t>(dev.type()),
      static_cast<int8_t>(dev.index()),
      active_nets_enabled};

  auto cache_it = level_update_cache_.find(cache_key);
  if (cache_it == level_update_cache_.end()) {
    LevelUpdatePlan plan;
    const auto state_pins = HostInt64Span::view(level.pins);
    const auto level_nets = HostInt64Span::view(level.net);
    const auto& pin_net_values = pin_net_cpu_;
    const int64_t level_rows = level.net.size(0);
    std::vector<int64_t> rows, net_indices, sink_indices, source_states;
    rows.reserve(static_cast<size_t>(level_rows));
    net_indices.reserve(static_cast<size_t>(level_rows));
    sink_indices.reserve(static_cast<size_t>(level_rows));
    source_states.reserve(static_cast<size_t>(level_rows));
    for (int64_t row = 0; row < level_rows; ++row) {
      const auto source_state = level_nets[2 * row], sink_state = level_nets[2 * row + 1];
      if (source_state < 0 || sink_state < 0 || source_state >= state_pins.numel ||
          sink_state >= state_pins.numel) continue;
      const auto source_pin = state_pins[source_state], sink_pin = state_pins[sink_state];
      if (source_pin < 0 || sink_pin < 0 || source_pin >= static_cast<int64_t>(pin_net_values.size()) ||
          sink_pin >= static_cast<int64_t>(pin_net_values.size())) continue;
      const auto net_id = pin_net_values[sink_pin];
      const int64_t net_idx = lookup_net_index(net_id);
      const int64_t sink_idx = lookup_sink_index(sink_pin);
      if (net_idx < 0 || sink_idx < 0) continue;
      if (!timing_net_mask_.empty() && !timing_net_mask_[net_idx]) continue;
      rows.push_back(row);
      source_states.push_back(source_state);
      net_indices.push_back(net_idx);
      sink_indices.push_back(sink_idx);
    }
    if (!rows.empty()) {
      plan.empty = false;
      std::vector<int64_t> active_nets = net_indices;
      std::sort(active_nets.begin(), active_nets.end());
      active_nets.erase(std::unique(active_nets.begin(), active_nets.end()), active_nets.end());
      plan.active_net_count = active_nets.size();
      const ActiveNetView* view = nullptr;
      if (runtime_env().candidate_active_nets
          && active_nets.size() < static_cast<size_t>(topology_.net_ids.numel())) {
        view = &active_net_view(active_nets);
        for (auto& sink : sink_indices) {
          const auto sit = view->sink_local_by_global.find(sink);
          TORCH_CHECK(sit != view->sink_local_by_global.end() && sit->second >= 0,
                      "candidate active view omitted a requested sink");
          sink = sit->second;
        }
      }
      plan.view = view;
      plan.target_net_count =
          view ? static_cast<int64_t>(active_nets.size()) : topology_.net_ids.numel();

      if (view) {
        for (size_t i = 0; i < active_nets.size(); ++i) {
          net_local_scratch_[static_cast<size_t>(active_nets[i])] = static_cast<int64_t>(i);
        }
      }
      std::vector<int64_t> drv_src_states, drv_target_nets;
      drv_src_states.reserve(static_cast<size_t>(level_rows));
      drv_target_nets.reserve(static_cast<size_t>(level_rows));
      for (int64_t row = 0; row < level_rows; ++row) {
        const auto src_state = level_nets[2 * row];
        if (src_state < 0 || src_state >= state_pins.numel) continue;
        const auto src_pin = state_pins[src_state];
        const int64_t cand_net = lookup_driver_net_index(src_pin);
        if (cand_net < 0) continue;
        if (view) {
          const int64_t local_net = net_local_scratch_[static_cast<size_t>(cand_net)];
          if (local_net < 0) continue;
          drv_src_states.push_back(src_state);
          drv_target_nets.push_back(local_net);
        } else {
          drv_src_states.push_back(src_state);
          drv_target_nets.push_back(cand_net);
        }
      }
      if (view) {
        for (const auto net : active_nets) net_local_scratch_[static_cast<size_t>(net)] = -1;
      }
      const auto idx_opts = torch::TensorOptions().dtype(torch::kLong).device(dev);
      plan.row_index = torch::tensor(rows, idx_opts);
      plan.source_index = torch::tensor(source_states, idx_opts);
      plan.sink_index = torch::tensor(sink_indices, idx_opts);
      if (!drv_src_states.empty()) {
        plan.drv_src_tensor = torch::tensor(drv_src_states, idx_opts);
        plan.drv_net_tensor = torch::tensor(drv_target_nets, idx_opts);
      }
    }
    cache_it = level_update_cache_.emplace(cache_key, std::move(plan)).first;
  }

  const auto& plan = cache_it->second;
  if (plan.empty) return base;
  if (profile_->enabled) {
    ++profile_->active_update_calls;
    profile_->active_net_count_sum += plan.active_net_count;
  }
  const auto driver_slew = [&](const torch::Tensor& source_values) {
    auto out = torch::zeros({plan.target_net_count}, source_values.options());
    if (!plan.drv_src_tensor.defined() || plan.drv_src_tensor.numel() == 0) return out;
    return scatter_slew_max(out, plan.drv_net_tensor, source_values.index_select(0, plan.drv_src_tensor));
  };
  // The transfer is translation invariant in arrival. Evaluate each
  // physical tree at zero AAT, then retain each row's own launch AAT below.
  const auto zero_arrival = torch::zeros({plan.target_net_count}, lanes[0].options());
  const auto evaluate = [&](const torch::Tensor& arrival, const torch::Tensor& slew, TimingSense sense) {
    if (!plan.view) return forward(arrival, slew, sense);
    return forward_view(*plan.view, arrival, slew, sense, /*inputs_already_compact=*/true);
  };
  auto rise = evaluate(zero_arrival, driver_slew(lanes[2]), TimingSense::Rise);
  auto fall = evaluate(zero_arrival, driver_slew(lanes[3]), TimingSense::Fall);
  auto result = base;
  result[0] = base[0].index_copy(0, plan.row_index, rise.sink_arrival.index_select(0, plan.sink_index) + lanes[0].index_select(0, plan.source_index));
  result[1] = base[1].index_copy(0, plan.row_index, fall.sink_arrival.index_select(0, plan.sink_index) + lanes[1].index_select(0, plan.source_index));
  result[2] = base[2].index_copy(0, plan.row_index, rise.sink_slew.index_select(0, plan.sink_index));
  result[3] = base[3].index_copy(0, plan.row_index, fall.sink_slew.index_select(0, plan.sink_index));
  return result;
}

}  // namespace ecc_placeopt::ops
