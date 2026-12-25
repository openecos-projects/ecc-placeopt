// Native S5B1 Route-B segment-count timing provider.

#include <ecc_placeopt/ops/buffer_insertion/segment_count_timing_provider.h>
#include <ecc_placeopt/ops/net_subgraph_timing/segment_count_live_geometry.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>
#include <torch/csrc/autograd/custom_function.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>

#include <nlohmann/json.hpp>

namespace ecc_placeopt::ops {
namespace {

// segment_transfer_chain.h::backprop_wire owns this VJP. Differentiating
// sqrt(s*s + (log(10)*d)^2) as separate tensor primitives gives a different
// float32 reduction and produces NaN at the zero-slew/zero-delay boundary.
class WireSlew : public torch::autograd::Function<WireSlew> {
 public:
  static torch::Tensor forward(torch::autograd::AutogradContext* context,
                               torch::Tensor input_slew, torch::Tensor delay) {
    constexpr double log10 = 2.30258509299404568402;
    auto delta = log10 * delay;
    auto output = torch::sqrt(input_slew * input_slew + delta * delta);
    context->save_for_backward({input_slew, delay, output});
    return output;
  }

  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* context,
                                                torch::autograd::variable_list gradients) {
    const auto saved = context->get_saved_variables();
    const auto& input_slew = saved[0];
    const auto& delay = saved[1];
    const auto denominator = saved[2].clamp_min(1e-30);
    const auto log10 = torch::full({}, std::log(10.), delay.options());
    // Keep the same scalar-type multiplication/division order as the kernel.
    auto input_gradient = gradients[0] * input_slew / denominator;
    auto delay_gradient = gradients[0] * (log10 * log10) * delay / denominator;
    return {input_gradient, delay_gradient};
  }
};

class FixedBufferLut : public torch::autograd::Function<FixedBufferLut> {
 public:
  static torch::Tensor forward(torch::autograd::AutogradContext* context, torch::Tensor slew,
      torch::Tensor load, torch::Tensor table, torch::Tensor slew_axis, torch::Tensor load_axis) {
    const auto bracket = [](const torch::Tensor& axis, const torch::Tensor& point) {
      auto low = torch::zeros_like(point, point.options().dtype(torch::kLong));
      if (axis.numel() <= 1) return std::tuple{low, low, torch::zeros_like(point), torch::ones_like(point)};
      auto high = torch::searchsorted(axis, point, false, true).clamp(1, axis.numel() - 1).to(torch::kLong);
      low = high - 1;
      auto denominator = axis.index({high}) - axis.index({low});
      return std::tuple{low, high, (point - axis.index({low})) / denominator, denominator};
    };
    const auto [s0, s1, sa, sd] = bracket(slew_axis, slew);
    const auto [l0, l1, la, ld] = bracket(load_axis, load);
    const auto v00 = table.index({s0, l0}), v01 = table.index({s0, l1});
    const auto v10 = table.index({s1, l0}), v11 = table.index({s1, l1});
    const auto lower_load = (1. - la) * v00 + la * v01;
    const auto upper_load = (1. - la) * v10 + la * v11;
    auto slew_slope = slew_axis.numel() > 1 ? (upper_load - lower_load) / sd : torch::zeros_like(slew);
    auto load_slope = load_axis.numel() > 1
        ? ((1. - sa) * v01 + sa * v11 - ((1. - sa) * v00 + sa * v10)) / ld
        : torch::zeros_like(load);
    context->save_for_backward({slew_slope, load_slope});
    return (1. - sa) * lower_load + sa * upper_load;
  }

  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* context,
                                                torch::autograd::variable_list gradients) {
    const auto saved = context->get_saved_variables();
    // lookup_lut_3d_with_grad: characterize the slope first, then apply the
    // incoming adjoint. Liberty tables/axes are immutable characterization.
    return {gradients[0] * saved[0], gradients[0] * saved[1], {}, {}, {}};
  }
};

using ProfileClock = std::chrono::steady_clock;

torch::Tensor cpu_long(const torch::Tensor& value) {
  return value.detach().to(torch::kCPU, torch::kLong).contiguous();
}

std::vector<int64_t> values_i64(const torch::Tensor& value) {
  auto x = cpu_long(value);
  const auto* ptr = x.data_ptr<int64_t>();
  return std::vector<int64_t>(ptr, ptr + x.numel());
}

double tensor_value(const torch::Tensor& value, int64_t index) {
  if (!value.defined() || value.numel() <= index) return 0.0;
  return value.detach().to(torch::kCPU, torch::kDouble).contiguous().index({index}).item<double>();
}

std::vector<double> tensor_values(const torch::Tensor& value) {
  if (!value.defined()) return {};
  auto cpu = value.detach().to(torch::kCPU, torch::kDouble).contiguous();
  const auto* ptr = cpu.data_ptr<double>();
  return std::vector<double>(ptr, ptr + cpu.numel());
}

}  // namespace

SegmentCountTopology SegmentCountTopology::to(torch::Device device) const {
  auto copy = *this;
  if (copy.net_ids.defined()) copy.net_ids = copy.net_ids.to(device);
  if (copy.net_topo_start.defined()) copy.net_topo_start = copy.net_topo_start.to(device);
  if (copy.net_flat_topo_sort.defined()) copy.net_flat_topo_sort = copy.net_flat_topo_sort.to(device);
  if (copy.node_level.defined()) copy.node_level = copy.node_level.to(device);
  if (copy.node_net_index.defined()) copy.node_net_index = copy.node_net_index.to(device);
  if (copy.node_global_id.defined()) copy.node_global_id = copy.node_global_id.to(device);
  if (copy.pin_fa.defined()) copy.pin_fa = copy.pin_fa.to(device);
  if (copy.edge_start.defined()) copy.edge_start = copy.edge_start.to(device);
  if (copy.flat_pin_to.defined()) copy.flat_pin_to = copy.flat_pin_to.to(device);
  if (copy.edge_parent_node_id.defined()) copy.edge_parent_node_id = copy.edge_parent_node_id.to(device);
  if (copy.edge_child_node_id.defined()) copy.edge_child_node_id = copy.edge_child_node_id.to(device);
  if (copy.edge_net_index.defined()) copy.edge_net_index = copy.edge_net_index.to(device);
  if (copy.edge_parent_compact_id.defined()) copy.edge_parent_compact_id = copy.edge_parent_compact_id.to(device);
  if (copy.edge_child_compact_id.defined()) copy.edge_child_compact_id = copy.edge_child_compact_id.to(device);
  if (copy.edge_resistance.defined()) copy.edge_resistance = copy.edge_resistance.to(device);
  if (copy.edge_capacitance.defined()) copy.edge_capacitance = copy.edge_capacitance.to(device);
  if (copy.node_capacitance.defined()) copy.node_capacitance = copy.node_capacitance.to(device);
  if (copy.node_capacitance_fall.defined()) copy.node_capacitance_fall = copy.node_capacitance_fall.to(device);
  if (copy.edge_to_segment_id.defined()) copy.edge_to_segment_id = copy.edge_to_segment_id.to(device);
  if (copy.segment_ids.defined()) copy.segment_ids = copy.segment_ids.to(device);
  if (copy.segment_net_index.defined()) copy.segment_net_index = copy.segment_net_index.to(device);
  if (copy.segment_net_id.defined()) copy.segment_net_id = copy.segment_net_id.to(device);
  if (copy.segment_parent_node_id.defined()) copy.segment_parent_node_id = copy.segment_parent_node_id.to(device);
  if (copy.segment_child_node_id.defined()) copy.segment_child_node_id = copy.segment_child_node_id.to(device);
  if (copy.segment_parent_x_dbu.defined()) copy.segment_parent_x_dbu = copy.segment_parent_x_dbu.to(device);
  if (copy.segment_parent_y_dbu.defined()) copy.segment_parent_y_dbu = copy.segment_parent_y_dbu.to(device);
  if (copy.segment_child_x_dbu.defined()) copy.segment_child_x_dbu = copy.segment_child_x_dbu.to(device);
  if (copy.segment_child_y_dbu.defined()) copy.segment_child_y_dbu = copy.segment_child_y_dbu.to(device);
  if (copy.segment_parent_x_dbu_real.defined()) copy.segment_parent_x_dbu_real = copy.segment_parent_x_dbu_real.to(device);
  if (copy.segment_parent_y_dbu_real.defined()) copy.segment_parent_y_dbu_real = copy.segment_parent_y_dbu_real.to(device);
  if (copy.segment_child_x_dbu_real.defined()) copy.segment_child_x_dbu_real = copy.segment_child_x_dbu_real.to(device);
  if (copy.segment_child_y_dbu_real.defined()) copy.segment_child_y_dbu_real = copy.segment_child_y_dbu_real.to(device);
  if (copy.parent_cap_fraction.defined()) copy.parent_cap_fraction = copy.parent_cap_fraction.to(device);
  if (copy.child_cap_fraction.defined()) copy.child_cap_fraction = copy.child_cap_fraction.to(device);
  if (copy.segment_sub_resistance_fraction.defined()) copy.segment_sub_resistance_fraction = copy.segment_sub_resistance_fraction.to(device);
  if (copy.sink_node_id.defined()) copy.sink_node_id = copy.sink_node_id.to(device);
  if (copy.sink_net_index.defined()) copy.sink_net_index = copy.sink_net_index.to(device);
  if (copy.sink_pin_id.defined()) copy.sink_pin_id = copy.sink_pin_id.to(device);
  if (copy.net_sink_start.defined()) copy.net_sink_start = copy.net_sink_start.to(device);
  if (copy.driver_pin_id.defined()) copy.driver_pin_id = copy.driver_pin_id.to(device);
  if (copy.driver_arrival.defined()) copy.driver_arrival = copy.driver_arrival.to(device);
  if (copy.driver_slew.defined()) copy.driver_slew = copy.driver_slew.to(device);
  if (copy.driver_fall_arrival.defined()) copy.driver_fall_arrival = copy.driver_fall_arrival.to(device);
  if (copy.driver_fall_slew.defined()) copy.driver_fall_slew = copy.driver_fall_slew.to(device);
  return copy;
}

SegmentCountState SegmentCountState::to(torch::Device device) const {
  auto copy = *this;
  if (copy.z.defined()) copy.z = copy.z.to(device);
  if (copy.buffer_input_cap.defined()) copy.buffer_input_cap = copy.buffer_input_cap.to(device);
  if (copy.buffer_delay.defined()) copy.buffer_delay = copy.buffer_delay.to(device);
  if (copy.buffer_output_slew.defined()) copy.buffer_output_slew = copy.buffer_output_slew.to(device);
  if (copy.buffer_input_cap_by_size.defined()) copy.buffer_input_cap_by_size = copy.buffer_input_cap_by_size.to(device);
  if (copy.buffer_slew_axis.defined()) copy.buffer_slew_axis = copy.buffer_slew_axis.to(device);
  if (copy.buffer_load_axis.defined()) copy.buffer_load_axis = copy.buffer_load_axis.to(device);
  if (copy.buffer_delay_lut.defined()) copy.buffer_delay_lut = copy.buffer_delay_lut.to(device);
  if (copy.buffer_output_slew_lut.defined()) copy.buffer_output_slew_lut = copy.buffer_output_slew_lut.to(device);
  if (copy.buffer_input_cap_by_size_rise.defined()) copy.buffer_input_cap_by_size_rise = copy.buffer_input_cap_by_size_rise.to(device);
  if (copy.buffer_slew_axis_rise.defined()) copy.buffer_slew_axis_rise = copy.buffer_slew_axis_rise.to(device);
  if (copy.buffer_load_axis_rise.defined()) copy.buffer_load_axis_rise = copy.buffer_load_axis_rise.to(device);
  if (copy.buffer_delay_lut_rise.defined()) copy.buffer_delay_lut_rise = copy.buffer_delay_lut_rise.to(device);
  if (copy.buffer_output_slew_lut_rise.defined()) copy.buffer_output_slew_lut_rise = copy.buffer_output_slew_lut_rise.to(device);
  if (copy.buffer_input_cap_by_size_fall.defined()) copy.buffer_input_cap_by_size_fall = copy.buffer_input_cap_by_size_fall.to(device);
  if (copy.buffer_slew_axis_fall.defined()) copy.buffer_slew_axis_fall = copy.buffer_slew_axis_fall.to(device);
  if (copy.buffer_load_axis_fall.defined()) copy.buffer_load_axis_fall = copy.buffer_load_axis_fall.to(device);
  if (copy.buffer_delay_lut_fall.defined()) copy.buffer_delay_lut_fall = copy.buffer_delay_lut_fall.to(device);
  if (copy.buffer_output_slew_lut_fall.defined()) copy.buffer_output_slew_lut_fall = copy.buffer_output_slew_lut_fall.to(device);
  return copy;
}

SegmentCountTimingProvider::SegmentCountTimingProvider(SegmentCountTopology topology,
                                                       SegmentCountState state,
                                                       torch::Tensor state_pin,
                                                       torch::Tensor pin_net,
                                                       bool smooth_static_arrivals,
                                                       double aggregation_tau_ps)
    : topology_(std::move(topology)), state_(std::move(state)),
      state_pin_(std::move(state_pin)), pin_net_(std::move(pin_net)),
      smooth_static_arrivals_(smooth_static_arrivals), aggregation_tau_ps_(aggregation_tau_ps) {
  TORCH_CHECK(!smooth_static_arrivals_ || aggregation_tau_ps_ > 0.,
              "segment-count smooth arrival aggregation requires a positive temperature");
  const auto& env = runtime_env();
  if (!env.segment_profile_json.empty()) {
    profile_.enabled = true;
    profile_.path = env.segment_profile_json;
    profile_.target_net_ids = env.segment_profile_net_ids;
  }
  const auto net_ids = values_i64(topology_.net_ids);
  const auto net_start = values_i64(topology_.net_topo_start);
  const auto flat_nodes = values_i64(topology_.net_flat_topo_sort);
  const auto node_level = values_i64(topology_.node_level);
  const auto edge_start = values_i64(topology_.edge_start);
  const auto edge_parent = values_i64(topology_.edge_parent_compact_id);
  const auto edge_child = values_i64(topology_.edge_child_compact_id);
  const auto sink_nodes = values_i64(topology_.sink_node_id);
  const auto sink_pins = values_i64(topology_.sink_pin_id);
  const auto sink_nets = values_i64(topology_.sink_net_index);
  const auto drivers = values_i64(topology_.driver_pin_id);
  TORCH_CHECK(net_start.size() == net_ids.size() + 1, "segment-count net offsets have the wrong size");
  TORCH_CHECK(drivers.size() == net_ids.size(), "segment-count driver vector has the wrong size");
  net_index_by_id_.reserve(net_ids.size());
  int64_t max_net_id = -1;
  for (const auto nid : net_ids) {
    if (nid > max_net_id) max_net_id = nid;
  }
  if (max_net_id >= 0 && max_net_id <= 2000000) {
    net_index_dense_.assign(static_cast<size_t>(max_net_id + 1), -1);
  }
  for (size_t net = 0; net < net_ids.size(); ++net) {
    if (net_index_by_id_.count(net_ids[net])) {
      throw std::invalid_argument("segment-count timing topology has duplicate net id");
    }
    net_index_by_id_.emplace(net_ids[net], static_cast<int64_t>(net));
    if (net_ids[net] >= 0 && static_cast<size_t>(net_ids[net]) < net_index_dense_.size()) {
      net_index_dense_[static_cast<size_t>(net_ids[net])] = static_cast<int64_t>(net);
    }
    NetInfo info;
    info.net_index = static_cast<int64_t>(net);
    info.net_id = net_ids[net];
    const auto begin = net_start[net];
    const auto end = net_start[net + 1];
    TORCH_CHECK(begin >= 0 && end >= begin && end <= static_cast<int64_t>(flat_nodes.size()),
                "segment-count net node slice is invalid");
    info.nodes.assign(flat_nodes.begin() + begin, flat_nodes.begin() + end);
    TORCH_CHECK(!info.nodes.empty(), "segment-count net cannot have an empty topology");
    info.root = info.nodes.front();
    for (const auto node : info.nodes) {
      TORCH_CHECK(node >= 0 && node + 1 < static_cast<int64_t>(edge_start.size()),
                  "segment-count node index is out of range");
      for (int64_t edge = edge_start[node]; edge < edge_start[node + 1]; ++edge) {
        TORCH_CHECK(edge >= 0 && edge < static_cast<int64_t>(edge_parent.size())
                        && edge < static_cast<int64_t>(edge_child.size()),
                    "segment-count edge index is out of range");
        info.edges.push_back(edge);
      }
    }
    nets_.push_back(std::move(info));
  }
  sink_index_by_pin_.reserve(sink_nodes.size());
  int64_t max_sink_pin = -1;
  for (const auto sp : sink_pins) {
    if (sp > max_sink_pin) max_sink_pin = sp;
  }
  if (max_sink_pin >= 0 && max_sink_pin <= 2000000) {
    sink_index_dense_.assign(static_cast<size_t>(max_sink_pin + 1), -1);
  }
  if (pin_net_.defined()) pin_net_cpu_ = values_i64(pin_net_);
  for (int64_t row = 0; row < static_cast<int64_t>(sink_nodes.size()); ++row) {
    sink_index_by_pin_.emplace(sink_pins[row], row);
    if (sink_pins[row] >= 0 && static_cast<size_t>(sink_pins[row]) < sink_index_dense_.size()) {
      sink_index_dense_[static_cast<size_t>(sink_pins[row])] = row;
    }
    TORCH_CHECK(sink_nets[row] >= 0 && sink_nets[row] < static_cast<int64_t>(nets_.size()),
                "segment-count sink net index is out of range");
    nets_[static_cast<size_t>(sink_nets[row])].sinks.push_back(row);
  }
  for (const auto parent : edge_parent) {
    TORCH_CHECK(parent >= 0 && parent < static_cast<int64_t>(node_level.size()),
                "segment-count edge parent has no level");
    const auto level = node_level[static_cast<size_t>(parent)];
    TORCH_CHECK(level >= 0, "segment-count edge parent level is negative");
    if (static_cast<size_t>(level + 1) > edges_by_parent_level_.size()) {
      edges_by_parent_level_.resize(static_cast<size_t>(level + 1));
    }
  }
  for (int64_t edge = 0; edge < static_cast<int64_t>(edge_parent.size()); ++edge) {
    edges_by_parent_level_[static_cast<size_t>(node_level[static_cast<size_t>(edge_parent[static_cast<size_t>(edge)])])]
        .push_back(edge);
  }
  const auto index_cache_started = ProfileClock::now();
  const auto index_options = torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
  edge_parent_index_ = topology_.edge_parent_compact_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  edge_child_index_ = topology_.edge_child_compact_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  edge_to_segment_index_ = topology_.edge_to_segment_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  edge_to_segment_ids_cpu_ = values_i64(edge_to_segment_index_);
  edge_level_cpu_.assign(edge_parent_index_.numel(), -1);
  std::vector<int64_t> roots, root_nets;
  roots.reserve(nets_.size());
  root_nets.reserve(nets_.size());
  for (const auto& net : nets_) {
    roots.push_back(net.root);
    root_nets.push_back(net.net_index);
  }
  root_indices_ = torch::tensor(roots, index_options);
  root_net_indices_ = torch::tensor(root_nets, index_options);
  sink_node_indices_ = topology_.sink_node_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  segment_positions_ = torch::nonzero(edge_to_segment_index_.ge(0)).reshape({-1});
  segment_ids_ = edge_to_segment_index_.index_select(0, segment_positions_);
  edge_level_indices_.reserve(edges_by_parent_level_.size());
  for (std::size_t level = 0; level < edges_by_parent_level_.size(); ++level) {
    const auto& level_edges = edges_by_parent_level_[level];
    for (const auto edge : level_edges) {
      TORCH_CHECK(edge >= 0 && edge < static_cast<int64_t>(edge_level_cpu_.size()),
                  "segment-count edge level index is out of range");
      edge_level_cpu_[static_cast<size_t>(edge)] = static_cast<int64_t>(level);
    }
    edge_level_indices_.push_back(torch::tensor(level_edges, index_options));
  }
  if (profile_.enabled) {
    profile_.index_cache_construction_ms =
        std::chrono::duration<double, std::milli>(ProfileClock::now() - index_cache_started).count();
  }
  const auto device = state_.z.device();
  topology_ = topology_.to(device);
  state_ = state_.to(device);
  for (auto* t : {&edge_parent_index_, &edge_child_index_, &edge_to_segment_index_, &root_indices_,
                 &root_net_indices_, &sink_node_indices_, &segment_positions_, &segment_ids_})
    *t = t->to(device);
  for (auto& t : edge_level_indices_) t = t.to(device);
  validate();
  begin_forward();
}

void SegmentCountTimingProvider::begin_forward() {
  virtual_buffer_drv_ = {torch::zeros({}, state_.z.options().requires_grad(false)),
                         torch::zeros({}, state_.z.options().requires_grad(false))};
}

SegmentCountTimingProvider::~SegmentCountTimingProvider() {
  maybe_write_profile();
}

void SegmentCountTimingProvider::bind_live_geometry(const TimingNetGeometry& geometry) {
  TORCH_CHECK(!saved_electrical_, "segment-count live geometry is already bound");
  TORCH_CHECK(topology_.topology_generation < 0 || topology_.topology_generation == geometry.topology_generation,
              "segment-count provider belongs to a stale Steiner topology generation");
  TORCH_CHECK(topology_.node_global_id.defined()
                  && topology_.node_global_id.numel() == topology_.node_capacitance.numel(),
              "segment-count live geometry requires compact-to-global node ids");
  auto live = build_live_edge_geometry(geometry.x, geometry.y, topology_.edge_parent_node_id,
      topology_.edge_child_node_id, geometry.r_unit, geometry.c_unit, geometry.scale_factor, geometry.dbu);
  const auto gather_caps = [&](const torch::Tensor& caps) {
    TORCH_CHECK(caps.dim() == 1 && caps.numel() <= geometry.x.numel(), "live pin caps exceed the coordinate domain");
    auto padded = torch::constant_pad_nd(caps, {0, geometry.x.numel() - caps.numel()}, 0);
    return padded.index_select(0, topology_.node_global_id.to(caps.device(), torch::kLong));
  };
  auto rise = gather_caps(geometry.pin_caps[0]);
  auto fall = gather_caps(geometry.pin_caps[1]);
  saved_electrical_ = ElectricalSnapshot{topology_.edge_resistance, topology_.edge_capacitance,
      topology_.node_capacitance, topology_.node_capacitance_fall};
  topology_.edge_resistance = std::move(live.edge_resistance);
  topology_.edge_capacitance = std::move(live.edge_capacitance);
  topology_.node_capacitance = std::move(rise);
  topology_.node_capacitance_fall = std::move(fall);
}

void SegmentCountTimingProvider::clear_live_geometry() noexcept {
  if (!saved_electrical_) return;
  topology_.edge_resistance = std::move(saved_electrical_->edge_r);
  topology_.edge_capacitance = std::move(saved_electrical_->edge_c);
  topology_.node_capacitance = std::move(saved_electrical_->node_cap);
  topology_.node_capacitance_fall = std::move(saved_electrical_->node_cap_fall);
  saved_electrical_.reset();
}

void SegmentCountTimingProvider::validate() const {
  TORCH_CHECK(topology_.net_ids.defined() && topology_.net_topo_start.defined()
                  && topology_.net_flat_topo_sort.defined(),
              "segment-count timing provider needs net topology");
  TORCH_CHECK(topology_.edge_start.defined() && topology_.edge_parent_compact_id.defined()
                  && topology_.edge_child_compact_id.defined() && topology_.edge_to_segment_id.defined(),
              "segment-count timing provider needs edge topology");
  TORCH_CHECK(topology_.edge_resistance.defined() && topology_.edge_capacitance.defined()
                  && topology_.node_capacitance.defined(),
              "segment-count timing provider needs RC vectors");
  if (topology_.node_capacitance_fall.defined()) {
    TORCH_CHECK(topology_.node_capacitance_fall.sizes() == topology_.node_capacitance.sizes(),
                "segment-count fall node capacitance has the wrong size");
  }
  TORCH_CHECK(topology_.sink_node_id.defined() && topology_.sink_net_index.defined()
                  && topology_.sink_pin_id.defined() && topology_.driver_pin_id.defined(),
              "segment-count timing provider needs sink/driver vectors");
  TORCH_CHECK(state_.z.defined() && state_.z.dim() == 1,
              "segment-count state z must be one-dimensional");
  TORCH_CHECK(state_.max_repeater_count >= 1, "segment-count max repeater count must be positive");
  const auto segments = state_.z.numel();
  for (const auto& [name, value] : std::initializer_list<std::pair<const char*, torch::Tensor>>{
           {"buffer_input_cap", state_.buffer_input_cap},
           {"buffer_delay", state_.buffer_delay},
           {"buffer_output_slew", state_.buffer_output_slew}}) {
    TORCH_CHECK(value.defined() && value.dim() == 1 && value.numel() == segments,
                "segment-count ", name, " must match z");
  }
  const bool has_device_lut = state_.buffer_input_cap_by_size.defined()
                              || state_.buffer_slew_axis.defined()
                              || state_.buffer_load_axis.defined()
                              || state_.buffer_delay_lut.defined()
                              || state_.buffer_output_slew_lut.defined();
  if (has_device_lut) {
    TORCH_CHECK(state_.buffer_input_cap_by_size.defined()
                    && state_.buffer_input_cap_by_size.dim() == 1
                    && state_.buffer_input_cap_by_size.numel() >= 1
                    && state_.buffer_slew_axis.defined()
                    && state_.buffer_slew_axis.dim() == 1
                    && state_.buffer_slew_axis.numel() > 0
                    && state_.buffer_load_axis.defined()
                    && state_.buffer_load_axis.dim() == 1
                    && state_.buffer_load_axis.numel() > 0
                    && state_.buffer_delay_lut.defined()
                    && state_.buffer_delay_lut.dim() == 3
                    && state_.buffer_output_slew_lut.defined()
                    && state_.buffer_output_slew_lut.dim() == 3,
                "segment-count device LUT must provide legal size rows and two axes");
    TORCH_CHECK(state_.buffer_delay_lut.size(0) == state_.buffer_input_cap_by_size.numel()
                    && state_.buffer_delay_lut.size(1) == state_.buffer_slew_axis.numel()
                    && state_.buffer_delay_lut.size(2) == state_.buffer_load_axis.numel()
                    && state_.buffer_output_slew_lut.sizes() == state_.buffer_delay_lut.sizes(),
                "segment-count device LUT dimensions do not match its axes");
    TORCH_CHECK(state_.fixed_bsu_index >= 0
                    && state_.fixed_bsu_index < state_.buffer_input_cap_by_size.numel(),
                "segment-count fixed bsu index is outside the device LUT");
    TORCH_CHECK(torch::isfinite(state_.buffer_slew_axis).all().item<bool>()
                    && torch::isfinite(state_.buffer_load_axis).all().item<bool>()
                    && (state_.buffer_slew_axis >= 0).all().item<bool>()
                    && (state_.buffer_load_axis >= 0).all().item<bool>()
                    && torch::isfinite(state_.buffer_delay_lut).all().item<bool>()
                    && torch::isfinite(state_.buffer_output_slew_lut).all().item<bool>()
                    && (state_.buffer_input_cap_by_size >= 0).all().item<bool>()
                    && (state_.buffer_delay_lut >= 0).all().item<bool>()
                    && (state_.buffer_output_slew_lut >= 0).all().item<bool>(),
                "segment-count device LUT values and axes must be finite and non-negative");
    if (state_.buffer_slew_axis.numel() > 1) {
      TORCH_CHECK((state_.buffer_slew_axis.slice(0, 1) > state_.buffer_slew_axis.slice(0, 0, -1))
                      .all().item<bool>(),
                  "segment-count device LUT slew axis must be strictly increasing");
    }
    if (state_.buffer_load_axis.numel() > 1) {
      TORCH_CHECK((state_.buffer_load_axis.slice(0, 1) > state_.buffer_load_axis.slice(0, 0, -1))
                      .all().item<bool>(),
                  "segment-count device LUT load axis must be strictly increasing");
    }
  }
  const auto validate_phase_lut = [&](const torch::Tensor& input_cap_by_size,
                                     const torch::Tensor& slew_axis,
                                     const torch::Tensor& load_axis,
                                     const torch::Tensor& delay_lut,
                                     const torch::Tensor& output_slew_lut,
                                     const char* name) {
    const bool any = input_cap_by_size.defined() || slew_axis.defined() || load_axis.defined()
                     || delay_lut.defined() || output_slew_lut.defined();
    if (!any) return;
    TORCH_CHECK(input_cap_by_size.defined() && input_cap_by_size.dim() == 1
                    && input_cap_by_size.numel() >= 1 && slew_axis.defined() && slew_axis.dim() == 1
                    && slew_axis.numel() > 0 && load_axis.defined() && load_axis.dim() == 1
                    && load_axis.numel() > 0 && delay_lut.defined() && delay_lut.dim() == 3
                    && output_slew_lut.defined() && output_slew_lut.dim() == 3,
                "segment-count ", name, " LUT is incomplete");
    TORCH_CHECK(delay_lut.size(0) == input_cap_by_size.numel()
                    && delay_lut.size(1) == slew_axis.numel() && delay_lut.size(2) == load_axis.numel()
                    && output_slew_lut.sizes() == delay_lut.sizes()
                    && state_.fixed_bsu_index >= 0
                    && state_.fixed_bsu_index < input_cap_by_size.numel(),
                "segment-count ", name, " LUT dimensions or fixed row are invalid");
    TORCH_CHECK(torch::isfinite(slew_axis).all().item<bool>() && torch::isfinite(load_axis).all().item<bool>()
                    && (slew_axis >= 0).all().item<bool>() && (load_axis >= 0).all().item<bool>()
                    && torch::isfinite(delay_lut).all().item<bool>()
                    && torch::isfinite(output_slew_lut).all().item<bool>()
                    && (input_cap_by_size >= 0).all().item<bool>() && (delay_lut >= 0).all().item<bool>()
                    && (output_slew_lut >= 0).all().item<bool>(),
                "segment-count ", name, " LUT values and axes must be finite and non-negative");
    if (slew_axis.numel() > 1) {
      TORCH_CHECK((slew_axis.slice(0, 1) > slew_axis.slice(0, 0, -1)).all().item<bool>(),
                  "segment-count ", name, " slew axis must be strictly increasing");
    }
    if (load_axis.numel() > 1) {
      TORCH_CHECK((load_axis.slice(0, 1) > load_axis.slice(0, 0, -1)).all().item<bool>(),
                  "segment-count ", name, " load axis must be strictly increasing");
    }
  };
  validate_phase_lut(state_.buffer_input_cap_by_size_rise, state_.buffer_slew_axis_rise,
                     state_.buffer_load_axis_rise, state_.buffer_delay_lut_rise,
                     state_.buffer_output_slew_lut_rise, "rise");
  validate_phase_lut(state_.buffer_input_cap_by_size_fall, state_.buffer_slew_axis_fall,
                     state_.buffer_load_axis_fall, state_.buffer_delay_lut_fall,
                     state_.buffer_output_slew_lut_fall, "fall");
  const auto max_count = state_.max_repeater_count;
  TORCH_CHECK(topology_.parent_cap_fraction.dim() == 2
                  && topology_.parent_cap_fraction.size(0) == segments
                  && topology_.parent_cap_fraction.size(1) == max_count + 1,
              "segment-count parent cap fractions have the wrong shape");
  TORCH_CHECK(topology_.child_cap_fraction.sizes() == topology_.parent_cap_fraction.sizes(),
              "segment-count child cap fractions have the wrong shape");
  TORCH_CHECK(topology_.segment_sub_resistance_fraction.dim() == 3
                  && topology_.segment_sub_resistance_fraction.size(0) == segments
                  && topology_.segment_sub_resistance_fraction.size(1) == max_count + 1
                  && topology_.segment_sub_resistance_fraction.size(2) == max_count + 1,
              "segment-count subedge fractions have the wrong shape");
  TORCH_CHECK(topology_.edge_to_segment_id.numel() == topology_.edge_resistance.numel(),
              "segment-count edge/segment mapping has the wrong size");
  // Synthetic standalone fixtures from the owner boundary predate the
  // scheduler's compact-net row.  The live topology builder always supplies
  // this vector; the timing provider itself does not need it.
  if (topology_.segment_net_index.defined()) {
    TORCH_CHECK(topology_.segment_net_index.numel() == segments,
                "segment-count segment net index has the wrong size");
  }
  TORCH_CHECK(topology_.driver_arrival.numel() == topology_.net_ids.numel()
                  && topology_.driver_slew.numel() == topology_.net_ids.numel(),
              "segment-count driver defaults have the wrong size");
  if (topology_.driver_fall_arrival.defined() || topology_.driver_fall_slew.defined()) {
    TORCH_CHECK(topology_.driver_fall_arrival.defined() && topology_.driver_fall_slew.defined()
                    && topology_.driver_fall_arrival.numel() == topology_.net_ids.numel()
                    && topology_.driver_fall_slew.numel() == topology_.net_ids.numel(),
                "segment-count fall driver defaults have the wrong size");
  }
  TORCH_CHECK(topology_.sink_node_id.numel() == topology_.sink_net_index.numel()
                  && topology_.sink_node_id.numel() == topology_.sink_pin_id.numel(),
              "segment-count sink vectors have inconsistent sizes");
}

torch::Tensor SegmentCountTimingProvider::interpolate_count_states(
    const torch::Tensor& states_by_count, const torch::Tensor& z) const {
  TORCH_CHECK(states_by_count.dim() == 2 && states_by_count.size(0) == z.numel()
                  && states_by_count.size(1) == state_.max_repeater_count + 1,
              "segment-count state table has the wrong shape");
  auto clipped = z.clamp(0.0, static_cast<double>(state_.max_repeater_count));
  auto low = torch::floor(clipped).to(torch::kLong);
  auto high = (low + 1).clamp_max(state_.max_repeater_count);
  auto alpha = clipped - low.to(clipped.options());
  auto lo = states_by_count.gather(1, low.unsqueeze(1)).squeeze(1);
  auto hi = states_by_count.gather(1, high.unsqueeze(1)).squeeze(1);
  return (1.0 - alpha) * lo + alpha * hi;
}

torch::Tensor SegmentCountTimingProvider::interpolate_fraction(const torch::Tensor& table,
                                                               int64_t segment, const torch::Tensor& z) const {
  auto row = table.index({segment}).reshape({1, -1});
  return interpolate_count_states(row, z.index({segment}).reshape({1})).squeeze(0);
}

SegmentCountTimingProvider::DeviceLutView SegmentCountTimingProvider::device_lut(TimingSense sense) const {
  if (sense == TimingSense::Rise && state_.buffer_delay_lut_rise.defined()) {
    return {state_.buffer_input_cap_by_size_rise, state_.buffer_slew_axis_rise,
            state_.buffer_load_axis_rise, state_.buffer_delay_lut_rise,
            state_.buffer_output_slew_lut_rise};
  }
  if (sense == TimingSense::Fall && state_.buffer_delay_lut_fall.defined()) {
    return {state_.buffer_input_cap_by_size_fall, state_.buffer_slew_axis_fall,
            state_.buffer_load_axis_fall, state_.buffer_delay_lut_fall,
            state_.buffer_output_slew_lut_fall};
  }
  return {state_.buffer_input_cap_by_size, state_.buffer_slew_axis,
          state_.buffer_load_axis, state_.buffer_delay_lut,
          state_.buffer_output_slew_lut};
}

SegmentCountTimingProvider::ActiveNetView SegmentCountTimingProvider::build_active_net_view(
    const std::vector<int64_t>& net_indices) const {
  ActiveNetView view;
  const auto index_options = torch::TensorOptions().dtype(torch::kLong).device(state_.z.device());
  std::vector<int64_t> edges;
  std::vector<int64_t> segments;
  std::vector<int64_t> roots;
  std::vector<int64_t> root_nets;
  std::vector<std::vector<int64_t>> edges_by_level(edge_level_indices_.size());
  std::vector<uint8_t> seen_segments(state_.z.numel(), 0);
  for (const auto net_index : net_indices) {
    TORCH_CHECK(net_index >= 0 && net_index < static_cast<int64_t>(nets_.size()),
                "segment-count active net index is out of range");
    const auto& net = nets_[static_cast<size_t>(net_index)];
    roots.push_back(net.root);
    root_nets.push_back(net.net_index);
    for (const auto edge : net.edges) {
      TORCH_CHECK(edge >= 0 && edge < static_cast<int64_t>(edge_level_cpu_.size()),
                  "segment-count active edge index is out of range");
      edges.push_back(edge);
      const auto level = edge_level_cpu_[static_cast<size_t>(edge)];
      TORCH_CHECK(level >= 0 && level < static_cast<int64_t>(edges_by_level.size()),
                  "segment-count active edge has no parent level");
      edges_by_level[static_cast<size_t>(level)].push_back(edge);
      const auto segment = edge_to_segment_ids_cpu_[static_cast<size_t>(edge)];
      if (segment >= 0 && segment < static_cast<int64_t>(seen_segments.size())
          && !seen_segments[static_cast<size_t>(segment)]) {
        seen_segments[static_cast<size_t>(segment)] = 1;
        segments.push_back(segment);
      }
    }
  }
  // Match the full forest's reduction order within each net.  This also
  // handles standalone fixtures whose node slices are topological but whose
  // edges are not stored in preorder.
  std::sort(edges.begin(), edges.end());
  for (auto& level_edges : edges_by_level) std::sort(level_edges.begin(), level_edges.end());
  view.edge_indices = torch::tensor(edges, index_options);
  view.segment_ids = torch::tensor(segments, index_options);
  view.segment_to_local = torch::full({state_.z.numel()}, -1, index_options).index_copy(
      0, view.segment_ids, torch::arange(static_cast<int64_t>(segments.size()), index_options));
  view.root_indices = torch::tensor(roots, index_options);
  view.root_net_indices = torch::tensor(root_nets, index_options);
  view.edge_level_indices.reserve(edges_by_level.size());
  for (const auto& level_edges : edges_by_level) {
    view.edge_level_indices.push_back(torch::tensor(level_edges, index_options));
  }
  return view;
}

SegmentCountTimingProvider::TransferView SegmentCountTimingProvider::build_transfer_view(
    const std::vector<int64_t>& net_indices, const torch::Tensor& segments) const {
  TransferView view;
  const auto options = torch::TensorOptions().dtype(torch::kLong);
  std::vector<int64_t> nodes, edges, starts{0}, roots;
  std::vector<int64_t> node_local(topology_.node_capacitance.numel(), -1);
  std::vector<int64_t> net_local(nets_.size(), -1), segment_local(state_.z.numel(), -1);
  const auto segment_ids = HostInt64Span::view(segments);
  for (int64_t index = 0; index < segment_ids.numel; ++index) segment_local.at(segment_ids[index]) = index;
  for (size_t index = 0; index < net_indices.size(); ++index) {
    const auto& net = nets_.at(net_indices[index]);
    net_local.at(net.net_index) = index;
    roots.push_back(net.root);
    for (const auto node : net.nodes) {
      node_local.at(node) = nodes.size();
      nodes.push_back(node);
    }
    starts.push_back(nodes.size());
    edges.insert(edges.end(), net.edges.begin(), net.edges.end());
  }
  const auto old_parents = HostInt64Span::view(edge_parent_index_);
  const auto old_children = HostInt64Span::view(edge_child_index_);
  std::stable_sort(edges.begin(), edges.end(), [&](int64_t a, int64_t b) {
    const auto pa = node_local.at(old_parents[a]), pb = node_local.at(old_parents[b]);
    return pa != pb ? pa < pb : a < b;
  });
  std::vector<int64_t> parents, children, edge_segments, edge_start(nodes.size() + 1, 0);
  std::vector<int64_t> segment_parents(static_cast<size_t>(segment_ids.numel), -1),
      segment_children(static_cast<size_t>(segment_ids.numel), -1),
      segment_edges(static_cast<size_t>(segment_ids.numel), -1);
  for (size_t index = 0; index < edges.size(); ++index) {
    const auto edge = edges[index], parent = node_local.at(old_parents[edge]), child = node_local.at(old_children[edge]);
    TORCH_CHECK(parent >= 0 && child > parent, "native transfer needs a complete topologically ordered tree");
    parents.push_back(parent); children.push_back(child); ++edge_start.at(parent + 1);
    const auto global_segment = edge_to_segment_ids_cpu_[edge];
    const auto segment = global_segment < 0 ? -1 : segment_local.at(global_segment);
    edge_segments.push_back(segment);
    if (segment >= 0) {
      segment_parents[segment] = parent; segment_children[segment] = child; segment_edges[segment] = index;
    }
  }
  for (size_t index = 1; index < edge_start.size(); ++index) edge_start[index] += edge_start[index - 1];
  for (const auto parent : segment_parents) TORCH_CHECK(parent >= 0, "native transfer segment has no edge");
  std::vector<int64_t> sinks, sink_nodes, sink_nets;
  const auto global_sink_nets = HostInt64Span::view(topology_.sink_net_index);
  const auto global_sink_nodes = HostInt64Span::view(topology_.sink_node_id);
  for (int64_t index = 0; index < global_sink_nodes.numel; ++index) {
    const auto net = net_local.at(global_sink_nets[index]);
    if (net < 0) continue;
    sinks.push_back(index); sink_nodes.push_back(node_local.at(global_sink_nodes[index])); sink_nets.push_back(net);
  }
  view.nodes = torch::tensor(nodes, options); view.edges = torch::tensor(edges, options);
  view.segments = segments; view.nets = torch::tensor(net_indices, options);
  view.sinks = torch::tensor(sinks, options); view.roots = torch::tensor(roots, options);
  view.segment_parents = torch::tensor(segment_parents, options);
  view.segment_children = torch::tensor(segment_children, options);
  view.segment_edges = torch::tensor(segment_edges, options);
  auto& input = view.indices;
  input.net_topo_start = torch::tensor(starts, options);
  input.flat_topo_node_id = torch::arange(nodes.size(), options);
  input.edge_start = torch::tensor(edge_start, options);
  input.edge_parent_compact_id = torch::tensor(parents, options);
  input.edge_child_compact_id = torch::tensor(children, options);
  input.edge_to_segment_id = torch::tensor(edge_segments, options);
  input.sink_node_id = topology_.sink_pin_id.index_select(0, view.sinks).to(torch::kLong);
  input.sink_node_compact_id = torch::tensor(sink_nodes, options);
  input.sink_net_index = torch::tensor(sink_nets, options);
  return view;
}

SegmentCountTimingResult SegmentCountTimingProvider::forward_native_transfer(
    const torch::Tensor& driver_arrival, const torch::Tensor& driver_slew, const torch::Tensor& z,
    TimingSense sense, const ActiveNetView* active_view, bool collect_buffer_drv) const {
  if (active_view && !active_view->transfer) {
    active_view->transfer = build_transfer_view(values_i64(active_view->root_net_indices), active_view->segment_ids);
  } else if (!active_view && !full_transfer_view_) {
    std::vector<int64_t> nets(nets_.size()); std::iota(nets.begin(), nets.end(), 0);
    full_transfer_view_ = build_transfer_view(nets, torch::arange(state_.z.numel(), torch::kLong));
  }
  const auto& view = active_view ? *active_view->transfer : *full_transfer_view_;
  auto input = view.indices;
  const auto options = driver_arrival.options();
  const auto device = device_lut(sense);
  const auto& caps = sense == TimingSense::Fall && topology_.node_capacitance_fall.defined()
      ? topology_.node_capacitance_fall : topology_.node_capacitance;
  input.edge_resistance = topology_.edge_resistance.to(options).index_select(0, view.edges).contiguous();
  input.edge_capacitance = topology_.edge_capacitance.to(options).index_select(0, view.edges).contiguous();
  input.node_capacitance = caps.to(options).index_select(0, view.nodes).contiguous();
  input.driver_arrival = driver_arrival.index_select(0, view.nets).contiguous();
  input.driver_slew = driver_slew.index_select(0, view.nets).contiguous();
  input.z_value = z.to(options).index_select(0, view.segments).contiguous();
  input.bsu_index = torch::full_like(input.z_value, state_.fixed_bsu_index);
  input.buffer_input_cap_by_size = device.input_cap_by_size.to(options).contiguous();
  input.load_input_cap = input.buffer_input_cap_by_size.index({state_.fixed_bsu_index})
      .expand_as(input.z_value).contiguous();
  input.buffer_slew_axis = device.slew_axis.to(options).contiguous();
  input.buffer_load_axis = device.load_axis.to(options).contiguous();
  input.buffer_delay_lut = device.delay_lut.to(options).contiguous();
  input.buffer_output_slew_lut = device.output_slew_lut.to(options).contiguous();
  input.parent_cap_fraction = topology_.parent_cap_fraction.to(options).index_select(0, view.segments).contiguous();
  input.child_cap_fraction = topology_.child_cap_fraction.to(options).index_select(0, view.segments).contiguous();
  input.segment_sub_resistance_fraction = topology_.segment_sub_resistance_fraction.to(options)
      .index_select(0, view.segments).contiguous();
  input.segment_retained_upstream_cap = torch::zeros_like(input.z_value);
  input.buffer_slew_limits = torch::full_like(input.buffer_input_cap_by_size, state_.buffer_slew_limit_ps);
  input.buffer_cap_limits = torch::full_like(input.buffer_input_cap_by_size, state_.buffer_cap_limit_pf);
  input.count_gradient_enabled = z.requires_grad();
  auto output = segment_count_transfer_apply(input);
  const auto& values = output.values;
  const auto node_values = [&](const torch::Tensor& local, bool keep_cap) {
    auto base = keep_cap ? caps.to(options).detach().clone() : torch::zeros_like(caps, options);
    return base.index_copy(0, view.nodes, local);
  };
  auto lin = node_values(values.node_load, true).index_copy(0, view.roots, output.driver_net_cap);
  const auto segment_values = [&](const torch::Tensor& local) {
    return torch::zeros({state_.z.numel()}, options).index_copy(0, view.segments, local);
  };
  const auto sink_values = [&](const torch::Tensor& local, bool keep_cap = false) {
    auto base = keep_cap ? caps.to(options).detach().index_select(0, sink_node_indices_)
                        : torch::zeros({sink_node_indices_.numel()}, options);
    return base.index_copy(0, view.sinks, local);
  };
  torch::Tensor downstream, parent_arrival, parent_slew;
  {
    torch::NoGradGuard no_grad;
    auto fraction = interpolate_count_states(input.child_cap_fraction, input.z_value);
    downstream = values.node_load.index_select(0, view.segment_children)
        - .5 * input.edge_capacitance.index_select(0, view.segment_edges) * fraction;
    parent_arrival = values.node_arrival.index_select(0, view.segment_parents);
    parent_slew = values.node_slew.index_select(0, view.segment_parents);
  }
  auto arrival = node_values(values.node_arrival, false), slew = node_values(values.node_slew, false);
  return {lin, lin, node_values(values.effective_node_cap, true), arrival, arrival, slew, slew,
      sink_values(values.sink_arrival), sink_values(values.sink_slew), sink_values(values.sink_load, true),
      node_values(values.effective_node_cap, true).index_select(0, sink_node_indices_),
      topology_.sink_pin_id, topology_.sink_net_index,
      segment_values(values.segment_delay), segment_values(values.segment_output_slew),
      segment_values(values.segment_upstream_visible_input_cap), segment_values(downstream),
      segment_values(parent_arrival), segment_values(parent_slew),
      device.input_cap_by_size.to(options).index({state_.fixed_bsu_index}).expand({state_.z.numel()}),
      segment_values(output.buffers.input_slew), segment_values(output.buffers.output_load),
      segment_values(output.buffers.delay), segment_values(output.buffers.output_slew),
      collect_buffer_drv ? values.buffer_slew_violation : torch::Tensor(),
      collect_buffer_drv ? values.buffer_cap_violation : torch::Tensor()};
}

torch::Tensor SegmentCountTimingProvider::lookup_device_lut(const torch::Tensor& table,
                                                             const torch::Tensor& input_slew,
                                                             const torch::Tensor& output_load,
                                                             const DeviceLutView& device) const {
  TORCH_CHECK(input_slew.dim() == 1 && output_load.dim() == 1
                  && input_slew.sizes() == output_load.sizes(),
              "segment-count device LUT query vectors must have the same shape");
  TORCH_CHECK(table.dim() == 3 && table.size(0) == device.input_cap_by_size.numel()
                  && table.size(1) == device.slew_axis.numel()
                  && table.size(2) == device.load_axis.numel(),
              "segment-count device LUT table has the wrong shape");
  auto options = input_slew.options();
  auto x = input_slew.to(options).clamp_min(0).contiguous();
  auto y = output_load.to(options).clamp_min(0).contiguous();
  auto slew_axis = device.slew_axis.to(options).contiguous();
  auto load_axis = device.load_axis.to(options).contiguous();
  auto value_table = table.to(options).index({state_.fixed_bsu_index}).contiguous();
  return FixedBufferLut::apply(x, y, value_table, slew_axis, load_axis);
}

std::pair<torch::Tensor, torch::Tensor> SegmentCountTimingProvider::edge_delay_slew_batch(
    const torch::Tensor& edge_indices, const torch::Tensor& child_load,
    const torch::Tensor& parent_slew, const torch::Tensor& z,
    const DeviceLutView& device, BufferTransferValues& buffers) const {
  TORCH_CHECK(edge_indices.dim() == 1 && child_load.dim() == 1 && parent_slew.dim() == 1
                  && edge_indices.numel() == child_load.numel()
                  && edge_indices.numel() == parent_slew.numel(),
              "segment-count batched edge timing has inconsistent shapes");
  auto options = child_load.options();
  auto edge_to_segment = edge_to_segment_index_.to(options.device()).index_select(0, edge_indices);
  auto resistance = topology_.edge_resistance.to(options).index_select(0, edge_indices);
  auto wire = resistance * child_load;
  auto delay = wire;
  auto slew = WireSlew::apply(parent_slew, wire);

  const auto segment_positions = torch::nonzero(edge_to_segment.ge(0)).reshape({-1});
  if (!segment_positions.numel()) return {delay, slew};
  const auto segment_ids = edge_to_segment.index_select(0, segment_positions);
  const auto segment_resistance = resistance.index_select(0, segment_positions);
  const auto segment_child_load = child_load.index_select(0, segment_positions);
  const auto segment_parent_slew = parent_slew.index_select(0, segment_positions);
  const auto segment_z = z.to(options).index_select(0, segment_ids);
  // `segment_positions` indexes the edge batch selected for this depth, not
  // the global topology edge array.  Index through `edge_indices` first;
  // using the local position directly silently paired a segment with another
  // edge's capacitance and changed every device-LUT load query.
  const auto segment_edge_cap = topology_.edge_capacitance.to(options)
                                    .index_select(0, edge_indices)
                                    .index_select(0, segment_positions);
  const auto actual_parent_fraction = interpolate_count_states(
      topology_.parent_cap_fraction.to(options), z.to(options)).index_select(0, segment_ids);
  const auto actual_child_fraction = interpolate_count_states(
      topology_.child_cap_fraction.to(options), z.to(options)).index_select(0, segment_ids);
  // `child_load` includes this edge's child endpoint half-cap.  The segment
  // transfer kernel receives the external downstream load and adds the
  // appropriate half-cap back on each discrete final subedge.
  const auto downstream_load = segment_child_load - 0.5 * segment_edge_cap * actual_child_fraction;
  const auto input_cap = device.defined()
      ? device.input_cap_by_size.to(options).index({state_.fixed_bsu_index}).expand({segment_ids.numel()})
      : state_.buffer_input_cap.to(options).index_select(0, segment_ids);
  const auto fractions = topology_.segment_sub_resistance_fraction.to(options).index_select(0, segment_ids);
  const bool use_device_lut = device.defined();

  std::vector<torch::Tensor> delay_states;
  std::vector<torch::Tensor> slew_states;
  std::vector<torch::Tensor> buffer_input_slew_states;
  std::vector<torch::Tensor> buffer_output_load_states;
  std::vector<torch::Tensor> buffer_delay_states;
  std::vector<torch::Tensor> buffer_output_slew_states;
  delay_states.reserve(static_cast<size_t>(state_.max_repeater_count + 1));
  slew_states.reserve(static_cast<size_t>(state_.max_repeater_count + 1));
  buffer_input_slew_states.reserve(static_cast<size_t>(state_.max_repeater_count + 1));
  buffer_output_load_states.reserve(static_cast<size_t>(state_.max_repeater_count + 1));
  buffer_delay_states.reserve(static_cast<size_t>(state_.max_repeater_count + 1));
  buffer_output_slew_states.reserve(static_cast<size_t>(state_.max_repeater_count + 1));
  const auto zero_diagnostic = torch::zeros_like(segment_child_load);
  buffer_input_slew_states.push_back(zero_diagnostic);
  buffer_output_load_states.push_back(zero_diagnostic);
  buffer_delay_states.push_back(zero_diagnostic);
  buffer_output_slew_states.push_back(zero_diagnostic);
  std::vector<std::vector<torch::Tensor>> slew_excess(state_.max_repeater_count), cap_excess(state_.max_repeater_count);
  for (int64_t count = 0; count <= state_.max_repeater_count; ++count) {
    auto total = torch::zeros_like(segment_child_load);
    auto state_slew = segment_parent_slew;
    auto last_buffer_input_slew = torch::zeros_like(segment_child_load);
    auto last_buffer_output_load = torch::zeros_like(segment_child_load);
    auto last_buffer_delay = torch::zeros_like(segment_child_load);
    auto last_buffer_output_slew = torch::zeros_like(segment_child_load);
    for (int64_t sub = 0; sub < count; ++sub) {
      const auto fraction = fractions.select(1, count).select(1, sub);
      const auto intermediate_wire = use_device_lut
          ? segment_resistance * fraction * (input_cap + 0.5 * segment_edge_cap * fraction)
          : segment_resistance * fraction
                * (input_cap + 0.5 * segment_edge_cap * actual_parent_fraction);
      total = total + intermediate_wire;
      state_slew = WireSlew::apply(state_slew, intermediate_wire);
      if (use_device_lut) {
        const auto next_fraction = fractions.select(1, count).select(1, sub + 1);
        const auto output_load = (sub + 1 < count ? input_cap : downstream_load)
                                 + segment_edge_cap * next_fraction;
        const auto buffer_delay = lookup_device_lut(device.delay_lut,
                                                    state_slew,
                                                    output_load, device);
        const auto buffer_output_slew = lookup_device_lut(device.output_slew_lut,
                                                           state_slew,
                                                           output_load, device);
        last_buffer_input_slew = state_slew;
        last_buffer_output_load = output_load;
        last_buffer_delay = buffer_delay;
        last_buffer_output_slew = buffer_output_slew;
        total = total + buffer_delay;
        state_slew = buffer_output_slew;
      } else {
        const auto scalar_buffer_delay = state_.buffer_delay.to(options).index_select(0, segment_ids);
        const auto scalar_buffer_output_slew = state_.buffer_output_slew.to(options).index_select(0, segment_ids);
        last_buffer_input_slew = state_slew;
        last_buffer_output_load = (sub + 1 < count ? input_cap : downstream_load);
        last_buffer_delay = scalar_buffer_delay;
        last_buffer_output_slew = scalar_buffer_output_slew;
        total = total + scalar_buffer_delay;
        state_slew = scalar_buffer_output_slew;
      }
      if (buffers.slew_violation.defined()) {
        slew_excess[sub].push_back(torch::relu(last_buffer_output_slew - state_.buffer_slew_limit_ps));
        cap_excess[sub].push_back(torch::relu(last_buffer_output_load - state_.buffer_cap_limit_pf));
      }
    }
    for (int64_t sub = count; sub < state_.max_repeater_count; ++sub) {
      if (buffers.slew_violation.defined()) {
        slew_excess[sub].push_back(zero_diagnostic);
        cap_excess[sub].push_back(zero_diagnostic);
      }
    }
    const auto final_fraction = fractions.select(1, count).select(1, count);
    const auto final_wire = segment_resistance * final_fraction
                            * (downstream_load + 0.5 * segment_edge_cap * final_fraction);
    total = total + final_wire;
    state_slew = WireSlew::apply(state_slew, final_wire);
    delay_states.push_back(std::move(total));
    slew_states.push_back(std::move(state_slew));
    if (count > 0) {
      buffer_input_slew_states.push_back(std::move(last_buffer_input_slew));
      buffer_output_load_states.push_back(std::move(last_buffer_output_load));
      buffer_delay_states.push_back(std::move(last_buffer_delay));
      buffer_output_slew_states.push_back(std::move(last_buffer_output_slew));
    }
  }
  const auto segment_delay = interpolate_count_states(torch::stack(delay_states, 1), segment_z);
  const auto segment_slew = interpolate_count_states(torch::stack(slew_states, 1), segment_z);
  buffers.input_slew = buffers.input_slew.index_copy(0, segment_ids,
      interpolate_count_states(torch::stack(buffer_input_slew_states, 1), segment_z));
  buffers.output_load = buffers.output_load.index_copy(0, segment_ids,
      interpolate_count_states(torch::stack(buffer_output_load_states, 1), segment_z));
  buffers.delay = buffers.delay.index_copy(0, segment_ids,
      interpolate_count_states(torch::stack(buffer_delay_states, 1), segment_z));
  buffers.output_slew = buffers.output_slew.index_copy(0, segment_ids,
      interpolate_count_states(torch::stack(buffer_output_slew_states, 1), segment_z));
  if (buffers.slew_violation.defined()) {
    std::vector<torch::Tensor> slew_rows, cap_rows;
    for (int64_t sub = 0; sub < state_.max_repeater_count; ++sub) {
      slew_rows.push_back(interpolate_count_states(torch::stack(slew_excess[sub], 1), segment_z));
      cap_rows.push_back(interpolate_count_states(torch::stack(cap_excess[sub], 1), segment_z));
    }
    const auto rows = buffers.violation_row.defined() ? buffers.violation_row.index_select(0, segment_ids) : segment_ids;
    buffers.slew_violation = buffers.slew_violation.index_copy(0, rows, torch::stack(slew_rows, 1));
    buffers.cap_violation = buffers.cap_violation.index_copy(0, rows, torch::stack(cap_rows, 1));
  }
  return {delay.index_copy(0, segment_positions, segment_delay),
          slew.index_copy(0, segment_positions, segment_slew)};
}

SegmentCountTimingResult SegmentCountTimingProvider::forward(const torch::Tensor& driver_arrival,
                                                             const torch::Tensor& driver_slew) const {
  return forward_impl(driver_arrival, driver_slew, state_.z, TimingSense::Base);
}

SegmentCountTimingResult SegmentCountTimingProvider::forward_impl(const torch::Tensor& driver_arrival,
                                                                  const torch::Tensor& driver_slew,
                                                                  const torch::Tensor& z,
                                                                  TimingSense sense,
                                                                  bool zero_z_call,
                                                                  const ActiveNetView* active_view,
                                                                  bool collect_buffer_drv) const {
  const auto forward_started = ProfileClock::now();
  validate();
  const auto device = device_lut(sense);
  TORCH_CHECK(z.defined() && z.dim() == 1 && z.numel() == state_.z.numel(),
              "segment-count z override has the wrong shape");
  TORCH_CHECK(driver_arrival.dim() == 1 && driver_slew.dim() == 1
                  && driver_arrival.numel() == topology_.net_ids.numel()
                  && driver_slew.numel() == topology_.net_ids.numel(),
              "segment-count driver vectors have the wrong shape");
  TORCH_CHECK(driver_arrival.device() == state_.z.device() && driver_slew.device() == state_.z.device(),
              "segment-count driver and state devices must match");
  auto options = driver_arrival.options();
  const auto node_count = topology_.node_capacitance.numel();
  const auto edge_count = active_view ? active_view->edge_indices.numel() : edge_parent_index_.numel();
  const auto& edge_parent_index = edge_parent_index_;
  const auto& edge_child_index = edge_child_index_;
  const auto z_options = z.to(options);
  const auto& edge_levels = active_view ? active_view->edge_level_indices : edge_level_indices_;
  const auto& edge_indices_all = active_view ? active_view->edge_indices : edge_parent_index_;

  const auto finish_profile = [&] {
  if (profile_.enabled) {
    const auto elapsed_ms = std::chrono::duration<double, std::milli>(ProfileClock::now() - forward_started).count();
    ++profile_.forward_calls;
    profile_.forward_edge_count += static_cast<std::uint64_t>(edge_count);
    const auto visited_segments = active_view ? active_view->segment_ids.numel() : state_.z.numel();
    profile_.forward_segment_count += static_cast<std::uint64_t>(visited_segments);
    profile_.forward_max_edge_count = std::max(profile_.forward_max_edge_count,
                                               static_cast<std::uint64_t>(edge_count));
    profile_.forward_max_segment_count = std::max(profile_.forward_max_segment_count,
                                                  static_cast<std::uint64_t>(visited_segments));
    profile_.forward_wall_ms += elapsed_ms;
    if (zero_z_call) {
      ++profile_.forward_zero_z_calls;
      profile_.forward_zero_z_wall_ms += elapsed_ms;
    } else {
      ++profile_.forward_actual_z_calls;
      profile_.forward_actual_z_wall_ms += elapsed_ms;
    }
    if (sense == TimingSense::Rise) {
      ++profile_.forward_rise_calls;
      profile_.forward_rise_wall_ms += elapsed_ms;
    } else if (sense == TimingSense::Fall) {
      ++profile_.forward_fall_calls;
      profile_.forward_fall_wall_ms += elapsed_ms;
    }
  }
  };
  if (driver_arrival.is_cpu() && runtime_env().segment_native_transfer && device.defined() && state_.z.numel()) {
    auto result = forward_native_transfer(driver_arrival, driver_slew, z, sense, active_view,
        collect_buffer_drv && !zero_z_call);
    finish_profile();
    return result;
  }

  // The scalar reference adds incoming half-cap, then each outgoing half-cap
  // into the initial pin cap. A tree has one incoming edge per node and its
  // packed edges visit parents before children, so these two index_add calls
  // preserve that per-node order without retaining one graph node per edge.
  const auto& node_capacitance = (sense == TimingSense::Fall && topology_.node_capacitance_fall.defined())
      ? topology_.node_capacitance_fall : topology_.node_capacitance;
  auto effective = node_capacitance.to(options).clone();
  auto edge_caps = topology_.edge_capacitance.to(options);
  auto parent_fraction = topology_.parent_cap_fraction.to(options);
  auto child_fraction = topology_.child_cap_fraction.to(options);
  // `segment_positions_` is a cached index into the global edge domain.  Keep
  // these factor vectors in that same domain even for an active subgraph;
  // the reduction below selects the active edges afterward.
  const auto global_edge_count = edge_parent_index_.numel();
  auto parent_factor = torch::ones({global_edge_count}, options);
  auto child_factor = torch::ones({global_edge_count}, options);
  if (edge_count) {
    if (segment_positions_.numel()) {
      const auto parent_values = interpolate_count_states(parent_fraction, z_options)
                                     .index_select(0, segment_ids_);
      const auto child_values = interpolate_count_states(child_fraction, z_options)
                                    .index_select(0, segment_ids_);
      parent_factor = parent_factor.index_copy(0, segment_positions_, parent_values);
      child_factor = child_factor.index_copy(0, segment_positions_, child_values);
    }
  }
  const auto parent_indices = active_view
      ? edge_parent_index.index_select(0, edge_indices_all)
      : edge_parent_index;
  const auto child_indices = active_view
      ? edge_child_index.index_select(0, edge_indices_all)
      : edge_child_index;
  const auto active_edge_caps = active_view
      ? edge_caps.index_select(0, edge_indices_all)
      : edge_caps;
  const auto active_parent_factor = active_view
      ? parent_factor.index_select(0, edge_indices_all)
      : parent_factor;
  const auto active_child_factor = active_view
      ? child_factor.index_select(0, edge_indices_all)
      : child_factor;
  effective = effective.index_add(0, child_indices, 0.5 * active_edge_caps * active_child_factor);
  effective = effective.index_add(0, parent_indices, 0.5 * active_edge_caps * active_parent_factor);

  // Child loads are available after processing the deeper parent levels.  A
  // single reduction per tree depth keeps the recurrence differentiable while
  // bounding the graph size by the maximum tree depth instead of edge count.
  auto lin = effective.clone();
  const auto segment_count = state_.z.numel();
  auto segment_upstream_visible_input_cap = torch::zeros({segment_count}, options);
  auto segment_downstream_load = torch::zeros({segment_count}, options);
  const bool use_device_lut = device.defined();
  for (auto level_it = edge_levels.rbegin(); level_it != edge_levels.rend(); ++level_it) {
    if (level_it->numel() == 0) continue;
    const auto& edge_indices = *level_it;
    const auto parents = edge_parent_index.index_select(0, edge_indices);
    const auto children = edge_child_index.index_select(0, edge_indices);
    auto edge_input = lin.index_select(0, children);
    const auto group_segments = edge_to_segment_index_.index_select(0, edge_indices);
    const auto segment_positions = torch::nonzero(group_segments.ge(0)).reshape({-1});
    if (segment_positions.numel()) {
      const auto segment_ids = group_segments.index_select(0, segment_positions);
      const auto child_load = edge_input.index_select(0, segment_positions);
      const auto edge_caps_at_level = edge_caps.index_select(0, edge_indices);
      std::vector<torch::Tensor> states;
      states.reserve(static_cast<size_t>(state_.max_repeater_count + 1));
      states.push_back(child_load);
      const auto segment_input_cap = device.defined()
          ? device.input_cap_by_size.to(options).index({state_.fixed_bsu_index}).expand({segment_ids.numel()})
          : state_.buffer_input_cap.to(options).index_select(0, segment_ids);
      const auto segment_edge_cap = edge_caps_at_level.index_select(0, segment_positions);
      if (use_device_lut) {
        const auto segment_parent_fractions = parent_fraction.index_select(0, segment_ids);
        for (int64_t count = 1; count <= state_.max_repeater_count; ++count) {
          states.push_back(segment_input_cap
                           + 0.5 * segment_edge_cap * segment_parent_fractions.select(1, count));
        }
      } else {
        const auto retained_parent_cap = 0.5 * segment_edge_cap
                                         * parent_factor.index_select(0, edge_indices)
                                               .index_select(0, segment_positions);
        const auto buffer_cap = segment_input_cap + retained_parent_cap;
        for (int64_t count = 1; count <= state_.max_repeater_count; ++count) {
          states.push_back(buffer_cap);
        }
      }
      const auto interpolated = interpolate_count_states(torch::stack(states, 1),
                                                         z_options.index_select(0, segment_ids));
      edge_input = edge_input.index_copy(0, segment_positions, interpolated);
      segment_upstream_visible_input_cap = segment_upstream_visible_input_cap.index_copy(
          0, segment_ids, interpolated);
      segment_downstream_load = segment_downstream_load.index_copy(
          0, segment_ids, child_load - 0.5 * segment_edge_cap
              * child_factor.index_select(0, edge_indices).index_select(0, segment_positions));
    }
    // The reference starts children_load at zero, reduces siblings in packed
    // edge order, and adds that sum to the node's effective cap once.
    auto children_load = torch::zeros_like(lin).index_add(0, parents, edge_input);
    lin = lin + children_load;
  }

  auto arrival_out = torch::zeros({node_count}, options);
  auto slew_out = torch::zeros({node_count}, options);
  auto segment_delay = torch::zeros({segment_count}, options);
  auto segment_output_slew = torch::zeros({segment_count}, options);
  auto segment_parent_arrival = torch::zeros({segment_count}, options);
  auto segment_parent_slew = torch::zeros({segment_count}, options);
  const auto violation_count = active_view ? active_view->segment_ids.numel() : segment_count;
  BufferTransferValues buffers{torch::zeros({segment_count}, options), torch::zeros({segment_count}, options),
      torch::zeros({segment_count}, options), torch::zeros({segment_count}, options),
      collect_buffer_drv && !zero_z_call ? torch::zeros({violation_count, state_.max_repeater_count}, options) : torch::Tensor(),
      collect_buffer_drv && !zero_z_call ? torch::zeros({violation_count, state_.max_repeater_count}, options) : torch::Tensor(),
      active_view ? active_view->segment_to_local : torch::Tensor()};
  const auto& root_indices = active_view ? active_view->root_indices : root_indices_;
  const auto& root_net_indices = active_view ? active_view->root_net_indices : root_net_indices_;
  arrival_out = arrival_out.index_copy(0, root_indices, driver_arrival.index_select(0, root_net_indices));
  slew_out = slew_out.index_copy(0, root_indices, driver_slew.index_select(0, root_net_indices));

  // Propagate each forest from roots to leaves in batches grouped by parent
  // depth.  Each child has one parent, so index_copy is a direct vectorized
  // write and does not need an edge-by-edge autograd chain.
  for (const auto& edge_indices : edge_levels) {
    if (edge_indices.numel() == 0) continue;
    const auto parents = edge_parent_index.index_select(0, edge_indices);
    const auto children = edge_child_index.index_select(0, edge_indices);
    const auto child_load = lin.index_select(0, children);
    const auto parent_slew = slew_out.index_select(0, parents);
    const auto group_segments = edge_to_segment_index_.index_select(0, edge_indices);
    const auto segment_positions = torch::nonzero(group_segments.ge(0)).reshape({-1});
    const auto edge_timing = edge_delay_slew_batch(
        edge_indices, child_load, parent_slew, z_options, device, buffers);
    if (segment_positions.numel()) {
      const auto segment_ids = group_segments.index_select(0, segment_positions);
      const auto edge_parent_arrival = arrival_out.index_select(0, parents);
      const auto edge_parent_slew = slew_out.index_select(0, parents);
      const auto edge_delay = edge_timing.first;
      const auto edge_slew = edge_timing.second;
      segment_delay = segment_delay.index_copy(0, segment_ids,
                                               edge_delay.index_select(0, segment_positions));
      segment_output_slew = segment_output_slew.index_copy(
          0, segment_ids, edge_slew.index_select(0, segment_positions));
      segment_parent_arrival = segment_parent_arrival.index_copy(
          0, segment_ids, edge_parent_arrival.index_select(0, segment_positions));
      segment_parent_slew = segment_parent_slew.index_copy(
          0, segment_ids, edge_parent_slew.index_select(0, segment_positions));
    }
    arrival_out = arrival_out.index_copy(
        0, children, arrival_out.index_select(0, parents) + edge_timing.first);
    slew_out = slew_out.index_copy(0, children, edge_timing.second);
  }
  auto arrival_in = arrival_out;
  auto slew_in = slew_out;
  auto sink_nodes = sink_node_indices_.to(options.device());
  auto buffer_input_cap = device.defined()
      ? device.input_cap_by_size.to(options).index({state_.fixed_bsu_index})
            .expand({segment_count})
      : state_.buffer_input_cap.to(options);
  finish_profile();
  return {lin, lin, effective, arrival_in, arrival_out, slew_in, slew_out,
          arrival_out.index_select(0, sink_nodes), slew_out.index_select(0, sink_nodes),
          lin.index_select(0, sink_nodes), effective.index_select(0, sink_nodes),
          topology_.sink_pin_id.to(options.device(), torch::kLong),
          topology_.sink_net_index.to(options.device(), torch::kLong),
          segment_delay, segment_output_slew, segment_upstream_visible_input_cap,
          segment_downstream_load, segment_parent_arrival, segment_parent_slew,
          buffer_input_cap, buffers.input_slew, buffers.output_load,
          buffers.delay, buffers.output_slew, buffers.slew_violation, buffers.cap_violation};
}

void SegmentCountTimingProvider::maybe_write_device_probe(
    const torch::Tensor& rise_driver_arrival, const torch::Tensor& rise_driver_slew,
    const SegmentCountTimingResult& rise, const torch::Tensor& fall_driver_arrival,
    const torch::Tensor& fall_driver_slew, const SegmentCountTimingResult& fall,
    bool partial_result) const {
  if (device_probe_written_) return;
  const auto& env = runtime_env();
  if (env.segment_device_probe_json.empty()) return;
  const char* path = env.segment_device_probe_json.c_str();

  // The diagnostic schema includes all segments.  Recompute its values once
  // when the callback used an active view, without changing the tensors or
  // autograd history consumed by production timing and action selection.
  torch::NoGradGuard no_grad;
  const auto probe_rise = partial_result
      ? forward_impl(rise_driver_arrival, rise_driver_slew, state_.z, TimingSense::Rise) : rise;
  const auto probe_fall = partial_result
      ? forward_impl(fall_driver_arrival, fall_driver_slew, state_.z, TimingSense::Fall) : fall;

  const auto& selected = env.segment_device_probe_segment_ids;
  const auto segment_count = state_.z.numel();
  const auto edge_to_segment = values_i64(topology_.edge_to_segment_id);
  const auto edge_parent = values_i64(topology_.edge_parent_compact_id);
  const auto edge_child = values_i64(topology_.edge_child_compact_id);
  const auto edge_net = values_i64(topology_.edge_net_index);
  std::vector<int64_t> edge_for_segment(static_cast<size_t>(segment_count), -1);
  for (int64_t edge = 0; edge < static_cast<int64_t>(edge_to_segment.size()); ++edge) {
    const auto segment = edge_to_segment[static_cast<size_t>(edge)];
    if (segment >= 0 && segment < segment_count && edge_for_segment[static_cast<size_t>(segment)] < 0) {
      edge_for_segment[static_cast<size_t>(segment)] = edge;
    }
  }

  const auto net_ids = values_i64(topology_.net_ids);
  const auto segment_parent = values_i64(topology_.segment_parent_node_id);
  const auto segment_child = values_i64(topology_.segment_child_node_id);
  const auto segment_parent_x = values_i64(topology_.segment_parent_x_dbu);
  const auto segment_parent_y = values_i64(topology_.segment_parent_y_dbu);
  const auto segment_child_x = values_i64(topology_.segment_child_x_dbu);
  const auto segment_child_y = values_i64(topology_.segment_child_y_dbu);
  const auto driver_pins = values_i64(topology_.driver_pin_id);
  const auto z = tensor_values(state_.z);
  const auto actual_parent_fraction = tensor_values(
      interpolate_count_states(topology_.parent_cap_fraction.to(state_.z.options()), state_.z));
  const auto actual_child_fraction = tensor_values(
      interpolate_count_states(topology_.child_cap_fraction.to(state_.z.options()), state_.z));
  const auto state_input_cap = tensor_values(state_.buffer_input_cap);
  const auto state_delay = tensor_values(state_.buffer_delay);
  const auto state_output_slew = tensor_values(state_.buffer_output_slew);

  nlohmann::ordered_json document = nlohmann::ordered_json::object();
  document["artifact"] = "segment_count_device_model_probe";
  document["artifact_version"] = 2;
  document["semantics"] = {
      {"segment_id", "Native compact segment row id in the live topology; compare rows by net/parent/child when the Python state uses a global row id."},
      {"segment_child_load", "Native node load at the child endpoint, including that endpoint's half wire capacitance."},
      {"segment_downstream_load", "Child load after removing the child endpoint half wire capacitance."},
      {"segment_upstream_visible_input_cap", "Interpolated edge input load seen at the parent before transfer."},
      {"buffer_input_slew", "Input slew at the last fixed buffer in the selected count state, interpolated over z."},
      {"buffer_output_load", "Output load queried at the last fixed buffer in the selected count state, interpolated over z."},
      {"buffer_delay", "Device LUT delay queried at the last fixed buffer, interpolated over z."},
      {"buffer_output_slew", "Device LUT output slew queried at the last fixed buffer, interpolated over z."},
  };
  document["fixed_bsu_index"] = state_.fixed_bsu_index;
  document["max_repeater_count"] = state_.max_repeater_count;
  document["selected_segment_ids"] = nlohmann::ordered_json::array();
  for (const auto id : selected) document["selected_segment_ids"].push_back(id);
  document["rows"] = nlohmann::ordered_json::array();

  const auto append_lane = [&](const char* sense, const torch::Tensor& driver_arrival,
                               const torch::Tensor& driver_slew,
                               const SegmentCountTimingResult& result) {
    const auto arrival = tensor_values(driver_arrival);
    const auto slew = tensor_values(driver_slew);
    const auto edge_r = tensor_values(topology_.edge_resistance);
    const auto edge_c = tensor_values(topology_.edge_capacitance);
    for (int64_t segment = 0; segment < segment_count; ++segment) {
      if (!selected.empty() && !selected.count(segment)) continue;
      const auto edge = edge_for_segment[static_cast<size_t>(segment)];
      if (edge < 0 || edge >= static_cast<int64_t>(edge_parent.size())) continue;
      const auto net_index = edge_net[static_cast<size_t>(edge)];
      if (net_index < 0 || net_index >= static_cast<int64_t>(net_ids.size())) continue;
      const auto parent = edge_parent[static_cast<size_t>(edge)];
      const auto child = edge_child[static_cast<size_t>(edge)];
      nlohmann::ordered_json row = nlohmann::ordered_json::object();
      row["sense"] = sense;
      row["segment_id"] = segment;
      row["global_segment_id"] = segment;
      row["net_id"] = net_ids[static_cast<size_t>(net_index)];
      row["driver_pin_id"] = driver_pins[static_cast<size_t>(net_index)];
      row["parent_node_id"] = segment_parent[static_cast<size_t>(segment)];
      row["child_node_id"] = segment_child[static_cast<size_t>(segment)];
      row["parent_x_dbu"] = segment_parent_x[static_cast<size_t>(segment)];
      row["parent_y_dbu"] = segment_parent_y[static_cast<size_t>(segment)];
      row["child_x_dbu"] = segment_child_x[static_cast<size_t>(segment)];
      row["child_y_dbu"] = segment_child_y[static_cast<size_t>(segment)];
      row["parent_compact_id"] = parent;
      row["child_compact_id"] = child;
      row["driver_arrival"] = net_index < static_cast<int64_t>(arrival.size()) ? arrival[static_cast<size_t>(net_index)] : 0.0;
      row["driver_slew"] = net_index < static_cast<int64_t>(slew.size()) ? slew[static_cast<size_t>(net_index)] : 0.0;
      row["segment_parent_arrival"] = tensor_value(result.segment_parent_arrival, segment);
      row["segment_parent_slew"] = tensor_value(result.segment_parent_slew, segment);
      row["segment_child_load"] = tensor_value(result.lin, child);
      row["segment_downstream_load"] = tensor_value(result.segment_downstream_load, segment);
      row["segment_upstream_visible_input_cap"] = tensor_value(result.segment_upstream_visible_input_cap, segment);
      row["edge_resistance"] = edge < static_cast<int64_t>(edge_r.size()) ? edge_r[static_cast<size_t>(edge)] : 0.0;
      row["edge_capacitance"] = edge < static_cast<int64_t>(edge_c.size()) ? edge_c[static_cast<size_t>(edge)] : 0.0;
      row["parent_cap_fraction"] = segment < static_cast<int64_t>(actual_parent_fraction.size())
          ? actual_parent_fraction[static_cast<size_t>(segment)] : 0.0;
      row["child_cap_fraction"] = segment < static_cast<int64_t>(actual_child_fraction.size())
          ? actual_child_fraction[static_cast<size_t>(segment)] : 0.0;
      if (topology_.segment_sub_resistance_fraction.defined()
          && topology_.segment_sub_resistance_fraction.dim() == 3
          && segment < topology_.segment_sub_resistance_fraction.size(0)
          && topology_.segment_sub_resistance_fraction.size(1) > 1) {
        row["subedge_fraction_first"] = tensor_value(
            topology_.segment_sub_resistance_fraction.index({segment, 1, 0}).reshape({1}), 0);
        row["subedge_fraction_last"] = tensor_value(
            topology_.segment_sub_resistance_fraction.index({segment, 1, 1}).reshape({1}), 0);
      }
      row["z_value"] = segment < static_cast<int64_t>(z.size()) ? z[static_cast<size_t>(segment)] : 0.0;
      row["bsu_index"] = state_.fixed_bsu_index;
      row["static_buffer_input_cap"] = segment < static_cast<int64_t>(state_input_cap.size()) ? state_input_cap[static_cast<size_t>(segment)] : 0.0;
      row["static_buffer_delay"] = segment < static_cast<int64_t>(state_delay.size()) ? state_delay[static_cast<size_t>(segment)] : 0.0;
      row["static_buffer_output_slew"] = segment < static_cast<int64_t>(state_output_slew.size()) ? state_output_slew[static_cast<size_t>(segment)] : 0.0;
      row["buffer_input_cap"] = tensor_value(result.segment_buffer_input_cap, segment);
      row["buffer_input_slew"] = tensor_value(result.segment_buffer_input_slew, segment);
      row["buffer_output_load"] = tensor_value(result.segment_buffer_output_load, segment);
      row["buffer_delay"] = tensor_value(result.segment_buffer_delay, segment);
      row["buffer_output_slew"] = tensor_value(result.segment_buffer_output_slew, segment);
      row["lut_delay"] = row["buffer_delay"];
      row["lut_output_slew"] = row["buffer_output_slew"];
      row["segment_delay"] = tensor_value(result.segment_delay, segment);
      row["segment_output_slew"] = tensor_value(result.segment_output_slew, segment);
      document["rows"].push_back(std::move(row));
    }
  };
  append_lane("rise", rise_driver_arrival, rise_driver_slew, probe_rise);
  append_lane("fall", fall_driver_arrival, fall_driver_slew, probe_fall);

  std::ofstream output(path);
  if (!output) throw std::runtime_error(std::string("cannot write segment device probe: ") + path);
  output << document.dump(2) << '\n';
  device_probe_written_ = true;
}

void SegmentCountTimingProvider::maybe_write_profile() const {
  if (!profile_.enabled || profile_written_ || profile_.path.empty()) return;
  profile_written_ = true;
  try {
    nlohmann::ordered_json document = nlohmann::ordered_json::object();
    document["artifact"] = "segment_count_timing_provider_profile";
    document["state"] = {{"z_requires_grad", state_.z.requires_grad()},
                         {"positive_segment_count", state_.z.gt(0).sum().item<int64_t>()},
                         {"topology_generation", topology_.topology_generation}};
    document["artifact_version"] = 1;
    document["profile_path"] = profile_.path;
    document["update_level"] = {
        {"calls", profile_.update_level_calls},
        {"net_rows", profile_.update_level_net_rows},
        {"target_net_rows", profile_.update_level_target_net_rows},
        {"wall_ms", profile_.update_level_wall_ms},
    };
    nlohmann::ordered_json target_net_rows = nlohmann::ordered_json::object();
    for (const auto& [net_id, count] : profile_.target_net_row_counts) {
      target_net_rows[std::to_string(net_id)] = count;
    }
    document["target_net_row_counts"] = std::move(target_net_rows);
    document["overlay_driver_caps"] = {
        {"calls", profile_.overlay_driver_caps_calls},
        {"wall_ms", profile_.overlay_driver_caps_wall_ms},
    };
    document["forward_impl"] = {
        {"calls", profile_.forward_calls},
        {"actual_z_calls", profile_.forward_actual_z_calls},
        {"zero_z_calls", profile_.forward_zero_z_calls},
        {"edge_count_total", profile_.forward_edge_count},
        {"segment_count_total", profile_.forward_segment_count},
        {"max_edge_count", profile_.forward_max_edge_count},
        {"max_segment_count", profile_.forward_max_segment_count},
        {"wall_ms", profile_.forward_wall_ms},
        {"actual_z_wall_ms", profile_.forward_actual_z_wall_ms},
        {"zero_z_wall_ms", profile_.forward_zero_z_wall_ms},
        {"rise_calls", profile_.forward_rise_calls},
        {"fall_calls", profile_.forward_fall_calls},
        {"rise_wall_ms", profile_.forward_rise_wall_ms},
        {"fall_wall_ms", profile_.forward_fall_wall_ms},
    };
    document["immutable_index_cache"] = {
        {"construction_ms", profile_.index_cache_construction_ms},
        {"edge_parent_count", edge_parent_index_.numel()},
        {"edge_level_count", edge_level_indices_.size()},
        {"root_count", root_indices_.numel()},
        {"sink_count", sink_node_indices_.numel()},
    };
    std::ofstream output(profile_.path);
    if (!output) return;
    output << document.dump(2) << '\n';
    // Refresh replaces provider instances during a flow.  Keep each lease's
    // counters so profiling the last terminal lease cannot hide window cost.
    std::ofstream history(profile_.path + ".jsonl", std::ios::app);
    if (history) history << document.dump() << '\n';
  } catch (...) {
    // Profiling is strictly diagnostic.  A missing/unwritable profile path
    // must never change the production flow's failure behavior.
  }
}

std::optional<std::vector<bool>> SegmentCountTimingProvider::fixed_count_net_mask() const {
  // Fixed counts alone do not imply ordinary GP: the B acceptance forward
  // still owns all candidate nets. Its zero-count smooth-static arrival is
  // distinct from the ordinary _NetAat fallback even when the residual is 0.
  if (!timing_active_only_ || state_.z.requires_grad() || !runtime_env().segment_fixed_count_prune) return std::nullopt;
  const auto counts = state_.z.detach().to(torch::kCPU, torch::kDouble).contiguous();
  const auto* z = counts.data_ptr<double>();
  std::vector<bool> active(nets_.size(), false);
  for (const auto& net : nets_) {
    for (const auto edge : net.edges) {
      const auto segment = edge_to_segment_ids_cpu_.at(edge);
      if (segment >= 0 && z[segment] != 0.) { active.at(net.net_index) = true; break; }
    }
  }
  return active;
}

TimingPair SegmentCountTimingProvider::overlay_driver_caps(const TimingPair& base_caps) const {
  const auto started = ProfileClock::now();
  if (profile_.enabled) ++profile_.overlay_driver_caps_calls;
  TORCH_CHECK(base_caps[0].defined() && base_caps[1].defined() && base_caps[0].dim() == 1
                  && base_caps[0].sizes() == base_caps[1].sizes(),
              "segment-count driver-cap overlay needs equal one-dimensional cap lanes");
  auto options = base_caps[0].options();
  std::optional<ActiveNetView> active_view;
  if (const auto mask = fixed_count_net_mask()) {
    std::vector<int64_t> active_nets;
    for (size_t net = 0; net < mask->size(); ++net) if ((*mask)[net]) active_nets.push_back(net);
    if (active_nets.empty()) {
      if (profile_.enabled) profile_.overlay_driver_caps_wall_ms +=
          std::chrono::duration<double, std::milli>(ProfileClock::now() - started).count();
      return base_caps;
    }
    active_view = build_active_net_view(active_nets);
  }
  const auto* view = active_view ? &*active_view : nullptr;
  auto zeros = torch::zeros({topology_.net_ids.numel()}, options);
  const auto rise_result = forward_impl(zeros, zeros, state_.z, TimingSense::Rise, false, view, false);
  const auto fall_result = forward_impl(zeros, zeros, state_.z, TimingSense::Fall, false, view, false);
  auto roots = (view ? view->root_indices : root_indices_).to(options.device());
  auto drivers = view ? topology_.driver_pin_id.index_select(0, view->root_net_indices) : topology_.driver_pin_id;
  drivers = drivers.to(options.device(), torch::kLong);
  // The zero-count provider must preserve the exact static Elmore root cap.
  // Rise and fall use separate pin-capacitance lanes in Python's live
  // provider, so compute and residualize each phase independently.  The
  // residual keeps z=0 exact while leaving the z delta differentiable.
  const auto zero_z = torch::zeros_like(state_.z).detach();
  const auto rise_zero = forward_impl(zeros, zeros, zero_z, TimingSense::Rise, true, view, false);
  const auto fall_zero = forward_impl(zeros, zeros, zero_z, TimingSense::Fall, true, view, false);
  auto rise_delta = rise_result.lin.index_select(0, roots).to(options)
                    - rise_zero.lin.index_select(0, roots).to(options);
  auto fall_delta = fall_result.lin.index_select(0, roots).to(options)
                    - fall_zero.lin.index_select(0, roots).to(options);
  auto rise_loads = base_caps[0].index_select(0, drivers) + rise_delta;
  auto fall_loads = base_caps[1].index_select(0, drivers) + fall_delta;
  auto rise = base_caps[0].index_copy(0, drivers, rise_loads);
  auto fall = base_caps[1].index_copy(0, drivers, fall_loads);
  if (profile_.enabled) {
    profile_.overlay_driver_caps_wall_ms +=
        std::chrono::duration<double, std::milli>(ProfileClock::now() - started).count();
  }
  return {rise, fall};
}

TimingLanes SegmentCountTimingProvider::update_level(const SparseTimingLevel& level,
                                                     const TimingLanes& lanes,
                                                     const TimingPair& delays,
                                                     const TimingPair& impulses,
                                                     const TimingLanes& base) const {
  const auto started = ProfileClock::now();
  if (profile_.enabled) ++profile_.update_level_calls;
  const auto finish_profile = [&]() {
    if (profile_.enabled) {
      profile_.update_level_wall_ms +=
          std::chrono::duration<double, std::milli>(ProfileClock::now() - started).count();
    }
  };
  (void)impulses;
  if (!state_pin_.defined() || !pin_net_.defined() || !level.net.numel()) {
    finish_profile();
    return base;
  }
  const auto state_pins = HostInt64Span::view(level.pins);
  const auto level_nets = HostInt64Span::view(level.net);
  const auto& pin_nets = pin_net_cpu_;
  const auto fixed_mask = fixed_count_net_mask();
  const int64_t level_rows = level.net.size(0);
  if (profile_.enabled) {
    profile_.update_level_net_rows += static_cast<std::uint64_t>(level_rows);
  }
  std::vector<int64_t> rows, net_indices, sink_indices, source_states;
  rows.reserve(static_cast<size_t>(level_rows));
  net_indices.reserve(static_cast<size_t>(level_rows));
  sink_indices.reserve(static_cast<size_t>(level_rows));
  source_states.reserve(static_cast<size_t>(level_rows));
  for (int64_t row = 0; row < level_rows; ++row) {
    const auto source_state = level_nets[2 * row], sink_state = level_nets[2 * row + 1];
    if (source_state < 0 || sink_state < 0 || source_state >= state_pins.numel
        || sink_state >= state_pins.numel) continue;
    const auto source_pin = state_pins[source_state];
    const auto sink_pin = state_pins[sink_state];
    if (source_pin < 0 || sink_pin < 0 || source_pin >= static_cast<int64_t>(pin_nets.size())
        || sink_pin >= static_cast<int64_t>(pin_nets.size())) continue;
    const auto physical_net_id = pin_nets[static_cast<size_t>(sink_pin)];
    if (profile_.enabled && !profile_.target_net_ids.empty()) {
      if (profile_.target_net_ids.count(physical_net_id)) {
        ++profile_.update_level_target_net_rows;
        ++profile_.target_net_row_counts[physical_net_id];
      }
    }
    const int64_t net_idx = lookup_net_index(physical_net_id);
    const int64_t sink_idx = lookup_sink_index(sink_pin);
    if (net_idx < 0 || sink_idx < 0) continue;
    if (fixed_mask && !fixed_mask->at(static_cast<size_t>(net_idx))) continue;
    rows.push_back(row);
    source_states.push_back(source_state);
    net_indices.push_back(net_idx);
    sink_indices.push_back(sink_idx);
  }
  if (rows.empty()) {
    finish_profile();
    return base;
  }
  auto options = lanes[0].options();
  auto row_index = torch::tensor(rows, torch::TensorOptions().dtype(torch::kLong).device(options.device()));
  // Every net owns a disjoint RC tree.  Keep the complete trees (including
  // sibling loads) for this callback, and pass the original sparse source
  // tensors through both actual-z and zero-z forwards.  The full forest is
  // retained as an A/B reference through ACTIVE_SUBGRAPH=0.
  auto active_net_indices = net_indices;
  std::sort(active_net_indices.begin(), active_net_indices.end());
  active_net_indices.erase(std::unique(active_net_indices.begin(), active_net_indices.end()), active_net_indices.end());
  const auto callback_view = build_active_net_view(active_net_indices);
  const auto& env = runtime_env();
  const auto* active_view_ptr = env.segment_active_subgraph ? &callback_view : nullptr;
  auto driver_arrival = topology_.driver_arrival.to(options);
  auto driver_slew = topology_.driver_slew.to(options);
  auto fall_driver_arrival_fallback = topology_.driver_fall_arrival.defined()
      ? topology_.driver_fall_arrival.to(options) : driver_arrival;
  auto fall_driver_slew_fallback = topology_.driver_fall_slew.defined()
      ? topology_.driver_fall_slew.to(options) : driver_slew;

  // Match SparseNetProvider: slew belongs to a physical driver, shared by
  // all of its launch states and sink rows. index_copy with repeated net ids
  // has the same forward values but multiplies the source VJP by fanout.
  std::vector<int64_t> source_pin_ids;
  source_pin_ids.reserve(source_states.size());
  for (const auto source : source_states) source_pin_ids.push_back(state_pins.at(source));
  const auto source_index = torch::tensor(source_states, row_index.options());
  const auto source_pin_index = torch::tensor(source_pin_ids, row_index.options());
  const auto drivers = topology_.driver_pin_id.to(row_index.options());
  const auto gather_physical_slew = [&](int lane) {
    auto physical = scatter_slew_max(torch::zeros({static_cast<int64_t>(pin_nets.size())}, options),
        source_pin_index, lanes[lane].index_select(0, source_index).to(options));
    return physical.index_select(0, drivers);
  };
  const bool use_physical_snapshot = env.segment_use_physical_driver_snapshot;
  // Arrival transfer is translation invariant. Evaluate with zero AAT, as
  // Python does, and let the static row retain each launch state's own AAT.
  const auto zero_arrival = torch::zeros_like(driver_arrival);
  const auto rise_driver_arrival = use_physical_snapshot ? driver_arrival : zero_arrival;
  const auto fall_driver_arrival = use_physical_snapshot ? fall_driver_arrival_fallback : zero_arrival;
  const auto rise_driver_slew = use_physical_snapshot ? driver_slew : gather_physical_slew(2);
  const auto fall_driver_slew = use_physical_snapshot ? fall_driver_slew_fallback : gather_physical_slew(3);
  auto rise = forward_impl(rise_driver_arrival, rise_driver_slew, state_.z, TimingSense::Rise,
                           false, active_view_ptr);
  auto fall = forward_impl(fall_driver_arrival, fall_driver_slew, state_.z, TimingSense::Fall,
                           false, active_view_ptr);
  // Take the worse phase per physical repeater before summing chains/nets.
  const auto& callback_segments = callback_view.segment_ids;
  const auto callback_violations = [&](const torch::Tensor& values) {
    return active_view_ptr ? values : values.index_select(0, callback_segments);
  };
  virtual_buffer_drv_[0] = virtual_buffer_drv_[0] + torch::maximum(
      callback_violations(rise.buffer_slew_violation), callback_violations(fall.buffer_slew_violation)).sum();
  virtual_buffer_drv_[1] = virtual_buffer_drv_[1] + torch::maximum(
      callback_violations(rise.buffer_cap_violation), callback_violations(fall.buffer_cap_violation)).sum();
  auto zero_z = torch::zeros_like(state_.z).detach();
  // Only z is detached for the zero-count baseline.  Its driver timing still
  // depends on upstream counts and must remain in the same autograd graph.
  auto rise_zero = forward_impl(rise_driver_arrival, rise_driver_slew, zero_z,
                                 TimingSense::Rise, true, active_view_ptr);
  auto fall_zero = forward_impl(fall_driver_arrival, fall_driver_slew, zero_z,
                                 TimingSense::Fall, true, active_view_ptr);
  maybe_write_device_probe(rise_driver_arrival, rise_driver_slew, rise,
                           fall_driver_arrival, fall_driver_slew, fall,
                           active_view_ptr != nullptr);
  auto sink_index = torch::tensor(sink_indices, row_index.options());
  TimingLanes physical_static;
  if (smooth_static_arrivals_) {
    // SparseNetProvider evaluates physical static timing with zero AAT and
    // include_self=True, residualizes it, then adds each launch state's AAT.
    // The zero contributes to LSE for short wires and to their delay VJP.
    // Reduce each physical arc once; repeated launch rows must not add extra
    // terms to that LSE. Use the same native lanes kernel as Python.
    const auto pins = topology_.sink_pin_id.index_select(0, sink_index);
    auto zeros = torch::zeros({row_index.numel()}, options);
    physical_static = timing_lanes_native(torch::arange(row_index.numel(), row_index.options()),
        {zeros, zeros, zeros, zeros},
        {delays[0].index_select(0, pins).to(options), delays[1].index_select(0, pins).to(options),
         base[2].index_select(0, row_index), base[3].index_select(0, row_index)},
        true, aggregation_tau_ps_);
  }
  auto result = base;
  // Python residualizes before adding the static lane. This keeps z=0
  // bit-exact, even when the dynamic and static values have different scales.
  TimingLanes current{rise.sink_arrival, fall.sink_arrival, rise.sink_slew, fall.sink_slew};
  TimingLanes zero{rise_zero.sink_arrival, fall_zero.sink_arrival, rise_zero.sink_slew, fall_zero.sink_slew};
  for (int lane = 0; lane < 4; ++lane) {
    auto value = current[lane].index_select(0, sink_index);
    auto baseline = zero[lane].index_select(0, sink_index);
    const bool physical_arrival = lane < 2 && smooth_static_arrivals_;
    auto static_value = physical_arrival ? physical_static[lane] : base[lane].index_select(0, row_index);
    auto residual = static_value + (value - baseline);
    if (lane >= 2) residual = residual.clamp_min(0);
    auto finite = torch::isfinite(value) & torch::isfinite(baseline);
    auto updated = torch::where(finite, residual, static_value);
    if (physical_arrival) updated = updated + lanes[lane].index_select(0, source_index);
    result[lane] = base[lane].index_copy(0, row_index, updated);
  }
  finish_profile();
  return result;
}

}  // namespace ecc_placeopt::ops
