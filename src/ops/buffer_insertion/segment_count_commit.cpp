// Projection of Route-B integer counts to typed ECC-Tools actions.

#include <ecc_placeopt/ops/buffer_insertion/segment_count_commit.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <tuple>
#include <vector>

namespace ecc_placeopt::ops {
namespace {

int64_t projected_count(double value, int64_t max_count, double min_z_to_insert) {
  if (!std::isfinite(value) || value <= 0.0 || value < min_z_to_insert) return 0;
  const auto rounded = static_cast<int64_t>(std::nearbyint(value));
  return std::max<int64_t>(1, std::min<int64_t>(max_count, rounded));
}

const std::string& require_name(const std::vector<std::string>& names, int64_t id, const char* kind) {
  if (id < 0 || id >= static_cast<int64_t>(names.size())) {
    throw std::invalid_argument(std::string("segment-count projection has an out-of-range ") + kind + " id");
  }
  return names[static_cast<size_t>(id)];
}

}  // namespace

int64_t transfer_segment_count_state(
    const SegmentCountTopology& old_topology, const SegmentCountState& old_state,
    SegmentCountTopology& new_topology, SegmentCountState& new_state) {
  TORCH_CHECK(old_state.z.defined() && new_state.z.defined()
                  && old_state.z.dim() == 1 && new_state.z.dim() == 1,
              "segment-count retention needs one-dimensional z tensors");
  TORCH_CHECK(old_state.z.numel() == old_topology.segment_ids.numel()
                  && new_state.z.numel() == new_topology.segment_ids.numel(),
              "segment-count retention state/topology size mismatch");
  TORCH_CHECK(old_topology.segment_net_id.numel() == old_state.z.numel()
                  && old_topology.segment_parent_node_id.numel() == old_state.z.numel()
                  && old_topology.segment_child_node_id.numel() == old_state.z.numel()
                  && old_topology.segment_parent_x_dbu.numel() == old_state.z.numel()
                  && old_topology.segment_parent_y_dbu.numel() == old_state.z.numel()
                  && old_topology.segment_child_x_dbu.numel() == old_state.z.numel()
                  && old_topology.segment_child_y_dbu.numel() == old_state.z.numel()
                  && new_topology.segment_net_id.numel() == new_state.z.numel()
                  && new_topology.segment_parent_node_id.numel() == new_state.z.numel()
                  && new_topology.segment_child_node_id.numel() == new_state.z.numel()
                  && new_topology.segment_parent_x_dbu.numel() == new_state.z.numel()
                  && new_topology.segment_parent_y_dbu.numel() == new_state.z.numel()
                  && new_topology.segment_child_x_dbu.numel() == new_state.z.numel()
                  && new_topology.segment_child_y_dbu.numel() == new_state.z.numel(),
              "segment-count retention identity metadata has the wrong size");

  const auto old_net = old_topology.segment_net_id.to(torch::kCPU, torch::kLong).contiguous();
  const auto old_parent = old_topology.segment_parent_node_id.to(torch::kCPU, torch::kLong).contiguous();
  const auto old_child = old_topology.segment_child_node_id.to(torch::kCPU, torch::kLong).contiguous();
  const auto new_net = new_topology.segment_net_id.to(torch::kCPU, torch::kLong).contiguous();
  const auto new_parent = new_topology.segment_parent_node_id.to(torch::kCPU, torch::kLong).contiguous();
  const auto new_child = new_topology.segment_child_node_id.to(torch::kCPU, torch::kLong).contiguous();
  const auto old_px = old_topology.segment_parent_x_dbu.to(torch::kCPU, torch::kLong).contiguous();
  const auto old_py = old_topology.segment_parent_y_dbu.to(torch::kCPU, torch::kLong).contiguous();
  const auto old_cx = old_topology.segment_child_x_dbu.to(torch::kCPU, torch::kLong).contiguous();
  const auto old_cy = old_topology.segment_child_y_dbu.to(torch::kCPU, torch::kLong).contiguous();
  const auto new_px = new_topology.segment_parent_x_dbu.to(torch::kCPU, torch::kLong).contiguous();
  const auto new_py = new_topology.segment_parent_y_dbu.to(torch::kCPU, torch::kLong).contiguous();
  const auto new_cx = new_topology.segment_child_x_dbu.to(torch::kCPU, torch::kLong).contiguous();
  const auto new_cy = new_topology.segment_child_y_dbu.to(torch::kCPU, torch::kLong).contiguous();
  std::map<std::tuple<int64_t, int64_t, int64_t>, int64_t> old_row;
  using CoordinateKey = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>;
  std::map<CoordinateKey, std::vector<int64_t>> old_rows_by_geometry;
  for (int64_t row = 0; row < old_state.z.numel(); ++row) {
    old_row.emplace(std::make_tuple(old_net[row].item<int64_t>(), old_parent[row].item<int64_t>(), old_child[row].item<int64_t>()), row);
    old_rows_by_geometry[std::make_tuple(old_net[row].item<int64_t>(), old_px[row].item<int64_t>(),
                                         old_py[row].item<int64_t>(), old_cx[row].item<int64_t>(),
                                         old_cy[row].item<int64_t>())].push_back(row);
  }
  const auto old_z = old_state.z.detach().cpu();
  std::vector<int64_t> retained_rows, source_rows;
  int64_t retained = 0;
  std::set<int64_t> used_old_rows;
  torch::NoGradGuard guard;
  for (int64_t row = 0; row < new_state.z.numel(); ++row) {
    const auto key = std::make_tuple(new_net[row].item<int64_t>(), new_parent[row].item<int64_t>(), new_child[row].item<int64_t>());
    const auto it = old_row.find(key);
    int64_t old_index = -1;
    if (it != old_row.end() && !used_old_rows.count(it->second)) {
      old_index = it->second;
    } else {
      // Flute may rebuild a Steiner node with a new transient node id while
      // keeping the same physical segment endpoints.  Python's frozen-net
      // payload retains that row across the refresh; use the DBU geometry as
      // the equivalent stable identity before giving up the count.
      const auto geometry = std::make_tuple(new_net[row].item<int64_t>(), new_px[row].item<int64_t>(),
                                            new_py[row].item<int64_t>(), new_cx[row].item<int64_t>(),
                                            new_cy[row].item<int64_t>());
      const auto geometry_it = old_rows_by_geometry.find(geometry);
      if (geometry_it != old_rows_by_geometry.end()) {
        for (const auto candidate : geometry_it->second) {
          if (!used_old_rows.count(candidate)) {
            old_index = candidate;
            break;
          }
        }
      }
    }
    if (old_index < 0) continue;
    retained_rows.push_back(row);
    source_rows.push_back(old_index);
    used_old_rows.insert(old_index);
    ++retained;
  }
  if (retained) new_state.z.index_copy_(0, torch::tensor(retained_rows, torch::kLong).to(new_state.z.device()),
      old_z.index_select(0, torch::tensor(source_rows, torch::kLong)).to(new_state.z.options()));
  return retained;
}

BufferCommitRequest build_segment_count_commit_request(
    const SegmentCountCommitContext& context, int64_t iteration,
    const std::string& reason, bool commit_enabled) {
  TORCH_CHECK(context.topology && context.state, "segment-count projection needs topology and state");
  const auto& topology = *context.topology;
  const auto& state = *context.state;
  TORCH_CHECK(state.z.defined() && state.z.dim() == 1, "segment-count projection needs one-dimensional z");
  TORCH_CHECK(state.max_repeater_count >= 1, "segment-count projection max count must be positive");
  TORCH_CHECK(state.z.numel() == topology.segment_ids.numel(), "segment-count projection state/topology size mismatch");
  TORCH_CHECK(topology.segment_net_id.numel() == state.z.numel()
                  && topology.segment_parent_node_id.numel() == state.z.numel()
                  && topology.segment_child_node_id.numel() == state.z.numel()
                  && topology.segment_parent_x_dbu.numel() == state.z.numel()
                  && topology.segment_parent_y_dbu.numel() == state.z.numel()
                  && topology.segment_child_x_dbu.numel() == state.z.numel()
                  && topology.segment_child_y_dbu.numel() == state.z.numel(),
              "segment-count projection segment metadata has the wrong size");

  if (context.fixed_buffer_master.empty()) throw std::invalid_argument("segment-count projection needs a fixed buffer master");

  const auto segment_count = state.z.numel();
  const auto z = state.z.detach().to(torch::kCPU, torch::kDouble).contiguous();
  const auto net_ids = topology.segment_net_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto parent = topology.segment_parent_node_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto child = topology.segment_child_node_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto px = (topology.segment_parent_x_dbu_real.defined()
                       && topology.segment_parent_x_dbu_real.numel() == segment_count
                     ? topology.segment_parent_x_dbu_real.detach().to(torch::kCPU, torch::kDouble)
                     : topology.segment_parent_x_dbu.detach().to(torch::kCPU, torch::kDouble)).contiguous();
  const auto py = (topology.segment_parent_y_dbu_real.defined()
                       && topology.segment_parent_y_dbu_real.numel() == segment_count
                     ? topology.segment_parent_y_dbu_real.detach().to(torch::kCPU, torch::kDouble)
                     : topology.segment_parent_y_dbu.detach().to(torch::kCPU, torch::kDouble)).contiguous();
  const auto cx = (topology.segment_child_x_dbu_real.defined()
                       && topology.segment_child_x_dbu_real.numel() == segment_count
                     ? topology.segment_child_x_dbu_real.detach().to(torch::kCPU, torch::kDouble)
                     : topology.segment_child_x_dbu.detach().to(torch::kCPU, torch::kDouble)).contiguous();
  const auto cy = (topology.segment_child_y_dbu_real.defined()
                       && topology.segment_child_y_dbu_real.numel() == segment_count
                     ? topology.segment_child_y_dbu_real.detach().to(torch::kCPU, torch::kDouble)
                     : topology.segment_child_y_dbu.detach().to(torch::kCPU, torch::kDouble)).contiguous();

  // Compact forest children and sink rows are enough to recover the subtree
  // load partition for every original segment edge.
  const auto edge_parent = topology.edge_parent_compact_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto edge_child = topology.edge_child_compact_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto edge_to_segment = topology.edge_to_segment_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto node_level = topology.node_level.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto sink_nodes = topology.sink_node_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto sink_pins = topology.sink_pin_id.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto topo_net_ids = topology.net_ids.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto drivers = topology.driver_pin_id.detach().to(torch::kCPU, torch::kLong).contiguous();

  const double* z_ptr = z.data_ptr<double>();
  const int64_t* net_ids_ptr = net_ids.data_ptr<int64_t>();
  const int64_t* parent_ptr = parent.data_ptr<int64_t>();
  const int64_t* child_ptr = child.data_ptr<int64_t>();
  const double* px_ptr = px.data_ptr<double>();
  const double* py_ptr = py.data_ptr<double>();
  const double* cx_ptr = cx.data_ptr<double>();
  const double* cy_ptr = cy.data_ptr<double>();
  const int64_t* edge_parent_ptr = edge_parent.data_ptr<int64_t>();
  const int64_t* edge_child_ptr = edge_child.data_ptr<int64_t>();
  const int64_t* edge_to_segment_ptr = edge_to_segment.data_ptr<int64_t>();
  const int64_t* node_level_ptr = node_level.data_ptr<int64_t>();
  const int64_t* sink_nodes_ptr = sink_nodes.data_ptr<int64_t>();
  const int64_t* sink_pins_ptr = sink_pins.data_ptr<int64_t>();
  const int64_t* topo_net_ids_ptr = topo_net_ids.data_ptr<int64_t>();
  const int64_t* drivers_ptr = drivers.data_ptr<int64_t>();

  std::vector<std::vector<int64_t>> children(static_cast<size_t>(topology.node_capacitance.numel()));
  std::vector<int64_t> edge_of_segment(static_cast<size_t>(segment_count), -1);
  const int64_t edge_count = edge_parent.numel();
  for (int64_t edge = 0; edge < edge_count; ++edge) {
    children[static_cast<size_t>(edge_parent_ptr[edge])].push_back(edge_child_ptr[edge]);
    const int64_t seg = edge_to_segment_ptr[edge];
    if (seg >= 0 && seg < segment_count && edge_of_segment[static_cast<size_t>(seg)] < 0) {
      edge_of_segment[static_cast<size_t>(seg)] = edge;
    }
  }
  std::unordered_map<int64_t, std::vector<int64_t>> sinks_by_node;
  sinks_by_node.reserve(static_cast<size_t>(sink_nodes.numel()) * 2u + 4u);
  for (int64_t row = 0; row < sink_nodes.numel(); ++row) {
    sinks_by_node[sink_nodes_ptr[row]].push_back(sink_pins_ptr[row]);
  }
  std::unordered_map<int64_t, int64_t> net_row_by_id;
  net_row_by_id.reserve(static_cast<size_t>(topo_net_ids.numel()) * 2u + 4u);
  for (int64_t row = 0; row < topo_net_ids.numel(); ++row) {
    net_row_by_id[topo_net_ids_ptr[row]] = row;
  }

  BufferCommitRequest request;
  request.mode = "segment";
  request.iteration = iteration;
  request.reason = reason;
  request.commit_enabled = commit_enabled;
  for (int64_t segment = 0; segment < segment_count; ++segment) {
    const auto count = projected_count(z_ptr[segment], state.max_repeater_count, context.min_z_to_insert);
    if (!count) continue;
    const auto net_id = net_ids_ptr[segment];
    const auto net_name = require_name(context.net_names, net_id, "net");
    const auto net_row = net_row_by_id.at(net_id);
    const auto driver_pin = drivers_ptr[net_row];
    const auto driver_name = require_name(context.pin_names, driver_pin, "driver pin");

    // Look up the compact edge in O(1) and walk the child subtree to collect all sink
    // pin names moved behind each inserted repeater.
    const int64_t segment_edge = edge_of_segment[static_cast<size_t>(segment)];
    TORCH_CHECK(segment_edge >= 0, "segment-count projection lost its segment edge");
    const auto child_compact = edge_child_ptr[segment_edge];
    std::vector<int64_t> downstream;
    std::vector<int64_t> stack{child_compact};
    std::unordered_set<int64_t> visited;
    while (!stack.empty()) {
      const auto node = stack.back(); stack.pop_back();
      if (!visited.insert(node).second) continue;
      if (auto it = sinks_by_node.find(node); it != sinks_by_node.end()) downstream.insert(downstream.end(), it->second.begin(), it->second.end());
      if (node >= 0 && node < static_cast<int64_t>(children.size())) stack.insert(stack.end(), children[node].begin(), children[node].end());
    }
    std::sort(downstream.begin(), downstream.end());
    downstream.erase(std::unique(downstream.begin(), downstream.end()), downstream.end());
    TORCH_CHECK(!downstream.empty(), "segment-count projection has no downstream load pins");

    const double x0 = px_ptr[segment], y0 = py_ptr[segment];
    const double x1 = cx_ptr[segment], y1 = cy_ptr[segment];
    const double dx = x1 - x0, dy = y1 - y0;
    const double x_length = std::abs(dx), y_length = std::abs(dy);
    const double total_length = x_length + y_length;
    const auto tree_depth = node_level_ptr[edge_parent_ptr[segment_edge]];
    for (int64_t index = 0; index < count; ++index) {
      const auto ratio = static_cast<double>(index + 1) / static_cast<double>(count + 1);
      python_interface::BufferAction action;
      action.action_kind = "buffer_insert";
      action.net_name = net_name;
      action.driver_pin_name = driver_name;
      action.buffer_master_name = context.fixed_buffer_master;
      // Match Python's `_rectilinear_equal_spaced_coordinate`: the compact
      // Flute edge is represented as an x-then-y Manhattan path, so equal
      // spacing is measured by Manhattan distance rather than a straight-line
      // interpolation between the two endpoint coordinates.
      double projected_x = x0;
      double projected_y = y0;
      if (total_length > 0.0) {
        const double distance = std::min(1.0, std::max(0.0, ratio)) * total_length;
        if (distance <= x_length || y_length <= 0.0) {
          const double direction = x_length <= 0.0 ? 0.0 : dx / x_length;
          projected_x = x0 + direction * std::min(distance, x_length);
        } else {
          const double direction = dy / y_length;
          projected_x = x1;
          projected_y = y0 + direction * (distance - x_length);
        }
      }
      action.x = static_cast<int32_t>(std::nearbyint(projected_x));
      action.y = static_cast<int32_t>(std::nearbyint(projected_y));
      action.segment_tree_depth = static_cast<int32_t>(tree_depth);
      action.segment_parent_node_id = static_cast<int32_t>(parent_ptr[segment]);
      action.segment_child_node_id = static_cast<int32_t>(child_ptr[segment]);
      action.segment_split_ratio = ratio;
      action.load_pin_names.reserve(downstream.size());
      for (const auto pin : downstream) action.load_pin_names.push_back(require_name(context.pin_names, pin, "load pin"));
      request.actions.push_back(std::move(action));
    }
  }
  request.action_digest = buffer_commit_action_digest(request.actions);
  return request;
}

}  // namespace ecc_placeopt::ops
