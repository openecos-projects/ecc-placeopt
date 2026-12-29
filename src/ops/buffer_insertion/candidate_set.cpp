// Segment buffer candidates and the candidate-expanded RC forest for the
// diff_opt candidate lane (P7 refactor, decision 48). Behavior follows:
//   real_design_adapter.build_buffering_nets_from_pydb (live topology branch,
//     clock exclusion, driver-rooted tree view)                  :289-1021
//   buffering_state_builder._native_candidate_net_filter          :657-776
//   buffering_state_builder._generate_candidates_from_nets,
//     _contextual_candidate, _downstream_sink_pin_ids, _bounded_candidates
//   candidates.sample_buffer_candidates
//   segment_count_packer.cpp pack_candidate_topology, build_net_plan,
//     expand_candidate_plan, without pybind types
// The Python per-net dicts, the record normalization and the dict payload
// are replaced by BufferCandidate/CandidateNet and PackedCandidateTopology.

#include <ecc_placeopt/ops/buffer_insertion/candidate_set.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace ecc_placeopt::ops {

std::vector<double> rebuffer_site_ratios(double length_dbu, bool child_is_pin) {
  if (!(length_dbu > 0.0)) return {};
  const double near_parent = std::min(0.01, 1.0 / length_dbu);
  if (child_is_pin) return {near_parent, 0.5};
  return {near_parent, 0.5, 1.0 - near_parent};
}

PackedCandidateTopology PackedCandidateTopology::to(torch::Device device) const {
  auto copy = *this;
  for (auto* value : {&copy.net_ids, &copy.net_topo_start, &copy.net_edge_start, &copy.net_sink_start,
       &copy.flat_topo_node_id, &copy.edge_start, &copy.net_flat_topo_sort, &copy.pin_fa, &copy.flat_pin_to,
       &copy.node_level, &copy.node_net_index, &copy.edge_parent_node_id, &copy.edge_child_node_id,
       &copy.edge_parent_compact_id, &copy.edge_child_compact_id, &copy.edge_net_index,
       &copy.edge_resistance, &copy.edge_capacitance, &copy.node_capacitance, &copy.driver_arrival, &copy.driver_slew,
       &copy.sink_node_id, &copy.sink_net_index, &copy.sink_pin_id, &copy.driver_pin_id,
       &copy.candidate_node_id, &copy.candidate_net_id, &copy.net_candidate_start, &copy.flat_candidate_by_net,
       &copy.candidate_parent_node_id, &copy.candidate_child_node_id, &copy.candidate_split_ratio,
       &copy.static_rc_edge_mask}) {
    if (value->defined()) *value = value->to(device);
  }
  return copy;
}


namespace {

std::vector<int64_t> long_vector(const torch::Tensor& t) {
  auto v = t.detach().cpu().to(torch::kLong).contiguous();
  return std::vector<int64_t>(v.data_ptr<int64_t>(), v.data_ptr<int64_t>() + v.numel());
}

std::vector<double> double_vector(const torch::Tensor& t) {
  auto v = t.detach().cpu().to(torch::kDouble).contiguous();
  return std::vector<double>(v.data_ptr<double>(), v.data_ptr<double>() + v.numel());
}

/// Python round(): ties to even.
int64_t py_round(double value) { return static_cast<int64_t>(std::nearbyint(value)); }

/// Topology slices and node coordinates of the live (frozen) timing topology.
struct LiveTopology {
  std::vector<int64_t> topo, topo_start, pin_fa;
  std::vector<double> node_x, node_y, node_x_dbu, node_y_dbu;
  bool has(int64_t node) const { return node >= 0 && node < static_cast<int64_t>(node_x.size()); }
};

/// A driver-rooted net tree from the live topology
/// (_driver_rooted_live_topology_view), plus BFS depths
/// (build_timing_rooted_tree_view, used by _contextual_candidate).
struct RootedNet {
  int64_t net_id = -1, driver_pin_id = -1;
  std::vector<int64_t> sink_pin_ids;  ///< ascending
  std::map<int64_t, std::vector<int64_t>> children;  ///< sorted children
  std::unordered_map<int64_t, int64_t> depth;
  std::unordered_map<int64_t, std::pair<int64_t, int64_t>> coord_dbu;  ///< node -> (x, y) DBU
};

/// build_buffering_nets_from_pydb for one net with the live topology. Returns
/// false for nets the adapter skips.
bool build_rooted_net(const CandidateSetInputs& in, const LiveTopology& live, int64_t net_id, RootedNet& net) {
  const auto& start = *in.flat_net2pin_start;
  const auto& flat = *in.flat_net2pin;
  if (net_id < 0 || net_id + 1 >= static_cast<int64_t>(start.size())) return false;
  const int64_t begin = start[net_id], end = start[net_id + 1];
  if (begin < 0 || end <= begin || end > static_cast<int64_t>(flat.size())) return false;
  std::vector<int64_t> pins(flat.begin() + begin, flat.begin() + end);
  if (pins.size() <= 1) return false;
  const int64_t driver = net_id < static_cast<int64_t>(in.net2driver->size()) ? (*in.net2driver)[net_id] : -1;
  if (driver < 0 || std::find(pins.begin(), pins.end(), driver) == pins.end()) return false;
  // build_topology_edges: the net's slice (net order equals slice order) and
  // the parent of each topology node.
  if (net_id + 1 >= static_cast<int64_t>(live.topo_start.size())) return false;
  const int64_t tb = live.topo_start[net_id], te = live.topo_start[net_id + 1];
  if (tb < 0 || te < tb || te > static_cast<int64_t>(live.topo.size())) return false;
  std::set<int64_t> nodes(pins.begin(), pins.end());
  std::vector<std::pair<int64_t, int64_t>> edges;
  for (int64_t offset = tb; offset < te; ++offset) {
    const int64_t node = live.topo[offset];
    const int64_t parent = node >= 0 && node < static_cast<int64_t>(live.pin_fa.size()) ? live.pin_fa[node] : -1;
    if (parent >= 0) edges.emplace_back(parent, node);
  }
  // live_timing_topology: the driver must be a topology root.
  if (driver >= static_cast<int64_t>(live.pin_fa.size()) || live.pin_fa[driver] >= 0) return false;
  std::unordered_map<int64_t, int64_t> parent_of;
  for (const auto& [parent, child] : edges) {
    nodes.insert(parent);
    nodes.insert(child);
    if (child == driver || parent_of.count(child)) return false;
    parent_of.emplace(child, parent);
    net.children[parent].push_back(child);
  }
  if (!nodes.count(driver) || parent_of.size() != nodes.size() - 1) return false;
  for (const auto node : nodes) net.children.try_emplace(node);
  for (auto& [node, list] : net.children) std::sort(list.begin(), list.end());
  // Coordinates: topology DBU values exist for every live node; nets with a
  // missing or non-finite coordinate are skipped (missing_dbu_coordinate).
  for (const auto node : nodes) {
    if (!live.has(node) || !std::isfinite(live.node_x_dbu[node]) || !std::isfinite(live.node_y_dbu[node])) return false;
    net.coord_dbu.emplace(node, std::make_pair(py_round(live.node_x_dbu[node]), py_round(live.node_y_dbu[node])));
  }
  // DFS reachability (the rooted view rejects disconnected trees).
  std::vector<int64_t> stack{driver};
  std::unordered_set<int64_t> visited;
  while (!stack.empty()) {
    const auto node = stack.back();
    stack.pop_back();
    if (!visited.insert(node).second) return false;
    for (auto it = net.children[node].rbegin(); it != net.children[node].rend(); ++it) stack.push_back(*it);
  }
  if (visited.size() != nodes.size()) return false;
  // BFS depths over the undirected tree, sorted neighbors, from the driver.
  net.depth[driver] = 0;
  std::deque<int64_t> queue{driver};
  while (!queue.empty()) {
    const auto node = queue.front();
    queue.pop_front();
    for (const auto child : net.children[node]) {
      net.depth[child] = net.depth[node] + 1;
      queue.push_back(child);
    }
  }
  net.net_id = net_id;
  net.driver_pin_id = driver;
  std::set<int64_t> sinks(pins.begin(), pins.end());
  sinks.erase(driver);
  net.sink_pin_ids.assign(sinks.begin(), sinks.end());
  return true;
}

/// _native_candidate_net_filter: the driver must root its live slice.
bool native_net_accepted(const LiveTopology& live, const CandidateSetInputs& in, int64_t net_id) {
  const auto& start = *in.flat_net2pin_start;
  if (net_id < 0 || net_id + 1 >= static_cast<int64_t>(start.size())) return false;
  if (net_id + 1 >= static_cast<int64_t>(live.topo_start.size())) return false;
  const int64_t begin = start[net_id], end = start[net_id + 1];
  const int64_t driver = net_id < static_cast<int64_t>(in.net2driver->size()) ? (*in.net2driver)[net_id] : -1;
  const int64_t tb = live.topo_start[net_id], te = live.topo_start[net_id + 1];
  if (end - begin <= 1) return false;
  if (begin < 0 || end < begin || end > static_cast<int64_t>(in.flat_net2pin->size())) return false;
  bool has_driver = false;
  for (int64_t i = begin; i < end; ++i) has_driver |= (*in.flat_net2pin)[i] == driver;
  if (driver < 0 || !has_driver) return false;
  if (tb < 0 || te <= tb || te > static_cast<int64_t>(live.topo.size())) return false;
  if (driver >= static_cast<int64_t>(live.pin_fa.size()) || live.pin_fa[driver] >= 0) return false;
  bool driver_in_slice = false;
  for (int64_t i = tb; i < te; ++i) {
    const auto node = live.topo[i];
    if (node < 0 || node >= static_cast<int64_t>(live.pin_fa.size())) return false;
    driver_in_slice |= node == driver;
  }
  return driver_in_slice;
}

std::vector<BufferCandidate> sample_net_candidates(
    const RootedNet& net, int64_t max_per_segment, CandidateSitePolicy policy) {
  const bool rebuffer = policy == CandidateSitePolicy::RebufferSites;
  // Rebuffer sites that round onto the same branch point remain distinct.
  std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, double>, BufferCandidate> by_site;
  for (const auto& [parent, children] : net.children) {
    for (const auto child : children) {
      const auto [px, py] = net.coord_dbu.at(parent);
      const auto [cx, cy] = net.coord_dbu.at(child);
      const double length = std::hypot(static_cast<double>(px) - static_cast<double>(cx),
                                       static_cast<double>(py) - static_cast<double>(cy));
      if (length <= 0.0) continue;
      const auto ratios = rebuffer
          ? rebuffer_site_ratios(length, std::binary_search(net.sink_pin_ids.begin(), net.sink_pin_ids.end(), child))
          : std::vector<double>{};
      const auto count = rebuffer ? static_cast<int64_t>(ratios.size()) : max_per_segment;
      for (int64_t split = 1; split <= count; ++split) {
        const double ratio = rebuffer ? ratios[split - 1]
                                     : static_cast<double>(split) / static_cast<double>(max_per_segment + 1);
        const int64_t x = py_round(static_cast<double>(px) + (static_cast<double>(cx) - static_cast<double>(px)) * ratio);
        const int64_t y = py_round(static_cast<double>(py) + (static_cast<double>(cy) - static_cast<double>(py)) * ratio);
        if (!rebuffer && ((x == px && y == py) || (x == cx && y == cy))) continue;
        BufferCandidate candidate;
        candidate.net_id = net.net_id;
        candidate.parent_node_id = parent;
        candidate.child_node_id = child;
        candidate.split_index = split;
        candidate.split_ratio = ratio;
        candidate.x_dbu = x;
        candidate.y_dbu = y;
        const auto key = rebuffer ? std::make_tuple(x, y, parent, child, ratio)
                                  : std::make_tuple(x, y, int64_t{0}, int64_t{0}, 0.0);
        by_site.emplace(key, std::move(candidate));
      }
    }
  }
  std::vector<BufferCandidate> result;
  result.reserve(by_site.size());
  for (auto& [key, candidate] : by_site) result.push_back(std::move(candidate));
  return result;
}

/// _downstream_sink_pin_ids: sinks in the subtree of `child`, memoized bottom-up
/// with a prebuilt `sink_set` hoisted once per net (zero per-call O(F) hash rebuilds).
const std::vector<int64_t>& downstream_sinks(
    const RootedNet& net, const std::unordered_set<int64_t>& sink_set, int64_t child,
    std::unordered_map<int64_t, std::vector<int64_t>>& cache) {
  if (auto it = cache.find(child); it != cache.end()) return it->second;
  // Iterative post-order traversal computes every uncached descendant once.
  std::vector<std::pair<int64_t, bool>> stack{{child, false}};
  std::unordered_set<int64_t> active;
  while (!stack.empty()) {
    const auto [node, expanded] = stack.back();
    stack.pop_back();
    if (cache.count(node)) continue;
    if (!expanded) {
      if (!active.insert(node).second) continue;
      stack.emplace_back(node, true);
      if (auto cit = net.children.find(node); cit != net.children.end()) {
        for (const auto ch : cit->second) {
          if (!cache.count(ch)) stack.emplace_back(ch, false);
        }
      }
    } else {
      std::vector<int64_t> found;
      if (sink_set.count(node)) found.push_back(node);
      if (auto cit = net.children.find(node); cit != net.children.end()) {
        for (const auto ch : cit->second) {
          if (auto dit = cache.find(ch); dit != cache.end()) {
            found.insert(found.end(), dit->second.begin(), dit->second.end());
          }
        }
      }
      std::sort(found.begin(), found.end());
      found.erase(std::unique(found.begin(), found.end()), found.end());
      cache.emplace(node, std::move(found));
    }
  }
  return cache.at(child);
}

// ---- pack_candidate_topology (segment_count_packer.cpp) ----------------

struct NetPlan {
  int64_t net_id = -1, driver_pin_id = -1;
  std::vector<int64_t> topo_nodes;
  std::vector<int64_t> edge_parent, edge_child;
  std::vector<double> edge_resistance, edge_capacitance, node_capacitance;
  std::vector<int64_t> sink_node_id;
  std::vector<int64_t> compact_to_original, topo_compact, compact_parent;
  std::vector<int64_t> compact_flat_pin_to_start, compact_flat_pin_to;
  std::unordered_map<int64_t, int64_t> compact_local_by_original;
  std::vector<double> compact_node_capacitance, compact_edge_resistance, compact_edge_capacitance;
  std::vector<int64_t> sink_local_id;
  bool valid = true;
};

struct PackInputs {
  const CandidateSetInputs& in;
  const LiveTopology& live;
  std::vector<double> pin_cap;
  double denominator;
};

/// build_net_plan (candidate mode: segment fields are not needed).
NetPlan build_net_plan(const PackInputs& p, int64_t net_id) {
  const auto& in = p.in;
  NetPlan plan;
  plan.net_id = net_id;
  const auto& start = *in.flat_net2pin_start;
  const int64_t begin = start[net_id], end = start[net_id + 1];
  std::vector<int64_t> net_pins((*in.flat_net2pin).begin() + begin, (*in.flat_net2pin).begin() + end);
  plan.driver_pin_id = (*in.net2driver)[net_id];
  std::unordered_set<int64_t> node_set(net_pins.begin(), net_pins.end());
  std::unordered_map<int64_t, int64_t> parent_by_node;
  std::unordered_map<int64_t, std::vector<int64_t>> children;
  for (int64_t offset = p.live.topo_start[net_id]; offset < p.live.topo_start[net_id + 1]; ++offset) {
    const int64_t node = p.live.topo[offset];
    node_set.insert(node);
    const int64_t parent = p.live.pin_fa[node];
    if (parent >= 0) {
      node_set.insert(parent);
      if (node == plan.driver_pin_id || parent_by_node.count(node)) throw std::runtime_error("malformed candidate net topology");
      parent_by_node.emplace(node, parent);
      children[parent].push_back(node);
    }
  }
  if (!node_set.count(plan.driver_pin_id) || parent_by_node.size() != node_set.size() - 1) {
    throw std::runtime_error("malformed candidate net topology");
  }
  for (const auto node : node_set) children.try_emplace(node);
  for (auto& item : children) std::sort(item.second.begin(), item.second.end());
  std::vector<int64_t> stack{plan.driver_pin_id};
  std::unordered_set<int64_t> visited;
  while (!stack.empty()) {
    const auto node = stack.back();
    stack.pop_back();
    if (!visited.insert(node).second) throw std::runtime_error("malformed candidate net topology");
    plan.topo_nodes.push_back(node);
    const auto& list = children[node];
    for (auto it = list.rbegin(); it != list.rend(); ++it) stack.push_back(*it);
  }
  if (visited.size() != node_set.size()) throw std::runtime_error("malformed candidate net topology");
  for (const auto node : plan.topo_nodes) {
    if (!p.live.has(node) || !std::isfinite(p.live.node_x[node]) || !std::isfinite(p.live.node_y[node])
        || !std::isfinite(p.live.node_x_dbu[node]) || !std::isfinite(p.live.node_y_dbu[node])) {
      throw std::runtime_error("candidate net topology has a missing coordinate");
    }
  }
  std::unordered_set<int64_t> sink_set;
  for (const auto pin : net_pins) {
    if (pin != plan.driver_pin_id) sink_set.insert(pin);
  }
  for (const auto node : plan.topo_nodes) {
    double cap = 0.0;
    if (node >= 0 && node < static_cast<int64_t>(p.pin_cap.size()) && std::isfinite(p.pin_cap[node]) && p.pin_cap[node] >= 0.0) {
      cap = p.pin_cap[node];
    }
    if (sink_set.count(node)) {
      const int64_t instance = (*in.pin2node)[node];
      if (instance >= in.num_movable_nodes + in.num_terminals) {
        cap = 0.0;
      } else if (node >= static_cast<int64_t>(p.pin_cap.size()) || !std::isfinite(p.pin_cap[node]) || p.pin_cap[node] < 0.0) {
        throw std::runtime_error("missing sink pin capacitance for a candidate net");
      } else {
        cap = p.pin_cap[node];
      }
    }
    plan.node_capacitance.push_back(cap);
  }
  for (const auto parent : plan.topo_nodes) {
    for (const auto child : children[parent]) {
      plan.edge_parent.push_back(parent);
      plan.edge_child.push_back(child);
      const double length_um = (std::abs(p.live.node_x[parent] - p.live.node_x[child])
                                + std::abs(p.live.node_y[parent] - p.live.node_y[child])) / p.denominator;
      plan.edge_resistance.push_back(length_um * in.r_unit);
      plan.edge_capacitance.push_back(length_um * in.c_unit);
    }
  }
  for (const auto pin : net_pins) {
    if (pin != plan.driver_pin_id) plan.sink_node_id.push_back(pin);
  }
  return plan;
}

struct ExpandedPlan {
  NetPlan plan;
  std::vector<int64_t> candidate_index, candidate_local_node;
};

/// expand_candidate_plan for segment candidates.
ExpandedPlan expand_candidate_plan(const NetPlan& original, const std::vector<const BufferCandidate*>& specs) {
  ExpandedPlan result;
  result.plan.net_id = original.net_id;
  result.plan.driver_pin_id = original.driver_pin_id;
  std::unordered_map<int64_t, std::vector<int64_t>> children;
  std::unordered_map<int64_t, std::pair<double, double>> edge_rc;
  std::unordered_map<int64_t, double> node_cap;
  std::unordered_set<int64_t> node_set;
  for (size_t i = 0; i < original.topo_nodes.size(); ++i) {
    const auto node = original.topo_nodes[i];
    node_set.insert(node);
    node_cap[node] = original.node_capacitance[i];
    children[node] = {};
  }
  for (size_t e = 0; e < original.edge_parent.size(); ++e) {
    children[original.edge_parent[e]].push_back(original.edge_child[e]);
    edge_rc[original.edge_child[e]] = {original.edge_resistance[e], original.edge_capacitance[e]};
  }
  std::unordered_map<int64_t, std::vector<const BufferCandidate*>> by_parent;
  for (const auto* spec : specs) by_parent[spec->parent_node_id].push_back(spec);
  std::unordered_set<int64_t> synthetic_ids;
  std::unordered_map<int64_t, int64_t> node_of_candidate;
  for (auto& [parent, edge_specs] : by_parent) {
    std::unordered_map<int64_t, std::vector<const BufferCandidate*>> by_child;
    for (const auto* spec : edge_specs) by_child[spec->child_node_id].push_back(spec);
    auto& list = children.at(parent);
    std::unordered_map<int64_t, size_t> child_pos;
    if (by_child.size() > 4u && list.size() > 4u) {
      child_pos.reserve(list.size() * 2u + 4u);
      for (size_t i = 0; i < list.size(); ++i) child_pos.emplace(list[i], i);
    }
    for (auto& [child, child_specs] : by_child) {
      size_t list_idx = list.size();
      if (!child_pos.empty()) {
        auto pit = child_pos.find(child);
        if (pit != child_pos.end()) list_idx = pit->second;
      } else {
        auto child_it = std::find(list.begin(), list.end(), child);
        if (child_it != list.end()) list_idx = static_cast<size_t>(child_it - list.begin());
      }
      if (list_idx >= list.size()) throw std::runtime_error("candidate segment edge is absent from topology");
      std::sort(child_specs.begin(), child_specs.end(), [](const auto* a, const auto* b) {
        return a->split_ratio != b->split_ratio ? a->split_ratio < b->split_ratio : a->candidate_id < b->candidate_id;
      });
      std::vector<int64_t> split_nodes;
      for (const auto* spec : child_specs) {
        int64_t synthetic = spec->synthetic_node_id;
        if (synthetic >= 0 || !synthetic_ids.insert(synthetic).second) {
          synthetic = -1 - spec->candidate_id;
          while (node_set.count(synthetic) || !synthetic_ids.insert(synthetic).second) --synthetic;
        }
        split_nodes.push_back(synthetic);
        node_set.insert(synthetic);
        node_cap[synthetic] = 0.0;
        node_of_candidate[spec->candidate_id] = synthetic;
      }
      list[list_idx] = split_nodes.front();
      for (size_t i = 0; i < split_nodes.size(); ++i) children[split_nodes[i]] = {i + 1 < split_nodes.size() ? split_nodes[i + 1] : child};
      const auto [r, c] = edge_rc.at(child);
      double previous = 0.0;
      for (size_t i = 0; i < split_nodes.size(); ++i) {
        const double fraction = child_specs[i]->split_ratio - previous;
        edge_rc[split_nodes[i]] = {r * fraction, c * fraction};
        previous = child_specs[i]->split_ratio;
      }
      edge_rc[child] = {r * (1.0 - previous), c * (1.0 - previous)};
    }
  }
  std::vector<int64_t> stack{original.driver_pin_id};
  std::unordered_set<int64_t> visited;
  while (!stack.empty()) {
    const auto node = stack.back();
    stack.pop_back();
    if (!visited.insert(node).second) throw std::runtime_error("candidate-expanded topology contains a cycle");
    result.plan.topo_nodes.push_back(node);
    const auto& list = children.at(node);
    for (auto it = list.rbegin(); it != list.rend(); ++it) stack.push_back(*it);
  }
  if (visited.size() != node_set.size()) throw std::runtime_error("candidate-expanded topology is disconnected from its driver root");
  // Child-first compact allocation: a node, then its children in order.
  auto& local = result.plan.compact_local_by_original;
  for (const auto node : result.plan.topo_nodes) {
    if (!local.count(node)) {
      local[node] = static_cast<int64_t>(local.size());
      result.plan.compact_to_original.push_back(node);
    }
    for (const auto child : children[node]) {
      if (!local.count(child)) {
        local[child] = static_cast<int64_t>(local.size());
        result.plan.compact_to_original.push_back(child);
      }
    }
  }
  for (const auto node : result.plan.topo_nodes) result.plan.topo_compact.push_back(local.at(node));
  const size_t count = result.plan.compact_to_original.size();
  result.plan.compact_parent.assign(count, -1);
  result.plan.compact_edge_resistance.assign(count, 0.0);
  result.plan.compact_edge_capacitance.assign(count, 0.0);
  result.plan.compact_flat_pin_to_start.push_back(0);
  for (size_t l = 0; l < count; ++l) {
    const auto node = result.plan.compact_to_original[l];
    result.plan.compact_node_capacitance.push_back(node_cap[node]);
    for (const auto child : children[node]) {
      const auto child_local = local.at(child);
      result.plan.compact_parent[child_local] = static_cast<int64_t>(l);
      result.plan.compact_flat_pin_to.push_back(child_local);
      const auto [r, c] = edge_rc.at(child);
      result.plan.compact_edge_resistance[child_local] = r;
      result.plan.compact_edge_capacitance[child_local] = c;
    }
    result.plan.compact_flat_pin_to_start.push_back(static_cast<int64_t>(result.plan.compact_flat_pin_to.size()));
  }
  for (const auto parent : result.plan.topo_nodes) {
    for (const auto child : children[parent]) {
      result.plan.edge_parent.push_back(parent);
      result.plan.edge_child.push_back(child);
    }
  }
  for (const auto sink : original.sink_node_id) {
    result.plan.sink_node_id.push_back(sink);
    result.plan.sink_local_id.push_back(local.at(sink));
  }
  for (const auto* spec : specs) {
    result.candidate_index.push_back(spec->candidate_id);
    result.candidate_local_node.push_back(local.at(node_of_candidate.at(spec->candidate_id)));
  }
  return result;
}

torch::Tensor to_long(const std::vector<int64_t>& values) {
  return torch::tensor(values, torch::kLong);
}

PackedCandidateTopology pack(const PackInputs& p, const CandidateSet& set) {
  std::map<int64_t, std::vector<const BufferCandidate*>> specs_by_net;
  for (const auto& candidate : set.candidates) specs_by_net[candidate.net_id].push_back(&candidate);
  std::vector<ExpandedPlan> plans;
  for (const auto& [net_id, specs] : specs_by_net) plans.push_back(expand_candidate_plan(build_net_plan(p, net_id), specs));
  const auto dtype = p.in.pin_capacitance.scalar_type();
  std::vector<int64_t> net_ids, net_topo_start, net_edge_start, net_sink_start, flat_topo, edge_start, topo_sort, pin_fa,
      flat_pin_to, edge_parent, edge_child, edge_parent_compact, edge_child_compact, edge_net, sink_node, sink_net, sink_pin,
      driver_pin, net_candidate_start, flat_candidate_by_net, node_level, node_net_index;
  std::vector<double> edge_r, edge_c, node_c;
  std::vector<int64_t> candidate_node(set.candidates.size(), -1), candidate_net(set.candidates.size(), -1);
  int64_t node_base = 0, edge_base = 0, sink_base = 0, candidate_offset = 0;
  for (size_t n = 0; n < plans.size(); ++n) {
    const auto& expanded = plans[n];
    const auto& plan = expanded.plan;
    net_ids.push_back(plan.net_id);
    net_topo_start.push_back(node_base);
    net_edge_start.push_back(edge_base);
    net_sink_start.push_back(sink_base);
    driver_pin.push_back(plan.driver_pin_id);
    net_candidate_start.push_back(candidate_offset);
    for (const auto* spec : specs_by_net.at(plan.net_id)) {
      flat_candidate_by_net.push_back(spec->candidate_id);
      ++candidate_offset;
    }
    std::vector<int64_t> local_level(plan.compact_to_original.size(), 0);
    for (size_t l = 0; l < plan.compact_to_original.size(); ++l) {
      const auto original = plan.compact_to_original[l];
      const auto parent = plan.compact_parent[l];
      local_level[l] = parent < 0 ? 0 : local_level[static_cast<size_t>(parent)] + 1;
      flat_topo.push_back(original);
      edge_start.push_back(edge_base + plan.compact_flat_pin_to_start[l]);
      pin_fa.push_back(parent < 0 ? -1 : node_base + parent);
      node_level.push_back(local_level[l]);
      node_net_index.push_back(static_cast<int64_t>(n));
      node_c.push_back(plan.compact_node_capacitance[l]);
      edge_r.push_back(plan.compact_edge_resistance[l]);
      edge_c.push_back(plan.compact_edge_capacitance[l]);
    }
    for (const auto l : plan.topo_compact) topo_sort.push_back(node_base + l);
    for (const auto l : plan.compact_flat_pin_to) flat_pin_to.push_back(node_base + l);
    for (size_t e = 0; e < plan.edge_parent.size(); ++e) {
      edge_parent.push_back(plan.edge_parent[e]);
      edge_child.push_back(plan.edge_child[e]);
      edge_parent_compact.push_back(node_base + plan.compact_local_by_original.at(plan.edge_parent[e]));
      edge_child_compact.push_back(node_base + plan.compact_local_by_original.at(plan.edge_child[e]));
      edge_net.push_back(static_cast<int64_t>(n));
    }
    for (size_t s = 0; s < plan.sink_node_id.size(); ++s) {
      sink_node.push_back(node_base + plan.sink_local_id[s]);
      sink_net.push_back(plan.net_id);
      sink_pin.push_back(plan.sink_node_id[s]);
    }
    for (size_t i = 0; i < expanded.candidate_index.size(); ++i) {
      candidate_node[expanded.candidate_index[i]] = node_base + expanded.candidate_local_node[i];
      candidate_net[expanded.candidate_index[i]] = plan.net_id;
    }
    node_base += static_cast<int64_t>(plan.compact_to_original.size());
    edge_base += static_cast<int64_t>(plan.edge_parent.size());
    sink_base += static_cast<int64_t>(plan.sink_node_id.size());
  }
  net_topo_start.push_back(node_base);
  net_edge_start.push_back(edge_base);
  net_sink_start.push_back(sink_base);
  net_candidate_start.push_back(candidate_offset);
  edge_start.push_back(edge_base);
  PackedCandidateTopology out;
  out.net_ids = to_long(net_ids);
  out.net_topo_start = to_long(net_topo_start);
  out.net_edge_start = to_long(net_edge_start);
  out.net_sink_start = to_long(net_sink_start);
  out.flat_topo_node_id = to_long(flat_topo);
  out.edge_start = to_long(edge_start);
  out.net_flat_topo_sort = to_long(topo_sort);
  out.pin_fa = to_long(pin_fa);
  out.flat_pin_to = to_long(flat_pin_to);
  out.node_level = to_long(node_level);
  out.node_net_index = to_long(node_net_index);
  out.edge_parent_node_id = to_long(edge_parent);
  out.edge_child_node_id = to_long(edge_child);
  out.edge_parent_compact_id = to_long(edge_parent_compact);
  out.edge_child_compact_id = to_long(edge_child_compact);
  out.edge_net_index = to_long(edge_net);
  out.edge_resistance = torch::tensor(edge_r, torch::kDouble).to(dtype);
  out.edge_capacitance = torch::tensor(edge_c, torch::kDouble).to(dtype);
  out.node_capacitance = torch::tensor(node_c, torch::kDouble).to(dtype);
  out.driver_arrival = torch::full({static_cast<int64_t>(net_ids.size())}, p.in.default_driver_arrival, torch::TensorOptions().dtype(dtype));
  out.driver_slew = torch::full({static_cast<int64_t>(net_ids.size())}, p.in.default_driver_slew, torch::TensorOptions().dtype(dtype));
  out.sink_node_id = to_long(sink_node);
  out.sink_net_index = to_long(sink_net);
  out.sink_pin_id = to_long(sink_pin);
  out.driver_pin_id = to_long(driver_pin);
  out.candidate_node_id = to_long(candidate_node);
  out.candidate_net_id = to_long(candidate_net);
  out.topology_generation = p.in.topology_generation;
  std::vector<int64_t> candidate_parent, candidate_child;
  std::vector<double> candidate_ratio;
  for (const auto& candidate : set.candidates) {
    candidate_parent.push_back(candidate.parent_node_id);
    candidate_child.push_back(candidate.child_node_id);
    candidate_ratio.push_back(candidate.split_ratio);
  }
  out.candidate_parent_node_id = to_long(candidate_parent);
  out.candidate_child_node_id = to_long(candidate_child);
  out.candidate_split_ratio = torch::tensor(candidate_ratio, torch::kDouble);
  out.net_candidate_start = to_long(net_candidate_start);
  out.flat_candidate_by_net = to_long(flat_candidate_by_net);
  return out;
}

}  // namespace

CandidateSet build_candidate_set(const CandidateSetInputs& in) {
  LiveTopology live{long_vector(in.net_flat_topo_sort), long_vector(in.net_flat_topo_sort_start), long_vector(in.pin_fa),
                    double_vector(in.node_x), double_vector(in.node_y), double_vector(in.node_x_dbu), double_vector(in.node_y_dbu)};
  // Excluded nets: native clock nets, nets of STA clock pins, dont_touch nets,
  // and bidirectional (INOUT/TRISTATE) or multi-driver nets.
  std::unordered_set<int64_t> excluded;
  if (in.clock_net_names && in.net_names && !in.clock_net_names->empty()) {
    const std::unordered_set<std::string> names(in.clock_net_names->begin(), in.clock_net_names->end());
    for (size_t i = 0; i < in.net_names->size(); ++i) {
      if (names.count((*in.net_names)[i])) excluded.insert(static_cast<int64_t>(i));
    }
  }
  if (in.clock_pins && in.pin2net) {
    for (const auto pin : *in.clock_pins) {
      if (pin >= 0 && static_cast<size_t>(pin) < in.pin2net->size()) {
        excluded.insert((*in.pin2net)[pin]);
      }
    }
  }
  if (in.dont_touch_net_names && in.net_names && !in.dont_touch_net_names->empty()) {
    const std::unordered_set<std::string> names(in.dont_touch_net_names->begin(),
                                                in.dont_touch_net_names->end());
    for (size_t i = 0; i < in.net_names->size(); ++i) {
      if (names.count((*in.net_names)[i])) excluded.insert(static_cast<int64_t>(i));
    }
  }
  if (in.dont_touch_net_ids) {
    for (const auto nid : *in.dont_touch_net_ids) excluded.insert(static_cast<int64_t>(nid));
  }
  auto iequals_ascii = [](std::string_view a, std::string_view b) -> bool {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (std::toupper(static_cast<unsigned char>(a[i])) !=
          static_cast<unsigned char>(b[i])) {
        return false;
      }
    }
    return true;
  };
  auto has_inout_or_multi_driver = [&](int64_t net_id) -> bool {
    if (!in.pin_direct || !in.flat_net2pin || !in.flat_net2pin_start) return false;
    if (net_id < 0 || static_cast<size_t>(net_id + 1) >= in.flat_net2pin_start->size()) return false;
    const auto begin = (*in.flat_net2pin_start)[net_id];
    const auto end = (*in.flat_net2pin_start)[net_id + 1];
    int out_cnt = 0;
    for (auto idx = begin; idx < end; ++idx) {
      const auto pid = (*in.flat_net2pin)[idx];
      if (pid < 0 || static_cast<size_t>(pid) >= in.pin_direct->size()) continue;
      const std::string_view dir = (*in.pin_direct)[static_cast<size_t>(pid)];
      if (iequals_ascii(dir, "INOUT") || iequals_ascii(dir, "TRISTATE") ||
          iequals_ascii(dir, "OUTPUT_TRISTATE")) {
        return true;
      }
      if (iequals_ascii(dir, "OUTPUT")) {
        if (++out_cnt > 1) return true;
      }
    }
    return false;
  };
  // Bound eager per-candidate downstream sink materialization to moderate fanout (<= 128 sinks):
  // on high-fanout nets (e.g., 20k-265k sinks on spine Steiner trees), eager materialization
  // requires O(F^2) time and multi-GB memory; build_buffer_commit_request resolves active
  // high-fanout candidates lazily from `CandidateSet::packed` in O(|subtree|).
  constexpr size_t kMaxEagerDownstreamFanout = 128u;
  CandidateSet set;
  const int64_t num_nets = static_cast<int64_t>(in.flat_net2pin_start->size()) - 1;
  std::vector<int64_t> net_index_of_candidate;
  for (int64_t net_id = 0; net_id < num_nets; ++net_id) {
    if (excluded.count(net_id) || has_inout_or_multi_driver(net_id)) continue;
    RootedNet net;
    if (!build_rooted_net(in, live, net_id, net)) continue;
    if (!native_net_accepted(live, in, net_id)) continue;
    auto local = sample_net_candidates(net, in.max_candidates_per_segment, in.candidate_site_policy);
    if (local.empty()) continue;
    const bool eager_downstream = (net.sink_pin_ids.size() <= kMaxEagerDownstreamFanout);
    std::unordered_set<int64_t> sink_set;
    std::unordered_map<int64_t, std::vector<int64_t>> downstream_cache;
    if (eager_downstream) {
      sink_set.reserve(net.sink_pin_ids.size() * 2u + 4u);
      sink_set.insert(net.sink_pin_ids.begin(), net.sink_pin_ids.end());
    }
    const int64_t net_row = static_cast<int64_t>(set.nets.size());
    set.nets.push_back({net_id, (*in.net_names)[net_id], net.driver_pin_id, (*in.pin_names)[net.driver_pin_id]});
    for (auto& candidate : local) {
      candidate.candidate_id = static_cast<int64_t>(set.candidates.size());
      // _bounded_candidates: segment candidates take decreasing synthetic ids.
      candidate.synthetic_node_id = -1 - candidate.candidate_id;
      candidate.tree_depth = net.depth.at(candidate.parent_node_id);
      if (eager_downstream) {
        candidate.downstream_pin_ids =
            downstream_sinks(net, sink_set, candidate.child_node_id, downstream_cache);
      }
      set.candidates.push_back(std::move(candidate));
      net_index_of_candidate.push_back(net_row);
    }
  }
  set.candidate_net_index = to_long(net_index_of_candidate);
  // pack_candidate_topology divides lengths by dbu * scale_factor.
  const PackInputs p{in, live, double_vector(in.pin_capacitance), in.dbu * in.scale_factor};
  set.packed = pack(p, set);
  return set;
}

void refresh_candidate_set(CandidateSet& set, const CandidateSetInputs& in) {
  TORCH_CHECK(in.net_flat_topo_sort.defined() && in.net_flat_topo_sort_start.defined()
                  && in.pin_fa.defined(),
              "candidate refresh needs a live topology");
  TORCH_CHECK(in.node_x.defined() && in.node_y.defined() && in.node_x_dbu.defined()
                  && in.node_y_dbu.defined(),
              "candidate refresh needs live node coordinates");
  TORCH_CHECK(in.pin_capacitance.defined(), "candidate refresh needs current pin capacitance");
  for (std::size_t row = 0; row < set.candidates.size(); ++row) {
    TORCH_CHECK(set.candidates[row].candidate_id == static_cast<int64_t>(row),
                "candidate refresh requires dense stable candidate ids");
  }
  // Keep the candidate identity and row order from the original owner.  This
  // deliberately avoids sample_net_candidates' coordinate de-duplication,
  // which can add/drop rows after sizing moves pin offsets by one DBU.
  refresh_candidate_coordinates(set, in.node_x_dbu, in.node_y_dbu);
  const LiveTopology live{long_vector(in.net_flat_topo_sort), long_vector(in.net_flat_topo_sort_start),
                          long_vector(in.pin_fa), double_vector(in.node_x), double_vector(in.node_y),
                          double_vector(in.node_x_dbu), double_vector(in.node_y_dbu)};
  const PackInputs p{in, live, double_vector(in.pin_capacitance), in.dbu * in.scale_factor};
  TORCH_CHECK(std::isfinite(p.denominator) && p.denominator > 0.0,
              "candidate refresh needs a positive DBU scale denominator");
  set.packed = pack(p, set);
  TORCH_CHECK(set.packed.candidate_node_id.numel() == static_cast<int64_t>(set.candidates.size()),
              "candidate refresh changed the retained candidate row count");
}

void refresh_candidate_coordinates(CandidateSet& set, const torch::Tensor& node_x_dbu, const torch::Tensor& node_y_dbu) {
  const auto x = double_vector(node_x_dbu), y = double_vector(node_y_dbu);
  for (auto& candidate : set.candidates) {
    const double r = candidate.split_ratio;
    candidate.x_dbu = py_round((1.0 - r) * x.at(candidate.parent_node_id) + r * x.at(candidate.child_node_id));
    candidate.y_dbu = py_round((1.0 - r) * y.at(candidate.parent_node_id) + r * y.at(candidate.child_node_id));
  }
}

}  // namespace ecc_placeopt::ops
