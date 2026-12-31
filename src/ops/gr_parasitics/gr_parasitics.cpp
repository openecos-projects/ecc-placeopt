// Native boundary of GRParasiticsOp/RouteSnapshot/RCParameters. The electrical
// prepare_tree traversal is preserved from the copied route_tree.cpp; binding
// objects are replaced by owning vectors, tensors and an explicit pin mapping.
#include <ecc_placeopt/ops/gr_parasitics/gr_parasitics.h>
#include <ecc_placeopt/sha256.h>

#include "src/spef_tree.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <limits>
#include <regex>
#include <set>
#include <stdexcept>

namespace ecc_placeopt::ops {
namespace {
int mapped(const std::map<std::string, int32_t>& names, const std::string& name) {
  auto found = names.find(name);
  return found == names.end() ? -1 : found->second;
}
void checkOffsets(const std::vector<int32_t>& offsets, int count, int end) {
    if (offsets.size() != static_cast<size_t>(count + 1) || offsets.front() != 0 ||
        offsets.back() != end || !std::is_sorted(offsets.begin(), offsets.end())) {
        throw std::runtime_error("Malformed GR net CSR offsets");
    }
}

struct Edge {
    int from, to, raw;
    double resistance, capacitance;
};

GRRouteSnapshot prepare_tree(const XplaceTimingRoutePack& route, const GRRCParameters& rc,
                             const GRPinMapping& mapping, torch::ScalarType dtype) {
  const auto& pyPinNet = mapping.pin_net;
  const auto& drivers = mapping.driver_pin;
  const auto& eligible = mapping.eligible_nets;
  const auto& pinNames = mapping.pin_names;
  const auto& netNames = mapping.net_names;
  const auto& r = rc.resistance_per_um;
  const auto& c = rc.capacitance_per_um;
  const auto& via = rc.via_resistance;
  const auto& names = route.net_names;
  const auto& pins = route.pin_names;
  const auto& rawNet = route.vertex_net;
  const auto& layer = route.vertex_layer;
  const auto& x = route.vertex_x_dbu;
  const auto& y = route.vertex_y_dbu;
  const auto& from = route.edge_from;
  const auto& to = route.edge_to;
  const auto& kind = route.edge_kind;
  const auto& vstart = route.net_vertex_start;
  const auto& estart = route.net_edge_start;
  const auto& status = route.net_status;
  const auto& pinVertex = route.pin_vertex;
  const auto& pinNet = route.pin_net;
  const auto& pinDriver = route.pin_is_driver;
  const auto& pinLayer = route.pin_access_layer;
  const auto& physicalLayer = route.pin_physical_layer;
  const auto& pinX = route.pin_x_dbu;
  const auto& pinY = route.pin_y_dbu;
    const double dbu = route.dbu_per_micron;
    const int V = rawNet.size(), E = from.size(), N = names.size(), P = pyPinNet.size();
    if (!std::isfinite(dbu) || dbu <= 0 || drivers.size() != eligible.size() ||
        r.size() != c.size() || via.size() + 1 != r.size() || layer.size() != rawNet.size() ||
        x.size() != rawNet.size() || y.size() != rawNet.size() || from.size() != to.size() ||
        kind.size() != from.size() || status.size() != names.size() ||
        pinNet.size() != pins.size() || pinVertex.size() != pins.size() ||
        pinDriver.size() != pins.size() || pinLayer.size() != pins.size() ||
        physicalLayer.size() != pins.size() || pinX.size() != pins.size() || pinY.size() != pins.size()) {
        throw std::runtime_error("GR pack domain/shape/unit mismatch");
    }
    checkOffsets(vstart, N, V);
    checkOffsets(estart, N, E);
    std::vector<std::vector<int>> netPins(N), adjacency;
    std::vector<bool> routedVertex(V, false), localAccessConnected(V, false);
    for (int p = 0; p < static_cast<int>(pins.size()); ++p) {
        if (pinNet[p] < 0 || pinNet[p] >= N) throw std::runtime_error("GR pin net out of range");
        netPins[pinNet[p]].push_back(p);
    }
    for (int e = 0; e < E; ++e) {
        if (from[e] < 0 || from[e] >= V || to[e] < 0 || to[e] >= V ||
            from[e] == to[e] || rawNet[from[e]] != rawNet[to[e]]) {
            throw std::runtime_error("Invalid GR edge connectivity");
        }
        routedVertex[from[e]] = routedVertex[to[e]] = true;
    }
    std::vector<int32_t> pinMap(P, -1), gridMap(P, -1), oldToNew(V, -1);
    std::vector<int32_t> vertexNet, vertexLayer, parent, topo, topoStart{0}, roots, netIds;
    std::vector<int32_t> edgeParent, edgeChild;
    std::vector<double> xy, incomingR, wireCap, edgeR, edgeC;
    std::vector<int> covered(eligible.size(), 0), mappedPins(P, 0);
    std::vector<Edge> graph;
    std::vector<bool> used;
    Params::Json loopEdges = Params::Json::array();
    int attachmentCount = 0, attachmentVias = 0, gridAccessVias = 0;
    double attachmentLength = 0, attachmentResistance = 0, attachmentCap = 0;
    auto vertex = [&](int net, int metal, double px, double py) {
        if (parent.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("GR electrical vertices exceed int32 capacity");
        }
        int id = parent.size();
        vertexNet.push_back(net); vertexLayer.push_back(metal);
        xy.push_back(px); xy.push_back(py);
        parent.push_back(-2); incomingR.push_back(0); wireCap.push_back(0);
        adjacency.emplace_back();
        return id;
    };
    auto edge = [&](int a, int b, double resistance, double capacitance, int raw) {
        if (graph.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("GR electrical edges exceed int32 capacity");
        }
        int id = graph.size();
        graph.push_back({a, b, raw, resistance, capacitance}); used.push_back(false);
        adjacency[a].push_back(id); adjacency[b].push_back(id);
        wireCap[a] += capacitance / 2; wireCap[b] += capacitance / 2;
    };
    int filtered = 0;
    for (int n = 0; n < N; ++n) {
        const int target = mapped(netNames, names[n]);
        if (target < 0 || target >= static_cast<int>(eligible.size()) || !eligible[target]) {
            ++filtered;
            continue;
        }
        auto fail = [&](const std::string& reason) { throw std::runtime_error("GR net '" + names[n] + "': " + reason); };
        auto gridAccessEdge = [&](int a, int b) {
            double resistance = 0;
            for (int l = std::min(layer[a], layer[b]); l < std::max(layer[a], layer[b]); ++l) {
                if (!std::isfinite(via[l]) || via[l] <= 0) fail("missing/ambiguous grid access via resistance");
                resistance += via[l]; ++gridAccessVias;
            }
            edge(oldToNew[a], oldToNew[b], resistance, 0, -2);
        };
        if (covered[target]++) fail("duplicate PyDB net mapping");
        if (status[n] >= 2) fail("failed or unrouted");
        if (vstart[n] == vstart[n + 1]) fail("missing route vertices");
        const size_t netBegin = parent.size();
        for (int old = vstart[n]; old < vstart[n + 1]; ++old) {
            if (rawNet[old] != n || layer[old] < 0 || layer[old] >= static_cast<int>(r.size())) {
                fail("vertex net/layer mismatch");
            }
            oldToNew[old] = vertex(target, layer[old], x[old] / dbu, y[old] / dbu);
        }
        // A net collapsed to one gcell has no inter-gcell route. Estimate its
        // local via stack between the recorded access layers, as pin access RC.
        if (status[n] == 1 && estart[n] == estart[n + 1]) {
            std::vector<int> accessVertices;
            for (int old = vstart[n]; old < vstart[n + 1]; ++old) {
                if (x[old] != x[vstart[n]] || y[old] != y[vstart[n]]) {
                    fail("coincident net spans multiple gcells");
                }
                accessVertices.push_back(old);
            }
            std::sort(accessVertices.begin(), accessVertices.end(),
                      [&](int a, int b) { return layer[a] < layer[b]; });
            for (size_t i = 1; i < accessVertices.size(); ++i) {
                const int a = accessVertices[i - 1], b = accessVertices[i];
                if (layer[a] == layer[b]) fail("duplicate coincident access vertex");
                gridAccessEdge(a, b);
            }
        }
        int root = -1, driverCount = 0;
        for (int p : netPins[n]) {
            const int targetPin = mapped(pinNames, pins[p]);
            if (targetPin < 0 || targetPin >= P || pyPinNet[targetPin] != target || mappedPins[targetPin]++) {
                fail("missing/duplicate/mismatched PyDB pin mapping");
            }
            if (pinVertex[p] < vstart[n] || pinVertex[p] >= vstart[n + 1]) fail("missing pin attachment");
            const int metal = pinLayer[p], physical = physicalLayer[p], grid = pinVertex[p];
            if (metal != layer[grid] || physical < 0 || physical >= static_cast<int>(r.size())) {
                fail("invalid pin access layer");
            }
            // GR merges same-gcell pins into one access group. A pin's own
            // layer can remain isolated from the routed group's chosen layer.
            if (status[n] == 0 && !routedVertex[grid] && !localAccessConnected[grid]) {
                int nearest = -1;
                for (int v = vstart[n]; v < vstart[n + 1]; ++v) {
                    if (routedVertex[v] && x[v] == x[grid] && y[v] == y[grid] &&
                        (nearest < 0 || std::abs(layer[v] - metal) < std::abs(layer[nearest] - metal))) {
                        nearest = v;
                    }
                }
                if (nearest >= 0) {
                    gridAccessEdge(grid, nearest);
                    localAccessConnected[grid] = true;
                }
            }
            if (!std::isfinite(r[metal]) || r[metal] <= 0 || !std::isfinite(c[metal]) || c[metal] < 0) {
                fail("missing or invalid attachment layer RC");
            }
            const double length = (std::abs(static_cast<double>(pinX[p]) - x[grid]) +
                                   std::abs(static_cast<double>(pinY[p]) - y[grid])) / dbu;
            double resistance = length * r[metal];
            for (int l = std::min(metal, physical); l < std::max(metal, physical); ++l) {
                if (!std::isfinite(via[l]) || via[l] <= 0) fail("missing/ambiguous access via resistance");
                resistance += via[l]; ++attachmentVias;
            }
            const double capacitance = length * c[metal];
            gridMap[targetPin] = oldToNew[grid];
            pinMap[targetPin] = vertex(target, physical, pinX[p] / dbu, pinY[p] / dbu);
            edge(pinMap[targetPin], gridMap[targetPin], resistance, capacitance, -1);
            ++attachmentCount; attachmentLength += length;
            attachmentResistance += resistance; attachmentCap += capacitance;
            // Timing arcs identify output-enabled INOUT pins that LEF-only
            // routing cannot mark. When authoritative STA/PyDB already resolved
            // a single driver pin for an INOUT/pad net, trust it as the sole root;
            // otherwise fall back to the physical LEF driver flag.
            const bool isDriver =
                (drivers[target] >= 0) ? (drivers[target] == targetPin) : static_cast<bool>(pinDriver[p]);
            if (isDriver) {
                ++driverCount;
                root = pinMap[targetPin];
            }
        }
        if (driverCount != 1) fail("requires exactly one actual driver");
        for (int e = estart[n]; e < estart[n + 1]; ++e) {
            const int a = from[e], b = to[e];
            if (a < vstart[n] || a >= vstart[n + 1] || b < vstart[n] || b >= vstart[n + 1]) {
                fail("edge outside net CSR");
            }
            double resistance, capacitance;
            if (kind[e] == 0) {
                if (layer[a] != layer[b] || (x[a] != x[b] && y[a] != y[b])) fail("invalid wire geometry");
                const int l = layer[a];
                if (!std::isfinite(r[l]) || r[l] <= 0 || !std::isfinite(c[l]) || c[l] < 0) {
                    fail("missing or invalid layer wire RC");
                }
                const double length = (std::abs(static_cast<double>(x[a]) - x[b]) +
                                       std::abs(static_cast<double>(y[a]) - y[b])) / dbu;
                if (length <= 0) fail("nonpositive wire length");
                resistance = length * r[l]; capacitance = length * c[l];
            } else if (kind[e] == 1) {
                if (std::abs(layer[a] - layer[b]) != 1 || x[a] != x[b] || y[a] != y[b]) fail("invalid via geometry");
                resistance = via[std::min(layer[a], layer[b])]; capacitance = 0;
                if (!std::isfinite(resistance) || resistance <= 0) fail("missing/ambiguous via resistance");
            } else {
                fail("unsupported edge kind");
            }
            edge(oldToNew[a], oldToNew[b], resistance, capacitance, e);
        }
        roots.push_back(root); netIds.push_back(target);
        parent[root] = -1;
        // Iterative DFS preserves original edge order and avoids recursive
        // stack limits. All graph C was accumulated before omitting loop R.
        std::vector<std::pair<int, size_t>> stack{{root, 0}};
        topo.push_back(root);
        size_t visited = 1;
        while (!stack.empty()) {
            auto& [u, cursor] = stack.back();
            if (cursor == adjacency[u].size()) { stack.pop_back(); continue; }
            int id = adjacency[u][cursor++];
            if (used[id]) continue;
            used[id] = true;
            const auto& connection = graph[id];
            const int v = connection.from == u ? connection.to : connection.from;
            if (parent[v] != -2) {
                int e = connection.raw;
                if (e < 0) fail("unexpected loop through pin attachment");
                Params::Json evidence = Params::Json::object();
                evidence["net_id"] = target; evidence["raw_edge_id"] = e;
                evidence["resistance_ohm"] = connection.resistance;
                evidence["length_um"] = (std::abs(static_cast<double>(x[from[e]]) - x[to[e]]) +
                                          std::abs(static_cast<double>(y[from[e]]) - y[to[e]])) / dbu;
                evidence["from_layer"] = layer[from[e]]; evidence["to_layer"] = layer[to[e]];
                loopEdges.push_back(evidence);
                continue;
            }
            parent[v] = u; incomingR[v] = connection.resistance;
            edgeParent.push_back(u); edgeChild.push_back(v);
            edgeR.push_back(connection.resistance); edgeC.push_back(connection.capacitance);
            topo.push_back(v); ++visited;
            stack.emplace_back(v, 0);
        }
        if (visited != parent.size() - netBegin) fail("disconnected routing");
        topoStart.push_back(topo.size());
    }
    for (int n = 0; n < static_cast<int>(eligible.size()); ++n) {
        if (eligible[n] && !covered[n]) throw std::runtime_error("Missing eligible PyDB net in GR route");
    }
    for (int p = 0; p < P; ++p) {
        if (pyPinNet[p] < 0 || pyPinNet[p] >= static_cast<int>(eligible.size())) {
            throw std::runtime_error("PyDB pin net out of range");
        }
        if (eligible[pyPinNet[p]] && !mappedPins[p]) throw std::runtime_error("Missing eligible PyDB pin in GR route");
    }
    std::vector<int32_t> childStart(parent.size() + 1, 0), children(edgeChild.size());
    for (int p : edgeParent) ++childStart[p + 1];
    for (size_t i = 1; i < childStart.size(); ++i) childStart[i] += childStart[i - 1];
    auto cursor = childStart;
    for (size_t i = 0; i < edgeChild.size(); ++i) children[cursor[edgeParent[i]]++] = edgeChild[i];
  GRRouteSnapshot result;
  result.pin_to_vertex = torch::tensor(pinMap, torch::TensorOptions().dtype(torch::kInt32));
  result.pin_grid_vertex = torch::tensor(gridMap, torch::TensorOptions().dtype(torch::kInt32));
  result.vertex_net = torch::tensor(vertexNet, torch::TensorOptions().dtype(torch::kInt32));
  result.vertex_layer = torch::tensor(vertexLayer, torch::TensorOptions().dtype(torch::kInt32));
  result.parent = torch::tensor(parent, torch::TensorOptions().dtype(torch::kInt32));
  result.incoming_resistance = torch::tensor(incomingR, torch::TensorOptions().dtype(dtype));
  result.wire_cap = torch::tensor(wireCap, torch::TensorOptions().dtype(dtype));
  result.child_start = torch::tensor(childStart, torch::TensorOptions().dtype(torch::kInt32));
  result.child_vertex = torch::tensor(children, torch::TensorOptions().dtype(torch::kInt32));
  result.topo_order = torch::tensor(topo, torch::TensorOptions().dtype(torch::kInt32));
  result.net_topo_start = torch::tensor(topoStart, torch::TensorOptions().dtype(torch::kInt32));
  result.root_vertex = torch::tensor(roots, torch::TensorOptions().dtype(torch::kInt32));
  result.net_ids = torch::tensor(netIds, torch::TensorOptions().dtype(torch::kInt32));
  result.edge_parent = torch::tensor(edgeParent, torch::TensorOptions().dtype(torch::kInt32));
  result.edge_child = torch::tensor(edgeChild, torch::TensorOptions().dtype(torch::kInt32));
  result.edge_resistance = torch::tensor(edgeR, torch::TensorOptions().dtype(dtype));
  result.edge_capacitance = torch::tensor(edgeC, torch::TensorOptions().dtype(dtype));
  result.vertex_xy_um = torch::tensor(xy, torch::TensorOptions().dtype(dtype)).reshape({static_cast<int64_t>(parent.size()), 2});
  result.pin_to_vertex = result.pin_to_vertex.to(torch::kLong);
  result.valid_pin_mask = result.pin_to_vertex >= 0;
  result.valid_pin_ids = result.valid_pin_mask.nonzero().flatten();
  result.valid_vertex_ids = result.pin_to_vertex.index_select(0, result.valid_pin_ids);
  result.filtered_net_count = filtered;
    Params::Json model = Params::Json::object();
    model["pin_access_model"] = "router_selected_gcell_with_estimated_local_rc";
    model["pin_reference"] = "selected_physical_shape_center";
    model["estimated_attachment_count"] = attachmentCount;
    model["attachment_length_um"] = attachmentLength;
    model["attachment_resistance_ohm"] = attachmentResistance;
    model["attachment_capacitance_pf"] = attachmentCap;
    model["attachment_via_count"] = attachmentVias;
    model["estimated_grid_access_via_count"] = gridAccessVias;
    model["grid_access_model"] = "same_gcell_estimated_via_stack";
    model["electrical_reduction_model"] = "driver_rooted_dfs_tree_with_full_wire_cap";
    model["loop_count"] = loopEdges.size(); model["loop_edges"] = loopEdges;
  result.model_report = std::move(model);
  return result;
}
}  // namespace

GRRouteSnapshot prepare_gr_snapshot(const XplaceTimingRoutePack& route, const GRRCParameters& rc,
                                     const GRPinMapping& mapping, torch::ScalarType dtype) {
  TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kFloat64, "GR RC supports CPU float32/float64");
  TORCH_CHECK(route.layer_names == rc.layer_names, "GR route/LEF routing layer order mismatch");
  TORCH_CHECK(route.net_names.size() == route.net_status.size() && route.pin_net.size() == route.pin_vertex.size(),
              "GR route exclusion domain mismatch");
  auto filtered = mapping;
  for (size_t i = 0; i < route.net_names.size(); ++i) {
    int target = mapped(mapping.net_names, route.net_names[i]);
    if (route.net_status[i] == 4 && target >= 0) filtered.eligible_nets.at(target) = 0;
  }
  std::set<int32_t> missing;
  for (size_t p = 0; p < route.pin_vertex.size(); ++p) {
    if (route.pin_vertex[p] >= 0) continue;
    int net = route.pin_net[p];
    if (net >= 0 && net < static_cast<int>(route.net_names.size())) {
      int target = mapped(mapping.net_names, route.net_names[net]);
      if (target >= 0) missing.insert(target);
    }
  }
  for (int target : missing) filtered.eligible_nets.at(target) = 0;
  auto result = prepare_tree(route, rc, filtered, dtype);
  result.model_report["filtered_missing_pin_access_net_count"] = missing.size();
  return result;
}

GRRouteSnapshot prepare_spef_snapshot(const std::string& spef_path, const GRPinMapping& mapping,
                                      double coupling_cap_scale, bool reconcile_lumped_cap,
                                      torch::ScalarType dtype) {
  TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kFloat64, "SPEF RC supports CPU float32/float64");
  TORCH_CHECK(std::isfinite(coupling_cap_scale) && coupling_cap_scale >= 0.0,
              "spef_coupling_cap_scale must be a finite nonnegative float");
  TORCH_CHECK(std::filesystem::is_regular_file(spef_path), "SPEF file does not exist: ", spef_path);
  auto packed = gr_parasitics::prepareSpefTree(
      spef_path, mapping.pin_names, mapping.net_names, mapping.pin_net,
      mapping.driver_pin, mapping.eligible_nets, coupling_cap_scale, reconcile_lumped_cap);
  GRRouteSnapshot result;
  result.pin_to_vertex = torch::tensor(packed.pin_to_vertex, torch::TensorOptions().dtype(torch::kInt32)).to(torch::kLong);
  result.pin_grid_vertex = torch::tensor(packed.pin_grid_vertex, torch::TensorOptions().dtype(torch::kInt32));
  result.vertex_net = torch::tensor(packed.vertex_net, torch::TensorOptions().dtype(torch::kInt32));
  result.vertex_layer = torch::tensor(packed.vertex_layer, torch::TensorOptions().dtype(torch::kInt32));
  result.parent = torch::tensor(packed.parent, torch::TensorOptions().dtype(torch::kInt32));
  result.incoming_resistance = torch::tensor(packed.incoming_resistance, torch::TensorOptions().dtype(dtype));
  result.wire_cap = torch::tensor(packed.wire_cap, torch::TensorOptions().dtype(dtype));
  result.child_start = torch::tensor(packed.child_start, torch::TensorOptions().dtype(torch::kInt32));
  result.child_vertex = torch::tensor(packed.child_vertex, torch::TensorOptions().dtype(torch::kInt32));
  result.topo_order = torch::tensor(packed.topo_order, torch::TensorOptions().dtype(torch::kInt32));
  result.net_topo_start = torch::tensor(packed.net_topo_start, torch::TensorOptions().dtype(torch::kInt32));
  result.root_vertex = torch::tensor(packed.root_vertex, torch::TensorOptions().dtype(torch::kInt32));
  result.net_ids = torch::tensor(packed.net_ids, torch::TensorOptions().dtype(torch::kInt32));
  result.edge_parent = torch::tensor(packed.edge_parent, torch::TensorOptions().dtype(torch::kInt32));
  result.edge_child = torch::tensor(packed.edge_child, torch::TensorOptions().dtype(torch::kInt32));
  result.edge_resistance = torch::tensor(packed.edge_resistance, torch::TensorOptions().dtype(dtype));
  result.edge_capacitance = torch::tensor(packed.edge_capacitance, torch::TensorOptions().dtype(dtype));
  result.vertex_xy_um = torch::tensor(packed.vertex_xy_um, torch::TensorOptions().dtype(dtype))
                            .reshape({static_cast<int64_t>(packed.parent.size()), 2});
  result.valid_pin_mask = result.pin_to_vertex >= 0;
  result.valid_pin_ids = result.valid_pin_mask.nonzero().flatten();
  result.valid_vertex_ids = result.pin_to_vertex.index_select(0, result.valid_pin_ids);
  result.filtered_net_count = packed.filtered_net_count;

  Params::Json loops = Params::Json::array();
  for (const auto& ev : packed.loop_edges) {
    loops.push_back({{"net_id", ev.net_id}, {"resistance_ohm", ev.resistance_ohm}});
  }
  Params::Json model = Params::Json::object();
  model["spef_standard"] = packed.spef_standard;
  model["spef_design"] = packed.spef_design;
  model["r_unit_scale_ohm"] = packed.r_unit_scale_ohm;
  model["c_unit_scale_pf"] = packed.c_unit_scale_pf;
  model["coupling_cap_scale"] = packed.coupling_cap_scale;
  model["reconcile_lumped_cap"] = packed.reconcile_lumped_cap;
  model["grounded_wire_cap_pf"] = packed.grounded_wire_cap_pf;
  model["coupled_wire_cap_pf"] = packed.coupled_wire_cap_pf;
  model["reconciled_wire_cap_pf"] = packed.reconciled_wire_cap_pf;
  model["reconciled_net_count"] = packed.reconciled_net_count;
  model["parallel_resistor_merges"] = packed.parallel_resistor_merges;
  model["series_parallel_reductions"] = packed.series_parallel_reductions;
  model["electrical_reduction_model"] = "series_parallel_ladder_plus_dijkstra_shortest_resistance_tree";
  model["loop_count"] = packed.loop_count;
  model["loop_edges"] = std::move(loops);
  model["filtered_ineligible_spef_net_count"] = packed.filtered_ineligible_spef_net_count;
  model["unmapped_spef_net_count"] = packed.unmapped_spef_net_count;
  model["missing_spef_net_count"] = packed.missing_spef_net_count;
  model["incomplete_spef_net_count"] = packed.incomplete_spef_net_count;
  model["lumped_only_net_count"] = packed.lumped_only_net_count;
  model["vertices_with_coordinates"] = packed.vertices_with_coordinates;
  result.model_report = std::move(model);
  return result;
}

GRRouteSnapshot GRRouteSnapshot::remap_pins(const torch::Tensor& order) const {
  auto result = *this;
  result.pin_to_vertex = pin_to_vertex.index_select(0, order.to(torch::kLong));
  result.pin_grid_vertex = pin_grid_vertex.index_select(0, order.to(torch::kLong));
  result.valid_pin_mask = result.pin_to_vertex >= 0;
  result.valid_pin_ids = result.valid_pin_mask.nonzero().flatten();
  result.valid_vertex_ids = result.pin_to_vertex.index_select(0, result.valid_pin_ids);
  return result;
}

RCValues GRParasitics::forward(const torch::Tensor& base, const torch::Tensor& rise, const torch::Tensor& fall) {
  const auto started = std::chrono::steady_clock::now();
  RCValues result;
  const std::array<torch::Tensor, 3> caps{base, rise, fall};
  auto& tree = snapshot;
  for (size_t mode = 0; mode < caps.size(); ++mode) {
    // The frozen routing tree and its recurrences are CPU owners in both
    // implementations. Preserve autograd across this explicit device copy;
    // TimingPropagation transfers the resulting RC values to its own device.
    const auto cap = caps[mode].to(tree.wire_cap.device());
    TORCH_CHECK(cap.device().is_cpu() && cap.scalar_type() == tree.wire_cap.scalar_type()
                && cap.dim() == 1 && cap.numel() == tree.pin_to_vertex.numel(),
                "GR pin cap must match the snapshot CPU dtype and physical pin domain");
    TORCH_CHECK(torch::isfinite(cap).all().item<bool>() && !(cap < 0).any().item<bool>(),
                "GR pin capacitance must be finite and nonnegative");
    auto local = tree.wire_cap.scatter_add(0, tree.valid_vertex_ids, cap.index_select(0, tree.valid_pin_ids));
    auto values = evaluate_rc_tree(local, tree.incoming_resistance, tree.parent, tree.child_start,
                                  tree.child_vertex, tree.topo_order, tree.net_topo_start);
    const double eps = cap.scalar_type() == torch::kFloat64 ? std::numeric_limits<double>::epsilon()
                                                          : std::numeric_limits<float>::epsilon();
    auto bound = 8 * eps * (2 * values.beta.abs() + values.delay.square());
    TORCH_CHECK(torch::isfinite(values.impulse).all().item<bool>() && !(values.impulse < -bound).any().item<bool>(),
                "GR RC produced a nonfinite or significantly negative impulse");
    auto negative = values.impulse < 0;
    if (negative.any().item<bool>()) {
      roundoff_corrections += negative.sum().item<int64_t>();
      values.impulse = torch::where(negative, torch::zeros_like(values.impulse), values.impulse);
    }
    const std::array<torch::Tensor, 6> fields{local, values.load, values.delay, values.ldelay, values.beta, values.impulse};
    std::array<RCModes*, 6> outputs{&result.pin_caps, &result.loads, &result.delays, &result.ldelays, &result.betas, &result.impulses};
    for (size_t i = 0; i < fields.size(); ++i) {
      auto fallback = i < 2 ? cap : torch::zeros_like(cap);
      (*outputs[i])[mode] = fallback.index_copy(0, tree.valid_pin_ids, fields[i].index_select(0, tree.valid_vertex_ids));
    }
  }
  loads = result.loads; delays = result.delays; ldelays = result.ldelays; betas = result.betas; impulses = result.impulses;
  ++forward_calls;
  forward_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return result;
}

static GRRCParameters parse_lefs(const std::vector<std::string>& paths,
                                 const std::vector<std::string>& names, bool widths_only) {
  GRRCParameters result;
  std::map<std::string, std::array<double, 4>> layers;
  std::vector<std::pair<std::vector<std::string>, double>> vias;
  auto upper = [](std::string name) {
    for (auto& c : name) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return name;
  };
  const auto flags = std::regex::ECMAScript | std::regex::multiline;
  const std::regex layer_re(R"(^[ \t]*LAYER\s+([^\s;]+)\s+(TYPE\s+ROUTING\s*;[\s\S]*?)\bEND\s+\1\s*$)", flags);
  const std::regex via_re(R"(^VIA\s+(\S+)\s+DEFAULT\s*\n([\s\S]*?)^END\s+\1\s*$)", flags);
  const std::regex via_layers(R"(\bLAYER\s+(\S+)\s*;)");
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const auto& path : paths) {
    std::ifstream input(path);
    if (!input && widths_only) continue;
    if (!input) throw std::runtime_error("Cannot read GR RC LEF: " + path);
    std::string text((std::istreambuf_iterator<char>(input)), {});
    if (!widths_only) result.sources.emplace_back(std::filesystem::weakly_canonical(path).string(), sha256_file(path));
    text = upper(std::regex_replace(text, std::regex(R"((#|//)[^\n]*)"), ""));
    for (auto it = std::sregex_iterator(text.begin(), text.end(), layer_re); it != std::sregex_iterator(); ++it) {
      const auto name = (*it)[1].str(), body = (*it)[2].str();
      std::array<double, 4> values;
      const std::array<const char*, 4> fields{"WIDTH", "RESISTANCE RPERSQ", "CAPACITANCE CPERSQDIST", "EDGECAPACITANCE"};
      values.fill(nan);
      for (size_t i = 0; i < (widths_only ? 1 : fields.size()); ++i) {
        std::smatch match;
        const std::regex field("(?:^|;)\\s*" + std::string(fields[i]) + "\\s+([^\\s;]+)\\s*;");
        if (std::regex_search(body, match, field)) {
          if (widths_only) {
            const auto width = std::strtod(match[1].str().c_str(), nullptr);
            if (std::isfinite(width) && width > 0) values[i] = width;
          } else {
            values[i] = std::stod(match[1]);
          }
        }
      }
      if (widths_only && !(values[0] > 0)) continue;
      const auto [pos, inserted] = layers.try_emplace(name, values);
      if (!inserted && !widths_only &&
          !std::equal(values.begin(), values.end(), pos->second.begin(), [](double a, double b) {
            return (std::isnan(a) && std::isnan(b)) || std::abs(a - b) <= 1e-12;
          })) {
        throw std::runtime_error("Conflicting LEF RC definitions for layer " + name);
      }
    }
    if (widths_only) continue;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), via_re); it != std::sregex_iterator(); ++it) {
      const auto body = (*it)[2].str();
      std::smatch value;
      const double resistance = std::regex_search(body, value, std::regex(R"(\bRESISTANCE\s+([^\s;]+)\s*;)")) ? std::stod(value[1]) : nan;
      std::vector<std::string> used;
      for (auto layer = std::sregex_iterator(body.begin(), body.end(), via_layers); layer != std::sregex_iterator(); ++layer) used.push_back((*layer)[1]);
      vias.emplace_back(std::move(used), resistance);
    }
  }
  result.layer_names = names;
  result.drawn_width_um.assign(names.size(), nan);
  result.resistance_per_um.assign(names.size(), nan);
  result.capacitance_per_um.assign(names.size(), nan);
  result.via_resistance.assign(names.empty() ? 0 : names.size() - 1, nan);
  for (size_t i = 0; i < names.size(); ++i) {
    const auto layer = layers.find(upper(names[i]));
    if (layer == layers.end()) continue;
    const auto& v = layer->second;
    if (std::isfinite(v[0]) && v[0] > 0) {
      result.drawn_width_um[i] = v[0];
      result.resistance_per_um[i] = v[1] / v[0];
      result.capacitance_per_um[i] = v[2] * v[0] + 2 * v[3];
    }
  }
  for (size_t i = 0; i < result.via_resistance.size(); ++i) {
    std::vector<double> candidates;
    for (const auto& [used, value] : vias) {
      if (std::find(used.begin(), used.end(), upper(names[i])) != used.end() && std::find(used.begin(), used.end(), upper(names[i+1])) != used.end()) candidates.push_back(value);
    }
    if (!candidates.empty() && std::all_of(candidates.begin(), candidates.end(), [&](double value) { return std::isfinite(value) && value == candidates[0]; })) result.via_resistance[i] = candidates[0];
  }
  return result;
}

GRRCParameters GRRCParameters::from_lefs(const std::vector<std::string>& paths,
                                         const std::vector<std::string>& names) {
  return parse_lefs(paths, names, false);
}

std::vector<double> GRRCParameters::widths_from_lefs(const std::vector<std::string>& paths,
                                                     const std::vector<std::string>& names) {
  return parse_lefs(paths, names, true).drawn_width_um;
}
}  // namespace ecc_placeopt::ops
