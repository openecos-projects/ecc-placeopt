#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace gr_parasitics {

struct SpefLoopEdgeSample {
  int32_t net_id = -1;
  double resistance_ohm = 0.0;
};

struct SpefTreeResult {
  std::vector<int32_t> pin_to_vertex;
  std::vector<int32_t> pin_grid_vertex;
  std::vector<int32_t> vertex_net;
  std::vector<int32_t> vertex_layer;
  std::vector<double> vertex_xy_um;  // flat [num_vertices * 2]
  std::vector<int32_t> parent;
  std::vector<double> incoming_resistance;
  std::vector<double> wire_cap;
  std::vector<int32_t> child_start;
  std::vector<int32_t> child_vertex;
  std::vector<int32_t> topo_order;
  std::vector<int32_t> net_topo_start;
  std::vector<int32_t> root_vertex;
  std::vector<int32_t> net_ids;
  std::vector<int32_t> edge_parent;
  std::vector<int32_t> edge_child;
  std::vector<double> edge_resistance;
  std::vector<double> edge_capacitance;
  int32_t filtered_net_count = 0;

  std::string spef_standard;
  std::string spef_design;
  double r_unit_scale_ohm = 1.0;
  double c_unit_scale_pf = 1e-3;
  double coupling_cap_scale = 1.0;
  bool reconcile_lumped_cap = false;
  double grounded_wire_cap_pf = 0.0;
  double coupled_wire_cap_pf = 0.0;
  double reconciled_wire_cap_pf = 0.0;
  int64_t reconciled_net_count = 0;
  int64_t parallel_resistor_merges = 0;
  int64_t series_parallel_reductions = 0;
  int64_t loop_count = 0;
  std::vector<SpefLoopEdgeSample> loop_edges;
  int64_t filtered_ineligible_spef_net_count = 0;
  int64_t unmapped_spef_net_count = 0;
  int64_t missing_spef_net_count = 0;
  int64_t incomplete_spef_net_count = 0;
  int64_t lumped_only_net_count = 0;
  int64_t vertices_with_coordinates = 0;
  int64_t net_named_port_count = 0;
};

struct SpefReadOptions {
  // Optional pin id for nets with one top-level port. A negative id
  // disables *P alias resolution on that net.
  std::span<const int32_t> unique_net_ports;
  // OpenSTA parses values as float and scales to SI before accumulation.
  // Keep double precision for the other clients of this reader.
  bool opensta_units = false;
};

SpefTreeResult prepareSpefTree(const std::string& spefPath,
                               const std::map<std::string, int32_t>& pinNames,
                               const std::map<std::string, int32_t>& netNames,
                               const std::vector<int32_t>& pyPinNet,
                               const std::vector<int32_t>& drivers,
                               const std::vector<int32_t>& eligible,
                               double couplingCapScale,
                               bool reconcileLumpedCap = false,
                               SpefReadOptions options = {});

}  // namespace gr_parasitics
