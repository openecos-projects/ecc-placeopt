#pragma once

/// @file xplace_router.h
/// @brief The native part of ops/gpugr/xplace_backend.py: Xplace's
/// IOParser.read (io_parser.start), gpugr.load_gr_params,
/// create_grdatabase/create_routeforce, run_ggr and the map/metric reads
/// that run_gpugr consumes (_compute_maps, calc_gr_wl_via,
/// estimate_num_shorts). The Python glue around it (DEF export, parser
/// cache, profiling, native-log capture) belongs to the caller.

#include <torch/torch.h>
#include <nlohmann/json.hpp>

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {

/// Inputs of one run_gpugr call after the Python side resolved them.
struct XplaceRouteRequest {
  std::string def_path;
  std::vector<std::string> lefs;
  std::string powv_path, post_path;  ///< FLUTE LUTs (Xplace thirdparty/flute)
  int threads = 1;
  int route_xsize = 0, route_ysize = 0;
  int rrr_iters = 0;
  std::string backend = "cpu_pr_maze";
  std::string bottom_routing_layer, top_routing_layer;
  std::vector<std::string> clock_net_names;
  int log_level = 2;
  bool verbose_parser_log = false;
  bool include_route_entries = false;  ///< routeforce.route_entries()
  bool include_timing_route_pack = false;  ///< immutable physical routing graph
  bool use_idb_design = false;  ///< Populate Xplace DB in memory from active dmInst instead of def_path.
};

/// One decoded wire or via of gpugr route_entries (decodeWireEntry /
/// decodeViaEntry of Xplace's PyBindCppMain.cpp), the fields DreamPlace reads.
struct XplaceRouteEntry {
  int order = 0;
  bool wire = true;
  bool vertical = false;
  std::string layer_name;
  int grid_x1 = 0, grid_y1 = 0, grid_x2 = 0, grid_y2 = 0;
  int dbu_center_x1 = 0, dbu_center_y1 = 0, dbu_center_x2 = 0, dbu_center_y2 = 0;
};

/// buildRouteEntries: one record per GR net.
struct XplaceNetRoute {
  int net_id = 0;
  std::string net_name;
  bool route_failed = false;
  std::vector<XplaceRouteEntry> entries;
};

/// TimingRouteExport, with owning arrays instead of Python/NumPy objects.
/// Vertex and edge indices are int32; coordinates are integer DBU.
struct XplaceTimingRoutePack {
  std::vector<int32_t> vertex_net, vertex_layer, vertex_x_dbu, vertex_y_dbu;
  std::vector<int32_t> edge_from, edge_to, edge_kind;
  std::vector<int32_t> net_vertex_start, net_edge_start, net_status, net_exclusion_reason, net_fanout;
  std::vector<int32_t> pin_vertex, pin_net, pin_is_driver, pin_access_layer, pin_physical_layer;
  std::vector<int32_t> pin_x_dbu, pin_y_dbu, pin_shape_dbu, pin_local_path_missing;
  std::vector<std::string> pin_names, net_names, layer_names;
  double dbu_per_micron = 0;
  int excluded_clock_net_count = 0, excluded_high_fanout_net_count = 0, max_gr_fanout = 0;
  int duplicate_edge_count = 0, missing_local_path_count = 0, clamped_pin_layer_count = 0;
  std::string pin_access_model;
};

/// Named congestion & demand/capacity map planes produced by Xplace GPUGR.
struct CongestionMaps {
  torch::Tensor cg_map_h_raw;
  torch::Tensor cg_map_v_raw;
  torch::Tensor cg_map_union_raw;
  torch::Tensor cg_map_h_overflow;
  torch::Tensor cg_map_v_overflow;
  torch::Tensor cg_map_union_overflow;
  torch::Tensor cg_map_h_effective_raw;
  torch::Tensor cg_map_v_effective_raw;
  torch::Tensor cg_map_h_effective_overflow;
  torch::Tensor cg_map_v_effective_overflow;
  torch::Tensor dmd_map;
  torch::Tensor raw_wire_demand_map;
  torch::Tensor wire_demand_map;
  torch::Tensor via_demand_map;
  torch::Tensor fix_usage_map;
  torch::Tensor mov_usage_map;
  torch::Tensor capacity_map;

  void for_each_named_tensor(const std::function<void(const char*, const torch::Tensor&)>& fn) const {
    fn("cg_map_h_raw", cg_map_h_raw);
    fn("cg_map_v_raw", cg_map_v_raw);
    fn("cg_map_union_raw", cg_map_union_raw);
    fn("cg_map_h_overflow", cg_map_h_overflow);
    fn("cg_map_v_overflow", cg_map_v_overflow);
    fn("cg_map_union_overflow", cg_map_union_overflow);
    fn("cg_map_h_effective_raw", cg_map_h_effective_raw);
    fn("cg_map_v_effective_raw", cg_map_v_effective_raw);
    fn("cg_map_h_effective_overflow", cg_map_h_effective_overflow);
    fn("cg_map_v_effective_overflow", cg_map_v_effective_overflow);
    fn("dmd_map", dmd_map);
    fn("raw_wire_demand_map", raw_wire_demand_map);
    fn("wire_demand_map", wire_demand_map);
    fn("via_demand_map", via_demand_map);
    fn("fix_usage_map", fix_usage_map);
    fn("mov_usage_map", mov_usage_map);
    fn("capacity_map", capacity_map);
  }
};

/// _compute_maps' planes and the core metrics of run_gpugr.
struct XplaceRouteResult {
  CongestionMaps maps;
  int num_ovfl_nets = 0;
  double gr_wirelength = 0, gr_num_vias = 0, gr_est_shorts = 0;
  std::pair<int, int> routing_layer_range{0, 0};
  std::vector<std::string> routing_layer_names;
  std::array<double, 4> die_info{};  ///< gpdb.dieInfo(): xl, xh, yl, yh
  std::vector<XplaceNetRoute> route_entries;  ///< with include_route_entries
  std::optional<XplaceTimingRoutePack> timing_route_pack;
  nlohmann::ordered_json native_route_stats;
};

/// Whether an active ECC-Tools iDB design + layout is loaded in dmInst.
bool has_active_idb_design();

/// One GPUGR run on def_path (or dmInst when use_idb_design is set; lite parser mode, no random place).
XplaceRouteResult run_xplace_gpugr(const XplaceRouteRequest& request, bool skip_m1_route = true);

/// XplaceParserCacheMixin: the parsed Xplace databases of the first run,
/// reused by later runs with new movable lower-left positions (DBU).
class XplaceParserCache {
 public:
  XplaceParserCache();
  ~XplaceParserCache();
  XplaceParserCache(XplaceParserCache&&) noexcept;
  XplaceParserCache& operator=(XplaceParserCache&&) noexcept;
  XplaceParserCache(const XplaceParserCache&) = delete;
  XplaceParserCache& operator=(const XplaceParserCache&) = delete;
  /// Whether this cache already holds parsed Xplace databases.
  bool has_cached_state() const;
  /// parser_cache_would_hit for these movable names
  bool would_hit(const std::vector<std::string>& node_names) const;
  /// invalidate_route_state: drop the parsed databases (native masters changed).
  void reset();
  /// run_gpugr with parser_cache_enable: a hit applies node_lpos to the
  /// cached databases (apply_node_lpos_like_ieda_writeback, reset, setup);
  /// a miss parses request.def_path (or dmInst when request.use_idb_design) and stores the databases.
  XplaceRouteResult run(const XplaceRouteRequest& request, const std::vector<std::string>& node_names,
                        const torch::Tensor& node_lpos, bool skip_m1_route = true);
  /// In-memory variant of run() that always populates from live dmInst on a cache miss (no DEF export).
  XplaceRouteResult run_from_idb(const XplaceRouteRequest& request, const std::vector<std::string>& node_names,
                                 const torch::Tensor& node_lpos, bool skip_m1_route = true);
  /// Populate on first call or incrementally sync cell masters + coordinates from live dmInst and route.
  XplaceRouteResult sync_from_idb_and_route(const XplaceRouteRequest& request, bool skip_m1_route = true);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace ecc_placeopt::ops
