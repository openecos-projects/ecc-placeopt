// The native part of ops/gpugr/xplace_backend.py run_gpugr (:767-1395):
// Xplace io_parser loadParams/start_all and gpugr loadGRParams,
// create_grdatabase, create_routeforce (cpp_to_py/*/PyBindCppMain.cpp
// without the pybind dict), Flute.register, _compute_maps,
// result_maps.aggregate_layer_maps and Xplace src/core/route_force.py
// calc_gr_wl_via / estimate_num_shorts, and buildRouteEntries
// (route_entries) of cpp_to_py/gpugr/PyBindCppMain.cpp.

#include <ecc_placeopt/ops/gpugr/xplace_router.h>

#include "xplace_idb_adapter.h"

#include "common/db/Database.h"
#include "common/db/Layer.h"
#include "common/db/Net.h"
#include "common/db/Geometry.h"
#include "common/db/Pin.h"
#include "common/utils/log.h"
#include "flute.h"
#include "gpugr/db/GRDatabase.h"
#include "gpugr/db/GRSetting.h"
#include "gpugr/gr/RouteForce.h"
#include "io_parser/gp/GPDatabase.h"

#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace ecc_placeopt::ops {

namespace {

/// Process-wide guard for Xplace's static global singletons (`db::setting`,
/// `gr::grSetting`, `utils::logger`, `utils::verbose_parser_log`), serializing
/// parser/router sessions and resetting mutable globals cleanly on exit.
std::mutex& xplace_global_mutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}

class XplaceGlobalSessionGuard {
 public:
  XplaceGlobalSessionGuard() : lock_(xplace_global_mutex()) {}
  ~XplaceGlobalSessionGuard() {
    db::setting.reset();
    gr::grSetting.reset();
    utils::verbose_parser_log = false;
    logger.reset_logger();
    logger.set_global_log_level(0);
  }
  XplaceGlobalSessionGuard(const XplaceGlobalSessionGuard&) = delete;
  XplaceGlobalSessionGuard& operator=(const XplaceGlobalSessionGuard&) = delete;

 private:
  std::unique_lock<std::mutex> lock_;
};

/// io_parser loadParams for the DEF + LEF list inputs DreamPlace passes.
void load_parser_params(const XplaceRouteRequest& request) {
  db::setting.reset();
  db::setting.DefFile = request.def_path;
  for (const auto& lef : request.lefs) db::setting.LefFiles.emplace_back(lef);
  db::setting.Format = "lefdef";
  db::setting.liteMode = true;
  db::setting.random_place = false;
  utils::verbose_parser_log = request.verbose_parser_log;
  // IOParser.check_params clamps < 0 to 0 and > 7 to 2; loadParams maps the
  // value to the identically numbered utils::log_level constant.
  const int level = request.log_level < 0 ? 0 : request.log_level > 7 ? 2 : request.log_level;
  logger.set_global_log_level(level);
  db::setting.numThreads = request.threads;
}

/// gpugr loadGRParams
void load_gr_params(const XplaceRouteRequest& request) {
  gr::grSetting.reset();
  gr::grSetting.clockNetNames.insert(request.clock_net_names.begin(), request.clock_net_names.end());
  gr::grSetting.deviceId = 0;
  gr::grSetting.routeXSize = request.route_xsize;
  gr::grSetting.routeYSize = request.route_ysize;
  gr::grSetting.bottomRoutingLayer = request.bottom_routing_layer;
  gr::grSetting.topRoutingLayer = request.top_routing_layer;
  gr::grSetting.rrrIters = request.rrr_iters;
  gr::grSetting.requestedWorkers = request.threads;
  if (gr::grSetting.requestedWorkers <= 0) throw std::runtime_error("gpugr threads must be positive");
  gr::grSetting.routeGuideFile = "";
  gr::grSetting.backend = gr::parseGGRBackend(request.backend);
  if ((gr::grSetting.backend == gr::GGRBackend::CPU_PR || gr::grSetting.backend == gr::GGRBackend::CPU_PR_MT)
      && gr::grSetting.rrrIters > 0) {
    throw std::runtime_error("backend=" + request.backend + " operation=load_gr_params only supports rrr_iters=0; CPU RRR is unsupported");
  }
  if (gr::grSetting.rrrIters < 0) throw std::runtime_error("gpugr rrr_iters must be non-negative");
  if (gr::grSetting.backend == gr::GGRBackend::CUDA) {
    throw std::runtime_error("backend=cuda operation=load_gr_params requested, but CUDA support is unavailable");
  }
}

/// result_maps.aggregate_layer_maps
torch::Tensor aggregate(const torch::Tensor& demand_map, const torch::Tensor& capacity_map, const torch::Tensor& layer_ids) {
  if (!layer_ids.numel()) return torch::zeros_like(demand_map[0]);
  auto demand = demand_map.index_select(0, layer_ids).sum(0);
  auto capacity = capacity_map.index_select(0, layer_ids).sum(0);
  const double floor = std::numeric_limits<float>::epsilon();
  return torch::where(capacity > floor, demand / capacity.clamp_min(floor), torch::zeros_like(demand));
}

/// decodeRoutePoint
std::tuple<int, int, int> decode_route_point(const gr::GRDatabase& grdb, int p) {
  int l = p / grdb.nMaxGrid / grdb.nMaxGrid;
  int x = p % (grdb.nMaxGrid * grdb.nMaxGrid) / grdb.nMaxGrid;
  int y = p % grdb.nMaxGrid;
  if (!(l & 1) ^ grdb.m1direction) std::swap(x, y);
  return {l, x, y};
}

// TimingRouteExport.cpp: unchanged traversal and insertion order.
using Point = std::tuple<int, int, int>;
int checkedIndex(std::size_t count) {
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("timing route export exceeds int32 index domain");
    }
    return static_cast<int>(count);
}

Point decode(const gr::GRDatabase& db, int encoded) {
    if (encoded < 0) throw std::runtime_error("negative timing route point");
    const int layer = encoded / db.nMaxGrid / db.nMaxGrid;
    int x = encoded % (db.nMaxGrid * db.nMaxGrid) / db.nMaxGrid;
    int y = encoded % db.nMaxGrid;
    if (!((layer & 1) ^ db.m1direction)) std::swap(x, y);
    if (layer >= db.nLayers || x >= db.xSize || y >= db.ySize) {
        throw std::runtime_error("timing route point outside routing grid");
    }
    return {layer, x, y};
}

nlohmann::ordered_json route_run_stats(const gr::RouteForce& routeforce) {
            const auto stats = routeforce.getRunStats();
            nlohmann::ordered_json result = nlohmann::ordered_json::object();
            result["schema_version"] = stats.schemaVersion;
            result["requested_workers"] = stats.requestedWorkers;
            result["effective_workers"] = stats.effectiveWorkers;
            result["batch_count"] = stats.batchCount;
            result["parallel_batch_count"] = stats.parallelBatchCount;
            result["conflict_batch_count"] = stats.conflictBatchCount;
            result["serial_fallback_batch_count"] = stats.serialFallbackBatchCount;
            result["max_batch_size"] = stats.maxBatchSize;
            result["batch_size_limit"] = stats.batchSizeLimit;
            result["batch_conflict_scan_limit"] = stats.batchConflictScanLimit;
            result["candidate_batch_count"] = stats.candidateBatchCount;
            result["candidate_batch_size_limit"] = stats.candidateBatchSizeLimit;
            result["packed_conflict_batch_count"] = stats.packedConflictBatchCount;
            result["scratch_bytes_per_worker"] = stats.scratchBytesPerWorker;
            result["memory_budget_bytes"] = stats.memoryBudgetBytes;
            result["route_hash64"] = stats.routeHash64;
            result["wire_map_hash64"] = stats.wireMapHash64;
            result["via_map_hash64"] = stats.viaMapHash64;
            result["worker_clamp_reason"] = stats.workerClampReason;
            result["terminal_status"] = stats.terminalStatus;
            result["flute_parallel"] = stats.fluteParallel;
            result["requested_rrr_iters"] = stats.requestedRrrIters;
            result["completed_rrr_iters"] = stats.completedRrrIters;
            result["best_state_restored"] = stats.bestStateRestored;
            result["maze_route_failure_count"] = stats.mazeRouteFailureCount;
            result["maze_failure_reasons"] = stats.mazeFailureReasons;
            result["conflict_fallback_count"] = stats.conflictFallbackCount;
            result["peak_memory_bytes"] = stats.peakMemoryBytes;
            result["memory_accounting"] = stats.memoryAccounting;
            result["maze_batch_size_limit"] = stats.mazeBatchSizeLimit;
            result["maze_max_batch_size"] = stats.mazeMaxBatchSize;
            nlohmann::ordered_json rrrIterations = nlohmann::ordered_json::array();
            auto iterationStats = [](const auto& iteration) {
                nlohmann::ordered_json item = nlohmann::ordered_json::object();
                item["iteration"] = iteration.iteration;
                item["selected_net_count"] = iteration.selectedNetCount;
                item["rerouted_net_count"] = iteration.reroutedNetCount;
                item["failed_net_count"] = iteration.failedNetCount;
                item["overflow_net_count"] = iteration.overflowNetCount;
                item["overflow_wire_resource_count"] = iteration.overflowWireResourceCount;
                item["overflow_via_resource_count"] = iteration.overflowViaResourceCount;
                item["overflow_wire_excess"] = iteration.overflowWireExcess;
                item["overflow_via_excess"] = iteration.overflowViaExcess;
                item["wire_length"] = iteration.wireLength;
                item["via_count"] = iteration.viaCount;
                item["routed_net_count"] = iteration.routedNetCount;
                item["failed_route_count"] = iteration.failedRouteCount;
                item["unrouted_net_count"] = iteration.unroutedNetCount;
                item["route_hash64"] = iteration.routeHash64;
                item["wire_map_hash64"] = iteration.wireMapHash64;
                item["via_map_hash64"] = iteration.viaMapHash64;
                item["best_state"] = iteration.bestState;
                item["parallel_batch_count"] = iteration.parallelBatchCount;
                item["conflict_fallback_count"] = iteration.conflictFallbackCount;
                item["search_seconds"] = iteration.searchSeconds;
                item["fallback_search_seconds"] = iteration.fallbackSearchSeconds;
                item["max_active_searches"] = iteration.maxActiveSearches;
                item["worker_search_seconds"] = iteration.workerSearchSeconds;
                item["coarse_build_seconds"] = iteration.coarseBuildSeconds;
                item["maze_coarsening_scale"] = iteration.mazeCoarseningScale;
                item["maze_coarse_x_size"] = iteration.mazeCoarseXSize;
                item["maze_coarse_y_size"] = iteration.mazeCoarseYSize;
                item["coarse_expanded_states"] = iteration.coarseExpandedStates;
                item["fine_expanded_states"] = iteration.fineExpandedStates;
                item["corridor_retries"] = iteration.corridorRetries;
                item["full_search_fallbacks"] = iteration.fullSearchFallbacks;
                item["cost_rebuild_seconds"] = iteration.costRebuildSeconds;
                item["commit_seconds"] = iteration.commitSeconds;
                item["rollback_seconds"] = iteration.rollbackSeconds;
                item["total_seconds"] = iteration.totalSeconds;
                return item;
            };
            if (stats.hasRouteQor) {
                result["initial_route_qor"] = iterationStats(stats.initialRouteQor);
                result["accepted_route_qor"] = iterationStats(stats.acceptedRouteQor);
            }
            for (const auto& iteration : stats.rrrIterations) {
                rrrIterations.push_back(iterationStats(iteration));
            }
            result["rrr_iterations"] = rrrIterations;
            result["cost_map_seconds"] = stats.costMapSeconds;
            result["batch_schedule_seconds"] = stats.batchScheduleSeconds;
            result["prepare_seconds"] = stats.prepareSeconds;
            result["flute_wait_seconds"] = stats.fluteWaitSeconds;
            result["flute_wall_seconds"] = stats.fluteWallSeconds;
            result["candidate_seconds"] = stats.candidateSeconds;
            result["commit_seconds"] = stats.commitSeconds;
            result["serial_fallback_seconds"] = stats.serialFallbackSeconds;
            result["overflow_mark_seconds"] = stats.overflowMarkSeconds;
            result["total_seconds"] = stats.totalSeconds;
            return result;
}

XplaceTimingRoutePack export_timing_routes(gr::RouteForce& routeforce) {
    auto& db = routeforce.getGRDatabase();
    const auto routes = routeforce.getRawRoutes();
    const auto& pins = db.gpdb.getPins();
    if (routes.size() != db.grNets.size() || routes.size() != db.rawdb.nets.size()) {
        throw std::runtime_error("timing route/net domain mismatch");
    }
    if (db.microns <= 0) throw std::runtime_error("invalid timing route DBU units");

    std::vector<int> vertexNet, vertexLayer, vertexX, vertexY;
    std::vector<int> edgeFrom, edgeTo, edgeKind, netVertexStart{0}, netEdgeStart{0};
    std::vector<int> pinVertex(pins.size(), -1), pinLayer(pins.size(), -1);
    std::vector<int> pinPhysicalLayer(pins.size(), -1), pinNet(pins.size(), -1);
    std::vector<int> pinX(pins.size(), 0), pinY(pins.size(), 0);
    std::vector<int> pinShape(pins.size() * 4, 0), pinDriver(pins.size(), 0);
    std::vector<int> pinLocalPathMissing(pins.size(), 1), netStatus;
    std::vector<int> netExclusion, fanout;
    std::vector<std::string> netNames, pinNames;
    for (const auto& pin : pins) pinNames.push_back(pin.getName());
    int duplicateEdges = 0;
    int missingLocalPaths = 0;
    int clampedLayers = 0;
    int clockCount = 0, highFanoutCount = 0;

    for (std::size_t netId = 0; netId < routes.size(); ++netId) {
        const auto& net = db.grNets[netId];
        const auto* rawNet = db.rawdb.nets[netId];
        netNames.push_back(rawNet->name);
        const auto& raw = routes[netId];
        // 0=routed, 1=coincident/single group, 2=failed, 3=unrouted, 4=excluded.
        netStatus.push_back(net.exclusion != gr::NetExclusion::None ? 4 :
                            raw.empty() || raw[0] < 0 ? 2 : net.noroute ? 1 : raw[0] == 0 ? 3 : 0);
        netExclusion.push_back(static_cast<int>(net.exclusion));
        fanout.push_back(gr::netFanout(*rawNet));
        clockCount += net.exclusion == gr::NetExclusion::Clock;
        highFanoutCount += net.exclusion == gr::NetExclusion::HighFanout;
        std::map<Point, int> vertices;
        std::set<std::pair<int, int>> edges;
        auto vertex = [&](Point point) {
            auto it = vertices.find(point);
            if (it != vertices.end()) return it->second;
            const auto [layer, x, y] = point;
            if (layer < 0 || layer >= db.nLayers || x < 0 || x >= db.xSize || y < 0 || y >= db.ySize) {
                throw std::runtime_error("timing route vertex outside routing grid");
            }
            const int id = checkedIndex(vertexNet.size());
            vertices.emplace(point, id);
            vertexNet.push_back(checkedIndex(netId));
            vertexLayer.push_back(layer);
            vertexX.push_back(db.gridCenters[0][x]);
            vertexY.push_back(db.gridCenters[1][y]);
            return id;
        };
        auto edge = [&](Point a, Point b, int kind) {
            int u = vertex(a), v = vertex(b);
            auto key = std::minmax(u, v);
            if (!edges.emplace(key.first, key.second).second) {
                ++duplicateEdges;
                return;
            }
            checkedIndex(edgeFrom.size() + 1);
            edgeFrom.push_back(u);
            edgeTo.push_back(v);
            edgeKind.push_back(kind);  // 0=wire, 1=adjacent-layer via
        };
        if (!raw.empty() && raw[0] > 0) {
            if (raw[0] != checkedIndex(raw.size()) || raw[0] % 2 != 1) {
                throw std::runtime_error("malformed timing raw route");
            }
            for (int i = 1; i + 1 < raw[0]; i += 2) {
                auto [layer, x, y] = decode(db, raw[i]);
                const int span = raw[i + 1];
                if (span == -1) {
                    edge({layer, x, y}, {layer + 1, x, y}, 1);
                } else if (span > 0) {
                    const bool vertical = ((layer & 1) ^ db.m1direction);
                    for (int k = 0; k < span; ++k) {
                        edge({layer, x + (vertical ? 0 : k), y + (vertical ? k : 0)},
                             {layer, x + (vertical ? 0 : k + 1), y + (vertical ? k + 1 : 0)}, 0);
                    }
                } else {
                    throw std::runtime_error("unsupported timing route span for net " +
                                             rawNet->name + " at record " + std::to_string(i));
                }
            }
        }
        // Use each pin's recorded setup choice, including same-gcell pins.
        // Missing local access stays explicit; no wire or via is invented.
        for (const auto& access : net.pinAccess) {
            const int p = access.gpdbPinId;
            if (p < 0 || p >= checkedIndex(pins.size()) || pinVertex[p] != -1) {
                throw std::runtime_error("invalid or duplicate timing pin access");
            }
            pinVertex[p] = vertex({access.layer, access.x, access.y});
            pinNet[p] = checkedIndex(netId);
            pinLayer[p] = access.layer;
            pinPhysicalLayer[p] = access.physicalLayer;
            // The timing estimator uses the selected physical shape's center;
            // the router's actual gcell/layer choice remains unchanged.
            pinX[p] = access.lx + (static_cast<int64_t>(access.hx) - access.lx) / 2;
            pinY[p] = access.ly + (static_cast<int64_t>(access.hy) - access.ly) / 2;
            const int cx = db.gridCenters[0][access.x], cy = db.gridCenters[1][access.y];
            const bool onShape = access.layer == access.physicalLayer &&
                                 access.lx <= cx && cx <= access.hx &&
                                 access.ly <= cy && cy <= access.hy;
            pinLocalPathMissing[p] = !onShape;
            missingLocalPaths += !onShape;
            clampedLayers += access.layer != access.physicalLayer;
            const int bounds[] = {access.lx, access.ly, access.hx, access.hy};
            std::copy(bounds, bounds + 4, pinShape.begin() + 4 * p);
        }
        for (const auto* pin : rawNet->pins) {
            if (pin->gpdb_id < 0) continue;
            const int p = pin->gpdb_id;
            if (p >= checkedIndex(pins.size())) throw std::runtime_error("raw timing pin ID out of range");
            pinNet[p] = checkedIndex(netId);
            // The DEF parser already reverses port direction into the net
            // domain (a chip INPUT is an electrical output).
            pinDriver[p] = pin->type->direction() == 'o';
        }
        netVertexStart.push_back(checkedIndex(vertexNet.size()));
        netEdgeStart.push_back(checkedIndex(edgeFrom.size()));
    }
    XplaceTimingRoutePack result;
    result.vertex_net = std::move(vertexNet);
    result.vertex_layer = std::move(vertexLayer);
    result.vertex_x_dbu = std::move(vertexX);
    result.vertex_y_dbu = std::move(vertexY);
    result.edge_from = std::move(edgeFrom);
    result.edge_to = std::move(edgeTo);
    result.edge_kind = std::move(edgeKind);
    result.net_vertex_start = std::move(netVertexStart);
    result.net_edge_start = std::move(netEdgeStart);
    result.net_status = std::move(netStatus);
    result.net_exclusion_reason = std::move(netExclusion);
    result.net_fanout = std::move(fanout);
    result.excluded_clock_net_count = clockCount;
    result.excluded_high_fanout_net_count = highFanoutCount;
    result.max_gr_fanout = gr::MAX_GR_FANOUT;
    result.pin_vertex = std::move(pinVertex);
    result.pin_net = std::move(pinNet);
    result.pin_is_driver = std::move(pinDriver);
    result.pin_access_layer = std::move(pinLayer);
    result.pin_physical_layer = std::move(pinPhysicalLayer);
    result.pin_x_dbu = std::move(pinX);
    result.pin_y_dbu = std::move(pinY);
    result.pin_shape_dbu = std::move(pinShape);
    result.pin_local_path_missing = std::move(pinLocalPathMissing);
    result.pin_names = pinNames;
    result.net_names = netNames;
    result.layer_names = db.routingLayerNames();
    result.dbu_per_micron = db.microns;
    result.duplicate_edge_count = duplicateEdges;
    result.missing_local_path_count = missingLocalPaths;
    result.clamped_pin_layer_count = clampedLayers;
    result.pin_access_model = "router_selected_gcell_with_physical_shape_evidence";
    return result;
}

/// buildRouteEntries with decodeWireEntry / decodeViaEntry
std::vector<XplaceNetRoute> build_route_entries(gr::RouteForce& routeforce) {
  std::vector<XplaceNetRoute> all_nets;
  auto raw_routes = routeforce.getRawRoutes();
  auto& grdb = routeforce.getGRDatabase();
  std::vector<std::string> rlayer_names(grdb.rawdb.getNumRLayers());
  for (int l = 0; l < grdb.rawdb.getNumRLayers(); l++) rlayer_names[l] = grdb.rawdb.getRLayer(l)->name();
  const auto& gp_nets = grdb.gpdb.getNets();
  all_nets.reserve(raw_routes.size());
  for (size_t net_id = 0; net_id < raw_routes.size(); net_id++) {
    XplaceNetRoute net;
    const auto& raw_route = raw_routes[net_id];
    net.route_failed = raw_route.empty() || raw_route[0] < 0;
    net.net_id = static_cast<int>(net_id);
    if (net_id < gp_nets.size()) {
      const int rawdb_net_id = gp_nets[net_id].getOriDBId();
      net.net_name = 0 <= rawdb_net_id && rawdb_net_id < static_cast<int>(grdb.rawdb.nets.size())
                         ? grdb.rawdb.nets[rawdb_net_id]->name
                         : gp_nets[net_id].getName();
    }
    if (!net.route_failed && !raw_route.empty()) {
      const int route_end = std::min<int>(raw_route.size(), raw_route[0]);
      for (int i = 1, order = 0; i + 1 < route_end; i += 2, order++) {
        const int p = raw_route[i];
        const int span = raw_route[i + 1];
        if (span <= 0 && span != -1) continue;
        auto [l, x, y] = decode_route_point(grdb, p);
        XplaceRouteEntry entry;
        entry.order = order;
        entry.layer_name = rlayer_names[l];
        if (span > 0) {
          entry.vertical = (l & 1) ^ grdb.m1direction;
          entry.grid_x1 = x;
          entry.grid_y1 = y;
          entry.grid_x2 = entry.vertical ? x : x + span;
          entry.grid_y2 = entry.vertical ? y + span : y;
        } else {
          entry.wire = false;
          entry.grid_x1 = entry.grid_x2 = x;
          entry.grid_y1 = entry.grid_y2 = y;
        }
        entry.dbu_center_x1 = grdb.gridCenters[0][entry.grid_x1];
        entry.dbu_center_y1 = grdb.gridCenters[1][entry.grid_y1];
        entry.dbu_center_x2 = grdb.gridCenters[0][entry.grid_x2];
        entry.dbu_center_y2 = grdb.gridCenters[1][entry.grid_y2];
        net.entries.push_back(std::move(entry));
      }
    }
    all_nets.push_back(std::move(net));
  }
  return all_nets;
}

/// Flute.register: the LUT is read once per process (_register_flute_once).
void register_flute(const XplaceRouteRequest& request) {
  static std::once_flag flute_once;
  std::call_once(flute_once, [&] { XplaceFlute::readLUT(request.powv_path, request.post_path); });
}

/// IOParser.read in lite mode, or direct in-memory iDB population when request.use_idb_design is set.
std::pair<std::shared_ptr<db::Database>, std::shared_ptr<gp::GPDatabase>> parse(const XplaceRouteRequest& request) {
  load_parser_params(request);
  auto rawdb = std::make_shared<db::Database>();
  if (request.use_idb_design) {
    for (const auto& lef : request.lefs) {
      if (!rawdb->readLEF(lef)) {
        throw std::runtime_error("Xplace failed to read LEF: " + lef);
      }
    }
    rawdb->lef_read = true;
    detail::populate_xplace_db_from_idb(*rawdb);
    rawdb->def_read = true;
  } else {
    rawdb->load();
  }
  rawdb->setup();
  auto gpdb = std::make_shared<gp::GPDatabase>(rawdb);
  gpdb->setup();
  return {rawdb, gpdb};
}

XplaceRouteResult route(const XplaceRouteRequest& request, const std::shared_ptr<db::Database>& rawdb,
                        const std::shared_ptr<gp::GPDatabase>& gpdb, bool skip_m1_route);

}  // namespace

XplaceRouteResult run_xplace_gpugr(const XplaceRouteRequest& request, bool skip_m1_route) {
  XplaceGlobalSessionGuard guard;
  register_flute(request);
  auto [rawdb, gpdb] = parse(request);
  return route(request, rawdb, gpdb, skip_m1_route);
}

struct XplaceParserCache::State {
  std::shared_ptr<db::Database> rawdb;
  std::shared_ptr<gp::GPDatabase> gpdb;
  std::vector<std::string> node_names;
  torch::Tensor movable_node_ids, full_node_lpos;
  std::vector<std::pair<int, int>> row_y_orient_pairs;
  bool from_idb = false;
};

XplaceParserCache::XplaceParserCache() = default;
XplaceParserCache::~XplaceParserCache() = default;
XplaceParserCache::XplaceParserCache(XplaceParserCache&&) noexcept = default;
XplaceParserCache& XplaceParserCache::operator=(XplaceParserCache&&) noexcept = default;

bool XplaceParserCache::has_cached_state() const { return static_cast<bool>(state_); }

void XplaceParserCache::reset() { state_.reset(); }

bool XplaceParserCache::would_hit(const std::vector<std::string>& node_names) const {
  if (!state_ || !state_->rawdb || node_names.empty() || state_->node_names != node_names) {
    return false;
  }
  if (state_->from_idb && has_active_idb_design()) {
    return detail::xplace_db_matches_idb(*state_->rawdb, /*require_same_masters=*/true);
  }
  return true;
}

XplaceRouteResult XplaceParserCache::run(const XplaceRouteRequest& request, const std::vector<std::string>& node_names,
                                         const torch::Tensor& node_lpos, bool skip_m1_route) {
  XplaceGlobalSessionGuard guard;
  register_flute(request);
  if (would_hit(node_names)) {
    auto& c = *state_;
    load_parser_params(request);
    // _apply_parser_cache_node_lpos (ECC: like the iEDA write-back)
    c.full_node_lpos.index_copy_(0, c.movable_node_ids, node_lpos);
    c.gpdb->applyNodeLPosLikeIEDAWriteback(c.full_node_lpos, c.row_y_orient_pairs);
    c.gpdb->reset();
    c.gpdb->setup();
    return route(request, c.rawdb, c.gpdb, skip_m1_route);
  }
  auto [rawdb, gpdb] = parse(request);
  // _store_parser_cache: map the movable names to gpdb node ids
  std::unordered_map<std::string, int64_t> name_to_gpdb_id;
  const auto& gpdb_names = gpdb->getNodeNames();
  name_to_gpdb_id.reserve(gpdb_names.size());
  for (std::size_t i = 0; i < gpdb_names.size(); ++i) name_to_gpdb_id.emplace(gpdb_names[i], static_cast<int64_t>(i));
  std::vector<int64_t> ids;
  ids.reserve(node_names.size());
  for (const auto& name : node_names) {
    auto it = name_to_gpdb_id.find(name);
    if (it == name_to_gpdb_id.end()) throw std::runtime_error("Cannot cache gpugr parser DB because AutoDMP nodes are missing in gpdb: " + name);
    ids.push_back(it->second);
  }
  auto result = route(request, rawdb, gpdb, skip_m1_route);
  state_ = std::make_unique<State>();
  state_->rawdb = rawdb;
  state_->gpdb = gpdb;
  state_->node_names = node_names;
  state_->movable_node_ids = torch::tensor(ids, torch::kLong);
  state_->full_node_lpos = gpdb->getNodeLPosTensor().to(torch::kFloat32).contiguous();
  state_->row_y_orient_pairs = gpdb->getRowYOrientPairs();
  state_->from_idb = request.use_idb_design;
  return result;
}

XplaceRouteResult XplaceParserCache::run_from_idb(const XplaceRouteRequest& request, const std::vector<std::string>& node_names,
                                                  const torch::Tensor& node_lpos, bool skip_m1_route) {
  XplaceRouteRequest mem_req = request;
  mem_req.use_idb_design = true;
  mem_req.def_path.clear();
  return run(mem_req, node_names, node_lpos, skip_m1_route);
}

XplaceRouteResult XplaceParserCache::sync_from_idb_and_route(const XplaceRouteRequest& request, bool skip_m1_route) {
  XplaceGlobalSessionGuard guard;
  register_flute(request);
  XplaceRouteRequest mem_req = request;
  mem_req.use_idb_design = true;
  mem_req.def_path.clear();

  if (!has_active_idb_design()) {
    throw std::runtime_error("sync_from_idb_and_route requires an active iDB design");
  }

  if (state_ && state_->rawdb && state_->gpdb) {
    load_parser_params(mem_req);
    if (detail::sync_xplace_db_from_idb(*state_->rawdb)) {
      state_->gpdb->reset();
      state_->gpdb->setup();
      if (!state_->node_names.empty()) {
        state_->full_node_lpos = state_->gpdb->getNodeLPosTensor().to(torch::kFloat32).contiguous();
      }
      return route(mem_req, state_->rawdb, state_->gpdb, skip_m1_route);
    }
  }

  auto [rawdb, gpdb] = parse(mem_req);
  auto result = route(mem_req, rawdb, gpdb, skip_m1_route);
  state_ = std::make_unique<State>();
  state_->rawdb = rawdb;
  state_->gpdb = gpdb;
  state_->row_y_orient_pairs = gpdb->getRowYOrientPairs();
  state_->from_idb = true;
  return result;
}

namespace {

XplaceRouteResult route(const XplaceRouteRequest& request, const std::shared_ptr<db::Database>& rawdb,
                        const std::shared_ptr<gp::GPDatabase>& gpdb, bool skip_m1_route) {
  load_gr_params(request);
  logger.enable_logger();
  auto grdb = std::make_shared<gr::GRDatabase>(rawdb, gpdb);
  logger.reset_logger();
  logger.enable_logger();
  auto routeforce = std::make_shared<gr::RouteForce>(grdb);
  logger.reset_logger();
  routeforce->run_ggr();

  XplaceRouteResult result;
  if (request.include_route_entries) result.route_entries = build_route_entries(*routeforce);
  if (request.include_timing_route_pack) {
    result.timing_route_pack = export_timing_routes(*routeforce);
    result.native_route_stats = route_run_stats(*routeforce);
  }
  const auto& die = gpdb->getDieInfo();
  result.die_info = {static_cast<double>(std::get<0>(die)), static_cast<double>(std::get<1>(die)),
                     static_cast<double>(std::get<2>(die)), static_cast<double>(std::get<3>(die))};

  // _compute_maps
  auto [dmd_map, wire_dmd_map, via_dmd_map] = routeforce->getDemandMap();
  auto cap_map = routeforce->getCapacityMap();
  auto raw_wire_dmd_map = routeforce->getRawWireDemandMap();
  auto fix_usage_map = routeforce->getFixUsageMap();
  auto mov_usage_map = routeforce->getMovUsageMap();
  const auto device = dmd_map.device();
  wire_dmd_map = wire_dmd_map.to(device); via_dmd_map = via_dmd_map.to(device); cap_map = cap_map.to(device);
  raw_wire_dmd_map = raw_wire_dmd_map.to(device); fix_usage_map = fix_usage_map.to(device); mov_usage_map = mov_usage_map.to(device);
  const int64_t layer_count = dmd_map.size(0);
  const auto [begin, end] = routeforce->getRoutingLayerRange();
  if (begin < 0 || end >= layer_count || begin > end) {
    throw std::runtime_error("GGR routing layer range [" + std::to_string(begin) + ", " + std::to_string(end) + "] is invalid for "
                             + std::to_string(layer_count) + " layers");
  }
  result.routing_layer_range = {begin, end};
  result.routing_layer_names = routeforce->getRoutingLayerNames();
  auto layer_ids = torch::arange(layer_count, torch::TensorOptions().dtype(torch::kLong).device(device));
  auto enabled = (layer_ids >= begin) & (layer_ids <= end);
  auto mask = enabled.view({-1, 1, 1});
  auto window = [&](const torch::Tensor& t) { return torch::where(mask, t, torch::zeros_like(t)); };
  dmd_map = window(dmd_map); wire_dmd_map = window(wire_dmd_map); via_dmd_map = window(via_dmd_map);
  raw_wire_dmd_map = window(raw_wire_dmd_map); fix_usage_map = window(fix_usage_map); mov_usage_map = window(mov_usage_map);
  cap_map = window(cap_map);
  const int m1direction = gpdb->getM1Direction();
  int h_id = m1direction ? 1 : 0, v_id = m1direction ? 0 : 1;
  auto route_layers = enabled.clone();
  if (skip_m1_route) {
    route_layers &= layer_ids != 0;
    if (h_id == 0) h_id += 2;
    if (v_id == 0) v_id += 2;
  }
  auto h_ids = torch::nonzero(route_layers & ((layer_ids % 2) == (h_id % 2))).flatten();
  auto v_ids = torch::nonzero(route_layers & ((layer_ids % 2) == (v_id % 2))).flatten();
  auto union_ids = torch::nonzero(route_layers).flatten();
  auto& maps = result.maps;
  maps.cg_map_h_raw = aggregate(dmd_map, cap_map, h_ids);
  maps.cg_map_v_raw = aggregate(dmd_map, cap_map, v_ids);
  maps.cg_map_union_raw = aggregate(dmd_map, cap_map, union_ids);
  maps.cg_map_h_overflow = torch::clamp_min(maps.cg_map_h_raw - 1.0, 0.0);
  maps.cg_map_v_overflow = torch::clamp_min(maps.cg_map_v_raw - 1.0, 0.0);
  maps.cg_map_union_overflow = torch::clamp_min(maps.cg_map_union_raw - 1.0, 0.0);
  auto effective_demand = wire_dmd_map + via_dmd_map;
  auto effective_capacity = torch::clamp_min(cap_map - fix_usage_map - mov_usage_map, std::numeric_limits<float>::epsilon());
  maps.cg_map_h_effective_raw = aggregate(effective_demand, effective_capacity, h_ids);
  maps.cg_map_v_effective_raw = aggregate(effective_demand, effective_capacity, v_ids);
  maps.cg_map_h_effective_overflow = torch::clamp_min(maps.cg_map_h_effective_raw - 1.0, 0.0);
  maps.cg_map_v_effective_overflow = torch::clamp_min(maps.cg_map_v_effective_raw - 1.0, 0.0);
  maps.dmd_map = dmd_map;
  maps.raw_wire_demand_map = raw_wire_dmd_map;
  maps.wire_demand_map = wire_dmd_map;
  maps.via_demand_map = via_dmd_map;
  maps.fix_usage_map = fix_usage_map;
  maps.mov_usage_map = mov_usage_map;
  maps.capacity_map = cap_map;
  maps.for_each_named_tensor([](const char* name, const torch::Tensor& value) {
    if (!torch::isfinite(value).all().item<bool>()) throw std::runtime_error(std::string("GPUGR map plane ") + name + " is not finite");
  });

  // metrics_core
  result.num_ovfl_nets = routeforce->getNumOvflNets();
  const auto [step_x, step_y] = routeforce->getGcellStep();
  const auto layer_pitch = routeforce->getLayerPitch();
  const double m2_pitch = layer_pitch.size() > 1 ? layer_pitch[1] : layer_pitch[0];
  const auto [wirelength, vias] = grdb->reportGRStat();
  // calc_gr_wl_via: Python int arithmetic, then true division
  result.gr_wirelength = static_cast<double>(static_cast<int64_t>(wirelength) * std::max(step_x, step_y)) / m2_pitch;
  result.gr_num_vias = vias;
  // estimate_num_shorts on the windowed maps
  {
    const auto layer_width = routeforce->getLayerWidth();
    const double microns = routeforce->getMicrons();
    const int h = m1direction ? 1 : 0, v = m1direction ? 0 : 1;
    auto layer_area = torch::tensor(std::vector<int64_t>(layer_width.begin(), layer_width.end()))
                          .to(cap_map.scalar_type()).to(cap_map.device());
    layer_area.slice(0, h, layer_area.numel(), 2).mul_(step_x / microns / m2_pitch / m2_pitch);
    layer_area.slice(0, v, layer_area.numel(), 2).mul_(step_y / microns / m2_pitch / m2_pitch);
    auto wire_ovfl = (wire_dmd_map - cap_map).clamp_min_(0.0);
    auto short_area = (wire_ovfl.sum({1, 2}) * layer_area).sum();
    auto via_ovfl_mask = (wire_dmd_map > cap_map).to(torch::kFloat32);
    auto short_vias = (via_ovfl_mask * via_dmd_map).sum();
    result.gr_est_shorts = (short_area + short_vias).item<double>();
  }
  return result;
}

}  // namespace

}  // namespace ecc_placeopt::ops
