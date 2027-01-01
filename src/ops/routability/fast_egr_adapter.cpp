#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/flows/unified_flow_types.hpp>
#include <ecc_placeopt/ops/gpugr/gpugr.h>
#include <ecc_placeopt/ops/gr_parasitics/gr_parasitics.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/parasitics/captbl_3d_model.hpp>
#include <ecc_placeopt/runtime_profile.h>

#include "FastEgr.hpp"
#include "PlaceoptSession.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ecc_placeopt::ops {

struct FastEgrAdapterState {
  struct SessionKey {
    std::string bbox_mode;
    std::array<int64_t, 4> bounds_milli{0, 0, 0, 0};
    int32_t nx = 0;
    int32_t ny = 0;
    int32_t min_layer_idx = -1;
    int32_t max_layer_idx = -1;
    std::string bottom_layer;
    std::string top_layer;
    int32_t threads = 0;

    bool operator==(const SessionKey& o) const = default;
  };

  std::unique_ptr<irt::FastEgrSession> l_shape_session;
  SessionKey l_shape_key;
  bool has_l_shape_key = false;

  std::unique_ptr<irt::FastEgrSession> area_adjust_session;
  SessionKey area_adjust_key;
  bool has_area_adjust_key = false;

  uint64_t node_size_sig = 0;
  bool has_node_size_sig = false;
  torch::Tensor last_pos;

  // The sizer overlay is independent of GP topology and CLI overrides.
  struct StarSizerConfig {
    ExactEgrRcInputs::File file;
    nlohmann::json json;
    std::string captbl_file;
    double late_temp_c = 25.0;
  } star_sizer;

  // Cached layout specification and per-layer RC table for StarTdp FastEGR calibration
  struct FastEgrStarCache {
    bool initialized = false;
    bool available = false;
    ExactEgrRcInputs inputs;
    int64_t num_nets = 0;
    int64_t num_pins = 0;
    int32_t micron_dbu = 1000;
    int32_t die_xl = 0;
    int32_t die_yl = 0;
    int32_t die_xh = 0;
    int32_t die_yh = 0;
    struct LayerInfo {
      std::string name;
      bool horizontal = true;
      int32_t pitch_dbu = 0;
      int32_t min_width_dbu = 0;
    };
    std::vector<LayerInfo> layers;
    std::unique_ptr<irt::FastEgrSession> session;
    GRRCParameters gr_rc;
    parasitics::CapTable3DModel captbl_model;
    std::vector<int8_t> pin_phys_layer;
    std::unordered_set<int32_t> clock_nets;
    GRPinMapping gr_mapping;
    bool gr_mapping_ready = false;
    double min_r_bound = 0.0;
    double max_r_bound = 0.0;
    double min_c_bound = 0.0;
    double max_c_bound = 0.0;
    int32_t gcell_pitch_dbu = 2000;
    int32_t bot_active_layer = 0;
    int32_t top_active_layer = 0;
    int32_t pref_h_layer = 0;
    int32_t pref_v_layer = 0;
  };
  FastEgrStarCache star_egr_cache;
  ExactEgrCongestionSnapshot last_exact_egr_congestion;
};

namespace {

int32_t coord_to_gcell(const std::vector<int32_t>& edges, int32_t coord) {
  if (edges.size() < 2) return 0;
  const int32_t n = static_cast<int32_t>(edges.size()) - 1;
  auto it = std::upper_bound(edges.begin(), edges.end(), coord);
  int32_t idx = static_cast<int32_t>(it - edges.begin()) - 1;
  return std::clamp<int32_t>(idx, 0, n - 1);
}

void cache_fast_egr_congestion(FastEgrAdapterState& st,
                               const irt::FastEgrResult& res,
                               const irt::FastEgrGrid& grid,
                               int64_t routed_nets) {
  const int32_t nx = grid.nx;
  const int32_t ny = grid.ny;
  if (nx <= 0 || ny <= 0 || grid.x_edges.size() < 2 || grid.y_edges.size() < 2) return;

  ExactEgrCongestionSnapshot snap;
  snap.valid = true;
  snap.overflow_tracks = res.est_shorts;
  snap.overflow_threshold = std::max(50.0, 0.005 * static_cast<double>(std::max<int64_t>(0, routed_nets)));
  snap.max_util = std::max(res.h_util_max, res.v_util_max);
  snap.routed_nets = routed_nets;
  snap.nx = nx;
  snap.ny = ny;
  snap.bounds_dbu = {
      grid.x_edges.front(),
      grid.y_edges.front(),
      grid.x_edges.back(),
      grid.y_edges.back(),
  };

  const size_t ncells = static_cast<size_t>(nx) * static_cast<size_t>(ny);
  int64_t ovfl_edges = 0;
  const bool store_maps = (snap.overflow_tracks > 2.0 * snap.overflow_threshold);
  if (store_maps) {
    snap.h_ovfl_xy.assign(ncells, 0.0f);
    snap.v_ovfl_xy.assign(ncells, 0.0f);
  }
  const bool has_h = (res.overflow_h.size() == ncells && res.raw_capacity_h.size() == ncells);
  const bool has_v = (res.overflow_v.size() == ncells && res.raw_capacity_v.size() == ncells);
  for (size_t i = 0; i < ncells; ++i) {
    if (has_h && res.overflow_h[i] > 0.0f) {
      ++ovfl_edges;
      if (store_maps) {
        const float cap = std::max(1.0f, res.raw_capacity_h[i] - (i < res.fix_usage_h.size() ? res.fix_usage_h[i] : 0.0f));
        snap.h_ovfl_xy[i] = res.overflow_h[i] / cap;
      }
    }
    if (has_v && res.overflow_v[i] > 0.0f) {
      ++ovfl_edges;
      if (store_maps) {
        const float cap = std::max(1.0f, res.raw_capacity_v[i] - (i < res.fix_usage_v.size() ? res.fix_usage_v[i] : 0.0f));
        snap.v_ovfl_xy[i] = res.overflow_v[i] / cap;
      }
    }
  }
  snap.overflow_edges = ovfl_edges;
  st.last_exact_egr_congestion = std::move(snap);
}

FastEgrAdapterState& get_adapter_state(const MacroPlaceDB& placedb) {
  if (!placedb.fast_egr_state) {
    placedb.fast_egr_state = std::make_shared<FastEgrAdapterState>();
  }
  return *placedb.fast_egr_state;
}

std::pair<double, std::array<double, 2>> coordinate_transform(const PlaceOptConfig& cfg) {
  const double sf = cfg.geometry.scale_factor != 0.0 ? cfg.geometry.scale_factor : 1.0;
  return {1.0 / sf, {cfg.geometry.shift_factor[0], cfg.geometry.shift_factor[1]}};
}

std::array<double, 4> core_bounds_dbu(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  const auto [unscale, shift] = coordinate_transform(cfg);
  return {
      placedb.xl * unscale + shift[0],
      placedb.yl * unscale + shift[1],
      placedb.xh * unscale + shift[0],
      placedb.yh * unscale + shift[1],
  };
}

std::array<double, 4> routing_grid_bounds_dbu(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  const auto [unscale, shift] = coordinate_transform(cfg);
  double xl = placedb.routing_grid_xl;
  double yl = placedb.routing_grid_yl;
  double xh = placedb.routing_grid_xh;
  double yh = placedb.routing_grid_yh;
  if (!(xh > xl && yh > yl)) {
    xl = placedb.xl;
    yl = placedb.yl;
    xh = placedb.xh;
    yh = placedb.yh;
  }
  return {
      xl * unscale + shift[0],
      yl * unscale + shift[1],
      xh * unscale + shift[0],
      yh * unscale + shift[1],
  };
}

std::array<int64_t, 4> round_bounds_milli(const std::array<double, 4>& b) {
  return {
      static_cast<int64_t>(std::llround(b[0] * 1000.0)),
      static_cast<int64_t>(std::llround(b[1] * 1000.0)),
      static_cast<int64_t>(std::llround(b[2] * 1000.0)),
      static_cast<int64_t>(std::llround(b[3] * 1000.0)),
  };
}

std::string resolve_bottom_layer(const PlaceOptConfig& cfg) {
  return !cfg.routability.fast_egr_bottom_routing_layer.empty()
             ? cfg.routability.fast_egr_bottom_routing_layer
             : cfg.routability.gpugr_bottom_routing_layer;
}

std::string resolve_top_layer(const PlaceOptConfig& cfg) {
  return !cfg.routability.fast_egr_top_routing_layer.empty()
             ? cfg.routability.fast_egr_top_routing_layer
             : cfg.routability.gpugr_top_routing_layer;
}

std::vector<int32_t> ignored_clock_net_ids(const MacroPlaceDB& placedb) {
  return collect_fast_egr_ignored_net_ids(placedb, /*max_net_degree=*/0);
}

uint64_t compute_node_size_hash(const MacroPlaceDB& placedb, const torch::Tensor& live_sx,
                                const torch::Tensor& live_sy) {
  auto fnv_mix = [](uint64_t h, const void* ptr, size_t nbytes) -> uint64_t {
    const auto* bytes = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < nbytes; ++i) {
      h ^= bytes[i];
      h *= 1099511628211ULL;
    }
    return h;
  };
  uint64_t h = 14695981039346656037ULL;
  const int64_t nm = placedb.num_movable_nodes();
  h = fnv_mix(h, &nm, sizeof(nm));
  if (static_cast<int64_t>(placedb.node_size_x.size()) >= nm) {
    h = fnv_mix(h, placedb.node_size_x.data(), static_cast<size_t>(nm) * sizeof(MacroPlaceDB::Real));
    h = fnv_mix(h, placedb.node_size_y.data(), static_cast<size_t>(nm) * sizeof(MacroPlaceDB::Real));
  }
  if (live_sx.defined() && live_sx.numel() >= nm) {
    auto sx = live_sx.slice(0, 0, nm).detach().to(torch::kCPU, torch::kFloat32).contiguous();
    h = fnv_mix(h, sx.data_ptr<float>(), static_cast<size_t>(nm) * sizeof(float));
  }
  if (live_sy.defined() && live_sy.numel() >= nm) {
    auto sy = live_sy.slice(0, 0, nm).detach().to(torch::kCPU, torch::kFloat32).contiguous();
    h = fnv_mix(h, sy.data_ptr<float>(), static_cast<size_t>(nm) * sizeof(float));
  }
  return h;
}

struct ExtractedSteiner {
  std::vector<float> sx;
  std::vector<float> sy;
  std::vector<int32_t> u;
  std::vector<int32_t> v;
  std::vector<int32_t> edge_net_id;
  int32_t num_real_pins = 0;
};

ExtractedSteiner extract_steiner_topology(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                          const SteinerTopo& topo) {
  ExtractedSteiner out;
  const auto [unscale, shift] = coordinate_transform(cfg);
  const float unscale_f = static_cast<float>(unscale);
  const float shx = static_cast<float>(shift[0]);
  const float shy = static_cast<float>(shift[1]);

  auto nx_t = topo.newx.detach().to(torch::kCPU, torch::kFloat32).contiguous();
  auto ny_t = topo.newy.detach().to(torch::kCPU, torch::kFloat32).contiguous();
  const int32_t num_vertices = static_cast<int32_t>(nx_t.numel());
  out.sx.resize(static_cast<size_t>(num_vertices));
  out.sy.resize(static_cast<size_t>(num_vertices));
  const float* nxp = nx_t.data_ptr<float>();
  const float* nyp = ny_t.data_ptr<float>();
  for (int32_t i = 0; i < num_vertices; ++i) {
    out.sx[static_cast<size_t>(i)] = nxp[i] * unscale_f + shx;
    out.sy[static_cast<size_t>(i)] = nyp[i] * unscale_f + shy;
  }

  auto u_t = topo.flat_pin_from.detach().to(torch::kCPU, torch::kInt32).contiguous();
  auto v_t = topo.flat_pin_to.detach().to(torch::kCPU, torch::kInt32).contiguous();
  const int32_t num_edges = static_cast<int32_t>(u_t.numel());
  out.u.assign(u_t.data_ptr<int32_t>(), u_t.data_ptr<int32_t>() + num_edges);
  out.v.assign(v_t.data_ptr<int32_t>(), v_t.data_ptr<int32_t>() + num_edges);

  int32_t num_real_pins = 0;
  if (topo.net_steiner_start.defined() && topo.net_steiner_start.numel() > 0) {
    num_real_pins = static_cast<int32_t>(topo.net_steiner_start[0].item<int64_t>());
  } else {
    num_real_pins = std::min<int32_t>(num_vertices, static_cast<int32_t>(placedb.pin2net_map.size()));
  }
  out.num_real_pins = std::clamp<int32_t>(num_real_pins, 0, num_vertices);

  // Build vertex -> net map (real pins from pin2net_map, Steiner vertices from net_steiner_start).
  std::vector<int32_t> v2n(static_cast<size_t>(num_vertices), -1);
  const int32_t real_copy = std::min<int32_t>(out.num_real_pins, static_cast<int32_t>(placedb.pin2net_map.size()));
  for (int32_t i = 0; i < real_copy; ++i) {
    v2n[static_cast<size_t>(i)] = placedb.pin2net_map[static_cast<size_t>(i)];
  }
  if (topo.net_steiner_start.defined() && topo.net_steiner_start.numel() >= 2) {
    auto st = topo.net_steiner_start.detach().to(torch::kCPU, torch::kInt64).contiguous();
    const int64_t* stp = st.data_ptr<int64_t>();
    const int64_t n_nets = st.numel() - 1;
    for (int64_t nid = 0; nid < n_nets; ++nid) {
      const int64_t beg = std::max<int64_t>(stp[nid], out.num_real_pins);
      const int64_t end = std::min<int64_t>(stp[nid + 1], num_vertices);
      for (int64_t vi = beg; vi < end; ++vi) {
        v2n[static_cast<size_t>(vi)] = static_cast<int32_t>(nid);
      }
    }
  }

  out.edge_net_id.assign(static_cast<size_t>(num_edges), -1);
  for (int32_t e = 0; e < num_edges; ++e) {
    const int32_t ui = out.u[static_cast<size_t>(e)];
    const int32_t vi = out.v[static_cast<size_t>(e)];
    if (ui >= 0 && ui < num_vertices && vi >= 0 && vi < num_vertices) {
      const int32_t fn = v2n[static_cast<size_t>(ui)];
      out.edge_net_id[static_cast<size_t>(e)] = (fn >= 0) ? fn : v2n[static_cast<size_t>(vi)];
    }
  }
  return out;
}

irt::FastEgrSession& get_or_create_l_shape_session(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                                   int32_t nx, int32_t ny) {
  auto& st = get_adapter_state(placedb);
  const auto bounds = core_bounds_dbu(cfg, placedb);
  FastEgrAdapterState::SessionKey key;
  key.bbox_mode = "core";
  key.bounds_milli = round_bounds_milli(bounds);
  key.nx = nx;
  key.ny = ny;
  key.bottom_layer = resolve_bottom_layer(cfg);
  key.top_layer = resolve_top_layer(cfg);
  key.threads = cfg.device.num_threads;

  if (st.l_shape_session && st.has_l_shape_key && st.l_shape_key == key) {
    return *st.l_shape_session;
  }

  irt::FastEgrInitConfig init_cfg;
  init_cfg.grid_spec.uniform_mode = true;
  init_cfg.grid_spec.xl = bounds[0];
  init_cfg.grid_spec.yl = bounds[1];
  init_cfg.grid_spec.xh = bounds[2];
  init_cfg.grid_spec.yh = bounds[3];
  init_cfg.grid_spec.nx = nx;
  init_cfg.grid_spec.ny = ny;
  init_cfg.bottom_routing_layer = key.bottom_layer;
  init_cfg.top_routing_layer = key.top_layer;
  init_cfg.num_threads = key.threads;
  init_cfg.build_netlist_from_idb = false;

  st.l_shape_session = irt::FastEgrSession::initFromIdb(init_cfg);
  st.l_shape_key = key;
  st.has_l_shape_key = true;
  st.has_node_size_sig = false;
  std::clog << "[FastEGR] Initialized L-shape Core session: grid=" << nx << "x" << ny
            << " layers=" << st.l_shape_session->get_bottom_layer_name() << ".."
            << st.l_shape_session->get_top_layer_name() << " threads=" << key.threads << "\n";
  return *st.l_shape_session;
}

irt::FastEgrSession& get_or_create_area_adjust_session(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                                       int32_t nx, int32_t ny) {
  auto& st = get_adapter_state(placedb);
  const std::string bbox_mode = cfg.routability.fast_egr_area_adjust_bbox_mode.empty()
                                    ? std::string("die")
                                    : cfg.routability.fast_egr_area_adjust_bbox_mode;

  if (bbox_mode == "core") {
    return get_or_create_l_shape_session(cfg, placedb, nx, ny);
  }

  FastEgrAdapterState::SessionKey key;
  key.bbox_mode = bbox_mode;
  key.nx = nx;
  key.ny = ny;
  key.bottom_layer = resolve_bottom_layer(cfg);
  key.top_layer = resolve_top_layer(cfg);
  key.threads = cfg.device.num_threads;

  if (st.area_adjust_session && st.has_area_adjust_key && st.area_adjust_key == key) {
    return *st.area_adjust_session;
  }

  irt::FastEgrInitConfig init_cfg;
  init_cfg.grid_spec.uniform_mode = true;
  init_cfg.grid_spec.nx = nx;
  init_cfg.grid_spec.ny = ny;
  init_cfg.bottom_routing_layer = key.bottom_layer;
  init_cfg.top_routing_layer = key.top_layer;
  init_cfg.num_threads = key.threads;
  init_cfg.build_netlist_from_idb = false;

  st.area_adjust_session = irt::FastEgrSession::initFromIdb(init_cfg);
  st.area_adjust_key = key;
  st.has_area_adjust_key = true;
  std::clog << "[FastEGR] Initialized AreaAdjust session (" << bbox_mode << "): grid=" << nx << "x" << ny
            << " layers=" << st.area_adjust_session->get_bottom_layer_name() << ".."
            << st.area_adjust_session->get_top_layer_name() << "\n";
  return *st.area_adjust_session;
}

irt::FastEgrRefreshConfig make_l_shape_refresh_config(bool reset_history, bool update_history) {
  irt::FastEgrRefreshConfig rc;
  rc.num_iters = 3;
  rc.reset_history = reset_history;
  rc.update_history = update_history;
  rc.return_topology = false;
  rc.return_soft_l_prob = false;
  rc.return_hard_l_dir = true;
  return rc;
}

torch::Tensor vec_to_2d_tensor(const std::vector<float>& v, int64_t nx, int64_t ny,
                               const torch::Device& dev, torch::ScalarType dtype) {
  auto cpu = torch::from_blob(const_cast<float*>(v.data()), {nx, ny}, torch::kFloat32).clone();
  return cpu.to(dev, dtype);
}

torch::Tensor resample_bilinear_xy(const torch::Tensor& map_xy, int64_t target_x, int64_t target_y) {
  if (map_xy.size(0) == target_x && map_xy.size(1) == target_y) return map_xy.contiguous();
  auto img = map_xy.t().unsqueeze(0).unsqueeze(0);
  img = torch::nn::functional::interpolate(
      img, torch::nn::functional::InterpolateFuncOptions()
               .size(std::vector<int64_t>{target_y, target_x})
               .mode(torch::kBilinear)
               .align_corners(false));
  return img.squeeze(0).squeeze(0).t().contiguous();
}

}  // namespace

torch::Tensor project_xy_map(const torch::Tensor& map_xy,
                             const std::array<double, 4>& src_bounds,
                             const std::array<double, 4>& dst_bounds,
                             int64_t target_x, int64_t target_y) {
  const double sxl = src_bounds[0], syl = src_bounds[1], sxh = src_bounds[2], syh = src_bounds[3];
  const double dxl = dst_bounds[0], dyl = dst_bounds[1], dxh = dst_bounds[2], dyh = dst_bounds[3];
  if (!(sxh > sxl && syh > syl && dxh > dxl && dyh > dyl)) {
    return resample_bilinear_xy(map_xy, target_x, target_y);
  }
  const double tol_x = 1e-3 * std::max(1.0, sxh - sxl);
  const double tol_y = 1e-3 * std::max(1.0, syh - syl);
  if (std::abs(sxl - dxl) <= tol_x && std::abs(sxh - dxh) <= tol_x &&
      std::abs(syl - dyl) <= tol_y && std::abs(syh - dyh) <= tol_y) {
    return resample_bilinear_xy(map_xy, target_x, target_y);
  }

  const int64_t snx = map_xy.size(0);
  const int64_t sny = map_xy.size(1);
  auto axis_weights = [&](double slo, double shi, int64_t sn, double dlo, double dhi, int64_t dn) {
    auto opts = torch::TensorOptions().device(map_xy.device()).dtype(torch::kFloat64);
    auto s_edges = torch::linspace(slo, shi, sn + 1, opts);
    auto d_edges = torch::linspace(dlo, dhi, dn + 1, opts);
    auto left = torch::maximum(d_edges.slice(0, 0, dn).unsqueeze(1), s_edges.slice(0, 0, sn).unsqueeze(0));
    auto right = torch::minimum(d_edges.slice(0, 1, dn + 1).unsqueeze(1), s_edges.slice(0, 1, sn + 1).unsqueeze(0));
    auto overlap = (right - left).clamp_min(0.0);
    auto denom = overlap.sum(1, /*keepdim=*/true);
    auto weights = torch::where(denom > 0.0, overlap / denom.clamp_min(1e-12), torch::zeros_like(overlap));
    return weights.to(map_xy.scalar_type());
  };

  auto wx = axis_weights(sxl, sxh, snx, dxl, dxh, target_x);
  auto wy = axis_weights(syl, syh, sny, dyl, dyh, target_y);
  return torch::matmul(torch::matmul(wx, map_xy), wy.t()).contiguous();
}

bool sync_route_grid_for_fast_egr(PlaceOptConfig& cfg, MacroPlaceDB& placedb) {
  int32_t gx = cfg.routability.route_num_bins_x;
  int32_t gy = cfg.routability.route_num_bins_y;
  if (cfg.routability.fast_egr_area_adjust_grid_mode == "route_grid") {
    std::tie(gx, gy) = compute_route_grid_like_xplace(cfg, placedb);
  } else {
    if (cfg.geometry.auto_adjust_bins || gx <= 0 || gy <= 0) {
      gx = static_cast<int32_t>(cfg.geometry.num_bins_x > 0 ? cfg.geometry.num_bins_x : placedb.num_bins_x);
      gy = static_cast<int32_t>(cfg.geometry.num_bins_y > 0 ? cfg.geometry.num_bins_y : placedb.num_bins_y);
    }
  }
  const bool changed = (placedb.num_routing_grids_x != gx || placedb.num_routing_grids_y != gy);
  cfg.routability.route_num_bins_x = gx;
  cfg.routability.route_num_bins_y = gy;
  placedb.num_routing_grids_x = gx;
  placedb.num_routing_grids_y = gy;
  return changed;
}

std::vector<int32_t> collect_fast_egr_ignored_net_ids(const MacroPlaceDB& placedb,
                                                      int32_t max_net_degree) {
  std::set<int32_t> excluded;
  if (!placedb.clock_net_names.empty()) {
    const std::set<std::string> names(placedb.clock_net_names.begin(), placedb.clock_net_names.end());
    for (int32_t net = 0; net < static_cast<int32_t>(placedb.net_names.size()); ++net) {
      if (names.count(placedb.net_names[static_cast<size_t>(net)])) excluded.insert(net);
    }
  }
  if (placedb.timing) {
    for (int32_t pin : placedb.timing->clock_pins.data) {
      if (pin >= 0 && static_cast<size_t>(pin) < placedb.pin2net_map.size()) {
        const int32_t net = placedb.pin2net_map[static_cast<size_t>(pin)];
        if (net >= 0) excluded.insert(net);
      }
    }
  }
  if (max_net_degree > 0 && placedb.flat_net2pin_start_map.size() > 1) {
    const int32_t num_nets = static_cast<int32_t>(placedb.flat_net2pin_start_map.size() - 1);
    for (int32_t net = 0; net < num_nets; ++net) {
      const int32_t deg = placedb.flat_net2pin_start_map[static_cast<size_t>(net + 1)] -
                          placedb.flat_net2pin_start_map[static_cast<size_t>(net)];
      if (deg > max_net_degree) excluded.insert(net);
    }
  }
  return {excluded.begin(), excluded.end()};
}

std::vector<uint8_t> build_fast_egr_pin_movable_mask(const MacroPlaceDB& placedb,
                                                     int32_t num_pins) {
  std::vector<uint8_t> pin_movable;
  if (num_pins <= 0 || static_cast<int32_t>(placedb.pin2node_map.size()) < num_pins) {
    return pin_movable;
  }
  const int32_t nm = std::max<int32_t>(0, placedb.num_movable_nodes());
  pin_movable.resize(static_cast<size_t>(num_pins));
  for (int32_t i = 0; i < num_pins; ++i) {
    const int32_t node = placedb.pin2node_map[static_cast<size_t>(i)];
    pin_movable[static_cast<size_t>(i)] = (node >= 0 && node < nm) ? 1 : 0;
  }
  return pin_movable;
}

void invalidate_fast_egr_sessions(const MacroPlaceDB& placedb) {
  if (!placedb.fast_egr_state) return;
  auto& st = *placedb.fast_egr_state;
  st.l_shape_session.reset();
  st.has_l_shape_key = false;
  st.area_adjust_session.reset();
  st.has_area_adjust_key = false;
  st.has_node_size_sig = false;
  st.node_size_sig = 0;
  st.last_pos = torch::Tensor();
  st.star_egr_cache.session.reset();
  st.star_egr_cache.initialized = false;
  st.star_egr_cache.available = false;
  st.last_exact_egr_congestion = ExactEgrCongestionSnapshot{};
}

FastEgrLShapeOutput prepare_fast_egr_l_shape_inputs(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    const torch::Tensor& live_node_size_x, const torch::Tensor& live_node_size_y,
    const torch::Tensor& pos, SteinerTopo& steiner_topo_op, bool reset_history) {
  ECC_PLACEOPT_PROFILE_SCOPE("fast_egr.l_shape_refresh");
  const int32_t nx = static_cast<int32_t>(cfg.geometry.num_bins_x > 0 ? cfg.geometry.num_bins_x : placedb.num_bins_x);
  const int32_t ny = static_cast<int32_t>(cfg.geometry.num_bins_y > 0 ? cfg.geometry.num_bins_y : placedb.num_bins_y);
  auto& session = get_or_create_l_shape_session(cfg, placedb, nx, ny);
  auto& st = get_adapter_state(placedb);

  auto ext = extract_steiner_topology(cfg, placedb, steiner_topo_op);
  auto ignored = collect_fast_egr_ignored_net_ids(placedb, /*max_net_degree=*/0);
  auto pin_movable = build_fast_egr_pin_movable_mask(placedb, ext.num_real_pins);

  const uint64_t sig = compute_node_size_hash(placedb, live_node_size_x, live_node_size_y);
  const bool size_changed = st.has_node_size_sig && (sig != st.node_size_sig);
  const auto rcfg = make_l_shape_refresh_config(reset_history || size_changed, /*update_history=*/true);

  irt::FastEgrExternalSteinerInput ext_in;
  ext_in.newx = ext.sx.data();
  ext_in.newy = ext.sy.data();
  ext_in.num_vertices = static_cast<int32_t>(ext.sx.size());
  ext_in.flat_pin_from = ext.u.data();
  ext_in.flat_pin_to = ext.v.data();
  ext_in.edge_net_id = ext.edge_net_id.data();
  ext_in.num_edges = static_cast<int32_t>(ext.u.size());
  ext_in.num_real_pins = ext.num_real_pins;
  ext_in.ignored_net_ids = ignored.empty() ? nullptr : ignored.data();
  ext_in.num_ignored_nets = static_cast<int32_t>(ignored.size());
  ext_in.pin_movable = pin_movable.empty() ? nullptr : pin_movable.data();

  const auto res = session.refresh(nullptr, nullptr, 0, &ext_in, rcfg);
  st.node_size_sig = sig;
  st.has_node_size_sig = true;
  st.last_pos = pos.detach();

  FastEgrLShapeOutput out;
  const auto dev = pos.device();
  const auto dtype = pos.scalar_type();
  const double alpha_mov = cfg.routability.fast_egr_mov_usage_weight;
  const double alpha_via = cfg.routability.fast_egr_via_usage_weight;

  auto sup_h = vec_to_2d_tensor(res.raw_capacity_h, nx, ny, dev, dtype);
  auto sup_v = vec_to_2d_tensor(res.raw_capacity_v, nx, ny, dev, dtype);
  auto fix_h = vec_to_2d_tensor(res.fix_usage_h, nx, ny, dev, dtype);
  auto fix_v = vec_to_2d_tensor(res.fix_usage_v, nx, ny, dev, dtype);
  auto mov_h = vec_to_2d_tensor(res.mov_usage_h, nx, ny, dev, dtype);
  auto mov_v = vec_to_2d_tensor(res.mov_usage_v, nx, ny, dev, dtype);
  auto wire_h = vec_to_2d_tensor(res.wire_demand_h, nx, ny, dev, dtype);
  auto wire_v = vec_to_2d_tensor(res.wire_demand_v, nx, ny, dev, dtype);
  auto via_h = vec_to_2d_tensor(res.via_demand_h, nx, ny, dev, dtype);
  auto via_v = vec_to_2d_tensor(res.via_demand_v, nx, ny, dev, dtype);

  auto& t = out.targets;
  t.supply_map_h = sup_h;
  t.supply_map_v = sup_v;
  t.supply_original_h = sup_h.clone();
  t.supply_original_v = sup_v.clone();
  t.fix_usage_map_h = (fix_h + alpha_mov * mov_h + alpha_via * via_h).clamp_min(0.0);
  t.fix_usage_map_v = (fix_v + alpha_mov * mov_v + alpha_via * via_v).clamp_min(0.0);
  // On severely congested 3D ExactEgr dies, blend cached 3D directional overflow
  // pressure (including MET2/MET3 lower-layer weighting) into L-shape targets.
  if (st.last_exact_egr_congestion.valid &&
      st.last_exact_egr_congestion.overflow_tracks > 4.0 * st.last_exact_egr_congestion.overflow_threshold &&
      !st.last_exact_egr_congestion.h_ovfl_xy.empty() &&
      !st.last_exact_egr_congestion.v_ovfl_xy.empty()) {
    const auto& snap = st.last_exact_egr_congestion;
    const auto dst_bounds = core_bounds_dbu(cfg, placedb);
    auto h3d = vec_to_2d_tensor(snap.h_ovfl_xy, snap.nx, snap.ny, dev, dtype);
    auto v3d = vec_to_2d_tensor(snap.v_ovfl_xy, snap.nx, snap.ny, dev, dtype);
    auto h3d_proj = project_xy_map(h3d, snap.bounds_dbu, dst_bounds, nx, ny).clamp(0.0, 2.0);
    auto v3d_proj = project_xy_map(v3d, snap.bounds_dbu, dst_bounds, nx, ny).clamp(0.0, 2.0);
    t.fix_usage_map_h = t.fix_usage_map_h + 0.20 * h3d_proj * sup_h;
    t.fix_usage_map_v = t.fix_usage_map_v + 0.20 * v3d_proj * sup_v;
  }
  t.raw_wire_demand_map_h = wire_h;
  t.raw_wire_demand_map_v = wire_v;
  t.demand_map_h = wire_h + via_h;
  t.demand_map_v = wire_v + via_v;

  t.supply_map = t.supply_map_h + t.supply_map_v;
  t.supply_original = t.supply_map.clone();
  t.fix_usage_map = t.fix_usage_map_h + t.fix_usage_map_v;
  t.raw_wire_demand_map = t.raw_wire_demand_map_h + t.raw_wire_demand_map_v;
  t.demand_map = t.demand_map_h + t.demand_map_v;

  // Hard L directions directly aligned 1-to-1 with Steiner edges (0 reverse-matching).
  out.hard_l_dir = torch::empty({static_cast<int64_t>(res.hard_l_dir.size())}, torch::kInt32);
  if (!res.hard_l_dir.empty()) {
    int32_t* dst = out.hard_l_dir.data_ptr<int32_t>();
    for (size_t i = 0; i < res.hard_l_dir.size(); ++i) {
      dst[i] = static_cast<int32_t>(res.hard_l_dir[i]);
    }
  }

  out.metrics["elapsed_ms"] = res.elapsed_ms;
  out.metrics["num_overflow_nets"] = static_cast<double>(res.num_overflow_nets);
  out.metrics["h_util_max"] = res.h_util_max;
  out.metrics["v_util_max"] = res.v_util_max;
  out.metrics["flip_ratio"] = res.flip_ratio;

  std::clog << "[FastEGR] L-shape refresh: grid=" << nx << "x" << ny
            << " elapsed_ms=" << res.elapsed_ms
            << " (prep/topo/solver/out=" << res.prep_ms << "/" << res.topo_ms << "/"
            << res.solver_ms << "/" << res.output_ms << ")"
            << " h_util_max/top1=" << res.h_util_max << "/" << res.h_util_top1pct
            << " v_util_max/top1=" << res.v_util_max << "/" << res.v_util_top1pct
            << " ovfl_nets=" << res.num_overflow_nets
            << " flip=" << res.flip_ratio << " moved=" << res.moved_ratio
            << " macro_detour=" << res.macro_detour_edge_count
            << " hist_reset=" << (res.history_reset_triggered ? 1 : 0) << "\n";
  return out;
}

torch::Tensor resolve_fast_egr_l_directions(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, SteinerTopo& steiner_topo_op) {
  const int32_t nx = static_cast<int32_t>(cfg.geometry.num_bins_x > 0 ? cfg.geometry.num_bins_x : placedb.num_bins_x);
  const int32_t ny = static_cast<int32_t>(cfg.geometry.num_bins_y > 0 ? cfg.geometry.num_bins_y : placedb.num_bins_y);
  auto& session = get_or_create_l_shape_session(cfg, placedb, nx, ny);

  auto ext = extract_steiner_topology(cfg, placedb, steiner_topo_op);
  auto ignored = collect_fast_egr_ignored_net_ids(placedb, /*max_net_degree=*/0);
  auto pin_movable = build_fast_egr_pin_movable_mask(placedb, ext.num_real_pins);
  const auto rcfg = make_l_shape_refresh_config(/*reset_history=*/false, /*update_history=*/false);

  irt::FastEgrExternalSteinerInput ext_in;
  ext_in.newx = ext.sx.data();
  ext_in.newy = ext.sy.data();
  ext_in.num_vertices = static_cast<int32_t>(ext.sx.size());
  ext_in.flat_pin_from = ext.u.data();
  ext_in.flat_pin_to = ext.v.data();
  ext_in.edge_net_id = ext.edge_net_id.data();
  ext_in.num_edges = static_cast<int32_t>(ext.u.size());
  ext_in.num_real_pins = ext.num_real_pins;
  ext_in.ignored_net_ids = ignored.empty() ? nullptr : ignored.data();
  ext_in.num_ignored_nets = static_cast<int32_t>(ignored.size());
  ext_in.pin_movable = pin_movable.empty() ? nullptr : pin_movable.data();

  const auto res = session.refresh(nullptr, nullptr, 0, &ext_in, rcfg);
  auto dirs = torch::empty({static_cast<int64_t>(res.hard_l_dir.size())}, torch::kInt32);
  if (!res.hard_l_dir.empty()) {
    int32_t* dst = dirs.data_ptr<int32_t>();
    for (size_t i = 0; i < res.hard_l_dir.size(); ++i) {
      dst[i] = static_cast<int32_t>(res.hard_l_dir[i]);
    }
  }
  return dirs;
}

torch::Tensor forward_fast_egr_area_adjust(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    PinPos& pin_pos_op, const torch::Tensor& pos,
    std::map<std::string, double>& last_metrics) {
  ECC_PLACEOPT_PROFILE_SCOPE("fast_egr.area_adjust");
  const int32_t gx = static_cast<int32_t>(placedb.num_routing_grids_x);
  const int32_t gy = static_cast<int32_t>(placedb.num_routing_grids_y);
  if (gx <= 0 || gy <= 0) {
    throw std::runtime_error("FastEGR area adjustment requires positive routing grid");
  }
  auto& st = get_adapter_state(placedb);
  auto& session = get_or_create_area_adjust_session(cfg, placedb, gx, gy);

  torch::Tensor pin_pos;
  {
    torch::NoGradGuard no_grad;
    pin_pos = pin_pos_op(pos).detach().to(torch::kCPU, torch::kFloat32).contiguous();
  }
  const int32_t num_pins = static_cast<int32_t>(pin_pos.numel() / 2);
  const auto [unscale, shift] = coordinate_transform(cfg);
  const float unscale_f = static_cast<float>(unscale);
  const float shx = static_cast<float>(shift[0]);
  const float shy = static_cast<float>(shift[1]);
  const float* pp = pin_pos.data_ptr<float>();

  std::vector<float> pin_x(static_cast<size_t>(num_pins));
  std::vector<float> pin_y(static_cast<size_t>(num_pins));
  for (int32_t i = 0; i < num_pins; ++i) {
    pin_x[static_cast<size_t>(i)] = pp[i] * unscale_f + shx;
    pin_y[static_cast<size_t>(i)] = pp[num_pins + i] * unscale_f + shy;
  }

  auto pin_movable = build_fast_egr_pin_movable_mask(placedb, num_pins);

  // Filter clock nets and high-degree (>100 pin) non-clock nets from 2D FastEGR
  // area adjustment so giant unbuffered nets do not dominate inflation maps.
  constexpr int32_t kFastEgrAreaAdjustIgnoreNetDegree = 100;
  auto ignored = collect_fast_egr_ignored_net_ids(placedb, kFastEgrAreaAdjustIgnoreNetDegree);
  irt::FastEgrExternalPinNetlistInput pin_in;
  pin_in.pin_x = pin_x.data();
  pin_in.pin_y = pin_y.data();
  pin_in.num_pins = num_pins;
  pin_in.flat_net2pin = placedb.flat_net2pin_map.data();
  pin_in.num_net2pin = static_cast<int32_t>(placedb.flat_net2pin_map.size());
  pin_in.flat_net2pin_start = placedb.flat_net2pin_start_map.data();
  pin_in.num_nets = placedb.flat_net2pin_start_map.empty()
                        ? 0
                        : static_cast<int32_t>(placedb.flat_net2pin_start_map.size() - 1);
  pin_in.ignored_net_ids = ignored.empty() ? nullptr : ignored.data();
  pin_in.num_ignored_nets = static_cast<int32_t>(ignored.size());
  pin_in.pin_movable = pin_movable.empty() ? nullptr : pin_movable.data();

  irt::FastEgrRefreshConfig rc;
  rc.enable_soft_z = true;
  rc.reset_history = true;
  rc.update_history = false;
  rc.return_topology = false;
  rc.return_soft_l_prob = false;
  rc.return_hard_l_dir = false;
  rc.compute_inflation_map = true;
  // Leave rc.num_iters unset so FastEgrRefreshConfig resolves to kFastEgrDefaultSoftZIters (5).

  const auto res = session.refresh(nullptr, nullptr, 0, nullptr, rc, &pin_in);
  const auto& sgrid = session.get_grid();
  const int64_t active_nets = std::max<int64_t>(0, static_cast<int64_t>(pin_in.num_nets) - static_cast<int64_t>(ignored.size()));
  cache_fast_egr_congestion(st, res, sgrid, active_nets);
  auto ovfl = vec_to_2d_tensor(res.inflation_overflow, sgrid.nx, sgrid.ny, pos.device(), pos.scalar_type());

  const std::array<double, 4> src_bounds{
      sgrid.x_edges.front(), sgrid.y_edges.front(), sgrid.x_edges.back(), sgrid.y_edges.back()};
  const auto dst_bounds = routing_grid_bounds_dbu(cfg, placedb);
  auto ovfl_proj = project_xy_map(ovfl, src_bounds, dst_bounds, gx, gy);
  auto utilization = (ovfl_proj + 1.0).contiguous();

  last_metrics.clear();
  last_metrics["num_overflow_nets"] = static_cast<double>(res.num_overflow_nets);
  last_metrics["est_shorts"] = res.est_shorts;
  last_metrics["gr_est_shorts"] = res.est_shorts;
  last_metrics["gr_wirelength"] = res.gr_wirelength;
  last_metrics["gr_num_vias"] = res.gr_num_vias;
  last_metrics["gr_vias"] = res.gr_num_vias;
  last_metrics["elapsed_ms"] = res.elapsed_ms;
  last_metrics["elapsed_sec"] = res.elapsed_ms / 1000.0;
  last_metrics["route_xsize"] = static_cast<double>(gx);
  last_metrics["route_ysize"] = static_cast<double>(gy);

  std::clog << "[FastEGR] inflation signal=" << to_string(cfg.routability.gpugr_area_adjust_congestion_mode)
            << " grid=" << gx << "x" << gy << " session=" << sgrid.nx << "x" << sgrid.ny
            << " ovfl_max=" << res.inflation_ovfl_max << " ovfl_mean=" << res.inflation_ovfl_mean
            << " ovfl_bin%=" << (100.0 * res.inflation_ovfl_bin_ratio)
            << " h_util_max/top1=" << res.h_util_max << "/" << res.h_util_top1pct
            << " v_util_max/top1=" << res.v_util_max << "/" << res.v_util_top1pct
            << " overflow_nets=" << res.num_overflow_nets
            << " est_shorts=" << res.est_shorts
            << " soft_z=" << res.soft_z_edge_count
            << " macro_z=" << res.macro_detour_edge_count
            << " elapsed_ms=" << res.elapsed_ms << "\n";
  return utilization;
}

namespace {

std::string to_upper_ascii(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  return s;
}

void overlay_sizer_json_gr_rc(const nlohmann::json& j, GRRCParameters& gr_rc, bool use_lef_rc) {
  if (!j.contains("setup_stage") || !j["setup_stage"].is_object()) return;
  const auto& st = j["setup_stage"];
  if (!st.contains("global_routing_rc") || !st["global_routing_rc"].is_object()) return;
  const auto& gr = st["global_routing_rc"];

  if (!use_lef_rc && gr.contains("layers") && gr["layers"].is_object()) {
    std::unordered_map<std::string, const nlohmann::json*> upper_layers;
    for (auto it = gr["layers"].begin(); it != gr["layers"].end(); ++it) {
      if (it.value().is_object()) upper_layers[to_upper_ascii(it.key())] = &it.value();
    }
    for (size_t i = 0; i < gr_rc.layer_names.size(); ++i) {
      auto found = upper_layers.find(to_upper_ascii(gr_rc.layer_names[i]));
      if (found == upper_layers.end()) continue;
      const auto& lv = *found->second;
      if (lv.contains("resistance_ohm_per_um") && lv["resistance_ohm_per_um"].is_number()) {
        const double rv = lv["resistance_ohm_per_um"].get<double>();
        if (std::isfinite(rv) && rv > 0.0) gr_rc.resistance_per_um[i] = rv;
      }
      if (lv.contains("capacitance_pf_per_um") && lv["capacitance_pf_per_um"].is_number()) {
        const double cv = lv["capacitance_pf_per_um"].get<double>();
        if (std::isfinite(cv) && cv >= 0.0) gr_rc.capacitance_per_um[i] = cv;
      }
    }
  }

  if (gr.contains("vias") && gr["vias"].is_object()) {
    std::unordered_map<std::string, double> upper_vias;
    for (auto it = gr["vias"].begin(); it != gr["vias"].end(); ++it) {
      if (it.value().is_object() && it.value().contains("resistance_ohm") &&
          it.value()["resistance_ohm"].is_number()) {
        const double vr = it.value()["resistance_ohm"].get<double>();
        if (std::isfinite(vr) && vr > 0.0) upper_vias[to_upper_ascii(it.key())] = vr;
      }
    }
    for (size_t i = 0; i < gr_rc.via_resistance.size(); ++i) {
      const std::string idx1 = std::to_string(i + 1);
      const std::string idx2 = std::to_string(i + 2);
      const std::array<std::string, 5> keys{
          "VIA" + idx1, "V" + idx1, "VIA" + idx1 + idx2,
          "M" + idx1 + "_M" + idx2, "MET" + idx1 + "_MET" + idx2};
      for (const auto& k : keys) {
        auto found = upper_vias.find(k);
        if (found != upper_vias.end()) {
          gr_rc.via_resistance[i] = found->second;
          break;
        }
      }
    }
  }
}

ExactEgrRcInputs::File fingerprint(const std::string& path) {
  ExactEgrRcInputs::File file{path};
  if (!path.empty()) {
    std::error_code ec;
    file.size = std::filesystem::file_size(path, ec);
    file.modified = std::filesystem::last_write_time(path, ec);
    // Metadata can survive an in-place rewrite. Hash both the selector and
    // the selected table before either the DP or StarTdp cache is consulted.
    std::ifstream input(path, std::ios::binary);
    uint64_t hash = 14695981039346656037ULL;
    std::array<char, 65536> bytes;
    while (input) {
      input.read(bytes.data(), bytes.size());
      const auto count = input.gcount();
      for (std::streamsize i = 0; i < count; ++i) {
        hash ^= static_cast<unsigned char>(bytes[i]);
        hash *= 1099511628211ULL;
      }
    }
    if (input.eof() && !input.bad()) file.content_hash = hash;
  }
  return file;
}

std::string route_layer(const std::optional<int32_t>& index, const nlohmann::json& sizer,
                        const char* key, const std::string& fallback) {
  if (index && *index >= 0) return std::to_string(*index);
  const auto it = sizer.find(key);
  if (it != sizer.end()) {
    if (it->is_string()) return it->get<std::string>();
    if (it->is_number_integer() && *it >= 0) return it->dump();
  }
  return fallback;
}

}  // namespace

ExactEgrRcInputs resolve_exact_egr_rc_inputs(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  const auto& d = cfg.discrete;
  auto& sizer = get_adapter_state(placedb).star_sizer;
  ExactEgrRcInputs inputs;
  inputs.sizer = fingerprint(d.s5b1_cone_opt_sizer_config);
  if (sizer.file != inputs.sizer) {
    nlohmann::json j;
    if (!inputs.sizer.path.empty()) {
      std::ifstream in(inputs.sizer.path);
      if (!in) throw std::runtime_error("cannot read sizer configuration: " + inputs.sizer.path);
      in >> j;
    }
    flows::UnifiedFlowConfig rc;
    flows::applySizerCapTableConfig(j, rc);
    sizer = {inputs.sizer, std::move(j), rc.captbl_file.string(), rc.late_temperature_c};
  }
  inputs.captbl = fingerprint(d.s5b1_cone_opt_captbl_file.empty()
                                  ? sizer.captbl_file : d.s5b1_cone_opt_captbl_file);
  inputs.late_temp_c = d.s5b1_cone_opt_late_temperature_c.value_or(sizer.late_temp_c);
  inputs.strict_captbl = d.s5b1_cone_opt_strict_captbl;
  inputs.gr_setup_use_lef_rc = d.s5b1_cone_opt_gr_setup_use_lef_rc;
  inputs.bottom_layer = route_layer(d.s5b1_cone_opt_min_route_layer, sizer.json,
                                    "min_route_layer", resolve_bottom_layer(cfg));
  inputs.top_layer = route_layer(d.s5b1_cone_opt_max_route_layer, sizer.json,
                                 "max_route_layer", resolve_top_layer(cfg));
  return inputs;
}

GRRCParameters build_star_gr_rc(const DesignInputsConfig& design,
                                const std::vector<parasitics::LayerGeometry>& layers,
                                const nlohmann::json& sizer, const ExactEgrRcInputs& inputs,
                                parasitics::CapTable3DModel& model, double fallback_r, double fallback_c) {
  std::vector<std::string> names, lefs;
  for (const auto& layer : layers) names.push_back(layer.name);
  std::set<std::filesystem::path> seen;
  auto add_lef = [&](const std::filesystem::path& path) {
    if (path.empty()) return;
    std::error_code ec;
    auto resolved = std::filesystem::weakly_canonical(path, ec);
    if (ec) resolved = path.lexically_normal();
    if (seen.insert(resolved).second) lefs.push_back(resolved.string());
  };
  add_lef(design.tech_lef_path);
  for (const auto& path : design.lef_paths) add_lef(path);

  GRRCParameters rc;
  try {
    rc = GRRCParameters::from_lefs(lefs, names);
  } catch (const std::exception&) {
    // Allow the JSON, scalar and CapTable fallbacks to fill missing LEF values.
    rc = GRRCParameters::from_lefs({}, names);
    rc.drawn_width_um = GRRCParameters::widths_from_lefs(lefs, names);
  }
  overlay_sizer_json_gr_rc(sizer, rc, inputs.gr_setup_use_lef_rc);
  const bool use_table = model.isLoaded() && !inputs.gr_setup_use_lef_rc;
  if (use_table) {
    // ExactEGR supplies MINWIDTH. Match technology WIDTH by layer name, since
    // the routing snapshot and the active routing stack can differ in order.
    const auto tech = ecc_placeopt_native::queryRoutingResourceSnapshot();
    if (tech.valid && tech.dbu_per_micron > 0) {
      for (const auto& layer : tech.routing_layers) {
        const auto pos = std::find(names.begin(), names.end(), layer.name);
        if (pos != names.end() && layer.width_dbu > 0) {
          rc.drawn_width_um[pos - names.begin()] =
              static_cast<double>(layer.width_dbu) / tech.dbu_per_micron;
        }
      }
    }
    auto geometry = layers;
    for (size_t i = 0; i < geometry.size(); ++i) {
      if (rc.drawn_width_um[i] > 0.0) geometry[i].width_um = rc.drawn_width_um[i];
    }
    model.bindLayerGeometry(geometry);
  }
  auto positive = [](double value) { return std::isfinite(value) && value > 0.0; };
  for (size_t i = 0; i < layers.size(); ++i) {
    const auto layer = static_cast<int32_t>(i);
    auto& r = rc.resistance_per_um[i];
    auto& c = rc.capacitance_per_um[i];
    if (!positive(r)) r = fallback_r;
    if (!positive(c)) c = fallback_c;
    if (use_table) {
      const double metal = model.layerResOhmPerM(layer, inputs.late_temp_c) * 1e-6;
      // The teacher uses nominal utilization. Segments use the live grid when available.
      const double cap = model.capPerMicronForUtilFf(layer, 0.5, 0.5, 0.5, false) * 1e-3;
      if (positive(metal)) r = metal;
      if (positive(cap)) c = cap;
    }
    if (i < rc.via_resistance.size()) {
      auto& via = rc.via_resistance[i];
      if (!positive(via)) via = 2.0;
      if (use_table) {
        const double vr = model.viaResOhm(layer, layer + 1, inputs.late_temp_c);
        if (positive(vr)) via = vr;
      }
    }
  }
  return rc;
}

namespace {

bool ensure_star_egr_cache(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                           FastEgrAdapterState& state) {
  auto& cache = state.star_egr_cache;
  const auto inputs = resolve_exact_egr_rc_inputs(cfg, placedb);
  const int64_t nn = placedb.num_nets();
  const int64_t np = static_cast<int64_t>(placedb.pin2net_map.size());
  if (cache.initialized && cache.inputs == inputs && cache.num_nets == nn && cache.num_pins == np) {
    return cache.available;
  }

  cache = FastEgrAdapterState::FastEgrStarCache{};
  cache.inputs = inputs;
  cache.num_nets = nn;
  cache.num_pins = np;

  // Validate before any fallback and never cache a failed strict load.
  const auto& cf = inputs.captbl.path;
  if (!cf.empty()) {
    std::string error;
    if (!cache.captbl_model.loadFromFile(cf, &error)) {
      const std::string message = "failed to load late CapTable '" + cf + "': " + error;
      if (inputs.strict_captbl) throw std::runtime_error("strict_captbl: " + message);
      std::cerr << "[StarTdp-FastEGR] Warning: " << message << " (using fallback RC)\n";
    }
  }
  cache.initialized = true;

  if (!placedb.timing ||
      placedb.net_names.size() != static_cast<size_t>(nn) ||
      placedb.pin_names.size() != static_cast<size_t>(np)) {
    cache.available = false;
    return false;
  }

  const auto tech = ecc_placeopt_native::queryRoutingResourceSnapshot();
  if (!tech.valid || tech.routing_layers.size() < 2) {
    cache.available = false;
    return false;
  }
  const auto nl = static_cast<int32_t>(tech.routing_layers.size());
  cache.micron_dbu = tech.dbu_per_micron > 0 ? static_cast<int32_t>(tech.dbu_per_micron) : 1000;
  if (tech.has_die && tech.die.hx > tech.die.lx && tech.die.hy > tech.die.ly) {
    cache.die_xl = tech.die.lx;
    cache.die_yl = tech.die.ly;
    cache.die_xh = tech.die.hx;
    cache.die_yh = tech.die.hy;
  } else {
    const auto cb = core_bounds_dbu(cfg, placedb);
    cache.die_xl = static_cast<int32_t>(std::floor(cb[0]));
    cache.die_yl = static_cast<int32_t>(std::floor(cb[1]));
    cache.die_xh = static_cast<int32_t>(std::ceil(cb[2]));
    cache.die_yh = static_cast<int32_t>(std::ceil(cb[3]));
  }
  if (!(cache.die_xh > cache.die_xl && cache.die_yh > cache.die_yl)) {
    cache.available = false;
    return false;
  }

  cache.layers.reserve(static_cast<size_t>(nl));
  for (int32_t i = 0; i < nl; ++i) {
    const auto& rl = tech.routing_layers[static_cast<size_t>(i)];
    const bool horiz = rl.has_explicit_direction ? rl.is_horizontal : ((i % 2) == 0);
    int32_t pitch = horiz ? (rl.pitch_y_dbu > 0 ? rl.pitch_y_dbu : rl.pitch_x_dbu)
                          : (rl.pitch_x_dbu > 0 ? rl.pitch_x_dbu : rl.pitch_y_dbu);
    if (pitch <= 0) pitch = std::max<int32_t>(1, rl.width_dbu * 2);
    const int32_t min_w = rl.min_width_dbu > 0 ? rl.min_width_dbu : rl.width_dbu;
    cache.layers.push_back({rl.name, horiz, pitch, min_w});
  }

  auto index = [&](const std::string& value, int32_t fallback) -> int32_t {
    if (value.empty()) return fallback;
    int32_t idx = -1;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), idx);
    if (ec == std::errc{} && end == value.data() + value.size()) {
      return idx >= 0 && idx < nl ? idx : -1;
    }
    for (int32_t i = 0; i < nl; ++i) {
      if (to_upper_ascii(cache.layers[static_cast<size_t>(i)].name) == to_upper_ascii(value)) {
        return i;
      }
    }
    return -1;
  };
  const int32_t top_l = index(inputs.top_layer, nl - 1);
  const int32_t default_bot = (nl >= 3 && top_l > 0) ? 1 : 0;
  const int32_t bot_l = index(inputs.bottom_layer, default_bot);
  if (bot_l < 0 || top_l < bot_l) {
    cache.available = false;
    return false;
  }
  cache.bot_active_layer = bot_l;
  cache.top_active_layer = top_l;

  // Pick canonical active H and V layers within [bot_l, top_l]
  int32_t pref_h = -1;
  int32_t pref_v = -1;
  for (int32_t l = bot_l; l <= top_l; ++l) {
    if (cache.layers[static_cast<size_t>(l)].horizontal) {
      if (pref_h < 0) pref_h = l;
    } else {
      if (pref_v < 0) pref_v = l;
    }
  }
  if (pref_h < 0) pref_h = bot_l;
  if (pref_v < 0) pref_v = bot_l;
  cache.pref_h_layer = pref_h;
  cache.pref_v_layer = pref_v;

  int32_t row_h = 0;
  if (placedb.row_height > 0.0) {
    const auto [unscale, _] = coordinate_transform(cfg);
    row_h = static_cast<int32_t>(std::llround(placedb.row_height * unscale));
  }
  cache.gcell_pitch_dbu = std::max<int32_t>(1000, row_h > 0 ? row_h * 2 : 2000);
  cache.pin_phys_layer.assign(static_cast<size_t>(np), 0);

  // Initialize persistent FastEgrSession for StarTdp/DP RC calibration
  const int32_t raw_nx = static_cast<int32_t>(
      cfg.geometry.num_bins_x > 0 ? cfg.geometry.num_bins_x : placedb.num_bins_x);
  const int32_t raw_ny = static_cast<int32_t>(
      cfg.geometry.num_bins_y > 0 ? cfg.geometry.num_bins_y : placedb.num_bins_y);
  const int32_t nx = std::clamp<int32_t>(raw_nx > 0 ? raw_nx : 64, 16, 512);
  const int32_t ny = std::clamp<int32_t>(raw_ny > 0 ? raw_ny : 64, 16, 512);

  irt::FastEgrInitConfig init_cfg;
  init_cfg.grid_spec.uniform_mode = true;
  init_cfg.grid_spec.xl = static_cast<double>(cache.die_xl);
  init_cfg.grid_spec.yl = static_cast<double>(cache.die_yl);
  init_cfg.grid_spec.xh = static_cast<double>(cache.die_xh);
  init_cfg.grid_spec.yh = static_cast<double>(cache.die_yh);
  init_cfg.grid_spec.nx = nx;
  init_cfg.grid_spec.ny = ny;
  init_cfg.bottom_routing_layer = cache.layers[static_cast<size_t>(bot_l)].name;
  init_cfg.top_routing_layer = cache.layers[static_cast<size_t>(top_l)].name;
  init_cfg.skip_bottom_layer = (bot_l > 0 && inputs.bottom_layer.empty());
  init_cfg.num_threads = std::max(1, cfg.device.num_threads);
  init_cfg.build_netlist_from_idb = false;

  try {
    cache.session = irt::FastEgrSession::initFromIdb(init_cfg);
  } catch (const std::exception&) {
    try {
      std::vector<irt::FastEgrStaticLayerSpec> slayers;
      slayers.reserve(static_cast<size_t>(top_l - bot_l + 1));
      for (int32_t l = bot_l; l <= top_l; ++l) {
        const auto& ly = cache.layers[static_cast<size_t>(l)];
        irt::FastEgrStaticLayerSpec sp;
        sp.horizontal = ly.horizontal;
        sp.pitch = static_cast<double>(std::max<int32_t>(1, ly.pitch_dbu));
        sp.min_width = static_cast<double>(std::max<int32_t>(1, ly.min_width_dbu));
        sp.spacing = std::max(0.0, sp.pitch - sp.min_width);
        slayers.push_back(sp);
      }
      cache.session = irt::FastEgrSession::initSynthetic(init_cfg, slayers, {}, {});
    } catch (const std::exception&) {
      cache.available = false;
      return false;
    }
  }

  const double dbu_um = std::max(1.0, static_cast<double>(cache.micron_dbu));
  std::vector<parasitics::LayerGeometry> layers;
  layers.reserve(cache.layers.size());
  for (const auto& ly : cache.layers) {
    layers.push_back({ly.name, ly.min_width_dbu > 0 ? ly.min_width_dbu / dbu_um : 0.0,
                      ly.pitch_dbu > 0 ? ly.pitch_dbu / dbu_um : 0.0, ly.horizontal});
  }
  const double fb_r = std::isfinite(placedb.r_unit) && placedb.r_unit > 0.0 ? placedb.r_unit : 0.65;
  const double fb_c = std::isfinite(placedb.c_unit) && placedb.c_unit > 0.0 ? placedb.c_unit : 0.00025;
  auto gr_rc = build_star_gr_rc(cfg.io.design_inputs, layers, state.star_sizer.json, inputs,
                                cache.captbl_model, fb_r, fb_c);

  double min_r = std::numeric_limits<double>::infinity();
  double max_r = 0.0;
  double min_c = std::numeric_limits<double>::infinity();
  double max_c = 0.0;
  for (int32_t i = bot_l; i <= top_l; ++i) {
    const double ri = gr_rc.resistance_per_um[static_cast<size_t>(i)];
    const double ci = gr_rc.capacitance_per_um[static_cast<size_t>(i)];
    if (ri > 0.0) { min_r = std::min(min_r, ri); max_r = std::max(max_r, ri); }
    if (ci > 0.0) { min_c = std::min(min_c, ci); max_c = std::max(max_c, ci); }
  }
  if (!std::isfinite(min_r) || max_r <= 0.0) { min_r = fb_r; max_r = fb_r; }
  if (!std::isfinite(min_c) || max_c <= 0.0) { min_c = fb_c; max_c = fb_c; }
  cache.min_r_bound = 0.5 * min_r;
  cache.max_r_bound = 2.5 * max_r;
  cache.min_c_bound = 0.5 * min_c;
  cache.max_c_bound = 2.5 * max_c;
  cache.gr_rc = std::move(gr_rc);

  const auto clk_ids = ignored_clock_net_ids(placedb);
  cache.clock_nets.insert(clk_ids.begin(), clk_ids.end());

  if (static_cast<int64_t>(placedb.timing->net2driver_pin_map.data.size()) >= nn) {
    cache.gr_mapping = GRPinMapping{};
    cache.gr_mapping.pin_net = placedb.pin2net_map;
    cache.gr_mapping.driver_pin = placedb.timing->net2driver_pin_map.data;
    cache.gr_mapping.eligible_nets.assign(static_cast<size_t>(nn), 0);
    for (int32_t pid = 0; pid < static_cast<int32_t>(np); ++pid) {
      cache.gr_mapping.pin_names.emplace(placedb.pin_names[static_cast<size_t>(pid)], pid);
    }
    for (int32_t nid = 0; nid < static_cast<int32_t>(nn); ++nid) {
      cache.gr_mapping.net_names.emplace(placedb.net_names[static_cast<size_t>(nid)], nid);
    }
    cache.gr_mapping_ready = true;
  }

  cache.available = true;
  return true;
}

struct LocalVertexKey {
  int32_t x = 0;
  int32_t y = 0;
  int32_t layer = 0;
  bool operator==(const LocalVertexKey& o) const = default;
};

struct LocalVertexKeyHash {
  size_t operator()(const LocalVertexKey& k) const {
    size_t h = static_cast<size_t>(static_cast<uint32_t>(k.x));
    h ^= static_cast<size_t>(static_cast<uint32_t>(k.y)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(static_cast<uint32_t>(k.layer)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct LocalXyKey {
  int32_t x = 0;
  int32_t y = 0;
  bool operator==(const LocalXyKey& o) const = default;
};

struct LocalXyKeyHash {
  size_t operator()(const LocalXyKey& k) const {
    return (static_cast<size_t>(static_cast<uint32_t>(k.x)) << 32) ^
           static_cast<size_t>(static_cast<uint32_t>(k.y));
  }
};

}  // namespace

ExactEgrStarTdpCalibration compute_exact_egr_star_tdp_calibration(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    const torch::Tensor& pin_pos, const RCModes& caps,
    const RCValues& fallback_teacher) {
  ECC_PLACEOPT_PROFILE_SCOPE("star.refresh.fast_egr_rc");
  ExactEgrStarTdpCalibration out;
  auto& st = get_adapter_state(placedb);
  auto& cache = st.star_egr_cache;
  if (!ensure_star_egr_cache(cfg, placedb, st) || !cache.session) return out;

  const auto t0 = std::chrono::steady_clock::now();
  const int64_t nn = placedb.num_nets();
  const int64_t np = static_cast<int64_t>(placedb.pin2net_map.size());
  if (nn <= 0 || np <= 0 || pin_pos.numel() != 2 * np) return out;

  const auto pp_cpu = pin_pos.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const double* px = pp_cpu.data_ptr<double>();
  const double* py = px + np;
  const auto [unscale, shift] = coordinate_transform(cfg);
  const double shx = shift[0];
  const double shy = shift[1];
  const int64_t max_deg = std::min<int64_t>(
      4096, std::max<int64_t>(2, static_cast<int64_t>(cfg.geometry.ignore_net_degree)));
  const auto& drv_map = placedb.timing->net2driver_pin_map.data;
  if (static_cast<int64_t>(drv_map.size()) < nn) return out;

  // 1. Convert live pin coordinates to DBU and identify eligible vs ignored nets.
  std::vector<float> pin_x_f(static_cast<size_t>(np));
  std::vector<float> pin_y_f(static_cast<size_t>(np));
  std::vector<int32_t> pin_x_dbu(static_cast<size_t>(np));
  std::vector<int32_t> pin_y_dbu(static_cast<size_t>(np));
  for (int64_t pid = 0; pid < np; ++pid) {
    const int32_t x = std::clamp<int32_t>(
        static_cast<int32_t>(std::llround(px[pid] * unscale + shx)), cache.die_xl, cache.die_xh);
    const int32_t y = std::clamp<int32_t>(
        static_cast<int32_t>(std::llround(py[pid] * unscale + shy)), cache.die_yl, cache.die_yh);
    pin_x_dbu[static_cast<size_t>(pid)] = x;
    pin_y_dbu[static_cast<size_t>(pid)] = y;
    pin_x_f[static_cast<size_t>(pid)] = static_cast<float>(x);
    pin_y_f[static_cast<size_t>(pid)] = static_cast<float>(y);
  }

  std::vector<uint8_t> net_eligible(static_cast<size_t>(nn), 0);
  std::vector<int32_t> ignored_nets;
  ignored_nets.reserve(static_cast<size_t>(cache.clock_nets.size() + 64));
  int64_t eligible_cnt = 0;
  for (int32_t nid = 0; nid < static_cast<int32_t>(nn); ++nid) {
    const int32_t beg = placedb.flat_net2pin_start_map[static_cast<size_t>(nid)];
    const int32_t end = placedb.flat_net2pin_start_map[static_cast<size_t>(nid + 1)];
    const int32_t deg = end - beg;
    const int32_t drv = drv_map[static_cast<size_t>(nid)];
    const bool ok = !cache.clock_nets.count(nid) && deg >= 2 && deg <= max_deg &&
                    drv >= 0 && drv < np && placedb.pin2net_map[static_cast<size_t>(drv)] == nid;
    if (ok) {
      net_eligible[static_cast<size_t>(nid)] = 1;
      ++eligible_cnt;
    } else {
      ignored_nets.push_back(nid);
    }
  }
  if (eligible_cnt == 0) return out;

  // 2. Run FastEGR on live pin coordinates with soft-Z detour and topology export.
  auto pin_movable = build_fast_egr_pin_movable_mask(placedb, static_cast<int32_t>(np));
  irt::FastEgrExternalPinNetlistInput pin_in;
  pin_in.pin_x = pin_x_f.data();
  pin_in.pin_y = pin_y_f.data();
  pin_in.num_pins = static_cast<int32_t>(np);
  pin_in.flat_net2pin = placedb.flat_net2pin_map.data();
  pin_in.num_net2pin = static_cast<int32_t>(placedb.flat_net2pin_map.size());
  pin_in.flat_net2pin_start = placedb.flat_net2pin_start_map.data();
  pin_in.num_nets = static_cast<int32_t>(nn);
  pin_in.ignored_net_ids = ignored_nets.empty() ? nullptr : ignored_nets.data();
  pin_in.num_ignored_nets = static_cast<int32_t>(ignored_nets.size());
  pin_in.pin_movable = pin_movable.empty() ? nullptr : pin_movable.data();

  irt::FastEgrRefreshConfig rcfg;
  rcfg.enable_soft_z = true;
  rcfg.reset_history = true;
  rcfg.update_history = false;
  rcfg.return_topology = true;
  rcfg.return_soft_l_prob = false;
  rcfg.return_hard_l_dir = true;
  rcfg.compute_inflation_map = false;

  irt::FastEgrResult fres;
  try {
    fres = cache.session->refresh(nullptr, nullptr, 0, nullptr, rcfg, &pin_in);
  } catch (const std::exception& ex) {
    std::clog << "[StarTdp-FastEGR] refresh failed, falling back to Steiner: " << ex.what() << '\n';
    return out;
  }

  const auto& sgrid = cache.session->get_grid();
  cache_fast_egr_congestion(st, fres, sgrid, eligible_cnt);

  const auto& gr_rc = cache.gr_rc;
  const int32_t nl = static_cast<int32_t>(gr_rc.layer_names.size());
  const double dbu = std::max(1.0, static_cast<double>(cache.micron_dbu));
  const int32_t h_layer = cache.pref_h_layer;
  const int32_t v_layer = cache.pref_v_layer;
  const double def_rx = gr_rc.resistance_per_um[static_cast<size_t>(h_layer)];
  const double def_cx = gr_rc.capacitance_per_um[static_cast<size_t>(h_layer)];
  const double def_ry = gr_rc.resistance_per_um[static_cast<size_t>(v_layer)];
  const double def_cy = gr_rc.capacitance_per_um[static_cast<size_t>(v_layer)];

  // 3. Populate CapTable3DModel utilization grid directly from FastEGR H/V bin utilization.
  const int32_t gnx = sgrid.nx;
  const int32_t gny = sgrid.ny;
  const size_t nbins = static_cast<size_t>(std::max(0, gnx)) * static_cast<size_t>(std::max(0, gny));
  const bool has_cong_grid =
      (gnx > 0 && gny > 0 && sgrid.x_edges.size() == static_cast<size_t>(gnx + 1) &&
       sgrid.y_edges.size() == static_cast<size_t>(gny + 1) &&
       fres.raw_capacity_h.size() == nbins && fres.raw_capacity_v.size() == nbins &&
       fres.wire_demand_h.size() == nbins && fres.wire_demand_v.size() == nbins);
  std::vector<int32_t> gx_edges_dbu, gy_edges_dbu;
  std::vector<float> util_h_xy, util_v_xy;
  if (has_cong_grid) {
    gx_edges_dbu.resize(static_cast<size_t>(gnx + 1));
    gy_edges_dbu.resize(static_cast<size_t>(gny + 1));
    for (int32_t i = 0; i <= gnx; ++i) gx_edges_dbu[static_cast<size_t>(i)] = static_cast<int32_t>(std::llround(sgrid.x_edges[static_cast<size_t>(i)]));
    for (int32_t i = 0; i <= gny; ++i) gy_edges_dbu[static_cast<size_t>(i)] = static_cast<int32_t>(std::llround(sgrid.y_edges[static_cast<size_t>(i)]));
    util_h_xy.assign(nbins, 0.0f);
    util_v_xy.assign(nbins, 0.0f);
    for (size_t i = 0; i < nbins; ++i) {
      const float ch = fres.raw_capacity_h[i];
      if (ch > 1e-6f) {
        const float fh = i < fres.fix_usage_h.size() ? fres.fix_usage_h[i] : 0.0f;
        const float mh = i < fres.mov_usage_h.size() ? fres.mov_usage_h[i] : 0.0f;
        const float vh = i < fres.via_demand_h.size() ? fres.via_demand_h[i] : 0.0f;
        util_h_xy[i] = std::clamp((fh + mh + fres.wire_demand_h[i] + vh) / ch, 0.0f, 1.5f);
      }
      const float cv = fres.raw_capacity_v[i];
      if (cv > 1e-6f) {
        const float fv = i < fres.fix_usage_v.size() ? fres.fix_usage_v[i] : 0.0f;
        const float mv = i < fres.mov_usage_v.size() ? fres.mov_usage_v[i] : 0.0f;
        const float vv = i < fres.via_demand_v.size() ? fres.via_demand_v[i] : 0.0f;
        util_v_xy[i] = std::clamp((fv + mv + fres.wire_demand_v[i] + vv) / cv, 0.0f, 1.5f);
      }
    }
  }

  const bool use_captbl_m3 = !cache.inputs.gr_setup_use_lef_rc && cache.captbl_model.isLoaded() &&
                             has_cong_grid && nl > 0;
  if (use_captbl_m3) {
    parasitics::Grid3DUtil ugrid;
    ugrid.num_layers = nl;
    ugrid.nx = gnx;
    ugrid.ny = gny;
    ugrid.x_edges_dbu = gx_edges_dbu;
    ugrid.y_edges_dbu = gy_edges_dbu;
    ugrid.util.assign(static_cast<size_t>(nl) * nbins, 0.0f);
    for (int32_t fl = 0; fl < nl; ++fl) {
      const auto& src = cache.layers[static_cast<size_t>(fl)].horizontal ? util_h_xy : util_v_xy;
      float* dst = ugrid.util.data() + static_cast<size_t>(fl) * nbins;
      for (int32_t bx = 0; bx < gnx; ++bx) {
        for (int32_t by = 0; by < gny; ++by) {
          dst[static_cast<size_t>(by) * static_cast<size_t>(gnx) + static_cast<size_t>(bx)] =
              src[static_cast<size_t>(bx) * static_cast<size_t>(gny) + static_cast<size_t>(by)];
        }
      }
    }
    cache.captbl_model.updateUtilizationGrid(ugrid);
  }

  auto congestion_cap_mult = [&](bool horiz, int32_t mx_dbu, int32_t my_dbu) -> double {
    if (cache.inputs.gr_setup_use_lef_rc || !has_cong_grid) return 1.0;
    const int32_t bx = coord_to_gcell(gx_edges_dbu, mx_dbu);
    const int32_t by = coord_to_gcell(gy_edges_dbu, my_dbu);
    const float u = (horiz ? util_h_xy : util_v_xy)[static_cast<size_t>(bx) * static_cast<size_t>(gny) + static_cast<size_t>(by)];
    if (u <= 0.80f) return 1.0;
    return 1.0 + std::min(0.45, 0.35 * (static_cast<double>(u) - 0.80));
  };

  // 4. Index FastEGR edges per net and Z-detour segment spans per edge in O(E + Z).
  const int32_t num_fe_edges = static_cast<int32_t>(fres.edge_net_id.size());
  std::vector<int32_t> net_edge_count(static_cast<size_t>(nn), 0);
  for (int32_t e = 0; e < num_fe_edges; ++e) {
    const int32_t nid = fres.edge_net_id[static_cast<size_t>(e)];
    if (nid >= 0 && nid < nn && net_eligible[static_cast<size_t>(nid)]) {
      ++net_edge_count[static_cast<size_t>(nid)];
    }
  }
  std::vector<int32_t> net_edge_start(static_cast<size_t>(nn + 1), 0);
  for (int64_t nid = 0; nid < nn; ++nid) {
    net_edge_start[static_cast<size_t>(nid + 1)] =
        net_edge_start[static_cast<size_t>(nid)] + net_edge_count[static_cast<size_t>(nid)];
  }
  std::vector<int32_t> net_edge_cursor = net_edge_start;
  std::vector<int32_t> net_edge_ids(static_cast<size_t>(net_edge_start.back()));
  for (int32_t e = 0; e < num_fe_edges; ++e) {
    const int32_t nid = fres.edge_net_id[static_cast<size_t>(e)];
    if (nid >= 0 && nid < nn && net_eligible[static_cast<size_t>(nid)]) {
      net_edge_ids[static_cast<size_t>(net_edge_cursor[static_cast<size_t>(nid)]++)] = e;
    }
  }

  std::unordered_map<int32_t, std::pair<int32_t, int32_t>> z_seg_spans;
  if (!fres.z_seg_edge_idx.empty()) {
    z_seg_spans.reserve(fres.z_edge_indices.size() * 2 + 1);
    const int32_t nz = static_cast<int32_t>(fres.z_seg_edge_idx.size());
    int32_t i = 0;
    while (i < nz) {
      const int32_t eidx = fres.z_seg_edge_idx[static_cast<size_t>(i)];
      int32_t j = i + 1;
      while (j < nz && fres.z_seg_edge_idx[static_cast<size_t>(j)] == eidx) ++j;
      z_seg_spans.emplace(eidx, std::make_pair(i, j));
      i = j;
    }
  }

  // 5. Pack XplaceTimingRoutePack & SteinerSegmentRcCalibration directly from FastEGR topology.
  XplaceTimingRoutePack pack;
  pack.dbu_per_micron = dbu;
  pack.layer_names = gr_rc.layer_names;
  pack.net_vertex_start.push_back(0);
  pack.net_edge_start.push_back(0);

  if (!cache.gr_mapping_ready ||
      cache.gr_mapping.pin_net.size() != placedb.pin2net_map.size() ||
      cache.gr_mapping.driver_pin.size() != drv_map.size()) {
    cache.gr_mapping = GRPinMapping{};
    cache.gr_mapping.pin_net = placedb.pin2net_map;
    cache.gr_mapping.driver_pin = drv_map;
    for (int32_t pid = 0; pid < static_cast<int32_t>(np); ++pid) {
      cache.gr_mapping.pin_names.emplace(placedb.pin_names[static_cast<size_t>(pid)], pid);
    }
    for (int32_t nid = 0; nid < static_cast<int32_t>(nn); ++nid) {
      cache.gr_mapping.net_names.emplace(placedb.net_names[static_cast<size_t>(nid)], nid);
    }
    cache.gr_mapping_ready = true;
  }
  auto& mapping = cache.gr_mapping;
  mapping.eligible_nets.assign(static_cast<size_t>(nn), 0);

  auto& cal = out.seg_rc_cal;
  cal.num_placement_nets = nn;
  cal.dbu_per_um = dbu;
  cal.coord_unscale = unscale;
  cal.shift_x_dbu = shx;
  cal.shift_y_dbu = shy;
  cal.gcell_pitch_dbu = cache.gcell_pitch_dbu;
  cal.min_r_bound = cache.min_r_bound;
  cal.max_r_bound = cache.max_r_bound;
  cal.min_c_bound = cache.min_c_bound;
  cal.max_c_bound = cache.max_c_bound;
  {
    const double ovf_thresh =
        std::max(50.0, 0.005 * static_cast<double>(std::max<int64_t>(0, eligible_cnt)));
    cal.egr_congestion_ratio = fres.est_shorts / ovf_thresh;
  }
  cal.net_valid.assign(static_cast<size_t>(nn), 0);
  cal.net_r_x.assign(static_cast<size_t>(nn), def_rx);
  cal.net_c_x.assign(static_cast<size_t>(nn), def_cx);
  cal.net_r_y.assign(static_cast<size_t>(nn), def_ry);
  cal.net_c_y.assign(static_cast<size_t>(nn), def_cy);
  cal.net_gr_len_x_um.assign(static_cast<size_t>(nn), 0.0);
  cal.net_gr_len_y_um.assign(static_cast<size_t>(nn), 0.0);

  std::vector<std::vector<SteinerSegmentRcCalibration::WireSeg>> per_net_segs(static_cast<size_t>(nn));
  int64_t routed_cnt = 0;

  const int32_t num_fe_verts = static_cast<int32_t>(fres.steiner_x.size());
  const bool has_hard_l = (fres.hard_l_dir.size() == static_cast<size_t>(num_fe_edges));

  std::vector<LocalVertexKey> lverts;
  std::unordered_map<LocalVertexKey, int32_t, LocalVertexKeyHash> vmap;
  std::unordered_map<LocalXyKey, int32_t, LocalXyKeyHash> xy_any_vert;
  std::vector<std::tuple<int32_t, int32_t, int32_t>> ledges;
  std::unordered_set<uint64_t> edge_dedup;

  for (int32_t nid = 0; nid < static_cast<int32_t>(nn); ++nid) {
    if (!net_eligible[static_cast<size_t>(nid)]) continue;
    const int32_t pbeg = placedb.flat_net2pin_start_map[static_cast<size_t>(nid)];
    const int32_t pend = placedb.flat_net2pin_start_map[static_cast<size_t>(nid + 1)];
    const int32_t drv = drv_map[static_cast<size_t>(nid)];

    lverts.clear();
    vmap.clear();
    xy_any_vert.clear();
    ledges.clear();
    edge_dedup.clear();

    auto get_vert = [&](int32_t x, int32_t y, int32_t layer) -> int32_t {
      LocalVertexKey k{x, y, layer};
      auto it = vmap.find(k);
      if (it != vmap.end()) return it->second;
      const int32_t id = static_cast<int32_t>(lverts.size());
      vmap.emplace(k, id);
      lverts.push_back(k);
      xy_any_vert.try_emplace(LocalXyKey{x, y}, id);
      return id;
    };
    auto add_edge = [&](int32_t u, int32_t v, int32_t kind) {
      if (u == v) return;
      const int32_t a = std::min(u, v);
      const int32_t b = std::max(u, v);
      const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 33) |
                           (static_cast<uint64_t>(static_cast<uint32_t>(b)) << 1) |
                           static_cast<uint64_t>(kind & 1);
      if (edge_dedup.insert(key).second) {
        ledges.emplace_back(u, v, kind);
      }
    };
    auto add_via_stack = [&](int32_t x, int32_t y, int32_t l1, int32_t l2) {
      if (l1 == l2) return;
      const int32_t lo = std::min(l1, l2);
      const int32_t hi = std::max(l1, l2);
      for (int32_t l = lo; l < hi; ++l) {
        add_edge(get_vert(x, y, l), get_vert(x, y, l + 1), 1);
      }
    };

    double sum_lx = 0.0, sum_rx = 0.0, sum_cx = 0.0;
    double sum_ly = 0.0, sum_ry = 0.0, sum_cy = 0.0;
    auto& nsegs = per_net_segs[static_cast<size_t>(nid)];

    auto add_ortho_seg = [&](int32_t x1, int32_t y1, int32_t x2, int32_t y2) {
      if (x1 == x2 && y1 == y2) return;
      if (y1 == y2) {
        const int32_t u = get_vert(x1, y1, h_layer);
        const int32_t v = get_vert(x2, y2, h_layer);
        add_edge(u, v, 0);
        const double len_um = std::abs(static_cast<double>(x2) - x1) / dbu;
        const double rl = def_rx;
        const double cand_c =
            use_captbl_m3
                ? ((cache.captbl_model.segmentCapF(h_layer, x1, y1, x2, y2, dbu, false) * 1e12) /
                   std::max(len_um, 1e-9))
                : (def_cx * congestion_cap_mult(
                                true,
                                static_cast<int32_t>((static_cast<int64_t>(x1) + x2) / 2), y1));
        const double cl = std::isfinite(cand_c) && cand_c > 0.0 ? cand_c : def_cx;
        if (use_captbl_m3) {
          cal.min_c_bound = std::min(cal.min_c_bound, cl);
          cal.max_c_bound = std::max(cal.max_c_bound, cl);
        }
        sum_lx += len_um; sum_rx += rl * len_um; sum_cx += cl * len_um;
        nsegs.push_back({x1, y1, x2, y2, 1, static_cast<float>(rl), static_cast<float>(cl)});
      } else if (x1 == x2) {
        const int32_t u = get_vert(x1, y1, v_layer);
        const int32_t v = get_vert(x2, y2, v_layer);
        add_edge(u, v, 0);
        const double len_um = std::abs(static_cast<double>(y2) - y1) / dbu;
        const double rl = def_ry;
        const double cand_c =
            use_captbl_m3
                ? ((cache.captbl_model.segmentCapF(v_layer, x1, y1, x2, y2, dbu, false) * 1e12) /
                   std::max(len_um, 1e-9))
                : (def_cy * congestion_cap_mult(
                                false, x1,
                                static_cast<int32_t>((static_cast<int64_t>(y1) + y2) / 2)));
        const double cl = std::isfinite(cand_c) && cand_c > 0.0 ? cand_c : def_cy;
        if (use_captbl_m3) {
          cal.min_c_bound = std::min(cal.min_c_bound, cl);
          cal.max_c_bound = std::max(cal.max_c_bound, cl);
        }
        sum_ly += len_um; sum_ry += rl * len_um; sum_cy += cl * len_um;
        nsegs.push_back({x1, y1, x2, y2, 0, static_cast<float>(rl), static_cast<float>(cl)});
      } else {
        // Orthogonal L fallback
        const int32_t mx = x2, my = y1;
        add_edge(get_vert(x1, y1, h_layer), get_vert(mx, my, h_layer), 0);
        add_via_stack(mx, my, h_layer, v_layer);
        add_edge(get_vert(mx, my, v_layer), get_vert(x2, y2, v_layer), 0);
      }
    };

    auto add_l_route = [&](int32_t x1, int32_t y1, int32_t x2, int32_t y2, bool h_first) {
      if (x1 == x2 && y1 == y2) return;
      if (y1 == y2 || x1 == x2) {
        add_ortho_seg(x1, y1, x2, y2);
        return;
      }
      if (h_first) {
        add_ortho_seg(x1, y1, x2, y1);
        add_via_stack(x2, y1, h_layer, v_layer);
        add_ortho_seg(x2, y1, x2, y2);
      } else {
        add_ortho_seg(x1, y1, x1, y2);
        add_via_stack(x1, y2, h_layer, v_layer);
        add_ortho_seg(x1, y2, x2, y2);
      }
    };

    const int32_t ebeg = net_edge_start[static_cast<size_t>(nid)];
    const int32_t eend = net_edge_start[static_cast<size_t>(nid + 1)];
    for (int32_t ei = ebeg; ei < eend; ++ei) {
      const int32_t e = net_edge_ids[static_cast<size_t>(ei)];
      const int32_t u = fres.edge_from[static_cast<size_t>(e)];
      const int32_t v = fres.edge_to[static_cast<size_t>(e)];
      if (u < 0 || u >= num_fe_verts || v < 0 || v >= num_fe_verts) continue;
      const int32_t ux = static_cast<int32_t>(std::llround(fres.steiner_x[static_cast<size_t>(u)]));
      const int32_t uy = static_cast<int32_t>(std::llround(fres.steiner_y[static_cast<size_t>(u)]));
      const int32_t vx = static_cast<int32_t>(std::llround(fres.steiner_x[static_cast<size_t>(v)]));
      const int32_t vy = static_cast<int32_t>(std::llround(fres.steiner_y[static_cast<size_t>(v)]));
      auto zit = z_seg_spans.find(e);
      if (zit != z_seg_spans.end()) {
        const auto [zb, ze] = zit->second;
        int32_t cur_x = ux, cur_y = uy;
        for (int32_t s = zb; s < ze; ++s) {
          const int32_t sx1 = static_cast<int32_t>(std::llround(fres.z_seg_x1[static_cast<size_t>(s)]));
          const int32_t sy1 = static_cast<int32_t>(std::llround(fres.z_seg_y1[static_cast<size_t>(s)]));
          const int32_t sx2 = static_cast<int32_t>(std::llround(fres.z_seg_x2[static_cast<size_t>(s)]));
          const int32_t sy2 = static_cast<int32_t>(std::llround(fres.z_seg_y2[static_cast<size_t>(s)]));
          if (sx1 != cur_x || sy1 != cur_y) add_l_route(cur_x, cur_y, sx1, sy1, true);
          add_l_route(sx1, sy1, sx2, sy2, true);
          cur_x = sx2;
          cur_y = sy2;
        }
        if (cur_x != vx || cur_y != vy) add_l_route(cur_x, cur_y, vx, vy, true);
      } else {
        const bool h_first = !has_hard_l || (fres.hard_l_dir[static_cast<size_t>(e)] != irt::kFastEgrDirVFirst);
        add_l_route(ux, uy, vx, vy, h_first);
      }
    }

    // Bridge H/V layers at any shared (x, y) junction
    if (h_layer != v_layer && !lverts.empty()) {
      const size_t n_base = lverts.size();
      for (size_t vi = 0; vi < n_base; ++vi) {
        const auto kv = lverts[vi];
        if (kv.layer == h_layer && vmap.count(LocalVertexKey{kv.x, kv.y, v_layer})) {
          add_via_stack(kv.x, kv.y, h_layer, v_layer);
        }
      }
    }

    // Attach all pins of this net
    std::vector<int32_t> net_pin_verts;
    net_pin_verts.reserve(static_cast<size_t>(pend - pbeg));
    if (ledges.empty()) {
      const int32_t x0 = pin_x_dbu[static_cast<size_t>(drv)];
      const int32_t y0 = pin_y_dbu[static_cast<size_t>(drv)];
      bool all_same = true;
      for (int32_t k = pbeg; k < pend; ++k) {
        const int32_t pid = placedb.flat_net2pin_map[static_cast<size_t>(k)];
        if (pin_x_dbu[static_cast<size_t>(pid)] != x0 || pin_y_dbu[static_cast<size_t>(pid)] != y0) {
          all_same = false;
          break;
        }
      }
      if (all_same) {
        const int32_t v0 = get_vert(x0, y0, h_layer);
        net_pin_verts.assign(static_cast<size_t>(pend - pbeg), v0);
      } else {
        // Fallback star from driver when FastEGR produced no edges for non-coincident net
        for (int32_t k = pbeg; k < pend; ++k) {
          const int32_t pid = placedb.flat_net2pin_map[static_cast<size_t>(k)];
          if (pid != drv) {
            add_l_route(x0, y0, pin_x_dbu[static_cast<size_t>(pid)],
                        pin_y_dbu[static_cast<size_t>(pid)], true);
          }
        }
        if (h_layer != v_layer) {
          const size_t nb = lverts.size();
          for (size_t vi = 0; vi < nb; ++vi) {
            const auto kv = lverts[vi];
            if (kv.layer == h_layer && vmap.count(LocalVertexKey{kv.x, kv.y, v_layer})) {
              add_via_stack(kv.x, kv.y, h_layer, v_layer);
            }
          }
        }
      }
    }

    if (net_pin_verts.empty()) {
      for (int32_t k = pbeg; k < pend; ++k) {
        const int32_t pid = placedb.flat_net2pin_map[static_cast<size_t>(k)];
        const int32_t px_i = pin_x_dbu[static_cast<size_t>(pid)];
        const int32_t py_i = pin_y_dbu[static_cast<size_t>(pid)];
        auto it = xy_any_vert.find(LocalXyKey{px_i, py_i});
        if (it != xy_any_vert.end()) {
          net_pin_verts.push_back(it->second);
        } else if (!lverts.empty()) {
          // Attach to nearest existing vertex via clean L-stub
          int32_t best_v = 0;
          int64_t best_d = std::numeric_limits<int64_t>::max();
          for (size_t vi = 0; vi < lverts.size(); ++vi) {
            const int64_t d = std::abs(static_cast<int64_t>(lverts[vi].x) - px_i) +
                              std::abs(static_cast<int64_t>(lverts[vi].y) - py_i);
            if (d < best_d) { best_d = d; best_v = static_cast<int32_t>(vi); }
          }
          const auto bv = lverts[static_cast<size_t>(best_v)];
          add_l_route(px_i, py_i, bv.x, bv.y, true);
          if (h_layer != v_layer) {
            add_via_stack(bv.x, bv.y, h_layer, v_layer);
            add_via_stack(px_i, py_i, h_layer, v_layer);
          }
          auto it2 = xy_any_vert.find(LocalXyKey{px_i, py_i});
          net_pin_verts.push_back(it2 != xy_any_vert.end() ? it2->second : best_v);
        } else {
          net_pin_verts.push_back(get_vert(px_i, py_i, h_layer));
        }
      }
    }

    if (lverts.empty() || static_cast<int32_t>(net_pin_verts.size()) != (pend - pbeg)) {
      nsegs.clear();
      continue;
    }

    // Ensure full graph connectivity across all local vertices before committing to pack
    if (!ledges.empty() && lverts.size() > 1) {
      std::vector<std::vector<int32_t>> adj(lverts.size());
      for (const auto& [u, v, _] : ledges) {
        adj[static_cast<size_t>(u)].push_back(v);
        adj[static_cast<size_t>(v)].push_back(u);
      }
      std::vector<uint8_t> vis(lverts.size(), 0);
      std::vector<int32_t> q;
      q.reserve(lverts.size());
      auto bfs = [&](int32_t start) {
        vis[static_cast<size_t>(start)] = 1;
        q.push_back(start);
        for (size_t head = 0; head < q.size(); ++head) {
          for (int32_t nb : adj[static_cast<size_t>(q[head])]) {
            if (!vis[static_cast<size_t>(nb)]) {
              vis[static_cast<size_t>(nb)] = 1;
              q.push_back(nb);
            }
          }
        }
      };
      bfs(net_pin_verts[0]);
      if (q.size() < lverts.size()) {
        // Connect any disconnected vertex directly to nearest visited vertex
        for (size_t vi = 0; vi < lverts.size(); ++vi) {
          if (vis[vi]) continue;
          int32_t best_u = q[0];
          int64_t best_d = std::numeric_limits<int64_t>::max();
          for (int32_t u : q) {
            const int64_t d = std::abs(static_cast<int64_t>(lverts[static_cast<size_t>(u)].x) - lverts[vi].x) +
                              std::abs(static_cast<int64_t>(lverts[static_cast<size_t>(u)].y) - lverts[vi].y);
            if (d < best_d) { best_d = d; best_u = u; }
          }
          const auto a = lverts[static_cast<size_t>(best_u)];
          const auto b = lverts[vi];
          const size_t before_v = lverts.size();
          const size_t before_e = ledges.size();
          add_l_route(a.x, a.y, b.x, b.y, true);
          if (h_layer != v_layer) {
            add_via_stack(a.x, a.y, h_layer, v_layer);
            add_via_stack(b.x, b.y, h_layer, v_layer);
          }
          if (lverts.size() > before_v) {
            adj.resize(lverts.size());
            vis.resize(lverts.size(), 0);
          }
          for (size_t ei = before_e; ei < ledges.size(); ++ei) {
            const auto [eu, ev, _] = ledges[ei];
            adj[static_cast<size_t>(eu)].push_back(ev);
            adj[static_cast<size_t>(ev)].push_back(eu);
          }
          bfs(static_cast<int32_t>(vi));
        }
      }
    }

    const int32_t pack_nid = static_cast<int32_t>(pack.net_names.size());
    const int32_t v_base = static_cast<int32_t>(pack.vertex_net.size());
    pack.net_names.push_back(placedb.net_names[static_cast<size_t>(nid)]);
    pack.net_status.push_back(ledges.empty() ? 1 : 0);
    for (const auto& lv : lverts) {
      pack.vertex_net.push_back(pack_nid);
      pack.vertex_layer.push_back(lv.layer);
      pack.vertex_x_dbu.push_back(lv.x);
      pack.vertex_y_dbu.push_back(lv.y);
    }
    pack.net_vertex_start.push_back(static_cast<int32_t>(pack.vertex_net.size()));

    for (const auto& [u, v, k] : ledges) {
      pack.edge_from.push_back(v_base + u);
      pack.edge_to.push_back(v_base + v);
      pack.edge_kind.push_back(k);
    }
    pack.net_edge_start.push_back(static_cast<int32_t>(pack.edge_from.size()));

    for (int32_t k = pbeg; k < pend; ++k) {
      const int32_t pid = placedb.flat_net2pin_map[static_cast<size_t>(k)];
      const int32_t pvi = net_pin_verts[static_cast<size_t>(k - pbeg)];
      pack.pin_names.push_back(placedb.pin_names[static_cast<size_t>(pid)]);
      pack.pin_net.push_back(pack_nid);
      pack.pin_vertex.push_back(v_base + pvi);
      pack.pin_is_driver.push_back(pid == drv ? 1 : 0);
      pack.pin_access_layer.push_back(lverts[static_cast<size_t>(pvi)].layer);
      pack.pin_physical_layer.push_back(static_cast<int32_t>(cache.pin_phys_layer[static_cast<size_t>(pid)]));
      pack.pin_x_dbu.push_back(pin_x_dbu[static_cast<size_t>(pid)]);
      pack.pin_y_dbu.push_back(pin_y_dbu[static_cast<size_t>(pid)]);
    }
    mapping.eligible_nets[static_cast<size_t>(nid)] = 1;

    cal.net_valid[static_cast<size_t>(nid)] = 1;
    cal.net_gr_len_x_um[static_cast<size_t>(nid)] = sum_lx;
    cal.net_gr_len_y_um[static_cast<size_t>(nid)] = sum_ly;
    if (sum_lx > 1e-9) {
      cal.net_r_x[static_cast<size_t>(nid)] = sum_rx / sum_lx;
      cal.net_c_x[static_cast<size_t>(nid)] = sum_cx / sum_lx;
    }
    if (sum_ly > 1e-9) {
      cal.net_r_y[static_cast<size_t>(nid)] = sum_ry / sum_ly;
      cal.net_c_y[static_cast<size_t>(nid)] = sum_cy / sum_ly;
    }
    ++routed_cnt;
  }

  if (routed_cnt == 0) return out;

  cal.net_seg_start.assign(static_cast<size_t>(nn + 1), 0);
  int64_t total_segs = 0;
  for (int64_t nid = 0; nid < nn; ++nid) {
    total_segs += static_cast<int64_t>(per_net_segs[static_cast<size_t>(nid)].size());
    cal.net_seg_start[static_cast<size_t>(nid + 1)] = total_segs;
  }
  cal.segs.reserve(static_cast<size_t>(total_segs));
  for (int64_t nid = 0; nid < nn; ++nid) {
    const auto& v = per_net_segs[static_cast<size_t>(nid)];
    cal.segs.insert(cal.segs.end(), v.begin(), v.end());
  }

  // 6. Evaluate teacher RCValues via GRParasitics and merge onto fallback_teacher.
  try {
    const auto dtype = caps[0].scalar_type();
    auto snap = prepare_gr_snapshot(pack, gr_rc, mapping, dtype);
    GRParasitics gr_op(snap);
    auto gr_rc_vals = gr_op.forward(
        caps[0].detach().to(torch::kCPU, dtype).contiguous(),
        caps[1].detach().to(torch::kCPU, dtype).contiguous(),
        caps[2].detach().to(torch::kCPU, dtype).contiguous());

    out.teacher_rc = fallback_teacher;
    const auto valid_ids_cpu = snap.valid_pin_ids;
    for (size_t m = 0; m < 3; ++m) {
      auto merge_field = [&](torch::Tensor& dst, const torch::Tensor& src_cpu) {
        if (!dst.defined() || !src_cpu.defined()) return;
        const auto dev = dst.device();
        const auto dt = dst.scalar_type();
        const auto ids = valid_ids_cpu.to(dev);
        const auto vals = src_cpu.index_select(0, valid_ids_cpu).to(dev, dt);
        if (dst.size(0) == np) {
          dst = dst.index_copy(0, ids, vals);
        } else if (dst.size(0) > np) {
          auto head = dst.narrow(0, 0, np).index_copy(0, ids, vals);
          dst = torch::cat({head, dst.narrow(0, np, dst.size(0) - np)}, 0);
        }
      };
      merge_field(out.teacher_rc.pin_caps[m], gr_rc_vals.pin_caps[m]);
      merge_field(out.teacher_rc.loads[m], gr_rc_vals.loads[m]);
      merge_field(out.teacher_rc.delays[m], gr_rc_vals.delays[m]);
      merge_field(out.teacher_rc.ldelays[m], gr_rc_vals.ldelays[m]);
      merge_field(out.teacher_rc.betas[m], gr_rc_vals.betas[m]);
      merge_field(out.teacher_rc.impulses[m], gr_rc_vals.impulses[m]);
    }
  } catch (const std::exception& ex) {
    std::clog << "[StarTdp-FastEGR] GRParasitics merge failed, falling back to Steiner: "
              << ex.what() << '\n';
    return ExactEgrStarTdpCalibration{};
  }

  out.active = true;
  out.routed_nets = routed_cnt;
  out.overflow_tracks = fres.est_shorts;
  out.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  return out;
}

std::optional<ExactEgrCongestionSnapshot> query_cached_exact_egr_congestion(const MacroPlaceDB& placedb) {
  if (!placedb.fast_egr_state) return std::nullopt;
  const auto& snap = placedb.fast_egr_state->last_exact_egr_congestion;
  if (!snap.valid) return std::nullopt;
  return snap;
}

}  // namespace ecc_placeopt::ops
