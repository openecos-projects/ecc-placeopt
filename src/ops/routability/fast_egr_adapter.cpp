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

#include "ExactEgr.hpp"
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

  // Cached layout specification and per-layer RC table for StarTdp 3D ExactEgr calibration
  struct ExactEgrStarCache {
    bool initialized = false;
    bool available = false;
    ExactEgrRcInputs inputs;
    int64_t num_nets = 0;
    int64_t num_pins = 0;
    irt::ExactEgrConfig ecfg;
    irt::ExactEgrDesignSpec layout_spec;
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
  };
  ExactEgrStarCache star_egr_cache;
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

void cache_exact_egr_congestion(FastEgrAdapterState& st,
                                const irt::ExactEgrCongestionView& cview,
                                const irt::ExactEgrGridInfo& ginfo,
                                int64_t routed_nets) {
  const int32_t nx = cview.nx;
  const int32_t ny = cview.ny;
  if (nx <= 0 || ny <= 0 || ginfo.x_edges.size() < 2 || ginfo.y_edges.size() < 2) return;

  ExactEgrCongestionSnapshot snap;
  snap.valid = true;
  snap.overflow_tracks = cview.total_overflow_tracks;
  snap.overflow_threshold = std::max(50.0, 0.005 * static_cast<double>(std::max<int64_t>(0, routed_nets)));
  snap.max_util = cview.max_util;
  snap.routed_nets = routed_nets;
  snap.overflow_edges = cview.overflow_edges;
  snap.nx = nx;
  snap.ny = ny;
  snap.bounds_dbu = {
      static_cast<double>(ginfo.x_edges.front()),
      static_cast<double>(ginfo.y_edges.front()),
      static_cast<double>(ginfo.x_edges.back()),
      static_cast<double>(ginfo.y_edges.back()),
  };
  if (snap.overflow_tracks > 2.0 * snap.overflow_threshold) {
    const size_t ncells = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    snap.h_ovfl_xy.assign(ncells, 0.0f);
    snap.v_ovfl_xy.assign(ncells, 0.0f);
    for (int32_t x = 0; x < nx; ++x) {
      for (int32_t y = 0; y < ny; ++y) {
        float h_max = 0.0f, v_max = 0.0f;
        int32_t active_rank = 0;
        for (const auto& lv : cview.layers) {
          if (lv.dim_x <= 0 || lv.dim_y <= 0) continue;
          const float lw = (active_rank < 2) ? 1.35f : 1.0f;
          ++active_rank;
          auto sample = [&](int32_t ex, int32_t ey) -> float {
            if (ex < 0 || ex >= lv.dim_x || ey < 0 || ey >= lv.dim_y) return 0.0f;
            const size_t idx = static_cast<size_t>(ey) * static_cast<size_t>(lv.dim_x) + static_cast<size_t>(ex);
            const float ot = lv.overflow_tracks[idx];
            if (ot <= 0.0f) return 0.0f;
            return lw * ot / std::max(1.0f, lv.usable_tracks[idx]);
          };
          if (lv.horizontal) {
            h_max = std::max(h_max, std::max(sample(x - 1, y), sample(x, y)));
          } else {
            v_max = std::max(v_max, std::max(sample(x, y - 1), sample(x, y)));
          }
        }
        const size_t ci = static_cast<size_t>(x) * static_cast<size_t>(ny) + static_cast<size_t>(y);
        snap.h_ovfl_xy[ci] = h_max;
        snap.v_ovfl_xy[ci] = v_max;
      }
    }
  }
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

torch::Tensor try_forward_exact_egr_3d_area_adjust(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    PinPos& pin_pos_op, const torch::Tensor& pos,
    int32_t gx, int32_t gy,
    std::map<std::string, double>& last_metrics);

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
  if (auto egr3d = try_forward_exact_egr_3d_area_adjust(cfg, placedb, pin_pos_op, pos, gx, gy, last_metrics);
      egr3d.defined()) {
    return egr3d;
  }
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

  cache = FastEgrAdapterState::ExactEgrStarCache{};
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
      std::cerr << "[StarTdp-ExactEGR] Warning: " << message << " (using fallback RC)\n";
    }
  }
  cache.initialized = true;

  if (!placedb.timing ||
      placedb.net_names.size() != static_cast<size_t>(nn) ||
      placedb.pin_names.size() != static_cast<size_t>(np)) {
    cache.available = false;
    return false;
  }

  irt::ExactEgrConfig ecfg;
  ecfg.route_clock_nets = false;
  ecfg.respect_routed_wires = false;
  ecfg.enable_pin_access_blockage = false;
  ecfg.reroute_rounds = 2;
  ecfg.num_threads = std::max(1, cfg.device.num_threads);

  // ExactEGR accepts names only. Discover the full stack without any bounds,
  // then extract the bounded spec with canonical names, including layer zero.
  irt::ExactEgrDesignSpec raw_spec;
  int32_t bot_l = 0, top_l = 0;
  try {
    raw_spec = irt::ExactEgrSession::extractSpecFromIdb(ecfg);
    if (raw_spec.layers.size() < 3) return false;
    const auto nl = static_cast<int32_t>(raw_spec.layers.size());
    auto index = [&](const std::string& value, int32_t fallback) {
      if (value.empty()) return fallback;
      int32_t idx = -1;
      const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), idx);
      if (ec == std::errc{} && end == value.data() + value.size()) {
        return idx >= 0 && idx < nl ? idx : -1;
      }
      for (int32_t i = 0; i < nl; ++i) {
        if (to_upper_ascii(raw_spec.layers[i].name) == to_upper_ascii(value)) return i;
      }
      return -1;
    };
    top_l = index(inputs.top_layer, nl - 1);
    bot_l = index(inputs.bottom_layer, ecfg.skip_bottom_layer && top_l > 0 ? 1 : 0);
    if (bot_l < 0 || top_l < bot_l) return false;
    if (!inputs.bottom_layer.empty() || !inputs.top_layer.empty()) {
      ecfg.bottom_routing_layer = raw_spec.layers[bot_l].name;
      ecfg.top_routing_layer = raw_spec.layers[top_l].name;
      if (bot_l == 0) ecfg.skip_bottom_layer = false;
      raw_spec = irt::ExactEgrDesignSpec{};  // Release the unbounded netlist before re-extraction.
      raw_spec = irt::ExactEgrSession::extractSpecFromIdb(ecfg);
      if (static_cast<int32_t>(raw_spec.layers.size()) != nl) return false;
    }
  } catch (const std::exception&) {
    return false;
  }
  const auto nl = static_cast<int32_t>(raw_spec.layers.size());
  cache.bot_active_layer = bot_l;
  cache.top_active_layer = top_l;
  cache.gcell_pitch_dbu = std::max<int32_t>(1000, raw_spec.row_height * std::max<int32_t>(1, ecfg.gcell_row_mult));

  // Extract pin physical layer lookup from iDB nets before clearing raw_spec.nets
  std::unordered_map<std::string, int8_t> pin_layer_by_name;
  for (const auto& n : raw_spec.nets) {
    for (const auto& p : n.pins) {
      if (!p.name.empty()) pin_layer_by_name[p.name] = p.physical_layer;
    }
  }
  cache.pin_phys_layer.assign(static_cast<size_t>(np), static_cast<int8_t>(std::clamp(bot_l, 0, nl - 1)));
  for (int64_t pid = 0; pid < np; ++pid) {
    auto it = pin_layer_by_name.find(placedb.pin_names[static_cast<size_t>(pid)]);
    if (it != pin_layer_by_name.end()) {
      cache.pin_phys_layer[static_cast<size_t>(pid)] =
          static_cast<int8_t>(std::clamp<int32_t>(it->second, 0, nl - 1));
    }
  }
  raw_spec.nets.clear();
  raw_spec.cells.clear();
  cache.layout_spec = std::move(raw_spec);
  cache.ecfg = ecfg;

  const double dbu_um = std::max(1.0, static_cast<double>(cache.layout_spec.micron_dbu));
  std::vector<parasitics::LayerGeometry> layers;
  layers.reserve(cache.layout_spec.layers.size());
  for (const auto& ly : cache.layout_spec.layers) {
    layers.push_back({ly.name, ly.min_width > 0 ? ly.min_width / dbu_um : 0.0,
                      ly.pitch > 0 ? ly.pitch / dbu_um : 0.0, static_cast<bool>(ly.horizontal)});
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

  // Pre-build reusable GRPinMapping string lookup tables once per placement
  // topology so repeated StarTdp ExactEGR refreshes avoid re-hashing millions
  // of pin and net names.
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

}  // namespace

torch::Tensor try_forward_exact_egr_3d_area_adjust(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    PinPos& pin_pos_op, const torch::Tensor& pos,
    int32_t gx, int32_t gy,
    std::map<std::string, double>& last_metrics) {
  if (!cfg.discrete.s5b1_cone_opt_use_exact_egr) return {};
  auto& st = get_adapter_state(placedb);
  auto& cache = st.star_egr_cache;
  if (!ensure_star_egr_cache(cfg, placedb, st)) return {};

  const auto t0 = std::chrono::steady_clock::now();
  const int64_t nn = placedb.num_nets();
  const int64_t np = static_cast<int64_t>(placedb.pin2net_map.size());
  if (nn <= 0 || np <= 0 || !placedb.timing) return {};

  torch::Tensor pin_pos_cpu;
  {
    torch::NoGradGuard no_grad;
    pin_pos_cpu = pin_pos_op(pos).detach().to(torch::kCPU, torch::kFloat64).contiguous();
  }
  if (pin_pos_cpu.numel() != 2 * np) return {};
  const double* px = pin_pos_cpu.data_ptr<double>();
  const double* py = px + np;
  const auto [unscale, shift] = coordinate_transform(cfg);
  const double shx = shift[0];
  const double shy = shift[1];
  const auto& die = cache.layout_spec.die;
  const int64_t max_deg = std::max<int64_t>(2, static_cast<int64_t>(cfg.geometry.ignore_net_degree));
  const auto& drv_map = placedb.timing->net2driver_pin_map.data;
  if (static_cast<int64_t>(drv_map.size()) < nn) return {};

  irt::ExactEgrDesignSpec spec = cache.layout_spec;
  spec.nets.reserve(static_cast<size_t>(nn));
  for (int32_t nid = 0; nid < static_cast<int32_t>(nn); ++nid) {
    if (cache.clock_nets.count(nid)) continue;
    const int32_t beg = placedb.flat_net2pin_start_map[static_cast<size_t>(nid)];
    const int32_t end = placedb.flat_net2pin_start_map[static_cast<size_t>(nid + 1)];
    const int32_t deg = end - beg;
    if (deg < 2 || deg > max_deg) continue;
    const int32_t drv = drv_map[static_cast<size_t>(nid)];
    if (drv < 0 || drv >= np || placedb.pin2net_map[static_cast<size_t>(drv)] != nid) continue;

    irt::ExactEgrNetSpec ns;
    ns.net_id = static_cast<int32_t>(spec.nets.size());
    ns.name = placedb.net_names[static_cast<size_t>(nid)];
    ns.is_clock = false;
    ns.pins.reserve(static_cast<size_t>(deg));
    bool ok_drv = false;
    for (int32_t k = beg; k < end; ++k) {
      const int32_t pid = placedb.flat_net2pin_map[static_cast<size_t>(k)];
      if (pid < 0 || pid >= np) continue;
      irt::ExactEgrPinSpec ps;
      ps.name = placedb.pin_names[static_cast<size_t>(pid)];
      ps.x_dbu = std::clamp<int32_t>(
          static_cast<int32_t>(std::llround(px[pid] * unscale + shx)), die.xl, die.xh);
      ps.y_dbu = std::clamp<int32_t>(
          static_cast<int32_t>(std::llround(py[pid] * unscale + shy)), die.yl, die.yh);
      ps.physical_layer = cache.pin_phys_layer[static_cast<size_t>(pid)];
      ps.is_driver = (pid == drv);
      if (ps.is_driver) ok_drv = true;
      ns.pins.push_back(std::move(ps));
    }
    if (!ok_drv || static_cast<int32_t>(ns.pins.size()) != deg) continue;
    spec.nets.push_back(std::move(ns));
  }
  if (spec.nets.empty()) return {};

  irt::ExactEgrConfig ecfg = cache.ecfg;
  ecfg.enable_pin_access_blockage = true;
  std::unique_ptr<irt::ExactEgrSession> session;
  irt::ExactEgrSummary summary;
  try {
    session = irt::ExactEgrSession::fromSpec(spec, ecfg);
    summary = session->buildInitial({});
  } catch (const std::exception& ex) {
    std::clog << "[ExactEGR-3D] inflation routing failed, falling back to 2D FastEGR: " << ex.what() << "\n";
    return {};
  }

  const auto cview = session->queryCongestion();
  const auto& ginfo = session->gridInfo();
  const int32_t nx = cview.nx;
  const int32_t ny = cview.ny;
  if (nx <= 0 || ny <= 0 || ginfo.x_edges.size() < 2 || ginfo.y_edges.size() < 2) return {};
  cache_exact_egr_congestion(st, cview, ginfo, summary.routed_nets);

  const double ovf_thresh =
      std::max(50.0, 0.005 * static_cast<double>(std::max<int32_t>(0, summary.routed_nets)));
  const bool severe_congestion =
      (cview.total_overflow_tracks > ovf_thresh) || (cview.max_util > 1.50f);
  // Hotspot-tail gate: only treat congestion as negligible when BOTH total overflow
  // and peak per-edge utilization are low.
  const bool minimal_congestion =
      (cview.total_overflow_tracks <= 0.5 * ovf_thresh) && (cview.max_util <= 1.25f);

  std::vector<float> ovfl_xy(static_cast<size_t>(nx) * static_cast<size_t>(ny), 0.0f);
  int64_t ovfl_bins = 0;
  int64_t pin_hot_bins = 0;
  float ovfl_max = 0.0f;
  double ovfl_sum = 0.0;

  // Count movable cell pins per ExactEgr GCell for intra-GCell pin-access pricing
  std::vector<int32_t> pin_count_xy(static_cast<size_t>(nx) * static_cast<size_t>(ny), 0);
  if (!minimal_congestion) {
    const int64_t nm_pins = placedb.num_movable_nodes();
    const bool has_p2n = static_cast<int64_t>(placedb.pin2node_map.size()) >= np;
    for (int64_t pid = 0; pid < np; ++pid) {
      if (has_p2n && placedb.pin2node_map[static_cast<size_t>(pid)] >= nm_pins) continue;
      const int32_t x_dbu = std::clamp<int32_t>(
          static_cast<int32_t>(std::llround(px[pid] * unscale + shx)), die.xl, die.xh);
      const int32_t y_dbu = std::clamp<int32_t>(
          static_cast<int32_t>(std::llround(py[pid] * unscale + shy)), die.yl, die.yh);
      const int32_t gx_e = coord_to_gcell(ginfo.x_edges, x_dbu);
      const int32_t gy_e = coord_to_gcell(ginfo.y_edges, y_dbu);
      ++pin_count_xy[static_cast<size_t>(gx_e) * static_cast<size_t>(ny) + static_cast<size_t>(gy_e)];
    }
  }

  if (!minimal_congestion) {
    // Identify lowest two active routing layers (e.g. MET2/MET3) where pin access
    // and short-track DRCs concentrate (weighted 1.35x in overflow pressure).
    for (int32_t x = 0; x < nx; ++x) {
      for (int32_t y = 0; y < ny; ++y) {
        float max_layer_ovfl = 0.0f;
        float max_layer_util = 0.0f;
        float sum_h_usage = 0.0f, sum_h_usable = 0.0f;
        float sum_v_usage = 0.0f, sum_v_usable = 0.0f;
        float low_layer_usable = 0.0f;
        int32_t active_layer_rank = 0;
        for (const auto& lv : cview.layers) {
          if (lv.dim_x <= 0 || lv.dim_y <= 0) continue;
          const bool is_lower = (active_layer_rank < 2);
          const float layer_weight = is_lower ? 1.35f : 1.0f;
          ++active_layer_rank;
          float l_ovfl = 0.0f;
          float l_util = 0.0f;
          float l_usage = 0.0f;
          float l_usable = 0.0f;
          auto sample_edge = [&](int32_t ex, int32_t ey) {
            if (ex < 0 || ex >= lv.dim_x || ey < 0 || ey >= lv.dim_y) return;
            const size_t pos_idx =
                static_cast<size_t>(ey) * static_cast<size_t>(lv.dim_x) + static_cast<size_t>(ex);
            const float u = lv.util[pos_idx];
            const float ot = lv.overflow_tracks[pos_idx];
            const float usab = lv.usable_tracks[pos_idx];
            const float usag = lv.usage_tracks[pos_idx];
            const float rel_ov = ot > 0.0f ? (layer_weight * ot / std::max(1.0f, usab)) : 0.0f;
            if (rel_ov > l_ovfl) l_ovfl = rel_ov;
            if (u > l_util) {
              l_util = u;
              l_usage = usag;
              l_usable = usab;
            }
          };
          if (lv.horizontal) {
            sample_edge(x - 1, y);
            sample_edge(x, y);
            sum_h_usage += l_usage;
            sum_h_usable += l_usable;
          } else {
            sample_edge(x, y - 1);
            sample_edge(x, y);
            sum_v_usage += l_usage;
            sum_v_usable += l_usable;
          }
          if (is_lower) low_layer_usable += l_usable;
          if (l_ovfl > max_layer_ovfl) max_layer_ovfl = l_ovfl;
          if (l_util > max_layer_util) max_layer_util = l_util;
        }
        float hv_ovfl = 0.0f;
        if (sum_h_usable > 1e-6f && sum_h_usage > sum_h_usable) {
          hv_ovfl = std::max(hv_ovfl, (sum_h_usage - sum_h_usable) / sum_h_usable);
        }
        if (sum_v_usable > 1e-6f && sum_v_usage > sum_v_usable) {
          hv_ovfl = std::max(hv_ovfl, (sum_v_usage - sum_v_usable) / sum_v_usable);
        }
        float cell_ovfl = std::max(max_layer_ovfl, hv_ovfl);
        if (severe_congestion && max_layer_util > 0.85f) {
          cell_ovfl = std::max(cell_ovfl, 0.35f * (max_layer_util - 0.85f));
        }
        const float pc = static_cast<float>(
            pin_count_xy[static_cast<size_t>(x) * static_cast<size_t>(ny) + static_cast<size_t>(y)]);
        if (severe_congestion && low_layer_usable >= 2.0f && pc > 0.85f * low_layer_usable) {
          const float pin_pressure = std::min(0.60f, 0.25f * (pc / low_layer_usable - 0.85f));
          if (pin_pressure > cell_ovfl) ++pin_hot_bins;
          cell_ovfl = std::max(cell_ovfl, pin_pressure);
        }
        if (cell_ovfl > 0.0f) {
          ovfl_xy[static_cast<size_t>(x) * static_cast<size_t>(ny) + static_cast<size_t>(y)] = cell_ovfl;
          ++ovfl_bins;
          if (cell_ovfl > ovfl_max) ovfl_max = cell_ovfl;
          ovfl_sum += static_cast<double>(cell_ovfl);
        } else if (severe_congestion && max_layer_util < 0.70f) {
          // Emit negative cold-bin signal in [-0.15, 0) so AdjustNodeArea can perform
          // constant-area cold-to-hot virtual redistribution when whitespace is exhausted.
          const float cold = -0.15f * (1.0f - max_layer_util / 0.70f);
          ovfl_xy[static_cast<size_t>(x) * static_cast<size_t>(ny) + static_cast<size_t>(y)] = cold;
        }
      }
    }
  }

  auto ovfl = vec_to_2d_tensor(ovfl_xy, nx, ny, pos.device(), pos.scalar_type());
  const std::array<double, 4> src_bounds{
      static_cast<double>(ginfo.x_edges.front()), static_cast<double>(ginfo.y_edges.front()),
      static_cast<double>(ginfo.x_edges.back()), static_cast<double>(ginfo.y_edges.back())};
  const auto dst_bounds = routing_grid_bounds_dbu(cfg, placedb);
  auto ovfl_proj = project_xy_map(ovfl, src_bounds, dst_bounds, gx, gy);
  auto utilization = (ovfl_proj + 1.0).contiguous();

  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
  last_metrics.clear();
  last_metrics["num_overflow_nets"] = static_cast<double>(summary.overflow_nets);
  last_metrics["est_shorts"] = cview.total_overflow_tracks;
  last_metrics["gr_est_shorts"] = cview.total_overflow_tracks;
  last_metrics["gr_wirelength"] = summary.total_wirelength_um;
  last_metrics["gr_num_vias"] = static_cast<double>(summary.total_vias);
  last_metrics["gr_vias"] = static_cast<double>(summary.total_vias);
  last_metrics["elapsed_ms"] = elapsed_ms;
  last_metrics["elapsed_sec"] = elapsed_ms / 1000.0;
  last_metrics["route_xsize"] = static_cast<double>(gx);
  last_metrics["route_ysize"] = static_cast<double>(gy);

  const double bin_pct = 100.0 * static_cast<double>(ovfl_bins) / std::max<double>(1.0, static_cast<double>(nx) * ny);
  std::clog << "[ExactEGR-3D] inflation grid=" << gx << "x" << gy
            << " egr_grid=" << nx << "x" << ny
            << " ovf_tracks=" << cview.total_overflow_tracks
            << " thresh=" << ovf_thresh
            << " ovfl_edges=" << cview.overflow_edges
            << " ovfl_nets=" << summary.overflow_nets
            << " max_util=" << cview.max_util
            << " ovfl_max=" << ovfl_max
            << " ovfl_mean=" << (ovfl_sum / std::max<double>(1.0, static_cast<double>(nx) * ny))
            << " ovfl_bin%=" << bin_pct
            << " pin_hot_bins=" << pin_hot_bins
            << " minimal=" << (minimal_congestion ? 1 : 0)
            << " elapsed_ms=" << elapsed_ms << "\n";
  return utilization;
}

ExactEgrStarTdpCalibration compute_exact_egr_star_tdp_calibration(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    const torch::Tensor& pin_pos, const RCModes& caps,
    const RCValues& fallback_teacher) {
  ECC_PLACEOPT_PROFILE_SCOPE("star.refresh.exact_egr_rc");
  ExactEgrStarTdpCalibration out;
  auto& st = get_adapter_state(placedb);
  auto& cache = st.star_egr_cache;
  if (!ensure_star_egr_cache(cfg, placedb, st)) return out;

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
  const auto& die = cache.layout_spec.die;
  const int64_t max_deg = std::max<int64_t>(2, static_cast<int64_t>(cfg.geometry.ignore_net_degree));
  const auto& drv_map = placedb.timing->net2driver_pin_map.data;
  if (static_cast<int64_t>(drv_map.size()) < nn) return out;

  // 1. Build live ExactEgrDesignSpec with current GP pin coordinates
  irt::ExactEgrDesignSpec spec = cache.layout_spec;
  spec.nets.reserve(static_cast<size_t>(nn));
  std::vector<int32_t> egr_to_pnet;
  egr_to_pnet.reserve(static_cast<size_t>(nn));
  std::vector<std::vector<int32_t>> egr_net_pids;
  egr_net_pids.reserve(static_cast<size_t>(nn));

  for (int32_t nid = 0; nid < static_cast<int32_t>(nn); ++nid) {
    if (cache.clock_nets.count(nid)) continue;
    const int32_t beg = placedb.flat_net2pin_start_map[static_cast<size_t>(nid)];
    const int32_t end = placedb.flat_net2pin_start_map[static_cast<size_t>(nid + 1)];
    const int32_t deg = end - beg;
    if (deg < 2 || deg > max_deg) continue;
    const int32_t drv = drv_map[static_cast<size_t>(nid)];
    if (drv < 0 || drv >= np || placedb.pin2net_map[static_cast<size_t>(drv)] != nid) continue;

    irt::ExactEgrNetSpec ns;
    ns.net_id = static_cast<int32_t>(spec.nets.size());
    ns.name = placedb.net_names[static_cast<size_t>(nid)];
    ns.is_clock = false;
    ns.pins.reserve(static_cast<size_t>(deg));
    std::vector<int32_t> pids;
    pids.reserve(static_cast<size_t>(deg));
    bool ok_drv = false;
    for (int32_t k = beg; k < end; ++k) {
      const int32_t pid = placedb.flat_net2pin_map[static_cast<size_t>(k)];
      if (pid < 0 || pid >= np) continue;
      irt::ExactEgrPinSpec ps;
      ps.name = placedb.pin_names[static_cast<size_t>(pid)];
      ps.x_dbu = std::clamp<int32_t>(
          static_cast<int32_t>(std::llround(px[pid] * unscale + shx)), die.xl, die.xh);
      ps.y_dbu = std::clamp<int32_t>(
          static_cast<int32_t>(std::llround(py[pid] * unscale + shy)), die.yl, die.yh);
      ps.physical_layer = cache.pin_phys_layer[static_cast<size_t>(pid)];
      ps.is_driver = (pid == drv);
      if (ps.is_driver) ok_drv = true;
      ns.pins.push_back(std::move(ps));
      pids.push_back(pid);
    }
    if (!ok_drv || static_cast<int32_t>(ns.pins.size()) != deg) continue;
    spec.nets.push_back(std::move(ns));
    egr_to_pnet.push_back(nid);
    egr_net_pids.push_back(std::move(pids));
  }
  if (spec.nets.empty()) return out;

  // 2. Run parallel 3D ExactEgr global routing on live GP coordinates
  std::unique_ptr<irt::ExactEgrSession> session;
  irt::ExactEgrSummary egr_summary;
  try {
    session = irt::ExactEgrSession::fromSpec(spec, cache.ecfg);
    egr_summary = session->buildInitial({});
  } catch (const std::exception& ex) {
    std::clog << "[StarTdp-ExactEGR] routing failed, falling back to Steiner: " << ex.what() << '\n';
    return out;
  }
  const auto cview = session->queryCongestion();
  const auto& ginfo = session->gridInfo();
  cache_exact_egr_congestion(st, cview, ginfo, egr_summary.routed_nets);

  const auto& gr_rc = cache.gr_rc;
  const int32_t nl = static_cast<int32_t>(gr_rc.layer_names.size());
  const double dbu = std::max(1.0, static_cast<double>(spec.micron_dbu));

  // Default H/V layer RC fallback (bottom active H and V layers)
  double def_rx = placedb.r_unit, def_cx = placedb.c_unit;
  double def_ry = placedb.r_unit, def_cy = placedb.c_unit;
  for (int32_t l = cache.bot_active_layer; l <= cache.top_active_layer; ++l) {
    if (cache.layout_spec.layers[static_cast<size_t>(l)].horizontal) {
      def_rx = gr_rc.resistance_per_um[static_cast<size_t>(l)];
      def_cx = gr_rc.capacitance_per_um[static_cast<size_t>(l)];
      break;
    }
  }
  for (int32_t l = cache.bot_active_layer; l <= cache.top_active_layer; ++l) {
    if (!cache.layout_spec.layers[static_cast<size_t>(l)].horizontal) {
      def_ry = gr_rc.resistance_per_um[static_cast<size_t>(l)];
      def_cy = gr_rc.capacitance_per_um[static_cast<size_t>(l)];
      break;
    }
  }

  // 3. Simultaneously pack XplaceTimingRoutePack (for exact 3D teacher RCValues) and
  //    SteinerSegmentRcCalibration (for per-segment CoalescedSteiner coefficients).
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
        std::max(50.0, 0.005 * static_cast<double>(std::max<int32_t>(0, egr_summary.routed_nets)));
    cal.egr_congestion_ratio = cview.total_overflow_tracks / ovf_thresh;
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

  // Map full layer index -> cview.layers index for congestion-coupled capacitance scaling
  std::vector<int32_t> layer_to_cview_idx(static_cast<size_t>(std::max<int32_t>(nl, 0)), -1);
  for (size_t ci = 0; ci < cview.layers.size(); ++ci) {
    const int32_t fl = cview.layers[ci].full_layer_idx;
    if (fl >= 0 && fl < nl) layer_to_cview_idx[static_cast<size_t>(fl)] = static_cast<int32_t>(ci);
  }
  const bool has_cong_grid = (ginfo.x_edges.size() >= 2 && ginfo.y_edges.size() >= 2);
  // Feed live ExactEgr 3D edge utilization directly into CapTable3DModel when loaded,
  // bypassing the legacy LEF congestion_cap_mult heuristic to guarantee zero double-counting.
  const bool use_captbl_m3 = !cache.inputs.gr_setup_use_lef_rc && cache.captbl_model.isLoaded() &&
                             has_cong_grid && cview.nx > 0 && cview.ny > 0 && nl > 0;
  if (use_captbl_m3) {
    parasitics::Grid3DUtil ugrid;
    ugrid.num_layers = nl;
    ugrid.nx = cview.nx;
    ugrid.ny = cview.ny;
    ugrid.x_edges_dbu = ginfo.x_edges;
    ugrid.y_edges_dbu = ginfo.y_edges;
    const size_t plane = static_cast<size_t>(cview.ny) * static_cast<size_t>(cview.nx);
    ugrid.util.assign(static_cast<size_t>(nl) * plane, 0.0f);
    for (int32_t fl = 0; fl < nl; ++fl) {
      const int32_t ci = layer_to_cview_idx[static_cast<size_t>(fl)];
      if (ci < 0) continue;
      const auto& lv = cview.layers[static_cast<size_t>(ci)];
      if (lv.dim_x <= 0 || lv.dim_y <= 0 || lv.util.empty()) continue;
      float* dst = ugrid.util.data() + static_cast<size_t>(fl) * plane;
      for (int32_t gy = 0; gy < cview.ny; ++gy) {
        for (int32_t gx = 0; gx < cview.nx; ++gx) {
          if (lv.horizontal) {
            // H edges live between gx and gx+1 (dim_x == nx - 1): average incident left/right edges.
            const int32_t ey = std::clamp(gy, 0, lv.dim_y - 1);
            float sum = 0.0f;
            int cnt = 0;
            if (gx - 1 >= 0 && gx - 1 < lv.dim_x) {
              sum += lv.util[static_cast<size_t>(ey) * static_cast<size_t>(lv.dim_x) +
                             static_cast<size_t>(gx - 1)];
              ++cnt;
            }
            if (gx < lv.dim_x) {
              sum += lv.util[static_cast<size_t>(ey) * static_cast<size_t>(lv.dim_x) +
                             static_cast<size_t>(gx)];
              ++cnt;
            }
            dst[static_cast<size_t>(gy) * static_cast<size_t>(cview.nx) + static_cast<size_t>(gx)] =
                (cnt > 0) ? (sum / static_cast<float>(cnt)) : 0.0f;
          } else {
            // V edges live between gy and gy+1 (dim_y == ny - 1): average incident bot/top edges.
            const int32_t ex = std::clamp(gx, 0, lv.dim_x - 1);
            float sum = 0.0f;
            int cnt = 0;
            if (gy - 1 >= 0 && gy - 1 < lv.dim_y) {
              sum += lv.util[static_cast<size_t>(gy - 1) * static_cast<size_t>(lv.dim_x) +
                             static_cast<size_t>(ex)];
              ++cnt;
            }
            if (gy < lv.dim_y) {
              sum += lv.util[static_cast<size_t>(gy) * static_cast<size_t>(lv.dim_x) +
                             static_cast<size_t>(ex)];
              ++cnt;
            }
            dst[static_cast<size_t>(gy) * static_cast<size_t>(cview.nx) + static_cast<size_t>(gx)] =
                (cnt > 0) ? (sum / static_cast<float>(cnt)) : 0.0f;
          }
        }
      }
    }
    cache.captbl_model.updateUtilizationGrid(ugrid);
  }
  auto congestion_cap_mult = [&](int32_t full_layer, int32_t mx_dbu, int32_t my_dbu) -> double {
    if (cache.inputs.gr_setup_use_lef_rc || !has_cong_grid || full_layer < 0 || full_layer >= nl) return 1.0;
    const int32_t ci = layer_to_cview_idx[static_cast<size_t>(full_layer)];
    if (ci < 0) return 1.0;
    const auto& lv = cview.layers[static_cast<size_t>(ci)];
    if (lv.dim_x <= 0 || lv.dim_y <= 0 || lv.util.empty()) return 1.0;
    const int32_t gx_e = std::clamp<int32_t>(coord_to_gcell(ginfo.x_edges, mx_dbu), 0, lv.dim_x - 1);
    const int32_t gy_e = std::clamp<int32_t>(coord_to_gcell(ginfo.y_edges, my_dbu), 0, lv.dim_y - 1);
    const float u = lv.util[static_cast<size_t>(gy_e) * static_cast<size_t>(lv.dim_x) + static_cast<size_t>(gx_e)];
    if (u <= 0.80f) return 1.0;
    return 1.0 + std::min(0.45, 0.35 * (static_cast<double>(u) - 0.80));
  };

  const int32_t num_egr_nets = static_cast<int32_t>(spec.nets.size());
  for (int32_t eid = 0; eid < num_egr_nets; ++eid) {
    const int32_t nid = egr_to_pnet[static_cast<size_t>(eid)];
    const auto view = session->getNetRoute(eid);
    if (view.status != irt::ExactEgrNetStatus::kRouted || view.num_vertices <= 0 ||
        view.vertices == nullptr || view.pins.size() != egr_net_pids[static_cast<size_t>(eid)].size()) {
      continue;
    }

    // Validate all pin attachments & edges before committing net to pack
    bool valid_net = true;
    int drv_seen = 0;
    for (const auto& vp : view.pins) {
      if (vp.vertex_idx < 0 || vp.vertex_idx >= view.num_vertices ||
          vp.physical_layer < 0 || vp.physical_layer >= nl) {
        valid_net = false;
        break;
      }
      const int32_t acc_l = static_cast<int32_t>(view.vertices[vp.vertex_idx].layer);
      if (acc_l < 0 || acc_l >= nl) { valid_net = false; break; }
      if (vp.is_driver) ++drv_seen;
    }
    if (!valid_net || drv_seen != 1) continue;

    // Collect valid edges & segment RC stats
    std::vector<std::tuple<int32_t, int32_t, int32_t>> good_edges;
    good_edges.reserve(static_cast<size_t>(std::max(0, view.num_edges)));
    double sum_lx = 0.0, sum_rx = 0.0, sum_cx = 0.0;
    double sum_ly = 0.0, sum_ry = 0.0, sum_cy = 0.0;
    auto& nsegs = per_net_segs[static_cast<size_t>(nid)];

    for (int32_t i = 0; i < view.num_edges; ++i) {
      const auto& ed = view.edges[i];
      if (ed.from < 0 || ed.from >= view.num_vertices ||
          ed.to < 0 || ed.to >= view.num_vertices || ed.from == ed.to) {
        continue;
      }
      const auto& a = view.vertices[ed.from];
      const auto& b = view.vertices[ed.to];
      if (ed.kind == 0) {
        if (a.layer != b.layer || a.layer < 0 || a.layer >= nl) continue;
        const int32_t dx = std::abs(a.x_dbu - b.x_dbu);
        const int32_t dy = std::abs(a.y_dbu - b.y_dbu);
        if ((dx > 0 && dy > 0) || (dx == 0 && dy == 0)) continue;
        good_edges.emplace_back(ed.from, ed.to, 0);
        const double len_um = static_cast<double>(dx + dy) / dbu;
        const double rl = gr_rc.resistance_per_um[static_cast<size_t>(a.layer)];
        const double cl_base = gr_rc.capacitance_per_um[static_cast<size_t>(a.layer)];
        const double candidate_c =
            use_captbl_m3
                ? ((cache.captbl_model.segmentCapF(static_cast<int32_t>(a.layer), a.x_dbu, a.y_dbu,
                                                   b.x_dbu, b.y_dbu, dbu, /*is_clock=*/false) *
                    1e12) /
                   std::max(len_um, 1e-9))
                : (cl_base * congestion_cap_mult(
                                 static_cast<int32_t>(a.layer),
                                 static_cast<int32_t>((static_cast<int64_t>(a.x_dbu) + b.x_dbu) / 2),
                                 static_cast<int32_t>((static_cast<int64_t>(a.y_dbu) + b.y_dbu) / 2)));
        const double cl = std::isfinite(candidate_c) && candidate_c > 0.0 ? candidate_c : cl_base;
        if (use_captbl_m3) {
          cal.min_c_bound = std::min(cal.min_c_bound, cl);
          cal.max_c_bound = std::max(cal.max_c_bound, cl);
        }
        if (dx > 0) {
          sum_lx += len_um; sum_rx += rl * len_um; sum_cx += cl * len_um;
          nsegs.push_back({a.x_dbu, a.y_dbu, b.x_dbu, b.y_dbu, 1,
                           static_cast<float>(rl), static_cast<float>(cl)});
        } else {
          sum_ly += len_um; sum_ry += rl * len_um; sum_cy += cl * len_um;
          nsegs.push_back({a.x_dbu, a.y_dbu, b.x_dbu, b.y_dbu, 0,
                           static_cast<float>(rl), static_cast<float>(cl)});
        }
      } else if (ed.kind == 1) {
        if (a.x_dbu != b.x_dbu || a.y_dbu != b.y_dbu || std::abs(int(a.layer) - int(b.layer)) != 1) {
          continue;
        }
        good_edges.emplace_back(ed.from, ed.to, 1);
      }
    }

    const int32_t pack_nid = static_cast<int32_t>(pack.net_names.size());
    const int32_t v_base = static_cast<int32_t>(pack.vertex_net.size());
    if (good_edges.empty() && view.num_vertices > 1) {
      // Check coincident single-gcell invariant required by prepare_gr_snapshot status==1
      bool same_xy = true;
      for (int32_t vi = 1; vi < view.num_vertices; ++vi) {
        if (view.vertices[vi].x_dbu != view.vertices[0].x_dbu ||
            view.vertices[vi].y_dbu != view.vertices[0].y_dbu) {
          same_xy = false;
          break;
        }
      }
      if (!same_xy) { nsegs.clear(); continue; }
    }

    pack.net_names.push_back(placedb.net_names[static_cast<size_t>(nid)]);
    pack.net_status.push_back(good_edges.empty() ? 1 : 0);
    for (int32_t vi = 0; vi < view.num_vertices; ++vi) {
      const auto& v = view.vertices[vi];
      pack.vertex_net.push_back(pack_nid);
      pack.vertex_layer.push_back(static_cast<int32_t>(v.layer));
      pack.vertex_x_dbu.push_back(v.x_dbu);
      pack.vertex_y_dbu.push_back(v.y_dbu);
    }
    pack.net_vertex_start.push_back(static_cast<int32_t>(pack.vertex_net.size()));

    for (const auto& [u, v, k] : good_edges) {
      pack.edge_from.push_back(v_base + u);
      pack.edge_to.push_back(v_base + v);
      pack.edge_kind.push_back(k);
    }
    pack.net_edge_start.push_back(static_cast<int32_t>(pack.edge_from.size()));

    for (const auto& vp : view.pins) {
      pack.pin_names.push_back(vp.name);
      pack.pin_net.push_back(pack_nid);
      pack.pin_vertex.push_back(v_base + vp.vertex_idx);
      pack.pin_is_driver.push_back(vp.is_driver ? 1 : 0);
      pack.pin_access_layer.push_back(static_cast<int32_t>(view.vertices[vp.vertex_idx].layer));
      pack.pin_physical_layer.push_back(static_cast<int32_t>(vp.physical_layer));
      pack.pin_x_dbu.push_back(vp.x_dbu);
      pack.pin_y_dbu.push_back(vp.y_dbu);
    }
    mapping.eligible_nets[static_cast<size_t>(nid)] = 1;

    // Record segment RC calibration stats for this placement net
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

  // Flatten per-net routed 3D segments into compact CSR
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

  // 4. Evaluate exact 3D teacher RCValues via GRParasitics and merge onto fallback_teacher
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
    std::clog << "[StarTdp-ExactEGR] GRParasitics merge failed, falling back to Steiner: "
              << ex.what() << '\n';
    return ExactEgrStarTdpCalibration{};
  }

  out.active = true;
  out.routed_nets = routed_cnt;
  out.overflow_tracks = session->totalOverflowTracks();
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
