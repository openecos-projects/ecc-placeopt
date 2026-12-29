#include <ecc_placeopt/runtime_profile.h>
// Port of ops/gpugr/gpugr.py (GPUGR.__init__/forward/_select_inflation_overflow/
// _resample_xy_map :11-157), ops/routability/gpugr_context.py
// (compute_route_grid_like_xplace, sync_route_grid_to_autodmp,
// extract_movable_lpos, write_back_movable_lpos :10-120), the Python part of
// ops/gpugr/xplace_backend.py XplaceGPUGR.run_gpugr (:767-1395: input
// resolution, temporary DEF export, metrics dict) and
// ops/gpugr/result_maps.summarize_congestion_tensor.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/ops/gpugr/gpugr.h>
#include <ecc_placeopt/ops/native_gpugr/native_gpugr.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>
#include <ecc_placeopt/resource_paths.h>

#include "PlaceoptSession.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>

namespace ecc_placeopt::ops {

namespace fs = std::filesystem;

namespace {

torch::Tensor select_inflation_overflow(const CongestionMaps& maps, CongestionMode mode) {
  switch (mode) {
    case CongestionMode::Union:
      return maps.cg_map_union_overflow;
    case CongestionMode::MaxHv:
      return torch::maximum(maps.cg_map_h_overflow, maps.cg_map_v_overflow);
    case CongestionMode::MaxHvEffective:
      return torch::maximum(maps.cg_map_h_effective_overflow, maps.cg_map_v_effective_overflow);
    case CongestionMode::Layer3dShorts:
    case CongestionMode::Layer3dMax:
    case CongestionMode::ActiveDirShorts:
      return maps.cg_map_union_overflow;
  }
  throw std::invalid_argument("unsupported congestion mode");
}

torch::Tensor select_native_inflation_overflow(const native_gpugr::NativeRoutingMaps& maps, CongestionMode mode) {
  switch (mode) {
    case CongestionMode::Union:
      return maps.cg_map_union_overflow;
    case CongestionMode::MaxHv:
      return torch::maximum(maps.cg_map_h_overflow, maps.cg_map_v_overflow);
    case CongestionMode::MaxHvEffective:
      return torch::maximum(maps.cg_map_h_effective_overflow, maps.cg_map_v_effective_overflow);
    case CongestionMode::Layer3dShorts:
      return maps.cg_map_layer_3d_shorts_overflow;
    case CongestionMode::Layer3dMax:
      return maps.cg_map_layer_3d_max_overflow;
    case CongestionMode::ActiveDirShorts:
      return maps.cg_map_active_dir_shorts_overflow;
  }
  throw std::invalid_argument("unsupported congestion mode");
}

/// _resample_xy_map: bilinear, align_corners=False, over the (y, x) image
torch::Tensor resample_xy_map(const torch::Tensor& map_xy, int64_t target_x, int64_t target_y) {
  if (map_xy.size(0) == target_x && map_xy.size(1) == target_y) return map_xy.contiguous();
  auto image_yx = map_xy.t().unsqueeze(0).unsqueeze(0);
  image_yx = torch::nn::functional::interpolate(image_yx, torch::nn::functional::InterpolateFuncOptions()
                                                              .size(std::vector<int64_t>{target_y, target_x})
                                                              .mode(torch::kBilinear)
                                                              .align_corners(false));
  return image_yx.squeeze(0).squeeze(0).t().contiguous();
}

/// XplaceGPUGR._resolve_lefs: cfg.io.lef_input, resolved and deduplicated
std::vector<std::string> resolve_lefs(const PlaceOptConfig& cfg) {
  std::vector<std::string> lefs;
  for (const auto& text : cfg.io.lef_input) {
    if (text.empty()) continue;
    const auto resolved = fs::weakly_canonical(fs::absolute(text)).string();
    if (std::find(lefs.begin(), lefs.end(), resolved) == lefs.end()) lefs.push_back(resolved);
  }
  if (lefs.empty()) throw std::runtime_error("gpugr requires params.lef_input");
  for (const auto& lef : lefs) {
    if (!fs::exists(lef)) throw std::runtime_error("LEF not found: " + lef);
  }
  return lefs;
}

/// normalize_gpugr_backend + resolve_gpugr_backend for a CPU-only build
std::string resolve_backend(const PlaceOptConfig& cfg) {
  switch (cfg.routability.gpugr_backend) {
    case GpuGrBackend::Auto:
      std::clog << "WARNING: gpugr backend=auto resolved to cpu_pr_mt because the gpugr extension was built without CUDA\n";
      return "cpu_pr_mt";
    case GpuGrBackend::Cuda:
      throw std::runtime_error("gpugr backend=cuda requested, but CUDA support is unavailable");
    case GpuGrBackend::CpuPr:
    case GpuGrBackend::CpuPrMt:
    case GpuGrBackend::CpuPrMaze:
      return to_string(cfg.routability.gpugr_backend);
  }
  return "cpu_pr_mt";
}

/// Xplace's FLUTE tables (XplaceGPUGR._resolve_flute_lut_paths), vendored
/// with thirdparty/xplace.
std::pair<std::string, std::string> flute_lut_paths() {
  const fs::path root = xplace_flute_lut_dir();
  return {(root / "POWV9.dat").string(), (root / "POST9.dat").string()};
}

}  // namespace

std::vector<std::string> collect_gpugr_clock_net_names(const MacroPlaceDB& placedb) {
  std::set<int64_t> ids;
  if (placedb.num_nets() > 0) {
    for (int32_t net : placedb.clock_net_ids()) {
      if (net >= 0 && static_cast<std::size_t>(net) < placedb.net_names.size()) {
        ids.insert(static_cast<int64_t>(net));
      }
    }
  } else {
    if (!placedb.clock_net_names.empty()) {
      const std::set<std::string> names(placedb.clock_net_names.begin(), placedb.clock_net_names.end());
      for (std::size_t i = 0; i < placedb.net_names.size(); ++i) {
        if (names.count(placedb.net_names[i])) ids.insert(static_cast<int64_t>(i));
      }
    }
    if (placedb.timing) {
      for (int32_t pin : placedb.timing->clock_pins.data) {
        if (pin >= 0 && static_cast<std::size_t>(pin) < placedb.pin2net_map.size()) {
          const int32_t net = placedb.pin2net_map[static_cast<std::size_t>(pin)];
          if (net >= 0 && static_cast<std::size_t>(net) < placedb.net_names.size()) {
            ids.insert(static_cast<int64_t>(net));
          }
        }
      }
    }
  }
  std::vector<std::string> out;
  out.reserve(ids.size());
  for (int64_t id : ids) out.push_back(placedb.net_names[static_cast<std::size_t>(id)]);
  return out;
}

std::pair<int32_t, int32_t> compute_route_grid_like_xplace(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  const int64_t configured_x = cfg.routability.route_num_bins_x;
  const int64_t configured_y = cfg.routability.route_num_bins_y;
  if (!cfg.geometry.auto_adjust_bins && configured_x > 0 && configured_y > 0) {
    std::clog << "Use explicit gpugr route grid: route_num_bins=" << configured_x << "x" << configured_y
              << " (auto_adjust_bins=0)\n";
    return {static_cast<int32_t>(configured_x), static_cast<int32_t>(configured_y)};
  }
  int64_t place_num_bins_y = placedb.num_bins_y;
  if (place_num_bins_y <= 0) place_num_bins_y = 512;
  const double die_w = placedb.xh - placedb.xl;
  const double die_h = placedb.yh - placedb.yl;
  if (die_w <= 0 || die_h <= 0) {
    std::clog << "WARNING: Invalid die size for gpugr grid computation; fallback to a square grid\n";
    return {static_cast<int32_t>(place_num_bins_y), static_cast<int32_t>(place_num_bins_y)};
  }
  const int64_t route_size = std::min<int64_t>(512, place_num_bins_y);
  const double die_ratio = die_w / die_h;
  int64_t route_x = die_ratio <= 1.0 ? route_size : static_cast<int64_t>(std::nearbyint(route_size * die_ratio));
  int64_t route_y = die_ratio >= 1.0 ? route_size : static_cast<int64_t>(std::nearbyint(route_size / die_ratio));
  route_x = std::max<int64_t>(1, route_x);
  route_y = std::max<int64_t>(1, route_y);
  std::clog << "Compute gpugr grid with Xplace rule: place_bins_y=" << place_num_bins_y << " die_ratio=" << die_ratio
            << " -> route_xsize=" << route_x << " route_ysize=" << route_y << "\n";
  return {static_cast<int32_t>(route_x), static_cast<int32_t>(route_y)};
}

bool sync_route_grid_to_autodmp(PlaceOptConfig& cfg, MacroPlaceDB& placedb) {
  const auto [route_x, route_y] = compute_route_grid_like_xplace(cfg, placedb);
  const bool changed = placedb.num_routing_grids_x != route_x || placedb.num_routing_grids_y != route_y;
  std::clog << "Sync AutoDMP routing grid to gpugr grid: route_num_bins (" << placedb.num_routing_grids_x << ", "
            << placedb.num_routing_grids_y << ") -> (" << route_x << ", " << route_y << ")\n";
  cfg.routability.route_num_bins_x = route_x;
  cfg.routability.route_num_bins_y = route_y;
  placedb.num_routing_grids_x = route_x;
  placedb.num_routing_grids_y = route_y;
  if (!changed) std::clog << "AutoDMP routing grid already matches the gpugr grid. Skip rebuilding related ops.\n";
  return changed;
}

void write_back_movable_lpos(const torch::Tensor& pos, const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  const int64_t nm = placedb.num_movable_nodes();
  const int64_t num_nodes = placedb.num_nodes();
  auto p = pos.detach().cpu().contiguous();
  const float* data = p.data_ptr<float>();
  const double left_pad = left_cell_padding_offset(cfg);
  const float unscale = static_cast<float>(1.0 / cfg.geometry.scale_factor);
  const float sx = static_cast<float>(cfg.geometry.shift_factor[0]);
  const float sy = static_cast<float>(cfg.geometry.shift_factor[1]);
  std::vector<float> x(nm), y(nm);
  torch::Tensor dx, dy;
  if (placedb.cooptimization_geometry) {
    const auto& g = *placedb.cooptimization_geometry;
    dx = ((g.geom.node_size_x.slice(0, 0, nm) - g.geom.original_node_size_x.slice(0, 0, nm)) * 0.5).detach().cpu().contiguous();
    dy = ((g.geom.node_size_y.slice(0, 0, nm) - g.geom.original_node_size_y.slice(0, 0, nm)) * 0.5).detach().cpu().contiguous();
  }
  for (int64_t i = 0; i < nm; ++i) {
    float xi = data[i];
    float yi = data[num_nodes + i];
    if (dx.defined()) {
      xi += dx.data_ptr<float>()[i];
      yi += dy.data_ptr<float>()[i];
    }
    if (left_pad > 0.0) xi += static_cast<float>(left_pad);
    x[i] = xi * unscale + sx;
    y[i] = yi * unscale + sy;
  }
  ecc_placeopt_native::writePlacementBack(x, y);
}

std::map<std::string, double> summarize_congestion_tensor(const torch::Tensor& tensor, double overflow_threshold) {
  auto flat = tensor.detach().reshape(-1).to(torch::kFloat32);
  if (flat.numel() <= 0) return {{"max", 0.0}, {"mean", 0.0}, {"top1pct_mean", 0.0}, {"overflow_bin_ratio", 0.0}};
  const int64_t topk = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(flat.numel() * 0.01)));
  auto top_vals = std::get<0>(torch::topk(flat, topk));
  return {{"max", flat.max().item<double>()},
          {"mean", flat.mean().item<double>()},
          {"top1pct_mean", top_vals.mean().item<double>()},
          {"overflow_bin_ratio", (flat > overflow_threshold).to(torch::kFloat32).mean().item<double>()}};
}

GPUGR::GPUGR(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, std::shared_ptr<PinPos> pin_pos_op)
    : cfg_(cfg), placedb_(placedb), pin_pos_op_(std::move(pin_pos_op)) {}

torch::Tensor GPUGR::forward(const torch::Tensor& pos) {
  ECC_PLACEOPT_PROFILE_SCOPE("routability.gpugr");
  const int64_t route_x = placedb_.num_routing_grids_x;
  const int64_t route_y = placedb_.num_routing_grids_y;
  if (route_x <= 0 || route_y <= 0) {
    throw std::runtime_error("Invalid gpugr routing grid. Sync AutoDMP route_num_bins_x/y before calling the gpugr congestion map op.");
  }

  if (cfg_.routability.fast_egr_area_adjust_flag) {
    if (!pin_pos_op_) {
      throw std::runtime_error("FastEGR area adjustment requires pin_pos_op on GPUGR operator");
    }
    return forward_fast_egr_area_adjust(cfg_, placedb_, *pin_pos_op_, pos, last_metrics);
  }

  if (cfg_.routability.native_gpugr_flag) {
    if (!placedb_.native_gpugr || placedb_.native_gpugr->device() != pos.device()) {
      placedb_.native_gpugr = std::make_shared<native_gpugr::NativeGPUGR>(cfg_, placedb_, pos.device());
    } else {
      placedb_.native_gpugr->update_config(cfg_);
    }
    auto res = placedb_.native_gpugr->run_gear2_lz_maze(
        pos, static_cast<int32_t>(route_x), static_cast<int32_t>(route_y),
        torch::Tensor(), cfg_.routability.gpugr_area_adjust_skip_m1_route);
    last_metrics = res.metrics;
    last_metrics["route_xsize"] = static_cast<double>(route_x);
    last_metrics["route_ysize"] = static_cast<double>(route_y);

    const auto mode = cfg_.routability.gpugr_area_adjust_congestion_mode;
    auto overflow_xy = select_native_inflation_overflow(res.maps, mode).detach().to(pos.device(), pos.scalar_type());
    overflow_xy = resample_xy_map(overflow_xy, route_x, route_y);
    auto route_utilization_map = (overflow_xy + 1.0).contiguous();
    const bool effective = mode == CongestionMode::MaxHvEffective;
    const std::string h = effective ? "cg_map_h_effective_raw" : "cg_map_h_raw";
    const std::string v = effective ? "cg_map_v_effective_raw" : "cg_map_v_raw";
    std::clog << "native_gpugr (" << (pos.is_cuda() ? "cuda" : "cpu")
              << ") congestion map for inflation: signal=" << to_string(mode)
              << " grid=" << route_x << "x" << route_y
              << " ovfl_max=" << overflow_xy.max().item<double>()
              << " ovfl_mean=" << overflow_xy.mean().item<double>()
              << " CHmax/top1/bin=" << last_metrics[h + "_max"] * 100 << "%/"
              << last_metrics[h + "_top1pct_mean"] * 100 << "%/"
              << last_metrics[h + "_overflow_bin_ratio"] * 100 << "% CVmax/top1/bin="
              << last_metrics[v + "_max"] * 100 << "%/"
              << last_metrics[v + "_top1pct_mean"] * 100 << "%/"
              << last_metrics[v + "_overflow_bin_ratio"] * 100
              << "% #OvflNets=" << res.num_overflow_nets
              << " EstShorts=" << res.gr_est_shorts
              << " time=" << last_metrics["elapsed_sec"] << "s\n";
    return route_utilization_map;
  }

  write_back_movable_lpos(pos, cfg_, placedb_);

  if (cfg_.routability.gpugr_area_adjust_save_artifacts) {
    throw std::runtime_error("ecc-placeopt: gpugr_area_adjust_save_artifacts is not migrated yet");
  }
  XplaceRouteRequest request;
  request.lefs = resolve_lefs(cfg_);
  std::tie(request.powv_path, request.post_path) = flute_lut_paths();
  request.threads = cfg_.device.num_threads;
  request.route_xsize = static_cast<int>(route_x);
  request.route_ysize = static_cast<int>(route_y);
  request.rrr_iters = cfg_.routability.gpugr_area_adjust_rrr_iters;
  request.backend = resolve_backend(cfg_);
  request.bottom_routing_layer = cfg_.routability.gpugr_bottom_routing_layer;
  request.top_routing_layer = cfg_.routability.gpugr_top_routing_layer;
  request.clock_net_names = collect_gpugr_clock_net_names(placedb_);
  request.log_level = cfg_.routability.gpugr_area_adjust_cpp_log_level;
  request.verbose_parser_log = cfg_.routability.gpugr_area_adjust_verbose_parser_log;

  XplaceRouteResult result;
  if (!cfg_.routability.gpugr_area_adjust_keep_temp_def) {
    result = parser_cache_.sync_from_idb_and_route(request, cfg_.routability.gpugr_area_adjust_skip_m1_route);
  } else {
    const std::string& design_name = cfg_.io.base_design_name;
    const fs::path result_dir = fs::absolute(cfg_.io.result_dir) / "gpugr_area_adjust";
    fs::create_directories(result_dir);
    std::string temp_template = (result_dir / "gpugr_XXXXXX").string();
    if (mkdtemp(temp_template.data()) == nullptr) throw std::runtime_error("cannot create a temporary directory in " + result_dir.string());
    const fs::path temp_dir = temp_template;
    const fs::path def_path = temp_dir / (design_name + "_gpugr.def");
    if (!ecc_placeopt_native::saveDef(def_path) || !fs::exists(def_path) || fs::file_size(def_path) == 0) {
      throw std::runtime_error("Failed to export DEF from current native DB: " + def_path.string());
    }
    request.def_path = def_path.string();
    result = run_xplace_gpugr(request, cfg_.routability.gpugr_area_adjust_skip_m1_route);
  }

  last_metrics = {{"num_overflow_nets", static_cast<double>(result.num_ovfl_nets)},
                  {"gr_wirelength", result.gr_wirelength},
                  {"gr_num_vias", result.gr_num_vias},
                  {"gr_vias", result.gr_num_vias},
                  {"gr_est_shorts", result.gr_est_shorts},
                  {"parser_threads", static_cast<double>(request.threads)},
                  {"route_xsize", static_cast<double>(route_x)},
                  {"route_ysize", static_cast<double>(route_y)},
                  {"rrr_iters", static_cast<double>(request.rrr_iters)}};
  struct SummaryPlane { const char* name; const torch::Tensor* tensor; double threshold; };
  for (const auto& plane : {
           SummaryPlane{"cg_map_h_raw", &result.maps.cg_map_h_raw, 1.0},
           SummaryPlane{"cg_map_v_raw", &result.maps.cg_map_v_raw, 1.0},
           SummaryPlane{"cg_map_union_raw", &result.maps.cg_map_union_raw, 1.0},
           SummaryPlane{"cg_map_h_overflow", &result.maps.cg_map_h_overflow, 0.0},
           SummaryPlane{"cg_map_v_overflow", &result.maps.cg_map_v_overflow, 0.0},
           SummaryPlane{"cg_map_union_overflow", &result.maps.cg_map_union_overflow, 0.0},
           SummaryPlane{"cg_map_h_effective_raw", &result.maps.cg_map_h_effective_raw, 1.0},
           SummaryPlane{"cg_map_v_effective_raw", &result.maps.cg_map_v_effective_raw, 1.0},
           SummaryPlane{"cg_map_h_effective_overflow", &result.maps.cg_map_h_effective_overflow, 0.0},
           SummaryPlane{"cg_map_v_effective_overflow", &result.maps.cg_map_v_effective_overflow, 0.0}}) {
    for (const auto& [key, value] : summarize_congestion_tensor(*plane.tensor, plane.threshold)) {
      last_metrics[std::string(plane.name) + "_" + key] = value;
    }
  }

  const auto mode = cfg_.routability.gpugr_area_adjust_congestion_mode;
  auto overflow_xy = select_inflation_overflow(result.maps, mode).detach().to(pos.device(), pos.scalar_type());
  overflow_xy = resample_xy_map(overflow_xy, route_x, route_y);
  auto route_utilization_map = (overflow_xy + 1.0).contiguous();
  const bool effective = mode == CongestionMode::MaxHvEffective;
  const std::string h = effective ? "cg_map_h_effective_raw" : "cg_map_h_raw";
  const std::string v = effective ? "cg_map_v_effective_raw" : "cg_map_v_raw";
  std::clog << "gpugr congestion map for inflation: signal=" << to_string(mode) << " grid=" << route_x << "x" << route_y
            << " ovfl_max=" << overflow_xy.max().item<double>() << " ovfl_mean=" << overflow_xy.mean().item<double>()
            << " CHmax/top1/bin=" << last_metrics[h + "_max"] * 100 << "%/" << last_metrics[h + "_top1pct_mean"] * 100 << "%/"
            << last_metrics[h + "_overflow_bin_ratio"] * 100 << "% CVmax/top1/bin=" << last_metrics[v + "_max"] * 100 << "%/"
            << last_metrics[v + "_top1pct_mean"] * 100 << "%/" << last_metrics[v + "_overflow_bin_ratio"] * 100
            << "% #OvflNets=" << result.num_ovfl_nets << " EstShorts=" << result.gr_est_shorts << "\n";
  return route_utilization_map;
}

}  // namespace ecc_placeopt::ops
