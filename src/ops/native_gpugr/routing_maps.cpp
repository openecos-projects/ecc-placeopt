/// @file routing_maps.cpp
/// @brief Pure-C++ in-memory 3D static routing map & track-grid builder reading
///        live iDB layout/design headers (C++20), with fallback to MacroPlaceDB
///        unit capacities for offline unit tests. Zero disk LEF/DEF parsing.

#include <ecc_placeopt/ops/native_gpugr/routing_maps.h>

#include "IdbBlockages.h"
#include "IdbCellMaster.h"
#include "IdbDesign.h"
#include "IdbDie.h"
#include "IdbEnum.h"
#include "IdbGCellGrid.h"
#include "IdbInstance.h"
#include "IdbLayer.h"
#include "IdbLayerShape.h"
#include "IdbLayout.h"
#include "IdbObs.h"
#include "IdbPins.h"
#include "IdbSpecialNet.h"
#include "IdbSpecialWire.h"
#include "IdbTerm.h"
#include "IdbTrackGrid.h"
#include "IdbUnits.h"
#include "IdbViaMaster.h"
#include "IdbVias.h"
#include "idm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ecc_placeopt::ops::native_gpugr {

namespace {

struct RectI {
  int32_t lx;
  int32_t ly;
  int32_t hx;
  int32_t hy;
};

struct LayerMeta {
  std::string name;
  bool is_h = true;
  int32_t pitch_dbu = 200;
  int32_t width_dbu = 100;
  int32_t sp_dbu = 100;
  int32_t eol_sp_dbu = 100;
  int32_t eol_w_dbu = 0;
  std::vector<int32_t> prl_widths_dbu;
  std::vector<std::vector<int32_t>> prl_table_dbu;
};

struct ViaRuleMeta {
  int32_t bot_l = -1;
  int32_t bot_dx = 0;
  int32_t bot_dy = 0;
  int32_t top_l = -1;
  int32_t top_dx = 0;
  int32_t top_dy = 0;
  std::vector<std::pair<int32_t, RectI>> fixed_rects;
};

std::string normalize_inst_name(std::string name) {
  name.erase(std::remove(name.begin(), name.end(), '\\'), name.end());
  name.erase(std::remove(name.begin(), name.end(), ' '), name.end());
  return name;
}

RectI transform_obs_rect(int32_t rx1, int32_t ry1, int32_t rx2, int32_t ry2,
                         int32_t mw, int32_t mh, idb::IdbOrient o) {
  switch (o) {
    case idb::IdbOrient::kS_R180:
      return {mw - rx2, mh - ry2, mw - rx1, mh - ry1};
    case idb::IdbOrient::kFN_MY:
      return {mw - rx2, ry1, mw - rx1, ry2};
    case idb::IdbOrient::kFS_MX:
      return {rx1, mh - ry2, rx2, mh - ry1};
    case idb::IdbOrient::kW_R90:
      return {mh - ry2, rx1, mh - ry1, rx2};
    case idb::IdbOrient::kE_R270:
      return {ry1, mw - rx2, ry2, mw - rx1};
    case idb::IdbOrient::kFW_MX90:
      return {ry1, rx1, ry2, rx2};
    case idb::IdbOrient::kFE_MY90:
      return {mh - ry2, mw - rx2, mh - ry1, mw - rx1};
    case idb::IdbOrient::kN_R0:
    default:
      return {rx1, ry1, rx2, ry2};
  }
}

RectI orient_offset_rect(idb::IdbOrient o, int32_t lx, int32_t ly, int32_t hx, int32_t hy) {
  int32_t x1 = lx, y1 = ly, x2 = hx, y2 = hy;
  switch (o) {
    case idb::IdbOrient::kW_R90:
      x1 = -hy; y1 = lx; x2 = -ly; y2 = hx; break;
    case idb::IdbOrient::kS_R180:
      x1 = -hx; y1 = -hy; x2 = -lx; y2 = -ly; break;
    case idb::IdbOrient::kE_R270:
      x1 = ly; y1 = -hx; x2 = hy; y2 = -lx; break;
    case idb::IdbOrient::kFN_MY:
      x1 = -hx; y1 = ly; x2 = -lx; y2 = hy; break;
    case idb::IdbOrient::kFW_MX90:
      x1 = ly; y1 = lx; x2 = hy; y2 = hx; break;
    case idb::IdbOrient::kFS_MX:
      x1 = lx; y1 = -hy; x2 = hx; y2 = -ly; break;
    case idb::IdbOrient::kFE_MY90:
      x1 = -hy; y1 = -hx; x2 = -ly; y2 = -lx; break;
    case idb::IdbOrient::kN_R0:
    default:
      break;
  }
  return {std::min(x1, x2), std::min(y1, y2), std::max(x1, x2), std::max(y1, y2)};
}

std::pair<int32_t, int32_t> get_obs_margin_dbu(const LayerMeta& linfo,
                                               int32_t lx, int32_t ly, int32_t hx, int32_t hy) {
  const int32_t w_box = hx - lx;
  const int32_t h_box = hy - ly;
  const int32_t min_dim = std::min(w_box, h_box);
  const int32_t half_w = linfo.width_dbu / 2;

  int32_t prl_sp = 0;
  if (!linfo.prl_widths_dbu.empty()) {
    int iw = static_cast<int>(linfo.prl_widths_dbu.size()) - 1;
    while (iw > 0 && linfo.prl_widths_dbu[iw] >= min_dim) {
      --iw;
    }
    if (iw >= 0 && iw < static_cast<int>(linfo.prl_table_dbu.size()) &&
        !linfo.prl_table_dbu[iw].empty()) {
      prl_sp = linfo.prl_table_dbu[iw][0];
    }
  } else {
    prl_sp = linfo.sp_dbu;
  }

  const int32_t sp_x = (h_box < linfo.eol_w_dbu) ? linfo.eol_sp_dbu : prl_sp;
  const int32_t sp_y = (w_box < linfo.eol_w_dbu) ? linfo.eol_sp_dbu : prl_sp;
  return {sp_x + half_w, sp_y + half_w};
}

/// Exact GRDatabase::markObs whole-track interval deduplication on GCell edges.
void mark_layer_obstacles_exact(
    const std::vector<RectI>& rects,
    const LayerMeta& linfo,
    bool is_horizontal,
    const std::vector<int32_t>& tracks_l,
    const std::vector<int64_t>& gridlines_x,
    const std::vector<int64_t>& gridlines_y,
    float* out_xy, int32_t x_size, int32_t y_size) {
  if (rects.empty() || tracks_l.empty()) return;

  std::vector<int64_t> centers_x(x_size);
  std::vector<int64_t> centers_y(y_size);
  for (int32_t x = 0; x < x_size; ++x) centers_x[x] = (gridlines_x[x] + gridlines_x[x + 1]) / 2;
  for (int32_t y = 0; y < y_size; ++y) centers_y[y] = (gridlines_y[y] + gridlines_y[y + 1]) / 2;

  const auto& grid_cross = is_horizontal ? gridlines_y : gridlines_x;
  const auto& centers_along = is_horizontal ? centers_x : centers_y;
  const int32_t inner_size = is_horizontal ? x_size : y_size;
  const int32_t outer_size = is_horizontal ? y_size : x_size;
  if (inner_size <= 1) return;

  const int32_t n_tracks = static_cast<int32_t>(tracks_l.size());
  const int32_t n_edges = inner_size - 1;
  std::vector<uint8_t> blocked(static_cast<size_t>(n_tracks) * n_edges, 0);

  const int64_t gx_min_b = gridlines_x.front();
  const int64_t gx_max_b = gridlines_x.back();
  const int64_t gy_min_b = gridlines_y.front();
  const int64_t gy_max_b = gridlines_y.back();

  for (const auto& r : rects) {
    const auto [mx, my] = get_obs_margin_dbu(linfo, r.lx, r.ly, r.hx, r.hy);
    const int64_t bx0 = static_cast<int64_t>(r.lx) - mx;
    const int64_t by0 = static_cast<int64_t>(r.ly) - my;
    const int64_t bx1 = static_cast<int64_t>(r.hx) + mx;
    const int64_t by1 = static_cast<int64_t>(r.hy) + my;
    if (bx1 <= gx_min_b || by1 <= gy_min_b || bx0 >= gx_max_b || by0 >= gy_max_b) continue;

    const int64_t c_lo = is_horizontal ? by0 : bx0;
    const int64_t c_hi = is_horizontal ? by1 : bx1;
    const int64_t a_lo = is_horizontal ? bx0 : by0;
    const int64_t a_hi = is_horizontal ? bx1 : by1;

    int32_t t_lo = static_cast<int32_t>(
        std::lower_bound(tracks_l.begin(), tracks_l.end(), c_lo) - tracks_l.begin());
    int32_t t_hi = static_cast<int32_t>(
        std::upper_bound(tracks_l.begin(), tracks_l.end(), c_hi) - tracks_l.begin()) - 1;
    if (t_lo > t_hi || t_lo >= n_tracks || t_hi < 0) continue;
    t_lo = std::max<int32_t>(t_lo, 0);
    t_hi = std::min<int32_t>(t_hi, n_tracks - 1);

    // centers_along[j + 1] > a_lo and centers_along[j] < a_hi
    int32_t j_lo = static_cast<int32_t>(
        std::upper_bound(centers_along.begin() + 1, centers_along.end(), a_lo) - (centers_along.begin() + 1));
    int32_t j_hi = static_cast<int32_t>(
        std::lower_bound(centers_along.begin(), centers_along.end() - 1, a_hi) - centers_along.begin()) - 1;
    if (j_lo > j_hi) continue;
    j_lo = std::max<int32_t>(j_lo, 0);
    j_hi = std::min<int32_t>(j_hi, n_edges - 1);
    if (j_lo > j_hi) continue;

    for (int32_t t = t_lo; t <= t_hi; ++t) {
      uint8_t* row = blocked.data() + static_cast<size_t>(t) * n_edges;
      std::fill(row + j_lo, row + j_hi + 1, static_cast<uint8_t>(1));
    }
  }

  // Prefix sum along tracks and reduce per GCell outer bin
  std::vector<int32_t> t_starts(outer_size), t_ends(outer_size);
  for (int32_t i = 0; i < outer_size; ++i) {
    t_starts[i] = static_cast<int32_t>(
        std::lower_bound(tracks_l.begin(), tracks_l.end(), grid_cross[i]) - tracks_l.begin());
    t_ends[i] = static_cast<int32_t>(
        std::lower_bound(tracks_l.begin(), tracks_l.end(), grid_cross[i + 1]) - tracks_l.begin());
  }

  for (int32_t i = 0; i < outer_size; ++i) {
    const int32_t t0 = t_starts[i];
    const int32_t t1 = t_ends[i];
    if (t1 <= t0) continue;
    for (int32_t j = 0; j < n_edges; ++j) {
      int32_t cnt = 0;
      for (int32_t t = t0; t < t1; ++t) {
        cnt += blocked[static_cast<size_t>(t) * n_edges + j];
      }
      if (cnt > 0) {
        if (is_horizontal) {
          out_xy[static_cast<size_t>(j) * y_size + i] = static_cast<float>(cnt);
        } else {
          out_xy[static_cast<size_t>(i) * y_size + j] = static_cast<float>(cnt);
        }
      }
    }
  }
}

void rasterize_layer_obstacles(
    const std::vector<RectI>& rects,
    bool is_horizontal,
    double xl, double yl,
    double gcell_w, double gcell_h,
    int32_t route_xsize, int32_t route_ysize,
    double pitch, double bloat_cross,
    float* out_xy, const float* cap_xy) {
  if (rects.empty() || pitch <= 0.0 || gcell_w <= 0.0 || gcell_h <= 0.0) return;
  const double inv_pitch = 1.0 / pitch;
  const double inv_gw = 1.0 / gcell_w;
  const double inv_gh = 1.0 / gcell_h;
  for (const auto& r : rects) {
    const double r_xl = static_cast<double>(r.lx) - (is_horizontal ? 0.0 : bloat_cross);
    const double r_xh = static_cast<double>(r.hx) + (is_horizontal ? 0.0 : bloat_cross);
    const double r_yl = static_cast<double>(r.ly) - (is_horizontal ? bloat_cross : 0.0);
    const double r_yh = static_cast<double>(r.hy) + (is_horizontal ? bloat_cross : 0.0);
    const int32_t ix0 = std::clamp(static_cast<int32_t>(std::floor((r_xl - xl) * inv_gw)), 0, route_xsize - 1);
    const int32_t ix1 = std::clamp(static_cast<int32_t>(std::ceil((r_xh - xl) * inv_gw)), 0, route_xsize);
    const int32_t iy0 = std::clamp(static_cast<int32_t>(std::floor((r_yl - yl) * inv_gh)), 0, route_ysize - 1);
    const int32_t iy1 = std::clamp(static_cast<int32_t>(std::ceil((r_yh - yl) * inv_gh)), 0, route_ysize);
    for (int32_t gx = ix0; gx < ix1; ++gx) {
      const double bx0 = xl + gx * gcell_w;
      const double ox = std::max(0.0, std::min(r_xh, bx0 + gcell_w) - std::max(r_xl, bx0));
      if (ox <= 0.0) continue;
      for (int32_t gy = iy0; gy < iy1; ++gy) {
        const double by0 = yl + gy * gcell_h;
        const double oy = std::max(0.0, std::min(r_yh, by0 + gcell_h) - std::max(r_yl, by0));
        if (oy <= 0.0) continue;
        const double contrib = is_horizontal ? (ox * inv_gw) * (oy * inv_pitch)
                                             : (ox * inv_pitch) * (oy * inv_gh);
        const size_t idx = static_cast<size_t>(gx) * route_ysize + gy;
        out_xy[idx] = std::min(cap_xy[idx], out_xy[idx] + static_cast<float>(contrib));
      }
    }
  }
}

struct MasterObsCache {
  int32_t w = 0;
  int32_t h = 0;
  int32_t ox = 0;
  int32_t oy = 0;
  bool is_core_or_block = false;
  std::vector<std::pair<int32_t, RectI>> obs_rects;  // (layer_idx >= 1, rect)
};

StaticRoutingMaps build_from_placedb_fallback(const PlaceOptConfig& cfg,
                                              const MacroPlaceDB& placedb,
                                              int32_t route_xsize,
                                              int32_t route_ysize) {
  StaticRoutingMaps out;
  out.source = "placedb_fallback";
  const double scale_factor = std::max(cfg.geometry.scale_factor, 1.0e-12);
  const double die_w_raw = (placedb.xh - placedb.xl) / scale_factor;
  const double die_h_raw = (placedb.yh - placedb.yl) / scale_factor;
  const double gcell_w_raw = die_w_raw / static_cast<double>(route_xsize);
  const double gcell_h_raw = die_h_raw / static_cast<double>(route_ysize);

  const auto& raw_h = placedb.unit_horizontal_capacities;
  const auto& raw_v = placedb.unit_vertical_capacities;
  int32_t num_layers = 0;

  if (!raw_h.empty() && raw_h.size() == raw_v.size()) {
    num_layers = static_cast<int32_t>(raw_h.size());
    out.h_mask.resize(num_layers, 0);
    // MacroPlaceDB stores unit_horizontal_capacities and unit_vertical_capacities directly
    bool any_h = false, any_v = false;
    for (int32_t l = 0; l < num_layers; ++l) {
      if (raw_h[l] > raw_v[l]) { out.h_mask[l] = 1; any_h = true; }
      else if (raw_v[l] > raw_h[l]) { out.h_mask[l] = 0; any_v = true; }
    }
    if (!any_h || !any_v) {
      const bool first_h = raw_h[0] >= raw_v[0];
      for (int32_t l = 0; l < num_layers; ++l) {
        out.h_mask[l] = static_cast<uint8_t>(first_h ? ((l % 2) == 0) : ((l % 2) == 1));
      }
    }
    out.m1direction = out.h_mask[0] ? 0 : 1;
    out.capacity_map = torch::zeros({num_layers, route_xsize, route_ysize}, torch::kFloat32);
    out.fix_usage_map = torch::zeros({num_layers, route_xsize, route_ysize}, torch::kFloat32);
    for (int32_t l = 0; l < num_layers; ++l) {
      const float val = out.h_mask[l]
                            ? static_cast<float>(raw_h[l] * gcell_h_raw)
                            : static_cast<float>(raw_v[l] * gcell_w_raw);
      out.capacity_map[l].fill_(std::max(val, 1.0f));
    }
  } else {
    num_layers = 2;
    out.h_mask = {1, 0};
    out.m1direction = 0;
    const double uh = placedb.unit_horizontal_capacity > 0 ? placedb.unit_horizontal_capacity : 1.0;
    const double uv = placedb.unit_vertical_capacity > 0 ? placedb.unit_vertical_capacity : 1.0;
    out.capacity_map = torch::zeros({2, route_xsize, route_ysize}, torch::kFloat32);
    out.fix_usage_map = torch::zeros({2, route_xsize, route_ysize}, torch::kFloat32);
    out.capacity_map[0].fill_(static_cast<float>(std::max(uh * gcell_h_raw, 1.0)));
    out.capacity_map[1].fill_(static_cast<float>(std::max(uv * gcell_w_raw, 1.0)));
  }

  out.est_shorts_layer_area.assign(num_layers, 1.0f);
  out.unit_short_cost = torch::zeros({num_layers}, torch::kFloat32);
  out.unit_via_cost = 1.5;
  return out;
}

}  // namespace

StaticRoutingMaps build_static_routing_maps(const PlaceOptConfig& cfg,
                                            const MacroPlaceDB& placedb,
                                            int32_t route_xsize,
                                            int32_t route_ysize) {
  route_xsize = std::max<int32_t>(route_xsize, 1);
  route_ysize = std::max<int32_t>(route_ysize, 1);

  if (dmInst == nullptr || dmInst->get_idb_design() == nullptr || dmInst->get_idb_layout() == nullptr) {
    return build_from_placedb_fallback(cfg, placedb, route_xsize, route_ysize);
  }

  auto* design = dmInst->get_idb_design();
  auto* layout = dmInst->get_idb_layout();
  auto* idb_layers = layout->get_layers();
  if (!idb_layers) {
    return build_from_placedb_fallback(cfg, placedb, route_xsize, route_ysize);
  }

  const auto& routing_layer_ptrs = idb_layers->get_routing_layers();
  if (routing_layer_ptrs.empty()) {
    return build_from_placedb_fallback(cfg, placedb, route_xsize, route_ysize);
  }

  uint32_t dbu = 0;
  if (design->get_units()) dbu = design->get_units()->get_micron_dbu();
  if (dbu == 0 && layout->get_units()) dbu = layout->get_units()->get_micron_dbu();
  if (dbu == 0) dbu = 1000;

  const int32_t num_layers = static_cast<int32_t>(routing_layer_ptrs.size());
  std::vector<LayerMeta> layers(num_layers);
  std::unordered_map<std::string, int32_t> layer_name_to_idx;
  layer_name_to_idx.reserve(num_layers * 2);

  for (int32_t l = 0; l < num_layers; ++l) {
    auto* rl = dynamic_cast<idb::IdbLayerRouting*>(routing_layer_ptrs[l]);
    LayerMeta& lm = layers[l];
    lm.name = routing_layer_ptrs[l]->get_name();
    layer_name_to_idx[lm.name] = l;
    if (!rl) {
      lm.is_h = ((l % 2) == 0);
      continue;
    }
    if (rl->get_direction() == idb::IdbLayerDirection::kHorizontal) {
      lm.is_h = true;
    } else if (rl->get_direction() == idb::IdbLayerDirection::kVertical) {
      lm.is_h = false;
    } else {
      lm.is_h = ((l % 2) == 0);
    }

    int32_t pitch = rl->is_vertical() ? rl->get_pitch_x() : rl->get_pitch_y();
    if (pitch <= 0) pitch = std::max(rl->get_pitch_x(), rl->get_pitch_y());
    if (pitch <= 0) pitch = static_cast<int32_t>(std::lround(0.2 * dbu));
    lm.pitch_dbu = pitch;

    int32_t width = rl->get_width();
    if (width <= 0) width = rl->get_min_width();
    if (width <= 0) width = pitch / 2;
    lm.width_dbu = width;

    int32_t default_sp = std::max(pitch - width, 0);
    int32_t max_eol_sp = 0;
    int32_t max_eol_w = 0;
    if (auto* sp_list = rl->get_spacing_list()) {
      for (idb::IdbLayerSpacing* sp : sp_list->get_spacing_list()) {
        if (!sp) continue;
        if (sp->get_eol_width() > 0) {
          max_eol_sp = std::max(max_eol_sp, sp->get_min_spacing());
          max_eol_w = std::max(max_eol_w, sp->get_eol_width());
        } else if (sp->get_min_spacing() > 0) {
          default_sp = sp->get_min_spacing();
        }
      }
    }
    lm.sp_dbu = default_sp;
    lm.eol_sp_dbu = std::max(default_sp, max_eol_sp);
    lm.eol_w_dbu = max_eol_w;

    if (auto sp_tbl = rl->get_spacing_table(); sp_tbl && sp_tbl->is_parallel()) {
      if (auto ptbl = sp_tbl->get_parallel()) {
        lm.prl_widths_dbu = ptbl->get_width_list();
        lm.prl_table_dbu = ptbl->get_spacing_table();
      }
    }
  }

  // Die area in DBU
  const double scale_factor = std::max(cfg.geometry.scale_factor, 1.0e-12);
  const double shift_x = cfg.geometry.shift_factor[0];
  const double shift_y = cfg.geometry.shift_factor[1];
  int32_t die_xl_i = static_cast<int32_t>(std::llround(placedb.xl / scale_factor + shift_x));
  int32_t die_yl_i = static_cast<int32_t>(std::llround(placedb.yl / scale_factor + shift_y));
  int32_t die_xh_i = static_cast<int32_t>(std::llround(placedb.xh / scale_factor + shift_x));
  int32_t die_yh_i = static_cast<int32_t>(std::llround(placedb.yh / scale_factor + shift_y));
  if (auto* die = layout->get_die()) {
    if (die->get_urx() > die->get_llx() && die->get_ury() > die->get_lly()) {
      die_xl_i = die->get_llx();
      die_yl_i = die->get_lly();
      die_xh_i = die->get_urx();
      die_yh_i = die->get_ury();
    }
  }

  // GCell gridlines matching Xplace/GRDatabase
  std::vector<int64_t> gcell_x_pts, gcell_y_pts;
  if (auto* gcell_list = layout->get_gcell_grid_list()) {
    for (idb::IdbGCellGrid* gg : gcell_list->get_gcell_grid_list()) {
      if (!gg) continue;
      const int64_t start = gg->get_start();
      const int64_t num = gg->get_num();
      const int64_t step = gg->get_space();
      for (int64_t i = 1; i < num; ++i) {
        if (gg->get_direction() == idb::IdbTrackDirection::kDirectionX) {
          gcell_x_pts.push_back(start + i * step);
        } else if (gg->get_direction() == idb::IdbTrackDirection::kDirectionY) {
          gcell_y_pts.push_back(start + i * step);
        }
      }
    }
  }

  const int32_t step_x_i = std::max<int32_t>(1, (die_xh_i - die_xl_i) / route_xsize);
  const int32_t step_y_i = std::max<int32_t>(1, (die_yh_i - die_yl_i) / route_ysize);
  std::vector<int64_t> gridlines_x, gridlines_y;
  if (static_cast<int32_t>(gcell_x_pts.size()) == route_xsize &&
      static_cast<int32_t>(gcell_y_pts.size()) == route_ysize) {
    gridlines_x.push_back(die_xl_i);
    gridlines_x.insert(gridlines_x.end(), gcell_x_pts.begin(), gcell_x_pts.end());
    std::sort(gridlines_x.begin(), gridlines_x.end());
    gridlines_y.push_back(die_yl_i);
    gridlines_y.insert(gridlines_y.end(), gcell_y_pts.begin(), gcell_y_pts.end());
    std::sort(gridlines_y.begin(), gridlines_y.end());
  } else {
    gridlines_x.resize(route_xsize + 1);
    for (int32_t i = 0; i < route_xsize; ++i) gridlines_x[i] = static_cast<int64_t>(die_xl_i) + static_cast<int64_t>(i) * step_x_i;
    gridlines_x[route_xsize] = die_xh_i;
    gridlines_y.resize(route_ysize + 1);
    for (int32_t i = 0; i < route_ysize; ++i) gridlines_y[i] = static_cast<int64_t>(die_yl_i) + static_cast<int64_t>(i) * step_y_i;
    gridlines_y[route_ysize] = die_yh_i;
  }

  auto centers_x_t = torch::empty({route_xsize}, torch::kInt32);
  auto centers_y_t = torch::empty({route_ysize}, torch::kInt32);
  int32_t* cx_p = centers_x_t.data_ptr<int32_t>();
  int32_t* cy_p = centers_y_t.data_ptr<int32_t>();
  for (int32_t x = 0; x < route_xsize; ++x) cx_p[x] = static_cast<int32_t>((gridlines_x[x] + gridlines_x[x + 1]) / 2);
  for (int32_t y = 0; y < route_ysize; ++y) cy_p[y] = static_cast<int32_t>((gridlines_y[y] + gridlines_y[y + 1]) / 2);

  // Via rules from DEF VIAS for SPECIALNETS vias
  std::unordered_map<std::string, ViaRuleMeta> via_rules;
  if (auto* via_list = design->get_via_list()) {
    for (idb::IdbVia* idb_via : via_list->get_via_list()) {
      if (!idb_via || !idb_via->get_instance()) continue;
      auto* master = idb_via->get_instance();
      ViaRuleMeta vm{};
      if (master->is_generate()) {
        if (auto* gen = master->get_master_generate()) {
          const int32_t nr = std::max(gen->get_cut_rows(), 1);
          const int32_t nc = std::max(gen->get_cut_cols(), 1);
          const int32_t lenx = gen->get_cut_size_x() * nc + gen->get_cut_spcing_x() * (nc - 1);
          const int32_t leny = gen->get_cut_size_y() * nr + gen->get_cut_spcing_y() * (nr - 1);
          if (gen->get_layer_bottom()) {
            auto it = layer_name_to_idx.find(gen->get_layer_bottom()->get_name());
            if (it != layer_name_to_idx.end()) vm.bot_l = it->second;
          }
          if (gen->get_layer_top()) {
            auto it = layer_name_to_idx.find(gen->get_layer_top()->get_name());
            if (it != layer_name_to_idx.end()) vm.top_l = it->second;
          }
          vm.bot_dx = lenx / 2 + gen->get_enclosure_bottom_x();
          vm.bot_dy = leny / 2 + gen->get_enclosure_bottom_y();
          vm.top_dx = lenx / 2 + gen->get_enclosure_top_x();
          vm.top_dy = leny / 2 + gen->get_enclosure_top_y();
        }
      } else {
        for (idb::IdbViaMasterFixed* mf : master->get_master_fixed_list()) {
          if (!mf || !mf->get_layer()) continue;
          auto it = layer_name_to_idx.find(mf->get_layer()->get_name());
          if (it == layer_name_to_idx.end() || it->second < 1) continue;
          for (idb::IdbRect* rect : mf->get_rect_list()) {
            if (!rect) continue;
            vm.fixed_rects.emplace_back(
                it->second, RectI{rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y()});
          }
        }
      }
      via_rules[idb_via->get_name()] = std::move(vm);
    }
  }

  // Build master OBS + PIN (rIndex >= 1) cache
  std::unordered_map<idb::IdbCellMaster*, MasterObsCache> master_obs_map;
  auto get_master_obs = [&](idb::IdbCellMaster* master) -> const MasterObsCache& {
    auto it = master_obs_map.find(master);
    if (it != master_obs_map.end()) return it->second;
    MasterObsCache mc{};
    if (master) {
      mc.w = static_cast<int32_t>(master->get_width());
      mc.h = static_cast<int32_t>(master->get_height());
      mc.ox = static_cast<int32_t>(master->get_origin_x());
      mc.oy = static_cast<int32_t>(master->get_origin_y());
      mc.is_core_or_block = master->is_core() || master->is_block();
      for (idb::IdbObs* obs : master->get_obs_list()) {
        if (!obs) continue;
        for (idb::IdbObsLayer* ol : obs->get_obs_layer_list()) {
          if (!ol || !ol->get_shape() || !ol->get_shape()->get_layer()) continue;
          auto lit = layer_name_to_idx.find(ol->get_shape()->get_layer()->get_name());
          if (lit == layer_name_to_idx.end() || lit->second < 1) continue;
          for (idb::IdbRect* rect : ol->get_shape()->get_rect_list()) {
            if (!rect) continue;
            mc.obs_rects.emplace_back(
                lit->second, RectI{rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y()});
          }
        }
      }
      for (idb::IdbTerm* term : master->get_term_list()) {
        if (!term) continue;
        const std::string& tname = term->get_name();
        if (tname == "VBB" || tname == "VPP") continue;
        for (idb::IdbPort* port : term->get_port_list()) {
          if (!port) continue;
          for (idb::IdbLayerShape* ls : port->get_layer_shape()) {
            if (!ls || !ls->get_layer()) continue;
            auto lit = layer_name_to_idx.find(ls->get_layer()->get_name());
            if (lit == layer_name_to_idx.end() || lit->second < 1) continue;
            for (idb::IdbRect* rect : ls->get_rect_list()) {
              if (!rect) continue;
              mc.obs_rects.emplace_back(
                  lit->second, RectI{rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y()});
            }
          }
        }
      }
    }
    auto [ins_it, _] = master_obs_map.emplace(master, std::move(mc));
    return ins_it->second;
  };

  // Collect fixed obstacle rectangles per layer (rIndex >= 1)
  std::vector<std::vector<RectI>> fix_rects_by_layer(num_layers);

  // 1) IO Pins
  if (auto* io_pin_list = design->get_io_pin_list()) {
    for (idb::IdbPin* pin : io_pin_list->get_pin_list()) {
      if (!pin || !pin->get_term()) continue;
      auto* term = pin->get_term();
      for (idb::IdbPort* port : term->get_port_list()) {
        if (!port) continue;
        int32_t px = 0, py = 0;
        idb::IdbOrient ori = idb::IdbOrient::kN_R0;
        if (port->is_placed() && port->get_coordinate()) {
          px = port->get_coordinate()->get_x();
          py = port->get_coordinate()->get_y();
          ori = port->get_orient();
        } else if (term->is_placed() && pin->get_location()) {
          px = pin->get_location()->get_x();
          py = pin->get_location()->get_y();
          ori = pin->get_orient();
        }
        for (idb::IdbLayerShape* ls : port->get_layer_shape()) {
          if (!ls || !ls->get_layer()) continue;
          auto lit = layer_name_to_idx.find(ls->get_layer()->get_name());
          if (lit == layer_name_to_idx.end() || lit->second < 1) continue;
          for (idb::IdbRect* rect : ls->get_rect_list()) {
            if (!rect) continue;
            const RectI r = orient_offset_rect(ori, rect->get_low_x(), rect->get_low_y(),
                                               rect->get_high_x(), rect->get_high_y());
            fix_rects_by_layer[lit->second].push_back({px + r.lx, py + r.ly, px + r.hx, py + r.hy});
          }
        }
      }
    }
  }

  // 2) Routing Blockages
  if (auto* blk_list = design->get_blockage_list()) {
    for (idb::IdbBlockage* blk : blk_list->get_blockage_list()) {
      if (!blk || blk->get_type() != idb::IdbBlockage::IdbBlockageType::kRoutingBlockage) continue;
      auto* rblk = dynamic_cast<idb::IdbRoutingBlockage*>(blk);
      if (!rblk) continue;
      auto lit = layer_name_to_idx.find(rblk->get_layer_name());
      if (lit == layer_name_to_idx.end() || lit->second < 1) continue;
      for (idb::IdbRect* rect : rblk->get_rect_list()) {
        if (!rect) continue;
        fix_rects_by_layer[lit->second].push_back(
            {rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y()});
      }
    }
  }

  // 3) SpecialNets (PG stripes + vias)
  if (auto* snet_list = design->get_special_net_list()) {
    for (idb::IdbSpecialNet* snet : snet_list->get_net_list()) {
      if (!snet || !snet->get_wire_list()) continue;
      for (idb::IdbSpecialWire* wire : snet->get_wire_list()->get_wire_list()) {
        if (!wire) continue;
        for (idb::IdbSpecialWireSegment* seg : wire->get_segment_list()) {
          if (!seg) continue;
          int32_t lidx = -1;
          if (seg->get_layer()) {
            auto lit = layer_name_to_idx.find(seg->get_layer()->get_name());
            if (lit != layer_name_to_idx.end()) lidx = lit->second;
          }
          if (seg->is_rect()) {
            if (auto* rect = seg->get_delta_rect(); lidx >= 1 && rect) {
              fix_rects_by_layer[lidx].push_back(
                  {rect->get_low_x(), rect->get_low_y(), rect->get_high_x(), rect->get_high_y()});
            }
            continue;
          }
          const auto& pts = seg->get_point_list();
          const int32_t hw = seg->get_route_width() / 2;
          if (lidx >= 1 && pts.size() >= 2) {
            for (size_t pi = 0; pi + 1 < pts.size(); ++pi) {
              const int32_t fx = pts[pi]->get_x();
              const int32_t fy = pts[pi]->get_y();
              const int32_t fz = seg->get_point_ext(pts[pi]).value_or(-1);
              const int32_t tx = pts[pi + 1]->get_x();
              const int32_t ty = pts[pi + 1]->get_y();
              const int32_t tz = seg->get_point_ext(pts[pi + 1]).value_or(-1);
              const int32_t e0 = (fz == -1) ? 0 : fz;
              const int32_t e1 = (tz == -1) ? 0 : tz;
              if (fy == ty && fx != tx) {
                const int32_t lx = fx < tx ? fx - e0 : tx - e1;
                const int32_t hx = fx < tx ? tx + e1 : fx + e0;
                fix_rects_by_layer[lidx].push_back({lx, fy - hw, hx, fy + hw});
              } else if (fx == tx && fy != ty) {
                const int32_t ly = fy < ty ? fy - e0 : ty - e1;
                const int32_t hy = fy < ty ? ty + e1 : fy + e0;
                fix_rects_by_layer[lidx].push_back({fx - hw, ly, fx + hw, hy});
              }
            }
          }
          if (seg->is_via() && seg->get_via() && !pts.empty()) {
            auto vit = via_rules.find(seg->get_via()->get_name());
            if (vit != via_rules.end()) {
              const int32_t vx = pts.back()->get_x();
              const int32_t vy = pts.back()->get_y();
              const auto& vm = vit->second;
              if (vm.bot_l >= 1) {
                fix_rects_by_layer[vm.bot_l].push_back({vx - vm.bot_dx, vy - vm.bot_dy, vx + vm.bot_dx, vy + vm.bot_dy});
              }
              if (vm.top_l >= 1) {
                fix_rects_by_layer[vm.top_l].push_back({vx - vm.top_dx, vy - vm.top_dy, vx + vm.top_dx, vy + vm.top_dy});
              }
              for (const auto& [fl, fr] : vm.fixed_rects) {
                fix_rects_by_layer[fl].push_back({vx + fr.lx, vy + fr.ly, vx + fr.hx, vy + fr.hy});
              }
            }
          }
        }
      }
    }
  }

  // 4) Fixed vs Movable Instances (build name->node_id map for movable nodes)
  const int32_t num_movable = placedb.num_movable_nodes();
  std::unordered_map<std::string, int32_t> mov_name_to_nid;
  mov_name_to_nid.reserve(static_cast<size_t>(std::max(num_movable, 1)) * 2);
  for (int32_t nid = 0; nid < num_movable && nid < static_cast<int32_t>(placedb.node_names.size()); ++nid) {
    mov_name_to_nid[placedb.node_names[nid]] = nid;
    const std::string norm = normalize_inst_name(placedb.node_names[nid]);
    if (norm != placedb.node_names[nid]) mov_name_to_nid[norm] = nid;
  }

  std::vector<int32_t> mov_nids;
  std::vector<int32_t> mov_lyrs;
  std::vector<int32_t> mov_boxes;

  if (auto* inst_list = design->get_instance_list()) {
    for (idb::IdbInstance* inst : inst_list->get_instance_list()) {
      if (!inst || !inst->get_cell_master()) continue;
      const auto& mc = get_master_obs(inst->get_cell_master());
      if (mc.obs_rects.empty()) continue;

      const idb::IdbOrient ori = inst->get_orient();
      const bool is_fixed = inst->is_fixed() || inst->is_cover() || !mc.is_core_or_block;
      if (is_fixed) {
        if (!inst->get_coordinate()) continue;
        const int32_t ix_dbu = inst->get_coordinate()->get_x() + mc.ox;
        const int32_t iy_dbu = inst->get_coordinate()->get_y() + mc.oy;
        for (const auto& [lidx, rect] : mc.obs_rects) {
          const RectI tr = transform_obs_rect(rect.lx, rect.ly, rect.hx, rect.hy, mc.w, mc.h, ori);
          fix_rects_by_layer[lidx].push_back({ix_dbu + tr.lx, iy_dbu + tr.ly, ix_dbu + tr.hx, iy_dbu + tr.hy});
        }
      } else {
        auto it = mov_name_to_nid.find(inst->get_name());
        if (it == mov_name_to_nid.end()) {
          it = mov_name_to_nid.find(normalize_inst_name(inst->get_name()));
        }
        if (it == mov_name_to_nid.end()) continue;
        const int32_t nid = it->second;
        for (const auto& [lidx, rect] : mc.obs_rects) {
          const RectI tr = transform_obs_rect(rect.lx, rect.ly, rect.hx, rect.hy, mc.w, mc.h, ori);
          const int32_t tx1 = tr.lx + mc.ox;
          const int32_t ty1 = tr.ly + mc.oy;
          const int32_t tx2 = tr.hx + mc.ox;
          const int32_t ty2 = tr.hy + mc.oy;
          const auto [mx, my] = get_obs_margin_dbu(layers[lidx], tx1, ty1, tx2, ty2);
          mov_nids.push_back(nid);
          mov_lyrs.push_back(lidx);
          mov_boxes.push_back(tx1 - mx);
          mov_boxes.push_back(ty1 - my);
          mov_boxes.push_back(tx2 + mx);
          mov_boxes.push_back(ty2 + my);
        }
      }
    }
  }

  // Track grids per layer
  struct TrackSpec {
    bool is_y;  // true = TRACKS Y (horizontal tracks), false = TRACKS X (vertical tracks)
    int32_t start;
    int32_t count;
    int32_t step;
  };
  std::vector<std::vector<TrackSpec>> tracks_by_layer(num_layers);
  if (auto* track_list = layout->get_track_grid_list()) {
    for (idb::IdbTrackGrid* tg : track_list->get_track_grid_list()) {
      if (!tg || !tg->get_track()) continue;
      auto* t = tg->get_track();
      const bool is_y = (t->get_direction() == idb::IdbTrackDirection::kDirectionY);
      const int32_t start = t->get_start();
      const int32_t count = tg->get_track_num();
      const int32_t step = t->get_pitch();
      if (count <= 0 || step <= 0) continue;
      for (idb::IdbLayer* idb_layer : tg->get_layer_list()) {
        if (!idb_layer) continue;
        auto lit = layer_name_to_idx.find(idb_layer->get_name());
        if (lit != layer_name_to_idx.end()) {
          tracks_by_layer[lit->second].push_back({is_y, start, count, step});
        }
      }
    }
  }

  StaticRoutingMaps out;
  out.source = "idb_in_memory";
  out.h_mask.resize(num_layers, 0);
  for (int32_t l = 0; l < num_layers; ++l) out.h_mask[l] = layers[l].is_h ? 1 : 0;
  out.m1direction = layers[0].is_h ? 0 : 1;

  out.capacity_map = torch::zeros({num_layers, route_xsize, route_ysize}, torch::kFloat32);
  out.fix_usage_map = torch::zeros({num_layers, route_xsize, route_ysize}, torch::kFloat32);
  float* cap_ptr = out.capacity_map.data_ptr<float>();
  float* fix_ptr = out.fix_usage_map.data_ptr<float>();
  const size_t plane = static_cast<size_t>(route_xsize) * route_ysize;

  const int32_t max_grid = std::max(route_xsize, route_ysize);
  out.grid_track_starts = torch::zeros({num_layers, max_grid}, torch::kInt32);
  out.grid_track_ends = torch::zeros({num_layers, max_grid}, torch::kInt32);
  int32_t* gts_p = out.grid_track_starts.data_ptr<int32_t>();
  int32_t* gte_p = out.grid_track_ends.data_ptr<int32_t>();

  std::vector<int32_t> tracks_flat_vec;
  std::vector<int32_t> track_offsets = {0};

  const double die_w = static_cast<double>(die_xh_i - die_xl_i);
  const double die_h = static_cast<double>(die_yh_i - die_yl_i);
  const double gcell_w = die_w / static_cast<double>(route_xsize);
  const double gcell_h = die_h / static_cast<double>(route_ysize);

  for (int32_t l = 0; l < num_layers; ++l) {
    const bool is_h = layers[l].is_h;
    const auto& specs = tracks_by_layer[l];
    std::vector<TrackSpec> matched;
    for (const auto& sp : specs) {
      if (sp.is_y == is_h) matched.push_back(sp);
    }
    if (matched.empty()) matched = specs;

    float* cap_l = cap_ptr + static_cast<size_t>(l) * plane;
    float* fix_l = fix_ptr + static_cast<size_t>(l) * plane;

    if (!matched.empty()) {
      std::vector<int32_t> tr_l;
      for (const auto& sp : matched) {
        tr_l.reserve(tr_l.size() + sp.count);
        for (int32_t k = 0; k < sp.count; ++k) {
          tr_l.push_back(sp.start + k * sp.step);
        }
      }
      std::sort(tr_l.begin(), tr_l.end());
      tr_l.erase(std::unique(tr_l.begin(), tr_l.end()), tr_l.end());

      const auto& grid_cross = is_h ? gridlines_y : gridlines_x;
      const int32_t n_outer = static_cast<int32_t>(grid_cross.size()) - 1;
      const int32_t base_off = track_offsets.back();

      for (int32_t i = 0; i < n_outer; ++i) {
        const int32_t ts = static_cast<int32_t>(
            std::lower_bound(tr_l.begin(), tr_l.end(), grid_cross[i]) - tr_l.begin());
        const int32_t te = static_cast<int32_t>(
            std::lower_bound(tr_l.begin(), tr_l.end(), grid_cross[i + 1]) - tr_l.begin());
        gts_p[l * max_grid + i] = base_off + ts;
        gte_p[l * max_grid + i] = base_off + te;
        const float cnt = static_cast<float>(std::max(te - ts, 0));
        if (is_h) {
          for (int32_t gx = 0; gx < route_xsize; ++gx) cap_l[static_cast<size_t>(gx) * route_ysize + i] = cnt;
        } else {
          for (int32_t gy = 0; gy < route_ysize; ++gy) cap_l[static_cast<size_t>(i) * route_ysize + gy] = cnt;
        }
      }

      tracks_flat_vec.insert(tracks_flat_vec.end(), tr_l.begin(), tr_l.end());
      track_offsets.push_back(base_off + static_cast<int32_t>(tr_l.size()));

      if (l >= 1 && !fix_rects_by_layer[l].empty()) {
        mark_layer_obstacles_exact(
            fix_rects_by_layer[l], layers[l], is_h, tr_l,
            gridlines_x, gridlines_y, fix_l, route_xsize, route_ysize);
      }
    } else {
      track_offsets.push_back(track_offsets.back());
      const double pitch = std::max(static_cast<double>(layers[l].pitch_dbu), 1.0);
      const float cap_val = static_cast<float>((is_h ? gcell_h : gcell_w) / pitch);
      std::fill(cap_l, cap_l + plane, cap_val);
      if (l >= 1 && !fix_rects_by_layer[l].empty()) {
        const double bloat = static_cast<double>(layers[l].sp_dbu) + 0.5 * static_cast<double>(layers[l].width_dbu);
        rasterize_layer_obstacles(
            fix_rects_by_layer[l], is_h,
            static_cast<double>(die_xl_i), static_cast<double>(die_yl_i),
            gcell_w, gcell_h, route_xsize, route_ysize,
            pitch, bloat, fix_l, cap_l);
      }
    }
  }

  out.tracks_flat = torch::empty({static_cast<int64_t>(tracks_flat_vec.size())}, torch::kInt32);
  if (!tracks_flat_vec.empty()) {
    std::copy(tracks_flat_vec.begin(), tracks_flat_vec.end(), out.tracks_flat.data_ptr<int32_t>());
  }
  out.track_layer_offsets = torch::empty({num_layers + 1}, torch::kInt32);
  std::copy(track_offsets.begin(), track_offsets.end(), out.track_layer_offsets.data_ptr<int32_t>());
  out.centers_x = std::move(centers_x_t);
  out.centers_y = std::move(centers_y_t);
  out.die_bounds_dbu = {die_xl_i, die_yl_i, die_xh_i, die_yh_i};

  const int64_t num_mov_rects = static_cast<int64_t>(mov_nids.size());
  out.mov_obs_node_ids = torch::empty({num_mov_rects}, torch::kInt32);
  out.mov_obs_layer = torch::empty({num_mov_rects}, torch::kInt32);
  out.mov_obs_rel_box_dbu = torch::empty({num_mov_rects, 4}, torch::kInt32);
  if (num_mov_rects > 0) {
    std::copy(mov_nids.begin(), mov_nids.end(), out.mov_obs_node_ids.data_ptr<int32_t>());
    std::copy(mov_lyrs.begin(), mov_lyrs.end(), out.mov_obs_layer.data_ptr<int32_t>());
    std::copy(mov_boxes.begin(), mov_boxes.end(), out.mov_obs_rel_box_dbu.data_ptr<int32_t>());
  }

  // Exact RouteForce/GPUGR area/short/via cost calibration
  const double dbu_val = static_cast<double>(dbu);
  const double m2_pitch = std::max(
      static_cast<double>(num_layers > 1 ? layers[1].pitch_dbu : layers[0].pitch_dbu), 1.0);
  const double m2_p2 = std::max(m2_pitch * m2_pitch, 1.0);
  out.est_shorts_layer_area.resize(num_layers);
  out.unit_short_cost = torch::zeros({num_layers}, torch::kFloat32);
  float* sc_p = out.unit_short_cost.data_ptr<float>();
  for (int32_t l = 0; l < num_layers; ++l) {
    const double w_dbu = static_cast<double>(layers[l].width_dbu > 0 ? layers[l].width_dbu : 100);
    const double step_dbu = static_cast<double>(layers[l].is_h ? step_x_i : step_y_i);
    out.est_shorts_layer_area[l] = static_cast<float>(w_dbu * step_dbu / dbu_val / m2_p2);
    sc_p[l] = static_cast<float>(100.0 * w_dbu / m2_pitch);
  }
  const double avg_gcell_step = std::max(0.5 * static_cast<double>(step_x_i + step_y_i), 1.0);
  out.unit_via_cost = std::clamp(8.0 * m2_pitch / avg_gcell_step, 0.35, 2.5);

  return out;
}

}  // namespace ecc_placeopt::ops::native_gpugr
