/// @file native_gpugr.cpp
/// @brief High-level Dual-Backend (CUDA + OpenMP CPU) Native 3D Global Router
///        operator implementation (Gear 1 DGR / Tree L-Pattern + Gear 2 L/Z + BSP Maze).

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/ops/native_gpugr/native_gpugr.h>
#include <ecc_placeopt/ops/native_gpugr/native_gpugr_kernels.h>
#include <ecc_placeopt/runtime_profile.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ecc_placeopt::ops::native_gpugr {

namespace {

struct PlaneStats {
  double max = 0.0;
  double mean = 0.0;
  double top1pct_mean = 0.0;
  double overflow_bin_ratio = 0.0;
};

PlaneStats summarize_congestion(const torch::Tensor& tensor,
                                double overflow_threshold,
                                const torch::Tensor& valid_mask = torch::Tensor()) {
  auto flat = tensor.detach().reshape({-1}).to(torch::kFloat32);
  if (valid_mask.defined()) {
    auto mask = valid_mask.detach().reshape({-1}).to(flat.device(), torch::kBool);
    if (mask.numel() == flat.numel()) {
      flat = flat.index({mask});
    }
  }
  if (flat.numel() <= 0) return {};
  const int64_t topk = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(flat.numel() * 0.01)));
  auto top_vals = std::get<0>(torch::topk(flat, topk));
  auto stats_vec = torch::stack({
      flat.max(),
      flat.mean(),
      top_vals.mean(),
      (flat > overflow_threshold).to(torch::kFloat32).mean(),
  }).cpu();
  const float* p = stats_vec.data_ptr<float>();
  return {static_cast<double>(p[0]), static_cast<double>(p[1]),
          static_cast<double>(p[2]), static_cast<double>(p[3])};
}

}  // namespace

ops::CongestionMaps NativeRoutingMaps::to_congestion_maps() const {
  ops::CongestionMaps out;
  out.cg_map_h_raw = cg_map_h_raw;
  out.cg_map_v_raw = cg_map_v_raw;
  out.cg_map_union_raw = cg_map_union_raw;
  out.cg_map_h_overflow = cg_map_h_overflow;
  out.cg_map_v_overflow = cg_map_v_overflow;
  out.cg_map_union_overflow = cg_map_union_overflow;
  out.cg_map_h_effective_raw = cg_map_h_effective_raw;
  out.cg_map_v_effective_raw = cg_map_v_effective_raw;
  out.cg_map_h_effective_overflow = cg_map_h_effective_overflow;
  out.cg_map_v_effective_overflow = cg_map_v_effective_overflow;
  out.dmd_map = dmd_map;
  out.raw_wire_demand_map = raw_wire_demand_map;
  out.wire_demand_map = wire_demand_map;
  out.via_demand_map = via_demand_map;
  out.fix_usage_map = fix_usage_map;
  out.mov_usage_map = mov_usage_map;
  out.capacity_map = capacity_map;
  return out;
}

NativeGPUGR::NativeGPUGR(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, torch::Device device)
    : cfg_(&cfg), placedb_(placedb), device_(device) {
  if (device_.is_cuda() && !cuda_enabled()) {
    device_ = torch::kCPU;
  }
}

void NativeGPUGR::release_cache() {
  grid_initialized_ = false;
  cached_route_x_ = 0;
  cached_route_y_ = 0;
  cached_topo_gen_ = -1;
  cached_netlist_gen_ = -1;
  cap_3d_ = torch::Tensor();
  fix_obs_3d_ = torch::Tensor();
  layer_is_h_ = torch::Tensor();
  mov_obs_node_ids_ = torch::Tensor();
  mov_obs_layer_ = torch::Tensor();
  mov_obs_rel_box_dbu_ = torch::Tensor();
  tracks_flat_ = torch::Tensor();
  track_layer_offsets_ = torch::Tensor();
  grid_track_starts_ = torch::Tensor();
  grid_track_ends_ = torch::Tensor();
  centers_x_ = torch::Tensor();
  centers_y_ = torch::Tensor();
  unit_short_cost_ = torch::Tensor();
  flat_net2pin_ = torch::Tensor();
  net2pin_start_ = torch::Tensor();
  node_size_x_ = torch::Tensor();
  node_size_y_ = torch::Tensor();
  mov_macro_mask_ = torch::Tensor();
  pin_pos_op_.reset();
  last_maps_.reset();
  last_metrics_.clear();
}

void NativeGPUGR::ensure_netlist_on_device(torch::ScalarType dtype) {
  const bool gen_changed = (cached_netlist_gen_ != placedb_.topology_generation);
  if (gen_changed || !flat_net2pin_.defined() || flat_net2pin_.device() != device_) {
    flat_net2pin_ = torch::tensor(placedb_.flat_net2pin_map, torch::kInt32).to(device_).contiguous();
    net2pin_start_ = torch::tensor(placedb_.flat_net2pin_start_map, torch::kInt32).to(device_).contiguous();
    node_size_x_ = torch::tensor(placedb_.node_size_x, torch::kFloat32).to(device_).contiguous();
    node_size_y_ = torch::tensor(placedb_.node_size_y, torch::kFloat32).to(device_).contiguous();
    if (!placedb_.movable_macro_mask.empty()) {
      std::vector<uint8_t> mm(placedb_.movable_macro_mask.size(), 0);
      for (size_t i = 0; i < placedb_.movable_macro_mask.size(); ++i) {
        mm[i] = placedb_.movable_macro_mask[i] ? 1 : 0;
      }
      mov_macro_mask_ = torch::tensor(mm, torch::kUInt8).to(device_).contiguous();
    } else {
      mov_macro_mask_ = torch::empty({0}, torch::TensorOptions().dtype(torch::kUInt8).device(device_));
    }

    auto pin_offset_x = torch::tensor(placedb_.pin_offset_x, torch::kFloat32).to(device_, dtype).contiguous();
    auto pin_offset_y = torch::tensor(placedb_.pin_offset_y, torch::kFloat32).to(device_, dtype).contiguous();
    auto pin2node_map = torch::tensor(placedb_.pin2node_map, torch::kInt32).to(device_, torch::kLong).contiguous();
    auto flat_node2pin = torch::tensor(placedb_.flat_node2pin_map, torch::kInt32).to(device_).contiguous();
    auto flat_node2pin_start = torch::tensor(placedb_.flat_node2pin_start_map, torch::kInt32).to(device_).contiguous();
    pin_pos_op_ = std::make_unique<PinPos>(
        pin_offset_x, pin_offset_y, pin2node_map,
        flat_node2pin, flat_node2pin_start,
        placedb_.num_physical_nodes, "node-by-node");
    cached_netlist_gen_ = placedb_.topology_generation;
  }
}

void NativeGPUGR::ensure_3d_grid_on_device(int32_t route_xsize, int32_t route_ysize, bool skip_m1_route) {
  if (grid_initialized_ && cached_route_x_ == route_xsize && cached_route_y_ == route_ysize &&
      cached_skip_m1_ == skip_m1_route && cached_topo_gen_ == placedb_.topology_generation &&
      cap_3d_.defined()) {
    return;
  }

  StaticRoutingMaps payload = build_static_routing_maps(*cfg_, placedb_, route_xsize, route_ysize);
  cap_3d_ = payload.capacity_map.to(device_, torch::kFloat32).contiguous();
  fix_obs_3d_ = payload.fix_usage_map.to(device_, torch::kFloat32).contiguous();
  layer_is_h_ = torch::tensor(payload.h_mask, torch::kUInt8).to(device_).contiguous();
  m1direction_ = payload.m1direction;

  const int32_t num_layers = static_cast<int32_t>(cap_3d_.size(0));
  const int32_t a_id = (skip_m1_route && num_layers > 1) ? 1 : 0;
  active_layers_.clear();
  active_h_layers_.clear();
  active_v_layers_.clear();
  std::vector<int32_t> fallback_layers;

  auto cap_sums_t = cap_3d_.clamp_min(0.0f).sum({1, 2}).cpu();
  auto avail_sums_t = (cap_3d_.clamp_min(0.0f) - fix_obs_3d_.clamp_min(0.0f)).clamp_min(0.0f).sum({1, 2}).cpu();
  const float* cap_sums = cap_sums_t.data_ptr<float>();
  const float* avail_sums = avail_sums_t.data_ptr<float>();
  for (int32_t l = a_id; l < num_layers; ++l) {
    if (cap_sums[l] <= 1.0e-6f) continue;
    fallback_layers.push_back(l);
    if (avail_sums[l] > 0.05f * cap_sums[l]) {
      active_layers_.push_back(l);
    }
  }
  if (active_layers_.empty()) active_layers_ = std::move(fallback_layers);
  for (int32_t l : active_layers_) {
    if (l < static_cast<int32_t>(payload.h_mask.size()) && payload.h_mask[l]) {
      active_h_layers_.push_back(l);
    } else {
      active_v_layers_.push_back(l);
    }
  }

  if (payload.mov_obs_node_ids.defined() && payload.mov_obs_node_ids.numel() > 0 &&
      payload.tracks_flat.defined() && payload.tracks_flat.numel() > 0) {
    mov_obs_node_ids_ = payload.mov_obs_node_ids.to(device_, torch::kInt32).contiguous();
    mov_obs_layer_ = payload.mov_obs_layer.to(device_, torch::kInt32).contiguous();
    mov_obs_rel_box_dbu_ = payload.mov_obs_rel_box_dbu.to(device_, torch::kInt32).contiguous();
    tracks_flat_ = payload.tracks_flat.to(device_, torch::kInt32).contiguous();
    track_layer_offsets_ = payload.track_layer_offsets.to(device_, torch::kInt32).contiguous();
    grid_track_starts_ = payload.grid_track_starts.to(device_, torch::kInt32).contiguous();
    grid_track_ends_ = payload.grid_track_ends.to(device_, torch::kInt32).contiguous();
    centers_x_ = payload.centers_x.to(device_, torch::kInt32).contiguous();
    centers_y_ = payload.centers_y.to(device_, torch::kInt32).contiguous();
    die_bounds_dbu_ = payload.die_bounds_dbu;
  } else {
    mov_obs_node_ids_ = torch::Tensor();
    mov_obs_layer_ = torch::Tensor();
    mov_obs_rel_box_dbu_ = torch::Tensor();
    tracks_flat_ = torch::Tensor();
    track_layer_offsets_ = torch::Tensor();
    grid_track_starts_ = torch::Tensor();
    grid_track_ends_ = torch::Tensor();
    centers_x_ = torch::Tensor();
    centers_y_ = torch::Tensor();
  }

  if (static_cast<int32_t>(payload.est_shorts_layer_area.size()) == num_layers) {
    est_shorts_layer_area_ = std::move(payload.est_shorts_layer_area);
  } else {
    est_shorts_layer_area_.assign(num_layers, 1.0f);
  }

  if (payload.unit_short_cost.defined() && payload.unit_short_cost.numel() == num_layers) {
    unit_short_cost_ = payload.unit_short_cost.to(device_, torch::kFloat32).contiguous();
  } else {
    unit_short_cost_ = torch::Tensor();
  }
  unit_via_cost_ = payload.unit_via_cost;

  grid_initialized_ = true;
  cached_route_x_ = route_xsize;
  cached_route_y_ = route_ysize;
  cached_skip_m1_ = skip_m1_route;
  cached_topo_gen_ = placedb_.topology_generation;
}

c10::optional<torch::Tensor> NativeGPUGR::compute_mov_obs_3d(const torch::Tensor& pos_dev) {
  if (!mov_obs_node_ids_.defined() || !tracks_flat_.defined()) {
    return c10::nullopt;
  }
  const double scale_factor = std::max(cfg_->geometry.scale_factor, 1.0e-12);
  const double shift_x = cfg_->geometry.shift_factor[0];
  const double shift_y = cfg_->geometry.shift_factor[1];
  const int num_layers = static_cast<int>(cap_3d_.size(0));
  const int rx = static_cast<int>(cap_3d_.size(1));
  const int ry = static_cast<int>(cap_3d_.size(2));
  return compute_mov_obs_3d_exact(
      pos_dev,
      scale_factor,
      shift_x,
      shift_y,
      mov_obs_node_ids_,
      mov_obs_layer_,
      mov_obs_rel_box_dbu_,
      tracks_flat_,
      track_layer_offsets_,
      grid_track_starts_,
      grid_track_ends_,
      centers_x_,
      centers_y_,
      die_bounds_dbu_[0],
      die_bounds_dbu_[1],
      die_bounds_dbu_[2],
      die_bounds_dbu_[3],
      num_layers,
      rx,
      ry,
      layer_is_h_);
}

torch::Tensor NativeGPUGR::compute_pin_pos(const torch::Tensor& pos) {
  auto pos_dev = pos.device() == device_ ? pos.contiguous() : pos.to(device_).contiguous();
  ensure_netlist_on_device(pos_dev.scalar_type());
  torch::NoGradGuard no_grad;
  auto pp = (*pin_pos_op_)(pos_dev);
  const int64_t num_pins = pp.numel() / 2;
  const double xl = (placedb_.routing_grid_xh > placedb_.routing_grid_xl) ? placedb_.routing_grid_xl : placedb_.xl;
  const double yl = (placedb_.routing_grid_yh > placedb_.routing_grid_yl) ? placedb_.routing_grid_yl : placedb_.yl;
  const double xh = (placedb_.routing_grid_xh > placedb_.routing_grid_xl) ? placedb_.routing_grid_xh : placedb_.xh;
  const double yh = (placedb_.routing_grid_yh > placedb_.routing_grid_yl) ? placedb_.routing_grid_yh : placedb_.yh;
  auto px = pp.slice(0, 0, num_pins).clamp(xl, xh);
  auto py = pp.slice(0, num_pins, 2 * num_pins).clamp(yl, yh);
  return torch::cat({px, py}, 0).contiguous();
}

NativeGPUGR::RsmtOutput NativeGPUGR::build_rsmt(
    const torch::Tensor& pin_pos,
    int32_t ignore_net_degree,
    const std::optional<RsmtMetricMaps>& obstacle_cost_maps) {
  auto pp_dev = pin_pos.device() == device_ ? pin_pos.contiguous() : pin_pos.to(device_).contiguous();
  ensure_netlist_on_device(pp_dev.scalar_type());

  c10::optional<at::Tensor> wh_opt = c10::nullopt;
  c10::optional<at::Tensor> wv_opt = c10::nullopt;
  double m_xl = 0.0, m_yl = 0.0, m_bx = 1.0, m_by = 1.0;
  if (obstacle_cost_maps && obstacle_cost_maps->weight_map_h.defined() &&
      obstacle_cost_maps->weight_map_v.defined()) {
    wh_opt = obstacle_cost_maps->weight_map_h.to(device_, torch::kFloat32).contiguous();
    wv_opt = obstacle_cost_maps->weight_map_v.to(device_, torch::kFloat32).contiguous();
    m_xl = obstacle_cost_maps->xl;
    m_yl = obstacle_cost_maps->yl;
    m_bx = obstacle_cost_maps->bin_size_x;
    m_by = obstacle_cost_maps->bin_size_y;
  }

  auto outputs = ecc_placeopt::ops::native_gpugr::build_rsmt(
      pp_dev, flat_net2pin_, net2pin_start_,
      static_cast<int>(ignore_net_degree),
      wh_opt, wv_opt, m_xl, m_yl, m_bx, m_by);

  RsmtOutput out;
  out.cache_tuple.assign(outputs.begin(), outputs.begin() + 12);
  out.edge_net_id = outputs[12];
  out.vtx_tree_deg = outputs[13];
  return out;
}

std::optional<RsmtMetricMaps> NativeGPUGR::build_rsmt_metric(
    double xl, double yl, double gcell_w, double gcell_h) const {
  torch::NoGradGuard no_grad;
  if (active_h_layers_.empty() || active_v_layers_.empty()) return std::nullopt;

  auto sum_layers = [](const torch::Tensor& t, const std::vector<int32_t>& layers) {
    std::vector<torch::Tensor> slices;
    slices.reserve(layers.size());
    for (int32_t l : layers) slices.push_back(t[l]);
    return torch::stack(slices, 0).sum(0);
  };

  auto cap_h = sum_layers(cap_3d_, active_h_layers_);
  auto obs_h = sum_layers(fix_obs_3d_, active_h_layers_);
  auto cap_v = sum_layers(cap_3d_, active_v_layers_);
  auto obs_v = sum_layers(fix_obs_3d_, active_v_layers_);

  auto slack_h = ((cap_h - obs_h) / cap_h.clamp_min(1.0f)).clamp(0.0f, 1.0f);
  auto slack_v = ((cap_v - obs_v) / cap_v.clamp_min(1.0f)).clamp(0.0f, 1.0f);
  auto bar_h = torch::relu(1.0f - slack_h / 0.05f);
  auto bar_v = torch::relu(1.0f - slack_v / 0.05f);

  if (last_maps_) {
    if (last_maps_->cg_map_h_effective_overflow.defined() &&
        last_maps_->cg_map_h_effective_overflow.sizes() == bar_h.sizes()) {
      bar_h = torch::maximum(bar_h, last_maps_->cg_map_h_effective_overflow.clamp_min(0.0f));
    }
    if (last_maps_->cg_map_v_effective_overflow.defined() &&
        last_maps_->cg_map_v_effective_overflow.sizes() == bar_v.sizes()) {
      bar_v = torch::maximum(bar_v, last_maps_->cg_map_v_effective_overflow.clamp_min(0.0f));
    }
  }

  RsmtMetricMaps out;
  out.weight_map_h = (1.0f + 20.0f * bar_h).to(torch::kFloat32).contiguous();
  out.weight_map_v = (1.0f + 20.0f * bar_v).to(torch::kFloat32).contiguous();
  out.xl = xl;
  out.yl = yl;
  out.bin_size_x = gcell_w;
  out.bin_size_y = gcell_h;
  return out;
}

std::pair<NativeRoutingMaps, std::map<std::string, double>> NativeGPUGR::build_3d_maps_and_metrics(
    const torch::Tensor& raw_wire_dmd_3d,
    const torch::Tensor& via_dmd_3d,
    const torch::Tensor& mov_obs_3d,
    bool skip_m1_route,
    int64_t num_overflow_nets,
    double gr_wirelength,
    double gr_num_vias,
    double elapsed_sec) const {
  torch::NoGradGuard no_grad;
  const auto& cap_map = cap_3d_;
  const auto& fix_usage_map = fix_obs_3d_;
  const auto& mov_usage_map = mov_obs_3d;
  auto obstacle_usage_map = fix_usage_map + mov_usage_map;
  auto wire_dmd_map = raw_wire_dmd_3d + obstacle_usage_map;
  auto dmd_map = wire_dmd_map + via_dmd_3d;
  auto route_dmd_map = raw_wire_dmd_3d + via_dmd_3d;
  auto effective_cap_map = (cap_map - obstacle_usage_map).clamp_min(0.0f);

  const int32_t m1direction = m1direction_;
  const int64_t num_layers = cap_map.size(0);
  int64_t h_id = m1direction ? 1 : 0;
  int64_t v_id = m1direction ? 0 : 1;
  int64_t a_id = 0;
  if (skip_m1_route && num_layers > 1) {
    a_id = 1;
    if (h_id == 0) h_id += 2;
    if (v_id == 0) v_id += 2;
  }

  auto sum_step2 = [num_layers](const torch::Tensor& t, int64_t start) {
    if (start >= num_layers) return torch::zeros_like(t[0]);
    return t.slice(0, start, num_layers, 2).sum(0);
  };

  auto cap_h_sum = sum_step2(cap_map, h_id).clamp_min(1.0e-6f);
  auto cap_v_sum = sum_step2(cap_map, v_id).clamp_min(1.0e-6f);
  auto cap_u_sum = cap_map.slice(0, a_id, num_layers).sum(0).clamp_min(1.0e-6f);

  auto cg_map_h_raw = sum_step2(dmd_map, h_id) / cap_h_sum;
  auto cg_map_v_raw = sum_step2(dmd_map, v_id) / cap_v_sum;
  auto cg_map_union_raw = dmd_map.slice(0, a_id, num_layers).sum(0) / cap_u_sum;
  auto cg_map_h_overflow = (cg_map_h_raw - 1.0f).clamp_min(0.0f);
  auto cg_map_v_overflow = (cg_map_v_raw - 1.0f).clamp_min(0.0f);
  auto cg_map_union_overflow = (cg_map_union_raw - 1.0f).clamp_min(0.0f);

  auto eff_util = [&](int64_t start) -> std::pair<torch::Tensor, torch::Tensor> {
    auto dmd = sum_step2(route_dmd_map, start);
    auto cap = sum_step2(effective_cap_map, start);
    auto valid = cap > 1.0e-6f;
    auto safe = torch::where(valid, cap, torch::ones_like(cap));
    return {torch::where(valid, dmd / safe, torch::zeros_like(dmd)), valid};
  };

  auto [cg_map_h_effective_raw, cg_map_h_effective_valid] = eff_util(h_id);
  auto [cg_map_v_effective_raw, cg_map_v_effective_valid] = eff_util(v_id);
  auto cg_map_h_effective_overflow = (cg_map_h_effective_raw - 1.0f).clamp_min(0.0f);
  auto cg_map_v_effective_overflow = (cg_map_v_effective_raw - 1.0f).clamp_min(0.0f);

  auto layer_3d_shorts_ratio = torch::zeros_like(cg_map_union_overflow);
  auto layer_3d_max_ratio = torch::zeros_like(cg_map_union_overflow);
  std::map<int32_t, torch::Tensor> short_excess_by_layer;
  auto total_est_shorts = torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat32).device(device_));

  for (int32_t lidx : active_layers_) {
    auto cap_l = cap_map[lidx].clamp_min(0.0f);
    auto wire_l = wire_dmd_map[lidx].clamp_min(0.0f);
    auto via_l = via_dmd_3d[lidx].clamp_min(0.0f);
    auto wire_ov_l = (wire_l - cap_l).clamp_min(0.0f);
    auto has_wire_ov_l = (wire_l > cap_l).to(cap_l.scalar_type());
    auto short_excess_l = wire_ov_l + 0.25f * has_wire_ov_l * via_l;
    short_excess_by_layer[lidx] = short_excess_l;
    const float area_w = (lidx < static_cast<int32_t>(est_shorts_layer_area_.size()))
                             ? est_shorts_layer_area_[lidx]
                             : 1.0f;
    total_est_shorts = total_est_shorts + area_w * wire_ov_l.sum() + (has_wire_ov_l * via_l).sum();
    auto layer_mean_cap_l = cap_l.mean().clamp_min(1.0f);
    auto denom_l = torch::maximum(cap_l, 0.25f * layer_mean_cap_l).clamp_min(1.0f);
    auto ratio_l = short_excess_l / denom_l;
    layer_3d_shorts_ratio = layer_3d_shorts_ratio + ratio_l;
    layer_3d_max_ratio = torch::maximum(layer_3d_max_ratio, ratio_l);
  }

  auto cg_map_layer_3d_shorts_overflow = torch::maximum(cg_map_union_overflow, layer_3d_shorts_ratio);
  auto cg_map_layer_3d_max_overflow = torch::maximum(cg_map_union_overflow, layer_3d_max_ratio);

  auto active_dir_pool = [&](const std::vector<int32_t>& dir_layers) {
    if (dir_layers.empty()) return torch::zeros_like(cg_map_union_overflow);
    std::vector<torch::Tensor> caps, dmds, shorts;
    caps.reserve(dir_layers.size());
    dmds.reserve(dir_layers.size());
    shorts.reserve(dir_layers.size());
    for (int32_t l : dir_layers) {
      caps.push_back(cap_map[l].clamp_min(0.0f));
      dmds.push_back(dmd_map[l].clamp_min(0.0f));
      shorts.push_back(short_excess_by_layer.at(l));
    }
    auto cap_dir = torch::stack(caps, 0).sum(0);
    auto dmd_dir = torch::stack(dmds, 0).sum(0);
    auto short_dir = torch::stack(shorts, 0).sum(0);
    auto mean_cap_dir = cap_dir.mean().clamp_min(1.0f);
    auto denom_dir = torch::maximum(cap_dir, 0.25f * mean_cap_dir).clamp_min(1.0f);
    auto valid_dir = cap_dir > 1.0e-6f;
    auto raw_ov = torch::where(valid_dir, (dmd_dir / denom_dir - 1.0f).clamp_min(0.0f), torch::zeros_like(cap_dir));
    auto short_ov = torch::where(valid_dir, short_dir / denom_dir, torch::zeros_like(cap_dir));
    return torch::maximum(raw_ov, short_ov);
  };

  auto cg_map_active_dir_shorts_overflow = torch::maximum(
      cg_map_union_overflow,
      torch::maximum(active_dir_pool(active_h_layers_), active_dir_pool(active_v_layers_)));

  NativeRoutingMaps maps;
  maps.cg_map_h_raw = cg_map_h_raw;
  maps.cg_map_v_raw = cg_map_v_raw;
  maps.cg_map_union_raw = cg_map_union_raw;
  maps.cg_map_h_overflow = cg_map_h_overflow;
  maps.cg_map_v_overflow = cg_map_v_overflow;
  maps.cg_map_union_overflow = cg_map_union_overflow;
  maps.cg_map_layer_3d_shorts_overflow = cg_map_layer_3d_shorts_overflow;
  maps.cg_map_layer_3d_max_overflow = cg_map_layer_3d_max_overflow;
  maps.cg_map_active_dir_shorts_overflow = cg_map_active_dir_shorts_overflow;
  maps.cg_map_h_effective_raw = cg_map_h_effective_raw;
  maps.cg_map_v_effective_raw = cg_map_v_effective_raw;
  maps.cg_map_h_effective_overflow = cg_map_h_effective_overflow;
  maps.cg_map_v_effective_overflow = cg_map_v_effective_overflow;
  maps.cg_map_h_effective_valid = cg_map_h_effective_valid;
  maps.cg_map_v_effective_valid = cg_map_v_effective_valid;
  maps.dmd_map = dmd_map;
  maps.route_demand_map = route_dmd_map;
  maps.raw_wire_demand_map = raw_wire_dmd_3d;
  maps.wire_demand_map = wire_dmd_map;
  maps.via_demand_map = via_dmd_3d;
  maps.fix_usage_map = fix_usage_map;
  maps.mov_usage_map = mov_usage_map;
  maps.capacity_map = cap_map;
  maps.effective_capacity_map = effective_cap_map;
  maps.m1direction = m1direction;

  const auto h_raw_s = summarize_congestion(cg_map_h_raw, 1.0);
  const auto v_raw_s = summarize_congestion(cg_map_v_raw, 1.0);
  const auto u_raw_s = summarize_congestion(cg_map_union_raw, 1.0);
  const auto he_raw_s = summarize_congestion(cg_map_h_effective_raw, 1.0, cg_map_h_effective_valid);
  const auto ve_raw_s = summarize_congestion(cg_map_v_effective_raw, 1.0, cg_map_v_effective_valid);

  const double scale_factor = std::max(cfg_->geometry.scale_factor, 1.0e-12);
  const double wl_dbu = gr_wirelength / scale_factor;

  std::map<std::string, double> metrics = {
      {"elapsed_sec", elapsed_sec},
      {"num_overflow_nets", static_cast<double>(num_overflow_nets)},
      {"gr_wirelength", wl_dbu},
      {"gr_num_vias", std::round(gr_num_vias)},
      {"gr_vias", std::round(gr_num_vias)},
      {"gr_est_shorts", total_est_shorts.item<double>()},
      {"cg_map_h_raw_max", h_raw_s.max},
      {"cg_map_h_raw_mean", h_raw_s.mean},
      {"cg_map_h_raw_top1pct_mean", h_raw_s.top1pct_mean},
      {"cg_map_h_raw_overflow_bin_ratio", h_raw_s.overflow_bin_ratio},
      {"cg_map_v_raw_max", v_raw_s.max},
      {"cg_map_v_raw_mean", v_raw_s.mean},
      {"cg_map_v_raw_top1pct_mean", v_raw_s.top1pct_mean},
      {"cg_map_v_raw_overflow_bin_ratio", v_raw_s.overflow_bin_ratio},
      {"cg_map_union_raw_max", u_raw_s.max},
      {"cg_map_union_raw_mean", u_raw_s.mean},
      {"cg_map_union_raw_top1pct_mean", u_raw_s.top1pct_mean},
      {"cg_map_union_raw_overflow_bin_ratio", u_raw_s.overflow_bin_ratio},
      {"cg_map_h_effective_raw_max", he_raw_s.max},
      {"cg_map_h_effective_raw_mean", he_raw_s.mean},
      {"cg_map_h_effective_raw_top1pct_mean", he_raw_s.top1pct_mean},
      {"cg_map_h_effective_raw_overflow_bin_ratio", he_raw_s.overflow_bin_ratio},
      {"cg_map_v_effective_raw_max", ve_raw_s.max},
      {"cg_map_v_effective_raw_mean", ve_raw_s.mean},
      {"cg_map_v_effective_raw_top1pct_mean", ve_raw_s.top1pct_mean},
      {"cg_map_v_effective_raw_overflow_bin_ratio", ve_raw_s.overflow_bin_ratio},
  };
  return {std::move(maps), std::move(metrics)};
}

Gear1Result NativeGPUGR::run_gear1_dgr(
    const torch::Tensor& pos,
    int32_t route_xsize,
    int32_t route_ysize,
    const torch::Tensor& pin_pos,
    SteinerTopo* steiner_topo_op,
    PlaceDataCollection* data_collections,
    const std::optional<RsmtMetricMaps>& obstacle_cost_maps,
    bool skip_m1_route) {
  ECC_PLACEOPT_PROFILE_SCOPE("routability.native_gpugr.gear1");
  const auto t0 = std::chrono::steady_clock::now();
  ensure_3d_grid_on_device(route_xsize, route_ysize, skip_m1_route);

  auto pos_dev = pos.device() == device_ ? pos.contiguous() : pos.to(device_).contiguous();
  auto pp_dev = pin_pos.defined()
                    ? (pin_pos.device() == device_ ? pin_pos.contiguous() : pin_pos.to(device_).contiguous())
                    : compute_pin_pos(pos_dev);

  const int32_t ignore_deg =
      (cfg_->geometry.ignore_net_degree > 0.0 &&
       cfg_->geometry.ignore_net_degree < static_cast<double>(std::numeric_limits<int32_t>::max()))
          ? static_cast<int32_t>(cfg_->geometry.ignore_net_degree)
          : 0;

  auto rsmt = build_rsmt(pp_dev, ignore_deg, obstacle_cost_maps);
  const auto& newx = rsmt.cache_tuple[0];
  const auto& newy = rsmt.cache_tuple[1];
  const auto& flat_to = rsmt.cache_tuple[7];
  const auto& flat_from = rsmt.cache_tuple[8];

  const double xl = (placedb_.routing_grid_xh > placedb_.routing_grid_xl) ? placedb_.routing_grid_xl : placedb_.xl;
  const double yl = (placedb_.routing_grid_yh > placedb_.routing_grid_yl) ? placedb_.routing_grid_yl : placedb_.yl;
  const double xh = (placedb_.routing_grid_xh > placedb_.routing_grid_xl) ? placedb_.routing_grid_xh : placedb_.xh;
  const double yh = (placedb_.routing_grid_yh > placedb_.routing_grid_yl) ? placedb_.routing_grid_yh : placedb_.yh;
  const double gcell_w = (xh - xl) / std::max(static_cast<double>(route_xsize), 1.0);
  const double gcell_h = (yh - yl) / std::max(static_cast<double>(route_ysize), 1.0);

  const bool use_dgr_weights = cfg_->routability.native_gpugr_use_dgr_soft_weights;
  const int num_nets = static_cast<int>(net2pin_start_.numel() - 1);
  int64_t ovfl_nets_val = 0;
  double gr_wl_val = 0.0;
  double gr_vias_val = 0.0;
  auto pre_mov_obs = compute_mov_obs_3d(pos_dev);

  torch::Tensor soft_weights, l_dirs, raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d;
  if (use_dgr_weights) {
    auto res = ecc_placeopt::ops::native_gpugr::run_gear1_dgr(
        pp_dev, pos_dev, node_size_x_, node_size_y_, mov_macro_mask_,
        newx, newy, flat_from, flat_to, rsmt.vtx_tree_deg,
        cap_3d_, fix_obs_3d_, layer_is_h_,
        xl, yl, gcell_w, gcell_h, skip_m1_route,
        cfg_->routability.native_gpugr_dgr_iters,
        cfg_->routability.native_gpugr_dgr_temperature,
        1.5, pre_mov_obs);
    soft_weights = res[0];
    l_dirs = res[1];
    raw_wire_dmd_3d = res[2];
    via_dmd_3d = res[3];
    mov_obs_3d = res[4];
  } else {
    c10::optional<at::Tensor> sc_opt = unit_short_cost_.defined() ? c10::optional<at::Tensor>(unit_short_cost_) : c10::nullopt;
    auto res = ecc_placeopt::ops::native_gpugr::run_discrete_l_pattern_3d(
        pp_dev, pos_dev, node_size_x_, node_size_y_, mov_macro_mask_,
        newx, newy, flat_from, flat_to, rsmt.edge_net_id, rsmt.vtx_tree_deg,
        num_nets, cap_3d_, fix_obs_3d_, layer_is_h_,
        xl, yl, gcell_w, gcell_h, skip_m1_route,
        144, unit_via_cost_,
        rsmt.cache_tuple[6], rsmt.cache_tuple[9],
        rsmt.cache_tuple[10], rsmt.cache_tuple[11],
        pre_mov_obs, sc_opt);
    l_dirs = res[0];
    raw_wire_dmd_3d = res[1];
    via_dmd_3d = res[2];
    mov_obs_3d = res[3];
    auto stats_cpu = res[4].cpu();
    const double* sp = stats_cpu.data_ptr<double>();
    ovfl_nets_val = static_cast<int64_t>(std::llround(sp[0]));
    gr_wl_val = sp[1];
    gr_vias_val = sp[2];
  }

  // Populate SteinerTopo (and PlaceDataCollection) directly in place
  if (steiner_topo_op != nullptr) {
    steiner_topo_op->update_cache(rsmt.cache_tuple, /*sanitize_pin_relate=*/false);
    steiner_topo_op->edge_l_directions = l_dirs.contiguous();
    if (data_collections != nullptr) {
      data_collections->conn.net_flat_topo_sort = steiner_topo_op->net_flat_topo_sort;
      data_collections->conn.net_flat_topo_sort_start = steiner_topo_op->net_flat_topo_sort_start;
      data_collections->conn.pin_fa = steiner_topo_op->pin_fa;
      data_collections->conn.flat_pin_to = steiner_topo_op->flat_pin_to;
      data_collections->conn.flat_pin_to_start = steiner_topo_op->flat_pin_to_start;
      data_collections->conn.flat_pin_from = steiner_topo_op->flat_pin_from;
    }
  }

  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  auto [maps, metrics] = build_3d_maps_and_metrics(
      raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d,
      skip_m1_route, ovfl_nets_val, gr_wl_val, gr_vias_val, elapsed);
  last_maps_ = maps;
  last_metrics_ = metrics;

  Gear1Result out;
  out.maps = std::move(maps);
  out.metrics = std::move(metrics);
  out.dgr_soft_l_weights = std::move(soft_weights);
  out.edge_l_directions = std::move(l_dirs);
  out.cache_tuple = std::move(rsmt.cache_tuple);
  return out;
}

Gear2Result NativeGPUGR::run_gear2_lz_maze(
    const torch::Tensor& pos,
    int32_t route_xsize,
    int32_t route_ysize,
    const torch::Tensor& pin_pos,
    bool skip_m1_route) {
  ECC_PLACEOPT_PROFILE_SCOPE("routability.native_gpugr.gear2");
  const auto t0 = std::chrono::steady_clock::now();
  ensure_3d_grid_on_device(route_xsize, route_ysize, skip_m1_route);

  auto pos_dev = pos.device() == device_ ? pos.contiguous() : pos.to(device_).contiguous();
  auto pp_dev = pin_pos.defined()
                    ? (pin_pos.device() == device_ ? pin_pos.contiguous() : pin_pos.to(device_).contiguous())
                    : compute_pin_pos(pos_dev);

  const double xl = (placedb_.routing_grid_xh > placedb_.routing_grid_xl) ? placedb_.routing_grid_xl : placedb_.xl;
  const double yl = (placedb_.routing_grid_yh > placedb_.routing_grid_yl) ? placedb_.routing_grid_yl : placedb_.yl;
  const double xh = (placedb_.routing_grid_xh > placedb_.routing_grid_xl) ? placedb_.routing_grid_xh : placedb_.xh;
  const double yh = (placedb_.routing_grid_yh > placedb_.routing_grid_yl) ? placedb_.routing_grid_yh : placedb_.yh;
  const double gcell_w = (xh - xl) / std::max(static_cast<double>(route_xsize), 1.0);
  const double gcell_h = (yh - yl) / std::max(static_cast<double>(route_ysize), 1.0);

  const int32_t ignore_deg =
      (cfg_->geometry.ignore_net_degree > 0.0 &&
       cfg_->geometry.ignore_net_degree < static_cast<double>(std::numeric_limits<int32_t>::max()))
          ? static_cast<int32_t>(cfg_->geometry.ignore_net_degree)
          : 0;
  auto rsmt = build_rsmt(pp_dev, ignore_deg, std::nullopt);
  const auto& newx = rsmt.cache_tuple[0];
  const auto& newy = rsmt.cache_tuple[1];
  const auto& flat_to = rsmt.cache_tuple[7];
  const auto& flat_from = rsmt.cache_tuple[8];
  const int num_nets = static_cast<int>(net2pin_start_.numel() - 1);

  auto pre_mov_obs = compute_mov_obs_3d(pos_dev);
  torch::Tensor raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d, out_stats;

  if (!cfg_->routability.native_gpugr_inflation_lz_maze_flag) {
    c10::optional<at::Tensor> sc_opt = unit_short_cost_.defined() ? c10::optional<at::Tensor>(unit_short_cost_) : c10::nullopt;
    auto res = ecc_placeopt::ops::native_gpugr::run_discrete_l_pattern_3d(
        pp_dev, pos_dev, node_size_x_, node_size_y_, mov_macro_mask_,
        newx, newy, flat_from, flat_to, rsmt.edge_net_id, rsmt.vtx_tree_deg,
        num_nets, cap_3d_, fix_obs_3d_, layer_is_h_,
        xl, yl, gcell_w, gcell_h, skip_m1_route,
        144, unit_via_cost_,
        rsmt.cache_tuple[6], rsmt.cache_tuple[9],
        rsmt.cache_tuple[10], rsmt.cache_tuple[11],
        pre_mov_obs, sc_opt);
    raw_wire_dmd_3d = res[1];
    via_dmd_3d = res[2];
    mov_obs_3d = res[3];
    out_stats = res[4];
  } else {
    auto res = ecc_placeopt::ops::native_gpugr::run_gear2_lz_maze(
        pp_dev, pos_dev, node_size_x_, node_size_y_, mov_macro_mask_,
        newx, newy, flat_from, flat_to, rsmt.edge_net_id, rsmt.vtx_tree_deg,
        num_nets, cap_3d_, fix_obs_3d_, layer_is_h_,
        xl, yl, gcell_w, gcell_h, skip_m1_route,
        cfg_->routability.native_gpugr_dgr_warm_iters,
        cfg_->routability.native_gpugr_maze_iters,
        cfg_->routability.native_gpugr_maze_sweeps,
        1.5, pre_mov_obs);
    raw_wire_dmd_3d = res[0];
    via_dmd_3d = res[1];
    mov_obs_3d = res[2];
    out_stats = res[3];
  }

  auto stats_cpu = out_stats.cpu();
  const double* sp = stats_cpu.data_ptr<double>();
  const int64_t ovfl_nets = static_cast<int64_t>(std::llround(sp[0]));
  const double gr_wl = sp[1];
  const double gr_vias = sp[2];
  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  auto [maps, metrics] = build_3d_maps_and_metrics(
      raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d,
      skip_m1_route, ovfl_nets, gr_wl, gr_vias, elapsed);
  last_maps_ = maps;
  last_metrics_ = metrics;

  Gear2Result out;
  out.num_overflow_nets = ovfl_nets;
  out.gr_wirelength = metrics["gr_wirelength"];
  out.gr_num_vias = metrics["gr_num_vias"];
  out.gr_est_shorts = metrics["gr_est_shorts"];
  out.maps = std::move(maps);
  out.metrics = std::move(metrics);
  return out;
}

}  // namespace ecc_placeopt::ops::native_gpugr
