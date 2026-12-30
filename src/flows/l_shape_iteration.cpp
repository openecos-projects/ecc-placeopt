// Port of flows/l_shape_iteration.py (prepare_flute_topology, update_iteration
// :30-447) and the code it calls on the GPUGR L-direction path:
//   ops/routability/l_shape_inputs.py prepare_l_shape_inputs_from_gpugr,
//     resolve_l_directions_for_l_shape                      :39-412
//   ops/routability/route_map_utils.py resample_xy_map,
//     split_gpugr_maps_by_direction, resolve_l_shape_wire_width :24-178
//   ops/routability/gpugr_context.py build_parser_cache_inputs,
//     get_parser_cache_node_names                           :124-168
//   ops/routability/l_shape_policy.py LShapePolicy (no auto-disable, no
//     ratio guard without soft assignment)                  :9-372
//   ops/routability/l_shape_overflow_update.py update_overflow (H/V split)
// Plots, gradient checks, telemetry and same-net topology packs are not ported.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/eval_metrics.h>
#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/flows/l_shape_iteration.h>
#include <ecc_placeopt/ops/gpugr/gpugr.h>
#include <ecc_placeopt/ops/native_gpugr/native_gpugr.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/routability/enhanced_inflation_controller.h>
#include <ecc_placeopt/ops/steiner_topo/egr_l_direction.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/resource_paths.h>

#include "PlaceoptSession.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace ecc_placeopt::flows {

namespace fs = std::filesystem;

torch::Tensor resample_xy_map(const torch::Tensor& map_xy, int64_t target_x, int64_t target_y) {
  if (map_xy.size(0) == target_x && map_xy.size(1) == target_y) return map_xy.contiguous();
  auto image_yx = map_xy.t().unsqueeze(0).unsqueeze(0);
  image_yx = torch::nn::functional::interpolate(image_yx, torch::nn::functional::InterpolateFuncOptions()
                                                              .size(std::vector<int64_t>{target_y, target_x})
                                                              .mode(torch::kBilinear)
                                                              .align_corners(false));
  return image_yx.squeeze(0).squeeze(0).t().contiguous();
}

std::array<torch::Tensor, 4> split_gpugr_maps_by_direction(
    const MacroPlaceDB& placedb, torch::Tensor capacity_map, torch::Tensor demand_map, int64_t start_layer) {
  const int64_t start_idx = std::max<int64_t>(start_layer, 0);
  const auto& raw_h = placedb.unit_horizontal_capacities;
  const auto& raw_v = placedb.unit_vertical_capacities;
  const int64_t num_layers =
      std::min<int64_t>({capacity_map.size(0), static_cast<int64_t>(raw_h.size()), static_cast<int64_t>(raw_v.size())});
  if (num_layers <= 0) {
    const int64_t eff = capacity_map.size(0) > start_idx ? start_idx : 0;
    auto total_cap = capacity_map.slice(0, eff).sum(0), total_dmd = demand_map.slice(0, eff).sum(0);
    return {total_cap, total_cap, total_dmd, total_dmd};
  }
  const int64_t eff_start = num_layers > start_idx ? start_idx : 0;
  auto cap_slice = capacity_map.slice(0, eff_start, num_layers);
  auto dmd_slice = demand_map.slice(0, eff_start, num_layers);
  // torch.as_tensor(np.float32 array[:n], dtype=capacity_map.dtype)
  auto h_caps = torch::tensor(std::vector<float>(raw_h.begin(), raw_h.begin() + num_layers))
                    .to(capacity_map.device(), capacity_map.scalar_type());
  auto v_caps = torch::tensor(std::vector<float>(raw_v.begin(), raw_v.begin() + num_layers))
                    .to(capacity_map.device(), capacity_map.scalar_type());
  auto h_mask = h_caps > v_caps;
  auto v_mask = v_caps > h_caps;
  if (!h_mask.any().item<bool>() || !v_mask.any().item<bool>()) {
    auto indices = torch::arange(num_layers, capacity_map.options().dtype(torch::kLong));
    const bool first_is_h = (h_caps[0] >= v_caps[0]).item<bool>();
    h_mask = first_is_h ? (indices % 2 == 0) : (indices % 2 == 1);
    v_mask = ~h_mask;
  }
  h_mask = h_mask.slice(0, eff_start, num_layers);
  v_mask = v_mask.slice(0, eff_start, num_layers);
  auto sum_masked = [](const torch::Tensor& map, const torch::Tensor& mask) {
    return mask.any().item<bool>() ? map.index({mask}).sum(0) : torch::zeros_like(map[0]);
  };
  return {sum_masked(cap_slice, h_mask), sum_masked(cap_slice, v_mask), sum_masked(dmd_slice, h_mask),
          sum_masked(dmd_slice, v_mask)};
}

namespace {

[[noreturn]] void unsupported(const std::string& what) {
  throw std::runtime_error("ecc-placeopt: " + what + " is not supported");
}

std::pair<torch::Tensor, torch::Tensor> compute_movable_centers_xy(
    const MacroPlaceDB& placedb, const PlaceDataCollection& data, const torch::Tensor& pos) {
  const int64_t num_mov = placedb.num_movable_nodes();
  const int64_t num_nodes = placedb.num_nodes();
  auto sx = data.geom.node_size_x.slice(0, 0, num_mov).to(pos.options());
  auto sy = data.geom.node_size_y.slice(0, 0, num_mov).to(pos.options());
  auto xc = pos.detach().slice(0, 0, num_mov) + 0.5 * sx;
  auto yc = pos.detach().slice(0, num_nodes, num_nodes + num_mov) + 0.5 * sy;
  return {xc, yc};
}

bool has_pending_route_inflation(const PlaceOptConfig& cfg, int64_t infla_done) {
  const int64_t infla_limit = ops::routability::get_inflation_round_limit(cfg);
  return cfg.routability.routability_opt_flag
         && (cfg.routability.fast_egr_area_adjust_flag || cfg.routability.adjust_gpugr_area_flag
             || cfg.routability.adjust_nctugr_area_flag || cfg.routability.adjust_rudy_area_flag)
         && infla_done < infla_limit;
}

/// resolve_l_shape_wire_width: capacity-weighted mean of the routing-layer widths
double resolve_l_shape_wire_width(const MacroPlaceDB& placedb) {
  const auto& widths = placedb.min_wire_widths;
  const auto& h_caps = placedb.unit_horizontal_capacities;
  const auto& v_caps = placedb.unit_vertical_capacities;
  const std::size_t num_layers = widths.size();
  if (num_layers == 0 || h_caps.size() < num_layers || v_caps.size() < num_layers) {
    unsupported("L-shape wire width without routing-layer widths and capacities");
  }
  // np.average(widths[mask], weights=caps[mask]) over float32 arrays: the
  // weighted sum and the weight sum are float32 reductions, the quotient a
  // float32 division, then float().
  std::vector<float> w, c;
  for (std::size_t i = 0; i < num_layers; ++i) {
    const float layer_cap = h_caps[i] + v_caps[i];
    if (widths[i] > 0 && layer_cap > 0) {
      w.push_back(widths[i]);
      c.push_back(layer_cap);
    }
  }
  if (w.empty()) unsupported("L-shape wire width fallback");
  auto wt = torch::tensor(w), ct = torch::tensor(c);
  // numpy average: np.multiply(a, wgt).sum(axis) / scl with scl = wgt.sum(axis)
  const double value = ((wt * ct).sum() / ct.sum()).item<float>();
  std::clog << "Resolved L-shape wire width: source=capacity_weighted(width) value=" << value << "\n";
  return value;
}

/// The GPUGR-derived L-shape inputs of prepare_l_shape_inputs_from_gpugr.
struct LShapeInputs {
  ops::LShapeTargets targets;
  double wire_width = 0;
  std::vector<ops::XplaceNetRoute> route_entries;
};

LShapeInputs prepare_l_shape_inputs_from_gpugr(LShapeIterationContext& context, PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                                               PlaceObj& model, const torch::Tensor& pos) {
  if (ops::sync_route_grid_to_autodmp(cfg, placedb)) {
    model.refresh_routability_operators();
    std::clog << "Rebuilt pin_utilization_map_op and adjust_node_area_op for the gpugr routing grid.\n";
  }
  const int64_t route_x = placedb.num_routing_grids_x, route_y = placedb.num_routing_grids_y;
  const int64_t l_shape_num_bins_x = cfg.geometry.num_bins_x;
  const int64_t l_shape_num_bins_y = cfg.geometry.num_bins_y;
  if (cfg.l_shape.gpugr_l_direction_save_artifacts || cfg.l_shape.l_shape_plot_flag) {
    unsupported("L-shape GPUGR artifacts and plots");
  }
  // build_parser_cache_inputs: rounded movable lower-left DBU positions
  // (std_round of the float32 values extract_movable_lpos produces)
  const bool parser_cache_enable = cfg.routability.gpugr_parser_cache_enable;
  const int64_t nm = placedb.num_movable_nodes();
  torch::Tensor node_lpos;
  std::vector<std::string> node_names;
  if (parser_cache_enable) {
    node_names.assign(placedb.node_names.begin(), placedb.node_names.begin() + nm);
    const int64_t num_nodes = placedb.num_nodes();
    auto p = pos.detach().cpu().contiguous();
    const float* data = p.data_ptr<float>();
    const double left_pad = left_cell_padding_offset(cfg);
    const float unscale = static_cast<float>(1.0 / cfg.geometry.scale_factor);
    const float sx = static_cast<float>(cfg.geometry.shift_factor[0]);
    const float sy = static_cast<float>(cfg.geometry.shift_factor[1]);
    node_lpos = torch::empty({nm, 2}, torch::kFloat32);
    auto acc = node_lpos.accessor<float, 2>();
    auto std_round = [](float v) { return v >= 0.0f ? std::floor(v + 0.5f) : std::ceil(v - 0.5f); };
    // extract_movable_lpos with placedb.cooptimization_geometry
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
      acc[i][0] = std_round(xi * unscale + sx);
      acc[i][1] = std_round(yi * unscale + sy);
    }
  }
  const bool hit = parser_cache_enable && context.parser_cache.would_hit(node_names);
  if (!hit) ops::write_back_movable_lpos(pos, cfg, placedb);

  // run_gpugr(out_dir=<result_dir>/gpugr_l_shape, keep_temp_def=True, include_route_entries)
  ops::XplaceRouteRequest request;
  {
    for (const auto& path : cfg.io.lef_input) {
      const auto resolved = fs::weakly_canonical(fs::absolute(path)).string();
      if (std::find(request.lefs.begin(), request.lefs.end(), resolved) == request.lefs.end()) request.lefs.push_back(resolved);
    }
  }
  const fs::path root = xplace_flute_lut_dir();
  request.powv_path = (root / "POWV9.dat").string();
  request.post_path = (root / "POST9.dat").string();
  request.threads = cfg.device.num_threads;
  request.route_xsize = static_cast<int>(route_x);
  request.route_ysize = static_cast<int>(route_y);
  request.rrr_iters = cfg.l_shape.gpugr_l_direction_rrr_iters;
  std::string backend = to_string(cfg.routability.gpugr_backend);
  if (backend == "auto") backend = "cpu_pr_mt";
  if (backend == "cuda") throw std::runtime_error("gpugr backend=cuda requested, but CUDA support is unavailable");
  request.backend = backend;
  request.bottom_routing_layer = cfg.routability.gpugr_bottom_routing_layer;
  request.top_routing_layer = cfg.routability.gpugr_top_routing_layer;
  request.clock_net_names = ops::collect_gpugr_clock_net_names(placedb);
  request.include_route_entries = !cfg.l_shape.soft_l_assignment && cfg.l_shape.l_direction_use_gpugr;
  ops::XplaceRouteResult result;
  if (hit) {
    result = context.parser_cache.run(request, node_names, node_lpos);
  } else {
    request.use_idb_design = true;
    result = parser_cache_enable ? context.parser_cache.run_from_idb(request, node_names, node_lpos)
                                 : ops::run_xplace_gpugr(request);
  }

  // map_to_device and the per-direction split (float32 maps)
  auto capacity_map = result.maps.capacity_map.detach().to(pos.scalar_type());
  auto raw_wire_layer_map = result.maps.raw_wire_demand_map.detach().to(pos.scalar_type());
  auto fix_usage_layer_map = result.maps.fix_usage_map.detach().to(pos.scalar_type());
  auto total_demand_map = (result.maps.wire_demand_map + result.maps.via_demand_map).detach().to(pos.scalar_type());
  const bool physical_calibration = cfg.l_shape.l_shape_physical_calibration_flag;
  const int64_t start_layer = (physical_calibration && capacity_map.dim() == 3 && capacity_map.size(0) > 1) ? 1 : 0;
  auto [unused_sh, unused_sv, raw_wire_h, raw_wire_v] =
      split_gpugr_maps_by_direction(placedb, capacity_map, raw_wire_layer_map, start_layer);
  auto [supply_h, supply_v, demand_h, demand_v] =
      split_gpugr_maps_by_direction(placedb, capacity_map, total_demand_map, start_layer);
  auto [unused_fh, unused_fv, fix_usage_h, fix_usage_v] =
      split_gpugr_maps_by_direction(placedb, capacity_map, fix_usage_layer_map, start_layer);
  auto rs = [&](const torch::Tensor& map) {
    return resample_xy_map(map, l_shape_num_bins_x, l_shape_num_bins_y).to(pos.device(), pos.scalar_type());
  };
  LShapeInputs inputs;
  auto& t = inputs.targets;
  t.supply_map_h = rs(supply_h);
  t.supply_map_v = rs(supply_v);
  t.raw_wire_demand_map_h = rs(raw_wire_h);
  t.raw_wire_demand_map_v = rs(raw_wire_v);
  t.fix_usage_map_h = rs(fix_usage_h);
  t.fix_usage_map_v = rs(fix_usage_v);
  t.demand_map_h = rs(demand_h);
  t.demand_map_v = rs(demand_v);
  if (physical_calibration) {
    const double scale_h = static_cast<double>(std::max<int64_t>(route_y, 1))
                           / static_cast<double>(std::max<int64_t>(l_shape_num_bins_y, 1));
    const double scale_v = static_cast<double>(std::max<int64_t>(route_x, 1))
                           / static_cast<double>(std::max<int64_t>(l_shape_num_bins_x, 1));
    if (std::abs(scale_h - 1.0) > 1.0e-9) {
      t.supply_map_h = t.supply_map_h * scale_h;
      t.raw_wire_demand_map_h = t.raw_wire_demand_map_h * scale_h;
      t.fix_usage_map_h = t.fix_usage_map_h * scale_h;
      t.demand_map_h = t.demand_map_h * scale_h;
    }
    if (std::abs(scale_v - 1.0) > 1.0e-9) {
      t.supply_map_v = t.supply_map_v * scale_v;
      t.raw_wire_demand_map_v = t.raw_wire_demand_map_v * scale_v;
      t.fix_usage_map_v = t.fix_usage_map_v * scale_v;
      t.demand_map_v = t.demand_map_v * scale_v;
    }
    t.supply_map = t.supply_map_h + t.supply_map_v;
    t.raw_wire_demand_map = t.raw_wire_demand_map_h + t.raw_wire_demand_map_v;
    t.fix_usage_map = t.fix_usage_map_h + t.fix_usage_map_v;
    t.demand_map = t.demand_map_h + t.demand_map_v;
  } else {
    t.supply_map = rs(capacity_map.sum(0));
    t.raw_wire_demand_map = rs(raw_wire_layer_map.sum(0));
    t.fix_usage_map = rs(fix_usage_layer_map.sum(0));
    t.demand_map = rs(total_demand_map.sum(0));
  }
  t.supply_original = t.supply_map.clone();
  t.supply_original_h = t.supply_map_h.clone();
  t.supply_original_v = t.supply_map_v.clone();
  inputs.wire_width = resolve_l_shape_wire_width(placedb);
  inputs.route_entries = std::move(result.route_entries);
  return inputs;
}

LShapeInputs prepare_l_shape_inputs_from_native_gpugr(LShapeIterationContext& context, PlaceOptConfig& cfg,
                                                      MacroPlaceDB& placedb, PlaceObj& model,
                                                      const torch::Tensor& pos) {
  if (ops::sync_route_grid_to_autodmp(cfg, placedb)) {
    model.refresh_routability_operators();
    std::clog << "Rebuilt pin_utilization_map_op and adjust_node_area_op for the gpugr routing grid.\n";
  }
  const int64_t route_x = placedb.num_routing_grids_x;
  const int64_t route_y = placedb.num_routing_grids_y;
  const int64_t l_shape_num_bins_x = cfg.geometry.num_bins_x;
  const int64_t l_shape_num_bins_y = cfg.geometry.num_bins_y;
  const bool physical_calibration = cfg.l_shape.l_shape_physical_calibration_flag;
  const bool skip_m1_route = cfg.routability.gpugr_area_adjust_skip_m1_route;

  if (!placedb.native_gpugr || placedb.native_gpugr->device() != pos.device()) {
    placedb.native_gpugr = std::make_shared<ops::native_gpugr::NativeGPUGR>(cfg, placedb, pos.device());
  } else {
    placedb.native_gpugr->update_config(cfg);
  }

  auto& steiner_topo_op = *context.op_collections.steiner_topo_op;
  auto gear1 = placedb.native_gpugr->run_gear1_dgr(
      pos, static_cast<int32_t>(route_x), static_cast<int32_t>(route_y),
      torch::Tensor(), &steiner_topo_op, &context.data_collections,
      std::nullopt, skip_m1_route);

  const auto& nmaps = gear1.maps;
  auto capacity_map = nmaps.capacity_map.detach().to(pos.scalar_type());
  auto raw_wire_layer_map = nmaps.raw_wire_demand_map.detach().to(pos.scalar_type());
  auto fix_usage_layer_map = nmaps.fix_usage_map.detach().to(pos.scalar_type());
  auto total_demand_map = (nmaps.wire_demand_map + nmaps.via_demand_map).detach().to(pos.scalar_type());

  const int64_t num_layers = capacity_map.size(0);
  const int64_t start_layer = (physical_calibration && capacity_map.dim() == 3 && num_layers > 1) ? 1 : 0;
  // Split using true physical m1direction from NativeGPUGR (0 = M1 is H, 1 = M1 is V)
  int64_t h_id = nmaps.m1direction ? 1 : 0;
  int64_t v_id = nmaps.m1direction ? 0 : 1;
  if (start_layer > 0) {
    if (h_id == 0) h_id += 2;
    if (v_id == 0) v_id += 2;
  }
  auto sum_step2 = [num_layers](const torch::Tensor& m, int64_t start) {
    if (start >= num_layers) return torch::zeros_like(m[0]);
    return m.slice(0, start, num_layers, 2).sum(0);
  };

  auto supply_h = sum_step2(capacity_map, h_id);
  auto supply_v = sum_step2(capacity_map, v_id);
  auto raw_wire_h = sum_step2(raw_wire_layer_map, h_id);
  auto raw_wire_v = sum_step2(raw_wire_layer_map, v_id);
  auto fix_usage_h = sum_step2(fix_usage_layer_map, h_id);
  auto fix_usage_v = sum_step2(fix_usage_layer_map, v_id);
  auto demand_h = sum_step2(total_demand_map, h_id);
  auto demand_v = sum_step2(total_demand_map, v_id);

  auto rs = [&](const torch::Tensor& map) {
    return resample_xy_map(map, l_shape_num_bins_x, l_shape_num_bins_y).to(pos.device(), pos.scalar_type());
  };

  LShapeInputs inputs;
  auto& t = inputs.targets;
  t.supply_map_h = rs(supply_h);
  t.supply_map_v = rs(supply_v);
  t.raw_wire_demand_map_h = rs(raw_wire_h);
  t.raw_wire_demand_map_v = rs(raw_wire_v);
  t.fix_usage_map_h = rs(fix_usage_h);
  t.fix_usage_map_v = rs(fix_usage_v);
  t.demand_map_h = rs(demand_h);
  t.demand_map_v = rs(demand_v);

  if (physical_calibration) {
    const double scale_h = static_cast<double>(std::max<int64_t>(route_y, 1))
                           / static_cast<double>(std::max<int64_t>(l_shape_num_bins_y, 1));
    const double scale_v = static_cast<double>(std::max<int64_t>(route_x, 1))
                           / static_cast<double>(std::max<int64_t>(l_shape_num_bins_x, 1));
    if (std::abs(scale_h - 1.0) > 1.0e-9) {
      t.supply_map_h = t.supply_map_h * scale_h;
      t.raw_wire_demand_map_h = t.raw_wire_demand_map_h * scale_h;
      t.fix_usage_map_h = t.fix_usage_map_h * scale_h;
      t.demand_map_h = t.demand_map_h * scale_h;
    }
    if (std::abs(scale_v - 1.0) > 1.0e-9) {
      t.supply_map_v = t.supply_map_v * scale_v;
      t.raw_wire_demand_map_v = t.raw_wire_demand_map_v * scale_v;
      t.fix_usage_map_v = t.fix_usage_map_v * scale_v;
      t.demand_map_v = t.demand_map_v * scale_v;
    }
    t.supply_map = t.supply_map_h + t.supply_map_v;
    t.raw_wire_demand_map = t.raw_wire_demand_map_h + t.raw_wire_demand_map_v;
    t.fix_usage_map = t.fix_usage_map_h + t.fix_usage_map_v;
    t.demand_map = t.demand_map_h + t.demand_map_v;
  } else {
    t.supply_map = rs(capacity_map.sum(0));
    t.raw_wire_demand_map = rs(raw_wire_layer_map.sum(0));
    t.fix_usage_map = rs(fix_usage_layer_map.sum(0));
    t.demand_map = rs(total_demand_map.sum(0));
  }
  t.supply_original = t.supply_map.clone();
  t.supply_original_h = t.supply_map_h.clone();
  t.supply_original_v = t.supply_map_v.clone();
  inputs.wire_width = resolve_l_shape_wire_width(placedb);
  std::clog << "native_gpugr (" << (pos.is_cuda() ? "cuda" : "cpu")
            << ") gear1 L-shape refresh: grid=" << route_x << "x" << route_y
            << " #OvflNets=" << static_cast<int64_t>(gear1.metrics["num_overflow_nets"])
            << " EstShorts=" << gear1.metrics["gr_est_shorts"]
            << " time=" << gear1.metrics["elapsed_sec"] << "s\n";
  return inputs;
}

/// resolve_l_directions_for_l_shape with gpugr route entries
void resolve_l_directions(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, ops::SteinerTopo& steiner_topo_op,
                          const std::vector<ops::XplaceNetRoute>& route_entries) {
  if (!steiner_topo_op.l_direction_resolver) {
    steiner_topo_op.l_direction_resolver = std::make_shared<ops::EGRLDirectionResolver>(placedb, cfg);
    std::clog << "L direction resolver initialized\n";
  }
  if (!cfg.l_shape.l_direction_use_gpugr) unsupported("L directions from the EGR guide");
  // resolve_l_directions_from_gpugr
  steiner_topo_op.l_direction_resolver->parse_gpugr_route_entries(route_entries);
  steiner_topo_op.edge_l_directions = steiner_topo_op.l_direction_resolver->resolve_l_directions(steiner_topo_op);
}

/// prepare_flute_topology (topology_prepared is false on this path)
void prepare_flute_topology(LShapeIterationContext& context, const torch::Tensor& pos) {
  auto& topo = *context.op_collections.steiner_topo_op;
  torch::NoGradGuard no_grad;
  auto pin_pos = (*context.op_collections.pin_pos_op)(pos).detach().cpu().contiguous();
  if (topo.topology_frozen()) {
    auto [nx, ny] = topo(pin_pos);
    topo.newx = std::move(nx);
    topo.newy = std::move(ny);
  } else {
    topo.rebuild_tree(pin_pos, /*resolve_l_directions=*/false);
  }
}

void deactivate_l_shape(PlaceObj& model) {
  model.use_l_shape_routability = false;
  model.enable_l_shape_routability = false;
  model.reset_l_shape_weight_state();
  model.l_shape_auto_disabled = false;
}

void reset_reenable_progress(PlaceObj& model) {
  model.l_shape_reenable_descend_streak = 0;
  model.l_shape_reenable_last_overflow.reset();
}

/// LShapePolicy.maybe_pause_for_overflow
void maybe_pause_for_overflow(const PlaceOptConfig& cfg, PlaceObj& model, double current_overflow, int64_t iteration,
                              bool keep_during_inflation_override = false) {
  if (cfg.l_shape.l_shape_keep_during_inflation || keep_during_inflation_override) return;
  if (!model.use_l_shape_routability && !model.enable_l_shape_routability) return;
  const double threshold = model.l_shape_reenable_threshold;
  if (current_overflow >= threshold) {
    deactivate_l_shape(model);
    reset_reenable_progress(model);
    model.l_shape_paused_for_inflation = true;
    std::clog << "L-shape paused due to high overflow " << current_overflow << " >= " << threshold
              << " at iteration " << iteration << "\n";
  }
}

/// LShapePolicy.maybe_reenable (including Tier-1 inflation recovery gate & auto-activation)
void maybe_reenable(const PlaceOptConfig& cfg, PlaceObj& model, double current_overflow, int64_t iteration,
                    std::optional<double> current_hpwl, std::optional<double> current_max_density,
                    int64_t infla_done) {
  if (model.enable_l_shape_routability) return;
  if (model.l_shape_auto_disabled || model.l_shape_ratio_guard_disabled || model.l_shape_inflation_guard_disabled) return;
  const double threshold = model.l_shape_reenable_threshold;
  if (model.l_shape_inflation_paused) {
    const double cur_dw = model.density_weight.defined() ? model.density_weight.detach().mean().item<double>() : 0.0;
    if (cfg.l_shape.l_shape_auto_activation_flag) {
      auto decision = should_auto_resume_l_shape_after_inflation(cfg, model, current_overflow, current_max_density);
      model.l_shape_inflation_bounce_peak = decision.bounce_peak;
      model.l_shape_inflation_pause_last_overflow = current_overflow;
      model.l_shape_inflation_pause_descend_streak = decision.descend_streak;
      if (decision.resume) {
        model.enable_l_shape_routability = true;
        model.l_shape_inflation_paused = false;
        model.l_shape_active_since_iter = iteration;
        model.inflation_auto_act_state.reset();
        std::clog << "Resuming L-shape after post-inflation overlap recovery at iter " << iteration
                  << " (overflow=" << current_overflow << ", bounce_peak=" << decision.bounce_peak
                  << ", ov_drop_W=" << decision.ov_drop << ", density_weight=" << cur_dw
                  << ", descend_streak=" << decision.descend_streak << ", reason=" << decision.reason << ")\n";
      }
    } else {
      const double infla_ov_floor = cfg.routability.node_area_adjust_overflow + 0.02;
      auto decision = should_resume_l_shape_after_inflation(
          current_overflow, cur_dw, model.l_shape_activation_density_weight, threshold,
          model.l_shape_inflation_pause_last_overflow, model.l_shape_inflation_pause_descend_streak, infla_ov_floor);
      model.l_shape_inflation_pause_last_overflow = decision.last_overflow;
      model.l_shape_inflation_pause_descend_streak = decision.descend_streak;
      if (decision.resume) {
        model.enable_l_shape_routability = true;
        model.l_shape_inflation_paused = false;
        model.l_shape_active_since_iter = iteration;
        model.inflation_auto_act_state.reset();
        std::clog << "Resuming L-shape after post-inflation overlap recovery at iter " << iteration
                  << " (overflow=" << current_overflow << " < threshold=" << threshold
                  << ", density_weight=" << cur_dw << ", descend_streak=" << decision.descend_streak << ")\n";
      }
    }
    return;
  }
  if (model.l_shape_reenable_count <= 0 && !model.l_shape_paused_for_inflation) {
    const double cur_dw = model.density_weight.defined() ? model.density_weight.detach().mean().item<double>() : 0.0;
    const bool use_auto_act = cfg.l_shape.l_shape_auto_activation_flag || threshold <= 0.0;
    bool do_activate = false;
    std::string act_reason = "fixed_threshold";
    if (use_auto_act) {
      auto decision = should_auto_activate_l_shape_routability(
          cfg, model, current_overflow, current_hpwl, current_max_density, cur_dw, infla_done);
      do_activate = decision.activate;
      act_reason = decision.reason;
      if (do_activate) {
        double auto_resume_thr = 0.0;
        if (cfg.routability.inflation_auto_activation_flag) {
          auto_resume_thr = std::max(current_overflow, cfg.gp.stop_overflow);
        } else {
          const double infla_ov_floor = cfg.routability.node_area_adjust_overflow + 0.02;
          auto_resume_thr = std::max(current_overflow, infla_ov_floor + 0.03);
        }
        model.l_shape_reenable_threshold_base = auto_resume_thr;
        model.l_shape_reenable_threshold = auto_resume_thr;
        std::clog << "[L-Shape AutoAct] Activated diff at iter " << iteration
                  << ": overflow=" << current_overflow << ", ov_drop_W=" << decision.ov_drop
                  << " (peak=" << decision.peak_drop << "), resume_thr=" << auto_resume_thr
                  << ", reason=" << act_reason << "\n";
      }
    } else {
      do_activate = current_overflow < threshold;
    }
    if (do_activate) {
      model.enable_l_shape_routability = true;
      model.l_shape_activation_overflow = current_overflow;
      model.l_shape_activation_iteration = iteration;
      model.l_shape_active_since_iter = iteration;
      model.inflation_auto_act_state.reset();
      model.l_shape_activation_max_density = current_max_density;
      model.l_shape_activation_reason = act_reason;
      if (!model.l_shape_activation_density_weight && std::isfinite(cur_dw) && cur_dw > 0.0) {
        model.l_shape_activation_density_weight = cur_dw;
      }
    }
    return;
  }
  int64_t descend_streak = model.l_shape_reenable_descend_streak;
  if (model.l_shape_reenable_last_overflow && std::isfinite(*model.l_shape_reenable_last_overflow)
      && current_overflow < *model.l_shape_reenable_last_overflow - 1e-6) {
    descend_streak += 1;
  } else {
    descend_streak = 0;
  }
  model.l_shape_reenable_last_overflow = current_overflow;
  model.l_shape_reenable_descend_streak = descend_streak;
  if (descend_streak >= 5 && current_overflow < threshold) {
    model.enable_l_shape_routability = true;
    model.l_shape_paused_for_inflation = false;
  }
}

/// LShapePolicy.update_overflow_target (no auto-disable)
void update_overflow_target(const PlaceOptConfig& cfg, PlaceObj& model, double overflow_ratio,
                            std::optional<double> ratio_max_override = std::nullopt) {
  const double beta = std::max(0.0, std::min(0.999, cfg.l_shape.l_shape_overflow_ema_beta));
  if (!model.l_shape_overflow_ema) {
    model.l_shape_overflow_ema = overflow_ratio;
    model.l_shape_overflow_last = overflow_ratio;
    return;
  }
  const double prev_ema = *model.l_shape_overflow_ema;
  const double ema = beta * prev_ema + (1.0 - beta) * overflow_ratio;
  const double delta = ema - prev_ema;
  model.l_shape_overflow_last = overflow_ratio;
  model.l_shape_overflow_ema = ema;
  const double deadband = cfg.l_shape.l_shape_overflow_deadband;
  if (std::abs(delta) > deadband) {
    const double k = cfg.l_shape.l_shape_overflow_update_k;
    const double old_ratio = model.l_shape_grad_target_ratio;
    double ratio_min = cfg.l_shape.l_shape_grad_target_ratio_min;
    double ratio_max = ratio_max_override.value_or(cfg.l_shape.l_shape_grad_target_ratio_max);
    if (ratio_min > ratio_max) std::swap(ratio_min, ratio_max);
    double new_ratio = old_ratio * std::exp(k * delta);
    model.l_shape_grad_target_ratio = std::max(ratio_min, std::min(ratio_max, new_ratio));
  }
  if (cfg.l_shape.l_shape_auto_disable_flag) unsupported("l_shape_auto_disable_flag");
}

/// l_shape_overflow_update.update_overflow (H/V split on the potential's maps)
void update_overflow(const PlaceOptConfig& cfg, PlaceObj& model, const torch::Tensor& pos, EvalMetrics& cur_metric,
                     std::optional<double> ratio_max_override = std::nullopt) {
  if (!cfg.l_shape.l_shape_overflow_update_flag) return;
  torch::NoGradGuard no_grad;
  auto& op = *model.l_shape_routability_op;
  auto [density_map, density_map_h, density_map_v] =
      op.get_density_map(pos, *model.op_collections().steiner_topo_op, *model.op_collections().pin_pos_op);
  if (!density_map_h.defined() || !density_map_v.defined()) unsupported("L-shape overflow without H/V density maps");
  const double overflow_ratio = compute_l_shape_overflow_ratio(*op.density_op, density_map_h, density_map_v);
  (void)cur_metric;
  update_overflow_target(cfg, model, overflow_ratio, ratio_max_override);
}

}  // namespace

double compute_l_shape_overflow_ratio(const ops::LShapeElectricPotential& density_op,
                                      const torch::Tensor& density_map_h,
                                      const torch::Tensor& density_map_v) {
  torch::NoGradGuard no_grad;
  const auto& t = density_op.targets;
  const double bin_area = density_op.bin_size_x * density_op.bin_size_y;
  auto fix_h = t.fix_usage_map_h.clamp_min(0.0);
  auto fix_v = t.fix_usage_map_v.clamp_min(0.0);
  if (density_op.clamp_initial_density_to_capacity) {
    fix_h = torch::minimum(fix_h, t.supply_original_h.clamp_min(0.0));
    fix_v = torch::minimum(fix_v, t.supply_original_v.clamp_min(0.0));
  }
  auto occupancy_h = density_map_h / bin_area + fix_h;
  auto occupancy_v = density_map_v / bin_area + fix_v;
  auto overflow_h = (occupancy_h - t.supply_original_h).clamp_min(0.0);
  auto overflow_v = (occupancy_v - t.supply_original_v).clamp_min(0.0);
  return ((overflow_h.sum() + overflow_v.sum()) /
          (t.supply_original_h.sum() + t.supply_original_v.sum()).clamp_min(1e-12))
      .item<double>();
}

void record_l_shape_ggr_reference_state(PlaceObj& model, const MacroPlaceDB& placedb,
                                        const PlaceDataCollection& data, const torch::Tensor& pos,
                                        int64_t iteration) {
  if (!pos.defined()) return;
  torch::NoGradGuard no_grad;
  auto [xc, yc] = compute_movable_centers_xy(placedb, data, pos);
  model.l_shape_ggr_ref_centers = {xc.detach().clone(), yc.detach().clone()};
  model.l_shape_ggr_ref_weights = torch::Tensor();
  model.l_shape_last_topo_refresh_iter = iteration;
  model.l_shape_ggr_refresh_count += 1;
}

DynamicRefreshDecision should_trigger_dynamic_l_shape_refresh(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, const PlaceDataCollection& data,
    PlaceObj& model, const torch::Tensor& pos, int64_t iteration, double current_overflow,
    int64_t infla_done) {
  const int64_t last_iter = model.l_shape_last_topo_refresh_iter;
  const int64_t dt = iteration - last_iter;
  if (!cfg.l_shape.l_shape_dynamic_ggr_trigger_flag) {
    const int64_t fixed_interval = std::max<int64_t>(cfg.l_shape.l_shape_update_interval, 1);
    return {dt >= fixed_interval, "fixed_interval", 0.0};
  }

  auto& ov_hist = model.l_shape_dynamic_ov_hist;
  ov_hist.push_back(current_overflow);
  if (ov_hist.size() > 128) {
    ov_hist.erase(ov_hist.begin(), ov_hist.end() - 128);
  }

  if (last_iter < 0 || !model.l_shape_ggr_ref_centers) {
    return {true, "forced_or_init", std::numeric_limits<double>::infinity()};
  }

  const int64_t num_mov = placedb.num_movable_nodes();
  if (!model.l_shape_ggr_ref_weights.defined() && model.last_l_shape_mov_raw_grad_norm.defined()
      && model.last_l_shape_mov_raw_grad_norm.numel() == num_mov) {
    const double g_sum = model.last_l_shape_mov_raw_grad_norm.sum().item<double>();
    if (std::isfinite(g_sum) && g_sum > 1.0e-12) {
      model.l_shape_ggr_ref_weights = model.last_l_shape_mov_raw_grad_norm.detach().clone();
    }
  }

  const int64_t al_interval = std::max<int64_t>(cfg.l_shape.l_shape_al_update_interval, 1);
  const int64_t min_settle_steps = 2 * al_interval;
  if (dt < min_settle_steps) {
    return {false, "al_settling", 0.0};
  }

  const bool has_route_infla = has_pending_route_inflation(cfg, infla_done);
  const std::size_t lookback_idx =
      ov_hist.size() > static_cast<std::size_t>(min_settle_steps)
          ? ov_hist.size() - 1 - static_cast<std::size_t>(min_settle_steps)
          : 0;
  const double ov_drop_horizon = std::max(ov_hist[lookback_idx] - current_overflow, 0.01);
  const double stop_ov = cfg.gp.stop_overflow;
  if (has_route_infla && std::isfinite(current_overflow)) {
    if (cfg.routability.inflation_auto_activation_flag) {
      if (static_cast<int64_t>(ov_hist.size()) >= min_settle_steps
          && current_overflow <= stop_ov + 3.0 * ov_drop_horizon) {
        return {false, "coalesce_pre_inflation", 0.0};
      }
    } else {
      const double ov_trig = cfg.routability.node_area_adjust_overflow;
      if (current_overflow <= ov_trig + ov_drop_horizon) {
        return {false, "coalesce_pre_inflation", 0.0};
      }
    }
  } else if (std::isfinite(current_overflow) && static_cast<int64_t>(ov_hist.size()) >= min_settle_steps) {
    if (current_overflow <= stop_ov + ov_drop_horizon) {
      return {false, "coalesce_pre_legalize", 0.0};
    }
  }

  double d_gcell = 0.0;
  {
    torch::NoGradGuard no_grad;
    auto [xc_cur, yc_cur] = compute_movable_centers_xy(placedb, data, pos);
    const auto& [xc_ref, yc_ref] = *model.l_shape_ggr_ref_centers;
    int64_t route_nx = std::max<int64_t>(placedb.num_routing_grids_x, 0);
    int64_t route_ny = std::max<int64_t>(placedb.num_routing_grids_y, 0);
    if (route_nx <= 0 || route_ny <= 0) {
      route_nx = std::max<int64_t>(cfg.routability.route_num_bins_x, 1);
      route_ny = std::max<int64_t>(cfg.routability.route_num_bins_y, 1);
    }
    const double gcell_w = std::max((placedb.xh - placedb.xl) / static_cast<double>(std::max<int64_t>(route_nx, 1)), 1.0e-12);
    const double gcell_h = std::max((placedb.yh - placedb.yl) / static_cast<double>(std::max<int64_t>(route_ny, 1)), 1.0e-12);
    auto dx_g = (xc_cur - xc_ref.to(xc_cur.options())) / gcell_w;
    auto dy_g = (yc_cur - yc_ref.to(yc_cur.options())) / gcell_h;
    auto u2 = dx_g * dx_g + dy_g * dy_g;

    torch::Tensor weights = model.l_shape_ggr_ref_weights;
    if (!weights.defined() || weights.numel() != u2.numel()) {
      weights = model.last_l_shape_mov_raw_grad_norm;
    }
    double w_sum = (weights.defined() && weights.numel() == u2.numel()) ? weights.sum().item<double>() : 0.0;
    if (!std::isfinite(w_sum) || w_sum <= 1.0e-12) {
      if (data.geom.pin_weights.defined() && data.geom.pin_weights.numel() >= u2.numel()) {
        weights = data.geom.pin_weights.slice(0, 0, u2.numel()).to(u2.options()).clamp_min(1.0);
      } else {
        weights = torch::ones_like(u2);
      }
      w_sum = std::max(weights.sum().item<double>(), 1.0e-12);
    } else {
      weights = weights.to(u2.options());
    }
    d_gcell = std::sqrt(std::max((weights * u2).sum().item<double>() / w_sum, 0.0));
  }
  if (d_gcell >= 1.0) {
    return {true, "gcell_trust_region", d_gcell};
  }
  return {false, "within_trust_region", d_gcell};
}

bool check_and_commit_l_shape_refresh(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, const PlaceDataCollection& data,
    PlaceObj& model, const torch::Tensor& pos, int64_t iteration, double current_overflow,
    int64_t infla_done) {
  const int64_t prev_refresh_iter = model.l_shape_last_topo_refresh_iter;
  auto decision = should_trigger_dynamic_l_shape_refresh(
      cfg, placedb, data, model, pos, iteration, current_overflow, infla_done);
  if (!decision.trigger) return false;
  const int64_t dt_since_last = iteration - prev_refresh_iter;
  record_l_shape_ggr_reference_state(model, placedb, data, pos, iteration);
  if (cfg.l_shape.l_shape_dynamic_ggr_trigger_flag) {
    std::clog << "Dynamic L-shape refresh #" << model.l_shape_ggr_refresh_count
              << " triggered at iter " << iteration << " (reason=" << decision.reason
              << ", dt=" << dt_since_last << ", D_gcell=" << decision.d_gcell
              << ", ov=" << current_overflow << ")\n";
  }
  return true;
}

AutoActivateDecision should_auto_activate_l_shape_routability(
    const PlaceOptConfig& cfg, PlaceObj& model, double current_overflow,
    std::optional<double> current_hpwl, std::optional<double> current_max_density,
    std::optional<double> current_density_weight, int64_t infla_done) {
  if (!std::isfinite(current_overflow)) return {false, "invalid_overflow", 0.0, 0.0};
  const int64_t al_interval = std::max<int64_t>(cfg.l_shape.l_shape_al_update_interval, 1);
  const int64_t settle_w = 2 * al_interval;

  if (!model.l_shape_auto_act_state) model.l_shape_auto_act_state.emplace();
  auto& state = *model.l_shape_auto_act_state;
  auto& hist = state.hist;

  const bool has_hpwl = current_hpwl && std::isfinite(*current_hpwl);
  const std::optional<double> hpwl_val = has_hpwl ? current_hpwl : std::nullopt;
  const bool has_md = current_max_density && std::isfinite(*current_max_density);
  const std::optional<double> md_val = has_md ? current_max_density : std::nullopt;

  if (!hist.empty() && current_overflow < hist.back().ov - 1.0e-6) {
    state.desc_streak += 1;
  } else {
    if (!hist.empty() && current_overflow > hist.back().ov + 1.0e-4) {
      state.peak_drop = 0.0;
      state.decel_streak = 0;
      state.hpwl_turned_over = false;
    }
    state.desc_streak = 0;
  }

  if (has_hpwl) {
    if (*hpwl_val <= state.min_hpwl) {
      state.min_hpwl = *hpwl_val;
      state.in_expansion = false;
      state.hpwl_turned_over = false;
      state.peak_drop = 0.0;
      state.decel_streak = 0;
    } else if (static_cast<int64_t>(hist.size()) >= settle_w) {
      const auto& ref = hist[hist.size() - static_cast<std::size_t>(settle_w)];
      if (ref.hpwl && *hpwl_val > *ref.hpwl && current_overflow < ref.ov) {
        state.in_expansion = true;
      }
    }
  } else {
    state.in_expansion = true;
  }

  if (current_overflow >= 0.50) {
    state.peak_drop = 0.0;
    state.decel_streak = 0;
    state.hpwl_turned_over = false;
  }

  hist.push_back({hpwl_val, current_overflow, md_val});
  const std::size_t max_hist = static_cast<std::size_t>(std::max<int64_t>(4 * settle_w, 64));
  if (hist.size() > max_hist) {
    hist.erase(hist.begin(), hist.end() - static_cast<std::ptrdiff_t>(max_hist));
  }

  if (static_cast<int64_t>(hist.size()) <= settle_w || current_overflow >= 0.50) {
    return {false, "waiting_unpacked_expansion", 0.0, state.peak_drop};
  }

  const auto& prev = hist[hist.size() - 1 - static_cast<std::size_t>(settle_w)];
  if (prev.ov >= 0.50) {
    return {false, "waiting_unpacked_window", 0.0, state.peak_drop};
  }

  const double ov_drop = prev.ov - current_overflow;
  if (state.desc_streak < al_interval || ov_drop <= 0.0) {
    return {false, "waiting_monotonic_descent", ov_drop, state.peak_drop};
  }

  if (current_density_weight && model.l_shape_init_force_balance_dw
      && std::isfinite(*current_density_weight) && std::isfinite(*model.l_shape_init_force_balance_dw)
      && *model.l_shape_init_force_balance_dw > 0.0
      && *current_density_weight < *model.l_shape_init_force_balance_dw) {
    return {false, "waiting_force_balance", ov_drop, state.peak_drop};
  }

  bool md_settled = true;
  if (has_md) {
    double max_md = -std::numeric_limits<double>::infinity();
    bool any_md = false;
    for (std::size_t i = hist.size() - 1 - static_cast<std::size_t>(settle_w); i < hist.size(); ++i) {
      if (hist[i].md) {
        max_md = std::max(max_md, *hist[i].md);
        any_md = true;
      }
    }
    if (any_md) md_settled = (max_md - *md_val <= 1.0);
  }

  if (state.in_expansion) {
    if ((!has_hpwl || !prev.hpwl || *hpwl_val <= *prev.hpwl) && md_settled) {
      state.hpwl_turned_over = true;
    } else {
      state.hpwl_turned_over = false;
      if (ov_drop > state.peak_drop) state.peak_drop = ov_drop;
      state.decel_streak = 0;
    }
    if (state.hpwl_turned_over) {
      if (ov_drop > state.peak_drop) {
        state.peak_drop = ov_drop;
        state.decel_streak = 0;
      } else if (state.peak_drop > 0.0) {
        state.decel_streak += 1;
      }
    }
    if (state.hpwl_turned_over && state.peak_drop > 0.0 && state.decel_streak >= al_interval) {
      return {true, "hpwl_settle+scurve_inflect", ov_drop, state.peak_drop};
    }
  }

  if (!state.in_expansion && (state.desc_streak < settle_w || !md_settled)) {
    return {false, "waiting_unpacked_expansion", ov_drop, state.peak_drop};
  }

  const bool has_route_infla = has_pending_route_inflation(cfg, infla_done);
  const double stop_ov = cfg.gp.stop_overflow;
  if (has_route_infla && cfg.routability.inflation_auto_activation_flag) {
    if (current_overflow <= stop_ov + 4.0 * std::max(ov_drop, 0.005)) {
      return {true, "pre_checkpoint_horizon", ov_drop, state.peak_drop};
    }
  } else {
    const double ov_floor_target = has_route_infla ? cfg.routability.node_area_adjust_overflow : stop_ov;
    if (current_overflow <= ov_floor_target + 2.0 * std::max(ov_drop, 0.01)) {
      return {true, "pre_checkpoint_horizon", ov_drop, state.peak_drop};
    }
  }

  return {false, "settling_pre_inflection", ov_drop, state.peak_drop};
}

ResumeDecision should_resume_l_shape_after_inflation(
    double current_overflow, double current_density_weight,
    std::optional<double> activation_density_weight, double overflow_threshold,
    std::optional<double> last_overflow, int64_t descend_streak, double deadman_overflow) {
  int64_t new_streak = descend_streak;
  if (last_overflow && std::isfinite(*last_overflow) && current_overflow < *last_overflow - 1.0e-6) {
    new_streak += 1;
  } else {
    new_streak = 0;
  }
  const bool dw_ok = !activation_density_weight || !std::isfinite(*activation_density_weight)
                     || *activation_density_weight <= 0.0 || current_density_weight >= *activation_density_weight;
  const bool resume =
      current_overflow < overflow_threshold && new_streak >= 3 && (dw_ok || current_overflow <= deadman_overflow);
  return {resume, current_overflow, new_streak};
}

AutoResumeDecision should_auto_resume_l_shape_after_inflation(
    const PlaceOptConfig& cfg, PlaceObj& model, double current_overflow,
    std::optional<double> current_max_density) {
  if (!std::isfinite(current_overflow)) return {false, "invalid_overflow", 0.0, current_overflow, 0};
  const int64_t al_interval = std::max<int64_t>(cfg.l_shape.l_shape_al_update_interval, 1);
  const int64_t settle_w = 2 * al_interval;
  const double stop_ov = cfg.gp.stop_overflow;
  const double start_ov = model.l_shape_inflation_start_overflow;

  if (!model.l_shape_post_infla_state) {
    PlaceObj::LShapePostInflaState init;
    init.bounce_peak = std::max(start_ov, current_overflow);
    model.l_shape_post_infla_state = std::move(init);
  }
  auto& state = *model.l_shape_post_infla_state;
  auto& hist = state.hist;

  const bool has_md = current_max_density && std::isfinite(*current_max_density);
  const std::optional<double> md_val = has_md ? current_max_density : std::nullopt;

  if (current_overflow > state.bounce_peak + 1.0e-4) {
    state.bounce_peak = current_overflow;
    state.passed_bounce = false;
    state.peak_drop = 0.0;
    state.decel_streak = 0;
  } else if (current_overflow < state.bounce_peak - 1.0e-4) {
    state.passed_bounce = true;
  }

  if (!hist.empty() && current_overflow < hist.back().ov - 1.0e-6) {
    state.desc_streak += 1;
  } else {
    if (!hist.empty() && current_overflow > hist.back().ov + 1.0e-4) {
      state.peak_drop = 0.0;
      state.decel_streak = 0;
    }
    state.desc_streak = 0;
  }

  if (current_overflow >= 0.50) {
    state.peak_drop = 0.0;
    state.decel_streak = 0;
  }

  hist.push_back({current_overflow, md_val});
  const std::size_t max_hist = static_cast<std::size_t>(std::max<int64_t>(4 * settle_w, 64));
  if (hist.size() > max_hist) {
    hist.erase(hist.begin(), hist.end() - static_cast<std::ptrdiff_t>(max_hist));
  }

  if (static_cast<int64_t>(hist.size()) <= settle_w || current_overflow >= 0.50) {
    return {false, "waiting_unpacked_bounce", 0.0, state.bounce_peak, state.desc_streak};
  }

  const double prev_ov = hist[hist.size() - 1 - static_cast<std::size_t>(settle_w)].ov;
  if (prev_ov >= 0.50) {
    return {false, "waiting_unpacked_window", 0.0, state.bounce_peak, state.desc_streak};
  }

  const double ov_drop = prev_ov - current_overflow;
  if (!state.passed_bounce || state.desc_streak < al_interval || ov_drop <= 0.0) {
    return {false, "waiting_bounce_descent", std::max(ov_drop, 0.0), state.bounce_peak, state.desc_streak};
  }

  bool md_settled = true;
  if (has_md) {
    double max_md = -std::numeric_limits<double>::infinity();
    bool any_md = false;
    for (std::size_t i = hist.size() - 1 - static_cast<std::size_t>(settle_w); i < hist.size(); ++i) {
      if (hist[i].md) {
        max_md = std::max(max_md, *hist[i].md);
        any_md = true;
      }
    }
    if (any_md) md_settled = (max_md - *md_val <= 1.0);
  }
  if (!md_settled) {
    return {false, "waiting_peak_bin_settling", ov_drop, state.bounce_peak, state.desc_streak};
  }

  if (ov_drop > state.peak_drop) {
    state.peak_drop = ov_drop;
    state.decel_streak = 0;
  } else if (state.peak_drop > 0.0) {
    state.decel_streak += 1;
  }

  if (state.peak_drop > 0.0 && state.decel_streak >= al_interval) {
    return {true, "bounce_scurve_inflect", ov_drop, state.bounce_peak, state.desc_streak};
  }

  const double floor_ov = std::max(start_ov, stop_ov);
  if (current_overflow <= floor_ov + 2.0 * std::max(ov_drop, 0.01)) {
    return {true, "bounce_pre_checkpoint_horizon", ov_drop, state.bounce_peak, state.desc_streak};
  }

  return {false, "settling_post_bounce", ov_drop, state.bounce_peak, state.desc_streak};
}

AutoInflationDecision should_auto_trigger_inflation(
    const PlaceOptConfig& cfg, PlaceObj& model, int64_t num_area_adjust,
    double current_overflow, std::optional<double> current_max_density, int64_t iteration) {
  if (!std::isfinite(current_overflow)) return {false, "invalid_overflow", 0.0, 0};
  const int64_t infla_limit = ops::routability::get_inflation_round_limit(cfg);
  if (num_area_adjust >= infla_limit) return {false, "round_limit", 0.0, 0};

  const int64_t al_interval = std::max<int64_t>(cfg.l_shape.l_shape_al_update_interval, 1);
  const int64_t settle_w = 2 * al_interval;
  const double stop_ov = cfg.gp.stop_overflow;
  const double target_dens = cfg.geometry.target_density;

  if (!model.inflation_auto_act_state) model.inflation_auto_act_state.emplace();
  auto& state = *model.inflation_auto_act_state;
  auto& hist = state.hist;

  const bool has_md = current_max_density && std::isfinite(*current_max_density);
  const std::optional<double> md_val = has_md ? current_max_density : std::nullopt;

  if (!hist.empty() && current_overflow < hist.back().ov - 1.0e-6) {
    state.desc_streak += 1;
  } else {
    state.desc_streak = 0;
  }

  hist.push_back({current_overflow, md_val});
  const std::size_t max_hist = static_cast<std::size_t>(std::max<int64_t>(4 * settle_w, 64));
  if (hist.size() > max_hist) {
    hist.erase(hist.begin(), hist.end() - static_cast<std::ptrdiff_t>(max_hist));
  }

  const int64_t dt_diff =
      model.l_shape_active_since_iter ? std::max<int64_t>(0, iteration - *model.l_shape_active_since_iter) : 0;

  if (static_cast<int64_t>(hist.size()) <= settle_w) {
    if (current_overflow <= stop_ov) return {true, "at_stop_overflow", 0.0, dt_diff};
    return {false, "warming_window", 0.0, dt_diff};
  }

  const double prev_ov = hist[hist.size() - 1 - static_cast<std::size_t>(settle_w)].ov;
  const double ov_drop = prev_ov - current_overflow;
  if (state.desc_streak < al_interval || ov_drop <= 0.0) {
    return {false, "waiting_monotonic_descent", std::max(ov_drop, 0.0), dt_diff};
  }

  if (current_overflow >= 0.50 || prev_ov >= 0.50) {
    return {false, "waiting_unpacked_window", ov_drop, dt_diff};
  }

  bool md_settled = true;
  if (has_md) {
    double max_md = -std::numeric_limits<double>::infinity();
    bool any_md = false;
    for (std::size_t i = hist.size() - 1 - static_cast<std::size_t>(settle_w); i < hist.size(); ++i) {
      if (hist[i].md) {
        max_md = std::max(max_md, *hist[i].md);
        any_md = true;
      }
    }
    if (any_md) md_settled = (max_md - *md_val <= 1.0);
  }
  if (!md_settled) {
    return {false, "waiting_peak_bin_settling", ov_drop, dt_diff};
  }

  if (current_overflow - ov_drop <= stop_ov || (has_md && *md_val <= target_dens)) {
    return {true, "pre_stop_safety", ov_drop, dt_diff};
  }

  const bool l_shape_expected = cfg.routability.routability_opt_flag && cfg.l_shape.l_shape_routability_flag
                                && !model.l_shape_auto_disabled && !model.l_shape_ratio_guard_disabled
                                && !model.l_shape_inflation_guard_disabled
                                && model.l_shape_grad_target_ratio > 1e-9;
  if (l_shape_expected) {
    if (!model.use_l_shape_routability || model.l_shape_inflation_paused) {
      return {false, "waiting_diff_active", ov_drop, dt_diff};
    }
    if (dt_diff < 2 * settle_w) {
      return {false, "waiting_diff_al_settling", ov_drop, dt_diff};
    }
  }

  if (current_overflow - 2.0 * ov_drop <= stop_ov) {
    return {true, "diff_settled+2w_horizon", ov_drop, dt_diff};
  }

  return {false, "above_2w_horizon", ov_drop, dt_diff};
}

void reset_l_shape_policy(const PlaceOptConfig& cfg, PlaceObj& model) {
  // reset_auto_disable_state
  model.l_shape_auto_disabled = false;
  // reset_reenable_state
  const double base = cfg.l_shape.l_shape_overflow_threshold;
  model.l_shape_reenable_threshold_base = base;
  model.l_shape_reenable_threshold = base;
  model.l_shape_reenable_count = 0;
  reset_reenable_progress(model);
  model.l_shape_ratio_guard_disabled = false;
  model.l_shape_inflation_guard_disabled = false;
  model.l_shape_paused_for_inflation = false;
  model.l_shape_inflation_paused = false;
  model.l_shape_activation_density_weight.reset();
  model.l_shape_activation_overflow.reset();
  model.l_shape_activation_iteration.reset();
  model.l_shape_activation_max_density.reset();
  model.l_shape_activation_reason.clear();
  model.l_shape_active_since_iter.reset();
  model.l_shape_auto_act_state.reset();
  model.l_shape_post_infla_state.reset();
  model.inflation_auto_act_state.reset();
  model.l_shape_inflation_pause_last_overflow.reset();
  model.l_shape_inflation_pause_descend_streak = 0;
  model.l_shape_ggr_ref_centers.reset();
  model.l_shape_ggr_ref_weights = torch::Tensor();
  model.last_l_shape_mov_raw_grad_norm = torch::Tensor();
  model.l_shape_last_topo_refresh_iter = -1000000;
  model.l_shape_ggr_refresh_count = 0;
  model.l_shape_dynamic_ov_hist.clear();
}

void disable_l_shape_for_inflation(const PlaceOptConfig& cfg, PlaceObj& model, int64_t inflation_round, bool force) {
  if (!force && !model.use_l_shape_routability && !model.enable_l_shape_routability) return;
  deactivate_l_shape(model);
  const double current_threshold = model.l_shape_reenable_threshold;
  double next_threshold = current_threshold;
  if (!cfg.discrete.timing_opt_enabled) {
    model.l_shape_reenable_count += 1;
    next_threshold = current_threshold * 0.7;
    model.l_shape_reenable_threshold = next_threshold;
  }
  reset_reenable_progress(model);
  if (cfg.discrete.timing_opt_enabled) {
    model.l_shape_reenable_threshold = model.l_shape_reenable_threshold_base;
    model.l_shape_reenable_count = 0;
    model.l_shape_paused_for_inflation = true;
    std::clog << "L-shape paused for inflation round " << inflation_round << "; resumes below "
              << model.l_shape_reenable_threshold_base << "\n";
  } else {
    model.l_shape_inflation_guard_disabled = true;
    std::clog << "L-shape disabled due to inflation (round " << inflation_round
              << ") and permanently disabled for the remaining placement\n";
  }
}

void pause_l_shape_for_inflation_recovery(const PlaceOptConfig& cfg, PlaceObj& model,
                                          int64_t inflation_round, double start_overflow) {
  model.use_l_shape_routability = false;
  model.enable_l_shape_routability = false;
  model.l_shape_inflation_paused = true;
  model.l_shape_inflation_start_overflow = start_overflow;
  model.l_shape_inflation_bounce_peak = start_overflow;
  model.l_shape_inflation_pause_last_overflow.reset();
  model.l_shape_inflation_pause_descend_streak = 0;
  model.l_shape_post_infla_state.reset();
  model.l_shape_last_topo_refresh_iter = -1000000;
  model.reset_l_shape_weight_state();
  const double resume_thr = model.l_shape_reenable_threshold;
  const double act_dw = model.l_shape_activation_density_weight.value_or(0.0);
  (void)cfg;
  std::clog << "L-shape temporarily paused after inflation round " << inflation_round
            << "; will resume once overflow < " << resume_thr
            << " (descending) and density_weight >= " << act_dw << "\n";
}

void update_l_shape_activation(const PlaceOptConfig& cfg, PlaceObj& model, double current_overflow, int64_t iteration,
                               std::optional<double> current_hpwl, std::optional<double> current_max_density,
                               int64_t infla_done) {
  maybe_pause_for_overflow(cfg, model, current_overflow, iteration);
  maybe_reenable(cfg, model, current_overflow, iteration, current_hpwl, current_max_density, infla_done);
}

bool update_l_shape_iteration(LShapeIterationContext& context, PlaceOptConfig& cfg, MacroPlaceDB& placedb, PlaceObj& model,
                              const torch::Tensor& pos, int64_t iteration, EvalMetrics& cur_metric, int64_t infla_done) {
  const double cur_ov = cur_metric.overflow[-1].item<double>();
  std::optional<double> cur_hpwl;
  if (cur_metric.hpwl.defined() && cur_metric.hpwl.numel() > 0) {
    cur_hpwl = cur_metric.hpwl.view({-1})[0].item<double>();
  }
  std::optional<double> cur_md;
  if (cur_metric.max_density.defined() && cur_metric.max_density.numel() > 0) {
    cur_md = cur_metric.max_density.view({-1})[-1].item<double>();
  }
  const bool use_fast_egr = cfg.routability.fast_egr_l_shape_flag;
  std::optional<double> adaptive_ratio_max;
  if (use_fast_egr) {
    if (const auto egr3d = ops::query_cached_exact_egr_congestion(placedb)) {
      // Silence 2D FastEGR L-shape on uncongested 3D ExactEgr dies so it does not
      // fight StarTdp timing attraction or create spurious 2D-vs-3D overflow; preserve
      // L-shape untouched on genuinely congested dies (e.g. floo, arm9).
      const bool egr3d_uncongested =
          (cur_ov <= 0.35) &&
          (egr3d->overflow_tracks <= 1.0 * egr3d->overflow_threshold) &&
          (egr3d->max_util <= 1.35);
      if (egr3d_uncongested) {
        if (model.l_shape_grad_target_ratio > 1e-9) {
          std::clog << "[ExactEGR-LShape] silenced 2D L-shape at iter " << iteration
                    << " (ovf_tracks=" << egr3d->overflow_tracks << " <= "
                    << egr3d->overflow_threshold << ", max_util=" << egr3d->max_util << ")\n";
        }
        model.l_shape_grad_target_ratio = 0.0;
        return false;
      }
      // Once silenced, only restore normal L-shape if real post-unpack congestion appears
      // (cur_ov <= 0.22), avoiding transient post-restart overlap blips.
      if (model.l_shape_grad_target_ratio <= 1e-9) {
        if (cur_ov <= 0.22 && egr3d->overflow_tracks > 2.0 * egr3d->overflow_threshold) {
          const double restored = std::max(0.0, std::min(cfg.l_shape.l_shape_grad_target_ratio_max,
                                                         cfg.l_shape.l_shape_grad_target_ratio));
          model.l_shape_grad_target_ratio = restored;
          std::clog << "[ExactEGR-LShape] restored L-shape ratio=" << restored
                    << " at iter " << iteration << " (ov=" << cur_ov
                    << ", ovf_tracks=" << egr3d->overflow_tracks
                    << ", max_util=" << egr3d->max_util << ")\n";
        } else {
          return false;
        }
      }
    }
  }
  maybe_pause_for_overflow(cfg, model, cur_ov, iteration, /*keep_during_inflation_override=*/false);
  maybe_reenable(cfg, model, cur_ov, iteration, cur_hpwl, cur_md, infla_done);
  if (cfg.l_shape.l_shape_use_ggr_topology) unsupported("l_shape_use_ggr_topology");
  if (cfg.l_shape.soft_l_assignment) unsupported("soft_l_assignment");
  if (!use_fast_egr && !cfg.l_shape.l_direction_use_gpugr) unsupported("L-shape inputs from iRT EGR");
  auto& steiner_topo_op = *context.op_collections.steiner_topo_op;
  const bool use_native_gpugr = cfg.routability.native_gpugr_flag;

  auto run_fast_egr_l_shape = [&](bool reset_history) -> LShapeInputs {
    prepare_flute_topology(context, pos);
    auto fegr = ops::prepare_fast_egr_l_shape_inputs(
        cfg, placedb, context.data_collections.geom.node_size_x, context.data_collections.geom.node_size_y,
        pos, steiner_topo_op, reset_history);
    steiner_topo_op.edge_l_directions = fegr.hard_l_dir;
    const PlaceOptConfig* cfg_ptr = &cfg;
    const MacroPlaceDB* db_ptr = &placedb;
    steiner_topo_op.external_l_direction_resolver = [cfg_ptr, db_ptr](ops::SteinerTopo& topo) {
      return ops::resolve_fast_egr_l_directions(*cfg_ptr, *db_ptr, topo);
    };
    LShapeInputs out;
    out.targets = std::move(fegr.targets);
    out.wire_width = resolve_l_shape_wire_width(placedb);
    return out;
  };

  if (model.enable_l_shape_routability && !model.use_l_shape_routability) {
    // first activation
    LShapeInputs inputs;
    if (use_fast_egr) {
      inputs = run_fast_egr_l_shape(/*reset_history=*/true);
    } else if (use_native_gpugr) {
      inputs = prepare_l_shape_inputs_from_native_gpugr(context, cfg, placedb, model, pos);
    } else {
      prepare_flute_topology(context, pos);
      inputs = prepare_l_shape_inputs_from_gpugr(context, cfg, placedb, model, pos);
      resolve_l_directions(cfg, placedb, steiner_topo_op, inputs.route_entries);
    }
    model.init_l_shape_routability(inputs.wire_width, cfg.geometry.num_bins_x, cfg.geometry.num_bins_y, inputs.targets);
    model.start_l_shape_weight_controller(iteration);
    // reset_overflow_state / reset_reenable_progress
    model.l_shape_overflow_ema.reset();
    model.l_shape_overflow_last.reset();
    reset_reenable_progress(model);
    record_l_shape_ggr_reference_state(model, placedb, context.data_collections, pos, iteration);
    std::clog << "L-shape routability enabled at iteration " << iteration << "\n";
    return true;
  }
  const int64_t update_interval = std::max<int64_t>(cfg.l_shape.l_shape_update_interval, 1);
  bool should_refresh = false;
  if (model.use_l_shape_routability) {
    if (cfg.l_shape.l_shape_dynamic_ggr_trigger_flag) {
      should_refresh = check_and_commit_l_shape_refresh(
          cfg, placedb, context.data_collections, model, pos, iteration, cur_ov, infla_done);
    } else if (iteration % update_interval == 0) {
      should_refresh = true;
      record_l_shape_ggr_reference_state(model, placedb, context.data_collections, pos, iteration);
    }
  }
  if (should_refresh) {
    model.l_shape_routability_op->segment_builder->reset_cache();
    LShapeInputs inputs;
    if (use_fast_egr) {
      inputs = run_fast_egr_l_shape(/*reset_history=*/false);
    } else if (use_native_gpugr) {
      inputs = prepare_l_shape_inputs_from_native_gpugr(context, cfg, placedb, model, pos);
    } else {
      prepare_flute_topology(context, pos);
      inputs = prepare_l_shape_inputs_from_gpugr(context, cfg, placedb, model, pos);
      resolve_l_directions(cfg, placedb, steiner_topo_op, inputs.route_entries);
    }
    model.l_shape_routability_op->update_targets(inputs.targets);
    update_overflow(cfg, model, pos, cur_metric, adaptive_ratio_max);
    return true;
  }
  return false;
}

}  // namespace ecc_placeopt::flows
