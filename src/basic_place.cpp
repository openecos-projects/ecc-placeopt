// Port of dreamplace/BasicPlace.py, placement-only part:
//   FloorplanInfo                                  BasicPlace.py:228-252
//   PlaceDataCollection.__init__                   BasicPlace.py:275-594
//   bin_center_x_padded / bin_center_y_padded      BasicPlace.py:1070-1130
//   BasicPlace.__init__ overflow reference         BasicPlace.py:1641-1661
//   _initialize_fresh_init_pos (no fence regions)  BasicPlace.py:1476-1622
//   BasicPlace.__init__ pos, data and GP ops       BasicPlace.py:1623-1922
//   build_pin_pos/move_boundary/hpwl/pws/rsmt_wl   BasicPlace.py:1933-2102
//   build_draw_placement / plot / next_plot_filename BasicPlace.py:174-224, 2635-2684
// Tensors are built with the same torch calls so dtype, rounding and sort
// order match Python.

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/numpy_compat.h>
#include <ecc_placeopt/ops/draw_place/draw_place.h>
#include <ecc_placeopt/ops/hpwl/hpwl.h>
#include <ecc_placeopt/ops/star_tdp/lcb_ff_clock.h>
#include <ecc_placeopt/ops/move_boundary/move_boundary.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/pin_weight_sum/pin_weight_sum.h>
#include <ecc_placeopt/ops/rmst_wl/rmst_wl.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <torch/cuda.h>
#if ECC_PLACEOPT_HAS_CUDA
#include <c10/cuda/CUDAFunctions.h>
#endif

namespace ecc_placeopt {

using Real = MacroPlaceDB::Real;

namespace {

template <typename T>
torch::Tensor from_vector(const std::vector<T>& values, torch::Dtype dtype) {
  return torch::from_blob(const_cast<T*>(values.data()), {static_cast<int64_t>(values.size())}, dtype).clone();
}

torch::Tensor from_bools(const std::vector<bool>& values) {
  auto out = torch::zeros({static_cast<int64_t>(values.size())}, torch::kBool);
  auto* data = out.data_ptr<bool>();
  for (std::size_t i = 0; i < values.size(); ++i) data[i] = values[i];
  return out;
}

/// torch.from_numpy(array)
torch::Tensor from_nd(const NdArray<int32_t>& a) { return from_vector(a.data, torch::kInt32).reshape(a.shape); }
torch::Tensor from_nd(const NdArray<float>& a) { return from_vector(a.data, torch::kFloat32).reshape(a.shape); }
torch::Tensor from_nd(const NdArray<bool>& a) { return from_bools(a.data).reshape(a.shape); }

}  // namespace

void LutTensors::to_device_(torch::Device device) {
  for (auto* t : {&flat_luts_values, &flat_luts_trans_table, &flat_luts_cap_table, &flat_luts_dim}) {
    if (t->defined()) *t = t->to(device);
  }
}

void LutTensors::cast_floating_point_(torch::ScalarType dtype) {
  for (auto* t : {&flat_luts_values, &flat_luts_trans_table, &flat_luts_cap_table}) {
    if (t->defined() && t->is_floating_point()) *t = t->to(dtype);
  }
}

void ArcLutBank::to_device_(torch::Device device) {
  for_each([&](const char*, LutTensors& luts) { luts.to_device_(device); });
}

void ArcLutBank::cast_floating_point_(torch::ScalarType dtype) {
  for_each([&](const char*, LutTensors& luts) { luts.cast_floating_point_(dtype); });
}

namespace {

template <typename Data, typename Fn>
void visit_place_data_fields(Data& d, Fn&& fn) {
  auto visit = [&](std::string_view name, auto& t) {
    if (t.defined()) fn(name, t);
  };
  // GeometryTensors (25)
  visit("node_size_x", d.geom.node_size_x);
  visit("node_size_y", d.geom.node_size_y);
  visit("node_areas", d.geom.node_areas);
  visit("original_node_size_x", d.geom.original_node_size_x);
  visit("original_node_size_y", d.geom.original_node_size_y);
  visit("pin_offset_x", d.geom.pin_offset_x);
  visit("pin_offset_y", d.geom.pin_offset_y);
  visit("original_pin_offset_x", d.geom.original_pin_offset_x);
  visit("original_pin_offset_y", d.geom.original_pin_offset_y);
  visit("row_is_fs", d.geom.row_is_fs);
  visit("node_is_fs", d.geom.node_is_fs);
  visit("target_density", d.geom.target_density);
  visit("original_target_density", d.geom.original_target_density);
  visit("unit_pin_capacity", d.geom.unit_pin_capacity);
  visit("movable_macro_mask", d.geom.movable_macro_mask);
  visit("movable_macro_pins", d.geom.movable_macro_pins);
  visit("fixed_macro_mask", d.geom.fixed_macro_mask);
  visit("m2_pg_rail_density_boxes", d.geom.m2_pg_rail_density_boxes);
  visit("m2_pg_rail_boxes", d.geom.m2_pg_rail_boxes);
  visit("flat_region_boxes", d.geom.flat_region_boxes);
  visit("flat_region_boxes_start", d.geom.flat_region_boxes_start);
  visit("node2fence_region_map", d.geom.node2fence_region_map);
  visit("sorted_node_map", d.geom.sorted_node_map);
  visit("num_pins_in_nodes", d.geom.num_pins_in_nodes);
  visit("pin_weights", d.geom.pin_weights);
  visit("initial_horizontal_utilization_map", d.geom.initial_horizontal_utilization_map);
  visit("initial_vertical_utilization_map", d.geom.initial_vertical_utilization_map);
  // ConnectivityCsrTensors (19)
  visit("pin2node_map", d.conn.pin2node_map);
  visit("flat_node2pin_map", d.conn.flat_node2pin_map);
  visit("flat_node2pin_start_map", d.conn.flat_node2pin_start_map);
  visit("pin2net_map", d.conn.pin2net_map);
  visit("flat_net2pin_map", d.conn.flat_net2pin_map);
  visit("flat_net2pin_start_map", d.conn.flat_net2pin_start_map);
  visit("net_weights", d.conn.net_weights);
  visit("net_mask_all", d.conn.net_mask_all);
  visit("net_mask_ignore_large_degrees", d.conn.net_mask_ignore_large_degrees);
  visit("net_mask_ignore_large_weights", d.conn.net_mask_ignore_large_weights);
  visit("pin_mask_ignore_fixed_macros", d.conn.pin_mask_ignore_fixed_macros);
  visit("pairs", d.conn.pairs);
  visit("weights", d.conn.weights);
  visit("net_flat_topo_sort", d.conn.net_flat_topo_sort);
  visit("net_flat_topo_sort_start", d.conn.net_flat_topo_sort_start);
  visit("pin_fa", d.conn.pin_fa);
  visit("flat_pin_to", d.conn.flat_pin_to);
  visit("flat_pin_to_start", d.conn.flat_pin_to_start);
  visit("flat_pin_from", d.conn.flat_pin_from);
  // TimingGraphTensors (60)
  visit("inrdelays", d.timing.inrdelays);
  visit("infdelays", d.timing.infdelays);
  visit("inrtrans", d.timing.inrtrans);
  visit("inftrans", d.timing.inftrans);
  visit("outcaps", d.timing.outcaps);
  visit("out_rcaps", d.timing.out_rcaps);
  visit("out_fcaps", d.timing.out_fcaps);
  visit("flat_inst_arcs_by_level", d.timing.flat_inst_arcs_by_level);
  visit("flat_inst_arcs_by_level_start", d.timing.flat_inst_arcs_by_level_start);
  visit("flat_pin_to_graph", d.timing.flat_pin_to_graph);
  visit("flat_pin_to_graph_start", d.timing.flat_pin_to_graph_start);
  visit("flat_pin_to_graph_reverse", d.timing.flat_pin_to_graph_reverse);
  visit("flat_pin_to_graph_start_reverse", d.timing.flat_pin_to_graph_start_reverse);
  visit("pin_pair_arc_keys", d.timing.pin_pair_arc_keys);
  visit("flat_pin_pair_arc_start", d.timing.flat_pin_pair_arc_start);
  visit("flat_pin_pair_arc_indices", d.timing.flat_pin_pair_arc_indices);
  visit("arc_level_start", d.timing.arc_level_start);
  visit("arc_src_pin", d.timing.arc_src_pin);
  visit("arc_dst_pin", d.timing.arc_dst_pin);
  visit("arc_inst_id", d.timing.arc_inst_id);
  visit("arc_libcell_id", d.timing.arc_libcell_id);
  visit("arc_libarc_id", d.timing.arc_libarc_id);
  visit("arc_sense", d.timing.arc_sense);
  visit("arc_type", d.timing.arc_type);
  visit("arc_offset", d.timing.arc_offset);
  visit("pin_pred_start", d.timing.pin_pred_start);
  visit("pin_pred_pin", d.timing.pin_pred_pin);
  visit("pin_pred_arc_id", d.timing.pin_pred_arc_id);
  visit("pin_succ_start", d.timing.pin_succ_start);
  visit("pin_succ_pin", d.timing.pin_succ_pin);
  visit("pin_succ_arc_id", d.timing.pin_succ_arc_id);
  visit("endpoint_pin_ids", d.timing.endpoint_pin_ids);
  visit("start_pin_ids", d.timing.start_pin_ids);
  visit("pin_to_inst_id", d.timing.pin_to_inst_id);
  visit("pin_to_node_id", d.timing.pin_to_node_id);
  visit("inst_topo_start", d.timing.inst_topo_start);
  visit("inst_topo_ids", d.timing.inst_topo_ids);
  visit("start_points", d.timing.start_points);
  visit("end_points", d.timing.end_points);
  visit("clock_pins", d.timing.clock_pins);
  visit("FF_ids", d.timing.FF_ids);
  visit("endpoints_max_valid", d.timing.endpoints_max_valid);
  visit("endpoints_max_reason", d.timing.endpoints_max_reason);
  visit("endpoints_constraint_max_valid", d.timing.endpoints_constraint_max_valid);
  visit("endpoints_constraint_max_reason", d.timing.endpoints_constraint_max_reason);
  visit("endpoints_timing_check_max_valid", d.timing.endpoints_timing_check_max_valid);
  visit("endpoints_timing_check_max_reason", d.timing.endpoints_timing_check_max_reason);
  visit("clk_pin_r_aat", d.timing.clk_pin_r_aat);
  visit("clk_pin_f_aat", d.timing.clk_pin_f_aat);
  visit("clk_pin_rtran", d.timing.clk_pin_rtran);
  visit("clk_pin_ftran", d.timing.clk_pin_ftran);
  visit("net_flat_arcs_start", d.timing.net_flat_arcs_start);
  visit("net_flat_arcs", d.timing.net_flat_arcs);
  visit("inst_flat_arcs_start", d.timing.inst_flat_arcs_start);
  visit("inst_flat_arcs", d.timing.inst_flat_arcs);
  visit("endpoints_constraint_arcs", d.timing.endpoints_constraint_arcs);
  visit("endpoints_timing_check_arcs", d.timing.endpoints_timing_check_arcs);
  visit("net2driver_pin_map", d.timing.net2driver_pin_map);
  visit("flat_libarc_check_types", d.timing.flat_libarc_check_types);
  visit("pin_slack", d.timing.pin_slack);
  // SizingStateTensors (33)
  visit("main_id_2_cell_id_start", d.sizing.main_id_2_cell_id_start);
  visit("cell_id_2_arc_id_start", d.sizing.cell_id_2_arc_id_start);
  visit("cell_id_2_libpin_id_start", d.sizing.cell_id_2_libpin_id_start);
  visit("inst_main_id", d.sizing.inst_main_id);
  visit("inst_libcell_offset", d.sizing.inst_libcell_offset);
  visit("inst_cell_id", d.sizing.inst_cell_id);
  visit("flat_libarc_info", d.sizing.flat_libarc_info);
  visit("flat_libcell_info", d.sizing.flat_libcell_info);
  visit("flat_libcell_width", d.sizing.flat_libcell_width);
  visit("flat_libcell_height", d.sizing.flat_libcell_height);
  visit("flat_libcell_leakage", d.sizing.flat_libcell_leakage);
  visit("flat_libcell_main_id2size_vt_limit", d.sizing.flat_libcell_main_id2size_vt_limit);
  visit("main_id_is_sizeable", d.sizing.main_id_is_sizeable);
  visit("inst_size_init", d.sizing.inst_size_init);
  visit("inst_leakage_init", d.sizing.inst_leakage_init);
  visit("inst_vt_init", d.sizing.inst_vt_init);
  visit("inst_size_lower", d.sizing.inst_size_lower);
  visit("inst_size_upper", d.sizing.inst_size_upper);
  visit("inst_vt_mask", d.sizing.inst_vt_mask);
  visit("inst_is_sizeable", d.sizing.inst_is_sizeable);
  visit("pin_2_libpin_offset", d.sizing.pin_2_libpin_offset);
  visit("flat_lib_pin_offset_x", d.sizing.flat_lib_pin_offset_x);
  visit("flat_lib_pin_offset_y", d.sizing.flat_lib_pin_offset_y);
  visit("flat_lib_pin_cap", d.sizing.flat_lib_pin_cap);
  visit("flat_lib_pin_rcap", d.sizing.flat_lib_pin_rcap);
  visit("flat_lib_pin_fcap", d.sizing.flat_lib_pin_fcap);
  visit("flat_lib_pin_cap_limit", d.sizing.flat_lib_pin_cap_limit);
  visit("flat_lib_pin_slew_limit", d.sizing.flat_lib_pin_slew_limit);
  visit("effective_initial_size", d.sizing.effective_initial_size);
  visit("real_size", d.sizing.real_size);
  visit("size_logits", d.sizing.size_logits);
  visit("vt_logits", d.sizing.vt_logits);
  visit("continuous_size_trainable_mask", d.sizing.continuous_size_trainable_mask);
}

}  // namespace

void PlaceDataCollection::for_each_named_tensor(
    const std::function<void(std::string_view, torch::Tensor&)>& fn) {
  visit_place_data_fields(*this, fn);
}

void PlaceDataCollection::for_each_named_tensor(
    const std::function<void(std::string_view, const torch::Tensor&)>& fn) const {
  visit_place_data_fields(*this, fn);
}

void PlaceDataCollection::to_device_(torch::Device target_device) {
  device = target_device;
  if (pos.defined()) pos = pos.to(target_device);
  visit_place_data_fields(*this, [&](std::string_view, torch::Tensor& t) { t = t.to(target_device); });
  if (fp_info.macro_util_V.defined()) fp_info.macro_util_V = fp_info.macro_util_V.to(target_device);
  if (fp_info.macro_util_H.defined()) fp_info.macro_util_H = fp_info.macro_util_H.to(target_device);
  arcs_luts.to_device_(target_device);
  for (auto* t : {&endpoints_rRAT, &endpoints_fRAT, &backend_endpoint_rSlew, &backend_endpoint_fSlew}) {
    if (t->defined()) *t = t->to(target_device);
  }
}

void PlaceDataCollection::cast_floating_point_(torch::ScalarType dtype) {
  visit_place_data_fields(*this, [&](std::string_view, torch::Tensor& t) {
    if (t.is_floating_point()) t = t.to(dtype);
  });
}

PlaceDataCollection::PlaceDataCollection(const torch::Tensor& pos_, const PlaceOptConfig& cfg, const MacroPlaceDB& db,
                                         torch::Device device_)
    : pos(pos_), pin_names(db.pin_names), device(device_), sizing_parameterization(cfg.discrete.sizing_parameterization) {
  torch::NoGradGuard no_grad;
  const bool routability = cfg.routability.routability_opt_flag;
  torch::set_num_threads(cfg.device.num_threads);
  const auto f = torch::kFloat32;
  pin2pin_weights = db.pin2pin_weights;

  geom.node_size_x = from_vector(db.node_size_x, f).to(device);
  geom.node_size_y = from_vector(db.node_size_y, f).to(device);
  // original node size for legalization, since they will be adjusted in global placement
  if (routability) {
    geom.original_node_size_x = geom.node_size_x.clone();
    geom.original_node_size_y = geom.node_size_y.clone();
  }
  const int64_t k = 500000;
  conn.pairs = torch::zeros({2 * k}, torch::kInt32).to(device);
  conn.weights = torch::zeros({k}, torch::kFloat32).to(device);
  geom.m2_pg_rail_density_boxes = from_vector(db.m2_pg_rail_density_boxes, f).reshape({-1, 4}).to(device);
  geom.m2_pg_rail_boxes = from_vector(db.m2_pg_rail_boxes, f).reshape({-1, 4}).to(device);
  geom.pin_offset_x = from_vector(db.pin_offset_x, f).to(device);
  geom.pin_offset_y = from_vector(db.pin_offset_y, f).to(device);
  // original pin offset for legalization, since they will be adjusted in global placement
  if (routability) {
    geom.original_pin_offset_x = geom.pin_offset_x.clone();
    geom.original_pin_offset_y = geom.pin_offset_y.clone();
  }
  if (!db.row_is_fs.empty()) {
    geom.row_is_fs = from_vector(db.row_is_fs, torch::kUInt8).to(device);
    const std::size_t nm = static_cast<std::size_t>(std::max<int32_t>(0, db.num_movable_nodes()));
    std::vector<uint8_t> init_fs(nm, 0);
    const std::size_t n_copy = std::min(nm, db.node_is_fs.size());
    for (std::size_t i = 0; i < n_copy; ++i) init_fs[i] = db.node_is_fs[i];
    geom.node_is_fs = from_vector(init_fs, torch::kUInt8).to(device);
  }
  geom.target_density = torch::empty({1}, f).fill_(cfg.geometry.target_density).to(device);
  if (routability) geom.original_target_density = geom.target_density.clone();
  geom.node_areas = (geom.node_size_x * geom.node_size_y).to(device);
  geom.movable_macro_mask = from_bools(db.movable_macro_mask).to(device);
  {
    std::vector<int64_t> pins(db.movable_macro_pins.begin(), db.movable_macro_pins.end());
    geom.movable_macro_pins = from_vector(pins, torch::kInt64).to(device);  // torch.tensor(bool array, dtype=int)
  }
  geom.fixed_macro_mask = from_bools(db.fixed_macro_mask).to(device);
  conn.pin2node_map = from_vector(db.pin2node_map, torch::kInt32).to(device);
  conn.flat_node2pin_map = from_vector(db.flat_node2pin_map, torch::kInt32).to(device);
  conn.flat_node2pin_start_map = from_vector(db.flat_node2pin_start_map, torch::kInt32).to(device);
  {
    const auto& start = conn.flat_node2pin_start_map;
    geom.pin_weights = (start.slice(0, 1) - start.slice(0, 0, -1)).to(geom.node_size_x.dtype()).to(device);
  }
  geom.unit_pin_capacity = torch::empty({1}, f).fill_(cfg.geometry.unit_pin_capacity).to(device);
  if (routability) {
    const int64_t nm = db.num_movable_nodes();
    auto unit_pin_capacity = geom.pin_weights.slice(0, 0, nm) / geom.node_areas.slice(0, 0, nm);
    auto avg_pin_capacity = unit_pin_capacity.mean() * geom.target_density;
    geom.unit_pin_capacity = avg_pin_capacity.clamp_max_(cfg.geometry.unit_pin_capacity).to(device);
    std::clog << "unit_pin_capacity = " << geom.unit_pin_capacity.item<double>() << "\n";
    const auto gx = db.num_routing_grids_x, gy = db.num_routing_grids_y;
    const Real h_scale = static_cast<Real>(db.routing_grid_size_y()) * db.unit_horizontal_capacity;
    const Real v_scale = static_cast<Real>(db.routing_grid_size_x()) * db.unit_vertical_capacity;
    geom.initial_horizontal_utilization_map =
        from_vector(db.initial_horizontal_demand_map, f).reshape({gx, gy}).div_(static_cast<double>(h_scale)).to(device);
    geom.initial_vertical_utilization_map =
        from_vector(db.initial_vertical_demand_map, f).reshape({gx, gy}).div_(static_cast<double>(v_scale)).to(device);
  }
  conn.pin2net_map = from_vector(db.pin2net_map, torch::kInt32).to(device);
  conn.flat_net2pin_map = from_vector(db.flat_net2pin_map, torch::kInt32).to(device);
  conn.flat_net2pin_start_map = from_vector(db.flat_net2pin_start_map, torch::kInt32).to(device);
  conn.net_weights = from_vector(db.net_weights, f).to(device);
  geom.flat_region_boxes = from_vector(db.flat_region_boxes, f).to(device);
  geom.flat_region_boxes_start = from_vector(db.flat_region_boxes_start, torch::kInt32).to(device);
  geom.node2fence_region_map = from_vector(db.node2fence_region_map, torch::kInt32).to(device);

  const int64_t num_nets = db.num_nets();
  conn.net_mask_all = torch::ones({num_nets}, torch::kUInt8).to(device);
  {
    const double ignore_net_degree = cfg.geometry.ignore_net_degree;
    std::vector<uint8_t> mask(num_nets);
    for (int64_t n = 0; n < num_nets; ++n) {
      const int32_t degree = db.flat_net2pin_start_map[n + 1] - db.flat_net2pin_start_map[n];
      mask[n] = 2 <= degree && degree < ignore_net_degree;
    }
    const auto clk_ids = db.clock_net_ids();
    if (!clk_ids.empty()) {
      if (cfg.geometry.zero_clock_net_weight_flag) {
        for (int32_t net_id : clk_ids) {
          if (net_id >= 0 && net_id < num_nets) mask[net_id] = 0;
        }
      } else {
        for (int32_t net_id : clk_ids) {
          if (net_id >= 0 && net_id < num_nets) {
            const int32_t degree = db.flat_net2pin_start_map[net_id + 1] - db.flat_net2pin_start_map[net_id];
            if (degree >= 2) mask[net_id] = 1;
          }
        }
      }
    }
    conn.net_mask_ignore_large_degrees = from_vector(mask, torch::kUInt8).to(device);
    const double ignore_net_weight = cfg.geometry.ignore_net_weight;
    std::vector<uint8_t> weight_mask(num_nets);
    for (int64_t n = 0; n < num_nets; ++n) {
      weight_mask[n] = db.net_weights[n] < static_cast<Real>(ignore_net_weight);
    }
    conn.net_mask_ignore_large_weights = from_vector(weight_mask, torch::kUInt8).to(device);
  }
  {
    auto num_pins_in_nodes = torch::zeros_like(geom.node_size_x);
    num_pins_in_nodes.slice(0, 0, db.num_physical_nodes).copy_(geom.pin_weights);
    geom.num_pins_in_nodes = num_pins_in_nodes.to(device);
  }
  conn.pin_mask_ignore_fixed_macros = (conn.pin2node_map >= db.num_movable_nodes()).to(device);
  {
    auto sorted = std::get<1>(torch::sort(geom.node_size_x.slice(0, 0, db.num_movable_nodes())));
    geom.sorted_node_map = sorted.to(torch::kInt32).to(device);
  }

  fp_info = {db.xl,
             db.yl,
             db.xh,
             db.yh,
             db.site_width,
             db.row_height,
             cfg.geometry.scale_factor,
             db.routing_grid_xl,
             db.routing_grid_yl,
             db.routing_grid_xh,
             db.routing_grid_yh,
             db.routing_V,
             db.routing_H,
             from_vector(db.macro_util_V, f).to(device),
             from_vector(db.macro_util_H, f).to(device),
             db.cell_padding_x,
             db.bndry_padding_x,
             db.bndry_padding_y};

  if (cfg.timing.with_sta) {
    const MacroPlaceDBTiming& m = *db.timing;
    sparse_timing_view = m.sparse_timing_view;
    hold_timing_data = m.hold_timing_data;
    if (hold_timing_data) timing.flat_libarc_check_types = hold_timing_data->lib_arc_check_types.to(device);
    else if (m.flat_libarc_check_types.size() > 0) timing.flat_libarc_check_types = from_nd(m.flat_libarc_check_types).to(device, torch::kLong);
    sparse_min_timing_view = m.sparse_min_timing_view;
    endpoints_rRAT = from_nd(m.endpoints_rRAT).to(device);
    endpoints_fRAT = from_nd(m.endpoints_fRAT).to(device);
    backend_endpoint_rSlew = from_nd(m.backend_endpoint_rSlew).to(device);
    backend_endpoint_fSlew = from_nd(m.backend_endpoint_fSlew).to(device);
    auto nd = [&](const auto& array) { return from_nd(array).to(device); };
    auto nd_opt = [&](const auto& array) { return array.size() > 0 ? from_nd(array).to(device) : torch::Tensor(); };

    timing.inrdelays = nd(m.inrdelays);
    timing.infdelays = nd(m.infdelays);
    timing.inrtrans = nd(m.inrtrans);
    timing.inftrans = nd(m.inftrans);
    timing.outcaps = nd(m.outcaps);
    timing.out_rcaps = nd_opt(m.out_rcaps);
    timing.out_fcaps = nd_opt(m.out_fcaps);
    timing.flat_inst_arcs_by_level = nd(m.flat_inst_arcs_by_level);
    timing.flat_inst_arcs_by_level_start = nd(m.flat_inst_arcs_by_level_start);
    timing.flat_pin_to_graph = nd(m.flat_pin_to_graph);
    timing.flat_pin_to_graph_start = nd(m.flat_pin_to_graph_start);
    timing.flat_pin_to_graph_reverse = nd(m.flat_pin_to_graph_reverse);
    timing.flat_pin_to_graph_start_reverse = nd(m.flat_pin_to_graph_start_reverse);
    timing.pin_pair_arc_keys = nd(m.pin_pair_arc_keys);
    timing.flat_pin_pair_arc_start = nd(m.flat_pin_pair_arc_start);
    timing.flat_pin_pair_arc_indices = nd(m.flat_pin_pair_arc_indices);
    // compact_timing_attrs: only non-empty arrays replace the undefined default
    timing.arc_level_start = nd_opt(m.arc_level_start);
    timing.arc_src_pin = nd_opt(m.arc_src_pin);
    timing.arc_dst_pin = nd_opt(m.arc_dst_pin);
    timing.arc_inst_id = nd_opt(m.arc_inst_id);
    timing.arc_libcell_id = nd_opt(m.arc_libcell_id);
    timing.arc_libarc_id = nd_opt(m.arc_libarc_id);
    timing.arc_sense = nd_opt(m.arc_sense);
    timing.arc_type = nd_opt(m.arc_type);
    timing.arc_offset = nd_opt(m.arc_offset);
    timing.pin_pred_start = nd_opt(m.pin_pred_start);
    timing.pin_pred_pin = nd_opt(m.pin_pred_pin);
    timing.pin_pred_arc_id = nd_opt(m.pin_pred_arc_id);
    timing.pin_succ_start = nd_opt(m.pin_succ_start);
    timing.pin_succ_pin = nd_opt(m.pin_succ_pin);
    timing.pin_succ_arc_id = nd_opt(m.pin_succ_arc_id);
    timing.endpoint_pin_ids = nd_opt(m.endpoint_pin_ids);
    timing.start_pin_ids = nd_opt(m.start_pin_ids);
    timing.pin_to_inst_id = nd_opt(m.pin_to_inst_id);
    timing.pin_to_node_id = nd_opt(m.pin_to_node_id);
    timing.inst_topo_start = nd_opt(m.inst_topo_start);
    timing.inst_topo_ids = nd_opt(m.inst_topo_ids);

    timing.start_points = nd(m.start_points);
    timing.end_points = nd(m.end_points);
    timing.endpoints_max_valid = nd(m.endpoints_max_valid);
    timing.endpoints_max_reason = nd(m.endpoints_max_reason);
    timing.endpoints_constraint_max_valid = nd(m.endpoints_constraint_max_valid);
    timing.endpoints_constraint_max_reason = nd(m.endpoints_constraint_max_reason);
    timing.endpoints_timing_check_max_valid = nd(m.endpoints_timing_check_max_valid);
    timing.endpoints_timing_check_max_reason = nd(m.endpoints_timing_check_max_reason);
    timing.clock_pins = nd(m.clock_pins);
    timing.FF_ids = nd(m.FF_ids);
    timing.clk_pin_r_aat = nd(m.clk_pin_r_aat);
    timing.clk_pin_f_aat = nd(m.clk_pin_f_aat);
    timing.clk_pin_rtran = nd(m.clk_pin_rtran);
    timing.clk_pin_ftran = nd(m.clk_pin_ftran);
    clk_pin_names = m.clk_pin_names;
    timing.net_flat_arcs_start = nd(m.net_flat_arcs_start);
    timing.net_flat_arcs = nd(m.net_flat_arcs);
    timing.inst_flat_arcs_start = nd(m.inst_flat_arcs_start);
    timing.inst_flat_arcs = nd(m.inst_flat_arcs);
    timing.endpoints_constraint_arcs = nd(m.endpoints_constraint_arcs);
    timing.endpoints_timing_check_arcs = nd(m.endpoints_timing_check_arcs);
    timing.net2driver_pin_map = nd(m.net2driver_pin_map);
    auto make_lut = [&](const MacroPlaceDBLuts& luts) -> LutTensors {
      return {from_nd(luts.values).to(device), from_nd(luts.trans_table).to(device),
              from_nd(luts.cap_table).to(device), from_nd(luts.dim).to(device)};
    };
    arcs_luts.f_delay = make_lut(m.f_delay);
    arcs_luts.r_delay = make_lut(m.r_delay);
    arcs_luts.f_trans = make_lut(m.f_trans);
    arcs_luts.r_trans = make_lut(m.r_trans);
    arcs_luts.f_check = make_lut(m.f_check);
    arcs_luts.r_check = make_lut(m.r_check);

    sizing.main_id_2_cell_id_start = nd(m.main_id_2_cell_id_start);
    sizing.cell_id_2_arc_id_start = nd(m.cell_id_2_arc_id_start);
    sizing.inst_main_id = nd(m.inst_main_id);
    sizing.inst_libcell_offset = nd(m.inst_libcell_offset);
    sizing.flat_libarc_info = nd(m.flat_libarc_info);
    sizing.flat_libcell_info = nd(m.flat_libcell_info);
    sizing.flat_libcell_width = nd(m.flat_libcell_width);
    sizing.flat_libcell_height = nd(m.flat_libcell_height);
    sizing.flat_libcell_leakage = nd(m.flat_libcell_leakage);
    sizing.flat_libcell_dont_use = nd_opt(m.flat_libcell_dont_use);
    sizing.flat_libcell_main_id2size_vt_limit = nd(m.flat_libcell_main_id2size_vt_limit);
    sizing.main_id_is_sizeable = nd(m.main_id_is_sizeable);
    sizing.inst_cell_id = nd(m.inst_cell_id);
    sizing.inst_size_init = nd(m.inst_size_init);
    sizing.inst_leakage_init = nd(m.inst_leakage_init);
    sizing.inst_vt_init = nd(m.inst_vt_init);
    sizing.inst_size_lower = nd(m.inst_size_lower);
    sizing.inst_size_upper = nd(m.inst_size_upper);
    sizing.inst_vt_mask = nd(m.inst_vt_mask);
    sizing.inst_is_sizeable = nd(m.inst_is_sizeable);
    sizing.cell_id_2_libpin_id_start = nd(m.cell_id_2_libpin_id_start);
    flat_lib_pin_names = m.flat_lib_pin_names;
    sizing.pin_2_libpin_offset = nd(m.pin_2_libpin_offset);
    sizing.flat_lib_pin_offset_x = nd(m.flat_lib_pin_offset_x);
    sizing.flat_lib_pin_offset_y = nd(m.flat_lib_pin_offset_y);
    sizing.flat_lib_pin_cap = nd(m.flat_lib_pin_cap);
    sizing.flat_lib_pin_rcap = nd(m.flat_lib_pin_rcap);
    sizing.flat_lib_pin_fcap = nd(m.flat_lib_pin_fcap);
    sizing.flat_lib_pin_cap_limit = nd(m.flat_lib_pin_cap_limit);
    sizing.flat_lib_pin_slew_limit = nd(m.flat_lib_pin_slew_limit);
  }
}

void FloorplanInfo::scale(double factor) {
  for (double* field : {&xl, &yl, &xh, &yh, &site_width, &row_height, &scale_factor, &routing_grid_xl, &routing_grid_yl,
                        &routing_grid_xh, &routing_grid_yh, &routing_V, &routing_H, &cell_padding_x, &bndry_padding_x,
                        &bndry_padding_y}) {
    *field *= factor;
  }
  macro_util_V = macro_util_V * factor;
  macro_util_H = macro_util_H * factor;
}

torch::Tensor PlaceDataCollection::bin_center_x_padded(const MacroPlaceDB& db, int padding, int num_bins_x) const {
  const double bin_size_x = (fp_info.xh - fp_info.xl) / num_bins_x;
  const double xl = fp_info.xl - padding * bin_size_x;
  const double xh = fp_info.xh + padding * bin_size_x;
  return from_vector(db.bin_centers(xl, xh, bin_size_x), torch::kFloat32).to(device);
}

torch::Tensor PlaceDataCollection::bin_center_y_padded(const MacroPlaceDB& db, int padding, int num_bins_y) const {
  const double bin_size_y = (fp_info.yh - fp_info.yl) / num_bins_y;
  const double yl = fp_info.yl - padding * bin_size_y;
  const double yh = fp_info.yh + padding * bin_size_y;
  return from_vector(db.bin_centers(yl, yh, bin_size_y), torch::kFloat32).to(device);
}

BasicPlaceInit::BasicPlaceInit(const PlaceOptConfig& cfg, MacroPlaceDB& db) {
  if (db.num_filler_nodes && !db.flat_region_boxes_start.empty() && db.flat_region_boxes_start.size() > 1) {
    throw std::runtime_error("ecc-placeopt: fence-region fillers are not supported");
  }
  overflow_reference_mode = cfg.geometry.overflow_reference_mode.empty() ? "initial" : cfg.geometry.overflow_reference_mode;
  if (overflow_reference_mode != "initial" && overflow_reference_mode != "ordinary") {
    throw std::invalid_argument("overflow_reference_mode must be 'initial' or 'ordinary'");
  }
  overflow_reference_area =
      (db.pending_continuation_seed && db.pending_continuation_seed->overflow_reference_area)
          ? *db.pending_continuation_seed->overflow_reference_area
          : db.total_movable_node_area;
  db.overflow_reference_mode = overflow_reference_mode;
  db.overflow_reference_area = overflow_reference_area;

  numpy::LegacyRandom rng(static_cast<uint32_t>(cfg.device.random_seed));

  const int64_t num_nodes = db.num_nodes();
  const int32_t num_physical = db.num_physical_nodes;
  const int32_t num_movable = db.num_movable_nodes();
  std::vector<Real> init(num_nodes * 2, 0.0f);

  if (db.pending_continuation_seed) {
    const auto seed = std::move(*db.pending_continuation_seed);
    db.pending_continuation_seed.reset();
    const std::size_t physical_count =
        std::min({static_cast<std::size_t>(num_physical), db.node_x.size(), db.node_y.size()});
    std::copy(db.node_x.begin(), db.node_x.begin() + physical_count, init.begin());
    std::copy(db.node_y.begin(), db.node_y.begin() + physical_count, init.begin() + num_nodes);

    const int32_t movable_limit = std::min(num_movable, num_physical);
    std::unordered_map<std::string, int32_t> name_to_id;
    name_to_id.reserve(static_cast<std::size_t>(std::max<int32_t>(0, movable_limit)));
    for (int32_t nid = 0; nid < movable_limit && nid < static_cast<int32_t>(db.node_names.size()); ++nid) {
      name_to_id.emplace(db.node_names[nid], nid);
    }
    const std::size_t seed_count =
        std::min({seed.movable_node_names.size(), seed.movable_x.size(), seed.movable_y.size()});
    for (std::size_t sid = 0; sid < seed_count; ++sid) {
      const auto it = name_to_id.find(seed.movable_node_names[sid]);
      if (it == name_to_id.end()) continue;
      init[it->second] = seed.movable_x[sid];
      init[num_nodes + it->second] = seed.movable_y[sid];
    }

    const int64_t filler_capacity =
        std::min<int64_t>(db.num_filler_nodes, std::max<int64_t>(0, num_nodes - num_physical));
    const int64_t seeded_fillers = std::min<int64_t>(
        filler_capacity, static_cast<int64_t>(std::min(seed.filler_x.size(), seed.filler_y.size())));
    for (int64_t f = 0; f < seeded_fillers; ++f) {
      init[num_physical + f] = seed.filler_x[f];
      init[num_nodes + num_physical + f] = seed.filler_y[f];
    }
    int64_t next_filler = seeded_fillers;
    const int64_t db_avail = std::min<int64_t>(
        filler_capacity, static_cast<int64_t>(std::min(db.node_x.size(), db.node_y.size())) - num_physical);
    for (; next_filler < db_avail; ++next_filler) {
      init[num_physical + next_filler] = db.node_x[num_physical + next_filler];
      init[num_nodes + num_physical + next_filler] = db.node_y[num_physical + next_filler];
    }
    if (next_filler < filler_capacity && db.num_filler_nodes > 0) {
      const double high_x = static_cast<Real>(db.xh) - db.node_size_x[num_nodes - db.num_filler_nodes];
      const double high_y = static_cast<Real>(db.yh) - db.node_size_y[num_nodes - db.num_filler_nodes];
      for (int64_t f = next_filler; f < filler_capacity; ++f) {
        init[num_physical + f] = static_cast<Real>(rng.uniform(db.xl, high_x));
      }
      for (int64_t f = next_filler; f < filler_capacity; ++f) {
        init[num_nodes + num_physical + f] = static_cast<Real>(rng.uniform(db.yl, high_y));
      }
    }
    init_pos = torch::from_blob(init.data(), {num_nodes * 2}, torch::kFloat32).clone();
    return;
  }

  double perc_x = cfg.geometry.init_loc_perc_x;
  double perc_y = cfg.geometry.init_loc_perc_y;
  if (!(0.0 < perc_x && perc_x < 1.0) || !(0.0 < perc_y && perc_y < 1.0)) {
    perc_x = 0.5;
    perc_y = 0.5;
    std::clog << "WARNING: incorrect initial location provided, choose center of layout\n";
  }
  const double init_loc_x = db.xl * 1.0 + (db.xh * 1.0 - db.xl * 1.0) * perc_x;
  const double init_loc_y = db.yl * 1.0 + (db.yh * 1.0 - db.yl * 1.0) * perc_y;
  const bool randomize = cfg.gp.global_place_flag && cfg.geometry.random_center_init_flag
                         && cfg.discrete.placement_sizing_mode != PlacementSizingMode::SizeOnly;

  std::copy(db.node_x.begin(), db.node_x.end(), init.begin());
  if (randomize) {
    const double scale = (db.xh - db.xl) * 0.001;
    for (int32_t i = 0; i < num_movable; ++i) {
      init[i] = static_cast<Real>(rng.normal(init_loc_x, scale) - static_cast<double>(db.node_size_x[i] / 2.0f));
    }
  }
  std::copy(db.node_y.begin(), db.node_y.end(), init.begin() + num_nodes);
  if (randomize) {
    const double scale = (db.yh - db.yl) * 0.001;
    for (int32_t i = 0; i < num_movable; ++i) {
      init[num_nodes + i] = static_cast<Real>(rng.normal(init_loc_y, scale) - static_cast<double>(db.node_size_y[i] / 2.0f));
    }
  }
  if (db.num_filler_nodes) {
    const double high_x = static_cast<Real>(db.xh) - db.node_size_x[num_nodes - db.num_filler_nodes];
    for (int64_t i = num_physical; i < num_nodes; ++i) init[i] = static_cast<Real>(rng.uniform(db.xl, high_x));
    const double high_y = static_cast<Real>(db.yh) - db.node_size_y[num_nodes - db.num_filler_nodes];
    for (int64_t i = num_physical; i < num_nodes; ++i) init[num_nodes + i] = static_cast<Real>(rng.uniform(db.yl, high_y));
  }
  init_pos = torch::from_blob(init.data(), {num_nodes * 2}, torch::kFloat32).clone();
}

namespace {

/// size_norm = np.clip((init - lower) / np.maximum(upper - lower, eps), clip, 1 - clip), all float32
std::vector<float> size_norm(const MacroPlaceDBTiming& t) {
  const double clip_val = RuntimeEnvConfig::from_env().size_init_norm_lower_clip;
  const float clip = static_cast<float>(clip_val);
  const float high = static_cast<float>(1.0 - clip_val);
  const auto& init = t.inst_size_init.data;
  const auto& lower = t.inst_size_lower.data;
  const auto& upper = t.inst_size_upper.data;
  std::vector<float> norm(init.size());
  for (std::size_t i = 0; i < init.size(); ++i) {
    TORCH_CHECK(std::isfinite(init[i]) && std::isfinite(lower[i]) && std::isfinite(upper[i]),
                "size initialization and bounds must be finite");
    TORCH_CHECK(!(upper[i] < lower[i]), "inst_size_upper must be greater than or equal to inst_size_lower");
    const float denom = std::max(upper[i] - lower[i], std::numeric_limits<float>::epsilon());
    norm[i] = std::min(std::max((init[i] - lower[i]) / denom, clip), high);
  }
  return norm;
}

}  // namespace

std::vector<float> compute_effective_initial_size(const MacroPlaceDBTiming& t) {
  auto norm = size_norm(t);
  for (std::size_t i = 0; i < norm.size(); ++i) {
    norm[i] = t.inst_size_lower.data[i] + norm[i] * (t.inst_size_upper.data[i] - t.inst_size_lower.data[i]);
  }
  return norm;
}

std::vector<float> compute_init_size_logits(const MacroPlaceDBTiming& t) {
  auto norm = size_norm(t);
  for (auto& v : norm) v = std::log(v / (1.0f - v));
  return norm;
}

torch::Tensor PlaceDataCollection::get_continuous_size_parameter() const {
  return sizing_parameterization == SizingParameterization::RealSize ? sizing.real_size : sizing.size_logits;
}

torch::Tensor PlaceDataCollection::get_size_var() const {
  if (sizing_parameterization == SizingParameterization::RealSize) {
    return sizing.real_size;
  }
  if (!sizing.size_logits.defined()) return {};
  const auto& lower = sizing.inst_size_lower;
  return lower + torch::sigmoid(sizing.size_logits) * (sizing.inst_size_upper - lower);
}

torch::Tensor PlaceDataCollection::get_vt_var() const {
  if (!sizing.vt_logits.defined()) return {};
  auto vt = torch::softmax(sizing.vt_logits.masked_fill(~sizing.inst_vt_mask, -1e9), 1);
  if (sizing.inst_is_sizeable.defined()) {
    vt = torch::where(sizing.inst_is_sizeable.unsqueeze(1), vt, sizing.inst_vt_init);
  }
  return vt;
}

// BasicPlace.__init__ continuous size/VT parameters (BasicPlace.py:1730-1776).
void init_sizing_parameters(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, PlaceDataCollection& d,
                            std::vector<torch::Tensor>& size_params, std::vector<torch::Tensor>& vt_params) {
  if (cfg.timing.with_sta && placedb.timing
      && (cfg.discrete.placement_sizing_mode != PlacementSizingMode::PlaceOnly || cfg.discrete.timing_opt_enabled)) {
    const auto& t = *placedb.timing;
    const auto f = torch::kFloat32;
    d.sizing.effective_initial_size = from_vector(compute_effective_initial_size(t), f).to(d.device);
    if (d.sizing_parameterization == SizingParameterization::RealSize) {
      auto real_size = d.sizing.effective_initial_size.clone().requires_grad_(true);
      d.sizing.real_size = real_size;
      size_params.push_back(real_size);
      if (d.sizing.inst_is_sizeable.defined()) {
        d.sizing.continuous_size_trainable_mask = d.sizing.inst_is_sizeable.detach().to(torch::kBool);
      }
    } else {
      auto size_logits = from_vector(compute_init_size_logits(t), f).to(d.device).requires_grad_(true);
      d.sizing.size_logits = size_logits;
      size_params.push_back(size_logits);
    }
    std::vector<float> vt(t.inst_vt_init.data.size());
    for (std::size_t i = 0; i < vt.size(); ++i) vt[i] = std::log(std::min(std::max(t.inst_vt_init.data[i], 1e-6f), 1.0f));
    auto vt_logits = from_vector(vt, f).reshape(t.inst_vt_init.shape).to(d.device).requires_grad_(true);
    d.sizing.vt_logits = vt_logits;
    vt_params.push_back(vt_logits);
    if (cfg.discrete.timing_opt_enabled) {
      for (auto& parameter : size_params) parameter.requires_grad_(false);
      for (auto& parameter : vt_params) parameter.requires_grad_(false);
    }
  }
}

BasicPlace::BasicPlace(const PlaceOptConfig& cfg, MacroPlaceDB& placedb) {
  init = std::make_unique<BasicPlaceInit>(cfg, placedb);
  torch::Device device(torch::kCPU);
  if (cfg.device.gpu) {
#if ECC_PLACEOPT_HAS_CUDA
    TORCH_CHECK(torch::cuda::is_available(), "ecc-placeopt: CUDA requested but no CUDA device is available");
    auto gpu_id = std::max<int64_t>(0, cfg.device.gpu_id);
    if (gpu_id >= static_cast<int64_t>(torch::cuda::device_count())) gpu_id = 0;
    c10::cuda::set_device(static_cast<c10::DeviceIndex>(gpu_id));
    device = torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(gpu_id));
    std::cout << "[INFO   ] Using Torch GPU device # " << gpu_id << '\n';
#else
    throw std::runtime_error("ecc-placeopt: CUDA placement requires ECC_PLACEOPT_ENABLE_CUDA=ON");
#endif
  }
  pos = init->init_pos.to(device).detach().requires_grad_(true);
  data_collections = std::make_unique<PlaceDataCollection>(pos, cfg, placedb, device);
  init_sizing_parameters(cfg, placedb, *data_collections, size_params, vt_params);
  build_pin_pos(cfg, placedb);
  const bool l_shape_routability_enabled =
      cfg.routability.routability_opt_flag && cfg.l_shape.l_shape_routability_flag;
  if (cfg.timing.with_sta || l_shape_routability_enabled) build_steiner_topo(cfg, placedb);
  build_move_boundary(placedb);
  build_hpwl();
  build_pws(placedb);
  build_rsmt_wl(cfg, placedb);
  build_draw_placement(placedb);
}

void BasicPlace::build_pin_pos(const PlaceOptConfig& /*cfg*/, const MacroPlaceDB& placedb) {
  auto& d = *data_collections;
  op_collections.pin_pos_op =
      std::make_shared<ops::PinPos>(d.geom.pin_offset_x, d.geom.pin_offset_y, d.conn.pin2node_map, d.conn.flat_node2pin_map,
                                    d.conn.flat_node2pin_start_map, placedb.num_physical_nodes, "node-by-node");
}

void BasicPlace::build_steiner_topo(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  auto& d = *data_collections;
  std::vector<int> ignored_nets;
  const bool keep_leaf_clocks_in_flute =
      cfg.timing.with_sta
      && cfg.timing.timing_placement_carrier == TimingCarrierMode::StarPinPair
      && cfg.timing.star.lcb_ff_clock_enabled
      && cfg.timing.star.lcb_ff_clock_steiner_enabled;
  const auto clk_ids = keep_leaf_clocks_in_flute
      ? ops::LcbFfClock::root_clock_net_ids(placedb, static_cast<int64_t>(cfg.geometry.ignore_net_degree))
      : placedb.clock_net_ids();
  ignored_nets.assign(clk_ids.begin(), clk_ids.end());
  op_collections.steiner_topo_op = std::make_shared<ops::SteinerTopo>(
      d.conn.flat_net2pin_map.cpu(), d.conn.flat_net2pin_start_map.cpu(),
      static_cast<int64_t>(cfg.geometry.ignore_net_degree), "FLUTE", cfg.device.deterministic_flag,
      cfg.l_shape.l_shape_profile_flag || cfg.l_shape.l_shape_collect_edge_geometry_stats,
      std::move(ignored_nets));
}

void BasicPlace::build_move_boundary(const MacroPlaceDB& placedb) {
  auto& d = *data_collections;
  op_collections.move_boundary_op = std::make_shared<ops::MoveBoundary>(
      d.geom.node_size_x, d.geom.node_size_y, d.fp_info, placedb.num_movable_nodes(), placedb.num_filler_nodes);
}

void BasicPlace::build_hpwl() {
  auto& d = *data_collections;
  auto wirelength_for_pin_op = std::make_shared<ops::HPWL>(
      d.conn.flat_net2pin_map, d.conn.flat_net2pin_start_map, d.conn.pin2net_map, d.conn.net_weights,
      d.conn.net_mask_ignore_large_degrees, "net-by-net");
  auto pin_pos_op = op_collections.pin_pos_op;
  const FloorplanInfo* fp_info = &d.fp_info;
  op_collections.hpwl_op = [wirelength_for_pin_op, pin_pos_op, fp_info](const torch::Tensor& p) {
    return (*wirelength_for_pin_op)((*pin_pos_op)(p)).sum() / fp_info->scale_factor;
  };
}

void BasicPlace::build_pws(const MacroPlaceDB& placedb) {
  auto& d = *data_collections;
  op_collections.pws_op = std::make_shared<ops::PinWeightSum>(d.conn.flat_node2pin_map, d.conn.flat_node2pin_start_map,
                                                              d.conn.pin2net_map, placedb.num_nodes(), "node-by-node");
}

void BasicPlace::build_rsmt_wl(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  auto flat_netpin = torch::from_blob(const_cast<int32_t*>(placedb.flat_net2pin_map.data()),
                                      {static_cast<int64_t>(placedb.flat_net2pin_map.size())}, torch::kInt32)
                         .clone();
  auto netpin_start = torch::from_blob(const_cast<int32_t*>(placedb.flat_net2pin_start_map.data()),
                                       {static_cast<int64_t>(placedb.flat_net2pin_start_map.size())}, torch::kInt32)
                          .clone();
  auto wirelength_for_pin_op = std::make_shared<ops::RmstWL>(
      flat_netpin, netpin_start, static_cast<int64_t>(cfg.geometry.ignore_net_degree), ops::flute_powv_file(),
      ops::flute_post_file());
  std::clog << "POWVFILE = " << wirelength_for_pin_op->POWVFILE << "\n";
  std::clog << "POSTFILE = " << wirelength_for_pin_op->POSTFILE << "\n";
  auto pin_pos_op = op_collections.pin_pos_op;
  const FloorplanInfo* fp_info = &data_collections->fp_info;
  op_collections.rsmt_wl_op = [this, wirelength_for_pin_op, pin_pos_op, fp_info](const torch::Tensor& p) {
    auto wls = wirelength_for_pin_op->forward((*pin_pos_op)(p).clone(), read_lut_flag);
    read_lut_flag = false;
    return wls.sum() / fp_info->scale_factor;
  };
}

void BasicPlace::build_draw_placement(const MacroPlaceDB& placedb) {
  auto& d = *data_collections;
  op_collections.draw_place_op = std::make_shared<ops::DrawPlace>(
      d.geom.node_size_x, d.geom.node_size_y, d.geom.pin_offset_x, d.geom.pin_offset_y, d.conn.pin2node_map, d.fp_info,
      placedb.bin_size_x, placedb.bin_size_y, placedb.num_movable_nodes(), placedb.num_filler_nodes);
}

void BasicPlace::plot(const PlaceOptConfig& cfg, int64_t iteration, const torch::Tensor& p) {
  const auto tt = std::chrono::steady_clock::now();
  const std::string path = cfg.io.result_dir + "/" + cfg.io.base_design_name;
  const bool final_plot = iteration == 9999;
  const int64_t preferred_global = final_plot ? plot_clock_.next_global : iteration;
  const int64_t global_iteration = std::max(plot_clock_.next_global, preferred_global);
  plot_clock_.next_global = global_iteration + 1;
  char name[96];
  std::snprintf(name, sizeof(name), "/plot/iter%06ld_g%02d_local%04ld%s.png", static_cast<long>(global_iteration), 0,
                static_cast<long>(iteration), final_plot ? "_final" : "");
  const std::string figname = path + name;
  std::filesystem::create_directories(std::filesystem::path(figname).parent_path());
  (*op_collections.draw_place_op)(p.detach().clone(), figname);
  std::clog << "plotting to " << figname << " takes "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - tt).count() << " seconds\n";
}

}  // namespace ecc_placeopt
