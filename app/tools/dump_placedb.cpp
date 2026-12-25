// dump_placedb <workspace> <base_design_name> <out.pt> <out.json>
//
// Runs the native setup that ends where the Python baseline dumps
// placedb.pt/data_collections.pt/stages/init.pt (NonLinearPlace.__call__
// entry) for an ECC placement workspace: Params resolution as ECC does it,
// design load, MacroPlaceDB init_db, PlaceDataCollection and the GP-entry
// position. Writes the tensors with torch::pickle_save for
// tools/baseline/compare_placedb_init.py.

#include "workspace.h"

#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <type_traits>

using namespace ecc_placeopt;

int main(int argc, char** argv) {
  if (argc != 5 && argc != 6) {
    std::cerr << "usage: dump_placedb <workspace> <base_design_name> <out.pt> <out_scalars.json> [<dreamplace config>]\n";
    return 2;
  }
  std::unique_ptr<tools::Workspace> ws;
  try {
    ws = argc == 6 ? tools::load_workspace(argv[1], argv[2], true, argv[5]) : tools::load_workspace(argv[1], argv[2]);
  } catch (const std::exception& e) {
    std::cerr << "dump_placedb: " << e.what() << "\n";
    return 1;
  }
  const MacroPlaceDB& db = ws->db;
  const BasicPlaceInit& init = *ws->init;
  const PlaceDataCollection& data = *ws->data;
  const Params& params = ws->params;

  c10::Dict<std::string, torch::Tensor> out;
  auto f32 = [](const std::vector<float>& v) { return torch::from_blob(const_cast<float*>(v.data()), {(int64_t)v.size()}, torch::kFloat32).clone(); };
  auto i32 = [](const std::vector<int32_t>& v) { return torch::from_blob(const_cast<int32_t*>(v.data()), {(int64_t)v.size()}, torch::kInt32).clone(); };
  out.insert("placedb.node_x", f32(db.node_x));
  out.insert("placedb.node_y", f32(db.node_y));
  out.insert("placedb.node_size_x", f32(db.node_size_x));
  out.insert("placedb.node_size_y", f32(db.node_size_y));
  out.insert("placedb.pin_offset_x", f32(db.pin_offset_x));
  out.insert("placedb.pin_offset_y", f32(db.pin_offset_y));
  out.insert("placedb.rows", f32(db.rows).reshape({-1, 4}));
  out.insert("placedb.bin_center_x", f32(db.bin_center_x));
  out.insert("placedb.bin_center_y", f32(db.bin_center_y));
  out.insert("placedb.net_weights", f32(db.net_weights));
  out.insert("placedb.flat_net2pin_map", i32(db.flat_net2pin_map));
  out.insert("placedb.flat_net2pin_start_map", i32(db.flat_net2pin_start_map));
  out.insert("placedb.pin2node_map", i32(db.pin2node_map));
  out.insert("placedb.pin2net_map", i32(db.pin2net_map));
  out.insert("placedb.node2orig_node_map", i32(db.node2orig_node_map));
  if (db.timing) {
    const MacroPlaceDBTiming& m = *db.timing;
    auto put = [&](const std::string& name, const auto& a) {
      using T = typename std::decay_t<decltype(a.data)>::value_type;
      torch::Tensor tensor;
      if constexpr (std::is_same_v<T, bool>) {
        tensor = torch::zeros({a.size()}, torch::kBool);
        for (int64_t i = 0; i < a.size(); ++i) tensor[i] = static_cast<bool>(a.data[i]);
      } else {
        tensor = torch::from_blob(const_cast<T*>(a.data.data()), {a.size()},
                                  std::is_same_v<T, float> ? torch::kFloat32 : torch::kInt32).clone();
      }
      out.insert("placedb." + name, tensor.reshape(a.shape));
    };
#define PUT(field) put(#field, m.field)
    PUT(start_points); PUT(end_points); PUT(clock_pins); PUT(FF_ids);
    PUT(clk_pin_r_aat); PUT(clk_pin_f_aat); PUT(clk_pin_rtran); PUT(clk_pin_ftran);
    PUT(flat_inst_arcs_by_level); PUT(flat_inst_arcs_by_level_start);
    PUT(flat_pin_to_graph); PUT(flat_pin_to_graph_start); PUT(flat_pin_to_graph_reverse); PUT(flat_pin_to_graph_start_reverse);
    PUT(pin_pair_arc_keys); PUT(flat_pin_pair_arc_start); PUT(flat_pin_pair_arc_indices);
    PUT(inrdelays); PUT(infdelays); PUT(inrtrans); PUT(inftrans); PUT(outcaps);
    PUT(backend_endpoint_rAAT); PUT(backend_endpoint_fAAT); PUT(backend_endpoint_rRAT); PUT(backend_endpoint_fRAT);
    PUT(backend_endpoint_rSlew); PUT(backend_endpoint_fSlew);
    PUT(backend_endpoint_min_rAAT); PUT(backend_endpoint_min_fAAT); PUT(backend_endpoint_min_rRAT); PUT(backend_endpoint_min_fRAT);
    PUT(net_flat_arcs_start); PUT(net_flat_arcs); PUT(inst_flat_arcs_start); PUT(inst_flat_arcs);
    PUT(endpoints_constraint_arcs); PUT(endpoints_timing_check_arcs);
    PUT(main_id_2_cell_id_start); PUT(cell_id_2_arc_id_start); PUT(buffer_main_type_candidate_indices);
    PUT(inst_main_id); PUT(inst_libcell_offset); PUT(inst_cell_id); PUT(inst_size_init); PUT(inst_leakage_init);
    PUT(inst_vt_init); PUT(inst_size_lower); PUT(inst_size_upper); PUT(inst_vt_mask); PUT(inst_is_sizeable);
    PUT(main_id_is_sizeable); PUT(flat_libcell_width); PUT(flat_libcell_height); PUT(flat_libcell_leakage);
    PUT(cell_id_2_libpin_id_start); PUT(pin_2_libpin_offset); PUT(flat_lib_pin_offset_x); PUT(flat_lib_pin_offset_y);
    PUT(flat_lib_pin_cap); PUT(flat_lib_pin_rcap); PUT(flat_lib_pin_fcap); PUT(flat_lib_pin_cap_limit); PUT(flat_lib_pin_slew_limit);
    PUT(endpoints_max_valid); PUT(endpoints_max_reason); PUT(endpoints_constraint_max_valid); PUT(endpoints_constraint_max_reason);
    PUT(endpoints_timing_check_max_valid); PUT(endpoints_timing_check_max_reason);
    PUT(arc_level_start); PUT(arc_src_pin); PUT(arc_dst_pin); PUT(arc_inst_id); PUT(arc_libcell_id); PUT(arc_libarc_id);
    PUT(arc_sense); PUT(arc_type); PUT(arc_offset); PUT(pin_pred_start); PUT(pin_pred_pin); PUT(pin_pred_arc_id);
    PUT(pin_succ_start); PUT(pin_succ_pin); PUT(pin_succ_arc_id); PUT(endpoint_pin_ids); PUT(start_pin_ids);
    PUT(pin_to_inst_id); PUT(pin_to_node_id); PUT(inst_topo_start); PUT(inst_topo_ids);
    PUT(flat_cells_by_level); PUT(flat_cells_by_reverse_level); PUT(flat_cells_by_level_start); PUT(flat_cells_by_reverse_level_start);
    PUT(net2driver_pin_map); PUT(endpoints_rRAT); PUT(endpoints_fRAT);
    PUT(flat_libarc_info); PUT(flat_libcell_info); PUT(flat_libcell_main_id2size_vt_limit);
#undef PUT
    for (const auto& [kind, luts] : std::initializer_list<std::pair<const char*, const MacroPlaceDBLuts*>>{
             {"f_delay", &m.f_delay}, {"r_delay", &m.r_delay}, {"f_trans", &m.f_trans},
             {"r_trans", &m.r_trans}, {"f_check", &m.f_check}, {"r_check", &m.r_check}}) {
      put(std::string(kind) + "_flat_luts_values", luts->values);
      put(std::string(kind) + "_flat_luts_trans_table", luts->trans_table);
      put(std::string(kind) + "_flat_luts_cap_table", luts->cap_table);
      put(std::string(kind) + "_flat_luts_dim", luts->dim);
    }
  }
  data.for_each_named_tensor([&](std::string_view name, const torch::Tensor& tensor) {
    if (tensor.defined()) out.insert("data_collections." + std::string(name), tensor);
  });
  out.insert("stages.init", init.init_pos);
  auto bytes = torch::pickle_save(out);
  std::ofstream(argv[3], std::ios::binary).write(bytes.data(), bytes.size());

  Params::Json scalars = {
      {"num_physical_nodes", db.num_physical_nodes}, {"num_terminals", db.num_terminals},
      {"num_terminal_NIs", db.num_terminal_NIs}, {"num_filler_nodes", db.num_filler_nodes},
      {"num_movable_pins", db.num_movable_pins}, {"num_movable_macros", db.num_movable_macros},
      {"num_fixed_macros", db.num_fixed_macros}, {"num_bins_x", db.num_bins_x}, {"num_bins_y", db.num_bins_y},
      {"bin_size_x", db.bin_size_x}, {"bin_size_y", db.bin_size_y}, {"xl", db.xl}, {"yl", db.yl}, {"xh", db.xh},
      {"yh", db.yh}, {"row_height", db.row_height}, {"site_width", db.site_width},
      {"total_fixed_node_area", db.total_fixed_node_area}, {"total_space_area", db.total_space_area},
      {"total_movable_node_area", db.total_movable_node_area}, {"total_movable_cell_area", db.total_movable_cell_area},
      {"total_movable_macro_area", db.total_movable_macro_area}, {"total_filler_node_area", db.total_filler_node_area},
      {"cell_padding_x", db.cell_padding_x}, {"routing_V", db.routing_V}, {"routing_H", db.routing_H},
      {"routing_grid_xl", db.routing_grid_xl}, {"routing_grid_yl", db.routing_grid_yl},
      {"routing_grid_xh", db.routing_grid_xh}, {"routing_grid_yh", db.routing_grid_yh},
      {"num_routing_grids_x", db.num_routing_grids_x}, {"num_routing_grids_y", db.num_routing_grids_y},
      {"overflow_reference_area", init.overflow_reference_area}, {"overflow_reference_mode", init.overflow_reference_mode},
      {"dbu", db.dbu}, {"origin_row_height", db.origin_row_height}, {"origin_site_width", db.origin_site_width}};
  if (db.timing) {
    scalars["c_unit"] = db.c_unit;
    scalars["r_unit"] = db.r_unit;
    scalars["buffer_main_type_index"] = db.timing->buffer_main_type_index;
    scalars["buffer_main_type_status"] = db.timing->buffer_main_type_status;
  }
  Params::Json result = {{"scalars", scalars}, {"params", params.values()}};
  std::ofstream(argv[4]) << result.dump() << "\n";
  return 0;
}
