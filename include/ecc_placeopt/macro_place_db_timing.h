#pragma once

#include <ecc_placeopt/ops/placeio_ecc/timing_schema.h>

/// @file macro_place_db_timing.h
/// @brief dreamplace/macroPlaceDB.py, the with_sta part of
/// initialize_from_rawdb and _initialize_diff_optimizer_metadata_from_pydb.
///
/// Arrays keep the NumPy dtype and shape macroPlaceDB gives them, including
/// the shape np.array produces for an empty list of rows ((0,) rather than
/// (0, k)), so the tensors built from them equal the Python ones. Independent
/// hold data is validated separately and shared as an immutable snapshot.

#include <ecc_placeopt/params.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace python_interface {
struct PlaceDB;
struct PlaceDBTiming;
}  // namespace python_interface

namespace ecc_placeopt {

namespace ops { struct SparseTimingView; }

/// A NumPy array: row-major values and shape.
template <typename T>
struct NdArray {
  std::vector<T> data;
  std::vector<int64_t> shape;

  NdArray() : shape{0} {}
  NdArray(std::vector<T> values) : data(std::move(values)), shape{static_cast<int64_t>(data.size())} {}
  NdArray(std::vector<T> values, std::vector<int64_t> shape_) : data(std::move(values)), shape(std::move(shape_)) {}
  int64_t size() const { return static_cast<int64_t>(data.size()); }
};

/// The LUT family arrays of one kind (e.g. f_delay): pad_sequences'd values
/// (pad 0) and axes (pad inf), and dims.
struct MacroPlaceDBLuts {
  NdArray<float> values, trans_table, cap_table;
  NdArray<int32_t> dim;
};

struct MacroPlaceDBTiming {
  using I32 = NdArray<int32_t>;
  using F32 = NdArray<float>;

  int timing_schema_version = 0;
  std::shared_ptr<const ops::SparseTimingView> sparse_timing_view, sparse_min_timing_view;
  std::shared_ptr<const ops::HoldTimingData> hold_timing_data;

  // initialize_from_rawdb, params.with_sta
  I32 start_points, end_points;
  NdArray<bool> endpoints_max_valid, endpoints_constraint_max_valid, endpoints_timing_check_max_valid;
  I32 endpoints_max_reason, endpoints_constraint_max_reason, endpoints_timing_check_max_reason;
  I32 clock_pins, FF_ids;
  std::vector<std::string> clock_source_net_names;
  std::vector<std::string> extra_clock_net_names;
  F32 clk_pin_r_aat, clk_pin_f_aat, clk_pin_rtran, clk_pin_ftran;
  std::vector<std::string> clk_pin_names;
  I32 flat_inst_arcs_by_level, flat_inst_arcs_by_level_start;
  I32 flat_pin_to_graph, flat_pin_to_graph_start, flat_pin_to_graph_reverse, flat_pin_to_graph_start_reverse;
  I32 pin_pair_arc_keys, flat_pin_pair_arc_start, flat_pin_pair_arc_indices;
  I32 arc_level_start, arc_src_pin, arc_dst_pin, arc_inst_id, arc_libcell_id, arc_libarc_id, arc_sense, arc_type,
      arc_offset;
  I32 pin_pred_start, pin_pred_pin, pin_pred_arc_id, pin_succ_start, pin_succ_pin, pin_succ_arc_id;
  I32 endpoint_pin_ids, start_pin_ids, pin_to_inst_id, pin_to_node_id, inst_topo_start, inst_topo_ids;
  I32 flat_cells_by_level, flat_cells_by_reverse_level, flat_cells_by_level_start, flat_cells_by_reverse_level_start;
  I32 net2driver_pin_map;
  F32 inrdelays, infdelays, inrtrans, inftrans, outcaps, out_rcaps, out_fcaps, endpoints_rRAT, endpoints_fRAT;
  F32 backend_endpoint_rAAT, backend_endpoint_fAAT, backend_endpoint_rRAT, backend_endpoint_fRAT;
  F32 backend_endpoint_rSlew, backend_endpoint_fSlew;
  F32 backend_endpoint_min_rAAT, backend_endpoint_min_fAAT, backend_endpoint_min_rRAT, backend_endpoint_min_fRAT;
  I32 net_flat_arcs_start, net_flat_arcs, inst_flat_arcs_start, inst_flat_arcs;
  I32 endpoints_constraint_arcs, endpoints_timing_check_arcs;

  // _initialize_diff_optimizer_metadata_from_pydb
  I32 main_id_2_cell_id_start, cell_id_2_arc_id_start;
  int32_t buffer_main_type_index = -1;
  std::string buffer_main_type_status = "unsupported";
  I32 buffer_main_type_candidate_indices;
  I32 inst_main_id, inst_libcell_offset;
  std::vector<std::array<std::string, 2>> flat_libarc_names;
  I32 flat_libarc_info;  ///< (n, 6): source/sink port-name ids, cell id, local arc id, sense, trigger
  I32 flat_libarc_check_types;  ///< (n,): check class (0=non-check, 1=setup, 2=hold, 3=recovery, 4=removal)
  std::vector<std::string> flat_libcell_names;
  F32 flat_libcell_info;  ///< (n, 4): cell id, main id, size index, vt index
  F32 flat_libcell_width, flat_libcell_height, flat_libcell_leakage;
  NdArray<bool> flat_libcell_dont_use;  ///< (n,): true when cell is marked dont_use/dont_touch in Liberty or config patterns
  std::vector<std::string> flat_libcell_main_type_names;
  I32 flat_libcell_main_id2size_vt_limit;  ///< (n, 3)
  NdArray<bool> main_id_is_sizeable;
  int64_t runtime_sizing_arc_schema_disabled_family_count = 0;
  I32 inst_cell_id;
  F32 inst_size_init, inst_leakage_init, inst_vt_init, inst_size_lower, inst_size_upper;
  NdArray<bool> inst_vt_mask, inst_is_sizeable;
  MacroPlaceDBLuts f_delay, r_delay, f_trans, r_trans, f_check, r_check;
  I32 cell_id_2_libpin_id_start;
  std::vector<std::string> flat_lib_pin_names;
  I32 pin_2_libpin_offset;
  F32 flat_lib_pin_offset_x, flat_lib_pin_offset_y;
  F32 flat_lib_pin_cap, flat_lib_pin_rcap, flat_lib_pin_fcap, flat_lib_pin_cap_limit, flat_lib_pin_slew_limit;
  double r_unit = 0, c_unit = 0;

  /// The with_sta branch of initialize_from_rawdb for the ECC backend
  /// (backend_caps.has_diff_sizing_metadata is true).
  static MacroPlaceDBTiming from_rawdb(const python_interface::PlaceDB& geometry,
                                       const python_interface::PlaceDBTiming& timing);

  /// Mark Liberty `dont_use`/`dont_touch` cells and wildcard dont_use patterns
  /// in `flat_libcell_dont_use`, and freeze `inst_is_sizeable` for instances
  /// currently using a `dont_touch` master. Returns the number of masked cells.
  int64_t apply_liberty_dont_use(const std::vector<std::filesystem::path>& lib_paths,
                                 const std::vector<std::string>& extra_dont_use_patterns = {});

  /// The timing part of MacroPlaceDB.scale.
  void scale(float scale_factor);
};

/// Shared semantic Liberty arc transition map: for each local arc index in
/// source_cell [0, s_end - s_begin), returns {target_global_arc_indices, collapsed_count}.
template <typename Int>
std::pair<std::vector<int64_t>, int64_t> map_liberty_arc_transition_indices(
    int64_t source_cell, int64_t target_cell,
    const Int* arc_starts, int64_t cell_count,
    const Int* flat_arc_info, int64_t cols,
    const Int* check_types = nullptr, int64_t check_type_count = 0);

}  // namespace ecc_placeopt
