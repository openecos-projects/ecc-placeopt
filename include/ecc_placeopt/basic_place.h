#pragma once

/// @file basic_place.h
/// @brief dreamplace/BasicPlace.py: PlaceDataCollection and the GP-entry
/// position, placement-only fields.
///
/// Ported: PlaceDataCollection.__init__ fields used without routability,
/// including the params.with_sta tensors; BasicPlace.__init__ overflow reference,
/// _initialize_fresh_init_pos (fresh start, no fence regions) and the ops
/// placement uses (pin_pos, move_boundary, hpwl, pws, rsmt_wl, draw_place)
/// and plot. Sizing parameters, continuation seeds and fence-region fillers
/// are rejected by MacroPlaceDB/BasicPlace construction.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/flows/timing_placement.h>

#include <torch/torch.h>

#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace ecc_placeopt {

/// FloorplanInfo: floorplan values kept for rescaling during
/// legalization/detailed placement. Ops that take fp_info read it at call
/// time, so scale() is seen by them.
struct FloorplanInfo {
  double xl = 0, yl = 0, xh = 0, yh = 0;
  double site_width = 0, row_height = 0, scale_factor = 0;
  double routing_grid_xl = 0, routing_grid_yl = 0, routing_grid_xh = 0, routing_grid_yh = 0;
  double routing_V = 0, routing_H = 0;
  torch::Tensor macro_util_V, macro_util_H;
  double cell_padding_x = 0, bndry_padding_x = 0, bndry_padding_y = 0;

  /// Multiply every field by factor.
  void scale(double factor);
};

/// The four tensors of one LUTS_INFO (timing_propagation.py) before its
/// derived masks and coefficient caches are computed.
struct LutTensors {
  torch::Tensor flat_luts_values, flat_luts_trans_table, flat_luts_cap_table, flat_luts_dim;

  void to_device_(torch::Device device);
  void cast_floating_point_(torch::ScalarType dtype);
};

/// Strongly-typed Liberty arc LUT bank replacing std::map<std::string, LutTensors>.
struct ArcLutBank {
  LutTensors f_delay, r_delay, f_trans, r_trans, f_check, r_check;

  template <typename Fn>
  void for_each(Fn&& fn) {
    fn("f_delay", f_delay);
    fn("r_delay", r_delay);
    fn("f_trans", f_trans);
    fn("r_trans", r_trans);
    fn("f_check", f_check);
    fn("r_check", r_check);
  }

  template <typename Fn>
  void for_each(Fn&& fn) const {
    fn("f_delay", f_delay);
    fn("r_delay", r_delay);
    fn("f_trans", f_trans);
    fn("r_trans", r_trans);
    fn("f_check", f_check);
    fn("r_check", r_check);
  }

  void to_device_(torch::Device device);
  void cast_floating_point_(torch::ScalarType dtype);
};

/// Physical placement geometry, density, fence-region, and routing-utilization tensors.
struct GeometryTensors {
  torch::Tensor node_size_x, node_size_y, node_areas;
  torch::Tensor original_node_size_x, original_node_size_y;
  torch::Tensor pin_offset_x, pin_offset_y;
  torch::Tensor original_pin_offset_x, original_pin_offset_y;
  torch::Tensor row_is_fs, node_is_fs;
  torch::Tensor target_density, original_target_density, unit_pin_capacity;
  torch::Tensor movable_macro_mask, movable_macro_pins, fixed_macro_mask;
  torch::Tensor m2_pg_rail_density_boxes, m2_pg_rail_boxes;
  torch::Tensor flat_region_boxes, flat_region_boxes_start, node2fence_region_map;
  torch::Tensor sorted_node_map, num_pins_in_nodes, pin_weights;
  torch::Tensor initial_horizontal_utilization_map, initial_vertical_utilization_map;
};

/// Netlist CSR connectivity, net/pin masks, pin-pair buffers, and Steiner RC tree tensors.
struct ConnectivityCsrTensors {
  torch::Tensor pin2node_map, flat_node2pin_map, flat_node2pin_start_map;
  torch::Tensor pin2net_map, flat_net2pin_map, flat_net2pin_start_map;
  torch::Tensor net_weights, net_mask_all, net_mask_ignore_large_degrees, net_mask_ignore_large_weights;
  torch::Tensor pin_mask_ignore_fixed_macros;
  torch::Tensor pairs, weights;
  torch::Tensor net_flat_topo_sort, net_flat_topo_sort_start, pin_fa;
  torch::Tensor flat_pin_to, flat_pin_to_start, flat_pin_from;
};

/// Static timing graph, compact arc/pin CSR, boundary conditions, and endpoint metadata tensors.
struct TimingGraphTensors {
  torch::Tensor inrdelays, infdelays, inrtrans, inftrans, outcaps, out_rcaps, out_fcaps;
  torch::Tensor flat_inst_arcs_by_level, flat_inst_arcs_by_level_start;
  torch::Tensor flat_pin_to_graph, flat_pin_to_graph_start, flat_pin_to_graph_reverse, flat_pin_to_graph_start_reverse;
  torch::Tensor pin_pair_arc_keys, flat_pin_pair_arc_start, flat_pin_pair_arc_indices;
  torch::Tensor arc_level_start, arc_src_pin, arc_dst_pin, arc_inst_id, arc_libcell_id, arc_libarc_id;
  torch::Tensor arc_sense, arc_type, arc_offset;
  torch::Tensor pin_pred_start, pin_pred_pin, pin_pred_arc_id;
  torch::Tensor pin_succ_start, pin_succ_pin, pin_succ_arc_id;
  torch::Tensor endpoint_pin_ids, start_pin_ids, pin_to_inst_id, pin_to_node_id;
  torch::Tensor inst_topo_start, inst_topo_ids;
  torch::Tensor start_points, end_points, clock_pins, FF_ids;
  torch::Tensor endpoints_max_valid, endpoints_max_reason;
  torch::Tensor endpoints_constraint_max_valid, endpoints_constraint_max_reason;
  torch::Tensor endpoints_timing_check_max_valid, endpoints_timing_check_max_reason;
  torch::Tensor clk_pin_r_aat, clk_pin_f_aat, clk_pin_rtran, clk_pin_ftran;
  torch::Tensor net_flat_arcs_start, net_flat_arcs, inst_flat_arcs_start, inst_flat_arcs;
  torch::Tensor endpoints_constraint_arcs, endpoints_timing_check_arcs, net2driver_pin_map;
  torch::Tensor flat_libarc_check_types, pin_slack;
};

/// Liberty cell/pin/arc catalog tables and continuous/discrete gate-sizing state tensors.
struct SizingStateTensors {
  torch::Tensor main_id_2_cell_id_start, cell_id_2_arc_id_start, cell_id_2_libpin_id_start;
  torch::Tensor inst_main_id, inst_libcell_offset, inst_cell_id;
  torch::Tensor flat_libarc_info, flat_libcell_info;
  torch::Tensor flat_libcell_width, flat_libcell_height, flat_libcell_leakage;
  torch::Tensor flat_libcell_dont_use;
  torch::Tensor flat_libcell_main_id2size_vt_limit, main_id_is_sizeable;
  torch::Tensor inst_size_init, inst_leakage_init, inst_vt_init;
  torch::Tensor inst_size_lower, inst_size_upper, inst_vt_mask, inst_is_sizeable;
  torch::Tensor pin_2_libpin_offset, flat_lib_pin_offset_x, flat_lib_pin_offset_y;
  torch::Tensor flat_lib_pin_cap, flat_lib_pin_rcap, flat_lib_pin_fcap;
  torch::Tensor flat_lib_pin_cap_limit, flat_lib_pin_slew_limit;
  torch::Tensor effective_initial_size, real_size, size_logits, vt_logits;
  torch::Tensor continuous_size_trainable_mask;
};

/// PlaceDataCollection: strongly-typed device tensor collection shared by placement & timing ops.
struct PlaceDataCollection {
  PlaceDataCollection(const torch::Tensor& pos, const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, torch::Device device);

  /// Bin center coordinates of num_bins bins over fp_info, extended by
  /// padding bins on both sides.
  torch::Tensor bin_center_x_padded(const MacroPlaceDB& placedb, int padding, int num_bins_x) const;
  torch::Tensor bin_center_y_padded(const MacroPlaceDB& placedb, int padding, int num_bins_y) const;

  torch::Tensor pos;
  GeometryTensors geom;
  ConnectivityCsrTensors conn;
  TimingGraphTensors timing;
  SizingStateTensors sizing;

  /// Raw physical pin names, aligned with conn.pin2node_map.
  std::vector<std::string> pin_names;
  FloorplanInfo fp_info;
  torch::Device device;

  // cfg.timing.with_sta: Liberty arc LUT bank and sparse/hold timing views.
  ArcLutBank arcs_luts;
  std::shared_ptr<const ops::SparseTimingView> sparse_timing_view, sparse_min_timing_view;
  std::shared_ptr<const ops::HoldTimingData> hold_timing_data;
  std::shared_ptr<ops::PinPairWeights> pin2pin_weights;
  torch::Tensor endpoints_rRAT, endpoints_fRAT, backend_endpoint_rSlew, backend_endpoint_fSlew;
  std::optional<flows::TimingTopology> buffering_timing_topology;
  double buffering_timing_topology_dbu = 0., buffering_timing_topology_r_unit = 0.;
  double buffering_timing_topology_c_unit = 0., buffering_timing_topology_scale_factor = 1.;
  std::vector<std::string> clk_pin_names;
  std::vector<std::string> flat_lib_pin_names;  ///< empty when absent

  // Continuous sizing variables (with_sta and placement_sizing_mode != PlaceOnly or timing_opt_enabled).
  SizingParameterization sizing_parameterization = SizingParameterization::Logits;
  /// get_continuous_size_parameter: sizing.real_size or sizing.size_logits; undefined without sizing.
  torch::Tensor get_continuous_size_parameter() const;
  /// get_size_var: sizing.real_size, or lower + sigmoid(size_logits) * (upper - lower).
  torch::Tensor get_size_var() const;
  /// get_vt_var: softmax of the masked VT logits; inst_vt_init for fixed instances.
  torch::Tensor get_vt_var() const;

  /// Visit all defined named tensor fields in deterministic schema order (for dump/dev tools).
  void for_each_named_tensor(const std::function<void(std::string_view, torch::Tensor&)>& fn);
  void for_each_named_tensor(const std::function<void(std::string_view, const torch::Tensor&)>& fn) const;
  /// Move all defined tensors (and fp_info / arcs_luts) to device.
  void to_device_(torch::Device target_device);
  /// Cast all defined floating-point tensors in geom/conn/timing/sizing to dtype.
  void cast_floating_point_(torch::ScalarType dtype);
};

/// The part of BasicPlace.__init__ that runs before the ops are built.
/// compute_effective_initial_size / compute_init_size_logits with the
/// default lower clip (AIMP_SIZE_INIT_NORM_LOWER_CLIP overrides it).
std::vector<float> compute_effective_initial_size(const MacroPlaceDBTiming& timing);
std::vector<float> compute_init_size_logits(const MacroPlaceDBTiming& timing);

/// The continuous size/VT parameters BasicPlace.__init__ adds to data when
/// with_sta and (placement_sizing_mode != place_only or timing_opt_enabled).
void init_sizing_parameters(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, PlaceDataCollection& data,
                            std::vector<torch::Tensor>& size_params, std::vector<torch::Tensor>& vt_params);

struct BasicPlaceInit {
  /// init_pos (num_nodes * 2, cfg.io.dtype) and the overflow reference.
  BasicPlaceInit(const PlaceOptConfig& cfg, MacroPlaceDB& placedb);

  torch::Tensor init_pos;
  std::string overflow_reference_mode;
  double overflow_reference_area = 0;
};

struct EvalMetrics;

namespace ops {
class PinPos;
class SteinerTopo;
class RCTiming;
class TimingPropagation;
class MoveBoundary;
class PinWeightSum;
class ElectricOverflow;
class ElectricPotential;
class DrawPlace;
}  // namespace ops

/// PlaceOpCollection: the ops BasicPlace and PlaceObj build, placement-only.
struct PlaceOpCollection {
  std::function<torch::Tensor(const torch::Tensor&)> pin2pin_net_weight_op;
  std::shared_ptr<ops::PinPos> pin_pos_op;
  std::shared_ptr<ops::SteinerTopo> steiner_topo_op;
  std::shared_ptr<ops::RCTiming> elmore_delay_op;
  std::shared_ptr<ops::TimingPropagation> timing_propagation_op;
  std::shared_ptr<ops::MoveBoundary> move_boundary_op;
  std::function<torch::Tensor(const torch::Tensor&)> hpwl_op;
  std::shared_ptr<ops::PinWeightSum> pws_op;
  std::function<torch::Tensor(const torch::Tensor&)> rsmt_wl_op;
  std::shared_ptr<ops::DrawPlace> draw_place_op;
  // built by PlaceObj
  std::function<torch::Tensor(const torch::Tensor&)> wirelength_op;
  std::function<void(int64_t, const torch::Tensor&)> update_gamma_op;
  std::shared_ptr<ops::ElectricOverflow> density_overflow_op;
  std::shared_ptr<ops::ElectricPotential> density_op;
  std::function<void(const EvalMetrics&, const EvalMetrics&, int64_t)> update_density_weight_op;
  std::function<torch::Tensor(torch::Tensor, const torch::Tensor&)> precondition_op;
  std::function<torch::Tensor(torch::Tensor, double)> noise_op;
};

/// BasicPlace: GP-entry position, data collection and the ops shared by the
/// placement stages.
class BasicPlace {
 public:
  BasicPlace(const PlaceOptConfig& cfg, MacroPlaceDB& placedb);
  virtual ~BasicPlace() = default;

  std::unique_ptr<BasicPlaceInit> init;
  torch::Tensor pos;  ///< self.pos[0]: the init_pos storage as a leaf requiring grad
  std::unique_ptr<PlaceDataCollection> data_collections;
  std::vector<torch::Tensor> size_params, vt_params;  ///< self.size_params / self.vt_params
  PlaceOpCollection op_collections;
  bool read_lut_flag = true;  ///< FLUTE tables are read on the first rsmt_wl_op call

  /// plot: draw pos to <result_dir>/<design>/plot/iter<global>_g<gen>_local<iteration>[_final].png;
  /// iteration 9999 is the final plot.
  void plot(const PlaceOptConfig& cfg, int64_t iteration, const torch::Tensor& pos);

 private:
  /// _plot_state: kept on placedb in Python; one BasicPlace owns a placedb here.
  struct PlotClock {
    int64_t next_global = 0;
  } plot_clock_;

  void build_pin_pos(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb);
  void build_steiner_topo(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb);
  void build_move_boundary(const MacroPlaceDB& placedb);
  void build_hpwl();
  void build_pws(const MacroPlaceDB& placedb);
  void build_rsmt_wl(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb);
  void build_draw_placement(const MacroPlaceDB& placedb);
};

}  // namespace ecc_placeopt
