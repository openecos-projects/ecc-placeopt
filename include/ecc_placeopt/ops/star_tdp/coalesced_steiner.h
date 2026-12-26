#pragma once

#include <ecc_placeopt/config/star_tdp_config.h>
#include <ecc_placeopt/ops/star_tdp/star_pin_pair.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>

#include <torch/torch.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace ecc_placeopt::ops {

/// Optional per-net 3D global-route segment RC calibration (e.g. from ExactEgr).
/// Supplies directional layer-weighted R/C, routed H/V wirelengths for detour
/// inflation, and per-net routed 3D wire segments for local segment-level RC matching.
struct SteinerSegmentRcCalibration {
  struct WireSeg {
    int32_t x1_dbu = 0, y1_dbu = 0, x2_dbu = 0, y2_dbu = 0;
    uint8_t is_horiz = 0;
    float r_per_um = 0.0f;
    float c_per_um = 0.0f;
  };
  int64_t num_placement_nets = 0;
  double dbu_per_um = 1000.0;
  double coord_unscale = 1.0;
  double shift_x_dbu = 0.0;
  double shift_y_dbu = 0.0;
  int32_t gcell_pitch_dbu = 2000;
  double min_r_bound = 0.0;
  double max_r_bound = 0.0;
  double min_c_bound = 0.0;
  double max_c_bound = 0.0;
  double egr_congestion_ratio = -1.0;  // overflow_tracks / overflow_threshold when >= 0
  std::vector<uint8_t> net_valid;
  std::vector<double> net_r_x, net_c_x;
  std::vector<double> net_r_y, net_c_y;
  std::vector<double> net_gr_len_x_um, net_gr_len_y_um;
  std::vector<int64_t> net_seg_start;
  std::vector<WireSeg> segs;
};

/// Local 2*gamma Coalesced Smooth-Steiner (S4) Elmore + wire-load surrogate
/// and exact 2-axis Gershgorin Hessian majorizer.
///
/// Supports both the full data-net physical pin domain and compact LCB->FF
/// clock pin domains via optional `compact_to_native_pin_ids`.
class CoalescedSteiner {
 public:
  /// Build frozen Steiner topology with top-down `coalesce_tau_coord`
  /// coordinate coalescing from a fresh `SteinerTopo` snapshot.
  static CoalescedSteiner build(
      const StarPinPair& star,
      const SteinerTopo& topo,
      const torch::Tensor& pin_pos,
      const torch::Tensor& generic_caps,
      int64_t max_degree,
      double coalesce_tau_coord,
      const std::vector<int64_t>* compact_to_native_pin_ids = nullptr,
      int64_t native_pin_count = -1,
      const SteinerSegmentRcCalibration* seg_rc_cal = nullptr);

  /// Build directly from raw FLUTE topology tensors (for unit tests and
  /// standalone verification without constructing a full `SteinerTopo`).
  static CoalescedSteiner build_from_tensors(
      const StarPinPair& star,
      const torch::Tensor& net_flat_topo_sort,
      const torch::Tensor& net_flat_topo_sort_start,
      const torch::Tensor& pin_fa,
      const torch::Tensor& pin_relate_x,
      const torch::Tensor& pin_relate_y,
      const torch::Tensor& flat_net2pin_start_map,
      const torch::Tensor& pin_pos,
      const torch::Tensor& generic_caps,
      int64_t max_degree,
      double coalesce_tau_coord,
      int64_t topology_generation = 0,
      const std::vector<int64_t>* compact_to_native_pin_ids = nullptr,
      int64_t native_pin_count = -1,
      const SteinerSegmentRcCalibration* seg_rc_cal = nullptr);

  int64_t num_edges() const { return num_edges_; }
  int64_t max_depth() const { return max_depth_; }
  int64_t coalesced_axis_merges() const { return coalesced_axis_merges_; }
  int64_t topology_generation() const { return topology_generation_; }
  double coalesce_tau_coord() const { return coalesce_tau_coord_; }
  bool has_segment_rc_calibration() const { return has_seg_rc_cal_; }
  int64_t calibrated_edge_count() const { return calibrated_edge_count_; }
  double mean_r_scale() const { return mean_r_scale_; }
  double mean_c_scale() const { return mean_c_scale_; }
  double egr_congestion_ratio() const { return egr_congestion_ratio_; }

  /// Differentiable Coalesced Smooth-Steiner Elmore delay + load + optional second-moment
  /// impulse (`I = 2*B - D^2`) objective.
  /// `star_load_weight` is evaluated on Star pair lengths (e.g. 0.5*c*sink_cap_adj);
  /// `group_env_load` (shape [num_groups]) is applied to Steiner edges on ALL covered
  /// nets (`covered_net_mask`, `deg >= 2`) and to zero-normalized `NetLogSumExp` only
  /// on uncovered nets when `load_geometry == CoalescedSteinerLse`.
  /// Optional `impulse_weight` (shape [num_pairs], `eta_s = dL/dI_s`) adds the exact
  /// linear-time second-moment impulse pathway `sum_p eta_p * I[sink_edge[p]]`.
  torch::Tensor objective(const StarPinPair& star,
                          const torch::Tensor& pin_pos,
                          const torch::Tensor& generic_caps,
                          const torch::Tensor& delay_weight,
                          const torch::Tensor& star_load_weight,
                          const torch::Tensor& group_env_load,
                          StarDistance distance,
                          StarLoadGeometry load_geometry,
                          double gamma,
                          const torch::Tensor& impulse_weight = {}) const;

  /// Exact 2-axis Gershgorin rowsum diagonal majorizer (shape [2 * num_nodes]).
  torch::Tensor rowsum(const StarPinPair& star,
                       const torch::Tensor& pin_pos,
                       const torch::Tensor& generic_caps,
                       const torch::Tensor& delay_weight,
                       const torch::Tensor& star_load_weight,
                       const torch::Tensor& group_env_load,
                       const torch::Tensor& pin_to_node,
                       int64_t num_nodes,
                       int64_t num_movable,
                       StarDistance distance,
                       StarLoadGeometry load_geometry,
                       double gamma,
                       int elmore_axes = 2,
                       bool full_linear_slope = true,
                       const torch::Tensor& impulse_weight = {}) const;

  /// Per-edge Elmore delay slope (ps per placement coord) and edge length (um)
  /// for dynamic refresh (Unified DTR v2b).
  std::pair<torch::Tensor, torch::Tensor> edge_delay_slopes(
      const torch::Tensor& pin_pos,
      const torch::Tensor& delay_weight,
      StarDistance distance = StarDistance::L1,
      double gamma = 1.0) const;

  /// Bottom-up strict descendant sum over Steiner tree edges (shape [num_edges]).
  torch::Tensor bottom_up_descendant_sum(const torch::Tensor& edge_vals) const;

  // Device tensors (public for CUDA/CPU fused launchers and diagnostics)
  torch::Tensor covered_net_mask;      // [G] bool
  torch::Tensor is_deg_le3_net;        // [G] bool
  torch::Tensor uncovered_pair_mask;   // [P] bool
  torch::Tensor edge_group;            // [E] int64
  torch::Tensor parent_edge;           // [E] int64 (-1 for depth 0)
  torch::Tensor px_u, px_v, py_u, py_v;  // [E] int64 (compact pin IDs)
  torch::Tensor active_x, active_y;    // [E] uint8
  torch::Tensor desc_count;            // [E] float64/dtype
  torch::Tensor desc_active_cap;       // [E] float64 (sum of active descendant edge_c)
  torch::Tensor edge_r, edge_c;        // [E] float64 (calibrated Ohm/um, pF/um per segment)
  torch::Tensor group_c_scale;         // [G] float64 (calibrated wire-cap ratio for LSE/star load)
  torch::Tensor subtree_base_cap;      // [E] dtype
  torch::Tensor sink_edge_idx;         // [P] int64 (-1 if uncovered)
  torch::Tensor level_edges;           // [E] int64 (grouped by depth 0..max_depth-1)
  torch::Tensor level_parents;         // [E] int64

  // Host metadata (used by CPU fused kernels & CUDA level launch bounds)
  const std::vector<int64_t>& level_offsets_cpu() const { return level_offsets_cpu_; }
  const std::vector<int64_t>& edge_group_cpu() const { return edge_group_cpu_; }
  const std::vector<int64_t>& parent_edge_cpu() const { return parent_edge_cpu_; }
  const std::vector<int64_t>& px_u_cpu() const { return px_u_cpu_; }
  const std::vector<int64_t>& px_v_cpu() const { return px_v_cpu_; }
  const std::vector<int64_t>& py_u_cpu() const { return py_u_cpu_; }
  const std::vector<int64_t>& py_v_cpu() const { return py_v_cpu_; }
  const std::vector<uint8_t>& active_x_cpu() const { return active_x_cpu_; }
  const std::vector<uint8_t>& active_y_cpu() const { return active_y_cpu_; }
  const std::vector<int64_t>& sink_edge_idx_cpu() const { return sink_edge_idx_cpu_; }
  const std::vector<int64_t>& level_edges_cpu() const { return level_edges_cpu_; }
  const std::vector<int64_t>& level_parents_cpu() const { return level_parents_cpu_; }
  const std::vector<double>& desc_count_cpu() const { return desc_count_cpu_; }
  const std::vector<double>& desc_active_cap_cpu() const { return desc_active_cap_cpu_; }
  const std::vector<double>& edge_r_cpu() const { return edge_r_cpu_; }
  const std::vector<double>& edge_c_cpu() const { return edge_c_cpu_; }
  const std::vector<double>& group_c_scale_cpu() const { return group_c_scale_cpu_; }
  const std::vector<double>& subtree_base_cap_cpu() const { return subtree_base_cap_cpu_; }
  const std::vector<double>& own_pin_cap_cpu() const { return own_pin_cap_cpu_; }

  double r_unit = 0.0;
  double c_unit = 0.0;
  double units_per_um = 1.0;

 private:
  int64_t num_pins_ = 0;
  int64_t num_groups_ = 0;
  int64_t num_edges_ = 0;
  int64_t max_depth_ = 0;
  int64_t max_degree_ = 100;
  int64_t topology_generation_ = 0;
  int64_t coalesced_axis_merges_ = 0;
  double coalesce_tau_coord_ = 0.0;
  bool has_uncovered_pairs_ = false;
  bool has_covered_nets_ = false;
  bool has_rem_lse_nets_ = false;
  bool has_seg_rc_cal_ = false;
  int64_t calibrated_edge_count_ = 0;
  double mean_r_scale_ = 1.0;
  double mean_c_scale_ = 1.0;
  double egr_congestion_ratio_ = -1.0;

  std::vector<int64_t> level_offsets_cpu_;
  std::vector<int64_t> edge_group_cpu_, parent_edge_cpu_;
  std::vector<int64_t> px_u_cpu_, px_v_cpu_, py_u_cpu_, py_v_cpu_;
  std::vector<uint8_t> active_x_cpu_, active_y_cpu_;
  std::vector<int64_t> sink_edge_idx_cpu_;
  std::vector<int64_t> level_edges_cpu_, level_parents_cpu_;
  std::vector<double> desc_count_cpu_, desc_active_cap_cpu_, subtree_base_cap_cpu_, own_pin_cap_cpu_;
  std::vector<double> edge_r_cpu_, edge_c_cpu_, group_c_scale_cpu_;
};

}  // namespace ecc_placeopt::ops
