#pragma once

/// @file l_shape_routability.h
/// @brief The L-shape routability objective (CPU, discrete L directions,
/// translation gradient, electric density mode):
///   ops/routability/l_shape_segment.py       LShapeSegmentOp (discrete)
///   ops/routability/l_shape_electric_overflow.py  segment density map
///   ops/routability/l_shape_electric_potential.py LShapeElectricPotential
///     and SegmentElectricPotentialFunction (H/V split with directional
///     capacity and fixed-usage maps)
///   ops/routability/l_shape_energy_gradient.py solve_poisson_maps
///   ops/routability/l_shape_routability.py   LShapeRoutabilityOp
///
/// Rejected at construction: soft L assignment, the full (size) gradient
/// mode, fast mode, capacity augmented Lagrangian, boundary sources, the
/// GGR topology fast path and the RUDY density mode. Debug hashes, segment
/// snapshots and plots are not ported.

#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/dct/dct2_fft2.h>
#include <ecc_placeopt/ops/routability/prefix_segment.h>
#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/tensor_identity.h>

#include <torch/torch.h>

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>

namespace ecc_placeopt::ops {

class SteinerTopo;
class PinPos;

/// The routing maps an L-shape update supplies (prepare_l_shape_inputs_from_gpugr),
/// num_bins_x by num_bins_y.
struct LShapeTargets {
  torch::Tensor supply_map, demand_map, raw_wire_demand_map, supply_original;
  torch::Tensor supply_map_h, supply_map_v, demand_map_h, demand_map_v;
  torch::Tensor raw_wire_demand_map_h, raw_wire_demand_map_v, supply_original_h, supply_original_v;
  torch::Tensor fix_usage_map, fix_usage_map_h, fix_usage_map_v;
};

/// Components returned by compute_track_rho_components.
struct TrackRhoComponents {
  torch::Tensor rho_map, residual_tracks, overflow_map, utilization;
  torch::Tensor initial_density_tracks, density_seg_tracks, occupancy_tracks, capacity_tracks;
  torch::Tensor base_fixed_usage, macro_usage;
};

/// Track-space residual / overflow / utilization components with optional physical calibration.
TrackRhoComponents compute_track_rho_components(
    const torch::Tensor& density_seg_area, const torch::Tensor& supply_original,
    const torch::Tensor& fix_usage, double bin_area,
    const torch::Tensor& macro_source_map = {}, bool physical_calibration_flag = false,
    bool clamp_initial_density_to_capacity = false);

/// LShapeSegmentOp: rectangles of the L-shaped Steiner edges.
class LShapeSegmentOp {
 public:
  LShapeSegmentOp(double wire_width, double wire_width_h, double wire_width_v, bool use_directional_widths,
                  bool deterministic_backward, int midpoint_anchor_flag = 0);

  struct Segments {
    torch::Tensor segment_llx, segment_lly, segment_size_x, segment_size_y, segment_is_horizontal, segment_weight;
    torch::Tensor segment_edge_idx;
    int64_t num_segments = 0;
  };
  Segments operator()(const torch::Tensor& newx, const torch::Tensor& newy, const torch::Tensor& flat_from,
                      const torch::Tensor& flat_to, const torch::Tensor& l_directions);
  void reset_cache();

 private:
  struct Topology {
    bool valid = false;
    torch::Tensor valid_mask, valid_from, valid_to, valid_edge_idx, valid_l_directions;
    torch::Tensor valid_from_plan_order, valid_from_plan_unique, valid_from_plan_offsets;
    torch::Tensor valid_to_plan_order, valid_to_plan_unique, valid_to_plan_offsets;
  };
  Topology compute_topology(const torch::Tensor& flat_from, const torch::Tensor& flat_to, const torch::Tensor& l_directions,
                            int64_t num_vertices) const;
  torch::Tensor gather(const torch::Tensor& values, const Topology& topo, bool from) const;

  double wire_width_, wire_width_h_, wire_width_v_;
  bool use_directional_widths_, deterministic_backward_;
  int midpoint_anchor_flag_ = 0;
  std::optional<Topology> cached_topology_;
  std::optional<std::array<TensorIdentity, 3>> cached_tensor_ids_;
  std::array<int64_t, 3> cached_device_key_{};
};

/// LShapeElectricPotential with SegmentElectricPotentialFunction.
class LShapeElectricPotential {
 public:
  LShapeElectricPotential(const MacroPlaceDB& placedb, int64_t num_bins_x, int64_t num_bins_y, const LShapeTargets& targets,
                          bool deterministic_flag, bool prefix_kernel_flag = true,
                          bool physical_calibration_flag = false,
                          bool clamp_initial_density_to_capacity = false);

  /// energy of the H and V segment subsets, differentiable in segment_pos.
  torch::Tensor forward(const torch::Tensor& segment_pos, const torch::Tensor& segment_size_x,
                        const torch::Tensor& segment_size_y, const torch::Tensor& segment_is_horizontal,
                        const torch::Tensor& segment_weight);
  void update_targets(const LShapeTargets& targets);

  double xl, yl, xh, yh, bin_size_x, bin_size_y;
  int64_t num_bins_x, num_bins_y;
  bool deterministic_flag;
  bool prefix_kernel_flag = true;
  bool physical_calibration_flag = false;
  bool clamp_initial_density_to_capacity = false;
  LShapeTargets targets;
  torch::Tensor macro_source_map;
  torch::Tensor fixed_tracks_h, fixed_tracks_v;
  torch::Tensor bin_center_x, bin_center_y, padding_mask, initial_density_map;
  torch::Tensor inv_wu2_plus_wv2, wu_by_wu2_plus_wv2_half, wv_by_wu2_plus_wv2_half;
  std::shared_ptr<dct::DCT2> dct2;
  std::shared_ptr<dct::IDCT2> idct2;
  std::shared_ptr<dct::IDCT_IDXST> idct_idxst;
  std::shared_ptr<dct::IDXST_IDCT> idxst_idct;
  /// SegmentElectricPotentialFunction last maps of the last forward
  torch::Tensor last_density_map_h, last_density_map_v;
  torch::Tensor last_potential_map_h, last_potential_map_v;

 private:
  void init_bins();
  void init_dct();
};

/// LShapeElectricOverflow.compute_density_map: segment density with
/// bin-clamped sizes (for the overflow update).
class LShapeElectricOverflow {
 public:
  LShapeElectricOverflow(const MacroPlaceDB& placedb, int64_t num_bins_x, int64_t num_bins_y, bool deterministic_flag);
  torch::Tensor compute_density_map(const torch::Tensor& segment_pos, const torch::Tensor& segment_size_x,
                                    const torch::Tensor& segment_size_y, const torch::Tensor& segment_weight);

  double xl, yl, xh, yh, bin_size_x, bin_size_y;
  int64_t num_bins_x, num_bins_y;
  bool deterministic_flag;
  torch::Tensor bin_center_x, bin_center_y, padding_mask, initial_density_map;
};

/// LShapeRoutabilityOp
class LShapeRoutabilityOp {
 public:
  LShapeRoutabilityOp(const MacroPlaceDB& placedb, const PlaceOptConfig& cfg, double wire_width, int64_t num_bins_x,
                      int64_t num_bins_y, const LShapeTargets& targets);

  /// Differentiable routability cost of the current Steiner tree.
  torch::Tensor forward(const torch::Tensor& pos, SteinerTopo& steiner_topo_op, PinPos& pin_pos_op);
  /// get_density_map: H and V segment density maps of the current tree
  /// (no gradient); returns (density_map, density_map_h, density_map_v).
  std::array<torch::Tensor, 3> get_density_map(const torch::Tensor& pos, SteinerTopo& steiner_topo_op, PinPos& pin_pos_op);
  void update_targets(const LShapeTargets& targets);

  double wire_width;
  std::string gradient_mode = "translation";
  bool prefix_kernel_flag = true;
  int midpoint_anchor_flag = 1;
  int length_grad_flag = 0;
  bool physical_calibration_flag = true;
  std::unique_ptr<LShapeSegmentOp> segment_builder;
  std::unique_ptr<LShapeElectricPotential> density_op;
  std::unique_ptr<LShapeElectricOverflow> overflow_op;

 private:
  torch::Tensor compute_leibniz_length_surrogate(
      const torch::Tensor& newx, const torch::Tensor& newy,
      const torch::Tensor& flat_from, const torch::Tensor& flat_to,
      const LShapeSegmentOp::Segments& segments, const torch::Tensor& segment_pos,
      int mode) const;
  /// pin positions clamped to the routing box, the live tree, its edges and directions
  struct Tree {
    torch::Tensor newx, newy, flat_from, flat_to, l_directions;
  };
  Tree live_tree(const torch::Tensor& pos, SteinerTopo& steiner_topo_op, PinPos& pin_pos_op);

  const MacroPlaceDB& placedb_;
  double xl_, yl_, xh_, yh_;
  bool deterministic_flag_ = true;
  int64_t oob_check_counter_ = 0;
  torch::Tensor fallback_l_directions_;
};

}  // namespace ecc_placeopt::ops
