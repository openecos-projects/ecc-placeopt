#pragma once

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/config/star_tdp_config.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/macro_exclusion/row_gap_blockage.h>

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <tuple>
#include <vector>

namespace ecc_placeopt {
namespace flows {
class StarTdp;
}
namespace ops {
class TimingPropagation;
}
}  // namespace ecc_placeopt

namespace ecc_placeopt::ops {

/// K5a Mainline Macro Exclusion Field parameters
/// (`tent_rim` + `kappa_evac` + `taylor_kkt` + `timing_pull_shield=1.0`
///  + `margin_sync=1.0` + `step_invariant_decay=true`).
struct MacroExclusionConfig {
  double ov_start = 0.20;
  double ov_full = 0.085;
  double beta_max = 1.10;
  double bg_wl_scale = 0.0;
  int64_t warmup_iters = 110;
  int64_t ramp_iters = 40;
  double collar_rows = 1.0;
  double grid_pitch_rows = 1.0;
  double distance_blend = 0.15;
  double smooth_sigma_cells = 0.5;
  double ridge_smooth_rows = 3.0;
  double min_macro_rows = 2.0;
  double kappa_slack = 1.0;
  double row_margin = 5.0;
  double ratchet_decay = 1.0;
  double crit_wl_scale = 0.75;
  double timing_pull_shield = 1.0;
  double margin_sync = 1.0;
  bool step_invariant_decay = true;
  double reference_interval = 15.0;
  int64_t max_grid_dim = 4096;
};

struct MacroObstacleStats {
  int64_t macro_base_instances = 0;
  int64_t macro_shape_boxes = 0;
  int64_t row_gap_boxes = 0;
  int64_t total_obstacle_boxes = 0;
};

/// Extract all multi-row fixed macro shapes (grouping `.DREAMPlace.Shape` sub-rectangles
/// by base name) unified with uncovered `row_gap_boxes`.
std::pair<std::vector<RowGapBox>, MacroObstacleStats> extract_macro_and_gap_boxes(
    const MacroPlaceDB& placedb,
    const torch::Tensor& pos,
    double min_macro_rows = 2.0,
    bool include_row_gaps = true);

/// Exact O(nx * ny) 2D Euclidean Distance Transform (Felzenszwalb-Huttenlocher)
/// returning signed inward distance `s` (positive inside `mask`, in `pos_unit`).
std::vector<double> exact_signed_distance_2d(
    const std::vector<uint8_t>& mask,
    int64_t ny,
    int64_t nx,
    double h_g);

/// Uniform cubic B-spline evaluation (`val`, `d/dx`, `d/dy`) on a 2D `[ny, nx]` grid
/// (dispatches to fused CUDA kernel on CUDA tensors, OpenMP/scalar on CPU).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> eval_cubic_bspline_2d(
    const torch::Tensor& grid,
    const torch::Tensor& cx,
    const torch::Tensor& cy,
    double g_xl,
    double g_yl,
    double h_g);

/// K5a Differentiable Fixed-Macro Exclusion Potential + Secant MM Curvature Diagonal.
///
/// Builds the seamless `tent_rim` elliptic-streamline potential once from fixed
/// macro shapes + row-gap blockages. On designs without fixed macros or row gaps,
/// `has_obstacles()` is `false` and every method is an immediate zero-cost no-op.
class MacroExclusionField {
 public:
  using PositionOp = std::function<torch::Tensor(const torch::Tensor&)>;

  /// Build directly from `MacroPlaceDB` + `PlaceDataCollection`.
  MacroExclusionField(const MacroPlaceDB& placedb,
                      const PlaceDataCollection& data,
                      const torch::Tensor& pos,
                      const MacroExclusionConfig& cfg = {});

  /// Build from explicit obstacle boxes and movable node sizes (for unit tests).
  MacroExclusionField(const std::vector<RowGapBox>& boxes,
                      double xl,
                      double yl,
                      double xh,
                      double yh,
                      double row_height,
                      int64_t num_nodes,
                      int64_t num_movable,
                      const torch::Tensor& movable_size_x,
                      const torch::Tensor& movable_size_y,
                      const torch::Device& device,
                      const MacroExclusionConfig& cfg = {});

  bool has_obstacles() const { return has_obstacles_; }
  int64_t nx() const { return nx_; }
  int64_t ny() const { return ny_; }
  double g_xl() const { return g_xl_; }
  double g_yl() const { return g_yl_; }
  double h_g() const { return h_g_; }
  double delta() const { return delta_; }
  double psi_max() const { return psi_max_; }
  const MacroObstacleStats& stats() const { return stats_; }
  const torch::Tensor& grid() const { return grid_; }
  const torch::Tensor& pen_grid() const { return pen_grid_; }
  const torch::Tensor& movable_base_pull() const { return movable_base_pull_; }
  const torch::Tensor& movable_time_pull_slope() const { return movable_time_pull_slope_; }
  const torch::Tensor& movable_risk_gate() const { return movable_risk_gate_; }

  /// Reset or decay latched per-cell risk history (e.g. on inflation restart).
  void reset_history(double decay = 0.0);

  /// Schedule weight `beta(ov, iter)` with `ov_start=0.20 -> ov_full=0.085`,
  /// `warmup_iters=110`, `ramp_iters=40`, `beta_max=1.10`.
  double compute_beta(double overflow, int64_t cur_iter, int64_t first_star_iter) const;

  /// Recompute K5a per-movable-cell force-matched inward pull weights (`kappa_evac`
  /// + `taylor_kkt` + `timing_pull_shield=1.0` + `margin_sync=1.0` + `step_invariant_decay`).
  void refresh_criticality_pulls(
      const flows::StarTdp& star,
      const TimingPropagation* timing,
      const torch::Tensor& pos,
      const torch::Tensor& pin_pos,
      const torch::Tensor& p_wl,
      const PositionOp& wirelength_op,
      const PositionOp& pin_pos_op,
      double gamma,
      int64_t cur_iter);

  /// Differentiable exclusion potential `Phi_macro(pos)` with live `sync_mult` scaling.
  torch::Tensor objective(const torch::Tensor& pos,
                          double overflow,
                          int64_t cur_iter,
                          int64_t first_star_iter,
                          double sync_mult);

  /// Secant MM diagonal Hessian upper bound (shape `[2 * num_nodes]`).
  torch::Tensor diagonal_hessian(const torch::Tensor& pos,
                                 double overflow,
                                 int64_t cur_iter,
                                 int64_t first_star_iter,
                                 double sync_mult);

  /// Direct differentiable evaluation for explicit `(active_idx, weights)` (used by tests & `objective`).
  torch::Tensor eval_weighted_objective(const torch::Tensor& pos,
                                        const torch::Tensor& active_idx,
                                        const torch::Tensor& weights) const;

 private:
  void init_from_boxes(const std::vector<RowGapBox>& boxes,
                       double xl,
                       double yl,
                       double xh,
                       double yh,
                       double row_height,
                       const torch::Tensor& movable_size_x,
                       const torch::Tensor& movable_size_y,
                       const torch::Device& device);

  torch::Tensor query_stencil_candidates(const torch::Tensor& pos) const;
  torch::Tensor sample_penetration_depth(const torch::Tensor& cx, const torch::Tensor& cy) const;
  torch::Tensor effective_base_pull_for_candidates(const torch::Tensor& cand_idx, double sync_mult) const;

  MacroExclusionConfig cfg_;
  MacroObstacleStats stats_;
  int64_t num_nodes_ = 0;
  int64_t num_movable_ = 0;
  double row_height_ = 1.0;

  bool has_obstacles_ = false;
  int64_t nx_ = 0;
  int64_t ny_ = 0;
  double g_xl_ = 0.0;
  double g_yl_ = 0.0;
  double h_g_ = 1.0;
  double delta_ = 1.0;
  double psi_max_ = 0.0;

  torch::Tensor grid_;               // [ny, nx] float32
  torch::Tensor pen_grid_;           // [ny, nx] float32
  torch::Tensor support_mask_flat_;  // [ny * nx] bool

  torch::Tensor movable_half_w_;     // [M] float32
  torch::Tensor movable_half_h_;     // [M] float32
  torch::Tensor movable_base_pull_;        // [M] float32
  torch::Tensor movable_time_pull_slope_;  // [M] float32
  torch::Tensor movable_risk_gate_;        // [M] float32

  // Snapshot cache key: (star_gen, timing_gen, coeff_bits, margin_bits)
  bool has_cache_key_ = false;
  int64_t cached_star_gen_ = -1;
  int64_t cached_timing_gen_ = -1;
  double cached_coeff_ = -1.0;
  double cached_margin_ = -1.0;
  int64_t last_refresh_iter_ = -1;
  int64_t refresh_count_ = 0;
};

}  // namespace ecc_placeopt::ops
