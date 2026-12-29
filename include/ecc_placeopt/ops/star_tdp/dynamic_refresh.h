#pragma once

#include <ecc_placeopt/config/star_tdp_config.h>
#include <ecc_placeopt/ops/star_tdp/coalesced_steiner.h>
#include <ecc_placeopt/ops/star_tdp/lcb_ff_clock.h>
#include <ecc_placeopt/ops/star_tdp/star_pin_pair.h>

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>

namespace ecc_placeopt::ops {

struct DynamicRefreshDecision {
  int64_t iteration = 0;
  bool due = false;
  std::string reason = "dynamic_hold";
  int64_t elapsed = 0;
  double r_geom = 0.0;
  double r_coupled = 0.0;
  double sync_mult = 1.0;
  double intra_sync_ratio = 1.0;
  double crit_disp_rms_um = 0.0;
  double crit_disp_rms_rows = 0.0;
};

/// Unified DTR v2b (`stiffness_coupled`) autonomous physical trust-region
/// controller for dynamic timing snapshot refresh.
///
/// Precomputes an O(M) anchor weight matrix `anchor_w2` (shape [2, M]) once
/// per snapshot refresh from data-net Star/Steiner slopes and optional LCB->FF
/// clock Steiner/Star slopes. Each outer step evaluates `r_coupled =
/// intra_sync_ratio * r_geom >= 1.0` in a single `torch::mv` call (< 0.1 ms).
class DynamicRefreshController {
 public:
  DynamicRefreshController(int64_t min_interval = 5,
                           int64_t max_interval = 22,
                           double geom_rows = 0.25);

  /// Capture movable anchor geometry and precompute [2, M] L2 trust-region weights.
  void on_snapshot_published(
      int64_t iteration,
      int64_t generation,
      const torch::Tensor& pos,
      const torch::Tensor& pin_pos,
      const StarPinPair& pairs,
      const torch::Tensor& delay_weight,
      const torch::Tensor& total_pair_load,
      const torch::Tensor& generic_caps,
      const torch::Tensor& pin_to_node,
      int64_t num_nodes,
      int64_t num_movable,
      double row_height,
      double coeff,
      const LcbFfClock* clock = nullptr,
      const CoalescedSteiner* clock_steiner = nullptr,
      bool clock_steiner_enabled = true,
      StarSurrogateMode surrogate_mode = StarSurrogateMode::CoalescedSteinerElmore,
      const torch::Tensor& clock_delay_weight = torch::Tensor(),
      const torch::Tensor& clock_generic_caps = torch::Tensor(),
      const CoalescedSteiner* steiner = nullptr);

  /// Evaluate O(M) stiffness-coupled geometric trust-region criterion.
  DynamicRefreshDecision check_due(const torch::Tensor& pos,
                                   int64_t iteration,
                                   double sync_mult,
                                   double intra_sync_ratio);

  void reset();

  int64_t min_interval() const { return min_interval_; }
  int64_t max_interval() const { return max_interval_; }
  double geom_rows() const { return geom_rows_; }
  std::optional<int64_t> anchor_iteration() const { return anchor_iteration_; }
  int64_t snapshot_generation() const { return snapshot_generation_; }
  double mean_char_len_um() const { return mean_char_len_um_; }
  double l_drv_mean_um() const { return l_drv_mean_um_; }
  double alpha_load_ps_per_um() const { return alpha_load_ps_per_um_; }
  int64_t step_check_count() const { return step_check_count_; }
  const DynamicRefreshDecision& last_check() const { return last_check_; }
  const torch::Tensor& anchor_w2() const { return anchor_w2_; }

 private:
  int64_t min_interval_ = 5;
  int64_t max_interval_ = 22;
  double geom_rows_ = 0.25;

  std::optional<int64_t> anchor_iteration_;
  int64_t snapshot_generation_ = 0;
  int64_t num_movable_ = 0;
  int64_t num_nodes_ = 0;
  double inv_pos_per_um_sq_ = 1.0;
  double row_h_um_ = 1.0;
  double mean_char_len_um_ = 1.0;
  double l_drv_mean_um_ = 0.0;
  double alpha_load_ps_per_um_ = 0.0;
  int64_t step_check_count_ = 0;

  torch::Tensor anchor_x_;   // [M] float32
  torch::Tensor anchor_y_;   // [M] float32
  torch::Tensor anchor_w2_;  // [2, M] float32: row 0 = r_geom^2 weights, row 1 = p_crit
  DynamicRefreshDecision last_check_;
};

}  // namespace ecc_placeopt::ops
