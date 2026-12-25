#pragma once

#include <cstdint>
#include <optional>

namespace ecc_placeopt {

namespace ops {
enum class StarDistance { L1, WeightedAverage, LogSumExp };
enum class StarSurrogateMode { StarElmore, CoalescedSteinerElmore };
enum class StarLoadGeometry { Pair, NetLogSumExp, CoalescedSteinerLse };
enum class StarLoadSign { Clamp, Signed, Zero };
enum class StarRefreshMode { Fixed, Dynamic };
}  // namespace ops

struct StarTdpConfig {
  // Core differentiable surrogate (Coalesced Smooth-Steiner S4 mainline)
  ops::StarDistance distance = ops::StarDistance::LogSumExp;
  ops::StarSurrogateMode surrogate_mode = ops::StarSurrogateMode::CoalescedSteinerElmore;
  ops::StarLoadGeometry load_geometry = ops::StarLoadGeometry::CoalescedSteinerLse;
  ops::StarLoadSign load_sign = ops::StarLoadSign::Clamp;
  int64_t steiner_max_degree = 1000000;

  // LCB->FF leaf clock propagation & Steiner (auto-guards via movable-LCB detection)
  bool lcb_ff_clock_enabled = true;
  bool lcb_ff_clock_steiner_enabled = true;

  // Timing objective & snapshot adjoint temperature
  bool combined_loss = false;
  bool smooth_extremum = true;
  bool drift_vjp_temperature = true;
  bool drift_vjp_step_normalize = true;
  double extremum_tau_ps = 1.0;

  // Gain calibration & stiffness-coupled intrawindow bridge
  double kappa = 0.095;
  std::optional<double> fixed_lambda;
  bool stiffness_bridge = true;
  double stiffness_bridge_max_multiplier = 3.0;

  // Steiner / 3D ExactEgr teacher RC & per-segment coefficient calibration
  bool rc_calibration = true;
  bool exact_egr_rc_calibration = true;
  bool rc_resample_every_refresh = true;
  double rc_overflow_step = 0.05;
  double rc_activation_overflow = 0.50;

  // Boundary-layer stabilizer (drift_c1 x Decoherence PI=2) + fossil_kkt release
  bool accumulate = true;
  double accumulate_gain = 0.2;
  double history_reference_interval = 15.0;
  bool endpoint_boundary_margin = true;
  double endpoint_margin_scale = 1.0;
  double endpoint_margin_max_mass_ratio = 1.0;
  bool satisfied_release_enabled = true;
  double satisfied_release_half_life = 45.0;
  bool boundary_pi_damping = true;
  double boundary_pi_gain = 2.0;

  // Curvature preconditioner & optimizer momentum transport
  bool curvature = true;
  int elmore_rowsum_axes = 2;
  bool rowsum_full_linear_slope = true;
  bool refresh_nesterov_state = true;
  bool momentum_transport = true;
  bool recalibrate_on_restart = false;

  // Dynamic refresh cadence (Unified DTR v2b, stiffness-coupled)
  ops::StarRefreshMode refresh_mode = ops::StarRefreshMode::Dynamic;
  int64_t dynamic_refresh_min_interval = 5;
  int64_t dynamic_refresh_max_interval = 22;
  double dynamic_refresh_geom_rows = 0.25;

  // Macro exclusion field (K5a) & row-gap blockages (auto no-op when absent)
  bool macro_exclusion_enabled = true;
  bool row_gap_blockages_enabled = true;

  // D-metric timing-aware legalization
  bool d_metric_legalize = true;
  double d_metric_legalize_max_weight = 64.0;
  double d_metric_legalize_anchor_boost = 0.5;
};

}  // namespace ecc_placeopt
