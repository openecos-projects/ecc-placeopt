#pragma once

#include <ecc_placeopt/ops/star_tdp/coalesced_steiner.h>
#include <ecc_placeopt/ops/star_tdp/dynamic_refresh.h>
#include <ecc_placeopt/ops/star_tdp/lcb_ff_clock.h>
#include <ecc_placeopt/ops/star_tdp/star_pin_pair.h>
#include <ecc_placeopt/ops/star_tdp/star_timing_adjoint.h>

#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <optional>

namespace ecc_placeopt::ops {
class TimingPropagation;
class SteinerTopo;
struct TimingMetrics;
}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::flows {

/// Result of scale-invariant active-support L1 lambda normalization for StarTdp.
struct ActiveSupportLambdaProbe {
  double ratio = 0.0;               ///< Bounded wl_l1_active / timing_l1 ratio.
  double raw_active_ratio = 0.0;    ///< Unbounded wl_l1_active / timing_l1 ratio.
  double p99_rel_cell_force = 0.0;  ///< Robust 99th-pct |g_timing| / max(|g_wl|, mean_wl_cell).
  int64_t active_cells = 0;         ///< Movable cells with non-zero timing gradient.
};

/// Normalize StarTdp lambda ratio with bounded active-support concentration:
/// preserves full chip-level `wl_l1_all / timing_l1` calibration when active
/// support is healthy (`K/N >= 1/max_concentration_mult`), while bounding the
/// concentration multiplier at `max_concentration_mult` (default 5.0) as
/// `K << N` so sparse post-S5B1 tails never suffer an `N/K` lambda singularity,
/// and enforcing a robust p99 per-cell force envelope cap.
ActiveSupportLambdaProbe compute_active_support_lambda_ratio(
    const torch::Tensor& timing_grad,
    const torch::Tensor& wl_grad,
    int64_t num_nodes,
    int64_t num_movable,
    double eff_kappa,
    double max_cell_force_mult = 12.0,
    double max_concentration_mult = 2.5);

/// Scale-invariant, KKT-consistent post-S5B1 restart lambda calibration:
/// - Preserves full timing-to-wirelength force ratio (`cand_lambda`) when S5B1 W1
///   shrinks TNS by 5-10x (no artificial `max_mult * prev_restart_lambda` ceiling).
/// - Enforces KKT complementary slackness via `sev = |tns| / (|tns| + 2 * t_ref)`:
///   both `target_lambda` and floor `lo` relax smoothly to 0 as timing closes (`sev -> 0`),
///   preventing stale-lambda congestion clumping on timing-met chips.
double compute_post_restart_lambda(
    double prev_restart_lambda,
    double cand_lambda,
    double ratio,
    double eff_kappa,
    double cur_tns_ps,
    double t_ref_ps);

/// Closed-loop runaway feedback damper for StarTdp `base_lambda_`:
/// when live realized force ratio `cur_base_lambda / live_ratio` exceeds
/// `runaway_mult * eff_kappa`, damps `base_lambda_` cleanly to `target_mult * cand_live_lambda`.
/// Leaves healthy refreshes (`live_k <= runaway_mult * eff_kappa`) untouched.
double compute_runaway_damped_lambda(
    double cur_base_lambda,
    double cand_live_lambda,
    double live_ratio,
    double eff_kappa,
    double runaway_mult = 3.0,
    double target_mult = 1.5);

/// Per-pin virtual balanced-repeater RC scaling for unbuffered high-fanout nets
/// (`fo > max_unbuffered_fo`) prior to S5B1 SpatialHFN construction.
/// Must be applied to BOTH forward RC (`rc * scale`) and backward detached VJP
/// (`vjp * scale`) to satisfy exact chain-rule consistency with physical geometry.
struct VirtualHfnRcScale {
  torch::Tensor load_scale;   ///< [num_pins] float64: max_unbuffered_fo / fo on HFN roots, else 1.0
  torch::Tensor delay_scale;  ///< [num_pins] float64: sqrt(max_unbuffered_fo / fo) on HFN sinks, else 1.0
  bool has_hfn = false;
};

VirtualHfnRcScale compute_virtual_hfn_rc_scales(
    const std::vector<int64_t>& group_pair_start,
    const torch::Tensor& root_pins,
    const torch::Tensor& sinks,
    int64_t num_pins,
    int64_t max_unbuffered_fo = 16);

/// Smooth endpoint-dual minimum-period epigraph loss term to blend with `soft_tns`
/// so worst-period frontier endpoints receive a participation-ratio-bounded boost
/// (`<= max_frontier_boost` over shallow TNS endpoints, and at most `epigraph_share`
/// of total TNS mass) without spiking `timing_l1` or collapsing global `lambda`.
/// Returns a zero scalar tensor when WNS >= 0 or <= 1 endpoint is active.
torch::Tensor compute_endpoint_dual_epigraph_loss(
    const torch::Tensor& endpoint_slacks,
    double base_tau_ps,
    double epigraph_share = 0.20,
    double max_frontier_boost = 4.0);

/// Price off-critical sibling branches ONLY on uncovered shared critical drivers (`fo >= 2`)
/// lacking a rooted `CoalescedSteiner` tree: when `covered_net_mask` is provided, covered
/// nets are left untouched so `CoalescedSteiner` computes exact `beta_d * c_e + c_e * anc_k_r_len`
/// with zero double-counting.
torch::Tensor apply_shared_branch_cap_pricing(
    const torch::Tensor& group_env_load,
    const torch::Tensor& delay_weight,
    const torch::Tensor& pair_len_um,
    const std::vector<int64_t>& group_pair_start,
    double r_unit,
    double c_unit,
    double cong_ratio = 0.0,
    const torch::Tensor& covered_net_mask = {});

/// Decide whether a StarTdp timing refresh should invoke full-chip 3D ExactEGR
/// calibration vs. reusing the previously cached segment RC calibration.
/// Small/medium designs (`num_nets < large_net_threshold`) keep per-refresh
/// resampling when `rc_resample_every_refresh` is enabled, while large designs
/// (`num_nets >= large_net_threshold`) resample on first refresh, on each
/// `rc_overflow_step` overflow drop, or every `large_refresh_stride` refreshes.
bool should_run_exact_egr_resample(
    bool has_cached_cal,
    bool rc_resample_every_refresh,
    int64_t num_nets,
    double overflow,
    double last_cal_overflow,
    double rc_overflow_step,
    int64_t refreshes_since_cal,
    int64_t large_net_threshold = 50000,
    int64_t large_refresh_stride = 4);

/// Per-PlaceObj timing carrier implementing the Coalesced Smooth-Steiner (S4)
/// + Clock=Steiner + Boundary-Layer Stabilizer (`drift_c1` x `Decoherence PI=2`
/// + `fossil_kkt`) + `stiffness_bridge` mainline.
/// Snapshots never own the GP autograd graph.
class StarTdp {
 public:
  using PositionOp = std::function<torch::Tensor(const torch::Tensor&)>;

  StarTdp(ops::StarPinPair pairs, const StarTdpConfig& cfg, torch::Tensor pin_to_node,
          int64_t num_nodes, int64_t num_movable,
          std::optional<ops::LcbFfClock> clock = std::nullopt,
          double row_height = 1.0);

  bool needs_snapshot() const { return dirty_; }
  bool active() const { return active_ && generation_ > 0 && lambda_ > 0.; }
  int64_t generation() const { return generation_; }
  int64_t first_refresh_iteration() const { return first_refresh_iteration_; }
  int64_t last_refresh_iteration() const { return previous_iteration_; }
  const StarTdpConfig& config() const { return cfg_; }
  const ops::StarPinPair& pairs() const { return pairs_; }
  bool uses_dynamic_refresh() const { return dynamic_refresh_.has_value(); }
  const ops::DynamicRefreshController* dynamic_refresh() const {
    return dynamic_refresh_ ? &*dynamic_refresh_ : nullptr;
  }
  ops::DynamicRefreshDecision check_dynamic_refresh_due(const torch::Tensor& pos, int64_t iteration);
  bool has_clock() const { return clock_.has_value() && clock_->has_leaf_clocks(); }
  const ops::LcbFfClock* clock() const { return has_clock() ? &*clock_ : nullptr; }
  const ops::CoalescedSteiner* steiner() const { return steiner_ ? &*steiner_ : nullptr; }
  const ops::CoalescedSteiner* clock_steiner() const { return clock_steiner_ ? &*clock_steiner_ : nullptr; }
  const torch::Tensor& delay_weight() const { return delay_weight_; }
  const torch::Tensor& star_load_weight() const { return star_load_weight_; }
  const torch::Tensor& group_env_load() const { return group_env_load_; }
  const torch::Tensor& total_pair_load_proxy() const { return total_pair_load_proxy_; }
  const torch::Tensor& generic_caps() const { return generic_caps_; }
  const torch::Tensor& clock_delay_weight() const { return clock_delay_weight_; }
  const torch::Tensor& clock_generic_caps() const { return clock_generic_caps_; }
  const torch::Tensor& pin_to_node() const { return pin_to_node_; }
  int64_t num_nodes() const { return num_nodes_; }
  int64_t num_movable() const { return num_movable_; }

  double base_lambda() const { return base_lambda_; }
  double effective_lambda() const { return lambda_; }
  double sync_multiplier() const { return sync_mult_; }
  double sync_anchor_multiplier() const { return sync_anchor_mult_; }
  double last_realized_kappa() const { return last_realized_kappa_; }
  double last_fresh_kappa() const { return last_fresh_kappa_; }
  double intra_window_sync_ratio() const {
    return std::max(sync_mult_ / std::max(sync_anchor_mult_, 1.0), 1.0);
  }
  double last_endpoint_margin_eff() const;
  double vjp_tau() const;
  void restore_vjp_tau(double value);
  void restore_lambda(double value);
  void deactivate();
  void restart();
  void invalidate() { dirty_ = true; }

  /// Update live `stiffness_bridge` multiplier from current movable-mean base
  /// preconditioner stiffness B(rho) = mean_pin_w + alpha * rho * mean_area.
  double update_stiffness_sync(double current_base_stiffness);

  /// Analytical unit-coefficient L1 timing force scale U_k(pin_pos) (no autograd).
  double unit_force_scale(const torch::Tensor& pin_pos) const;

  bool needs_rc_calibration(const ops::RCModes& caps, double overflow) const;
  bool needs_teacher_rc(const ops::RCModes& caps, double overflow) const;
  bool should_resample_exact_egr(int64_t num_nets, double overflow) const;

  ops::TimingMetrics refresh(const torch::Tensor& pos, const torch::Tensor& pin_pos,
      const ops::RCModes& caps, const ops::RCValues* teacher,
      const ops::SteinerTopo* steiner_topo,
      ops::TimingPropagation& timing, const PositionOp& pin_position,
      const PositionOp& wirelength, double gamma, double overflow, int64_t iteration,
      double wns_coeff, double tns_coeff,
      double current_base_stiffness = 0.0,
      double predicted_next_steps = 0.0,
      const ops::SteinerSegmentRcCalibration* seg_rc_cal = nullptr);

  torch::Tensor objective(const torch::Tensor& pin_pos, double gamma) const;
  torch::Tensor curvature(const torch::Tensor& pin_pos, double gamma, double alpha,
                          bool force_pair_load = false) const;
  void transport_momentum(torch::Tensor u, const torch::Tensor& v, const torch::Tensor& base,
                          const torch::Tensor& timing, double alpha);

 private:
  struct Calibration {
    ops::RCModes root_scale, delay_delta, reference_impulse, caps;
    double next_overflow = 0.;
  };
  using Adjoints = std::array<torch::Tensor, 4>;  // delay rise/fall, load rise/fall

  torch::Tensor eval_raw_objective(
      const torch::Tensor& pin_pos,
      const torch::Tensor& generic_caps,
      const torch::Tensor& delay_weight,
      const torch::Tensor& star_load_weight,
      const torch::Tensor& group_env_load,
      const torch::Tensor& impulse_weight,
      const ops::CoalescedSteiner* steiner,
      const torch::Tensor& clock_generic_caps,
      const torch::Tensor& clock_delay_weight,
      const ops::CoalescedSteiner* clock_steiner,
      double gamma,
      bool window0_envelope_gauge) const;

  double compute_unit_force_scale(
      const torch::Tensor& pin_pos,
      const torch::Tensor& generic_caps,
      const torch::Tensor& delay_weight,
      const torch::Tensor& total_pair_load,
      const ops::CoalescedSteiner* steiner,
      const torch::Tensor& clock_generic_caps,
      const torch::Tensor& clock_delay_weight,
      const ops::CoalescedSteiner* clock_steiner) const;

  const StarTdpConfig cfg_;
  ops::StarPinPair pairs_;
  std::optional<ops::LcbFfClock> clock_;
  torch::Tensor pin_to_node_;
  int64_t num_nodes_, num_movable_;
  double row_height_ = 1.0;
  bool active_ = false;
  bool dirty_ = true;
  bool restarted_ = false;
  int64_t generation_ = 0;
  int64_t first_refresh_iteration_ = -1;
  int64_t previous_iteration_ = -1;
  double lambda_ = 0.;
  double base_lambda_ = 0.;
  double prev_restart_lambda_ = 0.;
  double gen1_probe_tns_ = 0.;
  double base_lambda_kappa_ = 0.;
  double last_applied_ratio_ = 0.;
  double last_realized_kappa_ = 0.;
  double last_fresh_kappa_ = 0.;

  // Dynamic refresh controller (Unified DTR v2b, stiffness_coupled)
  std::optional<ops::DynamicRefreshController> dynamic_refresh_;

  // Stiffness-bridge intrawindow synchronization state
  double sync_base_stiffness_ = 0.0;
  double sync_anchor_mult_ = 1.0;
  double sync_mult_ = 1.0;
  double sync_unit_force_scale_ = 0.0;
  double sync_pi_boost_ratio_ = 1.0;

  std::optional<Calibration> calibration_;
  std::optional<ops::SteinerSegmentRcCalibration> last_seg_rc_cal_;
  double last_exact_egr_overflow_ = std::numeric_limits<double>::infinity();
  int64_t refreshes_since_exact_egr_ = 0;
  std::shared_ptr<ops::StarTimingAdjoint> timing_adjoint_;
  Adjoints history_;
  std::array<torch::Tensor, 2> nodrain_delay_history_;
  std::array<torch::Tensor, 2> impulse_history_;
  std::array<torch::Tensor, 2> clock_history_;
  torch::Tensor prev_pin_slack_;
  std::optional<ops::CoalescedSteiner> steiner_;
  std::optional<ops::CoalescedSteiner> clock_steiner_;
  torch::Tensor delay_weight_, star_load_weight_, group_env_load_, impulse_weight_, total_pair_load_proxy_, generic_caps_;
  torch::Tensor clock_delay_weight_, clock_generic_caps_;
  torch::Tensor carried_base_, carried_timing_;
  double carried_alpha_ = 1.;
};

}  // namespace ecc_placeopt::flows
