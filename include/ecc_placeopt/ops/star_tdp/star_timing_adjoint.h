#pragma once

#include <ecc_placeopt/ops/timing_propagation/timing_native.h>

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>

namespace ecc_placeopt::ops {

/// Telemetry record from DynamicEndpointMargin (`drift_c1`).
struct EndpointMarginRecord {
  double alpha = 0.0;
  double eta = 0.0;
  double sigma_inst = 0.0;
  double sigma_med = 0.0;
  double sigma_eff = 0.0;
  double tau_shock = 0.0;
  double mean_viol = 0.0;
  double margin_raw = 0.0;
  double margin_eff = 0.0;
  double added_mass = 0.0;
  double added_mass_share = 0.0;
  int64_t viol_count = 0;
  bool mass_contracted = false;
};

/// Self-calibrated `drift_c1` dynamic boundary-layer soft-margin for endpoint
/// setup VJP (3-step median MAD shock, [0.26 -> 0.09] overflow ramp, 20-step
/// bisection for 1:1 horizontal mass cap).
class DynamicEndpointMargin {
 public:
  DynamicEndpointMargin(double scale = 1.0,
                        double max_mass_ratio = 1.0,
                        bool step_normalize = true,
                        double reference_interval = 15.0,
                        double ov_start = 0.26,
                        double ov_full = 0.09,
                        int64_t median_window = 3);

  void set_context(int64_t iteration,
                   double overflow,
                   double predicted_next_steps = 0.0,
                   double reference_interval = 0.0);
  void clear_history();

  /// Compute smooth endpoint TNS loss with detached-seed C1 boundary layer:
  ///   dL/ds_i = -sigmoid(-s_i / base_tau) - excess_mag_i
  /// Preserves exact Window-0 invariance (sigma_history empty => added_mass = 0).
  torch::Tensor compute_soft_tns(const torch::Tensor& soft_slack,
                                 double base_tau,
                                 EndpointMarginRecord* out_record = nullptr);

  const EndpointMarginRecord& last_record() const { return last_record_; }

 private:
  static double cpu_median(const torch::Tensor& values_1d);
  static double excess_mass_cpu(const torch::Tensor& pos_slack_f64,
                                const torch::Tensor& base_abs_f64,
                                double margin,
                                double base_tau);

  double scale_;
  double max_mass_ratio_;
  bool step_normalize_;
  double reference_interval_;
  double ov_start_;
  double ov_full_;
  int64_t median_window_;

  std::optional<int64_t> pending_iteration_;
  std::optional<double> pending_overflow_;
  std::optional<double> pending_next_steps_;
  std::optional<int64_t> last_iteration_;
  std::optional<int64_t> prev_forward_iteration_;
  std::optional<double> last_overflow_;
  std::optional<double> ema_horizon_;
  torch::Tensor prev_slack_cpu_;
  std::deque<double> sigma_history_;
  EndpointMarginRecord last_record_;
};

/// Result of `fossil_kkt` positive-slack multiplier release.
struct FossilKktReleaseResult {
  bool active = false;
  double alpha_ov = 0.0;
  double t_ref = 0.0;
  double global_floor = 0.0;
  int64_t released_pins = 0;
  double released_delay_share = 0.0;
  double released_cap_share = 0.0;
};

/// Step-invariant scale-equivariant `fossil_kkt` KKT multiplier release.
/// Mutates `committed` (delay rise/fall, load rise/fall) in place.
FossilKktReleaseResult apply_fossil_kkt_release(
    const std::array<torch::Tensor, 4>& fresh,
    std::array<torch::Tensor, 4>& committed,
    const torch::Tensor& cur_pin_slack,
    const torch::Tensor& prev_pin_slack,
    double overflow,
    double merge_tau_ps,
    double half_life_iters,
    double elapsed_iters,
    double gain,
    double reference_interval,
    std::optional<double> rat_ref_scale = std::nullopt);

/// Estimate native clock/required-time scale T_ref (95th pct finite positive RAT).
std::optional<double> estimate_timer_period_scale(const torch::Tensor& pin_r_rat,
                                                  const torch::Tensor& pin_f_rat);

/// Result of `Decoherence PI=2` non-accumulated proportional damping.
struct DecoherencePiResult {
  bool active = false;
  double alpha = 0.0;
  double cosine = 1.0;
  double decoherence = 0.0;
  double f_before = 0.0;
  double tau_target = 0.0;
  double k_p = 0.0;
  double pi_l1_boost_ratio = 1.0;
};

/// Non-accumulated proportional boundary-layer damping (`Decoherence PI=2`).
/// Uses `reference_delay` (pre-release nodrain delay history H_nodrain) to keep
/// cosine alignment invariant to `fossil_kkt` release. Does NOT mutate `committed`.
std::pair<std::array<torch::Tensor, 4>, DecoherencePiResult> apply_decoherence_pi_damping(
    const std::array<torch::Tensor, 4>& fresh,
    const std::array<torch::Tensor, 4>& committed,
    const std::array<torch::Tensor, 2>& reference_delay,
    double gain,
    double update_scale,
    double max_kp_mult,
    double alpha);

/// Snapshot-only arrival merges + optional dynamic endpoint boundary layer.
/// The forward uses the physical temperature; the VJP uses the measured
/// (optionally step-normalized) drift between the last two publications.
class StarTimingAdjoint : public std::enable_shared_from_this<StarTimingAdjoint> {
 public:
  StarTimingAdjoint(double tau,
                    bool drift,
                    bool step_normalize = false,
                    double min_horizon_steps = 15.0,
                    bool endpoint_boundary_margin = false,
                    double endpoint_margin_scale = 1.0,
                    double endpoint_margin_max_mass_ratio = 1.0,
                    double reference_interval = 15.0);

  void set_schedule_context(int64_t iteration,
                            double overflow,
                            double predicted_next_steps = 0.0,
                            double reference_interval = 0.0);
  void begin();
  void finish();
  void clear_history();
  double tau() const { return tau_; }
  void restore_tau(double value);

  TimingLanes merge(int64_t key, const torch::Tensor& index,
                    const TimingLanes& dest, const TimingLanes& src);

  /// Evaluate smooth endpoint TNS loss (applying `drift_c1` boundary layer if enabled).
  torch::Tensor compute_soft_tns(const torch::Tensor& eff_soft_slack);

  const EndpointMarginRecord* last_endpoint_margin() const {
    return endpoint_margin_ ? &endpoint_margin_->last_record() : nullptr;
  }

  const double forward_tau;
  torch::Tensor soft_tns;

 private:
  struct Observation { torch::Tensor candidate, group, weight; };
  using MergeLayout = std::tuple<int64_t, int64_t, int64_t>;  // key, candidates, groups
  double tau_;
  bool drift_;
  bool step_normalize_;
  double min_horizon_steps_;
  std::optional<int64_t> pending_iteration_;
  std::optional<double> pending_next_steps_;
  std::optional<int64_t> last_iteration_;
  std::optional<double> ema_horizon_;
  std::optional<DynamicEndpointMargin> endpoint_margin_;
  std::mutex observations_mutex_;
  std::map<int64_t, Observation> observations_;
  std::vector<MergeLayout> previous_layout_;
  torch::Tensor first_, second_, gap_;
};

}  // namespace ecc_placeopt::ops
