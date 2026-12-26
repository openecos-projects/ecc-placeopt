#include <ecc_placeopt/ops/star_tdp/star_timing_adjoint.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace ecc_placeopt::ops {
namespace {

constexpr double kMadToSigma = 1.4826;
constexpr double kLogisticScale = 1.70;
constexpr int kBisectionSteps = 20;
constexpr double kRatSentinel = 8.0e7;

double scalar_median_vec(std::vector<double> vals) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  const size_t n = vals.size();
  const size_t mid = n / 2;
  if (n % 2 == 1) return vals[mid];
  return 0.5 * (vals[mid - 1] + vals[mid]);
}

}  // namespace

DynamicEndpointMargin::DynamicEndpointMargin(double scale,
                                             double max_mass_ratio,
                                             bool step_normalize,
                                             double reference_interval,
                                             double ov_start,
                                             double ov_full,
                                             int64_t median_window)
    : scale_(std::max(scale, 0.0)),
      max_mass_ratio_(std::max(max_mass_ratio, 0.0)),
      step_normalize_(step_normalize),
      reference_interval_(std::max(reference_interval, 1.0)),
      ov_start_(ov_start),
      ov_full_(ov_full),
      median_window_(std::max<int64_t>(median_window, 1)) {}

void DynamicEndpointMargin::set_context(int64_t iteration,
                                        double overflow,
                                        double predicted_next_steps,
                                        double reference_interval) {
  pending_iteration_ = iteration;
  if (std::isfinite(overflow)) pending_overflow_ = overflow;
  if (std::isfinite(predicted_next_steps) && predicted_next_steps > 0.0) {
    pending_next_steps_ = std::max(predicted_next_steps, 1.0);
  }
  if (std::isfinite(reference_interval) && reference_interval > 0.0) {
    reference_interval_ = std::max(reference_interval, 1.0);
  }
}

void DynamicEndpointMargin::clear_history() {
  pending_iteration_.reset();
  pending_overflow_.reset();
  pending_next_steps_.reset();
  last_iteration_.reset();
  prev_forward_iteration_.reset();
  last_overflow_.reset();
  ema_horizon_.reset();
  prev_slack_cpu_ = torch::Tensor();
  sigma_history_.clear();
  last_record_ = EndpointMarginRecord{};
}

double DynamicEndpointMargin::cpu_median(const torch::Tensor& values_1d) {
  const auto arr = values_1d.detach().to(torch::kCPU, torch::kFloat64).reshape({-1});
  const int64_t n = arr.numel();
  if (n == 0) return 0.0;
  const auto sorted = std::get<0>(torch::sort(arr));
  const int64_t mid = n / 2;
  if (n % 2 == 1) return sorted[mid].item<double>();
  return 0.5 * (sorted[mid - 1].item<double>() + sorted[mid].item<double>());
}

double DynamicEndpointMargin::excess_mass_cpu(const torch::Tensor& pos_slack_f64,
                                              const torch::Tensor& base_abs_f64,
                                              double margin,
                                              double base_tau) {
  if (margin <= base_tau || pos_slack_f64.numel() == 0) return 0.0;
  const double blend = std::min(1.0, (margin - base_tau) / std::max(base_tau, 1e-30));
  if (blend <= 0.0) return 0.0;
  const auto scaled = (pos_slack_f64 / margin).clamp(0.0, 60.0);
  const auto env = torch::exp(-scaled);
  const auto excess = blend * (env - base_abs_f64).clamp_min(0.0);
  return excess.sum().item<double>();
}

torch::Tensor DynamicEndpointMargin::compute_soft_tns(const torch::Tensor& soft_slack,
                                                      double base_tau,
                                                      EndpointMarginRecord* out_record) {
  const double tau = std::max(base_tau, 1e-30);
  const auto slack_flat = soft_slack.reshape({-1});
  const auto finite = torch::isfinite(slack_flat);
  const auto finite_slack = slack_flat.masked_select(finite);
  if (finite_slack.numel() == 0) {
    last_record_ = EndpointMarginRecord{};
    if (out_record) *out_record = last_record_;
    return torch::zeros({}, soft_slack.options());
  }

  // Consume schedule context
  if (pending_iteration_) {
    last_iteration_ = *pending_iteration_;
    pending_iteration_.reset();
  }
  if (pending_overflow_) {
    last_overflow_ = *pending_overflow_;
    pending_overflow_.reset();
  }
  if (pending_next_steps_) {
    const double ns = *pending_next_steps_;
    pending_next_steps_.reset();
    if (ns > 0.0) {
      ema_horizon_ = ema_horizon_ ? (0.65 * ns + 0.35 * (*ema_horizon_)) : ns;
    }
  }

  const auto base_loss = tau * torch::nn::functional::softplus(-finite_slack / tau).sum();

  // Compute detached causal shock & boundary-layer envelope under NoGradGuard
  torch::Tensor excess_mag_finite;
  EndpointMarginRecord rec;
  {
    torch::NoGradGuard no_grad;
    const auto s_det = slack_flat.detach();
    const auto base_abs = torch::sigmoid((-s_det / tau).clamp(-60.0, 60.0));

    std::optional<int64_t> elapsed_steps;
    const bool same_or_earlier = last_iteration_ && prev_forward_iteration_
        && (*last_iteration_ <= *prev_forward_iteration_);
    if (last_iteration_ && prev_forward_iteration_ && (*last_iteration_ > *prev_forward_iteration_)) {
      elapsed_steps = *last_iteration_ - *prev_forward_iteration_;
    }

    const auto cur_cpu = s_det.to(torch::kCPU, torch::kFloat64);
    const auto finite_cpu = finite.to(torch::kCPU, torch::kBool);
    if (!same_or_earlier && prev_slack_cpu_.defined() && prev_slack_cpu_.sizes() == cur_cpu.sizes()) {
      const auto both_finite = finite_cpu & torch::isfinite(prev_slack_cpu_);
      const auto crit_cohort = both_finite & ((cur_cpu <= 0.0) | (prev_slack_cpu_ <= 0.0));
      const auto mask_use = crit_cohort.any().item<bool>() ? crit_cohort : both_finite;
      if (mask_use.any().item<bool>()) {
        const auto diffs = (cur_cpu.masked_select(mask_use) - prev_slack_cpu_.masked_select(mask_use)).abs();
        double sigma_val = kMadToSigma * cpu_median(diffs);
        if (step_normalize_ && elapsed_steps && *elapsed_steps > 0) {
          sigma_val *= reference_interval_ / static_cast<double>(*elapsed_steps);
        }
        if (std::isfinite(sigma_val) && sigma_val > 0.0) {
          rec.sigma_inst = sigma_val;
          sigma_history_.push_back(sigma_val);
          while (static_cast<int64_t>(sigma_history_.size()) > median_window_) {
            sigma_history_.pop_front();
          }
        }
      }
    }
    prev_slack_cpu_ = cur_cpu;
    if (last_iteration_) prev_forward_iteration_ = *last_iteration_;

    std::vector<double> recent(sigma_history_.begin(), sigma_history_.end());
    rec.sigma_med = scalar_median_vec(recent);
    double eff_horizon = reference_interval_;
    if (step_normalize_ && ema_horizon_) {
      eff_horizon = std::max({*ema_horizon_, reference_interval_, 1.0});
      rec.sigma_eff = rec.sigma_med * (eff_horizon / reference_interval_);
    } else {
      rec.sigma_eff = rec.sigma_med;
    }
    rec.tau_shock = rec.sigma_eff / kLogisticScale;

    const auto viol_mask = finite & (s_det <= 0.0);
    rec.viol_count = viol_mask.sum().item<int64_t>();
    double viol_mass = 0.0;
    if (rec.viol_count > 0) {
      viol_mass = base_abs.masked_select(viol_mask).to(torch::kFloat64).sum().item<double>();
      rec.mean_viol = (-s_det.masked_select(viol_mask)).to(torch::kFloat64).mean().item<double>();
    }

    // Overflow ramp [ov_start -> ov_full]; Window-0 has empty sigma_history => alpha = 0!
    if (recent.empty() || !last_overflow_ || *last_overflow_ >= ov_start_) {
      rec.alpha = 0.0;
    } else if (*last_overflow_ <= ov_full_) {
      rec.alpha = 1.0;
    } else {
      const double denom = std::max(ov_start_ - ov_full_, 1e-6);
      rec.alpha = std::clamp((ov_start_ - *last_overflow_) / denom, 0.0, 1.0);
    }

    rec.eta = (rec.sigma_eff > 0.0 && (rec.sigma_eff + rec.mean_viol) > 0.0)
        ? (rec.sigma_eff / (rec.sigma_eff + rec.mean_viol))
        : 0.0;
    rec.margin_raw = scale_ * rec.alpha * rec.eta * rec.tau_shock;

    if (rec.alpha > 0.0 && rec.viol_count > 0 && viol_mass > 0.0
        && max_mass_ratio_ > 0.0 && rec.margin_raw > tau) {
      const double cap_budget = max_mass_ratio_ * viol_mass;
      const auto cand_mask = finite & (s_det <= 14.0 * rec.margin_raw);
      if (cand_mask.any().item<bool>()) {
        const auto pos_s_cpu = s_det.masked_select(cand_mask).clamp_min(0.0).to(torch::kCPU, torch::kFloat64);
        const auto base_a_cpu = base_abs.masked_select(cand_mask).to(torch::kCPU, torch::kFloat64);
        const double raw_mass = excess_mass_cpu(pos_s_cpu, base_a_cpu, rec.margin_raw, tau);
        if (raw_mass <= cap_budget) {
          rec.margin_eff = rec.margin_raw;
        } else {
          rec.mass_contracted = true;
          double lo = tau;
          double hi = rec.margin_raw;
          for (int it = 0; it < kBisectionSteps; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (excess_mass_cpu(pos_s_cpu, base_a_cpu, mid, tau) <= cap_budget) {
              lo = mid;
            } else {
              hi = mid;
            }
          }
          rec.margin_eff = lo;
        }

        if (rec.margin_eff > tau) {
          const double blend = std::min(1.0, (rec.margin_eff - tau) / tau);
          const auto s_fin_det = finite_slack.detach();
          const auto safe_pos = s_fin_det.clamp_min(0.0);
          const auto env = torch::exp(-(safe_pos / rec.margin_eff).clamp(0.0, 60.0));
          const auto base_fin_abs = torch::sigmoid((-s_fin_det / tau).clamp(-60.0, 60.0));
          const auto ex = blend * (env - base_fin_abs).clamp_min(0.0);
          rec.added_mass = ex.to(torch::kFloat64).sum().item<double>();
          rec.added_mass_share = rec.added_mass / viol_mass;
          if (rec.added_mass > 1e-12) {
            excess_mag_finite = ex.to(finite_slack.scalar_type());
          }
        }
      }
    }
  }

  last_record_ = rec;
  if (out_record) *out_record = rec;
  if (excess_mag_finite.defined()) {
    // Exact detached-seed C1 boundary layer: d/ds_i(-excess_mag_i * s_i) = -excess_mag_i
    return base_loss - (excess_mag_finite * finite_slack).sum();
  }
  return base_loss;
}

std::optional<double> estimate_timer_period_scale(const torch::Tensor& pin_r_rat,
                                                  const torch::Tensor& pin_f_rat) {
  const auto& rat = (pin_r_rat.defined() && pin_r_rat.numel() > 0) ? pin_r_rat : pin_f_rat;
  if (!rat.defined() || rat.numel() == 0) return std::nullopt;
  torch::NoGradGuard no_grad;
  const auto flat = rat.detach().to(torch::kFloat32).reshape({-1});
  const auto valid = torch::isfinite(flat) & (flat > 0.0) & (flat < kRatSentinel);
  const auto vals = flat.masked_select(valid);
  if (vals.numel() == 0) return std::nullopt;
  const int64_t k = std::clamp<int64_t>(
      static_cast<int64_t>(std::llround(0.95 * static_cast<double>(vals.numel()))),
      1, vals.numel());
  const double v = std::get<0>(vals.kthvalue(k)).item<double>();
  if (std::isfinite(v) && v > 0.0) return v;
  return std::nullopt;
}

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
    std::optional<double> rat_ref_scale) {
  torch::NoGradGuard no_grad;
  FossilKktReleaseResult out;
  if (!cur_pin_slack.defined() || !prev_pin_slack.defined() || !committed[0].defined()) return out;
  const int64_t n = committed[0].numel();
  if (n <= 0 || cur_pin_slack.numel() < n || prev_pin_slack.numel() < n) return out;

  // Post-spreading overflow gate [0.35 -> 0.15]
  double alpha_ov = 1.0;
  if (std::isfinite(overflow)) {
    if (overflow >= 0.35) alpha_ov = 0.0;
    else if (overflow <= 0.15) alpha_ov = 1.0;
    else alpha_ov = std::clamp((0.35 - overflow) / (0.35 - 0.15), 0.0, 1.0);
  }
  out.alpha_ov = alpha_ov;
  if (alpha_ov <= 0.0) return out;

  const auto device = committed[0].device();
  const auto s = cur_pin_slack.detach().reshape({-1}).narrow(0, 0, n).to(device, torch::kFloat64);
  const auto s_prev = prev_pin_slack.detach().reshape({-1}).narrow(0, 0, n).to(device, torch::kFloat64);
  const auto finite_both = torch::isfinite(s) & torch::isfinite(s_prev)
      & (s.abs() < kRatSentinel) & (s_prev.abs() < kRatSentinel);

  double t_ref = 0.0;
  if (rat_ref_scale && std::isfinite(*rat_ref_scale) && *rat_ref_scale > 0.0) {
    t_ref = *rat_ref_scale;
  } else {
    const auto pos_s = s.masked_select(finite_both & (s > 0.0));
    if (pos_s.numel() > 0) {
      const int64_t k95 = std::clamp<int64_t>(
          static_cast<int64_t>(std::llround(0.95 * static_cast<double>(pos_s.numel()))),
          1, pos_s.numel());
      t_ref = std::get<0>(pos_s.kthvalue(k95)).item<double>();
    }
  }
  out.t_ref = t_ref;

  const double sigma_global = (std::isfinite(merge_tau_ps) && merge_tau_ps > 0.0)
      ? (kLogisticScale * merge_tau_ps) : 0.0;
  const double ref_dt = std::max(reference_interval > 0.0 ? reference_interval : 15.0, 1.0);
  const double dt = std::max(elapsed_iters > 0.0 ? elapsed_iters : ref_dt, 1.0);
  const double global_floor = std::max({0.10 * t_ref, 6.0 * sigma_global, 1e-9});
  out.global_floor = global_floor;

  const auto s_min = torch::minimum(s, s_prev);
  const auto ds_abs = (s - s_prev).abs() * (ref_dt / dt);
  const auto s_safe = (4.0 * ds_abs).clamp_min(global_floor);

  auto q = torch::zeros({n}, s.options());
  auto h_abs = torch::zeros({n}, s.options());
  for (std::size_t i = 0; i < 4; ++i) {
    if (fresh[i].defined() && fresh[i].numel() >= n) {
      q.add_(fresh[i].detach().reshape({-1}).narrow(0, 0, n).to(device, torch::kFloat64).abs());
    }
    if (committed[i].defined() && committed[i].numel() >= n) {
      h_abs.add_(committed[i].detach().reshape({-1}).narrow(0, 0, n).to(device, torch::kFloat64).abs());
    }
  }
  const double activity_scale = std::max(gain, 0.0);
  const auto inactive = (h_abs > 0.0) & ((activity_scale * q) <= 0.01 * h_abs);
  const auto cand = finite_both & inactive & (s_min > s_safe);

  const auto u = ((s_min - s_safe) / s_safe.clamp_min(1e-9)).clamp(0.0, 1.0);
  const auto smooth_u = u * u * (3.0 - 2.0 * u);
  const double hl = std::max(half_life_iters, 1.0);
  const double max_drop = alpha_ov * (1.0 - std::exp2(-dt / hl));
  const auto keep = torch::where(cand, 1.0 - smooth_u * max_drop, torch::ones_like(s));

  const double delay_before =
      committed[0].detach().to(torch::kFloat64).abs().sum().item<double>()
      + committed[1].detach().to(torch::kFloat64).abs().sum().item<double>();
  const double cap_before =
      committed[2].detach().to(torch::kFloat64).abs().sum().item<double>()
      + committed[3].detach().to(torch::kFloat64).abs().sum().item<double>();

  for (std::size_t i = 0; i < 4; ++i) {
    if (committed[i].defined()) {
      committed[i] = committed[i] * keep.to(committed[i].device(), committed[i].scalar_type());
    }
  }

  const double delay_after =
      committed[0].detach().to(torch::kFloat64).abs().sum().item<double>()
      + committed[1].detach().to(torch::kFloat64).abs().sum().item<double>();
  const double cap_after =
      committed[2].detach().to(torch::kFloat64).abs().sum().item<double>()
      + committed[3].detach().to(torch::kFloat64).abs().sum().item<double>();

  out.released_pins = cand.sum().item<int64_t>();
  out.active = out.released_pins > 0;
  out.released_delay_share = delay_before > 0.0 ? std::max(delay_before - delay_after, 0.0) / delay_before : 0.0;
  out.released_cap_share = cap_before > 0.0 ? std::max(cap_before - cap_after, 0.0) / cap_before : 0.0;
  return out;
}

std::pair<std::array<torch::Tensor, 4>, DecoherencePiResult> apply_decoherence_pi_damping(
    const std::array<torch::Tensor, 4>& fresh,
    const std::array<torch::Tensor, 4>& committed,
    const std::array<torch::Tensor, 2>& reference_delay,
    double gain,
    double update_scale,
    double max_kp_mult,
    double alpha) {
  torch::NoGradGuard no_grad;
  DecoherencePiResult rec;
  rec.alpha = alpha;
  if (alpha <= 0.0 || max_kp_mult <= 0.0 || !committed[0].defined() || committed[0].numel() <= 0) {
    return {committed, rec};
  }
  const int64_t n = committed[0].numel();
  const auto q_abs = (fresh[0].detach().reshape({-1}).narrow(0, 0, n).to(torch::kFloat64).abs()
                      + fresh[1].detach().reshape({-1}).narrow(0, 0, n).to(torch::kFloat64).abs());
  const bool use_ref = reference_delay[0].defined() && reference_delay[1].defined()
      && reference_delay[0].numel() >= n;
  const auto& ref0 = use_ref ? reference_delay[0] : committed[0];
  const auto& ref1 = use_ref ? reference_delay[1] : committed[1];
  const auto h_abs = (ref0.detach().reshape({-1}).narrow(0, 0, n).to(torch::kFloat64).abs()
                      + ref1.detach().reshape({-1}).narrow(0, 0, n).to(torch::kFloat64).abs());

  const double q_l1 = q_abs.sum().item<double>();
  const double h_l1 = h_abs.sum().item<double>();
  if (q_l1 <= 0.0 || h_l1 <= 0.0) return {committed, rec};

  const double q_norm = q_abs.norm().item<double>();
  const double h_norm = h_abs.norm().item<double>();
  const double denom_cos = std::max(q_norm * h_norm, 1e-300);
  rec.cosine = std::clamp((q_abs * h_abs).sum().item<double>() / denom_cos, 0.0, 1.0);
  rec.decoherence = 1.0 - rec.cosine;

  const double u_scale = std::max(update_scale, 0.0);
  rec.f_before = (u_scale * q_l1) / h_l1;
  rec.tau_target = std::min(0.5, std::max(gain, 0.0) * alpha * std::max(rec.decoherence, 0.0));
  if (rec.f_before >= rec.tau_target || rec.tau_target <= 0.0) {
    return {committed, rec};
  }

  const double raw_kp = (rec.tau_target * h_l1 - u_scale * q_l1)
      / std::max((1.0 - rec.tau_target) * q_l1, 1e-12);
  const double max_kp = std::max(max_kp_mult, 0.0) * std::max(u_scale, std::max(gain, 0.0));
  rec.k_p = std::clamp(raw_kp, 0.0, max_kp);
  if (rec.k_p <= 0.0) return {committed, rec};

  std::array<torch::Tensor, 4> published = committed;
  for (std::size_t i = 0; i < 4; ++i) {
    if (committed[i].defined() && fresh[i].defined()) {
      const auto q_t = fresh[i].detach().reshape({-1}).narrow(0, 0, n)
          .to(committed[i].device(), committed[i].scalar_type());
      published[i] = committed[i] + rec.k_p * q_t;
    }
  }
  const double actual_h_l1 = use_ref
      ? (committed[0].detach().to(torch::kFloat64).abs().sum().item<double>()
         + committed[1].detach().to(torch::kFloat64).abs().sum().item<double>())
      : h_l1;
  const double pub_h_l1 =
      published[0].detach().to(torch::kFloat64).abs().sum().item<double>()
      + published[1].detach().to(torch::kFloat64).abs().sum().item<double>();
  rec.pi_l1_boost_ratio = actual_h_l1 > 1e-30 ? std::max(pub_h_l1 / actual_h_l1, 1.0) : 1.0;
  rec.active = true;
  return {std::move(published), rec};
}

StarTimingAdjoint::StarTimingAdjoint(double tau,
                                     bool drift,
                                     bool step_normalize,
                                     double min_horizon_steps,
                                     bool endpoint_boundary_margin,
                                     double endpoint_margin_scale,
                                     double endpoint_margin_max_mass_ratio,
                                     double reference_interval)
    : forward_tau(tau),
      tau_(tau),
      drift_(drift),
      step_normalize_(step_normalize),
      min_horizon_steps_(std::max(min_horizon_steps, 0.0)) {
  if (endpoint_boundary_margin) {
    endpoint_margin_.emplace(endpoint_margin_scale,
                             endpoint_margin_max_mass_ratio,
                             step_normalize,
                             reference_interval > 0.0 ? reference_interval : 15.0);
  }
}

void StarTimingAdjoint::set_schedule_context(int64_t iteration,
                                             double overflow,
                                             double predicted_next_steps,
                                             double reference_interval) {
  pending_iteration_ = iteration;
  if (std::isfinite(predicted_next_steps) && predicted_next_steps > 0.0) {
    pending_next_steps_ = std::max(predicted_next_steps, 1.0);
  }
  if (endpoint_margin_) {
    endpoint_margin_->set_context(iteration, overflow, predicted_next_steps, reference_interval);
  }
}

void StarTimingAdjoint::begin() {
  observations_.clear();
  soft_tns = torch::Tensor();
}

void StarTimingAdjoint::clear_history() {
  begin();
  previous_layout_.clear();
  first_ = second_ = gap_ = torch::Tensor();
  pending_iteration_.reset();
  pending_next_steps_.reset();
  last_iteration_.reset();
  ema_horizon_.reset();
  if (endpoint_margin_) endpoint_margin_->clear_history();
}

void StarTimingAdjoint::restore_tau(double value) {
  if (std::isfinite(value)) tau_ = std::max(value, forward_tau);
}

torch::Tensor StarTimingAdjoint::compute_soft_tns(const torch::Tensor& eff_soft_slack) {
  if (endpoint_margin_) {
    return endpoint_margin_->compute_soft_tns(eff_soft_slack, forward_tau);
  }
  const auto finite_slack = eff_soft_slack.masked_select(torch::isfinite(eff_soft_slack));
  if (finite_slack.numel() == 0) return torch::zeros({}, eff_soft_slack.options());
  return forward_tau * torch::nn::functional::softplus(-finite_slack / forward_tau).sum();
}

TimingLanes StarTimingAdjoint::merge(int64_t key, const torch::Tensor& index,
                                     const TimingLanes& dest, const TimingLanes& src) {
  auto result = timing_lanes_native(index, dest, src, true, forward_tau);
  if (!drift_ || !index.numel()) return result;
  if (std::abs(tau_ - forward_tau) > 1e-9) {
    auto vjp = timing_lanes_native(index, dest, src, true, tau_);
    for (int lane = 0; lane != 2; ++lane) {
      const auto safe = torch::where(torch::isfinite(vjp[lane]), vjp[lane], 0.);
      result[lane] = result[lane].detach() + (safe - safe.detach());
    }
  }
  const auto weak = weak_from_this();
  const auto group = torch::cat({torch::arange(dest[0].numel(), index.options().dtype(torch::kLong)),
                                 index.to(torch::kLong)});
  for (int lane = 0; lane != 2; ++lane) {
    if (!result[lane].requires_grad()) continue;
    const auto values = torch::cat({dest[lane].detach(), src[lane].detach()}).to(torch::kFloat64);
    result[lane].register_hook([weak, values, group, id = key * 2 + lane](const torch::Tensor& grad) {
      if (!grad.defined()) return grad;
      if (auto state = weak.lock()) {
        std::lock_guard<std::mutex> lock(state->observations_mutex_);
        state->observations_[id] = {values, group, grad.detach().abs().to(torch::kFloat64)};
      }
      return grad;
    });
  }
  return result;
}

void StarTimingAdjoint::finish() {
  soft_tns = torch::Tensor();
  const auto cur_iter = pending_iteration_;
  const auto next_steps = pending_next_steps_;
  pending_iteration_.reset();
  pending_next_steps_.reset();
  std::optional<int64_t> elapsed_steps;
  const bool same_or_earlier = cur_iter && last_iteration_ && (*cur_iter <= *last_iteration_);
  if (cur_iter && last_iteration_ && (*cur_iter > *last_iteration_)) {
    elapsed_steps = *cur_iter - *last_iteration_;
  }
  if (cur_iter) last_iteration_ = *cur_iter;

  if (observations_.empty()) return;
  std::vector<MergeLayout> layout;
  std::vector<torch::Tensor> candidate_parts, group_parts, weight_parts;
  int64_t groups = 0;
  for (const auto& [key, observation] : observations_) {
    const auto n = observation.weight.numel();
    layout.emplace_back(key, observation.candidate.numel(), n);
    candidate_parts.push_back(observation.candidate);
    group_parts.push_back(observation.group + groups);
    weight_parts.push_back(observation.weight);
    groups += n;
  }
  observations_.clear();
  const auto group = torch::cat(group_parts);
  const auto weight = torch::cat(weight_parts);
  const auto candidates = torch::cat(candidate_parts);
  constexpr double neg_inf = -std::numeric_limits<double>::infinity();
  const auto valid = torch::isfinite(candidates) & (candidates > -1.e8);
  const auto values = torch::where(valid, candidates, neg_inf);
  const auto id = torch::arange(values.numel(), group.options());
  const auto max = [&](const torch::Tensor& input) {
    return values.new_full({groups}, neg_inf).scatter_reduce(0, group, input, "amax");
  };
  const auto earliest = [&](const torch::Tensor& input, const torch::Tensor& maximum) {
    return group.new_full({groups}, values.numel()).scatter_reduce(0, group,
        torch::where(torch::isfinite(input) & (input == maximum.index_select(0, group)), id, values.numel()), "amin");
  };
  const auto highest = max(values);
  const auto first = earliest(values, highest);
  const auto remaining = torch::where(id == first.index_select(0, group), neg_inf, values);
  const auto next = max(remaining);
  const auto second = earliest(remaining, next);

  if (next_steps && *next_steps > 0.0) {
    ema_horizon_ = ema_horizon_ ? (0.65 * (*next_steps) + 0.35 * (*ema_horizon_)) : *next_steps;
  }

  if (previous_layout_ == layout && first_.defined() && !same_or_earlier) {
    const auto used = (second_ < values.numel()) & torch::isfinite(gap_) & (weight > 0.);
    const auto gap_now = values.index({first_.index({used})}) - values.index({second_.index({used})});
    const auto drift = (gap_now - gap_.index({used})).abs();
    const auto finite = torch::isfinite(drift);
    const auto sample = drift.index({finite});
    if (sample.numel()) {
      const auto ordered = sample.sort();
      const auto mass = weight.index({used}).index({finite}).index_select(0, std::get<1>(ordered)).cumsum(0);
      const auto middle = (mass < 0.5 * mass[-1]).sum().item<int64_t>();
      const double sigma = kMadToSigma * std::get<0>(ordered)[middle].item<double>();
      if (step_normalize_) {
        const double raw_horizon = ema_horizon_
            ? *ema_horizon_
            : (elapsed_steps ? static_cast<double>(*elapsed_steps) : std::max(min_horizon_steps_, 1.0));
        const double eff_horizon = std::max({raw_horizon, min_horizon_steps_, 1.0});
        const double denom_steps = (elapsed_steps && *elapsed_steps > 0)
            ? static_cast<double>(*elapsed_steps) : eff_horizon;
        const double sigma_step = sigma / std::max(denom_steps, 1.0);
        tau_ = std::max(forward_tau, (sigma_step * eff_horizon) / kLogisticScale);
      } else {
        tau_ = std::max(forward_tau, sigma / kLogisticScale);
      }
    }
  }
  previous_layout_ = std::move(layout);
  first_ = first;
  second_ = second;
  gap_ = highest - next;
}

}  // namespace ecc_placeopt::ops
