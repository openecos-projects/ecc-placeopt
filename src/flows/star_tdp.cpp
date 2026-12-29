#include <ecc_placeopt/flows/star_tdp.h>
#include <ecc_placeopt/runtime_profile.h>

#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace ecc_placeopt::flows {
namespace {

double movable_l1(const torch::Tensor& grad, int64_t nodes, int64_t movable) {
  if (!grad.defined()) return 0.;
  return (grad.narrow(0, 0, movable).abs().sum() + grad.narrow(0, nodes, movable).abs().sum()).item<double>();
}

}  // namespace

ActiveSupportLambdaProbe compute_active_support_lambda_ratio(
    const torch::Tensor& timing_grad,
    const torch::Tensor& wl_grad,
    int64_t num_nodes,
    int64_t num_movable,
    double eff_kappa,
    double max_cell_force_mult,
    double max_concentration_mult) {
  ActiveSupportLambdaProbe out;
  if (!timing_grad.defined() || !wl_grad.defined() || num_nodes <= 0 || num_movable <= 0) return out;
  const int64_t m = std::min(num_movable, num_nodes);
  if (timing_grad.numel() < num_nodes + m || wl_grad.numel() < num_nodes + m) return out;

  torch::NoGradGuard no_grad;
  const auto t_cell = (timing_grad.narrow(0, 0, m).abs() + timing_grad.narrow(0, num_nodes, m).abs())
                          .detach()
                          .to(torch::kFloat64);
  const auto w_cell = (wl_grad.narrow(0, 0, m).abs() + wl_grad.narrow(0, num_nodes, m).abs())
                          .detach()
                          .to(torch::kFloat64);

  const double t_max = t_cell.max().item<double>();
  if (!std::isfinite(t_max) || t_max <= 0.0) return out;

  const auto active = torch::isfinite(t_cell) & (t_cell > (1.0e-12 * t_max));
  const int64_t active_cells = active.sum().item<int64_t>();
  if (active_cells <= 0) return out;

  const auto t_active = t_cell.masked_select(active);
  const double timing_l1 = t_active.sum().item<double>();
  if (!std::isfinite(timing_l1) || timing_l1 <= 0.0) return out;

  const auto w_finite = torch::where(torch::isfinite(w_cell), w_cell, torch::zeros_like(w_cell));
  const double wl_l1_all = w_finite.sum().item<double>();
  const double mean_wl_cell = w_finite.mean().item<double>();
  const auto w_active = w_finite.masked_select(active);
  const double wl_l1_active = w_active.sum().item<double>();
  const double wl_l1_active_eff =
      std::max(wl_l1_active, 0.25 * std::max(mean_wl_cell, 0.0) * static_cast<double>(active_cells));
  const double max_conc = std::max(max_concentration_mult, 1.0);
  const double wl_l1_eff = std::min(wl_l1_all, max_conc * wl_l1_active_eff);
  if (!std::isfinite(wl_l1_eff) || wl_l1_eff <= 0.0) return out;

  const double raw_ratio = wl_l1_eff / timing_l1;
  if (!std::isfinite(raw_ratio) || raw_ratio <= 0.0) return out;

  const double wl_floor = std::max(mean_wl_cell, 1.0e-12);
  const auto w_ref = torch::clamp_min(w_active, wl_floor);
  const auto rel_force = t_active / w_ref;
  const double p99_rel_force = (active_cells >= 4)
                                   ? torch::quantile(rel_force, 0.99).item<double>()
                                   : rel_force.max().item<double>();

  double bounded_ratio = raw_ratio;
  if (std::isfinite(p99_rel_force) && p99_rel_force > 0.0 && eff_kappa > 0.0) {
    const double eff_cap = std::max(max_cell_force_mult, 1.0);
    const double ratio_cap = eff_cap / (eff_kappa * p99_rel_force);
    if (std::isfinite(ratio_cap) && ratio_cap > 0.0) {
      bounded_ratio = std::min(raw_ratio, ratio_cap);
    }
  }

  out.ratio = bounded_ratio;
  out.raw_active_ratio = raw_ratio;
  out.p99_rel_cell_force = std::isfinite(p99_rel_force) ? p99_rel_force : 0.0;
  out.active_cells = active_cells;
  return out;
}

double compute_post_restart_lambda(
    double prev_restart_lambda,
    double cand_lambda,
    double ratio,
    double eff_kappa,
    double cur_tns_ps,
    double t_ref_ps) {
  if (!std::isfinite(cand_lambda) || cand_lambda <= 0.0) return 0.0;
  const double safe_tref = (std::isfinite(t_ref_ps) && t_ref_ps > 1.0) ? t_ref_ps : 1500.0;
  const double tns_mag = std::isfinite(cur_tns_ps) ? std::abs(cur_tns_ps) : 0.0;
  const double sev = tns_mag / (tns_mag + 2.0 * safe_tref);
  if (!(sev > 0.0)) return 0.0;
  const double target_k = std::max(0.0, eff_kappa) * sev;
  const double target_lambda =
      (std::isfinite(ratio) && ratio > 0.0) ? (target_k * ratio) : (sev * cand_lambda);
  const double hi = cand_lambda;
  const double safe_prev =
      (std::isfinite(prev_restart_lambda) && prev_restart_lambda > 0.0) ? prev_restart_lambda : 0.0;
  const double lo = std::min(0.5 * sev * safe_prev, hi);
  return std::clamp(target_lambda, lo, hi);
}

double compute_runaway_damped_lambda(
    double cur_base_lambda,
    double cand_live_lambda,
    double live_ratio,
    double eff_kappa,
    double runaway_mult,
    double target_mult) {
  if (!std::isfinite(cur_base_lambda) || cur_base_lambda <= 0.0 ||
      !std::isfinite(cand_live_lambda) || cand_live_lambda <= 0.0 ||
      !std::isfinite(eff_kappa) || eff_kappa <= 0.0) {
    return cur_base_lambda;
  }
  const double live_k = (std::isfinite(live_ratio) && live_ratio > 0.0)
                            ? (cur_base_lambda / live_ratio)
                            : (eff_kappa * (cur_base_lambda / cand_live_lambda));
  if (std::isfinite(live_k) && live_k > std::max(1.0, runaway_mult) * eff_kappa) {
    const double damped = std::max(1.0, target_mult) * cand_live_lambda;
    if (std::isfinite(damped) && damped > 0.0) {
      return std::min(cur_base_lambda, damped);
    }
  }
  return cur_base_lambda;
}

VirtualHfnRcScale compute_virtual_hfn_rc_scales(
    const std::vector<int64_t>& group_pair_start,
    const torch::Tensor& root_pins,
    const torch::Tensor& sinks,
    int64_t num_pins,
    int64_t max_unbuffered_fo) {
  VirtualHfnRcScale out;
  if (num_pins <= 0 || group_pair_start.size() < 2 || max_unbuffered_fo <= 0) {
    return out;
  }
  const int64_t ng = static_cast<int64_t>(group_pair_start.size()) - 1;
  for (int64_t g = 0; g < ng; ++g) {
    if (group_pair_start[static_cast<size_t>(g + 1)] - group_pair_start[static_cast<size_t>(g)] > max_unbuffered_fo) {
      out.has_hfn = true;
      break;
    }
  }
  if (!out.has_hfn) return out;
  const auto root_cpu = root_pins.detach().to(torch::kCPU, torch::kInt64).contiguous();
  const auto sink_cpu = sinks.detach().to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t* rptr = root_cpu.data_ptr<int64_t>();
  const int64_t* sptr = sink_cpu.data_ptr<int64_t>();
  out.load_scale = torch::ones({num_pins}, torch::kFloat64);
  out.delay_scale = torch::ones({num_pins}, torch::kFloat64);
  double* ls = out.load_scale.data_ptr<double>();
  double* ds = out.delay_scale.data_ptr<double>();
  for (int64_t g = 0; g < ng; ++g) {
    const int64_t beg = group_pair_start[static_cast<size_t>(g)];
    const int64_t end = group_pair_start[static_cast<size_t>(g + 1)];
    const int64_t fo = end - beg;
    if (fo <= max_unbuffered_fo) continue;
    const double inv_fo = static_cast<double>(max_unbuffered_fo) / static_cast<double>(fo);
    const double sqrt_inv_fo = std::sqrt(inv_fo);
    if (g < root_cpu.numel()) {
      const int64_t rp = rptr[g];
      if (rp >= 0 && rp < num_pins) ls[rp] = std::min(ls[rp], inv_fo);
    }
    const int64_t safe_end = std::min(end, sink_cpu.numel());
    for (int64_t p = beg; p < safe_end; ++p) {
      const int64_t sp = sptr[p];
      if (sp >= 0 && sp < num_pins) ds[sp] = std::min(ds[sp], sqrt_inv_fo);
    }
  }
  return out;
}

torch::Tensor compute_endpoint_dual_epigraph_loss(
    const torch::Tensor& endpoint_slacks,
    double base_tau_ps,
    double epigraph_share,
    double max_frontier_boost) {
  if (!endpoint_slacks.defined() || endpoint_slacks.numel() <= 1 ||
      epigraph_share <= 0.0 || max_frontier_boost <= 1.0) {
    return endpoint_slacks.defined() ? (endpoint_slacks.sum() * 0.0) : torch::Tensor();
  }
  const auto flat = endpoint_slacks.reshape({-1});
  const auto finite_mask = torch::isfinite(flat);
  if (finite_mask.sum().item<int64_t>() <= 1) {
    return flat.sum() * 0.0;
  }
  const auto finite_s = flat.masked_select(finite_mask);
  const auto det_s = finite_s.detach().to(torch::kFloat64);
  const double wns = det_s.min().item<double>();
  if (!std::isfinite(wns) || wns >= 0.0) {
    return finite_s.sum() * 0.0;
  }
  const double safe_tau = std::max(base_tau_ps, 1.0);
  const double active_mass = torch::sigmoid(-det_s / safe_tau).sum().item<double>();
  if (!std::isfinite(active_mass) || active_mass <= 1.0) {
    return finite_s.sum() * 0.0;
  }
  // Scale-invariant frontier temperature concentrates the endpoint-dual simplex
  // on the top worst-period frontier (~18% of |WNS|, floored at base_tau_ps).
  const double tau_epi = std::max(safe_tau, 0.18 * std::abs(wns));
  const auto dual_p = torch::softmax(-det_s / tau_epi, 0);
  const double sum_p2 = (dual_p * dual_p).sum().item<double>();
  const double n_eff = (std::isfinite(sum_p2) && sum_p2 > 1.0e-12) ? (1.0 / sum_p2) : 1.0;
  // Participation-ratio bound: guarantees worst-period frontier endpoints get up to
  // `max_frontier_boost` relative focus over shallow TNS endpoints while capping
  // total epigraph mass at `epigraph_share * (active_mass - 1)` so `timing_l1`
  // and `p99_rel_cell_force` never starve global `lambda`.
  const double w_epi = std::min(epigraph_share * (active_mass - 1.0),
                                (max_frontier_boost - 1.0) * n_eff);
  if (!std::isfinite(w_epi) || w_epi <= 0.0) {
    return finite_s.sum() * 0.0;
  }
  const auto epigraph = tau_epi * torch::logsumexp(-finite_s / tau_epi, 0);
  return w_epi * epigraph;
}

torch::Tensor apply_shared_branch_cap_pricing(
    const torch::Tensor& group_env_load,
    const torch::Tensor& delay_weight,
    const torch::Tensor& pair_len_um,
    const std::vector<int64_t>& group_pair_start,
    double r_unit,
    double c_unit,
    double cong_ratio,
    const torch::Tensor& covered_net_mask) {
  if (!group_env_load.defined() || group_env_load.numel() == 0) return group_env_load;
  const int64_t G = group_env_load.numel();
  if (static_cast<int64_t>(group_pair_start.size()) != G + 1) return group_env_load;

  const auto env_cpu = group_env_load.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const double* env_ptr = env_cpu.data_ptr<double>();
  torch::Tensor cov_cpu;
  const bool* cov_ptr = nullptr;
  if (covered_net_mask.defined() && covered_net_mask.numel() == G) {
    cov_cpu = covered_net_mask.detach().to(torch::kCPU, torch::kBool).contiguous();
    cov_ptr = cov_cpu.data_ptr<bool>();
  }
  const bool has_delay = delay_weight.defined() && delay_weight.numel() >= group_pair_start[static_cast<size_t>(G)];
  const bool has_len = pair_len_um.defined() && pair_len_um.numel() >= group_pair_start[static_cast<size_t>(G)];
  torch::Tensor delay_cpu, len_cpu;
  const double* delay_ptr = nullptr;
  const double* len_ptr = nullptr;
  if (has_delay) {
    delay_cpu = delay_weight.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    delay_ptr = delay_cpu.data_ptr<double>();
  }
  if (has_len) {
    len_cpu = pair_len_um.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    len_ptr = len_cpu.data_ptr<double>();
  }

  const double safe_r = (std::isfinite(r_unit) && r_unit > 0.0) ? r_unit : 0.0;
  const double safe_c = (std::isfinite(c_unit) && c_unit > 0.0) ? c_unit : 0.0;
  const double rc_prod = safe_r * safe_c;
  const double cong_factor =
      (std::isfinite(cong_ratio) && cong_ratio > 1.0) ? std::clamp(1.0 / cong_ratio, 0.25, 1.0) : 1.0;

  auto out_cpu = env_cpu.clone();
  double* out_ptr = out_cpu.data_ptr<double>();
  bool modified = false;
  for (int64_t g = 0; g < G; ++g) {
    if (cov_ptr != nullptr && cov_ptr[g]) continue;  // Covered Steiner tree already has exact beta_d*c_e + anc_k_r_len
    const int64_t beg = group_pair_start[static_cast<size_t>(g)];
    const int64_t end = group_pair_start[static_cast<size_t>(g + 1)];
    const int64_t fo = end - beg;
    if (fo < 2) continue;

    // Continuous Steiner-vs-HPWL fanout geometry scaling (RISA sqrt(fo) law),
    // smoothly damped under elevated congestion (zero hard fanout/congestion cliffs).
    const double fo_scale = std::clamp(std::sqrt(static_cast<double>(fo) / 2.0), 1.0, 2.5);
    const double eff_mult = 1.0 + (fo_scale - 1.0) * cong_factor;
    double val = env_ptr[g] * eff_mult;

    // Shared-trunk Elmore RC coupling: critical downstream timing flow Lambda_g
    // prices off-critical sibling wire capacitance on shared stems (2 <= fo <= 32),
    // scaled by 1/sqrt(fo) Steiner subtree overlap so high-fanout nets do not swamp timing_l1.
    if (fo <= 32 && delay_ptr != nullptr && rc_prod > 0.0) {
      double lambda_g = 0.0;
      double weighted_len = 0.0;
      for (int64_t p = beg; p < end; ++p) {
        const double dp = delay_ptr[p];
        if (std::isfinite(dp) && dp > 0.0) {
          lambda_g += dp;
          if (len_ptr != nullptr && std::isfinite(len_ptr[p]) && len_ptr[p] > 0.0) {
            weighted_len += dp * len_ptr[p];
          }
        }
      }
      if (lambda_g > 0.0) {
        const double mean_crit_um = (weighted_len > 0.0) ? (weighted_len / lambda_g) : 10.0;
        const double l_trunk_um = std::clamp(0.5 * mean_crit_um, 1.0, 50.0);
        const double eff_lambda = lambda_g / std::sqrt(static_cast<double>(fo));
        const double shared_rc = eff_lambda * rc_prod * l_trunk_um * cong_factor;
        if (std::isfinite(shared_rc) && shared_rc > 0.0) {
          val += shared_rc;
        }
      }
    }

    if (val != env_ptr[g]) {
      out_ptr[g] = val;
      modified = true;
    }
  }
  if (!modified) return group_env_load;
  return out_cpu.to(group_env_load.device(), group_env_load.scalar_type());
}

namespace {

struct QuietTiming {
  ops::TimingPropagation& op;
  bool top = op.log_top_violations;
  bool shape = op.log_violation_shape_mismatch;
  bool stages = op.log_stage_progress;
  bool fast_loop = op.production_fast_loop;
  QuietTiming(ops::TimingPropagation& timing, bool need_full_rat) : op(timing) {
    op.log_top_violations = op.log_violation_shape_mismatch = op.log_stage_progress = false;
    if (need_full_rat) op.production_fast_loop = false;
  }
  ~QuietTiming() {
    op.log_top_violations = top;
    op.log_violation_shape_mismatch = shape;
    op.log_stage_progress = stages;
    op.production_fast_loop = fast_loop;
  }
};

struct SnapshotAdjointScope {
  ops::TimingPropagation& timing;
  explicit SnapshotAdjointScope(ops::TimingPropagation& timing_, ops::StarTimingAdjoint* adjoint) : timing(timing_) {
    TORCH_CHECK(!timing.star_snapshot_adjoint, "nested Star TDP timing evaluation");
    timing.star_snapshot_adjoint = adjoint;
  }
  ~SnapshotAdjointScope() { timing.star_snapshot_adjoint = nullptr; }
};

struct ClockOverrideScope {
  ops::TimingPropagation& timing;
  explicit ClockOverrideScope(ops::TimingPropagation& timing_, ops::StarClockOverride* clk) : timing(timing_) {
    TORCH_CHECK(!timing.star_clock_override, "nested Star TDP clock override");
    timing.star_clock_override = clk;
  }
  ~ClockOverrideScope() { timing.star_clock_override = nullptr; }
};

}  // namespace

StarTdp::StarTdp(ops::StarPinPair pairs, const StarTdpConfig& cfg, torch::Tensor pin_to_node,
                 int64_t num_nodes, int64_t num_movable, std::optional<ops::LcbFfClock> clock,
                 double row_height)
    : cfg_(cfg),
      pairs_(std::move(pairs)),
      clock_(std::move(clock)),
      pin_to_node_(pin_to_node.to(torch::kLong)),
      num_nodes_(num_nodes),
      num_movable_(num_movable),
      row_height_(std::max(row_height, 1.0e-6)) {
  pairs_.to(pin_to_node_.device());
  if (clock_) {
    if (clock_->has_leaf_clocks()) {
      clock_->to(pin_to_node_.device());
    } else {
      clock_.reset();
    }
  }
  if (cfg_.refresh_mode == ops::StarRefreshMode::Dynamic) {
    dynamic_refresh_.emplace(cfg_.dynamic_refresh_min_interval,
                             cfg_.dynamic_refresh_max_interval,
                             cfg_.dynamic_refresh_geom_rows);
  }
  if (cfg_.smooth_extremum) {
    const double ref_interval = cfg_.history_reference_interval > 0.0 ? cfg_.history_reference_interval : 15.0;
    timing_adjoint_ = std::make_shared<ops::StarTimingAdjoint>(
        cfg_.extremum_tau_ps,
        cfg_.drift_vjp_temperature,
        cfg_.drift_vjp_step_normalize,
        ref_interval,
        cfg_.endpoint_boundary_margin,
        cfg_.endpoint_margin_scale,
        cfg_.endpoint_margin_max_mass_ratio,
        ref_interval);
  }
}

double StarTdp::vjp_tau() const { return timing_adjoint_ ? timing_adjoint_->tau() : cfg_.extremum_tau_ps; }

double StarTdp::last_endpoint_margin_eff() const {
  if (!timing_adjoint_) return 0.0;
  const auto* rec = timing_adjoint_->last_endpoint_margin();
  return rec ? std::max(rec->margin_eff, 0.0) : 0.0;
}

void StarTdp::restore_vjp_tau(double value) {
  if (timing_adjoint_) timing_adjoint_->restore_tau(value);
}

void StarTdp::restore_lambda(double value) {
  if (cfg_.recalibrate_on_restart || cfg_.exact_egr_rc_calibration) {
    prev_restart_lambda_ = value;
    base_lambda_ = 0.;
  } else {
    base_lambda_ = value;
  }
  restarted_ = true;
}

void StarTdp::deactivate() {
  if (active_) restart();
}

void StarTdp::restart() {
  if (generation_ > 0) restarted_ = true;
  active_ = false;
  dirty_ = true;
  lambda_ = 0.;
  if (cfg_.recalibrate_on_restart || cfg_.exact_egr_rc_calibration) {
    if (base_lambda_ > 0.) prev_restart_lambda_ = base_lambda_;
    base_lambda_ = 0.;
  }
  gen1_probe_tns_ = 0.;
  base_lambda_kappa_ = 0.;
  last_applied_ratio_ = 0.;
  last_realized_kappa_ = 0.;
  last_fresh_kappa_ = 0.;
  sync_base_stiffness_ = 0.0;
  sync_anchor_mult_ = 1.0;
  sync_mult_ = 1.0;
  sync_unit_force_scale_ = 0.0;
  sync_pi_boost_ratio_ = 1.0;
  first_refresh_iteration_ = -1;
  previous_iteration_ = -1;
  calibration_.reset();
  last_seg_rc_cal_.reset();
  last_exact_egr_overflow_ = std::numeric_limits<double>::infinity();
  refreshes_since_exact_egr_ = 0;
  steiner_.reset();
  clock_steiner_.reset();
  if (timing_adjoint_) timing_adjoint_->clear_history();
  if (dynamic_refresh_) dynamic_refresh_->reset();
  history_ = {};
  nodrain_delay_history_ = {};
  impulse_history_ = {};
  clock_history_ = {};
  impulse_weight_ = torch::Tensor();
  prev_pin_slack_ = torch::Tensor();
  carried_base_ = carried_timing_ = torch::Tensor();
}

double StarTdp::update_stiffness_sync(double current_base_stiffness) {
  if (!cfg_.stiffness_bridge || sync_base_stiffness_ <= 0.0
      || !std::isfinite(current_base_stiffness) || current_base_stiffness <= 0.0) {
    sync_mult_ = 1.0;
  } else {
    double max_m = std::max(cfg_.stiffness_bridge_max_multiplier, 1.0);
    if (cfg_.exact_egr_rc_calibration && steiner_ && steiner_->has_segment_rc_calibration()
        && steiner_->egr_congestion_ratio() >= 0.0) {
      const double cr = steiner_->egr_congestion_ratio();
      const double t = std::clamp((10.0 - cr) / 8.0, 0.0, 1.0);
      max_m = max_m + t * (std::max(max_m, 2.5) - max_m);
    }
    const double ratio = current_base_stiffness / sync_base_stiffness_;
    sync_mult_ = std::clamp(sync_anchor_mult_ * std::max(ratio, 1.0), 1.0, max_m);
  }
  const double base = cfg_.fixed_lambda.value_or(base_lambda_);
  lambda_ = base * sync_mult_;
  if (last_applied_ratio_ > 0.0 && std::isfinite(last_applied_ratio_)) {
    last_realized_kappa_ = (lambda_ > 0.0) ? (lambda_ / last_applied_ratio_) : 0.0;
  }
  return sync_mult_;
}

ops::DynamicRefreshDecision StarTdp::check_dynamic_refresh_due(const torch::Tensor& pos, int64_t iteration) {
  if (!dynamic_refresh_) {
    ops::DynamicRefreshDecision dec;
    dec.iteration = iteration;
    dec.due = dirty_;
    dec.reason = dirty_ ? "star_snapshot_invalidated" : "fixed_mode";
    return dec;
  }
  return dynamic_refresh_->check_due(pos, iteration, sync_mult_, intra_window_sync_ratio());
}

bool should_run_exact_egr_resample(
    bool has_cached_cal,
    bool rc_resample_every_refresh,
    int64_t num_nets,
    double overflow,
    double last_cal_overflow,
    double rc_overflow_step,
    int64_t refreshes_since_cal,
    int64_t large_net_threshold,
    int64_t large_refresh_stride) {
  if (!has_cached_cal) return true;
  if (rc_resample_every_refresh && num_nets < large_net_threshold) return true;
  const double step = std::max(rc_overflow_step, 1e-6);
  if (std::isfinite(overflow) && std::isfinite(last_cal_overflow) &&
      overflow <= last_cal_overflow - step + 1e-12) {
    return true;
  }
  const int64_t stride = std::max<int64_t>(1, large_refresh_stride);
  return refreshes_since_cal >= stride;
}

bool StarTdp::needs_rc_calibration(const ops::RCModes& caps, double overflow) const {
  if (!cfg_.rc_calibration || pairs_.pair_count() == 0) return false;
  if (!calibration_ || cfg_.rc_resample_every_refresh || overflow <= calibration_->next_overflow) return true;
  for (std::size_t m = 0; m < caps.size(); ++m) {
    if (!torch::equal(caps[m], calibration_->caps[m])) return true;
  }
  return false;
}

bool StarTdp::needs_teacher_rc(const ops::RCModes& caps, double overflow) const {
  return needs_rc_calibration(caps, overflow) || (has_clock() && cfg_.rc_calibration);
}

bool StarTdp::should_resample_exact_egr(int64_t num_nets, double overflow) const {
  if (!cfg_.exact_egr_rc_calibration || pairs_.pair_count() == 0) return false;
  return should_run_exact_egr_resample(
      last_seg_rc_cal_.has_value(),
      cfg_.rc_resample_every_refresh,
      num_nets,
      overflow,
      last_exact_egr_overflow_,
      cfg_.rc_overflow_step,
      refreshes_since_exact_egr_);
}

double StarTdp::compute_unit_force_scale(
    const torch::Tensor& pin_pos,
    const torch::Tensor& generic_caps,
    const torch::Tensor& delay_weight,
    const torch::Tensor& total_pair_load,
    const ops::CoalescedSteiner* steiner,
    const torch::Tensor& clock_generic_caps,
    const torch::Tensor& clock_delay_weight,
    const ops::CoalescedSteiner* clock_steiner) const {
  torch::NoGradGuard no_grad;
  if (!delay_weight.defined() || delay_weight.numel() == 0 || pairs_.pair_count() == 0) return 0.0;
  const double pos_per_um = std::max(pairs_.units_per_um, 1e-6);
  const auto dw_abs = delay_weight.detach().to(torch::kFloat32).abs();
  const auto load_pos = (total_pair_load.defined() && total_pair_load.numel() == delay_weight.numel())
      ? total_pair_load.detach().to(torch::kFloat32).clamp_min(0.0)
      : torch::zeros_like(dw_abs);
  const auto drv = pin_to_node_.index_select(0, pairs_.drivers);
  const auto snk = pin_to_node_.index_select(0, pairs_.sinks);
  const auto mov_mult = (drv != snk).to(torch::kFloat32)
      * ((drv < num_movable_).to(torch::kFloat32) + (snk < num_movable_).to(torch::kFloat32));
  double total = 0.0;
  if (steiner != nullptr && steiner->has_segment_rc_calibration()
      && cfg_.surrogate_mode == ops::StarSurrogateMode::CoalescedSteinerElmore
      && steiner->num_edges() > 0) {
    auto [g_edge, _elen] = steiner->edge_delay_slopes(pin_pos, dw_abs);
    const auto nx_u = pin_to_node_.index_select(0, steiner->px_u);
    const auto nx_v = pin_to_node_.index_select(0, steiner->px_v);
    const auto ny_u = pin_to_node_.index_select(0, steiner->py_u);
    const auto ny_v = pin_to_node_.index_select(0, steiner->py_v);
    const auto mx = (steiner->active_x.to(torch::kBool) & (nx_u != nx_v)).to(torch::kFloat32)
        * ((nx_u < num_movable_).to(torch::kFloat32) + (nx_v < num_movable_).to(torch::kFloat32));
    const auto my = (steiner->active_y.to(torch::kBool) & (ny_u != ny_v)).to(torch::kFloat32)
        * ((ny_u < num_movable_).to(torch::kFloat32) + (ny_v < num_movable_).to(torch::kFloat32));
    total += (g_edge.to(torch::kFloat32) * 0.5 * (mx + my)).to(torch::kFloat64).sum().item<double>();
    const auto rem_w = torch::where(steiner->uncovered_pair_mask, dw_abs, torch::zeros_like(dw_abs));
    const auto l_um = pairs_.length(pin_pos, ops::StarDistance::L1, 1.0).detach().to(torch::kFloat32);
    const auto sink_cap = generic_caps.index_select(0, pairs_.sinks).detach().to(torch::kFloat32);
    const auto wire_slope = (pairs_.r_unit * (sink_cap + pairs_.c_unit * l_um)).clamp_min(0.0);
    const auto pair_slope = ((rem_w * wire_slope + load_pos) / pos_per_um).clamp_min(0.0);
    total += (pair_slope * mov_mult).to(torch::kFloat64).sum().item<double>();
  } else {
    const auto l_um = pairs_.length(pin_pos, ops::StarDistance::L1, 1.0).detach().to(torch::kFloat32);
    const auto sink_cap = generic_caps.index_select(0, pairs_.sinks).detach().to(torch::kFloat32);
    const auto wire_slope = (pairs_.r_unit * (sink_cap + pairs_.c_unit * l_um)).clamp_min(0.0);
    const auto pair_slope = ((dw_abs * wire_slope + load_pos) / pos_per_um).clamp_min(0.0);
    total = (pair_slope * mov_mult).to(torch::kFloat64).sum().item<double>();
  }

  if (has_clock() && clock_delay_weight.defined() && clock_delay_weight.numel() > 0) {
    const auto compact_pos = clock_->gather_compact_pin_pos(pin_pos);
    const auto compact_p2n = clock_->compact_pin_to_node();
    const auto c_weight = clock_delay_weight.detach().to(torch::kFloat32).abs();
    torch::Tensor c_weight_rem = c_weight;
    if (clock_steiner != nullptr && cfg_.lcb_ff_clock_steiner_enabled
        && cfg_.surrogate_mode == ops::StarSurrogateMode::CoalescedSteinerElmore
        && clock_steiner->num_edges() > 0) {
      auto [c_g_edge, _elen] = clock_steiner->edge_delay_slopes(compact_pos, c_weight);
      const auto nx_u = compact_p2n.index_select(0, clock_steiner->px_u);
      const auto nx_v = compact_p2n.index_select(0, clock_steiner->px_v);
      const auto ny_u = compact_p2n.index_select(0, clock_steiner->py_u);
      const auto ny_v = compact_p2n.index_select(0, clock_steiner->py_v);
      const auto mx = (clock_steiner->active_x.to(torch::kBool) & (nx_u != nx_v)).to(torch::kFloat32)
          * ((nx_u < num_movable_).to(torch::kFloat32) + (nx_v < num_movable_).to(torch::kFloat32));
      const auto my = (clock_steiner->active_y.to(torch::kBool) & (ny_u != ny_v)).to(torch::kFloat32)
          * ((ny_u < num_movable_).to(torch::kFloat32) + (ny_v < num_movable_).to(torch::kFloat32));
      total += (c_g_edge.to(torch::kFloat32) * 0.5 * (mx + my)).to(torch::kFloat64).sum().item<double>();
      c_weight_rem = torch::where(clock_steiner->uncovered_pair_mask, c_weight, torch::zeros_like(c_weight));
    }
    if ((c_weight_rem > 0.0).any().item<bool>()) {
      const auto& cp = clock_->pairs();
      const auto c_drv = compact_p2n.index_select(0, cp.drivers);
      const auto c_snk = compact_p2n.index_select(0, cp.sinks);
      const auto c_len_um = cp.length(compact_pos, ops::StarDistance::L1, 1.0).detach().to(torch::kFloat32);
      const auto c_sink_cap = clock_generic_caps.index_select(0, cp.sinks).detach().to(torch::kFloat32);
      const auto c_slope = ((c_weight_rem * cp.r_unit * (c_sink_cap + cp.c_unit * c_len_um))
                            / std::max(cp.units_per_um, 1e-6)).clamp_min(0.0);
      const auto c_mult = (c_drv != c_snk).to(torch::kFloat32)
          * ((c_drv < num_movable_).to(torch::kFloat32) + (c_snk < num_movable_).to(torch::kFloat32));
      total += (c_slope * c_mult).to(torch::kFloat64).sum().item<double>();
    }
  }
  return (std::isfinite(total) && total > 0.0) ? total : 0.0;
}

double StarTdp::unit_force_scale(const torch::Tensor& pin_pos) const {
  return compute_unit_force_scale(pin_pos, generic_caps_, delay_weight_, total_pair_load_proxy_,
                                  steiner_ ? &*steiner_ : nullptr,
                                  clock_generic_caps_, clock_delay_weight_,
                                  clock_steiner_ ? &*clock_steiner_ : nullptr);
}

torch::Tensor StarTdp::eval_raw_objective(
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
    bool window0_envelope_gauge) const {
  // Under exact_egr_rc_calibration, calibrate lambda on the EXACT applied load geometry
  // (CoalescedSteinerLse) rather than switching to NetLogSumExp, avoiding ~sqrt(FO) gauge bias.
  const auto eff_load_geom = (window0_envelope_gauge && !cfg_.exact_egr_rc_calibration
                              && cfg_.load_geometry == ops::StarLoadGeometry::CoalescedSteinerLse)
      ? ops::StarLoadGeometry::NetLogSumExp
      : cfg_.load_geometry;

  torch::Tensor total;
  if (steiner != nullptr && cfg_.surrogate_mode == ops::StarSurrogateMode::CoalescedSteinerElmore) {
    total = steiner->objective(pairs_, pin_pos, generic_caps, delay_weight,
                               star_load_weight, group_env_load, cfg_.distance, eff_load_geom, gamma,
                               impulse_weight);
  } else {
    total = pairs_.objective(pin_pos, generic_caps, delay_weight, star_load_weight,
                             cfg_.distance, ops::StarLoadGeometry::Pair, gamma);
    if (eff_load_geom != ops::StarLoadGeometry::Pair && group_env_load.defined() && group_env_load.numel() > 0) {
      total = total + pairs_.net_lse_objective(pin_pos, group_env_load, gamma);
    }
  }

  if (has_clock() && clock_delay_weight.defined() && clock_delay_weight.numel() > 0) {
    const auto compact_pos = clock_->gather_compact_pin_pos(pin_pos);
    const auto zero_load = torch::zeros_like(clock_delay_weight);
    const auto zero_env = torch::zeros({clock_->pairs().num_groups()}, clock_delay_weight.options());
    torch::Tensor clk_obj;
    if (!window0_envelope_gauge && clock_steiner != nullptr
        && cfg_.lcb_ff_clock_steiner_enabled
        && cfg_.surrogate_mode == ops::StarSurrogateMode::CoalescedSteinerElmore) {
      clk_obj = clock_steiner->objective(clock_->pairs(), compact_pos, clock_generic_caps,
                                         clock_delay_weight, zero_load, zero_env,
                                         cfg_.distance, ops::StarLoadGeometry::Pair, gamma);
    } else {
      clk_obj = clock_->pairs().objective(compact_pos, clock_generic_caps, clock_delay_weight, zero_load,
                                          cfg_.distance, ops::StarLoadGeometry::Pair, gamma);
    }
    total = total + clk_obj;
  }
  return total;
}

ops::TimingMetrics StarTdp::refresh(const torch::Tensor& pos, const torch::Tensor& pin_pos,
    const ops::RCModes& caps, const ops::RCValues* teacher,
    const ops::SteinerTopo* steiner_topo,
    ops::TimingPropagation& timing, const PositionOp& pin_position,
    const PositionOp& wirelength, double gamma, double overflow, int64_t iteration,
    double wns_coeff, double tns_coeff,
    double current_base_stiffness, double predicted_next_steps,
    const ops::SteinerSegmentRcCalibration* seg_rc_cal) {
  torch::NoGradGuard no_grad;

  // Continuous congestion-and-progress-modulated ExactEgr StarTdp Lagrangian gain:
  // - Smooth Hermite ramp from macro-spreading transition (ov=0.55 -> 0.25) so early
  //   timing attraction shapes global cone topology without fighting initial spreading.
  // - Smooth rational decay with 3D ExactEgr congestion ratio (zero stepped cutoffs).
  const double ov_t = std::clamp((0.55 - overflow) / 0.30, 0.0, 1.0);
  const double ov_smooth = ov_t * ov_t * (3.0 - 2.0 * ov_t);
  const double progress_ramp = cfg_.exact_egr_rc_calibration ? (0.35 + 0.65 * ov_smooth) : 1.0;
  auto compute_eff_kappa = [&](double cr, double ramp) -> double {
    if (!cfg_.exact_egr_rc_calibration || cr < 0.0) return cfg_.kappa * ramp;
    const double cong_headroom = 1.0 / (1.0 + std::max(0.0, cr - 1.0) / 3.0);
    return cfg_.kappa * (1.0 + 2.0 * cong_headroom) * ramp;
  };
  auto compute_eff_bridge_max = [&](double cr) -> double {
    const double base_m = std::max(cfg_.stiffness_bridge_max_multiplier, 1.0);
    if (!cfg_.exact_egr_rc_calibration || cr < 0.0) return base_m;
    const double cong_headroom = 1.0 / (1.0 + std::max(0.0, cr - 1.0) / 3.0);
    return base_m + cong_headroom * std::max(0.0, 2.5 - base_m);
  };
  const ops::SteinerSegmentRcCalibration* effective_seg_rc_cal = seg_rc_cal;
  if (seg_rc_cal != nullptr) {
    last_seg_rc_cal_ = *seg_rc_cal;
    last_exact_egr_overflow_ = overflow;
    refreshes_since_exact_egr_ = 0;
  } else if (cfg_.exact_egr_rc_calibration && last_seg_rc_cal_.has_value()) {
    effective_seg_rc_cal = &*last_seg_rc_cal_;
    ++refreshes_since_exact_egr_;
  }
  const double cur_cong_ratio =
      (effective_seg_rc_cal != nullptr) ? effective_seg_rc_cal->egr_congestion_ratio : -1.0;
  const double prev_cong_ratio = (steiner_ && steiner_->has_segment_rc_calibration())
      ? steiner_->egr_congestion_ratio() : -1.0;
  const double eff_kappa = compute_eff_kappa(cur_cong_ratio, progress_ramp);
  const double prev_eff_kappa = (base_lambda_kappa_ > 0.0)
      ? base_lambda_kappa_
      : compute_eff_kappa(prev_cong_ratio, progress_ramp);
  const double eff_bridge_max = compute_eff_bridge_max(cur_cong_ratio);

  // Capture previous snapshot's unit force scale & end multiplier BEFORE publishing new weights
  const bool had_prev_snapshot = generation_ > 0 && delay_weight_.defined() && delay_weight_.numel() > 0;
  double prev_end_mult = 1.0;
  double prev_unit_force_at_pos = 0.0;
  if (cfg_.stiffness_bridge && had_prev_snapshot) {
    if (current_base_stiffness > 0.0 && sync_base_stiffness_ > 0.0) {
      const double max_m = compute_eff_bridge_max(prev_cong_ratio);
      prev_end_mult = std::clamp(
          sync_anchor_mult_ * std::max(current_base_stiffness / sync_base_stiffness_, 1.0), 1.0, max_m);
    } else {
      prev_end_mult = sync_mult_;
    }
    prev_unit_force_at_pos = unit_force_scale(pin_pos);
  }

  const auto l = pairs_.length(pin_pos, ops::StarDistance::L1, gamma);
  auto rc = pairs_.rc(l, caps);
  auto calibration = calibration_;
  const bool resample = needs_rc_calibration(caps, overflow);
  if (resample) {
    TORCH_CHECK(teacher, "Star RC calibration requires a current Steiner tree");
    Calibration next;
    const auto activation = std::clamp(cfg_.rc_activation_overflow, 1e-3, 1.);
    const auto step = std::clamp(cfg_.rc_overflow_step, 1e-4, activation);
    const double n = std::max(0., 1. + std::floor((activation - overflow + 1e-12) / step));
    const double milestone = std::round((activation - n * step) * 1e12) / 1e12;
    next.next_overflow = milestone > 0. ? milestone : -std::numeric_limits<double>::infinity();
    for (std::size_t m = 0; m < caps.size(); ++m) {
      next.caps[m] = caps[m].detach().clone();
      const auto roots = rc.loads[m].index_select(0, pairs_.root_pins);
      const auto target = teacher->loads[m].to(roots.device(), roots.scalar_type()).index_select(0, pairs_.root_pins);
      const auto nonzero = roots.abs() > 1e-12;
      next.root_scale[m] = torch::where(nonzero, target / roots, torch::ones_like(roots));
      const auto delay = teacher->delays[m].to(l.device(), l.scalar_type()).index_select(0, pairs_.sinks);
      const auto raw_delta = delay - rc.delays[m].index_select(0, pairs_.sinks);
      next.delay_delta[m] = (seg_rc_cal != nullptr) ? raw_delta : raw_delta.clamp_min(0.);
      next.reference_impulse[m] = teacher->impulses[m].to(l.device(), l.scalar_type()).index_select(0, pairs_.sinks);
    }
    calibration = std::move(next);
  }
  if (calibration) {
    for (std::size_t m = 0; m < caps.size(); ++m) {
      rc.loads[m] = rc.loads[m].index_copy(0, pairs_.root_pins,
          rc.loads[m].index_select(0, pairs_.root_pins) * calibration->root_scale[m]);
      rc.delays[m] = rc.delays[m].index_add(0, pairs_.sinks, calibration->delay_delta[m]).clamp_min(0.);
      rc.impulses[m] = rc.impulses[m].index_copy(0, pairs_.sinks, calibration->reference_impulse[m]);
    }
  }

  // Virtual balanced-repeater RC model for unbuffered high-fanout nets (fo > 16)
  // prior to S5B1 W1 SpatialHFN construction: prevents unbuffered 20-45ns slew/Elmore
  // cliffs on broadcast nets from drowning out datapath critical cones during clean-netlist
  // Fine GP, while preserving exact chain-rule VJP consistency (applying the same scale
  // factors to both forward RC and backward detached VJPs) and never disabling the
  // endpoint-dual epigraph objective for unrelated datapath cones.
  VirtualHfnRcScale hfn_scale;
  if (cfg_.exact_egr_rc_calibration && pairs_.group_pair_start_ptr() != nullptr) {
    hfn_scale = compute_virtual_hfn_rc_scales(
        *pairs_.group_pair_start_ptr(), pairs_.root_pins, pairs_.sinks, rc.loads[0].numel(), 16);
    if (hfn_scale.has_hfn) {
      const auto load_scale = hfn_scale.load_scale.to(rc.loads[0].device(), rc.loads[0].scalar_type());
      const auto delay_scale = hfn_scale.delay_scale.to(rc.delays[0].device(), rc.delays[0].scalar_type());
      const auto imp_scale = delay_scale * delay_scale;
      for (std::size_t m = 0; m < caps.size(); ++m) {
        rc.loads[m] = rc.loads[m] * load_scale;
        rc.delays[m] = rc.delays[m] * delay_scale;
        rc.impulses[m] = rc.impulses[m] * imp_scale;
      }
    }
  }

  std::optional<ops::LcbClockState> clk_state;
  if (has_clock()) {
    clk_state = clock_->evaluate(pin_pos, caps, teacher, timing,
                                 cfg_.smooth_extremum, cfg_.extremum_tau_ps, cfg_.rc_calibration);
  }

  auto leaf = [&](const torch::Tensor& value) {
    return value.detach().to(timing.device, timing.dtype).requires_grad_(true);
  };
  const bool need_full_rat = cfg_.satisfied_release_enabled || cfg_.macro_exclusion_enabled;
  QuietTiming quiet(timing, need_full_rat);
  ops::TimingMetrics metrics;
  Adjoints fresh;
  std::array<torch::Tensor, 2> fresh_impulse;
  std::array<torch::Tensor, 2> fresh_clock;
  const bool diff_impulse = cfg_.exact_egr_rc_calibration;
  const double tau_used = vjp_tau();
  if (timing_adjoint_) {
    const double ref_int = cfg_.history_reference_interval > 0.0 ? cfg_.history_reference_interval : 15.0;
    timing_adjoint_->set_schedule_context(iteration, overflow,
                                          predicted_next_steps > 0.0 ? predicted_next_steps : ref_int,
                                          ref_int);
    timing_adjoint_->begin();
  }
  {
    torch::AutoGradMode grad(true);
    SnapshotAdjointScope snapshot(timing, timing_adjoint_.get());
    std::optional<ops::StarClockOverride> clk_override;
    if (clk_state) {
      clk_override.emplace();
      clk_override->clk_pins = clock_->clock_pins_native();
      clk_override->leaf_row_mask = clock_->leaf_row_mask();
      clk_override->clk_r_aat = leaf(clk_state->late_rise_arrival_ps);
      clk_override->clk_f_aat = leaf(clk_state->late_fall_arrival_ps);
      clk_override->base_r_aat = clock_->base_clk_r_aat();
      clk_override->base_f_aat = clock_->base_clk_f_aat();
      clk_override->clk_r_slew = clk_state->late_rise_slew_ps.detach();
      clk_override->clk_f_slew = clk_state->late_fall_slew_ps.detach();
    }
    ClockOverrideScope clock_scope(timing, clk_override ? &*clk_override : nullptr);

    const ops::TimingPair delay{leaf(rc.delays[1]), leaf(rc.delays[2])};
    const ops::TimingPair load{leaf(rc.loads[1]), leaf(rc.loads[2])};
    const ops::TimingPair impulse{
        diff_impulse ? leaf(rc.impulses[1]) : rc.impulses[1].to(timing.device, timing.dtype),
        diff_impulse ? leaf(rc.impulses[2]) : rc.impulses[2].to(timing.device, timing.dtype)};
    metrics = timing.forward(delay, impulse, load);
    torch::Tensor loss = cfg_.combined_loss ? -(wns_coeff * metrics.wns + tns_coeff * metrics.tns)
        : (timing_adjoint_ && timing_adjoint_->soft_tns.defined() ? timing_adjoint_->soft_tns : -metrics.tns);
    if (!cfg_.combined_loss && cfg_.exact_egr_rc_calibration
        && timing.last_endpoint_slack_tensor.defined()
        && timing.last_endpoint_slack_tensor.requires_grad()
        && timing.last_endpoint_slack_tensor.numel() > 1) {
      const auto epigraph_loss = compute_endpoint_dual_epigraph_loss(
          timing.last_endpoint_slack_tensor, tau_used, /*epigraph_share=*/0.20, /*max_frontier_boost=*/4.0);
      if (epigraph_loss.defined() && epigraph_loss.requires_grad()) {
        loss = loss + epigraph_loss.to(loss.device(), loss.scalar_type());
      }
    }
    torch::autograd::variable_list input{delay[0], delay[1], load[0], load[1]};
    const std::size_t imp_idx0 = input.size();
    if (diff_impulse) {
      input.push_back(impulse[0]);
      input.push_back(impulse[1]);
    }
    const std::size_t clk_idx0 = input.size();
    if (clk_override) {
      input.push_back(clk_override->clk_r_aat);
      input.push_back(clk_override->clk_f_aat);
    }
    torch::autograd::variable_list vjp;
    {
      ECC_PLACEOPT_PROFILE_SCOPE("star.refresh.timing_backward");
      vjp = loss.requires_grad() ? torch::autograd::grad({loss}, input, {}, false, false, true)
                                 : torch::autograd::variable_list(input.size());
    }
    for (std::size_t i = 0; i < fresh.size(); ++i) {
      fresh[i] = (vjp[i].defined() ? vjp[i].detach() : torch::zeros_like(input[i])).to(l.device(), l.scalar_type());
    }
    if (diff_impulse) {
      for (std::size_t i = 0; i < 2; ++i) {
        const auto& g = vjp[imp_idx0 + i];
        auto raw_imp = (g.defined() ? g.detach() : torch::zeros_like(input[imp_idx0 + i])).to(l.device(), l.scalar_type());
        fresh_impulse[i] = torch::where(torch::isfinite(raw_imp), raw_imp, torch::zeros_like(raw_imp)).clamp_min(0.);
      }
    }
    if (hfn_scale.has_hfn) {
      const auto d_sc = hfn_scale.delay_scale.to(l.device(), l.scalar_type());
      const auto l_sc = hfn_scale.load_scale.to(l.device(), l.scalar_type());
      fresh[0] = fresh[0] * d_sc;
      fresh[1] = fresh[1] * d_sc;
      fresh[2] = fresh[2] * l_sc;
      fresh[3] = fresh[3] * l_sc;
      if (diff_impulse) {
        const auto i_sc = d_sc * d_sc;
        fresh_impulse[0] = fresh_impulse[0] * i_sc;
        fresh_impulse[1] = fresh_impulse[1] * i_sc;
      }
    }
    if (clk_override) {
      for (std::size_t i = 0; i < 2; ++i) {
        const auto& g = vjp[clk_idx0 + i];
        fresh_clock[i] = (g.defined() ? g.detach() : torch::zeros_like(input[clk_idx0 + i])).to(l.device(), l.scalar_type());
      }
    }
    metrics.wns = metrics.wns.detach();
    metrics.tns = metrics.tns.detach();
    metrics.worst = metrics.worst.detach();
  }
  if (timing_adjoint_) timing_adjoint_->finish();

  // Extract live full-chip pin slack & T_ref before post-VJP history pipeline
  torch::Tensor cur_pin_slack;
  std::optional<double> rat_ref_scale;
  if (cfg_.satisfied_release_enabled) {
    if (timing.pin_slack.defined()) cur_pin_slack = timing.pin_slack.detach();
    else if (timing.pin_slack_live_snapshot.defined()) cur_pin_slack = timing.pin_slack_live_snapshot.detach();
    rat_ref_scale = ops::estimate_timer_period_scale(timing.pin_rRAT, timing.pin_fRAT);
  }

  // Input history pipeline: step-invariant accumulate -> fossil_kkt release -> pre-release Decoherence PI=2
  const bool has_history = history_[0].defined();
  const int64_t elapsed = has_history ? std::max<int64_t>(1, iteration - previous_iteration_) : 0;
  const double ref_interval = cfg_.history_reference_interval > 0.0 ? cfg_.history_reference_interval : 15.0;
  double update_scale = cfg_.accumulate ? cfg_.accumulate_gain : 1.0;
  if (cfg_.accumulate && has_history) {
    update_scale = cfg_.accumulate_gain * (static_cast<double>(elapsed) / ref_interval);
  }

  Adjoints committed = fresh;
  std::array<torch::Tensor, 2> next_nodrain = {fresh[0], fresh[1]};
  std::array<torch::Tensor, 2> imp_weights = fresh_impulse;
  std::array<torch::Tensor, 2> clk_weights = fresh_clock;
  if (cfg_.accumulate) {
    for (std::size_t i = 0; i < committed.size(); ++i) {
      committed[i] = update_scale * fresh[i];
      if (has_history) committed[i] = history_[i] + committed[i];
    }
    for (std::size_t i = 0; i < 2; ++i) {
      next_nodrain[i] = update_scale * fresh[i];
      if (has_history && nodrain_delay_history_[i].defined()) {
        next_nodrain[i] = nodrain_delay_history_[i] + next_nodrain[i];
      }
    }
    if (diff_impulse && fresh_impulse[0].defined()) {
      const bool has_imp_hist = impulse_history_[0].defined();
      for (std::size_t i = 0; i < 2; ++i) {
        imp_weights[i] = update_scale * fresh_impulse[i];
        if (has_imp_hist) imp_weights[i] = impulse_history_[i] + imp_weights[i];
      }
    }
    if (has_clock() && fresh_clock[0].defined()) {
      const bool has_clk_hist = clock_history_[0].defined();
      for (std::size_t i = 0; i < 2; ++i) {
        clk_weights[i] = update_scale * fresh_clock[i];
        if (has_clk_hist) clk_weights[i] = clock_history_[i] + clk_weights[i];
      }
    }
  }

  ops::FossilKktReleaseResult rel_res;
  if (cfg_.accumulate && cfg_.satisfied_release_enabled && has_history
      && cur_pin_slack.defined() && prev_pin_slack_.defined()) {
    rel_res = ops::apply_fossil_kkt_release(
        fresh, committed, cur_pin_slack, prev_pin_slack_, overflow, tau_used,
        cfg_.satisfied_release_half_life, static_cast<double>(elapsed),
        cfg_.accumulate_gain,
        cfg_.history_reference_interval > 0.0 ? cfg_.history_reference_interval : 15.0,
        rat_ref_scale);
  }

  Adjoints published = committed;
  ops::DecoherencePiResult pi_res;
  if (cfg_.accumulate && cfg_.boundary_pi_damping && cfg_.boundary_pi_gain > 0.0) {
    double pi_alpha = 0.0;
    const auto* ep_rec = timing_adjoint_ ? timing_adjoint_->last_endpoint_margin() : nullptr;
    if (ep_rec) {
      pi_alpha = ep_rec->alpha;
    } else if (std::isfinite(overflow)) {
      constexpr double kOvStart = 0.26;
      constexpr double kOvFull = 0.09;
      if (overflow <= kOvFull) pi_alpha = 1.0;
      else if (overflow < kOvStart) pi_alpha = std::clamp((kOvStart - overflow) / (kOvStart - kOvFull), 0.0, 1.0);
    }
    std::tie(published, pi_res) = ops::apply_decoherence_pi_damping(
        fresh, committed, next_nodrain, cfg_.accumulate_gain, update_scale,
        cfg_.boundary_pi_gain, pi_alpha);
  }

  // Build Coalesced Smooth-Steiner (S4) trees BEFORE pricing uncovered group loads so
  // covered nets use exact rooted Steiner derivatives (zero double-counting).
  std::optional<ops::CoalescedSteiner> next_steiner;
  std::optional<ops::CoalescedSteiner> next_clock_steiner;
  const double coalesce_tau = 2.0 * std::max(gamma, 1e-6);
  if (cfg_.surrogate_mode == ops::StarSurrogateMode::CoalescedSteinerElmore
      && steiner_topo != nullptr && pairs_.pair_count() > 0) {
    ECC_PLACEOPT_PROFILE_SCOPE("star.refresh.build_coalesced_steiner");
    next_steiner = ops::CoalescedSteiner::build(
        pairs_, *steiner_topo, pin_pos, caps[0], cfg_.steiner_max_degree, coalesce_tau,
        nullptr, -1, effective_seg_rc_cal);
  }
  const torch::Tensor covered_mask = next_steiner ? next_steiner->covered_net_mask : torch::Tensor();

  auto delay = (published[0] + published[1]).index_select(0, pairs_.sinks);
  torch::Tensor next_impulse;
  if (diff_impulse && imp_weights[0].defined() && imp_weights[1].defined()) {
    next_impulse = (imp_weights[0] + imp_weights[1]).index_select(0, pairs_.sinks);
  }
  torch::Tensor star_load = torch::zeros_like(delay);
  torch::Tensor group_env_load = torch::zeros({pairs_.num_groups()}, delay.options());
  torch::Tensor total_pair_load = torch::zeros_like(delay);
  if (cfg_.load_sign != ops::StarLoadSign::Zero) {
    total_pair_load = pairs_.load_adjoint(published[2], calibration ? calibration->root_scale[1] : torch::Tensor(),
                                          ops::StarLoadGeometry::Pair)
        + pairs_.load_adjoint(published[3], calibration ? calibration->root_scale[2] : torch::Tensor(),
                              ops::StarLoadGeometry::Pair);
    if (cfg_.load_sign == ops::StarLoadSign::Clamp) total_pair_load = total_pair_load.clamp_min(0.);
    if (cfg_.load_geometry == ops::StarLoadGeometry::Pair) {
      star_load = total_pair_load;
    } else {
      std::tie(star_load, group_env_load) = pairs_.load_adjoint_split(published[2], published[3], cfg_.load_sign);
      // Apply shared-branch fallback pricing STRICTLY to uncovered nets lacking a rooted
      // CoalescedSteiner tree; covered trees already compute exact beta_d*c_e + c_e*anc_k_r_len.
      if (cfg_.exact_egr_rc_calibration
          && group_env_load.defined() && group_env_load.numel() == pairs_.num_groups()
          && pairs_.group_pair_start_ptr() != nullptr) {
        group_env_load = apply_shared_branch_cap_pricing(
            group_env_load, delay, l, *pairs_.group_pair_start_ptr(),
            pairs_.r_unit, pairs_.c_unit, cur_cong_ratio, covered_mask);
      }
    }
  }
  TORCH_CHECK(torch::isfinite(delay).all().item<bool>()
                  && torch::isfinite(star_load).all().item<bool>()
                  && torch::isfinite(group_env_load).all().item<bool>()
                  && (!next_impulse.defined() || torch::isfinite(next_impulse).all().item<bool>()),
              "non-finite Star TDP snapshot weight");

  torch::Tensor next_clock_delay, next_clock_generic_caps;
  if (has_clock() && clk_weights[0].defined()) {
    next_clock_delay = clock_->launch_capture_pair_adjoint(clk_weights[0], clk_weights[1]);
    next_clock_generic_caps = clock_->gather_compact_caps(caps)[0].detach().clone();
  }
  if (has_clock() && cfg_.lcb_ff_clock_steiner_enabled
      && cfg_.surrogate_mode == ops::StarSurrogateMode::CoalescedSteinerElmore
      && steiner_topo != nullptr) {
    ECC_PLACEOPT_PROFILE_SCOPE("star.refresh.build_clock_steiner");
    const auto compact_pos = clock_->gather_compact_pin_pos(pin_pos);
    next_clock_steiner = ops::CoalescedSteiner::build(
        clock_->pairs(), *steiner_topo, compact_pos, next_clock_generic_caps,
        cfg_.steiner_max_degree, coalesce_tau,
        &clock_->compact_to_native_cpu(), clock_->native_pin_count());
  }

  // Window-0 Invariant Envelope Gauge calibration
  double fresh_k = 0.;
  double cached_applied_ratio = 0.;
  const double cur_tns_val = metrics.tns.item<double>();
  const double eff_kappa_tns = eff_kappa;
  auto probe_envelope_lambda = [&](const torch::Tensor& probe_delay,
                                   const torch::Tensor& probe_star_load,
                                   const torch::Tensor& probe_group_env_load,
                                   const torch::Tensor& probe_impulse,
                                   const torch::Tensor& probe_clk_delay) -> std::pair<double, double> {
    ECC_PLACEOPT_PROFILE_SCOPE("star.refresh.probe_lambda");
    torch::AutoGradMode grad(true);
    const auto probe = pos.detach().clone().requires_grad_(true);
    const auto term = eval_raw_objective(
        pin_position(probe), caps[0], probe_delay, probe_star_load, probe_group_env_load,
        probe_impulse, next_steiner ? &*next_steiner : nullptr,
        next_clock_generic_caps, probe_clk_delay,
        next_clock_steiner ? &*next_clock_steiner : nullptr,
        gamma, /*window0_envelope_gauge=*/true);
    const auto timing_grad = torch::autograd::grad({term}, {probe}, {}, false, false, true)[0];
    const auto timing_l1 = movable_l1(timing_grad, num_nodes_, num_movable_);
    if (timing_l1 > 0.) {
      const auto wl = wirelength(probe);
      const auto wl_grad = torch::autograd::grad({wl}, {probe}, {}, false, false, true)[0];
      // Unified scale-invariant active-support normalization (2.5x concentration, 12x p99
      // per-cell force envelope) across GP1 and post-S5B1 restarts; closed-loop real_k
      // feedback damping handles any transient sparse-cone overshoot without starving healthy cones.
      const auto probe_res = compute_active_support_lambda_ratio(
          timing_grad, wl_grad, num_nodes_, num_movable_, eff_kappa_tns, 12.0, 2.5);
      if (probe_res.ratio > 0. && std::isfinite(probe_res.ratio)) {
        return {eff_kappa_tns * probe_res.ratio, probe_res.ratio};
      }
    }
    return {0., 0.};
  };

  auto probe_fresh_envelope_lambda = [&]() -> std::pair<double, double> {
    const double fresh_scale = cfg_.accumulate ? cfg_.accumulate_gain : 1.0;
    const auto f_delay = (fresh_scale * (fresh[0] + fresh[1])).index_select(0, pairs_.sinks);
    torch::Tensor f_star_load = torch::zeros_like(f_delay);
    torch::Tensor f_group_env = torch::zeros({pairs_.num_groups()}, f_delay.options());
    if (cfg_.load_sign != ops::StarLoadSign::Zero) {
      const auto f_l1 = fresh_scale * fresh[2];
      const auto f_l2 = fresh_scale * fresh[3];
      if (cfg_.load_geometry == ops::StarLoadGeometry::Pair) {
        f_star_load = pairs_.load_adjoint(f_l1, calibration ? calibration->root_scale[1] : torch::Tensor(),
                                          ops::StarLoadGeometry::Pair)
            + pairs_.load_adjoint(f_l2, calibration ? calibration->root_scale[2] : torch::Tensor(),
                                  ops::StarLoadGeometry::Pair);
        if (cfg_.load_sign == ops::StarLoadSign::Clamp) f_star_load = f_star_load.clamp_min(0.);
      } else {
        std::tie(f_star_load, f_group_env) = pairs_.load_adjoint_split(f_l1, f_l2, cfg_.load_sign);
        if (cfg_.exact_egr_rc_calibration
            && f_group_env.defined() && f_group_env.numel() == pairs_.num_groups()
            && pairs_.group_pair_start_ptr() != nullptr) {
          f_group_env = apply_shared_branch_cap_pricing(
              f_group_env, f_delay, l, *pairs_.group_pair_start_ptr(),
              pairs_.r_unit, pairs_.c_unit, cur_cong_ratio, covered_mask);
        }
      }
    }
    torch::Tensor f_impulse;
    if (diff_impulse && fresh_impulse[0].defined() && fresh_impulse[1].defined()) {
      f_impulse = (fresh_scale * (fresh_impulse[0] + fresh_impulse[1])).index_select(0, pairs_.sinks);
    }
    torch::Tensor f_clk_delay;
    if (has_clock() && fresh_clock[0].defined()) {
      f_clk_delay = clock_->launch_capture_pair_adjoint(
          fresh_scale * fresh_clock[0], fresh_scale * fresh_clock[1]);
    }
    return probe_envelope_lambda(f_delay, f_star_load, f_group_env, f_impulse, f_clk_delay);
  };

  std::optional<std::pair<double, double>> cached_fresh_probe;
  auto get_fresh_probe = [&]() -> std::pair<double, double> {
    if (!cached_fresh_probe) {
      cached_fresh_probe = probe_fresh_envelope_lambda();
    }
    return *cached_fresh_probe;
  };

  if (!cfg_.fixed_lambda && base_lambda_ == 0. && delay.numel() > 0 && cur_tns_val < 0.) {
    const auto [cand_lambda, ratio] = probe_envelope_lambda(
        delay, star_load, group_env_load, next_impulse, next_clock_delay);
    cached_applied_ratio = ratio;
    if (cand_lambda > 0.) {
      if (cfg_.exact_egr_rc_calibration && prev_restart_lambda_ > 0.) {
        // Scale-invariant KKT-consistent post-S5B1 restart calibration:
        // preserves full timing-to-WL force ratio when W1 shrinks TNS 10x while
        // relaxing lambda -> 0 under KKT complementary slackness as timing closes.
        const double t_ref = (rat_ref_scale && std::isfinite(*rat_ref_scale) && *rat_ref_scale > 1.0)
                                 ? *rat_ref_scale
                                 : 1500.0;
        base_lambda_ = compute_post_restart_lambda(
            prev_restart_lambda_, cand_lambda, ratio, eff_kappa_tns, cur_tns_val, t_ref);
        base_lambda_kappa_ = (ratio > 0.) ? (base_lambda_ / ratio) : eff_kappa_tns;
        fresh_k = base_lambda_kappa_;
      } else {
        base_lambda_ = cand_lambda;
        base_lambda_kappa_ = eff_kappa_tns;
        fresh_k = eff_kappa_tns;
      }
      gen1_probe_tns_ = cur_tns_val;
    }
  } else if (cfg_.exact_egr_rc_calibration && !cfg_.fixed_lambda && base_lambda_ > 0.
             && cur_tns_val < 0. && prev_eff_kappa > 0. && eff_kappa > prev_eff_kappa * 1.05) {
    // Smoothly promote base_lambda_ as progress_ramp climbs (ov 0.55->0.25) or 3D ExactEgr
    // congestion clears, bounded against fresh gen=1-scale adjoints (NOT accumulated history,
    // which grows with gen and would otherwise strangle promotion) and bounded concentration.
    // On post-S5B1 residual tails (prev_restart_lambda_ > 0), severity-gate promotion by
    // |TNS| / (|TNS| + 2*T_ref) so near-closed designs (e.g. WNS near 0ps) never spike.
    double promote = std::clamp(eff_kappa / prev_eff_kappa, 1.0, 2.5);
    if (prev_restart_lambda_ > 0.0) {
      const double t_ref = (rat_ref_scale && std::isfinite(*rat_ref_scale) && *rat_ref_scale > 1.0)
                               ? *rat_ref_scale
                               : 1500.0;
      const double tns_mag = std::abs(cur_tns_val);
      const double sev = tns_mag / (tns_mag + 2.0 * t_ref);
      promote = 1.0 + (std::min(promote, 1.5) - 1.0) * sev;
    }
    const auto [cand_lambda, ratio] = get_fresh_probe();
    if (cand_lambda > 0.) {
      const double promoted = std::min(base_lambda_ * promote, cand_lambda);
      if (promoted > base_lambda_) {
        base_lambda_ = promoted;
      }
      base_lambda_kappa_ = (ratio > 0.) ? (base_lambda_ / ratio) : (prev_eff_kappa * promote);
      fresh_k = base_lambda_kappa_;
    }
  } else if (cfg_.exact_egr_rc_calibration && !cfg_.fixed_lambda && generation_ == 1
             && base_lambda_ > 0. && gen1_probe_tns_ < 0. && cur_tns_val < 0.
             && std::abs(cur_tns_val) < 0.75 * std::abs(gen1_probe_tns_)) {
    // At high initial GP overflow (~0.35), ExactEgr congestion detours and pre-pull
    // slew spikes can transiently inflate gen=1 timing_l1 (collapsing base_lambda_).
    // When TNS drops by >25% on gen=2, re-probe with gen=1-scale fresh adjoints.
    const auto [cand_lambda, ratio] = get_fresh_probe();
    if (cand_lambda > base_lambda_) {
      base_lambda_ = std::clamp(cand_lambda, base_lambda_, 4.0 * base_lambda_);
      fresh_k = (ratio > 0.) ? (base_lambda_ / ratio) : cfg_.kappa;
    }
  }

  // Stiffness-bridge inter-window handoff (decoupled from transient PI boost & fossil_kkt release)
  double next_anchor_mult = 1.0;
  double cur_pi_boost = std::max(pi_res.pi_l1_boost_ratio, 1.0);
  double cur_integral_force = 0.0;
  if (cfg_.stiffness_bridge && current_base_stiffness > 0.0 && std::isfinite(current_base_stiffness)) {
    const double cur_unit_force = compute_unit_force_scale(
        pin_pos, caps[0], delay, total_pair_load,
        next_steiner ? &*next_steiner : nullptr,
        next_clock_generic_caps, next_clock_delay,
        next_clock_steiner ? &*next_clock_steiner : nullptr);
    cur_integral_force = cur_unit_force > 0.0 ? (cur_unit_force / cur_pi_boost) : 0.0;
    if (had_prev_snapshot) {
      const double prev_pi = std::max(sync_pi_boost_ratio_, 1.0);
      double ref_prev_force = (prev_unit_force_at_pos > 0.0)
          ? (prev_unit_force_at_pos / prev_pi) : sync_unit_force_scale_;
      const double force_growth = (ref_prev_force > 0.0 && cur_integral_force > 0.0)
          ? (cur_integral_force / ref_prev_force) : 1.0;
      const double raw_rel_drop = rel_res.released_cap_share > 0.0
          ? std::max(rel_res.released_delay_share, 0.5 * (rel_res.released_delay_share + rel_res.released_cap_share))
          : rel_res.released_delay_share;
      const double rel_drop = std::clamp(raw_rel_drop, 0.0, 0.5);
      const double eff_force_growth = force_growth / std::max(1.0 - rel_drop, 0.5);
      const double max_m = eff_bridge_max;
      next_anchor_mult = std::clamp(prev_end_mult / std::max(eff_force_growth, 1.0), 1.0, max_m);
    }
    sync_base_stiffness_ = current_base_stiffness;
    sync_anchor_mult_ = next_anchor_mult;
    sync_mult_ = next_anchor_mult;
    sync_unit_force_scale_ = cur_integral_force;
    sync_pi_boost_ratio_ = cur_pi_boost;
  } else {
    sync_base_stiffness_ = 0.0;
    sync_anchor_mult_ = 1.0;
    sync_mult_ = 1.0;
    sync_unit_force_scale_ = 0.0;
    sync_pi_boost_ratio_ = 1.0;
  }

  // Closed-loop physical real_k runaway feedback damper: probes gen=1-scale fresh adjoints
  // on gen >= 2 refreshes (never penalizing normal dual integral accumulation) and damps
  // base_lambda_ cleanly to 1.5*cand_live whenever live fresh_k > 3*eff_kappa.
  if (cfg_.exact_egr_rc_calibration && !cfg_.fixed_lambda && base_lambda_ > 0.0
      && generation_ >= 1 && cur_tns_val < 0.0 && eff_kappa_tns > 0.0) {
    const auto [cand_live, ratio_live] = get_fresh_probe();
    if (cand_live > 0.0 && ratio_live > 0.0) {
      fresh_k = base_lambda_ / ratio_live;
      const double damped = compute_runaway_damped_lambda(
          base_lambda_, cand_live, ratio_live, eff_kappa_tns, 3.0, 1.5);
      if (damped < base_lambda_) {
        base_lambda_ = damped;
        base_lambda_kappa_ = base_lambda_ / ratio_live;
        fresh_k = base_lambda_kappa_;
        sync_anchor_mult_ = 1.0;
        sync_mult_ = 1.0;
      }
    }
  }

  // Compute exact applied realized force ratio AFTER every calibration, stiffness-bridge
  // sync_mult_, and runaway-damping step so `real_k` truthfully reports actual applied
  // timing-to-WL force ratio (never falsely 0 when nonzero timing force is active) and
  // stays cleanly separated from `fresh_k`.
  const double effective_lambda_now = cfg_.fixed_lambda.value_or(base_lambda_) * sync_mult_;
  double applied_ratio = cached_applied_ratio;
  if (!(applied_ratio > 0.0) && effective_lambda_now > 0.0 && delay.numel() > 0) {
    const auto [cand_applied, ratio_applied] = probe_envelope_lambda(
        delay, star_load, group_env_load, next_impulse, next_clock_delay);
    (void)cand_applied;
    applied_ratio = ratio_applied;
  }
  const double applied_real_k =
      (effective_lambda_now > 0.0 && applied_ratio > 0.0 && std::isfinite(applied_ratio))
          ? (effective_lambda_now / applied_ratio)
          : 0.0;
  last_applied_ratio_ = (applied_ratio > 0.0 && std::isfinite(applied_ratio)) ? applied_ratio : 0.0;
  last_realized_kappa_ = applied_real_k;
  last_fresh_kappa_ = (fresh_k > 0.0 && std::isfinite(fresh_k)) ? fresh_k : 0.0;

  calibration_ = std::move(calibration);
  history_ = std::move(committed);
  nodrain_delay_history_ = std::move(next_nodrain);
  if (diff_impulse && imp_weights[0].defined()) impulse_history_ = std::move(imp_weights);
  if (has_clock()) clock_history_ = std::move(clk_weights);
  if (cur_pin_slack.defined()) prev_pin_slack_ = cur_pin_slack.detach().to(torch::kCPU, torch::kFloat64).clone();
  generic_caps_ = caps[0].detach().clone();
  delay_weight_ = std::move(delay);
  star_load_weight_ = std::move(star_load);
  group_env_load_ = std::move(group_env_load);
  impulse_weight_ = std::move(next_impulse);
  total_pair_load_proxy_ = std::move(total_pair_load);
  clock_delay_weight_ = std::move(next_clock_delay);
  clock_generic_caps_ = std::move(next_clock_generic_caps);
  steiner_ = std::move(next_steiner);
  clock_steiner_ = std::move(next_clock_steiner);
  lambda_ = effective_lambda_now;
  if (first_refresh_iteration_ < 0) first_refresh_iteration_ = iteration;
  previous_iteration_ = iteration;
  active_ = pairs_.pair_count() > 0;
  dirty_ = false;
  ++generation_;
  if (dynamic_refresh_) {
    dynamic_refresh_->on_snapshot_published(
        iteration, generation_, pos, pin_pos, pairs_,
        delay_weight_, total_pair_load_proxy_, generic_caps_,
        pin_to_node_, num_nodes_, num_movable_, row_height_, lambda_,
        clock(), clock_steiner(), cfg_.lcb_ff_clock_steiner_enabled,
        cfg_.surrogate_mode, clock_delay_weight_, clock_generic_caps_,
        steiner());
  }
  std::clog << "StarTdp refresh iter=" << iteration << " gen=" << generation_
            << " pairs=" << pairs_.pair_count()
            << " steiner_edges=" << (steiner_ ? steiner_->num_edges() : 0)
            << " clk_pairs=" << (has_clock() ? clock_->leaf_pair_count() : 0)
            << " overflow=" << overflow << " wns=" << metrics.wns.item<double>()
            << " tns=" << metrics.tns.item<double>()
            << " lambda=" << lambda_ << " lambda_base=" << base_lambda_
            << " sync=" << sync_mult_
            << " real_k=" << applied_real_k
            << " fresh_k=" << last_fresh_kappa_
            << " margin=" << last_endpoint_margin_eff()
            << " rel_d=" << rel_res.released_delay_share
            << " pi_kp=" << pi_res.k_p << " pi_cos=" << pi_res.cosine
            << " vjp_tau=" << tau_used << "->" << vjp_tau();
  if (steiner_ && steiner_->has_segment_rc_calibration()) {
    std::clog << " egr_seg_rc=1 cal_edges=" << steiner_->calibrated_edge_count()
              << " r_sc=" << steiner_->mean_r_scale()
              << " c_sc=" << steiner_->mean_c_scale();
  }
  std::clog << '\n';
  return metrics;
}

torch::Tensor StarTdp::objective(const torch::Tensor& pin_pos, double gamma) const {
  if (!active()) return {};
  return lambda_ * eval_raw_objective(
      pin_pos, generic_caps_, delay_weight_, star_load_weight_, group_env_load_,
      impulse_weight_, steiner_ ? &*steiner_ : nullptr,
      clock_generic_caps_, clock_delay_weight_,
      clock_steiner_ ? &*clock_steiner_ : nullptr,
      gamma, /*window0_envelope_gauge=*/false);
}

torch::Tensor StarTdp::curvature(const torch::Tensor& pin_pos, double gamma, double alpha,
                                 bool force_pair_load) const {
  if (!active() || !cfg_.curvature) return {};
  ECC_PLACEOPT_PROFILE_SCOPE("star.curvature");
  torch::Tensor total;
  if (!force_pair_load && steiner_ && cfg_.surrogate_mode == ops::StarSurrogateMode::CoalescedSteinerElmore) {
    total = steiner_->rowsum(pairs_, pin_pos, generic_caps_, delay_weight_,
                             star_load_weight_, group_env_load_, pin_to_node_,
                             num_nodes_, num_movable_, cfg_.distance, cfg_.load_geometry,
                             gamma, cfg_.elmore_rowsum_axes, cfg_.rowsum_full_linear_slope,
                             impulse_weight_);
  } else {
    const auto& pair_load = force_pair_load ? total_pair_load_proxy_ : star_load_weight_;
    total = pairs_.rowsum(pin_pos, generic_caps_, delay_weight_, pair_load, pin_to_node_,
                          num_nodes_, num_movable_, cfg_.distance, ops::StarLoadGeometry::Pair, gamma,
                          cfg_.elmore_rowsum_axes, cfg_.rowsum_full_linear_slope);
    if (!force_pair_load && cfg_.load_geometry != ops::StarLoadGeometry::Pair
        && group_env_load_.defined() && group_env_load_.numel() > 0) {
      total = total + pairs_.net_lse_rowsum(pin_pos, group_env_load_, pin_to_node_,
                                            num_nodes_, num_movable_, gamma);
    }
  }

  if (has_clock() && clock_delay_weight_.defined() && clock_delay_weight_.numel() > 0) {
    const auto compact_pos = clock_->gather_compact_pin_pos(pin_pos);
    const auto zero_load = torch::zeros_like(clock_delay_weight_);
    const auto zero_env = torch::zeros({clock_->pairs().num_groups()}, clock_delay_weight_.options());
    torch::Tensor clk_rs;
    if (!force_pair_load && clock_steiner_ && cfg_.lcb_ff_clock_steiner_enabled
        && cfg_.surrogate_mode == ops::StarSurrogateMode::CoalescedSteinerElmore) {
      clk_rs = clock_steiner_->rowsum(clock_->pairs(), compact_pos, clock_generic_caps_,
                                      clock_delay_weight_, zero_load, zero_env,
                                      clock_->compact_pin_to_node(), num_nodes_, num_movable_,
                                      cfg_.distance, ops::StarLoadGeometry::Pair, gamma,
                                      cfg_.elmore_rowsum_axes, cfg_.rowsum_full_linear_slope);
    } else {
      clk_rs = clock_->pairs().rowsum(compact_pos, clock_generic_caps_, clock_delay_weight_, zero_load,
                                      clock_->compact_pin_to_node(), num_nodes_, num_movable_,
                                      cfg_.distance, ops::StarLoadGeometry::Pair, gamma,
                                      cfg_.elmore_rowsum_axes, cfg_.rowsum_full_linear_slope);
    }
    total = total + clk_rs;
  }
  return (alpha * lambda_) * total;
}

void StarTdp::transport_momentum(torch::Tensor u, const torch::Tensor& v, const torch::Tensor& base,
                                 const torch::Tensor& timing, double alpha) {
  if (!active() || !timing.defined() || !cfg_.momentum_transport) return;
  torch::NoGradGuard guard;
  const auto base_xy = torch::cat({base, base});
  if (u.defined() && v.defined() && carried_base_.defined() && timing.numel() == u.numel()) {
    const auto used = (carried_base_ + carried_timing_).clamp_min(1.);
    const auto next = (carried_base_ + (carried_alpha_ / alpha) * timing).clamp_min(1.);
    const auto factor = (used / next).clamp_max(1.).sqrt();
    // Keep coordinates at exactly the old u where the metric did not grow.
    u.copy_(torch::where(factor < 1., v - factor.to(u.scalar_type()) * (v - u), u));
  }
  carried_base_ = base_xy;
  carried_timing_ = timing;
  carried_alpha_ = alpha;
}

}  // namespace ecc_placeopt::flows
