#include <ecc_placeopt/runtime_profile.h>
// Port of dreamplace/NonLinearPlace.py, global placement for place_only:
//   __call__ global_place_flag branch up to dump_stage("global_place")   :3880-6576
//     construct_model, Nesterov construction, initialize_learning_rate,
//     Lgamma/Llambda/Lsub stop criteria, one_descent_step,
//     check_plateau/check_divergence, entropy_injection, the
//     Lgamma/Llambda/Lsub loops, best position and macro halo restore.
//   routability_opt_flag: inflation state, ordinary inflation trigger,
//     GPUGR route map, adjust_node_area, density/optimizer restart, and the
//     node size / pin offset rollback before legalization        :4068-4084, 5375-6300
//   l_shape_routability_flag: placement_topology_iteration.update_before_objective's
//     L-shape update, the L-shape policy reset at stage start and the
//     inflation recovery (flows/l_shape_iteration.cpp)
// Branches rejected by PlaceObj/BasicPlace construction (fence regions,
// joint flows, sizing modes) are not ported here; enhanced
// inflation and legalization before each inflation round are rejected below. Python
// keeps the observability hooks (sizing/timing summaries, profiles,
// L-shape telemetry); they do not change placement state and are not ported.
// P4's timing gate, gradient balance and topology adapters are in timing.cpp.
// Continuous size-only best-state restore runs before final projection even
// with no patience stopping, using the state that produced each metric.

#include <ecc_placeopt/analysis/physical_field_port.hpp>
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/flows/continuous_early_stop.h>
#include <ecc_placeopt/flows/discrete/buffer_commit.h>
#include <ecc_placeopt/flows/gp/continuation.h>
#include <ecc_placeopt/flows/gp/midplace_repair.h>
#include <ecc_placeopt/flows/l_shape_iteration.h>
#include <ecc_placeopt/flows/star_tdp.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/numpy_compat.h>
#include <ecc_placeopt/ops/electric_potential/electric_overflow.h>
#include <ecc_placeopt/ops/move_boundary/move_boundary.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>
#include <ecc_placeopt/ops/routability/routability_controller.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>

#include <torch/optim/adam.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <iostream>
#include <span>
#include <sstream>
#include <tuple>
#include <stdexcept>

namespace ecc_placeopt {

namespace {

using MetricPtr = std::shared_ptr<EvalMetrics>;
using LsubMetrics = std::vector<MetricPtr>;
using LlambdaMetrics = std::vector<LsubMetrics>;
using LgammaMetrics = std::vector<LlambdaMetrics>;

[[noreturn]] void unsupported(const std::string& what) {
  throw std::runtime_error("ecc-placeopt: " + what + " is not migrated yet");
}

std::string strip_lower_str(const std::string& s) {
  auto b = std::find_if_not(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
  auto e = std::find_if_not(s.rbegin(), s.rend(), [](unsigned char c) { return std::isspace(c); }).base();
  std::string out = b < e ? std::string(b, e) : std::string();
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
  return out;
}

/// np.mean over a contiguous float64 array: pairwise add.reduce / n
double np_mean(const std::vector<double>& x) { return numpy::pairwise_sum(x) / static_cast<double>(x.size()); }

/// The native global-place loop keeps the placement Nesterov object for its
/// existing observability callback.  Size-only stages have a separate Adam
/// parameter group in Python (size and VT tensors); keep the small snapshot
/// needed by the inflation restart boundary here rather than serializing an
/// opaque optimizer archive.
struct AdamSizingState {
  struct Entry {
    std::size_t parameter_index = 0;
    int64_t step = 0;
    torch::Tensor exp_avg, exp_avg_sq;
  };
  std::vector<Entry> entries;
};

AdamSizingState snapshot_adam_sizing_state(const torch::optim::Adam& optimizer,
                                           const std::vector<torch::Tensor>& parameters) {
  AdamSizingState snapshot;
  for (std::size_t index = 0; index < parameters.size(); ++index) {
    const auto it = optimizer.state().find(parameters[index].unsafeGetTensorImpl());
    if (it == optimizer.state().end() || !it->second) continue;
    const auto* state = dynamic_cast<const torch::optim::AdamParamState*>(it->second.get());
    if (!state) throw std::runtime_error("Adam sizing optimizer has an unexpected parameter state");
    snapshot.entries.push_back({index, state->step(), state->exp_avg().defined() ? state->exp_avg().detach().clone()
                                                                                 : torch::Tensor(),
                                state->exp_avg_sq().defined() ? state->exp_avg_sq().detach().clone() : torch::Tensor()});
  }
  return snapshot;
}

void restore_adam_sizing_state(torch::optim::Adam& optimizer, const AdamSizingState& snapshot,
                               const std::vector<torch::Tensor>& parameters) {
  optimizer.state().clear();
  for (const auto& entry : snapshot.entries) {
    if (entry.parameter_index >= parameters.size()) throw std::runtime_error("invalid Adam sizing state parameter index");
    auto state = std::make_unique<torch::optim::AdamParamState>();
    state->step(entry.step);
    state->exp_avg(entry.exp_avg.defined() ? entry.exp_avg.detach().clone() : torch::Tensor());
    state->exp_avg_sq(entry.exp_avg_sq.defined() ? entry.exp_avg_sq.detach().clone() : torch::Tensor());
    optimizer.state()[parameters[entry.parameter_index].unsafeGetTensorImpl()] = std::move(state);
  }
}

/// metric_has_nonfinite_value over the migrated fields
bool metric_has_nonfinite_value(const EvalMetrics& m) {
  for (const auto* t : {&m.objective, &m.wirelength, &m.density, &m.density_weight, &m.hpwl, &m.overflow,
                        &m.max_density, &m.gamma}) {
    if (t->defined() && !torch::isfinite(*t).all().item<bool>()) return true;
  }
  const auto timing = m.timing.to_json();
  for (const auto& value : timing) {
    if (value.is_number() && !std::isfinite(value.get<double>())) return true;
  }
  return false;
}

/// _last_metric_from_metrics
MetricPtr last_metric(const LgammaMetrics& metrics) {
  for (auto g = metrics.rbegin(); g != metrics.rend(); ++g) {
    for (auto l = g->rbegin(); l != g->rend(); ++l) {
      if (!l->empty()) return l->back();
    }
  }
  return nullptr;
}

}  // namespace

GpDivergenceReason detect_gp_divergence(
    const std::vector<std::array<double, 2>>& history,
    std::size_t window,
    double threshold,
    double best_hpwl,
    double best_overflow,
    double stop_overflow,
    bool routability) {
  if (window < 2 || history.size() < window || !(best_hpwl > 0.0) || !(best_overflow > 0.0)) {
    return GpDivergenceReason::kNone;
  }
  std::vector<double> wl(window), of(window);
  for (std::size_t i = 0; i < window; ++i) {
    wl[i] = history[history.size() - window + i][0];
    of[i] = history[history.size() - window + i][1];
  }
  // If the current iterate is at or below both best overflow and best HPWL
  // (e.g. rapid monotonic descent after a topology/pin move), do not mistake
  // higher historical iterates in the trailing window for divergence.
  const double overflow_floor = std::max(stop_overflow, best_overflow);
  const double cur_hpwl = wl.back();
  const double cur_overflow = of.back();
  if (cur_overflow <= overflow_floor && cur_hpwl <= best_hpwl * (1.0 + threshold * 1.2)) {
    return GpDivergenceReason::kNone;
  }
  // x[:, 1] is a strided view; numpy reduces non-contiguous 1-D input
  // with the same pairwise sum over the elements.
  const double overflow_mean = np_mean(of);
  std::vector<float> overflow_diff(window - 1);
  for (std::size_t i = 0; i + 1 < window; ++i) {
    const double diff = of[i + 1] - of[i];
    overflow_diff[i] = std::max(0.0, static_cast<double>((diff > 0) - (diff < 0)));
  }
  // np.float32 sum / int stays float32 and is compared with 0.6 as
  // float32 (NumPy 2 promotion of Python scalars).
  const float overflow_diff_ratio =
      numpy::pairwise_sum(overflow_diff) / static_cast<float>(overflow_diff.size());
  const auto [mn, mx] = std::minmax_element(of.begin(), of.end());
  const double overflow_range = *mx - *mn;
  const double wl_mean = np_mean(wl);
  const double wl_ratio = (wl_mean - best_hpwl) / best_hpwl;
  const double overflow_ratio = (overflow_mean - overflow_floor) / best_overflow;
  if (wl_ratio > threshold * 1.2) {
    // this condition is not suitable for routability-driven opt with cell inflation
    if (!routability && overflow_ratio > threshold && cur_overflow > overflow_floor) {
      return GpDivergenceReason::kOverflowIncrease;
    }
    if (overflow_range / overflow_mean < threshold) {
      return GpDivergenceReason::kOverflowPlateau;
    }
    if (overflow_diff_ratio > 0.6f) {
      return GpDivergenceReason::kOverflowFluctuate;
    }
  }
  return GpDivergenceReason::kNone;
}

bool should_stop_lgamma_divergence(
    std::size_t metrics_size,
    std::size_t lookback,
    int64_t lgamma_step,
    int64_t last_discontinuity_lgamma_step,
    double cur_overflow,
    double prev_overflow,
    double cur_hpwl,
    double best_hpwl) {
  if (lookback == 0 || metrics_size <= lookback) return false;
  if (!std::isfinite(cur_overflow) || !std::isfinite(cur_hpwl)) return true;
  if (last_discontinuity_lgamma_step >= 0
      && (lgamma_step - last_discontinuity_lgamma_step) <= static_cast<int64_t>(lookback)) {
    return false;
  }
  if (!std::isfinite(prev_overflow) || !std::isfinite(best_hpwl) || !(best_hpwl > 0.0)) {
    return false;
  }
  return cur_overflow > prev_overflow && cur_hpwl > best_hpwl * 2.0;
}

bool record_early_rescue_lgamma_discontinuity(
    int64_t lgamma_step,
    int64_t& last_discontinuity_lgamma_step,
    int64_t& rescue_refresh_count,
    int64_t max_refreshes) {
  if (max_refreshes <= 0 || rescue_refresh_count >= max_refreshes) return false;
  last_discontinuity_lgamma_step = lgamma_step;
  ++rescue_refresh_count;
  return true;
}

bool rollback_pos_to_best_snapshot(torch::Tensor& pos, const torch::Tensor& best_pos) {
  if (!pos.defined() || !best_pos.defined() || best_pos.numel() != pos.numel()) {
    return false;
  }
  if (!torch::isfinite(best_pos).all().item<bool>()) {
    return false;
  }
  torch::NoGradGuard no_grad;
  pos.detach().copy_(best_pos.to(pos.device(), pos.scalar_type()));
  return true;
}

NonLinearPlace::NonLinearPlace(const PlaceOptConfig& cfg, MacroPlaceDB& placedb) : BasicPlace(cfg, placedb) {
  build_legality_check(placedb);
}


std::vector<MetricPtr> NonLinearPlace::global_place(PlaceOptConfig& cfg, MacroPlaceDB& placedb) {
  ECC_PLACEOPT_PROFILE_SCOPE("global_placement");
  gp_cancelled = false;
  last_gp_outcome = flows::GpRunOutcome::kCompleted;
  if (!cfg.gp.global_place_flag) unsupported("placement without global placement");
  if (cfg.timing.with_sta && cfg.timing.enable_net_weighting && !flows::diff_tdp_enabled(cfg)) {
    const auto& scheme = cfg.timing.net_weighting_scheme;
    if (scheme != "pin2pin" && scheme != "lilith" && scheme != "adams") unsupported("timing net weighting scheme " + scheme);
  }
  if (cfg.io.place_io_engine == PlaceIoEngine::OpenRoad) unsupported("OpenROAD handoff");
  if (cfg.gp.early_stop_patience != 0) unsupported("early_stop_patience");
  if (cfg.timing.star.exact_egr_rc_calibration && !cfg.gp.coarse_gp_only_flag &&
      flows::diff_tdp_uses_star_pin_pair(cfg) &&
      cfg.timing.timing_topology_enable_overflow_threshold < 0.55) {
    cfg.timing.timing_topology_enable_overflow_threshold = 0.55;
  }
  reset_timing_schedule(cfg);
  const bool routability = cfg.routability.routability_opt_flag;
  if (routability) {
    if (ops::routability::is_enhanced_inflation_enabled(cfg)) unsupported("enhanced inflation (enhanced_inflation_flag)");
    if (ops::routability::inflation_legalization_enabled(cfg)) unsupported("legalize_before_each_inflation_flag");
    if (cfg.routability.modularity_inflation_flag) unsupported("modularity inflation");
    if (cfg.routability.gpugr_first_inflation_exit) unsupported("gpugr_first_inflation_exit");
  }
  ops::routability::RoutabilityController routability_controller(cfg);
  active_routability_controller = &routability_controller;
  // cooptimization: the S5B1 sizing-window owner
  if (cfg.discrete.timing_opt_enabled && !inflation_s5b1) {
    inflation_s5b1 = std::make_unique<flows::InflationS5B1>(
        cfg, placedb, *data_collections, op_collections,
        [this, &cfg, &placedb](const torch::Tensor& p) { refresh_live_timing_topology(cfg, placedb, p); },
        [this] { gpugr_parser_cache.reset(); });
  }
  flows::InflationS5B1* cooptimization = inflation_s5b1.get();
  const bool use_direct_schedule =
      direct_buffer_commit && (!midplace_repair || direct_buffer_commit->runtime_pending);
  if (midplace_repair) midplace_repair->runtime_ready(*this, cooptimization, routability_controller);
  if (direct_buffer_commit) direct_buffer_commit->runtime_ready(*this, cooptimization, routability_controller);
  std::optional<flows::PlacementCursor> resume_cursor;
  std::optional<int64_t> restart_sub_iteration;
  flows::MidplaceSchedule* active_schedule = nullptr;
  bool restarted = false;
  if (use_direct_schedule) {
    resume_cursor = direct_buffer_commit->resume_cursor;
    restart_sub_iteration = direct_buffer_commit->resume_sub_iteration;
    active_schedule = &direct_buffer_commit->schedule;
    restarted = direct_buffer_commit->restarted;
  } else if (midplace_repair) {
    resume_cursor = midplace_repair->resume_cursor;
    restart_sub_iteration = midplace_repair->resume_sub_iteration;
    active_schedule = &midplace_repair->schedule;
    restarted = midplace_repair->restarted;
  }
  const auto* restart_schedule = restarted ? active_schedule : nullptr;
  namespace rt = ops::routability;
  const bool l_shape = routability && cfg.l_shape.l_shape_routability_flag;
  flows::LShapeIterationContext l_shape_context{*data_collections, op_collections, gpugr_parser_cache};

  int64_t iteration = resume_cursor ? resume_cursor->raw_iteration : initial_iteration;
  LgammaMetrics all_metrics;
  const double stop_overflow = cfg.gp.stop_overflow;
  const double target_density_param = cfg.geometry.target_density;
  // macro place use external 1 stage to place macros
  const bool macro_place_flag = cfg.gp.macro_place_flag;
  auto stages = cfg.gp.stages;
  if (macro_place_flag && cfg.gp.two_stage_flag && !stages.empty()) stages.insert(stages.begin(), stages[0]);
  bool macro_placed = false;
  auto& d = *data_collections;
  const auto& db = placedb;
  const int64_t num_nodes = db.num_nodes();
  const int64_t num_movable = db.num_movable_nodes();
  const int64_t num_filler = db.num_filler_nodes;
  flows::ContinuousBestState best_sizing(
      cfg.gp.early_stop_restore_best
          && cfg.discrete.placement_sizing_mode == PlacementSizingMode::SizeOnly && !cooptimization,
      cfg.gp.early_stop_min_delta);
  const auto sizing_state = [&] {
    return flows::ContinuousSizingState{d.get_continuous_size_parameter(),
        d.sizing.vt_logits, d.sizing.effective_initial_size};
  };
  const auto exit_with_outcome = [&](flows::GpRunOutcome outcome) {
    last_gp_outcome = outcome;
    std::vector<MetricPtr> flat;
    for (const auto& g : all_metrics) {
      for (const auto& l : g) flat.insert(flat.end(), l.begin(), l.end());
    }
    return flat;
  };

  for (std::size_t cur_stage = resume_cursor ? static_cast<std::size_t>(resume_cursor->stage) : 0;
       cur_stage < stages.size(); ++cur_stage) {
    const auto& global_place_params = stages[cur_stage];
    MetricPtr best_metric;
    torch::Tensor best_pos;
    const auto tt = std::chrono::steady_clock::now();

    // construct model and optimizer
    double density_weight = 0.0;
    if (macro_place_flag && cur_stage == 1) {
      density_weight = all_metrics.back().back().back()->density_weight.item<double>()
                       / cfg.gp.two_stage_density_scaler;
      // at the 2nd stage, total_movable_node_area should exclude movable macro area to enable more aggresive spreading of cells
      placedb.total_movable_node_area = placedb.total_movable_cell_area;
    }
    // construct placement model
    model = std::make_unique<PlaceObj>(density_weight, cfg, placedb, d, op_collections, global_place_params);
    if (placedb.pending_warm_schedule_state) {
      flows::apply_warm_schedule_state(*model, *placedb.pending_warm_schedule_state);
      placedb.pending_warm_schedule_state.reset();
    }
    if (timing_grad_balance_state) model->apply_timing_grad_balance_state(*timing_grad_balance_state);
    if (flows::should_use_live_timing_loss(cfg, diff_tdp_step_status)) model->use_timing_obj = true;
    const bool is_midplace_restart_stage =
        restart_schedule && resume_cursor && static_cast<int64_t>(cur_stage) == resume_cursor->stage;
    rt::InflationState* model_inflation_state = nullptr;
    if (routability) {
      model_inflation_state = &rt::ensure_inflation_state(cfg, placedb, d, inflation_state, static_cast<int64_t>(cur_stage));
    }
    const rt::ModelDensityState model_density{model->init_density, model->density_weight_grad_precond,
                                              model->quad_penalty_coeff};

    const auto optimizer_name = strip_lower_str(global_place_params.optimizer);
    const bool size_only = cfg.discrete.placement_sizing_mode == PlacementSizingMode::SizeOnly;
    if (size_only) validate_native_sizing_execution(cfg);
    const bool adam_sizing = size_only && optimizer_name == "adam";
    const bool zero_step_adam = adam_sizing && model->Lgamma_iteration == 0;
    // Python validates parameter groups before constructing the optimizer:
    // Nesterov owns placement parameters only, while a size-only stage owns
    // the sizing group and therefore uses Adam.  Keep that boundary explicit
    // instead of silently running a no-op Nesterov over the position tensor.
    if ((!size_only && optimizer_name != "nesterov") || (size_only && !adam_sizing)) {
      unsupported("optimizer " + optimizer_name + " for placement_sizing_mode=" + (size_only ? "size_only" : "place_only"));
    }
    const std::optional<double> max_step_size = cfg.gp.placement_initial_learning_rate_max;
    auto move_boundary_op = op_collections.move_boundary_op;
    NesterovAcceleratedGradientOptimizer optimizer(
        pos, 0.0, [this](const torch::Tensor& p) { return model->obj_and_grad_fn(p); },
        [move_boundary_op](const torch::Tensor& p) { (*move_boundary_op)(p); }, cfg.gp.use_bb,
        max_step_size);

    std::vector<torch::Tensor> sizing_parameters;
    if (adam_sizing) {
      for (const auto& parameter : size_params) {
        if (parameter.defined() && parameter.requires_grad()) sizing_parameters.push_back(parameter);
      }
      for (const auto& parameter : vt_params) {
        if (parameter.defined() && parameter.requires_grad()) sizing_parameters.push_back(parameter);
      }
      if (sizing_parameters.empty()) {
        throw std::invalid_argument("No trainable sizing parameters selected for placement_sizing_mode=size_only");
      }
    }
    std::unique_ptr<torch::optim::Adam> sizing_optimizer;
    if (adam_sizing) {
      const double stage_learning_rate = global_place_params.learning_rate;
      const bool real_size = cfg.discrete.sizing_parameterization == SizingParameterization::RealSize;
      const double sizing_learning_rate = real_size
                                              ? cfg.discrete.real_size_learning_rate
                                              : cfg.discrete.sizing_learning_rate.value_or(stage_learning_rate);
      if (!std::isfinite(sizing_learning_rate) || sizing_learning_rate < 0.0) {
        throw std::invalid_argument("sizing learning rate must be finite and non-negative");
      }
      torch::optim::AdamOptions options(sizing_learning_rate);
      options.betas(std::make_tuple(0.9, 0.999));
      options.eps(1e-8);
      sizing_optimizer = std::make_unique<torch::optim::Adam>(sizing_parameters, options);
      std::clog << "use Adam sizing parameter group lr=" << sizing_learning_rate << " parameters="
                << sizing_parameters.size() << "\n";
    }
    std::clog << "use " << optimizer_name << " optimizer\n";

    // defining evaluation ops
    std::map<std::string, EvalMetrics::Op> eval_ops = {{"hpwl", op_collections.hpwl_op}};
    EvalMetrics::OverflowOp eval_overflow = [this](const torch::Tensor& p) { return model->combined_density_overflow(p); };
    // movable_area_for_metrics: overflow_reference_mode "initial" keeps the
    // GP-entry area; "ordinary" uses the published cooptimization area,
    // including virtual buffers, while PlaceDB retains physical area only.
    auto movable_area = [&]() {
      if (init->overflow_reference_mode == "initial") return init->overflow_reference_area;
      return inflation_s5b1 ? inflation_s5b1->movable_area_for_metrics() : db.total_movable_node_area;
    };

    auto initialize_learning_rate = [&](const torch::Tensor& p) {
      struct LShapeLrProbeGuard {
        PlaceObj* m;
        std::optional<int64_t> saved;
        explicit LShapeLrProbeGuard(PlaceObj* model_ptr) : m(model_ptr), saved(model_ptr->l_shape_outer_iteration) {
          m->set_l_shape_outer_iteration(std::nullopt);
        }
        ~LShapeLrProbeGuard() { m->set_l_shape_outer_iteration(saved); }
      } l_shape_probe_guard(model.get());
      if (flows::should_use_live_timing_loss(cfg, diff_tdp_step_status)) {
        torch::NoGradGuard no_grad;
        refresh_live_timing_topology(cfg, placedb, p);
      }
      auto placement_lr = model->estimate_initial_learning_rate(p, global_place_params.learning_rate);
      const double estimated = placement_lr.item<double>();
      if (max_step_size) placement_lr = placement_lr.clamp_max(*max_step_size);
      std::clog << "initial placement learning rate estimated=" << estimated
                << " effective=" << placement_lr.item<double>() << "\n";
      optimizer.lr_tensor = placement_lr.detach();
    };

    if ((iteration == 0 || (macro_place_flag && cur_stage == 1)) && !is_midplace_restart_stage) {
      // _should_apply_gp_noise
      if (iteration == 0 && cfg.gp.gp_noise_ratio > 0.0 && !size_only) {
        std::clog << "add " << cfg.gp.gp_noise_ratio * 100 << "% noise\n";
        op_collections.noise_op(pos, cfg.gp.gp_noise_ratio);
      }
      initialize_learning_rate(pos);
      activate_size_only_frozen_topology(cfg, placedb);
    }
    // the state must be saved after setting learning rate
    const auto initial_state = optimizer.state_dict();
    const auto initial_adam_state = sizing_optimizer ? snapshot_adam_sizing_state(*sizing_optimizer, sizing_parameters)
                                                      : AdamSizingState{};
    // torch optimizers evaluate the objective once before the loop
    if (zero_step_adam) {
      if (flows::should_use_live_timing_loss(cfg, diff_tdp_step_status)) {
        torch::NoGradGuard no_grad;
        refresh_live_timing_topology(cfg, placedb, pos);
      }
      model->obj_and_grad_fn(pos);
    }

    const bool guard_local_clump = !cfg.gp.coarse_gp_only_flag && cfg.gp.legalize_flag;
    int io_pin_assign_passes = 0;
    const bool allow_io_pin_assign = !is_midplace_restart_stage && !size_only
                                     && (cur_stage + 1 == stages.size())
                                     && placedb.num_terminal_NIs >= 4;
    // preparation for self-adaptive divergence check (declared before one_descent_step
    // so mid-GP objective discontinuities such as IO pin assignment can reset history)
    std::vector<double> overflow_list = {1};
    std::vector<std::array<double, 2>> divergence_list;
    int64_t last_lgamma_discontinuity_step = -1;
    int64_t early_rescue_discontinuity_refreshes = 0;
    const int64_t min_restart_settle_iters =
        (is_midplace_restart_stage && !cfg.gp.coarse_gp_only_flag && cfg.timing.with_sta) ? 25 : 0;
    const int64_t stage_start_iteration = iteration;
    auto restart_settled = [&]() {
      return min_restart_settle_iters <= 0 || (iteration - stage_start_iteration) >= min_restart_settle_iters;
    };
    auto clump_settled = [&](const EvalMetrics& m) {
      if (!guard_local_clump) return true;
      if (!m.max_density.defined() || m.max_density.numel() == 0) return true;
      const double md = m.max_density[-1].item<double>();
      const double ov = m.overflow[-1].item<double>();
      return !std::isfinite(md) || md <= 4.0 || ov <= 0.60 * stop_overflow;
    };

    auto Lgamma_stop_criterion = [&](int64_t Lgamma_step, const LgammaMetrics& metrics) {
      torch::NoGradGuard no_grad;
      if (metrics.size() > 1) {
        const auto& cur = *metrics.back().back().back();
        const auto& prev = *metrics[metrics.size() - 2].back().back();
        if (Lgamma_step > 100 && restart_settled()
            && (((cur.overflow[-1] < stop_overflow).item<bool>() && (cur.hpwl > prev.hpwl).item<bool>()
                 && clump_settled(cur))
                || (cur.max_density[-1] < target_density_param).item<bool>())) {
          return true;
        }
      }
      // a heuristic to detect divergence and stop early
      constexpr std::size_t kLgammaDivergenceLookback = 50;
      if (metrics.size() > kLgammaDivergenceLookback && best_metric) {
        const auto& cur = *metrics.back().back().back();
        const auto& prev = *metrics[metrics.size() - kLgammaDivergenceLookback].back().back();
        if (should_stop_lgamma_divergence(
                metrics.size(), kLgammaDivergenceLookback, Lgamma_step, last_lgamma_discontinuity_step,
                cur.overflow[-1].item<double>(), prev.overflow[-1].item<double>(),
                cur.hpwl.item<double>(), best_metric->hpwl.item<double>())) {
          return true;
        }
      }
      return false;
    };

    auto Llambda_stop_criterion = [&](const LlambdaMetrics& metrics) {
      torch::NoGradGuard no_grad;
      if (metrics.size() > 1 && restart_settled()) {
        const auto& cur = *metrics.back().back();
        const auto& prev = *metrics[metrics.size() - 2].back();
        if (((cur.overflow[-1] < stop_overflow).item<bool>() && (cur.hpwl > prev.hpwl).item<bool>()
             && clump_settled(cur))
            || (cur.max_density[-1] < 1.0).item<bool>()) {
          return true;
        }
      }
      return false;
    };

    // use a moving average window for stopping criteria
    const int64_t moving_avg_window = std::max<int64_t>(std::min<int64_t>(model->Lsub_iteration / 2, 3), 1);
    auto Lsub_stop_criterion = [&](const LsubMetrics& metrics) {
      torch::NoGradGuard no_grad;
      if (static_cast<int64_t>(metrics.size()) >= moving_avg_window * 2) {
        // cur_avg_obj starts as the Python int 0
        torch::Tensor cur_avg_obj = torch::zeros({}, torch::kLong);
        torch::Tensor prev_avg_obj = torch::zeros({}, torch::kLong);
        for (int64_t i = 0; i < moving_avg_window; ++i) {
          cur_avg_obj = cur_avg_obj + metrics[metrics.size() - 1 - i]->objective;
          prev_avg_obj = prev_avg_obj + metrics[metrics.size() - 1 - moving_avg_window - i]->objective;
        }
        cur_avg_obj = cur_avg_obj / moving_avg_window;
        prev_avg_obj = prev_avg_obj / moving_avg_window;
        const double threshold = 0.999;
        if ((cur_avg_obj >= prev_avg_obj * threshold).item<bool>()) return true;
      }
      return false;
    };

    auto one_descent_step = [&](int64_t Lgamma_step, int64_t Llambda_step, int64_t Lsub_step, int64_t it,
                                LsubMetrics& metrics) {
      auto cur_metric = std::make_shared<EvalMetrics>(it, std::array<int64_t, 3>{Lgamma_step, Llambda_step, Lsub_step});
      cur_metric->gamma = model->gamma.detach();
      cur_metric->density_weight = model->density_weight.detach();
      metrics.push_back(cur_metric);
      // _augment_metric_observability runs before this step's timing graph;
      // the electrical totals therefore describe the preceding evaluation.
      if (last_timing_metrics) {
        cur_metric->timing.wns = last_timing_metrics->wns;
        cur_metric->timing.tns = last_timing_metrics->tns;
        cur_metric->timing.timing_objective = last_timing_metrics->ws;
      }
      if (op_collections.timing_propagation_op) {
        const auto& timing = *op_collections.timing_propagation_op;
        cur_metric->timing.slew_violation = timing.last_total_slew_violation;
        cur_metric->timing.cap_violation = timing.last_total_cap_violation;
        cur_metric->timing.leakage = timing.last_total_leakage;
      }
      // move any out-of-bound cell back to placement region
      (*op_collections.move_boundary_op)(pos);
      if (torch::eq(model->density_weight.mean(), 0.0).item<bool>()) {
        if (is_midplace_restart_stage && restart_schedule && restart_schedule->use_restart_density_weight) {
          model->initialize_restart_density_weight();
        } else {
          model->initialize_density_weight();
        }
        const double dw_init_val = model->density_weight.detach().mean().item<double>();
        const double dw_init_scale = cfg.gp.density_weight;
        if (!model->l_shape_init_force_balance_dw && std::isfinite(dw_init_val) && dw_init_val > 0.0
            && std::isfinite(dw_init_scale) && dw_init_scale > 0.0) {
          model->l_shape_init_force_balance_dw = dw_init_val / dw_init_scale;
        }
        std::clog << "density_weight = " << model->density_weight.item<double>() << "\n";
      }
      model->set_l_shape_outer_iteration(it);
      optimizer.zero_grad();
      if (sizing_optimizer) sizing_optimizer->zero_grad(false);
      {
        ECC_PLACEOPT_PROFILE_SCOPE("gp.eval_metrics");
        cur_metric->evaluate(eval_ops, eval_overflow, pos, movable_area());
      }
      if (midplace_repair) {
        midplace_repair->observe_initial(
            *cur_metric, flows::PlacementCursor{static_cast<int64_t>(cur_stage), Lgamma_step, Llambda_step, Lsub_step, it});
      }
      model->overflow = cur_metric->overflow.detach().clone();
      if (allow_io_pin_assign && io_pin_assign_passes < 3 && cur_metric->overflow.defined()
          && cur_metric->overflow.numel() > 0) {
        const double cur_ov_val = cur_metric->overflow[-1].item<double>();
        const bool fire_pass1 = (io_pin_assign_passes == 0 && cur_ov_val <= 0.60);
        const bool fire_pass2 = (io_pin_assign_passes == 1 && cur_ov_val <= 0.35);
        const bool fire_pass3 = (io_pin_assign_passes == 2 && cur_ov_val <= 0.17);
        if (fire_pass1 || fire_pass2 || fire_pass3) {
          ++io_pin_assign_passes;
          torch::Tensor live_slack;
          if (op_collections.timing_propagation_op) {
            const auto& tp = *op_collections.timing_propagation_op;
            if (tp.pin_slack.defined() && tp.pin_slack.numel() > 0) live_slack = tp.pin_slack;
            else if (tp.pin_slack_live_snapshot.defined() && tp.pin_slack_live_snapshot.numel() > 0) {
              live_slack = tp.pin_slack_live_snapshot;
            }
          }
          if (ops::assign_placed_io_pins(cfg, placedb, pos, io_pin_assign_passes, live_slack)) {
            gpugr_parser_cache.reset();
            model->refresh_after_geometry_change();
            model->l_shape_last_topo_refresh_iter = -1000000;
            {
              torch::NoGradGuard no_grad;
              const int64_t n_nodes = placedb.num_nodes();
              const int64_t n_mov = placedb.num_movable_nodes();
              if (optimizer.u_k.defined()) optimizer.u_k.copy_(pos.detach());
              if (optimizer.v_kp1.defined()) optimizer.v_kp1.copy_(pos.detach());
              if (optimizer.v_k_1.defined() && n_mov < n_nodes && optimizer.v_k_1.numel() >= 2 * n_nodes) {
                optimizer.v_k_1.detach().slice(0, n_mov, n_nodes).copy_(pos.detach().slice(0, n_mov, n_nodes));
                optimizer.v_k_1.detach().slice(0, n_nodes + n_mov, 2 * n_nodes)
                    .copy_(pos.detach().slice(0, n_nodes + n_mov, 2 * n_nodes));
              }
              if (optimizer.a_k.defined()) optimizer.a_k.fill_(1.0);
            }
            if (!sizing_optimizer) optimizer.refresh_objective_state("io_pin_assign");
            // IO pin assignment discontinuously changes the wirelength objective landscape.
            // Reset best-metric snapshot and rolling divergence/plateau history so rapid
            // post-assignment convergence is not misclassified as divergence against pre-move history.
            best_metric.reset();
            best_pos = torch::Tensor();
            divergence_list.clear();
            overflow_list.clear();
            last_lgamma_discontinuity_step = Lgamma_step;
            cur_metric->evaluate(eval_ops, eval_overflow, pos, movable_area());
            model->overflow = cur_metric->overflow.detach().clone();
          }
        }
      }
      const int64_t infla_done_now = model_inflation_state ? model_inflation_state->num_area_adjust : 0;
      if (l_shape) {
        bool l_shape_refreshed = false;
        {
          ECC_PLACEOPT_PROFILE_SCOPE("gp.l_shape_update");
          l_shape_refreshed = flows::update_l_shape_iteration(l_shape_context, cfg, placedb, *model, pos, it, *cur_metric,
                                                              infla_done_now);
        }
        if (l_shape_refreshed) {
          // publish_topology(topo.newx, topo.newy, update_kind="routing_feedback")
          ECC_PLACEOPT_PROFILE_SCOPE("gp.l_shape_publish_timing_topo");
          auto& topo = *op_collections.steiner_topo_op;
          flows::TimingTopologyContext topology{*data_collections, op_collections, placedb, cfg, false, {}};
          flows::publish_live_timing_topology(topology, topo.newx, topo.newy, "routing_feedback");
        }
      }
      const auto star_generation = model->star_tdp ? model->star_tdp->generation() : 0;
      const bool star_was_active = model->star_tdp && model->star_tdp->active();
      {
        ECC_PLACEOPT_PROFILE_SCOPE("gp.timing_before_obj");
        update_timing_before_objective(cfg, placedb, it);
      }
      if (model->star_tdp) {
        ECC_PLACEOPT_PROFILE_SCOPE("gp.star_begin_step");
        const double alpha = optimizer.alpha_k.defined() ? optimizer.alpha_k.item<double>()
            : (optimizer.lr_tensor.defined() ? optimizer.lr_tensor.item<double>() : optimizer.lr_value.value_or(1.));
        model->begin_star_step(pos, std::isfinite(alpha) && alpha > 0. ? alpha : 1., it);
        if (cfg.timing.star.refresh_nesterov_state && (star_generation != model->star_tdp->generation()
            || star_was_active != model->star_tdp->active())) {
          optimizer.refresh_objective_state("star_snapshot");
        }
      }

      // plot placement
      // int(getattr(params, "plot_interval", 30) or 30)
      const int64_t plot_interval = cfg.gp.plot_interval != 0 ? cfg.gp.plot_interval : 30;
      const bool should_plot_interval = plot_interval > 0 && it % plot_interval == 0;
      if (cfg.gp.plot_flag && (should_plot_interval || it == 999)) plot(cfg, it, pos);

      std::optional<TimingMetricSnapshot> adam_step_timing_snapshot;
      flows::ContinuousSizingState evaluated_sizing_state;
      if (sizing_optimizer) {
        // Adam has no Nesterov closure: evaluate the same objective once,
        // retain its scalar for EvalMetrics, then let torch::optim::Adam
        // update the sizing/VT tensors.  Position remains detached in the
        // size-only objective, matching Python's parameter-group contract.
        auto [objective, ignored_position_gradient] = model->obj_and_grad_fn(pos);
        (void)ignored_position_gradient;
        cur_metric->objective = objective.detach().clone();
        auto& sizing_data = model->data_collections();
        if (sizing_data.sizing_parameterization == SizingParameterization::RealSize
            && sizing_data.sizing.continuous_size_trainable_mask.defined()) {
          auto size_parameter = sizing_data.get_continuous_size_parameter();
          if (size_parameter.defined() && size_parameter.grad().defined()) {
            const auto trainable = sizing_data.sizing.continuous_size_trainable_mask.to(torch::kBool);
            size_parameter.mutable_grad().masked_fill_(~trainable, 0.0);
          }
        }
        adam_step_timing_snapshot = model->timing_metric_snapshot();
        if (model->wns.defined()) cur_metric->timing.wns = model->wns.detach().item<double>();
        if (model->tns.defined()) cur_metric->timing.tns = model->tns.detach().item<double>();
        if (model->ws.defined()) cur_metric->timing.timing_objective = model->ws.detach().item<double>();
        if (best_sizing.enabled()) evaluated_sizing_state = sizing_state().snapshot();
        sizing_optimizer->step();
      } else {
        ECC_PLACEOPT_PROFILE_SCOPE("gp.optimizer_step");
        optimizer.step();
      }
      if (model->star_tdp) model->end_star_step(optimizer.u_k, optimizer.v_k);
      project_real_size_after_optimizer_step(cfg);

      update_timing_after_optimizer(cfg, placedb, it, *cur_metric);
      // Python's non-Nesterov metric records the objective evaluation that
      // supplied the gradient, before the parameter update.  Preserve that
      // snapshot for the size-only Adam group; Nesterov retains its existing
      // post-closure behavior.
      cur_metric->timing.update(adam_step_timing_snapshot ? *adam_step_timing_snapshot
                                                           : model->timing_metric_snapshot());
      if (best_sizing.enabled()) {
        std::optional<double> loss;
        if (cur_metric->timing.wns && cur_metric->timing.tns) {
          loss = -(0.01 * *cur_metric->timing.wns + 0.0001 * *cur_metric->timing.tns);
          if (model->hold_objective && model->hold_objective->active()) {
            loss = model->last_timing_objective_terms.total_loss_value();
          }
        } else if (!(cfg.timing.with_sta && cfg.timing.differentiable_timing_obj)
                   && cur_metric->objective.defined()) {
          loss = cur_metric->objective.item<double>();
        }
        best_sizing.observe(loss, it, std::move(evaluated_sizing_state));
      }

      // Nesterov has already computed the objective of the next step.  Adam
      // records the objective evaluated immediately before its update above.
      if (optimizer.obj_k_1.defined()) cur_metric->objective = optimizer.obj_k_1.detach().clone();
      routability_controller.after_iteration();
      // The public hook exposes Nesterov's placement state.  Size-only Adam
      // has a different parameter group and is intentionally omitted until a
      // sizing-aware dump contract is added.
      if (iteration_hook && !sizing_optimizer) iteration_hook(*cur_metric, pos, optimizer);
      std::clog << cur_metric->str() << "\n";
      if (!best_metric || (best_metric->overflow[-1] > cur_metric->overflow[-1]).item<bool>()) {
        best_metric = cur_metric;
        if (!best_pos.defined() || best_pos.numel() != pos.numel()) {
          best_pos = pos.detach().clone();
        } else {
          best_pos.copy_(pos.detach());
        }
      }
      return cur_metric;
    };

    auto check_plateau = [](const std::vector<double>& x, std::size_t window, double threshold) {
      if (x.size() < window) return false;
      std::vector<double> tail(x.end() - window, x.end());
      const auto [mn, mx] = std::minmax_element(tail.begin(), tail.end());
      return (*mx - *mn) / np_mean(tail) < threshold;
    };

    auto check_divergence = [&](const std::vector<std::array<double, 2>>& x, std::size_t window, double threshold) {
      if (!best_metric) return false;
      const double best_hpwl = best_metric->hpwl.item<double>();
      const double best_overflow = best_metric->overflow.item<double>();
      const auto reason = detect_gp_divergence(x, window, threshold, best_hpwl, best_overflow, stop_overflow, routability);
      switch (reason) {
        case GpDivergenceReason::kOverflowIncrease:
          std::clog << "WARNING: Divergence detected: overflow increases too much than best overflow\n";
          return true;
        case GpDivergenceReason::kOverflowPlateau:
          std::clog << "WARNING: Divergence detected: overflow plateau\n";
          return true;
        case GpDivergenceReason::kOverflowFluctuate:
          std::clog << "WARNING: Divergence detected: overflow fluctuate too frequently\n";
          return true;
        case GpDivergenceReason::kNone:
          return false;
      }
      return false;
    };

    auto entropy_injection = [&](double shrink_factor, double noise_intensity) {
      torch::NoGradGuard no_grad;
      auto p = pos.detach();
      auto xc = p.slice(0, 0, num_movable).mean();
      auto yc = p.slice(0, num_nodes, num_nodes + num_movable).mean();
      const int64_t num_fixed = num_nodes - num_movable - num_filler;
      auto fixed_pos_x = p.slice(0, num_movable, num_movable + num_fixed).clone();
      auto fixed_pos_y = p.slice(0, num_nodes + num_movable, num_nodes + num_movable + num_fixed).clone();
      if (shrink_factor != 1) {
        p.slice(0, 0, num_nodes).copy_((p.slice(0, 0, num_nodes) - xc) * shrink_factor + xc);
        p.slice(0, num_nodes).copy_((p.slice(0, num_nodes) - yc) * shrink_factor + yc);
      }
      if (noise_intensity > 0.01) p.add_(noise_intensity * torch::randn({num_nodes * 2}, p.options()));
      p.slice(0, num_movable, num_movable + num_fixed).copy_(fixed_pos_x);
      p.slice(0, num_nodes + num_movable, num_nodes + num_movable + num_fixed).copy_(fixed_pos_y);
    };

    // routability: the ordinary inflation rounds of this stage
    rt::AreaAdjustFlags adjust_flags{true, cfg.routability.fast_egr_area_adjust_flag
                                               || cfg.routability.adjust_gpugr_area_flag
                                               || cfg.routability.adjust_nctugr_area_flag
                                               || cfg.routability.adjust_rudy_area_flag,
                                     cfg.routability.adjust_pin_area_flag};
    int64_t num_area_adjust = active_schedule && active_schedule->inflation_rounds.count(static_cast<int64_t>(cur_stage))
                                  ? active_schedule->inflation_rounds.at(static_cast<int64_t>(cur_stage))
                                  : 0;
    const int64_t max_area_adjust_rounds = rt::get_inflation_round_limit(cfg);
    if (model_inflation_state) model_inflation_state->num_area_adjust = num_area_adjust;

    model->enable_l_shape_routability = false;
    if (l_shape) flows::reset_l_shape_policy(cfg, *model);

    int64_t Llambda_flat_iteration = 0;
    this->llambda_flat_iteration = 0;
    if (is_midplace_restart_stage) {
      auto restart_metric = std::make_shared<EvalMetrics>(iteration);
      restart_metric->evaluate(eval_ops, eval_overflow, pos, movable_area());
      model->overflow = restart_metric->overflow.detach().clone();
      restart_schedule->restore_model_state(*this, *model, cfg);
      if (l_shape) {
        const bool pause_on_inflation_restart =
            restart_schedule->use_restart_density_weight && !cfg.l_shape.l_shape_keep_during_inflation;
        if (restart_schedule->use_l_shape_routability && !pause_on_inflation_restart) {
          model->enable_l_shape_routability = true;
          model->use_l_shape_routability = false;
          if (flows::update_l_shape_iteration(l_shape_context, cfg, placedb, *model, pos, iteration, *restart_metric)) {
            auto& topo = *op_collections.steiner_topo_op;
            flows::TimingTopologyContext topology{*data_collections, op_collections, placedb, cfg, false, {}};
            flows::publish_live_timing_topology(topology, topo.newx, topo.newy, "routing_feedback");
          }
        }
        restart_schedule->restore_l_shape_state(*model, cfg);
        if (restart_schedule->use_l_shape_routability && pause_on_inflation_restart) {
          flows::disable_l_shape_for_inflation(cfg, *model, num_area_adjust, /*force=*/true);
        }
      }
      model->refresh_after_geometry_change();
      if (restart_schedule->use_restart_density_weight) {
        model->initialize_restart_density_weight();
        if (restart_schedule->density_weight_before_window &&
            std::isfinite(*restart_schedule->density_weight_before_window) &&
            *restart_schedule->density_weight_before_window > 0.0) {
          const double w_reinit = model->density_weight.detach().to(torch::kCPU).mean().item<double>();
          const double base_floor_frac = restart_schedule->area_adjusted_at_window ? 0.25 : 0.20;
          const double cur_ov = (restart_metric->overflow.defined() && restart_metric->overflow.numel() > 0)
                                    ? restart_metric->overflow.detach().to(torch::kCPU).max().item<double>()
                                    : 0.25;
          // Continuously relax the restart density floor as live overflow shrinks below 0.25
          // so post-W1 restarts with already-spread cells do not slam density weight 5-7x above
          // re-initialized balance and overpower timing pull.
          const double ov_scale = std::clamp(cur_ov / 0.25, 0.15, 1.0);
          const double w_floor = (base_floor_frac * ov_scale) * (*restart_schedule->density_weight_before_window);
          if (std::isfinite(w_reinit) && w_reinit < w_floor) {
            torch::NoGradGuard no_grad;
            model->density_weight.fill_(w_floor);
            std::clog << "[S5B1-Restart] floored density_weight " << w_reinit << " -> " << w_floor
                      << " (prev=" << *restart_schedule->density_weight_before_window
                      << ", ov=" << cur_ov << ", ov_scale=" << ov_scale
                      << ", area_adjusted=" << (restart_schedule->area_adjusted_at_window ? 1 : 0)
                      << ")\n";
          }
        }
      }
      if (cfg.timing.timing_grad_balance_reset_on_restart) {
        model->reset_timing_grad_balance("inflation_restart");
        timing_grad_balance_state.reset();
      }
      model->reset_l_shape_weight_state();
      if (sizing_optimizer) {
        restore_adam_sizing_state(*sizing_optimizer, initial_adam_state, sizing_parameters);
      } else {
        optimizer.load_state_dict(initial_state);
      }
      initialize_learning_rate(pos);
      activate_size_only_frozen_topology(cfg, placedb);
      if (restart_sub_iteration) {
        model->Lsub_iteration = *restart_sub_iteration;
      }
      if (restart_schedule->trigger_lgamma_step && restart_schedule->trigger_overflow.defined()) {
        op_collections.update_gamma_op(*restart_schedule->trigger_lgamma_step,
                                       restart_schedule->trigger_overflow);
      }
      Llambda_flat_iteration = restart_schedule->llambda_flat_iteration;
      this->llambda_flat_iteration = Llambda_flat_iteration;
    }

    const int64_t min_perturb_interval = 50;
    int stop_placement = 0;
    int64_t last_perturb_iter = -min_perturb_interval;
    bool full_placement_budget = midplace_repair && midplace_repair->needs_bounded_steps();

    for (int64_t Lgamma_step = resume_cursor ? resume_cursor->start(static_cast<int64_t>(cur_stage)) : 0;
         Lgamma_step < model->Lgamma_iteration; ++Lgamma_step) {
      all_metrics.emplace_back();
      auto& Llambda_metrics = all_metrics.back();
      bool inflation_applied_this_gamma = false;
      for (int64_t Llambda_step = resume_cursor ? resume_cursor->start(static_cast<int64_t>(cur_stage), Lgamma_step) : 0;
           Llambda_step < model->Llambda_density_weight_iteration; ++Llambda_step) {
        Llambda_metrics.emplace_back();
        auto& Lsub_metrics = Llambda_metrics.back();
        for (int64_t Lsub_step =
                 resume_cursor ? resume_cursor->start(static_cast<int64_t>(cur_stage), Lgamma_step, Llambda_step) : 0;
             Lsub_step < model->Lsub_iteration; ++Lsub_step) {
          if (cancel_requested_fn && cancel_requested_fn()) {
            std::clog << "[ecc-placeopt] GP cancelled by signal at iter=" << iteration << '\n';
            gp_cancelled = true;
            active_routability_controller = nullptr;
            // Leave all nested loops before legalization or database write-back.
            return exit_with_outcome(flows::GpRunOutcome::kBoundedStop);
          }
          // divergence threshold should decrease as overflow decreases
          const bool can_check_div = !overflow_list.empty();
          bool div_flag = can_check_div && check_divergence(divergence_list, 50, overflow_list.back());
          // currently do not check divergence in timing-driven placement
          if (cfg.timing.with_sta) div_flag = false;
          if (can_check_div && stop_overflow * 1.1 < overflow_list.back() && overflow_list.back() < stop_overflow * 4 && div_flag) {
            if (rollback_pos_to_best_snapshot(pos, best_pos)) {
              if (best_metric) Lsub_metrics.push_back(best_metric);
              std::clog << "ERROR: possible DIVERGENCE detected, roll back to the best position recorded\n";
            } else {
              std::clog << "ERROR: possible DIVERGENCE detected, stopping placement without valid best snapshot\n";
            }
            stop_placement = 1;
            break;
          }

          MetricPtr cur_metric;
          const auto step_t0 = std::chrono::steady_clock::now();
          try {
            cur_metric = one_descent_step(Lgamma_step, Llambda_step, Lsub_step, iteration, Lsub_metrics);
          } catch (const c10::Error& e) {
            if (e.msg().find("Gradient contains NaN") == std::string::npos) throw;
            unsupported("recovery from a NaN gradient");
          }
          if (metric_has_nonfinite_value(*cur_metric)) unsupported("recovery from a non-finite metric");
          const double step_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
          if (midplace_repair) {
            const auto step_outcome = midplace_repair->after_step(
                *this, *model, *cur_metric,
                flows::PlacementCursor{static_cast<int64_t>(cur_stage), Lgamma_step, Llambda_step, Lsub_step, iteration},
                step_ms);
            if (step_outcome != flows::GpRunOutcome::kCompleted) return exit_with_outcome(step_outcome);
            full_placement_budget = full_placement_budget || midplace_repair->needs_bounded_steps();
          }

          overflow_list.push_back(Llambda_metrics.back().back()->overflow.item<double>());
          divergence_list.push_back(
              {Llambda_metrics.back().back()->hpwl.item<double>(), Llambda_metrics.back().back()->overflow.item<double>()});

          // quadratic penalty and entropy injection
          if (iteration - last_perturb_iter > min_perturb_interval && check_plateau(overflow_list, 15, 0.001)) {
            if (overflow_list.back() > 0.9) {  // stuck at high overflow
              const double stuck_overflow = overflow_list.back();
              model->quad_penalty = true;
              model->density_factor *= 2;
              std::clog << "Stuck at early stage. Turn on quadratic penalty with double density factor to "
                           "accelerate convergence\n";
              // stuck at very high overflow
              if (stuck_overflow > 0.95) {
                const double noise_intensity =
                    std::min(std::max(40 + (120 - 40) * (stuck_overflow - 0.95) * 10, 40.0), 90.0);
                entropy_injection(0.996, noise_intensity);
                std::clog << "Stuck at very early stage. Turn on entropy injection with noise intensity = "
                          << noise_intensity << " to help convergence\n";
              }
              (*op_collections.move_boundary_op)(pos);
              if (!sizing_optimizer) {
                optimizer.rebase_objective_state("entropy_injection");
                initialize_learning_rate(pos);
              }
              if (record_early_rescue_lgamma_discontinuity(
                      Lgamma_step, last_lgamma_discontinuity_step, early_rescue_discontinuity_refreshes)) {
                best_metric.reset();
                best_pos = torch::Tensor();
                divergence_list.clear();
              }
              overflow_list.assign({stuck_overflow});
              last_perturb_iter = iteration;
            }
          }

          iteration += 1;
          // stopping criteria
          if (!(midplace_repair && midplace_repair->needs_bounded_steps()) && Lsub_stop_criterion(Lsub_metrics)) break;
        }
        if (stop_placement == 1) break;
        Llambda_flat_iteration += 1;
        this->llambda_flat_iteration = Llambda_flat_iteration;

        // update density weight
        if (Llambda_flat_iteration > 1) {
          const EvalMetrics* prev_metric = nullptr;
          if (Llambda_metrics.size() > 1) {
            prev_metric = Llambda_metrics[Llambda_metrics.size() - 2].back().get();
          } else if (all_metrics.size() > 1) {
            prev_metric = all_metrics[all_metrics.size() - 2].back().back().get();
          } else if (active_schedule && active_schedule->last_llambda_metric) {
            prev_metric = active_schedule->last_llambda_metric.get();
          }
          if (prev_metric) {
            op_collections.update_density_weight_op(*Llambda_metrics.back().back(), *prev_metric, Llambda_flat_iteration);
          }
        }
        // should_defer_stop_for_legacy_inflation is false without
        // legalize_before_each_inflation_flag
        if (!full_placement_budget && Llambda_stop_criterion(Llambda_metrics)) break;
        if (stop_placement == 1) break;

        // for routability optimization
        if (routability) {
          const double trigger_overflow = Llambda_metrics.back().back()->overflow.item<double>();
          bool trigger_enhanced = false, trigger_legacy = false;
          if (cfg.routability.inflation_auto_activation_flag) {
            const bool min_interval_ok =
                !routability_controller.last_inflation_step()
                || (routability_controller.gp_steps() - *routability_controller.last_inflation_step()
                    >= routability_controller.inflation_min_interval);
            if (min_interval_ok) {
              std::optional<double> cur_md;
              const auto& md_t = Llambda_metrics.back().back()->max_density;
              if (md_t.defined() && md_t.numel() > 0) cur_md = md_t.view({-1})[-1].item<double>();
              auto decision = flows::should_auto_trigger_inflation(
                  cfg, *model, num_area_adjust, trigger_overflow, cur_md, iteration);
              trigger_enhanced = rt::is_enhanced_inflation_enabled(cfg) && decision.trigger;
              trigger_legacy = !trigger_enhanced && num_area_adjust < max_area_adjust_rounds && decision.trigger;
              if (trigger_enhanced || trigger_legacy) {
                std::clog << "[Inflation AutoAct] Triggered round " << num_area_adjust << " at iter " << iteration
                          << ": overflow=" << trigger_overflow << ", ov_drop_W=" << decision.ov_drop
                          << ", dt_diff=" << decision.dt_diff << ", reason=" << decision.reason << "\n";
              }
            }
          } else {
            std::tie(trigger_enhanced, trigger_legacy) =
                routability_controller.inflation_triggers(cfg, num_area_adjust, max_area_adjust_rounds, trigger_overflow);
          }
          if ((trigger_enhanced || trigger_legacy) && midplace_repair &&
              midplace_repair->should_stop_tail_inflation()) {
            num_area_adjust = max_area_adjust_rounds;
            if (model_inflation_state) model_inflation_state->num_area_adjust = num_area_adjust;
            std::clog << "Terminate routability inflation after round " << num_area_adjust
                      << " because S5B1 ConeOpt windows completed with low ExactEgr overflow="
                      << *midplace_repair->cone_opt_last_exact_egr_overflow << "\n";
            trigger_enhanced = false;
            trigger_legacy = false;
          }
          if ((trigger_enhanced || trigger_legacy) && midplace_repair &&
              midplace_repair->s5b1_cone_opt_waiting_cooldown(iteration - 1) &&
              midplace_repair->cone_opt_last_exact_egr_overflow.has_value()) {
            const double thresh = std::max(
                50.0, 0.005 * static_cast<double>(std::max<int64_t>(0, midplace_repair->cone_opt_last_exact_egr_nets)));
            if (*midplace_repair->cone_opt_last_exact_egr_overflow <= thresh) {
              trigger_enhanced = false;
              trigger_legacy = false;
            }
          }
          if (trigger_enhanced || trigger_legacy) {
            const bool repair_first_window = midplace_repair && num_area_adjust == 0
                && midplace_repair->defers_to_first_inflation_window(*this);
            const flows::PlacementCursor inf_cursor{
                static_cast<int64_t>(cur_stage), Lgamma_step, model->Llambda_density_weight_iteration - 1,
                model->Lsub_iteration - 1, iteration - 1};
            if (repair_first_window && !midplace_repair->config.resume_s5b1) {
              const auto inf_outcome = midplace_repair->replace_first_inflation_window(
                  *this, *model, Llambda_metrics.back().back(), inf_cursor);
              if (inf_outcome != flows::GpRunOutcome::kCompleted) return exit_with_outcome(inf_outcome);
              routability_controller.record_inflation();
              inflation_applied_this_gamma = true;
              num_area_adjust += 1;
              if (model_inflation_state) model_inflation_state->num_area_adjust = num_area_adjust;
              model->refresh_after_geometry_change();
              model->initialize_restart_density_weight();
              if (cfg.timing.timing_grad_balance_reset_on_restart) {
                model->reset_timing_grad_balance("inflation_restart");
                timing_grad_balance_state.reset();
              }
              // Disable or reset L-shape BEFORE initialize_learning_rate(pos) so
              // the restarted Nesterov LR matches the post-window objective.
              model->reset_l_shape_weight_state();
              if (model->use_l_shape_routability && !cfg.l_shape.l_shape_keep_during_inflation) {
                flows::disable_l_shape_for_inflation(cfg, *model, num_area_adjust);
              }
              if (sizing_optimizer) {
                restore_adam_sizing_state(*sizing_optimizer, initial_adam_state, sizing_parameters);
              } else {
                optimizer.load_state_dict(initial_state);
              }
              initialize_learning_rate(pos);
              model->Lsub_iteration = model->routability_Lsub_iteration;
              best_metric.reset();
              best_pos = torch::Tensor();
              last_lgamma_discontinuity_step = Lgamma_step;
              break;
            }
            if (cooptimization && !repair_first_window) {
              cooptimization->before_inflation(*model, pos, iteration, static_cast<int64_t>(cur_stage));
              best_pos = torch::Tensor();
              best_metric.reset();
            }
            const auto round_flags = rt::RoutabilityController::area_adjust_flags(cfg, trigger_enhanced, adjust_flags);
            std::ostringstream content;
            content << "routability optimization round " << num_area_adjust << ": adjust area flags = ("
                    << round_flags.adjust_area_flag << ", " << round_flags.adjust_route_area_flag << ", "
                    << round_flags.adjust_pin_area_flag << ")";
            std::string route_map_source = "none";
            if (round_flags.adjust_route_area_flag) {
              route_map_source = rt::RoutabilityController::resolve_route_map_source(cfg);
            }
            if (model_inflation_state) {
              rt::maybe_capture_model_density_state(model_inflation_state, model_density);
              rt::begin_inflation_round(*model_inflation_state, d, placedb, pos, num_area_adjust, static_cast<int64_t>(cur_stage),
                                        iteration, trigger_overflow, route_map_source, round_flags.adjust_area_flag,
                                        round_flags.adjust_route_area_flag, round_flags.adjust_pin_area_flag,
                                        "legacy_area_adjust");
            }
            torch::Tensor route_utilization_map, pin_utilization_map;
            std::map<std::string, double> gpugr_metrics;
            if (round_flags.adjust_route_area_flag) {
              if (route_map_source != "gpugr" && route_map_source != "fast_egr") {
                unsupported("route map source " + route_map_source);
              }
              const bool grid_changed = (route_map_source == "fast_egr")
                                            ? ops::sync_route_grid_for_fast_egr(cfg, placedb)
                                            : ops::sync_route_grid_to_autodmp(cfg, placedb);
              if (grid_changed) {
                model->refresh_routability_operators();
                std::clog << "Rebuilt pin_utilization_map_op and adjust_node_area_op for the " << route_map_source
                          << " routing grid.\n";
              }
              route_utilization_map = model->gpugr_congestion_map_op->forward(pos);
              gpugr_metrics = model->gpugr_congestion_map_op->last_metrics;
            }
            if (round_flags.adjust_pin_area_flag) unsupported("pin utilization area adjustment");
            // prepare_low_util_inflation: the low-utilization budget never expands
            if (model_inflation_state) rt::prepare_low_util_inflation(model_inflation_state, placedb, d, gpugr_metrics);
            std::tie(adjust_flags.adjust_area_flag, adjust_flags.adjust_route_area_flag, adjust_flags.adjust_pin_area_flag) =
                model->adjust_node_area(pos, route_utilization_map, pin_utilization_map);
            if (cooptimization) cooptimization->publish_geometry(*model);
            content << " -> (" << adjust_flags.adjust_area_flag << ", " << adjust_flags.adjust_route_area_flag << ", "
                    << adjust_flags.adjust_pin_area_flag << ")";
            std::clog << content.str() << "\n";
            if (model_inflation_state && model_inflation_state->current_round) {
              const int64_t round_idx = model_inflation_state->current_round->round_idx;
              std::map<std::string, double> gr_metrics = gpugr_metrics;
              gr_metrics["placement_overflow"] = trigger_overflow;
              const auto* record = rt::finish_inflation_round(
                  *model_inflation_state, d, placedb, adjust_flags.adjust_area_flag, adjust_flags.adjust_route_area_flag,
                  adjust_flags.adjust_pin_area_flag, adjust_flags.adjust_area_flag ? "applied" : "stopped", gr_metrics, pos);
              const auto selected_metric_name = cfg.routability.enhanced_inflation_select_metric.empty()
                                                    ? std::string("est_shorts")
                                                    : cfg.routability.enhanced_inflation_select_metric;
              if (const auto value = rt::get_round_metric(*record, selected_metric_name)) {
                std::clog << "Recorded ordinary inflation round " << round_idx << ": " << selected_metric_name << "=" << *value
                          << " trigger_overflow=" << trigger_overflow << "\n";
              }
            }
            if (adjust_flags.adjust_area_flag) {
              routability_controller.record_inflation();
              inflation_applied_this_gamma = true;
              num_area_adjust += 1;
              if (model_inflation_state) model_inflation_state->num_area_adjust = num_area_adjust;
            }
            // Build PhysicalFieldPort carrying the live FastEGR/GPUGR overflow grid for ConeOpt.
            analysis::PhysicalFieldPort cong_field;
            const analysis::PhysicalFieldPort* cong_field_ptr = nullptr;
            if (midplace_repair && route_utilization_map.defined() &&
                route_utilization_map.dim() == 2 &&
                route_utilization_map.size(0) > 0 && route_utilization_map.size(1) > 0) {
              const double sf = cfg.geometry.scale_factor != 0.0 ? cfg.geometry.scale_factor : 1.0;
              const double unscale = 1.0 / sf;
              double rxl = placedb.routing_grid_xl;
              double ryl = placedb.routing_grid_yl;
              double rxh = placedb.routing_grid_xh;
              double ryh = placedb.routing_grid_yh;
              if (!(rxh > rxl && ryh > ryl)) {
                rxl = placedb.xl;
                ryl = placedb.yl;
                rxh = placedb.xh;
                ryh = placedb.yh;
              }
              ieco::BoxDbu region;
              region.xl = static_cast<int32_t>(std::llround(rxl * unscale + cfg.geometry.shift_factor[0]));
              region.yl = static_cast<int32_t>(std::llround(ryl * unscale + cfg.geometry.shift_factor[1]));
              region.xh = static_cast<int32_t>(std::llround(rxh * unscale + cfg.geometry.shift_factor[0]));
              region.yh = static_cast<int32_t>(std::llround(ryh * unscale + cfg.geometry.shift_factor[1]));
              auto ovfl_yx = (route_utilization_map.detach() - 1.0)
                                 .clamp_min(0.0)
                                 .transpose(0, 1)
                                 .to(torch::kCPU, torch::kFloat32)
                                 .contiguous();
              const auto nx = static_cast<uint32_t>(route_utilization_map.size(0));
              const auto ny = static_cast<uint32_t>(route_utilization_map.size(1));
              cong_field.setCongestionGrid(
                  region, nx, ny,
                  std::span<const float>(ovfl_yx.data_ptr<float>(),
                                         static_cast<size_t>(ovfl_yx.numel())));
              cong_field_ptr = &cong_field;
            }
            // The ordinary area adjustment already owns the inflation count.
            if (repair_first_window) {
              const auto inf_outcome = midplace_repair->replace_first_inflation_window(
                  *this, *model, Llambda_metrics.back().back(), inf_cursor);
              if (inf_outcome != flows::GpRunOutcome::kCompleted) return exit_with_outcome(inf_outcome);
            }
            if (adjust_flags.adjust_area_flag) {
              if (midplace_repair || direct_buffer_commit) {
                if (midplace_repair) {
                  const auto win_outcome = midplace_repair->after_inflation_window(
                      *this, *model, Llambda_metrics.back().back(), inf_cursor, num_area_adjust,
                      cong_field_ptr, /*area_adjusted=*/true);
                  if (win_outcome != flows::GpRunOutcome::kCompleted) return exit_with_outcome(win_outcome);
                }
                if (direct_buffer_commit) {
                  if (direct_buffer_commit->after_inflation_window(*this, *model, cooptimization,
                                                                   Llambda_metrics.back().back(), inf_cursor, true)) {
                    return exit_with_outcome(flows::GpRunOutcome::kRestartRequired);
                  }
                }
              }
              // restart Llambda
              const double prev_dw =
                  (model->density_weight.defined() && model->density_weight.numel() > 0)
                      ? model->density_weight.detach().to(torch::kCPU).mean().item<double>()
                      : 0.0;
              model->refresh_after_geometry_change();
              model->initialize_restart_density_weight();
              if (std::isfinite(prev_dw) && prev_dw > 0.0) {
                const double w_reinit = model->density_weight.detach().to(torch::kCPU).mean().item<double>();
                const double w_floor = 0.25 * prev_dw;
                if (std::isfinite(w_reinit) && w_reinit < w_floor) {
                  torch::NoGradGuard no_grad;
                  model->density_weight.fill_(w_floor);
                  std::clog << "[Inflation-Restart] floored density_weight " << w_reinit << " -> "
                            << w_floor << " (prev=" << prev_dw << ")\n";
                }
              }
              // _reset_timing_grad_balance_for_restart
              if (cfg.timing.timing_grad_balance_reset_on_restart) {
                model->reset_timing_grad_balance("inflation_restart");
                timing_grad_balance_state.reset();
              }
              // disable or recalibrate L-shape BEFORE initialize_learning_rate(pos)
              // so restarted Nesterov LR matches post-inflation objective/weights.
              if (model->use_l_shape_routability || model->l_shape_inflation_paused) {
                if (!cfg.l_shape.l_shape_keep_during_inflation) {
                  flows::disable_l_shape_for_inflation(cfg, *model, num_area_adjust);
                } else if (cfg.l_shape.l_shape_inflation_recovery_gate_flag) {
                  flows::pause_l_shape_for_inflation_recovery(cfg, *model, num_area_adjust, trigger_overflow);
                } else {
                  model->l_shape_last_topo_refresh_iter = -1000000;
                  model->reset_l_shape_weight_state();
                }
              } else {
                model->reset_l_shape_weight_state();
              }
              std::clog << "density restart mode=xplace_normalized scale=" << model->inflation_density_weight_restart_scale
                        << " norm_ratio=" << model->density_weight_grad_norm_ratio
                        << " w_restart=" << model->density_weight.item<double>() << "\n";
              // load state to restart the optimizer
              if (sizing_optimizer) {
                restore_adam_sizing_state(*sizing_optimizer, initial_adam_state, sizing_parameters);
              } else {
                optimizer.load_state_dict(initial_state);
              }
              // must after loading the state
              initialize_learning_rate(pos);
              // increase iterations of the sub problem to slow down the search
              model->Lsub_iteration = model->routability_Lsub_iteration;
              // reset best metric and divergence history
              best_metric.reset();
              best_pos = torch::Tensor();
              divergence_list.clear();
              last_lgamma_discontinuity_step = Lgamma_step;
              model->inflation_auto_act_state.reset();
              break;
            }
            if (midplace_repair && midplace_repair->supports_s5b1_cone_opt(*this)) {
              const bool waiting_cooldown = midplace_repair->s5b1_cone_opt_waiting_cooldown(iteration - 1);
              const auto win_outcome = midplace_repair->after_inflation_window(
                  *this, *model, Llambda_metrics.back().back(), inf_cursor, num_area_adjust + 1,
                  cong_field_ptr, /*area_adjusted=*/false);
              if (win_outcome != flows::GpRunOutcome::kCompleted) return exit_with_outcome(win_outcome);
              if (waiting_cooldown || midplace_repair->supports_s5b1_cone_opt(*this)) {
                continue;
              }
            }
            if (direct_buffer_commit && cooptimization && cooptimization->has_pending_window_commit_request()) {
              if (direct_buffer_commit->after_inflation_window(*this, *model, cooptimization,
                                                               Llambda_metrics.back().back(), inf_cursor, false)) {
                return exit_with_outcome(flows::GpRunOutcome::kRestartRequired);
              }
            }
            num_area_adjust = max_area_adjust_rounds;
            if (model_inflation_state) model_inflation_state->num_area_adjust = num_area_adjust;
            std::clog << "Terminate routability inflation after round " << num_area_adjust
                      << " because adjust_node_area reported no further area change\n";
          }
        }
      }
      if (stop_placement == 1) break;
      // gradually reduce gamma to tradeoff smoothness and accuracy
      if (Llambda_metrics.back().back()->overflow.defined()) {
        op_collections.update_gamma_op(Lgamma_step, Llambda_metrics.back().back()->overflow);
      } else {
        model->precondition->set_overflow(Llambda_metrics.back().back()->overflow);
      }
      if ((!full_placement_budget && !inflation_applied_this_gamma && Lgamma_stop_criterion(Lgamma_step, all_metrics))
          || stop_placement == 1) {
        break;
      }
      // learning_rate_decay only applies to sgd/adam/cg
    }
    if (best_sizing.restore(sizing_state())) {
      std::clog << "restored continuous sizing best state before projection: iteration="
                << *best_sizing.best_iteration() << " loss=" << *best_sizing.best_loss() << '\n';
    }
    // fix movable macros
    if (macro_place_flag && !macro_placed) {
      macro_placed = true;
      // recover halo
      const double halo_x = cfg.geometry.macro_halo_x;
      const double halo_y = cfg.geometry.macro_halo_y;
      if (halo_x > 0 || halo_y > 0) {
        torch::NoGradGuard no_grad;
        const auto& movable_macro_mask = d.geom.movable_macro_mask;
        // node_size[:num_movable][mask] -= 2 * halo: in place through the view
        auto shrink = [&](torch::Tensor view, double delta) {
          view.index_put_({movable_macro_mask}, view.index({movable_macro_mask}) - delta);
        };
        shrink(d.geom.node_size_x.slice(0, 0, num_movable), 2 * halo_x);
        shrink(d.geom.node_size_y.slice(0, 0, num_movable), 2 * halo_y);
        // pin_offset[movable_macro_pins] -= halo: an int64 0/1 array indexes
        // positions 0 and 1 in Python, as torch does here
        auto pins = d.geom.movable_macro_pins;
        d.geom.pin_offset_x.index_put_({pins}, d.geom.pin_offset_x.index({pins}) - halo_x);
        d.geom.pin_offset_y.index_put_({pins}, d.geom.pin_offset_y.index({pins}) - halo_y);
        // macro locations
        shrink(pos.detach().slice(0, 0, num_movable), -halo_x);
        shrink(pos.detach().slice(0, num_nodes, num_nodes + num_movable), -halo_y);
        cfg.geometry.macro_halo_x = 0.0;
        cfg.geometry.macro_halo_y = 0.0;
      }
      restore_macro_pin_halo(cfg, placedb);
      auto last = last_metric(all_metrics);
      if (last && (last->overflow[-1] > cfg.gp.stop_overflow).item<bool>()
          && best_pos.defined() && best_metric && best_pos.numel() == pos.numel()
          && (best_metric->overflow[-1] < last->overflow[-1]).item<bool>()
          && torch::isfinite(best_pos).all().item<bool>()) {
        const double final_ov = last->overflow[-1].item<double>();
        const double best_ov = best_metric->overflow[-1].item<double>();
        std::clog << "WARNING: GP ended at overflow=" << final_ov << " > stop_overflow=" << cfg.gp.stop_overflow
                  << "; restoring best-overflow snapshot (overflow=" << best_ov << ")\n";
        torch::NoGradGuard no_grad;
        pos.detach().copy_(best_pos);
        if (!all_metrics.empty() && !all_metrics.back().empty()) {
          all_metrics.back().back().push_back(best_metric);
        }
        last = best_metric;
      }
      if (last
          && ((last->overflow[-1] > cfg.gp.stop_overflow).item<bool>()
              || (last->objective.defined() && !torch::isfinite(last->objective).all().item<bool>()))) {
        break;
      }
      // a second stage (two_stage_flag) places cells around the fixed macros
      if (cur_stage + 1 < stages.size()) unsupported("two-stage macro placement");
    }
    std::clog << "optimizer " << optimizer_name << " takes "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - tt).count() << " seconds\n";
  }

  // recover node size and pin offset for legalization, since node size is adjusted in global placement
  if (routability) {
    // enhanced_inflation_replay_best_round_flag applies to enhanced inflation only (rejected above)
    torch::NoGradGuard no_grad;
    auto p = pos.detach();
    // convert lower left to centers
    p.slice(0, 0, num_movable).add_(d.geom.node_size_x.slice(0, 0, num_movable) / 2);
    p.slice(0, num_nodes, num_nodes + num_movable).add_(d.geom.node_size_y.slice(0, 0, num_movable) / 2);
    const int64_t physical_end = inflation_s5b1 ? db.num_physical_nodes : num_nodes;
    d.geom.node_size_x.slice(0, 0, physical_end).copy_(d.geom.original_node_size_x.slice(0, 0, physical_end));
    d.geom.node_size_y.slice(0, 0, physical_end).copy_(d.geom.original_node_size_y.slice(0, 0, physical_end));
    rt::sync_node_areas(d, cfg.routability.inflation_sync_node_areas_flag);
    // use fixed centers as the anchor
    p.slice(0, 0, num_movable).sub_(d.geom.node_size_x.slice(0, 0, num_movable) / 2);
    p.slice(0, num_nodes, num_nodes + num_movable).sub_(d.geom.node_size_y.slice(0, 0, num_movable) / 2);
    d.geom.pin_offset_x.copy_(d.geom.original_pin_offset_x);
    d.geom.pin_offset_y.copy_(d.geom.original_pin_offset_y);
    rt::rollback_inflation_state(d, inflation_state ? &*inflation_state : nullptr,
                                 cfg.routability.inflation_sync_node_areas_flag);
    if (model) {
      rt::restore_model_density_state(inflation_state ? &*inflation_state : nullptr,
                                      {model->init_density, model->density_weight_grad_precond, model->quad_penalty_coeff});
    }
    if (inflation_s5b1 && model) inflation_s5b1->publish_geometry(*model);
  }

  std::vector<MetricPtr> flat;
  for (const auto& g : all_metrics) {
    for (const auto& l : g) flat.insert(flat.end(), l.begin(), l.end());
  }
  auto last = last_metric(all_metrics);
  if (last && metric_has_nonfinite_value(*last)) unsupported("recovery from a non-finite metric");

  // recover node sizes, pins shifts, and positions of macros
  const double halo_x = cfg.geometry.macro_halo_x;
  const double halo_y = cfg.geometry.macro_halo_y;
  if (halo_x >= 0 && halo_y >= 0) {
    torch::NoGradGuard no_grad;
    const auto idx = torch::from_blob(const_cast<int64_t*>(db.movable_macro_idx.data()),
                                      {static_cast<int64_t>(db.movable_macro_idx.size())}, torch::kInt64)
                         .clone();
    // node sizes
    d.geom.node_size_x.index_put_({idx}, d.geom.node_size_x.index({idx}) - 2 * halo_x);
    d.geom.node_size_y.index_put_({idx}, d.geom.node_size_y.index({idx}) - 2 * halo_y);
    // pin offsets: placedb.movable_macro_pins is a bool array
    std::vector<uint8_t> pin_mask(db.movable_macro_pins.begin(), db.movable_macro_pins.end());
    const auto pins = torch::from_blob(pin_mask.data(), {static_cast<int64_t>(pin_mask.size())}, torch::kUInt8)
                          .to(torch::kBool);
    d.geom.pin_offset_x.index_put_({pins}, d.geom.pin_offset_x.index({pins}) - halo_x);
    d.geom.pin_offset_y.index_put_({pins}, d.geom.pin_offset_y.index({pins}) - halo_y);
    auto shift = [](torch::Tensor view, const torch::Tensor& mask, double delta) {
      view.index_put_({mask}, view.index({mask}) + delta);
    };
    const auto& movable_macro_mask = d.geom.movable_macro_mask;
    const auto& fixed_macro_mask = d.geom.fixed_macro_mask;
    auto p = pos.detach();
    shift(p.slice(0, 0, num_movable), movable_macro_mask, halo_x);
    shift(p.slice(0, num_nodes, num_nodes + num_movable), movable_macro_mask, halo_y);
    shift(p.slice(0, num_movable, num_movable + db.num_terminals), fixed_macro_mask, halo_x);
    shift(p.slice(0, num_nodes + num_movable, num_nodes + num_movable + db.num_terminals), fixed_macro_mask, halo_y);
  }
  restore_macro_pin_halo(cfg, placedb);
  return flat;
}

void NonLinearPlace::restore_macro_pin_halo(PlaceOptConfig& cfg, const MacroPlaceDB& db) {
  // ops/macro_overlap/macro_pin_geometry.py restore_macro_pin_halo
  const double pin_halo_x = cfg.geometry.macro_pin_halo_x;
  const double pin_halo_y = cfg.geometry.macro_pin_halo_y;
  if (!(pin_halo_x >= 0)) return;
  torch::NoGradGuard no_grad;
  auto& d = *data_collections;
  const int64_t num_nodes = db.num_nodes();
  const int64_t num_movable = db.num_movable_nodes();
  const auto nmac = static_cast<int64_t>(db.movable_macro_idx.size());
  const auto idx = torch::from_blob(const_cast<int64_t*>(db.movable_macro_idx.data()), {nmac}, torch::kInt64).clone();
  auto as_tensor = [](const std::vector<double>& v) {
    return torch::from_blob(const_cast<double*>(v.data()), {static_cast<int64_t>(v.size())}, torch::kDouble).clone();
  };
  const auto lower_x = as_tensor(db.is_pin_lower_x), upper_x = as_tensor(db.is_pin_upper_x);
  const auto lower_y = as_tensor(db.is_pin_lower_y), upper_y = as_tensor(db.is_pin_upper_y);
  auto sub_at = [](torch::Tensor& x, const torch::Tensor& index, const torch::Tensor& delta) {
    x.index_put_({index}, (x.index({index}) - delta.to(x.device())).to(x.scalar_type()));
  };
  auto add_at = [](torch::Tensor x, const torch::Tensor& index, const torch::Tensor& delta) {
    x.index_put_({index}, (x.index({index}) + delta.to(x.device())).to(x.scalar_type()));
  };
  sub_at(d.geom.node_size_x, idx, lower_x * pin_halo_x + upper_x * pin_halo_x);
  sub_at(d.geom.node_size_y, idx, lower_y * pin_halo_y + upper_y * pin_halo_y);
  std::vector<int64_t> pin_ids, pin_macro;
  for (std::size_t p = 0; p < db.movable_macro_pins.size(); ++p) {
    if (!db.movable_macro_pins[p]) continue;
    pin_ids.push_back(static_cast<int64_t>(p));
    pin_macro.push_back(std::lower_bound(db.movable_macro_idx.begin(), db.movable_macro_idx.end(),
                                         static_cast<int64_t>(db.pin2node_map[p]))
                        - db.movable_macro_idx.begin());
  }
  const auto pins = torch::from_blob(pin_ids.data(), {static_cast<int64_t>(pin_ids.size())}, torch::kInt64).clone();
  const auto pin_to_macro =
      torch::from_blob(pin_macro.data(), {static_cast<int64_t>(pin_macro.size())}, torch::kInt64).clone();
  sub_at(d.geom.pin_offset_x, pins, lower_x.index({pin_to_macro}) * pin_halo_x);
  sub_at(d.geom.pin_offset_y, pins, lower_y.index({pin_to_macro}) * pin_halo_y);
  const auto& mask = d.geom.movable_macro_mask;
  auto p = pos.detach();
  add_at(p.slice(0, 0, num_movable), mask, lower_x * pin_halo_x);
  add_at(p.slice(0, num_nodes, num_nodes + num_movable), mask, lower_y * pin_halo_y);
  cfg.geometry.macro_pin_halo_x = 0.0;
  cfg.geometry.macro_pin_halo_y = 0.0;
}

bool NonLinearPlace::size_only_frozen_topology_enabled(const PlaceOptConfig& cfg) const {
  return cfg.timing.timing_rc_mode != TimingRcMode::Gr
         && cfg.discrete.placement_sizing_mode == PlacementSizingMode::SizeOnly && cfg.timing.with_sta
         && op_collections.steiner_topo_op != nullptr;
}

void NonLinearPlace::activate_size_only_frozen_topology(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  if (!size_only_frozen_topology_enabled(cfg)) return;
  auto& topo = *op_collections.steiner_topo_op;
  if (topo.topology_frozen()) return;
  if (!live_timing_topology_initialized) refresh_live_timing_topology(cfg, placedb, pos);
  const auto generation = topo.freeze_topology();
  auto& state = *data_collections->buffering_timing_topology;
  state.topology_frozen = true;
  state.frozen_topology_generation = generation;
  state.topology_update_kind = "size_only_stage_freeze";
  std::clog << "froze size-only timing topology generation=" << generation << "\n";
}

void NonLinearPlace::release_size_only_frozen_topology(const PlaceOptConfig& cfg) {
  if (!size_only_frozen_topology_enabled(cfg)) return;
  auto& topo = *op_collections.steiner_topo_op;
  if (!topo.topology_frozen()) return;
  const auto generation = topo.unfreeze_topology();
  if (data_collections->buffering_timing_topology) {
    auto& state = *data_collections->buffering_timing_topology;
    state.topology_frozen = false;
    state.frozen_topology_generation.reset();
    state.topology_update_kind = "size_only_stage_release";
  }
  std::clog << "released size-only timing topology generation=" << *generation << " after final reports\n";
}

}  // namespace ecc_placeopt
