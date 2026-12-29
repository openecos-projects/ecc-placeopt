#include <ecc_placeopt/flows/gp/continuation.h>
#include <ecc_placeopt/flows/star_tdp.h>

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/place_obj.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace ecc_placeopt::flows {

int64_t PlacementCursor::start(int64_t cur_stage, std::optional<int64_t> cur_gamma,
                               std::optional<int64_t> cur_density) const {
  if (cur_stage != stage) return 0;
  if (!cur_gamma) return gamma;
  if (*cur_gamma != gamma) return 0;
  if (!cur_density) return density;
  return *cur_density == density ? sub : 0;
}

PlacementCursor PlacementCursor::after_step(int64_t gamma_count, int64_t density_count, int64_t sub_count) const {
  int64_t s = stage, g = gamma, d = density, u = sub + 1;
  if (u >= sub_count) {
    d += 1;
    u = 0;
  }
  if (d >= density_count) {
    g += 1;
    d = 0;
  }
  if (g >= gamma_count) {
    s += 1;
    g = 0;
  }
  return PlacementCursor{s, g, d, u, raw_iteration + 1};
}

Params::Json PlacementCursor::to_json() const {
  return {{"stage", stage}, {"gamma", gamma}, {"density", density}, {"sub", sub}, {"raw_iteration", raw_iteration}};
}

std::vector<int64_t> stage_budgets(const std::vector<GlobalPlaceStageConfig>& stages) {
  std::vector<int64_t> out;
  out.reserve(stages.size());
  for (const auto& st : stages) {
    out.push_back(st.iteration * st.Llambda_density_weight_iteration * st.Lsub_iteration);
  }
  return out;
}

int64_t remaining_steps(const std::vector<GlobalPlaceStageConfig>& stages, const PlacementCursor& cursor,
                        std::optional<int64_t> sub_iteration) {
  if (cursor.stage < 0 || cursor.stage >= static_cast<int64_t>(stages.size())) return 0;
  const auto& st = stages.at(static_cast<std::size_t>(cursor.stage));
  const int64_t gamma_it = st.iteration;
  const int64_t density_it = st.Llambda_density_weight_iteration;
  const int64_t sub_it = sub_iteration ? *sub_iteration : st.Lsub_iteration;
  const int64_t cur = ((gamma_it - cursor.gamma) * density_it - cursor.density) * sub_it - cursor.sub;
  int64_t rem = cur;
  const auto budgets = stage_budgets(stages);
  for (std::size_t i = static_cast<std::size_t>(cursor.stage) + 1; i < budgets.size(); ++i) {
    rem += budgets[i];
  }
  return std::max<int64_t>(0, rem);
}

std::map<std::string, std::array<double, 2>> fixed_positions(const MacroPlaceDB& placedb, const torch::Tensor* pos) {
  const int64_t num_nodes = placedb.num_nodes();
  const int64_t num_physical = placedb.num_physical_nodes;
  const int64_t num_movable = placedb.num_movable_nodes();

  std::unordered_set<std::string> movable;
  movable.reserve(static_cast<std::size_t>(std::max<int64_t>(0, num_movable)));
  for (int64_t i = 0; i < num_movable && i < static_cast<int64_t>(placedb.node_names.size()); ++i) {
    movable.insert(placedb.node_names[i]);
  }

  std::vector<float> px, py;
  const float* x_ptr = nullptr;
  const float* y_ptr = nullptr;
  if (pos && pos->defined()) {
    auto cpu = pos->detach().to(torch::kCPU, torch::kFloat32).contiguous();
    TORCH_CHECK(cpu.numel() >= num_nodes * 2, "fixed_positions: pos tensor smaller than 2 * num_nodes");
    const float* raw = cpu.data_ptr<float>();
    px.assign(raw, raw + num_physical);
    py.assign(raw + num_nodes, raw + num_nodes + num_physical);
    x_ptr = px.data();
    y_ptr = py.data();
  } else {
    x_ptr = placedb.node_x.data();
    y_ptr = placedb.node_y.data();
  }

  std::map<std::string, std::array<double, 2>> out;
  for (int64_t i = 0; i < num_physical && i < static_cast<int64_t>(placedb.node_names.size()); ++i) {
    const std::string& name = placedb.node_names[i];
    if (movable.count(name)) continue;
    if (name.rfind("blockage", 0) == 0) continue;
    out[name] = {static_cast<double>(x_ptr[i]), static_cast<double>(y_ptr[i])};
  }
  return out;
}

MacroPlaceDB::ContinuationSeed capture_fillers(const MacroPlaceDB& placedb, const torch::Tensor& pos) {
  const int64_t num_nodes = placedb.num_nodes();
  const int64_t num_movable = placedb.num_movable_nodes();
  const int64_t num_physical = placedb.num_physical_nodes;
  const int64_t filler_end = std::min<int64_t>(num_nodes, num_physical + placedb.num_filler_nodes);
  auto cpu = pos.detach().to(torch::kCPU, torch::kFloat32).contiguous();
  TORCH_CHECK(cpu.numel() >= num_nodes * 2, "capture_fillers: pos smaller than 2 * num_nodes");
  const float* raw = cpu.data_ptr<float>();

  MacroPlaceDB::ContinuationSeed seed;
  seed.movable_node_names.reserve(static_cast<std::size_t>(std::max<int64_t>(0, num_movable)));
  for (int64_t i = 0; i < num_movable && i < static_cast<int64_t>(placedb.node_names.size()); ++i) {
    seed.movable_node_names.push_back(placedb.node_names[i]);
  }
  seed.movable_x.assign(raw, raw + num_movable);
  seed.movable_y.assign(raw + num_nodes, raw + num_nodes + num_movable);
  if (filler_end > num_physical) {
    seed.filler_x.assign(raw + num_physical, raw + filler_end);
    seed.filler_y.assign(raw + num_nodes + num_physical, raw + num_nodes + filler_end);
  }
  seed.fixed_positions = fixed_positions(placedb, &cpu);
  if (placedb.overflow_reference_area > 0.0) {
    seed.overflow_reference_area = placedb.overflow_reference_area;
  }
  return seed;
}

MacroPlaceDB::ContinuationSeed committed_seed(
    const MacroPlaceDB& placedb, const MacroPlaceDB::ContinuationSeed& old_seed) {
  const int64_t count = placedb.num_movable_nodes();
  MacroPlaceDB::ContinuationSeed seed;
  seed.movable_node_names.assign(placedb.node_names.begin(), placedb.node_names.begin() + count);
  seed.movable_x.assign(placedb.node_x.begin(), placedb.node_x.begin() + count);
  seed.movable_y.assign(placedb.node_y.begin(), placedb.node_y.begin() + count);
  seed.filler_x = old_seed.filler_x;
  seed.filler_y = old_seed.filler_y;
  seed.fixed_positions = fixed_positions(placedb, nullptr);
  if (!old_seed.fixed_positions.empty() && seed.fixed_positions != old_seed.fixed_positions) {
    throw std::runtime_error("native repair changed a fixed position or namespace");
  }
  if (old_seed.overflow_reference_area) {
    seed.overflow_reference_area = old_seed.overflow_reference_area;
  }
  return seed;
}

MacroPlaceDB::WarmScheduleState capture_warm_schedule_state(const PlaceObj* model) {
  MacroPlaceDB::WarmScheduleState state;
  if (!model || !model->density_weight.defined()) return state;
  auto cpu = model->density_weight.detach().to(torch::kCPU, torch::kDouble).contiguous();
  const double* ptr = cpu.data_ptr<double>();
  state.density_weight.assign(ptr, ptr + cpu.numel());
  return state;
}

Params::Json apply_warm_schedule_state(PlaceObj& model, const MacroPlaceDB::WarmScheduleState& state) {
  Params::Json applied = Params::Json::array();
  Params::Json skipped = Params::Json::array();
  if (!state.density_weight.empty() && model.density_weight.defined()
      && model.density_weight.numel() == static_cast<int64_t>(state.density_weight.size())) {
    torch::NoGradGuard no_grad;
    auto src = torch::from_blob(const_cast<double*>(state.density_weight.data()),
                                model.density_weight.sizes(), torch::kDouble)
                   .to(model.density_weight.device(), model.density_weight.scalar_type());
    model.density_weight.copy_(src);
    applied.push_back("density_weight");
  } else if (!state.density_weight.empty()) {
    skipped.push_back("density_weight");
  }
  return {{"applied", applied}, {"skipped", skipped}};
}

void MidplaceSchedule::capture(const NonLinearPlace& placer, const PlaceObj* model, int64_t stage,
                               bool consume_inflation_window, std::optional<int64_t> iteration,
                               const Params::Json* window_summary, const PlacementCursor* cursor,
                               const std::shared_ptr<EvalMetrics>& metric,
                               const ops::routability::RoutabilityController* controller,
                               int64_t cur_llambda_flat_iteration) {
  if (controller) {
    gp_steps = controller->gp_steps();
    last_inflation_step = controller->last_inflation_step();
  } else if (placer.active_routability_controller) {
    gp_steps = placer.active_routability_controller->gp_steps();
    last_inflation_step = placer.active_routability_controller->last_inflation_step();
  }
  llambda_flat_iteration = cur_llambda_flat_iteration > 0 ? cur_llambda_flat_iteration : placer.llambda_flat_iteration;
  if (placer.inflation_s5b1) {
    const auto& s5 = *placer.inflation_s5b1;
    timing_schedule = s5.schedule();
    timing_round = s5.owner().round_index;
    timing_summaries = s5.summaries;
    oscillation_snapshot = s5.owner().oscillation().state;
  }

  if (placer.data_collections && placer.data_collections->geom.node_size_x.defined()
      && placer.data_collections->geom.original_node_size_x.defined()) {
    const auto& dc = *placer.data_collections;
    const int64_t count = static_cast<int64_t>(dc.geom.node_size_x.size(0));
    const int64_t orig_count = static_cast<int64_t>(dc.geom.original_node_size_x.size(0));
    // Restrict to movable names recorded in placedb if available; capture up to pin/node count matching.
    const auto wx = dc.geom.node_size_x.detach().to(torch::kCPU, torch::kDouble).contiguous();
    const auto wy = dc.geom.node_size_y.detach().to(torch::kCPU, torch::kDouble).contiguous();
    const auto owx = dc.geom.original_node_size_x.detach().to(torch::kCPU, torch::kDouble).contiguous();
    const auto owy = dc.geom.original_node_size_y.detach().to(torch::kCPU, torch::kDouble).contiguous();
    // Note: placedb is not directly passed to capture; use placer's stored last model if needed.
    if (model) {
      const auto& placedb = model->placedb();
      const int64_t movable = std::min<int64_t>({placedb.num_movable_nodes(), count, orig_count});
      inflated_movable_sizes.clear();
      const double* wx_p = wx.data_ptr<double>();
      const double* wy_p = wy.data_ptr<double>();
      const double* owx_p = owx.data_ptr<double>();
      const double* owy_p = owy.data_ptr<double>();
      for (int64_t i = 0; i < movable && i < static_cast<int64_t>(placedb.node_names.size()); ++i) {
        if (wx_p[i] > owx_p[i] + 1e-12 || wy_p[i] > owy_p[i] + 1e-12) {
          inflated_movable_sizes[placedb.node_names[i]] = {wx_p[i], wy_p[i]};
        }
      }
    }
  }

  if (placer.inflation_state) {
    inflation_rounds[stage] = placer.inflation_state->num_area_adjust;
  }
  use_restart_density_weight = true;
  if (model && model->density_weight.defined() && model->density_weight.numel() > 0) {
    const double dw_val = model->density_weight.detach().to(torch::kCPU).mean().item<double>();
    if (std::isfinite(dw_val) && dw_val > 0.0) {
      density_weight_before_window = dw_val;
    }
  }
  if (model && model->gamma.defined()) {
    gamma_before_window = model->gamma.detach().to(torch::kCPU).item<double>();
  }
  if (cursor) trigger_lgamma_step = cursor->gamma;

  if (metric) {
    if (metric->overflow.defined()) trigger_overflow = metric->overflow.detach().clone();
    last_llambda_metric = metric;
  } else if (model && model->overflow.defined()) {
    trigger_overflow = model->overflow.detach().clone();
  }

  diff_tdp_gate_summary = placer.diff_tdp_gate_summary;
  diff_tdp_step_status = placer.diff_tdp_step_status;
  legacy_net_weight_gate_summary = placer.legacy_net_weight_gate_summary;
  legacy_net_weight_gate_open = placer.legacy_net_weight_gate_open;
  legacy_net_weight_update_count = placer.legacy_net_weight_update_count;

  if (model) {
    use_timing_obj = model->use_timing_obj;
    star_base_lambda = model->star_tdp ? std::optional<double>(model->star_tdp->base_lambda()) : std::nullopt;
    star_vjp_tau = model->star_tdp ? std::optional<double>(model->star_tdp->vjp_tau()) : std::nullopt;
    timing_coeff_state = TimingCoeffSnapshot{
        model->timing_coeff_growth_base(),
        model->timing_coeff_growth_multiplier(),
        model->timing_wns_coeff,
        model->timing_tns_coeff,
    };
    enable_l_shape_routability = model->enable_l_shape_routability;
    use_l_shape_routability = model->use_l_shape_routability;
    l_shape_state = LShapeStateSnapshot{
        model->l_shape_grad_target_ratio,
        model->l_shape_overflow_ema,
        model->l_shape_overflow_last,
        model->l_shape_auto_disabled,
        model->l_shape_reenable_threshold_base,
        model->l_shape_reenable_threshold,
        model->l_shape_reenable_count,
        model->l_shape_reenable_descend_streak,
        model->l_shape_reenable_last_overflow,
        model->l_shape_ratio_guard_disabled,
        model->l_shape_inflation_guard_disabled,
        model->l_shape_paused_for_inflation,
    };
  }

  if (placer.timing_grad_balance_state) {
    timing_grad_balance_state = *placer.timing_grad_balance_state;
  } else if (model && model->timing_grad_balance_summary.populated) {
    timing_grad_balance_state = model->timing_grad_balance_summary;
  } else {
    timing_grad_balance_state.reset();
  }

  if (consume_inflation_window) {
    record_inflation_window(stage, iteration, window_summary);
  }
}

void MidplaceSchedule::record_inflation_window(int64_t stage, std::optional<int64_t> iteration,
                                               const Params::Json* window_summary,
                                               bool count_inflation) {
  if (timing_schedule) {
    auto event = timing_schedule->inflation_event(iteration.value_or(0), stage);
    if (window_summary) {
      Params::Json entry = *window_summary;
      if (event) entry["trigger"] = *event;
      entry["window"] = timing_schedule->window_count;
      timing_summaries.push_back(std::move(entry));
    }
  }
  if (count_inflation) {
    last_inflation_step = gp_steps;
    ++inflation_rounds[stage];
  }
  use_restart_density_weight = true;
}

void MidplaceSchedule::restore_l_shape_state(PlaceObj& model, const PlaceOptConfig& cfg) const {
  model.l_shape_grad_target_ratio = l_shape_state.l_shape_grad_target_ratio;
  model.l_shape_overflow_ema = l_shape_state.l_shape_overflow_ema;
  model.l_shape_overflow_last = l_shape_state.l_shape_overflow_last;
  model.l_shape_auto_disabled = l_shape_state.l_shape_auto_disabled;
  model.l_shape_reenable_threshold_base = l_shape_state.l_shape_reenable_threshold_base;
  model.l_shape_reenable_threshold = l_shape_state.l_shape_reenable_threshold;
  model.l_shape_reenable_count = l_shape_state.l_shape_reenable_count;
  model.l_shape_reenable_descend_streak = l_shape_state.l_shape_reenable_descend_streak;
  model.l_shape_reenable_last_overflow = l_shape_state.l_shape_reenable_last_overflow;
  model.l_shape_ratio_guard_disabled = l_shape_state.l_shape_ratio_guard_disabled;
  model.l_shape_inflation_guard_disabled = l_shape_state.l_shape_inflation_guard_disabled;
  model.l_shape_paused_for_inflation = l_shape_state.l_shape_paused_for_inflation;
  if (enable_l_shape_routability && cfg.l_shape.l_shape_keep_during_inflation) {
    model.enable_l_shape_routability = true;
  }
}

void MidplaceSchedule::restore_model_state(NonLinearPlace& placer, PlaceObj& model, const PlaceOptConfig& cfg) const {
  if (gamma_before_window && model.gamma.defined()) {
    torch::NoGradGuard no_grad;
    model.gamma.fill_(*gamma_before_window);
  }
  if (diff_tdp_gate_summary.enabled) placer.diff_tdp_gate_summary = diff_tdp_gate_summary;
  if (diff_tdp_step_status) placer.diff_tdp_step_status = *diff_tdp_step_status;
  if (legacy_net_weight_gate_summary.initialized) {
    placer.legacy_net_weight_gate_summary = legacy_net_weight_gate_summary;
    placer.legacy_net_weight_gate_open = legacy_net_weight_gate_open;
    placer.legacy_net_weight_update_count = legacy_net_weight_update_count;
  }
  if (model.star_tdp) {
    model.use_timing_obj = false;
    if (star_base_lambda) model.star_tdp->restore_lambda(*star_base_lambda);
    if (star_vjp_tau) model.star_tdp->restore_vjp_tau(*star_vjp_tau);
  } else if (use_timing_obj || (diff_tdp_step_status && diff_tdp_step_status->timing_objective_active)) {
    model.use_timing_obj = true;
  }
  if (timing_coeff_state) {
    model.restore_timing_coeff_state(timing_coeff_state->growth_base, timing_coeff_state->growth_multiplier,
                                     timing_coeff_state->wns_coeff, timing_coeff_state->tns_coeff);
  }
  if (timing_grad_balance_state && !cfg.timing.timing_grad_balance_reset_on_restart) {
    placer.timing_grad_balance_state = *timing_grad_balance_state;
    model.apply_timing_grad_balance_state(*timing_grad_balance_state);
  }
  restore_l_shape_state(model, cfg);
}

Params::Json MidplaceSchedule::restore(InflationS5B1* owner, ops::routability::RoutabilityController& controller) const {
  if (timing_schedule && owner) {
    owner->schedule() = *timing_schedule;
    owner->owner().round_index = timing_round;
    owner->summaries = timing_summaries;
    if (oscillation_snapshot) owner->owner().oscillation().state = *oscillation_snapshot;
    if (!owner->summaries.empty()) owner->flush_summaries();
  }
  controller.restore_steps(gp_steps, last_inflation_step);
  return {
      {"virtual_topology", "discarded_and_rebuilt"},
      {"routability_cache", "fresh"},
      {"timing_windows_completed", timing_schedule ? timing_schedule->window_count : 0},
      {"inflation_rounds_completed", inflation_rounds.size()},
      {"gp_steps_completed", gp_steps},
      {"inflated_movable_nodes_captured", inflated_movable_sizes.size()},
  };
}

Params::Json MidplaceSchedule::restore_inflated_geometry(NonLinearPlace& placer, MacroPlaceDB& placedb,
                                                         InflationS5B1* cooptimization) const {
  if (inflated_movable_sizes.empty() || !placer.data_collections) {
    return {{"restored_inflated_nodes", 0}};
  }
  auto& dc = *placer.data_collections;
  if (!dc.geom.original_node_size_x.defined() || !dc.geom.original_node_size_y.defined()
      || !dc.geom.original_pin_offset_x.defined() || !dc.geom.original_pin_offset_y.defined()) {
    return {{"restored_inflated_nodes", 0}};
  }

  const int64_t count = placedb.num_movable_nodes();
  std::vector<int64_t> matched_ids;
  std::vector<double> target_wx, target_wy;
  for (int64_t node_id = 0; node_id < count && node_id < static_cast<int64_t>(placedb.node_names.size()); ++node_id) {
    const auto it = inflated_movable_sizes.find(placedb.node_names[node_id]);
    if (it != inflated_movable_sizes.end()) {
      matched_ids.push_back(node_id);
      target_wx.push_back(it->second[0]);
      target_wy.push_back(it->second[1]);
    }
  }
  if (matched_ids.empty()) return {{"restored_inflated_nodes", 0}};

  const int64_t num_nodes = placedb.num_nodes();
  const auto device = dc.geom.node_size_x.device();
  const double cap = cooptimization && cooptimization->capacity > 0.0 ? cooptimization->capacity
      : std::max(placedb.area() - placedb.total_fixed_node_area, placedb.total_space_area);
  const auto before = capture_area(dc, placedb, 0.0, cap);

  torch::NoGradGuard no_grad;
  auto idx = torch::from_blob(matched_ids.data(), {static_cast<int64_t>(matched_ids.size())}, torch::kLong).to(device);
  auto req_w = torch::from_blob(target_wx.data(), {static_cast<int64_t>(target_wx.size())}, torch::kDouble).to(device);
  auto req_h = torch::from_blob(target_wy.data(), {static_cast<int64_t>(target_wy.size())}, torch::kDouble).to(device);
  auto ow = dc.geom.original_node_size_x.index({idx}).to(torch::kDouble);
  auto oh = dc.geom.original_node_size_y.index({idx}).to(torch::kDouble);
  auto nw = torch::maximum(ow, req_w);
  auto nh = torch::maximum(oh, req_h);
  auto active = (nw > ow + 1e-12) | (nh > oh + 1e-12);
  const int64_t restored = active.sum().item<int64_t>();
  if (restored == 0) return {{"restored_inflated_nodes", 0}};

  auto active_idx = idx.index({active});
  auto ow_active = ow.index({active});
  auto oh_active = oh.index({active});
  auto nw_active = nw.index({active});
  auto nh_active = nh.index({active});

  // Scale down restored inflation bloat proportionally when midplace ECO area
  // growth leaves insufficient headroom under 0.988 * capacity so warm-restart
  // never exceeds die capacity.
  double bloat_scale = 1.0;
  const auto cur_w = dc.geom.node_size_x.index({active_idx}).to(torch::kDouble);
  const auto cur_h = dc.geom.node_size_y.index({active_idx}).to(torch::kDouble);
  const double cur_active_area = (cur_w * cur_h).sum().item<double>();
  const double base_active_area = (ow_active * oh_active).sum().item<double>();
  const double req_active_area = (nw_active * nh_active).sum().item<double>();
  const double base_movable = before.movable - cur_active_area + base_active_area;
  const double projected_movable = before.movable - cur_active_area + req_active_area;
  const double safe_movable_cap = 0.988 * before.capacity;
  if (projected_movable > safe_movable_cap) {
    const double allowed_bloat = std::max(0.0, safe_movable_cap - base_movable);
    if (allowed_bloat <= 1e-12) {
      return {{"restored_inflated_nodes", 0}, {"bloat_scale", 0.0}};
    }
    auto dw = nw_active - ow_active;
    auto dh = nh_active - oh_active;
    const double b_coef = (ow_active * dh + oh_active * dw).sum().item<double>();
    const double c_coef = (dw * dh).sum().item<double>();
    if (c_coef > 1e-18) {
      const double disc = std::max(0.0, b_coef * b_coef + 4.0 * c_coef * allowed_bloat);
      bloat_scale = (2.0 * allowed_bloat) / (b_coef + std::sqrt(disc));
    } else if (b_coef > 1e-18) {
      bloat_scale = allowed_bloat / b_coef;
    } else {
      bloat_scale = 0.0;
    }
    bloat_scale = std::clamp(bloat_scale * 0.9999, 0.0, 1.0);
    if (bloat_scale <= 1e-12) {
      return {{"restored_inflated_nodes", 0}, {"bloat_scale", 0.0}};
    }
    nw_active = ow_active + dw * bloat_scale;
    nh_active = oh_active + dh * bloat_scale;
  }

  auto dx = (nw_active - ow_active) * 0.5;
  auto dy = (nh_active - oh_active) * 0.5;

  auto pos = placer.pos;
  dc.geom.node_size_x.index_put_({active_idx}, nw_active.to(dc.geom.node_size_x.scalar_type()));
  dc.geom.node_size_y.index_put_({active_idx}, nh_active.to(dc.geom.node_size_y.scalar_type()));
  pos.slice(0, 0, num_nodes).index_put_({active_idx}, pos.slice(0, 0, num_nodes).index({active_idx}) - dx.to(pos.scalar_type()));
  pos.slice(0, num_nodes, 2 * num_nodes)
      .index_put_({active_idx}, pos.slice(0, num_nodes, 2 * num_nodes).index({active_idx}) - dy.to(pos.scalar_type()));

  const auto starts_t = dc.conn.flat_node2pin_start_map.defined()
                            ? dc.conn.flat_node2pin_start_map.to(device, torch::kLong)
                            : torch::from_blob(const_cast<int32_t*>(placedb.flat_node2pin_start_map.data()),
                                               {static_cast<int64_t>(placedb.flat_node2pin_start_map.size())}, torch::kInt32)
                                  .to(device, torch::kLong);
  const auto flat_node2pin = dc.conn.flat_node2pin_map.defined()
                                 ? dc.conn.flat_node2pin_map.to(device, torch::kLong)
                                 : torch::from_blob(const_cast<int32_t*>(placedb.flat_node2pin_map.data()),
                                                    {static_cast<int64_t>(placedb.flat_node2pin_map.size())}, torch::kInt32)
                                       .to(device, torch::kLong);
  auto pin_starts = starts_t.index({active_idx});
  auto pin_counts = (starts_t.index({active_idx + 1}) - pin_starts).clamp_min(0);
  const int64_t total_pins = pin_counts.sum().item<int64_t>();
  if (total_pins > 0) {
    auto node_offsets = torch::repeat_interleave(
        torch::arange(active_idx.numel(), torch::TensorOptions().device(device).dtype(torch::kLong)),
        pin_counts);
    auto group_starts = torch::cumsum(pin_counts, 0) - pin_counts;
    auto within = torch::arange(total_pins, torch::TensorOptions().device(device).dtype(torch::kLong))
                  - group_starts.index({node_offsets});
    auto csr_idx = pin_starts.index({node_offsets}) + within;
    auto pins = flat_node2pin.index({csr_idx});
    dc.geom.pin_offset_x.index_put_({pins},
        dc.geom.original_pin_offset_x.index({pins}) + dx.index({node_offsets}).to(dc.geom.pin_offset_x.scalar_type()));
    dc.geom.pin_offset_y.index_put_({pins},
        dc.geom.original_pin_offset_y.index({pins}) + dy.index({node_offsets}).to(dc.geom.pin_offset_y.scalar_type()));
  }

  const auto after = capture_area(dc, placedb, 0.0, before.capacity);
  if (!after.fits()) {
    throw std::invalid_argument("combined movable footprint exceeds placement capacity");
  }
  const double filler = rescale_filler_nodes(
      before, after.movable, dc.geom, pos, placedb.num_filler_nodes);
  const AreaState published{after.movable, filler, before.capacity};
  dc.geom.node_areas.copy_(dc.geom.node_size_x * dc.geom.node_size_y);
  placedb.total_movable_node_area = published.movable;
  placedb.total_filler_node_area = published.filler;
  dc.geom.target_density.clamp_min_(std::min(1.0, published.density()));
  dc.geom.sorted_node_map.copy_(torch::argsort(dc.geom.node_size_x.slice(0, 0, count)).to(torch::kInt32));
  {
    const auto sx_cpu = dc.geom.node_size_x.detach().cpu().to(torch::kFloat32).contiguous();
    const auto sy_cpu = dc.geom.node_size_y.detach().cpu().to(torch::kFloat32).contiguous();
    placedb.node_size_x.assign(sx_cpu.data_ptr<float>(), sx_cpu.data_ptr<float>() + sx_cpu.numel());
    placedb.node_size_y.assign(sy_cpu.data_ptr<float>(), sy_cpu.data_ptr<float>() + sy_cpu.numel());
  }
  placedb.cooptimization_geometry = &dc;
  return {{"restored_inflated_nodes", restored}, {"bloat_scale", bloat_scale}};
}

}  // namespace ecc_placeopt::flows
