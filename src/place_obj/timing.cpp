#include <ecc_placeopt/runtime_profile.h>
#include <ecc_placeopt/flows/star_tdp.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>
// PlaceObj.py timing part: timing objective, pin caps, gradient balance and
// timing metric snapshot.

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/flows/gr_sizing.h>
#include <ecc_placeopt/ops/star_tdp/lcb_ff_clock.h>
#include <ecc_placeopt/ops/macro_exclusion/macro_exclusion_field.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/pin_weight_sum/pin_weight_sum.h>
#include <ecc_placeopt/ops/rc_timing/rc_timing.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/ops/timing_propagation/action_cell_aat.h>
#include <ecc_placeopt/ops/timing_propagation/discrete_actions.h>
#include <ecc_placeopt/ops/timing_propagation/timing_net_provider.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace ecc_placeopt {
namespace {

std::string trim_lower_str(const std::string& s) {
  auto b = std::find_if_not(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
  auto e = std::find_if_not(s.rbegin(), s.rend(), [](unsigned char c) { return std::isspace(c); }).base();
  std::string out = b < e ? std::string(b, e) : std::string();
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
  return out;
}

bool contains(const std::vector<std::string>& terms, const std::string& name) {
  return std::find(terms.begin(), terms.end(), name) != terms.end();
}

std::optional<double> opt_scalar(const torch::Tensor& t) {
  return t.defined() ? std::optional<double>(t.item<double>()) : std::nullopt;
}

}  // namespace

Params::Json TimingGradBalanceSummary::to_json() const {
  if (!populated) return Params::Json::object();
  Params::Json out{
      {"artifact", "timing_grad_balance"},
      {"artifact_version", 1},
      {"initialized", initialized},
      {"target_ratio", target_ratio},
      {"norm", "l1"},
  };
  if (evaluated) {
    out["wirelength_grad_norm"] = wirelength_grad_norm;
    out["timing_grad_norm"] = timing_grad_norm;
    out["timing_to_wirelength_grad_ratio"] =
        timing_to_wirelength_grad_ratio ? Params::Json(*timing_to_wirelength_grad_ratio) : Params::Json(nullptr);
    out["weight_raw"] = weight_raw ? Params::Json(*weight_raw) : Params::Json(nullptr);
    out["weight_applied"] = weight_applied;
    out["weight_clamped"] = weight_clamped;
    out["weighted_timing_to_wirelength_grad_ratio"] =
        weighted_timing_to_wirelength_grad_ratio ? Params::Json(*weighted_timing_to_wirelength_grad_ratio)
                                                 : Params::Json(nullptr);
  } else {
    out["weight_applied"] = weight_applied;
  }
  out["status"] = status;
  if (reset_reason) out["reset_reason"] = *reset_reason;
  if (iteration) out["iteration"] = *iteration;
  if (overflow) out["overflow"] = *overflow;
  if (lane) out["lane"] = *lane;
  if (enabled_terms) out["enabled_terms"] = *enabled_terms;
  if (timing_wns_coeff) out["timing_wns_coeff"] = *timing_wns_coeff;
  if (timing_tns_coeff) out["timing_tns_coeff"] = *timing_tns_coeff;
  return out;
}

double TimingObjectiveTerms::total_loss_value() const {
  return total_loss.defined() ? total_loss.item<double>() : 0.0;
}
std::optional<double> TimingObjectiveTerms::raw_timing() const { return opt_scalar(raw_terms[0]); }
std::optional<double> TimingObjectiveTerms::raw_slew_ns() const {
  auto v = opt_scalar(raw_terms[1]);
  return v ? std::optional<double>(*v / 1000.) : std::nullopt;
}
std::optional<double> TimingObjectiveTerms::raw_cap_pf() const {
  auto v = opt_scalar(raw_terms[2]);
  return v ? std::optional<double>(*v / 1000.) : std::nullopt;
}
std::optional<double> TimingObjectiveTerms::raw_leakage_mw() const { return opt_scalar(raw_terms[3]); }
double TimingObjectiveTerms::weighted_timing() const {
  return weighted_terms[0].defined() ? weighted_terms[0].item<double>() : 0.0;
}
double TimingObjectiveTerms::weighted_slew() const {
  return weighted_terms[1].defined() ? weighted_terms[1].item<double>() : 0.0;
}
double TimingObjectiveTerms::weighted_cap() const {
  return weighted_terms[2].defined() ? weighted_terms[2].item<double>() : 0.0;
}
double TimingObjectiveTerms::weighted_leakage() const {
  return weighted_terms[3].defined() ? weighted_terms[3].item<double>() : 0.0;
}
double TimingObjectiveTerms::hold_loss_value() const {
  return hold_loss.defined() ? hold_loss.item<double>() : 0.0;
}

Params::Json TimingObjectiveTerms::to_json() const {
  if (!valid) return Params::Json::object();
  const std::array<const char*, 4> names{"timing", "slew", "cap", "leakage"};
  Params::Json weights_json = Params::Json::object();
  Params::Json raw_json = Params::Json::object();
  Params::Json weighted_json = Params::Json::object();
  for (size_t i = 0; i < names.size(); ++i) {
    weights_json[names[i]] = weights[i];
    raw_json[names[i]] = raw_terms[i].defined() ? Params::Json(raw_terms[i].item<double>()) : Params::Json(nullptr);
    weighted_json[names[i]] = weighted_terms[i].defined() ? weighted_terms[i].item<double>() : 0.0;
  }
  Params::Json hold_json;
  if (hold_enabled) {
    hold_json = {{"enabled", true},
                 {"coefficients", {{"wns", hold_wns_coeff}, {"tns", hold_tns_coeff}}},
                 {"margin_ns", hold_margin_ns},
                 {"loss", hold_loss_value()}};
  } else {
    hold_json = {{"enabled", false},
                 {"coefficients", nullptr},
                 {"margin_ns", nullptr},
                 {"loss", hold_loss_value()}};
  }
  return {
      {"lane", to_string(lane)},
      {"coefficients", {{"wns", wns_coeff}, {"tns", tns_coeff}}},
      {"setup_margin_ns", setup_margin_ns},
      {"enabled_terms", enabled_terms},
      {"units", {{"timing", "loss_proxy"}, {"slew", "ps"}, {"cap", "fF"}, {"leakage", "mW"}}},
      {"weights", weights_json},
      {"raw_terms", raw_json},
      {"weighted_terms", weighted_json},
      {"critical_endpoint_pruning", critical_endpoint_pruning.to_json()},
      {"detached_zero_terms", detached_zero_terms},
      {"report_aligned_terms",
       {{"slew_violation_ns", raw_json["slew"].is_null() ? Params::Json(nullptr)
                                                         : Params::Json(raw_json["slew"].get<double>() / 1000.)},
        {"cap_violation_pF", raw_json["cap"].is_null() ? Params::Json(nullptr)
                                                       : Params::Json(raw_json["cap"].get<double>() / 1000.)},
        {"cap_violation_fF", raw_json["cap"]},
        {"leakage_mW", raw_json["leakage"]}}},
      {"hold", hold_json},
      {"total_loss", total_loss_value()},
      {"grad_balance", grad_balance.to_json()},
  };
}

void PlaceObj::initialize_timing_state() {
  timing_wns_coeff = cfg_.timing.timing_wns_coeff;
  timing_tns_coeff = cfg_.timing.timing_tns_coeff;
  hold_objective = flows::HoldObjective::from_config(cfg_);
  timing_grad_balance_target_ratio = cfg_.timing.timing_grad_balance_target_ratio;
  TORCH_CHECK(!(timing_grad_balance_target_ratio < 0.), "timing_grad_balance_target_ratio must be nonnegative");
  timing_grad_balance_summary = TimingGradBalanceSummary{};
  timing_grad_balance_summary.populated = true;
  timing_grad_balance_summary.status = timing_grad_balance_target_ratio > 0. ? "pending" : "disabled";
  timing_grad_balance_summary.initialized = timing_grad_balance_target_ratio <= 0.;
  timing_grad_balance_summary.target_ratio = timing_grad_balance_target_ratio;
  timing_grad_balance_summary.weight_applied = 1.;
  if (cfg_.timing.timing_grad_balance_weight) {
    auto state = timing_grad_balance_summary;
    state.status = "inherited";
    state.initialized = true;
    state.weight_applied = *cfg_.timing.timing_grad_balance_weight;
    apply_timing_grad_balance_state(state);
  }
  timing_slew_weight = cfg_.timing.timing_slew_weight;
  timing_cap_weight = cfg_.timing.timing_cap_weight;
  timing_leakage_weight = cfg_.timing.timing_leakage_weight;
  last_timing_objective_terms = TimingObjectiveTerms{};
  last_timing_objective_component_tensors = TimingObjectiveComponents{};
}

void PlaceObj::build_timing_ops() {
  TORCH_CHECK(!cfg_.timing.timing_obj_profile, "ecc-placeopt: timing_obj_profile artifacts are not migrated yet");
  TORCH_CHECK(!cfg_.timing.export_pin_violation_csv, "ecc-placeopt: export_pin_violation_csv artifacts are not migrated yet");
  const auto sizing_mode = cfg_.discrete.placement_sizing_mode;
  const bool need_surrogate_sizing = sizing_mode != PlacementSizingMode::PlaceOnly
      && cfg_.timing.timing_surrogate_mode != SurrogateMode::LutOnly
      && data_collections_.get_size_var().defined() && data_collections_.get_vt_var().defined();
  if (need_surrogate_sizing) {
    ECC_PLACEOPT_PROFILE_SCOPE("timing_ops.sizing_limit_cache");
    auto& d = data_collections_;
    sizing_limit_cache_ = std::make_shared<ops::SizingLimitCache>(
        d.conn.pin2node_map, d.sizing.inst_main_id, d.sizing.inst_libcell_offset, d.sizing.inst_is_sizeable,
        d.sizing.pin_2_libpin_offset, d.sizing.main_id_2_cell_id_start, d.sizing.cell_id_2_libpin_id_start,
        d.sizing.flat_libcell_info, cfg_.discrete.sizing_limit_profile);
    sizing_limit_cache_->warmup();
  }
  std::shared_ptr<ops::TimingPropagation> timing;
  {
    ECC_PLACEOPT_PROFILE_SCOPE("timing_ops.timing_propagation");
    timing = std::make_shared<ops::TimingPropagation>(data_collections_, cfg_);
  }
  if (need_surrogate_sizing) {
    auto& d = data_collections_;
    auto model = std::make_shared<ops::CellModeling>(
        d.sizing.flat_libcell_info, d.sizing.flat_libarc_info, d.arcs_luts, cfg_);
    auto owner = std::make_shared<ops::CellModelingTimingOwner>(
        std::move(model), d.conn.pin2node_map, d.sizing.inst_main_id, d.sizing.inst_is_sizeable,
        d.sizing.inst_size_init, d.sizing.inst_vt_init, d.sizing.flat_libarc_info.select(1, 3), false);
    timing->cell_modeling_timing_owner = std::move(owner);
    timing->surrogate_size_var_getter = [this] { return data_collections_.get_size_var(); };
    timing->surrogate_vt_var_getter = [this] { return data_collections_.get_vt_var(); };
  }
  op_collections_.timing_propagation_op = std::move(timing);
  if (data_collections_.hold_timing_data) {
    op_collections_.timing_propagation_op->hold_rc = std::make_unique<flows::HoldRC>(*data_collections_.hold_timing_data);
  }
  op_collections_.elmore_delay_op = std::make_shared<ops::RCTiming>(
      placedb_.r_unit, placedb_.c_unit, cfg_.geometry.scale_factor, placedb_.dbu);
  if (placedb_.gr_sizing) op_collections_.elmore_delay_op->frozen_gr = placedb_.gr_sizing->op;
  const bool should_build_star_tdp_runtime =
      flows::diff_tdp_enabled(cfg_)
      && cfg_.gp.global_place_flag
      && cfg_.gp.flow_kind != flows::FlowKind::STA
      && !placedb_.gr_sizing
      && flows::diff_tdp_uses_star_pin_pair(cfg_);
  if (should_build_star_tdp_runtime) {
    auto& d = data_collections_;
    const auto& rc = *op_collections_.elmore_delay_op;
    const auto external_pad_nets = placedb_.external_pad_net_ids();
    if (!external_pad_nets.empty()) {
      std::clog << "StarTdp excludes " << external_pad_nets.size() << " external port-to-PAD nets\n";
    }
    std::optional<ops::LcbFfClock> lcb_clock;
    if (cfg_.timing.star.lcb_ff_clock_enabled) {
      auto built_clk = ops::LcbFfClock::build(
          placedb_, d, static_cast<int64_t>(cfg_.geometry.ignore_net_degree),
          rc.r_unit, rc.c_unit, rc.scale_factor * rc.dbu);
      if (built_clk.has_leaf_clocks()) {
        std::clog << "StarTdp enabled LCB->FF leaf clock domain: leaf_nets="
                  << built_clk.leaf_net_ids().size()
                  << " leaf_pairs=" << built_clk.leaf_pair_count()
                  << " root_nets=" << built_clk.root_net_ids().size() << '\n';
        lcb_clock = std::move(built_clk);
      }
    }
    auto [filtered_net_arcs, filtered_net_arcs_start] = ops::filter_non_authoritative_timing_arcs(
        d.timing.net2driver_pin_map, d.timing.net_flat_arcs, d.timing.net_flat_arcs_start);
    star_tdp = std::make_shared<flows::StarTdp>(
        ops::StarPinPair(filtered_net_arcs, filtered_net_arcs_start, d.timing.net2driver_pin_map,
                        d.conn.pin2net_map, d.conn.flat_net2pin_start_map, cfg_.geometry.ignore_net_degree,
                        rc.r_unit, rc.c_unit, rc.scale_factor * rc.dbu, external_pad_nets),
        cfg_.timing.star, d.conn.pin2node_map, placedb_.num_nodes(), placedb_.num_movable_nodes(),
        std::move(lcb_clock), static_cast<double>(placedb_.row_height));
    if (cfg_.timing.star.macro_exclusion_enabled) {
      ops::MacroExclusionConfig me_cfg;
      me_cfg.reference_interval = cfg_.timing.star.history_reference_interval > 0.0
          ? cfg_.timing.star.history_reference_interval : 15.0;
      auto field = std::make_shared<ops::MacroExclusionField>(placedb_, d, d.pos, me_cfg);
      if (field->has_obstacles()) {
        macro_exclusion_field = std::move(field);
      }
    }
  }
}

double PlaceObj::current_star_base_stiffness() {
  const int64_t m = placedb_.num_movable_nodes();
  if (m <= 0) return 0.0;
  if (!star_base_stiffness_stats_) {
    torch::NoGradGuard guard;
    auto& d = data_collections_;
    double mean_pin_w = 0.0;
    if (op_collections_.pws_op && d.conn.net_weights.defined()) {
      mean_pin_w = (*op_collections_.pws_op)(d.conn.net_weights).narrow(0, 0, m)
          .detach().to(torch::kFloat32).mean().item<double>();
    } else if (d.geom.pin_weights.defined()) {
      mean_pin_w = d.geom.pin_weights.narrow(0, 0, m).detach().to(torch::kFloat32).mean().item<double>();
    }
    const double mean_area = d.geom.node_areas.defined()
        ? d.geom.node_areas.narrow(0, 0, m).detach().to(torch::kFloat32).mean().item<double>()
        : 0.0;
    if (!std::isfinite(mean_pin_w) || !std::isfinite(mean_area)) return 0.0;
    star_base_stiffness_stats_ = std::make_pair(std::max(mean_pin_w, 0.0), std::max(mean_area, 0.0));
  }
  const auto [mean_pin_w, mean_area] = *star_base_stiffness_stats_;
  double rho = 0.0;
  if (density_weight.defined()) {
    rho = density_weight.detach().to(torch::kFloat32).mean().item<double>();
    if (!std::isfinite(rho) || rho < 0.0) rho = 0.0;
  }
  double alpha = (precondition && std::isfinite(precondition->alpha) && precondition->alpha >= 0.0)
      ? precondition->alpha : 1.0;
  return std::max(mean_pin_w + alpha * rho * mean_area, 1e-12);
}

void PlaceObj::refresh_macro_exclusion_pulls(const torch::Tensor& pos, int64_t iteration) {
  if (!macro_exclusion_field || !macro_exclusion_field->has_obstacles() || !star_tdp || !star_tdp->active()) return;
  torch::NoGradGuard guard;
  const auto& d = data_collections_;
  torch::Tensor p_wl;
  if (op_collections_.pws_op && d.conn.net_weights.defined()) {
    p_wl = (*op_collections_.pws_op)(d.conn.net_weights);
  } else if (d.geom.pin_weights.defined()) {
    p_wl = d.geom.pin_weights;
  } else {
    p_wl = d.geom.num_pins_in_nodes;
  }
  const auto pin_pos = (*op_collections_.pin_pos_op)(pos.detach());
  macro_exclusion_field->refresh_criticality_pulls(
      *star_tdp, op_collections_.timing_propagation_op.get(), pos.detach(), pin_pos, p_wl,
      op_collections_.wirelength_op,
      [this](const torch::Tensor& p) { return (*op_collections_.pin_pos_op)(p); },
      gamma.item<double>(), iteration);
}

ops::TimingMetrics PlaceObj::refresh_star_tdp(const torch::Tensor& pos, int64_t iteration, double overflow_value,
                                              double predicted_next_steps) {
  ECC_PLACEOPT_PROFILE_SCOPE("star.refresh");
  torch::NoGradGuard guard;
  star_step_iteration_ = iteration;
  auto& d = data_collections_;
  auto& timing = *op_collections_.timing_propagation_op;
  const auto pin_pos = (*op_collections_.pin_pos_op)(pos);
  auto caps = pin_caps_op(d.sizing.inst_libcell_offset, d);
  for (auto& cap : caps) cap = cap.detach().to(pin_pos.device(), pin_pos.scalar_type());
  const bool need_teacher = star_tdp->needs_teacher_rc(caps, overflow_value);
  std::optional<ops::RCValues> teacher;
  std::optional<ops::ExactEgrStarTdpCalibration> egr_cal;
  if (need_teacher) {
    ECC_PLACEOPT_PROFILE_SCOPE("star.refresh.teacher_rc");
    const auto& original_rc = *op_collections_.elmore_delay_op;
    ops::RCTiming rc(original_rc.r_unit, original_rc.c_unit, original_rc.scale_factor, original_rc.dbu);
    const auto geom = timing_geometry_for_pos(pos);
    teacher = rc.forward(geom.new_x, geom.new_y, d.conn.net_flat_topo_sort,
        d.conn.net_flat_topo_sort_start, d.conn.pin_fa, d.conn.flat_pin_to_start,
        d.conn.flat_pin_to, d.conn.flat_pin_from, caps[0].to(geom.new_x.device()),
        caps[1].to(geom.new_x.device()), caps[2].to(geom.new_x.device()));
    if (cfg_.timing.star.exact_egr_rc_calibration && !placedb_.gr_sizing &&
        star_tdp->should_resample_exact_egr(placedb_.num_nets(), overflow_value)) {
      auto cal = ops::compute_exact_egr_star_tdp_calibration(cfg_, placedb_, pin_pos, caps, *teacher);
      if (cal.active) {
        teacher = cal.teacher_rc;
        egr_cal = std::move(cal);
      }
    }
  }
  auto metrics = star_tdp->refresh(pos, pin_pos, caps, teacher ? &*teacher : nullptr,
      op_collections_.steiner_topo_op.get(), timing,
      [this](const torch::Tensor& p) { return (*op_collections_.pin_pos_op)(p); }, op_collections_.wirelength_op,
      gamma.item<double>(), overflow_value, iteration, timing_wns_coeff, timing_tns_coeff,
      current_star_base_stiffness(), predicted_next_steps,
      egr_cal ? &egr_cal->seg_rc_cal : nullptr);
  if (macro_exclusion_field && macro_exclusion_field->has_obstacles()
      && macro_exclusion_field->compute_beta(overflow_value, iteration, star_tdp->first_refresh_iteration()) > 0.0) {
    refresh_macro_exclusion_pulls(pos, iteration);
  }
  return metrics;
}

void PlaceObj::begin_star_step(const torch::Tensor& pos, double alpha, int64_t iteration) {
  if (iteration >= 0) star_step_iteration_ = iteration;
  if (!star_tdp || !star_tdp->active()) return;
  torch::NoGradGuard guard;
  star_tdp->update_stiffness_sync(current_star_base_stiffness());
  if (!cfg_.timing.star.curvature) return;
  star_step_alpha_ = alpha;
  star_step_curvature_ = star_tdp->curvature((*op_collections_.pin_pos_op)(pos.detach()), gamma.item<double>(), alpha);
  if (macro_exclusion_field && macro_exclusion_field->has_obstacles() && overflow.defined() && overflow.numel() > 0) {
    const double ov = overflow.detach().mean().item<double>();
    if (macro_exclusion_field->compute_beta(ov, star_step_iteration_, star_tdp->first_refresh_iteration()) > 0.0) {
      refresh_macro_exclusion_pulls(pos, star_step_iteration_);
      const auto h_macro = macro_exclusion_field->diagonal_hessian(
          pos.detach(), ov, star_step_iteration_, star_tdp->first_refresh_iteration(), star_tdp->sync_multiplier());
      if (h_macro.defined()) {
        star_step_curvature_ = star_step_curvature_.defined()
            ? (star_step_curvature_ + alpha * h_macro)
            : (alpha * h_macro);
      }
    }
  }
}

void PlaceObj::end_star_step(const torch::Tensor& u, const torch::Tensor& v) {
  if (!star_step_curvature_.defined()) return;
  if (cfg_.timing.star.momentum_transport) {
    torch::NoGradGuard guard;
    star_tdp->transport_momentum(u, v, precondition->build_precondition(density_weight),
        star_step_curvature_, star_step_alpha_);
  }
  star_step_curvature_ = torch::Tensor();
}

torch::Tensor PlaceObj::star_curvature(const torch::Tensor& pos) const {
  if (!star_tdp || !star_tdp->active() || !cfg_.timing.star.curvature) return {};
  if (star_step_curvature_.defined()) return star_step_curvature_;
  torch::NoGradGuard guard;
  return star_tdp->curvature((*op_collections_.pin_pos_op)(pos.detach()), gamma.item<double>(), 1.);
}

std::vector<std::string> PlaceObj::timing_objective_lane_enabled_terms() const {
  switch (cfg_.timing.timing_objective_lane) {
    case TimingObjectiveLane::TimingSlew:
      return {"timing", "slew"};
    case TimingObjectiveLane::TimingCap:
      return {"timing", "cap"};
    case TimingObjectiveLane::TimingSlewCap:
    case TimingObjectiveLane::Full:
      return {"timing", "slew", "cap"};
    case TimingObjectiveLane::TimingSlewCapLeakage:
      return {"timing", "slew", "cap", "leakage"};
    case TimingObjectiveLane::TimingOnly:
      return {"timing"};
  }
  return {"timing"};
}

TimingGeometry PlaceObj::timing_geometry_for_pos(const torch::Tensor& pos) {
  if (placedb_.gr_sizing) {
    auto pins = (*op_collections_.pin_pos_op)(pos);
    auto xy = pins.chunk(2);
    return {pins, pins, xy[0], xy[1]};
  }
  auto& topo = *op_collections_.steiner_topo_op;
  const bool cacheable = torch::GradMode::is_enabled() && pos.requires_grad();
  if (cacheable && timing_geometry_cache_ && timing_geometry_cache_->pos.is_same(pos)
      && timing_geometry_cache_->position_version == pos._version()
      && timing_geometry_cache_->topology_generation == topo.topology_generation) {
    return timing_geometry_cache_->geometry;
  }
  auto pin_pos = (*op_collections_.pin_pos_op)(pos);
  auto input = pin_pos.is_cuda() ? pin_pos : pin_pos.cpu().contiguous();
  auto coordinates = topo(input);
  TimingGeometry result{pin_pos, input, coordinates[0], coordinates[1]};
  if (cacheable) timing_geometry_cache_ = TimingGeometryCache{pos, pos._version(), topo.topology_generation, result};
  return result;
}

void PlaceObj::clear_timing_geometry_cache() { timing_geometry_cache_.reset(); }

torch::Tensor PlaceObj::timing_rc_cap_input_tensor(const torch::Tensor& cap) const {
  if (active_discrete_action_context) return cap;
  return cfg_.timing.production_fast_loop && !contains(timing_objective_lane_enabled_terms(), "cap")
    && runtime_env().detach_timing_rc_cap_inputs ? cap.detach() : cap;
}

std::pair<torch::Tensor, torch::Tensor> PlaceObj::action_target_pin_ids(const ops::DiscreteActionContext& context,
                                                                       int64_t action) const {
  const auto& d = data_collections_;
  const auto device = context.beta.device();
  auto nodes = d.conn.pin2node_map.to(device, torch::kLong);
  auto offsets = d.sizing.pin_2_libpin_offset.to(device, torch::kLong);
  auto safe_nodes = nodes.clamp(0, std::max<int64_t>(context.target_cell_ids.size(0) - 1, 0));
  auto cells = context.target_cell_ids.index({safe_nodes, action}).to(torch::kLong);
  auto starts = d.sizing.cell_id_2_libpin_id_start.to(device, torch::kLong);
  auto safe_cells = cells.clamp(0, std::max<int64_t>(starts.numel() - 2, 0));
  auto pins = starts.index({safe_cells}) + offsets;
  auto valid = (nodes >= 0) & (offsets >= 0) & (cells >= 0);
  valid &= cells + 1 < starts.numel();
  valid &= (pins >= 0) & (pins < starts.index({safe_cells + 1}));
  valid &= context.valid_instances.index({safe_nodes, action});
  return {pins, valid};
}

void PlaceObj::invalidate_action_instances(ops::DiscreteActionContext& context, int64_t action, const torch::Tensor& invalid_pins) const {
  if (!invalid_pins.any().item<bool>()) return;
  auto nodes = data_collections_.conn.pin2node_map.to(context.beta.device(), torch::kLong);
  nodes = nodes.index({invalid_pins.to(nodes.device())});
  nodes = nodes.index({(nodes >= 0) & (nodes < context.valid_instances.size(0))});
  if (nodes.numel()) context.valid_instances.index_put_({nodes, action}, false);
}

std::pair<torch::Tensor, torch::Tensor> PlaceObj::apply_discrete_action_limits(torch::Tensor slew_limits, torch::Tensor cap_limits) const {
  auto* context = active_discrete_action_context;
  if (!context) return {slew_limits, cap_limits};
  const auto& d = data_collections_;
  const auto device = context->beta.device();
  auto safe_nodes = d.conn.pin2node_map.to(device, torch::kLong).clamp(0, std::max<int64_t>(context->beta.size(0) - 1, 0));
  auto interpolate = [&](torch::Tensor limits, const torch::Tensor& raw_table) {
    if (!limits.defined()) return limits;
    limits = limits.to(device);
    auto table = raw_table.to(device);
    auto result = limits;
    for (int64_t a = 0; a < context->beta.size(1); ++a) {
      auto [ids, valid] = action_target_pin_ids(*context, a);
      auto safe = ids.clamp(0, std::max<int64_t>(table.numel() - 1, 0));
      auto target = table.index({safe});
      auto in_bounds = valid & (ids >= 0) & (ids < table.numel());
      auto finite = torch::isfinite(target);
      invalidate_action_instances(*context, a, in_bounds & ~finite);
      valid = in_bounds & finite;
      auto weight = context->beta.index({safe_nodes, a}) * valid.to(context->beta.scalar_type());
      result = result + weight * torch::nan_to_num(target - limits);
    }
    return result;
  };
  slew_limits = interpolate(slew_limits, d.sizing.flat_lib_pin_slew_limit);
  cap_limits = interpolate(cap_limits, d.sizing.flat_lib_pin_cap_limit);
  return {slew_limits, cap_limits};
}

torch::Tensor PlaceObj::get_total_leakage_tensor() const {
  const auto& d = data_collections_;
  auto* context = active_discrete_action_context;
  if (d.sizing.flat_libcell_leakage.defined()
      && (context || cfg_.discrete.timing_action_gradient_mode == ActionGradientMode::LutAction)) {
    const auto device = context ? context->beta.device() : d.sizing.flat_libcell_leakage.device();
    auto leakage = d.sizing.flat_libcell_leakage.to(device);
    auto cells = d.sizing.inst_cell_id.to(device, torch::kLong);
    auto safe = cells.clamp(0, std::max<int64_t>(leakage.numel() - 1, 0));
    auto valid = (cells >= 0) & (cells < leakage.numel());
    auto selected = leakage.index({safe});
    auto base = torch::where(valid, selected, torch::zeros_like(selected));
    if (!context) return base.clamp_min(0.).sum();
    auto total = base;
    for (int64_t a = 0; a < context->beta.size(1); ++a) {
      auto targets = context->target_cell_ids.to(device).select(1, a).to(torch::kLong);
      auto target = leakage.index({targets.clamp(0, std::max<int64_t>(leakage.numel() - 1, 0))}).to(base.scalar_type());
      auto delta = torch::where(context->valid_instances.to(device).select(1, a), target - base, torch::zeros_like(target));
      total = total + context->beta.to(device).select(1, a) * torch::nan_to_num(delta);
    }
    return total.clamp_min(0.).sum();
  }
  return d.sizing.inst_leakage_init.defined()
      ? d.sizing.inst_leakage_init.to(torch::kFloat32).clamp_min(0.).sum()
      : torch::Tensor();
}

ops::TimingMetrics PlaceObj::timing_obj(const torch::Tensor& pos, const std::optional<std::string>& surrogate_mode,
                                        ops::DiscreteActionContext* discrete_action_context) {
  ECC_PLACEOPT_PROFILE_SCOPE("timing.objective");
  TORCH_CHECK(op_collections_.timing_propagation_op && op_collections_.elmore_delay_op,
              "timing_obj requires with_sta timing operators");
  auto& timing = *op_collections_.timing_propagation_op;
  active_timing_surrogate_mode_ = surrogate_mode ? trim_lower_str(*surrogate_mode)
                                                 : std::string(to_string(cfg_.timing.timing_surrogate_mode));
  active_discrete_action_context = timing.active_discrete_action_context = discrete_action_context;
  struct ClearAction {
    PlaceObj& model; ops::TimingPropagation& timing;
    ~ClearAction() { model.active_discrete_action_context = timing.active_discrete_action_context = nullptr; }
  } clear_action{*this, timing};
  const bool fast = cfg_.timing.production_fast_loop;
  const auto enabled = timing_objective_lane_enabled_terms();
  const bool previous_top = timing.log_top_violations, previous_stage = timing.log_stage_progress;
  const bool previous_shape = timing.log_violation_shape_mismatch;
  timing.log_top_violations = timing.log_stage_progress = timing.log_violation_shape_mismatch = !fast;
  auto geometry = timing_geometry_for_pos(pos);
  auto bases = pin_caps_op(data_collections_.sizing.inst_libcell_offset, data_collections_);
  debug_last_pin_caps_base = bases[0].detach();
  debug_last_pin_rcaps_base = bases[1].detach();
  debug_last_pin_fcaps_base = bases[2].detach();
  for (auto& base : bases) {
    base = timing_rc_cap_input_tensor(base.to(geometry.new_x.device()));
  }
  auto& d = data_collections_;
  auto rc = placedb_.gr_sizing ? op_collections_.elmore_delay_op->forward(bases[0], bases[1], bases[2])
    : op_collections_.elmore_delay_op->forward(geometry.new_x, geometry.new_y,
    d.conn.net_flat_topo_sort, d.conn.net_flat_topo_sort_start, d.conn.pin_fa, d.conn.flat_pin_to_start,
    d.conn.flat_pin_to, d.conn.flat_pin_from, bases[0], bases[1], bases[2]);
  std::string mode = active_timing_surrogate_mode_;
  if (discrete_action_context && cfg_.discrete.timing_action_pin_cap_gradient) {
    discrete_action_context->rc_includes_action_cap = true;
  }
  std::optional<flows::EarlyRCInputs> early_rc;
  if (timing.hold_rc) early_rc = timing.hold_rc->evaluate(*this, geometry.new_x, geometry.new_y, bases[0]);
  auto provider = timing.candidate_timing_provider;
  if (provider && cfg_.discrete.buffering_segment_live_geometry) {
    const auto& rc_op = *op_collections_.elmore_delay_op;
    provider->bind_live_geometry({geometry.new_x, geometry.new_y, {bases[1], bases[2]},
        rc_op.r_unit, rc_op.c_unit, rc_op.scale_factor, rc_op.dbu,
        op_collections_.steiner_topo_op->topology_generation});
  }
  struct ClearProviderGeometry {
    std::shared_ptr<ops::TimingNetProvider> provider;
    ~ClearProviderGeometry() { if (provider) provider->clear_live_geometry(); }
  } clear_provider_geometry{provider};
  auto metrics = timing.forward({rc.delays[1], rc.delays[2]}, {rc.impulses[1], rc.impulses[2]}, {rc.loads[1], rc.loads[2]}, mode,
    early_rc ? &*early_rc : nullptr);
  if (discrete_action_context) ops::refresh_action_valid_instances(*discrete_action_context);
  const int64_t interval = cfg_.timing.timing_artifact_write_interval.value_or(fast ? 0 : 1);
  if (!fast || (interval > 0 && invoke_timing_count % interval == 0)) {
    d.timing.pin_slack = timing.get_pin_slack();
  }
  if (interval > 0 && invoke_timing_count % interval == 0) {
    auto payload = timing.build_critical_endpoint_pruning_artifact(invoke_timing_count);
    if (!payload.is_null() && !cfg_.io.result_dir.empty()) {
      std::filesystem::path directory = cfg_.io.result_dir;
      std::filesystem::create_directories(directory);
      std::ofstream stream(directory / (cfg_.io.base_design_name + "_critical_endpoint_pruning_latest.json"));
      stream.exceptions(std::ios::failbit | std::ios::badbit);
      stream << payload.dump(2) << '\n';
    }
  }
  const bool reuse_zero_slew = fast && !contains(enabled, "slew")
    && !runtime_env().disable_reuse_zero_slew_aux && timing.last_total_slew_violation
    && std::abs(*timing.last_total_slew_violation) == 0.;
  torch::Tensor slew_limits, limits;
  if (sizing_limit_cache_ && active_timing_surrogate_mode_ != "lut_only"
      && d.get_size_var().defined() && d.get_vt_var().defined()) {
    auto sized_limits = sizing_limit_cache_->compute(
        {d.sizing.flat_lib_pin_slew_limit, d.sizing.flat_lib_pin_cap_limit},
        d.get_size_var(), d.get_vt_var(), inst_pins_mask);
    TORCH_CHECK(sized_limits.size() == 2, "sizing-limit cache returned an invalid limit property count");
    slew_limits = reuse_zero_slew ? torch::Tensor() : std::move(sized_limits[0]);
    limits = std::move(sized_limits[1]);
  } else {
    const auto& slew_table = d.sizing.flat_lib_pin_slew_limit;
    const auto& cap_table = d.sizing.flat_lib_pin_cap_limit;
    slew_limits = reuse_zero_slew ? torch::Tensor() : slew_table.index({pin2libpin_flat_ids.to(slew_table.device())});
    limits = cap_table.index({pin2libpin_flat_ids.to(cap_table.device())});
  }
  std::tie(slew_limits, limits) = apply_discrete_action_limits(slew_limits, limits);
  if (reuse_zero_slew) {
    timing.last_total_slew_violation_tensor = timing.last_total_slew_violation_tensor.defined()
      ? timing.last_total_slew_violation_tensor.detach() * 0. : torch::zeros({}, torch::kFloat32);
    timing.last_total_slew_violation = 0.;
  } else {
    timing.last_total_slew_violation_tensor = timing.get_total_slew_violation_tensor(inst_pins_mask, slew_limits);
    timing.last_total_slew_violation = timing.last_total_slew_violation_tensor.detach().item<double>() / 1000.;
  }
  timing.last_total_cap_violation_tensor = timing.get_total_cap_violation_tensor(output_pin_mask, limits);
  timing.last_total_cap_violation = timing.last_total_cap_violation_tensor.detach().item<double>() / 1000.;
  if (!fast || contains(enabled, "leakage")) {
    timing.last_total_leakage_tensor = get_total_leakage_tensor();
  } else if (timing.last_total_leakage) {
    timing.last_total_leakage_tensor = torch::scalar_tensor(*timing.last_total_leakage, pos.options().requires_grad(false));
  } else {
    timing.last_total_leakage_tensor = d.sizing.inst_leakage_init.defined()
      ? d.sizing.inst_leakage_init.to(torch::kFloat32).clamp_min(0.).sum().detach()
      : torch::Tensor();
  }
  timing.last_total_leakage = timing.last_total_leakage_tensor.defined()
    ? std::optional<double>(timing.last_total_leakage_tensor.detach().item<double>()) : std::nullopt;
  timing.log_top_violations = previous_top; timing.log_stage_progress = previous_stage;
  timing.log_violation_shape_mismatch = previous_shape;
  ++invoke_timing_count;
  return metrics;
}

torch::Tensor PlaceObj::timing_loss(const ops::TimingMetrics& metrics) {
  return timing_objective_term_components(metrics.wns, metrics.tns);
}

bool PlaceObj::timing_grad_balance_scales_term(const std::string& term_name) const {
  if (term_name == "timing") return true;
  if (timing_grad_balance_summary.enabled_terms) {
    return contains(*timing_grad_balance_summary.enabled_terms, term_name);
  }
  if (cfg_.discrete.placement_sizing_mode != PlacementSizingMode::SizeOnly) {
    return contains(timing_objective_lane_enabled_terms(), term_name);
  }
  return false;
}

torch::Tensor PlaceObj::timing_objective_term_components(const torch::Tensor& full_wns, const torch::Tensor& full_tns) {
  auto enabled = timing_objective_lane_enabled_terms();
  const auto* timing = op_collections_.timing_propagation_op.get();
  auto selected_wns = full_wns, selected_tns = full_tns;
  ops::CriticalEndpointPruningSelection pruning;
  pruning.mode = to_string(cfg_.timing.critical_endpoint_pruning_mode);
  pruning.full_endpoint_wns_ps = full_wns.detach();
  pruning.full_endpoint_tns_ps = full_tns.detach();
  if (timing) std::tie(selected_wns, selected_tns, pruning) = timing->select_critical_endpoint_timing(full_wns, full_tns);

  auto timing_term = -(timing_wns_coeff * selected_wns + timing_tns_coeff * selected_tns);
  auto zero = timing_term * 0.;
  auto tensor_or_scalar = [&](const torch::Tensor& tensor, std::optional<double> scalar, double default_scale) {
    if (tensor.defined()) return tensor;
    const auto opts = data_collections_.pos.defined()
                          ? data_collections_.pos.options().requires_grad(false)
                          : torch::TensorOptions().dtype(torch::kFloat32);
    return scalar ? torch::scalar_tensor(*scalar * default_scale, opts) : torch::Tensor();
  };
  std::array<torch::Tensor, 4> raw{timing_term, {}, {}, {}};
  std::array<std::optional<double>, 4> scalars;
  if (timing) {
    scalars = {std::nullopt, timing->last_total_slew_violation, timing->last_total_cap_violation, timing->last_total_leakage};
    raw[1] = tensor_or_scalar(timing->last_total_slew_violation_tensor, scalars[1], 1000.0);
    raw[2] = tensor_or_scalar(timing->last_total_cap_violation_tensor, scalars[2], 1000.0);
    raw[3] = tensor_or_scalar(timing->last_total_leakage_tensor, scalars[3], 1.0);
  }
  const std::array<std::string, 4> names{"timing", "slew", "cap", "leakage"};
  const std::array<double, 4> base_weights{1.0, timing_slew_weight, timing_cap_weight, timing_leakage_weight};
  std::array<double, 4> weights{};
  for (size_t i = 0; i < names.size(); ++i) {
    weights[i] = timing_grad_balance_scales_term(names[i])
                     ? base_weights[i] * timing_grad_balance_weight
                     : base_weights[i];
  }
  std::vector<std::string> detached;
  auto total = zero;

  TimingObjectiveTerms terms;
  terms.valid = true;
  terms.lane = cfg_.timing.timing_objective_lane;
  terms.wns_coeff = timing_wns_coeff;
  terms.tns_coeff = timing_tns_coeff;
  terms.setup_margin_ns = cfg_.timing.timing_setup_margin_ns;
  terms.enabled_terms = enabled;
  terms.weights = weights;
  terms.critical_endpoint_pruning = std::move(pruning);
  terms.grad_balance = timing_grad_balance_summary;

  std::array<torch::Tensor, 4> live_components;
  for (size_t i = 0; i < names.size(); ++i) {
    const auto& name = names[i];
    if (raw[i].defined()) terms.raw_terms[i] = raw[i].detach();
    torch::Tensor weighted = zero;
    if (raw[i].defined()) {
      auto value = raw[i].to(timing_term.device(), timing_term.scalar_type());
      if (i && cfg_.timing.production_fast_loop
          && (scalars[i] ? std::abs(*scalars[i]) == 0. : value.detach().abs().item<double>() == 0.)) {
        value = value.detach();
        detached.push_back(name);
      }
      if (i == 0 || contains(enabled, name)) {
        weighted = value * weights[i];
        total = total + weighted;
      } else {
        weighted = value * 0.;
      }
    }
    terms.weighted_terms[i] = weighted.detach();
    live_components[i] = weighted;
  }
  terms.detached_zero_terms = std::move(detached);

  auto hold_term = zero;
  if (hold_objective) {
    TORCH_CHECK(op_collections_.timing_propagation_op, "hold objective requires the timing propagation operator");
    hold_term = hold_objective->loss(op_collections_.timing_propagation_op->last_evaluation)
                    .to(total.device(), total.scalar_type());
    total = total + hold_term;
    terms.hold_enabled = true;
    terms.hold_wns_coeff = hold_objective->wns;
    terms.hold_tns_coeff = hold_objective->tns;
    terms.hold_margin_ns = hold_objective->margin_ps / 1000.;
  }
  terms.hold_loss = hold_term.detach();
  terms.total_loss = total.detach();

  last_timing_objective_terms = std::move(terms);
  last_timing_objective_component_tensors = {
      live_components[0], live_components[1], live_components[2], live_components[3], hold_term};
  return total;
}

std::pair<torch::Tensor, torch::Tensor> PlaceObj::pin_2_libpin_ids(
    const torch::Tensor& inst_libcell_offset, const PlaceDataCollection& d) {
  const auto& nodes = d.conn.pin2node_map;
  auto main_ids = d.sizing.inst_main_id.index({nodes});
  auto offsets = d.sizing.pin_2_libpin_offset.to(nodes.device());
  auto mask = (main_ids >= 0) & (offsets >= 0);
  if (!mask.numel()) {
    return {mask, torch::empty({0}, d.sizing.cell_id_2_libpin_id_start.options())};
  }
  auto active_nodes = nodes.index({mask});
  if (!active_nodes.numel()) {
    return {mask, torch::empty({0}, d.sizing.cell_id_2_libpin_id_start.options())};
  }
  auto cells = d.sizing.main_id_2_cell_id_start.index({main_ids.index({mask})}) +
               inst_libcell_offset.index({active_nodes}).to(torch::kLong);
  auto ids = d.sizing.cell_id_2_libpin_id_start.index({cells}) + offsets.index({mask});
  return {mask, ids};
}

PinCaps PlaceObj::pin_caps_from_offsets(const torch::Tensor& inst_libcell_offset, const PlaceDataCollection& d) {
  auto ids = torch::zeros({d.conn.pin2node_map.size(0)}, d.sizing.cell_id_2_libpin_id_start.options());
  auto caps = torch::zeros({d.conn.pin2node_map.size(0)}, d.sizing.flat_lib_pin_cap.options());
  auto rcaps = torch::zeros_like(caps), fcaps = torch::zeros_like(caps);
  auto [mask, active_ids] = pin_2_libpin_ids(inst_libcell_offset, d);
  auto active_caps = d.sizing.flat_lib_pin_cap.index({active_ids});
  auto active_rcaps = d.sizing.flat_lib_pin_rcap.index({active_ids});
  auto active_fcaps = d.sizing.flat_lib_pin_fcap.index({active_ids});
  ids.index_put_({mask}, active_ids);
  caps.index_put_({mask}, active_caps);
  rcaps.index_put_({mask}, active_rcaps);
  fcaps.index_put_({mask}, active_fcaps);
  return {ids, mask, caps, rcaps, fcaps};
}

std::array<torch::Tensor, 3> PlaceObj::pin_caps_op(const torch::Tensor& inst_libcell_offset,
                                                 const PlaceDataCollection& d) {
  const auto offset_id = TensorIdentity::capture(inst_libcell_offset);
  const auto main_id_id = TensorIdentity::capture(d.sizing.inst_main_id);
  const auto pin2node_id = TensorIdentity::capture(d.conn.pin2node_map);
  const auto cap_table_id = TensorIdentity::capture(d.sizing.flat_lib_pin_cap);
  const auto pin_2_libpin_offset_id = TensorIdentity::capture(d.sizing.pin_2_libpin_offset);
  const auto main_2_cell_start_id = TensorIdentity::capture(d.sizing.main_id_2_cell_id_start);
  const auto cell_2_libpin_start_id = TensorIdentity::capture(d.sizing.cell_id_2_libpin_id_start);
  const auto rcap_table_id = TensorIdentity::capture(d.sizing.flat_lib_pin_rcap);
  const auto fcap_table_id = TensorIdentity::capture(d.sizing.flat_lib_pin_fcap);
  if (!base_pin_caps_cache_ || base_pin_caps_cache_->offset_id != offset_id
      || base_pin_caps_cache_->main_id_id != main_id_id
      || base_pin_caps_cache_->pin2node_id != pin2node_id
      || base_pin_caps_cache_->cap_table_id != cap_table_id
      || base_pin_caps_cache_->pin_2_libpin_offset_id != pin_2_libpin_offset_id
      || base_pin_caps_cache_->main_2_cell_start_id != main_2_cell_start_id
      || base_pin_caps_cache_->cell_2_libpin_start_id != cell_2_libpin_start_id
      || base_pin_caps_cache_->rcap_table_id != rcap_table_id
      || base_pin_caps_cache_->fcap_table_id != fcap_table_id) {
    base_pin_caps_cache_ = BasePinCapsCache{
        offset_id, main_id_id, pin2node_id, cap_table_id,
        pin_2_libpin_offset_id, main_2_cell_start_id, cell_2_libpin_start_id,
        rcap_table_id, fcap_table_id, pin_caps_from_offsets(inst_libcell_offset, d)};
  }
  PinCaps result{
      base_pin_caps_cache_->value.pin2libpin_flat_ids,
      base_pin_caps_cache_->value.inst_pins_mask,
      base_pin_caps_cache_->value.pin_cap_base.clone(),
      base_pin_caps_cache_->value.pin_rcap_base.clone(),
      base_pin_caps_cache_->value.pin_fcap_base.clone()};
  pin2libpin_flat_ids = result.pin2libpin_flat_ids;
  inst_pins_mask = result.inst_pins_mask;
  if (sizing_limit_cache_ && active_timing_surrogate_mode_ != "lut_only"
      && d.get_size_var().defined() && d.get_vt_var().defined()) {
    auto sized = sizing_limit_cache_->compute_candidate_properties(
        {d.sizing.flat_lib_pin_cap, d.sizing.flat_lib_pin_rcap, d.sizing.flat_lib_pin_fcap},
        d.get_size_var(), d.get_vt_var(), inst_pins_mask);
    TORCH_CHECK(sized.size() == 3, "sizing-limit cache returned an invalid candidate pin-cap property count");
    result.pin_cap_base = std::move(sized[0]);
    result.pin_rcap_base = std::move(sized[1]);
    result.pin_fcap_base = std::move(sized[2]);
  }
  if (auto* context = active_discrete_action_context; context && cfg_.discrete.timing_action_pin_cap_gradient) {
    std::array<torch::Tensor, 3> caps{result.pin_cap_base, result.pin_rcap_base, result.pin_fcap_base};
    std::array<torch::Tensor, 3> tables{d.sizing.flat_lib_pin_cap, d.sizing.flat_lib_pin_rcap, d.sizing.flat_lib_pin_fcap};
    const auto device = context->beta.device();
    std::array<torch::Tensor, 3> current, out;
    for (int i = 0; i < 3; ++i) { current[i] = caps[i].to(device); tables[i] = tables[i].to(device); out[i] = current[i]; }
    auto nodes = d.conn.pin2node_map.to(device, torch::kLong);
    auto safe_nodes = nodes.clamp(0, std::max<int64_t>(context->beta.size(0) - 1, 0));
    for (int64_t a = 0; a < context->beta.size(1); ++a) {
      auto [pins, valid] = action_target_pin_ids(*context, a);
      std::array<torch::Tensor, 3> targets;
      auto in_bounds = valid & (pins >= 0);
      for (int i = 0; i < 3; ++i) {
        targets[i] = tables[i].index({pins.clamp(0, std::max<int64_t>(tables[i].numel() - 1, 0))});
        in_bounds &= pins < tables[i].numel();
      }
      auto finite = torch::stack({torch::isfinite(targets[0]), torch::isfinite(targets[1]), torch::isfinite(targets[2])}).all(0);
      invalidate_action_instances(*context, a, in_bounds & ~finite);
      auto weight = context->beta.index({safe_nodes, a}) * (in_bounds & finite).to(context->beta.scalar_type());
      for (int i = 0; i < 3; ++i) out[i] = out[i] + weight * torch::nan_to_num(targets[i] - current[i]);
    }
    result.pin_cap_base = out[0]; result.pin_rcap_base = out[1]; result.pin_fcap_base = out[2];
    inst_pins_mask = inst_pins_mask.to(result.pin_cap_base.device());
  }
  output_pin_mask = inst_pins_mask & (result.pin_cap_base == 0);
  auto endpoints = d.timing.end_points.to(result.pin_cap_base.device());
  auto outcaps = d.timing.outcaps.to(result.pin_cap_base.device());
  result.pin_cap_base.index_put_({endpoints}, result.pin_cap_base.index({endpoints}) + outcaps);
  result.pin_rcap_base.index_put_({endpoints}, result.pin_rcap_base.index({endpoints}) + outcaps);
  result.pin_fcap_base.index_put_({endpoints}, result.pin_fcap_base.index({endpoints}) + outcaps);
  return {result.pin_cap_base, result.pin_rcap_base, result.pin_fcap_base};
}

TimingGradBalanceSummary PlaceObj::timing_grad_balance_from_norms(double wl, double timing, double target,
                                                                 double min_weight, double max_weight, double eps) {
  TimingGradBalanceSummary result;
  result.populated = true;
  result.evaluated = true;
  result.initialized = false;
  result.target_ratio = target;
  result.wirelength_grad_norm = wl;
  result.timing_grad_norm = timing;
  result.weight_applied = 1.;
  result.weight_clamped = false;
  if (target <= 0.) {
    result.status = "disabled";
    result.initialized = true;
  } else if (!std::isfinite(wl) || !std::isfinite(timing)) {
    result.status = "deferred_nonfinite_grad";
  } else if (wl <= eps) {
    result.status = "deferred_zero_wirelength_grad";
  } else {
    result.timing_to_wirelength_grad_ratio = timing / wl;
    if (timing <= eps) {
      result.status = "deferred_zero_timing_grad";
    } else {
      const double raw = target * wl / timing;
      const double applied = std::min(std::max(raw, min_weight), max_weight);
      result.status = "initialized";
      result.initialized = true;
      result.weight_raw = raw;
      result.weight_applied = applied;
      const bool close = raw == applied || (std::isfinite(raw) && std::isfinite(applied)
        && std::abs(raw - applied) <= 1e-12 * std::max(std::abs(raw), std::abs(applied)));
      result.weight_clamped = !close;
      result.weighted_timing_to_wirelength_grad_ratio = applied * timing / wl;
    }
  }
  return result;
}

TimingGradBalanceSummary PlaceObj::apply_timing_grad_balance_state(const TimingGradBalanceSummary& state) {
  if (state.initialized) timing_grad_balance_weight = state.weight_applied;
  timing_grad_balance_summary = state;
  timing_grad_balance_summary.populated = true;
  return timing_grad_balance_summary;
}

TimingGradBalanceSummary PlaceObj::reset_timing_grad_balance(const std::string& reason) {
  timing_grad_balance_weight = 1.;
  TimingGradBalanceSummary summary;
  summary.populated = true;
  summary.status = timing_grad_balance_target_ratio > 0. ? "pending" : "disabled";
  summary.initialized = timing_grad_balance_target_ratio <= 0.;
  summary.target_ratio = timing_grad_balance_target_ratio;
  summary.weight_applied = 1.;
  summary.reset_reason = reason;
  timing_grad_balance_summary = std::move(summary);
  return timing_grad_balance_summary;
}

TimingGradBalanceSummary PlaceObj::initialize_timing_grad_balance(const torch::Tensor& pos, int64_t iteration,
                                                                 const torch::Tensor& overflow) {
  if (timing_grad_balance_summary.initialized) return timing_grad_balance_summary;
  TimingGradBalanceSummary result;
  if (timing_grad_balance_target_ratio <= 0.) {
    result = timing_grad_balance_from_norms(0., 0., timing_grad_balance_target_ratio);
  } else {
    auto wl = op_collections_.wirelength_op(pos);
    auto wl_grad = torch::autograd::grad({wl}, {pos}, {}, false, false, true)[0];
    torch::Tensor timing_grad;
    try {
      auto metrics = timing_obj(pos);
      auto loss = timing_loss(metrics);
      const auto& env = runtime_env();
      const auto& frame_path = env.timing_grad_frame_json;
      const bool write_frame = !frame_path.empty() && !std::filesystem::exists(frame_path);
      const auto vector = [](const torch::Tensor& tensor) {
        auto cpu = tensor.detach().to(torch::kCPU, torch::kFloat32).contiguous().reshape({-1});
        return std::vector<float>(cpu.data_ptr<float>(), cpu.data_ptr<float>() + cpu.numel());
      };
      Params::Json component_gradients = Params::Json::object();
      if (write_frame && env.timing_grad_components) {
        for (const auto& [name, term] : std::initializer_list<std::pair<const char*, const torch::Tensor*>>{
                 {"timing", &last_timing_objective_component_tensors.timing},
                 {"slew", &last_timing_objective_component_tensors.slew},
                 {"cap", &last_timing_objective_component_tensors.cap}}) {
          if (term->defined() && term->requires_grad()) {
            const auto gradient = torch::autograd::grad({*term}, {pos}, {}, true, false, true)[0];
            if (gradient.defined()) component_gradients[name] = vector(gradient);
          }
        }
      }
      timing_grad = torch::autograd::grad({loss}, {pos}, {}, false, false, true)[0];
      if (write_frame) {
        const std::filesystem::path path(frame_path);
        std::filesystem::create_directories(path.parent_path());
        std::ofstream stream(path);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream << Params::Json{{"iteration", iteration}, {"position", vector(pos)},
            {"timing_gradient", vector(timing_grad)}, {"timing_terms", last_timing_objective_terms.to_json()},
            {"component_gradients", component_gradients},
            {"topology_generation", op_collections_.steiner_topo_op->topology_generation}}.dump() << '\n';
      }
    } catch (...) {
      clear_timing_geometry_cache();
      throw;
    }
    clear_timing_geometry_cache();
    auto l1 = [](const torch::Tensor& x) {
      return x.defined() ? torch::linalg_vector_norm(x.detach().to(torch::kFloat32), 1).item<double>() : 0.;
    };
    result = timing_grad_balance_from_norms(l1(wl_grad), l1(timing_grad), timing_grad_balance_target_ratio);
  }
  result.iteration = iteration;
  result.overflow = overflow.detach().cpu().item<double>();
  result.lane = std::string(to_string(cfg_.timing.timing_objective_lane));
  result.enabled_terms = timing_objective_lane_enabled_terms();
  result.timing_wns_coeff = timing_wns_coeff;
  result.timing_tns_coeff = timing_tns_coeff;
  apply_timing_grad_balance_state(result);
  std::clog << "Timing gradient balance " << result.to_json().dump() << '\n';
  return result;
}

void PlaceObj::advance_timing_coeff_growth(double factor) {
  if (!use_timing_obj) return;
  if (!timing_coeff_growth_base_) timing_coeff_growth_base_ = {timing_wns_coeff, timing_tns_coeff};
  timing_coeff_growth_multiplier_ = std::min(timing_coeff_growth_multiplier_ * factor, 1000.);
  timing_wns_coeff = (*timing_coeff_growth_base_)[0] * timing_coeff_growth_multiplier_;
  timing_tns_coeff = (*timing_coeff_growth_base_)[1] * timing_coeff_growth_multiplier_;
}

namespace {

std::optional<double> scalar(const torch::Tensor& value) {
  return value.defined() ? std::optional<double>(value.item<double>()) : std::nullopt;
}

torch::Tensor masked_values(const torch::Tensor& values, const torch::Tensor& mask) {
  if (!values.defined() || values.numel() != mask.numel()) return {};
  return values.index({mask.to(values.device(), torch::kBool)});
}

torch::Tensor mapped_limits(const torch::Tensor& table, const torch::Tensor& mask, const torch::Tensor& flat_ids) {
  if (!table.defined() || flat_ids.numel() != mask.numel()) return {};
  auto ids = flat_ids.to(table.device(), torch::kLong).index({mask.to(table.device(), torch::kBool)});
  if (!ids.numel()) return torch::empty({0}, table.options());
  if ((ids < 0).any().item<bool>() || (ids >= table.numel()).any().item<bool>()) return {};
  return table.index({ids});
}

std::optional<double> max_positive_violation(const torch::Tensor& rise, const torch::Tensor& fall,
                                             const torch::Tensor& limits) {
  if (!limits.defined()) return std::nullopt;
  std::vector<torch::Tensor> candidates;
  if (rise.defined()) candidates.push_back(rise);
  if (fall.defined()) candidates.push_back(fall);
  if (candidates.empty()) return std::nullopt;
  auto observed = torch::stack(candidates).amax(0);
  if (!observed.numel() || observed.numel() != limits.numel()) return std::nullopt;
  auto limit = limits.to(observed.options());
  auto valid = torch::isfinite(limit) & (limit > 0);
  if (!valid.any().item<bool>()) return 0.;
  auto violations = (observed.index({valid}) - limit.index({valid})).clamp_min(0);
  return violations.numel() ? scalar(violations.max()) : std::optional<double>(0.);
}

}  // namespace

TimingMetricSnapshot PlaceObj::timing_metric_snapshot() {
  torch::NoGradGuard no_grad;
  TimingMetricSnapshot result;
  result.wns = scalar(wns); result.tns = scalar(tns); result.ws = scalar(ws);
  if (wns.defined()) result.ts = static_cast<double>(ts);
  if (timing_grad_balance_summary.populated) {
    result.timing_grad_ratio = timing_grad_balance_summary.weighted_timing_to_wirelength_grad_ratio;
    result.timing_grad_raw_ratio = timing_grad_balance_summary.timing_to_wirelength_grad_ratio;
    result.timing_grad_weight = timing_grad_balance_summary.weight_applied;
    result.timing_grad_target_ratio = timing_grad_balance_summary.target_ratio;
  }
  const auto* timing = op_collections_.timing_propagation_op.get();
  if (!timing || !inst_pins_mask.defined() || !pin2libpin_flat_ids.defined()) return result;
  auto mask = inst_pins_mask.to(torch::kBool);
  torch::Tensor slew, cap;
  if (sizing_limit_cache_ && active_timing_surrogate_mode_ != "lut_only"
      && data_collections_.get_size_var().defined() && data_collections_.get_vt_var().defined()) {
    auto sized_limits = sizing_limit_cache_->compute(
        {data_collections_.sizing.flat_lib_pin_slew_limit, data_collections_.sizing.flat_lib_pin_cap_limit},
        data_collections_.get_size_var(), data_collections_.get_vt_var(), inst_pins_mask);
    if (sized_limits.size() == 2) {
      slew = sized_limits[0].index({mask});
      cap = sized_limits[1].index({mask});
    }
  } else {
    slew = mapped_limits(data_collections_.sizing.flat_lib_pin_slew_limit, mask, pin2libpin_flat_ids);
    cap = mapped_limits(data_collections_.sizing.flat_lib_pin_cap_limit, mask, pin2libpin_flat_ids);
  }
  result.max_slew_violation = max_positive_violation(masked_values(timing->pin_rtran, mask), masked_values(timing->pin_ftran, mask), slew);
  result.max_load_cap_violation = max_positive_violation(masked_values(timing->pin_net_cap_rise, mask), masked_values(timing->pin_net_cap_fall, mask), cap);
  max_slew_violation = result.max_slew_violation; max_load_cap_violation = result.max_load_cap_violation;
  return result;
}

}  // namespace ecc_placeopt
