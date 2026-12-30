// Port of dreamplace/PlaceObj.py, placement-only part:
//   _effective_iopin_density_weight / _effective_m2_pg_rail_density_*  :84-138
//   PreconditionOp (no fence regions)                                 :725-884
//   PlaceObj.__init__ (placement-only members)                        :895-1236
//   obj_fn (place_only, fixed-master timing and pin2pin)             :2673-2768
//   placement_density (no candidate or segment density views)        :5488-5497
//   obj_and_grad_fn (full backward, no L-shape)                       :9350-9552
//   estimate_initial_learning_rate                                    :10123-10155
//   build_weighted_average_wl / build_logsumexp_wl                    :10157-10223
//   build_electric_overflow / build_electric_potential                :10421-10768
//   initialize_density_weight, initialize_restart_density_weight
//     (no fence regions)                                              :10770-10897
//   refresh_routability_operators / build_gpugr_congestion_map /
//     build_adjust_node_area (GPUGR route map only)                   :2446-2453, 11201-11315
//   build_update_density_weight (hpwl algorithm)                      :10918-11040
//   base_gamma / update_gamma / build_noise / build_precondition      :11042-11118
//
// Timing objective, pin capacitance and gradient balancing are in the
// neighboring pin_caps.cpp, timing_objective.cpp and timing_grad_balance.cpp.

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/runtime_profile.h>
#include <ecc_placeopt/flows/discrete_timing_owner.h>
#include <ecc_placeopt/flows/star_tdp.h>
#include <ecc_placeopt/ops/macro_exclusion/macro_exclusion_field.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/pin_weight_sum/pin_weight_sum.h>
#include <ecc_placeopt/ops/pin2pin_attraction/pin2pin_attraction.h>
#include <ecc_placeopt/ops/routability/enhanced_inflation_controller.h>
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/sha256.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace ecc_placeopt {

namespace {

torch::Tensor norm(const torch::Tensor& x, double p) {
  return torch::linalg_vector_norm(x, p, c10::nullopt, false, c10::nullopt);
}

[[noreturn]] void unsupported(const std::string& what) {
  throw std::runtime_error("ecc-placeopt: " + what + " is not migrated yet");
}

double effective_m2_pg_rail_density_weight(const PlaceOptConfig& cfg) {
  if (cfg.gp.ieda_m2_pg_rail_blockage_flag) return 0.0;
  return cfg.gp.m2_pg_rail_density_weight;
}

}  // namespace

PreconditionOp::PreconditionOp(const MacroPlaceDB& placedb, const PlaceDataCollection& data_collections,
                               const PlaceOpCollection& op_collections, bool precond_pin_count_flag,
                               bool use_net_weights)
    : placedb_(placedb),
      data_collections_(data_collections),
      op_collections_(op_collections),
      precond_pin_count_flag_(precond_pin_count_flag),
      use_net_weights_(use_net_weights) {}

void PreconditionOp::set_overflow(const torch::Tensor& overflow) {
  if (!best_overflow.defined() || (best_overflow.mean() > overflow.mean()).item<bool>()) best_overflow = overflow;
}

torch::Tensor PreconditionOp::build_precondition(const torch::Tensor& density_weight) const {
  // density_weight.size(0) == 1: fence regions are rejected
  auto precond = alpha * density_weight * data_collections_.geom.node_areas;
  if (use_net_weights_) {
    precond = precond + (*op_collections_.pws_op)(data_collections_.conn.net_weights);
  } else if (precond_pin_count_flag_) {
    // Original DreamPlace pin counts, including zero counts for fillers.
    precond = precond + data_collections_.geom.num_pins_in_nodes;
  }
  return precond.clamp_min(1.0);
}

void PreconditionOp::apply_components(const std::vector<torch::Tensor*>& grads, const torch::Tensor& density_weight,
    const torch::Tensor& curvature) {
  torch::NoGradGuard no_grad;
  auto precond = build_precondition(density_weight);
  const int64_t num_nodes = placedb_.num_nodes();
  const int64_t num_movable = placedb_.num_movable_nodes();
  const int64_t num_physical = placedb_.num_physical_nodes;
  const auto denom_x = curvature.defined() ? precond + curvature.narrow(0, 0, num_nodes) : precond;
  const auto denom_y = curvature.defined() ? precond + curvature.narrow(0, num_nodes, num_nodes) : precond;
  if (curvature.defined()) {
    last_d_metric_base = precond.detach().clone();
    last_d_metric_timing_x = denom_x.detach().clone();
    last_d_metric_timing_y = denom_y.detach().clone();
  }
  for (auto* grad : grads) {
    grad->slice(0, num_movable, num_physical).fill_(0);
    grad->slice(0, num_nodes + num_movable, num_nodes + num_physical).fill_(0);
    grad->slice(0, 0, num_nodes).div_(denom_x);
    grad->slice(0, num_nodes, num_nodes * 2).div_(denom_y);
  }
  // _advance_state: alpha only changes with fence regions
  iteration += 1;
}

torch::Tensor PreconditionOp::operator()(torch::Tensor grad, const torch::Tensor& density_weight,
    const torch::Tensor& curvature) {
  apply_components({&grad}, density_weight, curvature);
  return grad;
}

PlaceObj::PlaceObj(double density_weight_, const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                   PlaceDataCollection& data_collections, PlaceOpCollection& op_collections,
                   const GlobalPlaceStageConfig& stage_cfg)
    : cfg_(cfg), placedb_(placedb), data_collections_(data_collections), op_collections_(op_collections) {
  if (cfg.gp.macro_overlap_flag) unsupported("macro_overlap_flag in global placement");
  if (cfg.routability.get_congestion_map) unsupported("get_congestion_map in global placement");
  if (cfg.routability.routability_opt_flag) {
    if (!cfg.routability.adjust_gpugr_area_flag && !cfg.routability.fast_egr_area_adjust_flag) {
      unsupported("routability without adjust_gpugr_area_flag or fast_egr_area_adjust_flag");
    }
    if (cfg.routability.adjust_pin_area_flag) unsupported("adjust_pin_area_flag");
    if (cfg.routability.modularity_inflation_flag) unsupported("modularity inflation");
  }
  if (cfg.discrete.placement_sizing_mode != PlacementSizingMode::PlaceOnly
      && cfg.discrete.placement_sizing_mode != PlacementSizingMode::SizeOnly) {
    unsupported(std::string("placement_sizing_mode ") + to_string(cfg.discrete.placement_sizing_mode));
  }
  size_density_area_weight = cfg.discrete.size_density_area_weight;
  quad_penalty = false;
  initialize_timing_state();

  const auto options = data_collections.pos.options().requires_grad(false);
  density_weight = torch::empty({1}, options).fill_(density_weight_);
  num_bins_x = placedb.num_bins_x;
  num_bins_y = placedb.num_bins_y;
  std::clog << "Global placement: " << num_bins_x << "x" << num_bins_y << " bins by default\n";
  bin_size_x = (placedb.xh - placedb.xl) / num_bins_x;
  bin_size_y = (placedb.yh - placedb.yl) / num_bins_y;
  gamma = torch::scalar_tensor(10 * base_gamma(), options);

  const auto& wirelength_model = stage_cfg.wirelength;
  if (wirelength_model == "weighted_average") {
    build_weighted_average_wl();
  } else if (wirelength_model == "logsumexp") {
    build_logsumexp_wl();
  } else {
    throw std::invalid_argument("unknown wirelength model " + wirelength_model);
  }
  build_electric_overflow();
  build_electric_potential();
  if (cfg.timing.enable_net_weighting && cfg.timing.net_weighting_scheme == "pin2pin") {
    TORCH_CHECK(data_collections_.pin2pin_weights, "pin2pin attraction requires the placement database pair owner");
    pin2pin_weight = cfg.timing.pin2pin_weight;
    auto attraction = std::make_shared<ops::Pin2PinAttraction>(data_collections_.conn.pin_mask_ignore_fixed_macros, data_collections_.pin2pin_weights);
    auto pins = op_collections_.pin_pos_op;
    op_collections_.pin2pin_net_weight_op = [attraction, pins](const torch::Tensor& pos) { return (*attraction)((*pins)(pos)); };
  }
  if (cfg.timing.with_sta) {
    ECC_PLACEOPT_PROFILE_SCOPE("place_obj.build_timing_ops");
    build_timing_ops();
  }
  build_update_density_weight();
  const bool pin_count_flag = cfg.gp.precond_pin_count_flag;
  std::clog << "Gradient preconditioner: precond_pin_count_flag=" << pin_count_flag << "\n";
  precondition = std::make_shared<PreconditionOp>(placedb, data_collections, op_collections, pin_count_flag,
                                                  !pin_count_flag);
  auto precond = precondition;
  op_collections_.precondition_op = [precond](torch::Tensor grad, const torch::Tensor& weight) {
    return (*precond)(std::move(grad), weight);
  };
  build_noise();
  if (cfg.routability.routability_opt_flag) {
    gpugr_congestion_map_op = std::make_shared<ops::GPUGR>(cfg, placedb, op_collections_.pin_pos_op);
    build_adjust_node_area();
  }
  l_shape_routability_weight = torch::empty({1}, options).fill_(l_shape_routability_weight_init);
  {
    const double ratio = cfg.l_shape.l_shape_grad_target_ratio;
    const double ratio_max = std::max(0.0, cfg.l_shape.l_shape_grad_target_ratio_max);
    l_shape_grad_target_ratio = std::max(0.0, std::min(ratio_max, ratio));
    if (cfg.l_shape.l_shape_filler_reverse_force > 0.0) unsupported("l_shape_filler_reverse_force");
    if (cfg.l_shape.l_shape_filler_pseudo_wire_ratio > 0.0) unsupported("l_shape_filler_pseudo_wire_ratio");
    l_shape_weight_momentum = cfg.l_shape.l_shape_weight_momentum;
    l_shape_weight_min = cfg.l_shape.l_shape_weight_min;
    l_shape_weight_max = cfg.l_shape.l_shape_weight_max;
    l_shape_weight_max_multiplier = cfg.l_shape.l_shape_weight_max_multiplier;
    if (!std::isfinite(l_shape_weight_max_multiplier) || l_shape_weight_max_multiplier < 0.0) {
      throw std::invalid_argument("l_shape_weight_max_multiplier must be a nonnegative finite float");
    }
  }

  Lgamma_iteration = stage_cfg.iteration;
  Llambda_density_weight_iteration = stage_cfg.Llambda_density_weight_iteration;
  Lsub_iteration = stage_cfg.Lsub_iteration;
  routability_Lsub_iteration = stage_cfg.effective_routability_Lsub_iteration();
}

double PlaceObj::base_gamma() const { return cfg_.gp.gamma * (bin_size_x + bin_size_y); }

void PlaceObj::update_gamma(int64_t /*iteration*/, const torch::Tensor& overflow, double base) {
  // overflow can have multiple values for fence regions, use their weighted average based on movable node number
  const auto& overflow_avg = overflow;
  auto coef = torch::pow(10, (overflow_avg - 0.1) * 20 / 9 - 1);
  gamma.detach().fill_((base * coef).item());
}

void PlaceObj::build_weighted_average_wl() {
  auto& d = data_collections_;
  auto op = std::make_shared<ops::WeightedAverageWirelength>(
      d.conn.flat_net2pin_map, d.conn.flat_net2pin_start_map, d.conn.pin2net_map, d.conn.net_weights,
      d.conn.net_mask_ignore_large_degrees, d.conn.pin_mask_ignore_fixed_macros, gamma, "merged");
  auto pin_pos_op = op_collections_.pin_pos_op;
  op_collections_.wirelength_op = [op, pin_pos_op](const torch::Tensor& pos) { return (*op)((*pin_pos_op)(pos)); };
  const double base = base_gamma();
  op_collections_.update_gamma_op = [this, base](int64_t iteration, const torch::Tensor& overflow) {
    update_gamma(iteration, overflow, base);
  };
}

void PlaceObj::build_logsumexp_wl() {
  auto& d = data_collections_;
  auto op = std::make_shared<ops::LogSumExpWirelength>(
      d.conn.flat_net2pin_map, d.conn.flat_net2pin_start_map, d.conn.pin2net_map, d.conn.net_weights,
      d.conn.net_mask_ignore_large_degrees, d.conn.pin_mask_ignore_fixed_macros, gamma, "merged");
  auto pin_pos_op = op_collections_.pin_pos_op;
  op_collections_.wirelength_op = [op, pin_pos_op](const torch::Tensor& pos) { return (*op)((*pin_pos_op)(pos)); };
  const double base = base_gamma();
  op_collections_.update_gamma_op = [this, base](int64_t iteration, const torch::Tensor& overflow) {
    update_gamma(iteration, overflow, base);
  };
}

void PlaceObj::build_electric_overflow() {
  auto& d = data_collections_;
  const auto& db = placedb_;
  const double m2_weight = effective_m2_pg_rail_density_weight(cfg_);
  op_collections_.density_overflow_op = std::make_shared<ops::ElectricOverflow>(
      d.geom.node_size_x, d.geom.node_size_y, d.bin_center_x_padded(db, 0, num_bins_x),
      d.bin_center_y_padded(db, 0, num_bins_y), d.geom.target_density, db.xl, db.yl, db.xh, db.yh, bin_size_x,
      bin_size_y, db.num_movable_nodes(), db.num_terminals, 0, 0,
      static_cast<int64_t>(cfg_.device.deterministic_flag), d.geom.sorted_node_map, d.geom.movable_macro_mask,
      db.num_terminal_NIs, cfg_.gp.iopin_density_weight,
      m2_weight > 0 ? d.geom.m2_pg_rail_density_boxes : torch::Tensor(), m2_weight);
}

void PlaceObj::build_electric_potential() {
  auto& d = data_collections_;
  const auto& db = placedb_;
  const double m2_weight = effective_m2_pg_rail_density_weight(cfg_);
  op_collections_.density_op = std::make_shared<ops::ElectricPotential>(
      d.geom.node_size_x, d.geom.node_size_y, d.bin_center_x_padded(db, 0, num_bins_x),
      d.bin_center_y_padded(db, 0, num_bins_y), d.geom.target_density, db.xl, db.yl, db.xh, db.yh, bin_size_x,
      bin_size_y, db.num_movable_nodes(), db.num_terminals, db.num_filler_nodes, 0,
      static_cast<int64_t>(cfg_.device.deterministic_flag), d.geom.sorted_node_map, d.geom.movable_macro_mask,
      db.num_terminal_NIs, cfg_.gp.iopin_density_weight,
      m2_weight > 0 ? d.geom.m2_pg_rail_density_boxes : torch::Tensor(), m2_weight,
      cfg_.gp.replace_skip_energy_flag);
}

void PlaceObj::build_update_density_weight() {
  const double ref_hpwl = cfg_.gp.replace_ref_hpwl / cfg_.geometry.scale_factor;
  const double LOWER_PCOF = cfg_.gp.replace_lower_pcof;
  const double UPPER_PCOF = cfg_.gp.replace_upper_pcof;
  const double growth = cfg_.timing.timing_coeff_growth_factor;
  if (!std::isfinite(growth) || growth <= 0) {
    throw std::invalid_argument("timing_coeff_growth_factor must be a positive finite float");
  }
  if (cfg_.gp.flow_kind == flows::FlowKind::JOINT) unsupported("joint flow");
  // Without fence regions and quadratic penalty, the overflow algorithm is
  // forced to hpwl.
  std::clog << "WARNING: quadratic density penalty is disabled, density weight update is forced to be based on HPWL\n";
  op_collections_.update_density_weight_op = [this, ref_hpwl, LOWER_PCOF, UPPER_PCOF, growth](
                                                 const EvalMetrics& cur_metric, const EvalMetrics& prev_metric,
                                                 int64_t iteration) {
    torch::NoGradGuard no_grad;
    auto delta_hpwl = cur_metric.hpwl - prev_metric.hpwl;
    if ((delta_hpwl < 0).item<bool>()) {
      // UPPER_PCOF * np.maximum(np.power(0.9999, float(iteration)), 0.98): a
      // NumPy float64 scalar. glibc pow can differ from NumPy's SIMD power by
      // one ulp; that never reaches the float32 product.
      const double mu = UPPER_PCOF * std::max(std::pow(0.9999, static_cast<double>(iteration)), 0.98);
      density_weight.mul_(mu);
    } else {
      auto mu = UPPER_PCOF * torch::pow(UPPER_PCOF, -delta_hpwl / ref_hpwl).clamp(LOWER_PCOF, UPPER_PCOF);
      density_weight.mul_(mu);
    }
    advance_timing_coeff_growth(growth);
  };
}

void PlaceObj::build_noise() {
  auto& d = data_collections_;
  auto node_size = torch::cat({d.geom.node_size_x, d.geom.node_size_y}, 0);
  const int64_t num_movable = placedb_.num_movable_nodes();
  const int64_t num_nodes = placedb_.num_nodes();
  const int64_t num_filler = placedb_.num_filler_nodes;
  op_collections_.noise_op = [node_size, num_movable, num_nodes, num_filler](torch::Tensor pos, double noise_ratio) {
    torch::NoGradGuard no_grad;
    auto noise = torch::rand_like(pos);
    noise.sub_(0.5).mul_(node_size).mul_(noise_ratio);
    // no noise to fixed cells (fix_nodes_mask is None in place_only)
    noise.slice(0, num_movable, num_nodes - num_filler).zero_();
    noise.slice(0, num_nodes + num_movable, 2 * num_nodes - num_filler).zero_();
    return pos.detach().add_(noise);
  };
}

bool PlaceObj::is_size_only_mode() const {
  return cfg_.discrete.placement_sizing_mode == PlacementSizingMode::SizeOnly;
}

torch::Tensor PlaceObj::obj_fn(const torch::Tensor& pos, bool detach_wirelength) {
  const bool size_only = is_size_only_mode();
  const auto objective_pos = size_only ? pos.detach() : pos;
  if (size_only && cfg_.timing.production_fast_loop && init_density.defined()) {
    if (!wirelength.defined()) wirelength = torch::zeros({}, pos.options().requires_grad(false));
    if (!density.defined()) density = init_density.to(pos.device(), pos.scalar_type());
  } else {
    {
      ECC_PLACEOPT_PROFILE_SCOPE("gp.obj.wirelength");
      wirelength = op_collections_.wirelength_op(objective_pos);
    }
    {
      ECC_PLACEOPT_PROFILE_SCOPE("gp.obj.density");
      density = placement_density(objective_pos);
    }
  }
  if (!init_density.defined()) {
    init_density = density.detach().clone();
    auto positive = init_density > 0;
    density_weight_grad_precond = init_density.masked_scatter(positive, 1 / init_density.index({positive}));
    quad_penalty_coeff = density_quad_coeff / 2.0 * density_weight_grad_precond;
  }
  if (quad_penalty) {
    density = density * (1 + quad_penalty_coeff * density);
  }
  auto result = size_only ? torch::zeros({}, pos.options().requires_grad(false))
                          : torch::add(detach_wirelength ? wirelength.detach() : wirelength,
                                       density, (density_factor * density_weight).item());
  size_density_area_penalty = continuous_density_area_penalty();
  if (size_density_area_penalty.defined()) result = torch::add(result, size_density_area_penalty);
  if (use_timing_obj) {
    auto metrics = timing_obj(objective_pos);
    auto slack = timing_loss(metrics);
    wns = metrics.wns; tns = metrics.tns; ws = metrics.worst; ts = metrics.total;
    result = torch::add(result, slack.to(result.device(), result.scalar_type()));
  }
  if (star_tdp && star_tdp->active()) {
    ECC_PLACEOPT_PROFILE_SCOPE("gp.obj.star_objective");
    const auto star = star_tdp->objective((*op_collections_.pin_pos_op)(objective_pos), gamma.item<double>());
    result = result + star;
    if (!size_only && macro_exclusion_field && macro_exclusion_field->has_obstacles()
        && overflow.defined() && overflow.numel() > 0) {
      const double ov = overflow.detach().mean().item<double>();
      if (macro_exclusion_field->compute_beta(ov, star_step_iteration_, star_tdp->first_refresh_iteration()) > 0.0) {
        refresh_macro_exclusion_pulls(objective_pos, star_step_iteration_);
        result = result + macro_exclusion_field->objective(
            objective_pos, ov, star_step_iteration_, star_tdp->first_refresh_iteration(),
            star_tdp->sync_multiplier());
      }
    }
  }
  if (!size_only && cfg_.timing.enable_net_weighting && cfg_.timing.net_weighting_scheme == "pin2pin") {
    pin2pin_net_weight = op_collections_.pin2pin_net_weight_op(pos);
    result = torch::add(result, pin2pin_net_weight, pin2pin_weight);
  }
  return result;
}

std::pair<torch::Tensor, torch::Tensor> PlaceObj::obj_and_grad_fn(const torch::Tensor& pos) {
  if (pos.grad().defined()) pos.mutable_grad().zero_();
  auto size_parameter = data_collections_.get_continuous_size_parameter();
  if (size_parameter.defined() && size_parameter.grad().defined()) size_parameter.mutable_grad().zero_();
  if (data_collections_.sizing.vt_logits.defined() && data_collections_.sizing.vt_logits.grad().defined()) {
    data_collections_.sizing.vt_logits.mutable_grad().zero_();
  }
  const auto& env = runtime_env();
  const auto& trace_path = env.gp_objective_trace_json;
  const auto trace_limit = env.gp_objective_trace_frames;
  static thread_local int64_t trace_frames_written = 0;
  const bool trace_objective = !trace_path.empty() && trace_frames_written < trace_limit
      && virtual_cell_density && virtual_cell_density->active(pos) && !is_size_only_mode();
  const bool l_shape_active = use_l_shape_routability && l_shape_routability_op;
  // When L-shape is active (and not tracing), detach wirelength from the combined
  // objective graph so we run wirelength backward ONCE (capturing wirelength_grad_raw)
  // and accumulate density + star_tdp gradients into pos.grad() on top of it.
  const bool split_wl_backward = l_shape_active && !trace_objective && !is_size_only_mode();
  auto obj = obj_fn(pos, split_wl_backward);
  Params::Json trace;
  const auto trace_values = [](const torch::Tensor& tensor) -> Params::Json {
    if (!tensor.defined()) return nullptr;
    auto cpu = tensor.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    return std::vector<double>(cpu.data_ptr<double>(), cpu.data_ptr<double>() + cpu.numel());
  };
  if (trace_objective) {
    trace = {{"call", trace_frames_written}, {"pos", trace_values(pos)}, {"objective", trace_values(obj)},
        {"density_weight", trace_values(density_weight)}, {"gamma", trace_values(gamma)},
        {"node_areas", trace_values(data_collections_.geom.node_areas)}, {"timing_enabled", use_timing_obj},
        {"components", Params::Json::object()}};
    if (env.gp_objective_trace_inputs) {
      torch::NoGradGuard no_grad;
      auto& fingerprints = trace["input_fingerprints"] = Params::Json::object();
      const auto fingerprint = [&](const char* name, const torch::Tensor& value) {
        if (!value.defined()) { fingerprints[name] = nullptr; return; }
        auto bytes = value.detach().to(torch::kCPU, torch::kFloat64).contiguous();
        Sha256 hash; hash.update(bytes.data_ptr<double>(), bytes.numel() * sizeof(double));
        fingerprints[name] = {{"shape", bytes.sizes().vec()}, {"sha256_float64", hash.digest()}};
      };
      if (timing_geometry_cache_) {
        fingerprint("pin_pos", timing_geometry_cache_->geometry.pin_pos);
        fingerprint("new_x", timing_geometry_cache_->geometry.new_x);
        fingerprint("new_y", timing_geometry_cache_->geometry.new_y);
      }
      const auto& topology = *op_collections_.steiner_topo_op;
      fingerprint("pin_relate_x", topology.pin_relate_x);
      fingerprint("pin_relate_y", topology.pin_relate_y);
      fingerprint("net_vertex_start", topology.net_vertex_start);
      fingerprint("inst_cell_id", data_collections_.sizing.inst_cell_id);
      fingerprint("inst_libcell_offset", data_collections_.sizing.inst_libcell_offset);
      fingerprint("pin_offset_x", data_collections_.geom.pin_offset_x);
      fingerprint("pin_offset_y", data_collections_.geom.pin_offset_y);
      fingerprint("net_flat_topo_sort", data_collections_.conn.net_flat_topo_sort);
      fingerprint("net_flat_topo_sort_start", data_collections_.conn.net_flat_topo_sort_start);
      fingerprint("pin_fa", data_collections_.conn.pin_fa);
      fingerprint("flat_pin_to", data_collections_.conn.flat_pin_to);
      fingerprint("flat_pin_from", data_collections_.conn.flat_pin_from);
      fingerprint("flat_pin_to_start", data_collections_.conn.flat_pin_to_start);
      fingerprint("pin_caps_base", debug_last_pin_caps_base.defined() ? debug_last_pin_caps_base.cpu() : debug_last_pin_caps_base);
      fingerprint("pin_rcaps_base", debug_last_pin_rcaps_base.defined() ? debug_last_pin_rcaps_base.cpu() : debug_last_pin_rcaps_base);
      fingerprint("pin_fcaps_base", debug_last_pin_fcaps_base.defined() ? debug_last_pin_fcaps_base.cpu() : debug_last_pin_fcaps_base);
      const auto& timing = *op_collections_.timing_propagation_op;
      fingerprint("pin_rtran_live", timing.pin_rtran_live);
      fingerprint("pin_ftran_live", timing.pin_ftran_live);
      fingerprint("pin_net_cap_rise_live", timing.pin_net_cap_rise_live);
      fingerprint("pin_net_cap_fall_live", timing.pin_net_cap_fall_live);
      fingerprint("pin_net_delay_rise_live", timing.pin_net_delay_rise_live);
      fingerprint("pin_net_delay_fall_live", timing.pin_net_delay_fall_live);
      fingerprint("pin_net_impulse_rise_live", timing.pin_net_impulse_rise_live);
      fingerprint("pin_net_impulse_fall_live", timing.pin_net_impulse_fall_live);
      trace["timing_terms"] = last_timing_objective_terms.to_json();
    }
    const auto component = [&](const char* name, const torch::Tensor& term, const torch::Tensor& seed = torch::Tensor()) {
      if (!term.defined() || !term.requires_grad()) return;
      auto gradient = torch::autograd::grad({term}, {pos}, seed.defined() ? torch::autograd::variable_list{seed}
          : torch::autograd::variable_list{}, true, false, true)[0];
      trace["components"][name] = trace_values(gradient);
    };
    component("wirelength", wirelength);
    component("density", density, torch::full_like(density, (density_factor * density_weight).item<double>()));
    component("timing", last_timing_objective_component_tensors.timing);
    component("slew", last_timing_objective_component_tensors.slew);
    component("cap", last_timing_objective_component_tensors.cap);
  }
  // the raw wirelength gradient anchors the L-shape weight
  torch::Tensor wirelength_grad_raw;
  {
    ECC_PLACEOPT_PROFILE_SCOPE("gp.obj.backward");
    if (split_wl_backward) {
      if (wirelength.defined() && wirelength.requires_grad()) {
        wirelength.backward();
        wirelength_grad_raw = pos.grad().detach().clone();
      }
      if (obj.requires_grad()) obj.backward();
    } else {
      if (l_shape_active && wirelength.defined() && wirelength.requires_grad()) {
        wirelength_grad_raw = torch::autograd::grad({wirelength}, {pos}, {}, /*retain_graph=*/true, /*create_graph=*/false,
                                                    /*allow_unused=*/true)[0];
      }
      obj.backward();
    }
  }
  if (trace_objective) {
    trace["raw_gradient"] = trace_values(pos.grad());
  }
  const auto finish_trace = [&]() {
    if (!trace_objective) return;
    trace["gradient"] = trace_values(pos.grad());
    const std::filesystem::path path(trace_path);
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::app);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << trace.dump() << '\n';
    ++trace_frames_written;
  };
  clear_timing_geometry_cache();
  if (is_size_only_mode()) {
    if (pos.grad().defined()) pos.mutable_grad().zero_();
    return {obj, torch::zeros_like(pos)};
  }
  TORCH_CHECK(!torch::isnan(pos.grad()).any().item<bool>(), "Gradient contains NaN");
  if (!l_shape_active) {
    if (star_tdp && star_tdp->active()) (*precondition)(pos.grad(), density_weight, star_curvature(pos));
    else op_collections_.precondition_op(pos.grad(), density_weight);
    finish_trace();
    return {obj, pos.grad()};
  }
  obj = apply_l_shape_gradient(pos, obj, wirelength_grad_raw);
  finish_trace();
  return {obj, pos.grad()};
}

torch::Tensor PlaceObj::estimate_initial_learning_rate(const torch::Tensor& x_k, double lr) {
  auto [obj_k, g_k] = obj_and_grad_fn(x_k);
  // torch.autograd.Variable(x_k - lr * g_k, requires_grad=True): a new leaf
  auto x_k_1 = (x_k.detach() - lr * g_k).requires_grad_(true);
  auto [obj_k_1, g_k_1] = obj_and_grad_fn(x_k_1);
  torch::Tensor new_lr;
  {
    torch::NoGradGuard no_grad;
    new_lr = norm(x_k.detach() - x_k_1.detach(), 2) / norm(g_k - g_k_1, 2);
  }
  if (torch::isnan(new_lr).item<bool>() || torch::isinf(new_lr).item<bool>()) {
    // backtracking line search (w. Armijo condition); every f/df call is a
    // fresh obj_and_grad_fn evaluation, as in Python.
    auto f = [this](const torch::Tensor& x) { return obj_and_grad_fn(x).first; };
    auto df = [this](const torch::Tensor& x) { return obj_and_grad_fn(x).second; };
    const double alpha = 0.3, beta = 0.8;
    double t = 1.0;
    // torch.autograd.Variable(x - t * df(x), requires_grad=True)
    auto x1 = (x_k.detach() - t * df(x_k)).detach().requires_grad_(true);
    while (true) {
      // f(x1) > f(x) - alpha * t * df(x).norm(p=2), evaluated left to right
      auto lhs = f(x1);
      auto rhs = f(x_k);
      auto grad_norm = norm(df(x_k), 2);
      if (!(lhs > rhs - alpha * t * grad_norm).item<bool>()) break;
      t *= beta;
      x1 = (x_k.detach() - t * df(x_k)).detach().requires_grad_(true);
    }
    // x_k.new_tensor(step)
    return torch::scalar_tensor(t, x_k.options().requires_grad(false));
  }
  return new_lr;
}

torch::Tensor PlaceObj::initialize_density_weight() {
  return initialize_density_weight_with_scale(cfg_.gp.density_weight, /*preserve_quad_reference=*/false);
}

torch::Tensor PlaceObj::initialize_restart_density_weight() {
  const double value = cfg_.routability.inflation_density_weight_scale;
  if (!std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument("inflation_density_weight_scale must be a positive finite float");
  }
  inflation_density_weight_restart_scale = value;
  if (star_tdp) star_tdp->restart();
  if (macro_exclusion_field) macro_exclusion_field->reset_history();
  return initialize_density_weight_with_scale(value, /*preserve_quad_reference=*/true);
}

torch::Tensor PlaceObj::initialize_density_weight_with_scale(double density_weight_scale,
                                                             bool preserve_quad_reference) {
  clear_timing_geometry_cache();
  struct ClearGeometry {
    PlaceObj& model;
    ~ClearGeometry() { model.clear_timing_geometry_cache(); }
  } clear_geometry{*this};
  const auto& pos = data_collections_.pos;
  auto wl = op_collections_.wirelength_op(pos);
  if (pos.grad().defined()) pos.mutable_grad().zero_();
  wl.backward();
  auto wirelength_grad_norm = norm(pos.grad(), 1);
  pos.mutable_grad().zero_();

  auto d = placement_density(pos);
  // Keep the active quadratic objective reference across placement-only
  // restarts while recomputing the raw-gradient density weight.
  const bool keep_quad_ref =
      preserve_quad_reference && quad_penalty
      && cfg_.discrete.placement_sizing_mode == PlacementSizingMode::PlaceOnly
      && init_density.defined() && density_weight_grad_precond.defined()
      && quad_penalty_coeff.defined();
  if (!keep_quad_ref) {
    init_density = d.detach().clone();
    auto positive = init_density > 0;
    density_weight_grad_precond = init_density.masked_scatter(positive, 1 / init_density.index({positive}));
    quad_penalty_coeff = density_quad_coeff / 2.0 * density_weight_grad_precond;
  }
  d.backward();
  auto density_grad_norm = norm(pos.grad(), 1);
  auto grad_norm_ratio = wirelength_grad_norm / density_grad_norm;
  density_weight_grad_norm_ratio = grad_norm_ratio.item<double>();
  // torch.tensor([density_weight_scale * grad_norm_ratio]): float * 0-dim
  // tensor, then a new float32 tensor from the element.
  density_weight = torch::empty({1}, pos.options().requires_grad(false))
                       .fill_((density_weight_scale * grad_norm_ratio).item());
  return density_weight;
}

/// _continuous_density_area_penalty
torch::Tensor PlaceObj::continuous_density_area_penalty() const {
  const auto mode = cfg_.discrete.placement_sizing_mode;
  if (mode != PlacementSizingMode::SizeOnly && mode != PlacementSizingMode::Joint) return {};
  if (size_density_area_weight <= 0.0) return {};
  const auto& d = data_collections_;
  auto size_var = d.get_size_var();
  if (!size_var.defined() || !d.sizing.inst_size_init.defined() || !d.sizing.inst_is_sizeable.defined()) return {};
  const int64_t n = std::min({static_cast<int64_t>(placedb_.num_movable_nodes()), size_var.numel(),
                              d.sizing.inst_size_init.numel(), d.geom.node_areas.numel(),
                              d.sizing.inst_is_sizeable.numel()});
  if (n <= 0) return {};
  auto movable = d.sizing.inst_is_sizeable.slice(0, 0, n).to(torch::kBool);
  if (!movable.any().item<bool>()) return {};
  auto base_sizes = d.sizing.inst_size_init.slice(0, 0, n).to(torch::kFloat32).clamp_min(1e-6);
  auto base_areas = d.geom.node_areas.slice(0, 0, n).to(torch::kFloat32);
  auto area_scale = size_var.slice(0, 0, n).to(torch::kFloat32) / base_sizes;
  auto movable_base_area = base_areas.index({movable}).sum().clamp_min(1.0);
  auto projected_area = torch::sum(base_areas.index({movable}) * area_scale.index({movable}));
  auto normalized_delta = (projected_area - movable_base_area) / movable_base_area;
  auto signal = density.to(torch::kFloat32);
  if (signal.numel() > 1) signal = signal.mean();
  if (init_density.defined()) {
    auto init = init_density.to(torch::kFloat32);
    if (init.numel() > 1) init = init.mean();
    signal = signal / init.clamp_min(1e-6);
  }
  return size_density_area_weight * signal * normalized_delta;
}

/// refresh_after_geometry_change
void PlaceObj::refresh_after_geometry_change() {
  if (op_collections_.density_op) op_collections_.density_op->reset();
  if (op_collections_.density_overflow_op) op_collections_.density_overflow_op->reset();
  if (virtual_cell_density) virtual_cell_density->reset();
  clear_timing_geometry_cache();
  if (star_tdp) star_tdp->invalidate();
}

void PlaceObj::install_segment_virtual_density(const torch::Tensor& counts,
    const torch::Tensor& parents, const torch::Tensor& children, double width, double height) {
  virtual_cell_density.reset();
  if (!cfg_.discrete.joint_segment_virtual_density_enabled || !cfg_.discrete.timing_opt_enabled) return;
  auto& d = data_collections_;
  const auto& db = placedb_;
  auto factory = [this](const ops::VirtualDensityLayout& layout) {
    auto& data = data_collections_;
    const auto& db = placedb_;
    const auto m2 = effective_m2_pg_rail_density_weight(cfg_);
    return std::make_shared<ops::ElectricPotential>(
        layout.size_x, layout.size_y, data.bin_center_x_padded(db, 0, num_bins_x),
        data.bin_center_y_padded(db, 0, num_bins_y), data.geom.target_density, db.xl, db.yl, db.xh, db.yh,
        bin_size_x, bin_size_y, layout.num_movable, db.num_terminals, db.num_filler_nodes, 0,
        static_cast<int64_t>(cfg_.device.deterministic_flag), layout.sorted_node_map, layout.movable_macro_mask,
        db.num_terminal_NIs, cfg_.gp.iopin_density_weight,
        m2 > 0 ? data.geom.m2_pg_rail_density_boxes : torch::Tensor(), m2,
        cfg_.gp.replace_skip_energy_flag);
  };
  virtual_cell_density = std::make_shared<ops::VirtualCellDensity>(
      counts, parents, children, d.geom.node_size_x, d.geom.node_size_y, d.geom.movable_macro_mask,
      db.num_movable_nodes(), db.num_physical_nodes - db.num_movable_nodes(), db.num_filler_nodes,
      width, height, std::move(factory));
}

torch::Tensor PlaceObj::placement_density(const torch::Tensor& pos) {
  if (!virtual_cell_density || !virtual_cell_density->active(pos)) return op_collections_.density_op->forward(pos);
  auto geometry = timing_geometry_for_pos(pos);
  ++virtual_density_evaluations;
  if (torch::GradMode::is_enabled() && pos.requires_grad()) ++virtual_density_gradient_evaluations;
  return virtual_cell_density->forward(pos, geometry.new_x, geometry.new_y);
}

std::pair<torch::Tensor, torch::Tensor> PlaceObj::combined_density_overflow(const torch::Tensor& pos) {
  if (!virtual_cell_density || !virtual_cell_density->active(pos)) return op_collections_.density_overflow_op->forward(pos);
  auto geometry = timing_geometry_for_pos(pos);
  ++virtual_overflow_evaluations;
  return virtual_cell_density->overflow(pos, geometry.new_x, geometry.new_y);
}

Params::Json PlaceObj::virtual_density_summary() const {
  if (virtual_cell_density) virtual_cell_density->active(data_collections_.pos);
  auto result = virtual_cell_density ? virtual_cell_density->metadata : Params::Json::object();
  result["enabled"] = cfg_.discrete.joint_segment_virtual_density_enabled;
  result["density_evaluations"] = virtual_density_evaluations;
  result["density_gradient_evaluations"] = virtual_density_gradient_evaluations;
  result["overflow_evaluations"] = virtual_overflow_evaluations;
  return result;
}

/// build_adjust_node_area: reserve virtual buffers in the same placement
/// capacity without inflating them. Modularity clusters are not migrated.
void PlaceObj::build_adjust_node_area() {
  torch::NoGradGuard no_grad;
  auto& d = data_collections_;
  const auto& db = placedb_;
  const int64_t nm = db.num_movable_nodes();
  const int64_t nf = db.num_filler_nodes;
  auto total_movable_area = (d.geom.node_size_x.slice(0, 0, nm) * d.geom.node_size_y.slice(0, 0, nm)).sum();
  auto total_filler_area = nf > 0 ? (d.geom.node_size_x.slice(0, -nf) * d.geom.node_size_y.slice(0, -nf)).sum()
                                  : d.geom.node_size_x.new_full({}, 0.0);
  auto total_place_area = (total_movable_area + total_filler_area) / d.geom.target_density;
  double virtual_area = 0.0;
  if (cfg_.discrete.timing_opt_enabled) {
    if (virtual_cell_density) virtual_area = virtual_cell_density->area(d.pos);
    total_place_area = total_place_area.new_full({}, flows::capture_area(d, db).capacity);
  }
  ops::AdjustNodeArea::Options o;
  o.flat_node2pin_map = d.conn.flat_node2pin_map;
  o.flat_node2pin_start_map = d.conn.flat_node2pin_start_map;
  o.pin_weights = d.geom.pin_weights;
  if (d.geom.original_node_size_x.defined() && d.geom.original_node_size_y.defined()
      && d.geom.original_node_size_x.numel() >= nm && d.geom.original_node_size_y.numel() >= nm) {
    o.original_node_size_x = d.geom.original_node_size_x.slice(0, 0, nm).detach().clone();
    o.original_node_size_y = d.geom.original_node_size_y.slice(0, 0, nm).detach().clone();
    o.original_node_area = (o.original_node_size_x * o.original_node_size_y).detach().clone();
  }
  o.use_overlap_average_reference = cfg_.routability.fast_egr_area_adjust_flag;
  o.xl = db.routing_grid_xl;
  o.yl = db.routing_grid_yl;
  o.xh = db.routing_grid_xh;
  o.yh = db.routing_grid_yh;
  o.num_movable_nodes = nm;
  o.num_filler_nodes = nf;
  o.route_num_bins_x = o.pin_num_bins_x = db.num_routing_grids_x;
  o.route_num_bins_y = o.pin_num_bins_y = db.num_routing_grids_y;
  o.total_place_area = total_place_area.item<double>();
  o.total_whitespace_area = (total_place_area - total_movable_area - virtual_area).item<double>();
  o.virtual_cell_area = virtual_area;
  o.max_route_opt_adjust_rate = cfg_.routability.max_route_opt_adjust_rate;
  o.route_opt_adjust_exponent = cfg_.routability.route_opt_adjust_exponent;
  o.max_pin_opt_adjust_rate = cfg_.routability.max_pin_opt_adjust_rate;
  o.inflation_area_budget_ratio = cfg_.routability.inflation_area_budget_ratio;
  o.area_adjust_stop_ratio = cfg_.routability.area_adjust_stop_ratio;
  o.route_area_adjust_stop_ratio = cfg_.routability.route_area_adjust_stop_ratio;
  o.pin_area_adjust_stop_ratio = cfg_.routability.pin_area_adjust_stop_ratio;
  o.unit_pin_capacity = d.geom.unit_pin_capacity.item<double>();
  o.inflation_filler_consumption_mode = to_string(cfg_.routability.inflation_filler_consumption_mode);
  adjust_node_area_op = std::make_shared<ops::AdjustNodeArea>(o);
}

void PlaceObj::refresh_routability_operators() { build_adjust_node_area(); }

std::tuple<bool, bool, bool> PlaceObj::adjust_node_area(const torch::Tensor& pos, const torch::Tensor& route_utilization_map,
                                                        const torch::Tensor& pin_utilization_map,
                                                        std::optional<double> fixed_target_area,
                                                        const torch::Tensor& node_inflation_scale) {
  auto& d = data_collections_;
  torch::Tensor crit_scale = node_inflation_scale;
  if (!crit_scale.defined() && op_collections_.timing_propagation_op) {
    const auto& timing = *op_collections_.timing_propagation_op;
    torch::Tensor pslack;
    if (timing.pin_slack.defined() && timing.pin_slack.numel() > 0) {
      pslack = timing.pin_slack.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    } else if (timing.pin_slack_live_snapshot.defined() && timing.pin_slack_live_snapshot.numel() > 0) {
      pslack = timing.pin_slack_live_snapshot.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    }
    const int64_t nm = placedb_.num_movable_nodes();
    if (pslack.defined() && nm > 0 && static_cast<int64_t>(placedb_.flat_node2pin_start_map.size()) > nm) {
      const double* sp = pslack.data_ptr<double>();
      const int64_t np = pslack.numel();
      double min_wns = 0.0;
      for (int64_t p = 0; p < np; ++p) {
        if (std::isfinite(sp[p]) && sp[p] < min_wns) min_wns = sp[p];
      }
      if (min_wns < -1.0) {
        const double ref_neg = std::max(1.0, -0.5 * min_wns);
        std::vector<float> scales(static_cast<size_t>(nm), 1.0f);
        int64_t protected_cnt = 0;
        for (int64_t i = 0; i < nm; ++i) {
          const int32_t beg = placedb_.flat_node2pin_start_map[static_cast<size_t>(i)];
          const int32_t end = placedb_.flat_node2pin_start_map[static_cast<size_t>(i + 1)];
          double node_min_slack = 0.0;
          for (int32_t k = beg; k < end; ++k) {
            const int32_t pid = placedb_.flat_node2pin_map[static_cast<size_t>(k)];
            if (pid >= 0 && pid < np && std::isfinite(sp[pid]) && sp[pid] < node_min_slack) {
              node_min_slack = sp[pid];
            }
          }
          if (node_min_slack < 0.0) {
            const double crit = std::clamp(-node_min_slack / ref_neg, 0.0, 1.0);
            scales[static_cast<size_t>(i)] = static_cast<float>(0.65 - 0.30 * crit);
            ++protected_cnt;
          }
        }
        if (protected_cnt > 0) {
          crit_scale = torch::tensor(scales, torch::kFloat32).to(pos.device(), pos.scalar_type());
          std::clog << "[Inflation-CritGuard] protected_nodes=" << protected_cnt << "/" << nm
                    << " wns=" << min_wns << " ps (scale=0.35..0.65)\n";
        }
      }
    }
  }
  torch::Tensor orig_area;
  const int64_t nm_orig = placedb_.num_movable_nodes();
  if (d.geom.original_node_size_x.defined() && d.geom.original_node_size_y.defined()
      && d.geom.original_node_size_x.numel() >= nm_orig && d.geom.original_node_size_y.numel() >= nm_orig) {
    orig_area = d.geom.original_node_size_x.slice(0, 0, nm_orig) * d.geom.original_node_size_y.slice(0, 0, nm_orig);
  }
  auto result = adjust_node_area_op->forward(pos, d.geom.node_size_x, d.geom.node_size_y, d.geom.pin_offset_x, d.geom.pin_offset_y,
                                             d.geom.target_density, route_utilization_map, pin_utilization_map, fixed_target_area,
                                             crit_scale, orig_area, d.geom.original_node_size_x, d.geom.original_node_size_y);
  if (std::get<0>(result)) ops::routability::sync_node_areas(d, cfg_.routability.inflation_sync_node_areas_flag);
  return result;
}

}  // namespace ecc_placeopt
