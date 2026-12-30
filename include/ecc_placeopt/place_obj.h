#pragma once

/// @file place_obj.h
/// @brief dreamplace/PlaceObj.py: placement and fixed-master timing objective.
///
/// Ported for place_only and the size_only objective of lut_action sizing,
/// with the GPUGR-driven cell inflation ops of routability_opt_flag and the
/// L-shape routability term (discrete GPUGR L directions), without
/// RUDY/iRT/pin-utilization maps, fence regions or macro overlap. Construction rejects configurations that would take any of
/// those branches.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/flows/hold_timing.h>
#include <ecc_placeopt/eval_metrics.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/adjust_node_area/adjust_node_area.h>
#include <ecc_placeopt/ops/electric_potential/electric_potential.h>
#include <ecc_placeopt/ops/gpugr/gpugr.h>
#include <ecc_placeopt/ops/routability/l_shape_routability.h>
#include <ecc_placeopt/ops/logsumexp_wirelength/logsumexp_wirelength.h>
#include <ecc_placeopt/ops/size_interpolated_pin/size_interpolated_pin.h>
#include <ecc_placeopt/ops/weighted_average_wirelength/weighted_average_wirelength.h>
#include <ecc_placeopt/ops/buffer_insertion/virtual_cell_density.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/params.h>
#include <ecc_placeopt/tensor_identity.h>

#include <torch/torch.h>

#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace ecc_placeopt {

namespace flows { class StarTdp; }
namespace ops {
struct DiscreteActionContext;
class MacroExclusionField;
}

/// PreconditionOp: divides the gradient by density_weight * node area plus
/// the net-weight (or pin-count) term, clamped at 1.
class PreconditionOp {
 public:
  PreconditionOp(const MacroPlaceDB& placedb, const PlaceDataCollection& data_collections,
                 const PlaceOpCollection& op_collections, bool precond_pin_count_flag, bool use_net_weights);

  torch::Tensor operator()(torch::Tensor grad, const torch::Tensor& density_weight,
                           const torch::Tensor& curvature = {});
  /// apply_components: precondition several gradients with one state step.
  void apply_components(const std::vector<torch::Tensor*>& grads, const torch::Tensor& density_weight,
                        const torch::Tensor& curvature = {});
  void set_overflow(const torch::Tensor& overflow);

  double alpha = 1.0;
  int64_t iteration = 0;
  torch::Tensor best_overflow;
  torch::Tensor last_d_metric_base;
  torch::Tensor last_d_metric_timing_x;
  torch::Tensor last_d_metric_timing_y;

 private:
  friend class PlaceObj;
  torch::Tensor build_precondition(const torch::Tensor& density_weight) const;

  const MacroPlaceDB& placedb_;
  const PlaceDataCollection& data_collections_;
  const PlaceOpCollection& op_collections_;
  bool precond_pin_count_flag_;
  bool use_net_weights_;
};

/// The five values returned by PlaceObj._pin_caps_from_offsets.
struct PinCaps {
  torch::Tensor pin2libpin_flat_ids, inst_pins_mask;
  torch::Tensor pin_cap_base, pin_rcap_base, pin_fcap_base;
};

struct TimingGeometry {
  torch::Tensor pin_pos, pin_pos_for_steiner, new_x, new_y;
};

struct TimingGradBalanceSummary {
  bool populated = false;
  bool evaluated = false;
  std::string status = "disabled";
  bool initialized = true;
  double target_ratio = 0.0;
  double weight_applied = 1.0;
  double wirelength_grad_norm = 0.0;
  double timing_grad_norm = 0.0;
  std::optional<double> timing_to_wirelength_grad_ratio;
  std::optional<double> weight_raw;
  bool weight_clamped = false;
  std::optional<double> weighted_timing_to_wirelength_grad_ratio;
  std::optional<int64_t> iteration;
  std::optional<double> overflow;
  std::optional<std::string> lane;
  std::optional<std::vector<std::string>> enabled_terms;
  std::optional<double> timing_wns_coeff;
  std::optional<double> timing_tns_coeff;
  std::optional<std::string> reset_reason;

  Params::Json to_json() const;
};

struct TimingObjectiveComponents {
  torch::Tensor timing;
  torch::Tensor slew;
  torch::Tensor cap;
  torch::Tensor leakage;
  torch::Tensor hold;

  template <typename Fn>
  void for_each(Fn&& fn) const {
    fn("timing", timing);
    fn("slew", slew);
    fn("cap", cap);
    fn("leakage", leakage);
    fn("hold", hold);
  }
};

struct TimingObjectiveTerms {
  bool valid = false;
  TimingObjectiveLane lane = TimingObjectiveLane::TimingOnly;
  double wns_coeff = 0.0;
  double tns_coeff = 0.0;
  std::vector<std::string> enabled_terms;
  std::array<double, 4> weights{1.0, 1.0, 1.0, 0.0};
  std::array<torch::Tensor, 4> raw_terms;
  std::array<torch::Tensor, 4> weighted_terms;
  ops::CriticalEndpointPruningSelection critical_endpoint_pruning;
  std::vector<std::string> detached_zero_terms;
  bool hold_enabled = false;
  double hold_wns_coeff = 0.0;
  double hold_tns_coeff = 0.0;
  double setup_margin_ns = 0.0;
  double hold_margin_ns = 0.0;
  torch::Tensor hold_loss;
  torch::Tensor total_loss;
  TimingGradBalanceSummary grad_balance;

  double total_loss_value() const;
  std::optional<double> raw_timing() const;
  std::optional<double> raw_slew_ns() const;
  std::optional<double> raw_cap_pf() const;
  std::optional<double> raw_leakage_mw() const;
  double weighted_timing() const;
  double weighted_slew() const;
  double weighted_cap() const;
  double weighted_leakage() const;
  double hold_loss_value() const;
  Params::Json to_json() const;
};

class PlaceObj {
 public:
  /// stage_cfg: one entry of cfg.gp.stages.
  PlaceObj(double density_weight, const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
           PlaceDataCollection& data_collections, PlaceOpCollection& op_collections,
           const GlobalPlaceStageConfig& stage_cfg);
  PlaceOpCollection& op_collections() { return op_collections_; }
  const PlaceOpCollection& op_collections() const { return op_collections_; }
  PlaceDataCollection& data_collections() { return data_collections_; }
  const PlaceDataCollection& data_collections() const { return data_collections_; }
  const MacroPlaceDB& placedb() const { return placedb_; }
  const PlaceOptConfig& cfg() const { return cfg_; }

  /// wirelength + density_factor * density_weight * density
  torch::Tensor obj_fn(const torch::Tensor& pos, bool detach_wirelength = false);
  /// Shared by the GP objective and density-weight initialization.
  torch::Tensor placement_density(const torch::Tensor& pos);
  std::pair<torch::Tensor, torch::Tensor> combined_density_overflow(const torch::Tensor& pos);
  /// Install a view for the current segment runtime lease. Endpoint ids use
  /// the live Steiner domain; replacing the lease invalidates its caches.
  void install_segment_virtual_density(const torch::Tensor& counts, const torch::Tensor& parent_ids,
                                       const torch::Tensor& child_ids, double buffer_width, double buffer_height);
  Params::Json virtual_density_summary() const;
  /// objective and preconditioned pos.grad
  std::pair<torch::Tensor, torch::Tensor> obj_and_grad_fn(const torch::Tensor& pos);
  /// _is_size_only_mode
  bool is_size_only_mode() const;
  /// _continuous_density_area_penalty (size_only/joint); undefined when inactive.
  torch::Tensor continuous_density_area_penalty() const;
  /// refresh_after_geometry_change: density op caches and the geometry cache.
  void refresh_after_geometry_change();
  double size_density_area_weight = .1;
  std::shared_ptr<ops::VirtualCellDensity> virtual_cell_density;
  int64_t virtual_density_evaluations = 0, virtual_overflow_evaluations = 0;
  int64_t virtual_density_gradient_evaluations = 0;
  torch::Tensor size_density_area_penalty;
  /// | x_k - x_k_1 |_2 / | g_k - g_k_1 |_2 after a step of lr
  torch::Tensor estimate_initial_learning_rate(const torch::Tensor& x_k, double lr);
  /// _initialize_density_weight with params.density_weight as scale
  torch::Tensor initialize_density_weight();
  /// initialize_restart_density_weight: _initialize_density_weight with
  /// params.inflation_density_weight_scale after a geometry epoch.
  torch::Tensor initialize_restart_density_weight();
  double inflation_density_weight_restart_scale = std::nan("");
  double density_weight_grad_norm_ratio = std::nan("");
  /// refresh_routability_operators: rebuild the ops whose bins follow the
  /// routing grid (adjust_node_area_op; pin_utilization is not built).
  void refresh_routability_operators();
  /// L-shape routability (PlaceObj.init_l_shape_routability,
  /// l_shape_routability_obj, start_l_shape_weight_controller,
  /// reset_l_shape_weight_state, ops/routability/l_shape_gradient.py).
  void init_l_shape_routability(double wire_width, int64_t num_bins_x, int64_t num_bins_y, const ops::LShapeTargets& targets);
  void reset_l_shape_weight_state();
  void start_l_shape_weight_controller(int64_t iteration);
  void set_l_shape_outer_iteration(std::optional<int64_t> iteration) { l_shape_outer_iteration = iteration; }
  /// apply_l_shape_gradient: adds the weighted L-shape term to obj and pos.grad.
  torch::Tensor apply_l_shape_gradient(const torch::Tensor& pos, torch::Tensor obj, const torch::Tensor& wirelength_grad_raw);
  bool use_l_shape_routability = false, enable_l_shape_routability = false;
  std::unique_ptr<ops::LShapeRoutabilityOp> l_shape_routability_op;
  torch::Tensor l_shape_routability_weight;  ///< [1]
  double l_shape_routability_weight_init = 0.0, l_shape_grad_target_ratio = 0.2, l_shape_weight_momentum = 0.1;
  double l_shape_weight_min = 1e-12, l_shape_weight_max = 1.0, l_shape_weight_max_multiplier = 10.0;
  bool l_shape_weight_initialized = false;
  std::optional<double> l_shape_weight_anchor;
  std::optional<int64_t> l_shape_outer_iteration;
  std::optional<int64_t> l_shape_weight_last_update_iter;
  /// LShapePolicy state on the model
  bool l_shape_auto_disabled = false, l_shape_ratio_guard_disabled = false, l_shape_inflation_guard_disabled = false;
  bool l_shape_paused_for_inflation = false;
  double l_shape_reenable_threshold_base = 0.2, l_shape_reenable_threshold = 0.2;
  int64_t l_shape_reenable_count = 0, l_shape_reenable_descend_streak = 0;
  std::optional<double> l_shape_reenable_last_overflow;
  std::optional<double> l_shape_overflow_ema, l_shape_overflow_last;

  /// Tier-1 dynamic GGR trigger, auto-activation, and diff->inflation state
  struct LShapeAutoActState {
    struct Entry {
      std::optional<double> hpwl;
      double ov = 0.0;
      std::optional<double> md;
    };
    std::vector<Entry> hist;
    double min_hpwl = std::numeric_limits<double>::infinity();
    bool in_expansion = false;
    bool hpwl_turned_over = false;
    double peak_drop = 0.0;
    int64_t decel_streak = 0;
    int64_t desc_streak = 0;
  };
  struct LShapePostInflaState {
    struct Entry {
      double ov = 0.0;
      std::optional<double> md;
    };
    std::vector<Entry> hist;
    double bounce_peak = 0.0;
    bool passed_bounce = false;
    double peak_drop = 0.0;
    int64_t decel_streak = 0;
    int64_t desc_streak = 0;
  };
  struct InflationAutoActState {
    struct Entry {
      double ov = 0.0;
      std::optional<double> md;
    };
    std::vector<Entry> hist;
    int64_t desc_streak = 0;
  };

  bool l_shape_inflation_paused = false;
  std::optional<double> l_shape_init_force_balance_dw;
  std::optional<double> l_shape_activation_density_weight;
  std::optional<double> l_shape_activation_overflow;
  std::optional<int64_t> l_shape_activation_iteration;
  std::optional<double> l_shape_activation_max_density;
  std::string l_shape_activation_reason;
  std::optional<int64_t> l_shape_active_since_iter;
  double l_shape_inflation_start_overflow = 0.10;
  double l_shape_inflation_bounce_peak = 0.10;
  std::optional<double> l_shape_inflation_pause_last_overflow;
  int64_t l_shape_inflation_pause_descend_streak = 0;
  std::optional<LShapeAutoActState> l_shape_auto_act_state;
  std::optional<LShapePostInflaState> l_shape_post_infla_state;
  std::optional<InflationAutoActState> inflation_auto_act_state;

  std::optional<std::pair<torch::Tensor, torch::Tensor>> l_shape_ggr_ref_centers;
  torch::Tensor l_shape_ggr_ref_weights;
  torch::Tensor last_l_shape_mov_raw_grad_norm;
  int64_t l_shape_last_topo_refresh_iter = -1000000;
  int64_t l_shape_ggr_refresh_count = 0;
  std::vector<double> l_shape_dynamic_ov_hist;

  /// routability_opt_flag ops (op_collections.gpugr_congestion_map_op and
  /// adjust_node_area_op in Python).
  std::shared_ptr<ops::GPUGR> gpugr_congestion_map_op;
  std::shared_ptr<ops::AdjustNodeArea> adjust_node_area_op;
  /// build_adjust_node_area_op: the op over the shared data tensors; syncs
  /// node_areas when the area changed.
  std::tuple<bool, bool, bool> adjust_node_area(const torch::Tensor& pos, const torch::Tensor& route_utilization_map,
                                                const torch::Tensor& pin_utilization_map,
                                                std::optional<double> fixed_target_area = std::nullopt,
                                                const torch::Tensor& node_inflation_scale = torch::Tensor());
  double base_gamma() const;
  void update_gamma(int64_t iteration, const torch::Tensor& overflow, double base_gamma);

  static std::pair<torch::Tensor, torch::Tensor> pin_2_libpin_ids(
      const torch::Tensor& inst_libcell_offset, const PlaceDataCollection& data);
  static PinCaps pin_caps_from_offsets(const torch::Tensor& inst_libcell_offset, const PlaceDataCollection& data);
  std::array<torch::Tensor, 3> pin_caps_op(const torch::Tensor& inst_libcell_offset, const PlaceDataCollection& data);
  torch::Tensor pin2libpin_flat_ids, inst_pins_mask, output_pin_mask;

  /// PlaceObj.timing_obj and _timing_loss, with no sizing/action owner.
  ops::TimingMetrics timing_obj(const torch::Tensor& pos, const std::optional<std::string>& surrogate_mode = std::nullopt,
                                ops::DiscreteActionContext* discrete_action_context = nullptr);
  std::shared_ptr<flows::StarTdp> star_tdp;
  std::shared_ptr<ops::MacroExclusionField> macro_exclusion_field;
  double current_star_base_stiffness();
  ops::TimingMetrics refresh_star_tdp(const torch::Tensor& pos, int64_t iteration, double overflow,
                                      double predicted_next_steps = 0.0);
  void begin_star_step(const torch::Tensor& pos, double alpha, int64_t iteration = -1);
  void end_star_step(const torch::Tensor& u, const torch::Tensor& v);
  torch::Tensor star_curvature(const torch::Tensor& pos) const;
  double last_star_step_alpha() const { return star_step_alpha_; }
  /// _active_discrete_action_context, valid only inside timing_obj.
  ops::DiscreteActionContext* active_discrete_action_context = nullptr;
  /// action_pin_caps.target_pin_ids / invalidate_instances
  std::pair<torch::Tensor, torch::Tensor> action_target_pin_ids(const ops::DiscreteActionContext& context, int64_t action) const;
  void invalidate_action_instances(ops::DiscreteActionContext& context, int64_t action, const torch::Tensor& invalid_pins) const;
  /// _apply_discrete_action_limits
  std::pair<torch::Tensor, torch::Tensor> apply_discrete_action_limits(torch::Tensor slew_limits, torch::Tensor cap_limits) const;
  torch::Tensor timing_loss(const ops::TimingMetrics& metrics);
  torch::Tensor timing_objective_term_components(const torch::Tensor& wns, const torch::Tensor& tns);
  TimingGeometry timing_geometry_for_pos(const torch::Tensor& pos);
  void clear_timing_geometry_cache();
  torch::Tensor get_total_leakage_tensor() const;
  TimingMetricSnapshot timing_metric_snapshot();
  std::vector<std::string> timing_objective_lane_enabled_terms() const;
  bool timing_grad_balance_scales_term(const std::string& term_name) const;

  static TimingGradBalanceSummary timing_grad_balance_from_norms(double wirelength_grad_norm, double timing_grad_norm,
      double target_ratio, double min_weight = 1e-6, double max_weight = 1e6, double eps = 1e-12);
  TimingGradBalanceSummary apply_timing_grad_balance_state(const TimingGradBalanceSummary& state);
  TimingGradBalanceSummary reset_timing_grad_balance(const std::string& reason = "restart");
  TimingGradBalanceSummary initialize_timing_grad_balance(const torch::Tensor& pos, int64_t iteration, const torch::Tensor& overflow);
  void advance_timing_coeff_growth(double factor);
  std::optional<std::array<double, 2>> timing_coeff_growth_base() const { return timing_coeff_growth_base_; }
  double timing_coeff_growth_multiplier() const { return timing_coeff_growth_multiplier_; }
  void restore_timing_coeff_state(const std::optional<std::array<double, 2>>& base, double multiplier,
                                  double wns_coeff, double tns_coeff) {
    timing_coeff_growth_base_ = base;
    timing_coeff_growth_multiplier_ = multiplier;
    timing_wns_coeff = wns_coeff;
    timing_tns_coeff = tns_coeff;
  }

  bool use_timing_obj = false;
  std::optional<flows::HoldObjective> hold_objective;
  int64_t invoke_timing_count = 0;
  double timing_wns_coeff = .01, timing_tns_coeff = .0001;
  double timing_grad_balance_target_ratio = .01, timing_grad_balance_weight = 1.;
  double timing_slew_weight = 1., timing_cap_weight = 1., timing_leakage_weight = 0.;
  double pin2pin_weight = .0005;
  torch::Tensor pin2pin_net_weight;
  TimingGradBalanceSummary timing_grad_balance_summary;
  TimingObjectiveTerms last_timing_objective_terms;
  TimingObjectiveComponents last_timing_objective_component_tensors;
  torch::Tensor wns, tns, ws;
  std::optional<double> max_slew_violation, max_load_cap_violation;
  int64_t ts = 0;
  torch::Tensor debug_last_pin_caps_base, debug_last_pin_rcaps_base, debug_last_pin_fcaps_base;

  torch::Tensor gamma;           ///< 0-dim, shared with the wirelength op
  torch::Tensor density_weight;  ///< [1]
  torch::Tensor init_density, density_weight_grad_precond, quad_penalty_coeff;
  torch::Tensor wirelength, density, overflow;
  int64_t density_quad_coeff = 2000;
  int64_t density_factor = 1;
  bool quad_penalty = false;
  int64_t num_bins_x, num_bins_y;
  double bin_size_x, bin_size_y;
  int64_t Lgamma_iteration, Llambda_density_weight_iteration, Lsub_iteration, routability_Lsub_iteration;
  std::shared_ptr<PreconditionOp> precondition;

 private:
  friend class flows::HoldRC;
  torch::Tensor timing_rc_cap_input_tensor(const torch::Tensor& cap) const;
  void initialize_timing_state();
  void build_timing_ops();
  torch::Tensor star_step_curvature_;
  double star_step_alpha_ = 1.;
  int64_t star_step_iteration_ = 0;
  std::optional<std::pair<double, double>> star_base_stiffness_stats_;
  void refresh_macro_exclusion_pulls(const torch::Tensor& pos, int64_t iteration);
  struct TimingGeometryCache {
    torch::Tensor pos;
    int64_t position_version;
    int64_t topology_generation;
    TimingGeometry geometry;
  };
  std::optional<TimingGeometryCache> timing_geometry_cache_;
  struct BasePinCapsCache {
    TensorIdentity offset_id, main_id_id, pin2node_id, cap_table_id;
    TensorIdentity pin_2_libpin_offset_id, main_2_cell_start_id, cell_2_libpin_start_id;
    TensorIdentity rcap_table_id, fcap_table_id;
    PinCaps value;
  };
  std::optional<BasePinCapsCache> base_pin_caps_cache_;
  std::optional<std::array<double, 2>> timing_coeff_growth_base_;
  double timing_coeff_growth_multiplier_ = 1.;
  /// Reusable payload for size-only/joint pin properties and limits.  It is
  /// deliberately absent in place-only flows, preserving fixed-master timing.
  std::shared_ptr<ops::SizingLimitCache> sizing_limit_cache_;
  /// Per-call timing model mode, set before pin-cap/limit evaluation.  The
  /// sizing-limit owner is active only for mixed/surrogate timing; lut_only
  /// deliberately uses exact current-master tables.
  std::string active_timing_surrogate_mode_ = "lut_only";
  void build_weighted_average_wl();
  void build_logsumexp_wl();
  void build_electric_overflow();
  void build_electric_potential();
  void build_update_density_weight();
  void build_noise();
  void build_adjust_node_area();
  torch::Tensor initialize_density_weight_with_scale(double density_weight_scale,
                                                     bool preserve_quad_reference = false);

  const PlaceOptConfig& cfg_;
  const MacroPlaceDB& placedb_;
  PlaceDataCollection& data_collections_;
  PlaceOpCollection& op_collections_;
};

}  // namespace ecc_placeopt
