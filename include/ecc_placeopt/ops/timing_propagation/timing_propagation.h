#pragma once

#include <ecc_placeopt/ops/cell_modeling/cell_modeling.h>
#include <ecc_placeopt/ops/timing_propagation/critical_paths.h>
#include <ecc_placeopt/ops/timing_propagation/sparse_timing.h>
#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/params.h>
#include <ecc_placeopt/tensor_identity.h>

#include <torch/torch.h>

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>

namespace ecc_placeopt::ops {

inline constexpr double SMOOTH_MAX_ALPHA = 20.0;
inline constexpr double SLEW_SQRT_EPS = 1e-8;
extern bool SMOOTH_MAX_ENABLED;

void set_smooth_max_enabled(bool enabled);
bool force_hard_pairwise_max_enabled();
torch::Tensor smooth_max(const torch::Tensor& a, const torch::Tensor& b, double alpha = SMOOTH_MAX_ALPHA);
torch::Tensor smooth_max_reduce(const torch::Tensor& x, std::optional<int64_t> dim = std::nullopt,
                                 double alpha = SMOOTH_MAX_ALPHA, bool keepdim = false);
torch::Tensor smooth_scatter_max_tau(const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src,
                                      bool include_self = true, double tau = 1.0, double eps = 1e-30);
torch::Tensor smooth_scatter_min_tau(const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src,
                                      bool include_self = true, double tau = 1.0, double eps = 1e-30);
torch::Tensor smooth_scatter_max(const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src,
                                  bool include_self = true, double alpha = SMOOTH_MAX_ALPHA, double eps = 1e-30);
torch::Tensor scatter_timing_max(const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src,
                                  bool include_self = true, const std::string& mode = "hard", double tau_ps = 1.0);
torch::Tensor scatter_timing_min(const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src,
                                  bool include_self = true, const std::string& mode = "hard", double tau_ps = 1.0);

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

struct SparseTimingSnapshot {
  SparseTimingResult result;
  std::vector<SparseTimingTrace> trace;
  int64_t topology_epoch;
  const void* master_data;
  uint32_t master_version;
  std::shared_ptr<const SparseTimingView> view;
};

/// The scalar snapshot keeps the original packed, detached CPU transfer and
/// per-check setup rows. Recovery has a separate endpoint lane.
struct ScalarTimingSnapshot {
  torch::Tensor packed, endpoint_pins, endpoint_test_ids, recovery_endpoint_pins;
  TimingPair arrivals, endpoint_slack, recovery_slack, net_delays;
  TimingLanes cell_delays;
  int64_t topology_epoch, bytes;
  std::string aggregation_mode;
  double transfer_ms;
};

using TimingSnapshot = std::variant<ScalarTimingSnapshot, SparseTimingSnapshot>;

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

struct CellModelingTimingProfile {
  bool enabled = false;
  int64_t calls = 0;
  int64_t candidate_count = 0;
  int64_t supported_count = 0;
  int64_t unsupported_count = 0;
  int64_t fixed_non_sizeable_count = 0;
  int64_t invalid_main_id_count = 0;
  double forward_ms = 0.;
  double scatter_ms = 0.;
  double total_ms = 0.;

  Params::Json to_json() const;
};

struct CellModelingTimingResult {
  torch::Tensor valid_mask;
  torch::Tensor values;
};

/// Batch surrogate query owner corresponding to timing_propagation's
/// `_surrogate_batch_entry`.  It owns only the metadata and dispatches the
/// already-migrated CellModeling public owner; PlaceObj installs it for the
/// scalar/sparse mixed/auto cell-aat boundary.
class CellModelingTimingOwner {
 public:
  CellModelingTimingOwner(std::shared_ptr<CellModeling> model, const torch::Tensor& pin2node_map,
      const torch::Tensor& inst_main_id, const torch::Tensor& inst_is_sizeable,
      const torch::Tensor& inst_size_init, const torch::Tensor& inst_vt_init,
      const torch::Tensor& lib_arc_offsets, bool profile_enabled = false);

  CellModelingTimingResult forward(const torch::Tensor& pin_ids, const torch::Tensor& pin_slew,
      const torch::Tensor& pin_net_caps, const torch::Tensor& lib_arc_idxs,
      const torch::Tensor& arc_types, const torch::Tensor& size_var, const torch::Tensor& vt_var);

  void reset_profile();
  Params::Json profile() const { return profile_.to_json(); }

 private:
  std::shared_ptr<CellModeling> model_;
  torch::Tensor pin2node_map_, inst_main_id_, inst_is_sizeable_;
  torch::Tensor inst_size_init_, inst_vt_init_, lib_arc_offsets_;
  CellModelingTimingProfile profile_;
};

}  // namespace ecc_placeopt::ops

/// timing_propagation.py: Liberty LUT queries and CPU scalar/sparse timing owner,
/// with independent min propagation. Surrogate/actions remain later P4 work.
namespace ecc_placeopt { struct PlaceDataCollection; }
namespace ecc_placeopt::flows { struct EarlyRCInputs; class HoldRC; }

namespace ecc_placeopt::ops {

class SparseTimingRuntime;
class ScalarTimingRuntime;
class EarlyPropagation;
class TimingNetProvider;
struct SparseTraversalResult;
struct EarlyTimingResult;

/// LUTS_INFO: immutable table metadata and optional interpolation caches.
struct LutsInfo {
  LutsInfo() = default;
  LutsInfo(torch::Tensor values, torch::Tensor trans_axes, torch::Tensor cap_axes, torch::Tensor dims);
  void build_2d_coeff_cache();

  torch::Tensor flat_luts_values, flat_luts_trans_table, flat_luts_cap_table, flat_luts_dim;
  torch::Tensor trans_dims_actual, cap_dims_actual;
  torch::Tensor valid_arc_mask, is_scalar, is_trans_1d, is_cap_1d, is_2d;
  torch::Tensor coeff_a, coeff_b, coeff_c, coeff_d, coeff_valid, coeff_table;
  bool has_2d_coeff_cache = false, has_full_2d_coeff_cache = false;
  bool use_2d_coeff_cache = false, use_2d_coeff_op = false;
  bool log_stage_progress = true, log_violation_shape_mismatch = true;
};

struct ArcsInfo {
  LutsInfo f_delay_luts, r_delay_luts, f_trans_luts, r_trans_luts, f_check_luts, r_check_luts;
};

struct TimingMetrics {
  torch::Tensor wns, tns, worst;
  int64_t total = 0;
};

struct TimingEvaluation {
  int64_t generation;
  TimingMetrics setup;
  std::string aggregation;
  std::shared_ptr<const EarlyTimingResult> hold;
  std::vector<std::string> hold_liberty_paths;
  Params::Json hold_phase_snapshot() const;
  Params::Json hold_report() const;
};

struct CriticalEndpointPruningSelection {
  std::string mode = "off";
  bool applied = false;
  int64_t active_endpoint_count = 0;
  torch::Tensor full_endpoint_wns_ps;
  torch::Tensor full_endpoint_tns_ps;
  torch::Tensor selected_endpoint_wns_ps;
  torch::Tensor selected_endpoint_tns_ps;
  Params::Json selector_stats;

  Params::Json to_json() const;
};

struct DiscreteActionContext;
class StarTimingAdjoint;

/// Scoped LCB->FF leaf clock arrival & slew override during a Star snapshot VJP.
struct StarClockOverride {
  torch::Tensor clk_pins;       // [C] int64 native pin IDs
  torch::Tensor leaf_row_mask;  // [C] bool: true only for movable-LCB leaf FF.CK rows
  torch::Tensor clk_r_aat;      // [C] leaf tensor (requires_grad=true)
  torch::Tensor clk_f_aat;      // [C] leaf tensor (requires_grad=true)
  torch::Tensor base_r_aat;     // [C] detached baseline STA arrival (0 on Pre-CTS)
  torch::Tensor base_f_aat;     // [C] detached baseline STA arrival
  torch::Tensor clk_r_slew;     // [C] detached rise slew
  torch::Tensor clk_f_slew;     // [C] detached fall slew
};

class TimingPropagation {
 public:
  /// _active_discrete_action_context: set by PlaceObj.timing_obj for one forward.
  DiscreteActionContext* active_discrete_action_context = nullptr;
  // Installed only for the duration of a Star snapshot VJP.
  StarTimingAdjoint* star_snapshot_adjoint = nullptr;
  StarClockOverride* star_clock_override = nullptr;
  TimingPropagation();
  TimingPropagation(const PlaceDataCollection& data, const PlaceOptConfig& cfg);
  /// Publish resized master/arc rows across a placement/timing device boundary.
  void refresh_runtime_cell_tables(const PlaceDataCollection& data);
  ~TimingPropagation();

  std::string timing_lut_2d_native_op = "auto";
  bool production_fast_loop = false;
  std::string timing_aggregation_mode = "smooth", timing_metric_scope = "setup_plus_recovery";
  double timing_aggregation_tau_ps = 2.0;
  double timing_setup_margin_ps = 0.0;
  int64_t num_pins = 0, timing_forward_count = 0, evaluation_generation = 0, critical_path_topology_epoch = 0;
  torch::Device device{torch::kCPU};
  torch::ScalarType dtype = torch::kFloat32;
  ArcsInfo arcs_info;
  std::shared_ptr<const SparseTimingView> sparse_timing_view;
  /// Optional P7 dynamic sparse-net provider. The default is empty, preserving
  /// the fixed-master sparse net path until a flow owner explicitly installs a
  /// candidate or S5B1 segment-count provider.
  std::shared_ptr<TimingNetProvider> candidate_timing_provider;
  /// Optional CPU CellModeling owner for size/VT timing.  The owner is
  /// installed by PlaceObj only for a sizing flow; fixed-master placement
  /// keeps this empty.  State getters are evaluated for every forward so
  /// logits/real_size remain part of the current autograd graph.
  std::shared_ptr<CellModelingTimingOwner> cell_modeling_timing_owner;
  std::function<torch::Tensor()> surrogate_size_var_getter;
  std::function<torch::Tensor()> surrogate_vt_var_getter;
  bool cell_modeling_active = false;
  /// The Python mode resolver only enables the surrogate for level-0 clock
  /// arcs in explicit surrogate_only mode.  Later cell arcs use
  /// cell_modeling_active for mixed/auto as well.
  bool clk2q_cell_modeling_active = false;
  torch::Tensor pin_net, pin2node_map, inrdelays, flat_inst_arcs_by_level, flat_inst_arcs_by_level_start, endpoints_timing_check_arcs;
  torch::Tensor start_points, pin_pred_start, pin_pred_pin, pin_pred_arc_id;
  torch::Tensor end_points, flat_pin_to_graph_reverse, flat_pin_to_graph_start_reverse;
  torch::Tensor pin_pair_arc_keys, flat_pin_pair_arc_start, flat_pin_pair_arc_indices;
  torch::Tensor endpoint_max_valid_by_pin, last_endpoint_slack_tensor, last_endpoint_ids_tensor;
  bool last_fast_loop_skipped_full_rat = false;
  std::optional<TimingEvaluation> last_evaluation;
  std::unique_ptr<flows::HoldRC> hold_rc;
  bool log_top_violations = true, log_violation_shape_mismatch = true, log_stage_progress = true;
  TimingPair virtual_buffer_drv;
  torch::Tensor last_total_slew_violation_tensor, last_total_cap_violation_tensor, last_total_leakage_tensor;
  std::optional<double> last_total_slew_violation, last_total_cap_violation, last_total_leakage;
  std::string critical_endpoint_pruning_mode = "off";
  int64_t critical_endpoint_top_k = 256, critical_endpoint_refresh_interval = 10;
  int64_t critical_endpoint_hysteresis_interval = 3, critical_endpoint_full_refresh_interval = 50;
  int64_t traversal_pruning_refresh_interval = 10;
  double critical_endpoint_slack_window_ps = 100.;
  std::unique_ptr<DynamicCriticalEndpointSelector> critical_endpoint_selector;
  std::vector<int64_t> last_active_endpoint_ids;
  Params::Json last_critical_endpoint_pruning_stats, last_traversal_pruning_stats, last_critical_path_extraction_stats;
  std::shared_ptr<const SparseTraversalResult> last_traversal_pruning_result;
  std::optional<int64_t> last_traversal_pruning_iteration;

  // State ownership matches _store_forward_state: live electrical vectors,
  // detached snapshots, and optional full detached reporting fields.
  torch::Tensor pin_rtran_live, pin_ftran_live, pin_net_cap_rise_live, pin_net_cap_fall_live;
  torch::Tensor pin_net_delay_rise_live, pin_net_delay_fall_live, pin_net_impulse_rise_live, pin_net_impulse_fall_live;
  torch::Tensor pin_rAAT_live_snapshot, pin_fAAT_live_snapshot, pin_rRAT_live_snapshot, pin_fRAT_live_snapshot;
  torch::Tensor pin_rslack_live_snapshot, pin_fslack_live_snapshot, pin_slack_live_snapshot;
  torch::Tensor pin_rAAT, pin_fAAT, pin_rRAT, pin_fRAT, pin_rtran, pin_ftran;
  torch::Tensor pin_net_cap_rise, pin_net_cap_fall, pin_net_delay_rise, pin_net_delay_fall;
  torch::Tensor pin_rslack, pin_fslack, pin_slack;
  torch::Tensor cell_arc_rr_delays, cell_arc_fr_delays, cell_arc_rf_delays, cell_arc_ff_delays;

  TimingMetrics forward(const TimingPair& delays, const TimingPair& impulses, const TimingPair& caps,
                        const std::string& surrogate_mode = "", const flows::EarlyRCInputs* early_rc_inputs = nullptr);
  torch::Tensor get_pin_slack() const;
  std::vector<std::vector<int64_t>> get_critical_paths(const torch::Tensor& endpoints, int64_t k = 1,
      int64_t max_depth = 0, double slack_epsilon = 1e-3) const;
  double get_total_slew_violation(const torch::Tensor& pin_mask, const torch::Tensor& slew_limits_ps) const;
  torch::Tensor get_total_slew_violation_tensor(const torch::Tensor& pin_mask, const torch::Tensor& slew_limits_ps) const;
  double get_total_cap_violation(const torch::Tensor& output_pin_mask, const torch::Tensor& cap_limits_pf) const;
  torch::Tensor get_total_cap_violation_tensor(const torch::Tensor& output_pin_mask, const torch::Tensor& cap_limits_pf) const;
  void request_critical_path_snapshot();
  void clear_critical_path_snapshot_request();
  TimingSnapshot consume_critical_path_snapshot();
  TimingPathBatch extract_setup_critical_paths(int64_t global_k = 0, int64_t max_depth = 0, double residual_tolerance_ps = 1e-3);
  TimingPathBatch extract_pin2pin_critical_paths(int64_t global_k = 0, int64_t max_depth = 0, double residual_tolerance_ps = 1e-3);
  TimingPathBatch extract_critical_paths_from_snapshot(const TimingSnapshot& snapshot, int64_t global_k,
      int64_t max_depth, double residual_tolerance_ps, bool include_recovery);
  void invalidate_critical_path_topology();
  DynamicCriticalEndpointSelector& ensure_critical_endpoint_selector();
  void update_critical_endpoint_pruning_state(int64_t iteration);
  void refresh_traversal_pruning_state(int64_t iteration);
  std::optional<EndpointIncidenceResult> compute_active_endpoint_incidence(const torch::Tensor& active_endpoint_ids = {});
  TimingPair effective_setup_wns_tns(const torch::Tensor& full_wns, const torch::Tensor& full_tns) const;
  std::tuple<torch::Tensor, torch::Tensor, CriticalEndpointPruningSelection> select_critical_endpoint_timing(
      const torch::Tensor& full_wns, const torch::Tensor& full_tns) const;
  Params::Json build_critical_endpoint_pruning_artifact(int64_t iteration) const;
  const SparseTimingRuntime* sparse_runtime() const { return sparse_runtime_.get(); }
  SparseTimingRuntime* sparse_runtime() { return sparse_runtime_.get(); }
  const ScalarTimingRuntime* scalar_runtime() const { return scalar_runtime_.get(); }

  std::string resolve_timing_lut_2d_native_op_mode(const std::string& value) const;
  bool use_lut_2d_native_op_for_tensor(const torch::Tensor& tensor) const;
  torch::Tensor lut_entry_1d_vectorized(const torch::Tensor& x, const torch::Tensor& x_table,
                                        const torch::Tensor& y_table, const torch::Tensor& actual_dims) const;
  torch::Tensor lut_entry_2d_vectorized(const torch::Tensor& trans, const torch::Tensor& caps,
                                        const torch::Tensor& trans_axes, const torch::Tensor& cap_axes,
                                        const torch::Tensor& values, const torch::Tensor& trans_dims,
                                        const torch::Tensor& cap_dims, const torch::Tensor& coeff_a = {},
                                        const torch::Tensor& coeff_b = {}, const torch::Tensor& coeff_c = {},
                                        const torch::Tensor& coeff_d = {}, const torch::Tensor& coeff_valid = {},
                                        const torch::Tensor& coeff_table = {}) const;
  torch::Tensor lut_entry_vectorized(const torch::Tensor& lib_cell_idxs, const torch::Tensor& trans,
                                      const torch::Tensor& caps, const torch::Tensor& arc_idxs,
                                      const LutsInfo& info) const;
  static torch::Tensor eval_lut_entry_vectorized(const torch::Tensor& trans, const torch::Tensor& caps,
                                                 const torch::Tensor& indices, const LutsInfo& info,
                                                 bool use_2d_native_op);

 private:
  friend class SparseTimingRuntime;
  friend class ScalarTimingRuntime;
  std::unique_ptr<SparseTimingRuntime> sparse_runtime_;
  std::unique_ptr<ScalarTimingRuntime> scalar_runtime_;
  std::unique_ptr<EarlyPropagation> early_propagation_;
  bool critical_path_snapshot_requested_ = false;
  std::optional<TimingSnapshot> critical_path_snapshot_;
  std::unique_ptr<SetupCriticalPathExtractor> setup_critical_path_extractor_;
  std::unique_ptr<CriticalEndpointTraversalPruner> traversal_pruner_;
  std::string traversal_pruner_topology_source_;
  CriticalEndpointTraversalPruner& ensure_scalar_traversal_pruner();
  Params::Json empty_traversal_pruning_stats(std::optional<int64_t> iteration, const std::string& reason) const;
  std::array<torch::Tensor, 3> prepare_violation_inputs(const torch::Tensor& values, const torch::Tensor& pin_mask,
                                                       const torch::Tensor& limits, const std::string& name) const;
  void store_forward_state(const TimingPair& arrivals, const TimingPair& required, const TimingPair& slew,
                           const TimingPair& caps, const TimingPair& delays, const TimingPair& impulses,
                           const torch::Tensor& slack, const TimingLanes& cell_delays,
                           const torch::Tensor& scalar_slack = {});
};

torch::Tensor lut_entry_indexed(const torch::Tensor& trans, const torch::Tensor& caps,
                                const torch::Tensor& indices, const LutsInfo& info);

}  // namespace ecc_placeopt::ops

/// timing_propagation.py's physical-pin (non-sparse) CPU LUT execution.
namespace ecc_placeopt::ops {

/// Tensor snapshot of the scalar constructor's physical graph and constraints.
/// Clock arcs/legacy setup rows keep clock-local input ids; net/cell output
/// columns and recovery rows use physical pin ids, as in the exported arrays.
struct ScalarTimingData {
  TimingPair input_delays, input_slew, clock_slew, endpoint_required, backend_endpoint_slew;
  torch::Tensor start_points, end_points, clock_pins, net_arcs, net_arcs_start, net_driver;
  torch::Tensor constraints, constraint_valid, check_valid;
  torch::Tensor ff_ids, flat_pin_to_graph, flat_pin_to_graph_reverse;
};

class ScalarTimingRuntime {
 public:
  ScalarTimingRuntime(TimingPropagation& timing, const PlaceDataCollection& data);
  ScalarTimingRuntime(TimingPropagation& timing, ScalarTimingData data);
  TimingMetrics forward(const TimingPair& delays, const TimingPair& impulses, const TimingPair& caps);
  const ScalarTimingData& data() const { return data_; }

 private:
  TimingLanes calculate_clk2q_aat(const TimingLanes& pins, const TimingPair& caps);
  std::pair<TimingLanes, TimingLanes> calculate_cell_aat(const torch::Tensor& arcs, const TimingLanes& pins,
      const TimingPair& caps, bool need_delays);
  TimingLanes calculate_net_aat(const torch::Tensor& nets, const TimingLanes& pins,
      const TimingPair& delays, const TimingPair& impulses);
  TimingPair calculate_setup_rat(TimingPair required, const TimingPair& slew);
  TimingPair calculate_recovery_rat(TimingPair required, const TimingPair& slew);
  TimingPair calculate_cell_rat(const torch::Tensor& arcs, const TimingPair& required, const TimingLanes& delays);
  TimingPair calculate_net_rat(const torch::Tensor& endpoints, const TimingPair& required, const TimingPair& delays);
  torch::Tensor timing_metric_endpoint_mask() const;
  void validate_runtime_indices() const;
  void capture_critical_path_snapshot(const TimingLanes& pins, const TimingPair& required,
      const TimingPair& net_delays, const TimingLanes& cell_delays);
  TimingLanes aggregate(const torch::Tensor& outputs, const TimingLanes& pins, const TimingLanes& updates, bool native_lanes) const;

  TimingPropagation& timing_;
  ScalarTimingData data_;
  torch::Tensor constraint_pins_, constraint_test_ids_;
  TimingPair constraint_required_;
};

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

class SparseTopology;
class SparseTimingCudaGraph;

/// sparse_runtime.py: fixed-master LUT execution and reporting. Pruning,
/// surrogate models and dynamic buffer providers are integrated separately.
class SparseTimingRuntime {
 public:
  explicit SparseTimingRuntime(TimingPropagation& timing);
  ~SparseTimingRuntime();
  TimingMetrics forward(const TimingPair& delays, const TimingPair& impulses, const TimingPair& caps);
  SparseTopology& topology();
  uint64_t master_epoch() const { return master_epoch_; }

  TimingPropagation& timing;
  int64_t topology_epoch;
  std::shared_ptr<const SparseTimingView> view;
  SparseTimingSchedule schedule;
  torch::Tensor endpoint_validity;
  std::optional<SparseTimingResult> last_result;
  std::vector<SparseTimingTrace> last_trace;

 private:
  torch::Tensor dynamic_checks_;
  std::vector<torch::Tensor> cell_arcs_;
  TensorIdentity master_id_;
  std::vector<TensorIdentity> graph_table_ids_;
  const void* master_data_ = nullptr;
  uint32_t master_version_ = 0;
  uint64_t master_epoch_ = 0;
  std::unique_ptr<SparseTopology> topology_;
  std::unique_ptr<SparseTimingCudaGraph> cuda_graph_;
  std::shared_ptr<const SparseTraversalResult> pruning_result_;
  SparseArrivalPlan arrival_plan_;
  torch::Tensor active_states_;
  std::pair<const SparseArrivalPlan*, torch::Tensor> arrival_selection(bool need_delays);
  void bind_masters();
  torch::Tensor check_values(const TimingLanes& lanes);
};

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

struct SparseTraversalResult {
  torch::Tensor kept_flat_arc_indices, kept_level_offsets, kept_counts_by_level, kept_state_indices;
  int64_t active_inst_count, active_arc_count, dropped_arc_count, parallel_task_count;
  double preparation_runtime_ms;
};

/// sparse_topology.py: adapt state identities to the original native graph
/// helpers, then project results back to physical pins and base cell arc ids.
class SparseTopology {
 public:
  explicit SparseTopology(TimingPropagation& timing);
  SparseTraversalResult refresh(const torch::Tensor& endpoints) const;
  EndpointIncidenceResult endpoint_incidence(const torch::Tensor& endpoints) const;
  SparsePathBatch extract(const SparseTimingSnapshot& snapshot, int64_t global_k = 0,
      int64_t max_depth = 0, double residual_tolerance_ps = 1e-3, bool include_recovery = false) const;

  torch::Tensor state_pin, base_cells, legal_states;

 private:
  torch::Tensor endpoint_states(const torch::Tensor& endpoints) const;
  TimingPropagation& timing_;
  std::unique_ptr<SetupCriticalPathExtractor> extractor_;
  std::unique_ptr<CriticalEndpointTraversalPruner> pruner_;
};

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

struct CriticalityMaps {
  std::map<int64_t, double> sink_slack_by_pin;
  std::map<int64_t, int64_t> npath_by_pin;
  Params::Json summary;
};

CriticalityMaps build_criticality_maps_from_timing_outputs(const torch::Tensor& pin_slack,
    const std::optional<EndpointIncidenceResult>& incidence = std::nullopt);
CriticalityMaps build_criticality_maps_from_timing_op(TimingPropagation& timing, const torch::Tensor& active_endpoint_ids = {});

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

Params::Json build_critical_path_rows(const TimingPathBatch& batch, const TimingPropagation& timing,
    const std::vector<std::string>& pin_names, const torch::Tensor& flat_inst_arcs_by_level,
    const std::vector<std::string>& flat_libcell_names = {},
    const std::vector<std::array<std::string, 2>>& flat_libarc_names = {});
Params::Json critical_path_summary(const CriticalPathBatch& batch, const Params::Json& rows);
Params::Json write_critical_path_report(const std::filesystem::path& csv_path, const std::filesystem::path& summary_path,
    const CriticalPathBatch& batch, const Params::Json& rows);

}  // namespace ecc_placeopt::ops
