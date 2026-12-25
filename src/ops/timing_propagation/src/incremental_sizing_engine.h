// SPDX-License-Identifier: BSD-3-Clause
// Incremental event-driven STA and exact phase-loss gate for discrete sizing.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "lut_query.h"

namespace dreamplace {

namespace detail {
struct CachedEdgeDelay
{
  // Transition delays indexed by 2*in_trans + out_trans: {d_rr, d_rf, d_fr, d_ff}.
  // For kClk2q: d[0]=rise_arr, d[3]=fall_arr.
  std::array<double, 4> d{0.0, 0.0, 0.0, 0.0};
  double rs = 0.0;
  double fs = 0.0;
  uint8_t active_mask = 0;  // bit 0: rr, bit 1: rf, bit 2: fr, bit 3: ff
};
struct ReadOnlyTrialResult;
struct TrialWorkspace;
}  // namespace detail

class IncrementalSizingEngine
{
 public:
  using ArcRow = std::array<int64_t, 8>;

  struct LutConfig
  {
    int rows = 0;
    int value_stride = 0;
    int transition_stride = 0;
    int capacitance_stride = 0;
    std::vector<double> values;
    std::vector<double> transitions;
    std::vector<double> capacitances;
    std::vector<int64_t> transition_dims;
    std::vector<int64_t> capacitance_dims;
  };

  struct RcForestConfig
  {
    std::vector<double> wire_cap;
    std::vector<double> incoming_resistance;
    std::vector<double> incoming_wire_cap;
    std::vector<int> parent;
    std::vector<int> child_start;
    std::vector<int> children;
    std::vector<int> topo;
    std::vector<int> topo_start;
    std::vector<int> tree_by_net;
    std::vector<int> pin_to_vertex;
    std::vector<double> vertex_x_dbu;
    std::vector<double> vertex_y_dbu;
    double dbu = 0.0;
    double r_unit = 0.0;
    double c_unit = 0.0;
    std::string flute_powv_file;
    std::string flute_post_file;
  };

  struct SparseScheduleConfig
  {
    std::vector<int> state_pin;
    std::vector<int> state_slew_group;
    std::vector<int> state_level;
    std::vector<int> state_source_type;
    std::vector<int> state_role;
    std::vector<std::array<uint8_t, 2>> state_valid;
    std::vector<std::array<uint8_t, 2>> state_seed;
    std::vector<std::array<double, 4>> state_reference;
    std::vector<std::array<int64_t, 3>> cell_edges;
    std::vector<int64_t> cell_transition_mask;
    std::vector<std::array<int64_t, 3>> slew_only_cell_edges;
    std::vector<int64_t> slew_only_cell_transition_mask;
    std::vector<std::array<int64_t, 3>> net_edges;
    std::vector<int64_t> net_transition_mask;
    std::vector<std::array<double, 4>> net_threshold_adjustments;
    std::vector<std::array<int64_t, 7>> check_index;
    std::vector<std::array<double, 3>> check_values;
    std::vector<uint8_t> legal_checks;
  };

  struct EarlyStopConfig
  {
    // OpenSTA-aligned incremental propagation tolerances:
    // - Parasitic RC is ALWAYS exact (never early-stopped).
    // - Per-arc delay relative tolerance (OpenSTA GraphDelayCalc::incremental_delay_tolerance_).
    // - Slew propagation tolerance (OpenSTA loadSlewChanged): exact slew is written back,
    //   tolerance gates fanout delay-calc enqueueing only.
    // - Arrival & RAT propagation tolerance (OpenSTA Fuzzy.cc 1e-6 relative + tight floor).
    // Set all numeric tolerances to 0.0 for strict bit-exact (memcmp) propagation.
    double relative_arc_delay_tolerance = 0.0;
    double absolute_arc_delay_eps_ps = 1.0e-4;
    double relative_slew_tolerance = 1.0e-4;
    double absolute_slew_eps_ps = 1.0e-3;
    double relative_arrival_tolerance = 1.0e-6;
    double absolute_arrival_eps_ps = 1.0e-4;
    // Exact zero-TNS-impact RAT slack pruning in ReadOnly speculative trials.
    bool enable_rat_slack_pruning = true;
    // When global hard delta_loss <= 0 (non-degrading) on a gate whose output pin has
    // negative RAT slack (< setup_margin), accept if output arrival strictly improves.
    bool accept_zero_loss_failing_pin_speedup = true;
  };

  struct PropagationStats
  {
    uint64_t rc_recomputes = 0;
    uint64_t rc_early_stopped_pins = 0;
    uint64_t state_recomputes = 0;
    uint64_t dcalc_state_recomputes = 0;
    uint64_t arr_only_state_recomputes = 0;
    uint64_t state_early_stopped = 0;
    uint64_t rat_pruned_states = 0;
    uint64_t slew_group_recomputes = 0;
    uint64_t slew_group_early_stopped = 0;
    uint64_t rat_full_passes = 0;
    uint64_t rat_incremental_passes = 0;
    uint64_t rat_state_recomputes = 0;
    uint64_t rat_state_early_stopped = 0;
    uint64_t zero_loss_pin_speedup_accepts = 0;
  };

  struct RatVerificationReport
  {
    int num_states_checked = 0;
    int num_pins_checked = 0;
    double max_state_arr_abs_err_ps = 0.0;
    double max_pin_slew_abs_err_ps = 0.0;
    double max_state_rr_abs_err_ps = 0.0;
    double max_state_fr_abs_err_ps = 0.0;
    double max_pin_slack_abs_err_ps = 0.0;
    double max_endpoint_slack_mismatch_ps = 0.0;
    int worst_state_id = -1;
    int worst_pin_id = -1;
  };

  struct Config
  {
    int num_pins = 0;
    int num_nets = 0;
    int num_instances = 0;
    int num_cells = 0;
    std::string aggregation_mode = "hard";
    double aggregation_tau_ps = 2.0;
    bool pairwise_smooth = false;
    double pairwise_alpha = 20.0;
    double slew_epsilon = 1.0e-8;
    EarlyStopConfig early_stop;

    std::vector<int> pin2node_map;
    std::vector<int> pin2net_map;
    std::vector<int> pin_2_libpin_offset;
    std::vector<int> inst_cell_id;
    std::vector<int64_t> cell_id_2_arc_id_start;
    std::vector<int64_t> cell_id_2_libpin_id_start;

    std::vector<std::array<int64_t, 6>> flat_libarc_info;
    std::vector<int64_t> flat_libarc_check_types;
    std::vector<std::array<int, 2>> lib_arc_pin_offsets;

    std::vector<double> flat_lib_pin_cap;
    std::vector<double> flat_lib_pin_rcap;
    std::vector<double> flat_lib_pin_fcap;
    std::vector<double> flat_lib_pin_slew_limit;
    std::vector<double> flat_lib_pin_cap_limit;

    std::vector<double> pin_cap_base;
    std::vector<double> pin_rcap_base;
    std::vector<double> pin_fcap_base;
    std::vector<double> pin_slew_limit;
    std::vector<double> pin_cap_limit;

    std::array<LutConfig, 6> luts;
    std::vector<ArcRow> cell_arcs;
    std::vector<int64_t> cell_level_start;
    std::vector<ArcRow> setup_arcs;
    std::vector<ArcRow> check_arcs;

    RcForestConfig rc_forest;
    bool sparse_mode = false;
    SparseScheduleConfig sparse;

    // Flat Schema-2 fields (used when sparse_mode == false).
    std::vector<int64_t> start_pins;
    std::vector<double> start_rAAT;
    std::vector<double> start_fAAT;
    std::vector<double> start_rtran;
    std::vector<double> start_ftran;
    std::vector<int64_t> clock_pins;
    std::vector<double> clock_rtran;
    std::vector<double> clock_ftran;
    std::vector<std::array<int64_t, 2>> net_arcs;
    std::vector<int64_t> endpoint_pins;
    std::vector<double> endpoint_rRAT;
    std::vector<double> endpoint_fRAT;
    std::vector<std::array<uint8_t, 2>> endpoint_valid;
    std::vector<std::array<uint8_t, 2>> setup_valid;
    std::vector<std::array<uint8_t, 2>> check_valid;
    std::string metric_scope = "setup_only";
    bool recovery_uses_live_slew = true;
    bool recovery_rat_is_capture_deadline = false;
    std::vector<double> backend_rSlew;
    std::vector<double> backend_fSlew;

    std::vector<int> net_driver_pin;
  };

  struct EvalPolicy
  {
    double wns_coeff = 0.0;
    double tns_coeff = 0.0;
    double timing_weight = 0.0;
    double slew_weight = 0.0;
    double cap_weight = 0.0;
    double leakage_weight = 0.0;
    double loss_tolerance = 0.0;
    std::vector<double> cell_width;
    std::vector<double> cell_height;
    std::vector<double> cell_leakage;
    double padding_x = 0.0;
    int num_movable_nodes = 0;
    double virtual_area = 0.0;
    double capacity = 0.0;
    std::vector<uint8_t> inflated_mask;
    std::vector<double> inflated_width;
    std::vector<double> inflated_height;
    std::vector<uint8_t> slew_pin_mask;
    std::vector<uint8_t> cap_pin_mask;
    // Optional setup slack margin (ps, >= 0): deficits are computed against
    // (endpoint_slack - setup_margin_ps) while endpoint_slacks_ retains raw slack.
    double setup_margin_ps = 0.0;
    // Number of OpenMP threads for parallel speculative read-only evaluation.
    // 0 = use omp_get_max_threads(), 1 = strictly sequential.
    int num_threads = 0;
  };

  struct BufferActionSpec
  {
    int net_id = -1;
    int parent_vertex = -1;
    std::vector<int> child_vertices;
    double split_ratio = -1.0;
    int target_cell_id = -1;
    bool has_xy_dbu = false;
    double x_dbu = 0.0;
    double y_dbu = 0.0;
  };

  struct MetricsSummary
  {
    double wns_ps = 0.0;
    double tns_ps = 0.0;
    int endpoint_count = 0;
  };

  struct EvalReportBase
  {
    std::string status = "ok";
    int input_count = 0;
    int evaluated_count = 0;
    int accepted_count = 0;
    int rejected_area_count = 0;
    int rejected_loss_count = 0;
    double initial_loss = 0.0;
    double final_loss = 0.0;
    double initial_wns_ps = 0.0;
    double final_wns_ps = 0.0;
    double initial_tns_ps = 0.0;
    double final_tns_ps = 0.0;
    double initial_slew_violation_ps = 0.0;
    double final_slew_violation_ps = 0.0;
    double initial_cap_violation_pf = 0.0;
    double final_cap_violation_pf = 0.0;
    double initial_area = 0.0;
    double final_area = 0.0;
    double capacity = 0.0;
    double elapsed_ms = 0.0;
  };

  struct SizingEvalReport : EvalReportBase
  {
    std::vector<int> accepted_instance_ids;
    std::vector<int> accepted_cell_ids;
    std::vector<int> rejected_loss_instance_ids;
    std::vector<int> tail_rejected_loss_instance_ids;
    std::vector<int> affected_instance_ids;
    bool wns_changed = false;
    int skipped_noop_count = 0;
  };

  struct AcceptedBufferAction
  {
    int spec_index = -1;
    int buf_node = -1;
    int p_in = -1;
    int p_out = -1;
    int v_in = -1;
    int v_out = -1;
    int active_net = -1;
    int new_net = -1;
    int target_cell_id = -1;
    double x_dbu = 0.0;
    double y_dbu = 0.0;
  };

  struct BufferEvalReport : EvalReportBase
  {
    std::vector<int> accepted_indices;
    std::vector<int> rejected_area_indices;
    std::vector<AcceptedBufferAction> accepted_actions;
    std::vector<int> dirty_nets;
    int skipped_invalid_count = 0;
  };

  struct RebuiltSubnetTree
  {
    int net_id = -1;
    int root_vertex = -1;
    int driver_pin_id = -1;
    std::vector<int> sink_pin_ids;
    std::vector<int> topo;
    std::vector<int> parent;
    std::vector<double> edge_r;
    std::vector<double> edge_c;
    std::vector<double> wire_cap;
    std::vector<double> vertex_x_dbu;
    std::vector<double> vertex_y_dbu;
    std::vector<int> vertex_pin_id;
    std::map<int, int> pin_to_vertex;
  };

  explicit IncrementalSizingEngine(const Config& config);
  ~IncrementalSizingEngine();
  IncrementalSizingEngine(const IncrementalSizingEngine&) = delete;
  IncrementalSizingEngine& operator=(const IncrementalSizingEngine&) = delete;
  IncrementalSizingEngine(IncrementalSizingEngine&&) noexcept;
  IncrementalSizingEngine& operator=(IncrementalSizingEngine&&) noexcept;

  void syncState(
      const std::vector<int64_t>& inst_cell_ids,
      const std::vector<double>* wire_cap = nullptr,
      const std::vector<double>* incoming_resistance = nullptr,
      bool use_early_stop = false);

  struct SingleProbeResult
  {
    bool valid = false;
    bool noop = false;
    bool rejected_area = false;
    bool accepted = false;
    double base_wns_ps = 0.0;
    double base_tns_ps = 0.0;
    double base_loss = 0.0;
    double delta_wns_ps = 0.0;
    double delta_tns_ps = 0.0;
    double delta_loss = 0.0;
  };

  std::vector<SingleProbeResult> probeSingleCandidates(
      const std::vector<int>& instance_ids,
      const std::vector<int>& target_cell_ids,
      const EvalPolicy& policy);

  SizingEvalReport evaluateRankedCandidates(
      const std::vector<int>& instance_ids,
      const std::vector<int>& target_cell_ids,
      const EvalPolicy& policy);

  BufferEvalReport evaluateRankedBufferCandidates(
      const std::vector<std::vector<BufferActionSpec>>& candidates,
      const EvalPolicy& policy);

  BufferEvalReport evaluateRankedBufferCandidates(
      const std::vector<BufferActionSpec>& candidates,
      const EvalPolicy& policy);

  std::vector<RebuiltSubnetTree> refreshDirtySubnetSteinerTrees(const std::vector<int>& net_ids);

  struct PolicyMetrics
  {
    double loss = 0.0;
    double wns_ps = 0.0;
    double tns_ps = 0.0;
    double slew_violation_ps = 0.0;
    double cap_violation_pf = 0.0;
    double area = 0.0;
    double leakage = 0.0;
  };

  MetricsSummary currentMetrics() const;
  PolicyMetrics evaluatePolicyMetrics(const EvalPolicy& policy);

  void setEarlyStopConfig(const EarlyStopConfig& cfg);
  EarlyStopConfig earlyStopConfig() const { return early_stop_; }
  PropagationStats propagationStats() const { return prop_stats_; }
  void resetPropagationStats() { prop_stats_ = {}; }

  // Incremental backward RAT & internal pin/instance slack APIs (lazily updated).
  // min_level_unit: stop reverse propagation below this unit level (0 = propagate all the way to PIs).
  int updateRequiredsIncremental(std::vector<int>* changed_states = nullptr, int min_level_unit = 0);
  void propagateRequiredsFull();
  std::pair<double, double> stateArrival(int state_id) const;
  std::pair<double, double> stateRequired(int state_id);
  double stateSlack(int state_id);
  std::pair<double, double> pinArrival(int pin_id) const;
  std::pair<double, double> pinRequired(int pin_id);
  double pinSlack(int pin_id);
  std::vector<double> allPinSlacks();
  double instanceSlack(int inst_id);
  std::vector<double> allInstanceSlacks();
  RatVerificationReport verifyRequiredsAgainstFull();

  int numStates() const { return num_states_; }
  int numPins() const { return num_pins_; }
  int numInstances() const { return num_instances_; }
  int numEndpoints() const { return num_endpoints_; }
  const std::vector<int>& endpointPins() const { return endpoint_pins_; }
  const std::vector<double>& endpointSlacks() const { return endpoint_slacks_; }

 private:
  struct LutStorage
  {
    std::vector<double> values, transitions, capacitances;
    std::vector<int64_t> transition_dims, capacitance_dims;
    int rows = 0;
    int value_stride = 0, transition_stride = 0, capacitance_stride = 0;
    TimingLutTable<double> view() const;
  };

  struct StaticRcForest
  {
    int vertex_count = 0;
    std::vector<double> wire_cap;
    std::vector<double> incoming_resistance;
    std::vector<double> incoming_wire_cap;
    std::vector<int> parent;
    std::vector<int> child_start;
    std::vector<int> children;
    std::vector<int> topo;
    std::vector<int> topo_start;
    std::vector<int> tree_by_net;
    std::vector<int> pin_to_vertex;
    std::vector<int> vertex_net;
    std::vector<std::vector<int>> adj_children;
    std::vector<std::vector<int>> net_topo;

    mutable std::vector<double> scratch_cap_r;
    mutable std::vector<double> scratch_cap_f;
    mutable std::vector<double> scratch_load_r;
    mutable std::vector<double> scratch_load_f;
    mutable std::vector<double> scratch_delay_r;
    mutable std::vector<double> scratch_delay_f;
    mutable std::vector<double> scratch_ldelay_r;
    mutable std::vector<double> scratch_ldelay_f;
    mutable std::vector<double> scratch_beta_r;
    mutable std::vector<double> scratch_beta_f;
  };

  struct EdgeSegment
  {
    int u = -1;
    int v = -1;
    double r_lo = 0.0;
    double r_hi = 1.0;
  };

  struct InsertedBufferInfo
  {
    int buf_node = -1;
    int p_in = -1;
    int p_out = -1;
    int v_in = -1;
    int v_out = -1;
    int active_net = -1;
    int new_net = -1;
    int target_cell_id = -1;
    double x_dbu = 0.0;
    double y_dbu = 0.0;
  };

  struct RankingPolicy
  {
    double wns_coeff = 0.0;
    double tns_coeff = 0.0;
    double timing_weight = 0.0;
    double slew_weight = 0.0;
    double cap_weight = 0.0;
    double leakage_weight = 0.0;
    double loss_tolerance = 0.0;
    double setup_margin_ps = 0.0;
    double padding_x = 0.0;
    int num_movable = 0;
    double virtual_area = 0.0;
    double capacity = 0.0;
    const EvalPolicy* raw_policy = nullptr;

    double movableNodeArea(int node, int cell) const;
    double rawCellArea(int cell) const;
    double computeLoss(double wns_ps, double tns_ps, double slew_ps,
                       double cap_pf, double leak_mw) const;
  };

  struct EndpointMinHeap
  {
    std::vector<int> heap_ep;
    std::vector<double> heap_val;
    std::vector<int> ep_pos;
    int nan_count = 0;

    void build(const std::vector<double>& endpoint_slacks, double setup_margin_ps = 0.0);
    void update(int ep, double new_neg_slack);
    double minVal() const { return heap_val.empty() ? 0.0 : heap_val[0]; }
    bool empty() const { return heap_ep.empty(); }
    void siftUp(int pos);
    void siftDown(int pos);
  };

  struct RankingEvalState
  {
    std::vector<uint8_t> slew_mask;
    std::vector<uint8_t> cap_mask;
    std::vector<double> slew_viol;
    std::vector<double> cap_viol;
    double current_area = 0.0;
    double current_leakage = 0.0;
    double total_slew_ps = 0.0;
    double total_cap_pf = 0.0;
    double cur_wns = 0.0;
    double cur_tns = 0.0;
    double setup_margin_ps = 0.0;
    double tns_hi = 0.0;
    double tns_lo = 0.0;
    int accepted_since_tns_sync = 0;
    EndpointMinHeap ep_heap;
    std::vector<uint8_t> trial_moved_up_mask;
    std::vector<int> trial_moved_up_eps;
    std::vector<std::pair<double, int>> heap_peek_scratch;
    double current_loss = 0.0;
    double initial_loss = 0.0;
    double initial_wns = 0.0;
    double initial_tns = 0.0;
    double initial_slew_ps = 0.0;
    double initial_cap_pf = 0.0;
    double initial_area = 0.0;
  };

  struct IncomingEdge
  {
    enum class Kind : uint8_t { kClk2q = 0, kCell = 1, kSlewOnlyCell = 2, kNet = 3 };
    Kind kind = Kind::kCell;
    int arc_row = -1;
    int src_state = -1;
    int dst_state = -1;
    int mask = 15;
    std::array<double, 4> net_adj{0.0, 0.0, 1.0, 1.0};
    int flat_edge_id = -1;
  };

  struct OutgoingEdgeRef
  {
    int dst_state = -1;
    int flat_edge_id = -1;
  };

  struct SparseCheckRow
  {
    int state = -1;
    int check_arc_row = -1;
    int transition = 0;
    int endpoint_idx = -1;
    double rule_offset = 0.0;
    double rule_sign = 0.0;
    double clock_slew = 0.0;
  };

  struct UndoCheckpoint
  {
    std::size_t cell_pos = 0;
    std::size_t cell_arc_pos = 0;
    std::size_t setup_arc_pos = 0;
    std::size_t check_arc_pos = 0;
    std::size_t pin_val_pos = 0;
    std::size_t pin_rc_pos = 0;
    std::size_t edge_delay_pos = 0;
    std::size_t state_arr_pos = 0;
    std::size_t state_slew_pos = 0;
    std::size_t group_slew_pos = 0;
    std::size_t pin_slew_pos = 0;
    std::size_t endpoint_pos = 0;
  };

  struct BufferUndoCheckpoint
  {
    UndoCheckpoint timing_cp;
    int num_pins = 0;
    int num_nets = 0;
    int num_instances = 0;
    int vertex_count = 0;
    int tree_count = 0;
    int cell_arc_count = 0;
    int num_states = 0;
    int num_slew_groups = 0;
    int total_edges = 0;
  };

  using LibArcSig = std::array<int64_t, 5>;  // src_sig, dst_sig, sense, trigger, check_type

  const std::vector<int>& getArcTransitionMap(int source_cell, int target_cell) const;
  int mapLibertyArc(int source_cell, int target_cell, int old_arc_id) const;
  void remapNodeArcs(int node, int target, bool record_undo,
                     std::vector<int>* seed_states,
                     std::vector<int>* touched_endpoints);
  RankingPolicy parseRankingPolicy(const EvalPolicy& policy,
                                   bool allow_expanded_pins) const;
  RankingEvalState initRankingEvalState(
      const RankingPolicy& pol,
      const EvalPolicy& policy,
      bool fill_new_pin_masks);
  void saveRankingEvalCache(RankingEvalState&& eval);
  void updateCachedDrvForPins(const std::vector<int>& pins);
  double pinSlewViolationPs(const std::vector<uint8_t>& slew_mask, int pin) const;
  double pinCapViolationPf(const std::vector<uint8_t>& cap_mask, int pin) const;
  std::pair<double, double> computeWnsTns(double setup_margin_ps = 0.0) const;
  void refreshWnsTnsStats(RankingEvalState& eval) const;
  bool evaluateTrialPropagationAndLoss(
      const RankingPolicy& pol,
      RankingEvalState& eval,
      double proposed_area,
      double delta_leakage,
      std::vector<int>& dirty_nets,
      std::vector<int>& changed_rc_pins,
      std::vector<int>& changed_slew_pins,
      std::vector<int>& seed_states,
      std::vector<int>& touched_endpoints,
      std::vector<int>& drv_pins,
      std::vector<uint8_t>& drv_seen,
      std::vector<std::tuple<int, double, double>>& drv_undo,
      int trial_node = -1,
      bool* need_rat_refresh_retry = nullptr);
  static void restoreDrvUndo(
      RankingEvalState& eval,
      const std::vector<std::tuple<int, double, double>>& drv_undo);
  void cleanupTrialMasks(
      const std::vector<int>& drv_pins,
      std::vector<uint8_t>& drv_seen,
      const std::vector<int>& touched_endpoints);
  EvalReportBase makeEvalReport(
      const RankingPolicy& pol,
      const RankingEvalState& eval,
      int input_count,
      int evaluated_count,
      int accepted_count,
      int rejected_area_count,
      int rejected_loss_count,
      const std::chrono::steady_clock::time_point& started) const;

  bool collectBufferArcLayout(int target, int& in_off, int& out_off,
                              std::vector<int>& buf_luts) const;
  bool splitRcEdgeSegmentForBuffer(const BufferActionSpec& spec, int v_in, int v_out,
                                   int new_net, int& active_net);
  bool splitRcBranchChildrenForBuffer(const BufferActionSpec& spec, int v_in, int v_out,
                                      int new_net, int& active_net);
  bool wireInsertedBufferStates(int buf_node, int p_in, int p_out, int active_net,
                                int new_net, int drv_pin,
                                const std::vector<int>& moved_sink_pins,
                                const std::vector<int>& new_arc_ids,
                                const std::vector<int>& arc_legals,
                                std::vector<int>* seed_states);
  bool insertSingleBuffer(const BufferActionSpec& spec,
                          std::vector<int>* dirty_nets,
                          std::vector<int>* seed_states,
                          std::vector<int>* new_pins,
                          InsertedBufferInfo* out_info = nullptr);
  void ensureStrictDownstreamLevels(int start_state);
  void recomputeNetRc(int net_id, bool record_undo, std::vector<int>* changed_rc_pins);
  void ensureTopoStateOrder();
  void propagateFull();
  void syncSmoothArrivalsAndEndpoints(RankingEvalState& eval);
  void propagateEvents(const std::vector<int>& seed_states,
                       std::vector<int>* changed_slew_pins,
                       std::vector<int>* touched_endpoints,
                       bool use_early_stop = true);
  bool recomputeState(int state_id, bool record_undo, bool do_dcalc, bool* local_slew_changed,
                      bool use_early_stop = true);
  bool recomputeSlewGroup(int group_id, bool record_undo,
                          std::vector<int>* changed_slew_pins,
                          bool use_early_stop = true);
  std::pair<double, double> sourceSlewForEdge(int src_state, int dst_level) const;
  std::pair<double, double> computeFlatEndpointRequired(int endpoint_idx) const;
  std::pair<double, double> computeEndpointRequiredSeedForState(int state_id) const;
  double computeEndpointSlack(int endpoint_idx) const;

  // Shared edge-delay cache & backward RAT helpers
  void rebuildEdgeIndexAndReverseGraph();
  detail::CachedEdgeDelay computeSingleEdgeDelayAndSlew(
      int dst_state, const IncomingEdge& edge,
      double out_load_r, double out_load_f,
      double out_delay_r, double out_delay_f,
      double out_imp_r, double out_imp_f,
      double in_rs, double in_fs,
      const ArcRow* arc_override = nullptr) const;
  void invalidateRatAll(bool topology_changed);
  void markRatDirtySeedState(int state_id);
  void markRatDirtyEdge(int flat_edge_id);
  void markRatDirtyEndpoint(int ep);
  void markRatDirtyFromUndoCommit(
      std::size_t edge_delay_start,
      const std::vector<int>& touched_endpoints);
  void markRatDirtyFromWorkspaceCommit(const detail::TrialWorkspace& ws);
  bool recomputeRequiredState(int state_id, bool use_early_stop);
  int propagateRequiredsIncrementalInternal(
      const std::vector<int>& seed_states,
      int min_scaled_level,
      bool use_early_stop,
      std::vector<int>* changed_states);
  void ensureRequiredsUpToLevel(int min_scaled_level, std::vector<int>* changed_states = nullptr);
  void ensureRequiredsUpToDate(std::vector<int>* changed_states = nullptr)
  {
    ensureRequiredsUpToLevel(0, changed_states);
  }
  int minLevelUnitForNode(int node) const;
  int minLevelUnitForCandidates(const std::vector<int>& instance_ids,
                                std::size_t start, std::size_t end) const;
  std::pair<double, double> computePostMoveRequired2Hop(
      int state_id, const detail::TrialWorkspace* ws) const;
  double stateSlackUnchecked(int state_id) const;
  bool checkZeroLossFailingPinSpeedup(int node, double setup_margin_ps) const;
  bool checkZeroLossFailingPinSpeedupReadOnly(
      int node, double setup_margin_ps, const detail::TrialWorkspace& ws) const;
  std::vector<int> computeAffectedInstances(
      const std::vector<int>& changed_pins,
      const std::vector<int>& changed_states,
      const std::vector<int>& changed_rat_states,
      const std::vector<int>& changed_endpoints,
      bool wns_changed,
      double initial_wns,
      double final_wns,
      double setup_margin_ps = 0.0);
  static int resolveNumThreads(int requested);
  void recomputeNetRcReadOnly(int net_id, detail::TrialWorkspace& ws) const;
  void evaluateVirtualBufferStatesReadOnly(detail::TrialWorkspace& ws) const;
  std::pair<double, double> sourceSlewForEdgeReadOnly(
      int src_state, int dst_level, const detail::TrialWorkspace& ws) const;
  std::vector<detail::TrialWorkspace>& acquireParallelWorkspaces(int num_threads);
  bool recomputeStateReadOnly(
      int state_id, detail::TrialWorkspace& ws, bool do_dcalc, bool* local_slew_changed,
      bool use_early_stop) const;
  bool recomputeSlewGroupReadOnly(int group_id, detail::TrialWorkspace& ws) const;
  double computeEndpointSlackReadOnly(int endpoint_idx, detail::TrialWorkspace& ws) const;
  void propagateEventsReadOnly(detail::TrialWorkspace& ws, double setup_margin_ps) const;
  detail::ReadOnlyTrialResult evaluateTrialPropagationAndLossReadOnly(
      const RankingPolicy& pol,
      const RankingEvalState& eval,
      double delta_leakage,
      detail::TrialWorkspace& ws) const;
  detail::ReadOnlyTrialResult evaluateSizingCandidateReadOnly(
      int node, int target, const RankingPolicy& pol, const RankingEvalState& eval,
      detail::TrialWorkspace& ws) const;
  detail::ReadOnlyTrialResult evaluateSingleBufferCandidateReadOnly(
      const BufferActionSpec& spec, const RankingPolicy& pol, const RankingEvalState& eval,
      detail::TrialWorkspace& ws) const;
  UndoCheckpoint captureUndo() const;
  void restoreUndo(const UndoCheckpoint& cp);
  void clearUndo();
  BufferUndoCheckpoint captureBufferUndo() const;
  void restoreBufferUndo(const BufferUndoCheckpoint& cp);
  void clearBufferUndo();

  int num_pins_ = 0;
  int num_nets_ = 0;
  int num_instances_ = 0;
  int num_cells_ = 0;
  int initial_num_pins_ = 0;
  int initial_num_instances_ = 0;
  int clock_end_ = 0;
  bool sparse_mode_ = false;
  bool smooth_aggregation_ = false;
  double aggregation_tau_ps_ = 2.0;
  bool pairwise_smooth_ = false;
  double pairwise_alpha_ = 20.0;
  double slew_epsilon_ = 1e-8;
  bool recovery_uses_live_slew_ = true;
  bool recovery_rat_is_capture_deadline_ = false;
  EarlyStopConfig early_stop_;
  PropagationStats prop_stats_;

  // Library & instance topology
  std::vector<int> pin_owner_;
  std::vector<int> pin_net_;
  std::vector<int> pin_lib_offset_;
  std::vector<std::vector<int>> net_pins_;
  std::vector<std::vector<int>> node_pins_;
  std::vector<int> inst_cell_id_;
  std::vector<int64_t> cell_arc_start_;
  std::vector<int64_t> cell_pin_start_;
  std::vector<LibArcSig> lib_arc_sigs_;
  std::vector<std::array<int, 2>> lib_arc_pin_offsets_;
  std::vector<int> net_driver_pin_;
  std::array<std::vector<double>, 5> lib_pin_values_;
  std::array<std::vector<double>, 5> pin_values_;  // cap, rcap, fcap, max_slew, max_cap

  // Mutable arc tables matching runtime_timing_arcs.py
  std::vector<ArcRow> cell_arcs_;
  std::vector<ArcRow> setup_arcs_;
  std::vector<ArcRow> check_arcs_;
  std::vector<std::vector<int>> node_cell_arcs_;
  std::vector<std::vector<int>> node_setup_arcs_;
  std::vector<std::vector<int>> node_check_arcs_;
  std::array<LutStorage, 6> luts_;

  // Static RC forest
  StaticRcForest rc_forest_;
  double rc_dbu_ = 0.0;
  double rc_r_unit_ = 0.0;
  double rc_c_unit_ = 0.0;
  std::string flute_powv_file_;
  std::string flute_post_file_;
  std::vector<double> vertex_x_dbu_;
  std::vector<double> vertex_y_dbu_;
  std::vector<double> pin_load_r_, pin_load_f_;
  std::vector<double> pin_delay_r_, pin_delay_f_;
  std::vector<double> pin_impulse_r_, pin_impulse_f_;

  // Forward state DAG (unified across Schema 3 sparse and Schema 2 flat)
  int num_states_ = 0;
  int num_slew_groups_ = 0;
  int max_level_ = 0;
  std::vector<int> state_pin_;
  std::vector<int> state_slew_group_;
  std::vector<int> state_level_;
  std::vector<std::array<uint8_t, 2>> state_valid_;
  std::vector<std::array<uint8_t, 2>> state_seed_;
  std::vector<std::array<double, 4>> state_reference_;
  std::vector<int> state_source_type_;
  std::vector<int> state_role_;
  std::vector<uint8_t> group_causal_;

  std::vector<std::vector<IncomingEdge>> state_in_edges_;
  std::vector<std::vector<int>> state_out_states_;
  std::vector<std::vector<int>> group_states_;
  std::vector<std::vector<int>> group_out_states_;
  std::vector<std::vector<int>> pin_states_;
  std::vector<std::vector<int>> pin_net_sink_states_;
  std::vector<std::vector<int>> cell_arc_dst_states_;
  std::vector<std::vector<int>> setup_arc_endpoints_;
  std::vector<std::vector<int>> check_arc_endpoints_;

  // Live timing state
  std::vector<double> state_ra_, state_fa_;
  std::vector<double> state_local_rs_, state_local_fs_;
  std::vector<double> group_rs_, group_fs_;
  std::vector<double> pin_rs_, pin_fs_;

  // Shared flat edge-delay cache & backward RAT state (lazily maintained)
  int total_edges_ = 0;
  bool edge_index_dirty_ = true;
  bool rat_initialized_ = false;
  bool rat_has_pending_lower_levels_ = false;
  int rat_valid_from_scaled_level_ = 0;
  std::vector<double> state_rr_, state_fr_;
  std::vector<std::vector<OutgoingEdgeRef>> state_out_edges_;
  std::vector<detail::CachedEdgeDelay> edge_delays_;
  std::vector<int> edge_src_state_;
  std::vector<std::vector<int>> state_sparse_checks_;
  std::vector<uint8_t> rat_dirty_seed_mask_;
  std::vector<int> rat_dirty_seed_states_;
  std::vector<uint8_t> rat_dirty_endpoint_mask_;
  std::vector<int> rat_dirty_endpoints_;
  std::vector<uint8_t> dirty_req_state_mask_;
  std::vector<std::vector<int>> req_level_buckets_;
  std::vector<uint64_t> req_bucket_nonempty_words_;
  std::vector<int> req_level_states_scratch_;
  std::vector<uint8_t> dirty_dcalc_state_mask_;

  // Endpoint reduction
  int num_endpoints_ = 0;
  std::vector<int> endpoint_pins_;
  std::vector<double> endpoint_slacks_;

  // Schema 3 endpoint structures
  std::vector<SparseCheckRow> sparse_checks_;
  std::vector<std::vector<int>> endpoint_sparse_checks_;
  std::vector<std::vector<int>> state_endpoint_indices_;
  std::vector<std::vector<int>> group_endpoint_indices_;

  // Schema 2 flat clock & endpoint constraint structures
  std::vector<double> clock_rtran_, clock_ftran_;
  std::vector<double> flat_endpoint_rRAT_, flat_endpoint_fRAT_;
  std::vector<std::array<uint8_t, 2>> flat_endpoint_valid_;
  std::vector<std::array<uint8_t, 2>> setup_valid_;
  std::vector<std::vector<int>> endpoint_setup_rows_;
  std::vector<int> recovery_check_rows_;
  std::vector<std::array<uint8_t, 2>> recovery_valid_;
  std::vector<double> recovery_clock_rtran_, recovery_clock_ftran_;
  std::vector<double> recovery_ref_rtran_, recovery_ref_ftran_;
  std::vector<double> recovery_deadline_r_, recovery_deadline_f_;
  std::vector<std::array<uint8_t, 2>> recovery_keep_setup_;
  std::vector<std::vector<int>> endpoint_recovery_rows_;
  std::vector<int> pin_to_flat_endpoint_;

  // Reusable event worklist scratch
  struct EventHeapItem
  {
    int level = 0;
    int seq = 0;
    int state = -1;
  };
  std::vector<uint8_t> dirty_state_mask_;
  std::vector<uint8_t> dirty_group_mask_;
  std::vector<uint8_t> touched_endpoint_mask_;
  std::vector<uint8_t> drv_seen_scratch_;
  std::vector<EventHeapItem> event_heap_;
  bool levels_are_unit_grid_ = true;
  std::vector<std::vector<int>> level_buckets_;
  std::vector<uint64_t> bucket_nonempty_words_;
  mutable std::unordered_map<uint64_t, std::vector<int>> arc_transition_cache_;
  std::vector<int> level_states_scratch_;
  std::vector<int> level_groups_scratch_;
  std::vector<double> smooth_ra_scratch_;
  std::vector<double> smooth_fa_scratch_;
  mutable std::vector<double> smooth_ep_scratch_;
  std::vector<int> topo_state_order_;
  bool topo_state_order_dirty_ = true;

  // Persistent round-to-round DRV & movable-area caches
  bool cached_drv_valid_ = false;
  int cached_drv_rounds_since_sync_ = 0;
  std::vector<uint8_t> cached_slew_mask_;
  std::vector<uint8_t> cached_cap_mask_;
  std::vector<double> cached_slew_viol_;
  std::vector<double> cached_cap_viol_;
  double cached_total_slew_ps_ = 0.0;
  double cached_total_cap_pf_ = 0.0;
  bool cached_area_valid_ = false;
  double cached_area_padding_x_ = 0.0;
  std::vector<uint8_t> cached_inflated_mask_;
  std::vector<double> cached_inflated_width_;
  std::vector<double> cached_inflated_height_;
  std::vector<double> cached_movable_node_area_;
  double cached_movable_area_sum_ = 0.0;

  // Zero-allocation undo stacks
  std::vector<std::pair<int, int>> undo_cells_;
  std::vector<std::pair<int, ArcRow>> undo_cell_arcs_;
  std::vector<std::pair<int, ArcRow>> undo_setup_arcs_;
  std::vector<std::pair<int, ArcRow>> undo_check_arcs_;
  std::vector<std::pair<int, std::array<double, 5>>> undo_pin_vals_;
  std::vector<std::pair<int, std::array<double, 6>>> undo_pin_rc_;
  std::vector<std::pair<int, detail::CachedEdgeDelay>> undo_edge_delays_;
  std::vector<std::pair<int, std::array<double, 2>>> undo_state_arr_;
  std::vector<std::pair<int, std::array<double, 2>>> undo_state_slew_;
  std::vector<std::pair<int, std::array<double, 2>>> undo_group_slew_;
  std::vector<std::pair<int, std::array<double, 2>>> undo_pin_slew_;
  std::vector<std::pair<int, double>> undo_endpoints_;

  // Buffer topology mutation & undo state
  std::map<std::pair<int, int>, std::vector<EdgeSegment>> edge_segments_;
  std::vector<std::pair<int, int>> undo_pin_net_;
  std::vector<std::pair<int, std::vector<int>>> undo_net_pins_;
  std::vector<std::pair<int, std::tuple<double, double, double, int, int>>> undo_rc_vertex_;
  std::vector<std::pair<int, std::vector<int>>> undo_rc_children_;
  std::vector<std::pair<int, std::vector<int>>> undo_rc_topo_;
  std::vector<std::pair<std::pair<int, int>, std::optional<std::vector<EdgeSegment>>>>
      undo_edge_segments_;
  std::vector<std::pair<int, std::vector<IncomingEdge>>> undo_state_in_edges_;
  std::vector<std::pair<int, std::vector<int>>> undo_state_out_states_;
  std::vector<std::pair<int, std::vector<int>>> undo_group_out_states_;
  std::vector<std::pair<int, int>> undo_state_levels_;
  std::vector<std::pair<int, uint8_t>> undo_group_causal_;

  // Persistent thread-local read-only workspaces reused across rounds/windows (zero reallocation).
  std::unique_ptr<std::vector<detail::TrialWorkspace>> parallel_workspaces_;
};

}  // namespace dreamplace
