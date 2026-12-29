// SPDX-License-Identifier: MIT
// Unified, patch-free High-Fanout Net (HFN) Buffer-Tree Synthesis Engine:
//   - Continuous Dual-Window Per-Sink Timing Model (Late U_r/U_f + Early L_r/L_f + ConstraintState)
//   - Dual Complementary O(N log N) Candidate Hierarchies (Spatial KD ∪ Continuous-Deadline Temporal)
//   - Dual-Polarity (BUF + INV simultaneously) Bounded-Pareto Bottom-Up DP
//   - Root-Driver Joint Evaluation & Exact Analytical WNS/TNS/Hold Ranking
//   - Common Transactional Verifier (`TreeVerifier`) ensuring 100% electrical DRV on ALL created
//     nets, per-sink early hold safety, polarity invariance, and strict baseline competition!
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ieco/design_view.hpp"
#include "ieco/eco_session.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::opt {

enum class HfnConstraintState : uint8_t {
  kConstrained = 0,
  kUnconstrained = 1,
  kUnknown = 2,
};

struct HfnSinkRecord {
  ieco::PinId pin = ieco::kInvalidId;
  ieco::PointDbu loc{};
  float cap_f = 0.0f;
  float max_slew_s = std::numeric_limits<float>::infinity();
  bool req_polarity = false;  // false => even (0 inversions), true => odd (1 inversion)

  // Dual timing windows: [0]=rise, [1]=fall
  //   Late setup upper bound:  A_late[t]  <= u_late[t]
  //   Early hold lower bound:  A_early[t] >= l_early[t]  (already includes hold_margin)
  float u_late[2] = {std::numeric_limits<float>::infinity(),
                     std::numeric_limits<float>::infinity()};
  float l_early[2] = {-std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()};
  HfnConstraintState late_state[2] = {HfnConstraintState::kUnconstrained,
                                      HfnConstraintState::kUnconstrained};
  HfnConstraintState early_state[2] = {HfnConstraintState::kUnconstrained,
                                       HfnConstraintState::kUnconstrained};

  float base_late_slack_s = std::numeric_limits<float>::infinity();
  float base_early_slack_s = std::numeric_limits<float>::infinity();

  // BonnTools distance-adjusted continuous deadline budget (used ONLY for ordering temporal splits).
  float deadline_key_s = std::numeric_limits<float>::infinity();
  uint32_t orig_idx = 0;

  bool hasConstrainedLate() const {
    return late_state[0] == HfnConstraintState::kConstrained ||
           late_state[1] == HfnConstraintState::kConstrained;
  }
  bool hasConstrainedEarly() const {
    return early_state[0] == HfnConstraintState::kConstrained ||
           early_state[1] == HfnConstraintState::kConstrained;
  }
  bool hasUnknownLate() const {
    return late_state[0] == HfnConstraintState::kUnknown ||
           late_state[1] == HfnConstraintState::kUnknown;
  }
};

struct HfnRepeaterModel {
  ieco::MasterId master = ieco::kInvalidId;
  std::string name;
  bool is_inv = false;
  float in_cap_f = 0.0f;
  float max_cap_f = 0.0f;
  float max_slew_s = std::numeric_limits<float>::infinity();
  float max_fanout = 0.0f;
  double area_dbu2 = 0.0;

  // Linearized dual-corner arc delay d(C) = delay_int[in_rf] + res[in_rf] * C
  // For BUF: in_rf == out_rf; for INV: in_rf=0 (rise) drives out_rf=1 (fall).
  float delay_int_late[2] = {0.0f, 0.0f};
  float res_late[2] = {0.0f, 0.0f};
  float delay_int_early[2] = {0.0f, 0.0f};
  float res_early[2] = {0.0f, 0.0f};
  float slew_int_late[2] = {0.0f, 0.0f};
  float slew_res_late[2] = {0.0f, 0.0f};
  // 2D input-slew NLDM sensitivity fitted across [ref_slew_s, max_slew-linked hi_slew]:
  //   delay(C, s_in)    = delay_int + res * C + slew_delay_sens_late * max(0, s_in - ref_slew_s)
  //   slew_out(C, s_in) = slew_int  + slew_res * C + slew_out_sens_late * max(0, s_in - ref_slew_s)
  float ref_slew_s = 25e-12f;
  float slew_delay_sens_late[2] = {0.0f, 0.0f};
  float slew_out_sens_late[2] = {0.0f, 0.0f};
};

struct HfnDriverModel {
  ieco::PinId driver_pin = ieco::kInvalidId;
  ieco::PointDbu loc{};
  bool is_io_port = false;
  float max_cap_f = 0.0f;
  float max_slew_s = std::numeric_limits<float>::infinity();
  float max_fanout = 0.0f;
  float ref_arr_late[2] = {-std::numeric_limits<float>::infinity(),
                           -std::numeric_limits<float>::infinity()};
  float ref_arr_early[2] = {std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::infinity()};
  float res_late[2] = {0.0f, 0.0f};
  float res_early[2] = {0.0f, 0.0f};
  float slew_int_late[2] = {0.0f, 0.0f};
  float slew_res_late[2] = {0.0f, 0.0f};
  bool arr_late_valid = false;
  bool arr_early_valid = false;
};

struct HfnSolverOptions {
  bool allow_inverters = true;
  bool compact_area_mode = false;
  bool check_hold = true;
  float hold_margin_s = 0.0f;
  uint32_t max_leaf_fanout = 18;
  uint32_t max_trunk_fanout = 12;
  int64_t leaf_max_hpwl_dbu = 0;
  double wire_r_late_per_dbu = 0.0;
  double wire_c_late_per_dbu = 0.0;
  double wire_r_early_per_dbu = 0.0;
  double wire_c_early_per_dbu = 0.0;
  float d_fo4_s = 40e-12f;
  float cap_headroom_ratio = 0.88f;   // Midplace uses ~0.72 to reserve GP-spread wire headroom
  float slew_headroom_ratio = 0.94f;  // Midplace uses ~0.80 to survive post-midplace spreading
  bool allow_area_only_swap = false;  // When false, only replace BalancedRef on real WNS/DRV win
  float max_dp_area_ratio_vs_bal = 1.45f;  // Max DP area ratio over BalancedRef (tightened on >=88% dense chips)
  double max_area_budget_dbu2 = std::numeric_limits<double>::infinity();
  uint32_t max_buffers_budget = 0;  // 0 => unlimited
  uint32_t frontier_cap_per_pol = 0;  // 0 => auto-scaled by sink count
  ieco::BoxDbu core_box{};
  bool respect_dont_use = true;
};

enum class HfnCandidateKind : uint8_t {
  kTimingOpt = 0,
  kAreaOpt = 1,
  kBalancedRef = 2,
};

struct HfnCandidatePlan {
  HfnCandidateKind kind = HfnCandidateKind::kTimingOpt;
  ieco::BufferTreePlan plan;
  float pred_setup_wns_s = -std::numeric_limits<float>::infinity();
  float pred_setup_tns_s = -std::numeric_limits<float>::infinity();
  float pred_hold_margin_s = std::numeric_limits<float>::infinity();
  float pred_worst_cap_ratio = 0.0f;
  float pred_worst_slew_ratio = 0.0f;
  uint32_t pred_drv_vios = 0;
  bool pred_hold_safe = true;
  double pred_area_dbu2 = 0.0;
  uint32_t num_repeaters = 0;
  uint32_t max_depth = 0;
  uint32_t direct_sinks = 0;
  uint32_t shallow_sinks = 0;  // sinks at depth <= 1
  bool valid = false;
};

/// Fit a single BUF/INV master's 2D dual-corner NLDM repeater model.
bool fitHfnRepeaterModel(const ieco::DesignView& design, const ieco::TimingView& timing,
                         const analysis::TechDesignScale& scale, ieco::MasterId master,
                         bool is_inv, HfnRepeaterModel& out_model, uint32_t max_fanout);

/// Build a compact, Pareto-diverse technology-agnostic repeater palette (both BUF and INV)
/// calibrated from exact dual-corner NLDM cell arcs.
std::vector<HfnRepeaterModel> buildHfnRepeaterPalette(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::TechDesignScale& scale, bool allow_inverters, bool compact_area_mode,
    bool respect_dont_use, const std::vector<uint32_t>& limits);

/// Extract continuous dual-window SinkRecords and DriverModel for `net`.
bool extractHfnProblem(ieco::NetId net, const ieco::DesignView& design,
                       const ieco::TimingView& timing, const HfnSolverOptions& opts,
                       HfnDriverModel& out_driver, std::vector<HfnSinkRecord>& out_sinks);

/// Solve a pure analytical HFN problem (decoupled from DesignView for fast unit testing &
/// exhaustive reference comparison!). Returns up to 2 diverse finalists (`kTimingOpt`, `kAreaOpt`).
std::vector<HfnCandidatePlan> solveHfnBufferTreeAnalytical(
    ieco::NetId net_id, const HfnDriverModel& driver, const std::vector<HfnSinkRecord>& sinks,
    const std::vector<HfnRepeaterModel>& palette, const HfnSolverOptions& opts);

/// Evaluate an existing `ieco::BufferTreePlan` analytically against `(driver, sinks, palette, opts)`
/// to compute exact per-sink arrival / setup WNS / setup TNS / early hold margin / DRV ratios.
void evaluateHfnPlanAnalytical(const HfnDriverModel& driver,
                               const std::vector<HfnSinkRecord>& sinks,
                               const std::vector<HfnRepeaterModel>& palette,
                               const HfnSolverOptions& opts, HfnCandidatePlan& io_cand);

/// Select the winning candidate analytically using the exact same DRV, hold-floor, structural
/// headroom, and setup WNS/TNS competition rules as `verifyAndCommitBestHfnCandidate` without
/// running per-net full-chip OpenSTA trials. Returns winning index or -1 if none is valid.
int selectBestHfnCandidateAnalytical(const std::vector<HfnCandidatePlan>& candidates,
                                     const HfnSolverOptions& opts);

/// Validate the root and every new branch before committing a tree edit.
bool verifyLiveHfnFanout(const ieco::DesignView& design, ieco::TimingView& timing,
                         ieco::NetId root, const std::vector<ieco::NetId>& children,
                         uint32_t ceiling, const std::vector<uint32_t>& limits = {});

/// Fast O(|sinks| + |bufs|) live netlist polarity and sink-coverage check (zero STA calls).
bool verifyLiveHfnTreePolarity(const ieco::DesignView& design, const ieco::TimingView& timing,
                               ieco::NetId root_net, const std::vector<ieco::PinId>& expected_sinks,
                               uint32_t& out_max_depth);

/// Verification result for a single candidate tree evaluated inside an EcoTransaction.
struct HfnVerifiedEval {
  bool applied = false;
  bool polarity_ok = false;
  bool budget_ok = false;
  bool hold_floor_ok = false;
  uint32_t total_drv_vios = 0;
  uint32_t cap_vios = 0;
  uint32_t slew_vios = 0;
  uint32_t fanout_vios = 0;
  float worst_cap_ratio = 0.0f;
  float worst_slew_ratio = 0.0f;
  float net_setup_wns_s = std::numeric_limits<float>::infinity();
  float net_setup_tns_s = 0.0f;
  float net_early_wns_s = std::numeric_limits<float>::infinity();
  float global_wns_s = 0.0f;
  float worst_hold_drop_s = 0.0f;
  double actual_area_dbu2 = 0.0;
  uint32_t actual_bufs = 0;
  uint32_t actual_max_depth = 0;
  std::vector<float> sink_early_slk;
  std::vector<ieco::InstId> inserted_buffers;
};

/// Verify all finalists (including a Balanced Reference baseline) inside isolated EcoTransactions
/// using 100% electrical DRV checks across `net` + ALL `created_nets`, netlist polarity checks,
/// real STA setup WNS/TNS, and per-sink early hold floors. Commits the winning plan cleanly!
/// Returns index into `candidates` that was committed, or -1 if none committed.
int verifyAndCommitBestHfnCandidate(
    ieco::EcoSession& session, analysis::ParasiticEstimator& parasitics, ieco::NetId net,
    const std::vector<HfnSinkRecord>& sinks, const std::vector<HfnCandidatePlan>& candidates,
    const HfnSolverOptions& opts, double live_area_dbu2, double max_area_dbu2,
    uint32_t rem_buf_budget, HfnVerifiedEval& out_winner_eval);

}  // namespace ecc_placeopt::opt
