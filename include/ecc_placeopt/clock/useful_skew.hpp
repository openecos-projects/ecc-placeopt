// SPDX-License-Identifier: Apache-2.0
// Dual-corner post-CTS Useful Clock Skew optimizer natively backed by
// ieco::TimingView::setClockLatencyOffset + ieco::RoutingView snapshot/restore.
//   1. Extracts reg-to-reg setup (kLate) and hold (kEarly + kLate) difference
//      constraints across launch/capture sequential clock pins.
//   2. Solves bounded minimum-perturbation clock pushes via binary search + SPFA.
//   3. Applies pushes to TimingView::setClockLatencyOffset (and optionally
//      verifies via dual-corner updateIncremental + RoutingView guard), rolling
//      back automatically if Hold or DRV regresses.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ieco/eco_session.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::clock {

namespace detail {

/// Positive clock pushes in seconds. Variable zero is fixed at zero.
struct SkewConstraint {
  int from;
  int to;
  double weight;  // push[to] - push[from] <= weight
};

bool solveMinimumSkew(int num_vars, const std::vector<SkewConstraint>& constraints,
                      double max_push, std::vector<double>& pushes);

/// Per-endpoint setup check for exact endpoint-level TNS minimization:
///   slack(x) = slack0 + x[cv] - x[lv]
struct SetupEndpointCheck {
  uint32_t endpoint_id = 0;
  int lv = 0;
  int cv = 0;
  double slack0 = 0.0;
};

/// Unboxed/bounded difference-constraint solver with negative-cycle witness:
///   offsets[to] - offsets[from] <= weight,  lb[i] <= offsets[i] <= ub[i],  offsets[0] == 0.
/// Entries of lb/ub may be -inf/+inf (graph-derived unboxed bounds). When infeasible, returns
/// false and populates `negative_cycle_nodes` (if non-null) with the exact limiting cycle vertices.
bool solveDifferenceConstraintsWithWitness(int num_vars,
                                           const std::vector<SkewConstraint>& constraints,
                                           const std::vector<double>& lb,
                                           const std::vector<double>& ub,
                                           std::vector<double>& offsets,
                                           std::vector<int>* negative_cycle_nodes = nullptr);

/// Bidirectional bounded difference-constraint solver:
///   offsets[to] - offsets[from] <= weight,  lb[i] <= offsets[i] <= ub[i],  offsets[0] == 0.
bool solveBoundedDifferenceConstraints(int num_vars,
                                       const std::vector<SkewConstraint>& constraints,
                                       const std::vector<double>& lb,
                                       const std::vector<double>& ub,
                                       std::vector<double>& offsets);

/// Exact feasibility-preserving coordinate projection minimizing endpoint TNS deficit
///   D(x) = sum_ep max(0, -min_{p in ep}(slack0_p + x[cv_p] - x[lv_p])) + eps * sum_i |x_i|
/// inside the difference-constraint polytope defined by (edges, lb, ub).
void projectTnsOptimalInFeasiblePolytope(int num_vars,
                                         const std::vector<SkewConstraint>& edges,
                                         const std::vector<double>& lb,
                                         const std::vector<double>& ub,
                                         const std::vector<SetupEndpointCheck>& checks,
                                         std::vector<double>& x);

/// Reject small or expensive physical pushes before committing the clock edit.
bool physicalSkewGainAccepted(double wns_gain_s, double tns_before_s, double tns_after_s,
                              double fo4_s, double min_gain_s, uint32_t buffers,
                              uint32_t instances);

/// A hold deficit can only be borrowed against the same endpoint's late slack.
bool skewHoldEndpointSafe(float before, float after, float setup_after,
                          float margin, float max_deficit);

/// Launch-side upstream-isolation repairability check: even when a setup-critical capture D pin
/// has negative late slack, a fast incoming hold path L_fast -> C/D is safely repairable by
/// RepairHold Upstream-Isolation whenever L_fast's output pin carries >2*deficit + 80ps late slack.
bool skewHoldLaunchRepairable(float before, float after, float launch_setup_after,
                              float margin, float max_deficit);

}  // namespace detail

struct UsefulSkewOptions {
  bool enabled = true;
  bool physical_buffers = true;
  bool respect_dont_use = true;
  // <= 0.0 derives maximum push from the timing graph, hold checks, and legal sites (no 0.48T cap).
  double max_push_period_ratio = 0.0;
  // <= 0.0 removes artificial FO4 cap; bounded by timing graph, clock period, and legal sites.
  double max_push_fo4 = 0.0;
  float hold_margin_s = 0.0f;
  float min_hold_guard_s = 15e-12f;
  double hold_guard_fo4 = 0.15;
  double ocv_hold_factor = 1.20;
  /// When RepairHold runs immediately after UsefulSkew, allow a small repairable
  /// hold dip (e.g. ~0.50..0.75 * d_fo4, matching PR #600 hold_floor_tol) so
  /// large WNS gains aren't vetoed by a -15ps hold deficit that RepairHold fixes!
  float allow_repairable_hold_deficit_s = 0.0f;
  double max_utilization = 1.0;
  // 0 = convergence-driven / area-bounded (no artificial round, batch, or stage caps).
  uint32_t max_rounds = 0;
  uint32_t max_paths = 8192;
  uint32_t max_buffers_per_round = 0;
  uint32_t max_stages_per_ff = 0;
  float min_wns_gain_s = 2e-12f;
  bool enable_hold_fixing_skew = true;
  float hold_fixing_trigger_s = -15e-12f;
  analysis::ParasiticEstimator* parasitics = nullptr;
  legalizer::IncrementalAbacus* abacus = nullptr;
};

struct UsefulSkewResult {
  uint32_t rounds_accepted = 0;
  uint32_t ffs_pushed = 0;
  uint32_t buffers_inserted = 0;
  double setup_wns_before_s = 0.0;
  double setup_wns_after_s = 0.0;
  double setup_tns_before_s = 0.0;
  double setup_tns_after_s = 0.0;
  double hold_wns_before_s = 0.0;
  double hold_wns_after_s = 0.0;
  std::unordered_map<ieco::PinId, float> applied_clock_offsets_s;
};

UsefulSkewResult runDualCornerUsefulSkew(ieco::EcoSession& session,
                                         const analysis::TechDesignScale& scale,
                                         const UsefulSkewOptions& opts = {});

struct PreCtsUsefulSkewOptions {
  double max_early_pull_s = 0.0;       // <=0: derive from timing graph & physical realizability
  double max_late_push_s = 0.0;        // <=0: derive from timing graph & physical realizability
  double max_pull_period_ratio = 0.0;  // <=0: unboxed graph-derived bounds (no 0.10T cap)
  double max_push_period_ratio = 0.0;  // <=0: unboxed graph-derived bounds (no 0.48T cap)
  bool respect_dont_use = true;
  float hold_margin_s = 20e-12f;       // Hold safety guard above 0
  double ocv_hold_factor = 1.15;       // Conservative multiplier on pre-CTS hold clock-skew consumption
  /// Optional outgoing/launch-slack-aware repairable hold-debt budget (0 = strict zero hold debt).
  /// Only unlocks on hold paths with >2*deficit + 80ps setup slack on launch Q or capture D so
  /// Post-CTS/Post-GR RepairHold can cleanly close deep time-borrowing (e.g. multiplier pipelines).
  double max_repairable_hold_deficit_s = 0.0;
  double min_wns_gain_s = 15e-12;      // Minimum projected WNS improvement to emit targets
  double smooth_weight = 0.15;         // Spatial neighborhood smoothing weight during projection
  uint32_t max_late_endpoints = 16384;
  uint32_t max_early_endpoints = 16384;
};

struct PreCtsUsefulSkewResult {
  bool active = false;
  double setup_wns_before_s = 0.0;
  double setup_wns_projected_s = 0.0;
  double unconstrained_wns_s = 0.0;
  double cycle_lower_bound_wns_s = 0.0;
  double hold_wns_before_s = 0.0;
  uint32_t constrained_ffs = 0;
  uint32_t nonzero_ffs = 0;
  uint32_t limiting_hold_edges = 0;
  uint32_t icg_splits = 0;
  double min_offset_s = 0.0;
  double max_offset_s = 0.0;
  double elapsed_ms = 0.0;
  /// Map from full pin name ("inst/CK") to target clock arrival offset in ns.
  std::map<std::string, double> pin_offsets_ns;
};

/// Solve bidirectional, hold-safe, spatially-smoothed Pre-CTS clock arrival offsets
/// on the legalized Pre-CTS netlist (ideally under 3D ExactEgr RC) to feed into iCTS.
PreCtsUsefulSkewResult planPreCtsUsefulSkew(ieco::EcoSession& session,
                                            const PreCtsUsefulSkewOptions& opts = {});

struct ClockGateSlewResult {
  uint32_t icgs_upsized = 0;
  uint32_t ck_drivers_upsized = 0;
  uint32_t slew_violations_before = 0;
  uint32_t slew_violations_after = 0;
};

/// Upsize slew-violating clock-gating cells (ICG*, including unowned/generated-clock ICGs
/// missed by SDC CTS and combinational RepairDesign) and their direct CK drivers.
ClockGateSlewResult repairClockGateSlews(ieco::EcoSession& session,
                                         analysis::ParasiticEstimator& parasitics,
                                         const analysis::TechDesignScale& scale,
                                         double max_utilization = 0.985,
                                         bool respect_dont_use = true);

}  // namespace ecc_placeopt::clock
