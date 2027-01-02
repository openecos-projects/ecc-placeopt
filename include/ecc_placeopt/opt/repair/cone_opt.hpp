// SPDX-License-Identifier: MIT
// Multi-phase Critical-Cone Multi-Operator Setup Optimizer (ConeOpt)
// natively powered by LocalConeEvaluator + CellCandidates + DelayPenaltyTable
// + PhysicalFieldPort + DualPolarityVg.
#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>

#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/candidates/delay_penalty.hpp"
#include "ecc_placeopt/opt/repair/setup_search.hpp"
#include "ecc_placeopt/opt/repair/vg_probe_policy.hpp"

namespace ecc_placeopt::opt {

struct ConeOptOptions {
  bool run_zero_disp_prepass = true;
  bool enable_lr_sizing = true;
  bool run_wide_band = true;
  bool run_tns_band = true;
  bool run_wns_focus = true;
  bool run_post_legalize_polish = true;
  bool allow_clone = true;
  bool allow_gate_move = true;
  bool allow_vg_rebuffer = true;
  // Unset keeps the legacy VG policy for both structural operators.
  std::optional<bool> allow_load_isolation;
  std::optional<bool> allow_inverter_pair;
  bool allow_tree_rebuffer = true;
  bool allow_endpoint_ff = true;
  bool allow_load_downsize = true;
  bool allow_chain_resize = true;
  bool allow_logic_restructure = true;
  bool allow_unbuffer = true;
  bool enable_post_place_resyn_a1 = false;
  bool enable_post_place_resyn_a2 = false;
  bool post_place_resyn_check_hold = true;
  float post_place_resyn_hold_margin_s = 0.0f;
  bool check_hold = true;
  bool enforce_local_hold_floor = false;
  bool use_gr_routes = true;
  bool dense_clone_bottlenecks_only = false;
  float hold_margin_s = 0.0f;
  float over_target_ratio = 0.14f;
  uint32_t max_commits_per_phase = 64;
  bool enforce_area_budget = false;       // true => enforce max_area_growth_fraction even at 0.0
  double max_area_growth_fraction = 0.0;  // >0 (or enforce_area_budget) => area-budget mode
  double dap_area_weight_ps_per_um2 = 0.65;
  double max_utilization = 0.965;
  double wns_focus_max_utilization = 0.972;
  bool enable_bonn_roi = true;
  bool use_slack_loss_cones = false;
  const analysis::PhysicalFieldPort* field_port = nullptr;
  // Run buffering on its own cone before probing compound edits and moves.
  bool independent_topology_waves = false;
  bool per_group_band = false;
  bool flow_ranking = false;
  // Optional synchronous Post-GR acceptance of the embedded tree pass.
  // False means the caller has restored both the design and the routes.
  std::function<bool(const std::function<void()>&)> guard_tree_pass;
  bool allow_branch_split = false;
  bool allow_logic_isolation = false;
  uint32_t max_phase_b_vg_probes = 20;
  VgProbePolicy vg_policy = VgProbePolicy::kLegacy;
  // Revisit branching nets in the TNS band only, after the first GR refresh.
  bool tns_topology_polish = false;
  // Orthogonal advanced search flags propagated into every RepairSetup phase.
  SetupSearch search;
  // Optional wall-clock budget in seconds across ConeOpt phases (<= 0 => unlimited).
  double max_wall_s = 0.0;
};

struct ConeOptResult {
  uint32_t zero_disp_commits = 0;
  uint32_t lr_sized_cells = 0;
  uint32_t wide_band_commits = 0;
  uint32_t tns_band_commits = 0;
  uint32_t wns_focus_commits = 0;
  uint32_t polish_commits = 0;
  uint32_t upsized_cells = 0;
  uint32_t endpoint_ff_swaps = 0;
  uint32_t load_downsizes = 0;
  uint32_t chain_resizes = 0;
  uint32_t restructures = 0;
  uint32_t unbuffered_cells = 0;
  uint32_t tree_rebuf_commits = 0;
  uint32_t resyn_a1_commits = 0;
  uint32_t resyn_a2_commits = 0;
  uint32_t pin_swaps = 0;
  uint32_t cloned_cells = 0;
  uint32_t moved_cells = 0;
  uint32_t rebuffered_nets = 0;
  uint32_t branch_splits = 0;
  uint32_t logic_isolations = 0;
  uint32_t inserted_buffers = 0;
  uint32_t analytical_probes = 0;
  uint32_t trial_probes = 0;
  uint32_t phase_b_proposals = 0;
  uint32_t load_isolation_probes = 0, load_isolation_proposals = 0, load_isolation_commits = 0;
  uint32_t inverter_pair_probes = 0, inverter_pair_proposals = 0, inverter_pair_commits = 0;
  uint32_t wave_rollbacks = 0;
  uint32_t wave_bisections = 0;
  uint64_t sta_trials = 0;
  uint64_t local_trials = 0;
  uint64_t explicit_full_trials = 0;
  uint64_t fallback_full_trials = 0;
  uint64_t blocked_explicit_full_trials = 0;
  uint64_t full_sync_updates = 0;
  uint64_t begin_scope_syncs = 0;
  uint64_t drv_full_rebuilds = 0;
  uint64_t dcalc_level_resizes = 0;
  float wns_before_s = 0.0f;
  float wns_after_s = 0.0f;
  float tns_before_s = 0.0f;
  float tns_after_s = 0.0f;
  double area_before_um2 = 0.0;
  double area_after_um2 = 0.0;
  double elapsed_ms = 0.0;
};

ConeOptResult runConeOpt(analysis::LocalConeEvaluator& eval,
                         const analysis::TechDesignScale& scale,
                         const CellCandidates& candidates,
                         const DelayPenaltyTable* dap_table = nullptr,
                         const ConeOptOptions& opts = {});

namespace detail {

/// Feasibility-first KKT hierarchy (Priority 1 feasibility > Priority 2 speculative
/// positive-slack margin): when Setup is already met (`setup_wns_s >= 0`) and active
/// negative Hold has not yet been closed (`hold_wns_s < 0`), speculative positive-slack
/// LR (`raw_pos_lr`) must NOT expand cell footprints/utilization before RepairHold —
/// restrict it strictly to zero-displacement footprint-preserving swaps.
inline bool rawPosLrMustBeZeroDisp(bool raw_pos_lr, float setup_wns_s, bool has_dual_corner,
                                   bool check_hold, float hold_wns_s) {
  if (!raw_pos_lr) return false;
  if (!std::isfinite(setup_wns_s) || setup_wns_s < 0.0f) return false;
  return has_dual_corner && check_hold && std::isfinite(hold_wns_s) && hold_wns_s < 0.0f;
}

}  // namespace detail

}  // namespace ecc_placeopt::opt
