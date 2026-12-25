// SPDX-License-Identifier: Apache-2.0
// Module B — Step B2: Symmetric Pre-MidSens Identity-Arm Verifier with:
//   - Frozen checkpoint B & ScopedSpeculativeNoPublish (zero raw iDB/PG leaks)
//   - Matched Identity Arm C_0 (identical HFN/RD/RC/STA/FastEGR domain)
//   - Virtual-center star bi-directional PCG placement (true residual < 1e-3)
//     + full-rectangle macro-safe projection + coincident-pin spreading
//   - Verifier-owned CPU-only DesignView -> irt::FastEgrSession adapter
//     (independent H and V top1/overflow/hotspot + exact full-netlist pin/HPWL)
//   - 5-level executable lexicographic verdict (Contract S6)
//   - Shadow-mode verification OR deterministic single-commit winner replay.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/resyn/mincut_cone_partitioner.hpp"
#include "ieco/eco_session.hpp"
#include "ieco/types.hpp"

namespace irt {
class FastEgrSession;
}  // namespace irt

namespace ecc_placeopt::opt {

// =============================================================================
// Verifier-Owned CPU-Only DesignView -> irt::FastEgrSession Adapter
// =============================================================================

struct FastEgrCongestionMetrics {
  bool valid = false;
  float h_top1pct = 0.0f;
  float v_top1pct = 0.0f;
  float h_max = 0.0f;
  float v_max = 0.0f;
  double h_total_overflow = 0.0;
  double v_total_overflow = 0.0;
  uint32_t h_hotspot_bins = 0;
  uint32_t v_hotspot_bins = 0;
  // Exact whole-netlist signal pin/net/HPWL metrics (unaffected by ignore_net_degree=100)
  uint64_t total_signal_pins = 0;
  uint64_t total_signal_nets = 0;
  double total_hpwl_um = 0.0;
  double elapsed_ms = 0.0;
};

class DesignViewFastEgrEvaluator {
 public:
  DesignViewFastEgrEvaluator();
  ~DesignViewFastEgrEvaluator();

  DesignViewFastEgrEvaluator(const DesignViewFastEgrEvaluator&) = delete;
  DesignViewFastEgrEvaluator& operator=(const DesignViewFastEgrEvaluator&) = delete;

  /// Initialize exclusive CPU-only irt::FastEgrSession directly from DesignView
  /// routing layers (`min_route_layer..max_route_layer`) and fixed macro/blockage geometry.
  bool init(const ieco::DesignView& design, int32_t min_route_layer = 1,
            int32_t max_route_layer = 4, int32_t num_threads = 4);

  bool initialized() const { return session_ != nullptr; }

  /// Export live DesignView external pins and run stateless (`reset_history=true`,
  /// `update_history=false`) FastEGR evaluation with independent H and V metrics.
  FastEgrCongestionMetrics evaluate(const ieco::DesignView& design);

 private:
  std::unique_ptr<irt::FastEgrSession> session_;
  int32_t dbu_per_um_ = 1000;
  int32_t nx_ = 0;
  int32_t ny_ = 0;
};

// =============================================================================
// Virtual-Center Star Bi-Directional PCG Placement (Unit-Testable)
// =============================================================================

struct VirtualCenterPcgResult {
  bool converged = false;
  bool used_fallback = false;
  uint32_t iterations = 0;
  double rel_residual_x = 0.0;
  double rel_residual_y = 0.0;
  uint32_t macro_overlaps_remaining = 0;
  uint32_t coincident_spread_moves = 0;
};

/// Place `spliced_insts` by minimizing the unambiguous virtual-center star quadratic
/// objective via Jacobi-PCG (converged iff ||b - Ax||_2 / max(||b||_2, 1e-9) < 1e-3
/// within 80 iterations), followed by SimPL-style 2-iteration recursive 2D quantile
/// spreading onto the deleted cone's pre-splice coordinates `old_cone_locs` (when
/// provided) with anchored PCG wirelength smoothing, full-rectangle macro-safe
/// projection, and deterministic coincident-pin spreading. With nonempty
/// released_areas (DBU^2, parallel to old_cone_locs), use area-weighted
/// spreading and six axes-specific bound-to-bound solves instead.
VirtualCenterPcgResult placeSplicedConeVirtualCenterPcg(
    ieco::DesignView& design, const std::vector<ieco::InstId>& spliced_insts,
    ieco::PointDbu centroid_dbu, int32_t max_iters = 80, double tol = 1e-3,
    const std::vector<ieco::PointDbu>& old_cone_locs = {},
    const std::vector<double>& released_areas = {});

// =============================================================================
// Symmetric Pre-MidSens Identity-Arm Verifier (Contract S6)
// =============================================================================

struct MidplaceVerifierOptions {
  MinCutPartitionOptions partition{};
  bool shadow_mode = true;  // Phase 2 default: evaluate & log without mutating DesignView!
  uint32_t max_materialized_candidates = 3;  // Evaluate diverse Pareto portfolio (bal/fast/area)
  uint32_t fixed_endpoint_count = 64;
  int32_t min_route_layer = 1;
  int32_t max_route_layer = 4;
  int32_t fast_egr_threads = 4;
  double max_utilization = 0.88;
  double max_alive_inst_growth_ratio = 0.30;
  double max_signal_pin_growth_ratio = 0.25;
  float hold_margin_s = 0.0f;
  float slew_margin = 0.0f;
  float cap_margin = 0.0f;
  bool respect_dont_use = true;
  bool respect_dont_touch = true;
  bool run_symmetric_hfn_rd = true;
  bool enable_dual_library = false;
  bool enable_wire_load = false;
  bool enable_b2b = false;
};

struct MidplaceCandidateVerdict {
  std::string label;
  std::string partition_kind;
  uint32_t cluster_index = 0;
  uint32_t orig_gates = 0;
  uint32_t mapped_gates = 0;
  uint32_t num_pi = 0;
  uint32_t num_po = 0;
  double gamma = 0.0;
  double est_scl_gain_pct = 0.0;
  bool cec_pre_ok = false;
  bool cec_post_ok = false;
  bool pcg_converged = false;
  bool pcg_used_fallback = false;
  bool restore_verified = false;
  uint32_t macro_overlaps = 0;
  uint32_t new_inst_macro_overlaps = 0;
  uint32_t measured_setup_endpoints = 0;
  uint32_t measured_hold_endpoints = 0;
  // Level 1..4 verdict gates
  bool level1_integrity = false;
  bool level2_feasible = false;
  bool level3_non_regress = false;
  bool level4_win = false;
  std::string l1_fail_detail;
  std::string reject_reason;
  // Post-trial symmetric metrics (apples-to-apples with C_0)
  float setup_wns_s = 0.0f;
  float setup_tns_s = 0.0f;
  float hold_wns_s = 0.0f;
  float hold_tns_s = 0.0f;
  float fixed_ep_worst_slack_s = 0.0f;
  std::vector<float> fixed_ep_slacks_s;
  uint32_t slew_vios = 0;
  uint32_t cap_vios = 0;
  uint32_t fanout_vios = 0;
  uint32_t alive_insts = 0;
  double util = 0.0;
  // Worst late setup path breakdown for physical diagnostics (cell vs wire vs depth)
  uint32_t worst_path_stages = 0;
  double worst_path_cell_ps = 0.0;
  double worst_path_wire_ps = 0.0;
  FastEgrCongestionMetrics egr;
};

struct MidplaceVerifierResult {
  bool ran = false;
  bool shadow_mode = true;
  bool checkpoint_restore_exact = false;
  bool winner_committed = false;
  bool replay_verified = false;
  int winner_index = -1;
  double baseline_restore_wns_err_ps = 0.0;
  MidplaceCandidateVerdict identity_c0;
  MinCutPartitionSummary partition_summary;
  std::vector<MidplaceCandidateVerdict> candidates;
  double elapsed_ms = 0.0;
};

MidplaceVerifierResult runMidplaceResynVerifier(
    ieco::EcoSession& session, analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const MidplaceVerifierOptions& opts = {});

}  // namespace ecc_placeopt::opt
