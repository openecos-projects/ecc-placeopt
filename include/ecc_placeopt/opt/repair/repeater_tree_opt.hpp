// SPDX-License-Identifier: Apache-2.0
// Polarity-aware multi-stage BUF/INV repeater tree optimizer (RepeaterTreeOpt)
// with compact HFN leaf buffer selection (Plan Section 6 item 2),
// PhysicalFieldPort density budgeting, and Dual-Polarity Van Ginneken portfolio.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

struct RepeaterTreeOptOptions {
  float slack_cutoff_s = 0.0f;
  uint32_t max_trees = 48;
  uint32_t max_commits = 24;
  uint32_t min_fanout_for_hfn = 8;
  uint32_t max_leaves = 1024;
  uint32_t max_fanout_per_leaf_buf = 0;  // 0 => auto from TechDesignScale::repeaterFanoutCap
  bool enable_dissolve = true;
  bool enable_parallel_single = true;
  bool enable_balanced_inv_tree = true;
  bool enable_balanced_buf_tree = true;
  bool enable_super_sink_dp = true;
  bool enable_compact_hfn_tree = true;
  bool enable_dual_polarity_vg = true;
  bool enable_in_place_polarity_swap = false;  // Topology E: 0-new-net O(N) BUF<->INV DP
  bool enable_vg_on_existing_trees = false;    // Topology D: Dual-Polarity VG on dissolved existing trees + mixed polarity
  bool enable_hierarchical_vg_ss_dp = false;   // Topology F: Hierarchical super-sink + real Dual-Polarity VG-DP
  bool enable_post_rebuild_polish = false;     // Bottom-up NLDM co-sizing + frozen-cone polish + root driver co-sizing
  bool climb_multi_fanout_parents = false;     // Climb through multi-fanout parent repeaters in extractRepeaterTree
  bool enable_critical_branch_bypass = true;  // Topology G: zero-demolition critical-sink bypass
  uint32_t crit_bypass_max_paths = 64;        // critical endpoints traced upward to root_net
  uint32_t crit_bypass_max_leaves = 32;       // tie cap for bypassed buried critical leaves
  bool include_unbuffered_hfn = true;
  /// Qualify any critical unbuffered net with heavy stage delay (>2.5*FO4) and heavy
  /// capacitive load (>3*C_buf_typ) regardless of fanout (including sequential Q drivers!).
  bool enable_heavy_unbuffered_nets = true;
  /// When 3D GR is attached (`use_gr_routes && eval.routing().isAttached()`), verify each
  /// winning tree individually against live incremental GR rerouting + GR RC before committing,
  /// eliminating whole-wave `rto_gr` / `co1_tree` rollbacks from a single detoured tree.
  bool verify_per_tree_gr = true;
  /// When true (dense >=90% chips), permit rebuilding existing buffered trees into faster
  /// smaller INV/BUF topologies ONLY when new repeater area <= original repeater area!
  bool only_area_neutral_rebuilds = false;
  bool check_hold = true;
  float hold_margin_s = 0.0f;
  float min_gain_s = 1e-13f;
  float max_local_utilization = 0.92f;
  double max_utilization = 1.0;
  std::optional<double> max_area_growth_um2;
  bool use_gr_routes = true;
  const analysis::PhysicalFieldPort* field_port = nullptr;
  // Applied before selecting the limited set of roots for whole-tree rebuild.
  uint32_t min_existing_depth = 0;
  uint32_t min_existing_repeaters = 0;
};

struct ExtractedRepeaterTree {
  struct Leaf {
    ieco::PinId pin = ieco::kInvalidId;
    ieco::PointDbu loc{};
    float slack_s = 0.0f;
    float cap_f = 0.0f;
    bool inverted = false;
    uint32_t depth = 0;
  };

  ieco::NetId root_net = ieco::kInvalidId;
  ieco::PinId root_driver_pin = ieco::kInvalidId;
  ieco::InstId root_inst = ieco::kInvalidId;
  ieco::PointDbu root_loc{};
  std::vector<ieco::InstId> internal_repeaters;
  std::vector<ieco::NetId> internal_nets;
  std::vector<Leaf> leaves;
  uint32_t max_depth = 0;
  float worst_leaf_slack_s = 0.0f;
};

struct RepeaterTreeOptResult {
  uint32_t trees_extracted = 0;
  uint32_t trees_attempted = 0;
  uint32_t trees_committed = 0;
  uint32_t dissolved_wins = 0;
  uint32_t par1_wins = 0;
  uint32_t inv2_wins = 0;
  uint32_t buf2_wins = 0;
  uint32_t ss_dp_wins = 0;
  uint32_t compact_hfn_wins = 0;
  uint32_t dual_pol_vg_wins = 0;
  uint32_t in_place_pol_swap_wins = 0;
  uint32_t critical_bypass_wins = 0;
  uint32_t inserted_repeaters = 0;
  uint32_t removed_repeaters = 0;
  double elapsed_ms = 0.0;
};

/// Extract a single-source BUF/INV repeater tree starting from `seed_net`.
std::optional<ExtractedRepeaterTree> extractRepeaterTree(
    ieco::NetId seed_net, const ieco::DesignView& design, const ieco::TimingView& timing,
    const RepeaterTreeOptOptions& opts = {});

/// Build a single-trunk fanout-bounded tree preserving each sink's inversion parity.
ieco::BufferTreePlan buildMixedPolarityTree(
    const ExtractedRepeaterTree& tree, const ieco::TimingView& timing,
    const CellCandidates& candidates, const analysis::TechDesignScale& scale,
    double wire_c_per_dbu, uint32_t leaf_limit, bool invert_trunk);

/// Build a compact-leaf HFN balanced BufferTreePlan using
/// `CellCandidates::selectCompactLeafBuffer` (Plan Section 6 item 2).
ieco::BufferTreePlan buildCompactHfnBufferPlan(
    ieco::NetId root_net, const std::vector<ExtractedRepeaterTree::Leaf>& leaves,
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    uint32_t max_fanout_per_leaf_buf = 0);

/// Run RepeaterTreeOpt across critical repeater trees and high-fanout nets.
RepeaterTreeOptResult runRepeaterTreeOpt(analysis::LocalConeEvaluator& eval,
                                         const analysis::TechDesignScale& scale,
                                         const CellCandidates& candidates,
                                         const RepeaterTreeOptOptions& opts = {});

}  // namespace ecc_placeopt::opt
