// SPDX-License-Identifier: Apache-2.0
// Module B — Step B1: Endpoint-conditioned epsilon-critical DAG + per-cluster
// mutually exclusive mandatory spine scheduling + anchored net-boundary Dinic
// min-cut (exact PI/PO hypergraph gadgets counting unique boundary nets once)
// + unary volume multiplier lambda sweep + convexity & local block refinement
// + exact integer gamma gate (20 * B(C) <= 11 * N(C), i.e., gamma <= 0.55).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

// =============================================================================
// Standalone Anchored Hypergraph Net-Boundary Dinic Solver (unit-testable)
// =============================================================================

struct HypergraphNetSpec {
  int32_t driver = -1;  // -1 => external driver (fixed at source x = 0)
  std::vector<int32_t> loads;  // internal consumer vertex IDs in [0, num_nodes)
  bool has_external_load = false;  // true => at least one consumer outside universe (x = 0)
  int64_t pi_cost = 1;
  int64_t po_cost = 1;
};

struct AnchoredMinCutInput {
  int32_t num_nodes = 0;
  std::vector<uint8_t> mandatory_inside;  // size num_nodes; 1 => anchored to sink (x = 1)
  std::vector<int64_t> unary_inside_cost;  // size num_nodes; >0 penalizes x=1, <0 rewards x=1
  std::vector<HypergraphNetSpec> nets;
};

struct AnchoredMinCutResult {
  bool feasible = false;
  int64_t objective_cut = 0;  // min-cut value (strictly < INF when feasible)
  int64_t unique_pi_nets = 0;
  int64_t unique_po_nets = 0;
  std::vector<uint8_t> in_region;  // size num_nodes; 1 => sink side (inside C)
};

/// Solve exact anchored net-boundary min-cut via Dinic:
///   Outside = Source (x_v = 0), Inside = Sink (x_v = 1), mandatory spine fixed at x_v = 1.
///   Each unique PI net pays `pi_cost` ONCE; each unique PO net pays `po_cost` ONCE.
AnchoredMinCutResult solveAnchoredNetMinCut(const AnchoredMinCutInput& input);

// =============================================================================
// Module B Macro Critical Cone Partitioner
// =============================================================================

struct MinCutPartitionOptions {
  uint32_t max_seed_paths = 64;
  uint32_t max_endpoints = 16;
  uint32_t max_clusters = 4;
  uint32_t max_universe_gates = 8000;
  uint32_t min_gates = 150;
  uint32_t max_gates = 3500;
  uint32_t target_gates_lo = 800;
  uint32_t target_gates_hi = 2500;
  uint32_t max_pi = 800;
  uint32_t max_po = 400;
  // Exact integer gamma ceiling: max_gamma_den * B(C) <= max_gamma_num * N(C) (default 20*B <= 11*N => 0.55)
  uint32_t max_gamma_num = 11;
  uint32_t max_gamma_den = 20;
  uint32_t max_local_refine_rounds = 10;
  uint32_t max_closure_gates = 320;
  // Allow traversing removable HFN repeaters inside deep cones (rebuilt symmetrically by HFN pass!)
  bool allow_removable_hfn_repeaters = true;
  // Constrained deep whole-cone slot (competes head-to-head against anchored-mincut & C_0)
  bool enable_whole_cone_slot = true;
  bool critical_only = false;  // Negative-slack growth, epsilon-critical anchors only.
  uint32_t whole_cone_max_gates = 16000;
  double whole_cone_max_util = 0.84;
  double epsilon_min_ps = 150.0;
  double epsilon_max_ps = 800.0;
  double epsilon_wns_frac = 0.25;
};

struct PartitionedCone {
  std::string kind;  // "anchored-mincut" or "whole-cone"
  uint32_t cluster_index = 0;
  abc_bridge::ExtractedCone cone;
  uint32_t spine_gates = 0;
  uint32_t num_gates = 0;
  uint32_t num_pi = 0;
  uint32_t num_po = 0;
  double gamma = 0.0;
  double worst_slack_s = 0.0;
  bool convex_verified = false;
};

struct MinCutPartitionSummary {
  uint32_t paths_considered = 0;
  uint32_t eps_graph_nodes = 0;
  double epsilon_ps = 0.0;
  uint32_t clusters_attempted = 0;
  uint32_t rejected_gamma = 0;
  uint32_t rejected_bounds = 0;
  uint32_t rejected_non_convex = 0;
  uint32_t rejected_infeasible_cut = 0;
  std::vector<PartitionedCone> partitions;
};

MinCutPartitionSummary partitionCriticalConesForMidplace(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const MinCutPartitionOptions& opts = {});

}  // namespace ecc_placeopt::opt
