// SPDX-License-Identifier: MIT
// Module A — Engine A1: BonnLogic physical-wire-delay-aware AND-OR / MUX2
// critical tree restructuring (exact paper Eq. (6) & Eq. (7) undetermined-circuit
// DP + minimax Huffman + native TimingView NLDM dual-polarity tree mapper +
// ReplacementPlan preservation closure + raw-support truth-table / AIG CEC proof
// + reversible kFullIncremental authoritative trial acceptance).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

// =============================================================================
// Shared Path Non-Monotonicity Factor (NMF) Analyzer (used by Engine A1 & A2)
// =============================================================================

struct PathNmfSegment {
  size_t path_index = 0;
  size_t start_arc_idx = 0;  // inclusive index into SetupDataPath::arcs
  size_t end_arc_idx = 0;    // inclusive index into SetupDataPath::arcs
  double cum_manhattan_um = 0.0;
  double direct_manhattan_um = 0.0;
  double nmf_raw = 1.0;       // raw ratio (inf when direct==0 & cum>0)
  double nmf_reg = 1.0;       // regularized ratio for stable ranking
  double actual_delay_s = 0.0;
  double ideal_buf_delay_s = 0.0;
  double slack_s = 0.0;
  double priority_score = 0.0;
  ieco::InstId pivot_inst = ieco::kInvalidId;
};

struct AnalyzedSetupPath {
  ieco::SetupDataPath path;
  double worst_nmf_raw = 1.0;
  double worst_nmf_reg = 1.0;
  double priority_score = 0.0;
  PathNmfSegment best_segment;
  bool has_segment = false;
};

/// Analyze top synchronous setup data paths with Plaza/Markov NMF (2..5-hop
/// subsegments) and optimal buffered-interconnect delay lower bound.
std::vector<AnalyzedSetupPath> analyzeSetupPathsWithNmf(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::TechDesignScale& scale, uint32_t max_paths = 48,
    bool include_non_violating = false);

// =============================================================================
// Pure Standalone BonnLogic Eq. (6) & Eq. (7) Undetermined-Circuit DP Solver
// =============================================================================

enum class BonnLogicOp : uint8_t {
  kLeaf = 0,
  kAnd = 1,
  kOr = 2,
};

struct BonnTreeNode {
  BonnLogicOp op = BonnLogicOp::kLeaf;
  int leaf_index = -1;  // valid iff op == kLeaf
  int left = -1;        // child index in BonnTreeSolution::nodes
  int right = -1;       // child index in BonnTreeSolution::nodes
  double est_arr_units = 0.0;
};

struct BonnTreeSolution {
  bool valid = false;
  int root = -1;
  int int_delay_units = 0;     // exact ceil(log2(W)) from integer DP
  double cont_delay_units = 0.0;  // continuous minimax-Huffman arrival units
  uint32_t binary_gate_count = 0;
  std::vector<BonnTreeNode> nodes;
};

struct BonnDpOptions {
  uint32_t max_frontier_size = 6;  // heuristic Pareto cap K per (state, root_op)
  uint32_t max_returned_solutions = 4;
};

/// Exact BonnLogic Eq. (6) & Eq. (7) undetermined-circuit DP on an alternating
/// AND-OR path of length m (2 <= m <= 14):
///   root_is_or == false: g(t_0,...,t_{m-1})  = t_0 & (t_1 | (t_2 & ...))
///   root_is_or == true : g*(t_0,...,t_{m-1}) = t_0 | (t_1 & (t_2 | ...))
/// Returns Pareto-ranked binary trees (delay-optimal first, plus compact trade-offs).
std::vector<BonnTreeSolution> solveBonnLogicAndOrDp(
    const std::vector<double>& adj_arr_units, bool root_is_or,
    const BonnDpOptions& opts = {});

/// Minimax-Huffman binary tree folding for a flat associative cluster (all AND or all OR).
BonnTreeSolution buildMinimaxHuffmanTree(const std::vector<double>& adj_arr_units,
                                         BonnLogicOp op);

/// Evaluate a BonnTreeSolution on an assignment bitmask (bit i = leaf i value).
bool evalBonnTreeSolution(const BonnTreeSolution& sol, uint32_t leaf_mask);

/// Evaluate the canonical alternating path g / g* on an assignment bitmask.
bool evalAlternatingPath(uint32_t m, bool root_is_or, uint32_t leaf_mask);

// =============================================================================
// Engine A1: Post-Placement Physical-Aware AND-OR / MUX2 Path Restructurer
// =============================================================================

struct AndOrRestructureOptions {
  uint32_t max_paths = 48;
  uint32_t max_commits = 24;
  uint32_t max_trials = 96;
  uint32_t min_chain_gates = 3;
  uint32_t max_chain_gates = 12;
  uint32_t max_leaves = 14;
  uint32_t max_preserved_dup_gates = 10;
  int32_t max_net_gate_growth = 10;
  uint32_t max_moved_old_insts = 256;
  int32_t max_abacus_disp_rows = 12;
  double max_local_density = 0.96;
  bool use_area_budget = false;
  double max_area_growth_um2 = 0.0;  // enforced when use_area_budget==true or > 0.0
  bool check_hold = true;
  float hold_margin_s = 0.0f;
  bool allow_non_violating_push = false;
  bool enable_parity_tree_restructure = false;  // Opt-in standalone XOR/XNOR parity-tree DP
  uint32_t max_non_wns_commits = 0;             // > 0 => deterministic exit after N consecutive <0.05*FO4 WNS commits
  uint32_t max_consecutive_failed_trials = 0;   // > 0 => deterministic exit after M consecutive non-committing trials
  double max_wall_seconds = 0.0;                // 0 => deterministic (disabled in production flow; no wall-clock cutoff)
  const analysis::PhysicalFieldPort* field_port = nullptr;
};

struct AndOrRestructureResult {
  uint32_t paths_scanned = 0;
  uint32_t chains_extracted = 0;
  uint32_t candidates_mapped = 0;
  uint32_t trials_evaluated = 0;
  uint32_t electrical_trials = 0;
  uint32_t receiver_trims = 0;
  uint32_t output_buffers = 0;
  uint32_t short_trials = 0;
  uint32_t short_commits = 0;
  uint32_t parity_commits = 0;
  uint32_t commits = 0;
  uint32_t rejected_equiv = 0;
  uint32_t rejected_legal = 0;
  uint32_t rejected_leg_abacus = 0;
  uint32_t rejected_leg_disp = 0;
  uint32_t rejected_leg_moved = 0;
  uint32_t rejected_leg_dens = 0;
  uint32_t rejected_plan_drop = 0;
  uint32_t rejected_drv_hold = 0;
  uint32_t rejected_timing = 0;
  int32_t net_gate_delta = 0;
  double net_area_delta_um2 = 0.0;
  float wns_before_s = 0.0f;
  float wns_after_s = 0.0f;
  float tns_before_s = 0.0f;
  float tns_after_s = 0.0f;
  double elapsed_ms = 0.0;
};

AndOrRestructureResult runAndOrPathRestructurer(
    analysis::LocalConeEvaluator& eval, const analysis::TechDesignScale& scale,
    const CellCandidates& candidates, const AndOrRestructureOptions& opts = {});

// =============================================================================
// Engine A1-Batch: Wave-Batched Arrival-Aware Low-Stack & XOR3 Decomposer
// =============================================================================
// High-throughput post-placement complement to multi-gate BonnLogic DP:
// scans critical high-stack (stack >= 3 or inputs >= 4) and XOR3/XNOR3 gates,
// maps each into stack<=2 low-stack cells with <1us exact 64-bit truth-table
// CEC, packs up to `max_gates_per_wave` net-disjoint gates per wave, and commits
// each wave with a single Abacus + ExactEgr + OpenSTA check (with binary-split
// rollback on any DRV/Hold/WNS/legality regression).
struct BatchedLowStackOptions {
  uint32_t max_waves = 0;            // 0 => convergence-driven (stop naturally on diminishing gain)
  uint32_t max_gates_per_wave = 48;
  uint32_t max_commits = 0;          // 0 => unlimited until natural convergence / util ceiling
  int32_t max_abacus_disp_rows = 20;
  double max_local_density = 0.96;
  bool use_area_budget = false;
  double max_area_growth_um2 = 0.0;
  double max_utilization = 0.94;     // physical die utilization ceiling
  bool check_hold = true;
  float hold_margin_s = 0.0f;
  float slack_band_fraction = 0.35f;  // target pins within [wns, min(-10ps, wns + frac*|wns|)]
  double min_pred_gain_ps = 0.0;      // 0 => Liberty-calibrated 0.15 * d_fo4 (no fixed ps cliff!)
  bool symmetric_best_drive_ref = true;  // compare against best same-function Liberty drive!
  bool enable_fanout_cloning = true;       // arrival-skewed & spatial FO>=2 critical-sink cloning
  bool enable_receiver_isolation = true;   // Non-critical receiver isolation behind min-Cin buffer
  bool enable_parity_tree_dp = true;       // Arrival-aware multi-input XOR2/XNOR2/XOR3 parity DP
  bool enable_asymmetric_xor2 = true;      // arrival-asymmetric XOR2/XNOR2 -> INV(early)+MUX2
  bool enable_mux4_decomp = true;          // arrival-aware 6-in MUX4/MUXI4 -> 3x MUX2/MUXI2
  bool enable_self_funding_reclaim = true; // non-critical overdrive reclaim on dense/budgeted dies
  bool enable_multigate_physyn = true;     // follow-up dynamic multi-gate ABC-dch + PhyMap pass
  bool convergence_driven = true;          // ignore legacy wall-sec/wave caps; stop on natural convergence
  double max_wall_seconds = 0.0;           // 0 => convergence-driven (no arbitrary wall cutoff)
  const analysis::PhysicalFieldPort* field_port = nullptr;
};

struct BatchedLowStackResult {
  uint32_t waves_run = 0;
  uint32_t candidates_scanned = 0;
  uint32_t candidates_mapped = 0;
  uint32_t waves_committed = 0;
  uint32_t wave_splits = 0;
  uint32_t commits = 0;
  uint32_t high_stack_commits = 0;
  uint32_t xor3_commits = 0;
  uint32_t xor2_commits = 0;
  uint32_t mux4_commits = 0;
  uint32_t clone_commits = 0;
  uint32_t isolate_commits = 0;
  uint32_t parity_tree_commits = 0;
  uint32_t multigate_commits = 0;
  uint32_t reclaimed_insts = 0;
  double reclaimed_area_um2 = 0.0;
  uint32_t rejected_cec = 0;
  uint32_t rejected_up_cap = 0;
  uint32_t rejected_legal = 0;
  uint32_t rejected_drv = 0;
  uint32_t rejected_hold = 0;
  uint32_t rejected_timing = 0;
  int32_t net_gate_delta = 0;
  double net_area_delta_um2 = 0.0;
  float wns_before_s = 0.0f;
  float wns_after_s = 0.0f;
  float tns_before_s = 0.0f;
  float tns_after_s = 0.0f;
  double elapsed_ms = 0.0;
};

struct BatchedLowStackScalePolicy {
  bool large_soc = false;
  uint32_t max_waves = 0;
  uint32_t max_gates_per_wave = 0;
  int max_split_depth = 6;
  uint32_t max_splits_per_wave = 48;
  uint32_t multigate_max_waves = 0;
  uint32_t multigate_max_cones_per_wave = 0;
};

/// Complexity-gated deterministic wave/bisection schedule for batched low-stack
/// restructuring (zero change for designs below 100k instances; bounded waves,
/// batch size, bisection depth/budget, and follow-up multi-gate PhySyn for >=100k SoCs).
BatchedLowStackScalePolicy computeBatchedLowStackScalePolicy(
    uint32_t alive_insts, const BatchedLowStackOptions& opts);

/// Fast kLocalProjection screen predicate for batched low-stack trials.
/// Rejects zero-gain / negative no-ops while passing both global-projected gains
/// and watched-cone local slack gains (needed when capture endpoints lie >4 hops
/// beyond the local projection horizon, where kLocalProjection leaves global WNS/TNS
/// unchanged).
bool batchedLowStackFastScreenWin(size_t batch_size, float fd_wns_s, float fd_tns_s,
                                  float fd_cone_wns_s = 0.0f, float fd_cone_tns_s = 0.0f);

/// Wave-level marginal-gain convergence predicate (absolute FO4 floor below 100k
/// instances; scale-invariant relative WNS/TNS floor for >=100k SoCs).
bool batchedLowStackWaveIsLowGain(double wave_dwns_s, double wave_dtns_s, double pre_wave_wns_s,
                                  double pre_wave_tns_s, double d_fo4_s, bool large_soc);

BatchedLowStackResult runBatchedLowStackDecomposer(
    analysis::LocalConeEvaluator& eval, const analysis::TechDesignScale& scale,
    const CellCandidates& candidates, const BatchedLowStackOptions& opts = {});

/// Post-CTS hold-safe wave-batched restructuring:
/// runs symmetric-sized dual-polarity low-stack decomposition + arrival-skewed
/// fanout-cone cloning on propagated-clock critical paths with strict dual-corner
/// hold, DRV, and legalization protection.
BatchedLowStackResult runPostCtsWaveResyn(
    analysis::LocalConeEvaluator& eval, const analysis::TechDesignScale& scale,
    const CellCandidates& candidates, double max_utilization = 0.94,
    float hold_margin_s = 0.0f,
    const analysis::PhysicalFieldPort* field_port = nullptr);

}  // namespace ecc_placeopt::opt
