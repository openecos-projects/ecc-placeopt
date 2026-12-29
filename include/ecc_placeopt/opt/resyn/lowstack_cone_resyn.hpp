// SPDX-License-Identifier: MIT
// Standalone Low-Stack Critical-Cone Resynthesis:
//   Selects backward-closed convex critical combinational cones (default top-30% by
//   endpoint slack), protects arithmetic/parity atoms (ADDF/ADDH/FA/HA/XOR3/XNOR3),
//   remaps via ABC onto the low-stack <=4-input LVT library to unlock backend X8-X20
//   drive headroom, and verifies every spliced layer with 100% live post-strip SAT CEC.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "ieco/eco_session.hpp"

namespace ecc_placeopt::abc_bridge {
class NetProtectionCache;
}

namespace ecc_placeopt::opt {

/// Physical timing snapshot taken with HFN and temporary RD both present.
struct LowStackPhysicalLens {
  std::unordered_set<ieco::InstId> selected_insts;
  std::unordered_map<ieco::NetId, std::pair<float, float>> pi_arrivals_ps;
  std::unordered_map<ieco::NetId, std::pair<float, float>> pi_slews_ps;
  std::unordered_map<ieco::NetId, std::pair<float, float>> po_cap_ceiling_ff;
  bool valid = false;
  // Pre-rollback ranking for shared Phase 2 windows.
  std::unordered_map<ieco::InstId, float> seed_slack_s;
};

LowStackPhysicalLens captureLowStackPhysicalLens(
    ieco::EcoSession& session, const std::unordered_set<ieco::InstId>& orig_comb_insts,
    const std::unordered_set<ieco::NetId>& orig_nets, const std::string& scope = "top30",
    bool protect_arithmetic_atoms = true, bool capture_window_timing = false);

/// Structural branch summary for a combinational buffer/inverter repeater.
struct RepeaterBranchInfo {
  bool is_repeater = false;
  uint32_t total_fanout = 0;
  uint32_t critical_fanout = 0;
  uint32_t side_fanout = 0;
  bool is_delay_cell = false;
  bool admissible_branch_aware = false;
};

/// Classify a buffer/inverter structurally by fanout, criticality, and Liberty role
/// (without name-prefix exclusions) so branch-aware resynthesis can admit shared
/// repeaters while keeping external side loads preserved as explicit cone PO ports.
RepeaterBranchInfo classifyRepeaterBranch(const ieco::DesignView& design,
                                          const ieco::TimingView& timing,
                                          ieco::InstId inst,
                                          uint32_t max_internal_fanout = 24u,
                                          float critical_slack_cutoff_s = 0.0f);

/// Protect the same arithmetic, high-fanout and repeater barriers as LowStack.
/// When `allow_branch_aware_repeaters` is true, bounded-fanout shared repeaters
/// (even HFN/DRV-created buffers/inverters) are admitted structurally so cones can
/// split/absorb critical branches while preserving side-load fanouts as cone POs.
bool isLowStackWindowGate(const ieco::DesignView& design, const ieco::TimingView& timing,
                          ieco::InstId inst, uint32_t max_internal_fanout,
                          bool allow_branch_aware_repeaters = false,
                          abc_bridge::NetProtectionCache* prot_cache = nullptr);

struct LowStackConeResynOptions {
  std::string scope = "top30";  // "top30" (backward-closed critical cones) or "full"
  std::uint32_t max_inputs = 4;
  bool respect_dont_use = true;
  bool protect_arithmetic_atoms = true;
  bool protect_hfn_repeaters = false; // Keep HFN/DRV repeater trees as blackbox barriers when kept
  std::uint32_t max_internal_fanout = 0; // > 0 => keep drivers with fanout > N as cone barriers (no naked HFN inside ABC!)
  double relax_ratio = 0.06;          // Legacy single-point balanced relaxation when Pareto is off
  bool pick_min_delay = false;        // When true, disable Pareto/dnsize and pick `scl-min-delay`
  bool enable_pareto_select = true;   // PR #600 multi-point Delay-Area-Util Pareto selection (!pick_min_delay)
  double area_delay_weight = 1.5;     // PR #600 base weight: score = gain_pct - w * max(0, 100*dutil)
  double max_util_delta = 0.08;       // Max cumulative placeable utilization delta across all layers
  double max_gate_expansion_ratio = 1.65;  // Max retained_gates / orig_gates per cone layer
  double min_delay_gain_pct = 1.0;         // Min delay gain (%) unless shrinking area without delay loss
  double high_gain_util_ceiling = 0.88;    // Dense-chip util ceiling for >=25% logic delay wins
  double max_utilization = 0.0;       // > 0 => cap placeable util (default 0.88 under Pareto)
  const LowStackPhysicalLens* physical_lens = nullptr;  // Optional post-HFN physical timing lens
};

struct LowStackConeResynResult {
  bool ok = false;
  std::uint32_t layers_spliced = 0;
  std::uint32_t layers_cec_proven = 0;
  std::uint32_t gates_before = 0;
  std::uint32_t gates_after = 0;
  std::uint32_t complex_5in_before = 0;
  std::uint32_t complex_5in_after = 0;
  std::uint32_t complex_4in_before = 0;
  std::uint32_t complex_4in_after = 0;
  double area_before_um2 = 0.0;
  double area_after_um2 = 0.0;
  std::string error;
};

LowStackConeResynResult runLowStackConeResyn(ieco::EcoSession& session,
                                             const LowStackConeResynOptions& opts = {});

}  // namespace ecc_placeopt::opt
