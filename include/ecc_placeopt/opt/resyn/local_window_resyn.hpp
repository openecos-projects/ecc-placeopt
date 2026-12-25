// SPDX-License-Identifier: Apache-2.0
// Module A — Engine A2: TRETS'11 witness-based compact reconvergent convex window
// extraction (6-80 gates, 1-4 POs, external combinational reentry convexity check)
// + unified-domain physical arrival bias & mapper-domain D_span ABC resynthesis
// + disposable-duplicate CEC + post-splice live CEC + reversible kFullIncremental
// authoritative trial acceptance.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

struct CompactWindowOptions {
  uint32_t min_window_gates = 5;
  uint32_t max_window_gates = 80;
  uint32_t max_mffc_seed_gates = 24;
  uint32_t max_tfi_hops = 5;
  uint32_t max_tfi_gates = 48;
  uint32_t max_tfo_hops = 2;
  uint32_t max_tfo_gates = 16;
  uint32_t max_witness_gates = 24;
  uint32_t max_pi = 24;
  uint32_t max_po = 6;
  double max_gamma_small = 1.60;  // |W| < 25
  double max_gamma_large = 0.95;  // |W| >= 25
  int32_t min_radius_rows = 10;
  int32_t max_radius_rows = 28;
  bool allow_convexity_closure = true;
};

struct CompactWindowResult {
  bool valid = false;
  abc_bridge::ExtractedCone cone;
  uint32_t reconvergent_joins = 0;
  uint32_t witness_gates_added = 0;
  uint32_t closure_gates_added = 0;
  double gamma = 0.0;
  int32_t radius_dbu = 0;
  std::string reject_reason;
};

/// TRETS'11 witness-based compact reconvergent convex window extractor anchored
/// at `pivot_inst`. Enforces bounded exclusive-fanin seed, shared radius/eligibility
/// across F/T/witnesses, live-path recollection from O1 to I0, global DesignView
/// external combinational reentry convexity check, Kahn topological order, and
/// hard boundary gates (6-80 gates, 1-4 PO, <=24 PI, gamma ceiling).
CompactWindowResult extractCompactReconvergentWindow(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::TechDesignScale& scale, ieco::InstId pivot_inst,
    const CompactWindowOptions& opts = {});

struct LocalWindowResynOptions {
  CompactWindowOptions window{};
  uint32_t max_paths = 48;
  uint32_t max_commits = 16;
  uint32_t max_trials = 64;
  int32_t max_net_gate_growth = 10;
  uint32_t max_post_map_gates = 96;
  uint32_t max_moved_old_insts = 256;
  int32_t max_abacus_disp_rows = 12;
  double max_local_density = 0.96;
  bool use_area_budget = false;
  double max_area_growth_um2 = 0.0;  // enforced when use_area_budget==true or > 0.0
  double d_span_relax_ratio = 0.08;  // win-bal relaxation ratio on optimizable D_span
  bool check_hold = true;
  float hold_margin_s = 0.0f;
  bool allow_non_violating_push = false;
  const analysis::PhysicalFieldPort* field_port = nullptr;
};

struct LocalWindowResynResult {
  uint32_t paths_scanned = 0;
  uint32_t pivots_tried = 0;
  uint32_t windows_extracted = 0;
  uint32_t rejected_non_convex = 0;
  uint32_t rejected_win_small = 0;
  uint32_t rejected_win_po = 0;
  uint32_t rejected_win_pi = 0;
  uint32_t rejected_win_gamma = 0;
  uint32_t candidates_mapped = 0;
  uint32_t trials_evaluated = 0;
  uint32_t commits = 0;
  uint32_t rejected_equiv = 0;
  uint32_t rejected_legal = 0;
  uint32_t rejected_leg_abacus = 0;
  uint32_t rejected_leg_disp = 0;
  uint32_t rejected_leg_moved = 0;
  uint32_t rejected_leg_dens = 0;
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

LocalWindowResynResult runLocalWindowResyn(
    analysis::LocalConeEvaluator& eval, const analysis::TechDesignScale& scale,
    const CellCandidates& candidates, const LocalWindowResynOptions& opts = {});

}  // namespace ecc_placeopt::opt
