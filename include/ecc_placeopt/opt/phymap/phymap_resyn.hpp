// SPDX-License-Identifier: MIT
// Transactional PhyMap-NLDM cone resynthesis orchestrator with 100% live SAT CEC,
// OpenSTA WNS/TNS/area guardrails, and white-box telemetry.
#pragma once

#include <cstdint>
#include <string>
#include <map>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/opt/phymap/phymap_library.hpp"
#include "ecc_placeopt/opt/phymap/phymap_mapper.hpp"
#include "ieco/eco_session.hpp"
#include "ieco/eco_transaction.hpp"

namespace ecc_placeopt::opt {
class CellCandidates;
}  // namespace ecc_placeopt::opt

namespace ecc_placeopt::legalizer {
class IncrementalAbacus;
}  // namespace ecc_placeopt::legalizer

namespace ecc_placeopt::phymap {

struct PhyMapConeResynOptions {
  PhyMapOptions map_opts{};
  bool verify_cec = true;
  bool verify_opensta = true;
  /// Reject candidate if OpenSTA WNS worsens by more than this margin (ps).
  float max_wns_regression_ps = 2.0f;
  /// Optional per-cone area ratio for comparison runs (<= 0 disables).
  double max_area_ratio = 0.0;
  /// Whole-chip movable area / placeable area after the edit, including all prior
  /// commits. Use a fraction in (0, 1]. Defaults to the unified flow cap.
  double max_utilization = 0.96;
  std::string name_prefix = "phymap";
  bool verbose = false;
  // Use the estimator that owns the live RC and its early/late caches.
  analysis::ParasiticEstimator* parasitics = nullptr;
  bool use_estimator_wire_rc = true;
  float max_tns_regression_ps = 0.0f;
  bool protect_hfn_repeaters = true;
  /// When true, admit bounded-fanout shared repeaters (structural eligibility, no name-prefix
  /// block) while explicitly preserving and guarding all external side-load PO ports.
  bool allow_branch_aware_repeaters = false;
  uint32_t max_internal_fanout = 16;  // zero disables the additional cut boundary
  bool shadow = false;
  /// When true together with `shadow = true`, keep shadow ranking (both Osz and mapped
  /// candidates) strictly on fast `kLocalProjection` without escalating to whole-chip
  /// `kFullIncremental`; authoritative `kFullIncremental` runs only on winning commit replay.
  bool shadow_local_only = false;
  /// For Phase 2, the unchanged original wins ties at both trial and replay.
  bool require_improvement = false;
  /// Bundled local NLDM drive sizing rounds run inside the trial transaction before
  /// final CEC/OpenSTA verification (0 disables; preserves legacy un-sized evaluation).
  uint32_t local_sizing_rounds = 0;
  /// Prebuilt equivalent-cell table for bundled local sizing (nullptr disables sizing).
  const opt::CellCandidates* sizing_candidates = nullptr;
  /// Respect dont_use masters during bundled local sizing.
  bool sizing_respect_dont_use = true;
  /// Local density/congestion area penalty factor (>= 1.0) from PhysicalFieldPort.
  float local_area_penalty = 1.0f;
  /// Allow cone-scoped PO worst-slack/TNS gain to qualify as improvement when global
  /// chip WNS is masked by an unrelated unbuffered cliff elsewhere on the chip.
  bool allow_cone_po_improvement = false;
  float min_cone_po_gain_ps = 5.0f;
  /// Max allowed late slack regression (ps) on external PI side-branches (<= 0 disables).
  float max_pi_side_regression_ps = 0.0f;
  /// Optional incremental legalizer for post-placement / post-CTS legal cone resynthesis.
  legalizer::IncrementalAbacus* abacus = nullptr;
  int32_t max_abacus_disp_rows = 16;
  double max_local_density = 0.96;
  /// When true (Post-CTS), strictly guard global dual-corner hold WNS/TNS against regression.
  bool check_hold = false;
  float hold_margin_s = 0.0f;
  /// Pair area-growing candidates hitting local Abacus density /
  /// displacement limits with nearby positive-slack non-critical downsizing in the same transaction.
  bool enable_paired_local_reclaim = true;
};

struct PhyMapConeResynOutcome {
  bool accepted = false;
  bool passed_guards = false;
  bool cec_passed = false;
  uint32_t orig_gates = 0;
  uint32_t mapped_gates = 0;
  double orig_area_um2 = 0.0;
  double mapped_area_um2 = 0.0;
  double trial_utilization = -1.0;  // before rollback, negative if never measured
  double est_hpwl_um = 0.0;
  float mapper_wns_before_ps = 0.0f;
  float mapper_wns_after_ps = 0.0f;
  float sta_wns_before_ps = 0.0f;
  float sta_wns_after_ps = 0.0f;
  double sta_tns_before_ps = 0.0;
  double sta_tns_after_ps = 0.0;
  float cone_po_wns_before_ps = 0.0f;
  float cone_po_wns_after_ps = 0.0f;
  double cone_po_tns_before_ps = 0.0;
  double cone_po_tns_after_ps = 0.0;
  float pi_side_wns_before_ps = 0.0f;
  float pi_side_wns_after_ps = 0.0f;
  bool has_cone_po_timing = false;
  bool has_pi_side_timing = false;
  uint32_t local_resizes = 0;
  uint32_t paired_local_reclaims = 0;
  double donor_reclaimed_area_um2 = 0.0;
  std::vector<ieco::InstId> created_insts;
  double elapsed_ms = 0.0;
  std::string reject_reason;
};

/// Pure candidate generation, without trial edits. Diagnostics include map failure reasons.
bool generatePhyMapCandidate(ieco::EcoSession& session, const PhyMapLibrary& lib,
                             const abc_bridge::ExtractedCone& cone,
                             const PhyMapConeResynOptions& opts, ieco::MappedCone& mapped,
                             PhyMapConeResynOutcome& diagnostics);

/// Pure candidate generation starting from an external structurally-restructured seed
/// `ieco::MappedCone` (e.g., ABC arrival-aware `if -g -K 6; dch -f`), mapped with PhyMap's
/// physical NLDM + wire-RC + per-PO RAT + PI-drive-R engine.
bool generatePhyMapCandidateFromSeedCone(ieco::EcoSession& session, const PhyMapLibrary& lib,
                                         const abc_bridge::ExtractedCone& cone,
                                         const ieco::MappedCone& seed_mapped,
                                         const PhyMapConeResynOptions& opts,
                                         ieco::MappedCone& mapped,
                                         PhyMapConeResynOutcome& diagnostics);

/// Shared transactional evaluation for both ABC and PhyMap. With shadow=true
/// even a feasible candidate is rolled back before returning.
PhyMapConeResynOutcome evaluateMappedCandidate(ieco::EcoSession& session,
                                               const abc_bridge::ExtractedCone& cone,
                                               const ieco::MappedCone& mapped,
                                               const PhyMapConeResynOptions& opts);

/// Evaluate the unchanged original cone under the exact same bundled local sizing pass
/// (always rolled back). Used for symmetric post-sizing comparison of sized(R) vs sized(O).
PhyMapConeResynOutcome evaluateOriginalConeWithLocalSizing(ieco::EcoSession& session,
                                                           const abc_bridge::ExtractedCone& cone,
                                                           const PhyMapConeResynOptions& opts);

/// Remap a single ExtractedCone with PhyMap-NLDM, splice transactionally, verify SAT CEC
/// and OpenSTA guardrails, and commit or roll back cleanly.
PhyMapConeResynOutcome resynthesizeConeWithPhyMap(ieco::EcoSession& session,
                                                  const PhyMapLibrary& lib,
                                                  const abc_bridge::ExtractedCone& cone,
                                                  const PhyMapConeResynOptions& opts = {});

struct PhyMapResynOptions {
  PhyMapLibraryOptions lib_opts{};
  PhyMapConeResynOptions cone_opts{};
  uint32_t max_cones = 64;
  uint32_t max_cone_insts = 64;
  uint32_t max_fanin_hops = 6;
  uint32_t max_pi_count = 48;
  bool protect_hfn_repeaters = true;
  /// Only seed cones from endpoints/gates with negative slack (or top worst slack).
  float seed_slack_margin_ps = 20.0f;
};

struct PhyMapResynSummary {
  bool ok = false;
  uint32_t cones_tried = 0;
  uint32_t cones_accepted = 0;
  uint32_t cones_cec_passed = 0;
  uint32_t cones_passed_guards = 0;
  bool hit_limit = false;
  std::map<std::string, uint32_t> rejection_counts;
  uint32_t total_orig_gates = 0;
  uint32_t total_mapped_gates = 0;
  double total_area_delta_um2 = 0.0;
  double utilization_before = 0.0;
  double utilization_after = 0.0;
  float sta_wns_before_ps = 0.0f;
  float sta_wns_after_ps = 0.0f;
  double elapsed_ms = 0.0;
  std::string error;
};

/// Run PhyMap-NLDM across top critical convex combinational cones in `session`.
PhyMapResynSummary runPhyMapResyn(ieco::EcoSession& session, const PhyMapResynOptions& opts = {});

}  // namespace ecc_placeopt::phymap
