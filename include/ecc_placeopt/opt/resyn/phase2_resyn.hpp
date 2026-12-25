// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string_view>

#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/resyn/lowstack_cone_resyn.hpp"

namespace ecc_placeopt::opt {

enum class Phase2Engine { kLegacy, kSkip, kAbc, kPhySyn };
Phase2Engine parsePhase2Engine(std::string_view name);

struct Phase2Options {
  Phase2Engine engine = Phase2Engine::kLegacy;  // no explicit engine: preserve existing CLI
  uint32_t max_cones = 0;                       // 0 processes the entire selected region
  bool shadow = false;  // Evaluate each window on the unchanged post-RD design.
};

struct Phase2Summary {
  uint64_t manifest = 0;
  uint32_t windows = 0;
  uint32_t waves = 0;
  uint32_t candidates = 0;
  uint32_t cec_passed = 0;
  uint32_t committed = 0;
  uint32_t missing_boundary = 0;
  uint32_t refreshed = 0;
  uint32_t eligible_windows = 0;
  uint32_t reclaimed_insts = 0;
  double reclaimed_area_um2 = 0.0;
  bool hit_limit = false;
  double utilization_before = 0;
  double utilization_after = 0;
};

/// Freeze the common window plan, refresh timing on the actual trial input after commits.
Phase2Summary runPhase2Resyn(ieco::EcoSession& session, analysis::ParasiticEstimator& parasitics,
                             const LowStackPhysicalLens& lens, const Phase2Options& options,
                             double max_utilization, bool respect_dont_use);

struct DynamicPhySynOptions {
  double max_utilization = 0.94;
  bool check_hold = false;
  float hold_margin_s = 0.0f;
  bool respect_dont_use = true;
  bool enable_abc_choices = true;
  bool enable_self_funding_reclaim = true;
  uint32_t max_waves = 0;            // 0 => convergence-driven (stop on dimensionless relative gain)
  uint32_t max_cones_per_wave = 0;   // 0 => full active WNS-critical slack envelope (no fixed cap)
  uint32_t max_fanin_hops = 4;
  uint32_t max_cone_insts = 28;
  uint32_t max_pi_count = 20;
  float slack_band_fraction = 0.08f;  // Tight WNS-binding frontier: clamped to realizable d_fo4 gain
  int32_t max_abacus_disp_rows = 16;
  double max_local_density = 0.96;
  const analysis::PhysicalFieldPort* field_port = nullptr;
};

/// Computes the tight WNS-binding slack envelope width (in seconds) anchored to realizable
/// single-cone physical improvement (~1.25..2.5*d_fo4), preventing near-closure designs and
/// deep-WNS flat-slack multipliers from admitting hundreds of non-binding cones.
double computeTightPhySynSlackBandS(double abs_wns_s, double d_fo4_s,
                                    float requested_band_frac = 0.08f);

/// Scale-invariant dimensionless relative-WNS/TNS convergence predicate for dynamic multi-gate
/// PhySyn waves: returns true once fractional improvement on BOTH WNS (< 1% or < 0.10*d_fo4 noise
/// floor) AND TNS (< 1.5% or < 0.10*d_fo4 noise floor) drops below the estimation noise floor.
bool isDynamicPhySynWaveLowGain(double d_wns_s, double d_tns_s, double abs_pre_wns_s,
                                double abs_pre_tns_s, double d_fo4_s);

/// Unified post-placement / post-CTS dynamic multi-gate ABC structural-choice (`dch`) +
/// PhyMap Boolean resynthesis with bundled symmetric local sizing, Abacus legalization,
/// live SAT CEC, dual-corner hold guard, and self-funding area reclaim.
Phase2Summary runDynamicMultiGatePhySyn(analysis::LocalConeEvaluator& eval,
                                        const analysis::TechDesignScale& scale,
                                        const CellCandidates& candidates,
                                        const DynamicPhySynOptions& opts = {});

}  // namespace ecc_placeopt::opt
