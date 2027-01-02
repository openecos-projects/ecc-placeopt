// SPDX-License-Identifier: MIT
// Unified single-process Pre-Placement + Midplace (ABC Resyn + HFN + GOBI +
// PhysicalFieldPort) + Legalize + Post-Placement ConeOpt & AreaRecovery flow.
#pragma once

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/flows/unified_flow_types.hpp"
#include "ecc_placeopt/opt/resyn/phase2_resyn.hpp"
#include "ieco/eco_session.hpp"

namespace ecc_placeopt::flows {

struct PreCtsUtilizationReserve {
  uint32_t seq_sinks = 0;
  uint32_t icg_count = 0;
  double leaf_fanout = 32.0;
  double est_cts_buffers = 0.0;
  double avg_clk_buf_area_um2 = 0.0;
  double placeable_area_um2 = 0.0;
  double raw_reserve_du = 0.0;
  double cts_reserve_du = 0.0;
  double growth_ceiling = 0.0;
};

/// Compute Liberty + topology-derived pre-CTS utilization reserve from summary stats.
/// Estimates est_cts_buffers = (seq_sinks / clamp(leaf_fanout, 24, 48)) * 1.3 + 1.5 * icg_count,
/// clamps reserve to [0.005, 0.055] when seq_sinks > 0 || icg_count > 0, and sets
/// growth_ceiling = max(0.0, max_utilization - cts_reserve_du - 0.01).
PreCtsUtilizationReserve computePreCtsUtilizationReserveFromStats(
    uint32_t seq_sinks, double avg_clk_buf_area_um2, double placeable_area_um2,
    double max_utilization, uint32_t icg_count = 0, double leaf_fanout = 32.0);

/// Compute live clock-sink-proportional pre-CTS utilization reserve directly from
/// DesignView + TimingView (zero hardcoded cell names or PDK assumptions).
PreCtsUtilizationReserve computePreCtsUtilizationReserve(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    double max_utilization);

/// Compute continuous Phase-2 cone scope from active failing-cone frontier size
/// (`selected_insts`) and live CTS-reserved pre-CTS utilization headroom
/// (`phase2_max_util - cur_util`), eliminating fixed utilization step cliffs.
/// When `total_insts > 100k`, smoothly tapers the upper cap from 128 down to 24
/// inversely with netlist size so very large designs stay within bounded STA cost.
/// Returns 0 when `selected_insts == 0`, otherwise continuously clamped to [16, cap].
uint32_t computePhase2FrontierConeScope(size_t selected_insts,
                                        double cur_util,
                                        double phase2_max_util,
                                        size_t total_insts = 0u);

struct PlaceOptUnifiedResult {
  bool ok = false;
  bool stopped_early = false;
  uint32_t removed_buffers = 0;
  uint32_t preplace_drv_buffers = 0;
  uint32_t abc_cones_committed = 0;
  uint32_t hfn_trees_committed = 0;
  uint32_t gobi_plans_committed = 0;
  uint32_t cone_opt_commits = 0;
  uint32_t area_recovery_edits = 0;
  bool placement_legal = false;
};

PlaceOptUnifiedResult runPlaceOptUnified(ieco::EcoSession& session,
                                         analysis::ParasiticEstimator& parasitics,
                                         analysis::TechDesignScale& scale,
                                         analysis::PhysicalFieldPort& field_port,
                                         const UnifiedFlowConfig& cfg,
                                         UnifiedFlowTelemetry& telemetry);

/// Preserve SpatialHFN across temporary RD, mapping and candidate evaluation.
/// Run right after Coarse GP #1, followed by Coarse GP #2 -> real Midplace (HFN+RD+Sens) -> Fine GP.
bool runPhysicalLensLowStackResyn(ieco::EcoSession& session, const UnifiedFlowConfig& cfg,
                                  const opt::Phase2Options& phase2 = {});

}  // namespace ecc_placeopt::flows
