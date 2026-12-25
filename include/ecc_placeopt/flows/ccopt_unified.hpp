// SPDX-License-Identifier: Apache-2.0
// Unified single-process CCOPT flow:
//   Thin iCTS invocation (Exclusive Writer Protocol) -> setPropagatedClock(true)
//   -> Post-CTS RepairDesign -> ConeOpt -> Dual-Corner UsefulSkew
//   -> Multi-Tier RepairHold -> AreaRecovery -> Stage Checkpoints.
#pragma once

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/flows/unified_flow_types.hpp"
#include "ieco/eco_session.hpp"

namespace ecc_placeopt::flows {

struct CcoptUnifiedResult {
  bool ok = false;
  bool stopped_early = false;
  bool invoked_icts = false;
  uint32_t post_cts_drv_buffers = 0;
  uint32_t post_cts_setup_commits = 0;
  uint32_t useful_skew_ffs = 0;
  uint32_t hold_buffers_inserted = 0;
  uint32_t area_recovery_edits = 0;
};

CcoptUnifiedResult runCcoptUnified(ieco::EcoSession& session,
                                   analysis::ParasiticEstimator& parasitics,
                                   analysis::TechDesignScale& scale,
                                   analysis::PhysicalFieldPort& field_port,
                                   const UnifiedFlowConfig& cfg,
                                   UnifiedFlowTelemetry& telemetry);

}  // namespace ecc_placeopt::flows
