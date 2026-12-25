// SPDX-License-Identifier: Apache-2.0
// Native Spatial High-Fanout Net (HFN) Repeater Tree Synthesizer (PR #600
// midplace-hfn / postcts-hfn parity on pure ieco::DesignView + TimingView):
//   - Technology-agnostic physics-calibrated trunk/leaf buffer selection
//   - Recursive spatial median-split KD-tree clustering bounded by fanout & HPWL
//   - Proactive Critical-Sink Isolation (keeps skewed tight-slack sinks shallow
//     at 0-stage direct tap or 1-stage express lane behind a stepped small-Cin
//     bulk isolation shield, verified by exact STA/DRV checks)
//   - Cascade-HFN priority bypass (keeps downstream HFN drivers shallow)
//   - Weak-driver root trunk shielding (e.g. DFFQX0P5 driving wide buses)
#pragma once

#include <cstdint>
#include <string>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ieco/eco_session.hpp"

namespace ecc_placeopt::opt {

struct SpatialHfnOptions {
  bool postcts_timing_aware = false;
  bool compact_area_mode = false;              // dense (>=80%) chips: cap trunk/leaf area tightly
  bool enable_two_tier_area_hfn = false;       // Tier-2 compact repeaters on non-critical/unconstrained nets + area-only DP swaps
  bool allow_inverter_tree = true;             // prefer even-depth (2/4-stage) INV trees when smaller/faster
  bool enable_critical_sink_isolation = true;  // isolate skewed tight-slack sinks behind stepped bulk shield
  uint32_t crit_bypass_max_sinks = 8;          // max isolated critical sinks per HFN net
  uint32_t crit_direct_max_sinks = 4;          // max critical sinks eligible for 0-stage direct root tap
  uint32_t hfn_fanout_threshold = 32;          // midplace default 32
  uint32_t min_drv_sinks = 8;                  // multi-sink electrical DRV nets (>=8 sinks) enter HFN
  bool enable_drv_net_entry = true;            // admit severe-DRV medium-fanout (8..32) nets after >32 cliffs
  uint32_t leaf_max_fanout = 18;               // midplace default 18
  uint32_t trunk_max_fanout = 12;              // midplace default 12
  uint32_t noncrit_leaf_max_fanout = 28;       // Tier-2 compact leaf fanout for non-critical nets
  uint32_t noncrit_trunk_max_fanout = 16;      // Tier-2 compact trunk fanout for non-critical nets
  uint32_t cascade_hfn_threshold = 24;
  double max_utilization = 0.88;
  uint32_t max_buffers = 0;                    // 0 => deterministic default (unlimited up to util cap)
  bool enable_congestion_aware_placement = true;  // nudge HFN buffers out of dense/congested bins
  double ultra_dense_util_threshold = 0.88;    // engage ultra-compact budgeting & critical-first ordering
  bool respect_dont_use = true;
  bool respect_dont_touch = true;
};

struct SpatialHfnResult {
  uint32_t nets_rebuilt = 0;
  uint32_t drv_nets_rebuilt = 0;
  uint32_t compact_nets_rebuilt = 0;
  uint32_t icg_upsized = 0;
  uint32_t buffers_inserted = 0;
  uint32_t anchors_nudged = 0;
  bool used_live_routing_congestion = false;
  bool ultra_dense_mode = false;
  uint32_t max_depth = 0;
  uint32_t nets_isolated = 0;
  uint32_t crit_sinks_direct = 0;
  uint32_t crit_sinks_express = 0;
  std::string leaf_master;
  std::string trunk_master;
  std::string compact_leaf_master;
  std::string compact_trunk_master;
  double util_before = 0.0;
  double util_after = 0.0;
};

SpatialHfnResult runSpatialHfnSynthesis(ieco::EcoSession& session,
                                        analysis::ParasiticEstimator& parasitics,
                                        const SpatialHfnOptions& opts = {});

struct NonSdcIcgShieldResult {
  uint32_t icg_nets_scanned = 0;
  uint32_t icg_shielded = 0;
  uint32_t icg_downsized = 0;
  uint32_t slew_vios_before = 0;
  uint32_t slew_vios_after = 0;
  double util_before = 0.0;
  double util_after = 0.0;
  std::string shield_master;
};

/// Post-ConeOpt / pre-final-legalize electrical shield for overloaded non-SDC generated-clock
/// ICG nets (e.g. heavily loaded ICG nets violating max_transition): runs AFTER inflation-window
/// and ConeOpt so it never starves whitespace, downsizes the ICG back to light-load drive
/// when safe, and inserts 1 minimum-area NLDM-slew-clearing buffer at the load centroid.
NonSdcIcgShieldResult runNonSdcIcgSlewShield(ieco::EcoSession& session,
                                             analysis::ParasiticEstimator& parasitics,
                                             double max_utilization = 0.96,
                                             bool respect_dont_use = true,
                                             bool respect_dont_touch = true);

}  // namespace ecc_placeopt::opt
