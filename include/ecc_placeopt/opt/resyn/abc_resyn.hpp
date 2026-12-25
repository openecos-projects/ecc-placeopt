// SPDX-License-Identifier: Apache-2.0
// Native critical-path ABC Logic Resynthesis optimizer (AbcResyn) wrapping
// standalone ecc_abc_bridge (zero OpenROAD):
//   - Physical LEF Master area utilization gating (PR #600 fix)
//   - Delay-oriented `map -D` (never `-A`)
//   - Formal combinational equivalence check (Abc_NtkDarCec)
//   - LocalConeEvaluator transactional timing/DRV/hold verification + Abacus legalization
#pragma once

#include <cstdint>
#include <string>

#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"

namespace ecc_placeopt::opt {

struct AbcResynOptions {
  bool enabled = true;
  uint32_t max_paths = 20;
  uint32_t max_cones = 8;
  uint32_t max_fanin_hops = 3;
  uint32_t max_cone_insts = 24;
  uint32_t max_pi_count = 16;
  uint32_t max_stack_depth = 3;
  double max_area_ratio = 1.25;
  double max_utilization = 0.90;
  double max_util_delta = 0.08;
  double area_delay_weight = 1.5;
  double min_delay_gain_pct = 2.0;
  double target_delay_ps = 0.0;  // <= 0 => auto delay-optimal map (never -A)
  // Calibrated midplace resyn-diag thresholds for repeater-free logic depth
  // (after excluding BUF and midhfn/rd_buf repeaters from avg_stages): trigger on
  // deep logic-depth bottlenecks (depth/clk >= 34%) or heavy complex-gate delay (>= 30%)
  // while keeping shallow dense MUX4/simple-gate blocks clean.
  double diag_min_lvt_ratio = 0.72;
  double diag_max_wire_ratio = 0.18;
  double diag_min_complex_delay_ratio = 0.30;
  double diag_min_depth_clock_ratio = 0.34;
  bool fastest_vt_only = true;
  bool verify_cec = true;
  bool check_hold = true;
  float hold_margin_s = 0.0f;
  float min_gain_s = 0.0f;
  const analysis::PhysicalFieldPort* field_port = nullptr;
};

struct ResynDiagnostics {
  uint32_t analyzed_paths = 0;
  uint32_t violating_endpoints = 0;
  float wns_s = 0.0f;
  float tns_s = 0.0f;
  double avg_stages = 0.0;
  double complex_gate_ratio = 0.0;
  double complex_delay_ratio = 0.0;
  double wire_delay_ratio = 0.0;
  double lvt_ratio = 1.0;
  double depth_clock_ratio = 0.0;
  double util = 0.0;
  bool triggered = false;
  std::string reason;
};

struct AbcResynResult {
  ResynDiagnostics diagnostics;
  uint32_t cones_attempted = 0;
  uint32_t cones_committed = 0;
  uint32_t cec_passed = 0;
  uint32_t gates_before = 0;
  uint32_t gates_after = 0;
  double area_before_um2 = 0.0;
  double area_after_um2 = 0.0;
  float wns_before_s = 0.0f;
  float wns_after_s = 0.0f;
  double elapsed_ms = 0.0;
};

ResynDiagnostics diagnoseAbcResyn(const ieco::DesignView& design,
                                  const ieco::TimingView& timing,
                                  const AbcResynOptions& opts = {});

AbcResynResult runAbcResyn(analysis::LocalConeEvaluator& eval,
                           const analysis::TechDesignScale& scale,
                           const AbcResynOptions& opts = {});

/// Whole-cone PR #600 Pareto ABC logic resynthesis for midplace: extracts the
/// unified critical combinational cone across all violating endpoints, runs
/// deep AIG depth/SOP balancing + multi-point delay-area Pareto mapping with
/// fastest-VT filtering & formal CEC, and splices cleanly into DesignView.
AbcResynResult runWholeConeParetoResyn(ieco::EcoSession& session,
                                       analysis::ParasiticEstimator& parasitics,
                                       const analysis::TechDesignScale& scale,
                                       const AbcResynOptions& opts = {});

}  // namespace ecc_placeopt::opt
