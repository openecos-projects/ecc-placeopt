// SPDX-License-Identifier: Apache-2.0
// Multi-net GOBI (Global Buffering Optimizer) over iECO + BufferedNet,
// dispatching to GPU gobiCudaSolve (--fmad=false) when CUDA is available and
// falling back automatically to CPU Van Ginneken forest solver.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ieco/design_view.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/routing_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

struct GobiOptions {
  bool prefer_cuda = true;
  bool use_gr_routes = true;
  uint32_t max_nets = 64;
  uint32_t max_repeaters_in_lib = 6;
  uint32_t max_commits = 32;
  float slack_cutoff_s = 0.0f;
  float min_gain_s = 1e-13f;
  bool include_electrically_overloaded = true;
};

struct GobiSolutions {
  std::vector<ieco::BufferTreePlan> plans;
  uint32_t nets_collected = 0;
  std::string backend_used = "cpu";
  std::string cuda_fallback;
};

struct GobiRunResult {
  uint32_t nets_collected = 0;
  uint32_t plans_generated = 0;
  uint32_t plans_committed = 0;
  uint32_t buffers_inserted = 0;
  std::string backend_used = "cpu";
  float wns_before_s = 0.0f;
  float wns_after_s = 0.0f;
  float tns_before_s = 0.0f;
  float tns_after_s = 0.0f;
};

/// Solve multi-net buffering forest via GOBI CUDA (or CPU VG fallback).
/// Does NOT mutate DesignView; returns candidate BufferTreePlans.
GobiSolutions solveGobiForest(
    std::span<const ieco::NetId> nets, const ieco::DesignView& design,
    const ieco::TimingView& timing, const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    const ieco::RoutingView* routing = nullptr, const GobiOptions& opts = {});

/// Select critical & electrically overloaded nets, generate GOBI buffering plans,
/// and commit timing-improving legal plans inside LocalConeEvaluator::TrialScope.
GobiRunResult runGobiBuffering(analysis::LocalConeEvaluator& eval,
                               const analysis::TechDesignScale& scale,
                               const CellCandidates& candidates,
                               const GobiOptions& opts = {});

}  // namespace ecc_placeopt::opt
