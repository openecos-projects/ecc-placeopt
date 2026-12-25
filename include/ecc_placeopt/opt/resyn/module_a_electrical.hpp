// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ecc_placeopt/opt/resyn/and_or_path_restructurer.hpp"

namespace ecc_placeopt::opt {

struct ElectricalPivot {
  ieco::DataPathArc arc;
  ieco::PinId endpoint = ieco::kInvalidId;
  ieco::MasterId buffer = ieco::kInvalidId;
  double slack_s = 0;
  double score_ps = 0;
  double weight = 0;
  double slope_ps_ff = 0;
  double load_penalty_ps = 0;
  double buffer_gain_ps = 0;
  double load_ff = 0;
};
using ElectricalPivots = std::unordered_map<ieco::InstId, ElectricalPivot>;

// Criticality decays relative to the worst endpoint. A shared gate is scored
// once for each distinct endpoint even when multiple paths use the same arc.
ElectricalPivots rankElectricalPivots(const ieco::DesignView& design,
                                      const ieco::TimingView& timing,
                                      const analysis::TechDesignScale& scale,
                                      const CellCandidates& candidates,
                                      const std::vector<AnalyzedSetupPath>& paths);

// Compare legal equivalent masters against the unchanged cell. All changes
// remain inside the caller's transaction and require its final STA/CEC checks.
bool sizeResynWindow(analysis::LocalConeEvaluator& eval,
                     analysis::LocalConeEvaluator::TrialScope& trial,
                     const CellCandidates& candidates, std::span<const ieco::InstId> created,
                     std::span<const ieco::NetId> affected, int64_t max_disp_dbu,
                     bool& failed_abacus);

// Attempt at most one commit on the current timing snapshot.
bool tryElectricalRepair(analysis::LocalConeEvaluator& eval, const analysis::TechDesignScale& scale,
                         const CellCandidates& candidates, const ElectricalPivots& pivots,
                         const AndOrRestructureOptions& opts, AndOrRestructureResult& result,
                         std::unordered_set<ieco::InstId>& tried, int64_t max_disp_dbu,
                         bool early_probe);

}  // namespace ecc_placeopt::opt
