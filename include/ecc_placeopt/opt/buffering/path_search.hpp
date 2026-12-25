// SPDX-License-Identifier: Apache-2.0
// Critical-path candidate generation & empirical feedback scheduler
// (EndpointSlackProfile, GainCalibration, ExplorationFrontier, PathSearch)
// natively built over ieco::TimingView::findPathEnds + DelayPenaltyTable.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/candidates/delay_penalty.hpp"
#include "ieco/design_view.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/routing_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

class EndpointSlackProfile {
 public:
  void add(double slack_s);
  void finish();
  double gain(double delay_gain_s) const;
  size_t size() const { return slacks_.size(); }

 private:
  double negativeSum(double gain_s) const;
  std::vector<double> slacks_;
  std::vector<double> prefix_{0.0};
  double before_ = 0.0;
};

struct GainCalibration {
  double xx = 0.0;
  double xy = 0.0;
  double measured_sum = 0.0;
  uint32_t samples = 0;

  void observe(double predicted, double measured);
  double predict(double raw) const;
};

class ExplorationFrontier {
 public:
  struct Gains {
    double wns = 0.0;
    double tns = 0.0;
  };
  enum class Decision : uint8_t { kExplore, kAudit, kSuspend };

  Decision decide(Gains predicted, Gains floor) const;
  void observe(Gains predicted, Gains actual, bool rejected, bool audit);

 private:
  Gains error_{};
  std::vector<Gains> rejected_;
  bool audited_ = false;
};

struct PathCandidate {
  ieco::NetId net = ieco::kInvalidId;
  ieco::BufferTreePlan plan;
  ieco::MasterId chosen_driver_master = ieco::kInvalidId;
  float slack_s = 0.0f;
  float predicted_wns_gain_s = 0.0f;
  float predicted_tns_gain_s = 0.0f;
  double dap_penalty_s = 0.0;
};

struct PathSearchOptions {
  uint32_t max_paths = 32;
  uint32_t max_candidates = 48;
  bool use_dap = true;
  bool use_gr_routes = true;
  bool include_inverters = true;
  double dap_area_weight_ps_per_um2 = 0.65;
};

/// Generate ranked buffering + joint-driver-sizing candidates along critical
/// paths sampled from ieco::TimingView::findPathEnds().
std::vector<PathCandidate> generatePathCandidates(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    const DelayPenaltyTable* dap_table = nullptr,
    const ieco::RoutingView* routing = nullptr,
    const PathSearchOptions& opts = {});

}  // namespace ecc_placeopt::opt
