// SPDX-License-Identifier: Apache-2.0
// Path-Based Buffer Insertion (PBBI, DAC 2005 Sze et al. Section 4.2)
// natively built over ieco::DesignView + ieco::TimingView + BufferedNet.
#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ieco/design_view.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/routing_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt::pbbi {

enum class NodeKind : uint8_t { kSink, kWire, kJunction, kGate };

constexpr double kInf = std::numeric_limits<double>::infinity();

struct Node {
  NodeKind kind = NodeKind::kSink;
  int left = -1;
  int right = -1;
  double cap_f = 0.0;
  double resistance_ohm = 0.0;
  double intrinsic_s = 0.0;
  double required_s = 0.0;
  double slew_limit_s = kInf;
  double max_cap_f = kInf;
  bool can_buffer = true;
  uint32_t net_idx = 0;
  ieco::PinId terminal = ieco::kInvalidId;
  ieco::PointDbu location{};
};

struct Buffer {
  ieco::MasterId master = ieco::kInvalidId;
  double cap_f = 0.0;
  double resistance_ohm = 0.0;
  double intrinsic_s = 0.0;
  double max_cap_f = kInf;
};

struct Tree {
  std::vector<Node> nodes;
  std::vector<ieco::NetId> nets;
  double driver_resistance_ohm = 0.0;
  double driver_slew_s = 0.0;
};

struct Choice {
  double cap_f = 0.0;
  double required_s = 0.0;
  double slew_budget_s = kInf;
  uint32_t cost = 0;
  uint32_t fanout = 0;
  int left = -1;
  int right = -1;
  int buffer = -1;
};

struct Options {
  uint32_t max_paths = 12;
  uint32_t max_frontier = 64;
  uint32_t max_buffers_per_path = 12;
  uint32_t max_fanout = 24;
  bool use_gr_routes = true;
};

struct Solution {
  std::vector<std::vector<Choice>> frontiers;
  int selected = -1;
  double score = -kInf;
  uint32_t truncated = 0;
};

struct Proposal {
  std::vector<ieco::BufferTreePlan> plans;
  uint32_t nets = 0;
  double predicted_gain_s = 0.0;
};

struct Proposals {
  std::vector<Proposal> paths;
  uint32_t sampled = 0;
  uint32_t truncated = 0;
};

double adjustedRequired(double required_s, double endpoint_required_s,
                        double endpoint_arrival_s, double root_arrival_s);

Solution solve(const Tree& tree, std::span<const Buffer> buffers, double target_arrival_s,
               const Options& opts = {});

std::vector<ieco::BufferTreePlan> decode(const Tree& tree, std::span<const Buffer> buffers,
                                         const Solution& solution);

Proposals generateProposals(const ieco::DesignView& design, const ieco::TimingView& timing,
                            const analysis::ParasiticEstimator& parasitics,
                            const analysis::TechDesignScale& scale,
                            const CellCandidates& candidates,
                            const ieco::RoutingView* routing = nullptr,
                            const Options& opts = {});

}  // namespace ecc_placeopt::opt::pbbi
