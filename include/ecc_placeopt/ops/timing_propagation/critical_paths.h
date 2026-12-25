#pragma once

/// @file critical_paths.h
/// @brief Critical path extraction and endpoint pruning types.

/// The original path/traversal implementation is already native C++. Build
/// its computation unit directly and keep the Python registration unit out.

#include <ecc_placeopt/params.h>

#include "timing_propagation/src/timing_propagation_paths.h"

#include <torch/torch.h>

#include <map>
#include <set>

namespace ecc_placeopt::ops {
using dreamplace::CriticalPathBatch;
using dreamplace::EndpointIncidenceResult;
using dreamplace::TraversalPruningRefreshResult;
using dreamplace::SetupCriticalPathExtractor;
using dreamplace::CriticalEndpointTraversalPruner;

/// Physical path fields are common to both graph contracts. State/check-row
/// identities and per-step timing are present for sparse paths only.
struct TimingPathBatch : CriticalPathBatch {
  torch::Tensor path_state_ids, endpoint_state_ids, endpoint_check_rows, path_arrivals, path_delays;
};
using SparsePathBatch = TimingPathBatch;
}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

/// critical_endpoint_pruning.py: deterministic selection history. Traversal
/// and the objective mask consume this state at their existing owner boundary.
class DynamicCriticalEndpointSelector {
 public:
  explicit DynamicCriticalEndpointSelector(int64_t top_k = 256, double slack_window_ps = 100.,
      int64_t refresh_interval = 10, int64_t hysteresis_interval = 3, int64_t full_refresh_interval = 50);
  bool should_refresh(int64_t iteration) const;
  std::pair<std::set<int64_t>, Params::Json> refresh(int64_t iteration,
      const std::vector<int64_t>& endpoint_ids, const std::vector<double>& endpoint_slack_ps);
  std::pair<std::set<int64_t>, Params::Json> refresh(int64_t iteration,
      const torch::Tensor& endpoint_ids, const torch::Tensor& endpoint_slack_ps);

  int64_t top_k, refresh_interval, hysteresis_interval, full_refresh_interval;
  double slack_window_ps;
  std::set<int64_t> active_endpoint_ids;
  std::map<int64_t, int64_t> last_selected_iteration;
  Params::Json last_stats = Params::Json::object();
};

}  // namespace ecc_placeopt::ops
