#pragma once

/// @file buffering_filter.h
/// @brief Port of dreamplace/flows/discrete/buffering_filter.py and
///   ops/buffer_insertion/incremental_candidate_refresh.py:
///   IncrementalBufferingGate, 2n-subnet local FLUTE IncrementalCandidateSession,
///   and 3-round gated candidate buffering loop.

#include <ecc_placeopt/flows/candidate_buffering.h>
#include <ecc_placeopt/flows/discrete/sizing_filter.h>
#include <ecc_placeopt/ops/buffer_insertion/buffer_state.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_scheduler.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_set.h>
#include <ecc_placeopt/ops/discrete_gradient_topk/runtime_cells.h>
#include <ecc_placeopt/params.h>
#include "incremental_sizing_engine.h"

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace ecc_placeopt {
class MacroPlaceDB;
struct PlaceDataCollection;
class PlaceObj;
}

namespace ecc_placeopt::flows {

struct AcceptedCandidateActionInfo {
  int64_t row_idx = -1;
  int64_t candidate_id = -1;
  int64_t orig_net_id = -1;
  int64_t drive_type_id = -1;
  int64_t spec_index = -1;
  int buf_node = -1;
  int p_in = -1;
  int p_out = -1;
  int v_in = -1;
  int v_out = -1;
  int active_net = -1;
  int new_net = -1;
  int target_cell_id = -1;
  double x_dbu = 0.0;
  double y_dbu = 0.0;
};

struct FilteredCandidateTransition {
  ops::CandidateScheduleTransition transition;
  Params::Json report = Params::Json::object();
  std::vector<AcceptedCandidateActionInfo> accepted_infos;
  std::vector<int> dirty_nets;
};

/// Compute initial [num_candidates, num_drives] allowed mask from library target_load limits.
torch::Tensor compute_candidate_drive_type_allowed(
    const ops::CandidateSet& candidates, const ops::BufferDriveLibrary& drive_library);

/// Window-scoped C++ incremental-STA filter for discrete candidate buffering.
class IncrementalBufferingGate {
 public:
  IncrementalBufferingGate(
      PlaceObj& model, const MacroPlaceDB& placedb, PlaceDataCollection& data,
      const PlaceOptConfig& cfg, const torch::Tensor& pos,
      const ops::SizingWindowGeometry* geometry, double capacity,
      IncrementalSizingCache* owner_cache = nullptr);

  std::optional<std::string> check_available(int64_t preexisting_virtual_count = 0);

  torch::Tensor allowed_typed_actions(const ops::BufferState& state,
                                      const torch::Tensor& base_allowed = {}) const;

  FilteredCandidateTransition filter_candidate_transition(
      const ops::CandidateSet& candidates, const ops::BufferState& state,
      const ops::BufferDriveLibrary& drive_library,
      const ops::CandidateScheduleTransition& transition,
      const std::vector<int64_t>& cpp_net_ids = {},
      const std::vector<int64_t>& cpp_parent_vertices = {},
      const std::vector<std::vector<int64_t>>& cpp_child_vertices = {},
      std::optional<double> capacity_override = std::nullopt);

  std::vector<dreamplace::IncrementalSizingEngine::RebuiltSubnetTree> refresh_dirty_subnets(
      const std::vector<int>& dirty_nets);

  void remap_rejection_masks(
      int64_t num_candidates, int64_t num_drives,
      const std::unordered_map<int64_t, int64_t>& old_to_new_rows,
      const std::set<int64_t>& dirty_orig_nets,
      const std::vector<int64_t>& new_candidate_orig_nets);

  std::optional<double> last_area() const { return last_area_; }

 private:
  std::shared_ptr<dreamplace::IncrementalSizingEngine> ensure_engine(double& build_ms);
  dreamplace::IncrementalSizingEngine::EvalPolicy build_policy(std::optional<double> capacity_override) const;

  PlaceObj& model_;
  const MacroPlaceDB& placedb_;
  PlaceDataCollection& data_;
  const PlaceOptConfig& cfg_;
  torch::Tensor pos_;
  const ops::SizingWindowGeometry* geometry_ = nullptr;
  double capacity_ = 0.0;
  IncrementalSizingCache* owner_cache_ = nullptr;

  std::shared_ptr<dreamplace::IncrementalSizingEngine> engine_;
  bool static_check_done_ = false;
  std::optional<std::string> static_skip_reason_;
  torch::Tensor rejected_typed_actions_;
  std::optional<double> last_area_;
  mutable std::optional<dreamplace::IncrementalSizingEngine::EvalPolicy> cached_policy_;
};

/// Tracks split C++ sub-nets per original net across candidate buffering rounds,
/// refreshing only the 2n touched C++ sub-nets via local FLUTE.
class IncrementalCandidateSession {
 public:
  IncrementalCandidateSession(
      CandidateBufferRuntime& runtime, PlaceObj& model, const MacroPlaceDB& placedb,
      const PlaceOptConfig& cfg, IncrementalBufferingGate& gate, torch::Tensor drive_type_allowed);

  Params::Json refresh_round(
      const std::vector<AcceptedCandidateActionInfo>& accepted_infos,
      const std::vector<int>& dirty_nets);

  struct SchedulingGroups {
    torch::Tensor net_ids;
    torch::Tensor candidate_net_index;
  };
  /// Physical subnets compete independently; packed timing and commit records still use original nets.
  SchedulingGroups scheduling_groups() const;

  const torch::Tensor& drive_type_allowed() const { return drive_type_allowed_; }
  const std::vector<int64_t>& cpp_net_ids() const { return cpp_net_id_by_candidate_; }
  const std::vector<int64_t>& cpp_parent_vertices() const { return cpp_parent_vertex_by_candidate_; }
  const std::vector<std::vector<int64_t>>& cpp_child_vertices() const { return cpp_child_vertices_by_candidate_; }

 private:
  struct LockedBufferInfo {
    int64_t candidate_id = -1;
    int64_t drive_type_id = 0;
    int64_t p_in = -1;
    int64_t p_out = -1;
    int64_t downstream_subnet = -1;
    int64_t buf_node = -1;
    ops::BufferCandidate record;
  };

  struct DirtyNetPack {
    int64_t orig_net_id = -1;
    int64_t driver_pin_id = -1;
    double driver_arrival = 0.0;
    double driver_slew = 0.1;
    std::vector<int64_t> flat_topo_node_id;
    std::vector<int64_t> local_parent;
    std::vector<double> edge_r, edge_c, node_cap;
    std::vector<int64_t> sink_local_id, sink_pin_id;
    std::vector<ops::BufferCandidate> candidates;
    std::vector<int64_t> candidate_local_node;
    std::vector<int64_t> candidate_cpp_net_id, candidate_cpp_parent;
    std::vector<std::vector<int64_t>> candidate_cpp_children;
    std::vector<int64_t> locked_drive_type;  ///< -1 for inactive, >=0 for locked
    std::vector<std::vector<uint8_t>> allowed;
  };

  struct OrigNetLookupEntry {
    int64_t driver_pin_id = -1;
    double driver_arrival = 0.0;
    double driver_slew = 0.1;
  };

  DirtyNetPack build_dirty_net_pack(
      int64_t orig_net_id,
      const std::unordered_map<int64_t, OrigNetLookupEntry>& orig_net_lookup);

  CandidateBufferRuntime& runtime_;
  PlaceObj& model_;
  const MacroPlaceDB& placedb_;
  const PlaceOptConfig& cfg_;
  IncrementalBufferingGate& gate_;
  torch::Tensor drive_type_allowed_;
  int64_t max_per_segment_ = 3;
  double dbu_ = 1000.0;

  std::unordered_map<int64_t, double> orig_pin_cap_;
  std::unordered_map<int64_t, int64_t> cpp_to_orig_net_;
  std::unordered_map<int64_t, std::map<int64_t, dreamplace::IncrementalSizingEngine::RebuiltSubnetTree>> subnets_by_orig_;
  std::unordered_map<int64_t, std::vector<LockedBufferInfo>> locked_buffers_by_orig_;
  std::vector<int64_t> cpp_net_id_by_candidate_;
  std::vector<int64_t> cpp_parent_vertex_by_candidate_;
  std::vector<std::vector<int64_t>> cpp_child_vertices_by_candidate_;
  int64_t next_candidate_id_ = 0;
};

struct GatedCandidateRunResult {
  double initial_loss = 0.0;
  double final_loss = 0.0;
  int64_t scheduled = 0;
  int64_t accepted = 0;
  int64_t cumulative_count = 0;
  int64_t iterations = 0;
  int64_t best_round = 0;
  std::string terminal_reason;
  Params::Json incremental_commit;
  Params::Json incremental_commit_rounds = Params::Json::array();
  Params::Json initial_objective_terms = Params::Json::object();
  Params::Json final_objective_terms = Params::Json::object();
  std::vector<int64_t> accepted_net_ids;
};

struct RoundBudgetInfo {
  bool exhausted = false;
  double selection_fraction = 0.001;
  std::optional<double> round_capacity;
  double min_buffer_area = 0.0;
};

using RoundBudgetFn = std::function<RoundBudgetInfo(
    int64_t round_idx, int64_t total_rounds, std::optional<double> current_area,
    int64_t scheduling_net_count)>;

/// Run up to max_rounds of candidate buffering gated by IncrementalBufferingGate
/// and 2n-subnet local FLUTE refreshes between rounds.
GatedCandidateRunResult run_gated_candidate_buffering_loop(
    CandidateBufferRuntime& runtime, PlaceObj& model, const MacroPlaceDB& placedb,
    const PlaceOptConfig& cfg, const torch::Tensor& pos,
    const ops::SizingWindowGeometry* geometry, double capacity,
    int64_t max_rounds, double selection_fraction,
    IncrementalSizingCache* owner_cache = nullptr,
    RoundBudgetFn round_budget_fn = nullptr,
    int64_t max_tier_attempts = 4);

}  // namespace ecc_placeopt::flows
