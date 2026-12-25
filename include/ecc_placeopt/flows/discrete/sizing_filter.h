#pragma once

/// @file sizing_filter.h
/// @brief flows/discrete/sizing_filter.py: Sequential C++ incremental-STA gate
/// for gradient-ranked discrete sizing and shared incremental STA helpers.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/ops/discrete_gradient_topk/action_tables.h>
#include <ecc_placeopt/ops/discrete_gradient_topk/runtime_cells.h>
#include <ecc_placeopt/params.h>
#include <ecc_placeopt/tensor_identity.h>
#include "incremental_sizing_engine.h"

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace dreamplace {
class IncrementalSizingEngine;
}

namespace ecc_placeopt {
class MacroPlaceDB;
struct PlaceDataCollection;
class PlaceObj;
}

namespace ecc_placeopt::flows {

class DiscreteTimingOwner;

/// Runtime key & engine cache shared across sizing rounds in a window/phase.
struct IncrementalSizingCache {
  struct Key {
    std::string rc_mode;
    std::string rc_sha_input;
    std::string rc_sha_geom;
    uint64_t gr_session_epoch = 0;
    int64_t topo_generation = 0;
    TensorIdentity pin_fa_id;
    int64_t num_vertices = 0;
    int64_t num_pins = 0;
    int64_t num_nets = 0;
    std::string aggregation_mode;
    double aggregation_tau_ps = 2.0;
    std::string metric_scope;
    int64_t critical_path_topology_epoch = 0;

    bool operator==(const Key& o) const {
      return rc_mode == o.rc_mode && rc_sha_input == o.rc_sha_input && rc_sha_geom == o.rc_sha_geom
             && gr_session_epoch == o.gr_session_epoch && topo_generation == o.topo_generation
             && pin_fa_id == o.pin_fa_id
             && num_vertices == o.num_vertices && num_pins == o.num_pins && num_nets == o.num_nets
             && aggregation_mode == o.aggregation_mode && aggregation_tau_ps == o.aggregation_tau_ps
             && metric_scope == o.metric_scope && critical_path_topology_epoch == o.critical_path_topology_epoch;
    }
  };

  bool valid = false;
  Key key;
  TensorIdentity last_pos_id;
  TensorIdentity last_pin_ox_id;
  TensorIdentity last_pin_oy_id;
  std::shared_ptr<dreamplace::IncrementalSizingEngine> engine;
};

/// Check runtime prerequisites shared by incremental sizing and buffering gates.
/// Returns std::nullopt when incremental STA gating is eligible.
std::optional<std::string> common_incremental_sta_skip_reason(const PlaceOptConfig& cfg, const PlaceObj& model);

/// Build a sequential C++ incremental sizing engine for the owner's current state,
/// reusing the cached engine when RC topology and timing epoch are unchanged.
std::shared_ptr<dreamplace::IncrementalSizingEngine> acquire_incremental_sizing_engine(
    DiscreteTimingOwner& owner, PlaceObj& model, const torch::Tensor& pos,
    bool& cache_hit, double& build_ms, double& sync_ms);

/// Build a fresh sequential C++ incremental sizing engine directly from model/placedb/data/cfg.
std::shared_ptr<dreamplace::IncrementalSizingEngine> build_fresh_incremental_sizing_engine(
    PlaceObj& model, const MacroPlaceDB& placedb, PlaceDataCollection& data,
    const PlaceOptConfig& cfg, const torch::Tensor& pos);

/// Build EvalPolicy for IncrementalSizingEngine matching PlaceObj::timing_loss & area cap.
void fill_sizing_eval_policy_for_model(
    PlaceObj& model, const MacroPlaceDB& placedb, PlaceDataCollection& data,
    const PlaceOptConfig& cfg, const ops::SizingWindowGeometry* geometry,
    double capacity, int num_pins, int num_cells,
    dreamplace::IncrementalSizingEngine::EvalPolicy& policy);

void fill_sizing_eval_policy(DiscreteTimingOwner& owner, PlaceObj& model,
                             const ops::SizingWindowGeometry* geometry, double capacity,
                             int num_pins, int num_cells,
                             dreamplace::IncrementalSizingEngine::EvalPolicy& policy);

/// Evaluate gradient-ranked sizing candidates one-by-one via C++ incremental STA.
void filter_sizing_candidates_incrementally(
    DiscreteTimingOwner& owner, PlaceObj& model, const torch::Tensor& pos,
    const ops::SizingWindowGeometry* geometry, double capacity,
    const torch::Tensor& base_size, const torch::Tensor& base_vt,
    ops::QuadActionUpdate& update,
    const std::string& size_parameterization = "real_size");

/// Per-window incremental STA filter with unchanged-state candidate advancement.
class IncrementalSizingGate {
 public:
  IncrementalSizingGate(DiscreteTimingOwner& owner, PlaceObj& model,
                        const ops::SizingWindowGeometry* geometry, double capacity);

  torch::Tensor mask_valid_actions(const torch::Tensor& selection_valid) const;
  torch::Tensor mask_blocked_instances(const torch::Tensor& blocked) const;

  void filter_round(const torch::Tensor& pos, const torch::Tensor& base_size, const torch::Tensor& base_vt,
                    ops::QuadActionUpdate& update, const std::string& size_parameterization = "real_size");

  bool last_round_added_rejections() const { return last_round_added_rejections_; }
  int64_t last_round_newly_masked_actions() const { return last_round_newly_masked_actions_; }
  int64_t total_masked_actions() const;

  std::vector<dreamplace::IncrementalSizingEngine::SingleProbeResult> probe_single_candidates(
      const torch::Tensor& pos, const std::vector<int>& inst_ids, const std::vector<int>& target_cell_ids);

  std::optional<dreamplace::IncrementalSizingEngine::PolicyMetrics> evaluate_hard_metrics(
      const torch::Tensor& pos);

 private:
  DiscreteTimingOwner& owner_;
  PlaceObj& model_;
  const ops::SizingWindowGeometry* geometry_ = nullptr;
  double capacity_ = 0.0;
  torch::Tensor rejected_actions_;
  torch::Tensor rejected_area_actions_;
  torch::Tensor rejected_instances_;
  bool last_round_added_rejections_ = false;
  int64_t last_round_newly_masked_actions_ = 0;
  std::optional<dreamplace::IncrementalSizingEngine::EvalPolicy> cached_policy_;
};

}  // namespace ecc_placeopt::flows
