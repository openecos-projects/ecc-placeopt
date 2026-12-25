#pragma once

/// @file timing_placement.h
/// @brief flows/timing_topology.py and flows/timing_objective_policy.py.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/params.h>

#include <torch/torch.h>

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt {
struct PlaceDataCollection;
struct PlaceOpCollection;
class MacroPlaceDB;
namespace flows {

struct TimingTopology {
  std::string topology_source = "live_timing_topology", topology_update_kind;
  int64_t topology_generation = 0;
  bool topology_frozen = false;
  std::optional<int64_t> frozen_topology_generation;
  torch::Tensor net_flat_topo_sort, net_flat_topo_sort_start, pin_fa, flat_pin_to, flat_pin_from;
  torch::Tensor node_x, node_y, node_x_dbu, node_y_dbu;
  double dbu = 0.;
};

struct TimingTopologyContext {
  PlaceDataCollection& data_collections;
  PlaceOpCollection& op_collections;
  const MacroPlaceDB& placedb;
  const PlaceOptConfig& cfg;
  bool segment_direct_joint_enabled;
  std::function<void(const torch::Tensor&)> refresh_callback;
};

TimingTopology& publish_live_timing_topology(const TimingTopologyContext& context,
    const torch::Tensor& new_x, const torch::Tensor& new_y, const std::string& update_kind);
TimingTopology& refresh_live_timing_topology(const TimingTopologyContext& context, const torch::Tensor& pos);
int64_t freeze_live_timing_topology(const TimingTopologyContext& context, const torch::Tensor& pos);
void prepare_legacy_net_weight_timing_topology(const TimingTopologyContext& context, const torch::Tensor& pos);

struct TimingGateStatus {
  bool enabled = false, timing_objective_active = false, topology_refresh_due = false;
  int64_t iteration = 0, interval = 0;
  double threshold = 0.;
  std::optional<double> overflow;
  std::string reason = "not_evaluated";
  Params::Json to_json() const;
};

struct DiffTdpGateSummary {
  bool enabled = false;
  std::optional<std::string> carrier;
  std::optional<double> threshold;
  std::optional<int64_t> refresh_interval;
  int64_t open_count = 0;
  int64_t closed_count = 0;
  int64_t interval_skip_count = 0;
  int64_t warmup_skip_count = 0;
  int64_t invalid_overflow_count = 0;
  int64_t disabled_interval_count = 0;
  int64_t disabled_tdp_count = 0;
  int64_t net_weight_reset_count = 0;
  int64_t timing_active_step_count = 0;
  int64_t timing_inactive_step_count = 0;
  int64_t topology_refresh_count = 0;
  std::optional<int64_t> first_timing_active_iteration;
  std::optional<double> first_timing_active_overflow;
  std::optional<TimingGateStatus> last_gate_status;
  std::optional<int64_t> last_reset_iteration;
  std::optional<std::string> last_reset_reason;

  Params::Json to_json() const;
};

struct LegacyNetWeightGateStatus {
  bool enabled = false;
  bool update_due = false;
  int64_t iteration = 0;
  std::optional<double> overflow;
  double threshold = 0.;
  int64_t update_interval = 15;
  std::string reason = "disabled";

  Params::Json to_json() const;
};

struct LegacyNetWeightGateSummary {
  bool initialized = false;
  bool enabled = false;
  std::string scheme = "adams";
  double threshold = 0.;
  int64_t update_interval = 15;
  int64_t active_step_count = 0;
  int64_t closed_step_count = 0;
  int64_t update_count = 0;
  int64_t pin2pin_pair_reset_interval = 4;
  int64_t pin2pin_pair_reset_count = 0;
  std::vector<int64_t> pin2pin_pair_reset_update_counts;
  std::vector<std::string> pin2pin_pair_reset_reasons;
  std::optional<int64_t> last_pin2pin_pair_reset_before_update;
  std::optional<int64_t> first_active_iteration;
  std::optional<double> first_active_overflow;
  std::optional<int64_t> first_update_iteration;
  std::optional<double> first_update_overflow;
  std::optional<LegacyNetWeightGateStatus> last_gate_status;
  std::optional<int64_t> last_pair_count;
  std::optional<double> last_pin2pin_objective;
  std::optional<std::string> pin2pin_backend;
  std::optional<std::string> pin2pin_path_pair_backend;

  Params::Json to_json() const;
};

std::string timing_placement_carrier(const PlaceOptConfig& cfg);
bool diff_tdp_enabled(const PlaceOptConfig& cfg);
bool diff_tdp_uses_direct_loss(const PlaceOptConfig& cfg);
bool diff_tdp_uses_star_pin_pair(const PlaceOptConfig& cfg);
bool diff_tdp_uses_gradient_net_weight(const PlaceOptConfig& cfg);
bool diff_tdp_controls_direct_timing_objective(const PlaceOptConfig& cfg);
bool should_use_live_timing_loss(const PlaceOptConfig& cfg, const TimingGateStatus& step_status);
bool should_refresh_live_timing_before_objective(const PlaceOptConfig& cfg, const TimingGateStatus& step_status);
DiffTdpGateSummary new_diff_tdp_gate_summary(const PlaceOptConfig* cfg = nullptr);
void record_diff_tdp_gate_status(DiffTdpGateSummary& summary, const TimingGateStatus& status);
TimingGateStatus diff_tdp_gate_status(const PlaceOptConfig& cfg, int64_t iteration, const torch::Tensor& overflow,
    bool already_activated = false);
TimingGateStatus freeze_diff_tdp_step_status(const PlaceOptConfig& cfg, int64_t iteration, const torch::Tensor& overflow,
    const TimingGateStatus& previous_status, bool live_timing_topology_initialized, bool already_activated = false);

LegacyNetWeightGateSummary reset_legacy_net_weight_gate_summary(const PlaceOptConfig& cfg);
LegacyNetWeightGateStatus legacy_net_weight_gate_status(const PlaceOptConfig& cfg, int64_t iteration,
    const torch::Tensor& overflow, LegacyNetWeightGateSummary& summary, bool& gate_open);
double net_weighting_npaths_percent(const PlaceOptConfig& cfg);
int64_t net_weighting_npaths_budget(const PlaceOptConfig& cfg, int64_t num_nets);
int64_t net_weighting_nendpoints(const PlaceOptConfig& cfg, int64_t num_nets = 0);

}  // namespace flows
}  // namespace ecc_placeopt
