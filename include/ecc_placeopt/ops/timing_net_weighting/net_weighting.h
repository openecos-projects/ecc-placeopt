#pragma once

#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/params.h>

#include <torch/torch.h>

#include <limits>

namespace ecc_placeopt::ops {

struct PinPairBatch {
  torch::Tensor pair_keys, pair_weights;
  int64_t raw_pair_count, unique_pair_count, updated_pair_count, clamped_pair_count;
  double aggregation_runtime_ms;
};

PinPairBatch accumulate_pin2pin_pairs(torch::Tensor path_offsets, torch::Tensor path_pins, torch::Tensor endpoint_slacks,
    torch::Tensor path_valid, torch::Tensor pin2node_map, torch::Tensor existing_pair_keys, torch::Tensor existing_pair_weights,
    double wns, double min_weight, double max_weight, double accumulate_weight);
void apply_adams(torch::Tensor net_weights, torch::Tensor net_criticality, torch::Tensor degree_map, int64_t ignore_net_degree,
    torch::Tensor pin2net_map, const std::vector<std::vector<int64_t>>& paths, double max_net_weight);
void apply_lilith(torch::Tensor net_weights, torch::Tensor net_criticality, torch::Tensor degree_map, int64_t ignore_net_degree,
    torch::Tensor flat_netpin, torch::Tensor netpin_start, torch::Tensor pin_slack, double wns, double decay, double max_net_weight);

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

/// Native owning replacement for placedb's packed pair tensors, length and
/// CPU dictionary. Keys have the same sorted order as the original aggregator.
struct PinPairWeights {
  torch::Tensor pair_keys = torch::empty({0, 2}, torch::kLong);
  torch::Tensor pair_weights = torch::empty({0}, torch::kFloat64);
  int64_t length = 0;
  Params::Json last_native_summary = Params::Json::object();
  Params::Json clear();
};

bool pin2pin_pair_accumulation_reset_due(int64_t next_update_count);

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt { class MacroPlaceDB; struct PlaceDataCollection; }
namespace ecc_placeopt::ops {

struct Pin2PinConfig {
  double min_weight = 0., max_weight = std::numeric_limits<double>::infinity(), accumulate = 0.;
};
torch::Tensor select_worst_endpoints(const torch::Tensor& slack, const torch::Tensor& endpoints, int64_t count);

Params::Json apply_pin2pin_native(PinPairWeights& state, TimingPropagation& timing, const torch::Tensor& pin2node,
    const torch::Tensor& preallocated_pairs, const torch::Tensor& preallocated_weights,
    std::optional<double> wns, int64_t nendpoints, const Pin2PinConfig& config);
Params::Json update_net_weights_from_tp(const std::string& scheme, MacroPlaceDB& placedb, PlaceDataCollection& data,
    TimingPropagation& timing, double momentum_decay, double max_net_weight, int64_t ignore_net_degree,
    int64_t npaths, double wns);

}  // namespace ecc_placeopt::ops
