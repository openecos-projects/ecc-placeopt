#pragma once

#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/place_obj.h>

namespace ecc_placeopt::flows {

struct NetWeightUpdate {
  int64_t iteration, npaths;
  ops::TimingMetrics timing;
  double update_ms;
  LegacyNetWeightGateStatus gate_status;
  std::optional<double> pin2pin_objective;
  std::optional<std::string> pin2pin_path_pair_backend, pin2pin_attraction_backend;
  std::string update_reason;
  bool pin2pin_pair_reset_before_update;
};

struct TimingNetWeightingContext {
  const PlaceOptConfig& cfg;
  MacroPlaceDB& placedb;
  PlaceObj& model;
  const torch::Tensor& pos;
  PlaceDataCollection& data_collections;
  PlaceOpCollection& op_collections;
  int64_t iteration;
  LegacyNetWeightGateStatus gate_status;
  std::string update_reason;
  bool force_clear_accumulation, profile_enabled;
  std::function<void(const torch::Tensor&)> prepare_timing_topology;
  std::function<void(const ops::TimingMetrics&)> record_timing_metrics;
  std::function<void(int64_t, const std::string&)> clear_pair_accumulation;
  std::function<bool(int64_t)> maybe_reset_pair_accumulation;
  std::function<Params::Json(const NetWeightUpdate&)> record_update;
  std::function<void(const Params::Json&)> write_artifact;
  std::function<int64_t()> endpoint_budget, next_update_count;
};

struct TimingNetWeightingResult {
  Params::Json payload;
  ops::TimingMetrics timing;
};

TimingNetWeightingResult rebuild_pin2pin_pair_weights(const TimingNetWeightingContext& context);
std::optional<ops::TimingMetrics> update_legacy_weights(const TimingNetWeightingContext& context);
Params::Json clear_pin2pin_pair_accumulation(MacroPlaceDB& placedb, LegacyNetWeightGateSummary& gate_summary,
    int64_t next_update_count, const std::string& reason);
bool maybe_reset_pin2pin_pair_accumulation(MacroPlaceDB& placedb, LegacyNetWeightGateSummary& gate_summary,
    int64_t next_update_count);

struct TimingGradientProjectionContext {
  const PlaceOptConfig& cfg;
  MacroPlaceDB& placedb;
  PlaceObj& model;
  const torch::Tensor& pos;
  PlaceDataCollection& data_collections;
  PlaceOpCollection& op_collections;
  int64_t iteration;
  Params::Json gate_status;
  std::string timing_carrier;
  std::function<void(const ops::TimingMetrics&)> record_timing_metrics;
  std::function<void(const Params::Json&)> write_artifact;
  bool topology_prepared = false;
};

struct TimingGradientProjectionResult {
  Params::Json payload;
  bool projected;
};

TimingGradientProjectionResult project_timing_gradient_to_net_weights(const TimingGradientProjectionContext& context);

struct LegacyWeightReportContext {
  int64_t update_count;
  LegacyNetWeightGateSummary& gate_summary;
  std::function<void(const PlaceOptConfig&, const Params::Json&)> write_artifact;
};

Params::Json record_legacy_net_weight_update(const LegacyWeightReportContext& context, const PlaceOptConfig& cfg,
    const MacroPlaceDB& placedb, const NetWeightUpdate& update);

}  // namespace ecc_placeopt::flows
