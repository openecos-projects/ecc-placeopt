#pragma once

/// @file timing_model.h
/// @brief Standalone timing model owner built directly on BasicPlace + PlaceObj
/// without constructing NonLinearPlace or running a zero-iteration GP loop.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/place_obj.h>

#include <memory>
#include <optional>

namespace ecc_placeopt {

/// Standalone timing model and STA evaluator over BasicPlace + PlaceObj.
class TimingModel : public BasicPlace {
 public:
  struct Options {
    std::optional<SurrogateMode> surrogate_override;
    bool refresh_topology = false;
    bool validate_sizing_execution = true;
  };

  TimingModel(const PlaceOptConfig& cfg, MacroPlaceDB& placedb);
  TimingModel(const PlaceOptConfig& cfg, MacroPlaceDB& placedb, Options options);

  flows::TimingTopology& refresh_topology(const MacroPlaceDB& placedb);
  ops::TimingMetrics evaluate(const MacroPlaceDB& placedb, bool refresh_topology_first = true);
  Params::Json evaluate_sta_record(const MacroPlaceDB& placedb);

  const PlaceOptConfig& effective_config() const { return config_; }

  std::unique_ptr<PlaceObj> model;
  std::optional<NonLinearPlace::LastTimingMetrics> last_timing_metrics;
  bool live_timing_topology_initialized = false;

 private:
  struct DelegatingTag {};
  TimingModel(PlaceOptConfig effective_cfg, Options options, MacroPlaceDB& placedb, DelegatingTag);
  PlaceOptConfig config_;
};

/// Refresh live timing topology on any initialized (BasicPlace, PlaceObj) state.
flows::TimingTopology& refresh_timing_topology_on_state(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                                        PlaceDataCollection& data, PlaceOpCollection& ops,
                                                        const torch::Tensor& pos, PlaceObj* model = nullptr);

/// STA-only evaluation on an existing PlaceObj, writing
/// <result_dir>/<design>_timing_stage_summary.json and returning its "sta" record.
Params::Json evaluate_sta_only_model(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                     PlaceDataCollection& data, PlaceOpCollection& ops, PlaceObj& model,
                                     const torch::Tensor& pos,
                                     std::optional<NonLinearPlace::LastTimingMetrics>* out_metrics = nullptr);

/// STA-only evaluation on any BasicPlace state using a fresh stage-0 PlaceObj.
Params::Json evaluate_sta_only_state(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                     PlaceDataCollection& data, PlaceOpCollection& ops,
                                     const torch::Tensor& pos,
                                     std::unique_ptr<PlaceObj>* out_model = nullptr,
                                     std::optional<NonLinearPlace::LastTimingMetrics>* out_metrics = nullptr);

}  // namespace ecc_placeopt
