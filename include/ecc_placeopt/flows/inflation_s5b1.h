#pragma once

/// @file inflation_s5b1.h
/// @brief flows/inflation_s5b1.py (InflationS5B1: fixed-center sizing
/// windows before each routability inflation) with
/// flows/timing_opt_schedule.py, flows/timing_phase_coefficients.py,
/// flows/discrete_timing_common.timing_sizing_coefficients,
/// routability/cooptimization_area.coordinate_area and the sizing-only part
/// of flows/committed_topology.finalize_discrete_window.
///
/// The lut_action owner (DiscreteTimingOwner) runs each window. Supported
/// segment/discrete Route-B buffering is owned by the native segment lane;
/// overflow milestones and unsupported buffering modes remain explicit guards.

#include <ecc_placeopt/flows/candidate_buffering.h>
#include <ecc_placeopt/flows/discrete_timing_owner.h>
#include <ecc_placeopt/flows/segment_count_buffering.h>
#include <ecc_placeopt/params.h>

#include <functional>
#include <memory>
#include <set>
#include <utility>

namespace ecc_placeopt {
class PlacementEngine;
}

namespace ecc_placeopt::flows {

/// TimingOptWindowSchedule (inflation mode)
struct TimingOptWindowSchedule {
  TimingOptWindowSchedule(const std::vector<double>& milestones, int64_t max_windows);
  /// inflation_event: one window per (stage, iteration) attempt, up to max_windows
  std::optional<Params::Json> inflation_event(int64_t iteration, int64_t stage);
  int64_t max_windows = 0, window_count = 0;
  std::set<std::pair<int64_t, int64_t>> attempts;
};

class InflationS5B1 {
 public:
  using RefreshTopology = std::function<void(const torch::Tensor& pos)>;
  /// invalidate_route_state: called after an accepted native sizing commit
  using InvalidateRouteState = std::function<void()>;
  InflationS5B1(PlaceOptConfig& cfg, MacroPlaceDB& placedb, PlaceDataCollection& data, PlaceOpCollection& ops,
                RefreshTopology refresh_topology, InvalidateRouteState invalidate_route_state);

  /// before_inflation: runs a window once per inflation attempt; returns the summary.
  std::optional<Params::Json> before_inflation(PlaceObj& model, const torch::Tensor& pos, int64_t iteration, int64_t stage);
  /// publish_geometry(model)
  AreaState publish_geometry(PlaceObj& model);
  /// Ordinary overflow uses the published physical + virtual movable area;
  /// initial-reference normalization remains owned by the placement loop.
  double movable_area_for_metrics() const;
  /// prepare_terminal_request: final virtual timing/area and projected buffer request.
  Params::Json prepare_terminal_request(PlaceObj& model, const torch::Tensor& pos, int64_t iteration);
  /// _sync_native_sizing: commit changed masters; invalidates the route state.
  Params::Json sync_native_sizing();
  /// Install the zero-count Route-B provider lease.  The S5B1 entry guard keeps
  /// this boundary out of the production window until scheduler/commit parity.
  void install_segment_count_provider(PlaceObj& model);
  /// Rebuild the live provider after a topology refresh and retain counts by
  /// frozen-net remapped identity, with DBU geometry as the fallback key.
  int64_t refresh_segment_count_provider(PlaceObj& model);
  /// Freeze nets carrying accepted Route-B counts so subsequent FLUTE refreshes
  /// preserve their tree structure and only remap transient Steiner ids.
  void freeze_segment_count_nets(PlaceObj& model);
  /// Project the retained Route-B state without mutating ECC-Tools.
  ops::BufferCommitRequest build_segment_count_commit_request(
      int64_t iteration = -1, bool commit_enabled = false) const;
  bool has_segment_runtime() const { return segment_runtime_ != nullptr; }
  bool has_candidate_runtime() const { return candidate_runtime_ != nullptr; }
  TimingOptWindowSchedule& schedule() { return schedule_; }
  const TimingOptWindowSchedule& schedule() const { return schedule_; }
  DiscreteTimingOwner& owner() { return owner_; }
  const DiscreteTimingOwner& owner() const { return owner_; }
  void flush_summaries() const { write_summaries(); }

  bool terminal_request_ready = false, terminal_commit_started = false;
  bool direct_commit_enabled = false;
  int64_t committed_buffer_count = 0;
  Params::Json committed_buffer_records = Params::Json::array();
  Params::Json terminal_summary, summaries = Params::Json::array();
  double capacity = 0;
  std::optional<double> median_buffer_area;
  std::optional<double> proposal_buffer_area;

  bool has_pending_window_commit_request() const { return pending_window_commit_request_.has_value(); }
  std::optional<ops::BufferCommitRequest> consume_pending_window_commit_request() {
    auto out = std::move(pending_window_commit_request_);
    pending_window_commit_request_.reset();
    return out;
  }
  const std::optional<ops::BufferCommitRequest>& terminal_candidate_request() const {
    return terminal_candidate_request_;
  }

 private:
  Params::Json run(PlaceObj& model, const torch::Tensor& pos, int64_t iteration);
  Params::Json run_window(PlaceObj& model, const torch::Tensor& pos, int64_t iteration, int64_t stage);
  void write_summaries() const;
  double virtual_area() const;
  void publish_virtual_geometry(PlaceObj& model);
  void clear_virtual_candidate_state(PlaceObj& model);

  PlaceOptConfig& cfg_;
  MacroPlaceDB& placedb_;
  PlaceDataCollection& data_;
  PlaceOpCollection& ops_;
  RefreshTopology refresh_topology_;
  InvalidateRouteState invalidate_route_state_;
  DiscreteTimingOwner owner_;
  std::unique_ptr<SegmentCountRuntime> segment_runtime_;
  std::unique_ptr<CandidateBufferRuntime> candidate_runtime_;
  std::optional<ops::BufferCommitRequest> pending_window_commit_request_;
  std::optional<ops::BufferCommitRequest> terminal_candidate_request_;
  TimingOptWindowSchedule schedule_;
  bool topology_prepared_ = false;
  bool segment_provider_probe_ = false;
};

/// finalize_inflation_s5b1(engine): native sizing commit, ECC refresh, the
/// terminal legalization-only placer, STA-only timing and the final
/// DEF/Verilog (<result_dir>/<design>_inflation_s5b1.*). Returns
/// engine.last_run_result.
Params::Json finalize_inflation_s5b1(PlacementEngine& engine);

}  // namespace ecc_placeopt::flows
