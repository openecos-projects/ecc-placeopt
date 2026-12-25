#pragma once

/// early_propagation.py / early_sparse.py: min arrivals remain paired with
/// launch/exception contexts; electrical slew has its own min reduction.

#include <ecc_placeopt/ops/placeio_ecc/timing_schema.h>
#include <ecc_placeopt/ops/timing_propagation/sparse_timing.h>

#include <tuple>

namespace ecc_placeopt { struct PlaceDataCollection; }

namespace ecc_placeopt::ops {
class TimingPropagation;

using HoldLaunchKey = std::tuple<std::string, std::string, int32_t, int32_t>;

struct EarlyTimingResult {
  torch::Tensor context_slack, endpoint_slack;
  torch::Tensor hold_wns, hold_tns, hold_worst, hold_violations;
  torch::Tensor removal_wns, removal_tns, removal_worst, removal_violations;
  std::vector<std::pair<HoldLaunchKey, TimingPair>> arrivals;
  TimingPair slews;
  torch::Tensor state_arrivals;

  TimingPair deficits(double margin_ps) const;
};

struct EarlyTimingGraph {
  torch::Tensor start_points, end_points, clock_pins, net_arcs, net_arcs_start;
};

class EarlyPropagation {
 public:
  explicit EarlyPropagation(const PlaceDataCollection& data, bool use_native = false);
  EarlyPropagation(std::shared_ptr<const HoldTimingData> data, EarlyTimingGraph graph, bool use_native = false);
  EarlyTimingResult forward(TimingPropagation& timing, const TimingPair& delays, const TimingPair& impulses, const TimingPair& caps);
  std::array<int64_t, 2> native_dispatch{0, 0};  ///< cell, net

 private:
  struct CellLane {
    torch::Tensor source, delay, slew, rows, arc_sinks, arrival_mask;
    int input_edge, output_edge;
  };
  using CellBranches = std::vector<CellLane>;
  CellBranches cell_lanes(TimingPropagation&, const torch::Tensor& arcs, const TimingPair& slews, const TimingPair& caps, bool clock);
  TimingLanes cell_updates(TimingPropagation&, const CellBranches&, const TimingPair& arrivals);
  TimingLanes apply_cells(TimingPropagation&, const CellBranches&, const TimingPair& arrivals, const TimingPair& slews);
  TimingLanes apply_nets(TimingPropagation&, const torch::Tensor& arcs, const TimingPair& arrivals, const TimingPair& slews,
                         const TimingPair& delays, const TimingPair& impulses);
  TimingLanes merge_updates(TimingPropagation&, const torch::Tensor& outputs, const TimingLanes& pins, const TimingLanes& updates);
  torch::Tensor merge(TimingPropagation&, const torch::Tensor& base, const torch::Tensor& pins, const torch::Tensor& values, bool slew = false);
  TimingLanes launch(TimingPropagation&, const HoldLaunchKey&, const std::vector<HoldLaunch>&, const TimingPair& caps);
  torch::Tensor net_arcs(const torch::Tensor& nets);
  EarlyTimingResult forward_scalar(TimingPropagation&, const TimingPair&, const TimingPair&, const TimingPair&);
  EarlyTimingResult forward_sparse(TimingPropagation&, const TimingPair&, const TimingPair&, const TimingPair&);
  EarlyTimingResult evaluate(TimingPropagation&, std::vector<std::pair<HoldLaunchKey, TimingPair>> domains,
                              const TimingPair& slews, const torch::Tensor& reference, const torch::Tensor& context_arrival = {});
  void prepare_checks(TimingPropagation&, const torch::Tensor& reference, bool sparse);
  void prepare_sparse(TimingPropagation&);

  std::shared_ptr<const HoldTimingData> data_;
  EarlyTimingGraph graph_;
  bool use_native_;
  torch::Tensor latch_data_arcs_;
  std::vector<std::pair<HoldLaunchKey, std::vector<HoldLaunch>>> launch_groups_;
  std::unique_ptr<SparseTimingSchedule> sparse_;
  torch::Tensor context_states_, context_edges_, receiver_states_;
  std::array<TimingPair, 2> input_slew_indices_;
  const void* check_pointer_ = nullptr;
  std::vector<int64_t> check_shape_;
  torch::Tensor endpoint_pins_, edges_, domains_, required_base_, capture_slew_, removal_, has_check_, check_contexts_, check_rows_;
};

}  // namespace ecc_placeopt::ops
