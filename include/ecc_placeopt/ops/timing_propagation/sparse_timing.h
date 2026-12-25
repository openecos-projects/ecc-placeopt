#pragma once

/// sparse_timing.py: compact level schedules over tagged arrival states and
/// shared physical electrical slew. Physical RC and Liberty retain base IDs.

#include <ecc_placeopt/ops/placeio_ecc/timing_schema.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>

#include <functional>

namespace ecc_placeopt::ops {

struct SparseTimingLevel {
  torch::Tensor states, pins, slew_groups, cell, base_cells;
  int64_t arrival_cell_count = 0;
  torch::Tensor net, net_transition_mask, arrival_destinations, arrival_states;
  torch::Tensor slew_index, slew_destinations, adjustment;
};

struct SparseTimingResult {
  TimingLanes lanes;
  torch::Tensor required, check_slack, endpoint_pins, endpoint_slack, wns, tns;
};

struct SparseTimingTrace {
  size_t level_index;
  torch::Tensor cell_delays, net_delays;
};

using SparseArrivalPlan = std::vector<std::pair<torch::Tensor, torch::Tensor>>;
using SparseCellUpdates = std::function<torch::Tensor(const SparseTimingLevel&, const TimingLanes&, const TimingPair&)>;
using SparseNetUpdates = std::function<TimingLanes(const SparseTimingLevel&, const TimingLanes&, const TimingPair&, const TimingPair&)>;
class StarTimingAdjoint;

class SparseTimingSchedule {
 public:
  SparseTimingSchedule(std::shared_ptr<const SparseTimingView> view, const torch::Tensor& base_cell_arcs,
                       torch::Device device, torch::ScalarType dtype, const torch::Tensor& check_mask = {},
                       std::string aggregation_mode = "hard", double aggregation_tau_ps = 2.0);

  TimingLanes propagate(const std::vector<torch::Tensor>& tables, const TimingPair& caps,
                        const TimingPair& delays, const TimingPair& impulses,
                        bool smooth = false, double tau_ps = 2.0,
                        const SparseCellUpdates& cell_updates = {}, const SparseNetUpdates& net_updates = {},
                        std::vector<SparseTimingTrace>* trace = nullptr, const SparseArrivalPlan* arrival_plan = nullptr,
                        const torch::Tensor& initial_arrivals = {}, const torch::Tensor& initial_slew = {},
                        StarTimingAdjoint* star_adjoint = nullptr) const;
  SparseTimingResult reduce_endpoints(const TimingLanes& lanes, const torch::Tensor& check_lut_values,
                                      double override_tau_ps = 0.,
                                      const torch::Tensor& check_required_delta = {}) const;

  std::shared_ptr<const SparseTimingView> view;
  bool early = false, all_transitions_valid = false;
  torch::Device device;
  torch::ScalarType dtype;
  std::string aggregation_mode;
  double aggregation_tau_ps;
  int64_t num_pins = 0, num_slew_groups = 0;
  torch::Tensor state_pin, state_slew_group, valid, seed, reference;
  torch::Tensor check_index, check_values, legal, legal_indices, check_state, check_transition, endpoint_pins, check_to_endpoint;
  std::vector<SparseTimingLevel> levels;

 private:
  void build_levels(const torch::Tensor& base_cell_arcs);
};

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

struct PhysicalTimingProjection {
  TimingPair arrivals, required;
  torch::Tensor slack;
};

torch::Tensor propagate_required(const SparseTimingSchedule& model, const SparseTimingResult& result,
                                  const std::vector<SparseTimingTrace>& trace);
PhysicalTimingProjection physical_projection(const SparseTimingSchedule& model, const SparseTimingResult& result,
                                              const torch::Tensor& state_required = {});
TimingPair physical_slew(const SparseTimingSchedule& model, const TimingLanes& lanes, int64_t count);
TimingLanes physical_cell_delays(const SparseTimingSchedule& model, const std::vector<SparseTimingTrace>& trace,
                                 int64_t num_base_cell_arcs);

}  // namespace ecc_placeopt::ops
