#pragma once

/// @file segment_count_buffering.h
/// @brief S5B1 live input and provider installation boundary.

#include <ecc_placeopt/ops/buffer_insertion/segment_count_topology.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_commit.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ecc_placeopt {
class PlaceObj;
struct MacroPlaceDBTiming;

namespace flows {

/// Runtime lease for one live Route-B timing window.  The state and topology
/// remain owned by the flow while the shared provider is installed in
/// TimingPropagation.  Scheduler, retention and physical commit are separate
/// owners and are deliberately absent here.
struct SegmentCountRuntime {
  ops::SegmentCountTopology topology;
  ops::SegmentCountState state;
  std::shared_ptr<ops::SegmentCountTimingProvider> provider;
  std::vector<std::string> net_names;
  std::vector<std::string> pin_names;
  std::string fixed_buffer_master;
  double virtual_buffer_width = 0.0;
  double virtual_buffer_height = 0.0;
  double min_z_to_insert = 0.5;

  double virtual_buffer_area() const { return virtual_buffer_width * virtual_buffer_height; }
};

/// Build and install the segment-count provider against a live PlaceObj.  The
/// returned lease owns the topology/state used by the Route-B scheduler and
/// terminal projection; ECC-Tools mutation remains a separate flow boundary.
SegmentCountRuntime install_segment_count_runtime(
    PlaceObj& model, const MacroPlaceDBTiming& timing, const std::string& fixed_buffer_master,
    int64_t max_repeater_count, double initial_z = 0.0,
    const torch::Tensor& driver_arrival = {}, const torch::Tensor& driver_slew = {});

/// Same installation boundary with retained positive segment identities.  A
/// frozen Route-B edge remains in the compact state even if its refreshed
/// rounded geometry is zero length, matching Python's retained-edge contract.
SegmentCountRuntime install_segment_count_runtime(
    PlaceObj& model, const MacroPlaceDBTiming& timing, const std::string& fixed_buffer_master,
    int64_t max_repeater_count, double initial_z, const torch::Tensor& driver_arrival,
    const torch::Tensor& driver_slew,
    const std::vector<ops::SegmentIdentity>& retained_segments);

}  // namespace flows
}  // namespace ecc_placeopt
