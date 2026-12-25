#pragma once

/// @file segment_count_topology.h
/// @brief Build the native Route-B segment-count forest from a live timing
/// topology and derive the fixed-buffer device values used by S5B1.

#include <ecc_placeopt/ops/buffer_insertion/candidate_set.h>
#include <ecc_placeopt/ops/buffer_insertion/buffer_state.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_timing_provider.h>

#include <cstdint>
#include <string>
#include <tuple>
#include <limits>
#include <vector>

namespace python_interface {
struct PlaceDBTiming;
}

namespace ecc_placeopt {
struct MacroPlaceDBTiming;

namespace ops {

/// Stable identity for a Route-B segment across a frozen Steiner refresh.
/// Parent/child ids are the current compact Steiner ids at the refresh
/// boundary; the flow maps the previous ids through FrozenNets before passing
/// them to the topology builder.
using SegmentIdentity = std::tuple<int64_t, int64_t, int64_t>;

/// Build the compact, driver-rooted forest consumed by SegmentCountTimingProvider.
///
/// The input topology is the live topology published by timing_placement.  Net
/// ids are visited in ascending order; invalid, single-pin and clock nets are
/// skipped using the same eligibility rules as the Python Route-B packer.  The
/// optional driver vectors are indexed by physical pin id and are gathered for
/// the compact net rows.  Undefined vectors use the supplied scalar defaults.
SegmentCountTopology build_segment_count_topology(
    const CandidateSetInputs& inputs, int64_t max_repeater_count,
    const torch::Tensor& driver_arrival = {}, const torch::Tensor& driver_slew = {},
    double default_driver_arrival = 0.0, double default_driver_slew = 0.0,
    const std::vector<SegmentIdentity>& retained_segments = {},
    const torch::Tensor& driver_fall_arrival = {},
    const torch::Tensor& driver_fall_slew = {},
    bool canonical_equal_spacing = false);

/// Device values for the fixed S5B1 buffer master.  Values are averaged over
/// all rise/fall timing arcs at input_slew=0 and output_cap=input_cap, matching
/// the segment-transfer metadata adapter's timing_sense=None contract.
struct FixedBufferDeviceValues {
  std::string master_name;
  int64_t cell_id = -1;
  int64_t fixed_bsu_index = 0;
  double input_cap = 0.0;
  double delay = 0.0;
  double output_slew = 0.0;
  double output_slew_limit_ps = std::numeric_limits<double>::infinity();
  double output_cap_limit_pf = std::numeric_limits<double>::infinity();
  /// timing_sense=None averaged device LUT.  The Route-B provider uses this
  /// for standalone/base queries; the scalar fields above preserve the
  /// standalone fixed-value owner contract.  The phase LUTs preserve the
  /// Python provider's separate rise/fall timing lanes.
  BufferDeviceLut device_lut;
  BufferDeviceLut rise_device_lut;
  BufferDeviceLut fall_device_lut;
};

FixedBufferDeviceValues build_fixed_buffer_device_values(
    const python_interface::PlaceDBTiming& timing, const std::string& master_name);

/// Same device extraction from the owning MacroPlaceDB timing snapshot used
/// by native flows.  This overload avoids reconstructing a Python-style timing
/// export at a live S5B1 boundary.
FixedBufferDeviceValues build_fixed_buffer_device_values(
    const MacroPlaceDBTiming& timing, const std::string& master_name);

/// Construct the fixed-device state for a topology.  `z` is a differentiable
/// CPU tensor; .to(device) moves the state and its constant device values.
SegmentCountState build_fixed_segment_count_state(
    const SegmentCountTopology& topology, int64_t max_repeater_count,
    const FixedBufferDeviceValues& device, double initial_z = 0.0,
    torch::ScalarType dtype = torch::kFloat32);

}  // namespace ops
}  // namespace ecc_placeopt
