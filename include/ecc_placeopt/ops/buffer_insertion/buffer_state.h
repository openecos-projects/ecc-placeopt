#pragma once

/// @file buffer_state.h
/// @brief Typed discrete buffer candidate state and the drive-type library
/// (P7 refactor, decision 48).
///
/// One state type replaces BufferOptimizationState, DiscreteCandidateState,
/// TypedDiscreteCandidateState and SegmentCountState for the candidate lane:
/// activation is [candidates, drive types] one-hot (a single fixed master is
/// one drive type). The drive library replaces buffer_library,
/// contract.BufferFamilyContract (four_strength_table), drive_type_table and
/// metadata_adapter.build_buffer_device_lut_from_metadata.

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace python_interface {
struct PlaceDB;
struct PlaceDBTiming;
}

namespace ecc_placeopt::ops {

/// Liberty data of one drive type.
struct BufferDrive {
  int64_t drive_type_id = 0;
  std::string master_name;
  int64_t cell_id = -1;
  int64_t main_type_index = -1;
  double size_value = 0.0;
  /// buffer_library: min positive input pin cap, and the bilinear
  /// (clamped) average delay/transition over all arcs and senses at
  /// input_slew=0, output_cap=input_cap.
  double input_cap = 0.0, delay = 0.0, output_slew = 0.0;
  double target_load = std::numeric_limits<double>::infinity();
};

/// The device LUT of the drive types on one shared axis pair
/// (build_buffer_device_lut_from_metadata, timing_sense=None): per-type
/// arc/sense-averaged delay and transition tables resampled onto the merged
/// axes with linear extrapolation.
struct BufferDeviceLut {
  torch::Tensor input_cap_by_size;     ///< [types]
  torch::Tensor input_slew_axis, output_load_axis;
  torch::Tensor delay_lut, output_slew_lut;  ///< [types, slew, load]
};

struct BufferDriveLibrary {
  std::vector<BufferDrive> drives;
  BufferDeviceLut device_lut;  ///< float64
};

/// Build the typed buffer drive library from Liberty timing metadata.
/// When table_path is non-empty, loads and validates the drive-strength table
/// JSON (schema ecc.discrete_buffer_drive_strength.v1) against the library;
/// when table_path is empty, discovers up to four representative non-inverting
/// buffer drive tiers dynamically from Liberty attributes.
BufferDriveLibrary build_drive_library(const python_interface::PlaceDBTiming& timing,
                                       const std::filesystem::path& table_path = {});

/// Build drive library from characterized fast_buffers (fast_buffer_types.py).
/// Filters delay cells with intrinsic_delay > 2 * min_intrinsic_delay.
BufferDriveLibrary build_fast_buffer_drive_library(const python_interface::PlaceDB& geometry,
                                                   const python_interface::PlaceDBTiming& timing,
                                                   double r_unit = 0.0, double c_unit = 0.0);

/// The typed candidate activation and its timing view.
struct BufferState {
  torch::Tensor activation;  ///< [candidates, types], binary, row one-hot

  int64_t drive_type_count() const { return activation.size(1); }
  torch::Tensor active_rows() const { return activation.detach().sum(1) > 0; }
  torch::Tensor selected_drive_type() const { return activation.detach().argmax(1); }
};

}  // namespace ecc_placeopt::ops
