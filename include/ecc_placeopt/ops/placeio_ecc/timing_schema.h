#pragma once

/// sparse_timing_schema.py: validated, owning schema-v3 export. A refreshed
/// database creates a new shared view; schedules retain their original snapshot.

#include "PlaceDBTiming.h"

#include <torch/torch.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace python_interface {
struct PlaceDB;
struct PlaceDBTiming;
}

namespace ecc_placeopt::ops {

struct SparseTimingBase {
  int64_t num_pins = 0, hold_context_count = 0;
  torch::Tensor cell, cell_start, clock_pins, net, endpoints, endpoint_checks;
};

struct SparseTimingView {
  // Integer state/edge CSR & index tensors (int64)
  torch::Tensor pin_state_start;
  torch::Tensor state_pin;
  torch::Tensor state_domain;
  torch::Tensor state_tag;
  torch::Tensor state_launch_tag;
  torch::Tensor state_source_type;
  torch::Tensor state_role;
  torch::Tensor state_level;
  torch::Tensor state_slew_group;
  torch::Tensor cell_edges;
  torch::Tensor slew_only_cell_edges;
  torch::Tensor net_edges;
  torch::Tensor cell_transition_mask;
  torch::Tensor slew_only_cell_transition_mask;
  torch::Tensor net_transition_mask;
  torch::Tensor check_index;
  torch::Tensor context_state;

  // Masks & floating-point reference tensors
  torch::Tensor net_threshold_adjustments;
  torch::Tensor pin_reference_cap;
  torch::Tensor state_valid;
  torch::Tensor state_seed;
  torch::Tensor state_reference;
  torch::Tensor check_values;

  std::vector<std::string> domains, tags, launch_tags, unsupported;
  bool early = false;
  int format_version = 3;

  bool set_field_by_name(const std::string& name, torch::Tensor value);
  void for_each_named_tensor(const std::function<void(const char*, const torch::Tensor&)>& fn) const;
  void require_supported() const;
  void validate(const SparseTimingBase& base) const;
};

std::shared_ptr<const SparseTimingView> read_sparse_timing_view(const python_interface::PlaceDB& geometry,
                                                               const python_interface::PlaceDBTiming& timing,
                                                               bool early = false);

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

/// Validate max-analysis qualification before reading independent min data.
/// Schema 3 returns its validated state view; schema 2 has physical pin rules.
std::shared_ptr<const SparseTimingView> validate_timing_schema(const python_interface::PlaceDB& geometry,
                                                             const python_interface::PlaceDBTiming& timing);

}  // namespace ecc_placeopt::ops

/// hold_schema.py: independent min-analysis data, with qualified real launch
/// and capture contexts. ECC-Tools' export types contain only native values.
namespace ecc_placeopt::ops {

using HoldContext = python_interface::TimingHoldContext;
using HoldLaunch = python_interface::TimingHoldLaunch;

inline constexpr int32_t kTimingCheckClassHold = 2;
inline constexpr int32_t kTimingCheckClassRemoval = 4;
inline constexpr int32_t kTimingCheckClassClockGatingHold = 8;

/// Return true for hold/removal check classes backed by a live Liberty check LUT row.
/// Output-delay contexts (0) and inferred clock-gating hold windows (8) carry a
/// complete constant required time without a Liberty check table lookup.
inline bool hold_context_has_liberty_check(int32_t check_type) {
  return check_type == kTimingCheckClassHold || check_type == kTimingCheckClassRemoval;
}

struct HoldTimingData {
  torch::Tensor endpoint_valid, endpoint_reason, check_valid, check_reason, startpoint_valid;
  torch::Tensor input_arrival, input_slew, lib_arc_check_types, lib_arc_is_latch_data;
  std::array<torch::Tensor, 2> min_pin_caps, output_caps;
  std::vector<HoldContext> contexts;
  std::vector<HoldLaunch> launches;
  std::shared_ptr<const SparseTimingView> sparse_view;
};

std::shared_ptr<const HoldTimingData> read_hold_timing_schema(const python_interface::PlaceDB& geometry,
                                                            const python_interface::PlaceDBTiming& timing,
                                                            std::shared_ptr<const SparseTimingView> sparse_view);

}  // namespace ecc_placeopt::ops
