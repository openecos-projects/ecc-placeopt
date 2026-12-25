#pragma once

/// @file size_interpolated_pin.h
/// @brief ops/size_interpolated_pin: op wrapper, candidate weights and sizing limits.

#include <ecc_placeopt/params.h>

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace ecc_placeopt::ops {
torch::Tensor size_interpolated_pin(torch::Tensor local_sizes, torch::Tensor vt_probs, torch::Tensor candidate_sizes,
    torch::Tensor candidate_libpin_ids, torch::Tensor actual_dims, torch::Tensor flat_pin_values, torch::Tensor current_values_active);
}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

/// Differentiable candidate weights used by the max/min pin-capacity owners.
torch::Tensor sizing_pin_candidate_weights(const torch::Tensor& sizes, const torch::Tensor& vt,
    const torch::Tensor& candidate_sizes, const torch::Tensor& candidate_vts, double temperature = 4.0);

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

struct SizingLimitProfile {
  bool enabled = false;
  int64_t calls = 0;
  int64_t properties = 0;
  int64_t active_pins = 0;
  int64_t cache_builds = 0;
  int64_t payload_builds = 0;
  double total_ms = 0.;
  double current_values_ms = 0.;
  double vt_probs_ms = 0.;
  double pack_ms = 0.;
  double op_ms = 0.;
  double scatter_ms = 0.;

  Params::Json to_json() const;
};

/// Reusable native payload for the batch sizing-limit helper.
///
/// The Python owner keeps this state on PlaceDataCollection and invalidates it
/// when any mapping tensor is replaced or modified.  The C++ owner mirrors the
/// payload and keeps the source tensors alive through the cache lifetime.  A
/// caller that changes the database mapping must construct a new cache.
class SizingLimitCache {
 public:
  SizingLimitCache(const torch::Tensor& pin2node_map, const torch::Tensor& inst_main_id,
      const torch::Tensor& inst_libcell_offset, const torch::Tensor& inst_is_sizeable,
      const torch::Tensor& pin_2_libpin_offset, const torch::Tensor& main_id_2_cell_id_start,
      const torch::Tensor& cell_id_2_libpin_id_start, const torch::Tensor& flat_libcell_info,
      bool profile_enabled = false);

  std::vector<torch::Tensor> compute(const std::vector<torch::Tensor>& flat_pin_values_list,
      const torch::Tensor& size_var, const torch::Tensor& vt_var, const torch::Tensor& pin_mask = {});
  /// Candidate-weight property owner used by sizing-driven pin capacitance.
  /// Unlike compute(), this follows Python's single softmax over all legal
  /// size/VT candidates for each sizeable pin.
  std::vector<torch::Tensor> compute_candidate_properties(
      const std::vector<torch::Tensor>& flat_pin_values_list,
      const torch::Tensor& size_var, const torch::Tensor& vt_var,
      const torch::Tensor& pin_mask = {});
  void warmup() const;

  const torch::Tensor& pin2libpin_flat_ids() const { return pin2libpin_flat_ids_; }
  const torch::Tensor& inst_pins_mask() const { return inst_pins_mask_; }
  const torch::Tensor& pin_nodes() const { return pin_nodes_; }
  const torch::Tensor& sizeable_mask() const { return sizeable_mask_; }
  const torch::Tensor& local_pin_ids() const { return local_pin_ids_; }
  const torch::Tensor& local_pin_nodes() const { return local_pin_nodes_; }
  const torch::Tensor& candidate_sizes() const { return candidate_sizes_; }
  const torch::Tensor& candidate_libpin_ids() const { return candidate_libpin_ids_; }
  const torch::Tensor& actual_dims() const { return actual_dims_; }
  int64_t num_vt_classes() const { return num_vt_classes_; }
  bool has_inst_pins() const { return has_inst_pins_; }
  bool has_sizeable() const { return has_sizeable_; }

  void set_profile_enabled(bool enabled) { profile_.enabled = enabled; }
  void reset_profile();
  Params::Json profile() const { return profile_.to_json(); }

 private:
  torch::Tensor pin2libpin_flat_ids_, inst_pins_mask_, pin_nodes_;
  torch::Tensor sizeable_mask_, local_pin_ids_, local_pin_nodes_;
  torch::Tensor candidate_sizes_, candidate_libpin_ids_, actual_dims_;
  int64_t num_vt_classes_ = 0;
  bool has_inst_pins_ = false, has_sizeable_ = false;
  SizingLimitProfile profile_;
};

/// Interpolate one main-cell family's pin property at a continuous size/VT mix.
/// The returned rows correspond to flat_pin_values rows (one property per row).
/// An empty result means that the family has no legal cells or no positive VT weight.
torch::Tensor pin_property_at_size(const torch::Tensor& flat_pin_values,
    const torch::Tensor& flat_libcell_info, const torch::Tensor& main_id_2_cell_id_start,
    const torch::Tensor& cell_id_2_libpin_id_start, int64_t main_id, int64_t pin_offset,
    const torch::Tensor& size_value, const torch::Tensor& vt_probs);

/// Batch legacy sizing-limit owner. Each input property is [flat_libpin].
/// Undefined pin_mask means that all pins are active.
std::vector<torch::Tensor> compute_size_interpolated_pin_properties(
    const std::vector<torch::Tensor>& flat_pin_values_list, const torch::Tensor& pin2node_map,
    const torch::Tensor& inst_main_id, const torch::Tensor& inst_libcell_offset,
    const torch::Tensor& inst_is_sizeable, const torch::Tensor& pin_2_libpin_offset,
    const torch::Tensor& main_id_2_cell_id_start, const torch::Tensor& cell_id_2_libpin_id_start,
    const torch::Tensor& flat_libcell_info, const torch::Tensor& size_var, const torch::Tensor& vt_var,
    const torch::Tensor& pin_mask = {});

}  // namespace ecc_placeopt::ops
