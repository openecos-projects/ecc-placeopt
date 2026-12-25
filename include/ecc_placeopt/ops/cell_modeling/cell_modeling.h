#pragma once

#include <ecc_placeopt/basic_place.h>

#include <array>
#include <optional>
#include <string_view>
#include <vector>

namespace ecc_placeopt::ops {

enum class CellDatasetId : size_t {
  kFDelay = 0,
  kRDelay = 1,
  kFTrans = 2,
  kRTrans = 3,
  kFCheck = 4,
  kRCheck = 5,
  kFMinCheck = 6,
  kRMinCheck = 7,
  kCount = 8,
};

inline constexpr size_t kPrimaryCellDatasetCount = 4;

std::string_view cell_dataset_name(CellDatasetId id);
CellDatasetId parse_cell_dataset_id(std::string_view name);

struct CellModelOutputs {
  torch::Tensor cell_fall;
  torch::Tensor cell_rise;
  torch::Tensor fall_transition;
  torch::Tensor rise_transition;
};

struct PiecewiseState {
  torch::Tensor size_table, arc_index_table, size_count, vt_available;
  torch::Tensor size_table_flat, arc_index_table_flat, size_count_flat, vt_available_flat;
  int64_t num_arc_offsets = 0, num_vt_slots = 0;
  std::optional<bool> all_luts_2d_only;
  void finalize();
  torch::Tensor base_indices(const torch::Tensor& main_id, const torch::Tensor& arc_offset) const;
};

struct LutRuntimeLookup {
  torch::Tensor trans_dims, cap_dims, values_3d, trans_tables, cap_tables, coeff_table;
};

/// cell_modeling.py's host model construction with cached CPU/CUDA queries.
/// Piecewise and regression models preserve the disk-cache manifest and fitted
/// weights; immutable query tables move together across devices.
class CellModeling {
 public:
  static constexpr size_t kDatasetSlotCount = static_cast<size_t>(CellDatasetId::kCount);

  CellModeling(torch::Tensor flat_libcell_info, torch::Tensor flat_libarc_info,
      const ArcLutBank& luts, const PlaceOptConfig& cfg);

  CellModelOutputs forward(const torch::Tensor& main_id, const torch::Tensor& arc_offset,
      const torch::Tensor& vt, const torch::Tensor& size, const torch::Tensor& input_slew, const torch::Tensor& out_cap);
  torch::Tensor forward(const torch::Tensor& main_id, const torch::Tensor& arc_offset, const torch::Tensor& vt,
      const torch::Tensor& size, const torch::Tensor& input_slew, const torch::Tensor& out_cap, const torch::Tensor& arc_types);
  torch::Tensor forward_dataset(CellDatasetId dataset, const torch::Tensor& main_id, const torch::Tensor& arc_offset,
      const torch::Tensor& vt, const torch::Tensor& size, const torch::Tensor& input_slew, const torch::Tensor& out_cap);
  /// Return the rows for which the selected dataset/arc type has a model.
  /// Unsupported rows must remain on the Liberty LUT fallback path.
  torch::Tensor supports_arc_types(const torch::Tensor& main_id, const torch::Tensor& arc_offset,
      const torch::Tensor& arc_types);
  void register_piecewise_lut_dataset(CellDatasetId dataset, LutTensors luts,
      const torch::Tensor& arc_indices, const torch::Tensor& main_ids, const torch::Tensor& arc_offsets,
      const torch::Tensor& sizes, const torch::Tensor& vts, int64_t num_main_ids, int64_t max_arc_offset,
      const std::vector<int64_t>& vt_order);
  const std::array<torch::Tensor, kPrimaryCellDatasetCount>& regression_coeffs() const { return regression_coeffs_; }
  Params::Json cache_summary() const;

  struct CacheMetadata {
    bool enabled = false;
    std::string cache_dir, manifest_path, weights_path, lib_hash, vt_order_hash;
    std::string model_version = "v4", feature_version = "physics_regression_v1";
    std::vector<int64_t> vt_order;
    int64_t num_main_ids = 0, num_vt_types = 0, num_libcells = 0, num_arcs = 0;
  };

  static PiecewiseState build_piecewise_state(const torch::Tensor& main_ids, const torch::Tensor& arc_offsets,
      const torch::Tensor& sizes, const torch::Tensor& vts, int64_t num_main_ids, int64_t num_arc_offsets,
      const std::vector<int64_t>& vt_order);
  static torch::Tensor expand_lut_values(const torch::Tensor& values, const torch::Tensor& dims);
  LutRuntimeLookup& ensure_lut_runtime_lookup_cache(CellDatasetId dataset);
  std::pair<torch::Tensor, torch::Tensor> piecewise_vt_slots(const PiecewiseState& state,
      const torch::Tensor& main_id, const torch::Tensor& arc_offset, const torch::Tensor& vt,
      const torch::Tensor& available) const;
  torch::Tensor piecewise_size_interp(CellDatasetId dataset, PiecewiseState& state,
      const torch::Tensor& main_id, const torch::Tensor& arc_offset, const torch::Tensor& vt_slot,
      const torch::Tensor& size, const torch::Tensor& input_slew, const torch::Tensor& out_cap);

  int64_t num_libcell_main_ids = 0, max_arc_offset = 0;
  torch::Tensor vt_order_tensor;
  std::array<std::optional<PiecewiseState>, kDatasetSlotCount> piecewise_state;
  std::string cell_model_schema, piecewise_gradient_mode, cell_model_lut_boundary_mode;

 private:
  void ensure_query_device(torch::Device device);
  std::optional<torch::Device> query_device_;
  torch::Tensor lut_lookup(CellDatasetId dataset, const torch::Tensor& arcs,
      const torch::Tensor& input_slew, const torch::Tensor& out_cap);
  torch::Tensor lut_entry_1d_vectorized(const torch::Tensor& x, const torch::Tensor& table,
      const torch::Tensor& values, const torch::Tensor& dims) const;
  torch::Tensor lut_entry_2d_vectorized(const torch::Tensor& trans, const torch::Tensor& cap,
      const torch::Tensor& trans_tables, const torch::Tensor& cap_tables, const torch::Tensor& values,
      const torch::Tensor& trans_dims, const torch::Tensor& cap_dims, const torch::Tensor& coefficients) const;
  torch::Tensor piecewise_forward_dataset(CellDatasetId dataset, const torch::Tensor& main_id,
      const torch::Tensor& arc_offset, const torch::Tensor& vt, const torch::Tensor& size,
      const torch::Tensor& input_slew, const torch::Tensor& out_cap);

  std::array<std::optional<LutTensors>, kDatasetSlotCount> luts_;
  std::array<std::optional<LutRuntimeLookup>, kDatasetSlotCount> lookup_cache_;
  std::array<torch::Tensor, kPrimaryCellDatasetCount> regression_coeffs_;
  std::array<torch::Tensor, kPrimaryCellDatasetCount> piecewise_linear_coeffs_;

  CacheMetadata cache_metadata_;
  std::string cache_root_;
  std::string cache_event_, cache_reason_;
  std::vector<Params::Json> cache_history_;
  bool use_lut_2d_op_ = false;
  bool use_lut_2d_coeff_op_ = false;

  CacheMetadata make_cache_metadata(const torch::Tensor& flat_libcell_info,
      const torch::Tensor& flat_libarc_info) const;
  bool try_load_cache(const CacheMetadata& metadata);
  void save_cache(const CacheMetadata& metadata);
  void record_cache_event(const std::string& event, const std::string& cache_dir,
      const std::string& reason = {});

  bool is_regression_schema() const;
  int64_t regression_feature_width(const std::string& schema = {}) const;
  double regression_ridge_lambda(const std::string& schema = {}) const;
  torch::Tensor regression_features(const torch::Tensor& vt, const torch::Tensor& size,
      const torch::Tensor& input_slew, const torch::Tensor& out_cap,
      const std::string& schema = {}) const;
  torch::Tensor fit_regression_dataset(CellDatasetId dataset, const torch::Tensor& flat_libcell_info,
      const torch::Tensor& flat_libarc_info, const std::string& schema = {});
  torch::Tensor regression_forward_dataset(CellDatasetId dataset, const torch::Tensor& main_id,
      const torch::Tensor& arc_offset, const torch::Tensor& vt, const torch::Tensor& size,
      const torch::Tensor& input_slew, const torch::Tensor& out_cap) const;
};
}  // namespace ecc_placeopt::ops
