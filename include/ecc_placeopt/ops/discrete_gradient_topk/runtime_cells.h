#pragma once

/// @file runtime_cells.h
/// @brief ops/discrete_gradient_topk: runtime_cells.sync_runtime_cells with
/// vt_commit.DiscreteVtCommit and runtime_timing_arcs.sync_timing_arc_lut_rows.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/params.h>
#include <ecc_placeopt/tensor_identity.h>

#include <torch/torch.h>

#include <array>
#include <map>
#include <utility>
#include <vector>

namespace ecc_placeopt {
struct PlaceDataCollection;
class MacroPlaceDB;
class PlaceObj;
namespace ops {
class TimingPropagation;
}
}  // namespace ecc_placeopt

namespace ecc_placeopt::ops {

/// SizingWindowGeometry (routability/cooptimization_area.py): entry centers
/// and inflated footprints kept through all sizing rounds.
struct SizingWindowGeometry {
  SizingWindowGeometry(PlaceDataCollection& data, const MacroPlaceDB& placedb, const torch::Tensor& pos);
  void apply_sizes(const torch::Tensor& node_ids, const torch::Tensor& width, const torch::Tensor& height);

  PlaceDataCollection& data;
  torch::Tensor pos;
  int64_t num_nodes;
  torch::Tensor width, height, inflated, center_x, center_y;
};

/// The caches data._runtime_timing_arc_* hold (transition maps and row indices).
struct RuntimeArcCache {
  std::map<std::pair<int64_t, int64_t>, torch::Tensor> transitions;
  std::map<std::pair<int64_t, int64_t>, Params::Json> transition_summaries;
  struct RowIndex {
    std::array<TensorIdentity, 2> signature;
    torch::Tensor row_ids, offsets;
  };
  std::map<std::string, RowIndex> row_index;
};

/// sync_runtime_cells(params, summary, data_collections, placedb, timing_op,
/// model, direct_joint=False, geometry_window, pin_offset_mode). Only the
/// non-joint path with a geometry window is ported (the flows that call it).
/// placedb's host arrays (inst_cell_id, node sizes, pin offsets, arc tables)
/// are refreshed from data when the native PlaceDB is rebuilt, so only data
/// and the timing op are updated here.
Params::Json sync_timing_arc_lut_rows(PlaceDataCollection& data, const torch::Tensor& changed_inst_ids,
                                      RuntimeArcCache& cache);

Params::Json sync_runtime_cells(const PlaceOptConfig& cfg, const std::vector<int64_t>& inst_ids,
                                const std::vector<int64_t>& cell_ids, const std::vector<int64_t>& applied_vts,
                                const std::vector<double>& applied_sizes, PlaceDataCollection& data,
                                const MacroPlaceDB& placedb, TimingPropagation* timing_op, PlaceObj* model,
                                SizingWindowGeometry* geometry_window, const std::string& pin_offset_mode,
                                RuntimeArcCache& arc_cache);

}  // namespace ecc_placeopt::ops
