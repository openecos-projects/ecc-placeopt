#pragma once

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/macro_place_db.h>

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace ecc_placeopt::ops {

struct RowGapBox {
  double xl = 0.0;
  double yl = 0.0;
  double xh = 0.0;
  double yh = 0.0;
};

/// Compute uncovered row-gap boxes inside the bounding box `[xl, xh] x [yl, yh]`
/// for DEF ROWs stored row-major as `(R * 4)` `[xl, yl, xh, yh]`.
/// Returns an empty vector when all rows span the full box or the layout is
/// not a contiguous single-row-per-slot site grid.
std::vector<RowGapBox> row_gap_boxes(
    const std::vector<float>& rows_flat,
    double xl,
    double yl,
    double xh,
    double yh,
    double site_width,
    double row_height);

/// Legalization-only synthetic fixed blockage nodes representing uncovered
/// row gaps (e.g. non-rectangular floorplans / superblue4, 5, 18).
///
/// Inserted immediately after `num_movable + num_terminals` (before
/// `terminal_NIs` and fillers) so legalizers cut row blanks cleanly and
/// `LegalityCheck` rejects movable cells overlapping uncovered regions.
/// Zero-cost no-op when `build(...)` returns `std::nullopt`.
class RowGapBlockages {
 public:
  static constexpr int32_t kNoFenceRegion = 2147483647;
  static constexpr double kMargin = 0.25;

  RowGapBlockages(const std::vector<RowGapBox>& boxes,
                  const MacroPlaceDB& placedb,
                  const PlaceDataCollection& data);

  RowGapBlockages(const std::vector<RowGapBox>& boxes,
                  const torch::Tensor& size_x,
                  const torch::Tensor& size_y,
                  const torch::Tensor& num_pins,
                  const torch::Tensor& fence_map,
                  int64_t total_nodes,
                  int64_t num_movable,
                  int64_t orig_num_terminals);

  /// Build `RowGapBlockages` if any row fails to span `[xl, xh]`; otherwise `std::nullopt`.
  static std::optional<RowGapBlockages> build(const MacroPlaceDB& placedb,
                                              const PlaceDataCollection& data);

  /// Sync live `node_size_x/y` from `data` so legalization reflects any
  /// post-GP halo, padding, or sizing mutations.
  void sync_node_sizes(const PlaceDataCollection& data);
  void sync_movable_sizes(const PlaceDataCollection& data);

  /// Insert synthetic blockage `(x, y)` coordinates into a `[2 * num_nodes]` pos tensor.
  torch::Tensor extend(const torch::Tensor& pos, const PlaceDataCollection& data);
  torch::Tensor extend(const torch::Tensor& pos) const;

  /// Insert unit weights `1.0` for synthetic blockage nodes into a `[num_nodes]` weight tensor.
  torch::Tensor extend_weights(const torch::Tensor& weights) const;

  /// Strip synthetic blockage entries from a `[2 * (num_nodes + count)]` pos tensor.
  torch::Tensor strip(const torch::Tensor& pos) const;

  int64_t count = 0;
  int64_t index = 0;
  int64_t num_nodes = 0;
  int64_t num_terminals = 0;

  torch::Tensor x;
  torch::Tensor y;
  torch::Tensor box_w;
  torch::Tensor box_h;
  torch::Tensor node_size_x;
  torch::Tensor node_size_y;
  torch::Tensor num_pins_in_nodes;
  torch::Tensor node2fence_region_map;

 private:
  torch::Tensor insert_at_index(const torch::Tensor& values, const torch::Tensor& extra) const;
};

}  // namespace ecc_placeopt::ops
