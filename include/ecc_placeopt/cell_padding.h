#pragma once

/// @file cell_padding.h
/// @brief Canonical horizontal cell-padding geometry helpers (dreamplace/cell_padding.py).
///
/// Supports two horizontal cell-padding conventions controlled by
/// `cfg.geometry.single_side_cell_padding_flag`:
///   - `false` (symmetric, legacy default): inflates each movable cell by
///     `2 * cell_padding_x` (left + right), shifting cell origins by
///     `-cell_padding_x` and pin x-offsets by `+cell_padding_x`.
///   - `true` (single-sided right reserve): inflates each movable cell by
///     `1 * cell_padding_x` on the right only, leaving cell origins and
///     pin x-offsets on their exact physical coordinates while guaranteeing at
///     least a `cell_padding_x` gap between adjacent cells in a row.

#include <ecc_placeopt/config/placeopt_config.h>

#include <torch/torch.h>

namespace ecc_placeopt {

class MacroPlaceDB;
struct PlaceDataCollection;

inline bool is_single_side_cell_padding(const PlaceOptConfig& cfg) {
  return cfg.geometry.single_side_cell_padding_flag;
}

inline double cell_padding_sides(bool single_side) {
  return single_side ? 1.0 : 2.0;
}

inline double cell_padding_sides(const PlaceOptConfig& cfg) {
  return cell_padding_sides(cfg.geometry.single_side_cell_padding_flag);
}

inline double total_cell_padding_width(double cell_padding_x, bool single_side) {
  if (cell_padding_x <= 0.0) return 0.0;
  return cell_padding_x * cell_padding_sides(single_side);
}

inline double total_cell_padding_width(const PlaceOptConfig& cfg) {
  return total_cell_padding_width(cfg.geometry.cell_padding_x, cfg.geometry.single_side_cell_padding_flag);
}

inline double left_cell_padding_offset(double cell_padding_x, bool single_side) {
  if (single_side || cell_padding_x <= 0.0) return 0.0;
  return cell_padding_x;
}

inline double left_cell_padding_offset(const PlaceOptConfig& cfg) {
  return left_cell_padding_offset(cfg.geometry.cell_padding_x, cfg.geometry.single_side_cell_padding_flag);
}

/// Adjust active horizontal cell padding in place to `target_padding_x`.
/// Synchronizes `data` (including optional `original_*`, `node_areas`,
/// `fp_info`), `placedb`, and `pos`. Returns the horizontal width *removed*
/// per movable cell (positive when shrinking or stripping padding, 0 when
/// unchanged).
double set_active_cell_padding(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                               PlaceDataCollection& data, torch::Tensor& pos,
                               double target_padding_x);

/// Strip active horizontal cell padding from `data`, `placedb`, and `pos`.
/// Resets `cfg.geometry.cell_padding_x = 0.0` (no-op if already <= 0).
double recover_active_cell_padding(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                                   PlaceDataCollection& data, torch::Tensor& pos);

}  // namespace ecc_placeopt
