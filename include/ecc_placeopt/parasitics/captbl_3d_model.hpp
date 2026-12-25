// SPDX-License-Identifier: Apache-2.0
// Standalone flow-wide 3D congestion-aware CapTable parasitic model:
//   - Generic `.captbl` parser (PROCESS_VARIATION + BASIC_CAP_TABLE)
//     with zero PDK- or metal-stack-specific hardcodes
//   - Open-plate vs dual-plate vertical shielding floors derived directly from the table
//   - 3D GCell utilization field `Grid3DUtil` updatable from ExactEgr / GR / Steiner at any stage
//     (Placement, Pre-CTS, CTS, Post-CTS, Post-GR)
//   - Analytical 3D electrostatics: u_sig = u^0.90, u_clk = u^2, 5-tier geometric spacing
//     expectation, inter-layer grating shielding S_k = d_k / (d_k + (1 - d_k) * alpha_k),
//     and pure cut-via capacitance C_via
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ecc_placeopt::parasitics {

struct LayerGeometry {
  std::string name;
  double width_um = 0.0;
  double pitch_um = 0.0;
  bool is_horizontal = true;
};

struct SheetResistanceModel {
  double nominal_temperature_c = 25.0;
  double resistance_ohm_per_sq = 0.0;
  double thermal_c1_per_c = 0.0;
  double thermal_c2_per_c2 = 0.0;

  double atTemperature(double t_c) const {
    if (resistance_ohm_per_sq <= 0.0) return 0.0;
    const double dt = t_c - nominal_temperature_c;
    const double scale = 1.0 + thermal_c1_per_c * dt + thermal_c2_per_c2 * dt * dt;
    return resistance_ohm_per_sq * (scale > 0.0 ? scale : 0.0);
  }
};

enum class ResistanceWidthConvention : uint8_t {
  kDrawnWidth = 0,
  kTechnologyEffectiveWidth,
};

struct CapTableLayerData {
  std::string name;
  int32_t metal_number = -1;  // Parsed trailing integer (e.g. M1/MET1 -> 1), -1 if non-numeric
  double min_width_um = 0.0;
  double min_space_um = 0.0;
  double thickness_um = 0.0;
  double height_um = 0.0;
  double sheet_res_ohm_per_sq = 0.0;
  SheetResistanceModel sheet_res;
  double h_gap_below_um = 0.0;
  double h_gap_above_um = 0.0;
  // Full sorted min-width rows (space_um, cfrg_ff_per_um, cc_ff_per_um) for exact
  // neighbor-track spacing interpolation s_j = j * P - W (astra_report_8 §2.6).
  struct SpacingRow {
    double space_um = 0.0;
    double cfrg_ff_per_um = 0.0;
    double cc_ff_per_um = 0.0;
  };
  double min_w_carea_ff_per_um = 0.0;
  std::vector<SpacingRow> min_w_rows;
  // 5 nominal spacing tiers [minSp, 2x, 3x, 4x, iso] from BASIC_CAP_TABLE at minimum width
  std::array<double, 5> tier_space_um{};
  std::array<double, 5> tier_cfrg_ff_per_um{};
  std::array<double, 5> tier_cc_ff_per_um{};
  bool has_cap_tiers = false;
  bool is_top_open_plate = false;
};

struct CapTableViaData {
  std::string name;
  std::string bottom_layer;
  std::string top_layer;
  double resistance_ohm = 0.0;
};

struct CapTable3DParams {
  double signal_cluster_gamma = 0.90;  // Mild bus track clustering: u_sig = u^gamma
  double bottom_layer_shield = 0.80;   // Effective stdcell M1/poly ground shield S[0]
  double via_cut_cap_ff = 0.0;         // Residual cut-via cap (fF/cut); 0.0 unless characterized
};

/// 3D GCell track-utilization field U[layer, gy, gx] in [0, 1+].
/// Updatable from ExactEgr, GlobalRoute, or placement Steiner routes at any flow stage.
struct Grid3DUtil {
  int32_t num_layers = 0;
  int32_t ny = 0;
  int32_t nx = 0;
  std::vector<int32_t> x_edges_dbu;  // size == nx + 1
  std::vector<int32_t> y_edges_dbu;  // size == ny + 1
  std::vector<float> util;           // flat [layer * ny * nx + gy * nx + gx]
  // Optional solid fixed-metal (PG stripe / blockage) area fraction in [0, 1] per GCell.
  // Empty means 0.0 everywhere (backward compatible). Used in vertical grating shielding
  // because solid PG stripes have metal duty 1.0 across their area rather than W_nom / P.
  std::vector<float> fixed_area_frac;

  bool empty() const {
    return num_layers <= 0 || ny <= 0 || nx <= 0 ||
           x_edges_dbu.size() != static_cast<size_t>(nx) + 1 ||
           y_edges_dbu.size() != static_cast<size_t>(ny) + 1 ||
           util.size() != static_cast<size_t>(num_layers) * static_cast<size_t>(ny) *
                              static_cast<size_t>(nx);
  }

  int32_t locateX(int32_t x_dbu) const;
  int32_t locateY(int32_t y_dbu) const;

  float at(int32_t layer, int32_t gy, int32_t gx) const;
  float& at(int32_t layer, int32_t gy, int32_t gx);

  static Grid3DUtil makeUniform(int32_t num_layers, int32_t x0_dbu, int32_t y0_dbu,
                                int32_t x1_dbu, int32_t y1_dbu, int32_t nx, int32_t ny,
                                float fill = 0.0f);
};

/// Standalone, flow-wide 3D congestion-aware CapTable RC model.
/// Zero dependency on any optimization pass or timing backend.
class CapTable3DModel {
 public:
  CapTable3DModel() = default;

  bool loadFromFile(const std::filesystem::path& captbl_path, std::string* err = nullptr);
  bool parseFromString(std::string_view content, std::string* err = nullptr);
  void clear();

  bool isLoaded() const { return loaded_; }
  void setParams(const CapTable3DParams& params);
  const CapTable3DParams& params() const { return params_; }

  /// Bind design routing-layer stack (nominal width, pitch, name) to parsed CapTable layers.
  /// Scales `Carea` by `design_width / captbl_min_width` and derives per-layer shielding geometry.
  void bindLayerGeometry(std::span<const LayerGeometry> design_layers);

  /// Ingest a 3D GCell utilization field and precompute O(1) lookup grids C_sig & C_clk (F/m).
  void updateUtilizationGrid(const Grid3DUtil& grid);
  bool hasUtilizationGrid() const { return !c_sig_f_per_m_.empty() && !util_grid_.empty(); }
  const Grid3DUtil& utilizationGrid() const { return util_grid_; }

  // --- O(1) Electrostatic Queries (thread-safe after updateUtilizationGrid) ---

  /// Unit-length capacitance density at grid cell (layer, gy, gx) in fF/um.
  double capPerMicronFf(int32_t layer, int32_t gy, int32_t gx, bool is_clock = false) const;
  /// Unit-length capacitance density at grid cell (layer, gy, gx) in SI F/m (1 fF/um = 1e-9 F/m).
  double capPerMeterF(int32_t layer, int32_t gy, int32_t gx, bool is_clock = false) const;
  /// Unit-length capacitance density at DBU coordinate (x_dbu, y_dbu) in fF/um.
  double capPerMicronAtCoordFf(int32_t layer, int32_t x_dbu, int32_t y_dbu,
                               bool is_clock = false) const;
  /// Direct analytical 3D capacitance density (fF/um) for explicit neighbor utilizations.
  double capPerMicronForUtilFf(int32_t layer, double u_self, double u_below, double u_above,
                               bool is_clock = false) const;

  /// Integrate exact GCell-by-GCell wire capacitance (Farads) along an orthogonal or Manhattan
  /// segment on `layer` from `(x1_dbu, y1_dbu)` to `(x2_dbu, y2_dbu)`.
  double segmentCapF(int32_t layer, int32_t x1_dbu, int32_t y1_dbu, int32_t x2_dbu,
                     int32_t y2_dbu, double dbu_per_um, bool is_clock = false) const;

  /// Pure cut-pillar via capacitance (Farads) across layer transition `lower_layer <-> upper_layer`.
  double viaCapF(int32_t lower_layer, int32_t upper_layer, int32_t cuts = 1) const;

  /// Derived unit-length wire resistance (SI Ohm/m) from CapTable sheet resistance / nominal width.
  double layerResOhmPerM(int32_t layer) const;
  /// Temperature-corrected unit-length wire resistance (SI Ohm/m) using `R_sq(T) / W_drawn`
  /// (or effective process MinWidth when `kTechnologyEffectiveWidth` is explicitly requested).
  double layerResOhmPerM(int32_t layer, double temp_c,
                         ResistanceWidthConvention width_conv =
                             ResistanceWidthConvention::kDrawnWidth) const;
  /// Summed via resistance (Ohm) across `lower_layer <-> upper_layer` from PROCESS_VARIATION VIAs.
  double viaResOhm(int32_t lower_layer, int32_t upper_layer) const;

  // --- Introspection ---
  size_t numCapTableLayers() const { return raw_layers_.size(); }
  size_t numBoundLayers() const { return bound_layers_.size(); }
  const std::vector<CapTableLayerData>& capTableLayers() const { return raw_layers_; }
  const std::vector<CapTableViaData>& capTableVias() const { return raw_vias_; }
  double dualAreaFloor() const { return dual_area_floor_; }
  double openAreaFloor() const { return open_area_floor_; }
  double dualFrgFloor() const { return dual_frg_floor_; }
  double openFrgFloor() const { return open_frg_floor_; }

 private:
  struct BoundLayer {
    int32_t raw_idx = -1;
    double nom_width_um = 0.0;
    double pitch_um = 0.0;
    double h_gap_below_um = 0.0;  // Directional gap H_{l, l-1} = z_bot,l - z_top,l-1
    double h_gap_above_um = 0.0;  // Directional gap H_{l, l+1} = z_bot,l+1 - z_top,l
    double carea_scaled_ff_per_um = 0.0;
    std::array<double, 5> tier_space_um{};
    std::array<double, 5> tier_cfrg_ff_per_um{};
    std::array<double, 5> tier_cc_ff_per_um{};
    double res_ohm_per_m = 0.0;
    bool is_open_top = false;
    double iso_sig_f_per_m = 0.0;
    double iso_clk_f_per_m = 0.0;
  };

  void deriveTableShieldingFloors();
  void bindDefaultFromRaw();
  void rebuildPrecomputedCapGrids();
  double shieldFactorForGap(int32_t neighbor_layer, double u_val, double h_gap_um,
                            double fixed_area_frac = 0.0) const;
  double evalLayerCapFf(int32_t layer, double u_self, double s_below, double s_above,
                        bool is_clock) const;

  bool loaded_ = false;
  CapTable3DParams params_{};
  std::vector<CapTableLayerData> raw_layers_;
  std::vector<CapTableViaData> raw_vias_;
  std::vector<BoundLayer> bound_layers_;
  std::vector<double> via_res_step_ohm_;  // via_res_step_ohm_[l] = R(via between l and l+1)

  // Open-plate vs dual-plate vertical shielding floors derived from BASIC_CAP_TABLE
  double dual_area_floor_ = 0.13;
  double open_area_floor_ = 0.22;
  double dual_frg_floor_ = 0.70;
  double open_frg_floor_ = 0.84;

  Grid3DUtil util_grid_;
  std::vector<double> c_sig_f_per_m_;  // flat [layer * ny * nx + gy * nx + gx]
  std::vector<double> c_clk_f_per_m_;  // flat [layer * ny * nx + gy * nx + gx]
};

}  // namespace ecc_placeopt::parasitics
