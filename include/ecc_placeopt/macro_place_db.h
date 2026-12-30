#pragma once

/// @file macro_place_db.h
/// @brief dreamplace/macroPlaceDB.py, ECC backend, placement-only fields.
///
/// Ported: setup_rawdb (ECC branch), initialize_from_rawdb (geometry part),
/// initialize (update_macros, pin_density_inflation, set_routing_info,
/// scale, cell padding, target density, bins, fillers without fence regions)
/// and apply/write_placement_back. The with_sta import is in
/// macro_place_db_timing.h. Not ported and rejected at construction:
/// fence regions, OpenROAD/iEDA backends.
///
/// Arrays use the dtype macroPlaceDB uses (params.dtype float32 for geometry,
/// int32 for maps) and every float operation is done in that dtype, so the
/// tensors equal the Python ones bit for bit.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/macro_place_db_timing.h>
#include <ecc_placeopt/params.h>

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace python_interface {
struct PlaceDB;
struct PlaceDBTiming;
}

namespace ecc_placeopt_native { struct RoutingResourceSnapshot; }

namespace ecc_placeopt {

namespace ops {
struct PinPairWeights;
namespace native_gpugr { class NativeGPUGR; }
struct FastEgrAdapterState;
}
namespace flows { struct GRSizingSession; }
struct PlaceDataCollection;

class MacroPlaceDB {
 public:
  using Real = float;  // params.dtype == "float32"; float64 is rejected
  MacroPlaceDB();

  /// setup_rawdb + initialize_from_rawdb + initialize, from an already loaded
  /// ECC design. Updates params as Python does (shift/scale factor, padding,
  /// target density, bins, route_info_input). With params.with_sta, timing
  /// is the export of the active timing session for rawdb.
  void init_db(PlaceOptConfig& cfg, python_interface::PlaceDB& rawdb,
               const python_interface::PlaceDBTiming* timing = nullptr);
  void init_db(PlaceOptConfig& cfg, const python_interface::PlaceDB& rawdb,
               const python_interface::PlaceDBTiming* timing = nullptr);

  /// rebuild_from_pydb(pydb, "all") for the refreshed native session: restore
  /// the parameters init_db adjusted (_restore_topology_refresh_params),
  /// then initialize_from_rawdb and initialize again. Returns the summary.
  Params::Json rebuild(PlaceOptConfig& cfg, python_interface::PlaceDB& rawdb, const python_interface::PlaceDBTiming* timing);
  Params::Json rebuild(PlaceOptConfig& cfg, const python_interface::PlaceDB& rawdb, const python_interface::PlaceDBTiming* timing);

  /// Fast master-only incremental refresh after pure sizing commits: reloads
  /// unscaled coordinates/sizes/pin offsets from rawdb, updates resized instance
  /// cell/size/leakage/VT metadata and timing arc LUT mappings in-place, and
  /// re-runs initialize(cfg) without rebuilding nets/pins/CSRs/LUTs/iSTA.
  bool can_refresh_sizing_masters_in_place(const PlaceOptConfig& cfg) const;
  Params::Json refresh_sizing_masters_in_place(PlaceOptConfig& cfg, python_interface::PlaceDB& rawdb);
  Params::Json refresh_sizing_masters_in_place(PlaceOptConfig& cfg, const python_interface::PlaceDB& rawdb);
  int64_t topology_generation = 0;

  /// GP warm-start continuation seed and schedule state across mid-placement rebuilds.
  struct ContinuationSeed {
    std::vector<std::string> movable_node_names;
    std::vector<Real> movable_x;
    std::vector<Real> movable_y;
    std::vector<Real> filler_x;
    std::vector<Real> filler_y;
    std::map<std::string, std::array<double, 2>> fixed_positions;
    std::optional<double> overflow_reference_area;
  };
  struct WarmScheduleState {
    std::vector<double> density_weight;
  };
  std::optional<ContinuationSeed> pending_continuation_seed;
  std::optional<WarmScheduleState> pending_warm_schedule_state;
  std::string overflow_reference_mode = "initial";
  double overflow_reference_area = 0.0;

  int32_t num_movable_nodes() const { return num_physical_nodes - num_terminals - num_terminal_NIs; }
  int32_t num_nodes() const { return num_physical_nodes + num_filler_nodes; }
  int32_t num_nets() const { return static_cast<int32_t>(flat_net2pin_start_map.size()) - 1; }
  int32_t num_pins() const { return static_cast<int32_t>(pin2net_map.size()); }
  double width() const { return xh - xl; }
  double height() const { return yh - yl; }
  double area() const { return width() * height(); }

  /// apply(params, node_x, node_y) for place_only: unscale movable positions,
  /// round to DBU and write them to the ECC database. With macro_only, only
  /// the frozen macro candidates of the raw PlaceDB are committed
  /// (PyPlaceDB::writeMacroPlacementBack).
  void apply(const PlaceOptConfig& cfg, const std::vector<Real>& node_x, const std::vector<Real>& node_y);

  /// bin_centers(l, h, bin_size): centers of ceil((h - l) / bin_size) bins.
  std::vector<Real> bin_centers(double l, double h, double bin_size) const;

  /// Compute power-of-two GP bin counts (num_bins_x, num_bins_y) from movable
  /// cell geometry and placement region dimensions, capping extreme bin-to-cell
  /// ratios on sparse macro-dominated designs.
  static std::pair<int32_t, int32_t> compute_auto_bin_counts(double movable_area, int32_t movable_count,
                                                             double target_density, double width, double height);

  /// Sorted unique clock net indices in [0, num_nets()) derived from
  /// clock_net_names and STA clock_pins (net_eligibility.clock_net_ids).
  std::vector<int32_t> clock_net_ids() const;

  /// Nets connecting one top-level port directly to the PAD pin of a fixed cell.
  std::vector<int32_t> external_pad_net_ids() const;

  /// Bidirectional (INOUT/tristate) port nets identified from terminal-NI pins
  /// appearing in both STA start_points and end_points or from explicit
  /// INOUT/TRISTATE pin directions.
  std::vector<int32_t> bidirectional_port_net_ids() const;

  /// macroPlaceDB.apply_clock_net_weight_policy(cfg, restore_default_if_enabled).
  void apply_clock_net_weight_policy(const PlaceOptConfig& cfg, bool restore_default_if_enabled = false);

  /// macroPlaceDB._exclude_clock_nets_from_timing_arcs().
  void exclude_clock_nets_from_timing_arcs();

  /// Disable pre-CTS sizing on clock-network driver instances (e.g. combinational
  /// clock gates, clock buffers/inverters, and ICGs whose outputs drive clock nets)
  /// while preserving sizing eligibility on regular sequential and data-path cells.
  /// Returns the number of instances whose sizing eligibility was cleared.
  int64_t protect_clock_network_sizing();

  /// When timing metadata is loaded and rawdb.pin_direct contains non-direction
  /// tokens (e.g. legacy orientation strings such as "N_R0"/"FS_MX") or is
  /// empty, reconstruct canonical I/O directions ("INPUT"/"OUTPUT"/"INOUT")
  /// from Liberty arcs and timing connectivity.
  void reconstruct_pin_directions_from_timing();

  /// Returns true for orientations that vertically flip a cell (`y -> H - y`),
  /// i.e. `FS`/`FS_MX`/`MX` and `S`/`S_R180`/`R180`.
  static bool is_vertical_flip_orient(std::string_view orient);

  /// Return no parity when the SDK cannot confirm the supplied row geometry.
  static std::vector<uint8_t> validated_row_parity(
      const python_interface::PlaceDB& db, const ecc_placeopt_native::RoutingResourceSnapshot& snap);

  // counts
  int32_t num_physical_nodes = 0;
  int32_t num_terminals = 0;
  int32_t num_terminal_NIs = 0;
  int32_t num_place_blockages = 0;
  int32_t num_movable_pins = 0;
  int32_t num_filler_nodes = 0;
  int32_t num_movable_macros = 0;
  int32_t num_fixed_macros = 0;
  int32_t num_fixed_macro_excluded_place_blockages = 0;

  // node/pin/net geometry and maps
  std::vector<std::string> node_names;
  std::vector<std::string> node_master_names;
  std::vector<std::string> node_orient;
  /// Per-physical-node vertical-flip parity bit (1 for FS/MX/S/R180, 0 otherwise).
  std::vector<uint8_t> node_is_fs;
  /// Physical pin names in the same order as pin2node_map.  The Python
  /// endpoint artifacts identify seeds by name, so keep the raw PlaceDB
  /// snapshot alongside the native geometry maps.
  std::vector<std::string> pin_names;
  std::vector<std::string> pin_direct;
  std::vector<Real> node_x, node_y, node_size_x, node_size_y;
  std::vector<bool> node_is_hard_macro, macro_writeback_candidate;
  std::vector<int32_t> node2orig_node_map;
  std::vector<Real> pin_offset_x, pin_offset_y;
  std::vector<int32_t> pin2node_map, pin2net_map;
  std::vector<int32_t> flat_net2pin_map, flat_net2pin_start_map;
  std::vector<int32_t> flat_node2pin_map, flat_node2pin_start_map;
  std::vector<std::vector<int32_t>> node2pin_map;
  std::vector<Real> net_weights, net_weight_deltas, net_criticality, net_criticality_deltas;
  std::shared_ptr<ops::PinPairWeights> pin2pin_weights;
  std::shared_ptr<flows::GRSizingSession> gr_sizing;
  mutable std::shared_ptr<ops::native_gpugr::NativeGPUGR> native_gpugr;
  mutable std::shared_ptr<ops::FastEgrAdapterState> fast_egr_state;
  std::vector<std::string> net_names;

  // layout
  std::vector<Real> rows;  ///< num_rows x 4, row-major
  /// Per-row vertical-flip parity bit indexed by row_id = round((y - yl) / row_height).
  /// Empty when explicit row orientation metadata is unavailable (safe no-op).
  std::vector<uint8_t> row_is_fs;
  std::vector<Real> flat_region_boxes;
  std::vector<int32_t> flat_region_boxes_start;
  std::vector<int32_t> node2fence_region_map;
  std::vector<Real> m2_pg_rail_boxes, m2_pg_rail_density_boxes;  ///< n x 4, row-major
  bool m2_pg_rail_legalization_blockage_flag = false;
  bool m2_pa_refine_flag = false;
  // Python floats (double) in macroPlaceDB; only arrays are params.dtype.
  double xl = 0, yl = 0, xh = 0, yh = 0;
  int32_t origin_row_height = 0, origin_site_width = 0;
  double row_height = 0, site_width = 0;
  double total_fixed_node_area = 0, total_space_area = 0;
  double dbu = 0;
  double max_net_weight = 0;

  // macros (update_macros)
  std::vector<bool> movable_macro_mask, fixed_macro_mask, movable_macro_pins;
  std::vector<int64_t> movable_macro_idx, fixed_macro_idx;
  std::vector<double> is_pin_lower_x, is_pin_upper_x, is_pin_lower_y, is_pin_upper_y;
  double cell_padding_x = 0, bndry_padding_x = 0, bndry_padding_y = 0;

  // routing (initialize_from_rawdb routability import, set_routing_info).
  // With routability_opt_flag the capacities and fixed-cell demand come from
  // the ECC-Tools routability export; otherwise the layer lists are empty.
  // gpugr_context.sync_route_grid_to_autodmp later resizes the grid counts.
  int32_t num_routing_grids_x = 0, num_routing_grids_y = 0, num_routing_layers = 0;
  double routing_grid_xl = 0, routing_grid_yl = 0, routing_grid_xh = 0, routing_grid_yh = 0;
  double routing_V = 0, routing_H = 0;
  std::vector<Real> macro_util_V, macro_util_H;
  std::vector<Real> unit_horizontal_capacities, unit_vertical_capacities;  ///< per routing layer
  std::vector<Real> min_wire_widths, min_wire_spacings;
  Real unit_horizontal_capacity = 0, unit_vertical_capacity = 0;  ///< np.float32 sums
  std::vector<Real> initial_horizontal_demand_map, initial_vertical_demand_map;  ///< grids_x x grids_y
  /// routing_grid_size_x/y properties
  double routing_grid_size_x() const { return (routing_grid_xh - routing_grid_xl) / num_routing_grids_x; }
  double routing_grid_size_y() const { return (routing_grid_yh - routing_grid_yl) / num_routing_grids_y; }
  /// placedb.clock_net_names (PyPlaceDB.clock_net_names)
  std::vector<std::string> clock_net_names;
  /// placedb.cooptimization_geometry: the S5B1 owner's data collection; the
  /// routed lower-left positions keep inflated cells centered.
  const PlaceDataCollection* cooptimization_geometry = nullptr;

  // area, bins, fillers (initialize)
  double total_movable_node_area = 0;                     ///< float(np.sum(...))
  Real total_movable_macro_area = 0, total_movable_cell_area = 0;  ///< np.float32
  double total_filler_node_area = 0;
  double filler_size_x = 0, filler_size_y = 0;
  int32_t num_bins_x = 0, num_bins_y = 0;
  double bin_size_x = 0, bin_size_y = 0;
  std::vector<Real> bin_center_x, bin_center_y;

  /// The params.with_sta arrays of initialize_from_rawdb.
  std::optional<MacroPlaceDBTiming> timing;
  double r_unit = 0, c_unit = 0;

  /// The raw PlaceDB this database was built from (rawdb.pydb).
  const python_interface::PlaceDB* rawdb() const { return rawdb_; }
  python_interface::PlaceDB* mutable_rawdb() const { return mutable_rawdb_; }
  const python_interface::PlaceDBTiming* rawdb_timing() const { return rawdb_timing_; }
  Params::Json last_sizing_writeback_summary;

 private:
  struct RefreshParamBaseline {
    std::array<double, 2> shift_factor{0.0, 0.0};
    double scale_factor = 1.0;
    double macro_halo_x = 0.0, macro_halo_y = 0.0;
    double macro_pin_halo_x = 0.0, macro_pin_halo_y = 0.0;
    double cell_padding_x = 0.0;
    int64_t cell_padding_sites = 0;
    bool single_side_cell_padding_flag = false;
    double bndry_padding_x = 0.0, bndry_padding_y = 0.0;
    double target_density = 0.4;
    std::string route_info_input = "default";
    int32_t num_bins_x = 256, num_bins_y = 256;
    bool macro_place_flag = false;
  };
  void init_db_impl(PlaceOptConfig& cfg, const python_interface::PlaceDB& rawdb,
                    python_interface::PlaceDB* mutable_rawdb, const python_interface::PlaceDBTiming* timing);
  void restore_refresh_baseline(PlaceOptConfig& cfg) const;
  void initialize_from_rawdb(PlaceOptConfig& cfg, const python_interface::PlaceDB& rawdb);
  void infer_ecc_place_blockages(const PlaceOptConfig& cfg);
  void populate_row_and_node_parity_from_rawdb(const python_interface::PlaceDB& rawdb);
  void initialize(PlaceOptConfig& cfg);
  void update_macros(PlaceOptConfig& cfg);
  void set_routing_info(const std::string& route_file);
  void scale(double shift_x, double shift_y, double scale_factor);
  void apply_cell_padding(PlaceOptConfig& cfg);
  PlacementSizingMode placement_sizing_mode_ = PlacementSizingMode::PlaceOnly;
  std::vector<int32_t> native_cell_ids_;
  std::vector<double> unscaled_node_x_, unscaled_node_y_;
  const python_interface::PlaceDB* rawdb_ = nullptr;
  python_interface::PlaceDB* mutable_rawdb_ = nullptr;
  const python_interface::PlaceDBTiming* rawdb_timing_ = nullptr;
  float timing_scale_factor_ = 1.0f;
  std::optional<RefreshParamBaseline> refresh_param_baseline_;
};

}  // namespace ecc_placeopt
