#include <ecc_placeopt/runtime_profile.h>
// Port of dreamplace/macroPlaceDB.py, ECC backend, placement-only fields:
//   setup_rawdb (ECC branch)                 macroPlaceDB.py:748-816
//   initialize_from_rawdb (geometry part)    macroPlaceDB.py:4450-4641
//   initialize                               macroPlaceDB.py:5105-5555
//   update_macros                            macroPlaceDB.py:5846-5987
//   set_routing_info / crop_to_site / scale  macroPlaceDB.py:5579-5630, 537-643
//   _apply_cell_padding                      macroPlaceDB.py:5632-5706
//   apply / write_placement_back (place_only, macro_only)
//                                            macroPlaceDB.py:6110-6114, 6197-6234
// Float arithmetic is done in float32 where NumPy keeps float32 (arrays and
// np.float32 scalars) and in double where Python uses float, so results are
// bit-identical to the Python baseline.

#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/timing_net_weighting/net_weighting.h>
#include <ecc_placeopt/numpy_compat.h>

#include "PlaceDB.h"
#include "PlaceoptSession.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ecc_placeopt {

using Json = Params::Json;
using Real = MacroPlaceDB::Real;

namespace {

constexpr double kMaxMovableUtilization = 0.99;        // MAX_MOVABLE_UTILIZATION
constexpr double kMaxLegalizationUtilization = 1.00;   // MAX_LEGALIZATION_UTILIZATION

double resolve_max_movable_utilization(const PlaceOptConfig& cfg) {
  return cfg.gp.global_place_flag ? kMaxMovableUtilization : kMaxLegalizationUtilization;
}

[[noreturn]] void unsupported(const std::string& what) {
  throw std::runtime_error("ecc-placeopt: " + what + " is not migrated yet");
}

std::vector<Real> rect_rows(const std::vector<python_interface::PlaceDB::Rect>& rects) {
  std::vector<Real> out;
  out.reserve(rects.size() * 4);
  for (const auto& r : rects) {
    for (int k = 0; k < 4; ++k) out.push_back(static_cast<Real>(r[k]));
  }
  return out;
}

}  // namespace

MacroPlaceDB::MacroPlaceDB() : pin2pin_weights(std::make_shared<ops::PinPairWeights>()) {}

bool MacroPlaceDB::is_vertical_flip_orient(std::string_view orient) {
  return orient == "FS" || orient == "FS_MX" || orient == "MX"
      || orient == "S" || orient == "S_R180" || orient == "R180";
}

void MacroPlaceDB::populate_row_and_node_parity_from_rawdb(const python_interface::PlaceDB& db) {
  node_orient = db.node_orient;
  node_is_fs.assign(static_cast<std::size_t>(std::max<int32_t>(0, num_physical_nodes)), 0);
  const std::size_t n_orient = std::min(node_is_fs.size(), db.node_orient.size());
  for (std::size_t i = 0; i < n_orient; ++i) {
    node_is_fs[i] = is_vertical_flip_orient(db.node_orient[i]) ? 1 : 0;
  }

  row_is_fs.clear();
  if (db.rows.empty() || !ecc_placeopt_native::hasActiveDesign()) return;
  row_is_fs = validated_row_parity(db, ecc_placeopt_native::queryRoutingResourceSnapshot());
}

std::vector<uint8_t> MacroPlaceDB::validated_row_parity(
    const python_interface::PlaceDB& db, const ecc_placeopt_native::RoutingResourceSnapshot& snap) {
  if (db.site_width <= 0 || db.row_height <= 0 || db.yh <= db.yl || db.rows.empty() ||
      !snap.valid || !snap.has_die || snap.rows.size() != db.rows.size() ||
      (db.dbu && snap.dbu_per_micron && db.dbu != static_cast<int32_t>(snap.dbu_per_micron))) {
    return {};
  }
  // An omitted DEF DO ... BY ... leaves both site counts at -1 (one site).
  auto valid_count = [](int64_t count) { return count == -1 || count > 0; };
  for (const auto& row : snap.rows) {
    if (row.orient_def < 0 || row.orient_def > 7 ||
        !valid_count(row.num_x) || !valid_count(row.num_y)) return {};
  }

  // Row snapshots lack site dimensions. Use SDK bounding boxes, including rotated
  // and single-site rows, independently of the caller's placement geometry.
  std::vector<std::pair<int64_t, uint8_t>> sorted_rows;
  sorted_rows.reserve(snap.rows.size());
  std::pair<int64_t, uint8_t> last_row;
  try {
    const auto ref = ecc_placeopt_native::buildPlaceDB({});
    auto matches = [](int64_t a, int64_t b) { return std::abs(a - b) <= 1; };
    if (ref.rows.size() != db.rows.size() || !matches(ref.site_width, db.site_width) ||
        !matches(ref.row_height, db.row_height)) return {};
    for (std::size_t i = 0; i < ref.rows.size(); ++i) {
      const auto& row = snap.rows[i];
      const auto& bounds = ref.rows[i];
      if (!matches(row.orig_x, bounds[0]) || !matches(row.orig_y, bounds[1])) return {};
      for (int k = 0; k < 4; ++k) {
        if (!matches(bounds[k], db.rows[i][k])) return {};
      }
      // SDK writeback indexes only DEF origins, even for vertical arrays.
      // Above the last origin it uses the first row at the maximum Y.
      const uint8_t flip_y = row.orient_def == 2 || row.orient_def == 6;
      sorted_rows.emplace_back(row.orig_y, flip_y);
      if (i == 0 || row.orig_y > last_row.first) last_row = sorted_rows.back();
    }
  } catch (...) {
    // An incomplete active design may have rows but no exportable core yet.
    return {};
  }

  std::stable_sort(sorted_rows.begin(), sorted_rows.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  const int64_t num_rows = std::llround((static_cast<double>(db.yh) - db.yl) / db.row_height);
  if (num_rows <= 0) return {};

  std::vector<uint8_t> parity(static_cast<std::size_t>(num_rows));
  for (int64_t r = 0; r < num_rows; ++r) {
    const int64_t target_y = db.yl + r * db.row_height;
    auto it = std::lower_bound(sorted_rows.begin(), sorted_rows.end(), target_y,
                               [](const auto& entry, int64_t y) { return entry.first < y; });
    parity[static_cast<std::size_t>(r)] = it == sorted_rows.end() ? last_row.second : it->second;
  }
  return parity;
}

void MacroPlaceDB::init_db(PlaceOptConfig& cfg, python_interface::PlaceDB& rawdb,
                           const python_interface::PlaceDBTiming* timing_export) {
  init_db_impl(cfg, rawdb, &rawdb, timing_export);
}

void MacroPlaceDB::init_db(PlaceOptConfig& cfg, const python_interface::PlaceDB& rawdb,
                           const python_interface::PlaceDBTiming* timing_export) {
  init_db_impl(cfg, rawdb, nullptr, timing_export);
}

void MacroPlaceDB::init_db_impl(PlaceOptConfig& cfg, const python_interface::PlaceDB& rawdb,
                                python_interface::PlaceDB* mutable_rawdb,
                                const python_interface::PlaceDBTiming* timing_export) {
  ECC_PLACEOPT_PROFILE_SCOPE("database.initialize");
  rawdb_ = &rawdb;
  mutable_rawdb_ = mutable_rawdb;
  rawdb_timing_ = timing_export;
  timing_scale_factor_ = 1.0f;
  if (cfg.io.dtype != "float32") unsupported("dtype " + cfg.io.dtype);
  if (cfg.io.place_io_engine != PlaceIoEngine::Ecc) unsupported(std::string("place_io_engine ") + to_string(cfg.io.place_io_engine));
  if (cfg.routability.modularity_inflation_flag) unsupported("modularity inflation");
  placement_sizing_mode_ = cfg.discrete.placement_sizing_mode;
  if (!refresh_param_baseline_) {
    refresh_param_baseline_ = RefreshParamBaseline{
        cfg.geometry.shift_factor,   cfg.geometry.scale_factor,  cfg.geometry.macro_halo_x,
        cfg.geometry.macro_halo_y,   cfg.geometry.macro_pin_halo_x, cfg.geometry.macro_pin_halo_y,
        cfg.geometry.cell_padding_x, cfg.geometry.cell_padding_sites, cfg.geometry.single_side_cell_padding_flag,
        cfg.geometry.bndry_padding_x, cfg.geometry.bndry_padding_y,
        cfg.geometry.target_density, cfg.io.route_info_input,    cfg.geometry.num_bins_x,
        cfg.geometry.num_bins_y,     cfg.gp.macro_place_flag};
  }
  initialize_from_rawdb(cfg, rawdb);
  if (cfg.timing.with_sta) {
    if (timing_export == nullptr) throw std::invalid_argument("with_sta requires the placement timing export");
    timing = MacroPlaceDBTiming::from_rawdb(rawdb, *timing_export);
    {
      const int64_t du_masked = timing->apply_liberty_dont_use(
          cfg.io.design_inputs.lib_paths, cfg.discrete.s5b1_cone_opt_dont_use);
      if (du_masked > 0) {
        std::clog << "MacroPlaceDBTiming masked " << du_masked
                  << " Liberty/config dont_use cell masters from GP sizing\n";
      }
    }
    reconstruct_pin_directions_from_timing();
    for (const auto& extra_clk : timing->extra_clock_net_names) {
      if (std::find(clock_net_names.begin(), clock_net_names.end(), extra_clk) == clock_net_names.end()) {
        clock_net_names.push_back(extra_clk);
      }
    }
    (void)protect_clock_network_sizing();
    exclude_clock_nets_from_timing_arcs();
    native_cell_ids_ = timing->inst_cell_id.data;
    if (cfg.timing.timing_hold_enabled) {
      timing->hold_timing_data = ops::read_hold_timing_schema(rawdb, *timing_export, timing->sparse_min_timing_view);
    }
    r_unit = timing->r_unit;
    c_unit = timing->c_unit;
  }
  apply_clock_net_weight_policy(cfg, /*restore_default_if_enabled=*/true);
  initialize(cfg);
}

void MacroPlaceDB::restore_refresh_baseline(PlaceOptConfig& cfg) const {
  if (!refresh_param_baseline_) return;
  const auto& b = *refresh_param_baseline_;
  cfg.geometry.shift_factor = b.shift_factor;
  cfg.geometry.scale_factor = b.scale_factor;
  cfg.geometry.macro_halo_x = b.macro_halo_x;
  cfg.geometry.macro_halo_y = b.macro_halo_y;
  cfg.geometry.macro_pin_halo_x = b.macro_pin_halo_x;
  cfg.geometry.macro_pin_halo_y = b.macro_pin_halo_y;
  cfg.geometry.cell_padding_x = b.cell_padding_x;
  cfg.geometry.cell_padding_sites = b.cell_padding_sites;
  cfg.geometry.single_side_cell_padding_flag = b.single_side_cell_padding_flag;
  cfg.geometry.bndry_padding_x = b.bndry_padding_x;
  cfg.geometry.bndry_padding_y = b.bndry_padding_y;
  cfg.geometry.target_density = b.target_density;
  cfg.io.route_info_input = b.route_info_input;
  cfg.geometry.num_bins_x = b.num_bins_x;
  cfg.geometry.num_bins_y = b.num_bins_y;
  cfg.gp.macro_place_flag = b.macro_place_flag;
}

void MacroPlaceDB::initialize_from_rawdb(PlaceOptConfig& cfg, const python_interface::PlaceDB& db) {
  num_physical_nodes = db.num_nodes;
  num_terminals = db.num_terminals;
  num_terminal_NIs = db.num_terminal_NIs;
  num_place_blockages = 0;

  m2_pg_rail_legalization_blockage_flag = cfg.gp.m2_pg_rail_legalization_blockage_flag;
  m2_pa_refine_flag = cfg.gp.m2_pa_refine_flag;
  m2_pg_rail_density_boxes = rect_rows(db.m2_pg_rail_density_boxes);
  for (std::size_t i = 0; i < m2_pg_rail_density_boxes.size(); i += 4) {
    if (m2_pg_rail_density_boxes[i + 2] <= m2_pg_rail_density_boxes[i] || m2_pg_rail_density_boxes[i + 3] <= m2_pg_rail_density_boxes[i + 1]) {
      throw std::invalid_argument("m2_pg_rail_density_boxes must contain positive-width and positive-height [xl, yl, xh, yh] rectangles");
    }
  }
  if (m2_pa_refine_flag) {
    m2_pg_rail_boxes = rect_rows(db.m2_pg_rail_boxes);
  }

  node_names = db.node_names;
  node_master_names = db.node_master_names;
  pin_names = db.pin_names;
  pin_direct = db.pin_direct;
  node_x.assign(db.node_x.begin(), db.node_x.end());
  node_y.assign(db.node_y.begin(), db.node_y.end());
  unscaled_node_x_.assign(db.node_x.begin(), db.node_x.end());
  unscaled_node_y_.assign(db.node_y.begin(), db.node_y.end());
  node_size_x.assign(db.node_size_x.begin(), db.node_size_x.end());
  node_size_y.assign(db.node_size_y.begin(), db.node_size_y.end());
  node_is_hard_macro = db.node_is_hard_macro;
  macro_writeback_candidate = db.macro_writeback_candidate;
  if (node_is_hard_macro.size() != static_cast<std::size_t>(num_physical_nodes)
      || macro_writeback_candidate.size() != static_cast<std::size_t>(num_physical_nodes)) {
    throw std::invalid_argument("Native macro masks must align with DreamPlace nodes");
  }
  node2orig_node_map.assign(db.node2orig_node_map.begin(), db.node2orig_node_map.end());
  infer_ecc_place_blockages(cfg);
  pin_offset_x.assign(db.pin_offset_x.begin(), db.pin_offset_x.end());
  pin_offset_y.assign(db.pin_offset_y.begin(), db.pin_offset_y.end());
  net_names = db.net_names;
  clock_net_names = db.clock_net_names;
  flat_net2pin_map = db.flat_net2pin_map;
  flat_net2pin_start_map = db.flat_net2pin_start_map;
  net_weights.assign(db.net_weights.begin(), db.net_weights.end());
  net_weight_deltas.assign(net_names.size(), 0.0f);
  net_criticality.assign(net_names.size(), 0.0f);
  net_criticality_deltas.assign(net_names.size(), 0.0f);
  node2pin_map = db.node2pin_map;
  flat_node2pin_map = db.flat_node2pin_map;
  flat_node2pin_start_map = db.flat_node2pin_start_map;
  pin2node_map = db.pin2node_map;
  pin2net_map = db.pin2net_map;
  rows = rect_rows(db.rows);
  if (!db.regions.empty()) unsupported("fence regions");
  flat_region_boxes = rect_rows(db.flat_region_boxes);
  flat_region_boxes_start = db.flat_region_boxes_start;
  node2fence_region_map = db.node2fence_region_map;
  xl = db.xl;  // float(pydb.xl)
  yl = db.yl;
  xh = db.xh;
  yh = db.yh;
  origin_row_height = db.row_height;
  origin_site_width = db.site_width;
  row_height = db.row_height;
  site_width = db.site_width;
  num_movable_pins = db.num_movable_pins;
  total_fixed_node_area = db.total_fixed_node_area;
  total_space_area = db.total_space_area;

  // PlaceIOFunction.read passes int(getattr(params, "route_num_bins_x", 512) or 512)
  // and with_routability = routability_opt_flag. PyPlaceDB keeps those grid
  // counts, so initialize_from_rawdb takes the `if pydb.num_routing_grids_x:`
  // branch. Without routability the routing box stays 0 and the layer lists
  // are empty.
  num_routing_grids_x = cfg.routability.route_num_bins_x != 0 ? cfg.routability.route_num_bins_x : 512;
  num_routing_grids_y = cfg.routability.route_num_bins_y != 0 ? cfg.routability.route_num_bins_y : 512;
  const std::size_t num_grids = static_cast<std::size_t>(num_routing_grids_x) * num_routing_grids_y;
  unit_horizontal_capacities.clear();
  unit_vertical_capacities.clear();
  min_wire_widths.clear();
  min_wire_spacings.clear();
  initial_horizontal_demand_map.assign(num_grids, 0.0f);
  initial_vertical_demand_map.assign(num_grids, 0.0f);
  routing_grid_xl = 0;
  routing_grid_yl = 0;
  routing_grid_xh = 0;
  routing_grid_yh = 0;
  if (cfg.routability.routability_opt_flag) {
    const auto r = ecc_placeopt_native::buildPlaceDBRoutability(db, num_routing_grids_x, num_routing_grids_y);
    routing_grid_xl = r.routing_grid_xl;
    routing_grid_yl = r.routing_grid_yl;
    routing_grid_xh = r.routing_grid_xh;
    routing_grid_yh = r.routing_grid_yh;
    for (double v : r.unit_horizontal_capacities) unit_horizontal_capacities.push_back(static_cast<Real>(v));
    for (double v : r.unit_vertical_capacities) unit_vertical_capacities.push_back(static_cast<Real>(v));
    for (int32_t v : r.min_wire_widths) min_wire_widths.push_back(static_cast<Real>(v));
    for (int32_t v : r.min_wire_spacings) min_wire_spacings.push_back(static_cast<Real>(v));
    auto layer_sum = [&](const std::vector<int32_t>& flat, std::vector<Real>& out) {
      if (flat.size() % num_grids != 0) throw std::invalid_argument("routability demand map does not match the routing grid");
      for (std::size_t base = 0; base < flat.size(); base += num_grids) {
        for (std::size_t i = 0; i < num_grids; ++i) out[i] += static_cast<Real>(flat[base + i]);
      }
    };
    layer_sum(r.initial_horizontal_demand_map, initial_horizontal_demand_map);
    layer_sum(r.initial_vertical_demand_map, initial_vertical_demand_map);
  }
  num_routing_layers = static_cast<int32_t>(unit_horizontal_capacities.size());
  unit_horizontal_capacity = unit_horizontal_capacities.empty() ? 0.0f : numpy::pairwise_sum(unit_horizontal_capacities);
  unit_vertical_capacity = unit_vertical_capacities.empty() ? 0.0f : numpy::pairwise_sum(unit_vertical_capacities);

  max_net_weight = cfg.geometry.max_net_weight;
  dbu = db.dbu;
  populate_row_and_node_parity_from_rawdb(db);
}

void MacroPlaceDB::infer_ecc_place_blockages(const PlaceOptConfig& cfg) {
  num_place_blockages = 0;
  if (cfg.io.place_io_engine != PlaceIoEngine::Ecc || num_terminals <= 0) return;
  const int32_t fixed_start = num_movable_nodes();
  const int32_t fixed_end = fixed_start + num_terminals;
  if (fixed_start < 0 || fixed_end <= fixed_start ||
      static_cast<std::size_t>(fixed_end) > node2orig_node_map.size()) {
    return;
  }
  int32_t trailing_blockages = 0;
  for (int32_t r = num_terminals - 1; r >= 0; --r) {
    if (node2orig_node_map[static_cast<std::size_t>(fixed_start + r)] < 0) {
      ++trailing_blockages;
    } else {
      break;
    }
  }
  if (trailing_blockages > 0) {
    if (trailing_blockages > num_terminals) {
      throw std::runtime_error("Invalid ECC placement blockage bookkeeping: num_place_blockages exceeds num_terminals");
    }
    num_place_blockages = trailing_blockages;
    std::clog << "Inferred ECC num_place_blockages=" << num_place_blockages
              << " from trailing synthetic fixed terminals (node2orig_node_map < 0)\n";
  }
}

namespace {

/// crop_to_site for a Python scalar: site * np.ceil/floor/round(v / site) -> np.float64
double crop_scalar(double v, double unit, const char* mode) {
  double q = v / unit;
  double r = std::string(mode) == "up" ? std::ceil(q) : std::string(mode) == "down" ? std::floor(q) : std::nearbyint(q);
  return unit * r;
}

/// crop_to_site for a float32 array element: float32(site) * ceil(v / float32(site))
Real crop_array(Real v, double unit) {
  const Real u = static_cast<Real>(unit);
  return u * std::ceil(v / u);
}

}  // namespace

void MacroPlaceDB::update_macros(PlaceOptConfig& cfg) {
  const int32_t nm = num_movable_nodes();
  const double area_threshold = 10;
  const double height_threshold = 2;
  std::vector<Real> node_areas(node_size_x.size());
  for (std::size_t i = 0; i < node_areas.size(); ++i) node_areas[i] = node_size_x[i] * node_size_y[i];
  const Real movable_mean_area = numpy::pairwise_sum(node_areas.data(), nm) / static_cast<Real>(nm);
  const Real movable_min_height = *std::min_element(node_size_y.begin(), node_size_y.begin() + nm);
  const Real mean_area = movable_mean_area * static_cast<Real>(area_threshold);
  const Real height_limit = movable_min_height * static_cast<Real>(height_threshold);
  const bool macro_only = cfg.gp.macro_only;

  movable_macro_mask.assign(nm, false);
  for (int32_t i = 0; i < nm; ++i) {
    movable_macro_mask[i] = macro_only ? macro_writeback_candidate[i]
                                       : (node_areas[i] > mean_area && node_size_y[i] > height_limit);
  }
  movable_macro_idx.clear();
  for (int32_t i = 0; i < nm; ++i) {
    if (movable_macro_mask[i]) movable_macro_idx.push_back(i);
  }
  num_movable_macros = static_cast<int32_t>(movable_macro_idx.size());
  movable_macro_pins.assign(pin2node_map.size(), false);
  for (std::size_t p = 0; p < pin2node_map.size(); ++p) {
    int32_t node = pin2node_map[p];
    movable_macro_pins[p] = node >= 0 && node < nm && movable_macro_mask[node];
  }

  fixed_macro_mask.assign(num_terminals, false);
  for (int32_t r = 0; r < num_terminals; ++r) {
    const int32_t i = nm + r;
    fixed_macro_mask[r] = macro_only ? node_is_hard_macro[i] : (node_areas[i] > mean_area && node_size_y[i] > height_limit);
  }
  // Exclude trailing synthetic placement blockages (e.g. macro halos and no-row
  // keepouts) from fixed_macro_mask so downstream routing models do not treat
  // placement-only blockages as solid metal macro obstructions.
  const int32_t clamped_blockages = std::clamp(num_place_blockages, 0, num_terminals);
  const int32_t real_fixed_end = num_terminals - clamped_blockages;
  int32_t excluded_place_blockages = 0;
  for (int32_t r = real_fixed_end; r < num_terminals; ++r) {
    if (fixed_macro_mask[r]) {
      ++excluded_place_blockages;
      fixed_macro_mask[r] = false;
    }
  }
  num_fixed_macro_excluded_place_blockages = excluded_place_blockages;
  fixed_macro_idx.clear();
  for (int32_t r = 0; r < num_terminals; ++r) {
    if (fixed_macro_mask[r]) fixed_macro_idx.push_back(nm + r);
  }
  num_fixed_macros = static_cast<int32_t>(fixed_macro_idx.size());
  // _dump_fixed_macro_mask_debug writes a debug log/CSV only; not migrated.

  std::vector<Real> mean_x, mean_y;
  for (int64_t macro_id : movable_macro_idx) {
    const auto& pins = node2pin_map[macro_id];
    if (!pins.empty()) {
      std::vector<Real> ox, oy;
      for (int32_t pin : pins) {
        ox.push_back(pin_offset_x[pin]);
        oy.push_back(pin_offset_y[pin]);
      }
      mean_x.push_back(numpy::pairwise_sum(ox) / static_cast<Real>(ox.size()));
      mean_y.push_back(numpy::pairwise_sum(oy) / static_cast<Real>(oy.size()));
    } else {
      mean_x.push_back(static_cast<Real>(0.5) * node_size_x[macro_id]);
      mean_y.push_back(static_cast<Real>(0.5) * node_size_y[macro_id]);
    }
  }
  const std::size_t nmac = movable_macro_idx.size();
  is_pin_lower_x.assign(nmac, 0.0);
  is_pin_upper_x.assign(nmac, 0.0);
  is_pin_lower_y.assign(nmac, 0.0);
  is_pin_upper_y.assign(nmac, 0.0);
  for (std::size_t k = 0; k < nmac; ++k) {
    const int64_t m = movable_macro_idx[k];
    is_pin_lower_x[k] = mean_x[k] <= static_cast<Real>(0.1) * node_size_x[m];
    is_pin_upper_x[k] = mean_x[k] >= static_cast<Real>(0.9) * node_size_x[m];
    is_pin_lower_y[k] = mean_y[k] <= static_cast<Real>(0.1) * node_size_y[m];
    is_pin_upper_y[k] = mean_y[k] >= static_cast<Real>(0.9) * node_size_y[m];
  }

  bndry_padding_x = cfg.geometry.bndry_padding_x;
  bndry_padding_y = cfg.geometry.bndry_padding_y;

  cfg.geometry.macro_halo_x = crop_scalar(cfg.geometry.macro_halo_x, site_width, "up");
  cfg.geometry.macro_halo_y = crop_scalar(cfg.geometry.macro_halo_y, row_height, "up");
  cfg.geometry.macro_pin_halo_x = crop_scalar(cfg.geometry.macro_pin_halo_x, site_width, "up");
  cfg.geometry.macro_pin_halo_y = crop_scalar(cfg.geometry.macro_pin_halo_y, row_height, "up");
  cfg.geometry.cell_padding_x = crop_scalar(cfg.geometry.cell_padding_x, site_width, "up");
  cell_padding_x = cfg.geometry.cell_padding_x;
  for (int64_t m : movable_macro_idx) {
    node_size_x[m] = crop_array(node_size_x[m], site_width);
    node_size_y[m] = crop_array(node_size_y[m], row_height);
  }

  const double halo_x = cfg.geometry.macro_halo_x;
  const double halo_y = cfg.geometry.macro_halo_y;
  if (halo_x > 0 && halo_y >= 0) {
    for (int64_t m : movable_macro_idx) {
      node_size_x[m] = static_cast<Real>(node_size_x[m] + 2 * halo_x);
      node_size_y[m] = static_cast<Real>(node_size_y[m] + 2 * halo_y);
      if (static_cast<std::size_t>(m) < unscaled_node_x_.size()) {
        unscaled_node_x_[m] -= halo_x;
        unscaled_node_y_[m] -= halo_y;
        node_x[m] = static_cast<Real>(unscaled_node_x_[m]);
        node_y[m] = static_cast<Real>(unscaled_node_y_[m]);
      } else {
        node_x[m] = static_cast<Real>(node_x[m] - halo_x);
        node_y[m] = static_cast<Real>(node_y[m] - halo_y);
      }
    }
    for (std::size_t p = 0; p < pin2node_map.size(); ++p) {
      if (movable_macro_pins[p]) {
        pin_offset_x[p] = static_cast<Real>(pin_offset_x[p] + halo_x);
        pin_offset_y[p] = static_cast<Real>(pin_offset_y[p] + halo_y);
      }
    }
  }
  const double pin_halo_x = cfg.geometry.macro_pin_halo_x;
  const double pin_halo_y = cfg.geometry.macro_pin_halo_y;
  if (pin_halo_x >= 0) {
    for (std::size_t k = 0; k < nmac; ++k) {
      const int64_t m = movable_macro_idx[k];
      node_size_x[m] = static_cast<Real>(node_size_x[m] + (is_pin_lower_x[k] * pin_halo_x + is_pin_upper_x[k] * pin_halo_x));
      node_size_y[m] = static_cast<Real>(node_size_y[m] + (is_pin_lower_y[k] * pin_halo_y + is_pin_upper_y[k] * pin_halo_y));
      if (static_cast<std::size_t>(m) < unscaled_node_x_.size()) {
        unscaled_node_x_[m] -= is_pin_lower_x[k] * pin_halo_x;
        unscaled_node_y_[m] -= is_pin_lower_y[k] * pin_halo_y;
        node_x[m] = static_cast<Real>(unscaled_node_x_[m]);
        node_y[m] = static_cast<Real>(unscaled_node_y_[m]);
      } else {
        node_x[m] = static_cast<Real>(node_x[m] - is_pin_lower_x[k] * pin_halo_x);
        node_y[m] = static_cast<Real>(node_y[m] - is_pin_lower_y[k] * pin_halo_y);
      }
    }
    // pin_offset[movable_macro_pins] += is_pin_lower[np.where(macro_pin_list ==
    // movable_macro_idx[:, None])[0]] * halo: the selected pins (pin-id order)
    // receive the match list (macro-major order) positionally, as in Python.
    std::vector<std::size_t> selected;
    std::vector<int32_t> macro_pin_list;
    for (std::size_t p = 0; p < pin2node_map.size(); ++p) {
      if (movable_macro_pins[p]) {
        selected.push_back(p);
        macro_pin_list.push_back(pin2node_map[p]);
      }
    }
    std::vector<std::size_t> match_macro;
    for (std::size_t k = 0; k < nmac; ++k) {
      for (int32_t node : macro_pin_list) {
        if (node == movable_macro_idx[k]) match_macro.push_back(k);
      }
    }
    if (match_macro.size() != selected.size()) {
      throw std::runtime_error("macro pin halo: operands could not be broadcast together");
    }
    for (std::size_t j = 0; j < selected.size(); ++j) {
      pin_offset_x[selected[j]] = static_cast<Real>(pin_offset_x[selected[j]] + is_pin_lower_x[match_macro[j]] * pin_halo_x);
      pin_offset_y[selected[j]] = static_cast<Real>(pin_offset_y[selected[j]] + is_pin_lower_y[match_macro[j]] * pin_halo_y);
    }
  }
}

void MacroPlaceDB::set_routing_info(const std::string& route_file) {
  routing_V = 10 * area() / (100 * site_width);  // default: 10 layers and pitch is 100x site width
  routing_H = 10 * area() / (100 * site_width);
  macro_util_V.assign(num_movable_macros + num_fixed_macros, 0.0f);
  macro_util_H.assign(num_movable_macros + num_fixed_macros, 0.0f);
  std::vector<std::pair<std::string, std::pair<double, double>>> macros_routing;
  if (std::filesystem::is_regular_file(route_file)) {
    std::ifstream stream(route_file);
    std::string line;
    while (std::getline(stream, line)) {
      std::istringstream fields(line);
      std::vector<std::string> tokens;
      for (std::string token; fields >> token;) tokens.push_back(token);
      if (tokens.size() == 2) {
        routing_V = std::stod(tokens[0]);
        routing_H = std::stod(tokens[1]);
      } else if (tokens.size() == 3) {
        bool replaced = false;
        for (auto& entry : macros_routing) {
          if (entry.first == tokens[0]) {
            entry.second = {std::stod(tokens[1]), std::stod(tokens[2])};
            replaced = true;
          }
        }
        if (!replaced) macros_routing.push_back({tokens[0], {std::stod(tokens[1]), std::stod(tokens[2])}});
      }
    }
  }
  if (!macros_routing.empty()) {
    std::vector<int64_t> macro_indexes = movable_macro_idx;
    macro_indexes.insert(macro_indexes.end(), fixed_macro_idx.begin(), fixed_macro_idx.end());
    for (const auto& [name, util] : macros_routing) {
      auto it = std::find(node_names.begin(), node_names.end(), name);
      if (it == node_names.end()) throw std::out_of_range(name);
      const int64_t node_id = it - node_names.begin();
      for (std::size_t k = 0; k < macro_indexes.size(); ++k) {
        if (macro_indexes[k] == node_id) {
          macro_util_V[k] = static_cast<Real>(util.first);
          macro_util_H[k] = static_cast<Real>(util.second);
        }
      }
    }
  }
  routing_grid_xl = xl;
  routing_grid_yl = yl;
  routing_grid_xh = xh;
  routing_grid_yh = yh;
}

void MacroPlaceDB::scale(double shift_x, double shift_y, double scale_factor) {
  // Compute shifted/scaled coordinates in double before narrowing to float32
  // so large dies (> 2^24 DBU) do not suffer catastrophic cancellation or ULP
  // drift during (coord - shift) * scale_factor.
  const Real sf = static_cast<Real>(scale_factor);
  for (std::size_t i = 0; i < node_x.size(); ++i) {
    const double vx = (i < unscaled_node_x_.size()) ? unscaled_node_x_[i] : static_cast<double>(node_x[i]);
    node_x[i] = static_cast<Real>((vx - shift_x) * scale_factor);
  }
  for (std::size_t i = 0; i < node_y.size(); ++i) {
    const double vy = (i < unscaled_node_y_.size()) ? unscaled_node_y_[i] : static_cast<double>(node_y[i]);
    node_y[i] = static_cast<Real>((vy - shift_y) * scale_factor);
  }
  unscaled_node_x_.clear();
  unscaled_node_x_.shrink_to_fit();
  unscaled_node_y_.clear();
  unscaled_node_y_.shrink_to_fit();
  for (auto& v : node_size_x) v = static_cast<Real>(static_cast<double>(v) * scale_factor);
  for (auto& v : node_size_y) v = static_cast<Real>(static_cast<double>(v) * scale_factor);
  for (auto& v : pin_offset_x) v = static_cast<Real>(static_cast<double>(v) * scale_factor);
  for (auto& v : pin_offset_y) v = static_cast<Real>(static_cast<double>(v) * scale_factor);
  if (timing && sf != timing_scale_factor_) {
    timing->scale(sf / timing_scale_factor_);
    timing_scale_factor_ = sf;
  }
  xl = (xl - shift_x) * scale_factor;
  yl = (yl - shift_y) * scale_factor;
  xh = (xh - shift_x) * scale_factor;
  yh = (yh - shift_y) * scale_factor;
  row_height *= scale_factor;
  site_width *= scale_factor;
  total_fixed_node_area *= scale_factor * scale_factor;
  for (auto& v : min_wire_widths) v *= sf;
  for (auto& v : min_wire_spacings) v *= sf;
  routing_grid_xl = (routing_grid_xl - shift_x) * scale_factor;
  routing_grid_yl = (routing_grid_yl - shift_y) * scale_factor;
  routing_grid_xh = (routing_grid_xh - shift_x) * scale_factor;
  routing_grid_yh = (routing_grid_yh - shift_y) * scale_factor;
  routing_V *= scale_factor;
  routing_H *= scale_factor;
  for (auto& v : macro_util_V) v *= sf;
  for (auto& v : macro_util_H) v *= sf;
  auto shift_boxes = [&](std::vector<Real>& boxes, const std::vector<python_interface::PlaceDB::Rect>* raw_rects) {
    if (raw_rects != nullptr && raw_rects->size() * 4 == boxes.size()) {
      for (std::size_t r = 0; r < raw_rects->size(); ++r) {
        const auto& rect = (*raw_rects)[r];
        boxes[4 * r + 0] = static_cast<Real>((static_cast<double>(rect[0]) - shift_x) * scale_factor);
        boxes[4 * r + 1] = static_cast<Real>((static_cast<double>(rect[1]) - shift_y) * scale_factor);
        boxes[4 * r + 2] = static_cast<Real>((static_cast<double>(rect[2]) - shift_x) * scale_factor);
        boxes[4 * r + 3] = static_cast<Real>((static_cast<double>(rect[3]) - shift_y) * scale_factor);
      }
    } else {
      for (std::size_t i = 0; i < boxes.size(); ++i) {
        const double shift = (i % 2) == 0 ? shift_x : shift_y;
        boxes[i] = static_cast<Real>((static_cast<double>(boxes[i]) - shift) * scale_factor);
      }
    }
  };
  shift_boxes(rows, rawdb_ ? &rawdb_->rows : nullptr);
  total_space_area *= scale_factor * scale_factor;
  shift_boxes(flat_region_boxes, rawdb_ ? &rawdb_->flat_region_boxes : nullptr);
  auto shift_pg_boxes = [&](std::vector<Real>& boxes, const std::vector<python_interface::PlaceDB::Rect>* raw_rects) {
    if (raw_rects != nullptr && raw_rects->size() * 4 == boxes.size()) {
      for (std::size_t r = 0; r < raw_rects->size(); ++r) {
        const auto& rect = (*raw_rects)[r];
        const double x0 = (static_cast<double>(rect[0]) - shift_x) * scale_factor;
        const double y0 = (static_cast<double>(rect[1]) - shift_y) * scale_factor;
        const double w = static_cast<double>(rect[2] - rect[0]) * scale_factor;
        const double h = static_cast<double>(rect[3] - rect[1]) * scale_factor;
        boxes[4 * r + 0] = static_cast<Real>(x0);
        boxes[4 * r + 1] = static_cast<Real>(y0);
        boxes[4 * r + 2] = static_cast<Real>(x0 + w);
        boxes[4 * r + 3] = static_cast<Real>(y0 + h);
      }
    } else {
      for (std::size_t i = 0; i < boxes.size(); i += 4) {
        Real* b = boxes.data() + i;
        const double x0 = (static_cast<double>(b[0]) - shift_x) * scale_factor;
        const double y0 = (static_cast<double>(b[1]) - shift_y) * scale_factor;
        const double w = (static_cast<double>(b[2]) - static_cast<double>(b[0])) * scale_factor;
        const double h = (static_cast<double>(b[3]) - static_cast<double>(b[1])) * scale_factor;
        b[0] = static_cast<Real>(x0);
        b[1] = static_cast<Real>(y0);
        b[2] = static_cast<Real>(x0 + w);
        b[3] = static_cast<Real>(y0 + h);
      }
    }
  };
  shift_pg_boxes(m2_pg_rail_boxes, rawdb_ ? &rawdb_->m2_pg_rail_boxes : nullptr);
  shift_pg_boxes(m2_pg_rail_density_boxes, rawdb_ ? &rawdb_->m2_pg_rail_density_boxes : nullptr);
}

void MacroPlaceDB::apply_cell_padding(PlaceOptConfig& cfg) {
  if (cfg.geometry.cell_padding_sites > 0) {
    cfg.geometry.cell_padding_x = static_cast<double>(cfg.geometry.cell_padding_sites) * site_width;
  }
  const double requested_padding = cfg.geometry.cell_padding_x;
  double padding = requested_padding;
  cell_padding_x = padding;
  if (padding <= 0.0) return;

  const double pad_sides = cell_padding_sides(cfg);
  const int32_t nm = num_movable_nodes();
  std::vector<Real> area(nm), padded(nm);
  const Real total_pad = static_cast<Real>(pad_sides * padding);
  for (int32_t i = 0; i < nm; ++i) {
    area[i] = node_size_x[i] * node_size_y[i];
    padded[i] = (node_size_x[i] + total_pad) * node_size_y[i];
  }
  const double movable_area = numpy::pairwise_sum(area);
  const double padded_movable_area = numpy::pairwise_sum(padded);
  const double placeable_area = total_space_area;
  if (std::isfinite(placeable_area)) {
    const double max_util = resolve_max_movable_utilization(cfg);
    const double max_movable_area = max_util * placeable_area;
    if (padded_movable_area > max_movable_area) {
      const double total_movable_height = numpy::pairwise_sum(node_size_y.data(), nm);
      if (total_movable_height > 0.0) {
        const double max_padding = std::max((max_movable_area - movable_area) / (pad_sides * total_movable_height), 0.0);
        padding = std::min(padding, crop_scalar(max_padding, site_width, "down"));
      } else {
        padding = 0.0;
      }
      std::clog << "WARNING: cell_padding_x " << requested_padding << " would increase movable area to "
                << padded_movable_area << ", above the " << max_util << " * placeable-area limit (" << max_movable_area
                << "); reducing it to " << padding << "\n";
      cfg.geometry.cell_padding_x = padding;
      cell_padding_x = padding;
      if (site_width > 0.0) {
        cfg.geometry.cell_padding_sites = static_cast<int64_t>(std::llround(padding / site_width));
      }
    }
  }
  if (padding == 0.0) return;
  const double effective_total_pad = pad_sides * padding;
  const double left_pad = left_cell_padding_offset(cfg);
  for (int32_t i = 0; i < nm; ++i) {
    node_size_x[i] = static_cast<Real>(node_size_x[i] + effective_total_pad);
    if (left_pad > 0.0) node_x[i] = static_cast<Real>(node_x[i] - left_pad);
  }
  if (left_pad > 0.0) {
    for (std::size_t p = 0; p < pin2node_map.size(); ++p) {
      if (pin2node_map[p] >= 0 && pin2node_map[p] < nm) {
        pin_offset_x[p] = static_cast<Real>(pin_offset_x[p] + left_pad);
      }
    }
  }
}

std::vector<Real> MacroPlaceDB::bin_centers(double l, double h, double bin_size) const {
  const auto n = static_cast<int64_t>(std::ceil((h - l) / bin_size));
  std::vector<Real> centers(n);
  for (int64_t id = 0; id < n; ++id) {
    const double bin_l = l + id * bin_size;
    const double bin_h = std::min(bin_l + bin_size, h);
    centers[id] = static_cast<Real>((bin_l + bin_h) / 2);
  }
  return centers;
}

std::pair<int32_t, int32_t> MacroPlaceDB::compute_auto_bin_counts(double movable_area, int32_t movable_count,
                                                                  double target_density, double width, double height) {
  if (movable_count <= 0 || movable_area <= 0.0 || width <= 0.0 || height <= 0.0) {
    return {4, 4};
  }
  const double average_area = movable_area / static_cast<double>(movable_count);
  const double die_ideal = width * height * target_density / average_area;
  // Classic ePlace bin sizing (width * height * target_density / average_area)
  // assumes movable_area ~ width * height * target_density so die_ideal scales
  // with movable_count. On sparse macro-dominated top-level designs where
  // movable_area << core_area (e.g., glue logic + IO tie cells around hardened
  // macros), die_ideal explodes to hundreds of bins per movable cell (bin_size
  // approaching row_height), causing fixed boundary strips and wide standard
  // cells to saturate whole bins and trigger Nesterov oscillation. Capping
  // ideal_bin_count at 32 * movable_count (at most ~8 bins per movable cell)
  // preserves fine macro/halo resolution while staying bit-identical to the
  // classic formula for every design with movable utilization >= td / 32 (~2.7%).
  const double sparse_cap = 32.0 * static_cast<double>(movable_count);
  const double ideal_bin_count = std::max(4.0, std::min(die_ideal, sparse_cap));
  int64_t ratio = static_cast<int64_t>(std::pow(2.0, std::floor(std::log2(std::max(width, height) / std::min(width, height)))));
  ratio = std::min<int64_t>(ratio, 256);
  int64_t bin_count = 2;
  while (bin_count < 512 && 4 * bin_count * bin_count * ratio <= ideal_bin_count) bin_count *= 2;
  if (width > height) return {static_cast<int32_t>(std::min<int64_t>(512, bin_count * ratio)), static_cast<int32_t>(bin_count)};
  return {static_cast<int32_t>(bin_count), static_cast<int32_t>(std::min<int64_t>(512, bin_count * ratio))};
}

namespace {

/// macroPlaceDB._compute_enhanced_auto_adjust_bins
std::pair<int32_t, int32_t> compute_enhanced_auto_adjust_bins(int64_t preset_x, int64_t preset_y, double layout_height,
                                                               double row_height) {
  if (preset_x <= 0 || preset_y <= 0) throw std::invalid_argument("preset bin counts must be positive");
  if (layout_height <= 0 || row_height <= 0) return {static_cast<int32_t>(preset_x), static_cast<int32_t>(preset_y)};
  const auto num_rows = static_cast<int64_t>(std::floor(layout_height / row_height));
  if (num_rows <= 0 || preset_y <= num_rows) return {static_cast<int32_t>(preset_x), static_cast<int32_t>(preset_y)};
  const auto new_y = static_cast<int64_t>(std::pow(2.0, std::floor(std::log2(static_cast<double>(num_rows)))));
  const int64_t new_x = std::max<int64_t>(1, static_cast<int64_t>(std::nearbyint(static_cast<double>(preset_x) / preset_y * new_y)));
  return {static_cast<int32_t>(new_x), static_cast<int32_t>(new_y)};
}

}  // namespace

std::vector<int32_t> MacroPlaceDB::clock_net_ids() const {
  std::set<int32_t> excluded;
  const int32_t nn = num_nets();
  if (!clock_net_names.empty()) {
    const std::unordered_set<std::string> names(clock_net_names.begin(), clock_net_names.end());
    for (std::size_t i = 0; i < net_names.size(); ++i) {
      if (static_cast<int32_t>(i) < nn && names.count(net_names[i])) {
        excluded.insert(static_cast<int32_t>(i));
      }
    }
  }
  if (timing) {
    for (int32_t pin : timing->clock_pins.data) {
      if (pin >= 0 && static_cast<std::size_t>(pin) < pin2net_map.size()) {
        const int32_t net = pin2net_map[pin];
        if (net >= 0 && net < nn) excluded.insert(net);
      }
    }
  }
  return {excluded.begin(), excluded.end()};
}

void MacroPlaceDB::apply_clock_net_weight_policy(const PlaceOptConfig& cfg, bool restore_default_if_enabled) {
  if (net_weights.empty()) return;
  const auto clk_ids = clock_net_ids();
  if (clk_ids.empty()) return;
  if (cfg.geometry.zero_clock_net_weight_flag) {
    for (int32_t net_id : clk_ids) {
      if (net_id >= 0 && static_cast<std::size_t>(net_id) < net_weights.size()) {
        net_weights[net_id] = 0.0f;
      }
    }
  } else if (restore_default_if_enabled) {
    for (int32_t net_id : clk_ids) {
      if (net_id >= 0 && static_cast<std::size_t>(net_id) < net_weights.size() && net_weights[net_id] == 0.0f) {
        net_weights[net_id] = 1.0f;
      }
    }
  }
}

std::vector<int32_t> MacroPlaceDB::external_pad_net_ids() const {
  const int32_t port_begin = num_physical_nodes - num_terminal_NIs;
  const int32_t fixed_begin = num_movable_nodes();
  std::vector<int32_t> result;
  for (int32_t net = 0; net < num_nets(); ++net) {
    const auto begin = flat_net2pin_start_map[net];
    if (flat_net2pin_start_map[net + 1] - begin != 2) continue;
    auto pad = flat_net2pin_map[begin];
    auto port = flat_net2pin_map[begin + 1];
    if (pin2node_map[pad] > pin2node_map[port]) std::swap(pad, port);
    if (pin2node_map[pad] < fixed_begin || pin2node_map[pad] >= port_begin
        || pin2node_map[port] < port_begin || pin2node_map[port] >= num_physical_nodes) continue;
    const std::string& name = pin_names[pad];
    const auto separator = name.find_last_of(":/");
    if (separator != std::string::npos && name.compare(separator + 1, std::string::npos, "PAD") == 0) {
      result.push_back(net);
    }
  }
  return result;
}

std::vector<int32_t> MacroPlaceDB::bidirectional_port_net_ids() const {
  std::set<int32_t> result;
  const int32_t nn = num_nets();
  if (nn <= 0) return {};

  const int32_t port_begin = num_physical_nodes - num_terminal_NIs;
  const int32_t port_end = num_physical_nodes;
  if (timing && port_begin >= 0 && port_end > port_begin) {
    const std::unordered_set<int32_t> start_pins(
        timing->start_points.data.begin(), timing->start_points.data.end());
    for (int32_t pin : timing->end_points.data) {
      if (!start_pins.count(pin)) continue;
      if (pin < 0 || static_cast<std::size_t>(pin) >= pin2node_map.size() ||
          static_cast<std::size_t>(pin) >= pin2net_map.size()) {
        continue;
      }
      const int32_t node = pin2node_map[pin];
      const int32_t net = pin2net_map[pin];
      if (node >= port_begin && node < port_end && net >= 0 && net < nn) {
        result.insert(net);
      }
    }
  }

  const std::vector<std::string>* dirs = !pin_direct.empty()
                                             ? &pin_direct
                                             : (rawdb_ && !rawdb_->pin_direct.empty() ? &rawdb_->pin_direct : nullptr);
  if (dirs != nullptr) {
    const std::size_t np = std::min(dirs->size(), pin2net_map.size());
    for (std::size_t pin = 0; pin < np; ++pin) {
      std::string tok;
      tok.reserve((*dirs)[pin].size());
      for (unsigned char c : (*dirs)[pin]) {
        if (!std::isspace(c)) tok.push_back(static_cast<char>(std::toupper(c)));
      }
      if (tok == "INOUT" || tok == "IO" || tok == "TRISTATE" || tok == "OUTPUT_TRISTATE") {
        const int32_t net = pin2net_map[pin];
        if (net >= 0 && net < nn) result.insert(net);
      }
    }
  }
  return {result.begin(), result.end()};
}

void MacroPlaceDB::reconstruct_pin_directions_from_timing() {
  if (!timing) return;
  const std::size_t np = pin2node_map.size();
  if (np == 0) return;

  auto canonical_dir_token = [](const std::string& raw) -> std::string {
    std::string tok;
    tok.reserve(raw.size());
    for (unsigned char c : raw) {
      if (!std::isspace(c)) tok.push_back(static_cast<char>(std::toupper(c)));
    }
    return tok;
  };
  auto is_known_dir = [&](const std::string& raw) -> bool {
    const std::string tok = canonical_dir_token(raw);
    return tok == "INPUT" || tok == "I" || tok == "IN" ||
           tok == "OUTPUT" || tok == "O" || tok == "OUT" || tok == "OUTPUT_TRISTATE" ||
           tok == "INOUT" || tok == "IO" || tok == "FEEDTHRU";
  };

  bool needs_reconstruct = (pin_direct.size() != np);
  if (!needs_reconstruct) {
    std::size_t valid_count = 0;
    for (const auto& raw : pin_direct) {
      if (is_known_dir(raw)) {
        ++valid_count;
      } else if (canonical_dir_token(raw) != "UNKNOWN") {
        needs_reconstruct = true;
        break;
      }
    }
    if (valid_count == 0) needs_reconstruct = true;
  }
  if (!needs_reconstruct) return;

  const auto& t = *timing;
  const int32_t port_begin = num_physical_nodes - num_terminal_NIs;
  std::vector<uint8_t> is_in(np, 0);
  std::vector<uint8_t> is_out(np, 0);

  auto resolve_node_cell_id = [&](int32_t node) -> int32_t {
    if (node < 0) return -1;
    if (static_cast<std::size_t>(node) < t.inst_cell_id.data.size() &&
        t.inst_cell_id.data[static_cast<std::size_t>(node)] >= 0) {
      return t.inst_cell_id.data[static_cast<std::size_t>(node)];
    }
    if (static_cast<std::size_t>(node) < t.inst_main_id.data.size() &&
        static_cast<std::size_t>(node) < t.inst_libcell_offset.data.size()) {
      const int32_t mid = t.inst_main_id.data[static_cast<std::size_t>(node)];
      const int32_t off = t.inst_libcell_offset.data[static_cast<std::size_t>(node)];
      if (mid >= 0 && off >= 0 &&
          static_cast<std::size_t>(mid + 1) < t.main_id_2_cell_id_start.data.size()) {
        const int32_t cid = t.main_id_2_cell_id_start.data[static_cast<std::size_t>(mid)] + off;
        if (cid >= t.main_id_2_cell_id_start.data[static_cast<std::size_t>(mid)] &&
            cid < t.main_id_2_cell_id_start.data[static_cast<std::size_t>(mid + 1)]) {
          return cid;
        }
      }
    }
    return -1;
  };

  // Source 1: Liberty cell arcs (covers combinational, sequential, LCB/ICG, clock buffers).
  if (t.cell_id_2_arc_id_start.data.size() >= 2 && !t.flat_libarc_names.empty()) {
    const std::size_t num_cells = t.cell_id_2_arc_id_start.data.size() - 1;
    std::vector<std::unordered_set<std::string>> cell_in_ports(num_cells);
    std::vector<std::unordered_set<std::string>> cell_out_ports(num_cells);
    const bool has_checks = (t.flat_libarc_check_types.data.size() == t.flat_libarc_names.size());
    for (std::size_t cid = 0; cid < num_cells; ++cid) {
      const int32_t ab = t.cell_id_2_arc_id_start.data[cid];
      const int32_t ae = t.cell_id_2_arc_id_start.data[cid + 1];
      for (int32_t a = ab; a < ae; ++a) {
        if (a < 0 || static_cast<std::size_t>(a) >= t.flat_libarc_names.size()) continue;
        const auto& pair = t.flat_libarc_names[static_cast<std::size_t>(a)];
        const bool is_check = has_checks && (t.flat_libarc_check_types.data[static_cast<std::size_t>(a)] != 0);
        if (!pair[0].empty()) cell_in_ports[cid].insert(pair[0]);
        if (!pair[1].empty()) {
          if (is_check) {
            cell_in_ports[cid].insert(pair[1]);
          } else {
            cell_out_ports[cid].insert(pair[1]);
          }
        }
      }
    }
    for (std::size_t p = 0; p < np; ++p) {
      const int32_t node = pin2node_map[p];
      if (node < 0 || node >= port_begin) continue;
      const int32_t cid = resolve_node_cell_id(node);
      if (cid < 0 || static_cast<std::size_t>(cid) >= num_cells) continue;
      std::string port_name;
      if (p < t.pin_2_libpin_offset.data.size() &&
          t.pin_2_libpin_offset.data[p] >= 0 &&
          static_cast<std::size_t>(cid + 1) < t.cell_id_2_libpin_id_start.data.size()) {
        const int32_t lidx = t.cell_id_2_libpin_id_start.data[static_cast<std::size_t>(cid)] +
                             t.pin_2_libpin_offset.data[p];
        if (lidx >= 0 && static_cast<std::size_t>(lidx) < t.flat_lib_pin_names.size()) {
          port_name = t.flat_lib_pin_names[static_cast<std::size_t>(lidx)];
        }
      }
      if (port_name.empty() && p < pin_names.size()) {
        const std::string& full = pin_names[p];
        const auto sep = full.find_last_of(":/");
        port_name = (sep != std::string::npos) ? full.substr(sep + 1) : full;
      }
      if (port_name.empty()) continue;
      if (cell_in_ports[static_cast<std::size_t>(cid)].count(port_name)) is_in[p] = 1;
      if (cell_out_ports[static_cast<std::size_t>(cid)].count(port_name)) is_out[p] = 1;
    }
  }

  // Source 2: Instance timing arcs (src_pin -> dst_pin on each cell instance).
  if (!t.flat_inst_arcs_by_level.data.empty() && t.flat_inst_arcs_by_level.shape.size() == 2 &&
      t.flat_inst_arcs_by_level.shape[1] >= 2) {
    const int64_t rows_n = t.flat_inst_arcs_by_level.shape[0];
    const int64_t cols = t.flat_inst_arcs_by_level.shape[1];
    for (int64_t r = 0; r < rows_n; ++r) {
      const int32_t* row = t.flat_inst_arcs_by_level.data.data() + r * cols;
      const int32_t src = row[0];
      const int32_t dst = row[1];
      if (src >= 0 && static_cast<std::size_t>(src) < np) is_in[static_cast<std::size_t>(src)] = 1;
      if (dst >= 0 && static_cast<std::size_t>(dst) < np) is_out[static_cast<std::size_t>(dst)] = 1;
    }
  }

  // Source 3: Net driver map and signal net arcs (also classifies tie cells & top-level IO ports).
  for (int32_t drv : t.net2driver_pin_map.data) {
    if (drv < 0 || static_cast<std::size_t>(drv) >= np) continue;
    const int32_t node = pin2node_map[static_cast<std::size_t>(drv)];
    if (node >= port_begin) {
      is_in[static_cast<std::size_t>(drv)] = 1;   // Primary INPUT port drives the net.
    } else {
      is_out[static_cast<std::size_t>(drv)] = 1;  // Cell OUTPUT pin drives the net.
    }
  }
  if (!t.net_flat_arcs.data.empty() && t.net_flat_arcs.shape.size() == 2 &&
      t.net_flat_arcs.shape[1] >= 2) {
    const int64_t rows_n = t.net_flat_arcs.shape[0];
    const int64_t cols = t.net_flat_arcs.shape[1];
    for (int64_t r = 0; r < rows_n; ++r) {
      const int32_t* row = t.net_flat_arcs.data.data() + r * cols;
      const int32_t drv = row[0];
      const int32_t snk = row[1];
      if (drv >= 0 && static_cast<std::size_t>(drv) < np) {
        const int32_t node = pin2node_map[static_cast<std::size_t>(drv)];
        if (node >= port_begin) is_in[static_cast<std::size_t>(drv)] = 1;
        else is_out[static_cast<std::size_t>(drv)] = 1;
      }
      if (snk >= 0 && static_cast<std::size_t>(snk) < np) {
        const int32_t node = pin2node_map[static_cast<std::size_t>(snk)];
        if (node >= port_begin) is_out[static_cast<std::size_t>(snk)] = 1;
        else is_in[static_cast<std::size_t>(snk)] = 1;
      }
    }
  }

  // Source 4: FF clock pins are cell INPUT pins.
  if (!t.clock_pins.data.empty() && !t.FF_ids.data.empty()) {
    std::unordered_set<int32_t> ff_set(t.FF_ids.data.begin(), t.FF_ids.data.end());
    for (int32_t ck_pin : t.clock_pins.data) {
      if (ck_pin < 0 || static_cast<std::size_t>(ck_pin) >= np) continue;
      if (ff_set.count(pin2node_map[static_cast<std::size_t>(ck_pin)])) {
        is_in[static_cast<std::size_t>(ck_pin)] = 1;
      }
    }
  }

  pin_direct.resize(np);
  for (std::size_t p = 0; p < np; ++p) {
    if (is_known_dir(pin_direct[p])) continue;
    if (is_in[p] && is_out[p]) {
      pin_direct[p] = "INOUT";
    } else if (is_out[p]) {
      pin_direct[p] = "OUTPUT";
    } else if (is_in[p]) {
      pin_direct[p] = "INPUT";
    } else {
      pin_direct[p] = "UNKNOWN";
    }
  }
}

int64_t MacroPlaceDB::protect_clock_network_sizing() {
  if (!timing) return 0;
  const int64_t num_insts = timing->inst_is_sizeable.size();
  const int32_t nn = num_nets();
  const std::size_t np = pin2node_map.size();
  if (num_insts <= 0 || nn <= 0 || np == 0 || pin2net_map.size() != np) return 0;

  auto canonical_dir = [](const std::string& raw) -> std::string {
    std::string tok;
    tok.reserve(raw.size());
    for (unsigned char c : raw) {
      if (!std::isspace(c)) tok.push_back(static_cast<char>(std::toupper(c)));
    }
    return tok;
  };
  auto is_output_pin = [&](int32_t pin) -> bool {
    if (pin < 0 || static_cast<std::size_t>(pin) >= np) return false;
    if (static_cast<std::size_t>(pin) < pin_direct.size()) {
      const std::string tok = canonical_dir(pin_direct[static_cast<std::size_t>(pin)]);
      if (tok == "OUTPUT" || tok == "O" || tok == "OUT" || tok == "OUTPUT_TRISTATE" ||
          tok == "INOUT" || tok == "IO") {
        return true;
      }
      if (tok == "INPUT" || tok == "I" || tok == "IN") return false;
    }
    const int32_t net = pin2net_map[static_cast<std::size_t>(pin)];
    return net >= 0 && net < timing->net2driver_pin_map.size() &&
           timing->net2driver_pin_map.data[net] == pin;
  };
  auto is_input_pin = [&](int32_t pin) -> bool {
    if (pin < 0 || static_cast<std::size_t>(pin) >= np) return false;
    if (static_cast<std::size_t>(pin) < pin_direct.size()) {
      const std::string tok = canonical_dir(pin_direct[static_cast<std::size_t>(pin)]);
      if (tok == "INPUT" || tok == "I" || tok == "IN" || tok == "INOUT" || tok == "IO") {
        return true;
      }
      if (tok == "OUTPUT" || tok == "O" || tok == "OUT" || tok == "OUTPUT_TRISTATE") return false;
    }
    const int32_t net = pin2net_map[static_cast<std::size_t>(pin)];
    return net >= 0 && net < timing->net2driver_pin_map.size() &&
           timing->net2driver_pin_map.data[net] >= 0 &&
           timing->net2driver_pin_map.data[net] != pin;
  };

  std::unordered_map<std::string, int32_t> net_name_to_id;
  net_name_to_id.reserve(static_cast<std::size_t>(nn));
  for (int32_t nid = 0; nid < nn; ++nid) {
    net_name_to_id.emplace(net_names[static_cast<std::size_t>(nid)], nid);
  }

  std::vector<uint8_t> is_clk_net(static_cast<std::size_t>(nn), 0);
  bool any_clk = false;
  for (int32_t nid : clock_net_ids()) {
    if (nid >= 0 && nid < nn) {
      is_clk_net[static_cast<std::size_t>(nid)] = 1;
      any_clk = true;
    }
  }
  for (const auto& sname : timing->clock_source_net_names) {
    auto it = net_name_to_id.find(sname);
    if (it != net_name_to_id.end() && it->second >= 0 && it->second < nn) {
      is_clk_net[static_cast<std::size_t>(it->second)] = 1;
      any_clk = true;
    }
  }
  if (!any_clk) return 0;

  // Identify sequential launch/capture instances so transitive clock traversal
  // never crosses a sequential CK->Q boundary into data-enable cones.
  std::vector<uint8_t> is_seq_node(static_cast<std::size_t>(num_insts), 0);
  for (int32_t ck_pin : timing->clock_pins.data) {
    if (ck_pin >= 0 && static_cast<std::size_t>(ck_pin) < np) {
      const int32_t node = pin2node_map[static_cast<std::size_t>(ck_pin)];
      if (node >= 0 && node < num_insts) is_seq_node[static_cast<std::size_t>(node)] = 1;
    }
  }
  for (int32_t ff_pin : timing->FF_ids.data) {
    if (ff_pin >= 0 && static_cast<std::size_t>(ff_pin) < np && is_output_pin(ff_pin)) {
      const int32_t node = pin2node_map[static_cast<std::size_t>(ff_pin)];
      if (node >= 0 && node < num_insts) is_seq_node[static_cast<std::size_t>(node)] = 1;
    }
  }
  if (timing->flat_inst_arcs_by_level_start.size() >= 2 &&
      timing->flat_inst_arcs_by_level.shape.size() == 2 &&
      timing->flat_inst_arcs_by_level.shape[1] >= 2) {
    const int64_t cols = timing->flat_inst_arcs_by_level.shape[1];
    const int32_t lvl0_end = std::min<int32_t>(
        timing->flat_inst_arcs_by_level_start.data[1],
        static_cast<int32_t>(timing->flat_inst_arcs_by_level.shape[0]));
    for (int32_t row = 0; row < lvl0_end; ++row) {
      const int32_t out_pin = timing->flat_inst_arcs_by_level.data[static_cast<std::size_t>(row * cols + 1)];
      if (out_pin >= 0 && static_cast<std::size_t>(out_pin) < np) {
        const int32_t node = pin2node_map[static_cast<std::size_t>(out_pin)];
        if (node >= 0 && node < num_insts) is_seq_node[static_cast<std::size_t>(node)] = 1;
      }
    }
  }

  // Transitive combinational clock-network closure:
  // Forward from known clock nets AND backward from known clock nets through
  // non-sequential cells captures multi-level combinational clock-gating chains
  // without ever touching data-enable cones or regular sequential cells.
  if (flat_net2pin_start_map.size() == static_cast<std::size_t>(nn + 1) &&
      flat_node2pin_start_map.size() >= static_cast<std::size_t>(num_insts + 1)) {
    std::vector<uint8_t> fwd_net(static_cast<std::size_t>(nn), 0);
    std::vector<uint8_t> fwd_node(static_cast<std::size_t>(num_insts), 0);
    std::deque<int32_t> q;
    for (int32_t nid = 0; nid < nn; ++nid) {
      if (is_clk_net[static_cast<std::size_t>(nid)]) {
        fwd_net[static_cast<std::size_t>(nid)] = 1;
        q.push_back(nid);
      }
    }
    while (!q.empty()) {
      const int32_t net = q.front();
      q.pop_front();
      const int32_t pb = flat_net2pin_start_map[static_cast<std::size_t>(net)];
      const int32_t pe = flat_net2pin_start_map[static_cast<std::size_t>(net + 1)];
      for (int32_t idx = pb; idx < pe; ++idx) {
        const int32_t pin = flat_net2pin_map[static_cast<std::size_t>(idx)];
        if (!is_input_pin(pin)) continue;
        const int32_t node = pin2node_map[static_cast<std::size_t>(pin)];
        if (node < 0 || node >= num_insts || is_seq_node[static_cast<std::size_t>(node)] ||
            fwd_node[static_cast<std::size_t>(node)]) {
          continue;
        }
        fwd_node[static_cast<std::size_t>(node)] = 1;
        const int32_t nb = flat_node2pin_start_map[static_cast<std::size_t>(node)];
        const int32_t ne = flat_node2pin_start_map[static_cast<std::size_t>(node + 1)];
        for (int32_t j = nb; j < ne; ++j) {
          const int32_t op = flat_node2pin_map[static_cast<std::size_t>(j)];
          if (!is_output_pin(op)) continue;
          const int32_t onet = pin2net_map[static_cast<std::size_t>(op)];
          if (onet >= 0 && onet < nn && !fwd_net[static_cast<std::size_t>(onet)]) {
            fwd_net[static_cast<std::size_t>(onet)] = 1;
            q.push_back(onet);
          }
        }
      }
    }

    std::vector<uint8_t> bwd_net(static_cast<std::size_t>(nn), 0);
    std::vector<uint8_t> bwd_node(static_cast<std::size_t>(num_insts), 0);
    for (int32_t nid = 0; nid < nn; ++nid) {
      if (is_clk_net[static_cast<std::size_t>(nid)]) {
        bwd_net[static_cast<std::size_t>(nid)] = 1;
        q.push_back(nid);
      }
    }
    while (!q.empty()) {
      const int32_t net = q.front();
      q.pop_front();
      const int32_t pb = flat_net2pin_start_map[static_cast<std::size_t>(net)];
      const int32_t pe = flat_net2pin_start_map[static_cast<std::size_t>(net + 1)];
      for (int32_t idx = pb; idx < pe; ++idx) {
        const int32_t pin = flat_net2pin_map[static_cast<std::size_t>(idx)];
        if (!is_output_pin(pin)) continue;
        const int32_t node = pin2node_map[static_cast<std::size_t>(pin)];
        if (node < 0 || node >= num_insts || is_seq_node[static_cast<std::size_t>(node)] ||
            bwd_node[static_cast<std::size_t>(node)]) {
          continue;
        }
        bwd_node[static_cast<std::size_t>(node)] = 1;
        const int32_t nb = flat_node2pin_start_map[static_cast<std::size_t>(node)];
        const int32_t ne = flat_node2pin_start_map[static_cast<std::size_t>(node + 1)];
        for (int32_t j = nb; j < ne; ++j) {
          const int32_t ip = flat_node2pin_map[static_cast<std::size_t>(j)];
          if (!is_input_pin(ip)) continue;
          const int32_t inet = pin2net_map[static_cast<std::size_t>(ip)];
          if (inet >= 0 && inet < nn && !bwd_net[static_cast<std::size_t>(inet)]) {
            bwd_net[static_cast<std::size_t>(inet)] = 1;
            q.push_back(inet);
          }
        }
      }
    }

    for (int32_t nid = 0; nid < nn; ++nid) {
      if (fwd_net[static_cast<std::size_t>(nid)] && bwd_net[static_cast<std::size_t>(nid)]) {
        is_clk_net[static_cast<std::size_t>(nid)] = 1;
      }
    }
  }

  // Any instance whose output pin drives a clock net belongs to the clock
  // distribution/gating network and must not be downsized or VT-downgraded by
  // pre-CTS placement sizers (regular data FFs only have clock *inputs*).
  int64_t protected_count = 0;
  for (std::size_t pin = 0; pin < np; ++pin) {
    const int32_t net = pin2net_map[pin];
    if (net < 0 || net >= nn || !is_clk_net[static_cast<std::size_t>(net)]) continue;
    if (!is_output_pin(static_cast<int32_t>(pin))) continue;
    const int32_t node = pin2node_map[pin];
    if (node >= 0 && node < num_insts && timing->inst_is_sizeable.data[static_cast<std::size_t>(node)]) {
      timing->inst_is_sizeable.data[static_cast<std::size_t>(node)] = false;
      ++protected_count;
    }
  }
  return protected_count;
}

void MacroPlaceDB::exclude_clock_nets_from_timing_arcs() {
  if (!timing) return;
  auto& starts = timing->net_flat_arcs_start;
  auto& arcs = timing->net_flat_arcs;
  if (starts.size() <= 1) return;
  const auto clk_vec = clock_net_ids();
  if (clk_vec.empty()) return;
  const std::unordered_set<int32_t> clk_ids(clk_vec.begin(), clk_vec.end());
  for (int32_t net_id : clk_vec) {
    if (net_id >= 0 && net_id < timing->net2driver_pin_map.size()) {
      timing->net2driver_pin_map.data[net_id] = -1;
    }
  }
  const int64_t nn = starts.size() - 1;
  bool any_clk_arcs = false;
  for (int32_t net_id : clk_vec) {
    if (net_id >= 0 && net_id < nn && starts.data[net_id + 1] > starts.data[net_id]) {
      any_clk_arcs = true;
      break;
    }
  }
  if (!any_clk_arcs) return;
  std::vector<int32_t> new_starts(nn + 1, 0);
  std::vector<int32_t> new_arcs;
  const int64_t cols = arcs.shape.size() == 2 ? arcs.shape[1] : 2;
  int32_t cursor = 0;
  for (int64_t net_id = 0; net_id < nn; ++net_id) {
    const int32_t begin = starts.data[net_id];
    const int32_t end = starts.data[net_id + 1];
    if (!clk_ids.count(static_cast<int32_t>(net_id)) && end > begin) {
      new_arcs.insert(new_arcs.end(), arcs.data.begin() + begin * cols, arcs.data.begin() + end * cols);
      cursor += (end - begin);
    }
    new_starts[net_id + 1] = cursor;
  }
  starts = MacroPlaceDBTiming::I32(std::move(new_starts));
  if (!new_arcs.empty()) {
    arcs = MacroPlaceDBTiming::I32(std::move(new_arcs), {static_cast<int64_t>(cursor), cols});
  } else {
    arcs = MacroPlaceDBTiming::I32({}, {0, cols});
  }
}

void MacroPlaceDB::initialize(PlaceOptConfig& cfg) {
  const int32_t nm = num_movable_nodes();
  update_macros(cfg);
  if (cfg.geometry.risa_weights) unsupported("risa_weights (set_net_weights)");
  apply_clock_net_weight_policy(cfg);
  const double pin_density = cfg.geometry.pin_density;
  if (0 < pin_density && pin_density < 1) unsupported("pin_density_inflation");

  if (cfg.io.route_info_input == "default") {
    const std::string& aux = cfg.io.aux_input;
    const auto dot = aux.rfind('.');
    cfg.io.route_info_input = (dot == std::string::npos ? aux : aux.substr(0, dot)) + ".route_info";
  }
  set_routing_info(cfg.io.route_info_input);

  cfg.geometry.shift_factor[0] = xl;
  cfg.geometry.shift_factor[1] = yl;
  if (cfg.geometry.scale_factor == 0.0 || site_width != 1.0) {
    cfg.geometry.scale_factor = 1.0 / site_width;
  }
  const double scale_factor = cfg.geometry.scale_factor;
  scale(xl, yl, scale_factor);

  cfg.geometry.macro_halo_x *= scale_factor;
  cfg.geometry.macro_halo_y *= scale_factor;
  cfg.geometry.macro_pin_halo_x *= scale_factor;
  cfg.geometry.macro_pin_halo_y *= scale_factor;
  cfg.geometry.cell_padding_x *= scale_factor;
  cell_padding_x *= scale_factor;
  bndry_padding_x *= scale_factor;
  bndry_padding_y *= scale_factor;

  apply_cell_padding(cfg);

  {
    std::vector<Real> area(nm);
    for (int32_t i = 0; i < nm; ++i) area[i] = node_size_x[i] * node_size_y[i];
    total_movable_node_area = numpy::pairwise_sum(area);
  }
  {
    const double target_density = std::min(total_movable_node_area / total_space_area, 1.0);
    if (target_density > cfg.geometry.target_density) {
      std::clog << "WARNING: target_density " << cfg.geometry.target_density << " is smaller than utilization "
                << target_density << ", ignored\n";
      cfg.geometry.target_density = target_density;
    }
  }

  if (cfg.geometry.enhanced_auto_adjust_bins) {
    auto [bx, by] = compute_enhanced_auto_adjust_bins(cfg.geometry.num_bins_x, cfg.geometry.num_bins_y, yh - yl, row_height);
    cfg.geometry.num_bins_x = bx;
    cfg.geometry.num_bins_y = by;
    num_bins_x = bx;
    num_bins_y = by;
  } else if (cfg.geometry.auto_adjust_bins) {
    auto [bx, by] = MacroPlaceDB::compute_auto_bin_counts(total_movable_node_area, nm, cfg.geometry.target_density,
                                                          xh - xl, yh - yl);
    cfg.geometry.num_bins_x = bx;
    cfg.geometry.num_bins_y = by;
    num_bins_x = bx;
    num_bins_y = by;
  } else {
    num_bins_x = cfg.geometry.num_bins_x;
    num_bins_y = cfg.geometry.num_bins_y;
  }
  bin_size_x = (xh - xl) / num_bins_x;
  bin_size_y = (yh - yl) / num_bins_y;
  bin_center_x = bin_centers(xl, xh, bin_size_x);
  bin_center_y = bin_centers(yl, yh, bin_size_y);

  {
    std::vector<Real> macro_area;
    for (int32_t i = 0; i < nm; ++i) {
      if (movable_macro_mask[i]) macro_area.push_back(node_size_x[i] * node_size_y[i]);
    }
    total_movable_macro_area = numpy::pairwise_sum(macro_area);
  }
  total_movable_cell_area = static_cast<Real>(total_movable_node_area) - total_movable_macro_area;
  if (total_movable_macro_area <= 0) cfg.gp.macro_place_flag = false;

  {
    const double utilization = total_movable_node_area / total_space_area;
    const double target_density = std::min(utilization, 1.0);
    if (target_density > cfg.geometry.target_density) cfg.geometry.target_density = target_density;
    const double max_util = resolve_max_movable_utilization(cfg);
    if (utilization > max_util) {
      std::ostringstream oss;
      oss.setf(std::ios::fixed);
      oss.precision(2);
      oss << "utilization " << (utilization * 100.0) << "% is larger than the "
          << (max_util * 100.0) << "% limit. Please change the core size.";
      throw std::runtime_error(oss.str());
    }
  }

  if (cfg.geometry.enable_fillers) {
    std::vector<Real> sizes(node_size_x.begin(), node_size_x.begin() + nm);
    std::sort(sizes.begin(), sizes.end());
    const auto lo = static_cast<int64_t>(nm * 0.05);
    const auto hi = static_cast<int64_t>(nm * 0.95);
    const Real filler_x = numpy::pairwise_sum(sizes.data() + lo, hi - lo) / static_cast<Real>(hi - lo);
    filler_size_x = filler_x;
    filler_size_y = row_height;
    const double placeable_area = std::max(area() - total_fixed_node_area, total_space_area);
    total_filler_node_area = std::max(placeable_area * cfg.geometry.target_density - total_movable_node_area, 0.0);
    const Real filler_area = filler_x * static_cast<Real>(row_height);
    num_filler_nodes = static_cast<int32_t>(std::floor(static_cast<Real>(total_filler_node_area) / filler_area));
    node_size_x.insert(node_size_x.end(), num_filler_nodes, filler_x);
    node_size_y.insert(node_size_y.end(), num_filler_nodes, static_cast<Real>(row_height));
  } else {
    total_filler_node_area = 0;
    num_filler_nodes = 0;
    filler_size_x = 0;
    filler_size_y = 0;
  }
}

void MacroPlaceDB::apply(const PlaceOptConfig& cfg, const std::vector<Real>& pos_x, const std::vector<Real>& pos_y) {
  const int32_t nm = num_movable_nodes();
  std::copy(pos_x.begin(), pos_x.begin() + nm, node_x.begin());
  std::copy(pos_y.begin(), pos_y.begin() + nm, node_y.begin());
  const double sf = cfg.geometry.scale_factor;
  const double sx = cfg.geometry.shift_factor[0];
  const double sy = cfg.geometry.shift_factor[1];
  const bool use_exact_site_mult =
      (origin_site_width > 0 && std::abs(sf - 1.0 / static_cast<double>(origin_site_width)) <= 1e-15);
  const int64_t origin_xl = rawdb_ ? static_cast<int64_t>(rawdb_->xl) : std::llround(sx);
  const int64_t origin_yl = rawdb_ ? static_cast<int64_t>(rawdb_->yl) : std::llround(sy);
  const bool can_snap_grid = (sf != 1.0 && origin_site_width > 0 && origin_row_height > 0);
  std::vector<double> x(nm), y(nm);
  for (int32_t i = 0; i < nm; ++i) {
    const double raw_x = use_exact_site_mult
                             ? (static_cast<double>(node_x[i]) * static_cast<double>(origin_site_width) + sx)
                             : (static_cast<double>(node_x[i]) / sf + sx);
    const double raw_y = use_exact_site_mult
                             ? (static_cast<double>(node_y[i]) * static_cast<double>(origin_site_width) + sy)
                             : (static_cast<double>(node_y[i]) / sf + sy);
    if (!std::isfinite(raw_x) || !std::isfinite(raw_y)) {
      x[i] = raw_x;
      y[i] = raw_y;
      continue;
    }
    int64_t rx = std::llround(raw_x);
    int64_t ry = std::llround(raw_y);
    const bool is_macro = (static_cast<std::size_t>(i) < movable_macro_mask.size() && movable_macro_mask[i])
                          || (static_cast<std::size_t>(i) < node_is_hard_macro.size() && node_is_hard_macro[i]);
    if (can_snap_grid && !is_macro) {
      const int64_t snapped_x =
          origin_xl
          + std::llround(static_cast<double>(rx - origin_xl) / static_cast<double>(origin_site_width))
                * static_cast<int64_t>(origin_site_width);
      const int64_t snapped_y =
          origin_yl
          + std::llround(static_cast<double>(ry - origin_yl) / static_cast<double>(origin_row_height))
                * static_cast<int64_t>(origin_row_height);
      const int64_t tol_x = std::min<int64_t>(
          std::max<int64_t>(2, static_cast<int64_t>(std::ceil(4e-7 * std::abs(static_cast<double>(rx - origin_xl))))),
          std::max<int64_t>(1, origin_site_width / 4));
      const int64_t tol_y = std::min<int64_t>(
          std::max<int64_t>(2, static_cast<int64_t>(std::ceil(4e-7 * std::abs(static_cast<double>(ry - origin_yl))))),
          std::max<int64_t>(1, origin_row_height / 4));
      if (cfg.gp.legalize_flag || std::abs(rx - snapped_x) <= tol_x) {
        rx = snapped_x;
      }
      if (cfg.gp.legalize_flag || std::abs(ry - snapped_y) <= tol_y) {
        ry = snapped_y;
      }
    }
    x[i] = static_cast<double>(rx);
    y[i] = static_cast<double>(ry);
  }
  if (placement_sizing_mode_ != PlacementSizingMode::PlaceOnly) {
    if (!timing) unsupported("sizing write-back without timing metadata");
    const auto& t = *timing;
    std::vector<int> ids;
    std::vector<std::string> names;
    for (std::size_t node = 0; node < t.inst_cell_id.data.size(); ++node) {
      const int32_t main_id = t.inst_main_id.data[node];
      if (main_id < 0) continue;
      const auto target = t.inst_cell_id.data[node];
      TORCH_CHECK(target >= t.main_id_2_cell_id_start.data[main_id]
                      && target < t.main_id_2_cell_id_start.data[main_id + 1]
                      && target < static_cast<int64_t>(t.flat_libcell_names.size()),
                  "projected sizing target is outside its Liberty family");
      if (target == native_cell_ids_.at(node)) continue;
      ids.push_back(static_cast<int>(node));
      names.push_back(t.flat_libcell_names[target]);
    }
    const auto summary = mutable_rawdb_
                             ? ecc_placeopt_native::applySizing(*mutable_rawdb_, ids, names)
                             : ecc_placeopt_native::applySizing(*rawdb_, ids, names);
    TORCH_CHECK(summary.ok && summary.accepted_count == ids.size(), "projected sizing transaction failed: ", summary.message);
    for (std::size_t idx = 0; idx < ids.size(); ++idx) {
      const auto node = static_cast<std::size_t>(ids[idx]);
      if (node < node_master_names.size()) node_master_names[node] = names[idx];
    }
    native_cell_ids_ = t.inst_cell_id.data;
    last_sizing_writeback_summary = {{"ok", summary.ok}, {"accepted_count", summary.accepted_count},
                                    {"requested_count", ids.size()}, {"requires_refresh", summary.requires_refresh}};
  }
  if (cfg.gp.macro_only) {
    ecc_placeopt_native::writeMacroPlacementBack(*rawdb_, x, y);
    return;
  }
  ecc_placeopt_native::writePlacementBack(x, y);
}

Json MacroPlaceDB::rebuild(PlaceOptConfig& cfg, python_interface::PlaceDB& rawdb, const python_interface::PlaceDBTiming* timing_export) {
  mutable_rawdb_ = &rawdb;
  return rebuild(cfg, static_cast<const python_interface::PlaceDB&>(rawdb), timing_export);
}

Json MacroPlaceDB::rebuild(PlaceOptConfig& cfg, const python_interface::PlaceDB& rawdb, const python_interface::PlaceDBTiming* timing_export) {
  ECC_PLACEOPT_PROFILE_SCOPE("database.rebuild");
  auto counts = [&] { return Json{{"nodes", num_physical_nodes}, {"pins", num_pins()}, {"nets", num_nets()}}; };
  const auto pre = counts();
  restore_refresh_baseline(cfg);
  rawdb_ = &rawdb;
  if (mutable_rawdb_ != &rawdb) mutable_rawdb_ = nullptr;
  rawdb_timing_ = timing_export;
  timing_scale_factor_ = 1.0f;
  initialize_from_rawdb(cfg, rawdb);
  // The Python timing carrier rebuilds these rows by increasing pin ID.
  // Match its accumulation order when PinPos scatters pin gradients to cells.
  for (std::size_t node = 0; node < node2pin_map.size(); ++node) {
    auto& pins = node2pin_map[node];
    std::sort(pins.begin(), pins.end());
    std::copy(pins.begin(), pins.end(), flat_node2pin_map.begin() + flat_node2pin_start_map[node]);
  }
  if (cfg.timing.with_sta) {
    if (timing_export == nullptr) throw std::invalid_argument("with_sta requires the placement timing export");
    timing = MacroPlaceDBTiming::from_rawdb(rawdb, *timing_export);
    {
      const int64_t du_masked = timing->apply_liberty_dont_use(
          cfg.io.design_inputs.lib_paths, cfg.discrete.s5b1_cone_opt_dont_use);
      if (du_masked > 0) {
        std::clog << "MacroPlaceDBTiming masked " << du_masked
                  << " Liberty/config dont_use cell masters from GP sizing\n";
      }
    }
    reconstruct_pin_directions_from_timing();
    for (const auto& extra_clk : timing->extra_clock_net_names) {
      if (std::find(clock_net_names.begin(), clock_net_names.end(), extra_clk) == clock_net_names.end()) {
        clock_net_names.push_back(extra_clk);
      }
    }
    (void)protect_clock_network_sizing();
    exclude_clock_nets_from_timing_arcs();
    native_cell_ids_ = timing->inst_cell_id.data;
    if (cfg.timing.timing_hold_enabled) {
      timing->hold_timing_data = ops::read_hold_timing_schema(rawdb, *timing_export, timing->sparse_min_timing_view);
    }
    r_unit = timing->r_unit;
    c_unit = timing->c_unit;
  }
  apply_clock_net_weight_policy(cfg, /*restore_default_if_enabled=*/true);
  initialize(cfg);
  ++topology_generation;
  return {{"status", "ok"}, {"requested_rebuild_mode", "all"}, {"effective_rebuild_mode", "all"},
          {"source", "macroPlaceDB.initialize_from_rawdb+initialize"}, {"topology_generation", topology_generation},
          {"pre_counts", pre}, {"post_counts", counts()}};
}

bool MacroPlaceDB::can_refresh_sizing_masters_in_place(const PlaceOptConfig& cfg) const {
  if (!refresh_param_baseline_ || !timing || !rawdb_) return false;
  if (!cfg.timing.with_sta || cfg.timing.timing_hold_enabled) return false;
  if (cfg.routability.routability_opt_flag || cfg.gp.m2_pa_refine_flag) return false;
  if (rawdb_->num_nodes != num_physical_nodes) return false;
  if (static_cast<int32_t>(rawdb_->node_master_names.size()) != num_physical_nodes) return false;
  if (rawdb_->pin2net_map.size() != pin2net_map.size()) return false;
  if (rawdb_->flat_net2pin_start_map.size() != flat_net2pin_start_map.size()) return false;
  const auto& m = *timing;
  if (m.inst_main_id.data.empty() || m.flat_libcell_names.empty()) return false;
  if (m.cell_id_2_arc_id_start.size() < 2 || m.flat_libarc_info.shape.size() != 2 || m.flat_libarc_info.shape[1] < 6) {
    return false;
  }

  const int64_t num_insts = m.inst_main_id.size();
  std::vector<int32_t> target_by_inst(static_cast<std::size_t>(num_insts), -1);
  int64_t changed_inst_count = 0;

  for (int64_t inst = 0; inst < std::min<int64_t>(num_insts, num_physical_nodes); ++inst) {
    const int32_t main_id = m.inst_main_id.data[inst];
    if (main_id < 0) continue;
    const int32_t old_cell = m.inst_cell_id.data[inst];
    const std::string& target_master = rawdb_->node_master_names[static_cast<std::size_t>(inst)];
    if (old_cell >= 0 && static_cast<std::size_t>(old_cell) < m.flat_libcell_names.size()
        && m.flat_libcell_names[static_cast<std::size_t>(old_cell)] == target_master) {
      continue;
    }
    const int32_t begin = m.main_id_2_cell_id_start.data[main_id];
    const int32_t end = m.main_id_2_cell_id_start.data[main_id + 1];
    int32_t target_cell = -1;
    for (int32_t c = begin; c < end; ++c) {
      if (m.flat_libcell_names[static_cast<std::size_t>(c)] == target_master) {
        target_cell = c;
        break;
      }
    }
    if (target_cell < 0) return false;
    target_by_inst[static_cast<std::size_t>(inst)] = target_cell;
    ++changed_inst_count;

    // Pre-check pin port matching on resized instances.
    if (old_cell >= 0 && inst < static_cast<int64_t>(node2pin_map.size())
        && static_cast<std::size_t>(target_cell + 1) < m.cell_id_2_libpin_id_start.data.size()
        && static_cast<std::size_t>(old_cell + 1) < m.cell_id_2_libpin_id_start.data.size()) {
      const int32_t old_p_begin = m.cell_id_2_libpin_id_start.data[old_cell];
      const int32_t old_p_end = m.cell_id_2_libpin_id_start.data[old_cell + 1];
      const int32_t new_p_begin = m.cell_id_2_libpin_id_start.data[target_cell];
      const int32_t new_p_end = m.cell_id_2_libpin_id_start.data[target_cell + 1];
      for (int32_t pin_id : node2pin_map[static_cast<std::size_t>(inst)]) {
        if (pin_id < 0 || pin_id >= m.pin_2_libpin_offset.size()) continue;
        const int32_t old_off = m.pin_2_libpin_offset.data[pin_id];
        if (old_off < 0) continue;
        if (old_p_begin + old_off >= old_p_end
            || static_cast<std::size_t>(old_p_begin + old_off) >= m.flat_lib_pin_names.size()) {
          return false;
        }
        const std::string& port = m.flat_lib_pin_names[static_cast<std::size_t>(old_p_begin + old_off)];
        bool matched = false;
        for (int32_t lp = new_p_begin; lp < new_p_end; ++lp) {
          if (m.flat_lib_pin_names[static_cast<std::size_t>(lp)] == port) {
            matched = true;
            break;
          }
        }
        if (!matched) return false;
      }
    }
  }

  if (changed_inst_count > 0) {
    const auto* arc_starts = m.cell_id_2_arc_id_start.data.data();
    const int64_t cell_count = m.cell_id_2_arc_id_start.size() - 1;
    const auto* flat_arc_info = m.flat_libarc_info.data.data();
    const int64_t arc_info_cols = m.flat_libarc_info.shape[1];
    const int64_t flat_arc_count = m.flat_libarc_info.shape[0];
    const int32_t* check_types =
        m.flat_libarc_check_types.size() == flat_arc_count ? m.flat_libarc_check_types.data.data() : nullptr;
    const int64_t check_type_count = check_types ? m.flat_libarc_check_types.size() : 0;
    std::unordered_map<std::uint64_t, std::vector<int64_t>> checked_pairs;

    auto verify_arc_transition = [&](int32_t old_lut, int32_t target_cell) -> bool {
      if (old_lut < 0 || old_lut >= flat_arc_count) return false;
      const int32_t src_cell = flat_arc_info[static_cast<int64_t>(old_lut) * arc_info_cols + 2];
      if (src_cell == target_cell) return true;
      if (src_cell < 0 || src_cell >= cell_count || target_cell < 0 || target_cell >= cell_count) return false;
      const std::uint64_t key =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(src_cell)) << 32)
          | static_cast<std::uint64_t>(static_cast<std::uint32_t>(target_cell));
      auto it = checked_pairs.find(key);
      if (it == checked_pairs.end()) {
        try {
          auto [mapping, collapsed] = map_liberty_arc_transition_indices<int32_t>(
              src_cell, target_cell, arc_starts, cell_count, flat_arc_info, arc_info_cols,
              check_types, check_type_count);
          (void)collapsed;
          it = checked_pairs.emplace(key, std::move(mapping)).first;
        } catch (const std::exception&) {
          return false;
        }
      }
      const int64_t local_idx = static_cast<int64_t>(old_lut) - arc_starts[src_cell];
      return local_idx >= 0 && static_cast<std::size_t>(local_idx) < it->second.size();
    };

    if (!m.flat_inst_arcs_by_level.data.empty() && m.flat_inst_arcs_by_level.shape.size() == 2) {
      const int64_t num_rows = m.flat_inst_arcs_by_level.shape[0];
      const int64_t cols = m.flat_inst_arcs_by_level.shape[1];
      for (int64_t r = 0; r < num_rows; ++r) {
        const int32_t* row = m.flat_inst_arcs_by_level.data.data() + r * cols;
        int32_t inst = cols >= 8 && row[7] >= 0 ? row[7] : -1;
        if (inst < 0 && row[1] >= 0 && static_cast<std::size_t>(row[1]) < pin2node_map.size()) {
          inst = pin2node_map[static_cast<std::size_t>(row[1])];
        }
        if (inst < 0 || inst >= num_insts) continue;
        const int32_t target_cell = target_by_inst[static_cast<std::size_t>(inst)];
        if (target_cell >= 0 && !verify_arc_transition(row[3], target_cell)) return false;
      }
    }
    const int64_t num_graph_arcs = m.arc_inst_id.size();
    for (int64_t a = 0; a < num_graph_arcs; ++a) {
      const int32_t inst = m.arc_inst_id.data[a];
      if (inst < 0 || inst >= num_insts) continue;
      const int32_t target_cell = target_by_inst[static_cast<std::size_t>(inst)];
      if (target_cell < 0 || a >= m.arc_libarc_id.size()) continue;
      const int32_t old_lut = m.arc_libarc_id.data[a];
      if (old_lut >= 0 && !verify_arc_transition(old_lut, target_cell)) return false;
    }
    auto verify_endpoint_table = [&](const MacroPlaceDBTiming::I32& table) -> bool {
      if (table.data.empty() || table.shape.size() != 2 || table.shape[1] < 8) return true;
      const int64_t num_rows = table.shape[0];
      const int64_t cols = table.shape[1];
      for (int64_t r = 0; r < num_rows; ++r) {
        const int32_t* row = table.data.data() + r * cols;
        const int32_t sink_pin = row[1];
        if (sink_pin < 0 || static_cast<std::size_t>(sink_pin) >= pin2node_map.size()) continue;
        const int32_t inst = pin2node_map[static_cast<std::size_t>(sink_pin)];
        if (inst < 0 || inst >= num_insts) continue;
        const int32_t target_cell = target_by_inst[static_cast<std::size_t>(inst)];
        if (target_cell >= 0 && !verify_arc_transition(row[3], target_cell)) return false;
      }
      return true;
    };
    if (!verify_endpoint_table(m.endpoints_constraint_arcs)
        || !verify_endpoint_table(m.endpoints_timing_check_arcs)) {
      return false;
    }
  }
  return true;
}

Params::Json MacroPlaceDB::refresh_sizing_masters_in_place(PlaceOptConfig& cfg,
                                                           python_interface::PlaceDB& rawdb) {
  auto* prev_mutable = mutable_rawdb_;
  mutable_rawdb_ = &rawdb;
  try {
    return refresh_sizing_masters_in_place(cfg, static_cast<const python_interface::PlaceDB&>(rawdb));
  } catch (...) {
    mutable_rawdb_ = prev_mutable;
    throw;
  }
}

Params::Json MacroPlaceDB::refresh_sizing_masters_in_place(PlaceOptConfig& cfg,
                                                           const python_interface::PlaceDB& rawdb) {
  ECC_PLACEOPT_PROFILE_SCOPE("database.refresh_masters_in_place");
  TORCH_CHECK(timing.has_value(), "master-only incremental refresh requires loaded timing metadata");
  TORCH_CHECK(rawdb.num_nodes == num_physical_nodes
                  && static_cast<int32_t>(rawdb.node_master_names.size()) == num_physical_nodes
                  && rawdb.pin2net_map.size() == pin2net_map.size()
                  && rawdb.flat_net2pin_start_map.size() == flat_net2pin_start_map.size(),
              "master-only incremental refresh requires unchanged netlist topology");

  // Stage 1: pre-validate and precompute all master/pin/arc remaps before mutating state.
  const auto& m_const = *timing;
  const int64_t num_insts = m_const.inst_main_id.size();
  std::vector<int32_t> target_by_inst(static_cast<std::size_t>(num_insts), -1);
  std::vector<std::pair<int32_t, int32_t>> pin_offset_updates;
  int64_t changed_inst_count = 0;

  for (int64_t inst = 0; inst < std::min<int64_t>(num_insts, num_physical_nodes); ++inst) {
    const int32_t main_id = m_const.inst_main_id.data[inst];
    if (main_id < 0) continue;
    const int32_t old_cell = m_const.inst_cell_id.data[inst];
    const std::string& target_master = rawdb.node_master_names[static_cast<std::size_t>(inst)];
    if (old_cell >= 0 && static_cast<std::size_t>(old_cell) < m_const.flat_libcell_names.size()
        && m_const.flat_libcell_names[static_cast<std::size_t>(old_cell)] == target_master) {
      continue;
    }
    const int32_t begin = m_const.main_id_2_cell_id_start.data[main_id];
    const int32_t end = m_const.main_id_2_cell_id_start.data[main_id + 1];
    int32_t target_cell = -1;
    for (int32_t c = begin; c < end; ++c) {
      if (m_const.flat_libcell_names[static_cast<std::size_t>(c)] == target_master) {
        target_cell = c;
        break;
      }
    }
    TORCH_CHECK(target_cell >= 0, "master-only refresh cannot resolve resized master '", target_master,
                "' inside main_id=", main_id, " for instance ", node_names[static_cast<std::size_t>(inst)]);
    target_by_inst[static_cast<std::size_t>(inst)] = target_cell;
    ++changed_inst_count;

    if (old_cell >= 0 && inst < static_cast<int64_t>(node2pin_map.size())
        && static_cast<std::size_t>(target_cell + 1) < m_const.cell_id_2_libpin_id_start.data.size()
        && static_cast<std::size_t>(old_cell + 1) < m_const.cell_id_2_libpin_id_start.data.size()) {
      const int32_t old_p_begin = m_const.cell_id_2_libpin_id_start.data[old_cell];
      const int32_t new_p_begin = m_const.cell_id_2_libpin_id_start.data[target_cell];
      const int32_t new_p_end = m_const.cell_id_2_libpin_id_start.data[target_cell + 1];
      for (int32_t pin_id : node2pin_map[static_cast<std::size_t>(inst)]) {
        if (pin_id < 0 || pin_id >= m_const.pin_2_libpin_offset.size()) continue;
        const int32_t old_off = m_const.pin_2_libpin_offset.data[pin_id];
        if (old_off < 0) continue;
        const std::string& port = m_const.flat_lib_pin_names[static_cast<std::size_t>(old_p_begin + old_off)];
        int32_t matched_offset = -1;
        for (int32_t lp = new_p_begin; lp < new_p_end; ++lp) {
          if (m_const.flat_lib_pin_names[static_cast<std::size_t>(lp)] == port) {
            matched_offset = lp - new_p_begin;
            break;
          }
        }
        TORCH_CHECK(matched_offset >= 0, "master-only refresh cannot match port '", port,
                    "' on resized master '", target_master, "'");
        pin_offset_updates.emplace_back(pin_id, matched_offset);
      }
    }
  }

  std::unordered_map<std::uint64_t, std::vector<int64_t>> transitions;
  const auto* arc_starts = m_const.cell_id_2_arc_id_start.data.data();
  const int64_t cell_count = m_const.cell_id_2_arc_id_start.size() - 1;
  const auto* flat_arc_info = m_const.flat_libarc_info.data.data();
  const int64_t arc_info_cols = m_const.flat_libarc_info.shape[1];
  const int64_t flat_arc_count = m_const.flat_libarc_info.shape[0];
  const int32_t* check_types =
      m_const.flat_libarc_check_types.size() == flat_arc_count ? m_const.flat_libarc_check_types.data.data() : nullptr;
  const int64_t check_type_count = check_types ? m_const.flat_libarc_check_types.size() : 0;

  auto lookup_transition = [&](int32_t src_cell, int32_t dst_cell) -> const std::vector<int64_t>& {
    const std::uint64_t key =
        (static_cast<std::uint64_t>(static_cast<std::uint32_t>(src_cell)) << 32)
        | static_cast<std::uint64_t>(static_cast<std::uint32_t>(dst_cell));
    auto it = transitions.find(key);
    if (it == transitions.end()) {
      auto [mapping, collapsed] = map_liberty_arc_transition_indices<int32_t>(
          src_cell, dst_cell, arc_starts, cell_count, flat_arc_info, arc_info_cols,
          check_types, check_type_count);
      (void)collapsed;
      it = transitions.emplace(key, std::move(mapping)).first;
    }
    return it->second;
  };

  if (changed_inst_count > 0) {
    auto prepare_arc = [&](int32_t old_lut, int32_t target_cell) {
      TORCH_CHECK(old_lut >= 0 && old_lut < flat_arc_count, "master-only refresh encountered invalid Liberty arc id");
      const int32_t src_cell = flat_arc_info[static_cast<int64_t>(old_lut) * arc_info_cols + 2];
      if (src_cell == target_cell) return;
      const auto& mapping = lookup_transition(src_cell, target_cell);
      const int64_t local_idx = static_cast<int64_t>(old_lut) - arc_starts[src_cell];
      TORCH_CHECK(local_idx >= 0 && static_cast<std::size_t>(local_idx) < mapping.size(),
                  "master-only refresh Liberty arc offset out of bounds");
    };
    if (!m_const.flat_inst_arcs_by_level.data.empty() && m_const.flat_inst_arcs_by_level.shape.size() == 2) {
      const int64_t num_rows = m_const.flat_inst_arcs_by_level.shape[0];
      const int64_t cols = m_const.flat_inst_arcs_by_level.shape[1];
      for (int64_t r = 0; r < num_rows; ++r) {
        const int32_t* row = m_const.flat_inst_arcs_by_level.data.data() + r * cols;
        int32_t inst = cols >= 8 && row[7] >= 0 ? row[7] : -1;
        if (inst < 0 && row[1] >= 0 && static_cast<std::size_t>(row[1]) < pin2node_map.size()) {
          inst = pin2node_map[static_cast<std::size_t>(row[1])];
        }
        if (inst < 0 || inst >= num_insts) continue;
        const int32_t target_cell = target_by_inst[static_cast<std::size_t>(inst)];
        if (target_cell >= 0) prepare_arc(row[3], target_cell);
      }
    }
    const int64_t num_graph_arcs = m_const.arc_inst_id.size();
    for (int64_t a = 0; a < num_graph_arcs; ++a) {
      const int32_t inst = m_const.arc_inst_id.data[a];
      if (inst < 0 || inst >= num_insts) continue;
      const int32_t target_cell = target_by_inst[static_cast<std::size_t>(inst)];
      if (target_cell < 0 || a >= m_const.arc_libarc_id.size()) continue;
      const int32_t old_lut = m_const.arc_libarc_id.data[a];
      if (old_lut >= 0) prepare_arc(old_lut, target_cell);
    }
    auto prepare_endpoint_table = [&](const MacroPlaceDBTiming::I32& table) {
      if (table.data.empty() || table.shape.size() != 2 || table.shape[1] < 8) return;
      const int64_t num_rows = table.shape[0];
      const int64_t cols = table.shape[1];
      for (int64_t r = 0; r < num_rows; ++r) {
        const int32_t* row = table.data.data() + r * cols;
        const int32_t sink_pin = row[1];
        if (sink_pin < 0 || static_cast<std::size_t>(sink_pin) >= pin2node_map.size()) continue;
        const int32_t inst = pin2node_map[static_cast<std::size_t>(sink_pin)];
        if (inst < 0 || inst >= num_insts) continue;
        const int32_t target_cell = target_by_inst[static_cast<std::size_t>(inst)];
        if (target_cell >= 0) prepare_arc(row[3], target_cell);
      }
    };
    prepare_endpoint_table(m_const.endpoints_constraint_arcs);
    prepare_endpoint_table(m_const.endpoints_timing_check_arcs);
  }

  // Stage 2: commit validated updates cleanly.
  auto counts = [&] { return Json{{"nodes", num_physical_nodes}, {"pins", num_pins()}, {"nets", num_nets()}}; };
  const auto pre = counts();
  restore_refresh_baseline(cfg);

  rawdb_ = &rawdb;
  if (mutable_rawdb_ != &rawdb) mutable_rawdb_ = nullptr;

  // Reload unscaled geometry & weights from rawdb without touching CSR/pin/net maps.
  node_master_names = rawdb.node_master_names;
  node_x.assign(rawdb.node_x.begin(), rawdb.node_x.end());
  node_y.assign(rawdb.node_y.begin(), rawdb.node_y.end());
  unscaled_node_x_.assign(rawdb.node_x.begin(), rawdb.node_x.end());
  unscaled_node_y_.assign(rawdb.node_y.begin(), rawdb.node_y.end());
  node_size_x.assign(rawdb.node_size_x.begin(), rawdb.node_size_x.end());
  node_size_y.assign(rawdb.node_size_y.begin(), rawdb.node_size_y.end());
  pin_offset_x.assign(rawdb.pin_offset_x.begin(), rawdb.pin_offset_x.end());
  pin_offset_y.assign(rawdb.pin_offset_y.begin(), rawdb.pin_offset_y.end());
  net_weights.assign(rawdb.net_weights.begin(), rawdb.net_weights.end());
  net_weight_deltas.assign(net_names.size(), 0.0f);
  net_criticality.assign(net_names.size(), 0.0f);
  net_criticality_deltas.assign(net_names.size(), 0.0f);
  rows = rect_rows(rawdb.rows);
  flat_region_boxes = rect_rows(rawdb.flat_region_boxes);
  m2_pg_rail_density_boxes = rect_rows(rawdb.m2_pg_rail_density_boxes);
  xl = rawdb.xl;
  yl = rawdb.yl;
  xh = rawdb.xh;
  yh = rawdb.yh;
  origin_row_height = rawdb.row_height;
  origin_site_width = rawdb.site_width;
  row_height = rawdb.row_height;
  site_width = rawdb.site_width;
  total_fixed_node_area = rawdb.total_fixed_node_area;
  total_space_area = rawdb.total_space_area;
  routing_grid_xl = 0;
  routing_grid_yl = 0;
  routing_grid_xh = 0;
  routing_grid_yh = 0;
  max_net_weight = cfg.geometry.max_net_weight;
  populate_row_and_node_parity_from_rawdb(rawdb);

  auto& m = *timing;
  const int64_t num_vt = m.inst_vt_init.shape.size() == 2 ? m.inst_vt_init.shape[1] : 1;
  for (int64_t inst = 0; inst < std::min<int64_t>(num_insts, num_physical_nodes); ++inst) {
    const int32_t target_cell = target_by_inst[static_cast<std::size_t>(inst)];
    if (target_cell < 0) continue;
    const int32_t main_id = m.inst_main_id.data[inst];
    const int32_t begin = m.main_id_2_cell_id_start.data[main_id];
    m.inst_cell_id.data[inst] = target_cell;
    m.inst_libcell_offset.data[inst] = target_cell - begin;
    m.inst_size_init.data[inst] = m.flat_libcell_info.data[target_cell * 4 + 2];
    m.inst_leakage_init.data[inst] = m.flat_libcell_leakage.data[target_cell];
    const int32_t target_vt = static_cast<int32_t>(m.flat_libcell_info.data[target_cell * 4 + 3]);
    std::fill(m.inst_vt_init.data.begin() + inst * num_vt, m.inst_vt_init.data.begin() + (inst + 1) * num_vt, 0.0f);
    if (target_vt >= 0 && target_vt < num_vt) m.inst_vt_init.data[inst * num_vt + target_vt] = 1.0f;
  }
  for (const auto& [pin_id, matched_offset] : pin_offset_updates) {
    m.pin_2_libpin_offset.data[pin_id] = matched_offset;
  }

  if (changed_inst_count > 0) {
    native_cell_ids_ = m.inst_cell_id.data;

    if (!m.flat_inst_arcs_by_level.data.empty() && m.flat_inst_arcs_by_level.shape.size() == 2) {
      const int64_t num_rows = m.flat_inst_arcs_by_level.shape[0];
      const int64_t cols = m.flat_inst_arcs_by_level.shape[1];
      for (int64_t r = 0; r < num_rows; ++r) {
        int32_t* row = m.flat_inst_arcs_by_level.data.data() + r * cols;
        int32_t inst = cols >= 8 && row[7] >= 0 ? row[7] : -1;
        if (inst < 0 && row[1] >= 0 && static_cast<std::size_t>(row[1]) < pin2node_map.size()) {
          inst = pin2node_map[static_cast<std::size_t>(row[1])];
        }
        if (inst < 0 || inst >= num_insts) continue;
        const int32_t target_cell = target_by_inst[static_cast<std::size_t>(inst)];
        if (target_cell < 0) continue;
        const int32_t old_lut = row[3];
        const int32_t src_cell = flat_arc_info[static_cast<int64_t>(old_lut) * arc_info_cols + 2];
        if (src_cell == target_cell) continue;
        const auto& mapping = lookup_transition(src_cell, target_cell);
        const int32_t new_lut = static_cast<int32_t>(mapping[static_cast<std::size_t>(old_lut - arc_starts[src_cell])]);
        const int32_t* new_info = flat_arc_info + static_cast<int64_t>(new_lut) * arc_info_cols;
        row[2] = target_cell;
        row[3] = new_lut;
        row[4] = new_info[4];
        row[6] = new_lut - arc_starts[target_cell];
      }
    }

    const int64_t num_graph_arcs = m.arc_inst_id.size();
    for (int64_t a = 0; a < num_graph_arcs; ++a) {
      const int32_t inst = m.arc_inst_id.data[a];
      if (inst < 0 || inst >= num_insts) continue;
      const int32_t target_cell = target_by_inst[static_cast<std::size_t>(inst)];
      if (target_cell < 0 || a >= m.arc_libarc_id.size()) continue;
      const int32_t old_lut = m.arc_libarc_id.data[a];
      if (old_lut < 0) continue;
      const int32_t src_cell = flat_arc_info[static_cast<int64_t>(old_lut) * arc_info_cols + 2];
      if (src_cell == target_cell) continue;
      const auto& mapping = lookup_transition(src_cell, target_cell);
      const int32_t new_lut = static_cast<int32_t>(mapping[static_cast<std::size_t>(old_lut - arc_starts[src_cell])]);
      const int32_t* new_info = flat_arc_info + static_cast<int64_t>(new_lut) * arc_info_cols;
      if (a < m.arc_libcell_id.size()) m.arc_libcell_id.data[a] = target_cell;
      m.arc_libarc_id.data[a] = new_lut;
      if (a < m.arc_sense.size()) m.arc_sense.data[a] = new_info[4];
      if (a < m.arc_offset.size()) m.arc_offset.data[a] = new_lut - arc_starts[target_cell];
    }

    auto remap_endpoint_table = [&](MacroPlaceDBTiming::I32& table) {
      if (table.data.empty() || table.shape.size() != 2 || table.shape[1] < 8) return;
      const int64_t num_rows = table.shape[0];
      const int64_t cols = table.shape[1];
      for (int64_t r = 0; r < num_rows; ++r) {
        int32_t* row = table.data.data() + r * cols;
        const int32_t sink_pin = row[1];
        if (sink_pin < 0 || static_cast<std::size_t>(sink_pin) >= pin2node_map.size()) continue;
        const int32_t inst = pin2node_map[static_cast<std::size_t>(sink_pin)];
        if (inst < 0 || inst >= num_insts) continue;
        const int32_t target_cell = target_by_inst[static_cast<std::size_t>(inst)];
        if (target_cell < 0) continue;
        const int32_t old_lut = row[3];
        const int32_t src_cell = flat_arc_info[static_cast<int64_t>(old_lut) * arc_info_cols + 2];
        if (src_cell == target_cell) continue;
        const auto& mapping = lookup_transition(src_cell, target_cell);
        const int32_t new_lut = static_cast<int32_t>(mapping[static_cast<std::size_t>(old_lut - arc_starts[src_cell])]);
        const int32_t* new_info = flat_arc_info + static_cast<int64_t>(new_lut) * arc_info_cols;
        row[2] = target_cell;
        row[3] = new_lut;
        row[4] = new_info[4];
        row[7] = new_lut - arc_starts[target_cell];
      }
    };
    remap_endpoint_table(m.endpoints_constraint_arcs);
    remap_endpoint_table(m.endpoints_timing_check_arcs);
  }

  apply_clock_net_weight_policy(cfg, /*restore_default_if_enabled=*/true);
  initialize(cfg);
  ++topology_generation;
  return {{"status", "ok"}, {"requested_rebuild_mode", "master_only_incremental"},
          {"effective_rebuild_mode", "master_only_incremental"},
          {"source", "macroPlaceDB.refresh_sizing_masters_in_place"},
          {"changed_instance_count", changed_inst_count},
          {"topology_generation", topology_generation}, {"pre_counts", pre}, {"post_counts", counts()}};
}

}  // namespace ecc_placeopt
