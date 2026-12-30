// Port of dreamplace/macroPlaceDB.py, timing import (ECC backend):
//   initialize_from_rawdb, params.with_sta       macroPlaceDB.py:4643-4786
//   _initialize_diff_optimizer_metadata_from_pydb macroPlaceDB.py:4792-4993
//   _gate_sizeable_families_by_runtime_arc_schema macroPlaceDB.py:121-205
//   _normalize_flat_lib{cell,arc}_info / _limit_info / leakage / geometry /
//     libpin offsets, _build_inst_sizing_metadata  macroPlaceDB.py:2543-2618, 3335-3514
//   pad_sequences                                 macroPlaceDB.py:4436-4448
//   scale (timing arrays)                         macroPlaceDB.py:564-571
// read_qualification_arrays (placeio_ecc/timing_schema.py:16-24) reshapes the
// qualification pairs to (-1, 2).

#include <ecc_placeopt/liberty_dont_use.h>
#include <ecc_placeopt/macro_place_db_timing.h>
#include <ecc_placeopt/ops/placeio_ecc/timing_schema.h>

#include "PlaceDB.h"
#include "PlaceDBTiming.h"
#include <ecc_placeopt/ops/placeio_ecc/timing_schema.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <tuple>

namespace ecc_placeopt {

namespace {

using python_interface::TimingLut;
using python_interface::TimingQualification;
using I32 = MacroPlaceDBTiming::I32;
using F32 = MacroPlaceDBTiming::F32;

template <typename T>
I32 i32(const std::vector<T>& values) {
  return I32(std::vector<int32_t>(values.begin(), values.end()));
}

/// np.array(values, dtype=np.float32): each double is rounded once.
F32 f32(const std::vector<double>& values) {
  std::vector<float> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) out[i] = static_cast<float>(values[i]);
  return F32(std::move(out));
}

/// np.array(list of k-int rows, dtype=np.int32): (n, k), or (0,) when empty.
template <std::size_t K>
I32 rows_i32(const std::vector<std::array<int32_t, K>>& rows) {
  std::vector<int32_t> out;
  out.reserve(rows.size() * K);
  for (const auto& row : rows) out.insert(out.end(), row.begin(), row.end());
  if (rows.empty()) return I32();
  return I32(std::move(out), {static_cast<int64_t>(rows.size()), static_cast<int64_t>(K)});
}

/// np.asarray(pairs, dtype).reshape(-1, 2)
void qualification(const std::vector<TimingQualification>& rows, NdArray<bool>& valid, I32& reason) {
  std::vector<bool> v;
  std::vector<int32_t> r;
  for (const auto& row : rows) {
    v.push_back(row.valid[0]);
    v.push_back(row.valid[1]);
    r.push_back(row.reason[0]);
    r.push_back(row.reason[1]);
  }
  const int64_t n = static_cast<int64_t>(rows.size());
  valid = NdArray<bool>(std::move(v), {n, 2});
  reason = I32(std::move(r), {n, 2});
}

/// pad_sequences(sequences, float32, pad_value): np.array([]) (float64, (0,))
/// for no sequences; that case does not occur with Liberty data.
F32 pad_sequences(const std::vector<TimingLut>& luts, const std::vector<double> TimingLut::*field, float pad_value) {
  if (luts.empty()) throw std::runtime_error("ecc-placeopt: an empty Liberty LUT family is not migrated yet");
  std::size_t max_len = 0;
  for (const auto& lut : luts) max_len = std::max(max_len, (lut.*field).size());
  std::vector<float> out;
  out.reserve(luts.size() * max_len);
  for (const auto& lut : luts) {
    const auto& seq = lut.*field;
    for (double v : seq) out.push_back(static_cast<float>(v));
    out.insert(out.end(), max_len - seq.size(), pad_value);
  }
  // np.array of equal-length rows: (n, max_len); max_len 0 gives (n, 0).
  return F32(std::move(out), {static_cast<int64_t>(luts.size()), static_cast<int64_t>(max_len)});
}

MacroPlaceDBLuts luts(const std::vector<TimingLut>& family) {
  MacroPlaceDBLuts out;
  const float inf = std::numeric_limits<float>::infinity();
  out.values = pad_sequences(family, &TimingLut::values, 0.0f);
  out.trans_table = pad_sequences(family, &TimingLut::axis1, inf);
  out.cap_table = pad_sequences(family, &TimingLut::axis2, inf);
  std::vector<std::array<int32_t, 2>> dims;
  for (const auto& lut : family) dims.push_back({static_cast<int32_t>(lut.dim[0]), static_cast<int32_t>(lut.dim[1])});
  out.dim = rows_i32(dims);
  return out;
}

void ensure_non_decreasing(const I32& values, const char* name) {
  for (int64_t i = 1; i < values.size(); ++i) {
    if (values.data[i] < values.data[i - 1]) throw std::invalid_argument(std::string(name) + " must be non-decreasing");
  }
}

/// _gate_sizeable_families_by_runtime_arc_schema; returns the disabled count.
int64_t gate_sizeable_families(const I32& family_starts, const I32& arc_starts, const I32& arc_info,
                               const I32& check_types, std::vector<bool>& sizeable) {
  const int64_t num_families = std::max<int64_t>(family_starts.size() - 1, 0);
  const int64_t num_cells = std::max<int64_t>(arc_starts.size() - 1, 0);
  if (static_cast<int64_t>(sizeable.size()) != num_families) {
    throw std::invalid_argument("main_id_is_sizeable length must match number of families");
  }
  if (arc_info.shape.size() != 2 || arc_info.shape[1] < 6) {
    throw std::invalid_argument("flat_libarc_info must contain at least six columns");
  }
  if (family_starts.size() == 0 || family_starts.data[0] != 0) {
    throw std::invalid_argument("main_id_2_cell_id_start must start at zero");
  }
  if (arc_starts.size() == 0 || arc_starts.data[0] != 0) {
    throw std::invalid_argument("cell_id_2_arc_id_start must start at zero");
  }
  if (family_starts.data.back() != num_cells) throw std::invalid_argument("family boundaries must cover every Liberty cell");
  if (arc_starts.data.back() != arc_info.shape[0]) throw std::invalid_argument("arc boundaries must cover every Liberty arc");
  const int64_t width = arc_info.shape[1];
  const bool has_check_types = check_types.size() == arc_info.shape[0];
  auto cell_schema = [&](int64_t cell_id) {
    std::map<std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t>, int64_t> counts;
    for (int64_t a = arc_starts.data[cell_id]; a < arc_starts.data[cell_id + 1]; ++a) {
      const int32_t* row = arc_info.data.data() + a * width;
      const int32_t ctype = has_check_types ? check_types.data[a] : 0;
      ++counts[{row[0], row[1], row[4], row[5], ctype}];
    }
    return counts;
  };
  int64_t disabled = 0;
  for (int64_t main_id = 0; main_id < num_families; ++main_id) {
    if (!sizeable[main_id]) continue;
    const int64_t begin = family_starts.data[main_id];
    const int64_t end = family_starts.data[main_id + 1];
    if (end - begin <= 1) continue;
    const auto reference = cell_schema(begin);
    for (int64_t cell_id = begin + 1; cell_id < end; ++cell_id) {
      if (cell_schema(cell_id) == reference) continue;
      sizeable[main_id] = false;
      ++disabled;
      break;
    }
  }
  return disabled;
}

}  // namespace

MacroPlaceDBTiming MacroPlaceDBTiming::from_rawdb(const python_interface::PlaceDB& g,
                                                  const python_interface::PlaceDBTiming& t) {
  MacroPlaceDBTiming m;
  m.timing_schema_version = t.timing_schema_version;
  m.sparse_timing_view = ops::validate_timing_schema(g, t);
  if (t.timing_schema_version == 3) {
    if (!m.sparse_timing_view) throw std::runtime_error("ecc-placeopt: schema 3 export is missing its sparse timing view");
    m.sparse_min_timing_view = ops::read_sparse_timing_view(g, t, true);
  } else if (t.timing_schema_version != 2) {
    throw std::runtime_error("ecc-placeopt: unsupported ECC timing schema " + std::to_string(t.timing_schema_version));
  }
  m.start_points = i32(t.start_points);
  m.end_points = i32(t.end_points);
  qualification(t.endpoints_max, m.endpoints_max_valid, m.endpoints_max_reason);
  qualification(t.endpoints_constraint_max, m.endpoints_constraint_max_valid, m.endpoints_constraint_max_reason);
  qualification(t.endpoints_timing_check_max, m.endpoints_timing_check_max_valid, m.endpoints_timing_check_max_reason);
  m.clock_pins = i32(t.clock_pins);
  m.clock_source_net_names = t.clock_source_net_names;
  m.extra_clock_net_names = t.extra_clock_net_names;
  m.FF_ids = i32(t.FF_ids);
  m.clk_pin_r_aat = f32(t.clk_pin_r_aat);
  m.clk_pin_f_aat = f32(t.clk_pin_f_aat);
  m.clk_pin_rtran = f32(t.clk_pin_rtran);
  m.clk_pin_ftran = f32(t.clk_pin_ftran);
  m.clk_pin_names = t.clk_pin_names;
  m.flat_inst_arcs_by_level = rows_i32(t.flat_inst_arcs_by_level);
  m.flat_inst_arcs_by_level_start = i32(t.flat_inst_arcs_by_level_start);
  m.flat_pin_to_graph = i32(t.flat_pin_to_graph);
  m.flat_pin_to_graph_start = i32(t.flat_pin_to_graph_start);
  m.flat_pin_to_graph_reverse = i32(t.flat_pin_to_graph_reverse);
  m.flat_pin_to_graph_start_reverse = i32(t.flat_pin_to_graph_start_reverse);
  // PyPlaceDB never fills pin_pair_arc_keys / flat_pin_pair_arc_*:
  // np.array([], int32).reshape(-1, 2) and empty arrays.
  m.pin_pair_arc_keys = I32({}, {0, 2});
  m.arc_level_start = i32(t.arc_level_start);
  m.arc_src_pin = i32(t.arc_src_pin);
  m.arc_dst_pin = i32(t.arc_dst_pin);
  m.arc_inst_id = i32(t.arc_inst_id);
  m.arc_libcell_id = i32(t.arc_libcell_id);
  m.arc_libarc_id = i32(t.arc_libarc_id);
  m.arc_sense = i32(t.arc_sense);
  m.arc_type = i32(t.arc_type);
  m.arc_offset = i32(t.arc_offset);
  m.pin_pred_start = i32(t.pin_pred_start);
  m.pin_pred_pin = i32(t.pin_pred_pin);
  m.pin_pred_arc_id = i32(t.pin_pred_arc_id);
  m.pin_succ_start = i32(t.pin_succ_start);
  m.pin_succ_pin = i32(t.pin_succ_pin);
  m.pin_succ_arc_id = i32(t.pin_succ_arc_id);
  m.endpoint_pin_ids = i32(t.end_points);
  m.start_pin_ids = i32(t.start_points);
  m.pin_to_inst_id = i32(t.pin_to_inst_id);
  m.pin_to_node_id = i32(t.pin_to_node_id);
  m.inst_topo_start = i32(t.inst_topo_start);
  m.inst_topo_ids = i32(t.inst_topo_ids);
  // flat_cells_by_* are not PyPlaceDB attributes: empty int32 arrays.
  m.net2driver_pin_map = i32(t.net2driver_pin_map);
  m.inrdelays = f32(t.inrdelays);
  m.infdelays = f32(t.infdelays);
  m.inrtrans = f32(t.inrtrans);
  m.inftrans = f32(t.inftrans);
  m.outcaps = f32(t.outcaps);
  m.out_rcaps = f32(t.out_rcaps);
  m.out_fcaps = f32(t.out_fcaps);
  m.endpoints_rRAT = f32(t.endpoints_rRAT);
  m.endpoints_fRAT = f32(t.endpoints_fRAT);
  m.backend_endpoint_rAAT = f32(t.backend_endpoint_rAAT);
  m.backend_endpoint_fAAT = f32(t.backend_endpoint_fAAT);
  m.backend_endpoint_rRAT = f32(t.backend_endpoint_rRAT);
  m.backend_endpoint_fRAT = f32(t.backend_endpoint_fRAT);
  m.backend_endpoint_rSlew = f32(t.backend_endpoint_rSlew);
  m.backend_endpoint_fSlew = f32(t.backend_endpoint_fSlew);
  m.backend_endpoint_min_rAAT = f32(t.backend_endpoint_min_rAAT);
  m.backend_endpoint_min_fAAT = f32(t.backend_endpoint_min_fAAT);
  m.backend_endpoint_min_rRAT = f32(t.backend_endpoint_min_rRAT);
  m.backend_endpoint_min_fRAT = f32(t.backend_endpoint_min_fRAT);
  m.net_flat_arcs_start = i32(t.net_flat_arcs_start);
  m.net_flat_arcs = rows_i32(t.net_flat_arcs);
  m.inst_flat_arcs_start = i32(t.inst_flat_arcs_start);
  m.inst_flat_arcs = i32(t.inst_flat_arcs);
  m.endpoints_constraint_arcs = rows_i32(t.endpoints_constraint_arcs);
  m.endpoints_timing_check_arcs = rows_i32(t.endpoints_timing_check_arcs);

  // _initialize_diff_optimizer_metadata_from_pydb
  m.main_id_2_cell_id_start = i32(t.main_id_2_cell_id_start);
  m.cell_id_2_arc_id_start = i32(t.cell_id_2_arc_id_start);
  m.buffer_main_type_index = t.buffer_main_type_index;
  m.buffer_main_type_status = t.buffer_main_type_status;
  m.buffer_main_type_candidate_indices = i32(t.buffer_main_type_candidate_indices);
  m.inst_main_id = i32(t.inst_main_id);
  m.inst_libcell_offset = i32(t.inst_libcell_offset);
  {
    // _normalize_flat_libarc_info: port names numbered in first-seen order.
    if (t.flat_libarc_info.empty()) throw std::runtime_error("ecc-placeopt: empty flat_libarc_info is not migrated yet");
    std::unordered_map<std::string, int32_t> pin_name_to_id;
    pin_name_to_id.reserve(64);
    std::vector<int32_t> numeric;
    numeric.reserve(t.flat_libarc_info.size() * 6);
    for (const auto& row : t.flat_libarc_info) {
      for (const auto* name : {&row.source_port, &row.sink_port}) {
        pin_name_to_id.emplace(*name, static_cast<int32_t>(pin_name_to_id.size()));
      }
      m.flat_libarc_names.push_back({row.source_port, row.sink_port});
      numeric.insert(numeric.end(), {pin_name_to_id[row.source_port], pin_name_to_id[row.sink_port], row.cell_id,
                                     row.local_arc_id, row.sense, row.trigger});
    }
    m.flat_libarc_info = I32(std::move(numeric), {static_cast<int64_t>(t.flat_libarc_info.size()), 6});
    if (!t.flat_libarc_check_types.empty()) {
      if (t.flat_libarc_check_types.size() != t.flat_libarc_info.size()) {
        throw std::invalid_argument("flat_libarc_check_types length must match flat_libarc_info rows");
      }
      m.flat_libarc_check_types = i32(t.flat_libarc_check_types);
    }
  }
  {
    // _normalize_flat_libcell_info (vt tokens are integers)
    if (t.flat_libcell_info.empty()) throw std::runtime_error("ecc-placeopt: empty flat_libcell_info is not migrated yet");
    std::vector<float> numeric;
    numeric.reserve(t.flat_libcell_info.size() * 4);
    for (std::size_t i = 0; i < t.flat_libcell_info.size(); ++i) {
      const auto& row = t.flat_libcell_info[i];
      m.flat_libcell_names.push_back(row.name);
      numeric.insert(numeric.end(), {static_cast<float>(i), static_cast<float>(row.main_id), static_cast<float>(row.size_index),
                                     static_cast<float>(row.vt_index)});
    }
    m.flat_libcell_info = F32(std::move(numeric), {static_cast<int64_t>(t.flat_libcell_info.size()), 4});
  }
  const int64_t num_cells = m.flat_libcell_info.shape[0];
  auto cell_vector = [&](const std::vector<double>& values, const char* name) {
    if (static_cast<int64_t>(values.size()) != num_cells) {
      throw std::invalid_argument(std::string(name) + " length must match number of lib cells");
    }
    return f32(values);
  };
  m.flat_libcell_width = cell_vector(t.flat_libcell_width, "flat_libcell_width");
  m.flat_libcell_height = cell_vector(t.flat_libcell_height, "flat_libcell_height");
  m.flat_libcell_leakage = cell_vector(t.flat_libcell_leakage, "flat_libcell_leakage");
  m.flat_libcell_dont_use = NdArray<bool>(std::vector<bool>(static_cast<std::size_t>(num_cells), false));
  {
    // _normalize_flat_libcell_limit_info
    if (t.flat_libcell_main_id2size_vt_limit.empty()) {
      throw std::runtime_error("ecc-placeopt: empty flat_libcell_main_id2size_vt_limit is not migrated yet");
    }
    std::vector<int32_t> numeric;
    for (std::size_t i = 0; i < t.flat_libcell_main_id2size_vt_limit.size(); ++i) {
      const auto& row = t.flat_libcell_main_id2size_vt_limit[i];
      m.flat_libcell_main_type_names.push_back(row.name);
      numeric.insert(numeric.end(), {static_cast<int32_t>(i), row.size_limit, row.vt_limit});
    }
    m.flat_libcell_main_id2size_vt_limit =
        I32(std::move(numeric), {static_cast<int64_t>(t.flat_libcell_main_id2size_vt_limit.size()), 3});
  }
  std::vector<bool> sizeable = t.main_id_is_sizeable;
  if (sizeable.empty()) sizeable.assign(std::max<int64_t>(m.main_id_2_cell_id_start.size() - 1, 0), true);
  m.runtime_sizing_arc_schema_disabled_family_count =
      gate_sizeable_families(m.main_id_2_cell_id_start, m.cell_id_2_arc_id_start, m.flat_libarc_info,
                             m.flat_libarc_check_types, sizeable);
  if (m.runtime_sizing_arc_schema_disabled_family_count) {
    std::clog << "WARNING: disabled " << m.runtime_sizing_arc_schema_disabled_family_count
              << " frozen-topology sizing families with incompatible Liberty arc schemas\n";
  }
  m.main_id_is_sizeable = NdArray<bool>(sizeable);

  {
    // _build_inst_sizing_metadata
    ensure_non_decreasing(m.main_id_2_cell_id_start, "main_id_2_cell_id_start");
    ensure_non_decreasing(m.cell_id_2_arc_id_start, "cell_id_2_arc_id_start");
    const auto& info = m.flat_libcell_info.data;
    const int64_t num_main_ids = m.main_id_2_cell_id_start.size() - 1;
    if (num_main_ids < 0) throw std::invalid_argument("main_id_2_cell_id_start must contain at least one boundary");
    if (static_cast<int64_t>(sizeable.size()) != num_main_ids) {
      throw std::invalid_argument("main_id_is_sizeable length must match number of main_id families");
    }
    int32_t max_vt = std::numeric_limits<int32_t>::min();
    for (int64_t c = 0; c < num_cells; ++c) max_vt = std::max(max_vt, static_cast<int32_t>(info[c * 4 + 3]));
    const int64_t num_vt = std::max<int64_t>(1, static_cast<int64_t>(max_vt) + 1);
    const int64_t num_insts = m.inst_main_id.size();
    std::vector<int32_t> cell_id(num_insts, -1);
    std::vector<float> size_init(num_insts, 1.0f), leakage_init(num_insts, 0.0f), size_lower(num_insts, 1.0f),
        size_upper(num_insts, 1.0f), vt_init(num_insts * num_vt, 0.0f);
    std::vector<bool> vt_mask(num_insts * num_vt, false), is_sizeable(num_insts, false);
    const auto& limits = m.flat_libcell_main_id2size_vt_limit.data;
    std::map<int32_t, int64_t> limit_by_main_id;  // dict: the last row of a main id wins
    for (int64_t r = 0; r < m.flat_libcell_main_id2size_vt_limit.shape[0]; ++r) limit_by_main_id[limits[r * 3]] = r;
    const auto& starts = m.main_id_2_cell_id_start.data;
    for (int64_t inst = 0; inst < num_insts; ++inst) {
      const int32_t main_id = m.inst_main_id.data[inst];
      if (main_id < 0) {
        vt_mask[inst * num_vt] = true;
        vt_init[inst * num_vt] = 1.0f;
        continue;
      }
      if (main_id + 1 >= static_cast<int64_t>(starts.size())) {
        throw std::invalid_argument("inst_main_id exceeds main_id_2_cell_id_start");
      }
      const bool family_is_sizeable = sizeable[main_id];
      const auto limit = limit_by_main_id.find(main_id);
      if (limit == limit_by_main_id.end()) throw std::invalid_argument("Missing size/vt limit for main_id " + std::to_string(main_id));
      const int32_t size_limit = limits[limit->second * 3 + 1];
      const int32_t vt_limit = limits[limit->second * 3 + 2];
      if (size_limit <= 0 || vt_limit <= 0) throw std::invalid_argument("Invalid size/vt limit for main_id " + std::to_string(main_id));
      const int32_t begin = starts[main_id], end = starts[main_id + 1];
      if (end <= begin) throw std::invalid_argument("main_id " + std::to_string(main_id) + " has no candidate library cells");
      std::set<float> sizes;
      float lo = std::numeric_limits<float>::infinity(), hi = -std::numeric_limits<float>::infinity();
      for (int32_t c = begin; c < end; ++c) {
        // flat_libcell_info[:, 3].astype(np.int32) indexes the vt mask
        vt_mask[inst * num_vt + static_cast<int32_t>(info[c * 4 + 3])] = true;
        const float size = info[c * 4 + 2];
        sizes.insert(size);
        lo = std::min(lo, size);
        hi = std::max(hi, size);
      }
      size_lower[inst] = lo;
      size_upper[inst] = hi;
      int64_t nonzero_sizes = 0;
      for (float s : sizes) nonzero_sizes += s != 0.0f;
      if (nonzero_sizes > size_limit) throw std::invalid_argument("main_id " + std::to_string(main_id) + " has more sizes than declared size limit");
      int64_t vts = 0;
      for (int64_t v = 0; v < num_vt; ++v) vts += vt_mask[inst * num_vt + v];
      if (vts > vt_limit) throw std::invalid_argument("main_id " + std::to_string(main_id) + " has more VT types than declared vt limit");
      const int32_t offset = m.inst_libcell_offset.data[inst];
      if (offset < 0) continue;
      const int32_t c = begin + offset;
      if (c >= end) throw std::invalid_argument("inst_libcell_offset is outside candidate range for main_id " + std::to_string(main_id));
      cell_id[inst] = c;
      size_init[inst] = info[c * 4 + 2];
      leakage_init[inst] = m.flat_libcell_leakage.data[c];
      vt_init[inst * num_vt + static_cast<int32_t>(info[c * 4 + 3])] = 1.0f;
      is_sizeable[inst] = family_is_sizeable;
    }
    m.inst_cell_id = I32(std::move(cell_id));
    m.inst_size_init = F32(std::move(size_init));
    m.inst_leakage_init = F32(std::move(leakage_init));
    m.inst_vt_init = F32(std::move(vt_init), {num_insts, num_vt});
    m.inst_size_lower = F32(std::move(size_lower));
    m.inst_size_upper = F32(std::move(size_upper));
    m.inst_vt_mask = NdArray<bool>(std::move(vt_mask), {num_insts, num_vt});
    m.inst_is_sizeable = NdArray<bool>(std::move(is_sizeable));
  }

  m.f_delay = luts(t.f_delay_luts);
  m.r_delay = luts(t.r_delay_luts);
  m.f_trans = luts(t.f_trans_luts);
  m.r_trans = luts(t.r_trans_luts);
  m.f_check = luts(t.f_check_luts);
  m.r_check = luts(t.r_check_luts);

  m.cell_id_2_libpin_id_start = i32(t.cell_id_2_libpin_id_start);
  m.flat_lib_pin_names = t.flat_lib_pin_names;
  m.pin_2_libpin_offset = i32(t.pin_2_libpin_offset);
  const int64_t num_libpins = m.cell_id_2_libpin_id_start.size() ? m.cell_id_2_libpin_id_start.data.back() : 0;
  auto libpin_offsets = [&](const std::vector<int32_t>& values, const char* name) {
    if (static_cast<int64_t>(values.size()) != num_libpins) {
      throw std::invalid_argument(std::string(name) + " length must match number of lib pins");
    }
    return F32(std::vector<float>(values.begin(), values.end()));
  };
  m.flat_lib_pin_offset_x = libpin_offsets(t.flat_lib_pin_offset_x, "flat_lib_pin_offset_x");
  m.flat_lib_pin_offset_y = libpin_offsets(t.flat_lib_pin_offset_y, "flat_lib_pin_offset_y");
  m.flat_lib_pin_cap = f32(t.flat_lib_pin_cap);
  m.flat_lib_pin_rcap = f32(t.flat_lib_pin_rcap);
  m.flat_lib_pin_fcap = f32(t.flat_lib_pin_fcap);
  m.flat_lib_pin_cap_limit = f32(t.flat_lib_pin_cap_limit);
  m.flat_lib_pin_slew_limit = f32(t.flat_lib_pin_slew_limit);
  m.r_unit = t.r_unit;
  m.c_unit = t.c_unit;
  return m;
}

int64_t MacroPlaceDBTiming::apply_liberty_dont_use(
    const std::vector<std::filesystem::path>& lib_paths,
    const std::vector<std::string>& extra_dont_use_patterns) {
  const std::size_t num_cells = flat_libcell_names.size();
  if (num_cells == 0) return 0;
  if (flat_libcell_dont_use.size() != static_cast<int64_t>(num_cells)) {
    flat_libcell_dont_use = NdArray<bool>(std::vector<bool>(num_cells, false));
  }
  if (lib_paths.empty() && extra_dont_use_patterns.empty()) return 0;

  const auto flags = scan_liberty_dont_use_cells(lib_paths);
  if (flags.dont_use_cells.empty() && flags.dont_touch_cells.empty() &&
      extra_dont_use_patterns.empty()) {
    return 0;
  }

  int64_t marked = 0;
  for (std::size_t c = 0; c < num_cells; ++c) {
    const std::string& name = flat_libcell_names[c];
    bool is_du = flags.dont_use_cells.count(name) > 0 || flags.dont_touch_cells.count(name) > 0;
    if (!is_du) {
      for (const auto& pat : extra_dont_use_patterns) {
        if (!pat.empty() && wildcard_match_cell_name(pat, name)) {
          is_du = true;
          break;
        }
      }
    }
    if (is_du && !flat_libcell_dont_use.data[c]) {
      flat_libcell_dont_use.data[c] = true;
      ++marked;
    }
  }

  if (!flags.dont_touch_cells.empty() && inst_cell_id.size() == inst_is_sizeable.size()) {
    for (int64_t inst = 0; inst < inst_cell_id.size(); ++inst) {
      const int32_t c = inst_cell_id.data[inst];
      if (c >= 0 && static_cast<std::size_t>(c) < num_cells &&
          flags.dont_touch_cells.count(flat_libcell_names[static_cast<std::size_t>(c)]) > 0) {
        inst_is_sizeable.data[inst] = false;
      }
    }
  }
  return marked;
}

void MacroPlaceDBTiming::scale(float scale_factor) {
  for (auto* values : {&flat_libcell_width, &flat_libcell_height, &flat_lib_pin_offset_x, &flat_lib_pin_offset_y}) {
    for (auto& v : values->data) v *= scale_factor;
  }
}

template <typename Int>
std::pair<std::vector<int64_t>, int64_t> map_liberty_arc_transition_indices(
    int64_t source_cell, int64_t target_cell,
    const Int* arc_starts, int64_t cell_count,
    const Int* flat_arc_info, int64_t cols,
    const Int* check_types, int64_t check_type_count) {
  if (!(0 <= source_cell && source_cell < cell_count && 0 <= target_cell && target_cell < cell_count)) {
    throw std::runtime_error("runtime Liberty arc transition references an invalid cell: source="
                             + std::to_string(source_cell) + ", target=" + std::to_string(target_cell));
  }
  using Signature = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>;
  auto grouped = [&](int64_t cell) {
    std::map<Signature, std::vector<int64_t>> groups;
    for (int64_t arc = arc_starts[cell]; arc < arc_starts[cell + 1]; ++arc) {
      const auto* r = flat_arc_info + arc * cols;
      const int64_t ctype = (check_types && arc < check_type_count) ? static_cast<int64_t>(check_types[arc]) : 0;
      groups[{static_cast<int64_t>(r[0]), static_cast<int64_t>(r[1]),
              static_cast<int64_t>(r[4]), static_cast<int64_t>(r[5]), ctype}].push_back(arc);
    }
    return groups;
  };
  const auto source_groups = grouped(source_cell);
  const auto target_groups = grouped(target_cell);
  bool bad = source_groups.size() != target_groups.size();
  for (const auto& [sig, arcs] : source_groups) {
    auto it = target_groups.find(sig);
    if (it == target_groups.end() || it->second.size() > arcs.size()) bad = true;
  }
  if (bad) {
    throw std::runtime_error("fixed timing topology cannot represent the target Liberty arc schema: source_cell="
                             + std::to_string(source_cell) + ", target_cell=" + std::to_string(target_cell));
  }
  const int64_t source_begin = arc_starts[source_cell];
  std::vector<int64_t> mapping(static_cast<std::size_t>(arc_starts[source_cell + 1] - source_begin), 0);
  int64_t collapsed = 0;
  for (const auto& [sig, source_arcs] : source_groups) {
    const auto& target_arcs = target_groups.at(sig);
    for (std::size_t rank = 0; rank < source_arcs.size(); ++rank) {
      const std::size_t target_rank = std::min(rank, target_arcs.size() - 1);
      mapping[static_cast<std::size_t>(source_arcs[rank] - source_begin)] = target_arcs[target_rank];
      collapsed += rank >= target_arcs.size() ? 1 : 0;
    }
  }
  return {std::move(mapping), collapsed};
}

template std::pair<std::vector<int64_t>, int64_t> map_liberty_arc_transition_indices<int32_t>(
    int64_t, int64_t, const int32_t*, int64_t, const int32_t*, int64_t, const int32_t*, int64_t);
template std::pair<std::vector<int64_t>, int64_t> map_liberty_arc_transition_indices<int64_t>(
    int64_t, int64_t, const int64_t*, int64_t, const int64_t*, int64_t, const int64_t*, int64_t);

}  // namespace ecc_placeopt
