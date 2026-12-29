// Drive-type library of the typed candidate lane (P7 refactor, decision 48):
//   contract.BufferFamilyContract._typed_legal_table / _basic_reasons /
//     build_artifact (four_strength_table)                       :129-330
//   buffer_library.build_buffer_library_from_metadata and its bilinear
//     clamped LUT lookups                                        :37-716
//   drive_type_table.load_drive_type_table                       :122-238
//   segment_transfer/metadata_adapter.build_buffer_device_lut_from_metadata
//     (timing_sense=None: arc- and sense-averaged tables, merged axes,
//     linear extrapolation)                                      :1-297
// The Python dict library, the contract artifact and the BufferDeviceLut
// dataclass are replaced by BufferDriveLibrary. The phase (rise/fall) LUTs
// and DRV limits of the Python device LUT are not used by the candidate lane.

#include <ecc_placeopt/analysis/tech_design_scale.hpp>
#include <ecc_placeopt/ops/buffer_insertion/buffer_state.h>

#include <nlohmann/json.hpp>

#include "PlaceDBTiming.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace ecc_placeopt::ops {

namespace {

/// drive_type_table.EXPECTED_DRIVE_TYPE_MASTERS / ASAP7_DRIVE_TYPE_MASTERS
constexpr std::array<const char*, 4> kExpectedMasters = {"BUFX8H7L", "BUFX12H7L", "BUFX16H7L", "BUFX20H7L"};
constexpr std::array<const char*, 4> kAsap7Masters = {
    "BUFx4_ASAP7_75t_L", "BUFx8_ASAP7_75t_L", "BUFx12_ASAP7_75t_L", "BUFx24_ASAP7_75t_L"};
constexpr const char* kDriveTableSchema = "ecc.discrete_buffer_drive_strength.v1";

const std::array<const char*, 4>& resolve_drive_type_masters_for_library(const std::map<std::string, int64_t>& by_name) {
  const bool all_asap7 = std::all_of(kAsap7Masters.begin(), kAsap7Masters.end(),
                                     [&](const char* name) { return by_name.count(name) > 0; });
  return all_asap7 ? kAsap7Masters : kExpectedMasters;
}

/// _axis_bracket_with_status: finite axis values, clamp or extrapolate.
std::tuple<size_t, size_t, double> axis_bracket(const std::vector<double>& raw, double point, bool extrapolate) {
  std::vector<double> axis;
  for (const auto v : raw) {
    if (std::isfinite(v)) axis.push_back(v);
  }
  if (axis.empty()) return {0, 0, 0.0};
  const size_t last = axis.size() - 1;
  if (point <= axis.front()) {
    if (extrapolate && axis.size() > 1 && point < axis.front()) {
      const double denom = axis[1] - axis[0];
      return {0, 1, denom == 0.0 ? 0.0 : (point - axis[0]) / denom};
    }
    return {0, 0, 0.0};
  }
  if (point >= axis.back()) {
    if (extrapolate && axis.size() > 1 && point > axis.back()) {
      const double denom = axis[last] - axis[last - 1];
      return {last - 1, last, denom == 0.0 ? 0.0 : (point - axis[last - 1]) / denom};
    }
    return {last, last, 0.0};
  }
  for (size_t i = 0; i + 1 < axis.size(); ++i) {
    if (axis[i] <= point && point <= axis[i + 1]) {
      const double denom = axis[i + 1] - axis[i];
      return {i, i + 1, denom == 0.0 ? 0.0 : (point - axis[i]) / denom};
    }
  }
  return {last, last, 0.0};
}

/// lookup_lut_value_with_status_mode(boundary_mode=clamp) for a 2-D LUT.
double lookup_clamped(const python_interface::TimingLut& lut, double input_slew, double output_cap) {
  std::vector<double> values;
  for (const auto v : lut.values) {
    if (std::isfinite(v)) values.push_back(v);
  }
  const auto trans_dim = lut.dim[0], cap_dim = lut.dim[1];
  if (values.empty()) throw std::invalid_argument("missing LUT values");
  if (trans_dim == 0 || cap_dim == 0) throw std::runtime_error("ecc-placeopt: 1-D buffer LUTs are not migrated yet");
  if (values.size() < trans_dim * cap_dim) throw std::invalid_argument("2-D LUT values shorter than dimensions");
  const auto [t0, t1, ta] = axis_bracket(lut.axis1, input_slew, false);
  const auto [c0, c1, ca] = axis_bracket(lut.axis2, output_cap, false);
  auto at = [&](size_t t, size_t c) { return values[t * cap_dim + c]; };
  const double v0 = at(t0, c0) * (1.0 - ca) + at(t0, c1) * ca;
  const double v1 = at(t1, c0) * (1.0 - ca) + at(t1, c1) * ca;
  return v0 * (1.0 - ta) + v1 * ta;
}

/// _positive_input_cap: the smallest positive finite input pin cap.
double positive_input_cap(const python_interface::PlaceDBTiming& t, int64_t cell) {
  const auto& start = t.cell_id_2_libpin_id_start;
  if (cell < 0 || cell + 1 >= static_cast<int64_t>(start.size())) throw std::invalid_argument("missing libpin range");
  double best = std::numeric_limits<double>::infinity();
  bool found = false;
  for (int64_t i = start[cell]; i < std::min<int64_t>(start[cell + 1], t.flat_lib_pin_cap.size()); ++i) {
    const double cap = t.flat_lib_pin_cap[i];
    if (cap > 0.0 && std::isfinite(cap)) {
      best = std::min(best, cap);
      found = true;
    }
  }
  if (!found) throw std::invalid_argument("missing positive input cap for cell_id=" + std::to_string(cell));
  return best;
}

std::vector<int64_t> arc_ids(const python_interface::PlaceDBTiming& t, int64_t cell) {
  const auto& start = t.cell_id_2_arc_id_start;
  if (cell < 0 || cell + 1 >= static_cast<int64_t>(start.size())) throw std::invalid_argument("missing libarc range");
  std::vector<int64_t> ids;
  for (int64_t a = start[cell]; a < start[cell + 1]; ++a) ids.push_back(a);
  return ids;
}

/// lookup_buffer_{delay,transition}_from_metadata: mean over arcs of the f
/// then r table values.
double average_lookup(const python_interface::PlaceDBTiming& t, int64_t cell, bool delay, double slew, double cap) {
  const auto& f = delay ? t.f_delay_luts : t.f_trans_luts;
  const auto& r = delay ? t.r_delay_luts : t.r_trans_luts;
  double sum = 0.0;
  int64_t count = 0;
  for (const auto arc : arc_ids(t, cell)) {
    for (const auto* table : {&f, &r}) {
      if (arc >= static_cast<int64_t>(table->size())) throw std::invalid_argument("missing LUT for arc");
      const double v = lookup_clamped((*table)[arc], slew, cap);
      if (std::isfinite(v)) {
        sum += v;
        ++count;
      }
    }
  }
  if (!count) throw std::invalid_argument("missing finite LUT values for cell_id=" + std::to_string(cell));
  return sum / static_cast<double>(count);
}

bool same_axis(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::abs(a[i] - b[i]) > 1e-12) return false;
  }
  return true;
}

struct CellLut {
  std::vector<double> slew_axis, cap_axis;
  torch::Tensor table;  ///< [slew, cap] float64
};

std::vector<double> merge_axis(const std::vector<std::vector<double>>& axes);
torch::Tensor resample(const CellLut& lut, const std::vector<double>& slews, const std::vector<double>& caps);

/// _cell_average_lut(timing_sense=None): the mean of the f and r tables of
/// every arc (resampling onto a shared merged axis when rise/fall axes differ).
CellLut cell_average_lut(const python_interface::PlaceDBTiming& t, int64_t cell, bool delay) {
  const auto& f = delay ? t.f_delay_luts : t.f_trans_luts;
  const auto& r = delay ? t.r_delay_luts : t.r_trans_luts;
  std::vector<CellLut> raw_luts;
  std::vector<std::vector<double>> slew_axes, cap_axes;
  bool axes_match = true;
  for (const auto arc : arc_ids(t, cell)) {
    for (const auto* family : {&f, &r}) {
      const auto& lut = (*family)[arc];
      const auto dim0 = static_cast<int64_t>(lut.dim[0]), dim1 = static_cast<int64_t>(lut.dim[1]);
      if (dim0 <= 0 || dim1 <= 0) throw std::invalid_argument("missing 2-D buffer LUT");
      if (static_cast<int64_t>(lut.axis1.size()) != dim0 || static_cast<int64_t>(lut.axis2.size()) != dim1) {
        throw std::invalid_argument("buffer LUT axes do not match dim");
      }
      if (!raw_luts.empty() &&
          (!same_axis(raw_luts.front().slew_axis, lut.axis1) ||
           !same_axis(raw_luts.front().cap_axis, lut.axis2))) {
        axes_match = false;
      }
      std::vector<double> values(lut.values.begin(), lut.values.begin() + dim0 * dim1);
      raw_luts.push_back(CellLut{lut.axis1, lut.axis2, torch::tensor(values, torch::kDouble).view({dim0, dim1})});
      slew_axes.push_back(lut.axis1);
      cap_axes.push_back(lut.axis2);
    }
  }
  if (raw_luts.empty()) throw std::invalid_argument("missing buffer LUTs");
  CellLut out;
  std::vector<torch::Tensor> tables;
  tables.reserve(raw_luts.size());
  if (axes_match) {
    out.slew_axis = raw_luts.front().slew_axis;
    out.cap_axis = raw_luts.front().cap_axis;
    for (const auto& item : raw_luts) tables.push_back(item.table);
  } else {
    out.slew_axis = merge_axis(slew_axes);
    out.cap_axis = merge_axis(cap_axes);
    for (const auto& item : raw_luts) tables.push_back(resample(item, out.slew_axis, out.cap_axis));
  }
  out.table = torch::stack(tables).mean(0);
  return out;
}

std::vector<double> merge_axis(const std::vector<std::vector<double>>& axes) {
  std::set<double> values;
  for (const auto& axis : axes) {
    for (const auto v : axis) {
      if (std::isfinite(v)) values.insert(v);
    }
  }
  if (values.empty()) throw std::invalid_argument("cannot build shared LUT axis from empty axes");
  return std::vector<double>(values.begin(), values.end());
}

/// _resample_lut with extrapolation.
torch::Tensor resample(const CellLut& lut, const std::vector<double>& slews, const std::vector<double>& caps) {
  auto flat = lut.table.contiguous();
  const auto* v = flat.data_ptr<double>();
  const auto cap_count = lut.cap_axis.size();
  auto out = torch::empty({static_cast<int64_t>(slews.size()), static_cast<int64_t>(caps.size())}, torch::kDouble);
  auto* o = out.data_ptr<double>();
  for (size_t i = 0; i < slews.size(); ++i) {
    const auto [t0, t1, ta] = axis_bracket(lut.slew_axis, slews[i], true);
    for (size_t j = 0; j < caps.size(); ++j) {
      const auto [c0, c1, ca] = axis_bracket(lut.cap_axis, caps[j], true);
      const double v0 = v[t0 * cap_count + c0] * (1.0 - ca) + v[t0 * cap_count + c1] * ca;
      const double v1 = v[t1 * cap_count + c0] * (1.0 - ca) + v[t1 * cap_count + c1] * ca;
      o[i * caps.size() + j] = v0 * (1.0 - ta) + v1 * ta;
    }
  }
  return out;
}

void finish_drive_library(const python_interface::PlaceDBTiming& t, BufferDriveLibrary& library) {
  // _basic_reasons: one positive-cap input offset and nonempty arcs per master.
  std::set<int64_t> input_offsets;
  for (const auto& drive : library.drives) {
    const auto begin = t.cell_id_2_libpin_id_start.at(drive.cell_id), end = t.cell_id_2_libpin_id_start.at(drive.cell_id + 1);
    for (auto i = begin; i < end; ++i) {
      if (t.flat_lib_pin_cap.at(i) > 0.0) {
        input_offsets.insert(i - begin);
        break;
      }
    }
    if (t.cell_id_2_arc_id_start.at(drive.cell_id + 1) <= t.cell_id_2_arc_id_start.at(drive.cell_id)) {
      throw std::invalid_argument("typed buffer master has no timing arc: " + drive.master_name);
    }
  }
  if (input_offsets.size() > 1) throw std::invalid_argument("typed buffer masters disagree on the input pin offset");
  // build_buffer_library_from_metadata
  for (auto& drive : library.drives) {
    drive.input_cap = positive_input_cap(t, drive.cell_id);
    drive.delay = average_lookup(t, drive.cell_id, true, 0.0, drive.input_cap);
    drive.output_slew = average_lookup(t, drive.cell_id, false, 0.0, drive.input_cap);
  }
  // build_buffer_device_lut_from_metadata(timing_sense=None)
  std::vector<CellLut> delays, slews;
  std::vector<std::vector<double>> slew_axes, cap_axes;
  std::vector<double> input_caps;
  for (const auto& drive : library.drives) {
    input_caps.push_back(drive.input_cap);
    delays.push_back(cell_average_lut(t, drive.cell_id, true));
    slews.push_back(cell_average_lut(t, drive.cell_id, false));
    if (!same_axis(delays.back().slew_axis, slews.back().slew_axis) || !same_axis(delays.back().cap_axis, slews.back().cap_axis)) {
      throw std::invalid_argument("delay/trans LUT axes must match for " + drive.master_name);
    }
    slew_axes.push_back(delays.back().slew_axis);
    cap_axes.push_back(delays.back().cap_axis);
  }
  const auto shared_slew = merge_axis(slew_axes), shared_cap = merge_axis(cap_axes);
  std::vector<torch::Tensor> delay_tables, slew_tables;
  for (size_t i = 0; i < delays.size(); ++i) {
    delay_tables.push_back(resample(delays[i], shared_slew, shared_cap));
    slew_tables.push_back(resample(slews[i], shared_slew, shared_cap));
  }
  library.device_lut.input_cap_by_size = torch::tensor(input_caps, torch::kDouble);
  library.device_lut.input_slew_axis = torch::tensor(shared_slew, torch::kDouble);
  library.device_lut.output_load_axis = torch::tensor(shared_cap, torch::kDouble);
  library.device_lut.delay_lut = torch::stack(delay_tables);
  library.device_lut.output_slew_lut = torch::stack(slew_tables);
}

}  // namespace

BufferDriveLibrary build_drive_library(const python_interface::PlaceDBTiming& t, const std::filesystem::path& table_path) {
  // _typed_legal_table
  std::set<int64_t> candidate_main_ids(t.buffer_main_type_candidate_indices.begin(), t.buffer_main_type_candidate_indices.end());
  std::map<std::string, int64_t> by_name;
  for (size_t i = 0; i < t.flat_libcell_names.size() && i < t.flat_libcell_info.size(); ++i) by_name.emplace(t.flat_libcell_names[i], i);
  const auto& expected_masters = resolve_drive_type_masters_for_library(by_name);
  BufferDriveLibrary library;
  std::vector<std::string> missing;
  for (size_t type = 0; type < expected_masters.size(); ++type) {
    const std::string name = expected_masters[type];
    auto it = by_name.find(name);
    if (it == by_name.end()) {
      missing.push_back(name);
      continue;
    }
    const auto& info = t.flat_libcell_info[it->second];
    if (!candidate_main_ids.empty() && !candidate_main_ids.count(info.main_id)) {
      missing.push_back(name + ":not_buffer_family");
      continue;
    }
    BufferDrive drive;
    drive.drive_type_id = static_cast<int64_t>(type);
    drive.master_name = name;
    drive.cell_id = it->second;
    drive.main_type_index = info.main_id;
    drive.size_value = info.size_index;
    library.drives.push_back(drive);
  }
  if (!missing.empty()) throw std::invalid_argument("typed buffer contract is not ok: missing " + missing.front());
  finish_drive_library(t, library);
  // load_drive_type_table
  std::ifstream stream(table_path);
  if (!stream) throw std::runtime_error("cannot read drive-strength table " + table_path.string());
  const auto payload = nlohmann::json::parse(stream);
  if (payload.value("schema", "") != kDriveTableSchema) throw std::invalid_argument("unsupported drive-strength table schema");
  if (!payload.contains("units") || !payload["units"].is_object()) throw std::invalid_argument("drive-strength table requires units");
  const auto& rows = payload.at("buffers");
  if (!rows.is_array() || rows.size() != expected_masters.size()) throw std::invalid_argument("drive-strength table must contain exactly 4 buffers");
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& row = rows[i];
    if (row.at("drive_type_id").get<int64_t>() != static_cast<int64_t>(i) || row.at("master_name").get<std::string>() != expected_masters[i]) {
      throw std::invalid_argument("drive-strength table rows must follow the expected masters");
    }
    if (row.contains("cell_id") && !row["cell_id"].is_null() && row["cell_id"].get<int64_t>() != library.drives[i].cell_id) {
      throw std::invalid_argument("cell_id mismatch for " + library.drives[i].master_name);
    }
    if (!row.contains("drive_strength") || !std::isfinite(row["drive_strength"].get<double>())) {
      throw std::invalid_argument("drive_strength is missing for " + library.drives[i].master_name);
    }
  }
  return library;
}

BufferDriveLibrary build_fast_buffer_drive_library(const python_interface::PlaceDB& /*geometry*/,
                                                   const python_interface::PlaceDBTiming& timing,
                                                   double /*r_unit*/, double /*c_unit*/) {
  struct CandBuf {
    int64_t cell_id = -1;
    std::string name;
    int64_t main_id = -1;
    double size_value = 0.0;
    double intrinsic_delay = 0.0;
    double target_load = 0.0;
  };

  auto isDisallowedSpecialBufferName = [](const std::string& upper) {
    return upper.find("CLK") != std::string::npos || upper.find("CKB") != std::string::npos ||
           upper.find("CKBUF") != std::string::npos || upper.find("ICG") != std::string::npos ||
           upper.find("TBUF") != std::string::npos || upper.find("BUFT") != std::string::npos ||
           upper.find("BUFIF") != std::string::npos || upper.find("EBUF") != std::string::npos ||
           upper.find("TRI") != std::string::npos || upper.find("ISO") != std::string::npos ||
           upper.find("AOBUF") != std::string::npos || upper.find("LVL") != std::string::npos ||
           upper.find("CLAMP") != std::string::npos;
  };

  auto isVerifiedPlainBuffer = [&](size_t cell_id, const std::string& name) -> bool {
    if (analysis::isDelayCellName(name)) return false;
    std::string upper = name;
    for (char& ch : upper) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    if (isDisallowedSpecialBufferName(upper)) return false;

    // Require physical single-row dimensions when cell dimensions are populated.
    if (cell_id < timing.flat_libcell_width.size() && timing.flat_libcell_width[cell_id] <= 0.0) {
      return false;
    }
    if (cell_id < timing.flat_libcell_height.size() && timing.flat_libcell_height[cell_id] <= 0.0) {
      return false;
    }

    // Require exactly 2 signal pins (1 positive-cap input + 1 output) when pin metadata exists.
    if (cell_id + 1 >= timing.cell_id_2_libpin_id_start.size()) return false;
    const int64_t p0 = timing.cell_id_2_libpin_id_start[cell_id];
    const int64_t p1 = timing.cell_id_2_libpin_id_start[cell_id + 1];
    if (p0 < 0 || p1 - p0 != 2) return false;
    if (static_cast<size_t>(p1) > timing.flat_lib_pin_cap.size()) return false;
    int pos_cap_pins = 0;
    for (int64_t p = p0; p < p1; ++p) {
      if (timing.flat_lib_pin_cap[static_cast<size_t>(p)] > 0.0) ++pos_cap_pins;
    }
    if (pos_cap_pins != 1) return false;

    // Require at least 1 combinational, strictly positive-unate timing arc on a single (in -> out)
    // pin pair, with no clock-triggered, check, or latch-data arcs.
    if (cell_id + 1 >= timing.cell_id_2_arc_id_start.size()) return false;
    const int64_t a0 = timing.cell_id_2_arc_id_start[cell_id];
    const int64_t a1 = timing.cell_id_2_arc_id_start[cell_id + 1];
    if (a0 < 0 || a1 <= a0) return false;
    if (static_cast<size_t>(a1) > timing.flat_libarc_info.size()) return false;
    std::string src_port;
    std::string dst_port;
    for (int64_t a = a0; a < a1; ++a) {
      const auto& arc = timing.flat_libarc_info[static_cast<size_t>(a)];
      // Positive-unate == +1; reject inverting (-1), non-unate (0), or clock-triggered (trigger != 0).
      if (arc.sense != 1 || arc.trigger != 0) return false;
      if (static_cast<size_t>(a) < timing.flat_libarc_check_types.size() &&
          timing.flat_libarc_check_types[static_cast<size_t>(a)] != 0) {
        return false;
      }
      if (static_cast<size_t>(a) < timing.flat_libarc_is_latch_data.size() &&
          timing.flat_libarc_is_latch_data[static_cast<size_t>(a)]) {
        return false;
      }
      if (arc.source_port.empty() || arc.sink_port.empty() || arc.source_port == arc.sink_port) {
        return false;
      }
      if (src_port.empty()) {
        src_port = arc.source_port;
        dst_port = arc.sink_port;
      } else if (arc.source_port != src_port || arc.sink_port != dst_port) {
        return false;
      }
    }
    return !src_port.empty();
  };

  std::set<int64_t> candidate_main_ids(timing.buffer_main_type_candidate_indices.begin(),
                                       timing.buffer_main_type_candidate_indices.end());
  if (candidate_main_ids.empty() && timing.buffer_main_type_index >= 0) {
    candidate_main_ids.insert(timing.buffer_main_type_index);
  }

  std::vector<CandBuf> cands;
  const size_t n = std::min(timing.flat_libcell_names.size(), timing.flat_libcell_info.size());
  for (size_t i = 0; i < n; ++i) {
    const auto& name = timing.flat_libcell_names[i];
    const auto& info = timing.flat_libcell_info[i];
    if (!candidate_main_ids.empty() && candidate_main_ids.count(info.main_id) == 0) {
      continue;
    }
    if (!isVerifiedPlainBuffer(i, name)) continue;
    double intr = 0.0;
    double cap_load = 0.02;
    const int64_t a0 = timing.cell_id_2_arc_id_start[i];
    const int64_t a1 = timing.cell_id_2_arc_id_start[i + 1];
    if (a0 < a1 && static_cast<size_t>(a0) < timing.r_delay_luts.size()) {
      const auto& lut = timing.r_delay_luts[static_cast<size_t>(a0)];
      if (!lut.values.empty()) intr = lut.values.front();
      if (!lut.axis2.empty()) cap_load = std::max(1e-4, lut.axis2.back() * 0.5);
    }
    cands.push_back({static_cast<int64_t>(i), name, info.main_id,
                     static_cast<double>(info.size_index), intr, cap_load});
  }
  if (cands.empty()) {
    throw std::runtime_error("fast_buffers produced zero verified non-inverting candidate buffers");
  }
  std::sort(cands.begin(), cands.end(), [](const CandBuf& a, const CandBuf& b) {
    if (a.size_value != b.size_value) return a.size_value < b.size_value;
    return a.name < b.name;
  });
  double fastest = std::numeric_limits<double>::infinity();
  for (const auto& c : cands) {
    if (c.intrinsic_delay > 0.0 && std::isfinite(c.intrinsic_delay)) {
      fastest = std::min(fastest, c.intrinsic_delay);
    }
  }
  constexpr double kDelayCellIntrinsicRatio = 2.0;
  BufferDriveLibrary library;
  for (const auto& c : cands) {
    if (std::isfinite(fastest) && c.intrinsic_delay > kDelayCellIntrinsicRatio * fastest) continue;
    BufferDrive drive;
    drive.drive_type_id = static_cast<int64_t>(library.drives.size());
    drive.master_name = c.name;
    drive.cell_id = c.cell_id;
    drive.main_type_index = c.main_id;
    drive.size_value = c.size_value;
    drive.target_load = c.target_load;
    library.drives.push_back(std::move(drive));
  }
  if (library.drives.empty()) {
    throw std::runtime_error("fast_buffers produced zero non-delay candidate buffers");
  }
  finish_drive_library(timing, library);
  return library;
}

}  // namespace ecc_placeopt::ops
