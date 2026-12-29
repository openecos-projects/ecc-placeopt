// Native Route-B segment-count topology and fixed-device builders.

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_topology.h>
#include <ecc_placeopt/macro_place_db_timing.h>

#include "PlaceDBTiming.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ecc_placeopt::ops {
namespace {

template <typename T>
std::vector<T> tensor_values(const torch::Tensor& value, torch::ScalarType dtype) {
  TORCH_CHECK(value.defined(), "segment-count topology input tensor is undefined");
  auto copy = value.detach().to(torch::kCPU, dtype).contiguous();
  const auto* begin = copy.data_ptr<T>();
  return std::vector<T>(begin, begin + copy.numel());
}

std::vector<int64_t> integer_values(const torch::Tensor& value) {
  return tensor_values<int64_t>(value, torch::kLong);
}

std::vector<double> real_values(const torch::Tensor& value) {
  return tensor_values<double>(value, torch::kDouble);
}

int64_t py_round(double value) { return static_cast<int64_t>(std::nearbyint(value)); }

torch::Tensor long_tensor(const std::vector<int64_t>& values) {
  return torch::tensor(values, torch::TensorOptions().dtype(torch::kLong));
}

torch::Tensor real_tensor(const std::vector<double>& values) {
  return torch::tensor(values, torch::TensorOptions().dtype(torch::kDouble));
}

struct LiveArrays {
  std::vector<int64_t> topo, topo_start, pin_fa;
  std::vector<double> node_x, node_y, node_x_dbu, node_y_dbu;
};

struct NetTree {
  int64_t net_id = -1, driver_pin = -1;
  std::vector<int64_t> pins, preorder;
  std::unordered_map<int64_t, std::vector<int64_t>> children;
  std::unordered_map<int64_t, int64_t> parent;
  std::unordered_map<int64_t, int64_t> depth;
  std::unordered_map<int64_t, int64_t> local;
};

bool finite_node(const LiveArrays& live, int64_t node) {
  return node >= 0 && node < static_cast<int64_t>(live.node_x.size())
      && std::isfinite(live.node_x[node]) && std::isfinite(live.node_y[node])
      && std::isfinite(live.node_x_dbu[node]) && std::isfinite(live.node_y_dbu[node]);
}

bool build_net_tree(const CandidateSetInputs& in, const LiveArrays& live, int64_t net_id,
                    NetTree& result) {
  if (!in.flat_net2pin || !in.flat_net2pin_start || !in.net2driver) return false;
  const auto& pin_start = *in.flat_net2pin_start;
  if (net_id < 0 || net_id + 1 >= static_cast<int64_t>(pin_start.size())) return false;
  const auto begin = pin_start[net_id], end = pin_start[net_id + 1];
  if (begin < 0 || end <= begin || end > static_cast<int64_t>(in.flat_net2pin->size()) || end - begin <= 1) return false;
  const auto driver = net_id < static_cast<int64_t>(in.net2driver->size()) ? (*in.net2driver)[net_id] : -1;
  if (driver < 0 || std::find(in.flat_net2pin->begin() + begin, in.flat_net2pin->begin() + end, driver)
      == in.flat_net2pin->begin() + end) return false;
  if (net_id + 1 >= static_cast<int64_t>(live.topo_start.size())) return false;
  const auto topo_begin = live.topo_start[net_id], topo_end = live.topo_start[net_id + 1];
  if (topo_begin < 0 || topo_end <= topo_begin || topo_end > static_cast<int64_t>(live.topo.size())) return false;
  if (driver >= static_cast<int64_t>(live.pin_fa.size()) || live.pin_fa[driver] >= 0) return false;

  const size_t approx_nodes =
      static_cast<size_t>((end - begin) + (topo_end - topo_begin)) + 4u;
  std::unordered_set<int64_t> nodes;
  nodes.reserve(approx_nodes);
  for (auto idx = begin; idx < end; ++idx) nodes.insert((*in.flat_net2pin)[idx]);
  result.parent.reserve(approx_nodes);
  result.children.reserve(approx_nodes);
  for (auto offset = topo_begin; offset < topo_end; ++offset) {
    const auto node = live.topo[offset];
    if (node < 0 || node >= static_cast<int64_t>(live.pin_fa.size())) return false;
    nodes.insert(node);
    const auto parent = live.pin_fa[node];
    if (parent >= 0) {
      nodes.insert(parent);
      if (node == driver || result.parent.count(node)) return false;
      result.parent.emplace(node, parent);
      result.children[parent].push_back(node);
    }
  }
  if (!nodes.count(driver) || result.parent.size() != nodes.size() - 1) return false;
  for (const auto node : nodes) result.children.try_emplace(node);
  for (auto& [node, children] : result.children) {
    std::sort(children.begin(), children.end());
    if (std::adjacent_find(children.begin(), children.end()) != children.end()) return false;
  }
  result.preorder.reserve(nodes.size());
  std::vector<int64_t> stack{driver};
  std::unordered_set<int64_t> visited;
  visited.reserve(nodes.size() * 2u + 4u);
  while (!stack.empty()) {
    const auto node = stack.back();
    stack.pop_back();
    if (!visited.insert(node).second) return false;
    result.preorder.push_back(node);
    const auto& children = result.children[node];
    for (auto it = children.rbegin(); it != children.rend(); ++it) stack.push_back(*it);
  }
  if (visited.size() != nodes.size()) return false;
  for (const auto node : result.preorder) if (!finite_node(live, node)) return false;
  result.depth.reserve(nodes.size() * 2u + 4u);
  result.depth[driver] = 0;
  std::deque<int64_t> queue{driver};
  while (!queue.empty()) {
    const auto node = queue.front();
    queue.pop_front();
    for (const auto child : result.children[node]) {
      result.depth[child] = result.depth[node] + 1;
      queue.push_back(child);
    }
  }
  result.net_id = net_id;
  result.driver_pin = driver;
  result.pins.assign(in.flat_net2pin->begin() + begin, in.flat_net2pin->begin() + end);
  return true;
}

struct SegmentRow {
  int64_t net_id = -1, net_index = -1, parent = -1, child = -1;
  int64_t parent_x = 0, parent_y = 0, child_x = 0, child_y = 0;
};

std::vector<double> split_fractions(const SegmentRow& row, int64_t count) {
  if (count <= 0) return {1.0};
  const double px = row.parent_x, py = row.parent_y;
  const double dx = static_cast<double>(row.child_x - row.parent_x);
  const double dy = static_cast<double>(row.child_y - row.parent_y);
  const double length_sq = dx * dx + dy * dy;
  std::vector<double> cuts;
  cuts.reserve(static_cast<size_t>(count));
  for (int64_t index = 0; index < count; ++index) {
    const double ideal = static_cast<double>(index + 1) / static_cast<double>(count + 1);
    const double qx = std::nearbyint(px + dx * ideal), qy = std::nearbyint(py + dy * ideal);
    double ratio = length_sq > 0.0 ? ((qx - px) * dx + (qy - py) * dy) / length_sq : ideal;
    cuts.push_back(std::clamp(ratio, 0.0, 1.0));
  }
  std::sort(cuts.begin(), cuts.end());
  std::vector<double> fractions(static_cast<size_t>(count + 1), 0.0);
  double previous = 0.0;
  for (int64_t index = 0; index < count; ++index) {
    fractions[static_cast<size_t>(index)] = std::max(0.0, cuts[static_cast<size_t>(index)] - previous);
    previous = cuts[static_cast<size_t>(index)];
  }
  fractions[static_cast<size_t>(count)] = std::max(0.0, 1.0 - previous);
  return fractions;
}

struct AxisBracket {
  size_t lo = 0, hi = 0;
  double alpha = 0.0;
};

AxisBracket bracket(const std::vector<double>& axis, double point, bool extrapolate = false) {
  if (axis.empty()) throw std::invalid_argument("fixed buffer LUT has an empty axis");
  if (axis.size() == 1 || point <= axis.front()) {
    if (extrapolate && axis.size() > 1 && point < axis.front()) {
      const auto denom = axis[1] - axis[0];
      return {0, 1, denom == 0.0 ? 0.0 : (point - axis[0]) / denom};
    }
    return {0, 0, 0.0};
  }
  if (point >= axis.back()) {
    if (extrapolate && axis.size() > 1 && point > axis.back()) {
      const auto last = axis.size() - 1;
      const auto denom = axis[last] - axis[last - 1];
      return {last - 1, last, denom == 0.0 ? 0.0 : (point - axis[last - 1]) / denom};
    }
    return {axis.size() - 1, axis.size() - 1, 0.0};
  }
  for (size_t index = 0; index + 1 < axis.size(); ++index) {
    if (axis[index] <= point && point <= axis[index + 1]) {
      const auto denom = axis[index + 1] - axis[index];
      return {index, index + 1, denom == 0.0 ? 0.0 : (point - axis[index]) / denom};
    }
  }
  return {axis.size() - 1, axis.size() - 1, 0.0};
}

double lookup(const python_interface::TimingLut& lut, double slew, double cap) {
  const auto rows = static_cast<size_t>(lut.dim[0]), cols = static_cast<size_t>(lut.dim[1]);
  if (!rows || !cols || lut.values.size() < rows * cols || lut.axis1.size() < rows || lut.axis2.size() < cols) {
    throw std::invalid_argument("fixed buffer LUT has invalid dimensions");
  }
  const auto t = bracket(lut.axis1, slew), c = bracket(lut.axis2, cap);
  const auto at = [&](size_t row, size_t col) { return lut.values[row * cols + col]; };
  const auto v00 = at(t.lo, c.lo), v01 = at(t.lo, c.hi), v10 = at(t.hi, c.lo), v11 = at(t.hi, c.hi);
  const auto low = v00 * (1.0 - c.alpha) + v01 * c.alpha;
  const auto high = v10 * (1.0 - c.alpha) + v11 * c.alpha;
  const auto value = low * (1.0 - t.alpha) + high * t.alpha;
  if (!std::isfinite(value)) throw std::invalid_argument("fixed buffer LUT lookup is non-finite");
  return value;
}

double positive_input_cap(const python_interface::PlaceDBTiming& timing, int64_t cell, int phase = -1) {
  if (cell < 0 || cell + 1 >= static_cast<int64_t>(timing.cell_id_2_libpin_id_start.size())) {
    throw std::invalid_argument("fixed buffer cell has no libpin range");
  }
  double result = std::numeric_limits<double>::infinity();
  const auto* caps = &timing.flat_lib_pin_cap;
  if (phase == 1 && !timing.flat_lib_pin_rcap.empty()) caps = &timing.flat_lib_pin_rcap;
  if (phase == 0 && !timing.flat_lib_pin_fcap.empty()) caps = &timing.flat_lib_pin_fcap;
  for (auto index = timing.cell_id_2_libpin_id_start[cell]; index < timing.cell_id_2_libpin_id_start[cell + 1]; ++index) {
    if (index >= 0 && index < static_cast<int64_t>(caps->size())
        && (*caps)[index] > 0.0 && std::isfinite((*caps)[index])) {
      result = std::min(result, (*caps)[index]);
    }
  }
  if (!std::isfinite(result)) throw std::invalid_argument("fixed buffer cell has no positive input cap");
  return result;
}

double average_lut(const python_interface::PlaceDBTiming& timing, int64_t cell, bool delay,
                   double input_slew, double output_cap) {
  if (cell < 0 || cell + 1 >= static_cast<int64_t>(timing.cell_id_2_arc_id_start.size())) {
    throw std::invalid_argument("fixed buffer cell has no arc range");
  }
  const auto& fall = delay ? timing.f_delay_luts : timing.f_trans_luts;
  const auto& rise = delay ? timing.r_delay_luts : timing.r_trans_luts;
  double total = 0.0;
  int64_t count = 0;
  for (auto arc = timing.cell_id_2_arc_id_start[cell]; arc < timing.cell_id_2_arc_id_start[cell + 1]; ++arc) {
    for (const auto* family : {&fall, &rise}) {
      if (arc < 0 || arc >= static_cast<int64_t>(family->size())) throw std::invalid_argument("fixed buffer arc LUT is missing");
      total += lookup((*family)[arc], input_slew, output_cap);
      ++count;
    }
  }
  if (!count) throw std::invalid_argument("fixed buffer cell has no timing arcs");
  return total / static_cast<double>(count);
}

python_interface::TimingLut macro_lut(const MacroPlaceDBLuts& family, int64_t arc) {
  if (arc < 0 || family.dim.shape.size() < 2 || family.dim.shape[0] <= arc
      || family.dim.shape[1] < 2 || arc * family.dim.shape[1] + 1 >= static_cast<int64_t>(family.dim.data.size())) {
    throw std::invalid_argument("fixed buffer macro LUT has invalid dimensions");
  }
  const auto rows = static_cast<int64_t>(family.dim.shape[0]);
  (void)rows;
  const auto trans = static_cast<int64_t>(family.dim.data[arc * 2]);
  const auto caps = static_cast<int64_t>(family.dim.data[arc * 2 + 1]);
  if (trans <= 0 || caps <= 0 || family.trans_table.shape.size() < 2 || family.cap_table.shape.size() < 2
      || family.values.shape.size() < 2 || family.trans_table.shape[0] <= arc || family.cap_table.shape[0] <= arc
      || family.values.shape[0] <= arc) {
    throw std::invalid_argument("fixed buffer macro LUT has missing dimensions");
  }
  const auto value_stride = family.values.shape[1];
  const auto trans_stride = family.trans_table.shape[1];
  const auto cap_stride = family.cap_table.shape[1];
  if (trans_stride < trans || cap_stride < caps || value_stride < trans * caps) {
    throw std::invalid_argument("fixed buffer macro LUT row is shorter than dimensions");
  }
  python_interface::TimingLut lut;
  lut.dim = {static_cast<size_t>(trans), static_cast<size_t>(caps)};
  lut.values.assign(family.values.data.begin() + arc * value_stride,
                    family.values.data.begin() + arc * value_stride + trans * caps);
  lut.axis1.assign(family.trans_table.data.begin() + arc * trans_stride,
                  family.trans_table.data.begin() + arc * trans_stride + trans);
  lut.axis2.assign(family.cap_table.data.begin() + arc * cap_stride,
                  family.cap_table.data.begin() + arc * cap_stride + caps);
  return lut;
}

double positive_input_cap(const MacroPlaceDBTiming& timing, int64_t cell, int phase = -1) {
  const auto& start = timing.cell_id_2_libpin_id_start.data;
  if (cell < 0 || cell + 1 >= static_cast<int64_t>(start.size())) {
    throw std::invalid_argument("fixed buffer macro cell has no libpin range");
  }
  double result = std::numeric_limits<double>::infinity();
  const auto* caps = &timing.flat_lib_pin_cap.data;
  if (phase == 1 && !timing.flat_lib_pin_rcap.data.empty()) caps = &timing.flat_lib_pin_rcap.data;
  if (phase == 0 && !timing.flat_lib_pin_fcap.data.empty()) caps = &timing.flat_lib_pin_fcap.data;
  for (auto index = start[cell]; index < start[cell + 1]; ++index) {
    if (index >= 0 && index < static_cast<int64_t>(caps->size())
        && (*caps)[index] > 0.0 && std::isfinite((*caps)[index])) {
      result = std::min(result, static_cast<double>((*caps)[index]));
    }
  }
  if (!std::isfinite(result)) throw std::invalid_argument("fixed buffer macro cell has no positive input cap");
  return result;
}

double average_lut(const MacroPlaceDBTiming& timing, int64_t cell, bool delay,
                   double input_slew, double output_cap) {
  const auto& start = timing.cell_id_2_arc_id_start.data;
  if (cell < 0 || cell + 1 >= static_cast<int64_t>(start.size())) {
    throw std::invalid_argument("fixed buffer macro cell has no arc range");
  }
  const auto& fall = delay ? timing.f_delay : timing.f_trans;
  const auto& rise = delay ? timing.r_delay : timing.r_trans;
  double total = 0.0;
  int64_t count = 0;
  for (auto arc = start[cell]; arc < start[cell + 1]; ++arc) {
    for (const auto* family : {&fall, &rise}) {
      const auto lut = macro_lut(*family, arc);
      total += lookup(lut, input_slew, output_cap);
      ++count;
    }
  }
  if (!count) throw std::invalid_argument("fixed buffer macro cell has no timing arcs");
  return total / static_cast<double>(count);
}

struct AverageCellLut {
  std::vector<double> slew_axis, load_axis;
  std::vector<double> delay_values, slew_values;
  size_t rows = 0, cols = 0;
};

bool same_axis(const std::vector<double>& lhs, const std::vector<double>& rhs) {
  if (lhs.size() != rhs.size()) return false;
  for (size_t index = 0; index < lhs.size(); ++index) {
    if (std::abs(lhs[index] - rhs[index]) > 1e-12) return false;
  }
  return true;
}

/// Average one cell's Liberty tables.  `phase` is -1 for the
/// timing_sense=None contract, 1 for rise and 0 for fall.  The Python
/// metadata adapter builds the phase LUTs from one sense only and the base
/// LUT from both senses.
template <typename LutGetter, typename ArcRangeGetter>
AverageCellLut average_cell_lut(int64_t cell, LutGetter get_lut, ArcRangeGetter arc_range, int phase = -1) {
  std::vector<python_interface::TimingLut> delays, slews;
  const auto [arc_begin, arc_end] = arc_range(cell);
  for (int64_t arc = arc_begin; arc < arc_end; ++arc) {
    if (phase != 1) {
      delays.push_back(get_lut(true, false, arc));
      slews.push_back(get_lut(false, false, arc));
    }
    if (phase != 0) {
      delays.push_back(get_lut(true, true, arc));
      slews.push_back(get_lut(false, true, arc));
    }
  }
  if (delays.empty() || slews.size() != delays.size()) {
    throw std::invalid_argument("fixed buffer device LUT has no complete timing arcs");
  }
  const auto rows = static_cast<size_t>(delays.front().dim[0]);
  const auto cols = static_cast<size_t>(delays.front().dim[1]);
  if (!rows || !cols || delays.front().axis1.size() != rows || delays.front().axis2.size() != cols) {
    throw std::invalid_argument("fixed buffer device LUT needs a non-empty 2-D table");
  }
  const auto check_axes = [&](const python_interface::TimingLut& lut) {
    if (lut.dim[0] != rows || lut.dim[1] != cols || lut.axis1.size() != rows || lut.axis2.size() != cols
        || !same_axis(lut.axis1, delays.front().axis1) || !same_axis(lut.axis2, delays.front().axis2)) {
      throw std::invalid_argument("fixed buffer device LUT axes differ across timing arcs");
    }
  };
  for (const auto& lut : delays) check_axes(lut);
  for (const auto& lut : slews) check_axes(lut);
  AverageCellLut result;
  result.rows = rows;
  result.cols = cols;
  result.slew_axis = delays.front().axis1;
  result.load_axis = delays.front().axis2;
  result.delay_values.assign(rows * cols, 0.0);
  result.slew_values.assign(rows * cols, 0.0);
  for (size_t index = 0; index < delays.size(); ++index) {
    if (delays[index].values.size() < rows * cols || slews[index].values.size() < rows * cols) {
      throw std::invalid_argument("fixed buffer device LUT values are shorter than dimensions");
    }
    for (size_t cell_index = 0; cell_index < rows * cols; ++cell_index) {
      result.delay_values[cell_index] += delays[index].values[cell_index];
      result.slew_values[cell_index] += slews[index].values[cell_index];
    }
  }
  const auto scale = 1.0 / static_cast<double>(delays.size());
  for (auto& value : result.delay_values) value *= scale;
  for (auto& value : result.slew_values) value *= scale;
  return result;
}

double sample_average_cell_lut(const AverageCellLut& lut, const std::vector<double>& values,
                               double input_slew, double output_load) {
  const auto t = bracket(lut.slew_axis, input_slew, true);
  const auto c = bracket(lut.load_axis, output_load, true);
  const auto at = [&](size_t row, size_t col) { return values[row * lut.cols + col]; };
  const auto low = at(t.lo, c.lo) * (1.0 - c.alpha) + at(t.lo, c.hi) * c.alpha;
  const auto high = at(t.hi, c.lo) * (1.0 - c.alpha) + at(t.hi, c.hi) * c.alpha;
  return low * (1.0 - t.alpha) + high * t.alpha;
}

/// Build the timing_sense=None device LUT consumed by the segment-transfer
/// backend.  The fixed-buffer Route-B lane still retains every legal size row;
/// the fixed master is represented by `FixedBufferDeviceValues::fixed_bsu_index`.
/// Each cell's rise/fall arcs are averaged first, then all cell tables are
/// resampled onto one merged axis pair using the metadata adapter's linear
/// extrapolation rule.
template <typename LutGetter, typename ArcRangeGetter>
BufferDeviceLut build_device_lut_common(const std::vector<int64_t>& cells,
                                        const std::vector<double>& input_caps,
                                        LutGetter get_lut, ArcRangeGetter arc_range,
                                        int phase = -1) {
  if (cells.empty() || cells.size() != input_caps.size()) {
    throw std::invalid_argument("fixed buffer device LUT has no legal cells");
  }
  std::vector<AverageCellLut> per_cell;
  per_cell.reserve(cells.size());
  std::set<double> merged_slew, merged_load;
  for (size_t index = 0; index < cells.size(); ++index) {
    per_cell.push_back(average_cell_lut(cells[index], get_lut, arc_range, phase));
    for (const auto value : per_cell.back().slew_axis) if (std::isfinite(value)) merged_slew.insert(value);
    for (const auto value : per_cell.back().load_axis) if (std::isfinite(value)) merged_load.insert(value);
  }
  if (merged_slew.empty() || merged_load.empty()) {
    throw std::invalid_argument("fixed buffer device LUT has empty merged axes");
  }
  const std::vector<double> slew_axis(merged_slew.begin(), merged_slew.end());
  const std::vector<double> load_axis(merged_load.begin(), merged_load.end());
  const auto table_size = slew_axis.size() * load_axis.size();
  std::vector<double> delay_values(cells.size() * table_size, 0.0);
  std::vector<double> slew_values(cells.size() * table_size, 0.0);
  for (size_t cell = 0; cell < per_cell.size(); ++cell) {
    for (size_t slew = 0; slew < slew_axis.size(); ++slew) {
      for (size_t load = 0; load < load_axis.size(); ++load) {
        const auto index = cell * table_size + slew * load_axis.size() + load;
        delay_values[index] = sample_average_cell_lut(per_cell[cell], per_cell[cell].delay_values,
                                                      slew_axis[slew], load_axis[load]);
        slew_values[index] = sample_average_cell_lut(per_cell[cell], per_cell[cell].slew_values,
                                                     slew_axis[slew], load_axis[load]);
      }
    }
  }
  BufferDeviceLut result;
  result.input_cap_by_size = torch::tensor(input_caps, torch::kFloat64);
  result.input_slew_axis = torch::tensor(slew_axis, torch::kFloat64);
  result.output_load_axis = torch::tensor(load_axis, torch::kFloat64);
  result.delay_lut = torch::tensor(delay_values, torch::kFloat64)
                        .view({static_cast<int64_t>(cells.size()), static_cast<int64_t>(slew_axis.size()),
                               static_cast<int64_t>(load_axis.size())});
  result.output_slew_lut = torch::tensor(slew_values, torch::kFloat64)
                               .view({static_cast<int64_t>(cells.size()), static_cast<int64_t>(slew_axis.size()),
                                      static_cast<int64_t>(load_axis.size())});
  return result;
}

BufferDeviceLut device_lut(const python_interface::PlaceDBTiming& timing, int64_t cell, double input_cap) {
  const auto range = [&](int64_t value) {
    return std::pair<int64_t, int64_t>{timing.cell_id_2_arc_id_start[value], timing.cell_id_2_arc_id_start[value + 1]};
  };
  const auto getter = [&](bool delay, bool rise, int64_t arc) -> python_interface::TimingLut {
    const auto& family = delay ? (rise ? timing.r_delay_luts : timing.f_delay_luts)
                               : (rise ? timing.r_trans_luts : timing.f_trans_luts);
    if (arc < 0 || arc >= static_cast<int64_t>(family.size())) throw std::invalid_argument("fixed buffer LUT arc is missing");
    return family[arc];
  };
  return build_device_lut_common(std::vector<int64_t>{cell}, std::vector<double>{input_cap}, getter, range);
}

BufferDeviceLut device_lut(const MacroPlaceDBTiming& timing, int64_t cell, double input_cap) {
  const auto range = [&](int64_t value) {
    return std::pair<int64_t, int64_t>{timing.cell_id_2_arc_id_start.data[value], timing.cell_id_2_arc_id_start.data[value + 1]};
  };
  const auto getter = [&](bool delay, bool rise, int64_t arc) -> python_interface::TimingLut {
    const auto& family = delay ? (rise ? timing.r_delay : timing.f_delay)
                               : (rise ? timing.r_trans : timing.f_trans);
    return macro_lut(family, arc);
  };
  return build_device_lut_common(std::vector<int64_t>{cell}, std::vector<double>{input_cap}, getter, range);
}

struct LegalBufferSelection {
  std::vector<int64_t> cells;
  int64_t fixed_bsu_index = 0;
};

bool is_verified_plain_buffer_cell(const python_interface::PlaceDBTiming& timing, int64_t cell_id) {
  if (cell_id < 0 || static_cast<size_t>(cell_id) >= timing.flat_libcell_names.size()) return false;
  if (static_cast<size_t>(cell_id + 1) < timing.cell_id_2_libpin_id_start.size()) {
    const int64_t p0 = timing.cell_id_2_libpin_id_start[static_cast<size_t>(cell_id)];
    const int64_t p1 = timing.cell_id_2_libpin_id_start[static_cast<size_t>(cell_id + 1)];
    if (p0 < 0 || p1 <= p0 || p1 - p0 > 2) return false;
  }
  if (!timing.flat_libarc_info.empty() &&
      static_cast<size_t>(cell_id + 1) < timing.cell_id_2_arc_id_start.size()) {
    const int64_t a0 = timing.cell_id_2_arc_id_start[static_cast<size_t>(cell_id)];
    const int64_t a1 = timing.cell_id_2_arc_id_start[static_cast<size_t>(cell_id + 1)];
    if (a0 < 0 || a1 <= a0 || static_cast<size_t>(a1) > timing.flat_libarc_info.size()) return false;
    std::string src_port;
    std::string dst_port;
    for (int64_t a = a0; a < a1; ++a) {
      const auto& arc = timing.flat_libarc_info[static_cast<size_t>(a)];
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
  }
  return true;
}

bool is_verified_plain_buffer_cell(const MacroPlaceDBTiming& timing, int64_t cell_id) {
  if (cell_id < 0 || static_cast<size_t>(cell_id) >= timing.flat_libcell_names.size()) return false;
  if (cell_id + 1 < timing.cell_id_2_libpin_id_start.size()) {
    const int64_t p0 = timing.cell_id_2_libpin_id_start.data[static_cast<size_t>(cell_id)];
    const int64_t p1 = timing.cell_id_2_libpin_id_start.data[static_cast<size_t>(cell_id + 1)];
    if (p0 < 0 || p1 <= p0 || p1 - p0 > 2) return false;
  }
  if (timing.flat_libarc_info.shape.size() >= 2 && timing.flat_libarc_info.shape[0] > 0 &&
      timing.flat_libarc_info.shape[1] >= 6 && cell_id + 1 < timing.cell_id_2_arc_id_start.size()) {
    const int64_t cols = timing.flat_libarc_info.shape[1];
    const int64_t arc_rows = timing.flat_libarc_info.shape[0];
    const int64_t a0 = timing.cell_id_2_arc_id_start.data[static_cast<size_t>(cell_id)];
    const int64_t a1 = timing.cell_id_2_arc_id_start.data[static_cast<size_t>(cell_id + 1)];
    if (a0 < 0 || a1 <= a0 || a1 > arc_rows) return false;
    int32_t src_id = -1;
    int32_t dst_id = -1;
    for (int64_t a = a0; a < a1; ++a) {
      const int32_t s = timing.flat_libarc_info.data[static_cast<size_t>(a * cols + 0)];
      const int32_t d = timing.flat_libarc_info.data[static_cast<size_t>(a * cols + 1)];
      const int32_t sense = timing.flat_libarc_info.data[static_cast<size_t>(a * cols + 4)];
      const int32_t trigger = timing.flat_libarc_info.data[static_cast<size_t>(a * cols + 5)];
      if (sense != 1 || trigger != 0 || s == d) return false;
      if (a < timing.flat_libarc_check_types.size() &&
          timing.flat_libarc_check_types.data[static_cast<size_t>(a)] != 0) {
        return false;
      }
      if (src_id < 0) {
        src_id = s;
        dst_id = d;
      } else if (src_id != s || dst_id != d) {
        return false;
      }
    }
  }
  return true;
}

LegalBufferSelection legal_buffer_cells(const python_interface::PlaceDBTiming& timing,
                                         const std::string& master_name) {
  int64_t fixed_cell = -1;
  if (master_name.empty() || master_name == "auto") {
    // Auto-discover a verified non-inverting buffer master from timing.buffer_main_type_index
    // or buffer_main_type_candidate_indices. Never fall back to arbitrary library index 0.
    std::vector<int64_t> allowed_main_ids;
    if (timing.buffer_main_type_index >= 0) {
      allowed_main_ids.push_back(timing.buffer_main_type_index);
    } else {
      for (int64_t mid : timing.buffer_main_type_candidate_indices) {
        if (mid >= 0) allowed_main_ids.push_back(mid);
      }
    }
    std::vector<std::tuple<int64_t, double, int64_t>> candidates;
    for (int64_t main_id : allowed_main_ids) {
      for (int64_t cell = 0; cell < static_cast<int64_t>(timing.flat_libcell_info.size()); ++cell) {
        const auto& info = timing.flat_libcell_info[cell];
        if (info.main_id == main_id && is_verified_plain_buffer_cell(timing, cell)) {
          candidates.emplace_back(info.vt_index, static_cast<double>(info.size_index), cell);
        }
      }
      if (!candidates.empty()) break;
    }
    if (!candidates.empty()) {
      std::sort(candidates.begin(), candidates.end());
      fixed_cell = std::get<2>(candidates.front());
    } else {
      throw std::invalid_argument(
          "cannot auto-discover fixed buffer master: no verified non-inverting buffer family in timing library");
    }
  } else {
    const auto master_it = std::find(timing.flat_libcell_names.begin(), timing.flat_libcell_names.end(), master_name);
    if (master_it == timing.flat_libcell_names.end()) {
      throw std::invalid_argument("fixed buffer master is absent: " + master_name);
    }
    fixed_cell = static_cast<int64_t>(std::distance(timing.flat_libcell_names.begin(), master_it));
    if (!is_verified_plain_buffer_cell(timing, fixed_cell)) {
      throw std::invalid_argument("fixed buffer master is not a verified non-inverting buffer: " + master_name);
    }
  }
  int64_t main_id = timing.buffer_main_type_index;
  int64_t preferred_vt = -1;
  if (fixed_cell >= 0 && fixed_cell < static_cast<int64_t>(timing.flat_libcell_info.size())) {
    const auto& info = timing.flat_libcell_info[fixed_cell];
    if (main_id < 0) main_id = info.main_id;
    preferred_vt = info.vt_index;
  }
  std::vector<std::tuple<double, int64_t>> rows;
  if (main_id >= 0) {
    for (int64_t cell = 0; cell < static_cast<int64_t>(timing.flat_libcell_info.size()); ++cell) {
      const auto& info = timing.flat_libcell_info[cell];
      if (info.main_id == main_id && (preferred_vt < 0 || info.vt_index == preferred_vt) &&
          is_verified_plain_buffer_cell(timing, cell)) {
        rows.emplace_back(static_cast<double>(info.size_index), cell);
      }
    }
  }
  if (rows.empty()) rows.emplace_back(0.0, fixed_cell);
  std::sort(rows.begin(), rows.end());
  LegalBufferSelection result;
  for (const auto& [size, cell] : rows) {
    (void)size;
    result.cells.push_back(cell);
  }
  const auto fixed = std::find(result.cells.begin(), result.cells.end(), fixed_cell);
  if (fixed == result.cells.end()) {
    result.cells = {fixed_cell};
    result.fixed_bsu_index = 0;
  } else {
    result.fixed_bsu_index = static_cast<int64_t>(std::distance(result.cells.begin(), fixed));
  }
  return result;
}

LegalBufferSelection legal_buffer_cells(const MacroPlaceDBTiming& timing,
                                         const std::string& master_name) {
  const auto columns = timing.flat_libcell_info.shape.size() >= 2 ? timing.flat_libcell_info.shape[1] : 0;
  const auto rows_count = timing.flat_libcell_info.shape.empty() ? 0 : timing.flat_libcell_info.shape[0];
  auto info = [&](int64_t cell, int column) -> double {
    return timing.flat_libcell_info.data[static_cast<size_t>(cell * columns + column)];
  };
  int64_t fixed_cell = -1;
  if (master_name.empty() || master_name == "auto") {
    std::vector<int64_t> allowed_main_ids;
    if (timing.buffer_main_type_index >= 0) {
      allowed_main_ids.push_back(timing.buffer_main_type_index);
    } else {
      for (int32_t mid : timing.buffer_main_type_candidate_indices.data) {
        if (mid >= 0) allowed_main_ids.push_back(mid);
      }
    }
    std::vector<std::tuple<int64_t, double, int64_t>> candidates;
    if (columns >= 4) {
      for (int64_t main_id : allowed_main_ids) {
        for (int64_t cell = 0; cell < rows_count; ++cell) {
          if (static_cast<int64_t>(std::llround(info(cell, 1))) == main_id &&
              is_verified_plain_buffer_cell(timing, cell)) {
            candidates.emplace_back(static_cast<int64_t>(std::llround(info(cell, 3))), info(cell, 2), cell);
          }
        }
        if (!candidates.empty()) break;
      }
    }
    if (!candidates.empty()) {
      std::sort(candidates.begin(), candidates.end());
      fixed_cell = std::get<2>(candidates.front());
    } else {
      throw std::invalid_argument(
          "cannot auto-discover fixed buffer master: no verified non-inverting buffer family in timing library");
    }
  } else {
    const auto master_it = std::find(timing.flat_libcell_names.begin(), timing.flat_libcell_names.end(), master_name);
    if (master_it == timing.flat_libcell_names.end()) {
      throw std::invalid_argument("fixed buffer master is absent: " + master_name);
    }
    fixed_cell = static_cast<int64_t>(std::distance(timing.flat_libcell_names.begin(), master_it));
    if (!is_verified_plain_buffer_cell(timing, fixed_cell)) {
      throw std::invalid_argument("fixed buffer master is not a verified non-inverting buffer: " + master_name);
    }
  }
  int64_t main_id = timing.buffer_main_type_index;
  int64_t preferred_vt = -1;
  if (columns >= 4 && fixed_cell >= 0 && fixed_cell < rows_count) {
    if (main_id < 0) main_id = static_cast<int64_t>(std::llround(info(fixed_cell, 1)));
    preferred_vt = static_cast<int64_t>(std::llround(info(fixed_cell, 3)));
  }
  std::vector<std::tuple<double, int64_t>> rows;
  if (columns >= 4 && main_id >= 0) {
    for (int64_t cell = 0; cell < rows_count; ++cell) {
      if (static_cast<int64_t>(std::llround(info(cell, 1))) == main_id
          && (preferred_vt < 0 || static_cast<int64_t>(std::llround(info(cell, 3))) == preferred_vt)
          && is_verified_plain_buffer_cell(timing, cell)) {
        rows.emplace_back(info(cell, 2), cell);
      }
    }
  }
  if (rows.empty()) rows.emplace_back(0.0, fixed_cell);
  std::sort(rows.begin(), rows.end());
  LegalBufferSelection result;
  for (const auto& [size, cell] : rows) {
    (void)size;
    result.cells.push_back(cell);
  }
  const auto fixed = std::find(result.cells.begin(), result.cells.end(), fixed_cell);
  if (fixed == result.cells.end()) {
    result.cells = {fixed_cell};
    result.fixed_bsu_index = 0;
  } else {
    result.fixed_bsu_index = static_cast<int64_t>(std::distance(result.cells.begin(), fixed));
  }
  return result;
}

template <typename Value>
double output_limit(const std::vector<int32_t>& starts, const std::vector<Value>& caps,
                    const std::vector<Value>& limits, int64_t cell) {
  if (limits.empty()) return std::numeric_limits<double>::infinity();
  TORCH_CHECK(cell >= 0 && cell + 1 < static_cast<int64_t>(starts.size()), "buffer limit cell is out of range");
  int64_t output = -1;
  for (auto pin = starts[cell]; pin < starts[cell + 1]; ++pin) {
    TORCH_CHECK(pin >= 0 && pin < static_cast<int64_t>(caps.size()), "buffer limit pin is out of range");
    if (caps[pin] == 0) {
      TORCH_CHECK(output < 0, "buffer cell must have one zero-cap output pin");
      output = pin;
    }
  }
  TORCH_CHECK(output >= 0 && output < static_cast<int64_t>(limits.size()), "buffer output limit is missing");
  const double value = limits[output];
  return value > 0 && std::isfinite(value) ? value : std::numeric_limits<double>::infinity();
}

BufferDeviceLut device_lut_rows(const python_interface::PlaceDBTiming& timing,
                                const std::vector<int64_t>& cells,
                                const std::vector<double>& input_caps, int phase = -1) {
  const auto range = [&](int64_t value) {
    if (value < 0 || value + 1 >= static_cast<int64_t>(timing.cell_id_2_arc_id_start.size())) {
      throw std::invalid_argument("fixed buffer cell has no arc range");
    }
    return std::pair<int64_t, int64_t>{timing.cell_id_2_arc_id_start[value], timing.cell_id_2_arc_id_start[value + 1]};
  };
  const auto getter = [&](bool delay, bool rise, int64_t arc) -> python_interface::TimingLut {
    const auto& family = delay ? (rise ? timing.r_delay_luts : timing.f_delay_luts)
                               : (rise ? timing.r_trans_luts : timing.f_trans_luts);
    if (arc < 0 || arc >= static_cast<int64_t>(family.size())) throw std::invalid_argument("fixed buffer LUT arc is missing");
    return family[arc];
  };
  return build_device_lut_common(cells, input_caps, getter, range, phase);
}

BufferDeviceLut device_lut_rows(const MacroPlaceDBTiming& timing,
                                const std::vector<int64_t>& cells,
                                const std::vector<double>& input_caps, int phase = -1) {
  const auto range = [&](int64_t value) {
    if (value < 0 || value + 1 >= static_cast<int64_t>(timing.cell_id_2_arc_id_start.data.size())) {
      throw std::invalid_argument("fixed buffer cell has no arc range");
    }
    return std::pair<int64_t, int64_t>{timing.cell_id_2_arc_id_start.data[value], timing.cell_id_2_arc_id_start.data[value + 1]};
  };
  const auto getter = [&](bool delay, bool rise, int64_t arc) -> python_interface::TimingLut {
    const auto& family = delay ? (rise ? timing.r_delay : timing.f_delay)
                               : (rise ? timing.r_trans : timing.f_trans);
    return macro_lut(family, arc);
  };
  return build_device_lut_common(cells, input_caps, getter, range, phase);
}

}  // namespace

SegmentCountTopology build_segment_count_topology(const CandidateSetInputs& inputs, int64_t max_repeater_count,
                                                  const torch::Tensor& driver_arrival,
                                                  const torch::Tensor& driver_slew,
                                                  double default_driver_arrival,
                                                  double default_driver_slew,
                                                  const std::vector<SegmentIdentity>& retained_segments,
                                                  const torch::Tensor& driver_fall_arrival,
                                                  const torch::Tensor& driver_fall_slew,
                                                  bool canonical_equal_spacing) {
  TORCH_CHECK(inputs.flat_net2pin && inputs.flat_net2pin_start && inputs.net2driver && inputs.pin2node,
              "segment-count topology needs PlaceDB net maps");
  TORCH_CHECK(inputs.net_flat_topo_sort.defined() && inputs.net_flat_topo_sort_start.defined() && inputs.pin_fa.defined(),
              "segment-count topology needs live timing topology arrays");
  TORCH_CHECK(inputs.node_x.defined() && inputs.node_y.defined() && inputs.node_x_dbu.defined() && inputs.node_y_dbu.defined(),
              "segment-count topology needs live node coordinates");
  TORCH_CHECK(inputs.dbu > 0.0 && inputs.scale_factor > 0.0 && max_repeater_count >= 1,
              "segment-count topology requires positive dbu, scale and repeater count");

  LiveArrays live{integer_values(inputs.net_flat_topo_sort), integer_values(inputs.net_flat_topo_sort_start),
                  integer_values(inputs.pin_fa), real_values(inputs.node_x), real_values(inputs.node_y),
                  real_values(inputs.node_x_dbu), real_values(inputs.node_y_dbu)};
  const auto pin_caps = inputs.pin_capacitance.defined() ? real_values(inputs.pin_capacitance) : std::vector<double>{};
  const auto pin_caps_fall = inputs.pin_capacitance_fall.defined()
      ? real_values(inputs.pin_capacitance_fall) : pin_caps;
  const auto net_count = static_cast<int64_t>(inputs.flat_net2pin_start->size()) - 1;
  TORCH_CHECK(static_cast<int64_t>(live.topo_start.size()) >= net_count + 1,
              "segment-count topology and net maps have different net counts");
  const auto denominator = inputs.dbu * inputs.scale_factor;
  const std::set<SegmentIdentity> retained_segment_set(retained_segments.begin(), retained_segments.end());

  SegmentCountTopology out;
  std::vector<int64_t> net_ids, net_topo_start{0}, flat_nodes, node_global_ids, node_level, node_net_index, edge_start;
  std::vector<int64_t> edge_parent, edge_child, edge_parent_original, edge_child_original, edge_net_index, edge_to_segment;
  std::vector<double> edge_r, edge_c, node_cap, node_cap_fall;
  std::vector<int64_t> sink_nodes, sink_net_index, sink_pins, driver_pins;
  std::vector<SegmentRow> segments;

  // Precompute excluded nets in O(N): clock nets, clock-pin nets, dont_touch nets, and
  // bidirectional (INOUT/TRISTATE) or multi-driver nets.
  std::unordered_set<int64_t> excluded_nets;
  if (inputs.clock_net_names && inputs.net_names && !inputs.clock_net_names->empty()) {
    const std::unordered_set<std::string> clk_names(inputs.clock_net_names->begin(),
                                                    inputs.clock_net_names->end());
    for (size_t i = 0; i < inputs.net_names->size(); ++i) {
      if (clk_names.count((*inputs.net_names)[i])) excluded_nets.insert(static_cast<int64_t>(i));
    }
  }
  if (inputs.clock_pins && inputs.pin2net) {
    for (const auto pin : *inputs.clock_pins) {
      if (pin >= 0 && static_cast<size_t>(pin) < inputs.pin2net->size()) {
        excluded_nets.insert((*inputs.pin2net)[static_cast<size_t>(pin)]);
      }
    }
  }
  if (inputs.dont_touch_net_names && inputs.net_names && !inputs.dont_touch_net_names->empty()) {
    const std::unordered_set<std::string> dt_names(inputs.dont_touch_net_names->begin(),
                                                   inputs.dont_touch_net_names->end());
    for (size_t i = 0; i < inputs.net_names->size(); ++i) {
      if (dt_names.count((*inputs.net_names)[i])) excluded_nets.insert(static_cast<int64_t>(i));
    }
  }
  if (inputs.dont_touch_net_ids) {
    for (const auto nid : *inputs.dont_touch_net_ids) {
      excluded_nets.insert(static_cast<int64_t>(nid));
    }
  }
  auto iequals_ascii = [](std::string_view a, std::string_view b) -> bool {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (std::toupper(static_cast<unsigned char>(a[i])) !=
          static_cast<unsigned char>(b[i])) {
        return false;
      }
    }
    return true;
  };
  auto has_inout_or_multi_driver = [&](int64_t net_id) -> bool {
    if (!inputs.pin_direct || !inputs.flat_net2pin || !inputs.flat_net2pin_start) return false;
    if (net_id < 0 || static_cast<size_t>(net_id + 1) >= inputs.flat_net2pin_start->size()) {
      return false;
    }
    const auto begin = (*inputs.flat_net2pin_start)[net_id];
    const auto end = (*inputs.flat_net2pin_start)[net_id + 1];
    int out_cnt = 0;
    for (auto idx = begin; idx < end; ++idx) {
      const auto pid = (*inputs.flat_net2pin)[idx];
      if (pid < 0 || static_cast<size_t>(pid) >= inputs.pin_direct->size()) continue;
      const std::string_view dir = (*inputs.pin_direct)[static_cast<size_t>(pid)];
      if (iequals_ascii(dir, "INOUT") || iequals_ascii(dir, "TRISTATE") ||
          iequals_ascii(dir, "OUTPUT_TRISTATE")) {
        return true;
      }
      if (iequals_ascii(dir, "OUTPUT")) {
        if (++out_cnt > 1) return true;
      }
    }
    return false;
  };

  for (int64_t net_id = 0; net_id < net_count; ++net_id) {
    if (excluded_nets.count(net_id) || has_inout_or_multi_driver(net_id)) continue;
    NetTree net;
    if (!build_net_tree(inputs, live, net_id, net)) continue;
    // Python's SegmentCountState compacts `net_ids` from
    // `net_to_segment_rows`, so a net whose rounded placement topology has no
    // eligible segment never enters the Route-B provider.  Keep those nets
    // on the ordinary TimingPropagation path; including them here would
    // replace their static AAT/slew rows with a second native recurrence and
    // change the affected-net domain even when z is identically zero.
    bool has_segment = false;
    for (const auto& [parent, children] : net.children) {
      for (const auto child : children) {
        if ((!retained_segment_set.empty() &&
             retained_segment_set.count(SegmentIdentity{net_id, parent, child}) != 0)
            || py_round(live.node_x[parent]) != py_round(live.node_x[child])
            || py_round(live.node_y[parent]) != py_round(live.node_y[child])) {
          has_segment = true;
          break;
        }
      }
      if (has_segment) break;
    }
    if (!has_segment) continue;
    const auto net_index = static_cast<int64_t>(net_ids.size());
    net_ids.push_back(net_id);
    driver_pins.push_back(net.driver_pin);
    const auto node_base = static_cast<int64_t>(flat_nodes.size());
    net.local.reserve(net.preorder.size() * 2u + 4u);
    for (const auto node : net.preorder) net.local.emplace(node, static_cast<int64_t>(net.local.size()));
    std::unordered_set<int64_t> pin_set;
    pin_set.reserve(net.pins.size() * 2u + 4u);
    for (const auto pin : net.pins) pin_set.insert(pin);
    for (const auto node : net.preorder) {
      const auto compact = node_base + net.local.at(node);
      flat_nodes.push_back(compact);
      node_global_ids.push_back(node);
      node_level.push_back(net.depth.at(node));
      node_net_index.push_back(net_index);
      edge_start.push_back(static_cast<int64_t>(edge_parent.size()));
      double cap = 0.0;
      if (node >= 0 && node < static_cast<int64_t>(pin_caps.size()) && std::isfinite(pin_caps[node]) && pin_caps[node] >= 0.0) cap = pin_caps[node];
      double cap_fall = 0.0;
      if (node >= 0 && node < static_cast<int64_t>(pin_caps_fall.size())
          && std::isfinite(pin_caps_fall[node]) && pin_caps_fall[node] >= 0.0) {
        cap_fall = pin_caps_fall[node];
      }
      if (node != net.driver_pin && pin_set.count(node) != 0) {
        if (node < 0 || node >= static_cast<int64_t>(inputs.pin2node->size())) {
          throw std::invalid_argument("segment-count topology is missing a sink pin instance");
        }
        const auto instance = (*inputs.pin2node)[node];
        if (instance >= inputs.num_movable_nodes + inputs.num_terminals) cap = 0.0;
        else if (node >= static_cast<int64_t>(pin_caps.size()) || !std::isfinite(pin_caps[node]) || pin_caps[node] < 0.0) {
          throw std::invalid_argument("segment-count topology is missing a sink pin capacitance");
        }
        if (instance >= inputs.num_movable_nodes + inputs.num_terminals) cap_fall = 0.0;
        else if (node >= static_cast<int64_t>(pin_caps_fall.size())
                 || !std::isfinite(pin_caps_fall[node]) || pin_caps_fall[node] < 0.0) {
          throw std::invalid_argument("segment-count topology is missing a fall sink pin capacitance");
        }
      }
      node_cap.push_back(cap);
      node_cap_fall.push_back(cap_fall);
      for (const auto child : net.children[node]) {
        const auto parent_compact = node_base + net.local.at(node);
        const auto child_compact = node_base + net.local.at(child);
        const auto dx = std::abs(live.node_x[node] - live.node_x[child]);
        const auto dy = std::abs(live.node_y[node] - live.node_y[child]);
        const auto length = (dx + dy) / denominator;
        const auto edge = static_cast<int64_t>(edge_parent.size());
        edge_parent.push_back(parent_compact); edge_child.push_back(child_compact);
        edge_parent_original.push_back(node); edge_child_original.push_back(child); edge_net_index.push_back(net_index);
        edge_r.push_back(length * inputs.r_unit); edge_c.push_back(length * inputs.c_unit);
        // real_design_adapter.pin_coordinate/node_coordinate rounds the live
        // placement coordinates to placement units before Python's
        // build_segment_count_state sees them.  DBU coordinates are retained
        // for projection geometry and equal-spacing fractions, but they do
        // not participate in this zero-length predicate.
        const auto retained =
            !retained_segment_set.empty() &&
            retained_segment_set.count(SegmentIdentity{net_id, node, child}) != 0;
        if (!retained && py_round(live.node_x[node]) == py_round(live.node_x[child])
            && py_round(live.node_y[node]) == py_round(live.node_y[child])) {
          edge_to_segment.push_back(-1);
        } else {
          edge_to_segment.push_back(static_cast<int64_t>(segments.size()));
          segments.push_back({net_id, net_index, node, child, py_round(live.node_x_dbu[node]),
                              py_round(live.node_y_dbu[node]), py_round(live.node_x_dbu[child]),
                              py_round(live.node_y_dbu[child])});
        }
        (void)edge;
      }
    }
    net_topo_start.push_back(static_cast<int64_t>(flat_nodes.size()));
    for (const auto pin : net.pins) {
      if (pin == net.driver_pin) continue;
      auto it = net.local.find(pin);
      if (it == net.local.end()) throw std::invalid_argument("segment-count topology lost a sink pin");
      sink_nodes.push_back(node_base + it->second);
      sink_net_index.push_back(net_index);
      sink_pins.push_back(pin);
    }
  }
  edge_start.push_back(static_cast<int64_t>(edge_parent.size()));

  out.net_ids = long_tensor(net_ids);
  out.net_topo_start = long_tensor(net_topo_start);
  out.net_flat_topo_sort = long_tensor(flat_nodes);
  out.node_global_id = long_tensor(node_global_ids);
  out.node_level = long_tensor(node_level);
  out.node_net_index = long_tensor(node_net_index);
  out.edge_start = long_tensor(edge_start);
  out.flat_pin_to = long_tensor(edge_child);
  out.pin_fa = long_tensor([&] {
    std::vector<int64_t> result(flat_nodes.size(), -1);
    for (size_t edge = 0; edge < edge_parent.size(); ++edge) result[edge_child[edge]] = edge_parent[edge];
    return result;
  }());
  out.edge_parent_compact_id = long_tensor(edge_parent);
  out.edge_child_compact_id = long_tensor(edge_child);
  out.edge_net_index = long_tensor(edge_net_index);
  out.edge_parent_node_id = long_tensor(edge_parent_original);
  out.edge_child_node_id = long_tensor(edge_child_original);
  out.edge_resistance = real_tensor(edge_r);
  out.edge_capacitance = real_tensor(edge_c);
  out.node_capacitance = real_tensor(node_cap);
  out.node_capacitance_fall = real_tensor(node_cap_fall);
  out.edge_to_segment_id = long_tensor(edge_to_segment);
  out.segment_ids = torch::arange(static_cast<int64_t>(segments.size()), torch::TensorOptions().dtype(torch::kLong));

  // Optional cross-language topology census.  This is deliberately gated by
  // an environment variable so the production path does not format or write
  // per-edge diagnostics.  The Python Route-B adapter can emit the same TSV;
  // comparing the two files distinguishes a tree/edge-domain mismatch from a
  // coordinate-rounding mismatch before changing the live predicate again.
  if (const auto& debug_path = runtime_env().s5b1_topology_debug_path; !debug_path.empty()) {
    std::ofstream debug(debug_path);
    if (!debug) throw std::runtime_error("cannot write topology debug file: " + debug_path);
    debug << "net_id\tparent\tchild\tparent_x\tparent_y\tchild_x\tchild_y"
             "\tparent_rx\tparent_ry\tchild_rx\tchild_ry\tzero\n";
    for (size_t edge = 0; edge < edge_parent_original.size(); ++edge) {
      const auto parent = edge_parent_original[edge];
      const auto child = edge_child_original[edge];
      const auto parent_rx = py_round(live.node_x[parent]);
      const auto parent_ry = py_round(live.node_y[parent]);
      const auto child_rx = py_round(live.node_x[child]);
      const auto child_ry = py_round(live.node_y[child]);
      const auto net_index = edge_net_index[edge];
      debug << net_ids.at(static_cast<size_t>(net_index)) << '\t'
            << parent << '\t' << child << '\t'
            << live.node_x[parent] << '\t' << live.node_y[parent] << '\t'
            << live.node_x[child] << '\t' << live.node_y[child] << '\t'
            << parent_rx << '\t' << parent_ry << '\t'
            << child_rx << '\t' << child_ry << '\t'
            << (edge_to_segment[edge] < 0 ? 1 : 0) << '\n';
    }
  }

  std::vector<int64_t> segment_parent, segment_child, segment_net_index;
  std::vector<int64_t> segment_net, segment_parent_x, segment_parent_y, segment_child_x, segment_child_y;
  std::vector<double> segment_parent_x_real, segment_parent_y_real,
      segment_child_x_real, segment_child_y_real;
  segment_parent.reserve(segments.size());
  segment_child.reserve(segments.size());
  segment_net_index.reserve(segments.size());
  segment_net.reserve(segments.size());
  segment_parent_x.reserve(segments.size());
  segment_parent_y.reserve(segments.size());
  segment_child_x.reserve(segments.size());
  segment_child_y.reserve(segments.size());
  segment_parent_x_real.reserve(segments.size());
  segment_parent_y_real.reserve(segments.size());
  segment_child_x_real.reserve(segments.size());
  segment_child_y_real.reserve(segments.size());
  std::vector<double> parent_fraction(static_cast<size_t>(segments.size() * (max_repeater_count + 1)), 0.0);
  std::vector<double> child_fraction(parent_fraction.size(), 0.0);
  std::vector<double> sub_fraction(static_cast<size_t>(segments.size() * (max_repeater_count + 1) * (max_repeater_count + 1)), 0.0);
  for (size_t segment = 0; segment < segments.size(); ++segment) {
    segment_net.push_back(segments[segment].net_id);
    if (segments[segment].net_index < 0 ||
        static_cast<size_t>(segments[segment].net_index) >= net_ids.size()) {
      throw std::logic_error("segment-count segment lost its compact net");
    }
    segment_net_index.push_back(segments[segment].net_index);
    segment_parent.push_back(segments[segment].parent); segment_child.push_back(segments[segment].child);
    segment_parent_x.push_back(segments[segment].parent_x); segment_parent_y.push_back(segments[segment].parent_y);
    segment_child_x.push_back(segments[segment].child_x); segment_child_y.push_back(segments[segment].child_y);
    segment_parent_x_real.push_back(live.node_x_dbu[segments[segment].parent]);
    segment_parent_y_real.push_back(live.node_y_dbu[segments[segment].parent]);
    segment_child_x_real.push_back(live.node_x_dbu[segments[segment].child]);
    segment_child_y_real.push_back(live.node_y_dbu[segments[segment].child]);
    parent_fraction[segment * (max_repeater_count + 1)] = 1.0;
    child_fraction[segment * (max_repeater_count + 1)] = 1.0;
    sub_fraction[segment * (max_repeater_count + 1) * (max_repeater_count + 1)] = 1.0;
    for (int64_t count = 1; count <= max_repeater_count; ++count) {
      const auto fractions = canonical_equal_spacing
          ? std::vector<double>(static_cast<size_t>(count + 1), 1.0 / static_cast<double>(count + 1))
          : split_fractions(segments[segment], count);
      const auto width = max_repeater_count + 1;
      parent_fraction[segment * width + count] = fractions.front();
      child_fraction[segment * width + count] = fractions.back();
      for (int64_t index = 0; index <= count; ++index) sub_fraction[(segment * width + count) * width + index] = fractions[index];
    }
  }
  out.segment_parent_node_id = long_tensor(segment_parent);
  out.segment_child_node_id = long_tensor(segment_child);
  out.segment_net_index = long_tensor(segment_net_index);
  out.segment_net_id = long_tensor(segment_net);
  out.segment_parent_x_dbu = long_tensor(segment_parent_x);
  out.segment_parent_y_dbu = long_tensor(segment_parent_y);
  out.segment_child_x_dbu = long_tensor(segment_child_x);
  out.segment_child_y_dbu = long_tensor(segment_child_y);
  out.segment_parent_x_dbu_real = real_tensor(segment_parent_x_real);
  out.segment_parent_y_dbu_real = real_tensor(segment_parent_y_real);
  out.segment_child_x_dbu_real = real_tensor(segment_child_x_real);
  out.segment_child_y_dbu_real = real_tensor(segment_child_y_real);
  out.parent_cap_fraction = real_tensor(parent_fraction).reshape({static_cast<int64_t>(segments.size()), max_repeater_count + 1});
  out.child_cap_fraction = real_tensor(child_fraction).reshape({static_cast<int64_t>(segments.size()), max_repeater_count + 1});
  out.segment_sub_resistance_fraction = real_tensor(sub_fraction).reshape({static_cast<int64_t>(segments.size()), max_repeater_count + 1, max_repeater_count + 1});
  out.sink_node_id = long_tensor(sink_nodes);
  out.sink_net_index = long_tensor(sink_net_index);
  out.sink_pin_id = long_tensor(sink_pins);
  {
    std::vector<int64_t> starts{0};
    for (const auto net_index : net_ids) {
      (void)net_index;
      starts.push_back(starts.back());
    }
    for (const auto net_index : sink_net_index) {
      if (net_index >= 0 && net_index + 1 < static_cast<int64_t>(starts.size())) ++starts[net_index + 1];
    }
    for (size_t index = 1; index < starts.size(); ++index) starts[index] += starts[index - 1];
    out.net_sink_start = long_tensor(starts);
  }
  out.driver_pin_id = long_tensor(driver_pins);
  auto gather_driver = [&](const torch::Tensor& values, double fallback) {
    std::vector<double> result;
    const auto source = values.defined() ? real_values(values) : std::vector<double>{};
    result.reserve(driver_pins.size());
    for (const auto pin : driver_pins) {
      result.push_back(pin >= 0 && pin < static_cast<int64_t>(source.size()) && std::isfinite(source[pin]) ? source[pin] : fallback);
    }
    return real_tensor(result);
  };
  out.driver_arrival = gather_driver(driver_arrival, default_driver_arrival);
  out.driver_slew = gather_driver(driver_slew, default_driver_slew);
  out.driver_fall_arrival = gather_driver(
      driver_fall_arrival.defined() ? driver_fall_arrival : driver_arrival,
      default_driver_arrival);
  out.driver_fall_slew = gather_driver(
      driver_fall_slew.defined() ? driver_fall_slew : driver_slew,
      default_driver_slew);
  return out;
}

FixedBufferDeviceValues build_fixed_buffer_device_values(const python_interface::PlaceDBTiming& timing,
                                                         const std::string& master_name) {
  const auto selection = legal_buffer_cells(timing, master_name);
  const auto cell = selection.cells.at(static_cast<size_t>(selection.fixed_bsu_index));
  std::vector<double> caps, rise_caps, fall_caps;
  caps.reserve(selection.cells.size());
  rise_caps.reserve(selection.cells.size());
  fall_caps.reserve(selection.cells.size());
  for (const auto legal_cell : selection.cells) {
    caps.push_back(positive_input_cap(timing, legal_cell));
    rise_caps.push_back(positive_input_cap(timing, legal_cell, 1));
    fall_caps.push_back(positive_input_cap(timing, legal_cell, 0));
  }
  const auto cap = caps.at(static_cast<size_t>(selection.fixed_bsu_index));
  FixedBufferDeviceValues result;
  result.master_name = (master_name.empty() || master_name == "auto")
                           ? timing.flat_libcell_names.at(static_cast<size_t>(cell))
                           : master_name;
  result.cell_id = cell;
  result.fixed_bsu_index = selection.fixed_bsu_index;
  result.input_cap = cap;
  result.delay = average_lut(timing, cell, true, 0.0, cap);
  result.output_slew = average_lut(timing, cell, false, 0.0, cap);
  result.output_slew_limit_ps = output_limit(timing.cell_id_2_libpin_id_start, timing.flat_lib_pin_cap,
                                            timing.flat_lib_pin_slew_limit, cell);
  result.output_cap_limit_pf = output_limit(timing.cell_id_2_libpin_id_start, timing.flat_lib_pin_cap,
                                           timing.flat_lib_pin_cap_limit, cell);
  result.device_lut = device_lut_rows(timing, selection.cells, caps);
  result.rise_device_lut = device_lut_rows(timing, selection.cells, rise_caps, 1);
  result.fall_device_lut = device_lut_rows(timing, selection.cells, fall_caps, 0);
  return result;
}

FixedBufferDeviceValues build_fixed_buffer_device_values(const MacroPlaceDBTiming& timing,
                                                         const std::string& master_name) {
  const auto selection = legal_buffer_cells(timing, master_name);
  const auto cell = selection.cells.at(static_cast<size_t>(selection.fixed_bsu_index));
  std::vector<double> caps, rise_caps, fall_caps;
  caps.reserve(selection.cells.size());
  rise_caps.reserve(selection.cells.size());
  fall_caps.reserve(selection.cells.size());
  for (const auto legal_cell : selection.cells) {
    caps.push_back(positive_input_cap(timing, legal_cell));
    rise_caps.push_back(positive_input_cap(timing, legal_cell, 1));
    fall_caps.push_back(positive_input_cap(timing, legal_cell, 0));
  }
  const auto cap = caps.at(static_cast<size_t>(selection.fixed_bsu_index));
  FixedBufferDeviceValues result;
  result.master_name = (master_name.empty() || master_name == "auto")
                           ? timing.flat_libcell_names.at(static_cast<size_t>(cell))
                           : master_name;
  result.cell_id = cell;
  result.fixed_bsu_index = selection.fixed_bsu_index;
  result.input_cap = cap;
  result.delay = average_lut(timing, cell, true, 0.0, cap);
  result.output_slew = average_lut(timing, cell, false, 0.0, cap);
  result.output_slew_limit_ps = output_limit(timing.cell_id_2_libpin_id_start.data, timing.flat_lib_pin_cap.data,
                                            timing.flat_lib_pin_slew_limit.data, cell);
  result.output_cap_limit_pf = output_limit(timing.cell_id_2_libpin_id_start.data, timing.flat_lib_pin_cap.data,
                                           timing.flat_lib_pin_cap_limit.data, cell);
  result.device_lut = device_lut_rows(timing, selection.cells, caps);
  result.rise_device_lut = device_lut_rows(timing, selection.cells, rise_caps, 1);
  result.fall_device_lut = device_lut_rows(timing, selection.cells, fall_caps, 0);
  return result;
}

SegmentCountState build_fixed_segment_count_state(const SegmentCountTopology& topology, int64_t max_repeater_count,
                                                  const FixedBufferDeviceValues& device, double initial_z,
                                                  torch::ScalarType dtype) {
  TORCH_CHECK(max_repeater_count >= 1, "segment-count max repeater count must be positive");
  const auto count = topology.segment_ids.defined() ? topology.segment_ids.numel() : 0;
  auto options = torch::TensorOptions().dtype(dtype).device(torch::kCPU);
  SegmentCountState state;
  state.z = torch::full({count}, initial_z, options.requires_grad(true));
  state.buffer_input_cap = torch::full({count}, device.input_cap, options);
  state.buffer_delay = torch::full({count}, device.delay, options);
  state.buffer_output_slew = torch::full({count}, device.output_slew, options);
  state.buffer_slew_limit_ps = device.output_slew_limit_ps;
  state.buffer_cap_limit_pf = device.output_cap_limit_pf;
  state.buffer_input_cap_by_size = device.device_lut.input_cap_by_size.to(options);
  state.buffer_slew_axis = device.device_lut.input_slew_axis.to(options);
  state.buffer_load_axis = device.device_lut.output_load_axis.to(options);
  state.buffer_delay_lut = device.device_lut.delay_lut.to(options);
  state.buffer_output_slew_lut = device.device_lut.output_slew_lut.to(options);
  if (device.rise_device_lut.delay_lut.defined()) {
    state.buffer_input_cap_by_size_rise = device.rise_device_lut.input_cap_by_size.to(options);
    state.buffer_slew_axis_rise = device.rise_device_lut.input_slew_axis.to(options);
    state.buffer_load_axis_rise = device.rise_device_lut.output_load_axis.to(options);
    state.buffer_delay_lut_rise = device.rise_device_lut.delay_lut.to(options);
    state.buffer_output_slew_lut_rise = device.rise_device_lut.output_slew_lut.to(options);
  }
  if (device.fall_device_lut.delay_lut.defined()) {
    state.buffer_input_cap_by_size_fall = device.fall_device_lut.input_cap_by_size.to(options);
    state.buffer_slew_axis_fall = device.fall_device_lut.input_slew_axis.to(options);
    state.buffer_load_axis_fall = device.fall_device_lut.output_load_axis.to(options);
    state.buffer_delay_lut_fall = device.fall_device_lut.delay_lut.to(options);
    state.buffer_output_slew_lut_fall = device.fall_device_lut.output_slew_lut.to(options);
  }
  state.fixed_bsu_index = device.fixed_bsu_index;
  state.max_repeater_count = max_repeater_count;
  return state;
}

}  // namespace ecc_placeopt::ops
