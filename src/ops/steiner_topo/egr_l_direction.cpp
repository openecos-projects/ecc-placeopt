// Port of ops/steiner_topo/egr_l_direction.py (EGRLDirectionResolver.__init__,
// _build_net_name_to_id_map, parse_gpugr_route_entries, _build_route_coord_axis,
// _estimate_route_pitch, _candidate_match_tolerances,
// _endpoint_match_tolerance, resolve_l_directions,
// _precompute_vertex_to_net :14-544) and of
// ops/steiner_topo/src/l_direction_matcher.cpp (LDirectionMatcher) without
// pybind types. The matcher's arithmetic is unchanged.

#include <ecc_placeopt/ops/steiner_topo/egr_l_direction.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>

namespace ecc_placeopt::ops {

namespace {

using Point = LDirectionMatcher::Point;

std::pair<int64_t, int64_t> key(Point p) {
  // Python round uses ties-to-even for the existing microunit endpoint index.
  return {static_cast<int64_t>(std::nearbyint(p[0] * 1e6)), static_cast<int64_t>(std::nearbyint(p[1] * 1e6))};
}

int axis_index(const std::vector<double>& axis, double value, bool upper_tie) {
  if (axis.empty()) return -1;
  auto found = std::lower_bound(axis.begin(), axis.end(), value);
  int upper = static_cast<int>(found - axis.begin());
  if (upper == 0) return 0;
  if (upper == static_cast<int>(axis.size())) return upper - 1;
  double high = std::abs(axis[upper] - value), low = std::abs(axis[upper - 1] - value);
  return (high < low || (upper_tie && high == low)) ? upper : upper - 1;
}

/// _build_route_coord_axis: sorted float64 coordinates, merged within eps
std::optional<std::vector<double>> build_route_coord_axis(std::vector<double> coords, double eps = 1e-6) {
  if (coords.empty()) return std::nullopt;
  std::sort(coords.begin(), coords.end());
  std::vector<double> uniq{coords[0]};
  for (std::size_t i = 1; i < coords.size(); ++i) {
    if (std::abs(coords[i] - uniq.back()) > eps) uniq.push_back(coords[i]);
  }
  return uniq;
}

/// _estimate_route_pitch: np.median of the positive gaps
std::optional<double> estimate_route_pitch(const std::optional<std::vector<double>>& coords, double eps = 1e-6) {
  if (!coords || coords->size() < 2) return std::nullopt;
  std::vector<double> diffs;
  for (std::size_t i = 1; i < coords->size(); ++i) {
    const double d = (*coords)[i] - (*coords)[i - 1];
    if (d > eps) diffs.push_back(d);
  }
  if (diffs.empty()) return std::nullopt;
  std::sort(diffs.begin(), diffs.end());
  const std::size_t n = diffs.size();
  // np.median: mean of the two middle values (np.mean of two float64s)
  return n % 2 ? diffs[n / 2] : (diffs[n / 2 - 1] + diffs[n / 2]) / 2.0;
}

/// round(value, 6): the correctly rounded decimal, read back (glibc printf
/// rounds the exact binary value as Python does).
double round6(double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof buffer, "%.6f", value);
  return std::strtod(buffer, nullptr);
}

}  // namespace

LDirectionMatcher::LDirectionMatcher(const std::vector<NetWires>& nets, std::vector<double> x_axis, std::vector<double> y_axis,
                                     std::vector<double> tolerances, double endpoint_limit)
    : nets_(nets.size()), x_(std::move(x_axis)), y_(std::move(y_axis)), tolerances_(std::move(tolerances)),
      endpoint_limit_(endpoint_limit) {
  for (std::size_t n = 0; n < nets.size(); ++n) {
    if (!nets[n].present) continue;
    auto& net = nets_[n];
    net.present = true;
    net.snapped = nets[n].snapped;
    std::vector<std::pair<Key, Point>> points;
    std::map<Key, int> counts;
    for (const auto& wire : nets[n].wires) {
      int index = static_cast<int>(net.wires.size());
      net.wires.push_back(wire);
      for (Point p : {wire.a, wire.b}) {
        auto k = key(p);
        net.endpoints[k].push_back(index);
        if (++counts[k] == 1) points.push_back({k, p});
      }
    }
    for (const auto& p : points) {
      if (counts[p.first] > 1) {
        net.shared = p.second;
        break;
      }
    }
  }
}

LDirectionMatcher::Result LDirectionMatcher::resolve(const std::vector<int64_t>& from, const std::vector<int64_t>& to,
                                                     const std::vector<int64_t>& vertex_net, const std::vector<double>& x,
                                                     const std::vector<double>& y, bool single_precision) const {
  if (from.size() != to.size() || x.size() != y.size() || x.size() != vertex_net.size()) {
    throw std::invalid_argument("L-direction array domains mismatch");
  }
  Result out;
  auto& result = out.directions;
  result.assign(from.size(), UNKNOWN);
  std::vector<std::pair<int64_t, std::array<int, 4>>> records;
  records.reserve(from.size());
  const auto num_vertices = static_cast<int64_t>(x.size());
  for (std::size_t edge = 0; edge < from.size(); ++edge) {
    if (from[edge] < 0 || to[edge] < 0) continue;
    if (from[edge] >= num_vertices || to[edge] >= num_vertices) {
      throw std::invalid_argument("L-direction edge vertex outside geometry");
    }
    auto n = vertex_net[from[edge]];
    if (n < 0 || n >= static_cast<int64_t>(nets_.size()) || !nets_[n].present) continue;
    const auto& net = nets_[n];
    Point p{x[from[edge]], y[from[edge]]}, q{x[to[edge]], y[to[edge]]};
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(q[0]) || !std::isfinite(q[1])) {
      throw std::invalid_argument("L-direction geometry must be finite");
    }
    result[edge] = direction(net, p, q, single_precision);
    p = snap(net, p);
    q = snap(net, q);
    records.push_back({static_cast<int64_t>(edge),
                       {axis_index(x_, p[0], false), axis_index(y_, p[1], false), axis_index(x_, q[0], false),
                        axis_index(y_, q[1], false)}});
  }
  if (!x_.empty() && !y_.empty()) {
    // Known paths contribute once. Resolving an unknown never changes this map.
    std::vector<float> h(x_.size() * y_.size(), 0), v(h.size(), 0);
    for (const auto& record : records) {
      int d = result[record.first];
      const auto& i = record.second;
      if (std::find(i.begin(), i.end(), -1) != i.end()) continue;
      if (d == H_FIRST || (d == STRAIGHT && i[1] == i[3])) add_h(h, i[0], i[2], i[1]);
      if (d == H_FIRST) add_v(v, i[2], i[1], i[3]);
      if (d == V_FIRST || (d == STRAIGHT && i[1] != i[3] && i[0] == i[2])) add_v(v, i[0], i[1], i[3]);
      if (d == V_FIRST) add_h(h, i[0], i[2], i[3]);
    }
    for (const auto& record : records) {
      auto& d = result[record.first];
      if (d != UNKNOWN && d != FAKE_STRAIGHT) continue;
      const auto& i = record.second;
      double cost_h = sum_h(h, i[0], i[2], i[1]) + sum_v(v, i[2], i[1], i[3]);
      double cost_v = sum_v(v, i[0], i[1], i[3]) + sum_h(h, i[0], i[2], i[3]);
      if (std::abs(cost_h - cost_v) <= 1e-6) {
        if (d == FAKE_STRAIGHT) {
          d = UNKNOWN;
          ++out.downgraded;
        }
      } else {
        d = cost_h < cost_v ? H_FIRST : V_FIRST;
        ++out.resolved;
      }
    }
  }
  return out;
}

LDirectionMatcher::Point LDirectionMatcher::snap(const Net& net, Point p) const {
  if (net.snapped) {
    if (!x_.empty()) p[0] = x_[axis_index(x_, p[0], true)];
    if (!y_.empty()) p[1] = y_[axis_index(y_, p[1], true)];
  }
  return p;
}

int LDirectionMatcher::first(const Net& net, Point p, Point target, double tolerance) const {
  double endpoint = net.snapped ? std::min(tolerance, endpoint_limit_) : tolerance;
  auto indexed = net.endpoints.find(key(p));
  for (bool endpoint_only : {true, false}) {
    int best = -1;
    using Rank = std::tuple<int, double, double, double, int>;
    Rank best_rank;
    auto consider = [&](int index) {
      const auto& w = net.wires[index];
      if (!w.horizontal && !w.vertical) return;
      bool at = (std::abs(w.a[0] - p[0]) <= endpoint && std::abs(w.a[1] - p[1]) <= endpoint)
                || (std::abs(w.b[0] - p[0]) <= endpoint && std::abs(w.b[1] - p[1]) <= endpoint);
      double lo_x = std::min(w.a[0], w.b[0]), hi_x = std::max(w.a[0], w.b[0]);
      double lo_y = std::min(w.a[1], w.b[1]), hi_y = std::max(w.a[1], w.b[1]);
      bool on = w.horizontal
                    ? std::abs(w.a[1] - p[1]) <= tolerance && p[0] >= lo_x - tolerance && p[0] <= hi_x + tolerance
                    : std::abs(w.a[0] - p[0]) <= tolerance && p[1] >= lo_y - tolerance && p[1] <= hi_y + tolerance;
      if (!at && (endpoint_only || !on)) return;
      Point close = w.horizontal ? Point{std::clamp(p[0], lo_x, hi_x), w.a[1]} : Point{w.a[0], std::clamp(p[1], lo_y, hi_y)};
      Point next = w.horizontal ? Point{std::clamp(target[0], lo_x, hi_x), w.a[1]}
                                : Point{w.a[0], std::clamp(target[1], lo_y, hi_y)};
      double progress = std::abs(target[0] - p[0]) + std::abs(target[1] - p[1])
                        - (std::abs(target[0] - next[0]) + std::abs(target[1] - next[1]));
      Rank rank{at ? 0 : 1, -progress, std::hypot(close[0] - p[0], close[1] - p[1]),
                std::min(std::hypot(w.a[0] - p[0], w.a[1] - p[1]), std::hypot(w.b[0] - p[0], w.b[1] - p[1])), w.order};
      if (best < 0 || rank < best_rank) {
        best = index;
        best_rank = rank;
      }
    };
    if (endpoint_only && indexed != net.endpoints.end()) {
      for (int i : indexed->second) consider(i);
    } else {
      for (std::size_t i = 0; i < net.wires.size(); ++i) consider(static_cast<int>(i));
    }
    if (best >= 0) return net.wires[best].horizontal ? H_FIRST : V_FIRST;
  }
  return UNKNOWN;
}

int LDirectionMatcher::direction(const Net& net, Point p, Point q, bool single_precision) const {
  double dx = std::abs(p[0] - q[0]), dy = std::abs(p[1] - q[1]);
  // Preserve NumPy's geometry-dtype arithmetic at epsilon/corner ties.
  double eps = single_precision ? static_cast<double>(1e-5f) : 1e-5;
  if (single_precision) {
    dx = static_cast<float>(dx);
    dy = static_cast<float>(dy);
  }
  if (dx < eps && dy < eps) return UNKNOWN;
  if ((dx < eps && dy > eps) || (dy < eps && dx > eps)) return STRAIGHT;
  if (net.wires.size() == 1) return FAKE_STRAIGHT;
  auto a = snap(net, p), b = snap(net, q);
  static const std::vector<double> egr_tolerance{1.0};
  for (double t : net.snapped ? tolerances_ : egr_tolerance) {
    int d = first(net, a, b, t);
    if (d != UNKNOWN) return d;
    d = first(net, b, a, t);
    if (d != UNKNOWN) return d == H_FIRST ? V_FIRST : H_FIRST;
  }
  if (net.shared) {
    auto c = *net.shared;
    double h = std::abs(c[0] - q[0]) + std::abs(c[1] - p[1]);
    double v = std::abs(c[0] - p[0]) + std::abs(c[1] - q[1]);
    if (single_precision) {
      h = std::abs(static_cast<float>(c[0]) - static_cast<float>(q[0]))
          + std::abs(static_cast<float>(c[1]) - static_cast<float>(p[1]));
      v = std::abs(static_cast<float>(c[0]) - static_cast<float>(p[0]))
          + std::abs(static_cast<float>(c[1]) - static_cast<float>(q[1]));
    }
    return h < v ? H_FIRST : V_FIRST;
  }
  return UNKNOWN;
}

void LDirectionMatcher::add_h(std::vector<float>& map, int a, int b, int y) const {
  for (int x = std::min(a, b); x <= std::max(a, b); ++x) map[x * y_.size() + y] += 1;
}
void LDirectionMatcher::add_v(std::vector<float>& map, int x, int a, int b) const {
  for (int y = std::min(a, b); y <= std::max(a, b); ++y) map[x * y_.size() + y] += 1;
}
double LDirectionMatcher::sum_h(const std::vector<float>& map, int a, int b, int y) const {
  double sum = 0;
  for (int x = std::min(a, b); x <= std::max(a, b); ++x) sum += map[x * y_.size() + y];
  return sum;
}
double LDirectionMatcher::sum_v(const std::vector<float>& map, int x, int a, int b) const {
  double sum = 0;
  for (int y = std::min(a, b); y <= std::max(a, b); ++y) sum += map[x * y_.size() + y];
  return sum;
}

EGRLDirectionResolver::EGRLDirectionResolver(const MacroPlaceDB& placedb, const PlaceOptConfig& cfg)
    : placedb_(placedb), cfg_(cfg) {
  // _build_net_name_to_id_map: a later duplicate name overwrites the earlier id
  net_name2id_.reserve(static_cast<std::size_t>(std::max<int64_t>(placedb.num_nets(), 0)));
  for (int64_t net_id = 0; net_id < placedb.num_nets(); ++net_id) net_name2id_[placedb.net_names[net_id]] = net_id;
  std::clog << "Built net name to id map with " << net_name2id_.size() << " nets\n";
}

void EGRLDirectionResolver::parse_gpugr_route_entries(const std::vector<XplaceNetRoute>& route_entries) {
  egr_net_data_.clear();
  egr_net_data_.reserve(route_entries.size());
  const double dbu = placedb_.dbu;
  std::vector<double> route_x_coords, route_y_coords;
  native_matcher_.reset();
  for (const auto& net_route : route_entries) {
    const auto net_name = net_route.net_name.empty() ? "net_" + std::to_string(net_route.net_id) : net_route.net_name;
    LDirectionMatcher::NetWires data;
    data.present = true;
    data.snapped = true;  // source == "gpugr"
    for (const auto& entry : net_route.entries) {
      const Point real1{static_cast<double>(entry.dbu_center_x1) / dbu, static_cast<double>(entry.dbu_center_y1) / dbu};
      const Point real2{static_cast<double>(entry.dbu_center_x2) / dbu, static_cast<double>(entry.dbu_center_y2) / dbu};
      if (entry.wire) {
        const bool is_horizontal = !entry.vertical || entry.grid_y1 == entry.grid_y2;
        const bool is_vertical = entry.vertical || entry.grid_x1 == entry.grid_x2;
        route_x_coords.insert(route_x_coords.end(), {real1[0], real2[0]});
        route_y_coords.insert(route_y_coords.end(), {real1[1], real2[1]});
        data.wires.push_back({real1, real2, is_horizontal, is_vertical, entry.order});
      } else {
        route_x_coords.push_back(real1[0]);
        route_y_coords.push_back(real1[1]);
      }
    }
    // net_data[net_name] = data: a later net of the same name replaces it
    egr_net_data_[net_name] = std::move(data);
  }
  route_grid_x_um_ = build_route_coord_axis(std::move(route_x_coords));
  route_grid_y_um_ = build_route_coord_axis(std::move(route_y_coords));
  route_pitch_x_um_ = estimate_route_pitch(route_grid_x_um_);
  route_pitch_y_um_ = estimate_route_pitch(route_grid_y_um_);
  std::clog << "Parsed gpugr route entries: " << egr_net_data_.size() << " nets\n";
}

torch::Tensor EGRLDirectionResolver::resolve_l_directions(SteinerTopo& steiner_topo_op) {
  if (egr_net_data_.empty()) {
    std::clog << "WARNING: No EGR data parsed, returning all UNKNOWN\n";
    return torch::full({steiner_topo_op.flat_pin_from.numel()}, static_cast<int>(UNKNOWN), torch::kInt32);
  }
  const auto flat_pin_from_span = HostInt64Span::view(steiner_topo_op.flat_pin_from);
  const auto flat_pin_to_span = HostInt64Span::view(steiner_topo_op.flat_pin_to);
  const auto net_steiner_start_span = HostInt64Span::view(steiner_topo_op.net_steiner_start);
  const std::vector<int64_t> flat_pin_from(flat_pin_from_span.begin(), flat_pin_from_span.end());
  const std::vector<int64_t> flat_pin_to(flat_pin_to_span.begin(), flat_pin_to_span.end());
  auto newx = steiner_topo_op.newx.detach().cpu().contiguous();
  auto newy = steiner_topo_op.newy.detach().cpu().contiguous();
  const int64_t num_vertices = newx.numel();
  const int64_t num_pins = placedb_.num_pins();

  // _precompute_vertex_to_net
  std::vector<int64_t> vertex_to_net(num_vertices, -1);
  for (int64_t i = 0; i < std::min(num_pins, num_vertices); ++i) vertex_to_net[i] = placedb_.pin2net_map[i];
  for (int64_t net_id = 0; net_id + 1 < net_steiner_start_span.numel; ++net_id) {
    const int64_t start = net_steiner_start_span[net_id], end = net_steiner_start_span[net_id + 1];
    if (start < num_vertices && end <= num_vertices) {
      for (int64_t v = start; v < end; ++v) vertex_to_net[v] = net_id;
    }
  }

  // (newx / scale + shift_x) / dbu in the geometry dtype (float32 arrays,
  // Python float scalars: NumPy keeps float32)
  const bool single_precision = newx.scalar_type() == torch::kFloat32;
  if (!single_precision) throw std::runtime_error("ecc-placeopt: float64 L-direction geometry is not migrated");
  const float scale = static_cast<float>(cfg_.geometry.scale_factor);
  const float shift_x = static_cast<float>(cfg_.geometry.shift_factor[0]);
  const float shift_y = static_cast<float>(cfg_.geometry.shift_factor[1]);
  const float dbu = static_cast<float>(placedb_.dbu);
  std::vector<double> newx_um(num_vertices), newy_um(num_vertices);
  const float* px = newx.data_ptr<float>();
  const float* py = newy.data_ptr<float>();
  for (int64_t i = 0; i < num_vertices; ++i) {
    newx_um[i] = static_cast<float>(static_cast<float>(px[i] / scale + shift_x) / dbu);
    newy_um[i] = static_cast<float>(static_cast<float>(py[i] / scale + shift_y) / dbu);
  }

  if (!native_matcher_) {
    // _candidate_match_tolerances / _endpoint_match_tolerance for source "gpugr"
    std::vector<double> pitches;
    for (const auto& pitch : {route_pitch_x_um_, route_pitch_y_um_}) {
      if (pitch && *pitch > 0) pitches.push_back(*pitch);
    }
    std::vector<double> tolerances;
    double endpoint_limit;
    if (pitches.empty()) {
      tolerances = {1.0, 2.0};
      endpoint_limit = 1.0;
    } else {
      const double base_pitch = *std::min_element(pitches.begin(), pitches.end());
      std::set<double> rounded;
      for (double value : {std::max(base_pitch * 0.10, 0.10), std::max(base_pitch * 0.25, 0.25), std::max(base_pitch * 0.50, 0.50)}) {
        // round(float(value), 6): round half to even at 6 decimals
        if (value > 0) rounded.insert(round6(value));
      }
      tolerances.assign(rounded.begin(), rounded.end());
      if (tolerances.empty()) tolerances = {1.0};
      endpoint_limit = std::min(std::numeric_limits<double>::infinity(), std::max(base_pitch * 0.10, 0.10));
    }
    std::vector<LDirectionMatcher::NetWires> nets(placedb_.net_names.size());
    for (std::size_t n = 0; n < placedb_.net_names.size(); ++n) {
      auto it = egr_net_data_.find(placedb_.net_names[n]);
      if (it != egr_net_data_.end()) nets[n] = it->second;
    }
    native_matcher_ = std::make_unique<LDirectionMatcher>(nets, route_grid_x_um_.value_or(std::vector<double>{}),
                                                          route_grid_y_um_.value_or(std::vector<double>{}), tolerances,
                                                          endpoint_limit);
  }
  auto result = native_matcher_->resolve(flat_pin_from, flat_pin_to, vertex_to_net, newx_um, newy_um, single_precision);
  int64_t stats[5] = {0, 0, 0, 0, 0};  // H, V, straight, fake, unknown
  for (int32_t d : result.directions) ++stats[d == UNKNOWN ? 4 : d];
  if (result.resolved || result.downgraded) {
    std::clog << "Known-path map fallback resolved " << result.resolved << " unresolved edges and downgraded "
              << result.downgraded << " FAKE_STRAIGHT ties to UNKNOWN.\n";
  }
  std::clog << "L direction resolution: h_first=" << stats[0] << ", v_first=" << stats[1] << ", straight=" << stats[2]
            << ", fake_straight=" << stats[3] << ", unknown=" << stats[4] << "\n";
  edge_l_directions = torch::from_blob(result.directions.data(), {static_cast<int64_t>(result.directions.size())}, torch::kInt32).clone();
  steiner_topo_op.edge_l_directions = edge_l_directions;
  return edge_l_directions;
}

}  // namespace ecc_placeopt::ops
