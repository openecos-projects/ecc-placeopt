#pragma once

/// @file egr_l_direction.h
/// @brief ops/steiner_topo/egr_l_direction.py (EGRLDirectionResolver, the
/// gpugr route-entry path) over the batched matcher of
/// ops/steiner_topo/src/l_direction_matcher.cpp, rewritten without pybind
/// types. The EGR guide parser, the per-net debug helpers and the edge
/// geometry statistics logs are not ported.

#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/gpugr/xplace_router.h>
#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/tensor_identity.h>

#include <torch/torch.h>

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ecc_placeopt::ops {

class SteinerTopo;

/// L directions of Steiner edges.
enum LDirection : int32_t { UNKNOWN = -1, H_FIRST = 0, V_FIRST = 1, STRAIGHT = 2, FAKE_STRAIGHT = 3 };

/// LDirectionMatcher: route wires of each net, prepared once per routing
/// feedback; resolve() matches the live tree geometry against them.
class LDirectionMatcher {
 public:
  using Point = std::array<double, 2>;
  struct Wire {
    Point a, b;
    bool horizontal, vertical;
    int order;
  };
  struct NetWires {
    bool present = false, snapped = false;
    std::vector<Wire> wires;
  };

  LDirectionMatcher(const std::vector<NetWires>& nets, std::vector<double> x_axis, std::vector<double> y_axis,
                    std::vector<double> tolerances, double endpoint_limit);

  struct Result {
    std::vector<int32_t> directions;
    int resolved = 0, downgraded = 0;
  };
  /// from/to: edge vertices; vertex_net: net of each vertex; x/y: vertex
  /// coordinates in microns.
  Result resolve(const std::vector<int64_t>& from, const std::vector<int64_t>& to, const std::vector<int64_t>& vertex_net,
                 const std::vector<double>& x, const std::vector<double>& y, bool single_precision) const;

 private:
  using Key = std::pair<int64_t, int64_t>;
  struct Net {
    bool present = false, snapped = false;
    std::vector<Wire> wires;
    std::map<Key, std::vector<int>> endpoints;
    std::optional<Point> shared;
  };
  Point snap(const Net& net, Point p) const;
  int first(const Net& net, Point p, Point target, double tolerance) const;
  int direction(const Net& net, Point p, Point q, bool single_precision) const;
  void add_h(std::vector<float>& map, int a, int b, int y) const;
  void add_v(std::vector<float>& map, int x, int a, int b) const;
  double sum_h(const std::vector<float>& map, int a, int b, int y) const;
  double sum_v(const std::vector<float>& map, int x, int a, int b) const;

  std::vector<Net> nets_;
  std::vector<double> x_, y_, tolerances_;
  double endpoint_limit_;
};

/// EGRLDirectionResolver for gpugr route entries.
class EGRLDirectionResolver {
 public:
  EGRLDirectionResolver(const MacroPlaceDB& placedb, const PlaceOptConfig& cfg);

  /// parse_gpugr_route_entries: net wires in microns and the route axes.
  void parse_gpugr_route_entries(const std::vector<XplaceNetRoute>& route_entries);
  /// resolve_l_directions(steiner_topo_op): directions for the live tree;
  /// also sets steiner_topo_op.edge_l_directions.
  torch::Tensor resolve_l_directions(SteinerTopo& steiner_topo_op);

  torch::Tensor edge_l_directions;

 private:
  const MacroPlaceDB& placedb_;
  const PlaceOptConfig& cfg_;
  std::unordered_map<std::string, int64_t> net_name2id_;
  std::unordered_map<std::string, LDirectionMatcher::NetWires> egr_net_data_;
  std::optional<std::vector<double>> route_grid_x_um_, route_grid_y_um_;
  std::optional<double> route_pitch_x_um_, route_pitch_y_um_;
  std::unique_ptr<LDirectionMatcher> native_matcher_;
};

}  // namespace ecc_placeopt::ops
