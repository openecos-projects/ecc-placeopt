#pragma once

/// dreamplace/ops/steiner_topo/frozen_nets.py: retained-net identities.
/// Buffer segment/candidate state owners are migrated in P7.

#include <torch/torch.h>

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {

class SteinerTopo;

class FrozenNets {
 public:
  void freeze(const SteinerTopo& topo, const std::vector<int>& ids);
  std::vector<torch::Tensor> unpack(std::vector<torch::Tensor> outputs);
  torch::Tensor remap(const torch::Tensor& vertex_ids) const;

  std::vector<int> net_ids;
  torch::Tensor vertex_map;
};

}  // namespace ecc_placeopt::ops

/// dreamplace/ops/steiner_topo/steiner_topo.py: FLUTE topology and live
/// Hanan-grid coordinates (CPU), with the gpugr L-direction resolver of the
/// L-shape routability objective (egr_l_direction.h).
namespace ecc_placeopt::ops {

class EGRLDirectionResolver;

struct SteinerTopoFunction : public torch::autograd::Function<SteinerTopoFunction> {
  static torch::autograd::variable_list forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& pos,
                                                const torch::Tensor& pin_relate_x, const torch::Tensor& pin_relate_y,
                                                const torch::Tensor& net_vertex_start, int64_t num_vertices,
                                                bool deterministic_flag);
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list grad_outputs);
};

class SteinerTopo {
 public:
  SteinerTopo(torch::Tensor flat_net2pin_map, torch::Tensor flat_net2pin_start_map,
              std::optional<int64_t> ignore_net_degree = std::nullopt, std::string algorithm = "FLUTE",
              bool deterministic_flag = false, bool collect_edge_geometry_stats = false,
              std::vector<int> ignored_net_ids = {});

  std::array<torch::Tensor, 2> forward(const torch::Tensor& pos);
  std::array<torch::Tensor, 2> operator()(const torch::Tensor& pos) { return forward(pos); }
  std::array<torch::Tensor, 6> rebuild_tree(const torch::Tensor& pos, bool resolve_l_directions = true);
  void update_cache(const std::vector<torch::Tensor>& outputs, bool sanitize_pin_relate = true);
  std::vector<torch::Tensor> cache() const;

  bool topology_frozen() const { return frozen_topology_generation.has_value(); }
  int64_t freeze_topology();
  std::optional<int64_t> unfreeze_topology();
  void freeze_nets(const std::vector<int>& net_ids) { frozen_nets.freeze(*this, net_ids); }

  torch::Tensor flat_net2pin_map, flat_net2pin_start_map;
  int64_t ignore_net_degree;
  std::vector<int> ignored_net_ids;
  std::string algorithm;
  bool deterministic_flag;
  torch::Tensor newx, newy, pin_relate_x, pin_relate_y, net_vertex_start, net_steiner_start;
  torch::Tensor pin_fa, flat_pin_to, flat_pin_from, flat_pin_to_start, net_flat_topo_sort, net_flat_topo_sort_start;
  std::optional<int64_t> num_vertices;
  int64_t topology_generation = 0, rebuild_count = 0, forward_count = 0;
  std::optional<int64_t> frozen_topology_generation;
  FrozenNets frozen_nets;
  /// L direction of each edge and its resolver (init_l_direction_resolver).
  torch::Tensor edge_l_directions;
  std::shared_ptr<EGRLDirectionResolver> l_direction_resolver;
  std::function<torch::Tensor(SteinerTopo&)> external_l_direction_resolver;

 private:
  void sanitize_pin_relate_indices();
  std::pair<torch::Tensor, torch::Tensor> device_relate_indices(torch::Device device, int64_t num_pins);

  int64_t cached_device_generation_ = -1;
  int64_t cached_num_pins_ = -1;
  std::optional<torch::Device> cached_device_;
  torch::Tensor pin_relate_x_dev_, pin_relate_y_dev_;
};

}  // namespace ecc_placeopt::ops
