// ops/steiner_topo: steiner_topo.py and frozen_nets.py.
//
// Port of dreamplace/ops/steiner_topo/frozen_nets.py: freeze/build_options,
// unpack and remap. Buffer state publication belongs to its P7 owners.

#include <ecc_placeopt/ops/steiner_topo/egr_l_direction.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/resource_paths.h>

#include "utility/src/namespace.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <tuple>

namespace ecc_placeopt::ops {

void FrozenNets::freeze(const SteinerTopo& topo, const std::vector<int>& ids) {
  if (!topo.num_vertices) throw std::runtime_error("cannot retain nets before topology initialization");
  std::set<int> merged(net_ids.begin(), net_ids.end());
  merged.insert(ids.begin(), ids.end());
  const auto nets = topo.flat_net2pin_start_map.numel() - 1;
  for (int net : merged) {
    if (net < 0 || net >= nets) throw std::invalid_argument("frozen net ID is outside the current net domain");
  }
  net_ids.assign(merged.begin(), merged.end());
}

std::vector<torch::Tensor> FrozenNets::unpack(std::vector<torch::Tensor> outputs) {
  if (!net_ids.empty()) {
    vertex_map = outputs.back();
    outputs.pop_back();
  } else {
    vertex_map = torch::Tensor();
  }
  return outputs;
}

torch::Tensor FrozenNets::remap(const torch::Tensor& vertex_ids) const {
  if (!vertex_map.defined()) return vertex_ids;
  auto mapping = vertex_map.to(vertex_ids.device());
  if (!((vertex_ids >= 0) & (vertex_ids < mapping.numel())).all().item<bool>()) {
    throw std::runtime_error("retained segment vertex is outside the previous topology");
  }
  auto result = mapping.index({vertex_ids.to(torch::kLong)});
  if ((result < 0).any().item<bool>()) throw std::runtime_error("cannot map a Steiner vertex of an unfrozen net");
  return result.to(vertex_ids.scalar_type());
}

}  // namespace ecc_placeopt::ops

// Port of dreamplace/ops/steiner_topo/steiner_topo.py:
//   Functions                      lines 28-89
//   initialization / forward       lines 101-187
//   cache / sanitize               lines 189-208, 246-347
//   FLUTE rebuild / freeze         lines 557-628, 915-939
// EGR/GGR feedback and edge geometry reports are migrated with P6.
DREAMPLACE_BEGIN_NAMESPACE
std::vector<at::Tensor> build_tree(at::Tensor pos, at::Tensor flat_netpin, at::Tensor netpin_start,
                                   int ignore_net_degree, const std::string& powv_file, const std::string& post_file,
                                   bool deterministic_flag, const std::vector<int>& frozen_net_ids,
                                   const std::vector<at::Tensor>& previous_cache,
                                   const std::vector<int>& ignored_net_ids);
std::vector<at::Tensor> steiner_topo_forward(at::Tensor pin_pos, at::Tensor pin_relate_x, at::Tensor pin_relate_y,
                                            int num_vertices, bool deterministic_flag);
at::Tensor steiner_topo_backward(at::Tensor grad_newx, at::Tensor grad_newy, at::Tensor pos,
                                 at::Tensor pin_relate_x, at::Tensor pin_relate_y);
DREAMPLACE_END_NAMESPACE

namespace ecc_placeopt::ops {

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

variable_list SteinerTopoFunction::forward(AutogradContext* ctx, const torch::Tensor& pos,
                                           const torch::Tensor& pin_relate_x, const torch::Tensor& pin_relate_y,
                                           const torch::Tensor& net_vertex_start, int64_t num_vertices,
                                           bool deterministic_flag) {
  TORCH_CHECK(pos.defined() && pos.dim() == 1 && pos.numel() % 2 == 0 && at::isFloatingType(pos.scalar_type()),
              "SteinerTopo pos must be a 1-D floating tensor of [x..., y...] coordinates");
  TORCH_CHECK(num_vertices >= 0 && pin_relate_x.defined() && pin_relate_y.defined()
                  && pin_relate_x.numel() >= num_vertices && pin_relate_y.numel() >= num_vertices,
              "SteinerTopo pin_relate size mismatch");
  variable_list saved, output;
  if (pos.is_cuda()) {
    const auto num_pins = pos.numel() / 2;
    TORCH_CHECK(num_vertices == 0 || num_pins > 0, "SteinerTopo requires pins when num_vertices > 0");
    auto relate_x = pin_relate_x.slice(0, 0, num_vertices).to(pos.device(), torch::kLong).contiguous();
    auto relate_y = pin_relate_y.slice(0, 0, num_vertices).to(pos.device(), torch::kLong).contiguous();
    output = {pos.slice(0, 0, num_pins).index_select(0, relate_x).contiguous(),
              pos.slice(0, num_pins, 2 * num_pins).index_select(0, relate_y).contiguous()};
    saved = {pos, relate_x, relate_y};
  } else if (deterministic_flag) {
    const auto num_pins = pos.numel() / 2;
    TORCH_CHECK(num_vertices == 0 || num_pins > 0, "SteinerTopo requires pins when num_vertices > 0");
    auto relate_x = pin_relate_x.slice(0, 0, num_vertices).contiguous();
    auto relate_y = pin_relate_y.slice(0, 0, num_vertices).contiguous();
    if (num_vertices > 0) {
      auto rx_long = relate_x.to(torch::kLong);
      auto ry_long = relate_y.to(torch::kLong);
      TORCH_CHECK(rx_long.min().item<int64_t>() >= 0 && rx_long.max().item<int64_t>() < num_pins
                      && ry_long.min().item<int64_t>() >= 0 && ry_long.max().item<int64_t>() < num_pins,
                  "SteinerTopo pin_relate index out of bounds");
      output = {pos.slice(0, 0, num_pins).index_select(0, rx_long).contiguous(),
                pos.slice(0, num_pins).index_select(0, ry_long).contiguous()};
    } else {
      output = {torch::empty({0}, pos.options()), torch::empty({0}, pos.options())};
    }
    saved = {pos, relate_x, relate_y};
  } else {
    auto relate_x = pin_relate_x.contiguous();
    auto relate_y = pin_relate_y.contiguous();
    output = DREAMPLACE_NAMESPACE::steiner_topo_forward(pos, relate_x, relate_y,
                                                        static_cast<int>(num_vertices), false);
    saved = {pos, relate_x, relate_y, net_vertex_start.contiguous()};
  }
  ctx->save_for_backward(saved);
  return output;
}

variable_list SteinerTopoFunction::backward(AutogradContext* ctx, variable_list grad_outputs) {
  auto saved = ctx->get_saved_variables();
  if (saved[0].is_cuda()) {
    const auto num_pins = saved[0].numel() / 2;
    auto grad = torch::zeros_like(saved[0]);
    if (grad_outputs[0].defined() && grad_outputs[0].numel()) {
      grad.slice(0, 0, num_pins).index_add_(0, saved[1], grad_outputs[0].contiguous());
    }
    if (grad_outputs[1].defined() && grad_outputs[1].numel()) {
      grad.slice(0, num_pins, 2 * num_pins).index_add_(0, saved[2], grad_outputs[1].contiguous());
    }
    return {grad, {}, {}, {}, {}, {}};
  }
  auto grad = DREAMPLACE_NAMESPACE::steiner_topo_backward(grad_outputs[0].contiguous(), grad_outputs[1].contiguous(),
                                                         saved[0], saved[1], saved[2]);
  return {grad, {}, {}, {}, {}, {}};
}

SteinerTopo::SteinerTopo(torch::Tensor flat_net2pin_map_, torch::Tensor flat_net2pin_start_map_,
                         std::optional<int64_t> ignore_net_degree_, std::string algorithm_,
                         bool deterministic_flag_, bool collect_edge_geometry_stats,
                         std::vector<int> ignored_net_ids_)
    : flat_net2pin_map(flat_net2pin_map_.contiguous()),
      flat_net2pin_start_map(flat_net2pin_start_map_.contiguous()),
      ignore_net_degree(ignore_net_degree_.value_or(flat_net2pin_map_.numel() + 1)),
      algorithm(std::move(algorithm_)),
      deterministic_flag(deterministic_flag_) {
  std::set<int> unique_ignored;
  for (int net_id : ignored_net_ids_) {
    if (net_id >= 0) unique_ignored.insert(net_id);
  }
  ignored_net_ids.assign(unique_ignored.begin(), unique_ignored.end());
  if (collect_edge_geometry_stats) {
    throw std::runtime_error("ecc-placeopt: Steiner edge geometry reports are not migrated yet (P6)");
  }
}

std::pair<torch::Tensor, torch::Tensor> SteinerTopo::device_relate_indices(torch::Device device, int64_t num_pins) {
  if (!cached_device_ || *cached_device_ != device || cached_device_generation_ != topology_generation
      || cached_num_pins_ != num_pins || !pin_relate_x_dev_.defined() || !pin_relate_y_dev_.defined()) {
    const auto n = *num_vertices;
    TORCH_CHECK(n >= 0 && pin_relate_x.numel() >= n && pin_relate_y.numel() >= n,
                "SteinerTopo pin_relate size mismatch");
    TORCH_CHECK(n == 0 || num_pins > 0, "SteinerTopo requires pins when num_vertices > 0");
    auto rx_cpu = pin_relate_x.slice(0, 0, n).to(torch::kCPU, torch::kLong);
    auto ry_cpu = pin_relate_y.slice(0, 0, n).to(torch::kCPU, torch::kLong);
    if (n > 0) {
      TORCH_CHECK(rx_cpu.min().item<int64_t>() >= 0 && rx_cpu.max().item<int64_t>() < num_pins
                      && ry_cpu.min().item<int64_t>() >= 0 && ry_cpu.max().item<int64_t>() < num_pins,
                  "SteinerTopo pin_relate index out of bounds for pin count ", num_pins);
    }
    pin_relate_x_dev_ = rx_cpu.to(device).contiguous();
    pin_relate_y_dev_ = ry_cpu.to(device).contiguous();
    cached_device_ = device;
    cached_device_generation_ = topology_generation;
    cached_num_pins_ = num_pins;
  }
  return {pin_relate_x_dev_, pin_relate_y_dev_};
}

std::array<torch::Tensor, 2> SteinerTopo::forward(const torch::Tensor& pos) {
  if (!pin_relate_x.defined() || !pin_relate_y.defined() || !net_vertex_start.defined() || !num_vertices) {
    throw std::runtime_error("SteinerTopo topology not initialized. Call rebuild_tree and update_topology first.");
  }
  if (topology_frozen() && *frozen_topology_generation != topology_generation) {
    throw std::runtime_error("SteinerTopo frozen topology generation changed");
  }
  TORCH_CHECK(pos.defined() && pos.dim() == 1 && pos.numel() % 2 == 0 && at::isFloatingType(pos.scalar_type()),
              "SteinerTopo pos must be a 1-D floating tensor of [x..., y...] coordinates");
  // In the deterministic Python path the counter advances before apply().
  if (deterministic_flag) ++forward_count;
  variable_list result;
  if (pos.is_cuda()) {
    auto [relate_x_dev, relate_y_dev] = device_relate_indices(pos.device(), pos.numel() / 2);
    result = SteinerTopoFunction::apply(pos, relate_x_dev, relate_y_dev, net_vertex_start,
                                          *num_vertices, deterministic_flag);
  } else {
    result = SteinerTopoFunction::apply(pos, pin_relate_x, pin_relate_y, net_vertex_start,
                                          *num_vertices, deterministic_flag);
  }
  if (!deterministic_flag) ++forward_count;
  return {result[0], result[1]};
}

std::vector<torch::Tensor> SteinerTopo::cache() const {
  return {newx, newy, pin_relate_x, pin_relate_y, net_vertex_start, net_steiner_start,
          pin_fa, flat_pin_to, flat_pin_from, flat_pin_to_start, net_flat_topo_sort, net_flat_topo_sort_start};
}

void SteinerTopo::update_cache(const std::vector<torch::Tensor>& outputs, bool sanitize_pin_relate) {
  TORCH_CHECK(outputs.size() == 12, "SteinerTopo cache must contain 12 tensors");
  newx = outputs[0];
  newy = outputs[1];
  pin_relate_x = outputs[2].contiguous();
  pin_relate_y = outputs[3].contiguous();
  net_vertex_start = outputs[4].contiguous();
  net_steiner_start = outputs[5].contiguous();
  pin_fa = outputs[6].contiguous();
  flat_pin_to = outputs[7].contiguous();
  flat_pin_from = outputs[8].contiguous();
  flat_pin_to_start = outputs[9].contiguous();
  net_flat_topo_sort = outputs[10].contiguous();
  net_flat_topo_sort_start = outputs[11].contiguous();
  num_vertices = newx.numel();
  cached_device_.reset();
  cached_device_generation_ = -1;
  cached_num_pins_ = -1;
  pin_relate_x_dev_ = torch::Tensor();
  pin_relate_y_dev_ = torch::Tensor();
  if (sanitize_pin_relate) sanitize_pin_relate_indices();
}

void SteinerTopo::sanitize_pin_relate_indices() {
  if (!pin_relate_x.defined() || !pin_relate_y.defined() || !newx.defined() || !newy.defined()
      || !net_steiner_start.defined() || !flat_net2pin_map.defined() || !flat_net2pin_start_map.defined()
      || net_steiner_start.numel() == 0) return;
  const auto num_pins = net_steiner_start[0].item<int64_t>();
  const auto vertices = num_vertices.value_or(pin_relate_x.numel());
  if (num_pins <= 0 || vertices <= 0) return;
  // Python tolist() exposes float32 coordinates as double Python floats.
  auto starts = net_steiner_start.detach().cpu().to(torch::kLong).contiguous();
  auto pins = flat_net2pin_map.detach().cpu().to(torch::kLong).contiguous();
  auto pin_starts = flat_net2pin_start_map.detach().cpu().to(torch::kLong).contiguous();
  auto x = newx.detach().cpu().to(torch::kDouble).contiguous();
  auto y = newy.detach().cpu().to(torch::kDouble).contiguous();
  const auto* starts_ptr = starts.data_ptr<int64_t>();
  const auto* pins_ptr = pins.data_ptr<int64_t>();
  const auto* pin_starts_ptr = pin_starts.data_ptr<int64_t>();

  auto fallback_pin = [&](int64_t vertex, bool x_axis) -> int64_t {
    if (vertex >= 0 && vertex < num_pins) return vertex;
    const auto net = std::upper_bound(starts_ptr, starts_ptr + starts.numel(), vertex) - starts_ptr - 1;
    if (net < 0 || net + 1 >= starts.numel() || vertex < starts_ptr[net]
        || vertex >= starts_ptr[net + 1] || net + 1 >= pin_starts.numel()) return 0;
    const auto& primary = x_axis ? x : y;
    const auto& secondary = x_axis ? y : x;
    const auto* p = primary.data_ptr<double>();
    const auto* s = secondary.data_ptr<double>();
    const auto target_p = vertex >= 0 && vertex < primary.numel() ? p[vertex] : 0.0;
    const auto target_s = vertex >= 0 && vertex < secondary.numel() ? s[vertex] : 0.0;
    std::optional<std::tuple<double, double, int64_t>> best;
    for (auto index = pin_starts_ptr[net]; index < pin_starts_ptr[net + 1]; ++index) {
      const auto pin = pins_ptr[index];
      if (pin < 0 || pin >= num_pins) continue;
      auto key = std::make_tuple(std::abs(p[pin] - target_p), std::abs(s[pin] - target_s), pin);
      if (!best || key < *best) best = key;
    }
    return best ? std::get<2>(*best) : 0;
  };

  auto sanitize_one = [&](torch::Tensor& relation, bool x_axis) {
    auto values = relation.detach().cpu().to(torch::kLong).contiguous();
    const auto* ptr = values.data_ptr<int64_t>();
    std::vector<int64_t> indices, fixed;
    for (int64_t vertex = 0; vertex < values.numel(); ++vertex) {
      if (ptr[vertex] >= 0 && ptr[vertex] < num_pins) continue;
      auto value = ptr[vertex];
      std::set<int64_t> seen;
      while (value >= num_pins && value < vertices && seen.insert(value).second) value = ptr[value];
      if (value < 0 || value >= num_pins) value = fallback_pin(vertex, x_axis);
      indices.push_back(vertex);
      fixed.push_back(value);
    }
    if (!indices.empty()) {
      relation.index_put_({torch::tensor(indices, torch::TensorOptions().dtype(torch::kLong).device(relation.device()))},
                          torch::tensor(fixed, relation.options()));
    }
    return indices.size();
  };
  const auto fixed_x = sanitize_one(pin_relate_x, true);
  const auto fixed_y = sanitize_one(pin_relate_y, false);
  if (fixed_x || fixed_y) {
    std::clog << "Sanitized invalid Steiner relate indices: x=" << fixed_x << " y=" << fixed_y
              << " num_pins=" << num_pins << " num_vertices=" << vertices << '\n';
  }
}

std::array<torch::Tensor, 6> SteinerTopo::rebuild_tree(const torch::Tensor& pos, bool resolve_l_directions) {
  if (topology_frozen()) throw std::runtime_error("SteinerTopo topology is frozen for the active optimization window");
  const auto previous = frozen_nets.net_ids.empty() ? std::vector<torch::Tensor>{} : cache();
  const auto lut_dir = flute_lut_dir();
  auto outputs = DREAMPLACE_NAMESPACE::build_tree(pos.detach().cpu().contiguous(), flat_net2pin_map,
                                                  flat_net2pin_start_map, static_cast<int>(ignore_net_degree),
                                                  (lut_dir / "POWV9.dat").string(),
                                                  (lut_dir / "POST9.dat").string(), deterministic_flag,
                                                  frozen_nets.net_ids, previous, ignored_net_ids);
  update_cache(frozen_nets.unpack(std::move(outputs)));
  ++topology_generation;
  ++rebuild_count;
  // Directions belong to edges, including when only unbuffered nets rebuild.
  // Timing-only rebuilds reuse the last routing feedback. A route refresh
  // clears directions here and resolves once against its new feedback.
  if (edge_l_directions.defined()) {
    if (resolve_l_directions && external_l_direction_resolver) {
      edge_l_directions = external_l_direction_resolver(*this);
    } else if (resolve_l_directions && l_direction_resolver) {
      edge_l_directions = l_direction_resolver->resolve_l_directions(*this);
    } else {
      edge_l_directions = torch::Tensor();
    }
  }
  return {net_flat_topo_sort, net_flat_topo_sort_start, pin_fa, flat_pin_to, flat_pin_to_start, flat_pin_from};
}

int64_t SteinerTopo::freeze_topology() {
  if (!num_vertices || topology_generation <= 0) throw std::runtime_error("SteinerTopo cannot freeze an uninitialized topology");
  if (topology_frozen() && *frozen_topology_generation != topology_generation) {
    throw std::runtime_error("SteinerTopo frozen topology generation changed");
  }
  frozen_topology_generation = topology_generation;
  return *frozen_topology_generation;
}

std::optional<int64_t> SteinerTopo::unfreeze_topology() {
  auto generation = frozen_topology_generation;
  frozen_topology_generation.reset();
  return generation;
}

}  // namespace ecc_placeopt::ops
