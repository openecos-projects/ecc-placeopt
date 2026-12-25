// eval_steiner_topo <inputs.pt> <outputs.pt>
// Exercises FLUTE rebuild, live coordinates/gradients, window freeze and
// retained-net refresh on Python baseline pin positions.

#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>

#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

namespace {

const std::vector<std::string> cache_names{
    "newx", "newy", "pin_relate_x", "pin_relate_y", "net_vertex_start", "net_steiner_start",
    "pin_fa", "flat_pin_to", "flat_pin_from", "flat_pin_to_start", "net_flat_topo_sort", "net_flat_topo_sort_start"};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: eval_steiner_topo <inputs.pt> <outputs.pt>\n";
    return 2;
  }
  try {
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    auto inputs = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(inputs.at("num_threads").toInt());
    std::set<std::string> tags;
    for (const auto& entry : inputs) {
      const std::string key = entry.key().toStringRef();
      if (key.size() > 4 && key.substr(key.size() - 4) == ".pos") tags.insert(key.substr(0, key.size() - 4));
    }
    c10::Dict<std::string, torch::Tensor> out;
    for (const auto& tag : tags) {
      auto pos = inputs.at(tag + ".pos").toTensor().clone().requires_grad_(true);
      ecc_placeopt::ops::SteinerTopo topo(inputs.at("flat_net2pin_map").toTensor(),
                                          inputs.at("flat_net2pin_start_map").toTensor(),
                                          inputs.at("ignore_net_degree").toInt(), "FLUTE",
                                          inputs.at(tag + ".deterministic").toBool());
      auto dump_cache = [&](const std::string& stage) {
        auto cache = topo.cache();
        for (size_t i = 0; i < cache.size(); ++i) out.insert(tag + "." + stage + "." + cache_names[i], cache[i].clone());
      };
      topo.rebuild_tree(pos);
      dump_cache("initial");
      auto [x, y] = topo(pos);
      out.insert(tag + ".x", x.detach());
      out.insert(tag + ".y", y.detach());
      auto weights = torch::arange(1, x.numel() + 1, pos.options().requires_grad(false));
      auto loss = (x * weights).sum() + (y * weights.flip({0})).sum();
      out.insert(tag + ".gradient", torch::autograd::grad({loss}, {pos})[0]);

      const auto frozen_generation = topo.freeze_topology();
      auto moved = (pos.detach() + torch::linspace(0.01, 0.02, pos.numel(), pos.options().requires_grad(false)))
                       .requires_grad_(true);
      auto [moved_x, moved_y] = topo(moved);
      out.insert(tag + ".frozen_x", moved_x.detach());
      out.insert(tag + ".frozen_y", moved_y.detach());
      // An unused y output must still give the native backward a zero gradient.
      out.insert(tag + ".frozen_gradient", torch::autograd::grad({moved_x.square().sum()}, {moved})[0]);
      const auto unfrozen_generation = topo.unfreeze_topology();
      topo.freeze_nets({0});
      topo.rebuild_tree(moved.detach());
      dump_cache("refreshed");
      out.insert(tag + ".vertex_map", topo.frozen_nets.vertex_map);
      out.insert(tag + ".counts", torch::tensor({topo.topology_generation, topo.rebuild_count, topo.forward_count,
                                                  frozen_generation, unfrozen_generation.value()}, torch::kLong));
    }
    auto result = torch::pickle_save(out);
    std::ofstream(argv[2], std::ios::binary).write(result.data(), result.size());
  } catch (const std::exception& e) {
    std::cerr << "eval_steiner_topo: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
