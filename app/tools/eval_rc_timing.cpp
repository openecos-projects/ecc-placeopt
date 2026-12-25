// eval_rc_timing <inputs.pt> <outputs.pt>: FLUTE -> live RC -> gradients.

#include <ecc_placeopt/ops/rc_timing/rc_timing.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>

#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: eval_rc_timing <inputs.pt> <outputs.pt>\n";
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
    const std::array<const char*, 3> mode_names{"generic", "rise", "fall"};
    const std::array<const char*, 6> group_names{"pin_caps", "loads", "delays", "ldelays", "betas", "impulses"};
    for (const auto& tag : tags) {
      auto pos = inputs.at(tag + ".pos").toTensor().clone().requires_grad_(true);
      ecc_placeopt::ops::SteinerTopo topo(inputs.at("flat_net2pin_map").toTensor(),
                                          inputs.at("flat_net2pin_start_map").toTensor(),
                                          inputs.at("ignore_net_degree").toInt(), "FLUTE",
                                          inputs.at(tag + ".deterministic").toBool());
      topo.rebuild_tree(pos);
      auto [x, y] = topo(pos);
      auto caps = inputs.at("pin_caps_base").toTensor().to(pos.scalar_type()).clone().requires_grad_(true);
      auto rcaps = inputs.at("pin_rcaps_base").toTensor().to(pos.scalar_type()).clone().requires_grad_(true);
      auto fcaps = inputs.at("pin_fcaps_base").toTensor().to(pos.scalar_type()).clone().requires_grad_(true);
      ecc_placeopt::ops::RCTiming rc(inputs.at("r_unit").toDouble(), inputs.at("c_unit").toDouble(),
                                    inputs.at("scale_factor").toDouble(), inputs.at("dbu").toDouble());
      auto values = rc.forward(x, y, topo.net_flat_topo_sort, topo.net_flat_topo_sort_start,
                                topo.pin_fa, topo.flat_pin_to_start, topo.flat_pin_to, topo.flat_pin_from,
                                caps, rcaps, fcaps);
      const std::array<ecc_placeopt::ops::RCModes, 6> groups{
          values.pin_caps, values.loads, values.delays, values.ldelays, values.betas, values.impulses};
      for (size_t group = 0; group < groups.size(); ++group) {
        for (size_t mode = 0; mode < mode_names.size(); ++mode) {
          out.insert(tag + "." + group_names[group] + "." + mode_names[mode], groups[group][mode].detach());
        }
      }
      auto loss = values.loads[0].sum();
      loss = loss + values.delays[1].sum();
      loss = loss + values.ldelays[2].sum();
      loss = loss + values.betas[0].sum();
      loss = loss + values.impulses[1].sum();
      auto grad = torch::autograd::grad({loss}, {pos, caps, rcaps, fcaps});
      for (size_t i = 0; i < grad.size(); ++i) out.insert(tag + ".gradient." + std::to_string(i), grad[i]);
      out.insert(tag + ".net_cap", rc.net_cap);
      out.insert(tag + ".flat_pin_to_res", rc.flat_pin_to_res);
      out.insert(tag + ".edge_resistance", rc.edge_resistance);
    }
    auto result = torch::pickle_save(out);
    std::ofstream(argv[2], std::ios::binary).write(result.data(), result.size());
  } catch (const std::exception& e) {
    std::cerr << "eval_rc_timing: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
