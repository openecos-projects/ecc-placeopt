// Pin coordinates -> FLUTE -> live RC -> sparse timing -> coordinate adjoint.

#include "workspace.h"

#include <ecc_placeopt/ops/rc_timing/rc_timing.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: eval_timing_chain <workspace> <case> <inputs.pt> <outputs.pt>\n";
    return 2;
  }
  try {
    using namespace ecc_placeopt::ops;
    std::ifstream stream(argv[3], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(input.at("num_threads").toInt());
    at::globalContext().setDeterministicAlgorithms(true, false);
    auto ws = ecc_placeopt::tools::load_workspace(argv[1], argv[2]);
    c10::Dict<std::string, torch::Tensor> output;
    auto put = [&](const std::string& name, const torch::Tensor& value) { if (value.defined()) output.insert(name, value.detach()); };
    std::set<std::string> tags;
    for (const auto& entry : input) {
      std::string name = entry.key().toStringRef();
      if (name.size() > 4 && name.substr(name.size()-4) == ".pos") tags.insert(name.substr(0, name.size()-4));
    }
    for (const auto& tag : tags) for (const std::string mode : {"hard", "smooth"}) {
      auto data = *ws->data;
      const auto dtype = input.at(tag + ".pos").toTensor().scalar_type();
      data.cast_floating_point_(dtype);
      auto cfg = ws->cfg;
      cfg.timing.timing_aggregation_mode = ecc_placeopt::parse_aggregation_mode(mode);
      cfg.timing.timing_aggregation_tau_ps = 2.;
      cfg.timing.timing_metric_scope = ecc_placeopt::MetricScope::SetupPlusRecovery;
      cfg.timing.production_fast_loop = true;
      cfg.timing.timing_lut_2d_native_op = "auto";
      TimingPropagation timing(data, cfg);
      auto pos = input.at(tag + ".pos").toTensor().clone().requires_grad_(true);
      SteinerTopo topo(input.at("flat_net2pin_map").toTensor(), input.at("flat_net2pin_start_map").toTensor(),
                       input.at("ignore_net_degree").toInt(), "FLUTE", input.at(tag + ".deterministic").toBool());
      topo.rebuild_tree(pos);
      auto [x, y] = topo(pos);
      auto caps = input.at("pin_caps_base").toTensor().to(dtype).clone().requires_grad_(true);
      auto rcaps = input.at("pin_rcaps_base").toTensor().to(dtype).clone().requires_grad_(true);
      auto fcaps = input.at("pin_fcaps_base").toTensor().to(dtype).clone().requires_grad_(true);
      RCTiming rc(input.at("r_unit").toDouble(), input.at("c_unit").toDouble(), input.at("scale_factor").toDouble(), input.at("dbu").toDouble());
      auto values = rc.forward(x, y, topo.net_flat_topo_sort, topo.net_flat_topo_sort_start,
                                topo.pin_fa, topo.flat_pin_to_start, topo.flat_pin_to, topo.flat_pin_from, caps, rcaps, fcaps);
      auto result = timing.forward({values.delays[1], values.delays[2]}, {values.impulses[1], values.impulses[2]},
                                    {values.loads[1], values.loads[2]}, "lut_only");
      auto prefix = tag + "." + mode;
      put(prefix + ".wns", result.wns); put(prefix + ".tns", result.tns); put(prefix + ".worst", result.worst);
      put(prefix + ".endpoint_slack", timing.last_endpoint_slack_tensor);
      put(prefix + ".rtran", timing.pin_rtran_live); put(prefix + ".ftran", timing.pin_ftran_live);
      put(prefix + ".rcap", values.loads[1]); put(prefix + ".fcap", values.loads[2]);
      put(prefix + ".rdelay", values.delays[1]); put(prefix + ".fdelay", values.delays[2]);
      put(prefix + ".rimpulse", values.impulses[1]); put(prefix + ".fimpulse", values.impulses[2]);
      auto loss = result.wns + result.tns + timing.last_endpoint_slack_tensor.sum() * .01 +
                  (timing.pin_rtran_live.sum() + timing.pin_ftran_live.sum()) * .001;
      auto gradients = torch::autograd::grad({loss}, {pos, caps, rcaps, fcaps}, {}, false, false, true);
      for (size_t i = 0; i < gradients.size(); ++i) put(prefix + ".gradient." + std::to_string(i), gradients[i]);
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
  } catch (const std::exception& e) { std::cerr << "eval_timing_chain: " << e.what() << '\n'; return 1; }
  return 0;
}
