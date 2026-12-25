// Consecutive production forwards: endpoint selection, traversal and adjoints.

#include "workspace.h"
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  const bool scalar = argc == 6 && std::string(argv[5]) == "--scalar";
  if (argc != 5 && !scalar) {
    std::cerr << "usage: eval_timing_pruning <workspace> <case> <inputs.pt> <outputs.pt> [--scalar]\n";
    return 2;
  }
  try {
    using namespace ecc_placeopt;
    using namespace ecc_placeopt::ops;
    std::ifstream stream(argv[3], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(input.at("num_threads").toInt());
    at::globalContext().setDeterministicAlgorithms(input.at("deterministic").toBool(), false);
    auto ws = tools::load_workspace(argv[1], argv[2]);
    c10::Dict<std::string, torch::Tensor> output;
    Params::Json metadata = Params::Json::object();
    auto put = [&](const std::string& name, const torch::Tensor& value) { if (value.defined()) output.insert(name, value.detach()); };
    std::set<std::string> tags;
    for (const auto& item : input) {
      std::string name = item.key().toStringRef();
      if (name.size() > 11 && name.substr(name.size()-11) == ".delay_rise") tags.insert(name.substr(0, name.size()-11));
    }
    for (const auto& tag : tags) for (bool fast : {false, true}) {
      auto data = *ws->data;
      if (scalar) data.sparse_timing_view.reset();
      auto dtype = input.at(tag + ".delay_rise").toTensor().scalar_type();
      data.cast_floating_point_(dtype);
      auto cfg = ws->cfg;
      cfg.timing.timing_aggregation_mode = parse_aggregation_mode(std::string(input.at(tag + ".mode").toStringRef()));
      cfg.timing.timing_aggregation_tau_ps = input.at(tag + ".tau").toDouble();
      cfg.timing.timing_metric_scope = parse_metric_scope(std::string(input.at(tag + ".scope").toStringRef()));
      cfg.timing.production_fast_loop = fast;
      cfg.timing.critical_endpoint_pruning_mode = PruningMode::Dynamic;
      cfg.timing.critical_endpoint_top_k = 2;
      cfg.timing.critical_endpoint_slack_window_ps = 0.;
      cfg.timing.critical_endpoint_refresh_interval = 3;
      cfg.timing.critical_endpoint_hysteresis_interval = 2;
      cfg.timing.critical_endpoint_full_refresh_interval = 5;
      TimingPropagation timing(data, cfg);
      for (int64_t iteration = 0; iteration < 8; ++iteration) {
        std::vector<torch::Tensor> x;
        for (const std::string name : {"delay_rise", "delay_fall", "impulse_rise", "impulse_fall", "cap_rise", "cap_fall"})
          x.push_back((input.at(tag + "." + name).toTensor() * (1. + (iteration % 3) * .01)).clone().requires_grad_(true));
        auto result = timing.forward({x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]}, "lut_only");
        auto [wns, tns, selected] = timing.select_critical_endpoint_timing(result.wns, result.tns);
        auto prefix = tag + (fast ? ".fast." : ".full.") + std::to_string(iteration);
        put(prefix + ".metrics", torch::stack({result.wns, result.tns, result.worst, wns, tns}));
        put(prefix + ".endpoint_slack", timing.last_endpoint_slack_tensor);
        put(prefix + ".endpoint_ids", timing.last_endpoint_ids_tensor);
        put(prefix + ".active", torch::tensor(timing.last_active_endpoint_ids, torch::kLong));
        put(prefix + ".rAAT", timing.pin_rAAT_live_snapshot); put(prefix + ".fAAT", timing.pin_fAAT_live_snapshot);
        put(prefix + ".rSlew", timing.pin_rtran_live); put(prefix + ".fSlew", timing.pin_ftran_live);
        auto loss = wns + tns + (timing.pin_rtran_live.sum() + timing.pin_ftran_live.sum()) * .001;
        auto gradients = torch::autograd::grad({loss}, x, {}, false, false, true);
        for (size_t i = 0; i < gradients.size(); ++i) put(prefix + ".gradient." + std::to_string(i), gradients[i]);
        auto traversal = timing.last_traversal_pruning_stats;
        traversal.erase("preparation_runtime_ms");
        auto artifact = timing.build_critical_endpoint_pruning_artifact(iteration);
        artifact.erase("traversal_preparation_runtime_ms"); artifact["traversal_pruning"].erase("preparation_runtime_ms");
        metadata[prefix] = {{"selector", timing.last_critical_endpoint_pruning_stats}, {"traversal", traversal}, {"objective", selected.to_json()}, {"artifact", artifact}};
      }
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
    std::ofstream(std::string(argv[4]) + ".json") << metadata.dump(2) << '\n';
  } catch (const std::exception& e) { std::cerr << "eval_timing_pruning: " << e.what() << '\n'; return 1; }
  return 0;
}
