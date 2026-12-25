// Native net-weight kernels, repeated packed pair updates and CPU attraction.

#include <ecc_placeopt/ops/timing_net_weighting/net_weighting.h>
#include <ecc_placeopt/ops/timing_net_weighting/net_weighting.h>
#include <ecc_placeopt/ops/pin2pin_attraction/pin2pin_attraction.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: eval_net_weighting <inputs.pt> <outputs.pt>\n"; return 2; }
  try {
    using namespace ecc_placeopt;
    using namespace ecc_placeopt::ops;
    std::ifstream stream(argv[1], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(input.at("num_threads").toInt());
    c10::Dict<std::string, torch::Tensor> output;
    auto put = [&](const std::string& key, const torch::Tensor& value) { output.insert(key, value.detach().clone()); };
    std::set<std::string> tags;
    for (const auto& entry : input) {
      std::string key = entry.key().toStringRef();
      if (key.size() > 13 && key.substr(key.size()-13) == ".path_offsets") tags.insert(key.substr(0, key.size()-13));
    }
    for (const auto& tag : tags) {
      auto get = [&](const std::string& name) { return input.at(tag + "." + name).toTensor(); };
      auto state = std::make_shared<PinPairWeights>();
      for (int64_t iteration = 1; iteration <= 8; ++iteration) {
        if (pin2pin_pair_accumulation_reset_due(iteration)) state->clear();
        auto batch = accumulate_pin2pin_pairs(get("path_offsets"), get("path_pins"), get("endpoint_slacks"), get("path_valid"),
          get("pin2node"), state->pair_keys, state->pair_weights, input.at(tag + ".wns").toDouble(), 10., 10.4, .2);
        state->pair_keys = batch.pair_keys; state->pair_weights = batch.pair_weights; state->length = batch.pair_weights.numel();
        auto prefix = tag + ".pairs." + std::to_string(iteration);
        put(prefix + ".keys", batch.pair_keys); put(prefix + ".weights", batch.pair_weights);
        put(prefix + ".counts", torch::tensor({batch.raw_pair_count, batch.unique_pair_count, batch.updated_pair_count, batch.clamped_pair_count}, torch::kLong));
        auto pos = get("pin_pos").clone().requires_grad_(true);
        Pin2PinAttraction attraction(get("pin_mask"), state);
        auto loss = attraction(pos); put(prefix + ".attraction", loss);
        put(prefix + ".gradient", torch::autograd::grad({loss * 1.25}, {pos})[0]);
      }
      auto offsets = get("path_offsets").to(torch::kLong), pins = get("path_pins").to(torch::kLong);
      std::vector<std::vector<int64_t>> paths;
      for (int64_t i = 0; i < offsets.numel()-1; ++i) {
        if (!get("path_valid")[i].item<bool>()) continue;
        const auto begin = offsets[i].item<int64_t>(), end = offsets[i+1].item<int64_t>();
        paths.emplace_back(pins.const_data_ptr<int64_t>()+begin, pins.const_data_ptr<int64_t>()+end);
      }
      for (const std::string scheme : {"adams", "lilith"}) {
        auto weights = get("net_weights").clone(), criticality = torch::zeros_like(weights);
        for (int64_t iteration = 0; iteration < 4; ++iteration) {
          if (scheme == "adams") apply_adams(weights, criticality, get("degree"), 100, get("pin2net"), paths, 2.);
          else apply_lilith(weights, criticality, get("degree"), 100, get("flat_netpin"), get("netpin_start"),
            get("pin_slack").to(weights.scalar_type()), iteration == 2 ? 0. : input.at(tag + ".wns").toDouble(), .6, 2.);
          auto prefix = tag + "." + scheme + "." + std::to_string(iteration);
          put(prefix + ".weights", weights); put(prefix + ".criticality", criticality);
        }
      }
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[2], std::ios::binary).write(saved.data(), saved.size());
  } catch (const std::exception& e) { std::cerr << "eval_net_weighting: " << e.what() << '\n'; return 1; }
  return 0;
}
