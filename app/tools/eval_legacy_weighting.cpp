// Actual legacy endpoint ordering, physical paths, and weight publication.
#include "workspace.h"
#include <ecc_placeopt/numpy_compat.h>
#include <ecc_placeopt/ops/timing_net_weighting/net_weighting.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 5) { std::cerr << "usage: eval_legacy_weighting <workspace> <case> <inputs.pt> <outputs.pt>\n"; return 2; }
  try {
    using namespace ecc_placeopt;
    std::ifstream stream(argv[3], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(input.at("num_threads").toInt());
    auto ws = tools::load_workspace(argv[1], argv[2]);
    auto& data = *ws->data;
    c10::Dict<std::string, torch::Tensor> output;
    auto put = [&](const std::string& name, const torch::Tensor& value) { output.insert(name, value.detach().clone()); };
    std::set<std::string> tags;
    for (const auto& entry : input) {
      std::string key = entry.key().toStringRef();
      if (key.rfind("sort.", 0) == 0) {
        auto values = entry.value().toTensor();
        std::vector<std::size_t> order;
        if (values.scalar_type() == torch::kFloat64) order = numpy::argsort(std::vector<double>(values.const_data_ptr<double>(), values.const_data_ptr<double>() + values.numel()));
        else order = numpy::argsort(std::vector<float>(values.const_data_ptr<float>(), values.const_data_ptr<float>() + values.numel()));
        std::vector<int64_t> indices(order.begin(), order.end());
        put(key, torch::tensor(indices, torch::kLong));
      } else if (key.size() > 6 && key.substr(key.size()-6) == ".slack") tags.insert(key.substr(0, key.size()-6));
    }
    for (const auto& tag : tags) {
      auto get = [&](const std::string& key) { return input.at(tag + "." + key).toTensor(); };
      ops::TimingPropagation timing;
      timing.start_points = get("start_points"); timing.end_points = get("end_points");
      timing.flat_pin_to_graph_reverse = get("reverse"); timing.flat_pin_to_graph_start_reverse = get("reverse_start");
      timing.pin_pair_arc_keys = get("pair_keys"); timing.flat_pin_pair_arc_start = get("pair_start"); timing.flat_pin_pair_arc_indices = get("pair_indices");
      timing.pin_slack_live_snapshot = get("slack"); timing.pin_rslack_live_snapshot = get("rslack"); timing.pin_fslack_live_snapshot = get("fslack");
      timing.pin_rAAT_live_snapshot = get("raat"); timing.pin_fAAT_live_snapshot = get("faat");
      const auto budgets = get("budgets");
      for (int64_t i = 0; i < budgets.numel(); ++i) {
        const auto count = budgets[i].item<int64_t>();
        auto endpoints = ops::select_worst_endpoints(get("slack"), timing.end_points, std::max<int64_t>(1, count));
        const auto prefix = tag + "." + std::to_string(i);
        put(prefix + ".endpoints", endpoints);
        auto paths = timing.get_critical_paths(endpoints);
        std::vector<int64_t> offsets{0}, pins;
        for (const auto& path : paths) { pins.insert(pins.end(), path.begin(), path.end()); offsets.push_back(pins.size()); }
        put(prefix + ".offsets", torch::tensor(offsets, torch::kLong)); put(prefix + ".pins", torch::tensor(pins, torch::kLong));
        for (const std::string scheme : {"adams", "lilith"}) {
          ws->db.net_weights.assign(ws->db.num_nets(), 1.); ws->db.net_criticality.assign(ws->db.num_nets(), 0.);
          data.timing.pin_slack = get("slack");
          for (int iteration = 0; iteration < 4; ++iteration) {
            ops::update_net_weights_from_tp(scheme, ws->db, data, timing, .6, 2., 100, count,
              iteration == 2 ? 0. : input.at(tag + ".wns").toDouble());
            const auto name = prefix + "." + scheme + "." + std::to_string(iteration);
            put(name + ".weights", torch::tensor(ws->db.net_weights)); put(name + ".criticality", torch::tensor(ws->db.net_criticality));
            put(name + ".deltas", torch::tensor(ws->db.net_weight_deltas)); put(name + ".published_weights", data.conn.net_weights);
          }
        }
      }
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
  } catch (const std::exception& error) { std::cerr << "eval_legacy_weighting: " << error.what() << '\n'; return 1; }
  return 0;
}
