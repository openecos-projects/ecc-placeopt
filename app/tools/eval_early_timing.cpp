// Qualified min schema and physical/sparse early propagation QA, including
// successful/failed publication of the complete production evaluation.

#include "workspace.h"
#include <ecc_placeopt/ops/timing_propagation/early_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/flows/hold_timing.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  const bool scalar = argc == 6 && std::string(argv[5]) == "--scalar";
  if (argc != 5 && !scalar) {
    std::cerr << "usage: eval_early_timing <workspace> <case> <inputs.pt> <outputs.pt> [--scalar]\n";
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
    auto hold = std::make_shared<HoldTimingData>(*read_hold_timing_schema(ws->raw, *ws->raw_timing, ws->data->sparse_min_timing_view));
    if (scalar) hold->sparse_view.reset();
    c10::Dict<std::string, torch::Tensor> output;
    Params::Json metadata = Params::Json::object();
    auto put = [&](const std::string& name, const torch::Tensor& value) { if (value.defined()) output.insert(name, value.detach()); };
#define PUT_SCHEMA(name) put("schema." #name, hold->name)
    PUT_SCHEMA(endpoint_valid); PUT_SCHEMA(endpoint_reason); PUT_SCHEMA(check_valid); PUT_SCHEMA(check_reason);
    PUT_SCHEMA(startpoint_valid); PUT_SCHEMA(input_arrival); PUT_SCHEMA(input_slew); PUT_SCHEMA(lib_arc_check_types); PUT_SCHEMA(lib_arc_is_latch_data);
#undef PUT_SCHEMA
    for (int edge = 0; edge < 2; ++edge) {
      put("schema.min_pin_caps." + std::to_string(edge), hold->min_pin_caps[edge]);
      put("schema.output_caps." + std::to_string(edge), hold->output_caps[edge]);
    }
    std::set<std::string> tags;
    for (const auto& item : input) {
      std::string name = item.key().toStringRef();
      if (name.size() > 11 && name.substr(name.size()-11) == ".delay_rise") tags.insert(name.substr(0, name.size()-11));
    }
    for (const auto& tag : tags) for (bool fast : {false, true}) for (bool native : {false, true}) {
      auto data = *ws->data;
      data.hold_timing_data = hold;
      if (scalar) data.sparse_timing_view.reset();
      const auto dtype = input.at(tag + ".delay_rise").toTensor().scalar_type();
      data.cast_floating_point_(dtype);
      auto cfg = ws->cfg;
      cfg.timing.timing_hold_enabled = true;
      cfg.timing.production_fast_loop = fast;
      cfg.timing.timing_aggregation_mode = parse_aggregation_mode(std::string(input.at(tag + ".mode").toStringRef()));
      cfg.timing.timing_aggregation_tau_ps = input.at(tag + ".tau").toDouble();
      TimingPropagation timing(data, cfg);
      std::vector<torch::Tensor> x;
      for (const std::string name : {"delay_rise", "delay_fall", "impulse_rise", "impulse_fall", "cap_rise", "cap_fall"}) {
        x.push_back(input.at(tag + "." + name).toTensor().clone().requires_grad_(true));
      }
      const auto prefix = tag + ".fast" + std::to_string(fast) + ".native" + std::to_string(native);
      EarlyTimingResult result;
      std::array<int64_t, 2> dispatch{0, 0};
      if (native) {
        EarlyPropagation early(data, true);
        result = early.forward(timing, {x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]});
        dispatch = early.native_dispatch;
      } else {
        flows::EarlyRCInputs rc{{x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]}, {}, true};
        auto setup = timing.forward({x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]}, "lut_only", &rc);
        result = *timing.last_evaluation->hold;
        put(prefix + ".setup", torch::stack({setup.wns, setup.tns, setup.worst}));
        metadata[prefix] = {{"report", timing.last_evaluation->hold_report()}, {"snapshot", timing.last_evaluation->hold_phase_snapshot()}};
      }
#define PUT_RESULT(name) put(prefix + "." #name, result.name)
      PUT_RESULT(context_slack); PUT_RESULT(endpoint_slack); PUT_RESULT(hold_wns); PUT_RESULT(hold_tns); PUT_RESULT(hold_worst); PUT_RESULT(hold_violations);
      PUT_RESULT(removal_wns); PUT_RESULT(removal_tns); PUT_RESULT(removal_worst); PUT_RESULT(removal_violations); PUT_RESULT(state_arrivals);
#undef PUT_RESULT
      for (int edge = 0; edge < 2; ++edge) put(prefix + ".slew." + std::to_string(edge), result.slews[edge]);
      for (size_t domain = 0; domain < result.arrivals.size(); ++domain) for (int edge = 0; edge < 2; ++edge) {
        put(prefix + ".domain." + std::to_string(domain) + "." + std::to_string(edge), result.arrivals[domain].second[edge]);
      }
      for (double margin : {0., 10.}) {
        auto deficit = result.deficits(margin);
        put(prefix + ".deficit." + std::to_string(static_cast<int>(margin)), torch::stack({deficit[0], deficit[1]}));
      }
      put(prefix + ".dispatch", torch::tensor(std::vector<int64_t>{dispatch[0], dispatch[1]}, torch::kLong));
      auto loss = result.hold_wns + result.hold_tns + result.removal_wns + result.removal_tns + result.context_slack.sum() * .01;
      for (const auto& slew : result.slews) loss = loss + torch::where(torch::isfinite(slew), slew, 0).sum() * .001;
      auto gradients = torch::autograd::grad({loss}, x, {}, false, false, true);
      for (size_t i = 0; i < gradients.size(); ++i) put(prefix + ".gradient." + std::to_string(i), gradients[i]);
      if (!native) {
        if (tag == *tags.begin()) {
          flows::EarlyRCInputs passive{{x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]}, {}, false};
          timing.forward({x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]}, "lut_only", &passive);
          const auto& h = *timing.last_evaluation->hold;
          put(prefix + ".passive_flags", torch::tensor({int64_t(h.context_slack.requires_grad()), int64_t(h.slews[0].requires_grad()),
            int64_t(h.hold_wns.requires_grad()), timing.evaluation_generation}, torch::kLong));
        }
        bool failed = false;
        try { timing.forward({x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]}, "lut_only"); }
        catch (const c10::Error& e) { failed = std::string(e.what()).find("requires min RC") != std::string::npos; }
        put(prefix + ".failed_publication", torch::tensor({int64_t(failed), int64_t(!timing.last_evaluation), timing.evaluation_generation}, torch::kLong));
      }
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
    std::ofstream(std::string(argv[4]) + ".json") << metadata.dump(2) << '\n';
  } catch (const std::exception& e) { std::cerr << "eval_early_timing: " << e.what() << '\n'; return 1; }
  return 0;
}
