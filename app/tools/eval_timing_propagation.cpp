// Production TimingPropagation owner, including full/fast state and adjoints.

#include "workspace.h"

#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  bool scalar = false;
  torch::Device device(torch::kCPU);
  for (int i = 5; i < argc; ++i) {
    const std::string option(argv[i]);
    if (option == "--scalar") scalar = true;
    else if (option == "--device" && i + 1 < argc) device = torch::Device(argv[++i]);
    else return 2;
  }
  if (argc < 5) {
    std::cerr << "usage: eval_timing_propagation <workspace> <case> <inputs.pt> <outputs.pt> [--scalar] [--device cpu|cuda[:index]]\n";
    return 2;
  }
  if (device.is_cuda() && !device.has_index()) device = torch::Device(torch::kCUDA, 0);
  try {
    using namespace ecc_placeopt::ops;
    std::ifstream stream(argv[3], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(input.at("num_threads").toInt());
    at::globalContext().setDeterministicAlgorithms(input.at("deterministic").toBool(), false);
    auto ws = ecc_placeopt::tools::load_workspace(argv[1], argv[2]);
    c10::Dict<std::string, torch::Tensor> output;
    auto put = [&](const std::string& name, const torch::Tensor& value) { if (value.defined()) output.insert(name, value.detach()); };
    std::set<std::string> tags;
    for (const auto& item : input) {
      std::string name = item.key().toStringRef();
      if (name.size() > 11 && name.substr(name.size()-11) == ".delay_rise") tags.insert(name.substr(0, name.size()-11));
    }
    for (const auto& tag : tags) for (bool fast : {false, true}) {
      auto data = *ws->data;
      if (scalar) data.sparse_timing_view.reset();
      const auto dtype = input.at(tag + ".delay_rise").toTensor().scalar_type();
      data.cast_floating_point_(dtype);
      auto cfg = ws->cfg;
      cfg.timing.timing_aggregation_mode = ecc_placeopt::parse_aggregation_mode(std::string(input.at(tag + ".mode").toStringRef()));
      cfg.timing.timing_aggregation_tau_ps = input.at(tag + ".tau").toDouble();
      cfg.timing.timing_metric_scope = ecc_placeopt::parse_metric_scope(std::string(input.at(tag + ".scope").toStringRef()));
      cfg.timing.production_fast_loop = fast;
      cfg.timing.timing_lut_2d_native_op = "auto";
      cfg.timing.timing_propagation_device = device.is_cuda() ? ecc_placeopt::TimingDeviceMode::Cuda : ecc_placeopt::TimingDeviceMode::Cpu;
      if (device.is_cuda()) cfg.device.gpu_id = device.index();
      TimingPropagation timing(data, cfg);
      std::vector<torch::Tensor> x;
      for (const std::string field : {"delay_rise", "delay_fall", "impulse_rise", "impulse_fall", "cap_rise", "cap_fall"}) {
        x.push_back(input.at(tag + "." + field).toTensor().to(device).clone().requires_grad_(true));
      }
      auto result = timing.forward({x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]}, "lut_only");
      TORCH_CHECK(result.wns.device() == device, "timing executed on the wrong device: ", result.wns.device());
      const auto prefix = tag + (fast ? ".fast" : ".full");
      put(prefix + ".wns", result.wns); put(prefix + ".tns", result.tns); put(prefix + ".worst", result.worst);
      std::vector<int64_t> flags;
      auto field = [&](const std::string& name, const torch::Tensor& value) {
        put(prefix + "." + name, value);
        flags.push_back(value.defined() && value.requires_grad());
      };
#define PUT_STATE(name) field(#name, timing.name)
      PUT_STATE(last_endpoint_slack_tensor); PUT_STATE(last_endpoint_ids_tensor);
      PUT_STATE(pin_rtran_live); PUT_STATE(pin_ftran_live); PUT_STATE(pin_net_cap_rise_live); PUT_STATE(pin_net_cap_fall_live);
      PUT_STATE(pin_net_delay_rise_live); PUT_STATE(pin_net_delay_fall_live); PUT_STATE(pin_net_impulse_rise_live); PUT_STATE(pin_net_impulse_fall_live);
      PUT_STATE(pin_rAAT_live_snapshot); PUT_STATE(pin_fAAT_live_snapshot); PUT_STATE(pin_rRAT_live_snapshot); PUT_STATE(pin_fRAT_live_snapshot);
      PUT_STATE(pin_rslack_live_snapshot); PUT_STATE(pin_fslack_live_snapshot); PUT_STATE(pin_slack_live_snapshot);
      PUT_STATE(pin_rAAT); PUT_STATE(pin_fAAT); PUT_STATE(pin_rRAT); PUT_STATE(pin_fRAT); PUT_STATE(pin_rtran); PUT_STATE(pin_ftran);
      PUT_STATE(pin_net_cap_rise); PUT_STATE(pin_net_cap_fall); PUT_STATE(pin_net_delay_rise); PUT_STATE(pin_net_delay_fall);
      PUT_STATE(pin_rslack); PUT_STATE(pin_fslack); PUT_STATE(pin_slack);
      PUT_STATE(cell_arc_rr_delays); PUT_STATE(cell_arc_fr_delays); PUT_STATE(cell_arc_rf_delays); PUT_STATE(cell_arc_ff_delays);
#undef PUT_STATE
      put(prefix + ".state_requires_grad", torch::tensor(flags, torch::kLong));
      put(prefix + ".counters", torch::tensor({timing.timing_forward_count, timing.evaluation_generation, result.total,
                                               int64_t(timing.last_fast_loop_skipped_full_rat)}, torch::kLong));
      put(prefix + ".get_pin_slack", timing.get_pin_slack());
      auto loss = result.wns + result.tns + timing.last_endpoint_slack_tensor.sum() * .01 +
                  (timing.pin_rtran_live.sum() + timing.pin_ftran_live.sum()) * .001;
      auto gradients = torch::autograd::grad({loss}, x, {}, false, false, true);
      for (size_t i = 0; i < gradients.size(); ++i) put(prefix + ".gradient." + std::to_string(i), gradients[i]);
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
  } catch (const std::exception& e) { std::cerr << "eval_timing_propagation: " << e.what() << '\n'; return 1; }
  return 0;
}
