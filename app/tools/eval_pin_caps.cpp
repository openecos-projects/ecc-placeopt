// Native pin metadata, outcaps, fixed-master limits and DRV value/gradient QA.

#include "workspace.h"
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: eval_pin_caps <workspace> <case> <inputs.pt> <outputs.pt>\n";
    return 2;
  }
  try {
    using namespace ecc_placeopt;
    std::ifstream in(argv[3], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(input.at("num_threads").toInt());
    at::globalContext().setDeterministicAlgorithms(input.at("deterministic").toBool(), true);
    auto ws = tools::load_workspace(argv[1], argv[2]);
    auto cfg = ws->cfg;
    cfg.timing.with_sta = false;
    BasicPlace basic(cfg, ws->db);
    PlaceObj model(0., cfg, ws->db, *ws->data, basic.op_collections, cfg.gp.stages.at(0));
    std::set<std::string> tags;
    for (const auto& entry : input) {
      std::string key = entry.key().toStringRef();
      if (key.size() > 8 && key.substr(key.size()-8) == ".offsets") tags.insert(key.substr(0, key.size()-8));
    }
    c10::Dict<std::string, torch::Tensor> out;
    auto put = [&](const std::string& key, const torch::Tensor& value) { if (value.defined()) out.insert(key, value.detach()); };
    for (const auto& tag : tags) {
      auto d = *ws->data;
      auto dtype = input.at(tag + ".outcaps").toTensor().scalar_type();
      d.cast_floating_point_(dtype);
      d.sizing.pin_2_libpin_offset = input.at(tag + ".pin_offsets").toTensor();
      auto offsets = input.at(tag + ".offsets").toTensor();
      if (input.at(tag + ".zero_endpoint_caps").toBool()) {
        auto raw = PlaceObj::pin_caps_from_offsets(offsets, d);
        auto endpoints = d.timing.end_points.to(torch::kLong);
        auto active = raw.inst_pins_mask.index({endpoints});
        auto ids = raw.pin2libpin_flat_ids.index({endpoints.index({active})});
        auto caps = d.sizing.flat_lib_pin_cap.clone();
        caps.index_put_({ids}, 0);
        d.sizing.flat_lib_pin_cap = caps;
      }
      std::vector<torch::Tensor> variables;
      auto track = [&](torch::Tensor& field) {
        field = field.clone().requires_grad_(true);
        variables.push_back(field);
      };
      track(d.sizing.flat_lib_pin_cap);
      track(d.sizing.flat_lib_pin_rcap);
      track(d.sizing.flat_lib_pin_fcap);
      track(d.sizing.flat_lib_pin_slew_limit);
      track(d.sizing.flat_lib_pin_cap_limit);
      d.timing.outcaps = input.at(tag + ".outcaps").toTensor().clone().requires_grad_(true);
      variables.push_back(d.timing.outcaps);
      auto [mask, ids] = PlaceObj::pin_2_libpin_ids(offsets, d);
      put(tag + ".active_mask", mask); put(tag + ".active_ids", ids);
      auto raw = PlaceObj::pin_caps_from_offsets(offsets, d);
      put(tag + ".raw_ids", raw.pin2libpin_flat_ids);
      put(tag + ".raw_caps", torch::stack({raw.pin_cap_base, raw.pin_rcap_base, raw.pin_fcap_base}));
      auto caps = model.pin_caps_op(offsets, d);
      put(tag + ".ids", model.pin2libpin_flat_ids); put(tag + ".inst_mask", model.inst_pins_mask);
      put(tag + ".output_mask", model.output_pin_mask); put(tag + ".caps", torch::stack({caps.begin(), caps.end()}));
      auto slew_limits = d.sizing.flat_lib_pin_slew_limit.index({model.pin2libpin_flat_ids});
      auto cap_limits = d.sizing.flat_lib_pin_cap_limit.index({model.pin2libpin_flat_ids});
      put(tag + ".slew_limits", slew_limits); put(tag + ".cap_limits", cap_limits);
      std::array<torch::Tensor, 4> observed;
      int i = 0;
      for (const std::string name : {"rise_slew", "fall_slew", "rise_cap", "fall_cap"}) {
        observed[i] = input.at(tag + "." + name).toTensor().clone().requires_grad_(true);
        variables.push_back(observed[i++]);
      }
      ops::TimingPropagation timing;
      timing.log_top_violations = timing.log_violation_shape_mismatch = false;
      timing.pin_rtran_live = observed[0]; timing.pin_ftran_live = observed[1];
      timing.pin_net_cap_rise_live = observed[2]; timing.pin_net_cap_fall_live = observed[3];
      auto slew = timing.get_total_slew_violation_tensor(model.inst_pins_mask, slew_limits);
      auto cap = timing.get_total_cap_violation_tensor(model.output_pin_mask, cap_limits);
      put(tag + ".slew_violation", slew); put(tag + ".cap_violation", cap);
      put(tag + ".scalar_slew", torch::tensor(timing.get_total_slew_violation(model.inst_pins_mask, slew_limits), torch::kFloat64));
      put(tag + ".scalar_cap", torch::tensor(timing.get_total_cap_violation(model.output_pin_mask, cap_limits), torch::kFloat64));
      auto weights = torch::arange(1, caps[0].numel()+1, caps[0].options());
      auto loss = (caps[0] * weights).sum();
      auto second = (caps[1] * weights.flip({0})).sum();
      loss = loss + second;
      auto third = (caps[2] * weights.square()).sum();
      loss = loss + third;
      loss = loss + slew;
      loss = loss + cap * .3;
      auto grads = torch::autograd::grad({loss}, variables, {}, false, false, true);
      for (size_t j = 0; j < grads.size(); ++j) put(tag + ".gradient." + std::to_string(j), grads[j]);
    }
    auto saved = torch::pickle_save(out);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
  } catch (const std::exception& e) { std::cerr << "eval_pin_caps: " << e.what() << '\n'; return 1; }
  return 0;
}
