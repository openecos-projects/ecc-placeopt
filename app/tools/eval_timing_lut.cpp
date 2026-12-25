// eval_timing_lut <inputs.pt> <outputs.pt>. Cache flags use the original
// AIMP_USE_LUT_2D_COEFF_CACHE/OP environment contract.

#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: eval_timing_lut <inputs.pt> <outputs.pt>\n";
    return 2;
  }
  try {
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    auto inputs = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(inputs.at("num_threads").toInt());
    std::set<std::string> tags;
    for (const auto& item : inputs) {
      const std::string key = item.key().toStringRef();
      if (key.size() > 7 && key.substr(key.size() - 7) == ".values") tags.insert(key.substr(0, key.size() - 7));
    }
    c10::Dict<std::string, torch::Tensor> output;
    for (const auto& tag : tags) {
      auto values = inputs.at(tag + ".values").toTensor().clone();
      const bool trainable = inputs.contains(tag + ".trainable") && inputs.at(tag + ".trainable").toBool();
      values.requires_grad_(trainable);
      ecc_placeopt::ops::LutsInfo info(values, inputs.at(tag + ".trans_axes").toTensor(),
                                       inputs.at(tag + ".cap_axes").toTensor(), inputs.at(tag + ".dims").toTensor());
      for (const auto& mode : {std::string("off"), std::string("on"), std::string("auto")}) {
        ecc_placeopt::ops::TimingPropagation model;
        model.timing_lut_2d_native_op = mode;
        model.production_fast_loop = mode == "auto";
        auto trans = inputs.at(tag + ".trans").toTensor().clone().requires_grad_(true);
        auto caps = inputs.at(tag + ".caps").toTensor().clone().requires_grad_(true);
        auto index = inputs.at(tag + ".indices").toTensor();
        auto result = model.lut_entry_vectorized(index, trans, caps, index, info);
        auto weights = torch::arange(1, result.numel() + 1, result.options());
        std::vector<torch::Tensor> variables{trans, caps};
        if (trainable) variables.push_back(values);
        std::vector<torch::Tensor> gradients;
        if (result.requires_grad()) gradients = torch::autograd::grad({(result * weights).sum()}, variables, {}, true, false, true);
        const auto prefix = tag + "." + mode;
        output.insert(prefix + ".value", result.detach());
        for (size_t i = 0; i < gradients.size(); ++i) {
          if (gradients[i].defined()) output.insert(prefix + ".gradient." + std::to_string(i), gradients[i]);
        }
      }
      auto put = [&](const char* name, const torch::Tensor& tensor) {
        if (tensor.defined()) output.insert(tag + "." + name, tensor.detach());
      };
      put("trans_dims_actual", info.trans_dims_actual);
      put("cap_dims_actual", info.cap_dims_actual);
      put("valid_arc_mask", info.valid_arc_mask);
      put("is_scalar", info.is_scalar);
      put("is_trans_1d", info.is_trans_1d);
      put("is_cap_1d", info.is_cap_1d);
      put("is_2d", info.is_2d);
      put("coeff_a", info.coeff_a);
      put("coeff_b", info.coeff_b);
      put("coeff_c", info.coeff_c);
      put("coeff_d", info.coeff_d);
      put("coeff_valid", info.coeff_valid);
      put("coeff_table", info.coeff_table);
      output.insert(tag + ".flags", torch::tensor({info.has_2d_coeff_cache, info.has_full_2d_coeff_cache,
                                                     info.use_2d_coeff_cache, info.use_2d_coeff_op}, torch::kBool));
    }
    auto bytes_out = torch::pickle_save(output);
    std::ofstream(argv[2], std::ios::binary).write(bytes_out.data(), bytes_out.size());
  } catch (const std::exception& e) {
    std::cerr << "eval_timing_lut: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
