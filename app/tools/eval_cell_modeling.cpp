// Evaluate raw native autograd contracts from saved Python wrapper inputs.
#include <ecc_placeopt/ops/cell_modeling/cell_modeling_op.h>
#include <ecc_placeopt/ops/size_interpolated_pin/size_interpolated_pin.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: eval_cell_modeling <inputs.pt> <outputs.pt>\n"; return 2; }
  try {
    using namespace ecc_placeopt;
    std::ifstream stream(argv[1], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(input.at("num_threads").toInt());
    c10::Dict<std::string, torch::Tensor> output;
    Params::Json metadata = Params::Json::object();
    std::set<std::string> tags;
    for (const auto& entry : input) {
      std::string key = entry.key().toStringRef();
      if (key.size() > 5 && key.substr(key.size()-5) == ".kind") tags.insert(key.substr(0, key.size()-5));
    }
    for (const auto& tag : tags) {
      const auto kind = input.at(tag + ".kind").toInt();
      const int64_t count = kind == 2 ? 11 : 7;
      auto flags = input.at(tag + ".requires").toTensor();
      std::vector<torch::Tensor> values, requested;
      std::vector<int64_t> requested_indices;
      for (int64_t i = 0; i < count; ++i) {
        auto value = input.at(tag + "." + std::to_string(i)).toTensor().detach();
        if (flags[i].item<bool>()) { value.requires_grad_(true); requested.push_back(value); requested_indices.push_back(i); }
        values.push_back(value);
      }
      ops::reset_piecewise_size_backend_profile();
      torch::Tensor result;
      auto& v = values;
      if (kind == 1) result = ops::poly12_forward(v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
      else if (kind == 2) result = ops::piecewise_size_forward(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], input.at(tag + ".mode").toStringRef());
      else result = ops::size_interpolated_pin(v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
      output.insert(tag + ".value", result.detach().clone());
      std::vector<bool> defined(count, false);
      if (!requested.empty()) {
        auto gradients = torch::autograd::grad({result}, requested, {input.at(tag + ".grad_output").toTensor()}, false, false, true);
        for (size_t i = 0; i < gradients.size(); ++i) {
          const auto index = requested_indices[i]; defined[index] = gradients[i].defined();
          if (defined[index]) output.insert(tag + ".gradient." + std::to_string(index), gradients[i].detach().clone());
        }
      }
      metadata[tag] = {{"defined_gradients", defined}, {"output_requires_grad", result.requires_grad()}};
      if (kind == 2) metadata[tag]["backend_profile"] = ops::get_piecewise_size_backend_profile();
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[2], std::ios::binary).write(saved.data(), saved.size());
    std::ofstream(std::string(argv[2]) + ".json") << metadata.dump(2) << '\n';
  } catch (const std::exception& error) { std::cerr << "eval_cell_modeling: " << error.what() << '\n'; return 1; }
  return 0;
}
