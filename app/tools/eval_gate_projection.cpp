// eval_gate_projection <data_collections.pt> <outputs.pt>
//
// Replays the native gate-projection candidate/resolver owner on a Python
// data_collections dump.  The output is a tensor dictionary so the reference
// Python provider and the native owner can be compared field by field without
// starting a full placement flow.

#include <ecc_placeopt/ops/gate_projection/gate_projection.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <vector>

namespace {

c10::impl::GenericDict load_dict(const char* path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error(std::string("cannot open ") + path);
  std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
  return torch::pickle_load(bytes).toGenericDict();
}

torch::Tensor tensor_at(const c10::impl::GenericDict& dict, const char* key) {
  return dict.at(key).toTensor().detach().cpu().contiguous();
}

void insert(c10::Dict<std::string, torch::Tensor>& output, const std::string& key,
            const torch::Tensor& value) {
  TORCH_CHECK(value.defined(), "gate projection output is undefined: ", key);
  output.insert(key, value.detach().cpu().contiguous());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: eval_gate_projection <data_collections.pt> <outputs.pt>\n";
    return 2;
  }
  try {
    using namespace ecc_placeopt::ops;
    const auto input = load_dict(argv[1]);
    GateProjectionData data;
    data.inst_main_id = tensor_at(input, "inst_main_id");
    data.inst_cell_id = tensor_at(input, "inst_cell_id");
    data.inst_libcell_offset = tensor_at(input, "inst_libcell_offset");
    data.inst_is_sizeable = tensor_at(input, "inst_is_sizeable");
    data.inst_size_lower = tensor_at(input, "inst_size_lower");
    data.inst_size_upper = tensor_at(input, "inst_size_upper");
    data.inst_vt_mask = tensor_at(input, "inst_vt_mask");
    data.main_id_2_cell_id_start = tensor_at(input, "main_id_2_cell_id_start");
    data.flat_libcell_info = tensor_at(input, "flat_libcell_info");
    data.flat_libcell_leakage = tensor_at(input, "flat_libcell_leakage");

    auto size_var = tensor_at(input, "real_size");
    auto vt_logits = tensor_at(input, "vt_logits");
    auto vt_var = torch::softmax(
        vt_logits.masked_fill(~data.inst_vt_mask.to(torch::kBool), -1e9), 1);
    if (input.contains("inst_vt_init")) {
      auto sizeable = data.inst_is_sizeable.to(torch::kBool);
      vt_var = torch::where(sizeable.unsqueeze(1), vt_var,
                            tensor_at(input, "inst_vt_init"));
    }

    const auto candidates = enumerate_gate_projection_candidates(data);
    const auto result = project_gate_projection(data, size_var, vt_var, {}, "nearest_size_round");
    c10::Dict<std::string, torch::Tensor> output;
    insert(output, "inst_ids", candidates.inst_ids);
    insert(output, "main_ids", candidates.main_ids);
    insert(output, "current_cell_ids", candidates.current_cell_ids);
    insert(output, "current_offsets", candidates.current_offsets);
    insert(output, "candidate_cell_ids", candidates.candidate_cell_ids);
    insert(output, "candidate_libcell_offsets", candidates.candidate_libcell_offsets);
    insert(output, "candidate_name_ids", candidates.candidate_name_ids);
    insert(output, "candidate_sizes", candidates.candidate_sizes);
    insert(output, "candidate_vts", candidates.candidate_vts);
    insert(output, "candidate_leakages", candidates.candidate_leakages);
    insert(output, "candidate_mask", candidates.candidate_mask);
    insert(output, "candidate_legal_mask", candidates.candidate_legal_mask);
    insert(output, "current_leakage", result.current_leakage);
    insert(output, "continuous_sizes", result.continuous_sizes);
    insert(output, "continuous_vt_expectation", result.continuous_vt_expectation);
    insert(output, "projected_cell_ids", result.projected_cell_ids);
    insert(output, "projected_offsets", result.projected_offsets);
    insert(output, "projected_sizes", result.projected_sizes);
    insert(output, "projected_vts", result.projected_vts);
    insert(output, "projected_leakages", result.projected_leakages);
    insert(output, "leakage_delta", result.leakage_delta);
    insert(output, "has_legal_candidate", result.has_legal_candidate);
    insert(output, "selected_candidate_index", result.selected_candidate_index);
    insert(output, "projection_cost", result.projection_cost);
    const auto bytes = torch::pickle_save(output);
    std::ofstream(argv[2], std::ios::binary).write(bytes.data(), bytes.size());
    std::cout << "gate projection: " << candidates.inst_ids.numel()
              << " instances, width " << candidates.candidate_cell_ids.size(1) << "\n";
  } catch (const std::exception& error) {
    std::cerr << "eval_gate_projection: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
