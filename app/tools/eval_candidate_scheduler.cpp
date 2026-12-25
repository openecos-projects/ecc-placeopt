// eval_candidate_scheduler <round.pt> <prepare.pt> <out.pt> [selection_fraction]
//
// Replays the native P7.4 candidate scheduler against a Python buffering dump.
// The tool compares the transition fields before writing out a compact result;
// a mismatch is a nonzero exit code.

#include <ecc_placeopt/ops/buffer_insertion/candidate_scheduler.h>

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
  auto value = dict.at(key).toTensor();
  return value.detach().cpu().contiguous();
}

void require_equal(const torch::Tensor& actual, const torch::Tensor& expected, const char* name) {
  TORCH_CHECK(actual.sizes() == expected.sizes(), name, " shape mismatch: ", actual.sizes(), " vs ", expected.sizes());
  TORCH_CHECK(actual.scalar_type() == expected.scalar_type(), name, " dtype mismatch");
  TORCH_CHECK(torch::equal(actual, expected), name, " differs");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4 || argc > 5) {
    std::cerr << "usage: eval_candidate_scheduler <round.pt> <prepare.pt> <out.pt> [selection_fraction]\n";
    return 2;
  }
  try {
    const double fraction = argc == 5 ? std::stod(argv[4]) : .001;
    const auto round = load_dict(argv[1]);
    const auto prepare = load_dict(argv[2]);
    auto transition = ecc_placeopt::ops::schedule_typed_candidate_gradient_actions(
        tensor_at(prepare, "candidate_net_index"), tensor_at(prepare, "net_ids"),
        tensor_at(prepare, "candidate_ids"), tensor_at(round, "activation_before"),
        tensor_at(round, "raw_grad"), fraction);
    require_equal(transition.next_activations, tensor_at(round, "next_activations"), "next_activations");
    require_equal(transition.selected_candidate_indices, tensor_at(round, "selected_candidate_indices"),
                  "selected_candidate_indices");
    require_equal(transition.selected_drive_type_ids, tensor_at(round, "selected_drive_type_ids"),
                  "selected_drive_type_ids");
    auto expected_candidate_ids = tensor_at(prepare, "candidate_ids").index_select(
        0, tensor_at(round, "selected_candidate_indices"));
    require_equal(transition.selected_candidate_ids, expected_candidate_ids, "selected_candidate_ids");
    c10::Dict<std::string, torch::Tensor> output;
    output.insert("next_activations", transition.next_activations);
    output.insert("selected_candidate_indices", transition.selected_candidate_indices);
    output.insert("selected_drive_type_ids", transition.selected_drive_type_ids);
    output.insert("selected_net_indices", transition.selected_net_indices);
    output.insert("selected_candidate_ids", transition.selected_candidate_ids);
    output.insert("selected_raw_grads", transition.selected_raw_grads);
    output.insert("selected_predicted_improvements", transition.selected_predicted_improvements);
    auto bytes = torch::pickle_save(c10::IValue(output));
    std::ofstream(argv[3], std::ios::binary).write(bytes.data(), bytes.size());
    std::cout << "candidate scheduler: accepted " << transition.accepted_count()
              << " / prefix " << transition.prefix_size << "\n";
  } catch (const std::exception& error) {
    std::cerr << "eval_candidate_scheduler: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
