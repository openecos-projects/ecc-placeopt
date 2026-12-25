// Replay report inputs captured from Python production timing state. The
// computation uses the native row owners and qualified CSV formatting.
#include <ecc_placeopt/ops/timing_propagation/timing_reports.h>

#include <torch/serialize.h>

#include <cmath>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: eval_pin_timing_reports <inputs.pt> <output-directory>\n"; return 2; }
  try {
    using namespace ecc_placeopt;
    using namespace ecc_placeopt::ops;
    std::ifstream stream(argv[1], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto inputs = torch::pickle_load(bytes).toGenericDict();
    for (const auto& entry : inputs) {
      const std::string label = entry.key().toStringRef();
      const auto input = entry.value().toGenericDict();
      const auto tensor = [&](const char* name) {
        const auto& value = input.at(name);
        return value.isNone() ? torch::Tensor() : value.toTensor();
      };
      std::vector<std::string> names;
      for (const auto& name : input.at("pin_names").toListRef()) names.push_back(name.toStringRef());
      const auto kind = input.at("kind").toStringRef();
      const auto prefix = std::filesystem::path(argv[2]) / label;
      Params::Json rows;
      if (kind == "pin") {
        rows = build_pin_violation_detail_rows(names, {tensor("pin_mask"), tensor("rise_values"),
            tensor("fall_values"), tensor("limits"), tensor("output_pin_mask"),
            input.at("check_type").toStringRef(), input.at("unit").toStringRef()});
        write_pin_violation_detail_csv(prefix.string() + ".csv", rows);
      } else if (kind == "endpoint") {
        rows = build_endpoint_slack_rows(names, {tensor("end_points"),
            {tensor("rise_arrival"), tensor("fall_arrival")}, {tensor("rise_required"), tensor("fall_required")},
            tensor("max_valid"), tensor("max_reason"), input.at("iteration").toInt()});
        write_endpoint_slack_csv(prefix.string() + ".csv", rows);
      } else {
        TORCH_CHECK(false, "unknown report kind: ", kind);
      }
      // JSON has no nonfinite numbers. Preserve them as explicit tokens in
      // the QA row capture; production CSV retains Python's nan/inf spelling.
      for (auto& row : rows) for (auto& value : row.items()) if (value.value().is_number_float()) {
        const auto number = value.value().get<double>();
        if (!std::isfinite(number)) value.value() = std::isnan(number) ? "nan" : number < 0 ? "-inf" : "inf";
      }
      std::ofstream output(prefix.string() + ".json");
      output.exceptions(std::ios::failbit | std::ios::badbit);
      output << rows.dump(2) << '\n';
      std::cout << label << ": " << rows.size() << " rows\n";
    }
  } catch (const std::exception& e) { std::cerr << "eval_pin_timing_reports: " << e.what() << '\n'; return 1; }
  return 0;
}
