// Replay captured path report rows through the production CSV/JSON writer.

#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: write_path_reports <inputs.json> <output-directory>\n"; return 2; }
  try {
    using namespace ecc_placeopt;
    using namespace ecc_placeopt::ops;
    Params::Json inputs; std::ifstream(argv[1]) >> inputs;
    for (const auto& input : inputs) {
      const auto& summary = input.at("summary");
      CriticalPathBatch batch;
      batch.failing_state_count = summary.at("failing_state_count"); batch.selected_state_count = summary.at("selected_state_count");
      batch.valid_path_count = summary.at("valid_path_count"); batch.invalid_path_count = summary.at("invalid_path_count");
      batch.topology_epoch = summary.at("topology_epoch"); batch.extraction_runtime_ms = 0.;
      const std::filesystem::path prefix = std::filesystem::path(argv[2]) / input.at("label").get<std::string>();
      write_critical_path_report(prefix.string() + ".csv", prefix.string() + ".json", batch, input.at("rows"));
    }
  } catch (const std::exception& e) { std::cerr << "write_path_reports: " << e.what() << '\n'; return 1; }
  return 0;
}
