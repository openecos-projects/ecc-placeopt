// resolve_params <config.json> <out.json>
//
// Same steps as ECC's DreamplaceModule._build_params up to apply_flow_defaults:
// Params().fromJson(config), mark every config key explicit, apply_flow_defaults.
// Writes vars(params) (private attributes included) for parity checks.

#include <ecc_placeopt/flows/flow_config.h>
#include <ecc_placeopt/params.h>

#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: resolve_params <config.json> <out.json>\n";
    return 2;
  }
  std::ifstream in(argv[1]);
  auto config = ecc_placeopt::Params::Json::parse(in);
  if (config.contains("cell_model_schema") && config["cell_model_schema"].is_null()) {
    config.erase("cell_model_schema");
  }
  nlohmann::ordered_json out;
  try {
    ecc_placeopt::Params params;
    params.fromJson(config);
    for (auto it = config.begin(); it != config.end(); ++it) params.markExplicit(it.key());
    out["flow_kind"] = ecc_placeopt::flows::flowKindValue(ecc_placeopt::flows::apply_flow_defaults(params));
    out["values"] = params.values();
  } catch (const std::exception& error) {
    out["error"] = error.what();
  }
  std::ofstream(argv[2]) << out.dump() << "\n";
  return 0;
}
