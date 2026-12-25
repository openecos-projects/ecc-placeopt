#include "workspace.h"

#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/flows/flow_config.h>
#include <ecc_placeopt/placer.h>

#include "PlaceoptSession.h"

#include <fstream>
#include <stdexcept>

namespace ecc_placeopt::tools {

namespace fs = std::filesystem;

Workspace::~Workspace() { ecc_placeopt_native::resetData(); }

std::unique_ptr<Workspace> load_workspace(const fs::path& workspace, const std::string& base_design_name,
                                          bool with_gp_entry, const fs::path& config_file) {
  auto ws = std::make_unique<Workspace>();
  // DreamplaceModule._build_params (placement mode): the workspace config,
  // fromJson, every key explicit, apply_flow_defaults, then the paths ECC sets.
  std::ifstream config_stream(config_file.is_absolute() ? config_file : workspace / config_file);
  if (!config_stream) throw std::runtime_error("cannot read " + (workspace / config_file).string());
  Params::Json config = Params::Json::parse(config_stream);
  if (config.contains("cell_model_schema") && config["cell_model_schema"].is_null()) config.erase("cell_model_schema");
  Params& params = ws->params;
  params.fromJson(config);
  for (auto it = config.begin(); it != config.end(); ++it) params.markExplicit(it.key());
  flows::apply_flow_defaults(params);
  fs::path def_input;
  for (const auto& entry : fs::directory_iterator(workspace / "origin")) {
    if (entry.path().filename().string().find(".def") != std::string::npos) def_input = entry.path();
  }
  // A later step (diff_sizing) reads the previous step's output DEF; the
  // dumped params record which one ECC passed.
  if (std::ifstream dumped{workspace / "../../dump/params.json"}) {
    const auto recorded = Params::Json::parse(dumped).value("def_input", std::string());
    if (!recorded.empty() && fs::exists(recorded)) def_input = recorded;
  }
  params.set("def_input", def_input.string());
  params.set("base_design_name", base_design_name);
  params.set("macro_only", 0);
  // DreamplaceModule._ecc_design_inputs for timing-active placement; the
  // workspace's dumped params.json records the values ECC computed.
  if (params.enabled("with_sta")) {
    std::ifstream dumped(workspace / "../../dump/params.json");
    if (!dumped) throw std::runtime_error("with_sta workspaces need the baseline dump/params.json for design_inputs");
    auto inputs = Params::Json::parse(dumped).at("design_inputs");
    // STA writes its log to work_dir; keep the baseline directory untouched.
    inputs["work_dir"] = (fs::temp_directory_path() / "ecc-placeopt-native-sta").string();
    params.set("design_inputs", inputs);
  }

  const fs::path db_config_path = workspace / "config/db_ecc.json";
  std::ifstream db_stream(db_config_path);
  auto db_config = Params::Json::parse(db_stream);
  std::vector<fs::path> lefs;
  for (const auto& lef : db_config["INPUT"]["lef_paths"]) lefs.emplace_back(lef.get<std::string>());
  if (!ecc_placeopt_native::initConfig({db_config_path, "", ""})
      || !ecc_placeopt_native::initTechLef(db_config["INPUT"]["tech_lef_path"].get<std::string>())
      || !ecc_placeopt_native::initLef(lefs) || !ecc_placeopt_native::readDef(def_input)) {
    throw std::runtime_error("failed to load design from " + workspace.string());
  }
  refresh_runtime_env();
  ws->cfg = parse_placeopt_config(params);
  read_rawdb(ws->cfg, ws->raw, ws->raw_timing);
  ws->db.init_db(ws->cfg, ws->raw, ws->raw_timing ? &*ws->raw_timing : nullptr);
  if (!with_gp_entry) return ws;
  ws->init = std::make_unique<BasicPlaceInit>(ws->cfg, ws->db);
  ws->data = std::make_unique<PlaceDataCollection>(ws->init->init_pos, ws->cfg, ws->db, torch::kCPU);
  init_sizing_parameters(ws->cfg, ws->db, *ws->data, ws->size_params, ws->vt_params);
  return ws;
}

}  // namespace ecc_placeopt::tools
