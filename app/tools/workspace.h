#pragma once

// Native setup of an ECC placement workspace, shared by the baseline
// comparison tools: Params resolution as ECC's DreamplaceModule._build_params
// does it (placement mode), design load through ECC-Tools, MacroPlaceDB
// init_db, the GP-entry position and PlaceDataCollection.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/params.h>

#include "PlaceDB.h"
#include "PlaceDBTiming.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace ecc_placeopt::tools {

struct Workspace {
  Params params;
  PlaceOptConfig cfg;
  python_interface::PlaceDB raw;  ///< MacroPlaceDB keeps a pointer to it
  std::optional<python_interface::PlaceDBTiming> raw_timing;
  MacroPlaceDB db;
  std::unique_ptr<BasicPlaceInit> init;
  std::unique_ptr<PlaceDataCollection> data;
  std::vector<torch::Tensor> size_params, vt_params;

  /// Releases the ECC design.
  ~Workspace();
};

/// Loads <workspace> for <base_design_name>. With_gp_entry builds
/// BasicPlaceInit and PlaceDataCollection as well. Throws on load failure.
std::unique_ptr<Workspace> load_workspace(const std::filesystem::path& workspace, const std::string& base_design_name,
                                          bool with_gp_entry = true,
                                          const std::filesystem::path& config = "config/dreamplace_ecc.json");

}  // namespace ecc_placeopt::tools
