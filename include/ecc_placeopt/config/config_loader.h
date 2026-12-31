#pragma once

/// @file config_loader.h
/// @brief Single JSON-boundary parser producing immutable strongly-typed PlaceOptConfig.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/params.h>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt {

struct CliConfigLoadRequest {
  std::string mode;
  std::filesystem::path config_path;
  std::filesystem::path def_input;
  std::string design_name;
  std::string result_dir;
  std::optional<std::string> spef_override;
  std::optional<std::string> timing_rc_mode_override;
  std::optional<std::string> flow_kind_override;
  std::vector<std::string> set_overrides;
  bool clock_policy_none = false;
};

/// Convert an already-resolved Params bag into a strongly-typed PlaceOptConfig.
PlaceOptConfig parse_placeopt_config(const Params& params);

/// Parse a raw JSON object (applying Params.fromJson normalization, optional
/// flow default resolution, and typed conversion) into PlaceOptConfig.
PlaceOptConfig parse_placeopt_config_json(const Params::Json& config, bool apply_defaults = false);

/// Full CLI configuration pipeline: read JSON file, apply mode presets, `--set`
/// overrides, canonical flow defaults, and validate into PlaceOptConfig.
PlaceOptConfig load_cli_placeopt_config(const CliConfigLoadRequest& request);

/// Validate native sizing execution constraints on a typed config.
void validate_native_sizing_execution(const PlaceOptConfig& cfg);

}  // namespace ecc_placeopt
