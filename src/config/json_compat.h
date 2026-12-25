#pragma once

/// @file json_compat.h
/// @brief Private JSON boundary coercion helpers for loading external DreamPlace
/// JSON configurations. Strictly restricted to the config ingestion layer;
/// never include from placement/timing/routing/discrete business modules.

#include <nlohmann/json.hpp>

#include <optional>
#include <string>

namespace ecc_placeopt::config::json_compat {

using Json = nlohmann::ordered_json;

bool truthy(const Json& value);
std::optional<double> to_float(const Json& value);
std::string to_str(const Json& value);
std::string strip_lower(const std::string& value);
std::string strip(const std::string& value);
bool equal(const Json& left, const Json& right);
std::string repr(const Json& value);

}  // namespace ecc_placeopt::config::json_compat
