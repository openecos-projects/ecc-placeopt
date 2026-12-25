#pragma once

/// @file params.h
/// @brief C++ counterpart of dreamplace/Params.py.
///
/// Python's Params is an open attribute bag: any JSON key becomes an
/// attribute, code tests presence with hasattr/getattr, and flow resolution
/// records state in private ``_<name>`` attributes such as
/// ``_<key>_explicit``. Params keeps that model so the flow-default logic can
/// be ported line by line: every attribute, public or private, lives in one
/// JSON object with Python dict insertion order. Private attributes are the
/// keys that start with an underscore; toJson() drops them as Python does.

#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>

namespace ecc_placeopt {

class Params {
 public:
  using Json = nlohmann::ordered_json;

  Params() : values_(Json::object()) {}

  /// Params.fromJson: copy every key, then apply the L-shape preset and the
  /// value normalizations, as Python does.
  void fromJson(const Json& data);

  /// Copy keys without the Params.fromJson preset/normalization, as the
  /// SimpleNamespace(**config) used by resolve_flow_config does.
  void assign(const Json& data);

  /// Params.toJson: public attributes, minus legacy timing-window aliases,
  /// after canonicalizing those aliases (normalize_timing_opt_params).
  Json toJson();

  /// hasattr / getattr(params, name, fallback) / setattr / delattr
  bool has(const std::string& name) const { return values_.contains(name); }
  Json get(const std::string& name, const Json& fallback = nullptr) const;
  void set(const std::string& name, Json value) { values_[name] = std::move(value); }
  void erase(const std::string& name) { values_.erase(name); }

  /// bool(getattr(params, name, fallback))
  bool enabled(const std::string& name, bool fallback = false) const;

  /// Private attribute ``_<name>``: bool(getattr(params, "_<name>", fallback)).
  bool flag(const std::string& name, bool fallback = false) const { return enabled("_" + name, fallback); }
  void setFlag(const std::string& name, bool value = true) { set("_" + name, value); }
  void clearFlag(const std::string& name) { erase("_" + name); }
  bool hasFlag(const std::string& name) const { return has("_" + name); }
  bool isExplicit(const std::string& name) const { return flag(name + "_explicit"); }
  void markExplicit(const std::string& name) { setFlag(name + "_explicit"); }

  /// vars(params): every attribute including private ones.
  const Json& values() const { return values_; }

 private:
  void applyLShapeRoutabilityPreset();
  void normalizeParams();

  Json values_;
};

/// Python truthiness of a JSON value (None, 0, 0.0, "", [] and {} are false).
bool truthy(const Params::Json& value);

/// params.json defaults (``{key: value.get("default")}``) as placer_cli loads them.
Params::Json schemaDefaults(const std::filesystem::path& schema);

}  // namespace ecc_placeopt
