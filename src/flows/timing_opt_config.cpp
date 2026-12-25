// Port of dreamplace/flows/timing_opt_config.py.

#include <ecc_placeopt/flows/timing_opt_config.h>

#include "../config/json_compat.h"

#include <array>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace ecc_placeopt {

using Json = Params::Json;

namespace {

// TIMING_OPT_COEFFICIENT_FIELDS keys, then diff_opt_spec.HOLD_COEFFICIENT_NAMES
const std::array<const char*, 4> kCoefficientFields = {"wns", "tns", "slew", "cap"};
const std::array<const char*, 2> kHoldCoefficientNames = {"hold_wns", "hold_tns"};

const std::array<std::pair<const char*, const char*>, 5> kAliases = {{
    {"timing_opt_enabled", "inflation_s5b1_enabled"},
    {"timing_opt_buffering_enabled", "inflation_s5b1_buffering_enabled"},
    {"timing_opt_max_windows", "inflation_s5b1_max_windows"},
    {"timing_opt_overflow_milestones", "inflation_s5b1_overflow_milestones"},
    {"timing_opt_sizing_rounds", "inflation_sizing_rounds"},
}};

Json canonicalDefault(const std::string& name) {
  if (name == "timing_opt_max_windows") return 5;
  if (name == "timing_opt_overflow_milestones") return Json::array();
  if (name == "timing_opt_sizing_rounds") return 10;
  return 0;  // timing_opt_enabled, timing_opt_buffering_enabled
}

}  // namespace

Json normalize_timing_opt_coefficients(const Json& policy) {
  if (!policy.is_object()) {
    throw std::invalid_argument("timing_opt_coefficients must be an object");
  }
  const Json mode = policy.contains("mode") ? policy["mode"] : Json(nullptr);
  if (mode != "inherit" && mode != "fixed") {
    throw std::invalid_argument("timing_opt_coefficients.mode must be inherit or fixed");
  }
  std::set<std::string> required = {"mode"};
  required.insert(kCoefficientFields.begin(), kCoefficientFields.end());
  std::set<std::string> fields = required;
  fields.insert(kHoldCoefficientNames.begin(), kHoldCoefficientNames.end());
  bool unknown = false;
  for (auto it = policy.begin(); it != policy.end(); ++it) {
    unknown |= fields.count(it.key()) == 0;
  }
  bool missing = false;
  for (const auto& name : required) {
    missing |= !policy.contains(name);
  }
  if (unknown || (mode == "fixed" && missing)) {
    throw std::invalid_argument(
        "timing_opt_coefficients allows mode, wns, tns, slew, cap, hold_wns and hold_tns; "
        "fixed mode requires mode, wns, tns, slew and cap");
  }
  Json normalized = Json::object();
  normalized["mode"] = mode;
  auto add = [&](const char* name) {
    if (!policy.contains(name)) {
      return;
    }
    const Json& value = policy[name];
    if (value.is_boolean() || !value.is_number() || !std::isfinite(value.get<double>()) || value.get<double>() < 0) {
      throw std::invalid_argument(std::string("timing_opt_coefficients.") + name + " must be finite and nonnegative");
    }
    normalized[name] = value.get<double>();
  };
  for (const char* name : kCoefficientFields) add(name);
  for (const char* name : kHoldCoefficientNames) add(name);
  return normalized;
}

Params& normalize_timing_opt_params(Params& params) {
  for (const auto& [canonical, legacy] : kAliases) {
    const bool has_canonical = params.has(canonical);
    const bool has_legacy = params.has(legacy);
    const bool canonical_explicit = params.isExplicit(canonical);
    const bool legacy_explicit = params.isExplicit(legacy);
    const Json fallback = canonicalDefault(canonical);

    Json value;
    if (has_canonical && has_legacy) {
      value = params.get(canonical);
      const Json legacy_value = params.get(legacy);
      if (!config::json_compat::equal(value, legacy_value)) {
        if (legacy_explicit && !canonical_explicit) {
          value = legacy_value;
        } else if (canonical_explicit && !legacy_explicit) {
          // keep canonical
        } else if (!canonical_explicit && !legacy_explicit && config::json_compat::equal(value, fallback)) {
          value = legacy_value;
        } else {
          throw std::invalid_argument(std::string("conflicting timing optimization parameters: ") + canonical + "="
                                      + config::json_compat::repr(value) + " and " + legacy + "="
                                      + config::json_compat::repr(legacy_value));
        }
      }
    } else if (has_legacy) {
      value = params.get(legacy);
    } else if (has_canonical) {
      value = params.get(canonical);
    } else {
      value = fallback;
    }

    params.set(canonical, value);
    if (legacy_explicit) {
      params.markExplicit(canonical);
    }
    if (has_legacy) {
      params.erase(legacy);
    }
    params.clearFlag(std::string(legacy) + "_explicit");
  }
  const Json default_coefficients = {{"mode", "fixed"}, {"wns", 500.0}, {"tns", 5.0}, {"cap", 1.0}, {"slew", 1.0}};
  params.set("timing_opt_coefficients",
             normalize_timing_opt_coefficients(params.get("timing_opt_coefficients", default_coefficients)));
  return params;
}

bool is_legacy_timing_opt_name(const std::string& name) {
  for (const auto& alias : kAliases) {
    if (name == alias.second) {
      return true;
    }
  }
  return false;
}

}  // namespace ecc_placeopt
