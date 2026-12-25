// Port of dreamplace/Params.py (fromJson, toJson, apply_l_shape_routability_preset
// and the normalize_* methods). Error messages match the Python ValueErrors.

#include <ecc_placeopt/params.h>
#include <ecc_placeopt/flows/timing_opt_config.h>

#include "config/json_compat.h"

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace ecc_placeopt {

namespace jc = config::json_compat;
using jc::to_float;
using Json = Params::Json;

Json Params::get(const std::string& name, const Json& fallback) const {
  auto it = values_.find(name);
  return it == values_.end() ? fallback : *it;
}

bool Params::enabled(const std::string& name, bool fallback) const {
  auto it = values_.find(name);
  return it == values_.end() ? fallback : truthy(*it);
}

bool truthy(const Json& value) { return jc::truthy(value); }

void Params::assign(const Json& data) {
  for (auto it = data.begin(); it != data.end(); ++it) {
    values_[it.key()] = it.value();
  }
}

void Params::fromJson(const Json& data) {
  assign(data);
  applyLShapeRoutabilityPreset();
  normalizeParams();
}

Json Params::toJson() {
  normalize_timing_opt_params(*this);
  Json data = Json::object();
  for (auto it = values_.begin(); it != values_.end(); ++it) {
    if (it.key() != "params_dict" && it.key().rfind('_', 0) != 0 && !is_legacy_timing_opt_name(it.key())) {
      data[it.key()] = it.value();
    }
  }
  return data;
}

namespace {

// Params._is_enabled: strings are false only for "", "0", "false", "no", "off".
bool is_enabled(const Json& value) {
  if (value.is_string()) {
    std::string v = jc::strip_lower(value.get<std::string>());
    return !(v.empty() || v == "0" || v == "false" || v == "no" || v == "off");
  }
  return jc::truthy(value);
}

/// float(value), or throw ValueError(message) for non-numeric input.
double numeric(const Json& value, const std::string& message) {
  auto parsed = to_float(value);
  if (!parsed) {
    throw std::invalid_argument(message);
  }
  return *parsed;
}

/// int(float(value)) for integral values; message on bool, non-numeric,
/// non-finite, non-integral or below minimum.
int64_t integral(const Json& value, const std::string& message, double minimum, bool strict_minimum) {
  if (value.is_boolean()) {
    throw std::invalid_argument(message);
  }
  auto parsed = to_float(value);
  if (!parsed || !std::isfinite(*parsed) || std::floor(*parsed) != *parsed
      || (strict_minimum ? *parsed <= minimum : *parsed < minimum)) {
    throw std::invalid_argument(message);
  }
  return static_cast<int64_t>(*parsed);
}

}  // namespace

void Params::applyLShapeRoutabilityPreset() {
  if (!is_enabled(get("l_shape_routability_flag", false))) {
    return;
  }
  const Json defaults = {
      {"l_direction_use_gpugr", 1},
      {"l_shape_use_ggr_topology", 1},
      {"l_shape_capacity_al_enable", static_cast<int>(is_enabled(get("l_shape_use_ggr_topology", 1)))},
      {"soft_l_assignment", 0},
      {"l_shape_grad_target_ratio", 0.1},
      {"l_shape_grad_target_ratio_max", 0.1},
      {"l_shape_overflow_threshold", 0.3},
      {"l_shape_update_interval", 30},
      {"l_shape_keep_during_inflation", 1},
      {"l_shape_plot_flag", 0},
  };
  for (auto it = defaults.begin(); it != defaults.end(); ++it) {
    if (!has(it.key())) {
      set(it.key(), it.value());
    }
  }
}

void Params::normalizeParams() {
  // normalize_removed_l_shape_weight_schedule
  if (is_enabled(get("l_shape_use_xplace_weight_schedule", 0))) {
    throw std::invalid_argument(
        "l_shape_use_xplace_weight_schedule has been removed; the adaptive target-ratio controller is always used");
  }
  for (const char* key : {"l_shape_use_xplace_weight_schedule", "l_shape_num_route_iter", "l_shape_weight_schedule_r",
                          "l_shape_weight_schedule_half_iter"}) {
    erase(key);
  }

  // normalize_iopin_density_weight / normalize_m2_pg_rail_density_weight
  for (auto [name, fallback] : {std::pair{"iopin_density_weight", 3.0}, std::pair{"m2_pg_rail_density_weight", 1.0}}) {
    double value = numeric(get(name, fallback), std::string(name) + " must be numeric");
    if (!std::isfinite(value)) {
      throw std::invalid_argument(std::string(name) + " must be finite");
    }
    if (value < 0) {
      throw std::invalid_argument(std::string(name) + " must be non-negative");
    }
    set(name, value);
  }

  // normalize_m2_pg_rail_legalization_mode
  {
    const Json raw = get("m2_pg_rail_legalization_mode", "soft");
    const char* message = "m2_pg_rail_legalization_mode must be 'soft', 'hybrid_hard', or 'subset_hard'";
    if (!raw.is_string()) {
      throw std::invalid_argument(message);
    }
    std::string value = jc::strip_lower(raw.get<std::string>());
    if (value != "soft" && value != "hybrid_hard" && value != "subset_hard") {
      throw std::invalid_argument(message);
    }
    set("m2_pg_rail_legalization_mode", value);
  }

  // normalize_m2_pg_rail_legalization_rail_range
  {
    auto index = [&](const char* name, int64_t fallback, bool allow_zero) {
      std::string message = std::string(name) + (allow_zero ? " must be a non-negative integer" : " must be a positive integer");
      const Json raw = get(name, fallback);
      if (raw.is_boolean() || !to_float(raw)) {
        throw std::invalid_argument(std::string(name) + " must be an integer");
      }
      return integral(raw, message, allow_zero ? 0 : 1, false);
    };
    int64_t start = index("m2_pg_rail_legalization_hard_rail_start", 1, false);
    int64_t end = index("m2_pg_rail_legalization_hard_rail_end", 0, true);
    if (get("m2_pg_rail_legalization_mode") == "subset_hard" && end < start) {
      throw std::invalid_argument(
          "m2_pg_rail_legalization_hard_rail_end must be greater than or equal to "
          "m2_pg_rail_legalization_hard_rail_start in subset_hard mode");
    }
    set("m2_pg_rail_legalization_hard_rail_start", start);
    set("m2_pg_rail_legalization_hard_rail_end", end);
  }

  // normalize_m2_pg_rail_legalization_displacement_weight
  {
    const char* name = "m2_pg_rail_legalization_displacement_weight";
    double value = numeric(get(name, 0.01), std::string(name) + " must be numeric");
    if (!std::isfinite(value) || value < 0) {
      throw std::invalid_argument(std::string(name) + " must be finite and non-negative");
    }
    set(name, value);
  }

  // normalize_m2_pa_refine_limits
  {
    const char* neighbors_message = "m2_pa_refine_max_neighbors must be a positive integer";
    set("m2_pa_refine_max_neighbors", integral(get("m2_pa_refine_max_neighbors", 5), neighbors_message, 0, true));
    const char* name = "m2_pa_refine_max_displacement_sites";
    double displacement = numeric(get(name, 50), std::string(name) + " must be numeric");
    if (!std::isfinite(displacement) || displacement < 0) {
      throw std::invalid_argument(std::string(name) + " must be finite and non-negative");
    }
    set(name, displacement);
  }

  // normalize_post_legalization_adaptive_padding
  for (auto [name, fallback] : {std::pair{"post_legalization_adaptive_padding_flag", 0},
                                std::pair{"post_legalization_padding_skip_m1_route", 1},
                                std::pair{"post_legalization_padding_save_artifacts", 0}}) {
    set(name, static_cast<int>(is_enabled(get(name, fallback))));
  }
  for (auto [name, fallback] : {std::pair{"post_legalization_padding_hot_cell_ratio", 0.2},
                                std::pair{"post_legalization_padding_row_free_ratio", 0.5}}) {
    double value = numeric(get(name, fallback), std::string(name) + " must be numeric");
    if (!std::isfinite(value) || value < 0 || value > 1) {
      throw std::invalid_argument(std::string(name) + " must be finite and in [0, 1]");
    }
    set(name, value);
  }
  {
    const char* name = "post_legalization_padding_overflow_bin_ratio";
    double ratio = numeric(get(name, 0.2), std::string(name) + " must be numeric");
    if (!std::isfinite(ratio) || !(0 < ratio && ratio <= 1)) {
      throw std::invalid_argument(std::string(name) + " must be in (0, 1]");
    }
    set(name, ratio);
  }
  for (auto [name, fallback] : {std::pair{"post_legalization_padding_max_sites", 1},
                                std::pair{"post_legalization_padding_max_retries", 4},
                                std::pair{"post_legalization_padding_rrr_iters", 0},
                                std::pair{"post_legalization_padding_rounds", 1}}) {
    set(name, integral(get(name, fallback), std::string(name) + " must be a non-negative integer", 0, false));
  }
  {
    const char* name = "post_legalization_padding_smooth_kernel";
    std::string message = std::string(name) + " must be a positive odd integer";
    int64_t kernel = integral(get(name, 3), message, 0, true);
    if (kernel % 2 == 0) {
      throw std::invalid_argument(message);
    }
    set(name, kernel);
  }

  // normalize_legalize_before_each_inflation
  set("legalize_before_each_inflation_flag", static_cast<int>(is_enabled(get("legalize_before_each_inflation_flag", 0))));

  // normalize_inflation_area_budget_ratio
  {
    const char* name = "inflation_area_budget_ratio";
    double value = numeric(get(name, 0.1), std::string(name) + " must be numeric");
    if (!std::isfinite(value) || value < 0) {
      throw std::invalid_argument(std::string(name) + " must be finite and non-negative");
    }
    set(name, value);
  }

  // normalize_inflation_density_weight_scale
  {
    const char* name = "inflation_density_weight_scale";
    double value = numeric(get(name, 0.1), std::string(name) + " must be numeric");
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::invalid_argument(std::string(name) + " must be positive and finite");
    }
    set(name, value);
  }

  // normalize_inflation_filler_consumption_mode / normalize_gpugr_area_adjust_congestion_mode
  auto choice = [&](const char* name, const char* fallback, std::initializer_list<const char*> allowed, const char* listing) {
    const Json raw = get(name, fallback);
    if (!raw.is_string()) {
      throw std::invalid_argument(std::string(name) + " must be a string");
    }
    std::string value = jc::strip_lower(raw.get<std::string>());
    for (const char* option : allowed) {
      if (value == option) {
        set(name, value);
        return;
      }
    }
    throw std::invalid_argument(std::string(name) + " must be one of: " + listing);
  };
  choice("inflation_filler_consumption_mode", "filler_first", {"filler_first", "proportional", "capacity_only"},
         "filler_first, proportional, capacity_only");
  choice("gpugr_area_adjust_congestion_mode", "max_hv", {"union", "max_hv", "max_hv_effective"},
         "union, max_hv, max_hv_effective");

  // normalize_l_shape_update_interval
  if (has("l_shape_update_interval")) {
    set("l_shape_update_interval",
        integral(get("l_shape_update_interval"), "l_shape_update_interval must be a positive integer", 0, true));
  }

  // normalize_cell_padding_params
  if (!has("cell_padding_x")) {
    set("cell_padding_x", 0);
  }
  if (has("cell_padding_sites")) {
    set("cell_padding_sites",
        integral(get("cell_padding_sites"), "cell_padding_sites must be a non-negative integer", 0, false));
  }
  for (const char* flag_name : {"single_side_cell_padding_flag", "detailed_place_with_padding_flag"}) {
    if (!has(flag_name)) continue;
    const Json raw = get(flag_name);
    if (raw.is_boolean()) {
      set(flag_name, static_cast<int>(raw.get<bool>()));
    } else if (raw.is_string()) {
      const std::string norm = jc::strip_lower(raw.get<std::string>());
      if (norm == "1" || norm == "true" || norm == "yes" || norm == "on") {
        set(flag_name, 1);
      } else if (norm == "0" || norm == "false" || norm == "no" || norm == "off") {
        set(flag_name, 0);
      } else {
        throw std::invalid_argument(std::string(flag_name) + " must be 0 or 1");
      }
    } else if (raw.is_number_integer() && (raw.get<int64_t>() == 0 || raw.get<int64_t>() == 1)) {
      set(flag_name, static_cast<int>(raw.get<int64_t>()));
    } else {
      throw std::invalid_argument(std::string(flag_name) + " must be 0 or 1");
    }
  }
}

Json schemaDefaults(const std::filesystem::path& schema) {
  std::ifstream stream(schema);
  if (!stream) {
    throw std::runtime_error("cannot read " + schema.string());
  }
  Json data = Json::parse(stream);
  Json defaults = Json::object();
  for (auto it = data.begin(); it != data.end(); ++it) {
    defaults[it.key()] = it.value().contains("default") ? it.value()["default"] : Json(nullptr);
  }
  return defaults;
}

}  // namespace ecc_placeopt
