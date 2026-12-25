#pragma once

/// @file timing_opt_config.h
/// @brief dreamplace/flows/timing_opt_config.py

#include <ecc_placeopt/params.h>

#include <string>

namespace ecc_placeopt {

/// normalize_timing_opt_coefficients(policy)
Params::Json normalize_timing_opt_coefficients(const Params::Json& policy);

/// normalize_timing_opt_params(params): canonicalize inflation_s5b1_* aliases
/// to timing_opt_* and validate timing_opt_coefficients.
Params& normalize_timing_opt_params(Params& params);

/// is_legacy_timing_opt_name(name)
bool is_legacy_timing_opt_name(const std::string& name);

}  // namespace ecc_placeopt
