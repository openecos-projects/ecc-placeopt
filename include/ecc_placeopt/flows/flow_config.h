#pragma once

/// @file flow_config.h
/// @brief dreamplace/flows/flow_config.py together with the small modules it
/// calls: timing_placement_config, gr_sizing_config and hold_config.

#include <ecc_placeopt/flows/flow_profiles.h>
#include <ecc_placeopt/params.h>

#include <optional>
#include <set>
#include <string>

namespace ecc_placeopt::flows {

/// infer_flow_kind(params)
FlowKind infer_flow_kind(const Params& params);

/// apply_flow_defaults(params): resolve flow kind and canonical defaults in place.
FlowKind apply_flow_defaults(Params& params);

/// apply_coarse_gp_overrides(params, stop_overflow): force pure-wirelength
/// coarse-GP checkpoint settings onto params.
Params& apply_coarse_gp_overrides(Params& params, std::optional<double> stop_overflow = std::nullopt);

/// Validate the sizing execution modes that the native global-place owner can
/// actually execute.  Flow resolution keeps the Python-compatible values so
/// configuration comparison remains meaningful; the execution owner calls
/// this check before constructing the size-only optimizer.
void validate_native_sizing_execution(const Params& params);

/// resolve_flow_config(config, explicit_keys=...): copied JSON config with
/// canonical flow defaults (private flags dropped).
Params::Json resolve_flow_config(const Params::Json& config, const std::set<std::string>& explicit_keys = {});

/// timing_placement_config.configure_timing_placement_carrier
void configure_timing_placement_carrier(Params& params);
/// gr_sizing_config.configure_gr_sizing
void configure_gr_sizing(Params& params);
/// hold_config.validate_hold_configuration
void validate_hold_configuration(Params& params, FlowKind flow_kind);

}  // namespace ecc_placeopt::flows
