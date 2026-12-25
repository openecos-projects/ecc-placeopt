#pragma once

/// @file diff_opt.h
/// @brief Native placement-parasitic diff_opt flow owner (P7.4).
///
/// The flow deliberately keeps the virtual sizing/candidate transaction in
/// DreamPlace and makes the ECC-Tools mutation, rebuild, and terminal timing
/// boundaries explicit.  It currently supports the candidate/four-strength
/// lane used by the migrated ECC diff_opt baseline.

#include <ecc_placeopt/params.h>

namespace ecc_placeopt {
class PlacementEngine;
}

namespace ecc_placeopt::flows {

/// Run the ordered diff_opt tuple flow and return the persisted summary.
///
/// The returned object has ``status=ok`` only after sizing and buffer
/// mutations (when present), a full ECC PlaceDB/timing rebuild, terminal
/// legalization, and terminal STA have all completed.
Params::Json run_diff_opt(PlacementEngine& engine);

}  // namespace ecc_placeopt::flows
