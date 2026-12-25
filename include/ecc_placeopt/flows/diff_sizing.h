#pragma once

/// @file diff_sizing.h
/// @brief flows/diff_sizing.py (run_diff_sizing, DiffSizingController,
/// _build_timing_model, _legalize_and_measure) with diff_sizing_spec.py and
/// the placement-RC and frozen-GR lut_action paths.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/params.h>

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace ecc_placeopt {
class PlacementEngine;
}

namespace ecc_placeopt::flows {

/// DiffSizingFlowSpec (TimingCoefficients flattened)
struct DiffSizingFlowSpec {
  std::string action;
  int64_t rounds = 0;
  double wns = 0, tns = 0, slew = 0, cap = 0, hold_wns = 0, hold_tns = 0;
  double selection_percent = 0;

  std::array<bool, 4> action_mask() const;
  Params::Json coefficients_json() const;
};

struct DiffSizingReport {
  std::string status = "ok";
  std::string flow_kind = "sizing";
  double rsmt = 0.0;
  double hpwl = 0.0;
  double density = 0.0;
  int64_t iteration = 0;
  double objective = -1.0;
  double overflow = -1.0;
  double max_density = -1.0;
  std::filesystem::path diff_sizing_summary_path;
  Params::Json raw_json;

  const Params::Json& to_json() const { return raw_json; }
};

/// parse_diff_sizing_flows(diff_sizing_optimization_flows), or the legacy
/// single phase when unset.
std::vector<DiffSizingFlowSpec> resolve_diff_sizing_phases(const PlaceOptConfig& cfg);

/// run_diff_sizing(engine): structured report (and diff_sizing_summary.json).
DiffSizingReport run_diff_sizing(PlacementEngine& engine);

/// physical_mutation ECCBufferMutationBackend.refresh ->
/// macroPlaceDB.refresh_from_ecc_backend: restart the native timing session
/// and rebuild the PlaceDB from the native design.
Params::Json refresh_from_ecc_backend(PlacementEngine& engine, bool sizing_promoted,
                                     bool buffer_commit_promoted = false);

/// Legalize the rebuilt native design and run terminal STA.  This is shared by
/// diff_sizing and diff_opt so both flows expose the same terminal boundary.
enum class TerminalTimingMode { Buffering, Sizing };
Params::Json terminal_legalize_and_measure(PlacementEngine& engine, const PlaceOptConfig& cfg,
                                          TerminalTimingMode mode = TerminalTimingMode::Buffering);

}  // namespace ecc_placeopt::flows
