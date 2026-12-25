#pragma once

/// @file candidate_buffering.h
/// @brief Build/install the native candidate lane on a live PlaceObj timing
/// model.  The discrete phase itself lives in CandidateBufferRunner.

#include <ecc_placeopt/ops/buffer_insertion/buffer_commit.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_buffer_runner.h>
#include <ecc_placeopt/params.h>
#include <ecc_placeopt/place_obj.h>

#include "PlaceDBTiming.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <utility>

namespace ecc_placeopt {
class PlaceObj;

namespace flows {

/// All native owners needed by one candidate buffering phase.  Keeping the
/// CandidateSet, state, provider and runner together prevents a state lease
/// from silently outliving the frozen topology that produced it.
struct CandidateBufferRuntime {
  ops::CandidateSet candidates;
  ops::BufferDriveLibrary drive_library;
  ops::BufferState state;
  std::shared_ptr<ops::CandidateTimingProvider> provider;
  std::shared_ptr<ops::CandidateBufferRunner> runner;
};

/// Compare electrical excess in ns/pF. Prefer objective terms converted
/// from ps/fF; use the report scalars in ns/pF when raw terms are missing.
std::pair<double, double> candidate_objective_electrical_metrics(
    const TimingObjectiveTerms& objective_terms, std::optional<double> report_slew,
    std::optional<double> report_cap);

/// Build a candidate lane from the live timing topology and install its
/// provider into PlaceObj's sparse TimingPropagation owner.  This function is
/// intentionally explicit about the ECC-Tools timing export and drive-table
/// path; no dict payload or Python object is retained.
CandidateBufferRuntime install_candidate_buffer_runtime(
    PlaceObj& model, const python_interface::PlaceDBTiming& timing,
    const std::filesystem::path& drive_strength_table);

/// Build a candidate lane from a pre-built BufferDriveLibrary (supports fast_buffers,
/// four_strength_table, or single_fixed) using configured drive_type_mode / params.
CandidateBufferRuntime install_candidate_buffer_runtime_from_params(
    PlaceObj& model, const python_interface::PlaceDBTiming& timing);

/// Install or refresh CandidateTimingProvider + CandidateBufferRunner for runtime.
void install_candidate_provider_and_runner(CandidateBufferRuntime& runtime, PlaceObj& model,
                                            bool timing_active_only = true);

/// Attach the provider/runner lease for a previously built candidate runtime.
/// Defaults to the accepted-net view used by retained sizing state. Diff-opt's
/// first sizing phase explicitly enables the complete zero-activation domain,
/// matching Python's fresh-lane initialization and its split-point RC.
void activate_candidate_buffer_runtime(CandidateBufferRuntime& runtime, PlaceObj& model);

/// Refresh an already-installed candidate owner after sizing has published
/// new pin geometry.  The candidate domain and activation row identity are
/// retained; only live RC/cap payloads and the provider/runner lease are
/// replaced.
void refresh_candidate_buffer_runtime(
    CandidateBufferRuntime& runtime, PlaceObj& model,
    const python_interface::PlaceDBTiming& timing,
    const std::filesystem::path& drive_strength_table);

}  // namespace flows
}  // namespace ecc_placeopt
