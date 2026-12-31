// SPDX-License-Identifier: MIT
// Native Wave 6 field-coupled midplace / post-GP repair & resynthesis bridge
// backed directly by ieco::EcoSession + analysis::PhysicalFieldPort + ecc_opt
// (replacing legacy 27k-LOC ops/rebuffer overlay engine).
#pragma once

#include <ecc_placeopt/analysis/physical_field_port.hpp>
#include <ecc_placeopt/flows/unified_flow_types.hpp>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/params.h>

#include "PlaceDB.h"
#include "PlaceDBTiming.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt {
class PlacementEngine;
class PlacementLegalizer;
}  // namespace ecc_placeopt

namespace ieco {
class EcoSession;
}

namespace ecc_placeopt::flows {

ieco::OpenStaAttachConfig buildS5b1OpenStaConfig(const PlaceOptConfig& cfg);
bool attachS5b1Ista(ieco::TimingView& timing, const SizingBufferingConfig& discrete);

UnifiedFlowConfig buildDiscreteRcFlowConfig(const SizingBufferingConfig& discrete,
                                             const ieco::DesignView& design,
                                             bool* loaded_sizer_rc = nullptr);

struct PreplaceAreaRecoveryResult {
  bool triggered = false;
  double util_before = 0.0;
  double util_after = 0.0;
  int64_t ar_edits = 0;
  int64_t forced_downsizes = 0;
};

/// Pre-placement over-utilization guard: when initial movable cell utilization
/// exceeds `trigger_util` (default 0.96, e.g. mdu_top 107.4%, double_multiplier 106.6%),
/// recovers area down to `target_util` (default 0.95) via timing-safe AreaRecovery
/// followed by slack-sorted stepwise downsizing so GP never aborts with util > 99%.
PreplaceAreaRecoveryResult recoverPreplaceOverUtilization(
    ieco::EcoSession& session,
    double trigger_util = 0.96,
    double target_util = 0.95,
    bool respect_dont_touch = true,
    const UnifiedFlowConfig& rc_cfg = {});

struct SizeOnlyRawdbUpdate {
  int64_t node_id = -1;
  std::string master_name;
  int32_t width_dbu = 0;
  int32_t height_dbu = 0;
};

/// Apply in-place resized master names and unscaled DBU dimensions to rawdb
/// (and sync placement/pin offsets from iDB when sync_from_idb is true) so
/// subsequent master-only incremental refreshes observe the updated geometry.
void apply_size_only_rawdb_updates(python_interface::PlaceDB& rawdb,
                                   const std::vector<SizeOnlyRawdbUpdate>& updates,
                                   bool sync_from_idb = true);

struct RepairBufferingStageResult {
  std::string status = "ok";
  std::string mode = "repair_design_then_timing";
  std::string failure_reason;
  int64_t inserted_count = 0;
  int64_t created_count = 0;
  int64_t deleted_count = 0;
  int64_t resized_count = 0;
  int64_t moved_count = 0;
  int64_t area_reclaimed_count = 0;
  int64_t design_inserted_count = 0;
  int64_t design_resized_count = 0;
  int64_t timing_accepted_count = 0;
  int64_t abc_cones_committed = 0;
  int64_t hfn_trees_committed = 0;
  int64_t resolved_max_buffers = 0;
  std::optional<double> exact_egr_overflow;
  int64_t exact_egr_routed_nets = 0;
  double exact_egr_max_gcell_overflow = 0.0;
  bool size_only_inplace = false;
  bool rebuilt = false;
  std::vector<int64_t> resized_node_ids;
  std::vector<int64_t> resized_target_cell_ids;
  std::optional<NonLinearPlace::Result> legalize_result;
  std::filesystem::path artifact_path;
  Params::Json json = Params::Json::object();
};

/// Run one native iECO + PhysicalFieldPort + ecc_opt repair/resyn/HFN stage
/// under the Exclusive Writer Lifecycle Protocol (flushes GPU cache before
/// discrete CUDA/CPU opt, flushes & detaches EcoSession before rebuilding PlaceDB).
RepairBufferingStageResult run_repair_buffering_stage(
    PlaceOptConfig& cfg,
    MacroPlaceDB& placedb,
    python_interface::PlaceDB& rawdb,
    std::optional<python_interface::PlaceDBTiming>& rawdb_timing,
    const std::string& mode = "repair_design_then_timing",
    int max_passes = 3000,
    const RepairBufferingOverrides& overrides = {},
    const std::filesystem::path& artifact_dir = {},
    const std::string& placement_snapshot_digest = {},
    std::optional<int64_t> topology_generation = std::nullopt,
    bool skip_size_only_rebuild = false,
    bool defer_rebuild = false,
    bool sync_from_idb = true,
    const analysis::PhysicalFieldPort* external_field = nullptr);

/// Post-GP native iECO repair stage + legalization/DP re-entry.
RepairBufferingStageResult reenter_after_repair_buffering(
    NonLinearPlace& placer,
    PlaceOptConfig& cfg,
    MacroPlaceDB& placedb,
    python_interface::PlaceDB& rawdb,
    std::optional<python_interface::PlaceDBTiming>& rawdb_timing,
    std::unique_ptr<PlacementLegalizer>* out_terminal_legalizer = nullptr,
    bool sync_from_idb = true);

RepairBufferingStageResult reenter_after_repair_buffering(PlacementEngine& engine,
                                                          bool sync_from_idb = true);

}  // namespace ecc_placeopt::flows
