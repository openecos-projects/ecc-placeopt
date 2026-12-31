#pragma once

/// @file placer.h
/// @brief dreamplace/Placer.py PlacementEngine for the ECC backend,
/// placement (including CPU fixed-master LUT timing), legalization and
/// macro placement modes.
///
/// The ECC design is loaded by the caller through ECC-Tools'
/// PlaceoptSession (ECC's ECCToolsModule does the same before handing the
/// data manager to PlacementEngine.setup_rawdb). run() builds the PlaceDB,
/// places, writes the result back to the ECC database and returns the final
/// PPA; write_back/write_verilog save the database.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/params.h>

#include "PlaceDB.h"
#include "PlaceDBTiming.h"
#include "PlaceoptSession.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace ecc_placeopt {
class TimingModel;
namespace flows {
class DirectBufferCommitSession;
class MidplaceRepairSession;
}

/// Placer.run's final_ppa.
struct FinalPPA {
  /// false: macro placement skipped (no unplaced hard macros); only reason is set
  bool executed = true;
  std::string reason;
  std::string status;
  std::optional<std::string> stop_reason;
  double rsmt = 0, hpwl = 0, congestion = 0, density = 0;
  int64_t iteration = 0;
  double objective = -1, overflow = -1, max_density = -1;
  bool coarse_gp_only = false;

  Params::Json to_json() const;
};

/// placeio_ecc PlaceIOFunction.read for cfg.timing.with_sta: starts the
/// ECC-Tools placement timing session from cfg.io.design_inputs (ECC's
/// _place_timing_kwargs mapping) and returns whether it runs model-only.
bool prepare_place_timing(const PlaceOptConfig& cfg);
/// The same, returning the session summary (RefreshController reports it).
ecc_placeopt_native::PlaceTimingSummary start_place_timing(const PlaceOptConfig& cfg);

/// setup_rawdb for the design loaded in the ECC-Tools session: the geometry
/// snapshot and, with cfg.timing.with_sta, the timing session and its export.
void read_rawdb(const PlaceOptConfig& cfg, python_interface::PlaceDB& rawdb,
                std::optional<python_interface::PlaceDBTiming>& timing);

/// Placer.seed_all: LibTorch generators and deterministic execution policy.
/// NumPy's migrated initial-position RNG is seeded locally in BasicPlaceInit.
void seed_all(uint64_t seed, bool deterministic = false);

class PlacementEngine {
 public:
  /// Placer.PlacementEngine.__init__: copies cfg and seeds torch's
  /// default generator with cfg.device.random_seed (seed_all).
  explicit PlacementEngine(const PlaceOptConfig& cfg);
  ~PlacementEngine();

  /// setup_rawdb + run on the design loaded in the ECC-Tools session.
  FinalPPA run();

  /// Execute pure-wirelength coarse global placement for mid-placement optimization.
  FinalPPA run_coarse_gp(std::optional<double> stop_overflow = std::nullopt);

  /// write_back(def_file) / write_verilog(verilog_file) through ECC-Tools.
  void write_back(const std::filesystem::path& def_file) const;
  void write_verilog(const std::filesystem::path& verilog_file) const;

  PlaceOptConfig cfg;
  python_interface::PlaceDB rawdb;  ///< placedb keeps a pointer to it
  std::optional<python_interface::PlaceDBTiming> rawdb_timing;
  MacroPlaceDB placedb;
  std::unique_ptr<NonLinearPlace> placer;
  std::unique_ptr<TimingModel> timing_model;
  std::unique_ptr<flows::MidplaceRepairSession> midplace_repair;
  std::unique_ptr<flows::DirectBufferCommitSession> direct_buffer_commit;
  Params::Json last_run_result;
  /// rsmt/hpwl of the last placer run and the native refresh generation
  /// (diff_sizing).
  double rsmt = 0, hpwl = 0;
  int64_t refresh_generation = 0;
  std::function<bool()> cancel_requested_fn;
  NonLinearPlace::IterationHook iteration_hook;
  NonLinearPlace::StageHook stage_hook;
};

}  // namespace ecc_placeopt
