#pragma once

#include <ecc_placeopt/non_linear_place.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ecc_placeopt::runtime {

void installCrashAndCancelHandlers() noexcept;
bool isCancelRequested() noexcept;
int cancelSignal() noexcept;
void setCrashStageId(uint32_t stage_id) noexcept;
void resetCancelForTesting() noexcept;

class ProgressJsonlWriter {
 public:
  explicit ProgressJsonlWriter(const std::filesystem::path& path);
  void write(const std::string& stage, const std::string& event_kind, const std::string& detail = {});

 private:
  std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
  std::mutex mutex_;
  std::ofstream stream_;
  std::string attempt_id_;
  uint64_t sequence_ = 0;
};

// Both pointers refer to the engine's live state, including changes from DB refreshes.
NonLinearPlace::IterationHook makeGpReplayIterationHook(const MacroPlaceDB* placedb,
                                                       const PlaceOptConfig* cfg,
                                                       std::string subflow);

// Shared across CLI validation, placement and unified flows, including builds without iECO.
struct ManagedToolResultBuilder {
  std::string mode = "cli";
  std::string terminal_stage = "cli";
  bool gpu = false;
  bool solver_started = false;
  bool executed_gp = false;
  bool invoked_icts = false;
  bool legal = true;
  uint32_t legal_violations = 0;
  std::string sta_backend;
  std::string rc_provenance;
  std::string metrics_stage;
  bool min_corner_active = false;
  bool cancelled = false;
  bool clock_tree_exported = false;
  std::optional<double> setup_wns_ps, setup_tns_ps, hold_wns_ps, gr_overflow;
  int exit_code = 0;
  std::string failure_reason;
  std::string failure_rule;
  std::vector<std::pair<std::string, std::filesystem::path>> artifacts;
};

bool publishManagedToolResult(const ManagedToolResultBuilder& result) noexcept;

}  // namespace ecc_placeopt::runtime
