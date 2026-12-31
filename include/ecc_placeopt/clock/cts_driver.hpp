// SPDX-License-Identifier: MIT
// Thin C++ iCTS driver enforcing the Exclusive Writer Lifecycle Protocol:
//   1. EcoSession::flushAllAndDetach() (compacts Tombstones, reconnects VDD/VSS)
//   2. ecc_placeopt_native::runNativeCts(config_file, work_dir) (zero iCTS internal changes!)
//   3. Re-attach DesignView + TimingView (+ optional min-corner Liberty)
//   4. Apply clock policy + ParasiticEstimator::clearParasitics()
#pragma once

#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ieco/eco_session.hpp"

namespace ecc_placeopt::clock {

struct CtsDriverOptions {
  std::filesystem::path config_file;
  std::filesystem::path work_dir;
  /// Optional JSON file mapping leaf clock pin full names ("inst/CK") to target
  /// clock arrival offsets in nanoseconds for skew-aware CTS.
  std::filesystem::path sink_latency_file;
  /// Optional min-corner Liberty paths to reload into TimingView after re-attach.
  std::vector<std::string> min_corner_lib_paths;
  /// Timing backend to re-attach after iCTS completes.
  ieco::TimingBackendKind timing_backend = ieco::TimingBackendKind::kIstaInc;
  /// OpenSTA attach configuration (used when timing_backend == kOpenSta).
  ieco::OpenStaAttachConfig opensta_config;
  /// If true and `config_file` is empty, skip invoking iCTS binary and only
  /// mark clocks as propagated (useful for pre-CTS-only runs or synthetic tests).
  bool allow_skip_when_no_config = true;
  /// Respect dont_use masters when auto-discovering Liberty inverters for CTS.
  bool respect_dont_use = true;
  /// Auto-discover drive-matched core Liberty inverters when cts_config buffer_type has only BUFs.
  bool auto_discover_inverters = true;
  bool propagate_clocks = true;
  /// Optional pre-route captab file; forwarded to iCTS RcModelProvider ONLY when it passes
  /// strict versionless 9-column OPEN_CAPTAB validation (never forwarding legacy 8-column files).
  std::filesystem::path captab_file;
  /// Optional RC corner temperature (Celsius) paired with a forwarded captab_file.
  double rc_temperature_c = std::numeric_limits<double>::quiet_NaN();
  /// Forward compatible versionless 9-column OPEN_CAPTAB files to iCTS when cts_config omits RC keys.
  bool forward_captab_to_icts = true;
};

struct CtsDriverResult {
  bool ok = false;
  bool invoked_icts = false;
  uint32_t insts_before = 0;
  uint32_t insts_after = 0;
  double elapsed_ms = 0.0;
  std::string message;
  bool has_clock_tree = false;
};

/// Auto-discover drive-matched usable Liberty core inverters to pair with configured CTS buffers.
std::vector<std::string> discoverCtsInverterMasters(const ieco::DesignView& design,
                                                    const ieco::TimingView& timing,
                                                    const std::vector<std::string>& configured_buffers,
                                                    bool respect_dont_use = true);

/// Return true iff `path` is a standalone versionless 9-column OPEN_CAPTAB file accepted
/// by iCTS's strict RcModelProvider (rejects legacy 8-column OPEN_CAPTAB 1.0, legacy .captbl,
/// standalone binary/gzip signoff libraries requiring an ITF file, and malformed files).
bool isIctsCompatibleOpenCapTabFile(const std::filesystem::path& path);

/// Execute native iCTS cleanly under the Exclusive Writer Lifecycle Protocol.
CtsDriverResult runCtsWithLifecycle(ieco::EcoSession& session,
                                    analysis::ParasiticEstimator& parasitics,
                                    const CtsDriverOptions& opts = {});

}  // namespace ecc_placeopt::clock
