# Changelog

All notable changes to `ecc-placeopt` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-24

Flagship production release replacing legacy Python `ecc-dreamplace` and external `ecc-sizer` with a unified, Python-free C++20/CUDA physical implementation engine.

### Added
- **Single-Process Unified P&R Flow (`unified_flow`, `place_opt_unified`, `ccopt_unified`, `route_opt_unified`)**:
  - In-memory `iECO` session spanning Preplace, Coarse GP, Physical-Lens Resynthesis (`PhySyn`/`PhyMap` with formal CEC), Midplace HFN, Fine GP + In-Loop ConeOpt, Incremental Abacus Legalization, Timing-Driven Detailed Placement, Pre-CTS Useful-Skew Planning, Native `iCTS`, Post-CTS Closure, 3D ExactEgr Global Routing, Post-GR Setup/Hold/DRV/VT/Useful-Skew Closure, and Native `iRT` Detailed Routing (`--dr-mode fresh|resident|verified-native-gr`).
  - Stage checkpointing (`--stop-after`, `--resume-from`, `--checkpoint-dir`) and structured per-stage JSON telemetry (`--telemetry-json`).
- **3D Electrostatic CapTable RC Model (`CapTable3DModel`)**:
  - Generic `.captbl` parser supporting `PROCESS_VARIATION` and `BASIC_CAP_TABLE` with zero PDK hardcodes.
  - Dual-corner setup/hold `.captbl` and temperature scaling (`--captbl`, `--early-captbl`, `--early-res-captbl`, `--late-temp-c`, `--early-temp-c`), placement + `SPECIALNETS` PG occupancy, and GR-to-DR detour calibration.
- **Dual-Corner OpenSTA Timing Backend Integration**:
  - `--sta-backend opensta`, `--sta-threads`, `--sta-delay-calc`, `--min-lib`, `--min-sdc`, `--min-spef`, and `--test-sdc` / `--test-min-sdc` support via `EccTools::ieco`.
- **CLI & Configuration Parity**:
  - Added `--help` / `-h` (exit code `0`) with 100% flag coverage in usage output.
  - Extended `loadSizerRcConfigJson()` to load `captbl`, `early_captbl`, `early_res_captbl`, `late_temp_c`, `early_temp_c`, `max_fanout`, `max_utilization`, `min_route_layer`, and `max_route_layer` alongside `setup_stage`, `hold_stage`, and `dont_use`.
  - Replaced hardcoded PDK buffer master default with automatic timing-library buffer discovery.
- **Production Documentation**:
  - Added `docs/cli-and-config.md`, `docs/captbl-3d-rc.md`, `docs/migration-from-dreamplace-sizer.md`, and `docs/build-and-packaging.md`; refreshed `README.md`, `README.cn.md`, and `docs/architecture.md`.

### Changed
- Upgraded project build standard to **C++20** and set initial public release version to **`0.1.0`** across `CMakeLists.txt`, `ecc_placeopt::version()`, `flake.nix`, and release packaging.
- Eliminated duplicate final DEF/Verilog serialization when both `--checkpoint-dir` and `--output-def` / `--output-verilog` are specified (reuses final checkpoint artifact cleanly via hardlink/copy).
- Replaced legacy `"not migrated yet"` error strings in public CLI/flow paths with `"not supported"` / `"unsupported mode"`.

## [0.1.0] - 2026-11-21

### Added
- **Standalone Python-Free C++/CUDA Placement & Optimization Engine**:
  - CLI modes: `placement`, `legalization`, `macro_placement`, `diff_sizing`, and `diff_opt`, backed directly by LibTorch C++ and `EccTools::placeopt_native` with zero runtime dependency on `libpython`, `pybind11`, or `libtorch_python`.
- **Timing, Routability, Sizing, and Buffering Flows**:
  - Star Pin-Pair timing-driven placement objective and adjoint gradients (excluding external port-to-PAD nets from Star timing pairs).
  - L-shape routability congestion estimation and cell inflation (accounting for fixed macro track obstructions).
  - Native C++ `RepairDesign` / `RepairTiming` with persistent incremental carrier timing, OpenROAD PD/FLUTE Steiner trees, and verified buffer/sizing commits.
  - Discrete gate-sizing (`diff_sizing`) and candidate/segment-count buffering (`diff_opt`) gates powered by `IncrementalSizingEngine` and `IncrementalBufferingEngine`.
- **Relocatable & Portable Linux Release Packaging**:
  - Semantic version reporting (`ecc-placeopt 0.1.0 (...)`) in CLI `--version`, `ecc_placeopt::version()`, and `share/ecc-placeopt/build-manifest.json`.
  - Full iterative transitive DSO closure bundling (`-DECC_PLACEOPT_BUNDLE_RUNTIME=ON`), optional bundled glibc loader mode (`-DECC_PLACEOPT_BUNDLE_GLIBC=ON`) for standalone execution on non-Nix Linux distributions, and strict portability verification (`-DECC_PLACEOPT_STRICT_PORTABLE=ON`).
  - Installed MIT `LICENSE` and third-party attribution notices under `share/ecc-placeopt/licenses/`.
  - Automated release packaging script (`tools/package_release.sh`) and Ubuntu 22.04 FHS release builder image (`tools/docker/Dockerfile.release`).

### Performance
- **Discrete Sizing & Buffering Gate Incremental STA Acceleration**:
  - Replaced `O(N_endpoints)` full-design WNS/TNS scans on every candidate trial in `IncrementalSizingEngine` with `O(|touched_endpoints|)` incremental `delta_tns` and `cur_wns` / `second_wns` tie tracking plus periodic exact sync.
  - Replaced per-trial `std::map` level-bucket allocations in `propagateEvents` with a persistent reusable binary min-heap and eliminated `O(N_slew_groups)` rollback scans in `IncrementalBufferingEngine`.
  - Eliminated redundant RC forest GPU-to-CPU tensor materialization on cache hits in `sizing_filter` and vectorized candidate session round refreshes in `buffering_filter`.
