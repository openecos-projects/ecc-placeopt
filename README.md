# ecc-placeopt

[![Release](https://img.shields.io/badge/Release-v0.1.0-brightgreen.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)
[![Nix](https://img.shields.io/badge/Nix-Flake-5277C3.svg)](flake.nix)

[中文文档 (Chinese)](README.cn.md)

**`ecc-placeopt`** is the standalone, Python-free C++20 / CUDA physical implementation engine for [**ECOS Chip Compiler (ECC)**](https://github.com/openecos-projects/ecc). It **completely replaces legacy Python `ecc-dreamplace` and external `ecc-sizer`** with a single in-memory engine spanning global placement, physical synthesis, routability-driven optimization, legalization, detailed placement, useful-skew CTS, 3D global routing, post-CTS/post-GR timing & hold closure, and native detailed routing handoff.

It links directly against LibTorch C++ (CPU / CUDA backends and C++ autograd) and **ECC-Tools** (`EccTools::placeopt_native` + `EccTools::ieco` with optional OpenSTA timing backend), eliminating all runtime dependencies on Python, `pybind11`, and `libtorch_python`.

---

## Key Capabilities (`v0.1.0`)

- **Pure C++20 Runtime**: Zero runtime dependency on `libpython`, `pybind11`, or `libtorch_python` (enforced by CTest and post-install ELF audits).
- **Single-Process Unified P&R (`--mode unified_flow`)**:
  - **Coarse Global Placement & Physical Synthesis (`PhySyn` / `PhyMap`)**: Coalesced smooth-Steiner Star timing-driven placement, physical-lens low-stack resynthesis with formal CEC, and two-tier HFN buffering.
  - **Fine Global Placement, In-Loop ConeOpt & Legalization**: FastEGR/ExactEgr 3D congestion inflation, In-Loop ConeOpt & DRV/VT optimization, D-metric & incremental Abacus legalization, and timing-driven detailed placement.
  - **Clock Tree Synthesis & Useful Skew**: Pre-CTS bidirectional useful-skew planning feeding native `iCTS` target latencies, polarity-aware clock buffering, and post-CTS setup/hold/area closure.
  - **3D Electrostatic CapTable RC Model (`CapTable3DModel`)**: Native `.captbl` electrostatic RC extraction with 3D GCell occupancy, PG stripe accounting, dual-corner setup/hold temperature scaling (`--captbl`, `--early-res-captbl`, `--late-temp-c`, `--early-temp-c`), and GR-to-DR detour modeling.
  - **Post-GR Timing/Hold Closure & Detailed Route Handoff**: 3D ExactEgr incremental routing, dual-corner OpenSTA setup/hold/DRV/VT/useful-skew closure, and native `iRT` detailed routing (`--dr-mode fresh|resident|verified-native-gr`).
- **Stage-Scoped & Step-Compatible Modes**:
  - Unified sub-flows: `place_opt_unified`, `ccopt_unified`, `route_opt_unified`, plus `--stop-after` / `--resume-from` stage checkpoints and structured `--telemetry-json`.
  - Standalone legacy-compatible modes: `placement`, `legalization`, `macro_placement` (with `--macro-tcl`), `diff_sizing`, and `diff_opt`.
- **CPU & CUDA Acceleration**: Transparent CPU/CUDA kernel dispatch (`-DECC_PLACEOPT_ENABLE_CUDA=ON`) with automatic host NVIDIA driver preloading on CUDA installs.
- **Relocatable Portable Packaging**: `$ORIGIN` RPATH sanitization, staged FLUTE lookup tables, transitive runtime DSO bundling (`-DECC_PLACEOPT_BUNDLE_RUNTIME=ON`), optional glibc bundling (`-DECC_PLACEOPT_BUNDLE_GLIBC=ON`), strict non-Nix portability checks, and `build-manifest.json` provenance.

---

## Quick Start

### 1. Build (CPU, Release Mode against `EccToolsPlaceopt`)

```bash
cmake -S . -B build-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DTorch_DIR=/path/to/libtorch/share/cmake/Torch \
  -DEccToolsPlaceopt_DIR=/path/to/ecc-tools-build/EccToolsPlaceopt

cmake --build build-cpu -j "$(nproc)"
ctest --test-dir build-cpu --output-on-failure
```

For joint source builds with `ecc-tools`, pass `-DECC_TOOLS_SOURCE_DIR=/path/to/ecc-tools` (with `-DIECO_ENABLE_OPENSTA=ON` when enabling the optional GPLv3 OpenSTA timing backend). See [Build & Packaging Guide](docs/build-and-packaging.md) for CUDA, Nix (`nix develop`), Docker FHS, and standalone tarball (`./tools/package_release.sh`) instructions.

### 2. Run Unified P&R Flow

```bash
ecc-placeopt --mode unified_flow \
  --config dreamplace_ecc.json \
  --db-config db_ecc.json \
  --sizer-config sizer_ecc.json \
  --cts-config cts_ecc.json \
  --rt-config routing_ecc.json \
  --def input.def \
  --design top_module \
  --sta-backend opensta \
  --sta-threads 8 \
  --rt-threads 8 \
  --min-lib corner_min.lib \
  --captbl Cworst.captbl \
  --early-res-captbl Cbest.captbl \
  --early-temp-c -40 \
  --min-route-layer MET2 \
  --max-route-layer MET5 \
  --output-def output/top_module.def \
  --output-verilog output/top_module.v \
  --telemetry-json output/telemetry.json
```

### 3. Run Standalone Step Modes

```bash
# Macro placement
ecc-placeopt --mode macro_placement --config dreamplace_ecc.json --db-config db_ecc.json \
  --def fp.def --design top_module --result-dir work --output-def macro.def --macro-tcl macro.tcl

# Geometry-only legalization
ecc-placeopt --mode legalization --config dreamplace_ecc.json --db-config db_ecc.json \
  --def cts.def --design top_module --result-dir work --output-def legal.def

# Inspect full CLI usage and build provenance
ecc-placeopt --help
ecc-placeopt --version
```

---

## Documentation

| Document | Contents |
| --- | --- |
| [Architecture Overview](docs/architecture.md) | Single-process unified P&R pipeline, `iECO` session & `TrialScope`, C++/CUDA module layout |
| [CLI & Configuration Reference](docs/cli-and-config.md) | Complete CLI modes/flags, JSON config schemas, exit codes, and `telemetry.json` schema |
| [CapTable 3D RC Guide](docs/captbl-3d-rc.md) | 3D Electrostatic CapTable RC Model (`CapTable3DModel`), dual-corner `.captbl` + temperature scaling, PG occupancy |
| [Migration from `ecc-dreamplace` & `ecc-sizer`](docs/migration-from-dreamplace-sizer.md) | Step-by-step ECC integration & drop-in replacement contract (`flake.nix`, CLI, artifacts) |
| [Build, Test & Packaging Guide](docs/build-and-packaging.md) | CPU/CUDA CMake, `EccTools` / OpenSTA options, Nix flake, portable release tarballs, Docker FHS |
| [GPU Support & Device Boundaries](docs/gpu-support.md) | CUDA architectures, host driver preload launcher, CPU/GPU kernel dispatch |
| [Changelog](CHANGELOG.md) | Release notes for `v0.1.0` and earlier milestones |

---

## License & Third-Party Notices

`ecc-placeopt` is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).

Third-party components and attribution requirements (including Limbo/LEMON, FLUTE Attribution Assurance License, Xplace GPUGR subset, `nlohmann/json`, NVIDIA CUB, and `x86-simd-sort`) are documented in [NOTICE](NOTICE) and [thirdparty/README.md](thirdparty/README.md).

> **Optional OpenSTA Backend Notice**: When `ecc-tools` is built with `-DIECO_ENABLE_OPENSTA=ON`, the linked OpenSTA timing backend is licensed under **GPLv3**. Builds with `-DIECO_ENABLE_OPENSTA=OFF` use only the native `iSTA` timing backend.
