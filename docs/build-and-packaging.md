# Build, Test & Release Packaging Guide (`v0.1.0`)

---

## Prerequisites

- **OS**: Linux `x86_64` (or `aarch64-linux` via Nix)
- **Build tools**: CMake >= 3.24, Ninja (or Make), GCC >= 13 / Clang >= 16 with **C++20** and **OpenMP**, Bison >= 3.3, Flex, `pkg-config`, `patchelf`
- **Libraries**: Cairo (`cairo` via `pkg-config`), Boost, zlib, LibTorch >= 2.11 (C++11 ABI; CPU or CUDA build)
- **ECC-Tools**: Either pre-built `EccToolsPlaceopt` (`-DEccToolsPlaceopt_DIR=...`) or an `ecc-tools` source tree (`-DECC_TOOLS_SOURCE_DIR=...`) exporting `EccTools::placeopt_native` and `EccTools::ieco`
- *(Optional CUDA)*: NVIDIA CUDA Toolkit (tested with CUDA 12.8) + matching CUDA LibTorch

### Reproducible Nix DevShell

```bash
nix develop
```

---

## Building from Source

### 1. Release Mode (Pre-Built `EccToolsPlaceopt`, CPU)

```bash
cmake -S . -B build-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DTorch_DIR=/path/to/libtorch/share/cmake/Torch \
  -DEccToolsPlaceopt_DIR=/path/to/ecc-tools-build/EccToolsPlaceopt

cmake --build build-cpu -j "$(nproc)"
ctest --test-dir build-cpu --output-on-failure -j "$(nproc)"
```

### 2. Joint Source Build with `ecc-tools` (+ Optional OpenSTA)

```bash
cmake -S . -B build-joint -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DTorch_DIR=/path/to/libtorch/share/cmake/Torch \
  -DECC_TOOLS_SOURCE_DIR=/path/to/ecc-tools \
  -DIECO_ENABLE_OPENSTA=ON

cmake --build build-joint -j "$(nproc)"
ctest --test-dir build-joint --output-on-failure -j "$(nproc)"
```

> **Licensing Note**: `ecc-placeopt` itself is licensed under the MIT License. Enabling `-DIECO_ENABLE_OPENSTA=ON` links optional OpenSTA into `EccTools::ieco` and emits a GPLv3 notice in the runtime startup log; set `-DIECO_ENABLE_OPENSTA=OFF` for native `iSTA`-only builds without OpenSTA linkage.

### 3. CUDA Build

```bash
cmake -S . -B build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DECC_PLACEOPT_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++)" \
  -DTorch_DIR=/path/to/libtorch-cu128/share/cmake/Torch \
  -DEccToolsPlaceopt_DIR=/path/to/ecc-tools-build/EccToolsPlaceopt

cmake --build build-cuda -j "$(nproc)"
ctest --test-dir build-cuda --output-on-failure
```

---

## CMake Options

| Option | Default | Description |
| --- | --- | --- |
| `ECC_PLACEOPT_ENABLE_CUDA` | `OFF` | Compile CUDA placement and timing kernels |
| `ECC_PLACEOPT_BUILD_TESTS` | `ON` | Build the CTest unit, flow, CLI parity, and zero-Python audit suite |
| `ECC_PLACEOPT_BUILD_DEV_TOOLS` | `OFF` | Build internal evaluation utilities under `app/tools/` |
| `ECC_PLACEOPT_BUNDLE_RUNTIME` | `OFF` | Copy full transitive non-system shared library closure into `lib/ecc-placeopt/` on install |
| `ECC_PLACEOPT_BUNDLE_GLIBC` | `OFF` | Bundle `ld-linux` and glibc core libraries under `lib/ecc-placeopt/glibc/` for portable Nix-built archives |
| `ECC_PLACEOPT_STRICT_PORTABLE` | `OFF` | Fail `cmake --install` if ELF `PT_INTERP` or `RPATH` references `/nix/store/` or build directories |
| `ECC_TOOLS_SOURCE_DIR` | `""` | Optional `ecc-tools` source tree for joint `add_subdirectory` build (`BUILD_PYTHON=OFF`) |
| `ECC_PLACEOPT_ABC_SOURCE_DIR` | `""` | Override upstream ABC source tree (defaults to `thirdparty/abc`) |

---

## Relocatable Install & Release Packaging

### Standard Install

```bash
cmake --install build-cpu --prefix /opt/ecc-placeopt
/opt/ecc-placeopt/bin/ecc-placeopt --version
/opt/ecc-placeopt/bin/ecc-placeopt --help
```

### Standalone Portable Release Archive (`v0.1.0`)

`tools/package_release.sh` builds in Release mode, runs CTest, bundles transitive shared libraries (`ECC_PLACEOPT_BUNDLE_RUNTIME=ON`), enforces strict portability (`ECC_PLACEOPT_STRICT_PORTABLE=ON`), verifies `env -i` `--version` & `--help` execution, and emits `dist/ecc-placeopt-v0.1.0-linux-<arch>-<cpu|cuda>.tar.gz` + `.sha256`:

```bash
Torch_DIR=/path/to/libtorch/share/cmake/Torch \
EccToolsPlaceopt_DIR=/path/to/ecc-tools-build/EccToolsPlaceopt \
./tools/package_release.sh            # add --cuda for CUDA archive
```

For native Ubuntu 22.04 FHS builds (`GLIBC_2.35`, `/lib64/ld-linux-x86-64.so.2`, no bundled glibc), see [`tools/docker/Dockerfile.release`](../tools/docker/Dockerfile.release).

### Installed Prefix Layout

```text
<prefix>/
├── bin/
│   └── ecc-placeopt                  # Executable (or CUDA/bundled-glibc launcher wrapper)
├── libexec/ecc-placeopt/             # Real ELF binary (CUDA or bundled-glibc builds)
│   └── ecc-placeopt
├── lib/ecc-placeopt/
│   ├── libIdbBuilder.so, ...         # Packaged EccToolsPlaceopt shared libraries (+ runtime closure if bundled)
│   ├── libecc_cuda_driver_init.so    # Host CUDA driver preload helper (CUDA builds only)
│   └── glibc/                        # Optional bundled loader & glibc (when ECC_PLACEOPT_BUNDLE_GLIBC=ON)
└── share/ecc-placeopt/
    ├── build-manifest.json           # Version (0.1.0), Git SHA, Torch/CUDA provenance, ELF & LUT SHA-256
    ├── licenses/                     # MIT LICENSE, NOTICE, thirdparty/README.md, LICENSE.flute
    ├── flute/lut.ICCAD2015/{POWV9,POST9}.dat
    └── xplace/flute/{POWV9,POST9}.dat
```

### Quick Local Verification

```bash
Torch_DIR=/path/to/libtorch/share/cmake/Torch \
EccToolsPlaceopt_DIR=/path/to/ecc-tools-build/EccToolsPlaceopt \
./tools/check.sh
```

---

## Automated GitHub Actions CI & Releases

| Workflow | Triggers | Summary |
| --- | --- | --- |
| [`.github/workflows/commit-message.yml`](../.github/workflows/commit-message.yml) | `pull_request`, `merge_group` | Enforces Conventional Commits and no trailing subject full stop on every PR commit and the PR title via `.pre-commit-config.yaml`. |
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | `push` (`main`), `pull_request`, `workflow_dispatch` | Runs fast YAML/version/hygiene checks; builds `EccToolsPlaceopt` with `IECO_ENABLE_OPENSTA=ON` + CUDD 3.0.0 (`cpu-opensta`, cached) and `ecc-placeopt` Release CPU in `manylinux_2_34_x86_64` with `sccache`, executes full CTest, packages the portable tarball, and runs the portability (`PT_INTERP=/lib64/ld-linux-x86-64.so.2`, `0` `/nix/store` RPATHs, `0` `libpython`, `GLIBC <= 2.34`, `build-manifest.json` `opensta_linked == true` / `sta_backend == "opensta"` / `timing_backend_capabilities == ["opensta", "ista_inc"]` / `profile == "cpu-opensta"`, MIT `LICENSE` + OpenSTA GPLv3 `LICENSE.opensta`/`NOTICE.opensta`, bundled `tcl8.6/init.tcl`) and sterile `env -i` `--sta-backend opensta` + `--sta-backend ista_inc` smoke audit, followed by clean-container verification on `ubuntu:22.04`, `ubuntu:24.04`, and `debian:stable`; runs a compile-only CUDA 12.8 (`ECC_PLACEOPT_ENABLE_CUDA=ON`, `IECO_ENABLE_OPENSTA=ON`) verification job on `main`, `workflow_dispatch`, or CUDA/CMake PR changes. |
| [`.github/workflows/release.yml`](../.github/workflows/release.yml) | `push` tags `v*`, `workflow_dispatch` (`tag`) | Validates tag consistency against `CMakeLists.txt`, builds and audits `ecc-placeopt-<tag>-linux-x86_64-cpu.tar.gz` + `.sha256` (`cpu-opensta`, `IECO_ENABLE_OPENSTA=ON`, uploaded under unified artifact `ecc-placeopt-linux-x86_64-cpu`) via the shared composite action, verifies clean non-Nix containers (`ubuntu:22.04`, `ubuntu:24.04`, `debian:stable`), generates changelog notes with `git-cliff` (`.github/cliff.toml`), and publishes or updates the GitHub Release. |
