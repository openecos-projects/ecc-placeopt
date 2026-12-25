#!/usr/bin/env bash
# Standalone configure, build, CTest, and relocatable install verification.
#
# Usage: tools/check.sh [build dir]
# Environment:
#   Torch_DIR               LibTorch CMake directory (auto-detected via python3 -m torch if unset)
#   EccToolsPlaceopt_DIR    ECC-Tools native package directory (<ecc-tools build>/EccToolsPlaceopt)
#   CUDA=1                  Enable CUDA kernels (ECC_PLACEOPT_ENABLE_CUDA=ON)
#   BUILD_DEV_TOOLS=1       Also build internal baseline evaluation binaries
#   BUNDLE_RUNTIME=1        Copy non-system runtime library closure during install
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
build=${1:-$repo/build}
cuda=${CUDA:-0}
build_dev_tools=${BUILD_DEV_TOOLS:-0}
bundle_runtime=${BUNDLE_RUNTIME:-0}

torch_dir=${Torch_DIR:-}
if [ -z "$torch_dir" ] && command -v python3 >/dev/null 2>&1; then
  torch_dir=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path + "/Torch")' 2>/dev/null || true)
fi
if [ -z "$torch_dir" ] || [ ! -d "$torch_dir" ]; then
  echo "error: set Torch_DIR to <libtorch>/share/cmake/Torch" >&2
  exit 2
fi

ecc_tools_dir=${EccToolsPlaceopt_DIR:-}
if [ -z "$ecc_tools_dir" ] || [ ! -d "$ecc_tools_dir" ]; then
  echo "error: set EccToolsPlaceopt_DIR to <ecc-tools-build>/EccToolsPlaceopt" >&2
  exit 2
fi

cmake -S "$repo" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DTorch_DIR="$torch_dir" \
  -DEccToolsPlaceopt_DIR="$ecc_tools_dir" \
  -DECC_PLACEOPT_ENABLE_CUDA=$([ "$cuda" = 1 ] && echo ON || echo OFF) \
  -DECC_PLACEOPT_BUILD_DEV_TOOLS=$([ "$build_dev_tools" = 1 ] && echo ON || echo OFF) \
  -DECC_PLACEOPT_BUNDLE_RUNTIME=$([ "$bundle_runtime" = 1 ] && echo ON || echo OFF)
cmake --build "$build" -j "$(nproc)"
ctest --test-dir "$build" --output-on-failure

stage_dir=$(mktemp -d)
trap 'rm -rf "$stage_dir"' EXIT
cmake --install "$build" --prefix "$stage_dir"
"$stage_dir/bin/ecc-placeopt" --version
test -f "$stage_dir/share/ecc-placeopt/build-manifest.json"
