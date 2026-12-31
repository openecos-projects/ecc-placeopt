#!/usr/bin/env bash
# Build, test, stage, verify, and archive a standalone portable Linux release
# of ecc-placeopt (zero Python dependency, full DSO closure, no /nix/store RPATHs).
#
# Usage:
#   ./tools/package_release.sh [options]
#
# Options:
#   --build-dir <dir>       CMake build directory (default: build-release-cpu or build-release-cuda)
#   --dist-dir <dir>        Output directory for .tar.gz and .sha256 (default: dist)
#   --cuda                  Enable CUDA kernels (ECC_PLACEOPT_ENABLE_CUDA=ON)
#   --cuda-arch <arches>    CMAKE_CUDA_ARCHITECTURES when --cuda is set (default: 89)
#   --bundle-glibc          Force bundling glibc under lib/ecc-placeopt/glibc
#   --no-bundle-glibc       Disable bundling glibc (use on standard FHS Ubuntu/RHEL builders)
#   --skip-tests            Skip CTest execution before staging
#   -h, --help              Print this help message
#
# Environment variables:
#   Torch_DIR               <libtorch>/share/cmake/Torch
#   EccToolsPlaceopt_DIR    <ecc-tools-build>/EccToolsPlaceopt
#   CMAKE                   Override cmake executable
#   CTEST                   Override ctest executable
#   PATCHELF                Override patchelf executable
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
cuda=${CUDA:-0}
cuda_arch=${CMAKE_CUDA_ARCHITECTURES:-89}
build_dir=""
dist_dir="${DIST_DIR:-$repo/dist}"
bundle_glibc="auto"
run_tests=1

while [ $# -gt 0 ]; do
  case "$1" in
    --build-dir)
      build_dir="$2"
      shift 2
      ;;
    --dist-dir)
      dist_dir="$2"
      shift 2
      ;;
    --cuda)
      cuda=1
      shift
      ;;
    --cuda-arch)
      cuda_arch="$2"
      shift 2
      ;;
    --bundle-glibc)
      bundle_glibc="on"
      shift
      ;;
    --no-bundle-glibc)
      bundle_glibc="off"
      shift
      ;;
    --skip-tests)
      run_tests=0
      shift
      ;;
    -h|--help)
      sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "error: unknown option '$1'" >&2
      exit 2
      ;;
  esac
done

for commit_var in ECC_PLACEOPT_GIT_COMMIT ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT; do
  commit_value=${!commit_var:-}
  if [[ -n "$commit_value" && "$commit_value" != "unknown" && ! "$commit_value" =~ ^[0-9a-f]{40}$ ]]; then
    echo "error: $commit_var must be a 40-character lowercase hexadecimal commit SHA or 'unknown'" >&2
    exit 2
  fi
done

cmake_bin=${CMAKE:-}
if [ -z "$cmake_bin" ]; then
  for cand in "$(command -v cmake 2>/dev/null || true)" /usr/local/bin/cmake /usr/bin/cmake; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      cmake_bin="$cand"
      break
    fi
  done
fi
if [ -z "$cmake_bin" ]; then
  echo "error: cmake (>= 3.24) not found" >&2
  exit 2
fi

ctest_bin=${CTEST:-}
if [ -z "$ctest_bin" ]; then
  ctest_dir=$(dirname "$cmake_bin")
  if [ -x "$ctest_dir/ctest" ]; then
    ctest_bin="$ctest_dir/ctest"
  else
    ctest_bin=$(command -v ctest 2>/dev/null || true)
  fi
fi

patchelf_bin=${PATCHELF:-$(command -v patchelf 2>/dev/null || true)}
if [ -z "$patchelf_bin" ] && [ -f "$repo/build/CMakeCache.txt" ]; then
  patchelf_bin=$(grep -E '^PATCHELF_EXECUTABLE:' "$repo/build/CMakeCache.txt" | head -n1 | cut -d= -f2- || true)
fi
if [ -z "$patchelf_bin" ] || [ ! -x "$patchelf_bin" ]; then
  patchelf_bin=$(ls /nix/store/*-patchelf-*/bin/patchelf 2>/dev/null | head -n1 || true)
fi
if [ -z "$patchelf_bin" ] || [ ! -x "$patchelf_bin" ]; then
  echo "error: patchelf not found; install patchelf or set PATCHELF=/path/to/patchelf" >&2
  exit 2
fi

if [ -z "$build_dir" ]; then
  if [ "$cuda" = "1" ]; then
    build_dir="$repo/build-release-cuda"
  else
    build_dir="$repo/build-release-cpu"
  fi
fi

torch_dir=${Torch_DIR:-}
if [ -z "$torch_dir" ] && [ -f "$repo/build/CMakeCache.txt" ]; then
  torch_dir=$(grep -E '^Torch_DIR:' "$repo/build/CMakeCache.txt" | head -n1 | cut -d= -f2- || true)
fi
if [ -z "$torch_dir" ] && command -v python3 >/dev/null 2>&1; then
  torch_dir=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path + "/Torch")' 2>/dev/null || true)
fi
if [ -z "$torch_dir" ] || [ ! -d "$torch_dir" ]; then
  echo "error: set Torch_DIR to <libtorch>/share/cmake/Torch" >&2
  exit 2
fi

ecc_tools_dir=${EccToolsPlaceopt_DIR:-}
if [ -z "$ecc_tools_dir" ] && [ -f "$repo/build/CMakeCache.txt" ]; then
  ecc_tools_dir=$(grep -E '^EccToolsPlaceopt_DIR:' "$repo/build/CMakeCache.txt" | head -n1 | cut -d= -f2- || true)
fi
if [ -z "$ecc_tools_dir" ] || [ ! -d "$ecc_tools_dir" ]; then
  echo "error: set EccToolsPlaceopt_DIR to <ecc-tools-build>/EccToolsPlaceopt" >&2
  exit 2
fi

cxx_compiler=${CXX:-}
ninja_bin=$(command -v ninja 2>/dev/null || true)
if [ -f "$repo/build/CMakeCache.txt" ]; then
  if [ -z "$cxx_compiler" ]; then
    cxx_compiler=$(grep -E '^CMAKE_CXX_COMPILER:' "$repo/build/CMakeCache.txt" | head -n1 | cut -d= -f2- || true)
  fi
  if [ -z "$ninja_bin" ]; then
    ninja_bin=$(grep -E '^CMAKE_MAKE_PROGRAM:' "$repo/build/CMakeCache.txt" | head -n1 | cut -d= -f2- || true)
  fi
fi

# Auto-detect whether the active C++ toolchain or EccTools links against /nix/store glibc.
if [ "$bundle_glibc" = "auto" ]; then
  if printf '%s\n' "${cxx_compiler:-}" | grep -q '^/nix/store/' \
     || grep -q '/nix/store/' "$ecc_tools_dir/EccToolsPlaceoptConfig.cmake" 2>/dev/null; then
    bundle_glibc="on"
  else
    bundle_glibc="off"
  fi
fi

extra_cmake_args=()
if [ -n "$cxx_compiler" ] && [ -x "$cxx_compiler" ]; then
  extra_cmake_args+=("-DCMAKE_CXX_COMPILER=$cxx_compiler")
  c_compiler=$(printf '%s' "$cxx_compiler" | sed 's/g++$/gcc/; s/clang++$/clang/')
  if [ -x "$c_compiler" ]; then
    extra_cmake_args+=("-DCMAKE_C_COMPILER=$c_compiler")
  fi
fi
if [ -n "$ninja_bin" ] && [ -x "$ninja_bin" ]; then
  extra_cmake_args+=("-G" "Ninja" "-DCMAKE_MAKE_PROGRAM=$ninja_bin")
fi
if [ "$cuda" = "1" ]; then
  extra_cmake_args+=("-DECC_PLACEOPT_ENABLE_CUDA=ON" "-DCMAKE_CUDA_ARCHITECTURES=$cuda_arch")
else
  extra_cmake_args+=("-DECC_PLACEOPT_ENABLE_CUDA=OFF")
fi

if [ -n "${ECC_PLACEOPT_ABC_SOURCE_DIR:-}" ]; then
  extra_cmake_args+=("-DECC_PLACEOPT_ABC_SOURCE_DIR=$ECC_PLACEOPT_ABC_SOURCE_DIR")
fi

if [[ -n "${ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT:-}" && "$ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT" != "unknown" ]]; then
  extra_cmake_args+=("-DECC_PLACEOPT_ECCTOOLS_GIT_COMMIT=$ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT")
else
  # Clear any cached override so CMake can resolve the current ecc-tools commit.
  extra_cmake_args+=("-DECC_PLACEOPT_ECCTOOLS_GIT_COMMIT=")
fi

git_commit=${ECC_PLACEOPT_GIT_COMMIT:-}
if [[ -z "$git_commit" || "$git_commit" == "unknown" ]]; then
  git_commit="$(git -c "safe.directory=$repo" -C "$repo" rev-parse --verify 'HEAD^{commit}' 2>/dev/null || true)"
  if [[ ! "$git_commit" =~ ^[0-9a-f]{40}$ ]]; then
    if [[ "${GITHUB_SHA:-}" =~ ^[0-9a-f]{40}$ ]]; then
      git_commit="$GITHUB_SHA"
    else
      git_commit="unknown"
    fi
  fi
fi

echo "==> Configuring standalone release in $build_dir (CUDA=$cuda, BUNDLE_GLIBC=$bundle_glibc, commit=${git_commit:0:7})"
"$cmake_bin" -S "$repo" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DECC_PLACEOPT_GIT_COMMIT="$git_commit" \
  -DTorch_DIR="$torch_dir" \
  -DEccToolsPlaceopt_DIR="$ecc_tools_dir" \
  -DPATCHELF_EXECUTABLE="$patchelf_bin" \
  -DECC_PLACEOPT_BUILD_DEV_TOOLS=OFF \
  -DECC_PLACEOPT_BUNDLE_RUNTIME=ON \
  -DECC_PLACEOPT_BUNDLE_GLIBC=$([ "$bundle_glibc" = "on" ] && echo ON || echo OFF) \
  -DECC_PLACEOPT_STRICT_PORTABLE=ON \
  "${extra_cmake_args[@]}"

echo "==> Building ecc-placeopt"
"$cmake_bin" --build "$build_dir" -j "$(nproc)"

if [ "$run_tests" = "1" ]; then
  echo "==> Running CTest verification suite"
  "$ctest_bin" --test-dir "$build_dir" --output-on-failure -j "$(nproc)"
fi

version=$(sed -n 's/^project(ecc-placeopt VERSION \([0-9A-Za-z._-]*\).*/\1/p' "$repo/CMakeLists.txt")
arch=$(uname -m)
flavor=$([ "$cuda" = "1" ] && echo "cuda" || echo "cpu")
pkg_name="ecc-placeopt-v${version}-linux-${arch}-${flavor}"

stage_root=$(mktemp -d)
trap 'rm -rf "$stage_root"' EXIT
stage_pkg="$stage_root/$pkg_name"

echo "==> Installing and auditing standalone layout at $stage_pkg"
"$cmake_bin" --install "$build_dir" --prefix "$stage_pkg"

echo "==> Running clean-environment smoke verification"
ver_out=$(env -i PATH=/usr/bin:/bin "$stage_pkg/bin/ecc-placeopt" --version)
echo "    $ver_out"
case "$ver_out" in
  "ecc-placeopt $version "*) ;;
  *)
    echo "error: unexpected --version output: $ver_out" >&2
    exit 1
    ;;
esac
if [[ "$git_commit" != "unknown" && ( "$ver_out" != *"(${git_commit},"* || "$ver_out" == *"(unknown,"* ) ]]; then
  echo "error: expected commit $git_commit in --version output: $ver_out" >&2
  exit 1
fi
help_out=$(env -i PATH=/usr/bin:/bin "$stage_pkg/bin/ecc-placeopt" --help)
case "$help_out" in
  *"unified_flow"*"--captbl"*) ;;
  *)
    echo "error: --help output missing expected unified_flow/--captbl options" >&2
    exit 1
    ;;
esac

for required_rel in \
  "share/ecc-placeopt/build-manifest.json" \
  "share/ecc-placeopt/licenses/LICENSE" \
  "share/ecc-placeopt/licenses/NOTICE" \
  "share/ecc-placeopt/licenses/LICENSE.flute" \
  "share/ecc-placeopt/flute/lut.ICCAD2015/POWV9.dat" \
  "share/ecc-placeopt/flute/lut.ICCAD2015/POST9.dat" \
  "share/ecc-placeopt/xplace/flute/POWV9.dat" \
  "share/ecc-placeopt/xplace/flute/POST9.dat"; do
  if [ ! -f "$stage_pkg/$required_rel" ]; then
    echo "error: missing required release file: $required_rel" >&2
    exit 1
  fi
done

mkdir -p "$dist_dir"
archive_path="$dist_dir/${pkg_name}.tar.gz"
sha_path="${archive_path}.sha256"

echo "==> Creating archive $archive_path"
tar -C "$stage_root" -czf "$archive_path" "$pkg_name"
(
  cd "$dist_dir"
  sha256sum "${pkg_name}.tar.gz" > "${pkg_name}.tar.gz.sha256"
)
echo "==> Release archive ready:"
cat "$sha_path"
