cmake_minimum_required(VERSION 3.24)
project(ecc-placeopt VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ECC_PLACEOPT_ENABLE_CUDA "Build the CUDA kernels" OFF)
option(ECC_PLACEOPT_BUILD_TESTS "Build the CTest suite" ON)
option(ECC_PLACEOPT_BUILD_DEV_TOOLS "Build internal baseline comparison and evaluation tools" OFF)
option(ECC_PLACEOPT_BUNDLE_RUNTIME "Bundle LibTorch and non-system runtime shared libraries into lib/ecc-placeopt on install" OFF)
option(ECC_PLACEOPT_BUNDLE_GLIBC "Bundle glibc loader and core libraries under lib/ecc-placeopt/glibc for standalone non-Nix Linux portability" OFF)
option(ECC_PLACEOPT_STRICT_PORTABLE "Fail install if ELF interpreter or RPATH references /nix/store or build directories" OFF)
set(ECC_PLACEOPT_ABC_SOURCE_DIR "" CACHE PATH "Path to pure upstream ABC source tree (defaults to thirdparty/abc if present)")
set(ECC_TOOLS_SOURCE_DIR "" CACHE PATH "Optional path to ecc-tools source tree for joint add_subdirectory build (BUILD_PYTHON=OFF)")

include(GNUInstallDirs)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

function(_ecc_placeopt_git_commit source_dir output)
  execute_process(
    COMMAND git -c "safe.directory=${source_dir}" -C "${source_dir}" rev-parse --verify "HEAD^{commit}"
    OUTPUT_VARIABLE _git_rev
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE _git_rc)
  if(_git_rc EQUAL 0 AND _git_rev)
    set(${output} "${_git_rev}" PARENT_SCOPE)
  else()
    set(${output} "unknown" PARENT_SCOPE)
  endif()
endfunction()

set(ECC_PLACEOPT_GIT_COMMIT "" CACHE STRING "Optional ecc-placeopt git commit override for non-git source trees")
if(NOT ECC_PLACEOPT_GIT_COMMIT OR ECC_PLACEOPT_GIT_COMMIT STREQUAL "unknown")
  _ecc_placeopt_git_commit("${CMAKE_CURRENT_SOURCE_DIR}" ECC_PLACEOPT_GIT_COMMIT)
endif()
find_program(PATCHELF_EXECUTABLE patchelf
  HINTS
    "$ENV{HOME}/.nix-profile/bin"
    "/nix/var/nix/profiles/default/bin"
    "/usr/bin"
    "/bin")

# Torch's CUDA package adds its own -gencode flags before our kernel targets
# exist. Keep them consistent with an explicit CMake architecture selection;
# otherwise its broad wheel defaults also compile obsolete SM50 targets that
# do not provide the double atomicAdd used by the upstream kernels.
set(ECC_PLACEOPT_CUDA_ARCH_SUMMARY "")
if(ECC_PLACEOPT_ENABLE_CUDA)
  if(DEFINED ENV{TORCH_CUDA_ARCH_LIST} AND NOT "$ENV{TORCH_CUDA_ARCH_LIST}" STREQUAL "")
    set(ECC_PLACEOPT_CUDA_ARCH_SUMMARY "$ENV{TORCH_CUDA_ARCH_LIST}")
  elseif(CMAKE_CUDA_ARCHITECTURES)
    set(ECC_PLACEOPT_CUDA_ARCH_SUMMARY "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
endif()
if(ECC_PLACEOPT_ENABLE_CUDA AND CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{TORCH_CUDA_ARCH_LIST})
  set(_torch_cuda_arches "")
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_arch MATCHES "^([0-9]+)([0-9])([a-z]?)(-real|-virtual)?$")
      list(APPEND _torch_cuda_arches "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}${CMAKE_MATCH_3}")
    elseif(_arch STREQUAL "native")
      list(APPEND _torch_cuda_arches Auto)
    endif()
  endforeach()
  if(_torch_cuda_arches)
    set(ENV{TORCH_CUDA_ARCH_LIST} "${_torch_cuda_arches}")
  endif()
endif()

# LibTorch: point Torch_DIR (or CMAKE_PREFIX_PATH) at the C++ distribution,
# e.g. $(python -c 'import torch; print(torch.utils.cmake_prefix_path)')/Torch.
# Only the C++ libraries are used; nothing here looks for Python.
find_package(Torch REQUIRED)
find_package(Boost REQUIRED)
find_package(OpenMP REQUIRED)
find_package(ZLIB REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(CAIRO REQUIRED IMPORTED_TARGET cairo)

# ECC-Tools native design I/O + iECO:
#   Dev mode:     -DECC_TOOLS_SOURCE_DIR=/path/to/ecc-tools (joint add_subdirectory build, BUILD_PYTHON=OFF)
#   Release mode: -DEccToolsPlaceopt_DIR=/path/to/ecc-tools/build-native/EccToolsPlaceopt
set(ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT "" CACHE STRING "Optional ecc-tools git commit override for non-git source trees")
set(ECC_PLACEOPT_OPENSTA_LINKED OFF)
set(ECC_PLACEOPT_OPENSTA_LICENSE "")
if(ECC_TOOLS_SOURCE_DIR AND EXISTS "${ECC_TOOLS_SOURCE_DIR}/CMakeLists.txt")
  set(BUILD_PYTHON OFF CACHE BOOL "Disable Python bindings in ecc-tools joint build" FORCE)
  add_subdirectory("${ECC_TOOLS_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/ecc-tools" EXCLUDE_FROM_ALL)
  if(NOT TARGET EccTools::placeopt_native AND TARGET ecc_placeopt_native)
    add_library(EccTools::placeopt_native ALIAS ecc_placeopt_native)
  endif()
  if(NOT TARGET EccTools::ieco AND TARGET ieco)
    add_library(EccTools::ieco ALIAS ieco)
  endif()
  if(NOT ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT OR ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT STREQUAL "unknown")
    _ecc_placeopt_git_commit("${ECC_TOOLS_SOURCE_DIR}" ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT)
  endif()
  get_directory_property(_tools_opensta DIRECTORY "${ECC_TOOLS_SOURCE_DIR}" DEFINITION IECO_HAS_OPENSTA)
  if(IECO_HAS_OPENSTA OR _tools_opensta)
    set(ECC_PLACEOPT_OPENSTA_LINKED ON)
    if(IECO_OPENSTA_SOURCE_DIR AND EXISTS "${IECO_OPENSTA_SOURCE_DIR}/LICENSE")
      set(ECC_PLACEOPT_OPENSTA_LICENSE "${IECO_OPENSTA_SOURCE_DIR}/LICENSE")
    elseif(EXISTS "${ECC_TOOLS_SOURCE_DIR}/src/third_party/OpenSTA/LICENSE")
      set(ECC_PLACEOPT_OPENSTA_LICENSE "${ECC_TOOLS_SOURCE_DIR}/src/third_party/OpenSTA/LICENSE")
    endif()
  endif()
  message(STATUS "ECC-Tools joint source build enabled from ${ECC_TOOLS_SOURCE_DIR}")
else()
  find_package(EccToolsPlaceopt REQUIRED)
  if((NOT ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT OR ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT STREQUAL "unknown")
     AND DEFINED EccToolsPlaceopt_GIT_COMMIT AND NOT "${EccToolsPlaceopt_GIT_COMMIT}" STREQUAL "")
    set(ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT "${EccToolsPlaceopt_GIT_COMMIT}")
  endif()
  if(EccToolsPlaceopt_OPENSTA_ENABLED)
    set(ECC_PLACEOPT_OPENSTA_LINKED ON)
    if(DEFINED EccToolsPlaceopt_OPENSTA_LICENSE AND EXISTS "${EccToolsPlaceopt_OPENSTA_LICENSE}")
      set(ECC_PLACEOPT_OPENSTA_LICENSE "${EccToolsPlaceopt_OPENSTA_LICENSE}")
    endif()
  endif()
endif()
if(NOT ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT)
  set(ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT "unknown")
endif()
if(DEFINED EccToolsPlaceopt_API_VERSION)
  set(ECC_PLACEOPT_ECCTOOLS_API_VERSION "${EccToolsPlaceopt_API_VERSION}")
else()
  set(ECC_PLACEOPT_ECCTOOLS_API_VERSION 2)
endif()

if(ECC_PLACEOPT_ENABLE_CUDA)
  # Kernels include c10/cuda headers, which only a CUDA build of LibTorch ships.
  if(NOT EXISTS "${TORCH_INSTALL_PREFIX}/include/c10/cuda/impl/cuda_cmake_macros.h")
    message(FATAL_ERROR "ECC_PLACEOPT_ENABLE_CUDA=ON needs a CUDA build of LibTorch; "
                        "${TORCH_INSTALL_PREFIX} is CPU-only")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

# torch 2.11 dropped the pre-C++11 ABI, so TorchConfig no longer sets
# _GLIBCXX_USE_CXX11_ABI; refuse a LibTorch that still asks for the old one.
if(TORCH_CXX_FLAGS MATCHES "_GLIBCXX_USE_CXX11_ABI=0")
  message(FATAL_ERROR "LibTorch uses the pre-C++11 ABI (TORCH_CXX_FLAGS='${TORCH_CXX_FLAGS}')")
endif()
string(REPLACE "." ";" _torch_version "${Torch_VERSION}")
list(GET _torch_version 0 Torch_VERSION_MAJOR)
list(GET _torch_version 1 Torch_VERSION_MINOR)
message(STATUS "LibTorch ${Torch_VERSION} at ${TORCH_INSTALL_PREFIX}")

include(EccPlaceoptKernels)

add_subdirectory(thirdparty)
add_subdirectory(src)
add_subdirectory(app)

if(ECC_PLACEOPT_BUILD_TESTS)
  enable_testing()
  add_test(NAME no_private_idb_includes
    COMMAND "${CMAKE_COMMAND}" "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}"
            -P "${PROJECT_SOURCE_DIR}/cmake/CheckNoPrivateIdbIncludes.cmake")
  add_subdirectory(tests)
endif()

# Install DreamPlace ICCAD2015 and Xplace GPUGR FLUTE lookup tables separately
# (their binary contents differ).
install(
  FILES
    "${PROJECT_SOURCE_DIR}/thirdparty/flute/lut.ICCAD2015/POWV9.dat"
    "${PROJECT_SOURCE_DIR}/thirdparty/flute/lut.ICCAD2015/POST9.dat"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/ecc-placeopt/flute/lut.ICCAD2015")
install(
  FILES
    "${PROJECT_SOURCE_DIR}/thirdparty/xplace/thirdparty/flute/POWV9.dat"
    "${PROJECT_SOURCE_DIR}/thirdparty/xplace/thirdparty/flute/POST9.dat"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/ecc-placeopt/xplace/flute")
install(
  FILES
    "${PROJECT_SOURCE_DIR}/LICENSE"
    "${PROJECT_SOURCE_DIR}/NOTICE"
    "${PROJECT_SOURCE_DIR}/thirdparty/README.md"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/ecc-placeopt/licenses")
install(
  FILES
    "${PROJECT_SOURCE_DIR}/thirdparty/flute/LICENSE"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/ecc-placeopt/licenses"
  RENAME "LICENSE.flute")

get_target_property(ECC_PLACEOPT_ECCTOOLS_LINK_LIBS EccTools::placeopt_native INTERFACE_LINK_LIBRARIES)
if(NOT ECC_PLACEOPT_ECCTOOLS_LINK_LIBS)
  set(ECC_PLACEOPT_ECCTOOLS_LINK_LIBS "")
elseif(ECC_PLACEOPT_ECCTOOLS_LINK_LIBS MATCHES "OpenSTA")
  set(ECC_PLACEOPT_OPENSTA_LINKED ON)
  if(NOT ECC_PLACEOPT_OPENSTA_LICENSE AND DEFINED EccToolsPlaceopt_OPENSTA_LICENSE AND EXISTS "${EccToolsPlaceopt_OPENSTA_LICENSE}")
    set(ECC_PLACEOPT_OPENSTA_LICENSE "${EccToolsPlaceopt_OPENSTA_LICENSE}")
  endif()
endif()

# Use the same source selection as thirdparty, including the vendored fallback.
get_directory_property(_abc_src_dir DIRECTORY thirdparty DEFINITION _abc_src_dir)
set(ECC_PLACEOPT_ABC_COMMIT "none")
if(_abc_src_dir AND EXISTS "${_abc_src_dir}/CMakeLists.txt")
  set(ECC_PLACEOPT_ABC_COMMIT "unknown")
  # Git would otherwise report the parent placeopt revision for a vendored copy.
  if(EXISTS "${_abc_src_dir}/.git")
    _ecc_placeopt_git_commit("${_abc_src_dir}" ECC_PLACEOPT_ABC_COMMIT)
  endif()
  if(ECC_PLACEOPT_ABC_COMMIT STREQUAL "unknown" AND EXISTS "${_abc_src_dir}/.gitcommit")
    file(STRINGS "${_abc_src_dir}/.gitcommit" _abc_rev LIMIT_COUNT 1)
    string(STRIP "${_abc_rev}" _abc_rev)
    if(_abc_rev)
      set(ECC_PLACEOPT_ABC_COMMIT "${_abc_rev}")
    endif()
  endif()
endif()

set(_install_pkg_cfg "${CMAKE_BINARY_DIR}/InstallPackageConfig.cmake")
configure_file(
  "${PROJECT_SOURCE_DIR}/cmake/InstallPackageConfig.cmake.in"
  "${_install_pkg_cfg}"
  @ONLY)
install(CODE "
  set(ECC_PLACEOPT_INSTALL_CONFIG_FILE \"${_install_pkg_cfg}\")
  include(\"${PROJECT_SOURCE_DIR}/cmake/InstallPackage.cmake\")
")
