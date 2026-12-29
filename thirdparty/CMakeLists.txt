# Third-party code used by the kernels; see README.md for provenance.

# FLUTE: Steiner tree lookup tables (Python-era CMake built it the same way).
add_library(ecc_placeopt_flute STATIC flute/flute.cpp)
target_include_directories(ecc_placeopt_flute PUBLIC flute)

# munkres: Apache-2.0 linear assignment header for hungarian_cpu.h (independent_set_matching).
add_library(munkres INTERFACE)
target_include_directories(munkres INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/lap)

# LEMON 1.3.1 core from the vendored Limbo subset. lemon/config.h is generated
# with the same settings the upstream Limbo CMake uses (no LP/MIP backends).
set(LEMON_DIR ${CMAKE_CURRENT_SOURCE_DIR}/Limbo/limbo/thirdparty/lemon)
set(LEMON_VERSION 1.3.1)
set(LEMON_HAVE_LONG_LONG 1)
set(LEMON_USE_PTHREAD 1)
configure_file(${LEMON_DIR}/lemon/config.h.in ${CMAKE_CURRENT_BINARY_DIR}/lemon_config/lemon/config.h)
add_library(ecc_placeopt_lemon STATIC
  ${LEMON_DIR}/lemon/arg_parser.cc
  ${LEMON_DIR}/lemon/base.cc
  ${LEMON_DIR}/lemon/color.cc
  ${LEMON_DIR}/lemon/lp_base.cc
  ${LEMON_DIR}/lemon/lp_skeleton.cc
  ${LEMON_DIR}/lemon/random.cc
  ${LEMON_DIR}/lemon/bits/windows.cc)
target_include_directories(ecc_placeopt_lemon PUBLIC ${LEMON_DIR} ${CMAKE_CURRENT_BINARY_DIR}/lemon_config)

# Limbo DualMinCostFlow (macro_legalize). Solvers.h still pulls in Limbo's LP
# parser database, so the bison/flex parser is built as upstream does.
find_package(BISON 3.3 REQUIRED)
find_package(FLEX REQUIRED)
set(LPPARSER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/Limbo/limbo/parsers/lp/bison)
set(LPPARSER_OUT ${CMAKE_CURRENT_BINARY_DIR}/lpparser)
file(MAKE_DIRECTORY ${LPPARSER_OUT})
BISON_TARGET(LpParser ${LPPARSER_DIR}/LpParser.yy ${LPPARSER_OUT}/LpParser.cc
  DEFINES_FILE ${LPPARSER_OUT}/LpParser.h)
FLEX_TARGET(LpLexer ${LPPARSER_DIR}/LpScanner.ll ${LPPARSER_OUT}/LpScanner.cc)
ADD_FLEX_BISON_DEPENDENCY(LpLexer LpParser)
add_library(lpparser STATIC ${LPPARSER_DIR}/LpDriver.cc ${BISON_LpParser_OUTPUTS} ${FLEX_LpLexer_OUTPUTS})
target_include_directories(lpparser
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/Limbo
  PRIVATE ${LPPARSER_DIR} ${LPPARSER_OUT} ${FLEX_INCLUDE_DIRS})

add_library(limbo INTERFACE)
target_include_directories(limbo INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/Limbo)
target_link_libraries(limbo INTERFACE ecc_placeopt_lemon lpparser)

# nlohmann/json 3.10.3 (header only), copied from ECC-Tools src/third_party/json.
add_library(nlohmann_json INTERFACE)
target_include_directories(nlohmann_json INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/json)
add_subdirectory(xplace)

# Pure upstream ABC (libabc.a, zero OpenROAD dependency) for in-memory cone resynthesis.
set(_abc_src_dir "${ECC_PLACEOPT_ABC_SOURCE_DIR}")
if(NOT _abc_src_dir AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/abc/CMakeLists.txt")
  set(_abc_src_dir "${CMAKE_CURRENT_SOURCE_DIR}/abc")
endif()
if(_abc_src_dir AND EXISTS "${_abc_src_dir}/CMakeLists.txt")
  message(STATUS "Building standalone ABC from ${_abc_src_dir}")
  set(READLINE_FOUND FALSE CACHE BOOL "Disable readline in standalone ABC" FORCE)
  set(ABC_SKIP_TESTS ON CACHE BOOL "Skip ABC unit tests (avoids FetchContent download)" FORCE)
  set(ABC_USE_NAMESPACE "abc" CACHE STRING "ABC C++ namespace" FORCE)
  set(ABC_USE_STDINT_H 1 CACHE STRING "Use stdint.h in ABC" FORCE)
  add_subdirectory("${_abc_src_dir}" "${CMAKE_CURRENT_BINARY_DIR}/abc" EXCLUDE_FROM_ALL)
  if(TARGET libabc-pic)
    set(_abc_target libabc-pic)
  elseif(TARGET libabc)
    set(_abc_target libabc)
  else()
    set(_abc_target "")
  endif()
  if(_abc_target)
    target_compile_options(${_abc_target} PRIVATE -w)
    # Prevent upstream/Yosys ABC PUBLIC flags (e.g. -std=c++17, -fno-exceptions, -fpermissive)
    # from leaking into C++20 ecc-placeopt targets while keeping macro definitions intact.
    get_target_property(_abc_iface_opts ${_abc_target} INTERFACE_COMPILE_OPTIONS)
    if(_abc_iface_opts)
      set(_abc_clean_opts "")
      foreach(_opt IN LISTS _abc_iface_opts)
        if(_opt MATCHES "^-D")
          list(APPEND _abc_clean_opts "${_opt}")
        endif()
      endforeach()
      set_target_properties(${_abc_target} PROPERTIES INTERFACE_COMPILE_OPTIONS "${_abc_clean_opts}")
    endif()
    add_library(ecc_abc INTERFACE)
    target_link_libraries(ecc_abc INTERFACE ${_abc_target})
    target_include_directories(ecc_abc INTERFACE "${_abc_src_dir}/src")
    target_compile_definitions(ecc_abc INTERFACE ABC_NAMESPACE=abc ABC_USE_STDINT_H=1)
  endif()
endif()
