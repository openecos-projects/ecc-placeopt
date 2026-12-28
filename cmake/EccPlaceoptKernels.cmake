# Build the standalone operator kernel modules listed in src/ops/modules.txt.
#
# Each upstream Python extension module becomes one static library with the
# same name and the same sources and per-file flags. Upstream modules were
# separate shared objects, so variants of one op (cpp/atomic/merged, ...)
# define the same functions; they are kept as separate libraries and are not
# linked into one binary together. ecc_placeopt_kernels lists them so the build
# compiles every one; which variant a later C++ op wrapper links is decided when
# that op is migrated (docs/kernels.md).

set(ECC_PLACEOPT_KERNEL_MODULES "")

# Upstream built every extension module through pybind11_add_module, which
# adds -flto (-fno-fat-lto-objects). Some kernels depend on it: e.g.
# greedy_legalize.cpp calls greedyLegalizationCPU<T>, which is only
# instantiated implicitly in greedy_legalize_cpu.cpp and has no out-of-line
# copy without LTO. utility_cxx was a plain static library upstream and is
# built without LTO here too.
include(CheckIPOSupported)
check_ipo_supported(RESULT ECC_PLACEOPT_KERNEL_LTO OUTPUT _ipo_output LANGUAGES CXX)
if(NOT ECC_PLACEOPT_KERNEL_LTO)
  message(FATAL_ERROR "the kernel modules need LTO as in the upstream build: ${_ipo_output}")
endif()

function(_ecc_placeopt_kernel_dep target dep)
  if(dep STREQUAL "utility")
    get_target_property(device ${target} ECC_PLACEOPT_KERNEL_DEVICE)
    if(device STREQUAL "cuda")
      target_link_libraries(${target} PUBLIC utility_cuda_cxx)
    else()
      target_link_libraries(${target} PUBLIC utility_cxx)
    endif()
  elseif(dep STREQUAL "openmp")
    target_link_libraries(${target} PUBLIC OpenMP::OpenMP_CXX)
  elseif(dep STREQUAL "cairo")
    target_link_libraries(${target} PUBLIC PkgConfig::CAIRO)
    target_compile_definitions(${target} PRIVATE DRAWPLACE=1)
  elseif(dep STREQUAL "lemon")
    target_link_libraries(${target} PUBLIC ecc_placeopt_lemon limbo)
    # Vendored LEMON 1.3.1 uses std::allocator::construct/destroy (removed in C++20).
    set_target_properties(${target} PROPERTIES CXX_STANDARD 17)
  elseif(dep STREQUAL "munkres")
    target_link_libraries(${target} PUBLIC munkres)
  elseif(dep STREQUAL "flute")
    target_link_libraries(${target} PUBLIC ecc_placeopt_flute)
  elseif(dep STREQUAL "curand")
    target_link_libraries(${target} PUBLIC CUDA::curand)
  else()
    # another module of the same op, e.g. dct_dst_kernel_cuda
    target_link_libraries(${target} PUBLIC ${dep})
  endif()
endfunction()

function(ecc_placeopt_add_kernels manifest ops_dir)
  file(STRINGS ${manifest} lines)
  set(modules "")
  set(excluded "")
  foreach(line IN LISTS lines)
    if(line MATCHES "^#" OR line STREQUAL "")
      continue()
    endif()
    string(REPLACE "|" ";" fields "${line}")
    list(TRANSFORM fields STRIP)
    list(GET fields 0 name)
    list(GET fields 1 op)
    list(GET fields 2 device)
    list(GET fields 3 status)
    list(GET fields 4 deps)
    list(GET fields 5 sources)
    if(status STREQUAL "excluded")
      list(APPEND excluded ${name})
      continue()
    endif()
    if(device STREQUAL "cuda" AND NOT ECC_PLACEOPT_ENABLE_CUDA)
      continue()
    endif()

    separate_arguments(sources UNIX_COMMAND "${sources}")
    set(files "")
    foreach(source IN LISTS sources)
      set(option "")
      if(source MATCHES "^(.*)\\[(.*)\\]$")
        set(source ${CMAKE_MATCH_1})
        set(option ${CMAKE_MATCH_2})
      endif()
      if(source MATCHES "\\*")
        file(GLOB matched ${ops_dir}/${op}/${source})
      else()
        set(matched ${ops_dir}/${op}/${source})
      endif()
      if(option STREQUAL "fp-contract-off")
        set_source_files_properties(${matched} PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
      elseif(option STREQUAL "no-fmad")
        set_source_files_properties(${matched} PROPERTIES COMPILE_OPTIONS "--fmad=false")
      endif()
      list(APPEND files ${matched})
    endforeach()

    add_library(${name} STATIC ${files})
    set_property(TARGET ${name} PROPERTY ECC_PLACEOPT_KERNEL_DEVICE ${device})
    target_include_directories(${name} PUBLIC ${ops_dir})
    target_link_libraries(${name} PUBLIC torch)
    if(device STREQUAL "cuda")
      target_link_libraries(${name} PUBLIC CUDA::cudart)
      # Upstream extensions lived in separate DSOs. Keep their identically
      # named CPU/CUDA entry points distinct in the standalone executable,
      # without changing any vendored kernel source.
      target_compile_definitions(${name} PRIVATE DreamPlace=DreamPlaceCuda)
      set_property(TARGET ${name} PROPERTY CUDA_STANDARD 17)
      # Upstream compiled independent_set_matching_cuda with
      # CUDA_SEPARABLE_COMPILATION ON (device-side kernel launches).
      if(name STREQUAL "independent_set_matching_cuda")
        set_target_properties(${name} PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
      endif()
    endif()
    target_compile_definitions(${name} PRIVATE
      TORCH_VERSION_MAJOR=${Torch_VERSION_MAJOR}
      TORCH_VERSION_MINOR=${Torch_VERSION_MINOR}
      ENABLE_CUDA=$<BOOL:${ECC_PLACEOPT_ENABLE_CUDA}>)
    if(NOT deps STREQUAL "-")
      separate_arguments(deps UNIX_COMMAND "${deps}")
      foreach(dep IN LISTS deps)
        _ecc_placeopt_kernel_dep(${name} ${dep})
      endforeach()
    endif()
    if(NOT name STREQUAL "utility_cxx")
      list(APPEND modules ${name})
      set_property(TARGET ${name} PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
    endif()
  endforeach()
  if(ECC_PLACEOPT_ENABLE_CUDA)
    get_target_property(utility_sources utility_cxx SOURCES)
    add_library(utility_cuda_cxx STATIC ${utility_sources})
    target_include_directories(utility_cuda_cxx PUBLIC ${ops_dir})
    target_link_libraries(utility_cuda_cxx PUBLIC torch)
    target_compile_definitions(utility_cuda_cxx PRIVATE DreamPlace=DreamPlaceCuda
      TORCH_VERSION_MAJOR=${Torch_VERSION_MAJOR} TORCH_VERSION_MINOR=${Torch_VERSION_MINOR}
      ENABLE_CUDA=1)
  endif()
  set(ECC_PLACEOPT_KERNEL_MODULES ${modules} PARENT_SCOPE)
  list(LENGTH modules built)
  list(LENGTH excluded skipped)
  message(STATUS "ecc-placeopt kernels: ${built} modules built, ${skipped} excluded (pybind-typed): ${excluded}")
endfunction()
