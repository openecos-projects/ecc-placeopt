# Post-install runtime library packaging, RPATH sanitization, Python-free audit,
# portable distribution audit, and build-manifest.json generation for ecc-placeopt.
cmake_policy(VERSION 3.24)

if(NOT ECC_PLACEOPT_INSTALL_CONFIG_FILE OR NOT EXISTS "${ECC_PLACEOPT_INSTALL_CONFIG_FILE}")
  message(FATAL_ERROR "ECC_PLACEOPT_INSTALL_CONFIG_FILE is missing: '${ECC_PLACEOPT_INSTALL_CONFIG_FILE}'")
endif()
include("${ECC_PLACEOPT_INSTALL_CONFIG_FILE}")

if(ECC_PLACEOPT_BUNDLE_GLIBC AND NOT ECC_PLACEOPT_BUNDLE_RUNTIME)
  set(ECC_PLACEOPT_BUNDLE_RUNTIME ON)
endif()

set(_dest_prefix "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}")
get_filename_component(_dest_prefix "${_dest_prefix}" ABSOLUTE)
get_filename_component(_raw_prefix "${CMAKE_INSTALL_PREFIX}" ABSOLUTE)

macro(_ecc_normalize_install_dir var_name)
  if(IS_ABSOLUTE "${${var_name}}")
    file(RELATIVE_PATH ${var_name} "${_raw_prefix}" "${${var_name}}")
  endif()
endmacro()
_ecc_normalize_install_dir(ECC_PLACEOPT_INSTALL_BINDIR)
_ecc_normalize_install_dir(ECC_PLACEOPT_INSTALL_LIBDIR)
_ecc_normalize_install_dir(ECC_PLACEOPT_INSTALL_LIBEXECDIR)
_ecc_normalize_install_dir(ECC_PLACEOPT_INSTALL_DATADIR)

set(_pkg_libdir "${_dest_prefix}/${ECC_PLACEOPT_INSTALL_LIBDIR}/ecc-placeopt")
set(_pkg_glibc_dir "${_pkg_libdir}/glibc")
set(_pkg_datadir "${_dest_prefix}/${ECC_PLACEOPT_INSTALL_DATADIR}/ecc-placeopt")
file(MAKE_DIRECTORY "${_pkg_libdir}" "${_pkg_datadir}")

if(ECC_PLACEOPT_ENABLE_CUDA OR ECC_PLACEOPT_BUNDLE_GLIBC)
  set(_elf_relpath "${ECC_PLACEOPT_INSTALL_LIBEXECDIR}/ecc-placeopt/ecc-placeopt")
  set(_entry_relpath "${ECC_PLACEOPT_INSTALL_BINDIR}/ecc-placeopt")
else()
  set(_elf_relpath "${ECC_PLACEOPT_INSTALL_BINDIR}/ecc-placeopt")
  set(_entry_relpath "${_elf_relpath}")
endif()
set(_elf "${_dest_prefix}/${_elf_relpath}")
if(NOT EXISTS "${_elf}")
  message(FATAL_ERROR "Installed ELF not found at ${_elf}")
endif()

get_filename_component(_elf_dir "${_elf}" DIRECTORY)
file(RELATIVE_PATH _rel_to_pkg_lib "${_elf_dir}" "${_pkg_libdir}")
file(RELATIVE_PATH _rel_to_std_lib "${_elf_dir}" "${_dest_prefix}/${ECC_PLACEOPT_INSTALL_LIBDIR}")
set(_origin_rpaths "\$ORIGIN/${_rel_to_pkg_lib}" "\$ORIGIN/${_rel_to_std_lib}")

macro(_ecc_copy_shared_obj_into dst_dir src_file dst_name)
  get_filename_component(_real_src "${src_file}" REALPATH)
  set(_dst_path "${dst_dir}/${dst_name}")
  if(NOT EXISTS "${_dst_path}")
    message(STATUS "Bundling runtime library: ${_dst_path}")
    file(COPY_FILE "${_real_src}" "${_dst_path}")
  endif()
  file(CHMOD "${_dst_path}"
    PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
endmacro()

macro(_ecc_copy_shared_obj src_file dst_name)
  _ecc_copy_shared_obj_into("${_pkg_libdir}" "${src_file}" "${dst_name}")
endmacro()

# 1. Resolve patchelf and the ELF's actual dynamic linker up front so both
# build-tree library packaging, runtime bundling, and post-install verification
# query the exact loader used by the kernel (critical when building with a Nix
# glibc interpreter on an FHS host).
set(_patchelf "${ECC_PLACEOPT_PATCHELF}")
if(NOT _patchelf OR NOT EXISTS "${_patchelf}")
  unset(_patchelf CACHE)
  find_program(_patchelf patchelf
    HINTS
      "$ENV{HOME}/.nix-profile/bin"
      "/nix/var/nix/profiles/default/bin"
      "/usr/bin"
      "/bin")
endif()
if(UNIX AND NOT APPLE AND (NOT _patchelf OR NOT EXISTS "${_patchelf}"))
  message(FATAL_ERROR "patchelf is required on Linux to sanitize installed RPATHs")
endif()

set(_pt_interp "")
set(_nix_glibc_dir "")
if(_patchelf)
  execute_process(
    COMMAND "${_patchelf}" --print-interpreter "${_elf}"
    OUTPUT_VARIABLE _pt_interp
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _interp_rc)
  if(_interp_rc EQUAL 0 AND _pt_interp MATCHES "^(/nix/store/[^/]+/lib)/ld-linux")
    set(_nix_glibc_dir "${CMAKE_MATCH_1}")
  endif()
endif()
if(_pt_interp AND EXISTS "${_pt_interp}")
  set(_ld_list_cmd "${_pt_interp}" "--list")
else()
  set(_ld_list_cmd "ldd")
endif()

# PEP 600 / manylinux_2_34 host baseline runtime libraries (glibc core + libgcc_s.so).
# libgcc_s.so.1 is excluded from bundling when BUNDLE_GLIBC=OFF so RHEL 9's
# backported GLIBC_2.35 symbol dependency in libgcc_s.so.1 does not leak into
# portable bundles (ecc-placeopt/libstdc++/libtorch only require GCC_3.0..GCC_4.3.0
# from the host libgcc_s.so.1, which is universally present on Linux x86_64 hosts).
function(_ecc_is_glibc_core_lib libname out_var)
  if(libname MATCHES "^ld-linux"
     OR libname MATCHES "^lib(c|m|mvec|dl|pthread|rt|util|resolv|anl|BrokenLocale|gcc_s)\\.so"
     OR libname MATCHES "^libnss_")
    set(${out_var} TRUE PARENT_SCOPE)
  else()
    set(${out_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

function(_ecc_is_host_driver_lib libname out_var)
  if(libname MATCHES "^libcuda\\.so"
     OR libname MATCHES "^libnvidia-"
     OR libname MATCHES "^libDXCore\\.so")
    set(${out_var} TRUE PARENT_SCOPE)
  else()
    set(${out_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

# 2. Always package EccToolsPlaceopt's build-tree shared libraries (e.g.
# libIdbBuilder.so, liblef_service.so, libdef_service.so, libidb.so,
# libgeometry_db.so, libecc_tcl.so) so the install prefix has zero runtime
# dependency on an external ecc-tools/build or joint build directory.
set(_ecctools_build_dirs "")
set(_ecctools_nix_dirs "")
foreach(_dir IN LISTS ECC_PLACEOPT_ECCTOOLS_RUNTIME_DIRS)
  if(_dir MATCHES "^/nix/store/" AND IS_DIRECTORY "${_dir}")
    list(APPEND _ecctools_nix_dirs "${_dir}")
  elseif(_dir AND NOT _dir MATCHES "^(/usr(/|$)|/lib(/|$)|/lib64(/|$))")
    get_filename_component(_abs_dir "${_dir}" REALPATH)
    if(NOT _abs_dir MATCHES "^(/usr(/|$)|/lib(/|$)|/lib64(/|$))")
      list(APPEND _ecctools_build_dirs "${_dir}" "${_abs_dir}")
    endif()
  endif()
endforeach()
if(ECC_PLACEOPT_BUILD_DIR)
  get_filename_component(_abs_build_dir "${ECC_PLACEOPT_BUILD_DIR}" REALPATH)
  list(APPEND _ecctools_build_dirs "${ECC_PLACEOPT_BUILD_DIR}" "${_abs_build_dir}")
endif()
list(REMOVE_DUPLICATES _ecctools_build_dirs)
list(REMOVE_DUPLICATES _ecctools_nix_dirs)

foreach(_lib IN LISTS ECC_PLACEOPT_ECCTOOLS_LINK_LIBS)
  if(_lib MATCHES "\\.so(\\.[0-9]+)*$"
     AND NOT _lib MATCHES "^(/nix/store/|/usr/|/lib)"
     AND EXISTS "${_lib}")
    get_filename_component(_lib_name "${_lib}" NAME)
    _ecc_is_glibc_core_lib("${_lib_name}" _lib_is_glibc)
    _ecc_is_host_driver_lib("${_lib_name}" _lib_is_driver)
    if(NOT _lib_is_glibc AND NOT _lib_is_driver)
      _ecc_copy_shared_obj("${_lib}" "${_lib_name}")
    endif()
  endif()
endforeach()

# For joint add_subdirectory builds (ECC_TOOLS_SOURCE_DIR), INTERFACE_LINK_LIBRARIES
# contains CMake target names rather than file paths. Walk build-tree shared
# libraries transitively so non-bundled installs (e.g. Nix) remain self-contained.
if(_ecctools_build_dirs)
  set(_bt_search_dirs "${_pkg_libdir}" ${_ecctools_build_dirs})
  foreach(_bdir IN LISTS _ecctools_build_dirs)
    if(IS_DIRECTORY "${_bdir}")
      file(GLOB_RECURSE _bt_found_sos LIST_DIRECTORIES false "${_bdir}/*.so" "${_bdir}/*.so.*")
      foreach(_fso IN LISTS _bt_found_sos)
        get_filename_component(_fso_dir "${_fso}" DIRECTORY)
        list(APPEND _bt_search_dirs "${_fso_dir}")
      endforeach()
    endif()
  endforeach()
  if(DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
    string(REPLACE ":" ";" _bt_env_ld "$ENV{LD_LIBRARY_PATH}")
    list(APPEND _bt_search_dirs ${_bt_env_ld})
  endif()
  list(REMOVE_DUPLICATES _bt_search_dirs)
  list(JOIN _bt_search_dirs ":" _bt_ld_path)

  set(_bt_scanned "")
  set(_bt_pass 0)
  while(_bt_pass LESS 8)
    math(EXPR _bt_pass "${_bt_pass} + 1")
    file(GLOB _bt_cur_sos "${_pkg_libdir}/*.so*")
    set(_bt_pending "")
    foreach(_cand IN ITEMS "${_elf}" ${_bt_cur_sos})
      if(NOT IS_SYMLINK "${_cand}" AND NOT _cand IN_LIST _bt_scanned)
        list(APPEND _bt_pending "${_cand}")
      endif()
    endforeach()
    if(NOT _bt_pending)
      break()
    endif()
    foreach(_target IN LISTS _bt_pending)
      list(APPEND _bt_scanned "${_target}")
      execute_process(
        COMMAND ${CMAKE_COMMAND} -E env --unset=LD_PRELOAD "LD_LIBRARY_PATH=${_bt_ld_path}" ${_ld_list_cmd} "${_target}"
        OUTPUT_VARIABLE _bt_ldd
        ERROR_QUIET
        RESULT_VARIABLE _bt_rc)
      if(_bt_rc EQUAL 0)
        string(REPLACE "\n" ";" _bt_lines "${_bt_ldd}")
        foreach(_line IN LISTS _bt_lines)
          if(_line MATCHES "^[ \t]*([^ \t]+)[ \t]+=>[ \t]+(/[^ \t]+)[ \t]+\\(0x")
            set(_soname "${CMAKE_MATCH_1}")
            set(_resolved "${CMAKE_MATCH_2}")
            _ecc_is_glibc_core_lib("${_soname}" _bt_is_glibc)
            _ecc_is_host_driver_lib("${_soname}" _bt_is_driver)
            if(NOT _bt_is_glibc AND NOT _bt_is_driver AND EXISTS "${_resolved}")
              get_filename_component(_real_res "${_resolved}" REALPATH)
              foreach(_bdir IN LISTS _ecctools_build_dirs)
                string(FIND "${_resolved}/" "${_bdir}/" _p1)
                string(FIND "${_real_res}/" "${_bdir}/" _p2)
                if(_p1 EQUAL 0 OR _p2 EQUAL 0)
                  _ecc_copy_shared_obj("${_resolved}" "${_soname}")
                  break()
                endif()
              endforeach()
            endif()
          endif()
        endforeach()
      endif()
    endforeach()
  endwhile()
endif()

# 3. Optional full standalone runtime library closure (ECC_PLACEOPT_BUNDLE_RUNTIME=ON).
# Copies LibTorch, CUDA runtime/wheel libs, Cairo, Tcl, Zlib, etc. across the
# complete transitive DSO closure, while excluding glibc core libraries (unless
# ECC_PLACEOPT_BUNDLE_GLIBC=ON bundles them separately into lib/ecc-placeopt/glibc/)
# and host NVIDIA GPU driver libraries.

set(_bundled_ld_soname "")
if(ECC_PLACEOPT_BUNDLE_RUNTIME)
  if(ECC_PLACEOPT_ENABLE_CUDA AND EXISTS "${ECC_PLACEOPT_TORCH_LIB_DIR}/libtorch_cuda_linalg.so")
    _ecc_copy_shared_obj("${ECC_PLACEOPT_TORCH_LIB_DIR}/libtorch_cuda_linalg.so" "libtorch_cuda_linalg.so")
  endif()

  set(_ld_paths "${_pkg_libdir}" "${ECC_PLACEOPT_TORCH_LIB_DIR}" ${ECC_PLACEOPT_ECCTOOLS_RUNTIME_DIRS})
  if(DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
    list(APPEND _ld_paths "$ENV{LD_LIBRARY_PATH}")
  endif()
  list(REMOVE_DUPLICATES _ld_paths)
  list(JOIN _ld_paths ":" _ld_path_str)

  set(_scanned_targets "")
  set(_glibc_resolved_files "")
  set(_bundled_tcl_lib_path "")
  set(_pass 0)
  while(_pass LESS 8)
    math(EXPR _pass "${_pass} + 1")
    file(GLOB _cur_sos "${_pkg_libdir}/*.so*")
    set(_pending_targets "")
    foreach(_cand IN ITEMS "${_elf}" ${_cur_sos})
      if(NOT IS_SYMLINK "${_cand}" AND NOT _cand IN_LIST _scanned_targets)
        list(APPEND _pending_targets "${_cand}")
      endif()
    endforeach()
    if(NOT _pending_targets)
      break()
    endif()

    foreach(_target IN LISTS _pending_targets)
      list(APPEND _scanned_targets "${_target}")
      execute_process(
        COMMAND ${CMAKE_COMMAND} -E env "LD_LIBRARY_PATH=${_ld_path_str}" --unset=LD_PRELOAD ${_ld_list_cmd} "${_target}"
        OUTPUT_VARIABLE _ldd_out
        ERROR_VARIABLE _ldd_err
        RESULT_VARIABLE _ldd_status)
      if(NOT _ldd_status EQUAL 0)
        message(FATAL_ERROR "Dynamic library query failed on ${_target} (rc=${_ldd_status}):\n${_ldd_err}")
      else()
        string(REPLACE "\n" ";" _ldd_lines "${_ldd_out}")
        foreach(_line IN LISTS _ldd_lines)
          if(_line MATCHES "^[ \t]*([^ \t]+)[ \t]+=>[ \t]+(/[^ \t]+)[ \t]+\\(0x")
            set(_soname "${CMAKE_MATCH_1}")
            set(_resolved "${CMAKE_MATCH_2}")
            _ecc_is_glibc_core_lib("${_soname}" _is_glibc)
            _ecc_is_host_driver_lib("${_soname}" _is_driver)
            if(_is_glibc)
              if(EXISTS "${_resolved}")
                list(APPEND _glibc_resolved_files "${_soname}|${_resolved}")
              endif()
            elseif(NOT _is_driver AND EXISTS "${_resolved}")
              _ecc_copy_shared_obj("${_resolved}" "${_soname}")
              if(_soname MATCHES "^libtcl.*\\.so" AND NOT _bundled_tcl_lib_path)
                get_filename_component(_tcl_real "${_resolved}" REALPATH)
                set(_bundled_tcl_lib_path "${_tcl_real}")
              endif()
              if(ECC_PLACEOPT_ENABLE_CUDA AND _soname MATCHES "^libcudnn\\.so")
                get_filename_component(_cudnn_real "${_resolved}" REALPATH)
                get_filename_component(_cudnn_dir "${_cudnn_real}" DIRECTORY)
                if(_cudnn_dir AND IS_DIRECTORY "${_cudnn_dir}")
                  file(GLOB _cudnn_plugins "${_cudnn_dir}/libcudnn_*.so*")
                  foreach(_plugin IN LISTS _cudnn_plugins)
                    get_filename_component(_plugin_name "${_plugin}" NAME)
                    _ecc_copy_shared_obj("${_plugin}" "${_plugin_name}")
                  endforeach()
                endif()
              endif()
            endif()
          endif()
        endforeach()
      endif()
    endforeach()
  endwhile()

  # Bundle Tcl 8.6 runtime script library (init.tcl, auto.tcl, encoding/, ...)
  # alongside libtcl so Tcl_Init works on hosts without the build-time Tcl prefix.
  if(_bundled_tcl_lib_path)
    get_filename_component(_tcl_lib_dir "${_bundled_tcl_lib_path}" DIRECTORY)
    get_filename_component(_tcl_prefix_dir "${_tcl_lib_dir}" DIRECTORY)
    set(_tcl_script_src "")
    set(_tcl_cands
      "${_tcl_lib_dir}/tcl8.6"
      "${_tcl_prefix_dir}/lib/tcl8.6"
      "${_tcl_prefix_dir}/share/tcl8.6"
      "${_tcl_prefix_dir}/share/tcltk/tcl8.6"
      "/usr/share/tcl8.6"
      "/usr/share/tcltk/tcl8.6")
    find_program(_tclsh_bin NAMES tclsh8.6 tclsh)
    foreach(_tcl_cand IN LISTS _tcl_cands)
      if(EXISTS "${_tcl_cand}/init.tcl")
        set(_tcl_script_src "${_tcl_cand}")
        break()
      endif()
    endforeach()
    if(NOT _tcl_script_src AND _tclsh_bin)
      set(_tcl_probe_script "${CMAKE_BINARY_DIR}/_ecc_probe_tcl_lib.tcl")
      file(WRITE "${_tcl_probe_script}" "puts [info library]\n")
      execute_process(
        COMMAND "${_tclsh_bin}" "${_tcl_probe_script}"
        OUTPUT_VARIABLE _tclsh_info_lib
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE _tclsh_rc)
      file(REMOVE "${_tcl_probe_script}")
      if(_tclsh_rc EQUAL 0 AND EXISTS "${_tclsh_info_lib}/init.tcl")
        set(_tcl_script_src "${_tclsh_info_lib}")
      endif()
    endif()
    if(NOT _tcl_script_src)
      message(FATAL_ERROR
        "Bundled ${_bundled_tcl_lib_path} but could not locate tcl8.6/init.tcl under ${_tcl_prefix_dir}")
    endif()
    set(_tcl_script_dst "${_pkg_datadir}/tcl8.6")
    file(REMOVE_RECURSE "${_tcl_script_dst}")
    message(STATUS "Bundling Tcl runtime scripts: ${_tcl_script_src} -> ${_tcl_script_dst}")
    file(COPY "${_tcl_script_src}/" DESTINATION "${_tcl_script_dst}"
      FILE_PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ
      DIRECTORY_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  endif()

  if(ECC_PLACEOPT_BUNDLE_GLIBC)
    if(NOT _pt_interp OR NOT EXISTS "${_pt_interp}")
      message(FATAL_ERROR "ECC_PLACEOPT_BUNDLE_GLIBC=ON requires a resolvable ELF PT_INTERP (got '${_pt_interp}')")
    endif()
    file(MAKE_DIRECTORY "${_pkg_glibc_dir}")
    get_filename_component(_bundled_ld_soname "${_pt_interp}" NAME)
    _ecc_copy_shared_obj_into("${_pkg_glibc_dir}" "${_pt_interp}" "${_bundled_ld_soname}")

    list(REMOVE_DUPLICATES _glibc_resolved_files)
    set(_glibc_src_dir "")
    foreach(_pair IN LISTS _glibc_resolved_files)
      string(REPLACE "|" ";" _parts "${_pair}")
      list(GET _parts 0 _gsoname)
      list(GET _parts 1 _gpath)
      _ecc_copy_shared_obj_into("${_pkg_glibc_dir}" "${_gpath}" "${_gsoname}")
      if(_gsoname MATCHES "^libc\\.so")
        get_filename_component(_greal "${_gpath}" REALPATH)
        get_filename_component(_glibc_src_dir "${_greal}" DIRECTORY)
      endif()
    endforeach()
    if(NOT _glibc_src_dir AND _nix_glibc_dir)
      set(_glibc_src_dir "${_nix_glibc_dir}")
    endif()
    if(_glibc_src_dir AND IS_DIRECTORY "${_glibc_src_dir}")
      foreach(_extra_glob IN ITEMS
          "libdl.so.*" "libpthread.so.*" "librt.so.*" "libutil.so.*"
          "libresolv.so.*" "libanl.so.*" "libnss_files.so.*" "libnss_dns.so.*")
        file(GLOB _extra_libs "${_glibc_src_dir}/${_extra_glob}")
        foreach(_elib IN LISTS _extra_libs)
          get_filename_component(_ename "${_elib}" NAME)
          _ecc_copy_shared_obj_into("${_pkg_glibc_dir}" "${_elib}" "${_ename}")
        endforeach()
      endforeach()
    endif()
  endif()
endif()

# 4. Sanitize ELF interpreter (when bundling glibc) and RPATHs using patchelf.
if(_patchelf)
  if(ECC_PLACEOPT_BUNDLE_GLIBC AND _nix_glibc_dir)
    if(_bundled_ld_soname STREQUAL "ld-linux-aarch64.so.1")
      set(_fhs_interp "/lib/ld-linux-aarch64.so.1")
    else()
      set(_fhs_interp "/lib64/${_bundled_ld_soname}")
    endif()
    execute_process(
      COMMAND "${_patchelf}" --set-interpreter "${_fhs_interp}" "${_elf}"
      RESULT_VARIABLE _set_interp_rc)
    if(NOT _set_interp_rc EQUAL 0)
      message(FATAL_ERROR "patchelf --set-interpreter failed on ${_elf}")
    endif()
  endif()

  execute_process(
    COMMAND "${_patchelf}" --print-rpath "${_elf}"
    OUTPUT_VARIABLE _orig_elf_rpath
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _rpath_rc)

  # Bundles must resolve their own dependencies before LD_LIBRARY_PATH.
  # Keep the default RUNPATH behavior for developer and Nix installations.
  set(_rpath_flags "")
  set(_final_elf_rpaths ${_origin_rpaths})
  if(ECC_PLACEOPT_BUNDLE_RUNTIME)
    set(_rpath_flags --force-rpath)
    if(ECC_PLACEOPT_BUNDLE_GLIBC)
      list(APPEND _final_elf_rpaths "\$ORIGIN/${_rel_to_pkg_lib}/glibc")
    elseif(_nix_glibc_dir)
      list(APPEND _final_elf_rpaths "${_nix_glibc_dir}")
    endif()
  else()
    string(REPLACE ":" ";" _orig_entries "${_orig_elf_rpath}")
    foreach(_entry IN LISTS _orig_entries)
      if(NOT _entry STREQUAL ""
         AND NOT _entry IN_LIST _ecctools_build_dirs
         AND NOT _entry MATCHES "^(/lib|/lib64|/lib/intel64|/lib/intel64_win|/lib/win-x64)$"
         AND NOT _entry MATCHES "/outputs/out/lib$"
         AND NOT _entry MATCHES "/stubs$"
         AND NOT _entry MATCHES "^/tmp/")
        if(_entry MATCHES "^\\$ORIGIN")
          list(APPEND _final_elf_rpaths "${_entry}")
        elseif(IS_DIRECTORY "${_entry}")
          get_filename_component(_real_entry "${_entry}" REALPATH)
          if(NOT _real_entry IN_LIST _ecctools_build_dirs
             AND NOT _real_entry MATCHES "^${ECC_PLACEOPT_BUILD_DIR}(/|$)")
            string(FIND "${_real_entry}/" "${_dest_prefix}/" _prefix_pos)
            if(_prefix_pos EQUAL 0)
              file(RELATIVE_PATH _rel_inside_prefix "${_elf_dir}" "${_real_entry}")
              list(APPEND _final_elf_rpaths "\$ORIGIN/${_rel_inside_prefix}")
            else()
              list(APPEND _final_elf_rpaths "${_entry}")
            endif()
          endif()
        endif()
      endif()
    endforeach()
    list(APPEND _final_elf_rpaths ${_ecctools_nix_dirs})
    if(_nix_glibc_dir)
      list(APPEND _final_elf_rpaths "${_nix_glibc_dir}")
    endif()
  endif()
  list(REMOVE_DUPLICATES _final_elf_rpaths)
  list(JOIN _final_elf_rpaths ":" _final_elf_rpath_str)

  execute_process(
    COMMAND "${_patchelf}" ${_rpath_flags} --set-rpath "${_final_elf_rpath_str}" "${_elf}"
    RESULT_VARIABLE _set_elf_rc)
  if(NOT _set_elf_rc EQUAL 0)
    message(FATAL_ERROR "patchelf --set-rpath failed on ${_elf}")
  endif()

  # Sanitize RPATHs on packaged shared libraries in lib/ecc-placeopt/.
  file(GLOB _packaged_sos "${_pkg_libdir}/*.so*")
  foreach(_so IN LISTS _packaged_sos)
    get_filename_component(_so_name "${_so}" NAME)
    if(NOT IS_SYMLINK "${_so}")
      if(_so_name STREQUAL "libecc_cuda_driver_init.so")
        set(_so_rpaths "")
        if(ECC_PLACEOPT_BUNDLE_GLIBC)
          list(APPEND _so_rpaths "\$ORIGIN/glibc")
        elseif(_nix_glibc_dir)
          list(APPEND _so_rpaths "${_nix_glibc_dir}")
        endif()
      else()
        set(_so_rpaths "\$ORIGIN")
        if(ECC_PLACEOPT_BUNDLE_RUNTIME)
          if(ECC_PLACEOPT_BUNDLE_GLIBC)
            list(APPEND _so_rpaths "\$ORIGIN/glibc")
          elseif(_nix_glibc_dir)
            list(APPEND _so_rpaths "${_nix_glibc_dir}")
          endif()
        else()
          execute_process(
            COMMAND "${_patchelf}" --print-rpath "${_so}"
            OUTPUT_VARIABLE _orig_so_rpath
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _so_rc)
          if(_so_rc EQUAL 0)
            string(REPLACE ":" ";" _so_entries "${_orig_so_rpath}")
            foreach(_se IN LISTS _so_entries)
              if(_se MATCHES "^/nix/store/" AND IS_DIRECTORY "${_se}")
                list(APPEND _so_rpaths "${_se}")
              endif()
            endforeach()
          endif()
          list(APPEND _so_rpaths ${_ecctools_nix_dirs})
          if(_nix_glibc_dir)
            list(APPEND _so_rpaths "${_nix_glibc_dir}")
          endif()
        endif()
      endif()
      list(REMOVE_DUPLICATES _so_rpaths)
      list(JOIN _so_rpaths ":" _so_rpath_str)
      execute_process(
        COMMAND "${_patchelf}" ${_rpath_flags} --set-rpath "${_so_rpath_str}" "${_so}"
        RESULT_VARIABLE _set_so_rc)
      if(NOT _set_so_rc EQUAL 0)
        message(FATAL_ERROR "patchelf --set-rpath failed on ${_so}")
      endif()
    endif()
  endforeach()
endif()

# 5. Post-install verification: self-contained dynamic resolution, no Python,
# and optional strict non-Nix portability check.
if(ECC_PLACEOPT_BUNDLE_GLIBC AND _bundled_ld_soname)
  set(_verify_ld_cmd
    "${_pkg_glibc_dir}/${_bundled_ld_soname}"
    "--inhibit-cache"
    "--library-path" "${_pkg_libdir}:${_pkg_glibc_dir}"
    "--list")
else()
  set(_verify_ld_cmd ${_ld_list_cmd})
endif()

execute_process(
  COMMAND ${CMAKE_COMMAND} -E env --unset=LD_LIBRARY_PATH --unset=LD_PRELOAD ${_verify_ld_cmd} "${_elf}"
  OUTPUT_VARIABLE _final_ldd
  RESULT_VARIABLE _final_ldd_rc)
if(NOT _final_ldd_rc EQUAL 0)
  message(FATAL_ERROR "Post-install dynamic loader audit failed on ${_elf}")
endif()
if(_final_ldd MATCHES "not found")
  message(FATAL_ERROR "Installed ${_elf} has unresolved shared libraries:\n${_final_ldd}")
endif()
string(REGEX MATCHALL "[^\n]*(libpython|libtorch_python|pybind11)[^\n]*" _py_hits "${_final_ldd}")
if(_py_hits)
  message(FATAL_ERROR "Installed ${_elf} depends on Python:\n${_py_hits}")
endif()
foreach(_bdir IN LISTS _ecctools_build_dirs)
  if(_bdir AND _final_ldd MATCHES "${_bdir}")
    message(FATAL_ERROR "Installed ${_elf} still resolves libraries from build directory ${_bdir}:\n${_final_ldd}")
  endif()
endforeach()

if(ECC_PLACEOPT_BUNDLE_RUNTIME)
  file(GLOB _audit_sos "${_pkg_libdir}/*.so*")
  foreach(_so IN LISTS _audit_sos)
    if(NOT IS_SYMLINK "${_so}")
      execute_process(
        COMMAND ${CMAKE_COMMAND} -E env --unset=LD_LIBRARY_PATH --unset=LD_PRELOAD ${_verify_ld_cmd} "${_so}"
        OUTPUT_VARIABLE _so_ldd
        ERROR_VARIABLE _so_ldd_err
        RESULT_VARIABLE _so_ldd_rc)
      if(NOT _so_ldd_rc EQUAL 0)
        message(FATAL_ERROR "Post-install dynamic loader audit failed on bundled library ${_so} (rc=${_so_ldd_rc}):\n${_so_ldd_err}")
      endif()
      string(REPLACE "\n" ";" _so_lines "${_so_ldd}")
      foreach(_sline IN LISTS _so_lines)
        if(_sline MATCHES "not found"
           AND NOT _sline MATCHES "libcuda\\.so"
           AND NOT _sline MATCHES "libnvidia-")
          message(FATAL_ERROR "Bundled library ${_so} has unresolved dependency:\n  ${_sline}")
        endif()
        if(ECC_PLACEOPT_STRICT_PORTABLE
           AND _sline MATCHES "^[ \t]*([^ \t]+)[ \t]+=>[ \t]+(/[^ \t]+)[ \t]+\\(0x")
          set(_dep_soname "${CMAKE_MATCH_1}")
          set(_dep_path "${CMAKE_MATCH_2}")
          _ecc_is_glibc_core_lib("${_dep_soname}" _dep_is_glibc)
          _ecc_is_host_driver_lib("${_dep_soname}" _dep_is_driver)
          if(NOT _dep_is_glibc AND NOT _dep_is_driver)
            get_filename_component(_dep_real "${_dep_path}" REALPATH)
            string(FIND "${_dep_real}/" "${_dest_prefix}/" _dep_in_prefix)
            if(NOT _dep_in_prefix EQUAL 0)
              message(FATAL_ERROR
                "ECC_PLACEOPT_STRICT_PORTABLE=ON: bundled library ${_so} resolves non-glibc dependency "
                "'${_dep_soname}' outside install prefix (${_dep_path})")
            endif()
          endif()
        endif()
      endforeach()
    endif()
  endforeach()
endif()

if(ECC_PLACEOPT_STRICT_PORTABLE)
  execute_process(
    COMMAND "${_patchelf}" --print-interpreter "${_elf}"
    OUTPUT_VARIABLE _check_interp
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_check_interp MATCHES "^/nix/store/")
    message(FATAL_ERROR
      "ECC_PLACEOPT_STRICT_PORTABLE=ON: ${_elf} PT_INTERP still points to '${_check_interp}'. "
      "Build inside an FHS container or enable -DECC_PLACEOPT_BUNDLE_GLIBC=ON.")
  endif()
  file(GLOB _all_check_bins "${_pkg_libdir}/*.so*")
  foreach(_bin IN ITEMS "${_elf}" ${_all_check_bins})
    if(NOT IS_SYMLINK "${_bin}")
      execute_process(
        COMMAND "${_patchelf}" --print-rpath "${_bin}"
        OUTPUT_VARIABLE _check_rpath
        OUTPUT_STRIP_TRAILING_WHITESPACE)
      if(_check_rpath MATCHES "/nix/store/")
        message(FATAL_ERROR
          "ECC_PLACEOPT_STRICT_PORTABLE=ON: ${_bin} RPATH still references /nix/store: '${_check_rpath}'")
      endif()
    endif()
  endforeach()
  if(_final_ldd MATCHES "=>[ \t]+/nix/store/")
    message(FATAL_ERROR
      "ECC_PLACEOPT_STRICT_PORTABLE=ON: ${_elf} still resolves runtime libraries from /nix/store:\n${_final_ldd}")
  endif()
  if(ECC_PLACEOPT_BUNDLE_RUNTIME)
    string(REPLACE "\n" ";" _elf_ldd_lines "${_final_ldd}")
    foreach(_eline IN LISTS _elf_ldd_lines)
      if(_eline MATCHES "^[ \t]*([^ \t]+)[ \t]+=>[ \t]+(/[^ \t]+)[ \t]+\\(0x")
        set(_dep_soname "${CMAKE_MATCH_1}")
        set(_dep_path "${CMAKE_MATCH_2}")
        _ecc_is_glibc_core_lib("${_dep_soname}" _dep_is_glibc)
        _ecc_is_host_driver_lib("${_dep_soname}" _dep_is_driver)
        if(NOT _dep_is_glibc AND NOT _dep_is_driver)
          get_filename_component(_dep_real "${_dep_path}" REALPATH)
          string(FIND "${_dep_real}/" "${_dest_prefix}/" _dep_in_prefix)
          if(NOT _dep_in_prefix EQUAL 0)
            message(FATAL_ERROR
              "ECC_PLACEOPT_STRICT_PORTABLE=ON: ${_elf} resolves non-glibc dependency "
              "'${_dep_soname}' outside install prefix (${_dep_path})")
          endif()
        endif()
      endif()
    endforeach()
  endif()
  file(GLOB _tcl_bundled_sos "${_pkg_libdir}/libtcl*.so*")
  if(_tcl_bundled_sos AND NOT EXISTS "${_pkg_datadir}/tcl8.6/init.tcl")
    message(FATAL_ERROR
      "ECC_PLACEOPT_STRICT_PORTABLE=ON: libtcl is bundled in ${_pkg_libdir} but ${_pkg_datadir}/tcl8.6/init.tcl is missing")
  endif()
  if(NOT ECC_PLACEOPT_BUNDLE_GLIBC)
    file(GLOB _top_bundled_sos "${_pkg_libdir}/*.so*")
    foreach(_tso IN LISTS _top_bundled_sos)
      get_filename_component(_tso_name "${_tso}" NAME)
      _ecc_is_glibc_core_lib("${_tso_name}" _tso_is_glibc)
      if(_tso_is_glibc)
        message(FATAL_ERROR
          "ECC_PLACEOPT_STRICT_PORTABLE=ON (BUNDLE_GLIBC=OFF): forbidden glibc core library bundled in ${_pkg_libdir}: ${_tso_name}")
      endif()
    endforeach()
  endif()
endif()

# 6. Write build-manifest.json for version & artifact provenance.
file(SHA256 "${_elf}" _elf_sha256)
file(SHA256 "${_pkg_datadir}/flute/lut.ICCAD2015/POWV9.dat" _dp_powv_sha256)
file(SHA256 "${_pkg_datadir}/flute/lut.ICCAD2015/POST9.dat" _dp_post_sha256)
file(SHA256 "${_pkg_datadir}/xplace/flute/POWV9.dat" _xp_powv_sha256)
file(SHA256 "${_pkg_datadir}/xplace/flute/POST9.dat" _xp_post_sha256)

if(ECC_PLACEOPT_ENABLE_CUDA)
  set(_cuda_json "true")
  set(_device "cuda")
else()
  set(_cuda_json "false")
  set(_device "cpu")
endif()
if(ECC_PLACEOPT_OPENSTA_LINKED)
  if(NOT ECC_PLACEOPT_OPENSTA_LICENSE OR NOT EXISTS "${ECC_PLACEOPT_OPENSTA_LICENSE}")
    message(FATAL_ERROR
      "ECC_PLACEOPT_OPENSTA_LINKED=ON requires OpenSTA's GPLv3 LICENSE file "
      "(ECC_PLACEOPT_OPENSTA_LICENSE='${ECC_PLACEOPT_OPENSTA_LICENSE}')")
  endif()
  file(MAKE_DIRECTORY "${_pkg_datadir}/licenses")
  file(COPY_FILE "${ECC_PLACEOPT_OPENSTA_LICENSE}" "${_pkg_datadir}/licenses/LICENSE.opensta")
  file(CHMOD "${_pkg_datadir}/licenses/LICENSE.opensta"
    PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)
  file(WRITE "${_pkg_datadir}/licenses/NOTICE.opensta"
    "OpenSTA (GNU General Public License v3.0)\n"
    "This ecc-placeopt binary is linked with OpenSTA as its primary incremental STA backend.\n"
    "See LICENSE.opensta in this directory for the complete GPLv3 license text.\n")
  file(CHMOD "${_pkg_datadir}/licenses/NOTICE.opensta"
    PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)
  set(_opensta_json "true")
  set(_sta_backend "opensta")
  set(_timing_backends_json "[\"opensta\", \"ista_inc\"]")
  set(_profile "${_device}-opensta")
else()
  set(_opensta_json "false")
  set(_sta_backend "ista_inc")
  set(_timing_backends_json "[\"ista_inc\"]")
  set(_profile "${_device}-ista")
endif()
if(ECC_PLACEOPT_BUNDLE_RUNTIME)
  set(_bundle_json "true")
else()
  set(_bundle_json "false")
endif()
if(ECC_PLACEOPT_BUNDLE_GLIBC)
  set(_bundle_glibc_json "true")
else()
  set(_bundle_glibc_json "false")
endif()

set(_manifest_path "${_pkg_datadir}/build-manifest.json")
file(WRITE "${_manifest_path}"
"{\n"
"  \"schema_version\": 1,\n"
"  \"version\": \"${ECC_PLACEOPT_VERSION}\",\n"
"  \"git_commit\": \"${ECC_PLACEOPT_GIT_COMMIT}\",\n"
"  \"placeopt_commit\": \"${ECC_PLACEOPT_GIT_COMMIT}\",\n"
"  \"ecc_tools_commit\": \"${ECC_PLACEOPT_ECCTOOLS_GIT_COMMIT}\",\n"
"  \"ecc_tools_placeopt_api_version\": ${ECC_PLACEOPT_ECCTOOLS_API_VERSION},\n"
"  \"sta_backend\": \"${_sta_backend}\",\n"
"  \"opensta_linked\": ${_opensta_json},\n"
"  \"timing_backend_capabilities\": ${_timing_backends_json},\n"
"  \"abc_commit\": \"${ECC_PLACEOPT_ABC_COMMIT}\",\n"
"  \"profile\": \"${_profile}\",\n"
"  \"torch_version\": \"${ECC_PLACEOPT_TORCH_VERSION}\",\n"
"  \"cuda_enabled\": ${_cuda_json},\n"
"  \"cuda_architectures\": \"${ECC_PLACEOPT_CUDA_ARCHITECTURES}\",\n"
"  \"bundle_runtime\": ${_bundle_json},\n"
"  \"bundle_glibc\": ${_bundle_glibc_json},\n"
"  \"entrypoint_relpath\": \"${_entry_relpath}\",\n"
"  \"elf_relpath\": \"${_elf_relpath}\",\n"
"  \"elf_sha256\": \"${_elf_sha256}\",\n"
"  \"flute_lut_sha256\": {\n"
"    \"POWV9.dat\": \"${_dp_powv_sha256}\",\n"
"    \"POST9.dat\": \"${_dp_post_sha256}\"\n"
"  },\n"
"  \"xplace_flute_lut_sha256\": {\n"
"    \"POWV9.dat\": \"${_xp_powv_sha256}\",\n"
"    \"POST9.dat\": \"${_xp_post_sha256}\"\n"
"  }\n"
"}\n")
message(STATUS "Wrote ${_manifest_path} (version=${ECC_PLACEOPT_VERSION}, elf_sha256=${_elf_sha256})")
