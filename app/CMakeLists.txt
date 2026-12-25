add_executable(ecc-placeopt main.cpp)
target_link_libraries(ecc-placeopt PRIVATE ecc_placeopt_core)
set_target_properties(ecc-placeopt PROPERTIES
  BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}"
  INSTALL_RPATH_USE_LINK_PATH ON)

if(ECC_PLACEOPT_ENABLE_CUDA)
  set(ECC_PLACEOPT_ENABLE_CUDA_SH "1")
  add_library(ecc_cuda_driver_init SHARED ${CMAKE_CURRENT_SOURCE_DIR}/cuda_driver_init.c)
  target_link_options(ecc_cuda_driver_init PRIVATE "LINKER:--no-as-needed")
  target_link_libraries(ecc_cuda_driver_init PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
  set_target_properties(ecc_cuda_driver_init PROPERTIES
    OUTPUT_NAME ecc_cuda_driver_init
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH ""
    INSTALL_RPATH_USE_LINK_PATH OFF)

  install(TARGETS ecc_cuda_driver_init
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/ecc-placeopt")
else()
  set(ECC_PLACEOPT_ENABLE_CUDA_SH "0")
endif()

if(ECC_PLACEOPT_ENABLE_CUDA OR ECC_PLACEOPT_BUNDLE_GLIBC)
  file(RELATIVE_PATH ECC_PLACEOPT_BINDIR_TO_PREFIX "/prefix/${CMAKE_INSTALL_BINDIR}" "/prefix")
  configure_file(
    "${PROJECT_SOURCE_DIR}/cmake/ecc-placeopt-cuda-launcher.sh.in"
    "${CMAKE_CURRENT_BINARY_DIR}/ecc-placeopt-launcher"
    @ONLY)

  install(TARGETS ecc-placeopt
    RUNTIME DESTINATION "${CMAKE_INSTALL_LIBEXECDIR}/ecc-placeopt")
  install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/ecc-placeopt-launcher"
    DESTINATION "${CMAKE_INSTALL_BINDIR}"
    RENAME ecc-placeopt)
else()
  install(TARGETS ecc-placeopt
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()

if(ECC_PLACEOPT_BUILD_DEV_TOOLS)
  add_executable(resolve_params tools/resolve_params.cpp)
  target_link_libraries(resolve_params PRIVATE ecc_placeopt_core)
  set_target_properties(resolve_params PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  add_executable(eval_steiner_topo tools/eval_steiner_topo.cpp)
  target_link_libraries(eval_steiner_topo PRIVATE ecc_placeopt_core)
  set_target_properties(eval_steiner_topo PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  add_executable(eval_rc_timing tools/eval_rc_timing.cpp)
  target_link_libraries(eval_rc_timing PRIVATE ecc_placeopt_core)
  set_target_properties(eval_rc_timing PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  add_executable(eval_timing_lut tools/eval_timing_lut.cpp)
  target_link_libraries(eval_timing_lut PRIVATE ecc_placeopt_core)
  set_target_properties(eval_timing_lut PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  add_executable(write_path_reports tools/write_path_reports.cpp)
  target_link_libraries(write_path_reports PRIVATE ecc_placeopt_core)
  set_target_properties(write_path_reports PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  add_executable(eval_pin_timing_reports tools/eval_pin_timing_reports.cpp)
  target_link_libraries(eval_pin_timing_reports PRIVATE ecc_placeopt_core)
  set_target_properties(eval_pin_timing_reports PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  add_executable(eval_segment_count_transfer tools/eval_segment_count_transfer.cpp)
  target_link_libraries(eval_segment_count_transfer PRIVATE ecc_placeopt_core)
  set_target_properties(eval_segment_count_transfer PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
  add_executable(eval_candidate_transfer tools/eval_candidate_transfer.cpp)
  target_link_libraries(eval_candidate_transfer PRIVATE ecc_placeopt_core)
  set_target_properties(eval_candidate_transfer PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  add_executable(eval_net_weighting tools/eval_net_weighting.cpp)
  target_link_libraries(eval_net_weighting PRIVATE ecc_placeopt_core)
  set_target_properties(eval_net_weighting PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  add_executable(eval_cell_modeling tools/eval_cell_modeling.cpp)
  target_link_libraries(eval_cell_modeling PRIVATE ecc_placeopt_core)
  set_target_properties(eval_cell_modeling PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  add_executable(eval_cell_modeling_model tools/eval_cell_modeling_model.cpp)
  target_link_libraries(eval_cell_modeling_model PRIVATE ecc_placeopt_core)
  set_target_properties(eval_cell_modeling_model PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  # Baseline comparison tools (tools/baseline/compare_*.py).
  add_library(ecc_placeopt_tool_workspace STATIC tools/workspace.cpp)
  target_link_libraries(ecc_placeopt_tool_workspace PUBLIC ecc_placeopt_core)

  foreach(tool IN ITEMS dump_placedb eval_ops run_global_place eval_sparse_timing eval_sparse_paths eval_timing_pruning eval_timing_propagation eval_early_timing eval_timing_chain eval_pin_caps eval_timing_objective eval_gradient_projection eval_pin2pin_transaction eval_legacy_weighting eval_action_tables eval_buffering eval_candidate_scheduler eval_gate_projection)
    add_executable(${tool} tools/${tool}.cpp)
    target_link_libraries(${tool} PRIVATE ecc_placeopt_tool_workspace)
    set_target_properties(${tool} PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
  endforeach()

  # Native Xplace GPUGR run (tools/baseline/compare_gpugr.py).
  add_executable(eval_gpugr tools/eval_gpugr.cpp)
  target_link_libraries(eval_gpugr PRIVATE ecc_placeopt_core nlohmann_json)
  set_target_properties(eval_gpugr PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")

  add_executable(eval_adjust_node_area tools/eval_adjust_node_area.cpp)
  target_link_libraries(eval_adjust_node_area PRIVATE ecc_placeopt_core)
  set_target_properties(eval_adjust_node_area PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
endif()
