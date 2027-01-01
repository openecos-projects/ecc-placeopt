# C++ tests run directly by CTest. Paths mirror src/.

add_executable(test_hpwl_kernel ops/hpwl/test_hpwl_kernel.cpp)
target_link_libraries(test_hpwl_kernel PRIVATE hpwl_cpp)
add_test(NAME hpwl_kernel COMMAND test_hpwl_kernel)

add_executable(test_hungarian ops/independent_set_matching/test_hungarian.cpp)
target_include_directories(test_hungarian PRIVATE ${PROJECT_SOURCE_DIR}/src/ops)
target_link_libraries(test_hungarian PRIVATE utility_cxx munkres)
add_test(NAME hungarian COMMAND test_hungarian)

add_executable(test_spef_interop test_spef_interop.cpp)
target_link_libraries(test_spef_interop PRIVATE ecc_spef_tree)
add_test(NAME spef_interop COMMAND test_spef_interop)

add_executable(test_captbl_3d_model test_captbl_3d_model.cpp)
target_link_libraries(test_captbl_3d_model PRIVATE ecc_parasitics)
add_test(NAME captbl_3d_model COMMAND test_captbl_3d_model)

if(ECC_PLACEOPT_ENABLE_CUDA)
  add_executable(test_cuda_placement_ops ops/test_cuda_placement_ops.cpp)
  target_link_libraries(test_cuda_placement_ops PRIVATE ecc_placeopt_core)
  set_target_properties(test_cuda_placement_ops PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
  add_test(NAME cuda_placement_ops COMMAND test_cuda_placement_ops)
  set_tests_properties(cuda_placement_ops PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(test_cuda_timing_actions ops/test_cuda_timing_actions.cpp)
  target_link_libraries(test_cuda_timing_actions PRIVATE ecc_placeopt_core)
  set_target_properties(test_cuda_timing_actions PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
  add_test(NAME cuda_timing_actions COMMAND test_cuda_timing_actions)
  set_tests_properties(cuda_timing_actions PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME cuda_virtual_cell_density COMMAND test_virtual_cell_density --cuda)
  set_tests_properties(cuda_virtual_cell_density PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_executable(test_version test_version.cpp)
target_link_libraries(test_version PRIVATE ecc_placeopt_core)
set_target_properties(test_version PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME version COMMAND test_version)

add_executable(test_cli_and_config_parity test_cli_and_config_parity.cpp)
target_link_libraries(test_cli_and_config_parity PRIVATE ecc_placeopt_core)
set_target_properties(test_cli_and_config_parity PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME cli_and_config_parity COMMAND test_cli_and_config_parity $<TARGET_FILE:ecc-placeopt>)

add_test(NAME no_python_runtime_cli_and_config_parity
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_cli_and_config_parity>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_placeopt_v2_contracts test_placeopt_v2_contracts.cpp)
target_link_libraries(test_placeopt_v2_contracts PRIVATE ecc_placeopt_core)
set_target_properties(test_placeopt_v2_contracts PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME placeopt_v2_contracts COMMAND test_placeopt_v2_contracts $<TARGET_FILE:ecc-placeopt>)
add_test(NAME no_python_runtime_placeopt_v2_contracts
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_placeopt_v2_contracts>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_resource_paths test_resource_paths.cpp)
target_link_libraries(test_resource_paths PRIVATE ecc_placeopt_core)
set_target_properties(test_resource_paths PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME resource_paths COMMAND test_resource_paths)

add_executable(test_ieco_abc_smoke test_ieco_abc_smoke.cpp)
target_link_libraries(test_ieco_abc_smoke PRIVATE ecc_placeopt_core)
set_target_properties(test_ieco_abc_smoke PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME ieco_abc_smoke COMMAND test_ieco_abc_smoke)
add_test(NAME no_python_runtime_ieco_abc_smoke
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_ieco_abc_smoke>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_libecc_legalize test_libecc_legalize.cpp)
target_link_libraries(test_libecc_legalize PRIVATE ecc_placeopt_core)
set_target_properties(test_libecc_legalize PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME libecc_legalize COMMAND test_libecc_legalize)
add_test(NAME no_python_runtime_libecc_legalize
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_libecc_legalize>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_analysis_wave2 test_analysis_wave2.cpp)
target_link_libraries(test_analysis_wave2 PRIVATE ecc_analysis EccTools::placeopt_native)
set_target_properties(test_analysis_wave2 PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME analysis_wave2 COMMAND test_analysis_wave2)
add_test(NAME no_python_runtime_analysis_wave2
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_analysis_wave2>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_wave4_abc_repairs test_wave4_abc_repairs.cpp)
target_link_libraries(test_wave4_abc_repairs PRIVATE ecc_opt EccTools::placeopt_native)
set_target_properties(test_wave4_abc_repairs PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME wave4_abc_repairs COMMAND test_wave4_abc_repairs)
add_test(NAME no_python_runtime_wave4_abc_repairs
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_wave4_abc_repairs>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_resyn_p0_contracts test_resyn_p0_contracts.cpp)
target_link_libraries(test_resyn_p0_contracts PRIVATE ecc_opt EccTools::placeopt_native)
set_target_properties(test_resyn_p0_contracts PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME resyn_p0_contracts COMMAND test_resyn_p0_contracts)
set_tests_properties(resyn_p0_contracts PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME no_python_runtime_resyn_p0_contracts
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_resyn_p0_contracts>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_lec_guardrails test_lec_guardrails.cpp)
target_link_libraries(test_lec_guardrails PRIVATE ecc_opt EccTools::placeopt_native)
set_target_properties(test_lec_guardrails PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME lec_guardrails COMMAND test_lec_guardrails)
add_test(NAME no_python_runtime_lec_guardrails
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_lec_guardrails>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_module_a_bonnlogic test_module_a_bonnlogic.cpp)
target_link_libraries(test_module_a_bonnlogic PRIVATE ecc_opt EccTools::placeopt_native)
set_target_properties(test_module_a_bonnlogic PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME module_a_bonnlogic COMMAND test_module_a_bonnlogic)
set_tests_properties(module_a_bonnlogic PROPERTIES SKIP_RETURN_CODE 77)
foreach(fixture IN ITEMS aoi222 aoi221 pair rollback nor4bb nor4bb_decomp xnor20 xor3 receiver)
  add_test(NAME module_a_electrical_${fixture} COMMAND test_module_a_bonnlogic ${fixture})
  set_tests_properties(module_a_electrical_${fixture} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()
add_test(NAME no_python_runtime_module_a_bonnlogic
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_module_a_bonnlogic>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_module_a_windows test_module_a_windows.cpp)
target_link_libraries(test_module_a_windows PRIVATE ecc_opt EccTools::placeopt_native)
set_target_properties(test_module_a_windows PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME module_a_windows COMMAND test_module_a_windows)
set_tests_properties(module_a_windows PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME no_python_runtime_module_a_windows
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_module_a_windows>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_module_b_mincut_verifier test_module_b_mincut_verifier.cpp)
target_link_libraries(test_module_b_mincut_verifier PRIVATE ecc_opt EccTools::placeopt_native)
set_target_properties(test_module_b_mincut_verifier PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME module_b_mincut_verifier COMMAND test_module_b_mincut_verifier)
set_tests_properties(module_b_mincut_verifier PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME no_python_runtime_module_b_mincut_verifier
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_module_b_mincut_verifier>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_hfn_tree_solver test_hfn_tree_solver.cpp)
target_link_libraries(test_hfn_tree_solver PRIVATE ecc_opt EccTools::placeopt_native)
set_target_properties(test_hfn_tree_solver PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME hfn_tree_solver COMMAND test_hfn_tree_solver)
add_test(NAME no_python_runtime_hfn_tree_solver
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_hfn_tree_solver>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_bonn_roi_coneopt test_bonn_roi_coneopt.cpp)
target_link_libraries(test_bonn_roi_coneopt PRIVATE ecc_opt EccTools::placeopt_native)
set_target_properties(test_bonn_roi_coneopt PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME bonn_roi_coneopt COMMAND test_bonn_roi_coneopt)
add_test(NAME no_python_runtime_bonn_roi_coneopt
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_bonn_roi_coneopt>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_p0_bugfixes test_p0_bugfixes.cpp)
target_link_libraries(test_p0_bugfixes PRIVATE ecc_flows_unified EccTools::placeopt_native)
set_target_properties(test_p0_bugfixes PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME p0_bugfixes COMMAND test_p0_bugfixes)
add_test(NAME no_python_runtime_p0_bugfixes
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_p0_bugfixes>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_phymap_mapper test_phymap_mapper.cpp)
target_link_libraries(test_phymap_mapper PRIVATE ecc_opt EccTools::placeopt_native)
set_target_properties(test_phymap_mapper PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME phymap_mapper COMMAND test_phymap_mapper)
add_test(NAME no_python_runtime_phymap_mapper
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_phymap_mapper>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_wave5_unified_flows test_wave5_unified_flows.cpp)
target_link_libraries(test_wave5_unified_flows PRIVATE ecc_flows_unified EccTools::placeopt_native nlohmann_json)
set_target_properties(test_wave5_unified_flows PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME wave5_unified_flows COMMAND test_wave5_unified_flows)
add_test(NAME no_python_runtime_wave5_unified_flows
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_wave5_unified_flows>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_wave6_field_coupled_flow test_wave6_field_coupled_flow.cpp)
target_link_libraries(test_wave6_field_coupled_flow PRIVATE ecc_flows_unified EccTools::placeopt_native nlohmann_json)
set_target_properties(test_wave6_field_coupled_flow PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME wave6_field_coupled_flow COMMAND test_wave6_field_coupled_flow)
add_test(NAME no_python_runtime_wave6_field_coupled_flow
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_wave6_field_coupled_flow>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_export_sanitizer test_export_sanitizer.cpp)
target_link_libraries(test_export_sanitizer PRIVATE ecc_export_sanitizer EccTools::placeopt_native)
set_target_properties(test_export_sanitizer PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME export_sanitizer COMMAND test_export_sanitizer)
add_test(NAME no_python_runtime_export_sanitizer
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_export_sanitizer>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

# The executable must not depend on Python at runtime.
add_test(NAME no_python_runtime
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:ecc-placeopt>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

# No kernel module may reference CPython or pybind11 symbols.
set(_kernel_files "")
foreach(module IN ITEMS utility_cxx ${ECC_PLACEOPT_KERNEL_MODULES})
  list(APPEND _kernel_files $<TARGET_FILE:${module}>)
endforeach()
list(APPEND _kernel_files $<TARGET_FILE:ecc_placeopt_core> $<TARGET_FILE:ecc_export_sanitizer>)
if(TARGET ecc_legalize)
  list(APPEND _kernel_files $<TARGET_FILE:ecc_legalize>)
endif()
if(TARGET ecc_analysis)
  list(APPEND _kernel_files $<TARGET_FILE:ecc_analysis>)
endif()
if(TARGET ecc_abc_bridge)
  list(APPEND _kernel_files $<TARGET_FILE:ecc_abc_bridge>)
endif()
if(TARGET ecc_opt)
  list(APPEND _kernel_files $<TARGET_FILE:ecc_opt>)
endif()
if(TARGET ecc_opt_cuda_kernels)
  list(APPEND _kernel_files $<TARGET_FILE:ecc_opt_cuda_kernels>)
endif()
if(TARGET ecc_clock)
  list(APPEND _kernel_files $<TARGET_FILE:ecc_clock>)
endif()
if(TARGET ecc_flows_unified)
  list(APPEND _kernel_files $<TARGET_FILE:ecc_flows_unified>)
endif()
if(TARGET candidate_transfer_cuda_kernels)
  list(APPEND _kernel_files $<TARGET_FILE:candidate_transfer_cuda_kernels>)
endif()
add_test(NAME no_python_symbols
  COMMAND ${CMAKE_COMMAND} "-DLIBRARIES=${_kernel_files}"
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPythonSymbols.cmake)

# PlaceDB geometry read through ECC-Tools' native interface. Needs the gcd
# baseline workspace (docs/PLAN.md "验证基础设施"); skipped when absent.
add_executable(test_placedb_gcd ops/placeio_ecc/test_placedb_gcd.cpp)
target_link_libraries(test_placedb_gcd PRIVATE EccTools::placeopt_native)
set_target_properties(test_placedb_gcd PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME placedb_gcd COMMAND test_placedb_gcd)
set_tests_properties(placedb_gcd PROPERTIES
  ENVIRONMENT "ECC_PLACEOPT_BASELINE_ROOT=$ENV{ECC_PLACEOPT_BASELINE_ROOT}"
  SKIP_RETURN_CODE 77)

add_test(NAME no_python_runtime_placedb
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_placedb_gcd>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_placedb_mutations ops/placeio_ecc/test_placedb_mutations.cpp)
target_link_libraries(test_placedb_mutations PRIVATE ecc_placeopt_core)
set_target_properties(test_placedb_mutations PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME placedb_mutations COMMAND test_placedb_mutations)

add_test(NAME no_python_runtime_mutations
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_placedb_mutations>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_flow_config flows/test_flow_config.cpp)
target_link_libraries(test_flow_config PRIVATE ecc_placeopt_core)
set_target_properties(test_flow_config PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME flow_config COMMAND test_flow_config)

add_executable(test_placeopt_config flows/test_placeopt_config.cpp)
target_link_libraries(test_placeopt_config PRIVATE ecc_placeopt_core)
set_target_properties(test_placeopt_config PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME placeopt_config COMMAND test_placeopt_config)

add_executable(test_star_pin_pair ops/test_star_pin_pair.cpp)
target_link_libraries(test_star_pin_pair PRIVATE ecc_placeopt_core)
set_target_properties(test_star_pin_pair PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME star_pin_pair COMMAND test_star_pin_pair)

add_executable(test_coalesced_steiner ops/test_coalesced_steiner.cpp)
target_link_libraries(test_coalesced_steiner PRIVATE ecc_placeopt_core)
set_target_properties(test_coalesced_steiner PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME coalesced_steiner COMMAND test_coalesced_steiner)

add_executable(test_star_boundary_damping ops/test_star_boundary_damping.cpp)
target_link_libraries(test_star_boundary_damping PRIVATE ecc_placeopt_core)
set_target_properties(test_star_boundary_damping PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME star_boundary_damping COMMAND test_star_boundary_damping)

add_executable(test_dynamic_refresh ops/test_dynamic_refresh.cpp)
target_link_libraries(test_dynamic_refresh PRIVATE ecc_placeopt_core)
set_target_properties(test_dynamic_refresh PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME dynamic_refresh COMMAND test_dynamic_refresh)

add_executable(test_macro_exclusion ops/test_macro_exclusion.cpp)
target_link_libraries(test_macro_exclusion PRIVATE ecc_placeopt_core)
set_target_properties(test_macro_exclusion PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME macro_exclusion COMMAND test_macro_exclusion)

add_executable(test_d_metric_legalize ops/test_d_metric_legalize.cpp)
target_link_libraries(test_d_metric_legalize PRIVATE ecc_placeopt_core)
set_target_properties(test_d_metric_legalize PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME d_metric_legalize COMMAND test_d_metric_legalize)

add_executable(test_l_shape_fixed_macro ops/test_l_shape_fixed_macro.cpp)
target_link_libraries(test_l_shape_fixed_macro PRIVATE ecc_placeopt_core)
set_target_properties(test_l_shape_fixed_macro PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME l_shape_fixed_macro COMMAND test_l_shape_fixed_macro)

add_executable(test_prefix_segment ops/routability/test_prefix_segment.cpp)
target_link_libraries(test_prefix_segment PRIVATE ecc_placeopt_core)
set_target_properties(test_prefix_segment PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME prefix_segment COMMAND test_prefix_segment)

add_executable(test_routability_state_machine flows/test_routability_state_machine.cpp)
target_link_libraries(test_routability_state_machine PRIVATE ecc_placeopt_core)
set_target_properties(test_routability_state_machine PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME routability_state_machine COMMAND test_routability_state_machine)
if(ECC_PLACEOPT_ENABLE_CUDA)
  add_test(NAME cuda_star_pin_pair COMMAND test_star_pin_pair --cuda)
  set_tests_properties(cuda_star_pin_pair PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME cuda_coalesced_steiner COMMAND test_coalesced_steiner --cuda)
  set_tests_properties(cuda_coalesced_steiner PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME cuda_star_boundary_damping COMMAND test_star_boundary_damping --cuda)
  set_tests_properties(cuda_star_boundary_damping PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME cuda_dynamic_refresh COMMAND test_dynamic_refresh --cuda)
  set_tests_properties(cuda_dynamic_refresh PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME cuda_macro_exclusion COMMAND test_macro_exclusion --cuda)
  set_tests_properties(cuda_macro_exclusion PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_executable(test_runtime_profile test_runtime_profile.cpp)
target_link_libraries(test_runtime_profile PRIVATE ecc_placeopt_core)
set_target_properties(test_runtime_profile PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME runtime_profile COMMAND test_runtime_profile)

add_executable(test_projection_runtime_refresh flows/test_projection_runtime_refresh.cpp)
target_link_libraries(test_projection_runtime_refresh PRIVATE ecc_placeopt_core)
set_target_properties(test_projection_runtime_refresh PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME projection_runtime_refresh COMMAND test_projection_runtime_refresh)

add_executable(test_continuous_early_stop flows/test_continuous_early_stop.cpp)
target_link_libraries(test_continuous_early_stop PRIVATE ecc_placeopt_core)
set_target_properties(test_continuous_early_stop PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME continuous_early_stop COMMAND test_continuous_early_stop)

add_executable(test_timing_objective_policy flows/test_timing_objective_policy.cpp)
target_link_libraries(test_timing_objective_policy PRIVATE ecc_placeopt_core)
set_target_properties(test_timing_objective_policy PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME timing_objective_policy COMMAND test_timing_objective_policy)

add_executable(test_gp_continuation flows/test_gp_continuation.cpp)
target_link_libraries(test_gp_continuation PRIVATE ecc_placeopt_core)
set_target_properties(test_gp_continuation PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME gp_continuation COMMAND test_gp_continuation)

add_executable(test_sizing_filter flows/test_sizing_filter.cpp)
target_link_libraries(test_sizing_filter PRIVATE ecc_placeopt_core)
set_target_properties(test_sizing_filter PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME sizing_filter COMMAND test_sizing_filter)

add_executable(test_buffering_filter flows/test_buffering_filter.cpp)
target_link_libraries(test_buffering_filter PRIVATE ecc_placeopt_core)
set_target_properties(test_buffering_filter PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME buffering_filter COMMAND test_buffering_filter)

if(ECC_PLACEOPT_BUILD_DEV_TOOLS)
  add_test(NAME no_python_runtime_timing_objective
    COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:eval_timing_objective>
            -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)
endif()

add_executable(test_numpy_compat test_numpy_compat.cpp)
target_link_libraries(test_numpy_compat PRIVATE ecc_placeopt_core)
set_target_properties(test_numpy_compat PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME numpy_compat COMMAND test_numpy_compat)

add_executable(test_cell_padding ops/test_cell_padding.cpp)
target_link_libraries(test_cell_padding PRIVATE ecc_placeopt_core)
set_target_properties(test_cell_padding PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME cell_padding COMMAND test_cell_padding)

add_executable(test_detailed_place_timing_weights ops/test_detailed_place_timing_weights.cpp)
target_link_libraries(test_detailed_place_timing_weights PRIVATE ecc_placeopt_core)
set_target_properties(test_detailed_place_timing_weights PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME detailed_place_timing_weights COMMAND test_detailed_place_timing_weights)

add_executable(test_detailed_place_star_tdp ops/test_detailed_place_star_tdp.cpp)
target_link_libraries(test_detailed_place_star_tdp PRIVATE ecc_placeopt_core)
set_target_properties(test_detailed_place_star_tdp PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME detailed_place_star_tdp COMMAND test_detailed_place_star_tdp)

add_executable(test_row_parity_pin_flip ops/test_row_parity_pin_flip.cpp)
target_link_libraries(test_row_parity_pin_flip PRIVATE ecc_placeopt_core)
set_target_properties(test_row_parity_pin_flip PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME row_parity_pin_flip COMMAND test_row_parity_pin_flip)
add_test(NAME no_python_runtime_row_parity_pin_flip
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_row_parity_pin_flip>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_lgdp_p0_bugfixes ops/test_lgdp_p0_bugfixes.cpp)
target_link_libraries(test_lgdp_p0_bugfixes PRIVATE ecc_placeopt_core)
set_target_properties(test_lgdp_p0_bugfixes PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME lgdp_p0_bugfixes COMMAND test_lgdp_p0_bugfixes)
add_test(NAME no_python_runtime_lgdp_p0_bugfixes
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_lgdp_p0_bugfixes>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_global_swap_serial_parity ops/test_global_swap_serial_parity.cpp)
target_include_directories(test_global_swap_serial_parity PRIVATE ${PROJECT_SOURCE_DIR}/src/ops)
target_link_libraries(test_global_swap_serial_parity PRIVATE global_swap_cpp)
add_test(NAME global_swap_serial_parity COMMAND test_global_swap_serial_parity)

add_executable(test_ism_sequential_parity ops/test_ism_sequential_parity.cpp)
target_include_directories(test_ism_sequential_parity PRIVATE ${PROJECT_SOURCE_DIR}/src/ops)
target_link_libraries(test_ism_sequential_parity PRIVATE independent_set_matching_sequential_cpp)
add_test(NAME ism_sequential_parity COMMAND test_ism_sequential_parity)

# Op wrappers (P3.3), ported from dreamplace:tests/ops/*_unittest.py.
foreach(op IN ITEMS pin_pos hpwl weighted_average_wirelength logsumexp_wirelength steiner_topo rc_timing gr_parasitics)
  add_executable(test_${op} ops/${op}/test_${op}.cpp)
  target_link_libraries(test_${op} PRIVATE ecc_placeopt_core)
  set_target_properties(test_${op} PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
  add_test(NAME ${op} COMMAND test_${op})
endforeach()

add_executable(test_spef_rc_network ops/gr_parasitics/test_spef_rc_network.cpp)
target_link_libraries(test_spef_rc_network PRIVATE ecc_placeopt_core ZLIB::ZLIB)
set_target_properties(test_spef_rc_network PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME spef_rc_network COMMAND test_spef_rc_network)

add_executable(test_openroad_steiner_pd test_openroad_steiner_pd.cpp)
target_link_libraries(test_openroad_steiner_pd PRIVATE ecc_placeopt_core)
set_target_properties(test_openroad_steiner_pd PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME openroad_steiner_pd COMMAND test_openroad_steiner_pd)

# Timing ops (P4): one test executable per migrated source file.
add_executable(test_timing_native ops/timing_propagation/test_timing_native.cpp)
target_link_libraries(test_timing_native PRIVATE ecc_placeopt_core)
set_target_properties(test_timing_native PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME timing_native COMMAND test_timing_native)
add_executable(test_timing_propagation ops/timing_propagation/test_timing_propagation.cpp)
target_link_libraries(test_timing_propagation PRIVATE ecc_placeopt_core)
set_target_properties(test_timing_propagation PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME timing_propagation COMMAND test_timing_propagation)
add_executable(test_critical_paths ops/timing_propagation/test_critical_paths.cpp)
target_link_libraries(test_critical_paths PRIVATE ecc_placeopt_core)
set_target_properties(test_critical_paths PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME critical_paths COMMAND test_critical_paths)
add_executable(test_cell_modeling ops/cell_modeling/test_cell_modeling.cpp)
target_link_libraries(test_cell_modeling PRIVATE ecc_placeopt_core)
set_target_properties(test_cell_modeling PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME cell_modeling COMMAND test_cell_modeling)
add_executable(test_size_interpolated_pin ops/size_interpolated_pin/test_size_interpolated_pin.cpp)
target_link_libraries(test_size_interpolated_pin PRIVATE ecc_placeopt_core)
set_target_properties(test_size_interpolated_pin PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME size_interpolated_pin COMMAND test_size_interpolated_pin)

add_executable(test_gate_projection ops/gate_projection/test_gate_projection.cpp)
target_link_libraries(test_gate_projection PRIVATE ecc_placeopt_core)
set_target_properties(test_gate_projection PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME gate_projection COMMAND test_gate_projection)

add_executable(test_sparse_timing ops/timing_propagation/test_sparse_timing.cpp)
target_link_libraries(test_sparse_timing PRIVATE ecc_placeopt_core)
set_target_properties(test_sparse_timing PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME sparse_timing COMMAND test_sparse_timing)

add_executable(test_incremental_sizing_engine ops/timing_propagation/test_incremental_sizing_engine.cpp)
target_link_libraries(test_incremental_sizing_engine PRIVATE ecc_placeopt_core)
set_target_properties(test_incremental_sizing_engine PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME incremental_sizing_engine COMMAND test_incremental_sizing_engine)

add_executable(test_incremental_buffering_engine ops/timing_propagation/test_incremental_buffering_engine.cpp)
target_link_libraries(test_incremental_buffering_engine PRIVATE ecc_placeopt_core)
set_target_properties(test_incremental_buffering_engine PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME incremental_buffering_engine COMMAND test_incremental_buffering_engine)

add_executable(test_incremental_rat_and_early_stop ops/timing_propagation/test_incremental_rat_and_early_stop.cpp)
target_link_libraries(test_incremental_rat_and_early_stop PRIVATE ecc_placeopt_core)
set_target_properties(test_incremental_rat_and_early_stop PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME incremental_rat_and_early_stop COMMAND test_incremental_rat_and_early_stop)

add_executable(test_candidate_timing_provider ops/buffer_insertion/test_candidate_timing_provider.cpp)
target_link_libraries(test_candidate_timing_provider PRIVATE ecc_placeopt_core)
set_target_properties(test_candidate_timing_provider PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME candidate_timing_provider COMMAND test_candidate_timing_provider)
add_test(NAME candidate_timing_provider_tensor_reference COMMAND test_candidate_timing_provider --tensor-reference)

add_executable(test_virtual_cell_density ops/buffer_insertion/test_virtual_cell_density.cpp)
target_link_libraries(test_virtual_cell_density PRIVATE ecc_placeopt_core)
set_target_properties(test_virtual_cell_density PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME virtual_cell_density COMMAND test_virtual_cell_density)

add_executable(test_segment_count_timing_provider ops/buffer_insertion/test_segment_count_timing_provider.cpp)
target_link_libraries(test_segment_count_timing_provider PRIVATE ecc_placeopt_core)
set_target_properties(test_segment_count_timing_provider PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME segment_count_timing_provider COMMAND test_segment_count_timing_provider)
add_test(NAME segment_count_timing_provider_native_transfer
  COMMAND test_segment_count_timing_provider --native-transfer)
add_executable(test_segment_count_topology ops/buffer_insertion/test_segment_count_topology.cpp)
target_link_libraries(test_segment_count_topology PRIVATE ecc_placeopt_core)
set_target_properties(test_segment_count_topology PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME segment_count_topology COMMAND test_segment_count_topology)
add_executable(test_segment_count_scheduler ops/buffer_insertion/test_segment_count_scheduler.cpp)
target_link_libraries(test_segment_count_scheduler PRIVATE ecc_placeopt_core)
set_target_properties(test_segment_count_scheduler PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME segment_count_scheduler COMMAND test_segment_count_scheduler)

add_executable(test_candidate_scheduler ops/buffer_insertion/test_candidate_scheduler.cpp)
target_link_libraries(test_candidate_scheduler PRIVATE ecc_placeopt_core)
set_target_properties(test_candidate_scheduler PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME candidate_scheduler COMMAND test_candidate_scheduler)

add_executable(test_candidate_buffer_runner ops/buffer_insertion/test_candidate_buffer_runner.cpp)
target_link_libraries(test_candidate_buffer_runner PRIVATE ecc_placeopt_core)
set_target_properties(test_candidate_buffer_runner PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME candidate_buffer_runner COMMAND test_candidate_buffer_runner)

add_executable(test_early_timing ops/timing_propagation/test_early_propagation.cpp)
target_link_libraries(test_early_timing PRIVATE ecc_placeopt_core)
set_target_properties(test_early_timing PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME early_timing COMMAND test_early_timing)

add_executable(test_hold_schema ops/placeio_ecc/test_hold_schema.cpp)
target_link_libraries(test_hold_schema PRIVATE ecc_placeopt_core)
set_target_properties(test_hold_schema PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME hold_schema COMMAND test_hold_schema)

if(ECC_PLACEOPT_BUILD_DEV_TOOLS)
  add_test(NAME no_python_runtime_early_timing
    COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:eval_early_timing>
            -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)
endif()

add_executable(test_net_weighting ops/timing_net_weighting/test_net_weighting.cpp)
target_link_libraries(test_net_weighting PRIVATE ecc_placeopt_core)
set_target_properties(test_net_weighting PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME net_weighting COMMAND test_net_weighting)

if(ECC_PLACEOPT_BUILD_DEV_TOOLS)
  add_test(NAME no_python_runtime_timing
    COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:eval_timing_propagation>
            -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)
  add_test(NAME no_python_runtime_timing_chain
    COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:eval_timing_chain>
            -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)
  foreach(tool IN ITEMS eval_sparse_paths eval_timing_pruning eval_net_weighting write_path_reports eval_pin_timing_reports eval_segment_count_transfer eval_candidate_transfer eval_gradient_projection eval_pin2pin_transaction eval_legacy_weighting eval_cell_modeling eval_cell_modeling_model eval_gate_projection)
    add_test(NAME no_python_runtime_${tool}
      COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:${tool}>
              -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)
  endforeach()
endif()

# Global placement (P3.4).
add_executable(test_nesterov_accelerated_gradient_optimizer test_nesterov_accelerated_gradient_optimizer.cpp)
target_link_libraries(test_nesterov_accelerated_gradient_optimizer PRIVATE ecc_placeopt_core)
set_target_properties(test_nesterov_accelerated_gradient_optimizer PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME nesterov_accelerated_gradient_optimizer COMMAND test_nesterov_accelerated_gradient_optimizer)

add_executable(test_native_gpugr ops/native_gpugr/test_native_gpugr.cpp)
target_link_libraries(test_native_gpugr PRIVATE ecc_placeopt_core)
set_target_properties(test_native_gpugr PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME native_gpugr COMMAND test_native_gpugr)
if(ECC_PLACEOPT_ENABLE_CUDA)
  add_test(NAME cuda_native_gpugr COMMAND test_native_gpugr --cuda)
  set_tests_properties(cuda_native_gpugr PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_executable(test_sparse_gp_bins flows/test_sparse_gp_bins.cpp)
target_link_libraries(test_sparse_gp_bins PRIVATE ecc_placeopt_core)
set_target_properties(test_sparse_gp_bins PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME sparse_gp_bins COMMAND test_sparse_gp_bins)

add_executable(test_physyn_hfn_scale test_physyn_hfn_scale.cpp)
target_link_libraries(test_physyn_hfn_scale PRIVATE ecc_placeopt_core)
set_target_properties(test_physyn_hfn_scale PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME physyn_hfn_scale COMMAND test_physyn_hfn_scale)
add_test(NAME no_python_runtime_physyn_hfn_scale
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_physyn_hfn_scale>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_gp_p0_fixes flows/test_gp_p0_fixes.cpp)
target_link_libraries(test_gp_p0_fixes PRIVATE ecc_placeopt_core)
set_target_properties(test_gp_p0_fixes PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME gp_p0_fixes COMMAND test_gp_p0_fixes)
add_test(NAME no_python_runtime_gp_p0_fixes
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_gp_p0_fixes>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_hfn_4096_rc_egr test_hfn_4096_rc_egr.cpp)
target_link_libraries(test_hfn_4096_rc_egr PRIVATE ecc_placeopt_core)
set_target_properties(test_hfn_4096_rc_egr PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME hfn_4096_rc_egr COMMAND test_hfn_4096_rc_egr)
add_test(NAME no_python_runtime_hfn_4096_rc_egr
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_hfn_4096_rc_egr>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_gp_lshape_and_buffer_compliance flows/test_gp_lshape_and_buffer_compliance.cpp)
target_link_libraries(test_gp_lshape_and_buffer_compliance PRIVATE ecc_placeopt_core)
set_target_properties(test_gp_lshape_and_buffer_compliance PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME gp_lshape_and_buffer_compliance COMMAND test_gp_lshape_and_buffer_compliance)
add_test(NAME no_python_runtime_gp_lshape_and_buffer_compliance
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_gp_lshape_and_buffer_compliance>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_clock_gating_hold_and_inout_protection test_clock_gating_hold_and_inout_protection.cpp)
target_link_libraries(test_clock_gating_hold_and_inout_protection PRIVATE ecc_placeopt_core)
set_target_properties(test_clock_gating_hold_and_inout_protection PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME clock_gating_hold_and_inout_protection COMMAND test_clock_gating_hold_and_inout_protection)
add_test(NAME no_python_runtime_clock_gating_hold_and_inout_protection
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_clock_gating_hold_and_inout_protection>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_pin_tristate_drv_and_icg_guards test_pin_tristate_drv_and_icg_guards.cpp)
target_link_libraries(test_pin_tristate_drv_and_icg_guards PRIVATE ecc_placeopt_core)
set_target_properties(test_pin_tristate_drv_and_icg_guards PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME pin_tristate_drv_and_icg_guards COMMAND test_pin_tristate_drv_and_icg_guards)
add_test(NAME no_python_runtime_pin_tristate_drv_and_icg_guards
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_pin_tristate_drv_and_icg_guards>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_seq_trial_guards test_seq_trial_guards.cpp)
target_link_libraries(test_seq_trial_guards PRIVATE ecc_placeopt_core)
set_target_properties(test_seq_trial_guards PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME seq_trial_guards COMMAND test_seq_trial_guards)
add_test(NAME no_python_runtime_seq_trial_guards
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_seq_trial_guards>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_dp_mig_07_12 flows/test_dp_mig_07_12.cpp)
target_link_libraries(test_dp_mig_07_12 PRIVATE ecc_placeopt_core)
set_target_properties(test_dp_mig_07_12 PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME dp_mig_07_12 COMMAND test_dp_mig_07_12)
add_test(NAME no_python_runtime_dp_mig_07_12
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_dp_mig_07_12>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_dp_mig_06 flows/test_dp_mig_06.cpp)
target_link_libraries(test_dp_mig_06 PRIVATE ecc_placeopt_core)
set_target_properties(test_dp_mig_06 PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME dp_mig_06 COMMAND test_dp_mig_06)
add_test(NAME no_python_runtime_dp_mig_06
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_dp_mig_06>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_dp_mig_05 flows/test_dp_mig_05.cpp)
target_link_libraries(test_dp_mig_05 PRIVATE ecc_placeopt_core)
set_target_properties(test_dp_mig_05 PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME dp_mig_05 COMMAND test_dp_mig_05)
add_test(NAME no_python_runtime_dp_mig_05
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_dp_mig_05>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)

add_executable(test_route_opt_guards flows/test_route_opt_guards.cpp)
target_link_libraries(test_route_opt_guards PRIVATE ecc_flows_unified EccTools::placeopt_native)
set_target_properties(test_route_opt_guards PROPERTIES BUILD_RPATH "${EccToolsPlaceopt_RUNTIME_DIRS}")
add_test(NAME route_opt_guards COMMAND test_route_opt_guards)
add_test(NAME no_python_runtime_route_opt_guards
  COMMAND ${CMAKE_COMMAND} -DBINARY=$<TARGET_FILE:test_route_opt_guards>
          -P ${PROJECT_SOURCE_DIR}/cmake/CheckNoPython.cmake)
