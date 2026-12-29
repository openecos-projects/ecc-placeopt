set(ECC_PLACEOPT_OPS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/ops)
ecc_placeopt_add_kernels(${ECC_PLACEOPT_OPS_DIR}/modules.txt ${ECC_PLACEOPT_OPS_DIR})

add_library(ecc_steiner STATIC
  resource_paths.cpp
  analysis/steiner/openroad_pd.cc
  analysis/steiner/openroad_flute.cc)
set_target_properties(ecc_steiner PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(ecc_steiner PUBLIC
  ${PROJECT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/analysis/steiner)
target_link_libraries(ecc_steiner PRIVATE Boost::headers ${CMAKE_DL_LIBS})

# Core library. Migrated C++ code (Params, PlaceDB, op wrappers, flows) is added
# here phase by phase. Variants of one op define the same symbols, so each op
# wrapper links the one variant it calls (docs/kernels.md).
add_library(ecc_spef_tree STATIC
  ops/gr_parasitics/src/spef_tree.cpp
)
target_include_directories(ecc_spef_tree PUBLIC ${PROJECT_SOURCE_DIR}/src/ops/gr_parasitics/src)
target_link_libraries(ecc_spef_tree PRIVATE ZLIB::ZLIB)
set_target_properties(ecc_spef_tree PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

add_library(ecc_parasitics STATIC
  parasitics/captbl_3d_model.cpp
)
target_include_directories(ecc_parasitics PUBLIC ${PROJECT_SOURCE_DIR}/include)
set_target_properties(ecc_parasitics PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

add_library(ecc_placeopt_core STATIC
  runtime_profile.cpp
  config/runtime_env.cpp
  config/json_compat.cpp
  config/config_loader.cpp
  version.cpp
  params.cpp
  flows/timing_opt_config.cpp
  flows/timing_placement.cpp
  flows/detailed_place_timing.cpp
  flows/star_tdp.cpp
  flows/candidate_buffering.cpp
  flows/segment_count_buffering.cpp
  flows/timing_net_weighting.cpp
  flows/hold_timing.cpp
  flows/discrete_timing_owner.cpp
  flows/discrete/sizing_filter.cpp
  flows/discrete/buffering_filter.cpp
  flows/discrete/buffer_commit.cpp
  flows/diff_sizing.cpp
  flows/gr_sizing.cpp
  flows/diff_opt.cpp
  flows/projection_runtime_refresh.cpp
  flows/continuous_early_stop.cpp
  flows/gp/continuation.cpp
  flows/gp/midplace_repair.cpp
  flows/repair_buffering.cpp
  flows/flow_profiles_data.cpp
  flows/flow_config.cpp
  numpy_compat.cpp
  numpy_argsort.cpp
  macro_place_db/macro_place_db.cpp
  macro_place_db/macro_place_db_timing.cpp
  ops/placeio_ecc/timing_schema.cpp
  basic_place.cpp
  cell_padding.cpp
  eval_metrics.cpp
  nesterov_accelerated_gradient_optimizer.cpp
  place_obj/place_obj.cpp
  place_obj/timing.cpp
  ops/star_tdp/star_pin_pair.cpp
  ops/star_tdp/coalesced_steiner.cpp
  ops/star_tdp/lcb_ff_clock.cpp
  ops/star_tdp/star_timing_adjoint.cpp
  ops/star_tdp/dynamic_refresh.cpp
  ops/macro_exclusion/row_gap_blockage.cpp
  ops/macro_exclusion/macro_exclusion_field.cpp
  non_linear_place/global_place.cpp
  non_linear_place/legalize_detailed_place.cpp
  non_linear_place/call.cpp
  non_linear_place/timing.cpp
  legalizer.cpp
  timing_model.cpp
  placer.cpp
  ops/pin_pos/pin_pos.cpp
  ops/steiner_topo/steiner_topo.cpp
  ops/net_subgraph_timing/segment_count_live_geometry.cpp
  ops/net_subgraph_timing/segment_count_transfer.cpp
  ops/net_subgraph_timing/candidate_transfer.cpp
  ops/buffer_insertion/candidate_set.cpp
  ops/buffer_insertion/buffer_state.cpp
  ops/buffer_insertion/candidate_timing_provider.cpp
  ops/buffer_insertion/segment_count_topology.cpp
  ops/buffer_insertion/segment_count_scheduler.cpp
  ops/buffer_insertion/segment_count_commit.cpp
  ops/buffer_insertion/segment_count_timing_provider.cpp
  ops/buffer_insertion/virtual_cell_density.cpp
  ops/buffer_insertion/candidate_scheduler.cpp
  ops/buffer_insertion/candidate_buffer_runner.cpp
  ops/buffer_insertion/buffer_commit.cpp
  ops/rc_timing/rc_timing.cpp
  ops/gr_parasitics/gr_parasitics.cpp
  ops/timing_propagation/timing_native.cpp
  ops/timing_propagation/timing_propagation.cpp
  ops/timing_propagation/sparse_timing.cpp
  ops/timing_propagation/sparse_timing_cuda_graph.cpp
  ops/timing_propagation/early_propagation.cpp
  ops/timing_propagation/critical_paths.cpp
  ops/timing_propagation/timing_reports.cpp
  ops/timing_net_weighting/net_weighting.cpp
  ops/pin2pin_attraction/pin2pin_attraction.cpp
  ops/cell_modeling/cell_modeling_op.cpp
  ops/cell_modeling/cell_modeling.cpp
  ops/size_interpolated_pin/size_interpolated_pin.cpp
  ops/gate_projection/gate_projection.cpp
  ops/discrete_gradient_topk/action_tables.cpp
  ops/discrete_gradient_topk/runtime_cells.cpp
  ops/gpugr/xplace_idb_adapter.cpp
  ops/gpugr/xplace_router.cpp
  ops/gpugr/gpugr.cpp
  ops/native_gpugr/src/native_gpugr_cpu.cpp
  ops/native_gpugr/routing_maps.cpp
  ops/native_gpugr/native_gpugr.cpp
  ops/adjust_node_area/adjust_node_area.cpp
  ops/routability/enhanced_inflation_controller.cpp
  ops/routability/routability_controller.cpp
  ops/routability/l_shape_routability.cpp
  ops/routability/fast_egr_adapter.cpp
  ops/steiner_topo/egr_l_direction.cpp
  place_obj/l_shape.cpp
  flows/l_shape_iteration.cpp
  flows/congestion_inflation.cpp
  ops/timing_propagation/discrete_actions.cpp
  ops/timing_propagation/action_cell_aat.cpp
  ops/hpwl/hpwl.cpp
  ops/move_boundary/move_boundary.cpp
  ops/weighted_average_wirelength/weighted_average_wirelength.cpp
  ops/logsumexp_wirelength/logsumexp_wirelength.cpp
  ops/dct/discrete_spectral_transform.cpp
  ops/dct/dct2_fft2.cpp
  ops/electric_potential/electric_overflow.cpp
  ops/electric_potential/electric_potential.cpp
  ops/pin_weight_sum/pin_weight_sum.cpp
  ops/legality_check/legality_check.cpp
  ops/macro_legalize/macro_legalize.cpp
  ops/greedy_legalize/greedy_legalize.cpp
  ops/abacus_legalize/abacus_legalize.cpp
  ops/detailed_place/detailed_place_op.cpp
  ops/k_reorder/k_reorder.cpp
  ops/independent_set_matching/independent_set_matching.cpp
  ops/global_swap/global_swap.cpp
  ops/rmst_wl/rmst_wl.cpp
  ops/draw_place/draw_place.cpp)

add_library(ecc_export_sanitizer STATIC io/export_sanitizer.cpp)
target_include_directories(ecc_export_sanitizer PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ecc_export_sanitizer PUBLIC EccTools::placeopt_native Boost::headers ZLIB::ZLIB)
set_target_properties(ecc_export_sanitizer PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
target_include_directories(ecc_placeopt_core PUBLIC
  ${PROJECT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/analysis/steiner
  ${ECC_PLACEOPT_OPS_DIR}/timing_propagation/src)
set_source_files_properties(version.cpp PROPERTIES
  COMPILE_DEFINITIONS "ECC_PLACEOPT_VERSION_STR=\"${PROJECT_VERSION}\";ECC_PLACEOPT_GIT_COMMIT_STR=\"${ECC_PLACEOPT_GIT_COMMIT}\"")
# ops/gpugr/xplace_idb_adapter.cpp reads live idm/iDB headers (which use C++20 features).
get_target_property(_ecc_iface_incs EccTools::placeopt_native INTERFACE_INCLUDE_DIRECTORIES)
foreach(_inc IN LISTS _ecc_iface_incs)
  if(_inc MATCHES "(.*/src)/platform/data_manager$")
    set(_ecc_src_root "${CMAKE_MATCH_1}")
    set_source_files_properties(macro_place_db/macro_place_db.cpp ops/gpugr/xplace_idb_adapter.cpp ops/native_gpugr/routing_maps.cpp analysis/parasitic_estimator.cpp io/export_sanitizer.cpp PROPERTIES
      COMPILE_OPTIONS "-std=gnu++20"
      INCLUDE_DIRECTORIES "${_ecc_src_root};${_ecc_src_root}/database/data/design/db_design;${_ecc_src_root}/database/data/design/db_layout;${_ecc_src_root}/database/data/design/db_property;${_ecc_src_root}/database/basic;${_ecc_src_root}/database/basic/geometry;${_ecc_src_root}/database/data/geometry;${_ecc_src_root}/database/manager/builder;${_ecc_src_root}/database/manager/builder/def_builder;${_ecc_src_root}/database/manager/builder/lef_builder;${_ecc_src_root}/database/manager/builder/verilog_builder;${_ecc_src_root}/database/manager/builder/json_builder;${_ecc_src_root}/database/manager/builder/gds_builder;${_ecc_src_root}/database/manager/builder/data_builder;${_ecc_src_root}/database/manager/builder/geometry_builder;${_ecc_src_root}/database/manager/service/def_service;${_ecc_src_root}/database/manager/service/lef_service;${_ecc_src_root}/database/manager/parser;${_ecc_src_root}/database/manager/parser/json;${_ecc_src_root}/database/manager/parser/liberty;${_ecc_src_root}/database/manager/parser/spef;${_ecc_src_root}/database/manager/parser/vcd;${_ecc_src_root}/platform/data_manager/config;${_ecc_src_root}/platform/data_manager/checker;${_ecc_src_root}/operation;${_ecc_src_root}/operation/iSTA/interface;${_ecc_src_root}/interface/tcl/tcl_engine;${_ecc_src_root}/utility;${_ecc_src_root}/utility/json;${_ecc_src_root}/third_party;${_ecc_src_root}/third_party/json;${_ecc_src_root}/third_party/lefdef/def;${_ecc_src_root}/third_party/lefdef/def/def;${_ecc_src_root}/third_party/lefdef/def/defzlib;${_ecc_src_root}/third_party/lefdef/lef;${_ecc_src_root}/third_party/parser/liberty")
  endif()
endforeach()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_sources(ecc_placeopt_core PRIVATE numpy_argsort_avx2.cpp numpy_argsort_avx512.cpp)
  set_source_files_properties(numpy_argsort.cpp PROPERTIES COMPILE_DEFINITIONS ECC_PLACEOPT_X86_ARGSORT)
  set_source_files_properties(numpy_argsort_avx2.cpp numpy_argsort_avx512.cpp PROPERTIES
    INCLUDE_DIRECTORIES ${PROJECT_SOURCE_DIR}/thirdparty/x86-simd-sort/src)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # On GCC, ISA selection is scoped via #pragma GCC target inside each TU AFTER
    # standard headers are parsed, preventing AVX2/AVX-512 instructions from leaking
    # into generic std::* COMDAT templates on older x86-64 CPUs.
    set_source_files_properties(numpy_argsort_avx2.cpp numpy_argsort_avx512.cpp PROPERTIES
      COMPILE_OPTIONS "-fvisibility=hidden")
  else()
    set_source_files_properties(numpy_argsort_avx2.cpp PROPERTIES
      COMPILE_OPTIONS "-mavx2;-mpopcnt;-fvisibility=hidden")
    set_source_files_properties(numpy_argsort_avx512.cpp PROPERTIES
      COMPILE_OPTIONS "-mavx2;-mavx512f;-mavx512dq;-mavx512vl;-mpopcnt;-fvisibility=hidden")
  endif()
endif()
# Stage DreamPlace ICCAD2015 and Xplace GPUGR FLUTE lookup tables under
# <build>/share/ecc-placeopt/ so out-of-tree build/CTest binaries resolve them
# at runtime without baking ${PROJECT_SOURCE_DIR} into compiled objects.
foreach(_lut_file IN ITEMS POWV9.dat POST9.dat)
  configure_file(
    "${PROJECT_SOURCE_DIR}/thirdparty/flute/lut.ICCAD2015/${_lut_file}"
    "${CMAKE_BINARY_DIR}/share/ecc-placeopt/flute/lut.ICCAD2015/${_lut_file}"
    COPYONLY)
  configure_file(
    "${PROJECT_SOURCE_DIR}/thirdparty/xplace/thirdparty/flute/${_lut_file}"
    "${CMAKE_BINARY_DIR}/share/ecc-placeopt/xplace/flute/${_lut_file}"
    COPYONLY)
endforeach()
# The CUDA wheel exports an older std::filesystem implementation in libtorch.
# Resolve standard-library symbols from our compiler's runtime first; mixing
# its recursive_directory_iterator with libtorch's remove_all can call a null
# weak __erase symbol when GPUGR removes a nonempty temporary directory.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_link_libraries(ecc_placeopt_core PUBLIC stdc++)
endif()
target_link_libraries(ecc_placeopt_core PUBLIC torch nlohmann_json EccTools::placeopt_native ecc_export_sanitizer ecc_steiner ecc_parasitics ${CMAKE_DL_LIBS})
if(TARGET EccTools::ieco)
  add_library(ecc_legalize STATIC
    legalizer/incremental_abacus.cpp
    legalizer/placement_checker.cpp
    legalizer/legalize_core.cpp)
  target_include_directories(ecc_legalize PUBLIC ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ecc_legalize PUBLIC EccTools::ieco Boost::headers)
  set_target_properties(ecc_legalize PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

  add_library(ecc_analysis STATIC
    analysis/tech_design_scale.cpp
    analysis/parasitic_estimator.cpp
    analysis/local_cone_evaluator.cpp
    analysis/physical_field_port.cpp
    analysis/critical_cone_graph.cpp)
  target_include_directories(ecc_analysis PUBLIC ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ecc_analysis PUBLIC EccTools::ieco ecc_legalize ecc_parasitics PRIVATE ecc_steiner ecc_spef_tree)
  set_target_properties(ecc_analysis PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

  add_library(ecc_abc_bridge STATIC
    db/abc_bridge/abc_liberty_builder.cpp
    db/abc_bridge/cone_extractor.cpp
    db/abc_bridge/cone_splicer.cpp)
  target_include_directories(ecc_abc_bridge PUBLIC ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ecc_abc_bridge PUBLIC EccTools::ieco ecc_analysis)
  if(TARGET ecc_abc)
    target_link_libraries(ecc_abc_bridge PUBLIC ecc_abc)
    target_compile_definitions(ecc_abc_bridge PUBLIC ECC_PLACEOPT_HAS_ABC=1)
  else()
    target_compile_definitions(ecc_abc_bridge PUBLIC ECC_PLACEOPT_HAS_ABC=0)
  endif()
  set_target_properties(ecc_abc_bridge PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

  add_library(ecc_opt STATIC
    opt/candidates/vt_groups.cpp
    opt/candidates/delay_penalty.cpp
    opt/candidates/cell_candidates.cpp
    opt/buffering/buffered_net.cpp
    opt/buffering/vg_cuda.cpp
    opt/buffering/gobi_cuda.cpp
    opt/buffering/van_ginneken.cpp
    opt/buffering/pbbi.cpp
    opt/buffering/gobi.cpp
    opt/buffering/path_search.cpp
    opt/buffering/hfn_tree_solver.cpp
    opt/buffering/spatial_hfn.cpp
    opt/repair/remove_buffers.cpp
    opt/repair/repair_design.cpp
    opt/repair/repair_hold.cpp
    opt/repair/analytical_sizer.cpp
    opt/repair/setup_ops.cpp
    opt/repair/repair_setup.cpp
    opt/repair/cone_opt.cpp
    opt/repair/repeater_tree_opt.cpp
    opt/repair/area_recovery.cpp
    opt/resyn/abc_resyn.cpp
    opt/resyn/lowstack_cone_resyn.cpp
    opt/resyn/phase2_resyn.cpp
    opt/resyn/and_or_path_restructurer.cpp
    opt/resyn/module_a_electrical.cpp
    opt/resyn/local_window_resyn.cpp
    opt/resyn/mincut_cone_partitioner.cpp
    opt/resyn/midplace_resyn_verifier.cpp
    opt/phymap/phymap_library.cpp
    opt/phymap/phymap_aig.cpp
    opt/phymap/phymap_mapper.cpp
    opt/phymap/phymap_resyn.cpp)
  target_include_directories(ecc_opt PUBLIC ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ecc_opt PUBLIC EccTools::ieco ecc_legalize ecc_analysis ecc_abc_bridge)
  set_target_properties(ecc_opt PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  if(ECC_PLACEOPT_ENABLE_CUDA)
    add_library(ecc_opt_cuda_kernels STATIC
      opt/buffering/vg_cuda.cu
      opt/buffering/gobi_cuda.cu)
    target_include_directories(ecc_opt_cuda_kernels PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_link_libraries(ecc_opt_cuda_kernels PRIVATE CUDA::cudart)
    set_target_properties(ecc_opt_cuda_kernels PROPERTIES
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED ON
      POSITION_INDEPENDENT_CODE ON)
    # Enforce exact IEEE-754 parity between GPU VG/GOBI and CPU reference (--fmad=false).
    target_compile_options(ecc_opt_cuda_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    target_compile_definitions(ecc_opt PUBLIC ECC_PLACEOPT_HAS_OPT_CUDA=1)
    target_link_libraries(ecc_opt PUBLIC ecc_opt_cuda_kernels CUDA::cudart)
  else()
    target_compile_definitions(ecc_opt PUBLIC ECC_PLACEOPT_HAS_OPT_CUDA=0)
  endif()

  add_library(ecc_clock STATIC
    clock/cts_driver.cpp
    clock/useful_skew.cpp)
  target_include_directories(ecc_clock PUBLIC ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ecc_clock PUBLIC EccTools::ieco EccTools::placeopt_native ecc_analysis nlohmann_json)
  set_target_properties(ecc_clock PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

  add_library(ecc_flows_unified STATIC
    flows/unified_flow_types.cpp
    flows/place_opt_unified.cpp
    flows/ccopt_unified.cpp
    flows/route_opt_unified.cpp)
  target_include_directories(ecc_flows_unified PUBLIC ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(ecc_flows_unified PUBLIC
    EccTools::ieco EccTools::placeopt_native ecc_export_sanitizer ecc_legalize ecc_analysis ecc_abc_bridge
    ecc_opt ecc_clock nlohmann_json)
  set_target_properties(ecc_flows_unified PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)

  target_link_libraries(ecc_placeopt_core PUBLIC
    EccTools::ieco ecc_legalize ecc_analysis ecc_abc_bridge ecc_opt ecc_clock ecc_flows_unified)
  target_compile_definitions(ecc_placeopt_core PUBLIC ECC_PLACEOPT_HAS_IECO=1)
else()
  target_compile_definitions(ecc_placeopt_core PUBLIC ECC_PLACEOPT_HAS_IECO=0)
endif()
if(TARGET ecc_abc)
  target_link_libraries(ecc_placeopt_core PUBLIC ecc_abc)
  target_compile_definitions(ecc_placeopt_core PUBLIC ECC_PLACEOPT_HAS_ABC=1)
else()
  target_compile_definitions(ecc_placeopt_core PUBLIC ECC_PLACEOPT_HAS_ABC=0)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(ecc_placeopt_core PRIVATE OpenMP::OpenMP_CXX)
endif()
target_compile_definitions(ecc_placeopt_core PUBLIC ECC_PLACEOPT_HAS_CUDA=$<BOOL:${ECC_PLACEOPT_ENABLE_CUDA}>)
if(ECC_PLACEOPT_ENABLE_CUDA)
  # The upstream CUDA entry point returned py::dict. Compile its unchanged
  # kernels separately and use the typed native adapter for the host wrapper.
  add_library(candidate_transfer_cuda_kernels STATIC
    ops/net_subgraph_timing/src/segment_transfer_cuda_kernel.cu
    ops/net_subgraph_timing/src/candidate_sink_gradients.cu)
  target_include_directories(candidate_transfer_cuda_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ops)
  target_link_libraries(candidate_transfer_cuda_kernels PRIVATE torch CUDA::cudart)
  set_target_properties(candidate_transfer_cuda_kernels PROPERTIES CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
  add_library(rc_timing_cuda_kernels STATIC
    ops/rc_timing/src/rc_timing_cuda_kernel.cu)
  target_include_directories(rc_timing_cuda_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ops)
  target_link_libraries(rc_timing_cuda_kernels PRIVATE torch CUDA::cudart)
  set_target_properties(rc_timing_cuda_kernels PROPERTIES CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
  add_library(native_gpugr_cuda_kernels STATIC
    ops/native_gpugr/src/gpu_rsmt_cuda_kernel.cu
    ops/native_gpugr/src/gpu_router_cuda_kernel.cu)
  target_include_directories(native_gpugr_cuda_kernels PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(native_gpugr_cuda_kernels PRIVATE CUDA::cudart)
  set_target_properties(native_gpugr_cuda_kernels PROPERTIES CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
  add_library(gp_fused_cuda_kernels STATIC
    ops/routability/src/deterministic_gather_cuda_kernel.cu
    ops/star_tdp/star_pin_pair_cuda_kernel.cu
    ops/star_tdp/coalesced_steiner_cuda_kernel.cu
    ops/macro_exclusion/macro_exclusion_cuda_kernel.cu)
  target_include_directories(gp_fused_cuda_kernels PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(gp_fused_cuda_kernels PRIVATE torch CUDA::cudart)
  set_target_properties(gp_fused_cuda_kernels PROPERTIES CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
  target_sources(ecc_placeopt_core PRIVATE
    ops/net_subgraph_timing/candidate_transfer_cuda.cpp
    ops/rc_timing/src/rc_timing_cuda.cpp
    ops/native_gpugr/src/native_gpugr_cuda.cpp)
  target_link_libraries(ecc_placeopt_core PRIVATE candidate_transfer_cuda_kernels rc_timing_cuda_kernels native_gpugr_cuda_kernels gp_fused_cuda_kernels)
  target_link_libraries(ecc_placeopt_core PRIVATE
    pin_pos_cuda hpwl_cuda hpwl_cuda_atomic move_boundary_cuda pin_weight_sum_cuda
    weighted_average_wirelength_cuda_merged logsumexp_wirelength_cuda_merged
    dct2_fft2_cuda electric_potential_cuda lut_entry_2d_cuda
    cell_modeling_cuda size_interpolated_pin_cuda adjust_node_area_cuda update_pin_offset_cuda
    segment_compaction_cuda prefix_segment_cuda pin2pin_attraction_cuda
    k_reorder_cuda independent_set_matching_cuda global_swap_cuda)
endif()
# Xplace GPUGR (P6): CPU router and parsers, built without Python.
target_link_libraries(ecc_placeopt_core PRIVATE xplace_ggr ecc_spef_tree ZLIB::ZLIB)
# Public path/traversal result types use the original native header.
target_link_libraries(ecc_placeopt_core PUBLIC timing_propagation_cpp Boost::headers)
# CPU kernel variant behind each op wrapper above.
target_link_libraries(ecc_placeopt_core PRIVATE
  pin_pos_cpp hpwl_cpp hpwl_cpp_atomic move_boundary_cpp
  steiner_topo_cpp adjust_node_area_cpp update_pin_offset_cpp segment_compaction_cpp prefix_segment_cpp
  rc_timing_cpp
  lut_entry_2d_cpp
  cell_modeling_cpp size_interpolated_pin_cpp discrete_gradient_topk_cpp
  weighted_average_wirelength_cpp_merged logsumexp_wirelength_cpp_merged
  dct2_fft2_cpp electric_potential_cpp pin_weight_sum_cpp
  legality_check_cpp macro_legalize_cpp greedy_legalize_cpp abacus_legalize_cpp
  k_reorder_cpp independent_set_matching_cpp global_swap_concurrent_cpp rmst_wl_cpp draw_place_cpp)

# Builds every kernel module, so `cmake --build . --target ecc_placeopt_kernels`
# proves the vendored kernels compile without Python.
add_custom_target(ecc_placeopt_kernels ALL DEPENDS utility_cxx ${ECC_PLACEOPT_KERNEL_MODULES})
set(ECC_PLACEOPT_KERNEL_MODULES ${ECC_PLACEOPT_KERNEL_MODULES} PARENT_SCOPE)
