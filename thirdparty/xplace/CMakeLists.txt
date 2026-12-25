# Xplace GPUGR (CPU) without Python: the common database, the GP database and
# the global router. Sources are copied from ECC-DreamPlace thirdparty/xplace
# (UPSTREAM_COMMIT); the pybind entry points (PyBindCppMain.cpp, BindHelper,
# TimingRouteExport) and CUDA sources are not copied or not built.
set(XPLACE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(XPLACE_SRC ${XPLACE_DIR}/cpp_to_py)

# Xplace's FLUTE is the ISU/OpenROAD FLUTE with a different API from
# DreamPlace's thirdparty/flute; keep it as its own library.
file(GLOB XPLACE_FLUTE_SOURCES ${XPLACE_DIR}/thirdparty/flute/*.cpp)
add_library(xplace_flute STATIC ${XPLACE_FLUTE_SOURCES})
target_include_directories(xplace_flute PUBLIC ${XPLACE_DIR}/thirdparty/flute)
set_target_properties(xplace_flute PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(BISON REQUIRED)
find_package(FLEX REQUIRED)
find_package(ZLIB REQUIRED)
set(XPLACE_VERILOG_OUT ${CMAKE_CURRENT_BINARY_DIR}/verilog)
file(MAKE_DIRECTORY ${XPLACE_VERILOG_OUT})
bison_target(xplace_verilog_parser ${XPLACE_SRC}/common/io/verilog/verilog_parser.yy ${XPLACE_VERILOG_OUT}/verilog_parser.tab.cc)
flex_target(xplace_verilog_lexer ${XPLACE_SRC}/common/io/verilog/verilog_lexer.l ${XPLACE_VERILOG_OUT}/verilog_lexer.yy.cc)
add_flex_bison_dependency(xplace_verilog_lexer xplace_verilog_parser)

file(GLOB_RECURSE XPLACE_COMMON_SOURCES ${XPLACE_SRC}/common/*.cpp)
file(GLOB_RECURSE XPLACE_GGR_SOURCES ${XPLACE_SRC}/gpugr/db/*.cpp ${XPLACE_SRC}/gpugr/gr/*.cpp)
add_library(xplace_ggr STATIC
  ${XPLACE_COMMON_SOURCES} ${FLEX_xplace_verilog_lexer_OUTPUTS} ${BISON_xplace_verilog_parser_OUTPUTS}
  ${XPLACE_SRC}/io_parser/gp/GPDatabase.cpp ${XPLACE_GGR_SOURCES})
target_include_directories(xplace_ggr
  PUBLIC ${XPLACE_DIR}/shim ${XPLACE_SRC} ${XPLACE_SRC}/gpugr/taskflow
  PRIVATE ${XPLACE_SRC}/common/io/verilog ${XPLACE_VERILOG_OUT} ${XPLACE_DIR}/thirdparty/lefdef ${FLEX_INCLUDE_DIRS})
target_compile_definitions(xplace_ggr PUBLIC ENABLE_CUDA=0)
target_compile_options(xplace_ggr PRIVATE -w)
set_target_properties(xplace_ggr PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(xplace_ggr PUBLIC torch xplace_flute
  ${XPLACE_DIR}/thirdparty/lefdef/def58/lib/libdef.a ${XPLACE_DIR}/thirdparty/lefdef/lef58/lib/liblef.a
  ZLIB::ZLIB pthread)
