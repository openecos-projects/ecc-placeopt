# cmake -DBINARY=<file> -P CheckNoPython.cmake
# Fails if the binary resolves any Python or Python-binding library at runtime.

if(NOT BINARY)
  message(FATAL_ERROR "BINARY is required")
endif()
execute_process(COMMAND ldd ${BINARY} OUTPUT_VARIABLE deps RESULT_VARIABLE status)
if(NOT status EQUAL 0)
  message(FATAL_ERROR "ldd ${BINARY} failed")
endif()
string(REGEX MATCHALL "[^\n]*(libpython|libtorch_python|pybind11)[^\n]*" hits "${deps}")
if(hits)
  message(FATAL_ERROR "${BINARY} depends on Python:\n${hits}")
endif()
message(STATUS "${BINARY}: no Python runtime dependency")
