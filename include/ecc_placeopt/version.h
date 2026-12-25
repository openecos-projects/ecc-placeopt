#pragma once

#include <string>

namespace ecc_placeopt {

/// Semantic release version of ecc-placeopt, e.g. "0.1.0".
const char* version();

/// ECC-DreamPlace commit the vendored kernels and migrated code follow.
const char* reference_commit();

/// Git commit of ecc-placeopt at build time ("unknown" when unavailable).
const char* git_commit();

/// Whether CUDA kernels were compiled into this build.
bool cuda_built();

/// LibTorch version the library was built against, e.g. "2.11.0".
std::string torch_version();

}  // namespace ecc_placeopt
