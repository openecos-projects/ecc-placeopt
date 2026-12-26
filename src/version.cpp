#include <ecc_placeopt/version.h>

#include <torch/version.h>

#ifndef ECC_PLACEOPT_VERSION_STR
#define ECC_PLACEOPT_VERSION_STR "0.1.0"
#endif

#ifndef ECC_PLACEOPT_GIT_COMMIT_STR
#define ECC_PLACEOPT_GIT_COMMIT_STR "unknown"
#endif

namespace ecc_placeopt {

const char* version() { return ECC_PLACEOPT_VERSION_STR; }

const char* git_commit() { return ECC_PLACEOPT_GIT_COMMIT_STR; }

bool cuda_built() {
#if ECC_PLACEOPT_HAS_CUDA
  return true;
#else
  return false;
#endif
}

std::string torch_version() { return TORCH_VERSION; }

}  // namespace ecc_placeopt
