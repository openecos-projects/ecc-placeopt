// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/opt/buffering/gobi_cuda.hpp"

#include <stdexcept>

namespace ecc_placeopt::opt::gobi {

#if !defined(ECC_PLACEOPT_HAS_OPT_CUDA) || !ECC_PLACEOPT_HAS_OPT_CUDA
bool gobiCudaAvailable() { return false; }

void gobiCudaSolve(const CudaContext&) {
  throw std::runtime_error("GOBI CUDA backend is not built");
}
#endif

}  // namespace ecc_placeopt::opt::gobi
