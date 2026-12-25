#include <ecc_placeopt/version.h>

#include <torch/torch.h>

#include <cstdio>
#include <string>

int main() {
  // The core library reports the LibTorch it was built with, and that LibTorch
  // is usable from plain C++ (tensor math, no Python).
  std::string rel_version = ecc_placeopt::version();
  std::string version = ecc_placeopt::torch_version();
  std::string commit = ecc_placeopt::git_commit();
  const bool expected_cuda = ECC_PLACEOPT_HAS_CUDA != 0;
  auto sum = (torch::arange(4) * 2).sum().item<int64_t>();
  if (rel_version != "0.1.0" || version.rfind("2.", 0) != 0 || commit.empty()
      || ecc_placeopt::cuda_built() != expected_cuda || sum != 12) {
    std::fprintf(stderr, "unexpected version=%s torch_version=%s commit=%s cuda=%d sum=%lld\n",
                 rel_version.c_str(), version.c_str(), commit.c_str(),
                 static_cast<int>(ecc_placeopt::cuda_built()), static_cast<long long>(sum));
    return 1;
  }
  return 0;
}
