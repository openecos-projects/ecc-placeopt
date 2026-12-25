#pragma once

/// @file discrete_spectral_transform.h
/// @brief dreamplace/ops/dct/discrete_spectral_transform.py, the part used by
/// the dct2_fft2 transforms: get_exact_expk. The pure-torch reference
/// transforms in that file are only used by tests and are not ported.

#include <torch/torch.h>

namespace ecc_placeopt::ops::dct {

/// exp(-j*pi*u/(2N)) as an [N, 2] tensor of (cos, -sin).
torch::Tensor get_exact_expk(int64_t N, torch::Dtype dtype, torch::Device device);

}  // namespace ecc_placeopt::ops::dct
