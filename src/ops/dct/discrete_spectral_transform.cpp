// Port of dreamplace/ops/dct/discrete_spectral_transform.py: get_exact_expk.

#include <ecc_placeopt/ops/dct/discrete_spectral_transform.h>

#include <cmath>

namespace ecc_placeopt::ops::dct {

torch::Tensor get_exact_expk(int64_t N, torch::Dtype dtype, torch::Device device) {
  // Compute exp(-j*pi*u/(2N)) = cos(pi*u/(2N)) - j * sin(pi*u/(2N))
  auto pik_by_2N = torch::arange(N, torch::TensorOptions().dtype(dtype).device(device));
  pik_by_2N.mul_(M_PI / (2 * N));
  // cos, -sin
  auto expk = torch::stack({pik_by_2N.cos(), -pik_by_2N.sin()}, -1);
  return expk.contiguous();
}

}  // namespace ecc_placeopt::ops::dct
