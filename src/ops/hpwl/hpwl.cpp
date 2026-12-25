// Port of dreamplace/ops/hpwl/hpwl.py: HPWLFunction, HPWLAtomicFunction and
// HPWL (CPU).

#include <ecc_placeopt/ops/hpwl/hpwl.h>

#include "utility/src/namespace.h"
#include <ecc_placeopt/device_dispatch.h>

#include <stdexcept>

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor hpwl_forward(at::Tensor pos, at::Tensor flat_netpin, at::Tensor netpin_start, at::Tensor net_weights,
                        at::Tensor net_mask);
at::Tensor hpwl_atomic_forward(at::Tensor pos, at::Tensor pin2net_map, at::Tensor net_weights, at::Tensor net_mask);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
at::Tensor hpwl_forward(at::Tensor pos, at::Tensor flat_netpin, at::Tensor netpin_start, at::Tensor net_weights,
                        at::Tensor net_mask);
at::Tensor hpwl_atomic_forward(at::Tensor pos, at::Tensor pin2net_map, at::Tensor net_weights, at::Tensor net_mask);
}
#endif

namespace ecc_placeopt::ops {

HPWL::HPWL(torch::Tensor flat_netpin_, torch::Tensor netpin_start_, torch::Tensor pin2net_map_,
           torch::Tensor net_weights_, torch::Tensor net_mask_, std::string algorithm_)
    : flat_netpin(std::move(flat_netpin_)),
      netpin_start(std::move(netpin_start_)),
      pin2net_map(std::move(pin2net_map_)),
      net_weights(std::move(net_weights_)),
      net_mask(std::move(net_mask_)),
      algorithm(std::move(algorithm_)) {
  TORCH_CHECK(net_mask.defined(), "net_mask is a requried parameter");
  if (algorithm == "net-by-net") {
    TORCH_CHECK(flat_netpin.defined() && netpin_start.defined(),
                "flat_netpin, netpin_start are requried parameters for algorithm net-by-net");
  } else if (algorithm == "atomic") {
    TORCH_CHECK(pin2net_map.defined(), "pin2net_map is required for algorithm atomic");
  }
}

torch::Tensor HPWL::forward(const torch::Tensor& pos) const {
  const auto flat_pos = pos.detach().view(pos.numel());
  if (algorithm == "net-by-net") {
    return ECC_PLACEOPT_DISPATCH(flat_pos, hpwl_forward, flat_pos, flat_netpin, netpin_start, net_weights, net_mask);
  }
  if (algorithm == "atomic") {
    return ECC_PLACEOPT_DISPATCH(flat_pos, hpwl_atomic_forward, flat_pos, pin2net_map, net_weights, net_mask);
  }
  // Python returns None for an unknown algorithm.
  throw std::invalid_argument("unknown hpwl algorithm " + algorithm);
}

}  // namespace ecc_placeopt::ops
