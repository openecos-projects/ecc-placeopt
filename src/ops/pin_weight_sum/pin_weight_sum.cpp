// Port of dreamplace/ops/pin_weight_sum/pin_weight_sum.py: PinWeightSumFunction
// and PinWeightSum (CPU).

#include <ecc_placeopt/ops/pin_weight_sum/pin_weight_sum.h>

#include "utility/src/namespace.h"
#include <ecc_placeopt/device_dispatch.h>

#include <stdexcept>

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor pws_forward(at::Tensor net_weights, at::Tensor flat_nodepin, at::Tensor nodepin_start,
                       at::Tensor pin2net_map, int num_nodes);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
at::Tensor pws_forward(at::Tensor net_weights, at::Tensor flat_nodepin, at::Tensor nodepin_start,
                       at::Tensor pin2net_map, int num_nodes);
}
#endif

namespace ecc_placeopt::ops {

PinWeightSum::PinWeightSum(torch::Tensor flat_nodepin_, torch::Tensor nodepin_start_, torch::Tensor pin2net_map_,
                           int64_t num_nodes_, std::string algorithm_)
    : flat_nodepin(std::move(flat_nodepin_)),
      nodepin_start(std::move(nodepin_start_)),
      pin2net_map(std::move(pin2net_map_)),
      num_nodes(num_nodes_),
      algorithm(std::move(algorithm_)) {
  if (algorithm == "node-by-node") {
    TORCH_CHECK(flat_nodepin.defined() && nodepin_start.defined(),
                "flat_nodepin, nodepin_start are requried parameters for algorithm node-by-node");
  }
}

torch::Tensor PinWeightSum::forward(const torch::Tensor& net_weights) const {
  if (algorithm != "node-by-node") throw std::invalid_argument("unknown pin_weight_sum algorithm " + algorithm);
  return ECC_PLACEOPT_DISPATCH(net_weights, pws_forward, net_weights, flat_nodepin, nodepin_start, pin2net_map,
                                           static_cast<int>(num_nodes));
}

}  // namespace ecc_placeopt::ops
