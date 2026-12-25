// Port of dreamplace/ops/weighted_average_wirelength/weighted_average_wirelength.py:
// WeightedAverageWirelengthMergedFunction and WeightedAverageWirelength
// (merged algorithm). WeightedAverageWirelengthFunction (net-by-net) and
// WeightedAverageWirelengthAtomicFunction are not used by PlaceObj and are
// not ported.

#include <ecc_placeopt/ops/weighted_average_wirelength/weighted_average_wirelength.h>

#include "utility/src/namespace.h"
#include <ecc_placeopt/device_dispatch.h>

#include <stdexcept>

DREAMPLACE_BEGIN_NAMESPACE
std::vector<at::Tensor> weighted_average_wirelength_forward(at::Tensor pos, at::Tensor flat_netpin,
                                                            at::Tensor netpin_start, at::Tensor pin2net_map,
                                                            at::Tensor net_weights, at::Tensor net_mask,
                                                            at::Tensor inv_gamma);
at::Tensor weighted_average_wirelength_backward(at::Tensor grad_pos, at::Tensor pos, at::Tensor grad_intermediate,
                                                at::Tensor flat_netpin, at::Tensor netpin_start,
                                                at::Tensor pin2net_map, at::Tensor net_weights, at::Tensor net_mask,
                                                at::Tensor inv_gamma);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
std::vector<at::Tensor> weighted_average_wirelength_forward(at::Tensor pos, at::Tensor flat_netpin,
                                                            at::Tensor netpin_start, at::Tensor pin2net_map,
                                                            at::Tensor net_weights, at::Tensor net_mask,
                                                            at::Tensor inv_gamma);
at::Tensor weighted_average_wirelength_backward(at::Tensor grad_pos, at::Tensor pos, at::Tensor grad_intermediate,
                                                at::Tensor flat_netpin, at::Tensor netpin_start,
                                                at::Tensor pin2net_map, at::Tensor net_weights, at::Tensor net_mask,
                                                at::Tensor inv_gamma);
}
#endif

namespace ecc_placeopt::ops {

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

torch::Tensor WeightedAverageWirelengthMergedFunction::forward(
    AutogradContext* ctx, const torch::Tensor& pos, const torch::Tensor& flat_netpin, const torch::Tensor& netpin_start,
    const torch::Tensor& pin2net_map, const torch::Tensor& net_weights, const torch::Tensor& net_mask,
    const torch::Tensor& pin_mask, const torch::Tensor& inv_gamma) {
  auto output = ECC_PLACEOPT_DISPATCH(pos, weighted_average_wirelength_forward, pos.view(pos.numel()), flat_netpin, netpin_start,
                                                                          pin2net_map, net_weights, net_mask, inv_gamma);
  auto& saved = ctx->saved_data;
  saved["pin2net_map"] = pin2net_map;
  saved["flat_netpin"] = flat_netpin;
  saved["netpin_start"] = netpin_start;
  saved["net_weights"] = net_weights;
  saved["net_mask"] = net_mask;
  saved["pin_mask"] = pin_mask.to(torch::kBool);
  saved["inv_gamma"] = inv_gamma;
  saved["grad_intermediate"] = output[1];
  saved["pos"] = pos.detach();
  return output[0];
}

variable_list WeightedAverageWirelengthMergedFunction::backward(AutogradContext* ctx, variable_list grad_outputs) {
  auto& saved = ctx->saved_data;
  auto output = ECC_PLACEOPT_DISPATCH(saved["pos"].toTensor(), weighted_average_wirelength_backward,
      grad_outputs[0], saved["pos"].toTensor(), saved["grad_intermediate"].toTensor(), saved["flat_netpin"].toTensor(),
      saved["netpin_start"].toTensor(), saved["pin2net_map"].toTensor(), saved["net_weights"].toTensor(),
      saved["net_mask"].toTensor(), saved["inv_gamma"].toTensor());
  const auto pin_mask = saved["pin_mask"].toTensor();
  const int64_t half = output.numel() / 2;
  output.slice(0, 0, half).masked_fill_(pin_mask, 0.0);
  output.slice(0, half).masked_fill_(pin_mask, 0.0);
  return {output, {}, {}, {}, {}, {}, {}, {}};
}

WeightedAverageWirelength::WeightedAverageWirelength(torch::Tensor flat_netpin_, torch::Tensor netpin_start_,
                                                     torch::Tensor pin2net_map_, torch::Tensor net_weights_,
                                                     torch::Tensor net_mask_, torch::Tensor pin_mask_,
                                                     torch::Tensor gamma_, std::string algorithm_)
    : flat_netpin(std::move(flat_netpin_)),
      netpin_start(std::move(netpin_start_)),
      pin2net_map(std::move(pin2net_map_)),
      net_weights(std::move(net_weights_)),
      net_mask(std::move(net_mask_)),
      pin_mask(std::move(pin_mask_)),
      gamma(std::move(gamma_)),
      algorithm(std::move(algorithm_)) {
  TORCH_CHECK(net_weights.defined() && net_mask.defined() && pin_mask.defined() && gamma.defined(),
              "net_weights, net_mask, pin_mask, gamma are requried parameters");
  if (algorithm != "merged") {
    throw std::runtime_error("ecc-placeopt: weighted_average_wirelength algorithm '" + algorithm +
                             "' is not migrated yet");
  }
  TORCH_CHECK(flat_netpin.defined() && netpin_start.defined() && pin2net_map.defined(),
              "flat_netpin, netpin_start, pin2net_map are requried parameters for algorithm ", algorithm);
}

torch::Tensor WeightedAverageWirelength::forward(const torch::Tensor& pos) const {
  // 1.0 / self.gamma: Tensor.__rtruediv__ is reciprocal() * 1.0; do not
  // store inv_gamma as gamma is changing.
  return WeightedAverageWirelengthMergedFunction::apply(pos, flat_netpin, netpin_start, pin2net_map, net_weights,
                                                        net_mask, pin_mask, gamma.reciprocal() * 1.0);
}

}  // namespace ecc_placeopt::ops
