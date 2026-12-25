// Port of dreamplace/ops/logsumexp_wirelength/logsumexp_wirelength.py:
// LogSumExpWirelengthMergedFunction and LogSumExpWirelength (CPU).
// LogSumExpWirelengthAtomicFunction is CUDA-only.

#include <ecc_placeopt/ops/logsumexp_wirelength/logsumexp_wirelength.h>

#include "utility/src/namespace.h"
#include <ecc_placeopt/device_dispatch.h>

DREAMPLACE_BEGIN_NAMESPACE
std::vector<at::Tensor> logsumexp_wirelength_forward(at::Tensor pos, at::Tensor flat_netpin, at::Tensor netpin_start,
                                                     at::Tensor pin2net_map, at::Tensor net_weights,
                                                     at::Tensor net_mask, at::Tensor gamma);
at::Tensor logsumexp_wirelength_backward(at::Tensor grad_pos, at::Tensor pos, at::Tensor grad_intermediate,
                                         at::Tensor flat_netpin, at::Tensor netpin_start, at::Tensor pin2net_map,
                                         at::Tensor net_weights, at::Tensor net_mask, at::Tensor gamma);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
std::vector<at::Tensor> logsumexp_wirelength_forward(at::Tensor pos, at::Tensor flat_netpin, at::Tensor netpin_start,
                                                     at::Tensor pin2net_map, at::Tensor net_weights,
                                                     at::Tensor net_mask, at::Tensor gamma);
at::Tensor logsumexp_wirelength_backward(at::Tensor grad_pos, at::Tensor pos, at::Tensor grad_intermediate,
                                         at::Tensor flat_netpin, at::Tensor netpin_start, at::Tensor pin2net_map,
                                         at::Tensor net_weights, at::Tensor net_mask, at::Tensor gamma);
}
#endif

namespace ecc_placeopt::ops {

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

torch::Tensor LogSumExpWirelengthMergedFunction::forward(AutogradContext* ctx, const torch::Tensor& pos,
                                                         const torch::Tensor& flat_netpin,
                                                         const torch::Tensor& netpin_start,
                                                         const torch::Tensor& pin2net_map,
                                                         const torch::Tensor& net_weights,
                                                         const torch::Tensor& net_mask, const torch::Tensor& pin_mask,
                                                         const torch::Tensor& gamma) {
  auto output = ECC_PLACEOPT_DISPATCH(pos, logsumexp_wirelength_forward, pos.view(pos.numel()), flat_netpin, netpin_start,
                                                                   pin2net_map, net_weights, net_mask, gamma);
  auto& saved = ctx->saved_data;
  saved["pin2net_map"] = pin2net_map;
  saved["flat_netpin"] = flat_netpin;
  saved["netpin_start"] = netpin_start;
  saved["net_weights"] = net_weights;
  saved["net_mask"] = net_mask;
  saved["pin_mask"] = pin_mask.to(torch::kBool);
  saved["gamma"] = gamma;
  saved["grad_intermediate"] = output[1];
  saved["pos"] = pos.detach();
  return output[0];
}

variable_list LogSumExpWirelengthMergedFunction::backward(AutogradContext* ctx, variable_list grad_outputs) {
  auto& saved = ctx->saved_data;
  auto output = ECC_PLACEOPT_DISPATCH(saved["pos"].toTensor(), logsumexp_wirelength_backward,
      grad_outputs[0], saved["pos"].toTensor(), saved["grad_intermediate"].toTensor(), saved["flat_netpin"].toTensor(),
      saved["netpin_start"].toTensor(), saved["pin2net_map"].toTensor(), saved["net_weights"].toTensor(),
      saved["net_mask"].toTensor(), saved["gamma"].toTensor());
  const auto pin_mask = saved["pin_mask"].toTensor();
  const int64_t half = output.numel() / 2;
  output.slice(0, 0, half).masked_fill_(pin_mask, 0.0);
  output.slice(0, half).masked_fill_(pin_mask, 0.0);
  return {output, {}, {}, {}, {}, {}, {}, {}};
}

LogSumExpWirelength::LogSumExpWirelength(torch::Tensor flat_netpin_, torch::Tensor netpin_start_,
                                         torch::Tensor pin2net_map_, torch::Tensor net_weights_,
                                         torch::Tensor net_mask_, torch::Tensor pin_mask_, torch::Tensor gamma_,
                                         std::string algorithm_)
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
  if (algorithm == "merged") {
    TORCH_CHECK(flat_netpin.defined() && netpin_start.defined() && pin2net_map.defined(),
                "flat_netpin, netpin_start, pin2net_map are requried parameters for algorithm ", algorithm);
  } else if (algorithm == "atomic") {
    TORCH_CHECK(pin2net_map.defined(), "pin2net_map is required for algorithm atomic");
  }
}

torch::Tensor LogSumExpWirelength::forward(const torch::Tensor& pos) const {
  // only merged for CPU
  return LogSumExpWirelengthMergedFunction::apply(pos, flat_netpin, netpin_start, pin2net_map, net_weights, net_mask,
                                                  pin_mask, gamma);
}

}  // namespace ecc_placeopt::ops
