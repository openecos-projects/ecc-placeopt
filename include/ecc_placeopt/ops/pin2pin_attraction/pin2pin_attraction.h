#pragma once

#include <ecc_placeopt/ops/timing_net_weighting/net_weighting.h>

namespace ecc_placeopt::ops {

class Pin2PinAttraction {
 public:
  Pin2PinAttraction(torch::Tensor pin_mask, std::shared_ptr<PinPairWeights> state);
  torch::Tensor forward(const torch::Tensor& pin_pos) const;
  torch::Tensor operator()(const torch::Tensor& pin_pos) const { return forward(pin_pos); }

 private:
  torch::Tensor pin_mask_;
  std::shared_ptr<PinPairWeights> state_;
};

}  // namespace ecc_placeopt::ops
