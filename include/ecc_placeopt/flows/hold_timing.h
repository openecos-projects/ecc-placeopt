#pragma once

/// @file hold_timing.h
/// @brief flows/hold_objective.py and flows/hold_rc.py.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/ops/timing_propagation/sparse_timing.h>

#include <torch/torch.h>

#include <optional>

namespace ecc_placeopt::ops { struct TimingEvaluation; }

namespace ecc_placeopt::flows {

struct HoldObjective {
  double wns, tns, margin_ps;
  bool active() const { return wns != 0 || tns != 0; }
  static std::optional<HoldObjective> from_config(const PlaceOptConfig& cfg);
  torch::Tensor loss(const std::optional<ops::TimingEvaluation>& evaluation) const;
};

}  // namespace ecc_placeopt::flows

namespace ecc_placeopt { class PlaceObj; }
namespace ecc_placeopt::ops { struct HoldTimingData; }

namespace ecc_placeopt::flows {

struct EarlyRCInputs {
  ops::TimingPair delays, impulses, caps;
  std::array<torch::Tensor, 3> pin_caps;
  bool gradients_enabled = true;
};

class HoldRC {
 public:
  explicit HoldRC(const ops::HoldTimingData& data);
  std::array<torch::Tensor, 3> pin_caps(PlaceObj& model, const torch::Tensor& base) const;
  EarlyRCInputs evaluate(PlaceObj& model, const torch::Tensor& x, const torch::Tensor& y, const torch::Tensor& base) const;

 private:
  ops::TimingPair tables_, output_caps_;
};

}  // namespace ecc_placeopt::flows
