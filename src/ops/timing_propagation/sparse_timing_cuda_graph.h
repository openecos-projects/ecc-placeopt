#pragma once

#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace ecc_placeopt::ops {

struct SparseGraphEvalResult {
  torch::Tensor wns;
  torch::Tensor tns;
  torch::Tensor worst;
  torch::Tensor slew0;
  torch::Tensor slew1;
  torch::Tensor endpoint_slack;
  torch::Tensor arr0;
  torch::Tensor arr1;
  torch::Tensor req0;
  torch::Tensor req1;
  torch::Tensor proj_slack;
};

using SparseGraphCoreFn = std::function<SparseGraphEvalResult(const std::array<torch::Tensor, 6>&)>;

struct SparseGraphKey {
  int64_t topology_epoch = -1;
  uint64_t master_epoch = 0;
  int device_index = -1;
  torch::ScalarType dtype = torch::kFloat32;
  bool smooth_max = true;
  std::string aggregation_mode;
  double tau_ps = 2.0;
  int64_t num_pins = 0;
  bool deterministic_algorithms = false;
  bool use_lut_2d_op = false;
  std::string lut_2d_native_op_mode;
  bool r_check_use_2d_coeff_cache = false;
  bool r_check_use_2d_coeff_op = false;
  bool f_check_use_2d_coeff_cache = false;
  bool f_check_use_2d_coeff_op = false;

  bool operator==(const SparseGraphKey& other) const {
    return topology_epoch == other.topology_epoch && master_epoch == other.master_epoch
        && device_index == other.device_index && dtype == other.dtype
        && smooth_max == other.smooth_max && aggregation_mode == other.aggregation_mode
        && tau_ps == other.tau_ps && num_pins == other.num_pins
        && deterministic_algorithms == other.deterministic_algorithms
        && use_lut_2d_op == other.use_lut_2d_op
        && lut_2d_native_op_mode == other.lut_2d_native_op_mode
        && r_check_use_2d_coeff_cache == other.r_check_use_2d_coeff_cache
        && r_check_use_2d_coeff_op == other.r_check_use_2d_coeff_op
        && f_check_use_2d_coeff_cache == other.f_check_use_2d_coeff_cache
        && f_check_use_2d_coeff_op == other.f_check_use_2d_coeff_op;
  }
  bool operator!=(const SparseGraphKey& other) const { return !(*this == other); }
};

class SparseTimingCudaGraph {
 public:
  struct Impl;

  SparseTimingCudaGraph() = default;
  ~SparseTimingCudaGraph();

  SparseTimingCudaGraph(const SparseTimingCudaGraph&) = delete;
  SparseTimingCudaGraph& operator=(const SparseTimingCudaGraph&) = delete;

  /// Execute forward (and attach CUDA Graph-backed autograd when requires_grad)
  /// or return std::nullopt if capture/eligibility falls back to eager.
  std::optional<SparseGraphEvalResult> run(
      const SparseGraphKey& key,
      const std::array<torch::Tensor, 6>& inputs,
      bool grad_enabled,
      const SparseGraphCoreFn& core_fn);

 private:
  std::shared_ptr<Impl> impl_;
};

}  // namespace ecc_placeopt::ops
