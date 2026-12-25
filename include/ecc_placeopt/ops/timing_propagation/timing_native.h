#pragma once

/// @file timing_native.h
/// @brief Native timing primitives (scatter groups, scatters, lanes, cell/net AAT, LUT queries).

#include <torch/torch.h>

#include <array>
#include <optional>

namespace ecc_placeopt::ops {

using TimingLanes = std::array<torch::Tensor, 4>;
using TimingPair = std::array<torch::Tensor, 2>;
TimingLanes timing_lanes_native(const torch::Tensor& index, const TimingLanes& dest,
                                 const TimingLanes& src, bool smooth, double tau);

}  // namespace ecc_placeopt::ops

/// Stable reduction groups for views of immutable CPU/CUDA topology tensors.
namespace ecc_placeopt::ops {

struct ScatterGroups {
  torch::Tensor order, offsets;
  std::vector<torch::Tensor> tensors() const { return {order, offsets}; }
};

ScatterGroups scatter_groups(const torch::Tensor& index, int64_t destinations);

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

torch::Tensor scatter_slew_max(const torch::Tensor& dest, const torch::Tensor& index,
                                const torch::Tensor& src, bool include_self = true);

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

torch::Tensor smooth_scatter_max_native(const torch::Tensor& dest, const torch::Tensor& index,
                                        const torch::Tensor& src, double tau, bool include_self);

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

TimingLanes net_aat_native(const torch::Tensor& arcs, const std::array<torch::Tensor, 8>& pins, double eps);

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {

struct ArcsInfo;
std::optional<std::vector<torch::Tensor>> cell_lut_tables(const ArcsInfo& info);
torch::Tensor cell_aat_native(const torch::Tensor& arcs, const std::array<torch::Tensor, 6>& pins,
                               const std::vector<torch::Tensor>& tables, bool smooth, double alpha, bool early = false);

}  // namespace ecc_placeopt::ops

/// dreamplace/ops/timing_propagation/lut_entry_2d_op.py (CPU/CUDA).
namespace ecc_placeopt::ops {

torch::Tensor lut_entry_2d(const torch::Tensor& trans, const torch::Tensor& caps,
                           const torch::Tensor& trans_axes, const torch::Tensor& cap_axes,
                           const torch::Tensor& values, const torch::Tensor& trans_dims, const torch::Tensor& cap_dims);
torch::Tensor build_2d_coefficients(const torch::Tensor& trans_axes, const torch::Tensor& cap_axes,
                                    const torch::Tensor& values, const torch::Tensor& trans_dims,
                                    const torch::Tensor& cap_dims);
torch::Tensor lut_entry_2d_coeff(const torch::Tensor& trans, const torch::Tensor& caps,
                                 const torch::Tensor& trans_axes, const torch::Tensor& cap_axes,
                                 const torch::Tensor& coefficients, const torch::Tensor& trans_dims,
                                 const torch::Tensor& cap_dims);

}  // namespace ecc_placeopt::ops

namespace ecc_placeopt::ops {
class TimingPropagation;

/// LUT/surrogate branch of cell_aat_queries.py. Columns are the four lanes
/// followed by rr/fr/rf/ff delays when requested.
torch::Tensor query_cell_aat_updates(TimingPropagation& timing, const torch::Tensor& arcs,
                                      const TimingLanes& lanes, const TimingPair& caps, bool need_delays,
                                      const torch::Tensor& surrogate_mask = {},
                                      const torch::Tensor& owner_pin_ids = {});
}
