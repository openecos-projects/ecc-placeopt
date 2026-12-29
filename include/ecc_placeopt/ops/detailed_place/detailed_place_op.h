#pragma once

/// @file detailed_place_op.h
/// @brief Shared state, coordinate scaling, and StarTdp pair CSR containers of
/// the ABCDPlace detailed placement ops: dreamplace/ops/k_reorder/k_reorder.py,
/// ops/independent_set_matching/independent_set_matching.py,
/// ops/global_swap/global_swap.py, and ops/utility/star_pairs.py.

#include <torch/torch.h>

#include <array>
#include <optional>
#include <string>

namespace ecc_placeopt::ops {

/// Node-indexed CSR of active (driver, sink) timing pairs for detailed placement.
/// For each movable node `u`, entries `[node_start[u], node_start[u + 1])`
/// encode pairs `(self_pin, other_pin)` contributing `coeff_a * L + coeff_b * L^2`,
/// with `coeff_a = coeff_a_direct + coeff_a_shared` separating direct critical-path
/// participation from shared-stem off-critical sibling capacitance pricing.
struct StarPairCSR {
  torch::Tensor node_start;
  torch::Tensor self_pin;
  torch::Tensor other_pin;
  torch::Tensor coeff_a;
  torch::Tensor coeff_b;
  torch::Tensor coeff_a_direct;
  torch::Tensor coeff_a_shared;

  bool defined() const {
    return node_start.defined() && self_pin.defined() && other_pin.defined()
        && coeff_a.defined() && coeff_b.defined() && self_pin.numel() > 0;
  }

  StarPairCSR to(torch::Device device) const {
    return {
        node_start.defined() ? node_start.to(device) : torch::Tensor(),
        self_pin.defined() ? self_pin.to(device) : torch::Tensor(),
        other_pin.defined() ? other_pin.to(device) : torch::Tensor(),
        coeff_a.defined() ? coeff_a.to(device) : torch::Tensor(),
        coeff_b.defined() ? coeff_b.to(device) : torch::Tensor(),
        coeff_a_direct.defined() ? coeff_a_direct.to(device) : torch::Tensor(),
        coeff_a_shared.defined() ? coeff_a_shared.to(device) : torch::Tensor(),
    };
  }
};

/// Optional per-stage timing guidance passed into KReorder / ISM / GlobalSwap.
struct DetailedPlaceGuidance {
  torch::Tensor net_weights;    ///< optional [num_nets] float tensor
  torch::Tensor node_max_disp;  ///< optional [num_movable_nodes] float tensor (<0 unlimited, 0 locked)
  std::optional<StarPairCSR> star_pairs;
};

/// Scale 2nd-order pair coefficients when DP rescales coordinates by `1 / scale_factor`:
/// `(b * s) * (L / s)^2 = (1 / s) * (b * L^2)`.
std::optional<StarPairCSR> scale_star_pairs(const std::optional<StarPairCSR>& star_pairs, double scale_factor);

/// Convert optional `star_pairs` into 5 contiguous tensors for C++ DP kernels.
/// Throws `std::runtime_error` if `star_pairs` is active and `pos.is_cuda()`.
std::array<torch::Tensor, 5> unpack_star_pairs_for_cpp(const torch::Tensor& pos,
                                                       const std::optional<StarPairCSR>& star_pairs);

struct DetailedPlaceArgs {
  torch::Tensor node_size_x, node_size_y, flat_region_boxes, flat_region_boxes_start, node2fence_region_map;
  torch::Tensor flat_net2pin_map, flat_net2pin_start_map, pin2net_map, flat_node2pin_map, flat_node2pin_start_map,
      pin2node_map, pin_offset_x, pin_offset_y, net_mask;
  double xl, yl, xh, yh, site_width, row_height;
  int64_t num_bins_x, num_bins_y, num_movable_nodes, num_terminal_NIs, num_filler_nodes;
  /// Optional [num_rows] uint8 row vertical-flip parity (1 for FS/S) and
  /// [num_movable_nodes] uint8 current flip state matching `pin_offset_y`.
  torch::Tensor row_is_fs = {};
  torch::Tensor node_is_fs = {};

  DetailedPlaceArgs clone_to_cpu() const;
};

class DetailedPlaceOp {
 public:
  explicit DetailedPlaceOp(DetailedPlaceArgs args) : args(std::move(args)) {}
  virtual ~DetailedPlaceOp() = default;

  /// __call__(pos, scale_factor, guidance): scale to an integer system, run the
  /// kernel, scale back. pos is modified in place as in Python.
  torch::Tensor operator()(const torch::Tensor& pos, double scale_factor = 1.0,
                           const DetailedPlaceGuidance* guidance = nullptr);

  DetailedPlaceArgs args;

 protected:
  virtual torch::Tensor run(const torch::Tensor& pos, const torch::Tensor& net_weights,
                            const torch::Tensor& node_max_disp,
                            const std::optional<StarPairCSR>& star_pairs) = 0;
};

class KReorder : public DetailedPlaceOp {
 public:
  KReorder(DetailedPlaceArgs args, int64_t K, int64_t max_iters = 10)
      : DetailedPlaceOp(std::move(args)), K(K), max_iters(max_iters) {}
  int64_t K, max_iters;

 protected:
  torch::Tensor run(const torch::Tensor& pos, const torch::Tensor& net_weights,
                    const torch::Tensor& node_max_disp,
                    const std::optional<StarPairCSR>& star_pairs) override;
};

class IndependentSetMatching : public DetailedPlaceOp {
 public:
  /// algorithm: concurrent | sequential; only concurrent is migrated.
  IndependentSetMatching(DetailedPlaceArgs args, int64_t batch_size, int64_t set_size, int64_t max_iters,
                         std::string algorithm = "concurrent");
  int64_t batch_size, set_size, max_iters;
  std::string algorithm;

 protected:
  torch::Tensor run(const torch::Tensor& pos, const torch::Tensor& net_weights,
                    const torch::Tensor& node_max_disp,
                    const std::optional<StarPairCSR>& star_pairs) override;
};

class GlobalSwap : public DetailedPlaceOp {
 public:
  /// algorithm: concurrent | default; only concurrent is migrated.
  GlobalSwap(DetailedPlaceArgs args, int64_t batch_size, int64_t max_iters, std::string algorithm = "concurrent");
  int64_t batch_size, max_iters;
  std::string algorithm;

 protected:
  torch::Tensor run(const torch::Tensor& pos, const torch::Tensor& net_weights,
                    const torch::Tensor& node_max_disp,
                    const std::optional<StarPairCSR>& star_pairs) override;
};

}  // namespace ecc_placeopt::ops
