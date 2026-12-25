#pragma once

/// @file electric_potential.h
/// @brief dreamplace/ops/electric_potential/electric_potential.py: e-place
/// electrostatic potential and its gradient (electric force). CPU links
/// electric_potential_cpp and dct2_fft2_cpp.
///
/// Fence-region electric fields (region_id, fence_regions) are not migrated;
/// macroPlaceDB rejects fence regions before ops are built.

#include <ecc_placeopt/ops/dct/dct2_fft2.h>
#include <ecc_placeopt/ops/electric_potential/electric_overflow.h>

#include <torch/torch.h>

#include <memory>
#include <utility>
#include <string>

namespace ecc_placeopt::ops {

class ElectricPotential;

/// ElectricPotentialFunction. Python passes every member of the op as an
/// argument; here forward reads them from the op and saves what backward
/// needs in ctx->saved_data, as Python stores them on ctx.
struct ElectricPotentialFunction : public torch::autograd::Function<ElectricPotentialFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& pos, ElectricPotential* op);
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list grad_outputs);
};

class ElectricPotential : public ElectricOverflow {
 public:
  ElectricPotential(torch::Tensor node_size_x, torch::Tensor node_size_y, torch::Tensor bin_center_x,
                    torch::Tensor bin_center_y, torch::Tensor target_density, double xl, double yl, double xh,
                    double yh, double bin_size_x, double bin_size_y, int64_t num_movable_nodes, int64_t num_terminals,
                    int64_t num_filler_nodes, int64_t padding, int64_t deterministic_flag,
                    torch::Tensor sorted_node_map, torch::Tensor movable_macro_mask = {}, int64_t num_terminal_NIs = 0,
                    double iopin_density_weight = 0.0, const torch::Tensor& m2_pg_rail_density_boxes = {},
                    double m2_pg_rail_density_weight = 1.0, bool fast_mode = false);

  /// ElectricOverflow.reset, then drop the DCT state.
  void reset() override;

  /// mode "density": the potential energy (zero in fast mode), differentiable
  /// in pos. mode "overflow" is overflow() below.
  torch::Tensor forward(const torch::Tensor& pos);
  torch::Tensor operator()(const torch::Tensor& pos) { return forward(pos); }

  /// forward(pos, mode="overflow"): (density_cost, max density / bin area),
  /// 0-dim, movable cells only.
  std::pair<torch::Tensor, torch::Tensor> overflow(const torch::Tensor& pos);

  bool fast_mode;
  torch::Tensor exact_expkM, exact_expkN;
  torch::Tensor inv_wu2_plus_wv2, wu_by_wu2_plus_wv2_half, wv_by_wu2_plus_wv2_half;
  std::shared_ptr<dct::DCT2> dct2;
  std::shared_ptr<dct::IDCT2> idct2;
  std::shared_ptr<dct::IDCT_IDXST> idct_idxst;
  std::shared_ptr<dct::IDXST_IDCT> idxst_idct;

 private:
  void initialize(const torch::Tensor& pos);
};

}  // namespace ecc_placeopt::ops
