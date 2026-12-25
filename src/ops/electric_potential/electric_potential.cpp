// Port of dreamplace/ops/electric_potential/electric_potential.py:
// ElectricPotentialFunction and ElectricPotential (CPU, no fence regions).
// Not ported: the region_id/fence_regions constructor branch and
// compute_fence_region_map (fence regions, rejected by macroPlaceDB), the
// commented-out plotting, and the INFO logs (P3.6 logging).

#include <ecc_placeopt/ops/dct/discrete_spectral_transform.h>
#include <ecc_placeopt/ops/electric_potential/electric_potential.h>

#include "utility/src/namespace.h"

#include <cmath>

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor electric_force(at::Tensor grad_pos, int num_bins_x, int num_bins_y, int num_movable_impacted_bins_x,
                          int num_movable_impacted_bins_y, int num_filler_impacted_bins_x,
                          int num_filler_impacted_bins_y, at::Tensor field_map_x, at::Tensor field_map_y,
                          at::Tensor pos, at::Tensor node_size_x_clamped, at::Tensor node_size_y_clamped,
                          at::Tensor offset_x, at::Tensor offset_y, at::Tensor ratio, at::Tensor bin_center_x,
                          at::Tensor bin_center_y, double xl, double yl, double xh, double yh, double bin_size_x,
                          double bin_size_y, int num_movable_nodes, int num_filler_nodes);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
at::Tensor electric_force(at::Tensor grad_pos, int num_bins_x, int num_bins_y, int num_movable_impacted_bins_x,
                          int num_movable_impacted_bins_y, int num_filler_impacted_bins_x,
                          int num_filler_impacted_bins_y, at::Tensor field_map_x, at::Tensor field_map_y,
                          at::Tensor pos, at::Tensor node_size_x_clamped, at::Tensor node_size_y_clamped,
                          at::Tensor offset_x, at::Tensor offset_y, at::Tensor ratio, at::Tensor bin_center_x,
                          at::Tensor bin_center_y, double xl, double yl, double xh, double yh, double bin_size_x,
                          double bin_size_y, int num_movable_nodes, int num_filler_nodes, int deterministic_flag, at::Tensor sorted_node_map);
}
#endif

namespace ecc_placeopt::ops {

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

at::Tensor electric_force(at::Tensor grad_pos, int num_bins_x, int num_bins_y, int num_movable_impacted_bins_x,
                          int num_movable_impacted_bins_y, int num_filler_impacted_bins_x,
                          int num_filler_impacted_bins_y, at::Tensor field_map_x, at::Tensor field_map_y,
                          at::Tensor pos, at::Tensor node_size_x_clamped, at::Tensor node_size_y_clamped,
                          at::Tensor offset_x, at::Tensor offset_y, at::Tensor ratio, at::Tensor bin_center_x,
                          at::Tensor bin_center_y, double xl, double yl, double xh, double yh, double bin_size_x,
                          double bin_size_y, int num_movable_nodes, int num_filler_nodes, int deterministic_flag, at::Tensor sorted_node_map) {
#if ECC_PLACEOPT_HAS_CUDA
  if (pos.is_cuda()) return DreamPlaceCuda::electric_force(grad_pos, num_bins_x, num_bins_y, num_movable_impacted_bins_x, num_movable_impacted_bins_y, num_filler_impacted_bins_x, num_filler_impacted_bins_y, field_map_x, field_map_y, pos, node_size_x_clamped, node_size_y_clamped, offset_x, offset_y, ratio, bin_center_x, bin_center_y, xl, yl, xh, yh, bin_size_x, bin_size_y, num_movable_nodes, num_filler_nodes, deterministic_flag, sorted_node_map);
#endif
  return DREAMPLACE_NAMESPACE::electric_force(grad_pos, num_bins_x, num_bins_y, num_movable_impacted_bins_x, num_movable_impacted_bins_y, num_filler_impacted_bins_x, num_filler_impacted_bins_y, field_map_x, field_map_y, pos, node_size_x_clamped, node_size_y_clamped, offset_x, offset_y, ratio, bin_center_x, bin_center_y, xl, yl, xh, yh, bin_size_x, bin_size_y, num_movable_nodes, num_filler_nodes);
}


torch::Tensor ElectricPotentialFunction::forward(AutogradContext* ctx, const torch::Tensor& pos, ElectricPotential* op) {
  auto density_map = electric_density_map(
      pos, op->node_size_x_clamped, op->node_size_y_clamped, op->offset_x, op->offset_y, op->ratio, op->bin_center_x,
      op->bin_center_y, op->initial_density_map, op->target_density, op->xl, op->yl, op->xh, op->yh, op->bin_size_x,
      op->bin_size_y, op->num_movable_nodes, op->num_filler_nodes, op->padding, op->padding_mask, op->num_bins_x,
      op->num_bins_y, op->num_movable_impacted_bins_x, op->num_movable_impacted_bins_y,
      op->num_filler_impacted_bins_x, op->num_filler_impacted_bins_y, op->deterministic_flag, op->sorted_node_map);

  // output consists of (density_cost, density_map, max_density)
  auto& saved = ctx->saved_data;
  saved["node_size_x_clamped"] = op->node_size_x_clamped;
  saved["node_size_y_clamped"] = op->node_size_y_clamped;
  saved["offset_x"] = op->offset_x;
  saved["offset_y"] = op->offset_y;
  saved["ratio"] = op->ratio;
  saved["bin_center_x"] = op->bin_center_x;
  saved["bin_center_y"] = op->bin_center_y;
  saved["xl"] = op->xl;
  saved["yl"] = op->yl;
  saved["xh"] = op->xh;
  saved["yh"] = op->yh;
  saved["bin_size_x"] = op->bin_size_x;
  saved["bin_size_y"] = op->bin_size_y;
  saved["num_movable_nodes"] = op->num_movable_nodes;
  saved["num_filler_nodes"] = op->num_filler_nodes;
  saved["deterministic_flag"] = op->deterministic_flag;
  saved["sorted_node_map"] = op->sorted_node_map;
  saved["num_bins_x"] = op->num_bins_x;
  saved["num_bins_y"] = op->num_bins_y;
  saved["num_movable_impacted_bins_x"] = op->num_movable_impacted_bins_x;
  saved["num_movable_impacted_bins_y"] = op->num_movable_impacted_bins_y;
  saved["num_filler_impacted_bins_x"] = op->num_filler_impacted_bins_x;
  saved["num_filler_impacted_bins_y"] = op->num_filler_impacted_bins_y;
  saved["pos"] = pos.detach();

  // compute auv
  density_map.mul_(1.0 / (op->bin_size_x * op->bin_size_y));
  auto auv = op->dct2->forward(density_map);

  // compute field xi
  auto auv_by_wu2_plus_wv2_wu = auv.mul(op->wu_by_wu2_plus_wv2_half);
  auto auv_by_wu2_plus_wv2_wv = auv.mul(op->wv_by_wu2_plus_wv2_half);
  // The field maps are the IDXST_IDCT/IDCT_IDXST output buffers, so they are
  // overwritten by the next forward, as in Python.
  saved["field_map_x"] = op->idxst_idct->forward(auv_by_wu2_plus_wv2_wu);
  saved["field_map_y"] = op->idct_idxst->forward(auv_by_wu2_plus_wv2_wv);

  // energy = \sum q*phi
  // it takes around 80% of the computation time
  // so I will not always evaluate it
  if (op->fast_mode) {  // dummy for invoking backward propagation
    return torch::zeros({1}, pos.options());
  }
  // compute potential phi
  // auv / (wu**2 + wv**2)
  auto auv_by_wu2_plus_wv2 = auv.mul(op->inv_wu2_plus_wv2);
  auto potential_map = op->idct2->forward(auv_by_wu2_plus_wv2);
  // compute energy
  return potential_map.mul(density_map).sum();
}

variable_list ElectricPotentialFunction::backward(AutogradContext* ctx, variable_list grad_outputs) {
  auto& saved = ctx->saved_data;
  auto as_int = [&](const char* name) { return static_cast<int>(saved[name].toInt()); };
  auto output = -electric_force(
      grad_outputs[0], as_int("num_bins_x"), as_int("num_bins_y"), as_int("num_movable_impacted_bins_x"),
      as_int("num_movable_impacted_bins_y"), as_int("num_filler_impacted_bins_x"),
      as_int("num_filler_impacted_bins_y"), saved["field_map_x"].toTensor().view({-1}),
      saved["field_map_y"].toTensor().view({-1}), saved["pos"].toTensor(), saved["node_size_x_clamped"].toTensor(),
      saved["node_size_y_clamped"].toTensor(), saved["offset_x"].toTensor(), saved["offset_y"].toTensor(),
      saved["ratio"].toTensor(), saved["bin_center_x"].toTensor(), saved["bin_center_y"].toTensor(),
      saved["xl"].toDouble(), saved["yl"].toDouble(), saved["xh"].toDouble(), saved["yh"].toDouble(),
      saved["bin_size_x"].toDouble(), saved["bin_size_y"].toDouble(), as_int("num_movable_nodes"),
      as_int("num_filler_nodes"), as_int("deterministic_flag"), saved["sorted_node_map"].toTensor());
  return {output, {}};
}

ElectricPotential::ElectricPotential(torch::Tensor node_size_x, torch::Tensor node_size_y, torch::Tensor bin_center_x,
                                     torch::Tensor bin_center_y, torch::Tensor target_density, double xl, double yl,
                                     double xh, double yh, double bin_size_x, double bin_size_y,
                                     int64_t num_movable_nodes, int64_t num_terminals, int64_t num_filler_nodes,
                                     int64_t padding, int64_t deterministic_flag, torch::Tensor sorted_node_map,
                                     torch::Tensor movable_macro_mask, int64_t num_terminal_NIs,
                                     double iopin_density_weight, const torch::Tensor& m2_pg_rail_density_boxes,
                                     double m2_pg_rail_density_weight, bool fast_mode_)
    : ElectricOverflow(std::move(node_size_x), std::move(node_size_y), std::move(bin_center_x),
                       std::move(bin_center_y), std::move(target_density), xl, yl, xh, yh, bin_size_x, bin_size_y,
                       num_movable_nodes, num_terminals, num_filler_nodes, padding, deterministic_flag,
                       std::move(sorted_node_map), std::move(movable_macro_mask), num_terminal_NIs,
                       iopin_density_weight, m2_pg_rail_density_boxes, m2_pg_rail_density_weight),
      fast_mode(fast_mode_) {}

void ElectricPotential::reset() {
  ElectricOverflow::reset();
  exact_expkM.reset();
  exact_expkN.reset();
  inv_wu2_plus_wv2.reset();
  wu_by_wu2_plus_wv2_half.reset();
  wv_by_wu2_plus_wv2_half.reset();

  // dct2, idct2, idct_idxst, idxst_idct functions
  dct2.reset();
  idct2.reset();
  idct_idxst.reset();
  idxst_idct.reset();
  // Fixed-cell density depends on target_density.  Invalidate it so the
  // next forward rebuilds the map with the current target density.
  initial_density_map.reset();
}

void ElectricPotential::initialize(const torch::Tensor& pos) {
  torch::NoGradGuard no_grad;
  compute_initial_density_map(pos);

  // expk
  const int64_t M = num_bins_x;
  const int64_t N = num_bins_y;
  exact_expkM = dct::get_exact_expk(M, pos.scalar_type(), pos.device());
  exact_expkN = dct::get_exact_expk(N, pos.scalar_type(), pos.device());

  // init dct2, idct2, idct_idxst, idxst_idct with expkM and expkN
  dct2 = std::make_shared<dct::DCT2>(exact_expkM, exact_expkN);
  if (!fast_mode) idct2 = std::make_shared<dct::IDCT2>(exact_expkM, exact_expkN);
  idct_idxst = std::make_shared<dct::IDCT_IDXST>(exact_expkM, exact_expkN);
  idxst_idct = std::make_shared<dct::IDXST_IDCT>(exact_expkM, exact_expkN);

  // wu and wv
  const auto options = pos.options().requires_grad(false);
  auto wu = torch::arange(M, options).mul(2 * M_PI / M).view({M, 1});
  // scale wv because the aspect ratio of a bin may not be 1
  auto wv = torch::arange(N, options).mul(2 * M_PI / N).view({1, N}).mul_(bin_size_x / bin_size_y);
  auto wu2_plus_wv2 = wu.pow(2) + wv.pow(2);
  wu2_plus_wv2[0][0] = 1.0;  // avoid zero-division, it will be zeroed out
  inv_wu2_plus_wv2 = wu2_plus_wv2.reciprocal() * 1.0;  // 1.0 / wu2_plus_wv2 (Tensor.__rtruediv__)
  inv_wu2_plus_wv2[0][0] = 0.0;
  wu_by_wu2_plus_wv2_half = wu.mul(inv_wu2_plus_wv2).mul_(1. / 2);
  wv_by_wu2_plus_wv2_half = wv.mul(inv_wu2_plus_wv2).mul_(1. / 2);
}

torch::Tensor ElectricPotential::forward(const torch::Tensor& pos) {
  if (!initial_density_map.defined()) initialize(pos);
  return ElectricPotentialFunction::apply(pos, this);
}

std::pair<torch::Tensor, torch::Tensor> ElectricPotential::overflow(const torch::Tensor& pos) {
  if (!initial_density_map.defined()) initialize(pos);
  // num_filler_nodes is set 0
  auto density_map = electric_density_map(
      pos, node_size_x_clamped, node_size_y_clamped, offset_x, offset_y, ratio, bin_center_x, bin_center_y,
      initial_density_map, target_density, xl, yl, xh, yh, bin_size_x, bin_size_y, num_movable_nodes, 0, padding,
      padding_mask, num_bins_x, num_bins_y, num_movable_impacted_bins_x, num_movable_impacted_bins_y,
      num_filler_impacted_bins_x, num_filler_impacted_bins_y, deterministic_flag, sorted_node_map);
  const double bin_area = bin_size_x * bin_size_y;
  auto density_cost = (density_map - target_density * bin_area).clamp_min_(0.0).sum();
  return {density_cost, density_map.max() / bin_area};
}

}  // namespace ecc_placeopt::ops
