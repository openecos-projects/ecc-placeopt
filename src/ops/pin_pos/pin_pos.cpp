// Port of dreamplace/ops/pin_pos/pin_pos.py: PinPosFunction and PinPos (CPU).
// PinPosSegmentFunction is CUDA-only and comes with the CUDA variants.

#include <ecc_placeopt/ops/pin_pos/pin_pos.h>

#include "utility/src/namespace.h"
#include <ecc_placeopt/device_dispatch.h>

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor pin_pos_forward(at::Tensor pos, at::Tensor pin_offset_x, at::Tensor pin_offset_y, at::Tensor pin2node_map,
                           at::Tensor flat_node2pin_map, at::Tensor flat_node2pin_start_map);
at::Tensor pin_pos_backward(at::Tensor grad_out, at::Tensor pos, at::Tensor pin_offset_x, at::Tensor pin_offset_y,
                            at::Tensor pin2node_map, at::Tensor flat_node2pin_map,
                            at::Tensor flat_node2pin_start_map, int num_physical_nodes);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
at::Tensor pin_pos_forward(at::Tensor pos, at::Tensor pin_offset_x, at::Tensor pin_offset_y, at::Tensor pin2node_map,
                           at::Tensor flat_node2pin_map, at::Tensor flat_node2pin_start_map);
at::Tensor pin_pos_backward(at::Tensor grad_out, at::Tensor pos, at::Tensor pin_offset_x, at::Tensor pin_offset_y,
                            at::Tensor pin2node_map, at::Tensor flat_node2pin_map,
                            at::Tensor flat_node2pin_start_map, int num_physical_nodes);
}
#endif

namespace ecc_placeopt::ops {

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

torch::Tensor PinPosFunction::forward(AutogradContext* ctx, const torch::Tensor& pos, const torch::Tensor& pin_offset_x,
                                      const torch::Tensor& pin_offset_y, const torch::Tensor& pin2node_map,
                                      const torch::Tensor& flat_node2pin_map,
                                      const torch::Tensor& flat_node2pin_start_map, int64_t num_physical_nodes) {
  // ctx.pos etc. are plain attributes in Python: no saved-tensor version checks.
  auto flat_pos = pos.view(pos.numel());
  auto output = ECC_PLACEOPT_DISPATCH(flat_pos, pin_pos_forward, flat_pos, pin_offset_x, pin_offset_y, pin2node_map,
                                                      flat_node2pin_map, flat_node2pin_start_map);
  ctx->saved_data["pos"] = flat_pos.detach();
  ctx->saved_data["pin_offset_x"] = pin_offset_x;
  ctx->saved_data["pin_offset_y"] = pin_offset_y;
  ctx->saved_data["pin2node_map"] = pin2node_map;
  ctx->saved_data["flat_node2pin_map"] = flat_node2pin_map;
  ctx->saved_data["flat_node2pin_start_map"] = flat_node2pin_start_map;
  ctx->saved_data["num_physical_nodes"] = num_physical_nodes;
  return output;
}

variable_list PinPosFunction::backward(AutogradContext* ctx, variable_list grad_outputs) {
  auto& saved = ctx->saved_data;
  // grad_pin_pos is not contiguous
  auto output = ECC_PLACEOPT_DISPATCH(saved["pos"].toTensor(), pin_pos_backward,
      grad_outputs[0].contiguous(), saved["pos"].toTensor(), saved["pin_offset_x"].toTensor(),
      saved["pin_offset_y"].toTensor(), saved["pin2node_map"].toTensor(), saved["flat_node2pin_map"].toTensor(),
      saved["flat_node2pin_start_map"].toTensor(), static_cast<int>(saved["num_physical_nodes"].toInt()));
  return {output, {}, {}, {}, {}, {}, {}};
}

PinPos::PinPos(torch::Tensor pin_offset_x_, torch::Tensor pin_offset_y_, const torch::Tensor& pin2node_map_,
               torch::Tensor flat_node2pin_map_, torch::Tensor flat_node2pin_start_map_, int64_t num_physical_nodes_,
               std::string algorithm_)
    : pin_offset_x(std::move(pin_offset_x_)),
      pin_offset_y(std::move(pin_offset_y_)),
      pin2node_map(pin2node_map_.to(torch::kLong)),
      flat_node2pin_map(std::move(flat_node2pin_map_)),
      flat_node2pin_start_map(std::move(flat_node2pin_start_map_)),
      num_physical_nodes(num_physical_nodes_),
      algorithm(std::move(algorithm_)) {}

torch::Tensor PinPos::forward(const torch::Tensor& pos) const {
  TORCH_CHECK(pos.numel() % 2 == 0);
  return PinPosFunction::apply(pos, pin_offset_x, pin_offset_y, pin2node_map, flat_node2pin_map,
                               flat_node2pin_start_map, num_physical_nodes);
}

}  // namespace ecc_placeopt::ops
