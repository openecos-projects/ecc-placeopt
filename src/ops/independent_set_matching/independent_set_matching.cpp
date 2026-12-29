// Port of dreamplace/ops/independent_set_matching/independent_set_matching.py.
// The shared __call__ scaling lives in ops/detailed_place/detailed_place_op.cpp.

#include <ecc_placeopt/ops/detailed_place/detailed_place_op.h>

#include "utility/src/namespace.h"
#include <ecc_placeopt/device_dispatch.h>

#include <stdexcept>

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor independent_set_matching_forward(
    at::Tensor init_pos, at::Tensor node_size_x, at::Tensor node_size_y, at::Tensor flat_region_boxes,
    at::Tensor flat_region_boxes_start, at::Tensor node2fence_region_map, at::Tensor flat_net2pin_map,
    at::Tensor flat_net2pin_start_map, at::Tensor pin2net_map, at::Tensor flat_node2pin_map,
    at::Tensor flat_node2pin_start_map, at::Tensor pin2node_map, at::Tensor pin_offset_x, at::Tensor pin_offset_y,
    at::Tensor net_mask, double xl, double yl, double xh, double yh, double site_width, double row_height,
    int num_bins_x, int num_bins_y, int num_movable_nodes, int num_terminal_NIs, int num_filler_nodes,
    int batch_size, int set_size, int max_iters, at::Tensor net_weights, at::Tensor node_max_disp,
    at::Tensor flat_node2star_pair_start, at::Tensor star_pair_self_pin,
    at::Tensor star_pair_other_pin, at::Tensor star_pair_a, at::Tensor star_pair_b,
    at::Tensor row_is_fs, at::Tensor node_is_fs);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
at::Tensor independent_set_matching_cuda_forward(
    at::Tensor init_pos, at::Tensor node_size_x, at::Tensor node_size_y, at::Tensor flat_region_boxes,
    at::Tensor flat_region_boxes_start, at::Tensor node2fence_region_map, at::Tensor flat_net2pin_map,
    at::Tensor flat_net2pin_start_map, at::Tensor pin2net_map, at::Tensor flat_node2pin_map,
    at::Tensor flat_node2pin_start_map, at::Tensor pin2node_map, at::Tensor pin_offset_x, at::Tensor pin_offset_y,
    at::Tensor net_mask, double xl, double yl, double xh, double yh, double site_width, double row_height,
    int num_bins_x, int num_bins_y, int num_movable_nodes, int num_terminal_NIs, int num_filler_nodes,
    int batch_size, int set_size, int max_iters, at::Tensor net_weights, at::Tensor node_max_disp);
}
#endif

namespace ecc_placeopt::ops {

IndependentSetMatching::IndependentSetMatching(DetailedPlaceArgs args_, int64_t batch_size_, int64_t set_size_,
                                               int64_t max_iters_, std::string algorithm_)
    : DetailedPlaceOp(std::move(args_)),
      batch_size(batch_size_),
      set_size(set_size_),
      max_iters(max_iters_),
      algorithm(std::move(algorithm_)) {
  if (algorithm == "sequential") {
    throw std::runtime_error("ecc-placeopt: sequential independent set matching is not migrated yet");
  }
}

torch::Tensor IndependentSetMatching::run(const torch::Tensor& pos, const torch::Tensor& net_weights,
                                          const torch::Tensor& node_max_disp,
                                          const std::optional<StarPairCSR>& star_pairs) {
  auto& a = args;
  auto sp = unpack_star_pairs_for_cpp(pos, star_pairs);
  if (pos.is_cuda()) {
#if ECC_PLACEOPT_HAS_CUDA
    return DreamPlaceCuda::independent_set_matching_cuda_forward(
        pos.view(pos.numel()), a.node_size_x, a.node_size_y, a.flat_region_boxes, a.flat_region_boxes_start,
        a.node2fence_region_map, a.flat_net2pin_map, a.flat_net2pin_start_map, a.pin2net_map, a.flat_node2pin_map,
        a.flat_node2pin_start_map, a.pin2node_map, a.pin_offset_x, a.pin_offset_y, a.net_mask, a.xl, a.yl, a.xh, a.yh,
        a.site_width, a.row_height, static_cast<int>(a.num_bins_x), static_cast<int>(a.num_bins_y),
        static_cast<int>(a.num_movable_nodes), static_cast<int>(a.num_terminal_NIs), static_cast<int>(a.num_filler_nodes),
        static_cast<int>(batch_size), static_cast<int>(set_size), static_cast<int>(max_iters),
        net_weights, node_max_disp);
#else
    throw std::runtime_error("ecc-placeopt: CUDA build required for CUDA IndependentSetMatching");
#endif
  }
  auto empty_u8 = torch::empty({0}, pos.options().dtype(torch::kUInt8));
  auto row_fs = (a.row_is_fs.defined() && a.row_is_fs.numel() > 0)
                    ? a.row_is_fs.to(pos.device(), torch::kUInt8).contiguous()
                    : empty_u8;
  torch::Tensor node_fs = empty_u8;
  bool copy_back_node_fs = false;
  if (a.node_is_fs.defined() && a.node_is_fs.numel() > 0) {
    if (a.node_is_fs.device() == pos.device() && a.node_is_fs.scalar_type() == torch::kUInt8
        && a.node_is_fs.is_contiguous()) {
      node_fs = a.node_is_fs;
    } else {
      node_fs = a.node_is_fs.to(pos.device(), torch::kUInt8).contiguous();
      copy_back_node_fs = true;
    }
  }
  auto out = DREAMPLACE_NAMESPACE::independent_set_matching_forward(
      pos.view(pos.numel()), a.node_size_x, a.node_size_y, a.flat_region_boxes, a.flat_region_boxes_start,
      a.node2fence_region_map, a.flat_net2pin_map, a.flat_net2pin_start_map, a.pin2net_map, a.flat_node2pin_map,
      a.flat_node2pin_start_map, a.pin2node_map, a.pin_offset_x, a.pin_offset_y, a.net_mask, a.xl, a.yl, a.xh, a.yh,
      a.site_width, a.row_height, static_cast<int>(a.num_bins_x), static_cast<int>(a.num_bins_y),
      static_cast<int>(a.num_movable_nodes), static_cast<int>(a.num_terminal_NIs), static_cast<int>(a.num_filler_nodes),
      static_cast<int>(batch_size), static_cast<int>(set_size), static_cast<int>(max_iters),
      net_weights, node_max_disp, sp[0], sp[1], sp[2], sp[3], sp[4], row_fs, node_fs);
  if (copy_back_node_fs) {
    a.node_is_fs.copy_(node_fs.to(a.node_is_fs.options()));
  }
  return out;
}

}  // namespace ecc_placeopt::ops
