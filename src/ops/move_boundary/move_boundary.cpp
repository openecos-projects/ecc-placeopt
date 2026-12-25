// Port of dreamplace/ops/move_boundary/move_boundary.py: MoveBoundaryFunction
// and MoveBoundary (CPU).

#include <ecc_placeopt/ops/move_boundary/move_boundary.h>

#include "utility/src/namespace.h"
#include <ecc_placeopt/device_dispatch.h>

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor move_boundary_forward(at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y, double xl, double yl,
                                 double xh, double yh, int num_movable_nodes, int num_filler_nodes);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
at::Tensor move_boundary_forward(at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y, double xl, double yl,
                                 double xh, double yh, int num_movable_nodes, int num_filler_nodes);
}
#endif

namespace ecc_placeopt::ops {

MoveBoundary::MoveBoundary(torch::Tensor node_size_x_, torch::Tensor node_size_y_, const FloorplanInfo& fp_info_,
                           int64_t num_movable_nodes_, int64_t num_filler_nodes_)
    : node_size_x(std::move(node_size_x_)),
      node_size_y(std::move(node_size_y_)),
      fp_info(fp_info_),
      num_movable_nodes(num_movable_nodes_),
      num_filler_nodes(num_filler_nodes_) {}

torch::Tensor MoveBoundary::forward(const torch::Tensor& pos) const {
  // MoveBoundaryFunction.forward is called directly, not through apply: the
  // kernel writes through the data pointer and autograd does not see it.
  return ECC_PLACEOPT_DISPATCH(pos, move_boundary_forward, pos.view(pos.numel()), node_size_x, node_size_y, fp_info.xl,
                                                     fp_info.yl, fp_info.xh, fp_info.yh,
                                                     static_cast<int>(num_movable_nodes),
                                                     static_cast<int>(num_filler_nodes));
}

}  // namespace ecc_placeopt::ops
