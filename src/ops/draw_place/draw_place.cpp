// Port of dreamplace/ops/draw_place/draw_place.py: DrawPlaceFunction and
// DrawPlace. PlaceDrawer.py (matplotlib fallback) is not migrated.

#include <ecc_placeopt/ops/draw_place/draw_place.h>

#include "utility/src/namespace.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>

DREAMPLACE_BEGIN_NAMESPACE
int draw_place_forward(at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y, at::Tensor pin_offset_x,
                       at::Tensor pin_offset_y, at::Tensor pin2node_map, double xl, double yl, double xh, double yh,
                       double site_width, double row_height, double bin_size_x, double bin_size_y,
                       int num_movable_nodes, int num_filler_nodes, const std::string& filename, bool show_fillers);
DREAMPLACE_END_NAMESPACE

namespace ecc_placeopt::ops {

DrawPlace::DrawPlace(torch::Tensor node_size_x_, torch::Tensor node_size_y_, torch::Tensor pin_offset_x_,
                     torch::Tensor pin_offset_y_, torch::Tensor pin2node_map_, const FloorplanInfo& fp_info_,
                     double bin_size_x_, double bin_size_y_, int64_t num_movable_nodes_, int64_t num_filler_nodes_)
    : node_size_x(std::move(node_size_x_)),
      node_size_y(std::move(node_size_y_)),
      pin_offset_x(std::move(pin_offset_x_)),
      pin_offset_y(std::move(pin_offset_y_)),
      pin2node_map(std::move(pin2node_map_)),
      fp_info(fp_info_),
      bin_size_x(bin_size_x_),
      bin_size_y(bin_size_y_),
      num_movable_nodes(num_movable_nodes_),
      num_filler_nodes(num_filler_nodes_) {}

bool DrawPlace::forward(const torch::Tensor& pos, const std::string& filename) const {
  auto suffix = std::filesystem::path(filename).extension().string();
  std::transform(suffix.begin(), suffix.end(), suffix.begin(), [](unsigned char c) { return std::tolower(c); });
  if (suffix != ".png" && suffix != ".pdf" && suffix != ".svg") {
    throw std::invalid_argument("unsupported placement drawing format: " + (suffix.empty() ? filename : suffix));
  }
  return DREAMPLACE_NAMESPACE::draw_place_forward(
             pos.detach().cpu().contiguous(), node_size_x.detach().cpu().contiguous(),
             node_size_y.detach().cpu().contiguous(), pin_offset_x.detach().cpu().contiguous(),
             pin_offset_y.detach().cpu().contiguous(), pin2node_map.detach().cpu().contiguous(), fp_info.xl,
             fp_info.yl, fp_info.xh, fp_info.yh, fp_info.site_width, fp_info.row_height, bin_size_x, bin_size_y,
             static_cast<int>(num_movable_nodes), static_cast<int>(num_filler_nodes), filename, true) != 0;
}

}  // namespace ecc_placeopt::ops
