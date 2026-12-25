#pragma once

/// virtual_cell_density.py: integer virtual buffers participate in GP's
/// electric potential/overflow through live Steiner endpoint coordinates.
/// Count/layout selection is detached; density has endpoint, but no z, gradients.
#include <ecc_placeopt/ops/electric_potential/electric_potential.h>
#include <ecc_placeopt/params.h>

#include <functional>
#include <map>
#include <memory>
#include <vector>

namespace ecc_placeopt::ops {

struct VirtualCellPositions {
  torch::Tensor x, y, segment_indices, repeater_indices, fractions;
};

VirtualCellPositions build_equal_spaced_virtual_positions(
    const torch::Tensor& parent_x, const torch::Tensor& parent_y,
    const torch::Tensor& child_x, const torch::Tensor& child_y, const torch::Tensor& counts);

torch::Tensor build_combined_virtual_position(
    const torch::Tensor& pos, const torch::Tensor& virtual_x, const torch::Tensor& virtual_y,
    int64_t num_movable, int64_t num_fixed, int64_t num_filler);

struct VirtualDensityLayout {
  torch::Tensor size_x, size_y, sorted_node_map, movable_macro_mask;
  int64_t num_movable = 0;
};

class VirtualCellDensity {
 public:
  using Factory = std::function<std::shared_ptr<ElectricPotential>(const VirtualDensityLayout&)>;
  VirtualCellDensity(torch::Tensor counts, torch::Tensor parent_ids, torch::Tensor child_ids,
                     torch::Tensor size_x, torch::Tensor size_y, torch::Tensor macro_mask,
                     int64_t num_movable, int64_t num_fixed, int64_t num_filler,
                     double buffer_width, double buffer_height, Factory factory);

  bool active(const torch::Tensor& pos);
  /// Virtual cells reserve placement capacity while physical PlaceDB areas
  /// continue to describe physical nodes only.
  double area(const torch::Tensor& pos);
  torch::Tensor forward(const torch::Tensor& pos, const torch::Tensor& endpoint_x, const torch::Tensor& endpoint_y);
  std::pair<torch::Tensor, torch::Tensor> overflow(
      const torch::Tensor& pos, const torch::Tensor& endpoint_x, const torch::Tensor& endpoint_y);
  void reset();
  Params::Json metadata = Params::Json::object();

 private:
  void prepare_layout(const torch::Tensor& pos);
  torch::Tensor combined_position(const torch::Tensor& pos, const torch::Tensor& x, const torch::Tensor& y);
  std::shared_ptr<ElectricPotential> density_op(const torch::Tensor& pos);
  torch::Tensor counts_, parent_ids_, child_ids_, size_x_, size_y_, macro_mask_;
  torch::Tensor parent_, child_, fractions_;
  int64_t num_movable_, num_fixed_, num_filler_;
  double buffer_width_, buffer_height_;
  Factory factory_;
  int64_t layout_version_ = -1;
  torch::ScalarType layout_dtype_ = torch::kFloat32;
  std::optional<torch::Device> layout_device_;
  std::vector<int64_t> active_counts_;
  std::map<std::tuple<std::vector<int64_t>, torch::ScalarType, std::string>, std::shared_ptr<ElectricPotential>> density_ops_;
};
}  // namespace ecc_placeopt::ops
