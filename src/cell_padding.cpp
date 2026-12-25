#include <ecc_placeopt/cell_padding.h>

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/numpy_compat.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace ecc_placeopt {

double set_active_cell_padding(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                               PlaceDataCollection& data, torch::Tensor& pos,
                               double target_padding_x) {
  const double current_pad = cfg.geometry.cell_padding_x;
  if (current_pad < 0.0) return 0.0;
  const double next_pad = std::max(0.0, target_padding_x);
  if (std::abs(next_pad - current_pad) <= 1e-12) {
    cfg.geometry.cell_padding_x = (next_pad == 0.0) ? 0.0 : next_pad;
    placedb.cell_padding_x = next_pad;
    data.fp_info.cell_padding_x = next_pad;
    return 0.0;
  }

  const bool single_side = is_single_side_cell_padding(cfg);
  const double sides = cell_padding_sides(single_side);
  const double delta_pad = next_pad - current_pad;
  const double delta_width = sides * delta_pad;
  const double delta_left = single_side ? 0.0 : delta_pad;
  const int64_t num_movable = placedb.num_movable_nodes();

  {
    torch::NoGradGuard no_grad;
    if (num_movable > 0 && delta_width != 0.0) {
      if (data.geom.node_size_x.defined() && data.geom.node_size_x.numel() >= num_movable) {
        data.geom.node_size_x.slice(0, 0, num_movable).add_(delta_width);
      }
      if (data.geom.original_node_size_x.defined() && data.geom.original_node_size_x.numel() >= num_movable) {
        data.geom.original_node_size_x.slice(0, 0, num_movable).add_(delta_width);
      }
      if (data.geom.node_areas.defined() && data.geom.node_size_y.defined()
          && data.geom.node_areas.numel() >= num_movable && data.geom.node_size_y.numel() >= num_movable) {
        data.geom.node_areas.slice(0, 0, num_movable).copy_(
            data.geom.node_size_x.slice(0, 0, num_movable) * data.geom.node_size_y.slice(0, 0, num_movable));
      }
      if (static_cast<int64_t>(placedb.node_size_x.size()) >= num_movable
          && data.geom.node_size_x.defined() && data.geom.node_size_x.numel() >= num_movable) {
        const auto sx_cpu = data.geom.node_size_x.slice(0, 0, num_movable)
                                .detach().to(torch::kCPU, torch::kFloat32).contiguous();
        const float* sx_p = sx_cpu.data_ptr<float>();
        for (int64_t i = 0; i < num_movable; ++i) {
          placedb.node_size_x[static_cast<size_t>(i)] = sx_p[i];
        }
        if (static_cast<int64_t>(placedb.node_size_y.size()) >= num_movable) {
          std::vector<MacroPlaceDB::Real> areas(static_cast<size_t>(num_movable));
          for (int64_t i = 0; i < num_movable; ++i) {
            areas[static_cast<size_t>(i)] =
                placedb.node_size_x[static_cast<size_t>(i)] * placedb.node_size_y[static_cast<size_t>(i)];
          }
          placedb.total_movable_node_area = numpy::pairwise_sum(areas);
        }
      }
    }

    if (num_movable > 0 && delta_left != 0.0) {
      if (data.conn.pin2node_map.defined() && data.geom.pin_offset_x.defined()) {
        auto movable_pins = (data.conn.pin2node_map >= 0) & (data.conn.pin2node_map < num_movable);
        data.geom.pin_offset_x.index_put_(
            {movable_pins}, data.geom.pin_offset_x.index({movable_pins}) + delta_left);
        if (data.geom.original_pin_offset_x.defined()
            && data.geom.original_pin_offset_x.numel() == data.geom.pin_offset_x.numel()) {
          data.geom.original_pin_offset_x.index_put_(
              {movable_pins}, data.geom.original_pin_offset_x.index({movable_pins}) + delta_left);
        }
        if (placedb.pin_offset_x.size() == placedb.pin2node_map.size()) {
          const auto px_cpu = data.geom.pin_offset_x.detach().to(torch::kCPU, torch::kFloat32).contiguous();
          const float* px_p = px_cpu.data_ptr<float>();
          for (size_t p = 0; p < placedb.pin2node_map.size(); ++p) {
            if (placedb.pin2node_map[p] >= 0 && placedb.pin2node_map[p] < num_movable) {
              placedb.pin_offset_x[p] = px_p[p];
            }
          }
        }
      }
      if (pos.defined() && pos.numel() >= num_movable) {
        pos.detach().slice(0, 0, num_movable).sub_(delta_left);
      }
    }

    cfg.geometry.cell_padding_x = (next_pad == 0.0) ? 0.0 : next_pad;
    placedb.cell_padding_x = next_pad;
    data.fp_info.cell_padding_x = next_pad;
  }

  return -delta_width;
}

double recover_active_cell_padding(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                                   PlaceDataCollection& data, torch::Tensor& pos) {
  return set_active_cell_padding(cfg, placedb, data, pos, 0.0);
}

}  // namespace ecc_placeopt
