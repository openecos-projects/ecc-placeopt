#include <ecc_placeopt/ops/macro_exclusion/row_gap_blockage.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>

namespace ecc_placeopt::ops {

std::vector<RowGapBox> row_gap_boxes(
    const std::vector<float>& rows_flat,
    double xl,
    double yl,
    double xh,
    double yh,
    double site_width,
    double row_height) {
  const int64_t num_rows = static_cast<int64_t>(rows_flat.size() / 4);
  if (num_rows <= 0 || site_width <= 0.0 || row_height <= 0.0) return {};

  std::vector<int64_t> order(static_cast<size_t>(num_rows));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
    return static_cast<double>(rows_flat[static_cast<size_t>(a * 4 + 1)]) <
           static_cast<double>(rows_flat[static_cast<size_t>(b * 4 + 1)]);
  });

  const double height_raw = (yh - yl) / row_height;
  const double height_rnd = std::nearbyint(height_raw);
  if (std::abs(height_raw - height_rnd) > 0.1 || static_cast<int64_t>(height_rnd) != num_rows) {
    std::clog << "WARNING: rows are not one row per slot on the site grid; row gaps not modeled\n";
    return {};
  }

  std::vector<int64_t> left(static_cast<size_t>(num_rows), 0);
  std::vector<int64_t> right(static_cast<size_t>(num_rows), 0);
  for (int64_t i = 0; i < num_rows; ++i) {
    const size_t base = static_cast<size_t>(order[static_cast<size_t>(i)] * 4);
    const double r_xl = static_cast<double>(rows_flat[base + 0]);
    const double r_yl = static_cast<double>(rows_flat[base + 1]);
    const double r_xh = static_cast<double>(rows_flat[base + 2]);
    const double s_raw = (r_yl - yl) / row_height;
    const double l_raw = (r_xl - xl) / site_width;
    const double r_raw = (xh - r_xh) / site_width;
    const double s_rnd = std::nearbyint(s_raw);
    const double l_rnd = std::nearbyint(l_raw);
    const double r_rnd = std::nearbyint(r_raw);
    if (std::abs(s_raw - s_rnd) > 0.1 || std::abs(l_raw - l_rnd) > 0.1 || std::abs(r_raw - r_rnd) > 0.1
        || static_cast<int64_t>(s_rnd) != i || l_rnd < 0.0 || r_rnd < 0.0) {
      std::clog << "WARNING: rows are not one row per slot on the site grid; row gaps not modeled\n";
      return {};
    }
    left[static_cast<size_t>(i)] = static_cast<int64_t>(l_rnd);
    right[static_cast<size_t>(i)] = static_cast<int64_t>(r_rnd);
  }

  std::vector<RowGapBox> boxes;
  int64_t start = 0;
  for (int64_t end = 1; end <= num_rows; ++end) {
    if (end < num_rows
        && left[static_cast<size_t>(end)] == left[static_cast<size_t>(start)]
        && right[static_cast<size_t>(end)] == right[static_cast<size_t>(start)]) {
      continue;
    }
    const double box_yl = yl + (static_cast<double>(start) + RowGapBlockages::kMargin) * row_height;
    const double box_yh = yl + (static_cast<double>(end) - RowGapBlockages::kMargin) * row_height;
    const int64_t l_cnt = left[static_cast<size_t>(start)];
    const int64_t r_cnt = right[static_cast<size_t>(start)];
    if (l_cnt > 0) {
      boxes.push_back({xl - RowGapBlockages::kMargin * site_width,
                       box_yl,
                       xl + (static_cast<double>(l_cnt) - RowGapBlockages::kMargin) * site_width,
                       box_yh});
    }
    if (r_cnt > 0) {
      boxes.push_back({xh - (static_cast<double>(r_cnt) - RowGapBlockages::kMargin) * site_width,
                       box_yl,
                       xh + RowGapBlockages::kMargin * site_width,
                       box_yh});
    }
    start = end;
  }
  return boxes;
}

torch::Tensor RowGapBlockages::insert_at_index(const torch::Tensor& values, const torch::Tensor& extra) const {
  return torch::cat({values.narrow(0, 0, index),
                     extra.to(values.device(), values.scalar_type()),
                     values.narrow(0, index, values.size(0) - index)},
                    0);
}

RowGapBlockages::RowGapBlockages(const std::vector<RowGapBox>& boxes,
                                 const MacroPlaceDB& placedb,
                                 const PlaceDataCollection& data)
    : RowGapBlockages(boxes,
                      data.geom.node_size_x,
                      data.geom.node_size_y,
                      data.geom.num_pins_in_nodes,
                      data.geom.node2fence_region_map,
                      placedb.num_nodes(),
                      placedb.num_movable_nodes(),
                      placedb.num_terminals) {}

RowGapBlockages::RowGapBlockages(const std::vector<RowGapBox>& boxes,
                                 const torch::Tensor& size_x,
                                 const torch::Tensor& size_y,
                                 const torch::Tensor& num_pins,
                                 const torch::Tensor& fence_map,
                                 int64_t total_nodes,
                                 int64_t num_movable,
                                 int64_t orig_num_terminals) {
  const auto opts = size_x.options();
  count = static_cast<int64_t>(boxes.size());
  index = num_movable + orig_num_terminals;
  num_nodes = total_nodes;
  num_terminals = orig_num_terminals + count;

  std::vector<double> vx(static_cast<size_t>(count));
  std::vector<double> vy(static_cast<size_t>(count));
  std::vector<double> vw(static_cast<size_t>(count));
  std::vector<double> vh(static_cast<size_t>(count));
  for (int64_t i = 0; i < count; ++i) {
    const auto& b = boxes[static_cast<size_t>(i)];
    vx[static_cast<size_t>(i)] = b.xl;
    vy[static_cast<size_t>(i)] = b.yl;
    vw[static_cast<size_t>(i)] = b.xh - b.xl;
    vh[static_cast<size_t>(i)] = b.yh - b.yl;
  }
  x = torch::tensor(vx, torch::kFloat64).to(opts);
  y = torch::tensor(vy, torch::kFloat64).to(opts);
  box_w = torch::tensor(vw, torch::kFloat64).to(opts);
  box_h = torch::tensor(vh, torch::kFloat64).to(opts);

  node_size_x = insert_at_index(size_x, box_w);
  node_size_y = insert_at_index(size_y, box_h);
  num_pins_in_nodes = insert_at_index(num_pins, torch::zeros({count}, opts));

  auto fence = fence_map;
  if (fence.defined() && fence.numel() >= index) {
    fence = insert_at_index(fence, torch::full({count}, kNoFenceRegion, fence.options()));
  }
  node2fence_region_map = fence;
}

std::optional<RowGapBlockages> RowGapBlockages::build(const MacroPlaceDB& placedb,
                                                      const PlaceDataCollection& data) {
  if (placedb.rows.empty()) return std::nullopt;
  auto boxes = row_gap_boxes(placedb.rows, placedb.xl, placedb.yl, placedb.xh, placedb.yh,
                             placedb.site_width, placedb.row_height);
  if (boxes.empty()) return std::nullopt;
  std::clog << "RowGapBlockages: " << boxes.size() << " fixed blockage node(s) during legalization\n";
  return RowGapBlockages(boxes, placedb, data);
}

void RowGapBlockages::sync_node_sizes(const PlaceDataCollection& data) {
  torch::NoGradGuard no_grad;
  auto sync_one = [&](const torch::Tensor& src, torch::Tensor& dst) {
    if (!src.defined() || !dst.defined() || src.numel() < index) return;
    const auto aligned = src.detach().to(dst.device(), dst.scalar_type());
    dst.narrow(0, 0, index).copy_(aligned.narrow(0, 0, index));
    const int64_t tail = aligned.numel() - index;
    if (tail > 0 && index + count + tail <= dst.numel()) {
      dst.narrow(0, index + count, tail).copy_(aligned.narrow(0, index, tail));
    }
  };
  sync_one(data.geom.node_size_x, node_size_x);
  sync_one(data.geom.node_size_y, node_size_y);
}

void RowGapBlockages::sync_movable_sizes(const PlaceDataCollection& data) {
  sync_node_sizes(data);
}

torch::Tensor RowGapBlockages::extend(const torch::Tensor& pos, const PlaceDataCollection& data) {
  sync_node_sizes(data);
  return extend(pos);
}

torch::Tensor RowGapBlockages::extend(const torch::Tensor& pos) const {
  const auto px = pos.narrow(0, 0, num_nodes);
  const auto py = pos.narrow(0, num_nodes, num_nodes);
  const auto bx = x.to(pos.device(), pos.scalar_type());
  const auto by = y.to(pos.device(), pos.scalar_type());
  return torch::cat({px.narrow(0, 0, index), bx, px.narrow(0, index, num_nodes - index),
                     py.narrow(0, 0, index), by, py.narrow(0, index, num_nodes - index)},
                    0);
}

torch::Tensor RowGapBlockages::extend_weights(const torch::Tensor& weights) const {
  if (!weights.defined() || weights.numel() == 0) return weights;
  const auto ones = torch::ones({count}, weights.options());
  return insert_at_index(weights, ones);
}

torch::Tensor RowGapBlockages::strip(const torch::Tensor& pos) const {
  const int64_t n = num_nodes + count;
  const auto px = pos.narrow(0, 0, n);
  const auto py = pos.narrow(0, n, n);
  const int64_t tail = n - (index + count);
  return torch::cat({px.narrow(0, 0, index), px.narrow(0, index + count, tail),
                     py.narrow(0, 0, index), py.narrow(0, index + count, tail)},
                    0);
}

}  // namespace ecc_placeopt::ops
