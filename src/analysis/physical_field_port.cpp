// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/analysis/physical_field_port.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace ecc_placeopt::analysis {

void PhysicalFieldPort::setDensityGrid(ieco::BoxDbu region, uint32_t num_bins_x,
                                       uint32_t num_bins_y,
                                       std::span<const float> bin_utilization,
                                       std::span<const float> density_potential) {
  d_region_ = region;
  d_nx_ = num_bins_x;
  d_ny_ = num_bins_y;
  const size_t total = static_cast<size_t>(d_nx_) * static_cast<size_t>(d_ny_);
  bin_util_.assign(total, 0.0f);
  potential_.assign(total, 0.0f);
  avg_util_ = 0.0f;
  peak_util_ = 0.0f;
  if (total == 0) return;

  const size_t copy_u = std::min(total, bin_utilization.size());
  double sum = 0.0;
  for (size_t i = 0; i < copy_u; ++i) {
    const float v = std::isfinite(bin_utilization[i]) ? std::max(0.0f, bin_utilization[i]) : 0.0f;
    bin_util_[i] = v;
    sum += static_cast<double>(v);
    peak_util_ = std::max(peak_util_, v);
  }
  avg_util_ = static_cast<float>(sum / static_cast<double>(total));

  if (density_potential.size() >= total) {
    for (size_t i = 0; i < total; ++i) {
      potential_[i] = std::isfinite(density_potential[i]) ? density_potential[i] : 0.0f;
    }
  } else {
    // 3x3 binomial smoothing as lightweight surrogate potential when GP phi(x,y) is absent
    for (uint32_t y = 0; y < d_ny_; ++y) {
      for (uint32_t x = 0; x < d_nx_; ++x) {
        double acc = 0.0;
        double wsum = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
          const int yy = static_cast<int>(y) + dy;
          if (yy < 0 || yy >= static_cast<int>(d_ny_)) continue;
          const double wy = (dy == 0) ? 2.0 : 1.0;
          for (int dx = -1; dx <= 1; ++dx) {
            const int xx = static_cast<int>(x) + dx;
            if (xx < 0 || xx >= static_cast<int>(d_nx_)) continue;
            const double w = wy * ((dx == 0) ? 2.0 : 1.0);
            acc += w * static_cast<double>(
                           bin_util_[static_cast<size_t>(yy) * d_nx_ + static_cast<size_t>(xx)]);
            wsum += w;
          }
        }
        potential_[static_cast<size_t>(y) * d_nx_ + x] =
            (wsum > 0.0) ? static_cast<float>(acc / wsum) : 0.0f;
      }
    }
  }
}

void PhysicalFieldPort::setCongestionGrid(ieco::BoxDbu region, uint32_t num_bins_x,
                                          uint32_t num_bins_y,
                                          std::span<const float> overflow_grid) {
  c_region_ = region;
  c_nx_ = num_bins_x;
  c_ny_ = num_bins_y;
  const size_t total = static_cast<size_t>(c_nx_) * static_cast<size_t>(c_ny_);
  cong_grid_.assign(total, 0.0f);
  const size_t copy_n = std::min(total, overflow_grid.size());
  for (size_t i = 0; i < copy_n; ++i) {
    cong_grid_[i] = std::isfinite(overflow_grid[i]) ? std::max(0.0f, overflow_grid[i]) : 0.0f;
  }
}

void PhysicalFieldPort::buildFromDesign(const ieco::DesignView& design, uint32_t num_bins_x,
                                        uint32_t num_bins_y) {
  if (!design.isAttached() || num_bins_x == 0 || num_bins_y == 0) return;
  const ieco::BoxDbu box = design.coreBox().valid() ? design.coreBox() : design.dieBox();
  if (!box.valid()) return;

  const double bw = static_cast<double>(box.width()) / static_cast<double>(num_bins_x);
  const double bh = static_cast<double>(box.height()) / static_cast<double>(num_bins_y);
  const double bin_area = std::max(1.0, bw * bh);
  std::vector<float> util(static_cast<size_t>(num_bins_x) * static_cast<size_t>(num_bins_y), 0.0f);

  auto accumulateBox = [&](ieco::BoxDbu bb) {
    const int32_t xl = std::max(bb.xl, box.xl);
    const int32_t xh = std::min(bb.xh, box.xh);
    const int32_t yl = std::max(bb.yl, box.yl);
    const int32_t yh = std::min(bb.yh, box.yh);
    if (xh <= xl || yh <= yl) return;
    const uint32_t bx0 = std::min(
        num_bins_x - 1,
        static_cast<uint32_t>(std::max(0.0, std::floor((xl - box.xl) / bw))));
    const uint32_t bx1 = std::min(
        num_bins_x - 1,
        static_cast<uint32_t>(std::max(0.0, std::floor((xh - 1 - box.xl) / bw))));
    const uint32_t by0 = std::min(
        num_bins_y - 1,
        static_cast<uint32_t>(std::max(0.0, std::floor((yl - box.yl) / bh))));
    const uint32_t by1 = std::min(
        num_bins_y - 1,
        static_cast<uint32_t>(std::max(0.0, std::floor((yh - 1 - box.yl) / bh))));

    for (uint32_t by = by0; by <= by1; ++by) {
      const double y0 = static_cast<double>(box.yl) + by * bh;
      const double y1 = y0 + bh;
      const double oy = std::max(0.0, std::min<double>(yh, y1) - std::max<double>(yl, y0));
      for (uint32_t bx = bx0; bx <= bx1; ++bx) {
        const double x0 = static_cast<double>(box.xl) + bx * bw;
        const double x1 = x0 + bw;
        const double ox = std::max(0.0, std::min<double>(xh, x1) - std::max<double>(xl, x0));
        util[static_cast<size_t>(by) * num_bins_x + bx] += static_cast<float>((ox * oy) / bin_area);
      }
    }
  };

  const uint32_t ni = design.numInstSlots();
  for (ieco::InstId iid = 0; iid < ni; ++iid) {
    if (!design.isInstAlive(iid) || !design.isInstPlaced(iid)) continue;
    const ieco::MasterId mid = design.instMaster(iid);
    if (design.isMasterFiller(mid)) continue;
    accumulateBox(design.instBBox(iid));
  }
  for (const auto& blk : design.placementBlockages()) {
    accumulateBox(blk);
  }
  setDensityGrid(box, num_bins_x, num_bins_y, util);
}

float PhysicalFieldPort::sampleGrid(ieco::BoxDbu box, uint32_t nx, uint32_t ny,
                                    const std::vector<float>& grid, ieco::PointDbu loc) {
  if (nx == 0 || ny == 0 || grid.size() < static_cast<size_t>(nx) * ny || !box.valid()) {
    return 0.0f;
  }
  const double fx = std::clamp(
      (static_cast<double>(loc.x - box.xl) / static_cast<double>(box.width())) * nx - 0.5, 0.0,
      static_cast<double>(nx - 1));
  const double fy = std::clamp(
      (static_cast<double>(loc.y - box.yl) / static_cast<double>(box.height())) * ny - 0.5, 0.0,
      static_cast<double>(ny - 1));
  const uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
  const uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
  const uint32_t x1 = std::min(nx - 1, x0 + 1);
  const uint32_t y1 = std::min(ny - 1, y0 + 1);
  const float tx = static_cast<float>(fx - x0);
  const float ty = static_cast<float>(fy - y0);

  const float v00 = grid[static_cast<size_t>(y0) * nx + x0];
  const float v10 = grid[static_cast<size_t>(y0) * nx + x1];
  const float v01 = grid[static_cast<size_t>(y1) * nx + x0];
  const float v11 = grid[static_cast<size_t>(y1) * nx + x1];
  const float v0 = v00 + tx * (v10 - v00);
  const float v1 = v01 + tx * (v11 - v01);
  return v0 + ty * (v1 - v0);
}

float PhysicalFieldPort::utilizationAt(ieco::PointDbu loc) const {
  return sampleGrid(d_region_, d_nx_, d_ny_, bin_util_, loc);
}

float PhysicalFieldPort::densityPotentialAt(ieco::PointDbu loc) const {
  return sampleGrid(d_region_, d_nx_, d_ny_, potential_, loc);
}

float PhysicalFieldPort::congestionOverflowAt(ieco::PointDbu loc) const {
  if (routing_ && routing_->isAttached()) {
    return std::max(0.0f, routing_->congestionOverflowAt(loc));
  }
  return sampleGrid(c_region_, c_nx_, c_ny_, cong_grid_, loc);
}

float PhysicalFieldPort::localAreaPenaltyFactor(ieco::PointDbu loc, float target_util) const {
  float factor = 1.0f;
  if (hasDensityGrid()) {
    const float u = std::max(utilizationAt(loc), densityPotentialAt(loc));
    const float thresh = std::clamp(target_util, 0.30f, 0.95f);
    if (u > thresh) {
      const float excess = (u - thresh) / std::max(0.05f, 1.0f - thresh);
      factor += 2.0f * excess * excess;
    }
  }
  const float ovf = congestionOverflowAt(loc);
  if (ovf > 0.0f) {
    factor += 0.5f * std::min(ovf, 8.0f);
  }
  return factor;
}

}  // namespace ecc_placeopt::analysis
