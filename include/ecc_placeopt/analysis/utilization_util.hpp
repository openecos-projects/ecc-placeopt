// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "ieco/design_view.hpp"

namespace ecc_placeopt::analysis {

namespace detail {

inline ieco::BoxDbu clipBox(const ieco::BoxDbu& a, const ieco::BoxDbu& b) {
  ieco::BoxDbu out;
  out.xl = std::max(a.xl, b.xl);
  out.yl = std::max(a.yl, b.yl);
  out.xh = std::min(a.xh, b.xh);
  out.yh = std::min(a.yh, b.yh);
  return out;
}

inline double computeRectUnionAreaDbu2(const std::vector<ieco::BoxDbu>& rects) {
  if (rects.empty()) return 0.0;
  if (rects.size() == 1) {
    return static_cast<double>(std::max<int64_t>(0, rects[0].area()));
  }

  std::vector<int32_t> xs;
  xs.reserve(rects.size() * 2);
  for (const auto& r : rects) {
    if (!r.valid()) continue;
    xs.push_back(r.xl);
    xs.push_back(r.xh);
  }
  std::sort(xs.begin(), xs.end());
  xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
  if (xs.size() < 2) return 0.0;

  double total = 0.0;
  std::vector<std::pair<int32_t, int32_t>> y_ivs;
  y_ivs.reserve(rects.size());
  for (size_t i = 0; i + 1 < xs.size(); ++i) {
    const int32_t x0 = xs[i];
    const int32_t x1 = xs[i + 1];
    if (x1 <= x0) continue;
    y_ivs.clear();
    for (const auto& r : rects) {
      if (r.xl <= x0 && r.xh >= x1) {
        y_ivs.emplace_back(r.yl, r.yh);
      }
    }
    if (y_ivs.empty()) continue;
    std::sort(y_ivs.begin(), y_ivs.end());
    int64_t covered_y = 0;
    int32_t cur_l = y_ivs[0].first;
    int32_t cur_h = y_ivs[0].second;
    for (size_t j = 1; j < y_ivs.size(); ++j) {
      if (y_ivs[j].first > cur_h) {
        covered_y += static_cast<int64_t>(cur_h - cur_l);
        cur_l = y_ivs[j].first;
        cur_h = y_ivs[j].second;
      } else {
        cur_h = std::max(cur_h, y_ivs[j].second);
      }
    }
    covered_y += static_cast<int64_t>(cur_h - cur_l);
    total += static_cast<double>(x1 - x0) * static_cast<double>(covered_y);
  }
  return total;
}

}  // namespace detail

/// Compute macro-, blockage-, and fixed-cell-aware placeable standard-cell area in DBU^2.
/// Consistent with IncrementalAbacus subrow construction:
///   placeable = core_area - union(placementBlockages, macros+halo) - fixed/phys-only stdcells.
/// Guards against degenerate designs by flooring at core_area if obstacles cover >=90% of core.
inline double computePlaceableAreaDbu2(const ieco::DesignView& design) {
  const auto core = design.coreBox().valid() ? design.coreBox() : design.dieBox();
  const double core_area = static_cast<double>(std::max<int64_t>(1, core.width())) *
                           static_cast<double>(std::max<int64_t>(1, core.height()));

  // 1. Collect large obstacles (placement blockages and non-core macros/blocks + halos)
  //    whose footprints may overlap each other, and compute their exact 2D union area.
  std::vector<ieco::BoxDbu> big_obs;
  const auto& blockages = design.placementBlockages();
  big_obs.reserve(blockages.size() + 16);
  for (const auto& blk : blockages) {
    if (!blk.valid()) continue;
    const auto clipped = detail::clipBox(blk, core);
    if (clipped.valid()) {
      big_obs.push_back(clipped);
    }
  }

  // 2. Collect fixed/physical-only stdcell area separately (non-overlapping on rows)
  //    so designs with thousands of endcaps/welltaps remain O(N) fast.
  std::vector<ieco::BoxDbu> small_obs;
  const uint32_t nslots = design.numInstSlots();
  for (ieco::InstId iid = 0; iid < nslots; ++iid) {
    if (!design.isInstAlive(iid)) continue;
    const ieco::MasterId mid = design.instMaster(iid);
    if (design.isMasterFiller(mid)) continue;

    const bool is_non_core =
        !design.isMasterCore(mid) || design.isMasterBlock(mid) || design.isMasterPad(mid);
    const bool is_phys_only = design.isMasterEndcap(mid) || design.isMasterWelltap(mid);
    const bool is_fixed_std = design.isInstFixed(iid);
    if (!is_non_core && !is_phys_only && !is_fixed_std) continue;

    if (!design.isInstPlaced(iid) && !is_fixed_std) continue;
    auto bb = design.instBBox(iid);
    if (!bb.valid()) continue;
    if (is_non_core) {
      const auto halo = design.instHalo(iid);
      bb.xl -= halo.left;
      bb.yl -= halo.bottom;
      bb.xh += halo.right;
      bb.yh += halo.top;
      const auto clipped = detail::clipBox(bb, core);
      if (clipped.valid()) {
        big_obs.push_back(clipped);
      }
    } else {
      const auto clipped = detail::clipBox(bb, core);
      if (clipped.valid()) {
        small_obs.push_back(clipped);
      }
    }
  }

  double obs_area = 0.0;
  if (big_obs.size() <= 1024) {
    obs_area = detail::computeRectUnionAreaDbu2(big_obs);
  } else {
    // Pathological blockage count: clamp raw sum to core_area.
    for (const auto& r : big_obs) {
      obs_area += static_cast<double>(r.area());
    }
    obs_area = std::min(obs_area, core_area);
  }

  double small_area = 0.0;
  for (const auto& s : small_obs) {
    double a = static_cast<double>(s.area());
    if (!big_obs.empty() && big_obs.size() <= 256) {
      // Avoid double-subtracting fixed/tap cells sitting inside a macro or blockage.
      double overlap = 0.0;
      for (const auto& b : big_obs) {
        const auto inter = detail::clipBox(s, b);
        if (inter.valid()) {
          overlap += static_cast<double>(inter.area());
        }
      }
      a = std::max(0.0, a - overlap);
    }
    small_area += a;
  }

  const double placeable = core_area - (obs_area + small_area);
  return (placeable > core_area * 0.10) ? placeable : core_area;
}

inline double computePlaceableAreaUm2(const ieco::DesignView& design) {
  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  return computePlaceableAreaDbu2(design) / (dbu * dbu);
}

/// Compute total area of movable standard cells in DBU^2 (excludes macros, fillers,
/// endcaps, welltaps, and fixed instances already subtracted from placeable area).
inline double computeMovableStdCellAreaDbu2(const ieco::DesignView& design) {
  double area = 0.0;
  const uint32_t nslots = design.numInstSlots();
  for (ieco::InstId iid = 0; iid < nslots; ++iid) {
    if (!design.isInstAlive(iid) || design.isInstFixed(iid)) continue;
    const ieco::MasterId mid = design.instMaster(iid);
    if (!design.isMasterCore(mid) || design.isMasterFiller(mid) ||
        design.isMasterEndcap(mid) || design.isMasterWelltap(mid)) {
      continue;
    }
    area += static_cast<double>(design.masterSize(mid).area());
  }
  return area;
}

inline double computeMovableStdCellAreaUm2(const ieco::DesignView& design) {
  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  return computeMovableStdCellAreaDbu2(design) / (dbu * dbu);
}

/// Compute macro- and blockage-aware standard-cell utilization in [0, +inf).
inline double computePlaceableUtilization(const ieco::DesignView& design) {
  const double placeable = computePlaceableAreaDbu2(design);
  if (placeable <= 0.0) return 0.0;
  return computeMovableStdCellAreaDbu2(design) / placeable;
}

// Signed headroom in DBU^2. A design over budget must first repay the excess.
inline double remainingMovableAreaDbu2(const ieco::DesignView& design, double limit) {
  return limit * computePlaceableAreaDbu2(design) - computeMovableStdCellAreaDbu2(design);
}

inline bool fitsAreaChange(double remaining_dbu2, double delta_dbu2) {
  return std::isfinite(remaining_dbu2) && std::isfinite(delta_dbu2) &&
         (delta_dbu2 <= 0.0 || delta_dbu2 <= remaining_dbu2);
}

/// Accept a wave within the limit, or one that does not worsen an existing excess.
inline bool withinUtilizationBudget(double before, double after, double limit) {
  return std::isfinite(before) && std::isfinite(after) && std::isfinite(limit) &&
         after <= std::max(before, limit) + 1e-9;
}

}  // namespace ecc_placeopt::analysis
