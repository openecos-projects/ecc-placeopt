// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/legalizer/placement_checker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <vector>

namespace ecc_placeopt::legalizer {

namespace {

bool boxesOverlapStrict(const ieco::BoxDbu& a, const ieco::BoxDbu& b) {
  return a.xl < b.xh && b.xl < a.xh && a.yl < b.yh && b.yl < a.yh;
}

bool orientCompatibleWithRow(ieco::Orient cell_orient, ieco::Orient row_orient) {
  // Standard LEF symmetry-Y allows N<->FN and FS<->S on the same power-rail row!
  if (cell_orient == row_orient) return true;
  if ((row_orient == ieco::Orient::kN && cell_orient == ieco::Orient::kFN) ||
      (row_orient == ieco::Orient::kFN && cell_orient == ieco::Orient::kN)) {
    return true;
  }
  if ((row_orient == ieco::Orient::kFS && cell_orient == ieco::Orient::kS) ||
      (row_orient == ieco::Orient::kS && cell_orient == ieco::Orient::kFS)) {
    return true;
  }
  return false;
}

struct PlacedInterval {
  int32_t xl = 0;
  int32_t xh = 0;
  ieco::InstId inst = ieco::kInvalidId;
};

}  // namespace

PlacementCheckReport checkPlacement(const ieco::DesignView& design,
                                    const PlacementCheckOptions& opts) {
  PlacementCheckReport report;
  if (!design.isAttached()) return report;

  const auto& rows = design.rows();
  // Group rows by origin_y for O(log R) lookup
  std::map<int32_t, std::vector<const ieco::RowInfo*>> rows_by_y;
  for (const auto& r : rows) {
    rows_by_y[r.origin_y].push_back(&r);
  }

  auto pushDiag = [&](const std::string& msg) {
    if (report.diagnostics.size() < opts.max_diagnostics) {
      report.diagnostics.push_back(msg);
    }
  };

  // Collect fixed/macro+halo obstacles and placement blockages
  std::vector<ieco::BoxDbu> obstacles;
  if (opts.check_blockages) {
    for (const auto& blk : design.placementBlockages()) {
      if (blk.valid()) obstacles.push_back(blk);
    }
  }

  const uint32_t nslots = design.numInstSlots();
  for (ieco::InstId iid = 0; iid < nslots; ++iid) {
    if (!design.isInstAlive(iid)) continue;
    const ieco::MasterId mid = design.instMaster(iid);
    if ((design.isMasterBlock(mid) || design.isInstFixed(iid)) && design.isInstPlaced(iid)) {
      if (!design.isMasterCore(mid) || design.isMasterBlock(mid)) {
        const auto bb = design.instBBox(iid);
        const auto halo = design.instHalo(iid);
        ieco::BoxDbu ob{bb.xl - halo.left, bb.yl - halo.bottom,
                        bb.xh + halo.right, bb.yh + halo.top};
        if (ob.valid()) obstacles.push_back(ob);
      }
    }
  }

  // Per-row placed core cells for O(N log N) cell-to-cell overlap sweep
  std::map<int32_t, std::vector<PlacedInterval>> row_intervals;

  for (ieco::InstId iid = 0; iid < nslots; ++iid) {
    if (!design.isInstAlive(iid)) continue;
    const ieco::MasterId mid = design.instMaster(iid);
    if (!design.isMasterCore(mid) || design.isMasterFiller(mid) ||
        design.isMasterEndcap(mid) || design.isMasterWelltap(mid)) {
      continue;
    }
    ++report.checked_insts;

    if (!design.isInstPlaced(iid)) {
      ++report.unplaced_count;
      pushDiag("unplaced inst: " + std::string(design.instName(iid)));
      continue;
    }

    const auto bb = design.instBBox(iid);
    const auto loc = design.instLocation(iid);
    const auto orient = design.instOrient(iid);
    const bool is_fixed = design.isInstFixed(iid);

    // Check row alignment
    const auto rit = rows_by_y.find(loc.y);
    if (rit == rows_by_y.end()) {
      if (!is_fixed) {
        ++report.off_row_count;
        pushDiag("off-row inst: " + std::string(design.instName(iid)));
      }
    } else {
      const ieco::RowInfo* matched_row = nullptr;
      for (const auto* r : rit->second) {
        const int32_t r_xh = r->origin_x + r->site_count * r->site_w;
        if (bb.xl >= r->origin_x && bb.xh <= r_xh) {
          matched_row = r;
          break;
        }
      }
      if (!matched_row) {
        if (!is_fixed) {
          ++report.out_of_row_span_count;
          pushDiag("out-of-row-span inst: " + std::string(design.instName(iid)));
        }
      } else {
        if (!is_fixed && matched_row->site_w > 0 &&
            (bb.xl - matched_row->origin_x) % matched_row->site_w != 0) {
          ++report.off_site_count;
          pushDiag("off-site inst: " + std::string(design.instName(iid)));
        }
        if (opts.check_orient && !is_fixed &&
            !orientCompatibleWithRow(orient, matched_row->orient)) {
          ++report.wrong_orient_count;
          pushDiag("wrong-orient inst: " + std::string(design.instName(iid)));
        }
      }
    }

    // Check obstacle/blockage overlap
    if (opts.check_blockages && !is_fixed) {
      for (const auto& ob : obstacles) {
        if (boxesOverlapStrict(bb, ob)) {
          ++report.blockage_overlap_count;
          pushDiag("blockage/macro overlap: " + std::string(design.instName(iid)));
          break;
        }
      }
    }

    // Register in all spanned rows (handles multi-row core cells too)
    for (auto it = rows_by_y.lower_bound(bb.yl);
         it != rows_by_y.end() && it->first < bb.yh; ++it) {
      row_intervals[it->first].push_back({bb.xl, bb.xh, iid});
    }
  }

  for (auto& [ry, ivs] : row_intervals) {
    std::sort(ivs.begin(), ivs.end(), [](const PlacedInterval& a, const PlacedInterval& b) {
      if (a.xl != b.xl) return a.xl < b.xl;
      return a.xh < b.xh;
    });
    int32_t prev_xh = std::numeric_limits<int32_t>::min();
    ieco::InstId prev_inst = ieco::kInvalidId;
    for (const auto& iv : ivs) {
      if (iv.xl < prev_xh) {
        ++report.overlap_count;
        pushDiag("overlap at y=" + std::to_string(ry) + ": " +
                 std::string(design.instName(prev_inst)) + " & " +
                 std::string(design.instName(iv.inst)));
      }
      if (iv.xh > prev_xh) {
        prev_xh = iv.xh;
        prev_inst = iv.inst;
      }
    }
  }

  return report;
}

std::optional<std::pair<ieco::PointDbu, ieco::Orient>> legalCellPos(
    const ieco::DesignView& design, ieco::InstId inst, ieco::PointDbu target_loc,
    int32_t search_radius_rows) {
  if (!design.isAttached() || !design.isInstAlive(inst)) return std::nullopt;
  const ieco::MasterId mid = design.instMaster(inst);
  const auto sz = design.masterSize(mid);
  const auto& rows = design.rows();
  if (rows.empty() || sz.w <= 0 || sz.h <= 0) return std::nullopt;

  // Build per-row occupied x-intervals excluding `inst`.
  std::map<int32_t, std::vector<const ieco::RowInfo*>> rows_by_y;
  for (const auto& r : rows) {
    rows_by_y[r.origin_y].push_back(&r);
  }
  std::vector<int32_t> row_ys;
  row_ys.reserve(rows_by_y.size());
  for (const auto& [ry, _] : rows_by_y) row_ys.push_back(ry);

  std::map<int32_t, std::vector<std::pair<int32_t, int32_t>>> occ_by_y;
  auto addOccBox = [&](const ieco::BoxDbu& bb) {
    if (!bb.valid()) return;
    for (auto it = rows_by_y.lower_bound(bb.yl);
         it != rows_by_y.end() && it->first < bb.yh; ++it) {
      occ_by_y[it->first].emplace_back(bb.xl, bb.xh);
    }
  };

  for (const auto& blk : design.placementBlockages()) addOccBox(blk);
  const uint32_t nslots = design.numInstSlots();
  for (ieco::InstId other = 0; other < nslots; ++other) {
    if (other == inst || !design.isInstAlive(other) || !design.isInstPlaced(other)) continue;
    const auto bb = design.instBBox(other);
    const auto halo = design.instHalo(other);
    addOccBox({bb.xl - halo.left, bb.yl - halo.bottom, bb.xh + halo.right, bb.yh + halo.top});
  }
  for (auto& [ry, ivs] : occ_by_y) {
    std::sort(ivs.begin(), ivs.end());
    std::vector<std::pair<int32_t, int32_t>> merged;
    for (const auto& iv : ivs) {
      if (merged.empty() || iv.first > merged.back().second) {
        merged.push_back(iv);
      } else {
        merged.back().second = std::max(merged.back().second, iv.second);
      }
    }
    ivs = std::move(merged);
  }

  // Locate nearest row index to target_loc.y
  auto it = std::lower_bound(row_ys.begin(), row_ys.end(), target_loc.y);
  int32_t center_idx = static_cast<int32_t>(std::distance(row_ys.begin(), it));
  if (center_idx >= static_cast<int32_t>(row_ys.size())) {
    center_idx = static_cast<int32_t>(row_ys.size()) - 1;
  } else if (center_idx > 0 &&
             std::abs(row_ys[center_idx - 1] - target_loc.y) <
                 std::abs(row_ys[center_idx] - target_loc.y)) {
    --center_idx;
  }

  int64_t best_dist = std::numeric_limits<int64_t>::max();
  std::optional<std::pair<ieco::PointDbu, ieco::Orient>> best;

  const int32_t r_lo = std::max<int32_t>(0, center_idx - std::max<int32_t>(1, search_radius_rows));
  const int32_t r_hi =
      std::min<int32_t>(static_cast<int32_t>(row_ys.size()) - 1,
                        center_idx + std::max<int32_t>(1, search_radius_rows));

  for (int32_t ri = r_lo; ri <= r_hi; ++ri) {
    const int32_t ry = row_ys[ri];
    const int64_t dy = std::abs(static_cast<int64_t>(ry) - target_loc.y);
    if (dy >= best_dist) continue;

    const auto oit = occ_by_y.find(ry);
    const auto* occ = (oit != occ_by_y.end()) ? &oit->second : nullptr;

    for (const auto* r : rows_by_y[ry]) {
      if (r->site_w <= 0 || r->site_h != sz.h) continue;
      const int32_t r_xl = r->origin_x;
      const int32_t r_xh = r->origin_x + r->site_count * r->site_w;
      if (r_xh - r_xl < sz.w) continue;

      auto considerGap = [&](int32_t gxl, int32_t gxh) {
        // Align gap bounds inward to site grid
        int32_t axl = r_xl + ((gxl - r_xl + r->site_w - 1) / r->site_w) * r->site_w;
        int32_t axh = r_xl + ((gxh - r_xl) / r->site_w) * r->site_w;
        if (axh - axl < sz.w) return;
        const int32_t snapped_x =
            r_xl + static_cast<int32_t>(std::llround(double(target_loc.x - r_xl) / r->site_w)) *
                       r->site_w;
        const int32_t cx = std::clamp(snapped_x, axl, axh - sz.w);
        const int64_t dist = dy + std::abs(static_cast<int64_t>(cx) - target_loc.x);
        if (dist < best_dist) {
          best_dist = dist;
          best = std::make_pair(ieco::PointDbu{cx, ry}, r->orient);
        }
      };

      int32_t cur = r_xl;
      if (occ) {
        for (const auto& [oxl, oxh] : *occ) {
          if (oxh <= cur) continue;
          if (oxl >= r_xh) break;
          if (oxl > cur) considerGap(cur, oxl);
          cur = std::max(cur, oxh);
        }
      }
      if (cur < r_xh) considerGap(cur, r_xh);
    }
  }
  return best;
}

}  // namespace ecc_placeopt::legalizer
