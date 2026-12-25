// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/legalizer/legalize_core.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"

#include <unordered_set>

namespace ecc_placeopt::legalizer {

LegalizeResult legalizeRepairPlacement(
    ieco::DesignView& design,
    std::span<const ieco::InstId> protected_instances,
    const LegalizeOptions& opts) {
  LegalizeResult res;
  if (!design.isAttached() || design.rows().empty()) {
    res.message = "design not attached or has no rows";
    return res;
  }

  // Primary engine: IncrementalAbacus (handles full-chip Abacus collapse,
  // fixed macros/halos, placement blockages, single-sided right padding with
  // adaptive density step-down, and protected instances without mutating status).
  IncrementalAbacus abacus;
  if (abacus.init(design, protected_instances, opts.right_pad_sites)) {
    res.moved_cells = abacus.applyPendingToDb();
    res.max_disp_dbu = abacus.maxDisplacementDbu();
    if (opts.verify_after) {
      res.check = checkPlacement(design);
      res.ok = res.check.legal();
      if (!res.ok) {
        res.message = "checkPlacement failed after Abacus legalization";
      }
    } else {
      res.ok = true;
    }
    return res;
  }

  // Fallback for non-uniform/regioned layouts: single-cell legalCellPos snap
  // for any unplaced or illegal non-protected movable cells.
  if (opts.allow_fallback_snap) {
    const std::unordered_set<ieco::InstId> prot(protected_instances.begin(),
                                                protected_instances.end());
    const uint32_t nslots = design.numInstSlots();
    for (ieco::InstId iid = 0; iid < nslots; ++iid) {
      if (!design.isInstAlive(iid) || design.isInstFixed(iid) ||
          design.isInstProtected(iid) || prot.contains(iid)) {
        continue;
      }
      const ieco::MasterId mid = design.instMaster(iid);
      if (!design.isMasterCore(mid)) continue;
      const auto loc = design.instLocation(iid);
      if (auto snapped = legalCellPos(design, iid, loc, /*search_radius_rows=*/16)) {
        if (snapped->first != loc || snapped->second != design.instOrient(iid) ||
            !design.isInstPlaced(iid)) {
          design.moveInst(iid, snapped->first, snapped->second, ieco::PlacementStatus::kPlaced);
          ++res.moved_cells;
        }
      }
    }
    res.check = checkPlacement(design);
    res.ok = res.check.legal();
    if (!res.ok) {
      res.message = "fallback snap could not resolve all placement illegalities";
    }
    return res;
  }

  res.message = "IncrementalAbacus init rejected layout geometry";
  return res;
}

}  // namespace ecc_placeopt::legalizer
