// SPDX-License-Identifier: Apache-2.0
// Native placement legality checker & single-cell legalCellPos snap replacing OpenDP.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ieco/design_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::legalizer {

struct PlacementCheckReport {
  uint32_t checked_insts = 0;
  uint32_t unplaced_count = 0;
  uint32_t off_row_count = 0;
  uint32_t off_site_count = 0;
  uint32_t wrong_orient_count = 0;
  uint32_t out_of_row_span_count = 0;
  uint32_t overlap_count = 0;
  uint32_t blockage_overlap_count = 0;
  std::vector<std::string> diagnostics;

  bool legal() const {
    return unplaced_count == 0 && off_row_count == 0 && off_site_count == 0 &&
           wrong_orient_count == 0 && out_of_row_span_count == 0 &&
           overlap_count == 0 && blockage_overlap_count == 0;
  }
};

struct PlacementCheckOptions {
  bool check_orient = true;
  bool check_blockages = true;
  uint32_t max_diagnostics = 32;
};

// Full placement legality audit matching Opendp::checkPlacement semantics:
// verifies placement status, row y, site x, row orientation parity, row span,
// fixed macro + halo + blockage exclusion, and zero cell-to-cell overlap.
PlacementCheckReport checkPlacement(const ieco::DesignView& design,
                                    const PlacementCheckOptions& opts = {});

// Fast single-cell legal position finder (replacement for Opendp::legalCellPos).
// Finds the nearest legal (PointDbu, Orient) for `inst` near `target_loc` without
// disturbing any other cell, respecting rows, sites, fixed obstacles/halos,
// placement blockages, and currently placed cells.
std::optional<std::pair<ieco::PointDbu, ieco::Orient>> legalCellPos(
    const ieco::DesignView& design, ieco::InstId inst, ieco::PointDbu target_loc,
    int32_t search_radius_rows = 8);

}  // namespace ecc_placeopt::legalizer
