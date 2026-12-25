// SPDX-License-Identifier: Apache-2.0
// Unified native legalizer facade consolidating IncrementalAbacus, single-sided
// padding, protected-instance preservation, and strict checkPlacement validation.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "ecc_placeopt/legalizer/placement_checker.hpp"
#include "ieco/design_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::legalizer {

struct LegalizeOptions {
  unsigned right_pad_sites = 0;
  bool verify_after = true;
  bool allow_fallback_snap = true;
};

struct LegalizeResult {
  bool ok = false;
  uint32_t moved_cells = 0;
  double max_disp_dbu = 0.0;
  PlacementCheckReport check;
  std::string message;
};

// Legalize all non-protected movable core instances on `design` in-place
// (participating cleanly in any active ieco::EcoTransaction) without mutating
// the persistent placement status of protected or dont_touch instances.
LegalizeResult legalizeRepairPlacement(
    ieco::DesignView& design,
    std::span<const ieco::InstId> protected_instances = {},
    const LegalizeOptions& opts = {});

}  // namespace ecc_placeopt::legalizer
