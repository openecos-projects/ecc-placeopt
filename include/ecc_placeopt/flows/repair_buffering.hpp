// SPDX-License-Identifier: MIT
#pragma once

#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::flows::detail {

// Pass 2 may admit sequential cells in later rounds. Liberty clock gates
// remain ineligible even when their pins and nets lack clock annotations.
inline bool isEligibleForPreplaceAreaDownsize(const ieco::DesignView& design,
                                              const ieco::TimingView& timing, ieco::InstId inst,
                                              bool respect_dont_touch, bool allow_seq) {
  if (!design.isInstAlive(inst) || design.isInstFixed(inst) || design.isInstProtected(inst) ||
      (respect_dont_touch && design.isInstDontTouch(inst))) {
    return false;
  }
  const auto master = design.instMaster(inst);
  if (!design.isMasterCore(master) || design.isMasterFiller(master) ||
      design.isMasterEndcap(master) || design.isMasterWelltap(master) ||
      timing.isMasterClockGating(master)) {
    return false;
  }
  if (design.isInstSequential(inst)) return allow_seq;
  for (auto pin : design.instPins(inst)) {
    if (!design.isPinAlive(pin)) continue;
    if (timing.isClockPin(pin)) return false;
    const auto net = design.pinNet(pin);
    if (net != ieco::kInvalidId && design.isNetAlive(net) &&
        (design.isClockNet(net) || timing.isClockNet(net))) {
      return false;
    }
  }
  return true;
}

}  // namespace ecc_placeopt::flows::detail
