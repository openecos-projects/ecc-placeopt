// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "ieco/design_view.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::opt::detail {

inline uint32_t boundedFanout(float limit, uint32_t ceiling = std::numeric_limits<uint32_t>::max()) {
  // Floor fractional limits and saturate before conversion (UINT32_MAX rounds up in float).
  return limit > 0.0f ? static_cast<uint32_t>(std::min<double>(limit, ceiling)) : ceiling;
}

inline uint32_t liveFanout(const ieco::DesignView& design, ieco::NetId net, ieco::PinId driver) {
  uint32_t loads = 0;
  for (auto pin : design.netPins(net)) {
    if (pin != driver && design.isPinAlive(pin)) ++loads;
  }
  return loads;
}

// replaceMaster preserves connected pin IDs and net membership, even when a
// single output changes name. Check every output before committing placement.
inline bool tryResizeWithFanoutGuard(ieco::DesignView& design, ieco::TimingView& timing,
                                     ieco::InstId inst, ieco::MasterId candidate,
                                     uint32_t ceiling = std::numeric_limits<uint32_t>::max(),
                                     const std::function<bool()>& check_placement = {}) {
  struct Output {
    ieco::PinId pin;
    ieco::NetId net;
    uint32_t loads;
    uint32_t limit;
  };
  ceiling = boundedFanout(timing.designMaxFanoutLimit(), ceiling);
  const auto limit = [&](ieco::PinId pin) {
    return boundedFanout(timing.pinMaxFanoutLimit(pin), ceiling);
  };
  std::vector<Output> outputs;
  for (auto pin : design.instPins(inst)) {
    if (!design.isPinAlive(pin) || design.pinDir(pin) != ieco::PinDir::kOutput) continue;
    const auto net = design.pinNet(pin);
    if (net == ieco::kInvalidId || !design.isNetAlive(net)) continue;
    outputs.push_back({pin, net, liveFanout(design, net, pin), limit(pin)});
  }

  ieco::EcoTransaction tx(design);
  if (!design.replaceMaster(inst, candidate)) return false;
  // OpenSTA looks up Liberty limits on the linked pins, including after undo.
  const bool opensta = timing.activeBackend() == ieco::TimingBackendKind::kOpenSta;
  if (opensta) timing.reconcileReclaimedSlots();
  const bool safe = std::all_of(outputs.begin(), outputs.end(), [&](const Output& out) {
    if (!design.isPinAlive(out.pin) || design.pinNet(out.pin) != out.net ||
        design.pinDir(out.pin) != ieco::PinDir::kOutput) return false;
    // Existing violations may remain only if their excess does not increase.
    return limit(out.pin) >= std::min(out.loads, out.limit);
  });
  if (!safe || (check_placement && !check_placement())) {
    tx.rollback();
    if (opensta) timing.reconcileReclaimedSlots();
    return false;
  }
  tx.commit();
  return true;
}

// TimingView exposes Liberty max_fanout only on bound pins. Bind one isolated
// instance per repeater in a single reversible batch, including unused masters.
// Keep the result through tree edits, when new OpenSTA pins are still unbound.
inline std::vector<uint32_t> repeaterFanoutLimits(ieco::DesignView& design, ieco::TimingView& timing,
                                                 bool allow_inverters, bool respect_dont_use,
                                                 uint32_t ceiling) {
  std::vector<uint32_t> limits(design.numMasters(), ceiling);
  std::vector<ieco::InstId> probes;
  ieco::EcoTransaction tx(design);
  for (ieco::MasterId m = 0; m < design.numMasters(); ++m) {
    if (!design.isMasterCore(m) || (respect_dont_use && design.isDontUseMaster(m))) continue;
    if (!timing.isMasterBuffer(m) && !(allow_inverters && timing.isMasterInverter(m))) continue;
    auto name = "__fanout_probe_" + std::to_string(m);
    while (design.findInst(name) != ieco::kInvalidId) name += "_";
    const auto inst = design.createInst(name, m, {});
    limits[m] = 0;
    if (inst != ieco::kInvalidId) probes.push_back(inst);
  }
  auto sync = [&] {
    if (timing.activeBackend() == ieco::TimingBackendKind::kOpenSta) timing.reconcileReclaimedSlots();
    else timing.updateIncremental();
  };
  sync();
  for (auto inst : probes) {
    for (auto pin : design.instPins(inst)) {
      if (design.pinDir(pin) == ieco::PinDir::kOutput) {
        limits[design.instMaster(inst)] = boundedFanout(timing.pinMaxFanoutLimit(pin), ceiling);
      }
    }
  }
  tx.rollback();
  sync();
  return limits;
}

inline bool withinFanout(const ieco::DesignView& design, const ieco::TimingView& timing,
                         ieco::NetId net, uint32_t ceiling, const std::vector<uint32_t>& limits) {
  if (!design.isNetAlive(net)) return false;
  const auto driver = design.netDriverPin(net);
  if (driver == ieco::kInvalidId) return false;
  auto limit = boundedFanout(timing.pinMaxFanoutLimit(driver), ceiling);
  if (!limits.empty() && !design.pinIsIoPort(driver)) {
    const auto master = design.instMaster(design.pinInst(driver));
    limit = std::min(limit, limits.at(master));
  }
  return liveFanout(design, net, driver) <= limit;
}

}  // namespace ecc_placeopt::opt::detail
