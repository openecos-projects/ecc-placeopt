// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <span>
#include <string_view>
#include <vector>

#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::opt::detail {

// Only a clock on the driven side distinguishes a divider from an ordinary data FF.
inline bool isClockDrivingSequential(const ieco::DesignView& design,
                                     const ieco::TimingView& timing,
                                     ieco::InstId inst) {
  if (inst == ieco::kInvalidId || !design.isInstAlive(inst) ||
      !design.isInstSequential(inst)) {
    return false;
  }
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    const auto dir = design.pinDir(p);
    if (dir != ieco::PinDir::kOutput && dir != ieco::PinDir::kInout) continue;
    if (timing.isClockPin(p)) return true;
    const ieco::NetId n = design.pinNet(p);
    if (n != ieco::kInvalidId && design.isNetAlive(n) &&
        (design.isClockNet(n) || timing.isClockNet(n))) {
      return true;
    }
  }
  return false;
}

// A Liberty ICG can be non-sequential and have no SDC clock or clock-pin
// annotation. Protect it before considering ordinary combinational logic.
inline bool isProtectedClockComb(const ieco::DesignView& design, const ieco::TimingView& timing,
                                 ieco::InstId inst) {
  if (timing.isMasterClockGating(design.instMaster(inst))) return true;
  if (design.isInstSequential(inst)) {
    return isClockDrivingSequential(design, timing, inst);
  }
  const std::string_view iname = design.instName(inst);
  if (iname.rfind("cts_flow_", 0) == 0 || iname.rfind("uskew_", 0) == 0) return true;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    if (timing.isClockPin(p)) return true;
    const ieco::NetId n = design.pinNet(p);
    if (n != ieco::kInvalidId && design.isNetAlive(n) &&
        (design.isClockNet(n) || timing.isClockNet(n))) {
      return true;
    }
  }
  return false;
}

// netDriverPin() identifies a driver but does not guarantee it is the only one.
inline bool hasSingleSafeDriver(const ieco::DesignView& design, const ieco::TimingView& timing,
                                std::span<const ieco::PinId> pins, ieco::PinId driver,
                                std::vector<ieco::PinId>* sinks_out = nullptr) {
  if (sinks_out) sinks_out->clear();
  unsigned driver_count = 0;
  for (ieco::PinId p : pins) {
    if (!design.isPinAlive(p)) continue;
    const auto dir = design.pinDir(p);
    if (dir == ieco::PinDir::kInout || dir == ieco::PinDir::kUnknown ||
        timing.isPinThreeState(p)) return false;
    const bool io = design.pinIsIoPort(p);
    const bool is_driver = io ? dir == ieco::PinDir::kInput : dir == ieco::PinDir::kOutput;
    const bool is_sink = io ? dir == ieco::PinDir::kOutput : dir == ieco::PinDir::kInput;
    if (is_driver) {
      if (p != driver) return false;
      ++driver_count;
    } else if (is_sink && p != driver) {
      if (sinks_out) sinks_out->push_back(p);
    } else {
      return false;
    }
  }
  return driver_count == 1;
}

inline bool hasIoPort(const ieco::DesignView& design, std::span<const ieco::PinId> pins) {
  return std::any_of(pins.begin(), pins.end(), [&](ieco::PinId pin) {
    return design.isPinAlive(pin) && design.pinIsIoPort(pin);
  });
}

// Check both live nets before a merge. A sole Liberty three-state driver can
// look like an ordinary output to DesignView::removeBuffer().
inline bool canSafelyRemoveRepeater(
    const ieco::DesignView& design, const ieco::TimingView& timing, ieco::InstId inst,
    bool require_buffer, bool require_inverter, bool skip_clock_nets,
    bool respect_dont_touch, bool skip_io_connected,
    ieco::PinId* in_drv_out = nullptr, ieco::NetId* in_net_out = nullptr,
    ieco::NetId* out_net_out = nullptr) {
  if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || design.isInstFixed(inst) ||
      (respect_dont_touch && (design.isInstDontTouch(inst) || design.isInstProtected(inst))) ||
      design.isInstSequential(inst)) return false;
  const auto master = design.instMaster(inst);
  if (master >= design.numMasters() || timing.isMasterClockGating(master) ||
      timing.isMasterMacro(master) || timing.isMasterThreeState(master)) return false;
  const bool is_buf = timing.isMasterBuffer(master);
  const bool is_inv = timing.isMasterInverter(master);
  if (is_buf == is_inv || (require_buffer && !is_buf) || (require_inverter && !is_inv) ||
      (skip_clock_nets && isProtectedClockComb(design, timing, inst))) return false;

  ieco::PinId in_pin = ieco::kInvalidId, out_pin = ieco::kInvalidId;
  for (auto pin : design.instPins(inst)) {
    if (!design.isPinAlive(pin)) continue;
    if (timing.isPinThreeState(pin) || (skip_clock_nets && timing.isClockPin(pin))) return false;
    const auto dir = design.pinDir(pin);
    if (dir == ieco::PinDir::kInput && in_pin == ieco::kInvalidId) {
      in_pin = pin;
    } else if (dir == ieco::PinDir::kOutput && out_pin == ieco::kInvalidId) {
      out_pin = pin;
    } else {
      return false;
    }
  }
  if (in_pin == ieco::kInvalidId || out_pin == ieco::kInvalidId) return false;
  const auto in_net = design.pinNet(in_pin);
  const auto out_net = design.pinNet(out_pin);
  auto editable = [&](ieco::NetId net) {
    return net != ieco::kInvalidId && design.isNetAlive(net) &&
           !(skip_clock_nets && (design.isClockNet(net) || timing.isClockNet(net))) &&
           !(respect_dont_touch && design.isDontTouchNet(net));
  };
  if (in_net == out_net || !editable(in_net) || !editable(out_net)) return false;
  const auto in_drv = design.netDriverPin(in_net);
  if (in_drv == ieco::kInvalidId || !design.isPinAlive(in_drv) ||
      (skip_clock_nets && timing.isClockPin(in_drv))) return false;
  const auto in_pins = design.netPins(in_net);
  const auto out_pins = design.netPins(out_net);
  if (!hasSingleSafeDriver(design, timing, in_pins, in_drv) ||
      !hasSingleSafeDriver(design, timing, out_pins, out_pin)) return false;
  const bool in_io = hasIoPort(design, in_pins);
  const bool out_io = hasIoPort(design, out_pins);
  if ((in_io && out_io) || (skip_io_connected && (in_io || out_io))) return false;
  if (in_drv_out) *in_drv_out = in_drv;
  if (in_net_out) *in_net_out = in_net;
  if (out_net_out) *out_net_out = out_net;
  return true;
}

// Ordinary buffer removal always preserves clock and dont-touch nets.
inline bool canSafelyRemoveRepeater(const ieco::DesignView& design, const ieco::TimingView& timing,
                                    ieco::InstId inst, ieco::NetId& in_net, ieco::NetId& out_net,
                                    ieco::PinId* in_drv = nullptr, bool skip_io_connected = false) {
  return canSafelyRemoveRepeater(design, timing, inst, /*require_buffer=*/true,
                                 /*require_inverter=*/false, /*skip_clock_nets=*/true,
                                 /*respect_dont_touch=*/true, skip_io_connected, in_drv,
                                 &in_net, &out_net);
}

}  // namespace ecc_placeopt::opt::detail
