// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::opt {

struct NetDrvState {
  uint32_t slew_vios = 0;
  uint32_t cap_vios = 0;
  float worst_slew_ratio = 0.0f;
  float worst_cap_ratio = 0.0f;
};

inline NetDrvState measureNetDrv(const ieco::DesignView& design,
                                 const ieco::TimingView& timing,
                                 ieco::NetId nid) {
  NetDrvState s;
  if (nid == ieco::kInvalidId || !design.isNetAlive(nid) ||
      design.isClockNet(nid) || timing.isClockNet(nid)) {
    return s;
  }
  const ieco::PinId drv = design.netDriverPin(nid);
  if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
    const float mc = timing.pinMaxCapLimit(drv);
    const float nc = timing.netTotalCap(nid, ieco::CornerMode::kLate);
    if (std::isfinite(mc) && mc > 0.0f && std::isfinite(nc)) {
      s.worst_cap_ratio = nc / mc;
      if (nc > mc) s.cap_vios = 1;
    }
  }
  for (ieco::PinId p : design.netPins(nid)) {
    if (!design.isPinAlive(p)) continue;
    const float ms = timing.pinMaxSlewLimit(p);
    if (!std::isfinite(ms) || ms <= 0.0f) continue;
    const float slw = std::max(
        timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
        timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
    if (std::isfinite(slw)) {
      s.worst_slew_ratio = std::max(s.worst_slew_ratio, slw / ms);
      if (slw > ms) ++s.slew_vios;
    }
  }
  return s;
}

struct WaveDrvCulprits {
  std::unordered_set<size_t> culprits;
  std::unordered_set<size_t> sole_culprits;
};

/// Tracks pure pre-mutation DRV baselines for every net touched by a batched wave (direct
/// incident nets, 1-hop sibling/downstream slew-ripple nets, and Abacus-displaced neighbor
/// nets) and separates direct owners from 1-hop slew-ripple owners on each tracked net.
///
/// Physics of culprit attribution:
/// - Capacitance violations (`cap_regressed`) can ONLY be caused by direct owners (a 1-hop
///   sibling or upstream gate never changes another net's wire/pin capacitance or driver
///   max_cap limit).
/// - Slew violations (`slew_regressed`) prioritize direct owners when present (preventing
///   clean sibling edits from being falsely blamed for a direct culprit's bad resize), and
///   attribute to 1-hop ripple owners whenever no direct owner exists on the net.
class WaveDrvTracker {
 public:
  void captureNetBaseline(const ieco::DesignView& design, const ieco::TimingView& timing,
                          ieco::NetId nid) {
    if (nid == ieco::kInvalidId || !design.isNetAlive(nid) ||
        design.isClockNet(nid) || timing.isClockNet(nid)) {
      return;
    }
    if (before_drv_.find(nid) == before_drv_.end()) {
      before_drv_.emplace(nid, measureNetDrv(design, timing, nid));
    }
  }

  void captureInstConeBaseline(const ieco::DesignView& design, const ieco::TimingView& timing,
                               ieco::InstId inst, bool include_one_hop_ripple) {
    auto cap = [&](ieco::NetId nid) { captureNetBaseline(design, timing, nid); };
    forEachInstConeNet(design, timing, inst, include_one_hop_ripple, cap, cap);
  }

  void bindNetToEdit(const ieco::DesignView& design, const ieco::TimingView& timing,
                     ieco::NetId nid, size_t edit_idx, bool is_direct = true) {
    if (nid == ieco::kInvalidId || !design.isNetAlive(nid) ||
        design.isClockNet(nid) || timing.isClockNet(nid)) {
      return;
    }
    // Never invoke captureNetBaseline()/measureNetDrv() here: bindNetToEdit() is called
    // mid-wave after DesignView mutations have set metrics_dirty_=true, so querying
    // timing.pinSlew() would trigger a full-chip incremental STA sync per item!
    // Pre-existing nets must be snapshotted via capture*Baseline() before mutating;
    // newly created nets should use bindCreatedNetToEdit().
    auto& entry = net_owners_[nid];
    auto& vec = is_direct ? entry.direct : entry.ripple;
    if (vec.empty() || vec.back() != edit_idx) {
      vec.push_back(edit_idx);
    }
  }

  void bindCreatedNetToEdit(const ieco::DesignView& design, const ieco::TimingView& timing,
                            ieco::NetId nid, size_t edit_idx) {
    if (nid == ieco::kInvalidId || !design.isNetAlive(nid) ||
        design.isClockNet(nid) || timing.isClockNet(nid)) {
      return;
    }
    before_drv_.try_emplace(nid, NetDrvState{});
    auto& entry = net_owners_[nid];
    if (entry.direct.empty() || entry.direct.back() != edit_idx) {
      entry.direct.push_back(edit_idx);
    }
  }

  void bindInstConeToEdit(const ieco::DesignView& design, const ieco::TimingView& timing,
                          ieco::InstId inst, size_t edit_idx, bool include_one_hop_ripple) {
    forEachInstConeNet(
        design, timing, inst, include_one_hop_ripple,
        [&](ieco::NetId nid) { bindNetToEdit(design, timing, nid, edit_idx, /*is_direct=*/true); },
        [&](ieco::NetId nid) { bindNetToEdit(design, timing, nid, edit_idx, /*is_direct=*/false); });
  }

  /// After `timing.updateIncremental()`, pinpoint all edit indices whose touched nets
  /// incurred a new slew/cap violation or meaningfully worsened a pre-existing violation.
  WaveDrvCulprits analyzeCulprits(const ieco::DesignView& design,
                                  const ieco::TimingView& timing,
                                  float existing_ratio_tol = 0.005f) const {
    WaveDrvCulprits out;
    for (const auto& [nid, owners] : net_owners_) {
      if ((owners.direct.empty() && owners.ripple.empty()) || !design.isNetAlive(nid)) continue;
      auto bit = before_drv_.find(nid);
      if (bit == before_drv_.end()) continue;
      const NetDrvState& before = bit->second;
      const NetDrvState after = measureNetDrv(design, timing, nid);
      const bool cap_regressed =
          (after.cap_vios > before.cap_vios) ||
          (before.cap_vios > 0 && after.worst_cap_ratio > before.worst_cap_ratio + existing_ratio_tol);
      const bool slew_regressed =
          (after.slew_vios > before.slew_vios) ||
          (before.slew_vios > 0 && after.worst_slew_ratio > before.worst_slew_ratio + existing_ratio_tol);
      if (!cap_regressed && !slew_regressed) continue;

      if (cap_regressed) {
        if (!owners.direct.empty()) {
          if (owners.direct.size() == 1) out.sole_culprits.insert(owners.direct.front());
          for (size_t idx : owners.direct) out.culprits.insert(idx);
        }
      } else {
        // Slew-only regression: prefer direct owners first; fall back to 1-hop ripple owners
        // when no direct edit touched this net.
        const auto& blamed = !owners.direct.empty() ? owners.direct : owners.ripple;
        const size_t total_touchers = owners.direct.size() + owners.ripple.size();
        if (blamed.size() == 1 && total_touchers == 1) {
          out.sole_culprits.insert(blamed.front());
        }
        for (size_t idx : blamed) out.culprits.insert(idx);
      }
    }
    return out;
  }

 private:
  struct NetOwners {
    std::vector<size_t> direct;
    std::vector<size_t> ripple;
  };

  template <typename DirectFn, typename RippleFn>
  static void forEachInstConeNet(const ieco::DesignView& design, const ieco::TimingView& timing,
                                 ieco::InstId inst, bool include_one_hop_ripple,
                                 DirectFn&& direct_fn, RippleFn&& ripple_fn) {
    if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) return;
    for (ieco::PinId p : design.instPins(inst)) {
      if (!design.isPinAlive(p)) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid) ||
          design.isClockNet(nid) || timing.isClockNet(nid)) {
        continue;
      }
      const bool is_out = (design.pinDir(p) == ieco::PinDir::kOutput);
      const auto npins = design.netPins(nid);
      if (!is_out && npins.size() > 128) continue;
      direct_fn(nid);

      if (include_one_hop_ripple && npins.size() <= 17) {
        for (ieco::PinId np : npins) {
          if (np == p || !design.isPinAlive(np) || design.pinIsIoPort(np)) continue;
          if (design.pinDir(np) != ieco::PinDir::kInput) continue;
          const ieco::InstId sink_inst = design.pinInst(np);
          if (sink_inst == ieco::kInvalidId || sink_inst == inst ||
              !design.isInstAlive(sink_inst) || design.isInstSequential(sink_inst)) {
            continue;
          }
          for (ieco::PinId sp : design.instPins(sink_inst)) {
            if (design.isPinAlive(sp) && design.pinDir(sp) == ieco::PinDir::kOutput) {
              const ieco::NetId snid = design.pinNet(sp);
              if (snid != ieco::kInvalidId && design.isNetAlive(snid) &&
                  !design.isClockNet(snid) && !timing.isClockNet(snid)) {
                ripple_fn(snid);
              }
            }
          }
        }
      }
    }
  }

  std::unordered_map<ieco::NetId, NetDrvState> before_drv_;
  std::unordered_map<ieco::NetId, NetOwners> net_owners_;
};

}  // namespace ecc_placeopt::opt
