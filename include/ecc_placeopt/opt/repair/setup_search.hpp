// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ecc_placeopt::opt {

// Orthogonal controls for additional Post-GR setup. Empty means the original search.
struct SetupSearch {
  bool branches = false;
  bool branch_drivers = false;
  bool drivers = false;
  bool frontier = false;
  bool depth = false;
  bool backup = false;
  bool pin_flow = false;
  bool checkpoint = false;
  bool adaptive = false;
  bool profile = false;
  // R9 Sizer-alignment orthogonal capabilities:
  bool polish = false;      // In-sandbox 1-hop coordinate sizing polish (polishFrozenCone)
  bool multi_topo = false;  // 3-topology VG + near-root taps + area-aware 95% root selection + DP guards
  bool rto = false;         // RepeaterTreeOpt (Topology E/F/D + analytic co-sizing) in co2/additional setup
  bool ops = false;         // Full Sizer-aligned setup ops (Pair/Chain DP, Clone multi-part, Unbuf co-upsize, PinSwap 2-pin, Restructure)
  bool gcell = false;       // GCell-preserving resize + elastic origin rebound + iRT neighbor overflow rip-up
  bool sched = false;       // Sizer ConeOpt scheduling (neg-cost ROI, hold price, Top-2 op competition, culprit pruning, ep skip, hill climb)

  bool needsJointVg() const {
    return branches || branch_drivers || drivers || frontier || depth || backup || pin_flow ||
           multi_topo;
  }
  bool enabled() const {
    return needsJointVg() || checkpoint || adaptive || profile || polish || rto || ops || gcell ||
           sched;
  }
};

inline SetupSearch parseSetupSearch(std::string_view text) {
  SetupSearch result;
  while (true) {
    const auto next = text.find(',');
    const auto name = text.substr(0, next);
    if (name == "aligned") {
      if (result.branches || result.polish || result.multi_topo || result.rto || result.ops ||
          result.gcell || result.sched) {
        throw std::invalid_argument("duplicate --post-gr-setup-search preset 'aligned'");
      }
      result.branches = result.branch_drivers = result.drivers = result.frontier = true;
      result.depth = result.backup = result.pin_flow = result.checkpoint = true;
      result.adaptive = result.profile = result.polish = result.multi_topo = true;
      result.rto = result.ops = result.gcell = result.sched = true;
    } else {
      bool* flag = nullptr;
      if (name == "branches") flag = &result.branches;
      else if (name == "branch-drivers") flag = &result.branch_drivers;
      else if (name == "drivers") flag = &result.drivers;
      else if (name == "frontier") flag = &result.frontier;
      else if (name == "depth") flag = &result.depth;
      else if (name == "backup") flag = &result.backup;
      else if (name == "pin-flow") flag = &result.pin_flow;
      else if (name == "checkpoint") flag = &result.checkpoint;
      else if (name == "adaptive") flag = &result.adaptive;
      else if (name == "profile") flag = &result.profile;
      else if (name == "polish") flag = &result.polish;
      else if (name == "multi-topo") flag = &result.multi_topo;
      else if (name == "rto") flag = &result.rto;
      else if (name == "ops") flag = &result.ops;
      else if (name == "gcell") flag = &result.gcell;
      else if (name == "sched") flag = &result.sched;
      if (!flag || *flag)
        throw std::invalid_argument("unknown or duplicate --post-gr-setup-search option '" +
                                    std::string(name) + "'");
      *flag = true;
    }
    if (next == std::string_view::npos) break;
    text.remove_prefix(next + 1);
  }
  return result;
}

}  // namespace ecc_placeopt::opt
