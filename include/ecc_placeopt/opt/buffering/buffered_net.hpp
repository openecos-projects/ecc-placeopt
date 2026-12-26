// SPDX-License-Identifier: MIT
// Standalone BufferedNet tree IR (Load / Wire / Junction / Buffer) replacing
// OpenROAD rsz::BufferedNet. Supports both placement FLUTE/PD Steiner trees and
// 3D Global Routing trees (droute buffering), with blockage-aware location guards
// and direct conversion to ieco::BufferTreePlan.
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ieco/design_view.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/routing_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

enum class BufferedNetType : uint8_t {
  kLoad = 0,
  kJunction,
  kWire,
  kBuffer,
};

struct BufferedNet;
using BufferedNetPtr = std::shared_ptr<BufferedNet>;

struct BufferedNet {
  BufferedNetType type = BufferedNetType::kLoad;
  ieco::PointDbu loc{};
  int32_t layer = 0;

  // Payload by node type:
  ieco::PinId load_pin = ieco::kInvalidId;     // kLoad
  ieco::MasterId buf_master = ieco::kInvalidId; // kBuffer
  BufferedNetPtr left;                          // kWire, kBuffer, kJunction
  BufferedNetPtr right;                         // kJunction

  // Electrical / timing annotations (SI Farads, Ohms, Seconds)
  double wire_res_ohm = 0.0;
  double wire_cap_f = 0.0;
  float cap_f = 0.0f;
  float required_s = 0.0f;
  float max_load_slew_s = std::numeric_limits<float>::infinity();
  uint32_t fanout = 0;

  static BufferedNetPtr makeLoad(ieco::PinId pin, ieco::PointDbu loc, float pin_cap_f,
                                 float req_s, int32_t layer = 0);
  static BufferedNetPtr makeWire(ieco::PointDbu from_loc, BufferedNetPtr child,
                                 double res_ohm, double cap_f, int32_t layer = 0);
  static BufferedNetPtr makeJunction(ieco::PointDbu loc, BufferedNetPtr lhs, BufferedNetPtr rhs,
                                     int32_t layer = 0);
  static BufferedNetPtr makeBuffer(ieco::MasterId master, ieco::PointDbu loc,
                                   BufferedNetPtr child, float buf_in_cap_f,
                                   float stage_delay_s);

  /// Collect all sink PinIds reachable in this subtree.
  void collectLoads(std::vector<ieco::PinId>& out) const;

  /// Count how many kBuffer nodes exist in this subtree.
  uint32_t bufferCount() const;
};

/// Build an unbuffered BufferedNet tree rooted at `net`'s driver pin from an explicit
/// 3D route tree (falling back to a star tree if `rt` has no segments).
/// When `fetch_requireds` is false, skips `timing.pinRequired()` queries so callers
/// inside frozen-timing repair passes do not trigger lazy full-chip STA updates.
BufferedNetPtr buildBufferedNetTreeFromRoute(ieco::NetId net, const ieco::RouteTree3D& rt,
                                             const ieco::DesignView& design,
                                             const ieco::TimingView& timing,
                                             const analysis::ParasiticEstimator& parasitics,
                                             bool fetch_requireds = true);

/// Build an unbuffered BufferedNet tree rooted at `net`'s driver pin using either
/// 3D GR segments (when `use_gr_routes` && `routing->isAttached()`) or placement
/// blockage-aware FLUTE/PD Steiner trees from `parasitics`.
BufferedNetPtr buildBufferedNetTree(ieco::NetId net, const ieco::DesignView& design,
                                    const ieco::TimingView& timing,
                                    const analysis::ParasiticEstimator& parasitics,
                                    const ieco::RoutingView* routing = nullptr,
                                    bool use_gr_routes = true,
                                    bool fetch_requireds = true);

/// Convert a buffered `BufferedNet` tree (containing 0 or more kBuffer nodes) into
/// an atomic `ieco::BufferTreePlan` ready for `DesignView::applyBufferTree()`.
ieco::BufferTreePlan toBufferTreePlan(ieco::NetId net, const BufferedNetPtr& root);

}  // namespace ecc_placeopt::opt
