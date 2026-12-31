// SPDX-License-Identifier: MIT
// Combinational logic cone extractor from ieco::DesignView into an in-memory
// ABC AIG (Abc_Ntk_t*) built directly from LogicTermToken RPN formulas.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace abc {
struct Abc_Ntk_t_;
using Abc_Ntk_t = Abc_Ntk_t_;
}  // namespace abc

namespace ecc_placeopt::abc_bridge {

// Apply the same Liberty exclusions to cone members and mapping libraries.
// A macro may expose a combinational function even with LEF CLASS CORE.
inline bool isResynthesisMaster(const ieco::TimingView& timing, ieco::MasterId mid) {
  return !timing.isMasterSequential(mid) && !timing.isMasterClockGating(mid) &&
         !timing.isMasterThreeState(mid) && !timing.isMasterMacro(mid);
}

class NetProtectionCache;

struct ConeExtractOptions {
  uint32_t max_fanin_hops = 3;
  uint32_t max_cone_insts = 32;
  uint32_t max_pi_count = 24;
  /// Include fanin gates even if they have fanout outside the cone (marks their
  /// output net as an additional cone PO so external consumers stay driven!).
  bool allow_multi_output_cone = true;
  /// Always protect spatial HFN inverter trees (`midhfn*`, `hfn_*` INV) so ABC `strash`
  /// never destroys even-depth INV HFN trees (`INV(INV(x))=x`) that `removeRedundantBuffers`
  /// does not rebuild. When `exclude_hfn_buf_trees` is also true (recommended for partial
  /// localized sub-cones), non-inverting `midhfn*`/`hfn_*` BUF trees and high-fanout
  /// `rd_buf*`/`vg_buf*` trees are excluded too; whole FF-to-FF cones set it false so
  /// mid-cone BUF trees don't split a single cone into disconnected halves.
  bool exclude_hfn_inv_trees = true;
  bool exclude_hfn_buf_trees = false;
  /// When true, backward fanin expansion prioritizes worst-slack drivers first and
  /// stops expanding combinational drivers whose output pin late slack exceeds
  /// `fanin_max_slack_s` (off-critical side cones cleanly become cone PIs!).
  bool filter_fanin_by_slack = false;
  float fanin_max_slack_s = 0.0f;
  /// Optional pre-captured instance late slack map (used when timing was rolled back
  /// after a diagnostic cleanup transaction). If absent or missing an entry, falls back
  /// to `timing.pinWorstSlack(drv, kLate)`.
  const std::unordered_map<ieco::InstId, float>* inst_slack_override = nullptr;
  /// Optional pre-captured per-net late `(rise_s, fall_s)` arrival times and `(req_s, slack_s)`
  /// from a clean post-HFN/post-DRV timing snapshot (falls back to live `timing` queries).
  const std::unordered_map<ieco::NetId, std::pair<float, float>>* net_arrival_override = nullptr;
  const std::unordered_map<ieco::NetId, std::pair<float, float>>* net_req_slack_override = nullptr;
  /// Cap relative PI arrival / PO downstream offsets (ps) to filter out unconstrained outliers.
  float max_arrival_spread_ps = 2000.0f;
  /// When true, fail-closed if any external combinational path re-enters the cone
  /// (PO -> outside combinational logic -> PI), preventing combinational cycles after resyn.
  bool require_convex_boundary = true;
  /// Optional writable region. Protect every gate outside it, including traversal through it.
  const std::unordered_set<ieco::InstId>* allowed_insts = nullptr;
  /// Optional per-pass memoization cache for net protection checks (avoids O(F^2) pin scans
  /// across mega-fanout broadcast nets when extracting many cones on one read-only snapshot).
  NetProtectionCache* net_protection_cache = nullptr;
};

struct BoundaryManifest {
  std::vector<std::string> pi_names;
  std::vector<ieco::NetId> pi_nets;
  std::vector<std::string> po_names;
  std::vector<ieco::NetId> po_nets;
  std::unordered_map<std::string, uint32_t> pi_name_to_idx;
  std::unordered_map<std::string, uint32_t> po_name_to_idx;
};

struct ExtractedCone {
  std::vector<ieco::InstId> cone_insts;  // Topologically sorted (inputs -> outputs)
  std::vector<ieco::NetId> pi_nets;      // External nets driving the cone
  std::vector<ieco::NetId> po_nets;      // Cone nets driving external sinks
  std::vector<ieco::NetId> internal_nets;
  std::unordered_map<ieco::NetId, uint32_t> pi_net_to_idx;
  std::unordered_map<ieco::NetId, uint32_t> po_net_to_idx;
  /// Relative late arrival times `(rise_ps, fall_ps) >= 0` at each PI net (shifted by min PI arrival).
  std::vector<std::pair<float, float>> pi_arrival_ps;
  /// Relative downstream delay offset `>= 0` (ps) at each PO net (`req_ref - po_req` on critical POs).
  std::vector<float> po_downstream_ps;
  /// Optional post-HFN boundary cap ceiling (fF) per PO net and driver slew (ps) per PI net,
  /// captured before rolling back temporary HFN/RD repeaters so ABC sees true post-HFN loads.
  std::vector<std::pair<float, float>> po_cap_ceiling_ff;
  std::vector<std::pair<float, float>> pi_slew_override_ps;
  bool has_pi_arrivals = false;
  bool has_po_downstream = false;
  double orig_physical_area_um2 = 0.0;
  ieco::PointDbu centroid_dbu{};
  /// When populated, keep PI arrivals and per-receiver RATs in the same absolute
  /// post-repair time frame (ps). ABC consumes the corresponding relative offsets.
  std::vector<std::pair<float, float>> pi_absolute_ps;
  std::unordered_map<ieco::PinId, std::pair<float, float>> receiver_required_ps;
  bool valid() const { return !cone_insts.empty() && !pi_nets.empty() && !po_nets.empty(); }
};

/// Returns true if `iid` is a protected spatial HFN repeater (`midhfn*`/`hfn_*` INV always
/// when `protect_inv`, plus `midhfn*`/`hfn_*` BUF and high-fanout `rd_buf*`/`vg_buf*` when
/// `protect_buf`).
bool isProtectedHfnRepeater(const ieco::DesignView& design,
                            const ieco::TimingView& timing,
                            ieco::InstId iid,
                            bool protect_inv = true,
                            bool protect_buf = true);

/// Returns exact count of alive drivers on `nid` (IO input ports + output pins).
uint32_t countNetDrivers(const ieco::DesignView& design, ieco::NetId nid);

/// Returns true if `nid` must NOT be restructured or buffered: dead/invalid net, DEF or STA
/// clock net, dont_touch net, multi-driver net, or net touching any STA clock,
/// bidirectional or tri-state pin.
bool isProtectedOrClockOrTristateNet(const ieco::DesignView& design,
                                     const ieco::TimingView& timing,
                                     ieco::NetId nid);

/// Per-pass memoizing cache for `isProtectedOrClockOrTristateNet` and `countNetDrivers == 1`.
/// Uses a flat O(1) vector when constructed with `net_slots > 0`, or a sparse hash map when
/// constructed with `net_slots == 0` (for single-cone calls without O(N_nets) allocation).
class NetProtectionCache {
 public:
  explicit NetProtectionCache(size_t net_slots = 0) : flat_(net_slots, 0u) {}

  void reset(size_t net_slots) {
    flat_.assign(net_slots, 0u);
    sparse_.clear();
  }

  void invalidate(ieco::NetId nid) {
    if (nid == ieco::kInvalidId) return;
    if (static_cast<size_t>(nid) < flat_.size()) {
      flat_[static_cast<size_t>(nid)] = 0u;
    } else {
      sparse_.erase(nid);
    }
  }

  bool isProtected(const ieco::DesignView& design, const ieco::TimingView& timing,
                   ieco::NetId nid);

  bool hasSingleDriver(const ieco::DesignView& design, const ieco::TimingView& timing,
                       ieco::NetId nid);

 private:
  // Bit 0: cached, bit 1: protected, bit 2: exact single driver (drv_cnt == 1).
  uint8_t eval(const ieco::DesignView& design, const ieco::TimingView& timing, ieco::NetId nid);

  std::vector<uint8_t> flat_;
  std::unordered_map<ieco::NetId, uint8_t> sparse_;
};

/// Returns true iff `rpn` is non-empty and every alive non-supply signal `PinDir::kInput` pin on
/// `inst` is referenced as a `kPort` operand in `rpn` (and no `PinDir::kInout` pin is present).
/// Prevents silently dropping auxiliary control/enable/scan input pins during AIG extraction.
bool allConnectedInputsCoveredByRpn(const ieco::DesignView& design,
                                    ieco::InstId inst,
                                    std::span<const ieco::LogicTermToken> rpn);

/// Returns true iff an external combinational path (traversing ALL excluded combinational
/// gates including FIXED/protected/dontTouch, stopping only at sequential/clock/IO boundaries)
/// runs from any net in `po_nets` back into any net in `pi_nets` (non-convex boundary -> cycle risk).
bool hasExternalCombinationalReentry(const ieco::DesignView& design,
                                     const ieco::TimingView& timing,
                                     const std::unordered_set<ieco::InstId>& region,
                                     std::span<const ieco::NetId> pi_nets,
                                     std::span<const ieco::NetId> po_nets);

/// Build a canonical fixed-width BoundaryManifest (`pi_000000`, `po_000000`, ...) immune to
/// ABC `Abc_NtkCompareSignals` lexical `strcmp()` reordering.
BoundaryManifest buildBoundaryManifest(const ExtractedCone& cone);

/// Expand a combinational cone backward from `seed_insts` (skipping sequential,
/// fixed, dontTouch, clock-gating, or multi-output instances).
ExtractedCone collectCombinationalCone(const ieco::DesignView& design,
                                       const ieco::TimingView& timing,
                                       std::span<const ieco::InstId> seed_insts,
                                       const ConeExtractOptions& opts = {});

/// Attach `cone.pi_arrival_ps` (and optional PO required times `po_ref_target_ps - po_downstream_ps`)
/// to an ABC network's native `pManTime` (and optionally update CI `Level` and `AndGateDelay`
/// for arrival+required-aware `balance`/`if`/`map`). Caller MUST hold abcGlobalMutex().
void applyConePiArrivalsToAbcNtkLocked(abc::Abc_Ntk_t* ntk,
                                       const ExtractedCone& cone,
                                       float and_gate_delay_ps = 0.0f,
                                       bool update_ci_levels = true,
                                       float po_ref_target_ps = 0.0f);

/// Build a fresh strashed ABC AIG network (`ABC_NTK_STRASH`) representing the exact
/// Boolean function of `cone` (with STA per-PI arrival times attached when available).
/// Caller owns the returned pointer (free with Abc_NtkDelete) and MUST hold abcGlobalMutex().
abc::Abc_Ntk_t* extractConeToAbcAigLocked(const ieco::DesignView& design,
                                          const ieco::TimingView& timing,
                                          const ExtractedCone& cone);

/// Delete an Abc_Ntk_t* owned by the caller without requiring ABC headers.
/// Caller MUST hold abcGlobalMutex().
void deleteAbcNtkLocked(abc::Abc_Ntk_t* ntk);

}  // namespace ecc_placeopt::abc_bridge
