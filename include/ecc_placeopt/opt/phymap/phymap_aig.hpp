// SPDX-License-Identifier: Apache-2.0
// Standalone Physically-Located 2-Input AIG & Priority K=4 Cut Enumerator
// for PhyMap-NLDM. Zero external graph dependencies.
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/opt/phymap/phymap_library.hpp"
#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::phymap {

/// AIG literal: (node_id << 1) | compl_bit. Lit 0 = CONST0, Lit 1 = CONST1.
using AigLit = uint32_t;

inline constexpr AigLit kLitConst0 = 0u;
inline constexpr AigLit kLitConst1 = 1u;

inline constexpr AigLit makeLit(uint32_t node_id, bool compl_bit = false) {
  return (node_id << 1) | (compl_bit ? 1u : 0u);
}
inline constexpr uint32_t litNode(AigLit lit) { return lit >> 1; }
inline constexpr bool litCompl(AigLit lit) { return (lit & 1u) != 0u; }
inline constexpr AigLit litNot(AigLit lit) { return lit ^ 1u; }
inline constexpr bool litIsConst(AigLit lit) { return (lit >> 1) == 0u; }

struct AigNode {
  AigLit fanin0 = 0;  // 0 for CONST0 and PIs
  AigLit fanin1 = 0;
  float x_um = 0.0f;
  float y_um = 0.0f;
  uint32_t level = 0;
  uint32_t fanout_count = 0;
  uint32_t coord_weight = 1;  // Number of merged source gates contributing to (x_um, y_um)
  bool is_pi = false;
};

struct AigPiInfo {
  uint32_t node_id = 0;
  ieco::NetId net_id = ieco::kInvalidId;
  float x_um = 0.0f;
  float y_um = 0.0f;
  DelaySlewRF arrival{};  // Real OpenSTA arrival & slew at PI (ps)
  // Upstream PI driver load feedback (0/false in synthetic tests -> preserves exact baseline).
  float drv_res_kohm = 0.0f;      // Upstream PI driver output resistance (kOhm = ps/fF)
  float orig_cone_cap_ff = 0.0f;  // Original cone input pin load on this PI net (fF)
  float ext_cap_ff = 0.0f;        // External non-cone pin + wire cap on this PI net (fF)
  float max_cap_ff = 0.0f;        // PI driver max_cap limit (fF), 0 if unconstrained
  bool has_side_branch = false;   // True if PI net drives external sinks outside the cone
};

struct AigPoInfo {
  AigLit lit = kLitConst0;
  ieco::NetId net_id = ieco::kInvalidId;
  float sink_x_um = 0.0f;
  float sink_y_um = 0.0f;
  float req_r_ps = 0.0f;
  float req_f_ps = 0.0f;
  float ext_cap_ff = 2.0f;
  // Live extracted PO wire cap (3D CapTable / GR / Steiner netTotalCap minus receiver pin caps)
  // and original net HPWL (um) so PhyMap scales real wire load accurately during mapping.
  float live_wire_cap_ff = 0.0f;
  float orig_hpwl_um = 0.0f;
  bool has_req = false;
  // Live cones retain the individual external sinks. Manual POs use the fields above.
  struct Sink {
    float x_um, y_um, cap_ff;
    float req_r_ps, req_f_ps;  // +infinity denotes an unconstrained transition.
  };
  std::vector<Sink> sinks;

  template <class Fn>
  void forEachSink(Fn&& fn) const {
    if (!sinks.empty()) {
      for (const auto& sink : sinks) fn(sink);
    } else {
      const float inf = std::numeric_limits<float>::infinity();
      fn(Sink{sink_x_um, sink_y_um, ext_cap_ff, has_req ? req_r_ps : inf,
              has_req ? req_f_ps : inf});
    }
  }
};

/// Standalone strashed 2-input AIG with physical coordinates and STA boundaries.
struct PhyAig {
  std::vector<AigNode>
      nodes;  // node 0 is CONST0; nodes 1..num_pis are PIs; then ANDs in topo order
  std::vector<AigPiInfo> pis;
  std::vector<AigPoInfo> pos;
  std::unordered_map<uint64_t, uint32_t> strash_table;

  // Core bounding box in microns for coordinate clamping.
  float core_xmin_um = 0.0f;
  float core_ymin_um = 0.0f;
  float core_xmax_um = 1e6f;
  float core_ymax_um = 1e6f;
  float centroid_x_um = 0.0f;
  float centroid_y_um = 0.0f;

  PhyAig();

  uint32_t numNodes() const { return static_cast<uint32_t>(nodes.size()); }
  uint32_t numPis() const { return static_cast<uint32_t>(pis.size()); }
  uint32_t numPos() const { return static_cast<uint32_t>(pos.size()); }
  bool isAnd(uint32_t id) const { return id > 0 && id < nodes.size() && !nodes[id].is_pi; }

  /// Add a PI node with physical coordinates and boundary arrival/slew.
  AigLit addPi(float x_um, float y_um, DelaySlewRF arrival = {},
               ieco::NetId net_id = ieco::kInvalidId);

  /// Create or reuse a structurally hashed AND gate at physical coordinate (x_um, y_um).
  AigLit makeAnd(AigLit a, AigLit b, float x_um, float y_um);
  AigLit makeOr(AigLit a, AigLit b, float x_um, float y_um) {
    return litNot(makeAnd(litNot(a), litNot(b), x_um, y_um));
  }
  AigLit makeXor(AigLit a, AigLit b, float x_um, float y_um) {
    const AigLit ab = makeAnd(a, litNot(b), x_um, y_um);
    const AigLit ba = makeAnd(litNot(a), b, x_um, y_um);
    return makeOr(ab, ba, x_um, y_um);
  }

  /// Register a PO.
  uint32_t addPo(AigLit lit, float sink_x_um, float sink_y_um, float ext_cap_ff = 2.0f,
                 bool has_req = false, float req_r_ps = 0.0f, float req_f_ps = 0.0f,
                 ieco::NetId net_id = ieco::kInvalidId);

  /// Recompute node fanout counts from active PO-reachable subgraph.
  void recomputeFanouts();

  /// Clamp a coordinate to core bounding box.
  std::pair<float, float> clampToCore(float x_um, float y_um) const;
};

/// Build a physically-located PhyAig directly from ieco::DesignView + TimingView + ExtractedCone.
/// Automatically captures real PI (arr, slew, x, y) and PO (req, ext_cap, sink_x, sink_y).
bool buildPhyAigFromCone(const ieco::DesignView& design, const ieco::TimingView& timing,
                         const abc_bridge::ExtractedCone& cone, PhyAig& out_aig,
                         std::string* err_out = nullptr);

/// Build a physically-located PhyAig from an ABC/restructured `ieco::MappedCone` topology
/// while preserving exact live PI/PO physical coordinates, STA arrival/slew, PI drive resistance,
/// and per-sink PO required times from `cone`.
bool buildPhyAigFromMappedCone(const ieco::DesignView& design, const ieco::TimingView& timing,
                               const abc_bridge::ExtractedCone& cone,
                               const ieco::MappedCone& seed_mapped, PhyAig& out_aig,
                               std::string* err_out = nullptr);

/// Physical-arrival-aware associative AND-tree balancing.
/// Re-associates maximal single-fanout AND chains using a min-heap ordered by
/// (estimated arrival + wire delay to root), pushing late/distant signals closest to the root.
PhyAig balancePhyAigByArrival(const PhyAig& src, float and_delay_ps = 20.0f,
                              float wire_delay_ps_per_um = 0.15f);

/// Physical-arrival-aware late-input Shannon cofactoring (PhyMap MVP 3).
/// For timing-critical POs whose latest-arriving PI sits >= 2 AIG levels deep, constructs
/// exact Shannon cofactors f|_{v=1} and f|_{v=0} and emits ITE(v, f_1, f_0) when estimated
/// arrival strictly improves within a tight node-growth bound (100% functionally equivalent).
PhyAig restructurePhyAigLateCofactor(const PhyAig& src, float and_delay_ps = 20.0f,
                                     float wire_delay_ps_per_um = 0.15f);

/// One K<=4 cut of an AIG node, including exact truth table and virtual physical coordinate.
struct PhyCut {
  std::array<uint32_t, 4> leaves{0, 0, 0, 0};  // Strictly sorted ascending node IDs
  uint8_t size = 0;                            // 0..4 (0 = constant cut)
  uint16_t truth_table = 0;                    // Exact 4-var truth table over leaves[0..size-1]
  uint64_t signature = 0;                      // Bloom bitmask for fast subset pruning
  float x_um = 0.0f;                           // Virtual physical position of mapped gate
  float y_um = 0.0f;
  uint32_t max_leaf_level = 0;
  bool is_trivial = false;  // True iff leaves == {root_node}
};

struct CutEnumOptions {
  uint32_t max_k = 4;
  uint32_t max_cuts_per_node = 24;
  float root_coord_weight = 1.0f;  // Weight of original AIG node (x,y) vs cut leaves
};

/// Priority K<=4 cut sets for every node in a PhyAig.
struct PhyCutSet {
  std::vector<std::vector<PhyCut>> node_cuts;  // Indexed by node_id
};

/// Enumerate priority K<=4 cuts with exact truth tables and physical coordinates for `aig`.
PhyCutSet enumeratePhyCuts(const PhyAig& aig, const CutEnumOptions& opts = {});

}  // namespace ecc_placeopt::phymap
