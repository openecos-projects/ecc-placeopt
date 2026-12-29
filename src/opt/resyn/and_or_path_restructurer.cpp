// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/resyn/and_or_path_restructurer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "ecc_placeopt/opt/resyn/module_a_electrical.hpp"
#include "ecc_placeopt/opt/resyn/phase2_resyn.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"
#include "ecc_placeopt/legalizer/placement_checker.hpp"
#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::opt {
namespace {

using Clock = std::chrono::steady_clock;

// =============================================================================
// 1. Exact __uint128_t arithmetic for BonnLogic Eq. (6)/(7) undetermined DP
// =============================================================================

using u128 = unsigned __int128;

inline u128 pow2U128(int d) {
  if (d <= 0) return u128(1);
  if (d >= 120) return u128(1) << 120;
  return u128(1) << static_cast<unsigned>(d);
}

inline int ceilLog2U128(u128 w) {
  if (w <= u128(1)) return 0;
  const u128 v = w - u128(1);
  const uint64_t hi = static_cast<uint64_t>(v >> 64);
  if (hi != 0) {
    return 64 + (63 - __builtin_clzll(hi)) + 1;
  }
  const uint64_t lo = static_cast<uint64_t>(v);
  return (63 - __builtin_clzll(lo)) + 1;
}

inline BonnLogicOp flipOp(BonnLogicOp op) {
  if (op == BonnLogicOp::kAnd) return BonnLogicOp::kOr;
  if (op == BonnLogicOp::kOr) return BonnLogicOp::kAnd;
  return BonnLogicOp::kLeaf;
}

// =============================================================================
// 2. BonnLogic Eq. (6) & Eq. (7) DP internal state and reconstruction
// =============================================================================

enum class DpSplitKind : uint8_t {
  kLeaf = 0,
  kBaseAnd = 1,
  kSplit6Or = 2,
  kSplit7And = 3,
};

struct DpEntry {
  BonnLogicOp root_op = BonnLogicOp::kLeaf;
  u128 weight = 1;
  int delay = 0;
  uint32_t size_bin = 0;
  DpSplitKind split_kind = DpSplitKind::kLeaf;
  uint8_t i = 0;
  uint8_t j = 0;
  uint8_t k = 0;
  uint8_t lambda = 0;
  int left_state = -1;
  uint8_t left_front = 0;  // 0 = and_front (or leaf), 1 = or_front
  uint16_t left_idx = 0;
  int right_state = -1;
  uint8_t right_front = 0;
  uint16_t right_idx = 0;
};

struct DpStateTable {
  uint8_t i = 0;
  uint8_t j = 0;
  uint8_t k = 0;
  std::vector<DpEntry> and_front;  // holds kLeaf (when l==1) or kAnd
  std::vector<DpEntry> or_front;   // holds kOr
};

u128 mergeContribution(const DpEntry& child, bool child_dual, BonnLogicOp parent_op) {
  if (child.root_op == BonnLogicOp::kLeaf) {
    return child.weight;
  }
  const BonnLogicOp eff = child_dual ? flipOp(child.root_op) : child.root_op;
  if (eff == parent_op) {
    return child.weight;  // flatten root predecessors
  }
  return pow2U128(child.delay);  // close child root via minimax Huffman
}

bool dpEntryKeyLess(const DpEntry& a, const DpEntry& b) {
  return std::tie(a.weight, a.size_bin, a.split_kind, a.lambda, a.left_state, a.left_front,
                  a.left_idx, a.right_state, a.right_front, a.right_idx) <
         std::tie(b.weight, b.size_bin, b.split_kind, b.lambda, b.left_state, b.left_front,
                  b.left_idx, b.right_state, b.right_front, b.right_idx);
}

void pruneExactPareto(std::vector<DpEntry>& cands, uint32_t max_k) {
  if (cands.empty()) return;
  std::sort(cands.begin(), cands.end(), dpEntryKeyLess);
  std::vector<DpEntry> nd;
  nd.reserve(cands.size());
  uint32_t best_size_so_far = std::numeric_limits<uint32_t>::max();
  for (const auto& c : cands) {
    if (!nd.empty() && nd.back().weight == c.weight) {
      // Sorted by ascending (weight, size_bin), so subsequent same-weight entries are dominated.
      continue;
    }
    if (c.size_bin < best_size_so_far) {
      best_size_so_far = c.size_bin;
      nd.push_back(c);
    }
  }
  if (max_k > 0 && nd.size() > max_k) {
    // Always preserve index 0 (strictly minimum weight / delay) and last (smallest area),
    // plus evenly spaced intermediates.
    std::vector<DpEntry> kept;
    kept.reserve(max_k);
    kept.push_back(nd.front());
    if (max_k >= 2) {
      for (uint32_t t = 1; t + 1 < max_k; ++t) {
        const size_t idx =
            (static_cast<size_t>(t) * (nd.size() - 1)) / static_cast<size_t>(max_k - 1);
        if (idx > 0 && idx + 1 < nd.size() && kept.back().weight != nd[idx].weight) {
          kept.push_back(nd[idx]);
        }
      }
      kept.push_back(nd.back());
    }
    nd.swap(kept);
  }
  cands.swap(nd);
}

int foldMinimaxHuffmanNodes(std::vector<BonnTreeNode>& nodes,
                            const std::vector<int>& term_indices, BonnLogicOp op) {
  if (term_indices.empty()) return -1;
  if (term_indices.size() == 1) return term_indices.front();
  struct HeapItem {
    double arr;
    int idx;
    bool operator>(const HeapItem& o) const {
      if (arr != o.arr) return arr > o.arr;
      return idx > o.idx;
    }
  };
  std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
  for (int idx : term_indices) {
    pq.push({nodes[idx].est_arr_units, idx});
  }
  while (pq.size() > 1) {
    const auto a = pq.top();
    pq.pop();
    const auto b = pq.top();
    pq.pop();
    BonnTreeNode n;
    n.op = op;
    n.left = a.idx;
    n.right = b.idx;
    n.est_arr_units = std::max(a.arr, b.arr) + 1.0;
    const int nid = static_cast<int>(nodes.size());
    nodes.push_back(n);
    pq.push({n.est_arr_units, nid});
  }
  return pq.top().idx;
}

int materializeDpEntry(const std::vector<DpStateTable>& states, const DpEntry& entry,
                       bool apply_dual, const std::vector<double>& adj_arr,
                       std::vector<BonnTreeNode>& out_nodes);

void collectFlatTerms(const std::vector<DpStateTable>& states, const DpEntry& entry,
                      bool apply_dual, BonnLogicOp target_op, const std::vector<double>& adj_arr,
                      std::vector<BonnTreeNode>& out_nodes, std::vector<int>& out_terms) {
  if (entry.root_op == BonnLogicOp::kLeaf) {
    BonnTreeNode leaf;
    leaf.op = BonnLogicOp::kLeaf;
    leaf.leaf_index = static_cast<int>(entry.i);
    leaf.est_arr_units = adj_arr[entry.i];
    const int nid = static_cast<int>(out_nodes.size());
    out_nodes.push_back(leaf);
    out_terms.push_back(nid);
    return;
  }
  const BonnLogicOp eff_op = apply_dual ? flipOp(entry.root_op) : entry.root_op;
  if (eff_op != target_op) {
    const int sub = materializeDpEntry(states, entry, apply_dual, adj_arr, out_nodes);
    out_terms.push_back(sub);
    return;
  }
  if (entry.split_kind == DpSplitKind::kBaseAnd) {
    for (int p = entry.i; p <= entry.j; p += 2) {
      BonnTreeNode leaf;
      leaf.op = BonnLogicOp::kLeaf;
      leaf.leaf_index = p;
      leaf.est_arr_units = adj_arr[p];
      const int nid = static_cast<int>(out_nodes.size());
      out_nodes.push_back(leaf);
      out_terms.push_back(nid);
    }
    if (entry.k == entry.j + 1) {
      BonnTreeNode leaf;
      leaf.op = BonnLogicOp::kLeaf;
      leaf.leaf_index = static_cast<int>(entry.k);
      leaf.est_arr_units = adj_arr[entry.k];
      const int nid = static_cast<int>(out_nodes.size());
      out_nodes.push_back(leaf);
      out_terms.push_back(nid);
    }
    return;
  }
  const auto& ls = states[entry.left_state];
  const DpEntry& le = (entry.left_front == 0) ? ls.and_front[entry.left_idx]
                                              : ls.or_front[entry.left_idx];
  const auto& rs = states[entry.right_state];
  const DpEntry& re = (entry.right_front == 0) ? rs.and_front[entry.right_idx]
                                               : rs.or_front[entry.right_idx];
  collectFlatTerms(states, le, apply_dual, target_op, adj_arr, out_nodes, out_terms);
  const bool right_dual = (entry.split_kind == DpSplitKind::kSplit7And) ? !apply_dual : apply_dual;
  collectFlatTerms(states, re, right_dual, target_op, adj_arr, out_nodes, out_terms);
}

int materializeDpEntry(const std::vector<DpStateTable>& states, const DpEntry& entry,
                       bool apply_dual, const std::vector<double>& adj_arr,
                       std::vector<BonnTreeNode>& out_nodes) {
  if (entry.root_op == BonnLogicOp::kLeaf) {
    BonnTreeNode leaf;
    leaf.op = BonnLogicOp::kLeaf;
    leaf.leaf_index = static_cast<int>(entry.i);
    leaf.est_arr_units = adj_arr[entry.i];
    const int nid = static_cast<int>(out_nodes.size());
    out_nodes.push_back(leaf);
    return nid;
  }
  const BonnLogicOp eff_op = apply_dual ? flipOp(entry.root_op) : entry.root_op;
  std::vector<int> terms;
  collectFlatTerms(states, entry, apply_dual, eff_op, adj_arr, out_nodes, terms);
  return foldMinimaxHuffmanNodes(out_nodes, terms, eff_op);
}

// =============================================================================
// 3. Geometry & Electrical Utilities
// =============================================================================

double distManhattanUm(ieco::PointDbu a, ieco::PointDbu b, int dbu_per_um) {
  const double inv = 1.0 / std::max(1, dbu_per_um);
  return (std::abs(static_cast<double>(a.x) - static_cast<double>(b.x)) +
          std::abs(static_cast<double>(a.y) - static_cast<double>(b.y))) *
         inv;
}

double idealBufferedWireDelayPerUmSec(const analysis::TechDesignScale& scale) {
  const double row_um =
      static_cast<double>(std::max(1, scale.row_h_dbu)) / std::max(1, scale.dbu_per_micron);
  const double base_len_um = std::max(1.0, 20.0 * row_um);
  const double rw = (scale.r_wire_base > 0.0f) ? (static_cast<double>(scale.r_wire_base) / base_len_um)
                                               : 0.4;    // Ohm/um fallback
  const double cw = (scale.c_wire_base > 0.0f) ? (static_cast<double>(scale.c_wire_base) / base_len_um)
                                               : 2e-16;  // F/um fallback
  const double rb = (scale.r_typ > 0.0f) ? static_cast<double>(scale.r_typ) : 300.0;
  const double cb = (scale.c_buf_typ > 0.0f) ? static_cast<double>(scale.c_buf_typ)
                                             : std::max(1e-15, static_cast<double>(scale.c_typ));
  // Optimal buffered interconnect lower bound: R_buf*C_w + R_w*C_buf + sqrt(2*R_buf*C_buf*R_w*C_w)
  return rb * cw + rw * cb + std::sqrt(std::max(0.0, 2.0 * rb * cb * rw * cw));
}

double shortWireSlopeSecPerUm(const analysis::TechDesignScale& scale, double ref_len_um = 15.0) {
  const double row_um =
      static_cast<double>(std::max(1, scale.row_h_dbu)) / std::max(1, scale.dbu_per_micron);
  const double base_len_um = std::max(1.0, 20.0 * row_um);
  const double rw = (scale.r_wire_base > 0.0f) ? (static_cast<double>(scale.r_wire_base) / base_len_um)
                                               : 0.4;
  const double cw = (scale.c_wire_base > 0.0f) ? (static_cast<double>(scale.c_wire_base) / base_len_um)
                                               : 2e-16;
  const double rd = (scale.r_typ > 0.0f) ? static_cast<double>(scale.r_typ) : 300.0;
  const double cl = (scale.c_typ > 0.0f) ? static_cast<double>(scale.c_typ) : 2e-15;
  return rd * cw + rw * cl + 0.5 * rw * cw * std::max(1.0, ref_len_um);
}

struct ObstacleProjector {
  ieco::BoxDbu core;
  std::vector<ieco::BoxDbu> obstacles;
  static constexpr int32_t kGridN = 64;
  int64_t bin_w_ = 1;
  int64_t bin_h_ = 1;
  std::vector<std::vector<uint32_t>> grid_;
  std::vector<uint32_t> large_obstacles_;

  void build(const ieco::DesignView& design) {
    core = design.coreBox();
    if (!core.valid()) core = design.dieBox();
    obstacles.clear();
    grid_.clear();
    large_obstacles_.clear();
    const uint32_t ni = design.numInstSlots();
    for (ieco::InstId id = 0; id < ni; ++id) {
      if (!design.isInstAlive(id)) continue;
      const auto mid = design.instMaster(id);
      if (design.instStatus(id) == ieco::PlacementStatus::kFixed || design.isMasterBlock(mid)) {
        auto b = design.instBBox(id);
        const auto h = design.instHalo(id);
        b.xl -= h.left;
        b.yl -= h.bottom;
        b.xh += h.right;
        b.yh += h.top;
        if (b.valid()) obstacles.push_back(b);
      }
    }
    for (const auto& blk : design.placementBlockages()) {
      if (blk.valid()) obstacles.push_back(blk);
    }
    if (core.valid() && obstacles.size() > 32u) {
      bin_w_ = std::max<int64_t>(1, (static_cast<int64_t>(core.xh) - core.xl + kGridN - 1) / kGridN);
      bin_h_ = std::max<int64_t>(1, (static_cast<int64_t>(core.yh) - core.yl + kGridN - 1) / kGridN);
      grid_.resize(static_cast<size_t>(kGridN) * static_cast<size_t>(kGridN));
      for (uint32_t oi = 0; oi < static_cast<uint32_t>(obstacles.size()); ++oi) {
        const auto& ob = obstacles[oi];
        const int32_t bx0 = static_cast<int32_t>(
            std::clamp<int64_t>((static_cast<int64_t>(ob.xl) - core.xl) / bin_w_, 0, kGridN - 1));
        const int32_t bx1 = static_cast<int32_t>(
            std::clamp<int64_t>((static_cast<int64_t>(ob.xh) - core.xl) / bin_w_, 0, kGridN - 1));
        const int32_t by0 = static_cast<int32_t>(
            std::clamp<int64_t>((static_cast<int64_t>(ob.yl) - core.yl) / bin_h_, 0, kGridN - 1));
        const int32_t by1 = static_cast<int32_t>(
            std::clamp<int64_t>((static_cast<int64_t>(ob.yh) - core.yl) / bin_h_, 0, kGridN - 1));
        const int64_t span_bins = static_cast<int64_t>(bx1 - bx0 + 1) * static_cast<int64_t>(by1 - by0 + 1);
        if (span_bins > 16) {
          large_obstacles_.push_back(oi);
        } else {
          for (int32_t by = by0; by <= by1; ++by) {
            for (int32_t bx = bx0; bx <= bx1; ++bx) {
              grid_[static_cast<size_t>(by) * kGridN + static_cast<size_t>(bx)].push_back(oi);
            }
          }
        }
      }
    }
  }

  ieco::PointDbu project(ieco::PointDbu p, int32_t cell_w = 0, int32_t cell_h = 0) const {
    auto clampCore = [&](ieco::PointDbu q) {
      if (!core.valid()) return q;
      const int32_t max_x = std::max(core.xl, core.xh - std::max<int32_t>(0, cell_w));
      const int32_t max_y = std::max(core.yl, core.yh - std::max<int32_t>(0, cell_h));
      q.x = std::clamp(q.x, core.xl, max_x);
      q.y = std::clamp(q.y, core.yl, max_y);
      return q;
    };
    auto applyObstacle = [&](const ieco::BoxDbu& ob, bool& moved) {
      const int32_t pxh = p.x + std::max<int32_t>(1, cell_w);
      const int32_t pyh = p.y + std::max<int32_t>(1, cell_h);
      if (pxh > ob.xl && p.x < ob.xh && pyh > ob.yl && p.y < ob.yh) {
        const std::array<ieco::PointDbu, 4> cands = {{
            clampCore({ob.xl - cell_w, p.y}),
            clampCore({ob.xh, p.y}),
            clampCore({p.x, ob.yl - cell_h}),
            clampCore({p.x, ob.yh}),
        }};
        int64_t best_d = std::numeric_limits<int64_t>::max();
        ieco::PointDbu best_p = p;
        for (const auto& c : cands) {
          const int64_t d = std::abs(int64_t(c.x) - p.x) + std::abs(int64_t(c.y) - p.y);
          if (d < best_d) {
            best_d = d;
            best_p = c;
          }
        }
        if (best_p != p) {
          p = best_p;
          moved = true;
        }
      }
    };
    p = clampCore(p);
    std::vector<uint32_t> cand_obs;
    for (int pass = 0; pass < 3; ++pass) {
      bool moved = false;
      if (grid_.empty()) {
        for (const auto& ob : obstacles) applyObstacle(ob, moved);
      } else {
        cand_obs.clear();
        for (uint32_t oi : large_obstacles_) cand_obs.push_back(oi);
        const int32_t pxh = p.x + std::max<int32_t>(1, cell_w);
        const int32_t pyh = p.y + std::max<int32_t>(1, cell_h);
        const int32_t bx0 = static_cast<int32_t>(
            std::clamp<int64_t>((static_cast<int64_t>(p.x) - core.xl) / bin_w_, 0, kGridN - 1));
        const int32_t bx1 = static_cast<int32_t>(
            std::clamp<int64_t>((static_cast<int64_t>(pxh) - core.xl) / bin_w_, 0, kGridN - 1));
        const int32_t by0 = static_cast<int32_t>(
            std::clamp<int64_t>((static_cast<int64_t>(p.y) - core.yl) / bin_h_, 0, kGridN - 1));
        const int32_t by1 = static_cast<int32_t>(
            std::clamp<int64_t>((static_cast<int64_t>(pyh) - core.yl) / bin_h_, 0, kGridN - 1));
        for (int32_t by = by0; by <= by1; ++by) {
          for (int32_t bx = bx0; bx <= bx1; ++bx) {
            const auto& cell = grid_[static_cast<size_t>(by) * kGridN + static_cast<size_t>(bx)];
            cand_obs.insert(cand_obs.end(), cell.begin(), cell.end());
          }
        }
        std::sort(cand_obs.begin(), cand_obs.end());
        cand_obs.erase(std::unique(cand_obs.begin(), cand_obs.end()), cand_obs.end());
        for (uint32_t oi : cand_obs) applyObstacle(obstacles[oi], moved);
      }
      if (!moved) break;
    }
    return clampCore(p);
  }
};

ieco::PointDbu componentMedian(const std::vector<ieco::PointDbu>& pts) {
  if (pts.empty()) return {0, 0};
  std::vector<int32_t> xs, ys;
  xs.reserve(pts.size());
  ys.reserve(pts.size());
  for (const auto& p : pts) {
    xs.push_back(p.x);
    ys.push_back(p.y);
  }
  const size_t mid = xs.size() / 2;
  std::nth_element(xs.begin(), xs.begin() + mid, xs.end());
  std::nth_element(ys.begin(), ys.begin() + mid, ys.end());
  return {xs[mid], ys[mid]};
}

ieco::PointDbu netDriverLocation(const ieco::DesignView& design, ieco::NetId net) {
  const ieco::PinId drv = design.netDriverPin(net);
  if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
    return design.pinLocation(drv);
  }
  for (ieco::PinId p : design.netPins(net)) {
    if (design.isPinAlive(p)) return design.pinLocation(p);
  }
  return {0, 0};
}

// =============================================================================
// 4. RPN Expression DAG, Dual-Key De Morgan Normalizer, & Alternating Extractor
// =============================================================================

enum class ExprKind : uint8_t {
  kConst0 = 0,
  kConst1 = 1,
  kNetLeaf = 2,
  kNot = 3,
  kAnd = 4,
  kOr = 5,
};

struct RawExprNode {
  ExprKind kind = ExprKind::kConst0;
  ieco::NetId net = ieco::kInvalidId;
  int left = -1;
  int right = -1;
  bool on_spine = false;
};

struct NormNode {
  ExprKind kind = ExprKind::kConst0;  // only kConst0, kConst1, kNetLeaf, kAnd, kOr
  ieco::NetId net = ieco::kInvalidId;
  bool inverted = false;  // valid for kNetLeaf
  int left = -1;
  int right = -1;
  bool on_spine = false;
};

struct SideAst {
  std::vector<NormNode> nodes;
  int root = -1;
  std::vector<ieco::NetId> raw_support;
  double arr_rise_s = 0.0;
  double arr_fall_s = 0.0;
  double slew_rise_s = 0.0;
  double slew_fall_s = 0.0;
  double adj_arr_units = 0.0;
  ieco::PointDbu rep_loc{0, 0};
};

// Check truth table of a 3-input gate for MUX2 / MUXI2:
// returns true if master is (s & d1) | (!s & d0) or its complement.
bool detectMux2Pins(const MasterCandidateInfo& info, std::string& out_s, std::string& out_d1,
                    std::string& out_d0, bool& out_inverted) {
  if (!info.has_truth_table || info.num_inputs != 3 || info.sorted_input_terms.size() != 3) {
    return false;
  }
  auto varMask3 = [](int idx) -> uint64_t {
    uint64_t m = 0;
    for (int k = 0; k < 8; ++k) {
      if ((k >> idx) & 1) m |= (uint64_t(1) << k);
    }
    return m;
  };
  const uint64_t tt = info.truth_table & 0xFFULL;
  for (int s = 0; s < 3; ++s) {
    const uint64_t vs = varMask3(s);
    for (int d1 = 0; d1 < 3; ++d1) {
      if (d1 == s) continue;
      const int d0 = 3 - s - d1;
      const uint64_t f = (vs & varMask3(d1)) | ((~vs & 0xFFULL) & varMask3(d0));
      if (tt == f) {
        out_s = info.sorted_input_terms[s];
        out_d1 = info.sorted_input_terms[d1];
        out_d0 = info.sorted_input_terms[d0];
        out_inverted = false;
        return true;
      }
      if (tt == ((~f) & 0xFFULL)) {
        out_s = info.sorted_input_terms[s];
        out_d1 = info.sorted_input_terms[d1];
        out_d0 = info.sorted_input_terms[d0];
        out_inverted = true;
        return true;
      }
    }
  }
  return false;
}

bool isSingleOutputCombGate(const ieco::DesignView& design, const ieco::TimingView& timing,
                            ieco::InstId inst, ieco::PinId& out_pin, std::string& out_term,
                            abc_bridge::NetProtectionCache* prot_cache = nullptr) {
  if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) return false;
  if (design.isInstProtected(inst)) return false;
  if (design.instStatus(inst) == ieco::PlacementStatus::kFixed) return false;
  const ieco::MasterId mid = design.instMaster(inst);
  if (mid == ieco::kInvalidId || !design.isMasterCore(mid)) return false;
  if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
      timing.isMasterThreeState(mid)) {
    return false;
  }
  if (abc_bridge::isProtectedHfnRepeater(design, timing, inst, /*protect_inv=*/true,
                                         /*protect_buf=*/true)) {
    return false;
  }
  auto isNetProt = [&](ieco::NetId nid) {
    return prot_cache ? prot_cache->isProtected(design, timing, nid)
                      : abc_bridge::isProtectedOrClockOrTristateNet(design, timing, nid);
  };
  out_pin = ieco::kInvalidId;
  int out_cnt = 0;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    if (timing.isClockPin(p)) return false;
    const auto dir = design.pinDir(p);
    if (dir == ieco::PinDir::kInout) return false;
    if (dir == ieco::PinDir::kOutput) {
      out_pin = p;
      ++out_cnt;
    } else if (dir == ieco::PinDir::kInput) {
      const ieco::NetId inet = design.pinNet(p);
      if (isNetProt(inet)) {
        return false;
      }
    }
  }
  if (out_cnt != 1 || out_pin == ieco::kInvalidId) return false;
  const ieco::NetId onet = design.pinNet(out_pin);
  if (isNetProt(onet)) {
    return false;
  }
  const bool single_drv = prot_cache ? prot_cache->hasSingleDriver(design, timing, onet)
                                     : (abc_bridge::countNetDrivers(design, onet) == 1u);
  if (!single_drv) return false;
  out_term = design.pinTermName(out_pin);
  if (out_term.empty()) return false;
  const auto rpn = timing.masterOutputFunction(mid, out_term);
  return rpn.empty() || abc_bridge::allConnectedInputsCoveredByRpn(design, inst, rpn);
}

// Generalized single-output driver check for Path-B receiver
// partitioning & duplication — includes frozen HFN/clone repeaters (`midhfn`, `eco_clone`,
// `iso_buf`) flagged via `out_is_hfn_repeater` so they can shed dispersed/non-critical loads
// while staying protected from Path-A Boolean replacement!
bool isSingleOutputCombOrRepeaterDriver(const ieco::DesignView& design,
                                        const ieco::TimingView& timing, ieco::InstId inst,
                                        ieco::PinId& out_pin, std::string& out_term,
                                        bool& out_is_hfn_repeater,
                                        abc_bridge::NetProtectionCache* prot_cache = nullptr) {
  out_is_hfn_repeater = false;
  if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) return false;
  if (design.isInstProtected(inst)) return false;
  if (design.instStatus(inst) == ieco::PlacementStatus::kFixed) return false;
  const ieco::MasterId mid = design.instMaster(inst);
  if (mid == ieco::kInvalidId || !design.isMasterCore(mid)) return false;
  if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
      timing.isMasterThreeState(mid)) {
    return false;
  }
  out_is_hfn_repeater = abc_bridge::isProtectedHfnRepeater(design, timing, inst,
                                                           /*protect_inv=*/true,
                                                           /*protect_buf=*/true);
  auto isNetProt = [&](ieco::NetId nid) {
    return prot_cache ? prot_cache->isProtected(design, timing, nid)
                      : abc_bridge::isProtectedOrClockOrTristateNet(design, timing, nid);
  };
  out_pin = ieco::kInvalidId;
  int out_cnt = 0;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    if (timing.isClockPin(p)) return false;
    const auto dir = design.pinDir(p);
    if (dir == ieco::PinDir::kInout) return false;
    if (dir == ieco::PinDir::kOutput) {
      out_pin = p;
      ++out_cnt;
    } else if (dir == ieco::PinDir::kInput) {
      const ieco::NetId inet = design.pinNet(p);
      if (isNetProt(inet)) {
        return false;
      }
    }
  }
  if (out_cnt != 1 || out_pin == ieco::kInvalidId) return false;
  const ieco::NetId onet = design.pinNet(out_pin);
  if (isNetProt(onet)) {
    return false;
  }
  const bool single_drv = prot_cache ? prot_cache->hasSingleDriver(design, timing, onet)
                                     : (abc_bridge::countNetDrivers(design, onet) == 1u);
  if (!single_drv) return false;
  out_term = design.pinTermName(out_pin);
  if (out_term.empty()) return false;
  const auto rpn = timing.masterOutputFunction(mid, out_term);
  return rpn.empty() || abc_bridge::allConnectedInputsCoveredByRpn(design, inst, rpn);
}

// Normalize each input to positive unate. A monotone read-once AND/OR tree
// splits into disjoint supports. Setting the opposite side to the operator's
// identity recovers each child, which we verify on all rows before recursing.
bool canonicalizeReadOnceUnateRpn(const MasterCandidateInfo& info,
                                  std::vector<ieco::LogicTermToken>& out_rpn) {
  using Op = ieco::LogicTermToken::Op;
  const unsigned n = info.num_inputs;
  if (!info.has_truth_table || n == 0 || n > 6 || info.sorted_input_terms.size() != n) return false;
  const unsigned rows = 1u << n;
  const uint64_t full = ~uint64_t{0} >> (64u - rows);
  const uint64_t tt = info.truth_table & full;
  unsigned inv = 0;
  for (unsigned i = 0; i < n; ++i) {
    const unsigned bit = 1u << i;
    bool pos = false, neg = false;
    for (unsigned m = 0; m < rows; ++m) {
      if (m & bit) continue;
      const bool lo = (tt >> m) & 1;
      const bool hi = (tt >> (m | bit)) & 1;
      pos |= !lo && hi;
      neg |= lo && !hi;
    }
    if (pos == neg) return false;  // Non-unate or unused pin.
    if (neg) inv |= bit;
  }
  const bool inv_out = 2u * std::popcount(inv) > n;
  if (inv_out) inv ^= rows - 1;
  uint64_t normalized = 0;
  for (unsigned m = 0; m < rows; ++m) {
    if (bool((tt >> (m ^ inv)) & 1) != inv_out) normalized |= uint64_t{1} << m;
  }

  std::vector<ieco::LogicTermToken> tokens;
  auto factor = [&](auto&& self, uint64_t f, unsigned support) -> bool {
    if (std::has_single_bit(support)) {
      const unsigned i = std::countr_zero(support);
      for (unsigned m = 0; m < rows; ++m) {
        if (bool((f >> m) & 1) != bool(m & support)) return false;
      }
      tokens.push_back({Op::kPort, info.sorted_input_terms[i]});
      if (inv & support) tokens.push_back({Op::kNot, {}});
      return true;
    }
    // At most 31 unordered bipartitions at six inputs.
    for (unsigned a = (support - 1) & support; a; a = (a - 1) & support) {
      const unsigned b = support ^ a;
      if (a > b) continue;
      for (Op op : {Op::kAnd, Op::kOr}) {
        auto cofactor = [&](unsigned keep) {
          const unsigned tied = op == Op::kAnd ? (support ^ keep) : 0;
          uint64_t result = 0;
          for (unsigned m = 0; m < rows; ++m) {
            if ((f >> ((m & keep) | tied)) & 1) result |= uint64_t{1} << m;
          }
          return result;
        };
        const uint64_t left = cofactor(a), right = cofactor(b);
        if ((op == Op::kAnd ? (left & right) : (left | right)) != f) continue;
        const size_t start = tokens.size();
        if (self(self, left, a) && self(self, right, b)) {
          tokens.push_back({op, {}});
          return true;
        }
        tokens.resize(start);
      }
    }
    return false;
  };
  if (!factor(factor, normalized, rows - 1)) return false;
  if (inv_out) tokens.push_back({Op::kNot, {}});
  out_rpn = std::move(tokens);
  return true;
}

using CanonicalRpnCache = std::unordered_map<ieco::MasterId, std::vector<ieco::LogicTermToken>>;

// Check if gate is A1-eligible along critical input port `crit_in_term`.
// Returns true iff:
//   - Canonical truth-table factored RPN (or raw RPN) contains only Port/One/Zero/Not/And/Or
//     AND `crit_in_term` occurs ONCE (handles repeated-variable AOI21/AOI22 safely!), OR
//   - Gate is MUX2/MUXI2 AND `crit_in_term` is data pin d1 or d0 (NOT select pin s!).
bool isGateA1Eligible(const ieco::DesignView& design, const ieco::TimingView& timing,
                      const CellCandidates& candidates, ieco::InstId inst,
                      const std::string& crit_in_term, const std::string& out_term,
                      std::vector<ieco::LogicTermToken>& out_rpn, bool& is_mux_expand,
                      std::string& mux_s, std::string& mux_d1, std::string& mux_d0,
                      bool& mux_inv, CanonicalRpnCache& canonical) {
  is_mux_expand = false;
  const ieco::MasterId mid = design.instMaster(inst);

  // First check MUX2/MUXI2 explicitly via formal truth table:
  // If MUX2 and crit_in_term == select -> REJECT (goes to Engine A2!).
  // If MUX2 and crit_in_term is d1/d0 -> allow explicit (s & d1) | (!s & d0) expansion!
  if (const auto* minfo = candidates.info(mid)) {
    if (detectMux2Pins(*minfo, mux_s, mux_d1, mux_d0, mux_inv)) {
      if (crit_in_term == mux_s) return false;
      if (crit_in_term == mux_d1 || crit_in_term == mux_d0) {
        is_mux_expand = true;
        return true;
      }
      return false;
    }
    // Truth-table canonicalization FIRST so AOI21/AOI22 with repeated variables succeed!
    auto [it, inserted] = canonical.try_emplace(mid);
    if (inserted) canonicalizeReadOnceUnateRpn(*minfo, it->second);
    const auto& canon_rpn = it->second;
    if (!canon_rpn.empty()) {
      int crit_occ = 0;
      for (const auto& tok : canon_rpn) {
        if (tok.op == ieco::LogicTermToken::Op::kPort && tok.port_name == crit_in_term) {
          ++crit_occ;
        }
      }
      if (crit_occ == 1) {
        out_rpn = canon_rpn;
        return true;
      }
    }
  }

  out_rpn = timing.masterOutputFunction(mid, out_term);
  if (out_rpn.empty()) return false;

  int crit_occurrences = 0;
  for (const auto& tok : out_rpn) {
    if (tok.op == ieco::LogicTermToken::Op::kXor || tok.op == ieco::LogicTermToken::Op::kNone) {
      return false;
    }
    if (tok.op == ieco::LogicTermToken::Op::kPort && tok.port_name == crit_in_term) {
      ++crit_occurrences;
    }
  }
  return crit_occurrences == 1;
}

// Memoized dual-key De Morgan normalizer: pushes all NOTs to kNetLeaf without ever mutating
// shared raw DAG nodes in place.
struct DualKeyNormalizer {
  const std::vector<RawExprNode>& raw;
  std::vector<NormNode> norm;
  std::unordered_map<uint64_t, int> memo;

  explicit DualKeyNormalizer(const std::vector<RawExprNode>& r) : raw(r) {}

  int run(int raw_id, bool inv) {
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(raw_id)) << 1) |
                         (inv ? 1ULL : 0ULL);
    auto it = memo.find(key);
    if (it != memo.end()) return it->second;

    const auto& rn = raw[raw_id];
    int res = -1;
    switch (rn.kind) {
      case ExprKind::kConst0: {
        NormNode n;
        n.kind = inv ? ExprKind::kConst1 : ExprKind::kConst0;
        res = static_cast<int>(norm.size());
        norm.push_back(n);
        break;
      }
      case ExprKind::kConst1: {
        NormNode n;
        n.kind = inv ? ExprKind::kConst0 : ExprKind::kConst1;
        res = static_cast<int>(norm.size());
        norm.push_back(n);
        break;
      }
      case ExprKind::kNetLeaf: {
        NormNode n;
        n.kind = ExprKind::kNetLeaf;
        n.net = rn.net;
        n.inverted = inv;
        n.on_spine = rn.on_spine;
        res = static_cast<int>(norm.size());
        norm.push_back(n);
        break;
      }
      case ExprKind::kNot: {
        res = run(rn.left, !inv);
        break;
      }
      case ExprKind::kAnd:
      case ExprKind::kOr: {
        const int l = run(rn.left, inv);
        const int r = run(rn.right, inv);
        const ExprKind eff_op =
            ((rn.kind == ExprKind::kAnd) ^ inv) ? ExprKind::kAnd : ExprKind::kOr;
        // Constant folding
        if (eff_op == ExprKind::kAnd) {
          if (norm[l].kind == ExprKind::kConst0 || norm[r].kind == ExprKind::kConst0) {
            NormNode c;
            c.kind = ExprKind::kConst0;
            res = static_cast<int>(norm.size());
            norm.push_back(c);
            break;
          }
          if (norm[l].kind == ExprKind::kConst1) {
            res = r;
            break;
          }
          if (norm[r].kind == ExprKind::kConst1) {
            res = l;
            break;
          }
        } else {
          if (norm[l].kind == ExprKind::kConst1 || norm[r].kind == ExprKind::kConst1) {
            NormNode c;
            c.kind = ExprKind::kConst1;
            res = static_cast<int>(norm.size());
            norm.push_back(c);
            break;
          }
          if (norm[l].kind == ExprKind::kConst0) {
            res = r;
            break;
          }
          if (norm[r].kind == ExprKind::kConst0) {
            res = l;
            break;
          }
        }
        NormNode n;
        n.kind = eff_op;
        n.left = l;
        n.right = r;
        n.on_spine = rn.on_spine || norm[l].on_spine || norm[r].on_spine;
        res = static_cast<int>(norm.size());
        norm.push_back(n);
        break;
      }
    }
    memo[key] = res;
    return res;
  }
};

// Clone a normalized sub-DAG into a standalone SideAst and compute its timing & support.
int cloneNormSubtree(const std::vector<NormNode>& src, int id, std::vector<NormNode>& dst,
                     std::unordered_set<ieco::NetId>& support) {
  const auto& n = src[id];
  NormNode copy = n;
  copy.on_spine = false;
  if (n.kind == ExprKind::kNetLeaf) {
    support.insert(n.net);
    const int nid = static_cast<int>(dst.size());
    dst.push_back(copy);
    return nid;
  }
  if (n.kind == ExprKind::kAnd || n.kind == ExprKind::kOr) {
    copy.left = cloneNormSubtree(src, n.left, dst, support);
    copy.right = cloneNormSubtree(src, n.right, dst, support);
  }
  const int nid = static_cast<int>(dst.size());
  dst.push_back(copy);
  return nid;
}

void measureSideAstTiming(const ieco::DesignView& design, const ieco::TimingView& timing,
                          const analysis::TechDesignScale& scale, ieco::PointDbu target_out_loc,
                          double s_short_s_per_um, double d_gate_s, SideAst& side) {
  const int dbu_per_um = std::max(1, design.dbuPerMicron());
  const double default_slew = std::max(5e-12, static_cast<double>(scale.slew_typ));
  std::vector<ieco::PointDbu> leaf_locs;

  auto evalRec = [&](auto& self, int nid) -> std::tuple<double, double, double, double, double> {
    const auto& n = side.nodes[nid];
    if (n.kind == ExprKind::kConst0 || n.kind == ExprKind::kConst1) {
      return {0.0, 0.0, default_slew, default_slew, 0.0};
    }
    if (n.kind == ExprKind::kNetLeaf) {
      // Strictly measure arrival at the BOUNDARY DRIVER PIN (never sink pin -> no double-counted wire!).
      const ieco::PinId drv = design.netDriverPin(n.net);
      double ar = 0.0;
      double af = 0.0;
      double sr = default_slew;
      double sf = default_slew;
      if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
        const float r = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float f = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        const float tr = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float tf = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        if (std::isfinite(r) && r > -1e10f && r < 1e10f) ar = r;
        if (std::isfinite(f) && f > -1e10f && f < 1e10f) af = f;
        if (std::isfinite(tr) && tr > 0.0f && tr < 1e-6f) sr = tr;
        if (std::isfinite(tf) && tf > 0.0f && tf < 1e-6f) sf = tf;
      }
      if (n.inverted) {
        std::swap(ar, af);
        std::swap(sr, sf);
      }
      const auto loc = netDriverLocation(design, n.net);
      leaf_locs.push_back(loc);
      const double dist_um = distManhattanUm(loc, target_out_loc, dbu_per_um);
      const double a_raw = std::max(ar, af);
      const double inv_pen = n.inverted ? 0.5 : 0.0;
      const double adj_u = (a_raw + s_short_s_per_um * dist_um) / std::max(1e-12, d_gate_s) + inv_pen;
      return {ar, af, sr, sf, adj_u};
    }
    auto [lar, laf, lsr, lsf, ladj] = self(self, n.left);
    auto [rar, raf, rsr, rsf, radj] = self(self, n.right);
    return {std::max(lar, rar) + d_gate_s, std::max(laf, raf) + d_gate_s,
            std::max(lsr, rsr), std::max(lsf, rsf), std::max(ladj, radj) + 1.0};
  };

  auto [ar, af, sr, sf, adj_u] = evalRec(evalRec, side.root);
  side.arr_rise_s = ar;
  side.arr_fall_s = af;
  side.slew_rise_s = sr;
  side.slew_fall_s = sf;
  side.adj_arr_units = adj_u;
  side.rep_loc = leaf_locs.empty() ? target_out_loc : componentMedian(leaf_locs);
}

SideAst foldSidesWithMinimaxHuffman(std::vector<SideAst> sides, ExprKind op,
                                    const ieco::DesignView& design,
                                    const ieco::TimingView& timing,
                                    const analysis::TechDesignScale& scale,
                                    ieco::PointDbu target_out_loc, double s_short_s_per_um,
                                    double d_gate_s) {
  if (sides.size() == 1) return std::move(sides[0]);
  struct Item {
    double adj;
    size_t idx;
    bool operator>(const Item& o) const {
      if (adj != o.adj) return adj > o.adj;
      return idx > o.idx;
    }
  };
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
  for (size_t i = 0; i < sides.size(); ++i) {
    pq.push({sides[i].adj_arr_units, i});
  }
  while (pq.size() > 1) {
    const auto a = pq.top();
    pq.pop();
    const auto b = pq.top();
    pq.pop();
    SideAst merged;
    merged.nodes = sides[a.idx].nodes;
    const int lroot = sides[a.idx].root;
    const int offset = static_cast<int>(merged.nodes.size());
    for (auto n : sides[b.idx].nodes) {
      if (n.left >= 0) n.left += offset;
      if (n.right >= 0) n.right += offset;
      merged.nodes.push_back(n);
    }
    const int rroot = sides[b.idx].root + offset;
    NormNode top;
    top.kind = op;
    top.left = lroot;
    top.right = rroot;
    merged.root = static_cast<int>(merged.nodes.size());
    merged.nodes.push_back(top);
    std::unordered_set<ieco::NetId> sup(sides[a.idx].raw_support.begin(),
                                        sides[a.idx].raw_support.end());
    sup.insert(sides[b.idx].raw_support.begin(), sides[b.idx].raw_support.end());
    merged.raw_support.assign(sup.begin(), sup.end());
    measureSideAstTiming(design, timing, scale, target_out_loc, s_short_s_per_um, d_gate_s, merged);
    const size_t nid = sides.size();
    sides.push_back(std::move(merged));
    pq.push({sides[nid].adj_arr_units, nid});
  }
  return std::move(sides[pq.top().idx]);
}

// Expand a BonnTreeSolution whose leaves are SideAsts into a single flat binary NormNode AST.
int expandBonnTreeToNormAst(const BonnTreeSolution& sol, int sol_node,
                            const std::vector<SideAst>& leaf_sides,
                            std::vector<NormNode>& out_nodes) {
  const auto& bn = sol.nodes[sol_node];
  if (bn.op == BonnLogicOp::kLeaf) {
    const auto& side = leaf_sides[bn.leaf_index];
    const int offset = static_cast<int>(out_nodes.size());
    for (auto n : side.nodes) {
      if (n.left >= 0) n.left += offset;
      if (n.right >= 0) n.right += offset;
      out_nodes.push_back(n);
    }
    return side.root + offset;
  }
  const int l = expandBonnTreeToNormAst(sol, bn.left, leaf_sides, out_nodes);
  const int r = expandBonnTreeToNormAst(sol, bn.right, leaf_sides, out_nodes);
  NormNode nn;
  nn.kind = (bn.op == BonnLogicOp::kAnd) ? ExprKind::kAnd : ExprKind::kOr;
  nn.left = l;
  nn.right = r;
  const int nid = static_cast<int>(out_nodes.size());
  out_nodes.push_back(nn);
  return nid;
}

// =============================================================================
// 5. Native TimingView Dual-Polarity Load-Bucketed NLDM Tree Mapper
// =============================================================================

enum class PatternKind : uint8_t {
  kBuf = 0,
  kInv,
  kAnd2,
  kNand2,
  kOr2,
  kNor2,
  kAnd2B,   // (~p0) & p1   (captures BOTH NOR2B and AND2B purely by truth table!)
  kOr2B,    // (~p0) | p1   (captures BOTH NAND2B and OR2B purely by truth table!)
  kAnd3,
  kNand3,
  kOr3,
  kNor3,
  kAo21,    // (p0 & p1) | p2
  kAoi21,   // ~((p0 & p1) | p2)
  kOa21,    // (p0 | p1) & p2
  kOai21,   // ~((p0 | p1) & p2)
  kAo21B,   // (p0 & p1) | (~p2)
  kAoi21B,  // ~((p0 & p1) | (~p2))
  kOa21B,   // (p0 | p1) & (~p2)
  kOai21B,  // ~((p0 | p1) & (~p2))
  kAo22,    // (p0 & p1) | (p2 & p3)
  kAoi22,   // ~((p0 & p1) | (p2 & p3))
  kOa22,    // (p0 | p1) & (p2 | p3)
  kOai22,   // ~((p0 | p1) & (p2 | p3))
  kCount
};

struct MappedCellPattern {
  ieco::MasterId master = ieco::kInvalidId;
  PatternKind kind = PatternKind::kBuf;
  std::string out_term;
  std::vector<std::string> role_in_terms;  // exact canonical pin role order!
  std::vector<float> pin_cap_f;
  float max_cap_f = 0.0f;
  float max_slew_s = 0.0f;
  float drive_res_ohm = 0.0f;
  double area_dbu2 = 0.0;
  int32_t width_dbu = 0;
  int32_t height_dbu = 0;
  int vt_rank = 0;
};

struct TreeMapperLibrary {
  std::array<std::vector<MappedCellPattern>, static_cast<size_t>(PatternKind::kCount)> by_kind;

  void build(const ieco::DesignView& design, const ieco::TimingView& timing,
             const CellCandidates& candidates, uint32_t max_stack = 3u,
             double max_area_mult = 0.0) {
    for (auto& v : by_kind) v.clear();

    auto varMask = [](int idx, int n) -> uint64_t {
      uint64_t m = 0;
      const int bits = 1 << n;
      for (int k = 0; k < bits; ++k) {
        if ((k >> idx) & 1) m |= (uint64_t(1) << k);
      }
      return m;
    };

    const uint32_t nm = design.numMasters();
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid) || design.isDontUseMaster(mid)) continue;
      if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
          timing.isMasterThreeState(mid)) {
        continue;
      }
      const auto* ci = candidates.info(mid);
      if (!ci || ci->is_delay_cell || !ci->has_truth_table || ci->output_term.empty()) continue;
      if (ci->num_inputs < 1 || ci->num_inputs > 4) continue;
      if (ci->sorted_input_terms.size() != ci->num_inputs) continue;
      const uint32_t stack = timing.cmosSeriesStackDepth(mid);
      if (stack > max_stack) continue;

      const int n = ci->num_inputs;
      const uint64_t mask = (uint64_t(1) << (1u << n)) - 1ULL;
      const uint64_t tt = ci->truth_table & mask;

      PatternKind matched = PatternKind::kCount;
      std::vector<int> perm;
      if (n == 1) {
        const uint64_t v0 = varMask(0, 1);
        if (tt == v0) {
          matched = PatternKind::kBuf;
          perm = {0};
        } else if (tt == (~v0 & mask)) {
          matched = PatternKind::kInv;
          perm = {0};
        }
      } else if (n == 2) {
        const uint64_t v0 = varMask(0, 2);
        const uint64_t v1 = varMask(1, 2);
        const uint64_t nv0 = (~v0) & mask;
        const uint64_t nv1 = (~v1) & mask;
        if (tt == (v0 & v1)) {
          matched = PatternKind::kAnd2;
          perm = {0, 1};
        } else if (tt == (~(v0 & v1) & mask)) {
          matched = PatternKind::kNand2;
          perm = {0, 1};
        } else if (tt == (v0 | v1)) {
          matched = PatternKind::kOr2;
          perm = {0, 1};
        } else if (tt == (~(v0 | v1) & mask)) {
          matched = PatternKind::kNor2;
          perm = {0, 1};
        } else if (tt == (nv0 & v1)) {
          matched = PatternKind::kAnd2B;
          perm = {0, 1};
        } else if (tt == (v0 & nv1)) {
          matched = PatternKind::kAnd2B;
          perm = {1, 0};
        } else if (tt == (nv0 | v1)) {
          matched = PatternKind::kOr2B;
          perm = {0, 1};
        } else if (tt == (v0 | nv1)) {
          matched = PatternKind::kOr2B;
          perm = {1, 0};
        }
      } else if (n == 3) {
        const uint64_t v0 = varMask(0, 3);
        const uint64_t v1 = varMask(1, 3);
        const uint64_t v2 = varMask(2, 3);
        if (tt == (v0 & v1 & v2)) {
          matched = PatternKind::kAnd3;
          perm = {0, 1, 2};
        } else if (tt == (~(v0 & v1 & v2) & mask)) {
          matched = PatternKind::kNand3;
          perm = {0, 1, 2};
        } else if (tt == (v0 | v1 | v2)) {
          matched = PatternKind::kOr3;
          perm = {0, 1, 2};
        } else if (tt == (~(v0 | v1 | v2) & mask)) {
          matched = PatternKind::kNor3;
          perm = {0, 1, 2};
        } else {
          for (int s = 0; s < 3 && matched == PatternKind::kCount; ++s) {
            const int a = (s == 0) ? 1 : 0;
            const int b = 3 - s - a;
            const uint64_t va = varMask(a, 3);
            const uint64_t vb = varMask(b, 3);
            const uint64_t vs = varMask(s, 3);
            const uint64_t nvs = (~vs) & mask;
            const uint64_t ao = (va & vb) | vs;
            const uint64_t oa = (va | vb) & vs;
            const uint64_t ao_b = (va & vb) | nvs;
            const uint64_t oa_b = (va | vb) & nvs;
            if (tt == ao) {
              matched = PatternKind::kAo21;
              perm = {a, b, s};
            } else if (tt == (~ao & mask)) {
              matched = PatternKind::kAoi21;
              perm = {a, b, s};
            } else if (tt == oa) {
              matched = PatternKind::kOa21;
              perm = {a, b, s};
            } else if (tt == (~oa & mask)) {
              matched = PatternKind::kOai21;
              perm = {a, b, s};
            } else if (tt == ao_b) {
              matched = PatternKind::kAo21B;
              perm = {a, b, s};
            } else if (tt == (~ao_b & mask)) {
              matched = PatternKind::kAoi21B;
              perm = {a, b, s};
            } else if (tt == oa_b) {
              matched = PatternKind::kOa21B;
              perm = {a, b, s};
            } else if (tt == (~oa_b & mask)) {
              matched = PatternKind::kOai21B;
              perm = {a, b, s};
            }
          }
        }
      } else if (n == 4) {
        static constexpr int kPairs[3][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}};
        for (int p = 0; p < 3 && matched == PatternKind::kCount; ++p) {
          const int a = kPairs[p][0], b = kPairs[p][1], c = kPairs[p][2], d = kPairs[p][3];
          const uint64_t va = varMask(a, 4), vb = varMask(b, 4);
          const uint64_t vc = varMask(c, 4), vd = varMask(d, 4);
          const uint64_t ao22 = (va & vb) | (vc & vd);
          const uint64_t oa22 = (va | vb) & (vc | vd);
          if (tt == ao22) {
            matched = PatternKind::kAo22;
            perm = {a, b, c, d};
          } else if (tt == (~ao22 & mask)) {
            matched = PatternKind::kAoi22;
            perm = {a, b, c, d};
          } else if (tt == oa22) {
            matched = PatternKind::kOa22;
            perm = {a, b, c, d};
          } else if (tt == (~oa22 & mask)) {
            matched = PatternKind::kOai22;
            perm = {a, b, c, d};
          }
        }
      }
      if (matched == PatternKind::kCount) continue;

      // Verify dual-corner NLDM existence when timing has dual corner
      const auto probe = timing.predictCellArc(mid, ci->sorted_input_terms[perm[0]], ci->output_term,
                                               std::max(1e-15f, ci->input_cap_f * 2.0f), 20e-12f,
                                               ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      if (!probe.valid) continue;
      if (timing.hasDualCorner()) {
        const auto probe_e = timing.predictCellArc(
            mid, ci->sorted_input_terms[perm[0]], ci->output_term,
            std::max(1e-15f, ci->input_cap_f * 2.0f), 20e-12f, ieco::CornerMode::kEarly,
            ieco::RiseFall::kRise);
        if (!probe_e.valid) continue;
      }

      MappedCellPattern pat;
      pat.master = mid;
      pat.kind = matched;
      pat.out_term = ci->output_term;
      pat.max_cap_f = timing.masterMaxCap(mid, ci->output_term);
      pat.max_slew_s = timing.masterMaxSlew(mid, ci->output_term);
      pat.drive_res_ohm = ci->drive_res_ohm;
      pat.area_dbu2 = ci->area_dbu2;
      const auto sz = design.masterSize(mid);
      pat.width_dbu = sz.w;
      pat.height_dbu = sz.h;
      pat.vt_rank = ci->vt_rank;
      for (int idx : perm) {
        const std::string& tname = ci->sorted_input_terms[idx];
        pat.role_in_terms.push_back(tname);
        const float cr = timing.masterPinCap(mid, tname, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float cf = timing.masterPinCap(mid, tname, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        pat.pin_cap_f.push_back(std::max({1e-16f, cr, cf}));
      }
      by_kind[static_cast<size_t>(matched)].push_back(std::move(pat));
    }

    // Keep the FULL fastest-VT drive-strength ladder (up to 12 drives, e.g. X0P5..X16!)
    // so the NLDM tree mapper directly selects optimal drives without artificial 4-sample gaps.
    for (auto& vec : by_kind) {
      if (vec.empty()) continue;
      std::sort(vec.begin(), vec.end(), [](const MappedCellPattern& a, const MappedCellPattern& b) {
        if (a.vt_rank != b.vt_rank) return a.vt_rank > b.vt_rank;  // higher vt_rank = faster LVT first!
        if (a.area_dbu2 != b.area_dbu2) return a.area_dbu2 < b.area_dbu2;
        return a.drive_res_ohm < b.drive_res_ohm;
      });
      const int best_vt = vec.front().vt_rank;
      std::vector<MappedCellPattern> fast_vt;
      for (const auto& p : vec) {
        if (p.vt_rank == best_vt) fast_vt.push_back(p);
      }
      const auto& pool_vt = (fast_vt.size() >= 2) ? fast_vt : vec;
      std::vector<MappedCellPattern> capped;
      if (max_area_mult > 0.0 && !pool_vt.empty()) {
        const double cap_a = pool_vt.front().area_dbu2 * max_area_mult;
        for (const auto& p : pool_vt) {
          if (p.area_dbu2 <= cap_a + 1e-6 || capped.empty()) capped.push_back(p);
        }
      }
      const auto& pool = capped.empty() ? pool_vt : capped;
      if (pool.size() <= 16u) {
        vec = pool;
      } else {
        std::vector<MappedCellPattern> kept;
        kept.reserve(16);
        for (size_t k = 0; k < 16; ++k) {
          const size_t idx = (k * (pool.size() - 1)) / 15;
          if (kept.empty() || pool[idx].master != kept.back().master) kept.push_back(pool[idx]);
        }
        vec.swap(kept);
      }
    }
  }
};

struct MapDpState {
  bool valid = false;
  double arr_r = std::numeric_limits<double>::infinity();
  double arr_f = std::numeric_limits<double>::infinity();
  double slew_r = 20e-12;
  double slew_f = 20e-12;
  double area_dbu2 = 0.0;
  bool is_passthrough_leaf = false;
  bool is_inv_wrapper = false;
  const MappedCellPattern* pat = nullptr;
  std::vector<int> child_ast_ids;
  std::vector<int> child_pols;
  std::vector<int> child_load_buckets;

  double worstArr() const { return std::max(arr_r, arr_f); }
};

struct NativeMapOutput {
  bool ok = false;
  double est_root_arr_s = std::numeric_limits<double>::infinity();
  double total_area_dbu2 = 0.0;
  ieco::MappedCone mapped;
};

NativeMapOutput mapNormAstNativeNldm(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::TechDesignScale& scale, const TreeMapperLibrary& lib,
    const ObstacleProjector& proj, const std::vector<NormNode>& ast, int root_id,
    ieco::NetId output_net, ieco::PointDbu target_out_loc, float ext_out_cap_f,
    const std::string& name_prefix, double area_price_s_per_dbu2 = 0.0,
    const std::unordered_map<ieco::NetId, float>* orig_in_cap_by_net = nullptr) {
  NativeMapOutput out;
  if (root_id < 0 || root_id >= static_cast<int>(ast.size())) return out;
  const size_t N = ast.size();
  const int dbu_per_um = std::max(1, design.dbuPerMicron());
  const double row_um =
      static_cast<double>(std::max(1, scale.row_h_dbu)) / std::max(1, scale.dbu_per_micron);
  const double base_len_um = std::max(1.0, 20.0 * row_um);
  const double rw_ohm_um =
      (scale.r_wire_base > 0.0f) ? (static_cast<double>(scale.r_wire_base) / base_len_um) : 0.4;
  const double cw_f_um =
      (scale.c_wire_base > 0.0f) ? (static_cast<double>(scale.c_wire_base) / base_len_um) : 2e-16;
  const double c_typ = std::max(1e-15, static_cast<double>(scale.c_typ));
  const double default_slew = std::max(5e-12, static_cast<double>(scale.slew_typ));

  // 4 discrete load buckets (index 3 reserved for root external load when evaluating root)
  const std::array<float, 4> load_buckets = {{
      static_cast<float>(1.2 * c_typ),
      static_cast<float>(3.0 * c_typ),
      static_cast<float>(7.0 * c_typ),
      static_cast<float>(16.0 * c_typ),
  }};
  auto pickBucket = [&](float cap_f) -> int {
    for (int b = 0; b < 3; ++b) {
      if (cap_f <= load_buckets[b] * 1.15f) return b;
    }
    return 3;
  };

  // Compute ideal binary-tree median coordinates bottom-up and upstream driver resistance/cap
  // headroom on external leaf nets so uncapped X8..X16 leaf drives accurately price upstream
  // driver delay (R_drv_prev * Delta_C_in) and never blindly degrade weak upstream nets.
  std::vector<ieco::PointDbu> ast_loc(N, target_out_loc);
  std::vector<int> fanout_cnt(N, 0);
  std::vector<double> leaf_drv_r_ohm(N, 0.0);
  std::vector<double> leaf_orig_cap_f(N, 0.0);
  std::vector<double> leaf_cap_headroom_f(N, std::numeric_limits<double>::infinity());
  for (size_t i = 0; i < N; ++i) {
    if (ast[i].kind == ExprKind::kAnd || ast[i].kind == ExprKind::kOr) {
      if (ast[i].left >= 0) ++fanout_cnt[ast[i].left];
      if (ast[i].right >= 0) ++fanout_cnt[ast[i].right];
    }
  }
  for (size_t i = 0; i < N; ++i) {
    if (ast[i].kind == ExprKind::kNetLeaf) {
      ast_loc[i] = netDriverLocation(design, ast[i].net);
      if (orig_in_cap_by_net) {
        auto it = orig_in_cap_by_net->find(ast[i].net);
        if (it != orig_in_cap_by_net->end()) leaf_orig_cap_f[i] = std::max(0.0f, it->second);
      }
      const ieco::PinId drv = design.netDriverPin(ast[i].net);
      if (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv)) {
        const ieco::InstId di = design.pinInst(drv);
        if (di != ieco::kInvalidId && design.isInstAlive(di)) {
          const ieco::MasterId dmid = design.instMaster(di);
          const float dr = timing.masterDriveResistance(dmid, ieco::CornerMode::kLate);
          if (std::isfinite(dr) && dr > 0.0f) {
            leaf_drv_r_ohm[i] = static_cast<double>(dr);
          }
          const float dmc = timing.masterMaxCap(dmid, std::string(design.pinTermName(drv)));
          const float cur_nc = timing.netTotalCap(ast[i].net, ieco::CornerMode::kLate);
          if (std::isfinite(dmc) && dmc > 0.0f && std::isfinite(cur_nc)) {
            leaf_cap_headroom_f[i] = std::max(0.0, static_cast<double>(dmc * 0.95f - cur_nc));
          }
        }
      }
    } else if (ast[i].kind == ExprKind::kAnd || ast[i].kind == ExprKind::kOr) {
      const auto p = componentMedian({ast_loc[ast[i].left], ast_loc[ast[i].right], target_out_loc});
      ast_loc[i] = proj.project(p, scale.row_h_dbu, scale.row_h_dbu);
    }
  }

  // DP table: dp[node][pol][bucket]
  constexpr int kNB = 4;
  std::vector<std::array<std::array<MapDpState, kNB>, 2>> dp(N);

  auto evalGateCandidate = [&](int u_self_check, const MappedCellPattern& pat,
                               uint32_t inv_pin_mask, const std::vector<int>& c_ids,
                               const std::vector<int>& c_pols, ieco::PointDbu gate_loc,
                               float out_load_f, MapDpState& cand_out) -> bool {
    if (pat.max_cap_f > 0.0f && out_load_f > pat.max_cap_f * 1.05f) return false;
    double worst_r = -1e18;
    double worst_f = -1e18;
    double out_sr = default_slew;
    double out_sf = default_slew;
    double total_area = pat.area_dbu2;
    std::vector<int> c_buckets(c_ids.size(), 0);

    for (size_t k = 0; k < c_ids.size(); ++k) {
      const int cid = c_ids[k];
      const int cpol = c_pols[k];
      const double wire_um = distManhattanUm(ast_loc[cid], gate_loc, dbu_per_um);
      const float wire_c = static_cast<float>(cw_f_um * wire_um);
      const float wire_r = static_cast<float>(rw_ohm_um * wire_um);
      const float pin_c = pat.pin_cap_f[k];
      const int b = pickBucket(pin_c + wire_c);
      c_buckets[k] = b;
      const auto& cs = dp[cid][cpol][b];
      if (!cs.valid) return false;
      if (cid == u_self_check && cs.is_inv_wrapper) return false;
      total_area += cs.area_dbu2;

      double upstream_rc_s = 0.0;
      if (ast[cid].kind == ExprKind::kNetLeaf && cs.is_passthrough_leaf) {
        const double dcap = std::max(0.0, static_cast<double>(pin_c) - leaf_orig_cap_f[cid]);
        if (dcap > leaf_cap_headroom_f[cid]) return false;
        upstream_rc_s = dcap * leaf_drv_r_ohm[cid] * 1.15;
      }
      const double wire_elmore = wire_r * (0.5 * wire_c + pin_c);
      const double total_rc = wire_elmore + upstream_rc_s;
      const double in_ar = cs.arr_r + total_rc;
      const double in_af = cs.arr_f + total_rc;
      const double in_sr = std::sqrt(cs.slew_r * cs.slew_r + 2.2 * total_rc * 2.2 * total_rc);
      const double in_sf = std::sqrt(cs.slew_f * cs.slew_f + 2.2 * total_rc * 2.2 * total_rc);

      const bool inv_k = ((inv_pin_mask >> k) & 1u) != 0u;
      const double slew_for_out_r = inv_k ? in_sf : in_sr;
      const double slew_for_out_f = inv_k ? in_sr : in_sf;
      const double arr_for_out_r = inv_k ? in_af : in_ar;
      const double arr_for_out_f = inv_k ? in_ar : in_af;

      const auto arc_r = timing.predictCellArc(
          pat.master, pat.role_in_terms[k], pat.out_term, out_load_f,
          static_cast<float>(std::clamp(slew_for_out_r, 1e-12, 2e-9)), ieco::CornerMode::kLate,
          ieco::RiseFall::kRise);
      const auto arc_f = timing.predictCellArc(
          pat.master, pat.role_in_terms[k], pat.out_term, out_load_f,
          static_cast<float>(std::clamp(slew_for_out_f, 1e-12, 2e-9)), ieco::CornerMode::kLate,
          ieco::RiseFall::kFall);
      if (!arc_r.valid || !arc_f.valid) return false;

      const double ar = arr_for_out_r + static_cast<double>(arc_r.delay_s);
      const double af = arr_for_out_f + static_cast<double>(arc_f.delay_s);
      if (ar > worst_r) {
        worst_r = ar;
        out_sr = std::max(default_slew * 0.25, static_cast<double>(arc_r.slew_s));
      }
      if (af > worst_f) {
        worst_f = af;
        out_sf = std::max(default_slew * 0.25, static_cast<double>(arc_f.slew_s));
      }
    }

    cand_out.valid = true;
    cand_out.arr_r = worst_r;
    cand_out.arr_f = worst_f;
    cand_out.slew_r = out_sr;
    cand_out.slew_f = out_sf;
    cand_out.area_dbu2 = total_area;
    cand_out.is_passthrough_leaf = false;
    cand_out.is_inv_wrapper = false;
    cand_out.pat = &pat;
    cand_out.child_ast_ids = c_ids;
    cand_out.child_pols = c_pols;
    cand_out.child_load_buckets = std::move(c_buckets);
    return true;
  };

  auto tryRelax = [area_price_s_per_dbu2](MapDpState& dst, const MapDpState& cand) {
    if (!cand.valid) return;
    const double c_cost = cand.worstArr() + area_price_s_per_dbu2 * cand.area_dbu2;
    const double d_cost = dst.valid ? (dst.worstArr() + area_price_s_per_dbu2 * dst.area_dbu2)
                                    : std::numeric_limits<double>::infinity();
    if (!dst.valid || c_cost + 0.1e-12 < d_cost ||
        (std::abs(c_cost - d_cost) <= 0.1e-12 && cand.area_dbu2 < dst.area_dbu2)) {
      dst = cand;
    }
  };

  // Bottom-up DP (ast is already built in topological order: children < parent)
  for (int u = 0; u <= root_id; ++u) {
    const auto& node = ast[u];
    const bool is_root = (u == root_id);
    if (node.kind == ExprKind::kNetLeaf) {
      const ieco::PinId drv = design.netDriverPin(node.net);
      double ar = 0.0, af = 0.0, sr = default_slew, sf = default_slew;
      if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
        const float r = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float f = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        const float tr = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float tf = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        if (std::isfinite(r) && r > -1e10f && r < 1e10f) ar = r;
        if (std::isfinite(f) && f > -1e10f && f < 1e10f) af = f;
        if (std::isfinite(tr) && tr > 0.0f && tr < 1e-6f) sr = tr;
        if (std::isfinite(tf) && tf > 0.0f && tf < 1e-6f) sf = tf;
      }
      // Natural polarity: pol == 0 if !node.inverted, pol == 1 if node.inverted
      const int nat_pol = node.inverted ? 1 : 0;
      for (int b = 0; b < kNB; ++b) {
        MapDpState s;
        s.valid = true;
        s.arr_r = ar;
        s.arr_f = af;
        s.slew_r = sr;
        s.slew_f = sf;
        s.area_dbu2 = 0.0;
        s.is_passthrough_leaf = true;
        dp[u][nat_pol][b] = s;
      }
      // Opposite polarity via INV
      const int opp_pol = 1 - nat_pol;
      for (int b = 0; b < kNB; ++b) {
        const float load_f = load_buckets[b];
        for (const auto& inv_pat : lib.by_kind[static_cast<size_t>(PatternKind::kInv)]) {
          MapDpState cand;
          if (evalGateCandidate(u, inv_pat, /*inv_pin_mask=*/~0u, {u}, {nat_pol}, ast_loc[u],
                                load_f, cand)) {
            cand.is_inv_wrapper = true;
            tryRelax(dp[u][opp_pol][b], cand);
          }
        }
      }
      continue;
    }

    if (node.kind != ExprKind::kAnd && node.kind != ExprKind::kOr) return out;
    const bool is_and = (node.kind == ExprKind::kAnd);
    const int L = node.left;
    const int R = node.right;

    constexpr uint32_t kInvNone = 0u;
    constexpr uint32_t kInvAll = ~0u;
    constexpr uint32_t kInvPin0 = (1u << 0);
    constexpr uint32_t kInvPin2 = (1u << 2);
    constexpr uint32_t kInvPin01 = (1u << 0) | (1u << 1);

    auto evalKindList = [&](PatternKind pk, uint32_t inv_mask, const std::vector<int>& c_ids,
                            const std::vector<int>& c_pols, int target_pol, int b, float load_f) {
      for (const auto& pat : lib.by_kind[static_cast<size_t>(pk)]) {
        MapDpState cand;
        if (evalGateCandidate(u, pat, inv_mask, c_ids, c_pols, ast_loc[u], load_f, cand)) {
          tryRelax(dp[u][target_pol][b], cand);
        }
      }
    };

    for (int b = 0; b < kNB; ++b) {
      const float load_f = load_buckets[b];

      // 1) 2-input direct, De Morgan, & mixed-polarity (NOR2B/NAND2B/AND2B/OR2B) matches
      for (int swap_lr = 0; swap_lr < 2; ++swap_lr) {
        const int c0 = swap_lr ? R : L;
        const int c1 = swap_lr ? L : R;
        if (is_and) {
          // pol=0: AND2(+,+), NOR2(-,-), AND2B/NOR2B(-,+)
          evalKindList(PatternKind::kAnd2, kInvNone, {c0, c1}, {0, 0}, 0, b, load_f);
          evalKindList(PatternKind::kNor2, kInvAll, {c0, c1}, {1, 1}, 0, b, load_f);
          evalKindList(PatternKind::kAnd2B, kInvPin0, {c0, c1}, {1, 0}, 0, b, load_f);
          // pol=1: NAND2(+,+), OR2(-,-), OR2B/NAND2B(+,-)
          evalKindList(PatternKind::kNand2, kInvAll, {c0, c1}, {0, 0}, 1, b, load_f);
          evalKindList(PatternKind::kOr2, kInvNone, {c0, c1}, {1, 1}, 1, b, load_f);
          evalKindList(PatternKind::kOr2B, kInvPin0, {c0, c1}, {0, 1}, 1, b, load_f);
        } else {
          // pol=0: OR2(+,+), NAND2(-,-), OR2B/NAND2B(-,+)
          evalKindList(PatternKind::kOr2, kInvNone, {c0, c1}, {0, 0}, 0, b, load_f);
          evalKindList(PatternKind::kNand2, kInvAll, {c0, c1}, {1, 1}, 0, b, load_f);
          evalKindList(PatternKind::kOr2B, kInvPin0, {c0, c1}, {1, 0}, 0, b, load_f);
          // pol=1: NOR2(+,+), AND2(-,-), AND2B/NOR2B(+,-)
          evalKindList(PatternKind::kNor2, kInvAll, {c0, c1}, {0, 0}, 1, b, load_f);
          evalKindList(PatternKind::kAnd2, kInvNone, {c0, c1}, {1, 1}, 1, b, load_f);
          evalKindList(PatternKind::kAnd2B, kInvPin0, {c0, c1}, {0, 1}, 1, b, load_f);
        }
      }

      // 2) 3-input associative matches (AND3/NAND3/OR3/NOR3) when one child has same op & fanout 1
      for (int side = 0; side < 2; ++side) {
        const int sub = side ? R : L;
        const int oth = side ? L : R;
        if (ast[sub].kind == node.kind && fanout_cnt[sub] == 1) {
          const int a = ast[sub].left, c = ast[sub].right;
          if (is_and) {
            evalKindList(PatternKind::kAnd3, kInvNone, {a, c, oth}, {0, 0, 0}, 0, b, load_f);
            evalKindList(PatternKind::kNor3, kInvAll, {a, c, oth}, {1, 1, 1}, 0, b, load_f);
            evalKindList(PatternKind::kNand3, kInvAll, {a, c, oth}, {0, 0, 0}, 1, b, load_f);
            evalKindList(PatternKind::kOr3, kInvNone, {a, c, oth}, {1, 1, 1}, 1, b, load_f);
          } else {
            evalKindList(PatternKind::kOr3, kInvNone, {a, c, oth}, {0, 0, 0}, 0, b, load_f);
            evalKindList(PatternKind::kNand3, kInvAll, {a, c, oth}, {1, 1, 1}, 0, b, load_f);
            evalKindList(PatternKind::kNor3, kInvAll, {a, c, oth}, {0, 0, 0}, 1, b, load_f);
            evalKindList(PatternKind::kAnd3, kInvNone, {a, c, oth}, {1, 1, 1}, 1, b, load_f);
          }
        }
      }

      // 3) Complex 3-input AO21/AOI21/OA21/OAI21 + mixed-polarity *21B matches
      const ExprKind opp_kind = is_and ? ExprKind::kOr : ExprKind::kAnd;
      for (int side = 0; side < 2; ++side) {
        const int sub = side ? R : L;
        const int solo = side ? L : R;
        if (ast[sub].kind == opp_kind && fanout_cnt[sub] == 1) {
          const int p0 = ast[sub].left, p1 = ast[sub].right;
          if (!is_and) {
            // u = (p0 & p1) | solo
            evalKindList(PatternKind::kAo21, kInvNone, {p0, p1, solo}, {0, 0, 0}, 0, b, load_f);
            evalKindList(PatternKind::kOai21, kInvAll, {p0, p1, solo}, {1, 1, 1}, 0, b, load_f);
            evalKindList(PatternKind::kAo21B, kInvPin2, {p0, p1, solo}, {0, 0, 1}, 0, b, load_f);
            evalKindList(PatternKind::kOai21B, kInvPin01, {p0, p1, solo}, {1, 1, 0}, 0, b, load_f);
            // ~u = ~((p0 & p1) | solo)
            evalKindList(PatternKind::kAoi21, kInvAll, {p0, p1, solo}, {0, 0, 0}, 1, b, load_f);
            evalKindList(PatternKind::kOa21, kInvNone, {p0, p1, solo}, {1, 1, 1}, 1, b, load_f);
            evalKindList(PatternKind::kAoi21B, kInvPin01, {p0, p1, solo}, {0, 0, 1}, 1, b, load_f);
            evalKindList(PatternKind::kOa21B, kInvPin2, {p0, p1, solo}, {1, 1, 0}, 1, b, load_f);
          } else {
            // u = (p0 | p1) & solo
            evalKindList(PatternKind::kOa21, kInvNone, {p0, p1, solo}, {0, 0, 0}, 0, b, load_f);
            evalKindList(PatternKind::kAoi21, kInvAll, {p0, p1, solo}, {1, 1, 1}, 0, b, load_f);
            evalKindList(PatternKind::kOa21B, kInvPin2, {p0, p1, solo}, {0, 0, 1}, 0, b, load_f);
            evalKindList(PatternKind::kAoi21B, kInvPin01, {p0, p1, solo}, {1, 1, 0}, 0, b, load_f);
            // ~u = ~((p0 | p1) & solo)
            evalKindList(PatternKind::kOai21, kInvAll, {p0, p1, solo}, {0, 0, 0}, 1, b, load_f);
            evalKindList(PatternKind::kAo21, kInvNone, {p0, p1, solo}, {1, 1, 1}, 1, b, load_f);
            evalKindList(PatternKind::kOai21B, kInvPin01, {p0, p1, solo}, {0, 0, 1}, 1, b, load_f);
            evalKindList(PatternKind::kAo21B, kInvPin2, {p0, p1, solo}, {1, 1, 0}, 1, b, load_f);
          }
        }
      }

      // 4) Complex 4-input AO22/AOI22/OA22/OAI22 when BOTH children have opposite op & fanout 1
      if (ast[L].kind == opp_kind && ast[R].kind == opp_kind && fanout_cnt[L] == 1 &&
          fanout_cnt[R] == 1) {
        const std::vector<int> c4 = {ast[L].left, ast[L].right, ast[R].left, ast[R].right};
        if (!is_and) {
          evalKindList(PatternKind::kAo22, kInvNone, c4, {0, 0, 0, 0}, 0, b, load_f);
          evalKindList(PatternKind::kAoi22, kInvAll, c4, {0, 0, 0, 0}, 1, b, load_f);
          evalKindList(PatternKind::kOai22, kInvAll, c4, {1, 1, 1, 1}, 0, b, load_f);
          evalKindList(PatternKind::kOa22, kInvNone, c4, {1, 1, 1, 1}, 1, b, load_f);
        } else {
          evalKindList(PatternKind::kOa22, kInvNone, c4, {0, 0, 0, 0}, 0, b, load_f);
          evalKindList(PatternKind::kOai22, kInvAll, c4, {0, 0, 0, 0}, 1, b, load_f);
          evalKindList(PatternKind::kAoi22, kInvAll, c4, {1, 1, 1, 1}, 0, b, load_f);
          evalKindList(PatternKind::kAo22, kInvNone, c4, {1, 1, 1, 1}, 1, b, load_f);
        }
      }
    }

    // 5) Polarity-flipping INV pass at node u (allows e.g. NAND2 + INV -> pol=0 when faster than AND2)
    // Snapshot pre-INV dp[u] via is_inv_wrapper check in evalGateCandidate so INV->INV is impossible.
    for (int b = 0; b < kNB; ++b) {
      const float load_f = load_buckets[b];
      for (int target_pol = 0; target_pol < 2; ++target_pol) {
        const int src_pol = 1 - target_pol;
        for (const auto& inv_pat : lib.by_kind[static_cast<size_t>(PatternKind::kInv)]) {
          MapDpState cand;
          if (evalGateCandidate(u, inv_pat, /*inv_pin_mask=*/~0u, {u}, {src_pol}, ast_loc[u],
                                load_f, cand)) {
            cand.is_inv_wrapper = true;
            tryRelax(dp[u][target_pol][b], cand);
          }
        }
      }
    }
    (void)is_root;
  }

  // Finalize exact external load cap `ext_out_cap_f` at root_id (pol = 0):
  // Evaluates every direct match for root_id + INV(dp[root_id][1]) + BUF(dp[root_id][0])
  // driving the true external load capacitance `ext_out_cap_f`!
  MapDpState root_final;
  {
    const auto& rnode = ast[root_id];
    constexpr uint32_t kInvNone = 0u;
    constexpr uint32_t kInvAll = ~0u;
    constexpr uint32_t kInvPin0 = (1u << 0);
    constexpr uint32_t kInvPin2 = (1u << 2);
    constexpr uint32_t kInvPin01 = (1u << 0) | (1u << 1);
    auto relaxRoot = [&](PatternKind pk, uint32_t inv_mask, const std::vector<int>& c_ids,
                         const std::vector<int>& c_pols, bool inv_wrap) {
      for (const auto& pat : lib.by_kind[static_cast<size_t>(pk)]) {
        MapDpState cand;
        if (evalGateCandidate(root_id, pat, inv_mask, c_ids, c_pols, ast_loc[root_id],
                              ext_out_cap_f, cand)) {
          cand.is_inv_wrapper = inv_wrap;
          tryRelax(root_final, cand);
        }
      }
    };
    if (rnode.kind == ExprKind::kNetLeaf) {
      const int nat_pol = rnode.inverted ? 1 : 0;
      if (nat_pol == 0) {
        relaxRoot(PatternKind::kBuf, kInvNone, {root_id}, {0}, false);
      } else {
        relaxRoot(PatternKind::kInv, kInvAll, {root_id}, {1}, true);
      }
    } else if (rnode.kind == ExprKind::kAnd || rnode.kind == ExprKind::kOr) {
      const bool is_and = (rnode.kind == ExprKind::kAnd);
      const int L = rnode.left, R = rnode.right;
      for (int swap_lr = 0; swap_lr < 2; ++swap_lr) {
        const int c0 = swap_lr ? R : L, c1 = swap_lr ? L : R;
        if (is_and) {
          relaxRoot(PatternKind::kAnd2, kInvNone, {c0, c1}, {0, 0}, false);
          relaxRoot(PatternKind::kNor2, kInvAll, {c0, c1}, {1, 1}, false);
          relaxRoot(PatternKind::kAnd2B, kInvPin0, {c0, c1}, {1, 0}, false);
        } else {
          relaxRoot(PatternKind::kOr2, kInvNone, {c0, c1}, {0, 0}, false);
          relaxRoot(PatternKind::kNand2, kInvAll, {c0, c1}, {1, 1}, false);
          relaxRoot(PatternKind::kOr2B, kInvPin0, {c0, c1}, {1, 0}, false);
        }
      }
      for (int side = 0; side < 2; ++side) {
        const int sub = side ? R : L, oth = side ? L : R;
        if (ast[sub].kind == rnode.kind && fanout_cnt[sub] == 1) {
          const int a = ast[sub].left, c = ast[sub].right;
          if (is_and) {
            relaxRoot(PatternKind::kAnd3, kInvNone, {a, c, oth}, {0, 0, 0}, false);
            relaxRoot(PatternKind::kNor3, kInvAll, {a, c, oth}, {1, 1, 1}, false);
          } else {
            relaxRoot(PatternKind::kOr3, kInvNone, {a, c, oth}, {0, 0, 0}, false);
            relaxRoot(PatternKind::kNand3, kInvAll, {a, c, oth}, {1, 1, 1}, false);
          }
        }
      }
      const ExprKind opp_kind = is_and ? ExprKind::kOr : ExprKind::kAnd;
      for (int side = 0; side < 2; ++side) {
        const int sub = side ? R : L, solo = side ? L : R;
        if (ast[sub].kind == opp_kind && fanout_cnt[sub] == 1) {
          const int p0 = ast[sub].left, p1 = ast[sub].right;
          if (!is_and) {
            relaxRoot(PatternKind::kAo21, kInvNone, {p0, p1, solo}, {0, 0, 0}, false);
            relaxRoot(PatternKind::kOai21, kInvAll, {p0, p1, solo}, {1, 1, 1}, false);
            relaxRoot(PatternKind::kAo21B, kInvPin2, {p0, p1, solo}, {0, 0, 1}, false);
            relaxRoot(PatternKind::kOai21B, kInvPin01, {p0, p1, solo}, {1, 1, 0}, false);
          } else {
            relaxRoot(PatternKind::kOa21, kInvNone, {p0, p1, solo}, {0, 0, 0}, false);
            relaxRoot(PatternKind::kAoi21, kInvAll, {p0, p1, solo}, {1, 1, 1}, false);
            relaxRoot(PatternKind::kOa21B, kInvPin2, {p0, p1, solo}, {0, 0, 1}, false);
            relaxRoot(PatternKind::kAoi21B, kInvPin01, {p0, p1, solo}, {1, 1, 0}, false);
          }
        }
      }
      if (ast[L].kind == opp_kind && ast[R].kind == opp_kind && fanout_cnt[L] == 1 &&
          fanout_cnt[R] == 1) {
        const std::vector<int> c4 = {ast[L].left, ast[L].right, ast[R].left, ast[R].right};
        if (!is_and) {
          relaxRoot(PatternKind::kAo22, kInvNone, c4, {0, 0, 0, 0}, false);
          relaxRoot(PatternKind::kOai22, kInvAll, c4, {1, 1, 1, 1}, false);
        } else {
          relaxRoot(PatternKind::kOa22, kInvNone, c4, {0, 0, 0, 0}, false);
          relaxRoot(PatternKind::kAoi22, kInvAll, c4, {1, 1, 1, 1}, false);
        }
      }
      // Also allow INV(dp[root_id][1]) driving ext_out_cap_f (e.g., NAND2 -> INV!)
      relaxRoot(PatternKind::kInv, kInvAll, {root_id}, {1}, true);
    }
  }

  if (!root_final.valid || root_final.is_passthrough_leaf) return out;

  // Backtrack and build ieco::MappedCone
  out.mapped.name_prefix = name_prefix;
  out.mapped.output_nets = {output_net};
  std::unordered_map<ieco::NetId, uint32_t> pi_net_to_sig;
  std::function<void(const MapDpState&, int)> collectPisState = [&](const MapDpState& st, int u) {
    if (st.is_passthrough_leaf) {
      if (pi_net_to_sig.find(ast[u].net) == pi_net_to_sig.end()) {
        const uint32_t idx = static_cast<uint32_t>(out.mapped.input_nets.size());
        pi_net_to_sig[ast[u].net] = idx;
        out.mapped.input_nets.push_back(ast[u].net);
      }
      return;
    }
    for (size_t k = 0; k < st.child_ast_ids.size(); ++k) {
      const int cid = st.child_ast_ids[k];
      collectPisState(dp[cid][st.child_pols[k]][st.child_load_buckets[k]], cid);
    }
  };
  collectPisState(root_final, root_id);

  const uint32_t num_pis = static_cast<uint32_t>(out.mapped.input_nets.size());
  std::function<uint32_t(const MapDpState&, int)> emitRecState = [&](const MapDpState& st,
                                                                     int u) -> uint32_t {
    if (st.is_passthrough_leaf) {
      return pi_net_to_sig.at(ast[u].net);
    }
    std::vector<uint32_t> child_sigs;
    child_sigs.reserve(st.child_ast_ids.size());
    for (size_t k = 0; k < st.child_ast_ids.size(); ++k) {
      const int cid = st.child_ast_ids[k];
      child_sigs.push_back(
          emitRecState(dp[cid][st.child_pols[k]][st.child_load_buckets[k]], cid));
    }
    ieco::MappedConeNode mnode;
    mnode.master = st.pat->master;
    mnode.location = proj.project(ast_loc[u], st.pat->width_dbu, st.pat->height_dbu);
    mnode.name_hint = name_prefix + "_g" + std::to_string(out.mapped.nodes.size());
    mnode.output_port_name = st.pat->out_term;
    for (size_t k = 0; k < child_sigs.size(); ++k) {
      mnode.input_connections.emplace_back(st.pat->role_in_terms[k], child_sigs[k]);
    }
    const uint32_t sig = num_pis + static_cast<uint32_t>(out.mapped.nodes.size());
    out.mapped.nodes.push_back(std::move(mnode));
    return sig;
  };

  const uint32_t root_sig = emitRecState(root_final, root_id);
  if (root_sig < num_pis) return out;
  out.mapped.output_driver_signals = {root_sig};
  out.est_root_arr_s = root_final.worstArr();
  out.total_area_dbu2 = root_final.area_dbu2;
  out.ok = true;
  return out;
}

// =============================================================================
// 6. Exact Raw-Support Truth-Table Verifier (n <= 14: 256 x uint64_t words)
// =============================================================================

struct TruthTableVec {
  uint32_t num_vars = 0;
  uint64_t tail_mask = ~0ULL;
  std::vector<uint64_t> words;

  static TruthTableVec constant(uint32_t n, bool val) {
    TruthTableVec v;
    v.num_vars = n;
    const size_t nw = (n <= 6u) ? 1u : (size_t(1) << (n - 6u));
    v.tail_mask = (n < 6u) ? ((uint64_t(1) << (1u << n)) - 1ULL) : ~uint64_t(0);
    v.words.assign(nw, val ? v.tail_mask : 0ULL);
    if (n >= 6u && val) {
      std::fill(v.words.begin(), v.words.end(), ~uint64_t(0));
    }
    return v;
  }

  static TruthTableVec variable(uint32_t n, uint32_t var_idx) {
    TruthTableVec v = constant(n, false);
    const size_t total_bits = size_t(1) << n;
    if (var_idx < 6u) {
      uint64_t pat = 0;
      for (uint32_t b = 0; b < 64u; ++b) {
        if ((b >> var_idx) & 1u) pat |= (uint64_t(1) << b);
      }
      if (n < 6u) pat &= v.tail_mask;
      std::fill(v.words.begin(), v.words.end(), pat);
    } else {
      const size_t block = size_t(1) << (var_idx - 6u);
      const size_t nw = v.words.size();
      for (size_t w = 0; w < nw; ++w) {
        if ((w / block) & 1u) v.words[w] = ~uint64_t(0);
      }
    }
    (void)total_bits;
    return v;
  }

  bool operator==(const TruthTableVec& o) const {
    return num_vars == o.num_vars && words == o.words;
  }
};

bool evalGateRpnToTruthTable(const std::vector<ieco::LogicTermToken>& rpn,
                             const std::unordered_map<std::string, TruthTableVec>& port_vals,
                             uint32_t n, TruthTableVec& out) {
  if (rpn.empty()) return false;
  const uint64_t mask = (n < 6u) ? ((uint64_t(1) << (1u << n)) - 1ULL) : ~uint64_t(0);
  const size_t nw = (n <= 6u) ? 1u : (size_t(1) << (n - 6u));
  std::vector<TruthTableVec> stk;
  stk.reserve(rpn.size());
  for (const auto& tok : rpn) {
    switch (tok.op) {
      case ieco::LogicTermToken::Op::kPort: {
        auto it = port_vals.find(tok.port_name);
        if (it == port_vals.end()) return false;
        stk.push_back(it->second);
        break;
      }
      case ieco::LogicTermToken::Op::kOne:
        stk.push_back(TruthTableVec::constant(n, true));
        break;
      case ieco::LogicTermToken::Op::kZero:
        stk.push_back(TruthTableVec::constant(n, false));
        break;
      case ieco::LogicTermToken::Op::kNot: {
        if (stk.empty()) return false;
        for (size_t w = 0; w < nw; ++w) stk.back().words[w] = (~stk.back().words[w]) & mask;
        break;
      }
      case ieco::LogicTermToken::Op::kAnd: {
        if (stk.size() < 2) return false;
        const auto b = std::move(stk.back());
        stk.pop_back();
        for (size_t w = 0; w < nw; ++w) stk.back().words[w] &= b.words[w];
        break;
      }
      case ieco::LogicTermToken::Op::kOr: {
        if (stk.size() < 2) return false;
        const auto b = std::move(stk.back());
        stk.pop_back();
        for (size_t w = 0; w < nw; ++w) stk.back().words[w] |= b.words[w];
        break;
      }
      case ieco::LogicTermToken::Op::kXor: {
        if (stk.size() < 2) return false;
        const auto b = std::move(stk.back());
        stk.pop_back();
        for (size_t w = 0; w < nw; ++w) stk.back().words[w] ^= b.words[w];
        break;
      }
      default:
        return false;
    }
  }
  if (stk.size() != 1) return false;
  out = std::move(stk.back());
  return true;
}

// Evaluate a LIVE DesignView subcircuit spanning `live_insts` from `raw_pis` to `target_po_net`
// using exact multi-word truth tables (requires raw_pis.size() <= 14).
bool evalLiveSubcircuitTruthTable(const ieco::DesignView& design, const ieco::TimingView& timing,
                                  const std::vector<ieco::NetId>& raw_pis,
                                  ieco::NetId target_po_net,
                                  const std::vector<ieco::InstId>& live_insts,
                                  TruthTableVec& out_tt) {
  if (raw_pis.size() > 14u) return false;
  const uint32_t n = static_cast<uint32_t>(raw_pis.size());
  std::unordered_map<ieco::NetId, TruthTableVec> net_tt;
  for (uint32_t i = 0; i < n; ++i) {
    net_tt.emplace(raw_pis[i], TruthTableVec::variable(n, i));
  }

  std::unordered_set<ieco::InstId> inst_set(live_insts.begin(), live_insts.end());
  // Build topological order over live_insts via Kahn's algorithm (explicitly rejecting cycles!)
  std::unordered_map<ieco::NetId, ieco::InstId> internal_drv;
  for (ieco::InstId iid : live_insts) {
    if (!design.isInstAlive(iid)) return false;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
      const ieco::NetId onet = design.pinNet(p);
      if (onet == ieco::kInvalidId || !design.isNetAlive(onet)) return false;
      if (abc_bridge::countNetDrivers(design, onet) != 1u) return false;
      internal_drv[onet] = iid;
    }
  }

  std::unordered_map<ieco::InstId, int> indeg;
  std::unordered_map<ieco::InstId, std::vector<ieco::InstId>> adj;
  for (ieco::InstId iid : live_insts) indeg[iid] = 0;
  for (ieco::InstId iid : live_insts) {
    std::unordered_set<ieco::InstId> deps;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::NetId inet = design.pinNet(p);
      if (inet == ieco::kInvalidId) continue;
      auto it = internal_drv.find(inet);
      if (it != internal_drv.end()) {
        if (it->second == iid) return false;  // self-loop!
        if (deps.insert(it->second).second) {
          adj[it->second].push_back(iid);
          ++indeg[iid];
        }
      }
    }
  }
  std::queue<ieco::InstId> q;
  for (ieco::InstId iid : live_insts) {
    if (indeg[iid] == 0) q.push(iid);
  }
  std::vector<ieco::InstId> topo;
  topo.reserve(live_insts.size());
  while (!q.empty()) {
    const ieco::InstId u = q.front();
    q.pop();
    topo.push_back(u);
    for (ieco::InstId v : adj[u]) {
      if (--indeg[v] == 0) q.push(v);
    }
  }
  if (topo.size() != live_insts.size()) return false;

  for (ieco::InstId iid : topo) {
    std::unordered_map<std::string, TruthTableVec> port_vals;
    ieco::PinId out_pin = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p)) continue;
      const auto dir = design.pinDir(p);
      if (dir == ieco::PinDir::kOutput) {
        out_pin = p;
      } else if (dir == ieco::PinDir::kInput) {
        const ieco::NetId inet = design.pinNet(p);
        auto it = net_tt.find(inet);
        if (it != net_tt.end()) {
          port_vals.emplace(design.pinTermName(p), it->second);
        }
      }
    }
    if (out_pin == ieco::kInvalidId) return false;
    const ieco::NetId onet = design.pinNet(out_pin);
    const auto rpn = timing.masterOutputFunction(design.instMaster(iid), design.pinTermName(out_pin));
    TruthTableVec val;
    if (!evalGateRpnToTruthTable(rpn, port_vals, n, val)) return false;
    net_tt[onet] = std::move(val);
  }

  auto it = net_tt.find(target_po_net);
  if (it == net_tt.end()) return false;
  out_tt = it->second;
  return true;
}

// =============================================================================
// 7. ReplacementPlan: Preservation Closure P = TFI_S(E_ext U V_reused), D = S \ P
// =============================================================================

struct ReplacementPlan {
  bool valid = false;
  std::vector<ieco::InstId> preserved_insts;  // P
  std::vector<ieco::InstId> delete_insts;     // D = S \ P (passed to replaceCone!)
  std::vector<ieco::NetId> raw_boundary_pis;  // unique external nets entering S
  ieco::NetId output_net = ieco::kInvalidId;
};

ReplacementPlan buildReplacementPlan(const ieco::DesignView& design,
                                     const std::vector<ieco::InstId>& S, ieco::InstId root_inst,
                                     const ieco::MappedCone& mapped,
                                     uint32_t max_preserved_dup_gates) {
  ReplacementPlan plan;
  std::unordered_set<ieco::InstId> S_set(S.begin(), S.end());
  if (S_set.find(root_inst) == S_set.end()) return plan;

  // Map every internal output net driven by S
  std::unordered_map<ieco::NetId, ieco::InstId> s_drv;
  ieco::NetId root_out_net = ieco::kInvalidId;
  for (ieco::InstId v : S) {
    for (ieco::PinId p : design.instPins(v)) {
      if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
        const ieco::NetId onet = design.pinNet(p);
        if (onet != ieco::kInvalidId) {
          s_drv[onet] = v;
          if (v == root_inst) root_out_net = onet;
        }
      }
    }
  }
  if (root_out_net == ieco::kInvalidId) return plan;
  plan.output_net = root_out_net;

  // Compute unique external boundary PI nets of S (for formal proof over S)
  std::unordered_set<ieco::NetId> pi_seen;
  for (ieco::InstId v : S) {
    for (ieco::PinId p : design.instPins(v)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::NetId inet = design.pinNet(p);
      if (inet == ieco::kInvalidId || !design.isNetAlive(inet)) return plan;
      if (s_drv.find(inet) == s_drv.end()) {
        if (pi_seen.insert(inet).second) plan.raw_boundary_pis.push_back(inet);
      }
    }
  }

  // E_ext: gates v in S \ {root_inst} whose output net has any consumer outside S or IO port
  std::unordered_set<ieco::InstId> P_set;
  std::queue<ieco::InstId> q;
  for (ieco::InstId v : S) {
    if (v == root_inst) continue;
    for (ieco::PinId p : design.instPins(v)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
      const ieco::NetId onet = design.pinNet(p);
      if (onet == ieco::kInvalidId) continue;
      bool has_ext = false;
      for (ieco::PinId np : design.netPins(onet)) {
        if (!design.isPinAlive(np) || np == p) continue;
        if (design.pinIsIoPort(np)) {
          has_ext = true;
          break;
        }
        const ieco::InstId cinst = design.pinInst(np);
        if (cinst == ieco::kInvalidId || S_set.find(cinst) == S_set.end()) {
          has_ext = true;
          break;
        }
      }
      if (has_ext && P_set.insert(v).second) q.push(v);
    }
  }

  // V_reused: gates in S whose output net is directly used as an input net of `mapped`
  for (ieco::NetId m_in : mapped.input_nets) {
    auto it = s_drv.find(m_in);
    if (it != s_drv.end()) {
      if (P_set.insert(it->second).second) q.push(it->second);
    }
  }

  // Fixed-point backward closure inside S: P = TFI_S(E_ext U V_reused)
  while (!q.empty()) {
    const ieco::InstId u = q.front();
    q.pop();
    for (ieco::PinId p : design.instPins(u)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::NetId inet = design.pinNet(p);
      auto it = s_drv.find(inet);
      if (it != s_drv.end() && P_set.insert(it->second).second) {
        q.push(it->second);
      }
    }
  }

  // Hard invariants: root_inst must NOT be in P; duplication budget <= max_preserved_dup_gates
  if (P_set.find(root_inst) != P_set.end()) return plan;
  if (P_set.size() > max_preserved_dup_gates) return plan;

  for (ieco::InstId v : S) {
    if (P_set.find(v) != P_set.end()) {
      plan.preserved_insts.push_back(v);
    } else {
      plan.delete_insts.push_back(v);
    }
  }
  if (plan.delete_insts.empty()) return plan;

  // Assert no net in mapped.input_nets is driven by D, and no gate in D\{root} has consumer outside D
  std::unordered_set<ieco::InstId> D_set(plan.delete_insts.begin(), plan.delete_insts.end());
  for (ieco::NetId m_in : mapped.input_nets) {
    auto it = s_drv.find(m_in);
    if (it != s_drv.end() && D_set.find(it->second) != D_set.end()) {
      return plan;
    }
  }
  for (ieco::InstId d : plan.delete_insts) {
    if (d == root_inst) continue;
    for (ieco::PinId p : design.instPins(d)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
      const ieco::NetId onet = design.pinNet(p);
      for (ieco::PinId np : design.netPins(onet)) {
        if (!design.isPinAlive(np) || np == p) continue;
        if (design.pinIsIoPort(np)) return plan;
        const ieco::InstId cinst = design.pinInst(np);
        if (cinst == ieco::kInvalidId || D_set.find(cinst) == D_set.end()) return plan;
      }
    }
  }

  plan.valid = true;
  return plan;
}

// =============================================================================
// 8. Dedicated CEC-Proven Arrival-Aware XOR/XNOR Parity-Tree Restructurer
// =============================================================================

struct ParityMasterChoice {
  ieco::MasterId master = ieco::kInvalidId;
  std::string out_term;
  std::vector<std::string> in_terms;
  int32_t width_dbu = 0;
  int32_t height_dbu = 0;
  double delay_s = 0.0;
};

struct ParityLibrary {
  ParityMasterChoice xor2;
  ParityMasterChoice xnor2;
  ParityMasterChoice xor3;
  ParityMasterChoice xnor3;

  bool valid() const {
    return xor2.master != ieco::kInvalidId && xnor2.master != ieco::kInvalidId;
  }

  void build(const ieco::DesignView& design, const ieco::TimingView& timing,
             const CellCandidates& candidates, const analysis::TechDesignScale& scale) {
    const float typ_load = std::max(4e-15f, scale.c_typ * 4.0f);
    const float typ_slew = std::max(20e-12f, scale.slew_typ);
    auto consider = [&](ParityMasterChoice& dst, ieco::MasterId mid,
                        const MasterCandidateInfo& ci) {
      if (ci.output_term.empty() || ci.sorted_input_terms.size() != ci.num_inputs) return;
      double d_sum = 0.0;
      uint32_t d_cnt = 0;
      for (const auto& iterm : ci.sorted_input_terms) {
        for (auto rf : {ieco::RiseFall::kRise, ieco::RiseFall::kFall}) {
          const auto pred = timing.predictCellArc(mid, iterm, ci.output_term, typ_load, typ_slew,
                                                  ieco::CornerMode::kLate, rf);
          if (pred.valid && std::isfinite(pred.delay_s) && pred.delay_s > 0.0f) {
            d_sum += static_cast<double>(pred.delay_s);
            ++d_cnt;
          }
        }
      }
      if (d_cnt == 0) return;
      const double avg_d = d_sum / d_cnt;
      // Pick fast LVT/mid-drive variant (sizeResynWindow refines exact drive post-splice).
      const double cost = avg_d + 0.10e-12 * (ci.area_dbu2 / std::max(1.0, double(design.dbuPerMicron()) * design.dbuPerMicron()));
      const double best_cost = (dst.master == ieco::kInvalidId) ? 1e30 : dst.delay_s;
      if (cost < best_cost) {
        dst.master = mid;
        dst.out_term = ci.output_term;
        dst.in_terms = ci.sorted_input_terms;
        const auto sz = design.masterSize(mid);
        dst.width_dbu = sz.w;
        dst.height_dbu = sz.h;
        dst.delay_s = cost;
      }
    };

    const uint32_t nm = design.numMasters();
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid) || design.isDontUseMaster(mid)) continue;
      const auto* ci = candidates.info(mid);
      if (!ci || !ci->has_truth_table || ci->is_delay_cell || ci->is_buffer || ci->is_inverter)
        continue;
      if (ci->num_inputs == 2u) {
        if (ci->truth_table == 0x6u) consider(xor2, mid, *ci);
        else if (ci->truth_table == 0x9u) consider(xnor2, mid, *ci);
      } else if (ci->num_inputs == 3u) {
        if (ci->truth_table == 0x96u) consider(xor3, mid, *ci);
        else if (ci->truth_table == 0x69u) consider(xnor3, mid, *ci);
      }
    }
  }
};

bool classifyParityGate(const ieco::DesignView& design, const ieco::TimingView& timing,
                        const CellCandidates& candidates, ieco::InstId inst, bool& is_xnor,
                        ieco::NetId& out_net, std::vector<ieco::NetId>& in_nets,
                        abc_bridge::NetProtectionCache* prot_cache = nullptr) {
  if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || design.isInstFixed(inst) ||
      design.isInstDontTouch(inst) || design.isInstProtected(inst))
    return false;
  const auto* ci = candidates.info(design.instMaster(inst));
  if (!ci || !ci->has_truth_table || ci->output_term.empty()) return false;
  if (ci->num_inputs == 2u) {
    if (ci->truth_table == 0x6u) is_xnor = false;
    else if (ci->truth_table == 0x9u) is_xnor = true;
    else return false;
  } else if (ci->num_inputs == 3u) {
    if (ci->truth_table == 0x96u) is_xnor = false;
    else if (ci->truth_table == 0x69u) is_xnor = true;
    else return false;
  } else {
    return false;
  }
  auto isNetProt = [&](ieco::NetId nid) {
    return prot_cache ? prot_cache->isProtected(design, timing, nid)
                      : abc_bridge::isProtectedOrClockOrTristateNet(design, timing, nid);
  };
  out_net = ieco::kInvalidId;
  in_nets.clear();
  uint32_t out_cnt = 0;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    if (timing.isClockPin(p)) return false;
    const auto dir = design.pinDir(p);
    if (dir == ieco::PinDir::kInout) return false;
    const ieco::NetId n = design.pinNet(p);
    if (isNetProt(n))
      return false;
    if (dir == ieco::PinDir::kOutput) {
      out_net = n;
      ++out_cnt;
    } else if (dir == ieco::PinDir::kInput) {
      in_nets.push_back(n);
    }
  }
  return out_cnt == 1u && out_net != ieco::kInvalidId && in_nets.size() == ci->num_inputs;
}

// Parity gate classifier that ALSO recognizes complementary-data MUX2/MUXI2
// gates `MUX(S, ~A, A) == A ^ S` and `MUX(S, A, ~A) == ~(A ^ S)` (common in multiplier & ALU
// carry-select/parity chains) purely from Liberty truth tables and 1-input inverter topology.
bool classifyParityOrCompMuxGate(const ieco::DesignView& design, const ieco::TimingView& timing,
                                 const CellCandidates& candidates, ieco::InstId inst,
                                 bool& is_xnor, ieco::NetId& out_net,
                                 std::vector<ieco::NetId>& in_nets,
                                 abc_bridge::NetProtectionCache* prot_cache = nullptr) {
  if (classifyParityGate(design, timing, candidates, inst, is_xnor, out_net, in_nets, prot_cache)) {
    return true;
  }
  if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || design.isInstFixed(inst) ||
      design.isInstDontTouch(inst) || design.isInstProtected(inst)) {
    return false;
  }
  const auto* ci = candidates.info(design.instMaster(inst));
  if (!ci || !ci->has_truth_table || ci->num_inputs != 3u || ci->output_term.empty()) return false;
  std::string s_t, d1_t, d0_t;
  bool mux_inv = false;
  if (!detectMux2Pins(*ci, s_t, d1_t, d0_t, mux_inv)) return false;

  auto isNetProt = [&](ieco::NetId nid) {
    return prot_cache ? prot_cache->isProtected(design, timing, nid)
                      : abc_bridge::isProtectedOrClockOrTristateNet(design, timing, nid);
  };
  out_net = ieco::kInvalidId;
  ieco::NetId net_s = ieco::kInvalidId;
  ieco::NetId net_d1 = ieco::kInvalidId;
  ieco::NetId net_d0 = ieco::kInvalidId;
  uint32_t out_cnt = 0u;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    if (timing.isClockPin(p)) return false;
    const auto dir = design.pinDir(p);
    if (dir == ieco::PinDir::kInout) return false;
    const ieco::NetId n = design.pinNet(p);
    if (isNetProt(n)) {
      return false;
    }
    if (dir == ieco::PinDir::kOutput) {
      out_net = n;
      ++out_cnt;
    } else if (dir == ieco::PinDir::kInput) {
      const auto tn = design.pinTermName(p);
      if (tn == s_t) net_s = n;
      else if (tn == d1_t) net_d1 = n;
      else if (tn == d0_t) net_d0 = n;
    }
  }
  if (out_cnt != 1u || out_net == ieco::kInvalidId || net_s == ieco::kInvalidId ||
      net_d1 == ieco::kInvalidId || net_d0 == ieco::kInvalidId || net_d1 == net_d0) {
    return false;
  }
  auto isInvOf = [&](ieco::NetId maybe_inv_out, ieco::NetId src_net) -> bool {
    const ieco::PinId drv = design.netDriverPin(maybe_inv_out);
    if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) return false;
    const ieco::InstId di = design.pinInst(drv);
    if (di == ieco::kInvalidId || !design.isInstAlive(di)) return false;
    const auto* dci = candidates.info(design.instMaster(di));
    if (!dci || !dci->has_truth_table || dci->num_inputs != 1u || (dci->truth_table & 0x3u) != 0x1u) {
      return false;
    }
    for (ieco::PinId ip : design.instPins(di)) {
      if (design.isPinAlive(ip) && design.pinDir(ip) == ieco::PinDir::kInput) {
        return design.pinNet(ip) == src_net;
      }
    }
    return false;
  };
  if (isInvOf(net_d1, net_d0)) {
    // MUX(S, ~A, A) = A ^ S; MUXI(S, ~A, A) = ~(A ^ S).
    is_xnor = mux_inv;
    in_nets = {net_d0, net_s};
    return true;
  }
  if (isInvOf(net_d0, net_d1)) {
    // MUX(S, A, ~A) = ~(A ^ S); MUXI(S, A, ~A) = A ^ S.
    is_xnor = !mux_inv;
    in_nets = {net_d1, net_s};
    return true;
  }
  return false;
}

bool tryParityTreeRestructure(
    analysis::LocalConeEvaluator& eval, const analysis::TechDesignScale& scale,
    const CellCandidates& candidates, const ParityLibrary& plib, const ObstacleProjector& proj,
    const std::vector<AnalyzedSetupPath>& analyzed, const AndOrRestructureOptions& opts,
    AndOrRestructureResult& res, std::unordered_set<ieco::InstId>& tried_parity_roots,
    uint32_t& parity_trials, int64_t max_disp_dbu, uint32_t& candidate_seq) {
  const uint32_t max_parity_trials =
      std::max<uint32_t>(8u, std::min<uint32_t>(32u, opts.max_trials / 3u));
  if (!plib.valid() || parity_trials >= max_parity_trials) return false;
  auto& design = eval.design();
  auto& timing = eval.timing();
  auto* abacus = eval.abacus();
  if (!abacus || !abacus->active()) return false;

  const double d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));
  const double d_xor2 = std::max(1.5 * d_fo4, plib.xor2.delay_s);
  const double s_short = shortWireSlopeSecPerUm(scale, 15.0);
  const double dbu_per_um = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double dbu2_to_um2 = 1.0 / (dbu_per_um * dbu_per_um);

  for (const auto& ap : analyzed) {
    if (res.commits >= opts.max_commits || res.trials_evaluated >= opts.max_trials ||
        parity_trials >= max_parity_trials)
      return false;
    // Collect ordered combinational instances on this critical path.
    std::vector<ieco::InstId> path_insts;
    for (const auto& arc : ap.path.arcs) {
      if (arc.is_wire || arc.is_clock_to_q || !design.isPinAlive(arc.to)) continue;
      const ieco::InstId inst = design.pinInst(arc.to);
      if (inst != ieco::kInvalidId && (path_insts.empty() || path_insts.back() != inst)) {
        path_insts.push_back(inst);
      }
    }
    // Collect maximal contiguous parity runs along this critical path.
    // Also attack single-gate XOR3/XNOR3 (win_len=1, 3 leaves -> arrival-ordered
    // 2x XOR2/XNOR2, cutting 50-90ps per XOR3 with P=0 & dgates=+1!) and length-2 parity pairs
    // containing a XOR3/XNOR3 (win_len=2, 4-5 leaves, e.g. multiplier XOR3->XOR3 clusters!),
    // prioritized BEFORE longer pure-XOR2 chains.
    struct ParityRun {
      size_t beg = 0;
      size_t end = 0;
      bool has_xor3 = false;
    };
    std::vector<ParityRun> runs;
    for (size_t i = 0; i < path_insts.size(); ) {
      bool is_x = false;
      ieco::NetId on = ieco::kInvalidId;
      std::vector<ieco::NetId> ins;
      if (!classifyParityGate(design, timing, candidates, path_insts[i], is_x, on, ins)) {
        ++i;
        continue;
      }
      bool run_has_xor3 = (ins.size() == 3u);
      size_t j = i + 1;
      while (j < path_insts.size() &&
             classifyParityGate(design, timing, candidates, path_insts[j], is_x, on, ins)) {
        if (ins.size() == 3u) run_has_xor3 = true;
        ++j;
      }
      const size_t chain_len = j - i;
      if (chain_len >= 3u || run_has_xor3) {
        runs.push_back({i, j, run_has_xor3});
      }
      i = j;
    }
    // Prioritize XOR3/XNOR3-bearing runs first (highest delay gain per gate, zero bloat).
    std::stable_sort(runs.begin(), runs.end(), [](const ParityRun& a, const ParityRun& b) {
      return a.has_xor3 && !b.has_xor3;
    });

    for (const auto& run : runs) {
      const size_t run_beg = run.beg;
      const size_t run_end = run.end;
      const size_t chain_len = run_end - run_beg;

      // Try bounded critical-chain sub-windows [wa, wb]:
      // - For runs containing XOR3/XNOR3, allow win_len down to 1 (single XOR3 -> 2x XOR2) and 2
      //   (XOR3->XOR3 5-leaf arrival-balanced tree), as well as longer sub-windows up to 7.
      // - For pure XOR2/XNOR2 runs, require win_len >= 3 so tree depth actually decreases.
      const size_t min_win = run.has_xor3 ? 1u : 3u;
      const size_t max_win = std::min<size_t>(7u, chain_len);
      for (size_t win_len = max_win; win_len >= min_win; --win_len) {
        for (size_t wb = run_end - 1; wb + 1 >= run_beg + win_len; --wb) {
          const size_t wa = wb + 1 - win_len;
          const ieco::InstId root_inst = path_insts[wb];
          const uint64_t win_key =
              (static_cast<uint64_t>(path_insts[wa]) << 32) | static_cast<uint64_t>(root_inst);
          if (!tried_parity_roots.insert(static_cast<ieco::InstId>(win_key ^ (win_key >> 32) ^
                                                                   (win_len * 2654435761u)))
                   .second) {
            continue;
          }

          std::vector<ieco::InstId> S;
          std::unordered_set<ieco::InstId> S_set;
          for (size_t k = wa; k <= wb; ++k) {
            if (S_set.insert(path_insts[k]).second) S.push_back(path_insts[k]);
          }
          bool win_has_xor3 = false;
          for (ieco::InstId gi : S) {
            const auto* gci = candidates.info(design.instMaster(gi));
            if (gci && gci->num_inputs == 3u) win_has_xor3 = true;
          }
          if (S.size() < 3u && !win_has_xor3) continue;

          std::unordered_map<ieco::NetId, uint32_t> leaf_mult;
          std::vector<ieco::NetId> leaf_order;
          bool parity_inv = false;
          ieco::NetId root_out_net = ieco::kInvalidId;
          bool chain_valid = true;

          // Verify internal connectivity: only absorb nets driven by gates in S.
          std::unordered_set<ieco::NetId> s_out_nets;
          for (ieco::InstId gi : S) {
            bool gx = false;
            ieco::NetId gon = ieco::kInvalidId;
            std::vector<ieco::NetId> gins;
            if (!classifyParityGate(design, timing, candidates, gi, gx, gon, gins)) {
              chain_valid = false;
              break;
            }
            s_out_nets.insert(gon);
            if (gi == root_inst) root_out_net = gon;
          }
          if (!chain_valid || root_out_net == ieco::kInvalidId) continue;

          // Compute exact parity multiplicity of every leaf entering S via topological weight
          // propagation from root_inst down through S!
          std::unordered_map<ieco::InstId, uint32_t> gate_mult;
          gate_mult[root_inst] = 1u;
          // Reverse topological order along S (wb down to wa).
          for (size_t k = wb + 1; k-- > wa; ) {
            const ieco::InstId gi = path_insts[k];
            const uint32_t gm = gate_mult[gi];
            if (gm == 0u) continue;
            bool gx = false;
            ieco::NetId gon = ieco::kInvalidId;
            std::vector<ieco::NetId> gins;
            if (!classifyParityGate(design, timing, candidates, gi, gx, gon, gins)) {
              chain_valid = false;
              break;
            }
            if (gx && (gm & 1u)) parity_inv = !parity_inv;
            for (ieco::NetId inet : gins) {
              const ieco::PinId dp = design.netDriverPin(inet);
              const ieco::InstId di =
                  (dp != ieco::kInvalidId && design.isPinAlive(dp) && !design.pinIsIoPort(dp))
                      ? design.pinInst(dp)
                      : ieco::kInvalidId;
              if (di != ieco::kInvalidId && S_set.count(di)) {
                gate_mult[di] += gm;
              } else {
                if (leaf_mult.find(inet) == leaf_mult.end()) leaf_order.push_back(inet);
                leaf_mult[inet] += gm;
              }
            }
          }
          if (!chain_valid) continue;

          // Cancel even-multiplicity leaves (x ^ x = 0) and build active unique leaf list.
          std::vector<ieco::NetId> active_leaves;
          for (ieco::NetId ln : leaf_order) {
            if ((leaf_mult[ln] & 1u) != 0u) active_leaves.push_back(ln);
          }
          const size_t min_leaves = win_has_xor3 ? 3u : 4u;
          if (active_leaves.size() < min_leaves || active_leaves.size() > 16u) continue;

          // Minimax-Huffman arrival-aware balanced XOR/XNOR tree construction.
          struct HeapNode {
            double est_arr_s = 0.0;
            double arr_s = 0.0;
            ieco::PointDbu loc{0, 0};
            uint32_t sig = 0;
            bool operator>(const HeapNode& o) const {
              return est_arr_s != o.est_arr_s ? est_arr_s > o.est_arr_s : sig > o.sig;
            }
          };

          const ieco::PointDbu root_loc = design.instLocation(root_inst);
          ieco::MappedCone mapped;
          mapped.name_prefix = "a2_parity_" + std::to_string(++candidate_seq);
          mapped.input_nets = active_leaves;
          mapped.output_nets = {root_out_net};

          std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> pq;
          bool leaves_ok = true;
          for (uint32_t li = 0; li < active_leaves.size(); ++li) {
            const ieco::PinId dp = design.netDriverPin(active_leaves[li]);
            if (dp == ieco::kInvalidId || !design.isPinAlive(dp)) {
              leaves_ok = false;
              break;
            }
            const float ar = timing.pinArrival(dp, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const float af = timing.pinArrival(dp, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
            const double arr = std::max(std::isfinite(ar) ? double(ar) : -1e30,
                                        std::isfinite(af) ? double(af) : -1e30);
            if (!std::isfinite(arr) || arr < -1e20) {
              leaves_ok = false;
              break;
            }
            const ieco::PointDbu lloc = design.pinLocation(dp);
            const double dist_um =
                (std::abs(double(lloc.x - root_loc.x)) + std::abs(double(lloc.y - root_loc.y))) /
                dbu_per_um;
            pq.push({arr + s_short * dist_um, arr, lloc, li});
          }
          if (!leaves_ok || pq.size() < min_leaves) continue;

          const uint32_t num_pis = static_cast<uint32_t>(active_leaves.size());
          while (pq.size() > 1u) {
            const auto a = pq.top();
            pq.pop();
            const auto b = pq.top();
            pq.pop();
            const bool is_root = pq.empty();
            const ParityMasterChoice& mc = (is_root && parity_inv) ? plib.xnor2 : plib.xor2;
            const ieco::PointDbu raw_loc{
                static_cast<int32_t>((int64_t(a.loc.x) + b.loc.x + root_loc.x) / 3),
                static_cast<int32_t>((int64_t(a.loc.y) + b.loc.y + root_loc.y) / 3)};
            const ieco::PointDbu placed_loc = proj.project(raw_loc, mc.width_dbu, mc.height_dbu);

            ieco::MappedConeNode mnode;
            mnode.master = mc.master;
            mnode.location = placed_loc;
            mnode.name_hint = mapped.name_prefix + "_g" + std::to_string(mapped.nodes.size());
            mnode.output_port_name = mc.out_term;
            mnode.input_connections.emplace_back(mc.in_terms[0], a.sig);
            mnode.input_connections.emplace_back(mc.in_terms[1], b.sig);
            const uint32_t sig = num_pis + static_cast<uint32_t>(mapped.nodes.size());
            mapped.nodes.push_back(std::move(mnode));

            const double da_um = (std::abs(double(a.loc.x - placed_loc.x)) +
                                  std::abs(double(a.loc.y - placed_loc.y))) / dbu_per_um;
            const double db_um = (std::abs(double(b.loc.x - placed_loc.x)) +
                                  std::abs(double(b.loc.y - placed_loc.y))) / dbu_per_um;
            const double new_arr =
                std::max(a.arr_s + s_short * da_um, b.arr_s + s_short * db_um) + d_xor2;
            const double d_root = (std::abs(double(placed_loc.x - root_loc.x)) +
                                   std::abs(double(placed_loc.y - root_loc.y))) / dbu_per_um;
            pq.push({new_arr + s_short * d_root, new_arr, placed_loc, sig});
          }
          if (pq.empty() || mapped.nodes.empty()) continue;
          mapped.output_driver_signals = {pq.top().sig};

          const ReplacementPlan plan =
              buildReplacementPlan(design, S, root_inst, mapped, opts.max_preserved_dup_gates);
          if (!plan.valid) continue;
          const int32_t est_gate_delta =
              static_cast<int32_t>(mapped.nodes.size()) -
              static_cast<int32_t>(plan.delete_insts.size());
          if (est_gate_delta > opts.max_net_gate_growth) continue;

          // Area budget pre-check.
          double old_del_area_dbu2 = 0.0;
          for (ieco::InstId di : plan.delete_insts) {
            old_del_area_dbu2 +=
                static_cast<double>(design.masterSize(design.instMaster(di)).area());
          }
          double new_est_area_dbu2 = 0.0;
          for (const auto& mn : mapped.nodes) {
            new_est_area_dbu2 += static_cast<double>(design.masterSize(mn.master).area());
          }
          const double est_da_um2 = (new_est_area_dbu2 - old_del_area_dbu2) * dbu2_to_um2;
          if ((opts.use_area_budget || opts.max_area_growth_um2 > 0.0) &&
              res.net_area_delta_um2 + est_da_um2 > opts.max_area_growth_um2) {
            continue;
          }

          // Build golden reference BEFORE splicing (exact truth table if <=10 PIs, else ABC AIG CEC).
          const bool use_tt = (plan.raw_boundary_pis.size() <= 10u);
          TruthTableVec golden_tt;
          abc::Abc_Ntk_t* golden_aig = nullptr;
          if (use_tt) {
            if (!evalLiveSubcircuitTruthTable(design, timing, plan.raw_boundary_pis,
                                              plan.output_net, S, golden_tt)) {
              continue;
            }
          } else {
            abc_bridge::ExtractedCone golden_cone;
            golden_cone.cone_insts = S;
            golden_cone.pi_nets = plan.raw_boundary_pis;
            golden_cone.po_nets = {plan.output_net};
            std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
            abc_bridge::ensureAbcStarted();
            golden_aig = abc_bridge::extractConeToAbcAigLocked(design, timing, golden_cone);
            if (!golden_aig) continue;
          }
          struct ParityGoldenGuard {
            abc::Abc_Ntk_t*& ptr;
            ~ParityGoldenGuard() {
              if (ptr) {
                std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
                abc_bridge::deleteAbcNtkLocked(ptr);
              }
            }
          } parity_golden_guard{golden_aig};

          // Collect watched pins (target capture pin + external fanout pins of root_out_net;
          // NEVER watch internal pins of deleted gates in plan.delete_insts!) & original nets.
          std::vector<ieco::NetId> orig_nets;
          std::unordered_set<ieco::NetId> orig_net_set;
          std::vector<ieco::PinId> watched;
          std::unordered_set<ieco::PinId> w_seen;
          auto addWatch = [&](ieco::PinId p) {
            if (p != ieco::kInvalidId && design.isPinAlive(p) && w_seen.insert(p).second) {
              watched.push_back(p);
            }
          };
          addWatch(ap.path.capture_data_pin);
          const ieco::PinId root_drv_pin = design.netDriverPin(root_out_net);
          for (ieco::PinId sp : design.netPins(root_out_net)) {
            if (sp != root_drv_pin && design.isPinAlive(sp)) addWatch(sp);
          }
          for (ieco::InstId vi : S) {
            for (ieco::PinId p : design.instPins(vi)) {
              if (!design.isPinAlive(p)) continue;
              const ieco::NetId n = design.pinNet(p);
              if (n != ieco::kInvalidId && orig_net_set.insert(n).second) orig_nets.push_back(n);
            }
          }

          const int32_t dens_half_w = std::max<int32_t>(6 * scale.row_h_dbu, 1);
          double pre_local_dens = abacus->localDensityAt(root_loc.x, root_loc.y, dens_half_w, 3);
          for (ieco::InstId di : plan.delete_insts) {
            const auto dl = design.instLocation(di);
            pre_local_dens =
                std::max(pre_local_dens, abacus->localDensityAt(dl.x, dl.y, dens_half_w, 3));
          }
          const auto base = eval.measureAuthoritativeBaseline(watched, orig_nets);
          if (!base.validity.ok(opts.check_hold)) continue;
          const float base_target_slk =
              timing.pinWorstSlack(ap.path.capture_data_pin, ieco::CornerMode::kLate);

          if (res.trials_evaluated >= opts.max_trials || parity_trials >= max_parity_trials)
            return false;
          ++res.trials_evaluated;
          ++parity_trials;

          bool committed = false;
          {
            analysis::LocalConeEvaluator::TrialScope trial(eval, S, orig_nets);
            for (ieco::InstId vi : S) trial.trackAllIncidentOriginalNets(vi);
            bool ok = true;
            bool failed_abacus = false;
            for (ieco::InstId di : plan.delete_insts) {
              if (!abacus->removeCell(di)) {
                ok = false;
                failed_abacus = true;
                break;
              }
            }
            ieco::ConeEdit edit;
            if (ok) {
              edit = design.replaceCone(plan.delete_insts, mapped);
              if (!edit.ok) ok = false;
            }
            if (ok) {
              for (ieco::NetId cn : edit.created_nets) trial.trackCreatedNet(cn);
              for (ieco::InstId ci : edit.created_insts) {
                const auto loc = design.instLocation(ci);
                if (!abacus->insertCell(ci, loc.x, loc.y)) {
                  ok = false;
                  failed_abacus = true;
                  break;
                }
              }
            }
            if (ok) {
              for (ieco::InstId pi : abacus->pendingInsts()) trial.trackAllIncidentOriginalNets(pi);
              if (!trial.flushAbacusMoves(nullptr, max_disp_dbu)) {
                ok = false;
                failed_abacus = true;
              }
            }
            std::vector<ieco::NetId> aff_nets = orig_nets;
            std::unordered_set<ieco::NetId> aff_set(orig_nets.begin(), orig_nets.end());
            auto addAff = [&](ieco::NetId n) {
              if (n != ieco::kInvalidId && design.isNetAlive(n) && aff_set.insert(n).second) {
                aff_nets.push_back(n);
              }
            };
            if (ok) {
              for (ieco::NetId cn : edit.created_nets) addAff(cn);
              ok = sizeResynWindow(eval, trial, candidates, edit.created_insts, aff_nets,
                                   max_disp_dbu, failed_abacus);
            }
            if (failed_abacus) {
              ++res.rejected_legal;
              ++res.rejected_leg_abacus;
            } else if (ok) {
              if (!abacus->verifyTouchedSubrows() || trial.maxAbacusDisplacementDbu() > max_disp_dbu ||
                  trial.movedAbacusInstCount() > opts.max_moved_old_insts) {
                ++res.rejected_legal;
                ok = false;
              } else {
                const double dens_floor = std::max(opts.max_local_density, 0.96);
                const double dens_allow =
                    std::min(1.0 + 1e-6, std::max(dens_floor, pre_local_dens + 0.04));
                for (ieco::InstId ci : edit.created_insts) {
                  if (!design.isInstAlive(ci)) continue;
                  const auto loc = design.instLocation(ci);
                  const double post_dens = abacus->localDensityAt(loc.x, loc.y, dens_half_w, 3);
                  if (post_dens > dens_allow && post_dens > pre_local_dens + 0.02) {
                    ++res.rejected_legal;
                    ++res.rejected_leg_dens;
                    ok = false;
                    break;
                  }
                }
              }
            }
            // Live post-splice formal equivalence verification (100% CEC).
            if (ok) {
              std::vector<ieco::InstId> live_union;
              for (ieco::InstId pi : plan.preserved_insts) {
                if (design.isInstAlive(pi)) live_union.push_back(pi);
              }
              for (ieco::InstId ci : edit.created_insts) {
                if (design.isInstAlive(ci)) live_union.push_back(ci);
              }
              bool eq_ok = false;
              if (use_tt) {
                TruthTableVec live_tt;
                eq_ok = evalLiveSubcircuitTruthTable(design, timing, plan.raw_boundary_pis,
                                                     plan.output_net, live_union, live_tt) &&
                        (live_tt == golden_tt);
              } else {
                std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
                eq_ok = abc_bridge::verifyLiveSubcircuitEquivalenceLocked(
                    design, timing, plan.raw_boundary_pis, {&plan.output_net, 1}, live_union,
                    golden_aig, nullptr);
              }
              if (!eq_ok) {
                ++res.rejected_equiv;
                ok = false;
              }
            }
            if (ok) {
              for (ieco::InstId ci : edit.created_insts) {
                if (!design.isInstAlive(ci)) continue;
                for (ieco::PinId p : design.instPins(ci)) {
                  if (design.isPinAlive(p)) addAff(design.pinNet(p));
                }
              }
              // Wave 2A-4: Two-stage exact gate — fast kLocalProjection screen first, escalating
              // ONLY passing candidates to authoritative kFullIncremental before commit!
              const auto fast = trial.evaluateTrial(watched, aff_nets);
              const bool fast_drv_ok =
                  fast.validity.ok(opts.check_hold) &&
                  fast.global_slew_vios <= base.global_slew_vios &&
                  fast.global_cap_vios <= base.global_cap_vios &&
                  fast.global_fanout_vios <= base.global_fanout_vios;
              const bool fast_hold_ok =
                  !opts.check_hold ||
                  (fast.global_hold_wns >=
                       std::min(base.global_hold_wns, opts.hold_margin_s) - 3e-12f &&
                   fast.global_hold_tns >= base.global_hold_tns - 10e-12f);
              const float fd_wns = fast.global_wns - base.global_wns;
              const float fd_tns = fast.global_tns - base.global_tns;
              const float fd_tgt =
                  timing.pinWorstSlack(ap.path.capture_data_pin, ieco::CornerMode::kLate) -
                  base_target_slk;
              const bool fast_side_ok =
                  fast.cone_worst_slack >= std::min(base.cone_worst_slack, 0.0f) - 5e-12f;
              const float fast_tns_tol = std::max(5e-12f, 0.5f * std::max(0.0f, fd_wns)) + 10e-12f;
              const bool fast_win =
                  (fd_wns >= 2e-12f && fd_tns >= -fast_tns_tol && fd_tgt >= -3e-12f &&
                   fast_side_ok) ||
                  (fd_wns >= -3e-12f && fd_tns >= -15e-12f && fd_tgt >= 12e-12f && fast_side_ok);
              if (!fast_drv_ok || !fast_hold_ok) {
                ++res.rejected_drv_hold;
                ok = false;
              } else if (!fast_win) {
                ++res.rejected_timing;
                ok = false;
              } else {
                const auto after = trial.evaluateFullIncremental(watched, aff_nets);
                const bool valid_ok =
                    after.validity.ok(opts.check_hold) && after.validity.requireds_complete &&
                    after.validity.drv_complete &&
                    after.validity.measured_setup_endpoints ==
                        base.validity.measured_setup_endpoints &&
                    (!opts.check_hold || after.validity.measured_hold_endpoints ==
                                             base.validity.measured_hold_endpoints);
                const bool drv_ok =
                    after.global_slew_vios <= base.global_slew_vios &&
                    after.global_cap_vios <= base.global_cap_vios &&
                    after.global_fanout_vios <= base.global_fanout_vios;
                const bool hold_ok =
                    !opts.check_hold ||
                    (after.global_hold_wns >= std::min(base.global_hold_wns, opts.hold_margin_s) &&
                     after.global_hold_tns >= base.global_hold_tns);
                const float d_wns = after.global_wns - base.global_wns;
                const float d_tns = after.global_tns - base.global_tns;
                const float d_tgt =
                    timing.pinWorstSlack(ap.path.capture_data_pin, ieco::CornerMode::kLate) -
                    base_target_slk;
                const bool side_ok =
                    after.cone_worst_slack >= std::min(base.cone_worst_slack, 0.0f) - 2e-12f;
                const float tns_tol = std::max(5e-12f, 0.5f * std::max(0.0f, d_wns));
                const bool win =
                    (d_wns >= 5e-12f && d_tns >= -tns_tol && d_tgt >= 0.0f && side_ok) ||
                    (d_wns >= 0.0f && d_tns >= -5e-12f && d_tgt >= 15e-12f && side_ok);
                if (!valid_ok || !drv_ok || !hold_ok) {
                  ++res.rejected_drv_hold;
                  ok = false;
                } else if (!win) {
                  ++res.rejected_timing;
                  ok = false;
                } else {
                  double actual_new_area = 0.0;
                  for (ieco::InstId ci : edit.created_insts) {
                    if (design.isInstAlive(ci)) {
                      actual_new_area +=
                          static_cast<double>(design.masterSize(design.instMaster(ci)).area());
                    }
                  }
                  const double actual_da_um2 = (actual_new_area - old_del_area_dbu2) * dbu2_to_um2;
                  trial.commit();
                  res.commits += 1;
                  res.parity_commits += 1;
                  res.net_gate_delta +=
                      static_cast<int32_t>(edit.created_insts.size()) -
                      static_cast<int32_t>(plan.delete_insts.size());
                  res.net_area_delta_um2 += actual_da_um2;
                  res.wns_after_s = after.global_wns;
                  res.tns_after_s = after.global_tns;
                  committed = true;
                  std::clog << "[iECO-PARITY-RESTRUCT] leaves=" << active_leaves.size()
                            << " win=" << win_len << "/" << chain_len
                            << " del=" << plan.delete_insts.size()
                            << " pres=" << plan.preserved_insts.size()
                            << " new=" << edit.created_insts.size()
                            << " wns=" << (base.global_wns * 1e12f) << "->"
                            << (after.global_wns * 1e12f) << "ps"
                            << " tgt_gain=" << (d_tgt * 1e12f) << "ps\n";
                }
              }
            }
            if (!committed) trial.rollback();
          }
          if (!committed) {
            timing.reconcileReclaimedSlots();
          } else {
            timing.updateIncremental();
            return true;
          }
        }
      }
    }
  }
  return false;
}

}  // namespace

// =============================================================================
// Public API Implementations
// =============================================================================

std::vector<AnalyzedSetupPath> analyzeSetupPathsWithNmf(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::TechDesignScale& scale, uint32_t max_paths, bool include_non_violating) {
  std::vector<AnalyzedSetupPath> result;
  if (!design.isAttached() || !timing.isAttached() || max_paths == 0) return result;

  auto paths = timing.findSetupDataPaths(max_paths, include_non_violating);
  if (paths.empty()) return result;

  const int dbu_per_um = std::max(1, design.dbuPerMicron());
  const double row_um =
      static_cast<double>(std::max(1, scale.row_h_dbu)) / std::max(1, scale.dbu_per_micron);
  const double reg_floor_um = std::max(4.0 * row_um, 8.0);
  const double c_ideal_s_per_um = idealBufferedWireDelayPerUmSec(scale);
  const double d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));

  result.reserve(paths.size());
  for (size_t pi = 0; pi < paths.size(); ++pi) {
    AnalyzedSetupPath ap;
    ap.path = std::move(paths[pi]);
    const auto& arcs = ap.path.arcs;
    if (arcs.empty()) {
      result.push_back(std::move(ap));
      continue;
    }

    // Build prefix sums of Manhattan distance and derated delay along arcs
    const size_t M = arcs.size();
    std::vector<ieco::PointDbu> pts(M + 1);
    std::vector<double> cum_dist(M + 1, 0.0);
    std::vector<double> cum_delay(M + 1, 0.0);
    pts[0] = design.pinLocation(arcs[0].from);
    for (size_t i = 0; i < M; ++i) {
      pts[i + 1] = design.pinLocation(arcs[i].to);
      cum_dist[i + 1] = cum_dist[i] + distManhattanUm(pts[i], pts[i + 1], dbu_per_um);
      cum_delay[i + 1] = cum_delay[i] + std::max(0.0, arcs[i].derated_delay_s);
    }

    // Evaluate all 2..5-hop subsegments in O(K_hop * |P|)
    const double slack_mag_fo4 = std::max(0.0, -ap.path.slack_s) / d_fo4;
    double best_score = -1.0;
    for (size_t s = 0; s < M; ++s) {
      for (size_t hops = 2; hops <= 5 && s + hops <= M; ++hops) {
        const size_t e = s + hops;  // exclusive end point index
        const double path_d = cum_dist[e] - cum_dist[s];
        const double direct_d = distManhattanUm(pts[s], pts[e], dbu_per_um);
        double nmf_raw = 1.0;
        double nmf_reg = 1.0;
        if (direct_d <= 1e-6) {
          if (path_d > 1e-6) {
            nmf_raw = std::numeric_limits<double>::infinity();
            nmf_reg = 1.0 + path_d / reg_floor_um;
          }
        } else {
          nmf_raw = path_d / direct_d;
          nmf_reg = (path_d + reg_floor_um) / (direct_d + reg_floor_um);
        }

        const double act_delay = cum_delay[e] - cum_delay[s];
        const double ideal_delay = direct_d * c_ideal_s_per_um;
        const double excess_delay_fo4 = std::max(0.0, act_delay - ideal_delay) / d_fo4;
        const double score =
            (1.0 + slack_mag_fo4) * (0.65 * std::max(1.0, nmf_reg) + 0.35 * excess_delay_fo4);

        if (nmf_raw > ap.worst_nmf_raw) ap.worst_nmf_raw = nmf_raw;
        if (nmf_reg > ap.worst_nmf_reg) ap.worst_nmf_reg = nmf_reg;
        if (score > best_score) {
          best_score = score;
          ap.has_segment = true;
          ap.best_segment.path_index = pi;
          ap.best_segment.start_arc_idx = s;
          ap.best_segment.end_arc_idx = e - 1;
          ap.best_segment.cum_manhattan_um = path_d;
          ap.best_segment.direct_manhattan_um = direct_d;
          ap.best_segment.nmf_raw = nmf_raw;
          ap.best_segment.nmf_reg = nmf_reg;
          ap.best_segment.actual_delay_s = act_delay;
          ap.best_segment.ideal_buf_delay_s = ideal_delay;
          ap.best_segment.slack_s = ap.path.slack_s;
          ap.best_segment.priority_score = score;
          const size_t mid_idx = s + hops / 2;
          ap.best_segment.pivot_inst = design.pinInst(arcs[mid_idx].to);
        }
      }
    }
    ap.priority_score = std::max(slack_mag_fo4, best_score);
    result.push_back(std::move(ap));
  }

  // Sort by severity (worst slack first, boosted by regularized NMF anomaly)
  std::sort(result.begin(), result.end(), [](const AnalyzedSetupPath& a, const AnalyzedSetupPath& b) {
    // Primary: strongly violating paths first; tie/near-tie broken by NMF priority_score
    const double raw_a = (-a.path.slack_s * 1e12) + 8.0 * std::max(0.0, a.worst_nmf_reg - 1.0);
    const double raw_b = (-b.path.slack_s * 1e12) + 8.0 * std::max(0.0, b.worst_nmf_reg - 1.0);
    const double score_a = std::isfinite(raw_a) ? raw_a : -1e30;
    const double score_b = std::isfinite(raw_b) ? raw_b : -1e30;
    if (score_a != score_b) return score_a > score_b;
    const float sa = std::isfinite(a.path.slack_s) ? a.path.slack_s : 1e30f;
    const float sb = std::isfinite(b.path.slack_s) ? b.path.slack_s : 1e30f;
    if (sa != sb) return sa < sb;
    const ieco::PinId ep_a = a.path.arcs.empty() ? ieco::kInvalidId : a.path.arcs.back().to;
    const ieco::PinId ep_b = b.path.arcs.empty() ? ieco::kInvalidId : b.path.arcs.back().to;
    if (ep_a != ep_b) return ep_a < ep_b;
    return a.best_segment.path_index < b.best_segment.path_index;
  });
  return result;
}

BonnTreeSolution buildMinimaxHuffmanTree(const std::vector<double>& adj_arr_units, BonnLogicOp op) {
  BonnTreeSolution sol;
  if (adj_arr_units.empty() || (op != BonnLogicOp::kAnd && op != BonnLogicOp::kOr)) return sol;
  const size_t m = adj_arr_units.size();
  sol.nodes.reserve(2 * m);
  std::vector<int> leaves;
  leaves.reserve(m);
  for (size_t i = 0; i < m; ++i) {
    BonnTreeNode n;
    n.op = BonnLogicOp::kLeaf;
    n.leaf_index = static_cast<int>(i);
    n.est_arr_units = adj_arr_units[i];
    leaves.push_back(static_cast<int>(sol.nodes.size()));
    sol.nodes.push_back(n);
  }
  sol.root = foldMinimaxHuffmanNodes(sol.nodes, leaves, op);
  sol.cont_delay_units = sol.nodes[sol.root].est_arr_units;
  sol.int_delay_units = static_cast<int>(std::ceil(sol.cont_delay_units));
  sol.binary_gate_count = (m > 0) ? static_cast<uint32_t>(m - 1) : 0u;
  sol.valid = true;
  return sol;
}

std::vector<BonnTreeSolution> solveBonnLogicAndOrDp(const std::vector<double>& adj_arr_units,
                                                    bool root_is_or, const BonnDpOptions& opts) {
  std::vector<BonnTreeSolution> solutions;
  const size_t m_sz = adj_arr_units.size();
  if (m_sz < 2 || m_sz > 14) return solutions;
  const int m = static_cast<int>(m_sz);

  // Conservative integerization (BonnLogic integer delay model with overflow-safe clamping):
  // Clamp spread to <= 48 gate delays (max tree depth <= 13 << 48, so weights < 2^65 << 2^128).
  double a_min = adj_arr_units[0];
  for (double v : adj_arr_units) a_min = std::min(a_min, v);
  std::vector<int> q(m, 0);
  int q_max = 0;
  for (int idx = 0; idx < m; ++idx) {
    const double shifted = std::max(0.0, adj_arr_units[idx] - a_min);
    q[idx] = static_cast<int>(std::ceil(shifted - 1e-12));
    q_max = std::max(q_max, q[idx]);
  }
  if (q_max > 48) {
    const int floor_shift = q_max - 48;
    for (int idx = 0; idx < m; ++idx) {
      q[idx] = std::max(0, q[idx] - floor_shift);
    }
  }

  // Enumerate all valid inclusive triples (i, j, k): 0 <= i <= j <= k < m, (j - i) % 2 == 0.
  // For m = 14 this produces exactly 308 valid states!
  std::array<std::array<std::array<int, 15>, 15>, 15> state_id{};
  for (auto& a : state_id)
    for (auto& b : a) b.fill(-1);

  std::vector<DpStateTable> states;
  states.reserve(320);
  std::vector<std::vector<int>> by_len(m + 1);
  for (int i = 0; i < m; ++i) {
    for (int j = i; j < m; j += 2) {
      for (int k = j; k < m; ++k) {
        const int ell = (j - i) / 2 + (k - j) + 1;
        const int sid = static_cast<int>(states.size());
        state_id[i][j][k] = sid;
        DpStateTable st;
        st.i = static_cast<uint8_t>(i);
        st.j = static_cast<uint8_t>(j);
        st.k = static_cast<uint8_t>(k);
        states.push_back(std::move(st));
        by_len[ell].push_back(sid);
      }
    }
  }

  // Fill DP bottom-up by effective leaf count ell = 1 .. m
  for (int ell = 1; ell <= m; ++ell) {
    for (int sid : by_len[ell]) {
      auto& st = states[sid];
      const int i = st.i;
      const int j = st.j;
      const int k = st.k;

      // Base cases: k - j <= 1
      if (k - j <= 1) {
        if (i == j && k == j) {
          DpEntry e;
          e.root_op = BonnLogicOp::kLeaf;
          e.weight = pow2U128(q[i]);
          e.delay = q[i];
          e.size_bin = 0;
          e.split_kind = DpSplitKind::kLeaf;
          e.i = st.i;
          e.j = st.j;
          e.k = st.k;
          st.and_front.push_back(e);
        } else {
          u128 w = 0;
          uint32_t cnt = 0;
          for (int p = i; p <= j; p += 2) {
            w += pow2U128(q[p]);
            ++cnt;
          }
          if (k == j + 1) {
            w += pow2U128(q[k]);
            ++cnt;
          }
          DpEntry e;
          e.root_op = BonnLogicOp::kAnd;
          e.weight = w;
          e.delay = ceilLog2U128(w);
          e.size_bin = cnt - 1;
          e.split_kind = DpSplitKind::kBaseAnd;
          e.i = st.i;
          e.j = st.j;
          e.k = st.k;
          st.and_front.push_back(e);
        }
        continue;
      }

      // Inductive splits for k - j >= 2:
      // Split (6) [OR-rooted]: phi_{i,j,k} = phi_{i,j,j+2*lam-1} OR phi_{i,j+2*lam,k}
      // for 1 <= lam <= (k - j) / 2
      const int max_lam6 = (k - j) / 2;
      for (int lam = 1; lam <= max_lam6; ++lam) {
        const int l_sid = state_id[i][j][j + 2 * lam - 1];
        const int r_sid = state_id[i][j + 2 * lam][k];
        if (l_sid < 0 || r_sid < 0) continue;
        const auto& ls = states[l_sid];
        const auto& rs = states[r_sid];
        for (uint8_t lf = 0; lf < 2; ++lf) {
          const auto& lvec = (lf == 0) ? ls.and_front : ls.or_front;
          for (uint16_t li = 0; li < lvec.size(); ++li) {
            const u128 fl = mergeContribution(lvec[li], /*dual=*/false, BonnLogicOp::kOr);
            for (uint8_t rf = 0; rf < 2; ++rf) {
              const auto& rvec = (rf == 0) ? rs.and_front : rs.or_front;
              for (uint16_t ri = 0; ri < rvec.size(); ++ri) {
                const u128 fr = mergeContribution(rvec[ri], /*dual=*/false, BonnLogicOp::kOr);
                DpEntry e;
                e.root_op = BonnLogicOp::kOr;
                e.weight = fl + fr;
                e.delay = ceilLog2U128(e.weight);
                e.size_bin = lvec[li].size_bin + rvec[ri].size_bin + 1u;
                e.split_kind = DpSplitKind::kSplit6Or;
                e.i = st.i;
                e.j = st.j;
                e.k = st.k;
                e.lambda = static_cast<uint8_t>(lam);
                e.left_state = l_sid;
                e.left_front = lf;
                e.left_idx = li;
                e.right_state = r_sid;
                e.right_front = rf;
                e.right_idx = ri;
                st.or_front.push_back(e);
              }
            }
          }
        }
      }

      // Split (7) [AND-rooted, RIGHT CHILD DUALIZED]:
      // phi_{i,j,k} = phi_{i,j,j+2*lam} AND Dual(phi_{j+1,j+2*lam+1,k})
      // for 0 <= lam <= (k - j - 1) / 2
      const int max_lam7 = (k - j - 1) / 2;
      for (int lam = 0; lam <= max_lam7; ++lam) {
        const int l_sid = state_id[i][j][j + 2 * lam];
        const int r_sid = state_id[j + 1][j + 2 * lam + 1][k];
        if (l_sid < 0 || r_sid < 0) continue;
        const auto& ls = states[l_sid];
        const auto& rs = states[r_sid];
        for (uint8_t lf = 0; lf < 2; ++lf) {
          const auto& lvec = (lf == 0) ? ls.and_front : ls.or_front;
          for (uint16_t li = 0; li < lvec.size(); ++li) {
            const u128 fl = mergeContribution(lvec[li], /*dual=*/false, BonnLogicOp::kAnd);
            for (uint8_t rf = 0; rf < 2; ++rf) {
              const auto& rvec = (rf == 0) ? rs.and_front : rs.or_front;
              for (uint16_t ri = 0; ri < rvec.size(); ++ri) {
                const u128 fr = mergeContribution(rvec[ri], /*dual=*/true, BonnLogicOp::kAnd);
                DpEntry e;
                e.root_op = BonnLogicOp::kAnd;
                e.weight = fl + fr;
                e.delay = ceilLog2U128(e.weight);
                e.size_bin = lvec[li].size_bin + rvec[ri].size_bin + 1u;
                e.split_kind = DpSplitKind::kSplit7And;
                e.i = st.i;
                e.j = st.j;
                e.k = st.k;
                e.lambda = static_cast<uint8_t>(lam);
                e.left_state = l_sid;
                e.left_front = lf;
                e.left_idx = li;
                e.right_state = r_sid;
                e.right_front = rf;
                e.right_idx = ri;
                st.and_front.push_back(e);
              }
            }
          }
        }
      }

      pruneExactPareto(st.and_front, opts.max_frontier_size);
      pruneExactPareto(st.or_front, opts.max_frontier_size);
    }
  }

  // Collect final Pareto solutions at state (0, 0, m - 1) across both roots
  const int final_sid = state_id[0][0][m - 1];
  if (final_sid < 0) return solutions;
  std::vector<DpEntry> final_pool;
  final_pool.insert(final_pool.end(), states[final_sid].and_front.begin(),
                    states[final_sid].and_front.end());
  final_pool.insert(final_pool.end(), states[final_sid].or_front.begin(),
                    states[final_sid].or_front.end());
  pruneExactPareto(final_pool, opts.max_returned_solutions);

  for (const auto& entry : final_pool) {
    BonnTreeSolution sol;
    sol.int_delay_units = entry.delay;
    sol.binary_gate_count = entry.size_bin;
    sol.root = materializeDpEntry(states, entry, /*apply_dual=*/root_is_or, adj_arr_units, sol.nodes);
    if (sol.root >= 0) {
      sol.cont_delay_units = sol.nodes[sol.root].est_arr_units;
      sol.valid = true;
      solutions.push_back(std::move(sol));
    }
  }

  // Re-rank by exact continuous physical minimax-Huffman arrival (tie-break by smaller gate count)
  std::sort(solutions.begin(), solutions.end(),
            [](const BonnTreeSolution& a, const BonnTreeSolution& b) {
              const double da = std::isfinite(a.cont_delay_units) ? a.cont_delay_units : 1e30;
              const double db = std::isfinite(b.cont_delay_units) ? b.cont_delay_units : 1e30;
              if (da != db) return da < db;
              return a.binary_gate_count < b.binary_gate_count;
            });
  return solutions;
}

bool evalBonnTreeSolution(const BonnTreeSolution& sol, uint32_t leaf_mask) {
  if (!sol.valid || sol.root < 0) return false;
  auto rec = [&](auto& self, int idx) -> bool {
    const auto& n = sol.nodes[idx];
    if (n.op == BonnLogicOp::kLeaf) return ((leaf_mask >> n.leaf_index) & 1u) != 0;
    const bool l = self(self, n.left);
    const bool r = self(self, n.right);
    return (n.op == BonnLogicOp::kAnd) ? (l && r) : (l || r);
  };
  return rec(rec, sol.root);
}

bool evalAlternatingPath(uint32_t m, bool root_is_or, uint32_t leaf_mask) {
  if (m == 0) return false;
  bool val = ((leaf_mask >> (m - 1)) & 1u) != 0;
  for (int i = static_cast<int>(m) - 2; i >= 0; --i) {
    const bool leaf_i = ((leaf_mask >> i) & 1u) != 0;
    // Level i: when root_is_or==false, even i is AND, odd i is OR.
    const bool is_or_level = ((i & 1) != 0) ^ root_is_or;
    val = is_or_level ? (leaf_i || val) : (leaf_i && val);
  }
  return val;
}

AndOrRestructureResult runAndOrPathRestructurer(analysis::LocalConeEvaluator& eval,
                                                const analysis::TechDesignScale& scale,
                                                const CellCandidates& candidates,
                                                const AndOrRestructureOptions& opts) {
  AndOrRestructureResult res;
  const auto t0 = Clock::now();

  auto& design = eval.design();
  auto& timing = eval.timing();
  auto* abacus = eval.abacus();
  if (!design.isAttached() || !timing.isAttached() || !abacus || !abacus->active()) {
    return res;
  }

  // Ensure any initial pending Abacus moves are flushed before freezing baseline
  if (!abacus->pendingInsts().empty()) {
    std::vector<ieco::InstId> init_moved;
    abacus->applyPendingToDb(&init_moved);
    if (!init_moved.empty()) {
      std::unordered_set<ieco::NetId> dirty;
      for (ieco::InstId m : init_moved) {
        if (!design.isInstAlive(m)) continue;
        for (ieco::PinId p : design.instPins(m)) {
          if (design.isPinAlive(p) && design.pinNet(p) != ieco::kInvalidId) {
            dirty.insert(design.pinNet(p));
          }
        }
      }
      std::vector<ieco::NetId> dv_nets(dirty.begin(), dirty.end());
      eval.refreshLocalNets(dv_nets, /*update_timing=*/true);
    }
  }

  const auto init_base = eval.measureAuthoritativeBaseline({}, {});
  res.wns_before_s = init_base.global_wns;
  res.tns_before_s = init_base.global_tns;
  res.wns_after_s = init_base.global_wns;
  res.tns_after_s = init_base.global_tns;

  if (!opts.allow_non_violating_push && init_base.global_wns >= 0.0f) {
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
  }

  TreeMapperLibrary lib;
  lib.build(design, timing, candidates);
  if (lib.by_kind[static_cast<size_t>(PatternKind::kNand2)].empty() &&
      lib.by_kind[static_cast<size_t>(PatternKind::kAnd2)].empty()) {
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
  }
  ParityLibrary parity_lib;
  if (opts.enable_parity_tree_restructure) {
    parity_lib.build(design, timing, candidates, scale);
  }

  ObstacleProjector proj;
  proj.build(design);

  const double d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));
  const double d_gate_s = std::max(4e-12, 0.90 * d_fo4);
  const double s_short = shortWireSlopeSecPerUm(scale, 15.0);
  const double dbu2_to_um2 = 1.0 / (double(std::max(1, design.dbuPerMicron())) *
                                    double(std::max(1, design.dbuPerMicron())));
  const int64_t max_disp_dbu =
      static_cast<int64_t>(std::max<int32_t>(1, opts.max_abacus_disp_rows)) *
      static_cast<int64_t>(std::max<int32_t>(1, scale.row_h_dbu));

  CanonicalRpnCache canonical;
  std::unordered_set<ieco::InstId> tried_electrical;
  std::unordered_set<ieco::InstId> tried_parity_roots;
  uint32_t parity_trials = 0;
  std::unordered_set<uint64_t> failed_windows;
  uint32_t candidate_seq = 0;

  // Outer refresh loop: after each accepted commit, refresh paths so new top critical paths are
  // immediately exposed. Production flow sets max_wall_seconds=0.0 and relies solely on
  // deterministic trial/commit/plateau stopping criteria (100% load-independent!).
  float prev_round_wns = init_base.global_wns;
  double last_round_dwns_s = d_fo4;  // allow at least 1 round before any legacy soft wall check
  uint32_t consecutive_non_wns_commits = 0;
  uint32_t trials_at_last_commit = 0;
  const double wns_progress_thresh_s = 0.05 * d_fo4;
  auto recordCommitProgress = [&](float round_start_wns) {
    const float cur_wns = timing.globalMetrics().setup_wns;
    const double round_dwns_s = static_cast<double>(cur_wns - round_start_wns);
    last_round_dwns_s = round_dwns_s;
    prev_round_wns = cur_wns;
    trials_at_last_commit = res.trials_evaluated;
    if (round_dwns_s >= wns_progress_thresh_s) {
      consecutive_non_wns_commits = 0;
    } else {
      ++consecutive_non_wns_commits;
    }
  };
  auto budgetExhausted = [&]() -> bool {
    if (res.commits >= opts.max_commits || res.trials_evaluated >= opts.max_trials) return true;
    if (opts.max_consecutive_failed_trials > 0 &&
        res.trials_evaluated >= trials_at_last_commit + opts.max_consecutive_failed_trials) {
      return true;
    }
    if (opts.max_non_wns_commits > 0 &&
        consecutive_non_wns_commits >= opts.max_non_wns_commits) {
      return true;
    }
    return false;
  };
  while (!budgetExhausted()) {
    if (opts.max_wall_seconds > 0.0 &&
        std::chrono::duration<double>(Clock::now() - t0).count() >= opts.max_wall_seconds &&
        last_round_dwns_s < 0.25 * d_fo4) {
      break;
    }
    const float round_start_wns = timing.globalMetrics().setup_wns;
    last_round_dwns_s = 0.0;
    auto analyzed = analyzeSetupPathsWithNmf(design, timing, scale, opts.max_paths,
                                             opts.allow_non_violating_push);
    if (analyzed.empty()) break;

    if (opts.enable_parity_tree_restructure && parity_lib.valid() &&
        tryParityTreeRestructure(eval, scale, candidates, parity_lib, proj, analyzed, opts, res,
                                 tried_parity_roots, parity_trials, max_disp_dbu, candidate_seq)) {
      recordCommitProgress(round_start_wns);
      continue;
    }

    const auto pivots = rankElectricalPivots(design, timing, scale, candidates, analyzed);
    // Reserve a few probes for high-load parity gates and large receiver pins.
    // Structural trials can otherwise exhaust the entire budget before FO=1
    // repair is reached. Larger unate gates still get first shot at decomposition.
    if (res.electrical_trials < 3 &&
        tryElectricalRepair(eval, scale, candidates, pivots, opts, res, tried_electrical,
                            max_disp_dbu, true)) {
      recordCommitProgress(round_start_wns);
      continue;
    }
    bool committed_this_round = false;

    for (const auto& ap : analyzed) {
      if (budgetExhausted()) break;
      ++res.paths_scanned;

      // Extract ordered combinational gate chain along `ap.path.arcs`:
      // Each cell arc has from_pin (input of gate) -> to_pin (output of gate) on the same inst.
      struct ChainStep {
        ieco::InstId inst = ieco::kInvalidId;
        ieco::PinId crit_in_pin = ieco::kInvalidId;
        ieco::PinId out_pin = ieco::kInvalidId;
        std::string crit_in_term;
        std::string out_term;
        std::vector<ieco::LogicTermToken> rpn;
        bool is_mux = false;
        std::string mux_s, mux_d1, mux_d0;
        bool mux_inv = false;
        double arc_delay_s = 0.0;
      };
      std::vector<std::vector<ChainStep>> maximal_chains;
      std::vector<ChainStep> cur_chain;
      for (const auto& arc : ap.path.arcs) {
        if (arc.is_wire || arc.is_clock_to_q) continue;
        const ieco::InstId iid = design.pinInst(arc.to);
        if (iid == ieco::kInvalidId || iid != design.pinInst(arc.from)) {
          if (!cur_chain.empty()) maximal_chains.push_back(std::move(cur_chain));
          cur_chain.clear();
          continue;
        }
        ieco::PinId out_pin = ieco::kInvalidId;
        std::string out_term;
        if (!isSingleOutputCombGate(design, timing, iid, out_pin, out_term) ||
            out_pin != arc.to) {
          if (!cur_chain.empty()) maximal_chains.push_back(std::move(cur_chain));
          cur_chain.clear();
          continue;
        }
        // Check connectivity contiguity with previous chain step
        if (!cur_chain.empty()) {
          const ieco::NetId prev_out_net = design.pinNet(cur_chain.back().out_pin);
          const ieco::NetId cur_in_net = design.pinNet(arc.from);
          if (prev_out_net == ieco::kInvalidId || prev_out_net != cur_in_net) {
            if (!cur_chain.empty()) {
              maximal_chains.push_back(std::move(cur_chain));
            }
            cur_chain.clear();
          }
        }
        ChainStep st;
        st.inst = iid;
        st.crit_in_pin = arc.from;
        st.out_pin = out_pin;
        st.crit_in_term = design.pinTermName(arc.from);
        st.out_term = out_term;
        st.arc_delay_s = std::max(0.0, arc.derated_delay_s);
        if (!isGateA1Eligible(design, timing, candidates, iid, st.crit_in_term, st.out_term, st.rpn,
                              st.is_mux, st.mux_s, st.mux_d1, st.mux_d0, st.mux_inv, canonical)) {
          if (!cur_chain.empty()) maximal_chains.push_back(std::move(cur_chain));
          cur_chain.clear();
          continue;
        }
        // Do not start a chain on a leading unary BUF/INV repeater chain (leading buffers belong
        // to RepeaterTreeOpt, not AND-OR restructuring, and would inflate Preservation Closure P).
        if (cur_chain.empty()) {
          const ieco::MasterId mid = design.instMaster(iid);
          if (timing.isMasterBuffer(mid) || timing.isMasterInverter(mid)) {
            continue;
          }
        }
        // Prevent duplicate instance inside the same chain
        bool dup = false;
        for (const auto& prev : cur_chain) {
          if (prev.inst == iid) {
            dup = true;
            break;
          }
        }
        if (dup) {
          if (!cur_chain.empty()) maximal_chains.push_back(std::move(cur_chain));
          cur_chain.clear();
          continue;
        }
        cur_chain.push_back(std::move(st));
      }
      if (!cur_chain.empty()) {
        maximal_chains.push_back(std::move(cur_chain));
      }

      // For each maximal A1-eligible chain, try the longest valid subsegments (anchored near the
      // downstream end first where pushing the late signal forward wins the most!).
      for (const auto& chain : maximal_chains) {
        if (committed_this_round || budgetExhausted()) {
          break;
        }
        const size_t L = chain.size();
        const size_t seg_len = std::min<size_t>(L, opts.max_chain_gates);
        // Build candidate windows:
        // (1) Full tail-anchored window (best delay reduction when preservation closure P is small);
        // (2) Clean branch-free sub-windows split right AFTER internal external-fanout taps, so
        //     internal gates have |P| = 0 (zero gate duplication!) and the fanout tap becomes root_inst;
        // (3) Head-anchored fallback when L > max_chain_gates.
        std::vector<std::pair<size_t, size_t>> windows;
        // Try loaded OR high-stack/wide slow roots alone (S=1), then with immediate predecessor.
        // Also qualify stack_depth >= 3 or num_inputs >= 4 gates with arc_delay > 1.8*d_fo4
        // even when load_penalty_ps < 12ps (targets OAI31X4/AO211X4/AO221X4/AND4X6/AOAI211X4!).
        std::vector<std::pair<double, size_t>> short_roots;
        for (size_t k = 0; k < L; ++k) {
          const auto it = pivots.find(chain[k].inst);
          const ieco::MasterId mid = design.instMaster(chain[k].inst);
          const auto* ci = candidates.info(mid);
          if (!ci || ci->num_inputs < 3 || chain[k].is_mux) continue;
          const bool elec_hit =
              (it != pivots.end() && it->second.load_penalty_ps >= 12.0 && it->second.score_ps > 0);
          const uint32_t stack = timing.cmosSeriesStackDepth(mid);
          const bool stack_hit =
              (stack >= 3u || ci->num_inputs >= 4u) && chain[k].arc_delay_s > 1.8 * d_fo4;
          if (!elec_hit && !stack_hit) continue;
          const double score =
              std::max(elec_hit ? it->second.score_ps : 0.0, chain[k].arc_delay_s * 1e12);
          short_roots.emplace_back(score, k);
        }
        std::sort(short_roots.rbegin(), short_roots.rend());
        for (auto [score, k] : short_roots) {
          if (windows.size() >= 6) break;
          windows.emplace_back(k, k);
          if (k > 0 && opts.max_chain_gates >= 2 &&
              design.netPins(design.pinNet(chain[k - 1].out_pin)).size() == 2)
            windows.emplace_back(k - 1, k);
        }
        if (L < opts.min_chain_gates && windows.empty()) continue;
        auto pushWin = [&](size_t a, size_t b) {
          if (b < a || (b - a + 1) < opts.min_chain_gates || (b - a + 1) > opts.max_chain_gates) {
            return;
          }
          for (const auto& w : windows) {
            if (w.first == a && w.second == b) return;
          }
          windows.emplace_back(a, b);
        };
        if (L <= opts.max_chain_gates) {
          pushWin(0, L - 1);
        } else {
          pushWin(L - seg_len, L - 1);
        }
        // Also try a compact 5-gate critical tail sub-window when chain is long (reduces |P| duplication!)
        if (L > 5u) {
          pushWin(L - 5u, L - 1);
        }
        // Identify branch-free clean sub-segments (internal gates have zero external fanout)
        size_t seg_start = 0;
        for (size_t k = 0; k < L; ++k) {
          bool has_ext_fo = (k + 1 == L);
          if (!has_ext_fo) {
            const ieco::NetId onet = design.pinNet(chain[k].out_pin);
            if (onet != ieco::kInvalidId && design.isNetAlive(onet)) {
              for (ieco::PinId np : design.netPins(onet)) {
                if (!design.isPinAlive(np) || np == chain[k].out_pin ||
                    np == chain[k + 1].crit_in_pin) {
                  continue;
                }
                has_ext_fo = true;
                break;
              }
            }
          }
          if (has_ext_fo) {
            const size_t cur_len = k - seg_start + 1;
            if (cur_len >= opts.min_chain_gates) {
              const size_t a =
                  (cur_len <= opts.max_chain_gates) ? seg_start : (k + 1 - opts.max_chain_gates);
              pushWin(a, k);
            }
            seg_start = k + 1;
          }
        }
        if (L > opts.max_chain_gates) {
          pushWin(0, seg_len - 1);
        }

        for (const auto& [wa, wb] : windows) {
          if (committed_this_round || budgetExhausted()) {
            break;
          }
          const bool targeted = wb - wa < 2;
          if (targeted && res.short_trials >= std::min(64u, (opts.max_trials * 2u) / 3u)) continue;
          const ieco::InstId root_inst = chain[wb].inst;
          const std::string root_name(design.instName(root_inst));
          const uint64_t win_key =
              (static_cast<uint64_t>(chain[wa].inst) << 32) | static_cast<uint64_t>(root_inst);
          if (failed_windows.count(win_key)) continue;

          std::vector<ieco::InstId> S;
          S.reserve(wb - wa + 1);
          for (size_t idx = wa; idx <= wb; ++idx) S.push_back(chain[idx].inst);

          // Step A1.1: Build unified raw Boolean DAG over S
          std::vector<RawExprNode> raw_dag;
          std::unordered_map<ieco::NetId, int> net_to_raw;
          auto getLeafRaw = [&](ieco::NetId net, bool on_spine) -> int {
            auto it = net_to_raw.find(net);
            if (it != net_to_raw.end()) {
              if (on_spine) raw_dag[it->second].on_spine = true;
              return it->second;
            }
            RawExprNode n;
            n.kind = ExprKind::kNetLeaf;
            n.net = net;
            n.on_spine = on_spine;
            const int id = static_cast<int>(raw_dag.size());
            raw_dag.push_back(n);
            net_to_raw[net] = id;
            return id;
          };

          bool dag_ok = true;
          int root_raw_id = -1;
          for (size_t idx = wa; idx <= wb; ++idx) {
            const auto& step = chain[idx];
            // Map port names of step.inst to raw_dag expression IDs
            std::unordered_map<std::string, int> port_expr;
            for (ieco::PinId p : design.instPins(step.inst)) {
              if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
              const ieco::NetId inet = design.pinNet(p);
              if (inet == ieco::kInvalidId || !design.isNetAlive(inet)) {
                dag_ok = false;
                break;
              }
              const std::string tname(design.pinTermName(p));
              const bool is_crit_edge = (p == step.crit_in_pin);
              if (idx > wa && is_crit_edge) {
                port_expr[tname] = root_raw_id;
              } else {
                port_expr[tname] = getLeafRaw(inet, (idx == wa && is_crit_edge));
              }
            }
            if (!dag_ok) break;

            int gate_expr = -1;
            if (step.is_mux) {
              // Expand MUX2: (s & d1) | (!s & d0), optionally inverted
              auto it_s = port_expr.find(step.mux_s);
              auto it_d1 = port_expr.find(step.mux_d1);
              auto it_d0 = port_expr.find(step.mux_d0);
              if (it_s == port_expr.end() || it_d1 == port_expr.end() || it_d0 == port_expr.end()) {
                dag_ok = false;
                break;
              }
              const int ns = static_cast<int>(raw_dag.size());
              raw_dag.push_back({ExprKind::kNot, ieco::kInvalidId, it_s->second, -1, false});
              const int b1 = static_cast<int>(raw_dag.size());
              raw_dag.push_back({ExprKind::kAnd, ieco::kInvalidId, it_s->second, it_d1->second,
                                 step.crit_in_term == step.mux_d1});
              const int b0 = static_cast<int>(raw_dag.size());
              raw_dag.push_back({ExprKind::kAnd, ieco::kInvalidId, ns, it_d0->second,
                                 step.crit_in_term == step.mux_d0});
              gate_expr = static_cast<int>(raw_dag.size());
              raw_dag.push_back({ExprKind::kOr, ieco::kInvalidId, b1, b0, true});
              if (step.mux_inv) {
                const int inv_id = static_cast<int>(raw_dag.size());
                raw_dag.push_back({ExprKind::kNot, ieco::kInvalidId, gate_expr, -1, true});
                gate_expr = inv_id;
              }
            } else {
              std::vector<int> stk;
              for (const auto& tok : step.rpn) {
                switch (tok.op) {
                  case ieco::LogicTermToken::Op::kPort: {
                    auto it = port_expr.find(tok.port_name);
                    if (it == port_expr.end()) {
                      dag_ok = false;
                      break;
                    }
                    stk.push_back(it->second);
                    break;
                  }
                  case ieco::LogicTermToken::Op::kOne:
                    stk.push_back(static_cast<int>(raw_dag.size()));
                    raw_dag.push_back({ExprKind::kConst1, ieco::kInvalidId, -1, -1, false});
                    break;
                  case ieco::LogicTermToken::Op::kZero:
                    stk.push_back(static_cast<int>(raw_dag.size()));
                    raw_dag.push_back({ExprKind::kConst0, ieco::kInvalidId, -1, -1, false});
                    break;
                  case ieco::LogicTermToken::Op::kNot: {
                    if (stk.empty()) {
                      dag_ok = false;
                      break;
                    }
                    const int c = stk.back();
                    stk.back() = static_cast<int>(raw_dag.size());
                    raw_dag.push_back({ExprKind::kNot, ieco::kInvalidId, c, -1, raw_dag[c].on_spine});
                    break;
                  }
                  case ieco::LogicTermToken::Op::kAnd:
                  case ieco::LogicTermToken::Op::kOr: {
                    if (stk.size() < 2) {
                      dag_ok = false;
                      break;
                    }
                    const int r = stk.back();
                    stk.pop_back();
                    const int l = stk.back();
                    const ExprKind k =
                        (tok.op == ieco::LogicTermToken::Op::kAnd) ? ExprKind::kAnd : ExprKind::kOr;
                    stk.back() = static_cast<int>(raw_dag.size());
                    raw_dag.push_back(
                        {k, ieco::kInvalidId, l, r, raw_dag[l].on_spine || raw_dag[r].on_spine});
                    break;
                  }
                  default:
                    dag_ok = false;
                    break;
                }
                if (!dag_ok) break;
              }
              if (!dag_ok || stk.size() != 1) {
                dag_ok = false;
                break;
              }
              gate_expr = stk.back();
            }
            root_raw_id = gate_expr;
            const ieco::NetId out_net = design.pinNet(step.out_pin);
            net_to_raw[out_net] = gate_expr;
          }
          if (!dag_ok || root_raw_id < 0) continue;

          // Dual-key memoized De Morgan normalization
          DualKeyNormalizer normalizer(raw_dag);
          const int norm_root = normalizer.run(root_raw_id, /*inv=*/false);
          if (norm_root < 0) continue;
          const auto& nn = normalizer.norm;
          if (nn[norm_root].kind != ExprKind::kAnd && nn[norm_root].kind != ExprKind::kOr) continue;

          // Target output location = median of root_inst's external fanout pins (projected)
          const ieco::NetId root_out_net = design.pinNet(chain[wb].out_pin);
          std::vector<ieco::PointDbu> ext_sink_locs;
          for (ieco::PinId p : design.netPins(root_out_net)) {
            if (design.isPinAlive(p) && p != chain[wb].out_pin) {
              ext_sink_locs.push_back(design.pinLocation(p));
            }
          }
          const ieco::PointDbu target_out_loc =
              ext_sink_locs.empty()
                  ? design.instLocation(root_inst)
                  : proj.project(componentMedian(ext_sink_locs), scale.row_h_dbu, scale.row_h_dbu);

          // Walk normalized DAG down the unique critical spine to decompose into alternating
          // clusters (op_0, sides_0), (op_1, sides_1), ..., (op_{C-1}, sides_{C-1}) + bottom crit leaf.
          struct SpineCluster {
            ExprKind op = ExprKind::kAnd;
            std::vector<SideAst> sides;
          };
          std::vector<SpineCluster> clusters;
          int cur = norm_root;
          int guard_hops = 0;
          bool spine_ok = true;
          while (guard_hops++ < 64) {
            if (nn[cur].kind != ExprKind::kAnd && nn[cur].kind != ExprKind::kOr) break;
            const ExprKind cur_op = nn[cur].kind;
            // Collect all non-spine side operands in this contiguous same-op cluster
            std::vector<int> side_ids;
            int next_spine = -1;
            std::function<void(int)> flattenCluster = [&](int nid) {
              if (!spine_ok) return;
              if (nn[nid].kind == cur_op && nn[nid].on_spine) {
                const bool l_sp = nn[nn[nid].left].on_spine;
                const bool r_sp = nn[nn[nid].right].on_spine;
                if (l_sp && r_sp) {
                  // Reconvergent spine branch inside same cluster: stop A1 (Engine A2 handles it)
                  spine_ok = false;
                  return;
                }
                if (l_sp) {
                  side_ids.push_back(nn[nid].right);
                  flattenCluster(nn[nid].left);
                } else if (r_sp) {
                  side_ids.push_back(nn[nid].left);
                  flattenCluster(nn[nid].right);
                } else {
                  side_ids.push_back(nn[nid].left);
                  side_ids.push_back(nn[nid].right);
                }
              } else if (nn[nid].on_spine) {
                if (next_spine >= 0) {
                  spine_ok = false;
                  return;
                }
                next_spine = nid;
              } else {
                side_ids.push_back(nid);
              }
            };
            flattenCluster(cur);
            if (!spine_ok) break;

            SpineCluster cl;
            cl.op = cur_op;
            for (int sid_raw : side_ids) {
              SideAst s;
              std::unordered_set<ieco::NetId> sup;
              s.root = cloneNormSubtree(nn, sid_raw, s.nodes, sup);
              s.raw_support.assign(sup.begin(), sup.end());
              measureSideAstTiming(design, timing, scale, target_out_loc, s_short, d_gate_s, s);
              cl.sides.push_back(std::move(s));
            }
            clusters.push_back(std::move(cl));
            if (next_spine < 0) {
              cur = -1;
              break;
            }
            cur = next_spine;
          }
          if (!spine_ok || clusters.empty()) continue;

          // Attach the bottom critical leaf (if cur >= 0) into the bottom cluster
          if (cur >= 0) {
            SideAst crit_leaf;
            std::unordered_set<ieco::NetId> sup;
            crit_leaf.root = cloneNormSubtree(nn, cur, crit_leaf.nodes, sup);
            crit_leaf.raw_support.assign(sup.begin(), sup.end());
            measureSideAstTiming(design, timing, scale, target_out_loc, s_short, d_gate_s, crit_leaf);
            clusters.back().sides.push_back(std::move(crit_leaf));
          }

          // Assemble leaves for BonnLogic DP (alternating) or minimax Huffman (pure associative)
          std::vector<SideAst> leaf_sides;
          std::vector<BonnTreeSolution> dp_sols;
          if (clusters.size() == 1) {
            // Pure AND or pure OR associative chain: balance directly with minimax Huffman!
            if (clusters[0].sides.size() < 3) continue;
            leaf_sides = std::move(clusters[0].sides);
            std::vector<double> arrs;
            arrs.reserve(leaf_sides.size());
            for (const auto& s : leaf_sides) arrs.push_back(s.adj_arr_units);
            const BonnLogicOp bop =
                (clusters[0].op == ExprKind::kAnd) ? BonnLogicOp::kAnd : BonnLogicOp::kOr;
            auto hsol = buildMinimaxHuffmanTree(arrs, bop);
            if (hsol.valid) dp_sols.push_back(std::move(hsol));
          } else {
            // Alternating path: fold each intermediate cluster's side operands into 1 side leaf,
            // and keep the bottom cluster as 2 leaves (early-folded side + latest critical leaf)
            // so total m = clusters.size() + 1 <= opts.max_leaves (14).
            if (clusters.size() + 1 > opts.max_leaves) continue;
            bool form_ok = true;
            for (size_t c = 0; c + 1 < clusters.size(); ++c) {
              if (clusters[c].sides.empty()) {
                form_ok = false;
                break;
              }
              leaf_sides.push_back(foldSidesWithMinimaxHuffman(
                  std::move(clusters[c].sides), clusters[c].op, design, timing, scale,
                  target_out_loc, s_short, d_gate_s));
            }
            if (!form_ok || clusters.back().sides.size() < 2) continue;
            // For the bottom cluster, separate the latest-arriving operand as t_{m-1} and fold the
            // remaining early operands into t_{m-2} so the latest signal has full DP mobility!
            auto& b_sides = clusters.back().sides;
            size_t latest_idx = 0;
            for (size_t k = 1; k < b_sides.size(); ++k) {
              if (b_sides[k].adj_arr_units > b_sides[latest_idx].adj_arr_units) latest_idx = k;
            }
            SideAst latest_side = std::move(b_sides[latest_idx]);
            b_sides.erase(b_sides.begin() + static_cast<ptrdiff_t>(latest_idx));
            SideAst other_side = foldSidesWithMinimaxHuffman(
                std::move(b_sides), clusters.back().op, design, timing, scale, target_out_loc,
                s_short, d_gate_s);
            leaf_sides.push_back(std::move(other_side));
            leaf_sides.push_back(std::move(latest_side));

            std::vector<double> arrs;
            arrs.reserve(leaf_sides.size());
            for (const auto& s : leaf_sides) arrs.push_back(s.adj_arr_units);
            const bool root_is_or = (clusters[0].op == ExprKind::kOr);
            dp_sols = solveBonnLogicAndOrDp(arrs, root_is_or);
          }

          if (dp_sols.empty()) continue;
          ++res.chains_extracted;

          // Compute exact external output load cap on root_out_net
          const float ext_out_cap = std::max(
              static_cast<float>(scale.c_typ),
              timing.netTotalCap(root_out_net, ieco::CornerMode::kLate));

          // Pre-splice golden proof artifact (for S -> root_out_net):
          // Either exact raw-support truth table (n <= 14) or pre-splice golden AIG (n > 14).
          // Build ReplacementPlan per mapped candidate and run Step A1.4 reversible trial!
          bool any_candidate_committed = false;

          // Try top 2 Pareto solutions from BonnLogic DP (fastest + best compact trade-off)
          const size_t max_sol_try = std::min<size_t>(dp_sols.size(), 2u);
          for (size_t si = 0; si < max_sol_try && !any_candidate_committed; ++si) {
            if (budgetExhausted()) break;
            std::vector<NormNode> mapped_ast;
            const int ast_root =
                expandBonnTreeToNormAst(dp_sols[si], dp_sols[si].root, leaf_sides, mapped_ast);
            if (ast_root < 0) continue;

            const std::string pfx = "a1_bonn_" + std::to_string(++candidate_seq);
            const auto nmap =
                mapNormAstNativeNldm(design, timing, scale, lib, proj, mapped_ast, ast_root,
                                     root_out_net, target_out_loc, ext_out_cap, pfx);
            if (!nmap.ok) continue;
            ++res.candidates_mapped;

            // Build ReplacementPlan (preservation closure P vs deletion set D = S \ P)
            const auto plan = buildReplacementPlan(design, S, root_inst, nmap.mapped,
                                                   opts.max_preserved_dup_gates);
            if (!plan.valid) {
              ++res.rejected_plan_drop;
              continue;
            }

            const int32_t net_gate_delta =
                static_cast<int32_t>(nmap.mapped.nodes.size()) -
                static_cast<int32_t>(plan.delete_insts.size());
            if (net_gate_delta > opts.max_net_gate_growth ||
                (targeted && (net_gate_delta > 3 || !plan.preserved_insts.empty()))) {
              ++res.rejected_plan_drop;
              continue;
            }

            // Check area budget before trial
            double old_del_area_dbu2 = 0.0;
            for (ieco::InstId d : plan.delete_insts) {
              old_del_area_dbu2 += static_cast<double>(design.masterSize(design.instMaster(d)).area());
            }
            const double est_area_delta_um2 =
                (nmap.total_area_dbu2 - old_del_area_dbu2) * dbu2_to_um2;
            if ((opts.use_area_budget || opts.max_area_growth_um2 > 0.0) &&
                res.net_area_delta_um2 + est_area_delta_um2 > opts.max_area_growth_um2) {
              continue;
            }

            // Prepare golden equivalence reference BEFORE mutating DesignView!
            const bool use_tt_proof = (plan.raw_boundary_pis.size() <= 14u);
            TruthTableVec golden_tt;
            abc::Abc_Ntk_t* golden_aig = nullptr;
            if (use_tt_proof) {
              if (!evalLiveSubcircuitTruthTable(design, timing, plan.raw_boundary_pis,
                                                plan.output_net, S, golden_tt)) {
                continue;
              }
            } else {
              abc_bridge::ExtractedCone golden_cone;
              golden_cone.cone_insts = S;
              golden_cone.pi_nets = plan.raw_boundary_pis;
              golden_cone.po_nets = {plan.output_net};
              std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
              abc_bridge::ensureAbcStarted();
              golden_aig = abc_bridge::extractConeToAbcAigLocked(design, timing, golden_cone);
              if (!golden_aig) continue;
            }
            struct GoldenAigGuard {
              abc::Abc_Ntk_t*& ptr;
              ~GoldenAigGuard() {
                if (ptr) {
                  std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
                  abc_bridge::deleteAbcNtkLocked(ptr);
                }
              }
            } golden_guard{golden_aig};

            // Collect watched pins (target capture pin + external fanout pins of root_out_net)
            // and original incident nets of S
            std::vector<ieco::PinId> watched;
            std::unordered_set<ieco::PinId> w_seen;
            auto addWatch = [&](ieco::PinId p) {
              if (p != ieco::kInvalidId && design.isPinAlive(p) && w_seen.insert(p).second) {
                watched.push_back(p);
              }
            };
            addWatch(ap.path.capture_data_pin);
            for (ieco::PinId p : design.netPins(root_out_net)) {
              if (design.isPinAlive(p) && p != chain[wb].out_pin) addWatch(p);
            }

            std::vector<ieco::NetId> orig_nets;
            std::unordered_set<ieco::NetId> n_seen;
            for (ieco::InstId v : S) {
              for (ieco::PinId p : design.instPins(v)) {
                if (!design.isPinAlive(p)) continue;
                const ieco::NetId nid = design.pinNet(p);
                if (nid != ieco::kInvalidId && design.isNetAlive(nid) && n_seen.insert(nid).second) {
                  orig_nets.push_back(nid);
                }
              }
            }

            // Freeze authoritative baseline & pre-trial local density before TrialScope
            const int32_t dens_half_w = std::max<int32_t>(6 * scale.row_h_dbu, 1);
            double pre_local_dens = abacus->localDensityAt(target_out_loc.x, target_out_loc.y,
                                                           dens_half_w, 3);
            for (ieco::InstId d : plan.delete_insts) {
              if (!design.isInstAlive(d)) continue;
              const auto dl = design.instLocation(d);
              pre_local_dens = std::max(
                  pre_local_dens, abacus->localDensityAt(dl.x, dl.y, dens_half_w, 3));
            }
            const auto base = eval.measureAuthoritativeBaseline(watched, orig_nets);
            if (!base.validity.ok(opts.check_hold)) continue;

            const float base_target_slk =
                timing.pinWorstSlack(ap.path.capture_data_pin, ieco::CornerMode::kLate);

            // =================================================================
            // Step A1.4: Complete Reversible Trial Sequence
            // =================================================================
            if (budgetExhausted()) break;
            ++res.trials_evaluated;
            if (targeted) ++res.short_trials;
            analysis::LocalConeEvaluator::TrialScope trial(eval, S, orig_nets);
            for (ieco::InstId v : S) trial.trackAllIncidentOriginalNets(v);

            bool trial_ok = true;
            bool failed_abacus_step = false;
            for (ieco::InstId d : plan.delete_insts) {
              if (!abacus->removeCell(d)) {
                trial_ok = false;
                failed_abacus_step = true;
                break;
              }
            }

            ieco::ConeEdit edit;
            if (trial_ok) {
              edit = design.replaceCone(plan.delete_insts, nmap.mapped);
              if (!edit.ok) trial_ok = false;
            }
            if (trial_ok) {
              for (ieco::NetId cn : edit.created_nets) trial.trackCreatedNet(cn);
              for (ieco::InstId ci : edit.created_insts) {
                const auto loc = design.instLocation(ci);
                if (!abacus->insertCell(ci, loc.x, loc.y)) {
                  trial_ok = false;
                  failed_abacus_step = true;
                  break;
                }
              }
            }

            // 1st Abacus flush (tracking ALL pending neighbors' incident nets, no >128 skip!)
            if (trial_ok) {
              for (ieco::InstId pi : abacus->pendingInsts()) {
                trial.trackAllIncidentOriginalNets(pi);
              }
              if (!trial.flushAbacusMoves(nullptr, max_disp_dbu)) {
                trial_ok = false;
                failed_abacus_step = true;
              }
            }

            // Local RC refresh (through TrialScope so rollback restores pre-existing RC!)
            // + bounded equivalent drive-strength matching on created insts
            std::vector<ieco::NetId> affected_nets = orig_nets;
            std::unordered_set<ieco::NetId> aff_seen(orig_nets.begin(), orig_nets.end());
            auto collectAffNet = [&](ieco::NetId n) {
              if (n != ieco::kInvalidId && design.isNetAlive(n) && aff_seen.insert(n).second) {
                affected_nets.push_back(n);
              }
            };
            // Shared drive selection includes the receiver-capacitance penalty on each predecessor.
            if (trial_ok) {
              for (ieco::NetId cn : edit.created_nets) collectAffNet(cn);
              trial_ok = sizeResynWindow(eval, trial, candidates, edit.created_insts, affected_nets,
                                         max_disp_dbu, failed_abacus_step);
              // Post-resize area budget re-check
              if (trial_ok && (opts.use_area_budget || opts.max_area_growth_um2 > 0.0)) {
                double post_sz_area_dbu2 = 0.0;
                for (ieco::InstId ci : edit.created_insts) {
                  if (design.isInstAlive(ci)) {
                    post_sz_area_dbu2 +=
                        static_cast<double>(design.masterSize(design.instMaster(ci)).area());
                  }
                }
                const double post_da_um2 = (post_sz_area_dbu2 - old_del_area_dbu2) * dbu2_to_um2;
                if (res.net_area_delta_um2 + post_da_um2 > opts.max_area_growth_um2) {
                  trial_ok = false;
                }
              }
            }

            // Check actual legality, displacement, moved-cell cap, and adaptive local density!
            if (failed_abacus_step) {
              ++res.rejected_legal;
              ++res.rejected_leg_abacus;
            } else if (trial_ok) {
              if (!abacus->verifyTouchedSubrows()) {
                ++res.rejected_legal;
                ++res.rejected_leg_abacus;
                trial_ok = false;
              } else if (trial.maxAbacusDisplacementDbu() > max_disp_dbu ||
                         (trial.movedAbacusInstCount() > 0 &&
                          trial.totalAbacusDisplacementDbu() >
                              static_cast<int64_t>(trial.movedAbacusInstCount()) *
                                  static_cast<int64_t>(4 * std::max<int32_t>(1, scale.row_h_dbu)))) {
                ++res.rejected_legal;
                ++res.rejected_leg_disp;
                trial_ok = false;
              } else if (trial.movedAbacusInstCount() > opts.max_moved_old_insts) {
                ++res.rejected_legal;
                ++res.rejected_leg_moved;
                trial_ok = false;
              } else {
                const double dens_allow = std::max(
                    opts.max_local_density,
                    pre_local_dens + ((est_area_delta_um2 <= 0.0) ? 0.005 : 0.015));
                for (ieco::InstId ci : edit.created_insts) {
                  if (!design.isInstAlive(ci)) continue;
                  const auto loc = design.instLocation(ci);
                  const auto box = design.instBBox(ci);
                  bool obs_ovl = false;
                  for (const auto& ob : proj.obstacles) {
                    if (box.xh > ob.xl && box.xl < ob.xh && box.yh > ob.yl && box.yl < ob.yh) {
                      obs_ovl = true;
                      break;
                    }
                  }
                  const double ldens = abacus->localDensityAt(loc.x, loc.y, dens_half_w, 3);
                  if (obs_ovl || ldens > dens_allow) {
                    ++res.rejected_legal;
                    ++res.rejected_leg_dens;
                    trial_ok = false;
                    break;
                  }
                }
              }
            }

            // Post-Splice LIVE DesignView Equivalence Proof (after replaceCone + drive resize!)
            if (trial_ok) {
              std::vector<ieco::InstId> live_union;
              live_union.reserve(plan.preserved_insts.size() + edit.created_insts.size());
              for (ieco::InstId p_id : plan.preserved_insts) {
                if (design.isInstAlive(p_id)) live_union.push_back(p_id);
              }
              for (ieco::InstId c_id : edit.created_insts) {
                if (design.isInstAlive(c_id)) live_union.push_back(c_id);
              }
              bool eq_ok = false;
              if (use_tt_proof) {
                TruthTableVec live_tt;
                eq_ok = evalLiveSubcircuitTruthTable(design, timing, plan.raw_boundary_pis,
                                                     plan.output_net, live_union, live_tt) &&
                        (live_tt == golden_tt);
              } else {
                std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
                eq_ok = abc_bridge::verifyLiveSubcircuitEquivalenceLocked(
                    design, timing, plan.raw_boundary_pis, {&plan.output_net, 1}, live_union,
                    golden_aig, nullptr);
              }
              if (!eq_ok) {
                ++res.rejected_equiv;
                trial_ok = false;
              }
            }

            // Wave 2A-4: Two-stage exact gate — fast kLocalProjection screen first, escalating
            // ONLY passing candidates to authoritative kFullIncremental (Contract S4)!
            if (trial_ok) {
              for (ieco::InstId ci : edit.created_insts) {
                if (!design.isInstAlive(ci)) continue;
                for (ieco::PinId p : design.instPins(ci)) {
                  if (design.isPinAlive(p)) collectAffNet(design.pinNet(p));
                }
              }
              const float wns_thresh = static_cast<float>(std::max(2e-12, 0.10 * d_fo4));
              const float tns_thresh = static_cast<float>(std::max(10e-12, 0.50 * d_fo4));
              const float tgt_thresh = static_cast<float>(std::max(5e-12, 0.25 * d_fo4));

              const auto fast = trial.evaluateTrial(watched, affected_nets);
              const bool fast_drv_ok =
                  fast.validity.ok(opts.check_hold) &&
                  fast.global_slew_vios <= base.global_slew_vios &&
                  fast.global_cap_vios <= base.global_cap_vios &&
                  fast.global_fanout_vios <= base.global_fanout_vios &&
                  fast.local_slew_vios <= base.local_slew_vios &&
                  fast.local_cap_vios <= base.local_cap_vios &&
                  fast.local_fanout_vios <= base.local_fanout_vios;
              const bool fast_hold_ok =
                  !opts.check_hold ||
                  ((fast.global_hold_wns >=
                    std::min(base.global_hold_wns, opts.hold_margin_s) - 3e-12f) &&
                   (fast.global_hold_tns >= base.global_hold_tns - 10e-12f));
              if (!fast_drv_ok || !fast_hold_ok) {
                ++res.rejected_drv_hold;
                trial_ok = false;
              } else {
                const float fd_wns = fast.global_wns - base.global_wns;
                const float fd_tns = fast.global_tns - base.global_tns;
                const float fd_tgt =
                    timing.pinWorstSlack(ap.path.capture_data_pin, ieco::CornerMode::kLate) -
                    base_target_slk;
                const bool fast_side_ok =
                    (fast.cone_worst_slack >= std::min(base.cone_worst_slack, 0.0f) - 5e-12f);
                const bool fast_global_wns =
                    fd_wns >= std::max(0.5e-12f, wns_thresh - 3e-12f) && fd_tns >= -10e-12f &&
                    fast_side_ok;
                const bool fast_tns_or_tgt =
                    fd_wns >= -3e-12f && fd_tns >= -10e-12f && fast_side_ok &&
                    (fd_tns >= std::max(2e-12f, tns_thresh - 10e-12f) ||
                     fd_tgt >= std::max(1e-12f, tgt_thresh - 3e-12f));
                if (!fast_global_wns && !fast_tns_or_tgt) {
                  ++res.rejected_timing;
                  trial_ok = false;
                } else {
                  const auto after = trial.evaluateFullIncremental(watched, affected_nets);
                  const bool valid_ok =
                      after.validity.ok(opts.check_hold) && after.validity.requireds_complete &&
                      after.validity.drv_complete &&
                      after.validity.measured_setup_endpoints ==
                          base.validity.measured_setup_endpoints &&
                      (!opts.check_hold || after.validity.measured_hold_endpoints ==
                                               base.validity.measured_hold_endpoints);
                  const bool drv_ok =
                      after.global_slew_vios <= base.global_slew_vios &&
                      after.global_cap_vios <= base.global_cap_vios &&
                      after.global_fanout_vios <= base.global_fanout_vios &&
                      after.local_slew_vios <= base.local_slew_vios &&
                      after.local_cap_vios <= base.local_cap_vios &&
                      after.local_fanout_vios <= base.local_fanout_vios;
                  // P0.3: Protect BOTH hold WNS and hold TNS when check_hold is active!
                  const bool hold_ok =
                      !opts.check_hold ||
                      ((after.global_hold_wns >=
                        std::min(base.global_hold_wns, opts.hold_margin_s)) &&
                       (after.global_hold_tns >= base.global_hold_tns));

                  if (!valid_ok || !drv_ok || !hold_ok) {
                    ++res.rejected_drv_hold;
                    trial_ok = false;
                  } else {
                    const float after_target_slk =
                        timing.pinWorstSlack(ap.path.capture_data_pin, ieco::CornerMode::kLate);
                    const float d_wns = after.global_wns - base.global_wns;
                    const float d_tns = after.global_tns - base.global_tns;
                    const float d_tgt = after_target_slk - base_target_slk;

                    const bool side_ok =
                        (after.cone_worst_slack >= std::min(base.cone_worst_slack, 0.0f) - 2e-12f);
                    // No global setup TNS or WNS loss on any acceptance branch.
                    const bool global_wns_win = d_wns >= wns_thresh && d_tns >= 0 && side_ok;
                    const bool tns_or_tgt_win =
                        d_wns >= 0 && d_tns >= 0 && side_ok &&
                        (d_tns >= tns_thresh || d_tgt >= tgt_thresh);

                    if (!global_wns_win && !tns_or_tgt_win) {
                      ++res.rejected_timing;
                      trial_ok = false;
                    }
                  }
                }
              }
            }

            if (trial_ok) {
              double new_area_dbu2 = 0.0;
              for (ieco::InstId ci : edit.created_insts) {
                if (design.isInstAlive(ci)) {
                  new_area_dbu2 +=
                      static_cast<double>(design.masterSize(design.instMaster(ci)).area());
                }
              }
              trial.commit();
              timing.updateIncremental();
              const auto post_gm = timing.globalMetrics();
              std::clog << "[iECO-MODA-A1-COMMIT] root=" << root_name
                        << " S=" << S.size() << " P=" << plan.preserved_insts.size()
                        << " new=" << edit.created_insts.size() << " dgates=" << net_gate_delta
                        << " mv=" << trial.movedAbacusInstCount()
                        << " wns=" << (base.global_wns * 1e12f) << "->"
                        << (post_gm.setup_wns * 1e12f) << "ps tns=" << (base.global_tns * 1e12f)
                        << "->" << (post_gm.setup_tns * 1e12f) << "ps" << std::endl;
              ++res.commits;
              if (targeted) ++res.short_commits;
              res.net_gate_delta += net_gate_delta;
              res.net_area_delta_um2 += (new_area_dbu2 - old_del_area_dbu2) * dbu2_to_um2;
              any_candidate_committed = true;
              committed_this_round = true;
            } else {
              trial.rollback();
              timing.reconcileReclaimedSlots();
            }
          }

          if (!any_candidate_committed) {
            failed_windows.insert(win_key);
          }
        }
      }
      if (committed_this_round) break;  // re-extract fresh paths immediately after a commit
    }

    if (!committed_this_round && !budgetExhausted()) {
      committed_this_round = tryElectricalRepair(eval, scale, candidates, pivots, opts, res,
                                                  tried_electrical, max_disp_dbu, false);
    }
    if (!committed_this_round) break;
    recordCommitProgress(round_start_wns);
  }

  timing.updateIncremental();
  const auto fin = eval.measureAuthoritativeBaseline({}, {});
  res.wns_after_s = fin.global_wns;
  res.tns_after_s = fin.global_tns;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// =============================================================================
// Engine A1-Batch: Wave-Batched Arrival-Aware Low-Stack & XOR3 Decomposer
// =============================================================================

namespace {

// <1us exact 64-bit truth-table equivalence proof for single-gate n<=6 replacements.
// Handles duplicate/tied input nets on the original gate cleanly by projecting both the
// original master truth table and the candidate MappedCone onto the deduplicated PI vector.
bool verifySingleGateMappedConeTt6(const ieco::DesignView& design,
                                   const CellCandidates& candidates,
                                   ieco::InstId orig_inst,
                                   const ieco::MappedCone& mapped) {
  if (mapped.nodes.empty() || mapped.output_driver_signals.size() != 1u) return false;
  const auto* orig_ci = candidates.info(design.instMaster(orig_inst));
  if (!orig_ci || !orig_ci->has_truth_table || orig_ci->num_inputs < 1u ||
      orig_ci->num_inputs > 6u ||
      orig_ci->sorted_input_terms.size() != orig_ci->num_inputs) {
    return false;
  }

  // Map each input port of orig_inst to its net, and build deduplicated PI net list.
  std::unordered_map<std::string, ieco::NetId> orig_port_net;
  std::vector<ieco::NetId> uniq_pis;
  std::unordered_map<ieco::NetId, uint32_t> net_to_var;
  for (ieco::PinId p : design.instPins(orig_inst)) {
    if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
    const ieco::NetId n = design.pinNet(p);
    if (n == ieco::kInvalidId || !design.isNetAlive(n)) return false;
    orig_port_net[std::string(design.pinTermName(p))] = n;
    if (net_to_var.find(n) == net_to_var.end()) {
      const uint32_t idx = static_cast<uint32_t>(uniq_pis.size());
      if (idx >= 6u) return false;
      net_to_var[n] = idx;
      uniq_pis.push_back(n);
    }
  }
  if (uniq_pis.empty()) return false;
  const uint32_t n_var = static_cast<uint32_t>(uniq_pis.size());
  const uint32_t total_bits = 1u << n_var;

  auto varMask6 = [&](uint32_t v) -> uint64_t {
    uint64_t m = 0;
    for (uint32_t b = 0; b < total_bits; ++b) {
      if ((b >> v) & 1u) m |= (uint64_t(1) << b);
    }
    return m;
  };

  // Compute golden 64-bit truth table of orig_inst over uniq_pis.
  std::vector<uint64_t> orig_in_tt(orig_ci->num_inputs, 0ULL);
  for (uint32_t k = 0; k < orig_ci->num_inputs; ++k) {
    auto it = orig_port_net.find(orig_ci->sorted_input_terms[k]);
    if (it == orig_port_net.end()) return false;
    orig_in_tt[k] = varMask6(net_to_var.at(it->second));
  }
  uint64_t golden_tt = 0ULL;
  for (uint32_t b = 0; b < total_bits; ++b) {
    uint32_t idx = 0;
    for (uint32_t k = 0; k < orig_ci->num_inputs; ++k) {
      idx |= static_cast<uint32_t>((orig_in_tt[k] >> b) & 1ULL) << k;
    }
    if ((orig_ci->truth_table >> idx) & 1ULL) golden_tt |= (uint64_t(1) << b);
  }

  // Evaluate candidate MappedCone over the exact same uniq_pis.
  const uint32_t num_pis = static_cast<uint32_t>(mapped.input_nets.size());
  std::vector<uint64_t> sig_tt(num_pis + mapped.nodes.size(), 0ULL);
  for (uint32_t i = 0; i < num_pis; ++i) {
    auto it = net_to_var.find(mapped.input_nets[i]);
    if (it == net_to_var.end()) return false;
    sig_tt[i] = varMask6(it->second);
  }
  for (size_t ni = 0; ni < mapped.nodes.size(); ++ni) {
    const auto& mn = mapped.nodes[ni];
    const auto* nci = candidates.info(mn.master);
    if (!nci || !nci->has_truth_table || nci->num_inputs < 1u || nci->num_inputs > 6u ||
        nci->sorted_input_terms.size() != nci->num_inputs) {
      return false;
    }
    std::vector<uint64_t> in_tt(nci->num_inputs, 0ULL);
    for (uint32_t k = 0; k < nci->num_inputs; ++k) {
      bool found = false;
      for (const auto& [pname, sig] : mn.input_connections) {
        if (pname == nci->sorted_input_terms[k]) {
          if (sig >= num_pis + ni) return false;
          in_tt[k] = sig_tt[sig];
          found = true;
          break;
        }
      }
      if (!found) return false;
    }
    uint64_t node_tt = 0ULL;
    for (uint32_t b = 0; b < total_bits; ++b) {
      uint32_t idx = 0;
      for (uint32_t k = 0; k < nci->num_inputs; ++k) {
        idx |= static_cast<uint32_t>((in_tt[k] >> b) & 1ULL) << k;
      }
      if ((nci->truth_table >> idx) & 1ULL) node_tt |= (uint64_t(1) << b);
    }
    sig_tt[num_pis + ni] = node_tt;
  }

  const uint32_t out_sig = mapped.output_driver_signals[0];
  if (out_sig >= sig_tt.size()) return false;
  return sig_tt[out_sig] == golden_tt;
}

// Evaluate NLDM worst output arrival of `inst` if instantiated with candidate equivalent master
// `eval_mid` (with optional upstream receiver-cap penalty relative to `inst`'s current master).
bool predictSingleGateWorstArrivalForMaster(const ieco::DesignView& design,
                                            const ieco::TimingView& timing,
                                            const analysis::TechDesignScale& scale,
                                            ieco::InstId inst, ieco::MasterId eval_mid,
                                            const std::string& out_term, float ext_out_cap_f,
                                            bool include_upstream_delta_cap_pen,
                                            double& out_arr_s) {
  const ieco::MasterId orig_mid = design.instMaster(inst);
  if (eval_mid == ieco::kInvalidId) return false;
  const float eval_mc = timing.masterMaxCap(eval_mid, out_term);
  if (eval_mid != orig_mid && std::isfinite(eval_mc) && eval_mc > 0.0f &&
      ext_out_cap_f > eval_mc * 1.05f) {
    return false;
  }

  const ieco::PointDbu inst_loc = design.instLocation(inst);
  const int dbu_per_um = std::max(1, design.dbuPerMicron());
  const double default_slew = std::max(5e-12, static_cast<double>(scale.slew_typ));
  const double row_um =
      static_cast<double>(std::max(1, scale.row_h_dbu)) / std::max(1, scale.dbu_per_micron);
  const double base_len_um = std::max(1.0, 20.0 * row_um);
  const double rw_ohm_um =
      (scale.r_wire_base > 0.0f) ? (static_cast<double>(scale.r_wire_base) / base_len_um) : 0.4;
  const double cw_f_um =
      (scale.c_wire_base > 0.0f) ? (static_cast<double>(scale.c_wire_base) / base_len_um) : 2e-16;

  double worst_arr = -1e18;
  bool any_arc = false;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
    const ieco::NetId inet = design.pinNet(p);
    if (inet == ieco::kInvalidId || !design.isNetAlive(inet)) return false;
    const ieco::PinId drv = design.netDriverPin(inet);
    double ar = 0.0, af = 0.0, sr = default_slew, sf = default_slew;
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      const float r = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float f = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float tr = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float tf = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (std::isfinite(r) && r > -1e10f && r < 1e10f) ar = r;
      if (std::isfinite(f) && f > -1e10f && f < 1e10f) af = f;
      if (std::isfinite(tr) && tr > 0.0f && tr < 1e-6f) sr = tr;
      if (std::isfinite(tf) && tf > 0.0f && tf < 1e-6f) sf = tf;
    }
    const std::string tname(design.pinTermName(p));
    const float cr =
        timing.masterPinCap(eval_mid, tname, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float cf =
        timing.masterPinCap(eval_mid, tname, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    const float pin_c = std::max({1e-16f, cr, cf});

    double up_pen = 0.0;
    if (include_upstream_delta_cap_pen && eval_mid != orig_mid && drv != ieco::kInvalidId &&
        design.isPinAlive(drv) && !design.pinIsIoPort(drv)) {
      const float ocr =
          timing.masterPinCap(orig_mid, tname, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float ocf =
          timing.masterPinCap(orig_mid, tname, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float orig_pin_c = std::max({1e-16f, ocr, ocf});
      const float dcap = pin_c - orig_pin_c;
      if (dcap > 0.0f) {
        const ieco::InstId di = design.pinInst(drv);
        if (di != ieco::kInvalidId && design.isInstAlive(di)) {
          const ieco::MasterId dmid = design.instMaster(di);
          const float dmc = timing.masterMaxCap(dmid, std::string(design.pinTermName(drv)));
          const float cur_nc = timing.netTotalCap(inet, ieco::CornerMode::kLate);
          if (std::isfinite(dmc) && dmc > 0.0f && std::isfinite(cur_nc) &&
              cur_nc + dcap > dmc * 0.95f) {
            return false;
          }
          const float dr = timing.masterDriveResistance(dmid, ieco::CornerMode::kLate);
          if (std::isfinite(dr) && dr > 0.0f) {
            up_pen = static_cast<double>(dcap) * static_cast<double>(dr) * 1.15;
          }
        }
      }
    }

    const double wire_um = distManhattanUm(netDriverLocation(design, inet), inst_loc, dbu_per_um);
    const double wire_c = cw_f_um * wire_um;
    const double wire_r = rw_ohm_um * wire_um;
    const double wire_elmore = wire_r * (0.5 * wire_c + pin_c);

    const double in_ar = ar + up_pen + wire_elmore;
    const double in_af = af + up_pen + wire_elmore;
    const double in_sr = std::sqrt(sr * sr + 2.2 * wire_elmore * 2.2 * wire_elmore);
    const double in_sf = std::sqrt(sf * sf + 2.2 * wire_elmore * 2.2 * wire_elmore);
    const double in_slew = std::clamp(std::max(in_sr, in_sf), 1e-12, 2e-9);
    const double in_arr = std::max(in_ar, in_af);

    const auto arc_r = timing.predictCellArc(
        eval_mid, tname, out_term, ext_out_cap_f, static_cast<float>(in_slew),
        ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto arc_f = timing.predictCellArc(
        eval_mid, tname, out_term, ext_out_cap_f, static_cast<float>(in_slew),
        ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    if (!arc_r.valid && !arc_f.valid) return false;
    if (eval_mid != orig_mid && timing.hasDualCorner()) {
      const auto ea_r = timing.predictCellArc(
          eval_mid, tname, out_term, ext_out_cap_f, static_cast<float>(in_slew),
          ieco::CornerMode::kEarly, ieco::RiseFall::kRise);
      if (!ea_r.valid) return false;
    }
    double d_arc = 0.0;
    if (arc_r.valid) d_arc = std::max(d_arc, static_cast<double>(arc_r.delay_s));
    if (arc_f.valid) d_arc = std::max(d_arc, static_cast<double>(arc_f.delay_s));
    worst_arr = std::max(worst_arr, in_arr + d_arc);
    any_arc = true;
  }
  if (!any_arc) return false;
  out_arr_s = worst_arr;
  return true;
}

bool predictSingleGateWorstArrival(const ieco::DesignView& design, const ieco::TimingView& timing,
                                   const analysis::TechDesignScale& scale, ieco::InstId inst,
                                   const std::string& out_term, float ext_out_cap_f,
                                   double& out_arr_s) {
  return predictSingleGateWorstArrivalForMaster(design, timing, scale, inst,
                                                design.instMaster(inst), out_term, ext_out_cap_f,
                                                /*include_upstream_delta_cap_pen=*/false, out_arr_s);
}

// Symmetric best-drive reference: compute the fastest legal same-function Liberty drive of `inst`
// (including upstream receiver-cap penalty & max-cap guard) so structural decomposition is ONLY
// credited for gains strictly beyond simple same-function gate sizing!
bool predictBestDriveOriginalArrival(const ieco::DesignView& design, const ieco::TimingView& timing,
                                     const analysis::TechDesignScale& scale,
                                     const CellCandidates& candidates, ieco::InstId inst,
                                     const std::string& out_term, float ext_out_cap_f,
                                     double& out_best_arr_s) {
  double best_arr = 0.0;
  if (!predictSingleGateWorstArrival(design, timing, scale, inst, out_term, ext_out_cap_f,
                                     best_arr)) {
    return false;
  }
  const ieco::MasterId orig_mid = design.instMaster(inst);
  for (ieco::MasterId eq_mid : candidates.equivMasters(orig_mid)) {
    if (eq_mid == orig_mid || !design.isMasterCore(eq_mid) || design.isDontUseMaster(eq_mid)) {
      continue;
    }
    double eq_arr = 0.0;
    if (predictSingleGateWorstArrivalForMaster(design, timing, scale, inst, eq_mid, out_term,
                                               ext_out_cap_f,
                                               /*include_upstream_delta_cap_pen=*/true, eq_arr)) {
      if (eq_arr < best_arr) best_arr = eq_arr;
    }
  }
  out_best_arr_s = best_arr;
  return true;
}

struct InvDrivePat {
  ieco::MasterId master = ieco::kInvalidId;
  std::string out_term;
  std::string in_term;
  float cap_in = 0.0f;
  float max_cap_f = 0.0f;
  double area_dbu2 = 0.0;
  int32_t w = 0;
  int32_t h = 0;
  int vt_rank = 0;
};

struct Xor2DrivePat {
  ieco::MasterId master = ieco::kInvalidId;
  std::string out_term;
  std::string in0;
  std::string in1;
  float pin_cap0 = 0.0f;
  float pin_cap1 = 0.0f;
  float max_cap_f = 0.0f;
  double area_dbu2 = 0.0;
  int32_t w = 0;
  int32_t h = 0;
  int vt_rank = 0;
};

struct Xor2DriveCatalog {
  std::vector<Xor2DrivePat> xor2;
  std::vector<Xor2DrivePat> xnor2;

  void build(const ieco::DesignView& design, const ieco::TimingView& timing,
             const CellCandidates& candidates) {
    xor2.clear();
    xnor2.clear();
    const uint32_t nm = design.numMasters();
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid) || design.isDontUseMaster(mid)) continue;
      if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
          timing.isMasterThreeState(mid)) {
        continue;
      }
      const auto* ci = candidates.info(mid);
      if (!ci || !ci->has_truth_table || ci->is_delay_cell || ci->num_inputs != 2u ||
          ci->sorted_input_terms.size() != 2u || ci->output_term.empty()) {
        continue;
      }
      const bool is_x2 = (ci->truth_table == 0x6u);
      const bool is_xn2 = (ci->truth_table == 0x9u);
      if (!is_x2 && !is_xn2) continue;

      const auto probe = timing.predictCellArc(
          mid, ci->sorted_input_terms[0], ci->output_term,
          std::max(1e-15f, ci->input_cap_f * 2.0f), 20e-12f, ieco::CornerMode::kLate,
          ieco::RiseFall::kRise);
      if (!probe.valid) continue;
      if (timing.hasDualCorner()) {
        const auto pe = timing.predictCellArc(
            mid, ci->sorted_input_terms[0], ci->output_term,
            std::max(1e-15f, ci->input_cap_f * 2.0f), 20e-12f, ieco::CornerMode::kEarly,
            ieco::RiseFall::kRise);
        if (!pe.valid) continue;
      }

      Xor2DrivePat p;
      p.master = mid;
      p.out_term = ci->output_term;
      p.in0 = ci->sorted_input_terms[0];
      p.in1 = ci->sorted_input_terms[1];
      p.pin_cap0 = std::max(
          {1e-16f, timing.masterPinCap(mid, p.in0, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
           timing.masterPinCap(mid, p.in0, ieco::CornerMode::kLate, ieco::RiseFall::kFall)});
      p.pin_cap1 = std::max(
          {1e-16f, timing.masterPinCap(mid, p.in1, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
           timing.masterPinCap(mid, p.in1, ieco::CornerMode::kLate, ieco::RiseFall::kFall)});
      p.max_cap_f = timing.masterMaxCap(mid, p.out_term);
      p.area_dbu2 = ci->area_dbu2;
      const auto sz = design.masterSize(mid);
      p.w = sz.w;
      p.h = sz.h;
      p.vt_rank = ci->vt_rank;
      if (is_x2) xor2.push_back(std::move(p));
      else xnor2.push_back(std::move(p));
    }
    auto keepFastVt = [](std::vector<Xor2DrivePat>& v) {
      if (v.empty()) return;
      std::sort(v.begin(), v.end(), [](const Xor2DrivePat& a, const Xor2DrivePat& b) {
        if (a.vt_rank != b.vt_rank) return a.vt_rank > b.vt_rank;
        return a.area_dbu2 < b.area_dbu2;
      });
      const int best_vt = v.front().vt_rank;
      std::vector<Xor2DrivePat> fast;
      for (const auto& x : v) {
        if (x.vt_rank == best_vt) fast.push_back(x);
      }
      if (!fast.empty()) v.swap(fast);
      // Keep full fast-VT drive ladder (do not truncate high drives!).
      if (v.size() > 20u) v.resize(20u);
    };
    keepFastVt(xor2);
    keepFastVt(xnor2);
  }
};

// Arrival-aware 2-gate XOR3/XNOR3 -> {XOR2,XNOR2}(e0, e1) + {XOR2,XNOR2}(inner, late) builder,
// PLUS Liberty-crossover 3-gate `{inner -> compact_root -> strong_INV}` option
// for heavy-load outputs where a compact XOR2/XNOR2 driving a strong inverter beats any monolithic
// high-drive XOR2/XNOR2, with exact upstream R_drv * Delta_C_in leaf pricing & area-price scoring.
bool buildBestXor3Decomp(const ieco::DesignView& design, const ieco::TimingView& timing,
                         const analysis::TechDesignScale& scale, const Xor2DriveCatalog& xcat,
                         const ObstacleProjector& proj, ieco::NetId out_net,
                         const std::vector<ieco::NetId>& in_nets, bool is_xnor3,
                         ieco::PointDbu target_out_loc, float ext_out_cap_f,
                         double area_price_s_per_dbu2,
                         const std::unordered_map<ieco::NetId, float>* orig_pi_cap,
                         const std::string& prefix, ieco::MappedCone& out_mapped,
                         double& out_pred_arr_s, double& out_area_dbu2,
                         const std::vector<InvDrivePat>* inv_pool = nullptr,
                         double cw_f_um_override = 0.0) {
  if (in_nets.size() != 3u || (xcat.xor2.empty() && xcat.xnor2.empty())) return false;

  const int dbu_per_um = std::max(1, design.dbuPerMicron());
  const double default_slew = std::max(5e-12, static_cast<double>(scale.slew_typ));
  const double row_um =
      static_cast<double>(std::max(1, scale.row_h_dbu)) / std::max(1, scale.dbu_per_micron);
  const double base_len_um = std::max(1.0, 20.0 * row_um);
  const double rw_ohm_um =
      (scale.r_wire_base > 0.0f) ? (static_cast<double>(scale.r_wire_base) / base_len_um) : 0.4;
  const double cw_f_um =
      (cw_f_um_override > 0.0)
          ? cw_f_um_override
          : ((scale.c_wire_base > 0.0f) ? (static_cast<double>(scale.c_wire_base) / base_len_um)
                                        : 2e-16);

  struct LeafT {
    ieco::NetId net = ieco::kInvalidId;
    double arr = 0.0;
    double slew = 20e-12;
    ieco::PointDbu loc{0, 0};
    double orig_cap_f = 0.0;
    double drv_r_ohm = 0.0;
    double cap_headroom_f = std::numeric_limits<double>::infinity();
  };
  std::array<LeafT, 3> leaves;
  for (size_t i = 0; i < 3u; ++i) {
    leaves[i].net = in_nets[i];
    leaves[i].loc = netDriverLocation(design, in_nets[i]);
    if (orig_pi_cap) {
      auto oit = orig_pi_cap->find(in_nets[i]);
      if (oit != orig_pi_cap->end()) leaves[i].orig_cap_f = static_cast<double>(oit->second);
    }
    const ieco::PinId drv = design.netDriverPin(in_nets[i]);
    double ar = 0.0, af = 0.0, sr = default_slew, sf = default_slew;
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      const float r = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float f = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float tr = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float tf = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (std::isfinite(r) && r > -1e10f && r < 1e10f) ar = r;
      if (std::isfinite(f) && f > -1e10f && f < 1e10f) af = f;
      if (std::isfinite(tr) && tr > 0.0f && tr < 1e-6f) sr = tr;
      if (std::isfinite(tf) && tf > 0.0f && tf < 1e-6f) sf = tf;
      if (!design.pinIsIoPort(drv)) {
        const ieco::InstId di = design.pinInst(drv);
        if (di != ieco::kInvalidId && design.isInstAlive(di)) {
          const ieco::MasterId dmid = design.instMaster(di);
          const float dr = timing.masterDriveResistance(dmid, ieco::CornerMode::kLate);
          if (std::isfinite(dr) && dr > 0.0f && dr < 1e7f) {
            leaves[i].drv_r_ohm = static_cast<double>(dr);
          }
          const float dmc = timing.masterMaxCap(dmid, std::string(design.pinTermName(drv)));
          const float cur_nc = timing.netTotalCap(in_nets[i], ieco::CornerMode::kLate);
          if (std::isfinite(dmc) && dmc > 0.0f && std::isfinite(cur_nc) && cur_nc >= 0.0f) {
            leaves[i].cap_headroom_f = static_cast<double>(dmc * 0.94f - cur_nc);
          }
        }
      }
    }
    leaves[i].arr = std::max(ar, af);
    leaves[i].slew = std::max(sr, sf);
  }
  std::sort(leaves.begin(), leaves.end(),
            [](const LeafT& a, const LeafT& b) { return a.arr < b.arr; });

  const ieco::PointDbu inner_loc = proj.project(
      componentMedian({leaves[0].loc, leaves[1].loc, target_out_loc}), scale.row_h_dbu,
      scale.row_h_dbu);
  const ieco::PointDbu root_loc = proj.project(
      componentMedian({inner_loc, leaves[2].loc, target_out_loc}), scale.row_h_dbu,
      scale.row_h_dbu);

  const double d0_um = distManhattanUm(leaves[0].loc, inner_loc, dbu_per_um);
  const double d1_um = distManhattanUm(leaves[1].loc, inner_loc, dbu_per_um);
  const double d2_um = distManhattanUm(leaves[2].loc, root_loc, dbu_per_um);
  const double di_um = distManhattanUm(inner_loc, root_loc, dbu_per_um);

  const Xor2DrivePat* best_inner = nullptr;
  const Xor2DrivePat* best_root = nullptr;
  const InvDrivePat* best_out_inv = nullptr;
  bool best_inner_swap = false;
  bool best_root_swap = false;
  double best_obj = std::numeric_limits<double>::infinity();
  double best_arr = std::numeric_limits<double>::infinity();
  double best_area = std::numeric_limits<double>::infinity();

  // Algebraically exact polarity pairs:
  //   Direct (out_inv=false):
  //     inner_xnor=false: inner=XOR2(e0,e1),  root=(is_xnor3 ? XNOR2 : XOR2)
  //     inner_xnor=true:  inner=XNOR2(e0,e1), root=(is_xnor3 ? XOR2  : XNOR2)
  //   Buffered via strong output INV (out_inv=true, flips root polarity):
  //     inner_xnor=false: inner=XOR2(e0,e1),  root=(is_xnor3 ? XOR2  : XNOR2) -> INV
  //     inner_xnor=true:  inner=XNOR2(e0,e1), root=(is_xnor3 ? XNOR2 : XOR2)  -> INV
  const int max_out_modes = (inv_pool && !inv_pool->empty()) ? 2 : 1;
  for (int out_mode = 0; out_mode < max_out_modes; ++out_mode) {
    const bool use_out_inv = (out_mode == 1);
    const size_t n_inv_iters = use_out_inv ? inv_pool->size() : 1u;
    for (size_t inv_idx = 0; inv_idx < n_inv_iters; ++inv_idx) {
      const InvDrivePat* cur_inv = use_out_inv ? &(*inv_pool)[inv_idx] : nullptr;
      if (cur_inv && cur_inv->max_cap_f > 0.0f && ext_out_cap_f > cur_inv->max_cap_f * 1.05f) {
        continue;
      }
      const double dr_inv_um =
          cur_inv ? distManhattanUm(root_loc, target_out_loc, dbu_per_um) : 0.0;
      const float root_out_cap_f =
          cur_inv ? static_cast<float>(cur_inv->cap_in + cw_f_um * dr_inv_um) : ext_out_cap_f;
      const double wr_inv_el =
          cur_inv ? ((rw_ohm_um * dr_inv_um) * (0.5 * cw_f_um * dr_inv_um + cur_inv->cap_in))
                  : 0.0;

      for (int inner_xnor = 0; inner_xnor < 2; ++inner_xnor) {
        const auto& inner_pool = inner_xnor ? xcat.xnor2 : xcat.xor2;
        const bool root_is_xnor = (is_xnor3 ^ (inner_xnor != 0) ^ use_out_inv);
        const auto& root_pool = root_is_xnor ? xcat.xnor2 : xcat.xor2;
        if (inner_pool.empty() || root_pool.empty()) continue;

        // When using an output INV, only compact root drives (smallest 6 in root_pool) need to be
        // tested since the strong INV absorbs the heavy ext_out_cap_f.
        const size_t root_limit =
            use_out_inv ? std::min<size_t>(root_pool.size(), 6u) : root_pool.size();
        for (size_t rpi = 0; rpi < root_limit; ++rpi) {
          const auto& rp = root_pool[rpi];
          if (rp.max_cap_f > 0.0f && root_out_cap_f > rp.max_cap_f * 1.05f) continue;
          for (int swap_r = 0; swap_r < 2; ++swap_r) {
            const float c_in_root = swap_r ? rp.pin_cap1 : rp.pin_cap0;
            const float c_late_root = swap_r ? rp.pin_cap0 : rp.pin_cap1;
            const double dc2 = static_cast<double>(c_late_root) - leaves[2].orig_cap_f;
            if (orig_pi_cap && dc2 > 0.0 && dc2 > leaves[2].cap_headroom_f) continue;
            const double up2_pen =
                (orig_pi_cap && leaves[2].drv_r_ohm > 0.0) ? (leaves[2].drv_r_ohm * dc2) : 0.0;

            const std::string& term_inner = swap_r ? rp.in1 : rp.in0;
            const std::string& term_late = swap_r ? rp.in0 : rp.in1;
            const float inner_load_f = static_cast<float>(c_in_root + cw_f_um * di_um);

            // Evaluate late pin -> root output arc once per (rp, swap_r)
            const double w2_c = cw_f_um * d2_um;
            const double w2_r = rw_ohm_um * d2_um;
            const double w2_el = w2_r * (0.5 * w2_c + c_late_root);
            const double late_slew = std::clamp(
                std::sqrt(leaves[2].slew * leaves[2].slew + 2.2 * w2_el * 2.2 * w2_el), 1e-12,
                2e-9);
            const auto r_late_r = timing.predictCellArc(
                rp.master, term_late, rp.out_term, root_out_cap_f, static_cast<float>(late_slew),
                ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const auto r_late_f = timing.predictCellArc(
                rp.master, term_late, rp.out_term, root_out_cap_f, static_cast<float>(late_slew),
                ieco::CornerMode::kLate, ieco::RiseFall::kFall);
            if (!r_late_r.valid || !r_late_f.valid) continue;
            const double late_out_arr =
                leaves[2].arr + up2_pen + w2_el +
                std::max(static_cast<double>(r_late_r.delay_s),
                         static_cast<double>(r_late_f.delay_s));
            const double late_out_slew =
                std::max(default_slew * 0.25, std::max(static_cast<double>(r_late_r.slew_s),
                                                       static_cast<double>(r_late_f.slew_s)));

            for (const auto& ip : inner_pool) {
              if (ip.max_cap_f > 0.0f && inner_load_f > ip.max_cap_f * 1.05f) continue;
              for (int swap_i = 0; swap_i < 2; ++swap_i) {
                const float c0 = swap_i ? ip.pin_cap1 : ip.pin_cap0;
                const float c1 = swap_i ? ip.pin_cap0 : ip.pin_cap1;
                const double dc0 = static_cast<double>(c0) - leaves[0].orig_cap_f;
                const double dc1 = static_cast<double>(c1) - leaves[1].orig_cap_f;
                if (orig_pi_cap && ((dc0 > 0.0 && dc0 > leaves[0].cap_headroom_f) ||
                                    (dc1 > 0.0 && dc1 > leaves[1].cap_headroom_f))) {
                  continue;
                }
                const double up0_pen =
                    (orig_pi_cap && leaves[0].drv_r_ohm > 0.0) ? (leaves[0].drv_r_ohm * dc0) : 0.0;
                const double up1_pen =
                    (orig_pi_cap && leaves[1].drv_r_ohm > 0.0) ? (leaves[1].drv_r_ohm * dc1) : 0.0;
                const std::string& t0 = swap_i ? ip.in1 : ip.in0;
                const std::string& t1 = swap_i ? ip.in0 : ip.in1;

                const double w0_c = cw_f_um * d0_um;
                const double w0_el = (rw_ohm_um * d0_um) * (0.5 * w0_c + c0);
                const double w1_c = cw_f_um * d1_um;
                const double w1_el = (rw_ohm_um * d1_um) * (0.5 * w1_c + c1);
                const double s0 = std::clamp(
                    std::sqrt(leaves[0].slew * leaves[0].slew + 2.2 * w0_el * 2.2 * w0_el), 1e-12,
                    2e-9);
                const double s1 = std::clamp(
                    std::sqrt(leaves[1].slew * leaves[1].slew + 2.2 * w1_el * 2.2 * w1_el), 1e-12,
                    2e-9);

                const auto i0_r = timing.predictCellArc(ip.master, t0, ip.out_term, inner_load_f,
                                                        static_cast<float>(s0),
                                                        ieco::CornerMode::kLate,
                                                        ieco::RiseFall::kRise);
                const auto i0_f = timing.predictCellArc(ip.master, t0, ip.out_term, inner_load_f,
                                                        static_cast<float>(s0),
                                                        ieco::CornerMode::kLate,
                                                        ieco::RiseFall::kFall);
                const auto i1_r = timing.predictCellArc(ip.master, t1, ip.out_term, inner_load_f,
                                                        static_cast<float>(s1),
                                                        ieco::CornerMode::kLate,
                                                        ieco::RiseFall::kRise);
                const auto i1_f = timing.predictCellArc(ip.master, t1, ip.out_term, inner_load_f,
                                                        static_cast<float>(s1),
                                                        ieco::CornerMode::kLate,
                                                        ieco::RiseFall::kFall);
                if (!i0_r.valid || !i0_f.valid || !i1_r.valid || !i1_f.valid) continue;

                const double a0 = leaves[0].arr + up0_pen + w0_el +
                                  std::max(static_cast<double>(i0_r.delay_s),
                                           static_cast<double>(i0_f.delay_s));
                const double a1 = leaves[1].arr + up1_pen + w1_el +
                                  std::max(static_cast<double>(i1_r.delay_s),
                                           static_cast<double>(i1_f.delay_s));
                const double inner_arr = std::max(a0, a1);
                const double inner_slew = std::max(
                    default_slew * 0.25,
                    (a0 >= a1) ? std::max(static_cast<double>(i0_r.slew_s),
                                          static_cast<double>(i0_f.slew_s))
                               : std::max(static_cast<double>(i1_r.slew_s),
                                          static_cast<double>(i1_f.slew_s)));

                const double wi_el = (rw_ohm_um * di_um) * (0.5 * cw_f_um * di_um + c_in_root);
                const double rs_in = std::clamp(
                    std::sqrt(inner_slew * inner_slew + 2.2 * wi_el * 2.2 * wi_el), 1e-12, 2e-9);
                const auto ri_r = timing.predictCellArc(rp.master, term_inner, rp.out_term,
                                                        root_out_cap_f, static_cast<float>(rs_in),
                                                        ieco::CornerMode::kLate,
                                                        ieco::RiseFall::kRise);
                const auto ri_f = timing.predictCellArc(rp.master, term_inner, rp.out_term,
                                                        root_out_cap_f, static_cast<float>(rs_in),
                                                        ieco::CornerMode::kLate,
                                                        ieco::RiseFall::kFall);
                if (!ri_r.valid || !ri_f.valid) continue;

                const double inner_out_arr =
                    inner_arr + wi_el +
                    std::max(static_cast<double>(ri_r.delay_s), static_cast<double>(ri_f.delay_s));
                const double inner_out_slew =
                    std::max(default_slew * 0.25, std::max(static_cast<double>(ri_r.slew_s),
                                                           static_cast<double>(ri_f.slew_s)));

                double tot_arr = std::max(late_out_arr, inner_out_arr);
                double tot_area = ip.area_dbu2 + rp.area_dbu2;
                if (cur_inv) {
                  const double mid_slew =
                      (late_out_arr >= inner_out_arr) ? late_out_slew : inner_out_slew;
                  const double inv_in_slew = std::clamp(
                      std::sqrt(mid_slew * mid_slew + 2.2 * wr_inv_el * 2.2 * wr_inv_el), 1e-12,
                      2e-9);
                  const auto ir = timing.predictCellArc(
                      cur_inv->master, cur_inv->in_term, cur_inv->out_term, ext_out_cap_f,
                      static_cast<float>(inv_in_slew), ieco::CornerMode::kLate,
                      ieco::RiseFall::kRise);
                  const auto ifa = timing.predictCellArc(
                      cur_inv->master, cur_inv->in_term, cur_inv->out_term, ext_out_cap_f,
                      static_cast<float>(inv_in_slew), ieco::CornerMode::kLate,
                      ieco::RiseFall::kFall);
                  if (!ir.valid || !ifa.valid) continue;
                  tot_arr += wr_inv_el + std::max(static_cast<double>(ir.delay_s),
                                                  static_cast<double>(ifa.delay_s));
                  tot_area += cur_inv->area_dbu2;
                }
                const double obj = tot_arr + area_price_s_per_dbu2 * tot_area;
                if (obj + 0.5e-12 < best_obj ||
                    (std::abs(obj - best_obj) <= 0.5e-12 && tot_area < best_area)) {
                  best_obj = obj;
                  best_arr = tot_arr;
                  best_area = tot_area;
                  best_inner = &ip;
                  best_root = &rp;
                  best_out_inv = cur_inv;
                  best_inner_swap = (swap_i != 0);
                  best_root_swap = (swap_r != 0);
                }
              }
            }
          }
        }
      }
    }
  }
  if (!best_inner || !best_root) return false;

  out_mapped = {};
  out_mapped.name_prefix = prefix;
  out_mapped.input_nets = {leaves[0].net, leaves[1].net, leaves[2].net};
  out_mapped.output_nets = {out_net};

  ieco::MappedConeNode n0;
  n0.master = best_inner->master;
  n0.location = proj.project(inner_loc, best_inner->w, best_inner->h);
  n0.name_hint = prefix + "_x0";
  n0.output_port_name = best_inner->out_term;
  if (best_inner_swap) {
    n0.input_connections = {{best_inner->in0, 1u}, {best_inner->in1, 0u}};
  } else {
    n0.input_connections = {{best_inner->in0, 0u}, {best_inner->in1, 1u}};
  }

  ieco::MappedConeNode n1;
  n1.master = best_root->master;
  n1.location = proj.project(root_loc, best_root->w, best_root->h);
  n1.name_hint = prefix + "_x1";
  n1.output_port_name = best_root->out_term;
  if (best_root_swap) {
    n1.input_connections = {{best_root->in0, 2u}, {best_root->in1, 3u}};
  } else {
    n1.input_connections = {{best_root->in0, 3u}, {best_root->in1, 2u}};
  }
  out_mapped.nodes.push_back(std::move(n0));
  out_mapped.nodes.push_back(std::move(n1));
  if (best_out_inv) {
    ieco::MappedConeNode n2;
    n2.master = best_out_inv->master;
    n2.location = proj.project(target_out_loc, best_out_inv->w, best_out_inv->h);
    n2.name_hint = prefix + "_inv";
    n2.output_port_name = best_out_inv->out_term;
    n2.input_connections = {{best_out_inv->in_term, 4u}};
    out_mapped.nodes.push_back(std::move(n2));
    out_mapped.output_driver_signals = {5u};
  } else {
    out_mapped.output_driver_signals = {4u};
  }
  out_pred_arr_s = best_arr;
  out_area_dbu2 = best_area;
  return true;
}

struct Mux2DrivePat {
  ieco::MasterId master = ieco::kInvalidId;
  std::string out_term;
  std::string s_term;
  std::string d1_term;
  std::string d0_term;
  bool inverted = false;
  float cap_s = 0.0f;
  float cap_d1 = 0.0f;
  float cap_d0 = 0.0f;
  float max_cap_f = 0.0f;
  double area_dbu2 = 0.0;
  int32_t w = 0;
  int32_t h = 0;
  int vt_rank = 0;
};

struct MuxInvCatalog {
  std::vector<Mux2DrivePat> muxes;
  std::vector<InvDrivePat> invs;

  bool valid() const { return !muxes.empty() && !invs.empty(); }

  void build(const ieco::DesignView& design, const ieco::TimingView& timing,
             const CellCandidates& candidates) {
    muxes.clear();
    invs.clear();
    const uint32_t nm = design.numMasters();
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid) || design.isDontUseMaster(mid)) continue;
      if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
          timing.isMasterThreeState(mid)) {
        continue;
      }
      const auto* ci = candidates.info(mid);
      if (!ci || !ci->has_truth_table || ci->is_delay_cell || ci->output_term.empty()) continue;

      if (ci->num_inputs == 1u && ci->sorted_input_terms.size() == 1u &&
          (ci->truth_table & 0x3u) == 0x1u) {
        const auto probe = timing.predictCellArc(
            mid, ci->sorted_input_terms[0], ci->output_term,
            std::max(1e-15f, ci->input_cap_f * 2.0f), 20e-12f, ieco::CornerMode::kLate,
            ieco::RiseFall::kRise);
        if (!probe.valid) continue;
        if (timing.hasDualCorner()) {
          const auto pe = timing.predictCellArc(
              mid, ci->sorted_input_terms[0], ci->output_term,
              std::max(1e-15f, ci->input_cap_f * 2.0f), 20e-12f, ieco::CornerMode::kEarly,
              ieco::RiseFall::kRise);
          if (!pe.valid) continue;
        }
        InvDrivePat ip;
        ip.master = mid;
        ip.out_term = ci->output_term;
        ip.in_term = ci->sorted_input_terms[0];
        ip.cap_in = std::max(
            {1e-16f, timing.masterPinCap(mid, ip.in_term, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
             timing.masterPinCap(mid, ip.in_term, ieco::CornerMode::kLate, ieco::RiseFall::kFall)});
        ip.max_cap_f = timing.masterMaxCap(mid, ip.out_term);
        ip.area_dbu2 = ci->area_dbu2;
        const auto sz = design.masterSize(mid);
        ip.w = sz.w;
        ip.h = sz.h;
        ip.vt_rank = ci->vt_rank;
        invs.push_back(std::move(ip));
      } else if (ci->num_inputs == 3u) {
        std::string s_t, d1_t, d0_t;
        bool inv_m = false;
        if (!detectMux2Pins(*ci, s_t, d1_t, d0_t, inv_m)) continue;
        const auto probe = timing.predictCellArc(
            mid, s_t, ci->output_term, std::max(1e-15f, ci->input_cap_f * 2.0f), 20e-12f,
            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        if (!probe.valid) continue;
        if (timing.hasDualCorner()) {
          const auto pe = timing.predictCellArc(
              mid, s_t, ci->output_term, std::max(1e-15f, ci->input_cap_f * 2.0f), 20e-12f,
              ieco::CornerMode::kEarly, ieco::RiseFall::kRise);
          if (!pe.valid) continue;
        }
        Mux2DrivePat mp;
        mp.master = mid;
        mp.out_term = ci->output_term;
        mp.s_term = s_t;
        mp.d1_term = d1_t;
        mp.d0_term = d0_t;
        mp.inverted = inv_m;
        auto pinC = [&](const std::string& t) {
          return std::max(
              {1e-16f, timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
               timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kFall)});
        };
        mp.cap_s = pinC(s_t);
        mp.cap_d1 = pinC(d1_t);
        mp.cap_d0 = pinC(d0_t);
        mp.max_cap_f = timing.masterMaxCap(mid, mp.out_term);
        mp.area_dbu2 = ci->area_dbu2;
        const auto sz = design.masterSize(mid);
        mp.w = sz.w;
        mp.h = sz.h;
        mp.vt_rank = ci->vt_rank;
        muxes.push_back(std::move(mp));
      }
    }
    auto trimFast = [](auto& vec, size_t cap) {
      if (vec.empty()) return;
      std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
        if (a.vt_rank != b.vt_rank) return a.vt_rank > b.vt_rank;
        return a.area_dbu2 < b.area_dbu2;
      });
      const int best_vt = vec.front().vt_rank;
      std::decay_t<decltype(vec)> fast;
      for (const auto& x : vec) {
        if (x.vt_rank == best_vt) fast.push_back(x);
      }
      if (fast.size() >= 2u) vec.swap(fast);
      if (vec.size() > cap) vec.resize(cap);
    };
    // Keep full fast-VT inverter drive ladder (do NOT truncate INVX8..INVX20!).
    trimFast(invs, 20u);
    // Trim non-inverted MUX2 and inverting MUXI2 separately so BOTH polarities keep their full
    // drive ladder (essential for MUX4 -> 3x MUXI2 zero-inverter decomposition!).
    std::vector<Mux2DrivePat> mux_pos, mux_inv;
    for (auto& m : muxes) {
      if (m.inverted) {
        mux_inv.push_back(std::move(m));
      } else {
        mux_pos.push_back(std::move(m));
      }
    }
    trimFast(mux_pos, 16u);
    trimFast(mux_inv, 16u);
    muxes.clear();
    muxes.reserve(mux_pos.size() + mux_inv.size());
    for (auto& m : mux_pos) muxes.push_back(std::move(m));
    for (auto& m : mux_inv) muxes.push_back(std::move(m));
  }
};

// Pure 6-input truth-table MUX4 / MUXI4 detector (100% PDK-agnostic, zero cell-name parsing):
// Checks all C(6,2)=15 candidate select pairs (s1, s0) to see if the 4 16-bit cofactors for
// (s1, s0) in {00, 01, 10, 11} each equal a distinct single remaining input variable (or its
// complement for MUXI4).
struct Mux4PinRoles {
  std::string s1_term;
  std::string s0_term;
  std::string d00_term;
  std::string d01_term;
  std::string d10_term;
  std::string d11_term;
  bool inverted = false;
};

bool detectMux4Pins(const MasterCandidateInfo& ci, Mux4PinRoles& out) {
  if (!ci.has_truth_table || ci.num_inputs != 6u || ci.sorted_input_terms.size() != 6u) {
    return false;
  }
  static constexpr std::array<uint16_t, 4> kVar4{0xAAAAu, 0xCCCCu, 0xF0F0u, 0xFF00u};
  const uint64_t tt = ci.truth_table;
  for (int a = 0; a < 6; ++a) {
    for (int b = a + 1; b < 6; ++b) {
      int rem[4];
      int rc = 0;
      for (int i = 0; i < 6; ++i) {
        if (i != a && i != b) rem[rc++] = i;
      }
      // Cofactor for (s1=b, s0=a) -> sel = (bit_b << 1) | bit_a
      std::array<uint16_t, 4> cof = {0, 0, 0, 0};
      for (uint32_t m = 0; m < 64u; ++m) {
        if (!((tt >> m) & 1ULL)) continue;
        const uint32_t sel = (((m >> b) & 1u) << 1) | ((m >> a) & 1u);
        uint32_t ridx = 0;
        for (int k = 0; k < 4; ++k) {
          if ((m >> rem[k]) & 1u) ridx |= (1u << k);
        }
        cof[sel] |= static_cast<uint16_t>(1u << ridx);
      }
      for (int inv_mode = 0; inv_mode < 2; ++inv_mode) {
        const bool is_inv = (inv_mode == 1);
        std::array<int, 4> data_var = {-1, -1, -1, -1};
        uint8_t used_mask = 0;
        bool ok = true;
        for (int sel = 0; sel < 4; ++sel) {
          const uint16_t target = is_inv ? static_cast<uint16_t>(~cof[sel]) : cof[sel];
          int matched_k = -1;
          for (int k = 0; k < 4; ++k) {
            if (target == kVar4[k]) {
              matched_k = k;
              break;
            }
          }
          if (matched_k < 0 || ((used_mask >> matched_k) & 1u)) {
            ok = false;
            break;
          }
          used_mask |= static_cast<uint8_t>(1u << matched_k);
          data_var[sel] = rem[matched_k];
        }
        if (ok) {
          out.s0_term = ci.sorted_input_terms[a];
          out.s1_term = ci.sorted_input_terms[b];
          out.d00_term = ci.sorted_input_terms[data_var[0]];
          out.d01_term = ci.sorted_input_terms[data_var[1]];
          out.d10_term = ci.sorted_input_terms[data_var[2]];
          out.d11_term = ci.sorted_input_terms[data_var[3]];
          out.inverted = is_inv;
          return true;
        }
      }
    }
  }
  return false;
}

// Arrival-aware 6-input MUX4 / MUXI4 -> 3x MUX2 / MUXI2 decomposition:
// Evaluates BOTH select orders (s1 at root vs s0 at root) and BOTH CMOS polarity families
// ((MUX2,MUX2,MUX2) vs faster inverting (MUXI2,MUXI2,MUXI2) for non-inverted MUX4, and
// (MUX2,MUX2,MUXI2) vs (MUXI2,MUXI2,MUX2) for MUXI4), optimizing all 3 drives by exact NLDM!
bool buildBestMux4Decomp(const ieco::DesignView& design, const ieco::TimingView& timing,
                         const analysis::TechDesignScale& scale, const MuxInvCatalog& mcat,
                         const ObstacleProjector& proj, ieco::InstId inst, ieco::NetId out_net,
                         const Mux4PinRoles& roles, ieco::PointDbu target_out_loc,
                         float ext_out_cap_f, double area_price_s_per_dbu2,
                         const std::string& prefix, ieco::MappedCone& out_mapped,
                         double& out_pred_arr_s, double& out_area_dbu2) {
  if (mcat.muxes.empty()) return false;
  const int dbu_per_um = std::max(1, design.dbuPerMicron());
  const double default_slew = std::max(5e-12, static_cast<double>(scale.slew_typ));
  const double row_um =
      static_cast<double>(std::max(1, scale.row_h_dbu)) / std::max(1, scale.dbu_per_micron);
  const double base_len_um = std::max(1.0, 20.0 * row_um);
  const double rw_ohm_um =
      (scale.r_wire_base > 0.0f) ? (static_cast<double>(scale.r_wire_base) / base_len_um) : 0.4;
  const double cw_f_um =
      (scale.c_wire_base > 0.0f) ? (static_cast<double>(scale.c_wire_base) / base_len_um) : 2e-16;

  struct Leaf6 {
    ieco::NetId net = ieco::kInvalidId;
    double arr = 0.0;
    double slew = 20e-12;
    ieco::PointDbu loc{0, 0};
    double orig_cap_f = 0.0;
    double drv_r_ohm = 0.0;
    double cap_headroom_f = std::numeric_limits<double>::infinity();
  };
  const ieco::MasterId mux4_orig_mid = design.instMaster(inst);
  auto readLeaf = [&](const std::string& term, Leaf6& lf) -> bool {
    const ieco::PinId p = design.findInstPin(inst, term);
    if (p == ieco::kInvalidId || !design.isPinAlive(p)) return false;
    const ieco::NetId n = design.pinNet(p);
    if (n == ieco::kInvalidId || !design.isNetAlive(n)) return false;
    lf.net = n;
    lf.loc = netDriverLocation(design, n);
    const float cr =
        timing.masterPinCap(mux4_orig_mid, term, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float cf =
        timing.masterPinCap(mux4_orig_mid, term, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    lf.orig_cap_f = static_cast<double>(std::max({0.0f, cr, cf}));
    const ieco::PinId drv = design.netDriverPin(n);
    double ar = 0.0, af = 0.0, sr = default_slew, sf = default_slew;
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      const float r = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float f = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float tr = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float tf = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (std::isfinite(r) && r > -1e10f && r < 1e10f) ar = r;
      if (std::isfinite(f) && f > -1e10f && f < 1e10f) af = f;
      if (std::isfinite(tr) && tr > 0.0f && tr < 1e-6f) sr = tr;
      if (std::isfinite(tf) && tf > 0.0f && tf < 1e-6f) sf = tf;
      if (!design.pinIsIoPort(drv)) {
        const ieco::InstId di = design.pinInst(drv);
        if (di != ieco::kInvalidId && design.isInstAlive(di)) {
          const ieco::MasterId dmid = design.instMaster(di);
          const float dr = timing.masterDriveResistance(dmid, ieco::CornerMode::kLate);
          if (std::isfinite(dr) && dr > 0.0f) lf.drv_r_ohm = static_cast<double>(dr);
          const float dmc = timing.masterMaxCap(dmid, std::string(design.pinTermName(drv)));
          const float cur_nc = timing.netTotalCap(n, ieco::CornerMode::kLate);
          if (std::isfinite(dmc) && dmc > 0.0f && std::isfinite(cur_nc)) {
            lf.cap_headroom_f = std::max(0.0, static_cast<double>(dmc * 0.95f - cur_nc));
          }
        }
      }
    }
    lf.arr = std::max(ar, af);
    lf.slew = std::max(sr, sf);
    return true;
  };

  Leaf6 l_s1, l_s0, l_d00, l_d01, l_d10, l_d11;
  if (!readLeaf(roles.s1_term, l_s1) || !readLeaf(roles.s0_term, l_s0) ||
      !readLeaf(roles.d00_term, l_d00) || !readLeaf(roles.d01_term, l_d01) ||
      !readLeaf(roles.d10_term, l_d10) || !readLeaf(roles.d11_term, l_d11)) {
    return false;
  }

  auto evalMux2Stage = [&](const Mux2DrivePat& mp, const Leaf6& ls, const Leaf6& ld1,
                           const Leaf6& ld0, ieco::PointDbu mloc, float load_f, double& out_arr,
                           double& out_slew) -> bool {
    if (mp.max_cap_f > 0.0f && load_f > mp.max_cap_f * 1.05f) return false;
    auto evalPin = [&](const Leaf6& lf, const std::string& term, float pcap, double& a_out,
                       double& s_out) -> bool {
      const double dcap = std::max(0.0, static_cast<double>(pcap) - lf.orig_cap_f);
      if (dcap > lf.cap_headroom_f) return false;
      const double up_rc = dcap * lf.drv_r_ohm * 1.15;
      const double d_um = distManhattanUm(lf.loc, mloc, dbu_per_um);
      const double el = (rw_ohm_um * d_um) * (0.5 * cw_f_um * d_um + pcap) + up_rc;
      const double s_in = std::clamp(std::sqrt(lf.slew * lf.slew + 2.2 * el * 2.2 * el), 1e-12, 2e-9);
      const auto r = timing.predictCellArc(mp.master, term, mp.out_term, load_f,
                                           static_cast<float>(s_in), ieco::CornerMode::kLate,
                                           ieco::RiseFall::kRise);
      const auto f = timing.predictCellArc(mp.master, term, mp.out_term, load_f,
                                           static_cast<float>(s_in), ieco::CornerMode::kLate,
                                           ieco::RiseFall::kFall);
      if (!r.valid || !f.valid) return false;
      a_out = lf.arr + el + std::max(static_cast<double>(r.delay_s), static_cast<double>(f.delay_s));
      s_out = std::max(default_slew * 0.25,
                       std::max(static_cast<double>(r.slew_s), static_cast<double>(f.slew_s)));
      return true;
    };
    double as = 0, ss = default_slew, a1 = 0, s1 = default_slew, a0 = 0, s0 = default_slew;
    if (!evalPin(ls, mp.s_term, mp.cap_s, as, ss) ||
        !evalPin(ld1, mp.d1_term, mp.cap_d1, a1, s1) ||
        !evalPin(ld0, mp.d0_term, mp.cap_d0, a0, s0)) {
      return false;
    }
    out_arr = as;
    out_slew = ss;
    if (a1 > out_arr) {
      out_arr = a1;
      out_slew = s1;
    }
    if (a0 > out_arr) {
      out_arr = a0;
      out_slew = s0;
    }
    return true;
  };

  struct BestChoice {
    bool ok = false;
    int order = 0;  // 0: s1 at root, 1: s0 at root
    const Mux2DrivePat* m0 = nullptr;
    const Mux2DrivePat* m1 = nullptr;
    const Mux2DrivePat* mr = nullptr;
    ieco::PointDbu m0_loc{0, 0};
    ieco::PointDbu m1_loc{0, 0};
    ieco::PointDbu mr_loc{0, 0};
    double arr_s = std::numeric_limits<double>::infinity();
    double area_dbu2 = std::numeric_limits<double>::infinity();
    double obj = std::numeric_limits<double>::infinity();
  } best;

  // Evaluate both Shannon select orders (0: s1 at root; 1: s0 at root).
  for (int order = 0; order < 2; ++order) {
    const Leaf6& s_root = (order == 0) ? l_s1 : l_s0;
    const Leaf6& s_inner = (order == 0) ? l_s0 : l_s1;
    const Leaf6& b0_d0 = l_d00;
    const Leaf6& b0_d1 = (order == 0) ? l_d01 : l_d10;
    const Leaf6& b1_d0 = (order == 0) ? l_d10 : l_d01;
    const Leaf6& b1_d1 = l_d11;

    const ieco::PointDbu m0_loc = proj.project(
        componentMedian({s_inner.loc, b0_d0.loc, b0_d1.loc, target_out_loc}), scale.row_h_dbu,
        scale.row_h_dbu);
    const ieco::PointDbu m1_loc = proj.project(
        componentMedian({s_inner.loc, b1_d0.loc, b1_d1.loc, target_out_loc}), scale.row_h_dbu,
        scale.row_h_dbu);
    const ieco::PointDbu mr_loc = proj.project(
        componentMedian({s_root.loc, m0_loc, m1_loc, target_out_loc}), scale.row_h_dbu,
        scale.row_h_dbu);
    const double d_m0_mr = distManhattanUm(m0_loc, mr_loc, dbu_per_um);
    const double d_m1_mr = distManhattanUm(m1_loc, mr_loc, dbu_per_um);

    for (const auto& mr_pat : mcat.muxes) {
      if (mr_pat.max_cap_f > 0.0f && ext_out_cap_f > mr_pat.max_cap_f * 1.05f) continue;
      // Exact polarity match: inner_inv ^ root_inv == roles.inverted!
      const bool need_inner_inv = (mr_pat.inverted != roles.inverted);
      const float load_m0 = static_cast<float>(mr_pat.cap_d0 + cw_f_um * d_m0_mr);
      const float load_m1 = static_cast<float>(mr_pat.cap_d1 + cw_f_um * d_m1_mr);

      const Mux2DrivePat* best_m0 = nullptr;
      Leaf6 lf_m0{};
      double best_m0_obj = std::numeric_limits<double>::infinity();
      const Mux2DrivePat* best_m1 = nullptr;
      Leaf6 lf_m1{};
      double best_m1_obj = std::numeric_limits<double>::infinity();

      for (const auto& ip : mcat.muxes) {
        if (ip.inverted != need_inner_inv) continue;
        double a0 = 0, s0 = default_slew;
        if (evalMux2Stage(ip, s_inner, b0_d1, b0_d0, m0_loc, load_m0, a0, s0)) {
          const double obj0 = a0 + area_price_s_per_dbu2 * ip.area_dbu2;
          if (obj0 + 0.1e-12 < best_m0_obj) {
            best_m0_obj = obj0;
            best_m0 = &ip;
            lf_m0 = {ieco::kInvalidId, a0, s0, m0_loc};
          }
        }
        double a1 = 0, s1 = default_slew;
        if (evalMux2Stage(ip, s_inner, b1_d1, b1_d0, m1_loc, load_m1, a1, s1)) {
          const double obj1 = a1 + area_price_s_per_dbu2 * ip.area_dbu2;
          if (obj1 + 0.1e-12 < best_m1_obj) {
            best_m1_obj = obj1;
            best_m1 = &ip;
            lf_m1 = {ieco::kInvalidId, a1, s1, m1_loc};
          }
        }
      }
      if (!best_m0 || !best_m1) continue;

      double root_arr = 0.0, root_slew = default_slew;
      if (!evalMux2Stage(mr_pat, s_root, lf_m1, lf_m0, mr_loc, ext_out_cap_f, root_arr,
                         root_slew)) {
        continue;
      }
      const double tot_area = best_m0->area_dbu2 + best_m1->area_dbu2 + mr_pat.area_dbu2;
      const double tot_obj = root_arr + area_price_s_per_dbu2 * tot_area;
      if (!best.ok || tot_obj + 0.2e-12 < best.obj ||
          (std::abs(tot_obj - best.obj) <= 0.2e-12 && tot_area < best.area_dbu2)) {
        best = {true, order, best_m0, best_m1, &mr_pat, m0_loc, m1_loc, mr_loc,
                root_arr, tot_area, tot_obj};
      }
    }
  }
  if (!best.ok) return false;

  // Build deduplicated input_nets vector -> signal index map.
  out_mapped = {};
  out_mapped.name_prefix = prefix;
  out_mapped.output_nets = {out_net};
  std::unordered_map<ieco::NetId, uint32_t> net_to_sig;
  auto sigOf = [&](ieco::NetId n) -> uint32_t {
    auto [it, ins] = net_to_sig.emplace(n, static_cast<uint32_t>(out_mapped.input_nets.size()));
    if (ins) out_mapped.input_nets.push_back(n);
    return it->second;
  };

  const uint32_t sig_s_root = sigOf((best.order == 0) ? l_s1.net : l_s0.net);
  const uint32_t sig_s_inner = sigOf((best.order == 0) ? l_s0.net : l_s1.net);
  const uint32_t sig_b0_d0 = sigOf(l_d00.net);
  const uint32_t sig_b0_d1 = sigOf((best.order == 0) ? l_d01.net : l_d10.net);
  const uint32_t sig_b1_d0 = sigOf((best.order == 0) ? l_d10.net : l_d01.net);
  const uint32_t sig_b1_d1 = sigOf(l_d11.net);
  const uint32_t npis = static_cast<uint32_t>(out_mapped.input_nets.size());

  ieco::MappedConeNode n0;
  n0.master = best.m0->master;
  n0.location = proj.project(best.m0_loc, best.m0->w, best.m0->h);
  n0.name_hint = prefix + "_m0";
  n0.output_port_name = best.m0->out_term;
  n0.input_connections = {{best.m0->s_term, sig_s_inner},
                          {best.m0->d1_term, sig_b0_d1},
                          {best.m0->d0_term, sig_b0_d0}};

  ieco::MappedConeNode n1;
  n1.master = best.m1->master;
  n1.location = proj.project(best.m1_loc, best.m1->w, best.m1->h);
  n1.name_hint = prefix + "_m1";
  n1.output_port_name = best.m1->out_term;
  n1.input_connections = {{best.m1->s_term, sig_s_inner},
                          {best.m1->d1_term, sig_b1_d1},
                          {best.m1->d0_term, sig_b1_d0}};

  ieco::MappedConeNode nr;
  nr.master = best.mr->master;
  nr.location = proj.project(best.mr_loc, best.mr->w, best.mr->h);
  nr.name_hint = prefix + "_mr";
  nr.output_port_name = best.mr->out_term;
  nr.input_connections = {{best.mr->s_term, sig_s_root},
                          {best.mr->d1_term, npis + 1u},
                          {best.mr->d0_term, npis + 0u}};

  out_mapped.nodes.push_back(std::move(n0));
  out_mapped.nodes.push_back(std::move(n1));
  out_mapped.nodes.push_back(std::move(nr));
  out_mapped.output_driver_signals = {npis + 2u};
  out_pred_arr_s = best.arr_s;
  out_area_dbu2 = best.area_dbu2;
  return true;
}

// Arrival-asymmetric XOR2/XNOR2 -> INV(early) + MUX2/MUXI2(S=late, D0, D1):
// pushes INV(early) completely off the critical path so the late input sees only S->Y of MUX2/MUXI2!
bool buildBestAsymmetricXor2Decomp(const ieco::DesignView& design, const ieco::TimingView& timing,
                                   const analysis::TechDesignScale& scale,
                                   const MuxInvCatalog& mcat, const ObstacleProjector& proj,
                                   ieco::NetId out_net, const std::vector<ieco::NetId>& in_nets,
                                   bool is_xnor2, ieco::PointDbu target_out_loc,
                                   float ext_out_cap_f, double area_price_s_per_dbu2,
                                   const std::unordered_map<ieco::NetId, float>* orig_pi_cap,
                                   const std::string& prefix, ieco::MappedCone& out_mapped,
                                   double& out_pred_arr_s, double& out_area_dbu2) {
  if (in_nets.size() != 2u || in_nets[0] == in_nets[1] || !mcat.valid()) return false;
  const int dbu_per_um = std::max(1, design.dbuPerMicron());
  const double d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));
  const double default_slew = std::max(5e-12, static_cast<double>(scale.slew_typ));
  const double row_um =
      static_cast<double>(std::max(1, scale.row_h_dbu)) / std::max(1, scale.dbu_per_micron);
  const double base_len_um = std::max(1.0, 20.0 * row_um);
  const double rw_ohm_um =
      (scale.r_wire_base > 0.0f) ? (static_cast<double>(scale.r_wire_base) / base_len_um) : 0.4;
  const double cw_f_um =
      (scale.c_wire_base > 0.0f) ? (static_cast<double>(scale.c_wire_base) / base_len_um) : 2e-16;

  struct Leaf2 {
    ieco::NetId net = ieco::kInvalidId;
    double arr = 0.0;
    double slew = 20e-12;
    ieco::PointDbu loc{0, 0};
    double orig_cap_f = 0.0;
    double drv_r_ohm = 0.0;
    double cap_headroom_f = std::numeric_limits<double>::infinity();
  };
  std::array<Leaf2, 2> lf;
  for (size_t i = 0; i < 2u; ++i) {
    lf[i].net = in_nets[i];
    lf[i].loc = netDriverLocation(design, in_nets[i]);
    if (orig_pi_cap) {
      auto oit = orig_pi_cap->find(in_nets[i]);
      if (oit != orig_pi_cap->end()) lf[i].orig_cap_f = static_cast<double>(oit->second);
    }
    const ieco::PinId drv = design.netDriverPin(in_nets[i]);
    double ar = 0.0, af = 0.0, sr = default_slew, sf = default_slew;
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      const float r = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float f = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float tr = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float tf = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (std::isfinite(r) && r > -1e10f && r < 1e10f) ar = r;
      if (std::isfinite(f) && f > -1e10f && f < 1e10f) af = f;
      if (std::isfinite(tr) && tr > 0.0f && tr < 1e-6f) sr = tr;
      if (std::isfinite(tf) && tf > 0.0f && tf < 1e-6f) sf = tf;
      if (!design.pinIsIoPort(drv)) {
        const ieco::InstId di = design.pinInst(drv);
        if (di != ieco::kInvalidId && design.isInstAlive(di)) {
          const ieco::MasterId dmid = design.instMaster(di);
          const float dr = timing.masterDriveResistance(dmid, ieco::CornerMode::kLate);
          if (std::isfinite(dr) && dr > 0.0f && dr < 1e7f) {
            lf[i].drv_r_ohm = static_cast<double>(dr);
          }
          const float dmc = timing.masterMaxCap(dmid, std::string(design.pinTermName(drv)));
          const float cur_nc = timing.netTotalCap(in_nets[i], ieco::CornerMode::kLate);
          if (std::isfinite(dmc) && dmc > 0.0f && std::isfinite(cur_nc) && cur_nc >= 0.0f) {
            lf[i].cap_headroom_f = static_cast<double>(dmc * 0.94f - cur_nc);
          }
        }
      }
    }
    lf[i].arr = std::max(ar, af);
    lf[i].slew = std::max(sr, sf);
  }
  if (lf[0].arr > lf[1].arr) std::swap(lf[0], lf[1]);
  // Replace fixed `1.0 * d_fo4` veto with direct physics evaluation!
  // Allow both moderate-skew (>=0.25*d_fo4, where INV hides off-critical) AND heavy-load
  // output nets (where MUX2X12/MUXI2X12 provides 2x drive over X6-capped XOR2/XNOR2);
  // the exact NLDM arrival + upstream R_drv*dC_in comparison decides acceptance.
  const bool load_heavy = ext_out_cap_f >= 3.0f * std::max(1e-15f, scale.c_typ);
  if (!load_heavy && lf[1].arr - lf[0].arr < 0.25 * d_fo4) return false;

  const ieco::PointDbu inv_loc = proj.project(
      componentMedian({lf[0].loc, target_out_loc}), scale.row_h_dbu, scale.row_h_dbu);
  const ieco::PointDbu mux_loc = proj.project(
      componentMedian({inv_loc, lf[1].loc, target_out_loc}), scale.row_h_dbu, scale.row_h_dbu);

  const double d_e_inv = distManhattanUm(lf[0].loc, inv_loc, dbu_per_um);
  const double d_e_mux = distManhattanUm(lf[0].loc, mux_loc, dbu_per_um);
  const double d_inv_mux = distManhattanUm(inv_loc, mux_loc, dbu_per_um);
  const double d_l_mux = distManhattanUm(lf[1].loc, mux_loc, dbu_per_um);

  const InvDrivePat* best_inv = nullptr;
  const Mux2DrivePat* best_mux = nullptr;
  double best_obj = std::numeric_limits<double>::infinity();
  double best_arr = std::numeric_limits<double>::infinity();
  double best_area = std::numeric_limits<double>::infinity();

  for (const auto& mp : mcat.muxes) {
    if (mp.max_cap_f > 0.0f && ext_out_cap_f > mp.max_cap_f * 1.05f) continue;
    // Polarity mapping:
    //   XOR2  (e ^ l):  MUX2(S=l, D1=~e, D0=e)  or MUXI2(S=l, D1=e,  D0=~e)
    //   XNOR2 (~(e^l)): MUX2(S=l, D1=e,  D0=~e) or MUXI2(S=l, D1=~e, D0=e)
    const bool inv_to_d1 = (!is_xnor2) ^ mp.inverted;
    const std::string& term_inv = inv_to_d1 ? mp.d1_term : mp.d0_term;
    const std::string& term_dir = inv_to_d1 ? mp.d0_term : mp.d1_term;
    const float cap_inv_pin = inv_to_d1 ? mp.cap_d1 : mp.cap_d0;
    const float cap_dir_pin = inv_to_d1 ? mp.cap_d0 : mp.cap_d1;

    const double dc1 = static_cast<double>(mp.cap_s) - lf[1].orig_cap_f;
    if (orig_pi_cap && dc1 > 0.0 && dc1 > lf[1].cap_headroom_f) continue;
    const double up1_pen =
        (orig_pi_cap && lf[1].drv_r_ohm > 0.0) ? (lf[1].drv_r_ohm * dc1) : 0.0;

    // Late input -> S -> Y
    const double wl_el = (rw_ohm_um * d_l_mux) * (0.5 * cw_f_um * d_l_mux + mp.cap_s);
    const double sl = std::clamp(
        std::sqrt(lf[1].slew * lf[1].slew + 2.2 * wl_el * 2.2 * wl_el), 1e-12, 2e-9);
    const auto ms_r = timing.predictCellArc(mp.master, mp.s_term, mp.out_term, ext_out_cap_f,
                                            static_cast<float>(sl), ieco::CornerMode::kLate,
                                            ieco::RiseFall::kRise);
    const auto ms_f = timing.predictCellArc(mp.master, mp.s_term, mp.out_term, ext_out_cap_f,
                                            static_cast<float>(sl), ieco::CornerMode::kLate,
                                            ieco::RiseFall::kFall);
    if (!ms_r.valid || !ms_f.valid) continue;
    const double arr_s_out =
        lf[1].arr + up1_pen + wl_el +
        std::max(static_cast<double>(ms_r.delay_s), static_cast<double>(ms_f.delay_s));

    // Direct early input -> term_dir -> Y (upstream R_drv*dC_in added per `ip` below)
    const double wd_el = (rw_ohm_um * d_e_mux) * (0.5 * cw_f_um * d_e_mux + cap_dir_pin);
    const double sd = std::clamp(
        std::sqrt(lf[0].slew * lf[0].slew + 2.2 * wd_el * 2.2 * wd_el), 1e-12, 2e-9);
    const auto md_r = timing.predictCellArc(mp.master, term_dir, mp.out_term, ext_out_cap_f,
                                            static_cast<float>(sd), ieco::CornerMode::kLate,
                                            ieco::RiseFall::kRise);
    const auto md_f = timing.predictCellArc(mp.master, term_dir, mp.out_term, ext_out_cap_f,
                                            static_cast<float>(sd), ieco::CornerMode::kLate,
                                            ieco::RiseFall::kFall);
    if (!md_r.valid || !md_f.valid) continue;
    const double base_arr_d_out =
        lf[0].arr + wd_el +
        std::max(static_cast<double>(md_r.delay_s), static_cast<double>(md_f.delay_s));

    const float inv_load_f = static_cast<float>(cap_inv_pin + cw_f_um * d_inv_mux);
    for (const auto& ip : mcat.invs) {
      if (ip.max_cap_f > 0.0f && inv_load_f > ip.max_cap_f * 1.05f) continue;
      // Early input fans out to BOTH INV input and MUX direct data pin!
      const double dc0 = static_cast<double>(ip.cap_in + cap_dir_pin) - lf[0].orig_cap_f;
      if (orig_pi_cap && dc0 > 0.0 && dc0 > lf[0].cap_headroom_f) continue;
      const double up0_pen =
          (orig_pi_cap && lf[0].drv_r_ohm > 0.0) ? (lf[0].drv_r_ohm * dc0) : 0.0;

      const double wi_el = (rw_ohm_um * d_e_inv) * (0.5 * cw_f_um * d_e_inv + ip.cap_in);
      const double si = std::clamp(
          std::sqrt(lf[0].slew * lf[0].slew + 2.2 * wi_el * 2.2 * wi_el), 1e-12, 2e-9);
      const auto ir = timing.predictCellArc(ip.master, ip.in_term, ip.out_term, inv_load_f,
                                            static_cast<float>(si), ieco::CornerMode::kLate,
                                            ieco::RiseFall::kRise);
      const auto ifa = timing.predictCellArc(ip.master, ip.in_term, ip.out_term, inv_load_f,
                                             static_cast<float>(si), ieco::CornerMode::kLate,
                                             ieco::RiseFall::kFall);
      if (!ir.valid || !ifa.valid) continue;
      const double inv_arr =
          lf[0].arr + up0_pen + wi_el +
          std::max(static_cast<double>(ir.delay_s), static_cast<double>(ifa.delay_s));
      const double inv_slew = std::max(
          default_slew * 0.25,
          std::max(static_cast<double>(ir.slew_s), static_cast<double>(ifa.slew_s)));
      const double wm_el = (rw_ohm_um * d_inv_mux) * (0.5 * cw_f_um * d_inv_mux + cap_inv_pin);
      const double sm = std::clamp(
          std::sqrt(inv_slew * inv_slew + 2.2 * wm_el * 2.2 * wm_el), 1e-12, 2e-9);
      const auto mi_r = timing.predictCellArc(mp.master, term_inv, mp.out_term, ext_out_cap_f,
                                              static_cast<float>(sm), ieco::CornerMode::kLate,
                                              ieco::RiseFall::kRise);
      const auto mi_f = timing.predictCellArc(mp.master, term_inv, mp.out_term, ext_out_cap_f,
                                              static_cast<float>(sm), ieco::CornerMode::kLate,
                                              ieco::RiseFall::kFall);
      if (!mi_r.valid || !mi_f.valid) continue;
      const double arr_inv_out =
          inv_arr + wm_el +
          std::max(static_cast<double>(mi_r.delay_s), static_cast<double>(mi_f.delay_s));
      const double arr_d_out = base_arr_d_out + up0_pen;
      const double tot_arr = std::max({arr_s_out, arr_d_out, arr_inv_out});
      const double tot_area = ip.area_dbu2 + mp.area_dbu2;
      const double obj = tot_arr + area_price_s_per_dbu2 * tot_area;
      if (obj + 0.5e-12 < best_obj ||
          (std::abs(obj - best_obj) <= 0.5e-12 && tot_area < best_area)) {
        best_obj = obj;
        best_arr = tot_arr;
        best_area = tot_area;
        best_inv = &ip;
        best_mux = &mp;
      }
    }
  }
  if (!best_inv || !best_mux) return false;

  const bool inv_to_d1 = (!is_xnor2) ^ best_mux->inverted;
  out_mapped = {};
  out_mapped.name_prefix = prefix;
  out_mapped.input_nets = {lf[0].net, lf[1].net};  // sig 0 = early, sig 1 = late
  out_mapped.output_nets = {out_net};

  ieco::MappedConeNode n0;
  n0.master = best_inv->master;
  n0.location = proj.project(inv_loc, best_inv->w, best_inv->h);
  n0.name_hint = prefix + "_inv";
  n0.output_port_name = best_inv->out_term;
  n0.input_connections = {{best_inv->in_term, 0u}};  // sig 2 = ~early

  ieco::MappedConeNode n1;
  n1.master = best_mux->master;
  n1.location = proj.project(mux_loc, best_mux->w, best_mux->h);
  n1.name_hint = prefix + "_mux";
  n1.output_port_name = best_mux->out_term;
  n1.input_connections = {
      {best_mux->s_term, 1u},
      {best_mux->d1_term, inv_to_d1 ? 2u : 0u},
      {best_mux->d0_term, inv_to_d1 ? 0u : 2u},
  };
  out_mapped.nodes.push_back(std::move(n0));
  out_mapped.nodes.push_back(std::move(n1));
  out_mapped.output_driver_signals = {3u};
  out_pred_arr_s = best_arr;
  out_area_dbu2 = best_area;
  return true;
}

}  // namespace

BatchedLowStackScalePolicy computeBatchedLowStackScalePolicy(
    uint32_t alive_insts, const BatchedLowStackOptions& opts) {
  constexpr uint32_t kLargeSocInstThreshold = 100000u;
  constexpr uint32_t kLargeSocMaxWaves = 8u;
  constexpr uint32_t kLargeSocMaxGatesPerWave = 16u;
  constexpr int kLargeSocMaxSplitDepth = 3;
  constexpr uint32_t kLargeSocMaxSplitsPerWave = 8u;
  constexpr uint32_t kLargeSocMultigateMaxWaves = 2u;
  constexpr uint32_t kLargeSocMultigateMaxCones = 12u;

  BatchedLowStackScalePolicy pol;
  pol.large_soc = (alive_insts >= kLargeSocInstThreshold);
  const bool unbounded_waves = (opts.convergence_driven || opts.max_waves == 0u);
  if (pol.large_soc) {
    pol.max_waves =
        unbounded_waves ? kLargeSocMaxWaves : std::min<uint32_t>(opts.max_waves, kLargeSocMaxWaves);
    pol.max_gates_per_wave =
        std::max<uint32_t>(1u, std::min<uint32_t>(opts.max_gates_per_wave, kLargeSocMaxGatesPerWave));
    pol.max_split_depth = kLargeSocMaxSplitDepth;
    pol.max_splits_per_wave = kLargeSocMaxSplitsPerWave;
    pol.multigate_max_waves = kLargeSocMultigateMaxWaves;
    pol.multigate_max_cones_per_wave = kLargeSocMultigateMaxCones;
  } else {
    pol.max_waves =
        unbounded_waves ? std::numeric_limits<uint32_t>::max() : opts.max_waves;
    pol.max_gates_per_wave = opts.max_gates_per_wave;
    pol.max_split_depth = 6;
    pol.max_splits_per_wave = 48u;
    pol.multigate_max_waves = 0u;
    pol.multigate_max_cones_per_wave = 0u;
  }
  return pol;
}

bool batchedLowStackFastScreenWin(size_t batch_size, float fd_wns_s, float fd_tns_s,
                                  float fd_cone_wns_s, float fd_cone_tns_s) {
  const bool local_gain =
      (std::isfinite(fd_cone_wns_s) && fd_cone_wns_s >= 0.5e-12f) ||
      (std::isfinite(fd_cone_tns_s) && fd_cone_tns_s >= 2e-12f);
  if (batch_size > 1u) {
    return (fd_wns_s >= -5e-12f && fd_tns_s >= 5e-12f) ||
           (fd_wns_s >= 0.5e-12f && fd_tns_s >= -15e-12f) ||
           (local_gain && fd_wns_s >= -1e-12f && fd_tns_s >= -15e-12f);
  }
  return fd_wns_s >= -4e-12f && fd_tns_s >= -12e-12f &&
         (fd_wns_s >= 0.5e-12f || fd_tns_s >= 5e-12f ||
          (local_gain && fd_wns_s >= -1e-12f));
}

bool batchedLowStackWaveIsLowGain(double wave_dwns_s, double wave_dtns_s, double pre_wave_wns_s,
                                  double pre_wave_tns_s, double d_fo4_s, bool large_soc) {
  const double abs_wns = std::isfinite(pre_wave_wns_s) ? std::abs(pre_wave_wns_s) : 0.0;
  const double abs_tns = std::isfinite(pre_wave_tns_s) ? std::abs(pre_wave_tns_s) : 0.0;
  const double wns_floor =
      large_soc ? std::max(0.05 * d_fo4_s, 0.002 * abs_wns) : (0.05 * d_fo4_s);
  const double tns_floor =
      large_soc ? std::max(0.5 * d_fo4_s, 0.005 * abs_tns) : (0.5 * d_fo4_s);
  return wave_dwns_s < wns_floor && wave_dtns_s < tns_floor;
}

BatchedLowStackResult runBatchedLowStackDecomposer(analysis::LocalConeEvaluator& eval,
                                                   const analysis::TechDesignScale& scale,
                                                   const CellCandidates& candidates,
                                                   const BatchedLowStackOptions& opts) {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  BatchedLowStackResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();
  auto* abacus = eval.abacus();
  if (!design.isAttached() || !timing.isAttached() || !abacus || !abacus->active()) return res;

  timing.updateIncremental();
  const auto init_base = eval.measureAuthoritativeBaseline({}, {});
  res.wns_before_s = init_base.global_wns;
  res.tns_before_s = init_base.global_tns;
  res.wns_after_s = init_base.global_wns;
  res.tns_after_s = init_base.global_tns;
  if (!std::isfinite(init_base.global_wns) || init_base.global_wns >= -15e-12f) {
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
  }

  // Build FULL-ladder (X0P5..X16, zero artificial max_area_mult=4.5 blindfold!) stack<=2
  // dual-polarity library (including NOR2B/NAND2B/AOI21B/OAI21B), stack<=3 fallback for stack>=4
  // gates, XOR2/XNOR2 catalog, and MUX2/MUXI2/INV catalog.
  TreeMapperLibrary low_stack_lib;
  low_stack_lib.build(design, timing, candidates, /*max_stack=*/2u, /*max_area_mult=*/0.0);
  TreeMapperLibrary stack3_lib;
  stack3_lib.build(design, timing, candidates, /*max_stack=*/3u, /*max_area_mult=*/0.0);
  Xor2DriveCatalog xor2_cat;
  xor2_cat.build(design, timing, candidates);
  MuxInvCatalog mux_inv_cat;
  mux_inv_cat.build(design, timing, candidates);
  // Auto-discovered Liberty non-inverting buffer catalog sorted by
  // input capacitance ascending (for zero-upstream-load non-critical receiver isolation).
  struct IsoBufPat {
    ieco::MasterId master = ieco::kInvalidId;
    std::string in_term;
    std::string out_term;
    float in_cap_f = 0.0f;
    float max_cap_f = 0.0f;
    float max_slew_s = 0.0f;
    double area_dbu2 = 0.0;
    int32_t w = 0;
    int32_t h = 0;
  };
  std::vector<IsoBufPat> iso_bufs;
  if (opts.enable_receiver_isolation) {
    const uint32_t nm = design.numMasters();
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid) || design.isDontUseMaster(mid)) continue;
      if (!timing.isMasterBuffer(mid)) continue;
      const auto* ci = candidates.info(mid);
      if (!ci || ci->is_delay_cell || ci->num_inputs != 1u || ci->output_term.empty() ||
          ci->sorted_input_terms.size() != 1u) {
        continue;
      }
      const std::string& it = ci->sorted_input_terms[0];
      const float cr =
          timing.masterPinCap(mid, it, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float cf =
          timing.masterPinCap(mid, it, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float cin_f = std::max({1e-16f, cr, cf});
      const auto sz = design.masterSize(mid);
      IsoBufPat bp;
      bp.master = mid;
      bp.in_term = it;
      bp.out_term = ci->output_term;
      bp.in_cap_f = cin_f;
      bp.max_cap_f = timing.masterMaxCap(mid, ci->output_term);
      bp.max_slew_s = timing.masterMaxSlew(mid, ci->output_term);
      bp.area_dbu2 = ci->area_dbu2;
      bp.w = sz.w;
      bp.h = sz.h;
      iso_bufs.push_back(std::move(bp));
    }
    std::sort(iso_bufs.begin(), iso_bufs.end(), [](const IsoBufPat& a, const IsoBufPat& b) {
      const float ca = std::isfinite(a.in_cap_f) ? a.in_cap_f : 1e30f;
      const float cb = std::isfinite(b.in_cap_f) ? b.in_cap_f : 1e30f;
      if (ca != cb) return ca < cb;
      if (a.area_dbu2 != b.area_dbu2) return a.area_dbu2 < b.area_dbu2;
      return a.master < b.master;
    });
  }
  // Auto-discovered XOR3/XNOR3 fast-VT catalog for arrival-aware
  // multi-input parity tree grouping DP (allows packing 3 early inputs into 1 XOR3/XNOR3!).
  struct Xor3DrivePat {
    ieco::MasterId master = ieco::kInvalidId;
    std::string out_term;
    std::array<std::string, 3> in_terms;
    std::array<float, 3> pin_caps{0.0f, 0.0f, 0.0f};
    float max_cap_f = 0.0f;
    double area_dbu2 = 0.0;
    int32_t w = 0;
    int32_t h = 0;
    int vt_rank = 0;
  };
  std::vector<Xor3DrivePat> xor3_pats, xnor3_pats;
  if (opts.enable_parity_tree_dp) {
    const uint32_t nm = design.numMasters();
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid) || design.isDontUseMaster(mid)) continue;
      const auto* ci = candidates.info(mid);
      if (!ci || !ci->has_truth_table || ci->is_delay_cell || ci->num_inputs != 3u ||
          ci->output_term.empty() || ci->sorted_input_terms.size() != 3u) {
        continue;
      }
      const bool is_x3 = (ci->truth_table == 0x96u);
      const bool is_xn3 = (ci->truth_table == 0x69u);
      if (!is_x3 && !is_xn3) continue;
      Xor3DrivePat p;
      p.master = mid;
      p.out_term = ci->output_term;
      for (size_t k = 0; k < 3u; ++k) {
        p.in_terms[k] = ci->sorted_input_terms[k];
        p.pin_caps[k] = std::max(
            {1e-16f, timing.masterPinCap(mid, p.in_terms[k], ieco::CornerMode::kLate,
                                         ieco::RiseFall::kRise),
             timing.masterPinCap(mid, p.in_terms[k], ieco::CornerMode::kLate,
                                 ieco::RiseFall::kFall)});
      }
      p.max_cap_f = timing.masterMaxCap(mid, p.out_term);
      p.area_dbu2 = ci->area_dbu2;
      const auto sz = design.masterSize(mid);
      p.w = sz.w;
      p.h = sz.h;
      p.vt_rank = ci->vt_rank;
      if (is_x3) xor3_pats.push_back(std::move(p));
      else xnor3_pats.push_back(std::move(p));
    }
    auto keepFast3 = [](std::vector<Xor3DrivePat>& v) {
      if (v.empty()) return;
      std::sort(v.begin(), v.end(), [](const Xor3DrivePat& a, const Xor3DrivePat& b) {
        if (a.vt_rank != b.vt_rank) return a.vt_rank > b.vt_rank;
        return a.area_dbu2 < b.area_dbu2;
      });
      const int best_vt = v.front().vt_rank;
      std::vector<Xor3DrivePat> fast;
      for (const auto& x : v) {
        if (x.vt_rank == best_vt) fast.push_back(x);
      }
      if (!fast.empty()) v.swap(fast);
      if (v.size() > 8u) v.resize(8u);
    };
    keepFast3(xor3_pats);
    keepFast3(xnor3_pats);
  }
  CanonicalRpnCache canonical;

  ObstacleProjector proj;
  proj.build(design);

  const double d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));
  const double d_gate_s = d_fo4;
  const double s_short = shortWireSlopeSecPerUm(scale, 15.0);
  const int64_t max_disp_dbu =
      static_cast<int64_t>(std::max(1, opts.max_abacus_disp_rows)) *
      static_cast<int64_t>(std::max(1, scale.row_h_dbu));
  const double dbu_per_um = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double dbu2_to_um2 = 1.0 / (dbu_per_um * dbu_per_um);
  const double row_um =
      static_cast<double>(std::max(1, scale.row_h_dbu)) / std::max(1, scale.dbu_per_micron);
  const double base_len_um = std::max(1.0, 20.0 * row_um);
  const double cw_f_um =
      (scale.c_wire_base > 0.0f) ? (static_cast<double>(scale.c_wire_base) / base_len_um) : 2e-16;
  const int32_t dens_half_w = std::max<int32_t>(6 * scale.row_h_dbu, 1);
  const double min_pred_gain_s =
      (opts.min_pred_gain_ps > 0.0) ? (opts.min_pred_gain_ps * 1e-12) : (0.15 * d_fo4);

  // Compute physical core area & live std-cell area so utilization ceiling is exact and O(1) updated.
  const auto core_box = design.coreBox().valid() ? design.coreBox() : design.dieBox();
  const double core_area_dbu2 = std::max(1.0, static_cast<double>(core_box.area()));
  double fixed_obs_area_dbu2 = 0.0;
  double live_std_area_dbu2 = 0.0;
  for (ieco::InstId iid = 0; iid < design.numInstSlots(); ++iid) {
    if (!design.isInstAlive(iid)) continue;
    const auto mid = design.instMaster(iid);
    if (mid == ieco::kInvalidId) continue;
    const double a = static_cast<double>(design.masterSize(mid).area());
    if (!design.isMasterCore(mid)) {
      fixed_obs_area_dbu2 += a;
    } else {
      live_std_area_dbu2 += a;
    }
  }
  const double placeable_area_dbu2 = std::max(1.0, core_area_dbu2 - fixed_obs_area_dbu2);
  auto currentUtil = [&]() -> double { return live_std_area_dbu2 / placeable_area_dbu2; };

  auto wallExceeded = [&]() -> bool {
    return !opts.convergence_driven && opts.max_wall_seconds > 0.0 &&
           std::chrono::duration<double>(Clock::now() - t0).count() >= opts.max_wall_seconds;
  };
  const BatchedLowStackScalePolicy scale_pol =
      computeBatchedLowStackScalePolicy(design.aliveInstCount(), opts);
  const uint32_t eff_max_commits =
      (opts.convergence_driven || opts.max_commits == 0u) ? 1000000u : opts.max_commits;
  const uint32_t eff_max_waves = scale_pol.max_waves;
  const uint32_t eff_max_gates_per_wave = scale_pol.max_gates_per_wave;

  enum class BatchOpKind : uint8_t {
    kHighStack = 0,
    kXor3 = 1,
    kXor2 = 2,
    kMux4 = 3,
    kClone = 4,
    kIsolateReceivers = 5,
    kParityTree = 6,
  };
  auto opMaskBit = [](BatchOpKind k) -> uint8_t {
    return static_cast<uint8_t>(1u << static_cast<uint8_t>(k));
  };

  // Dependency/epoch-aware instance state signature: captures master, placement, fanout,
  // electrical load, local slack neighborhood, and local Abacus site density so stale
  // rejections auto-invalidate whenever a neighbor commit alters the counterfactual, while
  // unchanged infeasible/dominated targets are skipped in O(1) without prefix starvation.
  struct TargetStateKey {
    ieco::MasterId master = ieco::kInvalidId;
    int32_t loc_x = 0;
    int32_t loc_y = 0;
    uint32_t fanout = 0u;
    uint32_t out_cap_q = 0u;
    int32_t out_slack_q = 0;
    int32_t min_in_slk_q = 0;
    uint32_t dens_q = 0u;
    bool operator==(const TargetStateKey& o) const = default;
  };
  struct TargetWorklistEntry {
    TargetStateKey key;
    bool exhausted_or_infeasible = false;
    uint8_t rejected_op_mask = 0u;
    bool committed = false;
  };
  std::unordered_map<ieco::InstId, TargetWorklistEntry> worklist_cache;

  struct BatchCand {
    ieco::InstId inst = ieco::kInvalidId;
    ieco::NetId out_net = ieco::kInvalidId;
    std::vector<ieco::InstId> replaced_insts;
    std::vector<ieco::NetId> touched_nets;
    BatchOpKind kind = BatchOpKind::kHighStack;
    TargetStateKey state_key;
    ieco::MappedCone mapped;
    std::vector<ieco::PinId> clone_loads;
    ieco::PointDbu clone_loc{0, 0};
    ieco::MasterId isolate_buf_master = ieco::kInvalidId;
    bool has_compound_iso = false;
    double old_area_dbu2 = 0.0;
    double new_area_dbu2 = 0.0;
    double est_da_um2 = 0.0;
    double pre_local_dens = 0.0;
    double pred_gain_s = 0.0;
    double post_cost_s = std::numeric_limits<double>::infinity();
    float out_slack_s = 0.0f;
    double priority = 0.0;
  };

  uint32_t cand_seq = 0;

  // Recursive wave committer with complexity-bounded binary-split isolation:
  // bisects on legality, DRV, hold, OR timing rejections so 1 bad candidate never discards
  // winning transforms in the same wave, while bounding split fanout on >=100k SoCs.
  const int kMaxSplitDepth = scale_pol.max_split_depth;
  uint32_t cur_wave_splits = 0u;
  const uint32_t kMaxSplitsPerWave = scale_pol.max_splits_per_wave;
  std::function<uint32_t(const std::vector<BatchCand>&, int)> commitBatchWithSplit =
      [&](const std::vector<BatchCand>& batch, int depth) -> uint32_t {
    if (batch.empty() || wallExceeded() || res.commits >= eff_max_commits) return 0u;

    std::vector<ieco::InstId> s_batch;
    s_batch.reserve(batch.size());
    std::vector<ieco::NetId> orig_nets;
    std::unordered_set<ieco::NetId> orig_net_set;
    std::vector<ieco::PinId> watched;
    std::unordered_set<ieco::PinId> w_seen;
    double pre_wave_max_dens = 0.0;
    double old_deleted_area_dbu2 = 0.0;
    uint32_t deleted_inst_count = 0u;

    for (const auto& c : batch) {
      if (!design.isInstAlive(c.inst) || !design.isNetAlive(c.out_net)) continue;
      if (c.kind == BatchOpKind::kParityTree && !c.replaced_insts.empty()) {
        bool all_alive = true;
        for (ieco::InstId ri : c.replaced_insts) {
          if (!design.isInstAlive(ri)) {
            all_alive = false;
            break;
          }
        }
        if (!all_alive) continue;
        for (ieco::InstId ri : c.replaced_insts) {
          s_batch.push_back(ri);
          for (ieco::PinId p : design.instPins(ri)) {
            if (!design.isPinAlive(p)) continue;
            const ieco::NetId n = design.pinNet(p);
            if (n != ieco::kInvalidId && orig_net_set.insert(n).second) orig_nets.push_back(n);
          }
        }
        old_deleted_area_dbu2 += c.old_area_dbu2;
        deleted_inst_count += static_cast<uint32_t>(c.replaced_insts.size());
      } else {
        s_batch.push_back(c.inst);
        if (c.kind != BatchOpKind::kClone && c.kind != BatchOpKind::kIsolateReceivers) {
          old_deleted_area_dbu2 += c.old_area_dbu2;
          ++deleted_inst_count;
        }
        for (ieco::PinId p : design.instPins(c.inst)) {
          if (!design.isPinAlive(p)) continue;
          const ieco::NetId n = design.pinNet(p);
          if (n != ieco::kInvalidId && orig_net_set.insert(n).second) orig_nets.push_back(n);
        }
      }
      // Merge all live mapped input nets (e.g. upstream leaves of preserved shared FO>=2
      // parity intermediates that are not incident on c.replaced_insts) BEFORE TrialScope and
      // replaceCone() so pre-edit RC & pin signatures are snapshotted before new loads attach!
      for (ieco::NetId n : c.mapped.input_nets) {
        if (n != ieco::kInvalidId && design.isNetAlive(n) && orig_net_set.insert(n).second) {
          orig_nets.push_back(n);
        }
      }
      pre_wave_max_dens = std::max(pre_wave_max_dens, c.pre_local_dens);
      const ieco::PinId drv = design.netDriverPin(c.out_net);
      const auto out_pins = design.netPins(c.out_net);
      constexpr size_t kMaxWatchedPerNet = 128u;
      if (out_pins.size() <= kMaxWatchedPerNet + 1u) {
        for (ieco::PinId sp : out_pins) {
          if (sp == drv || !design.isPinAlive(sp)) continue;
          // Only watch constrained sink pins (unconstrained/false-path pins have +inf
          // required time and would falsely trip `requireds_complete` in LocalConeEvaluator!).
          const float s_slk = timing.pinWorstSlack(sp, ieco::CornerMode::kLate);
          if (!std::isfinite(s_slk) || std::abs(s_slk) >= 1e-3f) continue;
          if (w_seen.insert(sp).second) watched.push_back(sp);
        }
      } else {
        // Mega-fanout net safety: bound watched-pin collection to top-K most critical sinks
        // instead of pushing tens/hundreds of thousands of sinks into LocalConeEvaluator.
        std::vector<std::pair<float, ieco::PinId>> top_sinks;
        top_sinks.reserve(kMaxWatchedPerNet + 1u);
        for (ieco::PinId sp : out_pins) {
          if (sp == drv || !design.isPinAlive(sp)) continue;
          const float s_slk = timing.pinWorstSlack(sp, ieco::CornerMode::kLate);
          if (!std::isfinite(s_slk) || std::abs(s_slk) >= 1e-3f) continue;
          if (top_sinks.size() < kMaxWatchedPerNet) {
            top_sinks.emplace_back(s_slk, sp);
            if (top_sinks.size() == kMaxWatchedPerNet) {
              std::make_heap(top_sinks.begin(), top_sinks.end());
            }
          } else if (s_slk < top_sinks.front().first) {
            std::pop_heap(top_sinks.begin(), top_sinks.end());
            top_sinks.back() = {s_slk, sp};
            std::push_heap(top_sinks.begin(), top_sinks.end());
          }
        }
        for (const auto& [slk_v, sp] : top_sinks) {
          (void)slk_v;
          if (w_seen.insert(sp).second) watched.push_back(sp);
        }
      }
    }
    if (s_batch.empty()) return 0u;

    const auto base = eval.measureAuthoritativeBaseline(watched, orig_nets);
    if (!base.validity.ok(opts.check_hold)) return 0u;

    bool committed = false;
    bool rejected_only_timing = false;
    uint32_t newly_committed = 0u;
    {
      analysis::LocalConeEvaluator::TrialScope trial(eval, s_batch, orig_nets);
      for (ieco::InstId vi : s_batch) trial.trackAllIncidentOriginalNets(vi);

      bool ok = true;
      bool failed_legal = false;
      std::vector<ieco::InstId> all_created_insts;
      std::vector<ieco::NetId> aff_nets = orig_nets;
      std::unordered_set<ieco::NetId> aff_set(orig_nets.begin(), orig_nets.end());
      auto addAff = [&](ieco::NetId n) {
        if (n != ieco::kInvalidId && design.isNetAlive(n) && aff_set.insert(n).second) {
          aff_nets.push_back(n);
        }
      };

      for (const auto& c : batch) {
        if (!design.isInstAlive(c.inst)) {
          ok = false;
          break;
        }
        if (c.kind == BatchOpKind::kParityTree && !c.replaced_insts.empty()) {
          for (ieco::InstId ri : c.replaced_insts) {
            if (!design.isInstAlive(ri) || !abacus->removeCell(ri)) {
              ok = false;
              failed_legal = true;
              break;
            }
          }
          if (!ok) break;
        } else if (c.kind != BatchOpKind::kClone && c.kind != BatchOpKind::kIsolateReceivers) {
          if (!abacus->removeCell(c.inst)) {
            ok = false;
            failed_legal = true;
            break;
          }
        }
      }

      if (ok) {
        for (const auto& c : batch) {
          if (c.kind == BatchOpKind::kIsolateReceivers) {
            bool loads_ok = !c.clone_loads.empty() && c.isolate_buf_master != ieco::kInvalidId;
            for (ieco::PinId lp : c.clone_loads) {
              if (!design.isPinAlive(lp) || design.pinNet(lp) != c.out_net) {
                loads_ok = false;
                break;
              }
            }
            if (!loads_ok) {
              ok = false;
              break;
            }
            ieco::BufferInsertionOptions bopts_iso;
            bopts_iso.location = c.clone_loc;
            bopts_iso.buffer_name_prefix = "bls_iso_" + std::to_string(++cand_seq);
            bopts_iso.net_name_prefix = "bls_iso_n_" + std::to_string(cand_seq);
            const auto bi =
                design.insertBuffer(c.out_net, c.clone_loads, c.isolate_buf_master, bopts_iso);
            if (!bi.ok() || bi.buffer == ieco::kInvalidId || !design.isInstAlive(bi.buffer)) {
              ok = false;
              break;
            }
            if (bi.output_net != ieco::kInvalidId && bi.output_net != c.out_net) {
              trial.trackCreatedNet(bi.output_net);
              addAff(bi.output_net);
            }
            all_created_insts.push_back(bi.buffer);
            const auto loc = design.instLocation(bi.buffer);
            if (!abacus->insertCell(bi.buffer, loc.x, loc.y)) {
              ok = false;
              failed_legal = true;
              break;
            }
          } else if (c.kind == BatchOpKind::kClone) {
            bool loads_ok = !c.clone_loads.empty();
            for (ieco::PinId lp : c.clone_loads) {
              if (!design.isPinAlive(lp) || design.pinNet(lp) != c.out_net) {
                loads_ok = false;
                break;
              }
            }
            if (!loads_ok) {
              ok = false;
              break;
            }
            const std::string cpfx = "bls_cl_" + std::to_string(++cand_seq);
            const ieco::InstId cl = design.cloneInst(c.inst, c.clone_loads, c.clone_loc, cpfx);
            if (cl == ieco::kInvalidId || !design.isInstAlive(cl)) {
              ok = false;
              break;
            }
            for (ieco::PinId cp : design.instPins(cl)) {
              if (design.isPinAlive(cp) && design.pinDir(cp) == ieco::PinDir::kOutput) {
                const ieco::NetId cn = design.pinNet(cp);
                if (cn != ieco::kInvalidId && cn != c.out_net) {
                  trial.trackCreatedNet(cn);
                  addAff(cn);
                }
              }
            }
            all_created_insts.push_back(cl);
            const auto loc = design.instLocation(cl);
            if (!abacus->insertCell(cl, loc.x, loc.y)) {
              ok = false;
              failed_legal = true;
              break;
            }
          } else if (c.kind == BatchOpKind::kParityTree && !c.replaced_insts.empty()) {
            const auto edit = design.replaceCone(c.replaced_insts, c.mapped);
            if (!edit.ok) {
              ok = false;
              break;
            }
            for (ieco::NetId cn : edit.created_nets) {
              trial.trackCreatedNet(cn);
              addAff(cn);
            }
            for (ieco::InstId ci : edit.created_insts) {
              all_created_insts.push_back(ci);
              const auto loc = design.instLocation(ci);
              if (!abacus->insertCell(ci, loc.x, loc.y)) {
                ok = false;
                failed_legal = true;
                break;
              }
            }
            if (!ok) break;
          } else {
            const std::array<ieco::InstId, 1> del_one = {c.inst};
            const auto edit = design.replaceCone(del_one, c.mapped);
            if (!edit.ok) {
              ok = false;
              break;
            }
            for (ieco::NetId cn : edit.created_nets) {
              trial.trackCreatedNet(cn);
              addAff(cn);
            }
            for (ieco::InstId ci : edit.created_insts) {
              all_created_insts.push_back(ci);
              const auto loc = design.instLocation(ci);
              if (!abacus->insertCell(ci, loc.x, loc.y)) {
                ok = false;
                failed_legal = true;
                break;
              }
            }
            if (!ok) break;
            // Atomic compound `{decomposition + near-far receiver isolation}`
            // executes inside the same TrialScope + Abacus + OpenSTA transaction!
            if (c.has_compound_iso && !c.clone_loads.empty() &&
                c.isolate_buf_master != ieco::kInvalidId) {
              bool loads_ok = true;
              for (ieco::PinId lp : c.clone_loads) {
                if (!design.isPinAlive(lp) || design.pinNet(lp) != c.out_net) {
                  loads_ok = false;
                  break;
                }
              }
              if (!loads_ok) {
                ok = false;
                break;
              }
              ieco::BufferInsertionOptions bopts_iso;
              bopts_iso.location = c.clone_loc;
              bopts_iso.buffer_name_prefix = "bls_ciso_" + std::to_string(++cand_seq);
              bopts_iso.net_name_prefix = "bls_ciso_n_" + std::to_string(cand_seq);
              const auto bi =
                  design.insertBuffer(c.out_net, c.clone_loads, c.isolate_buf_master, bopts_iso);
              if (!bi.ok() || bi.buffer == ieco::kInvalidId || !design.isInstAlive(bi.buffer)) {
                ok = false;
                break;
              }
              if (bi.output_net != ieco::kInvalidId && bi.output_net != c.out_net) {
                trial.trackCreatedNet(bi.output_net);
                addAff(bi.output_net);
              }
              all_created_insts.push_back(bi.buffer);
              const auto loc = design.instLocation(bi.buffer);
              if (!abacus->insertCell(bi.buffer, loc.x, loc.y)) {
                ok = false;
                failed_legal = true;
                break;
              }
            }
          }
        }
      }

      if (ok) {
        for (ieco::InstId pi : abacus->pendingInsts()) trial.trackAllIncidentOriginalNets(pi);
        if (!trial.flushAbacusMoves(nullptr, max_disp_dbu)) {
          ok = false;
          failed_legal = true;
        }
      }

      double paired_reclaim_dbu2 = 0.0;
      uint32_t paired_reclaim_cnt = 0u;
      if (ok) {
        const double dens_allow =
            std::min(0.995, std::max(std::max(opts.max_local_density, 0.98),
                                     pre_wave_max_dens + 0.03));
        auto checkBatchDensAndLegality = [&](ieco::PointDbu& out_hot) -> bool {
          if (!abacus->verifyTouchedSubrows() || trial.maxAbacusDisplacementDbu() > max_disp_dbu) {
            return false;
          }
          for (ieco::InstId ci : all_created_insts) {
            if (!design.isInstAlive(ci)) continue;
            const auto loc = design.instLocation(ci);
            if (abacus->localDensityAt(loc.x, loc.y, dens_half_w, 3) > dens_allow) {
              out_hot = loc;
              return false;
            }
          }
          return true;
        };
        ieco::PointDbu hot_pt =
            (!all_created_insts.empty() && design.isInstAlive(all_created_insts.front()))
                ? design.instLocation(all_created_insts.front())
                : ieco::PointDbu{0, 0};
        if (!checkBatchDensAndLegality(hot_pt)) {
          // On singleton local-density / displacement rejection, pair
          // the edit with nearby positive-slack downsizing inside the SAME atomic TrialScope!
          if (batch.size() == 1u && opts.enable_self_funding_reclaim &&
              !all_created_insts.empty()) {
            const std::unordered_set<ieco::InstId> cr_set(all_created_insts.begin(),
                                                          all_created_insts.end());
            const int32_t wx0 = hot_pt.x - dens_half_w;
            const int32_t wx1 = hot_pt.x + dens_half_w;
            const int32_t wy0 = hot_pt.y - 3 * scale.row_h_dbu;
            const int32_t wy1 = hot_pt.y + 3 * scale.row_h_dbu;
            const double need_dbu2 =
                std::max(1.0, 1.30 * std::max(0.0, batch[0].new_area_dbu2 - batch[0].old_area_dbu2));
            const float min_slk = static_cast<float>(3.0 * d_fo4);
            const float dslim = timing.designMaxSlewLimit();
            struct LocalDown {
              ieco::InstId inst = ieco::kInvalidId;
              ieco::MasterId new_mid = ieco::kInvalidId;
              double freed_dbu2 = 0.0;
              double score = 0.0;
            };
            std::vector<LocalDown> lpool;
            abc_bridge::NetProtectionCache local_prot_cache;
            const uint32_t ni_s = design.numInstSlots();
            for (ieco::InstId rid = 0; rid < ni_s; ++rid) {
              if (!design.isInstAlive(rid) || cr_set.count(rid) || rid == batch[0].inst) continue;
              const auto rloc = design.instLocation(rid);
              if (rloc.x < wx0 || rloc.x > wx1 || rloc.y < wy0 || rloc.y > wy1) continue;
              ieco::PinId rop = ieco::kInvalidId;
              std::string rot;
              if (!isSingleOutputCombGate(design, timing, rid, rop, rot, &local_prot_cache)) continue;
              const float slk = timing.pinWorstSlack(rop, ieco::CornerMode::kLate);
              if (!std::isfinite(slk) || slk < min_slk) continue;
              const ieco::MasterId rmid = design.instMaster(rid);
              const auto* rci = candidates.info(rmid);
              if (!rci || rci->is_delay_cell || rci->output_term.empty()) continue;
              const float load = timing.netTotalCap(design.pinNet(rop), ieco::CornerMode::kLate);
              if (!std::isfinite(load) || load <= 0.0f) continue;
              ieco::PinId win_p = ieco::kInvalidId;
              float wslew = 20e-12f;
              for (ieco::PinId p : design.instPins(rid)) {
                if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
                const float sr = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
                const float sf = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
                const float sw = std::max(std::isfinite(sr) ? sr : 0.0f, std::isfinite(sf) ? sf : 0.0f);
                if (win_p == ieco::kInvalidId || sw > wslew) {
                  win_p = p;
                  wslew = std::max(10e-12f, sw);
                }
              }
              if (win_p == ieco::kInvalidId) continue;
              const std::string itn(design.pinTermName(win_p));
              const auto br = timing.predictCellArc(rmid, itn, rci->output_term, load, wslew,
                                                    ieco::CornerMode::kLate, ieco::RiseFall::kRise);
              const auto bf = timing.predictCellArc(rmid, itn, rci->output_term, load, wslew,
                                                    ieco::CornerMode::kLate, ieco::RiseFall::kFall);
              if (!br.valid || !bf.valid) continue;
              const double base_d =
                  std::max(static_cast<double>(br.delay_s), static_cast<double>(bf.delay_s));
              const int32_t orig_h = design.masterSize(rmid).h;
              ieco::MasterId best_m = ieco::kInvalidId;
              double best_f = 0.0, best_sc = 0.0;
              for (ieco::MasterId m : candidates.downsizeCandidates(rmid, /*zero_disp=*/false, 6u)) {
                if (m == rmid || design.isDontUseMaster(m) || design.masterSize(m).h != orig_h) {
                  continue;
                }
                const auto* cm = candidates.info(m);
                if (!cm || cm->is_delay_cell || cm->output_term.empty()) continue;
                if (cm->area_dbu2 >= rci->area_dbu2 - 1.0) continue;
                const float mc_l = timing.masterMaxCap(m, cm->output_term);
                if (std::isfinite(mc_l) && mc_l > 0.0f && load > mc_l * 0.72f) continue;
                const auto pr = timing.predictCellArc(m, itn, cm->output_term, load, wslew,
                                                      ieco::CornerMode::kLate, ieco::RiseFall::kRise);
                const auto pf = timing.predictCellArc(m, itn, cm->output_term, load, wslew,
                                                      ieco::CornerMode::kLate, ieco::RiseFall::kFall);
                if (!pr.valid || !pf.valid) continue;
                const double di = std::max(
                    0.0, std::max(static_cast<double>(pr.delay_s), static_cast<double>(pf.delay_s)) -
                             base_d);
                if (di > 0.20 * static_cast<double>(slk)) continue;
                const float csw = std::max(pr.slew_s, pf.slew_s);
                float slm = timing.masterMaxSlew(m, cm->output_term);
                if (std::isfinite(dslim) && dslim > 0.0f) {
                  slm = (std::isfinite(slm) && slm > 0.0f) ? std::min(slm, dslim) : dslim;
                }
                if (std::isfinite(slm) && slm > 0.0f && csw > slm * 0.78f) continue;
                const double f = rci->area_dbu2 - cm->area_dbu2;
                const double sc = f / std::max(1e-12, di + 2e-12);
                if (f > best_f + 1.0 || (std::abs(f - best_f) <= 1.0 && sc > best_sc)) {
                  best_m = m;
                  best_f = f;
                  best_sc = sc;
                }
              }
              if (best_m != ieco::kInvalidId) {
                lpool.push_back({rid, best_m, best_f, best_sc});
              }
            }
            std::sort(lpool.begin(), lpool.end(), [](const LocalDown& a, const LocalDown& b) {
              const double sa = std::isfinite(a.score) ? a.score : -1e30;
              const double sb = std::isfinite(b.score) ? b.score : -1e30;
              if (sa != sb) return sa > sb;
              return a.inst < b.inst;
            });
            for (const auto& ld : lpool) {
              if (paired_reclaim_dbu2 >= need_dbu2 || paired_reclaim_cnt >= 12u) break;
              trial.trackAllIncidentOriginalNets(ld.inst);
              for (ieco::PinId p : design.instPins(ld.inst)) {
                if (design.isPinAlive(p)) addAff(design.pinNet(p));
              }
              if (!design.replaceMaster(ld.inst, ld.new_mid)) continue;
              if (!abacus->resizeCell(ld.inst, design.masterSize(ld.new_mid).w)) break;
              paired_reclaim_dbu2 += ld.freed_dbu2;
              ++paired_reclaim_cnt;
            }
            if (paired_reclaim_cnt > 0u) {
              for (ieco::InstId pi : abacus->pendingInsts()) trial.trackAllIncidentOriginalNets(pi);
              if (!trial.flushAbacusMoves(nullptr, max_disp_dbu) ||
                  !checkBatchDensAndLegality(hot_pt)) {
                ok = false;
                failed_legal = true;
              }
            } else {
              ok = false;
              failed_legal = true;
            }
          } else {
            ok = false;
            failed_legal = true;
          }
        }
      }
      if (failed_legal) ++res.rejected_legal;

      if (ok) {
        for (ieco::InstId ci : all_created_insts) {
          if (!design.isInstAlive(ci)) continue;
          for (ieco::PinId p : design.instPins(ci)) {
            if (design.isPinAlive(p)) addAff(design.pinNet(p));
          }
        }
        // Wave 2A-4: Two-stage exact gate — screen rejected BATCH-LOWSTACK trials with fast
        // kLocalProjection (`evaluateTrial`), escalating ONLY passing trials to authoritative
        // `evaluateFullIncremental` before commit (100% identical commit acceptance!).
        const auto fast = trial.evaluateTrial(watched, aff_nets);
        const bool fast_drv_ok =
            fast.validity.ok(opts.check_hold) &&
            fast.global_slew_vios <= base.global_slew_vios &&
            fast.global_cap_vios <= base.global_cap_vios &&
            fast.global_fanout_vios <= base.global_fanout_vios &&
            fast.local_slew_vios <= base.local_slew_vios &&
            fast.local_cap_vios <= base.local_cap_vios &&
            fast.local_fanout_vios <= base.local_fanout_vios;
        const bool fast_hold_ok =
            !opts.check_hold ||
            (fast.global_hold_wns >=
                 std::min(base.global_hold_wns, opts.hold_margin_s) - 3e-12f &&
             fast.global_hold_tns >= base.global_hold_tns - 10e-12f);
        const float fd_wns = fast.global_wns - base.global_wns;
        const float fd_tns = fast.global_tns - base.global_tns;
        const float fd_cone_wns =
            (std::isfinite(fast.cone_worst_slack) && std::isfinite(base.cone_worst_slack))
                ? (fast.cone_worst_slack - base.cone_worst_slack)
                : 0.0f;
        const float fd_cone_tns =
            (std::isfinite(fast.cone_tns) && std::isfinite(base.cone_tns))
                ? (fast.cone_tns - base.cone_tns)
                : 0.0f;
        const bool fast_win = batchedLowStackFastScreenWin(batch.size(), fd_wns, fd_tns,
                                                           fd_cone_wns, fd_cone_tns);

        if (!fast_drv_ok) {
          ++res.rejected_drv;
          ok = false;
        } else if (!fast_hold_ok) {
          ++res.rejected_hold;
          ok = false;
        } else if (!fast_win) {
          ++res.rejected_timing;
          rejected_only_timing = true;
          ok = false;
        } else {
          const auto after = trial.evaluateFullIncremental(watched, aff_nets);
          const bool valid_ok =
              after.validity.ok(opts.check_hold) && after.validity.requireds_complete &&
              after.validity.drv_complete &&
              after.validity.measured_setup_endpoints == base.validity.measured_setup_endpoints &&
              (!opts.check_hold ||
               after.validity.measured_hold_endpoints == base.validity.measured_hold_endpoints);
          const bool drv_ok =
              after.global_slew_vios <= base.global_slew_vios &&
              after.global_cap_vios <= base.global_cap_vios &&
              after.global_fanout_vios <= base.global_fanout_vios &&
              after.local_slew_vios <= base.local_slew_vios &&
              after.local_cap_vios <= base.local_cap_vios &&
              after.local_fanout_vios <= base.local_fanout_vios;
          const bool hold_ok =
              !opts.check_hold ||
              (after.global_hold_wns >= std::min(base.global_hold_wns, opts.hold_margin_s) &&
               after.global_hold_tns >= base.global_hold_tns);
          const float d_wns = after.global_wns - base.global_wns;
          const float d_tns = after.global_tns - base.global_tns;
          const bool win =
              (batch.size() > 1u)
                  ? ((d_wns >= -2e-12f && d_tns >= 15e-12f) ||
                     (d_wns >= 2e-12f && d_tns >= -5e-12f))
                  : (d_wns >= -1e-12f && d_tns >= -2e-12f &&
                     (d_wns >= 2e-12f || d_tns >= 15e-12f));

          if (!valid_ok || !drv_ok) {
            ++res.rejected_drv;
            ok = false;
          } else if (!hold_ok) {
            ++res.rejected_hold;
            ok = false;
          } else if (!win) {
            ++res.rejected_timing;
            rejected_only_timing = true;
            ok = false;
          } else {
            double actual_new_area_dbu2 = 0.0;
            for (ieco::InstId ci : all_created_insts) {
              if (design.isInstAlive(ci)) {
                actual_new_area_dbu2 +=
                    static_cast<double>(design.masterSize(design.instMaster(ci)).area());
              }
            }
            trial.commit();
            committed = true;
            newly_committed = static_cast<uint32_t>(s_batch.size());
            ++res.waves_committed;
            res.commits += newly_committed;
            for (const auto& c : batch) {
              worklist_cache[c.inst].committed = true;
              for (ieco::InstId ri : c.replaced_insts) worklist_cache[ri].committed = true;
              switch (c.kind) {
                case BatchOpKind::kHighStack: ++res.high_stack_commits; break;
                case BatchOpKind::kXor3: ++res.xor3_commits; break;
                case BatchOpKind::kXor2: ++res.xor2_commits; break;
                case BatchOpKind::kMux4: ++res.mux4_commits; break;
                case BatchOpKind::kClone: ++res.clone_commits; break;
                case BatchOpKind::kIsolateReceivers: ++res.isolate_commits; break;
                case BatchOpKind::kParityTree: ++res.parity_tree_commits; break;
              }
              if (c.has_compound_iso) ++res.isolate_commits;
            }
            res.net_gate_delta += static_cast<int32_t>(all_created_insts.size()) -
                                  static_cast<int32_t>(deleted_inst_count);
            const double da_dbu2 =
                actual_new_area_dbu2 - old_deleted_area_dbu2 - paired_reclaim_dbu2;
            live_std_area_dbu2 += da_dbu2;
            res.net_area_delta_um2 += da_dbu2 * dbu2_to_um2;
            if (paired_reclaim_cnt > 0u) {
              res.reclaimed_insts += paired_reclaim_cnt;
              res.reclaimed_area_um2 += paired_reclaim_dbu2 * dbu2_to_um2;
            }
            res.wns_after_s = after.global_wns;
            res.tns_after_s = after.global_tns;
          }
        }
      }

      if (!committed) trial.rollback();
    }

    if (committed) {
      timing.updateIncremental();
      return newly_committed;
    }

    timing.reconcileReclaimedSlots();
    if (batch.size() >= 2u && depth < kMaxSplitDepth && cur_wave_splits < kMaxSplitsPerWave &&
        !wallExceeded()) {
      ++res.wave_splits;
      ++cur_wave_splits;
      const size_t mid = batch.size() / 2u;
      std::vector<BatchCand> left(batch.begin(), batch.begin() + static_cast<ptrdiff_t>(mid));
      std::vector<BatchCand> right(batch.begin() + static_cast<ptrdiff_t>(mid), batch.end());
      const uint32_t left_c = commitBatchWithSplit(left, depth + 1);
      const uint32_t right_c = commitBatchWithSplit(right, depth + 1);
      return left_c + right_c;
    }
    // Leaf rejection: record ONLY the failed operator bit under this candidate's electrical/
    // placement state key so (a) an independent fallback operator on the same boundary stays
    // eligible, and (b) any neighbor commit changing state_key automatically re-enables retry!
    for (const auto& c : batch) {
      auto& we = worklist_cache[c.inst];
      if (!(we.key == c.state_key)) {
        we.key = c.state_key;
        we.exhausted_or_infeasible = false;
        we.rejected_op_mask = 0u;
      }
      we.rejected_op_mask |= opMaskBit(c.kind);
    }
    return 0u;
  };

  // Self-funding non-critical overdrive area reclaim helper (Abacus-legal, setup/hold/DRV safe):
  // reclaims area from positive-slack (>= 5*d_fo4) over-driven gates whenever area budget or die
  // utilization gets tight so 88-94% dense dies self-fund critical-path decomposition!
  std::unordered_set<ieco::InstId> tried_reclaim;
  const float design_slew_lim = timing.designMaxSlewLimit();
  auto runSelfFundingReclaim = [&](double target_reclaim_um2) -> double {
    if (!opts.enable_self_funding_reclaim || target_reclaim_um2 <= 0.0) return 0.0;
    struct ReclaimOp {
      ieco::InstId inst = ieco::kInvalidId;
      ieco::MasterId new_mid = ieco::kInvalidId;
      double freed_um2 = 0.0;
      double score = 0.0;
      std::vector<ieco::NetId> touched;
    };
    const float min_slk = static_cast<float>(3.0 * d_fo4);
    const float vt_slk = static_cast<float>(8.0 * d_fo4);
    std::vector<ReclaimOp> rpool;
    abc_bridge::NetProtectionCache reclaim_prot_cache(design.numNetSlots());
    const uint32_t ni = design.numInstSlots();
    for (ieco::InstId id = 0; id < ni; ++id) {
      if (tried_reclaim.count(id)) continue;
      if (!design.isInstAlive(id) || design.isInstFixed(id) || design.isInstProtected(id)) continue;
      ieco::PinId out_p = ieco::kInvalidId;
      std::string out_t;
      if (!isSingleOutputCombGate(design, timing, id, out_p, out_t, &reclaim_prot_cache)) continue;
      const float slk = timing.pinWorstSlack(out_p, ieco::CornerMode::kLate);
      if (!std::isfinite(slk) || slk < min_slk || slk > 1e-3f) continue;
      const ieco::MasterId orig = design.instMaster(id);
      const auto* ci = candidates.info(orig);
      if (!ci || ci->is_delay_cell || ci->output_term.empty()) continue;

      bool nets_ok = true;
      std::vector<ieco::NetId> touched;
      ieco::PinId worst_in = ieco::kInvalidId;
      float worst_slew = 0.0f;
      float worst_arr = -std::numeric_limits<float>::infinity();
      for (ieco::PinId p : design.instPins(id)) {
        if (!design.isPinAlive(p)) continue;
        const ieco::NetId n = design.pinNet(p);
        if (timing.isClockPin(p) || reclaim_prot_cache.isProtected(design, timing, n)) {
          nets_ok = false;
          break;
        }
        touched.push_back(n);
        if (design.pinDir(p) == ieco::PinDir::kInput) {
          const float ar = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
          const float af = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
          const float a =
              std::max(std::isfinite(ar) ? ar : -1e30f, std::isfinite(af) ? af : -1e30f);
          if (a > worst_arr) {
            worst_arr = a;
            worst_in = p;
            const float sr = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const float sf = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
            worst_slew = std::max(std::isfinite(sr) ? sr : 0.0f, std::isfinite(sf) ? sf : 0.0f);
          }
        }
      }
      if (!nets_ok || worst_in == ieco::kInvalidId || !(worst_slew > 0.0f) || worst_slew >= 1e-6f) {
        continue;
      }
      const ieco::NetId out_net = design.pinNet(out_p);
      const float load = timing.netTotalCap(out_net, ieco::CornerMode::kLate);
      if (!std::isfinite(load) || load <= 0.0f) continue;
      const auto in_t = design.pinTermName(worst_in);
      const auto br = timing.predictCellArc(orig, in_t, ci->output_term, load, worst_slew,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto bf = timing.predictCellArc(orig, in_t, ci->output_term, load, worst_slew,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (!br.valid || !bf.valid) continue;
      const double base_d =
          std::max(static_cast<double>(br.delay_s), static_cast<double>(bf.delay_s));
      const double orig_a_um2 = ci->area_dbu2 * dbu2_to_um2;
      const int32_t orig_h = design.masterSize(orig).h;

      ieco::MasterId best_m = ieco::kInvalidId;
      double best_freed = 0.0;
      double best_sc = 0.0;
      for (ieco::MasterId m : candidates.downsizeCandidates(orig, /*zero_disp=*/false, 8u)) {
        if (m == orig || design.isDontUseMaster(m) || design.masterSize(m).h != orig_h) continue;
        const auto* cm = candidates.info(m);
        if (!cm || cm->is_delay_cell || cm->output_term.empty()) continue;
        if (cm->vt_rank < ci->vt_rank && slk < vt_slk) continue;
        const double cand_a_um2 = cm->area_dbu2 * dbu2_to_um2;
        if (cand_a_um2 >= orig_a_um2 - 1e-4) continue;
        const float max_c = timing.masterMaxCap(m, cm->output_term);
        if (std::isfinite(max_c) && max_c > 0.0f && load > max_c * 0.72f) continue;
        const auto pr = timing.predictCellArc(m, in_t, cm->output_term, load, worst_slew,
                                              ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const auto pf = timing.predictCellArc(m, in_t, cm->output_term, load, worst_slew,
                                              ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        if (!pr.valid || !pf.valid) continue;
        const double d_inc = std::max(
            0.0, std::max(static_cast<double>(pr.delay_s), static_cast<double>(pf.delay_s)) -
                     base_d);
        if (d_inc > 0.20 * static_cast<double>(slk)) continue;
        const float cslew = std::max(pr.slew_s, pf.slew_s);
        float slim = timing.masterMaxSlew(m, cm->output_term);
        if (std::isfinite(design_slew_lim) && design_slew_lim > 0.0f) {
          slim = (std::isfinite(slim) && slim > 0.0f) ? std::min(slim, design_slew_lim)
                                                      : design_slew_lim;
        }
        if (std::isfinite(slim) && slim > 0.0f && cslew > slim * 0.78f) continue;
        const double freed = orig_a_um2 - cand_a_um2;
        const double sc = freed / std::max(1e-12, d_inc + 2e-12);
        if (freed > best_freed + 1e-6 || (std::abs(freed - best_freed) <= 1e-6 && sc > best_sc)) {
          best_m = m;
          best_freed = freed;
          best_sc = sc;
        }
      }
      if (best_m != ieco::kInvalidId) {
        rpool.push_back({id, best_m, best_freed, best_sc, std::move(touched)});
      }
    }
    if (rpool.empty()) return 0.0;
    std::sort(rpool.begin(), rpool.end(), [](const ReclaimOp& a, const ReclaimOp& b) {
      const double sa = std::isfinite(a.score) ? a.score : -1e30;
      const double sb = std::isfinite(b.score) ? b.score : -1e30;
      if (sa != sb) return sa > sb;
      return a.inst < b.inst;
    });

    std::vector<ReclaimOp> rbatch;
    std::unordered_set<ieco::NetId> rnets;
    double est_freed = 0.0;
    for (auto& ro : rpool) {
      if (rbatch.size() >= 64u || est_freed >= target_reclaim_um2) break;
      bool clash = false;
      for (ieco::NetId n : ro.touched) {
        if (rnets.count(n)) {
          clash = true;
          break;
        }
      }
      if (clash) continue;
      for (ieco::NetId n : ro.touched) rnets.insert(n);
      est_freed += ro.freed_um2;
      rbatch.push_back(std::move(ro));
    }
    if (rbatch.empty()) return 0.0;
    for (const auto& ro : rbatch) tried_reclaim.insert(ro.inst);

    std::function<double(const std::vector<ReclaimOp>&, int)> commitReclaim =
        [&](const std::vector<ReclaimOp>& sub, int depth) -> double {
      if (sub.empty()) return 0.0;
      std::vector<ieco::InstId> seeds;
      std::vector<ieco::NetId> orig_nets;
      std::unordered_set<ieco::NetId> nset;
      for (const auto& ro : sub) {
        if (!design.isInstAlive(ro.inst)) continue;
        seeds.push_back(ro.inst);
        for (ieco::NetId n : ro.touched) {
          if (nset.insert(n).second) orig_nets.push_back(n);
        }
      }
      if (seeds.empty()) return 0.0;
      const auto base = eval.measureAuthoritativeBaseline({}, orig_nets);
      if (!base.validity.ok(opts.check_hold)) return 0.0;

      bool committed = false;
      double freed_dbu2 = 0.0;
      {
        analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, orig_nets);
        for (ieco::InstId si : seeds) trial.trackAllIncidentOriginalNets(si);
        bool ok = true;
        for (const auto& ro : sub) {
          if (!design.isInstAlive(ro.inst)) {
            ok = false;
            break;
          }
          const double old_a =
              static_cast<double>(design.masterSize(design.instMaster(ro.inst)).area());
          if (!design.replaceMaster(ro.inst, ro.new_mid)) {
            ok = false;
            break;
          }
          const auto nsz = design.masterSize(ro.new_mid);
          freed_dbu2 += old_a - static_cast<double>(nsz.area());
          if (!abacus->resizeCell(ro.inst, nsz.w)) {
            ok = false;
            break;
          }
        }
        if (ok) {
          for (ieco::InstId pi : abacus->pendingInsts()) trial.trackAllIncidentOriginalNets(pi);
          if (!trial.flushAbacusMoves(nullptr, max_disp_dbu) || !abacus->verifyTouchedSubrows()) ok = false;
        }
        if (ok) {
          // Wave 2A-4: Two-stage exact gate for self-funding reclaim batches.
          const auto fast = trial.evaluateTrial({}, orig_nets);
          const bool fast_ok =
              fast.validity.ok(opts.check_hold) &&
              fast.global_wns >= base.global_wns - 3e-12f &&
              fast.global_tns >= base.global_tns - 10e-12f &&
              fast.global_slew_vios <= base.global_slew_vios &&
              fast.global_cap_vios <= base.global_cap_vios &&
              fast.global_fanout_vios <= base.global_fanout_vios &&
              (!opts.check_hold ||
               (fast.global_hold_wns >=
                    std::min(base.global_hold_wns, opts.hold_margin_s) - 3e-12f &&
                fast.global_hold_tns >= base.global_hold_tns - 10e-12f));
          if (fast_ok) {
            const auto after = trial.evaluateFullIncremental({}, orig_nets);
            const bool ok_all =
                after.validity.ok(opts.check_hold) &&
                after.global_wns >= base.global_wns - 1e-12f &&
                after.global_tns >= base.global_tns - 5e-12f &&
                after.global_slew_vios <= base.global_slew_vios &&
                after.global_cap_vios <= base.global_cap_vios &&
                after.global_fanout_vios <= base.global_fanout_vios &&
                (!opts.check_hold ||
                 (after.global_hold_wns >= std::min(base.global_hold_wns, opts.hold_margin_s) &&
                  after.global_hold_tns >= base.global_hold_tns));
            if (ok_all) {
              trial.commit();
              committed = true;
              live_std_area_dbu2 -= freed_dbu2;
              const double freed_um2 = freed_dbu2 * dbu2_to_um2;
              res.net_area_delta_um2 -= freed_um2;
              res.reclaimed_insts += static_cast<uint32_t>(sub.size());
              res.reclaimed_area_um2 += freed_um2;
            }
          }
        }
        if (!committed) trial.rollback();
      }
      if (committed) {
        timing.updateIncremental();
        return freed_dbu2 * dbu2_to_um2;
      }
      timing.reconcileReclaimedSlots();
      if (sub.size() >= 4u && depth < 2) {
        const size_t mid = sub.size() / 2u;
        std::vector<ReclaimOp> l(sub.begin(), sub.begin() + static_cast<ptrdiff_t>(mid));
        std::vector<ReclaimOp> r(sub.begin() + static_cast<ptrdiff_t>(mid), sub.end());
        const double l_freed = commitReclaim(l, depth + 1);
        const double r_freed = commitReclaim(r, depth + 1);
        return l_freed + r_freed;
      }
      return 0.0;
    };
    return commitReclaim(rbatch, 0);
  };

  uint32_t consecutive_low_gain_waves = 0u;
  uint32_t consecutive_zero_commit_waves = 0u;
  for (uint32_t wave = 0; wave < eff_max_waves; ++wave) {
    if (wallExceeded() || res.commits >= eff_max_commits) break;
    // Self-fund area headroom whenever die utilization or area budget approaches its ceiling
    // (including strict zero-growth mode max_area_growth_um2 == 0.0 above pre_cts_growth_ceiling).
    const bool near_util = (currentUtil() >= opts.max_utilization - 0.008);
    const bool near_budget = (opts.use_area_budget || opts.max_area_growth_um2 > 0.0) &&
                             (res.net_area_delta_um2 >= opts.max_area_growth_um2 * 0.75);
    if (opts.enable_self_funding_reclaim && (near_util || near_budget)) {
      const double placeable_um2 = placeable_area_dbu2 * dbu2_to_um2;
      const double util_excess_um2 =
          std::max(0.0, (live_std_area_dbu2 - (opts.max_utilization - 0.003) * placeable_area_dbu2) *
                            dbu2_to_um2);
      const double target_um2 =
          std::min(0.015 * placeable_um2, std::max({10.0, 0.005 * placeable_um2, util_excess_um2}));
      (void)runSelfFundingReclaim(target_um2);
    }
    if (currentUtil() >= opts.max_utilization) break;
    const auto gm = timing.globalMetrics();
    if (!std::isfinite(gm.setup_wns) || gm.setup_wns >= -15e-12f) break;
    const float slack_cutoff =
        std::min(-10e-12f, gm.setup_wns + opts.slack_band_fraction * std::abs(gm.setup_wns));
    // Continuous Liberty-calibrated area shadow price for full X0P5..X16 drive ladder selection:
    // gentle when whitespace is abundant, rises smoothly as currentUtil -> max_utilization!
    const double ref_cell_dbu2 =
        std::max(1.0, static_cast<double>(scale.row_h_dbu) * static_cast<double>(scale.row_h_dbu));
    const double util_headroom = std::max(0.015, opts.max_utilization - currentUtil());
    const double area_price_s_per_dbu2 =
        (0.012 * d_fo4 / ref_cell_dbu2) * (0.08 / util_headroom);

    // Step 1: Collect all alive combinational/repeater targets in the critical slack band,
    // pre-filtering cheap structural/electrical eligibility and skipping unchanged exhausted
    // worklist entries in O(1) so no target is ever starved behind a truncated prefix.
    struct RawTarget {
      ieco::InstId inst = ieco::kInvalidId;
      ieco::PinId out_pin = ieco::kInvalidId;
      ieco::NetId out_net = ieco::kInvalidId;
      std::string out_term;
      bool is_xor3 = false;
      bool is_xnor3 = false;
      bool is_xor2 = false;
      bool is_xnor2 = false;
      bool is_parity_root = false;
      bool is_mux4 = false;
      Mux4PinRoles mux4_roles;
      bool is_high_stack = false;
      bool is_drive_capped = false;
      bool is_clone_cand = false;
      bool is_hfn_repeater = false;
      uint32_t stack = 1u;
      uint32_t fanout = 1u;
      float out_slack_s = 0.0f;
      double pre_dens = 0.0;
      TargetStateKey state_key;
      uint8_t rej_op_mask = 0u;
    };
    // Upper fanout cap for single-gate Path-B cloning / receiver isolation.
    // All normal fanout nets (<= 128 sinks) retain exact evaluation; mega-HFN broadcast nets
    // (> 128 sinks) belong to SpatialHfn / RepeaterTreeOpt and never trigger O(F^2) cuts.
    constexpr uint32_t kMaxCloneIsoFanout = 128u;
    abc_bridge::NetProtectionCache wave_prot_cache(design.numNetSlots());
    std::vector<RawTarget> targets;
    const uint32_t ni = design.numInstSlots();
    for (ieco::InstId inst = 0; inst < ni; ++inst) {
      auto wc_it = worklist_cache.find(inst);
      if (wc_it != worklist_cache.end() && wc_it->second.committed) continue;
      if (!design.isInstAlive(inst) || design.isInstFixed(inst) || design.isInstProtected(inst)) {
        continue;
      }
      ieco::PinId out_pin = ieco::kInvalidId;
      std::string out_term;
      bool is_hfn_rep = false;
      if (!isSingleOutputCombOrRepeaterDriver(design, timing, inst, out_pin, out_term,
                                              is_hfn_rep, &wave_prot_cache)) {
        continue;
      }
      const ieco::NetId out_net = design.pinNet(out_pin);
      if (wave_prot_cache.isProtected(design, timing, out_net)) {
        continue;
      }
      const float oslk = timing.pinWorstSlack(out_pin, ieco::CornerMode::kLate);
      if (!std::isfinite(oslk) || oslk > slack_cutoff) continue;

      const ieco::MasterId mid = design.instMaster(inst);
      const auto* ci = candidates.info(mid);
      if (!ci || !ci->has_truth_table || ci->is_delay_cell) continue;
      if (ci->num_inputs < 1u || ci->num_inputs > 6u) continue;

      // Early worklist-cache fast reject for unchanged exhausted instances BEFORE
      // running parity parent classification, equivMasters, per-sink slack/bbox, or density!
      const auto iloc = design.instLocation(inst);
      const int32_t out_slack_q =
          static_cast<int32_t>(std::llround(static_cast<double>(oslk) / 2e-12));
      const auto out_net_pins = design.netPins(out_net);
      const double dens_cap = opts.enable_self_funding_reclaim ? 0.960 : 0.945;
      bool have_fanout = false;
      uint32_t fanout = 0u;
      bool have_raw_cap = false;
      float raw_cap = 0.0f;
      uint32_t out_cap_q = 0u;
      bool have_min_in_slk = false;
      float min_in_slk = std::numeric_limits<float>::infinity();
      int32_t min_in_slk_q = 0;
      bool have_pre_dens = false;
      double pre_dens = 0.0;
      uint32_t dens_q = 0u;
      if (wc_it != worklist_cache.end() && wc_it->second.exhausted_or_infeasible) {
        const auto& ck = wc_it->second.key;
        if (ck.master == mid && ck.loc_x == iloc.x && ck.loc_y == iloc.y &&
            ck.out_slack_q == out_slack_q) {
          for (ieco::PinId np : out_net_pins) {
            if (design.isPinAlive(np) && np != out_pin) ++fanout;
          }
          have_fanout = true;
          if (ck.fanout == fanout) {
            raw_cap = timing.netTotalCap(out_net, ieco::CornerMode::kLate);
            out_cap_q = std::isfinite(raw_cap) && raw_cap > 0.0f
                            ? static_cast<uint32_t>(
                                  std::llround(static_cast<double>(raw_cap) / 2.5e-16))
                            : 0u;
            have_raw_cap = true;
            if (ck.out_cap_q == out_cap_q) {
              for (ieco::PinId ip : design.instPins(inst)) {
                if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
                const float isl = timing.pinWorstSlack(ip, ieco::CornerMode::kLate);
                if (std::isfinite(isl) && std::abs(isl) < 1e-3f) {
                  min_in_slk = std::min(min_in_slk, isl);
                }
              }
              min_in_slk_q = std::isfinite(min_in_slk)
                                 ? static_cast<int32_t>(
                                       std::llround(static_cast<double>(min_in_slk) / 2e-12))
                                 : 0;
              have_min_in_slk = true;
              if (ck.min_in_slk_q == min_in_slk_q) {
                pre_dens = abacus->localDensityAt(iloc.x, iloc.y, dens_half_w, 3);
                if (pre_dens > dens_cap) continue;
                dens_q = static_cast<uint32_t>(
                    std::clamp(std::llround(pre_dens * 100.0), 0LL, 100LL));
                have_pre_dens = true;
                if (ck.dens_q == dens_q) continue;
              }
            }
          }
        }
      }

      const bool is_xor3 = !is_hfn_rep && (ci->num_inputs == 3u && ci->truth_table == 0x96u);
      const bool is_xnor3 = !is_hfn_rep && (ci->num_inputs == 3u && ci->truth_table == 0x69u);
      const bool is_xor2 = !is_hfn_rep && opts.enable_asymmetric_xor2 && mux_inv_cat.valid() &&
                           (ci->num_inputs == 2u && ci->truth_table == 0x6u);
      const bool is_xnor2 = !is_hfn_rep && opts.enable_asymmetric_xor2 && mux_inv_cat.valid() &&
                            (ci->num_inputs == 2u && ci->truth_table == 0x9u);
      // Cheap pre-filter for multi-gate parity cones (includes complementary-data
      // MUX2/MUXI2 parity absorption + shared FO<=4 intermediate parity chains!): admit
      // `is_parity_root` if `inst` is a parity/comp-MUX gate and at least one logical fanin is
      // driven by a FO<=4 parity/comp-MUX gate.
      bool is_parity_root = false;
      if (!is_hfn_rep && opts.enable_parity_tree_dp &&
          (ci->num_inputs == 2u || ci->num_inputs == 3u)) {
        bool root_is_xn = false;
        ieco::NetId root_on = ieco::kInvalidId;
        std::vector<ieco::NetId> root_ins;
        if (classifyParityOrCompMuxGate(design, timing, candidates, inst, root_is_xn, root_on,
                                        root_ins, &wave_prot_cache)) {
          for (ieco::NetId in_n : root_ins) {
            const ieco::PinId drv = design.netDriverPin(in_n);
            if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) {
              continue;
            }
            uint32_t in_fo = 0u;
            for (ieco::PinId np : design.netPins(in_n)) {
              if (design.isPinAlive(np) && np != drv) {
                if (++in_fo > 4u) break;
              }
            }
            if (in_fo == 0u || in_fo > 4u) continue;
            const ieco::InstId di = design.pinInst(drv);
            if (di == ieco::kInvalidId || !design.isInstAlive(di)) continue;
            bool d_xn = false;
            ieco::NetId d_on = ieco::kInvalidId;
            std::vector<ieco::NetId> d_ins;
            if (classifyParityOrCompMuxGate(design, timing, candidates, di, d_xn, d_on, d_ins,
                                            &wave_prot_cache)) {
              is_parity_root = true;
              break;
            }
          }
        }
      }
      Mux4PinRoles mux4_roles;
      const bool is_mux4 = !is_hfn_rep && opts.enable_mux4_decomp && !mux_inv_cat.muxes.empty() &&
                           ci->num_inputs == 6u && detectMux4Pins(*ci, mux4_roles);
      const uint32_t stack = timing.cmosSeriesStackDepth(mid);
      const bool is_hs = !is_hfn_rep && !ci->is_buffer && !ci->is_inverter &&
                         ci->num_inputs >= 3u && !is_xor3 && !is_xnor3 && !is_mux4 &&
                         (stack >= 3u || ci->num_inputs >= 4u);
      // Pure-Liberty drive-capped family check: k>=3 gate whose fastest-VT family lacks strong
      // higher-drive variants -> prioritize decomposing these first.
      bool is_drive_capped = false;
      if (is_hs) {
        double max_fam_area = ci->area_dbu2;
        uint32_t stronger_same_vt = 0u;
        for (ieco::MasterId em : candidates.equivMasters(mid)) {
          const auto* eci = candidates.info(em);
          if (!eci || eci->vt_rank != ci->vt_rank || design.isDontUseMaster(em)) continue;
          if (eci->area_dbu2 > max_fam_area) max_fam_area = eci->area_dbu2;
          if (eci->area_dbu2 > ci->area_dbu2 * 1.15) ++stronger_same_vt;
        }
        is_drive_capped = (stronger_same_vt <= 1u);
      }

      // Cheap pre-filter for Path B (kClone / kIsolateReceivers): require fanout >= 2 AND actual
      // slack skew OR spatial spread so compact co-critical FO>=2 gates never crowd targets!
      if (!have_fanout) {
        for (ieco::PinId np : out_net_pins) {
          if (design.isPinAlive(np) && np != out_pin) ++fanout;
        }
      }
      float min_ls = std::numeric_limits<float>::infinity();
      float max_ls = -std::numeric_limits<float>::infinity();
      int32_t s_minx = iloc.x, s_maxx = iloc.x, s_miny = iloc.y, s_maxy = iloc.y;
      const bool eligible_clone_iso_fo = (fanout >= 2u && fanout <= kMaxCloneIsoFanout);
      if (eligible_clone_iso_fo &&
          (opts.enable_fanout_cloning || opts.enable_receiver_isolation)) {
        for (ieco::PinId np : out_net_pins) {
          if (!design.isPinAlive(np) || np == out_pin) continue;
          const float rslk = timing.pinWorstSlack(np, ieco::CornerMode::kLate);
          const float slk =
              (std::isfinite(rslk) && std::abs(rslk) < 1e-3f) ? rslk : 1e-6f;
          min_ls = std::min(min_ls, slk);
          max_ls = std::max(max_ls, slk);
          const auto lpt = design.pinLocation(np);
          s_minx = std::min(s_minx, lpt.x);
          s_maxx = std::max(s_maxx, lpt.x);
          s_miny = std::min(s_miny, lpt.y);
          s_maxy = std::max(s_maxy, lpt.y);
        }
      }
      const int64_t net_span_dbu =
          static_cast<int64_t>(s_maxx - s_minx) + static_cast<int64_t>(s_maxy - s_miny);
      const bool b_skew_ok =
          eligible_clone_iso_fo && ((max_ls - min_ls) >= static_cast<float>(0.65 * d_fo4));
      const bool b_spatial_ok =
          eligible_clone_iso_fo &&
          (net_span_dbu >= static_cast<int64_t>(8) * static_cast<int64_t>(scale.row_h_dbu));
      const bool is_clone =
          (opts.enable_fanout_cloning && (b_skew_ok || b_spatial_ok)) ||
          (opts.enable_receiver_isolation && (b_skew_ok || b_spatial_ok));
      if (!is_hs && !is_xor3 && !is_xnor3 && !is_xor2 && !is_xnor2 && !is_parity_root &&
          !is_mux4 && !is_clone) {
        continue;
      }

      // Build current electrical/placement state key and check worklist cache in O(1).
      if (!have_min_in_slk) {
        for (ieco::PinId ip : design.instPins(inst)) {
          if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
          const float isl = timing.pinWorstSlack(ip, ieco::CornerMode::kLate);
          if (std::isfinite(isl) && std::abs(isl) < 1e-3f) min_in_slk = std::min(min_in_slk, isl);
        }
        min_in_slk_q =
            std::isfinite(min_in_slk)
                ? static_cast<int32_t>(std::llround(static_cast<double>(min_in_slk) / 2e-12))
                : 0;
      }
      if (!have_raw_cap) {
        raw_cap = timing.netTotalCap(out_net, ieco::CornerMode::kLate);
        out_cap_q =
            std::isfinite(raw_cap) && raw_cap > 0.0f
                ? static_cast<uint32_t>(std::llround(static_cast<double>(raw_cap) / 2.5e-16))
                : 0u;
      }
      if (!have_pre_dens) {
        pre_dens = abacus->localDensityAt(iloc.x, iloc.y, dens_half_w, 3);
        if (pre_dens > dens_cap) continue;
        dens_q = static_cast<uint32_t>(std::clamp(std::llround(pre_dens * 100.0), 0LL, 100LL));
      }
      TargetStateKey cur_key;
      cur_key.master = mid;
      cur_key.loc_x = iloc.x;
      cur_key.loc_y = iloc.y;
      cur_key.fanout = fanout;
      cur_key.out_cap_q = out_cap_q;
      cur_key.out_slack_q = out_slack_q;
      cur_key.min_in_slk_q = min_in_slk_q;
      cur_key.dens_q = dens_q;

      uint8_t rej_mask = 0u;
      if (wc_it != worklist_cache.end() && wc_it->second.key == cur_key) {
        if (wc_it->second.exhausted_or_infeasible) continue;
        rej_mask = wc_it->second.rejected_op_mask;
      }

      targets.push_back({inst, out_pin, out_net, std::move(out_term), is_xor3, is_xnor3, is_xor2,
                         is_xnor2, is_parity_root, is_mux4, std::move(mux4_roles), is_hs,
                         is_drive_capped, is_clone, is_hfn_rep, stack, fanout, oslk, pre_dens,
                         cur_key, rej_mask});
    }
    if (targets.empty()) break;

    std::sort(targets.begin(), targets.end(), [](const RawTarget& a, const RawTarget& b) {
      const double raw_sa = (-a.out_slack_s * 1e12) + 8.0 * static_cast<double>(a.stack) +
                            (a.is_drive_capped ? 20.0 : 0.0) +
                            ((a.is_xor3 || a.is_xnor3) ? 16.0 : 0.0) +
                            (a.is_mux4 ? 24.0 : 0.0) +
                            ((a.is_clone_cand && a.fanout >= 4u)
                                 ? std::min(24.0, 3.0 * static_cast<double>(a.fanout))
                                 : 0.0);
      const double raw_sb = (-b.out_slack_s * 1e12) + 8.0 * static_cast<double>(b.stack) +
                            (b.is_drive_capped ? 20.0 : 0.0) +
                            ((b.is_xor3 || b.is_xnor3) ? 16.0 : 0.0) +
                            (b.is_mux4 ? 24.0 : 0.0) +
                            ((b.is_clone_cand && b.fanout >= 4u)
                                 ? std::min(24.0, 3.0 * static_cast<double>(b.fanout))
                                 : 0.0);
      const double sa = std::isfinite(raw_sa) ? raw_sa : -1e30;
      const double sb = std::isfinite(raw_sb) ? raw_sb : -1e30;
      if (sa != sb) return sa > sb;
      return a.inst < b.inst;
    });

    std::vector<BatchCand> mapped_cands;
    mapped_cands.reserve(eff_max_gates_per_wave * 3u);
    const size_t mapped_pool_cap =
        std::max<size_t>(eff_max_gates_per_wave * 3u, 6u);

    for (size_t ti = 0; ti < targets.size(); ++ti) {
      if (wallExceeded()) break;
      if (mapped_cands.size() >= mapped_pool_cap) break;
      const auto& t = targets[ti];
      ++res.candidates_scanned;
      const uint8_t rej_mask = t.rej_op_mask;
      const double pre_dens = t.pre_dens;
      const auto iloc = design.instLocation(t.inst);

      std::vector<ieco::NetId> in_nets;
      ieco::PinId crit_in_pin = ieco::kInvalidId;
      std::string crit_in_term;
      float worst_in_slk = std::numeric_limits<float>::infinity();
      float latest_in_arr = -std::numeric_limits<float>::infinity();
      bool pins_ok = true;
      for (ieco::PinId p : design.instPins(t.inst)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        const ieco::NetId n = design.pinNet(p);
        if (timing.isClockPin(p) || wave_prot_cache.isProtected(design, timing, n)) {
          pins_ok = false;
          break;
        }
        in_nets.push_back(n);
        const float slk = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
        const float ar = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float af = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        const float arr =
            std::max(std::isfinite(ar) ? ar : -1e30f, std::isfinite(af) ? af : -1e30f);
        if (crit_in_pin == ieco::kInvalidId ||
            (std::isfinite(slk) && slk < worst_in_slk - 1e-12f) ||
            (std::isfinite(slk) && std::abs(slk - worst_in_slk) <= 1e-12f && arr > latest_in_arr)) {
          crit_in_pin = p;
          crit_in_term = std::string(design.pinTermName(p));
          if (std::isfinite(slk)) worst_in_slk = slk;
          latest_in_arr = arr;
        }
      }
      if (!pins_ok || crit_in_pin == ieco::kInvalidId || in_nets.empty()) continue;

      const float ext_out_cap = std::max(static_cast<float>(scale.c_typ),
                                         timing.netTotalCap(t.out_net, ieco::CornerMode::kLate));
      double cur_pred_arr = 0.0;
      if (!predictSingleGateWorstArrival(design, timing, scale, t.inst, t.out_term, ext_out_cap,
                                         cur_pred_arr)) {
        continue;
      }
      double ref_pred_arr = cur_pred_arr;
      if (opts.symmetric_best_drive_ref) {
        double best_orig_arr = cur_pred_arr;
        if (predictBestDriveOriginalArrival(design, timing, scale, candidates, t.inst, t.out_term,
                                            ext_out_cap, best_orig_arr)) {
          ref_pred_arr = best_orig_arr;
        }
      }
      // Common feasible incumbent arrival used uniformly across ALL operators (structural, parity,
      // receiver isolation, and cloning) so alternatives compete on one consistent baseline!
      const double incumbent_arr = ref_pred_arr;

      std::vector<ieco::PointDbu> ext_sink_locs;
      {
        const auto net_pins = design.netPins(t.out_net);
        const size_t stride =
            (net_pins.size() > kMaxCloneIsoFanout + 1u)
                ? std::max<size_t>(1u, net_pins.size() / kMaxCloneIsoFanout)
                : 1u;
        ext_sink_locs.reserve(std::min<size_t>(net_pins.size(), kMaxCloneIsoFanout + 1u));
        for (size_t idx = 0u; idx < net_pins.size(); idx += stride) {
          const ieco::PinId p = net_pins[idx];
          if (design.isPinAlive(p) && p != t.out_pin) ext_sink_locs.push_back(design.pinLocation(p));
        }
      }
      ieco::PointDbu raw_anchor = iloc;
      if (!ext_sink_locs.empty()) {
        const auto med_sink = componentMedian(ext_sink_locs);
        const int32_t max_shift = std::max<int32_t>(1, 3 * scale.row_h_dbu);
        raw_anchor.x = iloc.x + std::clamp(static_cast<int32_t>((med_sink.x - iloc.x) / 4),
                                           -max_shift, max_shift);
        raw_anchor.y = iloc.y + std::clamp(static_cast<int32_t>((med_sink.y - iloc.y) / 4),
                                           -max_shift, max_shift);
      }
      const ieco::PointDbu target_out_loc =
          proj.project(raw_anchor, scale.row_h_dbu, scale.row_h_dbu);

      // Precompute original gate input-pin capacitances so NLDM mapping prices upstream
      // R_drv_prev * Delta_C_in directly while selecting X0P5..X16 drives.
      std::unordered_map<ieco::NetId, float> orig_pi_cap;
      {
        const ieco::MasterId omid = design.instMaster(t.inst);
        for (ieco::PinId p : design.instPins(t.inst)) {
          if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
          const ieco::NetId pn = design.pinNet(p);
          const std::string tn(design.pinTermName(p));
          const float cr =
              timing.masterPinCap(omid, tn, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
          const float cf =
              timing.masterPinCap(omid, tn, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
          orig_pi_cap[pn] += std::max({0.0f, cr, cf});
        }
      }

      // Live congestion-aware 3D CapTable unit wire cap at `iloc` when CapTable3DModel
      // is loaded on ParasiticEstimator (falls back smoothly to scalar `cw_f_um`).
      double local_cw_f_um = cw_f_um;
      if (const auto* ctm = eval.parasitics().capTableModel();
          ctm && ctm->isLoaded() && ctm->numBoundLayers() > 0u) {
        const int32_t nl = static_cast<int32_t>(ctm->numBoundLayers());
        const int32_t l_lo = std::min(1, nl - 1);
        const int32_t l_hi = std::min(2, nl - 1);
        const double c_lo = ctm->capPerMicronAtCoordFf(l_lo, iloc.x, iloc.y, false);
        const double c_hi = ctm->capPerMicronAtCoordFf(l_hi, iloc.x, iloc.y, false);
        const double c_avg_ff = 0.5 * (c_lo + c_hi);
        if (std::isfinite(c_avg_ff) && c_avg_ff > 1e-4) {
          local_cw_f_um = c_avg_ff * 1e-15;
        }
      }

      // -----------------------------------------------------------------------
      // Path A: Structural decomposition (Multi-Gate Parity Tree DP, XOR3, High-Stack, XOR2, MUX4)
      // -----------------------------------------------------------------------
      ieco::MappedCone cand_mapped;
      double cand_pred_arr = std::numeric_limits<double>::infinity();
      double cand_area_dbu2 = 0.0;
      BatchOpKind cand_kind = BatchOpKind::kHighStack;
      std::vector<ieco::InstId> parity_replaced_insts;
      std::vector<ieco::NetId> parity_touched_nets;
      bool map_ok = false;

      // Arrival-Aware Multi-Input Parity Tree Grouping DP
      // (`XOR2/XNOR2/XOR3/XNOR3` + complementary-data `MUX2/MUXI2` + shared `FO<=4` intermediates)!
      // Extracts a parity cone y = p0 ^ x_1 ^ ... ^ x_n (3 <= n <= 7) rooted at a critical parity
      // or complementary-MUX gate, keeping shared FO>=2 intermediates alive for external consumers
      // while deleting only unshared FO==1 internal gates, and solves exact subset-DP with NLDM!
      if (t.is_parity_root && !(rej_mask & opMaskBit(BatchOpKind::kParityTree)) &&
          (!xor2_cat.xor2.empty() || !xor2_cat.xnor2.empty())) {
        std::vector<ieco::InstId> p_insts;
        std::vector<ieco::InstId> p_cone_insts;
        std::unordered_set<ieco::InstId> p_cone_set;
        std::unordered_set<ieco::InstId> p_repl_set;
        std::unordered_set<ieco::InstId> p_in_stack;
        uint32_t p_visited_cnt = 0u;
        std::unordered_map<ieco::NetId, int> leaf_parity;
        std::vector<ieco::NetId> leaf_order;
        std::vector<ieco::NetId> internal_nets;
        bool root_inv = false;
        std::function<bool(ieco::InstId, uint32_t, bool)> extractParityCone =
            [&](ieco::InstId g, uint32_t depth, bool can_delete) -> bool {
              if (depth > 6u || p_visited_cnt >= 8u || p_in_stack.count(g)) return false;
              bool gxnor = false;
              ieco::NetId gon = ieco::kInvalidId;
              std::vector<ieco::NetId> gins;
              if (!classifyParityOrCompMuxGate(design, timing, candidates, g, gxnor, gon, gins,
                                               &wave_prot_cache)) {
                return false;
              }
              p_in_stack.insert(g);
              ++p_visited_cnt;
              if (p_cone_set.insert(g).second) p_cone_insts.push_back(g);
              if (can_delete && p_repl_set.insert(g).second) p_insts.push_back(g);
              if (gxnor) root_inv = !root_inv;
              for (ieco::NetId in_n : gins) {
                bool expanded = false;
                const ieco::PinId drv = design.netDriverPin(in_n);
                if (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv)) {
                  uint32_t fo = 0u;
                  for (ieco::PinId np : design.netPins(in_n)) {
                    if (design.isPinAlive(np) && np != drv) {
                      if (++fo > 4u) break;
                    }
                  }
                  const ieco::InstId di = design.pinInst(drv);
                  const bool di_committed =
                      (worklist_cache.count(di) && worklist_cache[di].committed);
                  if (fo >= 1u && fo <= 4u && di != ieco::kInvalidId && !p_in_stack.count(di) &&
                      !di_committed && p_visited_cnt < 8u) {
                    const bool child_del = can_delete && (fo == 1u);
                    if (extractParityCone(di, depth + 1u, child_del)) {
                      if (child_del) internal_nets.push_back(in_n);
                      expanded = true;
                    }
                  }
                }
                if (!expanded) {
                  if (!leaf_parity.count(in_n)) leaf_order.push_back(in_n);
                  leaf_parity[in_n] ^= 1;
                }
              }
              p_in_stack.erase(g);
              return true;
            };
        (void)extractParityCone(t.inst, 0u, /*can_delete=*/true);
        std::vector<ieco::NetId> p_leaves;
        for (ieco::NetId ln : leaf_order) {
          if (leaf_parity[ln] & 1) p_leaves.push_back(ln);
        }
        const size_t n_pl = p_leaves.size();
        if (p_visited_cnt >= 2u && !p_insts.empty() && n_pl >= 3u && n_pl <= 7u) {
          // Compute original boundary input capacitances across ALL replaced parity gates.
          std::unordered_map<ieco::NetId, float> p_orig_pi_cap;
          double p_old_area_dbu2 = 0.0;
          for (ieco::InstId pi : p_insts) {
            const ieco::MasterId pmid = design.instMaster(pi);
            p_old_area_dbu2 += static_cast<double>(design.masterSize(pmid).area());
            for (ieco::PinId pin : design.instPins(pi)) {
              if (!design.isPinAlive(pin) || design.pinDir(pin) != ieco::PinDir::kInput) continue;
              const ieco::NetId pn = design.pinNet(pin);
              if (!leaf_parity.count(pn)) continue;
              const std::string tn(design.pinTermName(pin));
              const float cr =
                  timing.masterPinCap(pmid, tn, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
              const float cf =
                  timing.masterPinCap(pmid, tn, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
              p_orig_pi_cap[pn] += std::max({0.0f, cr, cf});
            }
          }
          struct PLeafInfo {
            ieco::NetId net = ieco::kInvalidId;
            double arr = 0.0;
            double slew = 20e-12;
            ieco::PointDbu loc{0, 0};
            double drv_r = 0.0;
            double orig_cap = 0.0;
          };
          std::vector<PLeafInfo> pl_info(n_pl);
          const double def_sw = std::max(5e-12, static_cast<double>(scale.slew_typ));
          for (size_t i = 0; i < n_pl; ++i) {
            pl_info[i].net = p_leaves[i];
            pl_info[i].loc = netDriverLocation(design, p_leaves[i]);
            pl_info[i].orig_cap = static_cast<double>(p_orig_pi_cap[p_leaves[i]]);
            const ieco::PinId drv = design.netDriverPin(p_leaves[i]);
            if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
              const float ar = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
              const float af = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
              const float sr = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
              const float sf = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
              pl_info[i].arr =
                  std::max(std::isfinite(ar) ? static_cast<double>(ar) : 0.0,
                           std::isfinite(af) ? static_cast<double>(af) : 0.0);
              pl_info[i].slew = std::max(
                  def_sw, std::max(std::isfinite(sr) ? static_cast<double>(sr) : def_sw,
                                   std::isfinite(sf) ? static_cast<double>(sf) : def_sw));
              if (!design.pinIsIoPort(drv)) {
                const ieco::InstId di = design.pinInst(drv);
                if (di != ieco::kInvalidId && design.isInstAlive(di)) {
                  const float dr =
                      timing.masterDriveResistance(design.instMaster(di), ieco::CornerMode::kLate);
                  if (std::isfinite(dr) && dr > 0.0f && dr < 1e7f) pl_info[i].drv_r = dr;
                }
              }
            }
          }

          // Exact subset DP over masks [1 .. (1<<n_pl)-1], polarity pol in {0=even, 1=odd}.
          const uint32_t full_mask = (1u << n_pl) - 1u;
          struct PState {
            bool valid = false;
            bool is_leaf = false;
            uint8_t arity = 0;  // 2 or 3
            uint32_t sub0 = 0, sub1 = 0, sub2 = 0;
            uint8_t pol0 = 0, pol1 = 0, pol2 = 0;
            ieco::MasterId master = ieco::kInvalidId;
            std::string out_term;
            std::array<std::string, 3> in_terms;
            double arr = std::numeric_limits<double>::infinity();
            double slew = 20e-12;
            double area_dbu2 = 0.0;
            double obj = std::numeric_limits<double>::infinity();
            ieco::PointDbu loc{0, 0};
          };
          std::vector<std::array<PState, 2>> dp(full_mask + 1u);
          for (size_t i = 0; i < n_pl; ++i) {
            auto& st = dp[1u << i][0];
            st.valid = true;
            st.is_leaf = true;
            st.arr = pl_info[i].arr;
            st.slew = pl_info[i].slew;
            st.area_dbu2 = 0.0;
            st.obj = st.arr;
            st.loc = pl_info[i].loc;
          }
          const float mid_load = std::max(static_cast<float>(scale.c_typ) * 2.5f, 3e-15f);
          auto evalGate2 = [&](const Xor2DrivePat& pat, const PState& a, const PState& b,
                               uint32_t ma, uint32_t mb, float load_f, double& out_a,
                               double& out_s) -> bool {
            if (std::isfinite(pat.max_cap_f) && pat.max_cap_f > 0.0f &&
                load_f > pat.max_cap_f * 0.92f) {
              return false;
            }
            double aa = a.arr, ab = b.arr;
            if (a.is_leaf) {
              const uint32_t idx = static_cast<uint32_t>(__builtin_ctz(ma));
              const double dc = static_cast<double>(pat.pin_cap0) - pl_info[idx].orig_cap;
              if (dc > 0.0) aa += pl_info[idx].drv_r * dc * 1.15;
            }
            if (b.is_leaf) {
              const uint32_t idx = static_cast<uint32_t>(__builtin_ctz(mb));
              const double dc = static_cast<double>(pat.pin_cap1) - pl_info[idx].orig_cap;
              if (dc > 0.0) ab += pl_info[idx].drv_r * dc * 1.15;
            }
            const auto r0 = timing.predictCellArc(pat.master, pat.in0, pat.out_term, load_f,
                                                  static_cast<float>(a.slew),
                                                  ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const auto f0 = timing.predictCellArc(pat.master, pat.in0, pat.out_term, load_f,
                                                  static_cast<float>(a.slew),
                                                  ieco::CornerMode::kLate, ieco::RiseFall::kFall);
            const auto r1 = timing.predictCellArc(pat.master, pat.in1, pat.out_term, load_f,
                                                  static_cast<float>(b.slew),
                                                  ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const auto f1 = timing.predictCellArc(pat.master, pat.in1, pat.out_term, load_f,
                                                  static_cast<float>(b.slew),
                                                  ieco::CornerMode::kLate, ieco::RiseFall::kFall);
            if (!r0.valid || !f0.valid || !r1.valid || !f1.valid) return false;
            const double d0 = std::max(static_cast<double>(r0.delay_s), static_cast<double>(f0.delay_s));
            const double d1 = std::max(static_cast<double>(r1.delay_s), static_cast<double>(f1.delay_s));
            out_a = std::max(aa + d0, ab + d1);
            out_s = std::max({static_cast<double>(r0.slew_s), static_cast<double>(f0.slew_s),
                              static_cast<double>(r1.slew_s), static_cast<double>(f1.slew_s)});
            return std::isfinite(out_a) && std::isfinite(out_s);
          };
          auto evalGate3 = [&](const Xor3DrivePat& pat, const PState& a, const PState& b,
                               const PState& c, uint32_t ma, uint32_t mb, uint32_t mc,
                               float load_f, double& out_a, double& out_s) -> bool {
            if (std::isfinite(pat.max_cap_f) && pat.max_cap_f > 0.0f &&
                load_f > pat.max_cap_f * 0.92f) {
              return false;
            }
            const std::array<const PState*, 3> st = {&a, &b, &c};
            const std::array<uint32_t, 3> ms = {ma, mb, mc};
            out_a = -std::numeric_limits<double>::infinity();
            out_s = def_sw;
            for (size_t k = 0; k < 3u; ++k) {
              double ak = st[k]->arr;
              if (st[k]->is_leaf) {
                const uint32_t idx = static_cast<uint32_t>(__builtin_ctz(ms[k]));
                const double dc = static_cast<double>(pat.pin_caps[k]) - pl_info[idx].orig_cap;
                if (dc > 0.0) ak += pl_info[idx].drv_r * dc * 1.15;
              }
              const auto rk = timing.predictCellArc(pat.master, pat.in_terms[k], pat.out_term,
                                                    load_f, static_cast<float>(st[k]->slew),
                                                    ieco::CornerMode::kLate, ieco::RiseFall::kRise);
              const auto fk = timing.predictCellArc(pat.master, pat.in_terms[k], pat.out_term,
                                                    load_f, static_cast<float>(st[k]->slew),
                                                    ieco::CornerMode::kLate, ieco::RiseFall::kFall);
              if (!rk.valid || !fk.valid) return false;
              const double dk =
                  std::max(static_cast<double>(rk.delay_s), static_cast<double>(fk.delay_s));
              out_a = std::max(out_a, ak + dk);
              out_s = std::max({out_s, static_cast<double>(rk.slew_s), static_cast<double>(fk.slew_s)});
            }
            return std::isfinite(out_a) && std::isfinite(out_s);
          };

          for (uint32_t mask = 1u; mask <= full_mask; ++mask) {
            const int pc = __builtin_popcount(mask);
            if (pc <= 1) continue;
            const float load_f = (mask == full_mask) ? ext_out_cap : mid_load;
            // 2-way merges (XOR2 / XNOR2)
            for (uint32_t sub = (mask - 1u) & mask; sub > 0u; sub = (sub - 1u) & mask) {
              const uint32_t rem = mask ^ sub;
              if (sub > rem) continue;  // symmetry break (evaluated both orders via pin swap)
              for (uint8_t p0 = 0; p0 < 2u; ++p0) {
                if (!dp[sub][p0].valid) continue;
                for (uint8_t p1 = 0; p1 < 2u; ++p1) {
                  if (!dp[rem][p1].valid) continue;
                  const uint8_t base_pol = static_cast<uint8_t>(p0 ^ p1);
                  for (int is_xnor_g = 0; is_xnor_g < 2; ++is_xnor_g) {
                    const auto& pats = is_xnor_g ? xor2_cat.xnor2 : xor2_cat.xor2;
                    const uint8_t dst_pol = static_cast<uint8_t>(base_pol ^ is_xnor_g);
                    for (const auto& pat : pats) {
                      for (int swp = 0; swp < 2; ++swp) {
                        const uint32_t m_a = swp ? rem : sub;
                        const uint32_t m_b = swp ? sub : rem;
                        const uint8_t pa = swp ? p1 : p0;
                        const uint8_t pb = swp ? p0 : p1;
                        double oa = 0.0, os = 0.0;
                        if (!evalGate2(pat, dp[m_a][pa], dp[m_b][pb], m_a, m_b, load_f, oa, os)) {
                          continue;
                        }
                        const double tot_a = dp[m_a][pa].area_dbu2 + dp[m_b][pb].area_dbu2 + pat.area_dbu2;
                        const double obj = oa + area_price_s_per_dbu2 * tot_a;
                        if (obj < dp[mask][dst_pol].obj - 1e-15) {
                          auto& d = dp[mask][dst_pol];
                          d.valid = true;
                          d.is_leaf = false;
                          d.arity = 2;
                          d.sub0 = m_a; d.sub1 = m_b; d.sub2 = 0;
                          d.pol0 = pa; d.pol1 = pb; d.pol2 = 0;
                          d.master = pat.master;
                          d.out_term = pat.out_term;
                          d.in_terms = {pat.in0, pat.in1, ""};
                          d.arr = oa;
                          d.slew = os;
                          d.area_dbu2 = tot_a;
                          d.obj = obj;
                          d.loc = (mask == full_mask)
                                      ? target_out_loc
                                      : ieco::PointDbu{(dp[m_a][pa].loc.x + dp[m_b][pb].loc.x) / 2,
                                                       (dp[m_a][pa].loc.y + dp[m_b][pb].loc.y) / 2};
                        }
                      }
                    }
                  }
                }
              }
            }
            // 3-way merges (XOR3 / XNOR3) for 3-leaf or early 3-way subtrees!
            if (pc >= 3 && (!xor3_pats.empty() || !xnor3_pats.empty())) {
              const uint32_t lsb = mask & (~mask + 1u);
              const uint32_t rest = mask ^ lsb;
              for (uint32_t s1_ext = rest; ; s1_ext = (s1_ext - 1u) & rest) {
                const uint32_t s1 = lsb | (rest ^ s1_ext);
                if (s1_ext != 0u) {
                  for (uint32_t s2 = (s1_ext - 1u) & s1_ext; s2 > 0u; s2 = (s2 - 1u) & s1_ext) {
                    const uint32_t s3 = s1_ext ^ s2;
                    if (s2 > s3) continue;
                    if (!dp[s1][0].valid || !dp[s2][0].valid || !dp[s3][0].valid) continue;
                    // Try all 3 rotations of `ms` so the latest input lands on the fastest
                    // Liberty pin of XOR3/XNOR3 regardless of alphabetical pin ordering!
                    std::array<uint32_t, 3> ms_base = {s1, s2, s3};
                    std::sort(ms_base.begin(), ms_base.end(), [&](uint32_t a, uint32_t b) {
                      return dp[a][0].arr < dp[b][0].arr;
                    });
                    static constexpr std::array<std::array<int, 3>, 3> kPinRots = {
                        {{{0, 1, 2}}, {{1, 2, 0}}, {{2, 0, 1}}}};
                    for (int is_xn3 = 0; is_xn3 < 2; ++is_xn3) {
                      const auto& pats3 = is_xn3 ? xnor3_pats : xor3_pats;
                      const uint8_t dst_pol = static_cast<uint8_t>(is_xn3);
                      for (const auto& pat : pats3) {
                        for (const auto& rot : kPinRots) {
                          const uint32_t m0 = ms_base[rot[0]];
                          const uint32_t m1 = ms_base[rot[1]];
                          const uint32_t m2 = ms_base[rot[2]];
                          double oa = 0.0, os = 0.0;
                          if (!evalGate3(pat, dp[m0][0], dp[m1][0], dp[m2][0], m0, m1, m2, load_f,
                                         oa, os)) {
                            continue;
                          }
                          const double tot_a =
                              dp[m0][0].area_dbu2 + dp[m1][0].area_dbu2 + dp[m2][0].area_dbu2 +
                              pat.area_dbu2;
                          const double obj = oa + area_price_s_per_dbu2 * tot_a;
                          if (obj < dp[mask][dst_pol].obj - 1e-15) {
                            auto& d = dp[mask][dst_pol];
                            d.valid = true;
                            d.is_leaf = false;
                            d.arity = 3;
                            d.sub0 = m0; d.sub1 = m1; d.sub2 = m2;
                            d.pol0 = 0; d.pol1 = 0; d.pol2 = 0;
                            d.master = pat.master;
                            d.out_term = pat.out_term;
                            d.in_terms = pat.in_terms;
                            d.arr = oa;
                            d.slew = os;
                            d.area_dbu2 = tot_a;
                            d.obj = obj;
                            d.loc = (mask == full_mask)
                                        ? target_out_loc
                                        : ieco::PointDbu{
                                              (dp[m0][0].loc.x + dp[m1][0].loc.x +
                                               dp[m2][0].loc.x) /
                                                  3,
                                              (dp[m0][0].loc.y + dp[m1][0].loc.y +
                                               dp[m2][0].loc.y) /
                                                  3};
                          }
                        }
                      }
                    }
                  }
                }
                if (s1_ext == 0u) break;
              }
            }
          }

          const uint8_t want_pol = root_inv ? 1u : 0u;
          const auto& best_root = dp[full_mask][want_pol];
          if (best_root.valid && !best_root.is_leaf &&
              best_root.arr < incumbent_arr - min_pred_gain_s) {
            // Materialize MappedCone directly from optimal subset-DP solution!
            ieco::MappedCone pmc;
            pmc.name_prefix = "bls_pt_" + std::to_string(++cand_seq);
            pmc.input_nets = p_leaves;
            pmc.output_nets = {t.out_net};
            std::function<uint32_t(uint32_t, uint8_t)> emitDp = [&](uint32_t m, uint8_t p) -> uint32_t {
              const auto& st = dp[m][p];
              if (st.is_leaf) {
                return static_cast<uint32_t>(__builtin_ctz(m));
              }
              std::vector<uint32_t> csigs;
              csigs.push_back(emitDp(st.sub0, st.pol0));
              csigs.push_back(emitDp(st.sub1, st.pol1));
              if (st.arity == 3u) csigs.push_back(emitDp(st.sub2, st.pol2));
              ieco::MappedConeNode nd;
              nd.master = st.master;
              nd.name_hint = pmc.name_prefix + "_g" + std::to_string(pmc.nodes.size());
              nd.output_port_name = st.out_term;
              const auto sz = design.masterSize(st.master);
              nd.location = proj.project(st.loc, sz.w, sz.h);
              for (uint8_t k = 0; k < st.arity; ++k) {
                nd.input_connections.emplace_back(st.in_terms[k], csigs[k]);
              }
              const uint32_t sig = static_cast<uint32_t>(n_pl + pmc.nodes.size());
              pmc.nodes.push_back(std::move(nd));
              return sig;
            };
            const uint32_t rsig = emitDp(full_mask, want_pol);
            pmc.output_driver_signals = {rsig};

            // Independent live-subcircuit exhaustive 2^k CEC check:
            // Simulate BOTH the real live extracted subcircuit (all visited parity/comp-MUX
            // gates + any complementary-MUX inverter) via Liberty truth tables AND `pmc` over
            // ALL boundary leaf nets in `leaf_order`! Rejects any dropped boundary input,
            // polarity mismatch, or comp-MUX inversion error with 100% mathematical certainty.
            bool p_cec_ok = (leaf_order.size() <= 8u && !p_cone_insts.empty());
            std::vector<ieco::InstId> sim_insts = p_cone_insts;
            std::unordered_set<ieco::InstId> sim_set = p_cone_set;
            std::unordered_set<ieco::NetId> sim_leaf_set(leaf_order.begin(), leaf_order.end());
            std::unordered_map<ieco::NetId, ieco::InstId> sim_net_drv;
            if (p_cec_ok) {
              // Include any 1-input inverter feeding a complementary-data MUX gate inside the cone.
              std::unordered_set<ieco::NetId> cone_out_nets;
              for (ieco::InstId gi : sim_insts) {
                for (ieco::PinId p : design.instPins(gi)) {
                  if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
                    cone_out_nets.insert(design.pinNet(p));
                  }
                }
              }
              const size_t base_sim_cnt = sim_insts.size();
              for (size_t idx_g = 0; idx_g < base_sim_cnt; ++idx_g) {
                for (ieco::PinId p : design.instPins(sim_insts[idx_g])) {
                  if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
                  const ieco::NetId in_n = design.pinNet(p);
                  if (sim_leaf_set.count(in_n) || cone_out_nets.count(in_n)) continue;
                  const ieco::PinId drv = design.netDriverPin(in_n);
                  if (drv == ieco::kInvalidId || !design.isPinAlive(drv) ||
                      design.pinIsIoPort(drv)) {
                    continue;
                  }
                  const ieco::InstId inv_i = design.pinInst(drv);
                  if (inv_i == ieco::kInvalidId || !design.isInstAlive(inv_i) ||
                      sim_set.count(inv_i)) {
                    continue;
                  }
                  const auto* ici = candidates.info(design.instMaster(inv_i));
                  if (ici && ici->has_truth_table && ici->num_inputs == 1u &&
                      (ici->truth_table & 0x3u) == 0x1u) {
                    sim_set.insert(inv_i);
                    sim_insts.push_back(inv_i);
                    cone_out_nets.insert(in_n);
                  }
                }
              }
              for (ieco::InstId gi : sim_insts) {
                if (!design.isInstAlive(gi)) {
                  p_cec_ok = false;
                  break;
                }
                const auto* gci = candidates.info(design.instMaster(gi));
                if (!gci || !gci->has_truth_table) {
                  p_cec_ok = false;
                  break;
                }
                ieco::NetId on = ieco::kInvalidId;
                for (ieco::PinId p : design.instPins(gi)) {
                  if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
                    on = design.pinNet(p);
                    break;
                  }
                }
                if (on == ieco::kInvalidId || !sim_net_drv.emplace(on, gi).second) {
                  p_cec_ok = false;
                  break;
                }
              }
            }
            std::vector<ieco::InstId> topo_sim;
            if (p_cec_ok) {
              std::unordered_map<ieco::InstId, uint32_t> indeg;
              std::unordered_map<ieco::InstId, std::vector<ieco::InstId>> adj;
              for (ieco::InstId gi : sim_insts) indeg[gi] = 0u;
              for (ieco::InstId gi : sim_insts) {
                for (ieco::PinId p : design.instPins(gi)) {
                  if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
                  const ieco::NetId in_n = design.pinNet(p);
                  auto dit = sim_net_drv.find(in_n);
                  if (dit != sim_net_drv.end()) {
                    adj[dit->second].push_back(gi);
                    ++indeg[gi];
                  } else if (!sim_leaf_set.count(in_n)) {
                    // Missing boundary leaf (e.g. truncated parity branch): strictly reject!
                    p_cec_ok = false;
                    break;
                  }
                }
                if (!p_cec_ok) break;
              }
              if (p_cec_ok) {
                std::vector<ieco::InstId> q;
                q.reserve(sim_insts.size());
                for (ieco::InstId gi : sim_insts) {
                  if (indeg[gi] == 0u) q.push_back(gi);
                }
                for (size_t qh = 0; qh < q.size(); ++qh) {
                  const ieco::InstId u = q[qh];
                  topo_sim.push_back(u);
                  for (ieco::InstId v : adj[u]) {
                    if (--indeg[v] == 0u) q.push_back(v);
                  }
                }
                if (topo_sim.size() != sim_insts.size() || !sim_net_drv.count(t.out_net)) {
                  p_cec_ok = false;
                }
              }
            }
            if (p_cec_ok) {
              struct LiveSimGate {
                const MasterCandidateInfo* info = nullptr;
                ieco::NetId out_net = ieco::kInvalidId;
                std::vector<ieco::NetId> ordered_in_nets;
              };
              std::vector<LiveSimGate> live_gates;
              live_gates.reserve(topo_sim.size());
              for (ieco::InstId gi : topo_sim) {
                LiveSimGate lg;
                lg.info = candidates.info(design.instMaster(gi));
                lg.ordered_in_nets.assign(lg.info->sorted_input_terms.size(), ieco::kInvalidId);
                for (ieco::PinId p : design.instPins(gi)) {
                  if (!design.isPinAlive(p)) continue;
                  if (design.pinDir(p) == ieco::PinDir::kOutput) {
                    lg.out_net = design.pinNet(p);
                  } else if (design.pinDir(p) == ieco::PinDir::kInput) {
                    const auto tn = design.pinTermName(p);
                    for (size_t k = 0; k < lg.info->sorted_input_terms.size(); ++k) {
                      if (lg.info->sorted_input_terms[k] == tn) {
                        lg.ordered_in_nets[k] = design.pinNet(p);
                        break;
                      }
                    }
                  }
                }
                for (ieco::NetId n : lg.ordered_in_nets) {
                  if (n == ieco::kInvalidId) p_cec_ok = false;
                }
                live_gates.push_back(std::move(lg));
              }
              const uint32_t n_rows = 1u << leaf_order.size();
              std::unordered_map<ieco::NetId, uint8_t> net_val;
              net_val.reserve(leaf_order.size() + live_gates.size() * 2 + 4);
              std::vector<uint8_t> vals(n_pl + pmc.nodes.size(), 0);
              for (uint32_t row = 0; p_cec_ok && row < n_rows; ++row) {
                for (size_t i = 0; i < leaf_order.size(); ++i) {
                  net_val[leaf_order[i]] = static_cast<uint8_t>((row >> i) & 1u);
                }
                for (const auto& lg : live_gates) {
                  uint32_t idx = 0u;
                  for (size_t k = 0; k < lg.ordered_in_nets.size(); ++k) {
                    if (net_val[lg.ordered_in_nets[k]]) idx |= (1u << k);
                  }
                  net_val[lg.out_net] = static_cast<uint8_t>((lg.info->truth_table >> idx) & 1u);
                }
                uint8_t exp_v = want_pol;
                for (size_t i = 0; i < n_pl; ++i) {
                  vals[i] = net_val[p_leaves[i]];
                  exp_v ^= vals[i];
                }
                for (size_t gi = 0; gi < pmc.nodes.size(); ++gi) {
                  const auto* gci = candidates.info(pmc.nodes[gi].master);
                  if (!gci || !gci->has_truth_table) {
                    p_cec_ok = false;
                    break;
                  }
                  uint32_t idx = 0u;
                  for (size_t k = 0; k < gci->sorted_input_terms.size(); ++k) {
                    for (const auto& [pname, sig] : pmc.nodes[gi].input_connections) {
                      if (pname == gci->sorted_input_terms[k]) {
                        if (vals[sig]) idx |= (1u << k);
                        break;
                      }
                    }
                  }
                  vals[n_pl + gi] = static_cast<uint8_t>((gci->truth_table >> idx) & 1u);
                }
                if (!p_cec_ok || vals[rsig] != exp_v || vals[rsig] != net_val[t.out_net]) {
                  p_cec_ok = false;
                  break;
                }
              }
            }
            if (p_cec_ok) {
              map_ok = true;
              cand_kind = BatchOpKind::kParityTree;
              cand_mapped = std::move(pmc);
              cand_pred_arr = best_root.arr;
              cand_area_dbu2 = best_root.area_dbu2;
              parity_replaced_insts = std::move(p_insts);
              parity_touched_nets = p_leaves;
              parity_touched_nets.insert(parity_touched_nets.end(), internal_nets.begin(),
                                         internal_nets.end());
              parity_touched_nets.push_back(t.out_net);
              (void)p_old_area_dbu2;
            }
          }
        }
      }

      if (t.is_mux4 && !(rej_mask & opMaskBit(BatchOpKind::kMux4))) {
        const std::string pfx = "bls_m4_" + std::to_string(++cand_seq);
        map_ok = buildBestMux4Decomp(design, timing, scale, mux_inv_cat, proj, t.inst, t.out_net,
                                     t.mux4_roles, target_out_loc, ext_out_cap,
                                     area_price_s_per_dbu2, pfx, cand_mapped, cand_pred_arr,
                                     cand_area_dbu2);
        cand_kind = BatchOpKind::kMux4;
      } else if ((t.is_xor3 || t.is_xnor3) && !(rej_mask & opMaskBit(BatchOpKind::kXor3)) &&
                 in_nets.size() == 3u) {
        ieco::MappedCone alt_mc;
        double alt_arr = std::numeric_limits<double>::infinity();
        double alt_area = 0.0;
        const std::string pfx = "bls_x3_" + std::to_string(++cand_seq);
        if (buildBestXor3Decomp(design, timing, scale, xor2_cat, proj, t.out_net, in_nets,
                                t.is_xnor3, target_out_loc, ext_out_cap, area_price_s_per_dbu2,
                                &orig_pi_cap, pfx, alt_mc, alt_arr, alt_area, &mux_inv_cat.invs,
                                local_cw_f_um) &&
            (!map_ok || alt_arr < cand_pred_arr - 1e-12)) {
          map_ok = true;
          cand_mapped = std::move(alt_mc);
          cand_pred_arr = alt_arr;
          cand_area_dbu2 = alt_area;
          cand_kind = BatchOpKind::kXor3;
          parity_replaced_insts.clear();
          parity_touched_nets.clear();
        }
      } else if ((t.is_xor2 || t.is_xnor2) && !(rej_mask & opMaskBit(BatchOpKind::kXor2)) &&
                 in_nets.size() == 2u) {
        ieco::MappedCone alt_mc;
        double alt_arr = std::numeric_limits<double>::infinity();
        double alt_area = 0.0;
        const std::string pfx = "bls_x2_" + std::to_string(++cand_seq);
        if (buildBestAsymmetricXor2Decomp(design, timing, scale, mux_inv_cat, proj, t.out_net,
                                          in_nets, t.is_xnor2, target_out_loc, ext_out_cap,
                                          area_price_s_per_dbu2, &orig_pi_cap, pfx, alt_mc,
                                          alt_arr, alt_area) &&
            (!map_ok || alt_arr < cand_pred_arr - 1e-12)) {
          map_ok = true;
          cand_mapped = std::move(alt_mc);
          cand_pred_arr = alt_arr;
          cand_area_dbu2 = alt_area;
          cand_kind = BatchOpKind::kXor2;
          parity_replaced_insts.clear();
          parity_touched_nets.clear();
        }
      } else if (!map_ok && t.is_high_stack &&
                 !(rej_mask & opMaskBit(BatchOpKind::kHighStack)) && in_nets.size() >= 3u) {
        std::vector<ieco::LogicTermToken> rpn;
        bool is_mux = false;
        std::string mux_s, mux_d1, mux_d0;
        bool mux_inv = false;
        if (isGateA1Eligible(design, timing, candidates, t.inst, crit_in_term, t.out_term, rpn,
                             is_mux, mux_s, mux_d1, mux_d0, mux_inv, canonical) &&
            !is_mux) {
          std::vector<RawExprNode> raw_dag;
          std::unordered_map<std::string, int> port_expr;
          std::unordered_map<ieco::NetId, int> net_to_raw;
          for (ieco::PinId p : design.instPins(t.inst)) {
            if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
            const ieco::NetId n = design.pinNet(p);
            const bool on_sp = (p == crit_in_pin);
            auto it = net_to_raw.find(n);
            int id = -1;
            if (it != net_to_raw.end()) {
              id = it->second;
              if (on_sp) raw_dag[id].on_spine = true;
            } else {
              id = static_cast<int>(raw_dag.size());
              raw_dag.push_back({ExprKind::kNetLeaf, n, -1, -1, on_sp});
              net_to_raw[n] = id;
            }
            port_expr[std::string(design.pinTermName(p))] = id;
          }
          std::vector<int> stk;
          bool dag_ok = true;
          for (const auto& tok : rpn) {
            switch (tok.op) {
              case ieco::LogicTermToken::Op::kPort: {
                auto it = port_expr.find(tok.port_name);
                if (it == port_expr.end()) {
                  dag_ok = false;
                  break;
                }
                stk.push_back(it->second);
                break;
              }
              case ieco::LogicTermToken::Op::kOne:
                stk.push_back(static_cast<int>(raw_dag.size()));
                raw_dag.push_back({ExprKind::kConst1, ieco::kInvalidId, -1, -1, false});
                break;
              case ieco::LogicTermToken::Op::kZero:
                stk.push_back(static_cast<int>(raw_dag.size()));
                raw_dag.push_back({ExprKind::kConst0, ieco::kInvalidId, -1, -1, false});
                break;
              case ieco::LogicTermToken::Op::kNot: {
                if (stk.empty()) {
                  dag_ok = false;
                  break;
                }
                const int c = stk.back();
                stk.back() = static_cast<int>(raw_dag.size());
                raw_dag.push_back({ExprKind::kNot, ieco::kInvalidId, c, -1, raw_dag[c].on_spine});
                break;
              }
              case ieco::LogicTermToken::Op::kAnd:
              case ieco::LogicTermToken::Op::kOr: {
                if (stk.size() < 2u) {
                  dag_ok = false;
                  break;
                }
                const int r = stk.back();
                stk.pop_back();
                const int l = stk.back();
                const ExprKind k =
                    (tok.op == ieco::LogicTermToken::Op::kAnd) ? ExprKind::kAnd : ExprKind::kOr;
                stk.back() = static_cast<int>(raw_dag.size());
                raw_dag.push_back(
                    {k, ieco::kInvalidId, l, r, raw_dag[l].on_spine || raw_dag[r].on_spine});
                break;
              }
              default:
                dag_ok = false;
                break;
            }
            if (!dag_ok) break;
          }
          if (dag_ok && stk.size() == 1u) {
            DualKeyNormalizer normalizer(raw_dag);
            const int norm_root = normalizer.run(stk.back(), /*inv=*/false);
            const auto& nn = normalizer.norm;
            if (norm_root >= 0 &&
                (nn[norm_root].kind == ExprKind::kAnd || nn[norm_root].kind == ExprKind::kOr)) {
              struct SpineCluster {
                ExprKind op = ExprKind::kAnd;
                std::vector<SideAst> sides;
              };
              std::vector<SpineCluster> clusters;
              int cur = norm_root;
              int guard_hops = 0;
              bool spine_ok = true;
              while (guard_hops++ < 32) {
                if (nn[cur].kind != ExprKind::kAnd && nn[cur].kind != ExprKind::kOr) break;
                const ExprKind cur_op = nn[cur].kind;
                std::vector<int> side_ids;
                int next_spine = -1;
                std::function<void(int)> flattenCluster = [&](int nid) {
                  if (!spine_ok) return;
                  if (nn[nid].kind == cur_op) {
                    if (nn[nid].on_spine) {
                      const bool l_sp = nn[nn[nid].left].on_spine;
                      const bool r_sp = nn[nn[nid].right].on_spine;
                      if (l_sp && r_sp) {
                        spine_ok = false;
                        return;
                      }
                      if (l_sp) {
                        flattenCluster(nn[nid].right);
                        flattenCluster(nn[nid].left);
                      } else if (r_sp) {
                        flattenCluster(nn[nid].left);
                        flattenCluster(nn[nid].right);
                      } else {
                        flattenCluster(nn[nid].left);
                        flattenCluster(nn[nid].right);
                      }
                    } else {
                      flattenCluster(nn[nid].left);
                      flattenCluster(nn[nid].right);
                    }
                  } else if (nn[nid].on_spine) {
                    if (next_spine >= 0) {
                      spine_ok = false;
                      return;
                    }
                    next_spine = nid;
                  } else {
                    side_ids.push_back(nid);
                  }
                };
                flattenCluster(cur);
                if (!spine_ok) break;
                SpineCluster cl;
                cl.op = cur_op;
                for (int sid_raw : side_ids) {
                  SideAst s;
                  std::unordered_set<ieco::NetId> sup;
                  s.root = cloneNormSubtree(nn, sid_raw, s.nodes, sup);
                  s.raw_support.assign(sup.begin(), sup.end());
                  measureSideAstTiming(design, timing, scale, target_out_loc, s_short, d_gate_s, s);
                  cl.sides.push_back(std::move(s));
                }
                clusters.push_back(std::move(cl));
                if (next_spine < 0) {
                  cur = -1;
                  break;
                }
                cur = next_spine;
              }
              if (spine_ok && !clusters.empty()) {
                if (cur >= 0) {
                  SideAst crit_leaf;
                  std::unordered_set<ieco::NetId> sup;
                  crit_leaf.root = cloneNormSubtree(nn, cur, crit_leaf.nodes, sup);
                  crit_leaf.raw_support.assign(sup.begin(), sup.end());
                  measureSideAstTiming(design, timing, scale, target_out_loc, s_short, d_gate_s,
                                       crit_leaf);
                  clusters.back().sides.push_back(std::move(crit_leaf));
                }
                std::vector<SideAst> leaf_sides;
                std::vector<BonnTreeSolution> dp_sols;
                if (clusters.size() == 1u) {
                  if (clusters[0].sides.size() >= 2u) {
                    leaf_sides = std::move(clusters[0].sides);
                    std::vector<double> arrs;
                    arrs.reserve(leaf_sides.size());
                    for (const auto& s : leaf_sides) arrs.push_back(s.adj_arr_units);
                    const BonnLogicOp bop =
                        (clusters[0].op == ExprKind::kAnd) ? BonnLogicOp::kAnd : BonnLogicOp::kOr;
                    auto hsol = buildMinimaxHuffmanTree(arrs, bop);
                    if (hsol.valid) dp_sols.push_back(std::move(hsol));
                  }
                } else {
                  // Remove hardcoded `clusters.size() + 1u <= 10u` cliff by
                  // folding excess leading clusters cleanly while preserving BonnLogic DP depth <= 12.
                  while (clusters.size() > 11u) {
                    auto folded = foldSidesWithMinimaxHuffman(
                        std::move(clusters[0].sides), clusters[0].op, design, timing, scale,
                        target_out_loc, s_short, d_gate_s);
                    clusters[1].sides.push_back(std::move(folded));
                    clusters.erase(clusters.begin());
                  }
                  bool form_ok = true;
                  for (size_t c = 0; c + 1u < clusters.size(); ++c) {
                    if (clusters[c].sides.empty()) {
                      form_ok = false;
                      break;
                    }
                    leaf_sides.push_back(foldSidesWithMinimaxHuffman(
                        std::move(clusters[c].sides), clusters[c].op, design, timing, scale,
                        target_out_loc, s_short, d_gate_s));
                  }
                  if (form_ok && clusters.back().sides.size() >= 2u) {
                    auto& b_sides = clusters.back().sides;
                    size_t latest_idx = 0;
                    for (size_t k = 1; k < b_sides.size(); ++k) {
                      if (b_sides[k].adj_arr_units > b_sides[latest_idx].adj_arr_units) {
                        latest_idx = k;
                      }
                    }
                    SideAst latest_side = std::move(b_sides[latest_idx]);
                    b_sides.erase(b_sides.begin() + static_cast<ptrdiff_t>(latest_idx));
                    SideAst other_side = foldSidesWithMinimaxHuffman(
                        std::move(b_sides), clusters.back().op, design, timing, scale,
                        target_out_loc, s_short, d_gate_s);
                    leaf_sides.push_back(std::move(other_side));
                    leaf_sides.push_back(std::move(latest_side));
                    std::vector<double> arrs;
                    arrs.reserve(leaf_sides.size());
                    for (const auto& s : leaf_sides) arrs.push_back(s.adj_arr_units);
                    dp_sols = solveBonnLogicAndOrDp(arrs, clusters[0].op == ExprKind::kOr);
                  }
                }
                if (!dp_sols.empty()) {
                  std::vector<NormNode> mapped_ast;
                  const int ast_root = expandBonnTreeToNormAst(dp_sols.front(), dp_sols.front().root,
                                                               leaf_sides, mapped_ast);
                  if (ast_root >= 0) {
                    const std::string pfx = "bls_hs_" + std::to_string(++cand_seq);
                    auto nmap = mapNormAstNativeNldm(design, timing, scale, low_stack_lib, proj,
                                                     mapped_ast, ast_root, t.out_net,
                                                     target_out_loc, ext_out_cap, pfx,
                                                     area_price_s_per_dbu2, &orig_pi_cap);
                    if (!nmap.ok && t.stack >= 4u) {
                      nmap = mapNormAstNativeNldm(design, timing, scale, stack3_lib, proj,
                                                  mapped_ast, ast_root, t.out_net, target_out_loc,
                                                  ext_out_cap, pfx, area_price_s_per_dbu2,
                                                  &orig_pi_cap);
                    }
                    if (nmap.ok && !nmap.mapped.nodes.empty() && nmap.mapped.nodes.size() <= 8u) {
                      const bool valid_single =
                          (nmap.mapped.nodes.size() > 1u) ||
                          (timing.cmosSeriesStackDepth(nmap.mapped.nodes[0].master) < t.stack);
                      if (valid_single) {
                        cand_mapped = std::move(nmap.mapped);
                        cand_pred_arr = nmap.est_root_arr_s;
                        cand_area_dbu2 = nmap.total_area_dbu2;
                        cand_kind = BatchOpKind::kHighStack;
                        map_ok = true;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      bool queued_structural = false;
      if (map_ok) {
        ++res.candidates_mapped;

        // Upstream boundary receiver-capacitance guard & delay penalty.
        bool up_cap_ok = true;
        double max_up_pen_s = 0.0;
        {
          std::unordered_map<ieco::NetId, float> new_pi_cap;
          const uint32_t npis = static_cast<uint32_t>(cand_mapped.input_nets.size());
          for (const auto& mn : cand_mapped.nodes) {
            for (const auto& [pname, sig] : mn.input_connections) {
              if (sig >= npis) continue;
              const ieco::NetId pn = cand_mapped.input_nets[sig];
              const float cr = timing.masterPinCap(mn.master, pname, ieco::CornerMode::kLate,
                                                   ieco::RiseFall::kRise);
              const float cf = timing.masterPinCap(mn.master, pname, ieco::CornerMode::kLate,
                                                   ieco::RiseFall::kFall);
              new_pi_cap[pn] += std::max({0.0f, cr, cf});
            }
          }
          // If kParityTree won, replace orig_pi_cap with all replaced parity gates' boundary caps.
          if (cand_kind == BatchOpKind::kParityTree && !parity_replaced_insts.empty()) {
            orig_pi_cap.clear();
            for (ieco::InstId ri : parity_replaced_insts) {
              const ieco::MasterId rmid = design.instMaster(ri);
              for (ieco::PinId p : design.instPins(ri)) {
                if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
                const ieco::NetId pn = design.pinNet(p);
                const std::string tn(design.pinTermName(p));
                const float cr =
                    timing.masterPinCap(rmid, tn, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
                const float cf =
                    timing.masterPinCap(rmid, tn, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
                orig_pi_cap[pn] += std::max({0.0f, cr, cf});
              }
            }
          }
          for (const auto& [pn, ncap] : new_pi_cap) {
            const float dcap = ncap - orig_pi_cap[pn];
            if (dcap <= 0.0f) continue;
            const ieco::PinId drv = design.netDriverPin(pn);
            if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) {
              continue;
            }
            const ieco::InstId di = design.pinInst(drv);
            if (di == ieco::kInvalidId || !design.isInstAlive(di)) continue;
            const ieco::MasterId dmid = design.instMaster(di);
            const float dmc = timing.masterMaxCap(dmid, std::string(design.pinTermName(drv)));
            const float cur_nc = timing.netTotalCap(pn, ieco::CornerMode::kLate);
            if (std::isfinite(dmc) && dmc > 0.0f && std::isfinite(cur_nc) &&
                cur_nc + dcap > dmc * 0.95f) {
              up_cap_ok = false;
              break;
            }
            const float dr = timing.masterDriveResistance(dmid, ieco::CornerMode::kLate);
            if (std::isfinite(dr) && dr > 0.0f) {
              max_up_pen_s =
                  std::max(max_up_pen_s, static_cast<double>(dcap) * static_cast<double>(dr) * 1.15);
            }
          }
        }
        if (!up_cap_ok) {
          ++res.rejected_up_cap;
        } else {
          // kHighStack, kMux4, kXor3, kXor2, and kParityTree already price R_drv_prev * Delta_C_in
          // directly inside cand_pred_arr; avoid double-counting!
          const double extra_up_pen =
              (cand_kind == BatchOpKind::kHighStack || cand_kind == BatchOpKind::kMux4 ||
               cand_kind == BatchOpKind::kXor3 || cand_kind == BatchOpKind::kXor2 ||
               cand_kind == BatchOpKind::kParityTree)
                  ? 0.0
                  : max_up_pen_s;
          const double pred_gain_s = (incumbent_arr - cand_pred_arr) - extra_up_pen;
          if (pred_gain_s >= min_pred_gain_s) {
            const bool cec_ok =
                (cand_kind == BatchOpKind::kParityTree)
                    ? true
                    : verifySingleGateMappedConeTt6(design, candidates, t.inst, cand_mapped);
            if (!cec_ok) {
              ++res.rejected_cec;
            } else {
              double old_area_dbu2 = 0.0;
              if (cand_kind == BatchOpKind::kParityTree && !parity_replaced_insts.empty()) {
                for (ieco::InstId ri : parity_replaced_insts) {
                  old_area_dbu2 +=
                      static_cast<double>(design.masterSize(design.instMaster(ri)).area());
                }
              } else {
                old_area_dbu2 =
                    static_cast<double>(design.masterSize(design.instMaster(t.inst)).area());
              }
              const double est_da_um2 = (cand_area_dbu2 - old_area_dbu2) * dbu2_to_um2;
              const bool budget_ok =
                  opts.enable_self_funding_reclaim ||
                  !((opts.use_area_budget || opts.max_area_growth_um2 > 0.0) &&
                    res.net_area_delta_um2 + est_da_um2 > opts.max_area_growth_um2);
              const double path_a_net_sc =
                  pred_gain_s - area_price_s_per_dbu2 * std::max(0.0, cand_area_dbu2 - old_area_dbu2);
              const double path_a_post_cost =
                  cand_pred_arr + extra_up_pen +
                  area_price_s_per_dbu2 * std::max(0.0, cand_area_dbu2 - old_area_dbu2);
              if (budget_ok && path_a_net_sc > 0.0) {
                BatchCand bc;
                bc.inst = t.inst;
                bc.out_net = t.out_net;
                if (cand_kind == BatchOpKind::kParityTree && !parity_replaced_insts.empty()) {
                  bc.replaced_insts = std::move(parity_replaced_insts);
                  bc.touched_nets = std::move(parity_touched_nets);
                } else {
                  bc.touched_nets = in_nets;
                  bc.touched_nets.push_back(t.out_net);
                }
                bc.kind = cand_kind;
                bc.state_key = t.state_key;
                bc.mapped = std::move(cand_mapped);
                bc.old_area_dbu2 = old_area_dbu2;
                bc.new_area_dbu2 = cand_area_dbu2;
                bc.est_da_um2 = est_da_um2;
                bc.pre_local_dens = pre_dens;
                {
                  const int32_t max_node_shift = std::max<int32_t>(1, 4 * scale.row_h_dbu);
                  for (auto& mn : bc.mapped.nodes) {
                    const ieco::PointDbu clamped{
                        iloc.x + std::clamp(mn.location.x - iloc.x, -max_node_shift, max_node_shift),
                        iloc.y + std::clamp(mn.location.y - iloc.y, -max_node_shift, max_node_shift)};
                    const auto sz = design.masterSize(mn.master);
                    mn.location = proj.project(clamped, sz.w, sz.h);
                  }
                }
                bc.pred_gain_s = pred_gain_s;
                bc.post_cost_s = path_a_post_cost;
                bc.out_slack_s = t.out_slack_s;
                bc.priority = (-static_cast<double>(t.out_slack_s) * 1e12) + 2.0 * (pred_gain_s * 1e12);
                mapped_cands.push_back(std::move(bc));
                queued_structural = true;
              }
            }
          }
        }
      }

      // -----------------------------------------------------------------------
      // Path B: Joint Receiver Partitioning (`kIsolateReceivers`)
      // vs Timing-Weighted Geometric Driver Duplication (`kClone`) for BOTH loaded complex
      // gates (`AO/OA`, `XOR/XNOR`) AND frozen repeaters (`midhfn`, `eco_clone`, `iso_buf`)!
      // Competes directly against Path A and keeps the strictly higher net-gain candidate!
      // -----------------------------------------------------------------------
      if (t.is_clone_cand && t.fanout <= kMaxCloneIsoFanout && ext_out_cap >= 2.5f * scale.c_typ) {
        struct LoadInfo {
          ieco::PinId pin = ieco::kInvalidId;
          float slack = 0.0f;
          float cap = 0.0f;
          ieco::PointDbu loc{0, 0};
          bool io_port = false;
        };
        std::vector<LoadInfo> loads;
        float min_ls = std::numeric_limits<float>::infinity();
        float max_ls = -std::numeric_limits<float>::infinity();
        int32_t s_minx = iloc.x, s_maxx = iloc.x, s_miny = iloc.y, s_maxy = iloc.y;
        const auto net_pins_b = design.netPins(t.out_net);
        loads.reserve(std::min<size_t>(net_pins_b.size(), kMaxCloneIsoFanout + 1u));
        bool exceeded_fo_cap = false;
        for (ieco::PinId lp : net_pins_b) {
          if (!design.isPinAlive(lp) || lp == t.out_pin) continue;
          if (loads.size() >= kMaxCloneIsoFanout) {
            exceeded_fo_cap = true;
            break;
          }
          const float raw_slk = timing.pinWorstSlack(lp, ieco::CornerMode::kLate);
          // Unconstrained / false-path receivers (+inf slack) are the safest non-critical
          // loads to isolate behind a buffer or shed from a clone; never skip them!
          const float slk =
              (std::isfinite(raw_slk) && std::abs(raw_slk) < 1e-3f) ? raw_slk : 1e-6f;
          min_ls = std::min(min_ls, slk);
          max_ls = std::max(max_ls, slk);
          float lcap = scale.c_typ;
          const bool is_io = design.pinIsIoPort(lp);
          if (!is_io) {
            const ieco::InstId li = design.pinInst(lp);
            if (li != ieco::kInvalidId && design.isInstAlive(li)) {
              const ieco::MasterId lmid = design.instMaster(li);
              const std::string ltn(design.pinTermName(lp));
              const float cr = timing.masterPinCap(lmid, ltn, ieco::CornerMode::kLate,
                                                   ieco::RiseFall::kRise);
              const float cf = timing.masterPinCap(lmid, ltn, ieco::CornerMode::kLate,
                                                   ieco::RiseFall::kFall);
              lcap = std::max({1e-16f, cr, cf});
            }
          }
          const auto lpt = design.pinLocation(lp);
          s_minx = std::min(s_minx, lpt.x);
          s_maxx = std::max(s_maxx, lpt.x);
          s_miny = std::min(s_miny, lpt.y);
          s_maxy = std::max(s_maxy, lpt.y);
          loads.push_back({lp, slk, lcap, lpt, is_io});
        }
        if (exceeded_fo_cap) loads.clear();

        const int64_t net_span_dbu =
            static_cast<int64_t>(s_maxx - s_minx) + static_cast<int64_t>(s_maxy - s_miny);
        const bool has_spatial_spread =
            (net_span_dbu >= static_cast<int64_t>(8) * static_cast<int64_t>(scale.row_h_dbu));
        const bool has_slack_skew =
            ((max_ls - min_ls) >= static_cast<float>(0.65 * d_fo4));

        bool best_b_valid = false;
        BatchCand best_b_cand;
        double best_b_net_gain = 0.0;

        // Option B1: Zero-upstream-load Non-Critical / Near-Far Receiver Isolation
        // (`kIsolateReceivers`) + Atomic Compound `{XOR3/XNOR3 Decomp + Near-Far
        // Receiver Isolation}`: evaluates BOTH slack-sorted AND spatial-distance-sorted cuts
        // across all 1 <= k_crit < loads.size(), using O(F) prefix/suffix cap & bbox tables
        // and early max-cap pruning before median/obstacle projection.
        struct BestIsoCut {
          bool valid = false;
          std::vector<ieco::PinId> iso_pins;
          ieco::PointDbu iso_loc{0, 0};
          const IsoBufPat* buf = nullptr;
          float est_crit_cap = 0.0f;
          float worst_iso_slk = 0.0f;
          double buf_d = 0.0;
        } best_iso_cut;
        if (opts.enable_receiver_isolation &&
            !(rej_mask & opMaskBit(BatchOpKind::kIsolateReceivers)) && !iso_bufs.empty() &&
            loads.size() >= 2u && (has_slack_skew || has_spatial_spread)) {
          const float drv_sr =
              timing.pinSlew(t.out_pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
          const float drv_sf =
              timing.pinSlew(t.out_pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
          const float raw_drv_slew = std::max(
              {10e-12f, std::isfinite(drv_sr) ? drv_sr : 0.0f, std::isfinite(drv_sf) ? drv_sf : 0.0f});
          const float drv_slew = std::min(
              raw_drv_slew,
              static_cast<float>(std::max(15e-12, 1.5 * static_cast<double>(scale.slew_typ))));
          const float dslim = timing.designMaxSlewLimit();
          float max_iso_buf_cap = 0.0f;
          bool any_unbounded_iso_buf = false;
          for (const auto& bp : iso_bufs) {
            if (std::isfinite(bp.max_cap_f) && bp.max_cap_f > 0.0f) {
              max_iso_buf_cap = std::max(max_iso_buf_cap, bp.max_cap_f);
            } else {
              any_unbounded_iso_buf = true;
            }
          }

          std::vector<std::vector<LoadInfo>> orderings;
          if (has_slack_skew) {
            auto sl = loads;
            std::sort(sl.begin(), sl.end(), [](const LoadInfo& a, const LoadInfo& b) {
              const float sa = std::isfinite(a.slack) ? a.slack : 1e30f;
              const float sb = std::isfinite(b.slack) ? b.slack : 1e30f;
              if (sa != sb) return sa < sb;
              return a.pin < b.pin;
            });
            orderings.push_back(std::move(sl));
          }
          if (has_spatial_spread) {
            auto sp = loads;
            std::sort(sp.begin(), sp.end(), [&](const LoadInfo& a, const LoadInfo& b) {
              const int64_t da =
                  static_cast<int64_t>(std::abs(a.loc.x - iloc.x)) +
                  static_cast<int64_t>(std::abs(a.loc.y - iloc.y));
              const int64_t db =
                  static_cast<int64_t>(std::abs(b.loc.x - iloc.x)) +
                  static_cast<int64_t>(std::abs(b.loc.y - iloc.y));
              if (da != db) return da < db;
              const float sa = std::isfinite(a.slack) ? a.slack : 1e30f;
              const float sb = std::isfinite(b.slack) ? b.slack : 1e30f;
              if (sa != sb) return sa < sb;
              return a.pin < b.pin;
            });
            orderings.push_back(std::move(sp));
          }

          std::vector<ieco::PointDbu> iso_locs;
          for (const auto& sloads : orderings) {
            const size_t nf = sloads.size();
            // O(F) prefix (critical side) and suffix (isolated side) cap & bbox tables.
            std::vector<float> pref_crit_cap(nf + 1u, 0.0f);
            std::vector<int32_t> pref_minx(nf + 1u, iloc.x), pref_maxx(nf + 1u, iloc.x);
            std::vector<int32_t> pref_miny(nf + 1u, iloc.y), pref_maxy(nf + 1u, iloc.y);
            for (size_t j = 0; j < nf; ++j) {
              pref_crit_cap[j + 1u] = pref_crit_cap[j] + sloads[j].cap;
              pref_minx[j + 1u] = std::min(pref_minx[j], sloads[j].loc.x);
              pref_maxx[j + 1u] = std::max(pref_maxx[j], sloads[j].loc.x);
              pref_miny[j + 1u] = std::min(pref_miny[j], sloads[j].loc.y);
              pref_maxy[j + 1u] = std::max(pref_maxy[j], sloads[j].loc.y);
            }
            std::vector<float> suf_iso_cap(nf + 1u, 0.0f);
            std::vector<float> suf_worst_slk(nf + 1u, std::numeric_limits<float>::infinity());
            std::vector<uint32_t> suf_cnt(nf + 1u, 0u);
            std::vector<int32_t> suf_minx(nf + 1u, std::numeric_limits<int32_t>::max());
            std::vector<int32_t> suf_maxx(nf + 1u, std::numeric_limits<int32_t>::min());
            std::vector<int32_t> suf_miny(nf + 1u, std::numeric_limits<int32_t>::max());
            std::vector<int32_t> suf_maxy(nf + 1u, std::numeric_limits<int32_t>::min());
            for (size_t j = nf; j > 0; --j) {
              const size_t idx = j - 1u;
              suf_iso_cap[idx] = suf_iso_cap[j];
              suf_worst_slk[idx] = suf_worst_slk[j];
              suf_cnt[idx] = suf_cnt[j];
              suf_minx[idx] = suf_minx[j];
              suf_maxx[idx] = suf_maxx[j];
              suf_miny[idx] = suf_miny[j];
              suf_maxy[idx] = suf_maxy[j];
              if (!sloads[idx].io_port) {
                suf_iso_cap[idx] += sloads[idx].cap;
                suf_worst_slk[idx] = std::min(suf_worst_slk[idx], sloads[idx].slack);
                ++suf_cnt[idx];
                suf_minx[idx] = std::min(suf_minx[idx], sloads[idx].loc.x);
                suf_maxx[idx] = std::max(suf_maxx[idx], sloads[idx].loc.x);
                suf_miny[idx] = std::min(suf_miny[idx], sloads[idx].loc.y);
                suf_maxy[idx] = std::max(suf_maxy[idx], sloads[idx].loc.y);
              }
            }

            const size_t max_k_crit =
                (nf <= kMaxCloneIsoFanout) ? (nf - 1u) : std::min<size_t>(32u, nf - 1u);
            for (size_t k_crit = 1u; k_crit <= max_k_crit; ++k_crit) {
              if (suf_cnt[k_crit] == 0u || !std::isfinite(suf_worst_slk[k_crit])) continue;
              const float worst_iso_slk = suf_worst_slk[k_crit];
              // Never isolate the worst-slack sink itself.
              if (worst_iso_slk <= min_ls + 1e-13f) continue;
              const float iso_pin_cap = suf_iso_cap[k_crit];
              // O(1) electrical feasibility pre-check BEFORE computing median or obstacle projection.
              if (!any_unbounded_iso_buf && max_iso_buf_cap > 0.0f &&
                  iso_pin_cap > max_iso_buf_cap * 0.78f) {
                continue;
              }
              const float crit_pin_cap = pref_crit_cap[k_crit];

              iso_locs.clear();
              iso_locs.reserve(suf_cnt[k_crit]);
              for (size_t j = k_crit; j < nf; ++j) {
                if (!sloads[j].io_port) iso_locs.push_back(sloads[j].loc);
              }
              const auto iso_med = componentMedian(iso_locs);
              const int32_t max_sh = std::max<int32_t>(1, 4 * scale.row_h_dbu);
              const ieco::PointDbu raw_iso_loc{
                  iloc.x + std::clamp(static_cast<int32_t>((iso_med.x - iloc.x) / 3), -max_sh,
                                      max_sh),
                  iloc.y + std::clamp(static_cast<int32_t>((iso_med.y - iloc.y) / 3), -max_sh,
                                      max_sh)};

              const int32_t iminx = std::min(raw_iso_loc.x, suf_minx[k_crit]);
              const int32_t imaxx = std::max(raw_iso_loc.x, suf_maxx[k_crit]);
              const int32_t iminy = std::min(raw_iso_loc.y, suf_miny[k_crit]);
              const int32_t imaxy = std::max(raw_iso_loc.y, suf_maxy[k_crit]);
              const double iso_hpwl_um =
                  (static_cast<double>(imaxx - iminx) + static_cast<double>(imaxy - iminy)) /
                  dbu_per_um;
              const float est_iso_cap = std::max(
                  static_cast<float>(scale.c_typ),
                  iso_pin_cap + static_cast<float>(local_cw_f_um * 1.15 * iso_hpwl_um));
              if (!any_unbounded_iso_buf && max_iso_buf_cap > 0.0f &&
                  est_iso_cap > max_iso_buf_cap * 0.78f) {
                continue;
              }

              auto collectIsoPins = [&]() {
                std::vector<ieco::PinId> pins;
                pins.reserve(suf_cnt[k_crit]);
                for (size_t j = k_crit; j < nf; ++j) {
                  if (!sloads[j].io_port) pins.push_back(sloads[j].pin);
                }
                return pins;
              };

              // Pick minimum-in_cap buffer that safely clears est_iso_cap & keeps worst_iso_slk safe.
              for (const auto& bp : iso_bufs) {
                if (std::isfinite(bp.max_cap_f) && bp.max_cap_f > 0.0f &&
                    est_iso_cap > bp.max_cap_f * 0.78f) {
                  continue;
                }
                const auto pr = timing.predictCellArc(bp.master, bp.in_term, bp.out_term,
                                                      est_iso_cap, drv_slew,
                                                      ieco::CornerMode::kLate,
                                                      ieco::RiseFall::kRise);
                const auto pf = timing.predictCellArc(bp.master, bp.in_term, bp.out_term,
                                                      est_iso_cap, drv_slew,
                                                      ieco::CornerMode::kLate,
                                                      ieco::RiseFall::kFall);
                if (!pr.valid || !pf.valid) continue;
                const float bslew = std::max(pr.slew_s, pf.slew_s);
                float slim = bp.max_slew_s;
                if (std::isfinite(dslim) && dslim > 0.0f) {
                  slim = (std::isfinite(slim) && slim > 0.0f) ? std::min(slim, dslim) : dslim;
                }
                if (std::isfinite(slim) && slim > 0.0f && bslew > slim * 0.85f) continue;
                const double buf_d =
                    std::max(static_cast<double>(pr.delay_s), static_cast<double>(pf.delay_s));
                const ieco::PointDbu iso_loc = proj.project(raw_iso_loc, bp.w, bp.h);
                const int32_t cminx = std::min(pref_minx[k_crit], iso_loc.x);
                const int32_t cmaxx = std::max(pref_maxx[k_crit], iso_loc.x);
                const int32_t cminy = std::min(pref_miny[k_crit], iso_loc.y);
                const int32_t cmaxy = std::max(pref_maxy[k_crit], iso_loc.y);
                const double crit_hpwl_um =
                    (static_cast<double>(cmaxx - cminx) + static_cast<double>(cmaxy - cminy)) /
                    dbu_per_um;
                const float est_crit_cap = std::max(
                    static_cast<float>(scale.c_typ),
                    crit_pin_cap + bp.in_cap_f +
                        static_cast<float>(local_cw_f_um * 1.15 * crit_hpwl_um));
                if (est_crit_cap >= ext_out_cap * 0.82f) break;  // bigger bufs have even larger in_cap
                double iso_pred_arr = 0.0;
                if (predictSingleGateWorstArrival(design, timing, scale, t.inst, t.out_term,
                                                  est_crit_cap, iso_pred_arr)) {
                  const double pred_gain_s = cur_pred_arr - iso_pred_arr;
                  // Exact post-isolation slack on worst isolated sink includes driver speed-up!
                  if (static_cast<double>(worst_iso_slk) + pred_gain_s - buf_d <
                      static_cast<double>(min_ls) + 0.10 * d_fo4) {
                    continue;
                  }
                  if (!best_iso_cut.valid || est_crit_cap < best_iso_cut.est_crit_cap) {
                    best_iso_cut = {true, collectIsoPins(), iso_loc, &bp, est_crit_cap,
                                    worst_iso_slk, buf_d};
                  }
                  const double est_da_um2 = bp.area_dbu2 * dbu2_to_um2;
                  const bool budget_ok =
                      opts.enable_self_funding_reclaim ||
                      !((opts.use_area_budget || opts.max_area_growth_um2 > 0.0) &&
                        res.net_area_delta_um2 + est_da_um2 > opts.max_area_growth_um2);
                  const double net_sc = pred_gain_s - area_price_s_per_dbu2 * bp.area_dbu2;
                  const double post_cost = iso_pred_arr + area_price_s_per_dbu2 * bp.area_dbu2;
                  if (budget_ok && pred_gain_s >= min_pred_gain_s && net_sc > 0.0 &&
                      net_sc > best_b_net_gain) {
                    // Guard net TNS on isolated non-critical receivers.
                    double iso_tns_pen_s = 0.0;
                    const double net_iso_delta = buf_d - pred_gain_s;
                    if (net_iso_delta > 0.0) {
                      for (size_t j = k_crit; j < nf; ++j) {
                        if (sloads[j].io_port) continue;
                        const double post_s = static_cast<double>(sloads[j].slack) - net_iso_delta;
                        if (post_s < 0.0) iso_tns_pen_s += std::min(net_iso_delta, -post_s);
                      }
                    }
                    const bool tns_safe =
                        (iso_tns_pen_s <= 1e-13) ||
                        (static_cast<double>(k_crit) * pred_gain_s >= iso_tns_pen_s * 0.85);
                    if (tns_safe) {
                      best_b_valid = true;
                      best_b_net_gain = net_sc;
                      BatchCand bc;
                      bc.inst = t.inst;
                      bc.out_net = t.out_net;
                      bc.touched_nets = in_nets;
                      bc.touched_nets.push_back(t.out_net);
                      bc.kind = BatchOpKind::kIsolateReceivers;
                      bc.state_key = t.state_key;
                      bc.clone_loads = collectIsoPins();
                      bc.clone_loc = iso_loc;
                      bc.isolate_buf_master = bp.master;
                      bc.old_area_dbu2 = 0.0;
                      bc.new_area_dbu2 = bp.area_dbu2;
                      bc.est_da_um2 = est_da_um2;
                      bc.pre_local_dens = pre_dens;
                      const double priority_gain_s = std::max(0.0, incumbent_arr - iso_pred_arr);
                      bc.pred_gain_s = pred_gain_s;
                      bc.post_cost_s = post_cost;
                      bc.out_slack_s = t.out_slack_s;
                      bc.priority = (-static_cast<double>(t.out_slack_s) * 1e12) +
                                    2.0 * (priority_gain_s * 1e12);
                      best_b_cand = std::move(bc);
                    }
                  }
                }
                break;  // first electrically valid min-in_cap buffer is optimal for this cut
              }
            }
          }

          // Atomic compound `{XOR3/XNOR3 Decomp + Near-Far Receiver Isolation}`!
          // Evaluates decomposing the root XOR3/XNOR3 directly at the reduced post-isolation load
          // `best_iso_cut.est_crit_cap` so loaded XOR3/XNOR3 cones capture BOTH logic-restructure
          // AND far-wire shedding gains in a single atomic transaction.
          if (best_iso_cut.valid && (t.is_xor3 || t.is_xnor3) &&
              !(rej_mask & opMaskBit(BatchOpKind::kXor3)) && in_nets.size() == 3u) {
            ieco::MappedCone comp_mc;
            double comp_arr = std::numeric_limits<double>::infinity();
            double comp_area = 0.0;
            const std::string pfx = "bls_cx3_" + std::to_string(++cand_seq);
            if (buildBestXor3Decomp(design, timing, scale, xor2_cat, proj, t.out_net, in_nets,
                                    t.is_xnor3, target_out_loc, best_iso_cut.est_crit_cap,
                                    area_price_s_per_dbu2, &orig_pi_cap, pfx, comp_mc, comp_arr,
                                    comp_area, &mux_inv_cat.invs, local_cw_f_um) &&
                verifySingleGateMappedConeTt6(design, candidates, t.inst, comp_mc)) {
              const double old_a =
                  static_cast<double>(design.masterSize(design.instMaster(t.inst)).area());
              const double tot_new_a = comp_area + best_iso_cut.buf->area_dbu2;
              const double est_da_um2 = (tot_new_a - old_a) * dbu2_to_um2;
              const bool budget_ok =
                  opts.enable_self_funding_reclaim ||
                  !((opts.use_area_budget || opts.max_area_growth_um2 > 0.0) &&
                    res.net_area_delta_um2 + est_da_um2 > opts.max_area_growth_um2);
              const double comp_gain_s = incumbent_arr - comp_arr;
              const double root_speedup = cur_pred_arr - comp_arr;
              const bool iso_slk_ok =
                  (static_cast<double>(best_iso_cut.worst_iso_slk) + root_speedup -
                       best_iso_cut.buf_d >=
                   static_cast<double>(min_ls) + 0.10 * d_fo4);
              const double net_sc =
                  comp_gain_s - area_price_s_per_dbu2 * std::max(0.0, tot_new_a - old_a);
              const double post_cost =
                  comp_arr + area_price_s_per_dbu2 * std::max(0.0, tot_new_a - old_a);
              if (budget_ok && iso_slk_ok && comp_gain_s >= min_pred_gain_s && net_sc > 0.0 &&
                  (!best_b_valid || post_cost < best_b_cand.post_cost_s)) {
                best_b_valid = true;
                best_b_net_gain = std::max(best_b_net_gain, net_sc);
                BatchCand bc;
                bc.inst = t.inst;
                bc.out_net = t.out_net;
                bc.touched_nets = in_nets;
                bc.touched_nets.push_back(t.out_net);
                bc.kind = BatchOpKind::kXor3;
                bc.state_key = t.state_key;
                bc.mapped = std::move(comp_mc);
                {
                  const int32_t max_node_shift = std::max<int32_t>(1, 4 * scale.row_h_dbu);
                  for (auto& mn : bc.mapped.nodes) {
                    const ieco::PointDbu clamped{
                        iloc.x +
                            std::clamp(mn.location.x - iloc.x, -max_node_shift, max_node_shift),
                        iloc.y +
                            std::clamp(mn.location.y - iloc.y, -max_node_shift, max_node_shift)};
                    const auto sz = design.masterSize(mn.master);
                    mn.location = proj.project(clamped, sz.w, sz.h);
                  }
                }
                bc.clone_loads = best_iso_cut.iso_pins;
                bc.clone_loc = best_iso_cut.iso_loc;
                bc.isolate_buf_master = best_iso_cut.buf->master;
                bc.has_compound_iso = true;
                bc.old_area_dbu2 = old_a;
                bc.new_area_dbu2 = tot_new_a;
                bc.est_da_um2 = est_da_um2;
                bc.pre_local_dens = pre_dens;
                bc.pred_gain_s = comp_gain_s;
                bc.post_cost_s = post_cost;
                bc.out_slack_s = t.out_slack_s;
                bc.priority = (-static_cast<double>(t.out_slack_s) * 1e12) +
                              2.0 * (comp_gain_s * 1e12);
                best_b_cand = std::move(bc);
              }
            }
          }
        }

        // Option B2: Timing-Weighted Geometric Driver Duplication (`kClone`)
        // Handles BOTH slack-skewed cones AND spatially-dispersed co-critical cones!
        if (opts.enable_fanout_cloning && !(rej_mask & opMaskBit(BatchOpKind::kClone)) &&
            loads.size() >= 2u && (has_slack_skew || has_spatial_spread)) {
          struct ClonePart {
            std::vector<size_t> idxs;
            bool spatial_only = false;
          };
          std::vector<ClonePart> part_cands;
          // Partition 1: Slack-skewed critical subset
          if (has_slack_skew) {
            const float band_w = (loads.size() >= 4u) ? static_cast<float>(2.0 * d_fo4)
                                                      : static_cast<float>(0.5 * d_fo4);
            std::vector<size_t> cidx;
            for (size_t j = 0; j < loads.size(); ++j) {
              if (!loads[j].io_port && loads[j].slack <= min_ls + band_w) cidx.push_back(j);
            }
            const size_t max_c = std::max<size_t>(1u, loads.size() / 2u);
            if (!cidx.empty() && cidx.size() <= max_c) {
              part_cands.push_back({std::move(cidx), /*spatial_only=*/false});
            }
          }
          // Partition 2: Geometric spatial split around critical receiver along dominant axis!
          if (has_spatial_spread) {
            size_t crit_j = 0;
            for (size_t j = 1; j < loads.size(); ++j) {
              if (loads[j].slack < loads[crit_j].slack) crit_j = j;
            }
            const bool split_x = ((s_maxx - s_minx) >= (s_maxy - s_miny));
            const int32_t c_pos = split_x ? loads[crit_j].loc.x : loads[crit_j].loc.y;
            std::vector<size_t> order(loads.size());
            for (size_t j = 0; j < loads.size(); ++j) order[j] = j;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
              const int32_t da = std::abs((split_x ? loads[a].loc.x : loads[a].loc.y) - c_pos);
              const int32_t db = std::abs((split_x ? loads[b].loc.x : loads[b].loc.y) - c_pos);
              return (da != db) ? (da < db) : (loads[a].slack < loads[b].slack);
            });
            std::vector<size_t> gidx;
            const size_t half = std::max<size_t>(1u, loads.size() / 2u);
            for (size_t k = 0; k < half; ++k) {
              if (!loads[order[k]].io_port) gidx.push_back(order[k]);
            }
            if (!gidx.empty() && gidx.size() < loads.size()) {
              part_cands.push_back({std::move(gidx), /*spatial_only=*/!has_slack_skew});
            }
          }

          // Precompute upstream duplication cost & worst upstream drive resistance ONCE for `t.inst`!
          bool up_ok = true;
          double max_up_pen = 0.0;
          double max_up_drv_r = 0.0;
          const ieco::MasterId omid = design.instMaster(t.inst);
          for (ieco::PinId p : design.instPins(t.inst)) {
            if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
            const ieco::NetId pn = design.pinNet(p);
            const std::string tn(design.pinTermName(p));
            const float cr =
                timing.masterPinCap(omid, tn, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const float cf =
                timing.masterPinCap(omid, tn, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
            const float add_c = std::max({0.0f, cr, cf});
            const ieco::PinId drv = design.netDriverPin(pn);
            if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) {
              continue;
            }
            const ieco::InstId di = design.pinInst(drv);
            if (di == ieco::kInvalidId || !design.isInstAlive(di)) continue;
            const ieco::MasterId dmid = design.instMaster(di);
            const float dmc = timing.masterMaxCap(dmid, std::string(design.pinTermName(drv)));
            const float cur_nc = timing.netTotalCap(pn, ieco::CornerMode::kLate);
            if (std::isfinite(dmc) && dmc > 0.0f && std::isfinite(cur_nc) &&
                cur_nc + add_c > dmc * 0.94f) {
              up_ok = false;
              break;
            }
            const float dr = timing.masterDriveResistance(dmid, ieco::CornerMode::kLate);
            if (std::isfinite(dr) && dr > 0.0f && dr < 1e7f) {
              max_up_drv_r = std::max(max_up_drv_r, static_cast<double>(dr));
              max_up_pen =
                  std::max(max_up_pen, static_cast<double>(add_c) * static_cast<double>(dr) * 1.15);
            }
          }
          const float self_drv_r_raw =
              timing.masterDriveResistance(omid, ieco::CornerMode::kLate);
          const double self_drv_r =
              (std::isfinite(self_drv_r_raw) && self_drv_r_raw > 0.0f && self_drv_r_raw < 1e7f)
                  ? static_cast<double>(self_drv_r_raw)
                  : 0.0;
          if (!up_ok) {
            ++res.rejected_up_cap;
          } else {
            const auto csz = design.masterSize(omid);
            const double clone_area_dbu2 = static_cast<double>(csz.area());
            const double est_da_um2 = clone_area_dbu2 * dbu2_to_um2;
            const bool budget_ok =
                opts.enable_self_funding_reclaim ||
                !((opts.use_area_budget || opts.max_area_growth_um2 > 0.0) &&
                  res.net_area_delta_um2 + est_da_um2 > opts.max_area_growth_um2);
            if (budget_ok) {
              for (const auto& part : part_cands) {
                const auto& pidxs = part.idxs;
                std::vector<uint8_t> in_clone(loads.size(), 0u);
                std::vector<ieco::PinId> crit_loads;
                std::vector<ieco::PointDbu> crit_locs;
                float crit_pin_cap_sum = 0.0f;
                for (size_t j : pidxs) {
                  in_clone[j] = 1u;
                  crit_loads.push_back(loads[j].pin);
                  crit_locs.push_back(loads[j].loc);
                  crit_pin_cap_sum += loads[j].cap;
                }
                const auto med_c = componentMedian(crit_locs);
                const int32_t max_shift = std::max<int32_t>(1, 4 * scale.row_h_dbu);
                const ieco::PointDbu raw_cl{
                    iloc.x + std::clamp(static_cast<int32_t>((med_c.x - iloc.x) / 2), -max_shift,
                                        max_shift),
                    iloc.y + std::clamp(static_cast<int32_t>((med_c.y - iloc.y) / 2), -max_shift,
                                        max_shift)};
                const ieco::PointDbu cl_loc = proj.project(raw_cl, csz.w, csz.h);
                int32_t minx = cl_loc.x, maxx = cl_loc.x, miny = cl_loc.y, maxy = cl_loc.y;
                for (const auto& pt : crit_locs) {
                  minx = std::min(minx, pt.x); maxx = std::max(maxx, pt.x);
                  miny = std::min(miny, pt.y); maxy = std::max(maxy, pt.y);
                }
                const double hpwl_um =
                    (static_cast<double>(maxx - minx) + static_cast<double>(maxy - miny)) / dbu_per_um;
                const float est_clone_cap = std::max(
                    static_cast<float>(scale.c_typ),
                    crit_pin_cap_sum + static_cast<float>(cw_f_um * 1.15 * hpwl_um));
                if (est_clone_cap >= ext_out_cap * 0.78f) continue;

                // Physical placement/legalization displacement + extra input-wire loading cost:
                // 1) Extra upstream wire cap from original location to clone placement `cl_loc`.
                const double in_wire_um =
                    (static_cast<double>(std::abs(cl_loc.x - iloc.x)) +
                     static_cast<double>(std::abs(cl_loc.y - iloc.y))) /
                    dbu_per_um;
                const double up_wire_pen = max_up_drv_r * (cw_f_um * 1.15 * in_wire_um);
                // 2) Expected Abacus legalization displacement at `cl_loc` from local site density.
                const double cl_dens =
                    std::clamp(abacus->localDensityAt(cl_loc.x, cl_loc.y, dens_half_w, 3), 0.0, 0.99);
                const double est_disp_um =
                    (static_cast<double>(csz.w) / dbu_per_um) *
                    (cl_dens / std::max(0.05, 1.0 - cl_dens));
                const double disp_pen =
                    (self_drv_r + max_up_drv_r) * (cw_f_um * 1.15 * est_disp_um);

                // 3) Evaluate the remaining-load branch on `t.inst` (for co-critical spatial splits,
                //    BOTH the clone and original branch determine post-clone critical-path arrival!).
                double rem_pred_arr = -std::numeric_limits<double>::infinity();
                if (part.spatial_only) {
                  float rem_pin_cap_sum = 0.0f;
                  int32_t rminx = iloc.x, rmaxx = iloc.x, rminy = iloc.y, rmaxy = iloc.y;
                  for (size_t j = 0; j < loads.size(); ++j) {
                    if (in_clone[j]) continue;
                    rem_pin_cap_sum += loads[j].cap;
                    rminx = std::min(rminx, loads[j].loc.x);
                    rmaxx = std::max(rmaxx, loads[j].loc.x);
                    rminy = std::min(rminy, loads[j].loc.y);
                    rmaxy = std::max(rmaxy, loads[j].loc.y);
                  }
                  const double rem_hpwl_um =
                      (static_cast<double>(rmaxx - rminx) + static_cast<double>(rmaxy - rminy)) /
                      dbu_per_um;
                  const float est_rem_cap = std::max(
                      static_cast<float>(scale.c_typ),
                      rem_pin_cap_sum + static_cast<float>(cw_f_um * 1.15 * rem_hpwl_um));
                  double r_arr = 0.0;
                  if (!predictSingleGateWorstArrival(design, timing, scale, t.inst, t.out_term,
                                                     est_rem_cap, r_arr)) {
                    continue;
                  }
                  rem_pred_arr = r_arr;
                }

                double clone_pred_arr = 0.0;
                if (predictSingleGateWorstArrival(design, timing, scale, t.inst, t.out_term,
                                                  est_clone_cap, clone_pred_arr)) {
                  const double eff_post_arr =
                      part.spatial_only
                          ? std::max(clone_pred_arr + disp_pen, rem_pred_arr)
                          : (clone_pred_arr + disp_pen);
                  const double pred_gain_s =
                      (cur_pred_arr - eff_post_arr) - (max_up_pen + up_wire_pen);
                  const double net_sc = pred_gain_s - area_price_s_per_dbu2 * clone_area_dbu2;
                  const double post_cost =
                      eff_post_arr + (max_up_pen + up_wire_pen) +
                      area_price_s_per_dbu2 * clone_area_dbu2;
                  if (pred_gain_s >= min_pred_gain_s && net_sc > 0.0 && net_sc > best_b_net_gain) {
                    best_b_valid = true;
                    best_b_net_gain = net_sc;
                    BatchCand bc;
                    bc.inst = t.inst;
                    bc.out_net = t.out_net;
                    bc.touched_nets = in_nets;
                    bc.touched_nets.push_back(t.out_net);
                    bc.kind = BatchOpKind::kClone;
                    bc.state_key = t.state_key;
                    bc.clone_loads = std::move(crit_loads);
                    bc.clone_loc = cl_loc;
                    bc.old_area_dbu2 = 0.0;
                    bc.new_area_dbu2 = clone_area_dbu2;
                    bc.est_da_um2 = est_da_um2;
                    bc.pre_local_dens = pre_dens;
                    const double priority_gain_s =
                        std::max(0.0, incumbent_arr - (eff_post_arr + max_up_pen + up_wire_pen));
                    bc.pred_gain_s = pred_gain_s;
                    bc.post_cost_s = post_cost;
                    bc.out_slack_s = t.out_slack_s;
                    bc.priority =
                        (-static_cast<double>(t.out_slack_s) * 1e12) +
                        2.0 * (priority_gain_s * 1e12);
                    best_b_cand = std::move(bc);
                  }
                }
              }
            }
          }
        }

        if (best_b_valid) {
          if (queued_structural && !mapped_cands.empty() && mapped_cands.back().inst == t.inst) {
            // Unbiased head-to-head comparison on actual post-transform arrival + area cost
            // (`post_cost_s`, baseline-invariant, zero 2ps override bias!).
            if (best_b_cand.post_cost_s < mapped_cands.back().post_cost_s) {
              mapped_cands.back() = std::move(best_b_cand);
            }
          } else {
            ++res.candidates_mapped;
            mapped_cands.push_back(std::move(best_b_cand));
            queued_structural = true;
          }
        }
      }
      if (!queued_structural) {
        auto& we = worklist_cache[t.inst];
        we.key = t.state_key;
        we.exhausted_or_infeasible = true;
        we.rejected_op_mask = rej_mask;
      }
    }
    if (mapped_cands.empty()) break;

    // Step 2: Pack up to `max_gates_per_wave` strictly net-disjoint candidates!
    std::sort(mapped_cands.begin(), mapped_cands.end(),
              [](const BatchCand& a, const BatchCand& b) {
                const double pa = std::isfinite(a.priority) ? a.priority : -1e30;
                const double pb = std::isfinite(b.priority) ? b.priority : -1e30;
                if (pa != pb) return pa > pb;
                return a.inst < b.inst;
              });

    // If the top wave's needed area exceeds remaining budget or utilization headroom,
    // immediately self-fund via non-critical overdrive reclaim BEFORE packing!
    if (opts.enable_self_funding_reclaim) {
      double top_need_um2 = 0.0;
      const size_t check_n = std::min<size_t>(mapped_cands.size(), eff_max_gates_per_wave);
      for (size_t k = 0; k < check_n; ++k) {
        top_need_um2 += std::max(0.0, mapped_cands[k].est_da_um2);
      }
      double shortfall_um2 = 0.0;
      if ((opts.use_area_budget || opts.max_area_growth_um2 > 0.0) &&
          res.net_area_delta_um2 + top_need_um2 > opts.max_area_growth_um2) {
        shortfall_um2 = std::max(
            shortfall_um2, (res.net_area_delta_um2 + top_need_um2) - opts.max_area_growth_um2);
      }
      const double util_room_um2 =
          std::max(0.0, opts.max_utilization * placeable_area_dbu2 - live_std_area_dbu2) *
          dbu2_to_um2;
      if (top_need_um2 > util_room_um2) {
        shortfall_um2 = std::max(shortfall_um2, top_need_um2 - util_room_um2);
      }
      if (shortfall_um2 > 1e-3) {
        (void)runSelfFundingReclaim(shortfall_um2 * 1.25);
      }
    }

    std::vector<BatchCand> wave_batch;
    wave_batch.reserve(eff_max_gates_per_wave);
    std::unordered_set<ieco::NetId> used_nets;
    double wave_est_da_um2 = 0.0;
    const uint32_t rem_commits =
        (res.commits < eff_max_commits) ? (eff_max_commits - res.commits) : 0u;
    const size_t wave_cap = std::min<size_t>(eff_max_gates_per_wave, rem_commits);

    for (auto& bc : mapped_cands) {
      if (wave_batch.size() >= wave_cap) break;
      if ((opts.use_area_budget || opts.max_area_growth_um2 > 0.0) &&
          res.net_area_delta_um2 + wave_est_da_um2 + bc.est_da_um2 > opts.max_area_growth_um2) {
        continue;
      }
      if ((live_std_area_dbu2 + (wave_est_da_um2 + bc.est_da_um2) / dbu2_to_um2) /
              placeable_area_dbu2 >
          opts.max_utilization) {
        continue;
      }
      bool conflict = false;
      for (ieco::NetId tn : bc.touched_nets) {
        if (used_nets.count(tn)) {
          conflict = true;
          break;
        }
      }
      if (conflict) continue;
      for (ieco::NetId tn : bc.touched_nets) used_nets.insert(tn);
      wave_est_da_um2 += bc.est_da_um2;
      wave_batch.push_back(std::move(bc));
    }
    if (wave_batch.empty()) break;

    ++res.waves_run;
    cur_wave_splits = 0u;
    const float pre_wave_wns = gm.setup_wns;
    const float pre_wave_tns = gm.setup_tns;
    const uint32_t wave_commits = commitBatchWithSplit(wave_batch, /*depth=*/0);
    if (wave_commits == 0u) {
      // Do not abort all remaining unvisited candidates after a single zero-commit top wave;
      // require 2 consecutive zero-commit waves so deep critical backlogs still get tried!
      if (++consecutive_zero_commit_waves >= 2u) break;
      continue;
    }
    consecutive_zero_commit_waves = 0u;

    // Natural convergence check: stop after 2 consecutive waves of negligible marginal gain.
    const auto post_gm = timing.globalMetrics();
    const double wave_dwns = static_cast<double>(post_gm.setup_wns - pre_wave_wns);
    const double wave_dtns = static_cast<double>(post_gm.setup_tns - pre_wave_tns);
    if (batchedLowStackWaveIsLowGain(wave_dwns, wave_dtns, static_cast<double>(pre_wave_wns),
                                     static_cast<double>(pre_wave_tns), d_fo4,
                                     scale_pol.large_soc)) {
      if (++consecutive_low_gain_waves >= 2u) break;
    } else {
      consecutive_low_gain_waves = 0u;
    }
  }

  timing.updateIncremental();
  auto fin = eval.measureAuthoritativeBaseline({}, {});
  res.wns_after_s = fin.global_wns;
  res.tns_after_s = fin.global_tns;

  // Follow-up Abacus-legal, SAT-CEC-proven multi-gate ABC structural-choice (`dch`) + PhyMap
  // Boolean resynthesis pass for remaining multi-gate critical cones (Legalize & Post-CTS parity!).
  if (opts.enable_multigate_physyn && !wallExceeded() && design.aliveInstCount() >= 64u &&
      timing.activeBackend() == ieco::TimingBackendKind::kOpenSta &&
      std::isfinite(fin.global_wns) && fin.global_wns < -25e-12f &&
      currentUtil() < opts.max_utilization) {
    DynamicPhySynOptions dyn_opts;
    double dyn_max_util = opts.max_utilization;
    if (opts.use_area_budget || opts.max_area_growth_um2 > 0.0) {
      const double rem_um2 = std::max(0.0, opts.max_area_growth_um2 - res.net_area_delta_um2);
      const double placeable_um2 = std::max(1.0, placeable_area_dbu2 * dbu2_to_um2);
      dyn_max_util = std::min(dyn_max_util, currentUtil() + rem_um2 / placeable_um2 + 1e-4);
    }
    dyn_opts.max_utilization = dyn_max_util;
    dyn_opts.check_hold = opts.check_hold;
    dyn_opts.hold_margin_s = opts.hold_margin_s;
    dyn_opts.respect_dont_use = true;
    dyn_opts.enable_abc_choices = true;
    dyn_opts.enable_self_funding_reclaim = opts.enable_self_funding_reclaim;
    // Uncapped waves on <100k designs driven by dimensionless relative-WNS/TNS convergence;
    // deterministic bounded wave/cone schedule on >=100k SoCs (zero wall-clock cutoff).
    dyn_opts.max_waves = scale_pol.multigate_max_waves;
    dyn_opts.max_cones_per_wave = scale_pol.multigate_max_cones_per_wave;
    dyn_opts.max_fanin_hops = 4u;
    dyn_opts.max_cone_insts = 28u;
    dyn_opts.max_pi_count = 20u;
    dyn_opts.slack_band_fraction = 0.08f;
    dyn_opts.max_abacus_disp_rows = opts.max_abacus_disp_rows;
    dyn_opts.max_local_density = opts.max_local_density;
    dyn_opts.field_port = opts.field_port;
    const auto dyn_res = runDynamicMultiGatePhySyn(eval, scale, candidates, dyn_opts);
    res.multigate_commits += dyn_res.committed;
    res.commits += dyn_res.committed;
    res.reclaimed_insts += dyn_res.reclaimed_insts;
    res.reclaimed_area_um2 += dyn_res.reclaimed_area_um2;
    // Reconcile `live_std_area_dbu2` and `res.net_area_delta_um2` with the post-dynamic netlist
    // so downstream stages (e.g. BonnLogic area accounting) never read stale area deltas!
    double post_dyn_std_area_dbu2 = 0.0;
    for (ieco::InstId iid = 0; iid < design.numInstSlots(); ++iid) {
      if (!design.isInstAlive(iid)) continue;
      const auto mid = design.instMaster(iid);
      if (mid != ieco::kInvalidId && design.isMasterCore(mid)) {
        post_dyn_std_area_dbu2 += static_cast<double>(design.masterSize(mid).area());
      }
    }
    res.net_area_delta_um2 += (post_dyn_std_area_dbu2 - live_std_area_dbu2) * dbu2_to_um2;
    live_std_area_dbu2 = post_dyn_std_area_dbu2;
    timing.updateIncremental();
    fin = eval.measureAuthoritativeBaseline({}, {});
    res.wns_after_s = fin.global_wns;
    res.tns_after_s = fin.global_tns;
  }

  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (res.xor2_commits > 0u || res.mux4_commits > 0u || res.clone_commits > 0u ||
      res.isolate_commits > 0u || res.parity_tree_commits > 0u ||
      res.multigate_commits > 0u || res.reclaimed_insts > 0u) {
    std::clog << "[iECO-PLACE-BATCH-LOWSTACK-R6] hs=" << res.high_stack_commits
              << " xor3=" << res.xor3_commits << " xor2=" << res.xor2_commits
              << " ptree=" << res.parity_tree_commits
              << " mux4=" << res.mux4_commits << " clone=" << res.clone_commits
              << " iso=" << res.isolate_commits
              << " mg=" << res.multigate_commits << " reclaim=" << res.reclaimed_insts << "("
              << res.reclaimed_area_um2 << "um2) total=" << res.commits
              << " waves=" << res.waves_run << " util=" << (currentUtil() * 100.0) << "%"
              << std::endl;
  }
  return res;
}

BatchedLowStackResult runPostCtsWaveResyn(analysis::LocalConeEvaluator& eval,
                                          const analysis::TechDesignScale& scale,
                                          const CellCandidates& candidates, double max_utilization,
                                          float hold_margin_s,
                                          const analysis::PhysicalFieldPort* field_port) {
  BatchedLowStackOptions opts;
  opts.max_waves = 0;  // convergence-driven
  opts.max_gates_per_wave = 32;
  opts.max_commits = 0;
  opts.max_abacus_disp_rows = 12;
  opts.max_local_density = 0.96;
  opts.max_utilization = max_utilization;
  opts.check_hold = eval.timing().hasDualCorner();
  opts.hold_margin_s = hold_margin_s;
  opts.slack_band_fraction = 0.30f;
  opts.min_pred_gain_ps = 0.0;  // Liberty-calibrated 0.15 * d_fo4 (drop fixed 10ps cliff!)
  opts.symmetric_best_drive_ref = true;
  opts.enable_fanout_cloning = true;
  opts.enable_asymmetric_xor2 = true;
  opts.enable_mux4_decomp = true;
  opts.enable_self_funding_reclaim = true;
  opts.enable_multigate_physyn = true;
  opts.convergence_driven = true;
  opts.max_wall_seconds = 0.0;
  opts.field_port = field_port;
  return runBatchedLowStackDecomposer(eval, scale, candidates, opts);
}

}  // namespace ecc_placeopt::opt
