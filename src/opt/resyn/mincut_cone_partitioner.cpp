// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/resyn/mincut_cone_partitioner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::opt {
namespace {

// =============================================================================
// 1. Exact 64-bit Dinic Max-Flow / Min-Cut Solver
// =============================================================================

class DinicGraph {
 public:
  struct Edge {
    int32_t to = 0;
    int32_t rev = 0;
    int64_t cap = 0;
  };

  explicit DinicGraph(int32_t n) : adj_(n), level_(n, -1), ptr_(n, 0) {}

  void addEdge(int32_t u, int32_t v, int64_t cap) {
    if (cap <= 0 || u == v) return;
    Edge a{v, static_cast<int32_t>(adj_[v].size()), cap};
    Edge b{u, static_cast<int32_t>(adj_[u].size()), 0};
    adj_[u].push_back(a);
    adj_[v].push_back(b);
  }

  int64_t maxFlow(int32_t s, int32_t t, int64_t inf_limit) {
    int64_t flow = 0;
    while (bfs(s, t)) {
      std::fill(ptr_.begin(), ptr_.end(), 0);
      while (int64_t pushed = dfs(s, t, inf_limit)) {
        if (flow > inf_limit - pushed) return inf_limit;
        flow += pushed;
        if (flow >= inf_limit) return inf_limit;
      }
    }
    return flow;
  }

  std::vector<uint8_t> sourceReachable(int32_t s) const {
    std::vector<uint8_t> vis(adj_.size(), 0);
    std::queue<int32_t> q;
    vis[s] = 1;
    q.push(s);
    while (!q.empty()) {
      const int32_t u = q.front();
      q.pop();
      for (const auto& e : adj_[u]) {
        if (e.cap > 0 && !vis[e.to]) {
          vis[e.to] = 1;
          q.push(e.to);
        }
      }
    }
    return vis;
  }

 private:
  bool bfs(int32_t s, int32_t t) {
    std::fill(level_.begin(), level_.end(), -1);
    std::queue<int32_t> q;
    level_[s] = 0;
    q.push(s);
    while (!q.empty()) {
      const int32_t u = q.front();
      q.pop();
      for (const auto& e : adj_[u]) {
        if (e.cap > 0 && level_[e.to] < 0) {
          level_[e.to] = level_[u] + 1;
          if (e.to == t) return true;
          q.push(e.to);
        }
      }
    }
    return level_[t] >= 0;
  }

  int64_t dfs(int32_t u, int32_t t, int64_t pushed) {
    if (pushed == 0 || u == t) return pushed;
    for (int32_t& cid = ptr_[u]; cid < static_cast<int32_t>(adj_[u].size()); ++cid) {
      auto& e = adj_[u][cid];
      if (e.cap <= 0 || level_[e.to] != level_[u] + 1) continue;
      const int64_t tr = dfs(e.to, t, std::min(pushed, e.cap));
      if (tr > 0) {
        e.cap -= tr;
        adj_[e.to][e.rev].cap += tr;
        return tr;
      }
    }
    return 0;
  }

  std::vector<std::vector<Edge>> adj_;
  std::vector<int32_t> level_;
  std::vector<int32_t> ptr_;
};

// =============================================================================
// 2. DesignView Combinational Graph Helpers
// =============================================================================

bool isPartitionEligibleInst(const ieco::DesignView& design, const ieco::TimingView& timing,
                             ieco::InstId inst, bool allow_removable_hfn = true,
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
  if (!allow_removable_hfn &&
      abc_bridge::isProtectedHfnRepeater(design, timing, inst, /*protect_inv=*/true,
                                         /*protect_buf=*/true)) {
    return false;
  }
  auto isNetProt = [&](ieco::NetId nid) {
    return prot_cache ? prot_cache->isProtected(design, timing, nid)
                      : abc_bridge::isProtectedOrClockOrTristateNet(design, timing, nid);
  };

  ieco::PinId out_pin = ieco::kInvalidId;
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
  const auto rpn = timing.masterOutputFunction(mid, design.pinTermName(out_pin));
  return abc_bridge::allConnectedInputsCoveredByRpn(design, inst, rpn);
}

ieco::NetId getInstOutputNet(const ieco::DesignView& design, ieco::InstId inst) {
  for (ieco::PinId p : design.instPins(inst)) {
    if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
      return design.pinNet(p);
    }
  }
  return ieco::kInvalidId;
}

void computeLiveBoundary(const ieco::DesignView& design, const std::unordered_set<ieco::InstId>& C,
                         std::vector<ieco::NetId>& pis, std::vector<ieco::NetId>& pos,
                         std::vector<ieco::NetId>& internals) {
  pis.clear();
  pos.clear();
  internals.clear();
  std::unordered_map<ieco::NetId, ieco::InstId> drv_map;
  drv_map.reserve(C.size() * 2 + 16);
  for (ieco::InstId v : C) {
    const ieco::NetId onet = getInstOutputNet(design, v);
    if (onet != ieco::kInvalidId) drv_map[onet] = v;
  }
  std::unordered_set<ieco::NetId> pi_set;
  std::unordered_set<ieco::NetId> po_set;
  for (ieco::InstId v : C) {
    for (ieco::PinId p : design.instPins(v)) {
      if (!design.isPinAlive(p)) continue;
      const auto dir = design.pinDir(p);
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) continue;
      if (dir == ieco::PinDir::kInput) {
        if (drv_map.find(nid) == drv_map.end() && pi_set.insert(nid).second) {
          pis.push_back(nid);
        }
      } else if (dir == ieco::PinDir::kOutput) {
        bool ext = false;
        for (ieco::PinId np : design.netPins(nid)) {
          if (!design.isPinAlive(np) || np == p) continue;
          if (design.pinIsIoPort(np) || C.find(design.pinInst(np)) == C.end()) {
            ext = true;
            break;
          }
        }
        if (ext) {
          if (po_set.insert(nid).second) pos.push_back(nid);
        } else {
          internals.push_back(nid);
        }
      }
    }
  }
  std::sort(pis.begin(), pis.end());
  std::sort(pos.begin(), pos.end());
  std::sort(internals.begin(), internals.end());
}

// Keep ONLY weak connected component containing mandatory anchor M.
void keepAnchorConnectedComponent(const ieco::DesignView& design,
                                  const std::unordered_set<ieco::InstId>& M,
                                  std::unordered_set<ieco::InstId>& C) {
  if (M.empty() || C.empty()) return;
  std::unordered_map<ieco::NetId, ieco::InstId> drv;
  for (ieco::InstId v : C) {
    const ieco::NetId onet = getInstOutputNet(design, v);
    if (onet != ieco::kInvalidId) drv[onet] = v;
  }
  std::unordered_map<ieco::InstId, std::vector<ieco::InstId>> undir;
  for (ieco::InstId v : C) {
    for (ieco::PinId p : design.instPins(v)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      auto it = drv.find(design.pinNet(p));
      if (it != drv.end() && it->second != v) {
        undir[v].push_back(it->second);
        undir[it->second].push_back(v);
      }
    }
  }
  std::unordered_set<ieco::InstId> keep;
  std::queue<ieco::InstId> q;
  for (ieco::InstId m : M) {
    if (C.count(m) && keep.insert(m).second) q.push(m);
  }
  while (!q.empty()) {
    const ieco::InstId u = q.front();
    q.pop();
    for (ieco::InstId nb : undir[u]) {
      if (keep.insert(nb).second) q.push(nb);
    }
  }
  C.swap(keep);
}

// Prune dangling nodes in C \ M that do not feed any PO of C.
void pruneDanglingNodes(const ieco::DesignView& design,
                        const std::unordered_set<ieco::InstId>& M,
                        std::unordered_set<ieco::InstId>& C) {
  std::vector<ieco::NetId> pis, pos, internals;
  computeLiveBoundary(design, C, pis, pos, internals);
  std::unordered_map<ieco::NetId, ieco::InstId> drv;
  for (ieco::InstId v : C) {
    const ieco::NetId onet = getInstOutputNet(design, v);
    if (onet != ieco::kInvalidId) drv[onet] = v;
  }
  std::unordered_set<ieco::InstId> live(M.begin(), M.end());
  std::queue<ieco::InstId> q;
  for (ieco::InstId m : M) {
    if (C.count(m)) q.push(m);
  }
  for (ieco::NetId po : pos) {
    auto it = drv.find(po);
    if (it != drv.end() && live.insert(it->second).second) q.push(it->second);
  }
  while (!q.empty()) {
    const ieco::InstId u = q.front();
    q.pop();
    for (ieco::PinId p : design.instPins(u)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      auto it = drv.find(design.pinNet(p));
      if (it != drv.end() && live.insert(it->second).second) q.push(it->second);
    }
  }
  C.swap(live);
}

// Exact bidirectional convexity closure + convex-trimming (preserves mandatory anchor M).
// Always terminates with authoritative global `hasExternalCombinationalReentry` check (Contract S5).
bool tryConvexifyRegion(const ieco::DesignView& design, const ieco::TimingView& timing,
                        const std::unordered_set<ieco::InstId>& M,
                        std::unordered_set<ieco::InstId>& C, uint32_t max_gates,
                        uint32_t max_closure_gates,
                        const std::unordered_set<ieco::InstId>& forbidden) {
  std::vector<ieco::NetId> pis, pos, internals;
  for (int iter = 0; iter < 5; ++iter) {
    if (C.empty()) return false;
    computeLiveBoundary(design, C, pis, pos, internals);
    if (!abc_bridge::hasExternalCombinationalReentry(design, timing, C, pis, pos)) return true;

    std::unordered_set<ieco::NetId> pi_set(pis.begin(), pis.end());
    std::unordered_set<ieco::NetId> po_set(pos.begin(), pos.end());

    // 1) Forward BFS from PO(C) across ALL external combinational gates (matching reentry semantics)
    constexpr size_t kMaxFwdVisit = 32768u;
    std::unordered_set<ieco::InstId> fwd_all;
    std::unordered_set<ieco::NetId> fwd_nets;
    std::queue<ieco::NetId> fq;
    for (ieco::NetId po : pos) {
      if (po != ieco::kInvalidId && design.isNetAlive(po) && fwd_nets.insert(po).second) {
        fq.push(po);
      }
    }
    while (!fq.empty() && fwd_all.size() < kMaxFwdVisit) {
      const ieco::NetId nid = fq.front();
      fq.pop();
      for (ieco::PinId np : design.netPins(nid)) {
        if (!design.isPinAlive(np) || design.pinDir(np) != ieco::PinDir::kInput ||
            design.pinIsIoPort(np)) {
          continue;
        }
        const ieco::InstId ci = design.pinInst(np);
        if (ci == ieco::kInvalidId || !design.isInstAlive(ci)) continue;
        if (C.count(ci) || fwd_all.count(ci)) continue;
        const ieco::MasterId mid = design.instMaster(ci);
        if (!design.isMasterCore(mid) || timing.isMasterSequential(mid) ||
            timing.isMasterClockGating(mid)) {
          continue;
        }
        fwd_all.insert(ci);
        for (ieco::PinId op : design.instPins(ci)) {
          if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
          const ieco::NetId onet = design.pinNet(op);
          if (onet != ieco::kInvalidId && design.isNetAlive(onet) && !design.isClockNet(onet) &&
              !timing.isClockNet(onet) && fwd_nets.insert(onet).second) {
            fq.push(onet);
          }
        }
      }
    }

    std::unordered_set<ieco::NetId> bad_pis;
    bool direct_po_pi = false;
    for (ieco::NetId pi : pis) {
      if (fwd_nets.count(pi)) {
        bad_pis.insert(pi);
        if (po_set.count(pi)) direct_po_pi = true;
      }
    }
    if (bad_pis.empty()) return false;

    // 2) Backward BFS from bad_pis through fwd_all to collect exact bridge_all & bad_pos
    std::unordered_set<ieco::InstId> bridge_all;
    std::unordered_set<ieco::NetId> bad_pos;
    for (ieco::NetId pi : bad_pis) {
      if (po_set.count(pi)) bad_pos.insert(pi);
    }
    std::queue<ieco::InstId> bq;
    for (ieco::NetId pi : bad_pis) {
      const ieco::PinId drv = design.netDriverPin(pi);
      if (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv)) {
        const ieco::InstId di = design.pinInst(drv);
        if (fwd_all.count(di) && bridge_all.insert(di).second) bq.push(di);
      }
    }
    while (!bq.empty()) {
      const ieco::InstId u = bq.front();
      bq.pop();
      for (ieco::PinId p : design.instPins(u)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        const ieco::NetId inet = design.pinNet(p);
        if (inet == ieco::kInvalidId) continue;
        if (po_set.count(inet)) {
          bad_pos.insert(inet);
          continue;
        }
        const ieco::PinId drv = design.netDriverPin(inet);
        if (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv)) {
          const ieco::InstId di = design.pinInst(drv);
          if (fwd_all.count(di) && bridge_all.insert(di).second) bq.push(di);
        }
      }
    }

    // 3) Case A: small all-eligible bridge => absorb directly into C!
    bool can_absorb = !direct_po_pi && !bridge_all.empty() &&
                      bridge_all.size() <= max_closure_gates &&
                      C.size() + bridge_all.size() <= max_gates;
    if (can_absorb) {
      for (ieco::InstId b : bridge_all) {
        if (forbidden.count(b) || !isPartitionEligibleInst(design, timing, b)) {
          can_absorb = false;
          break;
        }
      }
    }
    if (can_absorb) {
      C.insert(bridge_all.begin(), bridge_all.end());
      continue;
    }

    // 4) Case B: large or ineligible bridge => convex-trim the non-anchor offending side of C!
    std::unordered_map<ieco::NetId, ieco::InstId> c_drv;
    std::unordered_map<ieco::InstId, std::vector<ieco::InstId>> c_fwd, c_bwd;
    for (ieco::InstId v : C) {
      const ieco::NetId onet = getInstOutputNet(design, v);
      if (onet != ieco::kInvalidId) c_drv[onet] = v;
    }
    for (ieco::InstId v : C) {
      for (ieco::PinId p : design.instPins(v)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        auto it = c_drv.find(design.pinNet(p));
        if (it != c_drv.end() && it->second != v) {
          c_fwd[it->second].push_back(v);
          c_bwd[v].push_back(it->second);
        }
      }
    }

    std::unordered_set<ieco::InstId> offend_down;
    {
      std::queue<ieco::InstId> dq;
      for (ieco::NetId bpi : bad_pis) {
        for (ieco::PinId np : design.netPins(bpi)) {
          if (!design.isPinAlive(np) || design.pinDir(np) != ieco::PinDir::kInput ||
              design.pinIsIoPort(np)) {
            continue;
          }
          const ieco::InstId ci = design.pinInst(np);
          if (C.count(ci) && offend_down.insert(ci).second) dq.push(ci);
        }
      }
      while (!dq.empty()) {
        const ieco::InstId u = dq.front();
        dq.pop();
        auto it = c_fwd.find(u);
        if (it == c_fwd.end()) continue;
        for (ieco::InstId w : it->second) {
          if (offend_down.insert(w).second) dq.push(w);
        }
      }
    }

    std::unordered_set<ieco::InstId> offend_up;
    {
      std::queue<ieco::InstId> uq;
      for (ieco::NetId bpo : bad_pos) {
        auto it = c_drv.find(bpo);
        if (it != c_drv.end() && offend_up.insert(it->second).second) uq.push(it->second);
      }
      while (!uq.empty()) {
        const ieco::InstId u = uq.front();
        uq.pop();
        auto it = c_bwd.find(u);
        if (it == c_bwd.end()) continue;
        for (ieco::InstId w : it->second) {
          if (offend_up.insert(w).second) uq.push(w);
        }
      }
    }

    auto hitsM = [&](const std::unordered_set<ieco::InstId>& s) {
      for (ieco::InstId v : s) {
        if (M.count(v)) return true;
      }
      return false;
    };
    const bool down_ok = !offend_down.empty() && !hitsM(offend_down);
    const bool up_ok = !offend_up.empty() && !hitsM(offend_up);
    if (!down_ok && !up_ok) return false;

    const auto& victim =
        (down_ok && up_ok) ? ((offend_down.size() <= offend_up.size()) ? offend_down : offend_up)
                           : (down_ok ? offend_down : offend_up);
    for (ieco::InstId v : victim) C.erase(v);
    keepAnchorConnectedComponent(design, M, C);
  }
  computeLiveBoundary(design, C, pis, pos, internals);
  return !C.empty() && !abc_bridge::hasExternalCombinationalReentry(design, timing, C, pis, pos);
}

// Local ratio-improving refinement: absorb adjacent eligible single gates (PI drivers or PO
// exclusive consumers) when delta_B / delta_N < B / N (strictly reduces gamma!) while keeping
// convexity and max_gates intact.
void localGammaRefine(const ieco::DesignView& design, const ieco::TimingView& timing,
                      std::unordered_set<ieco::InstId>& C,
                      const std::unordered_set<ieco::InstId>& forbidden,
                      const MinCutPartitionOptions& opts) {
  std::vector<ieco::NetId> pis, pos, internals;
  computeLiveBoundary(design, C, pis, pos, internals);
  uint64_t cur_B = static_cast<uint64_t>(pis.size() + pos.size());
  uint64_t cur_N = static_cast<uint64_t>(C.size());

  for (uint32_t round = 0; round < opts.max_local_refine_rounds && C.size() < opts.max_gates;
       ++round) {
    std::unordered_set<ieco::InstId> frontier;
    for (ieco::NetId pi : pis) {
      const ieco::PinId drv = design.netDriverPin(pi);
      if (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv)) {
        const ieco::InstId di = design.pinInst(drv);
        if (!C.count(di) && !forbidden.count(di) && isPartitionEligibleInst(design, timing, di)) {
          frontier.insert(di);
        }
      }
    }
    for (ieco::NetId po : pos) {
      for (ieco::PinId np : design.netPins(po)) {
        if (!design.isPinAlive(np) || design.pinDir(np) != ieco::PinDir::kInput ||
            design.pinIsIoPort(np)) {
          continue;
        }
        const ieco::InstId ci = design.pinInst(np);
        if (!C.count(ci) && !forbidden.count(ci) && isPartitionEligibleInst(design, timing, ci)) {
          frontier.insert(ci);
        }
      }
    }

    // Score each frontier gate's exact incremental delta_B (only absorb if delta_B <= 0,
    // which unconditionally satisfies delta_B / 1 < B / N, and verify convexity after batch!).
    std::vector<std::pair<int32_t, ieco::InstId>> gains;
    std::unordered_set<ieco::NetId> pi_set(pis.begin(), pis.end());
    std::unordered_set<ieco::NetId> po_set(pos.begin(), pos.end());

    for (ieco::InstId cand : frontier) {
      int32_t dB = 0;
      const ieco::NetId onet = getInstOutputNet(design, cand);
      // Output net: if it was a PI of C, adding `cand` removes it from PI (-1);
      // if it also has consumers outside C, it becomes a PO (+1).
      const bool was_pi = pi_set.count(onet) != 0;
      if (was_pi) --dB;
      bool has_ext_load = false;
      for (ieco::PinId np : design.netPins(onet)) {
        if (!design.isPinAlive(np) || design.pinDir(np) == ieco::PinDir::kOutput) continue;
        if (design.pinIsIoPort(np) || C.find(design.pinInst(np)) == C.end()) {
          has_ext_load = true;
          break;
        }
      }
      if (has_ext_load) ++dB;

      // Input nets: if an input is already internal or PI or PO of C, check if PO stops being PO!
      std::unordered_set<ieco::NetId> seen_in;
      for (ieco::PinId p : design.instPins(cand)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        const ieco::NetId inet = design.pinNet(p);
        if (inet == ieco::kInvalidId || !seen_in.insert(inet).second) continue;
        if (po_set.count(inet)) {
          // Check if `cand` was the ONLY external consumer of PO `inet`!
          bool other_ext = false;
          for (ieco::PinId np : design.netPins(inet)) {
            if (!design.isPinAlive(np) || design.pinDir(np) == ieco::PinDir::kOutput) continue;
            if (design.pinIsIoPort(np)) {
              other_ext = true;
              break;
            }
            const ieco::InstId li = design.pinInst(np);
            if (li != cand && C.find(li) == C.end()) {
              other_ext = true;
              break;
            }
          }
          if (!other_ext) --dB;
        } else if (!pi_set.count(inet)) {
          // Net not driven by C and not yet a PI => becomes a new PI (+1)
          const ieco::PinId idrv = design.netDriverPin(inet);
          const bool drv_in_c =
              (idrv != ieco::kInvalidId && !design.pinIsIoPort(idrv) && C.count(design.pinInst(idrv)));
          if (!drv_in_c) ++dB;
        }
      }

      // Accept iff dB / 1 < cur_B / cur_N  <==>  dB * cur_N < cur_B (strictly lowers gamma!)
      if (static_cast<int64_t>(dB) * static_cast<int64_t>(cur_N) < static_cast<int64_t>(cur_B)) {
        gains.emplace_back(dB, cand);
      }
    }

    if (gains.empty()) break;
    std::sort(gains.begin(), gains.end());
    uint32_t added = 0;
    const uint32_t batch_cap = std::min<uint32_t>(32u, opts.max_gates - static_cast<uint32_t>(C.size()));
    for (const auto& [dB, cand] : gains) {
      if (added >= batch_cap) break;
      C.insert(cand);
      computeLiveBoundary(design, C, pis, pos, internals);
      if (abc_bridge::hasExternalCombinationalReentry(design, timing, C, pis, pos)) {
        C.erase(cand);
      } else {
        ++added;
      }
    }
    computeLiveBoundary(design, C, pis, pos, internals);
    cur_B = static_cast<uint64_t>(pis.size() + pos.size());
    cur_N = static_cast<uint64_t>(C.size());
    if (added == 0) break;
  }
}

bool finalizeExtractedCone(const ieco::DesignView& design, const ieco::TimingView& timing,
                           const std::unordered_set<ieco::InstId>& C,
                           abc_bridge::ExtractedCone& out_cone) {
  std::vector<ieco::NetId> pis, pos, internals;
  computeLiveBoundary(design, C, pis, pos, internals);
  if (pis.empty() || pos.empty()) return false;
  if (abc_bridge::hasExternalCombinationalReentry(design, timing, C, pis, pos)) return false;

  std::unordered_map<ieco::NetId, ieco::InstId> drv;
  for (ieco::InstId v : C) {
    const ieco::NetId onet = getInstOutputNet(design, v);
    if (onet == ieco::kInvalidId) return false;
    drv[onet] = v;
  }

  std::unordered_map<ieco::InstId, uint32_t> indeg;
  std::unordered_map<ieco::InstId, std::vector<ieco::InstId>> adj;
  for (ieco::InstId v : C) indeg[v] = 0u;
  for (ieco::InstId v : C) {
    std::unordered_set<ieco::InstId> deps;
    for (ieco::PinId p : design.instPins(v)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      auto it = drv.find(design.pinNet(p));
      if (it != drv.end()) {
        if (it->second == v) return false;
        if (deps.insert(it->second).second) {
          adj[it->second].push_back(v);
          ++indeg[v];
        }
      }
    }
  }
  std::vector<ieco::InstId> ready;
  for (const auto& [v, d] : indeg) {
    if (d == 0u) ready.push_back(v);
  }
  std::sort(ready.begin(), ready.end());
  std::queue<ieco::InstId> q;
  for (ieco::InstId r : ready) q.push(r);

  abc_bridge::ExtractedCone cone;
  cone.cone_insts.reserve(C.size());
  while (!q.empty()) {
    const ieco::InstId u = q.front();
    q.pop();
    cone.cone_insts.push_back(u);
    auto& nbrs = adj[u];
    std::sort(nbrs.begin(), nbrs.end());
    for (ieco::InstId v : nbrs) {
      if (--indeg[v] == 0u) q.push(v);
    }
  }
  if (cone.cone_insts.size() != C.size()) return false;

  cone.pi_nets = std::move(pis);
  cone.po_nets = std::move(pos);
  cone.internal_nets = std::move(internals);
  for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
    cone.pi_net_to_idx[cone.pi_nets[i]] = static_cast<uint32_t>(i);
  }
  for (size_t i = 0; i < cone.po_nets.size(); ++i) {
    cone.po_net_to_idx[cone.po_nets[i]] = static_cast<uint32_t>(i);
  }

  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  double sx = 0.0, sy = 0.0;
  for (ieco::InstId v : cone.cone_insts) {
    cone.orig_physical_area_um2 +=
        static_cast<double>(design.masterSize(design.instMaster(v)).area()) * inv_dbu2;
    const auto loc = design.instLocation(v);
    sx += static_cast<double>(loc.x);
    sy += static_cast<double>(loc.y);
  }
  cone.centroid_dbu = {
      static_cast<int32_t>(std::llround(sx / static_cast<double>(cone.cone_insts.size()))),
      static_cast<int32_t>(std::llround(sy / static_cast<double>(cone.cone_insts.size()))),
  };

  // Unified global-reference shifted STA PI arrivals (in ps)
  std::vector<std::pair<double, double>> raw_pi(cone.pi_nets.size(), {0.0, 0.0});
  std::vector<uint8_t> has_pi(cone.pi_nets.size(), 0);
  double min_all = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
    const ieco::PinId dpin = design.netDriverPin(cone.pi_nets[i]);
    if (dpin == ieco::kInvalidId || !design.isPinAlive(dpin)) continue;
    const float ar = timing.pinArrival(dpin, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float af = timing.pinArrival(dpin, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    const bool vr = std::isfinite(ar) && ar > -1e9f && ar < 1e9f;
    const bool vf = std::isfinite(af) && af > -1e9f && af < 1e9f;
    if (vr || vf) {
      const double rps = (vr ? double(ar) : double(af)) * 1e12;
      const double fps = (vf ? double(af) : double(ar)) * 1e12;
      raw_pi[i] = {rps, fps};
      has_pi[i] = 1;
      min_all = std::min({min_all, rps, fps});
    }
  }
  if (std::isfinite(min_all)) {
    cone.pi_arrival_ps.resize(cone.pi_nets.size(), {0.0f, 0.0f});
    for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
      if (has_pi[i]) {
        cone.pi_arrival_ps[i] = {
            static_cast<float>(std::clamp(raw_pi[i].first - min_all, 0.0, 8000.0)),
            static_cast<float>(std::clamp(raw_pi[i].second - min_all, 0.0, 8000.0)),
        };
      }
    }
    cone.has_pi_arrivals = true;
  }

  // Populate PO downstream criticality offsets b_j = max_k R_k - R_j
  // so ABC `if -g` and `SC_Lib` prioritize genuinely critical POs instead of flattening them!
  double max_req_ps = -std::numeric_limits<double>::infinity();
  std::vector<double> po_req_ps(cone.po_nets.size(), 0.0);
  std::vector<uint8_t> po_has_req(cone.po_nets.size(), 0);
  for (size_t j = 0; j < cone.po_nets.size(); ++j) {
    const ieco::PinId dpin = design.netDriverPin(cone.po_nets[j]);
    if (dpin == ieco::kInvalidId || !design.isPinAlive(dpin)) continue;
    const float rr = timing.pinRequired(dpin, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float rf = timing.pinRequired(dpin, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    double rmin = std::numeric_limits<double>::infinity();
    if (std::isfinite(rr) && rr > -1e9f && rr < 1e9f) rmin = std::min(rmin, double(rr) * 1e12);
    if (std::isfinite(rf) && rf > -1e9f && rf < 1e9f) rmin = std::min(rmin, double(rf) * 1e12);
    if (std::isfinite(rmin)) {
      po_req_ps[j] = rmin;
      po_has_req[j] = 1;
      max_req_ps = std::max(max_req_ps, rmin);
    }
  }
  if (std::isfinite(max_req_ps)) {
    cone.po_downstream_ps.resize(cone.po_nets.size(), 0.0f);
    for (size_t j = 0; j < cone.po_nets.size(); ++j) {
      if (po_has_req[j]) {
        cone.po_downstream_ps[j] =
            static_cast<float>(std::clamp(max_req_ps - po_req_ps[j], 0.0, 4000.0));
      }
    }
    cone.has_po_downstream = true;
  }

  out_cone = std::move(cone);
  return true;
}

}  // namespace

// =============================================================================
// Public Standalone Anchored Net-Boundary Dinic Solver
// =============================================================================

AnchoredMinCutResult solveAnchoredNetMinCut(const AnchoredMinCutInput& input) {
  AnchoredMinCutResult res;
  const int32_t N = input.num_nodes;
  if (N <= 0 || static_cast<int32_t>(input.mandatory_inside.size()) != N ||
      static_cast<int32_t>(input.unary_inside_cost.size()) != N) {
    return res;
  }

  // First compute exact overflow-checked INF = 1 + sum of all finite capacities
  constexpr int64_t kMaxSafeFinite = std::numeric_limits<int64_t>::max() / 8;
  int64_t finite_sum = 0;
  auto addFinite = [&](int64_t c) -> bool {
    if (c <= 0) return true;
    if (c > kMaxSafeFinite || finite_sum > kMaxSafeFinite - c) return false;
    finite_sum += c;
    return true;
  };

  int32_t aux_count = 0;
  for (int32_t v = 0; v < N; ++v) {
    if (!input.mandatory_inside[v]) {
      const int64_t h = input.unary_inside_cost[v];
      if (!addFinite(std::abs(h))) return res;
    }
  }
  for (const auto& net : input.nets) {
    if (!net.loads.empty()) {
      if (!addFinite(net.pi_cost)) return res;
      ++aux_count;  // p_e node
    }
    if (net.driver >= 0 && net.driver < N) {
      if (net.has_external_load || !net.loads.empty()) {
        if (!addFinite(net.po_cost)) return res;
        if (!net.has_external_load) ++aux_count;  // q_e node
      }
    }
  }
  const int64_t INF = finite_sum + 1;

  // Vertex layout:
  //   0 .. N-1 : internal combinational gates (x_v = 0 => SRC/outside, x_v = 1 => SNK/inside)
  //   SRC = N
  //   SNK = N + 1
  //   N + 2 .. N + 2 + aux_count - 1 : auxiliary per-net PI (p_e) and PO (q_e) gadget nodes
  const int32_t SRC = N;
  const int32_t SNK = N + 1;
  DinicGraph g(N + 2 + aux_count);

  // Mandatory spine anchors -> SNK (x_v = 1) and unary volume/criticality weights
  for (int32_t v = 0; v < N; ++v) {
    if (input.mandatory_inside[v]) {
      g.addEdge(v, SNK, INF);
    } else {
      const int64_t h = input.unary_inside_cost[v];
      if (h > 0) {
        g.addEdge(SRC, v, h);  // penalize x_v = 1
      } else if (h < 0) {
        g.addEdge(v, SNK, -h);  // reward x_v = 1
      }
    }
  }

  // Exact per-net PI and PO hypergraph gadgets (each unique boundary net counted ONCE!)
  int32_t next_aux = N + 2;
  for (const auto& net : input.nets) {
    const int32_t d_node = (net.driver >= 0 && net.driver < N) ? net.driver : SRC;
    // PI gadget: fires iff driver is in SRC (x_d = 0) AND some load l in U is in SNK (x_l = 1)
    if (!net.loads.empty() && net.pi_cost > 0) {
      const int32_t pe = next_aux++;
      g.addEdge(d_node, pe, net.pi_cost);
      for (int32_t l : net.loads) {
        if (l >= 0 && l < N) g.addEdge(pe, l, INF);
      }
    }
    // PO gadget: fires iff driver is in SNK (x_d = 1) AND some consumer is in SRC (x_l = 0)
    if (net.driver >= 0 && net.driver < N && net.po_cost > 0) {
      if (net.has_external_load) {
        // Already has an external consumer fixed at SRC => cutting driver into SNK ALWAYS pays po_cost!
        g.addEdge(SRC, net.driver, net.po_cost);
      } else if (!net.loads.empty()) {
        const int32_t qe = next_aux++;
        for (int32_t l : net.loads) {
          if (l >= 0 && l < N) g.addEdge(l, qe, INF);
        }
        g.addEdge(qe, net.driver, net.po_cost);
      }
    }
  }

  const int64_t flow = g.maxFlow(SRC, SNK, INF);
  if (flow >= INF) {
    res.feasible = false;
    res.objective_cut = flow;
    return res;
  }

  const auto src_vis = g.sourceReachable(SRC);
  res.in_region.assign(N, 0);
  for (int32_t v = 0; v < N; ++v) {
    res.in_region[v] = src_vis[v] ? 0u : 1u;
    if (input.mandatory_inside[v] && res.in_region[v] == 0u) {
      res.feasible = false;
      return res;
    }
  }

  // Independently verify exact unweighted unique PI and PO net counts!
  int64_t pi_cnt = 0;
  int64_t po_cnt = 0;
  for (const auto& net : input.nets) {
    const bool drv_in = (net.driver >= 0 && net.driver < N && res.in_region[net.driver] != 0);
    bool any_load_in = false;
    bool any_load_out = net.has_external_load;
    for (int32_t l : net.loads) {
      if (l >= 0 && l < N) {
        if (res.in_region[l]) any_load_in = true;
        else any_load_out = true;
      }
    }
    if (!drv_in && any_load_in) ++pi_cnt;
    if (drv_in && any_load_out) ++po_cnt;
  }

  res.feasible = true;
  res.objective_cut = flow;
  res.unique_pi_nets = pi_cnt;
  res.unique_po_nets = po_cnt;
  return res;
}

// =============================================================================
// Public Module B Macro Partitioner (Step B1.1 + B1.2)
// =============================================================================

MinCutPartitionSummary partitionCriticalConesForMidplace(const ieco::DesignView& design,
                                                         const ieco::TimingView& timing,
                                                         const MinCutPartitionOptions& opts) {
  MinCutPartitionSummary summary;
  if (!design.isAttached() || !timing.isAttached()) return summary;

  timing.ensureRequiredsReady();
  const auto paths = timing.findSetupDataPaths(opts.max_seed_paths, /*include_non_violating=*/false);
  summary.paths_considered = static_cast<uint32_t>(paths.size());
  if (paths.empty()) return summary;

  double worst_wns_s = 0.0;
  for (const auto& p : paths) worst_wns_s = std::min(worst_wns_s, p.slack_s);
  if (worst_wns_s >= 0.0) return summary;

  const double eps_ps = std::clamp(opts.epsilon_wns_frac * (-worst_wns_s * 1e12),
                                   opts.epsilon_min_ps, opts.epsilon_max_ps);
  summary.epsilon_ps = eps_ps;
  const double eps_s = eps_ps * 1e-12;

  // Step B1.1: Build endpoint-conditioned epsilon-critical DAG G_eps over top violating endpoints
  abc_bridge::NetProtectionCache part_prot_cache;
  std::unordered_set<ieco::InstId> G_eps;
  std::unordered_map<ieco::InstId, double> inst_urgency;
  std::vector<ieco::PinId> top_eps;
  std::unordered_set<ieco::PinId> ep_seen;
  std::unordered_map<ieco::PinId, double> ep_worst_slack;
  for (const auto& p : paths) {
    if (p.capture_data_pin == ieco::kInvalidId) continue;
    if (ep_seen.insert(p.capture_data_pin).second && top_eps.size() < opts.max_endpoints) {
      top_eps.push_back(p.capture_data_pin);
      ep_worst_slack[p.capture_data_pin] = p.slack_s;
    }
    // Always include every eligible combinational gate on violating SetupDataPaths into G_eps
    for (const auto& arc : p.arcs) {
      if (arc.is_wire || arc.is_clock_to_q) continue;
      const ieco::InstId iid = design.pinInst(arc.to);
      if (iid != ieco::kInvalidId && iid == design.pinInst(arc.from) &&
          isPartitionEligibleInst(design, timing, iid, true, &part_prot_cache)) {
        G_eps.insert(iid);
        const double urg = std::max(0.0, -p.slack_s) / std::max(1e-12, -worst_wns_s);
        inst_urgency[iid] = std::max(inst_urgency[iid], urg);
      }
    }
  }

  // Endpoint-conditioned backward required-time propagation per endpoint e in top_eps
  for (ieco::PinId ep : top_eps) {
    const double s_worst = ep_worst_slack[ep];
    const float rr = timing.pinRequired(ep, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float rf = timing.pinRequired(ep, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    double ep_req = std::numeric_limits<double>::infinity();
    if (std::isfinite(rr) && rr > -1e9f && rr < 1e9f) ep_req = std::min(ep_req, double(rr));
    if (std::isfinite(rf) && rf > -1e9f && rf < 1e9f) ep_req = std::min(ep_req, double(rf));
    if (!std::isfinite(ep_req)) continue;

    std::unordered_map<ieco::PinId, double> req_e;
    req_e[ep] = ep_req;
    std::queue<ieco::PinId> q;
    q.push(ep);
    uint32_t visited_pins = 0;
    while (!q.empty() && visited_pins < 16000u) {
      const ieco::PinId vp = q.front();
      q.pop();
      ++visited_pins;
      const double rv = req_e[vp];
      const auto fanins = timing.pinFaninArcs(vp, ieco::CornerMode::kLate);
      for (const auto& fa : fanins) {
        if (fa.from_pin == ieco::kInvalidId || !design.isPinAlive(fa.from_pin)) continue;
        if (!fa.is_wire && !fa.is_combinational) continue;
        const float ar = timing.pinArrival(fa.from_pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float af = timing.pinArrival(fa.from_pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        double au = -std::numeric_limits<double>::infinity();
        if (std::isfinite(ar) && ar > -1e9f && ar < 1e9f) au = std::max(au, double(ar));
        if (std::isfinite(af) && af > -1e9f && af < 1e9f) au = std::max(au, double(af));
        if (!std::isfinite(au)) continue;
        const double ru_cand = rv - std::max(0.0, static_cast<double>(fa.delay_s));
        const double margin = (ru_cand - au) - s_worst;
        if (margin > eps_s) continue;

        const ieco::InstId ui = design.pinInst(fa.from_pin);
        if (ui != ieco::kInvalidId && !design.pinIsIoPort(fa.from_pin)) {
          if (isPartitionEligibleInst(design, timing, ui, true, &part_prot_cache)) {
            G_eps.insert(ui);
            const double urg = std::clamp(1.0 - margin / std::max(1e-12, eps_s), 0.1, 1.0);
            inst_urgency[ui] = std::max(inst_urgency[ui], urg);
          } else {
            continue;  // stop at sequential/fixed/protected boundary
          }
        }
        auto it = req_e.find(fa.from_pin);
        if (it == req_e.end() || ru_cand < it->second - 1e-13) {
          req_e[fa.from_pin] = ru_cand;
          q.push(fa.from_pin);
        }
      }
    }
  }
  summary.eps_graph_nodes = static_cast<uint32_t>(G_eps.size());

  // Use actual output slack, not just proximity to a path. Cache on the
  // immutable checkpoint. Only bounded convexity closure may cross this band.
  std::unordered_map<ieco::InstId, bool> negative;
  auto critical = [&](ieco::InstId id) {
    auto [it, inserted] = negative.try_emplace(id, false);
    if (inserted) {
      const auto net = getInstOutputNet(design, id);
      if (design.isNetAlive(net)) {
        const auto out = design.netDriverPin(net);
        if (design.isPinAlive(out) && design.pinInst(out) == id) {
          const auto slack = timing.pinWorstSlack(out, ieco::CornerMode::kLate);
          it->second = std::isfinite(slack) && slack < 0 && slack > -1e-3f;
        }
      }
    }
    return it->second;
  };

  // Step B1.2: Per-cluster mutually exclusive spine scheduling + Anchored Net-Boundary Dinic
  std::unordered_set<ieco::InstId> reserved_insts;
  const uint32_t max_seed_scan = std::min<uint32_t>(static_cast<uint32_t>(paths.size()), 32u);

  // If no ordinary mincut survives, retry a bounded critical neighborhood
  // with a shorter mandatory spine. Keep the same convexity and boundary gates.
  const uint32_t extra = opts.critical_only ? std::min(8u, max_seed_scan) : 0;
  for (uint32_t pi = 0; pi < max_seed_scan + extra &&
                        summary.partitions.size() < opts.max_clusters; ++pi) {
    const bool retry = pi >= max_seed_scan;
    if (retry && !summary.partitions.empty()) break;
    const auto cap = retry ? std::min(opts.max_universe_gates, opts.target_gates_hi)
                           : opts.max_universe_gates;
    const auto& path = paths[pi % max_seed_scan];
    if (opts.critical_only && path.slack_s > worst_wns_s + eps_s) continue;
    // Extract maximal contiguous eligible sub-chains along `path.arcs` (splitting whenever an
    // ineligible gate such as ADDF/ADDH/midhfn* occurs so M never straddles an unclosable gap!).
    std::vector<std::vector<ieco::InstId>> segs;
    std::vector<ieco::InstId> cur_seg;
    std::unordered_set<ieco::InstId> cur_seen;
    for (const auto& arc : path.arcs) {
      if (arc.is_wire || arc.is_clock_to_q) continue;
      const ieco::InstId iid = design.pinInst(arc.to);
      if (iid == ieco::kInvalidId || iid != design.pinInst(arc.from) ||
          !isPartitionEligibleInst(design, timing, iid, true, &part_prot_cache) ||
          reserved_insts.count(iid)) {
        if (!cur_seg.empty()) {
          segs.push_back(std::move(cur_seg));
          cur_seg.clear();
          cur_seen.clear();
        }
        continue;
      }
      if (!cur_seg.empty()) {
        const ieco::NetId prev_out = getInstOutputNet(design, cur_seg.back());
        const ieco::NetId cur_in = design.pinNet(arc.from);
        if (prev_out == ieco::kInvalidId || prev_out != cur_in || cur_seen.count(iid)) {
          segs.push_back(std::move(cur_seg));
          cur_seg.clear();
          cur_seen.clear();
        }
      }
      cur_seg.push_back(iid);
      cur_seen.insert(iid);
    }
    if (!cur_seg.empty()) segs.push_back(std::move(cur_seg));

    // Pick longest contiguous eligible sub-chain (prefer downstream on tie)
    std::vector<ieco::InstId> spine_vec;
    for (auto& seg : segs) {
      if (seg.size() >= spine_vec.size()) spine_vec = std::move(seg);
    }
    if (spine_vec.size() < 2u) continue;
    if (retry && spine_vec.size() > 10) {
      spine_vec.erase(spine_vec.begin(), spine_vec.end() - 10);
    }
    if (spine_vec.size() > opts.max_gates) {
      spine_vec.erase(spine_vec.begin(),
                      spine_vec.begin() + static_cast<ptrdiff_t>(spine_vec.size() - opts.max_gates));
    }

    // Ensure M itself is convex-closable (trim via exact monotonic binary search if an external
    // bypass through an ineligible gate straddles spine_vec!)
    auto isSubSpineClosable = [&](size_t a, size_t b) -> bool {
      std::unordered_set<ieco::InstId> msub(spine_vec.begin() + static_cast<ptrdiff_t>(a),
                                            spine_vec.begin() + static_cast<ptrdiff_t>(b + 1));
      std::unordered_set<ieco::InstId> ctest = msub;
      return tryConvexifyRegion(design, timing, msub, ctest, opts.max_gates,
                                opts.max_closure_gates, reserved_insts);
    };
    if (!isSubSpineClosable(0, spine_vec.size() - 1)) {
      const size_t L = spine_vec.size();
      // Longest closable suffix [best_a .. L-1]
      size_t lo = 1, hi = L - 1, best_suf_a = L - 1;
      while (lo <= hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (isSubSpineClosable(mid, L - 1)) {
          best_suf_a = mid;
          if (mid == 0) break;
          hi = mid - 1;
        } else {
          lo = mid + 1;
        }
      }
      // Longest closable prefix [0 .. best_pre_b]
      size_t plo = 0, phi = L - 2, best_pre_b = 0;
      while (plo <= phi) {
        const size_t mid = plo + (phi - plo) / 2;
        if (isSubSpineClosable(0, mid)) {
          best_pre_b = mid;
          plo = mid + 1;
        } else {
          if (mid == 0) break;
          phi = mid - 1;
        }
      }
      const size_t suf_len = L - best_suf_a;
      const size_t pre_len = best_pre_b + 1;
      if (suf_len >= pre_len) {
        spine_vec = std::vector<ieco::InstId>(
            spine_vec.begin() + static_cast<ptrdiff_t>(best_suf_a), spine_vec.end());
      } else {
        spine_vec.resize(pre_len);
      }
      if (spine_vec.size() < 2u) continue;
    }

    std::unordered_set<ieco::InstId> M(spine_vec.begin(), spine_vec.end());

    // Skip if already covered or overlaps an already-emitted cluster (mutually exclusive!)
    bool overlaps = false;
    for (ieco::InstId m : M) {
      if (reserved_insts.count(m)) {
        overlaps = true;
        break;
      }
    }
    if (overlaps) continue;
    if (M.size() > opts.max_gates) continue;

    ++summary.clusters_attempted;

    // Build candidate universe U around M: prioritize G_eps + 2-hop surrounding neighborhood
    std::vector<ieco::InstId> U_vec(spine_vec.begin(), spine_vec.end());
    std::unordered_set<ieco::InstId> U_set(M.begin(), M.end());
    std::queue<std::pair<ieco::InstId, uint32_t>> uq;
    for (ieco::InstId m : spine_vec) uq.push({m, 0u});

    while (!uq.empty() && U_vec.size() < cap) {
      const auto [u, ext_hops] = uq.front();
      uq.pop();
      auto tryAdd = [&](ieco::InstId nb) {
        if (U_vec.size() >= cap) return;
        if (U_set.count(nb) || reserved_insts.count(nb)) return;
        if (!isPartitionEligibleInst(design, timing, nb)) return;
        if (opts.critical_only && !critical(nb)) return;
        const bool in_eps = (G_eps.count(nb) != 0);
        const uint32_t next_ext = in_eps ? 0u : (ext_hops + 1u);
        if (!retry && next_ext > 2u) return;
        U_set.insert(nb);
        U_vec.push_back(nb);
        uq.push({nb, next_ext});
      };
      for (ieco::PinId p : design.instPins(u)) {
        if (!design.isPinAlive(p)) continue;
        const ieco::NetId nid = design.pinNet(p);
        if (abc_bridge::isProtectedOrClockOrTristateNet(design, timing, nid)) continue;
        if (design.pinDir(p) == ieco::PinDir::kInput) {
          const ieco::PinId drv = design.netDriverPin(nid);
          if (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv)) {
            tryAdd(design.pinInst(drv));
          }
        } else if (design.pinDir(p) == ieco::PinDir::kOutput) {
          for (ieco::PinId np : design.netPins(nid)) {
            if (!design.isPinAlive(np) || design.pinDir(np) != ieco::PinDir::kInput ||
                design.pinIsIoPort(np)) {
              continue;
            }
            tryAdd(design.pinInst(np));
          }
        }
      }
    }

    if (U_vec.size() < opts.min_gates) {
      ++summary.rejected_bounds;
      continue;
    }

    // Build hypergraph net list over U_vec using FULL LIVE DesignView connectivity!
    std::unordered_map<ieco::InstId, int32_t> inst_to_idx;
    inst_to_idx.reserve(U_vec.size() * 2 + 16);
    for (size_t i = 0; i < U_vec.size(); ++i) {
      inst_to_idx[U_vec[i]] = static_cast<int32_t>(i);
    }

    std::unordered_set<ieco::NetId> touched_nets;
    for (ieco::InstId u : U_vec) {
      for (ieco::PinId p : design.instPins(u)) {
        if (design.isPinAlive(p)) {
          const ieco::NetId nid = design.pinNet(p);
          if (!abc_bridge::isProtectedOrClockOrTristateNet(design, timing, nid)) {
            touched_nets.insert(nid);
          }
        }
      }
    }

    AnchoredMinCutInput base_cut;
    base_cut.num_nodes = static_cast<int32_t>(U_vec.size());
    base_cut.mandatory_inside.assign(U_vec.size(), 0u);
    for (size_t i = 0; i < U_vec.size(); ++i) {
      if (M.count(U_vec[i])) base_cut.mandatory_inside[i] = 1u;
    }

    // Scale net costs by 100 so integer unary weights have fine 0.01-net resolution
    constexpr int64_t kNetScale = 100;
    base_cut.nets.reserve(touched_nets.size());
    for (ieco::NetId nid : touched_nets) {
      HypergraphNetSpec ns;
      ns.pi_cost = kNetScale;
      ns.po_cost = kNetScale;
      const ieco::PinId drv = design.netDriverPin(nid);
      if (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv)) {
        auto it = inst_to_idx.find(design.pinInst(drv));
        if (it != inst_to_idx.end()) ns.driver = it->second;
      }
      std::unordered_set<int32_t> load_seen;
      for (ieco::PinId np : design.netPins(nid)) {
        if (!design.isPinAlive(np) || np == drv) continue;
        if (design.pinIsIoPort(np)) {
          ns.has_external_load = true;
          continue;
        }
        auto it = inst_to_idx.find(design.pinInst(np));
        if (it != inst_to_idx.end()) {
          if (load_seen.insert(it->second).second) ns.loads.push_back(it->second);
        } else {
          ns.has_external_load = true;
        }
      }
      if (ns.driver >= 0 || !ns.loads.empty()) {
        base_cut.nets.push_back(std::move(ns));
      }
    }

    // Unary volume multiplier lambda sweep (negative encourages growth, positive shrinks!)
    // Followed by 4-step adaptive bisection if adjacent grid points straddle [target_gates_lo, target_gates_hi].
    std::vector<int64_t> lambdas = {-45, -25, -12, -5, 0, 6, 15, 30, 55};
    if (retry) lambdas.insert(lambdas.begin(), {-150, -95, -65});
    bool has_best = false;
    bool has_in_band = false;
    PartitionedCone best_part;
    double best_score = std::numeric_limits<double>::infinity();
    bool saw_gamma_rej = false;
    bool saw_bounds_rej = false;
    bool saw_non_convex = false;
    bool saw_infeas = false;
    std::vector<std::pair<int64_t, uint64_t>> lam_sizes;

    auto evalLambda = [&](int64_t lam) -> uint64_t {
      AnchoredMinCutInput cin = base_cut;
      cin.unary_inside_cost.assign(U_vec.size(), 0);
      for (size_t i = 0; i < U_vec.size(); ++i) {
        if (cin.mandatory_inside[i]) continue;
        const double urg = inst_urgency.count(U_vec[i]) ? inst_urgency[U_vec[i]] : 0.0;
        // h_v = lambda + area_bias - beta * urgency (scaled by kNetScale = 100)
        const int64_t bonus = static_cast<int64_t>(std::llround(18.0 * urg));
        cin.unary_inside_cost[i] = lam - bonus;
      }

      const auto cut = solveAnchoredNetMinCut(cin);
      if (!cut.feasible) {
        saw_infeas = true;
        return 0;
      }

      std::unordered_set<ieco::InstId> C;
      for (size_t i = 0; i < U_vec.size(); ++i) {
        if (cut.in_region[i]) C.insert(U_vec[i]);
      }

      // 7-step post-cut refinement:
      // (1) Keep weak connected component containing M
      keepAnchorConnectedComponent(design, M, C);
      const uint64_t raw_c_size = static_cast<uint64_t>(C.size());
      // (2) Global DesignView external combinational reentry convexity check, bounded closure & convex-trim
      if (!tryConvexifyRegion(design, timing, M, C, opts.max_gates, opts.max_closure_gates,
                              reserved_insts)) {
        saw_non_convex = true;
        return raw_c_size;
      }
      // (3) Prune dangling nodes not contributing to any PO (preserving M)
      pruneDanglingNodes(design, M, C);
      // (4) Local ratio-improving refinement (8..12 rounds)
      if (opts.critical_only) {
        const size_t outside = std::count_if(C.begin(), C.end(), [&](auto id) { return !critical(id); });
        if (outside > opts.max_closure_gates || outside * 10 > C.size()) {
          saw_bounds_rej = true;
          return static_cast<uint64_t>(C.size());
        }
      } else {
        localGammaRefine(design, timing, C, reserved_insts, opts);
      }
      // Re-verify convexity after refinement
      std::vector<ieco::NetId> pis, pos, internals;
      computeLiveBoundary(design, C, pis, pos, internals);
      if (abc_bridge::hasExternalCombinationalReentry(design, timing, C, pis, pos)) {
        saw_non_convex = true;
        return static_cast<uint64_t>(C.size());
      }

      // (5) Hard exact integer feasibility gates
      const uint64_t N_c = static_cast<uint64_t>(C.size());
      const uint64_t n_pi = static_cast<uint64_t>(pis.size());
      const uint64_t n_po = static_cast<uint64_t>(pos.size());
      const uint64_t B_c = n_pi + n_po;
      if (N_c < opts.min_gates || N_c > opts.max_gates || n_pi == 0 || n_pi > opts.max_pi ||
          n_po == 0 || n_po > opts.max_po) {
        saw_bounds_rej = true;
        return N_c;
      }
      // Exact integer check: max_gamma_den * B(C) <= max_gamma_num * N(C) (default: 20*B <= 11*N)
      if (static_cast<uint64_t>(opts.max_gamma_den) * B_c >
          static_cast<uint64_t>(opts.max_gamma_num) * N_c) {
        saw_gamma_rej = true;
        return N_c;
      }

      abc_bridge::ExtractedCone cone;
      if (!finalizeExtractedCone(design, timing, C, cone)) {
        saw_non_convex = true;
        return N_c;
      }

      const double gamma = static_cast<double>(B_c) / static_cast<double>(N_c);
      const bool in_band = (N_c >= opts.target_gates_lo && N_c <= opts.target_gates_hi);
      if (in_band) has_in_band = true;
      // Reward covering actual epsilon-critical urgency alongside low boundary ratio gamma!
      double cov_urg = 0.0;
      for (ieco::InstId v : C) {
        auto it = inst_urgency.find(v);
        if (it != inst_urgency.end()) cov_urg += it->second;
      }
      const double cov_bonus = 0.15 * (cov_urg / std::max(1.0, static_cast<double>(G_eps.size())));
      const double in_band_pen = in_band ? 0.0 : 0.04;
      const double score = gamma + in_band_pen - cov_bonus;
      if (!has_best || score < best_score) {
        has_best = true;
        best_score = score;
        best_part.kind = retry ? "critical-tail" :
                         opts.critical_only ? "critical-mincut" : "anchored-mincut";
        best_part.cluster_index = static_cast<uint32_t>(summary.partitions.size());
        best_part.cone = std::move(cone);
        best_part.spine_gates = static_cast<uint32_t>(M.size());
        best_part.num_gates = static_cast<uint32_t>(N_c);
        best_part.num_pi = static_cast<uint32_t>(n_pi);
        best_part.num_po = static_cast<uint32_t>(n_po);
        best_part.gamma = gamma;
        best_part.worst_slack_s = path.slack_s;
        best_part.convex_verified = true;
      }
      return N_c;
    };

    for (int64_t lam : lambdas) {
      lam_sizes.emplace_back(lam, evalLambda(lam));
    }
    if (!has_in_band) {
      const uint64_t target_mid = (opts.target_gates_lo + opts.target_gates_hi) / 2;
      for (size_t i = 0; i + 1 < lam_sizes.size(); ++i) {
        const uint64_t sz_lo_lam = lam_sizes[i].second;      // smaller lambda -> larger N
        const uint64_t sz_hi_lam = lam_sizes[i + 1].second;  // larger lambda -> smaller N
        if (sz_lo_lam > opts.target_gates_hi && sz_hi_lam < opts.target_gates_lo) {
          int64_t lo = lam_sizes[i].first;
          int64_t hi = lam_sizes[i + 1].first;
          for (int step = 0; step < 4 && hi - lo > 1; ++step) {
            const int64_t mid = lo + (hi - lo) / 2;
            const uint64_t sz_mid = evalLambda(mid);
            if (sz_mid >= opts.target_gates_lo && sz_mid <= opts.target_gates_hi && has_in_band) {
              break;
            }
            if (sz_mid > target_mid) {
              lo = mid;
            } else {
              hi = mid;
            }
          }
          break;
        }
      }
    }

    if (has_best) {
      for (ieco::InstId v : best_part.cone.cone_insts) reserved_insts.insert(v);
      summary.partitions.push_back(std::move(best_part));
    } else {
      if (saw_gamma_rej) ++summary.rejected_gamma;
      else if (saw_non_convex) ++summary.rejected_non_convex;
      else if (saw_bounds_rej) ++summary.rejected_bounds;
      else if (saw_infeas) ++summary.rejected_infeasible_cut;
    }
  }

  // Optional constrained unified whole-cone slot (competes head-to-head against anchored-mincut & C_0).
  // Seeds top violating endpoints within epsilon of WNS (up to 16 endpoints, bounded by
  // whole_cone_max_gates) so chip WNS isn't stranded on a second critical endpoint!
  // Falls back cleanly to the single worst-endpoint whole cone if multi-endpoint closure fails.
  if (opts.enable_whole_cone_slot && !opts.critical_only && !paths.empty()) {
    const double util_0 = analysis::computePlaceableUtilization(design);
    if (util_0 < opts.whole_cone_max_util) {
      auto extractEndpointFanin = [&](ieco::PinId ep,
                                      const std::unordered_set<ieco::InstId>& base_W,
                                      uint32_t max_total_gates, ieco::InstId& out_root,
                                      std::unordered_set<ieco::InstId>& out_delta) -> bool {
        out_root = ieco::kInvalidId;
        out_delta.clear();
        const ieco::NetId ep_net = (ep != ieco::kInvalidId) ? design.pinNet(ep) : ieco::kInvalidId;
        const ieco::PinId drv =
            (ep_net != ieco::kInvalidId) ? design.netDriverPin(ep_net) : ieco::kInvalidId;
        if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) {
          return false;
        }
        const ieco::InstId root = design.pinInst(drv);
        if (!isPartitionEligibleInst(design, timing, root, opts.allow_removable_hfn_repeaters)) {
          return false;
        }
        out_root = root;
        std::queue<ieco::InstId> q;
        if (!base_W.count(root)) {
          if (base_W.size() + 1 > max_total_gates) return false;
          out_delta.insert(root);
          q.push(root);
        }
        while (!q.empty()) {
          const ieco::InstId u = q.front();
          q.pop();
          for (ieco::PinId p : design.instPins(u)) {
            if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
            const ieco::PinId d = design.netDriverPin(design.pinNet(p));
            if (d == ieco::kInvalidId || !design.isPinAlive(d) || design.pinIsIoPort(d)) continue;
            const ieco::InstId di = design.pinInst(d);
            if (base_W.count(di) || out_delta.count(di)) continue;
            if (!isPartitionEligibleInst(design, timing, di, opts.allow_removable_hfn_repeaters)) {
              continue;
            }
            if (base_W.size() + out_delta.size() >= max_total_gates) return false;
            out_delta.insert(di);
            q.push(di);
          }
        }
        return true;
      };

      std::unordered_set<ieco::InstId> W_single;
      std::unordered_set<ieco::InstId> single_anchor;
      ieco::InstId root0 = ieco::kInvalidId;
      if (extractEndpointFanin(paths.front().capture_data_pin, {}, opts.whole_cone_max_gates,
                               root0, W_single) &&
          root0 != ieco::kInvalidId) {
        single_anchor.insert(root0);
      }

      std::unordered_set<ieco::InstId> W_multi = W_single;
      std::unordered_set<ieco::InstId> multi_anchors = single_anchor;
      if (!W_multi.empty()) {
        const uint32_t max_uni_eps = std::min<uint32_t>(static_cast<uint32_t>(top_eps.size()), 16u);
        for (uint32_t ei = 0; ei < max_uni_eps; ++ei) {
          const ieco::PinId ep = top_eps[ei];
          if (ep == paths.front().capture_data_pin) continue;
          const double slk = ep_worst_slack[ep];
          if (slk > worst_wns_s + eps_s) continue;
          ieco::InstId eroot = ieco::kInvalidId;
          std::unordered_set<ieco::InstId> delta;
          if (extractEndpointFanin(ep, W_multi, opts.whole_cone_max_gates, eroot, delta) &&
              eroot != ieco::kInvalidId) {
            W_multi.insert(delta.begin(), delta.end());
            multi_anchors.insert(eroot);
          }
        }
      }

      auto tryEmitWholeCone = [&](std::unordered_set<ieco::InstId> W_cand,
                                  const std::unordered_set<ieco::InstId>& anchors) -> bool {
        if (W_cand.size() < opts.min_gates || anchors.empty()) return false;
        std::unordered_set<ieco::InstId> empty_forb;
        if (!tryConvexifyRegion(design, timing, anchors, W_cand, opts.whole_cone_max_gates,
                                opts.max_closure_gates, empty_forb)) {
          return false;
        }
        if (W_cand.size() < opts.min_gates) return false;
        abc_bridge::ExtractedCone wcone;
        if (!finalizeExtractedCone(design, timing, W_cand, wcone)) return false;
        PartitionedCone pc;
        pc.kind = "whole-cone";
        pc.cluster_index = static_cast<uint32_t>(summary.partitions.size());
        pc.num_gates = static_cast<uint32_t>(wcone.cone_insts.size());
        pc.num_pi = static_cast<uint32_t>(wcone.pi_nets.size());
        pc.num_po = static_cast<uint32_t>(wcone.po_nets.size());
        pc.gamma =
            static_cast<double>(pc.num_pi + pc.num_po) / std::max(1.0, double(pc.num_gates));
        pc.worst_slack_s = paths.front().slack_s;
        pc.convex_verified = true;
        pc.cone = std::move(wcone);
        summary.partitions.push_back(std::move(pc));
        return true;
      };

      if (!tryEmitWholeCone(W_multi, multi_anchors)) {
        (void)tryEmitWholeCone(W_single, single_anchor);
      }
    }
  }

  return summary;
}

}  // namespace ecc_placeopt::opt
