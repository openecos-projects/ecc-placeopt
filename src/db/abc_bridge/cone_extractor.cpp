// SPDX-License-Identifier: MIT
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if ECC_PLACEOPT_HAS_ABC
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wredundant-decls"
#include "misc/util/abc_namespaces.h"
#include "base/abc/abc.h"
#include "base/main/abcapis.h"
#include "base/main/mainInt.h"
#include "map/mio/mio.h"
#pragma GCC diagnostic pop
#endif

namespace ecc_placeopt::abc_bridge {

bool isProtectedHfnRepeater(const ieco::DesignView& design,
                            const ieco::TimingView& timing,
                            ieco::InstId iid,
                            bool protect_inv,
                            bool protect_buf) {
  if (!design.isInstAlive(iid)) return false;
  const ieco::MasterId mid = design.instMaster(iid);
  const bool is_inv = timing.isMasterInverter(mid);
  const bool is_buf = timing.isMasterBuffer(mid);
  if (!is_inv && !is_buf) return false;
  const std::string_view iname = design.instName(iid);
  if (iname.rfind("midhfn", 0) == 0 || iname.rfind("hfn_", 0) == 0 ||
      iname.rfind("uhfn", 0) == 0) {
    return (is_inv && protect_inv) || (is_buf && protect_buf);
  }
  if (protect_buf && (iname.rfind("rd_buf", 0) == 0 || iname.rfind("vg_buf", 0) == 0)) {
    // Protect high-fanout DRV-splitting trees while allowing single/low-fanout
    // point-to-point repeaters inside a logic cone to stay transparent.
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid != ieco::kInvalidId && design.isNetAlive(nid)) {
        const auto npins = design.netPins(nid);
        if (npins.size() > 5u) return true;  // driver + >4 sinks
      }
    }
  }
  return false;
}

namespace {

bool isSupplyPinTerm(std::string_view t) {
  return t == "VDD" || t == "VSS" || t == "VPWR" || t == "VGND" || t == "VNB" || t == "VPB" ||
         t == "VNW" || t == "VPW";
}

bool isEligibleConeInst(const ieco::DesignView& design, const ieco::TimingView& timing,
                        ieco::InstId iid, bool exclude_hfn_inv, bool exclude_hfn_buf,
                        std::string& out_term, std::vector<ieco::LogicTermToken>& out_rpn,
                        NetProtectionCache* prot_cache = nullptr) {
  if (!design.isInstAlive(iid) || design.isInstFixed(iid) || design.isInstDontTouch(iid) ||
      design.isInstProtected(iid)) {
    return false;
  }
  const ieco::MasterId mid = design.instMaster(iid);
  if (!design.isMasterCore(mid) || timing.isMasterSequential(mid) ||
      timing.isMasterClockGating(mid) || timing.isMasterThreeState(mid)) {
    return false;
  }
  if ((exclude_hfn_inv || exclude_hfn_buf) &&
      isProtectedHfnRepeater(design, timing, iid, exclude_hfn_inv, exclude_hfn_buf)) {
    return false;
  }

  int out_cnt = 0;
  for (ieco::PinId p : design.instPins(iid)) {
    if (!design.isPinAlive(p)) continue;
    if (timing.isClockPin(p)) return false;
    const auto dir = design.pinDir(p);
    if (dir == ieco::PinDir::kInout) return false;
    const ieco::NetId nid = design.pinNet(p);
    const bool net_prot =
        (nid != ieco::kInvalidId) &&
        (prot_cache ? prot_cache->isProtected(design, timing, nid)
                    : isProtectedOrClockOrTristateNet(design, timing, nid));
    if (net_prot) {
      return false;
    }
    if (dir == ieco::PinDir::kOutput) {
      ++out_cnt;
      out_term = std::string(design.pinTermName(p));
    }
  }
  if (out_cnt != 1 || out_term.empty()) return false;
  out_rpn = timing.masterOutputFunction(mid, out_term);
  return allConnectedInputsCoveredByRpn(design, iid, out_rpn);
}

/// Returns +1 if `nid` is driven by a single zero-input constant-1 tie cell,
/// -1 if driven by a single zero-input constant-0 tie cell, or 0 otherwise.
int classifyExplicitTieConstantNet(const ieco::DesignView& design,
                                   const ieco::TimingView& timing,
                                   ieco::NetId nid) {
  if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) return 0;
  if (countNetDrivers(design, nid) != 1u) return 0;
  const ieco::PinId drv = design.netDriverPin(nid);
  if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) return 0;
  const ieco::InstId di = design.pinInst(drv);
  if (di == ieco::kInvalidId || !design.isInstAlive(di)) return 0;
  for (ieco::PinId p : design.instPins(di)) {
    if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput) return 0;
  }
  const auto rpn = timing.masterOutputFunction(design.instMaster(di), design.pinTermName(drv));
  if (rpn.size() != 1u) return 0;
  if (rpn[0].op == ieco::LogicTermToken::Op::kOne) return +1;
  if (rpn[0].op == ieco::LogicTermToken::Op::kZero) return -1;
  return 0;
}

std::string formatBoundaryName(const char* prefix, size_t idx) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%s_%06zu", prefix, idx);
  return std::string(buf);
}

}  // namespace

uint32_t countNetDrivers(const ieco::DesignView& design, ieco::NetId nid) {
  if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) return 0u;
  uint32_t cnt = 0u;
  for (ieco::PinId p : design.netPins(nid)) {
    if (!design.isPinAlive(p)) continue;
    const bool is_drv = design.pinIsIoPort(p) ? (design.pinDir(p) == ieco::PinDir::kInput)
                                              : (design.pinDir(p) == ieco::PinDir::kOutput);
    if (is_drv) ++cnt;
  }
  return cnt;
}

bool isProtectedOrClockOrTristateNet(const ieco::DesignView& design,
                                     const ieco::TimingView& timing,
                                     ieco::NetId nid) {
  if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) return true;
  if (design.isClockNet(nid) || timing.isClockNet(nid) || design.isDontTouchNet(nid)) {
    return true;
  }
  uint32_t drv_cnt = 0u;
  for (ieco::PinId np : design.netPins(nid)) {
    if (!design.isPinAlive(np)) continue;
    if (timing.isClockPin(np)) return true;
    const auto dir = design.pinDir(np);
    if (dir == ieco::PinDir::kInout) return true;
    const bool is_drv = design.pinIsIoPort(np) ? (dir == ieco::PinDir::kInput)
                                               : (dir == ieco::PinDir::kOutput);
    if (is_drv) {
      ++drv_cnt;
      if (drv_cnt > 1u) return true;
      if (!design.pinIsIoPort(np)) {
        const ieco::InstId di = design.pinInst(np);
        if (di != ieco::kInvalidId && design.isInstAlive(di) &&
            timing.isMasterThreeState(design.instMaster(di))) {
          return true;
        }
      }
    }
  }
  return false;
}

uint8_t NetProtectionCache::eval(const ieco::DesignView& design, const ieco::TimingView& timing,
                                 ieco::NetId nid) {
  if (nid == ieco::kInvalidId) return 0x3u;  // cached | protected, !single_driver
  const bool in_flat = (static_cast<size_t>(nid) < flat_.size());
  if (in_flat) {
    const uint8_t cur = flat_[static_cast<size_t>(nid)];
    if (cur & 0x1u) return cur;
  } else {
    auto it = sparse_.find(nid);
    if (it != sparse_.end() && (it->second & 0x1u)) return it->second;
  }

  uint8_t flags = 0x1u;  // cached
  if (!design.isNetAlive(nid)) {
    flags |= 0x2u;  // protected
  } else {
    bool prot =
        design.isClockNet(nid) || timing.isClockNet(nid) || design.isDontTouchNet(nid);
    uint32_t drv_cnt = 0u;
    for (ieco::PinId np : design.netPins(nid)) {
      if (!design.isPinAlive(np)) continue;
      if (timing.isClockPin(np)) prot = true;
      const auto dir = design.pinDir(np);
      if (dir == ieco::PinDir::kInout) prot = true;
      const bool is_drv = design.pinIsIoPort(np) ? (dir == ieco::PinDir::kInput)
                                                 : (dir == ieco::PinDir::kOutput);
      if (is_drv) {
        ++drv_cnt;
        if (drv_cnt > 1u) {
          prot = true;
          break;  // protected=true and drv_cnt!=1 are both final!
        }
        if (!prot && !design.pinIsIoPort(np)) {
          const ieco::InstId di = design.pinInst(np);
          if (di != ieco::kInvalidId && design.isInstAlive(di) &&
              timing.isMasterThreeState(design.instMaster(di))) {
            prot = true;
          }
        }
      }
    }
    if (prot) flags |= 0x2u;
    if (drv_cnt == 1u) flags |= 0x4u;
  }

  if (in_flat) {
    flat_[static_cast<size_t>(nid)] = flags;
  } else {
    sparse_[nid] = flags;
  }
  return flags;
}

bool NetProtectionCache::isProtected(const ieco::DesignView& design,
                                     const ieco::TimingView& timing,
                                     ieco::NetId nid) {
  return (eval(design, timing, nid) & 0x2u) != 0u;
}

bool NetProtectionCache::hasSingleDriver(const ieco::DesignView& design,
                                         const ieco::TimingView& timing,
                                         ieco::NetId nid) {
  return (eval(design, timing, nid) & 0x4u) != 0u;
}

bool allConnectedInputsCoveredByRpn(const ieco::DesignView& design,
                                    ieco::InstId inst,
                                    std::span<const ieco::LogicTermToken> rpn) {
  if (rpn.empty() || inst == ieco::kInvalidId || !design.isInstAlive(inst)) return false;
  std::unordered_set<std::string_view> ref_ports;
  ref_ports.reserve(rpn.size());
  for (const auto& tok : rpn) {
    if (tok.op == ieco::LogicTermToken::Op::kPort) {
      ref_ports.insert(tok.port_name);
    }
  }
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    const auto dir = design.pinDir(p);
    if (dir == ieco::PinDir::kInout) return false;
    if (dir != ieco::PinDir::kInput) continue;
    const std::string_view tn = design.pinTermName(p);
    if (isSupplyPinTerm(tn)) continue;
    if (ref_ports.count(tn) == 0u) return false;
  }
  return true;
}

bool hasExternalCombinationalReentry(const ieco::DesignView& design,
                                     const ieco::TimingView& timing,
                                     const std::unordered_set<ieco::InstId>& region,
                                     std::span<const ieco::NetId> pi_nets,
                                     std::span<const ieco::NetId> po_nets) {
  if (pi_nets.empty() || po_nets.empty()) return false;
  std::unordered_set<ieco::NetId> pi_set(pi_nets.begin(), pi_nets.end());
  std::unordered_set<ieco::NetId> visited_nets;
  std::unordered_set<ieco::InstId> visited_insts;
  std::queue<ieco::NetId> q;
  for (ieco::NetId po : po_nets) {
    if (po == ieco::kInvalidId || !design.isNetAlive(po)) continue;
    if (pi_set.count(po) > 0) return true;
    if (visited_nets.insert(po).second) q.push(po);
  }
  while (!q.empty()) {
    const ieco::NetId cur = q.front();
    q.pop();
    for (ieco::PinId p : design.netPins(cur)) {
      if (!design.isPinAlive(p) || design.pinIsIoPort(p)) continue;
      if (design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::InstId inst = design.pinInst(p);
      if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) continue;
      if (region.count(inst) > 0) continue;
      if (!visited_insts.insert(inst).second) continue;
      const ieco::MasterId mid = design.instMaster(inst);
      // Stop ONLY at genuine sequential/clock-gating/non-core barriers; traverse ALL
      // combinational gates (including FIXED/dontTouch/protected/HFN repeaters!).
      if (!design.isMasterCore(mid) || timing.isMasterSequential(mid) ||
          timing.isMasterClockGating(mid)) {
        continue;
      }
      for (ieco::PinId op : design.instPins(inst)) {
        if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
        const ieco::NetId onid = design.pinNet(op);
        if (onid == ieco::kInvalidId || !design.isNetAlive(onid) || design.isClockNet(onid) ||
            timing.isClockNet(onid)) {
          continue;
        }
        if (pi_set.count(onid) > 0) return true;
        if (visited_nets.insert(onid).second) q.push(onid);
      }
    }
  }
  return false;
}

BoundaryManifest buildBoundaryManifest(const ExtractedCone& cone) {
  BoundaryManifest m;
  m.pi_nets = cone.pi_nets;
  m.po_nets = cone.po_nets;
  m.pi_names.reserve(cone.pi_nets.size());
  m.po_names.reserve(cone.po_nets.size());
  for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
    std::string nm = formatBoundaryName("pi", i);
    m.pi_name_to_idx.emplace(nm, static_cast<uint32_t>(i));
    m.pi_names.push_back(std::move(nm));
  }
  for (size_t i = 0; i < cone.po_nets.size(); ++i) {
    std::string nm = formatBoundaryName("po", i);
    m.po_name_to_idx.emplace(nm, static_cast<uint32_t>(i));
    m.po_names.push_back(std::move(nm));
  }
  return m;
}

ExtractedCone collectCombinationalCone(const ieco::DesignView& design,
                                       const ieco::TimingView& timing,
                                       std::span<const ieco::InstId> seed_insts,
                                       const ConeExtractOptions& opts) {
  ExtractedCone cone;
  if (!design.isAttached() || !timing.isAttached() || seed_insts.empty()) return cone;
  auto allowed = [&](ieco::InstId i) { return !opts.allowed_insts || opts.allowed_insts->count(i); };

  auto queryInstLateSlack = [&](ieco::InstId iid, ieco::PinId out_pin) -> float {
    if (opts.inst_slack_override) {
      auto it = opts.inst_slack_override->find(iid);
      if (it != opts.inst_slack_override->end()) return it->second;
    }
    if (out_pin != ieco::kInvalidId && design.isPinAlive(out_pin)) {
      return timing.pinWorstSlack(out_pin, ieco::CornerMode::kLate);
    }
    float best = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.instPins(iid)) {
      if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
        const float s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
        if (std::isfinite(s) && s < best) best = s;
      }
    }
    return best;
  };

  NetProtectionCache local_prot_cache;
  NetProtectionCache* prot_cache =
      opts.net_protection_cache ? opts.net_protection_cache : &local_prot_cache;

  std::unordered_set<ieco::InstId> selected;
  if (opts.filter_fanin_by_slack) {
    // Worst-slack-first localized critical sub-cone expansion: guarantees the complete
    // critical spine from violating endpoints back to launch FFs is extracted before
    // secondary paths, while pruning off-critical side gates cleanly into cone PIs!
    struct QueueNode {
      float slack_s;
      uint32_t depth;
      ieco::InstId inst;
    };
    struct WorstSlackFirst {
      bool operator()(const QueueNode& a, const QueueNode& b) const {
        if (a.slack_s != b.slack_s) return a.slack_s > b.slack_s;
        if (a.depth != b.depth) return a.depth > b.depth;
        return a.inst > b.inst;
      }
    };
    std::priority_queue<QueueNode, std::vector<QueueNode>, WorstSlackFirst> pq;
    for (ieco::InstId sid : seed_insts) {
      std::string ot;
      std::vector<ieco::LogicTermToken> rpn;
      if (allowed(sid) && isEligibleConeInst(design, timing, sid, opts.exclude_hfn_inv_trees,
                             opts.exclude_hfn_buf_trees, ot, rpn, prot_cache) &&
          selected.insert(sid).second) {
        const float sl = queryInstLateSlack(sid, ieco::kInvalidId);
        pq.push({std::isfinite(sl) ? sl : 0.0f, 0u, sid});
      }
    }
    if (selected.empty()) return cone;

    while (!pq.empty() && selected.size() < opts.max_cone_insts) {
      const QueueNode cur = pq.top();
      pq.pop();
      if (cur.depth >= opts.max_fanin_hops) continue;

      for (ieco::PinId p : design.instPins(cur.inst)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        const ieco::NetId nid = design.pinNet(p);
        if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) continue;
        const ieco::PinId drv = design.netDriverPin(nid);
        if (drv == ieco::kInvalidId || design.pinIsIoPort(drv)) continue;
        const ieco::InstId drv_inst = design.pinInst(drv);
        if (drv_inst == ieco::kInvalidId || !allowed(drv_inst) || selected.count(drv_inst)) continue;

        const float drv_slack = queryInstLateSlack(drv_inst, drv);
        if (!std::isfinite(drv_slack) || drv_slack > opts.fanin_max_slack_s) continue;

        std::string ot;
        std::vector<ieco::LogicTermToken> rpn;
        if (!isEligibleConeInst(design, timing, drv_inst, opts.exclude_hfn_inv_trees,
                                opts.exclude_hfn_buf_trees, ot, rpn, prot_cache)) {
          continue;
        }

        if (!opts.allow_multi_output_cone) {
          bool external_sink = false;
          for (ieco::PinId np : design.netPins(nid)) {
            if (np == drv || !design.isPinAlive(np)) continue;
            if (design.pinIsIoPort(np) || selected.count(design.pinInst(np)) == 0) {
              external_sink = true;
              break;
            }
          }
          if (external_sink) continue;
        }

        if (selected.size() < opts.max_cone_insts && selected.insert(drv_inst).second) {
          pq.push({drv_slack, cur.depth + 1u, drv_inst});
        }
      }
    }
  } else {
    std::queue<std::pair<ieco::InstId, uint32_t>> bfs;

    for (ieco::InstId sid : seed_insts) {
      std::string ot;
      std::vector<ieco::LogicTermToken> rpn;
      if (allowed(sid) && isEligibleConeInst(design, timing, sid, opts.exclude_hfn_inv_trees,
                             opts.exclude_hfn_buf_trees, ot, rpn, prot_cache) &&
          selected.insert(sid).second) {
        bfs.push({sid, 0});
      }
    }
    if (selected.empty()) return cone;

    // Backward fanin BFS up to max_fanin_hops / max_cone_insts
    while (!bfs.empty() && selected.size() < opts.max_cone_insts) {
      const auto [cur, depth] = bfs.front();
      bfs.pop();
      if (depth >= opts.max_fanin_hops) continue;

      for (ieco::PinId p : design.instPins(cur)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        const ieco::NetId nid = design.pinNet(p);
        if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) continue;
        const ieco::PinId drv = design.netDriverPin(nid);
        if (drv == ieco::kInvalidId || design.pinIsIoPort(drv)) continue;
        const ieco::InstId drv_inst = design.pinInst(drv);
        if (drv_inst == ieco::kInvalidId || !allowed(drv_inst) || selected.count(drv_inst)) continue;

        std::string ot;
        std::vector<ieco::LogicTermToken> rpn;
        if (!isEligibleConeInst(design, timing, drv_inst, opts.exclude_hfn_inv_trees,
                                opts.exclude_hfn_buf_trees, ot, rpn, prot_cache)) {
          continue;
        }

        if (!opts.allow_multi_output_cone) {
          bool external_sink = false;
          for (ieco::PinId np : design.netPins(nid)) {
            if (np == drv || !design.isPinAlive(np)) continue;
            if (design.pinIsIoPort(np) || selected.count(design.pinInst(np)) == 0) {
              external_sink = true;
              break;
            }
          }
          if (external_sink) continue;
        }

        if (selected.size() < opts.max_cone_insts && selected.insert(drv_inst).second) {
          bfs.push({drv_inst, depth + 1});
        }
      }
    }
  }

  // Topological sort of selected instances (Kahn's algorithm; aborts if cyclic)
  std::unordered_map<ieco::InstId, uint32_t> indeg;
  std::unordered_map<ieco::InstId, std::vector<ieco::InstId>> adj;
  for (ieco::InstId iid : selected) indeg[iid] = 0;

  for (ieco::InstId iid : selected) {
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId) continue;
      const ieco::PinId drv = design.netDriverPin(nid);
      if (drv == ieco::kInvalidId || design.pinIsIoPort(drv)) continue;
      const ieco::InstId di = design.pinInst(drv);
      if (di == iid) {
        // Explicit self-loop rejection (P0-A): never silently ignore self-feedback.
        return {};
      }
      if (selected.count(di) > 0) {
        adj[di].push_back(iid);
        ++indeg[iid];
      }
    }
  }

  std::queue<ieco::InstId> tq;
  for (const auto& [iid, deg] : indeg) {
    if (deg == 0) tq.push(iid);
  }
  while (!tq.empty()) {
    const ieco::InstId u = tq.front();
    tq.pop();
    cone.cone_insts.push_back(u);
    for (ieco::InstId v : adj[u]) {
      if (--indeg[v] == 0) tq.push(v);
    }
  }
  if (cone.cone_insts.size() != selected.size()) {
    // Combinational cycle detected; refuse extraction safely
    return {};
  }

  // Classify PI, PO, and internal nets + compute centroid & physical area
  std::unordered_set<ieco::NetId> cone_driven_nets;
  for (ieco::InstId iid : cone.cone_insts) {
    for (ieco::PinId p : design.instPins(iid)) {
      if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
        const ieco::NetId nid = design.pinNet(p);
        if (nid != ieco::kInvalidId) cone_driven_nets.insert(nid);
      }
    }
  }

  std::unordered_set<ieco::NetId> pi_set;
  std::unordered_set<ieco::NetId> po_set;
  for (ieco::InstId iid : cone.cone_insts) {
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p)) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId) continue;
      if (design.pinDir(p) == ieco::PinDir::kInput) {
        if (cone_driven_nets.count(nid) == 0 && pi_set.insert(nid).second) {
          cone.pi_net_to_idx[nid] = static_cast<uint32_t>(cone.pi_nets.size());
          cone.pi_nets.push_back(nid);
        }
      } else if (design.pinDir(p) == ieco::PinDir::kOutput) {
        bool drives_external = false;
        for (ieco::PinId np : design.netPins(nid)) {
          if (np == p || !design.isPinAlive(np)) continue;
          if (design.pinIsIoPort(np) || selected.count(design.pinInst(np)) == 0) {
            drives_external = true;
            break;
          }
        }
        if (drives_external) {
          if (po_set.insert(nid).second) {
            cone.po_net_to_idx[nid] = static_cast<uint32_t>(cone.po_nets.size());
            cone.po_nets.push_back(nid);
          }
        } else {
          cone.internal_nets.push_back(nid);
        }
      }
    }
  }

  if (cone.pi_nets.size() > opts.max_pi_count || cone.po_nets.empty()) {
    return {};
  }
  // P0-A: verify unique driver on every cone-driven net and non-ambiguous drivers on PIs.
  for (ieco::NetId nid : cone_driven_nets) {
    if (countNetDrivers(design, nid) != 1u) return {};
  }
  for (ieco::NetId nid : cone.pi_nets) {
    if (countNetDrivers(design, nid) > 1u) return {};
  }
  if (opts.require_convex_boundary &&
      hasExternalCombinationalReentry(design, timing, selected, cone.pi_nets, cone.po_nets)) {
    return {};
  }

  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  int64_t sx = 0, sy = 0;
  for (ieco::InstId iid : cone.cone_insts) {
    const auto loc = design.instLocation(iid);
    sx += loc.x;
    sy += loc.y;
    cone.orig_physical_area_um2 +=
        static_cast<double>(design.masterSize(design.instMaster(iid)).area()) * inv_dbu2;
  }
  cone.centroid_dbu = {
      static_cast<int32_t>(sx / static_cast<int64_t>(cone.cone_insts.size())),
      static_cast<int32_t>(sy / static_cast<int64_t>(cone.cone_insts.size()))};

  // Capture relative late PI arrival times (ps) & critical PO downstream offsets (ps)
  // so arrival-aware ABC (`balance`, `if -g -K 6`, `map`, SCL Pareto) puts late-arriving
  // signals (e.g. post-HFN RAM address selects) shallow near POs instead of pushing them
  // deep into symmetric trees built under the false assumption that all PIs arrive at t=0.
  const float max_spread_ps = std::max(100.0f, opts.max_arrival_spread_ps);
  auto isValidTimeS = [](float v) { return std::isfinite(v) && std::abs(v) < 1e-3f; };

  {
    std::vector<std::pair<float, float>> raw_pi_arr(
        cone.pi_nets.size(), {std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::quiet_NaN()});
    std::vector<float> raw_pi_sl(cone.pi_nets.size(), std::numeric_limits<float>::quiet_NaN());
    float min_pi_arr_s = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
      const ieco::NetId nid = cone.pi_nets[i];
      float ar = std::numeric_limits<float>::quiet_NaN();
      float af = std::numeric_limits<float>::quiet_NaN();
      float sl = std::numeric_limits<float>::quiet_NaN();
      if (opts.net_arrival_override) {
        auto it = opts.net_arrival_override->find(nid);
        if (it != opts.net_arrival_override->end()) {
          ar = it->second.first;
          af = it->second.second;
        }
      }
      if (opts.net_req_slack_override) {
        auto it = opts.net_req_slack_override->find(nid);
        if (it != opts.net_req_slack_override->end()) sl = it->second.second;
      }
      if (!isValidTimeS(ar) && !isValidTimeS(af)) {
        const ieco::PinId drv = design.netDriverPin(nid);
        if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
          ar = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
          af = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
          if (!isValidTimeS(sl)) sl = timing.pinWorstSlack(drv, ieco::CornerMode::kLate);
        }
      }
      // Skip unconstrained / async / tie PIs (non-finite slack or arrival).
      const bool ok_r = isValidTimeS(ar);
      const bool ok_f = isValidTimeS(af);
      const bool has_sl = isValidTimeS(sl);
      if ((!ok_r && !ok_f) || !has_sl) continue;
      if (!ok_r) ar = af;
      if (!ok_f) af = ar;
      raw_pi_arr[i] = {ar, af};
      raw_pi_sl[i] = sl;
    }

    // Compute reference `min_pi_arr_s` without letting negative/foreign-phase off-critical
    // PIs manufacture an artificial offset on all critical PIs, while preserving real early
    // side-input arrival differences (e.g. an early +200ps slack side input at 50ps joining
    // a late -100ps slack input at 450ps).
    float min_crit_arr_s = std::numeric_limits<float>::infinity();
    float min_nonneg_all_s = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
      const float ar = raw_pi_arr[i].first;
      const float af = raw_pi_arr[i].second;
      if (!std::isfinite(ar) || !std::isfinite(af)) continue;
      const float lo = std::min(ar, af);
      if (std::isfinite(raw_pi_sl[i]) && raw_pi_sl[i] <= 100e-12f) {
        min_crit_arr_s = std::min(min_crit_arr_s, lo);
      }
      if (lo >= 0.0f) {
        min_nonneg_all_s = std::min(min_nonneg_all_s, lo);
      }
    }
    if (std::isfinite(min_crit_arr_s)) {
      min_pi_arr_s = std::isfinite(min_nonneg_all_s) ? std::min(min_crit_arr_s, min_nonneg_all_s)
                                                     : min_crit_arr_s;
    }

    cone.pi_arrival_ps.assign(cone.pi_nets.size(), {0.0f, 0.0f});
    if (std::isfinite(min_pi_arr_s)) {
      float max_rel_ps = 0.0f;
      for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
        const float ar = raw_pi_arr[i].first;
        const float af = raw_pi_arr[i].second;
        if (!std::isfinite(ar) || !std::isfinite(af)) continue;
        // Ignore strictly off-critical PIs (slack > +100ps) so non-critical / different-phase
        // side inputs never pose as fake late bottlenecks inside ABC.
        if (std::isfinite(raw_pi_sl[i]) && raw_pi_sl[i] > 100e-12f) continue;
        const float rr = std::clamp((ar - min_pi_arr_s) * 1e12f, 0.0f, max_spread_ps);
        const float rf = std::clamp((af - min_pi_arr_s) * 1e12f, 0.0f, max_spread_ps);
        cone.pi_arrival_ps[i] = {rr, rf};
        max_rel_ps = std::max(max_rel_ps, std::max(rr, rf));
      }
      cone.has_pi_arrivals = (max_rel_ps >= 1.0f);
    }
  }

  {
    std::vector<float> raw_po_req(cone.po_nets.size(), std::numeric_limits<float>::quiet_NaN());
    std::vector<float> raw_po_sl(cone.po_nets.size(), std::numeric_limits<float>::quiet_NaN());
    float worst_po_sl = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < cone.po_nets.size(); ++i) {
      const ieco::NetId nid = cone.po_nets[i];
      float req = std::numeric_limits<float>::quiet_NaN();
      float sl = std::numeric_limits<float>::quiet_NaN();
      if (opts.net_req_slack_override) {
        auto it = opts.net_req_slack_override->find(nid);
        if (it != opts.net_req_slack_override->end()) {
          req = it->second.first;
          sl = it->second.second;
        }
      }
      if (!isValidTimeS(req) || !isValidTimeS(sl)) {
        const ieco::PinId drv = design.netDriverPin(nid);
        if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
          const float rr = timing.pinRequired(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
          const float rf = timing.pinRequired(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
          if (isValidTimeS(rr) && isValidTimeS(rf)) req = std::min(rr, rf);
          else if (isValidTimeS(rr)) req = rr;
          else if (isValidTimeS(rf)) req = rf;
          sl = timing.pinWorstSlack(drv, ieco::CornerMode::kLate);
        }
      }
      if (!isValidTimeS(req) || !isValidTimeS(sl)) continue;
      raw_po_req[i] = req;
      raw_po_sl[i] = sl;
      worst_po_sl = std::min(worst_po_sl, sl);
    }

    cone.po_downstream_ps.assign(cone.po_nets.size(), 0.0f);
    if (std::isfinite(worst_po_sl)) {
      // Only compute downstream required-time offsets across POs near the critical band so
      // unrelated slow-clock POs with huge positive slack never inflate `req_ref_s`.
      const float crit_band_sl = std::max(0.0f, worst_po_sl + 0.5e-9f);
      float req_ref_s = -std::numeric_limits<float>::infinity();
      for (size_t i = 0; i < cone.po_nets.size(); ++i) {
        if (std::isfinite(raw_po_req[i]) && raw_po_sl[i] <= crit_band_sl) {
          req_ref_s = std::max(req_ref_s, raw_po_req[i]);
        }
      }
      if (std::isfinite(req_ref_s)) {
        float max_down_ps = 0.0f;
        for (size_t i = 0; i < cone.po_nets.size(); ++i) {
          if (std::isfinite(raw_po_req[i]) && raw_po_sl[i] <= crit_band_sl) {
            const float down_ps =
                std::clamp((req_ref_s - raw_po_req[i]) * 1e12f, 0.0f, max_spread_ps);
            cone.po_downstream_ps[i] = down_ps;
            max_down_ps = std::max(max_down_ps, down_ps);
          }
        }
        cone.has_po_downstream = (max_down_ps >= 1.0f);
      }
    }
  }

  return cone;
}

void applyConePiArrivalsToAbcNtkLocked(abc::Abc_Ntk_t* ntk,
                                       const ExtractedCone& cone,
                                       float and_gate_delay_ps,
                                       bool update_ci_levels,
                                       float po_ref_target_ps) {
#if !ECC_PLACEOPT_HAS_ABC
  (void)ntk;
  (void)cone;
  (void)and_gate_delay_ps;
  (void)update_ci_levels;
  (void)po_ref_target_ps;
#else
  const bool apply_pi = cone.has_pi_arrivals && !cone.pi_arrival_ps.empty();
  const bool apply_po = (po_ref_target_ps > 1.0f) && cone.has_po_downstream &&
                        !cone.po_downstream_ps.empty();
  // Reset a pre-existing timing manager as well. An IF-only PO target
  // must never survive into map -D, even for a cone with all PI offsets zero.
  if (!ntk || (!apply_pi && !apply_po && !ntk->pManTime)) return;
  float and_ps = and_gate_delay_ps;
  if (and_ps <= 1.0f) {
    if (void* pLibGen = abc::Abc_FrameReadLibGen()) {
      const float lib_and =
          abc::Mio_LibraryReadDelayAigNode(static_cast<abc::Mio_Library_t*>(pLibGen));
      if (std::isfinite(lib_and) && lib_and > 1.0f) and_ps = lib_and;
    }
  }
  if (and_ps <= 1.0f) and_ps = 25.0f;  // ~1 fast 2-input stage fallback (ps)
  ntk->AndGateDelay = and_ps;

  abc::Abc_NtkTimeSetDefaultArrival(ntk, 0.0f, 0.0f);
  abc::Abc_NtkTimeSetDefaultRequired(ntk, apply_po ? po_ref_target_ps : 0.0f,
                                     apply_po ? po_ref_target_ps : 0.0f);
  abc::Abc_NtkTimeInitialize(ntk, nullptr);
  if (apply_pi) {
    abc::Abc_Obj_t* pi = nullptr;
    int idx = 0;
    Abc_NtkForEachCi(ntk, pi, idx) {
      if (static_cast<size_t>(idx) >= cone.pi_arrival_ps.size()) break;
      const float ar = std::max(0.0f, cone.pi_arrival_ps[static_cast<size_t>(idx)].first);
      const float af = std::max(0.0f, cone.pi_arrival_ps[static_cast<size_t>(idx)].second);
      abc::Abc_NtkTimeSetArrival(ntk, abc::Abc_ObjId(pi), ar, af);
    }
  }
  if (apply_po) {
    abc::Abc_Obj_t* po = nullptr;
    int idx = 0;
    Abc_NtkForEachCo(ntk, po, idx) {
      if (static_cast<size_t>(idx) >= cone.po_downstream_ps.size()) break;
      const float down = std::max(0.0f, cone.po_downstream_ps[static_cast<size_t>(idx)]);
      const float req = std::max(1.0f, po_ref_target_ps - down);
      abc::Abc_NtkTimeSetRequired(ntk, abc::Abc_ObjId(po), req, req);
    }
  }
  if (update_ci_levels) {
    (void)abc::Abc_NtkLevel(ntk);
  }
#endif
}

abc::Abc_Ntk_t* extractConeToAbcAigLocked(const ieco::DesignView& design,
                                          const ieco::TimingView& timing,
                                          const ExtractedCone& cone) {
#if !ECC_PLACEOPT_HAS_ABC
  (void)design;
  (void)timing;
  (void)cone;
  return nullptr;
#else
  if (!cone.valid()) return nullptr;

  abc::Abc_Ntk_t* ntk = abc::Abc_NtkAlloc(abc::ABC_NTK_STRASH, abc::ABC_FUNC_AIG, 1);
  if (!ntk) return nullptr;
  ntk->pName = abc::Extra_UtilStrsav("ieco_cone");

  auto* aig = static_cast<abc::Abc_Aig_t*>(ntk->pManFunc);
  std::unordered_map<ieco::NetId, abc::Abc_Obj_t*> net_to_aig;

  // Create PIs using fixed-width zero-padded names immune to ABC lexical strcmp() sorting.
  const BoundaryManifest manifest = buildBoundaryManifest(cone);
  for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
    if (countNetDrivers(design, cone.pi_nets[i]) > 1u) {
      abc::Abc_NtkDelete(ntk);
      return nullptr;
    }
    abc::Abc_Obj_t* pi = abc::Abc_NtkCreatePi(ntk);
    abc::Abc_ObjAssignName(pi, const_cast<char*>(manifest.pi_names[i].c_str()), nullptr);
    net_to_aig[cone.pi_nets[i]] = pi;
  }

  // Evaluate each topologically sorted gate's RPN Boolean formula directly into AIG nodes.
  // P0-A: Fail closed on any unresolved functional input (NEVER fabricate constant 0!).
  for (ieco::InstId iid : cone.cone_insts) {
    if (!design.isInstAlive(iid)) {
      abc::Abc_NtkDelete(ntk);
      return nullptr;
    }
    const ieco::MasterId mid = design.instMaster(iid);
    if (timing.isMasterThreeState(mid)) {
      abc::Abc_NtkDelete(ntk);
      return nullptr;
    }
    std::unordered_map<std::string, abc::Abc_Obj_t*> port_aig;
    ieco::NetId out_net = ieco::kInvalidId;
    std::string out_term;

    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p)) continue;
      if (design.pinDir(p) == ieco::PinDir::kInout) {
        abc::Abc_NtkDelete(ntk);
        return nullptr;
      }
      const ieco::NetId nid = design.pinNet(p);
      const std::string tn(design.pinTermName(p));
      if (design.pinDir(p) == ieco::PinDir::kOutput) {
        if (out_net != ieco::kInvalidId) {
          abc::Abc_NtkDelete(ntk);
          return nullptr;
        }
        out_net = nid;
        out_term = tn;
      } else if (design.pinDir(p) == ieco::PinDir::kInput) {
        auto it = net_to_aig.find(nid);
        if (it != net_to_aig.end()) {
          port_aig[tn] = it->second;
        } else {
          const int tie_val = classifyExplicitTieConstantNet(design, timing, nid);
          if (tie_val > 0) {
            port_aig[tn] = abc::Abc_AigConst1(ntk);
          } else if (tie_val < 0) {
            port_aig[tn] = abc::Abc_ObjNot(abc::Abc_AigConst1(ntk));
          }
          // Otherwise leave port_aig[tn] unbound: if the gate's RPN actually references
          // `tn` (functional input), the kPort check below fails closed cleanly!
        }
      }
    }

    const auto rpn = timing.masterOutputFunction(mid, out_term);
    if (rpn.empty() || out_net == ieco::kInvalidId || countNetDrivers(design, out_net) != 1u ||
        !allConnectedInputsCoveredByRpn(design, iid, rpn)) {
      abc::Abc_NtkDelete(ntk);
      return nullptr;
    }

    std::vector<abc::Abc_Obj_t*> stk;
    stk.reserve(rpn.size());
    for (const auto& tok : rpn) {
      switch (tok.op) {
        case ieco::LogicTermToken::Op::kPort: {
          auto it = port_aig.find(tok.port_name);
          if (it == port_aig.end()) {
            abc::Abc_NtkDelete(ntk);
            return nullptr;
          }
          stk.push_back(it->second);
          break;
        }
        case ieco::LogicTermToken::Op::kOne:
          stk.push_back(abc::Abc_AigConst1(ntk));
          break;
        case ieco::LogicTermToken::Op::kZero:
          stk.push_back(abc::Abc_ObjNot(abc::Abc_AigConst1(ntk)));
          break;
        case ieco::LogicTermToken::Op::kNot: {
          if (stk.empty()) {
            abc::Abc_NtkDelete(ntk);
            return nullptr;
          }
          stk.back() = abc::Abc_ObjNot(stk.back());
          break;
        }
        case ieco::LogicTermToken::Op::kAnd: {
          if (stk.size() < 2) {
            abc::Abc_NtkDelete(ntk);
            return nullptr;
          }
          abc::Abc_Obj_t* b = stk.back();
          stk.pop_back();
          abc::Abc_Obj_t* a = stk.back();
          stk.pop_back();
          stk.push_back(abc::Abc_AigAnd(aig, a, b));
          break;
        }
        case ieco::LogicTermToken::Op::kOr: {
          if (stk.size() < 2) {
            abc::Abc_NtkDelete(ntk);
            return nullptr;
          }
          abc::Abc_Obj_t* b = stk.back();
          stk.pop_back();
          abc::Abc_Obj_t* a = stk.back();
          stk.pop_back();
          stk.push_back(abc::Abc_AigOr(aig, a, b));
          break;
        }
        case ieco::LogicTermToken::Op::kXor: {
          if (stk.size() < 2) {
            abc::Abc_NtkDelete(ntk);
            return nullptr;
          }
          abc::Abc_Obj_t* b = stk.back();
          stk.pop_back();
          abc::Abc_Obj_t* a = stk.back();
          stk.pop_back();
          stk.push_back(abc::Abc_AigXor(aig, a, b));
          break;
        }
        default:
          abc::Abc_NtkDelete(ntk);
          return nullptr;
      }
    }
    if (stk.size() != 1) {
      abc::Abc_NtkDelete(ntk);
      return nullptr;
    }
    net_to_aig[out_net] = stk.back();
  }

  // Create POs with matching fixed-width manifest names.
  for (size_t i = 0; i < cone.po_nets.size(); ++i) {
    abc::Abc_Obj_t* po = abc::Abc_NtkCreatePo(ntk);
    abc::Abc_ObjAssignName(po, const_cast<char*>(manifest.po_names[i].c_str()), nullptr);
    auto it = net_to_aig.find(cone.po_nets[i]);
    if (it == net_to_aig.end()) {
      abc::Abc_NtkDelete(ntk);
      return nullptr;
    }
    abc::Abc_ObjAddFanin(po, it->second);
  }

  abc::Abc_AigCleanup(aig);
  // Attach STA per-PI arrival times AFTER all AIG nodes & POs exist so `pManTime`
  // expands to cover the full `Abc_NtkObjNumMax(ntk)` ID range (including all POs!),
  // then propagate CI/node levels via Abc_NtkLevel for arrival-aware balance/if/map.
  applyConePiArrivalsToAbcNtkLocked(ntk, cone, /*and_gate_delay_ps=*/0.0f,
                                    /*update_ci_levels=*/true);
  if (!abc::Abc_NtkCheck(ntk)) {
    abc::Abc_NtkDelete(ntk);
    return nullptr;
  }
  return ntk;
#endif
}

void deleteAbcNtkLocked(abc::Abc_Ntk_t* ntk) {
#if !ECC_PLACEOPT_HAS_ABC
  (void)ntk;
#else
  if (ntk) abc::Abc_NtkDelete(ntk);
#endif
}

}  // namespace ecc_placeopt::abc_bridge
