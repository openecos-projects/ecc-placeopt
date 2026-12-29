// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/resyn/local_window_resyn.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <mutex>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "ecc_placeopt/opt/resyn/module_a_electrical.hpp"
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"
#include "ecc_placeopt/opt/resyn/and_or_path_restructurer.hpp"
#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::opt {
namespace {

using Clock = std::chrono::steady_clock;

double distManhattanUm(ieco::PointDbu a, ieco::PointDbu b, int dbu_per_um) {
  const double inv = 1.0 / std::max(1, dbu_per_um);
  return (std::abs(static_cast<double>(a.x) - static_cast<double>(b.x)) +
          std::abs(static_cast<double>(a.y) - static_cast<double>(b.y))) *
         inv;
}

int64_t distManhattanDbu(ieco::PointDbu a, ieco::PointDbu b) {
  return std::abs(int64_t(a.x) - int64_t(b.x)) + std::abs(int64_t(a.y) - int64_t(b.y));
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

struct WindowObstacleProjector {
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

  ieco::PointDbu project(ieco::PointDbu p, int32_t cell_w, int32_t cell_h) const {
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
          const int64_t d = distManhattanDbu(c, p);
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

// Single shared eligibility predicate used identically across M, F, T, witnesses, and closure.
bool isWindowEligibleInst(const ieco::DesignView& design, const ieco::TimingView& timing,
                          ieco::InstId inst,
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

ieco::NetId instOutputNet(const ieco::DesignView& design, ieco::InstId inst) {
  for (ieco::PinId p : design.instPins(inst)) {
    if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
      return design.pinNet(p);
    }
  }
  return ieco::kInvalidId;
}

ieco::PointDbu netDriverLoc(const ieco::DesignView& design, ieco::NetId net) {
  const ieco::PinId drv = design.netDriverPin(net);
  if (drv != ieco::kInvalidId && design.isPinAlive(drv)) return design.pinLocation(drv);
  for (ieco::PinId p : design.netPins(net)) {
    if (design.isPinAlive(p)) return design.pinLocation(p);
  }
  return {0, 0};
}

// Compute live (PI, PO, internal) nets directly from DesignView connectivity for a region `W`.
void computeRegionBoundary(const ieco::DesignView& design,
                           const std::unordered_set<ieco::InstId>& W,
                           std::vector<ieco::NetId>& out_pis, std::vector<ieco::NetId>& out_pos,
                           std::vector<ieco::NetId>& out_internal) {
  out_pis.clear();
  out_pos.clear();
  out_internal.clear();

  std::unordered_map<ieco::NetId, ieco::InstId> w_drv;
  for (ieco::InstId iid : W) {
    const ieco::NetId onet = instOutputNet(design, iid);
    if (onet != ieco::kInvalidId) w_drv[onet] = iid;
  }

  std::unordered_set<ieco::NetId> pi_set;
  std::unordered_set<ieco::NetId> po_set;
  for (ieco::InstId iid : W) {
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p)) continue;
      const auto dir = design.pinDir(p);
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) continue;
      if (dir == ieco::PinDir::kInput) {
        if (w_drv.find(nid) == w_drv.end()) {
          if (pi_set.insert(nid).second) out_pis.push_back(nid);
        }
      } else if (dir == ieco::PinDir::kOutput) {
        bool has_ext = false;
        for (ieco::PinId np : design.netPins(nid)) {
          if (!design.isPinAlive(np) || np == p) continue;
          if (design.pinIsIoPort(np)) {
            has_ext = true;
            break;
          }
          const ieco::InstId ci = design.pinInst(np);
          if (ci == ieco::kInvalidId || W.find(ci) == W.end()) {
            has_ext = true;
            break;
          }
        }
        if (has_ext) {
          if (po_set.insert(nid).second) out_pos.push_back(nid);
        } else {
          out_internal.push_back(nid);
        }
      }
    }
  }
  std::sort(out_pis.begin(), out_pis.end());
  std::sort(out_pos.begin(), out_pos.end());
  std::sort(out_internal.begin(), out_internal.end());
}

// Local virtual-center star PCG / barycenter refinement for `MappedCone` nodes
// (keeps every new gate smoothly anchored between its PI drivers and PO external sinks).
void refineMappedConeLocalPcg(const ieco::DesignView& design, const WindowObstacleProjector& proj,
                              const abc_bridge::ExtractedCone& cone, ieco::MappedCone& mapped,
                              int32_t row_h_dbu) {
  const uint32_t n_in = static_cast<uint32_t>(mapped.input_nets.size());
  const uint32_t n_nodes = static_cast<uint32_t>(mapped.nodes.size());
  if (n_nodes == 0) return;

  // Fixed anchor positions for PIs
  std::vector<double> sx(n_in + n_nodes, 0.0), sy(n_in + n_nodes, 0.0);
  for (uint32_t i = 0; i < n_in; ++i) {
    const auto p = netDriverLoc(design, mapped.input_nets[i]);
    sx[i] = static_cast<double>(p.x);
    sy[i] = static_cast<double>(p.y);
  }
  // External sink anchors for each PO signal
  std::unordered_map<uint32_t, std::vector<ieco::PointDbu>> po_sinks;
  std::unordered_set<ieco::InstId> old_set(cone.cone_insts.begin(), cone.cone_insts.end());
  for (size_t oi = 0; oi < mapped.output_nets.size(); ++oi) {
    const uint32_t drv_sig = mapped.output_driver_signals[oi];
    const ieco::NetId onet = mapped.output_nets[oi];
    for (ieco::PinId p : design.netPins(onet)) {
      if (!design.isPinAlive(p)) continue;
      if (design.pinIsIoPort(p) || old_set.find(design.pinInst(p)) == old_set.end()) {
        po_sinks[drv_sig].push_back(design.pinLocation(p));
      }
    }
  }

  // Initialize free nodes at window centroid
  for (uint32_t ni = 0; ni < n_nodes; ++ni) {
    sx[n_in + ni] = static_cast<double>(cone.centroid_dbu.x);
    sy[n_in + ni] = static_cast<double>(cone.centroid_dbu.y);
  }

  // Build fanout adjacency among free signals
  std::vector<std::vector<uint32_t>> fanouts(n_in + n_nodes);
  for (uint32_t ni = 0; ni < n_nodes; ++ni) {
    for (const auto& [pname, sig] : mapped.nodes[ni].input_connections) {
      if (sig < n_in + n_nodes) fanouts[sig].push_back(n_in + ni);
    }
  }

  // 16 Gauss-Seidel / virtual-center star iterations (guaranteed positive diagonal anchoring
  // via tiny anchor weight 0.05 toward cone centroid!)
  const double cx = static_cast<double>(cone.centroid_dbu.x);
  const double cy = static_cast<double>(cone.centroid_dbu.y);
  for (int iter = 0; iter < 16; ++iter) {
    for (uint32_t ni = 0; ni < n_nodes; ++ni) {
      const uint32_t sig = n_in + ni;
      double wx = 0.05 * cx;
      double wy = 0.05 * cy;
      double wsum = 0.05;
      for (const auto& [pname, in_sig] : mapped.nodes[ni].input_connections) {
        if (in_sig < n_in + n_nodes) {
          wx += sx[in_sig];
          wy += sy[in_sig];
          wsum += 1.0;
        }
      }
      for (uint32_t fo_sig : fanouts[sig]) {
        wx += sx[fo_sig];
        wy += sy[fo_sig];
        wsum += 1.0;
      }
      auto it = po_sinks.find(sig);
      if (it != po_sinks.end()) {
        const double po_w = 1.5 / std::max<size_t>(1, it->second.size());
        for (const auto& sp : it->second) {
          wx += po_w * static_cast<double>(sp.x);
          wy += po_w * static_cast<double>(sp.y);
          wsum += po_w;
        }
      }
      sx[sig] = wx / wsum;
      sy[sig] = wy / wsum;
    }
  }

  for (uint32_t ni = 0; ni < n_nodes; ++ni) {
    const auto sz = design.masterSize(mapped.nodes[ni].master);
    const ieco::PointDbu raw{static_cast<int32_t>(std::llround(sx[n_in + ni])),
                             static_cast<int32_t>(std::llround(sy[n_in + ni]))};
    mapped.nodes[ni].location = proj.project(raw, sz.w, std::max(sz.h, row_h_dbu));
  }
}

}  // namespace

// =============================================================================
// Step A2.1: TRETS'11 Witness-Based Compact Reconvergent Convex Window Extractor
// =============================================================================

CompactWindowResult extractCompactReconvergentWindow(const ieco::DesignView& design,
                                                     const ieco::TimingView& timing,
                                                     const analysis::TechDesignScale& scale,
                                                     ieco::InstId pivot_inst,
                                                     const CompactWindowOptions& opts) {
  CompactWindowResult res;
  abc_bridge::NetProtectionCache local_prot_cache;
  if (!isWindowEligibleInst(design, timing, pivot_inst, &local_prot_cache)) {
    res.reject_reason = "ineligible_pivot";
    return res;
  }

  const ieco::PointDbu pivot_loc = design.instLocation(pivot_inst);

  // 1) Bounded exclusive-fanin seed M (<= max_mffc_seed_gates, zero external fanout)
  std::unordered_set<ieco::InstId> M = {pivot_inst};
  {
    std::queue<ieco::InstId> q;
    q.push(pivot_inst);
    while (!q.empty() && M.size() < opts.max_mffc_seed_gates) {
      const ieco::InstId u = q.front();
      q.pop();
      for (ieco::PinId p : design.instPins(u)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        const ieco::NetId inet = design.pinNet(p);
        if (inet == ieco::kInvalidId) continue;
        const ieco::PinId drv = design.netDriverPin(inet);
        if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) continue;
        const ieco::InstId di = design.pinInst(drv);
        if (M.count(di) || !isWindowEligibleInst(design, timing, di, &local_prot_cache)) continue;
        // Exclusive fanin check: every alive consumer of `inet` must already lie in M
        bool exclusive = true;
        for (ieco::PinId np : design.netPins(inet)) {
          if (!design.isPinAlive(np) || np == drv) continue;
          if (design.pinIsIoPort(np) || M.find(design.pinInst(np)) == M.end()) {
            exclusive = false;
            break;
          }
        }
        if (exclusive && M.size() < opts.max_mffc_seed_gates) {
          M.insert(di);
          q.push(di);
        }
      }
    }
  }

  // Safe adaptive spatial radius R = clamp(max(lo, 2 * r_med), lo, hi) with lo <= hi guaranteed
  const int32_t row_h = std::max<int32_t>(1, scale.row_h_dbu);
  const int32_t lo_r = std::max<int32_t>(1, opts.min_radius_rows) * row_h;
  const int32_t hi_r = std::max(lo_r, opts.max_radius_rows * row_h);
  std::vector<int64_t> m_dists;
  m_dists.reserve(M.size());
  for (ieco::InstId mi : M) m_dists.push_back(distManhattanDbu(design.instLocation(mi), pivot_loc));
  std::nth_element(m_dists.begin(), m_dists.begin() + m_dists.size() / 2, m_dists.end());
  const int64_t r_med = m_dists.empty() ? 0 : m_dists[m_dists.size() / 2];
  const int32_t R_dbu = static_cast<int32_t>(
      std::clamp<int64_t>(std::max<int64_t>(lo_r, 2 * r_med), lo_r, hi_r));
  res.radius_dbu = R_dbu;

  auto withinRadius = [&](ieco::InstId iid) -> bool {
    return distManhattanDbu(design.instLocation(iid), pivot_loc) <= static_cast<int64_t>(R_dbu);
  };

  // 2) Constrained TFI set F (<= max_tfi_hops, <= max_tfi_gates, same eligibility + radius)
  std::unordered_set<ieco::InstId> F = {pivot_inst};
  std::unordered_map<ieco::InstId, uint32_t> f_hop;
  f_hop[pivot_inst] = 0;
  {
    std::queue<ieco::InstId> q;
    q.push(pivot_inst);
    while (!q.empty() && F.size() < opts.max_tfi_gates) {
      const ieco::InstId u = q.front();
      q.pop();
      const uint32_t h = f_hop[u];
      if (h >= opts.max_tfi_hops) continue;
      for (ieco::PinId p : design.instPins(u)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        const ieco::NetId inet = design.pinNet(p);
        if (inet == ieco::kInvalidId) continue;
        const ieco::PinId drv = design.netDriverPin(inet);
        if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) continue;
        const ieco::InstId di = design.pinInst(drv);
        if (F.count(di)) continue;
        if (!withinRadius(di) || !isWindowEligibleInst(design, timing, di, &local_prot_cache)) continue;
        if (F.size() >= opts.max_tfi_gates) break;
        F.insert(di);
        f_hop[di] = h + 1;
        q.push(di);
      }
    }
  }

  // External input frontier I0 of F (nets entering F from outside F)
  std::unordered_set<ieco::NetId> f_internal_nets;
  for (ieco::InstId fi : F) {
    const ieco::NetId onet = instOutputNet(design, fi);
    if (onet != ieco::kInvalidId) f_internal_nets.insert(onet);
  }
  std::unordered_set<ieco::NetId> I0;
  for (ieco::InstId fi : F) {
    for (ieco::PinId p : design.instPins(fi)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::NetId inet = design.pinNet(p);
      if (inet != ieco::kInvalidId && f_internal_nets.find(inet) == f_internal_nets.end()) {
        I0.insert(inet);
      }
    }
  }

  // 3) Constrained TFO set T (<= max_tfo_hops, <= max_tfo_gates, same eligibility + radius)
  std::unordered_set<ieco::InstId> T;
  std::unordered_map<ieco::InstId, uint32_t> t_hop;
  std::unordered_map<ieco::InstId, std::vector<ieco::InstId>> t_parents_from_pivot;
  {
    std::queue<std::pair<ieco::InstId, uint32_t>> q;
    q.push({pivot_inst, 0});
    while (!q.empty() && T.size() < opts.max_tfo_gates) {
      const auto [u, h] = q.front();
      q.pop();
      if (h >= opts.max_tfo_hops) continue;
      const ieco::NetId onet = instOutputNet(design, u);
      if (onet == ieco::kInvalidId) continue;
      for (ieco::PinId np : design.netPins(onet)) {
        if (!design.isPinAlive(np) || design.pinDir(np) != ieco::PinDir::kInput ||
            design.pinIsIoPort(np)) {
          continue;
        }
        const ieco::InstId ci = design.pinInst(np);
        if (ci == pivot_inst || F.count(ci)) continue;
        if (!withinRadius(ci) || !isWindowEligibleInst(design, timing, ci, &local_prot_cache)) continue;
        t_parents_from_pivot[ci].push_back(u);
        if (!T.count(ci)) {
          if (T.size() >= opts.max_tfo_gates) break;
          T.insert(ci);
          t_hop[ci] = h + 1;
          q.push({ci, h + 1});
        }
      }
    }
  }

  // 4) TRETS'11 Witness Recollection (exact fix A2-01):
  //    Find reconvergent witness bypasses from T back to F U I0 skipping pivot_inst!
  std::unordered_set<ieco::InstId> T1;
  std::unordered_set<ieco::InstId> witnesses;
  if (!T.empty()) {
    std::unordered_set<ieco::InstId> reconv_joins;
    for (ieco::InstId t_node : T) {
      // Backward BFS from non-(T U {pivot}) input nets of t_node, checking if we hit F or I0
      std::unordered_map<ieco::InstId, ieco::InstId> next_to_t;
      std::queue<std::pair<ieco::InstId, uint32_t>> bq;
      std::vector<ieco::InstId> found_hits;
      bool direct_hit = false;

      for (ieco::PinId p : design.instPins(t_node)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        const ieco::NetId inet = design.pinNet(p);
        if (inet == ieco::kInvalidId) continue;
        const ieco::PinId drv = design.netDriverPin(inet);
        const ieco::InstId di =
            (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv))
                ? design.pinInst(drv)
                : ieco::kInvalidId;
        if (di == pivot_inst || T.count(di)) continue;
        if (I0.count(inet) || (di != ieco::kInvalidId && F.count(di) && di != pivot_inst)) {
          direct_hit = true;
          continue;
        }
        if (di != ieco::kInvalidId && !next_to_t.count(di) &&
            withinRadius(di) && isWindowEligibleInst(design, timing, di, &local_prot_cache)) {
          next_to_t[di] = t_node;
          bq.push({di, 1});
        }
      }

      while (!bq.empty() && next_to_t.size() < opts.max_witness_gates) {
        const auto [u, depth] = bq.front();
        bq.pop();
        if (depth > 4u) continue;
        for (ieco::PinId p : design.instPins(u)) {
          if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
          const ieco::NetId inet = design.pinNet(p);
          if (inet == ieco::kInvalidId) continue;
          const ieco::PinId drv = design.netDriverPin(inet);
          const ieco::InstId di =
              (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv))
                  ? design.pinInst(drv)
                  : ieco::kInvalidId;
          if (di == pivot_inst || T.count(di)) continue;
          if (I0.count(inet) || (di != ieco::kInvalidId && F.count(di) && di != pivot_inst)) {
            found_hits.push_back(u);
            continue;
          }
          if (di != ieco::kInvalidId && !next_to_t.count(di) &&
              withinRadius(di) && isWindowEligibleInst(design, timing, di, &local_prot_cache)) {
            next_to_t[di] = u;
            bq.push({di, depth + 1});
          }
        }
      }

      if (direct_hit || !found_hits.empty()) {
        reconv_joins.insert(t_node);
        // Trace witness chains back to t_node within witness budget
        for (ieco::InstId h_inst : found_hits) {
          ieco::InstId cur = h_inst;
          int guard = 0;
          while (cur != t_node && cur != ieco::kInvalidId && guard++ < 16) {
            if (witnesses.size() < opts.max_witness_gates) {
              witnesses.insert(cur);
            }
            auto it = next_to_t.find(cur);
            if (it == next_to_t.end()) break;
            cur = it->second;
          }
        }
      }
    }

    res.reconvergent_joins = static_cast<uint32_t>(reconv_joins.size());
    res.witness_gates_added = static_cast<uint32_t>(witnesses.size());

    // Keep in T1 ONLY nodes on a forward path from pivot_inst to a reconvergent join!
    std::queue<ieco::InstId> tq;
    for (ieco::InstId j : reconv_joins) {
      if (T1.insert(j).second) tq.push(j);
    }
    while (!tq.empty()) {
      const ieco::InstId cur = tq.front();
      tq.pop();
      auto it = t_parents_from_pivot.find(cur);
      if (it == t_parents_from_pivot.end()) continue;
      for (ieco::InstId par : it->second) {
        if (par != pivot_inst && T.count(par) && T1.insert(par).second) {
          tq.push(par);
        }
      }
    }
  }

  // Build candidate universe U = F U T1 U witnesses, recompute O1 = externalOutputs(T1 U {pivot}),
  // and recollect ONLY live paths reaching O1 inside U!
  std::unordered_set<ieco::InstId> U = F;
  U.insert(T1.begin(), T1.end());
  U.insert(witnesses.begin(), witnesses.end());

  std::unordered_set<ieco::InstId> T1_pivot = T1;
  T1_pivot.insert(pivot_inst);
  std::vector<ieco::InstId> o1_drivers;
  for (ieco::InstId u : T1_pivot) {
    const ieco::NetId onet = instOutputNet(design, u);
    if (onet == ieco::kInvalidId) continue;
    bool is_ext = false;
    for (ieco::PinId np : design.netPins(onet)) {
      if (!design.isPinAlive(np) || design.pinDir(np) == ieco::PinDir::kOutput) continue;
      if (design.pinIsIoPort(np) || T1_pivot.find(design.pinInst(np)) == T1_pivot.end()) {
        is_ext = true;
        break;
      }
    }
    if (is_ext) o1_drivers.push_back(u);
  }
  if (o1_drivers.empty()) o1_drivers.push_back(pivot_inst);

  // Recollect live backward cone from o1_drivers within U, bounded strictly by max_window_gates
  std::unordered_set<ieco::InstId> W;
  {
    std::queue<ieco::InstId> q;
    for (ieco::InstId d : o1_drivers) {
      if (W.size() < opts.max_window_gates && W.insert(d).second) q.push(d);
    }
    while (!q.empty() && W.size() < opts.max_window_gates) {
      const ieco::InstId u = q.front();
      q.pop();
      for (ieco::PinId p : design.instPins(u)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        const ieco::NetId inet = design.pinNet(p);
        if (inet == ieco::kInvalidId) continue;
        const ieco::PinId drv = design.netDriverPin(inet);
        if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) continue;
        const ieco::InstId di = design.pinInst(drv);
        if (U.count(di) && !W.count(di)) {
          if (W.size() >= opts.max_window_gates) break;
          W.insert(di);
          q.push(di);
        }
      }
    }
  }

  // 5) Global DesignView external combinational reentry convexity check (+ optional bounded closure)
  std::vector<ieco::NetId> pis, pos, internals;
  computeRegionBoundary(design, W, pis, pos, internals);

  // If including T1/witnesses inflated PO count above max_po, gracefully fall back to the compact
  // pivot-rooted TFI cone `F` (still checking convexity below!).
  if (pos.size() > opts.max_po && F.size() >= opts.min_window_gates && F.size() < W.size()) {
    std::vector<ieco::NetId> f_pis, f_pos, f_int;
    computeRegionBoundary(design, F, f_pis, f_pos, f_int);
    if (f_pos.size() <= pos.size()) {
      W = F;
      pis = std::move(f_pis);
      pos = std::move(f_pos);
      internals = std::move(f_int);
    }
  }
  // If PO count still exceeds max_po, peel non-pivot boundary PO gates that have external fanouts
  // (preferring outer TFI gates) while preserving |W| >= min_window_gates and pivot_inst.
  for (int peel = 0; peel < 12 && pos.size() > opts.max_po && W.size() > opts.min_window_gates;
       ++peel) {
    std::unordered_set<ieco::NetId> po_set(pos.begin(), pos.end());
    ieco::InstId best_peel = ieco::kInvalidId;
    uint32_t best_hop = 0;
    for (ieco::InstId v : W) {
      if (v == pivot_inst) continue;
      const ieco::NetId onet = instOutputNet(design, v);
      if (onet == ieco::kInvalidId || !po_set.count(onet)) continue;
      const uint32_t h = f_hop.count(v) ? f_hop[v] : 99u;
      if (best_peel == ieco::kInvalidId || h > best_hop) {
        best_peel = v;
        best_hop = h;
      }
    }
    if (best_peel == ieco::kInvalidId) break;
    W.erase(best_peel);
    // Keep only gates in W that still reach some PO (re-prune dangling fanin of peeled gate)
    computeRegionBoundary(design, W, pis, pos, internals);
  }

  if (abc_bridge::hasExternalCombinationalReentry(design, timing, W, pis, pos)) {
    bool closed = false;
    if (opts.allow_convexity_closure && W.size() < opts.max_window_gates) {
      // Try absorbing eligible external combinational gates lying on paths PO -> PI
      std::unordered_set<ieco::NetId> pi_set(pis.begin(), pis.end());
      std::unordered_set<ieco::InstId> fwd_ext;
      std::queue<ieco::NetId> fq;
      std::unordered_set<ieco::NetId> visited_n;
      for (ieco::NetId pn : pos) {
        if (visited_n.insert(pn).second) fq.push(pn);
      }
      while (!fq.empty() && fwd_ext.size() < 64) {
        const ieco::NetId nid = fq.front();
        fq.pop();
        for (ieco::PinId np : design.netPins(nid)) {
          if (!design.isPinAlive(np) || design.pinDir(np) != ieco::PinDir::kInput ||
              design.pinIsIoPort(np)) {
            continue;
          }
          const ieco::InstId ci = design.pinInst(np);
          if (W.count(ci) || fwd_ext.count(ci)) continue;
          if (!isWindowEligibleInst(design, timing, ci, &local_prot_cache)) continue;
          fwd_ext.insert(ci);
          const ieco::NetId onet = instOutputNet(design, ci);
          if (onet != ieco::kInvalidId && visited_n.insert(onet).second) fq.push(onet);
        }
      }
      // Backward from PIs through fwd_ext to find exact external reentry nodes
      std::unordered_set<ieco::InstId> bridge;
      std::queue<ieco::InstId> bq;
      for (ieco::NetId pin_n : pis) {
        const ieco::PinId drv = design.netDriverPin(pin_n);
        if (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv)) {
          const ieco::InstId di = design.pinInst(drv);
          if (fwd_ext.count(di) && bridge.insert(di).second) bq.push(di);
        }
      }
      while (!bq.empty() && bridge.size() < 32) {
        const ieco::InstId u = bq.front();
        bq.pop();
        for (ieco::PinId p : design.instPins(u)) {
          if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
          const ieco::PinId drv = design.netDriverPin(design.pinNet(p));
          if (drv != ieco::kInvalidId && design.isPinAlive(drv) && !design.pinIsIoPort(drv)) {
            const ieco::InstId di = design.pinInst(drv);
            if (fwd_ext.count(di) && bridge.insert(di).second) bq.push(di);
          }
        }
      }
      if (!bridge.empty() && W.size() + bridge.size() <= opts.max_window_gates) {
        W.insert(bridge.begin(), bridge.end());
        res.closure_gates_added = static_cast<uint32_t>(bridge.size());
        computeRegionBoundary(design, W, pis, pos, internals);
        closed = !abc_bridge::hasExternalCombinationalReentry(design, timing, W, pis, pos);
      }
    }
    if (!closed) {
      res.reject_reason = "non_convex_external_reentry";
      return res;
    }
  }

  // 6) Hard boundary & volume gates (6 <= |W| <= 80, 1 <= |PO| <= 4, |PI| <= 24, gamma ceiling)
  if (W.size() < opts.min_window_gates) {
    res.reject_reason = "too_small";
    return res;
  }
  if (W.size() > opts.max_window_gates) {
    res.reject_reason = "too_large";
    return res;
  }
  if (pos.empty() || pos.size() > opts.max_po) {
    res.reject_reason = "po_out_of_bounds";
    return res;
  }
  if (pis.empty() || pis.size() > opts.max_pi) {
    res.reject_reason = "pi_out_of_bounds";
    return res;
  }
  const double gamma =
      static_cast<double>(pis.size() + pos.size()) / static_cast<double>(W.size());
  res.gamma = gamma;
  const double gamma_cap = (W.size() >= 25u) ? opts.max_gamma_large : opts.max_gamma_small;
  if (gamma > gamma_cap + 1e-9) {
    res.reject_reason = "gamma_exceeded";
    return res;
  }

  // 7) Strict Kahn topological sort (explicitly rejects self-loops & internal cycles)
  std::unordered_map<ieco::NetId, ieco::InstId> w_drv;
  for (ieco::InstId iid : W) {
    const ieco::NetId onet = instOutputNet(design, iid);
    if (onet == ieco::kInvalidId) {
      res.reject_reason = "missing_output_net";
      return res;
    }
    w_drv[onet] = iid;
  }
  std::unordered_map<ieco::InstId, uint32_t> indeg;
  std::unordered_map<ieco::InstId, std::vector<ieco::InstId>> adj;
  for (ieco::InstId iid : W) indeg[iid] = 0u;
  for (ieco::InstId iid : W) {
    std::unordered_set<ieco::InstId> deps;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      auto it = w_drv.find(design.pinNet(p));
      if (it != w_drv.end()) {
        if (it->second == iid) {
          res.reject_reason = "self_loop";
          return res;
        }
        if (deps.insert(it->second).second) {
          adj[it->second].push_back(iid);
          ++indeg[iid];
        }
      }
    }
  }
  std::vector<ieco::InstId> ready;
  for (const auto& [iid, d] : indeg) {
    if (d == 0u) ready.push_back(iid);
  }
  std::sort(ready.begin(), ready.end());
  std::queue<ieco::InstId> kq;
  for (ieco::InstId r : ready) kq.push(r);

  abc_bridge::ExtractedCone cone;
  cone.cone_insts.reserve(W.size());
  while (!kq.empty()) {
    const ieco::InstId u = kq.front();
    kq.pop();
    cone.cone_insts.push_back(u);
    auto& nbrs = adj[u];
    std::sort(nbrs.begin(), nbrs.end());
    for (ieco::InstId v : nbrs) {
      if (--indeg[v] == 0u) kq.push(v);
    }
  }
  if (cone.cone_insts.size() != W.size()) {
    res.reject_reason = "internal_cycle";
    return res;
  }

  // Finalize ExtractedCone metadata & unified-reference physical PI arrivals (Step A2.2!)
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
  for (ieco::InstId iid : cone.cone_insts) {
    cone.orig_physical_area_um2 +=
        static_cast<double>(design.masterSize(design.instMaster(iid)).area()) * inv_dbu2;
    const auto loc = design.instLocation(iid);
    sx += static_cast<double>(loc.x);
    sy += static_cast<double>(loc.y);
  }
  cone.centroid_dbu = {
      static_cast<int32_t>(std::llround(sx / static_cast<double>(cone.cone_insts.size()))),
      static_cast<int32_t>(std::llround(sy / static_cast<double>(cone.cone_insts.size()))),
  };

  // Unified reference-shifted physical arrival times (in picoseconds):
  //   hat_A_{i,rho} = A^STA_{i,rho} + s_wire * ||l_i - l_cent||_1
  //   A^rel_{i,rho} = hat_A_{i,rho} - min_{j,sigma} hat_A_{j,sigma}
  // Subtract ONE SINGLE global minimum across all valid PIs (never zero out individual PIs!).
  const double s_wire_ps_per_um = shortWireSlopeSecPerUm(scale, 15.0) * 1e12;
  const int dbu_per_um = std::max(1, design.dbuPerMicron());
  std::vector<std::pair<double, double>> raw_pi_ps(cone.pi_nets.size(), {0.0, 0.0});
  std::vector<uint8_t> pi_has_sta(cone.pi_nets.size(), 0);
  double min_all_ps = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
    const ieco::PinId drv = design.netDriverPin(cone.pi_nets[i]);
    const auto dloc = netDriverLoc(design, cone.pi_nets[i]);
    const double wire_ps = s_wire_ps_per_um * distManhattanUm(dloc, cone.centroid_dbu, dbu_per_um);
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      const float ar = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float af = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const bool vr = std::isfinite(ar) && ar > -1e9f && ar < 1e9f;
      const bool vf = std::isfinite(af) && af > -1e9f && af < 1e9f;
      if (vr || vf) {
        const double r_ps = (vr ? static_cast<double>(ar) * 1e12 : static_cast<double>(af) * 1e12) +
                            wire_ps;
        const double f_ps = (vf ? static_cast<double>(af) * 1e12 : static_cast<double>(ar) * 1e12) +
                            wire_ps;
        raw_pi_ps[i] = {r_ps, f_ps};
        pi_has_sta[i] = 1;
        min_all_ps = std::min({min_all_ps, r_ps, f_ps});
      }
    }
  }
  if (std::isfinite(min_all_ps)) {
    cone.pi_arrival_ps.resize(cone.pi_nets.size(), {0.0f, 0.0f});
    for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
      if (pi_has_sta[i]) {
        const float r_rel = static_cast<float>(std::clamp(raw_pi_ps[i].first - min_all_ps, 0.0, 8000.0));
        const float f_rel = static_cast<float>(std::clamp(raw_pi_ps[i].second - min_all_ps, 0.0, 8000.0));
        cone.pi_arrival_ps[i] = {r_rel, f_rel};
      }
    }
    cone.has_pi_arrivals = true;
  }

  // PO criticality bias b_j = max_k R_k - R_j (in ps)
  double max_req_ps = -std::numeric_limits<double>::infinity();
  std::vector<double> po_req_ps(cone.po_nets.size(), 0.0);
  std::vector<uint8_t> po_has_req(cone.po_nets.size(), 0);
  for (size_t j = 0; j < cone.po_nets.size(); ++j) {
    const ieco::PinId drv = design.netDriverPin(cone.po_nets[j]);
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      const float rr = timing.pinRequired(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float rf = timing.pinRequired(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      double rmin = std::numeric_limits<double>::infinity();
      if (std::isfinite(rr) && rr > -1e9f && rr < 1e9f) rmin = std::min(rmin, double(rr) * 1e12);
      if (std::isfinite(rf) && rf > -1e9f && rf < 1e9f) rmin = std::min(rmin, double(rf) * 1e12);
      if (std::isfinite(rmin)) {
        po_req_ps[j] = rmin;
        po_has_req[j] = 1;
        max_req_ps = std::max(max_req_ps, rmin);
      }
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

  res.cone = std::move(cone);
  res.valid = true;
  return res;
}

// =============================================================================
// Engine A2 Main Driver: Compact Reconvergent Window Restructuring
// =============================================================================

LocalWindowResynResult runLocalWindowResyn(analysis::LocalConeEvaluator& eval,
                                           const analysis::TechDesignScale& scale,
                                           const CellCandidates& candidates,
                                           const LocalWindowResynOptions& opts) {
  LocalWindowResynResult res;
  const auto t0 = Clock::now();

  auto& design = eval.design();
  auto& timing = eval.timing();
  auto* abacus = eval.abacus();
  if (!design.isAttached() || !timing.isAttached() || !abacus || !abacus->active()) {
    return res;
  }

  // Flush any initial pending Abacus moves before freezing baseline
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
      std::vector<ieco::NetId> dn(dirty.begin(), dirty.end());
      eval.refreshLocalNets(dn, /*update_timing=*/true);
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

  // Build in-memory ABC genlib + native 2D NLDM BuiltSclLib once (fastest LVT, stack <= 3)
  abc_bridge::AbcLibraryOptions lib_opts;
  lib_opts.max_stack_depth = 3;
  lib_opts.forbid_complex_gates = true;
  lib_opts.exclude_delay_cells = true;
  lib_opts.respect_dont_use = true;
  lib_opts.fastest_vt_only = true;
  const auto genlib = abc_bridge::buildGenlibFromIeco(design, timing, lib_opts);
  if (genlib.gate_count < 3) {
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
  }
  const auto map_scl = abc_bridge::buildSclLibFromIeco(design, timing, lib_opts);
  abc_bridge::AbcLibraryOptions extract_opts;
  extract_opts.max_stack_depth = 0;
  extract_opts.forbid_complex_gates = false;
  extract_opts.exclude_delay_cells = false;
  extract_opts.respect_dont_use = false;
  extract_opts.fastest_vt_only = false;
  const auto extract_scl = abc_bridge::buildSclLibFromIeco(design, timing, extract_opts);

  WindowObstacleProjector proj;
  proj.build(design);

  const double d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));
  const double and_gate_ps = std::clamp(0.75 * d_fo4 * 1e12, 4.0, 120.0);
  const double dbu2_to_um2 = 1.0 / (double(std::max(1, design.dbuPerMicron())) *
                                    double(std::max(1, design.dbuPerMicron())));
  const int64_t max_disp_dbu =
      static_cast<int64_t>(std::max<int32_t>(1, opts.max_abacus_disp_rows)) *
      static_cast<int64_t>(std::max<int32_t>(1, scale.row_h_dbu));

  std::unordered_set<ieco::InstId> tried_pivots;
  uint32_t cand_seq = 0;

  while (res.commits < opts.max_commits && res.trials_evaluated < opts.max_trials) {
    auto analyzed = analyzeSetupPathsWithNmf(design, timing, scale, opts.max_paths,
                                             opts.allow_non_violating_push);
    if (analyzed.empty()) break;

    // Aggregate all affected endpoints before deduplication. Re-score after a commit.
    const auto electrical = rankElectricalPivots(design, timing, scale, candidates, analyzed);
    res.paths_scanned += static_cast<uint32_t>(analyzed.size());
    struct PivotTask {
      ieco::InstId pivot;
      ieco::PinId capture_pin;
      double score;
    };
    std::vector<PivotTask> pivots;
    abc_bridge::NetProtectionCache round_prot_cache;
    for (const auto& [id, p] : electrical) {
      if (tried_pivots.count(id) ||
          !isWindowEligibleInst(design, timing, id, &round_prot_cache)) {
        continue;
      }
      const auto* ci = candidates.info(design.instMaster(id));
      if (!ci) continue;
      // Intrinsic logic depth matters for light-load parity / MUX paths too.
      const double intrinsic = std::max(0.0, p.arc.derated_delay_s * 1e12 - p.load_penalty_ps);
      const double score = -p.slack_s * 1e12 + p.score_ps + intrinsic * std::log2(1.0 + p.weight);
      pivots.push_back({id, p.endpoint, score});
    }
    if (pivots.empty()) break;
    std::sort(pivots.begin(), pivots.end(), [](const PivotTask& a, const PivotTask& b) {
      return a.score != b.score ? a.score > b.score : a.pivot < b.pivot;
    });

    bool committed_this_round = false;
    for (const auto& pt : pivots) {
      if (res.commits >= opts.max_commits || res.trials_evaluated >= opts.max_trials) break;
      if (!design.isInstAlive(pt.pivot)) continue;
      const std::string pivot_name(design.instName(pt.pivot));
      tried_pivots.insert(pt.pivot);
      ++res.pivots_tried;

      const auto wres = extractCompactReconvergentWindow(design, timing, scale, pt.pivot, opts.window);
      if (!wres.valid) {
        if (wres.reject_reason == "non_convex_external_reentry") ++res.rejected_non_convex;
        else if (wres.reject_reason == "too_small") ++res.rejected_win_small;
        else if (wres.reject_reason == "po_out_of_bounds") ++res.rejected_win_po;
        else if (wres.reject_reason == "pi_out_of_bounds") ++res.rejected_win_pi;
        else if (wres.reject_reason == "gamma_exceeded") ++res.rejected_win_gamma;
        continue;
      }
      ++res.windows_extracted;

      const auto& cone = wres.cone;
      const uint32_t post_cap = std::min<uint32_t>(
          opts.max_post_map_gates,
          static_cast<uint32_t>(cone.cone_insts.size()) +
              static_cast<uint32_t>(std::max<int32_t>(0, opts.max_net_gate_growth)));
      const std::string pfx = "a2_win_" + std::to_string(++cand_seq);

      abc::Abc_Ntk_t* golden_aig = nullptr;
      abc_bridge::DeepParetoGenOptions pgen_opts;
      pgen_opts.and_gate_delay_ps = and_gate_ps;
      pgen_opts.scl_relax_ratios = {opts.d_span_relax_ratio, 0.18};
      pgen_opts.include_min_delay = true;
      pgen_opts.include_area_only = false;
      pgen_opts.max_post_map_gates = post_cap;
      pgen_opts.max_gate_expansion_ratio = 1.40;
      auto cands = abc_bridge::generateAbcDeepParetoCandidates(
          design, timing, genlib, map_scl ? &map_scl : nullptr,
          extract_scl ? &extract_scl : nullptr, cone, pgen_opts, pfx, &golden_aig);
      if (cands.size() > 3u) cands.resize(3u);
      struct GoldenGuard {
        abc::Abc_Ntk_t*& ptr;
        ~GoldenGuard() {
          if (ptr) {
            std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
            abc_bridge::deleteAbcNtkLocked(ptr);
          }
        }
      } gguard{golden_aig};

      if (cands.empty() || !golden_aig) continue;
      res.candidates_mapped += static_cast<uint32_t>(cands.size());

      // Collect watched pins (target capture pin + external fanout pins of all POs) & orig nets
      std::vector<ieco::PinId> watched;
      std::unordered_set<ieco::PinId> w_seen;
      auto addWatch = [&](ieco::PinId p) {
        if (p != ieco::kInvalidId && design.isPinAlive(p) && w_seen.insert(p).second) {
          watched.push_back(p);
        }
      };
      addWatch(pt.capture_pin);
      std::unordered_set<ieco::InstId> W_set(cone.cone_insts.begin(), cone.cone_insts.end());
      for (ieco::NetId pn : cone.po_nets) {
        for (ieco::PinId p : design.netPins(pn)) {
          if (!design.isPinAlive(p)) continue;
          if (design.pinIsIoPort(p) || W_set.find(design.pinInst(p)) == W_set.end()) {
            addWatch(p);
          }
        }
      }

      std::vector<ieco::NetId> orig_nets;
      std::unordered_set<ieco::NetId> n_seen;
      for (ieco::InstId v : cone.cone_insts) {
        for (ieco::PinId p : design.instPins(v)) {
          if (!design.isPinAlive(p)) continue;
          const ieco::NetId nid = design.pinNet(p);
          if (nid != ieco::kInvalidId && design.isNetAlive(nid) && n_seen.insert(nid).second) {
            orig_nets.push_back(nid);
          }
        }
      }

      for (auto& cand : cands) {
        if (res.trials_evaluated >= opts.max_trials) break;
        const int32_t net_gate_delta =
            static_cast<int32_t>(cand.mapped_cone.nodes.size()) -
            static_cast<int32_t>(cone.cone_insts.size());
        if (net_gate_delta > opts.max_net_gate_growth) continue;
        if ((opts.use_area_budget || opts.max_area_growth_um2 > 0.0) &&
            res.net_area_delta_um2 + (cand.mapped_area_um2 - cone.orig_physical_area_um2) >
                opts.max_area_growth_um2) {
          continue;
        }

        // Local virtual-center star PCG placement + obstacle projection
        refineMappedConeLocalPcg(design, proj, cone, cand.mapped_cone, scale.row_h_dbu);

        const int32_t dens_half_w = std::max<int32_t>(6 * scale.row_h_dbu, 1);
        double pre_local_dens =
            abacus->localDensityAt(cone.centroid_dbu.x, cone.centroid_dbu.y, dens_half_w, 3);
        for (ieco::InstId v : cone.cone_insts) {
          if (!design.isInstAlive(v)) continue;
          const auto vl = design.instLocation(v);
          pre_local_dens = std::max(pre_local_dens, abacus->localDensityAt(vl.x, vl.y, dens_half_w, 3));
        }

        const auto base = eval.measureAuthoritativeBaseline(watched, orig_nets);
        if (!base.validity.ok(opts.check_hold)) continue;
        const float base_target_slk =
            timing.pinWorstSlack(pt.capture_pin, ieco::CornerMode::kLate);

        ++res.trials_evaluated;
        analysis::LocalConeEvaluator::TrialScope trial(eval, cone.cone_insts, orig_nets);
        for (ieco::InstId v : cone.cone_insts) trial.trackAllIncidentOriginalNets(v);

        bool trial_ok = true;
        bool failed_abacus_step = false;
        for (ieco::InstId d : cone.cone_insts) {
          if (!abacus->removeCell(d)) {
            trial_ok = false;
            failed_abacus_step = true;
            break;
          }
        }

        ieco::ConeEdit edit;
        if (trial_ok) {
          edit = design.replaceCone(cone.cone_insts, cand.mapped_cone);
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

        // 1st Abacus flush (tracking ALL pending neighbors' incident nets)
        if (trial_ok) {
          for (ieco::InstId pi : abacus->pendingInsts()) {
            trial.trackAllIncidentOriginalNets(pi);
          }
          if (!trial.flushAbacusMoves(nullptr, max_disp_dbu)) {
            trial_ok = false;
            failed_abacus_step = true;
          }
        }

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
            const double post_da_um2 = (post_sz_area_dbu2 * dbu2_to_um2) - cone.orig_physical_area_um2;
            if (res.net_area_delta_um2 + post_da_um2 > opts.max_area_growth_um2) {
              trial_ok = false;
            }
          }
        }

        // Legality, displacement, obstacle, and adaptive local density verification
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
            const double est_da = cand.mapped_area_um2 - cone.orig_physical_area_um2;
            const double dens_allow = std::max(
                opts.max_local_density, pre_local_dens + ((est_da <= 0.0) ? 0.005 : 0.015));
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

        // Independent Post-Splice LIVE DesignView CEC (after splice + resize!)
        if (trial_ok) {
          std::vector<ieco::InstId> live_created;
          for (ieco::InstId ci : edit.created_insts) {
            if (design.isInstAlive(ci)) live_created.push_back(ci);
          }
          std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
          const bool cec_ok = abc_bridge::verifyLiveSubcircuitEquivalenceLocked(
              design, timing, cone.pi_nets, cone.po_nets, live_created, golden_aig, nullptr);
          if (!cec_ok) {
            ++res.rejected_equiv;
            trial_ok = false;
          }
        }

        // Wave 2A-4: Two-stage exact gate — screen rejected candidates with fast kLocalProjection
        // (`evaluateTrial`) and escalate ONLY passing candidates to authoritative
        // `evaluateFullIncremental` (Contract S4) before commit!
        float accepted_eval_wns_ps = 0.0f;
        float accepted_eval_tns_ps = 0.0f;
        const char* accepted_branch = "";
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
                timing.pinWorstSlack(pt.capture_pin, ieco::CornerMode::kLate) - base_target_slk;
            const bool fast_side_ok =
                (fast.cone_worst_slack >= std::min(base.cone_worst_slack, 0.0f) - 5e-12f);
            const bool fast_global_wns =
                fd_wns >= wns_thresh - 3e-12f && fd_tns >= -10e-12f && fast_side_ok;
            const bool fast_tns_or_tgt =
                fd_wns >= -3e-12f && fd_tns >= -10e-12f && fast_side_ok &&
                (fd_tns >= tns_thresh - 10e-12f || fd_tgt >= tgt_thresh - 3e-12f);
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
                    timing.pinWorstSlack(pt.capture_pin, ieco::CornerMode::kLate);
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
                } else {
                  accepted_eval_wns_ps = after.global_wns * 1e12f;
                  accepted_eval_tns_ps = after.global_tns * 1e12f;
                  accepted_branch = global_wns_win ? "wns" : (d_tns >= tns_thresh ? "tns" : "tgt");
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
          const float pre_tns_ps = base.global_tns * 1e12f;
          const float pre_wns_ps = base.global_wns * 1e12f;
          trial.commit();
          timing.updateIncremental();
          const auto post_gm = timing.globalMetrics();
          std::clog << "[iECO-MODA-A2-COMMIT] pivot=" << pivot_name
                    << " lbl=" << cand.label << " br=" << accepted_branch
                    << " orig=" << cone.cone_insts.size() << " new=" << edit.created_insts.size()
                    << " dgates=" << net_gate_delta << " mv=" << trial.movedAbacusInstCount()
                    << " wns=" << pre_wns_ps << "->eval(" << accepted_eval_wns_ps << ")->post("
                    << (post_gm.setup_wns * 1e12f) << ")ps tns=" << pre_tns_ps << "->eval("
                    << accepted_eval_tns_ps << ")->post(" << (post_gm.setup_tns * 1e12f) << ")ps"
                    << std::endl;
          ++res.commits;
          res.net_gate_delta += net_gate_delta;
          res.net_area_delta_um2 += (new_area_dbu2 * dbu2_to_um2) - cone.orig_physical_area_um2;
          committed_this_round = true;
          break;
        } else {
          trial.rollback();
          timing.reconcileReclaimedSlots();
        }
      }
      if (committed_this_round) break;
    }

    if (!committed_this_round) break;
  }

  timing.updateIncremental();
  const auto fin = eval.measureAuthoritativeBaseline({}, {});
  res.wns_after_s = fin.global_wns;
  res.tns_after_s = fin.global_tns;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

}  // namespace ecc_placeopt::opt
