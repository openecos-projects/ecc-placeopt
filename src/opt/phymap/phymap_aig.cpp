// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/phymap/phymap_aig.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <unordered_set>

namespace ecc_placeopt::phymap {

namespace {

uint64_t strashKey(AigLit a, AigLit b) {
  if (a > b) std::swap(a, b);
  return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

uint64_t leafSigBit(uint32_t node_id) { return uint64_t{1} << (node_id & 63u); }

bool isSubsetCut(const PhyCut& sub, const PhyCut& sup) {
  if (sub.size > sup.size) return false;
  if ((sub.signature & sup.signature) != sub.signature) return false;
  uint8_t i = 0, j = 0;
  while (i < sub.size && j < sup.size) {
    if (sub.leaves[i] == sup.leaves[j]) {
      ++i;
      ++j;
    } else if (sub.leaves[i] > sup.leaves[j]) {
      ++j;
    } else {
      return false;
    }
  }
  return i == sub.size;
}

/// Merge two sorted cuts (size <= 4) into `out` if union size <= max_k.
/// Computes the exact 16-bit truth table for `(c0 ^ cutA) & (c1 ^ cutB)` and
/// compacts out any vacuous variables automatically.
bool mergeTwoCuts(const PhyCut& a, bool c0, const PhyCut& b, bool c1, uint32_t max_k, PhyCut& out) {
  std::array<uint32_t, 4> merged{};
  uint8_t msize = 0;
  uint8_t ia = 0, ib = 0;
  std::array<uint8_t, 4> map_a{};
  std::array<uint8_t, 4> map_b{};

  while (ia < a.size || ib < b.size) {
    uint32_t next_id = 0;
    const bool take_a = (ia < a.size) && (ib >= b.size || a.leaves[ia] <= b.leaves[ib]);
    const bool take_b = (ib < b.size) && (ia >= a.size || b.leaves[ib] <= a.leaves[ia]);
    if (take_a)
      next_id = a.leaves[ia];
    else
      next_id = b.leaves[ib];

    if (msize >= max_k) return false;
    merged[msize] = next_id;
    if (take_a) map_a[ia++] = msize;
    if (take_b) map_b[ib++] = msize;
    ++msize;
  }

  // Exact truth table evaluation across all 16 assignments of `merged`.
  uint16_t tt = 0;
  const uint32_t n_assign = 1u << msize;
  for (uint32_t m = 0; m < n_assign; ++m) {
    uint32_t idx_a = 0;
    for (uint8_t i = 0; i < a.size; ++i) {
      if ((m >> map_a[i]) & 1u) idx_a |= (1u << i);
    }
    const uint32_t bit_a = (((a.truth_table >> idx_a) & 1u) ^ (c0 ? 1u : 0u));
    if (!bit_a) continue;

    uint32_t idx_b = 0;
    for (uint8_t i = 0; i < b.size; ++i) {
      if ((m >> map_b[i]) & 1u) idx_b |= (1u << i);
    }
    const uint32_t bit_b = (((b.truth_table >> idx_b) & 1u) ^ (c1 ? 1u : 0u));
    if (bit_b) {
      tt |= static_cast<uint16_t>(1u << m);
    }
  }
  // Repeat truth table across unused higher variables [msize..3].
  for (uint8_t v = msize; v < 4; ++v) {
    tt = static_cast<uint16_t>(tt | (tt << (1u << v)));
  }

  // Compact vacuous variables if Boolean reconvergence simplified the cut.
  const uint8_t supp = truthTableSupportMask4(tt);
  const uint8_t full_mask = static_cast<uint8_t>((1u << msize) - 1u);
  if (supp != full_mask) {
    std::array<uint32_t, 4> compact_leaves{};
    std::array<uint8_t, 4> old_of_new{};
    uint8_t csize = 0;
    for (uint8_t i = 0; i < msize; ++i) {
      if ((supp >> i) & 1u) {
        compact_leaves[csize] = merged[i];
        old_of_new[csize] = i;
        ++csize;
      }
    }
    uint16_t ctt = 0;
    const uint32_t cn = 1u << csize;
    for (uint32_t cm = 0; cm < cn; ++cm) {
      uint32_t om = 0;
      for (uint8_t i = 0; i < csize; ++i) {
        if ((cm >> i) & 1u) om |= (1u << old_of_new[i]);
      }
      if ((tt >> om) & 1u) ctt |= static_cast<uint16_t>(1u << cm);
    }
    for (uint8_t v = csize; v < 4; ++v) {
      ctt = static_cast<uint16_t>(ctt | (ctt << (1u << v)));
    }
    merged = compact_leaves;
    msize = csize;
    tt = ctt;
  }

  out.leaves = merged;
  out.size = msize;
  out.truth_table = tt;
  out.signature = 0;
  for (uint8_t i = 0; i < msize; ++i) {
    out.signature |= leafSigBit(merged[i]);
  }
  out.is_trivial = false;
  return true;
}

bool validTimeSec(float t) { return std::isfinite(t) && std::abs(t) < 1e-3f; }

}  // namespace

PhyAig::PhyAig() {
  AigNode c0;
  c0.is_pi = false;
  c0.level = 0;
  nodes.push_back(c0);
}

std::pair<float, float> PhyAig::clampToCore(float x_um, float y_um) const {
  return {std::clamp(x_um, core_xmin_um, core_xmax_um),
          std::clamp(y_um, core_ymin_um, core_ymax_um)};
}

AigLit PhyAig::addPi(float x_um, float y_um, DelaySlewRF arrival, ieco::NetId net_id) {
  const uint32_t id = static_cast<uint32_t>(nodes.size());
  AigNode n;
  n.is_pi = true;
  n.x_um = x_um;
  n.y_um = y_um;
  n.level = 0;
  nodes.push_back(n);

  AigPiInfo pi;
  pi.node_id = id;
  pi.net_id = net_id;
  pi.x_um = x_um;
  pi.y_um = y_um;
  pi.arrival = arrival;
  pis.push_back(pi);
  return makeLit(id, false);
}

AigLit PhyAig::makeAnd(AigLit a, AigLit b, float x_um, float y_um) {
  // Constant & identity simplifications.
  if (a == kLitConst0 || b == kLitConst0) return kLitConst0;
  if (a == kLitConst1) return b;
  if (b == kLitConst1) return a;
  if (a == b) return a;
  if (a == litNot(b)) return kLitConst0;
  if (a > b) std::swap(a, b);

  const uint64_t key = strashKey(a, b);
  auto it = strash_table.find(key);
  if (it != strash_table.end()) {
    auto& existing = nodes[it->second];
    const float w = static_cast<float>(existing.coord_weight);
    existing.x_um = (existing.x_um * w + x_um) / (w + 1.0f);
    existing.y_um = (existing.y_um * w + y_um) / (w + 1.0f);
    ++existing.coord_weight;
    return makeLit(it->second, false);
  }

  const uint32_t id = static_cast<uint32_t>(nodes.size());
  AigNode n;
  n.fanin0 = a;
  n.fanin1 = b;
  n.x_um = x_um;
  n.y_um = y_um;
  n.level = 1u + std::max(nodes[litNode(a)].level, nodes[litNode(b)].level);
  n.is_pi = false;
  nodes.push_back(n);
  strash_table[key] = id;
  return makeLit(id, false);
}

uint32_t PhyAig::addPo(AigLit lit, float sink_x_um, float sink_y_um, float ext_cap_ff, bool has_req,
                       float req_r_ps, float req_f_ps, ieco::NetId net_id) {
  const uint32_t idx = static_cast<uint32_t>(pos.size());
  AigPoInfo po;
  po.lit = lit;
  po.net_id = net_id;
  po.sink_x_um = sink_x_um;
  po.sink_y_um = sink_y_um;
  po.ext_cap_ff = ext_cap_ff;
  po.has_req = has_req;
  po.req_r_ps = req_r_ps;
  po.req_f_ps = req_f_ps;
  pos.push_back(po);
  return idx;
}

void PhyAig::recomputeFanouts() {
  for (auto& n : nodes) n.fanout_count = 0;

  // Mark PO-reachable nodes in reverse topological order.
  std::vector<uint8_t> live(nodes.size(), 0);
  for (const auto& po : pos) {
    const uint32_t nid = litNode(po.lit);
    if (nid > 0 && nid < nodes.size()) {
      live[nid] = 1;
      ++nodes[nid].fanout_count;
    }
  }
  for (size_t id = nodes.size(); id-- > 1;) {
    if (!live[id] || nodes[id].is_pi) continue;
    const uint32_t u = litNode(nodes[id].fanin0);
    const uint32_t v = litNode(nodes[id].fanin1);
    if (u > 0) {
      live[u] = 1;
      ++nodes[u].fanout_count;
    }
    if (v > 0) {
      live[v] = 1;
      ++nodes[v].fanout_count;
    }
  }
}

bool buildPhyAigFromCone(const ieco::DesignView& design, const ieco::TimingView& timing,
                         const abc_bridge::ExtractedCone& cone, PhyAig& out_aig,
                         std::string* err_out) {
  if (!cone.valid()) {
    if (err_out) *err_out = "invalid ExtractedCone";
    return false;
  }

  PhyAig aig;
  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu = 1.0 / dbu;

  const auto core = design.coreBox();
  if (core.width() > 0 && core.height() > 0) {
    aig.core_xmin_um = static_cast<float>(core.xl * inv_dbu);
    aig.core_ymin_um = static_cast<float>(core.yl * inv_dbu);
    aig.core_xmax_um = static_cast<float>(core.xh * inv_dbu);
    aig.core_ymax_um = static_cast<float>(core.yh * inv_dbu);
  }
  aig.centroid_x_um = static_cast<float>(cone.centroid_dbu.x * inv_dbu);
  aig.centroid_y_um = static_cast<float>(cone.centroid_dbu.y * inv_dbu);

  const std::unordered_set<ieco::InstId> inside_set(cone.cone_insts.begin(), cone.cone_insts.end());
  std::unordered_map<ieco::NetId, AigLit> net_to_lit;
  net_to_lit.reserve(cone.pi_nets.size() + cone.cone_insts.size() + 16);

  // 1. Register PIs with real physical coordinates and OpenSTA arrival/slew.
  for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
    const ieco::NetId nid = cone.pi_nets[i];
    float px = aig.centroid_x_um;
    float py = aig.centroid_y_um;
    DelaySlewRF arr{0.0f, 0.0f, 40.0f, 40.0f};

    const ieco::PinId drv = design.netDriverPin(nid);
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      const auto loc = design.pinLocation(drv);
      px = static_cast<float>(loc.x * inv_dbu);
      py = static_cast<float>(loc.y * inv_dbu);

      const float ar_s = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float af_s = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (validTimeSec(ar_s) && validTimeSec(af_s)) {
        arr.arr_r_ps = ar_s * 1e12f;
        arr.arr_f_ps = af_s * 1e12f;
      } else if (validTimeSec(ar_s)) {
        arr.arr_r_ps = arr.arr_f_ps = ar_s * 1e12f;
      } else if (validTimeSec(af_s)) {
        arr.arr_r_ps = arr.arr_f_ps = af_s * 1e12f;
      }

      const float sr_s = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float sf_s = timing.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (std::isfinite(sr_s) && sr_s > 0.0f && sr_s < 1e-6f) arr.slew_r_ps = sr_s * 1e12f;
      if (std::isfinite(sf_s) && sf_s > 0.0f && sf_s < 1e-6f)
        arr.slew_f_ps = sf_s * 1e12f;
      else
        arr.slew_f_ps = arr.slew_r_ps;
    }

    if (!cone.pi_absolute_ps.empty()) {
      if (cone.pi_absolute_ps.size() != cone.pi_nets.size()) {
        if (err_out) *err_out = "incomplete PI timing snapshot";
        return false;
      }
      arr.arr_r_ps = cone.pi_absolute_ps[i].first;
      arr.arr_f_ps = cone.pi_absolute_ps[i].second;
    }
    // Honor physical-lens PI slew overrides if captured pre-rollback.
    if (i < cone.pi_slew_override_ps.size()) {
      const auto [sr, sf] = cone.pi_slew_override_ps[i];
      if (std::isfinite(sr) && sr > 0.0f) arr.slew_r_ps = sr;
      if (std::isfinite(sf) && sf > 0.0f) arr.slew_f_ps = sf;
    }

    net_to_lit[nid] = aig.addPi(px, py, arr, nid);
    // Capture upstream PI driver resistance, original cone pin cap, max_cap, and external side-branches.
    auto& pi_info = aig.pis.back();
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      if (!design.pinIsIoPort(drv)) {
        const ieco::InstId di = design.pinInst(drv);
        if (di != ieco::kInvalidId && design.isInstAlive(di)) {
          const float r_ohm =
              timing.masterDriveResistance(design.instMaster(di), ieco::CornerMode::kLate);
          if (std::isfinite(r_ohm) && r_ohm > 0.0f) {
            pi_info.drv_res_kohm = std::clamp(r_ohm * 1e-3f, 0.0f, 50.0f);
          }
        }
      }
      const float mcap_f = timing.pinMaxCapLimit(drv);
      if (std::isfinite(mcap_f) && mcap_f > 0.0f) {
        pi_info.max_cap_ff = mcap_f * 1e15f;
      }
    }
    float orig_cap_ff = 0.0f;
    bool side_branch = false;
    for (ieco::PinId p : design.netPins(nid)) {
      if (!design.isPinAlive(p) || p == drv) continue;
      const bool is_ext = design.pinIsIoPort(p) || !inside_set.count(design.pinInst(p));
      if (is_ext) {
        side_branch = true;
      } else if (design.pinDir(p) == ieco::PinDir::kInput) {
        const float cr = timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float cf = timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        const float c_ff = std::max(std::isfinite(cr) ? cr : 0.0f, std::isfinite(cf) ? cf : 0.0f) * 1e15f;
        if (c_ff > 0.0f) orig_cap_ff += c_ff;
      }
    }
    pi_info.orig_cone_cap_ff = orig_cap_ff;
    pi_info.has_side_branch = side_branch;
    const float tot_cap_f = timing.netTotalCap(nid, ieco::CornerMode::kLate);
    if (std::isfinite(tot_cap_f) && tot_cap_f > 0.0f) {
      pi_info.ext_cap_ff = std::max(0.0f, tot_cap_f * 1e15f - orig_cap_ff);
    }
  }

  // 2. Build strashed AIG gates in topological order, inheriting each gate's Coarse-GP (x, y).
  for (ieco::InstId iid : cone.cone_insts) {
    if (!design.isInstAlive(iid)) {
      if (err_out) *err_out = "dead instance in ExtractedCone";
      return false;
    }
    const ieco::MasterId mid = design.instMaster(iid);
    if (timing.isMasterMacro(mid)) {
      if (err_out) *err_out = "Liberty macro in ExtractedCone";
      return false;
    }
    if (timing.isMasterThreeState(mid)) {
      if (err_out) *err_out = "tri-state master in ExtractedCone";
      return false;
    }
    const auto iloc = design.instLocation(iid);
    const float gx = static_cast<float>(iloc.x * inv_dbu);
    const float gy = static_cast<float>(iloc.y * inv_dbu);

    std::unordered_map<std::string, AigLit> port_to_lit;
    ieco::PinId out_pin = ieco::kInvalidId;
    ieco::NetId out_net = ieco::kInvalidId;
    std::string out_term;
    uint32_t out_cnt = 0u;

    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p)) continue;
      const auto dir = design.pinDir(p);
      if (dir == ieco::PinDir::kInout) {
        if (err_out) *err_out = "bidirectional inout pin on cone instance";
        return false;
      }
      const std::string tname(design.pinTermName(p));
      const ieco::NetId nid = design.pinNet(p);
      if (dir == ieco::PinDir::kOutput) {
        ++out_cnt;
        out_pin = p;
        out_net = nid;
        out_term = tname;
      } else if (dir == ieco::PinDir::kInput) {
        auto it = net_to_lit.find(nid);
        if (it != net_to_lit.end()) {
          port_to_lit[tname] = it->second;
        }
      }
    }
    if (out_cnt != 1u || out_pin == ieco::kInvalidId || out_net == ieco::kInvalidId) {
      if (err_out) *err_out = "missing or multi-output pin/net on cone instance";
      return false;
    }

    const auto rpn = timing.masterOutputFunction(mid, out_term);
    if (rpn.empty()) {
      if (err_out)
        *err_out = "missing output RPN for master " + std::string(design.masterName(mid));
      return false;
    }
    if (!abc_bridge::allConnectedInputsCoveredByRpn(design, iid, rpn)) {
      if (err_out)
        *err_out = "unreferenced signal input pin missing from RPN for master " +
                   std::string(design.masterName(mid));
      return false;
    }

    std::vector<AigLit> stk;
    stk.reserve(rpn.size());
    for (const auto& tok : rpn) {
      switch (tok.op) {
        case ieco::LogicTermToken::Op::kPort: {
          auto it = port_to_lit.find(tok.port_name);
          if (it == port_to_lit.end()) {
            if (err_out) *err_out = "unbound input port " + tok.port_name;
            return false;
          }
          stk.push_back(it->second);
          break;
        }
        case ieco::LogicTermToken::Op::kZero:
          stk.push_back(kLitConst0);
          break;
        case ieco::LogicTermToken::Op::kOne:
          stk.push_back(kLitConst1);
          break;
        case ieco::LogicTermToken::Op::kNot:
          if (stk.empty()) return false;
          stk.back() = litNot(stk.back());
          break;
        case ieco::LogicTermToken::Op::kAnd: {
          if (stk.size() < 2) return false;
          const AigLit b = stk.back();
          stk.pop_back();
          const AigLit a = stk.back();
          stk.pop_back();
          stk.push_back(aig.makeAnd(a, b, gx, gy));
          break;
        }
        case ieco::LogicTermToken::Op::kOr: {
          if (stk.size() < 2) return false;
          const AigLit b = stk.back();
          stk.pop_back();
          const AigLit a = stk.back();
          stk.pop_back();
          stk.push_back(aig.makeOr(a, b, gx, gy));
          break;
        }
        case ieco::LogicTermToken::Op::kXor: {
          if (stk.size() < 2) return false;
          const AigLit b = stk.back();
          stk.pop_back();
          const AigLit a = stk.back();
          stk.pop_back();
          stk.push_back(aig.makeXor(a, b, gx, gy));
          break;
        }
        default:
          if (err_out) *err_out = "unsupported RPN op";
          return false;
      }
    }
    if (stk.size() != 1) {
      if (err_out) *err_out = "malformed RPN stack";
      return false;
    }
    net_to_lit[out_net] = stk.back();
  }

  // 3. Register POs with real external sink centroid, real OpenSTA required times, and external
  // cap.
  for (size_t j = 0; j < cone.po_nets.size(); ++j) {
    const ieco::NetId nid = cone.po_nets[j];
    auto it = net_to_lit.find(nid);
    if (it == net_to_lit.end()) {
      if (err_out) *err_out = "missing PO net literal";
      return false;
    }
    const AigLit po_lit = it->second;

    // Sample at receiver pins. The old driver's RAT and netTotalCap include the
    // old interconnect and possibly internal branches which are about to change.
    std::vector<AigPoInfo::Sink> sinks;
    const float inf = std::numeric_limits<float>::infinity();
    float rr = inf, rf = inf, cap = 0;
    double sx = 0, sy = 0;
    for (auto p : design.netPins(nid)) {
      if (!design.isPinAlive(p)) continue;
      if (design.pinIsIoPort(p)
              ? design.pinDir(p) != ieco::PinDir::kOutput
              : design.pinDir(p) != ieco::PinDir::kInput || inside_set.count(design.pinInst(p)))
        continue;
      const auto pt = design.pinLocation(p);
      const auto rat = cone.receiver_required_ps.find(p);
      if (!cone.pi_absolute_ps.empty() && rat == cone.receiver_required_ps.end()) {
        if (err_out) *err_out = "incomplete PO timing snapshot";
        return false;
      }
      auto required = [&](ieco::RiseFall edge) {
        if (rat != cone.receiver_required_ps.end())
          return edge == ieco::RiseFall::kRise ? rat->second.first : rat->second.second;
        const auto t = timing.pinRequired(p, ieco::CornerMode::kLate, edge);
        return validTimeSec(t) ? t * 1e12f : inf;
      };
      const auto cr = timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto cf = timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (!std::isfinite(cr) || !std::isfinite(cf) || cr < 0 || cf < 0) {
        if (err_out) *err_out = "invalid external sink capacitance";
        return false;
      }
      const auto& sink = sinks.emplace_back(
          AigPoInfo::Sink{static_cast<float>(pt.x * inv_dbu), static_cast<float>(pt.y * inv_dbu),
                          std::max(cr, cf) * 1e15f, required(ieco::RiseFall::kRise),
                          required(ieco::RiseFall::kFall)});
      rr = std::min(rr, sink.req_r_ps);
      rf = std::min(rf, sink.req_f_ps);
      cap += sink.cap_ff;
      sx += sink.x_um;
      sy += sink.y_um;
    }
    if (sinks.empty()) {
      if (err_out) *err_out = "PO without live external sink";
      return false;
    }
    const auto drv_pin = design.netDriverPin(nid);
    float bminx = std::numeric_limits<float>::infinity();
    float bminy = std::numeric_limits<float>::infinity();
    float bmaxx = -std::numeric_limits<float>::infinity();
    float bmaxy = -std::numeric_limits<float>::infinity();
    if (drv_pin != ieco::kInvalidId && design.isPinAlive(drv_pin)) {
      const auto dpt = design.pinLocation(drv_pin);
      bminx = bmaxx = static_cast<float>(dpt.x * inv_dbu);
      bminy = bmaxy = static_cast<float>(dpt.y * inv_dbu);
    }
    for (const auto& sink : sinks) {
      bminx = std::min(bminx, sink.x_um);
      bminy = std::min(bminy, sink.y_um);
      bmaxx = std::max(bmaxx, sink.x_um);
      bmaxy = std::max(bmaxy, sink.y_um);
    }
    const float orig_hpwl_um =
        (std::isfinite(bminx) && std::isfinite(bmaxx))
            ? std::max(0.0f, (bmaxx - bminx) + (bmaxy - bminy))
            : 0.0f;
    const float raw_net_cap_f = timing.netTotalCap(nid, ieco::CornerMode::kLate);
    const float live_wire_cap_ff =
        (std::isfinite(raw_net_cap_f) && raw_net_cap_f > 0.0f)
            ? std::max(0.0f, raw_net_cap_f * 1e15f - cap)
            : 0.0f;
    aig.addPo(po_lit, sx / sinks.size(), sy / sinks.size(), cap,
              std::isfinite(rr) || std::isfinite(rf), rr, rf, nid);
    aig.pos.back().live_wire_cap_ff = live_wire_cap_ff;
    aig.pos.back().orig_hpwl_um = orig_hpwl_um;
    aig.pos.back().sinks = std::move(sinks);
  }

  aig.recomputeFanouts();
  out_aig = std::move(aig);
  return true;
}

bool buildPhyAigFromMappedCone(const ieco::DesignView& design, const ieco::TimingView& timing,
                               const abc_bridge::ExtractedCone& cone,
                               const ieco::MappedCone& seed_mapped, PhyAig& out_aig,
                               std::string* err_out) {
  if (!cone.valid() || seed_mapped.input_nets.size() != cone.pi_nets.size() ||
      seed_mapped.output_nets.size() != cone.po_nets.size() ||
      seed_mapped.output_driver_signals.size() != cone.po_nets.size()) {
    if (err_out) *err_out = "seed MappedCone boundary mismatch";
    return false;
  }
  // Build original PhyAig first to capture 100% identical PI/PO physical boundaries, STA
  // arrival/slew, PI drive resistance, orig_cone_cap_ff, ext_cap_ff, and per-sink PO RATs!
  PhyAig ref_aig;
  if (!buildPhyAigFromCone(design, timing, cone, ref_aig, err_out)) {
    return false;
  }

  PhyAig aig;
  aig.core_xmin_um = ref_aig.core_xmin_um;
  aig.core_ymin_um = ref_aig.core_ymin_um;
  aig.core_xmax_um = ref_aig.core_xmax_um;
  aig.core_ymax_um = ref_aig.core_ymax_um;
  aig.centroid_x_um = ref_aig.centroid_x_um;
  aig.centroid_y_um = ref_aig.centroid_y_um;

  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu = 1.0 / dbu;

  // Map seed_mapped.input_nets[k] -> ref_aig PI index (handles any PI permutation safely).
  std::unordered_map<ieco::NetId, size_t> net_to_pi_idx;
  net_to_pi_idx.reserve(ref_aig.pis.size() * 2 + 4);
  for (size_t i = 0; i < ref_aig.pis.size(); ++i) {
    const auto& pi = ref_aig.pis[i];
    (void)aig.addPi(pi.x_um, pi.y_um, pi.arrival, pi.net_id);
    aig.pis.back().drv_res_kohm = pi.drv_res_kohm;
    aig.pis.back().orig_cone_cap_ff = pi.orig_cone_cap_ff;
    aig.pis.back().ext_cap_ff = pi.ext_cap_ff;
    aig.pis.back().max_cap_ff = pi.max_cap_ff;
    aig.pis.back().has_side_branch = pi.has_side_branch;
    net_to_pi_idx[pi.net_id] = i;
  }

  const size_t npis = seed_mapped.input_nets.size();
  std::vector<AigLit> sig_lits(npis + seed_mapped.nodes.size(), kLitConst0);
  for (size_t i = 0; i < npis; ++i) {
    auto it = net_to_pi_idx.find(seed_mapped.input_nets[i]);
    if (it == net_to_pi_idx.end()) {
      if (err_out) *err_out = "seed MappedCone PI net not in ExtractedCone";
      return false;
    }
    sig_lits[i] = makeLit(aig.pis[it->second].node_id, false);
  }

  for (size_t idx = 0; idx < seed_mapped.nodes.size(); ++idx) {
    const auto& mn = seed_mapped.nodes[idx];
    if (timing.isMasterMacro(mn.master)) {
      if (err_out) *err_out = "Liberty macro in seed MappedCone";
      return false;
    }
    const float gx = static_cast<float>(mn.location.x * inv_dbu);
    const float gy = static_cast<float>(mn.location.y * inv_dbu);
    const auto rpn = timing.masterOutputFunction(mn.master, mn.output_port_name);
    if (rpn.empty()) {
      if (err_out) *err_out = "missing masterOutputFunction in seed MappedCone";
      return false;
    }
    std::unordered_map<std::string, AigLit> port_to_lit;
    port_to_lit.reserve(mn.input_connections.size() * 2 + 2);
    for (const auto& [pname, sig] : mn.input_connections) {
      if (sig >= npis + idx) {
        if (err_out) *err_out = "non-topological signal index in seed MappedCone";
        return false;
      }
      port_to_lit[pname] = sig_lits[sig];
    }

    std::vector<AigLit> stk;
    stk.reserve(16);
    for (const auto& tok : rpn) {
      switch (tok.op) {
        case ieco::LogicTermToken::Op::kZero:
          stk.push_back(kLitConst0);
          break;
        case ieco::LogicTermToken::Op::kOne:
          stk.push_back(kLitConst1);
          break;
        case ieco::LogicTermToken::Op::kPort: {
          auto it = port_to_lit.find(tok.port_name);
          if (it == port_to_lit.end()) {
            if (err_out) *err_out = "unresolved seed port " + tok.port_name;
            return false;
          }
          stk.push_back(it->second);
          break;
        }
        case ieco::LogicTermToken::Op::kNot:
          if (stk.empty()) return false;
          stk.back() = litNot(stk.back());
          break;
        case ieco::LogicTermToken::Op::kAnd: {
          if (stk.size() < 2) return false;
          const AigLit b = stk.back();
          stk.pop_back();
          const AigLit a = stk.back();
          stk.pop_back();
          stk.push_back(aig.makeAnd(a, b, gx, gy));
          break;
        }
        case ieco::LogicTermToken::Op::kOr: {
          if (stk.size() < 2) return false;
          const AigLit b = stk.back();
          stk.pop_back();
          const AigLit a = stk.back();
          stk.pop_back();
          stk.push_back(aig.makeOr(a, b, gx, gy));
          break;
        }
        case ieco::LogicTermToken::Op::kXor: {
          if (stk.size() < 2) return false;
          const AigLit b = stk.back();
          stk.pop_back();
          const AigLit a = stk.back();
          stk.pop_back();
          stk.push_back(aig.makeXor(a, b, gx, gy));
          break;
        }
        default:
          if (err_out) *err_out = "unsupported RPN op in seed MappedCone";
          return false;
      }
    }
    if (stk.size() != 1) {
      if (err_out) *err_out = "malformed RPN stack in seed MappedCone";
      return false;
    }
    sig_lits[npis + idx] = stk.back();
  }

  // Register POs in cone.po_nets order using ref_aig's exact sink sets & RATs!
  std::unordered_map<ieco::NetId, uint32_t> seed_po_sig;
  seed_po_sig.reserve(seed_mapped.output_nets.size() * 2 + 2);
  for (size_t j = 0; j < seed_mapped.output_nets.size(); ++j) {
    seed_po_sig[seed_mapped.output_nets[j]] = seed_mapped.output_driver_signals[j];
  }
  for (const auto& rpo : ref_aig.pos) {
    auto it = seed_po_sig.find(rpo.net_id);
    if (it == seed_po_sig.end() || it->second >= sig_lits.size()) {
      if (err_out) *err_out = "missing PO signal in seed MappedCone";
      return false;
    }
    aig.addPo(sig_lits[it->second], rpo.sink_x_um, rpo.sink_y_um, rpo.ext_cap_ff, rpo.has_req,
              rpo.req_r_ps, rpo.req_f_ps, rpo.net_id);
    aig.pos.back().live_wire_cap_ff = rpo.live_wire_cap_ff;
    aig.pos.back().orig_hpwl_um = rpo.orig_hpwl_um;
    aig.pos.back().sinks = rpo.sinks;
  }

  aig.recomputeFanouts();
  out_aig = std::move(aig);
  return true;
}

PhyAig balancePhyAigByArrival(const PhyAig& src, float and_delay_ps, float wire_delay_ps_per_um) {
  PhyAig dst;
  dst.core_xmin_um = src.core_xmin_um;
  dst.core_ymin_um = src.core_ymin_um;
  dst.core_xmax_um = src.core_xmax_um;
  dst.core_ymax_um = src.core_ymax_um;
  dst.centroid_x_um = src.centroid_x_um;
  dst.centroid_y_um = src.centroid_y_um;

  // Map src node_id -> dst AigLit, plus track estimated arrival in dst.
  std::vector<AigLit> src_to_dst(src.nodes.size(), kLitConst0);
  std::vector<uint8_t> visited(src.nodes.size(), 0);
  std::vector<float> dst_arr_ps;
  dst_arr_ps.push_back(0.0f);  // CONST0

  visited[0] = 1;
  for (const auto& pi : src.pis) {
    const AigLit l = dst.addPi(pi.x_um, pi.y_um, pi.arrival, pi.net_id);
    auto& dst_pi = dst.pis.back();
    dst_pi.drv_res_kohm = pi.drv_res_kohm;
    dst_pi.orig_cone_cap_ff = pi.orig_cone_cap_ff;
    dst_pi.ext_cap_ff = pi.ext_cap_ff;
    dst_pi.max_cap_ff = pi.max_cap_ff;
    dst_pi.has_side_branch = pi.has_side_branch;
    src_to_dst[pi.node_id] = l;
    visited[pi.node_id] = 1;
    dst_arr_ps.push_back(pi.arrival.worstArr());
  }

  // Recursive memoized builder with arrival-aware associative AND-tree balancing.
  auto getDstArr = [&](AigLit l) -> float {
    const uint32_t id = litNode(l);
    return (id < dst_arr_ps.size()) ? dst_arr_ps[id] : 0.0f;
  };

  std::function<AigLit(uint32_t)> buildNode = [&](uint32_t sid) -> AigLit {
    if (visited[sid]) return src_to_dst[sid];
    visited[sid] = 1;
    const auto& snode = src.nodes[sid];

    // Collect associative supergate leaves of this uncomplemented AND tree.
    // Stop at PIs, complemented edges, or multi-fanout internal nodes.
    std::vector<AigLit> src_leaves;
    std::vector<uint32_t> stack{sid};
    while (!stack.empty()) {
      const uint32_t cur = stack.back();
      stack.pop_back();
      const auto& cn = src.nodes[cur];
      for (AigLit fi : {cn.fanin0, cn.fanin1}) {
        const uint32_t fnode = litNode(fi);
        if (!litCompl(fi) && src.isAnd(fnode) && src.nodes[fnode].fanout_count == 1) {
          stack.push_back(fnode);
        } else {
          src_leaves.push_back(fi);
        }
      }
    }

    // Build all leaves first in dst.
    struct HeapItem {
      float est_arr_ps;
      float arrival_ps;
      AigLit lit;
      bool operator>(const HeapItem& o) const {
        return est_arr_ps != o.est_arr_ps ? est_arr_ps > o.est_arr_ps : lit > o.lit;
      }
    };
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
    for (AigLit sl : src_leaves) {
      const AigLit base = buildNode(litNode(sl));
      const AigLit dl = litCompl(sl) ? litNot(base) : base;
      const auto& dn = dst.nodes[litNode(dl)];
      const float dist = std::abs(dn.x_um - snode.x_um) + std::abs(dn.y_um - snode.y_um);
      const float est = getDstArr(dl) + wire_delay_ps_per_um * dist;
      pq.push({est, getDstArr(dl), dl});
    }

    // Huffman-style greedy pairing: always merge the two earliest-arriving branches first!
    while (pq.size() > 1) {
      const auto a = pq.top();
      pq.pop();
      const auto b = pq.top();
      pq.pop();
      const auto& na = dst.nodes[litNode(a.lit)];
      const auto& nb = dst.nodes[litNode(b.lit)];
      const float mx = (na.x_um + nb.x_um + snode.x_um) / 3.0f;
      const float my = (na.y_um + nb.y_um + snode.y_um) / 3.0f;
      const uint32_t old_sz = dst.numNodes();
      const AigLit comb = dst.makeAnd(a.lit, b.lit, mx, my);
      const float a_in =
          a.arrival_ps + wire_delay_ps_per_um * (std::abs(dst.nodes[litNode(a.lit)].x_um - mx) +
                                                 std::abs(dst.nodes[litNode(a.lit)].y_um - my));
      const float b_in =
          b.arrival_ps + wire_delay_ps_per_um * (std::abs(dst.nodes[litNode(b.lit)].x_um - mx) +
                                                 std::abs(dst.nodes[litNode(b.lit)].y_um - my));
      const float new_arr = std::max(a_in, b_in) + and_delay_ps;
      if (dst.numNodes() > old_sz) {
        dst_arr_ps.push_back(new_arr);
      }
      const auto& nc = dst.nodes[litNode(comb)];
      const float dist_to_root = std::abs(nc.x_um - snode.x_um) + std::abs(nc.y_um - snode.y_um);
      pq.push({getDstArr(comb) + wire_delay_ps_per_um * dist_to_root, getDstArr(comb), comb});
    }

    const AigLit res = pq.empty() ? kLitConst1 : pq.top().lit;
    src_to_dst[sid] = res;
    return res;
  };

  for (const auto& po : src.pos) {
    const AigLit base = buildNode(litNode(po.lit));
    const AigLit dl = litCompl(po.lit) ? litNot(base) : base;
    dst.addPo(dl, po.sink_x_um, po.sink_y_um, po.ext_cap_ff, po.has_req, po.req_r_ps, po.req_f_ps,
              po.net_id);
    dst.pos.back().live_wire_cap_ff = po.live_wire_cap_ff;
    dst.pos.back().orig_hpwl_um = po.orig_hpwl_um;
    dst.pos.back().sinks = po.sinks;
  }
  dst.recomputeFanouts();
  return dst;
}

PhyAig restructurePhyAigLateCofactor(const PhyAig& src, float and_delay_ps,
                                     float wire_delay_ps_per_um) {
  if (src.numNodes() <= 4 || src.pos.empty()) return src;

  // 1. Estimate topological arrival and per-PI depth in src.
  const uint32_t n_src = src.numNodes();
  std::vector<float> src_arr(n_src, 0.0f);
  std::vector<int32_t> pi_of_node(n_src, -1);
  for (uint32_t i = 0; i < src.pis.size(); ++i) {
    const uint32_t nid = src.pis[i].node_id;
    if (nid < n_src) {
      pi_of_node[nid] = static_cast<int32_t>(i);
      src_arr[nid] = src.pis[i].arrival.worstArr();
    }
  }
  for (uint32_t id = 1; id < n_src; ++id) {
    if (!src.isAnd(id)) continue;
    const auto& n = src.nodes[id];
    const uint32_t f0 = litNode(n.fanin0);
    const uint32_t f1 = litNode(n.fanin1);
    const float d0 = std::abs(src.nodes[f0].x_um - n.x_um) + std::abs(src.nodes[f0].y_um - n.y_um);
    const float d1 = std::abs(src.nodes[f1].x_um - n.x_um) + std::abs(src.nodes[f1].y_um - n.y_um);
    src_arr[id] =
        std::max(src_arr[f0] + wire_delay_ps_per_um * d0, src_arr[f1] + wire_delay_ps_per_um * d1) +
        and_delay_ps;
  }

  // Copy src into dst preserving all PI/node coordinates, metadata, and side-output POs.
  PhyAig dst = src;
  dst.pos.clear();
  std::vector<float> dst_arr = src_arr;
  const uint32_t max_nodes =
      std::min<uint32_t>(512u, static_cast<uint32_t>(std::ceil(n_src * 3.0f)) + 24u);

  auto evalDstArr = [&](AigLit lit) -> float {
    const uint32_t id = litNode(lit);
    return (id < dst_arr.size()) ? dst_arr[id] : 0.0f;
  };

  auto ensureArr = [&](uint32_t id) {
    while (dst_arr.size() <= id) dst_arr.push_back(0.0f);
    if (dst.isAnd(id)) {
      const auto& n = dst.nodes[id];
      const uint32_t f0 = litNode(n.fanin0);
      const uint32_t f1 = litNode(n.fanin1);
      const float d0 = std::abs(dst.nodes[f0].x_um - n.x_um) + std::abs(dst.nodes[f0].y_um - n.y_um);
      const float d1 = std::abs(dst.nodes[f1].x_um - n.x_um) + std::abs(dst.nodes[f1].y_um - n.y_um);
      dst_arr[id] =
          std::max(dst_arr[f0] + wire_delay_ps_per_um * d0, dst_arr[f1] + wire_delay_ps_per_um * d1) +
          and_delay_ps;
    }
  };

  auto makeAndTracked = [&](AigLit a, AigLit b, float x, float y) -> AigLit {
    const uint32_t prev = dst.numNodes();
    const AigLit res = dst.makeAnd(a, b, x, y);
    for (uint32_t id = prev; id < dst.numNodes(); ++id) ensureArr(id);
    return res;
  };
  auto makeOrTracked = [&](AigLit a, AigLit b, float x, float y) -> AigLit {
    return litNot(makeAndTracked(litNot(a), litNot(b), x, y));
  };
  auto makeXorTracked = [&](AigLit a, AigLit b, float x, float y) -> AigLit {
    const AigLit ab = makeAndTracked(a, litNot(b), x, y);
    const AigLit ba = makeAndTracked(litNot(a), b, x, y);
    return makeOrTracked(ab, ba, x, y);
  };

  // Structural implication helper: returns true + `extra` if `sup == OR(sub, extra)` in `dst`.
  auto matchOrContains = [&](AigLit sup, AigLit sub, AigLit& extra) -> bool {
    if (!litCompl(sup) || litIsConst(sup)) return false;
    const uint32_t nid = litNode(sup);
    if (!dst.isAnd(nid)) return false;
    const auto& nd = dst.nodes[nid];
    if (nd.fanin0 == litNot(sub)) {
      extra = litNot(nd.fanin1);
      return true;
    }
    if (nd.fanin1 == litNot(sub)) {
      extra = litNot(nd.fanin0);
      return true;
    }
    return false;
  };
  // Structural implication helper: returns true + `extra` if `sub == AND(sup, extra)` in `dst`.
  auto matchAndContains = [&](AigLit sub, AigLit sup, AigLit& extra) -> bool {
    if (litCompl(sub) || litIsConst(sub)) return false;
    const uint32_t nid = litNode(sub);
    if (!dst.isAnd(nid)) return false;
    const auto& nd = dst.nodes[nid];
    if (nd.fanin0 == sup) {
      extra = nd.fanin1;
      return true;
    }
    if (nd.fanin1 == sup) {
      extra = nd.fanin0;
      return true;
    }
    return false;
  };

  auto truncateDstTo = [&](uint32_t saved_nodes) {
    if (dst.numNodes() <= saved_nodes) return;
    dst.nodes.resize(saved_nodes);
    dst_arr.resize(saved_nodes);
    dst.strash_table.clear();
    for (uint32_t k = 1; k < dst.nodes.size(); ++k) {
      if (dst.isAnd(k)) {
        dst.strash_table[strashKey(dst.nodes[k].fanin0, dst.nodes[k].fanin1)] = k;
      }
    }
  };

  // Identify worst PO slack/arrival so we focus cofactoring on truly critical POs.
  float worst_po_slack = std::numeric_limits<float>::infinity();
  for (const auto& po : src.pos) {
    if (!po.has_req || litIsConst(po.lit)) continue;
    const float req = std::min(po.req_r_ps, po.req_f_ps);
    if (std::isfinite(req)) {
      worst_po_slack = std::min(worst_po_slack, req - src_arr[litNode(po.lit)]);
    }
  }
  const float crit_po_band = std::max(30.0f, 3.0f * and_delay_ps);

  for (const auto& po : src.pos) {
    AigLit chosen = po.lit;
    const uint32_t root = litNode(po.lit);
    bool is_crit_po = true;
    if (po.has_req && std::isfinite(worst_po_slack)) {
      const float req = std::min(po.req_r_ps, po.req_f_ps);
      if (std::isfinite(req)) {
        const float sl = req - src_arr[root];
        is_crit_po = (sl <= worst_po_slack + crit_po_band);
      }
    }

    if (is_crit_po && src.isAnd(root) && dst.numNodes() + 8u < max_nodes) {
      // Collect TFI nodes of `root`, max depth from `root`, and TFI-internal fanout counts
      // (identifying both late PIs AND reconvergent internal pivots like carry/select signals!).
      std::vector<uint8_t> in_tfi(n_src, 0);
      std::vector<int32_t> depth_from_root(n_src, -1);
      std::vector<uint32_t> tfi_fanout(n_src, 0u);
      std::vector<uint32_t> bfs{root};
      in_tfi[root] = 1;
      depth_from_root[root] = 0;
      uint32_t tfi_and_cnt = 0;
      for (size_t qi = 0; qi < bfs.size(); ++qi) {
        const uint32_t u = bfs[qi];
        if (!src.isAnd(u)) continue;
        ++tfi_and_cnt;
        for (AigLit fi : {src.nodes[u].fanin0, src.nodes[u].fanin1}) {
          const uint32_t v = litNode(fi);
          if (v == 0) continue;
          ++tfi_fanout[v];
          if (!in_tfi[v]) {
            in_tfi[v] = 1;
            bfs.push_back(v);
          }
          depth_from_root[v] = std::max(depth_from_root[v], depth_from_root[u] + 1);
        }
      }

      if (tfi_and_cnt >= 2 && tfi_and_cnt <= 96) {
        // Candidate pivots: (1) latest PI buried >= 2 levels deep, AND (2) up to 2 latest
        // reconvergent internal AND pivots (`tfi_fanout[u] >= 2`, `depth >= 2`, e.g. carry/select).
        struct PivotCand {
          uint32_t node = 0;
          float eff_arr = -std::numeric_limits<float>::infinity();
        };
        std::vector<PivotCand> pivots;
        {
          uint32_t best_pi = 0;
          float best_pi_arr = -std::numeric_limits<float>::infinity();
          for (const auto& pi : src.pis) {
            const uint32_t nid = pi.node_id;
            if (nid >= n_src || !in_tfi[nid] || depth_from_root[nid] < 2) continue;
            const float dist =
                std::abs(pi.x_um - po.sink_x_um) + std::abs(pi.y_um - po.sink_y_um);
            const float eff = pi.arrival.worstArr() + wire_delay_ps_per_um * dist;
            if (eff > best_pi_arr) {
              best_pi_arr = eff;
              best_pi = nid;
            }
          }
          if (best_pi != 0) pivots.push_back({best_pi, best_pi_arr});
        }
        {
          std::vector<PivotCand> int_pivots;
          for (uint32_t u : bfs) {
            if (u == root || !src.isAnd(u)) continue;
            if (depth_from_root[u] < 2 || tfi_fanout[u] < 2u) continue;
            const float dist =
                std::abs(src.nodes[u].x_um - po.sink_x_um) +
                std::abs(src.nodes[u].y_um - po.sink_y_um);
            int_pivots.push_back({u, src_arr[u] + wire_delay_ps_per_um * dist});
          }
          std::sort(int_pivots.begin(), int_pivots.end(),
                    [](const PivotCand& a, const PivotCand& b) {
                      return a.eff_arr != b.eff_arr ? a.eff_arr > b.eff_arr : a.node < b.node;
                    });
          for (size_t k = 0; k < std::min<size_t>(2u, int_pivots.size()); ++k) {
            pivots.push_back(int_pivots[k]);
          }
        }

        const float orig_est_arr = src_arr[root];
        float best_est_arr = orig_est_arr - 0.35f * and_delay_ps;
        for (const auto& piv : pivots) {
          const uint32_t pivot_node = piv.node;
          const uint32_t saved_nodes = dst.numNodes();
          auto buildCofactor = [&](bool val) -> AigLit {
            std::vector<AigLit> memo(n_src, kLitConst0);
            std::vector<uint8_t> vis(n_src, 0);
            vis[0] = 1;
            memo[0] = kLitConst0;
            std::function<AigLit(uint32_t)> rec = [&](uint32_t u) -> AigLit {
              if (vis[u]) return memo[u];
              vis[u] = 1;
              if (u == pivot_node) {
                memo[u] = val ? kLitConst1 : kLitConst0;
                return memo[u];
              }
              if (!src.isAnd(u)) {
                memo[u] = makeLit(u, false);
                return memo[u];
              }
              const auto& sn = src.nodes[u];
              const AigLit c0 = rec(litNode(sn.fanin0));
              const AigLit l0 = litCompl(sn.fanin0) ? litNot(c0) : c0;
              const AigLit c1 = rec(litNode(sn.fanin1));
              const AigLit l1 = litCompl(sn.fanin1) ? litNot(c1) : c1;
              memo[u] = makeAndTracked(l0, l1, sn.x_um, sn.y_um);
              return memo[u];
            };
            const AigLit r = rec(root);
            return litCompl(po.lit) ? litNot(r) : r;
          };

          const AigLit f1 = buildCofactor(true);
          const AigLit f0 = buildCofactor(false);
          if (dst.numNodes() + 4u > max_nodes) {
            truncateDstTo(saved_nodes);
            continue;
          }
          const float mx = 0.5f * (src.nodes[root].x_um + src.nodes[pivot_node].x_um);
          const float my = 0.5f * (src.nodes[root].y_um + src.nodes[pivot_node].y_um);
          const AigLit v_lit = makeLit(pivot_node, false);
          AigLit ite = kLitConst0;
          float comb_est_arr = std::numeric_limits<float>::infinity();
          AigLit extra = kLitConst0;
          if (f1 == f0) {
            ite = f1;
            comb_est_arr = evalDstArr(f1);
          } else if (f1 == kLitConst1 && f0 == kLitConst0) {
            ite = v_lit;
            comb_est_arr = evalDstArr(v_lit);
          } else if (f1 == kLitConst0 && f0 == kLitConst1) {
            ite = litNot(v_lit);
            comb_est_arr = evalDstArr(v_lit);
          } else if (f1 == litNot(f0)) {
            // Exact parity absorption: ITE(v, !f0, f0) == XOR(v, f0) (e.g., complementary-data MUX!)
            ite = makeXorTracked(v_lit, f0, src.nodes[root].x_um, src.nodes[root].y_um);
            comb_est_arr = std::max(evalDstArr(v_lit), evalDstArr(f0)) + 1.25f * and_delay_ps;
          } else if (f1 == kLitConst1) {
            ite = makeOrTracked(v_lit, f0, src.nodes[root].x_um, src.nodes[root].y_um);
            comb_est_arr = std::max(evalDstArr(v_lit), evalDstArr(f0)) + 1.0f * and_delay_ps;
          } else if (f0 == kLitConst0) {
            ite = makeAndTracked(v_lit, f1, src.nodes[root].x_um, src.nodes[root].y_um);
            comb_est_arr = std::max(evalDstArr(v_lit), evalDstArr(f1)) + 1.0f * and_delay_ps;
          } else if (f1 == kLitConst0) {
            ite = makeAndTracked(litNot(v_lit), f0, src.nodes[root].x_um, src.nodes[root].y_um);
            comb_est_arr = std::max(evalDstArr(v_lit), evalDstArr(f0)) + 1.0f * and_delay_ps;
          } else if (f0 == kLitConst1) {
            ite = makeOrTracked(litNot(v_lit), f1, src.nodes[root].x_um, src.nodes[root].y_um);
            comb_est_arr = std::max(evalDstArr(v_lit), evalDstArr(f1)) + 1.0f * and_delay_ps;
          } else if (matchOrContains(f0, f1, extra)) {
            // Exact U + !v * V factorization: ITE(v, U, U | V) == U | (!v & V) (2-gate AOI/OAI!)
            const AigLit nv_e = makeAndTracked(litNot(v_lit), extra, mx, my);
            ite = makeOrTracked(f1, nv_e, src.nodes[root].x_um, src.nodes[root].y_um);
            comb_est_arr = std::max(evalDstArr(v_lit) + 1.10f * and_delay_ps,
                                    std::max(evalDstArr(f1), evalDstArr(extra)) + 1.05f * and_delay_ps);
          } else if (matchOrContains(f1, f0, extra)) {
            // Exact U + v * V factorization: ITE(v, U | V, U) == U | (v & V)
            const AigLit v_e = makeAndTracked(v_lit, extra, mx, my);
            ite = makeOrTracked(f0, v_e, src.nodes[root].x_um, src.nodes[root].y_um);
            comb_est_arr = std::max(evalDstArr(v_lit) + 1.10f * and_delay_ps,
                                    std::max(evalDstArr(f0), evalDstArr(extra)) + 1.05f * and_delay_ps);
          } else if (matchAndContains(f1, f0, extra)) {
            // ITE(v, U & V, U) == U & (!v | V)
            const AigLit nv_e = makeOrTracked(litNot(v_lit), extra, mx, my);
            ite = makeAndTracked(f0, nv_e, src.nodes[root].x_um, src.nodes[root].y_um);
            comb_est_arr = std::max(evalDstArr(v_lit) + 1.10f * and_delay_ps,
                                    std::max(evalDstArr(f0), evalDstArr(extra)) + 1.05f * and_delay_ps);
          } else if (matchAndContains(f0, f1, extra)) {
            // ITE(v, U, U & V) == U & (v | V)
            const AigLit v_e = makeOrTracked(v_lit, extra, mx, my);
            ite = makeAndTracked(f1, v_e, src.nodes[root].x_um, src.nodes[root].y_um);
            comb_est_arr = std::max(evalDstArr(v_lit) + 1.10f * and_delay_ps,
                                    std::max(evalDstArr(f1), evalDstArr(extra)) + 1.05f * and_delay_ps);
          } else {
            const AigLit t1 = makeAndTracked(v_lit, f1, mx, my);
            const AigLit t0 = makeAndTracked(litNot(v_lit), f0, mx, my);
            ite = litNot(makeAndTracked(litNot(t1), litNot(t0), src.nodes[root].x_um,
                                        src.nodes[root].y_um));
            comb_est_arr = std::max(evalDstArr(v_lit) + 1.25f * and_delay_ps,
                                    std::max(evalDstArr(f1), evalDstArr(f0)) + 1.15f * and_delay_ps);
          }
          if (!litIsConst(ite) && comb_est_arr < best_est_arr) {
            best_est_arr = comb_est_arr;
            chosen = ite;
          } else {
            truncateDstTo(saved_nodes);
          }
        }
      }
    }

    dst.addPo(chosen, po.sink_x_um, po.sink_y_um, po.ext_cap_ff, po.has_req, po.req_r_ps,
              po.req_f_ps, po.net_id);
    dst.pos.back().live_wire_cap_ff = po.live_wire_cap_ff;
    dst.pos.back().orig_hpwl_um = po.orig_hpwl_um;
    dst.pos.back().sinks = po.sinks;
  }

  dst.recomputeFanouts();
  return dst;
}

PhyCutSet enumeratePhyCuts(const PhyAig& aig, const CutEnumOptions& opts) {
  PhyCutSet cs;
  cs.node_cuts.resize(aig.nodes.size());

  if (!std::isfinite(opts.root_coord_weight) || opts.root_coord_weight < 0) return cs;
  const uint32_t max_k = std::min<uint32_t>(4u, opts.max_k);
  const uint32_t max_cuts = std::max<uint32_t>(4u, opts.max_cuts_per_node);

  auto makeTrivialCut = [&](uint32_t nid) -> PhyCut {
    PhyCut c;
    c.leaves[0] = nid;
    c.size = 1;
    c.truth_table = 0xAAAAu;  // f(x0) = x0
    c.signature = leafSigBit(nid);
    c.x_um = aig.nodes[nid].x_um;
    c.y_um = aig.nodes[nid].y_um;
    c.max_leaf_level = aig.nodes[nid].level;
    c.is_trivial = true;
    return c;
  };

  // CONST0 has empty cut; PIs have trivial cut {pi}.
  for (uint32_t id = 1; id < aig.nodes.size(); ++id) {
    if (aig.nodes[id].is_pi) {
      cs.node_cuts[id].push_back(makeTrivialCut(id));
      continue;
    }

    const auto& n = aig.nodes[id];
    const uint32_t u = litNode(n.fanin0);
    const uint32_t v = litNode(n.fanin1);
    const bool c0 = litCompl(n.fanin0);
    const bool c1 = litCompl(n.fanin1);

    std::vector<PhyCut> cands;
    cands.reserve(cs.node_cuts[u].size() * cs.node_cuts[v].size());

    for (const auto& ca : cs.node_cuts[u]) {
      for (const auto& cb : cs.node_cuts[v]) {
        // Fast popcount pre-filter on union signature isn't exact due to hash collisions,
        // so mergeTwoCuts directly checks exact union size <= max_k.
        PhyCut m;
        if (!mergeTwoCuts(ca, c0, cb, c1, max_k, m)) continue;
        if (m.size == 0) continue;  // Skip degenerate constant cuts

        // Compute virtual physical coordinate (weighted average of root + cut leaves).
        float sx = opts.root_coord_weight * n.x_um;
        float sy = opts.root_coord_weight * n.y_um;
        float sw = opts.root_coord_weight;
        uint32_t max_lvl = 0;
        for (uint8_t i = 0; i < m.size; ++i) {
          const auto& ln = aig.nodes[m.leaves[i]];
          sx += ln.x_um;
          sy += ln.y_um;
          sw += 1.0f;
          max_lvl = std::max(max_lvl, ln.level);
        }
        auto [cx, cy] = aig.clampToCore(sx / sw, sy / sw);
        m.x_um = cx;
        m.y_um = cy;
        m.max_leaf_level = max_lvl;
        cands.push_back(m);
      }
    }

    // Sort smaller cuts first so dominance pruning is O(N^2) with smallest cuts winning.
    std::sort(cands.begin(), cands.end(), [](const PhyCut& a, const PhyCut& b) {
      if (a.size != b.size) return a.size < b.size;
      if (a.max_leaf_level != b.max_leaf_level) return a.max_leaf_level < b.max_leaf_level;
      return a.signature < b.signature;
    });

    // Dominance filtering: drop any cut that is a superset of an already accepted cut.
    std::vector<PhyCut> filtered;
    filtered.reserve(std::min<size_t>(cands.size() + 1, max_cuts + 1));
    for (const auto& c : cands) {
      bool dominated = false;
      for (const auto& kept : filtered) {
        if (isSubsetCut(kept, c)) {
          dominated = true;
          break;
        }
      }
      if (!dominated) {
        filtered.push_back(c);
        if (filtered.size() >= max_cuts) break;
      }
    }

    // Re-sort priority cuts by (max_leaf_level, size) for delay-first visibility,
    // and append trivial cut {id} so fanout nodes can build cuts rooted at `id`.
    std::sort(filtered.begin(), filtered.end(), [](const PhyCut& a, const PhyCut& b) {
      if (a.max_leaf_level != b.max_leaf_level) return a.max_leaf_level < b.max_leaf_level;
      return a.size < b.size;
    });
    filtered.push_back(makeTrivialCut(id));
    cs.node_cuts[id] = std::move(filtered);
  }

  return cs;
}

}  // namespace ecc_placeopt::phymap
