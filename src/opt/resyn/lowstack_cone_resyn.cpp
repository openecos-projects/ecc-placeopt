// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/resyn/lowstack_cone_resyn.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <queue>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"
#include "ieco/eco_transaction.hpp"

namespace ecc_placeopt::opt {
namespace {

bool isArithmeticOrParityAtom(const ieco::DesignView& design, const ieco::TimingView& timing,
                              ieco::MasterId mid, std::string_view out_term) {
  // Pure Liberty/LEF multi-output arithmetic cell detection (FA/HA/ADDF/ADDH have >= 2 outputs)
  // plus pure 3-input RPN truth-table parity detection (XOR3/XNOR3 = 0x96 / 0x69) below.
  uint32_t out_cnt = 0;
  for (const auto& t : design.masterTermNames(mid)) {
    if (!timing.masterOutputFunction(mid, t).empty()) ++out_cnt;
  }
  if (out_cnt >= 2u) return true;
  const auto rpn = timing.masterOutputFunction(mid, out_term);
  if (rpn.empty()) return false;
  std::vector<std::string> ports;
  for (const auto& tok : rpn) {
    if (tok.op == ieco::LogicTermToken::Op::kPort &&
        std::find(ports.begin(), ports.end(), tok.port_name) == ports.end()) {
      ports.push_back(tok.port_name);
    }
  }
  if (ports.size() != 3u) return false;
  uint8_t tt = 0;
  for (uint32_t row = 0; row < 8u; ++row) {
    std::vector<uint8_t> st;
    bool ok = true;
    for (const auto& tok : rpn) {
      using Op = ieco::LogicTermToken::Op;
      if (tok.op == Op::kZero) {
        st.push_back(0);
      } else if (tok.op == Op::kOne) {
        st.push_back(1);
      } else if (tok.op == Op::kPort) {
        auto it = std::find(ports.begin(), ports.end(), tok.port_name);
        const size_t bit = static_cast<size_t>(it - ports.begin());
        st.push_back(static_cast<uint8_t>((row >> bit) & 1u));
      } else if (tok.op == Op::kNot) {
        if (st.empty()) {
          ok = false;
          break;
        }
        st.back() = static_cast<uint8_t>(st.back() ^ 1u);
      } else if (tok.op == Op::kAnd || tok.op == Op::kOr || tok.op == Op::kXor) {
        if (st.size() < 2u) {
          ok = false;
          break;
        }
        const uint8_t b = st.back();
        st.pop_back();
        const uint8_t a = st.back();
        st.pop_back();
        if (tok.op == Op::kAnd) {
          st.push_back(static_cast<uint8_t>(a & b));
        } else if (tok.op == Op::kOr) {
          st.push_back(static_cast<uint8_t>(a | b));
        } else {
          st.push_back(static_cast<uint8_t>(a ^ b));
        }
      } else {
        ok = false;
        break;
      }
    }
    if (!ok || st.size() != 1u) return false;
    if (st.back()) tt |= static_cast<uint8_t>(1u << row);
  }
  return tt == 0x96u || tt == 0x69u;
}

bool isProtectedHfnOrDrvRepeater(const ieco::DesignView& design, const ieco::TimingView& timing,
                                 ieco::InstId inst, ieco::MasterId mid, ieco::NetId onet,
                                 bool allow_branch_aware_repeaters = false,
                                 std::uint32_t max_internal_fanout = 0u) {
  if (!timing.isMasterBuffer(mid) && !timing.isMasterInverter(mid)) return false;
  if (analysis::isDelayCellName(design.masterName(mid))) return true;
  if (allow_branch_aware_repeaters) {
    // Structural branch-aware eligibility (no blind name-prefix exclusion!):
    // Admit bounded-fanout shared repeaters (e.g., FO <= max(max_internal_fanout, 24))
    // so Dynamic PhySyn can split/absorb critical branches while keeping all external
    // side-load sinks preserved as explicit cone PO ports verified by CEC + OpenSTA!
    const std::uint32_t branch_fo_cap =
        (max_internal_fanout > 0u) ? std::max<std::uint32_t>(max_internal_fanout, 24u) : 24u;
    std::uint32_t fanout = 0u;
    for (ieco::PinId p : design.netPins(onet)) {
      if (design.isPinAlive(p) &&
          (design.pinIsIoPort(p) || design.pinDir(p) == ieco::PinDir::kInput)) {
        if (++fanout > branch_fo_cap) return true;
      }
    }
    return (fanout == 0u);
  }
  const std::string_view name = design.instName(inst);
  if (name.rfind("midhfn", 0) == 0 || name.rfind("rd_buf", 0) == 0 ||
      name.rfind("rd_inv", 0) == 0 || name.rfind("drv_buf", 0) == 0 ||
      name.rfind("drv_inv", 0) == 0) {
    return true;
  }
  std::size_t fanout = 0;
  for (ieco::PinId p : design.netPins(onet)) {
    if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput) {
      if (++fanout >= 4u) return true;
    }
  }
  return false;
}

bool isEligibleCombInst(const ieco::DesignView& design, const ieco::TimingView& timing,
                        ieco::InstId inst, bool protect_arithmetic_atoms,
                        bool protect_hfn_repeaters, std::uint32_t max_internal_fanout = 0,
                        bool allow_branch_aware_repeaters = false,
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
  auto isNetProt = [&](ieco::NetId nid) {
    return prot_cache ? prot_cache->isProtected(design, timing, nid)
                      : abc_bridge::isProtectedOrClockOrTristateNet(design, timing, nid);
  };
  ieco::PinId out_pin = ieco::kInvalidId;
  uint32_t out_cnt = 0;
  uint32_t in_cnt = 0;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    if (timing.isClockPin(p)) return false;
    const auto dir = design.pinDir(p);
    if (dir == ieco::PinDir::kInout) return false;
    if (dir == ieco::PinDir::kOutput) {
      out_pin = p;
      ++out_cnt;
    } else if (dir == ieco::PinDir::kInput) {
      ++in_cnt;
      const ieco::NetId inet = design.pinNet(p);
      if (isNetProt(inet)) {
        return false;
      }
    }
  }
  if (out_cnt != 1u || in_cnt == 0u || out_pin == ieco::kInvalidId) return false;
  const ieco::NetId onet = design.pinNet(out_pin);
  if (isNetProt(onet)) {
    return false;
  }
  const bool single_drv = prot_cache ? prot_cache->hasSingleDriver(design, timing, onet)
                                     : (abc_bridge::countNetDrivers(design, onet) == 1u);
  if (!single_drv) return false;
  const bool is_rep = timing.isMasterBuffer(mid) || timing.isMasterInverter(mid);
  const std::uint32_t eff_fo_cap =
      (allow_branch_aware_repeaters && is_rep && max_internal_fanout > 0u)
          ? std::max<std::uint32_t>(max_internal_fanout, 24u)
          : max_internal_fanout;
  if (eff_fo_cap > 0u) {
    std::uint32_t fo = 0;
    for (ieco::PinId p : design.netPins(onet)) {
      if (p != out_pin && design.isPinAlive(p) &&
          (design.pinIsIoPort(p) || design.pinDir(p) == ieco::PinDir::kInput)) {
        ++fo;
        if (fo > eff_fo_cap) return false;
      }
    }
  }
  if (protect_hfn_repeaters &&
      isProtectedHfnOrDrvRepeater(design, timing, inst, mid, onet, allow_branch_aware_repeaters,
                                  max_internal_fanout)) {
    return false;
  }
  if (protect_arithmetic_atoms &&
      isArithmeticOrParityAtom(design, timing, mid, design.pinTermName(out_pin))) {
    return false;
  }
  const auto rpn = timing.masterOutputFunction(mid, design.pinTermName(out_pin));
  return abc_bridge::allConnectedInputsCoveredByRpn(design, inst, rpn);
}

void stripInternalBuffers(ieco::DesignView& design, const ieco::TimingView& timing,
                          const abc_bridge::ExtractedCone& cone,
                          std::vector<ieco::InstId>& spliced_insts) {
  std::unordered_set<ieco::NetId> pi_set(cone.pi_nets.begin(), cone.pi_nets.end());
  std::unordered_set<ieco::NetId> po_set(cone.po_nets.begin(), cone.po_nets.end());

  std::vector<ieco::InstId> kept;
  kept.reserve(spliced_insts.size());
  for (ieco::InstId inst : spliced_insts) {
    if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) continue;
    if (!timing.isMasterBuffer(design.instMaster(inst))) {
      kept.push_back(inst);
      continue;
    }
    ieco::PinId in_pin = ieco::kInvalidId;
    ieco::PinId out_pin = ieco::kInvalidId;
    uint32_t in_cnt = 0;
    for (ieco::PinId p : design.instPins(inst)) {
      if (!design.isPinAlive(p)) continue;
      if (design.pinDir(p) == ieco::PinDir::kInput) {
        in_pin = p;
        ++in_cnt;
      } else if (design.pinDir(p) == ieco::PinDir::kOutput) {
        out_pin = p;
      }
    }
    if (in_cnt != 1u || in_pin == ieco::kInvalidId || out_pin == ieco::kInvalidId) {
      kept.push_back(inst);
      continue;
    }
    const ieco::NetId in_net = design.pinNet(in_pin);
    const ieco::NetId out_net = design.pinNet(out_pin);
    if (in_net == ieco::kInvalidId || out_net == ieco::kInvalidId || in_net == out_net) {
      kept.push_back(inst);
      continue;
    }
    std::size_t out_sinks = 0;
    for (ieco::PinId p : design.netPins(out_net)) {
      if (p != out_pin && design.isPinAlive(p)) ++out_sinks;
    }
    const bool is_iface_in = (pi_set.count(in_net) > 0 || po_set.count(in_net) > 0);
    const bool is_iface_out = (po_set.count(out_net) > 0);
    if (abc_bridge::stripInternalBuffer(is_iface_in, is_iface_out, out_sinks) &&
        design.removeBuffer(inst)) {
      continue;
    }
    kept.push_back(inst);
  }
  spliced_insts = std::move(kept);
}

struct CombStats {
  std::uint32_t comb_gates = 0;
  std::uint32_t complex_5in = 0;
  std::uint32_t complex_4in = 0;
  double area_um2 = 0.0;
};

CombStats measureCombStats(const ieco::DesignView& design, const ieco::TimingView& timing) {
  CombStats st;
  const double dbu = std::max(1, design.dbuPerMicron());
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  for (ieco::InstId inst = 0; inst < design.numInstSlots(); ++inst) {
    if (!design.isInstAlive(inst)) continue;
    if (design.instStatus(inst) == ieco::PlacementStatus::kFixed) continue;
    const ieco::MasterId mid = design.instMaster(inst);
    if (mid == ieco::kInvalidId || !design.isMasterCore(mid)) continue;
    st.area_um2 += static_cast<double>(design.masterSize(mid).area()) * inv_dbu2;
    if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
        timing.isMasterThreeState(mid)) {
      continue;
    }
    ++st.comb_gates;
    uint32_t in_cnt = 0;
    for (ieco::PinId p : design.instPins(inst)) {
      if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput) ++in_cnt;
    }
    if (in_cnt >= 5u) {
      ++st.complex_5in;
    } else if (in_cnt == 4u) {
      ++st.complex_4in;
    }
  }
  return st;
}

}  // namespace

RepeaterBranchInfo classifyRepeaterBranch(const ieco::DesignView& design,
                                          const ieco::TimingView& timing,
                                          ieco::InstId inst,
                                          uint32_t max_internal_fanout,
                                          float critical_slack_cutoff_s) {
  RepeaterBranchInfo info;
  if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) return info;
  const ieco::MasterId mid = design.instMaster(inst);
  if (mid == ieco::kInvalidId) return info;
  info.is_repeater = timing.isMasterBuffer(mid) || timing.isMasterInverter(mid);
  if (!info.is_repeater) return info;
  info.is_delay_cell = analysis::isDelayCellName(design.masterName(mid));

  ieco::PinId out_pin = ieco::kInvalidId;
  for (ieco::PinId p : design.instPins(inst)) {
    if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
      out_pin = p;
      break;
    }
  }
  if (out_pin == ieco::kInvalidId) return info;
  const ieco::NetId onet = design.pinNet(out_pin);
  if (abc_bridge::isProtectedOrClockOrTristateNet(design, timing, onet)) {
    return info;
  }
  for (ieco::PinId p : design.netPins(onet)) {
    if (p == out_pin || !design.isPinAlive(p)) continue;
    if (!design.pinIsIoPort(p) && design.pinDir(p) != ieco::PinDir::kInput) continue;
    ++info.total_fanout;
    const float slk = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    if (std::isfinite(slk) && slk <= critical_slack_cutoff_s) {
      ++info.critical_fanout;
    } else {
      ++info.side_fanout;
    }
  }
  info.admissible_branch_aware =
      !info.is_delay_cell &&
      isEligibleCombInst(design, timing, inst, /*protect_arithmetic_atoms=*/false,
                         /*protect_hfn_repeaters=*/true, max_internal_fanout,
                         /*allow_branch_aware_repeaters=*/true);
  return info;
}

bool isLowStackWindowGate(const ieco::DesignView& design, const ieco::TimingView& timing,
                          ieco::InstId inst, uint32_t max_internal_fanout,
                          bool allow_branch_aware_repeaters,
                          abc_bridge::NetProtectionCache* prot_cache) {
  // Multi-output arithmetic cells (ADDF/ADDH/FA/HA) are already excluded by `out_cnt != 1u`
  // inside isEligibleCombInst; allow single-output XOR3/XNOR3 inside Phase 2 PhySyn cones
  // so drive-capped X4 parity chains (e.g. multiplier trees) can be decomposed when beneficial.
  return isEligibleCombInst(design, timing, inst, false, true, max_internal_fanout,
                            allow_branch_aware_repeaters, prot_cache);
}

LowStackPhysicalLens captureLowStackPhysicalLens(
    ieco::EcoSession& session, const std::unordered_set<ieco::InstId>& orig_comb_insts,
    const std::unordered_set<ieco::NetId>& orig_nets, const std::string& scope,
    bool protect_arithmetic_atoms, bool capture_window_timing) {
  LowStackPhysicalLens lens;
  auto& design = session.design();
  auto& timing = session.timing();
  timing.updateIncremental();
  timing.ensureRequiredsReady();

  // Memoize net-level clock/inout/dont_touch/multi-driver protection across the entire
  // read-only lens snapshot so mega-fanout broadcast nets (10k-300k sinks) are scanned
  // once in O(F) rather than O(F^2) across every sink gate.
  abc_bridge::NetProtectionCache prot_cache(design.numNetSlots());

  // 1. Capture post-HFN physical arrival, slew, and load-cap ceiling for every original net.
  constexpr auto late = ieco::CornerMode::kLate;
  if (capture_window_timing) {
    // Preserve the post-repair criticality used to order original gates.
    // Arrival, slew and receiver RATs for mapping are read together on the
    // actual design after removing the temporary buffers.
    for (auto i : orig_comb_insts) {
      if (!design.isInstAlive(i)) continue;
      for (auto p : design.instPins(i)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
        const auto sl = timing.pinWorstSlack(p, late);
        if (std::isfinite(sl) && std::abs(sl) < 1e-3f)
          lens.seed_slack_s[i] = sl;
      }
    }
  }
  for (ieco::NetId n : orig_nets) {
    if (prot_cache.isProtected(design, timing, n)) continue;
    const ieco::PinId drv = design.netDriverPin(n);
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      const float ar = timing.pinArrival(drv, late, ieco::RiseFall::kRise);
      const float af = timing.pinArrival(drv, late, ieco::RiseFall::kFall);
      if (std::isfinite(ar) || std::isfinite(af)) {
        const float r_ps = std::isfinite(ar) ? (ar * 1e12f) : (af * 1e12f);
        const float f_ps = std::isfinite(af) ? (af * 1e12f) : (ar * 1e12f);
        lens.pi_arrivals_ps[n] = {r_ps, f_ps};
      }
      const float sr = timing.pinSlew(drv, late, ieco::RiseFall::kRise);
      const float sf = timing.pinSlew(drv, late, ieco::RiseFall::kFall);
      const float sr_ps = (std::isfinite(sr) && sr > 0.0f && sr < 1e-6f) ? (sr * 1e12f) : 0.0f;
      const float sf_ps = (std::isfinite(sf) && sf > 0.0f && sf < 1e-6f) ? (sf * 1e12f) : 0.0f;
      lens.pi_slews_ps[n] = {sr_ps, sf_ps};
    }
    float cap_r = 0.0f, cap_f = 0.0f;
    for (ieco::PinId p : design.netPins(n)) {
      if (!design.isPinAlive(p) || p == drv) continue;
      cap_r += std::max(0.0f, timing.pinInputCap(p, late, ieco::RiseFall::kRise));
      cap_f += std::max(0.0f, timing.pinInputCap(p, late, ieco::RiseFall::kFall));
    }
    if (cap_r > 0.0f || cap_f > 0.0f) {
      lens.po_cap_ceiling_ff[n] = {cap_r * 1e15f, cap_f * 1e15f};
    }
  }

  // 2. Build live post-HFN combinational reverse graph (traversing THROUGH temp HFN/RD repeaters)
  //    and backward-collect Top-XX% critical ORIGINAL combinational gates ranked by physical slack!
  std::vector<ieco::InstId> live_comb;
  std::unordered_map<ieco::InstId, std::uint32_t> live_idx;
  std::vector<uint8_t> is_elig_orig;
  std::size_t eligible_orig_total = 0;
  for (ieco::InstId inst = 0; inst < design.numInstSlots(); ++inst) {
    if (!design.isInstAlive(inst)) continue;
    const ieco::MasterId mid = design.instMaster(inst);
    if (mid == ieco::kInvalidId) continue;
    if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid)) continue;
    const std::uint32_t idx = static_cast<std::uint32_t>(live_comb.size());
    live_idx[inst] = idx;
    live_comb.push_back(inst);
    const bool elig =
        (orig_comb_insts.count(inst) > 0) &&
        isEligibleCombInst(design, timing, inst, protect_arithmetic_atoms, false, 0, false,
                           &prot_cache);
    is_elig_orig.push_back(elig ? 1u : 0u);
    if (elig) {
      ++eligible_orig_total;
    }
  }
  const std::size_t M = live_comb.size();
  if (M == 0u || eligible_orig_total == 0u) return lens;

  if (scope == "full") {
    for (std::uint32_t u = 0; u < M; ++u) {
      if (is_elig_orig[u]) {
        lens.selected_insts.insert(live_comb[u]);
      }
    }
    lens.valid = !lens.selected_insts.empty();
    return lens;
  }

  std::vector<std::vector<std::uint32_t>> rev_adj(M);
  for (std::uint32_t u = 0; u < M; ++u) {
    const ieco::InstId inst = live_comb[u];
    for (ieco::PinId p : design.instPins(inst)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::NetId inet = design.pinNet(p);
      if (prot_cache.isProtected(design, timing, inet)) {
        continue;
      }
      const ieco::PinId drv = design.netDriverPin(inet);
      if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) continue;
      auto it = live_idx.find(design.pinInst(drv));
      if (it != live_idx.end() && it->second != u) rev_adj[u].push_back(it->second);
    }
  }

  double target_frac = 0.30;
  if (scope.rfind("top", 0) == 0 && scope.size() > 3) {
    try {
      const double pct = std::stod(scope.substr(3));
      if (std::isfinite(pct) && pct > 0.0 && pct <= 100.0) target_frac = pct / 100.0;
    } catch (...) {
    }
  }
  const std::size_t target_cnt = std::max<std::size_t>(
      1u, static_cast<std::size_t>(std::ceil(target_frac * eligible_orig_total)));

  std::vector<std::pair<float, ieco::PinId>> eps;
  for (ieco::PinId ep : timing.allEndpointPins()) {
    if (!design.isPinAlive(ep)) continue;
    const float sl = timing.pinWorstSlack(ep, late);
    eps.emplace_back(std::isfinite(sl) ? sl : 1e9f, ep);
  }
  std::sort(eps.begin(), eps.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first < b.first;
    return a.second < b.second;
  });

  std::vector<uint8_t> vis_bwd(M, 0u);
  for (const auto& [sl, ep] : eps) {
    (void)sl;
    if (lens.selected_insts.size() >= target_cnt) break;
    const ieco::NetId enet = design.pinNet(ep);
    if (enet == ieco::kInvalidId || !design.isNetAlive(enet)) continue;
    const ieco::PinId drv = design.netDriverPin(enet);
    if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) continue;
    auto it = live_idx.find(design.pinInst(drv));
    if (it == live_idx.end() || vis_bwd[it->second]) continue;

    std::queue<std::uint32_t> bq;
    vis_bwd[it->second] = 1u;
    bq.push(it->second);
    while (!bq.empty()) {
      const std::uint32_t cur = bq.front();
      bq.pop();
      const ieco::InstId cinst = live_comb[cur];
      if (is_elig_orig[cur]) {
        lens.selected_insts.insert(cinst);
      }
      for (std::uint32_t prev : rev_adj[cur]) {
        if (vis_bwd[prev]) continue;
        const ieco::InstId pinst = live_comb[prev];
        if (design.instName(pinst).rfind("midhfn", 0) == 0) {
          // Only cross a global HFN broadcast tree if it is actually near this endpoint's
          // critical slack (prevents non-critical global stall/reset nets from pulling 80% of chip).
          float psl = std::numeric_limits<float>::infinity();
          for (ieco::PinId pp : design.instPins(pinst)) {
            if (design.isPinAlive(pp) && design.pinDir(pp) == ieco::PinDir::kOutput) {
              psl = std::min(psl, timing.pinWorstSlack(pp, late));
            }
          }
          if (std::isfinite(sl) && std::isfinite(psl) && psl > sl + 250e-12f) continue;
        }
        vis_bwd[prev] = 1u;
        bq.push(prev);
      }
    }
  }
  lens.valid = !lens.selected_insts.empty();
  std::clog << "[LOWSTACK-LENS] scope=" << scope << " orig_eligible=" << eligible_orig_total
            << " selected=" << lens.selected_insts.size()
            << " pi_arrs=" << lens.pi_arrivals_ps.size()
            << " po_caps=" << lens.po_cap_ceiling_ff.size() << "\n";
  return lens;
}

LowStackConeResynResult runLowStackConeResyn(ieco::EcoSession& session,
                                             const LowStackConeResynOptions& opts) {
  LowStackConeResynResult res;
#if !ECC_PLACEOPT_HAS_ABC
  (void)session;
  (void)opts;
  res.error = "abc_not_compiled";
  return res;
#else
  auto& design = session.design();
  auto& timing = session.timing();
  timing.updateIncremental();
  timing.ensureRequiredsReady();

  const auto st_before = measureCombStats(design, timing);
  res.gates_before = st_before.comb_gates;
  res.complex_5in_before = st_before.complex_5in;
  res.complex_4in_before = st_before.complex_4in;
  res.area_before_um2 = st_before.area_um2;

  abc_bridge::AbcLibraryOptions map_lib_opts;
  map_lib_opts.max_stack_depth = 3;
  map_lib_opts.forbid_complex_gates = true;
  map_lib_opts.exclude_delay_cells = true;
  map_lib_opts.respect_dont_use = opts.respect_dont_use;
  map_lib_opts.fastest_vt_only = true;
  map_lib_opts.max_inputs = std::min<uint32_t>(5u, opts.max_inputs);

  abc_bridge::AbcLibraryOptions extract_lib_opts;
  extract_lib_opts.max_stack_depth = 0;
  extract_lib_opts.forbid_complex_gates = false;
  extract_lib_opts.exclude_delay_cells = false;
  extract_lib_opts.respect_dont_use = false;
  extract_lib_opts.fastest_vt_only = false;
  extract_lib_opts.max_inputs = 6;

  const auto genlib = abc_bridge::buildGenlibFromIeco(design, timing, map_lib_opts);
  const auto map_scl = abc_bridge::buildSclLibFromIeco(design, timing, map_lib_opts);
  const auto extract_scl = abc_bridge::buildSclLibFromIeco(design, timing, extract_lib_opts);
  if (genlib.gate_count == 0u || !map_scl) {
    res.error = "failed_to_build_lowstack_abc_library";
    return res;
  }

  // 1. Collect all alive combinational instances and mark eligible subset.
  abc_bridge::NetProtectionCache prot_cache(design.numNetSlots());
  std::vector<ieco::InstId> all_comb;
  std::unordered_map<ieco::InstId, std::uint32_t> comb_idx;
  std::vector<uint8_t> is_eligible;
  for (ieco::InstId inst = 0; inst < design.numInstSlots(); ++inst) {
    if (!design.isInstAlive(inst)) continue;
    const ieco::MasterId mid = design.instMaster(inst);
    if (mid == ieco::kInvalidId) continue;
    if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid)) continue;
    const std::uint32_t idx = static_cast<std::uint32_t>(all_comb.size());
    comb_idx[inst] = idx;
    all_comb.push_back(inst);
    is_eligible.push_back(isEligibleCombInst(design, timing, inst, opts.protect_arithmetic_atoms,
                                             opts.protect_hfn_repeaters, opts.max_internal_fanout,
                                             false, &prot_cache)
                              ? 1u
                              : 0u);
  }
  const std::size_t N = all_comb.size();
  if (N == 0u) {
    res.error = "no_combinational_instances";
    return res;
  }

  // 2. Build combinational DAG and compute blackbox-barrier strata via Kahn's BFS.
  std::vector<std::vector<std::uint32_t>> fwd_adj(N);
  std::vector<std::vector<std::uint32_t>> rev_adj(N);
  std::vector<std::uint32_t> indeg(N, 0u);
  for (std::uint32_t u = 0; u < N; ++u) {
    const ieco::InstId inst = all_comb[u];
    std::unordered_set<std::uint32_t> added_v;
    for (ieco::PinId op : design.instPins(inst)) {
      if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
      const ieco::NetId onet = design.pinNet(op);
      if (prot_cache.isProtected(design, timing, onet)) {
        continue;
      }
      for (ieco::PinId sp : design.netPins(onet)) {
        if (sp == op || !design.isPinAlive(sp) || design.pinIsIoPort(sp) ||
            design.pinDir(sp) != ieco::PinDir::kInput) {
          continue;
        }
        auto it = comb_idx.find(design.pinInst(sp));
        if (it == comb_idx.end() || it->second == u) continue;
        if (added_v.insert(it->second).second) {
          fwd_adj[u].push_back(it->second);
          rev_adj[it->second].push_back(u);
          ++indeg[it->second];
        }
      }
    }
  }

  std::vector<std::uint32_t> in_depth(N, 0u);
  std::vector<std::uint32_t> topo_pos(N, std::numeric_limits<std::uint32_t>::max());
  std::queue<std::uint32_t> kq;
  for (std::uint32_t u = 0; u < N; ++u) {
    if (indeg[u] == 0u) kq.push(u);
  }
  std::uint32_t topo_ctr = 0;
  while (!kq.empty()) {
    const std::uint32_t u = kq.front();
    kq.pop();
    topo_pos[u] = topo_ctr++;
    const std::uint32_t out_d = is_eligible[u] ? in_depth[u] : (in_depth[u] + 1u);
    for (std::uint32_t v : fwd_adj[u]) {
      if (out_d > in_depth[v]) in_depth[v] = out_d;
      if (--indeg[v] == 0u) kq.push(v);
    }
  }
  std::size_t eligible_total = 0;
  for (std::uint32_t u = 0; u < N; ++u) {
    if (topo_pos[u] == std::numeric_limits<std::uint32_t>::max()) is_eligible[u] = 0u;
    if (is_eligible[u]) ++eligible_total;
  }

  // 3. Select target gates (from pre-captured Post-HFN physical lens if provided, else live STA).
  std::vector<uint8_t> selected(N, 0u);
  if (opts.physical_lens != nullptr && opts.physical_lens->valid) {
    for (std::uint32_t u = 0; u < N; ++u) {
      if (is_eligible[u] && opts.physical_lens->selected_insts.count(all_comb[u]) > 0) {
        selected[u] = 1u;
      }
    }
  } else if (opts.scope == "full") {
    for (std::uint32_t u = 0; u < N; ++u) selected[u] = is_eligible[u];
  } else {
    double target_frac = 0.30;
    if (opts.scope.rfind("top", 0) == 0 && opts.scope.size() > 3) {
      try {
        const double pct = std::stod(opts.scope.substr(3));
        if (std::isfinite(pct) && pct > 0.0 && pct <= 100.0) target_frac = pct / 100.0;
      } catch (...) {
      }
    }
    const std::size_t target_cnt =
        std::max<std::size_t>(1u, static_cast<std::size_t>(std::ceil(target_frac * eligible_total)));
    std::vector<std::pair<float, ieco::PinId>> eps;
    for (ieco::PinId ep : timing.allEndpointPins()) {
      if (!design.isPinAlive(ep)) continue;
      const float sl = timing.pinWorstSlack(ep, ieco::CornerMode::kLate);
      eps.emplace_back(std::isfinite(sl) ? sl : 1e9f, ep);
    }
    std::sort(eps.begin(), eps.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second < b.second;
    });

    std::vector<uint8_t> vis_bwd(N, 0u);
    std::size_t selected_cnt = 0;
    for (const auto& [sl, ep] : eps) {
      (void)sl;
      if (selected_cnt >= target_cnt) break;
      const ieco::NetId enet = design.pinNet(ep);
      if (enet == ieco::kInvalidId || !design.isNetAlive(enet)) continue;
      const ieco::PinId drv = design.netDriverPin(enet);
      if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) continue;
      auto it = comb_idx.find(design.pinInst(drv));
      if (it == comb_idx.end() || vis_bwd[it->second]) continue;

      std::queue<std::uint32_t> bq;
      vis_bwd[it->second] = 1u;
      bq.push(it->second);
      while (!bq.empty()) {
        const std::uint32_t cur = bq.front();
        bq.pop();
        if (is_eligible[cur] && !selected[cur]) {
          selected[cur] = 1u;
          ++selected_cnt;
        }
        for (std::uint32_t p : rev_adj[cur]) {
          if (!vis_bwd[p]) {
            vis_bwd[p] = 1u;
            bq.push(p);
          }
        }
      }
    }
  }

  // 4. Process each convex stratum in topological order with 100% live post-strip SAT CEC.
  std::map<std::uint32_t, std::vector<std::uint32_t>> layers;
  for (std::uint32_t u = 0; u < N; ++u) {
    if (selected[u]) layers[in_depth[u]].push_back(u);
  }

  const auto core_box = design.coreBox();
  const double dbu = std::max(1, design.dbuPerMicron());
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const double placeable_area_um2 = analysis::computePlaceableAreaUm2(design);
  const double initial_util = analysis::computePlaceableUtilization(design);
  const bool use_pareto = opts.enable_pareto_select && !opts.pick_min_delay;
  const double eff_max_util = (opts.max_utilization > 0.0) ? opts.max_utilization : 0.88;
  std::clog << "[LOWSTACK-RESYN] scope=" << opts.scope
            << " mode=" << (opts.pick_min_delay ? "min-delay" : (use_pareto ? "pr600-pareto" : "single-bal"))
            << " map_lib_gates=" << genlib.gate_count << " eligible=" << eligible_total
            << " layers=" << layers.size() << " before_comb=" << st_before.comb_gates
            << " >=5in=" << st_before.complex_5in << " 4in=" << st_before.complex_4in
            << " area=" << st_before.area_um2 << "um2"
            << " util=" << (initial_util * 100.0) << "% max_util=" << (eff_max_util * 100.0) << "%\n";

  for (auto& [layer_id, nodes] : layers) {
    if (nodes.size() < 4u) continue;
    std::sort(nodes.begin(), nodes.end(),
              [&](std::uint32_t a, std::uint32_t b) { return topo_pos[a] < topo_pos[b]; });

    abc_bridge::ExtractedCone cone;
    cone.cone_insts.reserve(nodes.size());
    std::unordered_set<ieco::InstId> layer_set;
    layer_set.reserve(nodes.size() * 2u);
    double sum_x = 0.0, sum_y = 0.0;
    for (std::uint32_t u : nodes) {
      const ieco::InstId inst = all_comb[u];
      if (!design.isInstAlive(inst)) continue;
      cone.cone_insts.push_back(inst);
      layer_set.insert(inst);
      const auto loc = design.instLocation(inst);
      sum_x += static_cast<double>(loc.x);
      sum_y += static_cast<double>(loc.y);
      cone.orig_physical_area_um2 +=
          static_cast<double>(design.masterSize(design.instMaster(inst)).area()) * inv_dbu2;
    }
    if (cone.cone_insts.size() < 4u) continue;

    std::unordered_set<ieco::NetId> internal_driven;
    internal_driven.reserve(cone.cone_insts.size() * 2u);
    for (ieco::InstId inst : cone.cone_insts) {
      for (ieco::PinId p : design.instPins(inst)) {
        if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
          const ieco::NetId n = design.pinNet(p);
          if (n != ieco::kInvalidId && design.isNetAlive(n)) internal_driven.insert(n);
        }
      }
    }
    std::unordered_set<ieco::NetId> seen_pi, seen_po;
    for (ieco::InstId inst : cone.cone_insts) {
      for (ieco::PinId p : design.instPins(inst)) {
        if (!design.isPinAlive(p)) continue;
        const ieco::NetId n = design.pinNet(p);
        if (n == ieco::kInvalidId || !design.isNetAlive(n)) continue;
        if (design.pinDir(p) == ieco::PinDir::kInput) {
          if (internal_driven.find(n) == internal_driven.end() && seen_pi.insert(n).second) {
            cone.pi_net_to_idx[n] = static_cast<uint32_t>(cone.pi_nets.size());
            cone.pi_nets.push_back(n);
          }
        } else if (design.pinDir(p) == ieco::PinDir::kOutput) {
          bool drives_outside = false;
          for (ieco::PinId sp : design.netPins(n)) {
            if (sp == p || !design.isPinAlive(sp)) continue;
            if (design.pinIsIoPort(sp) || layer_set.find(design.pinInst(sp)) == layer_set.end()) {
              drives_outside = true;
              break;
            }
          }
          if (drives_outside && seen_po.insert(n).second) {
            cone.po_net_to_idx[n] = static_cast<uint32_t>(cone.po_nets.size());
            cone.po_nets.push_back(n);
          }
        }
      }
    }
    for (ieco::NetId n : internal_driven) {
      if (seen_po.find(n) == seen_po.end()) cone.internal_nets.push_back(n);
    }
    if (!cone.valid()) continue;

    if (abc_bridge::hasExternalCombinationalReentry(design, timing, layer_set, cone.pi_nets,
                                                    cone.po_nets)) {
      continue;
    }

    const int64_t cx = static_cast<int64_t>(std::llround(sum_x / cone.cone_insts.size()));
    const int64_t cy = static_cast<int64_t>(std::llround(sum_y / cone.cone_insts.size()));
    cone.centroid_dbu = {
        static_cast<int32_t>(std::clamp<int64_t>(cx, core_box.xl, core_box.xh)),
        static_cast<int32_t>(std::clamp<int64_t>(cy, core_box.yl, core_box.yh))};

    // Populate relative PI arrivals (ps) & optional Post-HFN boundary load ceilings / PI slews.
    {
      float min_arr_ps = std::numeric_limits<float>::infinity();
      std::vector<std::pair<float, float>> raw_arr(cone.pi_nets.size(), {0.0f, 0.0f});
      std::vector<uint8_t> has_arr(cone.pi_nets.size(), 0u);
      const bool use_lens = (opts.physical_lens != nullptr && opts.physical_lens->valid);
      if (use_lens) {
        cone.pi_slew_override_ps.resize(cone.pi_nets.size(), {0.0f, 0.0f});
        cone.po_cap_ceiling_ff.resize(cone.po_nets.size(), {0.0f, 0.0f});
        for (std::size_t i = 0; i < cone.po_nets.size(); ++i) {
          auto it = opts.physical_lens->po_cap_ceiling_ff.find(cone.po_nets[i]);
          if (it != opts.physical_lens->po_cap_ceiling_ff.end()) {
            cone.po_cap_ceiling_ff[i] = it->second;
          }
        }
      }
      for (std::size_t i = 0; i < cone.pi_nets.size(); ++i) {
        if (use_lens) {
          auto sit = opts.physical_lens->pi_slews_ps.find(cone.pi_nets[i]);
          if (sit != opts.physical_lens->pi_slews_ps.end()) {
            cone.pi_slew_override_ps[i] = sit->second;
          }
          auto ait = opts.physical_lens->pi_arrivals_ps.find(cone.pi_nets[i]);
          if (ait != opts.physical_lens->pi_arrivals_ps.end()) {
            raw_arr[i] = ait->second;
            has_arr[i] = 1u;
            min_arr_ps = std::min(min_arr_ps, std::min(ait->second.first, ait->second.second));
            continue;
          }
        }
        const ieco::PinId drv = design.netDriverPin(cone.pi_nets[i]);
        if (drv == ieco::kInvalidId || !design.isPinAlive(drv)) continue;
        const float ar = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float af = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        if (std::isfinite(ar) || std::isfinite(af)) {
          const float r_ps = std::isfinite(ar) ? (ar * 1e12f) : (af * 1e12f);
          const float f_ps = std::isfinite(af) ? (af * 1e12f) : (ar * 1e12f);
          raw_arr[i] = {r_ps, f_ps};
          has_arr[i] = 1u;
          min_arr_ps = std::min(min_arr_ps, std::min(r_ps, f_ps));
        }
      }
      if (std::isfinite(min_arr_ps)) {
        // In physical-lens scl-bal mode, anchor PI arrival window to top 1200ps so
        // 5-11ns arrival spans don't inflate 6% relaxation; in min-delay / Phase-0
        // Oracle mode, preserve exact relative arrival spread (raw_arr - min_arr).
        float base_arr_ps = min_arr_ps;
        float max_span_ps = 50000.0f;
        if (use_lens && !opts.pick_min_delay) {
          float max_arr_ps = min_arr_ps;
          for (std::size_t i = 0; i < cone.pi_nets.size(); ++i) {
            if (has_arr[i]) {
              max_arr_ps = std::max(max_arr_ps, std::max(raw_arr[i].first, raw_arr[i].second));
            }
          }
          base_arr_ps = std::max(min_arr_ps, max_arr_ps - 1200.0f);
          max_span_ps = 1200.0f;
        }
        cone.pi_arrival_ps.resize(cone.pi_nets.size(), {0.0f, 0.0f});
        for (std::size_t i = 0; i < cone.pi_nets.size(); ++i) {
          if (has_arr[i]) {
            cone.pi_arrival_ps[i] = {
                std::clamp(raw_arr[i].first - base_arr_ps, 0.0f, max_span_ps),
                std::clamp(raw_arr[i].second - base_arr_ps, 0.0f, max_span_ps)};
          }
        }
        cone.has_pi_arrivals = true;
      }
    }

    const double cur_cell_area_um2 = analysis::computeMovableStdCellAreaUm2(design);
    const double cur_util =
        (placeable_area_um2 > 0.0) ? (cur_cell_area_um2 / placeable_area_um2) : 0.0;

    abc_bridge::DeepParetoGenOptions dp_opts;
    dp_opts.strip_internal_buffers = true;
    dp_opts.recover_area = !opts.pick_min_delay;
    dp_opts.include_min_delay = true;
    dp_opts.include_area_only = use_pareto;
    if (opts.pick_min_delay) {
      dp_opts.scl_relax_ratios = {};
    } else if (use_pareto) {
      // PR #600 exact multi-point Delay-Area Pareto sweep!
      dp_opts.scl_relax_ratios = {0.06, 0.12, 0.22, 0.35};
    } else {
      dp_opts.scl_relax_ratios = {opts.relax_ratio};
    }
    dp_opts.existing_cell_area_um2 = cur_cell_area_um2;
    dp_opts.core_area_um2 = placeable_area_um2;
    dp_opts.max_utilization = eff_max_util;
    dp_opts.max_post_map_gates = 0;
    dp_opts.max_gate_expansion_ratio = use_pareto ? opts.max_gate_expansion_ratio : 3.0;
    dp_opts.strict_no_cmd_fallback = false;

    abc::Abc_Ntk_t* golden_aig = nullptr;
    const std::string pfx = "lsr_l" + std::to_string(layer_id);
    auto cands = abc_bridge::generateAbcDeepParetoCandidates(
        design, timing, genlib, &map_scl, &extract_scl, cone, dp_opts, pfx, &golden_aig);
    if (cands.empty() || !golden_aig) {
      if (golden_aig) {
        std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
        abc_bridge::deleteAbcNtkLocked(golden_aig);
      }
      continue;
    }

    std::size_t pick_idx = cands.size();
    double picked_pareto_score = 0.0;
    if (use_pareto) {
      // PR #600 Delay-Area-Utilization Pareto selection across all SAT-CEC-verified points.
      const double eff_area_w =
          opts.area_delay_weight + ((cur_util > 0.80) ? (15.0 * (cur_util - 0.80)) : 0.0);
      const double orig_g = static_cast<double>(std::max<std::size_t>(1u, cone.cone_insts.size()));
      double best_score = -1e18;
      std::ostringstream pareto_trace;
      pareto_trace.setf(std::ios::fixed);
      pareto_trace.precision(2);
      for (std::size_t i = 0; i < cands.size(); ++i) {
        const auto& c = cands[i];
        const double delay_gain_pct =
            (c.orig_delay_ps > 0.0)
                ? (100.0 * (c.orig_delay_ps - c.mapper_delay_ps) / c.orig_delay_ps)
                : c.est_delay_gain_pct;
        const double layer_dutil =
            (placeable_area_um2 > 0.0)
                ? ((c.mapped_area_um2 - cone.orig_physical_area_um2) / placeable_area_um2)
                : 0.0;
        const double est_util_after = cur_util + layer_dutil;
        const double cum_dutil = est_util_after - initial_util;
        const double high_gain_util_cap =
            (delay_gain_pct >= 25.0) ? std::min(opts.high_gain_util_ceiling, initial_util + 0.015)
                                     : (initial_util + 0.005);

        const bool area_relief_ok = (layer_dutil <= -0.005 && delay_gain_pct >= -1.0);
        const bool delay_ok =
            (c.orig_delay_ps <= 0.0) || (delay_gain_pct >= opts.min_delay_gain_pct) || area_relief_ok;
        const bool util_ok = (placeable_area_um2 <= 0.0) ||
                             (est_util_after <= eff_max_util || est_util_after <= high_gain_util_cap);
        const bool dutil_ok = (placeable_area_um2 <= 0.0) || (cum_dutil <= opts.max_util_delta);
        const bool ratio_ok =
            (static_cast<double>(c.retained_gate_count) <= orig_g * opts.max_gate_expansion_ratio);
        const bool feasible = delay_ok && util_ok && dutil_ok && ratio_ok;

        const double util_growth_pct = std::max(0.0, 100.0 * layer_dutil);
        const double bloat_pct =
            std::max(0.0, 100.0 * (static_cast<double>(c.retained_gate_count) / orig_g - 1.15));
        const double score =
            delay_gain_pct - eff_area_w * util_growth_pct - 0.25 * bloat_pct;

        if (i > 0) pareto_trace << " | ";
        pareto_trace << c.label << "(g=" << delay_gain_pct << "%,du=" << (layer_dutil * 100.0)
                     << "%,r=" << (static_cast<double>(c.retained_gate_count) / orig_g)
                     << ",sc=" << score;
        if (!feasible) {
          pareto_trace << ",rej=";
          if (!delay_ok) pareto_trace << "gain";
          else if (!util_ok) pareto_trace << "util";
          else if (!dutil_ok) pareto_trace << "dutil";
          else pareto_trace << "ratio";
        }
        pareto_trace << ")";

        if (feasible && (score > 0.0 || area_relief_ok) && score > best_score) {
          best_score = score;
          pick_idx = i;
          picked_pareto_score = score;
        }
      }
      if (pick_idx >= cands.size()) {
        std::clog << "[LOWSTACK-PARETO] layer=" << layer_id
                  << " skipped (no feasible Pareto winner; w=" << eff_area_w << "): "
                  << pareto_trace.str() << "\n";
        std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
        abc_bridge::deleteAbcNtkLocked(golden_aig);
        golden_aig = nullptr;
        continue;
      }
      std::clog << "[LOWSTACK-PARETO] layer=" << layer_id << " picked=" << cands[pick_idx].label
                << " score=" << picked_pareto_score << " w=" << eff_area_w << " :: "
                << pareto_trace.str() << "\n";
    } else {
      pick_idx = 0;
      const std::string want_prefix = opts.pick_min_delay ? "scl-min-delay" : "scl-bal-";
      for (std::size_t i = 0; i < cands.size(); ++i) {
        if (cands[i].label.rfind(want_prefix, 0) == 0) {
          pick_idx = i;
          break;
        }
      }
      // Per-layer delay guard for legacy single-bal mode.
      if (!opts.pick_min_delay && cands[pick_idx].orig_delay_ps > 0.0 &&
          cands[pick_idx].mapper_delay_ps > cands[pick_idx].orig_delay_ps * 1.03) {
        bool rescued = false;
        for (std::size_t i = 0; i < cands.size(); ++i) {
          if (cands[i].label.rfind("scl-min-delay", 0) == 0 &&
              cands[i].mapper_delay_ps <= cands[i].orig_delay_ps * 1.02 &&
              (cone.orig_physical_area_um2 <= 0.0 ||
               cands[i].mapped_area_um2 <= cone.orig_physical_area_um2 * 1.15)) {
            pick_idx = i;
            rescued = true;
            break;
          }
        }
        if (!rescued) {
          std::clog << "[LOWSTACK-RESYN] layer=" << layer_id << " skipped (delay_ps="
                    << cands[pick_idx].orig_delay_ps << "->" << cands[pick_idx].mapper_delay_ps
                    << " > +3%)\n";
          std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
          abc_bridge::deleteAbcNtkLocked(golden_aig);
          golden_aig = nullptr;
          continue;
        }
      }
    }
    const auto& picked = cands[pick_idx];

    ieco::EcoTransaction tx(design);
    auto edit = abc_bridge::spliceConeIntoDesign(design, cone, picked.mapped_cone);
    std::vector<ieco::InstId> live_insts = edit.created_insts;
    stripInternalBuffers(design, timing, cone, live_insts);

    std::string cec_err;
    bool live_cec_ok = false;
    {
      std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
      live_cec_ok = abc_bridge::verifyLiveSubcircuitEquivalenceLocked(
          design, timing, cone.pi_nets, cone.po_nets, live_insts, golden_aig, &cec_err);
      abc_bridge::deleteAbcNtkLocked(golden_aig);
      golden_aig = nullptr;
    }
    if (!live_cec_ok) {
      tx.rollback();
      res.error = "live_sat_cec_failed_layer_" + std::to_string(layer_id) + ":" + cec_err;
      return res;
    }

    if (opts.max_utilization > 0.0) {
      const double util_after = analysis::computePlaceableUtilization(design);
      if (util_after > opts.max_utilization) {
        tx.rollback();
        std::clog << "[LOWSTACK-RESYN] layer=" << layer_id << " skipped (util=" << (util_after * 100.0)
                  << "% > cap=" << (opts.max_utilization * 100.0) << "%)\n";
        continue;
      }
    }

    for (ieco::InstId inst : live_insts) {
      if (!design.isInstAlive(inst)) continue;
      auto pt = design.instLocation(inst);
      pt.x = std::clamp(pt.x, core_box.xl, core_box.xh);
      pt.y = std::clamp(pt.y, core_box.yl, core_box.yh);
      design.moveInst(inst, pt, ieco::Orient::kN, ieco::PlacementStatus::kPlaced);
    }

    tx.commit();
    ++res.layers_spliced;
    ++res.layers_cec_proven;
    std::clog << "[LOWSTACK-RESYN] layer=" << layer_id << " label=" << picked.label
              << " gates=" << cone.cone_insts.size() << "->" << live_insts.size()
              << " delay_ps=" << picked.orig_delay_ps << "->" << picked.mapper_delay_ps
              << " area_um2=" << cone.orig_physical_area_um2 << "->" << picked.mapped_area_um2
              << " live_cec=PROVEN\n";
  }

  design.reconnectSupplies();
  timing.updateIncremental();
  const auto st_after = measureCombStats(design, timing);
  res.gates_after = st_after.comb_gates;
  res.complex_5in_after = st_after.complex_5in;
  res.complex_4in_after = st_after.complex_4in;
  res.area_after_um2 = st_after.area_um2;
  res.ok = (res.layers_spliced == res.layers_cec_proven);
  const double d_area_pct =
      (res.area_before_um2 > 0.0)
          ? 100.0 * (res.area_after_um2 - res.area_before_um2) / res.area_before_um2
          : 0.0;
  std::clog << "[LOWSTACK-RESYN-SUMMARY] ok=" << (res.ok ? 1 : 0) << " scope=" << opts.scope
            << " layers=" << res.layers_spliced << "/" << res.layers_cec_proven
            << " (100% SAT CEC) comb=" << res.gates_before << "->" << res.gates_after
            << " >=5in=" << res.complex_5in_before << "->" << res.complex_5in_after
            << " 4in=" << res.complex_4in_before << "->" << res.complex_4in_after
            << " area=" << res.area_before_um2 << "->" << res.area_after_um2 << "um2 ("
            << (d_area_pct >= 0.0 ? "+" : "") << d_area_pct << "%)\n";
  return res;
#endif
}

}  // namespace ecc_placeopt::opt
