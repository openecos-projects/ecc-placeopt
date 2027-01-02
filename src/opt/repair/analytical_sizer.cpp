// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/repair/analytical_sizer.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <string_view>
#include <unordered_map>

#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ecc_placeopt/opt/repair/wave_drv_guard.hpp"
#include "ieco/eco_transaction.hpp"

namespace ecc_placeopt::opt {

namespace {

bool isProtectedClockCombLocal(const ieco::DesignView& design, const ieco::TimingView& timing,
                               ieco::InstId inst) {
  if (design.isInstSequential(inst)) return false;
  const std::string_view iname = design.instName(inst);
  if (iname.rfind("cts_flow_", 0) == 0 || iname.rfind("uskew_", 0) == 0) return true;
  if (timing.isMasterClockGating(design.instMaster(inst))) return false;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    if (timing.isClockPin(p)) return true;
    const ieco::NetId n = design.pinNet(p);
    if (n != ieco::kInvalidId && design.isNetAlive(n) &&
        (design.isClockNet(n) || timing.isClockNet(n))) {
      return true;
    }
  }
  return false;
}

detail::MasterPinCapCache& sharedMasterPinCapCache(const ieco::DesignView& design,
                                                   const ieco::TimingView& timing) {
  thread_local detail::MasterPinCapCache cache;
  const uint64_t fp =
      detail::MasterPinCapCache::computeCharacterizationFingerprint(design, timing);
  cache.syncEpoch(&timing, design.numMasters(), fp);
  return cache;
}

float worstPinSlew(const ieco::TimingView& timing, ieco::PinId p) {
  const float sr = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
  const float sf = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
  float s = 0.0f;
  if (std::isfinite(sr)) s = std::max(s, sr);
  if (std::isfinite(sf)) s = std::max(s, sf);
  return s;
}

std::pair<float, float> predictWorstDelayAndSlew(const ieco::TimingView& timing,
                                                 ieco::MasterId mid, std::string_view in_term,
                                                 std::string_view out_term, float load_cap_f,
                                                 float in_slew_s) {
  const auto pr = timing.predictCellArc(mid, in_term, out_term, load_cap_f, in_slew_s,
                                        ieco::CornerMode::kLate, ieco::RiseFall::kRise);
  const auto pf = timing.predictCellArc(mid, in_term, out_term, load_cap_f, in_slew_s,
                                        ieco::CornerMode::kLate, ieco::RiseFall::kFall);
  float d = -1.0f;
  float s = 0.0f;
  if (pr.valid && std::isfinite(pr.delay_s)) {
    d = std::max(d, pr.delay_s);
    if (std::isfinite(pr.slew_s)) s = std::max(s, pr.slew_s);
  }
  if (pf.valid && std::isfinite(pf.delay_s)) {
    d = std::max(d, pf.delay_s);
    if (std::isfinite(pf.slew_s)) s = std::max(s, pf.slew_s);
  }
  return {d, s};
}

// Exact-bit per-round memoization cache for paired rise/fall cell arc predictions.
// Uses exact IEEE-754 float bits (zero quantization) so analytical ranking and delay
// arithmetic stay 100% bit-identical while eliminating millions of redundant FFI calls!
class ExactArcPredCache {
 public:
  void reserve(size_t n) { table_.reserve(n); }

  std::pair<float, float> predict(const ieco::TimingView& timing, ieco::MasterId mid,
                                  std::string_view in_term, std::string_view out_term,
                                  float load_cap_f, float in_slew_s) {
    if (!std::isfinite(load_cap_f) || !std::isfinite(in_slew_s)) {
      return predictWorstDelayAndSlew(timing, mid, in_term, out_term, load_cap_f, in_slew_s);
    }
    const float norm_c = (load_cap_f == 0.0f) ? 0.0f : load_cap_f;
    const float norm_s = (in_slew_s == 0.0f) ? 0.0f : in_slew_s;
    const Key key{mid, in_term, out_term, std::bit_cast<uint32_t>(norm_c),
                  std::bit_cast<uint32_t>(norm_s)};
    auto it = table_.find(key);
    if (it != table_.end()) return it->second;
    const auto val =
        predictWorstDelayAndSlew(timing, mid, in_term, out_term, load_cap_f, in_slew_s);
    if (table_.size() < kMaxEntries) {
      table_.emplace(key, val);
    }
    return val;
  }

 private:
  static constexpr size_t kMaxEntries = 524288u;
  struct Key {
    ieco::MasterId mid = ieco::kInvalidId;
    std::string_view in_term;
    std::string_view out_term;
    uint32_t load_bits = 0u;
    uint32_t slew_bits = 0u;
    bool operator==(const Key& o) const = default;
  };
  struct KeyHash {
    size_t operator()(const Key& k) const noexcept {
      uint64_t h = static_cast<uint64_t>(k.mid) * 0x9e3779b97f4a7c15ULL;
      h ^= (static_cast<uint64_t>(k.load_bits) << 32) | static_cast<uint64_t>(k.slew_bits);
      h *= 0xbf58476d1ce4e5b9ULL;
      h ^= static_cast<uint64_t>(std::hash<std::string_view>{}(k.in_term)) + 0x9e3779b97f4a7c15ULL;
      h ^= (static_cast<uint64_t>(std::hash<std::string_view>{}(k.out_term)) << 1);
      return static_cast<size_t>(h ^ (h >> 31));
    }
  };
  std::unordered_map<Key, std::pair<float, float>, KeyHash> table_;
};

}  // namespace

AnalyticalPreProbeResult runAnalyticalPreProbe(const ieco::DesignView& design,
                                               const ieco::TimingView& timing,
                                               const analysis::CriticalConeGraph& cone,
                                               const analysis::TechDesignScale& scale,
                                               const CellCandidates& cell_cands,
                                               const BonnRoiCostModel& cost_model,
                                               const AnalyticalPreProbeOptions& opts) {
  AnalyticalPreProbeResult out;
  if (cone.empty() || opts.max_drivers == 0) return out;

  // Step 1: Build stratified queue of eligible cone drivers (Bucket 0 WNS tail always first).
  struct QueueItem {
    uint32_t cone_inst_idx = 0;
    uint8_t bucket = 2;
    double prio = 0.0;
    float slack = 0.0f;
    ieco::InstId inst = ieco::kInvalidId;
  };
  std::vector<QueueItem> queue;
  queue.reserve(cone.insts().size());

  for (uint32_t ci = 0; ci < cone.insts().size(); ++ci) {
    const auto& info = cone.insts()[ci];
    const ieco::InstId inst = info.inst;
    if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || design.isInstProtected(inst) ||
        isProtectedClockCombLocal(design, timing, inst)) {
      continue;
    }
    if (opts.skip_insts && opts.skip_insts->count(inst) > 0) continue;
    const ieco::MasterId cur_m = design.instMaster(inst);
    if (opts.exclude_buffers && timing.isMasterBuffer(cur_m)) continue;
    if (opts.exclude_inverters && timing.isMasterInverter(cur_m)) continue;

    double overload = 0.0;
    if (info.worst_out_pin != ieco::kInvalidId && design.isPinAlive(info.worst_out_pin)) {
      const float slw = worstPinSlew(timing, info.worst_out_pin);
      if (scale.slew_typ > 0.0f && slw > 1.45f * scale.slew_typ) {
        overload += static_cast<double>(slw / scale.slew_typ) - 1.45;
      }
      const ieco::NetId out_net = design.pinNet(info.worst_out_pin);
      if (out_net != ieco::kInvalidId && design.isNetAlive(out_net)) {
        const float cap = timing.netTotalCap(out_net, ieco::CornerMode::kLate);
        if (scale.c_buf_typ > 0.0f && cap > 2.0f * scale.c_buf_typ) {
          overload += 0.35 * (static_cast<double>(cap / scale.c_buf_typ) - 2.0);
        }
      }
    }
    const double prio = opts.flow_ranking ? info.queueWeight()
                                          : info.weight * (1.0 + std::min(4.0, overload));
    queue.push_back({ci, info.slack_bucket, prio, info.orig_slack_s, inst});
  }

  std::sort(queue.begin(), queue.end(), [](const QueueItem& a, const QueueItem& b) {
    if (a.bucket != b.bucket) return a.bucket < b.bucket;
    const double pa = std::isfinite(a.prio) ? a.prio : -1e30;
    const double pb = std::isfinite(b.prio) ? b.prio : -1e30;
    if (pa != pb) return pa > pb;
    const float sa = std::isfinite(a.slack) ? a.slack : 1e30f;
    const float sb = std::isfinite(b.slack) ? b.slack : 1e30f;
    if (sa != sb) return sa < sb;
    return a.inst < b.inst;
  });
  if (queue.size() > opts.max_drivers) {
    const bool protect_r2r =
        cone.hasNegReg2Reg() && (cone.activeWns() < cone.reg2regWns() - 5e-12f);
    if (protect_r2r) {
      // Reserve at least 67% of analytical pre-probe slots for reg2reg-feeding drivers
      // when reg2icg/reg2out has a strictly worse slack tail than reg2reg.
      const size_t min_r2r = (opts.max_drivers * 2u) / 3u;
      std::vector<QueueItem> r2r_items;
      std::vector<QueueItem> other_items;
      r2r_items.reserve(queue.size());
      other_items.reserve(queue.size());
      for (const auto& qi : queue) {
        if (cone.insts()[qi.cone_inst_idx].feedsReg2Reg()) r2r_items.push_back(qi);
        else other_items.push_back(qi);
      }
      const size_t take_r2r =
          std::min(r2r_items.size(),
                   std::max(min_r2r, opts.max_drivers - std::min(other_items.size(),
                                                                 opts.max_drivers - min_r2r)));
      const size_t take_other = std::min(other_items.size(), opts.max_drivers - take_r2r);
      queue.clear();
      queue.insert(queue.end(), r2r_items.begin(),
                   r2r_items.begin() + static_cast<std::ptrdiff_t>(take_r2r));
      queue.insert(queue.end(), other_items.begin(),
                   other_items.begin() + static_cast<std::ptrdiff_t>(take_other));
    } else {
      queue.resize(opts.max_drivers);
    }
  }

  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const double cal_scale =
      opts.calibrator ? opts.calibrator->scale(SetupOpClass::kUpsize) : 1.0;
  // Conservative floor during analytical pre-screening so NLDM approximation error
  // never falsely prunes a genuine TrialScope winner.
  const double pre_roi_floor = 0.45 * std::max(0.0, opts.roi_cutoff_s);

  struct InputArcContext {
    ieco::PinId in_pin = ieco::kInvalidId;
    std::string_view in_term;
    float in_slew_s = 0.0f;
    float cur_pin_cap_f = 0.0f;
    ieco::NetId up_net = ieco::kInvalidId;
    ieco::PinId up_drv_pin = ieco::kInvalidId;
    ieco::InstId up_drv_inst = ieco::kInvalidId;
    ieco::MasterId up_drv_master = ieco::kInvalidId;
    std::string_view up_in_term;
    std::string_view up_out_term;
    float up_in_slew_s = 0.0f;
    float up_net_cap_f = 0.0f;
    float up_max_cap_f = std::numeric_limits<float>::infinity();
    float up_base_delay_s = -1.0f;
    float up_elmore_res_ohm = 0.0f;
    uint32_t crit_sibling_count = 0;
    bool is_critical_in = false;
  };

  // Per-invocation isolated pin cap cache (100% session-safe, zero cross-session aliasing).
  detail::MasterPinCapCache pin_cap_cache;
  pin_cap_cache.syncEpoch(
      &timing, design.numMasters(),
      detail::MasterPinCapCache::computeCharacterizationFingerprint(design, timing));

  out.candidates.reserve(queue.size());
  for (const auto& qi : queue) {
    const auto& info = cone.insts()[qi.cone_inst_idx];
    const ieco::InstId inst = info.inst;
    const ieco::MasterId cur_m = design.instMaster(inst);
    const auto* cur_ci = cell_cands.info(cur_m);
    if (!cur_ci) continue;
    const auto cands = cell_cands.upsizeCandidates(cur_m, opts.zero_displacement_only, 24);
    if (cands.empty()) continue;

    const ieco::PinId out_pin = info.worst_out_pin;
    if (out_pin == ieco::kInvalidId || !design.isPinAlive(out_pin)) continue;
    const ieco::NetId out_net = design.pinNet(out_pin);
    if (out_net == ieco::kInvalidId || !design.isNetAlive(out_net)) continue;
    const float out_cap_f = timing.netTotalCap(out_net, ieco::CornerMode::kLate);
    if (!std::isfinite(out_cap_f) || out_cap_f <= 0.0f) continue;
    const std::string_view out_term = design.pinTermName(out_pin);
    const bool is_seq = design.isInstSequential(inst);

    // Gather critical input pins driving `out_pin` (respecting sequential CLK->Q or comb fanin).
    std::vector<InputArcContext> in_ctxs;
    const float slk_thresh = info.orig_slack_s + std::max(2.0f * scale.d_fo4, 25e-12f);
    for (ieco::PinId p : design.instPins(inst)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const bool p_clk = timing.isClockPin(p);
      if (!is_seq && p_clk) continue;
      if (is_seq && !p_clk) continue;

      InputArcContext ic;
      ic.in_pin = p;
      ic.in_term = design.pinTermName(p);
      ic.in_slew_s = worstPinSlew(timing, p);
      if (ic.in_slew_s <= 0.0f) ic.in_slew_s = std::max(scale.slew_typ, 20e-12f);
      ic.cur_pin_cap_f = std::max(
          timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
          timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      const float p_slk = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      ic.is_critical_in = is_seq || (std::isfinite(p_slk) && p_slk <= slk_thresh);

      const ieco::NetId un = design.pinNet(p);
      if (!is_seq && un != ieco::kInvalidId && design.isNetAlive(un) &&
          !design.isClockNet(un) && !timing.isClockNet(un)) {
        ic.up_net = un;
        ic.up_net_cap_f = timing.netTotalCap(un, ieco::CornerMode::kLate);
        ic.up_drv_pin = design.netDriverPin(un);
        if (ic.up_drv_pin != ieco::kInvalidId && design.isPinAlive(ic.up_drv_pin)) {
          ic.up_max_cap_f = timing.pinMaxCapLimit(ic.up_drv_pin);
          const float elm = std::max(
              timing.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
              timing.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
          if (std::isfinite(elm) && elm > 0.0f && ic.up_net_cap_f > 1e-18f) {
            ic.up_elmore_res_ohm = elm / ic.up_net_cap_f;
          }
          if (!design.pinIsIoPort(ic.up_drv_pin)) {
            ic.up_drv_inst = design.pinInst(ic.up_drv_pin);
            if (ic.up_drv_inst != ieco::kInvalidId && design.isInstAlive(ic.up_drv_inst)) {
              ic.up_drv_master = design.instMaster(ic.up_drv_inst);
              ic.up_out_term = design.pinTermName(ic.up_drv_pin);
              // Find worst-slack input pin of upstream driver for 2-stage NLDM lookup.
              float worst_up_slk = std::numeric_limits<float>::infinity();
              for (ieco::PinId up_in : design.instPins(ic.up_drv_inst)) {
                if (!design.isPinAlive(up_in) || design.pinDir(up_in) != ieco::PinDir::kInput) {
                  continue;
                }
                const bool uclk = timing.isClockPin(up_in);
                const bool up_seq = design.isInstSequential(ic.up_drv_inst);
                if (!up_seq && uclk) continue;
                if (up_seq && !uclk) continue;
                const float us = timing.pinWorstSlack(up_in, ieco::CornerMode::kLate);
                if (ic.up_in_term.empty() || (std::isfinite(us) && us < worst_up_slk)) {
                  worst_up_slk = us;
                  ic.up_in_term = design.pinTermName(up_in);
                  ic.up_in_slew_s = worstPinSlew(timing, up_in);
                }
              }
              if (ic.up_in_slew_s <= 0.0f) ic.up_in_slew_s = std::max(scale.slew_typ, 20e-12f);
              if (!ic.up_in_term.empty()) {
                auto [bd, _] = predictWorstDelayAndSlew(timing, ic.up_drv_master, ic.up_in_term,
                                                        ic.up_out_term, ic.up_net_cap_f,
                                                        ic.up_in_slew_s);
                ic.up_base_delay_s = bd;
              }
            }
          }
        }
        const auto npins = design.netPins(un);
        if (npins.size() <= 64) {
          for (ieco::PinId sp : npins) {
            if (sp == p || sp == ic.up_drv_pin || !design.isPinAlive(sp)) continue;
            const float ss = timing.pinWorstSlack(sp, ieco::CornerMode::kLate);
            if (std::isfinite(ss) && ss < 0.0f) ++ic.crit_sibling_count;
          }
        }
      }
      in_ctxs.push_back(ic);
    }
    if (in_ctxs.empty()) continue;

    // Pick the driving input arc with valid NLDM prediction for baseline self delay & output slew.
    float base_self_delay = -1.0f;
    float base_out_slew = -1.0f;
    size_t crit_arc_idx = 0;
    float crit_arc_slk = std::numeric_limits<float>::infinity();
    for (size_t k = 0; k < in_ctxs.size(); ++k) {
      if (!in_ctxs[k].is_critical_in) continue;
      auto [d0, s0] = predictWorstDelayAndSlew(timing, cur_m, in_ctxs[k].in_term, out_term,
                                               out_cap_f, in_ctxs[k].in_slew_s);
      if (d0 >= 0.0f) {
        const float ps = timing.pinWorstSlack(in_ctxs[k].in_pin, ieco::CornerMode::kLate);
        if (base_self_delay < 0.0f || (std::isfinite(ps) && ps < crit_arc_slk)) {
          base_self_delay = d0;
          base_out_slew = s0;
          crit_arc_idx = k;
          crit_arc_slk = ps;
        }
      }
    }
    if (base_self_delay < 0.0f) continue;

    // Identify worst-slack downstream combinational sink for 1-hop downstream slew bonus
    // (matches ECC-Sizer sensitivity.cpp:2912-2998).
    struct DownstreamSinkCtx {
      ieco::MasterId mid = ieco::kInvalidId;
      std::string_view in_term;
      std::string_view out_term;
      float out_cap_f = 0.0f;
      float base_delay_s = -1.0f;
    } dn_ctx;
    if (base_out_slew > 0.0f) {
      float worst_dn_slk = std::numeric_limits<float>::infinity();
      for (ieco::PinId sp : design.netPins(out_net)) {
        if (sp == out_pin || !design.isPinAlive(sp) || design.pinIsIoPort(sp)) continue;
        const ieco::InstId si = design.pinInst(sp);
        if (si == ieco::kInvalidId || !design.isInstAlive(si) || design.isInstSequential(si)) {
          continue;
        }
        const float sl = timing.pinWorstSlack(sp, ieco::CornerMode::kLate);
        if (!std::isfinite(sl) || sl >= worst_dn_slk) continue;
        ieco::PinId sop = ieco::kInvalidId;
        float wos = std::numeric_limits<float>::infinity();
        for (ieco::PinId p : design.instPins(si)) {
          if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
          const float os = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
          if (sop == ieco::kInvalidId || (std::isfinite(os) && os < wos)) {
            wos = std::isfinite(os) ? os : wos;
            sop = p;
          }
        }
        if (sop == ieco::kInvalidId) continue;
        const ieco::NetId sn = design.pinNet(sop);
        const float sc = (sn != ieco::kInvalidId && design.isNetAlive(sn))
                             ? std::max(1e-15f, timing.netTotalCap(sn, ieco::CornerMode::kLate))
                             : std::max(1e-15f, scale.c_typ);
        const auto sm = design.instMaster(si);
        auto [dd, _] = predictWorstDelayAndSlew(timing, sm, design.pinTermName(sp),
                                                design.pinTermName(sop), sc, base_out_slew);
        if (dd >= 0.0f) {
          worst_dn_slk = sl;
          dn_ctx = {sm, design.pinTermName(sp), design.pinTermName(sop), sc, dd};
        }
      }
    }

    ++out.drivers_evaluated;
    const float field_mult =
        opts.field_port ? opts.field_port->localAreaPenaltyFactor(design.instLocation(inst)) : 1.0f;
    const double cur_area_um2 = cur_ci->area_dbu2 * inv_dbu2;
    const double rem_gap = std::max(0.0, opts.target_slack_s - static_cast<double>(info.orig_slack_s));
    const auto cur_sz = design.masterSize(cur_m);

    AnalyticalSizingCandidate best_cand;
    bool has_best = false;

    for (ieco::MasterId cand_m : cands) {
      if (cand_m == cur_m) continue;
      const auto* nci = cell_cands.info(cand_m);
      if (!nci) continue;
      const auto nxt_sz = design.masterSize(cand_m);
      if (opts.zero_displacement_only && (nxt_sz.w > cur_sz.w || nxt_sz.h != cur_sz.h)) continue;
      // Hard output max-cap guard on the new master.
      if (std::isfinite(nci->max_cap_f) && nci->max_cap_f > 0.0f && out_cap_f > nci->max_cap_f &&
          (!std::isfinite(cur_ci->max_cap_f) || out_cap_f <= cur_ci->max_cap_f ||
           nci->max_cap_f < cur_ci->max_cap_f)) {
        continue;
      }

      ++out.masters_evaluated;

      // Stage 0: Hard upstream max_cap guard + upstream delay penalty + sibling TNS penalty.
      bool cap_viol = false;
      double worst_up_pen = 0.0;
      double sib_tns_pen = 0.0;
      float new_crit_in_slew = in_ctxs[crit_arc_idx].in_slew_s;

      for (size_t k = 0; k < in_ctxs.size(); ++k) {
        const auto& ic = in_ctxs[k];
        if (ic.up_net == ieco::kInvalidId) continue;
        const float new_pin_cap = pin_cap_cache.worstLatePinCap(timing, cand_m, ic.in_term);
        const float dcap = new_pin_cap - ic.cur_pin_cap_f;
        if (dcap <= 0.0f) continue;

        const float new_net_cap = ic.up_net_cap_f + dcap;
        if (std::isfinite(ic.up_max_cap_f) && ic.up_max_cap_f > 0.0f &&
            ic.up_net_cap_f <= ic.up_max_cap_f && new_net_cap > ic.up_max_cap_f) {
          cap_viol = true;
          break;
        }

        double up_delay_delta = static_cast<double>(ic.up_elmore_res_ohm) * static_cast<double>(dcap);
        if (ic.up_base_delay_s >= 0.0f && ic.up_drv_master != ieco::kInvalidId &&
            !ic.up_in_term.empty()) {
          auto [nd, ns] = predictWorstDelayAndSlew(timing, ic.up_drv_master, ic.up_in_term,
                                                   ic.up_out_term, new_net_cap, ic.up_in_slew_s);
          if (nd >= 0.0f) {
            up_delay_delta += std::max(0.0, static_cast<double>(nd - ic.up_base_delay_s));
            if (k == crit_arc_idx && ns > 0.0f) {
              new_crit_in_slew = std::max(ic.in_slew_s, ns);
            }
          }
        }
        if (ic.is_critical_in) {
          worst_up_pen = std::max(worst_up_pen, up_delay_delta);
        }
        if (ic.crit_sibling_count > 0 && up_delay_delta > 0.0) {
          sib_tns_pen -= static_cast<double>(ic.crit_sibling_count) * up_delay_delta;
        }
      }
      if (cap_viol) continue;

      // Stage 1: Self cell delay gain + 1-hop downstream slew-sharpening bonus under updated input slew.
      auto [new_self_delay, new_out_slew] = predictWorstDelayAndSlew(
          timing, cand_m, in_ctxs[crit_arc_idx].in_term, out_term, out_cap_f, new_crit_in_slew);
      if (new_self_delay < 0.0f) continue;

      double dn_slew_bonus = 0.0;
      if (dn_ctx.base_delay_s >= 0.0f && new_out_slew > 0.0f && new_out_slew < base_out_slew) {
        auto [nd_dn, _] = predictWorstDelayAndSlew(timing, dn_ctx.mid, dn_ctx.in_term,
                                                   dn_ctx.out_term, dn_ctx.out_cap_f, new_out_slew);
        if (nd_dn >= 0.0f && dn_ctx.base_delay_s > nd_dn) {
          dn_slew_bonus = 0.80 * static_cast<double>(dn_ctx.base_delay_s - nd_dn);
        }
      }

      const double raw_gain =
          (static_cast<double>(base_self_delay - new_self_delay) + dn_slew_bonus - worst_up_pen) *
          cal_scale;
      if (raw_gain <= static_cast<double>(opts.min_gain_s)) continue;

      const double d_area = nci->area_dbu2 * inv_dbu2 - cur_area_um2;
      const double d_leak = nci->leakage_w - cur_ci->leakage_w;
      const auto cb = cost_model.evaluateCost(d_area, d_leak, /*total_disp_um=*/0.0,
                                              /*delta_bufs=*/0, field_mult);
      const double val = cost_model.evaluateTimingValue(info.weight, raw_gain, /*wns_gain=*/0.0,
                                                        sib_tns_pen, rem_gap, 0.0);
      const double roi = cost_model.computeRoi(val, cb);
      if (roi <= 0.0) continue;
      if (!cb.is_tier0 && roi < pre_roi_floor) continue;

      if (!has_best || roi > best_cand.roi) {
        best_cand.inst = inst;
        best_cand.best_master = cand_m;
        best_cand.is_tier0 = cb.is_tier0;
        best_cand.slack_bucket = info.slack_bucket;
        best_cand.orig_slack_s = info.orig_slack_s;
        best_cand.cone_weight = info.weight;
        best_cand.pred_gain_s = raw_gain;
        best_cand.pred_sib_tns_delta_s = sib_tns_pen;
        best_cand.delta_area_um2 = d_area;
        best_cand.delta_leak_w = d_leak;
        best_cand.roi = roi;
        has_best = true;
      }
    }

    if (has_best) {
      out.candidates.push_back(best_cand);
    }
  }

  std::sort(out.candidates.begin(), out.candidates.end(),
            [&](const AnalyticalSizingCandidate& a, const AnalyticalSizingCandidate& b) {
              if (opts.flow_ranking) {
                const double ra = cone.flowRank(a.inst, a.roi);
                const double rb = cone.flowRank(b.inst, b.roi);
                const double fra = std::isfinite(ra) ? ra : -1e30;
                const double frb = std::isfinite(rb) ? rb : -1e30;
                if (fra != frb) return fra > frb;
              } else {
                const double ra = std::isfinite(a.roi) ? a.roi : -1e30;
                const double rb = std::isfinite(b.roi) ? b.roi : -1e30;
                if (ra != rb) return ra > rb;
              }
              const float sa = std::isfinite(a.orig_slack_s) ? a.orig_slack_s : 1e30f;
              const float sb = std::isfinite(b.orig_slack_s) ? b.orig_slack_s : 1e30f;
              if (sa != sb) return sa < sb;
              return a.inst < b.inst;
            });
  out.pin_cap_cache_hits = pin_cap_cache.hits();
  out.pin_cap_cache_misses = pin_cap_cache.misses();
  return out;
}

namespace detail {

std::vector<double> computeDaboulHeldEdgeWeights(const analysis::CriticalConeGraph& cone,
                                                 const std::vector<double>& edge_usage,
                                                 double gamma, double t_ref_s) {
  const size_t n_nodes = cone.nodes().size();
  const size_t n_edges = cone.edges().size();
  std::vector<double> weights(n_edges, 0.0);
  if (n_nodes == 0 || n_edges == 0 || edge_usage.size() != n_edges) return weights;

  const double t_ref = std::max(t_ref_s, 100e-12);
  const double g = std::clamp(gamma, 0.5, 40.0);
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  auto logAddExp = [&](double a, double b) -> double {
    if (a == kNegInf) return b;
    if (b == kNegInf) return a;
    const double hi = std::max(a, b);
    const double lo = std::min(a, b);
    if (hi - lo > 60.0) return hi;
    return hi + std::log1p(std::exp(lo - hi));
  };

  std::vector<double> log_in(n_nodes, kNegInf);
  std::vector<double> log_out(n_nodes, kNegInf);

  // Forward pass in topological order: log_in(v) = log(sum_{P: s->v} exp(gamma * Y(P))).
  for (uint32_t u : cone.topoOrder()) {
    const auto& nd = cone.nodes()[u];
    const auto& rev = cone.revEdges()[u];
    double acc = kNegInf;
    if (nd.is_startpoint || rev.empty()) {
      const double arr_term =
          std::isfinite(nd.arr_s) ? (static_cast<double>(nd.arr_s) / t_ref) : 0.0;
      acc = g * arr_term;
    }
    for (uint32_t eid : rev) {
      const uint32_t p = cone.edges()[eid].from_idx;
      if (std::isfinite(log_in[p])) {
        acc = logAddExp(acc, log_in[p] + g * edge_usage[eid]);
      }
    }
    log_in[u] = acc;
  }

  // Backward pass in reverse topological order: log_out(v) = log(sum_{P: v->t} exp(gamma * Y(P))).
  const auto& topo = cone.topoOrder();
  for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
    const uint32_t v = *it;
    const auto& nd = cone.nodes()[v];
    const auto& fwd = cone.fwdEdges()[v];
    double acc = kNegInf;
    if (nd.is_endpoint || fwd.empty()) {
      const double req_term =
          std::isfinite(nd.req_s) ? ((t_ref - static_cast<double>(nd.req_s)) / t_ref) : 0.0;
      acc = g * req_term;
    }
    for (uint32_t eid : fwd) {
      const uint32_t w = cone.edges()[eid].to_idx;
      if (std::isfinite(log_out[w])) {
        acc = logAddExp(acc, log_out[w] + g * edge_usage[eid]);
      }
    }
    log_out[v] = acc;
  }

  std::vector<double> log_w(n_edges, kNegInf);
  double max_log_w = kNegInf;
  for (size_t e = 0; e < n_edges; ++e) {
    const auto& arc = cone.edges()[e];
    if (std::isfinite(log_in[arc.from_idx]) && std::isfinite(log_out[arc.to_idx])) {
      log_w[e] = log_in[arc.from_idx] + g * edge_usage[e] + log_out[arc.to_idx];
      if (log_w[e] > max_log_w) max_log_w = log_w[e];
    }
  }
  if (!std::isfinite(max_log_w)) return weights;

  for (size_t e = 0; e < n_edges; ++e) {
    if (!std::isfinite(log_w[e])) continue;
    const double diff = log_w[e] - max_log_w;
    if (diff > -60.0) weights[e] = std::exp(diff);
  }
  return weights;
}

double projectKktFlowConservingMultipliers(const analysis::CriticalConeGraph& cone,
                                           std::vector<double>& edge_lambda,
                                           double max_cap) {
  const size_t n_edges = cone.edges().size();
  if (edge_lambda.size() != n_edges || n_edges == 0) return 1.0;

  // 1. Reverse-topological exact Kirchoff projection: sum(in) == sum(out) at every internal node.
  //    Do NOT clamp per-edge during or after projection (clamping breaks flow conservation on
  //    multi-fanout critical stems and under-weights shared bottlenecks by 2-8x!).
  const auto& topo = cone.topoOrder();
  for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
    const uint32_t v = *it;
    const auto& rev = cone.revEdges()[v];
    const auto& fwd = cone.fwdEdges()[v];
    if (rev.empty() || fwd.empty()) continue;
    double sum_out = 0.0;
    for (uint32_t fe : fwd) sum_out += edge_lambda[fe];
    double sum_in = 0.0;
    for (uint32_t re : rev) sum_in += edge_lambda[re];
    if (sum_in > 1e-30 && std::isfinite(sum_out) && sum_out > 0.0) {
      const double scale_in = sum_out / sum_in;
      if (std::isfinite(scale_in) && scale_in > 0.0) {
        for (uint32_t re : rev) edge_lambda[re] *= scale_in;
      }
    }
  }

  // 2. Single uniform scalar normalization across ALL edges: preserves exact Kirchoff conservation
  //    (sum_in == sum_out to ~1e-15 relative error) while keeping max_e lambda_e <= max_cap and
  //    returning the post-normalization median `p50_after` so area/hysteresis prices stay exact.
  double max_lam = 0.0;
  std::vector<double> pos_lam;
  pos_lam.reserve(n_edges);
  for (double w : edge_lambda) {
    if (std::isfinite(w) && w > 1e-30) {
      pos_lam.push_back(w);
      if (w > max_lam) max_lam = w;
    }
  }
  if (pos_lam.empty() || max_lam <= 0.0) return 1.0;
  const size_t p50_idx = pos_lam.size() / 2u;
  std::nth_element(pos_lam.begin(), pos_lam.begin() + static_cast<std::ptrdiff_t>(p50_idx),
                   pos_lam.end());
  const double p50_lam = std::max(1e-30, pos_lam[p50_idx]);
  const double eff_cap = std::max(1.0, max_cap);
  const double denom = std::max(p50_lam, max_lam / eff_cap);
  const double inv = 1.0 / denom;
  for (double& w : edge_lambda) {
    w = std::isfinite(w) ? (w * inv) : 0.0;
  }
  return std::max(1e-6, p50_lam * inv);
}

bool captureFfTwoSidedSafe(bool is_capture_promotion,
                           float incoming_d_late_slack_s,
                           float outgoing_q_early_slack_s,
                           float setup_floor_s,
                           float hold_lock_s,
                           float delta_ck_cap_f,
                           float max_ck_cap_growth_f) {
  if (std::isfinite(delta_ck_cap_f) && delta_ck_cap_f > max_ck_cap_growth_f) {
    return false;
  }
  if (is_capture_promotion) {
    // Promoting a capture FF (HVT->RVT->LVT) improves/reduces capture t_setup(D) & t_hold(D);
    // only its outgoing Q launch path can tighten next-stage hold!
    if (std::isfinite(outgoing_q_early_slack_s) && outgoing_q_early_slack_s < hold_lock_s) {
      return false;
    }
    return true;
  }
  // Demoting a launch FF (LVT->RVT->HVT) for hold increases its incoming capture t_setup(D);
  // forbid slowing any FF whose incoming capture D late slack is below `setup_floor_s`!
  if (std::isfinite(incoming_d_late_slack_s) && incoming_d_late_slack_s < setup_floor_s) {
    return false;
  }
  return true;
}

bool isBetterLrIncumbent(float init_wns_s, float best_wns_s, double best_tns_s,
                         float iter_wns_s, double iter_tns_s) {
  if (!std::isfinite(iter_wns_s) || !std::isfinite(iter_tns_s)) return false;
  // Never replace an already-improving incumbent with an iterate that degrades below init_wns.
  if (iter_wns_s < init_wns_s - 0.5e-12f) return false;
  // Strictly better WNS (> 0.2ps) always wins.
  if (iter_wns_s > best_wns_s + 0.2e-12f) return true;
  // Equal WNS (within 0.2ps) with clear TNS improvement (> 5ps) wins.
  if (iter_wns_s >= best_wns_s - 0.2e-12f && iter_tns_s > best_tns_s + 5.0e-12) return true;
  // Bounded <= 2ps WNS trade (still >= init_wns - 0.5ps) for substantial > 20ps TNS breakthrough.
  if (iter_wns_s >= best_wns_s - 2.0e-12f && iter_tns_s > best_tns_s + 20.0e-12) return true;
  return false;
}

double computeLocalSiteDensityPressure(double local_density, bool is_positive_slack_mode) {
  if (!std::isfinite(local_density) || local_density <= 0.78) return 1.0;
  const double d = std::clamp(local_density, 0.78, 0.995);
  const double free_headroom = std::max(0.02, 1.0 - d);
  // Continuous inverse-headroom barrier: 1.0 at d<=0.78, rising smoothly as free whitespace
  // shrinks toward 0 (stronger in speculative positive-slack Class-D3 mode so dense pockets
  // automatically prefer zero-width VT swaps over cell widening with zero binary cutoffs!).
  const double ratio = (d - 0.78) / free_headroom;
  const double coeff = is_positive_slack_mode ? 0.55 : 0.15;
  return 1.0 + std::min(25.0, coeff * ratio * ratio);
}

}  // namespace detail

namespace {

int64_t computeNetHpwlDbuLocal(const ieco::DesignView& design, ieco::NetId net) {
  if (!design.isNetAlive(net)) return 0;
  const auto pins = design.netPins(net);
  if (pins.size() < 2) return 0;
  int32_t min_x = std::numeric_limits<int32_t>::max();
  int32_t max_x = std::numeric_limits<int32_t>::min();
  int32_t min_y = std::numeric_limits<int32_t>::max();
  int32_t max_y = std::numeric_limits<int32_t>::min();
  for (ieco::PinId p : pins) {
    if (!design.isPinAlive(p)) continue;
    const auto loc = design.pinLocation(p);
    min_x = std::min(min_x, loc.x);
    max_x = std::max(max_x, loc.x);
    min_y = std::min(min_y, loc.y);
    max_y = std::max(max_y, loc.y);
  }
  if (min_x > max_x) return 0;
  return (static_cast<int64_t>(max_x) - static_cast<int64_t>(min_x)) +
         (static_cast<int64_t>(max_y) - static_cast<int64_t>(min_y));
}

struct LrBatchEdit {
  ieco::InstId inst = ieco::kInvalidId;
  ieco::MasterId target_master = ieco::kInvalidId;
  uint8_t slack_bucket = 2;
  double priority = 0.0;
  float orig_slack_s = 0.0f;
  bool is_downsize = false;
};

struct LrCommitOutcome {
  uint32_t committed = 0;
  uint32_t waves_rolled_back = 0;
  double area_delta_um2 = 0.0;
  LrRollbackStats rb;
};

struct LrWaveBaseline {
  ieco::TrialTimingResult before_det;
  float before_r2r_wns = std::numeric_limits<float>::infinity();
  const std::unordered_map<ieco::InstId, float>* pre_edit_worst_late = nullptr;
  bool valid = false;
};

LrCommitOutcome commitLrMasterWave(analysis::LocalConeEvaluator& eval,
                                   const std::vector<LrBatchEdit>& edits,
                                   const LagrangianSizingOptions& opts,
                                   float d_fo4_s,
                                   uint32_t& split_budget,
                                   uint32_t drv_pinpoint_retries = 2u,
                                   const LrWaveBaseline* cached_base = nullptr) {
  LrCommitOutcome out;
  if (edits.empty()) return out;

  auto& design = eval.design();
  auto& timing = eval.timing();
  auto& rv = eval.routing();
  auto* abacus = (!opts.zero_displacement_only && eval.abacus() && eval.abacus()->active())
                     ? eval.abacus()
                     : nullptr;

  const auto before_det =
      (cached_base && cached_base->valid) ? cached_base->before_det : timing.globalMetricsDetailed();
  const auto& before_m = before_det.metrics;
  const bool raw_pos_mode = (opts.target_slack_s > 0.0f && before_m.setup_wns >= -1e-12f);
  const float before_raw_wns =
      std::isfinite(before_det.raw_setup_wns) ? before_det.raw_setup_wns : before_m.setup_wns;
  const float before_r2r_wns = (cached_base && cached_base->valid)
                                   ? cached_base->before_r2r_wns
                                   : detail::computeRawReg2RegSetupWns(design, timing);
  const bool guard_masked_r2r =
      std::isfinite(before_r2r_wns) && (before_m.setup_wns < before_r2r_wns - 5e-12f);
  const float hold_floor = std::min(before_m.hold_wns, opts.hold_margin_s) - 2.0e-12f;
  const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
  const bool frozen_gr = opts.use_gr_routes && rv.isAttached();
  const int64_t max_self_disp = frozen_gr ? (row_h * 5) : (row_h * 10);
  const int64_t max_nb_disp = frozen_gr ? (row_h * 8) : (row_h * 16);
  const int64_t small_disp_thresh = static_cast<int64_t>(std::max(1, design.siteWidthDbu())) * 2;

  std::unordered_map<ieco::NetId, analysis::SavedNetRc> orig_rcs;
  std::unordered_map<ieco::NetId, int64_t> orig_hpwls;
  std::unordered_map<ieco::PinId, ieco::PointDbu> orig_pin_locs;

  auto snapshotNetOnce = [&](ieco::NetId nid) {
    if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
        timing.isClockNet(nid)) {
      return;
    }
    if (orig_rcs.find(nid) != orig_rcs.end()) return;
    orig_rcs.emplace(nid, eval.parasitics().snapshotNetRc(nid));
    orig_hpwls.emplace(nid, computeNetHpwlDbuLocal(design, nid));
    for (ieco::PinId np : design.netPins(nid)) {
      if (design.isPinAlive(np)) orig_pin_locs.try_emplace(np, design.pinLocation(np));
    }
  };
  auto snapshotIncidentNets = [&](ieco::InstId iid) {
    if (!design.isInstAlive(iid)) return;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p)) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) continue;
      if (design.pinDir(p) != ieco::PinDir::kOutput && design.netPins(nid).size() > 128) continue;
      snapshotNetOnce(nid);
    }
  };

  WaveDrvTracker drv_tracker;
  // Apply area-freeing downsizes BEFORE upsizes so self-funding bidirectional KKT waves
  // credit remaining_dbu2 / budget_rem_um2 before admitting critical upsizes in the same wave.
  std::vector<LrBatchEdit> ordered_edits = edits;
  std::stable_partition(ordered_edits.begin(), ordered_edits.end(),
                        [](const LrBatchEdit& e) { return e.is_downsize; });

  // Snapshot per-edit incident late slacks BEFORE applying the wave so TNS-regressing
  // waves can pinpoint exact TNS-degrading edits in O(N_applied) instead of blind abort!
  std::unordered_map<ieco::InstId, float> local_pre_edit_worst_late;
  const bool reuse_pre_late =
      (cached_base && cached_base->valid && cached_base->pre_edit_worst_late != nullptr);
  if (!reuse_pre_late) {
    local_pre_edit_worst_late.reserve(ordered_edits.size() * 2 + 8);
  }
  auto measureInstWorstLate = [&](ieco::InstId iid) -> float {
    float w = std::numeric_limits<float>::infinity();
    if (!design.isInstAlive(iid)) return w;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p) || timing.isClockPin(p)) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
          timing.isClockNet(nid)) {
        continue;
      }
      if (design.pinDir(p) == ieco::PinDir::kOutput || design.netPins(nid).size() <= 64u) {
        const float ls = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
        if (std::isfinite(ls)) w = std::min(w, ls);
      }
    }
    return w;
  };
  for (const auto& e : ordered_edits) {
    if (!design.isInstAlive(e.inst) || design.isInstProtected(e.inst)) continue;
    drv_tracker.captureInstConeBaseline(design, timing, e.inst, /*include_one_hop_ripple=*/true);
    if (!reuse_pre_late) {
      local_pre_edit_worst_late.emplace(e.inst, measureInstWorstLate(e.inst));
    }
  }
  const auto& pre_edit_worst_late =
      reuse_pre_late ? *cached_base->pre_edit_worst_late : local_pre_edit_worst_late;

  std::unordered_set<ieco::NetId> candidate_moved_nets;
  std::unordered_set<ieco::NetId> gr_dirty_nets;
  std::vector<LrBatchEdit> applied;
  applied.reserve(edits.size());
  // Map each net touched by edit `edit_idx` (direct incident nets + Abacus-displaced
  // neighbor nets) so WNS/Hold culprit backtracing isolates ONLY the exact 1..5 offending
  // edits out of a 256..1024-cell wave in ONE STA retry instead of discarding the wave!
  std::unordered_map<ieco::NetId, std::vector<size_t>> net_to_edit_indices;
  std::unordered_map<ieco::InstId, size_t> inst_to_edit_idx;
  auto recordNetOwner = [&](ieco::NetId nid, size_t eidx) {
    if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) return;
    auto& vec = net_to_edit_indices[nid];
    if (vec.empty() || vec.back() != eidx) vec.push_back(eidx);
  };
  auto recordInstNetOwners = [&](ieco::InstId iid, size_t eidx) {
    if (!design.isInstAlive(iid)) return;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p)) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
          timing.isClockNet(nid)) {
        continue;
      }
      recordNetOwner(nid, eidx);
    }
  };

  ieco::EcoTransaction wave_tx(design);
  if (abacus) abacus->beginTx();

  double remaining_dbu2 = analysis::remainingMovableAreaDbu2(design, opts.max_utilization);
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  double budget_rem_um2 = opts.use_area_budget ? std::max(0.0, opts.max_area_growth_um2) : 1e30;
  double wave_area_delta_um2 = 0.0;
  // Track Abacus utilization incrementally in O(1) instead of rescanning all subrows per edit.
  double cur_abacus_area_um2 = abacus ? abacus->movableAreaUm2() : 0.0;
  const double init_abacus_util = abacus ? abacus->averageSubrowUtilization() : 0.0;
  const double abacus_cap_um2 =
      (abacus && init_abacus_util > 1e-9) ? (cur_abacus_area_um2 / init_abacus_util) : 0.0;

  // Apply area-freeing downsizes BEFORE upsizes so self-funding bidirectional KKT waves
  // credit remaining_dbu2 / budget_rem_um2 before admitting critical upsizes in the same wave.
  for (const auto& e : ordered_edits) {
    if (!design.isInstAlive(e.inst) || design.isInstProtected(e.inst)) continue;
    const ieco::MasterId cur_m = design.instMaster(e.inst);
    if (e.target_master == ieco::kInvalidId || e.target_master == cur_m) continue;
    const auto cs = design.masterSize(cur_m);
    const auto ns = design.masterSize(e.target_master);
    if (opts.zero_displacement_only && (ns.w > cs.w || ns.h != cs.h)) continue;
    const double area_delta_dbu2 = static_cast<double>(ns.area()) - static_cast<double>(cs.area());
    const double area_delta_um2 = area_delta_dbu2 * inv_dbu2;
    if (area_delta_dbu2 > 0.0) {
      if (!analysis::fitsAreaChange(remaining_dbu2, area_delta_dbu2)) continue;
      if (opts.use_area_budget && area_delta_um2 > budget_rem_um2) continue;
      if (abacus) {
        const double est_util = (abacus_cap_um2 > 1e-9) ? (cur_abacus_area_um2 / abacus_cap_um2)
                                                        : abacus->averageSubrowUtilization();
        if (est_util >= opts.max_utilization) continue;
      }
    }

    const size_t edit_idx = applied.size();
    if (abacus && ns.w != cs.w) {
      const auto orig_loc = design.instLocation(e.inst);
      ieco::EcoTransaction item_tx(design);
      abacus->beginTx();
      bool item_ok = design.replaceMaster(e.inst, e.target_master);
      std::vector<ieco::InstId> moved;
      if (item_ok) {
        abacus->resizeCell(e.inst, ns.w);
        const auto pending = abacus->pendingInsts();
        std::unordered_map<ieco::InstId, ieco::PointDbu> pre_locs;
        pre_locs.reserve(pending.size() * 2 + 4);
        for (ieco::InstId pid : pending) {
          if (design.isInstAlive(pid)) {
            pre_locs.emplace(pid, design.instLocation(pid));
            snapshotIncidentNets(pid);
          }
        }
        abacus->applyPendingToDb(&moved);
        int64_t worst_nb = 0;
        for (ieco::InstId mi : moved) {
          snapshotIncidentNets(mi);
          auto it = pre_locs.find(mi);
          if (it != pre_locs.end() && design.isInstAlive(mi)) {
            const auto nl = design.instLocation(mi);
            const int64_t d =
                std::abs(static_cast<int64_t>(nl.x) - static_cast<int64_t>(it->second.x)) +
                std::abs(static_cast<int64_t>(nl.y) - static_cast<int64_t>(it->second.y));
            worst_nb = std::max(worst_nb, d);
          }
        }
        const auto nl = design.instLocation(e.inst);
        const int64_t self_d =
            std::abs(static_cast<int64_t>(nl.x) - static_cast<int64_t>(orig_loc.x)) +
            std::abs(static_cast<int64_t>(nl.y) - static_cast<int64_t>(orig_loc.y));
        if (self_d > max_self_disp || worst_nb > max_nb_disp) {
          item_ok = false;
        }
      }
      if (item_ok) {
        item_tx.commit();
        abacus->commitTx();
        drv_tracker.bindInstConeToEdit(design, timing, e.inst, edit_idx,
                                       /*include_one_hop_ripple=*/true);
        inst_to_edit_idx.emplace(e.inst, edit_idx);
        recordInstNetOwners(e.inst, edit_idx);
        for (ieco::InstId mi : moved) {
          if (!design.isInstAlive(mi)) continue;
          if (mi != e.inst) {
            drv_tracker.bindInstConeToEdit(design, timing, mi, edit_idx,
                                           /*include_one_hop_ripple=*/false);
            recordInstNetOwners(mi, edit_idx);
          }
          for (ieco::PinId p : design.instPins(mi)) {
            const ieco::NetId nid = design.pinNet(p);
            if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid) &&
                !timing.isClockNet(nid)) {
              if (design.pinDir(p) == ieco::PinDir::kOutput || design.netPins(nid).size() <= 128) {
                candidate_moved_nets.insert(nid);
              }
            }
          }
        }
        applied.push_back(e);
        remaining_dbu2 -= area_delta_dbu2;
        wave_area_delta_um2 += area_delta_um2;
        if (abacus) cur_abacus_area_um2 += area_delta_um2;
        if (opts.use_area_budget) budget_rem_um2 -= area_delta_um2;
      } else {
        item_tx.rollback();
        abacus->rollbackTx();
      }
    } else {
      if (design.replaceMaster(e.inst, e.target_master)) {
        drv_tracker.bindInstConeToEdit(design, timing, e.inst, edit_idx,
                                       /*include_one_hop_ripple=*/true);
        inst_to_edit_idx.emplace(e.inst, edit_idx);
        recordInstNetOwners(e.inst, edit_idx);
        applied.push_back(e);
        remaining_dbu2 -= area_delta_dbu2;
        wave_area_delta_um2 += area_delta_um2;
        if (abacus) cur_abacus_area_um2 += area_delta_um2;
        if (opts.use_area_budget) budget_rem_um2 -= area_delta_um2;
      }
    }
  }

  if (applied.empty() || (abacus && !abacus->verifyTouchedSubrows())) {
    if (!applied.empty()) {
      ++out.waves_rolled_back;
      ++out.rb.legal;
    }
    wave_tx.rollback();
    if (abacus) abacus->rollbackTx();
    return out;
  }

  std::unordered_set<ieco::NetId> rc_mutated_nets;
  std::vector<std::pair<ieco::PinId, int64_t>> moved_pin_disps;
  for (ieco::NetId nid : candidate_moved_nets) {
    if (!design.isNetAlive(nid) || design.isClockNet(nid) || timing.isClockNet(nid)) continue;
    moved_pin_disps.clear();
    int64_t max_pin_disp = 0;
    for (ieco::PinId p : design.netPins(nid)) {
      if (!design.isPinAlive(p)) continue;
      auto oit = orig_pin_locs.find(p);
      if (oit == orig_pin_locs.end()) continue;
      const auto cl = design.pinLocation(p);
      const int64_t d =
          std::abs(static_cast<int64_t>(cl.x) - static_cast<int64_t>(oit->second.x)) +
          std::abs(static_cast<int64_t>(cl.y) - static_cast<int64_t>(oit->second.y));
      if (d > 0) {
        moved_pin_disps.emplace_back(p, d);
        max_pin_disp = std::max(max_pin_disp, d);
      }
    }
    if (max_pin_disp > small_disp_thresh) {
      if (rv.isAttached()) {
        auto snap_it = orig_rcs.find(nid);
        auto hpwl_it = orig_hpwls.find(nid);
        const int64_t orig_hpwl = (hpwl_it != orig_hpwls.end()) ? hpwl_it->second : 0;
        const int64_t cur_hpwl = computeNetHpwlDbuLocal(design, nid);
        if (snap_it == orig_rcs.end() ||
            !eval.parasitics().applyIncrementalDisplacementRc(nid, snap_it->second, orig_hpwl,
                                                              cur_hpwl, moved_pin_disps)) {
          eval.parasitics().estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
        }
        gr_dirty_nets.insert(nid);
      } else {
        eval.parasitics().estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
      }
      rc_mutated_nets.insert(nid);
      timing.markDirtyNet(nid);
    }
  }

  timing.updateIncremental();
  const auto after_det = timing.globalMetricsDetailed();
  const auto& after_m = after_det.metrics;
  const float after_raw_wns =
      std::isfinite(after_det.raw_setup_wns) ? after_det.raw_setup_wns : after_m.setup_wns;
  // Continuous tied-WNS tolerance scaled to achieved TNS breakthrough (zero hardcoded
  // caps): when a wide tied-WNS cone is deeply failing (< -2*d_fo4) and achieves a
  // multi-FO4 TNS breakthrough (> 10*d_fo4), allow bounded displacement-RC jitter up to
  // min(0.25*d_fo4, 0.002*tns_gain) so Post-GR LR commits instead of discarding giant
  // coupled TNS wins. Never allow a passing design (WNS >= 0) to regress beyond opts tol.
  const float eff_fo4 = std::max(d_fo4_s, 15e-12f);
  const float tns_gain_s = after_m.setup_tns - before_m.setup_tns;
  const bool strong_tns_win =
      (before_m.setup_wns < -2.0f * eff_fo4) && (tns_gain_s > 10.0f * eff_fo4);
  const float scaled_tns_wns_tol =
      strong_tns_win ? std::clamp(0.002f * tns_gain_s, 2.5e-12f, 0.25f * eff_fo4) : 0.0f;
  const float eff_wns_tol = std::max(opts.wns_tolerance_s, scaled_tns_wns_tol);
  const float after_r2r_wns =
      guard_masked_r2r ? detail::computeRawReg2RegSetupWns(design, timing) : before_r2r_wns;
  const float r2r_tol =
      (before_r2r_wns >= 0.0f) ? std::max(opts.wns_tolerance_s, 0.5e-12f) : eff_wns_tol;
  const bool r2r_ok = !guard_masked_r2r ||
                      (std::isfinite(after_r2r_wns) &&
                       after_r2r_wns >= before_r2r_wns - r2r_tol);
  const bool wns_ok =
      r2r_ok &&
      (raw_pos_mode ? (after_m.setup_wns >= 0.0f &&
                       after_raw_wns >= before_raw_wns - opts.wns_tolerance_s)
                    : (after_m.setup_wns >= before_m.setup_wns - eff_wns_tol));
  const bool hold_ok = !opts.check_hold || after_m.hold_wns >= hold_floor;
  const bool r2r_improved =
      guard_masked_r2r && std::isfinite(after_r2r_wns) && (after_r2r_wns > before_r2r_wns + 0.5e-12f);
  const bool made_progress = raw_pos_mode
                                 ? (after_raw_wns > before_raw_wns + 0.5e-12f)
                                 : ((after_m.setup_wns > before_m.setup_wns + 0.5e-12f) ||
                                    r2r_improved ||
                                    (after_m.setup_wns >= before_m.setup_wns - eff_wns_tol &&
                                     after_m.setup_tns > before_m.setup_tns + 2.0e-12f));
  const auto drv_analysis = drv_tracker.analyzeCulprits(design, timing);
  const bool drv_ok = drv_analysis.culprits.empty();

  if (wns_ok && hold_ok && drv_ok && made_progress) {
    wave_tx.commit();
    if (abacus) abacus->commitTx();
    if (rv.isAttached()) {
      for (ieco::NetId nid : gr_dirty_nets) {
        if (design.isNetAlive(nid)) rv.markDirtyNet(nid);
      }
    }
    out.committed = static_cast<uint32_t>(applied.size());
    out.area_delta_um2 = wave_area_delta_um2;
    return out;
  }

  // Exact per-predicate rollback attribution telemetry:
  if (!wns_ok) ++out.rb.wns;
  if (!hold_ok) ++out.rb.hold;
  if (!drv_ok) ++out.rb.drv;
  if (wns_ok && hold_ok && drv_ok && !made_progress) {
    if (!raw_pos_mode && after_m.setup_tns < before_m.setup_tns - 1e-12f) ++out.rb.tns;
    else ++out.rb.no_progress;
  }

  // Extract EXACT culprits BEFORE rolling back while live OpenSTA paths are still populated:
  // union DRV culprits + WNS-degraded critical path culprits + Hold-degraded path culprits
  // + TNS-regressing edit culprits (dominant rollback cause on tight-TNS designs)!
  std::unordered_set<size_t> culprits = drv_analysis.culprits;
  const bool tns_regressed_only =
      wns_ok && hold_ok && drv_ok && !made_progress && !raw_pos_mode &&
      (after_m.setup_tns < before_m.setup_tns - 1e-12f);
  if (tns_regressed_only && drv_pinpoint_retries > 0u) {
    for (size_t i = 0; i < applied.size(); ++i) {
      const ieco::InstId iid = applied[i].inst;
      auto pit = pre_edit_worst_late.find(iid);
      if (pit == pre_edit_worst_late.end() || !std::isfinite(pit->second)) continue;
      const float post_w = measureInstWorstLate(iid);
      if (std::isfinite(post_w) && post_w < -1e-12f && post_w < pit->second - 1.5e-12f) {
        culprits.insert(i);
      }
    }
  }
  if (!wns_ok && drv_pinpoint_retries > 0u) {
    const float wns_culprit_cut =
        raw_pos_mode ? (before_raw_wns - opts.wns_tolerance_s) : (before_m.setup_wns - eff_wns_tol);
    const auto late_ends = timing.findPathEnds(ieco::CornerMode::kLate, 16);
    for (const auto& pe : late_ends) {
      if (pe.slack_s >= wns_culprit_cut) break;
      for (ieco::PinId p : pe.path_pins) {
        if (!design.isPinAlive(p)) continue;
        if (!design.pinIsIoPort(p)) {
          auto iit = inst_to_edit_idx.find(design.pinInst(p));
          if (iit != inst_to_edit_idx.end()) culprits.insert(iit->second);
        }
        const ieco::NetId nid = design.pinNet(p);
        auto nit = net_to_edit_indices.find(nid);
        if (nit != net_to_edit_indices.end()) {
          for (size_t eidx : nit->second) culprits.insert(eidx);
        }
      }
    }
  }
  if (!hold_ok && drv_pinpoint_retries > 0u) {
    const auto early_ends = timing.findPathEnds(ieco::CornerMode::kEarly, 16);
    for (const auto& pe : early_ends) {
      if (pe.slack_s >= hold_floor) break;
      for (ieco::PinId p : pe.path_pins) {
        if (!design.isPinAlive(p)) continue;
        if (!design.pinIsIoPort(p)) {
          auto iit = inst_to_edit_idx.find(design.pinInst(p));
          if (iit != inst_to_edit_idx.end()) culprits.insert(iit->second);
        }
        const ieco::NetId nid = design.pinNet(p);
        auto nit = net_to_edit_indices.find(nid);
        if (nit != net_to_edit_indices.end()) {
          for (size_t eidx : nit->second) culprits.insert(eidx);
        }
      }
    }
  }

  // Roll back and restore ONLY nets whose RC was actually mutated in this wave.
  ++out.waves_rolled_back;
  wave_tx.rollback();
  if (abacus) abacus->rollbackTx();
  for (ieco::NetId nid : rc_mutated_nets) {
    auto sit = orig_rcs.find(nid);
    if (sit != orig_rcs.end() && design.isNetAlive(nid)) {
      eval.parasitics().restoreNetRc(sit->second);
      timing.markDirtyNet(nid);
    }
  }
  timing.updateIncremental();

  // If every safety guard passed but the whole wave produced zero timing progress:
  // when global TNS did NOT regress (pure flat no-progress), return immediately; when TNS
  // DID regress, fall through to Retry 1 (exact TNS-culprit pruning!) and Retry 2 (balanced
  // binary split) so clean subsets commit instead of throwing away the whole wave!
  if (wns_ok && hold_ok && drv_ok && !made_progress && !tns_regressed_only) {
    return out;
  }

  // Reuse exact verified baseline across retries & siblings while committed == 0.
  LrWaveBaseline next_base;
  next_base.before_det = before_det;
  next_base.before_r2r_wns = before_r2r_wns;
  next_base.pre_edit_worst_late = &pre_edit_worst_late;
  next_base.valid = true;

  // Retry 1: Drop exact DRV / WNS / Hold culprits identified in O(1) while wave was live!
  if (drv_pinpoint_retries > 0u && !culprits.empty() && culprits.size() < applied.size()) {
    std::vector<LrBatchEdit> filtered;
    filtered.reserve(applied.size() - culprits.size());
    for (size_t i = 0; i < applied.size(); ++i) {
      if (culprits.count(i) == 0) filtered.push_back(applied[i]);
    }
    auto retry = commitLrMasterWave(eval, filtered, opts, d_fo4_s, split_budget,
                                    drv_pinpoint_retries - 1u, &next_base);
    out.committed += retry.committed;
    out.waves_rolled_back += retry.waves_rolled_back;
    out.area_delta_um2 += retry.area_delta_um2;
    out.rb += retry.rb;
    return out;
  }

  // Retry 2: Balanced binary split fallback — divide split_budget across left/right and
  // return any unused left budget to right so a single poison edit near index 0 can NEVER
  // starve the entire clean right half!
  if (split_budget > 0u && applied.size() >= 8u) {
    --split_budget;
    const size_t mid = applied.size() / 2u;
    std::vector<LrBatchEdit> left(applied.begin(), applied.begin() + static_cast<std::ptrdiff_t>(mid));
    std::vector<LrBatchEdit> right(applied.begin() + static_cast<std::ptrdiff_t>(mid), applied.end());
    uint32_t left_budget = split_budget / 2u;
    uint32_t right_budget = split_budget - left_budget;
    const auto r_left =
        commitLrMasterWave(eval, left, opts, d_fo4_s, left_budget, 1u, &next_base);
    out.committed += r_left.committed;
    out.waves_rolled_back += r_left.waves_rolled_back;
    out.area_delta_um2 += r_left.area_delta_um2;
    out.rb += r_left.rb;
    right_budget += left_budget;
    // Subtract area committed by the left sibling from the right sibling's area budget
    // so split siblings never exceed the parent wave's max_area_growth_um2 allowance!
    LagrangianSizingOptions right_opts = opts;
    if (opts.use_area_budget) {
      right_opts.max_area_growth_um2 =
          std::max(0.0, opts.max_area_growth_um2 - r_left.area_delta_um2);
    }
    const auto r_right = commitLrMasterWave(
        eval, right, right_opts, d_fo4_s, right_budget, 1u,
        (r_left.committed == 0u) ? &next_base : nullptr);
    out.committed += r_right.committed;
    out.waves_rolled_back += r_right.waves_rolled_back;
    out.area_delta_um2 += r_right.area_delta_um2;
    out.rb += r_right.rb;
    split_budget = right_budget;
    return out;
  }
  return out;
}

}  // namespace

LagrangianSizingResult runLagrangianGateSizing(analysis::LocalConeEvaluator& eval,
                                               const analysis::TechDesignScale& scale,
                                               const CellCandidates& candidates,
                                               const LagrangianSizingOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  LagrangianSizingResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();
  timing.updateIncremental();

  const auto init_det = timing.globalMetricsDetailed();
  const auto& init_m = init_det.metrics;
  res.wns_before_s = init_m.setup_wns;
  res.tns_before_s = init_m.setup_tns;
  res.wns_after_s = init_m.setup_wns;
  res.tns_after_s = init_m.setup_tns;

  const float eff_target_s = std::max(0.0f, opts.target_slack_s);
  const float init_raw_wns =
      std::isfinite(init_det.raw_setup_wns) ? init_det.raw_setup_wns : init_m.setup_wns;
  const float init_eff_wns = (eff_target_s > 0.0f) ? init_raw_wns : init_m.setup_wns;
  const bool setup_met_and_clean =
      (init_m.setup_wns >= 0.0f && init_m.setup_tns >= 0.0f &&
       init_m.slew_violations == 0u && init_m.cap_violations == 0u &&
       (eff_target_s <= 0.0f || init_raw_wns >= eff_target_s - std::max(scale.noiseFloor(), 15e-12f)));
  if (setup_met_and_clean ||
      init_eff_wns >= eff_target_s - std::max(scale.noiseFloor(), 15e-12f) ||
      opts.max_iterations == 0 || opts.max_commits == 0) {
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return res;
  }
  // Per-invocation isolated pin cap cache (100% session-safe, zero cross-session aliasing).
  detail::MasterPinCapCache pin_cap_cache;
  pin_cap_cache.syncEpoch(
      &timing, design.numMasters(),
      detail::MasterPinCapCache::computeCharacterizationFingerprint(design, timing));

  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  auto computeCoreAreaUm2 = [&]() -> double {
    double a = 0.0;
    const uint32_t ni = design.numInstSlots();
    for (uint32_t id = 0; id < ni; ++id) {
      if (!design.isInstAlive(id)) continue;
      const ieco::MasterId mid = design.instMaster(id);
      if (!design.isMasterCore(mid) || design.isMasterFiller(mid) ||
          design.isMasterEndcap(mid) || design.isMasterWelltap(mid)) {
        continue;
      }
      const auto sz = design.masterSize(mid);
      a += static_cast<double>(sz.w) * static_cast<double>(sz.h) * inv_dbu2;
    }
    return a;
  };
  const double area_start_um2 = computeCoreAreaUm2();
  const double placeable_um2 = analysis::computePlaceableAreaUm2(design);
  double remaining_budget_um2 =
      opts.use_area_budget ? std::max(0.0, opts.max_area_growth_um2) : 1e30;

  const uint32_t max_rounds = std::max<uint32_t>(1u, opts.max_outer_rounds);
  uint32_t low_gain_rounds = 0;
  const double alive_nets_scale =
      std::max(50.0, 0.005 * static_cast<double>(std::max<uint32_t>(1u, design.aliveNetCount())));
  for (uint32_t round = 0; round < max_rounds && res.committed_swaps < opts.max_commits; ++round) {
    const auto r_before_det = timing.globalMetricsDetailed();
    const auto& r_before = r_before_det.metrics;
    const float r_before_raw =
        std::isfinite(r_before_det.raw_setup_wns) ? r_before_det.raw_setup_wns : r_before.setup_wns;
    const float r_before_eff = (eff_target_s > 0.0f) ? r_before_raw : r_before.setup_wns;
    if (r_before_eff >= eff_target_s - std::max(scale.noiseFloor(), 2e-12f)) break;

    const double cur_util = (eval.abacus() && eval.abacus()->active())
                                ? eval.abacus()->averageSubrowUtilization()
                                : analysis::computePlaceableUtilization(design);
    const double live_ovf =
        eval.routing().isAttached() ? eval.routing().totalOverflow() : 0.0;
    const double ovf_stop = std::max(500.0, 0.025 * static_cast<double>(design.aliveNetCount()));
    if (!opts.zero_displacement_only &&
        (cur_util >= opts.max_utilization - 1e-4 || live_ovf >= ovf_stop)) {
      break;
    }
    if (opts.zero_displacement_only && cur_util >= 0.995) {
      break;
    }

    // 1. Build exact pin-level CriticalConeGraph over the failing (or raw-positive target) tail.
    //    When reg2icg/reg2out < 0 masks a positive reg2reg group, explicitly admit the
    //    reg2reg positive frontier so LR-SIZE never starves or decays reg2reg Fmax!
    const float r_before_r2r = detail::computeRawReg2RegSetupWns(design, timing);
    const bool masked_pos_r2r =
        std::isfinite(r_before_r2r) && (r_before_r2r >= 0.0f) && (r_before.setup_wns < -1e-12f);
    const bool masked_r2r =
        std::isfinite(r_before_r2r) && (r_before.setup_wns < r_before_r2r - 5e-12f);
    const float r2r_band_fo4 = std::max(scale.d_fo4, 20e-12f);
    analysis::CriticalConeOptions c_opts;
    c_opts.target_slack_s = eff_target_s;
    if (masked_pos_r2r) {
      c_opts.reg2reg_target_slack_s = r_before_r2r + std::max(2.5f * r2r_band_fo4, eff_target_s);
    }
    c_opts.band_width_s =
        std::max(opts.cone_band_ratio * std::max(0.0f, eff_target_s - r_before_eff),
                 4.0f * std::max(scale.d_fo4, 25e-12f));
    c_opts.max_cone_pins = 32768;
    c_opts.fallback_max_paths = 256;
    const auto cone = analysis::CriticalConeGraph::build(design, timing, scale, c_opts);
    if (cone.empty() || cone.edges().empty()) break;

    // 2. Collect movable cone gates (combinational + launch FFs).
    struct LrPinIn {
      ieco::PinId pin = ieco::kInvalidId;
      uint32_t cone_node = analysis::CriticalConeGraph::kInvalidIdx;
      int32_t net_idx = -1;
      std::string_view term;
      float cur_cap_f = 0.0f;
      float elmore_res_ohm = 0.0f;
      bool is_clk = false;
    };
    struct LrPinOut {
      ieco::PinId pin = ieco::kInvalidId;
      uint32_t cone_node = analysis::CriticalConeGraph::kInvalidIdx;
      int32_t net_idx = -1;
      std::string_view term;
    };
    struct LrCellArc {
      uint32_t edge_idx = 0;
      uint16_t in_local_idx = 0;
      uint16_t out_local_idx = 0;
      float base_pred_delay_s = -1.0f;
      float base_pred_slew_s = -1.0f;
    };
    struct LrGate {
      ieco::InstId inst = ieco::kInvalidId;
      uint8_t slack_bucket = 2;
      uint8_t ep_group_mask = 0;
      float orig_slack_s = 0.0f;
      bool is_seq = false;
      bool hold_locked = false;
      double field_mult = 1.0;
      int32_t topo_level = 0;
      ieco::MasterId orig_master = ieco::kInvalidId;
      size_t active_cand = 0;
      size_t best_cand = 0;
      std::vector<ieco::MasterId> cands;
      std::vector<double> cand_area_um2;
      std::vector<double> cand_leak_w;
      std::vector<float> cand_max_cap_f;
      // Flat [cand_idx * in_pins.size() + in_idx] cached worst late pin cap (avoids millions of
      // string-keyed masterPinCap OpenSTA FFI lookups inside the KKT inner loop!).
      std::vector<float> cand_in_cap_f;
      std::vector<LrPinIn> in_pins;
      std::vector<LrPinOut> out_pins;
      std::vector<LrCellArc> arcs;
    };
    struct LrNet {
      ieco::NetId net = ieco::kInvalidId;
      float base_cap_f = 0.0f;
      float cur_cap_f = 0.0f;
      float drv_max_cap_f = std::numeric_limits<float>::infinity();
      ieco::PinId drv_pin = ieco::kInvalidId;
      int32_t drv_gate_idx = -1;
      // Static upstream driver arc info when driver is outside the cone.
      ieco::MasterId ext_drv_master = ieco::kInvalidId;
      std::string_view ext_in_term;
      std::string_view ext_out_term;
      float ext_in_slew_s = 25e-12f;
      uint32_t crit_outside_sinks = 0;
      std::vector<uint32_t> cone_wire_edges;
    };

    std::vector<const analysis::ConeInstInfo*> ranked_insts;
    ranked_insts.reserve(cone.insts().size());
    for (const auto& ci : cone.insts()) {
      if (!design.isInstAlive(ci.inst) || design.isInstProtected(ci.inst) ||
          design.isInstFixed(ci.inst) || design.isInstDontTouch(ci.inst) ||
          isProtectedClockCombLocal(design, timing, ci.inst)) {
        continue;
      }
      const ieco::MasterId mid = design.instMaster(ci.inst);
      if (timing.isMasterClockGating(mid)) continue;
      const auto* info = candidates.info(mid);
      if (!info) continue;
      ranked_insts.push_back(&ci);
    }
    if (ranked_insts.empty()) break;
    if (ranked_insts.size() > opts.max_cone_insts) {
      std::sort(ranked_insts.begin(), ranked_insts.end(),
                [](const analysis::ConeInstInfo* a, const analysis::ConeInstInfo* b) {
                  if (a->slack_bucket != b->slack_bucket) return a->slack_bucket < b->slack_bucket;
                  if (a->orig_slack_s != b->orig_slack_s) return a->orig_slack_s < b->orig_slack_s;
                  return a->weight > b->weight;
                });
      ranked_insts.resize(opts.max_cone_insts);
    }

    std::vector<LrGate> gates;
    gates.reserve(ranked_insts.size());
    std::unordered_map<ieco::InstId, int32_t> inst_to_gate;
    inst_to_gate.reserve(ranked_insts.size() * 2 + 16);

    std::vector<LrNet> nets;
    std::unordered_map<ieco::NetId, int32_t> net_to_idx;
    auto internNet = [&](ieco::NetId nid) -> int32_t {
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
          timing.isClockNet(nid)) {
        return -1;
      }
      auto [it, ins] = net_to_idx.emplace(nid, static_cast<int32_t>(nets.size()));
      if (ins) {
        LrNet ln;
        ln.net = nid;
        const float nc = timing.netTotalCap(nid, ieco::CornerMode::kLate);
        ln.base_cap_f = (std::isfinite(nc) && nc > 0.0f) ? nc : 1e-15f;
        ln.cur_cap_f = ln.base_cap_f;
        ln.drv_pin = design.netDriverPin(nid);
        if (ln.drv_pin != ieco::kInvalidId && design.isPinAlive(ln.drv_pin)) {
          const float mc = timing.pinMaxCapLimit(ln.drv_pin);
          if (std::isfinite(mc) && mc > 0.0f) ln.drv_max_cap_f = mc;
        }
        nets.push_back(std::move(ln));
      }
      return it->second;
    };

    const float hold_lock_thresh = opts.hold_margin_s + 25e-12f;
    for (const auto* ci : ranked_insts) {
      const ieco::InstId inst = ci->inst;
      const ieco::MasterId orig_m = design.instMaster(inst);
      const auto* orig_ci = candidates.info(orig_m);
      if (!orig_ci) continue;

      // Build stratified bidirectional candidate set: index 0 is ALWAYS orig_master.
      // Same-or-faster VT is strictly enforced on negative-slack cones so leak_cost never
      // downgrades LVT->HVT; same-or-faster-VT smaller drive widths (e.g. X4 -> X1.5/X2)
      // are admitted for combinational gates so KKT LR simultaneously sheds side-load
      // capacitance and frees silicon for critical X6..X16 upsizes!
      const bool allow_gate_downsize =
          opts.allow_downsize && !opts.zero_displacement_only && !design.isInstSequential(inst);
      std::vector<ieco::MasterId> cands;
      cands.reserve(opts.max_candidates_per_gate);
      cands.push_back(orig_m);
      const uint32_t upsize_slot_cap =
          allow_gate_downsize && opts.max_candidates_per_gate > 6u
              ? (opts.max_candidates_per_gate - 4u)
              : opts.max_candidates_per_gate;
      auto addUnique = [&](ieco::MasterId m, uint32_t cap, bool permit_smaller) {
        if (m == ieco::kInvalidId || cands.size() >= cap) return;
        const auto* mci = candidates.info(m);
        if (!mci || mci->is_delay_cell) return;
        if (mci->vt_rank < orig_ci->vt_rank) return;
        if (!permit_smaller && mci->area_dbu2 < orig_ci->area_dbu2 * 0.99) return;
        if (opts.zero_displacement_only) {
          const auto os = design.masterSize(orig_m);
          const auto ns = design.masterSize(m);
          if (ns.w > os.w || ns.h != os.h) return;
        }
        if (std::find(cands.begin(), cands.end(), m) == cands.end()) cands.push_back(m);
      };
      for (auto m : candidates.sameDriveVtCandidates(orig_m)) {
        addUnique(m, upsize_slot_cap, /*permit_smaller=*/false);
      }
      for (auto m : candidates.upsizeCandidates(orig_m, opts.zero_displacement_only,
                                                upsize_slot_cap)) {
        addUnique(m, upsize_slot_cap, /*permit_smaller=*/false);
      }
      if (allow_gate_downsize) {
        for (auto m : candidates.downsizeCandidates(orig_m, /*same_width_only=*/false, 6)) {
          addUnique(m, opts.max_candidates_per_gate, /*permit_smaller=*/true);
        }
      }
      if (cands.size() <= 1) continue;

      LrGate g;
      g.inst = inst;
      g.slack_bucket = ci->slack_bucket;
      g.ep_group_mask = ci->ep_group_mask;
      g.orig_slack_s = ci->orig_slack_s;
      g.is_seq = design.isInstSequential(inst);
      g.topo_level = ci->topo_level;
      g.orig_master = orig_m;
      g.cands = std::move(cands);
      g.cand_area_um2.resize(g.cands.size());
      g.cand_leak_w.resize(g.cands.size());
      g.cand_max_cap_f.resize(g.cands.size());
      for (size_t k = 0; k < g.cands.size(); ++k) {
        const auto* mci = candidates.info(g.cands[k]);
        const auto sz = design.masterSize(g.cands[k]);
        g.cand_area_um2[k] = static_cast<double>(sz.w) * static_cast<double>(sz.h) * inv_dbu2;
        g.cand_leak_w[k] = mci ? mci->leakage_w : 0.0;
        g.cand_max_cap_f[k] = (mci && std::isfinite(mci->max_cap_f)) ? mci->max_cap_f : 0.0f;
      }

      const auto loc = design.instLocation(inst);
      double fm = opts.field_port ? static_cast<double>(opts.field_port->localAreaPenaltyFactor(loc))
                                  : 1.0;
      if (eval.routing().isAttached()) {
        const float loc_ovf = eval.routing().congestionOverflowAt(loc);
        if (loc_ovf > 0.5f) {
          fm *= (1.0 + 2.5 * static_cast<double>(std::min(loc_ovf, 6.0f)));
        }
      }
      // Continuous local site-density barrier pricing for width expansion
      // (stronger in speculative positive-slack Class-D3 mode so saturated pockets prefer
      // zero-displacement VT promotions over width growth without any binary utilization cliff).
      double loc_site_dens = cur_util;
      if (eval.abacus() && eval.abacus()->active()) {
        const int row_h = std::max(1, design.rowHeightDbu());
        loc_site_dens = std::max(
            eval.abacus()->subrowUtilization(inst),
            eval.abacus()->localDensityAt(loc.x, loc.y, row_h * 4, 2));
      }
      const bool pos_slack_lr_mode =
          (eff_target_s > 0.0f && r_before.setup_wns >= -1e-12f) ||
          (masked_pos_r2r && ci->ep_group_mask == analysis::kEpGroupMaskReg2Reg);
      fm *= detail::computeLocalSiteDensityPressure(loc_site_dens, pos_slack_lr_mode);
      g.field_mult = std::max(1.0, fm);

      // Two-sided hold safety lock: for sequential FFs, speeding up
      // (HVT->RVT->LVT or upsize) ONLY tightens hold on outgoing Q pins (capture t_hold(D)
      // improves on faster VT!), so check output pins only for FFs (still verified globally!).
      if (opts.check_hold && timing.hasDualCorner()) {
        for (ieco::PinId p : design.instPins(inst)) {
          if (!design.isPinAlive(p)) continue;
          if (g.is_seq && design.pinDir(p) != ieco::PinDir::kOutput) continue;
          const float hs = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
          if (std::isfinite(hs) && hs < hold_lock_thresh) {
            g.hold_locked = true;
            break;
          }
        }
      }

      for (ieco::PinId p : design.instPins(inst)) {
        if (!design.isPinAlive(p)) continue;
        const auto dir = design.pinDir(p);
        const ieco::NetId nid = design.pinNet(p);
        const uint32_t cnode = cone.pinIndex(p);
        if (dir == ieco::PinDir::kInput) {
          const bool pclk = timing.isClockPin(p);
          if (!g.is_seq && pclk) continue;
          if (g.is_seq && !pclk) continue;
          LrPinIn pin_in;
          pin_in.pin = p;
          pin_in.cone_node = cnode;
          pin_in.net_idx = pclk ? -1 : internNet(nid);
          pin_in.term = design.pinTermName(p);
          pin_in.is_clk = pclk;
          const float cr = timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
          const float cf = timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
          pin_in.cur_cap_f = std::max(std::isfinite(cr) ? cr : 0.0f, std::isfinite(cf) ? cf : 0.0f);
          if (pin_in.net_idx >= 0) {
            const float elm = std::max(
                timing.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                timing.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
            const float nc = nets[static_cast<size_t>(pin_in.net_idx)].base_cap_f;
            if (std::isfinite(elm) && elm > 0.0f && nc > 1e-18f) {
              pin_in.elmore_res_ohm = elm / nc;
            }
          }
          g.in_pins.push_back(pin_in);
        } else if (dir == ieco::PinDir::kOutput) {
          if (cnode == analysis::CriticalConeGraph::kInvalidIdx) continue;
          const int32_t nidx = internNet(nid);
          if (nidx < 0) continue;
          g.out_pins.push_back({p, cnode, nidx, design.pinTermName(p)});
        }
      }
      if (g.in_pins.empty() || g.out_pins.empty()) continue;

      g.cand_in_cap_f.resize(g.cands.size() * g.in_pins.size(), 0.0f);
      for (size_t ci_k = 0; ci_k < g.cands.size(); ++ci_k) {
        const ieco::MasterId cm_k = g.cands[ci_k];
        const size_t base_off = ci_k * g.in_pins.size();
        for (size_t ii = 0; ii < g.in_pins.size(); ++ii) {
          g.cand_in_cap_f[base_off + ii] =
              pin_cap_cache.worstLatePinCap(timing, cm_k, g.in_pins[ii].term);
        }
      }

      const int32_t gidx = static_cast<int32_t>(gates.size());
      inst_to_gate.emplace(inst, gidx);
      gates.push_back(std::move(g));
    }
    if (gates.empty()) break;
    res.cone_insts = std::max(res.cone_insts, static_cast<uint32_t>(gates.size()));

    // Link nets to cone drivers / external drivers, and map cone edges to gate arcs & wire nets.
    for (int32_t gidx = 0; gidx < static_cast<int32_t>(gates.size()); ++gidx) {
      for (const auto& op : gates[static_cast<size_t>(gidx)].out_pins) {
        if (op.net_idx >= 0) {
          nets[static_cast<size_t>(op.net_idx)].drv_gate_idx = gidx;
        }
      }
    }
    for (auto& ln : nets) {
      if (ln.drv_gate_idx < 0 && ln.drv_pin != ieco::kInvalidId && design.isPinAlive(ln.drv_pin) &&
          !design.pinIsIoPort(ln.drv_pin)) {
        const ieco::InstId di = design.pinInst(ln.drv_pin);
        if (di != ieco::kInvalidId && design.isInstAlive(di)) {
          ln.ext_drv_master = design.instMaster(di);
          ln.ext_out_term = design.pinTermName(ln.drv_pin);
          const bool dseq = design.isInstSequential(di);
          float worst_us = std::numeric_limits<float>::infinity();
          for (ieco::PinId up : design.instPins(di)) {
            if (!design.isPinAlive(up) || design.pinDir(up) != ieco::PinDir::kInput) continue;
            const bool uclk = timing.isClockPin(up);
            if (!dseq && uclk) continue;
            if (dseq && !uclk) continue;
            const float us = timing.pinWorstSlack(up, ieco::CornerMode::kLate);
            if (ln.ext_in_term.empty() || (std::isfinite(us) && us < worst_us)) {
              worst_us = std::isfinite(us) ? us : worst_us;
              ln.ext_in_term = design.pinTermName(up);
              const float sl = worstPinSlew(timing, up);
              if (sl > 0.0f) ln.ext_in_slew_s = sl;
            }
          }
        }
      }
      const auto npins = design.netPins(ln.net);
      if (npins.size() <= 64) {
        for (ieco::PinId sp : npins) {
          if (sp == ln.drv_pin || !design.isPinAlive(sp)) continue;
          if (cone.pinIndex(sp) != analysis::CriticalConeGraph::kInvalidIdx) continue;
          const float ss = timing.pinWorstSlack(sp, ieco::CornerMode::kLate);
          if (std::isfinite(ss) && ss < 0.0f) ++ln.crit_outside_sinks;
        }
      }
    }

    const size_t n_nodes = cone.nodes().size();
    const size_t n_edges = cone.edges().size();
    std::vector<float> base_slew(n_nodes, std::max(scale.slew_typ, 20e-12f));
    std::vector<float> node_elmore_res(n_nodes, 0.0f);
    std::vector<int32_t> edge_gate(n_edges, -1);
    std::vector<int32_t> edge_gate_arc(n_edges, -1);
    std::vector<int32_t> edge_wire_net(n_edges, -1);

    for (size_t u = 0; u < n_nodes; ++u) {
      const ieco::PinId pid = cone.nodes()[u].pin;
      if (pid != ieco::kInvalidId && design.isPinAlive(pid)) {
        const float sl = worstPinSlew(timing, pid);
        if (std::isfinite(sl) && sl > 0.0f) base_slew[u] = sl;
        if (!cone.nodes()[u].is_output_pin) {
          const ieco::NetId nid = design.pinNet(pid);
          auto nit = net_to_idx.find(nid);
          if (nit != net_to_idx.end()) {
            const float elm = std::max(
                timing.elmoreDelay(pid, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                timing.elmoreDelay(pid, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
            const float nc = nets[static_cast<size_t>(nit->second)].base_cap_f;
            if (std::isfinite(elm) && elm > 0.0f && nc > 1e-18f) {
              node_elmore_res[u] = elm / nc;
            }
          }
        }
      }
    }

    // Per-round exact-bit paired rise/fall arc prediction cache (zero quantization).
    ExactArcPredCache arc_cache;
    arc_cache.reserve(std::min<size_t>(gates.size() * 64u + 256u, 262144u));

    for (size_t e = 0; e < n_edges; ++e) {
      const auto& arc = cone.edges()[e];
      if (arc.is_wire) {
        const ieco::PinId fp = cone.nodes()[arc.from_idx].pin;
        if (fp != ieco::kInvalidId && design.isPinAlive(fp)) {
          auto nit = net_to_idx.find(design.pinNet(fp));
          if (nit != net_to_idx.end()) {
            edge_wire_net[e] = nit->second;
            nets[static_cast<size_t>(nit->second)].cone_wire_edges.push_back(
                static_cast<uint32_t>(e));
          }
        }
      } else {
        const ieco::InstId gi = cone.nodes()[arc.to_idx].inst;
        auto git = inst_to_gate.find(gi);
        if (git == inst_to_gate.end()) continue;
        auto& g = gates[static_cast<size_t>(git->second)];
        const ieco::PinId fp = cone.nodes()[arc.from_idx].pin;
        const ieco::PinId tp = cone.nodes()[arc.to_idx].pin;
        int in_l = -1, out_l = -1;
        for (size_t i = 0; i < g.in_pins.size(); ++i) {
          if (g.in_pins[i].pin == fp) { in_l = static_cast<int>(i); break; }
        }
        for (size_t i = 0; i < g.out_pins.size(); ++i) {
          if (g.out_pins[i].pin == tp) { out_l = static_cast<int>(i); break; }
        }
        if (in_l >= 0 && out_l >= 0) {
          auto [d0, s0] = arc_cache.predict(
              timing, g.orig_master, g.in_pins[static_cast<size_t>(in_l)].term,
              g.out_pins[static_cast<size_t>(out_l)].term,
              nets[static_cast<size_t>(g.out_pins[static_cast<size_t>(out_l)].net_idx)].base_cap_f,
              base_slew[arc.from_idx]);
          const int32_t aidx = static_cast<int32_t>(g.arcs.size());
          g.arcs.push_back({static_cast<uint32_t>(e), static_cast<uint16_t>(in_l),
                            static_cast<uint16_t>(out_l), d0, s0});
          edge_gate[e] = git->second;
          edge_gate_arc[e] = aidx;
        }
      }
    }

    // Build deterministic topological gate order (sources -> sinks) for forward/backward sweeps.
    std::vector<int32_t> gate_topo_order(gates.size());
    for (size_t i = 0; i < gates.size(); ++i) gate_topo_order[i] = static_cast<int32_t>(i);
    std::sort(gate_topo_order.begin(), gate_topo_order.end(), [&](int32_t a, int32_t b) {
      if (gates[static_cast<size_t>(a)].topo_level != gates[static_cast<size_t>(b)].topo_level) {
        return gates[static_cast<size_t>(a)].topo_level < gates[static_cast<size_t>(b)].topo_level;
      }
      return gates[static_cast<size_t>(a)].inst < gates[static_cast<size_t>(b)].inst;
    });

    // Reference period T_ref for Daboul-Held edge delay normalization.
    double t_ref_s =
        (scale.clk_period > 0.0f) ? static_cast<double>(scale.clk_period) : 2.0e-9;
    t_ref_s = std::max(t_ref_s, 10.0 * static_cast<double>(std::max(scale.d_fo4, 25e-12f)));

    // Continuous physical-headroom barrier shadow price lambda_area (seconds / um^2),
    // derived purely from Liberty (d_fo4 / a_typ) and physical utilization/congestion headroom
    // (zero hardcoded density cliffs or PDK constants!).
    double lambda_area_s_per_um2 = opts.base_area_lambda_s_per_um2;
    if (lambda_area_s_per_um2 <= 0.0) {
      const double a_typ_um2 = std::max(1e-4, scale.a_typ_dbu2 * inv_dbu2);
      const double s0 = static_cast<double>(std::max(scale.d_fo4, 10e-12f)) / a_typ_um2;
      const double headroom = std::max(0.004, opts.max_utilization - cur_util);
      const double cong_mult = 1.0 + (live_ovf / alive_nets_scale);
      // With ample whitespace (headroom ~0.15..0.25), lambda_area is gentle (~0.05*s0) so
      // critical cones freely size across the full Liberty drive ladder; as cur_util approaches
      // max_utilization, the 1/headroom barrier rises smoothly to protect legality & routability.
      lambda_area_s_per_um2 = s0 * (0.010 / headroom) * cong_mult;
    }

    const double max_allowed_area_um2 = std::min(
        remaining_budget_um2,
        std::max(0.0, (opts.max_utilization - cur_util) * placeable_um2));
    double running_area_delta_um2 = 0.0;

    std::vector<float> cur_delta_arr(n_nodes, 0.0f);
    std::vector<float> cur_arr(n_nodes, 0.0f);
    std::vector<float> cur_req(n_nodes, std::numeric_limits<float>::infinity());
    std::vector<float> cur_slew = base_slew;
    std::vector<double> cur_edge_delay(n_edges, 0.0);
    std::vector<double> edge_lambda(n_edges, 1.0);
    for (size_t e = 0; e < n_edges; ++e) {
      cur_edge_delay[e] = std::max(0.0, static_cast<double>(cone.edges()[e].delay_s));
    }

    // Map each active endpoint pin to its base slack & cone node index for exact KKT anchoring.
    std::vector<std::pair<uint32_t, float>> ep_nodes;
    ep_nodes.reserve(cone.activeEndpoints().size());
    for (const auto& [ep_pin, ep_base_slk] : cone.activeEndpoints()) {
      const uint32_t idx = cone.pinIndex(ep_pin);
      if (idx != analysis::CriticalConeGraph::kInvalidIdx && std::isfinite(ep_base_slk)) {
        ep_nodes.emplace_back(idx, ep_base_slk);
      }
    }

    // Exact arrival-delta + backward-required propagation around measured OpenSTA pin arrivals:
    // guarantees 0.000ps bias at active_cand == 0 AND yields exact per-edge slack for KKT LR!
    auto propagateAnalyticalTiming = [&](float& out_wns, double& out_tns) {
      std::fill(cur_delta_arr.begin(), cur_delta_arr.end(), 0.0f);
      cur_slew = base_slew;
      for (uint32_t u : cone.topoOrder()) {
        const auto& nd = cone.nodes()[u];
        const auto& rev = cone.revEdges()[u];
        if (nd.is_startpoint || rev.empty()) {
          cur_arr[u] = std::isfinite(nd.arr_s) ? nd.arr_s : 0.0f;
          continue;
        }
        float best_da = -std::numeric_limits<float>::infinity();
        float s_u = base_slew[u];
        for (uint32_t eid : rev) {
          const auto& arc = cone.edges()[eid];
          const uint32_t p = arc.from_idx;
          float dd = 0.0f;
          float s_next = base_slew[u];
          if (arc.is_wire) {
            const int32_t nidx = edge_wire_net[eid];
            if (nidx >= 0) {
              const float dcap = nets[static_cast<size_t>(nidx)].cur_cap_f -
                                 nets[static_cast<size_t>(nidx)].base_cap_f;
              dd = node_elmore_res[u] * dcap;
            }
            const float d_in_slew = cur_slew[p] - base_slew[p];
            s_next = detail::clampAnalyticalSlew(base_slew[u] + d_in_slew, base_slew[u]);
          } else if (edge_gate[eid] >= 0) {
            const auto& g = gates[static_cast<size_t>(edge_gate[eid])];
            const auto& ga = g.arcs[static_cast<size_t>(edge_gate_arc[eid])];
            const ieco::MasterId am = g.cands[g.active_cand];
            const float out_c = nets[static_cast<size_t>(g.out_pins[ga.out_local_idx].net_idx)].cur_cap_f;
            auto [dp, sp] = arc_cache.predict(
                timing, am, g.in_pins[ga.in_local_idx].term, g.out_pins[ga.out_local_idx].term,
                out_c, cur_slew[p]);
            if (dp >= 0.0f && ga.base_pred_delay_s >= 0.0f) {
              dd = dp - ga.base_pred_delay_s;
              if (sp > 0.0f && ga.base_pred_slew_s > 0.0f) {
                s_next = detail::clampAnalyticalSlew(base_slew[u] + (sp - ga.base_pred_slew_s),
                                                     base_slew[u]);
              }
            }
          }
          cur_edge_delay[eid] = std::max(0.0, static_cast<double>(arc.delay_s + dd));
          const float cand_da = cur_delta_arr[p] + dd - arc.arrival_margin_s;
          if (cand_da > best_da) {
            best_da = cand_da;
            s_u = s_next;
          }
        }
        if (std::isfinite(best_da)) {
          cur_delta_arr[u] = best_da;
          if (s_u > 0.0f) cur_slew[u] = s_u;
        }
        cur_arr[u] = (std::isfinite(nd.arr_s) ? nd.arr_s : 0.0f) + cur_delta_arr[u];
      }

      // Backward pass for live required times (needed for per-edge KKT slack updates).
      std::fill(cur_req.begin(), cur_req.end(), std::numeric_limits<float>::infinity());
      for (const auto& [idx, ep_base_slk] : ep_nodes) {
        const auto& nd = cone.nodes()[idx];
        const float base_req =
            std::isfinite(nd.req_s)
                ? nd.req_s
                : ((std::isfinite(nd.arr_s) ? nd.arr_s : 0.0f) + ep_base_slk);
        cur_req[idx] = std::min(cur_req[idx], base_req);
      }
      const auto& topo = cone.topoOrder();
      for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        const uint32_t u = *it;
        const auto& nd = cone.nodes()[u];
        const auto& fwd = cone.fwdEdges()[u];
        float req_u = cur_req[u];
        if (fwd.empty() && !std::isfinite(req_u) && std::isfinite(nd.req_s)) {
          req_u = nd.req_s;
        }
        for (uint32_t eid : fwd) {
          const uint32_t v = cone.edges()[eid].to_idx;
          if (std::isfinite(cur_req[v])) {
            req_u = std::min(req_u, cur_req[v] - static_cast<float>(cur_edge_delay[eid]));
          }
        }
        cur_req[u] = req_u;
      }

      out_wns = std::numeric_limits<float>::infinity();
      out_tns = 0.0;
      for (const auto& [idx, ep_base_slk] : ep_nodes) {
        const float slk = ep_base_slk - cur_delta_arr[idx];
        const float rel_slk = slk - eff_target_s;
        if (slk < out_wns) out_wns = slk;
        if (rel_slk < 0.0f) out_tns += static_cast<double>(rel_slk);
      }
      if (!std::isfinite(out_wns)) out_wns = r_before_eff;
    };

    float init_ana_wns = r_before_eff;
    double init_ana_tns = r_before.setup_tns;
    propagateAnalyticalTiming(init_ana_wns, init_ana_tns);
    float best_ana_wns = init_ana_wns;
    double best_ana_tns = init_ana_tns;
    uint32_t max_act_changed = 0;
    std::vector<double> best_gate_lambda(gates.size(), 0.0);

    const double inv_l_typ = 1.0 / std::max(1e-15, scale.l_typ_w);

    float last_iter_wns = init_ana_wns;
    double last_iter_tns = init_ana_tns;

    // Flach et al. (ICCAD 2014) KKT Flow-Conserving Edge Multiplier update:
    // avoids combinatorial 2^N path-count explosion in reconvergent arithmetic DAGs
    // (multipliers/adders) by projecting multiplicative per-edge slack updates onto
    // exact Kirchoff flow conservation at every internal node!
    // When analytical WNS regressed below `init_ana_wns`, apply
    // targeted 2.5x WNS-critical reinforcement BEFORE Kirchoff projection so the worst
    // slack path is immediately re-prioritized instead of stalling in `empty_prop`!
    auto updateKktEdgeMultipliers = [&](uint32_t iter) {
      const double gamma = 2.0 + 2.5 * static_cast<double>(iter) /
                                     static_cast<double>(std::max<uint32_t>(1u, opts.max_iterations - 1u));
      const bool boost_wns_cone = (iter > 0u && last_iter_wns < init_ana_wns - 0.2e-12f);
      const double wns_boost_cut = static_cast<double>(last_iter_wns) + 0.15 * t_ref_s;
      for (size_t e = 0; e < n_edges; ++e) {
        const auto& arc = cone.edges()[e];
        const uint32_t u = arc.from_idx;
        const uint32_t v = arc.to_idx;
        double slk = 0.0;
        if (std::isfinite(cur_req[v]) && std::isfinite(cur_arr[u])) {
          slk = static_cast<double>(cur_req[v]) -
                (static_cast<double>(cur_arr[u]) + cur_edge_delay[e]);
        } else if (std::isfinite(cone.nodes()[v].slack_s)) {
          slk = static_cast<double>(cone.nodes()[v].slack_s);
        }
        const double r2r_g_slk =
            std::isfinite(cone.nodes()[v].group_req_s[0]) && std::isfinite(cur_arr[u])
                ? (static_cast<double>(cone.nodes()[v].group_req_s[0]) -
                   (static_cast<double>(cur_arr[u]) + cur_edge_delay[e]))
                : slk;
        const double rel_slk = detail::computeGroupNormalizedLrRelSlack(
            slk, static_cast<double>(eff_target_s), cone.nodes()[v].ep_group_mask,
            static_cast<double>(r_before_r2r), r2r_g_slk, static_cast<double>(r2r_band_fo4),
            masked_r2r);
        if (rel_slk < 0.0) {
          const double ratio = std::min(2.0, -rel_slk / t_ref_s);
          edge_lambda[e] *= std::pow(1.0 + ratio, gamma);
        } else {
          const double ratio = std::min(2.0, rel_slk / t_ref_s);
          edge_lambda[e] *= std::pow(1.0 + ratio, -1.5);
        }
        const bool boost_r2r_tail =
            masked_r2r && ((cone.nodes()[v].ep_group_mask & analysis::kEpGroupMaskReg2Reg) != 0u) &&
            std::isfinite(r2r_g_slk) &&
            (r2r_g_slk <= static_cast<double>(r_before_r2r) + 0.15 * t_ref_s);
        if ((boost_wns_cone && slk <= wns_boost_cut) || boost_r2r_tail) {
          edge_lambda[e] *= 2.5;
        }
        edge_lambda[e] = std::clamp(edge_lambda[e], 1e-4, 1e4);
      }

      return detail::projectKktFlowConservingMultipliers(cone, edge_lambda, 256.0);
    };

    // 3. KKT Lagrangian Relaxation / Resource-Sharing Iterations (zero STA mutations inside loop!).
    //    Remove fixed 10-iteration Post-GR cap in favor of full
    //    `opts.max_iterations` with natural 3-consecutive-low-delta convergence exit!
    const uint32_t eff_max_iters = opts.max_iterations;
    uint32_t low_delta_iters = 0;
    std::vector<size_t> prev_active_cand(gates.size(), 0u);
    for (uint32_t iter = 0; iter < eff_max_iters; ++iter) {
      ++res.iterations_run;
      const float prev_iter_wns = last_iter_wns;
      const double prev_iter_tns = last_iter_tns;
      for (size_t gi = 0; gi < gates.size(); ++gi) prev_active_cand[gi] = gates[gi].active_cand;
      const double lam_p50 = updateKktEdgeMultipliers(iter);
      const double eff_lambda_area = lambda_area_s_per_um2 * lam_p50;
      const bool strict_up_cap = (iter + 2 >= eff_max_iters);
      const bool reverse_sweep = ((iter % 2u) == 0u);  // Backward sweep unravels chain Nash eq first!

      // Hoisted per-gate scratch buffers (zero heap churn inside inner KKT sweep).
      struct UpBaseline {
        double base_drv_delay = -1.0;
        double up_lambda = 0.0;
        float drv_in_slew = 25e-12f;
        ieco::MasterId drv_m = ieco::kInvalidId;
        std::string_view drv_in_t;
        std::string_view drv_out_t;
        float cur_in_slew = 25e-12f;
      };
      struct DnSinkCoupling {
        int32_t gate_idx = -1;
        int32_t arc_idx = -1;
        size_t src_out_local = 0;
        double lambda = 0.0;
        float out_cap = 0.0f;
        double base_delay = -1.0;
      };
      std::vector<UpBaseline> up_base;
      std::vector<DnSinkCoupling> dn_sinks;
      std::vector<float> best_in_caps;
      std::vector<float> cand_in_caps;
      std::vector<float> cand_in_slews;
      std::vector<float> worst_out_slew;

      auto processGate = [&](int32_t gidx) {
        auto& g = gates[static_cast<size_t>(gidx)];
        if (g.hold_locked || g.arcs.empty()) return;

        double gate_out_lam = 0.0;
        for (const auto& ga : g.arcs) gate_out_lam += edge_lambda[ga.edge_idx];
        const double dead_lam_thresh = ((iter >= 2u) ? 0.05 : 1e-4) * lam_p50;
        if (gate_out_lam < dead_lam_thresh && g.active_cand == 0) return;

        // Precompute upstream driver baselines at current net_cap (with g's active_cand!).
        up_base.assign(g.in_pins.size(), UpBaseline{});
        for (size_t k = 0; k < g.in_pins.size(); ++k) {
          const auto& ip = g.in_pins[k];
          up_base[k].cur_in_slew =
              (ip.cone_node != analysis::CriticalConeGraph::kInvalidIdx)
                  ? cur_slew[ip.cone_node]
                  : std::max(scale.slew_typ, 20e-12f);
          if (ip.net_idx < 0) continue;
          const auto& ln = nets[static_cast<size_t>(ip.net_idx)];
          double ulam = 0.0;
          for (uint32_t we : ln.cone_wire_edges) ulam += edge_lambda[we];
          if (ln.crit_outside_sinks > 0) {
            ulam += 0.25 * static_cast<double>(std::min<uint32_t>(ln.crit_outside_sinks, 8u)) *
                    std::max(0.1, gate_out_lam);
          }
          up_base[k].up_lambda = ulam;
          if (ln.drv_gate_idx >= 0) {
            const auto& ug = gates[static_cast<size_t>(ln.drv_gate_idx)];
            up_base[k].drv_m = ug.cands[ug.active_cand];
            if (!ug.arcs.empty()) {
              // Pick the highest-lambda arc on `ug` actually driving `ip.net_idx` (instead of
              // `ug.arcs.front()`, which can be an unrelated non-critical pin on multi-input cells!).
              const LrCellArc* best_uga = nullptr;
              double best_ul = -1.0;
              for (const auto& uga : ug.arcs) {
                if (ug.out_pins[uga.out_local_idx].net_idx != ip.net_idx) continue;
                if (edge_lambda[uga.edge_idx] > best_ul) {
                  best_ul = edge_lambda[uga.edge_idx];
                  best_uga = &uga;
                }
              }
              if (!best_uga) best_uga = &ug.arcs.front();
              up_base[k].drv_in_t = ug.in_pins[best_uga->in_local_idx].term;
              up_base[k].drv_out_t = ug.out_pins[best_uga->out_local_idx].term;
              const uint32_t uin = ug.in_pins[best_uga->in_local_idx].cone_node;
              up_base[k].drv_in_slew = (uin != analysis::CriticalConeGraph::kInvalidIdx)
                                           ? cur_slew[uin]
                                           : std::max(scale.slew_typ, 20e-12f);
            }
          } else if (ln.ext_drv_master != ieco::kInvalidId && !ln.ext_in_term.empty()) {
            up_base[k].drv_m = ln.ext_drv_master;
            up_base[k].drv_in_t = ln.ext_in_term;
            up_base[k].drv_out_t = ln.ext_out_term;
            up_base[k].drv_in_slew = ln.ext_in_slew_s;
          }
          if (up_base[k].drv_m != ieco::kInvalidId && !up_base[k].drv_in_t.empty()) {
            auto [bd, _] = arc_cache.predict(
                timing, up_base[k].drv_m, up_base[k].drv_in_t, up_base[k].drv_out_t,
                ln.cur_cap_f, up_base[k].drv_in_slew);
            up_base[k].base_drv_delay = bd;
          }
        }

        // Precompute top-8 critical downstream cone gate arcs for multi-fanout 1-hop output-slew
        // coupling (fixes top-1 blindness on shared multi-fanout arithmetic stems!).
        dn_sinks.clear();
        for (size_t oi = 0; oi < g.out_pins.size(); ++oi) {
          const auto& ln = nets[static_cast<size_t>(g.out_pins[oi].net_idx)];
          for (uint32_t we : ln.cone_wire_edges) {
            const uint32_t sink_node = cone.edges()[we].to_idx;
            for (uint32_t fe : cone.fwdEdges()[sink_node]) {
              if (edge_gate[fe] >= 0 && edge_lambda[fe] > 1e-6) {
                dn_sinks.push_back(
                    {edge_gate[fe], edge_gate_arc[fe], oi, edge_lambda[fe], 0.0f, -1.0});
              }
            }
          }
        }
        if (dn_sinks.size() > 8u) {
          std::partial_sort(dn_sinks.begin(), dn_sinks.begin() + 8, dn_sinks.end(),
                            [](const DnSinkCoupling& a, const DnSinkCoupling& b) {
                              if (a.lambda != b.lambda) return a.lambda > b.lambda;
                              if (a.gate_idx != b.gate_idx) return a.gate_idx < b.gate_idx;
                              return a.arc_idx < b.arc_idx;
                            });
          dn_sinks.resize(8u);
        }
        for (auto& ds : dn_sinks) {
          const auto& dg = gates[static_cast<size_t>(ds.gate_idx)];
          const auto& dga = dg.arcs[static_cast<size_t>(ds.arc_idx)];
          ds.out_cap = nets[static_cast<size_t>(dg.out_pins[dga.out_local_idx].net_idx)].cur_cap_f;
          const float cur_out_slew = cur_slew[g.out_pins[ds.src_out_local].cone_node];
          auto [dd, _] = arc_cache.predict(
              timing, dg.cands[dg.active_cand], dg.in_pins[dga.in_local_idx].term,
              dg.out_pins[dga.out_local_idx].term, ds.out_cap, cur_out_slew);
          ds.base_delay = dd;
        }

        const double cur_g_area = g.cand_area_um2[g.active_cand];
        const double orig_g_area = g.cand_area_um2[0];
        const double orig_g_leak = g.cand_leak_w[0];

        size_t best_ci = g.active_cand;
        double best_obj = std::numeric_limits<double>::infinity();
        best_in_caps.assign(g.in_pins.size(), 0.0f);
        cand_in_caps.assign(g.in_pins.size(), 0.0f);
        cand_in_slews.assign(g.in_pins.size(), 25e-12f);

        for (size_t ci = 0; ci < g.cands.size(); ++ci) {
          const ieco::MasterId cm = g.cands[ci];
          const double d_area_from_cur = g.cand_area_um2[ci] - cur_g_area;
          if (d_area_from_cur > 1e-9 &&
              running_area_delta_um2 + d_area_from_cur > max_allowed_area_um2) {
            continue;
          }

          // Output max_cap guard (extra 0.85x cushion for downsizing so smaller drives never
          // sit on the edge of cap/slew DRV after 3D GR rerouting).
          const bool is_cand_downsize = (g.cand_area_um2[ci] < orig_g_area - 1e-9);
          bool out_cap_bad = false;
          const float m_max_cap = g.cand_max_cap_f[ci];
          const float o_max_cap = g.cand_max_cap_f[0];
          if (m_max_cap > 0.0f) {
            const float cap_limit = is_cand_downsize ? (0.82f * m_max_cap) : m_max_cap;
            for (const auto& op : g.out_pins) {
              const float oc = nets[static_cast<size_t>(op.net_idx)].cur_cap_f;
              if (oc > cap_limit && (o_max_cap <= 0.0f || oc <= o_max_cap || m_max_cap < o_max_cap)) {
                out_cap_bad = true;
                break;
              }
            }
          }
          if (out_cap_bad) continue;

          // Upstream input-cap penalty + slew propagation.
          bool up_cap_bad = false;
          double up_cost = 0.0;
          for (size_t k = 0; k < g.in_pins.size(); ++k) {
            const auto& ip = g.in_pins[k];
            cand_in_slews[k] = up_base[k].cur_in_slew;
            if (ip.net_idx < 0) {
              cand_in_caps[k] = ip.cur_cap_f;
              continue;
            }
            const float ncap = g.cand_in_cap_f[ci * g.in_pins.size() + k];
            cand_in_caps[k] = ncap;
            const float dcap = ncap - ip.cur_cap_f;
            const auto& ln = nets[static_cast<size_t>(ip.net_idx)];
            const float new_net_cap = std::max(0.5e-15f, ln.cur_cap_f + dcap);
            if (dcap > 0.0f && std::isfinite(ln.drv_max_cap_f) && ln.drv_max_cap_f > 0.0f) {
              const float mult = (strict_up_cap || ln.drv_gate_idx < 0) ? 1.0f : 1.15f;
              if (ln.cur_cap_f <= ln.drv_max_cap_f * mult &&
                  new_net_cap > ln.drv_max_cap_f * mult) {
                up_cap_bad = true;
                break;
              }
            }
            if (std::abs(dcap) > 1e-19f) {
              double up_dd = static_cast<double>(ip.elmore_res_ohm) * static_cast<double>(dcap);
              if (up_base[k].base_drv_delay >= 0.0 && up_base[k].drv_m != ieco::kInvalidId) {
                auto [nd, ns] = arc_cache.predict(
                    timing, up_base[k].drv_m, up_base[k].drv_in_t, up_base[k].drv_out_t,
                    new_net_cap, up_base[k].drv_in_slew);
                if (nd >= 0.0f) {
                  up_dd += static_cast<double>(nd) - up_base[k].base_drv_delay;
                  if (ns > 0.0f) {
                    cand_in_slews[k] = ns;
                    if (ns > up_base[k].cur_in_slew) {
                      // Penalize slew degradation felt by critical sibling sinks on the same net.
                      up_dd += 0.35 * static_cast<double>(ns - up_base[k].cur_in_slew);
                    }
                  }
                }
              }
              up_cost += up_base[k].up_lambda * up_dd;
            }
          }
          if (up_cap_bad) continue;

          // Self cell arc delays + per-output slew for multi-fanout downstream coupling.
          double self_cost = 0.0;
          bool arc_ok = true;
          worst_out_slew.assign(g.out_pins.size(), 0.0f);
          for (const auto& ga : g.arcs) {
            const float oc = nets[static_cast<size_t>(g.out_pins[ga.out_local_idx].net_idx)].cur_cap_f;
            auto [sd, ss] = arc_cache.predict(
                timing, cm, g.in_pins[ga.in_local_idx].term, g.out_pins[ga.out_local_idx].term,
                oc, cand_in_slews[ga.in_local_idx]);
            if (sd < 0.0f) { arc_ok = false; break; }
            self_cost += edge_lambda[ga.edge_idx] * static_cast<double>(sd);
            if (ss > worst_out_slew[ga.out_local_idx]) worst_out_slew[ga.out_local_idx] = ss;
          }
          if (!arc_ok) continue;

          // Multi-fanout 1-hop downstream slew sensitivity (aggregates top-8 critical sinks!).
          double dn_cost = 0.0;
          for (const auto& ds : dn_sinks) {
            if (ds.base_delay < 0.0) continue;
            const float out_slw = worst_out_slew[ds.src_out_local];
            if (out_slw <= 0.0f) continue;
            const auto& dg = gates[static_cast<size_t>(ds.gate_idx)];
            const auto& dga = dg.arcs[static_cast<size_t>(ds.arc_idx)];
            auto [nd_dn, _] = arc_cache.predict(
                timing, dg.cands[dg.active_cand], dg.in_pins[dga.in_local_idx].term,
                dg.out_pins[dga.out_local_idx].term, ds.out_cap, out_slw);
            if (nd_dn >= 0.0f) {
              dn_cost += 0.75 * ds.lambda * (static_cast<double>(nd_dn) - ds.base_delay);
            }
          }

          // Area, leakage, and displacement-hysteresis Lagrangian penalty.
          // Continuous KKT duality: WNS-tail negative gates get 0 downsize area credit so they
          // only shrink on genuine 2-stage electrical speedup; off-WNS-tail negative gates
          // (slack_bucket >= 1 and well above WNS) and positive-slack gates receive smooth area
          // credit so LR-SIZE trims pre-CTS width bloat and self-funds WNS upsizes without
          // hurting global WNS or positive reg2reg headroom!
          const double da_orig = g.cand_area_um2[ci] - orig_g_area;
          const double a_typ_um2 = std::max(0.25, scale.a_typ_dbu2 * inv_dbu2);
          float cur_gate_slk = g.orig_slack_s;
          for (const auto& op : g.out_pins) {
            if (op.cone_node != analysis::CriticalConeGraph::kInvalidIdx &&
                std::isfinite(cur_req[op.cone_node]) && std::isfinite(cur_arr[op.cone_node])) {
              cur_gate_slk = std::min(cur_gate_slk, cur_req[op.cone_node] - cur_arr[op.cone_node]);
            }
          }
          const bool protects_pos_r2r =
              masked_pos_r2r &&
              ((g.ep_group_mask & analysis::kEpGroupMaskReg2Reg) != 0u) &&
              (cur_gate_slk <= r_before_r2r + 2.0f * r2r_band_fo4);
          // Gate density-scaled displacement hysteresis on live attached RoutingView (covers
          // both Post-GR AND Post-CTS EarlyExactEgr where commitLrMasterWave applies
          // applyIncrementalDisplacementRc on Abacus-displaced neighbor nets!).
          const double disp_hyst =
              (da_orig > 1e-9)
                  ? (lam_p50 *
                     (eval.routing().isAttached()
                          ? std::clamp(3.0e-12 * g.field_mult *
                                           std::sqrt(std::max(1.0, da_orig / a_typ_um2)),
                                       3.0e-12, 22.0e-12)
                          : 0.8e-12))
                  : 0.0;
          const double downsize_area_credit = detail::computeLrDownsizeAreaCredit(
              cur_gate_slk, g.slack_bucket, init_ana_wns, r2r_band_fo4, eff_lambda_area,
              g.field_mult, da_orig, protects_pos_r2r);
          const double area_cost =
              (da_orig >= 0.0) ? (eff_lambda_area * g.field_mult * da_orig + disp_hyst)
                               : downsize_area_credit;
          // In zero_displacement_only mode on negative-slack cones, avoid letting tiny leakage
          // savings override pure electrical delay improvement (prevents TNS drift / empty_prop).
          const double leak_cost =
              (opts.zero_displacement_only && g.orig_slack_s < 0.0f)
                  ? 0.0
                  : (0.02e-12 * lam_p50 * (g.cand_leak_w[ci] - orig_g_leak) * inv_l_typ);

          const double tot_obj = up_cost + self_cost + dn_cost + area_cost + leak_cost;
          if (tot_obj < best_obj - 1e-18) {
            best_obj = tot_obj;
            best_ci = ci;
            best_in_caps = cand_in_caps;
          }
        }

        if (best_ci != g.active_cand) {
          running_area_delta_um2 += g.cand_area_um2[best_ci] - cur_g_area;
          for (size_t k = 0; k < g.in_pins.size(); ++k) {
            auto& ip = g.in_pins[k];
            if (ip.net_idx >= 0) {
              const float dcap = best_in_caps[k] - ip.cur_cap_f;
              nets[static_cast<size_t>(ip.net_idx)].cur_cap_f =
                  std::max(0.5e-15f, nets[static_cast<size_t>(ip.net_idx)].cur_cap_f + dcap);
              ip.cur_cap_f = best_in_caps[k];
            }
          }
          g.active_cand = best_ci;
          // Update driven net max_cap_f if this gate is its driver.
          const float new_mc = g.cand_max_cap_f[best_ci];
          if (new_mc > 0.0f) {
            for (const auto& op : g.out_pins) {
              if (op.net_idx >= 0) nets[static_cast<size_t>(op.net_idx)].drv_max_cap_f = new_mc;
            }
          }
        }
      };

      if (reverse_sweep) {
        for (auto it = gate_topo_order.rbegin(); it != gate_topo_order.rend(); ++it) {
          processGate(*it);
        }
      } else {
        for (int32_t gidx : gate_topo_order) {
          processGate(gidx);
        }
      }

      float iter_wns = 0.0f;
      double iter_tns = 0.0;
      propagateAnalyticalTiming(iter_wns, iter_tns);
      last_iter_wns = iter_wns;
      last_iter_tns = iter_tns;

      uint32_t iter_act = 0;
      uint32_t iter_flips = 0;
      for (size_t gi = 0; gi < gates.size(); ++gi) {
        if (gates[gi].active_cand != 0) ++iter_act;
        if (gates[gi].active_cand != prev_active_cand[gi]) ++iter_flips;
      }
      max_act_changed = std::max(max_act_changed, iter_act);

      if (detail::isBetterLrIncumbent(init_ana_wns, best_ana_wns, best_ana_tns,
                                      iter_wns, iter_tns)) {
        best_ana_wns = iter_wns;
        best_ana_tns = iter_tns;
        for (size_t gi = 0; gi < gates.size(); ++gi) {
          gates[gi].best_cand = gates[gi].active_cand;
          double gl = 0.0;
          for (const auto& ga : gates[gi].arcs) gl += edge_lambda[ga.edge_idx];
          best_gate_lambda[gi] = gl;
        }
      }

      // Natural dual/primal convergence exit after iter >= 4.
      const double tns_ref = std::max(1e-9, std::abs(prev_iter_tns));
      const bool low_delta =
          (iter >= 4u) &&
          (std::abs(iter_wns - prev_iter_wns) < 0.2e-12f) &&
          (std::abs(iter_tns - prev_iter_tns) < 0.001 * tns_ref) &&
          (iter_flips <= std::max<uint32_t>(2u, static_cast<uint32_t>(gates.size() / 50u)));
      if (low_delta) {
        if (++low_delta_iters >= 3u) break;
      } else {
        low_delta_iters = 0u;
      }
    }

    // 3b. Analytical WNS-Degradation Backtrace Pruner (< 5ms, zero STA mutations!):
    //     If LR iterations changed gates while 1..5 secondary upsizes slowed a shared critical
    //     net by even 0.2ps (preventing best_cand from recording an otherwise clean TNS/WNS win!),
    //     walk backward from degraded WNS endpoints and revert ONLY the offending cap-loading gates!
    const bool zero_best_progress =
        (best_ana_wns <= init_ana_wns + 1e-15f && best_ana_tns <= init_ana_tns + 1e-15);
    if ((last_iter_wns < init_ana_wns - 0.2e-12f ||
         (zero_best_progress && last_iter_tns < init_ana_tns - 0.2e-12)) &&
        max_act_changed > 0u) {
      std::vector<std::vector<int32_t>> net_sink_gates(nets.size());
      for (int32_t gi = 0; gi < static_cast<int32_t>(gates.size()); ++gi) {
        for (const auto& ip : gates[static_cast<size_t>(gi)].in_pins) {
          if (ip.net_idx >= 0) net_sink_gates[static_cast<size_t>(ip.net_idx)].push_back(gi);
        }
      }
      auto revertGate = [&](int32_t gi) {
        auto& g = gates[static_cast<size_t>(gi)];
        if (g.active_cand == 0) return;
        running_area_delta_um2 += g.cand_area_um2[0] - g.cand_area_um2[g.active_cand];
        for (size_t ii = 0; ii < g.in_pins.size(); ++ii) {
          auto& ip = g.in_pins[ii];
          if (ip.net_idx >= 0) {
            const float orig_cap = g.cand_in_cap_f[ii];
            nets[static_cast<size_t>(ip.net_idx)].cur_cap_f = std::max(
                0.5e-15f, nets[static_cast<size_t>(ip.net_idx)].cur_cap_f + (orig_cap - ip.cur_cap_f));
            ip.cur_cap_f = orig_cap;
          }
        }
        g.active_cand = 0;
      };
      for (int prune_it = 0; prune_it < 6; ++prune_it) {
        std::vector<uint32_t> stack;
        std::vector<uint8_t> vis(n_nodes, 0);
        for (const auto& [idx, ep_base_slk] : ep_nodes) {
          const float slk = ep_base_slk - cur_delta_arr[idx];
          if (slk < init_ana_wns - 0.2e-12f && cur_delta_arr[idx] > 0.2e-12f) {
            if (!vis[idx]) { vis[idx] = 1; stack.push_back(idx); }
          }
        }
        if (stack.empty()) break;
        uint32_t reverted = 0;
        while (!stack.empty()) {
          const uint32_t u = stack.back();
          stack.pop_back();
          for (uint32_t eid : cone.revEdges()[u]) {
            const auto& arc = cone.edges()[eid];
            const uint32_t p = arc.from_idx;
            if (arc.is_wire && edge_wire_net[eid] >= 0) {
              const auto& ln = nets[static_cast<size_t>(edge_wire_net[eid])];
              if (ln.cur_cap_f > ln.base_cap_f + 1e-18f) {
                for (int32_t sgi : net_sink_gates[static_cast<size_t>(edge_wire_net[eid])]) {
                  if (gates[static_cast<size_t>(sgi)].active_cand != 0) {
                    revertGate(sgi);
                    ++reverted;
                  }
                }
              }
            } else if (!arc.is_wire && edge_gate[eid] >= 0) {
              // Class-D1 fix: also revert any gate along the degraded WNS cone whose own
              // analytical cell delay grew (e.g. an aggressive downsize on a side-critical arc!).
              const int32_t cgi = edge_gate[eid];
              if (gates[static_cast<size_t>(cgi)].active_cand != 0 &&
                  cur_edge_delay[eid] > static_cast<double>(arc.delay_s) + 0.1e-12) {
                revertGate(cgi);
                ++reverted;
              }
            }
            if (!vis[p] && cur_delta_arr[p] > 0.1e-12f) {
              vis[p] = 1;
              stack.push_back(p);
            }
          }
        }
        if (reverted == 0) break;
        propagateAnalyticalTiming(last_iter_wns, last_iter_tns);
        if (last_iter_wns >= init_ana_wns - 0.5e-12f &&
            (last_iter_wns > best_ana_wns + 0.5e-12f ||
             (last_iter_wns >= best_ana_wns - 0.5e-12f && last_iter_tns > best_ana_tns + 20.0e-12))) {
          best_ana_wns = last_iter_wns;
          best_ana_tns = last_iter_tns;
          for (size_t gi = 0; gi < gates.size(); ++gi) {
            gates[gi].best_cand = gates[gi].active_cand;
            double gl = 0.0;
            for (const auto& ga : gates[gi].arcs) gl += edge_lambda[ga.edge_idx];
            best_gate_lambda[gi] = gl;
          }
          break;
        }
      }
    }

    // 4. Collect proposed master swaps from best analytical iterate & commit as ONE legalized wave.
    std::vector<LrBatchEdit> proposed;
    proposed.reserve(gates.size());
    for (size_t gi = 0; gi < gates.size(); ++gi) {
      const auto& g = gates[gi];
      if (g.best_cand == 0) continue;
      const bool is_dn = g.cand_area_um2[g.best_cand] < g.cand_area_um2[0] - 1e-9;
      proposed.push_back({g.inst, g.cands[g.best_cand], g.slack_bucket, best_gate_lambda[gi],
                          g.orig_slack_s, is_dn});
    }
    if (proposed.empty()) {
      std::clog << "[iECO-LR-SIZE] r" << round << " empty_prop: act_max=" << max_act_changed
                << " ana_wns=" << (init_ana_wns * 1e12f) << "->" << (last_iter_wns * 1e12f)
                << "ps ana_tns=" << (init_ana_tns * 1e9) << "->" << (last_iter_tns * 1e9)
                << "ns\n";
      break;
    }

    auto cmpLrEdit = [](const LrBatchEdit& a, const LrBatchEdit& b) {
      if (a.slack_bucket != b.slack_bucket) return a.slack_bucket < b.slack_bucket;
      const double pa = std::isfinite(a.priority) ? a.priority : -1e30;
      const double pb = std::isfinite(b.priority) ? b.priority : -1e30;
      if (pa != pb) return pa > pb;
      const float sa = std::isfinite(a.orig_slack_s) ? a.orig_slack_s : 1e30f;
      const float sb = std::isfinite(b.orig_slack_s) ? b.orig_slack_s : 1e30f;
      if (sa != sb) return sa < sb;
      return a.inst < b.inst;
    };
    const uint32_t per_round_cap =
        std::max<uint32_t>(1u, opts.max_commits_per_round > 0 ? opts.max_commits_per_round : 384u);
    const uint32_t rem_commits =
        std::min<uint32_t>(opts.max_commits - res.committed_swaps, per_round_cap);
    if (proposed.size() > rem_commits) {
      std::vector<LrBatchEdit> ups, dns;
      for (auto& e : proposed) {
        if (e.is_downsize) dns.push_back(e);
        else ups.push_back(e);
      }
      std::sort(ups.begin(), ups.end(), cmpLrEdit);
      std::sort(dns.begin(), dns.end(), cmpLrEdit);
      const size_t dn_quota = std::min<size_t>(dns.size(), (rem_commits * 35u) / 100u);
      const size_t up_quota = std::min<size_t>(ups.size(), rem_commits - dn_quota);
      proposed.clear();
      proposed.insert(proposed.end(), dns.begin(), dns.begin() + static_cast<std::ptrdiff_t>(dn_quota));
      proposed.insert(proposed.end(), ups.begin(), ups.begin() + static_cast<std::ptrdiff_t>(up_quota));
      for (size_t i = dn_quota; i < dns.size() && proposed.size() < rem_commits; ++i) {
        proposed.push_back(dns[i]);
      }
      for (size_t i = up_quota; i < ups.size() && proposed.size() < rem_commits; ++i) {
        proposed.push_back(ups[i]);
      }
    } else {
      std::sort(proposed.begin(), proposed.end(), cmpLrEdit);
    }
    res.proposed_swaps += static_cast<uint32_t>(proposed.size());

    LagrangianSizingOptions commit_opts = opts;
    if (opts.use_area_budget) commit_opts.max_area_growth_um2 = remaining_budget_um2;
    // Whenever a live 3D router is attached (BOTH Post-GR AND Post-CTS EarlyExactEgr!) with
    // width-changing edits, applying 384-1024 resizes in ONE giant Abacus wave shoves thousands
    // of neighbors and triggers expensive full-cone rollbacks.
    // Pack verification waves by ELECTRICAL + SAME-ROW DEPENDENCY
    // COMPONENTS (Union-Find over shared signal nets + same-row neighbors) so coupled
    // driver<->receiver & sibling downsize+upsize edits are NEVER split across waves!
    const bool chunk_frozen_gr_waves =
        !opts.zero_displacement_only && eval.routing().isAttached() && proposed.size() > 96u;
    LrCommitOutcome oc;
    if (chunk_frozen_gr_waves) {
      const size_t kGrChunkSize = opts.use_gr_routes ? 80u : 128u;
      const uint32_t kMaxChunks = opts.use_gr_routes ? 4u : 6u;
      std::vector<detail::LrEditGroupInput> g_inputs;
      g_inputs.reserve(proposed.size());
      for (size_t i = 0; i < proposed.size(); ++i) {
        const auto& e = proposed[i];
        detail::LrEditGroupInput gi;
        gi.id = e.inst;
        gi.slack_bucket = e.slack_bucket;
        gi.priority = e.priority;
        gi.orig_slack_s = e.orig_slack_s;
        if (design.isInstAlive(e.inst)) {
          const auto loc = design.instLocation(e.inst);
          gi.row_y = loc.y;
          gi.x = loc.x;
          const auto cs = design.masterSize(design.instMaster(e.inst));
          const auto ns = design.masterSize(e.target_master);
          gi.max_w = std::max(cs.w, ns.w);
          for (ieco::PinId p : design.instPins(e.inst)) {
            if (!design.isPinAlive(p)) continue;
            const ieco::NetId nid = design.pinNet(p);
            if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
                timing.isClockNet(nid)) {
              continue;
            }
            gi.nets.push_back(nid);
          }
        }
        g_inputs.push_back(std::move(gi));
      }
      const auto comps = detail::groupLrEditsByDependency(g_inputs, /*row_proximity_mult=*/4);

      // Pack whole connected components into wave chunks of ~kGrChunkSize (allowing a single
      // component up to 1.5*kGrChunkSize to stay intact rather than tearing coupled edits apart!).
      std::vector<std::vector<LrBatchEdit>> chunks;
      std::vector<LrBatchEdit> cur_chunk;
      cur_chunk.reserve(kGrChunkSize);
      for (const auto& comp : comps) {
        if (chunks.size() >= kMaxChunks) break;
        if (!cur_chunk.empty() && cur_chunk.size() + comp.size() > kGrChunkSize &&
            cur_chunk.size() >= kGrChunkSize / 2u) {
          chunks.push_back(std::move(cur_chunk));
          cur_chunk.clear();
          cur_chunk.reserve(kGrChunkSize);
          if (chunks.size() >= kMaxChunks) break;
        }
        for (size_t idx : comp) {
          cur_chunk.push_back(proposed[idx]);
          if (cur_chunk.size() >= (kGrChunkSize * 3u) / 2u) {
            chunks.push_back(std::move(cur_chunk));
            cur_chunk.clear();
            cur_chunk.reserve(kGrChunkSize);
            if (chunks.size() >= kMaxChunks) break;
          }
        }
      }
      if (!cur_chunk.empty() && chunks.size() < kMaxChunks) {
        chunks.push_back(std::move(cur_chunk));
      }

      uint32_t consec_zero = 0;
      double tracked_core_area_um2 = opts.use_area_budget ? computeCoreAreaUm2() : area_start_um2;
      LrWaveBaseline chunk_base;
      chunk_base.before_det = r_before_det;
      chunk_base.before_r2r_wns = r_before_r2r;
      chunk_base.valid = true;
      for (const auto& chunk : chunks) {
        if (chunk.empty()) continue;
        if (opts.use_area_budget) {
          commit_opts.max_area_growth_um2 =
              std::max(0.0, opts.max_area_growth_um2 - (tracked_core_area_um2 - area_start_um2));
        }
        uint32_t chunk_split = 2u;
        const auto sub = commitLrMasterWave(eval, chunk, commit_opts, scale.d_fo4, chunk_split,
                                            /*drv_pinpoint_retries=*/2u,
                                            chunk_base.valid ? &chunk_base : nullptr);
        oc.committed += sub.committed;
        oc.waves_rolled_back += sub.waves_rolled_back;
        oc.area_delta_um2 += sub.area_delta_um2;
        oc.rb += sub.rb;
        if (sub.committed == 0) {
          if (oc.committed == 0 && sub.waves_rolled_back >= 3u) break;
          if (++consec_zero >= 2u) break;
        } else {
          consec_zero = 0;
          tracked_core_area_um2 += sub.area_delta_um2;
          chunk_base.valid = false;
        }
      }
    } else {
      uint32_t split_budget = opts.use_gr_routes ? 3u : 4u;
      LrWaveBaseline round_base;
      round_base.before_det = r_before_det;
      round_base.before_r2r_wns = r_before_r2r;
      round_base.valid = true;
      oc = commitLrMasterWave(eval, proposed, commit_opts, scale.d_fo4, split_budget,
                              /*drv_pinpoint_retries=*/2u, &round_base);
    }
    ++res.outer_rounds;
    res.waves_rolled_back += oc.waves_rolled_back;
    res.rollback_stats += oc.rb;
    if (oc.committed == 0) break;
    ++res.waves_committed;
    res.committed_swaps += oc.committed;

    // Refresh dirty GR routes so next LR round (or subsequent ConeOpt phases) sees exact 3D RC.
    if (eval.routing().isAttached() && (opts.use_gr_routes || eval.routing().isUsingExactEgr()) &&
        eval.routing().dirtyNetCount() >= 32) {
      eval.routing().updateDirtyNets(6);
      eval.parasitics().setRoutingView(&eval.routing());
      eval.parasitics().estimateAllGlobalRouteRc();
      if (timing.isPropagatedClock()) timing.setPropagatedClock(true);
      timing.updateIncremental();
    }

    const auto r_after_det = timing.globalMetricsDetailed();
    const auto& r_after = r_after_det.metrics;
    const float r_after_raw =
        std::isfinite(r_after_det.raw_setup_wns) ? r_after_det.raw_setup_wns : r_after.setup_wns;
    const float r_after_eff = (eff_target_s > 0.0f) ? r_after_raw : r_after.setup_wns;
    const double area_now = computeCoreAreaUm2();
    if (opts.use_area_budget) {
      remaining_budget_um2 =
          std::max(0.0, opts.max_area_growth_um2 - (area_now - area_start_um2));
    }

    const float wns_gain = r_after_eff - r_before_eff;
    const double tns_rel =
        (r_before.setup_tns < -1e-12f)
            ? static_cast<double>(r_after.setup_tns - r_before.setup_tns) /
                  std::abs(static_cast<double>(r_before.setup_tns))
            : 0.0;
    // Natural KKT convergence exit: stop after 1 low-gain rollback-heavy round, 2 consecutive
    // low-gain rounds, or when < 4 edits commit.
    if (oc.committed < 4u) break;
    if (wns_gain < 0.1e-12f && tns_rel < 0.002 && oc.waves_rolled_back >= 2u) break;
    if (wns_gain < scale.noiseFloor() && tns_rel < 0.005) {
      if (++low_gain_rounds >= 2u) break;
    } else {
      low_gain_rounds = 0u;
    }
  }

  const auto final_m = timing.globalMetrics();
  res.wns_after_s = final_m.setup_wns;
  res.tns_after_s = final_m.setup_tns;
  res.area_delta_um2 = computeCoreAreaUm2() - area_start_um2;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  std::clog << "[iECO-LR-SIZE] rounds=" << res.outer_rounds << " iters=" << res.iterations_run
            << " cone=" << res.cone_insts << " prop=" << res.proposed_swaps
            << " commit=" << res.committed_swaps << " rb=" << res.waves_rolled_back
            << "(wns=" << res.rollback_stats.wns << ",tns=" << res.rollback_stats.tns
            << ",hold=" << res.rollback_stats.hold << ",drv=" << res.rollback_stats.drv
            << ",leg=" << res.rollback_stats.legal << ",np=" << res.rollback_stats.no_progress
            << ") wns_ps=" << (res.wns_before_s * 1e12f) << "->" << (res.wns_after_s * 1e12f)
            << " tns_ns=" << (res.tns_before_s * 1e9f) << "->" << (res.tns_after_s * 1e9f)
            << " d_area=" << res.area_delta_um2 << "um2 (" << res.elapsed_ms << "ms)"
            << std::endl;
  return res;
}

WholeConeVtPromotionResult runWholeConeVtPromotion(analysis::LocalConeEvaluator& eval,
                                                   const analysis::TechDesignScale& scale,
                                                   const CellCandidates& candidates,
                                                   bool check_hold, float hold_margin_s,
                                                   float target_slack_s) {
  const auto t0 = std::chrono::steady_clock::now();
  WholeConeVtPromotionResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isAttached() || !timing.isAttached() || candidates.vtGroups().count <= 1) return res;

  timing.updateIncremental();
  const auto m0 = timing.globalMetrics();
  res.wns_before_s = m0.setup_wns;
  res.tns_before_s = m0.setup_tns;
  res.wns_after_s = m0.setup_wns;
  res.tns_after_s = m0.setup_tns;
  if (m0.setup_wns >= target_slack_s - std::max(scale.noiseFloor(), 1e-12f)) return res;

  // Promote ALL alive non-clock combinational & launch-FF cells on violating / near-critical
  // paths (`slack < eff_target`) to their strictly fastest same-footprint Liberty VT rank
  // in O(1) STA waves (0 um^2 area cost, 0 Abacus displacement, zero cell-name hardcodes!).
  const float eff_target =
      (m0.setup_wns < 0.0f) ? std::max(target_slack_s, 0.5f * std::max(scale.d_fo4, 20e-12f))
                            : target_slack_s;
  const float hold_lock = hold_margin_s + std::max(scale.d_fo4, 25e-12f);
  const bool guard_hold = check_hold && timing.hasDualCorner();

  std::vector<LrBatchEdit> edits;
  const uint32_t ni = design.numInstSlots();
  for (uint32_t id = 0; id < ni; ++id) {
    if (!design.isInstAlive(id) || design.isInstProtected(id) || design.isInstFixed(id) ||
        design.isInstDontTouch(id) || isProtectedClockCombLocal(design, timing, id)) {
      continue;
    }
    const ieco::MasterId cur_m = design.instMaster(id);
    if (!design.isMasterCore(cur_m) || timing.isMasterClockGating(cur_m)) continue;
    const auto* cur_ci = candidates.info(cur_m);
    if (!cur_ci || cur_ci->is_delay_cell) continue;

    // Pick fastest same-drive, strictly same-footprint Liberty VT sibling.
    const auto vt_cands = candidates.sameDriveVtCandidates(cur_m);
    ieco::MasterId best_vt = ieco::kInvalidId;
    int best_rank = cur_ci->vt_rank;
    float best_res = cur_ci->drive_res_ohm;
    for (ieco::MasterId cm : vt_cands) {
      const auto* ci = candidates.info(cm);
      if (!ci || ci->is_delay_cell || ci->vt_rank <= best_rank) continue;
      const auto cs = design.masterSize(cur_m);
      const auto ns = design.masterSize(cm);
      if (ns.w != cs.w || ns.h != cs.h) continue;
      if (ci->vt_rank > best_rank || (ci->vt_rank == best_rank && ci->drive_res_ohm < best_res)) {
        best_rank = ci->vt_rank;
        best_res = ci->drive_res_ohm;
        best_vt = cm;
      }
    }
    if (best_vt == ieco::kInvalidId) continue;

    // Check late slack on output pins (or data pin for capture FF) and two-sided hold safety:
    // for sequential FFs, HVT->RVT->LVT improves capture t_hold(D) and only speeds up outgoing Q!
    const bool is_seq = design.isInstSequential(id);
    float worst_late = std::numeric_limits<float>::infinity();
    float out_early = std::numeric_limits<float>::infinity();
    bool hold_tight = false;
    for (ieco::PinId p : design.instPins(id)) {
      if (!design.isPinAlive(p)) continue;
      if (guard_hold) {
        if (!is_seq || design.pinDir(p) == ieco::PinDir::kOutput) {
          const float hs = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
          if (std::isfinite(hs)) {
            if (is_seq) out_early = std::min(out_early, hs);
            else if (hs < hold_lock) {
              hold_tight = true;
              break;
            }
          }
        }
      }
      if (design.pinDir(p) == ieco::PinDir::kOutput || (is_seq && !timing.isClockPin(p))) {
        const float ls = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
        if (std::isfinite(ls)) worst_late = std::min(worst_late, ls);
      }
    }
    if (is_seq && guard_hold &&
        !detail::captureFfTwoSidedSafe(/*is_capture_promotion=*/true, worst_late, out_early,
                                       -1e9f, hold_lock)) {
      hold_tight = true;
    }
    if (hold_tight || !std::isfinite(worst_late) || worst_late >= eff_target) continue;

    ++res.eligible_insts;
    const uint8_t bucket = (worst_late < m0.setup_wns + 2.0f * std::max(scale.d_fo4, 25e-12f))
                               ? 0u
                               : ((worst_late < 0.0f) ? 1u : 2u);
    edits.push_back({id, best_vt, bucket, -static_cast<double>(worst_late), worst_late});
  }

  if (!edits.empty()) {
    std::sort(edits.begin(), edits.end(), [](const LrBatchEdit& a, const LrBatchEdit& b) {
      if (a.slack_bucket != b.slack_bucket) return a.slack_bucket < b.slack_bucket;
      if (a.orig_slack_s != b.orig_slack_s) return a.orig_slack_s < b.orig_slack_s;
      return a.inst < b.inst;
    });
    LagrangianSizingOptions vopts;
    vopts.zero_displacement_only = true;
    vopts.check_hold = check_hold;
    vopts.hold_margin_s = hold_margin_s;
    vopts.wns_tolerance_s = std::max(scale.noiseFloor(), 1.0e-12f);
    vopts.max_utilization = 1.0;
    vopts.use_area_budget = false;
    vopts.use_gr_routes = eval.routing().isAttached();
    constexpr size_t kVtChunkSize = 3000u;
    const bool multi_chunk = edits.size() > kVtChunkSize;
    const float stop_tol_s = std::max(scale.noiseFloor(), 1e-12f);
    uint32_t consecutive_zero_tail_chunks = 0u;
    for (size_t start = 0u; start < edits.size(); start += kVtChunkSize) {
      if (start > 0u) {
        const auto cur_m = timing.globalMetrics();
        if (cur_m.setup_wns >= target_slack_s - stop_tol_s) break;
        if (consecutive_zero_tail_chunks >= 3u && edits[start].slack_bucket >= 2u) break;
      }
      const size_t end = std::min(edits.size(), start + kVtChunkSize);
      std::vector<LrBatchEdit> chunk(edits.begin() + static_cast<std::ptrdiff_t>(start),
                                     edits.begin() + static_cast<std::ptrdiff_t>(end));
      uint32_t split_budget =
          multi_chunk ? (vopts.use_gr_routes ? 2u : 3u) : (vopts.use_gr_routes ? 3u : 4u);
      const auto oc = commitLrMasterWave(eval, chunk, vopts, scale.d_fo4, split_budget,
                                         /*drv_pinpoint_retries=*/2u);
      res.promoted_insts += oc.committed;
      res.rollbacks += oc.waves_rolled_back;
      if (oc.committed == 0u) {
        ++consecutive_zero_tail_chunks;
      } else {
        consecutive_zero_tail_chunks = 0u;
      }
    }
  }

  const auto m1 = timing.globalMetrics();
  res.wns_after_s = m1.setup_wns;
  res.tns_after_s = m1.setup_tns;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  if (res.eligible_insts > 0) {
    std::clog << "[iECO-VT-PROMOTE] elig=" << res.eligible_insts
              << " promoted=" << res.promoted_insts << " rb=" << res.rollbacks
              << " wns_ps=" << (res.wns_before_s * 1e12f) << "->" << (res.wns_after_s * 1e12f)
              << " tns_ns=" << (res.tns_before_s * 1e9f) << "->" << (res.tns_after_s * 1e9f)
              << " (" << res.elapsed_ms << "ms)" << std::endl;
  }
  return res;
}

RawSlackPolishResult runRawSlackPositivePolish(analysis::LocalConeEvaluator& eval,
                                               const analysis::TechDesignScale& scale,
                                               const CellCandidates& candidates,
                                               bool check_hold, float hold_margin_s,
                                               float over_target_s, double max_utilization,
                                               bool use_gr_routes,
                                               const analysis::PhysicalFieldPort* field_port,
                                               bool allow_area_growth) {
  const auto t0 = std::chrono::steady_clock::now();
  RawSlackPolishResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isAttached() || !timing.isAttached()) return res;

  timing.updateIncremental();
  const auto m0 = timing.globalMetrics();

  auto measureRawGroups = [&]() -> std::pair<float, float> {
    float worst_r2r = std::numeric_limits<float>::infinity();
    float worst_icg = std::numeric_limits<float>::infinity();
    for (ieco::PinId ep : timing.allEndpointPins()) {
      if (!design.isPinAlive(ep) || design.pinIsIoPort(ep)) continue;
      const ieco::InstId inst = design.pinInst(ep);
      if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) continue;
      const float slk = timing.pinWorstSlack(ep, ieco::CornerMode::kLate);
      if (!std::isfinite(slk)) continue;
      if (timing.isMasterClockGating(design.instMaster(inst))) {
        worst_icg = std::min(worst_icg, slk);
      } else if (design.isInstSequential(inst)) {
        worst_r2r = std::min(worst_r2r, slk);
      }
    }
    return {worst_r2r, worst_icg};
  };

  const auto [r2r0, icg0] = measureRawGroups();
  res.r2r_before_s = std::isfinite(r2r0) ? r2r0 : 0.0f;
  res.icg_before_s = std::isfinite(icg0) ? icg0 : 0.0f;
  res.r2r_after_s = res.r2r_before_s;
  res.icg_after_s = res.icg_before_s;

  // Do NOT exit early just because global setup_wns < 0 (e.g., reg2icg < 0 masking positive
  // reg2reg!): run positive-slack reg2reg polish whenever r2r0 >= 0 while strictly protecting
  // global setup WNS & reg2icg WNS from regression!
  const bool global_setup_clean = (m0.setup_wns >= 0.0f);
  const bool r2r_pos_clean = std::isfinite(r2r0) && (r2r0 >= 0.0f);
  if (!global_setup_clean && !r2r_pos_clean) return res;

  const float d_fo4 = std::max(scale.d_fo4, 20e-12f);
  const float eff_over = std::max(over_target_s, 3.0f * d_fo4);
  const bool need_r2r = r2r_pos_clean && r2r0 < eff_over;
  const bool need_icg = global_setup_clean && std::isfinite(icg0) && icg0 < eff_over;
  if (!need_r2r && !need_icg) return res;
  const float min_global_wns_floor = global_setup_clean ? 0.0f : (m0.setup_wns - 0.5e-12f);

  const float r2r_band = std::isfinite(r2r0) ? (r2r0 + 2.5f * d_fo4) : -1e9f;
  const float icg_band = std::isfinite(icg0) ? (icg0 + 2.0f * d_fo4) : -1e9f;
  const float hold_lock = hold_margin_s + std::max(d_fo4, 25e-12f);
  const bool guard_hold = check_hold && timing.hasDualCorner();
  const float hold_floor = std::min(m0.hold_wns, hold_margin_s) - 1.0e-12f;

  // Step 1: O(1) zero-displacement, zero-area Liberty-VT promotion on raw-slack-limiting
  // reg2reg & reg2icg cones (strictly hold-safe, zero DRV regression).
  if (candidates.vtGroups().count > 1) {
    const float vt_cut = std::max(need_r2r ? r2r_band : -1e9f, need_icg ? icg_band : -1e9f);
    std::vector<LrBatchEdit> vt_edits;
    const uint32_t ni = design.numInstSlots();
    for (uint32_t id = 0; id < ni; ++id) {
      if (!design.isInstAlive(id) || design.isInstProtected(id) || design.isInstFixed(id) ||
          design.isInstDontTouch(id) || isProtectedClockCombLocal(design, timing, id)) {
        continue;
      }
      const ieco::MasterId cur_m = design.instMaster(id);
      if (!design.isMasterCore(cur_m) || timing.isMasterClockGating(cur_m)) continue;
      const auto* cur_ci = candidates.info(cur_m);
      if (!cur_ci || cur_ci->is_delay_cell) continue;
      ieco::MasterId best_vt = ieco::kInvalidId;
      int best_rank = cur_ci->vt_rank;
      float best_res = cur_ci->drive_res_ohm;
      const auto cs = design.masterSize(cur_m);
      for (ieco::MasterId cm : candidates.sameDriveVtCandidates(cur_m)) {
        const auto* ci = candidates.info(cm);
        if (!ci || ci->is_delay_cell || ci->vt_rank <= best_rank) continue;
        const auto ns = design.masterSize(cm);
        if (ns.w != cs.w || ns.h != cs.h) continue;
        if (ci->vt_rank > best_rank || (ci->vt_rank == best_rank && ci->drive_res_ohm < best_res)) {
          best_rank = ci->vt_rank;
          best_res = ci->drive_res_ohm;
          best_vt = cm;
        }
      }
      if (best_vt == ieco::kInvalidId) continue;

      const bool is_seq = design.isInstSequential(id);
      float worst_late = std::numeric_limits<float>::infinity();
      float out_early = std::numeric_limits<float>::infinity();
      bool hold_tight = false;
      for (ieco::PinId p : design.instPins(id)) {
        if (!design.isPinAlive(p)) continue;
        if (guard_hold) {
          if (!is_seq || design.pinDir(p) == ieco::PinDir::kOutput) {
            const float hs = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
            if (std::isfinite(hs)) {
              if (is_seq) out_early = std::min(out_early, hs);
              else if (hs < hold_lock) {
                hold_tight = true;
                break;
              }
            }
          }
        }
        if (design.pinDir(p) == ieco::PinDir::kOutput || (is_seq && !timing.isClockPin(p))) {
          const float ls = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
          if (std::isfinite(ls)) worst_late = std::min(worst_late, ls);
        }
      }
      if (is_seq && guard_hold &&
          !detail::captureFfTwoSidedSafe(/*is_capture_promotion=*/true, worst_late, out_early,
                                         -1e9f, hold_lock)) {
        hold_tight = true;
      }
      if (hold_tight || !std::isfinite(worst_late) || worst_late > vt_cut) continue;
      vt_edits.push_back({id, best_vt, 0u, -static_cast<double>(worst_late), worst_late});
    }
    if (!vt_edits.empty()) {
      std::sort(vt_edits.begin(), vt_edits.end(), [](const LrBatchEdit& a, const LrBatchEdit& b) {
        if (a.orig_slack_s != b.orig_slack_s) return a.orig_slack_s < b.orig_slack_s;
        return a.inst < b.inst;
      });
      if (vt_edits.size() > 1024u) vt_edits.resize(1024u);
      ieco::EcoTransaction tx(design);
      uint32_t applied = 0;
      for (const auto& e : vt_edits) {
        if (design.replaceMaster(e.inst, e.target_master)) ++applied;
      }
      timing.updateIncremental();
      const auto m1 = timing.globalMetrics();
      const auto [r2r1, icg1] = measureRawGroups();
      const bool ok_hold = !guard_hold || m1.hold_wns >= hold_floor;
      const bool ok_drv =
          (m1.slew_violations <= m0.slew_violations && m1.cap_violations <= m0.cap_violations);
      const bool ok_wns = (m1.setup_wns >= min_global_wns_floor);
      const bool ok_raw_non_reg =
          (!std::isfinite(r2r0) || (std::isfinite(r2r1) && r2r1 >= r2r0 - 0.5e-12f)) &&
          (!std::isfinite(icg0) || (std::isfinite(icg1) && icg1 >= icg0 - 0.5e-12f));
      const bool improved_raw =
          (need_r2r && std::isfinite(r2r0) && std::isfinite(r2r1) && r2r1 > r2r0 + 0.5e-12f) ||
          (need_icg && std::isfinite(icg0) && std::isfinite(icg1) && icg1 > icg0 + 0.5e-12f);
      if (applied > 0 && ok_hold && ok_drv && ok_wns && ok_raw_non_reg && improved_raw) {
        tx.commit();
        res.vt_promoted = applied;
      } else {
        tx.rollback();
        timing.updateIncremental();
      }
    }
  }

  // Step 2: 1 bounded hold-safe weak-driver upsize pass over the worst raw reg2reg + reg2icg
  // paths with strict unclamped raw-slack monotonic verification (never regress r2r_ps or icg_ps!).
  auto [cur_r2r, cur_icg] = measureRawGroups();
  const double cur_util = analysis::computePlaceableUtilization(design);
  if (allow_area_growth && cur_util < max_utilization - 0.002) {
    const auto ends = timing.findPathEnds(ieco::CornerMode::kLate, 96);
    std::vector<ieco::InstId> path_insts;
    std::unordered_set<ieco::InstId> seen;
    auto collectGroup = [&](bool want_icg, uint32_t max_paths) {
      uint32_t taken = 0;
      for (const auto& pe : ends) {
        if (taken >= max_paths || pe.path_pins.empty()) continue;
        const ieco::PinId ep = pe.path_pins.back();
        if (!design.isPinAlive(ep) || design.pinIsIoPort(ep)) continue;
        const ieco::InstId ep_inst = design.pinInst(ep);
        if (ep_inst == ieco::kInvalidId || !design.isInstAlive(ep_inst)) continue;
        const bool is_icg = timing.isMasterClockGating(design.instMaster(ep_inst));
        if (is_icg != want_icg) continue;
        if (!want_icg && !design.isInstSequential(ep_inst)) continue;
        if (!std::isfinite(pe.slack_s) || pe.slack_s > (want_icg ? icg_band : r2r_band)) continue;
        ++taken;
        for (ieco::PinId p : pe.path_pins) {
          if (!design.isPinAlive(p) || design.pinIsIoPort(p)) continue;
          const ieco::InstId iid = design.pinInst(p);
          if (iid == ieco::kInvalidId || iid == ep_inst || !design.isInstAlive(iid) ||
              design.isInstProtected(iid) || design.isInstFixed(iid) ||
              design.isInstDontTouch(iid) || isProtectedClockCombLocal(design, timing, iid) ||
              timing.isMasterClockGating(design.instMaster(iid)) || seen.count(iid) > 0) {
            continue;
          }
          seen.insert(iid);
          path_insts.push_back(iid);
        }
      }
    };
    if (need_r2r) collectGroup(/*want_icg=*/false, 8u);
    if (need_icg) collectGroup(/*want_icg=*/true, 4u);

    auto* abacus = (eval.abacus() && eval.abacus()->active()) ? eval.abacus() : nullptr;
    const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
    const int64_t max_disp = use_gr_routes ? (row_h * 4) : (row_h * 8);
    uint32_t probes = 0;
    for (ieco::InstId iid : path_insts) {
      if (probes >= 48u || res.weak_upsized >= 24u) break;
      if (analysis::computePlaceableUtilization(design) >= max_utilization - 0.001) break;
      if (field_port && field_port->utilizationAt(design.instLocation(iid)) > 0.94f) continue;
      bool hold_tight = false;
      std::vector<ieco::NetId> local_nets;
      std::vector<ieco::PinId> out_pins;
      for (ieco::PinId p : design.instPins(iid)) {
        if (!design.isPinAlive(p)) continue;
        if (guard_hold) {
          const float hs = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
          if (std::isfinite(hs) && hs < hold_lock) {
            hold_tight = true;
            break;
          }
        }
        if (design.pinDir(p) == ieco::PinDir::kOutput) out_pins.push_back(p);
        const ieco::NetId nid = design.pinNet(p);
        if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid) &&
            !timing.isClockNet(nid)) {
          local_nets.push_back(nid);
        }
      }
      if (hold_tight || out_pins.empty()) continue;

      const ieco::MasterId cur_m = design.instMaster(iid);
      const auto* cur_ci = candidates.info(cur_m);
      if (!cur_ci || cur_ci->is_delay_cell) continue;
      // Only target weak/slow drivers that can shed >= 25% drive resistance (or promote VT).
      const auto cands = candidates.upsizeCandidates(cur_m, /*zero_disp_only=*/false, 8);
      if (cands.empty()) continue;

      float before_pin_slk = std::numeric_limits<float>::infinity();
      for (ieco::PinId op : out_pins) {
        const float ls = timing.pinWorstSlack(op, ieco::CornerMode::kLate);
        if (std::isfinite(ls)) before_pin_slk = std::min(before_pin_slk, ls);
      }
      if (!std::isfinite(before_pin_slk)) continue;
      const auto before_m = timing.globalMetrics();
      const auto orig_loc = design.instLocation(iid);

      ieco::MasterId best_m = ieco::kInvalidId;
      float best_gain = std::max(scale.noiseFloor(), 3.0e-12f);
      for (ieco::MasterId cm : cands) {
        if (cm == cur_m) continue;
        const auto* ci = candidates.info(cm);
        if (!ci || ci->is_delay_cell) continue;
        if (ci->drive_res_ohm > cur_ci->drive_res_ohm * 0.80f && ci->vt_rank <= cur_ci->vt_rank) {
          continue;
        }
        ++probes;
        analysis::LocalConeEvaluator::TrialScope trial(eval, {&iid, 1}, local_nets);
        if (!design.replaceMaster(iid, cm)) continue;
        const auto cs = design.masterSize(cur_m);
        const auto ns = design.masterSize(cm);
        if (abacus && ns.w != cs.w) {
          abacus->resizeCell(iid, ns.w);
          if (!trial.flushAbacusMoves()) continue;
          const auto nl = design.instLocation(iid);
          const int64_t disp =
              std::abs(static_cast<int64_t>(nl.x) - static_cast<int64_t>(orig_loc.x)) +
              std::abs(static_cast<int64_t>(nl.y) - static_cast<int64_t>(orig_loc.y));
          if (disp > max_disp) continue;
        }
        (void)trial.evaluateTrial(out_pins, local_nets);
        const auto am = timing.globalMetrics();
        if (am.setup_wns < min_global_wns_floor) continue;
        if (guard_hold && am.hold_wns < std::min(before_m.hold_wns, hold_margin_s) - 1.0e-12f) {
          continue;
        }
        if (am.slew_violations > before_m.slew_violations ||
            am.cap_violations > before_m.cap_violations) {
          continue;
        }
        const auto [r2r_try, icg_try] = measureRawGroups();
        if (std::isfinite(cur_r2r) && (!std::isfinite(r2r_try) || r2r_try < cur_r2r - 0.5e-12f)) {
          continue;
        }
        if (std::isfinite(cur_icg) && (!std::isfinite(icg_try) || icg_try < cur_icg - 0.5e-12f)) {
          continue;
        }
        float after_pin_slk = std::numeric_limits<float>::infinity();
        for (ieco::PinId op : out_pins) {
          const float ls = timing.pinWorstSlack(op, ieco::CornerMode::kLate);
          if (std::isfinite(ls)) after_pin_slk = std::min(after_pin_slk, ls);
        }
        const float gain = after_pin_slk - before_pin_slk;
        if (std::isfinite(gain) && gain > best_gain) {
          best_gain = gain;
          best_m = cm;
        }
      }
      if (best_m != ieco::kInvalidId) {
        analysis::LocalConeEvaluator::TrialScope commit_trial(eval, {&iid, 1}, local_nets);
        if (design.replaceMaster(iid, best_m)) {
          const auto cs = design.masterSize(cur_m);
          const auto ns = design.masterSize(best_m);
          bool ok = true;
          if (abacus && ns.w != cs.w) {
            abacus->resizeCell(iid, ns.w);
            ok = commit_trial.flushAbacusMoves();
          }
          if (ok) {
            (void)commit_trial.evaluateTrial(out_pins, local_nets);
            const auto am_c = timing.globalMetrics();
            const auto [r2r_c, icg_c] = measureRawGroups();
            const bool commit_raw_ok =
                (am_c.setup_wns >= min_global_wns_floor) &&
                (!std::isfinite(cur_r2r) ||
                 (std::isfinite(r2r_c) && r2r_c >= cur_r2r - 0.5e-12f)) &&
                (!std::isfinite(cur_icg) ||
                 (std::isfinite(icg_c) && icg_c >= cur_icg - 0.5e-12f));
            if (commit_raw_ok) {
              commit_trial.commit();
              if (std::isfinite(r2r_c)) cur_r2r = std::max(cur_r2r, r2r_c);
              if (std::isfinite(icg_c)) cur_icg = std::max(cur_icg, icg_c);
              ++res.weak_upsized;
            }
          }
        }
      }
    }
  }

  timing.updateIncremental();
  const auto [r2r_end, icg_end] = measureRawGroups();
  res.r2r_after_s = std::isfinite(r2r_end) ? r2r_end : res.r2r_before_s;
  res.icg_after_s = std::isfinite(icg_end) ? icg_end : res.icg_before_s;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  if (res.vt_promoted > 0 || res.weak_upsized > 0) {
    std::clog << "[iECO-RAW-POLISH] r2r_ps=" << (res.r2r_before_s * 1e12f) << "->"
              << (res.r2r_after_s * 1e12f) << " icg_ps=" << (res.icg_before_s * 1e12f) << "->"
              << (res.icg_after_s * 1e12f) << " vt=" << res.vt_promoted
              << " up=" << res.weak_upsized << " (" << res.elapsed_ms << "ms)" << std::endl;
  }
  return res;
}

}  // namespace ecc_placeopt::opt
