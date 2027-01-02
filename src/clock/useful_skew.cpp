// SPDX-License-Identifier: MIT
#include "ecc_placeopt/clock/useful_skew.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <queue>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ieco/eco_transaction.hpp"

namespace ecc_placeopt::clock {
namespace {

// A Liberty hard macro can have LEF CLASS CORE. Keep its clock anchored in
// both planners, including when it shares an upstream clock driver.
bool isSkewCoreMaster(const ieco::DesignView& design, const ieco::TimingView& timing,
                      ieco::MasterId mid) {
  return design.isMasterCore(mid) && !timing.isMasterMacro(mid);
}

bool isMovableCore(const ieco::DesignView& design, const ieco::TimingView& timing,
                   ieco::InstId inst, ieco::MasterId mid) {
  return isSkewCoreMaster(design, timing, mid) &&
         !design.isInstProtected(inst) && !design.isInstFixed(inst);
}

struct ClockDelayCell {
  std::vector<ieco::MasterId> chain;  // chain[0] (source-side) -> ... -> chain.back() (leaf-side)
  double delay_late_s = 0.0;
  double delay_early_s = 0.0;
  int32_t width_dbu = 0;
  double area_dbu2 = 0;
  uint32_t stages() const { return static_cast<uint32_t>(chain.size()); }
};

struct RawInvCell {
  ieco::MasterId mid = ieco::kInvalidId;
  std::string in_t;
  std::string out_t;
  int32_t width_dbu = 0;
  double area_dbu2 = 0.0;
};

std::vector<ClockDelayCell> buildClockDelayPalette(const ieco::DesignView& design,
                                                   const ieco::TimingView& timing,
                                                   const analysis::TechDesignScale& scale,
                                                   double max_push_s, bool respect_dont_use,
                                                   double& out_alpha_hold) {
  std::vector<ClockDelayCell> single_raw;
  std::vector<RawInvCell> inv_raw;
  // Probe at realistic clock-leaf load (2-6 FF CK pins + 3D GR wire ~45 fF) so weak
  // Qualify drive strength & max_slew at heavy 45fF load so weak 0.5x/1x cells NEVER enter
  // the clock delay palette, while predicting actual leaf delay at realistic 1-2 FF skew load
  // (8fF) so 25..40ps single-stage and multi-stage chains match OpenSTA within ~10%!
  const float filter_load_c = std::max(scale.c_buf_typ * 16.0f, 45e-15f);
  const float delay_load_c = std::max(scale.c_buf_typ * 3.0f, 8e-15f);
  const float inv_mid_c = std::max(scale.c_buf_typ * 2.5f, 6e-15f);
  const float slew = std::max(scale.slew_typ, 20e-12f);
  const double max_out_slew = std::min(160e-12, 3.0 * std::max(double(slew), 30e-12));
  const uint32_t nm = design.numMasters();
  double max_alpha = 0.0;
  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if (!isSkewCoreMaster(design, timing, mid)) continue;
    const bool is_buf = timing.isMasterBuffer(mid);
    const bool is_inv = !is_buf && timing.isMasterInverter(mid);
    if (!is_buf && !is_inv) continue;
    if (respect_dont_use && design.isDontUseMaster(mid)) continue;
    // Never insert delay cells (DLY*/DELAY*/DEL*) on clock trees: poor slew/OCV matching.
    std::string up_name(design.masterName(mid));
    for (char& ch : up_name) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    if (up_name.find("DLY") != std::string::npos || up_name.find("DELAY") != std::string::npos ||
        up_name.rfind("DEL", 0) == 0) {
      continue;
    }
    // Only use clock-grade buffers/inverters strong enough to keep crisp clock slews under 3D GR load.
    const float mc = timing.masterMaxCap(mid);
    if (std::isfinite(mc) && mc > 0.0f && mc < filter_load_c * 2.0f) continue;
    const float r_drv = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
    if (scale.r_typ > 0.0f && std::isfinite(r_drv) && r_drv > 2.2f * scale.r_typ) {
      continue;
    }

    std::string in_t, out_t;
    for (const auto& t : design.masterTermNames(mid)) {
      if (!timing.masterOutputFunction(mid, t).empty()) out_t = t;
    }
    if (out_t.empty()) continue;
    for (const auto& t : design.masterTermNames(mid)) {
      if (t == out_t) continue;
      if (timing.predictCellArc(mid, t, out_t, filter_load_c, slew).valid) {
        in_t = t;
        break;
      }
    }
    if (in_t.empty()) continue;

    const auto size = design.masterSize(mid);
    if (size.w <= 0 || size.h <= 0) continue;

    if (is_inv) {
      // Qualify inverter slew at heavy filter_load_c so weak inverters are excluded.
      const auto flr = timing.predictCellArc(mid, in_t, out_t, filter_load_c, slew,
                                             ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto flf = timing.predictCellArc(mid, in_t, out_t, filter_load_c, slew,
                                             ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (!flr.valid || !flf.valid ||
          std::max(double(flr.slew_s), double(flf.slew_s)) > max_out_slew) {
        continue;
      }
      inv_raw.push_back({mid, std::move(in_t), std::move(out_t), size.w,
                         static_cast<double>(size.area())});
      continue;
    }

    const auto flr = timing.predictCellArc(mid, in_t, out_t, filter_load_c, slew,
                                           ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto flf = timing.predictCellArc(mid, in_t, out_t, filter_load_c, slew,
                                           ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    if (!flr.valid || !flf.valid ||
        std::max(double(flr.slew_s), double(flf.slew_s)) > max_out_slew) {
      continue;
    }
    const auto lr = timing.predictCellArc(mid, in_t, out_t, delay_load_c, slew,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto lf = timing.predictCellArc(mid, in_t, out_t, delay_load_c, slew,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    const auto er = timing.predictCellArc(mid, in_t, out_t, delay_load_c, slew,
                                          ieco::CornerMode::kEarly, ieco::RiseFall::kRise);
    const auto ef = timing.predictCellArc(mid, in_t, out_t, delay_load_c, slew,
                                          ieco::CornerMode::kEarly, ieco::RiseFall::kFall);
    if (!lr.valid || !lf.valid) continue;
    const double d_late = 0.5 * (double(lr.delay_s) + double(lf.delay_s));
    const double d_early = (er.valid && ef.valid)
                               ? 0.5 * (double(er.delay_s) + double(ef.delay_s))
                               : (0.65 * d_late);
    const double out_slew = std::max(double(lr.slew_s), double(lf.slew_s));
    const double min_buf_dly = std::max(3e-12, 0.10 * std::max(20e-12, static_cast<double>(scale.d_fo4)));
    if (!std::isfinite(d_late) || d_late < min_buf_dly || out_slew > max_out_slew) {
      continue;
    }
    if (d_late > 1e-12 && std::isfinite(d_early)) {
      max_alpha = std::max(max_alpha, std::clamp(d_early / d_late, 0.35, 1.25));
    }
    ClockDelayCell c;
    c.chain = {mid};
    c.delay_late_s = d_late;
    c.delay_early_s = d_early;
    c.width_dbu = size.w;
    c.area_dbu2 = static_cast<double>(size.area());
    single_raw.push_back(std::move(c));
  }

  // Build polarity-preserving INV+INV pairs (fine ~28..45ps steps with crisp clock slew,
  // matching high-drive inverter pairs!).
  std::vector<ClockDelayCell> inv_pairs;
  for (const auto& a : inv_raw) {
    const auto a_lr = timing.predictCellArc(a.mid, a.in_t, a.out_t, inv_mid_c, slew,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto a_lf = timing.predictCellArc(a.mid, a.in_t, a.out_t, inv_mid_c, slew,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    if (!a_lr.valid || !a_lf.valid) continue;
    const float mid_slew = std::max(a_lr.slew_s, a_lf.slew_s);
    if (!std::isfinite(mid_slew) || mid_slew > max_out_slew) continue;
    const auto a_er = timing.predictCellArc(a.mid, a.in_t, a.out_t, inv_mid_c, slew,
                                            ieco::CornerMode::kEarly, ieco::RiseFall::kRise);
    const auto a_ef = timing.predictCellArc(a.mid, a.in_t, a.out_t, inv_mid_c, slew,
                                            ieco::CornerMode::kEarly, ieco::RiseFall::kFall);
    const double da_late = 0.5 * (double(a_lr.delay_s) + double(a_lf.delay_s));
    const double da_early = (a_er.valid && a_ef.valid)
                                ? 0.5 * (double(a_er.delay_s) + double(a_ef.delay_s))
                                : (0.65 * da_late);
    for (const auto& b : inv_raw) {
      const auto b_lr = timing.predictCellArc(b.mid, b.in_t, b.out_t, delay_load_c, mid_slew,
                                              ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto b_lf = timing.predictCellArc(b.mid, b.in_t, b.out_t, delay_load_c, mid_slew,
                                              ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (!b_lr.valid || !b_lf.valid) continue;
      const double b_slew = std::max(double(b_lr.slew_s), double(b_lf.slew_s));
      if (!std::isfinite(b_slew) || b_slew > max_out_slew) continue;
      const auto b_er = timing.predictCellArc(b.mid, b.in_t, b.out_t, delay_load_c, mid_slew,
                                              ieco::CornerMode::kEarly, ieco::RiseFall::kRise);
      const auto b_ef = timing.predictCellArc(b.mid, b.in_t, b.out_t, delay_load_c, mid_slew,
                                              ieco::CornerMode::kEarly, ieco::RiseFall::kFall);
      const double db_late = 0.5 * (double(b_lr.delay_s) + double(b_lf.delay_s));
      const double db_early = (b_er.valid && b_ef.valid)
                                  ? 0.5 * (double(b_er.delay_s) + double(b_ef.delay_s))
                                  : (0.65 * db_late);
      const double dl = da_late + db_late;
      const double de = da_early + db_early;
      // Preserve 2-edge pulse-width / duty-cycle balance across the negative-unate pair:
      // stage-1 fall + stage-2 rise vs stage-1 rise + stage-2 fall.
      const double pair_rise = double(a_lf.delay_s) + double(b_lr.delay_s);
      const double pair_fall = double(a_lr.delay_s) + double(b_lf.delay_s);
      if (std::abs(pair_rise - pair_fall) > 0.35 * max_out_slew) continue;
      const double min_pair_dly = std::max(5e-12, 0.15 * std::max(20e-12, static_cast<double>(scale.d_fo4)));
      if (!std::isfinite(dl) || dl < min_pair_dly) continue;
      if (dl > 1e-12 && std::isfinite(de)) {
        max_alpha = std::max(max_alpha, std::clamp(de / dl, 0.35, 1.25));
      }
      ClockDelayCell pair_cell;
      pair_cell.chain = {a.mid, b.mid};
      pair_cell.delay_late_s = dl;
      pair_cell.delay_early_s = de;
      pair_cell.width_dbu = a.width_dbu + b.width_dbu;
      pair_cell.area_dbu2 = a.area_dbu2 + b.area_dbu2;
      inv_pairs.push_back(std::move(pair_cell));
    }
  }

  out_alpha_hold = (max_alpha > 0.0) ? std::clamp(max_alpha, 0.55, 1.25) : 0.70;
  if (single_raw.empty() && inv_pairs.empty()) return {};

  auto betterCell = [](const ClockDelayCell& a, const ClockDelayCell& b) {
    if (a.width_dbu != b.width_dbu) return a.width_dbu < b.width_dbu;
    return a.stages() < b.stages();
  };

  // Bucket atomic non-inverting blocks (1-stage BUF + 2-stage INV+INV) by ~0.16 * fo4 steps.
  const double atom_step = std::max(6e-12, 0.16 * std::max(20e-12, static_cast<double>(scale.d_fo4)));
  std::map<int, ClockDelayCell> atom_buckets;
  auto insertAtom = [&](const ClockDelayCell& c) {
    const int b = static_cast<int>(std::llround(c.delay_late_s / atom_step));
    auto it = atom_buckets.find(b);
    if (it == atom_buckets.end() || betterCell(c, it->second)) {
      atom_buckets[b] = c;
    }
  };
  for (const auto& c : single_raw) insertAtom(c);
  for (const auto& c : inv_pairs) insertAtom(c);
  std::vector<ClockDelayCell> atoms;
  double min_atom_dly = std::numeric_limits<double>::infinity();
  for (const auto& [_, c] : atom_buckets) {
    min_atom_dly = std::min(min_atom_dly, c.delay_late_s);
    atoms.push_back(c);
  }

  auto concatCell = [](const ClockDelayCell& a, const ClockDelayCell& b) -> ClockDelayCell {
    ClockDelayCell out;
    out.chain.reserve(a.chain.size() + b.chain.size());
    out.chain.insert(out.chain.end(), a.chain.begin(), a.chain.end());
    out.chain.insert(out.chain.end(), b.chain.begin(), b.chain.end());
    out.delay_late_s = a.delay_late_s + b.delay_late_s;
    out.delay_early_s = a.delay_early_s + b.delay_early_s;
    out.width_dbu = a.width_dbu + b.width_dbu;
    out.area_dbu2 = a.area_dbu2 + b.area_dbu2;
    return out;
  };

  // Compose polarity-preserving delay chains up to the physical max_push_s horizon via
  // Pareto bucket DP (no hardcoded 6-stage cap: depth is bounded naturally by positive stage
  // delay and max_push_s).
  const double chain_cap = max_push_s * 1.05;
  const uint32_t max_chain_stages = std::max<uint32_t>(
      4u,
      static_cast<uint32_t>(std::ceil(chain_cap / std::max(10e-12, min_atom_dly))) * 2u + 2u);
  const double chain_step = std::max(8e-12, 0.20 * std::max(20e-12, static_cast<double>(scale.d_fo4)));
  std::map<int, ClockDelayCell> all_buckets;
  auto insertPalette = [&](const ClockDelayCell& c) -> bool {
    if (c.delay_late_s > chain_cap || c.chain.empty() || c.stages() > max_chain_stages) {
      return false;
    }
    const int kb = static_cast<int>(std::llround(c.delay_late_s / chain_step));
    auto it = all_buckets.find(kb);
    if (it == all_buckets.end() || betterCell(c, it->second)) {
      all_buckets[kb] = c;
      return true;
    }
    return false;
  };
  for (const auto& a : atoms) insertPalette(a);
  for (uint32_t iter = 1; iter < max_chain_stages; ++iter) {
    std::vector<ClockDelayCell> current;
    current.reserve(all_buckets.size());
    for (const auto& [_, c] : all_buckets) current.push_back(c);
    bool improved = false;
    for (const auto& prefix : current) {
      for (const auto& atom : atoms) {
        if (prefix.stages() + atom.stages() > max_chain_stages) continue;
        if (prefix.delay_late_s + atom.delay_late_s > chain_cap) continue;
        if (insertPalette(concatCell(prefix, atom))) improved = true;
      }
    }
    if (!improved) break;
  }

  std::vector<ClockDelayCell> result;
  result.reserve(all_buckets.size());
  for (const auto& [_, c] : all_buckets) result.push_back(c);
  std::sort(result.begin(), result.end(), [](const ClockDelayCell& a, const ClockDelayCell& b) {
    if (a.delay_late_s != b.delay_late_s) return a.delay_late_s < b.delay_late_s;
    if (a.stages() != b.stages()) return a.stages() < b.stages();
    return a.width_dbu < b.width_dbu;
  });
  return result;
}

uint32_t countExistingUskewStages(const ieco::DesignView& design, const ieco::TimingView& timing,
                                  ieco::PinId clk_pin) {
  uint32_t count = 0;
  ieco::PinId cur_pin = clk_pin;
  for (int hop = 0; hop < 256 && cur_pin != ieco::kInvalidId && design.isPinAlive(cur_pin); ++hop) {
    const ieco::NetId n = design.pinNet(cur_pin);
    if (n == ieco::kInvalidId || !design.isNetAlive(n)) break;
    const ieco::PinId drv = design.netDriverPin(n);
    if (drv == ieco::kInvalidId || design.pinIsIoPort(drv)) break;
    const ieco::InstId di = design.pinInst(drv);
    if (di == ieco::kInvalidId || !design.isInstAlive(di)) break;
    if (!design.instName(di).starts_with("uskew_")) break;
    ++count;
    ieco::PinId next_in = ieco::kInvalidId;
    for (ieco::PinId ip : design.instPins(di)) {
      if (design.isPinAlive(ip) && design.pinDir(ip) == ieco::PinDir::kInput) {
        next_in = ip;
        break;
      }
    }
    if (next_in == ieco::kInvalidId) break;
    cur_pin = next_in;
  }
  (void)timing;
  return count;
}

ieco::InstId findDirectIcgDriver(const ieco::DesignView& design, const ieco::TimingView& timing,
                                 ieco::PinId clk_pin) {
  if (clk_pin == ieco::kInvalidId || !design.isPinAlive(clk_pin)) return ieco::kInvalidId;
  const ieco::NetId n = design.pinNet(clk_pin);
  if (n == ieco::kInvalidId || !design.isNetAlive(n)) return ieco::kInvalidId;
  const ieco::PinId drv = design.netDriverPin(n);
  if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) {
    return ieco::kInvalidId;
  }
  const ieco::InstId di = design.pinInst(drv);
  if (di == ieco::kInvalidId || !design.isInstAlive(di)) return ieco::kInvalidId;
  if (timing.isMasterClockGating(design.instMaster(di))) return di;
  return ieco::kInvalidId;
}

ieco::PinId findClockPinOfInst(const ieco::DesignView& design, const ieco::TimingView& timing,
                               ieco::InstId inst) {
  if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) return ieco::kInvalidId;

  // Step 0: Collect live INPUT pins only (never return an output like ICG/ECK or FF/Q!).
  std::vector<ieco::PinId> inputs;
  std::vector<ieco::PinId> outputs;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    const auto dir = design.pinDir(p);
    if (dir == ieco::PinDir::kInput) inputs.push_back(p);
    else if (dir == ieco::PinDir::kOutput) outputs.push_back(p);
  }
  if (inputs.empty()) return ieco::kInvalidId;

  auto isClockConnected = [&](ieco::PinId p) -> bool {
    const ieco::NetId n = design.pinNet(p);
    return n != ieco::kInvalidId && design.isNetAlive(n) &&
           (design.isClockNet(n) || timing.isClockNet(n));
  };
  auto selectUnique = [&](const std::vector<ieco::PinId>& cands) -> ieco::PinId {
    if (cands.size() == 1u) return cands.front();
    return ieco::kInvalidId;
  };

  // Step 1: Active timing-arc resolution from instance outputs (CK->Q for FF/latch, CK->ECK for ICG).
  // Excludes data/enable pins (which are timing-check endpoints with no launch/propagation arc to output)
  // even when a clock signal is consumed as data on D or pins appear in arbitrary container order.
  std::unordered_set<ieco::PinId> active_arc_inputs;
  for (ieco::PinId op : outputs) {
    for (const auto& arc : timing.pinFaninArcs(op, ieco::CornerMode::kLate)) {
      if (arc.from_pin != ieco::kInvalidId && design.isPinAlive(arc.from_pin) &&
          design.pinInst(arc.from_pin) == inst && design.pinDir(arc.from_pin) == ieco::PinDir::kInput) {
        active_arc_inputs.insert(arc.from_pin);
      }
    }
  }
  if (!active_arc_inputs.empty()) {
    std::vector<ieco::PinId> strong;
    std::vector<ieco::PinId> fallback_clk;
    for (ieco::PinId ip : inputs) {
      if (!active_arc_inputs.count(ip)) continue;
      if (timing.isEndpointPin(ip)) continue;
      if (timing.isClockPin(ip)) strong.push_back(ip);
      else if (isClockConnected(ip)) fallback_clk.push_back(ip);
    }
    if (strong.size() == 1u) return strong.front();
    if (strong.size() > 1u) {
      std::vector<ieco::PinId> narrow;
      for (ieco::PinId ip : strong) {
        if (isClockConnected(ip)) narrow.push_back(ip);
      }
      return selectUnique(narrow);
    }
    if (!fallback_clk.empty()) return selectUnique(fallback_clk);
  }

  // Step 2: Liberty NLDM arc fallback (handles unloaded outputs where graph fanin arcs are absent).
  const ieco::MasterId mid = design.instMaster(inst);
  if (mid != ieco::kInvalidId) {
    const auto arc_sets = timing.masterNldmArcSets(mid, ieco::CornerMode::kLate);
    std::unordered_set<std::string> nldm_in_terms;
    for (const auto& a : arc_sets) {
      if (!a.in_term.empty()) nldm_in_terms.insert(a.in_term);
    }
    if (!nldm_in_terms.empty()) {
      std::vector<ieco::PinId> strong;
      std::vector<ieco::PinId> fallback_clk;
      for (ieco::PinId ip : inputs) {
        if (!nldm_in_terms.count(std::string(design.pinTermName(ip)))) continue;
        if (timing.isEndpointPin(ip)) continue;
        if (timing.isClockPin(ip)) strong.push_back(ip);
        else if (isClockConnected(ip)) fallback_clk.push_back(ip);
      }
      if (!strong.empty()) return selectUnique(strong);
      if (!fallback_clk.empty()) return selectUnique(fallback_clk);
    }
  }

  // Step 3: Sink-only / macro clock input fallback (still requires live input + non-endpoint + unique).
  std::vector<ieco::PinId> clk_role_inputs;
  std::vector<ieco::PinId> clk_net_inputs;
  for (ieco::PinId ip : inputs) {
    if (timing.isEndpointPin(ip)) continue;
    if (timing.isClockPin(ip)) clk_role_inputs.push_back(ip);
    if (isClockConnected(ip)) clk_net_inputs.push_back(ip);
  }
  if (!clk_role_inputs.empty()) return selectUnique(clk_role_inputs);
  if (!clk_net_inputs.empty()) return selectUnique(clk_net_inputs);
  return ieco::kInvalidId;
}

/// Trace a sequential clock pin backward through combinational clock buffers/inverters/ICGs
/// to its unique topological clock-root NetId so multi-clock / CDC paths never borrow skew
/// across distinct clock domains!
ieco::NetId traceClockRootNet(const ieco::DesignView& design, const ieco::TimingView& timing,
                              ieco::PinId clk_pin) {
  if (clk_pin == ieco::kInvalidId || !design.isPinAlive(clk_pin)) return ieco::kInvalidId;
  ieco::NetId cur_net = design.pinNet(clk_pin);
  for (int hop = 0; hop < 64 && cur_net != ieco::kInvalidId && design.isNetAlive(cur_net); ++hop) {
    const ieco::PinId drv = design.netDriverPin(cur_net);
    if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) {
      return cur_net;
    }
    const ieco::InstId di = design.pinInst(drv);
    if (di == ieco::kInvalidId || !design.isInstAlive(di)) return cur_net;
    const ieco::MasterId mid = design.instMaster(di);
    // Stop at generated-clock sequential dividers (non-ICG sequential cells).
    if (design.isInstSequential(di) && !timing.isMasterClockGating(mid)) {
      return cur_net;
    }
    ieco::NetId next_net = ieco::kInvalidId;
    for (ieco::PinId ip : design.instPins(di)) {
      if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
      const ieco::NetId in_n = design.pinNet(ip);
      if (in_n == ieco::kInvalidId || !design.isNetAlive(in_n)) continue;
      if (timing.isClockPin(ip) || design.isClockNet(in_n) || timing.isClockNet(in_n)) {
        next_net = in_n;
        break;
      }
      if (next_net == ieco::kInvalidId &&
          (timing.isMasterBuffer(mid) || timing.isMasterInverter(mid))) {
        next_net = in_n;
      }
    }
    if (next_net == ieco::kInvalidId || next_net == cur_net) return cur_net;
    cur_net = next_net;
  }
  return cur_net;
}

}  // namespace

bool detail::solveMinimumSkew(int num_vars, const std::vector<SkewConstraint>& constraints,
                              double max_push, std::vector<double>& pushes) {
  pushes.clear();
  if (num_vars < 0 || !std::isfinite(max_push) || max_push < 0.0) return false;
  const size_t n = static_cast<size_t>(num_vars) + 1;
  // Start at zero and propagate lower bounds along reversed edges:
  //    push[to] - push[from] <= weight  =>  push[from] >= push[to] - weight.
  // Forward shortest paths would instead give every unrelated FF its maximum push.
  std::vector<std::vector<std::pair<int, double>>> adj(n);
  for (const auto& e : constraints) {
    if (e.from < 0 || e.from > num_vars || e.to < 0 || e.to > num_vars ||
        !std::isfinite(e.weight)) return false;
    adj[e.to].emplace_back(e.from, e.weight);
  }
  std::vector<double> lower(n, 0.0);
  std::vector<size_t> depth(n, 0);
  std::vector<bool> queued(n, true);
  std::queue<int> q;
  for (size_t i = 0; i < n; ++i) {
    auto& row = adj[i];
    // Keep the tightest constraint when multiple paths share an FF pair.
    if (row.size() > 1) {
      std::sort(row.begin(), row.end());
      row.erase(std::unique(row.begin(), row.end(),
                            [](const auto& a, const auto& b) { return a.first == b.first; }),
                row.end());
    }
    q.push(static_cast<int>(i));
  }
  constexpr double kEps = 1e-16;
  while (!q.empty()) {
    const int u = q.front();
    q.pop();
    queued[u] = false;
    for (const auto& [v, weight] : adj[u]) {
      const double bound = lower[u] - weight;
      if (bound <= lower[v] + kEps) continue;
      // A strict improvement via n edges repeats a vertex on the improving path.
      // Counting relaxations instead would reject feasible parallel edges.
      if (v == 0 || bound > max_push + kEps || depth[u] + 1 >= n) return false;
      lower[v] = std::min(bound, max_push);
      depth[v] = depth[u] + 1;
      if (!queued[v]) {
        q.push(v);
        queued[v] = true;
      }
    }
  }
  pushes = std::move(lower);
  return true;
}

bool detail::physicalSkewGainAccepted(double wns_gain_s, double tns_before_s, double tns_after_s,
                                      double fo4_s, double min_gain_s, uint32_t buffers,
                                      uint32_t instances) {
  if (!buffers || !(fo4_s > 0.0) || !std::isfinite(fo4_s) || !std::isfinite(min_gain_s) ||
      !std::isfinite(wns_gain_s) || !std::isfinite(tns_before_s) || !std::isfinite(tns_after_s)) {
    return false;
  }
  // ECC-Sizer v79 physical clock insertion. The cheaper TNS-only test in
  // its polish pass is for resizing existing buffers, not new clock trees.
  if (wns_gain_s < std::max(min_gain_s, 0.25 * fo4_s) ||
      tns_after_s < tns_before_s - std::max(2.0 * fo4_s, 0.015 * std::abs(tns_before_s))) {
    return false;
  }
  const double per_buffer = wns_gain_s / buffers;
  if (buffers <= 24 || per_buffer >= 0.03 * fo4_s) return true;
  return wns_gain_s >= 2.0 * fo4_s && per_buffer >= 0.012 * fo4_s &&
         buffers <= std::max(48u, instances / 100u);
}

bool detail::skewHoldEndpointSafe(float before, float after, float setup_after,
                                  float margin, float max_deficit) {
  constexpr float kNoise = 1e-12f;
  if (std::isnan(before) || std::isnan(after) ||
      (std::isfinite(before) && !std::isfinite(after))) return false;
  if (after >= margin || after >= before - kNoise) return true;
  // An unrelated pre-existing violation must never donate its negative slack.
  if (after < std::min(before, margin) - max_deficit - kNoise) return false;
  const float required_setup = std::max(140e-12f, margin - after + 80e-12f);
  return std::isfinite(setup_after) && setup_after >= required_setup;
}

bool detail::skewHoldLaunchRepairable(float before, float after, float launch_setup_after,
                                      float margin, float max_deficit) {
  constexpr float kNoise = 1e-12f;
  if (std::isnan(before) || std::isnan(after) ||
      (std::isfinite(before) && !std::isfinite(after))) return false;
  if (after >= margin || after >= before - kNoise) return true;
  if (after < std::min(before, margin) - max_deficit - kNoise) return false;
  const float deficit = std::max(0.0f, margin - after);
  const float required_launch_setup = std::max(140e-12f, 2.0f * deficit + 80e-12f);
  return std::isfinite(launch_setup_after) && launch_setup_after >= required_launch_setup;
}

UsefulSkewResult runDualCornerUsefulSkew(ieco::EcoSession& session,
                                         const analysis::TechDesignScale& scale,
                                         const UsefulSkewOptions& opts) {
  UsefulSkewResult res;
  auto& design = session.design();
  auto& timing = session.timing();
  if (!opts.enabled || !design.isAttached() || !timing.isAttached()) return res;
  if (opts.parasitics && session.routing().isAttached()) {
    opts.parasitics->setRoutingView(&session.routing());
  }

  const auto before_m = timing.globalMetrics();
  res.setup_wns_before_s = before_m.setup_wns;
  res.setup_tns_before_s = before_m.setup_tns;
  res.hold_wns_before_s = before_m.hold_wns;

  const bool use_physical = opts.physical_buffers && timing.isPropagatedClock();
  const bool need_hold_fix = use_physical && opts.enable_hold_fixing_skew &&
                             before_m.hold_wns < opts.hold_fixing_trigger_s;
  if ((before_m.setup_wns >= 0.0f && !need_hold_fix) ||
      (use_physical && (!opts.abacus || !opts.abacus->active() ||
                        !std::isfinite(opts.max_utilization)))) {
    res.setup_wns_after_s = before_m.setup_wns;
    res.setup_tns_after_s = before_m.setup_tns;
    res.hold_wns_after_s = before_m.hold_wns;
    return res;
  }

  const double min_gain_s = use_physical ? std::max<double>(opts.min_wns_gain_s, 0.25 * scale.d_fo4)
                                         : opts.min_wns_gain_s;
  const double clk_period = std::max(1e-10, static_cast<double>(timing.primaryClockPeriod()));
  // When max_push_period_ratio <= 0.0, let the timing graph, hold checks, and legal sites
  // govern maximum push depth (bounded only by single-cycle non-wrap safety < clk_period).
  const double period_push_cap =
      (opts.max_push_period_ratio > 0.0)
          ? std::clamp(opts.max_push_period_ratio, 0.05, 0.95) * clk_period
          : 0.95 * clk_period;
  const double max_push =
      (opts.max_push_fo4 > 0.0)
          ? std::min(period_push_cap,
                     opts.max_push_fo4 * std::max(1e-12, static_cast<double>(scale.d_fo4)))
          : period_push_cap;
  const uint32_t eff_max_rounds = (opts.max_rounds > 0) ? opts.max_rounds : 512u;
  const uint32_t eff_max_stages_per_ff =
      (opts.max_stages_per_ff > 0) ? opts.max_stages_per_ff : std::numeric_limits<uint32_t>::max();
  const double base_hold_margin =
      use_physical ? std::clamp(static_cast<double>(opts.hold_margin_s),
                                static_cast<double>(opts.min_hold_guard_s), 20e-12)
                   : static_cast<double>(opts.hold_margin_s);
  const double hold_guard = base_hold_margin + opts.hold_guard_fo4 * scale.d_fo4;
  double alpha_hold = std::max(1.0, opts.ocv_hold_factor);
  double min_buffer_area = std::numeric_limits<double>::infinity();
  std::vector<ClockDelayCell> palette;
  if (use_physical) {
    palette = buildClockDelayPalette(design, timing, scale, max_push, opts.respect_dont_use, alpha_hold);
    alpha_hold = std::max(alpha_hold, std::max(1.0, opts.ocv_hold_factor));
    if (palette.empty()) {
      res.setup_wns_after_s = before_m.setup_wns;
      res.setup_tns_after_s = before_m.setup_tns;
      res.hold_wns_after_s = before_m.hold_wns;
      return res;
    }
    // Lower bound only. RepairHold must still validate the exact master, site and slack.
    if (opts.allow_repairable_hold_deficit_s > 0.0f) {
      for (ieco::MasterId mid = 0; mid < design.numMasters(); ++mid) {
        if (!isSkewCoreMaster(design, timing, mid) || !timing.isMasterBuffer(mid) ||
            (opts.respect_dont_use && design.isDontUseMaster(mid))) continue;
        const auto area = design.masterSize(mid).area();
        if (area > 0) min_buffer_area = std::min(min_buffer_area, double(area));
      }
    }
  }

  std::unordered_map<ieco::PinId, float> committed_offsets;
  std::unordered_map<ieco::PinId, double> cumulative_push_s;
  std::vector<std::pair<ieco::PinId, float>> initial_hold;
  std::vector<ieco::InstId> committed_clock_buffers;
  std::unordered_set<ieco::PinId> blacklisted_pins;
  uint32_t consecutive_skip_rounds = 0;
  uint32_t consecutive_wns_flat_rounds = 0;
  uint32_t adaptive_batch_cap = 0;

  auto queryRawReg2RegSetupWns = [&](const ieco::DesignView& d,
                                     const ieco::TimingView& t) -> double {
    const auto gm = t.groupMetrics();
    if (gm.valid) {
      return std::isfinite(gm.reg2reg.raw_setup_wns)
                 ? static_cast<double>(gm.reg2reg.raw_setup_wns)
                 : std::numeric_limits<double>::infinity();
    }
    double worst = std::numeric_limits<double>::infinity();
    for (ieco::PinId ep : t.allEndpointPins()) {
      if (!d.isPinAlive(ep) || d.pinIsIoPort(ep)) continue;
      const ieco::InstId inst = d.pinInst(ep);
      if (inst == ieco::kInvalidId || !d.isInstAlive(inst)) continue;
      if (t.isMasterClockGating(d.instMaster(inst))) continue;
      if (!d.isInstSequential(inst)) continue;
      const float slk = t.endpointWorstSlack(ep, ieco::CornerMode::kLate);
      if (std::isfinite(slk)) worst = std::min(worst, static_cast<double>(slk));
    }
    return worst;
  };
  // Initialize reg2reg high-water floor BEFORE launch upsize and clock bypass so neither
  // pre-pass can spend positive reg2reg slack before protection begins.
  double r2r_high_water_s = queryRawReg2RegSetupWns(design, timing);

  auto isLeafSequential = [&](ieco::InstId inst) {
    if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || !design.isInstSequential(inst)) {
      return false;
    }
    const ieco::MasterId mid = design.instMaster(inst);
    return !timing.isMasterClockGating(mid) && isMovableCore(design, timing, inst, mid);
  };

  // Launch-side clock acceleration: upsize slow clock drivers feeding
  // setup-critical launch FFs (pulling launch clock earlier with zero added clock stages)
  // when outgoing hold headroom is safe and no critical capture FF shares the same branch.
  if (use_physical && before_m.setup_wns < -1e-12f) {
    const double placeable_l = analysis::computePlaceableAreaDbu2(design);
    const double movable_l = analysis::computeMovableStdCellAreaDbu2(design);
    const double cur_util_l = (placeable_l > 0.0) ? (movable_l / placeable_l) : 1.0;
    double rem_area_l = std::max(0.0, opts.max_utilization * placeable_l - movable_l);
    if (rem_area_l > 0.0) {
      auto sortedTerms = [&](ieco::MasterId mid) -> std::vector<std::string> {
        std::vector<std::string> ts;
        for (const auto& t : design.masterTermNames(mid)) ts.emplace_back(t);
        std::sort(ts.begin(), ts.end());
        return ts;
      };
      struct ClkDrvMaster {
        ieco::MasterId mid = ieco::kInvalidId;
        float r_drv = 0.0f;
        double area_dbu2 = 0.0;
      };
      std::map<std::pair<bool, std::vector<std::string>>, std::vector<ClkDrvMaster>> families;
      for (ieco::MasterId mid = 0; mid < design.numMasters(); ++mid) {
        if (!isSkewCoreMaster(design, timing, mid)) continue;
        if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
        const bool is_buf = timing.isMasterBuffer(mid);
        const bool is_inv = !is_buf && timing.isMasterInverter(mid);
        if (!is_buf && !is_inv) continue;
        const auto sz = design.masterSize(mid);
        if (sz.w <= 0 || sz.h <= 0) continue;
        const float r = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
        if (!std::isfinite(r) || r <= 0.0f) continue;
        families[{is_inv, sortedTerms(mid)}].push_back({mid, r, static_cast<double>(sz.area())});
      }
      for (auto& [_, vec] : families) {
        std::sort(vec.begin(), vec.end(), [](const ClkDrvMaster& a, const ClkDrvMaster& b) {
          if (std::abs(a.r_drv - b.r_drv) > 1e-3f) return a.r_drv > b.r_drv;
          return a.area_dbu2 < b.area_dbu2;
        });
      }

      const auto crit_ends = timing.findPathEnds(ieco::CornerMode::kLate, 128);
      std::unordered_set<ieco::InstId> crit_cap_insts;
      std::unordered_set<ieco::InstId> launch_drv_cands;
      std::vector<ieco::InstId> crit_launch_ffs;
      std::unordered_set<ieco::InstId> seen_launch_ffs;
      const float crit_band = before_m.setup_wns + 120e-12f;
      for (const auto& pe : crit_ends) {
        if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s) || pe.slack_s >= 0.0f) continue;
        const ieco::InstId ci = design.pinInst(pe.endpoint_pin);
        if (ci != ieco::kInvalidId && pe.slack_s <= crit_band) crit_cap_insts.insert(ci);
        if (pe.slack_s > crit_band) continue;
        const ieco::InstId li = design.pinInst(pe.path_pins.front());
        if (!isLeafSequential(li)) continue;
        if (seen_launch_ffs.insert(li).second) crit_launch_ffs.push_back(li);
        ieco::PinId cur_p = findClockPinOfInst(design, timing, li);
        // Walk up to 10 levels toward the clock root (not just 2 hops) so deep launch trunks
        // can accelerate every exclusive launch buffer/inverter stage.
        for (int hop = 0; hop < 10 && cur_p != ieco::kInvalidId && design.isPinAlive(cur_p); ++hop) {
          const ieco::NetId cn = design.pinNet(cur_p);
          if (cn == ieco::kInvalidId || !design.isNetAlive(cn) || design.isDontTouchNet(cn)) break;
          const ieco::PinId drv = design.netDriverPin(cn);
          if (drv == ieco::kInvalidId || design.pinIsIoPort(drv)) break;
          const ieco::InstId di = design.pinInst(drv);
          if (di == ieco::kInvalidId || !design.isInstAlive(di)) break;
          const ieco::MasterId dmid = design.instMaster(di);
          if (!isMovableCore(design, timing, di, dmid)) break;
          if (timing.isMasterBuffer(dmid) || timing.isMasterInverter(dmid)) {
            launch_drv_cands.insert(di);
          } else {
            break;
          }
          ieco::PinId next_in = ieco::kInvalidId;
          for (ieco::PinId ip : design.instPins(di)) {
            if (design.isPinAlive(ip) && design.pinDir(ip) == ieco::PinDir::kInput) {
              next_in = ip;
              break;
            }
          }
          cur_p = next_in;
        }
      }

      // Filter candidates via full downstream BFS: never accelerate a trunk that also feeds a
      // critical capture FF or a launch FF without outgoing hold headroom.
      std::vector<ieco::InstId> sorted_launch_drv_cands(
          launch_drv_cands.begin(), launch_drv_cands.end());
      std::sort(sorted_launch_drv_cands.begin(), sorted_launch_drv_cands.end());
      std::vector<std::pair<ieco::InstId, ieco::MasterId>> upsize_plan;
      for (ieco::InstId di : sorted_launch_drv_cands) {
        const ieco::MasterId cur_m_id = design.instMaster(di);
        const float cur_r = timing.masterDriveResistance(cur_m_id, ieco::CornerMode::kLate);
        const double cur_a = static_cast<double>(design.masterSize(cur_m_id).area());
        auto fit = families.find({timing.isMasterInverter(cur_m_id), sortedTerms(cur_m_id)});
        if (fit == families.end()) continue;
        ieco::MasterId best_m = ieco::kInvalidId;
        double best_da = 0.0;
        for (const auto& cm : fit->second) {
          if (cm.r_drv > cur_r * 0.80f) continue;  // require >= 20% drive strength gain
          const double da = cm.area_dbu2 - cur_a;
          if (da > rem_area_l) continue;
          best_m = cm.mid;
          best_da = da;
          if (cm.r_drv <= cur_r * 0.50f) break;
        }
        if (best_m == ieco::kInvalidId) continue;
        bool safe_drv = true;
        std::vector<ieco::InstId> q_insts{di};
        std::unordered_set<ieco::InstId> seen_q{di};
        size_t visited_ffs = 0;
        while (!q_insts.empty() && safe_drv) {
          const ieco::InstId cur_i = q_insts.back();
          q_insts.pop_back();
          for (ieco::PinId op : design.instPins(cur_i)) {
            if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
            const ieco::NetId on = design.pinNet(op);
            if (on == ieco::kInvalidId || !design.isNetAlive(on)) continue;
            for (ieco::PinId lp : design.netPins(on)) {
              if (!design.isPinAlive(lp) || lp == op || design.pinIsIoPort(lp)) continue;
              const ieco::InstId li = design.pinInst(lp);
              if (li == ieco::kInvalidId || !design.isInstAlive(li)) continue;
              if (crit_cap_insts.count(li)) { safe_drv = false; break; }
              const ieco::MasterId lmid = design.instMaster(li);
              if (!isMovableCore(design, timing, li, lmid)) {
                safe_drv = false;
                break;
              }
              if (timing.isMasterClockGating(lmid) || timing.isMasterBuffer(lmid) ||
                  timing.isMasterInverter(lmid)) {
                if (seen_q.insert(li).second) q_insts.push_back(li);
                continue;
              }
              if (design.isInstSequential(li)) {
                ++visited_ffs;
                for (ieco::PinId fp : design.instPins(li)) {
                  if (fp == lp || !design.isPinAlive(fp) || design.pinNet(fp) == ieco::kInvalidId) continue;
                  if (design.pinDir(fp) == ieco::PinDir::kOutput) {
                    const float es = timing.pinWorstSlack(fp, ieco::CornerMode::kEarly);
                    if (std::isfinite(es) && static_cast<double>(es) < hold_guard + 25e-12) {
                      safe_drv = false;
                      break;
                    }
                  }
                }
              } else {
                // Unknown clock logic (e.g. a MUX) may hide protected endpoints.
                safe_drv = false;
                break;
              }
              if (!safe_drv) break;
            }
            if (!safe_drv) break;
          }
          if (visited_ffs > 256u) {
            safe_drv = false;
            break;
          }
        }
        if (!safe_drv) continue;
        upsize_plan.emplace_back(di, best_m);
        rem_area_l -= std::max(0.0, best_da);
      }

      if (!upsize_plan.empty()) {
        ieco::EcoTransaction ltx(design);
        opts.abacus->beginTx();
        std::vector<ieco::NetId> touched_nets;
        std::vector<ieco::InstId> moved_insts;
        uint32_t upsized_cnt = 0;
        for (const auto& [di, new_mid] : upsize_plan) {
          const int new_w = design.masterSize(new_mid).w;
          ieco::EcoTransaction item_ltx(design);
          opts.abacus->beginTx();
          if (design.replaceMaster(di, new_mid) && opts.abacus->resizeCell(di, new_w)) {
            opts.abacus->commitTx();
            item_ltx.commit();
            ++upsized_cnt;
            for (ieco::PinId p : design.instPins(di)) {
              const ieco::NetId pn = design.pinNet(p);
              if (pn != ieco::kInvalidId && design.isNetAlive(pn)) touched_nets.push_back(pn);
            }
          } else {
            opts.abacus->rollbackTx();
            item_ltx.rollback();
          }
        }
        bool legal_ok = (upsized_cnt > 0) && opts.abacus->verifyTouchedSubrows();
        if (legal_ok) {
          opts.abacus->applyPendingToDb(&moved_insts);
          for (ieco::InstId mi : moved_insts) {
            if (!design.isInstAlive(mi)) continue;
            for (ieco::PinId p : design.instPins(mi)) {
              const ieco::NetId dn = design.pinNet(p);
              if (dn != ieco::kInvalidId && design.isNetAlive(dn)) touched_nets.push_back(dn);
            }
          }
          std::sort(touched_nets.begin(), touched_nets.end());
          touched_nets.erase(std::unique(touched_nets.begin(), touched_nets.end()), touched_nets.end());
          const bool has_routing = session.routing().isAttached();
          const double ovf_before_l = has_routing ? session.routing().totalOverflow() : 0.0;
          ieco::RouteSnapshot rsnap_l;
          std::vector<ieco::NetId> gr_touched_l;
          if (has_routing) {
            rsnap_l = session.routing().snapshotRoutes(touched_nets);
            for (ieco::NetId nid : touched_nets) {
              if (design.isNetAlive(nid)) session.routing().markDirtyNet(nid);
            }
            session.routing().updateDirtyNets(0, &gr_touched_l);
          }
          auto refreshLaunchRc = [&](const std::vector<ieco::NetId>& extra_nets) {
            std::vector<ieco::NetId> all_nets = touched_nets;
            all_nets.insert(all_nets.end(), extra_nets.begin(), extra_nets.end());
            if (has_routing && opts.parasitics) {
              opts.parasitics->refreshGlobalRouteNetsRc(all_nets, /*include_clocks=*/true);
              return;
            }
            std::sort(all_nets.begin(), all_nets.end());
            all_nets.erase(std::unique(all_nets.begin(), all_nets.end()), all_nets.end());
            for (ieco::NetId nid : all_nets) {
              if (!design.isNetAlive(nid)) continue;
              if (has_routing) {
                session.routing().extractNetRcToTiming(nid);
                timing.markDirtyNet(nid);
              } else if (opts.parasitics) {
                opts.parasitics->estimateNetPlacementRc(nid, true);
              }
            }
          };
          refreshLaunchRc(gr_touched_l);
          timing.setPropagatedClock(true);
          timing.updateIncremental();
          const auto lm_after = timing.globalMetrics();
          const double ovf_after_l = has_routing ? session.routing().totalOverflow() : 0.0;
          const double lwns_gain = static_cast<double>(lm_after.setup_wns) - before_m.setup_wns;
          const double ltns_gain = static_cast<double>(lm_after.setup_tns) - before_m.setup_tns;
          const bool l_setup_ok =
              (lwns_gain > 0.5e-12 && ltns_gain >= -std::max(5e-12, 0.25 * lwns_gain)) ||
              (lwns_gain >= -0.5e-12 && ltns_gain > 5e-12);
          const bool l_hold_ok = lm_after.hold_wns >= std::min(before_m.hold_wns, 0.0f) - 2e-12f;
          const bool l_drv_ok = lm_after.slew_violations <= before_m.slew_violations &&
                                lm_after.cap_violations <= before_m.cap_violations;
          const bool l_ovf_ok = ovf_after_l <= std::max(ovf_before_l + 10.0, ovf_before_l * 1.25);
          const double l_r2r_after = queryRawReg2RegSetupWns(design, timing);
          const bool l_r2r_ok = !std::isfinite(r2r_high_water_s) ||
                                (std::isfinite(l_r2r_after) && l_r2r_after >= r2r_high_water_s - 2e-12);
          if (l_setup_ok && l_hold_ok && l_drv_ok && l_ovf_ok && l_r2r_ok) {
            if (has_routing) session.routing().releaseSnapshot(rsnap_l);
            opts.abacus->commitTx();
            ltx.commit();
            if (std::isfinite(l_r2r_after)) {
              r2r_high_water_s = std::isfinite(r2r_high_water_s)
                                     ? std::max(r2r_high_water_s, l_r2r_after)
                                     : l_r2r_after;
            }
            std::clog << "[iECO-USKEW-LAUNCH] ACCEPTED: upsized=" << upsized_cnt
                      << " wns=" << before_m.setup_wns * 1e12f << "->" << lm_after.setup_wns * 1e12f
                      << "ps tns_gain_ns=" << ltns_gain * 1e9
                      << " hold=" << lm_after.hold_wns * 1e12f << "ps\n";
          } else {
            opts.abacus->rollbackTx();
            ltx.rollback();
            std::vector<ieco::NetId> gr_restored_l;
            if (has_routing) {
              session.routing().restoreRoutes(rsnap_l, &gr_restored_l);
              session.routing().releaseSnapshot(rsnap_l);
            }
            refreshLaunchRc(gr_restored_l);
            timing.setPropagatedClock(true);
            timing.updateIncremental();
          }
        } else {
          opts.abacus->rollbackTx();
          ltx.rollback();
        }
      }

      // Zero-area Launch Clock-Buffer Bypass / Re-Parenting:
      // Reconnect critical launch FF CK pins directly to an earlier same-polarity clock net
      // (bypassing 1 non-inverting BUF or 2 inverting INV stages) for instant -45..-100ps
      // launch pull with ZERO extra cell area, strictly verified in dual-corner OpenSTA + GR.
      {
        const auto bm_before = timing.globalMetrics();
        if (bm_before.setup_wns < 0.0f && !crit_launch_ffs.empty()) {
          struct BypassCand {
            ieco::PinId ck_pin = ieco::kInvalidId;
            ieco::NetId old_net = ieco::kInvalidId;
            ieco::NetId new_net = ieco::kInvalidId;
            double est_pull_s = 0.0;
          };
          std::vector<BypassCand> bypass_cands;
          const auto findSingleInPin = [&](ieco::InstId inst) -> ieco::PinId {
            for (ieco::PinId ip : design.instPins(inst)) {
              if (design.isPinAlive(ip) && design.pinDir(ip) == ieco::PinDir::kInput) return ip;
            }
            return ieco::kInvalidId;
          };
          const auto netHasCapHeadroom = [&](ieco::NetId nid, ieco::PinId adding_pin) -> bool {
            const ieco::PinId ndrv = design.netDriverPin(nid);
            if (ndrv == ieco::kInvalidId || !design.isPinAlive(ndrv) || design.pinIsIoPort(ndrv)) {
              return false;
            }
            const ieco::InstId ni = design.pinInst(ndrv);
            if (ni == ieco::kInvalidId || !design.isInstAlive(ni)) return false;
            const ieco::MasterId nmid = design.instMaster(ni);
            if (!isMovableCore(design, timing, ni, nmid)) return false;
            if (!timing.isMasterBuffer(nmid) && !timing.isMasterInverter(nmid)) return false;
            const float max_c = timing.masterMaxCap(nmid);
            if (!std::isfinite(max_c) || max_c <= 0.0f) return false;
            const auto drv_loc = design.pinLocation(ndrv);
            const auto pin_loc = design.pinLocation(adding_pin);
            const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
            const double dist_um =
                (std::abs(double(drv_loc.x) - double(pin_loc.x)) +
                 std::abs(double(drv_loc.y) - double(pin_loc.y))) / dbu;
            // Only bypass to a physically nearby ancestor so wire RC never cancels gate pull.
            if (dist_um > 120.0) return false;
            size_t fo = 0;
            for (ieco::PinId p : design.netPins(nid)) {
              if (design.isPinAlive(p) && p != ndrv) ++fo;
            }
            return fo < 24u;
          };

          for (ieco::InstId li : crit_launch_ffs) {
            if (crit_cap_insts.count(li) || design.isInstDontTouch(li)) continue;
            const ieco::PinId ck = findClockPinOfInst(design, timing, li);
            if (ck == ieco::kInvalidId || !design.isPinAlive(ck)) continue;
            const ieco::NetId cnet = design.pinNet(ck);
            if (cnet == ieco::kInvalidId || !design.isNetAlive(cnet) || design.isDontTouchNet(cnet)) continue;
            // Verify outgoing hold headroom AND incoming setup headroom before pulling launch earlier.
            double min_out_hold = std::numeric_limits<double>::infinity();
            double min_in_setup = std::numeric_limits<double>::infinity();
            for (ieco::PinId fp : design.instPins(li)) {
              if (fp == ck || !design.isPinAlive(fp) || design.pinNet(fp) == ieco::kInvalidId) continue;
              if (design.pinDir(fp) == ieco::PinDir::kOutput) {
                const float es = timing.pinWorstSlack(fp, ieco::CornerMode::kEarly);
                if (std::isfinite(es)) min_out_hold = std::min(min_out_hold, static_cast<double>(es));
              } else if (design.pinDir(fp) == ieco::PinDir::kInput) {
                const float ls = timing.pinWorstSlack(fp, ieco::CornerMode::kLate);
                if (std::isfinite(ls)) min_in_setup = std::min(min_in_setup, static_cast<double>(ls));
              }
            }
            const double req_headroom = std::max(55e-12, 1.1 * static_cast<double>(scale.d_fo4));
            if (min_out_hold < hold_guard + req_headroom) continue;
            if (min_in_setup < static_cast<double>(bm_before.setup_wns) + req_headroom) continue;

            const ieco::PinId drv1 = design.netDriverPin(cnet);
            if (drv1 == ieco::kInvalidId || !design.isPinAlive(drv1) || design.pinIsIoPort(drv1)) continue;
            const ieco::InstId d1 = design.pinInst(drv1);
            if (d1 == ieco::kInvalidId || !design.isInstAlive(d1)) continue;
            const ieco::MasterId m1 = design.instMaster(d1);
            if (!isMovableCore(design, timing, d1, m1) || timing.isMasterClockGating(m1)) continue;
            ieco::NetId target_net = ieco::kInvalidId;
            if (timing.isMasterBuffer(m1)) {
              const ieco::PinId in1 = findSingleInPin(d1);
              if (in1 != ieco::kInvalidId) target_net = design.pinNet(in1);
            } else if (timing.isMasterInverter(m1)) {
              const ieco::PinId in1 = findSingleInPin(d1);
              const ieco::NetId n1 = (in1 != ieco::kInvalidId) ? design.pinNet(in1) : ieco::kInvalidId;
              const ieco::PinId drv2 =
                  (n1 != ieco::kInvalidId && design.isNetAlive(n1)) ? design.netDriverPin(n1) : ieco::kInvalidId;
              if (drv2 != ieco::kInvalidId && design.isPinAlive(drv2) && !design.pinIsIoPort(drv2)) {
                const ieco::InstId d2 = design.pinInst(drv2);
                if (d2 != ieco::kInvalidId && design.isInstAlive(d2) &&
                    isMovableCore(design, timing, d2, design.instMaster(d2)) &&
                    timing.isMasterInverter(design.instMaster(d2))) {
                  const ieco::PinId in2 = findSingleInPin(d2);
                  if (in2 != ieco::kInvalidId) target_net = design.pinNet(in2);
                }
              }
            }
            if (target_net == ieco::kInvalidId || target_net == cnet ||
                !design.isNetAlive(target_net) || design.isDontTouchNet(target_net)) {
              continue;
            }
            if (!netHasCapHeadroom(target_net, ck)) continue;
            const ieco::PinId tdrv = design.netDriverPin(target_net);
            const float ck_arr = timing.pinArrival(ck, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const float up_arr = timing.pinArrival(tdrv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            if (!std::isfinite(ck_arr) || !std::isfinite(up_arr)) continue;
            const double pull_s = static_cast<double>(ck_arr - up_arr);
            if (pull_s < 20e-12) continue;
            if (min_out_hold < hold_guard + alpha_hold * pull_s) continue;
            if (min_in_setup - pull_s < static_cast<double>(bm_before.setup_wns) + 15e-12) continue;
            bypass_cands.push_back({ck, cnet, target_net, pull_s});
          }

          if (!bypass_cands.empty()) {
            std::sort(bypass_cands.begin(), bypass_cands.end(),
                      [](const BypassCand& a, const BypassCand& b) { return a.est_pull_s > b.est_pull_s; });
            if (bypass_cands.size() > 16u) bypass_cands.resize(16u);
            ieco::EcoTransaction btx(design);
            std::vector<ieco::NetId> btouched;
            uint32_t bypassed = 0;
            for (const auto& bc : bypass_cands) {
              btx.preserveNetPinOrder(bc.old_net);
              btx.preserveNetPinOrder(bc.new_net);
              if (design.disconnectPin(bc.ck_pin) && design.connectPin(bc.ck_pin, bc.new_net)) {
                ++bypassed;
                btouched.push_back(bc.old_net);
                btouched.push_back(bc.new_net);
              }
            }
            if (bypassed > 0) {
              std::sort(btouched.begin(), btouched.end());
              btouched.erase(std::unique(btouched.begin(), btouched.end()), btouched.end());
              const bool has_routing = session.routing().isAttached();
              const double ovf_b0 = has_routing ? session.routing().totalOverflow() : 0.0;
              ieco::RouteSnapshot bsnap;
              std::vector<ieco::NetId> gr_touched_b;
              if (has_routing) {
                bsnap = session.routing().snapshotRoutes(btouched);
                for (ieco::NetId nid : btouched) {
                  if (design.isNetAlive(nid)) session.routing().markDirtyNet(nid);
                }
                session.routing().updateDirtyNets(0, &gr_touched_b);
              }
              auto refreshBypassRc = [&](const std::vector<ieco::NetId>& extra_nets) {
                std::vector<ieco::NetId> all_nets = btouched;
                all_nets.insert(all_nets.end(), extra_nets.begin(), extra_nets.end());
                if (has_routing && opts.parasitics) {
                  opts.parasitics->refreshGlobalRouteNetsRc(all_nets, /*include_clocks=*/true);
                  return;
                }
                std::sort(all_nets.begin(), all_nets.end());
                all_nets.erase(std::unique(all_nets.begin(), all_nets.end()), all_nets.end());
                for (ieco::NetId nid : all_nets) {
                  if (!design.isNetAlive(nid)) continue;
                  if (has_routing) {
                    session.routing().extractNetRcToTiming(nid);
                    timing.markDirtyNet(nid);
                  } else if (opts.parasitics) {
                    opts.parasitics->estimateNetPlacementRc(nid, true);
                  }
                }
              };
              refreshBypassRc(gr_touched_b);
              timing.setPropagatedClock(true);
              timing.updateIncremental();
              const auto bm_after = timing.globalMetrics();
              const double ovf_b1 = has_routing ? session.routing().totalOverflow() : 0.0;
              const double bwns_gain = static_cast<double>(bm_after.setup_wns) - bm_before.setup_wns;
              const double btns_gain = static_cast<double>(bm_after.setup_tns) - bm_before.setup_tns;
              const bool b_setup_ok =
                  (bwns_gain > 1.0e-12 && btns_gain >= -std::max(5e-12, 0.25 * bwns_gain)) ||
                  (bwns_gain >= -0.5e-12 && btns_gain > 10e-12);
              const bool b_hold_ok = bm_after.hold_wns >= std::min(bm_before.hold_wns, 0.0f) - 2e-12f;
              const bool b_drv_ok = bm_after.slew_violations <= bm_before.slew_violations &&
                                    bm_after.cap_violations <= bm_before.cap_violations;
              const bool b_ovf_ok = ovf_b1 <= std::max(ovf_b0 + 10.0, ovf_b0 * 1.25);
              const double b_r2r_after = queryRawReg2RegSetupWns(design, timing);
              const bool b_r2r_ok = !std::isfinite(r2r_high_water_s) ||
                                    (std::isfinite(b_r2r_after) && b_r2r_after >= r2r_high_water_s - 2e-12);
              if (b_setup_ok && b_hold_ok && b_drv_ok && b_ovf_ok && b_r2r_ok) {
                if (has_routing) session.routing().releaseSnapshot(bsnap);
                btx.commit();
                if (std::isfinite(b_r2r_after)) {
                  r2r_high_water_s = std::isfinite(r2r_high_water_s)
                                         ? std::max(r2r_high_water_s, b_r2r_after)
                                         : b_r2r_after;
                }
                std::clog << "[iECO-USKEW-BYPASS] ACCEPTED: reconnected=" << bypassed
                          << " wns=" << bm_before.setup_wns * 1e12f << "->" << bm_after.setup_wns * 1e12f
                          << "ps tns_gain_ns=" << btns_gain * 1e9
                          << " hold=" << bm_after.hold_wns * 1e12f << "ps\n";
              } else {
                btx.rollback();
                std::vector<ieco::NetId> gr_restored_b;
                if (has_routing) {
                  session.routing().restoreRoutes(bsnap, &gr_restored_b);
                  session.routing().releaseSnapshot(bsnap);
                }
                refreshBypassRc(gr_restored_b);
                timing.setPropagatedClock(true);
                timing.updateIncremental();
              }
            } else {
              btx.rollback();
            }
          }
        }
      }
    }
  }

  // Build sorted candidate list of legal core buffers for concrete in-transaction hold repair.
  struct HoldBufMaster {
    ieco::MasterId mid = ieco::kInvalidId;
    int32_t width_dbu = 0;
    double area_dbu2 = 0.0;
    double early_delay_s = 0.0;
  };
  std::vector<HoldBufMaster> hold_buf_masters;
  if (use_physical) {
    const float hload = std::max(scale.c_buf_typ * 4.0f, 8e-15f);
    const float hslew = std::max(scale.slew_typ, 20e-12f);
    for (ieco::MasterId mid = 0; mid < design.numMasters(); ++mid) {
      if (!isSkewCoreMaster(design, timing, mid) || !timing.isMasterBuffer(mid)) continue;
      if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
      const auto sz = design.masterSize(mid);
      if (sz.w <= 0 || sz.h <= 0) continue;
      std::string in_t, out_t;
      for (const auto& t : design.masterTermNames(mid)) {
        if (!timing.masterOutputFunction(mid, t).empty()) out_t = t;
      }
      if (out_t.empty()) continue;
      for (const auto& t : design.masterTermNames(mid)) {
        if (t == out_t) continue;
        if (timing.predictCellArc(mid, t, out_t, hload, hslew).valid) { in_t = t; break; }
      }
      if (in_t.empty()) continue;
      const auto er = timing.predictCellArc(mid, in_t, out_t, hload, hslew,
                                            ieco::CornerMode::kEarly, ieco::RiseFall::kRise);
      const auto ef = timing.predictCellArc(mid, in_t, out_t, hload, hslew,
                                            ieco::CornerMode::kEarly, ieco::RiseFall::kFall);
      const auto lr = timing.predictCellArc(mid, in_t, out_t, hload, hslew,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto lf = timing.predictCellArc(mid, in_t, out_t, hload, hslew,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      double de = 0.0;
      if (er.valid && ef.valid) de = std::min(double(er.delay_s), double(ef.delay_s));
      else if (lr.valid && lf.valid) de = 0.65 * std::min(double(lr.delay_s), double(lf.delay_s));
      if (!std::isfinite(de) || de < 10e-12) continue;
      hold_buf_masters.push_back({mid, sz.w, static_cast<double>(sz.area()), de});
    }
    std::sort(hold_buf_masters.begin(), hold_buf_masters.end(),
              [](const HoldBufMaster& a, const HoldBufMaster& b) {
                if (a.area_dbu2 != b.area_dbu2) return a.area_dbu2 < b.area_dbu2;
                return a.early_delay_s > b.early_delay_s;
              });
  }

  for (uint32_t round = 0; round < eff_max_rounds; ++round) {
    const auto cur_m = timing.globalMetrics();
    if (cur_m.setup_wns >= 0.0f) break;

    const auto late_ends = timing.findPathEnds(ieco::CornerMode::kLate, opts.max_paths);
    const auto early_ends = timing.findPathEnds(ieco::CornerMode::kEarly, std::max<uint32_t>(opts.max_paths, 2000u));

    // Identify the active single clock domain of the worst critical path so multi-clock
    // designs NEVER optimize across CDC / independent clock roots!
    ieco::NetId target_clk_root = ieco::kInvalidId;
    for (const auto& pe : late_ends) {
      if (pe.path_pins.size() < 2) continue;
      const ieco::InstId cap_inst = design.pinInst(pe.endpoint_pin);
      if (cap_inst != ieco::kInvalidId && design.isInstAlive(cap_inst) &&
          (design.isInstSequential(cap_inst) ||
           timing.isMasterClockGating(design.instMaster(cap_inst)))) {
        const ieco::PinId ck = findClockPinOfInst(design, timing, cap_inst);
        const ieco::NetId root = traceClockRootNet(design, timing, ck);
        if (root != ieco::kInvalidId) {
          target_clk_root = root;
          break;
        }
      }
    }

    // Collect ALL setup-violating ICGs (`reg2icg` endpoints) whose downstream clock subtree
    // consists solely of movable leaf sequential FFs (no artificial fanout or depth cap).
    // Aliasing the ICG and all its gated downstream FFs to one coupled LP variable (`icg/CK`)
    // models `reg2icg`, `ext->gated_ff`, `gated_ff->ext`, and zero-skew internal paths exactly!
    std::unordered_map<ieco::InstId, std::vector<ieco::InstId>> eligible_icg_ffs;
    std::unordered_map<ieco::InstId, ieco::InstId> ff_to_owner_icg;
    if (use_physical) {
      std::unordered_set<ieco::InstId> seen_icgs;
      auto collectIcgDownstreamFfs = [&](ieco::InstId icg_inst,
                                         std::vector<ieco::InstId>& out_ffs) -> bool {
        out_ffs.clear();
        std::vector<ieco::NetId> work;
        for (ieco::PinId op : design.instPins(icg_inst)) {
          if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
          const ieco::NetId on = design.pinNet(op);
          if (on != ieco::kInvalidId && design.isNetAlive(on)) work.push_back(on);
        }
        if (work.empty()) return false;
        std::unordered_set<ieco::NetId> visited_nets;
        std::unordered_set<ieco::InstId> visited_ffs;
        while (!work.empty()) {
          const ieco::NetId nid = work.back();
          work.pop_back();
          if (!visited_nets.insert(nid).second) continue;
          const ieco::PinId drv = design.netDriverPin(nid);
          for (ieco::PinId lp : design.netPins(nid)) {
            if (!design.isPinAlive(lp) || lp == drv) continue;
            if (design.pinIsIoPort(lp)) return false;
            const ieco::InstId li = design.pinInst(lp);
            if (li == ieco::kInvalidId || !design.isInstAlive(li)) return false;
            const ieco::MasterId lmid = design.instMaster(li);
            if (!isMovableCore(design, timing, li, lmid) || timing.isMasterClockGating(lmid)) {
              return false;
            }
            if (design.isInstSequential(li)) {
              if (visited_ffs.insert(li).second) {
                out_ffs.push_back(li);
              }
            } else if (timing.isMasterBuffer(lmid) || timing.isMasterInverter(lmid)) {
              for (ieco::PinId op : design.instPins(li)) {
                if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
                const ieco::NetId on = design.pinNet(op);
                if (on != ieco::kInvalidId && design.isNetAlive(on)) work.push_back(on);
              }
            } else {
              return false;
            }
          }
        }
        return !out_ffs.empty();
      };
      for (const auto& pe : late_ends) {
        if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s) || pe.slack_s >= 0.0f) continue;
        const ieco::InstId cap_inst = design.pinInst(pe.endpoint_pin);
        if (cap_inst == ieco::kInvalidId || !design.isInstAlive(cap_inst) ||
            !isMovableCore(design, timing, cap_inst, design.instMaster(cap_inst)) ||
            !timing.isMasterClockGating(design.instMaster(cap_inst))) {
          continue;
        }
        if (!seen_icgs.insert(cap_inst).second) continue;
        const ieco::PinId icg_ck = findClockPinOfInst(design, timing, cap_inst);
        if (icg_ck == ieco::kInvalidId || !design.isPinAlive(icg_ck)) continue;
        const ieco::NetId up_net = design.pinNet(icg_ck);
        if (up_net == ieco::kInvalidId || !design.isNetAlive(up_net) || design.isDontTouchNet(up_net)) {
          continue;
        }
        if (target_clk_root != ieco::kInvalidId &&
            traceClockRootNet(design, timing, icg_ck) != target_clk_root) {
          continue;
        }
        std::vector<ieco::InstId> ffs;
        if (!collectIcgDownstreamFfs(cap_inst, ffs)) continue;
        bool overlap = false;
        for (ieco::InstId dff : ffs) {
          if (ff_to_owner_icg.count(dff)) { overlap = true; break; }
        }
        if (overlap) continue;
        for (ieco::InstId dff : ffs) ff_to_owner_icg[dff] = cap_inst;
        eligible_icg_ffs.emplace(cap_inst, std::move(ffs));
      }
    }

    // Map sequential clock pins in the target clock domain -> 1-based var indices.
    // FFs from other clock domains stay pinned at 0 (immovable CDC boundary constraints!).
    std::unordered_map<ieco::PinId, int> clk_to_var;
    std::vector<ieco::PinId> var_to_clk{ieco::kInvalidId};  // 0 = dummy source

    auto getVar = [&](ieco::PinId clk_pin) -> int {
      if (clk_pin == ieco::kInvalidId) return 0;
      if (target_clk_root != ieco::kInvalidId &&
          traceClockRootNet(design, timing, clk_pin) != target_clk_root) {
        return 0;  // Different clock domain: keep immovable!
      }
      auto it = clk_to_var.find(clk_pin);
      if (it != clk_to_var.end()) return it->second;
      const int idx = static_cast<int>(var_to_clk.size());
      clk_to_var[clk_pin] = idx;
      var_to_clk.push_back(clk_pin);
      return idx;
    };

    struct PathConstraint {
      int launch_var = 0;
      int capture_var = 0;
      double slack = 0.0;
      double cap_setup_slack = -std::numeric_limits<double>::infinity();
      double launch_setup_slack = -std::numeric_limits<double>::infinity();
      bool is_reg2reg = false;
    };
    std::vector<PathConstraint> setup_paths;
    std::vector<PathConstraint> hold_paths;
    std::unordered_map<ieco::PinId, double> endpoint_min_launch_setup;
    endpoint_min_launch_setup.reserve(early_ends.size());

    auto getClockVarForInst = [&](ieco::InstId inst) -> int {
      if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) {
        return 0;
      }
      // ICGs have a separate group variable and are not sequential leaves.
      const ieco::MasterId mid = design.instMaster(inst);
      if (!isMovableCore(design, timing, inst, mid)) return 0;
      if (timing.isMasterClockGating(mid)) {
        if (!eligible_icg_ffs.count(inst)) return 0;
        return getVar(findClockPinOfInst(design, timing, inst));
      }
      if (!design.isInstSequential(inst)) return 0;
      auto oit = ff_to_owner_icg.find(inst);
      if (oit != ff_to_owner_icg.end()) {
        return getVar(findClockPinOfInst(design, timing, oit->second));
      }
      return getVar(findClockPinOfInst(design, timing, inst));
    };

    for (const auto& pe : late_ends) {
      if (pe.path_pins.size() < 2) continue;
      const ieco::PinId lpin = pe.path_pins.front();
      const ieco::PinId cpin = pe.endpoint_pin;
      const ieco::InstId launch_inst = design.pinInst(lpin);
      const ieco::InstId cap_inst = design.pinInst(cpin);
      const int lv = getClockVarForInst(launch_inst);
      const int cv = getClockVarForInst(cap_inst);
      if (lv == 0 && cv == 0) continue;
      if (lv == cv) continue;  // Self-loop or same-ICG internal path cannot be skewed
      const bool is_r2r = !design.pinIsIoPort(lpin) && !design.pinIsIoPort(cpin) &&
                          isLeafSequential(launch_inst) && isLeafSequential(cap_inst);
      setup_paths.push_back({lv, cv, static_cast<double>(pe.slack_s),
                             -std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity(), is_r2r});
    }
    // Compute minimum late setup slack along a RepairHold-compatible 1..3-hop
    // upstream combinational cut for a setup-tight capture pin `ep_pin`. Mirrors
    // RepairHold's `tryFindSafeUpstreamCut` so Post-GR Useful-Skew ONLY borrows
    // launch-side hold debt that RepairHold Phase A can actually repay to >= 0ps
    // without triggering `ROLLBACK skew_hold` or setup damage!
    const double placeable_dbu2_pre = analysis::computePlaceableAreaDbu2(design);
    const double movable_dbu2_pre = analysis::computeMovableStdCellAreaDbu2(design);
    const double pre_round_util =
        (placeable_dbu2_pre > 0.0) ? (movable_dbu2_pre / placeable_dbu2_pre) : 1.0;
    auto findConcreteUpstreamCut = [&](ieco::PinId ep_pin, double util_est, float hold_cut_thresh,
                                       std::vector<ieco::PinId>* out_cut_pins) -> float {
      const uint32_t max_cut = (util_est >= 0.895) ? 1u : 3u;
      constexpr uint32_t kMaxUpstreamHops = 3u;
      constexpr float kMinCutLateS = 140e-12f;
      std::unordered_set<ieco::InstId> visited_g;
      uint32_t cut_cnt = 0;
      float min_cut_late = std::numeric_limits<float>::infinity();
      if (out_cut_pins) out_cut_pins->clear();
      auto siblingSafe = [&](ieco::NetId nid, ieco::PinId target_p) -> bool {
        const ieco::PinId drv = design.netDriverPin(nid);
        for (ieco::PinId sp : design.netPins(nid)) {
          if (!design.isPinAlive(sp)) continue;
          if (design.pinDir(sp) == ieco::PinDir::kInout) return false;
          if (sp == drv || sp == target_p) continue;
          const float ss = timing.pinWorstSlack(sp, ieco::CornerMode::kLate);
          if (std::isfinite(ss) && ss < 20e-12f) return false;
        }
        return true;
      };
      std::function<bool(ieco::PinId, uint32_t)> dfs = [&](ieco::PinId cur_load,
                                                           uint32_t depth) -> bool {
        if (depth > kMaxUpstreamHops || cut_cnt >= max_cut) return false;
        const ieco::NetId net = design.pinNet(cur_load);
        if (net == ieco::kInvalidId || !design.isNetAlive(net) || design.isClockNet(net) ||
            timing.isClockNet(net) || timing.isClockPin(cur_load) || design.isDontTouchNet(net)) {
          return false;
        }
        const ieco::PinId drv = design.netDriverPin(net);
        if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) {
          return false;
        }
        const auto npins = design.netPins(net);
        const size_t load_cnt = npins.size() > 0 ? (npins.size() - 1) : 0;
        if (load_cnt == 0 || load_cnt > 4u) return false;
        const ieco::InstId di = design.pinInst(drv);
        if (di == ieco::kInvalidId || !design.isInstAlive(di) || design.isInstSequential(di) ||
            !visited_g.insert(di).second) {
          return false;
        }
        const ieco::MasterId mid = design.instMaster(di);
        if (!isMovableCore(design, timing, di, mid) || timing.isMasterClockGating(mid)) return false;
        uint32_t out_cnt = 0;
        std::vector<ieco::PinId> viol_inputs;
        for (ieco::PinId ip : design.instPins(di)) {
          if (!design.isPinAlive(ip)) continue;
          if (design.pinDir(ip) == ieco::PinDir::kOutput) {
            ++out_cnt;
            continue;
          }
          if (design.pinDir(ip) != ieco::PinDir::kInput || timing.isClockPin(ip)) continue;
          const float ih = timing.pinWorstSlack(ip, ieco::CornerMode::kEarly);
          if (std::isfinite(ih) && ih < hold_cut_thresh) {
            viol_inputs.push_back(ip);
          }
        }
        if (out_cnt != 1u || viol_inputs.empty() || viol_inputs.size() > max_cut) return false;
        for (ieco::PinId in_p : viol_inputs) {
          const ieco::NetId in_net = design.pinNet(in_p);
          if (in_net == ieco::kInvalidId || !design.isNetAlive(in_net) ||
              design.isClockNet(in_net) || timing.isClockNet(in_net) || timing.isClockPin(in_p) ||
              design.isDontTouchNet(in_net)) {
            return false;
          }
          const float in_late = timing.pinWorstSlack(in_p, ieco::CornerMode::kLate);
          if (std::isfinite(in_late) && in_late >= kMinCutLateS && siblingSafe(in_net, in_p)) {
            ++cut_cnt;
            min_cut_late = std::min(min_cut_late, in_late);
            if (out_cut_pins) out_cut_pins->push_back(in_p);
            if (cut_cnt > max_cut) return false;
            continue;
          }
          if (depth < kMaxUpstreamHops) {
            if (!dfs(in_p, depth + 1u)) return false;
          } else {
            return false;
          }
        }
        return cut_cnt > 0 && cut_cnt <= max_cut;
      };
      if (!dfs(ep_pin, 1u) || !std::isfinite(min_cut_late)) {
        if (out_cut_pins) out_cut_pins->clear();
        return -std::numeric_limits<float>::infinity();
      }
      return min_cut_late;
    };
    auto computeUpstreamCutSetupSlack = [&](ieco::PinId ep_pin, double util_est,
                                            float hold_cut_thresh) -> float {
      return findConcreteUpstreamCut(ep_pin, util_est, hold_cut_thresh, nullptr);
    };

    std::unordered_map<ieco::PinId, double> cached_ep_cut_late;
    for (const auto& pe : early_ends) {
      if (pe.path_pins.size() < 2) continue;
      const ieco::PinId lpin = pe.path_pins.front();
      const ieco::PinId cpin = pe.endpoint_pin;
      const ieco::InstId launch_inst = design.pinInst(lpin);
      const ieco::InstId cap_inst = design.pinInst(cpin);
      const float cap_ls = timing.pinWorstSlack(cpin, ieco::CornerMode::kLate);
      double cut_ls = -std::numeric_limits<double>::infinity();
      if (static_cast<double>(pe.slack_s) < hold_guard + max_push) {
        auto cit = cached_ep_cut_late.find(cpin);
        if (cit == cached_ep_cut_late.end()) {
          const float cut_thresh =
              static_cast<float>(std::max(hold_guard, static_cast<double>(pe.slack_s) + 25e-12));
          const float raw_cut = computeUpstreamCutSetupSlack(cpin, pre_round_util, cut_thresh);
          cut_ls = std::isfinite(raw_cut) ? static_cast<double>(raw_cut)
                                          : -std::numeric_limits<double>::infinity();
          cached_ep_cut_late.emplace(cpin, cut_ls);
        } else {
          cut_ls = cit->second;
        }
        auto it_ep = endpoint_min_launch_setup.find(cpin);
        if (it_ep == endpoint_min_launch_setup.end()) {
          endpoint_min_launch_setup.emplace(cpin, cut_ls);
        } else {
          it_ep->second = std::min(it_ep->second, cut_ls);
        }
      }
      const int lv = getClockVarForInst(launch_inst);
      const int cv = getClockVarForInst(cap_inst);
      if (lv == 0 && cv == 0) continue;
      if (lv == cv) continue;
      hold_paths.push_back({lv, cv, static_cast<double>(pe.slack_s),
                            std::isfinite(cap_ls) ? static_cast<double>(cap_ls)
                                                  : -std::numeric_limits<double>::infinity(),
                            cut_ls});
    }

    const int num_vars = static_cast<int>(var_to_clk.size()) - 1;
    if (num_vars <= 0 || setup_paths.empty()) break;

    // Track pairwise-covered outgoing setup edges so multi-stage pipelined FFs (FF1->FF2->FF3,
    // e.g. wide pipelined datapaths) can time-borrow together instead of being
    // falsely clamped to ub=0 by their unary worst_out_late!
    const double uncovered_late_floor =
        (late_ends.size() >= opts.max_paths && !late_ends.empty() &&
         std::isfinite(late_ends.back().slack_s))
            ? static_cast<double>(late_ends.back().slack_s)
            : std::numeric_limits<double>::infinity();
    std::vector<double> best_movable_out_slack(static_cast<size_t>(num_vars + 1),
                                               std::numeric_limits<double>::infinity());
    std::vector<double> worst_immovable_out_slack(static_cast<size_t>(num_vars + 1),
                                                  std::numeric_limits<double>::infinity());
    std::vector<double> worst_ext_hold_slack(static_cast<size_t>(num_vars + 1),
                                             std::numeric_limits<double>::infinity());
    for (const auto& hp : hold_paths) {
      if (hp.capture_var > 0) {
        worst_ext_hold_slack[static_cast<size_t>(hp.capture_var)] =
            std::min(worst_ext_hold_slack[static_cast<size_t>(hp.capture_var)], hp.slack);
      }
    }
    const double uncovered_early_floor =
        (early_ends.size() >= std::max<uint32_t>(opts.max_paths, 2000u) && !early_ends.empty() &&
         std::isfinite(early_ends.back().slack_s))
            ? static_cast<double>(early_ends.back().slack_s)
            : std::numeric_limits<double>::infinity();
    for (const auto& sp : setup_paths) {
      if (sp.launch_var <= 0) continue;
      if (sp.capture_var > 0) {
        best_movable_out_slack[static_cast<size_t>(sp.launch_var)] =
            std::min(best_movable_out_slack[static_cast<size_t>(sp.launch_var)], sp.slack);
      } else {
        worst_immovable_out_slack[static_cast<size_t>(sp.launch_var)] =
            std::min(worst_immovable_out_slack[static_cast<size_t>(sp.launch_var)], sp.slack);
      }
    }

    // Direct per-FF hold AND outgoing-setup guards: for every sequential FF in clk_to_var,
    // read (a) its worst incoming hold slack across ALL data input pins (so pushing capture
    // FF `i` later NEVER induces a hidden hold violation), and (b) its worst outgoing late
    // slack across ALL Q/QN output pins (so pushing launch FF `i` later NEVER pushes any
    // off-top-N outgoing setup path below target_wns!).
    std::vector<double> max_safe_push(static_cast<size_t>(num_vars + 1), max_push);
    std::vector<uint32_t> remaining_stages(static_cast<size_t>(num_vars + 1), eff_max_stages_per_ff);
    std::vector<double> worst_out_late(static_cast<size_t>(num_vars + 1),
                                       std::numeric_limits<double>::infinity());
    std::vector<double> worst_in_late(static_cast<size_t>(num_vars + 1),
                                      std::numeric_limits<double>::infinity());
    // Account for obstacles and fixed cells using the same denominator as the final guard.
    const double placeable_dbu2 = analysis::computePlaceableAreaDbu2(design);
    const double movable_dbu2 = analysis::computeMovableStdCellAreaDbu2(design);
    const double core_util = movable_dbu2 / placeable_dbu2;
    const double area_left = opts.max_utilization * placeable_dbu2 - movable_dbu2;
    const double min_pal_area = (use_physical && !palette.empty()) ? palette.front().area_dbu2 : 0.0;
    if (use_physical && (area_left <= 0.0 || area_left < min_pal_area)) {
      std::clog << "[iECO-USKEW] no area left at utilization " << core_util << '\n';
      break;
    }
    // Continuously taper repairable hold deficit with available placeable area headroom
    // (zero utilization step-cliffs at 0.88 / 0.93).
    const double area_headroom_ratio =
        std::clamp(area_left / std::max(1.0, 0.08 * placeable_dbu2), 0.0, 1.0);
    const float eff_hold_deficit_s =
        std::max(0.0f, opts.allow_repairable_hold_deficit_s) *
        static_cast<float>(0.15 + 0.85 * area_headroom_ratio);

    const double hold_floor = hold_guard - static_cast<double>(eff_hold_deficit_s);
    auto isAsyncResetTerm = [](std::string_view tn) -> bool {
      return tn == "RN" || tn == "SN" || tn == "R" || tn == "S" || tn == "CDN" || tn == "SDN" ||
             tn == "CD" || tn == "SD" || tn == "CLR" || tn == "PRE" || tn == "RST" || tn == "SET";
    };
    for (int i = 1; i <= num_vars; ++i) {
      const ieco::PinId ck = var_to_clk[static_cast<size_t>(i)];
      const ieco::InstId ff = design.pinInst(ck);
      if (ff == ieco::kInvalidId || !design.isInstAlive(ff) || design.isInstDontTouch(ff)) {
        max_safe_push[static_cast<size_t>(i)] = 0.0;
        continue;
      }
      // Track cumulative uskew_buf stages so critical endpoints can stack up to
      // opts.max_stages_per_ff (multi-stage clock delay chains) while
      // still bounding total stage depth and cumulative push.
      const ieco::NetId ck_net = design.pinNet(ck);
      if (ck_net == ieco::kInvalidId || !design.isNetAlive(ck_net) || design.isDontTouchNet(ck_net)) {
        max_safe_push[static_cast<size_t>(i)] = 0.0;
        remaining_stages[static_cast<size_t>(i)] = 0;
        continue;
      }
      const uint32_t existing_stages = countExistingUskewStages(design, timing, ck);
      if (existing_stages >= eff_max_stages_per_ff) {
        max_safe_push[static_cast<size_t>(i)] = 0.0;
        remaining_stages[static_cast<size_t>(i)] = 0;
        continue;
      }
      remaining_stages[static_cast<size_t>(i)] = eff_max_stages_per_ff - existing_stages;
      double safe_push_i = std::max(0.0, max_push - cumulative_push_s[ck]);
      double worst_out = std::numeric_limits<double>::infinity();
      double worst_in = std::numeric_limits<double>::infinity();
      auto inspectInstGuards = [&](ieco::InstId target_inst, ieco::PinId target_ck, bool is_icg_root) {
        const float ck_arr_early = std::min(
            timing.pinArrival(target_ck, ieco::CornerMode::kEarly, ieco::RiseFall::kRise),
            timing.pinArrival(target_ck, ieco::CornerMode::kEarly, ieco::RiseFall::kFall));
        for (ieco::PinId p : design.instPins(target_inst)) {
          if (p == target_ck || !design.isPinAlive(p) || design.pinNet(p) == ieco::kInvalidId) continue;
          if (design.pinDir(p) == ieco::PinDir::kInput) {
            const auto tn = design.pinTermName(p);
            if (isAsyncResetTerm(tn)) {
              const ieco::NetId rn = design.pinNet(p);
              const ieco::PinId rdrv = design.netDriverPin(rn);
              if (rdrv != ieco::kInvalidId && !design.pinIsIoPort(rdrv)) {
                const float r_early = std::min(
                    timing.pinArrival(p, ieco::CornerMode::kEarly, ieco::RiseFall::kRise),
                    timing.pinArrival(p, ieco::CornerMode::kEarly, ieco::RiseFall::kFall));
                if (std::isfinite(r_early) && std::isfinite(ck_arr_early)) {
                  const double rem_slack = static_cast<double>(r_early - ck_arr_early) - 60e-12;
                  const double rem_allowed =
                      std::max(0.0, rem_slack / std::max(0.55, alpha_hold) * 0.85);
                  safe_push_i = std::min(safe_push_i, rem_allowed);
                } else {
                  safe_push_i = 0.0;
                }
              }
              continue;
            }
            const float es = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
            const float ls = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
            if (std::isfinite(ls)) worst_in = std::min(worst_in, static_cast<double>(ls));
            if (std::isfinite(es)) {
              // For coupled ICG variables, ignore same-ICG self-loop hold slack (e.g. gated_ff -> icg/E
              // on serial_link, where pushing ICG/CK shifts both ends equally with 0ps skew change)
              // whenever the pairwise external hold paths + uncovered floor are cleaner than `es`.
              double eff_es = static_cast<double>(es);
              if (is_icg_root && eff_es < uncovered_early_floor) {
                eff_es = std::max(eff_es,
                                  std::min(worst_ext_hold_slack[static_cast<size_t>(i)],
                                           uncovered_early_floor));
              }
              const float repairable_slack_floor = std::max(60e-12f, 2.0f * scale.d_fo4);
              const bool pin_repairable = std::isfinite(ls) && ls >= repairable_slack_floor;
              double upstream_deficit = 0.0;
              if (!pin_repairable && !is_icg_root && eff_hold_deficit_s > 0.0f &&
                  eff_es < uncovered_early_floor) {
                auto lit = endpoint_min_launch_setup.find(p);
                if (lit != endpoint_min_launch_setup.end() && std::isfinite(lit->second) &&
                    lit->second >= 140e-12) {
                  // Launch-side upstream-isolation repairability: allow borrowing up to
                  // 0.45*(launch_setup - 80ps) (so launch keeps >2*deficit + 80ps setup margin!).
                  upstream_deficit = std::min(static_cast<double>(eff_hold_deficit_s),
                                              std::max(0.0, 0.45 * (lit->second - 80e-12)));
                }
              }
              const double strict_hfloor =
                  std::min(hold_guard,
                           std::max(static_cast<double>(opts.min_hold_guard_s), 15e-12));
              const double pin_hfloor =
                  pin_repairable
                      ? hold_floor
                      : ((upstream_deficit > 0.0) ? (hold_guard - upstream_deficit) : strict_hfloor);
              const double allowed =
                  std::max(0.0, (eff_es - pin_hfloor) / std::max(0.55, alpha_hold));
              safe_push_i = std::min(safe_push_i, allowed);
            }
          } else if (!is_icg_root && design.pinDir(p) == ieco::PinDir::kOutput) {
            const float ls = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
            if (std::isfinite(ls)) worst_out = std::min(worst_out, static_cast<double>(ls));
          }
        }
      };
      auto icg_it = eligible_icg_ffs.find(ff);
      if (icg_it != eligible_icg_ffs.end()) {
        inspectInstGuards(ff, ck, true);
        for (ieco::InstId dff : icg_it->second) {
          const ieco::PinId dck = findClockPinOfInst(design, timing, dff);
          if (dck != ieco::kInvalidId) inspectInstGuards(dff, dck, false);
        }
      } else {
        inspectInstGuards(ff, ck, false);
      }
      if (use_physical && safe_push_i < palette.front().delay_late_s) safe_push_i = 0.0;
      max_safe_push[static_cast<size_t>(i)] = safe_push_i;
      worst_out_late[static_cast<size_t>(i)] = worst_out;
      worst_in_late[static_cast<size_t>(i)] = worst_in;
    }

    // Determine per-variable physical movability (sub-quantum pruning): if a variable's combined
    // hold + unary-outgoing-setup headroom at cur_m.setup_wns is strictly below the smallest
    // physical palette buffer, it cannot move physically and must not wedge minimax LP!
    const double min_move_quantum =
        (use_physical && !palette.empty()) ? palette.front().delay_late_s : 1e-13;
    std::vector<bool> var_can_move(static_cast<size_t>(num_vars + 1), false);
    for (int i = 1; i <= num_vars; ++i) {
      double ub_at_cur = max_safe_push[static_cast<size_t>(i)];
      const double out_ls = worst_out_late[static_cast<size_t>(i)];
      if (std::isfinite(out_ls)) {
        const bool pairwise_covered =
            best_movable_out_slack[static_cast<size_t>(i)] <= out_ls + 15e-12;
        const double effective_unary_out =
            pairwise_covered
                ? std::min(worst_immovable_out_slack[static_cast<size_t>(i)], uncovered_late_floor)
                : out_ls;
        if (std::isfinite(effective_unary_out)) {
          ub_at_cur = std::min(
              ub_at_cur,
              std::max(0.0, (effective_unary_out - static_cast<double>(cur_m.setup_wns)) * 0.90));
        }
      }
      var_can_move[static_cast<size_t>(i)] = (ub_at_cur >= min_move_quantum);
      if (use_physical && !var_can_move[static_cast<size_t>(i)]) {
        max_safe_push[static_cast<size_t>(i)] = 0.0;
      }
    }

    // Binary search for the highest feasible setup WNS target in [cur_m.setup_wns, 0.0],
    // followed by Lexicographic Max-Min Peeling so tight bottleneck paths never wedge
    // unrelated failing endpoints (e.g. wide failing datapath register banks)!
    // Setup slack after push x: slack_new = slack_old + x[cap] - x[launch] >= target
    //   => x[launch] - x[cap] <= slack_old - target
    // Hold slack after push x:  hold_new  = hold_old + alpha_hold * (x[launch] - x[cap]) >= hold_floor
    //   => x[cap] - x[launch] <= (hold_old - hold_floor) / alpha_hold
    std::vector<double> peeled_edge_floor(setup_paths.size(),
                                          std::numeric_limits<double>::quiet_NaN());
    auto buildAndSolve = [&](double target_wns, bool relax_immovable,
                             std::vector<double>& sol) -> bool {
      std::vector<detail::SkewConstraint> edges;
      edges.reserve(setup_paths.size() + hold_paths.size() + static_cast<size_t>(num_vars));
      for (int i = 1; i <= num_vars; ++i) {
        double ub = max_safe_push[static_cast<size_t>(i)];
        const double out_ls = worst_out_late[static_cast<size_t>(i)];
        if (std::isfinite(out_ls)) {
          // If the FF's bottleneck outgoing setup path is explicitly represented pairwise in
          // setup_paths (capture_var > 0), let the pairwise LP constraint govern multi-stage
          // pipeline borrowing and only clamp unary ub against immovable/off-list paths!
          const double ref_wns = relax_immovable ? static_cast<double>(cur_m.setup_wns) : target_wns;
          const bool pairwise_covered =
              best_movable_out_slack[static_cast<size_t>(i)] <= out_ls + 15e-12;
          const double effective_unary_out =
              pairwise_covered
                  ? std::min(worst_immovable_out_slack[static_cast<size_t>(i)], uncovered_late_floor)
                  : out_ls;
          if (std::isfinite(effective_unary_out)) {
            ub = std::min(ub, std::max(0.0, (effective_unary_out - ref_wns) * 0.90));
          }
        }
        // x[i] - x[0] <= ub
        edges.push_back({0, i, ub});
      }
      for (size_t e = 0; e < setup_paths.size(); ++e) {
        const auto& sp = setup_paths[e];
        double path_target = target_wns;
        if (std::isfinite(peeled_edge_floor[e])) {
          path_target = peeled_edge_floor[e];
        } else {
          const bool immovable_cap =
              (sp.capture_var == 0) || !var_can_move[static_cast<size_t>(sp.capture_var)];
          if (relax_immovable && immovable_cap) {
            path_target = static_cast<double>(cur_m.setup_wns);
          }
        }
        // Protect raw reg2reg WNS high-water floor independently so chasing negative reg2icg
        // paths never erodes positive reg2reg slack.
        if (sp.is_reg2reg && std::isfinite(r2r_high_water_s)) {
          path_target = std::max(path_target, r2r_high_water_s);
        }
        // x[launch] - x[cap] <= sp.slack - path_target
        edges.push_back({sp.capture_var, sp.launch_var, sp.slack - path_target});
      }
      const double strict_edge_hfloor =
          std::min(hold_guard, std::max(static_cast<double>(opts.min_hold_guard_s), 15e-12));
      const double repair_edge_cap_floor = std::max(60e-12, 2.0 * static_cast<double>(scale.d_fo4));
      for (const auto& hp : hold_paths) {
        // alpha_hold * (x[cap] - x[launch]) <= hp.slack - edge_hfloor
        // Grant repairable hold-debt borrowing when either the capture D pin OR the fast
        // launch Q pin carries ample positive setup slack (>2*deficit + 80ps).
        double edge_hfloor = strict_edge_hfloor;
        if (eff_hold_deficit_s > 0.0f) {
          if (std::isfinite(hp.cap_setup_slack) && hp.cap_setup_slack >= repair_edge_cap_floor) {
            edge_hfloor = hold_floor;
          } else if (std::isfinite(hp.launch_setup_slack) && hp.launch_setup_slack >= 140e-12) {
            const double ldef = std::min(static_cast<double>(eff_hold_deficit_s),
                                         std::max(0.0, 0.45 * (hp.launch_setup_slack - 80e-12)));
            edge_hfloor = hold_guard - ldef;
          }
        }
        const double allowance = std::max(0.0, hp.slack - edge_hfloor);
        edges.push_back({hp.launch_var, hp.capture_var, allowance / std::max(0.55, alpha_hold)});
      }
      return detail::solveMinimumSkew(num_vars, edges, max_push, sol);
    };

    const double min_nonzero_req =
        (use_physical && !palette.empty()) ? (palette.front().delay_late_s * 0.30) : 1e-13;
    auto hasNonZeroMove = [&](const std::vector<double>& sol) -> bool {
      for (int i = 1; i <= num_vars && i < static_cast<int>(sol.size()); ++i) {
        if (sol[static_cast<size_t>(i)] >= min_nonzero_req) return true;
      }
      return false;
    };

    double lo = static_cast<double>(cur_m.setup_wns);
    double hi = 0.0;
    std::vector<double> best_x;
    bool using_relax = false;
    for (int iter = 0; iter < 18; ++iter) {
      const double mid = 0.5 * (lo + hi);
      std::vector<double> trial_x;
      if (buildAndSolve(mid, /*relax_immovable=*/false, trial_x)) {
        lo = mid;
        best_x = std::move(trial_x);
      } else {
        hi = mid;
      }
    }

    // Fallback: if a single unpushable worst path (IO/macro/hold-tight FF) pinned global WNS,
    // keep all immovable paths strictly non-regressing while optimizing all pushable endpoints!
    if (best_x.empty() || !hasNonZeroMove(best_x) || lo <= static_cast<double>(cur_m.setup_wns) + 1e-12) {
      double lo2 = static_cast<double>(cur_m.setup_wns);
      double hi2 = 0.0;
      std::vector<double> best_x2;
      for (int iter = 0; iter < 18; ++iter) {
        const double mid = 0.5 * (lo2 + hi2);
        std::vector<double> trial_x;
        if (buildAndSolve(mid, /*relax_immovable=*/true, trial_x)) {
          lo2 = mid;
          best_x2 = std::move(trial_x);
        } else {
          hi2 = mid;
        }
      }
      if (!best_x2.empty() && hasNonZeroMove(best_x2) && lo2 > static_cast<double>(cur_m.setup_wns) + 1e-12) {
        lo = lo2;
        best_x = std::move(best_x2);
        using_relax = true;
      }
    }

    // Lexicographic Max-Min Peeling (geometric band): freeze tight bottleneck edges at their
    // achieved slack >= lo so they cannot regress, then sweep remaining failing endpoints all
    // the way toward 0.0! Initialize best_x=0 if level-0 was pinned by a single immovable edge.
    if (use_physical && lo < -2e-12) {
      if (best_x.empty()) {
        best_x.assign(static_cast<size_t>(num_vars + 1), 0.0);
      }
      for (int peel = 0; peel < 12 && lo < -2e-12; ++peel) {
        const double peel_band = std::max(5e-12, 0.08 * std::abs(lo));
        size_t newly_peeled = 0;
        size_t unpeeled_failing = 0;
        for (size_t e = 0; e < setup_paths.size(); ++e) {
          if (std::isfinite(peeled_edge_floor[e])) continue;
          const auto& sp = setup_paths[e];
          const double achieved =
              sp.slack + best_x[static_cast<size_t>(sp.capture_var)] -
              best_x[static_cast<size_t>(sp.launch_var)];
          if (achieved <= lo + peel_band) {
            peeled_edge_floor[e] = std::min(lo, achieved);
            ++newly_peeled;
          } else if (achieved < -1e-12) {
            ++unpeeled_failing;
          }
        }
        if (newly_peeled == 0 || unpeeled_failing == 0) break;
        double plo = lo;
        double phi = 0.0;
        std::vector<double> pbest;
        for (int iter = 0; iter < 16; ++iter) {
          const double mid = 0.5 * (plo + phi);
          std::vector<double> trial_x;
          if (buildAndSolve(mid, /*relax_immovable=*/true, trial_x)) {
            plo = mid;
            pbest = std::move(trial_x);
          } else {
            phi = mid;
          }
        }
        if (pbest.empty() || plo <= lo + 2e-12) break;
        lo = plo;
        best_x = std::move(pbest);
        using_relax = true;
      }
    }
    (void)using_relax;

    if (best_x.empty() || !hasNonZeroMove(best_x) ||
        (!use_physical && lo <= static_cast<double>(cur_m.setup_wns) + min_gain_s)) {
      if (use_physical) std::clog << "[iECO-USKEW] no feasible setup gain\n";
      break;
    }

    if (use_physical) {
      if (palette.empty()) break;

      // Quantize each FF's requested push delta to the closest smaller-or-equal palette buffer,
      // prioritizing the most setup-critical capture FFs first (matching PR #600 active_ffs!).
      struct GroupEntry {
        ieco::NetId cnet = ieco::kInvalidId;
        size_t pal_idx = 0;
        uint32_t max_stages_allowed = 128u;
        double worst_setup_s = std::numeric_limits<double>::infinity();
        std::vector<ieco::PinId> pins;
      };
      std::map<std::pair<ieco::NetId, size_t>, GroupEntry> group_map;
      const double min_pal_dly = palette.front().delay_late_s;
      const double near_wns_band = std::max(45e-12, 1.5 * min_pal_dly);
      for (int i = 1; i <= num_vars; ++i) {
        const double delta = best_x[static_cast<size_t>(i)];
        const bool is_near_wns =
            std::isfinite(worst_in_late[static_cast<size_t>(i)]) &&
            worst_in_late[static_cast<size_t>(i)] <= static_cast<double>(cur_m.setup_wns) + near_wns_band;
        const double min_req = is_near_wns ? (min_pal_dly * 0.30) : (min_pal_dly * 0.65);
        if (delta < min_req) continue;
        const ieco::PinId clk_pin = var_to_clk[static_cast<size_t>(i)];
        if (blacklisted_pins.count(clk_pin)) continue;
        const ieco::NetId cnet = design.pinNet(clk_pin);
        if (cnet == ieco::kInvalidId || !design.isNetAlive(cnet) || design.isDontTouchNet(cnet)) {
          continue;
        }
        const uint32_t rem_stg = remaining_stages[static_cast<size_t>(i)];
        if (rem_stg == 0) continue;
        // Quantization may not exceed the FF's incoming hold, stage limit, or cumulative push limit.
        const double upper = std::min(delta * 1.10, max_safe_push[static_cast<size_t>(i)]);
        size_t chosen = palette.size();
        for (size_t k = 0; k < palette.size(); ++k) {
          if (palette[k].stages() <= rem_stg && palette[k].delay_late_s <= upper) chosen = k;
        }
        // Co-quantize tied near-WNS siblings (e.g. rd_62/rd_63/rd_61) and coupled pipeline stages:
        // if a top-WNS endpoint requested >= 30% of palette[0] and pushing by palette[0] is
        // hold-safe and outgoing-setup-safe (or pairwise-coupled), round up to palette[0].
        const bool out_ok_for_roundup =
            !std::isfinite(worst_out_late[static_cast<size_t>(i)]) ||
            worst_out_late[static_cast<size_t>(i)] - min_pal_dly >=
                static_cast<double>(cur_m.setup_wns) + 15e-12 ||
            best_movable_out_slack[static_cast<size_t>(i)] <=
                worst_out_late[static_cast<size_t>(i)] + 15e-12;
        if (chosen == palette.size() && is_near_wns && palette.front().stages() <= rem_stg &&
            min_pal_dly <= max_safe_push[static_cast<size_t>(i)] && out_ok_for_roundup) {
          chosen = 0;
        }
        if (chosen == palette.size()) continue;
        auto& ge = group_map[{cnet, chosen}];
        ge.cnet = cnet;
        ge.pal_idx = chosen;
        ge.max_stages_allowed = std::min(ge.max_stages_allowed, rem_stg);
        ge.worst_setup_s = std::min(ge.worst_setup_s, worst_in_late[static_cast<size_t>(i)]);
        ge.pins.push_back(clk_pin);
      }
      std::clog << "[iECO-USKEW] round=" << round + 1 << " variables=" << num_vars
                << " setup_paths=" << setup_paths.size() << " hold_paths=" << hold_paths.size()
                << " groups=" << group_map.size() << " area_left_dbu2=" << area_left
                << " palette=" << palette.size()
                << " range_ps=[" << palette.front().delay_late_s * 1e12 << ","
                << palette.back().delay_late_s * 1e12 << "]\n";
      if (group_map.empty()) break;

      std::vector<GroupEntry> ordered_groups;
      ordered_groups.reserve(group_map.size());
      for (auto& [_, ge] : group_map) ordered_groups.push_back(std::move(ge));
      std::sort(ordered_groups.begin(), ordered_groups.end(),
                [](const GroupEntry& a, const GroupEntry& b) {
                  if (a.worst_setup_s != b.worst_setup_s) return a.worst_setup_s < b.worst_setup_s;
                  return a.pins.size() > b.pins.size();
                });

      const bool has_routing = session.routing().isAttached();
      // The 64 worst paths can all be pre-existing violations. Compare the same
      // endpoints before and after the clock edit, including off-list hold paths.
      if (initial_hold.empty()) {
        for (auto p : timing.allEndpointPins()) {
          initial_hold.emplace_back(p, timing.endpointWorstSlack(p, ieco::CornerMode::kEarly));
        }
        if (initial_hold.empty()) break;
      }
      // Derive batch buffer ceiling from remaining placeable area headroom unless explicitly capped,
      // and adapt smoothly to the previously accepted batch size so post-WNS-convergence rounds
      // don't waste 5-6 rollback halvings starting from 512 buffers every round.
      uint32_t buf_cap =
          (opts.max_buffers_per_round > 0)
              ? opts.max_buffers_per_round
              : std::clamp<uint32_t>(
                    static_cast<uint32_t>(area_left / std::max(1.0, min_pal_area)), 16u, 512u);
      if (adaptive_batch_cap > 0) {
        buf_cap = std::min(buf_cap, adaptive_batch_cap);
      }
      bool round_committed = false;
      std::vector<ieco::PinId> last_failed_pins;

      for (uint32_t att = 0; buf_cap > 0 && att < 8; ++att) {
        ieco::EcoTransaction tx(design);
        opts.abacus->beginTx();
        std::vector<ieco::NetId> touched_nets;
        std::vector<ieco::NetId> created_nets;
        std::vector<ieco::InstId> moved_insts;
        std::unordered_map<ieco::NetId, analysis::SavedNetRc> orig_rc_snaps;
        auto snapshotNetRcOnce = [&](ieco::NetId nid) {
          if (!opts.parasitics || nid == ieco::kInvalidId || !design.isNetAlive(nid)) return;
          if (orig_rc_snaps.find(nid) != orig_rc_snaps.end()) return;
          orig_rc_snaps.emplace(nid, opts.parasitics->snapshotNetRc(nid));
        };
        auto clock_buffers = committed_clock_buffers;
        std::vector<std::pair<ieco::PinId, double>> pushed_pins_this_round;
        uint32_t bufs_this_round = 0;
        uint32_t ffs_this_round = 0;
        double remaining_dbu2 = area_left;

        std::unordered_map<ieco::PinId, double> pin_req_delay;
        pin_req_delay.reserve(ordered_groups.size() * 4);
        for (const auto& ge : ordered_groups) {
          const double d = palette[ge.pal_idx].delay_late_s;
          for (ieco::PinId p : ge.pins) pin_req_delay[p] = d;
        }
        std::unordered_set<ieco::PinId> pushed_this_attempt;

        // Progressive elastic site finder: widens search radius & density ceiling smoothly so
        // dense 92-96% cores land clock chains instead of aborting with "no complete chain fit".
        auto findElasticSites = [&](const ieco::PointDbu& target_loc, int32_t width,
                                    double& out_density) -> std::vector<ieco::PointDbu> {
          const int32_t rh = design.rowHeightDbu();
          const std::array<std::pair<int32_t, double>, 3> tiers{{
              {std::max(rh * 8, width * 5), std::clamp(core_util + 0.04, 0.94, 0.985)},
              {std::max(rh * 16, width * 10), std::clamp(core_util + 0.06, 0.96, 0.994)},
              {std::max(rh * 32, width * 18), 0.998},
          }};
          for (const auto& [rad, dens] : tiers) {
            auto sites = opts.abacus->bufferSiteCandidates(target_loc.x, target_loc.y, width, rad, dens);
            if (!sites.empty()) {
              out_density = dens;
              return sites;
            }
          }
          return {};
        };

        // Helper: collect all downstream leaf sequential FFs and intermediate ICGs of an ancestor.
        auto collectSubtreeSinks = [&](ieco::InstId root_inst,
                                       std::vector<ieco::PinId>& out_ff_cks,
                                       std::vector<ieco::InstId>& out_icgs) -> bool {
          out_ff_cks.clear();
          out_icgs.clear();
          std::vector<ieco::NetId> q_nets;
          for (ieco::PinId op : design.instPins(root_inst)) {
            if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
            const ieco::NetId on = design.pinNet(op);
            if (on != ieco::kInvalidId && design.isNetAlive(on)) q_nets.push_back(on);
          }
          if (q_nets.empty()) return false;
          if (timing.isMasterClockGating(design.instMaster(root_inst))) out_icgs.push_back(root_inst);
          std::unordered_set<ieco::NetId> vis_nets;
          std::unordered_set<ieco::PinId> vis_cks;
          while (!q_nets.empty()) {
            const ieco::NetId nid = q_nets.back();
            q_nets.pop_back();
            if (!vis_nets.insert(nid).second) continue;
            const ieco::PinId ndrv = design.netDriverPin(nid);
            for (ieco::PinId lp : design.netPins(nid)) {
              if (!design.isPinAlive(lp) || lp == ndrv) continue;
              if (design.pinIsIoPort(lp)) return false;
              const ieco::InstId li = design.pinInst(lp);
              if (li == ieco::kInvalidId || !design.isInstAlive(li)) return false;
              const ieco::MasterId lmid = design.instMaster(li);
              if (!isMovableCore(design, timing, li, lmid)) return false;
              if (timing.isMasterClockGating(lmid)) {
                out_icgs.push_back(li);
                for (ieco::PinId op : design.instPins(li)) {
                  if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
                  const ieco::NetId on = design.pinNet(op);
                  if (on != ieco::kInvalidId && design.isNetAlive(on)) q_nets.push_back(on);
                }
              } else if (design.isInstSequential(li)) {
                if (vis_cks.insert(lp).second) out_ff_cks.push_back(lp);
              } else if (timing.isMasterBuffer(lmid) || timing.isMasterInverter(lmid)) {
                for (ieco::PinId op : design.instPins(li)) {
                  if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
                  const ieco::NetId on = design.pinNet(op);
                  if (on != ieco::kInvalidId && design.isNetAlive(on)) q_nets.push_back(on);
                }
              } else {
                return false;
              }
            }
          }
          return !out_ff_cks.empty();
        };

        auto isSubtreeDelaySafe = [&](const std::vector<ieco::PinId>& ff_cks,
                                      const std::vector<ieco::InstId>& icgs,
                                      double add_delay_s) -> bool {
          for (ieco::InstId icg_i : icgs) {
            const ieco::PinId ick = findClockPinOfInst(design, timing, icg_i);
            for (ieco::PinId ip : design.instPins(icg_i)) {
              if (ip == ick || !design.isPinAlive(ip) ||
                  design.pinDir(ip) != ieco::PinDir::kInput ||
                  design.pinNet(ip) == ieco::kInvalidId) {
                continue;
              }
              const float es = timing.pinWorstSlack(ip, ieco::CornerMode::kEarly);
              if (std::isfinite(es) &&
                  static_cast<double>(es) < hold_guard + alpha_hold * add_delay_s) {
                return false;
              }
            }
          }
          for (ieco::PinId lp : ff_cks) {
            const ieco::InstId lff = design.pinInst(lp);
            for (ieco::PinId fp : design.instPins(lff)) {
              if (fp == lp || !design.isPinAlive(fp) || design.pinNet(fp) == ieco::kInvalidId) {
                continue;
              }
              if (design.pinDir(fp) == ieco::PinDir::kInput) {
                const float es = timing.pinWorstSlack(fp, ieco::CornerMode::kEarly);
                if (std::isfinite(es) &&
                    static_cast<double>(es) < hold_guard + alpha_hold * add_delay_s) {
                  return false;
                }
              } else if (design.pinDir(fp) == ieco::PinDir::kOutput) {
                const float ls = timing.pinWorstSlack(fp, ieco::CornerMode::kLate);
                if (std::isfinite(ls) &&
                    static_cast<double>(ls) - add_delay_s <
                        static_cast<double>(cur_m.setup_wns) + 10e-12) {
                  return false;
                }
              }
            }
          }
          return true;
        };

        for (const auto& ge : ordered_groups) {
          if (bufs_this_round >= buf_cap) break;
          const ieco::NetId cnet = ge.cnet;
          std::vector<ieco::PinId> rem_pins;
          rem_pins.reserve(ge.pins.size());
          for (ieco::PinId p : ge.pins) {
            if (!pushed_this_attempt.count(p) && design.pinNet(p) == cnet) rem_pins.push_back(p);
          }
          if (rem_pins.empty()) continue;

          // Multi-level Internal-Trunk Subtree Insertion (1..4 ancestor levels up):
          // Walk ancestors (BUF/INV/ICG) to find the highest shared clock trunk whose downstream
          // FF cone has >=50% requested pins (or 100% of a leaf buffer/ICG) and is 100% hold-safe
          // and outgoing-setup-safe, shifting an entire branch with ONE compact delay chain!
          bool pushed_shared_trunk = false;
          {
            struct TrunkCandidate {
              ieco::PinId in_pin = ieco::kInvalidId;
              ieco::NetId up_net = ieco::kInvalidId;
              uint32_t max_stg = 0;
              size_t max_pal_idx = 0;
              size_t req_covered = 0;
              bool needs_full_safety_check = true;
              std::vector<ieco::PinId> all_ff_cks;
              std::vector<ieco::InstId> all_icgs;
            };
            std::optional<TrunkCandidate> best_trunk;
            ieco::NetId walk_net = cnet;
            for (int hop = 0; hop < 4 && walk_net != ieco::kInvalidId && design.isNetAlive(walk_net); ++hop) {
              const ieco::PinId cdrv = design.netDriverPin(walk_net);
              if (cdrv == ieco::kInvalidId || !design.isPinAlive(cdrv) || design.pinIsIoPort(cdrv)) break;
              const ieco::InstId anc = design.pinInst(cdrv);
              if (anc == ieco::kInvalidId || !design.isInstAlive(anc)) break;
              const ieco::MasterId amid = design.instMaster(anc);
              if (!isMovableCore(design, timing, anc, amid)) break;
              const bool is_buf = timing.isMasterBuffer(amid);
              const bool is_inv = !is_buf && timing.isMasterInverter(amid);
              const bool is_icg = timing.isMasterClockGating(amid);
              if (!is_buf && !is_inv && !is_icg) break;
              ieco::PinId anc_in = ieco::kInvalidId;
              if (is_icg) {
                anc_in = findClockPinOfInst(design, timing, anc);
              } else {
                for (ieco::PinId ip : design.instPins(anc)) {
                  if (design.isPinAlive(ip) && design.pinDir(ip) == ieco::PinDir::kInput) {
                    anc_in = ip;
                    break;
                  }
                }
              }
              const ieco::NetId up_net =
                  (anc_in != ieco::kInvalidId) ? design.pinNet(anc_in) : ieco::kInvalidId;
              if (up_net == ieco::kInvalidId || !design.isNetAlive(up_net) || design.isDontTouchNet(up_net)) {
                break;
              }
              const uint32_t existing_up = countExistingUskewStages(design, timing, anc_in);
              if (existing_up < eff_max_stages_per_ff) {
                std::vector<ieco::PinId> sub_cks;
                std::vector<ieco::InstId> sub_icgs;
                if (collectSubtreeSinks(anc, sub_cks, sub_icgs)) {
                  bool any_already_pushed = false;
                  size_t req_cnt = 0;
                  double min_req_dly = palette[ge.pal_idx].delay_late_s;
                  for (ieco::PinId sp : sub_cks) {
                    if (pushed_this_attempt.count(sp)) { any_already_pushed = true; break; }
                    auto rit = pin_req_delay.find(sp);
                    if (rit != pin_req_delay.end()) {
                      ++req_cnt;
                      min_req_dly = std::min(min_req_dly, rit->second);
                    }
                  }
                  const bool exact_leaf_buf =
                      (hop == 0 && (is_buf || is_inv) && sub_cks.size() == rem_pins.size() && rem_pins.size() >= 2);
                  const bool exact_leaf_icg = (hop == 0 && is_icg);
                  const bool shared_internal_trunk =
                      (req_cnt >= 2 && req_cnt * 2 >= sub_cks.size());
                  if (!any_already_pushed && (exact_leaf_buf || exact_leaf_icg || shared_internal_trunk)) {
                    size_t cap_pal = ge.pal_idx;
                    if (!exact_leaf_buf) {
                      for (size_t k = 0; k <= ge.pal_idx; ++k) {
                        if (palette[k].delay_late_s <= min_req_dly * 1.15) cap_pal = k;
                      }
                    }
                    const uint32_t up_rem = std::min(ge.max_stages_allowed, eff_max_stages_per_ff - existing_up);
                    if (!best_trunk || req_cnt > best_trunk->req_covered) {
                      best_trunk = TrunkCandidate{
                          anc_in, up_net, up_rem, cap_pal, req_cnt, !exact_leaf_buf,
                          std::move(sub_cks), std::move(sub_icgs)};
                    }
                  }
                }
              }
              walk_net = up_net;
            }

            if (best_trunk) {
              const auto loc = design.pinLocation(best_trunk->in_pin);
              // Step down smoothly through the palette if the preferred chain fails legalization.
              for (size_t k = best_trunk->max_pal_idx + 1; k > 0 && !pushed_shared_trunk; --k) {
                const auto& cand = palette[k - 1];
                if (cand.stages() > best_trunk->max_stg ||
                    cand.stages() > buf_cap - bufs_this_round ||
                    cand.area_dbu2 > remaining_dbu2) {
                  continue;
                }
                if (best_trunk->needs_full_safety_check &&
                    !isSubtreeDelaySafe(best_trunk->all_ff_cks, best_trunk->all_icgs, cand.delay_late_s)) {
                  continue;
                }
                ieco::EcoTransaction item_tx(design);
                item_tx.preserveNetPinOrder(best_trunk->up_net);
                opts.abacus->beginTx();
                const size_t prior_count = clock_buffers.size();
                const size_t start_created = created_nets.size();
                const size_t start_touched = touched_nets.size();
                ieco::PinId input = ieco::kInvalidId;
                auto insertOnUp = [&](ieco::MasterId mid, std::span<const ieco::PinId> loads) {
                  snapshotNetRcOnce(best_trunk->up_net);
                  const auto width = design.masterSize(mid).w;
                  double site_density = 0.985;
                  auto sites = findElasticSites(loc, width, site_density);
                  if (sites.empty()) return false;
                  ieco::BufferInsertionOptions bopts;
                  bopts.location = sites.front();
                  bopts.buffer_name_prefix = "uskew_buf";
                  bopts.net_name_prefix = "uskew_net";
                  const auto ins = design.insertBuffer(best_trunk->up_net, loads, mid, bopts);
                  if (!ins.ok()) return false;
                  if (!opts.abacus->insertBufferAtSite(ins.buffer, sites, site_density,
                                                       clock_buffers)) return false;
                  clock_buffers.push_back(ins.buffer);
                  input = ins.input_pin;
                  touched_nets.insert(touched_nets.end(), ins.affected_nets.begin(),
                                      ins.affected_nets.end());
                  created_nets.push_back(ins.output_net);
                  return true;
                };
                bool ok = true;
                ieco::PinId next_target = best_trunk->in_pin;
                for (int s = static_cast<int>(cand.chain.size()) - 1; s >= 0; --s) {
                  ok = (next_target != ieco::kInvalidId) &&
                       insertOnUp(cand.chain[static_cast<size_t>(s)], {&next_target, 1});
                  if (!ok) break;
                  next_target = input;
                }
                if (ok && opts.abacus->verifyTouchedSubrows()) {
                  opts.abacus->applyPendingToDb(&moved_insts);
                  opts.abacus->commitTx();
                  item_tx.commit();
                  bufs_this_round += cand.stages();
                  remaining_dbu2 -= cand.area_dbu2;
                  for (ieco::PinId sp : best_trunk->all_ff_cks) {
                    pushed_pins_this_round.emplace_back(sp, cand.delay_late_s);
                    pushed_this_attempt.insert(sp);
                  }
                  ffs_this_round += static_cast<uint32_t>(best_trunk->all_ff_cks.size());
                  pushed_shared_trunk = true;
                } else {
                  opts.abacus->rollbackTx();
                  item_tx.rollback();
                  clock_buffers.resize(prior_count);
                  created_nets.resize(start_created);
                  touched_nets.resize(start_touched);
                }
              }
            }
          }
          if (pushed_shared_trunk) continue;

          for (size_t start = 0; start < rem_pins.size();) {
            // Try preferred palette entry first, then step down elastically to shorter
            // legal chains (e.g. 4-stage -> 2-stage INV+INV -> 1-stage BUF) on dense sites!
            bool placed_sub = false;
            size_t sub_len = 0;
            for (size_t k = ge.pal_idx + 1; k > 0 && !placed_sub; --k) {
              const auto& cell = palette[k - 1];
              if (cell.stages() > ge.max_stages_allowed ||
                  cell.stages() > buf_cap - bufs_this_round ||
                  cell.area_dbu2 > remaining_dbu2) {
                continue;
              }
              const ieco::MasterId leaf_mid = cell.chain.back();
              const float drv_max_cap = timing.masterMaxCap(leaf_mid);
              const double ff_ck_cap = std::max(double(scale.c_buf_typ), 2e-15);
              const size_t max_sub_ffs =
                  (std::isfinite(drv_max_cap) && drv_max_cap > 0.0f)
                      ? std::clamp<size_t>(
                            static_cast<size_t>(0.45 * double(drv_max_cap) / ff_ck_cap), 4u, 24u)
                      : 8u;
              const auto sub = std::span<const ieco::PinId>(rem_pins).subspan(
                  start, std::min(rem_pins.size() - start, max_sub_ffs));
              sub_len = sub.size();
              int64_t sx = 0, sy = 0;
              for (ieco::PinId p : sub) {
                const auto pl = design.pinLocation(p);
                sx += pl.x;
                sy += pl.y;
              }
              const ieco::PointDbu loc{static_cast<int32_t>(sx / static_cast<int64_t>(sub.size())),
                                       static_cast<int32_t>(sy / static_cast<int64_t>(sub.size()))};

              ieco::EcoTransaction item_tx(design);
              item_tx.preserveNetPinOrder(cnet);
              opts.abacus->beginTx();
              const size_t prior_count = clock_buffers.size();
              ieco::PinId input = ieco::kInvalidId;
              auto insertStage = [&](ieco::MasterId mid, std::span<const ieco::PinId> loads) {
                snapshotNetRcOnce(cnet);
                const auto width = design.masterSize(mid).w;
                double site_density = 0.985;
                auto sites = findElasticSites(loc, width, site_density);
                if (sites.empty()) return false;
                ieco::BufferInsertionOptions bopts;
                bopts.location = sites.front();
                bopts.buffer_name_prefix = "uskew_buf";
                bopts.net_name_prefix = "uskew_net";
                const auto ins = design.insertBuffer(cnet, loads, mid, bopts);
                if (!ins.ok()) return false;
                if (!opts.abacus->insertBufferAtSite(ins.buffer, sites, site_density,
                                                     clock_buffers)) return false;
                clock_buffers.push_back(ins.buffer);
                input = ins.input_pin;
                touched_nets.insert(touched_nets.end(), ins.affected_nets.begin(),
                                    ins.affected_nets.end());
                created_nets.push_back(ins.output_net);
                return true;
              };
              const size_t start_created = created_nets.size();
              const size_t start_touched = touched_nets.size();
              bool ok = true;
              ieco::PinId next_target = ieco::kInvalidId;
              for (int s = static_cast<int>(cell.chain.size()) - 1; s >= 0; --s) {
                const ieco::MasterId mid = cell.chain[static_cast<size_t>(s)];
                if (s == static_cast<int>(cell.chain.size()) - 1) {
                  ok = insertStage(mid, sub);
                } else {
                  ok = (next_target != ieco::kInvalidId) && insertStage(mid, {&next_target, 1});
                }
                if (!ok) break;
                next_target = input;
              }
              if (!ok || !opts.abacus->verifyTouchedSubrows()) {
                opts.abacus->rollbackTx();
                item_tx.rollback();
                clock_buffers.resize(prior_count);
                created_nets.resize(start_created);
                touched_nets.resize(start_touched);
                continue;
              }
              opts.abacus->applyPendingToDb(&moved_insts);
              opts.abacus->commitTx();
              item_tx.commit();
              bufs_this_round += cell.stages();
              remaining_dbu2 -= cell.area_dbu2;
              for (ieco::PinId sp : sub) {
                pushed_pins_this_round.emplace_back(sp, cell.delay_late_s);
                pushed_this_attempt.insert(sp);
              }
              ffs_this_round += static_cast<uint32_t>(sub.size());
              placed_sub = true;
            }
            if (sub_len == 0) break;
            start += sub_len;
          }
        }
        // Halve the batch size smoothly on rollback instead of collapsing straight to 8,
        // so large clean batches (e.g. 64/32 buffers) can commit cleanly after a poison group.
        buf_cap = bufs_this_round / 2;
        const double trial_util = analysis::computePlaceableUtilization(design);
        const bool util_ok =
            analysis::withinUtilizationBudget(core_util, trial_util, opts.max_utilization);
        if (bufs_this_round == 0 || !util_ok) {
          for (ieco::NetId cn : created_nets) {
            if (opts.parasitics) opts.parasitics->eraseNetRc(cn);
            else timing.clearNetParasitics(cn);
          }
          if (opts.abacus && opts.abacus->active()) opts.abacus->rollbackTx();
          tx.rollback();
          timing.reconcileReclaimedSlots();
          if (bufs_this_round == 0) {
            std::clog << "[iECO-USKEW] no complete chain fit: area_left_dbu2=" << area_left
                      << " groups=" << ordered_groups.size() << '\n';
            break;
          }
          std::clog << "[iECO-USKEW] utilization " << core_util << "->" << trial_util
                    << " exceeds budget " << opts.max_utilization << '\n';
          continue;  // Allow the existing smaller batch to fit the remaining area.
        }

        // Save displaced data nets as well as both original and newly inserted
        // clock nets. Restoring an empty route removes the synthetic GR slot.
        ieco::RouteSnapshot route_snap;
        for (ieco::InstId mi : moved_insts) {
          if (!design.isInstAlive(mi)) continue;
          for (ieco::PinId p : design.instPins(mi)) {
            const ieco::NetId dn = design.pinNet(p);
            if (dn != ieco::kInvalidId && design.isNetAlive(dn)) {
              touched_nets.push_back(dn);
            }
          }
        }
        std::sort(touched_nets.begin(), touched_nets.end());
        touched_nets.erase(std::unique(touched_nets.begin(), touched_nets.end()), touched_nets.end());
        std::unordered_set<ieco::NetId> created_set(created_nets.begin(), created_nets.end());
        for (ieco::NetId nid : touched_nets) {
          if (!created_set.count(nid)) snapshotNetRcOnce(nid);
        }
        const double ovf_before = has_routing ? session.routing().totalOverflow() : 0.0;
        std::vector<ieco::NetId> gr_touched_round;
        if (has_routing) {
          route_snap = session.routing().snapshotRoutes(touched_nets);
          for (ieco::NetId nid : touched_nets) {
            if (design.isNetAlive(nid)) session.routing().markDirtyNet(nid);
          }
          // Strictly limit speculative trial routing to the snapshotted dirty nets
          // (max_overflow_iters=0) so overflow repair never mutates un-snapshotted
          // neighbor nets and rollback restores exact pre-round WNS/TNS/RC.
          session.routing().updateDirtyNets(0, &gr_touched_round);
        }
        auto refreshRc = [&](const std::vector<ieco::NetId>& extra_nets) {
          std::vector<ieco::NetId> all_nets = touched_nets;
          all_nets.insert(all_nets.end(), extra_nets.begin(), extra_nets.end());
          if (has_routing && opts.parasitics) {
            opts.parasitics->refreshGlobalRouteNetsRc(all_nets, /*include_clocks=*/true);
            return;
          }
          std::sort(all_nets.begin(), all_nets.end());
          all_nets.erase(std::unique(all_nets.begin(), all_nets.end()), all_nets.end());
          for (ieco::NetId nid : all_nets) {
            if (!design.isNetAlive(nid)) continue;
            if (has_routing) {
              session.routing().extractNetRcToTiming(nid);
              timing.markDirtyNet(nid);
            } else if (opts.parasitics) {
              opts.parasitics->estimateNetPlacementRc(nid, true);
            }
          }
        };
        refreshRc(gr_touched_round);
        timing.setPropagatedClock(true);
        timing.updateIncremental();
        const auto after_round = timing.globalMetrics();
        double cur_r2r_after = queryRawReg2RegSetupWns(design, timing);
        bool r2r_safe = !std::isfinite(r2r_high_water_s) ||
                        (std::isfinite(cur_r2r_after) && cur_r2r_after >= r2r_high_water_s - 1e-12);
        const double wns_gain = static_cast<double>(after_round.setup_wns) - cur_m.setup_wns;
        const double tns_gain = static_cast<double>(after_round.setup_tns) - cur_m.setup_tns;
        const bool standard_ok = detail::physicalSkewGainAccepted(
            wns_gain, cur_m.setup_tns, after_round.setup_tns, scale.d_fo4,
            opts.min_wns_gain_s, bufs_this_round, design.aliveInstCount());
        // Convergence-driven lexicographic (WNS, TNS) acceptance (no artificial bufs<=4 or
        // 15ps floor hardcodes): accept any net WNS advance with bounded TNS preservation, or
        // WNS-neutral multi-endpoint TNS reduction paying at least 0.15*d_fo4 per buffer!
        const bool lex_ok =
            bufs_this_round > 0 &&
            ((wns_gain > 0.5e-12 &&
              tns_gain >= -std::max(5e-12, 0.25 * wns_gain)) ||
             (wns_gain >= -0.5e-12 &&
              tns_gain >= static_cast<double>(bufs_this_round) *
                              std::max(8e-12, 0.15 * static_cast<double>(scale.d_fo4))));
        const bool setup_improved = standard_ok || lex_ok;
        std::clog << "[iECO-USKEW-GAIN] bufs=" << bufs_this_round
                  << " fo4_ps=" << scale.d_fo4 * 1e12 << " floor_ps=" << min_gain_s * 1e12
                  << " wns_gain_ps=" << wns_gain * 1e12
                  << " tns_gain_ns=" << tns_gain * 1e9
                  << " setup_ok=" << setup_improved << '\n';
        // Anchor the maximum repairable deficit to the start of the entire pass.
        // Tolerate <= 2ps Abacus cell-displacement RC noise on untouched endpoints while keeping
        // strict skewHoldEndpointSafe enforcement on any genuine hold regression.
        const float pin_hold_floor = std::min(opts.hold_margin_s, 15e-12f);
        const float accept_hold_floor =
            std::min(before_m.hold_wns, pin_hold_floor) - eff_hold_deficit_s - 2e-12f;
        bool hold_safe = after_round.hold_wns >= accept_hold_floor;
        uint32_t repair_endpoints = 0;
        if (hold_safe) {
          timing.ensureRequiredsReady();
          const double hold_buf_step = std::max(30e-12, 0.8 * static_cast<double>(scale.d_fo4));
          const float post_cut_thresh = std::max(0.0f, pin_hold_floor) + 5e-12f;
          for (const auto& [pin, before] : initial_hold) {
            const float after = timing.endpointWorstSlack(pin, ieco::CornerMode::kEarly);
            if (std::isfinite(after) &&
                (after >= -0.5e-12f || after >= pin_hold_floor || after >= before - 2e-12f)) continue;
            const float setup = timing.pinWorstSlack(pin, ieco::CornerMode::kLate);
            bool ep_safe = detail::skewHoldEndpointSafe(before, after, setup, pin_hold_floor,
                                                        eff_hold_deficit_s);
            if (!ep_safe && eff_hold_deficit_s > 0.0f && std::isfinite(after) &&
                after >= std::min(before, pin_hold_floor) - eff_hold_deficit_s - 2e-12f) {
              // Verify a RepairHold-compatible 1..3-hop upstream combinational cut exists
              // on this setup-critical capture pin so RepairHold Phase A repays hold to >= 0ps.
              const float cut_setup =
                  computeUpstreamCutSetupSlack(pin, trial_util, post_cut_thresh);
              if (std::isfinite(cut_setup)) {
                ep_safe = detail::skewHoldLaunchRepairable(before, after, cut_setup,
                                                           pin_hold_floor, eff_hold_deficit_s);
              }
            }
            if (!ep_safe) {
              hold_safe = false;
              break;
            }
            if (std::isfinite(after)) {
              const double def = std::max(0.0, static_cast<double>(pin_hold_floor - after));
              const uint32_t est_bufs =
                  std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(def / hold_buf_step)));
              repair_endpoints += est_bufs;
              if (static_cast<double>(repair_endpoints) * min_buffer_area > remaining_dbu2) {
                hold_safe = false;
                break;
              }
            }
          }
        }
        bool drv_safe =
            (after_round.slew_violations <= cur_m.slew_violations) &&
            (after_round.cap_violations <= cur_m.cap_violations);
        // Require >=20% post-route clock-slew headroom on every newly created uskew net!
        if (drv_safe) {
          for (ieco::NetId cn : created_nets) {
            if (!design.isNetAlive(cn)) continue;
            for (ieco::PinId np : design.netPins(cn)) {
              if (!design.isPinAlive(np)) continue;
              const float lim = timing.pinMaxSlewLimit(np);
              if (!std::isfinite(lim) || lim <= 0.0f) continue;
              const float slw =
                  std::max(timing.pinSlew(np, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                           timing.pinSlew(np, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
              if (std::isfinite(slw) && slw > 0.80f * lim) {
                drv_safe = false;
                break;
              }
            }
            if (!drv_safe) break;
          }
        }
        double cur_trial_util = trial_util;
        auto cur_after_round = after_round;
        const double ovf_after = has_routing ? session.routing().totalOverflow() : 0.0;
        bool ovf_safe = ovf_after <= std::max(ovf_before + 60.0, ovf_before * 1.50);

        // Coupled Transactional Hold Repair (zero-area launch-FF + 1..3-hop comb VT/downsize
        // FIRST, verified via incremental STA before falling through to physical hold buffers!).
        if (setup_improved && !hold_safe && drv_safe && ovf_safe) {
          timing.ensureRequiredsReady();
          struct HoldRegressedEp {
            ieco::PinId pin = ieco::kInvalidId;
            float before = 0.0f;
            float after = 0.0f;
          };
          std::vector<HoldRegressedEp> regressed_eps;
          for (const auto& [pin, before] : initial_hold) {
            const float after = timing.endpointWorstSlack(pin, ieco::CornerMode::kEarly);
            if (!std::isfinite(after)) continue;
            if (after >= -0.5e-12f || after >= pin_hold_floor || after >= before - 2e-12f) continue;
            regressed_eps.push_back({pin, before, after});
          }
          if (!regressed_eps.empty() && regressed_eps.size() <= 64u) {
            std::sort(regressed_eps.begin(), regressed_eps.end(),
                      [](const HoldRegressedEp& a, const HoldRegressedEp& b) {
                        return a.after < b.after;
                      });
            opt::CellCandidates hold_cands;
            hold_cands.build(design, timing, opts.respect_dont_use);
            std::unordered_map<ieco::PinId, std::vector<ieco::PinId>> early_paths_by_ep;
            for (const auto& epe : timing.findPathEnds(ieco::CornerMode::kEarly, 512)) {
              if (epe.endpoint_pin != ieco::kInvalidId && epe.path_pins.size() >= 2) {
                early_paths_by_ep.try_emplace(epe.endpoint_pin, epe.path_pins);
              }
            }
            ieco::EcoTransaction hold_tx(design);
            opts.abacus->beginTx();
            std::vector<ieco::NetId> hold_touched_nets;
            std::vector<ieco::NetId> hold_created_nets;
            std::vector<ieco::InstId> hold_moved_insts;
            const size_t clk_bufs_before_hold = clock_buffers.size();
            double hold_rem_dbu2 = remaining_dbu2;
            uint32_t hold_resizes = 0;
            uint32_t hold_bufs = 0;
            const float post_cut_thresh = std::max(0.0f, pin_hold_floor) + 5e-12f;
            std::unordered_set<ieco::InstId> za_swapped_insts;

            // Action 1: zero-area same-footprint/smaller-width slower-VT or drive downsize
            // across BOTH the launch sequential FF and 1..3-hop combinational drivers along
            // each regressed hold path!
            for (const auto& ep : regressed_eps) {
              const double target_h =
                  std::min(static_cast<double>(ep.before), static_cast<double>(pin_hold_floor));
              const double deficit = std::max(0.0, target_h - static_cast<double>(ep.after)) + 4e-12;
              const ieco::InstId cap_inst =
                  (!design.pinIsIoPort(ep.pin) && design.isPinAlive(ep.pin))
                      ? design.pinInst(ep.pin)
                      : ieco::kInvalidId;
              std::vector<ieco::InstId> path_insts;
              auto pit = early_paths_by_ep.find(ep.pin);
              if (pit != early_paths_by_ep.end()) {
                for (ieco::PinId pp : pit->second) {
                  if (pp == ep.pin || !design.isPinAlive(pp) || design.pinIsIoPort(pp)) continue;
                  const ieco::InstId inst = design.pinInst(pp);
                  if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) continue;
                  if (inst == cap_inst && pp != pit->second.front() &&
                      design.pinDir(pp) != ieco::PinDir::kOutput) {
                    continue;
                  }
                  if (std::find(path_insts.begin(), path_insts.end(), inst) == path_insts.end()) {
                    path_insts.push_back(inst);
                  }
                }
              } else {
                const ieco::NetId ep_net = design.pinNet(ep.pin);
                if (ep_net != ieco::kInvalidId && design.isNetAlive(ep_net) &&
                    !design.isClockNet(ep_net) && !timing.isClockNet(ep_net)) {
                  const ieco::PinId drv_p = design.netDriverPin(ep_net);
                  if (drv_p != ieco::kInvalidId && !design.pinIsIoPort(drv_p)) {
                    const ieco::InstId drv_i = design.pinInst(drv_p);
                    if (drv_i != ieco::kInvalidId && design.isInstAlive(drv_i)) {
                      path_insts.push_back(drv_i);
                    }
                  }
                }
              }
              uint32_t swaps_for_ep = 0;
              for (ieco::InstId cand_i : path_insts) {
                if (swaps_for_ep >= 3u) break;
                if (za_swapped_insts.count(cand_i)) continue;
                const ieco::MasterId cur_mid = design.instMaster(cand_i);
                if (cur_mid == ieco::kInvalidId || !isMovableCore(design, timing, cand_i, cur_mid) ||
                    timing.isMasterClockGating(cur_mid)) {
                  continue;
                }
                const bool is_seq = design.isInstSequential(cand_i);
                // Check all outgoing data fanouts + (for sequential launch FF) incoming D setup slack
                // and clock-pin capacitance so swapping never harms incoming capture or clock load.
                bool all_pins_safe = true;
                float max_out_cap = 0.0f;
                std::string ck_term;
                float cur_ck_cap = 0.0f;
                for (ieco::PinId ip : design.instPins(cand_i)) {
                  if (!design.isPinAlive(ip)) continue;
                  if (timing.isClockPin(ip)) {
                    if (!is_seq) {
                      all_pins_safe = false;
                      break;
                    }
                    if (ck_term.empty()) {
                      ck_term = std::string(design.pinTermName(ip));
                      const float cr =
                          timing.pinInputCap(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
                      const float cf =
                          timing.pinInputCap(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
                      cur_ck_cap = std::max(std::isfinite(cr) ? cr : 0.0f,
                                            std::isfinite(cf) ? cf : 0.0f);
                    }
                    continue;
                  }
                  const ieco::NetId pn = design.pinNet(ip);
                  if (pn == ieco::kInvalidId || !design.isNetAlive(pn)) continue;
                  if (design.isClockNet(pn) || timing.isClockNet(pn)) {
                    if (!is_seq) {
                      all_pins_safe = false;
                      break;
                    }
                    continue;
                  }
                  if (design.pinDir(ip) == ieco::PinDir::kOutput) {
                    const float nc = timing.netTotalCap(pn, ieco::CornerMode::kLate);
                    if (std::isfinite(nc)) max_out_cap = std::max(max_out_cap, nc);
                    for (ieco::PinId np : design.netPins(pn)) {
                      if (!design.isPinAlive(np) || np == ip) continue;
                      const float ls = timing.pinWorstSlack(np, ieco::CornerMode::kLate);
                      if (!std::isfinite(ls) ||
                          static_cast<double>(ls) < std::max(40e-12, 1.5 * deficit + 25e-12)) {
                        all_pins_safe = false;
                        break;
                      }
                    }
                    if (!all_pins_safe) break;
                  } else if (is_seq) {
                    const float dls = timing.pinWorstSlack(ip, ieco::CornerMode::kLate);
                    if (std::isfinite(dls) && static_cast<double>(dls) < 40e-12) {
                      all_pins_safe = false;
                      break;
                    }
                  }
                }
                if (!all_pins_safe) continue;
                const float cur_r = timing.masterDriveResistance(cur_mid, ieco::CornerMode::kLate);
                const auto cur_sz = design.masterSize(cur_mid);
                if (!std::isfinite(cur_r) || cur_r <= 0.0f) continue;

                std::vector<ieco::MasterId> eq_list =
                    hold_cands.downsizeCandidates(cur_mid, /*zero_displacement_only=*/false, 8);
                for (ieco::MasterId sf : hold_cands.sameFootprintCandidates(cur_mid)) {
                  if (std::find(eq_list.begin(), eq_list.end(), sf) == eq_list.end()) {
                    eq_list.push_back(sf);
                  }
                }
                ieco::MasterId best_slow = ieco::kInvalidId;
                float best_r = std::numeric_limits<float>::infinity();
                for (ieco::MasterId mid : eq_list) {
                  if (mid == cur_mid || !isSkewCoreMaster(design, timing, mid)) continue;
                  const auto sz = design.masterSize(mid);
                  if (sz.w <= 0 || sz.w > cur_sz.w || sz.h != cur_sz.h) continue;
                  const float mc = timing.masterMaxCap(mid);
                  if (std::isfinite(mc) && mc > 0.0f && max_out_cap > 0.0f &&
                      mc < max_out_cap * 1.15f) {
                    continue;
                  }
                  if (is_seq && !ck_term.empty() && cur_ck_cap > 0.0f) {
                    const float ncr = timing.masterPinCap(mid, ck_term, ieco::CornerMode::kLate,
                                                          ieco::RiseFall::kRise);
                    const float ncf = timing.masterPinCap(mid, ck_term, ieco::CornerMode::kLate,
                                                          ieco::RiseFall::kFall);
                    const float nck = std::max(std::isfinite(ncr) ? ncr : 0.0f,
                                               std::isfinite(ncf) ? ncf : 0.0f);
                    if (nck > cur_ck_cap * 1.05f) continue;
                  }
                  const float r = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
                  if (std::isfinite(r) && r > cur_r * 1.10f && r < best_r) {
                    best_r = r;
                    best_slow = mid;
                  }
                }
                if (best_slow != ieco::kInvalidId) {
                  ieco::EcoTransaction rtx(design);
                  opts.abacus->beginTx();
                  if (design.replaceMaster(cand_i, best_slow) &&
                      opts.abacus->resizeCell(cand_i, design.masterSize(best_slow).w)) {
                    opts.abacus->commitTx();
                    rtx.commit();
                    za_swapped_insts.insert(cand_i);
                    ++hold_resizes;
                    ++swaps_for_ep;
                    for (ieco::PinId ip : design.instPins(cand_i)) {
                      const ieco::NetId pn = design.pinNet(ip);
                      if (pn != ieco::kInvalidId && design.isNetAlive(pn)) {
                        hold_touched_nets.push_back(pn);
                      }
                    }
                  } else {
                    opts.abacus->rollbackTx();
                    rtx.rollback();
                  }
                }
              }
            }

            // Re-evaluate actual early slack after Action-1 zero-area swaps before falling through
            // to Action-2 physical hold buffers (replaces hardcoded 15ps credit).
            if (hold_resizes > 0) {
              timing.setPropagatedClock(true);
              timing.updateIncremental();
            }

            // Action 2: branch-specific hold buffer insertion ONLY for endpoints that still
            // show residual negative hold after zero-area rescue.
            if (!hold_buf_masters.empty()) {
              for (const auto& ep : regressed_eps) {
                const float cur_after = timing.endpointWorstSlack(ep.pin, ieco::CornerMode::kEarly);
                const double target_h =
                    std::min(static_cast<double>(ep.before), static_cast<double>(pin_hold_floor));
                const double cur_h = std::isfinite(cur_after) ? static_cast<double>(cur_after)
                                                              : static_cast<double>(ep.after);
                if (cur_h >= target_h - 1e-12 || cur_h >= -0.5e-12) continue;
                const double deficit = std::max(0.0, target_h - cur_h) + 6e-12;
                const ieco::NetId ep_net = design.pinNet(ep.pin);
                std::vector<ieco::PinId> cut_pins;
                const float ep_late = timing.pinWorstSlack(ep.pin, ieco::CornerMode::kLate);
                if (ep_net != ieco::kInvalidId && design.isNetAlive(ep_net) &&
                    !design.isClockNet(ep_net) && !timing.isClockNet(ep_net) &&
                    !design.isDontTouchNet(ep_net) && std::isfinite(ep_late) &&
                    static_cast<double>(ep_late) >= 1.8 * deficit + 40e-12) {
                  cut_pins.push_back(ep.pin);
                } else {
                  const float cut_late = findConcreteUpstreamCut(
                      ep.pin, cur_trial_util, post_cut_thresh, &cut_pins);
                  if (!std::isfinite(cut_late) ||
                      static_cast<double>(cut_late) < 2.0 * deficit + 60e-12) {
                    cut_pins.clear();
                  }
                }
                for (ieco::PinId cpin : cut_pins) {
                  const ieco::NetId cnet_h = design.pinNet(cpin);
                  if (cnet_h == ieco::kInvalidId || !design.isNetAlive(cnet_h) ||
                      design.isDontTouchNet(cnet_h)) {
                    continue;
                  }
                  double added_early = 0.0;
                  ieco::PinId cur_load = cpin;
                  for (int stg = 0; stg < 3 && added_early < deficit; ++stg) {
                    const HoldBufMaster* chosen_hb = nullptr;
                    for (const auto& hb : hold_buf_masters) {
                      if (hb.area_dbu2 > hold_rem_dbu2) continue;
                      chosen_hb = &hb;
                      if (hb.early_delay_s >= deficit - added_early) break;
                    }
                    if (!chosen_hb) break;
                    const auto hloc = design.pinLocation(cur_load);
                    double hdens = 0.985;
                    auto hsites = findElasticSites(hloc, chosen_hb->width_dbu, hdens);
                    if (hsites.empty()) break;
                    const ieco::NetId target_net = design.pinNet(cur_load);
                    if (target_net == ieco::kInvalidId || !design.isNetAlive(target_net)) break;
                    ieco::EcoTransaction btx(design);
                    btx.preserveNetPinOrder(target_net);
                    opts.abacus->beginTx();
                    ieco::BufferInsertionOptions bopts;
                    bopts.location = hsites.front();
                    bopts.buffer_name_prefix = "uskew_hold_buf";
                    bopts.net_name_prefix = "uskew_hold_net";
                    const auto ins =
                        design.insertBuffer(target_net, {&cur_load, 1}, chosen_hb->mid, bopts);
                    if (ins.ok() &&
                        opts.abacus->insertBufferAtSite(ins.buffer, hsites, hdens, clock_buffers)) {
                      opts.abacus->commitTx();
                      btx.commit();
                      clock_buffers.push_back(ins.buffer);
                      hold_rem_dbu2 -= chosen_hb->area_dbu2;
                      ++hold_bufs;
                      added_early += chosen_hb->early_delay_s;
                      hold_touched_nets.insert(hold_touched_nets.end(), ins.affected_nets.begin(),
                                               ins.affected_nets.end());
                      hold_created_nets.push_back(ins.output_net);
                      cur_load = ins.input_pin;
                    } else {
                      opts.abacus->rollbackTx();
                      btx.rollback();
                      break;
                    }
                  }
                }
              }
            }

            bool coupled_accepted = false;
            if ((hold_resizes + hold_bufs) > 0 && opts.abacus->verifyTouchedSubrows()) {
              opts.abacus->applyPendingToDb(&hold_moved_insts);
              const double hold_util = analysis::computePlaceableUtilization(design);
              const bool hold_util_ok =
                  analysis::withinUtilizationBudget(core_util, hold_util, opts.max_utilization);
              if (hold_util_ok) {
                for (ieco::InstId mi : hold_moved_insts) {
                  if (!design.isInstAlive(mi)) continue;
                  for (ieco::PinId p : design.instPins(mi)) {
                    const ieco::NetId dn = design.pinNet(p);
                    if (dn != ieco::kInvalidId && design.isNetAlive(dn)) {
                      hold_touched_nets.push_back(dn);
                    }
                  }
                }
                std::sort(hold_touched_nets.begin(), hold_touched_nets.end());
                hold_touched_nets.erase(
                    std::unique(hold_touched_nets.begin(), hold_touched_nets.end()),
                    hold_touched_nets.end());
                std::unordered_map<ieco::NetId, analysis::SavedNetRc>
                    hold_orig_rc_snaps;
                if (opts.parasitics) {
                  std::unordered_set<ieco::NetId> hold_created_set(
                      hold_created_nets.begin(), hold_created_nets.end());
                  for (ieco::NetId nid : hold_touched_nets) {
                    if (!hold_created_set.count(nid) && design.isNetAlive(nid)) {
                      hold_orig_rc_snaps.emplace(nid, opts.parasitics->snapshotNetRc(nid));
                    }
                  }
                }
                ieco::RouteSnapshot hold_route_snap;
                std::vector<ieco::NetId> gr_touched_hold;
                if (has_routing) {
                  hold_route_snap = session.routing().snapshotRoutes(hold_touched_nets);
                  for (ieco::NetId nid : hold_touched_nets) {
                    if (design.isNetAlive(nid)) session.routing().markDirtyNet(nid);
                  }
                  session.routing().updateDirtyNets(0, &gr_touched_hold);
                }
                auto refreshHoldRc = [&](const std::vector<ieco::NetId>& extra_nets) {
                  std::vector<ieco::NetId> all_nets = hold_touched_nets;
                  all_nets.insert(all_nets.end(), extra_nets.begin(), extra_nets.end());
                  if (has_routing && opts.parasitics) {
                    opts.parasitics->refreshGlobalRouteNetsRc(all_nets, /*include_clocks=*/true);
                    return;
                  }
                  std::sort(all_nets.begin(), all_nets.end());
                  all_nets.erase(std::unique(all_nets.begin(), all_nets.end()), all_nets.end());
                  for (ieco::NetId nid : all_nets) {
                    if (!design.isNetAlive(nid)) continue;
                    if (has_routing) {
                      session.routing().extractNetRcToTiming(nid);
                      timing.markDirtyNet(nid);
                    } else if (opts.parasitics) {
                      opts.parasitics->estimateNetPlacementRc(nid, true);
                    }
                  }
                };
                refreshHoldRc(gr_touched_hold);
                timing.setPropagatedClock(true);
                timing.updateIncremental();
                const auto after_h = timing.globalMetrics();
                const double r2r_after_h = queryRawReg2RegSetupWns(design, timing);
                const bool h_r2r_ok = !std::isfinite(r2r_high_water_s) ||
                                      (std::isfinite(r2r_after_h) &&
                                       r2r_after_h >= r2r_high_water_s - 1e-12);
                const double hwns_gain = static_cast<double>(after_h.setup_wns) - cur_m.setup_wns;
                const double htns_gain = static_cast<double>(after_h.setup_tns) - cur_m.setup_tns;
                const bool h_setup_ok =
                    detail::physicalSkewGainAccepted(hwns_gain, cur_m.setup_tns, after_h.setup_tns,
                                                     scale.d_fo4, opts.min_wns_gain_s,
                                                     bufs_this_round + hold_bufs,
                                                     design.aliveInstCount()) ||
                    (hwns_gain > 0.5e-12 && htns_gain >= -std::max(5e-12, 0.25 * hwns_gain)) ||
                    (hwns_gain >= -0.5e-12 &&
                     htns_gain >= static_cast<double>(bufs_this_round + hold_bufs) *
                                      std::max(8e-12, 0.15 * static_cast<double>(scale.d_fo4)));
                bool h_hold_ok = after_h.hold_wns >= std::min(before_m.hold_wns, pin_hold_floor) - 2e-12f;
                if (h_hold_ok) {
                  for (const auto& [pin, before] : initial_hold) {
                    const float after = timing.endpointWorstSlack(pin, ieco::CornerMode::kEarly);
                    if (!std::isfinite(after)) { h_hold_ok = false; break; }
                    // Verification Invariants #3 & #4: zero new hold violation on originally passing
                    // endpoints and zero additional deficit on already failing endpoints.
                    if (before >= 0.0f && after < -0.5e-12f) { h_hold_ok = false; break; }
                    if (before < 0.0f && after < before - 2e-12f) { h_hold_ok = false; break; }
                  }
                }
                const bool h_drv_ok =
                    (after_h.slew_violations <= cur_m.slew_violations) &&
                    (after_h.cap_violations <= cur_m.cap_violations);
                const double ovf_after_h = has_routing ? session.routing().totalOverflow() : 0.0;
                const bool h_ovf_ok = ovf_after_h <= std::max(ovf_before + 60.0, ovf_before * 1.50);
                if (h_setup_ok && h_r2r_ok && h_hold_ok && h_drv_ok && h_ovf_ok) {
                  if (has_routing) session.routing().releaseSnapshot(hold_route_snap);
                  opts.abacus->commitTx();
                  hold_tx.commit();
                  cur_after_round = after_h;
                  cur_r2r_after = r2r_after_h;
                  r2r_safe = true;
                  cur_trial_util = hold_util;
                  hold_safe = true;
                  ovf_safe = true;
                  coupled_accepted = true;
                  std::clog << "[iECO-USKEW-COUPLED-HOLD] ACCEPTED: clk_bufs=+" << bufs_this_round
                            << " hold_resizes=" << hold_resizes << " hold_bufs=+" << hold_bufs
                            << " wns=" << cur_m.setup_wns * 1e12f << "->"
                            << after_h.setup_wns * 1e12f << "ps hold=" << after_h.hold_wns * 1e12f
                            << "ps\n";
                } else {
                  for (ieco::NetId cn : hold_created_nets) {
                    if (opts.parasitics) opts.parasitics->eraseNetRc(cn);
                    else timing.clearNetParasitics(cn);
                  }
                  opts.abacus->rollbackTx();
                  hold_tx.rollback();
                  timing.reconcileReclaimedSlots();
                  clock_buffers.resize(clk_bufs_before_hold);
                  std::vector<ieco::NetId> gr_restored_hold;
                  if (has_routing) {
                    session.routing().restoreRoutes(hold_route_snap, &gr_restored_hold);
                    session.routing().releaseSnapshot(hold_route_snap);
                  }
                  if (opts.parasitics && !hold_orig_rc_snaps.empty()) {
                    for (const auto& [rnid, snap] : hold_orig_rc_snaps) {
                      if (design.isNetAlive(rnid)) {
                        opts.parasitics->restoreNetRc(snap);
                        timing.markDirtyNet(rnid);
                      }
                    }
                    if (has_routing && !gr_restored_hold.empty()) {
                      std::vector<ieco::NetId> extra_collat;
                      for (ieco::NetId rnid : gr_restored_hold) {
                        if (!hold_orig_rc_snaps.count(rnid)) extra_collat.push_back(rnid);
                      }
                      if (!extra_collat.empty()) {
                        opts.parasitics->refreshGlobalRouteNetsRc(extra_collat,
                                                                  /*include_clocks=*/true);
                      }
                    }
                  } else {
                    refreshHoldRc(gr_restored_hold);
                  }
                  timing.setPropagatedClock(true);
                  timing.updateIncremental();
                }
              }
            }
            if (!coupled_accepted && hold_tx.active()) {
              opts.abacus->rollbackTx();
              hold_tx.rollback();
              clock_buffers.resize(clk_bufs_before_hold);
            }
          }
        }

        if (setup_improved && r2r_safe && hold_safe && drv_safe && ovf_safe) {
          if (has_routing) session.routing().releaseSnapshot(route_snap);
          if (opts.abacus && opts.abacus->active()) opts.abacus->commitTx();
          tx.commit();
          if (std::isfinite(cur_r2r_after)) {
            r2r_high_water_s = std::isfinite(r2r_high_water_s)
                                   ? std::max(r2r_high_water_s, cur_r2r_after)
                                   : cur_r2r_after;
          }
          committed_clock_buffers = std::move(clock_buffers);
          ++res.rounds_accepted;
          res.buffers_inserted += bufs_this_round;
          res.ffs_pushed += ffs_this_round;
          std::unordered_set<ieco::PinId> committed_now;
          for (const auto& [sp, dly] : pushed_pins_this_round) {
            cumulative_push_s[sp] += dly;
            committed_now.insert(sp);
          }
          // Differential culprit blacklisting: if the immediately preceding slightly larger
          // attempt failed while this smaller prefix succeeded, the omitted pin(s) are the
          // exact poison culprit(s) — blacklist them so the next round commits full batches!
          if (!last_failed_pins.empty()) {
            for (ieco::PinId fp : last_failed_pins) {
              if (!committed_now.count(fp)) blacklisted_pins.insert(fp);
            }
          }
          round_committed = true;
          consecutive_skip_rounds = 0;
          const double final_wns_gain =
              static_cast<double>(cur_after_round.setup_wns) - cur_m.setup_wns;
          const double final_tns_gain =
              static_cast<double>(cur_after_round.setup_tns) - cur_m.setup_tns;
          if (final_wns_gain > 0.5e-12) {
            consecutive_wns_flat_rounds = 0;
            adaptive_batch_cap = std::max<uint32_t>(64u, bufs_this_round * 2u);
          } else {
            ++consecutive_wns_flat_rounds;
            adaptive_batch_cap = std::max<uint32_t>(16u, bufs_this_round * 2u);
          }
          std::clog << "[iECO-USKEW] round " << (round + 1) << " ACCEPTED: bufs=+"
                    << bufs_this_round << " ffs=" << ffs_this_round
                    << " util=" << core_util << "->" << cur_trial_util
                    << " wns=" << cur_m.setup_wns * 1e12f << "->"
                    << cur_after_round.setup_wns * 1e12f << "ps hold=" << cur_after_round.hold_wns * 1e12f
                    << "ps" << std::endl;
          // Natural diminishing-returns convergence: once WNS has plateaued for 3 consecutive
          // rounds and secondary TNS gain per buffer drops below 1.0*d_fo4, stop cleanly instead
          // of churning tiny 1-6 buffer TNS rounds.
          if (consecutive_wns_flat_rounds >= 3u &&
              final_tns_gain < static_cast<double>(bufs_this_round) *
                                   std::max(30e-12, static_cast<double>(scale.d_fo4))) {
            std::clog << "[iECO-USKEW] converged (WNS plateaued with diminishing TNS/buf)\n";
            round = eff_max_rounds;
          }
          break;
        } else {
          for (ieco::NetId cn : created_nets) {
            if (opts.parasitics) opts.parasitics->eraseNetRc(cn);
            else timing.clearNetParasitics(cn);
          }
          if (opts.abacus && opts.abacus->active()) opts.abacus->rollbackTx();
          tx.rollback();
          timing.reconcileReclaimedSlots();
          std::vector<ieco::NetId> gr_restored_round;
          if (has_routing) {
            const bool restored = session.routing().restoreRoutes(route_snap, &gr_restored_round);
            session.routing().releaseSnapshot(route_snap);
            if (!restored) {
              for (ieco::NetId nid : touched_nets) {
                if (design.isNetAlive(nid)) session.routing().markDirtyNet(nid);
              }
              session.routing().updateDirtyNets(0, &gr_restored_round);
              std::clog << "[iECO-USKEW] route snapshot unavailable, rerouted touched nets\n";
              buf_cap = 0;  // The previous round's timing constraints are now stale.
            }
          }
          if (opts.parasitics && !orig_rc_snaps.empty()) {
            for (const auto& [rnid, snap] : orig_rc_snaps) {
              if (design.isNetAlive(rnid)) {
                opts.parasitics->restoreNetRc(snap);
                timing.markDirtyNet(rnid);
              }
            }
            if (has_routing && !gr_restored_round.empty()) {
              std::vector<ieco::NetId> extra_collat;
              for (ieco::NetId rnid : gr_restored_round) {
                if (!orig_rc_snaps.count(rnid)) extra_collat.push_back(rnid);
              }
              if (!extra_collat.empty()) {
                opts.parasitics->refreshGlobalRouteNetsRc(extra_collat, /*include_clocks=*/true);
              }
            }
          } else {
            refreshRc(gr_restored_round);
          }
          timing.setPropagatedClock(true);
          timing.updateIncremental();
          std::clog << "[iECO-USKEW] round " << (round + 1) << " att=" << (att + 1)
                    << " ROLLED BACK: bufs=" << bufs_this_round
                    << " wns=" << cur_m.setup_wns * 1e12f << "->"
                    << after_round.setup_wns * 1e12f << "ps hold=" << after_round.hold_wns * 1e12f
                    << "ps util=" << core_util << "->" << trial_util
                    << " repair_eps=" << repair_endpoints << " ovf=" << ovf_before << "->" << ovf_after
                    << " ok(setup,r2r,hold,drv,ovf)=(" << setup_improved << "," << r2r_safe
                    << "," << hold_safe << "," << drv_safe << "," << ovf_safe << ")" << std::endl;
          if (!pushed_pins_this_round.empty() && (bufs_this_round <= 6 || buf_cap == 0)) {
            last_failed_pins.clear();
            for (const auto& [sp, _] : pushed_pins_this_round) last_failed_pins.push_back(sp);
          }
        }
      }
      if (round_committed) continue;
      // Culprit-skip: if a small poison group at the front of ordered_groups caused rollback
      // while other clean groups remain, blacklist its pins and continue to the remaining groups!
      if (!last_failed_pins.empty() && ordered_groups.size() > 1 && consecutive_skip_rounds < 4) {
        for (ieco::PinId bp : last_failed_pins) blacklisted_pins.insert(bp);
        ++consecutive_skip_rounds;
        continue;
      }
      break;
    }

    // Virtual fallback (pre-CTS / non-propagated unit tests):
    ieco::RouteSnapshot route_snap;
    const bool has_routing = session.routing().isAttached();
    std::vector<ieco::NetId> clk_nets;
    if (has_routing) {
      for (uint32_t nid = 0; nid < design.numNetSlots(); ++nid) {
        if (design.isNetAlive(nid) && design.isClockNet(nid)) clk_nets.push_back(nid);
      }
      route_snap = session.routing().snapshotRoutes(clk_nets);
    }

    std::unordered_map<ieco::PinId, float> trial_offsets = committed_offsets;
    uint32_t newly_pushed = 0;
    for (int i = 1; i <= num_vars; ++i) {
      const double delta = best_x[static_cast<size_t>(i)];
      if (delta <= 1e-13) continue;
      const ieco::PinId clk_pin = var_to_clk[static_cast<size_t>(i)];
      const float new_off = static_cast<float>(
          std::min(max_push, static_cast<double>(trial_offsets[clk_pin]) + delta));
      if (new_off > trial_offsets[clk_pin] + 1e-13f) {
        trial_offsets[clk_pin] = new_off;
        timing.setClockLatencyOffset(clk_pin, new_off);
        ++newly_pushed;
      }
    }
    if (newly_pushed == 0) {
      if (has_routing) session.routing().releaseSnapshot(route_snap);
      break;
    }

    timing.updateIncremental();
    const auto after_round = timing.globalMetrics();
    const double v_r2r_after = queryRawReg2RegSetupWns(design, timing);
    const bool v_r2r_safe = !std::isfinite(r2r_high_water_s) ||
                            (std::isfinite(v_r2r_after) && v_r2r_after >= r2r_high_water_s - 1e-12);
    const bool setup_improved = after_round.setup_wns > cur_m.setup_wns + opts.min_wns_gain_s;
    const bool hold_safe =
        after_round.hold_wns >= std::min(cur_m.hold_wns, opts.hold_margin_s) - 1e-12f;
    if (setup_improved && v_r2r_safe && hold_safe) {
      if (has_routing) session.routing().releaseSnapshot(route_snap);
      committed_offsets = std::move(trial_offsets);
      if (std::isfinite(v_r2r_after)) {
        r2r_high_water_s = std::isfinite(r2r_high_water_s)
                               ? std::max(r2r_high_water_s, v_r2r_after)
                               : v_r2r_after;
      }
      ++res.rounds_accepted;
    } else {
      // Exact rollback of clock offsets + routes.
      timing.clearClockLatencyOffsets();
      for (const auto& [pin, off] : committed_offsets) {
        timing.setClockLatencyOffset(pin, off);
      }
      if (has_routing) {
        std::vector<ieco::NetId> gr_restored_virt;
        session.routing().restoreRoutes(route_snap, &gr_restored_virt);
        session.routing().releaseSnapshot(route_snap);
        std::vector<ieco::NetId> refresh_nets = clk_nets;
        refresh_nets.insert(refresh_nets.end(), gr_restored_virt.begin(), gr_restored_virt.end());
        if (opts.parasitics) {
          opts.parasitics->refreshGlobalRouteNetsRc(refresh_nets,
                                                    /*include_clocks=*/timing.isPropagatedClock());
        } else {
          std::sort(refresh_nets.begin(), refresh_nets.end());
          refresh_nets.erase(std::unique(refresh_nets.begin(), refresh_nets.end()),
                             refresh_nets.end());
          for (ieco::NetId nid : refresh_nets) {
            if (design.isNetAlive(nid) &&
                (!design.isClockNet(nid) || timing.isPropagatedClock())) {
              session.routing().extractNetRcToTiming(nid);
              timing.markDirtyNet(nid);
            }
          }
        }
      }
      timing.updateIncremental();
      break;
    }
  }

  // Hold-Fixing Useful Skew Sub-Pass (transactional, strictly setup-safe).
  // When stubborn hold violations (e.g. cga cross-ICG ram_d->read_data_isa +24ps skew,
  // fpga-sha512 w[12]->w[13] +10ps skew) remain, push setup-rich launch FFs/ICGs by +30..80ps
  // to close multi-bit hold violations with 1..6 clock cells instead of 1000+ data hold buffers!
  if (use_physical && opts.enable_hold_fixing_skew && !palette.empty()) {
    const double core_area_h = analysis::computePlaceableAreaDbu2(design);
    const double cur_h_r2r = queryRawReg2RegSetupWns(design, timing);
    double hold_r2r_floor_s =
        (std::isfinite(r2r_high_water_s) && std::isfinite(cur_h_r2r))
            ? std::max(r2r_high_water_s, cur_h_r2r)
            : (std::isfinite(r2r_high_water_s) ? r2r_high_water_s : cur_h_r2r);
    for (int hround = 0; hround < 4; ++hround) {
      const auto hm_before = timing.globalMetrics();
      if (hm_before.hold_wns >= opts.hold_fixing_trigger_s) break;
      const double movable_h = analysis::computeMovableStdCellAreaDbu2(design);
      const double cur_util = (core_area_h > 0.0) ? movable_h / core_area_h : 1.0;
      const double area_rem = std::max(0.0, opts.max_utilization * core_area_h - movable_h);
      if (cur_util >= opts.max_utilization || area_rem < palette.front().area_dbu2) break;

      timing.ensureRequiredsReady();
      const auto hold_ends = timing.findPathEnds(ieco::CornerMode::kEarly, 512);
      struct HoldLaunchCand {
        ieco::PinId target_ck = ieco::kInvalidId;  // FF/CK or ICG/CK to push
        ieco::NetId up_net = ieco::kInvalidId;
        double worst_hold_s = 0.0;
        double safe_setup_headroom_s = std::numeric_limits<double>::infinity();
        double safe_in_hold_s = std::numeric_limits<double>::infinity();
        uint32_t viol_count = 0;
        bool is_icg = false;
      };
      std::unordered_map<ieco::PinId, HoldLaunchCand> cands_map;
      const double reg2reg_floor =
          std::isfinite(hold_r2r_floor_s) ? hold_r2r_floor_s : static_cast<double>(hm_before.setup_wns);
      const double setup_floor =
          std::max({static_cast<double>(hm_before.setup_wns), reg2reg_floor, 0.0}) + 30e-12;
      for (const auto& pe : hold_ends) {
        if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s) || pe.slack_s >= -5e-12f) continue;
        const ieco::InstId l_inst = design.pinInst(pe.path_pins.front());
        const ieco::InstId c_inst = design.pinInst(pe.endpoint_pin);
        if (l_inst == ieco::kInvalidId || c_inst == ieco::kInvalidId || l_inst == c_inst) continue;
        if (!isLeafSequential(l_inst)) continue;
        const ieco::PinId l_ck = findClockPinOfInst(design, timing, l_inst);
        if (l_ck == ieco::kInvalidId || !design.isPinAlive(l_ck)) continue;
        // Prefer pushing a shared ICG launch driver if all its FFs are setup-rich & hold-safe.
        const ieco::InstId icg = findDirectIcgDriver(design, timing, l_ck);
        ieco::PinId push_pin = l_ck;
        bool is_icg_push = false;
        if (icg != ieco::kInvalidId && isMovableCore(design, timing, icg, design.instMaster(icg))) {
          const ieco::PinId icg_ck = findClockPinOfInst(design, timing, icg);
          if (icg_ck != ieco::kInvalidId && design.isPinAlive(icg_ck)) {
            push_pin = icg_ck;
            is_icg_push = true;
          }
        }
        auto& cand = cands_map[push_pin];
        if (cand.target_ck == ieco::kInvalidId) {
          cand.target_ck = push_pin;
          cand.up_net = design.pinNet(push_pin);
          cand.is_icg = is_icg_push;
          cand.worst_hold_s = static_cast<double>(pe.slack_s);
          // Collect all FFs driven by this push_pin to verify strict setup & incoming-hold safety.
          std::vector<ieco::InstId> group_ffs;
          if (is_icg_push) {
            // Delaying the common CK input shifts every connected output of the gate.
            std::unordered_set<ieco::NetId> visited_nets;
            std::unordered_set<ieco::InstId> visited_ffs;
            bool ok_grp = true;
            for (ieco::PinId op : design.instPins(icg)) {
              if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
              const ieco::NetId icg_out = design.pinNet(op);
              if (icg_out == ieco::kInvalidId || !visited_nets.insert(icg_out).second) continue;
              if (!design.isNetAlive(icg_out)) {
                ok_grp = false;
                break;
              }
              for (ieco::PinId np : design.netPins(icg_out)) {
                if (!design.isPinAlive(np) || np == op) continue;
                const ieco::InstId ff = design.pinInst(np);
                if (design.pinIsIoPort(np) || !isLeafSequential(ff)) {
                  ok_grp = false;
                  break;
                }
                if (visited_ffs.insert(ff).second) group_ffs.push_back(ff);
              }
              if (!ok_grp) break;
            }
            if (!ok_grp || !visited_nets.contains(design.pinNet(l_ck)) || group_ffs.empty()) {
              cand.safe_setup_headroom_s = 0.0;
              continue;
            }
            // Also check ICG enable pin incoming hold slack.
            for (ieco::PinId ip : design.instPins(icg)) {
              if (ip == push_pin || !design.isPinAlive(ip) ||
                  design.pinDir(ip) != ieco::PinDir::kInput ||
                  design.pinNet(ip) == ieco::kInvalidId) {
                continue;
              }
              const float es = timing.pinWorstSlack(ip, ieco::CornerMode::kEarly);
              if (std::isfinite(es)) cand.safe_in_hold_s = std::min(cand.safe_in_hold_s, double(es));
            }
          } else {
            group_ffs.push_back(l_inst);
          }
          for (ieco::InstId ff : group_ffs) {
            const ieco::PinId fck = findClockPinOfInst(design, timing, ff);
            for (ieco::PinId fp : design.instPins(ff)) {
              if (fp == fck || !design.isPinAlive(fp) || design.pinNet(fp) == ieco::kInvalidId) {
                continue;
              }
              if (design.pinDir(fp) == ieco::PinDir::kOutput) {
                const float ls = timing.pinWorstSlack(fp, ieco::CornerMode::kLate);
                if (std::isfinite(ls)) {
                  cand.safe_setup_headroom_s =
                      std::min(cand.safe_setup_headroom_s, double(ls) - setup_floor);
                }
              } else if (design.pinDir(fp) == ieco::PinDir::kInput) {
                const float es = timing.pinWorstSlack(fp, ieco::CornerMode::kEarly);
                if (std::isfinite(es)) {
                  cand.safe_in_hold_s = std::min(cand.safe_in_hold_s, double(es));
                }
              }
            }
          }
        }
        cand.worst_hold_s = std::min(cand.worst_hold_s, static_cast<double>(pe.slack_s));
        ++cand.viol_count;
      }

      std::vector<HoldLaunchCand> ordered_hcands;
      for (const auto& [_, c] : cands_map) {
        if (c.up_net == ieco::kInvalidId || !design.isNetAlive(c.up_net) ||
            design.isDontTouchNet(c.up_net)) {
          continue;
        }
        if (countExistingUskewStages(design, timing, c.target_ck) >= eff_max_stages_per_ff) continue;
        const double max_push_here =
            std::min({c.safe_setup_headroom_s,
                      std::max(0.0, (c.safe_in_hold_s - 20e-12) / alpha_hold), 110e-12});
        if (max_push_here >= palette.front().delay_late_s) {
          ordered_hcands.push_back(c);
        }
      }
      if (ordered_hcands.empty()) break;
      std::sort(ordered_hcands.begin(), ordered_hcands.end(),
                [](const HoldLaunchCand& a, const HoldLaunchCand& b) {
                  if (a.worst_hold_s != b.worst_hold_s) return a.worst_hold_s < b.worst_hold_s;
                  return a.viol_count > b.viol_count;
                });

      ieco::EcoTransaction htx(design);
      opts.abacus->beginTx();
      const bool has_routing = session.routing().isAttached();
      const double ovf_before = has_routing ? session.routing().totalOverflow() : 0.0;
      ieco::RouteSnapshot route_snap;
      std::vector<ieco::NetId> touched_nets, created_nets;
      std::vector<ieco::InstId> moved_insts;
      std::unordered_map<ieco::NetId, analysis::SavedNetRc> hold_orig_rc_snaps;
      auto snapshotHoldRcOnce = [&](ieco::NetId nid) {
        if (!opts.parasitics || nid == ieco::kInvalidId || !design.isNetAlive(nid)) return;
        if (hold_orig_rc_snaps.find(nid) != hold_orig_rc_snaps.end()) return;
        hold_orig_rc_snaps.emplace(nid, opts.parasitics->snapshotNetRc(nid));
      };
      auto clock_buffers = committed_clock_buffers;
      uint32_t hbufs = 0, hgroups = 0;
      double rem_area = area_rem;

      for (size_t idx = 0; idx < std::min<size_t>(ordered_hcands.size(), 6u); ++idx) {
        const auto& c = ordered_hcands[idx];
        snapshotHoldRcOnce(c.up_net);
        const double max_push_here =
            std::min({c.safe_setup_headroom_s,
                      std::max(0.0, (c.safe_in_hold_s - 20e-12) / alpha_hold), 110e-12});
        const double want_early = std::min(90e-12, (-c.worst_hold_s) * 1.15);
        const ClockDelayCell* chosen = nullptr;
        for (const auto& cell : palette) {
          if (cell.stages() <= 2 && cell.delay_late_s <= max_push_here &&
              cell.area_dbu2 <= rem_area) {
            chosen = &cell;
            if (cell.delay_early_s >= want_early) break;
          }
        }
        if (!chosen) continue;
        const auto loc = design.pinLocation(c.target_ck);
        ieco::EcoTransaction itx(design);
        itx.preserveNetPinOrder(c.up_net);
        opts.abacus->beginTx();
        const size_t prior_cnt = clock_buffers.size();
        const size_t prior_created = created_nets.size();
        const size_t prior_touched = touched_nets.size();
        ieco::PinId next_target = c.target_ck;
        bool ok = true;
        for (int s = static_cast<int>(chosen->chain.size()) - 1; s >= 0; --s) {
          const ieco::MasterId mid = chosen->chain[static_cast<size_t>(s)];
          const auto width = design.masterSize(mid).w;
          const double local_density = std::clamp(cur_util + 0.04, 0.94, 0.985);
          auto sites = opts.abacus->bufferSiteCandidates(
              loc.x, loc.y, width, std::max(design.rowHeightDbu() * 8, width * 5), local_density);
          double site_density = local_density;
          if (sites.empty()) {
            site_density = std::min(0.992, local_density + 0.02);
            sites = opts.abacus->bufferSiteCandidates(
                loc.x, loc.y, width, std::max(design.rowHeightDbu() * 14, width * 9), site_density);
          }
          if (sites.empty()) { ok = false; break; }
          ieco::BufferInsertionOptions bopts;
          bopts.location = sites.front();
          bopts.buffer_name_prefix = "uskew_hbuf";
          bopts.net_name_prefix = "uskew_hnet";
          const auto ins = design.insertBuffer(c.up_net, {&next_target, 1}, mid, bopts);
          if (!ins.ok() ||
              !opts.abacus->insertBufferAtSite(ins.buffer, sites, site_density, clock_buffers)) {
            ok = false;
            break;
          }
          clock_buffers.push_back(ins.buffer);
          next_target = ins.input_pin;
          touched_nets.insert(touched_nets.end(), ins.affected_nets.begin(), ins.affected_nets.end());
          created_nets.push_back(ins.output_net);
        }
        if (ok && opts.abacus->verifyTouchedSubrows()) {
          opts.abacus->applyPendingToDb(&moved_insts);
          opts.abacus->commitTx();
          itx.commit();
          hbufs += chosen->stages();
          rem_area -= chosen->area_dbu2;
          ++hgroups;
        } else {
          opts.abacus->rollbackTx();
          itx.rollback();
          clock_buffers.resize(prior_cnt);
          created_nets.resize(prior_created);
          touched_nets.resize(prior_touched);
        }
      }

      if (hbufs == 0) {
        opts.abacus->rollbackTx();
        htx.rollback();
        timing.reconcileReclaimedSlots();
        break;
      }
      for (ieco::InstId mi : moved_insts) {
        if (!design.isInstAlive(mi)) continue;
        for (ieco::PinId p : design.instPins(mi)) {
          const ieco::NetId dn = design.pinNet(p);
          if (dn != ieco::kInvalidId && design.isNetAlive(dn)) touched_nets.push_back(dn);
        }
      }
      std::sort(touched_nets.begin(), touched_nets.end());
      touched_nets.erase(std::unique(touched_nets.begin(), touched_nets.end()), touched_nets.end());
      {
        std::unordered_set<ieco::NetId> h_created_set(created_nets.begin(), created_nets.end());
        for (ieco::NetId nid : touched_nets) {
          if (!h_created_set.count(nid)) snapshotHoldRcOnce(nid);
        }
      }
      std::vector<ieco::NetId> gr_touched_hfix;
      if (has_routing) {
        route_snap = session.routing().snapshotRoutes(touched_nets);
        for (ieco::NetId nid : touched_nets) {
          if (design.isNetAlive(nid)) session.routing().markDirtyNet(nid);
        }
        session.routing().updateDirtyNets(0, &gr_touched_hfix);
      }
      if (has_routing && opts.parasitics) {
        std::vector<ieco::NetId> all_nets = touched_nets;
        all_nets.insert(all_nets.end(), gr_touched_hfix.begin(), gr_touched_hfix.end());
        opts.parasitics->refreshGlobalRouteNetsRc(all_nets, /*include_clocks=*/true);
      } else {
        std::vector<ieco::NetId> all_nets = touched_nets;
        all_nets.insert(all_nets.end(), gr_touched_hfix.begin(), gr_touched_hfix.end());
        std::sort(all_nets.begin(), all_nets.end());
        all_nets.erase(std::unique(all_nets.begin(), all_nets.end()), all_nets.end());
        for (ieco::NetId nid : all_nets) {
          if (!design.isNetAlive(nid)) continue;
          if (has_routing) {
            session.routing().extractNetRcToTiming(nid);
            timing.markDirtyNet(nid);
          } else if (opts.parasitics) {
            opts.parasitics->estimateNetPlacementRc(nid, true);
          }
        }
      }
      timing.setPropagatedClock(true);
      timing.updateIncremental();
      const auto hm_after = timing.globalMetrics();
      const double r2r_after_h = queryRawReg2RegSetupWns(design, timing);
      const double ovf_after = has_routing ? session.routing().totalOverflow() : 0.0;
      const bool ok_hold = hm_after.hold_wns > hm_before.hold_wns + 2e-12f;
      const bool ok_r2r = !std::isfinite(hold_r2r_floor_s) ||
                          (std::isfinite(r2r_after_h) && r2r_after_h >= hold_r2r_floor_s - 1e-12);
      const bool ok_setup = (hm_after.setup_wns >= hm_before.setup_wns - 1e-12f) && ok_r2r;
      const bool ok_drv = hm_after.slew_violations <= hm_before.slew_violations &&
                          hm_after.cap_violations <= hm_before.cap_violations;
      const bool ok_ovf = ovf_after <= ovf_before + 2.0;
      if (ok_hold && ok_setup && ok_drv && ok_ovf) {
        if (has_routing) session.routing().releaseSnapshot(route_snap);
        opts.abacus->commitTx();
        htx.commit();
        if (std::isfinite(r2r_after_h)) {
          hold_r2r_floor_s = std::isfinite(hold_r2r_floor_s)
                                 ? std::max(hold_r2r_floor_s, r2r_after_h)
                                 : r2r_after_h;
        }
        committed_clock_buffers = std::move(clock_buffers);
        res.buffers_inserted += hbufs;
        std::clog << "[iECO-USKEW-HOLD] round=" << (hround + 1) << " ACCEPTED: bufs=+" << hbufs
                  << " groups=" << hgroups << " hold=" << hm_before.hold_wns * 1e12f << "->"
                  << hm_after.hold_wns * 1e12f << "ps setup=" << hm_before.setup_wns * 1e12f
                  << "->" << hm_after.setup_wns * 1e12f << "ps\n";
      } else {
        for (ieco::NetId cn : created_nets) {
          if (opts.parasitics) opts.parasitics->eraseNetRc(cn);
          else timing.clearNetParasitics(cn);
        }
        opts.abacus->rollbackTx();
        htx.rollback();
        timing.reconcileReclaimedSlots();
        std::vector<ieco::NetId> gr_restored_hfix;
        if (has_routing) {
          session.routing().restoreRoutes(route_snap, &gr_restored_hfix);
          session.routing().releaseSnapshot(route_snap);
        }
        if (opts.parasitics && !hold_orig_rc_snaps.empty()) {
          for (const auto& [rnid, snap] : hold_orig_rc_snaps) {
            if (design.isNetAlive(rnid)) {
              opts.parasitics->restoreNetRc(snap);
              timing.markDirtyNet(rnid);
            }
          }
          if (has_routing && !gr_restored_hfix.empty()) {
            std::vector<ieco::NetId> extra_collat;
            for (ieco::NetId rnid : gr_restored_hfix) {
              if (!hold_orig_rc_snaps.count(rnid)) extra_collat.push_back(rnid);
            }
            if (!extra_collat.empty()) {
              opts.parasitics->refreshGlobalRouteNetsRc(extra_collat, /*include_clocks=*/true);
            }
          }
        } else {
          std::vector<ieco::NetId> all_nets = touched_nets;
          all_nets.insert(all_nets.end(), gr_restored_hfix.begin(), gr_restored_hfix.end());
          std::sort(all_nets.begin(), all_nets.end());
          all_nets.erase(std::unique(all_nets.begin(), all_nets.end()), all_nets.end());
          for (ieco::NetId nid : all_nets) {
            if (!design.isNetAlive(nid)) continue;
            if (has_routing) {
              if (opts.parasitics) opts.parasitics->estimateNetGlobalRouteRc(nid);
              else session.routing().extractNetRcToTiming(nid);
              timing.markDirtyNet(nid);
            }
          }
        }
        timing.setPropagatedClock(true);
        timing.updateIncremental();
        std::clog << "[iECO-USKEW-HOLD] round=" << (hround + 1) << " ROLLED BACK: bufs=" << hbufs
                  << " hold=" << hm_before.hold_wns * 1e12f << "->" << hm_after.hold_wns * 1e12f
                  << "ps setup=" << hm_before.setup_wns * 1e12f << "->"
                  << hm_after.setup_wns * 1e12f << "ps ok=" << ok_hold << "/" << ok_setup << "/"
                  << ok_drv << "/" << ok_ovf << "\n";
        break;
      }
    }
  }

  const auto final_m = timing.globalMetrics();
  res.setup_wns_after_s = final_m.setup_wns;
  res.setup_tns_after_s = final_m.setup_tns;
  res.hold_wns_after_s = final_m.hold_wns;
  if (!committed_offsets.empty()) {
    res.ffs_pushed = static_cast<uint32_t>(committed_offsets.size());
  }
  res.applied_clock_offsets_s = std::move(committed_offsets);
  return res;
}

bool detail::solveDifferenceConstraintsWithWitness(int num_vars,
                                                   const std::vector<SkewConstraint>& constraints,
                                                   const std::vector<double>& lb,
                                                   const std::vector<double>& ub,
                                                   std::vector<double>& offsets,
                                                   std::vector<int>* negative_cycle_nodes) {
  offsets.clear();
  if (negative_cycle_nodes) negative_cycle_nodes->clear();
  if (num_vars < 0 || lb.size() != static_cast<size_t>(num_vars) + 1 ||
      ub.size() != static_cast<size_t>(num_vars) + 1) {
    return false;
  }
  const size_t n = static_cast<size_t>(num_vars) + 1;
  std::vector<std::vector<std::pair<int, double>>> adj(n);
  for (size_t i = 1; i < n; ++i) {
    if (std::isnan(lb[i]) || std::isnan(ub[i]) || lb[i] > ub[i] + 1e-15) {
      return false;
    }
    // x[i] - x[0] <= ub[i]   and   x[0] - x[i] <= -lb[i] (only when finite -> unboxed support!)
    if (std::isfinite(ub[i])) adj[0].emplace_back(static_cast<int>(i), ub[i]);
    if (std::isfinite(lb[i])) adj[i].emplace_back(0, -lb[i]);
  }
  for (const auto& e : constraints) {
    if (e.from < 0 || e.from > num_vars || e.to < 0 || e.to > num_vars ||
        !std::isfinite(e.weight)) {
      return false;
    }
    if (e.from == e.to) {
      if (e.weight < -1e-15) {
        if (negative_cycle_nodes) negative_cycle_nodes->push_back(e.from);
        return false;
      }
      continue;
    }
    adj[static_cast<size_t>(e.from)].emplace_back(e.to, e.weight);
  }
  // Deduplicate parallel edges keeping the tightest (minimum) weight.
  for (auto& row : adj) {
    if (row.size() > 1) {
      std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first < b.first : a.second < b.second;
      });
      row.erase(std::unique(row.begin(), row.end(),
                            [](const auto& a, const auto& b) { return a.first == b.first; }),
                row.end());
    }
  }

  constexpr double kEps = 1e-15;
  // Super-source initialization: every vertex starts at 0.0 and enters the SPFA queue so
  // negative cycles are detected in ALL components (including components disconnected from 0).
  std::vector<double> dist(n, 0.0);
  std::vector<size_t> depth(n, 0);
  std::vector<int> parent(n, -1);
  std::vector<bool> in_queue(n, true);
  std::queue<int> q;
  for (size_t i = 0; i < n; ++i) q.push(static_cast<int>(i));

  auto extractCycle = [&](int start) {
    if (!negative_cycle_nodes) return;
    int cur = start;
    for (size_t step = 0; step < n && cur >= 0; ++step) {
      cur = parent[static_cast<size_t>(cur)];
    }
    if (cur < 0) return;
    std::vector<int> cyc;
    const int anchor = cur;
    do {
      cyc.push_back(cur);
      cur = parent[static_cast<size_t>(cur)];
    } while (cur >= 0 && cur != anchor && cyc.size() <= n);
    std::reverse(cyc.begin(), cyc.end());
    *negative_cycle_nodes = std::move(cyc);
  };

  while (!q.empty()) {
    const int u = q.front();
    q.pop();
    in_queue[static_cast<size_t>(u)] = false;
    const double du = dist[static_cast<size_t>(u)];
    for (const auto& [v, w] : adj[static_cast<size_t>(u)]) {
      const double cand = du + w;
      if (cand < dist[static_cast<size_t>(v)] - kEps) {
        parent[static_cast<size_t>(v)] = u;
        const size_t next_depth = depth[static_cast<size_t>(u)] + 1;
        if (next_depth >= n) {
          extractCycle(v);
          return false;
        }
        dist[static_cast<size_t>(v)] = cand;
        depth[static_cast<size_t>(v)] = next_depth;
        if (!in_queue[static_cast<size_t>(v)]) {
          q.push(v);
          in_queue[static_cast<size_t>(v)] = true;
        }
      }
    }
  }

  // Gauge normalization per undirected connected component:
  // - Component containing node 0 is shifted by -dist[0] so offsets[0] == 0.0.
  // - Any unanchored component (no path to/from 0) is shifted by its median potential so
  //   free components remain well-centered and gauge-invariant.
  std::vector<std::vector<int>> uadj(n);
  for (size_t u = 0; u < n; ++u) {
    for (const auto& [v, _] : adj[u]) {
      uadj[u].push_back(v);
      uadj[static_cast<size_t>(v)].push_back(static_cast<int>(u));
    }
  }
  std::vector<bool> vis(n, false);
  for (size_t root = 0; root < n; ++root) {
    if (vis[root]) continue;
    std::vector<int> comp;
    std::queue<int> bfs;
    vis[root] = true;
    bfs.push(static_cast<int>(root));
    bool has_zero = (root == 0);
    while (!bfs.empty()) {
      const int u = bfs.front();
      bfs.pop();
      comp.push_back(u);
      for (int v : uadj[static_cast<size_t>(u)]) {
        if (!vis[static_cast<size_t>(v)]) {
          vis[static_cast<size_t>(v)] = true;
          if (v == 0) has_zero = true;
          bfs.push(v);
        }
      }
    }
    double shift = 0.0;
    if (has_zero) {
      shift = dist[0];
    } else if (!comp.empty()) {
      std::vector<double> vals;
      vals.reserve(comp.size());
      for (int u : comp) vals.push_back(dist[static_cast<size_t>(u)]);
      const size_t mid = vals.size() / 2;
      std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
      shift = vals[mid];
    }
    for (int u : comp) dist[static_cast<size_t>(u)] -= shift;
  }
  dist[0] = 0.0;
  offsets = std::move(dist);
  return true;
}

bool detail::solveBoundedDifferenceConstraints(int num_vars,
                                               const std::vector<SkewConstraint>& constraints,
                                               const std::vector<double>& lb,
                                               const std::vector<double>& ub,
                                               std::vector<double>& offsets) {
  if (num_vars < 0 || lb.size() != static_cast<size_t>(num_vars) + 1 ||
      ub.size() != static_cast<size_t>(num_vars) + 1) {
    offsets.clear();
    return false;
  }
  for (size_t i = 1; i < lb.size(); ++i) {
    if (!std::isfinite(lb[i]) || !std::isfinite(ub[i])) {
      offsets.clear();
      return false;
    }
  }
  return solveDifferenceConstraintsWithWitness(num_vars, constraints, lb, ub, offsets, nullptr);
}

void detail::projectTnsOptimalInFeasiblePolytope(int num_vars,
                                                 const std::vector<SkewConstraint>& edges,
                                                 const std::vector<double>& lb,
                                                 const std::vector<double>& ub,
                                                 const std::vector<SetupEndpointCheck>& checks,
                                                 std::vector<double>& x) {
  if (num_vars <= 0 || x.size() != static_cast<size_t>(num_vars) + 1 ||
      lb.size() != x.size() || ub.size() != x.size()) {
    return;
  }
  const size_t n = static_cast<size_t>(num_vars) + 1;
  std::vector<std::vector<std::pair<int, double>>> in_edges(n);
  std::vector<std::vector<std::pair<int, double>>> out_edges(n);
  for (const auto& e : edges) {
    if (e.from == e.to || e.from < 0 || e.from > num_vars || e.to < 0 || e.to > num_vars) continue;
    in_edges[static_cast<size_t>(e.to)].emplace_back(e.from, e.weight);
    out_edges[static_cast<size_t>(e.from)].emplace_back(e.to, e.weight);
  }

  // Group setup checks by endpoint so each endpoint contributes its worst deficit EXACTLY ONCE.
  std::unordered_map<uint32_t, size_t> ep_index;
  std::vector<std::vector<const SetupEndpointCheck*>> ep_checks;
  for (const auto& ch : checks) {
    if (ch.lv == ch.cv) continue;
    if (ch.lv < 0 || ch.lv > num_vars || ch.cv < 0 || ch.cv > num_vars) continue;
    auto [it, inserted] = ep_index.emplace(ch.endpoint_id, ep_checks.size());
    if (inserted) ep_checks.emplace_back();
    ep_checks[it->second].push_back(&ch);
  }
  std::vector<std::vector<size_t>> var_eps(n);
  for (size_t eid = 0; eid < ep_checks.size(); ++eid) {
    for (const auto* ch : ep_checks[eid]) {
      if (ch->lv > 0) var_eps[static_cast<size_t>(ch->lv)].push_back(eid);
      if (ch->cv > 0) var_eps[static_cast<size_t>(ch->cv)].push_back(eid);
    }
  }
  for (auto& vec : var_eps) {
    std::sort(vec.begin(), vec.end());
    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
  }

  // Tiny L1 tie-breaker weight (1e-4) strictly dominated by any real endpoint TNS improvement
  // while collapsing neutral/unconstrained shifts straight to 0.0 (Phase B + Phase C combined!).
  constexpr double kL1Eps = 1e-4;
  constexpr double kInf = std::numeric_limits<double>::infinity();
  struct EpPiece {
    double other_min = kInf;
    double inc_min = kInf;  // slack at t=0 for checks with cv == i (+t)
    double dec_min = kInf;  // slack at t=0 for checks with lv == i (-t)
  };
  std::vector<EpPiece> pieces;
  std::vector<double> cands;

  for (int pass = 0; pass < 60; ++pass) {
    double max_move = 0.0;
    for (int i = 1; i <= num_vars; ++i) {
      double lo_i = lb[static_cast<size_t>(i)];
      double hi_i = ub[static_cast<size_t>(i)];
      for (const auto& [u, w] : in_edges[static_cast<size_t>(i)]) {
        hi_i = std::min(hi_i, x[static_cast<size_t>(u)] + w);
      }
      for (const auto& [v, w] : out_edges[static_cast<size_t>(i)]) {
        lo_i = std::max(lo_i, x[static_cast<size_t>(v)] - w);
      }
      if (lo_i > hi_i + 1e-14) continue;
      if (lo_i > hi_i) lo_i = hi_i = 0.5 * (lo_i + hi_i);

      const auto& inc_eps = var_eps[static_cast<size_t>(i)];
      if (inc_eps.empty()) {
        const double nv = std::clamp(0.0, lo_i, hi_i);
        max_move = std::max(max_move, std::abs(nv - x[static_cast<size_t>(i)]));
        x[static_cast<size_t>(i)] = nv;
        continue;
      }

      pieces.clear();
      pieces.reserve(inc_eps.size());
      cands.clear();
      cands.reserve(inc_eps.size() * 2 + 4);
      if (std::isfinite(lo_i)) cands.push_back(lo_i);
      if (std::isfinite(hi_i)) cands.push_back(hi_i);
      cands.push_back(std::clamp(0.0, lo_i, hi_i));
      cands.push_back(std::clamp(x[static_cast<size_t>(i)], lo_i, hi_i));

      for (size_t eid : inc_eps) {
        EpPiece p;
        for (const auto* ch : ep_checks[eid]) {
          if (ch->cv == i && ch->lv != i) {
            const double base = ch->slack0 - x[static_cast<size_t>(ch->lv)];
            p.inc_min = std::min(p.inc_min, base);
          } else if (ch->lv == i && ch->cv != i) {
            const double base = ch->slack0 + x[static_cast<size_t>(ch->cv)];
            p.dec_min = std::min(p.dec_min, base);
          } else {
            const double cur_s =
                ch->slack0 + x[static_cast<size_t>(ch->cv)] - x[static_cast<size_t>(ch->lv)];
            p.other_min = std::min(p.other_min, cur_s);
          }
        }
        pieces.push_back(p);
        if (std::isfinite(p.inc_min)) {
          cands.push_back(std::clamp(-p.inc_min, lo_i, hi_i));
          if (std::isfinite(p.other_min)) {
            cands.push_back(std::clamp(p.other_min - p.inc_min, lo_i, hi_i));
          }
        }
        if (std::isfinite(p.dec_min)) {
          cands.push_back(std::clamp(p.dec_min, lo_i, hi_i));
          if (std::isfinite(p.other_min)) {
            cands.push_back(std::clamp(p.dec_min - p.other_min, lo_i, hi_i));
          }
        }
        if (std::isfinite(p.inc_min) && std::isfinite(p.dec_min)) {
          cands.push_back(std::clamp(0.5 * (p.dec_min - p.inc_min), lo_i, hi_i));
        }
      }

      std::sort(cands.begin(), cands.end());
      cands.erase(std::unique(cands.begin(), cands.end(),
                              [](double a, double b) { return std::abs(a - b) <= 1e-15; }),
                  cands.end());

      auto evalObj = [&](double t) -> double {
        double obj = kL1Eps * std::abs(t);
        for (const auto& p : pieces) {
          double s = p.other_min;
          if (std::isfinite(p.inc_min)) s = std::min(s, p.inc_min + t);
          if (std::isfinite(p.dec_min)) s = std::min(s, p.dec_min - t);
          if (s < 0.0) obj += -s;
        }
        return obj;
      };

      double best_t = std::clamp(x[static_cast<size_t>(i)], lo_i, hi_i);
      double best_obj = evalObj(best_t);
      for (double t : cands) {
        if (!std::isfinite(t)) continue;
        const double obj = evalObj(t);
        if (obj < best_obj - 1e-15 ||
            (std::abs(obj - best_obj) <= 1e-15 && std::abs(t) < std::abs(best_t) - 1e-15)) {
          best_obj = obj;
          best_t = t;
        }
      }
      max_move = std::max(max_move, std::abs(best_t - x[static_cast<size_t>(i)]));
      x[static_cast<size_t>(i)] = best_t;
    }
    if (max_move < 0.5e-12) break;
  }
}

static PreCtsUsefulSkewResult planPreCtsUsefulSkewImpl(
    ieco::EcoSession& session,
    const PreCtsUsefulSkewOptions& opts,
    const std::unordered_set<ieco::PinId>& forced_split_ff_clks,
    std::vector<ieco::PinId>* witness_split_candidates_out) {
  const auto t0 = std::chrono::steady_clock::now();
  PreCtsUsefulSkewResult res;
  if (witness_split_candidates_out) witness_split_candidates_out->clear();
  auto& design = session.design();
  auto& timing = session.timing();
  if (!design.isAttached() || !timing.isAttached()) return res;

  timing.clearClockLatencyOffsets();
  timing.updateIncremental();
  timing.ensureRequiredsReady();
  const auto init_m = timing.globalMetrics();
  res.setup_wns_before_s = init_m.setup_wns;
  res.setup_wns_projected_s = init_m.setup_wns;
  res.unconstrained_wns_s = init_m.setup_wns;
  res.hold_wns_before_s = init_m.hold_wns;
  if (!(init_m.setup_wns < -static_cast<float>(opts.min_wns_gain_s))) {
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return res;
  }

  // RAII guard: never leave virtual Pre-CTS clock latency offsets dirty in OpenSTA.
  struct LatencyOffsetGuard {
    ieco::TimingView& tv;
    bool dirty = false;
    ~LatencyOffsetGuard() {
      if (dirty) {
        tv.clearClockLatencyOffsets();
        tv.updateIncremental();
      }
    }
  } latency_guard{timing, false};

  const auto late_ends = timing.findPathEnds(ieco::CornerMode::kLate, opts.max_late_endpoints);
  const auto early_ends = timing.findPathEnds(ieco::CornerMode::kEarly, opts.max_early_endpoints);
  if (late_ends.empty()) {
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return res;
  }

  auto isAsyncResetTerm = [](std::string_view tn) -> bool {
    return tn == "RN" || tn == "SN" || tn == "R" || tn == "S" || tn == "CDN" || tn == "SDN" ||
           tn == "CD" || tn == "SD" || tn == "CLR" || tn == "PRE" || tn == "RST" || tn == "SET";
  };

  auto isMovableLeafFf = [&](ieco::InstId inst) -> bool {
    if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || !design.isInstSequential(inst)) {
      return false;
    }
    const ieco::MasterId mid = design.instMaster(inst);
    return mid != ieco::kInvalidId && isMovableCore(design, timing, inst, mid) &&
           !timing.isMasterClockGating(mid);
  };

  const double clk_period = std::max(1e-10, static_cast<double>(timing.primaryClockPeriod()));
  // Graph-derived permissible skew bounds (zero 0.10T / 0.48T artificial caps!):
  // When no explicit caller bound is specified, allow full single-cycle non-wrap physical range
  // (0.90 * T_clk) and let the real timing graph, I/O boundaries, hold checks, and endpoint-TNS +
  // L1 projection govern exact pull/push magnitudes.
  const double period_pull = (opts.max_pull_period_ratio > 0.0)
                                 ? std::min(opts.max_pull_period_ratio, 0.95) * clk_period
                                 : 0.90 * clk_period;
  const double period_push = (opts.max_push_period_ratio > 0.0)
                                 ? std::min(opts.max_push_period_ratio, 0.95) * clk_period
                                 : 0.90 * clk_period;
  const double max_pull = (opts.max_early_pull_s > 0.0)
                              ? std::min(opts.max_early_pull_s, period_pull)
                              : period_pull;
  const double max_push = (opts.max_late_push_s > 0.0)
                              ? std::min(opts.max_late_push_s, period_push)
                              : period_push;
  const double hold_guard = std::max(0.0, static_cast<double>(opts.hold_margin_s));
  const double ocv_hold = std::max(1.0, opts.ocv_hold_factor);

  const bool all_late_covered = (late_ends.size() < opts.max_late_endpoints);
  const bool all_early_covered = (early_ends.size() < opts.max_early_endpoints);
  // findPathEnds returns worst-first paths: any path NOT in early_ends/late_ends has
  // slack >= the tail path's slack! Use that floor so already-covered pairwise hold/setup
  // paths don't falsely lock unary lb_i/ub_i to 0!
  double uncovered_early_floor = -std::numeric_limits<double>::infinity();
  if (!all_early_covered && !early_ends.empty() && std::isfinite(early_ends.back().slack_s)) {
    uncovered_early_floor = static_cast<double>(early_ends.back().slack_s);
  }
  double uncovered_late_floor = -std::numeric_limits<double>::infinity();
  if (!all_late_covered && !late_ends.empty() && std::isfinite(late_ends.back().slack_s)) {
    uncovered_late_floor = static_cast<double>(late_ends.back().slack_s);
  }

  // Build Liberty cell-candidate table once for density-independent Tier-1 zero-area hold rescue.
  opt::CellCandidates pre_cands;
  pre_cands.build(design, timing, opts.respect_dont_use);

  // Support all movable clock domains; cross-domain (CDC) endpoints are locked to 0.
  // Hierarchical ICG partitioning (x_i = z_g + y_i, zero 8/64 FF-count cutoffs!):
  // All non-split FFs behind an ICG share compact trunk variable z_g, while witness-selected
  // conflicting FFs in `forced_split_ff_clks` get individual residual variables y_i.
  std::unordered_map<ieco::PinId, int> clk_to_var;
  std::unordered_map<ieco::InstId, int> icg_to_var;
  std::vector<ieco::PinId> var_to_clk{ieco::kInvalidId};  // representative pin for location
  std::vector<ieco::PinId> var_icg_ck{ieco::kInvalidId};  // ICG/CK pin if variable is an ICG group
  std::vector<std::vector<ieco::PinId>> var_group_clks{{}};
  std::vector<ieco::NetId> var_clk_root{ieco::kInvalidId};
  std::vector<bool> cdc_locked{true};
  std::vector<double> base_lb{0.0};
  std::vector<double> base_ub{0.0};
  std::vector<double> uncovered_out_late{std::numeric_limits<double>::infinity()};
  std::vector<double> uncovered_in_late{std::numeric_limits<double>::infinity()};

  auto initVarBounds = [&](int idx,
                           const std::unordered_set<ieco::PinId>& covered_late,
                           const std::unordered_set<ieco::PinId>& covered_early,
                           const std::unordered_set<ieco::PinId>& covered_late_launches,
                           const std::unordered_set<ieco::PinId>& covered_early_launches,
                           bool use_current_pin_slacks) {
    double lb_i = -max_pull;
    double ub_i = max_push;
    double unc_out = std::numeric_limits<double>::infinity();
    double unc_in = std::numeric_limits<double>::infinity();

    if (use_current_pin_slacks) {
      // If this variable represents an ICG group, guard uncovered ICG enable/control input pins
      // (E/TE) so shifting the ICG never violates off-list clock-gating setup or hold checks.
      const ieco::PinId icg_ck = var_icg_ck[static_cast<size_t>(idx)];
      if (icg_ck != ieco::kInvalidId && design.isPinAlive(icg_ck)) {
        const ieco::InstId icg_inst = design.pinInst(icg_ck);
        if (icg_inst != ieco::kInvalidId && design.isInstAlive(icg_inst)) {
          for (ieco::PinId p : design.instPins(icg_inst)) {
            if (p == icg_ck || !design.isPinAlive(p) ||
                design.pinNet(p) == ieco::kInvalidId || design.pinDir(p) != ieco::PinDir::kInput) {
              continue;
            }
            if (!all_early_covered && !covered_early.count(p)) {
              const float es = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
              if (std::isfinite(es)) {
                const double eff_es = std::max(static_cast<double>(es), uncovered_early_floor);
                ub_i = std::min(ub_i, std::max(0.0, (eff_es - hold_guard) / ocv_hold));
              }
            }
            if (!all_late_covered && !covered_late.count(p)) {
              const float ls = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
              if (std::isfinite(ls)) {
                unc_in = std::min(unc_in, std::max(static_cast<double>(ls), uncovered_late_floor));
              }
            }
          }
        }
      }
      for (ieco::PinId ck : var_group_clks[static_cast<size_t>(idx)]) {
        const ieco::InstId ff = design.pinInst(ck);
        if (ff == ieco::kInvalidId || !design.isInstAlive(ff)) continue;
        for (ieco::PinId p : design.instPins(ff)) {
          if (p == ck || !design.isPinAlive(p) || design.pinNet(p) == ieco::kInvalidId) continue;
          if (design.pinDir(p) == ieco::PinDir::kInput) {
            const auto tn = design.pinTermName(p);
            if (isAsyncResetTerm(tn)) {
              const float rem_es = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
              if (std::isfinite(rem_es)) {
                ub_i = std::min(ub_i, std::max(0.0, (static_cast<double>(rem_es) - hold_guard) / ocv_hold));
              } else {
                const ieco::NetId rn = design.pinNet(p);
                const ieco::PinId rdrv = design.netDriverPin(rn);
                if (rdrv != ieco::kInvalidId && !design.pinIsIoPort(rdrv)) ub_i = 0.0;
              }
              continue;
            }
            if (!all_early_covered && !covered_early.count(p)) {
              const float es = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
              if (std::isfinite(es)) {
                const double eff_es = std::max(static_cast<double>(es), uncovered_early_floor);
                ub_i = std::min(ub_i, std::max(0.0, (eff_es - hold_guard) / ocv_hold));
              }
            }
            if (!all_late_covered && !covered_late.count(p)) {
              const float ls = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
              if (std::isfinite(ls)) {
                unc_in = std::min(unc_in, std::max(static_cast<double>(ls), uncovered_late_floor));
              }
            }
          } else if (design.pinDir(p) == ieco::PinDir::kOutput) {
            // CRITICAL (active launch expansion): if output Q is already the launch pin of a
            // path covered in early_ends/late_ends, its pinWorstSlack reflects that ALREADY-MODELED
            // pairwise edge; any UNCOVERED path leaving Q has slack >= uncovered_*_floor!
            if (!all_early_covered) {
              const float out_es = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
              if (std::isfinite(out_es)) {
                const double eff_out_es = covered_early_launches.count(p)
                                              ? uncovered_early_floor
                                              : std::max(static_cast<double>(out_es), uncovered_early_floor);
                if (std::isfinite(eff_out_es)) {
                  const double pull_allow =
                      std::max(0.0, (eff_out_es - hold_guard) / ocv_hold);
                  lb_i = std::max(lb_i, -pull_allow);
                }
              }
            }
            if (!all_late_covered) {
              const float out_ls = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
              if (std::isfinite(out_ls)) {
                const double eff_out_ls = covered_late_launches.count(p)
                                              ? uncovered_late_floor
                                              : std::max(static_cast<double>(out_ls), uncovered_late_floor);
                if (std::isfinite(eff_out_ls)) {
                  unc_out = std::min(unc_out, eff_out_ls);
                }
              }
            }
          }
        }
      }
    }
    base_lb[static_cast<size_t>(idx)] = std::min(0.0, lb_i);
    base_ub[static_cast<size_t>(idx)] = std::max(0.0, ub_i);
    uncovered_out_late[static_cast<size_t>(idx)] = unc_out;
    uncovered_in_late[static_cast<size_t>(idx)] = unc_in;
  };

  auto findUpstreamIcgDriver = [&](ieco::PinId clk_pin) -> ieco::InstId {
    ieco::PinId cur = clk_pin;
    for (int hop = 0; hop < 32 && cur != ieco::kInvalidId && design.isPinAlive(cur); ++hop) {
      const ieco::NetId n = design.pinNet(cur);
      if (n == ieco::kInvalidId || !design.isNetAlive(n)) break;
      const ieco::PinId drv = design.netDriverPin(n);
      if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || design.pinIsIoPort(drv)) break;
      const ieco::InstId di = design.pinInst(drv);
      if (di == ieco::kInvalidId || !design.isInstAlive(di)) break;
      const ieco::MasterId mid = design.instMaster(di);
      if (timing.isMasterClockGating(mid)) return di;
      if (!timing.isMasterBuffer(mid) && !timing.isMasterInverter(mid)) break;
      ieco::PinId next_in = ieco::kInvalidId;
      for (ieco::PinId ip : design.instPins(di)) {
        if (design.isPinAlive(ip) && design.pinDir(ip) == ieco::PinDir::kInput) {
          next_in = ip;
          break;
        }
      }
      cur = next_in;
    }
    return ieco::kInvalidId;
  };

  // Seed split FF clock pins ONLY for direct intra-ICG failing pairs (li != ci behind the same
  // ICG, which would otherwise collapse into a 1-edge alias self-loop) + witness-requested splits.
  // Zero 8/64 FF-count thresholds: any ICG of cardinality >= 2 stays compactly coupled until a
  // real timing conflict or negative-cycle witness identifies specific conflicting FF(s)!
  std::unordered_set<ieco::PinId> active_split_ff_clks = forced_split_ff_clks;
  {
    std::unordered_map<ieco::InstId, std::pair<ieco::PinId, ieco::InstId>> ff_icg_cache;
    auto upstreamIcgOfFf = [&](ieco::InstId inst) -> std::pair<ieco::PinId, ieco::InstId> {
      if (inst == ieco::kInvalidId || !isMovableLeafFf(inst)) {
        return {ieco::kInvalidId, ieco::kInvalidId};
      }
      auto it = ff_icg_cache.find(inst);
      if (it != ff_icg_cache.end()) return it->second;
      const ieco::PinId ck = findClockPinOfInst(design, timing, inst);
      const ieco::InstId icg =
          (ck != ieco::kInvalidId && design.isPinAlive(ck)) ? findUpstreamIcgDriver(ck) : ieco::kInvalidId;
      ff_icg_cache.emplace(inst, std::pair{ck, icg});
      return {ck, icg};
    };
    for (const auto& pe : late_ends) {
      if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s) || pe.slack_s >= 0.0f) continue;
      const ieco::InstId li = design.pinInst(pe.path_pins.front());
      const ieco::InstId ci = design.pinInst(pe.endpoint_pin);
      if (li == ieco::kInvalidId || ci == ieco::kInvalidId || li == ci) continue;
      const auto [lck, licg] = upstreamIcgOfFf(li);
      const auto [cck, cicg] = upstreamIcgOfFf(ci);
      if (licg != ieco::kInvalidId && licg == cicg) {
        if (lck != ieco::kInvalidId) active_split_ff_clks.insert(lck);
        if (cck != ieco::kInvalidId) active_split_ff_clks.insert(cck);
      }
    }
  }

  auto getOrCreateIcgVar = [&](ieco::InstId icg) -> int {
    auto iit = icg_to_var.find(icg);
    if (iit != icg_to_var.end()) return iit->second;
    if (icg == ieco::kInvalidId || !design.isInstAlive(icg)) {
      icg_to_var.emplace(icg, 0);
      return 0;
    }
    const ieco::MasterId mid = design.instMaster(icg);
    if (mid == ieco::kInvalidId || !isMovableCore(design, timing, icg, mid) ||
        !timing.isMasterClockGating(mid)) {
      icg_to_var.emplace(icg, 0);
      return 0;
    }
    const ieco::PinId icg_ck = findClockPinOfInst(design, timing, icg);
    if (icg_ck == ieco::kInvalidId || !design.isPinAlive(icg_ck)) {
      icg_to_var.emplace(icg, 0);
      return 0;
    }
    const ieco::NetId root = traceClockRootNet(design, timing, icg_ck);
    if (root == ieco::kInvalidId) {
      icg_to_var.emplace(icg, 0);
      return 0;
    }
    // BFS downstream through the ICG's gated clock cone (no fanout cap).
    std::vector<ieco::NetId> work;
    for (ieco::PinId op : design.instPins(icg)) {
      if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
      const ieco::NetId on = design.pinNet(op);
      if (on != ieco::kInvalidId && design.isNetAlive(on)) work.push_back(on);
    }
    std::unordered_set<ieco::NetId> visited_nets;
    std::unordered_set<ieco::PinId> seen_clks;
    std::vector<ieco::PinId> group_clks;
    bool any_immovable = false;
    while (!work.empty() && !any_immovable) {
      const ieco::NetId nid = work.back();
      work.pop_back();
      if (!visited_nets.insert(nid).second) continue;
      const ieco::PinId drv = design.netDriverPin(nid);
      for (ieco::PinId np : design.netPins(nid)) {
        if (!design.isPinAlive(np) || np == drv) continue;
        if (design.pinIsIoPort(np)) {
          any_immovable = true;
          break;
        }
        const ieco::InstId load_inst = design.pinInst(np);
        if (load_inst == ieco::kInvalidId || !design.isInstAlive(load_inst)) {
          any_immovable = true;
          break;
        }
        const ieco::MasterId lmid = design.instMaster(load_inst);
        if (isMovableLeafFf(load_inst)) {
          if (!active_split_ff_clks.count(np) && seen_clks.insert(np).second) {
            group_clks.push_back(np);
          }
        } else if (isMovableCore(design, timing, load_inst, lmid) && !timing.isMasterClockGating(lmid) &&
                   (timing.isMasterBuffer(lmid) || timing.isMasterInverter(lmid))) {
          for (ieco::PinId op : design.instPins(load_inst)) {
            if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
            const ieco::NetId on = design.pinNet(op);
            if (on != ieco::kInvalidId && design.isNetAlive(on)) work.push_back(on);
          }
        } else {
          any_immovable = true;
          break;
        }
      }
    }
    if (any_immovable || group_clks.empty()) {
      icg_to_var.emplace(icg, 0);
      clk_to_var.emplace(icg_ck, 0);
      return 0;
    }
    const int idx = static_cast<int>(var_to_clk.size());
    icg_to_var.emplace(icg, idx);
    clk_to_var.emplace(icg_ck, idx);
    for (ieco::PinId gck : group_clks) clk_to_var.emplace(gck, idx);
    var_to_clk.push_back(icg_ck);
    var_icg_ck.push_back(icg_ck);
    var_group_clks.push_back(std::move(group_clks));
    var_clk_root.push_back(root);
    cdc_locked.push_back(false);
    base_lb.push_back(-max_pull);
    base_ub.push_back(max_push);
    uncovered_out_late.push_back(std::numeric_limits<double>::infinity());
    uncovered_in_late.push_back(std::numeric_limits<double>::infinity());
    return idx;
  };

  auto getVar = [&](ieco::InstId inst) -> int {
    if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) {
      return 0;
    }
    // Check clock-gating BEFORE isInstSequential: DesignView::isInstSequential is false for ICGs!
    const ieco::MasterId mid = design.instMaster(inst);
    if (mid != ieco::kInvalidId && timing.isMasterClockGating(mid)) {
      const int iv = getOrCreateIcgVar(inst);
      return (iv > 0) ? iv : 0;
    }
    if (!isMovableLeafFf(inst)) return 0;
    const ieco::PinId ck = findClockPinOfInst(design, timing, inst);
    if (ck == ieco::kInvalidId || !design.isPinAlive(ck)) return 0;
    auto it = clk_to_var.find(ck);
    if (it != clk_to_var.end()) return it->second;
    const ieco::NetId root = traceClockRootNet(design, timing, ck);
    if (root == ieco::kInvalidId) return 0;

    // If this specific FF clock pin was witness-split from its upstream ICG, allocate an
    // independent residual variable y_i while keeping the rest of its ICG cone coupled in z_g!
    if (!active_split_ff_clks.count(ck)) {
      const ieco::InstId icg = findUpstreamIcgDriver(ck);
      if (icg != ieco::kInvalidId) {
        const int iv = getOrCreateIcgVar(icg);
        if (iv > 0) {
          clk_to_var.emplace(ck, iv);
          return iv;
        }
      }
    }

    const int idx = static_cast<int>(var_to_clk.size());
    clk_to_var.emplace(ck, idx);
    var_to_clk.push_back(ck);
    var_icg_ck.push_back(ieco::kInvalidId);
    var_group_clks.push_back({ck});
    var_clk_root.push_back(root);
    cdc_locked.push_back(false);
    base_lb.push_back(-max_pull);
    base_ub.push_back(max_push);
    uncovered_out_late.push_back(std::numeric_limits<double>::infinity());
    uncovered_in_late.push_back(std::numeric_limits<double>::infinity());
    return idx;
  };

  auto pairKey = [](int lv, int cv) -> uint64_t {
    return (static_cast<uint64_t>(static_cast<uint32_t>(lv)) << 32) |
           static_cast<uint32_t>(cv);
  };
  std::unordered_map<uint64_t, double> setup_edges_map;
  std::unordered_map<uint64_t, double> hold_edges_map;
  std::unordered_map<uint64_t, double> hold_edge_repair_setup;
  std::unordered_map<uint64_t, double> hold_edge_za_rescue;
  std::unordered_map<uint64_t, std::pair<ieco::PinId, ieco::PinId>> setup_edge_pins;
  std::unordered_map<uint64_t, std::pair<ieco::PinId, ieco::PinId>> hold_edge_pins;
  std::unordered_map<ieco::PinId, uint32_t> endpoint_to_id;
  std::unordered_map<uint64_t, size_t> ep_pair_to_check_idx;
  std::vector<detail::SetupEndpointCheck> endpoint_checks;
  double self_loop_wns_floor = 0.0;
  std::unordered_set<ieco::PinId> covered_late_endpoints;
  std::unordered_set<ieco::PinId> covered_early_endpoints;
  std::unordered_set<ieco::PinId> covered_late_launches;
  std::unordered_set<ieco::PinId> covered_early_launches;
  setup_edges_map.reserve(late_ends.size() * 2);
  hold_edges_map.reserve(early_ends.size() * 2);
  hold_edge_repair_setup.reserve(early_ends.size() * 2);
  hold_edge_za_rescue.reserve(early_ends.size() * 2);

  const double pre_repair_deficit = std::max(0.0, opts.max_repairable_hold_deficit_s);
  auto computePrePathRepairSetup = [&](const ieco::PathEndSummary& pe) -> double {
    if (pe.path_pins.size() < 2) return -std::numeric_limits<double>::infinity();
    const ieco::PinId lpin = pe.path_pins.front();
    const ieco::PinId cpin = pe.endpoint_pin;
    double best = -std::numeric_limits<double>::infinity();
    if (!design.pinIsIoPort(cpin) && !isAsyncResetTerm(design.pinTermName(cpin))) {
      const ieco::InstId ci = design.pinInst(cpin);
      if (ci != ieco::kInvalidId && design.isInstAlive(ci) && !design.isInstDontTouch(ci) &&
          !timing.isMasterClockGating(design.instMaster(ci))) {
        const float cls = timing.pinWorstSlack(cpin, ieco::CornerMode::kLate);
        if (std::isfinite(cls)) best = std::max(best, static_cast<double>(cls));
      }
    }
    if (pe.path_pins.size() >= 3 && !design.pinIsIoPort(lpin)) {
      const ieco::InstId li = design.pinInst(lpin);
      if (li != ieco::kInvalidId && design.isInstAlive(li) && !design.isInstDontTouch(li) &&
          design.isInstSequential(li) && !timing.isMasterClockGating(design.instMaster(li))) {
        const float lls = timing.pinWorstSlack(lpin, ieco::CornerMode::kLate);
        if (std::isfinite(lls)) best = std::max(best, static_cast<double>(lls));
      }
    }
    return best;
  };
  // Tier-1 density-independent zero-area Liberty hold rescue capacity: inspects launch FF and
  // immediate combinational driver for strictly non-widening slower-VT/downsize equivalents.
  auto estimateZeroAreaHoldRescue = [&](const ieco::PathEndSummary& pe) -> double {
    if (pe.path_pins.size() < 2) return 0.0;
    double total_za = 0.0;
    const ieco::InstId cap_inst =
        (!design.pinIsIoPort(pe.endpoint_pin) && design.isPinAlive(pe.endpoint_pin))
            ? design.pinInst(pe.endpoint_pin)
            : ieco::kInvalidId;
    std::array<ieco::InstId, 2> probe_insts{ieco::kInvalidId, ieco::kInvalidId};
    size_t n_probe = 0;
    if (!design.pinIsIoPort(pe.path_pins.front()) && design.isPinAlive(pe.path_pins.front())) {
      probe_insts[n_probe++] = design.pinInst(pe.path_pins.front());
    }
    const ieco::NetId ep_net = design.pinNet(pe.endpoint_pin);
    if (ep_net != ieco::kInvalidId && design.isNetAlive(ep_net) &&
        !design.isClockNet(ep_net) && !timing.isClockNet(ep_net)) {
      const ieco::PinId dp = design.netDriverPin(ep_net);
      if (dp != ieco::kInvalidId && !design.pinIsIoPort(dp)) {
        const ieco::InstId di = design.pinInst(dp);
        if (di != ieco::kInvalidId && (n_probe == 0 || di != probe_insts[0])) {
          probe_insts[n_probe++] = di;
        }
      }
    }
    for (size_t idx = 0; idx < n_probe; ++idx) {
      const ieco::InstId inst = probe_insts[idx];
      if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) continue;
      const bool is_seq = design.isInstSequential(inst);
      if (is_seq && inst == cap_inst && idx > 0) continue;
      const ieco::MasterId cur_m = design.instMaster(inst);
      if (cur_m == ieco::kInvalidId || !isMovableCore(design, timing, inst, cur_m) ||
          timing.isMasterClockGating(cur_m)) {
        continue;
      }
      const float cur_r = timing.masterDriveResistance(cur_m, ieco::CornerMode::kLate);
      const auto cur_sz = design.masterSize(cur_m);
      if (!std::isfinite(cur_r) || cur_r <= 0.0f) continue;

      double min_out_late = std::numeric_limits<double>::infinity();
      double out_cap_f = 0.0;
      bool safe_in = true;
      for (ieco::PinId ip : design.instPins(inst)) {
        if (!design.isPinAlive(ip) || timing.isClockPin(ip)) continue;
        const ieco::NetId pn = design.pinNet(ip);
        if (pn == ieco::kInvalidId || !design.isNetAlive(pn)) continue;
        if (design.isClockNet(pn) || timing.isClockNet(pn)) continue;
        if (design.pinDir(ip) == ieco::PinDir::kOutput) {
          const float nc = timing.netTotalCap(pn, ieco::CornerMode::kLate);
          if (std::isfinite(nc) && nc > 0.0f) out_cap_f = std::max(out_cap_f, static_cast<double>(nc));
          for (ieco::PinId np : design.netPins(pn)) {
            if (!design.isPinAlive(np) || np == ip) continue;
            const float ls = timing.pinWorstSlack(np, ieco::CornerMode::kLate);
            if (std::isfinite(ls)) min_out_late = std::min(min_out_late, static_cast<double>(ls));
          }
        } else if (is_seq) {
          const float dls = timing.pinWorstSlack(ip, ieco::CornerMode::kLate);
          if (std::isfinite(dls) && static_cast<double>(dls) < 50e-12) safe_in = false;
        }
      }
      if (!safe_in || !std::isfinite(min_out_late) || min_out_late < 60e-12 || out_cap_f <= 0.0) {
        continue;
      }
      float max_slow_r = cur_r;
      for (ieco::MasterId mid : pre_cands.downsizeCandidates(cur_m, false, 6)) {
        if (mid == cur_m || !isSkewCoreMaster(design, timing, mid)) continue;
        const auto sz = design.masterSize(mid);
        if (sz.w <= 0 || sz.w > cur_sz.w || sz.h != cur_sz.h) continue;
        const float mc = timing.masterMaxCap(mid);
        if (std::isfinite(mc) && mc > 0.0f && static_cast<double>(mc) < out_cap_f * 1.15) continue;
        const float r = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
        if (std::isfinite(r) && r > max_slow_r) max_slow_r = r;
      }
      if (max_slow_r > cur_r * 1.15f) {
        // Conservative physical early-delay gain from drive resistance increase: ~0.35 * dR * C_load,
        // capped by half of available outgoing late slack so setup never regresses.
        const double est_early_gain = 0.35 * static_cast<double>(max_slow_r - cur_r) * out_cap_f;
        const double slack_cap = std::max(0.0, 0.35 * (min_out_late - 40e-12));
        total_za += std::min({est_early_gain, slack_cap, 45e-12});
      }
    }
    return std::min(total_za, 60e-12);
  };
  auto recordHoldRepairSetup = [&](int lv, int cv, double rsetup, double za_rescue) {
    if (lv == 0 && cv == 0) return;
    if (lv == cv) return;
    const uint64_t k = pairKey(lv, cv);
    auto it = hold_edge_repair_setup.find(k);
    if (it == hold_edge_repair_setup.end()) hold_edge_repair_setup.emplace(k, rsetup);
    else it->second = std::min(it->second, rsetup);
    auto zit = hold_edge_za_rescue.find(k);
    if (zit == hold_edge_za_rescue.end()) hold_edge_za_rescue.emplace(k, za_rescue);
    else zit->second = std::min(zit->second, za_rescue);
  };
  auto preHoldEdgeFloor = [&](uint64_t k, double slack0) -> double {
    if (slack0 < 0.0) return hold_guard;
    double za_def = 0.0;
    if (auto zit = hold_edge_za_rescue.find(k); zit != hold_edge_za_rescue.end()) {
      za_def = std::max(0.0, zit->second);
    }
    double buf_def = 0.0;
    if (pre_repair_deficit > 0.0) {
      auto it = hold_edge_repair_setup.find(k);
      if (it != hold_edge_repair_setup.end() && std::isfinite(it->second) && it->second >= 140e-12) {
        buf_def = std::min(pre_repair_deficit, std::max(0.0, 0.40 * (it->second - 80e-12)));
      }
    }
    return hold_guard - std::max(za_def, buf_def);
  };

  auto clockPinOfInst = [&](ieco::InstId inst) -> ieco::PinId {
    if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) return ieco::kInvalidId;
    return findClockPinOfInst(design, timing, inst);
  };

  auto recordEndpointCheck = [&](ieco::PinId ep_pin, int lv, int cv, double zero_skew_slack) {
    if (ep_pin == ieco::kInvalidId) return;
    auto [ep_it, ep_ins] = endpoint_to_id.emplace(ep_pin, static_cast<uint32_t>(endpoint_to_id.size()));
    const uint32_t eid = ep_it->second;
    const uint64_t ep_key =
        (static_cast<uint64_t>(eid) << 36) ^ (static_cast<uint64_t>(static_cast<uint32_t>(lv)) << 18) ^
        static_cast<uint64_t>(static_cast<uint32_t>(cv));
    auto cit = ep_pair_to_check_idx.find(ep_key);
    if (cit == ep_pair_to_check_idx.end()) {
      ep_pair_to_check_idx.emplace(ep_key, endpoint_checks.size());
      endpoint_checks.push_back({eid, lv, cv, zero_skew_slack});
    } else if (zero_skew_slack < endpoint_checks[cit->second].slack0 - 1e-12) {
      endpoint_checks[cit->second].slack0 = zero_skew_slack;
    }
  };

  auto recordPath = [&](std::unordered_map<uint64_t, double>& table,
                        std::unordered_map<uint64_t, std::pair<ieco::PinId, ieco::PinId>>& pins_table,
                        int lv, int cv, ieco::PinId lck, ieco::PinId cck,
                        double zero_skew_slack) -> bool {
    if (lv == 0 && cv == 0) return false;
    if (lv == cv) return false;
    if (lv > 0 && cv > 0 && var_clk_root[static_cast<size_t>(lv)] != var_clk_root[static_cast<size_t>(cv)]) {
      cdc_locked[static_cast<size_t>(lv)] = true;
      cdc_locked[static_cast<size_t>(cv)] = true;
      return false;
    }
    const uint64_t k = pairKey(lv, cv);
    auto it = table.find(k);
    if (it == table.end()) {
      table.emplace(k, zero_skew_slack);
      pins_table[k] = {lck, cck};
      return true;
    }
    if (zero_skew_slack < it->second - 1e-12) {
      it->second = zero_skew_slack;
      pins_table[k] = {lck, cck};
      return true;
    }
    return false;
  };

  for (const auto& pe : late_ends) {
    if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s)) continue;
    covered_late_endpoints.insert(pe.endpoint_pin);
    covered_late_launches.insert(pe.path_pins.front());
    const ieco::InstId li = design.pinInst(pe.path_pins.front());
    const ieco::InstId ci = design.pinInst(pe.endpoint_pin);
    const int lv = getVar(li);
    const int cv = getVar(ci);
    if (li != ieco::kInvalidId && li == ci) {
      self_loop_wns_floor = std::min(self_loop_wns_floor, static_cast<double>(pe.slack_s));
    }
    recordEndpointCheck(pe.endpoint_pin, lv, cv, static_cast<double>(pe.slack_s));
    recordPath(setup_edges_map, setup_edge_pins, lv, cv, clockPinOfInst(li), clockPinOfInst(ci),
               static_cast<double>(pe.slack_s));
  }
  for (const auto& pe : early_ends) {
    if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s)) continue;
    covered_early_endpoints.insert(pe.endpoint_pin);
    covered_early_launches.insert(pe.path_pins.front());
    const ieco::InstId li = design.pinInst(pe.path_pins.front());
    const ieco::InstId ci = design.pinInst(pe.endpoint_pin);
    const int lv = getVar(li);
    const int cv = getVar(ci);
    recordPath(hold_edges_map, hold_edge_pins, lv, cv, clockPinOfInst(li), clockPinOfInst(ci),
               static_cast<double>(pe.slack_s));
    recordHoldRepairSetup(lv, cv, computePrePathRepairSetup(pe), estimateZeroAreaHoldRescue(pe));
  }

  for (int i = 1; i < static_cast<int>(var_to_clk.size()); ++i) {
    initVarBounds(i, covered_late_endpoints, covered_early_endpoints,
                  covered_late_launches, covered_early_launches,
                  /*use_current_pin_slacks=*/true);
  }

  if (var_to_clk.size() <= 1 || setup_edges_map.empty()) {
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return res;
  }

  // Solve + endpoint-TNS projection + OpenSTA cutting-plane separation loop.
  constexpr int kMaxCuttingRounds = 128;
  std::vector<double> best_verified_x;
  std::vector<ieco::PinId> best_verified_icg_cks;
  std::vector<std::vector<ieco::PinId>> best_verified_groups;
  double best_verified_wns = static_cast<double>(init_m.setup_wns);
  double best_verified_tns = static_cast<double>(init_m.setup_tns);
  double best_verified_hold = static_cast<double>(init_m.hold_wns);
  double best_unconstrained_wns = static_cast<double>(init_m.setup_wns);
  std::vector<int> last_limiting_cycle;
  int cutting_rounds_used = 0;
  int added_setup_cuts = 0;
  int added_hold_cuts = 0;

  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const int32_t cell_dbu = std::max<int32_t>(1, static_cast<int32_t>(std::llround(25.0 * dbu)));
  auto cellKey = [](int32_t gx, int32_t gy) -> int64_t {
    return (static_cast<int64_t>(gx) << 32) ^ static_cast<uint32_t>(gy);
  };

  for (int round = 0; round < kMaxCuttingRounds; ++round) {
    cutting_rounds_used = round + 1;
    const int num_vars = static_cast<int>(var_to_clk.size()) - 1;

    auto buildSystem = [&](double target_wns, bool relax_immovable, double donor_alpha,
                           std::vector<detail::SkewConstraint>& edges,
                           std::vector<double>& lb, std::vector<double>& ub) {
      lb = base_lb;
      ub = base_ub;
      const double cur_wns = static_cast<double>(init_m.setup_wns);
      for (int i = 1; i <= num_vars; ++i) {
        if (cdc_locked[static_cast<size_t>(i)]) {
          lb[static_cast<size_t>(i)] = 0.0;
          ub[static_cast<size_t>(i)] = 0.0;
          continue;
        }
        const double ref = relax_immovable ? cur_wns : target_wns;
        if (std::isfinite(uncovered_out_late[static_cast<size_t>(i)])) {
          ub[static_cast<size_t>(i)] = std::min(
              ub[static_cast<size_t>(i)],
              std::max(0.0, (uncovered_out_late[static_cast<size_t>(i)] - ref) * 0.90));
        }
        if (std::isfinite(uncovered_in_late[static_cast<size_t>(i)])) {
          lb[static_cast<size_t>(i)] = std::max(
              lb[static_cast<size_t>(i)],
              -std::max(0.0, (uncovered_in_late[static_cast<size_t>(i)] - ref) * 0.90));
        }
      }
      edges.clear();
      edges.reserve(setup_edges_map.size() + hold_edges_map.size());
      const double a = std::clamp(donor_alpha, 0.0, 1.0);
      for (const auto& [k, slack0] : setup_edges_map) {
        const int lv = static_cast<int>(k >> 32);
        const int cv = static_cast<int>(k & 0xffffffffu);
        const bool immovable =
            (lv == 0 || lb[static_cast<size_t>(lv)] > -5e-12) &&
            (cv == 0 || ub[static_cast<size_t>(cv)] < 5e-12);
        double path_target = target_wns;
        if (relax_immovable && immovable) {
          path_target = cur_wns;
        } else if (slack0 > target_wns) {
          // Continuous WNS/TNS Pareto parameterization (zero hardcoded small_tns / -15ps cutoffs!):
          // a = 0.0 strictly preserves baseline TNS on secondary paths; a = 1.0 is pure min-WNS.
          const double tns_floor =
              (slack0 >= 0.0) ? (a * target_wns) : (slack0 - a * (slack0 - target_wns));
          path_target = std::max(target_wns, tns_floor);
        }
        edges.push_back({cv, lv, slack0 - path_target});
      }
      for (const auto& [k, slack0] : hold_edges_map) {
        const int lv = static_cast<int>(k >> 32);
        const int cv = static_cast<int>(k & 0xffffffffu);
        const double ef = preHoldEdgeFloor(k, slack0);
        const double allowance = std::max(0.0, slack0 - ef);
        edges.push_back({lv, cv, allowance / ocv_hold});
      }
    };

    auto projectAndSmooth = [&](std::vector<double>& x,
                                const std::vector<detail::SkewConstraint>& edges,
                                const std::vector<double>& lb,
                                const std::vector<double>& ub) {
      // Exact convex endpoint-TNS + L1 minimization inside the WNS-feasible polytope (Phase B + C).
      detail::projectTnsOptimalInFeasiblePolytope(num_vars, edges, lb, ub, endpoint_checks, x);

      // Gentle spatial smoothness ONLY among already-nonzero non-critical FFs.
      const size_t n = static_cast<size_t>(num_vars) + 1;
      std::vector<std::vector<std::pair<int, double>>> in_edges(n), out_edges(n);
      for (const auto& e : edges) {
        if (e.from == e.to) continue;
        in_edges[static_cast<size_t>(e.to)].emplace_back(e.from, e.weight);
        out_edges[static_cast<size_t>(e.from)].emplace_back(e.to, e.weight);
      }
      std::vector<ieco::PointDbu> locs(n);
      std::unordered_map<int64_t, std::vector<int>> grid;
      grid.reserve(n);
      for (int i = 1; i <= num_vars; ++i) {
        if (std::abs(x[static_cast<size_t>(i)]) < 1e-12) continue;
        locs[static_cast<size_t>(i)] = design.pinLocation(var_to_clk[static_cast<size_t>(i)]);
        grid[cellKey(locs[static_cast<size_t>(i)].x / cell_dbu,
                     locs[static_cast<size_t>(i)].y / cell_dbu)]
            .push_back(i);
      }
      const double w_sm = std::clamp(opts.smooth_weight, 0.0, 0.25);
      if (w_sm > 0.0 && !grid.empty()) {
        std::vector<std::vector<int>> spatial_nbrs(n);
        for (int i = 1; i <= num_vars; ++i) {
          if (std::abs(x[static_cast<size_t>(i)]) < 1e-12) continue;
          const auto p = locs[static_cast<size_t>(i)];
          const int32_t gx = p.x / cell_dbu;
          const int32_t gy = p.y / cell_dbu;
          std::vector<std::pair<int64_t, int>> cands;
          for (int32_t dx = -1; dx <= 1; ++dx) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
              auto it = grid.find(cellKey(gx + dx, gy + dy));
              if (it == grid.end()) continue;
              for (int j : it->second) {
                if (j == i) continue;
                const int64_t dist =
                    std::llabs(static_cast<int64_t>(p.x) - locs[static_cast<size_t>(j)].x) +
                    std::llabs(static_cast<int64_t>(p.y) - locs[static_cast<size_t>(j)].y);
                if (dist <= static_cast<int64_t>(cell_dbu)) cands.emplace_back(dist, j);
              }
            }
          }
          if (cands.size() > 12) {
            std::nth_element(cands.begin(), cands.begin() + 12, cands.end());
            cands.resize(12);
          }
          spatial_nbrs[static_cast<size_t>(i)].reserve(cands.size());
          for (const auto& [_, j] : cands) spatial_nbrs[static_cast<size_t>(i)].push_back(j);
        }
        std::vector<bool> var_is_critical(n, false);
        for (const auto& [k, slack0] : setup_edges_map) {
          if (slack0 < 0.0) {
            const int lv = static_cast<int>(k >> 32);
            const int cv = static_cast<int>(k & 0xffffffffu);
            if (lv > 0 && static_cast<size_t>(lv) < n) var_is_critical[static_cast<size_t>(lv)] = true;
            if (cv > 0 && static_cast<size_t>(cv) < n) var_is_critical[static_cast<size_t>(cv)] = true;
          }
        }
        for (int pass = 0; pass < 6; ++pass) {
          double max_move = 0.0;
          for (int i = 1; i <= num_vars; ++i) {
            if (var_is_critical[static_cast<size_t>(i)]) continue;
            if (std::abs(x[static_cast<size_t>(i)]) < 1e-12) continue;
            const auto& nbrs = spatial_nbrs[static_cast<size_t>(i)];
            if (nbrs.empty()) continue;
            double lo_i = lb[static_cast<size_t>(i)];
            double hi_i = ub[static_cast<size_t>(i)];
            for (const auto& [u, w] : in_edges[static_cast<size_t>(i)]) {
              hi_i = std::min(hi_i, x[static_cast<size_t>(u)] + w);
            }
            for (const auto& [v, w] : out_edges[static_cast<size_t>(i)]) {
              lo_i = std::max(lo_i, x[static_cast<size_t>(v)] - w);
            }
            if (lo_i > hi_i + 1e-14) continue;
            if (lo_i > hi_i) lo_i = hi_i = 0.5 * (lo_i + hi_i);
            double sum = 0.0;
            for (int j : nbrs) sum += x[static_cast<size_t>(j)];
            const double target_i = (w_sm * (sum / static_cast<double>(nbrs.size()))) / (1.0 + w_sm);
            const double next_val = std::clamp(target_i, lo_i, hi_i);
            max_move = std::max(max_move, std::abs(next_val - x[static_cast<size_t>(i)]));
            x[static_cast<size_t>(i)] = next_val;
          }
          if (max_move < 0.5e-12) break;
        }
      }
      for (int i = 1; i <= num_vars; ++i) {
        if (std::abs(x[static_cast<size_t>(i)]) >= 4e-12) continue;
        double lo_i = lb[static_cast<size_t>(i)];
        double hi_i = ub[static_cast<size_t>(i)];
        for (const auto& [u, w] : in_edges[static_cast<size_t>(i)]) {
          hi_i = std::min(hi_i, x[static_cast<size_t>(u)] + w);
        }
        for (const auto& [v, w] : out_edges[static_cast<size_t>(i)]) {
          lo_i = std::max(lo_i, x[static_cast<size_t>(v)] - w);
        }
        if (lo_i <= 0.0 && 0.0 <= hi_i) x[static_cast<size_t>(i)] = 0.0;
      }
    };

    double cand_target = static_cast<double>(init_m.setup_wns);
    bool used_relax = false;
    std::vector<double> cand_x;
    std::vector<detail::SkewConstraint> cand_edges;
    std::vector<double> cand_lb, cand_ub;

    auto runBinarySearch = [&](bool relax_immovable, double donor_alpha, double hi_limit,
                               double& out_target, std::vector<double>& out_x,
                               std::vector<detail::SkewConstraint>& out_edges,
                               std::vector<double>& out_lb, std::vector<double>& out_ub,
                               std::vector<int>* fail_cycle_out) -> bool {
      double lo = static_cast<double>(init_m.setup_wns);
      double hi = hi_limit;
      std::vector<double> sol_x, sol_lb, sol_ub;
      std::vector<detail::SkewConstraint> sol_edges;
      std::vector<int> last_cyc;
      for (int iter = 0; iter < 18; ++iter) {
        const double mid = 0.5 * (lo + hi);
        std::vector<detail::SkewConstraint> edges;
        std::vector<double> lb, ub, trial_x;
        std::vector<int> cyc;
        buildSystem(mid, relax_immovable, donor_alpha, edges, lb, ub);
        if (detail::solveDifferenceConstraintsWithWitness(num_vars, edges, lb, ub, trial_x, &cyc)) {
          lo = mid;
          sol_x = std::move(trial_x);
          sol_edges = std::move(edges);
          sol_lb = std::move(lb);
          sol_ub = std::move(ub);
        } else {
          hi = mid;
          if (!cyc.empty()) last_cyc = std::move(cyc);
        }
      }
      if (fail_cycle_out && !last_cyc.empty()) *fail_cycle_out = std::move(last_cyc);
      if (!sol_x.empty() && lo > out_target + opts.min_wns_gain_s) {
        out_target = lo;
        out_x = std::move(sol_x);
        out_edges = std::move(sol_edges);
        out_lb = std::move(sol_lb);
        out_ub = std::move(sol_ub);
        return true;
      }
      return false;
    };

    // Start with balanced donor_alpha = 0.25 (projectTnsOptimalInFeasiblePolytope immediately
    // recovers TNS inside the WNS-optimal polytope; if OpenSTA still sees TNS excess, Pareto
    // bisection below lowers donor_alpha toward 0.0 instead of discarding the WNS win!).
    std::vector<int> round_fail_cycle;
    if (runBinarySearch(/*relax_immovable=*/false, /*donor_alpha=*/0.25, 0.0,
                        cand_target, cand_x, cand_edges, cand_lb, cand_ub, &round_fail_cycle)) {
      used_relax = false;
    } else if (runBinarySearch(/*relax_immovable=*/true, /*donor_alpha=*/0.25, 0.0,
                               cand_target, cand_x, cand_edges, cand_lb, cand_ub, &round_fail_cycle)) {
      used_relax = true;
    }
    if (!round_fail_cycle.empty()) last_limiting_cycle = std::move(round_fail_cycle);
    if (cand_x.empty() || cand_target <= static_cast<double>(init_m.setup_wns) + opts.min_wns_gain_s) {
      break;
    }

    projectAndSmooth(cand_x, cand_edges, cand_lb, cand_ub);

    // Helper: evaluate any candidate offset vector in OpenSTA, check hold + TNS + setup gates.
    const double hold_floor = std::min(0.0, static_cast<double>(init_m.hold_wns)) - 2e-12;
    const double tns_floor =
        static_cast<double>(init_m.setup_tns) - 0.05 * std::abs(static_cast<double>(init_m.setup_tns)) - 50e-12;
    const double min_relax_tns_gain =
        std::max(0.05 * std::abs(static_cast<double>(init_m.setup_tns)), 250e-12);

    struct EvalSummary {
      ieco::TimingMetrics m{};
      std::vector<ieco::PathEndSummary> late;
      std::vector<ieco::PathEndSummary> early;
      size_t nonzero_pins = 0;
      bool hold_ok = false;
      bool tns_ok = false;
      bool setup_ok = false;
    };
    auto evaluateInOpenSta = [&](const std::vector<double>& x_vec, bool relax_flag) -> EvalSummary {
      EvalSummary ev;
      timing.clearClockLatencyOffsets();
      std::vector<std::pair<ieco::PinId, float>> batch_offsets;
      batch_offsets.reserve(static_cast<size_t>(num_vars));
      for (int i = 1; i <= num_vars; ++i) {
        if (std::abs(x_vec[static_cast<size_t>(i)]) >= 1e-13) {
          const float off_f = static_cast<float>(x_vec[static_cast<size_t>(i)]);
          if (var_icg_ck[static_cast<size_t>(i)] != ieco::kInvalidId) {
            batch_offsets.emplace_back(var_icg_ck[static_cast<size_t>(i)], off_f);
          }
          for (ieco::PinId gck : var_group_clks[static_cast<size_t>(i)]) {
            batch_offsets.emplace_back(gck, off_f);
          }
        }
      }
      ev.nonzero_pins = batch_offsets.size();
      if (!batch_offsets.empty()) {
        timing.setClockLatencyOffsets(batch_offsets);
        latency_guard.dirty = true;
      }
      timing.updateIncremental();
      timing.ensureRequiredsReady();
      ev.m = timing.globalMetrics();
      ev.late = timing.findPathEnds(ieco::CornerMode::kLate, 4096);
      ev.early = timing.findPathEnds(ieco::CornerMode::kEarly, 4096);
      auto getOff = [&](int v) -> double {
        return (v > 0 && static_cast<size_t>(v) < x_vec.size()) ? x_vec[static_cast<size_t>(v)] : 0.0;
      };
      ev.hold_ok = static_cast<double>(ev.m.hold_wns) >= hold_floor;
      if (!ev.hold_ok &&
          static_cast<double>(ev.m.hold_wns) >= hold_floor - std::max(pre_repair_deficit, 60e-12) - 2e-12) {
        std::unordered_set<ieco::PinId> borrowed_hold_eps;
        bool all_repairable = true;
        for (const auto& pe : ev.early) {
          if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s)) continue;
          if (static_cast<double>(pe.slack_s) >= hold_floor) continue;
          const int lv = getVar(design.pinInst(pe.path_pins.front()));
          const int cv = getVar(design.pinInst(pe.endpoint_pin));
          const double hold0 = static_cast<double>(pe.slack_s) + (getOff(cv) - getOff(lv));
          if (static_cast<double>(pe.slack_s) >= hold0 - 2e-12) continue;
          if (hold0 < 0.0) { all_repairable = false; break; }
          const double za_cap = estimateZeroAreaHoldRescue(pe);
          const double def = std::max(0.0, hold_floor - static_cast<double>(pe.slack_s));
          bool ep_ok = (za_cap >= def + 2e-12);
          if (!ep_ok && pre_repair_deficit > 0.0) {
            const double rsetup = computePrePathRepairSetup(pe);
            ep_ok = detail::skewHoldLaunchRepairable(static_cast<float>(hold0), pe.slack_s,
                                                     static_cast<float>(rsetup), 0.0f,
                                                     static_cast<float>(pre_repair_deficit));
          }
          if (!ep_ok) {
            all_repairable = false;
            break;
          }
          borrowed_hold_eps.insert(pe.endpoint_pin);
        }
        const size_t max_borrowed_eps = std::max<size_t>(64u, static_cast<size_t>(num_vars) / 8u);
        ev.hold_ok = all_repairable && borrowed_hold_eps.size() <= max_borrowed_eps;
      }
      ev.tns_ok = static_cast<double>(ev.m.setup_tns) >= tns_floor;
      ev.setup_ok =
          (!relax_flag && ev.tns_ok &&
           static_cast<double>(ev.m.setup_wns) > static_cast<double>(init_m.setup_wns) + opts.min_wns_gain_s) ||
          (relax_flag && static_cast<double>(ev.m.setup_wns) >= static_cast<double>(init_m.setup_wns) - 2e-12 &&
           static_cast<double>(ev.m.setup_tns) > static_cast<double>(init_m.setup_tns) + min_relax_tns_gain);
      return ev;
    };

    auto ev = evaluateInOpenSta(cand_x, used_relax);
    if (ev.hold_ok && static_cast<double>(ev.m.setup_wns) > best_unconstrained_wns + 1e-12) {
      best_unconstrained_wns = static_cast<double>(ev.m.setup_wns);
    }

    auto recordBest = [&](const std::vector<double>& x_vec, const ieco::TimingMetrics& m) {
      if (best_verified_x.empty() ||
          static_cast<double>(m.setup_wns) > best_verified_wns + 1e-12 ||
          (std::abs(static_cast<double>(m.setup_wns) - best_verified_wns) <= 1e-12 &&
           static_cast<double>(m.setup_tns) > best_verified_tns + 1e-12)) {
        best_verified_x = x_vec;
        best_verified_icg_cks = var_icg_ck;
        best_verified_groups = var_group_clks;
        best_verified_wns = static_cast<double>(m.setup_wns);
        best_verified_tns = static_cast<double>(m.setup_tns);
        best_verified_hold = static_cast<double>(m.hold_wns);
      }
    };

    if (ev.hold_ok && ev.setup_ok) {
      recordBest(cand_x, ev.m);
    } else if (ev.hold_ok && !used_relax && !ev.tns_ok &&
               static_cast<double>(ev.m.setup_wns) > best_verified_wns + opts.min_wns_gain_s) {
      // Exact WNS/TNS Pareto rescue (prevents rejecting large WNS wins on tight TNS boundaries):
      // Instead of throwing away the entire WNS-optimal region when an arbitrary point overshoots
      // tns_floor, bisect donor_alpha toward 0.0 with exact endpoint-TNS projection to recover the
      // maximum verified WNS that stays >= tns_floor!
      double lo_a = 0.0, hi_a = 0.25;
      for (int pstep = 0; pstep < 4; ++pstep) {
        const double try_a = (pstep == 0) ? 0.0 : 0.5 * (lo_a + hi_a);
        double p_target = static_cast<double>(init_m.setup_wns);
        std::vector<double> p_x, p_lb, p_ub;
        std::vector<detail::SkewConstraint> p_edges;
        if (!runBinarySearch(/*relax_immovable=*/false, try_a, 0.0,
                             p_target, p_x, p_edges, p_lb, p_ub, nullptr)) {
          if (pstep == 0) lo_a = 0.0;
          else lo_a = try_a;
          continue;
        }
        projectAndSmooth(p_x, p_edges, p_lb, p_ub);
        auto pev = evaluateInOpenSta(p_x, false);
        if (pev.hold_ok && pev.setup_ok) {
          recordBest(p_x, pev.m);
          lo_a = try_a;
        } else if (!pev.tns_ok) {
          hi_a = try_a;
        } else {
          lo_a = try_a;
        }
      }
    }

    const auto getOffset = [&](int v) -> double {
      return (v > 0 && static_cast<size_t>(v) < cand_x.size()) ? cand_x[static_cast<size_t>(v)] : 0.0;
    };
    int round_setup_cuts = 0;
    int round_hold_cuts = 0;
    for (const auto& pe : ev.late) {
      if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s)) continue;
      const ieco::InstId li = design.pinInst(pe.path_pins.front());
      const ieco::InstId ci = design.pinInst(pe.endpoint_pin);
      const int lv = getVar(li);
      const int cv = getVar(ci);
      const double slack0 = static_cast<double>(pe.slack_s) - (getOffset(cv) - getOffset(lv));
      // Record endpoint check for TNS accuracy even above cand_target!
      if (static_cast<double>(pe.slack_s) < 0.0) {
        recordEndpointCheck(pe.endpoint_pin, lv, cv, slack0);
      }
      if (static_cast<double>(pe.slack_s) >= cand_target - 3e-12) continue;
      if (recordPath(setup_edges_map, setup_edge_pins, lv, cv, clockPinOfInst(li), clockPinOfInst(ci),
                     slack0)) {
        ++round_setup_cuts;
        ++added_setup_cuts;
      }
    }
    for (const auto& pe : ev.early) {
      if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s)) continue;
      const ieco::InstId li = design.pinInst(pe.path_pins.front());
      const ieco::InstId ci = design.pinInst(pe.endpoint_pin);
      const int lv = getVar(li);
      const int cv = getVar(ci);
      const double hold0 = static_cast<double>(pe.slack_s) + (getOffset(cv) - getOffset(lv));
      recordHoldRepairSetup(lv, cv, computePrePathRepairSetup(pe), estimateZeroAreaHoldRescue(pe));
      const double ef = preHoldEdgeFloor(pairKey(lv, cv), hold0);
      if (static_cast<double>(pe.slack_s) >= ef - 2e-12) continue;
      if (recordPath(hold_edges_map, hold_edge_pins, lv, cv, clockPinOfInst(li), clockPinOfInst(ci),
                     hold0)) {
        ++round_hold_cuts;
        ++added_hold_cuts;
      }
    }
    std::clog << "[iECO-PRECTS-USKEW-R] round=" << round
              << " target=" << (cand_target * 1e12) << "ps"
              << " actual_wns=" << (ev.m.setup_wns * 1e12f) << "ps"
              << " actual_tns=" << (ev.m.setup_tns * 1e9f) << "ns"
              << " actual_hold=" << (ev.m.hold_wns * 1e12f) << "ps"
              << " nonzero=" << ev.nonzero_pins
              << " ok=" << (ev.setup_ok ? 1 : 0) << "/" << (ev.hold_ok ? 1 : 0)
              << " new_cuts=" << round_setup_cuts << "/" << round_hold_cuts << "\n";

    if (round_setup_cuts + round_hold_cuts == 0 ||
        (!best_verified_x.empty() && cand_target - best_verified_wns <= 1e-12)) {
      break;
    }
  }

  // Negative-cycle-witness ICG partition discovery (zero 8/64 FF-count thresholds!):
  // If any coupled ICG vertex on `last_limiting_cycle` has distinct physical pins on its
  // incoming vs outgoing cycle edges (alias-induced conflict!), export ONLY those conflicting
  // FF clock pins for selective splitting in the outer column-generation loop.
  if (witness_split_candidates_out && !last_limiting_cycle.empty() &&
      best_verified_wns < -2e-12) {
    std::unordered_set<ieco::PinId> to_split;
    const size_t csz = last_limiting_cycle.size();
    for (size_t idx = 0; idx < csz; ++idx) {
      const int v = last_limiting_cycle[idx];
      if (v <= 0 || static_cast<size_t>(v) >= var_icg_ck.size()) continue;
      if (var_icg_ck[static_cast<size_t>(v)] == ieco::kInvalidId ||
          var_group_clks[static_cast<size_t>(v)].size() < 2u) {
        continue;
      }
      const int u = last_limiting_cycle[(idx + csz - 1) % csz];
      const int w = last_limiting_cycle[(idx + 1) % csz];
      auto pinOnEdgeForVar = [&](int a, int b, int target_var) -> ieco::PinId {
        // Setup edge is cv -> lv (so from=cv, to=lv); hold edge is lv -> cv (so from=lv, to=cv).
        if (auto sit = setup_edge_pins.find(pairKey(b, a)); sit != setup_edge_pins.end()) {
          return (target_var == b) ? sit->second.first : sit->second.second;
        }
        if (auto hit = hold_edge_pins.find(pairKey(a, b)); hit != hold_edge_pins.end()) {
          return (target_var == a) ? hit->second.first : hit->second.second;
        }
        return ieco::kInvalidId;
      };
      const ieco::PinId p_in = pinOnEdgeForVar(u, v, v);
      const ieco::PinId p_out = pinOnEdgeForVar(v, w, v);
      if (p_in != ieco::kInvalidId && p_out != ieco::kInvalidId && p_in != p_out) {
        if (p_in != var_icg_ck[static_cast<size_t>(v)] && !active_split_ff_clks.count(p_in)) {
          to_split.insert(p_in);
        }
        if (p_out != var_icg_ck[static_cast<size_t>(v)] && !active_split_ff_clks.count(p_out)) {
          to_split.insert(p_out);
        }
      }
    }
    witness_split_candidates_out->assign(to_split.begin(), to_split.end());
  }

  // Phase 2: WNS-Preserving Lexicographic Max-Min Peeling.
  const bool phase1_improved =
      !best_verified_x.empty() && best_verified_wns < -2e-12 &&
      best_verified_wns > static_cast<double>(init_m.setup_wns) + opts.min_wns_gain_s;
  const bool phase2_tns_fallback =
      best_verified_x.empty() && static_cast<double>(init_m.setup_wns) < -2e-12 &&
      static_cast<double>(init_m.setup_tns) < -50e-12;
  if (phase1_improved || phase2_tns_fallback) {
    const double phase1_wns =
        phase1_improved ? best_verified_wns : static_cast<double>(init_m.setup_wns);
    const double phase1_tns =
        phase1_improved ? best_verified_tns : static_cast<double>(init_m.setup_tns);
    if (phase2_tns_fallback) {
      best_verified_wns = phase1_wns;
      best_verified_tns = phase1_tns;
      best_verified_hold = static_cast<double>(init_m.hold_wns);
    }
    const double hold_floor = std::min(0.0, static_cast<double>(init_m.hold_wns)) - 2e-12;
    const double max_peel_span = std::max(0.25 * clk_period, 0.90 * (max_pull + max_push));
    const double min_phase2_tns_gain =
        std::max(0.05 * std::abs(phase1_tns), phase2_tns_fallback ? 20e-12 : 500e-12);

    for (int pround = 0; pround < 32; ++pround) {
      const int num_vars = static_cast<int>(var_to_clk.size()) - 1;
      std::unordered_map<uint64_t, double> peeled_floor;
      auto buildPeeledSystem = [&](double target_wns,
                                   std::vector<detail::SkewConstraint>& edges,
                                   std::vector<double>& lb, std::vector<double>& ub) {
        lb = base_lb;
        ub = base_ub;
        for (int i = 1; i <= num_vars; ++i) {
          if (cdc_locked[static_cast<size_t>(i)]) {
            lb[static_cast<size_t>(i)] = 0.0;
            ub[static_cast<size_t>(i)] = 0.0;
            continue;
          }
          if (std::isfinite(uncovered_out_late[static_cast<size_t>(i)])) {
            ub[static_cast<size_t>(i)] = std::min(
                ub[static_cast<size_t>(i)],
                std::max(0.0, (uncovered_out_late[static_cast<size_t>(i)] - phase1_wns) * 0.90));
          }
          if (std::isfinite(uncovered_in_late[static_cast<size_t>(i)])) {
            lb[static_cast<size_t>(i)] = std::max(
                lb[static_cast<size_t>(i)],
                -std::max(0.0, (uncovered_in_late[static_cast<size_t>(i)] - phase1_wns) * 0.90));
          }
        }
        edges.clear();
        edges.reserve(setup_edges_map.size() + hold_edges_map.size());
        for (const auto& [k, slack0] : setup_edges_map) {
          const int lv = static_cast<int>(k >> 32);
          const int cv = static_cast<int>(k & 0xffffffffu);
          double path_target = target_wns;
          auto pit = peeled_floor.find(k);
          if (pit != peeled_floor.end()) {
            path_target = pit->second;
          } else {
            const bool immovable =
                (lv == 0 || lb[static_cast<size_t>(lv)] > -5e-12) &&
                (cv == 0 || ub[static_cast<size_t>(cv)] < 5e-12);
            if (immovable) {
              path_target = phase1_wns;
            } else if (slack0 > target_wns) {
              const double tns_floor = (slack0 >= 0.0) ? 0.0 : slack0;
              path_target = std::max(target_wns, tns_floor);
            }
          }
          edges.push_back({cv, lv, slack0 - path_target});
        }
        for (const auto& [k, slack0] : hold_edges_map) {
          const int lv = static_cast<int>(k >> 32);
          const int cv = static_cast<int>(k & 0xffffffffu);
          const double ef = preHoldEdgeFloor(k, slack0);
          const double allowance = std::max(0.0, slack0 - ef);
          edges.push_back({lv, cv, allowance / ocv_hold});
        }
      };

      double peel_lo = phase1_wns;
      std::vector<double> peel_x(static_cast<size_t>(num_vars + 1), 0.0);
      for (size_t i = 1; i < std::min(peel_x.size(), best_verified_x.size()); ++i) {
        peel_x[i] = best_verified_x[i];
      }
      std::vector<detail::SkewConstraint> peel_edges;
      std::vector<double> peel_lb, peel_ub;
      bool peeled_any = false;
      for (int peel = 0; peel < 6 && peel_lo < -2e-12; ++peel) {
        const double peel_band = std::max(5e-12, 0.08 * std::abs(peel_lo));
        size_t newly_peeled = 0;
        size_t unpeeled_failing = 0;
        double worst_unpeeled = std::numeric_limits<double>::infinity();
        for (const auto& [k, slack0] : setup_edges_map) {
          if (peeled_floor.count(k)) continue;
          const int lv = static_cast<int>(k >> 32);
          const int cv = static_cast<int>(k & 0xffffffffu);
          const double achieved =
              slack0 + peel_x[static_cast<size_t>(cv)] - peel_x[static_cast<size_t>(lv)];
          worst_unpeeled = std::min(worst_unpeeled, achieved);
          if (achieved <= peel_lo + peel_band) {
            peeled_floor.emplace(k, std::max(phase1_wns, std::min(peel_lo, achieved)));
            ++newly_peeled;
          } else if (achieved < -1e-12) {
            ++unpeeled_failing;
          }
        }
        if (newly_peeled == 0) {
          if (peel == 0 && phase2_tns_fallback && unpeeled_failing > 0 &&
              std::isfinite(worst_unpeeled) && worst_unpeeled < -2e-12) {
            peel_lo = std::max(phase1_wns, worst_unpeeled);
          } else {
            break;
          }
        } else if (unpeeled_failing == 0) {
          break;
        }
        double plo = peel_lo;
        double phi = 0.0;
        std::vector<double> pbest, plb, pub;
        std::vector<detail::SkewConstraint> pedges;
        for (int iter = 0; iter < 16; ++iter) {
          const double mid = 0.5 * (plo + phi);
          std::vector<detail::SkewConstraint> edges;
          std::vector<double> lb, ub, trial_x;
          buildPeeledSystem(mid, edges, lb, ub);
          if (detail::solveDifferenceConstraintsWithWitness(num_vars, edges, lb, ub, trial_x)) {
            plo = mid;
            pbest = std::move(trial_x);
            pedges = std::move(edges);
            plb = std::move(lb);
            pub = std::move(ub);
          } else {
            phi = mid;
          }
        }
        if (pbest.empty() || plo <= peel_lo + 2e-12) break;
        double pmin = 0.0, pmax = 0.0;
        for (int i = 1; i <= num_vars; ++i) {
          pmin = std::min(pmin, pbest[static_cast<size_t>(i)]);
          pmax = std::max(pmax, pbest[static_cast<size_t>(i)]);
        }
        if (pmax - pmin > max_peel_span) break;
        peel_lo = plo;
        peel_x = std::move(pbest);
        peel_edges = std::move(pedges);
        peel_lb = std::move(plb);
        peel_ub = std::move(pub);
        peeled_any = true;
      }
      if (!peeled_any || peel_edges.empty()) break;

      detail::projectTnsOptimalInFeasiblePolytope(num_vars, peel_edges, peel_lb, peel_ub,
                                                  endpoint_checks, peel_x);
      const size_t pn = static_cast<size_t>(num_vars) + 1;
      std::vector<std::vector<std::pair<int, double>>> pin_edges(pn), pout_edges(pn);
      for (const auto& e : peel_edges) {
        if (e.from == e.to) continue;
        pin_edges[static_cast<size_t>(e.to)].emplace_back(e.from, e.weight);
        pout_edges[static_cast<size_t>(e.from)].emplace_back(e.to, e.weight);
      }
      for (int i = 1; i <= num_vars; ++i) {
        if (std::abs(peel_x[static_cast<size_t>(i)]) >= 4e-12) continue;
        double lo_i = peel_lb[static_cast<size_t>(i)];
        double hi_i = peel_ub[static_cast<size_t>(i)];
        for (const auto& [u, w] : pin_edges[static_cast<size_t>(i)]) {
          hi_i = std::min(hi_i, peel_x[static_cast<size_t>(u)] + w);
        }
        for (const auto& [v, w] : pout_edges[static_cast<size_t>(i)]) {
          lo_i = std::max(lo_i, peel_x[static_cast<size_t>(v)] - w);
        }
        if (lo_i <= 0.0 && 0.0 <= hi_i) peel_x[static_cast<size_t>(i)] = 0.0;
      }

      timing.clearClockLatencyOffsets();
      std::vector<std::pair<ieco::PinId, float>> pbatch;
      pbatch.reserve(static_cast<size_t>(num_vars));
      for (int i = 1; i <= num_vars; ++i) {
        if (std::abs(peel_x[static_cast<size_t>(i)]) >= 1e-13) {
          const float off_f = static_cast<float>(peel_x[static_cast<size_t>(i)]);
          if (var_icg_ck[static_cast<size_t>(i)] != ieco::kInvalidId) {
            pbatch.emplace_back(var_icg_ck[static_cast<size_t>(i)], off_f);
          }
          for (ieco::PinId gck : var_group_clks[static_cast<size_t>(i)]) {
            pbatch.emplace_back(gck, off_f);
          }
        }
      }
      if (!pbatch.empty()) {
        timing.setClockLatencyOffsets(pbatch);
        latency_guard.dirty = true;
      }
      timing.updateIncremental();
      timing.ensureRequiredsReady();
      const auto pm = timing.globalMetrics();

      const auto pcheck_late = timing.findPathEnds(ieco::CornerMode::kLate, 4096);
      const auto pcheck_early = timing.findPathEnds(ieco::CornerMode::kEarly, 4096);
      const auto pgetOff = [&](int v) -> double {
        return (v > 0 && static_cast<size_t>(v) < peel_x.size()) ? peel_x[static_cast<size_t>(v)] : 0.0;
      };
      bool phold_ok = static_cast<double>(pm.hold_wns) >= hold_floor;
      if (!phold_ok &&
          static_cast<double>(pm.hold_wns) >= hold_floor - std::max(pre_repair_deficit, 60e-12) - 2e-12) {
        std::unordered_set<ieco::PinId> borrowed_hold_eps;
        bool all_repairable = true;
        for (const auto& pe : pcheck_early) {
          if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s)) continue;
          if (static_cast<double>(pe.slack_s) >= hold_floor) continue;
          const int lv = getVar(design.pinInst(pe.path_pins.front()));
          const int cv = getVar(design.pinInst(pe.endpoint_pin));
          const double hold0 = static_cast<double>(pe.slack_s) + (pgetOff(cv) - pgetOff(lv));
          if (static_cast<double>(pe.slack_s) >= hold0 - 2e-12) continue;
          if (hold0 < 0.0) { all_repairable = false; break; }
          const double za_cap = estimateZeroAreaHoldRescue(pe);
          const double def = std::max(0.0, hold_floor - static_cast<double>(pe.slack_s));
          bool ep_ok = (za_cap >= def + 2e-12);
          if (!ep_ok && pre_repair_deficit > 0.0) {
            const double rsetup = computePrePathRepairSetup(pe);
            ep_ok = detail::skewHoldLaunchRepairable(static_cast<float>(hold0), pe.slack_s,
                                                     static_cast<float>(rsetup), 0.0f,
                                                     static_cast<float>(pre_repair_deficit));
          }
          if (!ep_ok) {
            all_repairable = false;
            break;
          }
          borrowed_hold_eps.insert(pe.endpoint_pin);
        }
        const size_t max_borrowed_eps = std::max<size_t>(64u, static_cast<size_t>(num_vars) / 8u);
        phold_ok = all_repairable && borrowed_hold_eps.size() <= max_borrowed_eps;
      }
      const bool pwns_ok = static_cast<double>(pm.setup_wns) >= phase1_wns - 1e-12;
      const bool ptns_ok = static_cast<double>(pm.setup_tns) > best_verified_tns + min_phase2_tns_gain ||
                           (static_cast<double>(pm.setup_wns) > best_verified_wns + 1e-12 &&
                            static_cast<double>(pm.setup_tns) >= best_verified_tns);
      if (phold_ok && pwns_ok && ptns_ok) {
        best_verified_x = peel_x;
        best_verified_icg_cks = var_icg_ck;
        best_verified_groups = var_group_clks;
        best_verified_wns = static_cast<double>(pm.setup_wns);
        best_verified_tns = static_cast<double>(pm.setup_tns);
        best_verified_hold = static_cast<double>(pm.hold_wns);
      }

      int psetup_cuts = 0, phold_cuts = 0;
      for (const auto& pe : pcheck_late) {
        if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s)) continue;
        const ieco::InstId li = design.pinInst(pe.path_pins.front());
        const ieco::InstId ci = design.pinInst(pe.endpoint_pin);
        const int lv = getVar(li);
        const int cv = getVar(ci);
        const double slack0 = static_cast<double>(pe.slack_s) - (pgetOff(cv) - pgetOff(lv));
        if (static_cast<double>(pe.slack_s) < 0.0) {
          recordEndpointCheck(pe.endpoint_pin, lv, cv, slack0);
        }
        if (static_cast<double>(pe.slack_s) >= peel_lo - 3e-12) continue;
        if (recordPath(setup_edges_map, setup_edge_pins, lv, cv, clockPinOfInst(li), clockPinOfInst(ci),
                       slack0)) {
          ++psetup_cuts;
          ++added_setup_cuts;
        }
      }
      for (const auto& pe : pcheck_early) {
        if (pe.path_pins.size() < 2 || !std::isfinite(pe.slack_s)) continue;
        const ieco::InstId li = design.pinInst(pe.path_pins.front());
        const ieco::InstId ci = design.pinInst(pe.endpoint_pin);
        const int lv = getVar(li);
        const int cv = getVar(ci);
        const double hold0 = static_cast<double>(pe.slack_s) + (pgetOff(cv) - pgetOff(lv));
        recordHoldRepairSetup(lv, cv, computePrePathRepairSetup(pe), estimateZeroAreaHoldRescue(pe));
        const double ef = preHoldEdgeFloor(pairKey(lv, cv), hold0);
        if (static_cast<double>(pe.slack_s) >= ef - 2e-12) continue;
        if (recordPath(hold_edges_map, hold_edge_pins, lv, cv, clockPinOfInst(li), clockPinOfInst(ci),
                       hold0)) {
          ++phold_cuts;
          ++added_hold_cuts;
        }
      }
      std::clog << "[iECO-PRECTS-USKEW-P2] round=" << pround
                << " target=" << (peel_lo * 1e12) << "ps"
                << " actual_wns=" << (pm.setup_wns * 1e12f) << "ps"
                << " actual_tns=" << (pm.setup_tns * 1e9f) << "ns"
                << " actual_hold=" << (pm.hold_wns * 1e12f) << "ps"
                << " nonzero=" << pbatch.size()
                << " ok=" << ((pwns_ok && ptns_ok) ? 1 : 0) << "/" << (phold_ok ? 1 : 0)
                << " new_cuts=" << psetup_cuts << "/" << phold_cuts << "\n";
      if (psetup_cuts + phold_cuts == 0) break;
    }
  }

  // True unboxed graph-theoretic setup+hold cycle-mean lower bound (±inf bounds, honoring genuine
  // self-loops!) and count limiting hold edges at the verified schedule.
  {
    const int num_vars = static_cast<int>(var_to_clk.size()) - 1;
    if (num_vars > 0 && !setup_edges_map.empty()) {
      double clo = static_cast<double>(init_m.setup_wns);
      double chi = std::min(0.0, self_loop_wns_floor);
      const std::vector<double> unb_lb(static_cast<size_t>(num_vars + 1),
                                       -std::numeric_limits<double>::infinity());
      const std::vector<double> unb_ub(static_cast<size_t>(num_vars + 1),
                                       std::numeric_limits<double>::infinity());
      std::vector<detail::SkewConstraint> cedges;
      cedges.reserve(setup_edges_map.size() + hold_edges_map.size());
      for (int iter = 0; iter < 16; ++iter) {
        const double mid = 0.5 * (clo + chi);
        cedges.clear();
        for (const auto& [k, slack0] : setup_edges_map) {
          const int lv = static_cast<int>(k >> 32);
          const int cv = static_cast<int>(k & 0xffffffffu);
          cedges.push_back({cv, lv, slack0 - mid});
        }
        for (const auto& [k, slack0] : hold_edges_map) {
          const int lv = static_cast<int>(k >> 32);
          const int cv = static_cast<int>(k & 0xffffffffu);
          const double ef = preHoldEdgeFloor(k, slack0);
          cedges.push_back({lv, cv, std::max(0.0, slack0 - ef) / ocv_hold});
        }
        std::vector<double> tmp_x;
        if (detail::solveDifferenceConstraintsWithWitness(num_vars, cedges, unb_lb, unb_ub, tmp_x)) {
          clo = mid;
        } else {
          chi = mid;
        }
      }
      res.cycle_lower_bound_wns_s = clo;
      if (!best_verified_x.empty()) {
        for (const auto& [k, slack0] : hold_edges_map) {
          const int lv = static_cast<int>(k >> 32);
          const int cv = static_cast<int>(k & 0xffffffffu);
          const double x_l =
              (lv > 0 && static_cast<size_t>(lv) < best_verified_x.size()) ? best_verified_x[static_cast<size_t>(lv)] : 0.0;
          const double x_c =
              (cv > 0 && static_cast<size_t>(cv) < best_verified_x.size()) ? best_verified_x[static_cast<size_t>(cv)] : 0.0;
          const double ef = preHoldEdgeFloor(k, slack0);
          const double achieved_h = slack0 - ocv_hold * (x_c - x_l);
          if (achieved_h <= ef + 5e-12) ++res.limiting_hold_edges;
        }
      }
    }
  }

  // Restore clean zero-offset OpenSTA state before returning.
  if (latency_guard.dirty) {
    timing.clearClockLatencyOffsets();
    timing.updateIncremental();
    latency_guard.dirty = false;
  }

  res.constrained_ffs = static_cast<uint32_t>(std::max<size_t>(0, var_to_clk.size() - 1));
  res.unconstrained_wns_s = best_unconstrained_wns;
  res.icg_splits = static_cast<uint32_t>(active_split_ff_clks.size());
  if (best_verified_x.empty()) {
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    std::clog << "[iECO-PRECTS-USKEW] no verified setup gain (wns="
              << (init_m.setup_wns * 1e12f) << "ps, unc_wns=" << (best_unconstrained_wns * 1e12)
              << "ps, ffs=" << res.constrained_ffs
              << ", rounds=" << cutting_rounds_used << ", cuts=" << added_setup_cuts
              << "/" << added_hold_cuts << ")\n";
    return res;
  }

  for (size_t i = 1; i < best_verified_x.size(); ++i) {
    const double off_s = best_verified_x[i];
    if (std::abs(off_s) < 1e-13) continue;
    auto emitPinOffset = [&](ieco::PinId ck) {
      if (ck == ieco::kInvalidId || !design.isPinAlive(ck)) return;
      const ieco::InstId inst = design.pinInst(ck);
      if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) return;
      std::string full_name(design.instName(inst));
      full_name.push_back('/');
      full_name.append(design.pinTermName(ck));
      if (res.pin_offsets_ns.emplace(std::move(full_name), off_s * 1e9).second) {
        res.min_offset_s = std::min(res.min_offset_s, off_s);
        res.max_offset_s = std::max(res.max_offset_s, off_s);
        ++res.nonzero_ffs;
      }
    };
    if (i < best_verified_icg_cks.size() && best_verified_icg_cks[i] != ieco::kInvalidId) {
      emitPinOffset(best_verified_icg_cks[i]);
    }
    for (ieco::PinId ck : best_verified_groups[i]) {
      emitPinOffset(ck);
    }
  }

  res.active = !res.pin_offsets_ns.empty();
  res.setup_wns_projected_s = best_verified_wns;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  std::clog << "[iECO-PRECTS-USKEW] verified wns=" << (res.setup_wns_before_s * 1e12)
            << "->" << (res.setup_wns_projected_s * 1e12) << "ps (+"
            << ((res.setup_wns_projected_s - res.setup_wns_before_s) * 1e12)
            << "ps, unc_wns=" << (res.unconstrained_wns_s * 1e12)
            << "ps, cycle_lb=" << (res.cycle_lower_bound_wns_s * 1e12)
            << "ps, lim_hold_edges=" << res.limiting_hold_edges
            << ", icg_splits=" << res.icg_splits
            << ") tns=" << (init_m.setup_tns * 1e9) << "->" << (best_verified_tns * 1e9)
            << "ns hold=" << (res.hold_wns_before_s * 1e12) << "->" << (best_verified_hold * 1e12)
            << "ps ffs=" << res.constrained_ffs << " nonzero=" << res.nonzero_ffs
            << " range=[" << (res.min_offset_s * 1e12) << "," << (res.max_offset_s * 1e12)
            << "]ps rounds=" << cutting_rounds_used << " cuts=" << added_setup_cuts
            << "/" << added_hold_cuts << " wall_ms=" << res.elapsed_ms << "\n";
  return res;
}

PreCtsUsefulSkewResult planPreCtsUsefulSkew(ieco::EcoSession& session,
                                            const PreCtsUsefulSkewOptions& opts) {
  // Iterative negative-cycle-witness ICG partition refinement (zero 8/64 FF-count thresholds
  // and zero -50ps / +15ps blind retries!): start with all ICGs compactly coupled and split ONLY
  // witness-conflicting FF(s) whenever a limiting negative cycle exposes an alias conflict.
  std::unordered_set<ieco::PinId> split_ff_clks;
  std::vector<ieco::PinId> witness_splits;
  auto best = planPreCtsUsefulSkewImpl(session, opts, split_ff_clks, &witness_splits);
  for (int iter = 0; iter < 4 && !witness_splits.empty(); ++iter) {
    size_t added = 0;
    for (ieco::PinId ck : witness_splits) {
      if (split_ff_clks.insert(ck).second) ++added;
    }
    if (added == 0) break;
    std::clog << "[iECO-PRECTS-USKEW] witness-driven ICG split iter=" << (iter + 1)
              << " added_ff_clks=" << added << " total_split=" << split_ff_clks.size() << "\n";
    witness_splits.clear();
    auto cand = planPreCtsUsefulSkewImpl(session, opts, split_ff_clks, &witness_splits);
    if (cand.active &&
        (!best.active || cand.setup_wns_projected_s > best.setup_wns_projected_s + 1e-12)) {
      best = std::move(cand);
    } else {
      break;
    }
  }
  return best;
}

ClockGateSlewResult repairClockGateSlews(ieco::EcoSession& session,
                                         analysis::ParasiticEstimator& parasitics,
                                         const analysis::TechDesignScale& scale,
                                         double max_utilization,
                                         bool respect_dont_use) {
  ClockGateSlewResult res;
  auto& design = session.design();
  auto& timing = session.timing();
  if (!design.isAttached() || !timing.isAttached()) return res;

  const auto m_before = timing.globalMetrics();
  res.slew_violations_before = m_before.slew_violations;
  res.slew_violations_after = m_before.slew_violations;
  // Do NOT early-return when m_before.slew_violations == 0: regular OpenSTA data-net DRV
  // checks skip propagated/generated clock nets (ICG outputs!), which can still carry severe
  // signoff PT cap & slew violations (e.g. zx__can_top 224.8 fF ICG/ECK net).

  const double core_area = analysis::computePlaceableAreaDbu2(design);
  if (core_area <= 0.0) return res;
  double cur_cell_area = analysis::computeMovableStdCellAreaDbu2(design);
  // Honor the caller's utilization ceiling strictly (never override with cur_util + 0.005).
  const double eff_max_util = std::clamp(max_utilization, 0.0, 0.992);
  const double area_limit = eff_max_util * core_area;
  auto queryRawReg2RegSetupWns = [](const ieco::DesignView& d,
                                    const ieco::TimingView& t) -> double {
    const auto gm = t.groupMetrics();
    if (gm.valid) {
      return std::isfinite(gm.reg2reg.raw_setup_wns)
                 ? static_cast<double>(gm.reg2reg.raw_setup_wns)
                 : std::numeric_limits<double>::infinity();
    }
    double worst = std::numeric_limits<double>::infinity();
    for (ieco::PinId ep : t.allEndpointPins()) {
      if (!d.isPinAlive(ep) || d.pinIsIoPort(ep)) continue;
      const ieco::InstId inst = d.pinInst(ep);
      if (inst == ieco::kInvalidId || !d.isInstAlive(inst)) continue;
      if (t.isMasterClockGating(d.instMaster(inst))) continue;
      if (!d.isInstSequential(inst)) continue;
      const float slk = t.endpointWorstSlack(ep, ieco::CornerMode::kLate);
      if (std::isfinite(slk)) worst = std::min(worst, static_cast<double>(slk));
    }
    return worst;
  };
  const float design_slew_lim = timing.designMaxSlewLimit();
  const float base_slew_lim =
      (std::isfinite(design_slew_lim) && design_slew_lim > 0.0f)
          ? design_slew_lim
          : std::max(180e-12f, 3.5f * std::max(scale.d_fo4, 30e-12f));
  // Signoff SDC enforces tighter -clock_path max_transition (~0.17 * T_clk, half the data limit);
  // honor the tighter of pin/design slew limit and 0.17 * T_clk on clock-gate / clock-driver nets.
  const float clk_period =
      (scale.clk_period > 0.0f) ? scale.clk_period : timing.primaryClockPeriod();
  const float clock_path_slew_lim =
      (std::isfinite(clk_period) && clk_period > 0.0f)
          ? std::max(100e-12f, 0.17f * clk_period)
          : std::numeric_limits<float>::infinity();
  const float fallback_clk_slew_lim = std::min(base_slew_lim, clock_path_slew_lim);

  auto sortedTerms = [&](ieco::MasterId mid) -> std::vector<std::string> {
    std::vector<std::string> ts;
    for (const auto& t : design.masterTermNames(mid)) ts.emplace_back(t);
    std::sort(ts.begin(), ts.end());
    return ts;
  };
  auto icgEquivCandidates = [&](ieco::MasterId cur_m) -> std::vector<ieco::MasterId> {
    // Use authoritative semantic Liberty equivalence from TimingView::equivMasters()
    // (latch polarity + enable/test-enable function + sequential behavior + conditional arcs),
    // never cell-name prefix heuristics!
    std::vector<ieco::MasterId> out;
    const auto cur_terms = sortedTerms(cur_m);
    const auto cur_sz = design.masterSize(cur_m);
    for (ieco::MasterId eq_m : timing.equivMasters(cur_m)) {
      if (eq_m == ieco::kInvalidId || eq_m == cur_m) continue;
      if (!design.isMasterCore(eq_m) || !timing.isMasterClockGating(eq_m)) continue;
      if (respect_dont_use && design.isDontUseMaster(eq_m)) continue;
      const auto sz = design.masterSize(eq_m);
      if (sz.w <= 0 || sz.h <= 0 || sz.h != cur_sz.h) continue;
      if (sortedTerms(eq_m) != cur_terms) continue;
      out.push_back(eq_m);
    }
    return out;
  };
  auto pinWorstLateSlew = [&](ieco::PinId p) -> float {
    const float sr = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float sf = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    float s = -1.0f;
    if (std::isfinite(sr)) s = std::max(s, sr);
    if (std::isfinite(sf)) s = std::max(s, sf);
    return s;
  };
  auto netHasSlewOrCapViol = [&](ieco::NetId nid, ieco::PinId drv_pin, ieco::MasterId drv_mid,
                                 float& worst_ratio, float trigger_scale = 0.96f,
                                 bool use_synthetic_clk_limit = true) -> bool {
    worst_ratio = 0.0f;
    bool viol = false;
    for (ieco::PinId np : design.netPins(nid)) {
      if (!design.isPinAlive(np)) continue;
      float lim = timing.pinMaxSlewLimit(np);
      const bool has_pin_lim = std::isfinite(lim) && lim > 0.0f;
      if (!has_pin_lim) {
        lim = use_synthetic_clk_limit ? fallback_clk_slew_lim : base_slew_lim;
      } else if (std::isfinite(clk_period) && clk_period > 0.0f && lim > 0.25f * clk_period) {
        // Only tighten when pinMaxSlewLimit reflects the wider -data_path (~0.34*T) limit
        // rather than an explicit SDC -clock_path max_transition (~0.17*T_signoff).
        // For Phase-3 physical shielding (use_synthetic_clk_limit=false), still catch hard
        // clock-path overloads (> 0.20*T_clk, e.g. severe clock-net DRVs) while keeping explicit
        // -clock_path designs (e.g. slink) strictly on their exact SDC pinMaxSlewLimit!
        const float hard_clk_lim =
            use_synthetic_clk_limit ? clock_path_slew_lim : std::max(100e-12f, 0.20f * clk_period);
        if (std::isfinite(hard_clk_lim) && hard_clk_lim > 0.0f) {
          lim = std::min(lim, hard_clk_lim);
        }
      }
      const float slw = pinWorstLateSlew(np);
      if (std::isfinite(slw) && slw > trigger_scale * lim) {
        viol = true;
        worst_ratio = std::max(worst_ratio, slw / (0.85f * lim));
      }
    }
    const float ncap = timing.netTotalCap(nid, ieco::CornerMode::kLate);
    float clim = (drv_pin != ieco::kInvalidId) ? timing.pinMaxCapLimit(drv_pin) : 0.0f;
    const float mcap = (drv_mid != ieco::kInvalidId) ? timing.masterMaxCap(drv_mid) : 0.0f;
    if (!std::isfinite(clim) || clim <= 0.0f) clim = mcap;
    else if (std::isfinite(mcap) && mcap > 0.0f) clim = std::min(clim, mcap);
    if (std::isfinite(ncap) && std::isfinite(clim) && clim > 0.0f && ncap > trigger_scale * clim) {
      viol = true;
      worst_ratio = std::max(worst_ratio, ncap / (0.85f * clim));
    }
    return viol;
  };

  // Pre-group available core masters for ICGs and BUF/INVs sorted by drive strength (weakest->strongest).
  struct CandMaster {
    ieco::MasterId mid = ieco::kInvalidId;
    float r_drv = 0.0f;
    double area_dbu2 = 0.0;
    bool is_lvt = false;
  };
  std::map<std::pair<bool, std::vector<std::string>>, std::vector<CandMaster>> bufinv_families;
  for (ieco::MasterId mid = 0; mid < design.numMasters(); ++mid) {
    if (!design.isMasterCore(mid)) continue;
    if (respect_dont_use && design.isDontUseMaster(mid)) continue;
    const auto sz = design.masterSize(mid);
    if (sz.w <= 0 || sz.h <= 0) continue;
    const float r = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
    if (!std::isfinite(r) || r <= 0.0f) continue;
    const std::string_view mname = design.masterName(mid);
    const bool is_lvt = !mname.empty() && (mname.back() == 'L' || mname.find("LVT") != std::string_view::npos);
    CandMaster cm{mid, r, static_cast<double>(sz.area()), is_lvt};
    if (timing.isMasterBuffer(mid) || timing.isMasterInverter(mid)) {
      std::string up(mname);
      for (char& ch : up) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      if (up.find("DLY") != std::string::npos || up.rfind("DEL", 0) == 0) continue;
      bufinv_families[{timing.isMasterInverter(mid), sortedTerms(mid)}].push_back(cm);
    }
  }
  auto sortByDrive = [](auto& map_ref) {
    for (auto& [_, vec] : map_ref) {
      std::sort(vec.begin(), vec.end(), [](const CandMaster& a, const CandMaster& b) {
        if (std::abs(a.r_drv - b.r_drv) > 1e-3f) return a.r_drv > b.r_drv;  // weakest -> strongest
        return a.area_dbu2 < b.area_dbu2;
      });
    }
  };
  sortByDrive(bufinv_families);

  std::unordered_set<ieco::InstId> ck_drv_candidates;
  std::vector<ieco::InstId> icg_insts;
  for (uint32_t iid = 0; iid < design.numInstSlots(); ++iid) {
    if (!design.isInstAlive(iid) || design.isInstDontTouch(iid) || design.isInstFixed(iid)) continue;
    const ieco::MasterId mid = design.instMaster(iid);
    if (mid == ieco::kInvalidId || !timing.isMasterClockGating(mid)) continue;
    icg_insts.push_back(iid);
    const ieco::PinId ck = findClockPinOfInst(design, timing, iid);
    if (ck != ieco::kInvalidId && design.isPinAlive(ck)) {
      const ieco::NetId ck_net = design.pinNet(ck);
      if (ck_net != ieco::kInvalidId && design.isNetAlive(ck_net)) {
        const ieco::PinId drv = design.netDriverPin(ck_net);
        if (drv != ieco::kInvalidId && !design.pinIsIoPort(drv)) {
          const ieco::InstId di = design.pinInst(drv);
          if (di != ieco::kInvalidId && design.isInstAlive(di) && !design.isInstDontTouch(di) &&
              !design.isInstFixed(di)) {
            const ieco::MasterId dm = design.instMaster(di);
            if (timing.isMasterBuffer(dm) || timing.isMasterInverter(dm)) {
              ck_drv_candidates.insert(di);
            }
          }
        }
      }
    }
  }
  if (icg_insts.empty()) return res;

  std::unordered_set<ieco::NetId> dirty_nets;

  // Phase 1: Upsize combinational BUF/INV drivers directly feeding slew-violating ICG/CK nets.
  for (ieco::InstId di : ck_drv_candidates) {
    ieco::PinId out_p = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(di)) {
      if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
        out_p = p;
        break;
      }
    }
    if (out_p == ieco::kInvalidId) continue;
    const ieco::NetId nid = design.pinNet(out_p);
    if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) continue;
    const ieco::MasterId cur_m = design.instMaster(di);
    float need_ratio = 0.0f;
    if (!netHasSlewOrCapViol(nid, out_p, cur_m, need_ratio)) continue;
    const float cur_r = timing.masterDriveResistance(cur_m, ieco::CornerMode::kLate);
    const double cur_a = static_cast<double>(design.masterSize(cur_m).area());
    auto it = bufinv_families.find({timing.isMasterInverter(cur_m), sortedTerms(cur_m)});
    if (it == bufinv_families.end()) continue;
    const float target_r = cur_r / std::max(1.25f, need_ratio);
    ieco::MasterId best_m = ieco::kInvalidId;
    double best_delta = 0.0;
    for (const auto& cm : it->second) {
      if (cm.r_drv >= cur_r * 0.90f) continue;
      const double da = cm.area_dbu2 - cur_a;
      if (da > 0.0 && cur_cell_area + da > area_limit) continue;
      best_m = cm.mid;
      best_delta = da;
      if (cm.r_drv <= target_r) break;
    }
    if (best_m != ieco::kInvalidId && design.replaceMaster(di, best_m)) {
      cur_cell_area += best_delta;
      ++res.ck_drivers_upsized;
      for (ieco::PinId p : design.instPins(di)) {
        const ieco::NetId pn = design.pinNet(p);
        if (pn != ieco::kInvalidId && design.isNetAlive(pn)) dirty_nets.insert(pn);
      }
    }
  }

  if (res.ck_drivers_upsized > 0) {
    for (ieco::NetId nid : dirty_nets) {
      if (session.routing().isAttached()) parasitics.estimateNetGlobalRouteRc(nid);
      else parasitics.estimateNetPlacementRc(nid, true);
    }
    timing.updateIncremental();
    dirty_nets.clear();
  }

  // Phase 2: Upsize slew-violating ICG cells (e.g. ICGX0P5/X1 -> ICGX2/X3/X4).
  for (ieco::InstId iid : icg_insts) {
    ieco::PinId out_p = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(iid)) {
      if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
        out_p = p;
        break;
      }
    }
    if (out_p == ieco::kInvalidId) continue;
    const ieco::NetId nid = design.pinNet(out_p);
    if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) continue;
    const ieco::MasterId cur_m = design.instMaster(iid);
    float need_ratio = 0.0f;
    if (!netHasSlewOrCapViol(nid, out_p, cur_m, need_ratio)) continue;
    const float cur_r = timing.masterDriveResistance(cur_m, ieco::CornerMode::kLate);
    const double cur_a = static_cast<double>(design.masterSize(cur_m).area());
    std::vector<CandMaster> eq_cands;
    for (ieco::MasterId eq_m : icgEquivCandidates(cur_m)) {
      const float r = timing.masterDriveResistance(eq_m, ieco::CornerMode::kLate);
      if (!std::isfinite(r) || r <= 0.0f) continue;
      const auto sz = design.masterSize(eq_m);
      eq_cands.push_back({eq_m, r, static_cast<double>(sz.area()), false});
    }
    if (eq_cands.empty()) continue;
    std::sort(eq_cands.begin(), eq_cands.end(), [](const CandMaster& a, const CandMaster& b) {
      if (std::abs(a.r_drv - b.r_drv) > 1e-3f) return a.r_drv > b.r_drv;  // weakest -> strongest
      return a.area_dbu2 < b.area_dbu2;
    });
    const float target_r = cur_r / std::max(1.25f, need_ratio);
    ieco::MasterId best_m = ieco::kInvalidId;
    double best_delta = 0.0;
    for (const auto& cm : eq_cands) {
      if (cm.r_drv >= cur_r * 0.90f) continue;
      const double da = cm.area_dbu2 - cur_a;
      if (da > 0.0 && cur_cell_area + da > area_limit) continue;
      best_m = cm.mid;
      best_delta = da;
      if (cm.r_drv <= target_r) break;
    }
    if (best_m != ieco::kInvalidId && design.replaceMaster(iid, best_m)) {
      cur_cell_area += best_delta;
      ++res.icgs_upsized;
      for (ieco::PinId p : design.instPins(iid)) {
        const ieco::NetId pn = design.pinNet(p);
        if (pn != ieco::kInvalidId && design.isNetAlive(pn)) dirty_nets.insert(pn);
      }
    }
  }

  if (res.icgs_upsized > 0) {
    for (ieco::NetId nid : dirty_nets) {
      if (session.routing().isAttached()) parasitics.estimateNetGlobalRouteRc(nid);
      else parasitics.estimateNetPlacementRc(nid, true);
    }
    timing.updateIncremental();
    dirty_nets.clear();
  }

  // Phase 3: Shield max-drive overloaded ICG outputs (e.g. high-drive ICG driving >max_cap or
  // violating slew under congested 3D routing!) by inserting a high-drive core clock buffer
  // directly at the ICG/ECK pin so the ICG only drives a single local buffer input.
  ieco::MasterId shield_buf_mid = ieco::kInvalidId;
  float best_shield_cap = 0.0f;
  for (const auto& [key, vec] : bufinv_families) {
    if (key.first) continue;  // positive-unate buffer only
    for (const auto& cm : vec) {
      const float mc = timing.masterMaxCap(cm.mid);
      if (std::isfinite(mc) && mc > best_shield_cap) {
        best_shield_cap = mc;
        shield_buf_mid = cm.mid;
      }
    }
  }
  uint32_t icg_shields = 0;
  if (shield_buf_mid != ieco::kInvalidId) {
    const double shield_area = static_cast<double>(design.masterSize(shield_buf_mid).area());
    const bool has_routing = session.routing().isAttached();
    if (has_routing) parasitics.setRoutingView(&session.routing());
    for (ieco::InstId iid : icg_insts) {
      if (cur_cell_area + shield_area > area_limit) break;
      ieco::PinId out_p = ieco::kInvalidId;
      for (ieco::PinId p : design.instPins(iid)) {
        if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
          out_p = p;
          break;
        }
      }
      if (out_p == ieco::kInvalidId) continue;
      const ieco::NetId nid = design.pinNet(out_p);
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isDontTouchNet(nid)) continue;
      const ieco::MasterId cur_m = design.instMaster(iid);
      float before_ratio = 0.0f;
      // Phase 3 inserts a physical buffer stage (adding unbalanced clock latency), so strictly
      // require a genuine OpenSTA hard cap/slew violation against real pin/design limits
      // (use_synthetic_clk_limit = false).
      if (!netHasSlewOrCapViol(nid, out_p, cur_m, before_ratio, /*trigger_scale=*/1.00f,
                               /*use_synthetic_clk_limit=*/false)) {
        continue;
      }
      std::vector<ieco::PinId> loads;
      for (ieco::PinId lp : design.netPins(nid)) {
        if (design.isPinAlive(lp) && lp != out_p) loads.push_back(lp);
      }
      if (loads.empty()) continue;
      // Topology-aware idempotence: NEVER chain a second shield buffer directly onto an
      // already-shielded single-load buffer/inverter (ICG -> new -> old -> regs).
      if (loads.size() == 1u && !design.pinIsIoPort(loads[0])) {
        const ieco::InstId load_inst = design.pinInst(loads[0]);
        if (load_inst != ieco::kInvalidId && design.isInstAlive(load_inst)) {
          const ieco::MasterId lmid = design.instMaster(load_inst);
          if (timing.isMasterBuffer(lmid) || timing.isMasterInverter(lmid)) {
            continue;
          }
        }
      }
      const auto m_pre = timing.globalMetrics();
      const double r2r_pre = queryRawReg2RegSetupWns(design, timing);
      const double ovf_pre = has_routing ? session.routing().totalOverflow() : 0.0;
      const auto rc_snap = parasitics.snapshotNetRc(nid);
      ieco::RouteSnapshot route_snap;
      ieco::EcoTransaction stx(design);
      stx.preserveNetPinOrder(nid);
      ieco::BufferInsertionOptions bopts;
      bopts.location = design.pinLocation(out_p);
      bopts.buffer_name_prefix = "icg_shield_buf";
      bopts.net_name_prefix = "icg_shield_net";
      const auto ins = design.insertBuffer(nid, loads, shield_buf_mid, bopts);
      if (!ins.ok()) {
        stx.rollback();
        timing.reconcileReclaimedSlots();
        continue;
      }
      std::vector<ieco::NetId> trial_nets;
      for (ieco::NetId an : ins.affected_nets) {
        if (design.isNetAlive(an)) trial_nets.push_back(an);
      }
      std::vector<ieco::NetId> gr_touched_sh;
      if (has_routing) {
        route_snap = session.routing().snapshotRoutes(trial_nets);
        for (ieco::NetId an : trial_nets) session.routing().markDirtyNet(an);
        session.routing().updateDirtyNets(0, &gr_touched_sh);
      }
      if (has_routing) {
        std::vector<ieco::NetId> all_nets = trial_nets;
        all_nets.insert(all_nets.end(), gr_touched_sh.begin(), gr_touched_sh.end());
        parasitics.refreshGlobalRouteNetsRc(all_nets, /*include_clocks=*/true);
      } else {
        for (ieco::NetId an : trial_nets) parasitics.estimateNetPlacementRc(an, true);
      }
      timing.updateIncremental();

      float after_icg_ratio = 0.0f;
      const bool icg_still_viol = netHasSlewOrCapViol(
          nid, out_p, cur_m, after_icg_ratio, /*trigger_scale=*/1.00f,
          /*use_synthetic_clk_limit=*/false);
      float after_out_ratio = 0.0f;
      const bool out_viol = netHasSlewOrCapViol(
          ins.output_net, ins.output_pin, shield_buf_mid, after_out_ratio,
          /*trigger_scale=*/1.00f, /*use_synthetic_clk_limit=*/false);
      const float after_worst_ratio = std::max(after_icg_ratio, after_out_ratio);
      const bool drv_improved = (!icg_still_viol && !out_viol) ||
                                (after_worst_ratio < before_ratio - 0.02f);
      const auto m_try = timing.globalMetrics();
      const double r2r_try = queryRawReg2RegSetupWns(design, timing);
      const double ovf_try = has_routing ? session.routing().totalOverflow() : 0.0;
      const bool ovf_ok = ovf_try <= ovf_pre + 2.0;
      const bool hold_ok = m_try.hold_wns >= m_pre.hold_wns - 1e-12f;
      const bool r2r_ok = !std::isfinite(r2r_pre) ||
                          (std::isfinite(r2r_try) && r2r_try >= r2r_pre - 1e-12);
      if (drv_improved && ovf_ok && hold_ok && r2r_ok) {
        if (has_routing) session.routing().releaseSnapshot(route_snap);
        stx.commit();
        cur_cell_area += shield_area;
        ++icg_shields;
        ++res.icgs_upsized;
      } else {
        parasitics.eraseNetRc(ins.output_net);
        stx.rollback();
        timing.reconcileReclaimedSlots();
        std::vector<ieco::NetId> gr_restored_sh;
        if (has_routing) {
          session.routing().restoreRoutes(route_snap, &gr_restored_sh);
          session.routing().releaseSnapshot(route_snap);
        }
        parasitics.restoreNetRc(rc_snap);
        timing.markDirtyNet(nid);
        if (has_routing && !gr_restored_sh.empty()) {
          std::vector<ieco::NetId> extra_collat;
          for (ieco::NetId rn : gr_restored_sh) {
            if (rn != nid) extra_collat.push_back(rn);
          }
          if (!extra_collat.empty()) {
            parasitics.refreshGlobalRouteNetsRc(extra_collat, /*include_clocks=*/true);
          }
        }
        timing.updateIncremental();
      }
    }
  }
  const auto m_after = timing.globalMetrics();
  res.slew_violations_after = m_after.slew_violations;
  if (res.icgs_upsized > 0 || res.ck_drivers_upsized > 0) {
    std::clog << "[iECO-ICG-SLEW] ck_drv_up=" << res.ck_drivers_upsized
              << " icg_up=" << (res.icgs_upsized - icg_shields)
              << " icg_shield=" << icg_shields
              << " slew_viols=" << res.slew_violations_before << "->" << res.slew_violations_after
              << " util=" << (analysis::computeMovableStdCellAreaDbu2(design) / core_area)
              << " d_fo4_ps=" << (scale.d_fo4 * 1e12f) << "\n";
  }
  return res;
}

}  // namespace ecc_placeopt::clock
