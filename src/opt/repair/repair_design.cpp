// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/repair/repair_design.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/buffering/buffered_net.hpp"
#include "ecc_placeopt/opt/buffering/fanout_limits.hpp"
#include "ieco/eco_transaction.hpp"

namespace ecc_placeopt::opt {

namespace detail {

float computeCongestionDetourCapMultiplier(float max_net_ovf, bool has_captbl_model) {
  if (!std::isfinite(max_net_ovf) || max_net_ovf <= 0.0f) return 1.0f;
  if (has_captbl_model) {
    // 3D CapTable already models lateral coupling up to 1.65x; retain DR-detour-only uncertainty.
    return 1.0f + std::min(0.40f, 0.12f * max_net_ovf);
  }
  return 1.0f + std::min(0.85f, 0.25f * max_net_ovf);
}

bool shouldSkipSpeculativeUpsizeForHold(bool is_hard_raw_violation, float drv_early_slack_s,
                                        float hold_floor_s) {
  if (is_hard_raw_violation) return false;
  if (!std::isfinite(drv_early_slack_s) || !std::isfinite(hold_floor_s)) return false;
  return drv_early_slack_s < hold_floor_s;
}

DrvViolationFlags classifyDrvViolation(float raw_cap_f, float eff_cap_f, float raw_max_cap_f,
                                       float cap_scale, float drv_slew_s, float raw_drv_max_slew_s,
                                       float worst_load_slew_ratio_raw, float slew_scale) {
  DrvViolationFlags f;
  if (std::isfinite(raw_max_cap_f) && raw_max_cap_f > 0.0f) {
    if (std::isfinite(raw_cap_f) && raw_cap_f > raw_max_cap_f) f.raw_cap = true;
    const float eff_lim = raw_max_cap_f * cap_scale;
    if (std::isfinite(eff_cap_f) && eff_cap_f > eff_lim) f.margined_cap = true;
  }
  if (std::isfinite(raw_drv_max_slew_s) && raw_drv_max_slew_s > 0.0f &&
      std::isfinite(drv_slew_s)) {
    if (drv_slew_s > raw_drv_max_slew_s) f.raw_drv_slew = true;
    if (drv_slew_s > raw_drv_max_slew_s * slew_scale) f.margined_drv_slew = true;
  }
  if (std::isfinite(worst_load_slew_ratio_raw) && worst_load_slew_ratio_raw > 0.0f) {
    if (worst_load_slew_ratio_raw > 1.0f) f.raw_load_slew = true;
    if (worst_load_slew_ratio_raw > slew_scale) f.margined_load_slew = true;
  }
  return f;
}

float forecastPreCtsIcgLoadCapF(bool is_icg_net, bool is_propagated_clock, size_t sink_cnt,
                                float raw_net_cap_f, float c_buf_typ_f, float c_wire_base_f) {
  if (!is_icg_net || is_propagated_clock || sink_cnt <= 4u) return raw_net_cap_f;
  if (!std::isfinite(raw_net_cap_f) || raw_net_cap_f <= 0.0f) return raw_net_cap_f;
  const float c_buf = (std::isfinite(c_buf_typ_f) && c_buf_typ_f > 0.0f) ? c_buf_typ_f : 2.5e-15f;
  const float c_wire =
      (std::isfinite(c_wire_base_f) && c_wire_base_f >= 0.0f) ? c_wire_base_f : 0.0f;
  const float c_planned = std::max(2.0f * c_buf + c_wire, 1.0e-15f);
  return std::min(raw_net_cap_f, c_planned);
}

SnappedSegmentMetrics recomputeSnappedSegmentLoad(ieco::PointDbu from_loc, ieco::PointDbu to_loc,
                                                  ieco::PointDbu safe_loc, double dbu_per_m,
                                                  double wire_cap_per_m,
                                                  double downstream_ref_cap_f) {
  SnappedSegmentMetrics m;
  const double inv_dbu = 1.0 / std::max(1.0, dbu_per_m);
  const double down_dbu =
      std::abs(static_cast<double>(safe_loc.x) - static_cast<double>(to_loc.x)) +
      std::abs(static_cast<double>(safe_loc.y) - static_cast<double>(to_loc.y));
  const double up_dbu =
      std::abs(static_cast<double>(from_loc.x) - static_cast<double>(safe_loc.x)) +
      std::abs(static_cast<double>(from_loc.y) - static_cast<double>(safe_loc.y));
  m.actual_down_m = down_dbu * inv_dbu;
  m.actual_up_m = up_dbu * inv_dbu;
  const double cap_per_m = std::max(0.0, wire_cap_per_m);
  const double ref_c = std::max(0.0, downstream_ref_cap_f);
  m.actual_load_cap_f = static_cast<float>(m.actual_down_m * cap_per_m + ref_c);
  return m;
}

WireRepeaterProgressGuard WireRepeaterProgressGuard::make(double orig_seg_len_m,
                                                          double init_ref_cap_f,
                                                          double row_height_m,
                                                          uint32_t max_seg_buffers) {
  WireRepeaterProgressGuard g;
  g.orig_seg_len_m =
      (std::isfinite(orig_seg_len_m) && orig_seg_len_m > 0.0) ? orig_seg_len_m : 0.0;
  g.best_seg_len_m = g.orig_seg_len_m;
  g.best_ref_cap_f =
      (std::isfinite(init_ref_cap_f) && init_ref_cap_f > 0.0) ? init_ref_cap_f : 0.0;
  const double rh = (std::isfinite(row_height_m) && row_height_m > 1e-9) ? row_height_m : 1e-6;
  g.min_len_step_m = std::max(rh, 0.005 * g.orig_seg_len_m);
  g.zero_adv_snap_slack_m = std::max(4.0 * rh, 0.25 * g.orig_seg_len_m);
  g.max_seg_buffers = std::max<uint32_t>(1u, max_seg_buffers);
  return g;
}

bool WireRepeaterProgressGuard::tryAcceptStep(bool zero_advance, double next_seg_len_m,
                                              double buf_in_cap_f) {
  if (seg_buffers >= max_seg_buffers) return false;
  if (!std::isfinite(next_seg_len_m) || !std::isfinite(buf_in_cap_f)) return false;
  const double next_len = std::max(0.0, next_seg_len_m);
  const double next_cap = std::max(0.0, buf_in_cap_f);

  // Path A: strict geometric advance closer to the segment root than our closest high-water mark.
  const bool made_len_progress =
      (!zero_advance) && (next_len <= best_seg_len_m - min_len_step_m);

  // Path B: bounded load-isolation cascade (<= 2 stages) that strictly reduces downstream
  // capacitance without snapping far away from the segment root.
  constexpr uint32_t kMaxZeroAdvanceBuffers = 2u;
  const bool made_cap_progress =
      (zero_advance_buffers < kMaxZeroAdvanceBuffers) &&
      (best_ref_cap_f > 0.0) &&
      (next_cap < best_ref_cap_f * 0.90) &&
      (next_len <= best_seg_len_m + zero_adv_snap_slack_m);

  if (!made_len_progress && !made_cap_progress) {
    return false;
  }

  ++seg_buffers;
  if (made_len_progress) {
    best_seg_len_m = next_len;
    best_ref_cap_f = next_cap;
    zero_advance_buffers = 0u;
  } else {
    best_seg_len_m = std::min(best_seg_len_m, next_len);
    best_ref_cap_f = next_cap;
    ++zero_advance_buffers;
  }
  return true;
}

float computeWireFractionCapTargetScale(float pin_cap_f, float wire_cap_f, float k_wire) {
  if (!std::isfinite(pin_cap_f) || !std::isfinite(wire_cap_f) || !std::isfinite(k_wire) ||
      k_wire <= 1.0f) {
    return 1.0f;
  }
  const float p = std::max(0.0f, pin_cap_f);
  const float w = std::max(0.0f, wire_cap_f);
  const float tot = p + w;
  if (tot <= 1.0e-18f) return 1.0f;
  const float fw = std::clamp(w / tot, 0.0f, 1.0f);
  return 1.0f / (1.0f + fw * (k_wire - 1.0f));
}

}  // namespace detail

namespace {

bool pointInsideBox(ieco::PointDbu pt, ieco::BoxDbu b) {
  return pt.x >= b.xl && pt.x <= b.xh && pt.y >= b.yl && pt.y <= b.yh;
}

std::vector<ieco::BoxDbu> collectMacroObstacles(const ieco::DesignView& design) {
  std::vector<ieco::BoxDbu> boxes;
  const uint32_t ni = design.numInstSlots();
  for (ieco::InstId iid = 0; iid < ni; ++iid) {
    if (!design.isInstAlive(iid) || !design.isInstFixed(iid)) continue;
    if (!design.isMasterBlock(design.instMaster(iid))) continue;
    ieco::BoxDbu bb = design.instBBox(iid);
    const auto h = design.instHalo(iid);
    bb.xl -= h.left;
    bb.yl -= h.bottom;
    bb.xh += h.right;
    bb.yh += h.top;
    if (bb.valid()) boxes.push_back(bb);
  }
  for (const auto& blk : design.placementBlockages()) {
    if (blk.valid()) boxes.push_back(blk);
  }
  return boxes;
}

/// Macro-crossing & congestion-aware buffer site resolver (OpenROAD 90cbef34f9 port):
/// ensure a proposed buffer location does not fall inside a fixed macro/halo/blockage,
/// and when a live 3D global router is attached, steer buffers out of overflowing GCells
/// using `abacus->bufferSiteCandidates(...)` to prevent DRV-buffer congestion blowups.
bool resolveMacroSafeLocation(ieco::PointDbu desired, int32_t buf_w_dbu,
                              const ieco::DesignView& design,
                              const std::vector<ieco::BoxDbu>& obstacles,
                              const legalizer::IncrementalAbacus* abacus,
                              const ieco::RoutingView* routing,
                              bool enable_guard, ieco::PointDbu& out_loc,
                              uint32_t& relocations, uint32_t& skips,
                              uint32_t& congestion_relocations) {
  out_loc = desired;
  if (!enable_guard) return true;

  auto insideAnyObstacle = [&](ieco::PointDbu pt) -> bool {
    for (const auto& box : obstacles) {
      if (pointInsideBox(pt, box)) return true;
    }
    return false;
  };

  auto steerOutOfCongestion = [&](ieco::PointDbu anchor, ieco::PointDbu current) -> ieco::PointDbu {
    if (!routing || !routing->isAttached() || !abacus || !abacus->active()) return current;
    const float cur_ovf = routing->congestionOverflowAt(current);
    if (cur_ovf <= 0.5f) return current;

    // Fast O(1) congestion-ring probe: evaluate a 7x7 grid of GCell-stride targets via
    // O(1) congestionOverflowAt() lookups and snap only the best few with queryBufferSite(),
    // avoiding O(K^2) bufferSiteCandidates() scans across wide windows on 50k+ cell dies.
    const int32_t row_h = std::max(1, design.rowHeightDbu());
    const int32_t step = std::max(row_h * 4, buf_w_dbu * 3);
    const auto core = design.coreBox().valid() ? design.coreBox() : design.dieBox();
    const double snap_max_dens = (routing->totalOverflow() >= 200.0) ? 0.92 : 0.96;
    struct RingProbe {
      ieco::PointDbu pt;
      double score;
    };
    RingProbe probes[48];
    size_t n_probes = 0;
    for (int dy = -3; dy <= 3; ++dy) {
      for (int dx = -3; dx <= 3; ++dx) {
        if (dx == 0 && dy == 0) continue;
        const int32_t px = std::clamp(anchor.x + dx * step, core.xl,
                                      std::max(core.xl, core.xh - buf_w_dbu));
        const int32_t py = std::clamp(anchor.y + dy * step, core.yl,
                                      std::max(core.yl, core.yh - row_h));
        const ieco::PointDbu pt{px, py};
        if (insideAnyObstacle(pt)) continue;
        const float ovf = std::max(0.0f, routing->congestionOverflowAt(pt));
        if (ovf >= cur_ovf - 0.1f) continue;
        const double dist_rows =
            static_cast<double>(std::abs(px - anchor.x) + std::abs(py - anchor.y)) /
            static_cast<double>(row_h);
        probes[n_probes++] = {pt, 100.0 * static_cast<double>(ovf) + dist_rows};
      }
    }
    std::sort(probes, probes + n_probes,
              [](const RingProbe& a, const RingProbe& b) { return a.score < b.score; });

    ieco::PointDbu best = current;
    double best_score = 100.0 * static_cast<double>(cur_ovf) +
                        static_cast<double>(std::abs(current.x - anchor.x) +
                                            std::abs(current.y - anchor.y)) /
                            static_cast<double>(row_h);
    bool improved = false;
    const size_t max_snaps = std::min<size_t>(n_probes, 6u);
    const int32_t snap_r = std::max(row_h * 2, buf_w_dbu * 2);
    for (size_t pi = 0; pi < max_snaps; ++pi) {
      auto feas = abacus->queryBufferSite(probes[pi].pt.x, probes[pi].pt.y, buf_w_dbu, snap_r,
                                          snap_max_dens);
      if (!feas.place_buf_ok && snap_max_dens < 0.96) {
        feas = abacus->queryBufferSite(probes[pi].pt.x, probes[pi].pt.y, buf_w_dbu, snap_r, 0.96);
      }
      if (!feas.place_buf_ok) continue;
      const ieco::PointDbu cand{feas.snapped_x, feas.snapped_y};
      if (insideAnyObstacle(cand)) continue;
      const float ovf = std::max(0.0f, routing->congestionOverflowAt(cand));
      const double dist_rows =
          static_cast<double>(std::abs(cand.x - anchor.x) + std::abs(cand.y - anchor.y)) /
          static_cast<double>(row_h);
      const double score = 100.0 * static_cast<double>(ovf) + dist_rows;
      if (score + 1e-6 < best_score) {
        best_score = score;
        best = cand;
        improved = true;
        if (ovf <= 0.0f) break;
      }
    }
    if (improved) {
      ++congestion_relocations;
    }
    return best;
  };

  bool inside_obs = false;
  ieco::BoxDbu hit_box{};
  for (const auto& box : obstacles) {
    if (pointInsideBox(desired, box)) {
      inside_obs = true;
      hit_box = box;
      break;
    }
  }
  if (!inside_obs) {
    if (abacus && abacus->active()) {
      auto feas = abacus->queryBufferSite(desired.x, desired.y, buf_w_dbu,
                                          std::max(design.rowHeightDbu() * 4, buf_w_dbu * 4));
      if (!feas.place_buf_ok) {
        feas = abacus->queryBufferSite(desired.x, desired.y, buf_w_dbu,
                                       std::max(design.rowHeightDbu() * 12, buf_w_dbu * 12));
      }
      if (feas.place_buf_ok) {
        out_loc = steerOutOfCongestion(desired, {feas.snapped_x, feas.snapped_y});
      } else {
        out_loc = steerOutOfCongestion(desired, desired);
      }
      // If local rows are very dense, keep `out_loc` (outside macros) so legalizeRepairPlacement
      // resolves overlap cleanly rather than leaving residual cap/slew DRVs unfixed.
    }
    return true;
  }

  // Push candidate cleanly to the closest boundary of the obstacle box
  const int32_t d_left = std::abs(desired.x - hit_box.xl);
  const int32_t d_right = std::abs(hit_box.xh - desired.x);
  const int32_t d_bot = std::abs(desired.y - hit_box.yl);
  const int32_t d_top = std::abs(hit_box.yh - desired.y);
  const int32_t d_min = std::min({d_left, d_right, d_bot, d_top});
  ieco::PointDbu cand = desired;
  const int32_t pad = std::max(design.siteWidthDbu(), 1);
  if (d_min == d_left) cand.x = hit_box.xl - buf_w_dbu - pad;
  else if (d_min == d_right) cand.x = hit_box.xh + pad;
  else if (d_min == d_bot) cand.y = hit_box.yl - design.rowHeightDbu();
  else cand.y = hit_box.yh + design.rowHeightDbu();

  const auto core = design.coreBox().valid() ? design.coreBox() : design.dieBox();
  cand.x = std::clamp(cand.x, core.xl, std::max(core.xl, core.xh - buf_w_dbu));
  cand.y = std::clamp(cand.y, core.yl, std::max(core.yl, core.yh - design.rowHeightDbu()));

  // Verify the relocated site does not land inside another obstacle
  if (insideAnyObstacle(cand)) {
    ++skips;
    return false;
  }
  if (abacus && abacus->active()) {
    const auto feas = abacus->queryBufferSite(cand.x, cand.y, buf_w_dbu,
                                              std::max(design.rowHeightDbu() * 6, buf_w_dbu * 6));
    if (!feas.place_buf_ok) {
      ++skips;
      return false;
    }
    cand = steerOutOfCongestion(cand, {feas.snapped_x, feas.snapped_y});
  }
  out_loc = cand;
  ++relocations;
  return true;
}

struct BufferSpec {
  ieco::MasterId mid = ieco::kInvalidId;
  std::string in_term;
  std::string out_term;
  uint32_t max_fanout = 0;
  float in_cap_f = 3e-15f;
  float max_cap_f = 1e-13f;
  float drive_res_ohm = 500.0f;
  float max_in_slew_s = std::numeric_limits<float>::infinity();
  float stage_delay_s = 25e-12f;
  int32_t width_dbu = 1;
  double area_dbu2 = 1.0;
};

/// Collect a Pareto-pruned buffer ladder sorted by ascending input capacitance
/// (matching OpenROAD rsz::RepairDesign::findBufferSizes).
std::vector<BufferSpec> collectBufferLadder(const ieco::DesignView& design,
                                            const ieco::TimingView& timing,
                                            const analysis::TechDesignScale& scale,
                                            bool respect_dont_use,
                                            const std::vector<uint32_t>& limits) {
  std::vector<BufferSpec> raw;
  const uint32_t nm = design.numMasters();
  const float default_delay = std::max(scale.d_fo4, 20e-12f);
  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if (!design.isMasterCore(mid) || !timing.isMasterBuffer(mid)) continue;
    if (respect_dont_use && design.isDontUseMaster(mid)) continue;
    if (analysis::isDelayCellName(design.masterName(mid))) continue;

    std::string in_t, out_t;
    float cin = 0.0f;
    for (const auto& t : design.masterTermNames(mid)) {
      const float c = std::max(
          timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
          timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(c) && c > 0.0f && in_t.empty()) {
        in_t = t;
        cin = c;
      } else if (!timing.masterOutputFunction(mid, t).empty() && out_t.empty()) {
        out_t = t;
      }
    }
    if (out_t.empty()) {
      for (const auto& t : design.masterTermNames(mid)) {
        if (t != in_t) {
          out_t = t;
          break;
        }
      }
    }
    if (in_t.empty() || out_t.empty()) continue;
    if (cin <= 0.0f || !std::isfinite(cin)) cin = 3e-15f;

    const float r = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
    const float mc = timing.masterMaxCap(mid, out_t);
    const float in_mslew = timing.masterMaxSlew(mid, in_t);
    const float out_mslew = timing.masterMaxSlew(mid, out_t);
    float mslew = std::numeric_limits<float>::infinity();
    if (std::isfinite(in_mslew) && in_mslew > 0.0f) mslew = std::min(mslew, in_mslew);
    if (std::isfinite(out_mslew) && out_mslew > 0.0f) mslew = std::min(mslew, out_mslew);

    const auto sz = design.masterSize(mid);
    BufferSpec bs;
    bs.mid = mid;
    bs.max_fanout = limits[mid];
    if (!bs.max_fanout) continue;
    bs.in_term = std::move(in_t);
    bs.out_term = std::move(out_t);
    bs.in_cap_f = cin;
    bs.max_cap_f = (std::isfinite(mc) && mc > 0.0f) ? mc : 1e-12f;
    bs.drive_res_ohm = (std::isfinite(r) && r > 0.0f) ? r : 1000.0f;
    bs.max_in_slew_s = mslew;
    bs.stage_delay_s = std::max(10e-12f, std::min(default_delay * 2.0f, bs.drive_res_ohm * cin * 4.0f));
    bs.width_dbu = std::max(1, sz.w);
    bs.area_dbu2 = static_cast<double>(std::max<int64_t>(1, sz.area()));
    raw.push_back(std::move(bs));
  }
  if (raw.empty()) return raw;

  std::sort(raw.begin(), raw.end(), [](const BufferSpec& a, const BufferSpec& b) {
    if (a.in_cap_f != b.in_cap_f) return a.in_cap_f < b.in_cap_f;
    if (a.drive_res_ohm != b.drive_res_ohm) return a.drive_res_ohm < b.drive_res_ohm;
    return a.area_dbu2 < b.area_dbu2;
  });

  // Retain larger-Cin buffers when their fanout limit permits wider branches.
  std::vector<BufferSpec> ladder;
  ladder.reserve(raw.size());
  for (const auto& b : raw) {
    bool dominated = false;
    for (const auto& a : ladder) {
      if (a.max_fanout >= b.max_fanout && a.max_cap_f >= b.max_cap_f * 0.98f &&
          a.drive_res_ohm <= b.drive_res_ohm * 1.02f && a.area_dbu2 <= b.area_dbu2 * 1.02) {
        dominated = true;
        break;
      }
    }
    if (!dominated) ladder.push_back(b);
  }
  return ladder;
}

/// PDK-agnostic calibration of Elmore RC-to-slew shape factor (OpenROAD computeSlewRCFactor parity),
/// derived directly from NLDM Δslew / Δdelay slope of the median buffer plus 10% pessimism.
float calibrateSlewRcFactor(const std::vector<BufferSpec>& ladder,
                            const ieco::TimingView& timing,
                            const analysis::TechDesignScale& scale) {
  if (ladder.empty()) return 1.53f;
  const auto& b = ladder[ladder.size() / 2];
  const float c1 = std::max(scale.c_typ, b.in_cap_f);
  const float c2 = 4.0f * c1;
  const float slew_in = std::max(scale.slew_typ, 15e-12f);
  float best_ratio = 0.0f;
  for (ieco::RiseFall rf : {ieco::RiseFall::kRise, ieco::RiseFall::kFall}) {
    const auto a1 = timing.predictCellArc(b.mid, b.in_term, b.out_term, c1, slew_in,
                                          ieco::CornerMode::kLate, rf);
    const auto a2 = timing.predictCellArc(b.mid, b.in_term, b.out_term, c2, slew_in,
                                          ieco::CornerMode::kLate, rf);
    if (a1.valid && a2.valid && a2.delay_s > a1.delay_s + 1e-14f &&
        a2.slew_s > a1.slew_s) {
      const float ratio = (a2.slew_s - a1.slew_s) / (a2.delay_s - a1.delay_s);
      if (std::isfinite(ratio) && ratio > 0.5f && ratio < 4.0f) {
        best_ratio = std::max(best_ratio, ratio);
      }
    }
  }
  if (best_ratio <= 0.0f) return 1.53f;
  return std::clamp(best_ratio * 1.10f, 1.30f, 3.00f);
}

/// Predict worst-case rise/fall output slew of a buffer driving `load_cap_f`.
float predictBufferOutSlew(const BufferSpec& b, float load_cap_f, float in_slew_s,
                           const ieco::TimingView& timing) {
  float worst = 0.0f;
  bool any = false;
  for (ieco::RiseFall rf : {ieco::RiseFall::kRise, ieco::RiseFall::kFall}) {
    const auto a = timing.predictCellArc(b.mid, b.in_term, b.out_term, std::max(0.0f, load_cap_f),
                                         in_slew_s, ieco::CornerMode::kLate, rf);
    if (a.valid && std::isfinite(a.slew_s) && a.slew_s > 0.0f) {
      worst = std::max(worst, a.slew_s);
      any = true;
    }
  }
  if (!any) return b.drive_res_ohm * std::max(0.0f, load_cap_f) * 1.53f;
  return worst;
}

/// Load-matched repeater selection (OpenROAD findTargetCell + resizeToTargetSlew parity):
/// pick the smallest-Cin buffer in `ladder` whose margined max_cap covers `load_cap_f`
/// and whose predicted NLDM output slew meets `target_slew_s`.
const BufferSpec* selectBufferForLoad(const std::vector<BufferSpec>& ladder,
                                      float load_cap_f, float target_slew_s,
                                      float cap_scale, float ref_in_slew_s,
                                      bool prefer_strong, const ieco::TimingView& timing,
                                      size_t fanout) {
  const BufferSpec* strongest = nullptr;
  for (const auto& b : ladder) {
    if (fanout > b.max_fanout) continue;
    if (!strongest || b.max_cap_f > strongest->max_cap_f) strongest = &b;
  }
  if (!strongest) return nullptr;
  const float min_cap_floor = prefer_strong ? (0.25f * strongest->max_cap_f) : 0.0f;
  const BufferSpec* best_fallback = strongest;
  float best_fallback_slew = std::numeric_limits<float>::infinity();
  for (const auto& b : ladder) {
    if (fanout > b.max_fanout || b.max_cap_f < min_cap_floor) continue;
    const float out_s = predictBufferOutSlew(b, load_cap_f, ref_in_slew_s, timing);
    const bool cap_ok = (b.max_cap_f * cap_scale * 0.88f >= load_cap_f);
    const bool slew_ok = (!std::isfinite(target_slew_s) || target_slew_s <= 0.0f ||
                          out_s <= target_slew_s);
    if (cap_ok && slew_ok) {
      return &b;  // ladder is sorted by ascending in_cap_f
    }
    if (cap_ok && out_s < best_fallback_slew) {
      best_fallback_slew = out_s;
      best_fallback = &b;
    }
  }
  return best_fallback;
}

/// Build reverse-topological ordering of alive signal nets (outputs -> inputs),
/// matching OpenROAD levelizedDrvrVertices reverse iteration so downstream Cin changes
/// propagate upstream in a single pass.
std::vector<ieco::NetId> buildReverseTopoNetOrder(const ieco::DesignView& dv,
                                                  const ieco::TimingView& tv) {
  const uint32_t ni = dv.numInstSlots();
  const uint32_t nn = dv.numNetSlots();
  std::vector<uint32_t> indeg(ni, 0);
  std::vector<uint8_t> is_comb(ni, 0);
  // Precompute net -> driving instance in ONE O(P) pass instead of calling linear
  // dv.netDriverPin(inet) on every input pin (R04: eliminates O(sum F^2) build cost!).
  std::vector<ieco::InstId> net_drv_inst(nn, ieco::kInvalidId);

  for (ieco::InstId iid = 0; iid < ni; ++iid) {
    if (!dv.isInstAlive(iid)) continue;
    for (ieco::PinId op : dv.instPins(iid)) {
      if (!dv.isPinAlive(op) || dv.pinDir(op) != ieco::PinDir::kOutput) continue;
      const ieco::NetId onet = dv.pinNet(op);
      if (onet != ieco::kInvalidId && onet < nn) net_drv_inst[onet] = iid;
    }
    if (dv.isInstSequential(iid)) continue;
    if (tv.isMasterClockGating(dv.instMaster(iid))) continue;
    is_comb[iid] = 1;
  }

  for (ieco::InstId iid = 0; iid < ni; ++iid) {
    if (!is_comb[iid]) continue;
    for (ieco::PinId ip : dv.instPins(iid)) {
      if (!dv.isPinAlive(ip) || dv.pinDir(ip) != ieco::PinDir::kInput || tv.isClockPin(ip)) {
        continue;
      }
      const ieco::NetId inet = dv.pinNet(ip);
      if (inet == ieco::kInvalidId || inet >= nn || !dv.isNetAlive(inet) || dv.isClockNet(inet)) {
        continue;
      }
      const ieco::InstId di = net_drv_inst[inet];
      if (di != ieco::kInvalidId && di < ni && di != iid && is_comb[di]) {
        ++indeg[iid];
      }
    }
  }

  std::queue<ieco::InstId> q;
  for (ieco::InstId iid = 0; iid < ni; ++iid) {
    if (is_comb[iid] && indeg[iid] == 0) q.push(iid);
  }

  std::vector<ieco::InstId> topo_insts;
  topo_insts.reserve(ni);
  // Seed level-0 sources (sequential / ICG drivers) first so they sit at the deepest end
  // of reverse-topological order (visited AFTER their combinational fanout!).
  for (ieco::InstId iid = 0; iid < ni; ++iid) {
    if (dv.isInstAlive(iid) && !is_comb[iid]) {
      topo_insts.push_back(iid);
    }
  }
  while (!q.empty()) {
    const ieco::InstId u = q.front();
    q.pop();
    topo_insts.push_back(u);
    for (ieco::PinId op : dv.instPins(u)) {
      if (!dv.isPinAlive(op) || dv.pinDir(op) != ieco::PinDir::kOutput) continue;
      const ieco::NetId onet = dv.pinNet(op);
      if (onet == ieco::kInvalidId || !dv.isNetAlive(onet) || dv.isClockNet(onet)) continue;
      for (ieco::PinId lp : dv.netPins(onet)) {
        if (lp == op || !dv.isPinAlive(lp) || dv.pinIsIoPort(lp)) continue;
        const ieco::InstId v = dv.pinInst(lp);
        if (v != ieco::kInvalidId && v < ni && v != u && is_comb[v] && indeg[v] > 0) {
          if (--indeg[v] == 0) q.push(v);
        }
      }
    }
  }
  // Append any combinational-cycle remnants
  for (ieco::InstId iid = 0; iid < ni; ++iid) {
    if (is_comb[iid] && indeg[iid] > 0) topo_insts.push_back(iid);
  }

  std::vector<ieco::NetId> order;
  order.reserve(nn);
  std::vector<uint8_t> net_seen(nn, 0);

  // Reverse-topological walk: output-side nets first, source/FF nets last.
  for (auto it = topo_insts.rbegin(); it != topo_insts.rend(); ++it) {
    const ieco::InstId iid = *it;
    for (ieco::PinId op : dv.instPins(iid)) {
      if (!dv.isPinAlive(op) || dv.pinDir(op) != ieco::PinDir::kOutput) continue;
      const ieco::NetId nid = dv.pinNet(op);
      if (nid != ieco::kInvalidId && nid < nn && !net_seen[nid] && dv.isNetAlive(nid)) {
        net_seen[nid] = 1;
        order.push_back(nid);
      }
    }
  }
  // Primary-input-driven nets (and any remaining alive nets) last
  for (ieco::NetId nid = 0; nid < nn; ++nid) {
    if (!net_seen[nid] && dv.isNetAlive(nid)) {
      order.push_back(nid);
    }
  }
  return order;
}

struct ClampedInArc {
  std::string in_term;
  float clamped_in_slew_s = 20e-12f;
};

/// Collect active input pins of `drv_inst` with OpenROAD-style input slew clamping
/// (`min(actual_slew, max_input_slew)`) so upstream unfixed slew violations never
/// trigger false second-order upsizing on downstream gates.
std::vector<ClampedInArc> collectClampedInputArcs(const ieco::DesignView& dv,
                                                  const ieco::TimingView& tv,
                                                  ieco::InstId drv_inst,
                                                  const analysis::TechDesignScale& scale) {
  std::vector<ClampedInArc> arcs;
  const bool is_seq = dv.isInstSequential(drv_inst);
  const float default_slew = std::max(scale.slew_typ, 15e-12f);
  for (ieco::PinId ip : dv.instPins(drv_inst)) {
    if (!dv.isPinAlive(ip) || dv.pinDir(ip) != ieco::PinDir::kInput) continue;
    const bool is_clk = tv.isClockPin(ip);
    if (is_seq && !is_clk) continue;
    if (!is_seq && is_clk) continue;
    float slw = std::max(tv.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                         tv.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
    if (!std::isfinite(slw) || slw <= 0.0f) slw = default_slew;
    const float lim = tv.pinMaxSlewLimit(ip);
    if (std::isfinite(lim) && lim > 0.0f) {
      slw = std::min(slw, lim);
    }
    arcs.push_back({std::string(dv.pinTermName(ip)), slw});
  }
  return arcs;
}

/// Predict worst-case output slew for master `mid` driving `load_cap_f` across active input arcs
/// (uses TimingView::predictCellArc, which automatically handles Fix #1 Y<->Z pin remapping).
float predictMasterOutSlew(ieco::MasterId mid, const std::vector<ClampedInArc>& in_arcs,
                           std::string_view out_term, float load_cap_f,
                           const ieco::TimingView& tv, bool& out_valid) {
  float worst = 0.0f;
  out_valid = false;
  const float cap = std::max(0.0f, load_cap_f);
  for (const auto& ia : in_arcs) {
    for (ieco::RiseFall rf : {ieco::RiseFall::kRise, ieco::RiseFall::kFall}) {
      const auto p = tv.predictCellArc(mid, ia.in_term, out_term, cap, ia.clamped_in_slew_s,
                                       ieco::CornerMode::kLate, rf);
      if (p.valid && std::isfinite(p.slew_s) && p.slew_s > 0.0f) {
        worst = std::max(worst, p.slew_s);
        out_valid = true;
      }
    }
  }
  return worst;
}

/// Binary search for the maximum load capacitance that keeps `mid`'s NLDM output slew
/// <= `target_slew_s` (exact port of OpenROAD RepairDesign::findSlewLoadCap).
float findSlewLoadCap(ieco::MasterId mid, const std::vector<ClampedInArc>& in_arcs,
                      std::string_view out_term, float target_slew_s,
                      const ieco::TimingView& tv) {
  if (!std::isfinite(target_slew_s) || target_slew_s <= 0.0f || in_arcs.empty()) {
    return std::numeric_limits<float>::infinity();
  }
  const float r_drv = tv.masterDriveResistance(mid, ieco::CornerMode::kLate);
  if (!std::isfinite(r_drv) || r_drv <= 0.0f) {
    return std::numeric_limits<float>::infinity();
  }
  bool ok = false;
  double cap1 = 0.0;
  double cap2 = static_cast<double>(target_slew_s) / static_cast<double>(r_drv) * 2.0;
  if (cap2 <= 1e-18) cap2 = 1e-14;
  float s2 = predictMasterOutSlew(mid, in_arcs, out_term, static_cast<float>(cap2), tv, ok);
  if (!ok) return std::numeric_limits<float>::infinity();
  for (int expand = 0; expand < 12 && s2 < target_slew_s; ++expand) {
    cap1 = cap2;
    cap2 *= 2.0;
    s2 = predictMasterOutSlew(mid, in_arcs, out_term, static_cast<float>(cap2), tv, ok);
    if (!ok) return std::numeric_limits<float>::infinity();
  }
  for (int iter = 0; iter < 18 && std::abs(cap2 - cap1) > std::max(cap1, cap2) * 0.01; ++iter) {
    const double mid_c = 0.5 * (cap1 + cap2);
    const float sm = predictMasterOutSlew(mid, in_arcs, out_term, static_cast<float>(mid_c), tv, ok);
    if (!ok) break;
    if (sm < target_slew_s) {
      cap1 = mid_c;
    } else {
      cap2 = mid_c;
    }
  }
  return static_cast<float>(cap1);
}

struct SubtreeRepairState {
  BufferedNetPtr node;
  double cap_f = 0.0;
  float max_load_slew_s = std::numeric_limits<float>::infinity();
  double wire_len_m = 0.0;
  uint32_t fanout = 0;
};

}  // namespace

RepairDesignResult runRepairDesign(ieco::EcoSession& session,
                                   analysis::ParasiticEstimator& parasitics,
                                   const analysis::TechDesignScale& scale,
                                   legalizer::IncrementalAbacus* abacus,
                                   const RepairDesignOptions& opts) {
  RepairDesignResult res;
  auto& dv = session.design();
  auto& tv = session.timing();
  if (!dv.isAttached() || !tv.isAttached()) return res;

  tv.updateIncremental();
  const auto gm_before = tv.globalMetrics();
  res.slew_vios_before = gm_before.slew_violations;
  res.cap_vios_before = gm_before.cap_violations;
  res.fanout_vios_before = gm_before.fanout_violations;

  const auto ceiling = detail::boundedFanout(opts.max_fanout_override,
                                             detail::boundedFanout(tv.designMaxFanoutLimit()));
  const auto limits = opts.allow_buffering
                          ? detail::repeaterFanoutLimits(dv, tv, false, opts.respect_dont_use, ceiling)
                          : std::vector<uint32_t>(dv.numMasters(), ceiling);
  const auto ladder = collectBufferLadder(dv, tv, scale, opts.respect_dont_use, limits);
  uint32_t max_buffer_fanout = 0;
  for (const auto& b : ladder) max_buffer_fanout = std::max(max_buffer_fanout, b.max_fanout);
  const float slew_rc_factor = calibrateSlewRcFactor(ladder, tv, scale);
  float r_strongest_buf = std::numeric_limits<float>::max();
  for (const auto& b : ladder) r_strongest_buf = std::min(r_strongest_buf, b.drive_res_ohm);
  if (!std::isfinite(r_strongest_buf) || r_strongest_buf >= 1e9f) r_strongest_buf = 50.0f;

  const uint32_t max_buf_budget =
      (opts.max_buffers > 0) ? opts.max_buffers : std::max<uint32_t>(32u, dv.aliveInstCount() / 4);
  const auto macro_obs = collectMacroObstacles(dv);
  const float cap_scale = std::clamp(1.0f - opts.cap_margin, 0.5f, 2.0f);
  const float slew_scale = std::clamp(1.0f - opts.slew_margin, 0.5f, 2.0f);
  const double dbu_per_m = std::max(1.0, static_cast<double>(dv.dbuPerMicron())) * 1e6;
  const float ref_buf_in_slew = std::max(scale.slew_typ, 15e-12f);

  // Track macro- and blockage-aware placeable utilization directly from DesignView so
  // utilization ceiling is enforced strictly even when abacus == nullptr (e.g., kMidplace!).
  const double core_area_dbu2 = analysis::computePlaceableAreaDbu2(dv);
  double live_cell_area_dbu2 = analysis::computeMovableStdCellAreaDbu2(dv);
  auto utilExceeded = [&]() -> bool {
    if ((live_cell_area_dbu2 / core_area_dbu2) >= opts.max_utilization) return true;
    if (abacus && abacus->active() && abacus->averageSubrowUtilization() >= opts.max_utilization) {
      return true;
    }
    return false;
  };

  const ieco::RoutingView* live_routing =
      (session.routing().isAttached() && !opts.pre_placement) ? &session.routing() : nullptr;
  const uint32_t orig_net_slots = dv.numNetSlots();
  std::unordered_set<ieco::NetId> gr_dirty_nets;
  std::unordered_set<ieco::NetId> edited_nets_seen;
  auto recordEditedNet = [&](ieco::NetId nid) {
    if (nid == ieco::kInvalidId) return;
    if (edited_nets_seen.insert(nid).second && opts.edited_nets_out != nullptr &&
        nid < orig_net_slots) {
      opts.edited_nets_out->push_back(nid);
    }
  };
  auto recordMovedInstNets = [&](const std::vector<ieco::InstId>& moved_insts) {
    for (ieco::InstId mi : moved_insts) {
      if (!dv.isInstAlive(mi)) continue;
      for (ieco::PinId mp : dv.instPins(mi)) {
        if (!dv.isPinAlive(mp)) continue;
        const ieco::NetId mn = dv.pinNet(mp);
        if (mn != ieco::kInvalidId && dv.isNetAlive(mn)) {
          gr_dirty_nets.insert(mn);
        }
      }
    }
  };
  for (uint32_t pass = 0; pass < opts.max_passes; ++pass) {
    if (opts.max_nets_to_edit > 0 && edited_nets_seen.size() >= opts.max_nets_to_edit) break;
    bool pass_changed = false;
    const auto rev_topo_nets = buildReverseTopoNetOrder(dv, tv);

    // Pre-scan all nets ONCE in reverse-topological order while timing is clean
    // (before mutating any cell/net in this pass) and freeze per-violating-net electrical
    // baselines (slacks, input arcs, parent-net cap guards) so the mutating loop NEVER
    // triggers per-edit full-chip OpenSTA propagations mid-pass (R04)!
    struct ParentNetCapGuard {
      ieco::NetId net = ieco::kInvalidId;
      std::vector<std::pair<std::string, float>> pins;
      float max_allowed_delta_c = std::numeric_limits<float>::infinity();
      float max_allowed_total_pin_c = std::numeric_limits<float>::infinity();
      // Pass-local cap ledger baseline already reflected in `netTotalCap(net)` when this guard
      // was built (0 during initial clean pre-scan; current ledger value on live rebuilds).
      float base_ledger_dc = 0.0f;
    };
    struct PassViolNet {
      ieco::NetId nid = ieco::kInvalidId;
      bool cap_viol = false;
      bool fo_viol = false;
      bool drv_slew_viol = false;
      bool load_slew_viol = false;
      bool raw_cap_viol = false;
      bool raw_drv_slew_viol = false;
      bool raw_load_slew_viol = false;
      bool wire_viol = false;
      float wf_cap_scale = 1.0f;
      float risk_ratio = 0.0f;
      float worst_load_slew_lim = std::numeric_limits<float>::infinity();
      float frozen_raw_cap = 0.0f;
      float frozen_eff_cap = 0.0f;
      float frozen_drv_early_slack = std::numeric_limits<float>::infinity();
      float frozen_drv_late_slack = std::numeric_limits<float>::infinity();
      std::vector<ClampedInArc> frozen_in_arcs;
      std::vector<ParentNetCapGuard> frozen_in_guards;
      std::vector<ieco::NetId> frozen_in_nets;
      std::unordered_set<ieco::PinId> frozen_crit_sinks;
    };
    std::vector<PassViolNet> viol_nets;
    std::unordered_map<ieco::MasterId, std::vector<ieco::MasterId>> sorted_equiv_cache;
    std::unordered_map<ieco::NetId, float> pass_net_cap_delta;
    std::unordered_set<ieco::NetId> upstream_mutated_nets;

    auto collectLiveNonClockInputNets = [&](ieco::InstId inst) -> std::vector<ieco::NetId> {
      std::vector<ieco::NetId> inets;
      for (ieco::PinId ip : dv.instPins(inst)) {
        if (!dv.isPinAlive(ip) || dv.pinDir(ip) != ieco::PinDir::kInput) continue;
        const ieco::NetId inet = dv.pinNet(ip);
        if (inet == ieco::kInvalidId || !dv.isNetAlive(inet) || dv.isClockNet(inet) ||
            tv.isClockNet(inet)) {
          continue;
        }
        inets.push_back(inet);
      }
      std::sort(inets.begin(), inets.end());
      inets.erase(std::unique(inets.begin(), inets.end()), inets.end());
      return inets;
    };

    auto buildParentNetCapGuards = [&](ieco::InstId drv_inst, float out_sl,
                                       std::vector<ieco::NetId>& out_in_nets,
                                       std::vector<ParentNetCapGuard>& out_guards) {
      out_in_nets.clear();
      out_guards.clear();
      const float sib_tight_ceil = std::max(2.0f * scale.d_fo4, 80e-12f);
      const float sib_gap_s = std::max(1.5f * scale.d_fo4, 60e-12f);
      std::unordered_map<ieco::NetId, std::vector<ieco::PinId>> net_to_in_pins;
      for (ieco::PinId ip : dv.instPins(drv_inst)) {
        if (!dv.isPinAlive(ip) || dv.pinDir(ip) != ieco::PinDir::kInput) continue;
        const ieco::NetId inet = dv.pinNet(ip);
        if (inet == ieco::kInvalidId || !dv.isNetAlive(inet) || dv.isClockNet(inet) ||
            tv.isClockNet(inet)) {
          continue;
        }
        net_to_in_pins[inet].push_back(ip);
      }
      std::vector<ieco::NetId> sorted_inets;
      sorted_inets.reserve(net_to_in_pins.size());
      for (const auto& [inet, _] : net_to_in_pins) sorted_inets.push_back(inet);
      std::sort(sorted_inets.begin(), sorted_inets.end());
      for (ieco::NetId inet : sorted_inets) {
        const auto& in_pins = net_to_in_pins.at(inet);
        out_in_nets.push_back(inet);
        const ieco::PinId idrv = dv.netDriverPin(inet);
        if (idrv == ieco::kInvalidId || !dv.isPinAlive(idrv)) continue;
        const float imcap = tv.pinMaxCapLimit(idrv);
        const float icap = tv.netTotalCap(inet, ieco::CornerMode::kLate);
        if (!std::isfinite(imcap) || imcap <= 0.0f || !std::isfinite(icap)) continue;
        ParentNetCapGuard guard;
        guard.net = inet;
        guard.base_ledger_dc =
            pass_net_cap_delta.count(inet) ? pass_net_cap_delta.at(inet) : 0.0f;
        float cur_pin_sum = 0.0f;
        bool pins_valid = true;
        for (ieco::PinId ip : in_pins) {
          const float pcap = tv.pinInputCap(ip, ieco::CornerMode::kLate);
          if (!std::isfinite(pcap) || pcap <= 0.0f) {
            pins_valid = false;
            break;
          }
          cur_pin_sum += pcap;
          guard.pins.emplace_back(std::string(dv.pinTermName(ip)), pcap);
        }
        if (!pins_valid || guard.pins.empty()) continue;

        bool has_tighter_crit_sibling = false;
        const float idrv_sl = tv.pinWorstSlack(idrv, ieco::CornerMode::kLate);
        const bool net_has_crit = std::isfinite(idrv_sl) && idrv_sl < sib_tight_ceil &&
                                  (!std::isfinite(out_sl) || idrv_sl < out_sl - sib_gap_s);
        if (net_has_crit) {
          const auto ipins = dv.netPins(inet);
          if (ipins.size() <= 256u) {
            std::unordered_set<ieco::PinId> own_pins(in_pins.begin(), in_pins.end());
            for (ieco::PinId sib : ipins) {
              if (sib == idrv || own_pins.count(sib) > 0 || !dv.isPinAlive(sib)) continue;
              const float sib_sl = tv.pinWorstSlack(sib, ieco::CornerMode::kLate);
              if (!std::isfinite(sib_sl) || sib_sl >= sib_tight_ceil) continue;
              if (!std::isfinite(out_sl) || sib_sl < out_sl - sib_gap_s) {
                has_tighter_crit_sibling = true;
                break;
              }
            }
          } else {
            has_tighter_crit_sibling = true;
          }
        }
        guard.max_allowed_delta_c = std::max(0.0f, imcap * 0.95f - icap);
        if (has_tighter_crit_sibling) {
          const float crit_delta = std::max(0.0f, imcap * 0.70f - icap);
          guard.max_allowed_delta_c = std::min(guard.max_allowed_delta_c, crit_delta);
          guard.max_allowed_total_pin_c = cur_pin_sum * 1.50f;
        }
        out_guards.push_back(std::move(guard));
      }
    };
    for (ieco::NetId nid : rev_topo_nets) {
      if (!dv.isNetAlive(nid)) continue;
      if (opts.allowed_nets != nullptr && !opts.allowed_nets->count(nid)) continue;
      if (opts.respect_dont_touch && dv.isDontTouchNet(nid)) continue;

      const ieco::PinId drv = dv.netDriverPin(nid);
      if (drv == ieco::kInvalidId || !dv.isPinAlive(drv)) continue;
      bool is_icg_net = false;
      if (!dv.pinIsIoPort(drv)) {
        const ieco::InstId di_chk = dv.pinInst(drv);
        if (di_chk != ieco::kInvalidId && dv.isInstAlive(di_chk) &&
            tv.isMasterClockGating(dv.instMaster(di_chk))) {
          is_icg_net = true;
        }
      }
      const bool is_cts_clk_net = dv.isClockNet(nid) || tv.isClockNet(nid);
      if ((is_cts_clk_net || tv.isClockPin(drv)) && !is_icg_net) continue;
      if (is_icg_net && opts.pre_placement) continue;

      const auto pins = dv.netPins(nid);
      size_t sink_cnt = 0;
      uint32_t non_io_drv_cnt = 0;
      bool has_inout = false;
      int32_t min_x = std::numeric_limits<int32_t>::max();
      int32_t max_x = std::numeric_limits<int32_t>::min();
      int32_t min_y = std::numeric_limits<int32_t>::max();
      int32_t max_y = std::numeric_limits<int32_t>::min();
      for (ieco::PinId p : pins) {
        if (!dv.isPinAlive(p)) continue;
        if (dv.pinDir(p) == ieco::PinDir::kInout) {
          has_inout = true;
          break;
        }
        if (!dv.pinIsIoPort(p)) {
          const ieco::InstId pi = dv.pinInst(p);
          if (pi != ieco::kInvalidId && dv.isInstAlive(pi) &&
              tv.isMasterThreeState(dv.instMaster(pi))) {
            has_inout = true;
            break;
          }
        }
        if (!dv.pinIsIoPort(p) && dv.pinDir(p) == ieco::PinDir::kOutput) {
          ++non_io_drv_cnt;
        }
        if (p != drv) ++sink_cnt;
        if (opts.max_wire_length_m > 0.0 ||
            (!opts.allow_buffering && !opts.pre_placement && live_routing != nullptr)) {
          const auto pl = dv.pinLocation(p);
          min_x = std::min(min_x, pl.x);
          max_x = std::max(max_x, pl.x);
          min_y = std::min(min_y, pl.y);
          max_y = std::max(max_y, pl.y);
        }
      }
      if (has_inout || non_io_drv_cnt > 1u || sink_cnt == 0) continue;

      const bool is_pre_cts_multi_sink_icg =
          is_icg_net && !tv.isPropagatedClock() && (sink_cnt > 4u);
      const float raw_max_cap = tv.pinMaxCapLimit(drv);
      const auto eff_max_fo = detail::boundedFanout(tv.pinMaxFanoutLimit(drv), ceiling);

      const float raw_cap_measured = tv.netTotalCap(nid, ieco::CornerMode::kLate);
      const float cap = detail::forecastPreCtsIcgLoadCapF(
          is_icg_net, tv.isPropagatedClock(), sink_cnt, raw_cap_measured, scale.c_buf_typ,
          scale.c_wire_base);
      // In Post-GR zero-buffer headroom mode (`!allow_buffering`),
      // compute congestion-coupled GR->DR detour wire-cap derating across the net bbox
      // so weak drivers crossing congested GCells get proactive drive headroom before DR!
      float eff_net_cap = cap;
      float wf_cap_scale = 1.0f;
      const bool need_pin_cap_split =
          !is_pre_cts_multi_sink_icg && std::isfinite(cap) && cap > 0.0f &&
          (opts.enable_wire_fraction_risk ||
           (!opts.allow_buffering && !opts.pre_placement && live_routing != nullptr &&
            min_x <= max_x));
      float pin_cap_sum = 0.0f;
      if (need_pin_cap_split) {
        for (ieco::PinId p : pins) {
          if (p == drv || !dv.isPinAlive(p)) continue;
          const float pc = tv.pinInputCap(p, ieco::CornerMode::kLate);
          if (std::isfinite(pc) && pc > 0.0f) pin_cap_sum += pc;
        }
      }
      if (!is_pre_cts_multi_sink_icg && !opts.allow_buffering && !opts.pre_placement &&
          live_routing != nullptr && std::isfinite(cap) && cap > 0.0f && min_x <= max_x) {
        const auto dloc = dv.pinLocation(drv);
        float max_ovf = live_routing->congestionOverflowAt(dloc);
        const int32_t mid_x = min_x + (max_x - min_x) / 2;
        const int32_t mid_y = min_y + (max_y - min_y) / 2;
        max_ovf = std::max(max_ovf, live_routing->congestionOverflowAt({mid_x, mid_y}));
        max_ovf = std::max(max_ovf, live_routing->congestionOverflowAt({min_x, min_y}));
        max_ovf = std::max(max_ovf, live_routing->congestionOverflowAt({max_x, max_y}));
        max_ovf = std::max(max_ovf, live_routing->congestionOverflowAt({min_x, max_y}));
        max_ovf = std::max(max_ovf, live_routing->congestionOverflowAt({max_x, min_y}));
        const float detour_mult =
            detail::computeCongestionDetourCapMultiplier(max_ovf, parasitics.hasCapTableModel());
        if (detour_mult > 1.001f) {
          const float wire_cap = std::max(0.0f, cap - pin_cap_sum);
          eff_net_cap = pin_cap_sum + wire_cap * detour_mult;
        }
      }
      if (opts.enable_wire_fraction_risk && !is_pre_cts_multi_sink_icg && std::isfinite(cap) &&
          cap > 1.0e-18f) {
        const float wire_cap = std::max(0.0f, cap - pin_cap_sum);
        const float fw = std::clamp(wire_cap / cap, 0.0f, 1.0f);
        if (fw >= opts.min_wire_fraction) {
          wf_cap_scale =
              detail::computeWireFractionCapTargetScale(pin_cap_sum, wire_cap, opts.wire_risk_k);
        }
      }
      const float net_cap_scale = std::min(cap_scale, wf_cap_scale);

      float d_slw = 0.0f;
      float d_mslw = std::numeric_limits<float>::infinity();
      float worst_ld_lim = std::numeric_limits<float>::infinity();
      float worst_ld_ratio = 0.0f;
      if (!is_pre_cts_multi_sink_icg) {
        d_mslw = tv.pinMaxSlewLimit(drv);
        if (std::isfinite(d_mslw) && d_mslw > 0.0f) {
          d_slw = std::max(tv.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                           tv.pinSlew(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
        }
        for (ieco::PinId p : pins) {
          if (p == drv || !dv.isPinAlive(p)) continue;
          const float mslw = tv.pinMaxSlewLimit(p);
          if (!std::isfinite(mslw) || mslw <= 0.0f) continue;
          worst_ld_lim = std::min(worst_ld_lim, mslw);
          const float slw = std::max(tv.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                                     tv.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
          if (std::isfinite(slw) && slw > 0.0f) {
            worst_ld_ratio = std::max(worst_ld_ratio, slw / mslw);
          }
        }
      }

      const auto vflags = detail::classifyDrvViolation(
          cap, eff_net_cap, raw_max_cap, net_cap_scale, d_slw, d_mslw, worst_ld_ratio, slew_scale);
      const bool cap_v = vflags.margined_cap || vflags.raw_cap;
      const bool fo_v = !is_cts_clk_net && (sink_cnt > eff_max_fo);
      const bool drv_slew_v = vflags.margined_drv_slew || vflags.raw_drv_slew;
      const bool load_slew_v = vflags.margined_load_slew || vflags.raw_load_slew;

      bool wire_v = false;
      if (opts.max_wire_length_m > 0.0 && min_x <= max_x) {
        const double hpwl_m =
            (static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y)) / dbu_per_m;
        if (hpwl_m > opts.max_wire_length_m) wire_v = true;
      }

      if (cap_v || fo_v || drv_slew_v || load_slew_v || wire_v) {
        const float risk_ratio =
            (std::isfinite(raw_max_cap) && raw_max_cap > 0.0f && std::isfinite(eff_net_cap))
                ? (eff_net_cap / std::max(raw_max_cap * net_cap_scale, 1.0e-18f))
                : worst_ld_ratio;
        PassViolNet pvn;
        pvn.nid = nid;
        pvn.cap_viol = cap_v;
        pvn.fo_viol = fo_v;
        pvn.drv_slew_viol = drv_slew_v;
        pvn.load_slew_viol = load_slew_v;
        pvn.raw_cap_viol = vflags.raw_cap;
        pvn.raw_drv_slew_viol = vflags.raw_drv_slew;
        pvn.raw_load_slew_viol = vflags.raw_load_slew;
        pvn.wire_viol = wire_v;
        pvn.wf_cap_scale = wf_cap_scale;
        pvn.risk_ratio = risk_ratio;
        pvn.worst_load_slew_lim = worst_ld_lim;
        pvn.frozen_raw_cap = cap;
        pvn.frozen_eff_cap = eff_net_cap;
        // Freeze timing-dependent driver slacks, input arcs, and parent-net cap guards while
        // timing is clean so the mutating loop does NOT force sta_->updateTiming() per edit (R04)!
        if (!dv.pinIsIoPort(drv)) {
          const ieco::InstId drv_inst = dv.pinInst(drv);
          if (drv_inst != ieco::kInvalidId && dv.isInstAlive(drv_inst)) {
            pvn.frozen_drv_early_slack = tv.pinWorstSlack(drv, ieco::CornerMode::kEarly);
            pvn.frozen_drv_late_slack = tv.pinWorstSlack(drv, ieco::CornerMode::kLate);
            pvn.frozen_in_arcs = collectClampedInputArcs(dv, tv, drv_inst, scale);
            if (!is_icg_net && !dv.isInstFixed(drv_inst) &&
                (!opts.respect_dont_touch ||
                 (!dv.isInstDontTouch(drv_inst) && !dv.isInstProtected(drv_inst)))) {
              buildParentNetCapGuards(drv_inst, pvn.frozen_drv_late_slack, pvn.frozen_in_nets,
                                      pvn.frozen_in_guards);
            }
          }
        }
        // Freeze negative-slack sink pins while timing is clean so fanout splitting
        // never triggers lazy full-chip OpenSTA updates mid-pass (R04).
        if (opts.allow_buffering && (sink_cnt > 16u || fo_v)) {
          for (ieco::PinId sp : pins) {
            if (sp == drv || !dv.isPinAlive(sp)) continue;
            const float s = tv.pinWorstSlack(sp, ieco::CornerMode::kLate);
            if (std::isfinite(s) && s < 0.0f) {
              pvn.frozen_crit_sinks.insert(sp);
            }
          }
        }
        viol_nets.push_back(std::move(pvn));
      }
    }
    if (opts.enable_wire_fraction_risk && opts.max_nets_to_edit > 0 && viol_nets.size() > 1u) {
      std::stable_sort(viol_nets.begin(), viol_nets.end(),
                       [](const PassViolNet& a, const PassViolNet& b) {
                         return a.risk_ratio > b.risk_ratio;
                       });
    }

    // Topological wave-batched pass execution: independent nets repair with zero mid-wave
    // STA syncs; upstream-mutated downstream nets defer to the next sub-wave and share a
    // single authoritative tv.updateIncremental() at the wave boundary (never per net!).
    std::vector<const PassViolNet*> active_wave;
    active_wave.reserve(viol_nets.size());
    for (const auto& vn_item : viol_nets) active_wave.push_back(&vn_item);
    std::vector<const PassViolNet*> deferred_wave;
    bool sta_dirty_in_wave = false;
    constexpr int kMaxSubwavesPerPass = 4;

    for (int subwave = 0; subwave < kMaxSubwavesPerPass && !active_wave.empty(); ++subwave) {
      deferred_wave.clear();
      for (const PassViolNet* vn_ptr : active_wave) {
        const auto& vn = *vn_ptr;
        if (opts.max_nets_to_edit > 0 && edited_nets_seen.size() >= opts.max_nets_to_edit) break;
      const ieco::NetId nid = vn.nid;
      if (!dv.isNetAlive(nid)) continue;
      if (opts.respect_dont_touch && dv.isDontTouchNet(nid)) continue;

      const ieco::PinId drv = dv.netDriverPin(nid);
      if (drv == ieco::kInvalidId || !dv.isPinAlive(drv)) continue;
      bool is_icg_net = false;
      if (!dv.pinIsIoPort(drv)) {
        const ieco::InstId di_chk = dv.pinInst(drv);
        if (di_chk != ieco::kInvalidId && dv.isInstAlive(di_chk) &&
            tv.isMasterClockGating(dv.instMaster(di_chk))) {
          is_icg_net = true;
        }
      }
      const bool is_cts_clk_net = dv.isClockNet(nid) || tv.isClockNet(nid);
      if ((is_cts_clk_net || tv.isClockPin(drv)) && !is_icg_net) continue;
      if (is_icg_net && opts.pre_placement) continue;

      const auto pins = dv.netPins(nid);
      std::vector<ieco::PinId> sinks;
      uint32_t non_io_drv_cnt = 0;
      bool has_inout = false;
      for (ieco::PinId p : pins) {
        if (!dv.isPinAlive(p)) continue;
        if (dv.pinDir(p) == ieco::PinDir::kInout) {
          has_inout = true;
          break;
        }
        if (!dv.pinIsIoPort(p)) {
          const ieco::InstId pi = dv.pinInst(p);
          if (pi != ieco::kInvalidId && dv.isInstAlive(pi) &&
              tv.isMasterThreeState(dv.instMaster(pi))) {
            has_inout = true;
            break;
          }
        }
        if (!dv.pinIsIoPort(p) && dv.pinDir(p) == ieco::PinDir::kOutput) {
          ++non_io_drv_cnt;
        }
        if (p != drv) sinks.push_back(p);
      }
      if (has_inout || non_io_drv_cnt > 1u || sinks.empty()) continue;

      const bool is_pre_cts_multi_sink_icg =
          is_icg_net && !tv.isPropagatedClock() && (sinks.size() > 4u);
      const float net_cap_scale = std::min(cap_scale, vn.wf_cap_scale);
      const float raw_max_cap = tv.pinMaxCapLimit(drv);
      const float eff_max_cap = std::isfinite(raw_max_cap)
                                    ? (raw_max_cap * net_cap_scale)
                                    : std::numeric_limits<float>::infinity();
      const auto eff_max_fo = detail::boundedFanout(tv.pinMaxFanoutLimit(drv), ceiling);
      const float raw_drv_max_slew = tv.pinMaxSlewLimit(drv);
      const float eff_drv_max_slew =
          (std::isfinite(raw_drv_max_slew) && raw_drv_max_slew > 0.0f)
              ? (raw_drv_max_slew * slew_scale)
              : std::numeric_limits<float>::infinity();

      bool driver_resized_this_net = false;
      std::vector<ClampedInArc> drv_in_arcs;
      std::string drv_out_term;
      float active_drv_early_slack = vn.frozen_drv_early_slack;
      float active_drv_late_slack = vn.frozen_drv_late_slack;

      // Step 1: Exact NLDM Driver Slew & Cap Sizing (OpenROAD repairDriverSlew parity)
      // while preserving ParentNetCapGuard, DLY* hold protection, and IncrementalAbacus!
      if (!dv.pinIsIoPort(drv)) {
        const ieco::InstId drv_inst = dv.pinInst(drv);
        const bool drv_alive = (drv_inst != ieco::kInvalidId && dv.isInstAlive(drv_inst));
        bool upstream_invalidated = false;
        std::vector<ieco::NetId> live_in_nets;
        if (drv_alive) {
          // Validate live input-net identity against frozen pre-scan state (in risk-sorted
          // mode, an earlier applyBufferTree() or upstream resize can move a sink onto a new
          // buffer net or alter parent drive/slew before this downstream driver is processed).
          live_in_nets = collectLiveNonClockInputNets(drv_inst);
          if (!is_icg_net && live_in_nets != vn.frozen_in_nets) {
            upstream_invalidated = true;
          } else {
            for (ieco::NetId inet : live_in_nets) {
              if (upstream_mutated_nets.count(inet) > 0) {
                upstream_invalidated = true;
                break;
              }
            }
          }
          if (upstream_invalidated) {
            if (sta_dirty_in_wave) {
              if (subwave + 1 < kMaxSubwavesPerPass) {
                deferred_wave.push_back(vn_ptr);
                continue;
              }
              if (pass + 1u < opts.max_passes) {
                continue;
              }
              // Route A batch-boundary discipline: never trigger per-net full-chip
              // tv.updateIncremental() inside the final subwave. Under dual-corner hold
              // checking defer safely; otherwise reuse the clean wave-start frozen estimates.
              if (opts.check_hold && tv.hasDualCorner()) {
                continue;
              }
              upstream_invalidated = false;
            } else {
              active_drv_early_slack = tv.pinWorstSlack(drv, ieco::CornerMode::kEarly);
              active_drv_late_slack = tv.pinWorstSlack(drv, ieco::CornerMode::kLate);
              drv_out_term = std::string(dv.pinTermName(drv));
              drv_in_arcs = collectClampedInputArcs(dv, tv, drv_inst, scale);
            }
          }
        }
        if (drv_alive && !dv.isInstFixed(drv_inst) &&
            (!opts.respect_dont_touch ||
             (!dv.isInstDontTouch(drv_inst) && !dv.isInstProtected(drv_inst)))) {
          const ieco::MasterId cur_mid = dv.instMaster(drv_inst);
          const double cur_area = static_cast<double>(dv.masterSize(cur_mid).area());
          const float cur_res = tv.masterDriveResistance(cur_mid, ieco::CornerMode::kLate);
          const float cur_mcap = tv.masterMaxCap(cur_mid);
          // Use frozen clean-pass caps + incremental pass Cin ledger (R04: zero STA trigger mid-pass!).
          const float ledger_dc =
              pass_net_cap_delta.count(nid) ? pass_net_cap_delta.at(nid) : 0.0f;
          const float raw_net_cap = std::max(0.0f, vn.frozen_raw_cap + ledger_dc);
          const float net_cap = std::max(0.0f, vn.frozen_eff_cap + ledger_dc);
          const bool need_cap = std::isfinite(net_cap) && net_cap > eff_max_cap;
          const bool fo_viol = !is_cts_clk_net && (sinks.size() > eff_max_fo);

          if (!upstream_invalidated) {
            drv_out_term = std::string(dv.pinTermName(drv));
            drv_in_arcs = vn.frozen_in_arcs;
          }
          bool cur_slew_ok = false;
          const float cur_pred_slew =
              predictMasterOutSlew(cur_mid, drv_in_arcs, drv_out_term, net_cap, tv, cur_slew_ok);
          bool cur_raw_slew_ok = cur_slew_ok;
          const float cur_pred_raw_slew =
              (std::abs(net_cap - raw_net_cap) <= 1.0e-20f)
                  ? cur_pred_slew
                  : predictMasterOutSlew(cur_mid, drv_in_arcs, drv_out_term, raw_net_cap, tv,
                                         cur_raw_slew_ok);
          const bool need_drv_slew =
              vn.drv_slew_viol || vn.load_slew_viol ||
              (cur_slew_ok && std::isfinite(eff_drv_max_slew) && cur_pred_slew > eff_drv_max_slew);

          // Per-driver early-hold filter in speculative headroom or wire-risk mode
          // (`(!allow_buffering || enable_wire_fraction_risk) && check_hold`): check ONLY strictly
          // unmargined raw violations so margined/wire-risk triggers never upsize hold-tight
          // drivers (while wire-risk mode remains free to insert hold-safe repeater buffers).
          const bool is_hard_raw_cap =
              vn.raw_cap_viol ||
              (std::isfinite(raw_max_cap) && std::isfinite(raw_net_cap) &&
               (raw_net_cap > raw_max_cap));
          const bool is_hard_raw_slew =
              vn.raw_drv_slew_viol || vn.raw_load_slew_viol ||
              (!is_pre_cts_multi_sink_icg && cur_raw_slew_ok && std::isfinite(raw_drv_max_slew) &&
               (cur_pred_raw_slew > raw_drv_max_slew));
          const bool skip_spec_for_hold =
              (!opts.allow_buffering || opts.enable_wire_fraction_risk) && opts.check_hold &&
              tv.hasDualCorner() &&
              detail::shouldSkipSpeculativeUpsizeForHold(
                  is_hard_raw_cap || is_hard_raw_slew, active_drv_early_slack,
                  opts.hold_floor_s);

          static const std::vector<ieco::MasterId> kEmptyEquivs;
          const std::vector<ieco::MasterId>* equivs_ptr = &kEmptyEquivs;
          if (!skip_spec_for_hold) {
            auto it = sorted_equiv_cache.find(cur_mid);
            if (it == sorted_equiv_cache.end()) {
              auto eq = tv.equivMasters(cur_mid);
              std::sort(eq.begin(), eq.end(), [&](ieco::MasterId a, ieco::MasterId b) {
                const int64_t aa = dv.masterSize(a).area();
                const int64_t ab = dv.masterSize(b).area();
                if (aa != ab) return aa < ab;
                const float ra = tv.masterDriveResistance(a, ieco::CornerMode::kLate);
                const float rb = tv.masterDriveResistance(b, ieco::CornerMode::kLate);
                if (ra != rb) return ra < rb;
                return a < b;
              });
              it = sorted_equiv_cache.emplace(cur_mid, std::move(eq)).first;
            }
            equivs_ptr = &it->second;
          }
          const auto& equivs = *equivs_ptr;

          const bool cur_is_dly = analysis::isDelayCellName(dv.masterName(cur_mid));
          const std::string_view drv_iname = dv.instName(drv_inst);
          const bool is_hold_inst =
              drv_iname.rfind("hold_", 0) == 0 ||
              (cur_is_dly && active_drv_early_slack < 120e-12f);

          // Source-side input-net protection: use frozen pre-scan guards when inputs are
          // unchanged, or rebuild live guards against current input nets if an upstream net
          // was buffered/resized earlier in this pass.
          std::vector<ParentNetCapGuard> rebuilt_in_guards;
          std::vector<ieco::NetId> rebuilt_in_nets;
          if (upstream_invalidated && !is_icg_net) {
            buildParentNetCapGuards(drv_inst, active_drv_late_slack, rebuilt_in_nets,
                                    rebuilt_in_guards);
          }
          const auto& in_guards =
              (upstream_invalidated && !is_icg_net) ? rebuilt_in_guards : vn.frozen_in_guards;
          const auto& drv_input_nets =
              (upstream_invalidated && !is_icg_net) ? rebuilt_in_nets : vn.frozen_in_nets;
          auto candidateViolatesInputGuards = [&](ieco::MasterId cand) -> bool {
            for (const auto& g : in_guards) {
              float total_old = 0.0f;
              float total_new = 0.0f;
              for (const auto& [term_name, old_c] : g.pins) {
                const float c_r =
                    tv.masterPinCap(cand, term_name, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
                const float c_f =
                    tv.masterPinCap(cand, term_name, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
                if (!std::isfinite(c_r) && !std::isfinite(c_f)) return true;
                const float c_new =
                    std::max(std::isfinite(c_r) ? c_r : 0.0f, std::isfinite(c_f) ? c_f : 0.0f);
                total_old += old_c;
                total_new += c_new;
              }
              const float delta_c = total_new - total_old;
              const float prior_dc =
                  (pass_net_cap_delta.count(g.net) ? pass_net_cap_delta.at(g.net) : 0.0f) -
                  g.base_ledger_dc;
              if (prior_dc + delta_c > g.max_allowed_delta_c + 1e-18f) return true;
              if (std::isfinite(g.max_allowed_total_pin_c) &&
                  total_new > g.max_allowed_total_pin_c + 1e-18f) {
                return true;
              }
            }
            return false;
          };

          const float target_out_slew = std::min(
              eff_drv_max_slew,
              std::isfinite(vn.worst_load_slew_lim)
                  ? (vn.worst_load_slew_lim * slew_scale)
                  : std::numeric_limits<float>::infinity());
          const double fallback_area_mult =
              (!opts.allow_buffering || (is_icg_net && tv.isPropagatedClock())) ? 100.0 : 3.0;

          // Only throttle area growth on speculative margins when even the congestion-detour
          // derated cap is safely under `raw_max_cap` AND local overflow is severe (> 2.5)!
          const bool speculative_hotspot =
              !opts.allow_buffering && live_routing != nullptr &&
              live_routing->congestionOverflowAt(dv.instLocation(drv_inst)) > 2.5f &&
              (!std::isfinite(raw_max_cap) || !std::isfinite(net_cap) || net_cap <= raw_max_cap) &&
              (!cur_slew_ok || !std::isfinite(raw_drv_max_slew) ||
               cur_pred_slew <= raw_drv_max_slew);

          ieco::MasterId best_exact = ieco::kInvalidId;
          ieco::MasterId best_partial = ieco::kInvalidId;
          double best_partial_score = std::numeric_limits<double>::infinity();

          for (ieco::MasterId cand : equivs) {
            if (cand == cur_mid) continue;
            if (opts.respect_dont_use && dv.isDontUseMaster(cand)) continue;
            const bool cand_is_dly = analysis::isDelayCellName(dv.masterName(cand));
            if (!cur_is_dly && cand_is_dly) continue;
            if (is_hold_inst && cur_is_dly && !cand_is_dly) continue;
            if (!in_guards.empty() && candidateViolatesInputGuards(cand)) continue;
            const double cand_area = static_cast<double>(dv.masterSize(cand).area());
            const double delta_area = cand_area - cur_area;
            if (speculative_hotspot && delta_area > 0.0) continue;
            if (delta_area > 0.0 &&
                ((live_cell_area_dbu2 + delta_area) / core_area_dbu2) > opts.max_utilization) {
              continue;
            }
            const float cand_res = tv.masterDriveResistance(cand, ieco::CornerMode::kLate);
            const float cand_mcap = tv.masterMaxCap(cand, drv_out_term);
            if (cand_res >= cur_res * 0.96f && cand_mcap <= cur_mcap * 1.04f) continue;

            const bool cap_fixed =
                !need_cap || (std::isfinite(cand_mcap) && (cand_mcap * net_cap_scale) >= net_cap);
            bool pred_ok = false;
            const float cand_slew =
                predictMasterOutSlew(cand, drv_in_arcs, drv_out_term, net_cap, tv, pred_ok);
            const bool slew_fixed =
                !need_drv_slew ||
                (pred_ok ? (!std::isfinite(target_out_slew) || cand_slew <= target_out_slew)
                         : (cand_res < cur_res * 0.80f));

            if (!fo_viol && cap_fixed && slew_fixed) {
              // equivs is sorted by ascending area -> first exact match is minimum area!
              best_exact = cand;
              break;
            }

            if (cand_area <= cur_area * fallback_area_mult + 1.0) {
              double v_score = 0.0;
              if (need_cap && std::isfinite(cand_mcap) && cand_mcap > 0.0f) {
                v_score += std::max(0.0, static_cast<double>(net_cap - cand_mcap * net_cap_scale) /
                                             std::max<double>(net_cap, 1e-18));
              }
              if (need_drv_slew && pred_ok && std::isfinite(target_out_slew) &&
                  target_out_slew > 0.0f) {
                v_score += std::max(0.0, static_cast<double>(cand_slew - target_out_slew) /
                                             static_cast<double>(target_out_slew));
              } else if (need_drv_slew) {
                v_score += static_cast<double>(cand_res / std::max(cur_res, 1.0f));
              }
              if (is_icg_net && std::isfinite(cand_mcap)) {
                v_score -= 1e-3 * static_cast<double>(cand_mcap / std::max(cur_mcap, 1e-18f));
              }
              if (v_score + 1e-6 < best_partial_score) {
                best_partial_score = v_score;
                best_partial = cand;
              }
            }
          }

          const ieco::MasterId chosen_cand =
              (best_exact != ieco::kInvalidId) ? best_exact : best_partial;
          if (chosen_cand != ieco::kInvalidId) {
            const bool use_abacus = (abacus && abacus->active() && !opts.pre_placement);
            std::vector<ieco::InstId> moved_insts;
            const auto place_resize = [&] {
              if (!use_abacus) return true;
              abacus->beginTx();
              if (abacus->resizeCell(drv_inst, dv.masterSize(chosen_cand).w)) {
                abacus->applyPendingToDb(&moved_insts);
                if (abacus->verifyTouchedSubrows()) {
                  abacus->commitTx();
                  return true;
                }
              }
              abacus->rollbackTx();
              return false;
            };
            if (detail::tryResizeWithFanoutGuard(dv, tv, drv_inst, chosen_cand, ceiling,
                                                 place_resize)) {
              live_cell_area_dbu2 +=
                  static_cast<double>(dv.masterSize(chosen_cand).area()) - cur_area;
              parasitics.refreshNet(nid, /*force_reestimate_spef=*/true);
              gr_dirty_nets.insert(nid);
              upstream_mutated_nets.insert(nid);
              sta_dirty_in_wave = true;
              for (const auto& g : in_guards) {
                float total_old = 0.0f;
                float total_new = 0.0f;
                for (const auto& [term_name, old_c] : g.pins) {
                  const float c_r = tv.masterPinCap(chosen_cand, term_name, ieco::CornerMode::kLate,
                                                    ieco::RiseFall::kRise);
                  const float c_f = tv.masterPinCap(chosen_cand, term_name, ieco::CornerMode::kLate,
                                                    ieco::RiseFall::kFall);
                  const float c_new =
                      std::max(std::isfinite(c_r) ? c_r : 0.0f, std::isfinite(c_f) ? c_f : 0.0f);
                  total_old += old_c;
                  total_new += c_new;
                }
                pass_net_cap_delta[g.net] += (total_new - total_old);
              }
              for (ieco::NetId inet : drv_input_nets) {
                parasitics.refreshNet(inet, /*force_reestimate_spef=*/true);
                gr_dirty_nets.insert(inet);
              }
              recordMovedInstNets(moved_insts);
              recordEditedNet(nid);
              ++res.resized_drivers;
              driver_resized_this_net = true;
              pass_changed = true;
            }
          }
        }
      }

      // Short-circuit BEFORE post-resize buffering / findSlewLoadCap() in upsize-only mode (R04:
      // skips 30 NLDM predictions/net when `!opts.allow_buffering`)!
      const bool allow_icg_buf =
          is_icg_net && tv.isPropagatedClock() && !is_cts_clk_net && opts.allow_buffering;
      if ((is_icg_net && !allow_icg_buf) || !opts.allow_buffering) continue;
      if (ladder.empty() || res.inserted_buffers >= max_buf_budget) continue;
      if (utilExceeded()) continue;

      // Re-evaluate post-resize cap, fanout, and driver NLDM slew -> derive OpenROAD
      // `slew_max_cap = findSlewLoadCap(...)` if driver slew STILL exceeds limit!
      const float new_max_cap = tv.pinMaxCapLimit(drv);
      float target_max_cap = std::isfinite(new_max_cap)
                                 ? (new_max_cap * net_cap_scale)
                                 : std::numeric_limits<float>::infinity();
      const float cur_ledger_dc =
          pass_net_cap_delta.count(nid) ? pass_net_cap_delta.at(nid) : 0.0f;
      const float cur_cap = std::max(0.0f, vn.frozen_raw_cap + cur_ledger_dc);
      const bool cur_cap_viol = std::isfinite(cur_cap) && cur_cap > target_max_cap;
      const auto root_limit = detail::boundedFanout(tv.pinMaxFanoutLimit(drv), ceiling);
      const bool cur_fo_viol = !is_cts_clk_net && sinks.size() > root_limit;

      bool cur_drv_slew_viol = false;
      float r_drvr = r_strongest_buf;
      if (!dv.pinIsIoPort(drv)) {
        const ieco::InstId di = dv.pinInst(drv);
        if (di != ieco::kInvalidId && dv.isInstAlive(di)) {
          const ieco::MasterId dmid = dv.instMaster(di);
          const float r_m = tv.masterDriveResistance(dmid, ieco::CornerMode::kLate);
          if (std::isfinite(r_m) && r_m > 0.0f) r_drvr = std::max(r_m, r_strongest_buf);
          if (drv_in_arcs.empty()) {
            drv_out_term = std::string(dv.pinTermName(drv));
            drv_in_arcs = vn.frozen_in_arcs;
          }
          bool pred_ok = false;
          const float post_slew =
              predictMasterOutSlew(dmid, drv_in_arcs, drv_out_term, cur_cap, tv, pred_ok);
          if (pred_ok && std::isfinite(eff_drv_max_slew) && post_slew > eff_drv_max_slew) {
            cur_drv_slew_viol = true;
            const float slew_cap =
                findSlewLoadCap(dmid, drv_in_arcs, drv_out_term, eff_drv_max_slew, tv);
            if (std::isfinite(slew_cap) && slew_cap > 0.0f) {
              target_max_cap = std::min(target_max_cap, slew_cap);
            }
          }
        }
      }

      const bool cur_load_slew_viol =
          vn.load_slew_viol && (!driver_resized_this_net ||
                                (std::isfinite(vn.worst_load_slew_lim) &&
                                 r_drvr * cur_cap * slew_rc_factor >
                                     vn.worst_load_slew_lim * slew_scale));
      const bool still_needs_buf =
          cur_cap_viol || cur_fo_viol || cur_drv_slew_viol || cur_load_slew_viol || vn.wire_viol;
      if (!still_needs_buf) continue;

      // Step 2: Buffer tree insertion (OpenROAD repairNetWire/repairNetJunc parity
      // for <= 16 sinks + load-matched spatial stripe tree for HFN > 16 sinks).
      const float net_drv_slack = active_drv_late_slack;
      const bool use_strong_rep =
          !opts.pre_placement && std::isfinite(net_drv_slack) && net_drv_slack < 0.0f;
      if (!root_limit || (sinks.size() > root_limit && max_buffer_fanout < 2)) continue;
      const auto target_sub_fo = std::min(root_limit, max_buffer_fanout);
      const uint32_t rem_budget_raw =
          (res.inserted_buffers < max_buf_budget) ? (max_buf_budget - res.inserted_buffers) : 0u;
      const double avail_area =
          std::max(0.0, opts.max_utilization * core_area_dbu2 - live_cell_area_dbu2);
      // True minimum buffer area across ladder (ladder is sorted by Cin, not area!).
      double min_buf_area = std::numeric_limits<double>::infinity();
      for (const auto& b : ladder) {
        if (b.area_dbu2 > 0.0) min_buf_area = std::min(min_buf_area, b.area_dbu2);
      }
      if (!std::isfinite(min_buf_area)) min_buf_area = 0.0;
      const uint32_t area_buf_cap =
          (min_buf_area > 0.0) ? static_cast<uint32_t>(std::min<double>(rem_budget_raw, avail_area / min_buf_area))
                               : rem_budget_raw;
      const uint32_t rem_budget = std::min(rem_budget_raw, area_buf_cap);
      if (rem_budget == 0) continue;

      ieco::BufferTreePlan plan;
      plan.net = nid;

      if (sinks.size() > 16 || sinks.size() > target_sub_fo) {
        const double wire_c_per_dbu =
            std::max(0.0, parasitics.effectiveSignalCapFPerM()) / dbu_per_m;
        const int32_t stripe_h = std::max(1, dv.rowHeightDbu() * 4);
        const bool any_slew_v = cur_drv_slew_viol || cur_load_slew_viol;
        const uint32_t fanout_cap = std::min(max_buffer_fanout, any_slew_v ? 10u : 16u);
        const float cap_frac = any_slew_v ? 0.55f : 0.75f;
        const auto* ref_buf = selectBufferForLoad(
            ladder, std::min(cur_cap, target_max_cap),
            std::isfinite(vn.worst_load_slew_lim) ? vn.worst_load_slew_lim * slew_scale
                                                  : eff_drv_max_slew,
            cap_scale, ref_buf_in_slew, use_strong_rep, tv, 1);
        if (!ref_buf) continue;
        const float cluster_cap_lim =
            std::min(target_max_cap * cap_frac, ref_buf->max_cap_f * cap_scale * cap_frac);

        struct SinkSortKey {
          ieco::PinId pin = ieco::kInvalidId;
          bool is_crit = false;
          int32_t stripe = 0;
          int32_t x = 0;
        };
        std::vector<SinkSortKey> sink_keys;
        sink_keys.reserve(sinks.size());
        for (ieco::PinId sp : sinks) {
          const bool is_crit = vn.frozen_crit_sinks.count(sp) > 0;
          const auto loc = dv.pinLocation(sp);
          sink_keys.push_back({sp, is_crit, loc.y / stripe_h, loc.x});
        }
        std::sort(sink_keys.begin(), sink_keys.end(),
                  [](const SinkSortKey& a, const SinkSortKey& b) {
                    if (a.is_crit != b.is_crit) return a.is_crit > b.is_crit;
                    if (a.stripe != b.stripe) return a.stripe < b.stripe;
                    const bool rev = (a.stripe & 1) != 0;
                    if (a.x != b.x) return rev ? (a.x > b.x) : (a.x < b.x);
                    return a.pin < b.pin;
                  });
        std::vector<ieco::PinId> ordered;
        ordered.reserve(sink_keys.size());
        for (const auto& k : sink_keys) ordered.push_back(k.pin);

        std::vector<size_t> level_nodes;
        size_t i = 0;
        while (i < ordered.size() && plan.nodes.size() < rem_budget) {
          std::vector<ieco::PinId> grp;
          int64_t sx = 0, sy = 0;
          int32_t min_x = std::numeric_limits<int32_t>::max();
          int32_t max_x = std::numeric_limits<int32_t>::min();
          int32_t min_y = std::numeric_limits<int32_t>::max();
          int32_t max_y = std::numeric_limits<int32_t>::min();
          float pin_cap_sum = 0.0f;
          float grp_est_cap = 0.0f;
          float grp_min_slew = vn.worst_load_slew_lim;

          while (i < ordered.size() && grp.size() < fanout_cap) {
            const ieco::PinId p = ordered[i];
            const auto pl = dv.pinLocation(p);
            const float pc = std::max(0.0f, tv.pinInputCap(p));
            const int32_t nx0 = std::min(min_x, pl.x), nx1 = std::max(max_x, pl.x);
            const int32_t ny0 = std::min(min_y, pl.y), ny1 = std::max(max_y, pl.y);
            const double est_wl = static_cast<double>(nx1 - nx0) + static_cast<double>(ny1 - ny0);
            const float est_cap = pin_cap_sum + pc + static_cast<float>(1.2 * est_wl * wire_c_per_dbu);
            if (!grp.empty() && est_cap > cluster_cap_lim) break;
            grp.push_back(p);
            sx += pl.x;
            sy += pl.y;
            min_x = nx0; max_x = nx1; min_y = ny0; max_y = ny1;
            pin_cap_sum += pc;
            grp_est_cap = est_cap;
            const float psl = tv.pinMaxSlewLimit(p);
            if (std::isfinite(psl) && psl > 0.0f) grp_min_slew = std::min(grp_min_slew, psl);
            ++i;
          }
          if (grp.empty()) break;
          const auto* leaf_bs = selectBufferForLoad(
              ladder, grp_est_cap,
              std::isfinite(grp_min_slew) ? (grp_min_slew * slew_scale) : eff_drv_max_slew,
              cap_scale, ref_buf_in_slew, use_strong_rep, tv, grp.size());
          const ieco::PointDbu cen{static_cast<int32_t>(sx / static_cast<int64_t>(grp.size())),
                                   static_cast<int32_t>(sy / static_cast<int64_t>(grp.size()))};
          ieco::PointDbu safe_loc = cen;
          if (!leaf_bs ||
              !resolveMacroSafeLocation(cen, leaf_bs->width_dbu, dv, macro_obs, abacus,
                                        live_routing,
                                        opts.enable_macro_crossing_guard && !opts.pre_placement,
                                        safe_loc, res.macro_guard_relocations,
                                        res.macro_guard_skips, res.congestion_relocations)) {
            plan.nodes.clear();
            level_nodes.clear();
            break;
          }
          ieco::BufferTreeNode bn;
          bn.master = leaf_bs->mid;
          bn.location = safe_loc;
          bn.loads = std::move(grp);
          level_nodes.push_back(plan.nodes.size());
          plan.nodes.push_back(std::move(bn));
        }

        // Build balanced upper trunk levels until root fanout & cap are both within limits!
        while ((level_nodes.size() > std::min(root_limit, fanout_cap) ||
                static_cast<float>(level_nodes.size()) * ref_buf->in_cap_f * 1.5f >
                    target_max_cap * 0.85f) &&
               fanout_cap >= 2 && level_nodes.size() > 1 && plan.nodes.size() < rem_budget) {
          std::vector<size_t> next_level;
          for (size_t k = 0; k < level_nodes.size() && plan.nodes.size() < rem_budget;
               k += fanout_cap) {
            const size_t end = std::min(level_nodes.size(), k + fanout_cap);
            int64_t sx = 0, sy = 0;
            int32_t min_x = std::numeric_limits<int32_t>::max();
            int32_t max_x = std::numeric_limits<int32_t>::min();
            int32_t min_y = std::numeric_limits<int32_t>::max();
            int32_t max_y = std::numeric_limits<int32_t>::min();
            std::vector<size_t> children;
            for (size_t t = k; t < end; ++t) {
              const size_t cid = level_nodes[t];
              children.push_back(cid);
              const auto cloc = plan.nodes[cid].location;
              sx += cloc.x;
              sy += cloc.y;
              min_x = std::min(min_x, cloc.x); max_x = std::max(max_x, cloc.x);
              min_y = std::min(min_y, cloc.y); max_y = std::max(max_y, cloc.y);
            }
            const double est_wl = static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y);
            const float trunk_cap = static_cast<float>(children.size()) * ref_buf->in_cap_f +
                                    static_cast<float>(1.2 * est_wl * wire_c_per_dbu);
            const auto* trunk_bs = selectBufferForLoad(
                ladder, trunk_cap, eff_drv_max_slew, cap_scale, ref_buf_in_slew, use_strong_rep,
                tv, children.size());
            const ieco::PointDbu cen{
                static_cast<int32_t>(sx / static_cast<int64_t>(children.size())),
                static_cast<int32_t>(sy / static_cast<int64_t>(children.size()))};
            ieco::PointDbu safe_loc = cen;
            if (!trunk_bs ||
                !resolveMacroSafeLocation(cen, trunk_bs->width_dbu, dv, macro_obs, abacus,
                                          live_routing,
                                          opts.enable_macro_crossing_guard && !opts.pre_placement,
                                          safe_loc, res.macro_guard_relocations,
                                          res.macro_guard_skips, res.congestion_relocations)) {
              plan.nodes.clear();
              level_nodes.clear();
              next_level.clear();
              break;
            }
            ieco::BufferTreeNode tn;
            tn.master = trunk_bs->mid;
            tn.location = safe_loc;
            tn.children = std::move(children);
            next_level.push_back(plan.nodes.size());
            plan.nodes.push_back(std::move(tn));
          }
          if (next_level.empty() || next_level.size() >= level_nodes.size()) break;
          level_nodes = std::move(next_level);
        }
      } else {
        // Slew/Cap/Wire-Length aware bottom-up BufferedNet repair (exact port of
        // OpenROAD RepairDesign::repairNetWire & repairNetJunc with quadratic
        // sub-segment splitting and worse-branch junction isolation!).
        // On congested dies, separate extreme-detour 2-pin nets (detour >= 2x span) from
        // ordinary long nets: do NOT stamp repeaters along a 2x-9x perimeter detour (which
        // locks in the detour and compounds overflow), and add a 10% route-aware cap cushion
        // on ordinary nets touching overflowing GCells so detailed routing does not re-violate.
        const bool die_congested = (live_routing != nullptr && live_routing->totalOverflow() >= 200.0);
        bool extreme_detour_2pin = false;
        const uint32_t per_net_non_hfn_cap =
            std::max<uint32_t>(256u, static_cast<uint32_t>(sinks.size()) * 64u);
        uint32_t net_buf_budget = std::min(rem_budget, per_net_non_hfn_cap);
        double net_cap_cushion = 1.0;
        if (die_congested && opts.use_gr_routes && !opts.pre_placement) {
          if (sinks.size() == 1) {
            const ieco::PointDbu dloc = dv.pinLocation(drv);
            const ieco::PointDbu sloc = dv.pinLocation(sinks[0]);
            const int32_t row_h = std::max(1, dv.rowHeightDbu());
            const double span_dbu =
                static_cast<double>(std::abs(dloc.x - sloc.x)) +
                static_cast<double>(std::abs(dloc.y - sloc.y));
            const auto rt = live_routing->netRouteTree(nid);
            if (rt.valid() && span_dbu >= 10.0 * static_cast<double>(row_h)) {
              double routed_dbu = 0.0;
              for (const auto& seg : rt.segments) {
                routed_dbu += static_cast<double>(std::abs(seg.x2 - seg.x1)) +
                              static_cast<double>(std::abs(seg.y2 - seg.y1));
              }
              if (routed_dbu >= 2.0 * span_dbu) {
                extreme_detour_2pin = true;
                const double span_m = span_dbu / dbu_per_m;
                const uint32_t span_cap =
                    std::max<uint32_t>(2u, static_cast<uint32_t>(std::ceil(span_m / 180e-6)));
                net_buf_budget = std::min(rem_budget, span_cap);
              }
            }
          }
          if (!extreme_detour_2pin) {
            bool touches_cong = (live_routing->congestionOverflowAt(dv.pinLocation(drv)) > 0.5f);
            if (!touches_cong) {
              for (ieco::PinId sp : sinks) {
                if (live_routing->congestionOverflowAt(dv.pinLocation(sp)) > 0.5f) {
                  touches_cong = true;
                  break;
                }
              }
            }
            if (touches_cong) net_cap_cushion = 0.90;
          }
        }
        auto bnet = buildBufferedNetTree(
            nid, dv, tv, parasitics, &session.routing(),
            opts.use_gr_routes && !opts.pre_placement && !extreme_detour_2pin,
            /*fetch_requireds=*/false);
        if (!bnet) continue;
        if (extreme_detour_2pin) ++res.detour_corridor_nets;

        const double max_len_m = (opts.max_wire_length_m > 0.0) ? opts.max_wire_length_m : 0.0;
        const double eff_cap_lim =
            std::isfinite(target_max_cap) ? (static_cast<double>(target_max_cap) * net_cap_cushion)
                                          : std::numeric_limits<double>::infinity();
        uint32_t planned_bufs = 0;

        auto repairSubtree = [&](auto&& self, const BufferedNetPtr& node) -> SubtreeRepairState {
          SubtreeRepairState st;
          if (!node) return st;
          if (node->type == BufferedNetType::kLoad) {
            st.node = node;
            st.cap_f = std::max(0.0, static_cast<double>(node->cap_f));
            st.max_load_slew_s = node->max_load_slew_s;
            st.wire_len_m = 0.0;
            st.fanout = 1;
            return st;
          }
          if (node->type == BufferedNetType::kWire) {
            SubtreeRepairState child = self(self, node->left);
            if (!child.node) return st;

            ieco::PointDbu from_loc = node->loc;
            ieco::PointDbu to_loc = child.node->loc;
            double seg_len_m =
                (std::abs(static_cast<double>(from_loc.x - to_loc.x)) +
                 std::abs(static_cast<double>(from_loc.y - to_loc.y))) /
                dbu_per_m;
            const double orig_r = std::max(0.0, node->wire_res_ohm);
            const double orig_c = std::max(0.0, node->wire_cap_f);
            const double wire_res_per_m = (seg_len_m > 1e-12) ? (orig_r / seg_len_m) : 0.0;
            const double wire_cap_per_m = (seg_len_m > 1e-12) ? (orig_c / seg_len_m) : 0.0;
            // Pure-via segment (zero geometric length, positive via R)
            const double pure_via_r = (seg_len_m <= 1e-12) ? orig_r : 0.0;

            BufferedNetPtr cur_child = child.node;
            double ref_cap = child.cap_f;
            float max_load_slew = child.max_load_slew_s;
            double wire_len_ref = child.wire_len_m;
            uint32_t cur_fo = child.fanout;

            auto evalWireMetrics = [&](double cur_seg_m, double& out_total_len, double& out_r_wire,
                                       double& out_c_wire, double& out_load_cap,
                                       double& out_load_slew) {
              out_total_len = wire_len_ref + cur_seg_m;
              out_r_wire = cur_seg_m * wire_res_per_m + pure_via_r;
              out_c_wire = cur_seg_m * wire_cap_per_m;
              out_load_cap = ref_cap + out_c_wire;
              out_load_slew = (static_cast<double>(r_drvr) * out_load_cap +
                               out_r_wire * ref_cap + 0.5 * out_r_wire * out_c_wire) *
                              static_cast<double>(slew_rc_factor);
            };

            double total_len = 0.0, r_wire = 0.0, c_wire = 0.0, load_cap = 0.0, load_slew = 0.0;
            evalWireMetrics(seg_len_m, total_len, r_wire, c_wire, load_cap, load_slew);

            const double row_h_m =
                static_cast<double>(std::max(1, dv.rowHeightDbu())) / dbu_per_m;
            auto wire_guard = detail::WireRepeaterProgressGuard::make(
                seg_len_m, ref_cap, row_h_m, /*max_seg_buffers=*/128u);
            while (planned_bufs < net_buf_budget) {
              const float max_slew_marg =
                  std::isfinite(max_load_slew) ? (max_load_slew * slew_scale)
                                               : std::numeric_limits<float>::infinity();
              const bool len_v = (max_len_m > 0.0 && total_len > max_len_m);
              const bool cap_v = (wire_cap_per_m > 0.0 && std::isfinite(eff_cap_lim) &&
                                  load_cap > eff_cap_lim);
              const bool slw_v = (std::isfinite(max_slew_marg) &&
                                  load_slew > static_cast<double>(max_slew_marg));
              if (!len_v && !cap_v && !slw_v) break;

              double split_len_m = std::numeric_limits<double>::infinity();
              if (len_v) {
                split_len_m = std::min(split_len_m,
                                       std::min(std::max(max_len_m - wire_len_ref, 0.0),
                                                0.5 * seg_len_m));
              }
              if (cap_v) {
                split_len_m = std::min(
                    split_len_m, std::max((eff_cap_lim - ref_cap) / wire_cap_per_m, 0.0));
              }
              if (slw_v) {
                // Exact OpenROAD quadratic Elmore slew solver: a*l^2 + b*l + c = 0
                const double a = 0.5 * wire_res_per_m * wire_cap_per_m;
                const double b = static_cast<double>(r_drvr) * wire_cap_per_m +
                                 wire_res_per_m * ref_cap;
                const double c = static_cast<double>(r_drvr) * ref_cap -
                                 static_cast<double>(max_slew_marg) /
                                     static_cast<double>(slew_rc_factor);
                double l = 0.0;
                if (a > 1e-18) {
                  const double disc = b * b - 4.0 * a * c;
                  if (disc >= 0.0) l = (-b + std::sqrt(disc)) / (2.0 * a);
                } else if (b > 1e-18) {
                  l = -c / b;
                }
                split_len_m = std::min(split_len_m, std::max(0.0, l));
              }
              if (!std::isfinite(split_len_m)) break;

              constexpr double kLengthMargin = 0.05;
              const double buf_dist_m =
                  (split_len_m >= seg_len_m) ? seg_len_m : split_len_m * (1.0 - kLengthMargin);
              const bool zero_advance = (buf_dist_m <= 1e-12);
              const double frac = (seg_len_m > 1e-12) ? std::clamp(buf_dist_m / seg_len_m, 0.0, 1.0)
                                                      : 0.0;
              const ieco::PointDbu desired_loc{
                  static_cast<int32_t>(std::llround(
                      to_loc.x + frac * static_cast<double>(from_loc.x - to_loc.x))),
                  static_cast<int32_t>(std::llround(
                      to_loc.y + frac * static_cast<double>(from_loc.y - to_loc.y)))};

              const float buf_load_cap =
                  static_cast<float>(buf_dist_m * wire_cap_per_m + ref_cap);
              const auto* bs_ptr = selectBufferForLoad(
                  ladder, buf_load_cap, max_slew_marg, cap_scale, ref_buf_in_slew, use_strong_rep, tv, cur_fo);

              ieco::PointDbu safe_loc = desired_loc;
              uint32_t step_reloc = 0;
              uint32_t step_skip = 0;
              uint32_t step_cong_reloc = 0;
              if (!bs_ptr ||
                  !resolveMacroSafeLocation(desired_loc, bs_ptr->width_dbu, dv, macro_obs, abacus,
                                            live_routing,
                                            opts.enable_macro_crossing_guard && !opts.pre_placement,
                                            safe_loc, step_reloc, step_skip, step_cong_reloc)) {
                res.macro_guard_skips += step_skip;
                break;
              }

              // Post-snap RC re-check: if macro/congestion snapping displaced the repeater from
              // `desired_loc` to `safe_loc`, recompute actual downstream/upstream distances and
              // re-select the buffer strength against the real post-snap wire+downstream load!
              double actual_down_m = buf_dist_m;
              double next_seg_len_m = std::max(0.0, seg_len_m - buf_dist_m);
              if (safe_loc.x != desired_loc.x || safe_loc.y != desired_loc.y) {
                const auto snapped = detail::recomputeSnappedSegmentLoad(
                    from_loc, to_loc, safe_loc, dbu_per_m, wire_cap_per_m, ref_cap);
                actual_down_m = snapped.actual_down_m;
                next_seg_len_m = snapped.actual_up_m;
                bs_ptr = selectBufferForLoad(ladder, snapped.actual_load_cap_f, max_slew_marg,
                                              cap_scale, ref_buf_in_slew, use_strong_rep, tv, cur_fo);
                if (!bs_ptr) break;
              }
              const auto& bs = *bs_ptr;

              // Enforce strict well-founded progress BEFORE emitting a repeater so macro-boundary
              // or congestion-ring snap oscillations/crawls can never build runaway series chains.
              if (!wire_guard.tryAcceptStep(zero_advance, next_seg_len_m,
                                            static_cast<double>(bs.in_cap_f))) {
                break;
              }
              res.macro_guard_relocations += step_reloc;
              res.congestion_relocations += step_cong_reloc;

              // Wrap downstream wire portion + new load-matched repeater
              const double down_r = actual_down_m * wire_res_per_m;
              const double down_c = actual_down_m * wire_cap_per_m;
              if (actual_down_m > 1e-12) {
                cur_child = BufferedNet::makeWire(safe_loc, std::move(cur_child), down_r, down_c,
                                                  node->layer);
              }
              cur_child = BufferedNet::makeBuffer(bs.mid, safe_loc, std::move(cur_child),
                                                  bs.in_cap_f, bs.stage_delay_s);
              ++planned_bufs;

              // Advance remaining upstream segment
              seg_len_m = next_seg_len_m;
              to_loc = safe_loc;
              wire_len_ref = 0.0;
              ref_cap = static_cast<double>(bs.in_cap_f);
              max_load_slew = bs.max_in_slew_s;
              cur_fo = 1;
              evalWireMetrics(seg_len_m, total_len, r_wire, c_wire, load_cap, load_slew);
            }

            if (seg_len_m > 1e-12 || pure_via_r > 0.0) {
              cur_child = BufferedNet::makeWire(from_loc, std::move(cur_child), r_wire, c_wire,
                                                node->layer);
            }
            st.node = std::move(cur_child);
            st.cap_f = load_cap;
            st.wire_len_m = total_len;
            st.fanout = cur_fo;
            if (std::isfinite(max_load_slew)) {
              st.max_load_slew_s =
                  max_load_slew - static_cast<float>(r_wire * (0.5 * c_wire + ref_cap) *
                                                     static_cast<double>(slew_rc_factor));
            } else {
              st.max_load_slew_s = std::numeric_limits<float>::infinity();
            }
            return st;
          }
          if (node->type == BufferedNetType::kJunction) {
            SubtreeRepairState lhs = self(self, node->left);
            SubtreeRepairState rhs = self(self, node->right);
            if (!lhs.node) return rhs;
            if (!rhs.node) return lhs;

            bool buf_left = false;
            bool buf_right = false;
            const double comb_cap = lhs.cap_f + rhs.cap_f;
            const float comb_max_slew = std::min(lhs.max_load_slew_s, rhs.max_load_slew_s);
            const float comb_slew_marg =
                std::isfinite(comb_max_slew) ? (comb_max_slew * slew_scale)
                                             : std::numeric_limits<float>::infinity();
            const double comb_load_slew =
                static_cast<double>(r_drvr) * comb_cap * static_cast<double>(slew_rc_factor);

            if (std::isfinite(comb_slew_marg) &&
                comb_load_slew > static_cast<double>(comb_slew_marg)) {
              const double sl_l =
                  (std::isfinite(lhs.max_load_slew_s)
                       ? static_cast<double>(lhs.max_load_slew_s * slew_scale)
                       : 1e9) -
                  static_cast<double>(r_drvr) * lhs.cap_f * static_cast<double>(slew_rc_factor);
              const double sl_r =
                  (std::isfinite(rhs.max_load_slew_s)
                       ? static_cast<double>(rhs.max_load_slew_s * slew_scale)
                       : 1e9) -
                  static_cast<double>(r_drvr) * rhs.cap_f * static_cast<double>(slew_rc_factor);
              if (sl_l < sl_r) buf_left = true;
              else buf_right = true;
            }
            if (std::isfinite(eff_cap_lim) && comb_cap > eff_cap_lim) {
              if (lhs.cap_f > rhs.cap_f) buf_left = true;
              else buf_right = true;
            }
            if (max_len_m > 0.0 && (lhs.wire_len_m + rhs.wire_len_m) > max_len_m) {
              if (lhs.wire_len_m > rhs.wire_len_m) buf_left = true;
              else buf_right = true;
            }
            if (lhs.fanout + rhs.fanout > target_sub_fo) {
              if (lhs.fanout > rhs.fanout) buf_left = true;
              else buf_right = true;
            }

            auto isolateBranch = [&](SubtreeRepairState& br) {
              if (planned_bufs >= net_buf_budget) return;
              const float br_slew_lim =
                  std::isfinite(br.max_load_slew_s) ? (br.max_load_slew_s * slew_scale)
                                                    : eff_drv_max_slew;
              const auto* bs_ptr = selectBufferForLoad(
                  ladder, static_cast<float>(br.cap_f), br_slew_lim, cap_scale, ref_buf_in_slew,
                  use_strong_rep, tv, br.fanout);
              ieco::PointDbu safe_loc = node->loc;
              if (!bs_ptr ||
                  !resolveMacroSafeLocation(node->loc, bs_ptr->width_dbu, dv, macro_obs, abacus,
                                            live_routing,
                                            opts.enable_macro_crossing_guard && !opts.pre_placement,
                                            safe_loc, res.macro_guard_relocations,
                                            res.macro_guard_skips, res.congestion_relocations)) {
                return;
              }
              if (safe_loc.x != node->loc.x || safe_loc.y != node->loc.y) {
                const auto snapped = detail::recomputeSnappedSegmentLoad(
                    node->loc, node->loc, safe_loc, dbu_per_m,
                    std::max(0.0, parasitics.effectiveSignalCapFPerM()), br.cap_f);
                bs_ptr = selectBufferForLoad(ladder, snapped.actual_load_cap_f, br_slew_lim,
                                              cap_scale, ref_buf_in_slew, use_strong_rep, tv, br.fanout);
                if (!bs_ptr) return;
              }
              const auto& bs = *bs_ptr;
              br.node = BufferedNet::makeBuffer(bs.mid, safe_loc, std::move(br.node), bs.in_cap_f,
                                                bs.stage_delay_s);
              br.cap_f = static_cast<double>(bs.in_cap_f);
              br.max_load_slew_s = bs.max_in_slew_s;
              br.wire_len_m = 0.0;
              br.fanout = 1;
              ++planned_bufs;
            };

            if (buf_left) isolateBranch(lhs);
            if (buf_right) isolateBranch(rhs);

            st.node = BufferedNet::makeJunction(node->loc, std::move(lhs.node), std::move(rhs.node),
                                                node->layer);
            st.cap_f = lhs.cap_f + rhs.cap_f;
            st.max_load_slew_s = std::min(lhs.max_load_slew_s, rhs.max_load_slew_s);
            st.wire_len_m = std::max(lhs.wire_len_m, rhs.wire_len_m);
            st.fanout = lhs.fanout + rhs.fanout;
            return st;
          }
          st.node = node;
          st.cap_f = node->cap_f;
          st.max_load_slew_s = node->max_load_slew_s;
          st.fanout = node->fanout;
          return st;
        };

        auto rep = repairSubtree(repairSubtree, bnet);
        bnet = rep.node;

        // Driver-side near-driver repeater fallback (`insertBufferAfterDriver`, v71 parity):
        // When a max-sized/weak driver (e.g., DFFRQ_X2 / DFFQ_X2) STILL exceeds cap/slew
        // on a compact cluster where no individual branch triggered bottom-up splitting, place
        // 1 strong load-matched buffer at drv + 0.20*(centroid - drv) if its Cin fits the driver!
        if (planned_bufs == 0 && opts.enable_driver_after_buffer && planned_bufs < net_buf_budget &&
            bnet) {
          const ieco::PointDbu drv_loc = dv.pinLocation(drv);
          int64_t sx = 0, sy = 0;
          for (ieco::PinId sp : sinks) {
            const auto pl = dv.pinLocation(sp);
            sx += pl.x;
            sy += pl.y;
          }
          const int32_t cx = static_cast<int32_t>(sx / static_cast<int64_t>(sinks.size()));
          const int32_t cy = static_cast<int32_t>(sy / static_cast<int64_t>(sinks.size()));
          const ieco::PointDbu near_drv =
              extreme_detour_2pin
                  ? ieco::PointDbu{drv_loc.x + (cx - drv_loc.x) / 2,
                                   drv_loc.y + (cy - drv_loc.y) / 2}
                  : ieco::PointDbu{drv_loc.x + (cx - drv_loc.x) / 5,
                                   drv_loc.y + (cy - drv_loc.y) / 5};
          const float tgt_slew = std::isfinite(vn.worst_load_slew_lim)
                                     ? (vn.worst_load_slew_lim * slew_scale)
                                     : eff_drv_max_slew;
          const auto* bs = selectBufferForLoad(ladder, cur_cap, tgt_slew, cap_scale, ref_buf_in_slew,
                                               /*prefer_strong=*/true, tv, sinks.size());
          if (!bs) continue;
          const bool cin_safe =
              !std::isfinite(target_max_cap) || (bs->in_cap_f < target_max_cap * 0.90f);
          if (cin_safe && bs->in_cap_f < cur_cap * 0.70f) {
            ieco::PointDbu safe_loc = near_drv;
            if (resolveMacroSafeLocation(near_drv, bs->width_dbu, dv, macro_obs, abacus,
                                         live_routing,
                                         opts.enable_macro_crossing_guard && !opts.pre_placement,
                                         safe_loc, res.macro_guard_relocations,
                                         res.macro_guard_skips, res.congestion_relocations)) {
              bnet = BufferedNet::makeBuffer(bs->mid, safe_loc, bnet, bs->in_cap_f, bs->stage_delay_s);
              ++planned_bufs;
            }
          }
        }
        if (planned_bufs > 0 && bnet) {
          plan = toBufferTreePlan(nid, bnet);
        }
      }

      if (!plan.nodes.empty()) {
        // Validate exact planned buffer-tree area against max_utilization before applying.
        double planned_area_dbu2 = 0.0;
        for (const auto& node : plan.nodes) {
          if (node.master != ieco::kInvalidId) {
            planned_area_dbu2 += static_cast<double>(dv.masterSize(node.master).area());
          }
        }
        if (planned_area_dbu2 > 0.0 &&
            ((live_cell_area_dbu2 + planned_area_dbu2) / core_area_dbu2) > opts.max_utilization) {
          continue;
        }
        ieco::EcoTransaction btx(dv);
        const bool use_abacus = (abacus && abacus->active() && !opts.pre_placement);
        if (use_abacus) abacus->beginTx();
        ieco::BufferInsertionOptions naming;
        naming.buffer_name_prefix = "rd_buf";
        naming.net_name_prefix = "rd_net";
        const auto edits = dv.applyBufferTree(plan, naming);
        bool tree_ok = edits.ok && !edits.insertions.empty();
        // Truncated and wire-driven plans can leave direct loads on the root.
        tree_ok = tree_ok && detail::withinFanout(dv, tv, nid, ceiling, limits);
        for (const auto& ins : edits.insertions) {
          if (!tree_ok || !ins.ok() || !detail::withinFanout(dv, tv, ins.output_net, ceiling, limits)) {
            tree_ok = false;
            break;
          }
        }
        std::vector<ieco::InstId> moved_insts;
        if (tree_ok && use_abacus) {
          for (const auto& ins : edits.insertions) {
            if (!ins.ok()) {
              tree_ok = false;
              break;
            }
            const auto loc = dv.instLocation(ins.buffer);
            if (!abacus->insertCell(ins.buffer, loc.x, loc.y)) {
              tree_ok = false;
              break;
            }
          }
          if (tree_ok) {
            abacus->applyPendingToDb(&moved_insts);
            if (!abacus->verifyTouchedSubrows()) {
              tree_ok = false;
            }
          }
        }
        if (tree_ok) {
          if (use_abacus) abacus->commitTx();
          btx.commit();
          upstream_mutated_nets.insert(nid);
          sta_dirty_in_wave = true;
          for (const auto& ins : edits.insertions) {
            if (!ins.ok()) continue;
            ++res.inserted_buffers;
            live_cell_area_dbu2 +=
                static_cast<double>(dv.masterSize(dv.instMaster(ins.buffer)).area());
            for (ieco::NetId anet : ins.affected_nets) {
              parasitics.refreshNet(anet, /*force_reestimate_spef=*/true);
              gr_dirty_nets.insert(anet);
              upstream_mutated_nets.insert(anet);
            }
          }
          recordMovedInstNets(moved_insts);
          recordEditedNet(nid);
          pass_changed = true;
        } else {
          if (use_abacus) abacus->rollbackTx();
          btx.rollback();
        }
      }
      }
      if (deferred_wave.empty() ||
          (opts.max_nets_to_edit > 0 && edited_nets_seen.size() >= opts.max_nets_to_edit)) {
        break;
      }
      if (sta_dirty_in_wave) {
        tv.updateIncremental();
        sta_dirty_in_wave = false;
      }
      active_wave.swap(deferred_wave);
    }

    if (!pass_changed) break;
    if (session.routing().isAttached() && session.routing().isUsingExactEgr()) {
      // Harvest ALL RoutingView dirty nets BEFORE updateDirtyNets(1) clears them, so Abacus
      // neighbor-moved nets NEVER skip CapTable3D re-extraction!
      for (const auto net : session.routing().dirtyNets()) {
        gr_dirty_nets.insert(net);
      }
      if (!gr_dirty_nets.empty()) {
        parasitics.setRoutingView(&session.routing());
        std::vector<ieco::NetId> gr_touched;
        session.routing().updateDirtyNets(/*max_overflow_iters=*/1, &gr_touched);
        std::vector<ieco::NetId> refresh_nets(gr_dirty_nets.begin(), gr_dirty_nets.end());
        refresh_nets.insert(refresh_nets.end(), gr_touched.begin(), gr_touched.end());
        parasitics.refreshGlobalRouteNetsRc(refresh_nets);
        if (opts.gr_touched_nets_out) {
          opts.gr_touched_nets_out->insert(opts.gr_touched_nets_out->end(), refresh_nets.begin(),
                                           refresh_nets.end());
        }
        gr_dirty_nets.clear();
      }
    }
    tv.updateIncremental();
  }

  dv.reconnectSupplies();
  if (session.routing().isAttached() && !opts.pre_placement) {
    // Abacus can move neighbors outside the repair list, including clock sinks, and overflow
    // repair can touch collateral neighbor nets; refresh the complete touched set with 3D GR RC.
    parasitics.setRoutingView(&session.routing());
    for (const auto net : session.routing().dirtyNets()) gr_dirty_nets.insert(net);
    std::vector<ieco::NetId> gr_touched;
    session.routing().updateDirtyNets(opts.gr_max_overflow_iters, &gr_touched);
    std::vector<ieco::NetId> refresh_nets(gr_dirty_nets.begin(), gr_dirty_nets.end());
    refresh_nets.insert(refresh_nets.end(), gr_touched.begin(), gr_touched.end());
    parasitics.refreshGlobalRouteNetsRc(refresh_nets);
    if (opts.gr_touched_nets_out) {
      opts.gr_touched_nets_out->insert(opts.gr_touched_nets_out->end(), refresh_nets.begin(),
                                       refresh_nets.end());
    }
  }
  tv.updateIncremental();

  const auto gm_after = tv.globalMetrics();
  res.slew_vios_after = gm_after.slew_violations;
  res.cap_vios_after = gm_after.cap_violations;
  res.fanout_vios_after = gm_after.fanout_violations;
  return res;
}

}  // namespace ecc_placeopt::opt
