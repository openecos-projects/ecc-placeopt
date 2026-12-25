// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/opt/buffering/spatial_hfn.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <vector>

#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/buffering/hfn_tree_solver.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/repair/wave_drv_guard.hpp"
#include "ieco/eco_transaction.hpp"

namespace ecc_placeopt::opt {
namespace {

double computeCoreAreaDbu2(const ieco::DesignView& design) {
  return analysis::computePlaceableAreaDbu2(design);
}

double computeLiveStdCellAreaDbu2(const ieco::DesignView& design) {
  return analysis::computeMovableStdCellAreaDbu2(design);
}

struct BufChoice {
  ieco::MasterId master = ieco::kInvalidId;
  std::string name;
  std::string in_term;
  std::string out_term;
  double r_drv = 0.0;
  double in_cap = 0.0;
  double max_cap = 0.0;
  double intrinsic = 0.0;
  double area_dbu2 = 0.0;
  double trunk_delay = 0.0;
  double leaf_delay = 0.0;
};

bool collectDriverAndLoads(const ieco::DesignView& design, ieco::NetId net,
                           ieco::PinId& driver, std::vector<ieco::PinId>& loads) {
  driver = ieco::kInvalidId;
  loads.clear();
  const auto pins = design.netPins(net);
  if (pins.size() < 2) return false;
  for (ieco::PinId p : pins) {
    if (!design.isPinAlive(p)) continue;
    const bool is_io = design.pinIsIoPort(p);
    const auto dir = design.pinDir(p);
    // For top-level IO ports: input port drives the net, output port is a load.
    // For cell instance pins: output pin drives the net, input pin is a load.
    const bool is_driver = is_io ? (dir == ieco::PinDir::kInput) : (dir == ieco::PinDir::kOutput);
    const bool is_load = is_io ? (dir == ieco::PinDir::kOutput) : (dir == ieco::PinDir::kInput);
    if (is_driver) {
      if (driver != ieco::kInvalidId) return false;  // multi-driver net
      driver = p;
    } else if (is_load) {
      loads.push_back(p);
    } else {
      return false;  // inout/tristate net
    }
  }
  return driver != ieco::kInvalidId && !loads.empty();
}

// Pure BufferTreePlan node tracker used to construct the Balanced Reference baseline plan
// with ZERO DesignView mutations so it can compete apples-to-apples against HfnTreeSolver
// candidates inside the unified transactional verifier!
struct PlanItem {
  bool is_node = false;
  ieco::PinId pin = ieco::kInvalidId;
  size_t node_idx = 0;
  int32_t x = 0;
  int32_t y = 0;
  uint32_t seq_id = 0;
};

void partitionPlanItemsRec(std::vector<PlanItem>& items, size_t begin, size_t end,
                           size_t max_group, int64_t max_hpwl,
                           std::vector<std::vector<PlanItem>>& out) {
  const size_t n = end - begin;
  if (n == 0) return;

  int32_t min_x = items[begin].x, max_x = min_x;
  int32_t min_y = items[begin].y, max_y = min_y;
  for (size_t i = begin + 1; i < end; ++i) {
    min_x = std::min(min_x, items[i].x);
    max_x = std::max(max_x, items[i].x);
    min_y = std::min(min_y, items[i].y);
    max_y = std::max(max_y, items[i].y);
  }
  const int64_t dx = static_cast<int64_t>(max_x) - static_cast<int64_t>(min_x);
  const int64_t dy = static_cast<int64_t>(max_y) - static_cast<int64_t>(min_y);
  if (n <= max_group && (n <= 4 || dx + dy <= max_hpwl)) {
    out.emplace_back(items.begin() + static_cast<std::ptrdiff_t>(begin),
                     items.begin() + static_cast<std::ptrdiff_t>(end));
    return;
  }

  const bool split_x = (dx >= dy);
  const size_t mid = begin + n / 2;
  std::nth_element(
      items.begin() + static_cast<std::ptrdiff_t>(begin),
      items.begin() + static_cast<std::ptrdiff_t>(mid),
      items.begin() + static_cast<std::ptrdiff_t>(end),
      [split_x](const PlanItem& a, const PlanItem& b) {
        const int32_t pa = split_x ? a.x : a.y;
        const int32_t pb = split_x ? b.x : b.y;
        if (pa != pb) return pa < pb;
        const int32_t sa = split_x ? a.y : a.x;
        const int32_t sb = split_x ? b.y : b.x;
        if (sa != sb) return sa < sb;
        return a.seq_id < b.seq_id;
      });
  partitionPlanItemsRec(items, begin, mid, max_group, max_hpwl, out);
  partitionPlanItemsRec(items, mid, end, max_group, max_hpwl, out);
}

}  // namespace

SpatialHfnResult runSpatialHfnSynthesis(ieco::EcoSession& session,
                                        analysis::ParasiticEstimator& parasitics,
                                        const SpatialHfnOptions& opts) {
  SpatialHfnResult res;
  auto& design = session.design();
  auto& timing = session.timing();
  if (!design.isAttached() || !timing.isAttached()) return res;

  timing.updateIncremental();
  const auto scale = analysis::TechDesignScale::calibrate(design, timing);
  const float d_fo4 = std::max(scale.d_fo4, 20e-12f);
  const double dbu_per_m = std::max(1.0, static_cast<double>(design.dbuPerMicron())) * 1e6;
  const double wire_c_per_dbu = std::max(0.0, parasitics.effectiveSignalCapFPerM()) / dbu_per_m;
  const double wire_r_per_dbu = std::max(0.0, parasitics.effectiveSignalResOhmPerM()) / dbu_per_m;

  const double core_area = computeCoreAreaDbu2(design);
  double live_area = computeLiveStdCellAreaDbu2(design);
  res.util_before = live_area / core_area;
  res.util_after = res.util_before;
  const bool ultra_dense = (res.util_before >= opts.ultra_dense_util_threshold);
  const bool dense_auto_two_tier = opts.enable_two_tier_area_hfn || (res.util_before >= 0.86);
  const bool effective_compact_mode = opts.compact_area_mode || ultra_dense;
  res.ultra_dense_mode = ultra_dense;

  // Build spatial density + live ExactEgr congestion field with incremental HFN density overlay.
  analysis::PhysicalFieldPort field;
  constexpr uint32_t kFieldBins = 32;
  std::vector<float> added_bin_util;
  const auto field_core = design.coreBox().valid() ? design.coreBox() : design.dieBox();
  const double field_bin_w =
      std::max(1.0, static_cast<double>(field_core.width()) / static_cast<double>(kFieldBins));
  const double field_bin_h =
      std::max(1.0, static_cast<double>(field_core.height()) / static_cast<double>(kFieldBins));
  const double field_bin_area = std::max(1.0, field_bin_w * field_bin_h);
  if (opts.enable_congestion_aware_placement && field_core.valid()) {
    field.buildFromDesign(design, kFieldBins, kFieldBins);
    if (auto* rv = parasitics.routing(); rv && rv->isAttached()) {
      std::vector<float> ovf_grid(static_cast<size_t>(kFieldBins) * kFieldBins, 0.0f);
      // Max-pool a 2x2 sub-bin sample per coarse bin so localized 1-2 GCell hotspots
      // are never averaged out or missed between bin centers.
      constexpr double kSubOffsets[2] = {0.25, 0.75};
      for (uint32_t by = 0; by < kFieldBins; ++by) {
        for (uint32_t bx = 0; bx < kFieldBins; ++bx) {
          float max_ovf = 0.0f;
          for (double sy : kSubOffsets) {
            const int32_t cy = static_cast<int32_t>(field_core.yl + (by + sy) * field_bin_h);
            for (double sx : kSubOffsets) {
              const int32_t cx = static_cast<int32_t>(field_core.xl + (bx + sx) * field_bin_w);
              max_ovf = std::max(max_ovf, std::max(0.0f, rv->congestionOverflowAt({cx, cy})));
            }
          }
          ovf_grid[static_cast<size_t>(by) * kFieldBins + bx] = max_ovf;
        }
      }
      field.setCongestionGrid(field_core, kFieldBins, kFieldBins, ovf_grid);
      res.used_live_routing_congestion = true;
    }
    added_bin_util.assign(static_cast<size_t>(kFieldBins) * kFieldBins, 0.0f);
  }
  auto binIndex = [&](ieco::PointDbu pt) -> size_t {
    const uint32_t bx = std::min(
        kFieldBins - 1u,
        static_cast<uint32_t>(std::max(0.0, std::floor((pt.x - field_core.xl) / field_bin_w))));
    const uint32_t by = std::min(
        kFieldBins - 1u,
        static_cast<uint32_t>(std::max(0.0, std::floor((pt.y - field_core.yl) / field_bin_h))));
    return static_cast<size_t>(by) * kFieldBins + bx;
  };
  auto localUtilAt = [&](ieco::PointDbu pt) -> float {
    if (!field.hasDensityGrid()) return 0.0f;
    return field.utilizationAt(pt) + added_bin_util[binIndex(pt)];
  };
  auto recordInsertedBuffersInField = [&](const ieco::BufferTreeEdits& edits) {
    if (added_bin_util.empty()) return;
    for (const auto& ins : edits.insertions) {
      if (ins.buffer == ieco::kInvalidId || !design.isInstAlive(ins.buffer)) continue;
      const auto loc = design.instLocation(ins.buffer);
      const double a = static_cast<double>(design.masterSize(design.instMaster(ins.buffer)).area());
      added_bin_util[binIndex(loc)] += static_cast<float>(a / field_bin_area);
    }
  };
  auto recordInsertedInstsInField = [&](const std::vector<ieco::InstId>& insts) {
    if (added_bin_util.empty()) return;
    for (ieco::InstId buf : insts) {
      if (buf == ieco::kInvalidId || !design.isInstAlive(buf)) continue;
      const auto loc = design.instLocation(buf);
      const double a = static_cast<double>(design.masterSize(design.instMaster(buf)).area());
      added_bin_util[binIndex(loc)] += static_cast<float>(a / field_bin_area);
    }
  };

  // 1. Physics-based BUF & INV master selection (technology-agnostic).
  auto collectRepeaterChoices = [&](bool want_inverter) -> std::vector<BufChoice> {
    std::vector<BufChoice> raw;
    const uint32_t nm = design.numMasters();
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid)) continue;
      if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
      if (want_inverter) {
        if (!timing.isMasterInverter(mid)) continue;
      } else {
        if (!timing.isMasterBuffer(mid)) continue;
      }
      if (analysis::isDelayCellName(design.masterName(mid))) continue;

      std::string in_term;
      std::string out_term;
      double in_cap = 0.0;
      for (const auto& t : design.masterTermNames(mid)) {
        if (!timing.masterOutputFunction(mid, t).empty()) {
          out_term = t;
        } else {
          const float c = timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
          if (std::isfinite(c) && c > 0.0f) {
            in_term = t;
            in_cap = static_cast<double>(c);
          }
        }
      }
      if (in_term.empty() || out_term.empty() || in_cap <= 0.0) continue;

      const double r_drv = static_cast<double>(timing.masterDriveResistance(mid, ieco::CornerMode::kLate));
      const float mc = timing.masterMaxCap(mid);
      const auto arc_r = timing.predictCellArc(mid, in_term, out_term, 0.0f, 20e-12f,
                                               ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto arc_f = timing.predictCellArc(mid, in_term, out_term, 0.0f, 20e-12f,
                                               ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      double intr = 0.0;
      if (arc_r.valid && arc_f.valid) {
        intr = 0.5 * (static_cast<double>(arc_r.delay_s) + static_cast<double>(arc_f.delay_s));
      } else if (arc_r.valid) {
        intr = static_cast<double>(arc_r.delay_s);
      } else if (arc_f.valid) {
        intr = static_cast<double>(arc_f.delay_s);
      }
      if (!std::isfinite(r_drv) || r_drv <= 0.0 || !std::isfinite(intr) || intr <= 0.0) continue;

      const auto sz = design.masterSize(mid);
      BufChoice bc;
      bc.master = mid;
      bc.name = std::string(design.masterName(mid));
      bc.in_term = std::move(in_term);
      bc.out_term = std::move(out_term);
      bc.r_drv = r_drv;
      bc.in_cap = in_cap;
      bc.max_cap = (std::isfinite(mc) && mc > 0.0f) ? static_cast<double>(mc) : 0.0;
      bc.intrinsic = intr;
      bc.area_dbu2 = static_cast<double>(sz.w) * static_cast<double>(sz.h);
      raw.push_back(std::move(bc));
    }
    if (raw.empty()) return {};
    // Filter delay cells purely by Liberty physics (intrinsic > 3x min normal delay).
    double min_intr = raw.front().intrinsic;
    for (const auto& b : raw) min_intr = std::min(min_intr, b.intrinsic);
    std::vector<BufChoice> out;
    out.reserve(raw.size());
    for (const auto& b : raw) {
      if (b.intrinsic <= 3.0 * min_intr) out.push_back(b);
    }
    return out.empty() ? raw : out;
  };

  const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
  const size_t kHfnNetThreshold = std::max<size_t>(8u, opts.hfn_fanout_threshold);
  const size_t kLeafMaxFanout = std::max<size_t>(4u, opts.leaf_max_fanout);
  const size_t kTrunkMaxFanout = std::max<size_t>(4u, opts.trunk_max_fanout);
  const size_t kCascadeHfnThreshold = std::max<size_t>(8u, opts.cascade_hfn_threshold);
  const int64_t kLeafMaxHpwl = int64_t(285) * row_h;
  const int64_t kTrunkMaxHpwl = int64_t(500) * row_h;
  const double leaf_wire_cap =
      std::max(0.0, wire_c_per_dbu * (opts.postcts_timing_aware ? 0.25 : 0.35) *
                        static_cast<double>(kLeafMaxHpwl));
  const double trunk_wire_cap =
      std::max(0.0, wire_c_per_dbu * (opts.postcts_timing_aware ? 0.25 : 0.35) *
                        static_cast<double>(kTrunkMaxHpwl));
  const double leaf_fanout_ref =
      opts.postcts_timing_aware ? 10.0 : static_cast<double>(kLeafMaxFanout);

  // Evaluate BOTH BUF and INV repeaters against a SINGLE shared physical
  // reference load (fanout * ref_in_cap + physical leaf/trunk wire capacitance!) & upstream drive
  // resistance, and enforce an electrical `0.72 * max_cap` headroom filter in `pickLeaf` so
  // compact / ultra-dense HFN never under-sizes leaf repeaters below real fanout+wire load!
  auto selectTrunkAndLeaf = [&](std::vector<BufChoice>& choices, bool compact_mode,
                                double compact_trunk_mult, double shared_ref_in_cap,
                                double shared_ref_r_drv, BufChoice& out_trunk,
                                BufChoice& out_leaf) -> bool {
    if (choices.empty()) return false;
    const double ref_in_cap = std::max(1e-17, shared_ref_in_cap);
    const double ref_r_drv = std::max(1.0, shared_ref_r_drv);

    const double trunk_load =
        (opts.postcts_timing_aware ? 28.0 : (compact_mode ? 55.0 : 100.0)) * ref_in_cap +
        trunk_wire_cap;
    const double leaf_load = leaf_fanout_ref * ref_in_cap + leaf_wire_cap;
    const double upstream_r = 2.0 * ref_r_drv;
    double min_area = choices.front().area_dbu2;
    for (auto& b : choices) {
      b.trunk_delay = b.intrinsic + b.r_drv * trunk_load + upstream_r * b.in_cap;
      b.leaf_delay = b.intrinsic + b.r_drv * leaf_load + upstream_r * b.in_cap;
      min_area = std::min(min_area, b.area_dbu2);
    }

    out_trunk = choices.front();
    bool has_trunk = false;
    const double max_trunk_area =
        opts.postcts_timing_aware
            ? (min_area * 4.5)
            : (compact_mode ? (min_area * compact_trunk_mult) : 0.0);
    auto pickTrunk = [&](double area_cap, bool enforce_cap) {
      for (const auto& b : choices) {
        if (area_cap > 0.0 && b.area_dbu2 > area_cap) continue;
        if (enforce_cap && b.max_cap > 0.0 && trunk_load > b.max_cap * 0.80) continue;
        if (!has_trunk || b.trunk_delay < out_trunk.trunk_delay ||
            (b.trunk_delay == out_trunk.trunk_delay && b.name < out_trunk.name)) {
          out_trunk = b;
          has_trunk = true;
        }
      }
    };
    pickTrunk(max_trunk_area, /*enforce_cap=*/true);
    if (!has_trunk) pickTrunk(0.0, /*enforce_cap=*/true);
    if (!has_trunk) pickTrunk(max_trunk_area, /*enforce_cap=*/false);
    if (!has_trunk) pickTrunk(0.0, /*enforce_cap=*/false);

    double min_leaf_delay = std::numeric_limits<double>::infinity();
    for (const auto& b : choices) {
      if (b.max_cap > 0.0 && leaf_load > b.max_cap * 0.72) continue;
      min_leaf_delay = std::min(min_leaf_delay, b.leaf_delay);
    }
    if (!std::isfinite(min_leaf_delay)) {
      min_leaf_delay = choices.front().leaf_delay;
      for (const auto& b : choices) min_leaf_delay = std::min(min_leaf_delay, b.leaf_delay);
    }
    const double max_compact_leaf_area =
        opts.postcts_timing_aware
            ? std::max(min_area * 2.0, out_trunk.area_dbu2 * 0.65)
            : (compact_mode ? std::max(min_area * 2.2, out_trunk.area_dbu2 * 0.50)
                            : (out_trunk.area_dbu2 * 0.55));
    out_leaf = out_trunk;
    bool has_leaf = false;
    auto pickLeaf = [&](double area_cap, double delay_mult, bool enforce_cap) {
      for (const auto& b : choices) {
        if (enforce_cap && b.max_cap > 0.0 && leaf_load > b.max_cap * 0.72) continue;
        if (b.leaf_delay > min_leaf_delay * delay_mult) continue;
        if (area_cap > 0.0 && b.area_dbu2 > area_cap) continue;
        if (!has_leaf || b.area_dbu2 < out_leaf.area_dbu2 ||
            (b.area_dbu2 == out_leaf.area_dbu2 && b.leaf_delay < out_leaf.leaf_delay) ||
            (b.area_dbu2 == out_leaf.area_dbu2 && b.leaf_delay == out_leaf.leaf_delay &&
             b.name < out_leaf.name)) {
          out_leaf = b;
          has_leaf = true;
        }
      }
    };
    const double leaf_delay_mult = opts.postcts_timing_aware ? 1.35 : 1.55;
    pickLeaf(max_compact_leaf_area, leaf_delay_mult, /*enforce_cap=*/true);
    if (!has_leaf) pickLeaf(0.0, leaf_delay_mult, /*enforce_cap=*/true);
    if (!has_leaf) pickLeaf(0.0, 1.55, /*enforce_cap=*/false);
    return true;
  };

  std::vector<BufChoice> bufs = collectRepeaterChoices(/*want_inverter=*/false);
  if (bufs.empty()) return res;
  // Single technology-calibrated reference load (shared identically by BUF and INV scoring).
  double shared_ref_in_cap = static_cast<double>(scale.c_typ);
  double shared_ref_r_drv = static_cast<double>(scale.r_typ);
  {
    std::vector<double> b_caps, b_rdrvs;
    b_caps.reserve(bufs.size());
    b_rdrvs.reserve(bufs.size());
    for (const auto& b : bufs) {
      b_caps.push_back(b.in_cap);
      b_rdrvs.push_back(b.r_drv);
    }
    std::sort(b_caps.begin(), b_caps.end());
    std::sort(b_rdrvs.begin(), b_rdrvs.end());
    if (!(shared_ref_in_cap > 0.0) || !std::isfinite(shared_ref_in_cap)) {
      shared_ref_in_cap = b_caps[b_caps.size() / 2];
    }
    if (!(shared_ref_r_drv > 0.0) || !std::isfinite(shared_ref_r_drv)) {
      shared_ref_r_drv = b_rdrvs[b_rdrvs.size() / 2];
    }
  }
  BufChoice trunk_choice;
  BufChoice leaf_choice;
  const double tier1_buf_mult = ultra_dense ? 3.2 : 4.5;
  const double tier1_inv_mult = ultra_dense ? 3.8 : 5.5;
  selectTrunkAndLeaf(bufs, effective_compact_mode, tier1_buf_mult, shared_ref_in_cap,
                     shared_ref_r_drv, trunk_choice, leaf_choice);

  std::vector<BufChoice> invs;
  BufChoice inv_trunk_choice;
  BufChoice inv_leaf_choice;
  bool use_inv_tree = false;
  if (opts.allow_inverter_tree) {
    invs = collectRepeaterChoices(/*want_inverter=*/true);
    if (selectTrunkAndLeaf(invs, effective_compact_mode, tier1_inv_mult, shared_ref_in_cap,
                           shared_ref_r_drv, inv_trunk_choice, inv_leaf_choice)) {
      // Compare polarity-preserving 2-stage repeater pairs (trunk -> 6x leaf -> leaf_load)
      // apples-to-apples instead of 1 INV stage vs 1 non-inverting BUF! Also guard against
      // forcing an even-depth INV BalancedRef when the INV trunk has >> BUF trunk input cap
      // (which overloads weak combinational drivers and forces depth 4->6; HfnTreeSolver DP
      // still has the full BUF+INV palette and selects stepped INV pairs wherever STA wins!).
      const double ref_leaf_load =
          leaf_fanout_ref * std::max(1e-17, shared_ref_in_cap) + leaf_wire_cap;
      const double ref_up_r = 2.0 * std::max(1.0, shared_ref_r_drv);
      const double inv_pair_d =
          ref_up_r * inv_trunk_choice.in_cap +
          inv_trunk_choice.intrinsic + inv_trunk_choice.r_drv * (6.0 * inv_leaf_choice.in_cap) +
          inv_leaf_choice.intrinsic + inv_leaf_choice.r_drv * ref_leaf_load;
      const double buf_pair_d =
          ref_up_r * trunk_choice.in_cap +
          trunk_choice.intrinsic + trunk_choice.r_drv * (6.0 * leaf_choice.in_cap) +
          leaf_choice.intrinsic + leaf_choice.r_drv * ref_leaf_load;
      const bool trunk_cap_safe =
          (trunk_choice.in_cap <= 0.0) || (inv_trunk_choice.in_cap <= trunk_choice.in_cap * 1.35);
      if (effective_compact_mode) {
        if (inv_leaf_choice.area_dbu2 < leaf_choice.area_dbu2 * 0.95 ||
            inv_pair_d < buf_pair_d * 0.92) {
          use_inv_tree = true;
        }
      } else if (trunk_cap_safe && inv_pair_d < buf_pair_d * 0.92) {
        use_inv_tree = true;
      }
    }
  }

  // Tier-2 compact repeaters for non-critical / unconstrained HFN nets (when two-tier HFN enabled
  // or auto-engaged on high-density >=86% chips).
  BufChoice compact_trunk_choice = trunk_choice;
  BufChoice compact_leaf_choice = leaf_choice;
  BufChoice compact_inv_trunk_choice = inv_trunk_choice;
  BufChoice compact_inv_leaf_choice = inv_leaf_choice;
  bool compact_use_inv_tree = use_inv_tree;
  if (dense_auto_two_tier) {
    const double tier2_buf_mult = ultra_dense ? 2.4 : 3.2;
    const double tier2_inv_mult = ultra_dense ? 2.8 : 3.8;
    selectTrunkAndLeaf(bufs, /*compact_mode=*/true, tier2_buf_mult, shared_ref_in_cap,
                       shared_ref_r_drv, compact_trunk_choice, compact_leaf_choice);
    compact_use_inv_tree = false;
    if (opts.allow_inverter_tree && !invs.empty() &&
        selectTrunkAndLeaf(invs, /*compact_mode=*/true, tier2_inv_mult, shared_ref_in_cap,
                           shared_ref_r_drv, compact_inv_trunk_choice, compact_inv_leaf_choice)) {
      if (compact_inv_leaf_choice.area_dbu2 < compact_leaf_choice.area_dbu2 * 0.95 ||
          compact_inv_leaf_choice.leaf_delay < compact_leaf_choice.leaf_delay * 0.92) {
        compact_use_inv_tree = true;
      }
    }
    res.compact_leaf_master =
        compact_use_inv_tree ? compact_inv_leaf_choice.name : compact_leaf_choice.name;
    res.compact_trunk_master =
        compact_use_inv_tree ? compact_inv_trunk_choice.name : compact_trunk_choice.name;
  }

  res.leaf_master = use_inv_tree ? inv_leaf_choice.name : leaf_choice.name;
  res.trunk_master = use_inv_tree ? inv_trunk_choice.name : trunk_choice.name;

  // 2. Collect all eligible HFN nets & precompute per-net load counts for cascade-HFN priority.
  const auto core = design.coreBox().valid() ? design.coreBox() : design.dieBox();
  const auto clampCore = [&](int32_t x, int32_t y) -> ieco::PointDbu {
    return {std::clamp(x, core.xl, core.xh), std::clamp(y, core.yl, core.yh)};
  };

  std::unordered_map<ieco::NetId, size_t> initial_load_counts;
  std::unordered_set<ieco::NetId> drv_entry_nets;
  std::vector<ieco::NetId> hfn_nets;
  const uint32_t nn = design.numNetSlots();
  const size_t kMinDrvSinks = std::max<size_t>(4u, opts.min_drv_sinks);
  uint32_t icg_upsized = 0;

  // Semantic pure-Liberty clock-gating equivalence:
  // Prefer TimingView::equivMasters (under OpenSTA, matches latch polarity POS/NEG, port
  // roles C/CGC/CGE/CGO, and all timing arc roles & senses). Require identical row height
  // and pin signature; never silently match unrelated latch polarities or enable senses!
  auto sortedMasterTerms = [&](ieco::MasterId mid) -> std::vector<std::string> {
    auto t = design.masterTermNames(mid);
    std::sort(t.begin(), t.end());
    return t;
  };
  std::unordered_map<ieco::MasterId, std::unordered_set<ieco::MasterId>> icg_equiv_cache;
  auto areIcgMastersSemanticallyEquiv = [&](ieco::MasterId orig_mid,
                                            ieco::MasterId cand_mid) -> bool {
    if (orig_mid == cand_mid) return true;
    auto it = icg_equiv_cache.find(orig_mid);
    if (it == icg_equiv_cache.end()) {
      std::unordered_set<ieco::MasterId> eq_set;
      for (ieco::MasterId eq : timing.equivMasters(orig_mid)) {
        eq_set.insert(eq);
      }
      it = icg_equiv_cache.emplace(orig_mid, std::move(eq_set)).first;
    }
    if (!it->second.empty()) {
      return it->second.count(cand_mid) > 0;
    }
    // Under OpenSTA, an empty equivMasters set means no proven drop-in equivalent exists.
    if (timing.activeBackend() == ieco::TimingBackendKind::kOpenSta) {
      return false;
    }
    // Fallback for backends without equivMasters for ICGs: require identical pin names,
    // identical NLDM arc (in_term, out_term, sense) signature, and identical library.
    if (timing.masterLibraryName(orig_mid) != timing.masterLibraryName(cand_mid)) return false;
    auto arcSig = [&](ieco::MasterId mid) {
      std::vector<std::tuple<std::string, std::string, int>> sig;
      for (const auto& a : timing.masterNldmArcs(mid, ieco::CornerMode::kLate)) {
        sig.emplace_back(a.in_term, a.out_term, a.sense);
      }
      std::sort(sig.begin(), sig.end());
      sig.erase(std::unique(sig.begin(), sig.end()), sig.end());
      return sig;
    };
    const auto s0 = arcSig(orig_mid);
    if (s0.empty()) return false;
    return s0 == arcSig(cand_mid);
  };
  const double icg_max_area_dbu2 =
      std::min(0.95, std::max(opts.max_utilization, res.util_before + 0.015)) * core_area;

  // Pre-collect clock-gating masters once and batch non-SDC ICG upsizes in a read-only scan
  // BEFORE mutating DesignView so OpenSTA runs O(1) incremental timing refresh.
  struct IcgMasterInfo {
    ieco::MasterId mid = ieco::kInvalidId;
    int32_t h = 0;
    double area = 0.0;
    std::vector<std::string> terms;
    float r_drv = 0.0f;
  };
  std::vector<IcgMasterInfo> icg_masters;
  for (ieco::MasterId cm = 0; cm < design.numMasters(); ++cm) {
    if (!design.isMasterCore(cm)) continue;
    if (opts.respect_dont_use && design.isDontUseMaster(cm)) continue;
    if (!timing.isMasterClockGating(cm)) continue;
    const auto csz = design.masterSize(cm);
    IcgMasterInfo info;
    info.mid = cm;
    info.h = csz.h;
    info.area = static_cast<double>(csz.w) * static_cast<double>(csz.h);
    info.terms = sortedMasterTerms(cm);
    info.r_drv = timing.masterDriveResistance(cm, ieco::CornerMode::kLate);
    icg_masters.push_back(std::move(info));
  }
  struct PendingIcgUpsize {
    ieco::InstId inst = ieco::kInvalidId;
    ieco::MasterId orig_mid = ieco::kInvalidId;
    ieco::MasterId new_mid = ieco::kInvalidId;
    ieco::NetId out_net = ieco::kInvalidId;
    ieco::PinId out_pin = ieco::kInvalidId;
    size_t load_count = 0;
    double delta_area = 0.0;
  };
  struct NonSdcIcgNet {
    ieco::NetId nid = ieco::kInvalidId;
    ieco::PinId drv = ieco::kInvalidId;
    ieco::InstId inst = ieco::kInvalidId;
    ieco::MasterId orig_mid = ieco::kInvalidId;
    double delta_area = 0.0;
    bool was_upsized = false;
  };
  std::vector<PendingIcgUpsize> pending_icg_upsizes;
  std::vector<NonSdcIcgNet> non_sdc_icg_nets;
  double planned_icg_area = live_area;

  for (ieco::NetId nid = 0; nid < nn; ++nid) {
    if (!design.isNetAlive(nid) || design.isClockNet(nid) || timing.isClockNet(nid)) continue;
    if (opts.respect_dont_touch && design.isDontTouchNet(nid)) continue;
    ieco::PinId drv = ieco::kInvalidId;
    std::vector<ieco::PinId> loads;
    if (!collectDriverAndLoads(design, nid, drv, loads)) continue;
    if (timing.isClockPin(drv)) continue;
    bool is_non_sdc_icg = false;
    if (!design.pinIsIoPort(drv)) {
      const ieco::InstId di = design.pinInst(drv);
      if (di != ieco::kInvalidId && design.isInstAlive(di)) {
        if (design.isInstProtected(di)) continue;
        if (timing.isMasterClockGating(design.instMaster(di))) {
          is_non_sdc_icg = true;
          if (!design.isInstFixed(di) && loads.size() >= kMinDrvSinks) {
            const NetDrvState pre_st = measureNetDrv(design, timing, nid);
            const float net_cap = timing.netTotalCap(nid, ieco::CornerMode::kLate);
            const ieco::MasterId orig_mid = design.instMaster(di);
            const std::string out_term(design.pinTermName(drv));
            const float orig_mc = timing.masterMaxCap(orig_mid, out_term);
            const bool needs_icg_fix =
                (pre_st.cap_vios > 0 || pre_st.slew_vios > 0) ||
                (std::isfinite(net_cap) && std::isfinite(orig_mc) && orig_mc > 0.0f &&
                 net_cap > 0.72f * orig_mc);
            if (needs_icg_fix) {
              const auto orig_sz = design.masterSize(orig_mid);
              const double orig_a =
                  static_cast<double>(orig_sz.w) * static_cast<double>(orig_sz.h);
              const auto orig_terms = sortedMasterTerms(orig_mid);
              ieco::MasterId best_mid = ieco::kInvalidId;
              float best_mc = (std::isfinite(orig_mc) && orig_mc > 0.0f) ? orig_mc : 0.0f;
              float best_r = timing.masterDriveResistance(orig_mid, ieco::CornerMode::kLate);
              double best_a = orig_a;
              const float target_mc =
                  (std::isfinite(net_cap) && net_cap > 0.0f) ? (net_cap * 1.35f) : (best_mc * 2.0f);
              for (const auto& cm : icg_masters) {
                if (cm.mid == orig_mid || cm.h != orig_sz.h) continue;
                if (cm.terms != orig_terms) continue;
                if (!areIcgMastersSemanticallyEquiv(orig_mid, cm.mid)) continue;
                const float cmc = timing.masterMaxCap(cm.mid, out_term);
                if (!std::isfinite(cmc) || cmc <= best_mc * 1.05f) continue;
                if (planned_icg_area + (cm.area - orig_a) > icg_max_area_dbu2) continue;
                const bool cur_meets = (best_mid != ieco::kInvalidId && best_mc >= target_mc);
                const bool cand_meets = (cmc >= target_mc);
                const bool same_a = std::abs(cm.area - best_a) <= 1e-6;
                const bool better_perf =
                    (cmc > best_mc * 1.01f) ||
                    (std::abs(cmc - best_mc) <= best_mc * 0.01f && std::isfinite(cm.r_drv) &&
                     (!std::isfinite(best_r) || cm.r_drv < best_r));
                if ((!cur_meets && cmc > best_mc) ||
                    (cur_meets && cand_meets &&
                     (cm.area < best_a - 1e-6 || (same_a && better_perf)))) {
                  best_mid = cm.mid;
                  best_mc = cmc;
                  best_r = cm.r_drv;
                  best_a = cm.area;
                }
              }
              if (best_mid != ieco::kInvalidId) {
                planned_icg_area += (best_a - orig_a);
                pending_icg_upsizes.push_back(
                    {di, orig_mid, best_mid, nid, drv, loads.size(), best_a - orig_a});
                non_sdc_icg_nets.push_back({nid, drv, di, orig_mid, best_a - orig_a, true});
              } else {
                non_sdc_icg_nets.push_back({nid, drv, di, orig_mid, 0.0, false});
              }
            }
          }
        }
      }
    }
    initial_load_counts[nid] = loads.size();
    if (is_non_sdc_icg) continue;
    if (loads.size() > kHfnNetThreshold) {
      hfn_nets.push_back(nid);
    } else if (opts.enable_drv_net_entry && loads.size() >= kMinDrvSinks) {
      // Multi-sink real electrical DRV entry (ported from unified_hfn_portfolio):
      // catch 8..32-sink long-wire weak-driven nets with severe cap/slew cliffs early!
      const NetDrvState drv_st = measureNetDrv(design, timing, nid);
      if ((drv_st.cap_vios > 0 && drv_st.worst_cap_ratio > 1.25f) ||
          (drv_st.slew_vios > 0 && drv_st.worst_slew_ratio > 1.35f)) {
        drv_entry_nets.insert(nid);
        hfn_nets.push_back(nid);
      }
    }
  }

  // Batch-apply all planned non-SDC ICG upsizes with a SINGLE timing refresh!
  if (!pending_icg_upsizes.empty()) {
    for (const auto& up : pending_icg_upsizes) {
      if (design.isInstAlive(up.inst) && design.replaceMaster(up.inst, up.new_mid)) {
        live_area += up.delta_area;
        ++icg_upsized;
        for (ieco::PinId ip : design.instPins(up.inst)) {
          if (design.isPinAlive(ip)) timing.markDirtyNet(design.pinNet(ip));
        }
      }
    }
    if (icg_upsized > 0) {
      timing.updateIncremental();
    }
  }
  // Only enqueue non-SDC ICG nets for Midplace HFN buffering if severe cap overload STILL remains
  // after batched ICG upsize (residual slew DRVs are shielded post-ConeOpt by runNonSdcIcgSlewShield
  // so Midplace never starves S5B1's 94% density ceiling!).
  if (opts.enable_drv_net_entry) {
    for (const auto& entry : non_sdc_icg_nets) {
      if (!design.isNetAlive(entry.nid) || !design.isPinAlive(entry.drv) ||
          !design.isInstAlive(entry.inst)) {
        continue;
      }
      const float net_cap = timing.netTotalCap(entry.nid, ieco::CornerMode::kLate);
      const float drv_mc = timing.masterMaxCap(
          design.instMaster(entry.inst), std::string(design.pinTermName(entry.drv)));
      if (std::isfinite(net_cap) && std::isfinite(drv_mc) && drv_mc > 0.0f &&
          net_cap > 0.92f * drv_mc) {
        drv_entry_nets.insert(entry.nid);
        hfn_nets.push_back(entry.nid);
      }
    }
  }
  if (hfn_nets.empty()) {
    res.icg_upsized = icg_upsized;
    if (icg_upsized > 0) {
      design.reconnectSupplies();
      if (parasitics.source() != analysis::ParasiticsSrc::kGlobalRouting) {
        parasitics.estimateAllPlacementRc();
      }
      timing.updateIncremental();
      res.util_after = live_area / core_area;
      std::clog << "[iECO-MIDHFN] rebuilt=0 drv_nets=0 icg_upsized=" << icg_upsized
                << " util=" << (res.util_before * 100.0) << "%->" << (res.util_after * 100.0)
                << "%" << std::endl;
    }
    return res;
  }

  const float chip_wns_for_sort = timing.globalMetrics().setup_wns;
  std::unordered_map<ieco::NetId, float> initial_min_slack;
  std::unordered_map<ieco::NetId, int64_t> initial_slack_bucket;
  const bool prioritize_critical_nets =
      (res.util_before >= 0.85) || ((opts.max_utilization - res.util_before) < 0.04);
  if (prioritize_critical_nets) {
    initial_min_slack.reserve(hfn_nets.size() * 2 + 4);
    initial_slack_bucket.reserve(hfn_nets.size() * 2 + 4);
    for (ieco::NetId nid : hfn_nets) {
      float msl = std::numeric_limits<float>::infinity();
      const ieco::PinId drv = design.netDriverPin(nid);
      for (ieco::PinId p : design.netPins(nid)) {
        if (p == drv || !design.isPinAlive(p)) continue;
        const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
        if (std::isfinite(sl)) msl = std::min(msl, sl);
      }
      initial_min_slack[nid] = msl;
      // Quantize to 2ps buckets so std::sort comparator is a strict weak ordering.
      initial_slack_bucket[nid] =
          std::isfinite(msl) ? static_cast<int64_t>(std::floor(static_cast<double>(msl) / 2e-12))
                             : std::numeric_limits<int64_t>::max();
    }
  }
  const float crit_sort_thresh =
      (std::isfinite(chip_wns_for_sort) && chip_wns_for_sort < 0.0f)
          ? (chip_wns_for_sort + std::max(6.0f * d_fo4, 0.25f * std::abs(chip_wns_for_sort)))
          : (2.0f * d_fo4);
  std::sort(hfn_nets.begin(), hfn_nets.end(), [&](ieco::NetId a, ieco::NetId b) {
    // Always process genuine >32-fanout HFN cliffs BEFORE 8..32-sink DRV nets so medium-fanout
    // DRV nets never starve giant HFN nets of utilization budget.
    const bool a_drv_only = drv_entry_nets.count(a) > 0;
    const bool b_drv_only = drv_entry_nets.count(b) > 0;
    if (a_drv_only != b_drv_only) return !a_drv_only;
    if (prioritize_critical_nets) {
      const float sa = initial_min_slack[a];
      const float sb = initial_min_slack[b];
      const bool ca_crit = std::isfinite(sa) && sa <= crit_sort_thresh;
      const bool cb_crit = std::isfinite(sb) && sb <= crit_sort_thresh;
      if (ca_crit != cb_crit) return ca_crit > cb_crit;
      if (ca_crit) {
        const int64_t ba = initial_slack_bucket[a];
        const int64_t bb = initial_slack_bucket[b];
        if (ba != bb) return ba < bb;
      }
    }
    const size_t ca = initial_load_counts[a];
    const size_t cb = initial_load_counts[b];
    if (ca != cb) return ca > cb;
    return design.netName(a) < design.netName(b);
  });

  const auto isCascadeHfnSink = [&](ieco::PinId pin) -> bool {
    if (design.pinIsIoPort(pin)) return false;
    const ieco::InstId inst = design.pinInst(pin);
    if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) return false;
    for (ieco::PinId op : design.instPins(inst)) {
      if (design.pinDir(op) != ieco::PinDir::kOutput) continue;
      const ieco::NetId on = design.pinNet(op);
      if (on == ieco::kInvalidId) continue;
      auto it = initial_load_counts.find(on);
      if (it != initial_load_counts.end() && it->second >= kCascadeHfnThreshold) {
        return true;
      }
    }
    return false;
  };

  const uint32_t buf_cap =
      (opts.max_buffers > 0) ? opts.max_buffers : std::numeric_limits<uint32_t>::max();
  const double max_area_dbu2 = opts.max_utilization * core_area;
  // Cap even the very first rebuilt HFN net so a giant net cannot blindly blow past util ceiling;
  // tighten headroom on ultra-dense (>=88%) chips to avoid legalization/routing cliffs.
  const double hard_first_net_area_dbu2 =
      ultra_dense
          ? std::max(max_area_dbu2,
                     std::min(0.95, std::max(opts.max_utilization, res.util_before + 0.015)) *
                         core_area)
          : std::max(max_area_dbu2, std::min(0.96, opts.max_utilization + 0.02) * core_area);

  // Build unified dual-polarity repeater palette once for the entire chip!
  std::vector<HfnRepeaterModel> palette = buildHfnRepeaterPalette(
      design, timing, scale, opts.allow_inverter_tree, effective_compact_mode,
      opts.respect_dont_use);
  // Ensure BalancedRef masters are always present in `palette` for exact analytical comparison.
  auto ensureMasterInPalette = [&](const BufChoice& bc, bool is_inv) {
    if (bc.master == ieco::kInvalidId) return;
    for (const auto& rm : palette) {
      if (rm.master == bc.master) return;
    }
    HfnRepeaterModel rm;
    rm.master = bc.master;
    rm.name = bc.name;
    rm.is_inv = is_inv;
    rm.in_cap_f = static_cast<float>(bc.in_cap);
    rm.max_cap_f = (bc.max_cap > 0.0) ? static_cast<float>(bc.max_cap) : std::max(scale.max_cap_typ, rm.in_cap_f * 16.0f);
    const float mslew = timing.masterMaxSlew(bc.master);
    rm.max_slew_s = (std::isfinite(mslew) && mslew > 0.0f) ? mslew : std::max(scale.slew_typ * 4.0f, 200e-12f);
    const float mfo = timing.designMaxFanoutLimit();
    rm.max_fanout = (std::isfinite(mfo) && mfo > 0.0f) ? mfo : 0.0f;
    rm.area_dbu2 = bc.area_dbu2;
    rm.delay_int_late[0] = rm.delay_int_late[1] = static_cast<float>(bc.intrinsic);
    rm.res_late[0] = rm.res_late[1] = static_cast<float>(bc.r_drv);
    rm.delay_int_early[0] = rm.delay_int_early[1] = static_cast<float>(bc.intrinsic * 0.65);
    rm.res_early[0] = rm.res_early[1] = static_cast<float>(bc.r_drv * 0.65);
    rm.slew_int_late[0] = rm.slew_int_late[1] = std::max(10e-12f, 0.25f * scale.slew_typ);
    rm.slew_res_late[0] = rm.slew_res_late[1] = static_cast<float>(bc.r_drv * 2.0);
    palette.push_back(std::move(rm));
  };
  ensureMasterInPalette(leaf_choice, false);
  ensureMasterInPalette(trunk_choice, false);
  if (use_inv_tree) {
    ensureMasterInPalette(inv_leaf_choice, true);
    ensureMasterInPalette(inv_trunk_choice, true);
  }

  HfnSolverOptions sopts;
  sopts.allow_inverters = opts.allow_inverter_tree;
  sopts.compact_area_mode = effective_compact_mode;
  sopts.max_dp_area_ratio_vs_bal = ultra_dense ? 1.15f : 1.45f;
  sopts.check_hold = true;
  // Pre-CTS ideal clock: keep 0ps hold floor (protects existing/near-zero hold paths without
  // freezing setup); Post-CTS propagated clock: preserve 15ps hold headroom.
  sopts.hold_margin_s = opts.postcts_timing_aware ? 15e-12f : 0.0f;
  sopts.max_leaf_fanout = static_cast<uint32_t>(kLeafMaxFanout);
  sopts.max_trunk_fanout = static_cast<uint32_t>(kTrunkMaxFanout);
  sopts.leaf_max_hpwl_dbu = kLeafMaxHpwl;
  sopts.wire_r_late_per_dbu = wire_r_per_dbu;
  sopts.wire_c_late_per_dbu = wire_c_per_dbu;
  sopts.wire_r_early_per_dbu =
      std::max(0.0, parasitics.effectiveEarlySignalResOhmPerM()) / dbu_per_m;
  sopts.wire_c_early_per_dbu =
      std::max(0.0, parasitics.effectiveEarlySignalCapFPerM()) / dbu_per_m;
  sopts.d_fo4_s = d_fo4;
  // Reserve 25-28% cap/slew headroom at Midplace so DP-chosen repeaters survive post-midplace
  // Nesterov global-placement cell spreading without blowing DRV!
  sopts.cap_headroom_ratio = opts.postcts_timing_aware ? 0.86f : 0.72f;
  sopts.slew_headroom_ratio = opts.postcts_timing_aware ? 0.92f : 0.80f;
  // Never weaken Tier-1 critical HFN trees before Fine GP spreading (Arm 6 vs Arm 1 proved
  // allow_area_only_swap=true cost -4.78pp on ibex and -1.94pp on ysyx); Tier-2 handles
  // area savings strictly on non-critical / unconstrained nets with 0.72/0.80 DRV headroom.
  sopts.allow_area_only_swap = false;
  sopts.core_box = core;
  sopts.respect_dont_use = opts.respect_dont_use;

  // Helper: construct the classic Balanced Spatial KD-tree as a pure ieco::BufferTreePlan
  // (zero DB mutations!) so it participates apples-to-apples as the reference baseline in
  // the unified transactional verifier (or Tier-2 compact synthesis for non-critical nets)!
  auto buildBalancedRefPlan = [&](ieco::NetId nid, ieco::PinId driver,
                                  const std::vector<ieco::PinId>& net_loads,
                                  const BufChoice& b_leaf, const BufChoice& b_trunk,
                                  const BufChoice& i_leaf, const BufChoice& i_trunk,
                                  bool prefer_inv, size_t leaf_fo, size_t trunk_fo,
                                  int64_t leaf_max_hpwl, uint32_t& out_depth) -> ieco::BufferTreePlan {
    ieco::BufferTreePlan plan;
    plan.net = nid;
    out_depth = 0;

    auto nudgeAnchorIfHot = [&](ieco::PointDbu base, int32_t bmin_x, int32_t bmax_x,
                                int32_t bmin_y, int32_t bmax_y) -> ieco::PointDbu {
      if (!opts.enable_congestion_aware_placement || !field.hasDensityGrid()) return base;
      const bool chip_is_dense = ultra_dense || (live_area >= 0.84 * core_area);
      auto hotspotScore = [&](ieco::PointDbu p) -> double {
        const double u = static_cast<double>(localUtilAt(p));
        const double ovf = static_cast<double>(field.congestionOverflowAt(p));
        // Only treat density bins as hotspots when the chip itself is genuinely dense (>=84%),
        // avoiding spurious detours around transient Coarse-GP clumps on sparse (<84%) designs.
        const double dens_term = chip_is_dense ? 4.0 * std::max(0.0, u - 0.90) : 0.0;
        const double cong_term = (ovf > 0.5) ? (2.0 * ovf) : 0.0;
        return dens_term + cong_term;
      };
      const double base_sc = hotspotScore(base);
      if (base_sc <= 0.15) return base;  // clean/normal bin -> zero detour
      const int64_t span = std::max<int64_t>(bmax_x - bmin_x, bmax_y - bmin_y);
      const int64_t step = std::clamp<int64_t>(span / 3, 2 * row_h, 10 * row_h);
      const int32_t pad = static_cast<int32_t>(std::min<int64_t>(4 * row_h, step));
      const int32_t lo_x = std::max(core.xl, bmin_x - pad);
      const int32_t hi_x = std::min(core.xh, bmax_x + pad);
      const int32_t lo_y = std::max(core.yl, bmin_y - pad);
      const int32_t hi_y = std::min(core.yh, bmax_y + pad);
      ieco::PointDbu best = base;
      double best_cost = base_sc;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          if (dx == 0 && dy == 0) continue;
          const ieco::PointDbu cand{
              std::clamp(static_cast<int32_t>(base.x + dx * step), lo_x, hi_x),
              std::clamp(static_cast<int32_t>(base.y + dy * step), lo_y, hi_y)};
          const double dist_norm =
              (std::abs(static_cast<double>(cand.x - base.x)) +
               std::abs(static_cast<double>(cand.y - base.y))) /
              static_cast<double>(std::max<int64_t>(1, step));
          const double cost = hotspotScore(cand) + 0.15 * dist_norm;
          if (cost + 0.20 < best_cost) {
            best_cost = cost;
            best = cand;
          }
        }
      }
      if (best.x != base.x || best.y != base.y) ++res.anchors_nudged;
      return best;
    };

    auto addPlanCluster = [&](const std::vector<PlanItem>& cluster, const BufChoice& bc,
                              std::optional<ieco::PointDbu> fixed_loc, uint32_t seq) -> PlanItem {
      int64_t sx = 0, sy = 0;
      int32_t min_x = cluster.front().x, max_x = min_x;
      int32_t min_y = cluster.front().y, max_y = min_y;
      ieco::BufferTreeNode bn;
      bn.master = bc.master;
      for (const auto& it : cluster) {
        sx += it.x;
        sy += it.y;
        min_x = std::min(min_x, it.x);
        max_x = std::max(max_x, it.x);
        min_y = std::min(min_y, it.y);
        max_y = std::max(max_y, it.y);
        if (it.is_node) bn.children.push_back(it.node_idx);
        else bn.loads.push_back(it.pin);
      }
      const ieco::PointDbu raw_loc =
          fixed_loc.has_value()
              ? clampCore(fixed_loc->x, fixed_loc->y)
              : clampCore(static_cast<int32_t>(sx / static_cast<int64_t>(cluster.size())),
                          static_cast<int32_t>(sy / static_cast<int64_t>(cluster.size())));
      const ieco::PointDbu loc =
          fixed_loc.has_value() ? raw_loc : nudgeAnchorIfHot(raw_loc, min_x, max_x, min_y, max_y);
      bn.location = loc;
      const size_t my_idx = plan.nodes.size();
      plan.nodes.push_back(std::move(bn));
      return PlanItem{true, ieco::kInvalidId, my_idx, loc.x, loc.y, seq};
    };

    auto buildEvenInvPlan = [&](std::vector<PlanItem>& targets, size_t first_max_fo,
                                int64_t first_max_hpwl, const BufChoice& first_bc,
                                uint32_t& depth_out) -> std::vector<PlanItem> {
      depth_out = 0;
      if (targets.empty()) return {};
      std::vector<std::vector<PlanItem>> leaf_clusters;
      partitionPlanItemsRec(targets, 0, targets.size(), first_max_fo, first_max_hpwl, leaf_clusters);
      std::vector<PlanItem> cur;
      cur.reserve(leaf_clusters.size());
      uint32_t seq = 0;
      for (const auto& cl : leaf_clusters) {
        cur.push_back(addPlanCluster(cl, first_bc, std::nullopt, seq++));
      }
      depth_out = 1;
      while (cur.size() > trunk_fo || (depth_out % 2u == 1u)) {
        std::vector<std::vector<PlanItem>> clusters;
        if (cur.size() <= trunk_fo && (depth_out % 2u == 1u)) {
          const size_t close_fo =
              (cur.size() <= 8u) ? cur.size() : std::min<size_t>(trunk_fo, 6u);
          partitionPlanItemsRec(cur, 0, cur.size(), std::max<size_t>(1u, close_fo), kTrunkMaxHpwl,
                                clusters);
        } else {
          partitionPlanItemsRec(cur, 0, cur.size(), trunk_fo, kTrunkMaxHpwl, clusters);
        }
        std::vector<PlanItem> next;
        next.reserve(clusters.size());
        uint32_t tseq = 0;
        for (const auto& cl : clusters) {
          next.push_back(addPlanCluster(cl, i_trunk, std::nullopt, tseq++));
        }
        cur = std::move(next);
        ++depth_out;
      }
      return cur;
    };

    auto buildBufPlan = [&](std::vector<PlanItem>& targets, size_t first_max_fo,
                            int64_t first_max_hpwl, const BufChoice& first_bc,
                            uint32_t& depth_out) -> std::vector<PlanItem> {
      depth_out = 0;
      if (targets.empty()) return {};
      std::vector<std::vector<PlanItem>> leaf_clusters;
      partitionPlanItemsRec(targets, 0, targets.size(), first_max_fo, first_max_hpwl, leaf_clusters);
      std::vector<PlanItem> cur;
      cur.reserve(leaf_clusters.size());
      uint32_t seq = 0;
      for (const auto& cl : leaf_clusters) {
        cur.push_back(addPlanCluster(cl, first_bc, std::nullopt, seq++));
      }
      depth_out = 1;
      while (cur.size() > trunk_fo) {
        std::vector<std::vector<PlanItem>> clusters;
        partitionPlanItemsRec(cur, 0, cur.size(), trunk_fo, kTrunkMaxHpwl, clusters);
        std::vector<PlanItem> next;
        next.reserve(clusters.size());
        uint32_t tseq = 0;
        for (const auto& cl : clusters) {
          next.push_back(addPlanCluster(cl, b_trunk, std::nullopt, tseq++));
        }
        cur = std::move(next);
        ++depth_out;
      }
      return cur;
    };

    std::vector<PlanItem> normal_loads;
    std::vector<PlanItem> priority_loads;
    normal_loads.reserve(net_loads.size());
    uint32_t seq_id = 0;
    for (ieco::PinId load : net_loads) {
      const auto loc = design.pinLocation(load);
      PlanItem pi{false, load, 0, loc.x, loc.y, seq_id++};
      if (isCascadeHfnSink(load)) priority_loads.push_back(pi);
      else normal_loads.push_back(pi);
    }

    std::vector<PlanItem> level_nodes;
    if (prefer_inv) {
      if (!normal_loads.empty()) {
        level_nodes = buildEvenInvPlan(normal_loads, leaf_fo, leaf_max_hpwl, i_leaf, out_depth);
      }
      std::vector<PlanItem> prio_nodes = std::move(priority_loads);
      if (prio_nodes.size() > 4) {
        uint32_t pd = 0;
        prio_nodes = buildEvenInvPlan(prio_nodes, trunk_fo, kTrunkMaxHpwl, i_trunk, pd);
        out_depth = std::max(out_depth, pd);
      }
      for (const auto& item : prio_nodes) level_nodes.push_back(item);
      if (level_nodes.size() > trunk_fo) {
        uint32_t ed = 0;
        level_nodes = buildEvenInvPlan(level_nodes, trunk_fo, kTrunkMaxHpwl, i_trunk, ed);
        out_depth += ed;
      }
    } else {
      if (!normal_loads.empty()) {
        level_nodes = buildBufPlan(normal_loads, leaf_fo, leaf_max_hpwl, b_leaf, out_depth);
      }
      std::vector<PlanItem> prio_nodes = std::move(priority_loads);
      while (prio_nodes.size() > 4) {
        std::vector<std::vector<PlanItem>> clusters;
        partitionPlanItemsRec(prio_nodes, 0, prio_nodes.size(), trunk_fo, kTrunkMaxHpwl, clusters);
        std::vector<PlanItem> next;
        uint32_t pseq = 0;
        for (const auto& cl : clusters) {
          next.push_back(addPlanCluster(cl, b_trunk, std::nullopt, pseq++));
        }
        prio_nodes = std::move(next);
        out_depth = std::max(out_depth, 1u);
      }
      for (const auto& item : prio_nodes) level_nodes.push_back(item);
      while (level_nodes.size() > trunk_fo) {
        std::vector<std::vector<PlanItem>> clusters;
        partitionPlanItemsRec(level_nodes, 0, level_nodes.size(), trunk_fo, kTrunkMaxHpwl,
                              clusters);
        std::vector<PlanItem> next;
        uint32_t tseq = 0;
        for (const auto& cl : clusters) {
          next.push_back(addPlanCluster(cl, b_trunk, std::nullopt, tseq++));
        }
        level_nodes = std::move(next);
        ++out_depth;
      }
    }

    // Weak-driver non-inverting root shield (preserves exact even-INV polarity!).
    if (!level_nodes.empty()) {
      double drv_r = 0.0;
      if (!design.pinIsIoPort(driver)) {
        const ieco::InstId di = design.pinInst(driver);
        if (di != ieco::kInvalidId && design.isInstAlive(di)) {
          drv_r = static_cast<double>(
              timing.masterDriveResistance(design.instMaster(di), ieco::CornerMode::kLate));
        }
      }
      const size_t root_fo = level_nodes.size();
      const bool weak_drv =
          (drv_r <= 0.0) ||
          (drv_r > (opts.postcts_timing_aware ? b_leaf.r_drv * 3.0 : b_trunk.r_drv * 2.5));
      const bool need_root_buf =
          opts.postcts_timing_aware ? ((root_fo > 6 && weak_drv) || root_fo > 10)
                                    : (root_fo > 2 && (weak_drv || root_fo > 6));
      if (need_root_buf) {
        const auto dloc = design.pinLocation(driver);
        (void)addPlanCluster(level_nodes, b_trunk, dloc, 0u);
        ++out_depth;
      }
    }
    return plan;
  };

  // 3. Unified HFN Buffer-Tree Synthesis loop:
  //    - Tier-2 (when enable_two_tier_area_hfn): unconstrained or slack-abundant non-critical
  //      nets use compact repeaters + wider fanout, verified electrically for 0 DRV & hold/setup
  //      safety with automatic fallback to Tier-1.
  //    - Tier-1 (critical / tight-slack nets): BalancedRef competes against Dual-Window DP
  //      finalists from HfnTreeSolver inside the unified transactional verifier.
  float chip_wns_s = timing.globalMetrics().setup_wns;
  bool refreshed_chip_wns_post_giant = false;
  const size_t kNoncritLeafFo = std::max<size_t>(
      kLeafMaxFanout,
      static_cast<size_t>(ultra_dense ? std::max<uint32_t>(opts.noncrit_leaf_max_fanout, 32u)
                                      : opts.noncrit_leaf_max_fanout));
  const size_t kNoncritTrunkFo = std::max<size_t>(
      kTrunkMaxFanout,
      static_cast<size_t>(ultra_dense ? std::max<uint32_t>(opts.noncrit_trunk_max_fanout, 18u)
                                      : opts.noncrit_trunk_max_fanout));
  bool sta_dirty_from_fast_commits = false;
  for (ieco::NetId nid : hfn_nets) {
    if (res.buffers_inserted >= buf_cap || live_area >= max_area_dbu2) break;
    if (!design.isNetAlive(nid)) continue;
    ieco::PinId driver = ieco::kInvalidId;
    std::vector<ieco::PinId> net_loads;
    const bool is_drv_entry = drv_entry_nets.count(nid) > 0;
    if (!collectDriverAndLoads(design, nid, driver, net_loads)) {
      continue;
    }
    if (!is_drv_entry && net_loads.size() <= kLeafMaxFanout) {
      continue;
    }
    if (is_drv_entry && net_loads.size() < kMinDrvSinks) {
      continue;
    }
    const size_t net_leaf_fo =
        is_drv_entry ? std::min<size_t>(kLeafMaxFanout, std::max<size_t>(4u, net_loads.size() / 2u))
                     : kLeafMaxFanout;

    // Refresh chip_wns_s ONCE after the first few giant unbuffered HFN nets are built so
    // an initial >5ns unbuffered HFN cliff doesn't distort Tier-2 classification, WITHOUT
    // calling globalMetrics() on every net (O(1) scans instead of O(N_hfn) scans!).
    if (dense_auto_two_tier && !refreshed_chip_wns_post_giant && res.nets_rebuilt >= 6u &&
        std::isfinite(chip_wns_s) && chip_wns_s < -3000e-12f) {
      if (sta_dirty_from_fast_commits) {
        timing.updateIncremental();
        sta_dirty_from_fast_commits = false;
      }
      chip_wns_s = timing.globalMetrics().setup_wns;
      refreshed_chip_wns_post_giant = true;
    }
    if (dense_auto_two_tier && sta_dirty_from_fast_commits) {
      timing.updateIncremental();
      sta_dirty_from_fast_commits = false;
    }
    bool has_constrained_timing = false;
    float min_sink_late_slack = std::numeric_limits<float>::infinity();
    float max_sink_late_slack = -std::numeric_limits<float>::infinity();
    for (ieco::PinId lp : net_loads) {
      if (std::isfinite(timing.pinRequired(lp, ieco::CornerMode::kLate, ieco::RiseFall::kRise)) ||
          std::isfinite(timing.pinRequired(lp, ieco::CornerMode::kLate, ieco::RiseFall::kFall))) {
        has_constrained_timing = true;
        const float sl = timing.pinWorstSlack(lp, ieco::CornerMode::kLate);
        if (std::isfinite(sl)) {
          min_sink_late_slack = std::min(min_sink_late_slack, sl);
          max_sink_late_slack = std::max(max_sink_late_slack, sl);
        }
      }
    }
    // Never send a skewed critical net (prime candidate for Tier-1 Critical-Sink Isolation!)
    // into Tier-2 compact synthesis.
    const bool has_critical_skew =
        std::isfinite(min_sink_late_slack) && min_sink_late_slack < 2.0f * d_fo4 &&
        std::isfinite(max_sink_late_slack) &&
        (max_sink_late_slack - min_sink_late_slack) > 4.0f * d_fo4;
    const bool pos_abundant =
        std::isfinite(min_sink_late_slack) && min_sink_late_slack > 5.0f * d_fo4 &&
        (!std::isfinite(chip_wns_s) || min_sink_late_slack > chip_wns_s + 8.0f * d_fo4);
    // Under genuine density/budget pressure (>=84% util or <4% headroom), allow strictly
    // non-skewed, deeply off-critical nets on negative-WNS chips to use compact Tier-2 trees
    // with strict post-build slack & DRV verification. On sparse (<84%) chips, never weaken
    // negatively-slacked HFN nets for minor buffer savings.
    const bool dense_pressure_now =
        ultra_dense || (live_area >= 0.84 * core_area) ||
        (max_area_dbu2 - live_area < 0.04 * core_area);
    const float rel_slack_floor =
        std::max(ultra_dense ? -1500e-12f : -1200e-12f,
                 (ultra_dense ? 0.50f : 0.35f) * chip_wns_s);
    const bool neg_chip_rel_noncrit =
        dense_pressure_now && !has_critical_skew && std::isfinite(chip_wns_s) &&
        chip_wns_s < -4.0f * d_fo4 && std::isfinite(min_sink_late_slack) &&
        min_sink_late_slack > rel_slack_floor &&
        min_sink_late_slack >
            chip_wns_s + std::max<float>(std::max(8.0f * d_fo4, 350e-12f),
                                         0.45f * std::abs(chip_wns_s));
    const bool is_tier2_noncrit =
        dense_auto_two_tier && (!has_constrained_timing || pos_abundant || neg_chip_rel_noncrit);

    const double net_area_cap =
        (res.nets_rebuilt == 0) ? hard_first_net_area_dbu2 : max_area_dbu2;
    const uint32_t rem_bufs =
        (opts.max_buffers > 0) ? (buf_cap - res.buffers_inserted) : 0u;

    // Tier-2 compact fast path with electrical DRV + setup/hold verification & Tier-1 fallback.
    if (is_tier2_noncrit) {
      uint32_t cmp_depth = 0;
      const size_t cmp_leaf_fo = is_drv_entry ? net_leaf_fo : kNoncritLeafFo;
      ieco::BufferTreePlan cmp_plan = buildBalancedRefPlan(
          nid, driver, net_loads, compact_leaf_choice, compact_trunk_choice,
          compact_inv_leaf_choice, compact_inv_trunk_choice, compact_use_inv_tree, cmp_leaf_fo,
          kNoncritTrunkFo, kLeafMaxHpwl, cmp_depth);
      if (!cmp_plan.nodes.empty()) {
        if (sta_dirty_from_fast_commits) {
          timing.updateIncremental();
          sta_dirty_from_fast_commits = false;
        }
        std::vector<float> base_early;
        if (has_constrained_timing) {
          base_early.resize(net_loads.size(), std::numeric_limits<float>::infinity());
          for (size_t i = 0; i < net_loads.size(); ++i) {
            base_early[i] = timing.pinWorstSlack(net_loads[i], ieco::CornerMode::kEarly);
          }
        }
        const auto orig_rc = parasitics.snapshotNetRc(nid);
        ieco::EcoTransaction cmp_tx(design);
        ieco::BufferInsertionOptions bio;
        bio.buffer_name_prefix = "midhfn_cmp";
        bio.net_name_prefix = "midhfn_cnet";
        const auto edits = design.applyBufferTree(cmp_plan, bio);
        bool cmp_ok = edits.ok && !edits.insertions.empty();
        double actual_area = 0.0;
        uint32_t actual_bufs = 0;
        std::vector<ieco::NetId> created_nets;
        if (cmp_ok) {
          created_nets.reserve(edits.insertions.size());
          for (const auto& ins : edits.insertions) {
            if (ins.buffer != ieco::kInvalidId && design.isInstAlive(ins.buffer)) {
              actual_area +=
                  static_cast<double>(design.masterSize(design.instMaster(ins.buffer)).area());
              ++actual_bufs;
            }
            if (ins.output_net != ieco::kInvalidId && design.isNetAlive(ins.output_net)) {
              created_nets.push_back(ins.output_net);
            }
          }
          if (live_area + actual_area > net_area_cap + 1e-6 ||
              (rem_bufs > 0 && actual_bufs > rem_bufs)) {
            cmp_ok = false;
          }
        }
        if (cmp_ok) {
          parasitics.estimateNetPlacementRc(nid, /*apply_spef_scale=*/false);
          timing.markDirtyNet(nid);
          for (ieco::NetId cn : created_nets) {
            parasitics.estimateNetPlacementRc(cn, /*apply_spef_scale=*/false);
            timing.markDirtyNet(cn);
          }
          timing.updateIncremental();
          auto checkNetClean = [&](ieco::NetId cn) -> bool {
            const NetDrvState d = measureNetDrv(design, timing, cn);
            return d.cap_vios == 0 && d.slew_vios == 0 &&
                   d.worst_cap_ratio <= sopts.cap_headroom_ratio &&
                   d.worst_slew_ratio <= sopts.slew_headroom_ratio;
          };
          if (!checkNetClean(nid)) cmp_ok = false;
          for (size_t i = 0; cmp_ok && i < created_nets.size(); ++i) {
            if (!checkNetClean(created_nets[i])) cmp_ok = false;
          }
          if (cmp_ok && has_constrained_timing) {
            const float min_allowed_sl =
                pos_abundant
                    ? (2.0f * d_fo4)
                    : std::max(chip_wns_s + std::max(5.0f * d_fo4, 0.20f * std::abs(chip_wns_s)),
                               min_sink_late_slack - 4.0f * d_fo4);
            for (size_t i = 0; i < net_loads.size(); ++i) {
              const float sl = timing.pinWorstSlack(net_loads[i], ieco::CornerMode::kLate);
              if (std::isfinite(sl) && sl < min_allowed_sl) {
                cmp_ok = false;
                break;
              }
              if (std::isfinite(base_early[i])) {
                const float he = timing.pinWorstSlack(net_loads[i], ieco::CornerMode::kEarly);
                const float hfloor = std::min(base_early[i], sopts.hold_margin_s) - 2e-12f;
                if (std::isfinite(he) && he < hfloor) {
                  cmp_ok = false;
                  break;
                }
              }
            }
          }
        }
        if (cmp_ok) {
          cmp_tx.commit();
          recordInsertedBuffersInField(edits);
          res.buffers_inserted += actual_bufs;
          live_area += actual_area;
          res.max_depth = std::max(res.max_depth, cmp_depth);
          ++res.nets_rebuilt;
          if (is_drv_entry) ++res.drv_nets_rebuilt;
          ++res.compact_nets_rebuilt;
          continue;
        }
        for (ieco::NetId cn : created_nets) parasitics.eraseNetRc(cn);
        cmp_tx.rollback();
        parasitics.restoreNetRc(orig_rc);
        timing.markDirtyNet(nid);
        sta_dirty_from_fast_commits = true;
      }
    }

    // On sparse/moderate (<84%) chips, keep critical Tier-1 HFN leaf clusters
    // spatially tight (<=10 sinks, <=110*row_h ~138um) instead of 24-sink / 260um (65-78fF) leaves.
    const bool tight_crit_leaf =
        !dense_pressure_now && std::isfinite(min_sink_late_slack) && min_sink_late_slack < 0.0f;
    const size_t tier1_leaf_fo =
        tight_crit_leaf ? std::min<size_t>(net_leaf_fo, 10u) : net_leaf_fo;
    const int64_t tier1_leaf_hpwl =
        tight_crit_leaf ? std::min<int64_t>(kLeafMaxHpwl, int64_t(110) * row_h) : kLeafMaxHpwl;

    const BufChoice& active_leaf = use_inv_tree ? inv_leaf_choice : leaf_choice;
    const BufChoice& active_trunk = use_inv_tree ? inv_trunk_choice : trunk_choice;
    const double est_leaves =
        std::ceil(static_cast<double>(net_loads.size()) / static_cast<double>(tier1_leaf_fo));
    const double est_area = est_leaves * active_leaf.area_dbu2 +
                            std::ceil(est_leaves / static_cast<double>(kTrunkMaxFanout)) *
                                active_trunk.area_dbu2;
    if (live_area + est_area > net_area_cap) continue;

    uint32_t bal_depth = 0;
    HfnCandidatePlan bal_cand;
    bal_cand.kind = HfnCandidateKind::kBalancedRef;
    bal_cand.plan = buildBalancedRefPlan(nid, driver, net_loads, leaf_choice, trunk_choice,
                                         inv_leaf_choice, inv_trunk_choice, use_inv_tree,
                                         tier1_leaf_fo, kTrunkMaxFanout, tier1_leaf_hpwl,
                                         bal_depth);
    bal_cand.max_depth = bal_depth;
    if (bal_cand.plan.nodes.empty()) continue;

    bool committed_via_verifier = false;
    if (opts.enable_critical_sink_isolation && !palette.empty() && has_constrained_timing) {
      // Flush any accumulated fast-commit RC updates ONCE so `extractHfnProblem` and the
      // transactional verifier see 100% fresh upstream timing (fixes cross-net stale-RC bug!).
      if (sta_dirty_from_fast_commits) {
        timing.updateIncremental();
        sta_dirty_from_fast_commits = false;
      }

      HfnSolverOptions net_sopts = sopts;
      net_sopts.max_area_budget_dbu2 = std::max(0.0, net_area_cap - live_area);
      net_sopts.max_buffers_budget = rem_bufs;
      if (ultra_dense && std::isfinite(min_sink_late_slack) &&
          (!std::isfinite(chip_wns_s) || min_sink_late_slack > chip_wns_s + 6.0f * d_fo4)) {
        net_sopts.allow_area_only_swap = true;
      }

      HfnDriverModel drv_model;
      std::vector<HfnSinkRecord> sinks;
      if (extractHfnProblem(nid, design, timing, net_sopts, drv_model, sinks)) {
        evaluateHfnPlanAnalytical(drv_model, sinks, palette, net_sopts, bal_cand);
        const auto dp_finalists =
            solveHfnBufferTreeAnalytical(nid, drv_model, sinks, palette, net_sopts);

        // Only pay for multi-candidate authoritative STA trials when a DP finalist
        // analytically improves Setup WNS or Area over BalancedRef (0 wasted STA on uniform nets!).
        std::vector<HfnCandidatePlan> finalists;
        finalists.push_back(bal_cand);
        const float prefilter_gain = std::max(8e-12f, 0.15f * d_fo4);
        for (const auto& cand : dp_finalists) {
          const bool wns_better =
              !bal_cand.valid ||
              (std::isfinite(cand.pred_setup_wns_s) && std::isfinite(bal_cand.pred_setup_wns_s) &&
               cand.pred_setup_wns_s >= bal_cand.pred_setup_wns_s + prefilter_gain);
          const bool area_better =
              net_sopts.allow_area_only_swap && bal_cand.valid &&
              cand.pred_area_dbu2 < bal_cand.pred_area_dbu2 * 0.92 &&
              (!std::isfinite(bal_cand.pred_setup_wns_s) ||
               cand.pred_setup_wns_s >= bal_cand.pred_setup_wns_s - 5e-12f);
          if ((wns_better || area_better) && (!net_sopts.check_hold || cand.pred_hold_safe ||
                                              !bal_cand.pred_hold_safe)) {
            finalists.push_back(cand);
          }
        }

        if (finalists.size() > 1u) {
          HfnVerifiedEval win_eval;
          const int widx = verifyAndCommitBestHfnCandidate(
              session, parasitics, nid, sinks, finalists, net_sopts, live_area, net_area_cap,
              rem_bufs, win_eval);
          if (widx >= 0) {
            recordInsertedInstsInField(win_eval.inserted_buffers);
            res.buffers_inserted += win_eval.actual_bufs;
            live_area += win_eval.actual_area_dbu2;
            res.max_depth = std::max(res.max_depth, win_eval.actual_max_depth);
            ++res.nets_rebuilt;
            if (is_drv_entry) ++res.drv_nets_rebuilt;
            const auto& win_cand = finalists[static_cast<size_t>(widx)];
            if (win_cand.kind == HfnCandidateKind::kTimingOpt &&
                (win_cand.direct_sinks > 0u || win_cand.shallow_sinks > 0u)) {
              ++res.nets_isolated;
              res.crit_sinks_direct += win_cand.direct_sinks;
              res.crit_sinks_express +=
                  (win_cand.shallow_sinks >= win_cand.direct_sinks)
                      ? (win_cand.shallow_sinks - win_cand.direct_sinks)
                      : 0u;
            }
            committed_via_verifier = true;
          }
        }
      }
    }
    if (committed_via_verifier) continue;

    // Fast path for unconstrained / uniform-RAT nets: apply BalancedRef inside EcoTransaction,
    // verify actual area + buffer budget, and refresh local RC immediately.
    ieco::EcoTransaction net_tx(design);
    ieco::BufferInsertionOptions bio;
    bio.buffer_name_prefix = "midhfn";
    bio.net_name_prefix = "midhfn_net";
    const auto edits = design.applyBufferTree(bal_cand.plan, bio);
    if (!edits.ok || edits.insertions.empty()) {
      net_tx.rollback();
      continue;
    }
    double actual_area = 0.0;
    uint32_t actual_bufs = 0;
    std::vector<ieco::NetId> created_nets;
    created_nets.reserve(edits.insertions.size());
    for (const auto& ins : edits.insertions) {
      if (ins.buffer != ieco::kInvalidId && design.isInstAlive(ins.buffer)) {
        actual_area += static_cast<double>(design.masterSize(design.instMaster(ins.buffer)).area());
        ++actual_bufs;
      }
      if (ins.output_net != ieco::kInvalidId && design.isNetAlive(ins.output_net)) {
        created_nets.push_back(ins.output_net);
      }
    }
    if (live_area + actual_area > net_area_cap + 1e-6 ||
        (rem_bufs > 0 && actual_bufs > rem_bufs)) {
      net_tx.rollback();
      continue;
    }
    net_tx.commit();
    recordInsertedBuffersInField(edits);
    parasitics.estimateNetPlacementRc(nid, /*apply_spef_scale=*/false);
    timing.markDirtyNet(nid);
    for (ieco::NetId cn : created_nets) {
      parasitics.estimateNetPlacementRc(cn, /*apply_spef_scale=*/false);
      timing.markDirtyNet(cn);
    }
    sta_dirty_from_fast_commits = true;
    res.buffers_inserted += actual_bufs;
    live_area += actual_area;
    res.max_depth = std::max(res.max_depth, bal_depth);
    ++res.nets_rebuilt;
    if (is_drv_entry) ++res.drv_nets_rebuilt;
  }

  res.icg_upsized = icg_upsized;
  if (res.buffers_inserted > 0 || icg_upsized > 0) {
    design.reconnectSupplies();
    if (parasitics.source() != analysis::ParasiticsSrc::kGlobalRouting) {
      parasitics.estimateAllPlacementRc();
    }
    timing.updateIncremental();
  }
  res.util_after = live_area / core_area;
  std::clog << "[iECO-MIDHFN] rebuilt=" << res.nets_rebuilt
            << " drv_nets=" << res.drv_nets_rebuilt
            << " icg_upsized=" << icg_upsized
            << " compact=" << res.compact_nets_rebuilt
            << " bufs=" << res.buffers_inserted << " max_depth=" << res.max_depth
            << " nudged=" << res.anchors_nudged
            << " cong=" << (res.used_live_routing_congestion ? 1 : 0)
            << " ultra_dense=" << (res.ultra_dense_mode ? 1 : 0)
            << " isolated=" << res.nets_isolated
            << "(dir=" << res.crit_sinks_direct << ",exp=" << res.crit_sinks_express << ")"
            << " leaf=" << res.leaf_master << " trunk=" << res.trunk_master;
  if (!res.compact_leaf_master.empty()) {
    std::clog << " cmp_leaf=" << res.compact_leaf_master
              << " cmp_trunk=" << res.compact_trunk_master;
  }
  std::clog << " util=" << (res.util_before * 100.0) << "%->" << (res.util_after * 100.0)
            << "%" << std::endl;
  return res;
}

NonSdcIcgShieldResult runNonSdcIcgSlewShield(ieco::EcoSession& session,
                                             analysis::ParasiticEstimator& parasitics,
                                             double max_utilization, bool respect_dont_use,
                                             bool respect_dont_touch) {
  NonSdcIcgShieldResult res;
  auto& design = session.design();
  auto& timing = session.timing();
  if (!design.isAttached() || !timing.isAttached()) return res;

  const double core_area = analysis::computePlaceableAreaDbu2(design);
  if (core_area <= 0.0) return res;

  double live_area = analysis::computeMovableStdCellAreaDbu2(design);
  res.util_before = live_area / core_area;
  res.util_after = res.util_before;

  // Read-only scan FIRST: find non-clock nets driven by movable clock-gating cells with >=4 loads
  // still violating max_transition (>1.05x) or max_capacitance (>1.05x). Returns in <1ms on
  // designs without overloaded non-SDC ICGs!
  struct ViolIcgNet {
    ieco::NetId nid = ieco::kInvalidId;
    ieco::PinId drv = ieco::kInvalidId;
    ieco::InstId inst = ieco::kInvalidId;
    float net_cap = 0.0f;
    uint32_t slew_vios = 0;
  };
  std::vector<ViolIcgNet> viol_icgs;
  const uint32_t nn = design.numNetSlots();
  for (ieco::NetId nid = 0; nid < nn; ++nid) {
    if (!design.isNetAlive(nid) || design.isClockNet(nid) || timing.isClockNet(nid)) continue;
    if (respect_dont_touch && design.isDontTouchNet(nid)) continue;
    ieco::PinId drv = ieco::kInvalidId;
    std::vector<ieco::PinId> loads;
    if (!collectDriverAndLoads(design, nid, drv, loads) || loads.size() < 4u) continue;
    if (timing.isClockPin(drv) || design.pinIsIoPort(drv)) continue;
    const ieco::InstId di = design.pinInst(drv);
    if (di == ieco::kInvalidId || !design.isInstAlive(di) || design.isInstFixed(di) ||
        design.isInstProtected(di)) {
      continue;
    }
    if (!timing.isMasterClockGating(design.instMaster(di))) continue;
    ++res.icg_nets_scanned;

    const NetDrvState st = measureNetDrv(design, timing, nid);
    const float net_cap = timing.netTotalCap(nid, ieco::CornerMode::kLate);
    const float drv_mc = timing.masterMaxCap(
        design.instMaster(di), std::string(design.pinTermName(drv)));
    const bool slew_bad = (st.slew_vios > 0 && st.worst_slew_ratio > 1.05f);
    const bool cap_bad =
        (st.cap_vios > 0 && st.worst_cap_ratio > 1.05f) ||
        (std::isfinite(net_cap) && std::isfinite(drv_mc) && drv_mc > 0.0f &&
         net_cap > 0.95f * drv_mc);
    if (!slew_bad && !cap_bad) continue;
    res.slew_vios_before += st.slew_vios;
    viol_icgs.push_back({nid, drv, di, net_cap, st.slew_vios});
  }
  if (viol_icgs.empty()) return res;

  const auto scale = analysis::TechDesignScale::calibrate(design, timing);
  const double dbu_per_m = static_cast<double>(std::max(1, design.dbuPerMicron())) * 1e6;
  const double wire_c_per_dbu =
      std::max(0.0, parasitics.effectiveSignalCapFPerM()) / dbu_per_m;
  const auto core = design.coreBox().valid() ? design.coreBox() : design.dieBox();
  const auto clampCore = [&](int32_t x, int32_t y) -> ieco::PointDbu {
    return {std::clamp(x, core.xl, core.xh), std::clamp(y, core.yl, core.yh)};
  };

  // Collect valid core non-inverting buffers (filtering out delay cells via Liberty intrinsic).
  struct ShieldBuf {
    ieco::MasterId master = ieco::kInvalidId;
    std::string name;
    std::string in_term;
    std::string out_term;
    double area_dbu2 = 0.0;
    double in_cap = 0.0;
    double max_cap = 0.0;
    double r_drv = 0.0;
    double intrinsic = 0.0;
  };
  std::vector<ShieldBuf> raw_bufs;
  for (ieco::MasterId mid = 0; mid < design.numMasters(); ++mid) {
    if (!design.isMasterCore(mid)) continue;
    if (respect_dont_use && design.isDontUseMaster(mid)) continue;
    if (!timing.isMasterBuffer(mid)) continue;
    const auto terms = design.masterTermNames(mid);
    if (terms.size() != 2u) continue;
    std::string in_t, out_t;
    for (const auto& t : terms) {
      const float c = timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float mc = timing.masterMaxCap(mid, t);
      if (std::isfinite(mc) && mc > 0.0f && out_t.empty()) out_t = t;
      else if (std::isfinite(c) && c > 0.0f && in_t.empty()) in_t = t;
    }
    if (in_t.empty() || out_t.empty()) continue;
    const auto ar = timing.predictCellArc(mid, in_t, out_t, 0.0f, 20e-12f,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto af = timing.predictCellArc(mid, in_t, out_t, 0.0f, 20e-12f,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    if (!ar.valid || !af.valid) continue;
    const double intr = 0.5 * (static_cast<double>(ar.delay_s) + static_cast<double>(af.delay_s));
    const double r_drv = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
    const double in_cap = std::max(
        timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
        timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
    const double mc = timing.masterMaxCap(mid, out_t);
    if (!std::isfinite(intr) || intr <= 0.0 || !std::isfinite(r_drv) || r_drv <= 0.0) continue;
    const auto sz = design.masterSize(mid);
    raw_bufs.push_back({mid, std::string(design.masterName(mid)), std::move(in_t), std::move(out_t),
                        static_cast<double>(sz.w) * static_cast<double>(sz.h), in_cap,
                        (std::isfinite(mc) && mc > 0.0) ? mc : 0.0, r_drv, intr});
  }
  if (raw_bufs.empty()) return res;
  double min_intr = raw_bufs.front().intrinsic;
  for (const auto& b : raw_bufs) min_intr = std::min(min_intr, b.intrinsic);
  std::vector<ShieldBuf> bufs;
  for (const auto& b : raw_bufs) {
    if (b.intrinsic <= 3.0 * min_intr) bufs.push_back(b);
  }
  if (bufs.empty()) bufs = std::move(raw_bufs);
  std::sort(bufs.begin(), bufs.end(), [](const ShieldBuf& a, const ShieldBuf& b) {
    if (std::abs(a.area_dbu2 - b.area_dbu2) > 1e-6) return a.area_dbu2 < b.area_dbu2;
    return a.r_drv < b.r_drv;
  });
  const double min_buf_area = bufs.front().area_dbu2;

  // Pre-collect clock-gating masters with semantic Liberty equivalence so we can
  // safely downsize shielded ICGs back to light-load equivalents!
  auto sortedMasterTerms = [&](ieco::MasterId mid) -> std::vector<std::string> {
    auto t = design.masterTermNames(mid);
    std::sort(t.begin(), t.end());
    return t;
  };
  std::unordered_map<ieco::MasterId, std::unordered_set<ieco::MasterId>> icg_equiv_cache;
  auto areIcgMastersSemanticallyEquiv = [&](ieco::MasterId orig_mid,
                                            ieco::MasterId cand_mid) -> bool {
    if (orig_mid == cand_mid) return true;
    auto it = icg_equiv_cache.find(orig_mid);
    if (it == icg_equiv_cache.end()) {
      std::unordered_set<ieco::MasterId> eq_set;
      for (ieco::MasterId eq : timing.equivMasters(orig_mid)) {
        eq_set.insert(eq);
      }
      it = icg_equiv_cache.emplace(orig_mid, std::move(eq_set)).first;
    }
    if (!it->second.empty()) {
      return it->second.count(cand_mid) > 0;
    }
    if (timing.activeBackend() == ieco::TimingBackendKind::kOpenSta) {
      return false;
    }
    if (timing.masterLibraryName(orig_mid) != timing.masterLibraryName(cand_mid)) return false;
    auto arcSig = [&](ieco::MasterId mid) {
      std::vector<std::tuple<std::string, std::string, int>> sig;
      for (const auto& a : timing.masterNldmArcs(mid, ieco::CornerMode::kLate)) {
        sig.emplace_back(a.in_term, a.out_term, a.sense);
      }
      std::sort(sig.begin(), sig.end());
      sig.erase(std::unique(sig.begin(), sig.end()), sig.end());
      return sig;
    };
    const auto s0 = arcSig(orig_mid);
    if (s0.empty()) return false;
    return s0 == arcSig(cand_mid);
  };
  struct SmallIcgInfo {
    ieco::MasterId mid = ieco::kInvalidId;
    int32_t h = 0;
    double area = 0.0;
    std::vector<std::string> terms;
  };
  std::vector<SmallIcgInfo> icg_masters;
  for (ieco::MasterId cm = 0; cm < design.numMasters(); ++cm) {
    if (!design.isMasterCore(cm)) continue;
    if (respect_dont_use && design.isDontUseMaster(cm)) continue;
    if (!timing.isMasterClockGating(cm)) continue;
    const auto sz = design.masterSize(cm);
    icg_masters.push_back({cm, sz.h, static_cast<double>(sz.w) * static_cast<double>(sz.h),
                           sortedMasterTerms(cm)});
  }
  std::sort(icg_masters.begin(), icg_masters.end(),
            [](const SmallIcgInfo& a, const SmallIcgInfo& b) { return a.area < b.area; });

  auto pickMinAreaSlewBuf = [&](ieco::NetId nid, float net_cap) -> const ShieldBuf* {
    float min_slew_lim = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.netPins(nid)) {
      if (!design.isPinAlive(p)) continue;
      const float lim = timing.pinMaxSlewLimit(p);
      if (std::isfinite(lim) && lim > 0.0f) min_slew_lim = std::min(min_slew_lim, lim);
    }
    if (!std::isfinite(min_slew_lim) || min_slew_lim <= 0.0f) {
      min_slew_lim = std::max(120e-12f, scale.slew_typ * 3.0f);
    }
    // Target 85% of max_transition (15% post-route margin) at minimum silicon area!
    const float target_slew = min_slew_lim * 0.85f;
    const float test_load = std::max(net_cap * 1.08f, 1e-15f);
    const float in_slew_est = std::clamp(min_slew_lim * 0.28f, 15e-12f, 80e-12f);
    const double want_cap = std::max<double>(static_cast<double>(net_cap) * 1.25, 1e-15);
    const double max_a = min_buf_area * 4.5;

    const ShieldBuf* best_fb = nullptr;
    float best_fb_slew = std::numeric_limits<float>::infinity();
    for (const auto& b : bufs) {
      if (b.area_dbu2 > max_a) continue;
      const auto ar = timing.predictCellArc(b.master, b.in_term, b.out_term, test_load, in_slew_est,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto af = timing.predictCellArc(b.master, b.in_term, b.out_term, test_load, in_slew_est,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (!ar.valid || !af.valid) continue;
      const float pred_slew = std::max(ar.slew_s, af.slew_s);
      if (b.max_cap >= want_cap && pred_slew <= target_slew) return &b;
      if (pred_slew < best_fb_slew) {
        best_fb_slew = pred_slew;
        best_fb = &b;
      }
    }
    return best_fb;
  };

  // Pre-select shield buffers while TimingView is completely clean (zero mutations in scan!).
  struct PlannedShield {
    ViolIcgNet v;
    const ShieldBuf* buf = nullptr;
  };
  std::vector<PlannedShield> planned;
  planned.reserve(viol_icgs.size());
  double est_needed_area_dbu2 = 0.0;
  for (const auto& v : viol_icgs) {
    if (!std::isfinite(v.net_cap) || v.net_cap <= 0.0f) continue;
    const ShieldBuf* b = pickMinAreaSlewBuf(v.nid, v.net_cap);
    if (b) {
      planned.push_back({v, b});
      est_needed_area_dbu2 += b->area_dbu2;
    }
  }
  if (planned.empty()) return res;

  // Strictly honor the caller's pre-CTS utilization ceiling without inflating above
  // `max_utilization` (rely on self-funding overdrive reclaim + ICG downsizing below).
  const double max_area_dbu2 = std::clamp(max_utilization, 0.0, 0.99) * core_area;

  // Self-funding non-critical overdrive area reclaim with rollback guard.
  // Track applied donor downsizes so if zero shields commit we revert them cleanly.
  struct AppliedReclaim {
    ieco::InstId inst = ieco::kInvalidId;
    ieco::MasterId orig_mid = ieco::kInvalidId;
    double saved_area = 0.0;
  };
  std::vector<AppliedReclaim> applied_reclaims;
  if (live_area + est_needed_area_dbu2 > max_area_dbu2) {
    const double area_deficit = (live_area + est_needed_area_dbu2) - max_area_dbu2;
    CellCandidates cands;
    cands.build(design, timing, respect_dont_use);
    const float safe_slk_floor = static_cast<float>(std::max(100e-12, 5.0 * double(scale.d_fo4)));
    struct ReclaimOp {
      ieco::InstId inst = ieco::kInvalidId;
      ieco::MasterId down_mid = ieco::kInvalidId;
      double saved_area = 0.0;
    };
    std::vector<ReclaimOp> reclaim_ops;
    for (ieco::InstId inst = 0; inst < design.numInstSlots(); ++inst) {
      if (!design.isInstAlive(inst) || design.isInstFixed(inst) || design.isInstProtected(inst)) {
        continue;
      }
      const ieco::MasterId mid = design.instMaster(inst);
      if (mid == ieco::kInvalidId || !design.isMasterCore(mid)) continue;
      if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid)) continue;
      const auto* ci = cands.info(mid);
      if (!ci || ci->output_term.empty()) continue;
      ieco::PinId out_p = ieco::kInvalidId;
      for (ieco::PinId p : design.instPins(inst)) {
        if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
          out_p = p;
          break;
        }
      }
      if (out_p == ieco::kInvalidId) continue;
      const ieco::NetId onet = design.pinNet(out_p);
      if (onet == ieco::kInvalidId || !design.isNetAlive(onet) || design.isClockNet(onet) ||
          (respect_dont_touch && design.isDontTouchNet(onet))) {
        continue;
      }
      const float slk = timing.pinWorstSlack(out_p, ieco::CornerMode::kLate);
      if (std::isfinite(slk) && slk < safe_slk_floor) continue;
      const float ncap = timing.netTotalCap(onet, ieco::CornerMode::kLate);
      if (!std::isfinite(ncap) || ncap <= 0.0f) continue;
      const float slew_lim = timing.pinMaxSlewLimit(out_p);
      const float cur_slew = std::max(
          timing.pinSlew(out_p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
          timing.pinSlew(out_p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(slew_lim) && slew_lim > 0.0f && std::isfinite(cur_slew) &&
          cur_slew > slew_lim * 0.72f) {
        continue;
      }
      const auto downs = cands.downsizeCandidates(mid, /*zero_disp=*/false, /*max=*/6);
      ieco::MasterId best_d = ieco::kInvalidId;
      double best_save = 0.0;
      for (ieco::MasterId dmid : downs) {
        const auto* dci = cands.info(dmid);
        if (!dci || dci->area_dbu2 >= ci->area_dbu2 - 1e-6) continue;
        const float dmc = timing.masterMaxCap(dmid, ci->output_term);
        if (!std::isfinite(dmc) || dmc <= 0.0f || ncap > dmc * 0.72f) continue;
        if (std::isfinite(slk) && std::isfinite(dci->drive_res_ohm) &&
            std::isfinite(ci->drive_res_ohm)) {
          const float d_est = std::max(0.0f, dci->drive_res_ohm - ci->drive_res_ohm) * ncap * 1.5f;
          if (d_est > slk * 0.35f) continue;
        }
        const double save = ci->area_dbu2 - dci->area_dbu2;
        if (save > best_save) {
          best_save = save;
          best_d = dmid;
        }
      }
      if (best_d != ieco::kInvalidId && best_save > 0.0) {
        reclaim_ops.push_back({inst, best_d, best_save});
      }
    }
    std::sort(reclaim_ops.begin(), reclaim_ops.end(),
              [](const ReclaimOp& a, const ReclaimOp& b) { return a.saved_area > b.saved_area; });
    double reclaimed = 0.0;
    uint32_t reclaim_cnt = 0;
    for (const auto& op : reclaim_ops) {
      if (reclaimed >= area_deficit * 1.10) break;
      if (!design.isInstAlive(op.inst)) continue;
      const ieco::MasterId prev_mid = design.instMaster(op.inst);
      if (design.replaceMaster(op.inst, op.down_mid)) {
        live_area -= op.saved_area;
        reclaimed += op.saved_area;
        ++reclaim_cnt;
        applied_reclaims.push_back({op.inst, prev_mid, op.saved_area});
        for (ieco::PinId ip : design.instPins(op.inst)) {
          if (design.isPinAlive(ip)) timing.markDirtyNet(design.pinNet(ip));
        }
      }
    }
    if (reclaim_cnt > 0) {
      timing.updateIncremental();
    }
  }
  std::vector<ieco::NetId> check_nets;
  check_nets.reserve(planned.size() * 2u);

  for (const auto& pl : planned) {
    if (!design.isNetAlive(pl.v.nid) || !design.isInstAlive(pl.v.inst)) continue;
    ieco::PinId cur_drv = ieco::kInvalidId;
    std::vector<ieco::PinId> cur_loads;
    if (!collectDriverAndLoads(design, pl.v.nid, cur_drv, cur_loads) || cur_loads.empty()) continue;

    int64_t sx = 0, sy = 0;
    for (ieco::PinId lp : cur_loads) {
      const auto p = design.pinLocation(lp);
      sx += p.x;
      sy += p.y;
    }
    const ieco::PointDbu centroid =
        clampCore(static_cast<int32_t>(sx / static_cast<int64_t>(cur_loads.size())),
                  static_cast<int32_t>(sy / static_cast<int64_t>(cur_loads.size())));

    // Pure-Liberty ICG shielding + ECK branch slew protection:
    // Keep the shield buffer adjacent to the ICG output pin (<= 6 rows toward load centroid) so
    // the ICG->shield-buffer wire is short and ECK never violates max_transition, and verify
    // joint NLDM ECK output slew (with 20% post-route margin) before downsizing the ICG!
    const ieco::MasterId cur_mid = design.instMaster(pl.v.inst);
    const auto cur_sz = design.masterSize(cur_mid);
    const double cur_icg_a = static_cast<double>(cur_sz.w) * static_cast<double>(cur_sz.h);
    const auto cur_terms = sortedMasterTerms(cur_mid);
    const std::string out_term(design.pinTermName(cur_drv));
    const auto dloc = design.pinLocation(cur_drv);
    const int32_t max_icg_shift = std::max<int32_t>(1, 6 * scale.row_h_dbu);
    const ieco::PointDbu shield_loc = clampCore(
        dloc.x + std::clamp(static_cast<int32_t>((centroid.x - dloc.x) / 4), -max_icg_shift,
                            max_icg_shift),
        dloc.y + std::clamp(static_cast<int32_t>((centroid.y - dloc.y) / 4), -max_icg_shift,
                            max_icg_shift));
    const double icg_to_buf_dbu = std::abs(static_cast<double>(shield_loc.x - dloc.x)) +
                                  std::abs(static_cast<double>(shield_loc.y - dloc.y));
    const double est_icg_load = icg_to_buf_dbu * wire_c_per_dbu + pl.buf->in_cap;

    float eck_slew_lim = timing.pinMaxSlewLimit(cur_drv);
    if (!std::isfinite(eck_slew_lim) || eck_slew_lim <= 0.0f) {
      for (ieco::PinId lp : cur_loads) {
        const float l = timing.pinMaxSlewLimit(lp);
        if (std::isfinite(l) && l > 0.0f) {
          eck_slew_lim = std::isfinite(eck_slew_lim) ? std::min(eck_slew_lim, l) : l;
        }
      }
    }
    if (!std::isfinite(eck_slew_lim) || eck_slew_lim <= 0.0f) {
      eck_slew_lim = std::max(120e-12f, scale.slew_typ * 3.0f);
    }
    const float eck_slew_target = eck_slew_lim * 0.80f;

    // Collect actual input pin names + slews of the ICG instance (zero pin-name hardcoding!).
    std::vector<std::pair<std::string, float>> icg_in_slews;
    for (ieco::PinId ip : design.instPins(pl.v.inst)) {
      if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
      const float sr = timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float sf = timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      float islew = std::max(std::isfinite(sr) ? sr : 0.0f, std::isfinite(sf) ? sf : 0.0f);
      if (islew <= 0.0f || islew > 2e-9f) islew = std::clamp(eck_slew_lim * 0.28f, 15e-12f, 80e-12f);
      icg_in_slews.emplace_back(std::string(design.pinTermName(ip)), islew);
    }

    ieco::MasterId down_mid = ieco::kInvalidId;
    double down_saving = 0.0;
    const float eck_test_load = static_cast<float>(std::max(1e-15, est_icg_load * 1.25));
    for (const auto& cm : icg_masters) {
      if (cm.area >= cur_icg_a - 1e-6) break;  // sorted by ascending area
      if (cm.h != cur_sz.h || cm.terms != cur_terms) continue;
      if (!areIcgMastersSemanticallyEquiv(cur_mid, cm.mid)) continue;
      const float cmc = timing.masterMaxCap(cm.mid, out_term);
      if (!std::isfinite(cmc) || cmc <= 0.0f || est_icg_load > static_cast<double>(cmc) * 0.72) {
        continue;
      }
      bool eck_slew_ok = true;
      bool any_valid_arc = false;
      for (const auto& [in_name, islew] : icg_in_slews) {
        const auto ar = timing.predictCellArc(cm.mid, in_name, out_term, eck_test_load, islew,
                                              ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const auto af = timing.predictCellArc(cm.mid, in_name, out_term, eck_test_load, islew,
                                              ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        if (ar.valid || af.valid) {
          any_valid_arc = true;
          const float ps = std::max(ar.valid ? ar.slew_s : 0.0f, af.valid ? af.slew_s : 0.0f);
          if (ps > eck_slew_target) {
            eck_slew_ok = false;
            break;
          }
        }
      }
      if (!any_valid_arc || !eck_slew_ok) continue;
      down_mid = cm.mid;
      down_saving = cur_icg_a - cm.area;
      break;
    }

    const double net_delta = pl.buf->area_dbu2 - down_saving;
    // Allow strictly area-neutral / area-reducing (self-funded by ICG downsize) shields
    // even at or above ceiling, while strictly blocking area-expanding shields past ceiling.
    if (net_delta > 0.0 && live_area + net_delta > max_area_dbu2 + 1e-6) continue;

    ieco::EcoTransaction sh_tx(design);
    bool downsized = false;
    if (down_mid != ieco::kInvalidId) {
      downsized = design.replaceMaster(pl.v.inst, down_mid);
    }
    // Re-verify area ceiling with the actual downsize outcome: if replaceMaster
    // failed, do not credit `down_saving` toward the utilization budget.
    const double actual_net_delta = pl.buf->area_dbu2 - (downsized ? down_saving : 0.0);
    if (actual_net_delta > 0.0 && live_area + actual_net_delta > max_area_dbu2 + 1e-6) {
      sh_tx.rollback();
      continue;
    }
    ieco::BufferTreePlan plan;
    plan.net = pl.v.nid;
    ieco::BufferTreeNode bn;
    bn.master = pl.buf->master;
    bn.location = shield_loc;
    bn.loads = cur_loads;
    plan.nodes.push_back(std::move(bn));
    ieco::BufferInsertionOptions bio;
    bio.buffer_name_prefix = "icg_shield";
    bio.net_name_prefix = "icg_shield_net";
    const auto edits = design.applyBufferTree(plan, bio);
    if (!edits.ok || edits.insertions.empty()) {
      sh_tx.rollback();
      continue;
    }
    sh_tx.commit();
    if (res.shield_master.empty()) res.shield_master = pl.buf->name;
    if (downsized) {
      live_area -= down_saving;
      ++res.icg_downsized;
      for (ieco::PinId ip : design.instPins(pl.v.inst)) {
        if (design.isPinAlive(ip)) timing.markDirtyNet(design.pinNet(ip));
      }
    }
    check_nets.push_back(pl.v.nid);
    for (const auto& ins : edits.insertions) {
      if (ins.buffer != ieco::kInvalidId && design.isInstAlive(ins.buffer)) {
        live_area += static_cast<double>(design.masterSize(design.instMaster(ins.buffer)).area());
      }
      if (ins.output_net != ieco::kInvalidId && design.isNetAlive(ins.output_net)) {
        parasitics.estimateNetPlacementRc(ins.output_net, /*apply_spef_scale=*/false);
        timing.markDirtyNet(ins.output_net);
        check_nets.push_back(ins.output_net);
      }
    }
    parasitics.estimateNetPlacementRc(pl.v.nid, /*apply_spef_scale=*/false);
    timing.markDirtyNet(pl.v.nid);
    ++res.icg_shielded;
  }

  if (res.icg_shielded > 0) {
    design.reconnectSupplies();
    if (parasitics.source() != analysis::ParasiticsSrc::kGlobalRouting) {
      parasitics.estimateAllPlacementRc();
    }
    timing.updateIncremental();
    for (ieco::NetId cn : check_nets) {
      if (design.isNetAlive(cn)) res.slew_vios_after += measureNetDrv(design, timing, cn).slew_vios;
    }
  } else if (!applied_reclaims.empty()) {
    // Zero shields committed: atomically revert speculative donor downsizes.
    for (auto it = applied_reclaims.rbegin(); it != applied_reclaims.rend(); ++it) {
      if (design.isInstAlive(it->inst) && design.replaceMaster(it->inst, it->orig_mid)) {
        live_area += it->saved_area;
        for (ieco::PinId ip : design.instPins(it->inst)) {
          if (design.isPinAlive(ip)) timing.markDirtyNet(design.pinNet(ip));
        }
      }
    }
    timing.updateIncremental();
  }
  res.util_after = live_area / core_area;
  return res;
}

}  // namespace ecc_placeopt::opt
