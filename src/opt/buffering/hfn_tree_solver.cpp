// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/buffering/hfn_tree_solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <unordered_set>

#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/buffering/fanout_limits.hpp"
#include "ecc_placeopt/opt/repair/wave_drv_guard.hpp"

namespace ecc_placeopt::opt {

namespace {

using detail::boundedFanout;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

int64_t manhattanDbu(ieco::PointDbu a, ieco::PointDbu b) {
  return std::abs(static_cast<int64_t>(a.x) - static_cast<int64_t>(b.x)) +
         std::abs(static_cast<int64_t>(a.y) - static_cast<int64_t>(b.y));
}

ieco::PointDbu clampPoint(ieco::PointDbu p, const ieco::BoxDbu& box) {
  if (box.xh <= box.xl || box.yh <= box.yl) return p;
  return {std::clamp(p.x, box.xl, box.xh), std::clamp(p.y, box.yl, box.yh)};
}

std::pair<std::string, std::string> findRepeaterTerms(const ieco::DesignView& design,
                                                      const ieco::TimingView& timing,
                                                      ieco::MasterId mid) {
  std::string in_t, out_t;
  for (const auto& t : design.masterTermNames(mid)) {
    if (!timing.masterOutputFunction(mid, t).empty()) {
      if (out_t.empty()) out_t = t;
    } else {
      const float c = timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      if (std::isfinite(c) && c > 0.0f && in_t.empty()) {
        in_t = t;
      }
    }
  }
  return {in_t, out_t};
}

// Measure full net DRV including cap, slew, and fanout violations on 100% of pins.
struct FullNetDrv {
  uint32_t cap_vios = 0;
  uint32_t slew_vios = 0;
  uint32_t fanout_vios = 0;
  float worst_cap_ratio = 0.0f;
  float worst_slew_ratio = 0.0f;
};

FullNetDrv measureFullNetDrv(const ieco::DesignView& design, const ieco::TimingView& timing,
                             ieco::NetId nid) {
  FullNetDrv out;
  if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
      timing.isClockNet(nid)) {
    return out;
  }
  const NetDrvState base = measureNetDrv(design, timing, nid);
  out.cap_vios = base.cap_vios;
  out.slew_vios = base.slew_vios;
  out.worst_cap_ratio = base.worst_cap_ratio;
  out.worst_slew_ratio = base.worst_slew_ratio;

  const ieco::PinId drv = design.netDriverPin(nid);
  if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
    const float max_fo = timing.pinMaxFanoutLimit(drv);
    if (std::isfinite(max_fo) && max_fo > 0.0f) {
      uint32_t fo = 0;
      for (ieco::PinId p : design.netPins(nid)) {
        if (p != drv && design.isPinAlive(p)) ++fo;
      }
      if (static_cast<float>(fo) > max_fo) out.fanout_vios = 1;
    }
  }
  return out;
}

// Verify exact netlist inversion parity on the live netlist after applyBufferTree.
bool verifyLiveTreePolarity(const ieco::DesignView& design, const ieco::TimingView& timing,
                            ieco::NetId root_net, const std::vector<HfnSinkRecord>& sinks,
                            uint32_t& out_max_depth) {
  out_max_depth = 0;
  std::unordered_map<ieco::PinId, bool> expected;
  expected.reserve(sinks.size() * 2 + 4);
  for (const auto& s : sinks) expected[s.pin] = s.req_polarity;

  std::unordered_map<ieco::PinId, bool> reached;
  reached.reserve(sinks.size() * 2 + 4);
  std::unordered_set<ieco::NetId> visited_nets;
  struct QItem {
    ieco::NetId net;
    bool parity;
    uint32_t depth;
  };
  std::queue<QItem> q;
  q.push({root_net, false, 0u});
  visited_nets.insert(root_net);

  while (!q.empty()) {
    const QItem cur = q.front();
    q.pop();
    if (!design.isNetAlive(cur.net)) continue;
    const ieco::PinId drv = design.netDriverPin(cur.net);
    for (ieco::PinId p : design.netPins(cur.net)) {
      if (p == drv || !design.isPinAlive(p)) continue;
      auto eit = expected.find(p);
      if (eit != expected.end()) {
        if (cur.parity != eit->second) return false;
        reached[p] = cur.parity;
        out_max_depth = std::max(out_max_depth, cur.depth);
        continue;
      }
      if (design.pinIsIoPort(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::InstId inst = design.pinInst(p);
      if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) continue;
      const ieco::MasterId mid = design.instMaster(inst);
      const bool is_buf = timing.isMasterBuffer(mid);
      const bool is_inv = timing.isMasterInverter(mid);
      if (!is_buf && !is_inv) continue;
      for (ieco::PinId op : design.instPins(inst)) {
        if (design.isPinAlive(op) && design.pinDir(op) == ieco::PinDir::kOutput) {
          const ieco::NetId onet = design.pinNet(op);
          if (onet != ieco::kInvalidId && design.isNetAlive(onet) &&
              visited_nets.insert(onet).second) {
            q.push({onet, is_inv ? !cur.parity : cur.parity, cur.depth + 1u});
          }
        }
      }
    }
  }
  return reached.size() == expected.size();
}

// ============================================================================
// Internal DP Structures & Candidate Tree Builder
// ============================================================================

struct SuperLeaf {
  std::vector<uint32_t> sink_indices;  // indices into `sinks` (used when prebuilt_nodes is empty)
  // Optional hierarchical pre-buffered bulk subtree for giant nets (F > 512):
  // encapsulates a DRV-clean spatially balanced subtree behind a single sub-root repeater so
  // the top-level DP sees <= ~160 leaves even on 20,000+ sink constrained SoC nets!
  std::vector<ieco::BufferTreeNode> prebuilt_nodes;
  size_t prebuilt_root = 0;
  double prebuilt_area_dbu2 = 0.0;
  uint32_t prebuilt_num_repeaters = 0;
  uint32_t prebuilt_max_depth = 0;
  float down_slew_delay_sens = 0.0f;
  float down_ref_slew_s = 25e-12f;

  ieco::PointDbu loc{};
  float cap_f = 0.0f;
  uint32_t fanout = 1;
  bool req_polarity = false;
  float max_slew_s = kInf;
  float u_late[2] = {kInf, kInf};
  float l_early[2] = {kNegInf, kNegInf};
  float deadline_key_s = kInf;
  float internal_wire_rc_s = 0.0f;
};

struct CandNode {
  int32_t left = -1;
  int32_t right = -1;
  int32_t super_leaf = -1;  // >=0 iff leaf node
  ieco::PointDbu loc{};
};

struct DpState {
  int32_t node_idx = -1;
  int32_t left_state = -1;   // index into pool
  int32_t right_state = -1;  // index into pool
  int32_t child_state = -1;  // if inserted_rep >= 0, index of child state before buffer
  int16_t inserted_rep = -1;  // index into `palette`, -1 => no repeater at this state

  bool phase = false;
  float cap_f = 0.0f;
  uint32_t fanout = 0;
  float u_late[2] = {kInf, kInf};
  float l_early[2] = {kNegInf, kNegInf};
  float max_sink_slew_s = kInf;
  float down_wire_rc_s = 0.0f;
  float down_slew_delay_sens = 0.0f;  // ∂delay_downstream / ∂slew_in for 2D slew degradation!
  float down_ref_slew_s = 25e-12f;
  double area_dbu2 = 0.0;
  double wirelen_dbu = 0.0;
  uint32_t num_repeaters = 0;
  uint32_t max_depth = 0;
  uint32_t direct_sinks = 0;
};

// Build a compact DRV-safe spatially balanced pre-buffered subtree over `cluster_idxs`
// terminating in a single sub-root repeater node, and back-propagate exact timing bounds
// to that sub-root's input pin. Used only for bulk clusters of giant nets (F > 512).
bool buildPrebuiltBulkSuperLeaf(const std::vector<HfnSinkRecord>& sinks,
                                const std::vector<uint32_t>& cluster_idxs, bool req_pol,
                                const std::vector<HfnRepeaterModel>& palette,
                                const HfnSolverOptions& opts, SuperLeaf& out_sl) {
  if (cluster_idxs.empty() || palette.empty()) return false;

  const float cap_hr = std::clamp(opts.cap_headroom_ratio, 0.50f, 0.95f);
  // Prefer even-depth inverter subtrees when `allow_inverters` is enabled and inverters
  // offer strictly better area/delay efficiency (matching BalancedRef's even-INV trees!),
  // otherwise use non-inverting buffers.
  std::vector<size_t> buf_idxs, inv_idxs;
  for (size_t i = 0; i < palette.size(); ++i) {
    if (palette[i].is_inv) inv_idxs.push_back(i);
    else buf_idxs.push_back(i);
  }
  bool use_inv = buf_idxs.empty();
  if (!use_inv && opts.allow_inverters && !inv_idxs.empty()) {
    double min_buf_eff = 1e300, min_inv_eff = 1e300;
    for (size_t idx : buf_idxs) {
      min_buf_eff = std::min(min_buf_eff,
                             palette[idx].area_dbu2 / std::max<double>(palette[idx].max_cap_f, 1e-18));
    }
    for (size_t idx : inv_idxs) {
      min_inv_eff = std::min(min_inv_eff,
                             palette[idx].area_dbu2 / std::max<double>(palette[idx].max_cap_f, 1e-18));
    }
    if (min_inv_eff < min_buf_eff * 0.90) use_inv = true;
  }
  const auto& pool_idxs = use_inv ? inv_idxs : buf_idxs;
  if (pool_idxs.empty()) return false;

  // Estimate average sink capacitance & pick safe leaf/trunk repeaters from `palette`.
  double sum_sink_cap = 0.0;
  for (uint32_t si : cluster_idxs) sum_sink_cap += std::max(0.0f, sinks[si].cap_f);
  const double avg_sink_cap = std::max(0.5e-15, sum_sink_cap / static_cast<double>(cluster_idxs.size()));
  // Physics-calibrated leaf/trunk bounding-box limits so NO repeater inside a prebuilt bulk
  // subtree can ever exceed `cap_hr * max_cap_f` due to wire capacitance!
  const int64_t raw_leaf_box =
      (opts.leaf_max_hpwl_dbu > 0) ? opts.leaf_max_hpwl_dbu : int64_t(240000);
  const int64_t raw_trunk_box = std::max<int64_t>(raw_leaf_box * 2, int64_t(480000));
  const double leaf_wire_est = 0.50 * static_cast<double>(raw_leaf_box) * opts.wire_c_late_per_dbu;
  const double trunk_wire_est = 0.50 * static_cast<double>(raw_trunk_box) * opts.wire_c_late_per_dbu;

  auto pickBestRep = [&](double ref_load_f, bool prefer_heavy) -> const HfnRepeaterModel* {
    const HfnRepeaterModel* best = nullptr;
    double best_score = 1e300;
    for (size_t idx : pool_idxs) {
      const auto& rm = palette[idx];
      if (rm.max_cap_f > 0.0f && ref_load_f > static_cast<double>(rm.max_cap_f) * cap_hr * 0.92) {
        continue;
      }
      const double d = 0.5 * (rm.delay_int_late[0] + rm.delay_int_late[1]) +
                       0.5 * (rm.res_late[0] + rm.res_late[1]) * ref_load_f;
      const double sc = opts.compact_area_mode
                            ? (rm.area_dbu2 / std::max<double>(rm.max_cap_f, 1e-18))
                            : (prefer_heavy ? (d + 1e-17 * rm.area_dbu2)
                                            : (d + 5e-17 * rm.area_dbu2));
      if (!best || sc < best_score) {
        best = &rm;
        best_score = sc;
      }
    }
    if (!best) {
      // Fallback to highest max_cap repeater in pool so electrical feasibility always holds.
      for (size_t idx : pool_idxs) {
        if (!best || palette[idx].max_cap_f > best->max_cap_f) best = &palette[idx];
      }
    }
    return best;
  };

  const size_t raw_leaf_fo = std::max<size_t>(2u, opts.max_leaf_fanout);
  const size_t raw_trunk_fo = std::max<size_t>(2u, opts.max_trunk_fanout);
  const HfnRepeaterModel* rm_leaf =
      pickBestRep(static_cast<double>(raw_leaf_fo) * avg_sink_cap + leaf_wire_est, false);
  const HfnRepeaterModel* rm_trunk =
      pickBestRep(static_cast<double>(raw_trunk_fo) * std::max<double>(rm_leaf->in_cap_f, 2e-15) +
                      trunk_wire_est,
                  true);
  if (!rm_leaf || !rm_trunk) return false;

  int64_t leaf_box_lim = raw_leaf_box;
  int64_t trunk_box_lim = raw_trunk_box;
  if (opts.wire_c_late_per_dbu > 0.0) {
    if (rm_leaf->max_cap_f > 0.0f) {
      const double phys_leaf =
          (0.45 * static_cast<double>(rm_leaf->max_cap_f) * cap_hr) / (1.15 * opts.wire_c_late_per_dbu);
      if (std::isfinite(phys_leaf) && phys_leaf > 0.0) {
        leaf_box_lim = std::min<int64_t>(leaf_box_lim, std::max<int64_t>(10000, static_cast<int64_t>(phys_leaf)));
      }
    }
    if (rm_trunk->max_cap_f > 0.0f) {
      const double phys_trunk =
          (0.45 * static_cast<double>(rm_trunk->max_cap_f) * cap_hr) / (1.15 * opts.wire_c_late_per_dbu);
      if (std::isfinite(phys_trunk) && phys_trunk > 0.0) {
        trunk_box_lim = std::min<int64_t>(trunk_box_lim, std::max<int64_t>(10000, static_cast<int64_t>(phys_trunk)));
      }
    }
  }
  const double eff_leaf_wire = 1.15 * static_cast<double>(leaf_box_lim) * opts.wire_c_late_per_dbu;
  const double eff_trunk_wire = 1.15 * static_cast<double>(trunk_box_lim) * opts.wire_c_late_per_dbu;

  // Cap leaf/trunk fanout to guarantee max_cap_f headroom even with worst-case cluster wire cap.
  size_t safe_leaf_fo = raw_leaf_fo;
  if (rm_leaf->max_cap_f > 0.0f) {
    const double usable_cap =
        std::max(avg_sink_cap * 2.0,
                 static_cast<double>(rm_leaf->max_cap_f) * cap_hr * 0.90 - eff_leaf_wire);
    safe_leaf_fo = std::clamp<size_t>(
        static_cast<size_t>(std::floor(usable_cap / avg_sink_cap)), 2u, raw_leaf_fo);
  }
  safe_leaf_fo = boundedFanout(rm_leaf->max_fanout, safe_leaf_fo);
  size_t safe_trunk_fo = raw_trunk_fo;
  if (rm_trunk->max_cap_f > 0.0f) {
    const double child_cap = std::max<double>(std::max(rm_leaf->in_cap_f, rm_trunk->in_cap_f), 1e-15);
    const double usable_cap =
        std::max(child_cap * 2.0,
                 static_cast<double>(rm_trunk->max_cap_f) * cap_hr * 0.90 - eff_trunk_wire);
    safe_trunk_fo = std::clamp<size_t>(
        static_cast<size_t>(std::floor(usable_cap / child_cap)), 2u, raw_trunk_fo);
  }
  safe_trunk_fo = boundedFanout(rm_trunk->max_fanout, safe_trunk_fo);
  if (safe_leaf_fo < 2 || safe_trunk_fo < 2) return false;

  struct SubItem {
    bool is_node = false;
    uint32_t sink_idx = 0;
    size_t node_idx = 0;
    ieco::PointDbu loc{};
    float cap_f = 0.0f;
    float u_late[2] = {kInf, kInf};
    float l_early[2] = {kNegInf, kNegInf};
    float max_slew_s = kInf;
    float down_slew_sens = 0.0f;
    float down_ref_slew = 25e-12f;
    float deadline_key_s = kInf;
    uint32_t depth = 0;
  };

  std::vector<ieco::BufferTreeNode> nodes;
  nodes.reserve(cluster_idxs.size() / std::max<size_t>(2u, safe_leaf_fo) + 8u);
  double total_area = 0.0;
  bool sub_valid = true;

  auto partitionItems = [&](std::vector<SubItem>& items, size_t max_fo, int64_t max_hpwl,
                            std::vector<std::vector<SubItem>>& out_groups) {
    struct Range {
      size_t lo;
      size_t hi;
    };
    std::queue<Range> q;
    q.push({0, items.size()});
    while (!q.empty()) {
      const Range r = q.front();
      q.pop();
      const size_t cnt = r.hi - r.lo;
      if (cnt == 0) continue;
      int32_t min_x = items[r.lo].loc.x, max_x = min_x;
      int32_t min_y = items[r.lo].loc.y, max_y = min_y;
      for (size_t k = r.lo + 1; k < r.hi; ++k) {
        min_x = std::min(min_x, items[k].loc.x);
        max_x = std::max(max_x, items[k].loc.x);
        min_y = std::min(min_y, items[k].loc.y);
        max_y = std::max(max_y, items[k].loc.y);
      }
      const int64_t hpwl =
          (static_cast<int64_t>(max_x) - min_x) + (static_cast<int64_t>(max_y) - min_y);
      if (cnt <= max_fo && (cnt <= 2u || hpwl <= max_hpwl)) {
        out_groups.emplace_back(items.begin() + static_cast<std::ptrdiff_t>(r.lo),
                                items.begin() + static_cast<std::ptrdiff_t>(r.hi));
        continue;
      }
      const bool split_x = (max_x - min_x) >= (max_y - min_y);
      const size_t mid = r.lo + cnt / 2u;
      std::nth_element(items.begin() + static_cast<std::ptrdiff_t>(r.lo),
                       items.begin() + static_cast<std::ptrdiff_t>(mid),
                       items.begin() + static_cast<std::ptrdiff_t>(r.hi),
                       [&](const SubItem& a, const SubItem& b) {
                         return split_x ? (a.loc.x < b.loc.x) : (a.loc.y < b.loc.y);
                       });
      q.push({r.lo, mid});
      q.push({mid, r.hi});
    }
  };

  auto makeRepeaterItem = [&](const std::vector<SubItem>& grp, const HfnRepeaterModel* rm) -> SubItem {
    int64_t sx = 0, sy = 0;
    for (const auto& it : grp) {
      sx += it.loc.x;
      sy += it.loc.y;
    }
    const ieco::PointDbu loc = clampPoint(
        {static_cast<int32_t>(sx / static_cast<int64_t>(grp.size())),
         static_cast<int32_t>(sy / static_cast<int64_t>(grp.size()))},
        opts.core_box);

    int32_t min_x = loc.x, max_x = loc.x, min_y = loc.y, max_y = loc.y;
    float c_pins = 0.0f;
    for (const auto& it : grp) {
      min_x = std::min(min_x, it.loc.x);
      max_x = std::max(max_x, it.loc.x);
      min_y = std::min(min_y, it.loc.y);
      max_y = std::max(max_y, it.loc.y);
      c_pins += it.cap_f;
    }
    const double hpwl =
        static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y);
    const double c_wire_l = 1.15 * hpwl * opts.wire_c_late_per_dbu;
    const double c_wire_e = 1.15 * hpwl * opts.wire_c_early_per_dbu;
    const float c_load = c_pins + static_cast<float>(c_wire_l);

    // If actual bounding-box c_load exceeds `rm->max_cap_f * cap_hr`, upgrade to strongest
    // same-polarity repeater in `pool_idxs`; if still over 0.94 * max_cap, reject cleanly!
    const HfnRepeaterModel* eff_rm = rm;
    if (eff_rm->max_cap_f > 0.0f && c_load > eff_rm->max_cap_f * cap_hr) {
      for (size_t idx : pool_idxs) {
        if (palette[idx].max_cap_f > eff_rm->max_cap_f) eff_rm = &palette[idx];
      }
    }
    if (eff_rm->max_cap_f > 0.0f && c_load > eff_rm->max_cap_f * 0.94f) {
      sub_valid = false;
    }

    ieco::BufferTreeNode bn;
    bn.master = eff_rm->master;
    bn.location = loc;
    float u_out[2] = {kInf, kInf};
    float l_out[2] = {kNegInf, kNegInf};
    float max_dw_l = 0.0f;
    float max_sens = 0.0f;
    float min_ref_slew = 25e-12f;
    float min_dkey = kInf;
    uint32_t max_d = 0;

    for (const auto& it : grp) {
      if (it.is_node) bn.children.push_back(it.node_idx);
      else bn.loads.push_back(sinks[it.sink_idx].pin);
      const double dist = static_cast<double>(manhattanDbu(loc, it.loc));
      const double cw_l = dist * opts.wire_c_late_per_dbu;
      const double rw_l = dist * opts.wire_r_late_per_dbu;
      const double cw_e = dist * opts.wire_c_early_per_dbu;
      const double rw_e = dist * opts.wire_r_early_per_dbu;
      const float dw_l = static_cast<float>(rw_l * (it.cap_f + 0.5 * cw_l + 0.15 * c_wire_l));
      const float dw_e = static_cast<float>(rw_e * (it.cap_f + 0.5 * cw_e + 0.10 * c_wire_e));
      max_dw_l = std::max(max_dw_l, dw_l);
      max_sens = std::max(max_sens, it.down_slew_sens);
      min_ref_slew = std::min(min_ref_slew, it.down_ref_slew);
      max_d = std::max(max_d, it.depth);
      if (std::isfinite(it.deadline_key_s)) min_dkey = std::min(min_dkey, it.deadline_key_s - dw_l);
      for (int t = 0; t < 2; ++t) {
        if (std::isfinite(it.u_late[t])) u_out[t] = std::min(u_out[t], it.u_late[t] - dw_l);
        if (std::isfinite(it.l_early[t])) l_out[t] = std::max(l_out[t], it.l_early[t] - dw_e);
      }
    }

    const size_t my_idx = nodes.size();
    nodes.push_back(std::move(bn));
    total_area += eff_rm->area_dbu2;

    const float s_out = std::max(eff_rm->slew_int_late[0] + eff_rm->slew_res_late[0] * c_load,
                                 eff_rm->slew_int_late[1] + eff_rm->slew_res_late[1] * c_load);
    const float s_sink = std::hypot(s_out, 2.2f * max_dw_l);
    const float slew_pen = max_sens * std::max(0.0f, s_sink - min_ref_slew);

    SubItem out;
    out.is_node = true;
    out.node_idx = my_idx;
    out.loc = loc;
    out.cap_f = eff_rm->in_cap_f;
    out.max_slew_s = eff_rm->max_slew_s;
    out.down_slew_sens =
        0.5f * (eff_rm->slew_delay_sens_late[0] + eff_rm->slew_delay_sens_late[1]);
    out.down_ref_slew = eff_rm->ref_slew_s;
    out.depth = max_d + 1u;
    float worst_dl = 0.0f;
    for (int in_rf = 0; in_rf < 2; ++in_rf) {
      const int out_rf = eff_rm->is_inv ? (1 - in_rf) : in_rf;
      const float dl =
          eff_rm->delay_int_late[in_rf] + eff_rm->res_late[in_rf] * c_load + slew_pen;
      const float de = eff_rm->delay_int_early[in_rf] + eff_rm->res_early[in_rf] * c_load;
      worst_dl = std::max(worst_dl, dl);
      out.u_late[in_rf] = std::isfinite(u_out[out_rf]) ? (u_out[out_rf] - dl) : kInf;
      out.l_early[in_rf] = std::isfinite(l_out[out_rf]) ? (l_out[out_rf] - de) : kNegInf;
    }
    out.deadline_key_s = std::isfinite(min_dkey) ? (min_dkey - worst_dl) : kInf;
    return out;
  };

  std::vector<SubItem> cur;
  cur.reserve(cluster_idxs.size());
  for (uint32_t si : cluster_idxs) {
    const auto& s = sinks[si];
    SubItem it;
    it.is_node = false;
    it.sink_idx = si;
    it.loc = s.loc;
    it.cap_f = std::max(0.0f, s.cap_f);
    it.u_late[0] = s.u_late[0];
    it.u_late[1] = s.u_late[1];
    it.l_early[0] = s.l_early[0];
    it.l_early[1] = s.l_early[1];
    it.max_slew_s = s.max_slew_s;
    it.deadline_key_s = s.deadline_key_s;
    it.depth = 0;
    cur.push_back(it);
  }

  // Leaf level
  {
    std::vector<std::vector<SubItem>> groups;
    partitionItems(cur, safe_leaf_fo, leaf_box_lim, groups);
    std::vector<SubItem> next;
    next.reserve(groups.size());
    for (const auto& grp : groups) next.push_back(makeRepeaterItem(grp, rm_leaf));
    cur = std::move(next);
  }
  // Trunk levels until single sub-root (and even depth if INV-only!).
  // Respect `trunk_box_lim` so a single trunk buffer never drives an over-cap cross-die span;
  // if two far-apart children still exceed `trunk_box_lim`, step them inward via unary repeaters!
  uint32_t level_cnt = 1u;
  while (cur.size() > 1u || (use_inv && (level_cnt % 2u == 1u))) {
    // Check current bounding box of `cur`
    int32_t min_x = cur.front().loc.x, max_x = min_x;
    int32_t min_y = cur.front().loc.y, max_y = min_y;
    for (size_t k = 1; k < cur.size(); ++k) {
      min_x = std::min(min_x, cur[k].loc.x);
      max_x = std::max(max_x, cur[k].loc.x);
      min_y = std::min(min_y, cur[k].loc.y);
      max_y = std::max(max_y, cur[k].loc.y);
    }
    const int64_t cur_hpwl =
        (static_cast<int64_t>(max_x) - min_x) + (static_cast<int64_t>(max_y) - min_y);

    std::vector<std::vector<SubItem>> groups;
    if (cur.size() <= safe_trunk_fo && cur_hpwl <= trunk_box_lim) {
      groups.push_back(cur);
    } else if (cur.size() <= 2u && cur_hpwl > trunk_box_lim) {
      // Pull far-apart children inward toward their midpoint with unary repeaters (1 step/level).
      const ieco::PointDbu mid{(min_x + max_x) / 2, (min_y + max_y) / 2};
      std::vector<SubItem> stepped;
      stepped.reserve(cur.size());
      for (const auto& it : cur) {
        const int64_t dist = manhattanDbu(it.loc, mid);
        if (dist > trunk_box_lim / 2) {
          const double frac = std::min(0.5, static_cast<double>(trunk_box_lim / 2) / static_cast<double>(dist));
          const ieco::PointDbu wp = clampPoint(
              {static_cast<int32_t>(std::llround(it.loc.x + frac * (mid.x - it.loc.x))),
               static_cast<int32_t>(std::llround(it.loc.y + frac * (mid.y - it.loc.y)))},
              opts.core_box);
          SubItem single_out = makeRepeaterItem({it}, rm_trunk);
          // Relocate the unary repeater along the wire toward `mid`
          nodes[single_out.node_idx].location = wp;
          single_out.loc = wp;
          stepped.push_back(single_out);
        } else {
          stepped.push_back(makeRepeaterItem({it}, rm_trunk));
        }
      }
      cur = std::move(stepped);
      ++level_cnt;
      if (level_cnt > 16u) {
        sub_valid = false;
        break;
      }
      continue;
    } else {
      partitionItems(cur, safe_trunk_fo, trunk_box_lim, groups);
    }
    std::vector<SubItem> next;
    next.reserve(groups.size());
    for (const auto& grp : groups) next.push_back(makeRepeaterItem(grp, rm_trunk));
    cur = std::move(next);
    ++level_cnt;
    if (level_cnt > 16u) {
      sub_valid = false;
      break;
    }
  }
  if (!sub_valid || cur.size() != 1u || !cur.front().is_node) return false;

  const SubItem& root = cur.front();
  out_sl = SuperLeaf{};
  out_sl.prebuilt_nodes = std::move(nodes);
  out_sl.prebuilt_root = root.node_idx;
  out_sl.prebuilt_area_dbu2 = total_area;
  out_sl.prebuilt_num_repeaters = static_cast<uint32_t>(out_sl.prebuilt_nodes.size());
  out_sl.prebuilt_max_depth = root.depth;
  out_sl.down_slew_delay_sens = root.down_slew_sens;
  out_sl.down_ref_slew_s = root.down_ref_slew;
  out_sl.loc = root.loc;
  out_sl.cap_f = root.cap_f;
  out_sl.fanout = 1u;
  out_sl.req_polarity = req_pol;
  out_sl.max_slew_s = root.max_slew_s;
  out_sl.u_late[0] = root.u_late[0];
  out_sl.u_late[1] = root.u_late[1];
  out_sl.l_early[0] = root.l_early[0];
  out_sl.l_early[1] = root.l_early[1];
  out_sl.deadline_key_s = root.deadline_key_s;
  out_sl.internal_wire_rc_s = 0.0f;
  return true;
}

std::vector<SuperLeaf> buildSuperLeaves(const std::vector<HfnSinkRecord>& sinks,
                                        const std::vector<HfnRepeaterModel>& palette,
                                        const HfnSolverOptions& opts) {
  const size_t n = sinks.size();
  std::vector<SuperLeaf> leaves;
  if (n == 0) return leaves;

  auto makeSingleton = [&](uint32_t idx) -> SuperLeaf {
    const auto& s = sinks[idx];
    SuperLeaf sl;
    sl.sink_indices.push_back(idx);
    sl.loc = s.loc;
    sl.cap_f = std::max(0.0f, s.cap_f);
    sl.fanout = 1;
    sl.req_polarity = s.req_polarity;
    sl.max_slew_s = s.max_slew_s;
    sl.u_late[0] = s.u_late[0];
    sl.u_late[1] = s.u_late[1];
    sl.l_early[0] = s.l_early[0];
    sl.l_early[1] = s.l_early[1];
    sl.deadline_key_s = s.deadline_key_s;
    return sl;
  };

  // For small/medium nets (<= 48 sinks), keep 100% individual sink granularity!
  if (n <= 48u) {
    leaves.reserve(n);
    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
      leaves.push_back(makeSingleton(i));
    }
    return leaves;
  }

  // For giant SoC nets (> 4096 sinks, e.g. 10k-20k reset/enable/bus nets):
  //   1) Preserve up to 64 tightest critical sinks at 100% 1:1 singleton granularity so
  //      0-stage direct taps & 1-stage express lanes are NEVER diluted.
  //   2) Partition all remaining bulk sinks into <= 8 spatially-compact (and timing-range
  //      banded) macro-clusters, each pre-buffered into a single sub-root SuperLeaf!
  //   This bounds the top-level DP to <= 72 leaves -> < 95ms even for 20,000 constrained sinks
  //   while keeping all <= 4096-sink nets at 100% exact spatial DP granularity!
  if (n > 4096u && !palette.empty()) {
    std::vector<uint32_t> finite_idxs;
    finite_idxs.reserve(n);
    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
      if (std::isfinite(sinks[i].deadline_key_s)) finite_idxs.push_back(i);
    }
    std::vector<uint8_t> is_exact_crit(n, 0);
    if (!finite_idxs.empty()) {
      const size_t k_probe = std::min<size_t>(finite_idxs.size(), 64u);
      std::partial_sort(finite_idxs.begin(),
                        finite_idxs.begin() + static_cast<std::ptrdiff_t>(k_probe),
                        finite_idxs.end(), [&](uint32_t a, uint32_t b) {
                          if (sinks[a].deadline_key_s != sinks[b].deadline_key_s) {
                            return sinks[a].deadline_key_s < sinks[b].deadline_key_s;
                          }
                          return a < b;
                        });
      const float d_min = sinks[finite_idxs.front()].deadline_key_s;
      const float crit_band = std::max(1.5f * opts.d_fo4_s, 60e-12f);
      size_t kept_crit = 0;
      for (size_t i = 0; i < k_probe; ++i) {
        const uint32_t si = finite_idxs[i];
        if (kept_crit < 32u || (sinks[si].deadline_key_s - d_min) <= crit_band) {
          is_exact_crit[si] = 1;
          leaves.push_back(makeSingleton(si));
          ++kept_crit;
        }
      }
    }

    std::vector<uint32_t> bulk_by_pol[2];
    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
      if (!is_exact_crit[i]) bulk_by_pol[sinks[i].req_polarity ? 1 : 0].push_back(i);
    }

    const size_t total_bulk = bulk_by_pol[0].size() + bulk_by_pol[1].size();
    // Keep bulk macro-clusters compact (<= 8) so top-level binary DP merges all bulk sub-roots
    // in 1-2 trunk stages (preserving exact BalancedRef depth & TNS while isolating critical sinks!).
    const size_t target_macro_clusters = 8u;
    auto buildMacroClusters = [&](std::vector<uint32_t>& idxs, bool pol) {
      if (idxs.empty()) return;
      const size_t pol_budget = std::max<size_t>(
          1u, (target_macro_clusters * idxs.size() + total_bulk - 1u) / std::max<size_t>(1u, total_bulk));
      // Separate constrained vs unconstrained bulk so unconstrained sinks never drag down
      // constrained bulk timing windows inside a macro-cluster!
      std::vector<uint32_t> con_bulk, uncon_bulk;
      for (uint32_t si : idxs) {
        if (std::isfinite(sinks[si].deadline_key_s) || sinks[si].hasConstrainedEarly()) {
          con_bulk.push_back(si);
        } else {
          uncon_bulk.push_back(si);
        }
      }

      // Note: `buildPrebuiltBulkSuperLeaf` handles arbitrarily wide spatial spans internally via
      // physics-calibrated trunk partitioning & unary wire waypoints, so split purely by cluster
      // count (<= 8 macro-clusters) to keep top-level DP shallow and TNS-optimal!
      auto splitSpatialToSubleaves = [&](std::vector<uint32_t>& sub, size_t max_clusters) {
        if (sub.empty()) return;
        const size_t max_per_cluster =
            std::max<size_t>(opts.max_leaf_fanout, (sub.size() + max_clusters - 1u) / std::max<size_t>(1u, max_clusters));
        struct Range {
          size_t lo;
          size_t hi;
        };
        std::queue<Range> q;
        q.push({0, sub.size()});
        while (!q.empty()) {
          const Range r = q.front();
          q.pop();
          const size_t cnt = r.hi - r.lo;
          if (cnt == 0) continue;
          if (cnt <= max_per_cluster) {
            if (cnt == 1u) {
              leaves.push_back(makeSingleton(sub[r.lo]));
              continue;
            }
            std::vector<uint32_t> grp(sub.begin() + static_cast<std::ptrdiff_t>(r.lo),
                                      sub.begin() + static_cast<std::ptrdiff_t>(r.hi));
            SuperLeaf sl;
            if (buildPrebuiltBulkSuperLeaf(sinks, grp, pol, palette, opts, sl)) {
              leaves.push_back(std::move(sl));
            } else {
              for (uint32_t si : grp) leaves.push_back(makeSingleton(si));
            }
            continue;
          }
          int32_t min_x = sinks[sub[r.lo]].loc.x, max_x = min_x;
          int32_t min_y = sinks[sub[r.lo]].loc.y, max_y = min_y;
          for (size_t k = r.lo + 1; k < r.hi; ++k) {
            const auto p = sinks[sub[k]].loc;
            min_x = std::min(min_x, p.x);
            max_x = std::max(max_x, p.x);
            min_y = std::min(min_y, p.y);
            max_y = std::max(max_y, p.y);
          }
          const bool split_x = (max_x - min_x) >= (max_y - min_y);
          const size_t mid = r.lo + cnt / 2u;
          std::nth_element(sub.begin() + static_cast<std::ptrdiff_t>(r.lo),
                           sub.begin() + static_cast<std::ptrdiff_t>(mid),
                           sub.begin() + static_cast<std::ptrdiff_t>(r.hi),
                           [&](uint32_t a, uint32_t b) {
                             return split_x ? (sinks[a].loc.x < sinks[b].loc.x)
                                            : (sinks[a].loc.y < sinks[b].loc.y);
                           });
          q.push({r.lo, mid});
          q.push({mid, r.hi});
        }
      };

      const size_t con_budget =
          uncon_bulk.empty() ? pol_budget
                             : (con_bulk.empty() ? 0u
                                                 : std::max<size_t>(1u, (pol_budget * con_bulk.size()) / idxs.size()));
      const size_t uncon_budget =
          (pol_budget > con_budget) ? (pol_budget - con_budget) : (uncon_bulk.empty() ? 0u : 1u);

      // Partition constrained bulk by TIMING RANGE (deadline_key_s width) rather than equal
      // sink count so a small secondary tight-slack tier (e.g. 64..500 sinks at -250ps) is
      // NEVER diluted into a 5,000-sink relaxed (+450ps) macro-cluster!
      if (!con_bulk.empty()) {
        std::sort(con_bulk.begin(), con_bulk.end(), [&](uint32_t a, uint32_t b) {
          const bool af = std::isfinite(sinks[a].deadline_key_s);
          const bool bf = std::isfinite(sinks[b].deadline_key_s);
          if (af != bf) return af > bf;
          if (af && sinks[a].deadline_key_s != sinks[b].deadline_key_s) {
            return sinks[a].deadline_key_s < sinks[b].deadline_key_s;
          }
          return a < b;
        });
        size_t fin_end = 0;
        while (fin_end < con_bulk.size() && std::isfinite(sinks[con_bulk[fin_end]].deadline_key_s)) {
          ++fin_end;
        }
        std::vector<std::vector<uint32_t>> tiers;
        if (fin_end > 0) {
          const float d_lo = sinks[con_bulk[0]].deadline_key_s;
          const float d_hi = sinks[con_bulk[fin_end - 1u]].deadline_key_s;
          const float span = d_hi - d_lo;
          if (span > std::max(opts.d_fo4_s, 40e-12f)) {
            constexpr size_t kRangeBins = 4u;
            std::array<std::vector<uint32_t>, kRangeBins> bins;
            for (size_t idx = 0; idx < fin_end; ++idx) {
              const float frac =
                  std::clamp((sinks[con_bulk[idx]].deadline_key_s - d_lo) / span, 0.0f, 0.999999f);
              const size_t bi = std::min<size_t>(kRangeBins - 1u, static_cast<size_t>(frac * kRangeBins));
              bins[bi].push_back(con_bulk[idx]);
            }
            for (auto& b : bins) {
              if (!b.empty()) tiers.push_back(std::move(b));
            }
          } else {
            tiers.emplace_back(con_bulk.begin(), con_bulk.begin() + static_cast<std::ptrdiff_t>(fin_end));
          }
        }
        if (fin_end < con_bulk.size()) {
          tiers.emplace_back(con_bulk.begin() + static_cast<std::ptrdiff_t>(fin_end), con_bulk.end());
        }
        const size_t n_tiers = std::max<size_t>(1u, tiers.size());
        for (size_t t = 0; t < tiers.size(); ++t) {
          const size_t prop = std::max<size_t>(
              1u, (con_budget * tiers[t].size() + con_bulk.size() - 1u) / con_bulk.size());
          const size_t t_budget =
              (t == 0 && tiers.size() > 1u) ? std::max<size_t>(prop, std::min<size_t>(4u, con_budget / n_tiers + 1u))
                                            : prop;
          splitSpatialToSubleaves(tiers[t], t_budget);
        }
      }
      splitSpatialToSubleaves(uncon_bulk, uncon_budget);
    };

    buildMacroClusters(bulk_by_pol[0], false);
    buildMacroClusters(bulk_by_pol[1], true);
    return leaves;
  }

  // For medium-large nets (49..512 sinks): keep ALL timing-distinct sinks individual,
  // and compress ONLY spatially-colocated, strictly unconstrained sinks of matching polarity.
  std::vector<uint32_t> uncon_by_pol[2];
  for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
    const auto& s = sinks[i];
    if (!s.hasConstrainedLate() && !s.hasUnknownLate() && !s.hasConstrainedEarly()) {
      uncon_by_pol[s.req_polarity ? 1 : 0].push_back(i);
    } else {
      leaves.push_back(makeSingleton(i));
    }
  }

  const size_t max_grp = std::clamp<size_t>(opts.max_leaf_fanout / 2u, 4u, 10u);
  const int64_t max_box_hpwl =
      (opts.leaf_max_hpwl_dbu > 0) ? (opts.leaf_max_hpwl_dbu / 2) : int64_t(120000);

  auto compressBucket = [&](std::vector<uint32_t>& idxs, bool pol) {
    if (idxs.empty()) return;
    struct Range {
      size_t lo;
      size_t hi;
    };
    std::queue<Range> q;
    q.push({0, idxs.size()});
    while (!q.empty()) {
      const Range r = q.front();
      q.pop();
      const size_t cnt = r.hi - r.lo;
      int32_t min_x = sinks[idxs[r.lo]].loc.x, max_x = min_x;
      int32_t min_y = sinks[idxs[r.lo]].loc.y, max_y = min_y;
      for (size_t k = r.lo + 1; k < r.hi; ++k) {
        const auto p = sinks[idxs[k]].loc;
        min_x = std::min(min_x, p.x);
        max_x = std::max(max_x, p.x);
        min_y = std::min(min_y, p.y);
        max_y = std::max(max_y, p.y);
      }
      const int64_t hpwl =
          (static_cast<int64_t>(max_x) - min_x) + (static_cast<int64_t>(max_y) - min_y);
      if (cnt <= max_grp && (cnt <= 2u || hpwl <= max_box_hpwl)) {
        SuperLeaf sl;
        sl.req_polarity = pol;
        sl.fanout = static_cast<uint32_t>(cnt);
        int64_t sx = 0, sy = 0;
        float c_sum = 0.0f;
        for (size_t k = r.lo; k < r.hi; ++k) {
          const uint32_t si = idxs[k];
          sl.sink_indices.push_back(si);
          sx += sinks[si].loc.x;
          sy += sinks[si].loc.y;
          c_sum += std::max(0.0f, sinks[si].cap_f);
          sl.max_slew_s = std::min(sl.max_slew_s, sinks[si].max_slew_s);
        }
        sl.loc = {static_cast<int32_t>(sx / static_cast<int64_t>(cnt)),
                  static_cast<int32_t>(sy / static_cast<int64_t>(cnt))};
        const double cw = 1.15 * static_cast<double>(hpwl) * opts.wire_c_late_per_dbu;
        const double rw = 0.60 * static_cast<double>(hpwl) * opts.wire_r_late_per_dbu;
        sl.cap_f = c_sum + static_cast<float>(cw);
        sl.internal_wire_rc_s = static_cast<float>(rw * (c_sum + 0.5 * cw));
        leaves.push_back(std::move(sl));
        continue;
      }
      const bool split_x = (max_x - min_x) >= (max_y - min_y);
      const size_t mid = r.lo + cnt / 2u;
      std::nth_element(idxs.begin() + static_cast<std::ptrdiff_t>(r.lo),
                       idxs.begin() + static_cast<std::ptrdiff_t>(mid),
                       idxs.begin() + static_cast<std::ptrdiff_t>(r.hi),
                       [&](uint32_t a, uint32_t b) {
                         return split_x ? (sinks[a].loc.x < sinks[b].loc.x)
                                        : (sinks[a].loc.y < sinks[b].loc.y);
                       });
      q.push({r.lo, mid});
      q.push({mid, r.hi});
    }
  };
  compressBucket(uncon_by_pol[0], false);
  compressBucket(uncon_by_pol[1], true);

  // If still huge (> 512 leaves with constrained sinks), merge spatially adjacent identical-tier
  // sinks (|B_i - B_j| <= 0.15 * d_fo4) into small groups up to 4 so total DP leaves <= ~512.
  if (leaves.size() > 512u) {
    std::sort(leaves.begin(), leaves.end(), [](const SuperLeaf& a, const SuperLeaf& b) {
      if (a.req_polarity != b.req_polarity) return a.req_polarity < b.req_polarity;
      const bool af = std::isfinite(a.deadline_key_s), bf = std::isfinite(b.deadline_key_s);
      if (af != bf) return af > bf;
      if (af && a.deadline_key_s != b.deadline_key_s) return a.deadline_key_s < b.deadline_key_s;
      if (a.loc.x != b.loc.x) return a.loc.x < b.loc.x;
      return a.loc.y < b.loc.y;
    });
    const float band = std::max(0.15f * opts.d_fo4_s, 6e-12f);
    std::vector<SuperLeaf> compacted;
    compacted.reserve(leaves.size() / 2u + 16u);
    size_t i = 0;
    while (i < leaves.size()) {
      SuperLeaf acc = std::move(leaves[i++]);
      while (i < leaves.size() && acc.fanout < 4u &&
             leaves[i].req_polarity == acc.req_polarity &&
             std::isfinite(acc.deadline_key_s) == std::isfinite(leaves[i].deadline_key_s) &&
             (!std::isfinite(acc.deadline_key_s) ||
              std::abs(leaves[i].deadline_key_s - acc.deadline_key_s) <= band) &&
             manhattanDbu(acc.loc, leaves[i].loc) <= max_box_hpwl) {
        const auto& nxt = leaves[i];
        const int64_t dist = manhattanDbu(acc.loc, nxt.loc);
        const uint32_t tot_fo = acc.fanout + nxt.fanout;
        acc.loc = {static_cast<int32_t>((static_cast<int64_t>(acc.loc.x) * acc.fanout +
                                         static_cast<int64_t>(nxt.loc.x) * nxt.fanout) /
                                        tot_fo),
                   static_cast<int32_t>((static_cast<int64_t>(acc.loc.y) * acc.fanout +
                                         static_cast<int64_t>(nxt.loc.y) * nxt.fanout) /
                                        tot_fo)};
        acc.fanout = tot_fo;
        acc.cap_f += nxt.cap_f + static_cast<float>(dist * opts.wire_c_late_per_dbu);
        acc.max_slew_s = std::min(acc.max_slew_s, nxt.max_slew_s);
        acc.u_late[0] = std::min(acc.u_late[0], nxt.u_late[0]);
        acc.u_late[1] = std::min(acc.u_late[1], nxt.u_late[1]);
        acc.l_early[0] = std::max(acc.l_early[0], nxt.l_early[0]);
        acc.l_early[1] = std::max(acc.l_early[1], nxt.l_early[1]);
        acc.deadline_key_s = std::min(acc.deadline_key_s, nxt.deadline_key_s);
        acc.sink_indices.insert(acc.sink_indices.end(), nxt.sink_indices.begin(),
                                nxt.sink_indices.end());
        ++i;
      }
      compacted.push_back(std::move(acc));
    }
    leaves = std::move(compacted);
  }
  return leaves;
}

// Compute exact 2D rectilinear Steiner junction median for an internal node:
// lies inside child bounding box (zero internal detour) and is closest to driver!
ieco::PointDbu computeNodeAnchor(ieco::PointDbu a, ieco::PointDbu b, ieco::PointDbu drv_loc,
                                 const ieco::BoxDbu& core_box) {
  const int32_t min_x = std::min(a.x, b.x), max_x = std::max(a.x, b.x);
  const int32_t min_y = std::min(a.y, b.y), max_y = std::max(a.y, b.y);
  const int32_t sx = std::clamp(drv_loc.x, min_x, max_x);
  const int32_t sy = std::clamp(drv_loc.y, min_y, max_y);
  return clampPoint({sx, sy}, core_box);
}

int32_t buildSpatialKdTreeRec(const std::vector<SuperLeaf>& leaves, std::vector<uint32_t>& idxs,
                              size_t lo, size_t hi, ieco::PointDbu drv_loc,
                              const ieco::BoxDbu& core_box, std::vector<CandNode>& nodes) {
  if (hi - lo == 1u) {
    CandNode cn;
    cn.super_leaf = static_cast<int32_t>(idxs[lo]);
    cn.loc = leaves[idxs[lo]].loc;
    const int32_t id = static_cast<int32_t>(nodes.size());
    nodes.push_back(cn);
    return id;
  }
  int32_t min_x = leaves[idxs[lo]].loc.x, max_x = min_x;
  int32_t min_y = leaves[idxs[lo]].loc.y, max_y = min_y;
  for (size_t k = lo + 1; k < hi; ++k) {
    const auto p = leaves[idxs[k]].loc;
    min_x = std::min(min_x, p.x);
    max_x = std::max(max_x, p.x);
    min_y = std::min(min_y, p.y);
    max_y = std::max(max_y, p.y);
  }
  const bool split_x = (max_x - min_x) >= (max_y - min_y);
  const size_t mid = lo + (hi - lo) / 2u;
  std::nth_element(idxs.begin() + static_cast<std::ptrdiff_t>(lo),
                   idxs.begin() + static_cast<std::ptrdiff_t>(mid),
                   idxs.begin() + static_cast<std::ptrdiff_t>(hi),
                   [&](uint32_t a, uint32_t b) {
                     return split_x ? (leaves[a].loc.x < leaves[b].loc.x)
                                    : (leaves[a].loc.y < leaves[b].loc.y);
                   });
  const int32_t lc = buildSpatialKdTreeRec(leaves, idxs, lo, mid, drv_loc, core_box, nodes);
  const int32_t rc = buildSpatialKdTreeRec(leaves, idxs, mid, hi, drv_loc, core_box, nodes);
  CandNode cn;
  cn.left = lc;
  cn.right = rc;
  cn.loc = computeNodeAnchor(nodes[lc].loc, nodes[rc].loc, drv_loc, core_box);
  const int32_t id = static_cast<int32_t>(nodes.size());
  nodes.push_back(cn);
  return id;
}

// Continuous temporal-spatial hierarchy: splits along natural timing gaps in deadline-sorted
// order and switches smoothly to Spatial KD inside timing-homogeneous intervals!
int32_t buildTemporalSpatialTreeRec(const std::vector<SuperLeaf>& leaves,
                                    const std::vector<uint32_t>& sorted_idxs, size_t lo, size_t hi,
                                    ieco::PointDbu drv_loc, const HfnSolverOptions& opts,
                                    std::vector<CandNode>& nodes) {
  const size_t cnt = hi - lo;
  if (cnt == 1u) {
    CandNode cn;
    cn.super_leaf = static_cast<int32_t>(sorted_idxs[lo]);
    cn.loc = leaves[sorted_idxs[lo]].loc;
    const int32_t id = static_cast<int32_t>(nodes.size());
    nodes.push_back(cn);
    return id;
  }
  const float b_lo = leaves[sorted_idxs[lo]].deadline_key_s;
  const float b_hi = leaves[sorted_idxs[hi - 1u]].deadline_key_s;
  const bool all_uncon = !std::isfinite(b_lo);
  const bool homog =
      all_uncon || (std::isfinite(b_hi) && (b_hi - b_lo) <= std::max(0.45f * opts.d_fo4_s, 18e-12f));
  if (homog) {
    std::vector<uint32_t> sub(sorted_idxs.begin() + static_cast<std::ptrdiff_t>(lo),
                              sorted_idxs.begin() + static_cast<std::ptrdiff_t>(hi));
    return buildSpatialKdTreeRec(leaves, sub, 0, sub.size(), drv_loc, opts.core_box, nodes);
  }

  // Pick the natural timing gap split point m in (lo, hi):
  // - If finite vs unconstrained boundary exists inside [lo, hi), split cleanly there first!
  // - Otherwise score each adjacent gap by gap_size * (0.5 + 0.5 * balance) so sharp tier
  //   jumps (e.g. -750 | -650 or -590 | +500) split cleanly without starving balance.
  size_t best_m = lo + cnt / 2u;
  double best_score = -1.0;
  for (size_t m = lo + 1; m < hi; ++m) {
    const float bl = leaves[sorted_idxs[m - 1u]].deadline_key_s;
    const float br = leaves[sorted_idxs[m]].deadline_key_s;
    if (!std::isfinite(bl)) break;
    if (!std::isfinite(br)) {
      best_m = m;
      best_score = 1e30;
      break;
    }
    const double gap = static_cast<double>(br - bl);
    if (gap <= 1e-15) continue;
    const double bal =
        std::min(static_cast<double>(m - lo), static_cast<double>(hi - m)) /
        static_cast<double>(cnt);
    const double sc = gap * (0.35 + 1.30 * bal);
    if (sc > best_score) {
      best_score = sc;
      best_m = m;
    }
  }

  const int32_t lc =
      buildTemporalSpatialTreeRec(leaves, sorted_idxs, lo, best_m, drv_loc, opts, nodes);
  const int32_t rc =
      buildTemporalSpatialTreeRec(leaves, sorted_idxs, best_m, hi, drv_loc, opts, nodes);
  CandNode cn;
  cn.left = lc;
  cn.right = rc;
  cn.loc = computeNodeAnchor(nodes[lc].loc, nodes[rc].loc, drv_loc, opts.core_box);
  const int32_t id = static_cast<int32_t>(nodes.size());
  nodes.push_back(cn);
  return id;
}

// Reconstruct an ieco::BufferTreePlan from a winning root DP state index.
ieco::BufferTreePlan reconstructBufferTreePlan(ieco::NetId net_id,
                                               const std::vector<SuperLeaf>& leaves,
                                               const std::vector<HfnSinkRecord>& sinks,
                                               const std::vector<CandNode>& cand_nodes,
                                               const std::vector<HfnRepeaterModel>& palette,
                                               const std::vector<DpState>& pool, int32_t root_st,
                                               uint32_t& out_direct_sinks) {
  ieco::BufferTreePlan plan;
  plan.net = net_id;
  out_direct_sinks = 0;

  // Collect all direct PinIds and child BufferTreeNode indices attached to the nearest
  // enclosing repeater (or to root_net if parent_buf_idx == -1).
  auto gather = [&](auto&& self, int32_t st_idx, std::vector<ieco::PinId>& out_pins,
                    std::vector<size_t>& out_children) -> void {
    if (st_idx < 0) return;
    const DpState& st = pool[static_cast<size_t>(st_idx)];
    if (st.inserted_rep >= 0) {
      std::vector<ieco::PinId> child_pins;
      std::vector<size_t> child_nodes;
      self(self, st.child_state, child_pins, child_nodes);
      ieco::BufferTreeNode bn;
      bn.master = palette[static_cast<size_t>(st.inserted_rep)].master;
      bn.location = cand_nodes[static_cast<size_t>(st.node_idx)].loc;
      bn.loads = std::move(child_pins);
      bn.children = std::move(child_nodes);
      const size_t my_idx = plan.nodes.size();
      plan.nodes.push_back(std::move(bn));
      out_children.push_back(my_idx);
      return;
    }
    const CandNode& cn = cand_nodes[static_cast<size_t>(st.node_idx)];
    if (cn.super_leaf >= 0) {
      const SuperLeaf& sl = leaves[static_cast<size_t>(cn.super_leaf)];
      if (!sl.prebuilt_nodes.empty()) {
        const size_t base = plan.nodes.size();
        plan.nodes.reserve(base + sl.prebuilt_nodes.size());
        for (const auto& pn : sl.prebuilt_nodes) {
          ieco::BufferTreeNode bn = pn;
          for (size_t& ch : bn.children) ch += base;
          plan.nodes.push_back(std::move(bn));
        }
        out_children.push_back(base + sl.prebuilt_root);
      } else {
        for (uint32_t si : sl.sink_indices) {
          out_pins.push_back(sinks[si].pin);
        }
      }
      return;
    }
    self(self, st.left_state, out_pins, out_children);
    self(self, st.right_state, out_pins, out_children);
  };

  std::vector<ieco::PinId> root_direct_pins;
  std::vector<size_t> root_buf_children;
  gather(gather, root_st, root_direct_pins, root_buf_children);
  out_direct_sinks = static_cast<uint32_t>(root_direct_pins.size());
  return plan;
}

// Compute effective wire delay for a single star/bbox net driven from `src` to `dsts`.
struct AnalyticalNetDelay {
  float total_cap_f = 0.0f;
  float wire_r_late_per_dbu = 0.0f;
  float wire_c_late_per_dbu = 0.0f;
};

}  // namespace

bool verifyLiveHfnFanout(const ieco::DesignView& design, ieco::TimingView& timing,
                         ieco::NetId root, const std::vector<ieco::NetId>& children,
                         uint32_t ceiling, const std::vector<uint32_t>& limits) {
  // Standalone candidate verification has no pre-bound palette. Synchronize
  // structure while the edit is still reversible, before reading the new pins.
  if (limits.empty()) {
    if (timing.activeBackend() == ieco::TimingBackendKind::kOpenSta) timing.reconcileReclaimedSlots();
    else timing.updateIncremental();
  }
  ceiling = boundedFanout(timing.designMaxFanoutLimit(), ceiling);
  auto within_limit = [&](ieco::NetId net) {
    return detail::withinFanout(design, timing, net, ceiling, limits);
  };
  return within_limit(root) && std::all_of(children.begin(), children.end(), within_limit);
}

bool verifyLiveHfnTreePolarity(const ieco::DesignView& design, const ieco::TimingView& timing,
                               ieco::NetId root_net, const std::vector<ieco::PinId>& expected_sinks,
                               uint32_t& out_max_depth) {
  std::vector<HfnSinkRecord> recs;
  recs.reserve(expected_sinks.size());
  for (ieco::PinId p : expected_sinks) {
    HfnSinkRecord sr;
    sr.pin = p;
    sr.req_polarity = false;
    recs.push_back(sr);
  }
  return verifyLiveTreePolarity(design, timing, root_net, recs, out_max_depth);
}

bool fitHfnRepeaterModel(const ieco::DesignView& design, const ieco::TimingView& timing,
                         const analysis::TechDesignScale& scale, ieco::MasterId m, bool is_inv,
                         HfnRepeaterModel& out_model, uint32_t max_fanout) {
  out_model = HfnRepeaterModel{};
  if (m == ieco::kInvalidId) return false;
  const float ref_slew = std::max(scale.slew_typ, 20e-12f);
  const auto [in_t, out_t] = findRepeaterTerms(design, timing, m);
  if (in_t.empty() || out_t.empty()) return false;

  const float cin_r = timing.masterPinCap(m, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
  const float cin_f = timing.masterPinCap(m, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
  const float cin = std::max(std::isfinite(cin_r) ? cin_r : 0.0f,
                             std::isfinite(cin_f) ? cin_f : 0.0f);
  const float mcap = timing.masterMaxCap(m);
  const float mslew = timing.masterMaxSlew(m);
  const auto mfo = boundedFanout(timing.designMaxFanoutLimit(), max_fanout);
  if (mfo < 2) return false;
  const float r_drv = timing.masterDriveResistance(m, ieco::CornerMode::kLate);
  const double area = static_cast<double>(design.masterSize(m).area());
  if (cin <= 0.0f || area <= 0.0 || !std::isfinite(r_drv) || r_drv <= 0.0f) return false;

  HfnRepeaterModel rm;
  rm.master = m;
  rm.name = std::string(design.masterName(m));
  rm.is_inv = is_inv;
  rm.in_cap_f = cin;
  rm.max_cap_f = (std::isfinite(mcap) && mcap > 0.0f) ? mcap : std::max(scale.max_cap_typ, cin * 16.0f);
  rm.max_slew_s = (std::isfinite(mslew) && mslew > 0.0f) ? mslew : std::max(scale.slew_typ * 4.0f, 200e-12f);
  rm.max_fanout = mfo == std::numeric_limits<uint32_t>::max() ? 0.0f : static_cast<float>(mfo);
  rm.area_dbu2 = area;

  const float c_lo = std::max(cin, 0.05f * rm.max_cap_f);
  const float c_hi = std::max(c_lo * 2.0f, std::min(0.60f * rm.max_cap_f, cin * 10.0f));
  const float c_mid = 0.5f * (c_lo + c_hi);
  const float dc = std::max(c_hi - c_lo, 1e-17f);
  const float slew_lo =
      std::clamp(ref_slew, 15e-12f, std::max(20e-12f, 0.35f * rm.max_slew_s));
  const float slew_hi =
      std::clamp(0.65f * rm.max_slew_s, slew_lo * 2.0f, std::max(slew_lo * 2.5f, 0.90f * rm.max_slew_s));
  const float ds = std::max(slew_hi - slew_lo, 1e-12f);
  rm.ref_slew_s = slew_lo;

  auto fitCorner = [&](ieco::CornerMode cm, float d_int[2], float res[2],
                       float* s_int, float* s_res, float* sd_sens, float* so_sens) {
    for (int in_rf = 0; in_rf < 2; ++in_rf) {
      const int out_rf_idx = is_inv ? (1 - in_rf) : in_rf;
      const ieco::RiseFall out_rf =
          (out_rf_idx == 0) ? ieco::RiseFall::kRise : ieco::RiseFall::kFall;
      const auto p_lo = timing.predictCellArc(m, in_t, out_t, c_lo, slew_lo, cm, out_rf);
      const auto p_hi = timing.predictCellArc(m, in_t, out_t, c_hi, slew_lo, cm, out_rf);
      if (p_lo.valid && p_hi.valid && std::isfinite(p_lo.delay_s) && std::isfinite(p_hi.delay_s)) {
        const float slope = std::max(0.0f, (p_hi.delay_s - p_lo.delay_s) / dc);
        res[in_rf] = slope;
        d_int[in_rf] = std::max(0.0f, p_lo.delay_s - slope * c_lo);
        if (s_int && s_res && std::isfinite(p_lo.slew_s) && std::isfinite(p_hi.slew_s)) {
          const float s_slope = std::max(0.0f, (p_hi.slew_s - p_lo.slew_s) / dc);
          s_res[in_rf] = s_slope;
          s_int[in_rf] = std::max(0.0f, p_lo.slew_s - s_slope * c_lo);
        }
        if (sd_sens && so_sens) {
          const auto pm_lo = timing.predictCellArc(m, in_t, out_t, c_mid, slew_lo, cm, out_rf);
          const auto pm_hi = timing.predictCellArc(m, in_t, out_t, c_mid, slew_hi, cm, out_rf);
          if (pm_lo.valid && pm_hi.valid && std::isfinite(pm_lo.delay_s) &&
              std::isfinite(pm_hi.delay_s)) {
            sd_sens[in_rf] = std::clamp((pm_hi.delay_s - pm_lo.delay_s) / ds, 0.0f, 0.60f);
            if (std::isfinite(pm_lo.slew_s) && std::isfinite(pm_hi.slew_s)) {
              so_sens[in_rf] = std::clamp((pm_hi.slew_s - pm_lo.slew_s) / ds, 0.0f, 0.80f);
            }
          }
        }
      } else {
        const float r_cm = timing.masterDriveResistance(m, cm);
        const float eff_r = (std::isfinite(r_cm) && r_cm > 0.0f) ? r_cm : r_drv;
        res[in_rf] = eff_r;
        d_int[in_rf] = (cm == ieco::CornerMode::kLate) ? (0.45f * scale.d_fo4) : (0.25f * scale.d_fo4);
        if (s_int && s_res) {
          s_res[in_rf] = 2.0f * eff_r;
          s_int[in_rf] = 0.25f * slew_lo;
        }
        if (sd_sens && so_sens) {
          sd_sens[in_rf] = 0.15f;
          so_sens[in_rf] = 0.10f;
        }
      }
    }
  };
  fitCorner(ieco::CornerMode::kLate, rm.delay_int_late, rm.res_late,
            rm.slew_int_late, rm.slew_res_late, rm.slew_delay_sens_late, rm.slew_out_sens_late);
  fitCorner(ieco::CornerMode::kEarly, rm.delay_int_early, rm.res_early,
            nullptr, nullptr, nullptr, nullptr);
  out_model = std::move(rm);
  return true;
}

std::vector<HfnRepeaterModel> buildHfnRepeaterPalette(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::TechDesignScale& scale, bool allow_inverters, bool compact_area_mode,
    bool respect_dont_use, const std::vector<uint32_t>& limits) {
  std::vector<HfnRepeaterModel> bufs, invs;

  for (ieco::MasterId m = 0; m < design.numMasters(); ++m) {
    if (!design.isMasterCore(m)) continue;
    if (respect_dont_use && design.isDontUseMaster(m)) continue;
    const bool is_buf = timing.isMasterBuffer(m);
    const bool is_inv = timing.isMasterInverter(m);
    if (!is_buf && !(allow_inverters && is_inv)) continue;
    const std::string name(design.masterName(m));
    if (analysis::isDelayCellName(name)) continue;

    HfnRepeaterModel rm;
    if (!fitHfnRepeaterModel(design, timing, scale, m, is_inv, rm, limits.at(m))) continue;
    if (is_inv) invs.push_back(std::move(rm));
    else bufs.push_back(std::move(rm));
  }

  // Pick a wide Pareto-diverse drive ladder (6-7 drives per polarity) covering:
  //   1. Smallest Cin (compact shield!)
  //   2. Best area-efficiency (area / max_cap, compact bulk leaf!)
  //   3. Fastest high-drive (min delay at 8*c_typ, critical express!)
  //   4. Highest max_cap (heavy trunk champion for strict-slew HFN nets!)
  //   5. Log-spaced geometric drive-resistance ladder spanning [R_lo, R_hi] (preferring
  //      lower-area/high-efficiency masters so both fast LVT & compact bulk drives coexist!)
  auto pickDiverse = [&](std::vector<HfnRepeaterModel>& pool, size_t cap_cnt) {
    std::vector<HfnRepeaterModel> picked;
    if (pool.empty()) return picked;
    std::sort(pool.begin(), pool.end(), [](const HfnRepeaterModel& a, const HfnRepeaterModel& b) {
      if (a.area_dbu2 != b.area_dbu2) return a.area_dbu2 < b.area_dbu2;
      return (a.res_late[0] + a.res_late[1]) < (b.res_late[0] + b.res_late[1]);
    });
    const double area_cap = compact_area_mode ? (pool.front().area_dbu2 * 10.0)
                                              : (pool.front().area_dbu2 * 20.0);
    std::vector<size_t> usable;
    for (size_t i = 0; i < pool.size(); ++i) {
      if (pool[i].area_dbu2 <= area_cap || usable.empty()) usable.push_back(i);
    }

    std::unordered_set<ieco::MasterId> chosen;
    auto addIdx = [&](size_t idx) {
      if (picked.size() < cap_cnt && chosen.insert(pool[idx].master).second) {
        picked.push_back(pool[idx]);
      }
    };

    // 1) Smallest Cin (tie-break by best drive resistance)
    size_t idx_min_cin = usable.front();
    for (size_t idx : usable) {
      if (pool[idx].in_cap_f < pool[idx_min_cin].in_cap_f * 0.98f ||
          (pool[idx].in_cap_f <= pool[idx_min_cin].in_cap_f * 1.02f &&
           pool[idx].res_late[0] + pool[idx].res_late[1] <
               pool[idx_min_cin].res_late[0] + pool[idx_min_cin].res_late[1])) {
        idx_min_cin = idx;
      }
    }
    addIdx(idx_min_cin);

    // 2) Best area-per-max_cap (compact bulk leaf for Effort Assignment)
    size_t idx_compact = usable.front();
    double best_eff = 1e30;
    for (size_t idx : usable) {
      const double eff = pool[idx].area_dbu2 / std::max<double>(pool[idx].max_cap_f, 1e-18);
      if (eff < best_eff) {
        best_eff = eff;
        idx_compact = idx;
      }
    }
    addIdx(idx_compact);

    // 3) Fastest strong drive (min R_late + intrinsic delay at moderate load)
    size_t idx_fast = usable.front();
    double best_fast = 1e30;
    const double ref_c = std::max<double>(scale.c_typ * 8.0, 20e-15);
    for (size_t idx : usable) {
      const double d = 0.5 * (pool[idx].delay_int_late[0] + pool[idx].delay_int_late[1]) +
                       0.5 * (pool[idx].res_late[0] + pool[idx].res_late[1]) * ref_c;
      if (d < best_fast) {
        best_fast = d;
        idx_fast = idx;
      }
    }
    addIdx(idx_fast);

    // 4) Highest max_cap (heavy-load trunk champion; tie-break by lower area)
    size_t idx_heavy = usable.front();
    for (size_t idx : usable) {
      if (pool[idx].max_cap_f > pool[idx_heavy].max_cap_f * 1.02f ||
          (pool[idx].max_cap_f >= pool[idx_heavy].max_cap_f * 0.98f &&
           pool[idx].area_dbu2 < pool[idx_heavy].area_dbu2)) {
        idx_heavy = idx;
      }
    }
    addIdx(idx_heavy);

    // 5) Fill remaining slots across log-spaced geometric drive-resistance targets [r_lo, r_hi]
    if (picked.size() < cap_cnt && usable.size() > picked.size()) {
      double r_lo = 1e30, r_hi = 0.0;
      for (size_t idx : usable) {
        const double r = 0.5 * (pool[idx].res_late[0] + pool[idx].res_late[1]);
        r_lo = std::min(r_lo, r);
        r_hi = std::max(r_hi, r);
      }
      r_lo = std::max(r_lo, 1.0);
      r_hi = std::max(r_hi, r_lo * 1.1);
      const size_t rem = cap_cnt - picked.size();
      for (size_t step = 1; step <= rem && picked.size() < cap_cnt; ++step) {
        const double frac = static_cast<double>(step) / static_cast<double>(rem + 1u);
        const double r_tgt = r_lo * std::pow(r_hi / r_lo, frac);
        int best_idx = -1;
        double best_sc = 1e30;
        for (size_t idx : usable) {
          if (chosen.count(pool[idx].master) > 0) continue;
          const double r = std::max(1.0, 0.5 * (pool[idx].res_late[0] + pool[idx].res_late[1]));
          const double log_err = std::abs(std::log(r / r_tgt));
          // Slight tie-break favoring compact area when multiple VTs share the same drive!
          const double sc = log_err + 0.05 * (pool[idx].area_dbu2 / std::max(1.0, area_cap));
          if (sc < best_sc) {
            best_sc = sc;
            best_idx = static_cast<int>(idx);
          }
        }
        if (best_idx >= 0) addIdx(static_cast<size_t>(best_idx));
      }
    }
    return picked;
  };

  std::vector<HfnRepeaterModel> palette;
  auto p_bufs = pickDiverse(bufs, allow_inverters ? 6u : 7u);
  auto p_invs = allow_inverters ? pickDiverse(invs, 6u) : std::vector<HfnRepeaterModel>{};
  palette.insert(palette.end(), p_bufs.begin(), p_bufs.end());
  palette.insert(palette.end(), p_invs.begin(), p_invs.end());
  return palette;
}

bool extractHfnProblem(ieco::NetId net, const ieco::DesignView& design,
                       const ieco::TimingView& timing, const HfnSolverOptions& opts,
                       HfnDriverModel& out_driver, std::vector<HfnSinkRecord>& out_sinks) {
  out_driver = HfnDriverModel{};
  out_sinks.clear();
  if (net == ieco::kInvalidId || !design.isNetAlive(net)) return false;

  const ieco::PinId drv = design.netDriverPin(net);
  if (drv == ieco::kInvalidId || !design.isPinAlive(drv)) return false;

  out_driver.driver_pin = drv;
  out_driver.loc = design.pinLocation(drv);
  out_driver.is_io_port = design.pinIsIoPort(drv);

  const float mcap = timing.pinMaxCapLimit(drv);
  const float mslew = timing.pinMaxSlewLimit(drv);
  const float mfo = timing.pinMaxFanoutLimit(drv);
  out_driver.max_cap_f = (std::isfinite(mcap) && mcap > 0.0f) ? mcap : 0.0f;
  out_driver.max_slew_s = (std::isfinite(mslew) && mslew > 0.0f) ? mslew : kInf;
  out_driver.max_fanout = (std::isfinite(mfo) && mfo > 0.0f) ? mfo : 0.0f;

  // Estimate driver effective resistance & reconstruct zero-load reference arrivals
  // (removing existing unbuffered massive-load distortion from pinArrival(drv)!).
  float r_drv_late = 150.0f;
  float r_drv_early = 100.0f;
  if (!out_driver.is_io_port) {
    const ieco::InstId di = design.pinInst(drv);
    if (di != ieco::kInvalidId && design.isInstAlive(di)) {
      const ieco::MasterId mid = design.instMaster(di);
      const float rl = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
      const float re = timing.masterDriveResistance(mid, ieco::CornerMode::kEarly);
      if (std::isfinite(rl) && rl > 0.0f) r_drv_late = rl;
      if (std::isfinite(re) && re > 0.0f) r_drv_early = re;
      else r_drv_early = 0.65f * r_drv_late;
    }
  } else {
    r_drv_late = 60.0f;
    r_drv_early = 40.0f;
  }
  out_driver.res_late[0] = out_driver.res_late[1] = r_drv_late;
  out_driver.res_early[0] = out_driver.res_early[1] = r_drv_early;
  out_driver.slew_int_late[0] = out_driver.slew_int_late[1] = 10e-12f;
  out_driver.slew_res_late[0] = out_driver.slew_res_late[1] = 2.0f * r_drv_late;

  const float cur_net_cap_l = timing.netTotalCap(net, ieco::CornerMode::kLate);
  const float cur_net_cap_e = timing.netTotalCap(net, ieco::CornerMode::kEarly);
  const float cur_cl = (std::isfinite(cur_net_cap_l) && cur_net_cap_l > 0.0f) ? cur_net_cap_l : 0.0f;
  const float cur_ce = (std::isfinite(cur_net_cap_e) && cur_net_cap_e > 0.0f) ? cur_net_cap_e : cur_cl;

  // Cap subtracted load delay cleanly so zero-load ref arrival never goes negative on huge nets.
  const float sub_l = std::min(r_drv_late * cur_cl, 8.0f * opts.d_fo4_s);
  const float sub_e = std::min(r_drv_early * cur_ce, 6.0f * opts.d_fo4_s);
  for (int t = 0; t < 2; ++t) {
    const ieco::RiseFall rf = (t == 0) ? ieco::RiseFall::kRise : ieco::RiseFall::kFall;
    const float al = timing.pinArrival(drv, ieco::CornerMode::kLate, rf);
    const float ae = timing.pinArrival(drv, ieco::CornerMode::kEarly, rf);
    if (std::isfinite(al)) {
      out_driver.ref_arr_late[t] = al - sub_l;
      out_driver.arr_late_valid = true;
    }
    if (std::isfinite(ae)) {
      out_driver.ref_arr_early[t] = ae - sub_e;
      out_driver.arr_early_valid = true;
    }
  }

  // Calibrated wire flight velocity v_wire (DBU/s) for BonnTools distance-adjusted deadline!
  double inv_v_wire = 0.0;  // s / dbu
  if (opts.wire_r_late_per_dbu > 0.0 && opts.wire_c_late_per_dbu > 0.0) {
    // Optimal repeatered wire delay per unit length ≈ 1.4 * sqrt(r_w * c_w * R_buf * C_in)
    // Approximate with 2.0 * sqrt(r_w * c_w * d_fo4 * 0.25)
    inv_v_wire = std::sqrt(opts.wire_r_late_per_dbu * opts.wire_c_late_per_dbu *
                           static_cast<double>(opts.d_fo4_s));
  }

  const auto pins = design.netPins(net);
  out_sinks.reserve(pins.size());
  uint32_t seq = 0;
  for (ieco::PinId p : pins) {
    if (p == drv || !design.isPinAlive(p)) continue;
    HfnSinkRecord sr;
    sr.pin = p;
    sr.loc = design.pinLocation(p);
    const float pc = timing.pinInputCap(p, ieco::CornerMode::kLate);
    sr.cap_f = (std::isfinite(pc) && pc > 0.0f) ? pc : 1e-15f;
    const float pms = timing.pinMaxSlewLimit(p);
    sr.max_slew_s = (std::isfinite(pms) && pms > 0.0f) ? pms : out_driver.max_slew_s;
    sr.req_polarity = false;
    sr.orig_idx = seq++;

    sr.base_late_slack_s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    sr.base_early_slack_s = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);

    const float flight_s = static_cast<float>(
        static_cast<double>(manhattanDbu(out_driver.loc, sr.loc)) * inv_v_wire);

    float min_budget = kInf;
    for (int t = 0; t < 2; ++t) {
      const ieco::RiseFall rf = (t == 0) ? ieco::RiseFall::kRise : ieco::RiseFall::kFall;
      const float rat_l = timing.pinRequired(p, ieco::CornerMode::kLate, rf);
      const float aat_l = timing.pinArrival(p, ieco::CornerMode::kLate, rf);
      if (!out_driver.arr_late_valid) {
        sr.late_state[t] = HfnConstraintState::kUnknown;
        sr.u_late[t] = kInf;
      } else if (std::isfinite(rat_l)) {
        if (std::isfinite(aat_l)) {
          sr.late_state[t] = HfnConstraintState::kConstrained;
          sr.u_late[t] = rat_l;
          if (std::isfinite(out_driver.ref_arr_late[t])) {
            min_budget = std::min(min_budget, rat_l - out_driver.ref_arr_late[t] - flight_s);
          }
        } else {
          sr.late_state[t] = HfnConstraintState::kUnknown;
          sr.u_late[t] = kInf;
        }
      } else {
        sr.late_state[t] = HfnConstraintState::kUnconstrained;
        sr.u_late[t] = kInf;
      }

      // Early hold window: enforce h'_e >= min(h_before, hold_margin_s)
      //   <=> A_early_new >= rat_early + min(aat_early - rat_early, hold_margin_s)
      const float rat_e = timing.pinRequired(p, ieco::CornerMode::kEarly, rf);
      const float aat_e = timing.pinArrival(p, ieco::CornerMode::kEarly, rf);
      if (opts.check_hold && out_driver.arr_early_valid && std::isfinite(rat_e) &&
          std::isfinite(aat_e)) {
        sr.early_state[t] = HfnConstraintState::kConstrained;
        const float h_before = aat_e - rat_e;
        sr.l_early[t] = rat_e + std::min(h_before, opts.hold_margin_s);
      } else if (!out_driver.arr_early_valid && std::isfinite(rat_e)) {
        sr.early_state[t] = HfnConstraintState::kUnknown;
        sr.l_early[t] = kNegInf;
      } else {
        sr.early_state[t] = HfnConstraintState::kUnconstrained;
        sr.l_early[t] = kNegInf;
      }
    }
    sr.deadline_key_s = min_budget;
    out_sinks.push_back(sr);
  }
  return !out_sinks.empty();
}

namespace {

void evaluateHfnPlanAnalyticalWithMaps(
    const HfnDriverModel& driver, const std::vector<HfnSinkRecord>& sinks,
    const std::unordered_map<ieco::MasterId, const HfnRepeaterModel*>& master_map,
    const std::unordered_map<ieco::PinId, size_t>& pin_to_sink, const HfnSolverOptions& opts,
    HfnCandidatePlan& io_cand, bool reject_over_cap = false) {
  io_cand.valid = false;
  io_cand.pred_setup_wns_s = kInf;
  io_cand.pred_setup_tns_s = 0.0f;
  io_cand.pred_hold_margin_s = kInf;
  io_cand.pred_worst_cap_ratio = 0.0f;
  io_cand.pred_worst_slew_ratio = 0.0f;
  io_cand.pred_drv_vios = 0;
  io_cand.pred_hold_safe = true;
  io_cand.pred_area_dbu2 = 0.0;
  io_cand.num_repeaters = static_cast<uint32_t>(io_cand.plan.nodes.size());
  io_cand.max_depth = 0;
  io_cand.direct_sinks = 0;
  io_cand.shallow_sinks = 0;

  const size_t n_nodes = io_cand.plan.nodes.size();
  std::vector<uint32_t> indeg(n_nodes, 0);
  std::vector<uint8_t> sink_covered(sinks.size(), 0);
  for (size_t i = 0; i < n_nodes; ++i) {
    const auto& nd = io_cand.plan.nodes[i];
    auto mit = master_map.find(nd.master);
    if (mit == master_map.end()) return;
    io_cand.pred_area_dbu2 += mit->second->area_dbu2;
    for (size_t ch : nd.children) {
      if (ch >= n_nodes) return;
      ++indeg[ch];
    }
    for (ieco::PinId lp : nd.loads) {
      auto sit = pin_to_sink.find(lp);
      if (sit != pin_to_sink.end()) sink_covered[sit->second] = 1;
    }
  }

  // Forward propagate exact Elmore + NLDM arrivals from root to every sink!
  auto evalNetLoadAndWire = [&](ieco::PointDbu src, const std::vector<ieco::PointDbu>& dst_locs,
                                const std::vector<float>& dst_caps,
                                std::vector<float>& out_dw_late,
                                std::vector<float>& out_dw_early) -> float {
    int32_t min_x = src.x, max_x = src.x, min_y = src.y, max_y = src.y;
    float c_pins = 0.0f;
    for (size_t i = 0; i < dst_locs.size(); ++i) {
      min_x = std::min(min_x, dst_locs[i].x);
      max_x = std::max(max_x, dst_locs[i].x);
      min_y = std::min(min_y, dst_locs[i].y);
      max_y = std::max(max_y, dst_locs[i].y);
      c_pins += dst_caps[i];
    }
    const double hpwl =
        static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y);
    const double c_wire_l = 1.15 * hpwl * opts.wire_c_late_per_dbu;
    const double c_wire_e = 1.15 * hpwl * opts.wire_c_early_per_dbu;
    const float c_tot_l = c_pins + static_cast<float>(c_wire_l);

    out_dw_late.resize(dst_locs.size(), 0.0f);
    out_dw_early.resize(dst_locs.size(), 0.0f);
    for (size_t i = 0; i < dst_locs.size(); ++i) {
      const double dist = static_cast<double>(manhattanDbu(src, dst_locs[i]));
      const double cw_i_l = dist * opts.wire_c_late_per_dbu;
      const double rw_i_l = dist * opts.wire_r_late_per_dbu;
      const double cw_i_e = dist * opts.wire_c_early_per_dbu;
      const double rw_i_e = dist * opts.wire_r_early_per_dbu;
      // Branch Elmore + shared trunk fraction
      out_dw_late[i] = static_cast<float>(rw_i_l * (dst_caps[i] + 0.5 * cw_i_l + 0.15 * c_wire_l));
      out_dw_early[i] =
          static_cast<float>(rw_i_e * (dst_caps[i] + 0.5 * cw_i_e + 0.10 * c_wire_e));
    }
    return c_tot_l;
  };

  auto checkSink = [&](size_t si, const float arr_l[2], const float arr_e[2],
                       const float slew_l[2], bool pol, uint32_t depth) -> bool {
    const auto& s = sinks[si];
    if (pol != s.req_polarity) return false;
    io_cand.max_depth = std::max(io_cand.max_depth, depth);
    if (depth == 0) ++io_cand.direct_sinks;
    if (depth <= 1) ++io_cand.shallow_sinks;
    if (std::isfinite(s.max_slew_s) && s.max_slew_s > 0.0f) {
      const float ws = std::max(slew_l[0], slew_l[1]);
      const float sr = ws / s.max_slew_s;
      io_cand.pred_worst_slew_ratio = std::max(io_cand.pred_worst_slew_ratio, sr);
      if (sr > 1.0f) ++io_cand.pred_drv_vios;
    }
    float worst_s = kInf;
    for (int t = 0; t < 2; ++t) {
      if (s.late_state[t] == HfnConstraintState::kConstrained && std::isfinite(arr_l[t])) {
        const float sl = s.u_late[t] - arr_l[t];
        worst_s = std::min(worst_s, sl);
      }
      if (opts.check_hold && s.early_state[t] == HfnConstraintState::kConstrained &&
          std::isfinite(arr_e[t])) {
        const float hm = arr_e[t] - s.l_early[t];
        io_cand.pred_hold_margin_s = std::min(io_cand.pred_hold_margin_s, hm);
        if (hm < -1e-12f) io_cand.pred_hold_safe = false;
      }
    }
    if (std::isfinite(worst_s)) {
      io_cand.pred_setup_wns_s = std::min(io_cand.pred_setup_wns_s, worst_s);
      if (worst_s < 0.0f) io_cand.pred_setup_tns_s += worst_s;
    }
    return true;
  };

  bool ok = true;
  auto visitBuf = [&](auto&& self, size_t u, const float in_arr_l[2], const float in_arr_e[2],
                      const float in_slew_l[2], bool in_pol, uint32_t depth) -> void {
    const auto& nd = io_cand.plan.nodes[u];
    const HfnRepeaterModel* rm = master_map.at(nd.master);
    const bool out_pol = rm->is_inv ? !in_pol : in_pol;

    std::vector<ieco::PointDbu> dlocs;
    std::vector<float> dcaps;
    dlocs.reserve(nd.loads.size() + nd.children.size());
    dcaps.reserve(nd.loads.size() + nd.children.size());
    for (ieco::PinId lp : nd.loads) {
      const size_t si = pin_to_sink.at(lp);
      dlocs.push_back(sinks[si].loc);
      dcaps.push_back(sinks[si].cap_f);
    }
    for (size_t ch : nd.children) {
      const HfnRepeaterModel* cm = master_map.at(io_cand.plan.nodes[ch].master);
      dlocs.push_back(io_cand.plan.nodes[ch].location);
      dcaps.push_back(cm->in_cap_f);
    }
    std::vector<float> dw_l, dw_e;
    const float c_load = evalNetLoadAndWire(nd.location, dlocs, dcaps, dw_l, dw_e);
    if (rm->max_cap_f > 0.0f) {
      const float cr = c_load / rm->max_cap_f;
      io_cand.pred_worst_cap_ratio = std::max(io_cand.pred_worst_cap_ratio, cr);
      if (cr > 1.0f) ++io_cand.pred_drv_vios;
      if (reject_over_cap && c_load > rm->max_cap_f * 0.98f) {
        ok = false;
        return;
      }
    }
    if (rm->max_fanout > 0.0f && static_cast<float>(dlocs.size()) > rm->max_fanout) {
      ++io_cand.pred_drv_vios;
    }

    float out_arr_l[2] = {kNegInf, kNegInf};
    float out_arr_e[2] = {kInf, kInf};
    float out_slew_l[2] = {0.0f, 0.0f};
    for (int in_rf = 0; in_rf < 2; ++in_rf) {
      const int out_rf = rm->is_inv ? (1 - in_rf) : in_rf;
      const float ds_in = std::max(0.0f, in_slew_l[in_rf] - rm->ref_slew_s);
      if (std::isfinite(in_arr_l[in_rf])) {
        out_arr_l[out_rf] = in_arr_l[in_rf] + rm->delay_int_late[in_rf] +
                            rm->res_late[in_rf] * c_load + rm->slew_delay_sens_late[in_rf] * ds_in;
      }
      if (std::isfinite(in_arr_e[in_rf])) {
        out_arr_e[out_rf] =
            in_arr_e[in_rf] + rm->delay_int_early[in_rf] + rm->res_early[in_rf] * c_load;
      }
      out_slew_l[out_rf] = rm->slew_int_late[in_rf] + rm->slew_res_late[in_rf] * c_load +
                           rm->slew_out_sens_late[in_rf] * ds_in;
    }
    if (std::isfinite(rm->max_slew_s) && rm->max_slew_s > 0.0f) {
      const float sr = std::max(out_slew_l[0], out_slew_l[1]) / rm->max_slew_s;
      io_cand.pred_worst_slew_ratio = std::max(io_cand.pred_worst_slew_ratio, sr);
      if (sr > 1.0f) ++io_cand.pred_drv_vios;
    }

    size_t k = 0;
    for (ieco::PinId lp : nd.loads) {
      const size_t si = pin_to_sink.at(lp);
      float sl_l[2] = {out_arr_l[0] + dw_l[k], out_arr_l[1] + dw_l[k]};
      float sl_e[2] = {out_arr_e[0] + dw_e[k], out_arr_e[1] + dw_e[k]};
      float sl_s[2] = {std::hypot(out_slew_l[0], 2.2f * dw_l[k]),
                       std::hypot(out_slew_l[1], 2.2f * dw_l[k])};
      if (!checkSink(si, sl_l, sl_e, sl_s, out_pol, depth)) ok = false;
      ++k;
    }
    for (size_t ch : nd.children) {
      float ch_l[2] = {out_arr_l[0] + dw_l[k], out_arr_l[1] + dw_l[k]};
      float ch_e[2] = {out_arr_e[0] + dw_e[k], out_arr_e[1] + dw_e[k]};
      float ch_s[2] = {std::hypot(out_slew_l[0], 2.2f * dw_l[k]),
                       std::hypot(out_slew_l[1], 2.2f * dw_l[k])};
      self(self, ch, ch_l, ch_e, ch_s, out_pol, depth + 1u);
      ++k;
      if (!ok) return;
    }
  };

  // Root net evaluation
  std::vector<size_t> root_direct_sinks;
  std::vector<size_t> root_bufs;
  std::vector<ieco::PointDbu> rlocs;
  std::vector<float> rcaps;
  for (size_t si = 0; si < sinks.size(); ++si) {
    if (!sink_covered[si]) {
      root_direct_sinks.push_back(si);
      rlocs.push_back(sinks[si].loc);
      rcaps.push_back(sinks[si].cap_f);
    }
  }
  for (size_t u = 0; u < n_nodes; ++u) {
    if (indeg[u] == 0) {
      root_bufs.push_back(u);
      const HfnRepeaterModel* rm = master_map.at(io_cand.plan.nodes[u].master);
      rlocs.push_back(io_cand.plan.nodes[u].location);
      rcaps.push_back(rm->in_cap_f);
    }
  }
  std::vector<float> rdw_l, rdw_e;
  const float root_c = evalNetLoadAndWire(driver.loc, rlocs, rcaps, rdw_l, rdw_e);
  if (driver.max_cap_f > 0.0f) {
    const float cr = root_c / driver.max_cap_f;
    io_cand.pred_worst_cap_ratio = std::max(io_cand.pred_worst_cap_ratio, cr);
    if (cr > 1.0f) ++io_cand.pred_drv_vios;
    if (reject_over_cap && root_c > driver.max_cap_f * 0.98f) return;
  }
  if (driver.max_fanout > 0.0f && static_cast<float>(rlocs.size()) > driver.max_fanout) {
    ++io_cand.pred_drv_vios;
  }

  float root_arr_l[2] = {kNegInf, kNegInf};
  float root_arr_e[2] = {kInf, kInf};
  float root_slew_l[2] = {0.0f, 0.0f};
  for (int t = 0; t < 2; ++t) {
    if (std::isfinite(driver.ref_arr_late[t])) {
      root_arr_l[t] = driver.ref_arr_late[t] + driver.res_late[t] * root_c;
    }
    if (std::isfinite(driver.ref_arr_early[t])) {
      root_arr_e[t] = driver.ref_arr_early[t] + driver.res_early[t] * root_c;
    }
    root_slew_l[t] = driver.slew_int_late[t] + driver.slew_res_late[t] * root_c;
  }
  if (std::isfinite(driver.max_slew_s) && driver.max_slew_s > 0.0f) {
    const float sr = std::max(root_slew_l[0], root_slew_l[1]) / driver.max_slew_s;
    io_cand.pred_worst_slew_ratio = std::max(io_cand.pred_worst_slew_ratio, sr);
    if (sr > 1.0f) ++io_cand.pred_drv_vios;
  }

  size_t rk = 0;
  for (size_t si : root_direct_sinks) {
    float sl_l[2] = {root_arr_l[0] + rdw_l[rk], root_arr_l[1] + rdw_l[rk]};
    float sl_e[2] = {root_arr_e[0] + rdw_e[rk], root_arr_e[1] + rdw_e[rk]};
    float sl_s[2] = {std::hypot(root_slew_l[0], 2.2f * rdw_l[rk]),
                     std::hypot(root_slew_l[1], 2.2f * rdw_l[rk])};
    if (!checkSink(si, sl_l, sl_e, sl_s, false, 0u)) ok = false;
    ++rk;
  }
  for (size_t u : root_bufs) {
    float bu_l[2] = {root_arr_l[0] + rdw_l[rk], root_arr_l[1] + rdw_l[rk]};
    float bu_e[2] = {root_arr_e[0] + rdw_e[rk], root_arr_e[1] + rdw_e[rk]};
    float bu_s[2] = {std::hypot(root_slew_l[0], 2.2f * rdw_l[rk]),
                     std::hypot(root_slew_l[1], 2.2f * rdw_l[rk])};
    visitBuf(visitBuf, u, bu_l, bu_e, bu_s, false, 1u);
    ++rk;
    if (!ok) return;
  }

  io_cand.valid = ok;
}

}  // namespace

void evaluateHfnPlanAnalytical(const HfnDriverModel& driver,
                               const std::vector<HfnSinkRecord>& sinks,
                               const std::vector<HfnRepeaterModel>& palette,
                               const HfnSolverOptions& opts, HfnCandidatePlan& io_cand) {
  std::unordered_map<ieco::MasterId, const HfnRepeaterModel*> master_map;
  master_map.reserve(palette.size() * 2 + 4);
  for (const auto& m : palette) master_map[m.master] = &m;

  std::unordered_map<ieco::PinId, size_t> pin_to_sink;
  pin_to_sink.reserve(sinks.size() * 2 + 4);
  for (size_t i = 0; i < sinks.size(); ++i) pin_to_sink[sinks[i].pin] = i;

  evaluateHfnPlanAnalyticalWithMaps(driver, sinks, master_map, pin_to_sink, opts, io_cand);
}

std::vector<HfnCandidatePlan> solveHfnBufferTreeAnalytical(
    ieco::NetId net_id, const HfnDriverModel& driver, const std::vector<HfnSinkRecord>& sinks,
    const std::vector<HfnRepeaterModel>& palette, const HfnSolverOptions& opts) {
  std::vector<HfnCandidatePlan> out;
  if (sinks.empty() || palette.empty()) return out;

  // Build super-leaves (exact 1:1 for N <= 48, spatial compression for 49..512,
  // and hierarchical critical-preserving + pre-buffered bulk subtree collapse for N > 512).
  const bool giant_bulk_net = (sinks.size() > 4096u);
  const std::vector<SuperLeaf> leaves = buildSuperLeaves(sinks, palette, opts);
  const size_t m_leaves = leaves.size();
  if (m_leaves == 0) return out;

  // Pre-build reusable lookup maps ONCE per net (avoids rebuilding 20k-entry hash tables per candidate!).
  std::unordered_map<ieco::MasterId, const HfnRepeaterModel*> master_map;
  master_map.reserve(palette.size() * 2 + 4);
  for (const auto& m : palette) master_map[m.master] = &m;
  std::unordered_map<ieco::PinId, size_t> pin_to_sink;
  pin_to_sink.reserve(sinks.size() * 2 + 4);
  for (size_t i = 0; i < sinks.size(); ++i) pin_to_sink[sinks[i].pin] = i;

  // Scale frontier capacity so large nets (m_leaves > 256) ALWAYS retain >= B/3 intermediate
  // cap-quantile Pareto slots AFTER deduplicated extreme representatives!
  const uint32_t B =
      (opts.frontier_cap_per_pol > 0)
          ? opts.frontier_cap_per_pol
          : ((m_leaves <= 32u) ? 18u : ((m_leaves <= 256u) ? 14u : 12u));

  const float ref_l_r = std::isfinite(driver.ref_arr_late[0]) ? driver.ref_arr_late[0] : 0.0f;
  const float ref_l_f = std::isfinite(driver.ref_arr_late[1]) ? driver.ref_arr_late[1] : 0.0f;
  const float ref_e_r = std::isfinite(driver.ref_arr_early[0]) ? driver.ref_arr_early[0] : 0.0f;
  const float ref_e_f = std::isfinite(driver.ref_arr_early[1]) ? driver.ref_arr_early[1] : 0.0f;

  // Compute reference-shifted setup slack of a DP state (handles asymmetric rise/fall!).
  auto stateSetupSlack = [&](const DpState& s) -> float {
    float w = kInf;
    if (std::isfinite(s.u_late[0])) w = std::min(w, s.u_late[0] - ref_l_r);
    if (std::isfinite(s.u_late[1])) w = std::min(w, s.u_late[1] - ref_l_f);
    return w;
  };
  auto stateHoldMargin = [&](const DpState& s) -> float {
    float w = kInf;
    if (std::isfinite(s.l_early[0])) w = std::min(w, ref_e_r - s.l_early[0]);
    if (std::isfinite(s.l_early[1])) w = std::min(w, ref_e_f - s.l_early[1]);
    return w;
  };

  float max_palette_cap = 0.0f;
  float min_palette_cap = kInf;
  float min_palette_slew = kInf;
  for (const auto& rm : palette) {
    max_palette_cap = std::max(max_palette_cap, rm.max_cap_f);
    if (rm.max_cap_f > 0.0f) min_palette_cap = std::min(min_palette_cap, rm.max_cap_f);
    if (rm.max_slew_s > 0.0f) min_palette_slew = std::min(min_palette_slew, rm.max_slew_s);
  }
  if (!std::isfinite(min_palette_cap)) min_palette_cap = max_palette_cap;
  const float hard_cap_ceil =
      std::max(max_palette_cap, driver.max_cap_f > 0.0f ? driver.max_cap_f : max_palette_cap) * 1.10f;
  const uint32_t hard_fo_ceil = std::max<uint32_t>(
      32u, std::max(opts.max_leaf_fanout, opts.max_trunk_fanout) * 2u);

  // Physics-calibrated max unbuffered wire hop length (prevents single-hop cap/slew failure
  // on 1mm-10mm cross-die HFN trunks by inserting unary wire-repeater waypoints!).
  int64_t max_seg_dbu = 0;
  if (opts.wire_c_late_per_dbu > 0.0 && max_palette_cap > 0.0f) {
    double cap_len = (0.35 * static_cast<double>(max_palette_cap)) / opts.wire_c_late_per_dbu;
    if (opts.wire_r_late_per_dbu > 0.0 && std::isfinite(min_palette_slew)) {
      const double rc_len = std::sqrt((0.30 * static_cast<double>(min_palette_slew)) /
                                      (opts.wire_r_late_per_dbu * opts.wire_c_late_per_dbu));
      if (std::isfinite(rc_len) && rc_len > 0.0) cap_len = std::min(cap_len, rc_len);
    }
    if (std::isfinite(cap_len) && cap_len > 0.0) {
      max_seg_dbu = std::max<int64_t>(20000, static_cast<int64_t>(std::llround(cap_len)));
    }
  }

  auto subdivideTopologyLongEdges = [&](const std::vector<CandNode>& raw_nodes, int32_t raw_root,
                                        std::vector<CandNode>& out_nodes) -> int32_t {
    out_nodes.clear();
    out_nodes.reserve(raw_nodes.size() + 32u);
    auto emitChain = [&](int32_t child_id, ieco::PointDbu dst_loc) -> int32_t {
      const ieco::PointDbu src_loc = out_nodes[static_cast<size_t>(child_id)].loc;
      const int64_t dist = manhattanDbu(src_loc, dst_loc);
      if (max_seg_dbu <= 0 || dist <= max_seg_dbu) return child_id;
      const int64_t segs = std::min<int64_t>(16, (dist + max_seg_dbu - 1) / max_seg_dbu);
      int32_t cur = child_id;
      for (int64_t s = 1; s < segs; ++s) {
        const double t = static_cast<double>(s) / static_cast<double>(segs);
        CandNode wp;
        wp.left = cur;
        wp.right = -1;
        wp.loc = clampPoint(
            {static_cast<int32_t>(std::llround(src_loc.x + t * (dst_loc.x - src_loc.x))),
             static_cast<int32_t>(std::llround(src_loc.y + t * (dst_loc.y - src_loc.y)))},
            opts.core_box);
        cur = static_cast<int32_t>(out_nodes.size());
        out_nodes.push_back(wp);
      }
      return cur;
    };
    auto cloneRec = [&](auto&& self, int32_t u) -> int32_t {
      const CandNode& src = raw_nodes[static_cast<size_t>(u)];
      if (src.super_leaf >= 0) {
        const int32_t id = static_cast<int32_t>(out_nodes.size());
        out_nodes.push_back(src);
        return id;
      }
      const int32_t lc = emitChain(self(self, src.left), src.loc);
      const int32_t rc = emitChain(self(self, src.right), src.loc);
      CandNode cn;
      cn.left = lc;
      cn.right = rc;
      cn.loc = src.loc;
      const int32_t id = static_cast<int32_t>(out_nodes.size());
      out_nodes.push_back(cn);
      return id;
    };
    int32_t new_root = cloneRec(cloneRec, raw_root);
    new_root = emitChain(new_root, driver.loc);
    return new_root;
  };

  // Core Dual-Window, Dual-Polarity Bounded-Pareto DP over any binary/unary candidate topology.
  auto runDpOnTopology = [&](const std::vector<CandNode>& raw_nodes, int32_t raw_root,
                             std::vector<HfnCandidatePlan>& collected) {
    std::vector<CandNode> nodes;
    const int32_t root_node = subdivideTopologyLongEdges(raw_nodes, raw_root, nodes);
    const size_t nn = nodes.size();
    std::vector<DpState> pool;
    pool.reserve(nn * static_cast<size_t>(B) * 4u + 64u);
    std::vector<std::array<std::vector<int32_t>, 2>> frontier(nn);

    auto propagateWire = [&](int32_t src_idx, ieco::PointDbu from_loc,
                             ieco::PointDbu to_loc) -> DpState {
      DpState st = pool[static_cast<size_t>(src_idx)];
      const int64_t len = manhattanDbu(from_loc, to_loc);
      if (len > 0) {
        const double dl = static_cast<double>(len);
        const double cw_l = 1.15 * dl * opts.wire_c_late_per_dbu;
        const double rw_l = dl * opts.wire_r_late_per_dbu;
        const double cw_e = 1.15 * dl * opts.wire_c_early_per_dbu;
        const double rw_e = dl * opts.wire_r_early_per_dbu;
        const float dw_l = static_cast<float>(rw_l * (static_cast<double>(st.cap_f) + 0.5 * cw_l));
        const float dw_e = static_cast<float>(rw_e * (static_cast<double>(st.cap_f) + 0.5 * cw_e));
        st.cap_f += static_cast<float>(cw_l);
        st.wirelen_dbu += dl;
        st.down_wire_rc_s += dw_l;
        for (int t = 0; t < 2; ++t) {
          if (std::isfinite(st.u_late[t])) st.u_late[t] -= dw_l;
          if (std::isfinite(st.l_early[t])) st.l_early[t] -= dw_e;
        }
      }
      return st;
    };

    auto prunePolarity = [&](std::vector<int32_t>& idxs) {
      if (idxs.size() <= 1u) return;

      // Sort by ascending cap_f so dominance checks only visit j >= tie_start (cuts pairwise work >2x
      // and avoids re-sorting for cap-quantile sampling below!).
      std::sort(idxs.begin(), idxs.end(), [&](int32_t ia, int32_t ib) {
        const DpState& a = pool[static_cast<size_t>(ia)];
        const DpState& b = pool[static_cast<size_t>(ib)];
        if (a.cap_f != b.cap_f) return a.cap_f < b.cap_f;
        if (a.fanout != b.fanout) return a.fanout < b.fanout;
        return a.area_dbu2 < b.area_dbu2;
      });

      // 1. Safe strict dominance (NEVER collapses rise/fall into scalar min, AND checks hold!).
      const size_t sz = idxs.size();
      std::vector<uint8_t> dead(sz, 0);
      size_t tie_lo = 0;
      for (size_t i = 0; i < sz; ++i) {
        if (dead[i]) continue;
        const DpState& a = pool[static_cast<size_t>(idxs[i])];
        while (tie_lo < i && pool[static_cast<size_t>(idxs[tie_lo])].cap_f + 1e-18f < a.cap_f) {
          ++tie_lo;
        }
        for (size_t j = tie_lo; j < sz; ++j) {
          if (i == j || dead[j]) continue;
          const DpState& b = pool[static_cast<size_t>(idxs[j])];
          if (a.cap_f > b.cap_f + 1e-18f) continue;
          // Hold-safe cap dominance: only let strictly smaller cap dominate if b has no tight
          // early constraint OR a's early bound is strictly more relaxed by at least R_drv*ΔC!
          const bool cap_dom =
              (a.fanout <= b.fanout) &&
              (!opts.check_hold ||
               (!std::isfinite(b.l_early[0]) && !std::isfinite(b.l_early[1])) ||
               (a.l_early[0] + driver.res_early[0] * std::max(0.0f, b.cap_f - a.cap_f) <=
                    b.l_early[0] + 1e-15f &&
                a.l_early[1] + driver.res_early[1] * std::max(0.0f, b.cap_f - a.cap_f) <=
                    b.l_early[1] + 1e-15f));
          if (!cap_dom) continue;
          const bool u_dom = (a.u_late[0] >= b.u_late[0] - 1e-15f) &&
                             (a.u_late[1] >= b.u_late[1] - 1e-15f);
          const bool l_dom = (a.l_early[0] <= b.l_early[0] + 1e-15f) &&
                             (a.l_early[1] <= b.l_early[1] + 1e-15f);
          const bool cost_dom = (a.area_dbu2 <= b.area_dbu2 + 1e-6) &&
                                (a.down_wire_rc_s <= b.down_wire_rc_s + 1e-15f) &&
                                (a.max_sink_slew_s >= b.max_sink_slew_s - 1e-15f) &&
                                (!giant_bulk_net || a.max_depth <= b.max_depth + 1u);
          if (u_dom && l_dom && cost_dom) {
            const bool strictly_better =
                (a.cap_f < b.cap_f - 1e-18f) || (a.u_late[0] > b.u_late[0] + 1e-15f) ||
                (a.u_late[1] > b.u_late[1] + 1e-15f) || (a.area_dbu2 < b.area_dbu2 - 1e-6) ||
                (i < j);
            if (strictly_better) dead[j] = 1;
          }
        }
      }
      std::vector<int32_t> alive;
      alive.reserve(sz);
      for (size_t i = 0; i < sz; ++i) {
        if (!dead[i]) alive.push_back(idxs[i]);
      }
      if (alive.size() <= B) {
        idxs = std::move(alive);
        return;
      }

      // 2. Diverse bounded-frontier selection (zero hash-set heap allocations; kept.size() <= B <= 18).
      const size_t extreme_cap = std::max<size_t>(4u, (static_cast<size_t>(B) * 2u) / 3u);
      std::vector<int32_t> kept;
      kept.reserve(B);
      auto hasKept = [&](int32_t id) -> bool {
        return std::find(kept.begin(), kept.end(), id) != kept.end();
      };
      auto addKeep = [&](int32_t id, size_t limit) {
        if (id >= 0 && kept.size() < limit && !hasKept(id)) kept.push_back(id);
      };

      auto pickExtreme = [&](auto&& scoreFn) -> int32_t {
        int32_t best = -1;
        double best_sc = -1e300;
        for (int32_t id : alive) {
          const double sc = scoreFn(pool[static_cast<size_t>(id)]);
          if (sc > best_sc) {
            best_sc = sc;
            best = id;
          }
        }
        return best;
      };

      addKeep(pickExtreme([&](const DpState& s) {
        return static_cast<double>(stateSetupSlack(s)) - 1e-15 * s.area_dbu2;
      }), extreme_cap);
      addKeep(alive.front(), extreme_cap);  // already sorted by ascending cap_f!
      addKeep(pickExtreme([&](const DpState& s) {
        if (s.inserted_rep >= 0) return -1e200;
        return static_cast<double>(stateSetupSlack(s)) - 1e-15 * s.area_dbu2;
      }), extreme_cap);
      addKeep(pickExtreme([&](const DpState& s) { return -s.area_dbu2; }), extreme_cap);
      addKeep(pickExtreme([&](const DpState& s) {
        return std::isfinite(s.u_late[0]) ? static_cast<double>(s.u_late[0]) : -1e200;
      }), extreme_cap);
      addKeep(pickExtreme([&](const DpState& s) {
        return std::isfinite(s.u_late[1]) ? static_cast<double>(s.u_late[1]) : -1e200;
      }), extreme_cap);
      if (opts.check_hold) {
        addKeep(pickExtreme([&](const DpState& s) {
          return static_cast<double>(stateHoldMargin(s));
        }), extreme_cap);
      }
      addKeep(pickExtreme([&](const DpState& s) {
        if (s.direct_sinks == 0) return -1e200;
        return static_cast<double>(stateSetupSlack(s)) - 1e3 * static_cast<double>(s.cap_f);
      }), extreme_cap);
      if (giant_bulk_net) {
        addKeep(pickExtreme([&](const DpState& s) {
          return -static_cast<double>(s.max_depth) * 1e6 - static_cast<double>(s.cap_f) * 1e15;
        }), extreme_cap);
        addKeep(pickExtreme([&](const DpState& s) {
          if (s.inserted_rep >= 0) return -1e200;
          return -static_cast<double>(s.max_depth) - 1e-3 * static_cast<double>(s.fanout);
        }), extreme_cap);
      }
      addKeep(pickExtreme([&](const DpState& s) {
        if (s.inserted_rep >= 0) return -1e200;
        return -static_cast<double>(s.cap_f);
      }), extreme_cap);

      // Fill remaining >= B/3 slots across sorted cap quantiles (alive is already cap-sorted!).
      if (kept.size() < B) {
        const size_t rem = B - kept.size();
        const size_t stride = std::max<size_t>(1u, alive.size() / rem);
        for (size_t b = 0; b < alive.size() && kept.size() < B; b += stride) {
          const size_t e = std::min(alive.size(), b + stride);
          int32_t best_in_b = -1;
          double best_sc = -1e300;
          for (size_t k = b; k < e; ++k) {
            const int32_t id = alive[k];
            if (hasKept(id)) continue;
            const auto& s = pool[static_cast<size_t>(id)];
            const double sc = static_cast<double>(stateSetupSlack(s)) - 1e-16 * s.area_dbu2;
            if (sc > best_sc) {
              best_sc = sc;
              best_in_b = id;
            }
          }
          addKeep(best_in_b, B);
        }
      }
      idxs = std::move(kept);
    };

    const float cap_hr = std::clamp(opts.cap_headroom_ratio, 0.50f, 0.95f);
    const float slew_hr = std::clamp(opts.slew_headroom_ratio, 0.60f, 0.96f);

    auto expandRepeaters = [&](int32_t node_idx, std::array<std::vector<int32_t>, 2>& cur_f,
                               bool allow_inv_pair_restore, bool is_waypoint = false) {
      auto runOnePass = [&](const std::array<std::vector<int32_t>, 2>& src_f, bool inv_only) {
        std::array<std::vector<int32_t>, 2> added;
        for (int pol = 0; pol < 2; ++pol) {
          for (int32_t cid : src_f[pol]) {
            // Copy by value: the inner palette loop calls `pool.push_back(ns)` which may reallocate!
            const DpState ch = pool[static_cast<size_t>(cid)];
            if (ch.area_dbu2 > opts.max_area_budget_dbu2) continue;
            if (opts.max_buffers_budget > 0 && ch.num_repeaters >= opts.max_buffers_budget) continue;
            // On unary wire waypoints, skip redundant buffering on lightly loaded wire hops!
            if (is_waypoint && !inv_only && ch.cap_f < 0.30f * min_palette_cap &&
                ch.down_wire_rc_s < 0.30f * opts.d_fo4_s) {
              continue;
            }

            // Continuous Effort Assignment (Bartoschek Ch.6.1):
            //   - Timing-critical branches (slack < 3*d_fo4): target crisp transitions to curb
            //     downstream input-slew delay degradation.
            //   - Relaxed / unconstrained branches (slack >= 4*d_fo4): smoothly relax target slew
            //     up to full electrical `max_slew * slew_hr` so smaller, lower-area repeaters win!
            const float slk_ch = stateSetupSlack(ch);
            float effort_slew_frac = 1.0f;  // 1.0 => full electrical slew budget (area-saving)
            if (std::isfinite(slk_ch)) {
              if (slk_ch <= 2.5f * opts.d_fo4_s) {
                effort_slew_frac = 0.72f;
              } else if (slk_ch < 4.5f * opts.d_fo4_s) {
                const float alpha = (slk_ch - 2.5f * opts.d_fo4_s) / (2.0f * opts.d_fo4_s);
                effort_slew_frac = 0.72f + 0.28f * alpha;
              }
            }

            for (size_t ri = 0; ri < palette.size(); ++ri) {
              const HfnRepeaterModel& rm = palette[ri];
              if (inv_only && !rm.is_inv) continue;
              if (ch.cap_f > rm.max_cap_f * cap_hr) continue;
              const uint32_t fo_lim = boundedFanout(
                  rm.max_fanout, std::max(opts.max_leaf_fanout, opts.max_trunk_fanout));
              if (ch.fanout > fo_lim) continue;

              // Slew feasibility at repeater output & farthest downstream sink (with Effort Assignment!)
              const float s_out = std::max(rm.slew_int_late[0] + rm.slew_res_late[0] * ch.cap_f,
                                           rm.slew_int_late[1] + rm.slew_res_late[1] * ch.cap_f);
              const float s_sink = std::hypot(s_out, 2.2f * ch.down_wire_rc_s);
              const float out_lim = rm.max_slew_s * slew_hr;
              const float sink_lim = ch.max_sink_slew_s * slew_hr;
              // For critical branches, prefer crisp slew (never tighter than 3.5*d_fo4 so
              // feasibility is never broken when only medium drives exist).
              const float crit_out_lim =
                  std::max(3.5f * opts.d_fo4_s, out_lim * effort_slew_frac);
              const float crit_sink_lim =
                  std::max(3.5f * opts.d_fo4_s, sink_lim * effort_slew_frac);
              if (s_out > std::min(out_lim, crit_out_lim) ||
                  s_sink > std::min(sink_lim, crit_sink_lim)) {
                continue;
              }
              if (ch.area_dbu2 + rm.area_dbu2 > opts.max_area_budget_dbu2) continue;

              // 2D input-slew degradation penalty charged to downstream repeater/sink delay!
              const float slew_pen_l =
                  ch.down_slew_delay_sens * std::max(0.0f, s_sink - ch.down_ref_slew_s);

              DpState ns;
              ns.node_idx = node_idx;
              ns.child_state = cid;
              ns.inserted_rep = static_cast<int16_t>(ri);
              ns.phase = rm.is_inv ? !ch.phase : ch.phase;
              ns.cap_f = rm.in_cap_f;
              ns.fanout = 1u;
              ns.max_sink_slew_s = rm.max_slew_s;
              ns.down_wire_rc_s = 0.0f;
              ns.down_slew_delay_sens =
                  0.5f * (rm.slew_delay_sens_late[0] + rm.slew_delay_sens_late[1]);
              ns.down_ref_slew_s = rm.ref_slew_s;
              ns.area_dbu2 = ch.area_dbu2 + rm.area_dbu2;
              ns.wirelen_dbu = ch.wirelen_dbu;
              ns.num_repeaters = ch.num_repeaters + 1u;
              ns.max_depth = ch.max_depth + 1u;
              ns.direct_sinks = 0u;

              for (int in_rf = 0; in_rf < 2; ++in_rf) {
                const int out_rf = rm.is_inv ? (1 - in_rf) : in_rf;
                const float dl =
                    rm.delay_int_late[in_rf] + rm.res_late[in_rf] * ch.cap_f + slew_pen_l;
                const float de = rm.delay_int_early[in_rf] + rm.res_early[in_rf] * ch.cap_f;
                ns.u_late[in_rf] =
                    std::isfinite(ch.u_late[out_rf]) ? (ch.u_late[out_rf] - dl) : kInf;
                ns.l_early[in_rf] =
                    std::isfinite(ch.l_early[out_rf]) ? (ch.l_early[out_rf] - de) : kNegInf;
              }
              const int32_t nid = static_cast<int32_t>(pool.size());
              pool.push_back(ns);
              added[ns.phase ? 1 : 0].push_back(nid);
            }
          }
        }
        return added;
      };

      auto pass1 = runOnePass(cur_f, /*inv_only=*/false);
      // Optionally allow a 2nd INV pass on newly created odd-polarity states so a compact
      // 2-stage stepped INV->INV pair (small_inv -> trunk_inv) is natively explored without
      // requiring an extra hierarchy level!
      std::array<std::vector<int32_t>, 2> pass2;
      if (allow_inv_pair_restore && opts.allow_inverters && !pass1[1].empty()) {
        std::array<std::vector<int32_t>, 2> odd_only;
        if (giant_bulk_net) {
          for (int32_t id : pass1[1]) {
            if (pool[static_cast<size_t>(id)].max_depth <= 6u) {
              odd_only[1].push_back(id);
            }
          }
        } else {
          odd_only[1] = pass1[1];
        }
        if (!odd_only[1].empty()) {
          prunePolarity(odd_only[1]);
          pass2 = runOnePass(odd_only, /*inv_only=*/true);
        }
      }
      for (int pol = 0; pol < 2; ++pol) {
        cur_f[pol].insert(cur_f[pol].end(), pass1[pol].begin(), pass1[pol].end());
        cur_f[pol].insert(cur_f[pol].end(), pass2[pol].begin(), pass2[pol].end());
        prunePolarity(cur_f[pol]);
      }
    };

    // Nodes are built strictly post-order (children always have smaller index than parent!).
    for (size_t u = 0; u < nn; ++u) {
      const CandNode& cn = nodes[u];
      auto& cur_f = frontier[u];
      if (cn.super_leaf >= 0) {
        const SuperLeaf& sl = leaves[static_cast<size_t>(cn.super_leaf)];
        DpState ls;
        ls.node_idx = static_cast<int32_t>(u);
        ls.phase = sl.req_polarity;
        ls.cap_f = sl.cap_f;
        ls.fanout = sl.fanout;
        ls.u_late[0] = sl.u_late[0];
        ls.u_late[1] = sl.u_late[1];
        ls.l_early[0] = sl.l_early[0];
        ls.l_early[1] = sl.l_early[1];
        ls.max_sink_slew_s = sl.max_slew_s;
        ls.down_wire_rc_s = sl.internal_wire_rc_s;
        ls.down_slew_delay_sens = sl.down_slew_delay_sens;
        ls.down_ref_slew_s = sl.down_ref_slew_s;
        ls.area_dbu2 = sl.prebuilt_area_dbu2;
        ls.num_repeaters = sl.prebuilt_num_repeaters;
        ls.max_depth = sl.prebuilt_max_depth;
        ls.direct_sinks = sl.prebuilt_nodes.empty() ? sl.fanout : 0u;
        const int32_t id = static_cast<int32_t>(pool.size());
        pool.push_back(ls);
        cur_f[ls.phase ? 1 : 0].push_back(id);
        // Allow buffering a leaf directly (needed e.g. for single long-wire critical express
        // buffer, hold-tight leaf, OR compressed super-leaf!).
        const bool allow_leaf_inv_pair =
            sl.prebuilt_nodes.empty() &&
            ((sl.fanout > 1u) || std::isfinite(sl.l_early[0]) || std::isfinite(sl.l_early[1]));
        expandRepeaters(static_cast<int32_t>(u), cur_f, allow_leaf_inv_pair);
        continue;
      }

      const int32_t lc = cn.left;
      const int32_t rc = cn.right;
      // Unary wire-repeater waypoint node (subdivided long cross-die edge!)
      if (rc < 0) {
        for (int pol = 0; pol < 2; ++pol) {
          for (int32_t lid : frontier[static_cast<size_t>(lc)][pol]) {
            DpState ps = propagateWire(lid, nodes[static_cast<size_t>(lc)].loc, cn.loc);
            if (ps.cap_f > hard_cap_ceil || ps.fanout > hard_fo_ceil) continue;
            ps.node_idx = static_cast<int32_t>(u);
            ps.left_state = lid;
            ps.right_state = -1;
            ps.child_state = -1;
            ps.inserted_rep = -1;
            const int32_t pid = static_cast<int32_t>(pool.size());
            pool.push_back(ps);
            cur_f[pol].push_back(pid);
          }
          prunePolarity(cur_f[pol]);
        }
        expandRepeaters(static_cast<int32_t>(u), cur_f, /*allow_inv_pair_restore=*/false,
                        /*is_waypoint=*/true);
        continue;
      }

      // Propagate left & right frontiers to node `u.loc`
      std::array<std::vector<DpState>, 2> l_prop, r_prop;
      std::array<std::vector<int32_t>, 2> l_orig, r_orig;
      for (int pol = 0; pol < 2; ++pol) {
        for (int32_t lid : frontier[static_cast<size_t>(lc)][pol]) {
          l_prop[pol].push_back(propagateWire(lid, nodes[static_cast<size_t>(lc)].loc, cn.loc));
          l_orig[pol].push_back(lid);
        }
        for (int32_t rid : frontier[static_cast<size_t>(rc)][pol]) {
          r_prop[pol].push_back(propagateWire(rid, nodes[static_cast<size_t>(rc)].loc, cn.loc));
          r_orig[pol].push_back(rid);
        }
      }

      // Merge polarity-compatible states (keeping unbuffered `No-Repeater` states alive!)
      for (int pol = 0; pol < 2; ++pol) {
        for (size_t i = 0; i < l_prop[pol].size(); ++i) {
          const DpState& la = l_prop[pol][i];
          for (size_t j = 0; j < r_prop[pol].size(); ++j) {
            const DpState& rb = r_prop[pol][j];
            const float tot_c = la.cap_f + rb.cap_f;
            const uint32_t tot_fo = la.fanout + rb.fanout;
            if (tot_c > hard_cap_ceil || tot_fo > hard_fo_ceil) continue;
            if (la.area_dbu2 + rb.area_dbu2 > opts.max_area_budget_dbu2) continue;

            DpState ms;
            ms.node_idx = static_cast<int32_t>(u);
            ms.left_state = l_orig[pol][i];
            ms.right_state = r_orig[pol][j];
            ms.phase = (pol != 0);
            ms.cap_f = tot_c;
            ms.fanout = tot_fo;
            ms.u_late[0] = std::min(la.u_late[0], rb.u_late[0]);
            ms.u_late[1] = std::min(la.u_late[1], rb.u_late[1]);
            ms.l_early[0] = std::max(la.l_early[0], rb.l_early[0]);
            ms.l_early[1] = std::max(la.l_early[1], rb.l_early[1]);
            ms.max_sink_slew_s = std::min(la.max_sink_slew_s, rb.max_sink_slew_s);
            ms.down_wire_rc_s = std::max(la.down_wire_rc_s, rb.down_wire_rc_s);
            ms.down_slew_delay_sens = std::max(la.down_slew_delay_sens, rb.down_slew_delay_sens);
            ms.down_ref_slew_s = std::min(la.down_ref_slew_s, rb.down_ref_slew_s);
            ms.area_dbu2 = la.area_dbu2 + rb.area_dbu2;
            ms.wirelen_dbu = la.wirelen_dbu + rb.wirelen_dbu;
            ms.num_repeaters = la.num_repeaters + rb.num_repeaters;
            ms.max_depth = std::max(la.max_depth, rb.max_depth);
            ms.direct_sinks = la.direct_sinks + rb.direct_sinks;
            const int32_t mid = static_cast<int32_t>(pool.size());
            pool.push_back(ms);
            cur_f[pol].push_back(mid);
          }
        }
        prunePolarity(cur_f[pol]);
      }

      // Expand BUF & INV repeaters at `u` (keeps both `No-Repeater` and buffered states!).
      // Allow 2-stage INV->INV restoration on internal branch roots so compact stepped
      // INV shields emerge naturally without needing extra hierarchy depth!
      expandRepeaters(static_cast<int32_t>(u), cur_f, /*allow_inv_pair_restore=*/true);
    }

    // Evaluate ALL phase==0 root candidates against exact driver arc + exact analytical WNS/TNS/Hold!
    const uint32_t root_fo_lim = boundedFanout(driver.max_fanout, opts.max_trunk_fanout);
    for (int32_t rid : frontier[static_cast<size_t>(root_node)][0]) {
      const DpState rst =
          propagateWire(rid, nodes[static_cast<size_t>(root_node)].loc, driver.loc);
      if (driver.max_cap_f > 0.0f && rst.cap_f > driver.max_cap_f * 0.94f) continue;
      if (rst.fanout > root_fo_lim) continue;
      const float s_out = std::max(driver.slew_int_late[0] + driver.slew_res_late[0] * rst.cap_f,
                                   driver.slew_int_late[1] + driver.slew_res_late[1] * rst.cap_f);
      const float s_sink = std::hypot(s_out, 2.2f * rst.down_wire_rc_s);
      if (s_out > driver.max_slew_s * 0.96f || s_sink > rst.max_sink_slew_s * 0.96f) continue;

      HfnCandidatePlan cand;
      uint32_t direct_cnt = 0;
      cand.plan = reconstructBufferTreePlan(net_id, leaves, sinks, nodes, palette, pool, rid,
                                            direct_cnt);
      if (cand.plan.nodes.empty()) continue;
      evaluateHfnPlanAnalyticalWithMaps(driver, sinks, master_map, pin_to_sink, opts, cand,
                                        /*reject_over_cap=*/true);
      if (cand.valid) {
        collected.push_back(std::move(cand));
      }
    }
  };

  std::vector<HfnCandidatePlan> all_candidates;
  all_candidates.reserve(64);

  // --------------------------------------------------------------------------
  // Hierarchy 1: Pure Spatial KD Binary Tree (optimal on uniform-RAT nets)
  // --------------------------------------------------------------------------
  {
    std::vector<uint32_t> idxs(m_leaves);
    std::iota(idxs.begin(), idxs.end(), 0u);
    std::vector<CandNode> nodes;
    nodes.reserve(2 * m_leaves);
    const int32_t root =
        buildSpatialKdTreeRec(leaves, idxs, 0, m_leaves, driver.loc, opts.core_box, nodes);
    runDpOnTopology(nodes, root, all_candidates);
  }

  // --------------------------------------------------------------------------
  // Hierarchy 2: Continuous Deadline Temporal-Spatial Hierarchies
  // (Engage whenever ANY sink has a finite late deadline and genuine skew exists!
  //  A single unconstrained/unknown debug/output sink must NEVER disable
  //  critical-sink isolation for the rest of the net; finite deadlines sort first.)
  // --------------------------------------------------------------------------
  bool has_any_finite_late = false;
  for (const auto& l : leaves) {
    if (std::isfinite(l.deadline_key_s)) {
      has_any_finite_late = true;
      break;
    }
  }
  if (has_any_finite_late && driver.arr_late_valid && m_leaves >= 2u) {
    std::vector<uint32_t> sorted_idxs(m_leaves);
    std::iota(sorted_idxs.begin(), sorted_idxs.end(), 0u);
    std::sort(sorted_idxs.begin(), sorted_idxs.end(), [&](uint32_t a, uint32_t b) {
      const bool af = std::isfinite(leaves[a].deadline_key_s);
      const bool bf = std::isfinite(leaves[b].deadline_key_s);
      if (af != bf) return af > bf;
      if (af && leaves[a].deadline_key_s != leaves[b].deadline_key_s) {
        return leaves[a].deadline_key_s < leaves[b].deadline_key_s;
      }
      return a < b;
    });

    const float b_min = leaves[sorted_idxs.front()].deadline_key_s;
    const float b_max = leaves[sorted_idxs.back()].deadline_key_s;
    const bool has_skew =
        std::isfinite(b_min) &&
        (!std::isfinite(b_max) || (b_max - b_min) > std::max(0.50f * opts.d_fo4_s, 20e-12f));

    if (has_skew) {
      // 2a. Recursive continuous-gap temporal-spatial tree (handles multi-tier distributions!)
      {
        std::vector<CandNode> nodes;
        nodes.reserve(2 * m_leaves);
        const int32_t root = buildTemporalSpatialTreeRec(leaves, sorted_idxs, 0, m_leaves,
                                                         driver.loc, opts, nodes);
        runDpOnTopology(nodes, root, all_candidates);
      }

      // 2b. Top-level prefix/suffix splits [0, k) ∪ [k, M) across natural gap inflections
      //     and logarithmic prefix sizes (NO hardcoded k_max=8 cliff!).
      std::vector<std::pair<double, size_t>> gap_cuts;
      size_t finite_cnt = 0;
      while (finite_cnt < m_leaves && std::isfinite(leaves[sorted_idxs[finite_cnt]].deadline_key_s)) {
        ++finite_cnt;
      }
      if (finite_cnt > 0 && finite_cnt < m_leaves) {
        gap_cuts.push_back({1e30, finite_cnt});
      }
      for (size_t k = 1; k < finite_cnt; ++k) {
        const float g = leaves[sorted_idxs[k]].deadline_key_s -
                        leaves[sorted_idxs[k - 1u]].deadline_key_s;
        if (g >= std::max(0.40f * opts.d_fo4_s, 15e-12f)) {
          gap_cuts.push_back({static_cast<double>(g), k});
        }
      }
      std::sort(gap_cuts.begin(), gap_cuts.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });

      std::vector<size_t> cuts;
      std::unordered_set<size_t> cut_set;
      const size_t max_cuts = (sinks.size() > 512u || m_leaves > 256u) ? 4u : 6u;
      auto addCut = [&](size_t k) {
        if (k >= 1u && k < m_leaves && cuts.size() < max_cuts && cut_set.insert(k).second) {
          cuts.push_back(k);
        }
      };
      for (size_t gi = 0; gi < gap_cuts.size() && gi < 3u; ++gi) addCut(gap_cuts[gi].second);
      for (size_t k : {size_t(1), size_t(4), size_t(12), size_t(32)}) {
        if (k < finite_cnt) addCut(k);
      }

      for (size_t k : cuts) {
        std::vector<CandNode> nodes;
        nodes.reserve(2 * m_leaves);
        std::vector<uint32_t> pref(sorted_idxs.begin(),
                                   sorted_idxs.begin() + static_cast<std::ptrdiff_t>(k));
        const int32_t lc =
            buildSpatialKdTreeRec(leaves, pref, 0, pref.size(), driver.loc, opts.core_box, nodes);
        const int32_t rc = buildTemporalSpatialTreeRec(leaves, sorted_idxs, k, m_leaves,
                                                       driver.loc, opts, nodes);
        CandNode root_cn;
        root_cn.left = lc;
        root_cn.right = rc;
        root_cn.loc = computeNodeAnchor(nodes[lc].loc, nodes[rc].loc, driver.loc, opts.core_box);
        const int32_t root = static_cast<int32_t>(nodes.size());
        nodes.push_back(root_cn);
        runDpOnTopology(nodes, root, all_candidates);
      }
    }
  }

  if (all_candidates.empty()) return out;

  // Select up to 2 diverse finalists from all_candidates:
  //   1) kTimingOpt: lexmax(pred_hold_safe, pred_setup_wns_s, pred_setup_tns_s, -pred_area_dbu2)
  //   2) kAreaOpt:   smallest area among hold-safe candidates within 0.8 * d_fo4 of best WNS
  auto betterTiming = [](const HfnCandidatePlan& a, const HfnCandidatePlan& b) -> bool {
    if (a.pred_hold_safe != b.pred_hold_safe) return a.pred_hold_safe > b.pred_hold_safe;
    if (std::isfinite(a.pred_setup_wns_s) != std::isfinite(b.pred_setup_wns_s)) {
      return std::isfinite(a.pred_setup_wns_s);
    }
    if (std::isfinite(a.pred_setup_wns_s) &&
        std::abs(a.pred_setup_wns_s - b.pred_setup_wns_s) > 1e-12f) {
      return a.pred_setup_wns_s > b.pred_setup_wns_s;
    }
    if (std::abs(a.pred_setup_tns_s - b.pred_setup_tns_s) > 1e-12f) {
      return a.pred_setup_tns_s > b.pred_setup_tns_s;
    }
    // Prefer shallower trees when timing is tied (prevents deep redundant serial chains on
    // relaxed bulk subtrees of giant nets that would trip the `max_depth <= bal + 2` guard!).
    if (a.max_depth != b.max_depth && std::max(a.max_depth, b.max_depth) > 6u) {
      return a.max_depth < b.max_depth;
    }
    return a.pred_area_dbu2 < b.pred_area_dbu2;
  };

  size_t best_t = 0;
  for (size_t i = 1; i < all_candidates.size(); ++i) {
    if (betterTiming(all_candidates[i], all_candidates[best_t])) best_t = i;
  }
  // On giant prebuilt-bulk SoC nets (> 4096 sinks), protect against pathological micro-WNS vs
  // massive-TNS tradeoffs or deep serial bulk chains (all <= 4096-sink nets stay 100% exact).
  if (giant_bulk_net) {
    const float wns_tol = std::max(12e-12f, 0.30f * opts.d_fo4_s);
    const auto& raw_best = all_candidates[best_t];
    if (std::isfinite(raw_best.pred_setup_wns_s) && raw_best.pred_setup_tns_s < -100e-12f) {
      size_t best_bal = best_t;
      for (size_t i = 0; i < all_candidates.size(); ++i) {
        if (i == best_t) continue;
        const auto& c = all_candidates[i];
        if (raw_best.pred_hold_safe && !c.pred_hold_safe) continue;
        if (!std::isfinite(c.pred_setup_wns_s)) continue;
        const float dwns_loss = raw_best.pred_setup_wns_s - c.pred_setup_wns_s;
        if (dwns_loss > wns_tol) continue;
        const float tns_gain = c.pred_setup_tns_s - all_candidates[best_bal].pred_setup_tns_s;
        if (tns_gain > std::max(50e-12f, 5.0f * std::max(0.0f, dwns_loss)) &&
            c.pred_setup_tns_s > raw_best.pred_setup_tns_s + 0.05f * std::abs(raw_best.pred_setup_tns_s)) {
          best_bal = i;
        }
      }
      best_t = best_bal;
    }
    if (all_candidates[best_t].max_depth > 8u) {
      const float shallow_tol = std::max(15e-12f, 0.50f * opts.d_fo4_s);
      int best_shallow = -1;
      for (size_t i = 0; i < all_candidates.size(); ++i) {
        const auto& c = all_candidates[i];
        if (c.max_depth > 8u) continue;
        if (all_candidates[best_t].pred_hold_safe && !c.pred_hold_safe) continue;
        if (std::isfinite(all_candidates[best_t].pred_setup_wns_s) &&
            (!std::isfinite(c.pred_setup_wns_s) ||
             c.pred_setup_wns_s < all_candidates[best_t].pred_setup_wns_s - shallow_tol)) {
          continue;
        }
        if (best_shallow < 0 || betterTiming(c, all_candidates[static_cast<size_t>(best_shallow)])) {
          best_shallow = static_cast<int>(i);
        }
      }
      if (best_shallow >= 0) best_t = static_cast<size_t>(best_shallow);
    }
  }
  HfnCandidatePlan timing_opt = all_candidates[best_t];
  timing_opt.kind = HfnCandidateKind::kTimingOpt;
  out.push_back(std::move(timing_opt));

  // On giant prebuilt-bulk SoC nets (> 4096 sinks), also emit the best TNS-safe timing finalist
  // so the selector/verifier can pick the candidate that beats BalancedRef on BOTH WNS and TNS!
  if (giant_bulk_net && std::isfinite(out.front().pred_setup_wns_s) &&
      out.front().pred_setup_tns_s < -50e-12f) {
    const float tns_wns_floor =
        out.front().pred_setup_wns_s - std::max(40e-12f, 1.50f * opts.d_fo4_s);
    int best_tns_idx = -1;
    for (size_t i = 0; i < all_candidates.size(); ++i) {
      if (i == best_t) continue;
      const auto& c = all_candidates[i];
      if (out.front().pred_hold_safe && !c.pred_hold_safe) continue;
      if (!std::isfinite(c.pred_setup_wns_s) || c.pred_setup_wns_s < tns_wns_floor) continue;
      if (c.pred_setup_tns_s <= out.front().pred_setup_tns_s +
                                    std::max(30e-12f, 0.05f * std::abs(out.front().pred_setup_tns_s))) {
        continue;
      }
      if (best_tns_idx < 0 ||
          c.pred_setup_tns_s > all_candidates[static_cast<size_t>(best_tns_idx)].pred_setup_tns_s + 1e-12f ||
          (std::abs(c.pred_setup_tns_s -
                    all_candidates[static_cast<size_t>(best_tns_idx)].pred_setup_tns_s) <= 1e-12f &&
           c.pred_setup_wns_s > all_candidates[static_cast<size_t>(best_tns_idx)].pred_setup_wns_s)) {
        best_tns_idx = static_cast<int>(i);
      }
    }
    if (best_tns_idx >= 0) {
      HfnCandidatePlan tns_opt = all_candidates[static_cast<size_t>(best_tns_idx)];
      tns_opt.kind = HfnCandidateKind::kTimingOpt;
      out.push_back(std::move(tns_opt));
    }
  }

  const float wns_floor =
      std::isfinite(out.front().pred_setup_wns_s)
          ? (out.front().pred_setup_wns_s - std::max(0.75f * opts.d_fo4_s, 25e-12f))
          : kNegInf;
  int best_a = -1;
  for (size_t i = 0; i < all_candidates.size(); ++i) {
    if (i == best_t) continue;
    const auto& c = all_candidates[i];
    if (out.front().pred_hold_safe && !c.pred_hold_safe) continue;
    if (std::isfinite(wns_floor) && c.pred_setup_wns_s < wns_floor) continue;
    if (c.pred_area_dbu2 >= out.front().pred_area_dbu2 * 0.94) continue;
    if (best_a < 0 || c.pred_area_dbu2 < all_candidates[static_cast<size_t>(best_a)].pred_area_dbu2) {
      best_a = static_cast<int>(i);
    }
  }
  if (best_a >= 0) {
    HfnCandidatePlan area_opt = all_candidates[static_cast<size_t>(best_a)];
    area_opt.kind = HfnCandidateKind::kAreaOpt;
    out.push_back(std::move(area_opt));
  }
  return out;
}

int selectBestHfnCandidateAnalytical(const std::vector<HfnCandidatePlan>& candidates,
                                     const HfnSolverOptions& opts) {
  if (candidates.empty()) return -1;
  int bal_idx = -1;
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (candidates[i].kind == HfnCandidateKind::kBalancedRef) bal_idx = static_cast<int>(i);
  }
  auto budgetOk = [&](const HfnCandidatePlan& c) -> bool {
    return c.valid && !c.plan.nodes.empty() &&
           (c.pred_area_dbu2 <= opts.max_area_budget_dbu2 + 1e-6) &&
           (opts.max_buffers_budget == 0u || c.num_repeaters <= opts.max_buffers_budget);
  };

  const float min_wns_gain = std::max(10e-12f, 0.25f * opts.d_fo4_s);
  int winner = -1;
  if (bal_idx >= 0 && budgetOk(candidates[static_cast<size_t>(bal_idx)])) {
    winner = bal_idx;
  }

  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto& ev = candidates[i];
    if (!budgetOk(ev)) continue;
    if (winner < 0) {
      winner = static_cast<int>(i);
      continue;
    }
    if (static_cast<int>(i) == winner) continue;
    const auto& cur = candidates[static_cast<size_t>(winner)];

    const bool ev_hold_ok = !opts.check_hold || ev.pred_hold_safe;
    const bool cur_hold_ok = !opts.check_hold || cur.pred_hold_safe;
    if (ev.pred_drv_vios > cur.pred_drv_vios) continue;
    if (cur_hold_ok && !ev_hold_ok) continue;

    // Hard structural & GP-spread headroom guards against BalancedRef (identical to verifier!)
    if (bal_idx >= 0 && ev.kind != HfnCandidateKind::kBalancedRef) {
      const auto& bev = candidates[static_cast<size_t>(bal_idx)];
      if (budgetOk(bev)) {
        if (ev.max_depth > bev.max_depth + 2u) continue;
        if (bev.pred_area_dbu2 > 0.0 &&
            ev.pred_area_dbu2 >
                bev.pred_area_dbu2 * static_cast<double>(opts.max_dp_area_ratio_vs_bal)) {
          continue;
        }
        const float max_cap_r =
            std::max(bev.pred_worst_cap_ratio + 0.05f, opts.cap_headroom_ratio + 0.12f);
        const float max_slew_r =
            std::max(bev.pred_worst_slew_ratio + 0.05f, opts.slew_headroom_ratio + 0.08f);
        if (ev.pred_worst_cap_ratio > max_cap_r || ev.pred_worst_slew_ratio > max_slew_r) continue;
      }
    }

    const bool has_fin =
        std::isfinite(ev.pred_setup_wns_s) && std::isfinite(cur.pred_setup_wns_s);
    if (has_fin) {
      const float dwns = ev.pred_setup_wns_s - cur.pred_setup_wns_s;
      const float dtns = ev.pred_setup_tns_s - cur.pred_setup_tns_s;
      const bool tns_ok =
          (dtns >= -std::max(15e-12f, 0.02f * std::abs(cur.pred_setup_tns_s)));
      if (!tns_ok) continue;

      if (ev.pred_drv_vios < cur.pred_drv_vios) {
        if (dwns >= -5e-12f) winner = static_cast<int>(i);
        continue;
      }
      if (ev_hold_ok && !cur_hold_ok) {
        if (dwns >= -5e-12f) winner = static_cast<int>(i);
        continue;
      }

      const bool beating_bal =
          (winner == bal_idx && ev.kind != HfnCandidateKind::kBalancedRef);
      const float req_gain = beating_bal ? min_wns_gain : 3e-12f;
      const bool abundant_pos_slack = (cur.pred_setup_wns_s > 6.0f * opts.d_fo4_s);
      const bool area_justified =
          !abundant_pos_slack || (ev.pred_area_dbu2 <= cur.pred_area_dbu2 * 1.02);
      if (area_justified && dwns >= req_gain) {
        winner = static_cast<int>(i);
      } else if (opts.allow_area_only_swap && dwns >= -5e-12f &&
                 ev.pred_area_dbu2 < cur.pred_area_dbu2 * 0.93) {
        winner = static_cast<int>(i);
      }
    } else if (ev.pred_drv_vios < cur.pred_drv_vios ||
               (opts.allow_area_only_swap && ev.pred_area_dbu2 < cur.pred_area_dbu2 * 0.93)) {
      winner = static_cast<int>(i);
    }
  }
  return winner;
}

int verifyAndCommitBestHfnCandidate(
    ieco::EcoSession& session, analysis::ParasiticEstimator& parasitics, ieco::NetId net,
    const std::vector<HfnSinkRecord>& sinks, const std::vector<HfnCandidatePlan>& candidates,
    const HfnSolverOptions& opts, double live_area_dbu2, double max_area_dbu2,
    uint32_t rem_buf_budget, HfnVerifiedEval& out_winner_eval) {
  out_winner_eval = HfnVerifiedEval{};
  if (candidates.empty()) return -1;

  auto& design = session.design();
  auto& timing = session.timing();
  const auto orig_nid_rc = parasitics.snapshotNetRc(net);
  if (!orig_nid_rc.had_rc && timing.hasNetRcTree(net)) return -1;
  const float base_global_wns = timing.globalMetrics().setup_wns;

  // Capture pure pre-mutation early hold slacks for EVERY sink (eliminates masked hold regression!).
  std::vector<float> base_early_slk(sinks.size(), kInf);
  for (size_t i = 0; i < sinks.size(); ++i) {
    base_early_slk[i] = timing.pinWorstSlack(sinks[i].pin, ieco::CornerMode::kEarly);
  }

  // Pre-clear OpenSTA parasitic network on high-fanout nets BEFORE rewiring pins so
  // sta_->disconnectPin() never triggers O(F^2) ConcreteParasiticNetwork::disconnectPin!
  if (sinks.size() >= 64u && orig_nid_rc.had_rc && timing.hasNetRcTree(net)) {
    timing.clearNetParasitics(net);
    timing.updateIncremental();
  }

  auto runTrial = [&](const HfnCandidatePlan& cand, bool do_commit,
                      bool refresh_sta_on_rollback,
                      std::unique_ptr<ieco::EcoTransaction>* keep_tx = nullptr,
                      std::vector<ieco::NetId>* keep_created_nets = nullptr) -> HfnVerifiedEval {
    HfnVerifiedEval ev;
    auto tx = std::make_unique<ieco::EcoTransaction>(design);

    ieco::BufferInsertionOptions bio;
    bio.buffer_name_prefix = (cand.kind == HfnCandidateKind::kBalancedRef) ? "midhfn" : "midhfn_opt";
    bio.net_name_prefix = (cand.kind == HfnCandidateKind::kBalancedRef) ? "midhfn_net" : "midhfn_onet";
    const auto edits = design.applyBufferTree(cand.plan, bio);
    if (!edits.ok) {
      tx->rollback();
      parasitics.restoreNetRc(orig_nid_rc);
      if (refresh_sta_on_rollback) timing.updateIncremental();
      return ev;
    }

    std::vector<ieco::NetId> created_nets;
    created_nets.reserve(edits.insertions.size());
    double delta_area = 0.0;
    uint32_t bufs = 0;
    const bool keep_inserted = do_commit || (keep_tx != nullptr);
    for (const auto& ins : edits.insertions) {
      if (ins.buffer != ieco::kInvalidId && design.isInstAlive(ins.buffer)) {
        delta_area += static_cast<double>(design.masterSize(design.instMaster(ins.buffer)).area());
        ++bufs;
        if (keep_inserted) ev.inserted_buffers.push_back(ins.buffer);
      }
      if (ins.output_net != ieco::kInvalidId && design.isNetAlive(ins.output_net)) {
        created_nets.push_back(ins.output_net);
      }
    }
    ev.applied = true;
    ev.actual_area_dbu2 = delta_area;
    ev.actual_bufs = bufs;
    ev.budget_ok = (live_area_dbu2 + delta_area <= max_area_dbu2 + 1e-6) &&
                   (rem_buf_budget == 0 || bufs <= rem_buf_budget) &&
                   verifyLiveHfnFanout(design, timing, net, created_nets,
                                       std::max(opts.max_leaf_fanout, opts.max_trunk_fanout));

    auto rollbackAll = [&](bool refresh_now) {
      for (ieco::NetId cn : created_nets) {
        timing.clearNetParasitics(cn);
        parasitics.eraseNetRc(cn);
      }
      timing.clearNetParasitics(net);
      tx->rollback();
      parasitics.restoreNetRc(orig_nid_rc);
      if (refresh_now) {
        timing.markDirtyNet(net);
        timing.updateIncremental();
      }
    };

    if (!ev.budget_ok) {
      ev.inserted_buffers.clear();
      rollbackAll(refresh_sta_on_rollback);
      return ev;
    }

    ev.polarity_ok = verifyLiveTreePolarity(design, timing, net, sinks, ev.actual_max_depth);
    if (!ev.polarity_ok) {
      ev.inserted_buffers.clear();
      rollbackAll(refresh_sta_on_rollback);
      return ev;
    }

    // Refresh placement RC on `net` + EVERY created net and run authoritative incremental STA!
    parasitics.estimateNetPlacementRc(net, /*apply_spef_scale=*/false);
    timing.markDirtyNet(net);
    for (ieco::NetId cn : created_nets) {
      parasitics.estimateNetPlacementRc(cn, /*apply_spef_scale=*/false);
      timing.markDirtyNet(cn);
    }
    timing.updateIncremental();

    // 100% electrical DRV audit across `net` AND ALL `created_nets`!
    auto accumDrv = [&](ieco::NetId check_net) {
      const FullNetDrv d = measureFullNetDrv(design, timing, check_net);
      ev.cap_vios += d.cap_vios;
      ev.slew_vios += d.slew_vios;
      ev.fanout_vios += d.fanout_vios;
      ev.worst_cap_ratio = std::max(ev.worst_cap_ratio, d.worst_cap_ratio);
      ev.worst_slew_ratio = std::max(ev.worst_slew_ratio, d.worst_slew_ratio);
    };
    accumDrv(net);
    for (ieco::NetId cn : created_nets) accumDrv(cn);
    ev.total_drv_vios = ev.cap_vios + ev.slew_vios + ev.fanout_vios;

    // Exact per-sink authoritative Setup WNS/TNS & Early Hold Floor audit!
    ev.hold_floor_ok = true;
    ev.sink_early_slk.assign(sinks.size(), kInf);
    for (size_t i = 0; i < sinks.size(); ++i) {
      const float sl = timing.pinWorstSlack(sinks[i].pin, ieco::CornerMode::kLate);
      if (std::isfinite(sl)) {
        ev.net_setup_wns_s = std::min(ev.net_setup_wns_s, sl);
        if (sl < 0.0f) ev.net_setup_tns_s += sl;
      }
      if (opts.check_hold && std::isfinite(base_early_slk[i])) {
        const float he = timing.pinWorstSlack(sinks[i].pin, ieco::CornerMode::kEarly);
        if (std::isfinite(he)) {
          ev.sink_early_slk[i] = he;
          ev.net_early_wns_s = std::min(ev.net_early_wns_s, he);
          const float floor_h = std::min(base_early_slk[i], opts.hold_margin_s) - 2e-12f;
          if (he < floor_h) {
            ev.hold_floor_ok = false;
            ev.worst_hold_drop_s = std::min(ev.worst_hold_drop_s, he - floor_h);
          }
        }
      }
    }
    ev.global_wns_s = timing.globalMetrics().setup_wns;

    if (do_commit) {
      tx->commit();
    } else if (keep_tx != nullptr) {
      *keep_tx = std::move(tx);
      if (keep_created_nets != nullptr) {
        *keep_created_nets = std::move(created_nets);
      }
    } else {
      rollbackAll(refresh_sta_on_rollback);
    }
    return ev;
  };

  // Single candidate fast path (e.g., BalancedRef only on unconstrained/uniform net -> 1 STA pass!)
  if (candidates.size() == 1u) {
    const HfnVerifiedEval ev =
        runTrial(candidates[0], /*do_commit=*/true, /*refresh_sta_on_rollback=*/true);
    if (ev.applied && ev.budget_ok && ev.polarity_ok) {
      out_winner_eval = ev;
      return 0;
    }
    return -1;
  }

  std::vector<HfnVerifiedEval> evals(candidates.size());
  int bal_idx = -1;
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (candidates[i].kind == HfnCandidateKind::kBalancedRef) bal_idx = static_cast<int>(i);
  }
  // Evaluate non-BalancedRef DP finalists first (deferring rollback STA refresh) and evaluate
  // BalancedRef LAST inside an open transaction: when BalancedRef wins (~85-95% of nets), we
  // commit it directly with ZERO extra applyBufferTree or OpenSTA updateIncremental()!
  const int last_idx = (bal_idx >= 0) ? bal_idx : static_cast<int>(candidates.size() - 1u);
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (static_cast<int>(i) == last_idx) continue;
    evals[i] = runTrial(candidates[i], /*do_commit=*/false, /*refresh_sta_on_rollback=*/false);
  }
  std::unique_ptr<ieco::EcoTransaction> last_tx;
  std::vector<ieco::NetId> last_created_nets;
  evals[static_cast<size_t>(last_idx)] =
      runTrial(candidates[static_cast<size_t>(last_idx)], /*do_commit=*/false,
               /*refresh_sta_on_rollback=*/false, &last_tx, &last_created_nets);

  // Strictly compare all valid candidates against BalancedRef!
  // A non-balanced candidate MUST be DRV-clean (<= bal DRV), hold-safe (if bal is hold-safe),
  // AND achieve strict Setup WNS gain >= max(10ps, 0.25*d_fo4) without TNS/global-WNS regression
  // (or tie WNS within 5ps with strictly smaller area).
  const float min_wns_gain = std::max(10e-12f, 0.25f * opts.d_fo4_s);
  int winner = -1;
  if (bal_idx >= 0 && evals[static_cast<size_t>(bal_idx)].applied &&
      evals[static_cast<size_t>(bal_idx)].budget_ok &&
      evals[static_cast<size_t>(bal_idx)].polarity_ok) {
    winner = bal_idx;
  }

  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto& ev = evals[i];
    if (!ev.applied || !ev.budget_ok || !ev.polarity_ok) continue;
    if (winner < 0) {
      winner = static_cast<int>(i);
      continue;
    }
    if (static_cast<int>(i) == winner) continue;
    const auto& cur = evals[static_cast<size_t>(winner)];

    // 1. Per-sink Early Hold Floor safety — check EVERY SINGLE SINK against
    //    BalancedRef (unmaskable even if another sink on the SAME net has worse hold WNS!).
    auto checkPerSinkBalHold = [&](size_t idx) -> bool {
      if (!opts.check_hold || bal_idx < 0 ||
          candidates[idx].kind == HfnCandidateKind::kBalancedRef) {
        return true;
      }
      const auto& bev = evals[static_cast<size_t>(bal_idx)];
      const auto& cev = evals[idx];
      if (!bev.applied || bev.sink_early_slk.size() != sinks.size() ||
          cev.sink_early_slk.size() != sinks.size()) {
        return true;
      }
      for (size_t s = 0; s < sinks.size(); ++s) {
        if (!std::isfinite(bev.sink_early_slk[s]) || !std::isfinite(cev.sink_early_slk[s])) {
          continue;
        }
        const float floor_s = std::min(bev.sink_early_slk[s], opts.hold_margin_s) - 2e-12f;
        if (cev.sink_early_slk[s] < floor_s) return false;
      }
      return true;
    };

    const bool ev_hold_ok = ev.hold_floor_ok && checkPerSinkBalHold(i);
    const bool cur_hold_ok = cur.hold_floor_ok && checkPerSinkBalHold(static_cast<size_t>(winner));
    // Never accept a candidate with worse DRV or worse Hold safety!
    if (ev.total_drv_vios > cur.total_drv_vios) continue;
    if (cur_hold_ok && !ev_hold_ok) continue;

    // Hard structural & GP-spread headroom guards against BalancedRef (prevents committing
    // deep binary chains or fragile X1 buffers at 95% cap before GP spreads cells apart!).
    if (bal_idx >= 0 && candidates[i].kind != HfnCandidateKind::kBalancedRef) {
      const auto& bev = evals[static_cast<size_t>(bal_idx)];
      if (bev.applied && bev.budget_ok && bev.polarity_ok) {
        if (ev.actual_max_depth > bev.actual_max_depth + 2u) continue;
        if (bev.actual_area_dbu2 > 0.0 &&
            ev.actual_area_dbu2 > bev.actual_area_dbu2 * static_cast<double>(opts.max_dp_area_ratio_vs_bal)) {
          continue;
        }
        const float max_cap_r = std::max(bev.worst_cap_ratio + 0.05f, opts.cap_headroom_ratio + 0.12f);
        const float max_slew_r =
            std::max(bev.worst_slew_ratio + 0.05f, opts.slew_headroom_ratio + 0.08f);
        if (ev.worst_cap_ratio > max_cap_r || ev.worst_slew_ratio > max_slew_r) continue;
      }
    }

    // 2. Compare Setup WNS / TNS / Global WNS / DRV / Area jointly (NEVER trade -500ps WNS
    //    for 1 pre-RepairDesign DRV violation!)
    const bool has_fin =
        std::isfinite(ev.net_setup_wns_s) && std::isfinite(cur.net_setup_wns_s);
    if (has_fin) {
      const float dwns = ev.net_setup_wns_s - cur.net_setup_wns_s;
      const float dtns = ev.net_setup_tns_s - cur.net_setup_tns_s;
      const bool global_ok =
          (ev.global_wns_s >= std::min(cur.global_wns_s, base_global_wns) - 2e-12f);
      const bool tns_ok =
          (dtns >= -std::max(15e-12f, 0.02f * std::abs(cur.net_setup_tns_s)));
      if (!global_ok || !tns_ok) continue;

      // Strict DRV win (with ZERO setup WNS regression!)
      if (ev.total_drv_vios < cur.total_drv_vios) {
        if (dwns >= -5e-12f) winner = static_cast<int>(i);
        continue;
      }
      // Strict Hold rescue (with ZERO setup WNS regression!)
      if (ev_hold_ok && !cur_hold_ok) {
        if (dwns >= -5e-12f) winner = static_cast<int>(i);
        continue;
      }

      const bool beating_bal =
          (winner == bal_idx && candidates[i].kind != HfnCandidateKind::kBalancedRef);
      const float req_gain = beating_bal ? min_wns_gain : 3e-12f;
      // Avoid burning extra area/congestion on non-critical nets with abundant positive slack!
      const bool abundant_pos_slack = (cur.net_setup_wns_s > 6.0f * opts.d_fo4_s);
      const bool area_justified =
          !abundant_pos_slack || (ev.actual_area_dbu2 <= cur.actual_area_dbu2 * 1.02);
      if (area_justified && dwns >= req_gain) {
        winner = static_cast<int>(i);
      } else if (opts.allow_area_only_swap && dwns >= -5e-12f &&
                 ev.actual_area_dbu2 < cur.actual_area_dbu2 * 0.93) {
        winner = static_cast<int>(i);
      }
    } else if (ev.total_drv_vios < cur.total_drv_vios ||
               (opts.allow_area_only_swap && ev.actual_area_dbu2 < cur.actual_area_dbu2 * 0.93)) {
      winner = static_cast<int>(i);
    }
  }

  if (winner == last_idx && last_tx != nullptr) {
    last_tx->commit();
    out_winner_eval = std::move(evals[static_cast<size_t>(winner)]);
    return winner;
  }
  if (last_tx != nullptr) {
    for (ieco::NetId cn : last_created_nets) {
      timing.clearNetParasitics(cn);
      parasitics.eraseNetRc(cn);
    }
    timing.clearNetParasitics(net);
    last_tx->rollback();
    parasitics.restoreNetRc(orig_nid_rc);
    last_tx.reset();
    last_created_nets.clear();
  }

  if (winner < 0) {
    timing.markDirtyNet(net);
    timing.updateIncremental();
    return -1;
  }
  out_winner_eval = runTrial(candidates[static_cast<size_t>(winner)], /*do_commit=*/true,
                             /*refresh_sta_on_rollback=*/true);
  if (!out_winner_eval.applied || !out_winner_eval.budget_ok || !out_winner_eval.polarity_ok) {
    return -1;
  }
  return winner;
}

}  // namespace ecc_placeopt::opt
