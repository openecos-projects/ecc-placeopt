// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <queue>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/buffering/van_ginneken.hpp"
#include "ecc_placeopt/opt/repair/setup_ops.hpp"
#include "ecc_placeopt/opt/repair/wave_drv_guard.hpp"

namespace ecc_placeopt::opt {
namespace {

ieco::MasterId selectTypedRepeater(const CellCandidates& candidates, bool want_inverter,
                                   float req_load_cap_f, bool prefer_fast_vt) {
  const auto reps = candidates.repeaterCandidates(/*include_inverters=*/want_inverter);
  ieco::MasterId best = ieco::kInvalidId;
  ieco::MasterId strongest_fallback = ieco::kInvalidId;
  float best_max_cap = -1.0f;
  int best_vt = -1000;
  float best_r = std::numeric_limits<float>::infinity();
  double best_area = std::numeric_limits<double>::infinity();

  for (const auto& r : reps) {
    if (r.is_delay_cell) continue;
    if (want_inverter ? !r.is_inverter : !r.is_buffer) continue;
    if (r.max_cap_f > best_max_cap) {
      best_max_cap = r.max_cap_f;
      strongest_fallback = r.master;
    }
    if (r.max_cap_f * 0.82f < req_load_cap_f) continue;
    if (prefer_fast_vt) {
      // Pick fast-VT repeater with comfortable drive headroom without jumping to X20 on tiny loads.
      const bool target_ok = r.max_cap_f >= std::max(req_load_cap_f * 1.35f, 15e-15f);
      if (!target_ok && best != ieco::kInvalidId) continue;
      if (r.vt_rank > best_vt ||
          (r.vt_rank == best_vt && r.area_dbu2 < best_area * 1.4 && r.drive_res_ohm < best_r)) {
        best = r.master;
        best_vt = r.vt_rank;
        best_r = r.drive_res_ohm;
        best_area = r.area_dbu2;
      }
    } else {
      // Compact non-critical leaf repeater: smallest area meeting max_cap!
      if (r.area_dbu2 < best_area) {
        best = r.master;
        best_area = r.area_dbu2;
      }
    }
  }
  return (best != ieco::kInvalidId) ? best : strongest_fallback;
}

template <class Load>
float estimateClusterLoadCap(const std::vector<const Load*>& cluster, double wire_c_per_dbu,
                             const ieco::PointDbu* source = nullptr) {
  if (cluster.empty()) return 0.0f;
  int32_t min_x = cluster[0]->loc.x, max_x = min_x;
  int32_t min_y = cluster[0]->loc.y, max_y = min_y;
  if (source) {
    min_x = std::min(min_x, source->x);
    max_x = std::max(max_x, source->x);
    min_y = std::min(min_y, source->y);
    max_y = std::max(max_y, source->y);
  }
  float pin_cap = 0.0f;
  for (const auto* lf : cluster) {
    min_x = std::min(min_x, lf->loc.x);
    max_x = std::max(max_x, lf->loc.x);
    min_y = std::min(min_y, lf->loc.y);
    max_y = std::max(max_y, lf->loc.y);
    pin_cap += lf->cap_f;
  }
  const double hpwl = static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y);
  return pin_cap + static_cast<float>(1.25 * hpwl * wire_c_per_dbu);
}

template <class Load>
ieco::PointDbu clusterCentroid(const std::vector<const Load*>& cluster,
                               ieco::PointDbu root_loc, double root_pull = 0.25) {
  if (cluster.empty()) return root_loc;
  int64_t sx = 0, sy = 0;
  for (const auto* lf : cluster) {
    sx += lf->loc.x;
    sy += lf->loc.y;
  }
  const double cx = static_cast<double>(sx) / static_cast<double>(cluster.size());
  const double cy = static_cast<double>(sy) / static_cast<double>(cluster.size());
  return {static_cast<int32_t>(std::llround((1.0 - root_pull) * cx + root_pull * root_loc.x)),
          static_cast<int32_t>(std::llround((1.0 - root_pull) * cy + root_pull * root_loc.y))};
}

// Spatial k-way split by dominant bounding-box axis (preserves locality!).
template <class Load>
std::vector<std::vector<const Load*>> spatialPartition(
    std::vector<const Load*> items, size_t max_group_size, bool compact = false) {
  std::vector<std::vector<const Load*>> out;
  if (items.empty()) return out;
  if (items.size() <= max_group_size || max_group_size == 0) {
    out.push_back(std::move(items));
    return out;
  }
  std::queue<std::vector<const Load*>> q;
  q.push(std::move(items));
  while (!q.empty()) {
    auto cur = std::move(q.front());
    q.pop();
    if (cur.size() <= max_group_size) {
      out.push_back(std::move(cur));
      continue;
    }
    int32_t min_x = cur[0]->loc.x, max_x = min_x;
    int32_t min_y = cur[0]->loc.y, max_y = min_y;
    for (const auto* lf : cur) {
      min_x = std::min(min_x, lf->loc.x);
      max_x = std::max(max_x, lf->loc.x);
      min_y = std::min(min_y, lf->loc.y);
      max_y = std::max(max_y, lf->loc.y);
    }
    const bool split_x = (max_x - min_x) >= (max_y - min_y);
    std::sort(cur.begin(), cur.end(), [split_x](const Load* a,
                                                const Load* b) {
      return split_x ? (a->loc.x < b->loc.x) : (a->loc.y < b->loc.y);
    });
    // Cutting by the number of groups avoids rounding the number of
    // buffers up to the next power of two on large fanout trees.
    const size_t groups = 1 + (cur.size() - 1) / max_group_size;
    const size_t mid = compact ? cur.size() * (groups / 2) / groups : cur.size() / 2;
    std::vector<const Load*> left(cur.begin(),
                                                         cur.begin() + static_cast<std::ptrdiff_t>(mid));
    std::vector<const Load*> right(
        cur.begin() + static_cast<std::ptrdiff_t>(mid), cur.end());
    q.push(std::move(left));
    q.push(std::move(right));
  }
  return out;
}

// Strategy par1: Parallel single-stage buffer split (separating critical vs non-critical leaves!).
ieco::BufferTreePlan buildParallelSinglePlan(const ExtractedRepeaterTree& tree,
                                             double wire_c_per_dbu,
                                             const analysis::TechDesignScale& scale,
                                             const CellCandidates& candidates) {
  ieco::BufferTreePlan plan;
  plan.net = tree.root_net;
  if (tree.leaves.size() < 3) return plan;
  for (const auto& lf : tree.leaves) {
    if (lf.inverted) return plan;  // Non-inverting buffers require all-positive leaves
  }

  const float crit_band = tree.worst_leaf_slack_s + std::max(1.5f * scale.d_fo4, 60e-12f);
  std::vector<const ExtractedRepeaterTree::Leaf*> crit, non_crit;
  for (const auto& lf : tree.leaves) {
    if (lf.slack_s <= crit_band) crit.push_back(&lf);
    else non_crit.push_back(&lf);
  }

  std::vector<std::pair<std::vector<const ExtractedRepeaterTree::Leaf*>, bool>> groups;
  if (!crit.empty() && !non_crit.empty()) {
    // Shield critical leaves: leave 1..3 ultra-critical leaves direct on root_net OR behind a fast buf,
    // and partition non-critical leaves into 1..3 parallel buffers.
    if (crit.size() > 4) {
      for (auto& g : spatialPartition(std::move(crit), 4)) groups.emplace_back(std::move(g), true);
    }
    const size_t nc_cap = std::max<size_t>(4, (non_crit.size() + 2) / 3);
    for (auto& g : spatialPartition(std::move(non_crit), nc_cap)) {
      groups.emplace_back(std::move(g), false);
    }
  } else {
    std::vector<const ExtractedRepeaterTree::Leaf*> all;
    for (const auto& lf : tree.leaves) all.push_back(&lf);
    const size_t cap = std::max<size_t>(2, (all.size() + 2) / 3);
    for (auto& g : spatialPartition(std::move(all), cap)) groups.emplace_back(std::move(g), true);
  }
  if (groups.empty() || groups.size() > 8) return plan;

  for (const auto& [grp, is_crit] : groups) {
    const float req_c = estimateClusterLoadCap(grp, wire_c_per_dbu);
    const ieco::MasterId m = selectTypedRepeater(candidates, /*want_inverter=*/false, req_c, is_crit);
    if (m == ieco::kInvalidId) return {};
    ieco::BufferTreeNode bn;
    bn.master = m;
    bn.location = clusterCentroid(grp, tree.root_loc, is_crit ? 0.45 : 0.20);
    for (const auto* lf : grp) bn.loads.push_back(lf->pin);
    plan.nodes.push_back(std::move(bn));
  }
  return plan;
}

// Strategy inv2: Balanced 2-stage Inverter Tree (#1 RepeaterTreeOpt winner in PR #600!).
// Supports BOTH all-positive leaves (root -> INV_stage1 -> INV_stage2 -> leaves)
// AND mixed-polarity leaves (inverted leaves directly on INV_stage1, positive on INV_stage2!).
ieco::BufferTreePlan buildBalancedInv2Plan(const ExtractedRepeaterTree& tree,
                                           double wire_c_per_dbu,
                                           const analysis::TechDesignScale& scale,
                                           const CellCandidates& candidates) {
  ieco::BufferTreePlan plan;
  plan.net = tree.root_net;
  if (tree.leaves.size() < 4) return plan;

  std::vector<const ExtractedRepeaterTree::Leaf*> pos_leaves, neg_leaves;
  for (const auto& lf : tree.leaves) {
    if (lf.inverted) neg_leaves.push_back(&lf);
    else pos_leaves.push_back(&lf);
  }
  if (pos_leaves.empty() && neg_leaves.empty()) return plan;

  const float crit_band = tree.worst_leaf_slack_s + std::max(1.5f * scale.d_fo4, 60e-12f);
  const size_t leaf_cap = std::clamp<size_t>(
      static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(std::max<size_t>(4, pos_leaves.size()))))),
      4, 12);

  // Split positive leaves into critical and non-critical spatial leaf clusters -> Stage-2 INVs
  std::vector<const ExtractedRepeaterTree::Leaf*> pos_crit, pos_nc;
  for (const auto* lf : pos_leaves) {
    if (lf->slack_s <= crit_band) pos_crit.push_back(lf);
    else pos_nc.push_back(lf);
  }

  std::vector<size_t> stage2_indices;
  auto addStage2 = [&](std::vector<const ExtractedRepeaterTree::Leaf*> grp, bool is_crit) -> bool {
    const float req_c = estimateClusterLoadCap(grp, wire_c_per_dbu);
    const ieco::MasterId inv2 = selectTypedRepeater(candidates, /*want_inverter=*/true, req_c, is_crit);
    if (inv2 == ieco::kInvalidId) return false;
    ieco::BufferTreeNode node;
    node.master = inv2;
    node.location = clusterCentroid(grp, tree.root_loc, is_crit ? 0.35 : 0.15);
    for (const auto* lf : grp) node.loads.push_back(lf->pin);
    stage2_indices.push_back(plan.nodes.size());
    plan.nodes.push_back(std::move(node));
    return true;
  };
  for (auto& g : spatialPartition(std::move(pos_crit), std::max<size_t>(3, leaf_cap / 2))) {
    if (!addStage2(std::move(g), true)) return {};
  }
  for (auto& g : spatialPartition(std::move(pos_nc), leaf_cap)) {
    if (!addStage2(std::move(g), false)) return {};
  }

  // Stage-1 trunk inverter(s): drive all Stage-2 INVs + any odd-inverted direct leaves!
  // Partition Stage-2 INVs into 1..3 trunk inverters if fanout is large.
  const size_t num_trunks = (stage2_indices.size() > 8) ? 2u : 1u;
  const size_t per_trunk = (stage2_indices.size() + num_trunks - 1) / num_trunks;
  for (size_t t = 0; t < num_trunks; ++t) {
    const size_t start = t * per_trunk;
    const size_t end = std::min(stage2_indices.size(), start + per_trunk);
    if (start >= end && !(t == 0 && !neg_leaves.empty())) continue;

    ieco::BufferTreeNode trunk;
    int64_t cx = 0, cy = 0;
    size_t cnt = 0;
    float load_cap = 0.0f;
    int32_t min_x = tree.root_loc.x, max_x = tree.root_loc.x;
    int32_t min_y = tree.root_loc.y, max_y = tree.root_loc.y;
    for (size_t k = start; k < end; ++k) {
      const size_t cid = stage2_indices[k];
      trunk.children.push_back(cid);
      const auto& ch = plan.nodes[cid];
      cx += ch.location.x;
      cy += ch.location.y;
      ++cnt;
      min_x = std::min(min_x, ch.location.x);
      max_x = std::max(max_x, ch.location.x);
      min_y = std::min(min_y, ch.location.y);
      max_y = std::max(max_y, ch.location.y);
      const auto* ci = candidates.info(ch.master);
      load_cap += ci ? ci->input_cap_f : scale.c_typ;
    }
    if (t == 0) {
      for (const auto* nl : neg_leaves) {
        trunk.loads.push_back(nl->pin);
        cx += nl->loc.x;
        cy += nl->loc.y;
        ++cnt;
        min_x = std::min(min_x, nl->loc.x);
        max_x = std::max(max_x, nl->loc.x);
        min_y = std::min(min_y, nl->loc.y);
        max_y = std::max(max_y, nl->loc.y);
        load_cap += nl->cap_f;
      }
    }
    const double hpwl = static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y);
    load_cap += static_cast<float>(1.25 * hpwl * wire_c_per_dbu);
    trunk.master = selectTypedRepeater(candidates, /*want_inverter=*/true, load_cap, true);
    if (trunk.master == ieco::kInvalidId) return {};
    if (cnt > 0) {
      const double avg_x = static_cast<double>(cx) / static_cast<double>(cnt);
      const double avg_y = static_cast<double>(cy) / static_cast<double>(cnt);
      trunk.location = {
          static_cast<int32_t>(std::llround(0.45 * avg_x + 0.55 * tree.root_loc.x)),
          static_cast<int32_t>(std::llround(0.45 * avg_y + 0.55 * tree.root_loc.y))};
    } else {
      trunk.location = tree.root_loc;
    }
    plan.nodes.push_back(std::move(trunk));
  }
  return plan;
}

// Strategy buf2: Balanced 2-stage Critical-Aware Buffer Tree (#3 winner in PR #600!).
ieco::BufferTreePlan buildBalancedBuf2Plan(const ExtractedRepeaterTree& tree,
                                           double wire_c_per_dbu,
                                           const analysis::TechDesignScale& scale,
                                           const CellCandidates& candidates) {
  ieco::BufferTreePlan plan;
  plan.net = tree.root_net;
  if (tree.leaves.size() < 6) return plan;
  for (const auto& lf : tree.leaves) {
    if (lf.inverted) return plan;
  }

  const float crit_band = tree.worst_leaf_slack_s + std::max(1.5f * scale.d_fo4, 60e-12f);
  std::vector<const ExtractedRepeaterTree::Leaf*> crit, nc;
  for (const auto& lf : tree.leaves) {
    if (lf.slack_s <= crit_band) crit.push_back(&lf);
    else nc.push_back(&lf);
  }
  const size_t leaf_cap = std::clamp<size_t>(
      static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(tree.leaves.size())))), 4, 12);

  std::vector<size_t> leaf_nodes;
  auto addLeafBuf = [&](std::vector<const ExtractedRepeaterTree::Leaf*> grp, bool is_crit) -> bool {
    const float req_c = estimateClusterLoadCap(grp, wire_c_per_dbu);
    const ieco::MasterId bm = selectTypedRepeater(candidates, /*want_inverter=*/false, req_c, is_crit);
    if (bm == ieco::kInvalidId) return false;
    ieco::BufferTreeNode node;
    node.master = bm;
    node.location = clusterCentroid(grp, tree.root_loc, is_crit ? 0.35 : 0.15);
    for (const auto* lf : grp) node.loads.push_back(lf->pin);
    leaf_nodes.push_back(plan.nodes.size());
    plan.nodes.push_back(std::move(node));
    return true;
  };
  for (auto& g : spatialPartition(std::move(crit), std::max<size_t>(3, leaf_cap / 2))) {
    if (!addLeafBuf(std::move(g), true)) return {};
  }
  for (auto& g : spatialPartition(std::move(nc), leaf_cap)) {
    if (!addLeafBuf(std::move(g), false)) return {};
  }
  if (leaf_nodes.size() <= 1) return {};

  // Trunk buffer driving all leaf buffers (2-stage balanced tree).
  ieco::BufferTreeNode trunk;
  int64_t cx = 0, cy = 0;
  float load_cap = 0.0f;
  int32_t min_x = tree.root_loc.x, max_x = tree.root_loc.x;
  int32_t min_y = tree.root_loc.y, max_y = tree.root_loc.y;
  for (size_t cid : leaf_nodes) {
    trunk.children.push_back(cid);
    const auto& ch = plan.nodes[cid];
    cx += ch.location.x;
    cy += ch.location.y;
    min_x = std::min(min_x, ch.location.x);
    max_x = std::max(max_x, ch.location.x);
    min_y = std::min(min_y, ch.location.y);
    max_y = std::max(max_y, ch.location.y);
    const auto* ci = candidates.info(ch.master);
    load_cap += ci ? ci->input_cap_f : scale.c_typ;
  }
  const double hpwl = static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y);
  load_cap += static_cast<float>(1.25 * hpwl * wire_c_per_dbu);
  trunk.master = selectTypedRepeater(candidates, /*want_inverter=*/false, load_cap, true);
  if (trunk.master == ieco::kInvalidId) return {};
  trunk.location = {
      static_cast<int32_t>(
          std::llround(0.45 * (static_cast<double>(cx) / static_cast<double>(leaf_nodes.size())) +
                       0.55 * tree.root_loc.x)),
      static_cast<int32_t>(
          std::llround(0.45 * (static_cast<double>(cy) / static_cast<double>(leaf_nodes.size())) +
                       0.55 * tree.root_loc.y))};
  plan.nodes.push_back(std::move(trunk));
  return plan;
}

// Strategy ss_dp: Hierarchical Super-Sink DP (#4 winner in PR #600!).
// Clusters non-critical leaves into spatial super-sinks behind compact leaf buffers,
// leaving ultra-critical leaves direct or on a dedicated fast-path buffer with minimal depth!
ieco::BufferTreePlan buildSuperSinkDpPlan(const ExtractedRepeaterTree& tree,
                                          double wire_c_per_dbu,
                                          const analysis::TechDesignScale& scale,
                                          const CellCandidates& candidates) {
  ieco::BufferTreePlan plan;
  plan.net = tree.root_net;
  if (tree.leaves.size() < 8) return plan;
  for (const auto& lf : tree.leaves) {
    if (lf.inverted) return plan;
  }

  std::vector<const ExtractedRepeaterTree::Leaf*> sorted_leaves;
  sorted_leaves.reserve(tree.leaves.size());
  for (const auto& lf : tree.leaves) sorted_leaves.push_back(&lf);
  std::sort(sorted_leaves.begin(), sorted_leaves.end(),
            [](const ExtractedRepeaterTree::Leaf* a, const ExtractedRepeaterTree::Leaf* b) {
              return a->slack_s < b->slack_s;
            });

  const float tight_band = tree.worst_leaf_slack_s + std::max(1.0f * scale.d_fo4, 40e-12f);
  std::vector<const ExtractedRepeaterTree::Leaf*> tight_crit, rest;
  for (const auto* lf : sorted_leaves) {
    if (lf->slack_s <= tight_band) tight_crit.push_back(lf);
    else rest.push_back(lf);
  }
  // On uniform-slack multiplier/bus broadcast trees (e.g. wide multiplier operand buses with 55-70
  // leaves all within 60ps of WNS), tight_band pulls almost all leaves into tight_crit and
  // either starves `rest` (<4) or overloads root_net with too many fast buffers. Fall back to
  // an adaptive quantile split keeping tight_crit <= 12 leaves so root_net sees <= 4 loads!
  if (tight_crit.empty() || tight_crit.size() > 12 || rest.size() < 4) {
    const size_t k_crit = std::clamp<size_t>(sorted_leaves.size() / 5, 2,
                                             std::min<size_t>(12, sorted_leaves.size() - 4));
    tight_crit.assign(sorted_leaves.begin(), sorted_leaves.begin() + static_cast<std::ptrdiff_t>(k_crit));
    rest.assign(sorted_leaves.begin() + static_cast<std::ptrdiff_t>(k_crit), sorted_leaves.end());
  }
  if (tight_crit.empty() || rest.size() < 4) return plan;

  // Non-critical leaves get absorbed into compact spatial super-sink leaf buffers,
  // optionally grouped under 1-2 shield trunks so root_net only sees `tight_crit` + 1..2 shield pins!
  const size_t ss_cap = std::clamp<size_t>(rest.size() / 4, 4, 12);
  std::vector<size_t> ss_nodes;
  for (auto& g : spatialPartition(std::move(rest), ss_cap)) {
    const float req_c = estimateClusterLoadCap(g, wire_c_per_dbu);
    const ieco::MasterId bm = selectTypedRepeater(candidates, /*want_inverter=*/false, req_c, false);
    if (bm == ieco::kInvalidId) return {};
    ieco::BufferTreeNode node;
    node.master = bm;
    node.location = clusterCentroid(g, tree.root_loc, 0.15);
    for (const auto* lf : g) node.loads.push_back(lf->pin);
    ss_nodes.push_back(plan.nodes.size());
    plan.nodes.push_back(std::move(node));
  }
  if (ss_nodes.size() > 3) {
    const size_t num_shields = (ss_nodes.size() > 8) ? 2u : 1u;
    const size_t per_shield = (ss_nodes.size() + num_shields - 1) / num_shields;
    for (size_t s = 0; s < num_shields; ++s) {
      const size_t start = s * per_shield;
      const size_t end = std::min(ss_nodes.size(), start + per_shield);
      if (start >= end) continue;
      ieco::BufferTreeNode shield;
      int64_t cx = 0, cy = 0;
      float load_cap = 0.0f;
      int32_t min_x = tree.root_loc.x, max_x = tree.root_loc.x;
      int32_t min_y = tree.root_loc.y, max_y = tree.root_loc.y;
      for (size_t idx = start; idx < end; ++idx) {
        const size_t cid = ss_nodes[idx];
        shield.children.push_back(cid);
        const auto& ch = plan.nodes[cid];
        cx += ch.location.x;
        cy += ch.location.y;
        min_x = std::min(min_x, ch.location.x);
        max_x = std::max(max_x, ch.location.x);
        min_y = std::min(min_y, ch.location.y);
        max_y = std::max(max_y, ch.location.y);
        const auto* ci = candidates.info(ch.master);
        load_cap += ci ? ci->input_cap_f : scale.c_typ;
      }
      const double hpwl = static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y);
      load_cap += static_cast<float>(1.25 * hpwl * wire_c_per_dbu);
      shield.master = selectTypedRepeater(candidates, /*want_inverter=*/false, load_cap, false);
      if (shield.master == ieco::kInvalidId) return {};
      const size_t cnt = end - start;
      shield.location = {
          static_cast<int32_t>(
              std::llround(0.5 * (static_cast<double>(cx) / static_cast<double>(cnt)) +
                           0.5 * tree.root_loc.x)),
          static_cast<int32_t>(
              std::llround(0.5 * (static_cast<double>(cy) / static_cast<double>(cnt)) +
                           0.5 * tree.root_loc.y))};
      plan.nodes.push_back(std::move(shield));
    }
  }
  // If tight_crit itself has > 4 pins, put a dedicated fast LVT buffer on tight_crit too.
  if (tight_crit.size() > 4) {
    for (auto& g : spatialPartition(std::move(tight_crit), 4)) {
      const float req_c = estimateClusterLoadCap(g, wire_c_per_dbu);
      const ieco::MasterId bm = selectTypedRepeater(candidates, /*want_inverter=*/false, req_c, true);
      if (bm == ieco::kInvalidId) return {};
      ieco::BufferTreeNode node;
      node.master = bm;
      node.location = clusterCentroid(g, tree.root_loc, 0.45);
      for (const auto* lf : g) node.loads.push_back(lf->pin);
      plan.nodes.push_back(std::move(node));
    }
  }
  return plan;
}

// Helper: populate DualPolarityVgInput driver candidates for a tree's root_inst.
void populateTreeDriverCandidates(const ExtractedRepeaterTree& tree,
                                  const ieco::DesignView& design,
                                  const ieco::TimingView& timing,
                                  const analysis::TechDesignScale& scale,
                                  const CellCandidates& candidates,
                                  bool include_driver_candidates,
                                  DualPolarityVgInput& input) {
  const float slew_ref = std::max(scale.slew_typ, 10e-12f);
  const float c_ref = std::max(scale.c_typ, 1e-15f);
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  if (tree.root_inst == ieco::kInvalidId || !design.isInstAlive(tree.root_inst)) {
    input.driver_res_ohm = 50.0f;
    return;
  }
  const ieco::MasterId mid = design.instMaster(tree.root_inst);
  input.driver_res_ohm = std::max(1.0f, timing.masterDriveResistance(mid));
  const float mc = timing.masterMaxCap(mid);
  if (mc > 0.0f && std::isfinite(mc)) input.driver_max_cap_f = mc;
  const std::string drv_out_t(design.pinTermName(tree.root_driver_pin));
  const bool is_seq = design.isInstSequential(tree.root_inst);
  std::string drv_in_t;
  float drv_in_slew = slew_ref;
  float worst_in_slk = std::numeric_limits<float>::infinity();
  float upstream_r = 0.0f;
  for (ieco::PinId ip : design.instPins(tree.root_inst)) {
    if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
    const bool is_clk = timing.isClockPin(ip);
    if (is_seq) {
      if (!is_clk) continue;
      drv_in_t = std::string(design.pinTermName(ip));
      break;
    }
    if (is_clk) continue;
    const float sl = timing.pinWorstSlack(ip, ieco::CornerMode::kLate);
    if (drv_in_t.empty() || (std::isfinite(sl) && sl < worst_in_slk)) {
      worst_in_slk = std::isfinite(sl) ? sl : worst_in_slk;
      drv_in_t = std::string(design.pinTermName(ip));
      const float s = std::max(timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                               timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(s) && s > 0.0f) drv_in_slew = std::clamp(s, 0.5f * slew_ref, 3.0f * slew_ref);
      const ieco::NetId in_n = design.pinNet(ip);
      if (in_n != ieco::kInvalidId && design.isNetAlive(in_n)) {
        const ieco::PinId ud = design.netDriverPin(in_n);
        if (ud != ieco::kInvalidId && !design.pinIsIoPort(ud)) {
          const ieco::InstId ui = design.pinInst(ud);
          if (ui != ieco::kInvalidId && design.isInstAlive(ui)) {
            upstream_r = std::max(1.0f, timing.masterDriveResistance(design.instMaster(ui)));
          }
        }
      }
    }
  }
  const float c_hi = 8.0f * c_ref;
  const float dc_span = std::max(1e-18f, c_hi - c_ref);
  auto charDrv = [&](ieco::MasterId cm, DualPolarityDriverCandidate& dc) {
    const float fb_r = std::max(1.0f, timing.masterDriveResistance(cm));
    dc.drive_res_rise_ohm = dc.drive_res_fall_ohm = fb_r;
    dc.intrinsic_rise_s = dc.intrinsic_fall_s = std::max(1e-12f, 0.35f * scale.d_fo4);
    if (!drv_in_t.empty() && !drv_out_t.empty()) {
      const auto ar1 = timing.predictCellArc(cm, drv_in_t, drv_out_t, c_ref, drv_in_slew,
                                             ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto ar2 = timing.predictCellArc(cm, drv_in_t, drv_out_t, c_hi, drv_in_slew,
                                             ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto af1 = timing.predictCellArc(cm, drv_in_t, drv_out_t, c_ref, drv_in_slew,
                                             ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const auto af2 = timing.predictCellArc(cm, drv_in_t, drv_out_t, c_hi, drv_in_slew,
                                             ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (ar1.valid && ar2.valid && ar2.delay_s >= ar1.delay_s) {
        dc.drive_res_rise_ohm = std::max(1.0f, (ar2.delay_s - ar1.delay_s) / dc_span);
        dc.intrinsic_rise_s = std::max(0.0f, ar1.delay_s - dc.drive_res_rise_ohm * c_ref);
      }
      if (af1.valid && af2.valid && af2.delay_s >= af1.delay_s) {
        dc.drive_res_fall_ohm = std::max(1.0f, (af2.delay_s - af1.delay_s) / dc_span);
        dc.intrinsic_fall_s = std::max(0.0f, af1.delay_s - dc.drive_res_fall_ohm * c_ref);
      }
    }
    const float cmc = timing.masterMaxCap(cm);
    dc.max_cap_f = (cmc > 0.0f && std::isfinite(cmc)) ? cmc : std::numeric_limits<float>::infinity();
    const auto sz = design.masterSize(cm);
    dc.area_um2 = (static_cast<double>(sz.w) * sz.h) / (dbu * dbu);
  };
  DualPolarityDriverCandidate cur_dc;
  cur_dc.master = mid;
  charDrv(mid, cur_dc);
  input.driver_intrinsic_s = 0.5f * (cur_dc.intrinsic_rise_s + cur_dc.intrinsic_fall_s);
  input.driver_res_ohm = 0.5f * (cur_dc.drive_res_rise_ohm + cur_dc.drive_res_fall_ohm);
  if (include_driver_candidates && !design.isInstProtected(tree.root_inst) &&
      !design.isInstFixed(tree.root_inst) && !design.isInstDontTouch(tree.root_inst) &&
      !timing.isMasterThreeState(mid)) {
    const float cur_cin = !drv_in_t.empty() ? std::max(0.0f, timing.masterPinCap(mid, drv_in_t)) : 0.0f;
    input.driver_candidates.push_back(cur_dc);
    for (ieco::MasterId cm : candidates.stratifiedResizeCandidates(mid, true, false, 5)) {
      if (cm == mid) continue;
      DualPolarityDriverCandidate dc;
      dc.master = cm;
      charDrv(cm, dc);
      if (upstream_r > 0.0f && !drv_in_t.empty()) {
        const float d_cin = std::max(0.0f, timing.masterPinCap(cm, drv_in_t)) - cur_cin;
        dc.upstream_delay_penalty_s = (d_cin >= 0.0f) ? (d_cin * upstream_r) : (0.55f * d_cin * upstream_r);
      }
      input.driver_candidates.push_back(dc);
    }
  }
}

// Topology D (upgraded): Dual-Polarity VG-DP over ANY extracted repeater tree (dissolved
// existing OR unbuffered, positive OR mixed polarity, <= 48 leaves) with joint root-driver sizing!
DualPolarityVgResult buildDualPolarityVgForTree(
    const ExtractedRepeaterTree& tree, const ieco::DesignView& design,
    const ieco::TimingView& timing, const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    std::function<bool(int32_t, int32_t, int32_t&, int32_t&)> resolve_site,
    bool include_driver_candidates) {
  DualPolarityVgResult empty;
  if (tree.leaves.empty() || tree.leaves.size() > 48u) return empty;
  DualPolarityVgInput input;
  input.root_net = tree.root_net;
  input.driver_inst = tree.root_inst;
  input.root_x = tree.root_loc.x;
  input.root_y = tree.root_loc.y;
  input.dbu_per_micron = std::max(1, design.dbuPerMicron());
  input.ref_fo4_delay_s = scale.d_fo4;
  input.ref_input_cap_f = scale.c_typ;
  input.wire_res_per_m = parasitics.effectiveSignalResOhmPerM();
  input.wire_cap_per_m = parasitics.effectiveSignalCapFPerM();
  input.max_buffers = std::min<uint32_t>(16u, static_cast<uint32_t>(tree.leaves.size()) + 4u);
  input.max_depth = 4u;
  input.preserve_frontier = true;
  input.enable_multi_topology = true;
  input.enable_area_aware_selection = true;
  input.enable_dp_physical_guards = true;
  input.resolve_buffer_site = std::move(resolve_site);
  input.repeaters = buildDualPolarityRepeaters(design, timing, candidates, scale,
                                               /*include_inverters=*/true, 12);
  if (input.repeaters.empty()) return empty;
  populateTreeDriverCandidates(tree, design, timing, scale, candidates, include_driver_candidates,
                               input);
  for (const auto& lf : tree.leaves) {
    DualPolarityLoad ld;
    ld.pin = lf.pin;
    ld.x = lf.loc.x;
    ld.y = lf.loc.y;
    ld.capacitance_f = std::max(0.0f, lf.cap_f);
    const float rr = timing.pinRequired(lf.pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float rf = timing.pinRequired(lf.pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    ld.required_rise_s = std::isfinite(rr) ? rr : std::numeric_limits<float>::infinity();
    ld.required_fall_s = std::isfinite(rf) ? rf : std::numeric_limits<float>::infinity();
    ld.inverted = lf.inverted;
    input.loads.push_back(ld);
  }
  return solveDualPolarityVg(input, /*base_tree=*/nullptr);
}

// Topology F (upgraded): Real Hierarchical Super-Sink 2-Polarity VG-DP (8..1024 leaves,
// including mixed polarity!) matching ECC-Sizer buildHierarchicalSuperSinkDp:
// 1) Stratify leaves by (inverted x {Hot, Warm, Cool})
// 2) Keep up to 6 ultra-critical positive Hot leaves direct (0-stage raw tap)
// 3) KD-cluster remaining leaves into <= 40 super-sinks behind compact INV/BUF leaf drivers
// 4) Run real Dual-Polarity VG-DP + joint root-driver sizing over {raw_hot + super_sinks}
// 5) Splice upper VG-DP nodes cleanly above leaf drivers in postorder!
DualPolarityVgResult buildHierarchicalSuperSinkVgPlan(
    const ExtractedRepeaterTree& tree, double wire_c_per_dbu,
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    std::function<bool(int32_t, int32_t, int32_t&, int32_t&)> resolve_site,
    bool include_driver_candidates) {
  DualPolarityVgResult res;
  if (tree.leaves.size() < 8u || tree.leaves.size() > 1024u) return res;

  std::vector<const ExtractedRepeaterTree::Leaf*> sorted;
  sorted.reserve(tree.leaves.size());
  for (const auto& lf : tree.leaves) sorted.push_back(&lf);
  std::sort(sorted.begin(), sorted.end(),
            [](const ExtractedRepeaterTree::Leaf* a, const ExtractedRepeaterTree::Leaf* b) {
              return a->slack_s < b->slack_s;
            });

  const float hot_band = tree.worst_leaf_slack_s + std::max(0.75f * scale.d_fo4, 25e-12f);
  const float warm_band = tree.worst_leaf_slack_s + std::max(2.5f * scale.d_fo4, 80e-12f);

  std::vector<const ExtractedRepeaterTree::Leaf*> raw_hot;
  std::vector<const ExtractedRepeaterTree::Leaf*> buckets[2][3];  // [inverted][tier: 0=Hot,1=Warm,2=Cool]
  for (const auto* lf : sorted) {
    if (!lf->inverted && lf->slack_s <= hot_band && raw_hot.size() < 6u) {
      raw_hot.push_back(lf);
      continue;
    }
    const int tier = (lf->slack_s <= hot_band) ? 0 : ((lf->slack_s <= warm_band) ? 1 : 2);
    buckets[lf->inverted ? 1 : 0][tier].push_back(lf);
  }

  // Build super-sink leaf nodes (prefer faster INV leaf drivers when possible!)
  ieco::BufferTreePlan leaf_plan;
  leaf_plan.net = tree.root_net;
  struct SuperSink {
    bool is_raw = false;
    ieco::PinId raw_pin = ieco::kInvalidId;
    size_t leaf_node_idx = 0;  // index in leaf_plan.nodes
    int32_t x = 0;
    int32_t y = 0;
    float cap_f = 0.0f;
    float req_r = std::numeric_limits<float>::infinity();
    float req_f = std::numeric_limits<float>::infinity();
    bool inverted = false;
  };
  std::vector<SuperSink> super_sinks;
  for (const auto* lf : raw_hot) {
    const float rr = timing.pinRequired(lf->pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float rf = timing.pinRequired(lf->pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    super_sinks.push_back({true, lf->pin, 0, lf->loc.x, lf->loc.y, lf->cap_f,
                           std::isfinite(rr) ? rr : std::numeric_limits<float>::infinity(),
                           std::isfinite(rf) ? rf : std::numeric_limits<float>::infinity(),
                           false});
  }

  const size_t total_rem = tree.leaves.size() - raw_hot.size();
  const size_t base_cluster_sz = std::clamp<size_t>((total_rem + 31) / 32, 4u, 24u);
  const float slew_ref = std::max(scale.slew_typ, 10e-12f);

  // Try both H-INV leaf drivers and H-BUF leaf drivers and keep the higher-slack upper VG solution!
  auto buildForLeafPolarity = [&](bool prefer_inv_leaves) -> DualPolarityVgResult {
    DualPolarityVgResult out;
    ieco::BufferTreePlan lplan;
    lplan.net = tree.root_net;
    std::vector<SuperSink> ss = super_sinks;  // copy raw_hot

    for (int inv = 0; inv < 2; ++inv) {
      for (int tier = 0; tier < 3; ++tier) {
        if (buckets[inv][tier].empty()) continue;
        // Tier-differentiated cluster cap: Hot clusters stay small (faster), Cool clusters denser.
        const size_t cap_k = (tier == 0) ? std::max<size_t>(3u, base_cluster_sz / 2u)
                                         : ((tier == 1) ? base_cluster_sz
                                                        : std::min<size_t>(32u, base_cluster_sz * 2u));
        auto groups = spatialPartition(buckets[inv][tier], cap_k, /*compact=*/true);
        for (const auto& g : groups) {
          const float req_c = estimateClusterLoadCap(g, wire_c_per_dbu);
          const ieco::MasterId lm =
              selectTypedRepeater(candidates, /*want_inverter=*/prefer_inv_leaves, req_c,
                                  /*prefer_fast_vt=*/(tier <= 1));
          if (lm == ieco::kInvalidId) return out;
          const auto* lci = candidates.info(lm);
          ieco::PointDbu loc = clusterCentroid(g, tree.root_loc, tier == 0 ? 0.35 : 0.15);
          if (resolve_site) {
            int32_t sx = loc.x, sy = loc.y;
            if (resolve_site(loc.x, loc.y, sx, sy)) loc = {sx, sy};
          }
          ieco::BufferTreeNode node;
          node.master = lm;
          node.location = loc;
          float min_rr = std::numeric_limits<float>::infinity();
          float min_rf = std::numeric_limits<float>::infinity();
          for (const auto* lf : g) {
            node.loads.push_back(lf->pin);
            const float rr = timing.pinRequired(lf->pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const float rf = timing.pinRequired(lf->pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
            if (std::isfinite(rr)) min_rr = std::min(min_rr, rr);
            if (std::isfinite(rf)) min_rf = std::min(min_rf, rf);
          }
          const float stage_d = (lci ? lci->drive_res_ohm : scale.r_typ) * req_c +
                                (prefer_inv_leaves ? 0.25f : 0.40f) * scale.d_fo4;
          const float in_rr = prefer_inv_leaves ? (min_rf - stage_d) : (min_rr - stage_d);
          const float in_rf = prefer_inv_leaves ? (min_rr - stage_d) : (min_rf - stage_d);
          const bool need_parent_inv = (inv == 1) ^ prefer_inv_leaves;
          const size_t lidx = lplan.nodes.size();
          lplan.nodes.push_back(std::move(node));
          ss.push_back({false, ieco::kInvalidId, lidx, loc.x, loc.y,
                        lci ? lci->input_cap_f : scale.c_typ, in_rr, in_rf, need_parent_inv});
        }
      }
    }
    if (ss.empty() || ss.size() > 64u) return out;

    DualPolarityVgInput input;
    input.root_net = tree.root_net;
    input.driver_inst = tree.root_inst;
    input.root_x = tree.root_loc.x;
    input.root_y = tree.root_loc.y;
    input.dbu_per_micron = std::max(1, design.dbuPerMicron());
    input.ref_fo4_delay_s = scale.d_fo4;
    input.ref_input_cap_f = scale.c_typ;
    input.wire_res_per_m = parasitics.effectiveSignalResOhmPerM();
    input.wire_cap_per_m = parasitics.effectiveSignalCapFPerM();
    input.max_buffers = 16u;
    input.max_depth = 3u;
    input.preserve_frontier = true;
    input.enable_multi_topology = true;
    input.enable_area_aware_selection = true;
    input.enable_dp_physical_guards = true;
    input.resolve_buffer_site = resolve_site;
    input.repeaters = buildDualPolarityRepeaters(design, timing, candidates, scale, true, 12);
    if (input.repeaters.empty()) return out;
    populateTreeDriverCandidates(tree, design, timing, scale, candidates, include_driver_candidates,
                                 input);
    // Assign synthetic PinIds 0..ss.size()-1 to map upper VG nodes cleanly back to SuperSinks!
    for (size_t i = 0; i < ss.size(); ++i) {
      DualPolarityLoad ld;
      ld.pin = static_cast<ieco::PinId>(i);
      ld.x = ss[i].x;
      ld.y = ss[i].y;
      ld.capacitance_f = std::max(1e-16f, ss[i].cap_f);
      ld.required_rise_s = ss[i].req_r;
      ld.required_fall_s = ss[i].req_f;
      ld.inverted = ss[i].inverted;
      input.loads.push_back(ld);
    }
    (void)slew_ref;
    auto upper = solveDualPolarityVg(input, /*base_tree=*/nullptr);
    if (!upper.valid) return out;

    // Splice upper VG nodes above lplan.nodes:
    // Leaf nodes stay at indices 0..lplan.nodes.size()-1; upper nodes sit at base_off + k.
    const size_t base_off = lplan.nodes.size();
    ieco::BufferTreePlan merged;
    merged.net = tree.root_net;
    merged.nodes = std::move(lplan.nodes);
    for (const auto& un : upper.plan.nodes) {
      ieco::BufferTreeNode mn;
      mn.master = un.master;
      mn.location = un.location;
      for (size_t ch : un.children) mn.children.push_back(base_off + ch);
      for (ieco::PinId syn : un.loads) {
        const size_t si = static_cast<size_t>(syn);
        if (si >= ss.size()) continue;
        if (ss[si].is_raw) mn.loads.push_back(ss[si].raw_pin);
        else mn.children.push_back(ss[si].leaf_node_idx);
      }
      if (!mn.loads.empty() || !mn.children.empty()) {
        merged.nodes.push_back(std::move(mn));
      }
    }
    out.valid = !merged.nodes.empty();
    out.plan = std::move(merged);
    out.chosen_driver_master = upper.chosen_driver_master;
    out.root_slack_s = upper.root_slack_s;
    out.root_cap_f = upper.root_cap_f;
    out.repeater_count = static_cast<uint32_t>(out.plan.nodes.size());
    return out;
  };

  auto inv_res = buildForLeafPolarity(true);
  auto buf_res = buildForLeafPolarity(false);
  if (inv_res.valid && (!buf_res.valid || inv_res.root_slack_s >= buf_res.root_slack_s)) {
    return inv_res;
  }
  return buf_res;
}

// Topology E: Exact O(N) In-Place Polarity-Consistent BUF <-> INV DP (0 new cells, 0 new nets!).
// Matches ECC-Sizer `buildInPlacePolaritySwap`: converts serial BUF chains inside existing
// depth >= 2 trees into faster/smaller INV pairs with 100% formal polarity preservation
// (any net carrying direct non-repeater leaves is constrained to delta_polarity == 0).
struct InPlacePolaritySwapPlan {
  std::vector<std::pair<ieco::InstId, ieco::MasterId>> swaps;
};

InPlacePolaritySwapPlan buildInPlacePolaritySwap(
    const ExtractedRepeaterTree& tree, const ieco::DesignView& design,
    const ieco::TimingView& timing, const analysis::TechDesignScale& scale,
    const CellCandidates& candidates) {
  InPlacePolaritySwapPlan plan;
  if (tree.max_depth < 2u || tree.internal_repeaters.size() < 2u) return plan;

  // Build adjacency: net -> child repeaters + whether net has any direct non-repeater leaf.
  struct RepEdge {
    ieco::InstId inst = ieco::kInvalidId;
    ieco::NetId out_net = ieco::kInvalidId;
    bool orig_inv = false;
    ieco::MasterId best_buf = ieco::kInvalidId;
    ieco::MasterId best_inv = ieco::kInvalidId;
    double cost_buf = 1e9;
    double cost_inv = 1e9;
  };
  std::unordered_set<ieco::InstId> rep_set(tree.internal_repeaters.begin(),
                                           tree.internal_repeaters.end());
  std::unordered_map<ieco::NetId, std::vector<RepEdge>> net_children;
  std::unordered_map<ieco::NetId, bool> net_has_leaf;

  auto recordNet = [&](ieco::NetId net) {
    if (net == ieco::kInvalidId || !design.isNetAlive(net)) return;
    const ieco::PinId drv = design.netDriverPin(net);
    bool has_leaf = false;
    for (ieco::PinId p : design.netPins(net)) {
      if (p == drv || !design.isPinAlive(p)) continue;
      const ieco::InstId inst = design.pinIsIoPort(p) ? ieco::kInvalidId : design.pinInst(p);
      if (inst == ieco::kInvalidId || !rep_set.count(inst)) {
        has_leaf = true;
        continue;
      }
      if (design.isInstFixed(inst) || design.isInstDontTouch(inst) || design.isInstProtected(inst)) {
        has_leaf = true;
        continue;
      }
      ieco::NetId out_n = ieco::kInvalidId;
      for (ieco::PinId op : design.instPins(inst)) {
        if (design.isPinAlive(op) && design.pinDir(op) == ieco::PinDir::kOutput) {
          out_n = design.pinNet(op);
          break;
        }
      }
      if (out_n == ieco::kInvalidId || !design.isNetAlive(out_n)) continue;
      const ieco::MasterId cur_m = design.instMaster(inst);
      const bool orig_inv = timing.isMasterInverter(cur_m);
      const float load_c = std::max(scale.c_typ, timing.netTotalCap(out_n, ieco::CornerMode::kLate));
      const ieco::MasterId b_m = orig_inv ? selectTypedRepeater(candidates, false, load_c, true) : cur_m;
      const ieco::MasterId i_m = orig_inv ? cur_m : selectTypedRepeater(candidates, true, load_c, true);
      auto estCost = [&](ieco::MasterId m, bool is_inv) -> double {
        if (m == ieco::kInvalidId) return 1e9;
        const auto* ci = candidates.info(m);
        if (!ci) return 1e9;
        // Stage delay estimate + mild input-cap upstream cost; INV intrinsically ~30% faster than BUF
        const double intr = (is_inv ? 0.25 : 0.42) * std::max(1e-12, static_cast<double>(scale.d_fo4));
        return intr + static_cast<double>(ci->drive_res_ohm) * load_c +
               static_cast<double>(scale.r_typ) * static_cast<double>(ci->input_cap_f);
      };
      RepEdge re;
      re.inst = inst;
      re.out_net = out_n;
      re.orig_inv = orig_inv;
      re.best_buf = b_m;
      re.best_inv = i_m;
      re.cost_buf = estCost(b_m, false);
      re.cost_inv = estCost(i_m, true);
      net_children[net].push_back(re);
    }
    net_has_leaf[net] = has_leaf;
  };
  recordNet(tree.root_net);
  for (ieco::NetId n : tree.internal_nets) recordNet(n);

  // Postorder DP: dp[net][d] = min total cost of subtree rooted at `net` with polarity flip d in {0,1}
  std::unordered_map<ieco::NetId, std::array<double, 2>> dp;
  std::unordered_map<ieco::NetId, std::array<std::vector<int>, 2>> choice;
  std::unordered_set<ieco::NetId> visiting;

  std::function<void(ieco::NetId)> solveDp = [&](ieco::NetId net) {
    if (dp.count(net) || !visiting.insert(net).second) return;
    const auto& kids = net_children[net];
    for (const auto& e : kids) solveDp(e.out_net);
    std::array<double, 2> cost = {0.0, 0.0};
    std::array<std::vector<int>, 2> ch;
    ch[0].assign(kids.size(), 0);
    ch[1].assign(kids.size(), 0);
    const bool lock_zero = (net == tree.root_net) || net_has_leaf[net];
    for (int d_in = 0; d_in < 2; ++d_in) {
      if (d_in == 1 && lock_zero) {
        cost[1] = 1e9;
        continue;
      }
      double sum = 0.0;
      for (size_t k = 0; k < kids.size(); ++k) {
        const auto& e = kids[k];
        const auto& child_dp = dp[e.out_net];
        double best_k = 1e9;
        int best_dout = 0;
        for (int d_out = 0; d_out < 2; ++d_out) {
          if (child_dp[d_out] >= 1e8) continue;
          const bool need_inv = e.orig_inv ^ (d_in != d_out);
          const double edge_c = need_inv ? e.cost_inv : e.cost_buf;
          if (edge_c + child_dp[d_out] < best_k) {
            best_k = edge_c + child_dp[d_out];
            best_dout = d_out;
          }
        }
        sum += best_k;
        ch[d_in][k] = best_dout;
      }
      cost[d_in] = sum;
    }
    dp[net] = cost;
    choice[net] = std::move(ch);
  };
  solveDp(tree.root_net);
  if (!dp.count(tree.root_net) || dp[tree.root_net][0] >= 1e8) return plan;

  // Backtrack optimal delta[net] from root (d_in = 0) and collect actual polarity/master swaps.
  std::function<void(ieco::NetId, int)> backtrack = [&](ieco::NetId net, int d_in) {
    const auto& kids = net_children[net];
    const auto& ch = choice[net][d_in];
    for (size_t k = 0; k < kids.size(); ++k) {
      const auto& e = kids[k];
      const int d_out = ch[k];
      const bool need_inv = e.orig_inv ^ (d_in != d_out);
      const ieco::MasterId tgt = need_inv ? e.best_inv : e.best_buf;
      if (tgt != ieco::kInvalidId && tgt != design.instMaster(e.inst)) {
        plan.swaps.emplace_back(e.inst, tgt);
      }
      backtrack(e.out_net, d_out);
    }
  };
  backtrack(tree.root_net, 0);
  return plan;
}

// Fast bottom-up NLDM co-sizing of newly inserted repeaters inside an active TrialScope
// (port of ECC-Sizer `analyticSizeRepeaterTree`).
void analyticSizeRepeaterTreeInTrial(const ieco::DesignView& design_const,
                                     ieco::DesignView& design,
                                     const ieco::TimingView& timing,
                                     const analysis::TechDesignScale& scale,
                                     const CellCandidates& candidates,
                                     std::span<const ieco::InstId> inserted_bufs,
                                     legalizer::IncrementalAbacus* abacus) {
  (void)design_const;
  const float slew_ref = std::max(scale.slew_typ, 10e-12f);
  // Process bottom-up (leaf repeaters first, then trunks so trunk sees updated child Cin!).
  for (ieco::InstId bi : inserted_bufs) {
    if (bi == ieco::kInvalidId || !design.isInstAlive(bi)) continue;
    const ieco::MasterId cur_m = design.instMaster(bi);
    const bool is_inv = timing.isMasterInverter(cur_m);
    ieco::NetId in_n = ieco::kInvalidId, out_n = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(bi)) {
      if (!design.isPinAlive(p)) continue;
      if (design.pinDir(p) == ieco::PinDir::kInput) in_n = design.pinNet(p);
      else if (design.pinDir(p) == ieco::PinDir::kOutput) out_n = design.pinNet(p);
    }
    if (out_n == ieco::kInvalidId || !design.isNetAlive(out_n)) continue;
    const float load_c = std::max(scale.c_typ, timing.netTotalCap(out_n, ieco::CornerMode::kLate));
    float up_r = scale.r_typ;
    if (in_n != ieco::kInvalidId && design.isNetAlive(in_n)) {
      const ieco::PinId ud = design.netDriverPin(in_n);
      if (ud != ieco::kInvalidId && !design.pinIsIoPort(ud)) {
        const ieco::InstId ui = design.pinInst(ud);
        if (ui != ieco::kInvalidId && design.isInstAlive(ui)) {
          up_r = std::max(1.0f, timing.masterDriveResistance(design.instMaster(ui)));
        }
      }
    }
    ieco::MasterId best_m = cur_m;
    double best_cost = std::numeric_limits<double>::infinity();
    const auto eqs = candidates.equivMasters(cur_m);
    int max_vt = -1;
    for (ieco::MasterId em : eqs) {
      const auto* ci = candidates.info(em);
      if (ci && !ci->is_delay_cell) max_vt = std::max(max_vt, ci->vt_rank);
    }
    for (ieco::MasterId em : eqs) {
      const auto* ci = candidates.info(em);
      if (!ci || ci->is_delay_cell || ci->is_inverter != is_inv) continue;
      if (candidates.vtGroups().count > 1 && max_vt >= 0 && ci->vt_rank != max_vt) continue;
      if (std::isfinite(ci->max_cap_f) && ci->max_cap_f > 0.0f && load_c > 0.90f * ci->max_cap_f) {
        continue;
      }
      // Evaluate exact NLDM delay + upstream Cin delay!
      std::string in_t, out_t;
      for (const auto& t : design.masterTermNames(em)) {
        if (!timing.masterOutputFunction(em, t).empty()) out_t = t;
        else if (in_t.empty() && timing.masterPinCap(em, t) > 0.0f) in_t = t;
      }
      if (in_t.empty() || out_t.empty()) continue;
      const auto pr = timing.predictCellArc(em, in_t, out_t, load_c, slew_ref,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto pf = timing.predictCellArc(em, in_t, out_t, load_c, slew_ref,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (!pr.valid && !pf.valid) continue;
      const double d_cell = std::max(pr.valid ? static_cast<double>(pr.delay_s) : 0.0,
                                     pf.valid ? static_cast<double>(pf.delay_s) : 0.0);
      const double cost = d_cell + static_cast<double>(up_r) * static_cast<double>(ci->input_cap_f);
      if (cost < best_cost) {
        best_cost = cost;
        best_m = em;
      }
    }
    if (best_m != cur_m) {
      const int32_t old_w = design.masterSize(cur_m).w;
      const int32_t new_w = design.masterSize(best_m).w;
      if (design.replaceMaster(bi, best_m) && abacus && new_w != old_w) {
        abacus->resizeCell(bi, new_w);
      }
    }
  }
}

bool isNetBypassEligible(const ieco::DesignView& design, const ieco::TimingView& timing,
                         ieco::NetId nid) {
  if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
      timing.isClockNet(nid) || design.isDontTouchNet(nid)) {
    return false;
  }
  const ieco::PinId drv = design.netDriverPin(nid);
  if (drv == ieco::kInvalidId || !design.isPinAlive(drv) || timing.isClockPin(drv)) {
    return false;
  }
  uint32_t non_io_drvs = 0;
  for (ieco::PinId p : design.netPins(nid)) {
    if (!design.isPinAlive(p)) continue;
    if (design.pinDir(p) == ieco::PinDir::kInout) return false;
    if (!design.pinIsIoPort(p) && design.pinDir(p) == ieco::PinDir::kOutput) ++non_io_drvs;
  }
  if (non_io_drvs > 1u) return false;
  if (!design.pinIsIoPort(drv)) {
    const ieco::InstId di = design.pinInst(drv);
    if (di != ieco::kInvalidId && design.isInstAlive(di) &&
        timing.isMasterClockGating(design.instMaster(di))) {
      return false;
    }
  }
  return true;
}

struct RepeaterEndpoints {
  bool is_inv = false;
  ieco::NetId in_net = ieco::kInvalidId;
  ieco::NetId out_net = ieco::kInvalidId;
  ieco::PinId in_pin = ieco::kInvalidId;
  ieco::PinId out_pin = ieco::kInvalidId;
};

bool hasUniqueSignalDriver(const ieco::DesignView& design, ieco::NetId net,
                           ieco::PinId* out_drv = nullptr) {
  if (net == ieco::kInvalidId || !design.isNetAlive(net)) return false;
  ieco::PinId drv = ieco::kInvalidId;
  uint32_t drv_cnt = 0;
  for (ieco::PinId p : design.netPins(net)) {
    if (!design.isPinAlive(p)) continue;
    const auto dir = design.pinDir(p);
    const bool is_io = design.pinIsIoPort(p);
    const bool is_drv = is_io ? (dir == ieco::PinDir::kInput || dir == ieco::PinDir::kInout)
                              : (dir == ieco::PinDir::kOutput || dir == ieco::PinDir::kInout);
    if (is_drv) {
      drv = p;
      ++drv_cnt;
      if (drv_cnt > 1u) return false;
    }
  }
  if (drv_cnt != 1u || drv == ieco::kInvalidId) return false;
  if (out_drv) *out_drv = drv;
  return true;
}

bool netHasIoPort(const ieco::DesignView& design, ieco::NetId net) {
  if (net == ieco::kInvalidId || !design.isNetAlive(net)) return false;
  for (ieco::PinId p : design.netPins(net)) {
    if (design.isPinAlive(p) && design.pinIsIoPort(p)) return true;
  }
  return false;
}

/// Centralized RTO repeater eligibility helper (checks fixed, dont-touch, protected,
/// sequential, clock-gating, delay cells, CTS/hold/uskew naming, single signal input/output,
/// unique non-clock drivers, non-clock/non-dont-touch nets, and IO-to-IO bridge safety).
bool isRemovableRepeater(const ieco::DesignView& design, const ieco::TimingView& timing,
                         ieco::InstId inst, bool require_buffer_only,
                         RepeaterEndpoints* out_ep = nullptr) {
  if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || design.isInstFixed(inst) ||
      design.isInstDontTouch(inst) || design.isInstProtected(inst) ||
      design.isInstSequential(inst)) {
    return false;
  }
  const ieco::MasterId mid = design.instMaster(inst);
  const bool is_buf = timing.isMasterBuffer(mid);
  const bool is_inv = timing.isMasterInverter(mid);
  if (require_buffer_only ? !is_buf : (!is_buf && !is_inv)) return false;
  if (timing.isMasterClockGating(mid)) return false;
  if (analysis::isDelayCellName(design.masterName(mid))) return false;
  const std::string_view iname = design.instName(inst);
  if (iname.rfind("cts_flow_", 0) == 0 || iname.rfind("uskew_", 0) == 0 ||
      iname.rfind("hold_", 0) == 0) {
    return false;
  }
  uint32_t in_cnt = 0;
  uint32_t out_cnt = 0;
  ieco::PinId in_pin = ieco::kInvalidId;
  ieco::PinId out_pin = ieco::kInvalidId;
  ieco::NetId in_net = ieco::kInvalidId;
  ieco::NetId out_net = ieco::kInvalidId;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    const auto dir = design.pinDir(p);
    if (dir == ieco::PinDir::kInput) {
      in_pin = p;
      in_net = design.pinNet(p);
      ++in_cnt;
    } else if (dir == ieco::PinDir::kOutput) {
      out_pin = p;
      out_net = design.pinNet(p);
      ++out_cnt;
    } else {
      return false;
    }
  }
  if (in_cnt != 1u || out_cnt != 1u || in_net == ieco::kInvalidId ||
      out_net == ieco::kInvalidId || in_net == out_net || !design.isNetAlive(in_net) ||
      !design.isNetAlive(out_net)) {
    return false;
  }
  if (design.isClockNet(in_net) || timing.isClockNet(in_net) || design.isClockNet(out_net) ||
      timing.isClockNet(out_net) || design.isDontTouchNet(in_net) ||
      design.isDontTouchNet(out_net)) {
    return false;
  }
  if (timing.isClockPin(in_pin) || timing.isClockPin(out_pin)) return false;
  ieco::PinId in_drv = ieco::kInvalidId;
  ieco::PinId out_drv = ieco::kInvalidId;
  if (!hasUniqueSignalDriver(design, in_net, &in_drv) || timing.isClockPin(in_drv)) return false;
  if (!hasUniqueSignalDriver(design, out_net, &out_drv) || out_drv != out_pin) return false;
  if (netHasIoPort(design, in_net) && netHasIoPort(design, out_net)) return false;
  if (out_ep) {
    out_ep->is_inv = is_inv;
    out_ep->in_net = in_net;
    out_ep->out_net = out_net;
    out_ep->in_pin = in_pin;
    out_ep->out_pin = out_pin;
  }
  return true;
}

bool isClimbableRepeater(const ieco::DesignView& design, const ieco::TimingView& timing,
                         ieco::InstId inst, bool& out_is_inv, ieco::NetId& out_in_net) {
  out_is_inv = false;
  out_in_net = ieco::kInvalidId;
  RepeaterEndpoints ep;
  if (!isRemovableRepeater(design, timing, inst, /*require_buffer_only=*/false, &ep)) {
    return false;
  }
  out_is_inv = ep.is_inv;
  out_in_net = ep.in_net;
  return true;
}

/// Topology G: Endpoint-to-Root Zero-Demolition Critical-Branch Fast-Track Bypass.
/// Discovers buried critical leaves (depth >= 2) strictly bottom-up from worst violating
/// path endpoints (`O(|crit_pins| * depth)` — works on 10,000+ leaf HFN trees without
/// demolishing bulk repeaters!), evaluates Variant 0 (0-buffer direct tap), Variant 1
/// (1-stage polarity-aware express lane), and Variant 2 (2-stage INV->INV express highway)
/// at both `root_net` and the strongest `depth-1` trunk net, strictly via `DesignView`
/// transactions + `WaveDrvTracker` 100% pin DRV verification + apples-to-apples Steiner baseline!
/// Transactional per-edit 3D GR + CapTable3D RC commit guard shared by Phase 0 bypass/isolation,
/// Strategy 1b per-buffer dissolve, and Direct critical-path dissolve when `per_tree_gr_mode` is
/// active. Ensures zero 2D->3D out-of-transaction dirty-net leaks into subsequent trees and
/// preserves exact 3D CapTable RC across every touched and collateral net on commit or rollback.
template <typename ApplyFn>
bool commitPerEditWithGrGuard(analysis::LocalConeEvaluator& eval,
                              const RepeaterTreeOptOptions& opts,
                              const std::vector<ieco::NetId>& seed_nets,
                              ApplyFn&& apply_fn) {
  auto& design = eval.design();
  auto& timing = eval.timing();
  auto& routing = eval.routing();
  eval.parasitics().setRoutingView(&routing);

  if (routing.dirtyNetCount() > 0) {
    std::vector<ieco::NetId> pre_refresh = routing.dirtyNets();
    std::vector<ieco::NetId> pre_touched;
    routing.updateDirtyNets(0, &pre_touched);
    pre_refresh.insert(pre_refresh.end(), pre_touched.begin(), pre_touched.end());
    eval.parasitics().refreshGlobalRouteNetsRc(pre_refresh);
    timing.updateIncremental();
  }

  const uint32_t pre_slots = design.numNetSlots();
  const auto gr_before = timing.globalMetrics();
  const double gr_ovf_before = routing.totalOverflow();
  const bool use_exact_egr = routing.isUsingExactEgr();
  ieco::RouteSnapshot gr_snap;
  if (use_exact_egr) {
    gr_snap = routing.snapshotRoutes(seed_nets);
    gr_snap.saved_trees.clear();
  }

  ieco::EcoTransaction edit_tx(design);
  if (eval.abacus()) eval.abacus()->beginTx();
  std::unordered_set<ieco::NetId> dirty_nets(seed_nets.begin(), seed_nets.end());
  bool ok = apply_fn(dirty_nets);
  if (ok && eval.abacus()) {
    std::vector<ieco::InstId> moved;
    eval.abacus()->applyPendingToDb(&moved);
    for (ieco::InstId mi : moved) {
      if (!design.isInstAlive(mi)) continue;
      for (ieco::PinId p : design.instPins(mi)) {
        const ieco::NetId nn = design.pinNet(p);
        if (nn != ieco::kInvalidId && design.isNetAlive(nn) && !design.isClockNet(nn) &&
            !timing.isClockNet(nn)) {
          dirty_nets.insert(nn);
        }
      }
    }
    if (!eval.abacus()->verifyTouchedSubrows()) ok = false;
  }

  std::unordered_set<ieco::NetId> all_trial_dirty = dirty_nets;
  for (ieco::NetId rn : routing.dirtyNets()) {
    if (rn != ieco::kInvalidId) all_trial_dirty.insert(rn);
  }
  std::vector<ieco::NetId> trial_dirty_nets(all_trial_dirty.begin(), all_trial_dirty.end());
  std::sort(trial_dirty_nets.begin(), trial_dirty_nets.end());
  std::vector<ieco::NetId> restore_nets;
  restore_nets.reserve(trial_dirty_nets.size());
  for (ieco::NetId dn : trial_dirty_nets) {
    if (dn < pre_slots) restore_nets.push_back(dn);
  }
  if (!use_exact_egr && !restore_nets.empty()) {
    gr_snap = routing.snapshotRoutes(restore_nets);
    gr_snap.saved_trees.clear();
  }

  bool gr_accepted = false;
  if (ok) {
    for (ieco::NetId dn : dirty_nets) {
      if (dn != ieco::kInvalidId) routing.markDirtyNet(dn);
    }
    std::vector<ieco::NetId> gr_touched;
    routing.updateDirtyNets(0, &gr_touched);
    std::vector<ieco::NetId> fwd_refresh = trial_dirty_nets;
    fwd_refresh.insert(fwd_refresh.end(), gr_touched.begin(), gr_touched.end());
    eval.parasitics().refreshGlobalRouteNetsRc(fwd_refresh);
    timing.updateIncremental();

    const auto gr_after = timing.globalMetrics();
    const double gr_ovf_after = routing.totalOverflow();
    const float tns_tol_s = std::max(5e-12f, 0.002f * std::abs(gr_before.setup_tns));
    const bool gr_wns_ok = gr_after.setup_wns >= gr_before.setup_wns - 1.5e-12f;
    const bool gr_tns_ok = gr_after.setup_tns >= gr_before.setup_tns - tns_tol_s;
    const bool gr_progress =
        (gr_after.setup_wns > gr_before.setup_wns + 0.5e-12f) ||
        (gr_after.setup_tns > gr_before.setup_tns + 2.0e-12f) ||
        (gr_after.slew_violations + gr_after.cap_violations + gr_after.fanout_violations <
         gr_before.slew_violations + gr_before.cap_violations + gr_before.fanout_violations);
    const bool gr_hold_ok =
        !opts.check_hold ||
        gr_after.hold_wns >= std::min(gr_before.hold_wns, opts.hold_margin_s) - 1.5e-12f;
    const bool gr_drv_ok =
        gr_after.slew_violations <= gr_before.slew_violations &&
        gr_after.cap_violations <= gr_before.cap_violations &&
        gr_after.fanout_violations <= gr_before.fanout_violations;
    const bool gr_ovf_ok =
        gr_ovf_after <= std::max(gr_ovf_before + 12.0, gr_ovf_before * 1.03);
    gr_accepted = gr_wns_ok && gr_tns_ok && gr_progress && gr_hold_ok && gr_drv_ok && gr_ovf_ok;
  }

  if (gr_accepted) {
    edit_tx.commit();
    if (eval.abacus()) eval.abacus()->commitTx();
    if (gr_snap.snapshot_id) routing.releaseSnapshot(gr_snap);
    return true;
  }

  const uint32_t post_slots = design.numNetSlots();
  eval.parasitics().eraseNetsFrom(pre_slots);
  for (ieco::NetId net = pre_slots; net < post_slots; ++net) {
    if (design.isNetAlive(net)) timing.clearNetParasitics(net);
  }
  if (eval.abacus()) eval.abacus()->rollbackTx();
  edit_tx.rollback();
  std::vector<ieco::NetId> post_rb_refresh = restore_nets;
  if (gr_snap.snapshot_id) {
    std::vector<ieco::NetId> gr_restored;
    routing.restoreRoutes(gr_snap, &gr_restored);
    for (ieco::NetId net = pre_slots; net < post_slots; ++net) routing.markDirtyNet(net);
    const std::vector<ieco::NetId> leftover = routing.dirtyNets();
    std::vector<ieco::NetId> gr_cleanup;
    routing.updateDirtyNets(0, &gr_cleanup);
    routing.releaseSnapshot(gr_snap);
    post_rb_refresh.insert(post_rb_refresh.end(), leftover.begin(), leftover.end());
    post_rb_refresh.insert(post_rb_refresh.end(), gr_restored.begin(), gr_restored.end());
    post_rb_refresh.insert(post_rb_refresh.end(), gr_cleanup.begin(), gr_cleanup.end());
  }
  eval.parasitics().refreshGlobalRouteNetsRc(post_rb_refresh);
  timing.updateIncremental();
  return false;
}

void runCriticalBranchBypassPass(analysis::LocalConeEvaluator& eval,
                                 const analysis::TechDesignScale& scale,
                                 const CellCandidates& candidates,
                                 const RepeaterTreeOptOptions& opts,
                                 double& remaining_dbu2, RepeaterTreeOptResult& res) {
  auto& design = eval.design();
  auto& timing = eval.timing();
  const ieco::RoutingView* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;
  const bool per_tree_gr_mode =
      opts.use_gr_routes && opts.verify_per_tree_gr && eval.routing().isAttached();

  const float d_fo4 = std::max(scale.d_fo4, 20e-12f);
  const int32_t dbu = std::max(1, design.dbuPerMicron());
  const double dbu_per_m = static_cast<double>(dbu) * 1e6;
  const double wire_c_per_dbu =
      std::max(0.0, eval.parasitics().effectiveSignalCapFPerM()) / dbu_per_m;
  const double wire_r_per_dbu =
      std::max(0.0, eval.parasitics().effectiveSignalResOhmPerM()) / dbu_per_m;
  const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
  int64_t direct_max_hpwl = int64_t(60) * row_h;
  if (wire_r_per_dbu > 0.0 && wire_c_per_dbu > 0.0) {
    const double l_elmore =
        std::sqrt((0.8 * static_cast<double>(d_fo4)) / (wire_r_per_dbu * wire_c_per_dbu));
    if (std::isfinite(l_elmore) && l_elmore > 0.0) {
      direct_max_hpwl = std::clamp<int64_t>(static_cast<int64_t>(std::llround(l_elmore)),
                                            int64_t(25) * row_h, int64_t(120) * row_h);
    }
  }
  const uint32_t rep_fo_cap = std::clamp<uint32_t>(
      opts.max_fanout_per_leaf_buf > 0 ? opts.max_fanout_per_leaf_buf : 16u, 6u, 32u);

  struct BuriedLeaf {
    ieco::PinId pin = ieco::kInvalidId;
    ieco::NetId leaf_net = ieco::kInvalidId;
    ieco::PointDbu loc{};
    float slack_s = 0.0f;
    float cap_f = 0.0f;
    bool inverted = false;
    uint32_t depth = 0;
    // Ancestor repeaters along the climbed path from `leaf_net` up to `root_net`:
    // MUST be included in TrialScope `seeds` so FrozenConeBoundary unfreezes their
    // required times when `pin` detaches (otherwise `rep1/A` retains stale pre-bypass
    // negative RAT and creates a phantom WNS regression!).
    std::vector<ieco::InstId> chain_repeaters;
  };
  struct RootGroup {
    ieco::NetId root_net = ieco::kInvalidId;
    ieco::PinId root_drv = ieco::kInvalidId;
    ieco::PointDbu root_loc{};
    float worst_slack_s = std::numeric_limits<float>::infinity();
    uint32_t max_depth = 0;
    std::vector<BuriedLeaf> leaves;
    std::unordered_set<ieco::PinId> seen_pins;
  };

  // 1. Endpoint-to-root bottom-up discovery across top critical path ends.
  const uint32_t max_paths = std::max<uint32_t>(16u, opts.crit_bypass_max_paths);
  const auto crit_ends = timing.findPathEnds(ieco::CornerMode::kLate, max_paths);
  std::unordered_map<ieco::NetId, RootGroup> groups;

  auto tryRegisterLeafPin = [&](ieco::PinId p) {
    if (!design.isPinAlive(p) || design.pinIsIoPort(p) ||
        design.pinDir(p) != ieco::PinDir::kInput) {
      return;
    }
    const ieco::InstId sink_inst = design.pinInst(p);
    if (sink_inst == ieco::kInvalidId || !design.isInstAlive(sink_inst)) return;
    // Only capture actual leaf sinks (not internal climbable repeaters themselves).
    {
      bool dummy_inv = false;
      ieco::NetId dummy_in = ieco::kInvalidId;
      if (isClimbableRepeater(design, timing, sink_inst, dummy_inv, dummy_in)) return;
    }
    const ieco::NetId leaf_net = design.pinNet(p);
    if (!isNetBypassEligible(design, timing, leaf_net)) return;
    const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    if (!std::isfinite(sl) || sl >= opts.slack_cutoff_s) return;

    // Climb upward through single-input BUF/INV drivers EVEN across multi-fanout parent nets!
    ieco::NetId cur_net = leaf_net;
    bool inv_parity = false;
    uint32_t depth = 0;
    std::unordered_set<ieco::NetId> climb_seen{cur_net};
    std::vector<ieco::InstId> chain_reps;
    bool hit_climb_cap = false;
    while (true) {
      const ieco::PinId dp = design.netDriverPin(cur_net);
      if (dp == ieco::kInvalidId || design.pinIsIoPort(dp)) break;
      const ieco::InstId di = design.pinInst(dp);
      bool is_inv = false;
      ieco::NetId parent_net = ieco::kInvalidId;
      if (!isClimbableRepeater(design, timing, di, is_inv, parent_net)) break;
      if (!isNetBypassEligible(design, timing, parent_net)) break;
      if (!climb_seen.insert(parent_net).second) break;
      if (depth >= 32u) {
        hit_climb_cap = true;
        break;
      }
      chain_reps.push_back(di);
      if (is_inv) inv_parity = !inv_parity;
      cur_net = parent_net;
      ++depth;
    }
    if (hit_climb_cap || depth == 0u) return;
    // Allow depth == 1 ONLY when the shared repeater has side-load fanout (FO >= 4) so
    // critical sinks can shed heavy shared branch capacitance via direct tap or parallel
    // express repeater off `root_net`, while preserving depth >= 2 multi-stage bypass!
    if (depth == 1u) {
      const ieco::PinId ldrv = design.netDriverPin(leaf_net);
      uint32_t leaf_fo = 0u;
      for (ieco::PinId lp : design.netPins(leaf_net)) {
        if (lp != ldrv && design.isPinAlive(lp) &&
            (design.pinIsIoPort(lp) || design.pinDir(lp) == ieco::PinDir::kInput)) {
          ++leaf_fo;
        }
      }
      if (leaf_fo < 4u) return;
    }

    const ieco::PinId root_drv = design.netDriverPin(cur_net);
    if (root_drv == ieco::kInvalidId || !design.isPinAlive(root_drv)) return;

    auto& grp = groups[cur_net];
    if (grp.root_net == ieco::kInvalidId) {
      grp.root_net = cur_net;
      grp.root_drv = root_drv;
      grp.root_loc = design.pinLocation(root_drv);
    }
    auto addPin = [&](ieco::PinId lp, float lsl) {
      if (!grp.seen_pins.insert(lp).second) return;
      BuriedLeaf bl;
      bl.pin = lp;
      bl.leaf_net = leaf_net;
      bl.loc = design.pinLocation(lp);
      bl.slack_s = lsl;
      bl.cap_f = std::max(0.0f, timing.pinInputCap(lp, ieco::CornerMode::kLate));
      bl.inverted = inv_parity;
      bl.depth = depth;
      bl.chain_repeaters = chain_reps;
      grp.worst_slack_s = std::min(grp.worst_slack_s, lsl);
      grp.max_depth = std::max(grp.max_depth, depth);
      grp.leaves.push_back(std::move(bl));
    };
    addPin(p, sl);

    // Also capture tight sibling non-repeater pins sitting on the exact same `leaf_net`
    // so twin critical pins on one leaf buffer are bypassed together cleanly.
    const ieco::PinId ldrv = design.netDriverPin(leaf_net);
    for (ieco::PinId sib : design.netPins(leaf_net)) {
      if (sib == p || sib == ldrv || !design.isPinAlive(sib) || design.pinIsIoPort(sib)) continue;
      if (design.pinDir(sib) != ieco::PinDir::kInput) continue;
      const ieco::InstId sinst = design.pinInst(sib);
      bool dummy_inv = false;
      ieco::NetId dummy_in = ieco::kInvalidId;
      if (isClimbableRepeater(design, timing, sinst, dummy_inv, dummy_in)) continue;
      const float sib_sl = timing.pinWorstSlack(sib, ieco::CornerMode::kLate);
      if (std::isfinite(sib_sl) && sib_sl <= sl + 1.5f * d_fo4) {
        addPin(sib, sib_sl);
      }
    }
  };

  for (const auto& pe : crit_ends) {
    if (pe.slack_s >= opts.slack_cutoff_s) break;
    for (ieco::PinId p : pe.path_pins) {
      tryRegisterLeafPin(p);
    }
  }
  std::vector<RootGroup> ordered;
  ordered.reserve(groups.size());
  for (auto& [_, g] : groups) {
    if (!g.leaves.empty()) ordered.push_back(std::move(g));
  }
  std::sort(ordered.begin(), ordered.end(), [](const RootGroup& a, const RootGroup& b) {
    if (a.worst_slack_s != b.worst_slack_s) return a.worst_slack_s < b.worst_slack_s;
    return a.max_depth > b.max_depth;
  });

  const bool gr_congested_now = false;
  (void)rv;
  const size_t hard_cap = std::max<size_t>(4u, opts.crit_bypass_max_leaves);

  for (auto& grp : ordered) {
    if (res.trees_committed >= opts.max_commits) break;
    if (!isNetBypassEligible(design, timing, grp.root_net)) continue;

    // Refresh live slacks & filter leaves that are still alive and buried.
    std::vector<BuriedLeaf> alive_leaves;
    alive_leaves.reserve(grp.leaves.size());
    float live_worst = std::numeric_limits<float>::infinity();
    for (auto lf : grp.leaves) {
      if (!design.isPinAlive(lf.pin) || !design.isNetAlive(lf.leaf_net)) continue;
      if (design.pinNet(lf.pin) != lf.leaf_net || lf.leaf_net == grp.root_net) continue;
      const float sl = timing.pinWorstSlack(lf.pin, ieco::CornerMode::kLate);
      if (!std::isfinite(sl) || sl >= opts.slack_cutoff_s) continue;
      lf.slack_s = sl;
      live_worst = std::min(live_worst, sl);
      alive_leaves.push_back(lf);
    }
    if (alive_leaves.empty() || !std::isfinite(live_worst)) continue;

    std::sort(alive_leaves.begin(), alive_leaves.end(),
              [](const BuriedLeaf& a, const BuriedLeaf& b) { return a.slack_s < b.slack_s; });
    size_t n_tight = 0;
    for (const auto& lf : alive_leaves) {
      if (lf.slack_s <= live_worst + 0.50f * d_fo4) ++n_tight;
      else break;
    }
    // If > hard_cap buried leaves are tied at WNS, partial bypass would hurt the remaining
    // tied leaves via extra tap load -> skip cleanly.
    if (n_tight > hard_cap) continue;

    // Enumerate candidate tap points: (1) root_net, (2) strongest depth-1 repeater output.
    struct TapPoint {
      ieco::NetId net = ieco::kInvalidId;
      ieco::PinId drv = ieco::kInvalidId;
      ieco::PointDbu loc{};
      bool inverted = false;
      bool is_root = false;
      uint32_t free_fo = 0;
      uint32_t min_buried_depth = 2u;
    };
    std::vector<TapPoint> taps;
    auto countNetLoads = [&](ieco::NetId nid) -> uint32_t {
      const ieco::PinId dp = design.netDriverPin(nid);
      uint32_t cnt = 0;
      for (ieco::PinId np : design.netPins(nid)) {
        if (np != dp && design.isPinAlive(np)) ++cnt;
      }
      return cnt;
    };
    {
      const uint32_t rl = countNetLoads(grp.root_net);
      if (rl < rep_fo_cap) {
        taps.push_back({grp.root_net, grp.root_drv, grp.root_loc, false, true, rep_fo_cap - rl, 1u});
      }
    }
    if (grp.max_depth >= 3u) {
      ieco::NetId best_d1_net = ieco::kInvalidId;
      ieco::PinId best_d1_drv = ieco::kInvalidId;
      ieco::PointDbu best_d1_loc = grp.root_loc;
      bool best_d1_inv = false;
      uint32_t best_d1_free = 0;
      float best_d1_res = std::numeric_limits<float>::infinity();
      for (ieco::PinId np : design.netPins(grp.root_net)) {
        if (np == grp.root_drv || !design.isPinAlive(np) || design.pinIsIoPort(np)) continue;
        const ieco::InstId ri = design.pinInst(np);
        bool is_inv = false;
        ieco::NetId dummy_in = ieco::kInvalidId;
        if (!isClimbableRepeater(design, timing, ri, is_inv, dummy_in)) continue;
        ieco::PinId out_p = ieco::kInvalidId;
        ieco::NetId out_n = ieco::kInvalidId;
        for (ieco::PinId rp : design.instPins(ri)) {
          if (design.isPinAlive(rp) && design.pinDir(rp) == ieco::PinDir::kOutput) {
            out_p = rp;
            out_n = design.pinNet(rp);
            break;
          }
        }
        if (!isNetBypassEligible(design, timing, out_n) || out_p == ieco::kInvalidId) continue;
        const uint32_t loads = countNetLoads(out_n);
        if (loads >= rep_fo_cap) continue;
        const float r = timing.masterDriveResistance(design.instMaster(ri), ieco::CornerMode::kLate);
        if (std::isfinite(r) && r > 0.0f && r < best_d1_res) {
          best_d1_res = r;
          best_d1_net = out_n;
          best_d1_drv = out_p;
          best_d1_loc = design.pinLocation(out_p);
          best_d1_inv = is_inv;
          best_d1_free = rep_fo_cap - loads;
        }
      }
      if (best_d1_net != ieco::kInvalidId && best_d1_free >= 1u) {
        taps.push_back({best_d1_net, best_d1_drv, best_d1_loc, best_d1_inv, false, best_d1_free,
                        grp.max_depth >= 4u ? 4u : 3u});
      }
    }
    if (taps.empty()) continue;

    struct BypassCand {
      TapPoint tap;
      std::vector<BuriedLeaf> leaves;
      ieco::BufferTreePlan plan;  // empty => Variant 0 (0-buffer direct tap!)
      bool is_direct = false;
      double score = -1e18;
    };
    BypassCand best_cand;

    const float local_util =
        opts.field_port ? opts.field_port->utilizationAt(grp.root_loc) : 0.0f;
    const bool allow_buf_insert =
        !gr_congested_now && !opts.only_area_neutral_rebuilds &&
        (local_util <= opts.max_local_utilization);

    auto applyBypassInTrial = [&](const TapPoint& tap, const std::vector<BuriedLeaf>& leaves,
                                  const ieco::BufferTreePlan& plan, bool is_direct,
                                  analysis::LocalConeEvaluator::TrialScope& trial,
                                  std::vector<ieco::NetId>& eval_nets,
                                  std::vector<ieco::NetId>& new_nets,
                                  uint32_t& inserted_cnt) -> bool {
      inserted_cnt = 0;
      // Step 1: Strictly transactional DesignView rewiring (NEVER raw OpenSTA pin edits!)
      for (const auto& lf : leaves) {
        if (!design.isPinAlive(lf.pin)) return false;
        if (!design.disconnectPin(lf.pin)) return false;
        if (!design.connectPin(lf.pin, tap.net)) return false;
      }
      if (is_direct) return true;

      // Step 2: Apply express BufferTreePlan on tap.net (all bypassed leaves now sit on tap.net!)
      ieco::BufferInsertionOptions bio;
      bio.buffer_name_prefix = "rto_byp";
      bio.net_name_prefix = "rto_bnet";
      const auto edits = design.applyBufferTree(plan, bio);
      if (!edits.ok || edits.insertions.empty()) return false;
      for (const auto& ins : edits.insertions) {
        if (ins.output_net != ieco::kInvalidId) {
          trial.trackCreatedNet(ins.output_net);
          eval_nets.push_back(ins.output_net);
          new_nets.push_back(ins.output_net);
        }
        if (eval.abacus() && ins.buffer != ieco::kInvalidId) {
          const auto loc = design.instLocation(ins.buffer);
          eval.abacus()->insertCell(ins.buffer, loc.x, loc.y);
        }
      }
      if (eval.abacus() && !trial.flushAbacusMoves()) return false;
      inserted_cnt = static_cast<uint32_t>(edits.insertions.size());
      return true;
    };

    struct BypassContext {
      std::vector<ieco::NetId> orig_nets;
      std::vector<ieco::NetId> ripple_nets;
      std::vector<ieco::InstId> seeds;
      std::vector<ieco::PinId> watched;
      std::vector<ieco::PinId> leaf_pins;
      std::vector<ieco::PinId> sibling_pins;
      std::vector<ieco::PinId> ancestor_tap_pins;
    };
    auto buildBypassContext = [&](const TapPoint& tap,
                                  const std::vector<BuriedLeaf>& leaves) -> BypassContext {
      BypassContext ctx;
      ctx.orig_nets.push_back(tap.net);
      std::unordered_set<ieco::NetId> orig_net_set{tap.net};
      std::unordered_set<ieco::InstId> seed_set;
      std::unordered_set<ieco::InstId> ancestor_reps;
      std::unordered_set<ieco::PinId> leaf_pin_set;
      auto addSeed = [&](ieco::PinId dp) {
        if (dp == ieco::kInvalidId || !design.isPinAlive(dp) || design.pinIsIoPort(dp)) return;
        const ieco::InstId di = design.pinInst(dp);
        if (di != ieco::kInvalidId && design.isInstAlive(di) && seed_set.insert(di).second) {
          ctx.seeds.push_back(di);
        }
      };
      addSeed(tap.drv);
      addSeed(grp.root_drv);
      for (const auto& lf : leaves) {
        leaf_pin_set.insert(lf.pin);
        ctx.leaf_pins.push_back(lf.pin);
        if (orig_net_set.insert(lf.leaf_net).second) {
          ctx.orig_nets.push_back(lf.leaf_net);
          addSeed(design.netDriverPin(lf.leaf_net));
        }
        for (ieco::InstId cr : lf.chain_repeaters) {
          if (cr != ieco::kInvalidId && design.isInstAlive(cr)) {
            ancestor_reps.insert(cr);
            if (seed_set.insert(cr).second) ctx.seeds.push_back(cr);
          }
        }
        if (!design.pinIsIoPort(lf.pin)) {
          const ieco::InstId li = design.pinInst(lf.pin);
          if (li != ieco::kInvalidId && design.isInstAlive(li) && seed_set.insert(li).second) {
            ctx.seeds.push_back(li);
          }
        }
      }

      // Build watched pins EXCLUDING upstream drivers (tap.drv, root_drv) and ancestor
      // repeater inputs (whose frozen pre-bypass required time in forward-only/bounded
      // TrialScopes still reflects the detached critical leaves!). Watch all bypassed
      // leaves AND all non-ancestor sibling sinks on tap.net and intermediate chain nets.
      std::unordered_set<ieco::PinId> wset;
      auto addWatch = [&](ieco::PinId wp, bool is_sibling) {
        if (wp != ieco::kInvalidId && design.isPinAlive(wp) && wset.insert(wp).second) {
          ctx.watched.push_back(wp);
          if (is_sibling) ctx.sibling_pins.push_back(wp);
        }
      };
      for (ieco::PinId lp : ctx.leaf_pins) addWatch(lp, /*is_sibling=*/false);

      for (ieco::PinId tp : design.netPins(tap.net)) {
        if (tp == tap.drv || !design.isPinAlive(tp) || leaf_pin_set.count(tp) > 0) continue;
        if (!design.pinIsIoPort(tp) && ancestor_reps.count(design.pinInst(tp)) > 0) {
          ctx.ancestor_tap_pins.push_back(tp);
          continue;
        }
        if (std::isfinite(timing.pinWorstSlack(tp, ieco::CornerMode::kLate))) {
          addWatch(tp, /*is_sibling=*/true);
        }
      }

      // Also track intermediate repeater output nets for 1-hop slew ripple DRV checks
      // and watch their non-ancestor critical sibling sinks (e.g. depth-1 siblings on rep1/Y).
      std::unordered_set<ieco::NetId> ripple_set;
      for (ieco::InstId cr : ancestor_reps) {
        for (ieco::PinId rp : design.instPins(cr)) {
          if (!design.isPinAlive(rp) || design.pinDir(rp) != ieco::PinDir::kOutput) continue;
          const ieco::NetId rnet = design.pinNet(rp);
          if (rnet == ieco::kInvalidId || !design.isNetAlive(rnet)) continue;
          if (orig_net_set.count(rnet) == 0 && ripple_set.insert(rnet).second) {
            ctx.ripple_nets.push_back(rnet);
          }
          size_t added = 0;
          for (ieco::PinId sp : design.netPins(rnet)) {
            if (sp == rp || !design.isPinAlive(sp) || leaf_pin_set.count(sp) > 0) continue;
            if (!design.pinIsIoPort(sp) && ancestor_reps.count(design.pinInst(sp)) > 0) continue;
            if (std::isfinite(timing.pinWorstSlack(sp, ieco::CornerMode::kLate))) {
              addWatch(sp, /*is_sibling=*/true);
              if (++added >= 128u) break;
            }
          }
        }
      }
      return ctx;
    };

    auto runVerifiedBypassTrial = [&](const TapPoint& tap, const std::vector<BuriedLeaf>& leaves,
                                      const ieco::BufferTreePlan& plan, bool is_direct,
                                      bool do_commit, double& out_score,
                                      uint32_t& out_inserted) -> bool {
      out_score = -1e18;
      out_inserted = 0;
      if (leaves.empty()) return false;
      double bypass_area = 0.0;
      if (!is_direct) {
        if (!allow_buf_insert || plan.nodes.empty()) return false;
        for (const auto& nd : plan.nodes) {
          if (nd.master == ieco::kInvalidId) return false;
          bypass_area += design.masterSize(nd.master).area();
          if (!analysis::fitsAreaChange(remaining_dbu2, bypass_area)) return false;
          if (opts.use_gr_routes && rv != nullptr && rv->congestionOverflowAt(nd.location) > 1.0f) {
            return false;
          }
          if (opts.field_port &&
              opts.field_port->utilizationAt(nd.location) > opts.max_local_utilization) {
            return false;
          }
          if (eval.abacus() && eval.abacus()->active() &&
              eval.abacus()->localDensityAt(nd.location.x, nd.location.y, 6 * dbu, 2) > 0.965) {
            return false;
          }
        }
      } else {
        if (opts.use_gr_routes && rv != nullptr && rv->congestionOverflowAt(tap.loc) > 2.0f) {
          return false;
        }
      }

      const BypassContext ctx = buildBypassContext(tap, leaves);

      // Capture pre-trial baselines (ancestor arrivals, per-sibling late slacks,
      // and per-pin early hold slacks across ALL leaves and siblings!).
      std::vector<float> anc_base_arr;
      anc_base_arr.reserve(ctx.ancestor_tap_pins.size());
      for (ieco::PinId ap : ctx.ancestor_tap_pins) {
        const float ar = timing.pinArrival(ap, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float af = timing.pinArrival(ap, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        float mx = -std::numeric_limits<float>::infinity();
        if (std::isfinite(ar)) mx = std::max(mx, ar);
        if (std::isfinite(af)) mx = std::max(mx, af);
        anc_base_arr.push_back(mx);
      }
      std::vector<float> sib_base_slk;
      std::vector<float> sib_base_hold;
      sib_base_slk.reserve(ctx.sibling_pins.size());
      sib_base_hold.reserve(ctx.sibling_pins.size());
      for (ieco::PinId sp : ctx.sibling_pins) {
        sib_base_slk.push_back(timing.pinWorstSlack(sp, ieco::CornerMode::kLate));
        sib_base_hold.push_back(timing.pinWorstSlack(sp, ieco::CornerMode::kEarly));
      }
      float leaf_base_worst = std::numeric_limits<float>::infinity();
      std::vector<float> leaf_base_hold;
      leaf_base_hold.reserve(ctx.leaf_pins.size());
      for (ieco::PinId lp : ctx.leaf_pins) {
        const float s = timing.pinWorstSlack(lp, ieco::CornerMode::kLate);
        if (std::isfinite(s)) leaf_base_worst = std::min(leaf_base_worst, s);
        leaf_base_hold.push_back(timing.pinWorstSlack(lp, ieco::CornerMode::kEarly));
      }

      // Capture 100% pure pre-mutation DRV baseline on EVERY affected net via WaveDrvTracker!
      WaveDrvTracker drv_tracker;
      for (ieco::NetId on : ctx.orig_nets) {
        drv_tracker.captureNetBaseline(design, timing, on);
        drv_tracker.bindNetToEdit(design, timing, on, 0u, /*is_direct=*/true);
      }
      for (ieco::NetId rn : ctx.ripple_nets) {
        drv_tracker.captureNetBaseline(design, timing, rn);
        drv_tracker.bindNetToEdit(design, timing, rn, 0u, /*is_direct=*/false);
      }

      const auto eval_base = (opts.use_gr_routes && rv != nullptr)
                                 ? eval.measureSteinerBaseline(ctx.seeds, ctx.watched, ctx.orig_nets)
                                 : eval.measureCone(ctx.watched, ctx.orig_nets);

      uint32_t inserted_cnt = 0;
      bool passed_2d = false;
      {
        analysis::LocalConeEvaluator::TrialScope trial(eval, ctx.seeds, ctx.orig_nets);
        std::vector<ieco::NetId> eval_nets = ctx.orig_nets;
        std::vector<ieco::NetId> new_nets;
        if (!applyBypassInTrial(tap, leaves, plan, is_direct, trial, eval_nets, new_nets,
                                inserted_cnt)) {
          return false;
        }

        const auto after = trial.evaluateTrial(ctx.watched, eval_nets);
        // 100% complete DRV verification across ALL pins on tap.net, old leaf nets, ripple & new nets!
        const auto drv_res = drv_tracker.analyzeCulprits(design, timing, /*existing_ratio_tol=*/0.005f);
        if (!drv_res.culprits.empty()) return false;
        for (ieco::NetId nn : new_nets) {
          if (!design.isNetAlive(nn)) continue;
          const NetDrvState nd = measureNetDrv(design, timing, nn);
          if (nd.cap_vios > 0 || nd.slew_vios > 0 || nd.worst_slew_ratio > 0.96f ||
              nd.worst_cap_ratio > 0.97f) {
            return false;
          }
        }
        const bool global_hold_ok =
            !opts.check_hold ||
            after.global_hold_wns >=
                std::min(eval_base.global_hold_wns, opts.hold_margin_s) - 1e-12f;
        const bool drv_ratio_ok =
            after.local_fanout_vios <= eval_base.local_fanout_vios &&
            after.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.03f, 0.96f) &&
            after.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.03f, 0.97f);
        if (!global_hold_ok || !drv_ratio_ok || after.totalLocalDrv() > eval_base.totalLocalDrv()) {
          return false;
        }

        // Per-pin Early Hold Floor guard (eliminates masked hold regression where a worse
        // unrelated endpoint hides a newly created hold violation on a bypassed leaf!).
        if (opts.check_hold) {
          for (size_t i = 0; i < ctx.leaf_pins.size(); ++i) {
            const float hb = leaf_base_hold[i];
            const float ha = timing.pinWorstSlack(ctx.leaf_pins[i], ieco::CornerMode::kEarly);
            if (std::isfinite(hb) && std::isfinite(ha) &&
                ha < std::min(hb, opts.hold_margin_s) - 1e-12f) {
              return false;
            }
          }
          for (size_t i = 0; i < ctx.sibling_pins.size(); ++i) {
            const float hb = sib_base_hold[i];
            const float ha = timing.pinWorstSlack(ctx.sibling_pins[i], ieco::CornerMode::kEarly);
            if (std::isfinite(hb) && std::isfinite(ha) &&
                ha < std::min(hb, opts.hold_margin_s) - 1e-12f) {
              return false;
            }
          }
        }

        // Exact bypassed-leaf gain + non-ancestor sibling protection + ancestor arrival guard.
        float leaf_after_worst = std::numeric_limits<float>::infinity();
        for (ieco::PinId lp : ctx.leaf_pins) {
          const float s = timing.pinWorstSlack(lp, ieco::CornerMode::kLate);
          if (std::isfinite(s)) leaf_after_worst = std::min(leaf_after_worst, s);
        }
        const float leaf_gain = (std::isfinite(leaf_base_worst) && std::isfinite(leaf_after_worst))
                                    ? (leaf_after_worst - leaf_base_worst)
                                    : 0.0f;
        for (size_t i = 0; i < ctx.sibling_pins.size(); ++i) {
          const float sb = sib_base_slk[i];
          const float sa = timing.pinWorstSlack(ctx.sibling_pins[i], ieco::CornerMode::kLate);
          if (!std::isfinite(sb) || !std::isfinite(sa)) continue;
          if (sa < std::min(sb, eval_base.global_wns) - 1e-12f) return false;
          if (sa < 0.0f && sb >= 0.0f) return false;
          if (sb < 0.0f && sa < sb - std::max(0.15f * std::max(0.0f, leaf_gain), 5e-12f)) {
            return false;
          }
        }
        float max_anc_delta = 0.0f;
        for (size_t i = 0; i < ctx.ancestor_tap_pins.size(); ++i) {
          if (!std::isfinite(anc_base_arr[i])) continue;
          const ieco::PinId ap = ctx.ancestor_tap_pins[i];
          const float ar = timing.pinArrival(ap, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
          const float af = timing.pinArrival(ap, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
          float mx = -std::numeric_limits<float>::infinity();
          if (std::isfinite(ar)) mx = std::max(mx, ar);
          if (std::isfinite(af)) mx = std::max(mx, af);
          if (std::isfinite(mx)) max_anc_delta = std::max(max_anc_delta, mx - anc_base_arr[i]);
        }
        if (max_anc_delta > std::max(0.45f * std::max(0.0f, leaf_gain), 0.35f * d_fo4)) return false;

        const float cone_g = after.cone_worst_slack - eval_base.cone_worst_slack;
        const float wns_g = after.global_wns - eval_base.global_wns;
        if (wns_g < -1e-12f) return false;

        const float base_hurdle =
            opts.use_gr_routes ? std::max(opts.min_gain_s, 10e-12f)
                               : std::max(opts.min_gain_s, 3e-12f);
        const float req_gain =
            base_hurdle + static_cast<float>(inserted_cnt) * std::max(3e-12f, 0.04f * d_fo4);
        if (cone_g <= req_gain && wns_g <= req_gain) return false;

        out_score = std::max(static_cast<double>(cone_g), static_cast<double>(wns_g)) -
                    0.02 * static_cast<double>(inserted_cnt) * static_cast<double>(d_fo4);
        out_inserted = inserted_cnt;
        passed_2d = true;
        if (do_commit && !per_tree_gr_mode) {
          trial.commit();
          remaining_dbu2 -= bypass_area;
          timing.updateIncremental();
        }
      }
      if (passed_2d && do_commit && per_tree_gr_mode) {
        uint32_t gr_inserted = 0;
        const bool ok_gr = commitPerEditWithGrGuard(
            eval, opts, ctx.orig_nets, [&](std::unordered_set<ieco::NetId>& dirty_nets) -> bool {
              for (const auto& lf : leaves) {
                if (!design.isPinAlive(lf.pin)) return false;
                if (!design.disconnectPin(lf.pin)) return false;
                if (!design.connectPin(lf.pin, tap.net)) return false;
              }
              if (is_direct) return true;
              ieco::BufferInsertionOptions bio;
              bio.buffer_name_prefix = "rto_byp";
              bio.net_name_prefix = "rto_bnet";
              const auto edits = design.applyBufferTree(plan, bio);
              if (!edits.ok || edits.insertions.empty()) return false;
              for (const auto& ins : edits.insertions) {
                if (ins.output_net != ieco::kInvalidId) dirty_nets.insert(ins.output_net);
                if (eval.abacus() && ins.buffer != ieco::kInvalidId) {
                  const auto loc = design.instLocation(ins.buffer);
                  eval.abacus()->insertCell(ins.buffer, loc.x, loc.y);
                }
              }
              gr_inserted = static_cast<uint32_t>(edits.insertions.size());
              return true;
            });
        if (!ok_gr) return false;
        out_inserted = gr_inserted;
        remaining_dbu2 -= bypass_area;
      }
      return passed_2d;
    };

    auto evalBypassCandidate = [&](const TapPoint& tap, const std::vector<BuriedLeaf>& leaves,
                                   const ieco::BufferTreePlan& plan, bool is_direct) {
      double score = -1e18;
      uint32_t ins_cnt = 0;
      if (runVerifiedBypassTrial(tap, leaves, plan, is_direct, /*do_commit=*/false, score,
                                 ins_cnt) &&
          score > best_cand.score) {
        best_cand.tap = tap;
        best_cand.leaves = leaves;
        best_cand.plan = plan;
        best_cand.is_direct = is_direct;
        best_cand.score = score;
      }
    };

    auto estLeavesCap = [&](const std::vector<const BuriedLeaf*>& cl, ieco::PointDbu src) -> float {
      int32_t min_x = src.x, max_x = src.x, min_y = src.y, max_y = src.y;
      float pin_c = 0.0f;
      for (const auto* lf : cl) {
        min_x = std::min(min_x, lf->loc.x);
        max_x = std::max(max_x, lf->loc.x);
        min_y = std::min(min_y, lf->loc.y);
        max_y = std::max(max_y, lf->loc.y);
        pin_c += lf->cap_f;
      }
      const double hpwl = static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y);
      return pin_c + static_cast<float>(1.25 * hpwl * wire_c_per_dbu);
    };
    auto partitionBuried = [&](std::vector<const BuriedLeaf*> items, size_t max_grp) {
      std::vector<std::vector<const BuriedLeaf*>> out;
      if (items.empty()) return out;
      std::queue<std::vector<const BuriedLeaf*>> q;
      q.push(std::move(items));
      while (!q.empty()) {
        auto cur = std::move(q.front());
        q.pop();
        if (cur.size() <= max_grp || max_grp == 0) {
          out.push_back(std::move(cur));
          continue;
        }
        int32_t min_x = cur[0]->loc.x, max_x = min_x, min_y = cur[0]->loc.y, max_y = min_y;
        for (const auto* lf : cur) {
          min_x = std::min(min_x, lf->loc.x);
          max_x = std::max(max_x, lf->loc.x);
          min_y = std::min(min_y, lf->loc.y);
          max_y = std::max(max_y, lf->loc.y);
        }
        const bool sx = (max_x - min_x) >= (max_y - min_y);
        std::sort(cur.begin(), cur.end(), [sx](const BuriedLeaf* a, const BuriedLeaf* b) {
          return sx ? (a->loc.x < b->loc.x) : (a->loc.y < b->loc.y);
        });
        const size_t mid = cur.size() / 2;
        q.emplace(cur.begin(), cur.begin() + static_cast<std::ptrdiff_t>(mid));
        q.emplace(cur.begin() + static_cast<std::ptrdiff_t>(mid), cur.end());
      }
      return out;
    };
    auto leavesCentroid = [&](const std::vector<const BuriedLeaf*>& cl, ieco::PointDbu origin,
                              double pull) -> ieco::PointDbu {
      int64_t sx = 0, sy = 0;
      for (const auto* lf : cl) {
        sx += lf->loc.x;
        sy += lf->loc.y;
      }
      const double cx = static_cast<double>(sx) / static_cast<double>(cl.size());
      const double cy = static_cast<double>(sy) / static_cast<double>(cl.size());
      return {static_cast<int32_t>(std::llround((1.0 - pull) * cx + pull * origin.x)),
              static_cast<int32_t>(std::llround((1.0 - pull) * cy + pull * origin.y))};
    };

    for (const auto& tap : taps) {
      std::vector<BuriedLeaf> hot;
      for (const auto& lf : alive_leaves) {
        if (lf.depth >= tap.min_buried_depth && lf.leaf_net != tap.net &&
            lf.slack_s <= live_worst + 1.50f * d_fo4) {
          hot.push_back(lf);
          if (hot.size() >= hard_cap) break;
        }
      }
      if (hot.empty()) continue;

      std::vector<const BuriedLeaf*> same_pol, opp_pol;
      for (const auto& lf : hot) {
        if (lf.inverted == tap.inverted) same_pol.push_back(&lf);
        else opp_pol.push_back(&lf);
      }

      // Variant 0: Zero-buffer direct tap (1..3 same-polarity leaves within direct HPWL bound).
      if (opp_pol.empty() && hot.size() <= 3u && hot.size() <= tap.free_fo) {
        int32_t min_x = tap.loc.x, max_x = tap.loc.x, min_y = tap.loc.y, max_y = tap.loc.y;
        for (const auto& lf : hot) {
          min_x = std::min(min_x, lf.loc.x);
          max_x = std::max(max_x, lf.loc.x);
          min_y = std::min(min_y, lf.loc.y);
          max_y = std::max(max_y, lf.loc.y);
        }
        const int64_t hpwl =
            (static_cast<int64_t>(max_x) - static_cast<int64_t>(min_x)) +
            (static_cast<int64_t>(max_y) - static_cast<int64_t>(min_y));
        if (hpwl <= direct_max_hpwl) {
          ieco::BufferTreePlan empty_plan;
          empty_plan.net = tap.net;
          evalBypassCandidate(tap, hot, empty_plan, /*is_direct=*/true);
        }
      }

      // Variant 1: 1-stage polarity-aware express lane (<= 16 leaves, <= 2 tap slots).
      if (allow_buf_insert && hot.size() <= 16u) {
        const auto sp_cl = partitionBuried(same_pol, 8u);
        const auto op_cl = partitionBuried(opp_pol, 8u);
        const size_t slots = sp_cl.size() + op_cl.size();
        if (slots >= 1u && slots <= std::min<uint32_t>(tap.free_fo, 2u)) {
          ieco::BufferTreePlan plan;
          plan.net = tap.net;
          bool ok = true;
          auto addStage1 = [&](const std::vector<const BuriedLeaf*>& cl, bool want_inv) {
            const ieco::PointDbu loc = leavesCentroid(cl, tap.loc, 0.40);
            const float req_c = estLeavesCap(cl, loc);
            const ieco::MasterId m =
                selectTypedRepeater(candidates, want_inv, req_c, /*prefer_fast_vt=*/true);
            if (m == ieco::kInvalidId) {
              ok = false;
              return;
            }
            ieco::BufferTreeNode bn;
            bn.master = m;
            bn.location = loc;
            for (const auto* lf : cl) bn.loads.push_back(lf->pin);
            plan.nodes.push_back(std::move(bn));
          };
          for (const auto& cl : sp_cl) addStage1(cl, /*want_inv=*/false);
          for (const auto& cl : op_cl) addStage1(cl, /*want_inv=*/true);
          if (ok && !plan.nodes.empty()) {
            evalBypassCandidate(tap, hot, plan, /*is_direct=*/false);
          }
        }
      }

      // Variant 2: 2-stage INV->INV express highway for deep (depth >= 4) branches.
      if (allow_buf_insert && grp.max_depth >= 4u && !same_pol.empty() && tap.free_fo >= 1u) {
        const auto sp_cl = partitionBuried(same_pol, 8u);
        if (!sp_cl.empty() && sp_cl.size() <= 8u) {
          ieco::BufferTreePlan plan;
          plan.net = tap.net;
          bool ok = true;
          std::vector<size_t> leaf_node_idxs;
          for (const auto& cl : sp_cl) {
            const ieco::PointDbu loc = leavesCentroid(cl, tap.loc, 0.25);
            const float req_c = estLeavesCap(cl, loc);
            const ieco::MasterId m =
                selectTypedRepeater(candidates, /*want_inverter=*/true, req_c, true);
            if (m == ieco::kInvalidId) {
              ok = false;
              break;
            }
            ieco::BufferTreeNode bn;
            bn.master = m;
            bn.location = loc;
            for (const auto* lf : cl) bn.loads.push_back(lf->pin);
            leaf_node_idxs.push_back(plan.nodes.size());
            plan.nodes.push_back(std::move(bn));
          }
          if (ok) {
            const size_t trunk_cnt = (leaf_node_idxs.size() > 4u && tap.free_fo >= 2u) ? 2u : 1u;
            const size_t per_t = (leaf_node_idxs.size() + trunk_cnt - 1u) / trunk_cnt;
            for (size_t t = 0; t < trunk_cnt && ok; ++t) {
              const size_t b = t * per_t;
              const size_t e = std::min(leaf_node_idxs.size(), b + per_t);
              if (b >= e) break;
              int64_t sx = 0, sy = 0;
              float cap_sum = 0.0f;
              ieco::BufferTreeNode tn;
              for (size_t i = b; i < e; ++i) {
                const size_t idx = leaf_node_idxs[i];
                tn.children.push_back(idx);
                sx += plan.nodes[idx].location.x;
                sy += plan.nodes[idx].location.y;
                const auto* ci = candidates.info(plan.nodes[idx].master);
                cap_sum += ci ? ci->input_cap_f : scale.c_typ;
              }
              if (t == 0) {
                for (const auto* lf : opp_pol) {
                  tn.loads.push_back(lf->pin);
                  cap_sum += lf->cap_f;
                }
              }
              const double cx = static_cast<double>(sx) / static_cast<double>(e - b);
              const double cy = static_cast<double>(sy) / static_cast<double>(e - b);
              tn.location = {static_cast<int32_t>(std::llround(0.45 * cx + 0.55 * tap.loc.x)),
                             static_cast<int32_t>(std::llround(0.45 * cy + 0.55 * tap.loc.y))};
              tn.master =
                  selectTypedRepeater(candidates, /*want_inverter=*/true, cap_sum * 1.35f, true);
              if (tn.master == ieco::kInvalidId) {
                ok = false;
                break;
              }
              plan.nodes.push_back(std::move(tn));
            }
          }
          if (ok && !plan.nodes.empty()) {
            evalBypassCandidate(tap, hot, plan, /*is_direct=*/false);
          }
        }
      }
    }

      // Commit winning candidate using the EXACT SAME verifier contract as trial evaluation!
    if (best_cand.score > -1e17) {
      ++res.trees_attempted;
      double commit_score = -1e18;
      uint32_t inserted_cnt = 0;
      if (runVerifiedBypassTrial(best_cand.tap, best_cand.leaves, best_cand.plan,
                                 best_cand.is_direct, /*do_commit=*/true, commit_score,
                                 inserted_cnt)) {
        ++res.trees_committed;
        ++res.critical_bypass_wins;
        res.inserted_repeaters += inserted_cnt;
      }
    }
  }

  // Phase 0B: Depth-0 Unbuffered Shared-Net Critical-Branch Side-Load Isolation.
  // When a critical gate directly drives a shared net (FO >= 4) carrying both tight critical
  // sinks F_crit (1..4 pins) and slack-rich side-load sinks F_side (>= 3 pins, >= 2.5*FO4
  // above net worst slack) that contribute >= 40% of wire/pin load, isolate F_side behind a
  // single dedicated side buffer so F_crit sheds shared capacitance with ZERO added stages!
  if (!opts.only_area_neutral_rebuilds && res.trees_committed < opts.max_commits) {
    struct SharedNetCand {
      ieco::NetId net = ieco::kInvalidId;
      ieco::PinId drv = ieco::kInvalidId;
      float worst_slack_s = std::numeric_limits<float>::infinity();
      std::vector<ieco::PinId> crit_pins;
      std::vector<ieco::PinId> side_pins;
    };
    std::unordered_set<ieco::NetId> seen_shared;
    std::vector<SharedNetCand> shared_cands;
    for (const auto& pe : crit_ends) {
      if (pe.slack_s >= opts.slack_cutoff_s) break;
      for (ieco::PinId p : pe.path_pins) {
        if (!design.isPinAlive(p) || design.pinIsIoPort(p) ||
            design.pinDir(p) != ieco::PinDir::kInput) {
          continue;
        }
        const ieco::NetId nid = design.pinNet(p);
        if (!seen_shared.insert(nid).second) continue;
        if (!isNetBypassEligible(design, timing, nid)) continue;
        const ieco::PinId drv = design.netDriverPin(nid);
        if (drv == ieco::kInvalidId || !design.isPinAlive(drv)) continue;
        std::vector<std::pair<ieco::PinId, float>> sinks;
        float net_worst = std::numeric_limits<float>::infinity();
        for (ieco::PinId sp : design.netPins(nid)) {
          if (sp == drv || !design.isPinAlive(sp) || design.pinIsIoPort(sp) ||
              design.pinDir(sp) != ieco::PinDir::kInput) {
            continue;
          }
          const float sl = timing.pinWorstSlack(sp, ieco::CornerMode::kLate);
          if (!std::isfinite(sl)) continue;
          net_worst = std::min(net_worst, sl);
          sinks.emplace_back(sp, sl);
        }
        if (sinks.size() < 4u || sinks.size() > 64u || !std::isfinite(net_worst) ||
            net_worst >= opts.slack_cutoff_s) {
          continue;
        }
        SharedNetCand cand;
        cand.net = nid;
        cand.drv = drv;
        cand.worst_slack_s = net_worst;
        const float crit_cut = net_worst + 1.50f * d_fo4;
        const float side_cut = net_worst + 2.50f * d_fo4;
        bool ambiguous = false;
        for (const auto& [sp, sl] : sinks) {
          if (sl <= crit_cut) {
            cand.crit_pins.push_back(sp);
          } else if (sl >= side_cut) {
            cand.side_pins.push_back(sp);
          } else {
            ambiguous = true;
          }
        }
        if (ambiguous || cand.crit_pins.empty() || cand.crit_pins.size() > 4u ||
            cand.side_pins.size() < 3u) {
          continue;
        }
        shared_cands.push_back(std::move(cand));
      }
    }
    std::sort(shared_cands.begin(), shared_cands.end(),
              [](const SharedNetCand& a, const SharedNetCand& b) {
                if (a.worst_slack_s != b.worst_slack_s) return a.worst_slack_s < b.worst_slack_s;
                return a.side_pins.size() > b.side_pins.size();
              });

    uint32_t iso_tried = 0u;
    for (const auto& sc : shared_cands) {
      if (res.trees_committed >= opts.max_commits || iso_tried >= 16u) break;
      if (!isNetBypassEligible(design, timing, sc.net)) continue;
      const auto drv_loc = design.pinLocation(sc.drv);
      int32_t smin_x = drv_loc.x, smax_x = drv_loc.x, smin_y = drv_loc.y, smax_y = drv_loc.y;
      int64_t side_sx = 0, side_sy = 0;
      float side_pin_cap = 0.0f;
      std::vector<ieco::PinId> alive_crit, alive_side;
      for (ieco::PinId cp : sc.crit_pins) {
        if (design.isPinAlive(cp) && design.pinNet(cp) == sc.net) alive_crit.push_back(cp);
      }
      for (ieco::PinId sp : sc.side_pins) {
        if (!design.isPinAlive(sp) || design.pinNet(sp) != sc.net) continue;
        alive_side.push_back(sp);
        const auto pl = design.pinLocation(sp);
        smin_x = std::min(smin_x, pl.x);
        smax_x = std::max(smax_x, pl.x);
        smin_y = std::min(smin_y, pl.y);
        smax_y = std::max(smax_y, pl.y);
        side_sx += pl.x;
        side_sy += pl.y;
        const float pc = timing.pinInputCap(sp, ieco::CornerMode::kLate);
        if (std::isfinite(pc) && pc > 0.0f) side_pin_cap += pc;
      }
      if (alive_crit.empty() || alive_side.size() < 3u) continue;

      const double side_cx = static_cast<double>(side_sx) / static_cast<double>(alive_side.size());
      const double side_cy = static_cast<double>(side_sy) / static_cast<double>(alive_side.size());
      const ieco::PointDbu buf_loc{
          static_cast<int32_t>(std::llround(0.35 * side_cx + 0.65 * drv_loc.x)),
          static_cast<int32_t>(std::llround(0.35 * side_cy + 0.65 * drv_loc.y))};
      if (opts.use_gr_routes && rv != nullptr && rv->congestionOverflowAt(buf_loc) > 1.0f) continue;
      if (opts.field_port && opts.field_port->utilizationAt(buf_loc) > opts.max_local_utilization) {
        continue;
      }
      if (eval.abacus() && eval.abacus()->active() &&
          eval.abacus()->localDensityAt(buf_loc.x, buf_loc.y, 6 * dbu, 2) > 0.965) {
        continue;
      }
      const double side_hpwl =
          static_cast<double>(smax_x - smin_x) + static_cast<double>(smax_y - smin_y);
      const float req_side_cap =
          side_pin_cap + static_cast<float>(1.25 * side_hpwl * wire_c_per_dbu);
      const ieco::MasterId buf_compact =
          selectTypedRepeater(candidates, /*want_inverter=*/false, req_side_cap,
                              /*prefer_fast_vt=*/false);
      const ieco::MasterId buf_fast =
          selectTypedRepeater(candidates, /*want_inverter=*/false, req_side_cap,
                              /*prefer_fast_vt=*/true);
      std::vector<ieco::MasterId> buf_choices;
      if (buf_fast != ieco::kInvalidId) buf_choices.push_back(buf_fast);
      if (buf_compact != ieco::kInvalidId && buf_compact != buf_fast) {
        buf_choices.push_back(buf_compact);
      }
      if (buf_choices.empty()) continue;

      ++iso_tried;
      bool committed_this = false;
      for (ieco::MasterId buf_m : buf_choices) {
        if (committed_this) break;
        const double buf_area = static_cast<double>(design.masterSize(buf_m).area());
        if (!analysis::fitsAreaChange(remaining_dbu2, buf_area)) continue;

        ieco::BufferTreePlan plan;
        plan.net = sc.net;
        ieco::BufferTreeNode bn;
        bn.master = buf_m;
        bn.location = buf_loc;
        bn.loads = alive_side;
        plan.nodes.push_back(std::move(bn));

        std::vector<ieco::InstId> seeds;
        if (!design.pinIsIoPort(sc.drv)) {
          const ieco::InstId di = design.pinInst(sc.drv);
          if (di != ieco::kInvalidId && design.isInstAlive(di)) seeds.push_back(di);
        }
        std::vector<ieco::PinId> watched;
        watched.reserve(alive_crit.size() + alive_side.size());
        std::vector<float> crit_base_slk, crit_base_hold, side_base_slk, side_base_hold;
        for (ieco::PinId cp : alive_crit) {
          watched.push_back(cp);
          crit_base_slk.push_back(timing.pinWorstSlack(cp, ieco::CornerMode::kLate));
          crit_base_hold.push_back(timing.pinWorstSlack(cp, ieco::CornerMode::kEarly));
        }
        for (ieco::PinId sp : alive_side) {
          watched.push_back(sp);
          side_base_slk.push_back(timing.pinWorstSlack(sp, ieco::CornerMode::kLate));
          side_base_hold.push_back(timing.pinWorstSlack(sp, ieco::CornerMode::kEarly));
        }
        std::vector<ieco::NetId> orig_nets{sc.net};
        WaveDrvTracker drv_tracker;
        drv_tracker.captureNetBaseline(design, timing, sc.net);
        drv_tracker.bindNetToEdit(design, timing, sc.net, 0u, /*is_direct=*/true);

        const auto eval_base = (opts.use_gr_routes && rv != nullptr)
                                   ? eval.measureSteinerBaseline(seeds, watched, orig_nets)
                                   : eval.measureCone(watched, orig_nets);
        bool passed_2d = false;
        uint32_t ins_cnt = 0;
        {
          analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, orig_nets);
          ieco::BufferInsertionOptions bio;
          bio.buffer_name_prefix = "rto_iso";
          bio.net_name_prefix = "rto_inet";
          const auto edits = design.applyBufferTree(plan, bio);
          if (!edits.ok || edits.insertions.empty()) continue;
          std::vector<ieco::NetId> eval_nets = orig_nets;
          std::vector<ieco::NetId> new_nets;
          for (const auto& ins : edits.insertions) {
            if (ins.output_net != ieco::kInvalidId) {
              trial.trackCreatedNet(ins.output_net);
              eval_nets.push_back(ins.output_net);
              new_nets.push_back(ins.output_net);
            }
            if (eval.abacus() && ins.buffer != ieco::kInvalidId) {
              const auto iloc = design.instLocation(ins.buffer);
              eval.abacus()->insertCell(ins.buffer, iloc.x, iloc.y);
            }
          }
          if (eval.abacus() && !trial.flushAbacusMoves()) continue;
          const auto after = trial.evaluateTrial(watched, eval_nets);
          if (!drv_tracker.analyzeCulprits(design, timing, 0.005f).culprits.empty()) continue;
          bool new_drv_ok = true;
          for (ieco::NetId nn : new_nets) {
            if (!design.isNetAlive(nn)) continue;
            const NetDrvState nd = measureNetDrv(design, timing, nn);
            if (nd.cap_vios > 0 || nd.slew_vios > 0 || nd.worst_slew_ratio > 0.96f ||
                nd.worst_cap_ratio > 0.97f) {
              new_drv_ok = false;
              break;
            }
          }
          if (!new_drv_ok || after.totalLocalDrv() > eval_base.totalLocalDrv()) continue;
          if (opts.check_hold &&
              after.global_hold_wns < std::min(eval_base.global_hold_wns, opts.hold_margin_s) - 1e-12f) {
            continue;
          }
          bool pins_safe = true;
          float crit_before_w = std::numeric_limits<float>::infinity();
          float crit_after_w = std::numeric_limits<float>::infinity();
          for (size_t i = 0; i < alive_crit.size(); ++i) {
            const float sa = timing.pinWorstSlack(alive_crit[i], ieco::CornerMode::kLate);
            if (std::isfinite(crit_base_slk[i])) crit_before_w = std::min(crit_before_w, crit_base_slk[i]);
            if (std::isfinite(sa)) crit_after_w = std::min(crit_after_w, sa);
            if (opts.check_hold) {
              const float ha = timing.pinWorstSlack(alive_crit[i], ieco::CornerMode::kEarly);
              if (std::isfinite(crit_base_hold[i]) && std::isfinite(ha) &&
                  ha < std::min(crit_base_hold[i], opts.hold_margin_s) - 1e-12f) {
                pins_safe = false;
                break;
              }
            }
          }
          const float crit_gain = (std::isfinite(crit_before_w) && std::isfinite(crit_after_w))
                                      ? (crit_after_w - crit_before_w)
                                      : 0.0f;
          if (pins_safe) {
            for (size_t i = 0; i < alive_side.size(); ++i) {
              const float sb = side_base_slk[i];
              const float sa = timing.pinWorstSlack(alive_side[i], ieco::CornerMode::kLate);
              if (std::isfinite(sb) && std::isfinite(sa)) {
                if (sa < 0.0f && sb >= 0.0f) { pins_safe = false; break; }
                if (sa < std::min(sb, crit_after_w) - 1e-12f) { pins_safe = false; break; }
              }
              if (opts.check_hold) {
                const float ha = timing.pinWorstSlack(alive_side[i], ieco::CornerMode::kEarly);
                if (std::isfinite(side_base_hold[i]) && std::isfinite(ha) &&
                    ha < std::min(side_base_hold[i], opts.hold_margin_s) - 1e-12f) {
                  pins_safe = false;
                  break;
                }
              }
            }
          }
          const float wns_g = after.global_wns - eval_base.global_wns;
          const float req_gain =
              std::max(opts.min_gain_s, opts.use_gr_routes ? 10e-12f : 4e-12f) +
              std::max(3e-12f, 0.04f * d_fo4);
          if (!pins_safe || wns_g < -1e-12f || (crit_gain <= req_gain && wns_g <= req_gain)) {
            continue;
          }
          ins_cnt = static_cast<uint32_t>(edits.insertions.size());
          passed_2d = true;
          if (!per_tree_gr_mode) {
            trial.commit();
            timing.updateIncremental();
          }
        }
        if (!passed_2d) continue;
        if (per_tree_gr_mode) {
          uint32_t gr_ins = 0;
          const bool ok_gr = commitPerEditWithGrGuard(
              eval, opts, orig_nets, [&](std::unordered_set<ieco::NetId>& dirty_nets) -> bool {
                ieco::BufferInsertionOptions bio;
                bio.buffer_name_prefix = "rto_iso";
                bio.net_name_prefix = "rto_inet";
                const auto edits = design.applyBufferTree(plan, bio);
                if (!edits.ok || edits.insertions.empty()) return false;
                for (const auto& ins : edits.insertions) {
                  if (ins.output_net != ieco::kInvalidId) dirty_nets.insert(ins.output_net);
                  if (eval.abacus() && ins.buffer != ieco::kInvalidId) {
                    const auto iloc = design.instLocation(ins.buffer);
                    eval.abacus()->insertCell(ins.buffer, iloc.x, iloc.y);
                  }
                }
                gr_ins = static_cast<uint32_t>(edits.insertions.size());
                return true;
              });
          if (!ok_gr) continue;
          ins_cnt = gr_ins;
        }
        remaining_dbu2 -= buf_area;
        ++res.trees_attempted;
        ++res.trees_committed;
        ++res.critical_bypass_wins;
        res.inserted_repeaters += ins_cnt;
        committed_this = true;
      }
    }
  }
}

}  // namespace

std::optional<ExtractedRepeaterTree> extractRepeaterTree(
    ieco::NetId seed_net, const ieco::DesignView& design, const ieco::TimingView& timing,
    const RepeaterTreeOptOptions& opts) {
  if (!design.isNetAlive(seed_net) || design.isClockNet(seed_net) ||
      timing.isClockNet(seed_net) || design.isDontTouchNet(seed_net)) {
    return std::nullopt;
  }
  const ieco::PinId drv = design.netDriverPin(seed_net);
  if (drv == ieco::kInvalidId || timing.isClockPin(drv)) return std::nullopt;
  if (!design.pinIsIoPort(drv)) {
    const ieco::InstId di = design.pinInst(drv);
    if (di != ieco::kInvalidId && design.isInstAlive(di) &&
        timing.isMasterClockGating(design.instMaster(di))) {
      return std::nullopt;
    }
  }

  // Walk up if driver is itself a removable buffer/inverter so we extract from the true root.
  ieco::NetId root_net = seed_net;
  std::unordered_set<ieco::NetId> climb_seen{root_net};
  while (true) {
    ieco::PinId dp = ieco::kInvalidId;
    if (!hasUniqueSignalDriver(design, root_net, &dp) || design.pinIsIoPort(dp)) break;
    const ieco::InstId di = design.pinInst(dp);
    RepeaterEndpoints ep;
    if (!isRemovableRepeater(design, timing, di, /*require_buffer_only=*/false, &ep) ||
        ep.out_net != root_net) {
      break;
    }
    const ieco::NetId parent_net = ep.in_net;
    if ((!opts.climb_multi_fanout_parents && design.netPins(parent_net).size() != 2) ||
        !climb_seen.insert(parent_net).second) {
      break;
    }
    root_net = parent_net;
  }

  ExtractedRepeaterTree tree;
  tree.root_net = root_net;
  if (!hasUniqueSignalDriver(design, root_net, &tree.root_driver_pin) ||
      timing.isClockPin(tree.root_driver_pin)) {
    return std::nullopt;
  }
  tree.root_inst = design.pinInst(tree.root_driver_pin);
  tree.root_loc = design.pinLocation(tree.root_driver_pin);
  tree.worst_leaf_slack_s = std::numeric_limits<float>::infinity();

  struct QueueItem {
    ieco::NetId net;
    bool inverted;
    uint32_t depth;
  };
  std::queue<QueueItem> q;
  q.push({root_net, false, 0});
  std::unordered_set<ieco::NetId> visited_nets{root_net};
  std::unordered_set<ieco::InstId> visited_reps;

  while (!q.empty()) {
    const auto cur = q.front();
    q.pop();
    const ieco::PinId cur_drv = design.netDriverPin(cur.net);
    for (ieco::PinId p : design.netPins(cur.net)) {
      if (p == cur_drv || !design.isPinAlive(p)) continue;
      const ieco::InstId inst = design.pinInst(p);
      bool descended = false;
      RepeaterEndpoints ep;
      if (!design.pinIsIoPort(p) &&
          isRemovableRepeater(design, timing, inst, /*require_buffer_only=*/false, &ep) &&
          ep.in_net == cur.net && visited_reps.insert(inst).second) {
        if (visited_nets.insert(ep.out_net).second) {
          tree.internal_repeaters.push_back(inst);
          tree.internal_nets.push_back(ep.out_net);
          q.push({ep.out_net, ep.is_inv ? !cur.inverted : cur.inverted, cur.depth + 1});
          tree.max_depth = std::max(tree.max_depth, cur.depth + 1);
          descended = true;
        }
      }
      if (!descended) {
        ExtractedRepeaterTree::Leaf lf;
        lf.pin = p;
        lf.loc = design.pinLocation(p);
        const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
        lf.slack_s = std::isfinite(sl) ? sl : 0.0f;
        lf.cap_f = std::max(0.0f, timing.pinInputCap(p));
        lf.inverted = cur.inverted;
        lf.depth = cur.depth;
        tree.worst_leaf_slack_s = std::min(tree.worst_leaf_slack_s, lf.slack_s);
        tree.leaves.push_back(lf);
        if (tree.leaves.size() > opts.max_leaves) return std::nullopt;
      }
    }
  }

  if (tree.leaves.empty()) return std::nullopt;
  if (!std::isfinite(tree.worst_leaf_slack_s)) tree.worst_leaf_slack_s = 0.0f;
  return tree;
}

ieco::BufferTreePlan buildMixedPolarityTree(
    const ExtractedRepeaterTree& tree, const ieco::TimingView& timing,
    const CellCandidates& candidates, const analysis::TechDesignScale& scale,
    double wire_c_per_dbu, uint32_t leaf_limit, bool invert_trunk) {
  using Leaf = ExtractedRepeaterTree::Leaf;
  // Store actual pins only on the leaf level. Intermediate loads refer
  // to indices of already-built children in the plan.
  struct Branch {
    size_t index = 0;
    ieco::PointDbu loc{};
    float cap_f = 0.0f;
    float slack_s = std::numeric_limits<float>::infinity();
  };
  size_t limit = leaf_limit ? leaf_limit : 16u;
  const float max_fo = timing.designMaxFanoutLimit();
  if (std::isfinite(max_fo) && max_fo > 0 && max_fo < limit) limit = static_cast<size_t>(max_fo);
  if (limit < 2 || tree.leaves.size() < 4 || tree.root_net == ieco::kInvalidId) return {};
  limit = std::min(limit, tree.leaves.size());
  const size_t trunk_limit = std::min<size_t>(limit, 16u);
  const auto reps = candidates.repeaterCandidates(/*include_inverters=*/true);
  auto pick = [&](bool inverse, float cap, bool critical) {
    const MasterCandidateInfo* best = nullptr;
    double best_cost = std::numeric_limits<double>::infinity();
    for (const auto& r : reps) {
      if (r.is_delay_cell || (inverse ? !r.is_inverter : !r.is_buffer)) continue;
      if (!(r.max_cap_f > 0) || cap > r.max_cap_f || !(r.drive_res_ohm > 0) ||
          !(r.input_cap_f > 0)) continue;
      // Estimate the delay of this stage plus its load on the previous
      // stage. Penalize operation near the capacitance limit.
      const double target = critical ? 0.45 : 0.60;
      const double load_penalty = std::max(0.0, cap / r.max_cap_f - target);
      const double cost = r.drive_res_ohm * cap +
                          std::max(1.0f, scale.r_typ) * (critical ? 2.5 : 5.0) * r.input_cap_f +
                          load_penalty * 4.0 * scale.d_fo4;
      if (cost < best_cost) {
        best_cost = cost;
        best = &r;
      }
    }
    return best;
  };

  std::vector<float> slacks;
  slacks.reserve(tree.leaves.size());
  std::unordered_set<ieco::PinId> seen;
  for (const auto& leaf : tree.leaves) {
    if (leaf.pin == ieco::kInvalidId || !seen.insert(leaf.pin).second ||
        !std::isfinite(leaf.slack_s)) return {};
    slacks.push_back(leaf.slack_s);
  }
  std::sort(slacks.begin(), slacks.end());
  const float threshold = std::min(slacks[slacks.size() / 4],
                                   slacks.front() + std::max(1.5f * scale.d_fo4, 60e-12f));
  std::vector<const Leaf*> critical[2], normal[2], trunk_targets;
  for (const auto& leaf : tree.leaves) {
    if (leaf.slack_s <= threshold) {
      critical[leaf.inverted].push_back(&leaf);
      trunk_targets.push_back(&leaf);
    } else {
      normal[leaf.inverted].push_back(&leaf);
    }
  }
  const auto trunk = clusterCentroid(trunk_targets, tree.root_loc, 0.80);
  ieco::BufferTreePlan plan;
  plan.net = tree.root_net;
  auto emit = [&]<class Load>(const std::vector<const Load*>& group, bool inverse, bool crit,
                              double pull, std::vector<Branch>& parents) {
    ieco::BufferTreeNode node;
    node.location = clusterCentroid(group, trunk, pull);
    const float cap = estimateClusterLoadCap(group, wire_c_per_dbu, &node.location);
    const auto* rep = pick(inverse, cap, crit);
    if (!rep) return false;
    node.master = rep->master;
    Branch output{plan.nodes.size(), node.location, rep->input_cap_f};
    for (const auto* child : group) {
      if constexpr (std::is_same_v<Load, Leaf>) {
        node.loads.push_back(child->pin);
      } else {
        node.children.push_back(child->index);
      }
      output.slack_s = std::min(output.slack_s, child->slack_s);
    }
    plan.nodes.push_back(std::move(node));
    parents.push_back(output);
    return true;
  };

  // All intermediate stages preserve polarity. The final stage inverts
  // exactly when the desired parity and the trunk polarity differ.
  std::vector<Branch> level;
  for (bool crit : {true, false}) {
    for (bool inverted : {false, true}) {
      auto& loads = crit ? critical[inverted] : normal[inverted];
      for (const auto& group : spatialPartition(std::move(loads), limit, /*compact=*/true)) {
        if (!emit(group, inverted != invert_trunk, crit, crit ? 0.32 : 0.12, level)) return {};
      }
    }
  }

  // Keep as many critical branches directly on the trunk as possible.
  // For n children and fanout f, bypass b if b + ceil((n-b)/f) <= f.
  while (level.size() > trunk_limit) {
    std::stable_sort(level.begin(), level.end(),
                     [](const Branch& a, const Branch& b) { return a.slack_s < b.slack_s; });
    const size_t square = trunk_limit * trunk_limit;
    const size_t bypass = level.size() >= square ? 0 : (square - level.size()) / (trunk_limit - 1);
    std::vector<Branch> next(level.begin(), level.begin() + bypass);
    std::vector<const Branch*> children;
    for (size_t i = bypass; i < level.size(); ++i) children.push_back(&level[i]);
    for (const auto& group : spatialPartition(std::move(children), trunk_limit, /*compact=*/true)) {
      if (!emit(group, false, true, 0.28, next)) return {};
    }
    if (next.size() >= level.size()) return {};
    level = std::move(next);
  }
  std::vector<const Branch*> children;
  for (const auto& child : level) children.push_back(&child);
  std::vector<Branch> top;
  if (children.empty() || !emit(children, invert_trunk, true, 1.0, top)) return {};
  return plan;
}

ieco::BufferTreePlan buildCompactHfnBufferPlan(
    ieco::NetId root_net, const std::vector<ExtractedRepeaterTree::Leaf>& leaves,
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    uint32_t max_fanout_per_leaf_buf) {
  ieco::BufferTreePlan plan;
  plan.net = root_net;
  if (leaves.empty()) return plan;

  const uint32_t auto_cap =
      (scale.max_cap_typ > 0.0f && scale.c_typ > 0.0f)
          ? static_cast<uint32_t>(std::floor(0.65f * scale.max_cap_typ / std::max(scale.c_typ, 1e-16f)))
          : 8u;
  const uint32_t fanout_cap =
      max_fanout_per_leaf_buf > 0
          ? max_fanout_per_leaf_buf
          : std::clamp<uint32_t>(auto_cap, 4, 16);
  if (leaves.size() <= fanout_cap) return plan;

  std::vector<const ExtractedRepeaterTree::Leaf*> pos_leaves;
  std::vector<const ExtractedRepeaterTree::Leaf*> inv_leaves;
  pos_leaves.reserve(leaves.size());
  std::unordered_set<ieco::PinId> seen_leaf_pins;
  seen_leaf_pins.reserve(leaves.size() * 2 + 4);
  for (const auto& lf : leaves) {
    if (lf.pin == ieco::kInvalidId || !seen_leaf_pins.insert(lf.pin).second) {
      return ieco::BufferTreePlan{root_net, {}};
    }
    if (lf.inverted) {
      inv_leaves.push_back(&lf);
    } else {
      pos_leaves.push_back(&lf);
    }
  }
  if (inv_leaves.empty() && pos_leaves.size() <= fanout_cap) return plan;

  auto sortLeaves = [](std::vector<const ExtractedRepeaterTree::Leaf*>& group) {
    std::sort(group.begin(), group.end(),
              [](const ExtractedRepeaterTree::Leaf* a, const ExtractedRepeaterTree::Leaf* b) {
                const bool ac = a->slack_s < 0.0f;
                const bool bc = b->slack_s < 0.0f;
                if (ac != bc) return ac > bc;
                if (a->loc.x != b->loc.x) return a->loc.x < b->loc.x;
                return a->loc.y < b->loc.y;
              });
  };
  sortLeaves(pos_leaves);
  sortLeaves(inv_leaves);

  auto selectCompactLeafInverter = [&](float req_load_cap, float max_cap_util) -> ieco::MasterId {
    ieco::MasterId best_fit = ieco::kInvalidId;
    double best_fit_area = std::numeric_limits<double>::infinity();
    ieco::MasterId largest = ieco::kInvalidId;
    float largest_cap = -1.0f;
    for (const auto& rep : candidates.repeaterCandidates(/*include_inverters=*/true)) {
      if (!rep.is_inverter || rep.master == ieco::kInvalidId) continue;
      if (!timing.isMasterInverter(rep.master)) continue;
      const auto* mi = candidates.info(rep.master);
      if (mi && mi->is_delay_cell) continue;
      if (rep.max_cap_f > largest_cap) {
        largest_cap = rep.max_cap_f;
        largest = rep.master;
      }
      if (rep.max_cap_f * max_cap_util >= req_load_cap) {
        const double area = mi ? mi->area_dbu2 : static_cast<double>(rep.input_cap_f);
        if (area < best_fit_area) {
          best_fit_area = area;
          best_fit = rep.master;
        }
      }
    }
    return best_fit != ieco::kInvalidId ? best_fit : largest;
  };

  const double dbu_per_m = std::max(1.0, static_cast<double>(design.dbuPerMicron())) * 1e6;
  const double wire_c_per_dbu = std::max(0.0, parasitics.effectiveSignalCapFPerM()) / dbu_per_m;

  std::vector<size_t> leaf_buf_indices;
  auto emitLeafClusters = [&](const std::vector<const ExtractedRepeaterTree::Leaf*>& group,
                              bool inverted_group) -> bool {
    for (size_t i = 0; i < group.size(); i += fanout_cap) {
      const size_t end = std::min(group.size(), i + fanout_cap);
      int64_t cx = 0, cy = 0;
      int32_t min_x = group[i]->loc.x, max_x = min_x;
      int32_t min_y = group[i]->loc.y, max_y = min_y;
      float pin_cap_sum = 0.0f;
      std::vector<ieco::PinId> cluster_pins;
      cluster_pins.reserve(end - i);
      for (size_t k = i; k < end; ++k) {
        const auto* lf = group[k];
        cluster_pins.push_back(lf->pin);
        cx += lf->loc.x;
        cy += lf->loc.y;
        min_x = std::min(min_x, lf->loc.x);
        max_x = std::max(max_x, lf->loc.x);
        min_y = std::min(min_y, lf->loc.y);
        max_y = std::max(max_y, lf->loc.y);
        pin_cap_sum += lf->cap_f;
      }
      const double hpwl_dbu =
          static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y);
      const float req_load_cap =
          pin_cap_sum + static_cast<float>(1.2 * hpwl_dbu * wire_c_per_dbu);

      const ieco::MasterId leaf_master =
          inverted_group ? selectCompactLeafInverter(req_load_cap, 0.85f)
                         : candidates.selectCompactLeafBuffer(req_load_cap, 0.85f);
      if (leaf_master == ieco::kInvalidId) return false;
      if (inverted_group ? !timing.isMasterInverter(leaf_master)
                         : !timing.isMasterBuffer(leaf_master)) {
        return false;
      }

      ieco::BufferTreeNode bn;
      bn.master = leaf_master;
      bn.location = {static_cast<int32_t>(cx / static_cast<int64_t>(end - i)),
                     static_cast<int32_t>(cy / static_cast<int64_t>(end - i))};
      bn.loads = std::move(cluster_pins);
      const size_t idx = plan.nodes.size();
      plan.nodes.push_back(std::move(bn));
      leaf_buf_indices.push_back(idx);
    }
    return true;
  };

  if (!emitLeafClusters(pos_leaves, false) || !emitLeafClusters(inv_leaves, true)) {
    return ieco::BufferTreePlan{root_net, {}};
  }

  if (leaf_buf_indices.size() > fanout_cap) {
    std::vector<size_t> level_nodes = std::move(leaf_buf_indices);
    while (level_nodes.size() > fanout_cap) {
      std::vector<size_t> next_level;
      for (size_t i = 0; i < level_nodes.size(); i += fanout_cap) {
        const size_t end = std::min(level_nodes.size(), i + fanout_cap);
        int64_t cx = 0, cy = 0;
        float cap_sum = 0.0f;
        std::vector<size_t> children;
        for (size_t k = i; k < end; ++k) {
          const size_t cid = level_nodes[k];
          children.push_back(cid);
          cx += plan.nodes[cid].location.x;
          cy += plan.nodes[cid].location.y;
          const auto* ci = candidates.info(plan.nodes[cid].master);
          cap_sum += ci ? ci->input_cap_f : scale.c_typ;
        }
        const ieco::MasterId trunk_m =
            candidates.selectCompactLeafBuffer(cap_sum * 1.5f, 0.80f);
        if (trunk_m == ieco::kInvalidId || !timing.isMasterBuffer(trunk_m)) {
          return ieco::BufferTreePlan{root_net, {}};
        }
        ieco::BufferTreeNode tn;
        tn.master = trunk_m;
        tn.location = {static_cast<int32_t>(cx / static_cast<int64_t>(end - i)),
                       static_cast<int32_t>(cy / static_cast<int64_t>(end - i))};
        tn.children = std::move(children);
        const size_t idx = plan.nodes.size();
        plan.nodes.push_back(std::move(tn));
        next_level.push_back(idx);
      }
      if (next_level.empty()) return ieco::BufferTreePlan{root_net, {}};
      level_nodes = std::move(next_level);
    }
  }

  // Final polarity-parity & full-leaf-coverage invariant verification before returning.
  std::unordered_map<ieco::PinId, bool> expected_inv;
  expected_inv.reserve(leaves.size() * 2 + 4);
  for (const auto& lf : leaves) expected_inv[lf.pin] = lf.inverted;

  std::vector<uint8_t> has_parent(plan.nodes.size(), 0u);
  for (const auto& node : plan.nodes) {
    for (size_t cid : node.children) {
      if (cid >= plan.nodes.size() || has_parent[cid]) {
        return ieco::BufferTreePlan{root_net, {}};
      }
      has_parent[cid] = 1u;
    }
  }
  std::unordered_map<ieco::PinId, bool> actual_inv;
  actual_inv.reserve(leaves.size() * 2 + 4);
  std::vector<uint8_t> visited(plan.nodes.size(), 0u);
  std::function<bool(size_t, bool)> verifyNode = [&](size_t idx, bool parity) -> bool {
    if (visited[idx]) return false;
    visited[idx] = 1u;
    const auto& node = plan.nodes[idx];
    const bool is_inv = timing.isMasterInverter(node.master);
    const bool is_buf = timing.isMasterBuffer(node.master);
    if (!is_inv && !is_buf) return false;
    const bool out_parity = is_inv ? !parity : parity;
    for (ieco::PinId lp : node.loads) {
      if (!actual_inv.emplace(lp, out_parity).second) return false;
    }
    for (size_t cid : node.children) {
      if (!verifyNode(cid, out_parity)) return false;
    }
    return true;
  };
  for (size_t i = 0; i < plan.nodes.size(); ++i) {
    if (!has_parent[i] && !verifyNode(i, false)) {
      return ieco::BufferTreePlan{root_net, {}};
    }
  }
  if (actual_inv.size() != expected_inv.size()) {
    return ieco::BufferTreePlan{root_net, {}};
  }
  for (const auto& [lp, want_inv] : expected_inv) {
    const auto it = actual_inv.find(lp);
    if (it == actual_inv.end() || it->second != want_inv) {
      return ieco::BufferTreePlan{root_net, {}};
    }
  }
  return plan;
}

RepeaterTreeOptResult runRepeaterTreeOpt(analysis::LocalConeEvaluator& eval,
                                         const analysis::TechDesignScale& scale,
                                         const CellCandidates& candidates,
                                         const RepeaterTreeOptOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  RepeaterTreeOptResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();
  timing.updateIncremental();

  // A direct tap costs no sites. A rebuild pays only the net difference
  // between the proposed and actually removable cells, in database units.
  double remaining_dbu2 = analysis::remainingMovableAreaDbu2(design, opts.max_utilization);
  if (opts.max_area_growth_um2) {
    const double dbu = std::max(1, design.dbuPerMicron());
    remaining_dbu2 = std::min(remaining_dbu2, *opts.max_area_growth_um2 * dbu * dbu);
  }

  // Phase 0 (Topology G): Endpoint-to-root Zero-Demolition Critical-Branch Bypass.
  // Runs first in O(|crit_pins| * depth) — rescues buried critical sinks on arbitrary-size
  // (even 10,000+ leaf) HFN trees without demolishing bulk repeaters!
  if (opts.enable_critical_branch_bypass) {
    runCriticalBranchBypassPass(eval, scale, candidates, opts, remaining_dbu2, res);
  }

  const bool need_full_tree_scan =
      opts.enable_dissolve || opts.enable_parallel_single || opts.enable_balanced_inv_tree ||
      opts.enable_balanced_buf_tree || opts.enable_super_sink_dp || opts.enable_compact_hfn_tree ||
      opts.enable_dual_polarity_vg;
  if (!need_full_tree_scan || res.trees_committed >= opts.max_commits) {
    if (res.trees_committed > 0) timing.updateIncremental();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return res;
  }

  std::unordered_set<ieco::NetId> seen_roots;
  std::vector<ExtractedRepeaterTree> trees;
  std::unordered_set<ieco::NetId> heavy_tail_roots;

  const uint32_t eff_max_trees =
      (opts.max_trees > 0u) ? opts.max_trees
                            : std::max<uint32_t>(256u, design.aliveNetCount() / 20u);
  const uint32_t eff_max_commits =
      (opts.max_commits > 0u) ? opts.max_commits
                              : std::max<uint32_t>(96u, design.aliveNetCount() / 50u);
  const float heavy_delay_thresh_s = 2.5f * std::max(scale.d_fo4, 15e-12f);
  const float heavy_cap_thresh_f = 3.0f * std::max(scale.c_buf_typ, 1e-15f);

  auto pinLateArr = [&](ieco::PinId p) -> float {
    const float ar = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float af = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    if (std::isfinite(ar) && std::isfinite(af)) return std::max(ar, af);
    if (std::isfinite(ar)) return ar;
    return af;
  };
  auto computeNetStageDelayS = [&](ieco::PinId dp, ieco::NetId nid) -> float {
    float max_sink_arr = -std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.netPins(nid)) {
      if (p == dp || !design.isPinAlive(p)) continue;
      const float a = pinLateArr(p);
      if (std::isfinite(a) && a > max_sink_arr) max_sink_arr = a;
    }
    if (!std::isfinite(max_sink_arr)) return 0.0f;
    float ref_arr = std::numeric_limits<float>::infinity();
    if (!design.pinIsIoPort(dp)) {
      const ieco::InstId di = design.pinInst(dp);
      if (di != ieco::kInvalidId && design.isInstAlive(di)) {
        const bool is_seq = design.isInstSequential(di);
        float best_in = -std::numeric_limits<float>::infinity();
        for (ieco::PinId ip : design.instPins(di)) {
          if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
          const bool is_clk = timing.isClockPin(ip);
          if (is_seq && !is_clk) continue;
          if (!is_seq && is_clk) continue;
          const float ia = pinLateArr(ip);
          if (std::isfinite(ia) && ia > best_in) best_in = ia;
        }
        if (std::isfinite(best_in)) ref_arr = best_in;
      }
    }
    if (!std::isfinite(ref_arr)) {
      const float da = pinLateArr(dp);
      if (std::isfinite(da)) ref_arr = da;
    }
    if (!std::isfinite(ref_arr)) return 0.0f;
    return std::max(0.0f, max_sink_arr - ref_arr);
  };

  for (uint32_t nid = 0; nid < design.numNetSlots(); ++nid) {
    if (!design.isNetAlive(nid) || design.isClockNet(nid) || timing.isClockNet(nid) ||
        design.isDontTouchNet(nid)) {
      continue;
    }
    const auto pins = design.netPins(nid);
    if (pins.size() < 2) continue;
    const ieco::PinId dp = design.netDriverPin(nid);
    if (dp == ieco::kInvalidId || timing.isClockPin(dp)) continue;
    const float sl = timing.pinWorstSlack(dp, ieco::CornerMode::kLate);
    const bool is_hfn = (pins.size() - 1 >= opts.min_fanout_for_hfn);
    if (!is_hfn && (!std::isfinite(sl) || sl >= opts.slack_cutoff_s)) continue;

    bool is_heavy_unbuf = false;
    if (opts.include_unbuffered_hfn && opts.enable_heavy_unbuffered_nets &&
        std::isfinite(sl) && sl < opts.slack_cutoff_s && pins.size() >= 3u) {
      const float ncap = timing.netTotalCap(nid, ieco::CornerMode::kLate);
      const float max_cap = timing.pinMaxCapLimit(dp);
      const bool borderline_cap =
          std::isfinite(ncap) && std::isfinite(max_cap) && max_cap > 0.0f &&
          (ncap > 0.80f * max_cap);
      if (borderline_cap || (std::isfinite(ncap) && ncap > heavy_cap_thresh_f)) {
        const float stage_d = computeNetStageDelayS(dp, nid);
        if (borderline_cap || stage_d > heavy_delay_thresh_s) is_heavy_unbuf = true;
      }
    }

    auto extracted = extractRepeaterTree(nid, design, timing, opts);
    if (!extracted) continue;
    if (!seen_roots.insert(extracted->root_net).second) continue;

    const bool has_reps = !extracted->internal_repeaters.empty();
    const bool qualify =
        (has_reps && extracted->worst_leaf_slack_s < opts.slack_cutoff_s) ||
        (opts.include_unbuffered_hfn &&
         (extracted->leaves.size() >= opts.min_fanout_for_hfn || is_heavy_unbuf));
    if (!qualify || extracted->max_depth < opts.min_existing_depth ||
        extracted->internal_repeaters.size() < opts.min_existing_repeaters) {
      continue;
    }
    if (is_heavy_unbuf) heavy_tail_roots.insert(extracted->root_net);
    trees.push_back(std::move(*extracted));
  }

  std::sort(trees.begin(), trees.end(),
            [&](const ExtractedRepeaterTree& a, const ExtractedRepeaterTree& b) {
              if (a.worst_leaf_slack_s != b.worst_leaf_slack_s) {
                return a.worst_leaf_slack_s < b.worst_leaf_slack_s;
              }
              const bool ah = heavy_tail_roots.count(a.root_net) > 0;
              const bool bh = heavy_tail_roots.count(b.root_net) > 0;
              if (ah != bh) return ah;
              return a.leaves.size() > b.leaves.size();
            });
  // Reserve at least half of eff_max_trees for multi-leaf HFN & heavy-stage-delay tail trees
  // so large broadcast nets & overloaded DFF launch nets are never crowded out by 1-2 leaf
  // single-buffer critical nets before super_sink_dp / inv2 / buf2 / VG can optimize them!
  if (trees.size() > eff_max_trees) {
    std::vector<ExtractedRepeaterTree> hfn_trees, other_trees;
    for (auto& t : trees) {
      if (t.leaves.size() >= opts.min_fanout_for_hfn || heavy_tail_roots.count(t.root_net) > 0) {
        hfn_trees.push_back(std::move(t));
      } else {
        other_trees.push_back(std::move(t));
      }
    }
    const size_t hfn_quota = std::min(hfn_trees.size(), std::max<size_t>(eff_max_trees / 2, 1));
    const size_t other_quota = std::min(other_trees.size(), eff_max_trees - hfn_quota);
    std::vector<ExtractedRepeaterTree> selected;
    selected.reserve(eff_max_trees);
    for (size_t i = 0; i < hfn_quota; ++i) selected.push_back(std::move(hfn_trees[i]));
    for (size_t i = 0; i < other_quota; ++i) selected.push_back(std::move(other_trees[i]));
    for (size_t i = hfn_quota; i < hfn_trees.size() && selected.size() < eff_max_trees; ++i) {
      selected.push_back(std::move(hfn_trees[i]));
    }
    std::sort(selected.begin(), selected.end(),
              [](const ExtractedRepeaterTree& a, const ExtractedRepeaterTree& b) {
                if (a.worst_leaf_slack_s != b.worst_leaf_slack_s) {
                  return a.worst_leaf_slack_s < b.worst_leaf_slack_s;
                }
                return a.leaves.size() > b.leaves.size();
              });
    trees = std::move(selected);
  }
  res.trees_extracted = static_cast<uint32_t>(trees.size());

  uint32_t consecutive_no_commit = 0;
  uint32_t per_tree_gr_checks = 0;
  const uint32_t max_per_tree_gr_checks = opts.only_area_neutral_rebuilds ? 12u : 24u;
  const bool per_tree_gr_mode =
      opts.use_gr_routes && opts.verify_per_tree_gr && eval.routing().isAttached();
  for (const auto& orig_tree : trees) {
    if (res.trees_committed >= eff_max_commits) break;
    if (per_tree_gr_mode && per_tree_gr_checks >= max_per_tree_gr_checks) break;
    if (res.trees_attempted >= 20u && consecutive_no_commit >= 24u) break;
    if (!design.isNetAlive(orig_tree.root_net)) continue;

    // Re-extract live topology & polarity whenever an earlier commit may have altered
    // overlapping trees (e.g. an in-place BUF->INV polarity swap turning a downstream
    // repeater into an inverter so dissolve never flips Boolean polarity!).
    ExtractedRepeaterTree live_tree = orig_tree;
    if (res.trees_committed > 0u) {
      auto refreshed = extractRepeaterTree(orig_tree.root_net, design, timing, opts);
      if (!refreshed || refreshed->root_net != orig_tree.root_net || refreshed->leaves.empty() ||
          refreshed->max_depth < opts.min_existing_depth ||
          refreshed->internal_repeaters.size() < opts.min_existing_repeaters) {
        continue;
      }
      live_tree = std::move(*refreshed);
    }
    const ExtractedRepeaterTree& tree = live_tree;

    // PhysicalFieldPort density & live GR overflow budget check before inserting buffers in hotspots.
    // When IncrementalAbacus is active, `rto_resolve_site` searches nearby uncongested rows for
    // legal sites, so compare local utilization against max(max_local_utilization, max_util - 0.003).
    const ieco::RoutingView* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;
    const bool gr_congested_now =
        opts.use_gr_routes && rv != nullptr &&
        (rv->congestionOverflowAt(tree.root_loc) > 1.0f ||
         rv->totalOverflow() > std::max(200.0, 0.01 * static_cast<double>(design.aliveNetCount())));
    const float local_util =
        opts.field_port ? opts.field_port->utilizationAt(tree.root_loc) : 0.0f;
    const bool allow_insert = (!gr_congested_now && local_util <= opts.max_local_utilization);
    const int32_t dbu = std::max(1, design.dbuPerMicron());
    const int max_net_buf_delta =
        opts.use_gr_routes
            ? std::min<int>(8, std::max<int>(2, static_cast<int>(tree.leaves.size() / 4)))
            : 16;
    int64_t orig_rep_area_dbu2 = 0;
    for (ieco::InstId ri : tree.internal_repeaters) {
      if (design.isInstAlive(ri)) {
        orig_rep_area_dbu2 += design.masterSize(design.instMaster(ri)).area();
      }
    }

    ++res.trees_attempted;
    std::vector<ieco::PinId> watched;
    watched.reserve(tree.leaves.size() + 1);
    if (tree.root_driver_pin != ieco::kInvalidId) watched.push_back(tree.root_driver_pin);
    for (const auto& lf : tree.leaves) watched.push_back(lf.pin);

    std::vector<ieco::NetId> orig_nets = tree.internal_nets;
    orig_nets.push_back(tree.root_net);
    std::vector<ieco::InstId> seeds = tree.internal_repeaters;
    if (tree.root_inst != ieco::kInvalidId && design.isInstAlive(tree.root_inst)) {
      seeds.push_back(tree.root_inst);
    }
    const auto base = eval.measureCone(watched, orig_nets);
    // Apples-to-apples 2D-Steiner baseline when 3D GR is attached (matches ecc-sizer-refactor):
    // structural trials re-estimate modified/new nets with 2D-Steiner RC, so comparing against
    // 3D-GR `base` creates phantom speedups on detoured nets!
    const auto eval_base = (opts.use_gr_routes && rv != nullptr)
                               ? eval.measureSteinerBaseline(seeds, watched, orig_nets)
                               : base;
    const double dbu_per_m = std::max(1.0, static_cast<double>(design.dbuPerMicron())) * 1e6;
    const double wire_c_per_dbu =
        std::max(0.0, eval.parasitics().effectiveSignalCapFPerM()) / dbu_per_m;

    bool all_positive = true;
    for (const auto& lf : tree.leaves) {
      if (lf.inverted) {
        all_positive = false;
        break;
      }
    }
    bool can_dissolve_existing = true;
    for (ieco::InstId ri : tree.internal_repeaters) {
      if (!isRemovableRepeater(design, timing, ri, /*require_buffer_only=*/false)) {
        can_dissolve_existing = false;
        break;
      }
    }

    // Best-of-portfolio candidate evaluation across:
    //   {in_place_pol_swap, dissolve, par1, inv2, buf2, ss_dp, compact_hfn, vg2p}
    // Supports rebuilding BOTH already-buffered trees (dissolve + rebuild!) AND unbuffered nets!
    enum class WinKind { kNone, kInPlacePolSwap, kDissolve, kPar1, kInv2, kBuf2, kSsDp, kCompactHfn, kVg2p };
    struct PortfolioChoice {
      WinKind kind = WinKind::kNone;
      ieco::BufferTreePlan plan;
      ieco::MasterId root_driver_master = ieco::kInvalidId;
      InPlacePolaritySwapPlan pol_swap;
      double score = -1e18;
      bool drv_cleared = false;
      double area_delta_dbu2 = 0.0;
    };
    PortfolioChoice best;

    // Candidate 0 (Topology E): In-Place Polarity-Consistent BUF <-> INV DP (0 new cells/nets!)
    if (opts.enable_in_place_polarity_swap && tree.max_depth >= 2u &&
        tree.internal_repeaters.size() >= 2u) {
      auto pol_plan = buildInPlacePolaritySwap(tree, design, timing, scale, candidates);
      if (!pol_plan.swaps.empty()) {
        double swap_area_delta = 0.0;
        for (const auto& [ri, nm] : pol_plan.swaps) {
          swap_area_delta += design.masterSize(nm).area() -
                             design.masterSize(design.instMaster(ri)).area();
        }
        if ((!opts.only_area_neutral_rebuilds || swap_area_delta <= 0.0) &&
            analysis::fitsAreaChange(remaining_dbu2, swap_area_delta)) {
          analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, orig_nets);
          bool ok = true;
          for (const auto& [ri, nm] : pol_plan.swaps) {
            const int32_t old_w = design.masterSize(design.instMaster(ri)).w;
            if (!design.replaceMaster(ri, nm)) { ok = false; break; }
            const int32_t new_w = design.masterSize(nm).w;
            if (eval.abacus() && new_w != old_w) eval.abacus()->resizeCell(ri, new_w);
          }
          if (ok && eval.abacus() && !trial.flushAbacusMoves()) ok = false;
          if (ok) {
            const auto after = trial.evaluateTrial(watched, orig_nets);
            const bool hold_ok =
                !opts.check_hold ||
                (after.global_hold_wns >=
                     std::min(base.global_hold_wns, opts.hold_margin_s) - 0.05e-12f &&
                 after.global_hold_tns >= base.global_hold_tns - 0.1e-12f);
            const bool drv_ok =
                after.totalLocalDrv() <= base.totalLocalDrv() &&
                after.worst_slew_ratio <= std::max(base.worst_slew_ratio + 0.03f, 0.96f) &&
                after.worst_cap_ratio <= std::max(base.worst_cap_ratio + 0.03f, 0.97f);
            const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
            const float wns_g = after.global_wns - base.global_wns;
            if (hold_ok && drv_ok && wns_g >= -1e-12f &&
                (cone_g > std::max(opts.min_gain_s, 1.5e-12f) ||
                 wns_g > std::max(opts.min_gain_s, 1.5e-12f))) {
              best.kind = WinKind::kInPlacePolSwap;
              best.pol_swap = std::move(pol_plan);
              best.score = std::max(static_cast<double>(cone_g), static_cast<double>(wns_g));
              best.area_delta_dbu2 = swap_area_delta;
            }
          }
        }
      }
    }

    auto dissolveExistingInTrial = [&](uint32_t& removed_cnt, bool require_positive_polarity) -> bool {
      removed_cnt = 0;
      if (tree.internal_repeaters.empty()) return true;
      if (!can_dissolve_existing) return false;
      if (require_positive_polarity) {
        // Verify live root-to-load inversion parity is strictly even for EVERY non-repeater
        // load in the dissolved cone so pure dissolve can NEVER invert Boolean function!
        std::unordered_set<ieco::InstId> rep_set(tree.internal_repeaters.begin(),
                                                 tree.internal_repeaters.end());
        std::unordered_map<ieco::NetId, uint8_t> net_parity;
        std::vector<ieco::NetId> q;
        net_parity.emplace(tree.root_net, 0u);
        q.push_back(tree.root_net);
        size_t qh = 0;
        while (qh < q.size()) {
          const ieco::NetId cur_n = q[qh++];
          if (!design.isNetAlive(cur_n)) return false;
          const uint8_t cur_p = net_parity[cur_n];
          const ieco::PinId drv = design.netDriverPin(cur_n);
          for (ieco::PinId np : design.netPins(cur_n)) {
            if (!design.isPinAlive(np) || np == drv) continue;
            const ieco::InstId si = design.pinIsIoPort(np) ? ieco::kInvalidId : design.pinInst(np);
            if (si != ieco::kInvalidId && rep_set.count(si) > 0) {
              if (!design.isInstAlive(si)) return false;
              const ieco::MasterId mid = design.instMaster(si);
              const bool is_buf = timing.isMasterBuffer(mid);
              const bool is_inv = timing.isMasterInverter(mid);
              if (!is_buf && !is_inv) return false;
              ieco::NetId out_n = ieco::kInvalidId;
              for (ieco::PinId rp : design.instPins(si)) {
                if (design.isPinAlive(rp) && design.pinDir(rp) == ieco::PinDir::kOutput) {
                  out_n = design.pinNet(rp);
                  break;
                }
              }
              if (out_n == ieco::kInvalidId || !design.isNetAlive(out_n)) return false;
              const uint8_t next_p = static_cast<uint8_t>(cur_p ^ (is_inv ? 1u : 0u));
              auto [it, ins] = net_parity.emplace(out_n, next_p);
              if (!ins && it->second != next_p) return false;
              if (ins) q.push_back(out_n);
            } else if (cur_p != 0u) {
              return false;
            }
          }
        }
      }
      for (auto it = tree.internal_repeaters.rbegin(); it != tree.internal_repeaters.rend(); ++it) {
        if (design.isInstAlive(*it)) {
          if (!design.removeBuffer(*it)) return false;
          if (eval.abacus()) eval.abacus()->removeCell(*it);
          ++removed_cnt;
        }
      }
      return design.isNetAlive(tree.root_net);
    };

    auto evaluateTree = [&](analysis::LocalConeEvaluator::TrialScope& trial,
                            const std::vector<ieco::NetId>& nets) {
      auto m = trial.evaluateTrial(watched, nets);
      // Abacus may move unrelated neighbors. Their pre-existing fanout
      // cannot change through displacement and is absent from eval_base.
      // Continue to check their slew and capacitance after the moves.
      if (m.local_fanout_vios > 0) {
        m.local_fanout_vios = 0;
        for (auto net : nets) {
          if (!design.isNetAlive(net)) continue;
          const auto driver = design.netDriverPin(net);
          if (driver == ieco::kInvalidId) continue;
          const float limit = timing.pinMaxFanoutLimit(driver);
          if (!std::isfinite(limit) || limit <= 0) continue;
          size_t loads = 0;
          for (auto pin : design.netPins(net)) {
            if (pin != driver && design.isPinAlive(pin)) ++loads;
          }
          if (loads > limit) ++m.local_fanout_vios;
        }
      }
      return m;
    };

    auto evalPortfolioPlan = [&](WinKind kind, const ieco::BufferTreePlan& plan,
                                 bool is_dissolve_only,
                                 ieco::MasterId root_drv_master = ieco::kInvalidId) {
      if (!is_dissolve_only && plan.nodes.empty()) return;
      if (!tree.internal_repeaters.empty() && !can_dissolve_existing) return;
      const int est_net_delta = static_cast<int>(is_dissolve_only ? 0u : plan.nodes.size()) -
                                static_cast<int>(tree.internal_repeaters.size());
      if (est_net_delta > max_net_buf_delta) return;
      const bool do_root_resize =
          (root_drv_master != ieco::kInvalidId && tree.root_inst != ieco::kInvalidId &&
           design.isInstAlive(tree.root_inst) && !design.isInstProtected(tree.root_inst) &&
           root_drv_master != design.instMaster(tree.root_inst));
      double area_delta = -static_cast<double>(orig_rep_area_dbu2);
      if (do_root_resize) {
        area_delta += design.masterSize(root_drv_master).area() -
                      design.masterSize(design.instMaster(tree.root_inst)).area();
      }
      if (!is_dissolve_only) {
        for (const auto& nd : plan.nodes) {
          if (nd.master == ieco::kInvalidId) return;
          area_delta += design.masterSize(nd.master).area();
        }
        if ((!allow_insert || opts.only_area_neutral_rebuilds) && area_delta > 0.0) return;
        if (!analysis::fitsAreaChange(remaining_dbu2, area_delta)) return;
      }
      // Per-node local congestion & density guard for area-expanding plans (checks every
      // proposed buffer location, not just the tree root!).
      if (!is_dissolve_only && est_net_delta > 0) {
        for (const auto& nd : plan.nodes) {
          if (opts.use_gr_routes && rv != nullptr && rv->congestionOverflowAt(nd.location) > 1.0f) {
            return;
          }
          if (opts.field_port &&
              opts.field_port->utilizationAt(nd.location) > opts.max_local_utilization) {
            return;
          }
          if (eval.abacus() && eval.abacus()->active() &&
              eval.abacus()->localDensityAt(nd.location.x, nd.location.y, 6 * dbu, 2) > 0.965) {
            return;
          }
        }
      }
      analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, orig_nets);
      uint32_t removed_cnt = 0;
      if (!dissolveExistingInTrial(removed_cnt, /*require_positive_polarity=*/is_dissolve_only)) {
        return;
      }
      if (is_dissolve_only && removed_cnt == 0) return;

      ieco::MasterId chosen_root_m = do_root_resize ? root_drv_master : ieco::kInvalidId;
      if (do_root_resize) {
        const int32_t old_rw = design.masterSize(design.instMaster(tree.root_inst)).w;
        if (!design.replaceMaster(tree.root_inst, root_drv_master)) return;
        const int32_t new_rw = design.masterSize(root_drv_master).w;
        if (eval.abacus() && new_rw != old_rw) {
          eval.abacus()->resizeCell(tree.root_inst, new_rw);
        }
      }

      std::vector<ieco::NetId> eval_nets{tree.root_net};
      uint32_t inserted_cnt = 0;
      ieco::BufferTreePlan polished_plan = plan;
      std::vector<ieco::InstId> inserted_bufs;
      if (!is_dissolve_only) {
        ieco::BufferInsertionOptions bio;
        bio.buffer_name_prefix = "rto_buf";
        bio.net_name_prefix = "rto_net";
        const auto edits = design.applyBufferTree(plan, bio);
        if (!edits.ok || edits.insertions.empty()) return;
        for (const auto& ins : edits.insertions) {
          if (ins.output_net != ieco::kInvalidId) {
            trial.trackCreatedNet(ins.output_net);
            eval_nets.push_back(ins.output_net);
          }
          if (ins.buffer != ieco::kInvalidId && design.isInstAlive(ins.buffer)) {
            inserted_bufs.push_back(ins.buffer);
            if (eval.abacus()) {
              const auto loc = design.instLocation(ins.buffer);
              eval.abacus()->insertCell(ins.buffer, loc.x, loc.y);
            }
          }
        }
        if (eval.abacus() && !trial.flushAbacusMoves()) return;
        // Post-rebuild bottom-up NLDM co-sizing (matching Sizer analyticSizeRepeaterTree)
        if (opts.enable_post_rebuild_polish && !inserted_bufs.empty()) {
          trial.refreshLocalNets(eval_nets);
          analyticSizeRepeaterTreeInTrial(design, design, timing, scale, candidates, inserted_bufs,
                                          eval.abacus());
          if (eval.abacus() && !trial.flushAbacusMoves()) return;
        }
        inserted_cnt = static_cast<uint32_t>(edits.insertions.size());
      }

      auto after = evaluateTree(trial, eval_nets);
      // Optional 1-hop frozen-cone coordinate polish on promising small rebuilt trees (<= 4 repeaters;
      // larger trees already received zero-STA bottom-up NLDM co-sizing above).
      const bool rto_polish_worth =
          std::isfinite(after.cone_worst_slack) &&
          after.cone_worst_slack >= eval_base.cone_worst_slack - 6e-12f &&
          (!opts.check_hold ||
           after.global_hold_wns >=
               std::min(eval_base.global_hold_wns, opts.hold_margin_s) - 1e-12f);
      if (opts.enable_post_rebuild_polish && !is_dissolve_only && !inserted_bufs.empty() &&
          inserted_bufs.size() <= 4u && rto_polish_worth) {
        SetupOpOptions popts;
        popts.check_hold = opts.check_hold;
        popts.hold_margin_s = opts.hold_margin_s;
        popts.use_gr_routes = opts.use_gr_routes;
        popts.max_utilization = opts.max_utilization;
        std::vector<ieco::InstId> p_targets = inserted_bufs;
        if (tree.root_inst != ieco::kInvalidId && design.isInstAlive(tree.root_inst) &&
            !design.isInstProtected(tree.root_inst)) {
          p_targets.push_back(tree.root_inst);
        }
        after = polishFrozenConeInTrial(eval, trial, p_targets, watched, eval_nets, eval_base,
                                        after, candidates, popts, /*max_passes=*/1);
        if (inserted_bufs.size() == polished_plan.nodes.size()) {
          for (size_t k = 0; k < inserted_bufs.size(); ++k) {
            polished_plan.nodes[k].master = design.instMaster(inserted_bufs[k]);
          }
        }
        if (tree.root_inst != ieco::kInvalidId && design.isInstAlive(tree.root_inst)) {
          chosen_root_m = design.instMaster(tree.root_inst);
        }
      } else if (opts.enable_post_rebuild_polish && !is_dissolve_only &&
                 inserted_bufs.size() == polished_plan.nodes.size()) {
        for (size_t k = 0; k < inserted_bufs.size(); ++k) {
          polished_plan.nodes[k].master = design.instMaster(inserted_bufs[k]);
        }
      }
      const bool hold_ok =
          !opts.check_hold ||
          (after.global_hold_wns >=
               std::min(eval_base.global_hold_wns, opts.hold_margin_s) - 0.05e-12f &&
           after.global_hold_tns >= eval_base.global_hold_tns - 0.1e-12f);
      const bool drv_ratio_ok =
          after.local_fanout_vios <= eval_base.local_fanout_vios &&
          after.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.03f, 0.96f) &&
          after.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.03f, 0.97f);
      if (!hold_ok || !drv_ratio_ok || after.totalLocalDrv() > eval_base.totalLocalDrv()) return;
      const bool drv_cleared =
          (after.totalLocalDrv() < eval_base.totalLocalDrv()) ||
          (base.totalLocalDrv() > 0 && after.totalLocalDrv() < base.totalLocalDrv() &&
           after.worst_slew_ratio <= 0.90f && after.worst_cap_ratio <= 0.90f);
      const float cone_g = after.cone_worst_slack - eval_base.cone_worst_slack;
      const float wns_g = after.global_wns - eval_base.global_wns;
      // Never accept a global Setup WNS regression, even when a local DRV clears!
      if (wns_g < -1e-12f) return;

      const int net_rep_delta =
          static_cast<int>(inserted_cnt) - static_cast<int>(removed_cnt);
      const float dissolve_gr_floor =
          (is_dissolve_only && opts.use_gr_routes)
              ? std::max(opts.min_gain_s, 10e-12f)
              : opts.min_gain_s;
      const float min_req_gain =
          (net_rep_delta > 0)
              ? std::max(opts.min_gain_s,
                         std::max(3e-12f, 0.03f * scale.d_fo4) * static_cast<float>(net_rep_delta))
              : dissolve_gr_floor;
      if (!drv_cleared && cone_g <= min_req_gain && wns_g <= min_req_gain) return;

      const double score =
          (drv_cleared ? 1e-6 : 0.0) +
          std::max(static_cast<double>(cone_g), static_cast<double>(wns_g)) -
          0.015 * static_cast<double>(std::max(0, net_rep_delta)) *
              std::max(1e-12, static_cast<double>(scale.d_fo4));
      if (score > best.score) {
        best.kind = kind;
        best.plan = std::move(polished_plan);
        best.root_driver_master = chosen_root_m;
        best.score = score;
        best.drv_cleared = drv_cleared;
        best.area_delta_dbu2 = area_delta;
      }
    };

    // Candidate 1: Full-tree dissolve (legal whenever all leaves are positive polarity)
    if (opts.enable_dissolve && all_positive && !tree.internal_repeaters.empty()) {
      ieco::BufferTreePlan empty_plan;
      empty_plan.net = tree.root_net;
      evalPortfolioPlan(WinKind::kDissolve, empty_plan, /*is_dissolve_only=*/true);
    }

    // Candidates 2..6: Rebuild portfolio (works on BOTH buffered trees and unbuffered HFN nets!
    // Even in dense hotspots where !allow_insert, area-neutral/shrinking rebuilds such as
    // replacing existing BUF trees with smaller faster INV2 trees are still evaluated!).
    const bool allow_existing_area_neutral =
        !tree.internal_repeaters.empty() && can_dissolve_existing;
    if ((allow_insert || allow_existing_area_neutral) &&
        (tree.internal_repeaters.empty() || can_dissolve_existing)) {
      if (opts.enable_parallel_single && all_positive) {
        evalPortfolioPlan(WinKind::kPar1,
                          buildParallelSinglePlan(tree, wire_c_per_dbu, scale, candidates), false);
      }
      if (!all_positive && tree.leaves.size() >= opts.min_fanout_for_hfn) {
        for (bool invert : {false, true}) {
          if (invert ? !opts.enable_balanced_inv_tree : !opts.enable_balanced_buf_tree) continue;
          auto plan = buildMixedPolarityTree(tree, timing, candidates, scale, wire_c_per_dbu,
                                             opts.max_fanout_per_leaf_buf, invert);
          evalPortfolioPlan(invert ? WinKind::kInv2 : WinKind::kBuf2, plan, false);
        }
      }
      if (opts.enable_balanced_inv_tree) {
        evalPortfolioPlan(WinKind::kInv2,
                          buildBalancedInv2Plan(tree, wire_c_per_dbu, scale, candidates), false);
      }
      if (opts.enable_balanced_buf_tree && all_positive) {
        evalPortfolioPlan(WinKind::kBuf2,
                          buildBalancedBuf2Plan(tree, wire_c_per_dbu, scale, candidates), false);
      }
      std::function<bool(int32_t, int32_t, int32_t&, int32_t&)> rto_resolve_site;
      if (eval.abacus() && eval.abacus()->active()) {
        const auto reps = candidates.repeaterCandidates(false);
        const int32_t ref_w = reps.empty() ? std::max(1, design.siteWidthDbu() * 2) : reps[0].width_dbu;
        const int32_t rad = std::max(1, design.rowHeightDbu()) * 4;
        rto_resolve_site = [&eval, &opts, rv, ref_w, rad](int32_t x, int32_t y, int32_t& ox,
                                                          int32_t& oy) -> bool {
          const auto feas = eval.abacus()->queryBufferSite(x, y, ref_w, rad);
          if (feas.place_buf_ok &&
              (!rv || !opts.use_gr_routes ||
               rv->congestionOverflowAt({feas.snapped_x, feas.snapped_y}) <= 1.0f)) {
            ox = feas.snapped_x;
            oy = feas.snapped_y;
            return true;
          }
          if (rv != nullptr && opts.use_gr_routes) {
            const int32_t step = std::max(rad / 2, ref_w * 3);
            for (int ring = 1; ring <= 2; ++ring) {
              static constexpr int kDx[8] = {1, -1, 0, 0, 1, -1, 1, -1};
              static constexpr int kDy[8] = {0, 0, 1, -1, 1, 1, -1, -1};
              for (int d = 0; d < 8; ++d) {
                const int32_t px = x + kDx[d] * ring * step;
                const int32_t py = y + kDy[d] * ring * step;
                if (rv->congestionOverflowAt({px, py}) > 1.0f) continue;
                const auto f2 = eval.abacus()->queryBufferSite(px, py, ref_w, std::max(rad / 2, ref_w * 2), 0.94);
                if (f2.place_buf_ok && rv->congestionOverflowAt({f2.snapped_x, f2.snapped_y}) <= 1.0f) {
                  ox = f2.snapped_x;
                  oy = f2.snapped_y;
                  return true;
                }
              }
            }
          }
          return false;
        };
      }
      if (opts.enable_super_sink_dp) {
        if (all_positive) {
          evalPortfolioPlan(WinKind::kSsDp,
                            buildSuperSinkDpPlan(tree, wire_c_per_dbu, scale, candidates), false);
        }
        if (opts.enable_hierarchical_vg_ss_dp && tree.leaves.size() >= 8u &&
            tree.leaves.size() <= 1024u) {
          const auto hss = buildHierarchicalSuperSinkVgPlan(
              tree, wire_c_per_dbu, design, timing, eval.parasitics(), scale, candidates,
              rto_resolve_site, opts.enable_post_rebuild_polish);
          if (hss.valid && !hss.plan.nodes.empty()) {
            evalPortfolioPlan(WinKind::kSsDp, hss.plan, false, hss.chosen_driver_master);
          }
        }
      }
      if (opts.enable_compact_hfn_tree && all_positive &&
          tree.leaves.size() >= opts.min_fanout_for_hfn) {
        evalPortfolioPlan(WinKind::kCompactHfn,
                          buildCompactHfnBufferPlan(tree.root_net, tree.leaves, design, timing,
                                                    eval.parasitics(), scale, candidates,
                                                    opts.max_fanout_per_leaf_buf),
                          false);
      }
      if (opts.enable_dual_polarity_vg && tree.worst_leaf_slack_s < opts.slack_cutoff_s) {
        if (all_positive && tree.internal_repeaters.empty()) {
          const auto vg = solveDualPolarityVgForNet(
              tree.root_net, design, timing, eval.parasitics(), scale, candidates, rv,
              rto_resolve_site, /*include_inverters=*/true,
              /*include_driver_candidates=*/opts.enable_post_rebuild_polish, opts.use_gr_routes);
          if (vg.valid && !vg.plan.nodes.empty()) {
            evalPortfolioPlan(WinKind::kVg2p, vg.plan, false, vg.chosen_driver_master);
          }
        } else if (opts.enable_vg_on_existing_trees && tree.leaves.size() <= 48u) {
          const auto vg = buildDualPolarityVgForTree(
              tree, design, timing, eval.parasitics(), scale, candidates, rto_resolve_site,
              opts.enable_post_rebuild_polish);
          if (vg.valid && !vg.plan.nodes.empty()) {
            evalPortfolioPlan(WinKind::kVg2p, vg.plan, false, vg.chosen_driver_master);
          }
        }
      }
    }

    // Per-tree GR-verified commit helper when 3D GR is attached:
    // Applies EVERY winning tree (including kDissolve) inside an EcoTransaction + IncrementalAbacus
    // tx + GR RouteSnapshot, reroutes dirty nets on the live GR grid, re-extracts 3D GR RC on the
    // full touched set, and verifies global WNS/TNS/Hold/DRV/Overflow before accepting.
    const bool do_per_tree_gr = per_tree_gr_mode;
    bool committed_this = false;
    if (best.kind != WinKind::kNone && do_per_tree_gr) {
      ++per_tree_gr_checks;
      auto& routing = eval.routing();
      auto refreshGrNetsRc = [&](const std::vector<ieco::NetId>& nets,
                                 bool force_prop_clock = false) {
        eval.parasitics().setRoutingView(&routing);
        bool refreshed_clk = false;
        eval.parasitics().refreshGlobalRouteNetsRc(nets, /*include_clocks=*/false, &refreshed_clk);
        if (force_prop_clock && !refreshed_clk && timing.isPropagatedClock()) {
          timing.setPropagatedClock(true);
        }
      };

      if (routing.dirtyNetCount() > 0) {
        std::vector<ieco::NetId> pre_dirty = routing.dirtyNets();
        std::vector<ieco::NetId> pre_touched;
        routing.updateDirtyNets(0, &pre_touched);
        pre_dirty.insert(pre_dirty.end(), pre_touched.begin(), pre_touched.end());
        refreshGrNetsRc(pre_dirty);
        timing.updateIncremental();
      }
      const uint32_t pre_slots = design.numNetSlots();
      const auto gr_before = timing.globalMetrics();
      const double gr_ovf_before = routing.totalOverflow();

      // ExactEgr snapshots must be taken while dirty_nets is empty so rollback
      // restores an empty dirty set; ExactEgr automatically journals any
      // collateral pre-existing nets modified during updateDirtyNets(0).
      // Non-ExactEgr backends (native iRT GR / fallback) have no collateral
      // journaling and clear restored nets from dirty_nets, so we snapshot the
      // exact pre-slot union of touched/EventBus-dirty nets right before routing.
      const bool use_exact_egr = routing.isUsingExactEgr();
      ieco::RouteSnapshot gr_snap;
      if (use_exact_egr) {
        gr_snap = routing.snapshotRoutes(orig_nets);
        gr_snap.saved_trees.clear();
      }

      ieco::EcoTransaction tree_tx(design);
      if (eval.abacus()) eval.abacus()->beginTx();
      bool ok = true;
      bool root_clock_cap_changed = false;
      uint32_t removed_cnt = 0;
      uint32_t inserted_cnt = 0;
      std::unordered_set<ieco::NetId> dirty_nets(orig_nets.begin(), orig_nets.end());

      auto recordMovedNets = [&](const std::vector<ieco::InstId>& moved) {
        for (ieco::InstId mi : moved) {
          if (!design.isInstAlive(mi)) continue;
          for (ieco::PinId p : design.instPins(mi)) {
            const ieco::NetId nn = design.pinNet(p);
            if (nn != ieco::kInvalidId && design.isNetAlive(nn) && !design.isClockNet(nn) &&
                !timing.isClockNet(nn)) {
              dirty_nets.insert(nn);
            }
          }
        }
      };

      if (best.kind == WinKind::kInPlacePolSwap) {
        for (const auto& [ri, nm] : best.pol_swap.swaps) {
          const int32_t old_w = design.masterSize(design.instMaster(ri)).w;
          if (!design.replaceMaster(ri, nm)) { ok = false; break; }
          const int32_t new_w = design.masterSize(nm).w;
          if (eval.abacus() && new_w != old_w) eval.abacus()->resizeCell(ri, new_w);
        }
        if (ok && eval.abacus()) {
          std::vector<ieco::InstId> moved;
          eval.abacus()->applyPendingToDb(&moved);
          recordMovedNets(moved);
          if (!eval.abacus()->verifyTouchedSubrows()) ok = false;
        }
      } else {
        if (!dissolveExistingInTrial(removed_cnt,
                                     /*require_positive_polarity=*/(best.kind == WinKind::kDissolve))) {
          ok = false;
        }
        if (ok && best.root_driver_master != ieco::kInvalidId &&
            tree.root_inst != ieco::kInvalidId && design.isInstAlive(tree.root_inst) &&
            best.root_driver_master != design.instMaster(tree.root_inst)) {
          const int32_t old_rw = design.masterSize(design.instMaster(tree.root_inst)).w;
          ok = design.replaceMaster(tree.root_inst, best.root_driver_master);
          const int32_t new_rw = design.masterSize(best.root_driver_master).w;
          if (ok) {
            for (ieco::PinId rp : design.instPins(tree.root_inst)) {
              const ieco::NetId rn = design.pinNet(rp);
              if (rn == ieco::kInvalidId || !design.isNetAlive(rn)) continue;
              if (design.isClockNet(rn) || timing.isClockNet(rn)) {
                root_clock_cap_changed = true;
              } else {
                dirty_nets.insert(rn);
              }
            }
            if (eval.abacus() && new_rw != old_rw) {
              eval.abacus()->resizeCell(tree.root_inst, new_rw);
            }
          }
        }
        if (ok && best.kind != WinKind::kDissolve) {
          ieco::BufferInsertionOptions bio;
          bio.buffer_name_prefix = "rto_buf";
          bio.net_name_prefix = "rto_net";
          const auto edits = design.applyBufferTree(best.plan, bio);
          ok = edits.ok && !edits.insertions.empty();
          if (ok) {
            for (const auto& ins : edits.insertions) {
              if (ins.output_net != ieco::kInvalidId) dirty_nets.insert(ins.output_net);
              if (eval.abacus() && ins.buffer != ieco::kInvalidId) {
                const auto loc = design.instLocation(ins.buffer);
                eval.abacus()->insertCell(ins.buffer, loc.x, loc.y);
              }
            }
            inserted_cnt = static_cast<uint32_t>(edits.insertions.size());
          }
        }
        if (ok && eval.abacus()) {
          std::vector<ieco::InstId> moved;
          eval.abacus()->applyPendingToDb(&moved);
          recordMovedNets(moved);
          if (!eval.abacus()->verifyTouchedSubrows()) ok = false;
        }
      }

      // Collect the deterministic union of explicitly touched non-clock nets and
      // EventBus-invalidated nets (including routed clock nets when enabled).
      std::unordered_set<ieco::NetId> all_trial_dirty = dirty_nets;
      for (ieco::NetId rn : routing.dirtyNets()) {
        if (rn != ieco::kInvalidId) all_trial_dirty.insert(rn);
      }
      std::vector<ieco::NetId> trial_dirty_nets(all_trial_dirty.begin(), all_trial_dirty.end());
      std::sort(trial_dirty_nets.begin(), trial_dirty_nets.end());
      std::vector<ieco::NetId> restore_nets;
      restore_nets.reserve(trial_dirty_nets.size());
      for (ieco::NetId dn : trial_dirty_nets) {
        if (dn < pre_slots) restore_nets.push_back(dn);
      }
      if (!use_exact_egr && !restore_nets.empty()) {
        gr_snap = routing.snapshotRoutes(restore_nets);
        gr_snap.saved_trees.clear();
      }

      bool gr_accepted = false;
      if (ok) {
        for (ieco::NetId dn : dirty_nets) {
          if (dn != ieco::kInvalidId) routing.markDirtyNet(dn);
        }
        std::vector<ieco::NetId> gr_touched;
        routing.updateDirtyNets(0, &gr_touched);
        std::vector<ieco::NetId> fwd_refresh = trial_dirty_nets;
        fwd_refresh.insert(fwd_refresh.end(), gr_touched.begin(), gr_touched.end());
        refreshGrNetsRc(fwd_refresh, root_clock_cap_changed);
        timing.updateIncremental();

        const auto gr_after = timing.globalMetrics();
        const double gr_ovf_after = routing.totalOverflow();
        const float tns_tol_s = std::max(5e-12f, 0.002f * std::abs(gr_before.setup_tns));
        const bool gr_wns_ok = gr_after.setup_wns >= gr_before.setup_wns - 1.5e-12f;
        const bool gr_tns_ok = gr_after.setup_tns >= gr_before.setup_tns - tns_tol_s;
        const bool gr_progress =
            (gr_after.setup_wns > gr_before.setup_wns + 0.5e-12f) ||
            (gr_after.setup_tns > gr_before.setup_tns + 2.0e-12f) ||
            (best.drv_cleared &&
             (gr_after.slew_violations + gr_after.cap_violations + gr_after.fanout_violations <
              gr_before.slew_violations + gr_before.cap_violations + gr_before.fanout_violations));
        const bool gr_hold_ok =
            !opts.check_hold ||
            gr_after.hold_wns >= std::min(gr_before.hold_wns, opts.hold_margin_s) - 1.5e-12f;
        const bool gr_drv_ok =
            gr_after.slew_violations <= gr_before.slew_violations &&
            gr_after.cap_violations <= gr_before.cap_violations &&
            gr_after.fanout_violations <= gr_before.fanout_violations;
        const bool gr_ovf_ok =
            gr_ovf_after <= std::max(gr_ovf_before + 12.0, gr_ovf_before * 1.03);
        gr_accepted = gr_wns_ok && gr_tns_ok && gr_progress && gr_hold_ok && gr_drv_ok && gr_ovf_ok;
      }

      if (gr_accepted) {
        tree_tx.commit();
        if (eval.abacus()) eval.abacus()->commitTx();
        if (gr_snap.snapshot_id) routing.releaseSnapshot(gr_snap);
        remaining_dbu2 -= best.area_delta_dbu2;
        ++res.trees_committed;
        res.removed_repeaters += removed_cnt;
        res.inserted_repeaters += inserted_cnt;
        switch (best.kind) {
          case WinKind::kInPlacePolSwap: ++res.in_place_pol_swap_wins; break;
          case WinKind::kDissolve: ++res.dissolved_wins; break;
          case WinKind::kPar1: ++res.par1_wins; break;
          case WinKind::kInv2: ++res.inv2_wins; break;
          case WinKind::kBuf2: ++res.buf2_wins; break;
          case WinKind::kSsDp: ++res.ss_dp_wins; break;
          case WinKind::kCompactHfn: ++res.compact_hfn_wins; break;
          case WinKind::kVg2p: ++res.dual_pol_vg_wins; break;
          default: break;
        }
        committed_this = true;
      } else {
        const uint32_t post_slots = design.numNetSlots();
        eval.parasitics().eraseNetsFrom(pre_slots);
        for (ieco::NetId net = pre_slots; net < post_slots; ++net) {
          if (design.isNetAlive(net)) timing.clearNetParasitics(net);
        }
        if (eval.abacus()) eval.abacus()->rollbackTx();
        tree_tx.rollback();
        std::vector<ieco::NetId> post_rb_refresh = restore_nets;
        if (gr_snap.snapshot_id) {
          std::vector<ieco::NetId> gr_restored;
          routing.restoreRoutes(gr_snap, &gr_restored);
          for (ieco::NetId net = pre_slots; net < post_slots; ++net) routing.markDirtyNet(net);
          const std::vector<ieco::NetId> leftover = routing.dirtyNets();
          std::vector<ieco::NetId> gr_cleanup;
          routing.updateDirtyNets(0, &gr_cleanup);
          routing.releaseSnapshot(gr_snap);
          post_rb_refresh.insert(post_rb_refresh.end(), leftover.begin(), leftover.end());
          post_rb_refresh.insert(post_rb_refresh.end(), gr_restored.begin(), gr_restored.end());
          post_rb_refresh.insert(post_rb_refresh.end(), gr_cleanup.begin(), gr_cleanup.end());
        }
        refreshGrNetsRc(post_rb_refresh, root_clock_cap_changed);
        timing.updateIncremental();
      }
    } else if (best.kind == WinKind::kInPlacePolSwap) {
      analysis::LocalConeEvaluator::TrialScope commit_trial(eval, seeds, orig_nets);
      bool ok = true;
      for (const auto& [ri, nm] : best.pol_swap.swaps) {
        const int32_t old_w = design.masterSize(design.instMaster(ri)).w;
        if (!design.replaceMaster(ri, nm)) { ok = false; break; }
        const int32_t new_w = design.masterSize(nm).w;
        if (eval.abacus() && new_w != old_w) eval.abacus()->resizeCell(ri, new_w);
      }
      if (ok && eval.abacus() && !commit_trial.flushAbacusMoves()) ok = false;
      if (ok) {
        const auto after = commit_trial.evaluateTrial(watched, orig_nets);
        const bool hold_ok =
            !opts.check_hold ||
            after.global_hold_wns >= std::min(base.global_hold_wns, opts.hold_margin_s) - 1e-12f;
        const bool drv_ok =
            after.totalLocalDrv() <= base.totalLocalDrv() &&
            after.worst_slew_ratio <= std::max(base.worst_slew_ratio + 0.03f, 0.96f) &&
            after.worst_cap_ratio <= std::max(base.worst_cap_ratio + 0.03f, 0.97f);
        if (hold_ok && drv_ok && after.global_wns >= base.global_wns - 1e-12f) {
          commit_trial.commit();
          remaining_dbu2 -= best.area_delta_dbu2;
          timing.updateIncremental();
          ++res.trees_committed;
          ++res.in_place_pol_swap_wins;
          committed_this = true;
        }
      }
    } else if (best.kind != WinKind::kNone) {
      analysis::LocalConeEvaluator::TrialScope commit_trial(eval, seeds, orig_nets);
      uint32_t removed_cnt = 0;
      if (dissolveExistingInTrial(removed_cnt,
                                  /*require_positive_polarity=*/(best.kind == WinKind::kDissolve))) {
        std::vector<ieco::NetId> eval_nets{tree.root_net};
        uint32_t inserted_cnt = 0;
        bool ok = true;
        if (best.root_driver_master != ieco::kInvalidId && tree.root_inst != ieco::kInvalidId &&
            design.isInstAlive(tree.root_inst) &&
            best.root_driver_master != design.instMaster(tree.root_inst)) {
          const int32_t old_rw = design.masterSize(design.instMaster(tree.root_inst)).w;
          ok = design.replaceMaster(tree.root_inst, best.root_driver_master);
          const int32_t new_rw = design.masterSize(best.root_driver_master).w;
          if (ok && eval.abacus() && new_rw != old_rw) {
            eval.abacus()->resizeCell(tree.root_inst, new_rw);
          }
        }
        if (ok && best.kind != WinKind::kDissolve) {
          ieco::BufferInsertionOptions bio;
          bio.buffer_name_prefix = "rto_buf";
          bio.net_name_prefix = "rto_net";
          const auto edits = design.applyBufferTree(best.plan, bio);
          ok = edits.ok && !edits.insertions.empty();
          if (ok) {
            for (const auto& ins : edits.insertions) {
              if (ins.output_net != ieco::kInvalidId) {
                commit_trial.trackCreatedNet(ins.output_net);
                eval_nets.push_back(ins.output_net);
              }
              if (eval.abacus() && ins.buffer != ieco::kInvalidId) {
                const auto loc = design.instLocation(ins.buffer);
                eval.abacus()->insertCell(ins.buffer, loc.x, loc.y);
              }
            }
            if (eval.abacus() && !commit_trial.flushAbacusMoves()) ok = false;
            inserted_cnt = static_cast<uint32_t>(edits.insertions.size());
          }
        }
        if (ok) {
          const auto commit_after = evaluateTree(commit_trial, eval_nets);
          const bool commit_hold_ok =
              !opts.check_hold ||
              commit_after.global_hold_wns >=
                  std::min(eval_base.global_hold_wns, opts.hold_margin_s) - 1e-12f;
          const bool commit_drv_ok =
              commit_after.totalLocalDrv() <= eval_base.totalLocalDrv() &&
              commit_after.local_fanout_vios <= eval_base.local_fanout_vios &&
              commit_after.worst_slew_ratio <=
                  std::max(eval_base.worst_slew_ratio + 0.03f, 0.96f) &&
              commit_after.worst_cap_ratio <=
                  std::max(eval_base.worst_cap_ratio + 0.03f, 0.97f);
          if (commit_hold_ok && commit_drv_ok &&
              commit_after.global_wns >= eval_base.global_wns - 1e-12f) {
            commit_trial.commit();
            remaining_dbu2 -= best.area_delta_dbu2;
            timing.updateIncremental();
            ++res.trees_committed;
            res.removed_repeaters += removed_cnt;
            res.inserted_repeaters += inserted_cnt;
            switch (best.kind) {
              case WinKind::kDissolve: ++res.dissolved_wins; break;
              case WinKind::kPar1: ++res.par1_wins; break;
              case WinKind::kInv2: ++res.inv2_wins; break;
              case WinKind::kBuf2: ++res.buf2_wins; break;
              case WinKind::kSsDp: ++res.ss_dp_wins; break;
              case WinKind::kCompactHfn: ++res.compact_hfn_wins; break;
              case WinKind::kVg2p: ++res.dual_pol_vg_wins; break;
              default: break;
            }
            committed_this = true;
          }
        }
      }
    }
    if (committed_this) consecutive_no_commit = 0;
    else ++consecutive_no_commit;

    // Strategy 1b fallback: Per-buffer greedy dissolve for back-to-back or low-fanout buffers
    // when full-tree portfolio was vetoed by a sibling HFN branch!
    if (!committed_this && opts.enable_dissolve && !tree.internal_repeaters.empty()) {
      uint32_t single_removed = 0;
      for (auto it = tree.internal_repeaters.rbegin(); it != tree.internal_repeaters.rend(); ++it) {
        const ieco::InstId ri = *it;
        RepeaterEndpoints ep;
        if (!isRemovableRepeater(design, timing, ri, /*require_buffer_only=*/true, &ep)) {
          continue;
        }
        const ieco::NetId in_net = ep.in_net;
        const ieco::NetId out_net = ep.out_net;
        const auto out_pins = design.netPins(out_net);
        const size_t out_fo = out_pins.size() > 0 ? (out_pins.size() - 1) : 0;
        bool back_to_back = false;
        const ieco::PinId in_drv = design.netDriverPin(in_net);
        if (in_drv != ieco::kInvalidId && !design.pinIsIoPort(in_drv)) {
          const ieco::InstId idi = design.pinInst(in_drv);
          if (idi != ieco::kInvalidId && design.isInstAlive(idi) &&
              (timing.isMasterBuffer(design.instMaster(idi)) ||
               timing.isMasterInverter(design.instMaster(idi)))) {
            back_to_back = true;
          }
        }
        if (!back_to_back) {
          for (ieco::PinId op : out_pins) {
            if (!design.isPinAlive(op) || design.pinIsIoPort(op)) continue;
            const ieco::InstId oi = design.pinInst(op);
            if (oi != ieco::kInvalidId && oi != ri && design.isInstAlive(oi) &&
                (timing.isMasterBuffer(design.instMaster(oi)) ||
                 timing.isMasterInverter(design.instMaster(oi)))) {
              back_to_back = true;
              break;
            }
          }
        }
        if (!back_to_back && out_fo > 2) continue;
        const auto in_pins_1b = design.netPins(in_net);
        const size_t merged_fo_1b =
            (in_pins_1b.size() > 2 ? (in_pins_1b.size() - 2) : 0) + out_fo;
        if (opts.use_gr_routes && merged_fo_1b > 16) continue;

        std::vector<ieco::PinId> pair_watched;
        for (ieco::PinId np : in_pins_1b) {
          if (design.isPinAlive(np) && design.pinInst(np) != ri) pair_watched.push_back(np);
        }
        for (ieco::PinId np : out_pins) {
          if (design.isPinAlive(np) && design.pinInst(np) != ri) pair_watched.push_back(np);
        }
        std::vector<ieco::NetId> pair_nets{in_net, out_net};
        std::vector<ieco::InstId> pair_seeds{ri};
        if (in_drv != ieco::kInvalidId && !design.pinIsIoPort(in_drv)) {
          const ieco::InstId idi = design.pinInst(in_drv);
          if (idi != ieco::kInvalidId && design.isInstAlive(idi)) pair_seeds.push_back(idi);
        }
        const auto cur_base =
            (opts.use_gr_routes && eval.routing().isAttached())
                ? eval.measureSteinerBaseline(pair_seeds, pair_watched, pair_nets)
                : eval.measureCone(pair_watched, pair_nets);
        const double released_dbu2 = design.masterSize(design.instMaster(ri)).area();
        bool passed_2d = false;
        {
          analysis::LocalConeEvaluator::TrialScope trial(eval, pair_seeds, pair_nets);
          if (design.removeBuffer(ri)) {
            if (eval.abacus()) eval.abacus()->removeCell(ri);
            const auto after = trial.evaluateTrial(pair_watched, pair_nets);
            const float req_dissolve_gain =
                opts.use_gr_routes ? std::max(opts.min_gain_s, 10e-12f) : opts.min_gain_s;
            const bool hold_ok =
                !opts.check_hold ||
                after.global_hold_wns >=
                    std::min(cur_base.global_hold_wns, opts.hold_margin_s) - 1e-12f;
            const bool drv_ok =
                after.totalLocalDrv() <= cur_base.totalLocalDrv() &&
                after.worst_slew_ratio <= std::max(cur_base.worst_slew_ratio + 0.03f, 0.96f) &&
                after.worst_cap_ratio <= std::max(cur_base.worst_cap_ratio + 0.03f, 0.97f);
            if (hold_ok && drv_ok &&
                after.cone_worst_slack > cur_base.cone_worst_slack + req_dissolve_gain &&
                after.global_wns >= cur_base.global_wns - 1e-12f) {
              passed_2d = true;
              if (!per_tree_gr_mode) {
                trial.commit();
                timing.updateIncremental();
              }
            }
          }
        }
        if (passed_2d) {
          bool committed_1b = true;
          if (per_tree_gr_mode) {
            committed_1b = commitPerEditWithGrGuard(
                eval, opts, pair_nets, [&](std::unordered_set<ieco::NetId>&) -> bool {
                  if (!design.removeBuffer(ri)) return false;
                  if (eval.abacus()) eval.abacus()->removeCell(ri);
                  return true;
                });
          }
          if (committed_1b) {
            remaining_dbu2 += released_dbu2;
            ++single_removed;
            ++res.removed_repeaters;
          }
        }
      }
      if (single_removed > 0) {
        ++res.trees_committed;
        ++res.dissolved_wins;
      }
    }
  }

  // Direct Critical-Path Back-to-Back Buffer Dissolve:
  // Walk top-48 negative-slack paths and greedily remove redundant stacked buffers
  // (e.g. vg_buf -> rd_buf -> buffer_coord -> rd_buf chains where intermediate trees
  // have fanout > 1 and were not merged by extractRepeaterTree!).
  if (opts.enable_dissolve && res.trees_committed < opts.max_commits) {
    const auto crit_ends = timing.findPathEnds(ieco::CornerMode::kLate, 48);
    std::unordered_set<ieco::InstId> tried_bufs;
    for (const auto& pe : crit_ends) {
      if (pe.slack_s >= opts.slack_cutoff_s || res.trees_committed >= opts.max_commits) {
        break;
      }
      for (ieco::PinId p : pe.path_pins) {
        if (res.trees_committed >= opts.max_commits) break;
        if (!design.isPinAlive(p) || design.pinIsIoPort(p)) continue;
        const ieco::InstId bi = design.pinInst(p);
        if (bi == ieco::kInvalidId || !tried_bufs.insert(bi).second) continue;
        RepeaterEndpoints ep;
        if (!isRemovableRepeater(design, timing, bi, /*require_buffer_only=*/true, &ep)) {
          continue;
        }
        const ieco::NetId in_net = ep.in_net;
        const ieco::NetId out_net = ep.out_net;
        const ieco::PinId in_drv = design.netDriverPin(in_net);
        if (in_drv == ieco::kInvalidId || timing.isClockPin(in_drv)) continue;
        const auto out_pins = design.netPins(out_net);
        const size_t out_fo = out_pins.size() > 0 ? (out_pins.size() - 1) : 0;
        bool back_to_back = false;
        if (!design.pinIsIoPort(in_drv)) {
          const ieco::InstId idi = design.pinInst(in_drv);
          if (idi != ieco::kInvalidId && design.isInstAlive(idi) &&
              (timing.isMasterBuffer(design.instMaster(idi)) ||
               timing.isMasterInverter(design.instMaster(idi)))) {
            back_to_back = true;
          }
        }
        if (!back_to_back) {
          for (ieco::PinId op : out_pins) {
            if (!design.isPinAlive(op) || design.pinIsIoPort(op)) continue;
            const ieco::InstId oi = design.pinInst(op);
            if (oi != ieco::kInvalidId && oi != bi && design.isInstAlive(oi) &&
                (timing.isMasterBuffer(design.instMaster(oi)) ||
                 timing.isMasterInverter(design.instMaster(oi)))) {
              back_to_back = true;
              break;
            }
          }
        }
        if (!back_to_back && out_fo > 3) continue;
        const auto in_pins_dp = design.netPins(in_net);
        const size_t merged_fo_dp =
            (in_pins_dp.size() > 2 ? (in_pins_dp.size() - 2) : 0) + out_fo;
        if (opts.use_gr_routes && merged_fo_dp > 16) continue;

        std::vector<ieco::PinId> watched;
        for (ieco::PinId np : in_pins_dp) {
          if (design.isPinAlive(np) && design.pinInst(np) != bi) watched.push_back(np);
        }
        for (ieco::PinId np : out_pins) {
          if (design.isPinAlive(np) && design.pinInst(np) != bi) watched.push_back(np);
        }
        std::vector<ieco::NetId> pair_nets{in_net, out_net};
        std::vector<ieco::InstId> pair_seeds{bi};
        if (!design.pinIsIoPort(in_drv)) {
          const ieco::InstId idi = design.pinInst(in_drv);
          if (idi != ieco::kInvalidId && design.isInstAlive(idi)) pair_seeds.push_back(idi);
        }
        const auto base_m =
            (opts.use_gr_routes && eval.routing().isAttached())
                ? eval.measureSteinerBaseline(pair_seeds, watched, pair_nets)
                : eval.measureCone(watched, pair_nets);
        bool passed_2d = false;
        {
          analysis::LocalConeEvaluator::TrialScope trial(eval, pair_seeds, pair_nets);
          if (design.removeBuffer(bi)) {
            if (eval.abacus()) eval.abacus()->removeCell(bi);
            const auto after_m = trial.evaluateTrial(watched, pair_nets);
            const float req_dissolve_gain =
                opts.use_gr_routes ? std::max(opts.min_gain_s, 10e-12f) : opts.min_gain_s;
            const bool hold_ok =
                !opts.check_hold ||
                after_m.global_hold_wns >=
                    std::min(base_m.global_hold_wns, opts.hold_margin_s) - 1e-12f;
            const bool drv_ok =
                after_m.totalLocalDrv() <= base_m.totalLocalDrv() &&
                after_m.worst_slew_ratio <= std::max(base_m.worst_slew_ratio + 0.03f, 0.96f) &&
                after_m.worst_cap_ratio <= std::max(base_m.worst_cap_ratio + 0.03f, 0.97f);
            if (hold_ok && drv_ok &&
                after_m.cone_worst_slack > base_m.cone_worst_slack + req_dissolve_gain &&
                after_m.global_wns >= base_m.global_wns - 1e-12f) {
              passed_2d = true;
              if (!per_tree_gr_mode) {
                trial.commit();
                timing.updateIncremental();
              }
            }
          }
        }
        if (passed_2d) {
          bool committed_dp = true;
          if (per_tree_gr_mode) {
            committed_dp = commitPerEditWithGrGuard(
                eval, opts, pair_nets, [&](std::unordered_set<ieco::NetId>&) -> bool {
                  if (!design.removeBuffer(bi)) return false;
                  if (eval.abacus()) eval.abacus()->removeCell(bi);
                  return true;
                });
          }
          if (committed_dp) {
            ++res.trees_committed;
            ++res.dissolved_wins;
            ++res.removed_repeaters;
          }
        }
      }
    }
  }

  if (res.trees_committed > 0) {
    timing.updateIncremental();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  return res;
}

}  // namespace ecc_placeopt::opt
