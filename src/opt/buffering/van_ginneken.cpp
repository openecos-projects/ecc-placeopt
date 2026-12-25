// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/opt/buffering/van_ginneken.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <queue>
#include <unordered_map>

#include "ecc_placeopt/opt/buffering/vg_cuda.hpp"

namespace ecc_placeopt::opt {
namespace {

constexpr double kEpsSlack = 1e-16;

struct DpNode {
  enum class Kind : uint8_t { kLoad, kWire, kJunction };
  Kind kind = Kind::kLoad;
  int left = -1;
  int right = -1;
  int32_t x = 0;
  int32_t y = 0;
  double wire_res = 0.0;
  double wire_cap = 0.0;
  int load_idx = -1;
};

struct DpChoice {
  double cap_f = 0.0;
  double req_rise_s = -std::numeric_limits<double>::infinity();
  double req_fall_s = -std::numeric_limits<double>::infinity();
  // Exact 1-hop downstream slew-to-delay recovery required times when a repeater
  // is inserted above an unbuffered subtree (cleared once buffered_below == true).
  double req_buf_rise_s = -std::numeric_limits<double>::infinity();
  double req_buf_fall_s = -std::numeric_limits<double>::infinity();
  uint32_t buffers = 0;
  uint32_t depth = 0;
  uint32_t fanout = 0;
  double area_um2 = 0.0;
  bool inverted = false;
  bool buffered_below = false;
  bool direct_load = false;
  bool just_buffered = false;
  uint32_t serial_room = std::numeric_limits<uint32_t>::max();
  int left_idx = -1;
  int right_idx = -1;
  int repeater_idx = -1;  // -1 => unbuffered
  int32_t placed_x = 0;
  int32_t placed_y = 0;

  double worstReq() const { return std::min(req_rise_s, req_fall_s); }
  double worstBufReq() const { return std::min(req_buf_rise_s, req_buf_fall_s); }
};

void pruneFrontier(std::vector<DpChoice>& frontier, uint32_t max_frontier) {
  if (frontier.size() <= 1) return;
  std::vector<DpChoice> out;
  out.reserve(std::min<size_t>(frontier.size(), max_frontier * 2));
  for (int pol = 0; pol < 2; ++pol) {
    const bool inv = (pol == 1);
    std::vector<DpChoice> sub;
    for (const auto& c : frontier) {
      if (c.inverted == inv) sub.push_back(c);
    }
    if (sub.empty()) continue;
    std::sort(sub.begin(), sub.end(), [](const DpChoice& a, const DpChoice& b) {
      if (a.cap_f != b.cap_f) return a.cap_f < b.cap_f;
      if (a.worstReq() != b.worstReq()) return a.worstReq() > b.worstReq();
      if (a.worstBufReq() != b.worstBufReq()) return a.worstBufReq() > b.worstBufReq();
      return a.buffers < b.buffers;
    });
    std::vector<DpChoice> pareto;
    pareto.reserve(sub.size());
    double best_req = -std::numeric_limits<double>::infinity();
    double best_buf_req = -std::numeric_limits<double>::infinity();
    uint32_t best_inf_buffers = std::numeric_limits<uint32_t>::max();
    for (const auto& c : sub) {
      const double r = c.worstReq();
      const double rb = c.worstBufReq();
      const bool inf_unconstrained =
          (std::isinf(r) && r > 0.0) && (std::isinf(rb) && rb > 0.0);
      if (inf_unconstrained) {
        // Keep smallest-cap unconstrained choice AND any larger-cap choice with strictly
        // fewer buffers (down to 0) so both branch-isolation and unbuffered paths survive.
        if (c.buffers < best_inf_buffers) {
          best_inf_buffers = c.buffers;
          pareto.push_back(c);
        }
        continue;
      }
      if (r > best_req + kEpsSlack || rb > best_buf_req + kEpsSlack) {
        best_req = std::max(best_req, r);
        best_buf_req = std::max(best_buf_req, rb);
        pareto.push_back(c);
      }
    }
    if (pareto.size() > max_frontier) {
      // Uniformly stride-downsample while keeping min-cap and max-req extremes.
      std::vector<DpChoice> sampled;
      sampled.reserve(max_frontier);
      const size_t n = pareto.size();
      for (uint32_t i = 0; i < max_frontier; ++i) {
        const size_t idx = (i == max_frontier - 1)
                               ? (n - 1)
                               : static_cast<size_t>(static_cast<double>(i) * (n - 1) /
                                                     std::max<uint32_t>(1, max_frontier - 1));
        sampled.push_back(pareto[idx]);
      }
      pareto = std::move(sampled);
    }
    for (auto& c : pareto) out.push_back(std::move(c));
  }
  frontier = std::move(out);
}

// A small worst-required-time advantage does not dominate a different
// rise/fall tradeoff. Keep feasible resource budgets for the parent too.
void pruneConstrained(std::vector<DpChoice>& front, const DualPolarityVgInput& input) {
  if (front.size() < 2) return;
  std::stable_sort(front.begin(), front.end(), [](const DpChoice& a, const DpChoice& b) {
    if (a.cap_f != b.cap_f) return a.cap_f < b.cap_f;
    if (a.buffers != b.buffers) return a.buffers < b.buffers;
    return a.worstReq() > b.worstReq();
  });
  std::vector<DpChoice> result;
  const auto limit = std::max(2u, input.max_frontier);
  // Preserve a direct path at a junction even if the cheaper local
  // solution moves all loads. Do not prune a two-branch solution against
  // a cheaper single branch when two independent branches are requested.
  for (bool inverted : {false, true}) {
    std::vector<DpChoice> keep;
    for (const auto& c : front) {
      if (c.inverted != inverted) continue;
      const bool dominated = std::any_of(keep.begin(), keep.end(), [&](const auto& a) {
        if (input.parallel_split &&
            (a.buffers != c.buffers || a.direct_load != c.direct_load)) return false;
        return a.buffers <= c.buffers && a.depth <= c.depth && a.fanout <= c.fanout &&
               a.serial_room >= c.serial_room &&
               a.req_rise_s >= c.req_rise_s && a.req_fall_s >= c.req_fall_s &&
               a.req_buf_rise_s >= c.req_buf_rise_s && a.req_buf_fall_s >= c.req_buf_fall_s;
      });
      if (!dominated) keep.push_back(c);
    }
    if (keep.size() <= limit) {
      result.insert(result.end(), keep.begin(), keep.end());
      continue;
    }
    // 5-anchor thinning + wire-only preservation:
    // Keep buffers==0 (wire-only), min-cap, max-cap, max-worst-req, max-req-rise, max-req-fall,
    // and uniformly stride the remaining slots across capacitance.
    std::vector<bool> picked(keep.size(), false);
    auto pickIdx = [&](size_t idx) {
      if (idx < keep.size() && !picked[idx]) {
        picked[idx] = true;
        result.push_back(keep[idx]);
      }
    };
    const auto wire = std::find_if(keep.begin(), keep.end(), [](const auto& c) { return !c.buffers; });
    if (wire != keep.end()) pickIdx(static_cast<size_t>(wire - keep.begin()));
    pickIdx(0);
    pickIdx(keep.size() - 1);
    size_t best_w = 0, best_r = 0, best_f = 0;
    for (size_t i = 1; i < keep.size(); ++i) {
      if (keep[i].worstReq() > keep[best_w].worstReq()) best_w = i;
      if (keep[i].req_rise_s > keep[best_r].req_rise_s) best_r = i;
      if (keep[i].req_fall_s > keep[best_f].req_fall_s) best_f = i;
    }
    pickIdx(best_w);
    pickIdx(best_r);
    pickIdx(best_f);
    std::vector<size_t> rem;
    rem.reserve(keep.size());
    for (size_t i = 0; i < keep.size(); ++i) {
      if (!picked[i]) rem.push_back(i);
    }
    const size_t picked_cnt = keep.size() - rem.size();
    const size_t slots = (limit > picked_cnt) ? (limit - picked_cnt) : 0u;
    for (size_t k = 0; k < slots && !rem.empty(); ++k) {
      const size_t ridx = (slots == 1) ? (rem.size() / 2)
                                       : (k * (rem.size() - 1)) / (slots - 1);
      pickIdx(rem[ridx]);
    }
  }
  front.swap(result);
}

// Helper: add wire chain from child node to target (tx, ty) with near-driver fractional taps
// {0.65, 0.35, 0.15} on root-adjacent segments when `add_near_root_taps` is true.
int appendWireChain(int child, int32_t tx, int32_t ty, double wire_res_per_dbu,
                    double wire_cap_per_dbu, int32_t max_step_dbu, bool add_near_root_taps,
                    std::vector<DpNode>& out) {
  const int32_t cx = out[static_cast<size_t>(child)].x;
  const int32_t cy = out[static_cast<size_t>(child)].y;
  const double dist = std::abs(static_cast<double>(tx - cx)) +
                      std::abs(static_cast<double>(ty - cy));
  const double tot_r = dist * wire_res_per_dbu;
  const double tot_c = dist * wire_cap_per_dbu;
  std::vector<double> ts;
  if (max_step_dbu > 0 && dist > static_cast<double>(max_step_dbu)) {
    const int n_steps = std::min(12, static_cast<int>(std::ceil(dist / max_step_dbu)));
    for (int s = 1; s <= n_steps; ++s) ts.push_back(static_cast<double>(s) / n_steps);
  } else {
    ts.push_back(1.0);
  }
  if (add_near_root_taps && dist > 100.0) {
    // Near-driver fractional taps at distances 0.65, 0.35, 0.15 from root (t = 0.35, 0.65, 0.85)
    for (double f : {0.35, 0.65, 0.85}) ts.push_back(f);
    std::sort(ts.begin(), ts.end());
    std::vector<double> uniq;
    for (double v : ts) {
      if (uniq.empty() || v - uniq.back() > 0.04) uniq.push_back(v);
    }
    if (uniq.empty() || uniq.back() < 0.999) uniq.push_back(1.0);
    ts = std::move(uniq);
  }
  int cur = child;
  double prev_t = 0.0;
  for (double t : ts) {
    const double dt = std::max(0.0, t - prev_t);
    DpNode wn;
    wn.kind = DpNode::Kind::kWire;
    wn.left = cur;
    wn.x = static_cast<int32_t>(std::llround(cx + t * (tx - cx)));
    wn.y = static_cast<int32_t>(std::llround(cy + t * (ty - cy)));
    wn.wire_res = tot_r * dt;
    wn.wire_cap = tot_c * dt;
    out.push_back(wn);
    cur = static_cast<int>(out.size()) - 1;
    prev_t = t;
  }
  return cur;
}

// Topology S2: Adaptive Timing-Driven Prim-Dijkstra tree (alpha tuned by urgency).
int buildPrimDijkstraDpTree(const DualPolarityVgInput& input, double wire_res_per_dbu,
                            double wire_cap_per_dbu, int32_t max_step_dbu,
                            std::vector<DpNode>& out) {
  const size_t m = input.loads.size();
  if (m == 0) return -1;
  if (m == 1) {
    DpNode ln{DpNode::Kind::kLoad, -1, -1, input.loads[0].x, input.loads[0].y, 0.0, 0.0, 0};
    out.push_back(ln);
    return appendWireChain(0, input.root_x, input.root_y, wire_res_per_dbu, wire_cap_per_dbu,
                           max_step_dbu, true, out);
  }
  // Node 0 = root, nodes 1..m = loads
  const size_t V = m + 1;
  std::vector<int32_t> px(V), py(V);
  std::vector<double> req(V, std::numeric_limits<double>::infinity());
  px[0] = input.root_x;
  py[0] = input.root_y;
  double min_req = std::numeric_limits<double>::infinity();
  double max_req = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < m; ++i) {
    px[i + 1] = input.loads[i].x;
    py[i + 1] = input.loads[i].y;
    const double r = std::min(static_cast<double>(input.loads[i].required_rise_s),
                              static_cast<double>(input.loads[i].required_fall_s));
    req[i + 1] = r;
    if (std::isfinite(r)) {
      min_req = std::min(min_req, r);
      max_req = std::max(max_req, r);
    }
  }
  const double span = (std::isfinite(min_req) && std::isfinite(max_req) && max_req > min_req + 1e-15)
                          ? (max_req - min_req)
                          : std::max(1e-12, static_cast<double>(input.ref_fo4_delay_s));

  std::vector<bool> in_tree(V, false);
  std::vector<double> path_len(V, 0.0);
  std::vector<int> parent(V, -1);
  in_tree[0] = true;
  for (size_t step = 1; step < V; ++step) {
    int best_u = -1, best_v = -1;
    double best_cost = std::numeric_limits<double>::infinity();
    for (size_t v = 1; v < V; ++v) {
      if (in_tree[v]) continue;
      // More critical sinks use higher alpha (shorter path to root); non-critical use lower alpha (wire sharing)
      const double urgency = std::isfinite(req[v])
                                 ? std::clamp(1.0 - (req[v] - min_req) / span, 0.0, 1.0)
                                 : 0.0;
      const double alpha = 0.20 + 0.65 * urgency;
      for (size_t u = 0; u < V; ++u) {
        if (!in_tree[u]) continue;
        const double d = std::abs(static_cast<double>(px[u] - px[v])) +
                         std::abs(static_cast<double>(py[u] - py[v]));
        const double cost = alpha * path_len[u] + d;
        if (cost < best_cost) {
          best_cost = cost;
          best_u = static_cast<int>(u);
          best_v = static_cast<int>(v);
        }
      }
    }
    if (best_v < 0) break;
    in_tree[best_v] = true;
    parent[best_v] = best_u;
    path_len[best_v] = path_len[best_u] +
                       std::abs(static_cast<double>(px[best_u] - px[best_v])) +
                       std::abs(static_cast<double>(py[best_u] - py[best_v]));
  }
  std::vector<std::vector<int>> adj(V);
  for (size_t v = 1; v < V; ++v) {
    if (parent[v] >= 0) adj[parent[v]].push_back(static_cast<int>(v));
  }
  // Postorder binarization: fold children sorted by slack (non-critical folded below critical
  // so 1 buffer easily isolates the non-critical subtree!).
  std::function<int(int)> buildRec = [&](int u) -> int {
    std::vector<std::pair<double, int>> kids;
    if (u > 0) {
      DpNode ln{DpNode::Kind::kLoad, -1, -1, px[u], py[u], 0.0, 0.0, u - 1};
      out.push_back(ln);
      kids.push_back({req[u], static_cast<int>(out.size()) - 1});
    }
    for (int v : adj[u]) {
      const int sub = buildRec(v);
      if (sub >= 0) {
        const int w = appendWireChain(sub, px[u], py[u], wire_res_per_dbu, wire_cap_per_dbu,
                                      max_step_dbu, u == 0, out);
        kids.push_back({req[v], w});
      }
    }
    if (kids.empty()) return -1;
    // Sort non-critical (largest req) first so non-critical subtrees merge together first!
    std::sort(kids.begin(), kids.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    int cur = kids[0].second;
    for (size_t i = 1; i < kids.size(); ++i) {
      DpNode jn{DpNode::Kind::kJunction, cur, kids[i].second, px[u], py[u], 0.0, 0.0, -1};
      out.push_back(jn);
      cur = static_cast<int>(out.size()) - 1;
    }
    return cur;
  };
  return buildRec(0);
}

// Topology S3: Crit / Non-Crit Root-Split tree — isolates non-critical loads onto a dedicated
// root-attached subtree while keeping critical loads direct or tightly clustered.
int buildCritSplitDpTree(const DualPolarityVgInput& input, double wire_res_per_dbu,
                         double wire_cap_per_dbu, int32_t max_step_dbu,
                         std::vector<DpNode>& out) {
  const size_t m = input.loads.size();
  if (m < 2) return -1;
  double min_req = std::numeric_limits<double>::infinity();
  for (const auto& ld : input.loads) {
    const double r = std::min(static_cast<double>(ld.required_rise_s),
                              static_cast<double>(ld.required_fall_s));
    if (std::isfinite(r)) min_req = std::min(min_req, r);
  }
  if (!std::isfinite(min_req)) return -1;
  const double thresh = min_req + std::max(15e-12, 0.75 * static_cast<double>(input.ref_fo4_delay_s));
  std::vector<int> crit_idx, noncrit_idx;
  for (size_t i = 0; i < m; ++i) {
    const double r = std::min(static_cast<double>(input.loads[i].required_rise_s),
                              static_cast<double>(input.loads[i].required_fall_s));
    if (std::isfinite(r) && r <= thresh) crit_idx.push_back(static_cast<int>(i));
    else noncrit_idx.push_back(static_cast<int>(i));
  }
  if (crit_idx.empty() || noncrit_idx.empty()) return -1;

  auto buildSubset = [&](const std::vector<int>& idxs) -> int {
    std::vector<int> ids;
    ids.reserve(idxs.size());
    for (int li : idxs) {
      DpNode ln{DpNode::Kind::kLoad, -1, -1, input.loads[li].x, input.loads[li].y, 0.0, 0.0, li};
      out.push_back(ln);
      ids.push_back(static_cast<int>(out.size()) - 1);
    }
    while (ids.size() > 1) {
      size_t ba = 0, bb = 1;
      double bd = std::numeric_limits<double>::infinity();
      for (size_t i = 0; i < ids.size(); ++i) {
        for (size_t j = i + 1; j < ids.size(); ++j) {
          const auto& a = out[ids[i]];
          const auto& b = out[ids[j]];
          const double d = std::abs(static_cast<double>(a.x - b.x)) +
                           std::abs(static_cast<double>(a.y - b.y));
          if (d < bd) { bd = d; ba = i; bb = j; }
        }
      }
      const int na = ids[ba], nb = ids[bb];
      const int32_t mx = static_cast<int32_t>(std::clamp<int64_t>(
          input.root_x, std::min(out[na].x, out[nb].x), std::max(out[na].x, out[nb].x)));
      const int32_t my = static_cast<int32_t>(std::clamp<int64_t>(
          input.root_y, std::min(out[na].y, out[nb].y), std::max(out[na].y, out[nb].y)));
      const int wa = appendWireChain(na, mx, my, wire_res_per_dbu, wire_cap_per_dbu, max_step_dbu, false, out);
      const int wb = appendWireChain(nb, mx, my, wire_res_per_dbu, wire_cap_per_dbu, max_step_dbu, false, out);
      DpNode jn{DpNode::Kind::kJunction, wa, wb, mx, my, 0.0, 0.0, -1};
      out.push_back(jn);
      ids[ba] = static_cast<int>(out.size()) - 1;
      ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(bb));
    }
    return appendWireChain(ids[0], input.root_x, input.root_y, wire_res_per_dbu, wire_cap_per_dbu,
                           max_step_dbu, true, out);
  };
  const int c_root = buildSubset(crit_idx);
  const int nc_root = buildSubset(noncrit_idx);
  DpNode root_j{DpNode::Kind::kJunction, c_root, nc_root, input.root_x, input.root_y, 0.0, 0.0, -1};
  out.push_back(root_j);
  return static_cast<int>(out.size()) - 1;
}

int buildDpFromBufferedNet(const BufferedNetPtr& node,
                           const std::unordered_map<ieco::PinId, int>& pin_to_load,
                           double wire_res_per_dbu, double wire_cap_per_dbu,
                           int32_t max_step_dbu, std::vector<DpNode>& out) {
  if (!node) return -1;
  if (node->type == BufferedNetType::kLoad) {
    auto it = pin_to_load.find(node->load_pin);
    if (it == pin_to_load.end()) return -1;
    DpNode dn;
    dn.kind = DpNode::Kind::kLoad;
    dn.x = node->loc.x;
    dn.y = node->loc.y;
    dn.load_idx = it->second;
    out.push_back(dn);
    return static_cast<int>(out.size()) - 1;
  }
  if (node->type == BufferedNetType::kJunction) {
    int l = buildDpFromBufferedNet(node->left, pin_to_load, wire_res_per_dbu,
                                   wire_cap_per_dbu, max_step_dbu, out);
    int r = buildDpFromBufferedNet(node->right, pin_to_load, wire_res_per_dbu,
                                   wire_cap_per_dbu, max_step_dbu, out);
    if (l < 0) return r;
    if (r < 0) return l;
    DpNode dn;
    dn.kind = DpNode::Kind::kJunction;
    dn.left = l;
    dn.right = r;
    dn.x = node->loc.x;
    dn.y = node->loc.y;
    out.push_back(dn);
    return static_cast<int>(out.size()) - 1;
  }
  if (node->type == BufferedNetType::kWire || node->type == BufferedNetType::kBuffer) {
    int child = buildDpFromBufferedNet(node->left, pin_to_load, wire_res_per_dbu,
                                       wire_cap_per_dbu, max_step_dbu, out);
    if (child < 0) return -1;
    const int32_t cx = out[static_cast<size_t>(child)].x;
    const int32_t cy = out[static_cast<size_t>(child)].y;
    const int32_t px = node->loc.x;
    const int32_t py = node->loc.y;
    const double dist = std::abs(static_cast<double>(px - cx)) +
                        std::abs(static_cast<double>(py - cy));
    double seg_r = node->wire_res_ohm > 0.0 ? node->wire_res_ohm : dist * wire_res_per_dbu;
    double seg_c = node->wire_cap_f > 0.0 ? node->wire_cap_f : dist * wire_cap_per_dbu;
    int n_steps = 1;
    if (max_step_dbu > 0 && dist > static_cast<double>(max_step_dbu)) {
      n_steps = std::min(16, static_cast<int>(std::ceil(dist / max_step_dbu)));
    }
    int cur = child;
    for (int s = 1; s <= n_steps; ++s) {
      const double t = static_cast<double>(s) / static_cast<double>(n_steps);
      DpNode wn;
      wn.kind = DpNode::Kind::kWire;
      wn.left = cur;
      wn.x = static_cast<int32_t>(std::llround(cx + t * (px - cx)));
      wn.y = static_cast<int32_t>(std::llround(cy + t * (py - cy)));
      wn.wire_res = seg_r / static_cast<double>(n_steps);
      wn.wire_cap = seg_c / static_cast<double>(n_steps);
      out.push_back(wn);
      cur = static_cast<int>(out.size()) - 1;
    }
    return cur;
  }
  return -1;
}

int buildSimpleStarTree(const DualPolarityVgInput& input, double wire_res_per_dbu,
                        double wire_cap_per_dbu, int32_t max_step_dbu,
                        std::vector<DpNode>& out) {
  if (input.loads.empty()) return -1;
  // Sort loads by distance from root, connect greedily into a balanced binary tree.
  std::vector<int> node_ids;
  node_ids.reserve(input.loads.size());
  for (size_t i = 0; i < input.loads.size(); ++i) {
    DpNode ln;
    ln.kind = DpNode::Kind::kLoad;
    ln.x = input.loads[i].x;
    ln.y = input.loads[i].y;
    ln.load_idx = static_cast<int>(i);
    out.push_back(ln);
    node_ids.push_back(static_cast<int>(out.size()) - 1);
  }
  auto addWireChain = [&](int child, int32_t tx, int32_t ty) -> int {
    const int32_t cx = out[static_cast<size_t>(child)].x;
    const int32_t cy = out[static_cast<size_t>(child)].y;
    const double dist = std::abs(static_cast<double>(tx - cx)) +
                        std::abs(static_cast<double>(ty - cy));
    int n_steps = 1;
    if (max_step_dbu > 0 && dist > static_cast<double>(max_step_dbu)) {
      n_steps = std::min(12, static_cast<int>(std::ceil(dist / max_step_dbu)));
    }
    int cur = child;
    for (int s = 1; s <= n_steps; ++s) {
      const double t = static_cast<double>(s) / static_cast<double>(n_steps);
      DpNode wn;
      wn.kind = DpNode::Kind::kWire;
      wn.left = cur;
      wn.x = static_cast<int32_t>(std::llround(cx + t * (tx - cx)));
      wn.y = static_cast<int32_t>(std::llround(cy + t * (ty - cy)));
      wn.wire_res = (dist * wire_res_per_dbu) / static_cast<double>(n_steps);
      wn.wire_cap = (dist * wire_cap_per_dbu) / static_cast<double>(n_steps);
      out.push_back(wn);
      cur = static_cast<int>(out.size()) - 1;
    }
    return cur;
  };

  while (node_ids.size() > 1) {
    // Merge closest pair of subtrees (spatial clustering).
    size_t best_a = 0, best_b = 1;
    double best_d = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < node_ids.size(); ++i) {
      for (size_t j = i + 1; j < node_ids.size(); ++j) {
        const auto& a = out[static_cast<size_t>(node_ids[i])];
        const auto& b = out[static_cast<size_t>(node_ids[j])];
        const double d = std::abs(static_cast<double>(a.x - b.x)) +
                         std::abs(static_cast<double>(a.y - b.y));
        if (d < best_d) {
          best_d = d;
          best_a = i;
          best_b = j;
        }
      }
    }
    const int na = node_ids[best_a];
    const int nb = node_ids[best_b];
    // Steiner midpoint biased toward root.
    const int32_t mx = static_cast<int32_t>(
        std::clamp<int64_t>(input.root_x,
                            std::min(out[na].x, out[nb].x),
                            std::max(out[na].x, out[nb].x)));
    const int32_t my = static_cast<int32_t>(
        std::clamp<int64_t>(input.root_y,
                            std::min(out[na].y, out[nb].y),
                            std::max(out[na].y, out[nb].y)));
    const int wa = addWireChain(na, mx, my);
    const int wb = addWireChain(nb, mx, my);
    DpNode jn;
    jn.kind = DpNode::Kind::kJunction;
    jn.left = wa;
    jn.right = wb;
    jn.x = mx;
    jn.y = my;
    out.push_back(jn);
    const int jid = static_cast<int>(out.size()) - 1;
    node_ids[best_a] = jid;
    node_ids.erase(node_ids.begin() + static_cast<std::ptrdiff_t>(best_b));
  }
  return addWireChain(node_ids[0], input.root_x, input.root_y);
}

void reconstructPlan(int node_id, int choice_idx, const std::vector<DpNode>& nodes,
                     const std::vector<std::vector<DpChoice>>& frontiers,
                     const DualPolarityVgInput& input,
                     std::vector<ieco::BufferTreeNode>& plan_nodes,
                     std::vector<ieco::PinId>& direct_loads,
                     std::vector<size_t>& child_buf_indices) {
  const auto& n = nodes[static_cast<size_t>(node_id)];
  const auto& c = frontiers[static_cast<size_t>(node_id)][static_cast<size_t>(choice_idx)];
  if (n.kind == DpNode::Kind::kLoad) {
    direct_loads.push_back(input.loads[static_cast<size_t>(n.load_idx)].pin);
    return;
  }
  if (n.kind == DpNode::Kind::kJunction) {
    reconstructPlan(n.left, c.left_idx, nodes, frontiers, input, plan_nodes,
                    direct_loads, child_buf_indices);
    reconstructPlan(n.right, c.right_idx, nodes, frontiers, input, plan_nodes,
                    direct_loads, child_buf_indices);
    return;
  }
  // kWire
  if (c.repeater_idx >= 0) {
    std::vector<ieco::PinId> sub_loads;
    std::vector<size_t> sub_children;
    reconstructPlan(n.left, c.left_idx, nodes, frontiers, input, plan_nodes,
                    sub_loads, sub_children);
    if (!sub_loads.empty() || !sub_children.empty()) {
      ieco::BufferTreeNode bn;
      bn.master = input.repeaters[static_cast<size_t>(c.repeater_idx)].master;
      bn.location = {c.placed_x, c.placed_y};
      bn.loads = std::move(sub_loads);
      bn.children = std::move(sub_children);
      const size_t my_idx = plan_nodes.size();
      plan_nodes.push_back(std::move(bn));
      child_buf_indices.push_back(my_idx);
    }
  } else {
    reconstructPlan(n.left, c.left_idx, nodes, frontiers, input, plan_nodes,
                    direct_loads, child_buf_indices);
  }
}

void buildVgCudaNodes(const BufferedNetPtr& node, std::vector<VgCudaNode>& out_nodes,
                      std::vector<ieco::PointDbu>& out_locs,
                      std::vector<ieco::PinId>& out_pins, int& out_root) {
  if (!node) {
    out_root = -1;
    return;
  }
  if (node->type == BufferedNetType::kLoad) {
    VgCudaNode vn;
    vn.type = VgCudaNodeType::load;
    vn.cap = std::max(0.0, static_cast<double>(node->cap_f));
    vn.required = std::isfinite(node->required_s) ? static_cast<double>(node->required_s) : 0.0;
    out_root = static_cast<int>(out_nodes.size());
    out_nodes.push_back(vn);
    out_locs.push_back(node->loc);
    out_pins.push_back(node->load_pin);
    return;
  }
  if (node->type == BufferedNetType::kJunction) {
    int l = -1, r = -1;
    buildVgCudaNodes(node->left, out_nodes, out_locs, out_pins, l);
    buildVgCudaNodes(node->right, out_nodes, out_locs, out_pins, r);
    if (l < 0) {
      out_root = r;
      return;
    }
    if (r < 0) {
      out_root = l;
      return;
    }
    VgCudaNode vn;
    vn.type = VgCudaNodeType::junction;
    vn.left = l;
    vn.right = r;
    out_root = static_cast<int>(out_nodes.size());
    out_nodes.push_back(vn);
    out_locs.push_back(node->loc);
    out_pins.push_back(ieco::kInvalidId);
    return;
  }
  int child = -1;
  buildVgCudaNodes(node->left, out_nodes, out_locs, out_pins, child);
  if (child < 0) {
    out_root = -1;
    return;
  }
  VgCudaNode vn;
  vn.type = VgCudaNodeType::wire;
  vn.left = child;
  vn.cap = std::max(0.0, node->wire_cap_f);
  vn.resistance = std::max(0.0, node->wire_res_ohm);
  out_root = static_cast<int>(out_nodes.size());
  out_nodes.push_back(vn);
  out_locs.push_back(node->loc);
  out_pins.push_back(ieco::kInvalidId);
}

void decodeVgCudaTree(int node_id, int cand_idx, const std::vector<VgCudaNode>& nodes,
                      const std::vector<ieco::PointDbu>& locs,
                      const std::vector<ieco::PinId>& pins,
                      const std::vector<std::vector<VgCudaCandidate>>& frontiers,
                      const std::vector<ieco::MasterId>& buf_masters,
                      std::vector<ieco::BufferTreeNode>& plan_nodes,
                      std::vector<ieco::PinId>& direct_loads,
                      std::vector<size_t>& child_buf_indices) {
  const auto& n = nodes[static_cast<size_t>(node_id)];
  const auto& c = frontiers[static_cast<size_t>(node_id)][static_cast<size_t>(cand_idx)];
  if (n.type == VgCudaNodeType::load) {
    if (pins[static_cast<size_t>(node_id)] != ieco::kInvalidId) {
      direct_loads.push_back(pins[static_cast<size_t>(node_id)]);
    }
    return;
  }
  if (n.type == VgCudaNodeType::junction) {
    decodeVgCudaTree(n.left, c.left, nodes, locs, pins, frontiers, buf_masters,
                     plan_nodes, direct_loads, child_buf_indices);
    decodeVgCudaTree(n.right, c.right, nodes, locs, pins, frontiers, buf_masters,
                     plan_nodes, direct_loads, child_buf_indices);
    return;
  }
  if (c.buffer >= 0 && static_cast<size_t>(c.buffer) < buf_masters.size()) {
    std::vector<ieco::PinId> sub_loads;
    std::vector<size_t> sub_children;
    decodeVgCudaTree(n.left, c.left, nodes, locs, pins, frontiers, buf_masters,
                     plan_nodes, sub_loads, sub_children);
    if (!sub_loads.empty() || !sub_children.empty()) {
      ieco::BufferTreeNode bn;
      bn.master = buf_masters[static_cast<size_t>(c.buffer)];
      bn.location = locs[static_cast<size_t>(node_id)];
      bn.loads = std::move(sub_loads);
      bn.children = std::move(sub_children);
      const size_t my_idx = plan_nodes.size();
      plan_nodes.push_back(std::move(bn));
      child_buf_indices.push_back(my_idx);
    }
  } else {
    decodeVgCudaTree(n.left, c.left, nodes, locs, pins, frontiers, buf_masters,
                     plan_nodes, direct_loads, child_buf_indices);
  }
}

}  // namespace

std::vector<DualPolarityRepeater> buildDualPolarityRepeaters(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const CellCandidates& candidates, const analysis::TechDesignScale& scale,
    bool include_inverters, uint32_t max_repeaters) {
  std::vector<DualPolarityRepeater> out;
  const auto raw = candidates.repeaterCandidates(include_inverters);
  if (raw.empty()) return out;

  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const float slew = std::max(scale.slew_typ, 10e-12f);
  const float c_ref = std::max(scale.c_typ, 1e-15f);

  int max_buf_vt = -1;
  int max_inv_vt = -1;
  if (candidates.vtGroups().count > 1) {
    for (const auto& info : raw) {
      if (info.is_inverter) max_inv_vt = std::max(max_inv_vt, info.vt_rank);
      else max_buf_vt = std::max(max_buf_vt, info.vt_rank);
    }
  }

  std::vector<DualPolarityRepeater> bufs, invs;
  for (const auto& info : raw) {
    if (candidates.vtGroups().count > 1) {
      if (info.is_inverter && max_inv_vt >= 0 && info.vt_rank != max_inv_vt) continue;
      if (!info.is_inverter && max_buf_vt >= 0 && info.vt_rank != max_buf_vt) continue;
    }
    const auto terms = design.masterTermNames(info.master);
    std::string in_t, out_t;
    for (const auto& t : terms) {
      if (timing.masterPinCap(info.master, t) > 0.0f && in_t.empty()) {
        in_t = t;
      } else if (!timing.masterOutputFunction(info.master, t).empty() && out_t.empty()) {
        out_t = t;
      }
    }
    if (in_t.empty() && terms.size() >= 2) in_t = terms[0];
    if (out_t.empty() && terms.size() >= 2) out_t = terms.back();
    if (in_t.empty() || out_t.empty()) continue;

    DualPolarityRepeater rep;
    rep.master = info.master;
    rep.input_cap_f = std::max(info.input_cap_f, 1e-16f);
    rep.is_inverter = info.is_inverter;
    rep.area_um2 = info.area_dbu2 / (dbu * dbu);
    rep.max_cap_f = info.max_cap_f > 0.0f ? info.max_cap_f
                                          : std::numeric_limits<float>::infinity();

    const auto ar1 = timing.predictCellArc(info.master, in_t, out_t, c_ref, slew,
                                           ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto ar2 = timing.predictCellArc(info.master, in_t, out_t, 4.0f * c_ref, slew,
                                           ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto af1 = timing.predictCellArc(info.master, in_t, out_t, c_ref, slew,
                                           ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    const auto af2 = timing.predictCellArc(info.master, in_t, out_t, 4.0f * c_ref, slew,
                                           ieco::CornerMode::kLate, ieco::RiseFall::kFall);

    const float fallback_r = info.drive_res_ohm > 0.0f ? info.drive_res_ohm : 200.0f;
    if (ar1.valid && ar2.valid && ar2.delay_s >= ar1.delay_s) {
      rep.drive_res_rise_ohm = std::max(1.0f, (ar2.delay_s - ar1.delay_s) / (3.0f * c_ref));
      rep.intrinsic_rise_s = std::max(0.0f, ar1.delay_s - rep.drive_res_rise_ohm * c_ref);
    } else {
      rep.drive_res_rise_ohm = fallback_r;
      rep.intrinsic_rise_s = std::max(1e-12f, 0.35f * scale.d_fo4);
    }
    if (af1.valid && af2.valid && af2.delay_s >= af1.delay_s) {
      rep.drive_res_fall_ohm = std::max(1.0f, (af2.delay_s - af1.delay_s) / (3.0f * c_ref));
      rep.intrinsic_fall_s = std::max(0.0f, af1.delay_s - rep.drive_res_fall_ohm * c_ref);
    } else {
      rep.drive_res_fall_ohm = fallback_r;
      rep.intrinsic_fall_s = rep.intrinsic_rise_s;
    }

    if (rep.is_inverter) {
      invs.push_back(rep);
    } else {
      bufs.push_back(rep);
    }
  }

  // 4D Pareto pruning on (in_cap, max_cap, drive_res, intrinsic) matching
  // ecc-sizer-refactor setup_ops.cpp:5855-5908: filters fragile micro-buffers
  // and keeps fast 2-stage buffers alongside high-max_cap buffers!
  auto prunePareto4D = [&](std::vector<DualPolarityRepeater>& vec, uint32_t k) {
    if (vec.empty()) return;
    double max_b_cap = 0.0;
    for (const auto& r : vec) {
      if (std::isfinite(r.max_cap_f)) max_b_cap = std::max(max_b_cap, static_cast<double>(r.max_cap_f));
    }
    if (max_b_cap > 0.0 && scale.c_buf_typ > 0.0f) {
      const double min_setup_cap = std::min(6.0 * static_cast<double>(scale.c_buf_typ), 0.08 * max_b_cap);
      std::vector<DualPolarityRepeater> strong;
      for (const auto& r : vec) {
        if (!std::isfinite(r.max_cap_f) || static_cast<double>(r.max_cap_f) >= min_setup_cap) {
          strong.push_back(r);
        }
      }
      if (!strong.empty()) vec = std::move(strong);
    }
    std::sort(vec.begin(), vec.end(),
              [](const DualPolarityRepeater& a, const DualPolarityRepeater& b) {
                if (a.input_cap_f != b.input_cap_f) return a.input_cap_f < b.input_cap_f;
                return a.max_cap_f > b.max_cap_f;
              });
    std::vector<DualPolarityRepeater> pruned;
    pruned.reserve(vec.size());
    for (const auto& b : vec) {
      const float b_r = 0.5f * (b.drive_res_rise_ohm + b.drive_res_fall_ohm);
      const float b_i = 0.5f * (b.intrinsic_rise_s + b.intrinsic_fall_s);
      bool dominated = false;
      for (const auto& a : pruned) {
        const float a_r = 0.5f * (a.drive_res_rise_ohm + a.drive_res_fall_ohm);
        const float a_i = 0.5f * (a.intrinsic_rise_s + a.intrinsic_fall_s);
        if (a.max_cap_f >= b.max_cap_f * 0.98f && a_r <= b_r * 1.02f && a_i <= b_i * 1.02f) {
          dominated = true;
          break;
        }
      }
      if (!dominated) pruned.push_back(b);
    }
    if (pruned.size() > k) {
      std::vector<DualPolarityRepeater> sampled;
      sampled.reserve(k);
      for (uint32_t i = 0; i < k; ++i) {
        const size_t idx = (k == 1) ? 0
                                    : static_cast<size_t>(static_cast<double>(i) * (pruned.size() - 1) /
                                                          (k - 1));
        sampled.push_back(pruned[idx]);
      }
      pruned = std::move(sampled);
    }
    vec = std::move(pruned);
  };

  const uint32_t buf_k =
      include_inverters ? std::max<uint32_t>(1, (max_repeaters * 2) / 3) : max_repeaters;
  const uint32_t inv_k =
      include_inverters ? std::max<uint32_t>(1, max_repeaters - buf_k) : 0u;
  prunePareto4D(bufs, buf_k);
  if (include_inverters) prunePareto4D(invs, inv_k);
  for (auto& r : bufs) out.push_back(std::move(r));
  for (auto& r : invs) out.push_back(std::move(r));
  return out;
}

DualPolarityVgResult solveOnDpTree(const DualPolarityVgInput& input,
                                   const std::vector<DpNode>& nodes, int root_id,
                                   double stage_cost) {
  DualPolarityVgResult result;
  if (root_id < 0 || nodes.empty()) return result;

  const double c_ref = std::max(1e-16, static_cast<double>(input.ref_input_cap_f));
  std::vector<std::vector<DpChoice>> frontiers(nodes.size());
  for (size_t id = 0; id < nodes.size(); ++id) {
    const auto& n = nodes[id];
    auto& front = frontiers[id];
    if (n.kind == DpNode::Kind::kLoad) {
      const auto& ld = input.loads[static_cast<size_t>(n.load_idx)];
      DpChoice c;
      c.cap_f = std::max(0.0, static_cast<double>(ld.capacitance_f));
      c.serial_room = ld.serial_room;
      c.direct_load = true;
      c.req_rise_s = static_cast<double>(ld.required_rise_s);
      c.req_fall_s = static_cast<double>(ld.required_fall_s);
      const double bonus_r =
          (ld.buffered_slew_bonus_rise_s >= 0.0f && std::isfinite(ld.buffered_slew_bonus_rise_s))
              ? static_cast<double>(ld.buffered_slew_bonus_rise_s)
              : (std::isfinite(ld.buffered_slew_bonus_s)
                     ? std::max(0.0, static_cast<double>(ld.buffered_slew_bonus_s))
                     : 0.0);
      const double bonus_f =
          (ld.buffered_slew_bonus_fall_s >= 0.0f && std::isfinite(ld.buffered_slew_bonus_fall_s))
              ? static_cast<double>(ld.buffered_slew_bonus_fall_s)
              : (std::isfinite(ld.buffered_slew_bonus_s)
                     ? std::max(0.0, static_cast<double>(ld.buffered_slew_bonus_s))
                     : 0.0);
      c.req_buf_rise_s = c.req_rise_s + bonus_r;
      c.req_buf_fall_s = c.req_fall_s + bonus_f;
      c.buffers = 0;
      c.depth = 0;
      c.fanout = 1;
      c.area_um2 = 0.0;
      c.inverted = ld.inverted;
      c.buffered_below = false;
      c.just_buffered = false;
      front.push_back(c);
    } else if (n.kind == DpNode::Kind::kJunction) {
      const auto& lf = frontiers[static_cast<size_t>(n.left)];
      const auto& rf = frontiers[static_cast<size_t>(n.right)];
      front.reserve(lf.size() * rf.size());
      for (size_t li = 0; li < lf.size(); ++li) {
        for (size_t ri = 0; ri < rf.size(); ++ri) {
          if (lf[li].inverted != rf[ri].inverted) continue;  // Must agree on polarity!
          if (lf[li].buffers + rf[ri].buffers > input.max_buffers) continue;
          DpChoice c;
          c.cap_f = lf[li].cap_f + rf[ri].cap_f;
          c.req_rise_s = std::min(lf[li].req_rise_s, rf[ri].req_rise_s);
          c.req_fall_s = std::min(lf[li].req_fall_s, rf[ri].req_fall_s);
          c.req_buf_rise_s = std::min(lf[li].req_buf_rise_s, rf[ri].req_buf_rise_s);
          c.req_buf_fall_s = std::min(lf[li].req_buf_fall_s, rf[ri].req_buf_fall_s);
          c.buffers = lf[li].buffers + rf[ri].buffers;
          c.depth = std::max(lf[li].depth, rf[ri].depth);
          c.fanout = lf[li].fanout + rf[ri].fanout;
          c.area_um2 = lf[li].area_um2 + rf[ri].area_um2;
          c.direct_load = lf[li].direct_load || rf[ri].direct_load;
          c.serial_room = std::min(lf[li].serial_room, rf[ri].serial_room);
          c.inverted = lf[li].inverted;
          c.buffered_below = lf[li].buffered_below || rf[ri].buffered_below;
          c.just_buffered = false;
          c.left_idx = static_cast<int>(li);
          c.right_idx = static_cast<int>(ri);
          front.push_back(c);
        }
      }
    } else {  // kWire
      const auto& cf = frontiers[static_cast<size_t>(n.left)];
      front.reserve(cf.size() * (input.repeaters.size() + 1));

      // Check spatial feasibility for inserting a repeater at this wire point.
      int32_t legal_x = n.x;
      int32_t legal_y = n.y;
      bool can_place_here = true;
      if (input.resolve_buffer_site) {
        can_place_here = input.resolve_buffer_site(n.x, n.y, legal_x, legal_y);
      }
      const bool zero_wire = (n.wire_cap <= 1e-20 && n.wire_res <= 1e-9);

      for (size_t ci = 0; ci < cf.size(); ++ci) {
        const auto& child = cf[ci];
        const double wire_delay = n.wire_res * (child.cap_f + 0.5 * n.wire_cap);
        const double prop_cap = child.cap_f + n.wire_cap;
        const double prop_rr = child.req_rise_s - wire_delay;
        const double prop_rf = child.req_fall_s - wire_delay;
        const double prop_buf_rr = child.req_buf_rise_s - wire_delay;
        const double prop_buf_rf = child.req_buf_fall_s - wire_delay;

        // 1. Unbuffered wire propagation (always allowed, even through hotspots).
        {
          DpChoice u;
          u.cap_f = prop_cap;
          u.req_rise_s = prop_rr;
          u.req_fall_s = prop_rf;
          u.req_buf_rise_s = prop_buf_rr;
          u.req_buf_fall_s = prop_buf_rf;
          u.buffers = child.buffers;
          u.depth = child.depth;
          u.area_um2 = child.area_um2;
          u.direct_load = child.direct_load;
          u.serial_room = child.serial_room;
          u.fanout = child.fanout;
          u.inverted = child.inverted;
          u.buffered_below = child.buffered_below;
          u.just_buffered = zero_wire ? child.just_buffered : false;
          u.left_idx = static_cast<int>(ci);
          u.repeater_idx = -1;
          front.push_back(u);
        }

        // 2. Buffered/Inverted states (if legal & within budget).
        if (!can_place_here || child.serial_room == 0 || child.buffers + 1 > input.max_buffers ||
            child.depth + 1 > input.max_depth) {
          continue;
        }
        // Guard 1: prevent zero-wire back-to-back repeaters when DP physical guards are active.
        if (input.enable_dp_physical_guards && zero_wire && child.just_buffered) {
          continue;
        }
        for (size_t ri = 0; ri < input.repeaters.size(); ++ri) {
          const auto& rep = input.repeaters[ri];
          if (std::isfinite(rep.max_cap_f) &&
              prop_cap > static_cast<double>(rep.max_cap_f) * 0.96) {
            continue;
          }
          if (child.fanout > input.max_fanout) continue;
          const bool next_inv = rep.is_inverter ? !child.inverted : child.inverted;
          // Guard 2: block entering inverted polarity if no remaining depth to invert back!
          if (input.enable_dp_physical_guards && next_inv &&
              (child.depth + 1 >= input.max_depth || child.buffers + 1 >= input.max_buffers)) {
            continue;
          }
          // Guard 3: filter useless tiny-cap repeater insertions (unless restoring non-inverted polarity).
          if (input.enable_dp_physical_guards && !(child.inverted && !next_inv)) {
            const double cin = static_cast<double>(rep.input_cap_f);
            const double min_cap = (child.depth == 0)
                                       ? std::max(cin + 0.5 * c_ref, 1.15 * cin)
                                       : std::max(cin + 2.5 * c_ref, 1.80 * cin);
            if (prop_cap < min_cap) continue;
          }
          const double d_rise = rep.intrinsic_rise_s + rep.drive_res_rise_ohm * prop_cap + stage_cost;
          const double d_fall = rep.intrinsic_fall_s + rep.drive_res_fall_ohm * prop_cap + stage_cost;
          DpChoice b;
          b.cap_f = static_cast<double>(rep.input_cap_f);
          if (rep.is_inverter) {
            b.req_rise_s = prop_buf_rf - d_fall;
            b.req_fall_s = prop_buf_rr - d_rise;
            b.inverted = !child.inverted;
          } else {
            b.req_rise_s = prop_buf_rr - d_rise;
            b.req_fall_s = prop_buf_rf - d_fall;
            b.inverted = child.inverted;
          }
          b.req_buf_rise_s = b.req_rise_s;
          b.req_buf_fall_s = b.req_fall_s;
          b.buffers = child.buffers + 1;
          b.depth = child.depth + 1;
          b.serial_room = child.serial_room - 1;
          b.fanout = 1;
          b.area_um2 = child.area_um2 + rep.area_um2;
          b.buffered_below = true;
          b.just_buffered = true;
          b.left_idx = static_cast<int>(ci);
          b.repeater_idx = static_cast<int>(ri);
          b.placed_x = legal_x;
          b.placed_y = legal_y;
          front.push_back(b);
        }
      }
    }
    if (input.preserve_frontier || input.parallel_split) {
      pruneConstrained(front, input);
      continue;
    }
    // Preserve the wire-only choice so a junction can always buffer just one side
    // (critical for branch isolation both at max_buffers == 1 and under DP physical guards).
    if ((input.max_buffers == 1 || input.enable_dp_physical_guards) && front.size() > 1) {
      const auto wire = std::find_if(front.begin(), front.end(),
                                     [](const DpChoice& c) { return c.buffers == 0; });
      if (wire != front.end()) {
        const auto direct = *wire;
        front.erase(wire);
        pruneFrontier(front, input.max_frontier);
        front.insert(front.begin(), direct);
        continue;
      }
    }
    pruneFrontier(front, input.max_frontier);
  }

  // Joint evaluation across (driver_candidate, root_frontier_choice) for non-inverted polarity.
  std::vector<DualPolarityDriverCandidate> drivers = input.driver_candidates;
  if (drivers.empty()) {
    DualPolarityDriverCandidate cur;
    cur.master = ieco::kInvalidId;
    cur.intrinsic_rise_s = input.driver_intrinsic_s;
    cur.intrinsic_fall_s = input.driver_intrinsic_s;
    cur.drive_res_rise_ohm = input.driver_res_ohm;
    cur.drive_res_fall_ohm = input.driver_res_ohm;
    cur.max_cap_f = input.driver_max_cap_f;
    drivers.push_back(cur);
  }

  struct RootEval {
    int choice = -1;
    ieco::MasterId driver = ieco::kInvalidId;
    double slack = -std::numeric_limits<double>::infinity();
    double cap = 0.0;
    uint32_t bufs = 0;
    double total_area = 0.0;
    double drv_delay = std::numeric_limits<double>::infinity();
    bool is_inf = false;
  };
  std::vector<RootEval> evals;
  evals.reserve(drivers.size() * frontiers[static_cast<size_t>(root_id)].size());

  const auto& rf = frontiers[static_cast<size_t>(root_id)];
  double base_unbuf_slack = -std::numeric_limits<double>::infinity();
  double base_drv_delay = 0.0;

  for (size_t di = 0; di < drivers.size(); ++di) {
    const auto& drv = drivers[di];
    for (size_t ci = 0; ci < rf.size(); ++ci) {
      const auto& c = rf[ci];
      if (input.parallel_split && (c.buffers != 2 || c.depth != 1 || !c.direct_load)) continue;
      if (c.inverted) continue;  // Root must restore non-inverted polarity!
      if (std::isfinite(drv.max_cap_f) && c.cap_f > static_cast<double>(drv.max_cap_f) * 0.96) {
        continue;
      }
      const double dr = drv.intrinsic_rise_s + drv.drive_res_rise_ohm * c.cap_f +
                        drv.upstream_delay_penalty_s;
      const double df = drv.intrinsic_fall_s + drv.drive_res_fall_ohm * c.cap_f +
                        drv.upstream_delay_penalty_s;
      double slack = input.root_slack
                         ? input.root_slack(drv, c.cap_f, c.req_rise_s, c.req_fall_s)
                         : std::min(c.req_rise_s - dr, c.req_fall_s - df);
      if (input.root_slack && (std::isnan(slack) || slack == -std::numeric_limits<double>::infinity()))
        continue;
      if (input.direct_slew_bonus && std::isfinite(slack)) {
        const double dsb = input.direct_slew_bonus(drv, c.cap_f, c.direct_load);
        if (std::isfinite(dsb) && dsb > 0.0) slack += dsb;
      }
      if (di == 0 && c.buffers == 0 && std::isfinite(slack)) {
        base_unbuf_slack = std::max(base_unbuf_slack, slack);
        base_drv_delay = std::max(dr, df);
      }
      RootEval re;
      re.choice = static_cast<int>(ci);
      re.driver = drv.master;
      re.slack = slack;
      re.cap = c.cap_f;
      re.bufs = c.buffers;
      re.total_area = drv.area_um2 + c.area_um2;
      re.drv_delay = std::max(dr, df);
      re.is_inf = (std::isinf(slack) && slack > 0.0);
      evals.push_back(re);
    }
  }

  if (evals.empty()) return result;

  int best_idx = -1;
  for (size_t i = 0; i < evals.size(); ++i) {
    const auto& e = evals[i];
    bool take = false;
    if (best_idx < 0) {
      take = true;
    } else {
      const auto& b = evals[static_cast<size_t>(best_idx)];
      if (e.is_inf && b.is_inf) {
        if (e.bufs < b.bufs || (e.bufs == b.bufs && e.drv_delay + kEpsSlack < b.drv_delay)) {
          take = true;
        }
      } else if (e.is_inf != b.is_inf) {
        take = e.is_inf;
      } else if (e.slack > b.slack + kEpsSlack ||
                 (std::abs(e.slack - b.slack) <= kEpsSlack && e.bufs < b.bufs)) {
        take = true;
      }
    }
    if (take) best_idx = static_cast<int>(i);
  }

  // Area-aware 95% slack-relaxation selection (matching ecc-sizer setup_ops.cpp:7975-8008):
  // prevents picking oversized high-area buffers that fail downstream Bonn-ROI threshold.
  if (input.enable_area_aware_selection && best_idx >= 0 && !evals[best_idx].is_inf &&
      std::isfinite(evals[best_idx].slack)) {
    const double peak = evals[best_idx].slack;
    const double max_gain =
        std::isfinite(base_unbuf_slack) ? std::max(0.0, peak - base_unbuf_slack) : 0.0;
    const double d_ref = std::max(10e-12, static_cast<double>(input.ref_fo4_delay_s));
    const double relax = std::max(0.25e-12,
                                  std::min(0.05 * max_gain,
                                           0.025 * std::max(d_ref, base_drv_delay)));
    if (relax > 0.0 && max_gain > 0.5e-12) {
      int area_best = best_idx;
      for (size_t i = 0; i < evals.size(); ++i) {
        const auto& e = evals[i];
        if (e.is_inf || !std::isfinite(e.slack)) continue;
        if (e.slack + relax < peak) continue;
        const auto& ab = evals[static_cast<size_t>(area_best)];
        if (e.total_area + 1e-6 < ab.total_area ||
            (std::abs(e.total_area - ab.total_area) <= 1e-6 &&
             (e.bufs < ab.bufs || (e.bufs == ab.bufs && e.slack > ab.slack)))) {
          area_best = static_cast<int>(i);
        }
      }
      best_idx = area_best;
    }
  }

  const auto& win = evals[static_cast<size_t>(best_idx)];
  result.valid = true;
  result.root_slack_s = win.slack;
  result.root_cap_f = win.cap;
  result.repeater_count = win.bufs;
  result.chosen_driver_master = win.driver;
  result.plan.net = input.root_net;

  std::vector<ieco::PinId> direct_loads;
  std::vector<size_t> root_children;
  reconstructPlan(root_id, win.choice, nodes, frontiers, input, result.plan.nodes,
                  direct_loads, root_children);
  return result;
}

DualPolarityVgResult solveDualPolarityVg(const DualPolarityVgInput& input,
                                         const BufferedNetPtr& base_tree) {
  DualPolarityVgResult result;
  if (input.loads.empty() || input.repeaters.empty()) return result;

  const double dbu_per_m = std::max(1.0, static_cast<double>(input.dbu_per_micron)) * 1e6;
  const double wire_r_per_dbu = std::max(0.0, input.wire_res_per_m) / dbu_per_m;
  const double wire_c_per_dbu = std::max(0.0, input.wire_cap_per_m) / dbu_per_m;

  int32_t max_step = input.max_wire_step_dbu;
  if (max_step <= 0) {
    // Bakoglu L_opt = sqrt(2 * R_b * C_b / (r_w * c_w)), discretized to 0.18 * L_opt.
    const auto& r0 = input.repeaters[input.repeaters.size() / 2];
    const double rw = std::max(1e-12, input.wire_res_per_m);
    const double cw = std::max(1e-18, input.wire_cap_per_m);
    const double l_opt_m = std::sqrt(2.0 * std::max(10.0, static_cast<double>(r0.drive_res_rise_ohm)) *
                                     std::max(1e-16, static_cast<double>(r0.input_cap_f)) / (rw * cw));
    const double step_dbu = 0.18 * l_opt_m * dbu_per_m;
    max_step = static_cast<int32_t>(
        std::clamp(step_dbu, 5.0 * input.dbu_per_micron, 80.0 * input.dbu_per_micron));
  }

  const double stage_cost =
      input.stage_cost_s >= 0.0f
          ? static_cast<double>(input.stage_cost_s)
          : 0.042 * std::max(1e-12, static_cast<double>(input.ref_fo4_delay_s));

  std::unordered_map<ieco::PinId, int> pin_to_load;
  pin_to_load.reserve(input.loads.size() * 2);
  for (size_t i = 0; i < input.loads.size(); ++i) {
    pin_to_load[input.loads[i].pin] = static_cast<int>(i);
  }

  std::vector<DpNode> nodes;
  int root_id = -1;
  if (base_tree) {
    root_id = buildDpFromBufferedNet(base_tree, pin_to_load, wire_r_per_dbu, wire_c_per_dbu,
                                     max_step, nodes);
  }
  if (root_id < 0 || nodes.empty()) {
    nodes.clear();
    root_id = buildSimpleStarTree(input, wire_r_per_dbu, wire_c_per_dbu, max_step, nodes);
  }
  if (root_id < 0) return result;

  result = solveOnDpTree(input, nodes, root_id, stage_cost);

  // Multi-topology exploration (S2 Adaptive Prim-Dijkstra + S3 Crit/Non-Crit root split)
  // matching ecc-sizer van_ginneken.cpp:2164-2191 when enabled on medium nets (2..48 loads).
  if (input.enable_multi_topology && input.loads.size() >= 2 && input.loads.size() <= 48) {
    auto tryAlt = [&](int (*builder)(const DualPolarityVgInput&, double, double, int32_t,
                                     std::vector<DpNode>&)) {
      std::vector<DpNode> alt_nodes;
      const int alt_root = builder(input, wire_r_per_dbu, wire_c_per_dbu, max_step, alt_nodes);
      if (alt_root < 0) return;
      auto cand = solveOnDpTree(input, alt_nodes, alt_root, stage_cost);
      if (!cand.valid) return;
      if (!result.valid || cand.root_slack_s > result.root_slack_s + 0.5e-12 ||
          (std::abs(cand.root_slack_s - result.root_slack_s) <= 0.5e-12 &&
           cand.repeater_count < result.repeater_count)) {
        result = std::move(cand);
      }
    };
    tryAlt(&buildPrimDijkstraDpTree);
    tryAlt(&buildCritSplitDpTree);
  }
  return result;
}

namespace {

// A buffer on CON changes the delay and slew of CON -> SN, but the path
// through that arc never traverses the inserted buffer. Score that path at
// the root alongside the external sinks. Use live STA as the reference for
// both rise and fall and predict only changes with the Liberty tables.
DualPolarityVgInput::RootSlack coupledRootSlack(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    ieco::PinId driver, std::span<const ieco::PinId> siblings, float live_cap) {
  using RF = ieco::RiseFall;
  constexpr auto late = ieco::CornerMode::kLate;
  constexpr RF edges[] = {RF::kRise, RF::kFall};
  const auto inst = design.pinInst(driver);
  const auto mid = design.instMaster(inst);
  const std::string out(design.pinTermName(driver));
  if (!std::isfinite(live_cap) || live_cap <= 0.0f) return {};
  // Libraries may describe rise and fall with separate conditional arc
  // sets. The aggregate table API can omit such pairs. For a live graph
  // edge with unknown sense, bound both input transitions and query each
  // output transition individually. Never infer a missing delay table.
  const auto models = timing.masterNldmArcs(mid, late);
  auto possible = [&](std::string_view a, std::string_view b, RF from, RF to) {
    for (const auto& arc : models) {
      if (arc.in_term == a && arc.out_term == b)
        return arc.sense == 0 || (arc.sense > 0) == (from == to);
    }
    return true;
  };
  struct Sibling {
    std::string term;
    RF edge;
    float cap, delay, slack;
  };
  struct Path {
    std::string input;
    RF edge;
    float in_slew, arrival, slew;
    ieco::CellArcPrediction base;
    std::vector<Sibling> siblings;
  };
  std::vector<Path> paths;
  const auto fanin = timing.pinFaninArcs(driver, late);
  for (const auto edge : edges) {
    Path path{};
    path.edge = edge;
    path.arrival = timing.pinArrival(driver, late, edge);
    path.slew = timing.pinSlew(driver, late, edge);
    if (!std::isfinite(path.arrival) || !std::isfinite(path.slew) || path.slew <= 0) return {};
    double latest = -std::numeric_limits<double>::infinity();
    for (const auto& arc : fanin) {
      const auto pin = arc.from_pin;
      if (arc.is_wire || !arc.is_combinational || !design.isPinAlive(pin) ||
          design.pinInst(pin) != inst) continue;
      const auto term = design.pinTermName(pin);
      for (const auto from : edges) {
        if (!possible(term, out, from, edge)) continue;
        const float a = timing.pinArrival(pin, late, from);
        const float s = timing.pinSlew(pin, late, from);
        if (!std::isfinite(a) || !std::isfinite(s)) continue;
        const auto p = timing.predictCellArc(mid, term, out, live_cap, s, late, edge);
        if (!p.valid || a + p.delay_s <= latest) continue;
        latest = a + p.delay_s;
        path.input = term;
        path.in_slew = s;
        path.base = p;
      }
    }
    if (!path.base.valid) return {};
    for (const auto pin : siblings) {
      const auto net = design.pinNet(pin);
      if (net == ieco::kInvalidId || !design.isNetAlive(net)) continue;
      const auto term = design.pinTermName(pin);
      const float cap = timing.netTotalCap(net, late);
      if (!std::isfinite(cap) || cap < 0) continue;
      for (const auto to : edges) {
        if (!possible(out, term, edge, to)) continue;
        const float required = timing.pinRequired(pin, late, to);
        if (!std::isfinite(required)) continue;
        const auto p = timing.predictCellArc(mid, out, term, cap, path.slew, late, to);
        if (!p.valid) continue;
        path.siblings.push_back({std::string(term), to, cap, p.delay_s,
                                 required - path.arrival - p.delay_s});
      }
    }
    paths.push_back(std::move(path));
  }
  if (paths.front().siblings.empty() && paths.back().siblings.empty()) return {};
  return [paths = std::move(paths), &timing, mid, out](
             const DualPolarityDriverCandidate& drv, double cap, double rr, double rf) {
    const auto master = drv.master == ieco::kInvalidId ? mid : drv.master;
    double worst = std::numeric_limits<double>::infinity();
    for (const auto& path : paths) {
      const auto p = timing.predictCellArc(master, path.input, out, static_cast<float>(cap),
                                           path.in_slew, late, path.edge);
      if (!p.valid) return -std::numeric_limits<double>::infinity();
      const double delta = p.delay_s - path.base.delay_s + drv.upstream_delay_penalty_s;
      const float slew = std::max(0.0f, path.slew + p.slew_s - path.base.slew_s);
      worst = std::min(worst, (path.edge == RF::kRise ? rr : rf) - path.arrival - delta);
      for (const auto& sib : path.siblings) {
        const auto next = timing.predictCellArc(master, out, sib.term, sib.cap, slew, late, sib.edge);
        if (!next.valid) return -std::numeric_limits<double>::infinity();
        worst = std::min(worst, sib.slack - delta + (sib.delay - next.delay_s));
      }
    }
    return worst;
  };
}

}  // namespace

DualPolarityVgResult solveDualPolarityVgForNet(
    ieco::NetId net, const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    const ieco::RoutingView* routing,
    std::function<bool(int32_t, int32_t, int32_t&, int32_t&)> resolve_site,
    bool include_inverters, bool include_driver_candidates, bool use_gr_routes,
    bool single_buffer_only, std::span<const ieco::PinId> coupled_outputs,
    bool* scored_internal_arcs, uint32_t max_depth, const VgTreeConstraints& constraints) {
  if (scored_internal_arcs) *scored_internal_arcs = false;
  DualPolarityVgResult empty;
  if (!design.isNetAlive(net) || design.isClockNet(net) || timing.isClockNet(net) ||
      design.isDontTouchNet(net)) {
    return empty;
  }
  const ieco::PinId drv_pin = design.netDriverPin(net);
  if (drv_pin == ieco::kInvalidId || timing.isClockPin(drv_pin)) return empty;
  const ieco::InstId drv_inst = design.pinInst(drv_pin);
  const auto drv_loc = design.pinLocation(drv_pin);

  DualPolarityVgInput input;
  if (single_buffer_only) input.max_buffers = 1;
  input.max_depth = max_depth;
  input.preserve_frontier = constraints.preserve_frontier;
  input.parallel_split = constraints.parallel_split;
  input.enable_area_aware_selection = constraints.enable_area_aware_selection;
  input.enable_multi_topology = constraints.enable_multi_topology;
  input.enable_dp_physical_guards = constraints.enable_dp_physical_guards;
  if (constraints.parallel_split) {
    input.max_depth = 1;
    input.max_buffers = 2;
    include_inverters = false;
  }
  input.root_net = net;
  input.driver_inst = drv_inst;
  input.root_x = drv_loc.x;
  input.root_y = drv_loc.y;
  input.dbu_per_micron = std::max(1, design.dbuPerMicron());
  input.ref_fo4_delay_s = scale.d_fo4;
  input.ref_input_cap_f = scale.c_typ;
  input.wire_res_per_m = parasitics.effectiveSignalResOhmPerM();
  input.wire_cap_per_m = parasitics.effectiveSignalCapFPerM();
  input.resolve_buffer_site = std::move(resolve_site);
  input.repeaters = buildDualPolarityRepeaters(design, timing, candidates, scale,
                                               include_inverters, 12);
  if (input.repeaters.empty()) return empty;

  const float slew_ref = std::max(scale.slew_typ, 10e-12f);
  const float c_ref = std::max(scale.c_typ, 1e-15f);
  const float live_net_cap = timing.netTotalCap(net, ieco::CornerMode::kLate);

  if (drv_inst != ieco::kInvalidId && design.isInstAlive(drv_inst)) {
    const ieco::MasterId mid = design.instMaster(drv_inst);
    input.driver_res_ohm = std::max(1.0f, timing.masterDriveResistance(mid));
    const float mc = timing.masterMaxCap(mid);
    if (mc > 0.0f && std::isfinite(mc)) input.driver_max_cap_f = mc;

    if (!coupled_outputs.empty()) {
      input.root_slack = coupledRootSlack(design, timing, drv_pin, coupled_outputs, live_net_cap);
      if (scored_internal_arcs) *scored_internal_arcs = static_cast<bool>(input.root_slack);
    }

    // Characterize driver intrinsic delay & heavy-load secant resistance.
    // For sequential drivers (DFF CK->Q), use the clock input pin (previously skipped!)
    // so overloaded DFFs (e.g. DFFQX2/DFFRQX2 at 40-55fF) get exact CK->Q drive slope!
    const bool drv_is_seq = design.isInstSequential(drv_inst);
    std::string drv_out_t(design.pinTermName(drv_pin));
    std::string drv_in_t;
    float drv_in_slew = slew_ref;
    float worst_in_slk = std::numeric_limits<float>::infinity();
    float upstream_r_drv = 0.0f;
    for (ieco::PinId ip : design.instPins(drv_inst)) {
      if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
      const bool is_clk = timing.isClockPin(ip);
      if (drv_is_seq) {
        if (!is_clk) continue;
        drv_in_t = std::string(design.pinTermName(ip));
        const float cs = std::max(
            timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
            timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
        if (std::isfinite(cs) && cs > 0.0f) {
          drv_in_slew = std::clamp(cs, 0.4f * slew_ref, 2.5f * slew_ref);
        }
        break;
      }
      if (is_clk) continue;
      const float sl = timing.pinWorstSlack(ip, ieco::CornerMode::kLate);
      if (drv_in_t.empty() || (std::isfinite(sl) && sl < worst_in_slk)) {
        worst_in_slk = std::isfinite(sl) ? sl : worst_in_slk;
        drv_in_t = std::string(design.pinTermName(ip));
        const float islw = std::max(
            timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
            timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
        if (std::isfinite(islw) && islw > 0.0f) {
          drv_in_slew = std::clamp(islw, 0.5f * slew_ref, 3.0f * slew_ref);
        }
        const ieco::NetId in_n = design.pinNet(ip);
        if (in_n != ieco::kInvalidId && design.isNetAlive(in_n)) {
          const ieco::PinId up_drv = design.netDriverPin(in_n);
          if (up_drv != ieco::kInvalidId && !design.pinIsIoPort(up_drv)) {
            const ieco::InstId up_i = design.pinInst(up_drv);
            if (up_i != ieco::kInvalidId && design.isInstAlive(up_i)) {
              upstream_r_drv = std::max(1.0f, timing.masterDriveResistance(design.instMaster(up_i)));
            }
          }
        }
      }
    }
    const float c_hi_base =
        (std::isfinite(live_net_cap) && live_net_cap > 4.0f * c_ref)
            ? std::min(live_net_cap,
                       std::isfinite(input.driver_max_cap_f) ? input.driver_max_cap_f : live_net_cap)
            : (4.0f * c_ref);
    const float c_hi = std::max(4.0f * c_ref, c_hi_base);
    const float dc_span = std::max(1e-18f, c_hi - c_ref);

    auto characterizeDriver = [&](ieco::MasterId cm, DualPolarityDriverCandidate& dc) {
      const float fallback_r = std::max(1.0f, timing.masterDriveResistance(cm));
      dc.drive_res_rise_ohm = fallback_r;
      dc.drive_res_fall_ohm = fallback_r;
      dc.intrinsic_rise_s = std::max(1e-12f, 0.35f * scale.d_fo4);
      dc.intrinsic_fall_s = dc.intrinsic_rise_s;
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
    };
    DualPolarityDriverCandidate cur_dc;
    characterizeDriver(mid, cur_dc);
    input.driver_intrinsic_s = 0.5f * (cur_dc.intrinsic_rise_s + cur_dc.intrinsic_fall_s);
    input.driver_res_ohm = 0.5f * (cur_dc.drive_res_rise_ohm + cur_dc.drive_res_fall_ohm);
    const float cur_in_cap =
        !drv_in_t.empty() ? std::max(0.0f, timing.masterPinCap(mid, drv_in_t)) : 0.0f;

    if (include_driver_candidates && !design.isInstProtected(drv_inst)) {
      auto cands = constraints.include_downsize_drivers
                       ? candidates.stratifiedResizeCandidates(mid, /*allow_downsize=*/true,
                                                               /*zero_displacement_only=*/false, 6)
                       : candidates.upsizeCandidates(mid, false, 4);
      cands.insert(cands.begin(), mid);
      for (ieco::MasterId cm : cands) {
        DualPolarityDriverCandidate dc;
        dc.master = cm;
        characterizeDriver(cm, dc);
        if (cm != mid && upstream_r_drv > 0.0f && !drv_in_t.empty()) {
          const float cand_in_cap = std::max(0.0f, timing.masterPinCap(cm, drv_in_t));
          const float d_cin = cand_in_cap - cur_in_cap;
          if (d_cin >= 0.0f) {
            dc.upstream_delay_penalty_s = d_cin * upstream_r_drv;
          } else if (constraints.include_downsize_drivers) {
            // Conservatively credit 55% of upstream Cin reduction on driver downsize (matches Sizer).
            dc.upstream_delay_penalty_s = 0.55f * d_cin * upstream_r_drv;
          }
        }
        const float cmc = timing.masterMaxCap(cm);
        dc.max_cap_f = (cmc > 0.0f && std::isfinite(cmc))
                           ? cmc
                           : std::numeric_limits<float>::infinity();
        const auto sz = design.masterSize(cm);
        const double dbu = static_cast<double>(input.dbu_per_micron);
        dc.area_um2 = (static_cast<double>(sz.w) * static_cast<double>(sz.h)) / (dbu * dbu);
        input.driver_candidates.push_back(dc);
      }
    }
  } else {
    input.driver_res_ohm = 50.0f;
  }

  const float clean_rep_slew = 1.18f * slew_ref;
  const float max_slew_bonus = 3.5f * std::max(scale.d_fo4, 20e-12f);
  // Track the worst-slack combinational direct sink for root-side slew-recovery scoring
  // (`crit_direct_sink` from ecc-sizer setup_ops.cpp:6723-6737, 7890-7924).
  struct CritDirectSink {
    ieco::MasterId mid = ieco::kInvalidId;
    std::string in_t;
    std::string out_t;
    float out_c = 0.0f;
    float base_rx_slew = 0.0f;
    float worst_slack = std::numeric_limits<float>::infinity();
    bool valid = false;
  } crit_direct;

  for (ieco::PinId p : design.netPins(net)) {
    if (p == drv_pin || !design.isPinAlive(p)) continue;
    DualPolarityLoad ld;
    ld.pin = p;
    if (constraints.serial_room) ld.serial_room = constraints.serial_room(p);
    const auto pl = design.pinLocation(p);
    ld.x = pl.x;
    ld.y = pl.y;
    ld.capacitance_f = std::max(0.0f, timing.pinInputCap(p));
    const float rr = timing.pinRequired(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float rf = timing.pinRequired(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    // Preserve +inf on unconstrained POs/edges so they keep their physical load capacitance
    // and wire geometry without fabricating a fake 0.0s required time that crushes real paths!
    ld.required_rise_s = std::isfinite(rr) ? rr : std::numeric_limits<float>::infinity();
    ld.required_fall_s = std::isfinite(rf) ? rf : std::numeric_limits<float>::infinity();

    // 1-hop downstream NLDM slew-to-delay recovery bonus (`buf_bonus_r`/`buf_bonus_f` from Sizer):
    const float rx_slew_r = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float rx_slew_f = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    const float rx_slew = std::max(std::isfinite(rx_slew_r) ? rx_slew_r : 0.0f,
                                   std::isfinite(rx_slew_f) ? rx_slew_f : 0.0f);
    if (std::isfinite(rx_slew) && rx_slew > 1.35f * slew_ref && !design.pinIsIoPort(p)) {
      const ieco::InstId ld_inst = design.pinInst(p);
      if (ld_inst != ieco::kInvalidId && design.isInstAlive(ld_inst) &&
          !design.isInstSequential(ld_inst)) {
        const ieco::MasterId ld_mid = design.instMaster(ld_inst);
        const std::string_view ld_in_t = design.pinTermName(p);
        ieco::PinId worst_op = ieco::kInvalidId;
        float worst_os = std::numeric_limits<float>::infinity();
        for (ieco::PinId lop : design.instPins(ld_inst)) {
          if (!design.isPinAlive(lop) || design.pinDir(lop) != ieco::PinDir::kOutput) continue;
          const float sl = timing.pinWorstSlack(lop, ieco::CornerMode::kLate);
          if (worst_op == ieco::kInvalidId || (std::isfinite(sl) && sl < worst_os)) {
            worst_os = std::isfinite(sl) ? sl : worst_os;
            worst_op = lop;
          }
        }
        if (worst_op != ieco::kInvalidId) {
          const ieco::NetId out_n = design.pinNet(worst_op);
          const float out_c =
              (out_n != ieco::kInvalidId && design.isNetAlive(out_n))
                  ? std::max(0.0f, timing.netTotalCap(out_n, ieco::CornerMode::kLate))
                  : c_ref;
          const std::string_view ld_out_t = design.pinTermName(worst_op);
          float bonus_r = 0.0f;
          float bonus_f = 0.0f;
          const float sr_in = (std::isfinite(rx_slew_r) && rx_slew_r > 0.0f) ? rx_slew_r : rx_slew;
          const float sf_in = (std::isfinite(rx_slew_f) && rx_slew_f > 0.0f) ? rx_slew_f : rx_slew;
          for (ieco::RiseFall out_rf : {ieco::RiseFall::kRise, ieco::RiseFall::kFall}) {
            const auto ar_o = timing.predictCellArc(ld_mid, ld_in_t, ld_out_t, out_c, sr_in,
                                                    ieco::CornerMode::kLate, out_rf);
            const auto ar_c = timing.predictCellArc(ld_mid, ld_in_t, ld_out_t, out_c, clean_rep_slew,
                                                    ieco::CornerMode::kLate, out_rf);
            if (ar_o.valid && ar_c.valid && ar_o.delay_s > ar_c.delay_s) {
              bonus_r = std::max(bonus_r, ar_o.delay_s - ar_c.delay_s);
            }
            const auto af_o = timing.predictCellArc(ld_mid, ld_in_t, ld_out_t, out_c, sf_in,
                                                    ieco::CornerMode::kLate, out_rf);
            const auto af_c = timing.predictCellArc(ld_mid, ld_in_t, ld_out_t, out_c, clean_rep_slew,
                                                    ieco::CornerMode::kLate, out_rf);
            if (af_o.valid && af_c.valid && af_o.delay_s > af_c.delay_s) {
              bonus_f = std::max(bonus_f, af_o.delay_s - af_c.delay_s);
            }
          }
          if (bonus_r > 0.0f || bonus_f > 0.0f) {
            ld.buffered_slew_bonus_rise_s = std::clamp(0.85f * bonus_r, 0.0f, max_slew_bonus);
            ld.buffered_slew_bonus_fall_s = std::clamp(0.85f * bonus_f, 0.0f, max_slew_bonus);
            ld.buffered_slew_bonus_s =
                std::max(ld.buffered_slew_bonus_rise_s, ld.buffered_slew_bonus_fall_s);
          }
          const float p_slk = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
          if (std::isfinite(p_slk) && p_slk < crit_direct.worst_slack) {
            crit_direct = {ld_mid, std::string(ld_in_t), std::string(ld_out_t), out_c, rx_slew,
                           p_slk, true};
          }
        }
      }
    }
    input.loads.push_back(ld);
  }
  if (input.loads.empty()) return empty;

  // Wire root-side direct critical-sink slew recovery when off-path loads are isolated
  // and root cap drops significantly below live_net_cap (models Sizer's crit_direct_sink).
  if (crit_direct.valid && std::isfinite(live_net_cap) && live_net_cap > 2.0f * c_ref) {
    const float base_slew = crit_direct.base_rx_slew;
    input.direct_slew_bonus = [crit_direct, live_net_cap, base_slew, slew_ref, max_slew_bonus,
                               &timing](const DualPolarityDriverCandidate& drv, double cap_f,
                                        bool has_direct_load) -> double {
      if (!has_direct_load || cap_f >= static_cast<double>(live_net_cap) * 0.90) return 0.0;
      const double ratio = std::clamp(cap_f / static_cast<double>(live_net_cap), 0.15, 0.90);
      const float est_slew = std::max(0.85f * slew_ref,
                                      static_cast<float>(base_slew * (0.25 + 0.75 * ratio)));
      if (est_slew >= base_slew * 0.96f) return 0.0;
      float gain = 0.0f;
      for (ieco::RiseFall rf : {ieco::RiseFall::kRise, ieco::RiseFall::kFall}) {
        const auto a_old = timing.predictCellArc(crit_direct.mid, crit_direct.in_t,
                                                 crit_direct.out_t, crit_direct.out_c, base_slew,
                                                 ieco::CornerMode::kLate, rf);
        const auto a_new = timing.predictCellArc(crit_direct.mid, crit_direct.in_t,
                                                 crit_direct.out_t, crit_direct.out_c, est_slew,
                                                 ieco::CornerMode::kLate, rf);
        if (a_old.valid && a_new.valid && a_old.delay_s > a_new.delay_s) {
          gain = std::max(gain, a_old.delay_s - a_new.delay_s);
        }
      }
      (void)drv;
      return std::clamp(static_cast<double>(0.75f * gain), 0.0, static_cast<double>(max_slew_bonus));
    };
  }

  const auto bnet = buildBufferedNetTree(net, design, timing, parasitics, routing, use_gr_routes);
  return solveDualPolarityVg(input, bnet);
}

VgForestSolutions solveVgForest(
    std::span<const ieco::NetId> nets, const ieco::DesignView& design,
    const ieco::TimingView& timing, const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    const ieco::RoutingView* routing, const VgForestOptions& opts) {
  VgForestSolutions out;
  const auto reps = buildDualPolarityRepeaters(design, timing, candidates, scale,
                                               /*include_inverters=*/false,
                                               opts.max_repeaters_in_lib);
  if (reps.empty() || nets.empty()) return out;

  std::vector<VgCudaBuffer> vg_bufs;
  std::vector<ieco::MasterId> buf_masters;
  vg_bufs.reserve(reps.size());
  buf_masters.reserve(reps.size());
  for (const auto& r : reps) {
    if (r.is_inverter) continue;
    vg_bufs.push_back({r.input_cap_f, 0.5 * (r.intrinsic_rise_s + r.intrinsic_fall_s),
                       0.5 * (r.drive_res_rise_ohm + r.drive_res_fall_ohm)});
    buf_masters.push_back(r.master);
  }
  if (vg_bufs.empty()) return out;

  std::vector<VgCudaNode> all_nodes;
  std::vector<ieco::PointDbu> all_locs;
  std::vector<ieco::PinId> all_pins;
  std::vector<int> roots;
  std::vector<double> drv_res;
  std::vector<ieco::NetId> valid_nets;

  for (ieco::NetId net : nets) {
    if (!design.isNetAlive(net) || design.isClockNet(net) || design.isDontTouchNet(net)) continue;
    const ieco::PinId dp = design.netDriverPin(net);
    if (dp == ieco::kInvalidId) continue;
    const auto bnet = buildBufferedNetTree(net, design, timing, parasitics, routing,
                                           opts.use_gr_routes);
    if (!bnet) continue;
    int r = -1;
    buildVgCudaNodes(bnet, all_nodes, all_locs, all_pins, r);
    if (r < 0) continue;
    const ieco::InstId di = design.pinInst(dp);
    const double r_drv = (di != ieco::kInvalidId && design.isInstAlive(di))
                             ? std::max(1.0, static_cast<double>(
                                                 timing.masterDriveResistance(design.instMaster(di))))
                             : 50.0;
    roots.push_back(r);
    drv_res.push_back(r_drv);
    valid_nets.push_back(net);
  }
  out.nets_collected = static_cast<uint32_t>(valid_nets.size());
  if (valid_nets.empty()) return out;

  VgCudaForestResult solved;
  bool used_cuda = false;
  if (opts.prefer_cuda && vgCudaAvailable()) {
    try {
      solved = vgCudaSolve(all_nodes, vg_bufs, roots, drv_res, opts.max_cuda_memory_bytes);
      out.backend_used = "cuda";
      used_cuda = true;
    } catch (const std::exception& e) {
      out.cuda_fallback = e.what();
    }
  }
  if (!used_cuda) {
    solved = vgCpuSolve(all_nodes, vg_bufs, roots, drv_res);
    out.backend_used = "cpu";
  }

  for (size_t i = 0; i < valid_nets.size(); ++i) {
    const int sel = solved.selected[i];
    if (sel < 0) continue;
    ieco::BufferTreePlan plan;
    plan.net = valid_nets[i];
    std::vector<ieco::PinId> direct_loads;
    std::vector<size_t> children;
    decodeVgCudaTree(roots[i], sel, all_nodes, all_locs, all_pins, solved.frontiers,
                     buf_masters, plan.nodes, direct_loads, children);
    if (!plan.nodes.empty()) {
      out.plans.push_back(std::move(plan));
    }
  }
  return out;
}

}  // namespace ecc_placeopt::opt
