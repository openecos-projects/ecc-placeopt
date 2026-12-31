// SPDX-License-Identifier: MIT
#include "ecc_placeopt/analysis/critical_cone_graph.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <tuple>
#include <unordered_set>

namespace ecc_placeopt::analysis {

namespace {

constexpr float kPosInf = std::numeric_limits<float>::infinity();
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// Track both bounds because two paths to the same pin can trade a lower
// absolute score for a higher accumulated loss. Neither path dominates then.
struct SlackFloodLabel {
  double score;
  double spent;
  ieco::PinId pin;
  bool operator>(const SlackFloodLabel& rhs) const {
    return std::tie(score, spent, pin) > std::tie(rhs.score, rhs.spent, rhs.pin);
  }
};

uint64_t arcKey(ieco::PinId from, ieco::PinId to) {
  return (static_cast<uint64_t>(from) << 32) | to;
}

// Shift each endpoint by its own cutoff, keeping only the search key
// relative. This gives all labels a common upper bound of zero, including
// reconvergent paths from groups with different WNS and target clipping.
double seedScore(float slack, float reference, float target_slack_s,
                 const CriticalConeOptions& opts) {
  return static_cast<double>(slack) -
         std::min<double>(target_slack_s, static_cast<double>(reference) + opts.band_width_s);
}

template <class VisitFanins>
bool collectSlackBudgetPins(const std::vector<std::pair<ieco::PinId, double>>& seeds,
                            double budget, uint32_t max_pins, VisitFanins&& visit_fanins,
                            std::vector<ieco::PinId>& admitted,
                            std::unordered_set<uint64_t>* allowed_arcs) {
  std::priority_queue<SlackFloodLabel, std::vector<SlackFloodLabel>, std::greater<>> queue;
  using Cost = std::pair<double, double>;
  std::unordered_map<ieco::PinId, std::vector<Cost>> labels;
  std::unordered_set<ieco::PinId> selected;
  constexpr double tolerance = 1e-16;

  auto push = [&](ieco::PinId pin, double score, double spent) {
    auto& costs = labels[pin];
    const auto dominates = [](const Cost& a, const Cost& b) {
      return a.first <= b.first && a.second <= b.second;
    };
    const Cost next{score, spent};
    if (std::any_of(costs.begin(), costs.end(), [&](const auto& c) { return dominates(c, next); }))
      return;
    std::erase_if(costs, [&](const auto& c) { return dominates(next, c); });
    costs.push_back(next);
    queue.push({score, spent, pin});
  };
  for (const auto& [ep, slack] : seeds)
    if (slack <= tolerance) push(ep, slack, 0.0);
  bool truncated = false;
  while (!queue.empty()) {
    const auto cur = queue.top();
    queue.pop();
    const auto& costs = labels.at(cur.pin);
    if (std::find(costs.begin(), costs.end(), Cost{cur.score, cur.spent}) == costs.end()) continue;
    if (!selected.contains(cur.pin)) {
      if (selected.size() >= max_pins) {
        truncated = true;
        continue;
      }
      selected.insert(cur.pin);
      admitted.push_back(cur.pin);
    }
    visit_fanins(cur.pin, [&](ieco::PinId from, double loss) {
      const double score = cur.score + loss;
      const double spent = cur.spent + loss;
      if (score <= tolerance && spent <= budget + tolerance) {
        if (selected.size() >= max_pins && !selected.contains(from)) {
          truncated = true;
        } else {
          // Admitting both pins through different paths does not make
          // an over-budget arc eligible for flow propagation.
          if (allowed_arcs) allowed_arcs->insert(arcKey(from, cur.pin));
          push(from, score, spent);
        }
      }
    });
  }
  return truncated;
}

}  // namespace

// ============================================================================
// VirtualSlackGraph
// ============================================================================

VirtualSlackGraph::VirtualSlackGraph(const CriticalConeGraph& cone) : cone_(&cone) {
  const size_t n = cone.nodes().size();
  arrival_delta_.resize(n, 0.0f);
  required_delta_.resize(n, 0.0f);
  node_delta_.assign(n, 0.0f);
  at_in_q_.assign(n, 0u);
  rt_in_q_.assign(n, 0u);
  const size_t n_lv = static_cast<size_t>(std::max<int32_t>(0, cone.maxTopoLevel())) + 1u;
  at_buckets_.resize(n_lv);
  rt_buckets_.resize(n_lv);
}

float VirtualSlackGraph::estimatedSlack(uint32_t pin_idx) const {
  if (!cone_ || pin_idx >= arrival_delta_.size()) return kPosInf;
  return cone_->nodes()[pin_idx].slack_s + required_delta_[pin_idx] - arrival_delta_[pin_idx];
}

float VirtualSlackGraph::pinEstimatedSlack(ieco::PinId pin, float fallback_slack) const {
  if (!cone_) return fallback_slack;
  const uint32_t idx = cone_->pinIndex(pin);
  return (idx != CriticalConeGraph::kInvalidIdx) ? estimatedSlack(idx) : fallback_slack;
}

float VirtualSlackGraph::instEstimatedSlack(ieco::InstId inst, float fallback_slack) const {
  if (!cone_) return fallback_slack;
  const auto* info = cone_->instInfo(inst);
  if (!info || info->out_pin_indices.empty()) return fallback_slack;
  float worst = kPosInf;
  for (uint32_t idx : info->out_pin_indices) {
    worst = std::min(worst, estimatedSlack(idx));
  }
  return std::isfinite(worst) ? worst : fallback_slack;
}

void VirtualSlackGraph::applyPinDelayDelta(uint32_t pin_idx, float delta_s) {
  if (!cone_ || pin_idx >= arrival_delta_.size() || !std::isfinite(delta_s) || std::abs(delta_s) < 1e-16f) {
    return;
  }
  const auto& nodes = cone_->nodes();
  const auto& edges = cone_->edges();
  const auto& fwd = cone_->fwdEdges();
  const auto& rev = cone_->revEdges();
  const int32_t max_lv = cone_->maxTopoLevel();

  node_delta_[pin_idx] += delta_s;

  auto pushAt = [&](uint32_t u) {
    if (!at_in_q_[u]) {
      at_in_q_[u] = 1u;
      at_buckets_[static_cast<size_t>(nodes[u].topo_level)].push_back(u);
    }
  };
  auto pushRt = [&](uint32_t u) {
    if (!rt_in_q_[u]) {
      rt_in_q_[u] = 1u;
      rt_buckets_[static_cast<size_t>(nodes[u].topo_level)].push_back(u);
    }
  };

  pushAt(pin_idx);
  for (uint32_t eid : rev[pin_idx]) {
    pushRt(edges[eid].from_idx);
  }
  pushRt(pin_idx);

  // Forward arrival propagation in ascending topological order.
  for (int32_t lv = nodes[pin_idx].topo_level; lv <= max_lv; ++lv) {
    auto& bucket = at_buckets_[static_cast<size_t>(lv)];
    if (bucket.empty()) continue;
    for (uint32_t v : bucket) {
      at_in_q_[v] = 0u;
      // External inputs keep their STA arrival. Only an incoming edge
      // tight at baseline can propagate a speedup through this vertex.
      float new_a = std::isfinite(nodes[v].a_side_s) ? 0.0f : kNegInf;
      for (uint32_t eid : rev[v]) {
        const auto& e = edges[eid];
        new_a = std::max(new_a, arrival_delta_[e.from_idx] - e.arrival_margin_s);
      }
      new_a += node_delta_[v];
      if (std::isfinite(new_a) && std::abs(new_a - arrival_delta_[v]) > 1e-15f) {
        arrival_delta_[v] = new_a;
        for (uint32_t eid : fwd[v]) {
          pushAt(edges[eid].to_idx);
        }
      }
    }
    bucket.clear();
  }

  // Backward required propagation in descending topological order.
  for (int32_t lv = nodes[pin_idx].topo_level; lv >= 0; --lv) {
    auto& bucket = rt_buckets_[static_cast<size_t>(lv)];
    if (bucket.empty()) continue;
    for (uint32_t u : bucket) {
      rt_in_q_[u] = 0u;
      float new_r = std::isfinite(nodes[u].r_side_s) ? 0.0f : kPosInf;
      for (uint32_t eid : fwd[u]) {
        const auto& e = edges[eid];
        new_r = std::min(new_r, required_delta_[e.to_idx] + e.required_margin_s - node_delta_[e.to_idx]);
      }
      if (std::isfinite(new_r) && std::abs(new_r - required_delta_[u]) > 1e-15f) {
        required_delta_[u] = new_r;
        for (uint32_t eid : rev[u]) {
          pushRt(edges[eid].from_idx);
        }
      }
    }
    bucket.clear();
  }
}

void VirtualSlackGraph::applyInstDelayDelta(ieco::InstId inst, float delta_s) {
  if (!cone_) return;
  const auto* info = cone_->instInfo(inst);
  if (!info) return;
  for (uint32_t idx : info->out_pin_indices) {
    applyPinDelayDelta(idx, delta_s);
  }
}

// ============================================================================
// CriticalConeGraph
// ============================================================================

CriticalConeGraph CriticalConeGraph::build(const ieco::DesignView& design,
                                           const ieco::TimingView& timing,
                                           const TechDesignScale& scale,
                                           const CriticalConeOptions& opts) {
  CriticalConeGraph g;
  g.target_slack_s_ = opts.target_slack_s;
  if (!design.isAttached() || !timing.isAttached()) return g;

  timing.ensureRequiredsReady();

  std::vector<ieco::PinId> all_eps = timing.allEndpointPins();
  // Fallback: if backend returned no endpoints directly, gather endpoints from findPathEnds.
  if (all_eps.empty() && opts.fallback_max_paths > 0) {
    std::unordered_set<ieco::PinId> ep_set;
    for (const auto& pe : timing.findPathEnds(ieco::CornerMode::kLate, opts.fallback_max_paths)) {
      if (pe.endpoint_pin != ieco::kInvalidId && design.isPinAlive(pe.endpoint_pin) &&
          ep_set.insert(pe.endpoint_pin).second) {
        all_eps.push_back(pe.endpoint_pin);
      }
    }
  }
  if (all_eps.empty()) return g;

  // Step 1: Collect active endpoints (s < target_slack_s) and per-(domain, path_group) WNS.
  auto classifyEndpointGroup = [&](ieco::PinId ep) -> EndpointGroup {
    if (design.pinIsIoPort(ep)) return EndpointGroup::kReg2Out;
    const ieco::InstId ep_inst = design.pinInst(ep);
    if (ep_inst != ieco::kInvalidId && design.isInstAlive(ep_inst) &&
        timing.isMasterClockGating(design.instMaster(ep_inst))) {
      return EndpointGroup::kReg2Icg;
    }
    return EndpointGroup::kReg2Reg;
  };
  auto domGroupKey = [](uint32_t dom, EndpointGroup grp) -> uint64_t {
    return (static_cast<uint64_t>(dom) << 2) | static_cast<uint64_t>(grp);
  };

  struct SeedEp {
    ieco::PinId pin = ieco::kInvalidId;
    uint32_t dom = 0;
    EndpointGroup grp = EndpointGroup::kReg2Reg;
    float slack = 0.0f;
  };
  const bool has_r2r_target = std::isfinite(opts.reg2reg_target_slack_s);
  const float r2r_target_s =
      has_r2r_target ? std::max(opts.target_slack_s, opts.reg2reg_target_slack_s)
                     : opts.target_slack_s;
  auto groupTargetFor = [&](EndpointGroup grp) -> float {
    return (grp == EndpointGroup::kReg2Reg) ? r2r_target_s : opts.target_slack_s;
  };
  std::vector<SeedEp> seeds;
  seeds.reserve(all_eps.size());
  for (ieco::PinId ep : all_eps) {
    if (ep == ieco::kInvalidId || !design.isPinAlive(ep) ||
        timing.isClockPin(ep, ieco::CornerMode::kLate)) {
      continue;
    }
    const float slk = timing.endpointWorstSlack(ep, ieco::CornerMode::kLate);
    if (!std::isfinite(slk)) continue;
    const EndpointGroup grp = classifyEndpointGroup(ep);
    // Always record raw unclamped per-group WNS BEFORE target filtering so callers see
    // positive reg2reg WNS even when reg2icg/reg2out is negative and target_slack_s == 0.
    if (grp == EndpointGroup::kReg2Reg) {
      g.raw_reg2reg_wns_s_ = std::min(g.raw_reg2reg_wns_s_, slk);
    } else if (grp == EndpointGroup::kReg2Icg) {
      g.raw_reg2icg_wns_s_ = std::min(g.raw_reg2icg_wns_s_, slk);
    } else {
      g.raw_reg2out_wns_s_ = std::min(g.raw_reg2out_wns_s_, slk);
    }
    if (slk >= groupTargetFor(grp)) continue;
    const uint32_t dom = timing.pinClockDomainId(ep, ieco::CornerMode::kLate);
    seeds.push_back({ep, dom, grp, slk});
    g.active_wns_s_ = std::min(g.active_wns_s_, slk);
    auto [dit, dins] = g.domain_wns_s_.emplace(dom, slk);
    if (!dins) dit->second = std::min(dit->second, slk);
    const uint64_t dgk = domGroupKey(dom, grp);
    auto [dgit, dgins] = g.domain_group_wns_s_.emplace(dgk, slk);
    if (!dgins) dgit->second = std::min(dgit->second, slk);
    if (grp == EndpointGroup::kReg2Reg) {
      g.reg2reg_wns_s_ = std::min(g.reg2reg_wns_s_, slk);
      if (slk < 0.0f) g.has_neg_reg2reg_ = true;
    }
    if (slk < 0.0f) {
      g.has_neg_violations_ = true;
      g.neg_wns_s_ = std::min(g.neg_wns_s_, slk);
      g.neg_tns_s_ += static_cast<double>(slk);
    }
  }
  if (seeds.empty()) return g;

  std::sort(seeds.begin(), seeds.end(), [](const SeedEp& a, const SeedEp& b) {
    if (a.slack != b.slack) return a.slack < b.slack;
    return a.pin < b.pin;
  });

  auto bandCutoffFor = [&](uint32_t dom) -> float {
    float base_wns = g.active_wns_s_;
    auto it = g.domain_wns_s_.find(dom);
    if (it != g.domain_wns_s_.end()) base_wns = it->second;
    const float max_target = std::max(opts.target_slack_s, r2r_target_s);
    if (!std::isfinite(opts.band_width_s)) return max_target;
    // Ensure finite band_width never clips reg2reg when reg2icg/reg2out is worse in `dom`.
    float r2r_base = base_wns;
    auto r2r_it = g.domain_group_wns_s_.find(domGroupKey(dom, EndpointGroup::kReg2Reg));
    if (r2r_it != g.domain_group_wns_s_.end()) r2r_base = std::max(r2r_base, r2r_it->second);
    return std::min(max_target, r2r_base + opts.band_width_s);
  };

  auto readPinArrReq = [&](ieco::PinId pin, float slk, float& out_arr, float& out_req) {
    // An arrival maximum and a required minimum can come from different
    // launch clocks or exceptions, even for the same transition.
    const auto path = timing.pinWorstPathTiming(pin, ieco::CornerMode::kLate);
    if (std::isfinite(path.slack_s) && std::isfinite(path.arrival_s) &&
        std::isfinite(path.required_s)) {
      out_arr = path.arrival_s;
      out_req = path.required_s;
    } else {
      out_arr = 0.0f;
      out_req = slk;
    }
  };

  auto getOrAddNode = [&](ieco::PinId pin, float slk, uint32_t dom, bool is_ep,
                          EndpointGroup ep_grp = EndpointGroup::kReg2Reg,
                          float ep_slk = 0.0f) -> uint32_t {
    auto [it, ins] = g.pin_to_idx_.emplace(pin, static_cast<uint32_t>(g.nodes_.size()));
    if (!ins) {
      if (is_ep) {
        auto& nd = g.nodes_[it->second];
        nd.is_endpoint = true;
        nd.ep_group = ep_grp;
        nd.ep_group_mask |= static_cast<uint8_t>(1u << static_cast<uint8_t>(ep_grp));
        nd.ep_slack_s = ep_slk;
        nd.is_neg_endpoint = ep_slk < 0.0f;
      }
      return it->second;
    }
    ConePinNode nd;
    nd.pin = pin;
    nd.inst = design.pinIsIoPort(pin) ? ieco::kInvalidId : design.pinInst(pin);
    nd.clock_domain = dom;
    nd.slack_s = slk;
    nd.ep_slack_s = ep_slk;
    readPinArrReq(pin, slk, nd.arr_s, nd.req_s);
    nd.is_endpoint = is_ep;
    nd.is_neg_endpoint = is_ep && (ep_slk < 0.0f);
    nd.is_output_pin = !design.pinIsIoPort(pin) && (design.pinDir(pin) == ieco::PinDir::kOutput);
    if (is_ep) {
      nd.ep_group = ep_grp;
      nd.ep_group_mask = static_cast<uint8_t>(1u << static_cast<uint8_t>(ep_grp));
    }
    g.nodes_.push_back(nd);
    return it->second;
  };

  if (std::isfinite(opts.max_backward_slack_loss_s)) {
    std::vector<std::pair<ieco::PinId, double>> roots;
    std::unordered_set<uint64_t> allowed_arcs;
    std::unordered_map<ieco::PinId, EndpointGroup> endpoint_groups;
    // A checked transparent latch can have a tighter downstream requirement.
    std::unordered_map<ieco::PinId, float> endpoint_slacks;
    std::unordered_map<ieco::PinId, float> slack_cache;
    for (const auto& ep : seeds) {
      const float ref = opts.per_group_band ? g.domainGroupWns(ep.dom, ep.grp) : g.active_wns_s_;
      const double score = seedScore(ep.slack, ref, groupTargetFor(ep.grp), opts);
      if (score > 1e-16) continue;
      roots.emplace_back(ep.pin, score);
      endpoint_groups.emplace(ep.pin, ep.grp);
      endpoint_slacks.emplace(ep.pin, ep.slack);
    }
    auto readSlack = [&](ieco::PinId p) {
      auto [it, inserted] = slack_cache.try_emplace(p);
      if (inserted) it->second = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      return it->second;
    };
    auto visitArcs = [&](ieco::PinId pin, auto visitor) {
      for (const auto& arc : timing.pinFaninArcs(pin, ieco::CornerMode::kLate)) {
        if (!arc.is_wire && !arc.is_combinational) continue;
        const auto from = arc.from_pin;
        if (from == ieco::kInvalidId || from == pin || !design.isPinAlive(from) ||
            timing.isClockPin(from, ieco::CornerMode::kLate) || !std::isfinite(readSlack(from))) {
          continue;
        }
        visitor(arc);
      }
    };
    auto visitFanins = [&](ieco::PinId pin, auto visitor) {
      const double sink_slack = readSlack(pin);
      visitArcs(pin, [&](const auto& arc) {
        visitor(arc.from_pin, arc.is_wire ? 0.0 : std::max(0.0, readSlack(arc.from_pin) - sink_slack));
      });
    };
    std::vector<ieco::PinId> admitted;
    g.truncated_ = collectSlackBudgetPins(
        roots, std::max(0.0f, opts.max_backward_slack_loss_s), opts.max_cone_pins, visitFanins,
        admitted, opts.per_group_band ? &allowed_arcs : nullptr);
    for (const auto pin : admitted) {
      const auto ep = endpoint_groups.find(pin);
      const auto dom = timing.pinClockDomainId(pin, ieco::CornerMode::kLate);
      const auto slack = readSlack(pin);
      const bool is_ep = ep != endpoint_groups.end();
      const float ep_slk = is_ep ? endpoint_slacks.at(pin) : 0.0f;
      getOrAddNode(pin, slack, dom, is_ep, is_ep ? ep->second : EndpointGroup::kReg2Reg, ep_slk);
      if (is_ep) g.active_endpoints_.emplace_back(pin, ep_slk);
    }
    std::sort(g.active_endpoints_.begin(), g.active_endpoints_.end(),
              [](const auto& a, const auto& b) { return std::tie(a.second, a.first) < std::tie(b.second, b.first); });
    std::unordered_set<uint64_t> seen;
    for (uint32_t idx = 0; idx < admitted.size(); ++idx) {
      visitArcs(admitted[idx], [&](const auto& arc) {
        if (opts.per_group_band && !allowed_arcs.contains(arcKey(arc.from_pin, admitted[idx])))
          return;
        auto it = g.pin_to_idx_.find(arc.from_pin);
        if (it == g.pin_to_idx_.end()) return;
        const uint64_t key = (static_cast<uint64_t>(it->second) << 32) | idx;
        if (seen.insert(key).second)
          g.edges_.push_back({it->second, idx, std::max(0.0f, arc.delay_s), arc.is_wire});
      });
    }
    g.finalizeDagAndFlows(scale.d_fo4, opts);
    return g;
  }

  // Step 2: Priority-ordered backward BFS along exact timing-role-filtered fanin arcs.
  // Min-heap by slack ensures the WNS tail is always expanded first even if max_cone_pins caps out.
  struct QItem {
    float slack = 0.0f;
    uint32_t idx = 0;
    bool operator>(const QItem& o) const {
      if (slack != o.slack) return slack > o.slack;
      return idx > o.idx;
    }
  };
  std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
  std::vector<uint8_t> expanded;
  expanded.reserve(4096);

  for (const auto& se : seeds) {
    if (se.slack >= bandCutoffFor(se.dom)) continue;
    g.active_endpoints_.emplace_back(se.pin, se.slack);
    if (g.nodes_.size() >= opts.max_cone_pins) continue;
    float pin_slk = timing.pinWorstSlack(se.pin, ieco::CornerMode::kLate);
    if (!std::isfinite(pin_slk)) pin_slk = se.slack;
    const uint32_t idx = getOrAddNode(se.pin, pin_slk, se.dom, /*is_ep=*/true, se.grp, se.slack);
    if (expanded.size() <= idx) expanded.resize(idx + 1, 0u);
    pq.push({pin_slk, idx});
  }

  std::unordered_set<uint64_t> seen_edges;
  seen_edges.reserve(8192);

  while (!pq.empty()) {
    const auto cur = pq.top();
    pq.pop();
    if (cur.idx >= expanded.size() || expanded[cur.idx]) continue;
    expanded[cur.idx] = 1u;

    const ieco::PinId v_pin = g.nodes_[cur.idx].pin;
    const uint32_t v_dom = g.nodes_[cur.idx].clock_domain;
    const float v_cutoff = bandCutoffFor(v_dom);

    const auto arcs = timing.pinFaninArcs(v_pin, ieco::CornerMode::kLate);
    for (const auto& arc : arcs) {
      // Strictly traverse ONLY wire edges and combinational cell arcs!
      // Stops automatically at FF CK->Q/QN, latch D->Q/G->Q, clock-gate clock arcs, and checks.
      if (!arc.is_wire && !arc.is_combinational) continue;
      if (arc.from_pin == ieco::kInvalidId || !design.isPinAlive(arc.from_pin)) continue;
      if (timing.isClockPin(arc.from_pin, ieco::CornerMode::kLate)) continue;

      const float u_slk = timing.pinWorstSlack(arc.from_pin, ieco::CornerMode::kLate);
      if (!std::isfinite(u_slk) || u_slk >= v_cutoff) continue;

      auto existing = g.pin_to_idx_.find(arc.from_pin);
      if (existing == g.pin_to_idx_.end() && g.nodes_.size() >= opts.max_cone_pins) {
        g.truncated_ = true;
        continue;
      }
      const uint32_t u_dom =
          (existing != g.pin_to_idx_.end())
              ? g.nodes_[existing->second].clock_domain
              : timing.pinClockDomainId(arc.from_pin, ieco::CornerMode::kLate);
      const uint32_t u_idx = getOrAddNode(arc.from_pin, u_slk, u_dom, /*is_ep=*/false);
      if (u_idx == cur.idx) continue;

      const uint64_t ekey = (static_cast<uint64_t>(u_idx) << 32) | static_cast<uint64_t>(cur.idx);
      if (seen_edges.insert(ekey).second) {
        g.edges_.push_back(ConeArcEdge{u_idx, cur.idx, std::max(0.0f, arc.delay_s), arc.is_wire});
      }
      if (expanded.size() <= u_idx) expanded.resize(u_idx + 1, 0u);
      if (!expanded[u_idx]) {
        pq.push({u_slk, u_idx});
      }
    }
  }

  g.finalizeDagAndFlows(scale.d_fo4, opts);
  return g;
}

CriticalConeGraph CriticalConeGraph::buildFromExplicitDag(
    const std::vector<ExplicitConePinInput>& pin_inputs,
    const std::vector<ExplicitConeEdgeInput>& edge_inputs,
    float d_fo4_s, const CriticalConeOptions& opts) {
  CriticalConeGraph g;
  g.target_slack_s_ = opts.target_slack_s;
  const bool has_r2r_target = std::isfinite(opts.reg2reg_target_slack_s);
  const float r2r_target_s =
      has_r2r_target ? std::max(opts.target_slack_s, opts.reg2reg_target_slack_s)
                     : opts.target_slack_s;
  auto groupTargetFor = [&](EndpointGroup grp) -> float {
    return (grp == EndpointGroup::kReg2Reg) ? r2r_target_s : opts.target_slack_s;
  };
  if (std::isfinite(opts.max_backward_slack_loss_s)) {
    std::unordered_map<ieco::PinId, const ExplicitConePinInput*> pins;
    std::unordered_map<ieco::PinId, std::vector<const ExplicitConeEdgeInput*>> fanins;
    std::vector<std::pair<ieco::PinId, double>> roots;
    std::unordered_set<uint64_t> allowed_arcs;
    for (const auto& p : pin_inputs) {
      if (p.pin == ieco::kInvalidId || !std::isfinite(p.slack_s) || !pins.emplace(p.pin, &p).second)
        continue;
      if (p.is_endpoint) {
        if (p.ep_group == EndpointGroup::kReg2Reg) {
          g.raw_reg2reg_wns_s_ = std::min(g.raw_reg2reg_wns_s_, p.slack_s);
        } else if (p.ep_group == EndpointGroup::kReg2Icg) {
          g.raw_reg2icg_wns_s_ = std::min(g.raw_reg2icg_wns_s_, p.slack_s);
        } else {
          g.raw_reg2out_wns_s_ = std::min(g.raw_reg2out_wns_s_, p.slack_s);
        }
      }
      if (p.is_endpoint && p.slack_s < groupTargetFor(p.ep_group)) {
        g.active_wns_s_ = std::min(g.active_wns_s_, p.slack_s);
        const uint64_t key = (static_cast<uint64_t>(p.clock_domain) << 2) |
                             static_cast<uint64_t>(p.ep_group);
        auto [it, inserted] = g.domain_group_wns_s_.emplace(key, p.slack_s);
        if (!inserted) it->second = std::min(it->second, p.slack_s);
      }
    }
    auto inBand = [&](const ExplicitConePinInput& p) {
      const float ref = opts.per_group_band ? g.domainGroupWns(p.clock_domain, p.ep_group)
                                            : g.active_wns_s_;
      return seedScore(p.slack_s, ref, groupTargetFor(p.ep_group), opts);
    };
    for (const auto& [id, p] : pins) {
      if (p->is_endpoint && p->slack_s < groupTargetFor(p->ep_group))
        roots.emplace_back(id, inBand(*p));
    }
    for (const auto& e : edge_inputs)
      if (e.from_pin != e.to_pin && pins.contains(e.from_pin) && pins.contains(e.to_pin))
        fanins[e.to_pin].push_back(&e);
    auto visitFanins = [&](ieco::PinId p, auto visitor) {
      auto it = fanins.find(p);
      if (it == fanins.end()) return;
      for (auto* e : it->second) {
        const double loss = static_cast<double>(pins.at(e->from_pin)->slack_s) - pins.at(p)->slack_s;
        visitor(e->from_pin, e->is_wire ? 0.0 : std::max(0.0, loss));
      }
    };
    std::vector<ieco::PinId> admitted;
    const bool truncated = collectSlackBudgetPins(
        roots, std::max(0.0f, opts.max_backward_slack_loss_s), opts.max_cone_pins, visitFanins,
        admitted, opts.per_group_band ? &allowed_arcs : nullptr);
    std::vector<ExplicitConePinInput> filtered;
    filtered.reserve(admitted.size());
    for (auto id : admitted) {
      auto p = *pins.at(id);
      p.is_endpoint = p.is_endpoint && p.slack_s < groupTargetFor(p.ep_group) && inBand(p) <= 1e-16;
      filtered.push_back(p);
    }
    CriticalConeOptions unbounded = opts;
    unbounded.max_backward_slack_loss_s = kPosInf;
    std::vector<ExplicitConeEdgeInput> filtered_edges;
    if (opts.per_group_band) {
      for (const auto& e : edge_inputs)
        if (allowed_arcs.contains(arcKey(e.from_pin, e.to_pin))) filtered_edges.push_back(e);
    }
    auto tested = buildFromExplicitDag(filtered, opts.per_group_band ? filtered_edges : edge_inputs,
                                       d_fo4_s, unbounded);
    tested.truncated_ = truncated;
    tested.raw_reg2reg_wns_s_ = std::min(tested.raw_reg2reg_wns_s_, g.raw_reg2reg_wns_s_);
    tested.raw_reg2icg_wns_s_ = std::min(tested.raw_reg2icg_wns_s_, g.raw_reg2icg_wns_s_);
    tested.raw_reg2out_wns_s_ = std::min(tested.raw_reg2out_wns_s_, g.raw_reg2out_wns_s_);
    return tested;
  }
  g.nodes_.reserve(pin_inputs.size());
  for (const auto& pi : pin_inputs) {
    if (pi.pin == ieco::kInvalidId || !std::isfinite(pi.slack_s)) continue;
    if (pi.is_endpoint) {
      if (pi.ep_group == EndpointGroup::kReg2Reg) {
        g.raw_reg2reg_wns_s_ = std::min(g.raw_reg2reg_wns_s_, pi.slack_s);
      } else if (pi.ep_group == EndpointGroup::kReg2Icg) {
        g.raw_reg2icg_wns_s_ = std::min(g.raw_reg2icg_wns_s_, pi.slack_s);
      } else {
        g.raw_reg2out_wns_s_ = std::min(g.raw_reg2out_wns_s_, pi.slack_s);
      }
    }
    auto [it, ins] = g.pin_to_idx_.emplace(pi.pin, static_cast<uint32_t>(g.nodes_.size()));
    if (!ins) continue;
    ConePinNode nd;
    nd.pin = pi.pin;
    nd.inst = pi.inst;
    nd.clock_domain = pi.clock_domain;
    nd.arr_s = pi.arr_s;
    nd.req_s = pi.req_s;
    nd.slack_s = pi.slack_s;
    nd.ep_slack_s = pi.slack_s;
    nd.is_endpoint = pi.is_endpoint && (pi.slack_s < groupTargetFor(pi.ep_group));
    nd.is_neg_endpoint = pi.is_endpoint && (pi.slack_s < 0.0f);
    nd.is_output_pin = pi.is_output_pin;
    if (nd.is_endpoint) {
      nd.ep_group = pi.ep_group;
      nd.ep_group_mask = static_cast<uint8_t>(1u << static_cast<uint8_t>(pi.ep_group));
    }
    g.nodes_.push_back(nd);
    if (nd.is_endpoint) {
      g.active_endpoints_.emplace_back(pi.pin, pi.slack_s);
      g.active_wns_s_ = std::min(g.active_wns_s_, pi.slack_s);
      auto [dit, dins] = g.domain_wns_s_.emplace(pi.clock_domain, pi.slack_s);
      if (!dins) dit->second = std::min(dit->second, pi.slack_s);
      const uint64_t dgk =
          (static_cast<uint64_t>(pi.clock_domain) << 2) | static_cast<uint64_t>(pi.ep_group);
      auto [dgit, dgins] = g.domain_group_wns_s_.emplace(dgk, pi.slack_s);
      if (!dgins) dgit->second = std::min(dgit->second, pi.slack_s);
      if (pi.ep_group == EndpointGroup::kReg2Reg) {
        g.reg2reg_wns_s_ = std::min(g.reg2reg_wns_s_, pi.slack_s);
        if (pi.slack_s < 0.0f) g.has_neg_reg2reg_ = true;
      }
      if (nd.is_neg_endpoint) {
        g.has_neg_violations_ = true;
        g.neg_wns_s_ = std::min(g.neg_wns_s_, pi.slack_s);
        g.neg_tns_s_ += static_cast<double>(pi.slack_s);
      }
    }
  }
  std::sort(g.active_endpoints_.begin(), g.active_endpoints_.end(),
            [](const auto& a, const auto& b) {
              if (a.second != b.second) return a.second < b.second;
              return a.first < b.first;
            });

  std::unordered_set<uint64_t> seen_edges;
  for (const auto& ei : edge_inputs) {
    auto uit = g.pin_to_idx_.find(ei.from_pin);
    auto vit = g.pin_to_idx_.find(ei.to_pin);
    if (uit == g.pin_to_idx_.end() || vit == g.pin_to_idx_.end()) continue;
    if (uit->second == vit->second) continue;
    const uint64_t ekey =
        (static_cast<uint64_t>(uit->second) << 32) | static_cast<uint64_t>(vit->second);
    if (seen_edges.insert(ekey).second) {
      g.edges_.push_back(
          ConeArcEdge{uit->second, vit->second, std::max(0.0f, ei.delay_s), ei.is_wire});
    }
  }

  g.finalizeDagAndFlows(d_fo4_s, opts);
  return g;
}

void CriticalConeGraph::finalizeDagAndFlows(float d_fo4_s, const CriticalConeOptions& opts) {
  const uint32_t n = static_cast<uint32_t>(nodes_.size());
  if (n == 0) return;

  const float d_fo4 = (std::isfinite(d_fo4_s) && d_fo4_s > 1e-13f) ? d_fo4_s : 16e-12f;

  // Build initial adjacency & Kahn topological order (cycle-safe: drop any back-edges).
  std::vector<std::vector<uint32_t>> raw_fwd(n);
  std::vector<uint32_t> indeg(n, 0u);
  for (uint32_t eid = 0; eid < edges_.size(); ++eid) {
    raw_fwd[edges_[eid].from_idx].push_back(eid);
    ++indeg[edges_[eid].to_idx];
  }

  topo_order_.clear();
  topo_order_.reserve(n);
  std::queue<uint32_t> q;
  for (uint32_t i = 0; i < n; ++i) {
    if (indeg[i] == 0u) {
      q.push(i);
      nodes_[i].is_startpoint = true;
    }
  }
  while (!q.empty()) {
    const uint32_t u = q.front();
    q.pop();
    topo_order_.push_back(u);
    for (uint32_t eid : raw_fwd[u]) {
      const uint32_t v = edges_[eid].to_idx;
      if (--indeg[v] == 0u) q.push(v);
    }
  }

  // If a combinational feedback loop existed, append remaining nodes in deterministic order
  // and filter edges so all retained edges strictly satisfy topo_pos[u] < topo_pos[v].
  std::vector<uint32_t> topo_pos(n, kInvalidIdx);
  for (uint32_t p = 0; p < topo_order_.size(); ++p) {
    topo_pos[topo_order_[p]] = p;
  }
  if (topo_order_.size() < n) {
    for (uint32_t i = 0; i < n; ++i) {
      if (topo_pos[i] == kInvalidIdx) {
        topo_pos[i] = static_cast<uint32_t>(topo_order_.size());
        topo_order_.push_back(i);
      }
    }
  }

  std::vector<ConeArcEdge> dag_edges;
  dag_edges.reserve(edges_.size());
  fwd_edges_.assign(n, {});
  rev_edges_.assign(n, {});
  for (const auto& e : edges_) {
    if (topo_pos[e.from_idx] < topo_pos[e.to_idx]) {
      const uint32_t new_eid = static_cast<uint32_t>(dag_edges.size());
      dag_edges.push_back(e);
      // The maximum delay of this edge can belong to a different
      // transition or path tag than the worst slack at either pin. Anchor
      // the virtual model to the pin times. For a consistent edge u -> v,
      // (Av - Au - delay) - (Rv - Ru - delay) = slack(u) - slack(v).
      // Preserve that difference while keeping both margins nonnegative.
      const auto& u = nodes_[e.from_idx];
      const auto& v = nodes_[e.to_idx];
      const float gap = u.slack_s - v.slack_s;
      const float a = std::max(v.arr_s - u.arr_s - e.delay_s, gap);
      const float r = std::max(v.req_s - u.req_s - e.delay_s, -gap);
      dag_edges.back().arrival_margin_s = a > 1e-15f ? a : 0.0f;
      dag_edges.back().required_margin_s = r > 1e-15f ? r : 0.0f;
      fwd_edges_[e.from_idx].push_back(new_eid);
      rev_edges_[e.to_idx].push_back(new_eid);
    } else {
      ++dropped_cycle_edges_;
    }
  }
  edges_.swap(dag_edges);

  // Compute exact DAG longest-path topological levels and VirtualSlackGraph side-cone clamps.
  max_topo_level_ = 0;
  for (uint32_t u : topo_order_) {
    int32_t lv = 0;
    bool tight_input = false;
    for (uint32_t eid : rev_edges_[u]) {
      const auto& e = edges_[eid];
      lv = std::max(lv, nodes_[e.from_idx].topo_level + 1);
      tight_input |= e.arrival_margin_s == 0.0f;
    }
    nodes_[u].topo_level = lv;
    max_topo_level_ = std::max(max_topo_level_, lv);
    if (!tight_input) {
      nodes_[u].a_side_s = nodes_[u].arr_s;
    } else {
      nodes_[u].a_side_s = kNegInf;
    }
  }
  for (size_t ri = topo_order_.size(); ri-- > 0;) {
    const uint32_t u = topo_order_[ri];
    bool tight_output = false;
    if (nodes_[u].is_endpoint) {
      const uint8_t gidx = static_cast<uint8_t>(nodes_[u].ep_group);
      if (gidx < 3u) {
        nodes_[u].ep_group_mask |= static_cast<uint8_t>(1u << gidx);
        nodes_[u].group_req_s[gidx] = std::min(nodes_[u].group_req_s[gidx], nodes_[u].req_s);
      }
    }
    for (uint32_t eid : fwd_edges_[u]) {
      const auto& e = edges_[eid];
      const auto& vnd = nodes_[e.to_idx];
      tight_output |= e.required_margin_s == 0.0f;
      nodes_[u].ep_group_mask |= vnd.ep_group_mask;
      for (uint8_t gidx = 0; gidx < 3u; ++gidx) {
        if (std::isfinite(vnd.group_req_s[gidx])) {
          nodes_[u].group_req_s[gidx] =
              std::min(nodes_[u].group_req_s[gidx], vnd.group_req_s[gidx] - e.delay_s);
        }
      }
    }
    if (!tight_output || nodes_[u].is_endpoint) {
      nodes_[u].r_side_s = nodes_[u].req_s;
    } else {
      nodes_[u].r_side_s = kPosInf;
    }
  }

  // Scale-invariant Kirchoff-conserved reverse endpoint flow F_out (ONLY for E_neg: slack < 0).
  const double dt_ref = std::max(static_cast<double>(d_fo4), 10e-12);
  const double tau_split = std::max(0.5 * static_cast<double>(d_fo4), 2e-12);

  double sum_ep_mass = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    if (nodes_[i].is_neg_endpoint) {
      const double m = std::clamp(static_cast<double>(-nodes_[i].ep_slack_s) / dt_ref, 0.0, 1.0);
      nodes_[i].ep_mass = m;
      nodes_[i].fanout_flow = m;
      sum_ep_mass += m;
    }
  }
  total_ep_mass_ = std::max(1.0, sum_ep_mass);

  if (has_neg_violations_) {
    std::vector<double> weights_buf;
    for (size_t ri = topo_order_.size(); ri-- > 0;) {
      const uint32_t v = topo_order_[ri];
      const double flow = nodes_[v].fanout_flow;
      if (flow <= 0.0 || rev_edges_[v].empty()) continue;

      float s_min = kPosInf;
      for (uint32_t eid : rev_edges_[v]) {
        s_min = std::min(s_min, nodes_[edges_[eid].from_idx].slack_s);
      }
      weights_buf.resize(rev_edges_[v].size());
      double w_sum = 0.0;
      for (size_t k = 0; k < rev_edges_[v].size(); ++k) {
        const uint32_t u = edges_[rev_edges_[v][k]].from_idx;
        const double gap = std::max(0.0, static_cast<double>(nodes_[u].slack_s - s_min));
        const double w = std::exp(-std::min(50.0, gap / tau_split));
        weights_buf[k] = w;
        w_sum += w;
      }
      if (w_sum <= 0.0) continue;
      for (size_t k = 0; k < rev_edges_[v].size(); ++k) {
        const uint32_t u = edges_[rev_edges_[v][k]].from_idx;
        nodes_[u].fanout_flow += flow * (weights_buf[k] / w_sum);
      }
    }
  }

  // Symmetric Kirchoff-conserved forward startpoint flow F_in (hourglass waist visibility).
  {
    std::vector<double> weights_buf;
    for (uint32_t u : topo_order_) {
      if (rev_edges_[u].empty()) {
        nodes_[u].fanin_flow =
            has_neg_violations_
                ? std::clamp(static_cast<double>(-nodes_[u].slack_s) / dt_ref, 0.0, 1.0)
                : 1.0;
      }
      const double flow = nodes_[u].fanin_flow;
      if (flow <= 0.0 || fwd_edges_[u].empty()) continue;

      float s_min = kPosInf;
      for (uint32_t eid : fwd_edges_[u]) {
        s_min = std::min(s_min, nodes_[edges_[eid].to_idx].slack_s);
      }
      weights_buf.resize(fwd_edges_[u].size());
      double w_sum = 0.0;
      for (size_t k = 0; k < fwd_edges_[u].size(); ++k) {
        const uint32_t v = edges_[fwd_edges_[u][k]].to_idx;
        const double gap = std::max(0.0, static_cast<double>(nodes_[v].slack_s - s_min));
        const double w = std::exp(-std::min(50.0, gap / tau_split));
        weights_buf[k] = w;
        w_sum += w;
      }
      if (w_sum <= 0.0) continue;
      for (size_t k = 0; k < fwd_edges_[u].size(); ++k) {
        const uint32_t v = edges_[fwd_edges_[u][k]].to_idx;
        nodes_[v].fanin_flow += flow * (weights_buf[k] / w_sum);
      }
    }
  }

  // Aggregate pin-level flows cleanly to instance-level ConeInstInfo (preserving multi-output isolation).
  insts_.clear();
  inst_to_idx_.clear();
  for (uint32_t idx = 0; idx < n; ++idx) {
    const auto& nd = nodes_[idx];
    if (nd.inst == ieco::kInvalidId || !nd.is_output_pin) continue;
    auto [it, ins] = inst_to_idx_.emplace(nd.inst, static_cast<uint32_t>(insts_.size()));
    if (ins) {
      ConeInstInfo info;
      info.inst = nd.inst;
      info.worst_out_pin = nd.pin;
      info.worst_out_idx = idx;
      info.clock_domain = nd.clock_domain;
      info.topo_level = nd.topo_level;
      info.orig_slack_s = nd.slack_s;
      info.out_pin_indices.push_back(idx);
      insts_.push_back(std::move(info));
    } else {
      auto& info = insts_[it->second];
      info.out_pin_indices.push_back(idx);
      info.topo_level = std::max(info.topo_level, nd.topo_level);
      if (nd.slack_s < info.orig_slack_s) {
        info.orig_slack_s = nd.slack_s;
        info.worst_out_pin = nd.pin;
        info.worst_out_idx = idx;
        info.clock_domain = nd.clock_domain;
      }
    }
  }

  for (auto& info : insts_) {
    double fo = 0.0;
    double fi = 0.0;
    double best_wns_prox = 0.0;
    uint8_t best_bucket = 2u;
    uint8_t inst_gmask = 0u;
    for (uint32_t idx : info.out_pin_indices) {
      const auto& nd = nodes_[idx];
      fo += nd.fanout_flow;
      fi += nd.fanin_flow;
      inst_gmask |= nd.ep_group_mask;

      // Evaluate WNS proximity & slack bucket independently per reachable endpoint
      // path group (kReg2Reg / kReg2Icg / kReg2Out) inside nd.clock_domain so severe
      // CTS reg2icg skew or IO output delay NEVER demotes reg2reg WNS paths out of
      // Bucket 0 or crushes their dual weight!
      auto evalAgainstRef = [&](float ref_wns, float pin_slk) {
        const double span = std::max(0.0, static_cast<double>(opts.target_slack_s - ref_wns));
        const double tau_dom = std::max(0.5 * static_cast<double>(d_fo4), 0.15 * span);
        const double gap = std::max(0.0, static_cast<double>(pin_slk - ref_wns));
        const double prox = std::exp(-std::min(50.0, gap / tau_dom));
        best_wns_prox = std::max(best_wns_prox, prox);

        const double b0_lim = std::max(2.0 * static_cast<double>(d_fo4), 0.15 * span);
        const double b1_lim = std::max(6.0 * static_cast<double>(d_fo4), 0.45 * span);
        const uint8_t b = (gap <= b0_lim) ? 0u : ((gap <= b1_lim) ? 1u : 2u);
        best_bucket = std::min(best_bucket, b);
      };

      bool used_group = false;
      for (uint8_t gidx = 0; gidx < 3u; ++gidx) {
        const uint8_t bit = static_cast<uint8_t>(1u << gidx);
        if ((nd.ep_group_mask & bit) == 0u) continue;
        const uint64_t dgk =
            (static_cast<uint64_t>(nd.clock_domain) << 2) | static_cast<uint64_t>(gidx);
        auto dgit = domain_group_wns_s_.find(dgk);
        if (dgit == domain_group_wns_s_.end()) continue;
        // If this pin feeds ONLY group `gidx`, use exact STA slack `nd.slack_s`;
        // if it feeds multiple groups, use the propagated group required-time slack
        // clamped >= nd.slack_s (avoids rise/fall arc mismatch).
        const bool sole_group = (nd.ep_group_mask == bit);
        const float g_slk =
            (!sole_group && std::isfinite(nd.group_req_s[gidx]))
                ? std::max(nd.slack_s, nd.group_req_s[gidx] - nd.arr_s)
                : nd.slack_s;
        evalAgainstRef(dgit->second, g_slk);
        used_group = true;
      }
      if (!used_group) {
        float dom_wns = active_wns_s_;
        if (auto dit = domain_wns_s_.find(nd.clock_domain); dit != domain_wns_s_.end()) {
          dom_wns = dit->second;
        }
        evalAgainstRef(dom_wns, nd.slack_s);
      }
    }
    info.ep_group_mask = inst_gmask;
    info.fanout_flow = std::min(fo, total_ep_mass_);
    info.fanin_flow = fi;
    info.tns_share = has_neg_violations_ ? std::clamp(info.fanout_flow / total_ep_mass_, 0.0, 1.0)
                                         : 0.0;
    info.wns_proximity = best_wns_prox;
    info.weight = 0.50 + opts.wns_weight * info.wns_proximity +
                  (has_neg_violations_
                       ? opts.tns_weight * (std::sqrt(info.tns_share) + info.tns_share)
                       : 0.0);
    info.hourglass_boost = std::sqrt(std::max(1.0, info.queueWeight()));
    info.slack_bucket = best_bucket;
  }
}

}  // namespace ecc_placeopt::analysis
