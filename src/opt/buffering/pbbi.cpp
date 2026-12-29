// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/buffering/pbbi.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/opt/buffering/buffered_net.hpp"
#include "ecc_placeopt/opt/buffering/van_ginneken.hpp"

namespace ecc_placeopt::opt::pbbi {
namespace {

constexpr double kEps = 1e-16;

void pruneChoices(std::vector<Choice>& front, uint32_t max_frontier, uint32_t& truncated) {
  if (front.size() <= 1) return;
  std::sort(front.begin(), front.end(), [](const Choice& a, const Choice& b) {
    if (a.cap_f != b.cap_f) return a.cap_f < b.cap_f;
    if (a.required_s != b.required_s) return a.required_s > b.required_s;
    return a.cost < b.cost;
  });
  std::vector<Choice> out;
  out.reserve(front.size());
  double best_req = -kInf;
  for (const auto& c : front) {
    if (c.required_s > best_req + kEps) {
      best_req = c.required_s;
      out.push_back(c);
    }
  }
  if (out.size() > max_frontier) {
    ++truncated;
    std::vector<Choice> sampled;
    sampled.reserve(max_frontier);
    const size_t n = out.size();
    for (uint32_t i = 0; i < max_frontier; ++i) {
      const size_t idx = (i == max_frontier - 1)
                             ? (n - 1)
                             : static_cast<size_t>(static_cast<double>(i) * (n - 1) /
                                                   std::max<uint32_t>(1, max_frontier - 1));
      sampled.push_back(out[idx]);
    }
    out = std::move(sampled);
  }
  front = std::move(out);
}

void decodeRec(int node_id, int choice_idx, const Tree& tree, std::span<const Buffer> buffers,
               const Solution& sol, std::vector<ieco::BufferTreePlan>& plans,
               std::vector<ieco::PinId>& direct_loads, std::vector<size_t>& child_bufs) {
  if (node_id < 0 || choice_idx < 0) return;
  const auto& n = tree.nodes[static_cast<size_t>(node_id)];
  const auto& c = sol.frontiers[static_cast<size_t>(node_id)][static_cast<size_t>(choice_idx)];
  if (n.kind == NodeKind::kSink) {
    if (n.terminal != ieco::kInvalidId) direct_loads.push_back(n.terminal);
    return;
  }
  if (n.kind == NodeKind::kGate) {
    // Gate starts a new downstream net; emit its subtree into its own net's plan
    // and treat the gate's input pin as a sink on the upstream net.
    std::vector<ieco::PinId> gate_loads;
    std::vector<size_t> gate_children;
    decodeRec(n.left, c.left, tree, buffers, sol, plans, gate_loads, gate_children);
    if (n.terminal != ieco::kInvalidId) direct_loads.push_back(n.terminal);
    return;
  }
  if (n.kind == NodeKind::kJunction) {
    decodeRec(n.left, c.left, tree, buffers, sol, plans, direct_loads, child_bufs);
    decodeRec(n.right, c.right, tree, buffers, sol, plans, direct_loads, child_bufs);
    return;
  }
  // kWire
  if (c.buffer >= 0 && static_cast<size_t>(c.buffer) < buffers.size()) {
    std::vector<ieco::PinId> sub_loads;
    std::vector<size_t> sub_children;
    decodeRec(n.left, c.left, tree, buffers, sol, plans, sub_loads, sub_children);
    if (!sub_loads.empty() || !sub_children.empty()) {
      auto& plan = plans[n.net_idx];
      ieco::BufferTreeNode bn;
      bn.master = buffers[static_cast<size_t>(c.buffer)].master;
      bn.location = n.location;
      bn.loads = std::move(sub_loads);
      bn.children = std::move(sub_children);
      const size_t idx = plan.nodes.size();
      plan.nodes.push_back(std::move(bn));
      child_bufs.push_back(idx);
    }
  } else {
    decodeRec(n.left, c.left, tree, buffers, sol, plans, direct_loads, child_bufs);
  }
}

int appendBufferedNet(const BufferedNetPtr& bn, uint32_t net_idx, ieco::PinId gate_sink_pin,
                      int gate_child_node, Tree& tree) {
  if (!bn) return -1;
  if (bn->type == BufferedNetType::kLoad) {
    if (bn->load_pin == gate_sink_pin && gate_child_node >= 0) {
      return gate_child_node;
    }
    Node n;
    n.kind = NodeKind::kSink;
    n.cap_f = std::max(0.0, static_cast<double>(bn->cap_f));
    n.required_s = std::isfinite(bn->required_s) ? static_cast<double>(bn->required_s) : 0.0;
    n.net_idx = net_idx;
    n.terminal = bn->load_pin;
    n.location = bn->loc;
    tree.nodes.push_back(n);
    return static_cast<int>(tree.nodes.size()) - 1;
  }
  if (bn->type == BufferedNetType::kJunction) {
    const int l = appendBufferedNet(bn->left, net_idx, gate_sink_pin, gate_child_node, tree);
    const int r = appendBufferedNet(bn->right, net_idx, gate_sink_pin, gate_child_node, tree);
    if (l < 0) return r;
    if (r < 0) return l;
    Node n;
    n.kind = NodeKind::kJunction;
    n.left = l;
    n.right = r;
    n.net_idx = net_idx;
    n.location = bn->loc;
    tree.nodes.push_back(n);
    return static_cast<int>(tree.nodes.size()) - 1;
  }
  const int child = appendBufferedNet(bn->left, net_idx, gate_sink_pin, gate_child_node, tree);
  if (child < 0) return -1;
  Node n;
  n.kind = NodeKind::kWire;
  n.left = child;
  n.cap_f = std::max(0.0, bn->wire_cap_f);
  n.resistance_ohm = std::max(0.0, bn->wire_res_ohm);
  n.can_buffer = true;
  n.net_idx = net_idx;
  n.location = bn->loc;
  tree.nodes.push_back(n);
  return static_cast<int>(tree.nodes.size()) - 1;
}

}  // namespace

double adjustedRequired(double required_s, double endpoint_required_s,
                        double endpoint_arrival_s, double root_arrival_s) {
  const double path_slack = endpoint_required_s - endpoint_arrival_s;
  return required_s + (root_arrival_s - endpoint_arrival_s) + path_slack * 0.0;
}

Solution solve(const Tree& tree, std::span<const Buffer> buffers, double target_arrival_s,
               const Options& opts) {
  Solution sol;
  if (tree.nodes.empty()) return sol;
  sol.frontiers.resize(tree.nodes.size());

  for (size_t id = 0; id < tree.nodes.size(); ++id) {
    const auto& n = tree.nodes[id];
    auto& front = sol.frontiers[id];
    if (n.kind == NodeKind::kSink) {
      Choice c;
      c.cap_f = n.cap_f;
      c.required_s = n.required_s;
      c.slew_budget_s = n.slew_limit_s;
      c.cost = 0;
      c.fanout = 1;
      front.push_back(c);
    } else if (n.kind == NodeKind::kGate) {
      const auto& cf = sol.frontiers[static_cast<size_t>(n.left)];
      front.reserve(cf.size());
      for (size_t ci = 0; ci < cf.size(); ++ci) {
        const auto& child = cf[ci];
        if (std::isfinite(n.max_cap_f) && child.cap_f > n.max_cap_f * 1.05) continue;
        Choice c;
        c.cap_f = n.cap_f;
        c.required_s = child.required_s - (n.intrinsic_s + n.resistance_ohm * child.cap_f);
        c.slew_budget_s = n.slew_limit_s;
        c.cost = child.cost;
        c.fanout = 1;
        c.left = static_cast<int>(ci);
        front.push_back(c);
      }
      if (front.empty() && !cf.empty()) {
        // Fallback keeping highest-req child so DP never stalls on overloaded gate.
        Choice c;
        c.cap_f = n.cap_f;
        c.required_s = cf.back().required_s - (n.intrinsic_s + n.resistance_ohm * cf.back().cap_f);
        c.cost = cf.back().cost;
        c.fanout = 1;
        c.left = static_cast<int>(cf.size() - 1);
        front.push_back(c);
      }
    } else if (n.kind == NodeKind::kJunction) {
      const auto& lf = sol.frontiers[static_cast<size_t>(n.left)];
      const auto& rf = sol.frontiers[static_cast<size_t>(n.right)];
      front.reserve(lf.size() * rf.size());
      for (size_t li = 0; li < lf.size(); ++li) {
        for (size_t ri = 0; ri < rf.size(); ++ri) {
          if (lf[li].cost + rf[ri].cost > opts.max_buffers_per_path) continue;
          Choice c;
          c.cap_f = lf[li].cap_f + rf[ri].cap_f;
          c.required_s = std::min(lf[li].required_s, rf[ri].required_s);
          c.slew_budget_s = std::min(lf[li].slew_budget_s, rf[ri].slew_budget_s);
          c.cost = lf[li].cost + rf[ri].cost;
          c.fanout = lf[li].fanout + rf[ri].fanout;
          c.left = static_cast<int>(li);
          c.right = static_cast<int>(ri);
          front.push_back(c);
        }
      }
    } else {  // kWire
      const auto& cf = sol.frontiers[static_cast<size_t>(n.left)];
      front.reserve(cf.size() * (buffers.size() + 1));
      for (size_t ci = 0; ci < cf.size(); ++ci) {
        const auto& child = cf[ci];
        const double w_delay = n.resistance_ohm * (child.cap_f + 0.5 * n.cap_f);
        const double prop_cap = child.cap_f + n.cap_f;
        const double prop_req = child.required_s - w_delay;

        Choice unbuf;
        unbuf.cap_f = prop_cap;
        unbuf.required_s = prop_req;
        unbuf.slew_budget_s = child.slew_budget_s;
        unbuf.cost = child.cost;
        unbuf.fanout = child.fanout;
        unbuf.left = static_cast<int>(ci);
        unbuf.buffer = -1;
        front.push_back(unbuf);

        if (!n.can_buffer || child.cost + 1 > opts.max_buffers_per_path ||
            child.fanout > opts.max_fanout) {
          continue;
        }
        for (size_t bi = 0; bi < buffers.size(); ++bi) {
          const auto& b = buffers[bi];
          if (std::isfinite(b.max_cap_f) && prop_cap > b.max_cap_f) continue;
          Choice buf;
          buf.cap_f = b.cap_f;
          buf.required_s = prop_req - (b.intrinsic_s + b.resistance_ohm * prop_cap);
          buf.slew_budget_s = n.slew_limit_s;
          buf.cost = child.cost + 1;
          buf.fanout = 1;
          buf.left = static_cast<int>(ci);
          buf.buffer = static_cast<int>(bi);
          front.push_back(buf);
        }
      }
    }
    pruneChoices(front, opts.max_frontier, sol.truncated);
  }

  const auto& root_front = sol.frontiers.back();
  int best_feasible = -1;
  uint32_t best_feasible_cost = std::numeric_limits<uint32_t>::max();
  double best_feasible_slack = -kInf;

  int best_any = -1;
  double best_any_slack = -kInf;
  uint32_t best_any_cost = std::numeric_limits<uint32_t>::max();

  for (size_t i = 0; i < root_front.size(); ++i) {
    const auto& c = root_front[i];
    const double slack = c.required_s - tree.driver_resistance_ohm * c.cap_f - target_arrival_s;
    if (slack >= -kEps) {
      if (c.cost < best_feasible_cost ||
          (c.cost == best_feasible_cost && slack > best_feasible_slack)) {
        best_feasible = static_cast<int>(i);
        best_feasible_cost = c.cost;
        best_feasible_slack = slack;
      }
    }
    if (slack > best_any_slack + kEps ||
        (std::abs(slack - best_any_slack) <= kEps && c.cost < best_any_cost)) {
      best_any = static_cast<int>(i);
      best_any_slack = slack;
      best_any_cost = c.cost;
    }
  }

  if (best_feasible >= 0) {
    sol.selected = best_feasible;
    sol.score = best_feasible_slack;
  } else if (best_any >= 0) {
    sol.selected = best_any;
    sol.score = best_any_slack;
  }
  return sol;
}

std::vector<ieco::BufferTreePlan> decode(const Tree& tree, std::span<const Buffer> buffers,
                                         const Solution& solution) {
  std::vector<ieco::BufferTreePlan> plans(tree.nets.size());
  for (size_t i = 0; i < tree.nets.size(); ++i) {
    plans[i].net = tree.nets[i];
  }
  if (tree.nodes.empty() || solution.selected < 0) return {};

  std::vector<ieco::PinId> root_loads;
  std::vector<size_t> root_children;
  decodeRec(static_cast<int>(tree.nodes.size()) - 1, solution.selected, tree, buffers, solution,
            plans, root_loads, root_children);

  std::vector<ieco::BufferTreePlan> non_empty;
  for (auto& p : plans) {
    if (!p.nodes.empty()) non_empty.push_back(std::move(p));
  }
  return non_empty;
}

Proposals generateProposals(const ieco::DesignView& design, const ieco::TimingView& timing,
                            const analysis::ParasiticEstimator& parasitics,
                            const analysis::TechDesignScale& scale,
                            const CellCandidates& candidates, const ieco::RoutingView* routing,
                            const Options& opts) {
  Proposals out;
  const auto reps = buildDualPolarityRepeaters(design, timing, candidates, scale,
                                               /*include_inverters=*/false, 6);
  std::vector<Buffer> pbbi_bufs;
  for (const auto& r : reps) {
    if (r.is_inverter) continue;
    pbbi_bufs.push_back({r.master, r.input_cap_f,
                         0.5 * (r.drive_res_rise_ohm + r.drive_res_fall_ohm),
                         0.5 * (r.intrinsic_rise_s + r.intrinsic_fall_s), r.max_cap_f});
  }
  if (pbbi_bufs.empty()) return out;

  const auto ends = timing.findPathEnds(ieco::CornerMode::kLate, opts.max_paths);
  for (const auto& pe : ends) {
    if (pe.slack_s >= 0.0f || pe.path_pins.size() < 2) continue;
    ++out.sampled;

    // Collect ordered sequence of (driver_pin -> sink_pin, net) segments along path.
    struct Stage {
      ieco::NetId net = ieco::kInvalidId;
      ieco::PinId drv = ieco::kInvalidId;
      ieco::PinId sink = ieco::kInvalidId;
    };
    std::vector<Stage> stages;
    for (size_t i = 0; i + 1 < pe.path_pins.size(); ++i) {
      const ieco::PinId p0 = pe.path_pins[i];
      const ieco::PinId p1 = pe.path_pins[i + 1];
      if (!design.isPinAlive(p0) || !design.isPinAlive(p1)) continue;
      const ieco::NetId n0 = design.pinNet(p0);
      const ieco::NetId n1 = design.pinNet(p1);
      if (n0 != ieco::kInvalidId && n0 == n1 &&
          !abc_bridge::isProtectedOrClockOrTristateNet(design, timing, n0)) {
        stages.push_back({n0, p0, p1});
      }
    }
    if (stages.empty()) continue;

    // Build postorder multi-net tree bottom-up (from endpoint back to launch).
    Tree tree;
    int downstream_gate = -1;
    for (int si = static_cast<int>(stages.size()) - 1; si >= 0; --si) {
      const auto& st = stages[static_cast<size_t>(si)];
      const auto bnet = buildBufferedNetTree(st.net, design, timing, parasitics, routing,
                                             opts.use_gr_routes);
      if (!bnet) break;
      const uint32_t net_idx = static_cast<uint32_t>(tree.nets.size());
      tree.nets.push_back(st.net);

      const ieco::PinId gate_sink = (si + 1 < static_cast<int>(stages.size()))
                                        ? stages[static_cast<size_t>(si)].sink
                                        : ieco::kInvalidId;
      const int net_root = appendBufferedNet(bnet, net_idx, gate_sink, downstream_gate, tree);
      if (net_root < 0) break;

      if (si > 0) {
        // Wrap net_root with a kGate node representing the driving combinational gate.
        const ieco::InstId g_inst = design.pinInst(st.drv);
        Node gn;
        gn.kind = NodeKind::kGate;
        gn.left = net_root;
        gn.net_idx = net_idx;
        gn.terminal = stages[static_cast<size_t>(si - 1)].sink;
        gn.cap_f = std::max(0.0, static_cast<double>(timing.pinInputCap(gn.terminal)));
        if (g_inst != ieco::kInvalidId && design.isInstAlive(g_inst)) {
          const ieco::MasterId mid = design.instMaster(g_inst);
          gn.resistance_ohm = std::max(1.0, static_cast<double>(timing.masterDriveResistance(mid)));
          const float mc = timing.masterMaxCap(mid);
          if (mc > 0.0f && std::isfinite(mc)) gn.max_cap_f = mc;
        }
        gn.intrinsic_s = 0.25 * scale.d_fo4;
        tree.nodes.push_back(gn);
        downstream_gate = static_cast<int>(tree.nodes.size()) - 1;
      } else {
        const ieco::InstId di = design.pinInst(st.drv);
        tree.driver_resistance_ohm =
            (di != ieco::kInvalidId && design.isInstAlive(di))
                ? std::max(1.0, static_cast<double>(
                                    timing.masterDriveResistance(design.instMaster(di))))
                : 50.0;
      }
    }
    if (tree.nodes.empty()) continue;

    const double root_arr =
        timing.pinArrival(stages.front().drv, ieco::CornerMode::kLate, pe.rf);
    const Solution sol = solve(tree, pbbi_bufs, std::isfinite(root_arr) ? root_arr : 0.0, opts);
    out.truncated += sol.truncated;
    auto plans = decode(tree, pbbi_bufs, sol);
    if (!plans.empty() && sol.score > pe.slack_s + 1e-13) {
      Proposal prop;
      prop.nets = static_cast<uint32_t>(plans.size());
      prop.predicted_gain_s = sol.score - static_cast<double>(pe.slack_s);
      prop.plans = std::move(plans);
      out.paths.push_back(std::move(prop));
    }
  }
  return out;
}

}  // namespace ecc_placeopt::opt::pbbi
