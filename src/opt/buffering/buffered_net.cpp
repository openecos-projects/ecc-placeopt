// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/buffering/buffered_net.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ecc_placeopt::opt {

namespace {

struct NodeKey3D {
  int32_t x = 0;
  int32_t y = 0;
  int32_t layer = 0;
  bool operator==(const NodeKey3D& o) const {
    return x == o.x && y == o.y && layer == o.layer;
  }
};

struct NodeKey3DHash {
  size_t operator()(const NodeKey3D& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x));
    h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(k.y));
    h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(static_cast<uint32_t>(k.layer));
    return static_cast<size_t>(h ^ (h >> 32));
  }
};

}  // namespace

BufferedNetPtr BufferedNet::makeLoad(ieco::PinId pin, ieco::PointDbu loc, float pin_cap_f,
                                     float req_s, int32_t layer) {
  auto n = std::make_shared<BufferedNet>();
  n->type = BufferedNetType::kLoad;
  n->load_pin = pin;
  n->loc = loc;
  n->layer = layer;
  n->cap_f = std::max(0.0f, pin_cap_f);
  n->required_s = req_s;
  n->fanout = 1;
  return n;
}

BufferedNetPtr BufferedNet::makeWire(ieco::PointDbu from_loc, BufferedNetPtr child,
                                     double res_ohm, double cap_f, int32_t layer) {
  auto n = std::make_shared<BufferedNet>();
  n->type = BufferedNetType::kWire;
  n->loc = from_loc;
  n->layer = layer;
  n->left = std::move(child);
  n->wire_res_ohm = std::max(0.0, res_ohm);
  n->wire_cap_f = std::max(0.0, cap_f);
  const float child_cap = n->left ? n->left->cap_f : 0.0f;
  const float child_req =
      n->left ? n->left->required_s : std::numeric_limits<float>::infinity();
  n->cap_f = child_cap + static_cast<float>(n->wire_cap_f);
  const double elmore = n->wire_res_ohm * (0.5 * n->wire_cap_f + static_cast<double>(child_cap));
  n->required_s =
      std::isfinite(child_req) ? (child_req - static_cast<float>(elmore)) : child_req;
  n->fanout = n->left ? n->left->fanout : 0;
  return n;
}

BufferedNetPtr BufferedNet::makeJunction(ieco::PointDbu loc, BufferedNetPtr lhs,
                                         BufferedNetPtr rhs, int32_t layer) {
  auto n = std::make_shared<BufferedNet>();
  n->type = BufferedNetType::kJunction;
  n->loc = loc;
  n->layer = layer;
  n->left = std::move(lhs);
  n->right = std::move(rhs);
  const float lc = n->left ? n->left->cap_f : 0.0f;
  const float rc = n->right ? n->right->cap_f : 0.0f;
  const float lr = n->left ? n->left->required_s : std::numeric_limits<float>::infinity();
  const float rr = n->right ? n->right->required_s : std::numeric_limits<float>::infinity();
  n->cap_f = lc + rc;
  n->required_s = std::min(lr, rr);
  n->fanout = (n->left ? n->left->fanout : 0) + (n->right ? n->right->fanout : 0);
  return n;
}

BufferedNetPtr BufferedNet::makeBuffer(ieco::MasterId master, ieco::PointDbu loc,
                                       BufferedNetPtr child, float buf_in_cap_f,
                                       float stage_delay_s) {
  auto n = std::make_shared<BufferedNet>();
  n->type = BufferedNetType::kBuffer;
  n->buf_master = master;
  n->loc = loc;
  n->layer = child ? child->layer : 0;
  n->left = std::move(child);
  n->cap_f = std::max(0.0f, buf_in_cap_f);
  const float child_req =
      n->left ? n->left->required_s : std::numeric_limits<float>::infinity();
  n->required_s = std::isfinite(child_req) ? (child_req - stage_delay_s) : child_req;
  n->fanout = 1;  // upstream sees 1 buffer input load
  return n;
}

void BufferedNet::collectLoads(std::vector<ieco::PinId>& out) const {
  if (type == BufferedNetType::kLoad) {
    if (load_pin != ieco::kInvalidId) out.push_back(load_pin);
    return;
  }
  if (left) left->collectLoads(out);
  if (right) right->collectLoads(out);
}

uint32_t BufferedNet::bufferCount() const {
  uint32_t c = (type == BufferedNetType::kBuffer) ? 1u : 0u;
  if (left) c += left->bufferCount();
  if (right) c += right->bufferCount();
  return c;
}

BufferedNetPtr buildBufferedNetTree(ieco::NetId net, const ieco::DesignView& design,
                                    const ieco::TimingView& timing,
                                    const analysis::ParasiticEstimator& parasitics,
                                    const ieco::RoutingView* routing, bool use_gr_routes,
                                    bool fetch_requireds) {
  if (!design.isAttached() || !design.isNetAlive(net)) return nullptr;
  ieco::RouteTree3D rt;
  if (routing && routing->isAttached() && (use_gr_routes || routing->isUsingExactEgr())) {
    rt = routing->netRouteTree(net);
    if (!rt.valid() && routing->isUsingExactEgr()) {
      rt = routing->trialRouteNet(net);
    }
  }
  if (!rt.valid()) {
    rt = parasitics.buildSteinerRoute(net);
  }
  return buildBufferedNetTreeFromRoute(net, rt, design, timing, parasitics, fetch_requireds);
}

BufferedNetPtr buildBufferedNetTreeFromRoute(ieco::NetId net, const ieco::RouteTree3D& rt,
                                             const ieco::DesignView& design,
                                             const ieco::TimingView& timing,
                                             const analysis::ParasiticEstimator& parasitics,
                                             bool fetch_requireds) {
  if (!design.isAttached() || !design.isNetAlive(net)) return nullptr;
  const ieco::PinId drv = design.netDriverPin(net);
  if (drv == ieco::kInvalidId || !design.isPinAlive(drv)) return nullptr;

  std::vector<ieco::PinId> sinks;
  for (ieco::PinId p : design.netPins(net)) {
    if (p != drv && design.isPinAlive(p)) sinks.push_back(p);
  }
  if (sinks.empty()) return nullptr;

  const double dbu_per_m = static_cast<double>(std::max(1, design.dbuPerMicron())) * 1e6;
  const double r_per_m = parasitics.effectiveSignalResOhmPerM();
  const double c_per_m = parasitics.effectiveSignalCapFPerM();
  const ieco::PointDbu drv_loc = design.pinLocation(drv);

  auto makePinLeaf = [&](ieco::PinId sp) -> BufferedNetPtr {
    const float cin =
        timing.isAttached()
            ? std::max(timing.pinInputCap(sp, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                       timing.pinInputCap(sp, ieco::CornerMode::kLate, ieco::RiseFall::kFall))
            : 2e-15f;
    const float req =
        (fetch_requireds && timing.isAttached())
            ? std::min(timing.pinRequired(sp, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                       timing.pinRequired(sp, ieco::CornerMode::kLate, ieco::RiseFall::kFall))
            : std::numeric_limits<float>::infinity();
    auto leaf = BufferedNet::makeLoad(sp, design.pinLocation(sp), cin, req, 0);
    if (timing.isAttached()) {
      const float mslw = timing.pinMaxSlewLimit(sp);
      if (std::isfinite(mslw) && mslw > 0.0f) {
        leaf->max_load_slew_s = mslw;
      }
    }
    return leaf;
  };

  // Fallback star tree when RouteTree3D has no segments (all pins co-located)
  if (!rt.valid()) {
    BufferedNetPtr root = nullptr;
    for (ieco::PinId sp : sinks) {
      const ieco::PointDbu sloc = design.pinLocation(sp);
      const double len_m = (std::abs(double(sloc.x - drv_loc.x)) +
                            std::abs(double(sloc.y - drv_loc.y))) /
                           dbu_per_m;
      auto br = BufferedNet::makeWire(drv_loc, makePinLeaf(sp), len_m * r_per_m, len_m * c_per_m);
      root = root ? BufferedNet::makeJunction(drv_loc, root, br) : br;
    }
    return root;
  }

  struct EdgeRec {
    uint32_t to = 0;
    double r = 0.0;
    double c = 0.0;
  };
  std::vector<std::vector<EdgeRec>> adj;

  // Build deduplicated 3D graph from RouteTree3D
  std::unordered_map<NodeKey3D, uint32_t, NodeKey3DHash> key_to_id;
  std::vector<NodeKey3D> coords;
  auto getNode = [&](int32_t x, int32_t y, int32_t l) -> uint32_t {
    NodeKey3D k{x, y, l};
    auto it = key_to_id.find(k);
    if (it != key_to_id.end()) return it->second;
    const uint32_t id = static_cast<uint32_t>(coords.size());
    key_to_id.emplace(k, id);
    coords.push_back(k);
    adj.emplace_back();
    return id;
  };

  for (const auto& s : rt.segments) {
    const uint32_t u = getNode(s.x1, s.y1, s.layer1);
    const uint32_t v = getNode(s.x2, s.y2, s.layer2);
    if (u == v) continue;
    const double len_m =
        (std::abs(double(s.x2 - s.x1)) + std::abs(double(s.y2 - s.y1))) / dbu_per_m;
    const double via_r = (s.layer1 != s.layer2) ? (5.0 * std::abs(s.layer2 - s.layer1)) : 0.0;
    const double r = len_m * r_per_m + via_r;
    const double c = len_m * c_per_m;
    adj[u].push_back({v, r, c});
    adj[v].push_back({u, r, c});
  }

  const uint32_t n = static_cast<uint32_t>(coords.size());
  if (n == 0) return nullptr;
  if (adj.size() < n) adj.resize(n);

  auto nearestNode = [&](ieco::PointDbu pt) -> uint32_t {
    uint32_t best = 0;
    int64_t best_d = std::numeric_limits<int64_t>::max();
    for (uint32_t i = 0; i < n; ++i) {
      const int64_t d = std::abs(int64_t(coords[i].x) - int64_t(pt.x)) +
                        std::abs(int64_t(coords[i].y) - int64_t(pt.y));
      if (d < best_d || (d == best_d && coords[i].layer < coords[best].layer)) {
        best_d = d;
        best = i;
      }
    }
    return best;
  };

  const uint32_t root_id = nearestNode(drv_loc);
  std::vector<std::vector<ieco::PinId>> node_sinks(n);
  for (ieco::PinId sp : sinks) {
    node_sinks[nearestNode(design.pinLocation(sp))].push_back(sp);
  }

  // Root the spanning tree via BFS from driver node
  std::vector<uint8_t> vis(n, 0);
  std::vector<std::vector<EdgeRec>> children(n);
  std::queue<uint32_t> q;
  vis[root_id] = 1;
  q.push(root_id);
  while (!q.empty()) {
    const uint32_t u = q.front();
    q.pop();
    for (const auto& e : adj[u]) {
      if (!vis[e.to]) {
        vis[e.to] = 1;
        children[u].push_back(e);
        q.push(e.to);
      }
    }
  }

  // Defensive guarantee: connect any disconnected sink-bearing node directly to root
  for (uint32_t i = 0; i < n; ++i) {
    if (!vis[i] && !node_sinks[i].empty()) {
      const double dist_m =
          (std::abs(double(coords[i].x - coords[root_id].x)) +
           std::abs(double(coords[i].y - coords[root_id].y))) /
          dbu_per_m;
      children[root_id].push_back({i, dist_m * r_per_m, dist_m * c_per_m});
      vis[i] = 1;
    }
  }

  // Post-order build of BufferedNet tree
  auto buildSub = [&](auto&& self, uint32_t u) -> BufferedNetPtr {
    const ieco::PointDbu uloc{coords[u].x, coords[u].y};
    std::vector<BufferedNetPtr> branches;
    for (ieco::PinId sp : node_sinks[u]) {
      const ieco::PointDbu sloc = design.pinLocation(sp);
      auto leaf = makePinLeaf(sp);
      const double stub_m =
          (std::abs(double(sloc.x - uloc.x)) + std::abs(double(sloc.y - uloc.y))) / dbu_per_m;
      if (stub_m > 0.0) {
        leaf = BufferedNet::makeWire(uloc, std::move(leaf), stub_m * r_per_m, stub_m * c_per_m,
                                     coords[u].layer);
      }
      branches.push_back(std::move(leaf));
    }
    for (const auto& e : children[u]) {
      auto sub = self(self, e.to);
      if (!sub) continue;
      branches.push_back(BufferedNet::makeWire(uloc, std::move(sub), e.r, e.c, coords[u].layer));
    }
    if (branches.empty()) return nullptr;
    BufferedNetPtr cur = std::move(branches[0]);
    for (size_t i = 1; i < branches.size(); ++i) {
      cur = BufferedNet::makeJunction(uloc, std::move(cur), std::move(branches[i]),
                                      coords[u].layer);
    }
    return cur;
  };

  return buildSub(buildSub, root_id);
}

ieco::BufferTreePlan toBufferTreePlan(ieco::NetId net, const BufferedNetPtr& root) {
  ieco::BufferTreePlan plan;
  plan.net = net;
  if (!root) return plan;

  // Walk BufferedNet recursively: whenever a kBuffer node is encountered, emit a
  // BufferTreeNode whose direct loads are all kLoad leaves reachable without crossing
  // another kBuffer, and whose `children` are the child BufferTreeNode indices!
  auto collectDirect = [&](auto&& self, const BufferedNetPtr& node,
                           std::vector<ieco::PinId>& direct_loads,
                           std::vector<size_t>& child_buf_indices) -> void {
    if (!node) return;
    switch (node->type) {
      case BufferedNetType::kLoad:
        if (node->load_pin != ieco::kInvalidId) direct_loads.push_back(node->load_pin);
        return;
      case BufferedNetType::kWire:
        self(self, node->left, direct_loads, child_buf_indices);
        return;
      case BufferedNetType::kJunction:
        self(self, node->left, direct_loads, child_buf_indices);
        self(self, node->right, direct_loads, child_buf_indices);
        return;
      case BufferedNetType::kBuffer: {
        const size_t my_idx = plan.nodes.size();
        plan.nodes.push_back(ieco::BufferTreeNode{node->buf_master, node->loc, {}, {}});
        std::vector<ieco::PinId> my_loads;
        std::vector<size_t> my_children;
        self(self, node->left, my_loads, my_children);
        plan.nodes[my_idx].loads = std::move(my_loads);
        plan.nodes[my_idx].children = std::move(my_children);
        child_buf_indices.push_back(my_idx);
        return;
      }
    }
  };

  std::vector<ieco::PinId> root_unbuffered_loads;
  std::vector<size_t> root_bufs;
  collectDirect(collectDirect, root, root_unbuffered_loads, root_bufs);
  return plan;
}

}  // namespace ecc_placeopt::opt
