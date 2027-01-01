// SPDX-License-Identifier: MIT
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "FastEgr.hpp"
#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "openroad_steiner.hh"
#include "spef_tree.h"

#include <chrono>

namespace ecc_placeopt::analysis {

double computeOccupancyCouplingCapMultiplier(double chip_track_occ, double local_ovf,
                                             double layer_iso_cap_ratio) {
  const double occ = std::isfinite(chip_track_occ) ? std::clamp(chip_track_occ, 0.0, 1.0) : 0.0;
  const double ovf = (std::isfinite(local_ovf) && local_ovf > 0.0) ? local_ovf : 0.0;
  const double eff_occ = std::min(1.25, occ + std::min(0.60, 0.25 * ovf));
  const double iso_boost =
      std::isfinite(layer_iso_cap_ratio) ? std::clamp(layer_iso_cap_ratio, 1.0, 1.35) : 1.0;
  return 1.0 + std::min(0.65, 0.60 * eff_occ * iso_boost);
}

namespace {

namespace fs = std::filesystem;

void discoverFluteLuts(const std::string& opt_post, const std::string& opt_powv,
                       std::string& out_post, std::string& out_powv) {
  auto validPair = [](const fs::path& dir) -> bool {
    std::error_code ec;
    return fs::is_regular_file(dir / "POST9.dat", ec) &&
           fs::is_regular_file(dir / "POWV9.dat", ec);
  };
  if (!opt_post.empty() && !opt_powv.empty()) {
    std::error_code ec;
    if (fs::is_regular_file(opt_post, ec) && fs::is_regular_file(opt_powv, ec)) {
      out_post = opt_post;
      out_powv = opt_powv;
      return;
    }
  }
  if (const char* env_dir = std::getenv("ECC_PLACEOPT_FLUTE_LUT_DIR"); env_dir && *env_dir) {
    const fs::path d(env_dir);
    if (validPair(d)) {
      out_post = (d / "POST9.dat").string();
      out_powv = (d / "POWV9.dat").string();
      return;
    }
  }
  // Walk ancestors from executable path and current working directory
  std::vector<fs::path> roots;
  std::error_code ec;
  char exe_buf[4096];
  const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
  if (n > 0) {
    exe_buf[n] = '\0';
    roots.push_back(fs::path(exe_buf).parent_path());
  }
  roots.push_back(fs::current_path(ec));
  for (fs::path cur : roots) {
    for (int depth = 0; depth < 8 && !cur.empty(); ++depth) {
      for (const fs::path& cand :
           {cur / "share" / "ecc-placeopt" / "flute" / "lut.ICCAD2015",
            cur / "thirdparty" / "flute" / "lut.ICCAD2015"}) {
        if (validPair(cand)) {
          out_post = (cand / "POST9.dat").string();
          out_powv = (cand / "POWV9.dat").string();
          return;
        }
      }
      const fs::path parent = cur.parent_path();
      if (parent == cur) break;
      cur = parent;
    }
  }
}

/// Append a horizontal segment (x1,y)->(x2,y) on layer `lh`, detouring around any
/// obstacle box that it strictly pierces (choosing the shorter Y detour).
void emitDetouredHSeg(int32_t x1, int32_t x2, int32_t y, int32_t lh, int32_t lv,
                      const std::vector<ieco::BoxDbu>& obstacles,
                      std::vector<ieco::RouteSegment3D>& out, int depth = 0) {
  if (x1 == x2) return;
  if (obstacles.empty() || depth >= 4) {
    out.push_back({x1, y, lh, x2, y, lh});
    return;
  }
  const int32_t xmin = std::min(x1, x2);
  const int32_t xmax = std::max(x1, x2);
  for (const auto& box : obstacles) {
    if (y > box.yl && y < box.yh && xmax > box.xl && xmin < box.xh) {
      // Pierces box horizontally: route up to box.yh or down to box.yl (shorter detour)
      const int64_t up_cost = int64_t(box.yh) - int64_t(y);
      const int64_t dn_cost = int64_t(y) - int64_t(box.yl);
      const int32_t detour_y = (up_cost <= dn_cost) ? box.yh : box.yl;
      const int32_t entry_x = (x1 < x2) ? std::max(x1, box.xl) : std::min(x1, box.xh);
      const int32_t exit_x = (x1 < x2) ? std::min(x2, box.xh) : std::max(x2, box.xl);
      if (entry_x != x1) out.push_back({x1, y, lh, entry_x, y, lh});
      if (lh != lv) out.push_back({entry_x, y, lh, entry_x, y, lv});
      out.push_back({entry_x, y, lv, entry_x, detour_y, lv});
      if (lh != lv) out.push_back({entry_x, detour_y, lv, entry_x, detour_y, lh});
      emitDetouredHSeg(entry_x, exit_x, detour_y, lh, lv, obstacles, out, depth + 1);
      if (lh != lv) out.push_back({exit_x, detour_y, lh, exit_x, detour_y, lv});
      out.push_back({exit_x, detour_y, lv, exit_x, y, lv});
      if (lh != lv) out.push_back({exit_x, y, lv, exit_x, y, lh});
      if (exit_x != x2) emitDetouredHSeg(exit_x, x2, y, lh, lv, obstacles, out, depth + 1);
      return;
    }
  }
  out.push_back({x1, y, lh, x2, y, lh});
}

/// Append a vertical segment (x,y1)->(x,y2) on layer `lv`, detouring around any
/// obstacle box that it strictly pierces (choosing the shorter X detour).
void emitDetouredVSeg(int32_t x, int32_t y1, int32_t y2, int32_t lh, int32_t lv,
                      const std::vector<ieco::BoxDbu>& obstacles,
                      std::vector<ieco::RouteSegment3D>& out, int depth = 0) {
  if (y1 == y2) return;
  if (obstacles.empty() || depth >= 4) {
    out.push_back({x, y1, lv, x, y2, lv});
    return;
  }
  const int32_t ymin = std::min(y1, y2);
  const int32_t ymax = std::max(y1, y2);
  for (const auto& box : obstacles) {
    if (x > box.xl && x < box.xh && ymax > box.yl && ymin < box.yh) {
      const int64_t rt_cost = int64_t(box.xh) - int64_t(x);
      const int64_t lt_cost = int64_t(x) - int64_t(box.xl);
      const int32_t detour_x = (rt_cost <= lt_cost) ? box.xh : box.xl;
      const int32_t entry_y = (y1 < y2) ? std::max(y1, box.yl) : std::min(y1, box.yh);
      const int32_t exit_y = (y1 < y2) ? std::min(y2, box.yh) : std::max(y2, box.yl);
      if (entry_y != y1) out.push_back({x, y1, lv, x, entry_y, lv});
      if (lh != lv) out.push_back({x, entry_y, lv, x, entry_y, lh});
      out.push_back({x, entry_y, lh, detour_x, entry_y, lh});
      if (lh != lv) out.push_back({detour_x, entry_y, lh, detour_x, entry_y, lv});
      emitDetouredVSeg(detour_x, entry_y, exit_y, lh, lv, obstacles, out, depth + 1);
      if (lh != lv) out.push_back({detour_x, exit_y, lv, detour_x, exit_y, lh});
      out.push_back({detour_x, exit_y, lh, x, exit_y, lh});
      if (lh != lv) out.push_back({x, exit_y, lh, x, exit_y, lv});
      if (exit_y != y2) emitDetouredVSeg(x, exit_y, y2, lh, lv, obstacles, out, depth + 1);
      return;
    }
  }
  out.push_back({x, y1, lv, x, y2, lv});
}

struct NodeKey3DLocal {
  int32_t x = 0;
  int32_t y = 0;
  int32_t layer = 0;
  bool operator==(const NodeKey3DLocal& o) const {
    return x == o.x && y == o.y && layer == o.layer;
  }
};

struct NodeKey3DLocalHash {
  size_t operator()(const NodeKey3DLocal& k) const {
    size_t h = static_cast<size_t>(static_cast<uint32_t>(k.x));
    h ^= static_cast<size_t>(static_cast<uint32_t>(k.y)) + 0x9e3779b97f4a7c15ULL + (h << 6) +
         (h >> 2);
    h ^= static_cast<size_t>(static_cast<uint32_t>(k.layer)) + 0x9e3779b97f4a7c15ULL + (h << 6) +
         (h >> 2);
    return h;
  }
};

/// Build a pin-anchored NetRcTree directly from a 3D RouteTree3D using CapTable3DModel
/// for exact GCell-by-GCell wire capacitance and pure cut-via capacitance, while taking metal
/// and via resistance from `res_table` (falling back to CapTable/LEF resistances).
ieco::NetRcTree extractNetRcWithCapTable3D(const ieco::DesignView& design,
                                           const ieco::RouteTree3D& tree,
                                           std::span<const ieco::LayerRcEntry> res_table,
                                           const parasitics::CapTable3DModel& model,
                                           bool is_clock,
                                           double corner_temp_c = 25.0,
                                           int32_t pref_h_layer = -1,
                                           int32_t pref_v_layer = -1,
                                           uint64_t* disconnected_bridges_out = nullptr) {
  ieco::NetRcTree out;
  out.net = tree.net;
  if (!design.isAttached() || !design.isNetAlive(tree.net) || tree.segments.empty() ||
      !model.isLoaded()) {
    return out;
  }

  const double dbu_per_um = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double dbu_per_m = dbu_per_um * 1e6;
  const auto& lef_layers = design.routingLayers();

  auto resolveRes = [&](int32_t layer) -> double {
    // Authoritative temperature-corrected drawn-width metal resistance from `.captbl`
    // takes precedence over legacy JSON fallback (astra_r12_irt_rc §21.2).
    const double mr = model.layerResOhmPerM(
        layer, corner_temp_c, parasitics::ResistanceWidthConvention::kDrawnWidth);
    if (mr > 0.0) return mr;
    if (!res_table.empty()) {
      const size_t idx = static_cast<size_t>(
          std::clamp(layer, 0, static_cast<int32_t>(res_table.size()) - 1));
      if (res_table[idx].res_ohm_per_m > 0.0) return res_table[idx].res_ohm_per_m;
    }
    if (!lef_layers.empty()) {
      const size_t idx = static_cast<size_t>(
          std::clamp(layer, 0, static_cast<int32_t>(lef_layers.size()) - 1));
      if (lef_layers[idx].res_ohm_per_m > 0.0) return lef_layers[idx].res_ohm_per_m;
    }
    return 2.0e6;
  };
  auto resolveViaRes = [&](int32_t lo, int32_t hi) -> double {
    double r = 0.0;
    for (int32_t l = lo; l < hi; ++l) {
      // Authoritative `.captbl` PROCESS_VARIATION VIA resistance takes precedence over
      // sizer JSON fallback (aligns via resistance to CapTable cut-via values).
      double step_r = model.viaResOhm(l, l + 1, corner_temp_c);
      if (step_r <= 0.0 && !res_table.empty()) {
        const size_t idx = static_cast<size_t>(
            std::clamp(l, 0, static_cast<int32_t>(res_table.size()) - 1));
        if (res_table[idx].via_res_ohm > 0.0) step_r = res_table[idx].via_res_ohm;
      }
      if (step_r <= 0.0 && !lef_layers.empty()) {
        const size_t idx = static_cast<size_t>(
            std::clamp(l, 0, static_cast<int32_t>(lef_layers.size()) - 1));
        if (lef_layers[idx].via_res_ohm > 0.0) step_r = lef_layers[idx].via_res_ohm;
      }
      r += (step_r > 0.0) ? step_r : 5.0;
    }
    return r;
  };

  std::unordered_map<NodeKey3DLocal, uint32_t, NodeKey3DLocalHash> key_to_node;
  std::vector<NodeKey3DLocal> node_coords;
  auto getOrAddNode = [&](int32_t x, int32_t y, int32_t layer) -> uint32_t {
    NodeKey3DLocal k{x, y, layer};
    auto it = key_to_node.find(k);
    if (it != key_to_node.end()) return it->second;
    const uint32_t id = static_cast<uint32_t>(node_coords.size());
    key_to_node.emplace(k, id);
    node_coords.push_back(k);
    return id;
  };

  struct RawEdge {
    uint32_t u = 0;
    uint32_t v = 0;
    double r_ohm = 0.0;
    double c_f = 0.0;
  };
  std::vector<RawEdge> raw_edges;
  raw_edges.reserve(tree.segments.size());

  for (const auto& seg : tree.segments) {
    const uint32_t u = getOrAddNode(seg.x1, seg.y1, seg.layer1);
    const uint32_t v = getOrAddNode(seg.x2, seg.y2, seg.layer2);
    if (u == v) continue;
    double r_ohm = 0.0;
    double c_f = 0.0;
    const double len_dbu = static_cast<double>(std::abs(static_cast<int64_t>(seg.x2) - seg.x1)) +
                           static_cast<double>(std::abs(static_cast<int64_t>(seg.y2) - seg.y1));
    if (len_dbu > 0.0) {
      const int32_t wl = std::min(seg.layer1, seg.layer2);
      r_ohm += (len_dbu / dbu_per_m) * resolveRes(wl);
      c_f += model.segmentCapF(wl, seg.x1, seg.y1, seg.x2, seg.y2, dbu_per_um, is_clock);
    }
    if (seg.layer1 != seg.layer2) {
      const int32_t lo = std::min(seg.layer1, seg.layer2);
      const int32_t hi = std::max(seg.layer1, seg.layer2);
      r_ohm += resolveViaRes(lo, hi);
      c_f += model.viaCapF(lo, hi, 1);
    }
    raw_edges.push_back({u, v, r_ohm, c_f});
  }

  const uint32_t num_nodes = static_cast<uint32_t>(node_coords.size());
  if (num_nodes == 0) return out;
  out.node_pins.assign(num_nodes, ieco::kInvalidId);
  out.node_cap_f.assign(num_nodes, 0.0);

  const auto npins = design.netPins(tree.net);
  const ieco::PinId drv = design.netDriverPin(tree.net);
  uint32_t root_node = 0;

  for (ieco::PinId pid : npins) {
    if (!design.isPinAlive(pid)) continue;
    const ieco::PointDbu ploc = design.pinLocation(pid);
    uint32_t best_node = ieco::kInvalidId;
    int64_t best_dist = std::numeric_limits<int64_t>::max();
    int32_t best_layer = std::numeric_limits<int32_t>::max();
    for (uint32_t ni = 0; ni < num_nodes; ++ni) {
      const int64_t dist = std::abs(static_cast<int64_t>(node_coords[ni].x) - ploc.x) +
                           std::abs(static_cast<int64_t>(node_coords[ni].y) - ploc.y);
      if (dist < best_dist || (dist == best_dist && node_coords[ni].layer < best_layer)) {
        best_dist = dist;
        best_layer = node_coords[ni].layer;
        best_node = ni;
      }
    }
    if (best_node == ieco::kInvalidId) continue;
    if (out.node_pins[best_node] == ieco::kInvalidId) {
      out.node_pins[best_node] = pid;
      if (pid == drv) root_node = best_node;
    } else {
      const uint32_t tap_id = static_cast<uint32_t>(out.node_pins.size());
      out.node_pins.push_back(pid);
      out.node_cap_f.push_back(0.0);
      node_coords.push_back(node_coords[best_node]);
      raw_edges.push_back({best_node, tap_id, 0.0, 0.0});
      if (pid == drv) root_node = tap_id;
    }
  }

  const uint32_t total_nodes = static_cast<uint32_t>(out.node_pins.size());
  std::vector<std::vector<size_t>> adj(total_nodes);
  for (size_t ei = 0; ei < raw_edges.size(); ++ei) {
    adj[raw_edges[ei].u].push_back(ei);
    adj[raw_edges[ei].v].push_back(ei);
  }
  std::vector<uint8_t> visited(total_nodes, 0);
  std::queue<uint32_t> q;
  visited[root_node] = 1;
  q.push(root_node);
  out.segments.reserve(raw_edges.size());
  while (!q.empty()) {
    const uint32_t u = q.front();
    q.pop();
    for (size_t ei : adj[u]) {
      const auto& e = raw_edges[ei];
      const uint32_t v = (e.u == u) ? e.v : e.u;
      if (visited[v]) continue;
      visited[v] = 1;
      out.segments.push_back({u, v, e.r_ohm, e.c_f});
      q.push(v);
    }
  }
  // Connect any disconnected pin islands to the nearest already-visited tree vertex
  // via a physical Manhattan stub (layer R + CapTable3D C + via R/C) and traverse
  // the island's internal routed segments via BFS so sibling pins keep their routes.
  for (uint32_t ni = 0; ni < total_nodes; ++ni) {
    if (visited[ni] || out.node_pins[ni] == ieco::kInvalidId) continue;
    uint32_t anchor = root_node;
    int64_t best_dist = std::numeric_limits<int64_t>::max();
    int32_t best_layer_diff = std::numeric_limits<int32_t>::max();
    const auto& cb = node_coords[ni];
    for (uint32_t vi = 0; vi < total_nodes; ++vi) {
      if (!visited[vi]) continue;
      const auto& ca = node_coords[vi];
      const int64_t dist = std::abs(static_cast<int64_t>(cb.x) - ca.x) +
                           std::abs(static_cast<int64_t>(cb.y) - ca.y);
      const int32_t ldiff = std::abs(cb.layer - ca.layer);
      if (dist < best_dist || (dist == best_dist && ldiff < best_layer_diff)) {
        best_dist = dist;
        best_layer_diff = ldiff;
        anchor = vi;
      }
    }
    const auto& ca = node_coords[anchor];
    const int64_t dx = std::abs(static_cast<int64_t>(cb.x) - ca.x);
    const int64_t dy = std::abs(static_cast<int64_t>(cb.y) - ca.y);
    double stub_r = 0.0;
    double stub_c = 0.0;
    auto addViaSpan = [&](int32_t l1, int32_t l2) {
      if (l1 == l2) return;
      const int32_t lo = std::min(l1, l2);
      const int32_t hi = std::max(l1, l2);
      stub_r += resolveViaRes(lo, hi);
      stub_c += model.viaCapF(lo, hi, 1);
    };
    if (dx > 0 && dy > 0) {
      const int32_t fallback_l = std::min(ca.layer, cb.layer);
      const int32_t hl = (pref_h_layer >= 0) ? pref_h_layer : fallback_l;
      const int32_t vl = (pref_v_layer >= 0) ? pref_v_layer : fallback_l;
      stub_r += (static_cast<double>(dx) / dbu_per_m) * resolveRes(hl);
      stub_c += model.segmentCapF(hl, ca.x, ca.y, cb.x, ca.y, dbu_per_um, is_clock);
      stub_r += (static_cast<double>(dy) / dbu_per_m) * resolveRes(vl);
      stub_c += model.segmentCapF(vl, cb.x, ca.y, cb.x, cb.y, dbu_per_um, is_clock);
      addViaSpan(ca.layer, hl);
      addViaSpan(hl, vl);
      addViaSpan(vl, cb.layer);
    } else if (dx > 0 || dy > 0) {
      const int32_t wl = std::min(ca.layer, cb.layer);
      stub_r += (static_cast<double>(dx + dy) / dbu_per_m) * resolveRes(wl);
      stub_c += model.segmentCapF(wl, ca.x, ca.y, cb.x, cb.y, dbu_per_um, is_clock);
      addViaSpan(ca.layer, cb.layer);
    } else if (ca.layer != cb.layer) {
      addViaSpan(ca.layer, cb.layer);
    }
    out.segments.push_back({anchor, ni, stub_r, stub_c});
    if (disconnected_bridges_out) ++(*disconnected_bridges_out);
    visited[ni] = 1;
    q.push(ni);
    while (!q.empty()) {
      const uint32_t u = q.front();
      q.pop();
      for (size_t ei : adj[u]) {
        const auto& e = raw_edges[ei];
        const uint32_t v = (e.u == u) ? e.v : e.u;
        if (visited[v]) continue;
        visited[v] = 1;
        out.segments.push_back({u, v, e.r_ohm, e.c_f});
        q.push(v);
      }
    }
  }
  return out;
}

void applyDrawnResistance(const parasitics::CapTable3DModel& model, double temp_c,
                          std::vector<ieco::LayerRcEntry>& table) {
  for (size_t i = 0; i < table.size(); ++i) {
    const auto layer = static_cast<int32_t>(i);
    const double metal = model.layerResOhmPerM(
        layer, temp_c, parasitics::ResistanceWidthConvention::kDrawnWidth);
    if (metal > 0.0) table[i].res_ohm_per_m = metal;
    if (i + 1 < table.size()) {
      const double via = model.viaResOhm(layer, layer + 1, temp_c);
      if (via > 0.0) table[i].via_res_ohm = via;
    }
  }
}

}  // namespace

std::string RcProvenance::summary() const {
  if (late_source == "spef") return "spef";
  if (fell_back_to_tech_lef) return "tech_lef_fallback";
  return early_source == "same_as_late" ? late_source : late_source + "+early_" + early_source;
}

ParasiticEstimator::ParasiticEstimator(ieco::DesignView& design, ieco::TimingView& timing,
                                       ieco::RoutingView* routing,
                                       ParasiticEstimatorOptions opts)
    : design_(design), timing_(timing), routing_(routing), opts_(std::move(opts)) {
  if (routing_) {
    routing_->setSkipTimingRcExtract(true);
  }
  discoverFluteLuts(opts_.flute_post_lut, opts_.flute_powv_lut, resolved_post_lut_,
                    resolved_powv_lut_);
  // Load the immutable tables once. Geometry and utilization are rebound on refresh.
  auto loadTable = [&](parasitics::CapTable3DModel& model, const std::filesystem::path& path,
                       const char* corner) {
    if (path.empty()) return false;
    std::string cap_err;
    if (model.loadFromFile(path, &cap_err)) return true;
    rc_provenance_.fell_back_to_tech_lef = true;
    const std::string message = std::string("failed to load ") + corner + " CapTable '" +
                                path.string() + "': " + cap_err;
    if (opts_.strict_captbl) throw std::runtime_error("strict_captbl: " + message);
    std::cerr << "[ParasiticEstimator] Warning: " << message << " (using fallback RC)\n";
    return false;
  };
  rc_provenance_.late_captbl_requested = !opts_.captbl_file.empty();
  rc_provenance_.early_captbl_requested = !opts_.early_captbl_file.empty();
  rc_provenance_.late_captbl_loaded = loadTable(captbl_model_, opts_.captbl_file, "late");
  rc_provenance_.early_captbl_loaded = loadTable(early_captbl_model_, opts_.early_captbl_file, "early");
  if (rc_provenance_.early_captbl_loaded) {
    // Keep early/hold RC on its original clustering and shielding assumptions.
    auto early_params = early_captbl_model_.params();
    early_params.open_signal_cluster_gamma = 0.90;
    early_params.signal_local_cluster_floor = 0.0;
    early_params.open_bg_shield_below = 0.0;
    early_params.open_bg_shield_above = 0.0;
    early_params.signal_cluster_gamma = 0.90;
    early_captbl_model_.setParams(early_params);
    // holdCornerSetupOptions reuses the hold table as the alternate late table.
    if (!opts_.hold_setup_placement_rc.empty() && rc_provenance_.late_captbl_loaded) {
      captbl_model_.setParams(early_params);
    }
  }
  setSource(ParasiticsSrc::kNone);
  refreshTechnologyAndObstacles();
}

void ParasiticEstimator::setSource(ParasiticsSrc src) {
  if (src_ == src && src != ParasiticsSrc::kNone) return;
  src_ = src;
  auto& rc = rc_provenance_;
  rc.early_source = "same_as_late";
  if (src == ParasiticsSrc::kSpef) {
    rc.late_source = "spef";
    return;
  }
  if (src == ParasiticsSrc::kGlobalRouting && opts_.gr_setup_use_lef_rc) {
    rc.late_source = "tech_lef_or_default";
  } else if (rc.late_captbl_loaded) {
    rc.late_source = "captbl_3d";
  } else {
    rc.late_source = opts_.layer_rc_override.empty() ? "tech_lef_or_default" : "sizer_layer_rc";
  }
  if (rc.early_captbl_loaded) {
    rc.early_source = opts_.early_captbl_resistance_only ? "captbl_3d_early_res" : "captbl_3d";
  }
}

void ParasiticEstimator::refreshTechnologyAndObstacles() {
  resolved_layer_rc_.clear();
  resolved_early_layer_rc_.clear();
  resolved_gr_layer_rc_.clear();
  resolved_early_gr_layer_rc_.clear();
  trial_gr_cache_.clear();
  has_split_early_rc_ = false;
  has_split_early_gr_rc_ = false;
  macro_obstacles_.clear();
  pref_h_layer_ = 0;
  pref_v_layer_ = 0;
  total_routing_track_length_dbu_ = 0.0;

  if (!design_.isAttached()) return;

  const auto& rlayers = design_.routingLayers();
  const auto core_box = design_.coreBox();
  const double core_w = std::max(0.0, static_cast<double>(core_box.width()));
  const double core_h = std::max(0.0, static_cast<double>(core_box.height()));
  if (core_w > 0.0 && core_h > 0.0 && !rlayers.empty()) {
    const size_t start_layer = (rlayers.size() >= 3u) ? 1u : 0u;
    for (size_t i = start_layer; i < rlayers.size(); ++i) {
      const auto& rl = rlayers[i];
      const int32_t pitch = rl.is_horizontal
                                ? (rl.pitch_y_dbu > 0 ? rl.pitch_y_dbu : rl.pitch_x_dbu)
                                : (rl.pitch_x_dbu > 0 ? rl.pitch_x_dbu : rl.pitch_y_dbu);
      if (pitch <= 0) continue;
      const double p = static_cast<double>(pitch);
      total_routing_track_length_dbu_ +=
          rl.is_horizontal ? ((core_h / p) * core_w) : ((core_w / p) * core_h);
    }
  }
  const double dbu_um = static_cast<double>(std::max(1, design_.dbuPerMicron()));
  const size_t nlayers = std::max({rlayers.size(), opts_.layer_rc_override.size(),
                                   opts_.early_layer_rc_override.size()});
  resolved_layer_rc_.resize(std::max<size_t>(1, nlayers));

  bool found_h = false;
  bool found_v = false;
  double sum_r = 0.0;
  double sum_c = 0.0;
  int cnt_rc = 0;

  std::vector<ieco::LayerRcEntry> lef_only_gr_rc(resolved_layer_rc_.size());
  for (size_t i = 0; i < resolved_layer_rc_.size(); ++i) {
    LefLayerRc lef_rc{0.0, 0.0};
    double via_r = 5.0;
    if (i < rlayers.size()) {
      const auto& rl = rlayers[i];
      const double w_um = (rl.width_dbu > 0) ? (static_cast<double>(rl.width_dbu) / dbu_um) : 0.0;
      if (auto parsed = lefLayerRc(w_um, rl.res_per_sq_ohm, rl.area_cap_pf_per_um2,
                                   rl.edge_cap_pf_per_um)) {
        lef_rc = *parsed;
      }
      if (rl.via_res_ohm > 0.0) via_r = rl.via_res_ohm;
      if (rl.is_horizontal && !found_h) {
        pref_h_layer_ = static_cast<int32_t>(i);
        found_h = true;
      } else if (!rl.is_horizontal && !found_v) {
        pref_v_layer_ = static_cast<int32_t>(i);
        found_v = true;
      }
    }
    LefLayerRc cfg_rc{0.0, 0.0};
    if (i < opts_.layer_rc_override.size()) {
      cfg_rc.resistance_per_meter = opts_.layer_rc_override[i].res_ohm_per_m;
      cfg_rc.capacitance_per_meter = opts_.layer_rc_override[i].cap_f_per_m;
      if (opts_.layer_rc_override[i].via_res_ohm > 0.0) {
        via_r = opts_.layer_rc_override[i].via_res_ohm;
      }
    }
    const LefLayerRc filled = fillMissingLayerRc(cfg_rc, lef_rc);
    resolved_layer_rc_[i].res_ohm_per_m = filled.resistance_per_meter;
    resolved_layer_rc_[i].cap_f_per_m = filled.capacitance_per_meter;
    resolved_layer_rc_[i].via_res_ohm = via_r;
    // Pure Tech LEF metal R/C + resolved via_r (for --gr-setup-use-lef-rc fallback).
    const LefLayerRc lef_fallback =
        fillMissingLayerRc(LefLayerRc{0.0, 0.0},
                           (lef_rc.resistance_per_meter > 0.0 || lef_rc.capacitance_per_meter > 0.0)
                               ? lef_rc
                               : filled);
    lef_only_gr_rc[i].res_ohm_per_m = lef_fallback.resistance_per_meter;
    lef_only_gr_rc[i].cap_f_per_m = lef_fallback.capacitance_per_meter;
    lef_only_gr_rc[i].via_res_ohm = via_r;
    if (filled.resistance_per_meter > 0.0 || filled.capacitance_per_meter > 0.0) {
      sum_r += filled.resistance_per_meter;
      sum_c += filled.capacitance_per_meter;
      ++cnt_rc;
    }
  }

  if (!found_v && resolved_layer_rc_.size() > 1) {
    pref_v_layer_ = (pref_h_layer_ == 0) ? 1 : 0;
  }

  if (cnt_rc > 0) {
    eff_sig_r_per_m_ = sum_r / static_cast<double>(cnt_rc);
    eff_sig_c_per_m_ = sum_c / static_cast<double>(cnt_rc);
  }
  if (opts_.signal_res_ohm_per_m > 0.0) eff_sig_r_per_m_ = opts_.signal_res_ohm_per_m;
  if (opts_.signal_cap_f_per_m > 0.0) eff_sig_c_per_m_ = opts_.signal_cap_f_per_m;

  // Resolve both GR corners before applying scalar placement overrides.
  // A setup-only LEF experiment must not change the implicit Hold table.
  auto fill_gr = [&](auto& table) {
    for (auto& e : table) {
      if (e.res_ohm_per_m <= 0.0) e.res_ohm_per_m = eff_sig_r_per_m_;
      if (e.cap_f_per_m <= 0.0) e.cap_f_per_m = eff_sig_c_per_m_;
    }
  };
  resolved_gr_layer_rc_ = opts_.gr_setup_use_lef_rc ? lef_only_gr_rc : resolved_layer_rc_;
  fill_gr(resolved_gr_layer_rc_);
  // CapTable capacitance is corner-specific even with one library and equal temperatures.
  const bool split_captbl = early_captbl_model_.isLoaded() || captbl_model_.isLoaded();
  has_split_early_gr_rc_ = split_captbl || !opts_.early_layer_rc_override.empty() ||
                           (opts_.gr_setup_use_lef_rc && !opts_.layer_rc_override.empty());
  if (has_split_early_gr_rc_) {
    resolved_early_gr_layer_rc_ = resolved_layer_rc_;
    fill_gr(resolved_early_gr_layer_rc_);
    for (size_t i = 0; i < resolved_early_gr_layer_rc_.size(); ++i) {
      if (i < opts_.early_layer_rc_override.size()) {
        const auto& eo = opts_.early_layer_rc_override[i];
        if (eo.res_ohm_per_m > 0.0) resolved_early_gr_layer_rc_[i].res_ohm_per_m = eo.res_ohm_per_m;
        if (eo.cap_f_per_m > 0.0) resolved_early_gr_layer_rc_[i].cap_f_per_m = eo.cap_f_per_m;
        if (eo.via_res_ohm > 0.0) resolved_early_gr_layer_rc_[i].via_res_ohm = eo.via_res_ohm;
      }
    }
  }

  // Apply scalar override to placement resolved_layer_rc_ entries
  for (auto& e : resolved_layer_rc_) {
    if (opts_.signal_res_ohm_per_m > 0.0) {
      e.res_ohm_per_m = opts_.signal_res_ohm_per_m;
    } else if (e.res_ohm_per_m <= 0.0) {
      e.res_ohm_per_m = eff_sig_r_per_m_;
    }
    if (opts_.signal_cap_f_per_m > 0.0) {
      e.cap_f_per_m = opts_.signal_cap_f_per_m;
    } else if (e.cap_f_per_m <= 0.0) {
      e.cap_f_per_m = eff_sig_c_per_m_;
    }
  }

  if (!opts_.hold_setup_placement_rc.empty()) {
    resolved_layer_rc_ = opts_.hold_setup_placement_rc;
  }

  // Build separate early/hold corner layer RC table when configured (e.g. MIN_m40/Cbest).
  has_split_early_rc_ = split_captbl || !opts_.early_layer_rc_override.empty() ||
                        opts_.early_signal_res_ohm_per_m > 0.0 ||
                        opts_.early_signal_cap_f_per_m > 0.0;
  if (has_split_early_rc_) {
    resolved_early_layer_rc_ = resolved_layer_rc_;
    for (size_t i = 0; i < resolved_early_layer_rc_.size(); ++i) {
      if (i < opts_.early_layer_rc_override.size()) {
        const auto& eo = opts_.early_layer_rc_override[i];
        if (eo.res_ohm_per_m > 0.0) resolved_early_layer_rc_[i].res_ohm_per_m = eo.res_ohm_per_m;
        if (eo.cap_f_per_m > 0.0) resolved_early_layer_rc_[i].cap_f_per_m = eo.cap_f_per_m;
        if (eo.via_res_ohm > 0.0) resolved_early_layer_rc_[i].via_res_ohm = eo.via_res_ohm;
      }
      if (opts_.early_signal_res_ohm_per_m > 0.0) {
        resolved_early_layer_rc_[i].res_ohm_per_m = opts_.early_signal_res_ohm_per_m;
      }
      if (opts_.early_signal_cap_f_per_m > 0.0) {
        resolved_early_layer_rc_[i].cap_f_per_m = opts_.early_signal_cap_f_per_m;
      }
    }
  }

  // Collect fixed macro / placement blockage boxes for blockage-aware detour
  if (opts_.blockage_aware_detour) {
    const uint32_t ni = design_.numInstSlots();
    for (ieco::InstId iid = 0; iid < ni; ++iid) {
      if (!design_.isInstAlive(iid)) continue;
      const ieco::MasterId mid = design_.instMaster(iid);
      if (design_.isInstFixed(iid) && design_.isMasterBlock(mid)) {
        ieco::BoxDbu bb = design_.instBBox(iid);
        const auto h = design_.instHalo(iid);
        bb.xl -= h.left;
        bb.yl -= h.bottom;
        bb.xh += h.right;
        bb.yh += h.top;
        if (bb.valid()) macro_obstacles_.push_back(bb);
      }
    }
    for (const auto& blk : design_.placementBlockages()) {
      if (blk.valid()) macro_obstacles_.push_back(blk);
    }
  }
  // Collect fixed metal rectangles per routing layer (SPECIALNETS PG stripes + routing blockages)
  // for CapTable3D usable-track normalization & solid-metal vertical shielding.
  fixed_metal_rects_by_layer_.assign(rlayers.size(), {});
  if (!rlayers.empty()) {
    auto upperStr = [](std::string_view sv) {
      std::string s(sv);
      for (char& ch : s) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      return s;
    };
    std::unordered_map<std::string, size_t> layer_name_to_idx;
    layer_name_to_idx.reserve(rlayers.size() * 2 + 4);
    for (size_t i = 0; i < rlayers.size(); ++i) {
      layer_name_to_idx[upperStr(rlayers[i].name)] = i;
    }
    for (const auto& layer : ecc_placeopt_native::queryFixedMetalRectsByLayer()) {
      const auto it = layer_name_to_idx.find(upperStr(layer.layer_name));
      if (it == layer_name_to_idx.end()) continue;
      auto& boxes = fixed_metal_rects_by_layer_[it->second];
      boxes.reserve(boxes.size() + layer.rects.size());
      for (const auto& r : layer.rects) {
        const ieco::BoxDbu box{r.lx, r.ly, r.hx, r.hy};
        if (box.valid()) boxes.push_back(box);
      }
    }
  }

  if (captbl_model_.isLoaded() || early_captbl_model_.isLoaded()) {
    std::vector<parasitics::LayerGeometry> lgeom;
    lgeom.reserve(rlayers.size());
    for (const auto& rl : rlayers) {
      parasitics::LayerGeometry lg;
      lg.name = rl.name;
      lg.is_horizontal = rl.is_horizontal;
      lg.width_um = (rl.width_dbu > 0) ? (static_cast<double>(rl.width_dbu) / dbu_um) : 0.0;
      const int32_t pitch = rl.is_horizontal
                                ? (rl.pitch_y_dbu > 0 ? rl.pitch_y_dbu : rl.pitch_x_dbu)
                                : (rl.pitch_x_dbu > 0 ? rl.pitch_x_dbu : rl.pitch_y_dbu);
      lg.pitch_um = (pitch > 0) ? (static_cast<double>(pitch) / dbu_um) : 0.0;
      lgeom.push_back(std::move(lg));
    }
    if (!lgeom.empty()) {
      if (captbl_model_.isLoaded()) captbl_model_.bindLayerGeometry(lgeom);
      if (early_captbl_model_.isLoaded()) early_captbl_model_.bindLayerGeometry(lgeom);
    }
    // Apply temperature-corrected drawn-width metal R + via R independently to early/hold
    // tables while preserving early/hold wire capacitance untouched (astra_r12_irt_rc §§20-21).
    if (early_captbl_model_.isLoaded() && opts_.early_captbl_resistance_only) {
      applyDrawnResistance(early_captbl_model_, opts_.early_temperature_c, resolved_early_layer_rc_);
      applyDrawnResistance(early_captbl_model_, opts_.early_temperature_c, resolved_early_gr_layer_rc_);
    }
  }
  // Never leave CapTable3DModel at an uninitialized u=0.0 vacuum grid when cells/nets or
  // fixed PG stripes already exist in the design: populate immediately from routing (if attached)
  // or live placement + SPECIALNETS metal occupancy.
  if (captbl_model_.isLoaded() || early_captbl_model_.isLoaded()) {
    const bool already_has_grid =
        (captbl_model_.isLoaded() && captbl_model_.hasUtilizationGrid()) ||
        (early_captbl_model_.isLoaded() && early_captbl_model_.hasUtilizationGrid());
    if (!already_has_grid) {
      if (routing_ && routing_->isAttached()) {
        rebuildCapTableUtilGridFromRouting();
      } else {
        rebuildCapTableUtilGridFromPlacement();
      }
    }
  }
}

void ParasiticEstimator::updateCapTableUtilizationGrid(const parasitics::Grid3DUtil& grid) {
  if (captbl_model_.isLoaded()) captbl_model_.updateUtilizationGrid(grid);
  if (early_captbl_model_.isLoaded()) early_captbl_model_.updateUtilizationGrid(grid);
  trial_gr_cache_.clear();
  ++util_grid_epoch_;
}

void ParasiticEstimator::accumulateFixedMetalAndPinAccess(
    const parasitics::Grid3DUtil& grid, std::vector<double>& pg_track_len,
    std::vector<double>& fixed_area_dbu2, std::vector<double>& pin_access_len) const {
  const auto& rlayers = design_.routingLayers();
  const int32_t nl = std::min<int32_t>(grid.num_layers, static_cast<int32_t>(rlayers.size()));
  const int32_t nx = grid.nx;
  const int32_t ny = grid.ny;
  const size_t plane = static_cast<size_t>(ny) * static_cast<size_t>(nx);
  const size_t total = static_cast<size_t>(nl) * plane;
  pg_track_len.assign(total, 0.0);
  fixed_area_dbu2.assign(total, 0.0);
  pin_access_len.assign(total, 0.0);
  if (nl <= 0 || nx <= 0 || ny <= 0) return;

  const double gw =
      static_cast<double>(grid.x_edges_dbu.back() - grid.x_edges_dbu.front()) /
      static_cast<double>(nx);
  const double gh =
      static_cast<double>(grid.y_edges_dbu.back() - grid.y_edges_dbu.front()) /
      static_cast<double>(ny);

  // 1) Fixed SPECIALNETS PG stripes & routing blockages per layer.
  const size_t n_fix_layers = std::min(fixed_metal_rects_by_layer_.size(), static_cast<size_t>(nl));
  for (size_t l = 0; l < n_fix_layers; ++l) {
    const auto& rects = fixed_metal_rects_by_layer_[l];
    if (rects.empty()) continue;
    const auto& rl = rlayers[l];
    const int32_t pitch_i = rl.is_horizontal
                                ? (rl.pitch_y_dbu > 0 ? rl.pitch_y_dbu : rl.pitch_x_dbu)
                                : (rl.pitch_x_dbu > 0 ? rl.pitch_x_dbu : rl.pitch_y_dbu);
    const double pitch =
        (pitch_i > 0) ? static_cast<double>(pitch_i) : std::max(1.0, std::min(gw, gh) / 8.0);
    const double w_nom =
        (rl.width_dbu > 0) ? static_cast<double>(rl.width_dbu) : (0.5 * pitch);
    const double clearance = std::max(0.0, pitch - w_nom);
    const size_t loff = l * plane;
    for (const auto& r : rects) {
      if (!r.valid()) continue;
      const int32_t ga_x = grid.locateX(r.xl);
      const int32_t gb_x = grid.locateX(r.xh);
      const int32_t ga_y = grid.locateY(r.yl);
      const int32_t gb_y = grid.locateY(r.yh);
      const double w_trans = static_cast<double>(rl.is_horizontal ? r.height() : r.width());
      const double blocked_tracks = std::max(w_trans / pitch, (w_trans + clearance) / pitch);
      const double track_per_trans = (w_trans > 0.0) ? (blocked_tracks / w_trans) : 0.0;
      for (int32_t gy = ga_y; gy <= gb_y; ++gy) {
        const int32_t oy0 = std::max(r.yl, grid.y_edges_dbu[static_cast<size_t>(gy)]);
        const int32_t oy1 = std::min(r.yh, grid.y_edges_dbu[static_cast<size_t>(gy + 1)]);
        if (oy1 <= oy0) continue;
        for (int32_t gx = ga_x; gx <= gb_x; ++gx) {
          const int32_t ox0 = std::max(r.xl, grid.x_edges_dbu[static_cast<size_t>(gx)]);
          const int32_t ox1 = std::min(r.xh, grid.x_edges_dbu[static_cast<size_t>(gx + 1)]);
          if (ox1 <= ox0) continue;
          const double dx = static_cast<double>(ox1 - ox0);
          const double dy = static_cast<double>(oy1 - oy0);
          const size_t idx = loff + static_cast<size_t>(gy) * static_cast<size_t>(nx) +
                             static_cast<size_t>(gx);
          fixed_area_dbu2[idx] += dx * dy;
          const double ov_trans = rl.is_horizontal ? dy : dx;
          const double ov_along = rl.is_horizontal ? dx : dy;
          pg_track_len[idx] += (ov_trans * track_per_trans) * ov_along;
        }
      }
    }
  }

  // 2) Stdcell pin-access local track occupancy on the first signal routing layer above M1.
  const int32_t access_layer = (nl >= 2) ? 1 : 0;
  const auto& arl = rlayers[static_cast<size_t>(access_layer)];
  const int32_t apitch_i = arl.is_horizontal
                               ? (arl.pitch_y_dbu > 0 ? arl.pitch_y_dbu : arl.pitch_x_dbu)
                               : (arl.pitch_x_dbu > 0 ? arl.pitch_x_dbu : arl.pitch_y_dbu);
  const double apitch =
      (apitch_i > 0) ? static_cast<double>(apitch_i) : std::max(1.0, std::min(gw, gh) / 8.0);
  const double stub_len = 1.5 * apitch;
  const size_t aoff = static_cast<size_t>(access_layer) * plane;
  const uint32_t np = design_.numPinSlots();
  for (ieco::PinId pid = 0; pid < np; ++pid) {
    if (!design_.isPinAlive(pid) || design_.pinIsIoPort(pid)) continue;
    if (design_.pinNet(pid) == ieco::kInvalidId) continue;
    const ieco::PointDbu loc = design_.pinLocation(pid);
    const int32_t gx = grid.locateX(loc.x);
    const int32_t gy = grid.locateY(loc.y);
    pin_access_len[aoff + static_cast<size_t>(gy) * static_cast<size_t>(nx) +
                   static_cast<size_t>(gx)] += stub_len;
  }
}

bool ParasiticEstimator::rebuildCapTableUtilGridFromPlacement() {
  if (!design_.isAttached()) return false;
  if (!captbl_model_.isLoaded() && !early_captbl_model_.isLoaded()) return false;
  const auto& rlayers = design_.routingLayers();
  const int32_t nl = static_cast<int32_t>(rlayers.size());
  if (nl <= 0) return false;

  ieco::BoxDbu box = design_.dieBox();
  if (box.width() <= 0 || box.height() <= 0) box = design_.coreBox();
  if (box.width() <= 0 || box.height() <= 0) return false;

  const int32_t row_h = std::max<int32_t>(1, design_.rowHeightDbu());
  const int32_t target_cell = std::max<int32_t>(row_h * 12, 1);
  const int32_t nx = std::clamp<int32_t>(box.width() / target_cell, 4, 32);
  const int32_t ny = std::clamp<int32_t>(box.height() / target_cell, 4, 32);
  auto grid = parasitics::Grid3DUtil::makeUniform(nl, box.xl, box.yl, box.xh, box.yh, nx, ny, 0.0f);
  if (grid.empty()) return false;

  const double gw = static_cast<double>(box.width()) / static_cast<double>(nx);
  const double gh = static_cast<double>(box.height()) / static_cast<double>(ny);
  const double gcell_area = std::max(1.0, gw * gh);
  std::vector<double> gcell_cap_len(static_cast<size_t>(nl), 1.0);
  std::vector<int32_t> h_layers;
  std::vector<int32_t> v_layers;
  for (int32_t l = 0; l < nl; ++l) {
    const auto& rl = rlayers[static_cast<size_t>(l)];
    const int32_t pitch = rl.is_horizontal
                              ? (rl.pitch_y_dbu > 0 ? rl.pitch_y_dbu : rl.pitch_x_dbu)
                              : (rl.pitch_x_dbu > 0 ? rl.pitch_x_dbu : rl.pitch_y_dbu);
    const double p = (pitch > 0) ? static_cast<double>(pitch) : std::max(1.0, std::min(gw, gh) / 8.0);
    const double tracks = std::max(1.0, (rl.is_horizontal ? gh : gw) / p);
    gcell_cap_len[static_cast<size_t>(l)] = tracks * (rl.is_horizontal ? gw : gh);
    if (l >= 1 || nl <= 2) {
      if (rl.is_horizontal) {
        h_layers.push_back(l);
      } else {
        v_layers.push_back(l);
      }
    }
  }
  if (h_layers.empty()) h_layers.push_back(std::clamp(pref_h_layer_, 0, nl - 1));
  if (v_layers.empty()) v_layers.push_back(std::clamp(pref_v_layer_, 0, nl - 1));

  const size_t plane = static_cast<size_t>(ny) * static_cast<size_t>(nx);
  std::vector<double> demand(static_cast<size_t>(nl) * plane, 0.0);
  std::vector<double> pg_track_len;
  std::vector<double> fixed_area_dbu2;
  std::vector<double> pin_access_len;
  accumulateFixedMetalAndPinAccess(grid, pg_track_len, fixed_area_dbu2, pin_access_len);

  // Distribute Steiner-corrected HPWL of all alive nets across the GCells in each net's bbox.
  const double inv_nh = 1.0 / static_cast<double>(h_layers.size());
  const double inv_nv = 1.0 / static_cast<double>(v_layers.size());
  const double min_local_wl = std::max(1.0, static_cast<double>(row_h));
  const uint32_t nn = design_.numNetSlots();
  for (ieco::NetId nid = 0; nid < nn; ++nid) {
    if (!design_.isNetAlive(nid)) continue;
    const auto pins = design_.netPins(nid);
    if (pins.size() < 2) continue;
    int32_t x0 = std::numeric_limits<int32_t>::max();
    int32_t y0 = std::numeric_limits<int32_t>::max();
    int32_t x1 = std::numeric_limits<int32_t>::min();
    int32_t y1 = std::numeric_limits<int32_t>::min();
    uint32_t alive_p = 0;
    for (ieco::PinId pid : pins) {
      if (!design_.isPinAlive(pid)) continue;
      const ieco::PointDbu p = design_.pinLocation(pid);
      x0 = std::min(x0, p.x);
      y0 = std::min(y0, p.y);
      x1 = std::max(x1, p.x);
      y1 = std::max(y1, p.y);
      ++alive_p;
    }
    if (alive_p < 2) continue;
    const double sf = 1.0 + 0.05 * static_cast<double>(std::clamp<int>(static_cast<int>(alive_p) - 3, 0, 17));
    const double dx = static_cast<double>(x1 - x0);
    const double dy = static_cast<double>(y1 - y0);
    const double wl_h = std::max(dx * sf, (dx == 0.0 && dy == 0.0) ? min_local_wl : 0.0);
    const double wl_v = std::max(dy * sf, (dx == 0.0 && dy == 0.0) ? min_local_wl : 0.0);
    const int32_t ga_x = grid.locateX(x0);
    const int32_t gb_x = grid.locateX(x1);
    const int32_t ga_y = grid.locateY(y0);
    const int32_t gb_y = grid.locateY(y1);
    const double n_cells = static_cast<double>((gb_x - ga_x + 1) * (gb_y - ga_y + 1));
    const double per_cell_h = (wl_h * inv_nh) / std::max(1.0, n_cells);
    const double per_cell_v = (wl_v * inv_nv) / std::max(1.0, n_cells);
    for (int32_t gy = ga_y; gy <= gb_y; ++gy) {
      const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(nx);
      for (int32_t gx = ga_x; gx <= gb_x; ++gx) {
        const size_t cell = row_off + static_cast<size_t>(gx);
        if (per_cell_h > 0.0) {
          for (int32_t hl : h_layers) demand[static_cast<size_t>(hl) * plane + cell] += per_cell_h;
        }
        if (per_cell_v > 0.0) {
          for (int32_t vl : v_layers) demand[static_cast<size_t>(vl) * plane + cell] += per_cell_v;
        }
      }
    }
  }

  grid.fixed_area_frac.assign(static_cast<size_t>(nl) * plane, 0.0f);
  for (int32_t l = 0; l < nl; ++l) {
    const double cap = std::max(1.0, gcell_cap_len[static_cast<size_t>(l)]);
    const size_t loff = static_cast<size_t>(l) * plane;
    for (size_t i = 0; i < plane; ++i) {
      const size_t idx = loff + i;
      const double pg = std::min(pg_track_len[idx], 0.90 * cap);
      const double sig = demand[idx] + pin_access_len[idx];
      const double usable = std::max(0.10 * cap, cap - pg);
      const double u_tot = (sig + pg) / cap;
      const double u_use = sig / usable;
      grid.util[idx] = static_cast<float>(std::clamp(std::max(u_tot, u_use), 0.0, 1.0));
      grid.fixed_area_frac[idx] =
          static_cast<float>(std::clamp(fixed_area_dbu2[idx] / gcell_area, 0.0, 0.95));
    }
  }
  updateCapTableUtilizationGrid(grid);
  return true;
}

bool ParasiticEstimator::rebuildCapTableUtilGridFromRouting() {
  if (!design_.isAttached() || !routing_ || !routing_->isAttached()) return false;
  if (!captbl_model_.isLoaded() && !early_captbl_model_.isLoaded()) return false;
  const auto& rlayers = design_.routingLayers();
  const int32_t nl = static_cast<int32_t>(rlayers.size());
  const int32_t nx = static_cast<int32_t>(std::max<uint32_t>(1u, routing_->gridSizeX()));
  const int32_t ny = static_cast<int32_t>(std::max<uint32_t>(1u, routing_->gridSizeY()));
  if (nl <= 0) return false;

  ieco::BoxDbu box = design_.dieBox();
  if (box.width() <= 0 || box.height() <= 0) box = design_.coreBox();
  if (box.width() <= 0 || box.height() <= 0) return false;

  auto grid = parasitics::Grid3DUtil::makeUniform(nl, box.xl, box.yl, box.xh, box.yh, nx, ny, 0.0f);
  if (grid.empty()) return false;

  const double gw = static_cast<double>(box.width()) / static_cast<double>(nx);
  const double gh = static_cast<double>(box.height()) / static_cast<double>(ny);
  const double gcell_area = std::max(1.0, gw * gh);
  std::vector<double> gcell_cap_len(static_cast<size_t>(nl), 1.0);
  for (int32_t l = 0; l < nl; ++l) {
    const auto& rl = rlayers[static_cast<size_t>(l)];
    const int32_t pitch = rl.is_horizontal
                              ? (rl.pitch_y_dbu > 0 ? rl.pitch_y_dbu : rl.pitch_x_dbu)
                              : (rl.pitch_x_dbu > 0 ? rl.pitch_x_dbu : rl.pitch_y_dbu);
    const double p = (pitch > 0) ? static_cast<double>(pitch) : std::max(1.0, std::min(gw, gh) / 8.0);
    const double tracks = std::max(1.0, (rl.is_horizontal ? gh : gw) / p);
    gcell_cap_len[static_cast<size_t>(l)] = tracks * (rl.is_horizontal ? gw : gh);
  }

  const size_t plane = static_cast<size_t>(ny) * static_cast<size_t>(nx);
  std::vector<double> demand(static_cast<size_t>(nl) * plane, 0.0);
  std::vector<double> pg_track_len;
  std::vector<double> fixed_area_dbu2;
  std::vector<double> pin_access_len;
  accumulateFixedMetalAndPinAccess(grid, pg_track_len, fixed_area_dbu2, pin_access_len);

  const uint32_t nn = design_.numNetSlots();
  for (ieco::NetId nid = 0; nid < nn; ++nid) {
    if (!design_.isNetAlive(nid)) continue;
    const ieco::RouteTree3D rt = routing_->netRouteTree(nid);
    if (!rt.valid()) continue;
    for (const auto& seg : rt.segments) {
      if (seg.layer1 != seg.layer2) continue;
      const int32_t l = std::clamp(seg.layer1, 0, nl - 1);
      const size_t loff = static_cast<size_t>(l) * plane;
      if (seg.y1 == seg.y2 && seg.x1 != seg.x2) {
        const int32_t gy = grid.locateY(seg.y1);
        const int32_t xa = std::min(seg.x1, seg.x2);
        const int32_t xb = std::max(seg.x1, seg.x2);
        const int32_t ga = grid.locateX(xa);
        const int32_t gb = grid.locateX(xb);
        for (int32_t gx = ga; gx <= gb; ++gx) {
          const int32_t lo = (gx == ga) ? xa : std::max(xa, grid.x_edges_dbu[static_cast<size_t>(gx)]);
          const int32_t hi = (gx == gb) ? xb : std::min(xb, grid.x_edges_dbu[static_cast<size_t>(gx + 1)]);
          if (hi > lo) {
            demand[loff + static_cast<size_t>(gy) * static_cast<size_t>(nx) + static_cast<size_t>(gx)] +=
                static_cast<double>(hi - lo);
          }
        }
      } else if (seg.x1 == seg.x2 && seg.y1 != seg.y2) {
        const int32_t gx = grid.locateX(seg.x1);
        const int32_t ya = std::min(seg.y1, seg.y2);
        const int32_t yb = std::max(seg.y1, seg.y2);
        const int32_t ga = grid.locateY(ya);
        const int32_t gb = grid.locateY(yb);
        for (int32_t gy = ga; gy <= gb; ++gy) {
          const int32_t lo = (gy == ga) ? ya : std::max(ya, grid.y_edges_dbu[static_cast<size_t>(gy)]);
          const int32_t hi = (gy == gb) ? yb : std::min(yb, grid.y_edges_dbu[static_cast<size_t>(gy + 1)]);
          if (hi > lo) {
            demand[loff + static_cast<size_t>(gy) * static_cast<size_t>(nx) + static_cast<size_t>(gx)] +=
                static_cast<double>(hi - lo);
          }
        }
      }
    }
  }

  grid.fixed_area_frac.assign(static_cast<size_t>(nl) * plane, 0.0f);
  for (int32_t l = 0; l < nl; ++l) {
    const double cap = std::max(1.0, gcell_cap_len[static_cast<size_t>(l)]);
    const size_t loff = static_cast<size_t>(l) * plane;
    for (size_t i = 0; i < plane; ++i) {
      const size_t idx = loff + i;
      const double pg = std::min(pg_track_len[idx], 0.90 * cap);
      const double sig = demand[idx] + pin_access_len[idx];
      const double usable = std::max(0.10 * cap, cap - pg);
      const double u_tot = (sig + pg) / cap;
      const double u_use = sig / usable;
      grid.util[idx] = static_cast<float>(std::clamp(std::max(u_tot, u_use), 0.0, 1.0));
      grid.fixed_area_frac[idx] =
          static_cast<float>(std::clamp(fixed_area_dbu2[idx] / gcell_area, 0.0, 0.95));
    }
  }
  updateCapTableUtilizationGrid(grid);
  return true;
}

ieco::RouteTree3D ParasiticEstimator::buildSteinerRoute(ieco::NetId net) const {
  ieco::RouteTree3D rt;
  rt.net = net;
  if (!design_.isAttached() || !design_.isNetAlive(net)) return rt;

  const auto pins = design_.netPins(net);
  if (pins.size() < 2) return rt;

  const ieco::PinId drv = design_.netDriverPin(net);
  std::vector<int> xs;
  std::vector<int> ys;
  xs.reserve(pins.size());
  ys.reserve(pins.size());
  std::unordered_map<uint64_t, int> coord_to_idx;
  coord_to_idx.reserve(pins.size() * 2);
  int drv_idx = 0;

  for (ieco::PinId p : pins) {
    if (!design_.isPinAlive(p)) continue;
    const ieco::PointDbu loc = design_.pinLocation(p);
    const uint64_t key =
        (static_cast<uint64_t>(static_cast<uint32_t>(loc.x)) << 32) |
        static_cast<uint32_t>(loc.y);
    auto it = coord_to_idx.find(key);
    if (it != coord_to_idx.end()) {
      if (p == drv) drv_idx = it->second;
      continue;
    }
    const int idx = static_cast<int>(xs.size());
    coord_to_idx.emplace(key, idx);
    if (p == drv) drv_idx = idx;
    xs.push_back(loc.x);
    ys.push_back(loc.y);
  }

  if (xs.size() < 2) return rt;

  const int32_t lh = pref_h_layer_;
  const int32_t lv = pref_v_layer_;
  const std::vector<ieco::BoxDbu>& obs =
      opts_.blockage_aware_detour ? macro_obstacles_ : std::vector<ieco::BoxDbu>{};

  if (xs.size() == 2) {
    const int32_t x1 = xs[0], y1 = ys[0];
    const int32_t x2 = xs[1], y2 = ys[1];
    emitDetouredHSeg(x1, x2, y1, lh, lv, obs, rt.segments);
    if (x1 != x2 && y1 != y2 && lh != lv) {
      rt.segments.push_back({x2, y1, lh, x2, y1, lv});
    }
    emitDetouredVSeg(x2, y1, y2, lh, lv, obs, rt.segments);
    return rt;
  }

  // O(N log N) spatial-stripe fishbone backbone for high-fanout nets (>256 unique pin coords)
  // so massive reset/broadcast/scan nets NEVER stall O(N^3) FLUTE local_refinement!
  if (xs.size() > 256) {
    const int32_t stripe_h = std::max(1, design_.rowHeightDbu() * 4);
    std::vector<int> order(xs.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const int sa = ys[a] / stripe_h;
      const int sb = ys[b] / stripe_h;
      if (sa != sb) return sa < sb;
      return (sa & 1) ? (xs[a] > xs[b]) : (xs[a] < xs[b]);
    });
    auto emitEdge = [&](int32_t x1, int32_t y1, int32_t x2, int32_t y2) {
      if (x1 == x2 && y1 == y2) return;
      if (y1 == y2) {
        rt.segments.push_back({x1, y1, lh, x2, y2, lh});
      } else if (x1 == x2) {
        if (lh != lv) rt.segments.push_back({x1, y1, lh, x1, y1, lv});
        rt.segments.push_back({x1, y1, lv, x2, y2, lv});
        if (lh != lv) rt.segments.push_back({x2, y2, lv, x2, y2, lh});
      } else {
        rt.segments.push_back({x1, y1, lh, x2, y1, lh});
        if (lh != lv) rt.segments.push_back({x2, y1, lh, x2, y1, lv});
        rt.segments.push_back({x2, y1, lv, x2, y2, lv});
        if (lh != lv) rt.segments.push_back({x2, y2, lv, x2, y2, lh});
      }
    };
    const int32_t dx = xs[drv_idx];
    const int32_t dy = ys[drv_idx];
    int32_t prev_spine_x = dx;
    int32_t prev_spine_y = dy;
    size_t i = 0;
    while (i < order.size()) {
      const int cur_stripe = ys[order[i]] / stripe_h;
      size_t j = i + 1;
      while (j < order.size() && (ys[order[j]] / stripe_h) == cur_stripe) ++j;
      // Find pin in this stripe closest in X to driver X as stripe anchor
      int anchor = order[i];
      int32_t best_dx = std::abs(xs[anchor] - dx);
      for (size_t k = i; k < j; ++k) {
        const int idx = order[k];
        const int32_t d = std::abs(xs[idx] - dx);
        if (d < best_dx) {
          best_dx = d;
          anchor = idx;
        }
        if (k > i) emitEdge(xs[order[k - 1]], ys[order[k - 1]], xs[idx], ys[idx]);
      }
      emitEdge(prev_spine_x, prev_spine_y, xs[anchor], ys[anchor]);
      prev_spine_x = xs[anchor];
      prev_spine_y = ys[anchor];
      i = j;
    }
    return rt;
  }

  rebuffer::openroad::Tree tree;
  // Use exact O(1) FLUTE LUT ONLY for d <= 9 (kMaxLutDegree): never enters
  // flutes_medium_degree / v_merge_tree / local_refinement (which can infinite-loop
  // on collinear GP coordinates). For 10..256 use acyclic Prim-Dijkstra (alpha=0.3).
  if (xs.size() <= 9 && !resolved_post_lut_.empty() && !resolved_powv_lut_.empty()) {
    tree = rebuffer::openroad::sttTree(xs, ys, drv_idx, opts_.pd_alpha, nullptr,
                                       resolved_post_lut_, resolved_powv_lut_);
  } else {
    const float alpha = (opts_.pd_alpha > 0.0f) ? opts_.pd_alpha : 0.3f;
    tree = rebuffer::openroad::pdr::primDijkstra(xs, ys, drv_idx, alpha);
  }

  for (int i = 0; i < tree.branchCount(); ++i) {
    const auto& br = tree.branch[static_cast<size_t>(i)];
    if (br.n == i || br.n < 0 || br.n >= tree.branchCount()) continue;
    const auto& nb = tree.branch[static_cast<size_t>(br.n)];
    if (br.x == nb.x && br.y == nb.y) continue;
    if (br.y == nb.y) {
      emitDetouredHSeg(br.x, nb.x, br.y, lh, lv, obs, rt.segments);
    } else if (br.x == nb.x) {
      if (lh != lv) rt.segments.push_back({br.x, br.y, lh, br.x, br.y, lv});
      emitDetouredVSeg(br.x, br.y, nb.y, lh, lv, obs, rt.segments);
      if (lh != lv) rt.segments.push_back({nb.x, nb.y, lv, nb.x, nb.y, lh});
    } else {
      emitDetouredHSeg(br.x, nb.x, br.y, lh, lv, obs, rt.segments);
      if (lh != lv) rt.segments.push_back({nb.x, br.y, lh, nb.x, br.y, lv});
      emitDetouredVSeg(nb.x, br.y, nb.y, lh, lv, obs, rt.segments);
      if (lh != lv) rt.segments.push_back({nb.x, nb.y, lv, nb.x, nb.y, lh});
    }
  }
  return rt;
}

std::pair<double, double> ParasiticEstimator::sumTreeRc(const ieco::NetRcTree& tree) {
  double sum_r = 0.0;
  double sum_c = 0.0;
  for (const auto& s : tree.segments) {
    sum_r += std::max(0.0, s.resistance_ohm);
    sum_c += std::max(0.0, s.capacitance_f);
  }
  for (double c : tree.node_cap_f) {
    sum_c += std::max(0.0, c);
  }
  return {sum_r, sum_c};
}

ieco::NetRcTree ParasiticEstimator::computeScaledPlacementRc(
    const ieco::RouteTree3D& rt, std::span<const ieco::LayerRcEntry> base_table,
    bool apply_spef_scale, ieco::CornerMode corner) const {
  // SPEF calibration and edits must use the same unscaled clock model. Unless
  // both dedicated clock values are supplied, keep the per-layer corner RC.
  const auto net = rt.net;
  std::vector<ieco::LayerRcEntry> clock_table;
  if (design_.isClockNet(net) && opts_.clock_res_ohm_per_m > 0.0 &&
      opts_.clock_cap_f_per_m > 0.0) {
    clock_table.assign(base_table.begin(), base_table.end());
    for (auto& e : clock_table) {
      e.res_ohm_per_m = opts_.clock_res_ohm_per_m;
      e.cap_f_per_m = opts_.clock_cap_f_per_m;
    }
    base_table = clock_table;
  }

  // Explicit `--captbl` takes precedence over scalar placement_wire_rc cap on the LATE/setup
  // corner only; EARLY/hold corner NEVER uses setup `captbl_model_` unless `--early-captbl`
  // is explicitly provided (astra_rc_m3 §4.4: prevents Cworst->Cbest hold overestimation!).
  const bool is_clk = design_.isClockNet(net);
  const bool early_use_captbl_cap =
      early_captbl_model_.isLoaded() && !opts_.early_captbl_resistance_only;
  // An alternate setup corner follows hold precedence even for clock nets.
  const bool late_use_captbl = captbl_model_.isLoaded() &&
      (clock_table.empty() || !opts_.hold_setup_placement_rc.empty());
  const parasitics::CapTable3DModel* active_cap =
      (corner == ieco::CornerMode::kEarly)
          ? (early_use_captbl_cap ? &early_captbl_model_ : nullptr)
          : (late_use_captbl ? &captbl_model_ : nullptr);
  const double corner_temp_c =
      (corner == ieco::CornerMode::kEarly) ? opts_.early_temperature_c : opts_.late_temperature_c;

  ieco::NetRcTree rc =
      active_cap
          ? extractNetRcWithCapTable3D(design_, rt, base_table, *active_cap, is_clk, corner_temp_c,
                                       pref_h_layer_, pref_v_layer_, &disconnected_island_bridges_)
          : ieco::extractNetRcFromSegments(design_, rt, base_table);
  if (apply_spef_scale) {
    const auto scale = spefScaleForNet(net, corner);
    if (scale.valid) {
      const double rs = scale.r_scale;
      const double cs = scale.c_scale;
      for (auto& seg : rc.segments) {
        seg.resistance_ohm *= rs;
        seg.capacitance_f *= cs;
      }
      for (double& nc : rc.node_cap_f) {
        nc *= cs;
      }
    }
  }
  return rc;
}

bool ParasiticEstimator::isUltraHighFanoutNet(ieco::NetId net) const {
  if (opts_.max_detailed_rc_fanout == 0) return false;
  if (!design_.isAttached() || !design_.isNetAlive(net)) return false;
  const auto pins = design_.netPins(net);
  if (pins.size() <= opts_.max_detailed_rc_fanout) return false;
  uint32_t alive = 0;
  for (ieco::PinId pid : pins) {
    if (design_.isPinAlive(pid) && ++alive > opts_.max_detailed_rc_fanout) {
      return true;
    }
  }
  return false;
}

ieco::NetRcTree ParasiticEstimator::buildBoundedStarRcTree(ieco::NetId net,
                                                           ieco::CornerMode corner,
                                                           bool apply_spef_scale) const {
  ieco::NetRcTree rc;
  rc.net = net;
  if (!design_.isAttached() || !design_.isNetAlive(net)) return rc;

  const auto pins = design_.netPins(net);
  if (pins.size() < 2) return rc;

  ieco::PinId drv = design_.netDriverPin(net);
  if (drv != ieco::kInvalidId && !design_.isPinAlive(drv)) {
    drv = ieco::kInvalidId;
  }

  std::vector<std::pair<ieco::PinId, ieco::PointDbu>> sinks;
  sinks.reserve(pins.size());
  ieco::PointDbu drv_loc{0, 0};
  int32_t min_x = std::numeric_limits<int32_t>::max();
  int32_t min_y = std::numeric_limits<int32_t>::max();
  int32_t max_x = std::numeric_limits<int32_t>::min();
  int32_t max_y = std::numeric_limits<int32_t>::min();

  for (ieco::PinId pid : pins) {
    if (!design_.isPinAlive(pid)) continue;
    const ieco::PointDbu loc = design_.pinLocation(pid);
    min_x = std::min(min_x, loc.x);
    min_y = std::min(min_y, loc.y);
    max_x = std::max(max_x, loc.x);
    max_y = std::max(max_y, loc.y);
    if (drv == ieco::kInvalidId) {
      drv = pid;
      drv_loc = loc;
    } else if (pid == drv) {
      drv_loc = loc;
    } else {
      sinks.emplace_back(pid, loc);
    }
  }
  if (drv == ieco::kInvalidId || sinks.empty()) return rc;

  const double dbu = std::max(1.0, static_cast<double>(design_.dbuPerMicron()));
  const double dbu_to_m = 1e-6 / dbu;
  const double dx_m =
      static_cast<double>(static_cast<int64_t>(max_x) - static_cast<int64_t>(min_x)) * dbu_to_m;
  const double dy_m =
      static_cast<double>(static_cast<int64_t>(max_y) - static_cast<int64_t>(min_y)) * dbu_to_m;
  const double hpwl_m = std::max(0.0, dx_m + dy_m);
  const double hub_x = 0.5 * (static_cast<double>(min_x) + static_cast<double>(max_x));
  const double hub_y = 0.5 * (static_cast<double>(min_y) + static_cast<double>(max_y));

  double r_per_m = 0.0;
  double c_per_m = 0.0;
  if (design_.isClockNet(net) && opts_.clock_res_ohm_per_m > 0.0 &&
      opts_.clock_cap_f_per_m > 0.0) {
    r_per_m = opts_.clock_res_ohm_per_m;
    c_per_m = opts_.clock_cap_f_per_m;
  } else if (corner == ieco::CornerMode::kEarly) {
    r_per_m = effectiveEarlySignalResOhmPerM();
    c_per_m = effectiveEarlySignalCapFPerM();
  } else {
    r_per_m = eff_sig_r_per_m_;
    c_per_m = eff_sig_c_per_m_;
  }
  r_per_m = std::max(1e-6, r_per_m);
  c_per_m = std::max(0.0, c_per_m);

  if (apply_spef_scale) {
    const auto scale = spefScaleForNet(net, corner);
    if (scale.valid) {
      r_per_m *= scale.r_scale;
      c_per_m *= scale.c_scale;
    }
  }

  // Depth-2 bounded star RC (driver -> hub -> sink_i): preserves physically accurate
  // 2D rectilinear Steiner wire capacitance (HPWL + 0.76 * sqrt(S * dx * dy)) and
  // realistic effective wire resistance in O(P) time with max RC depth = 2.
  const double steiner_len_m =
      hpwl_m + 0.76 * std::sqrt(static_cast<double>(sinks.size()) * dx_m * dy_m);
  const double c_total = steiner_len_m * c_per_m;
  const double drv_hub_m =
      (std::abs(static_cast<double>(drv_loc.x) - hub_x) +
       std::abs(static_cast<double>(drv_loc.y) - hub_y)) * dbu_to_m;
  const double trunk_len_m =
      (hpwl_m > 0.0) ? std::clamp(drv_hub_m, 0.25 * hpwl_m, 0.5 * hpwl_m) : 0.0;
  const double r_trunk = std::max(1e-3, trunk_len_m * r_per_m);
  const double c_trunk = 0.5 * c_total;
  const double c_branch = (0.5 * c_total) / static_cast<double>(sinks.size());

  const size_t n_nodes = 2u + sinks.size();
  rc.node_pins.resize(n_nodes, ieco::kInvalidId);
  rc.node_cap_f.assign(n_nodes, 0.0);
  rc.node_pins[0] = drv;
  rc.node_pins[1] = ieco::kInvalidId;

  rc.segments.reserve(1u + sinks.size());
  rc.segments.push_back({0u, 1u, r_trunk, c_trunk});
  for (size_t i = 0; i < sinks.size(); ++i) {
    const uint32_t sink_node = static_cast<uint32_t>(2u + i);
    rc.node_pins[sink_node] = sinks[i].first;
    const double branch_len_m =
        (std::abs(static_cast<double>(sinks[i].second.x) - hub_x) +
         std::abs(static_cast<double>(sinks[i].second.y) - hub_y)) * dbu_to_m;
    const double r_branch = std::max(1e-3, branch_len_m * r_per_m);
    rc.segments.push_back({1u, sink_node, r_branch, c_branch});
  }
  return rc;
}

bool ParasiticEstimator::applyBoundedStarRc(ieco::NetId net, bool apply_spef_scale,
                                            bool update_gr_source) {
  ieco::NetRcTree rc_late =
      buildBoundedStarRcTree(net, ieco::CornerMode::kLate, apply_spef_scale);
  if (rc_late.segments.empty()) {
    timing_.clearNetParasitics(net);
    cached_net_rc_.erase(net);
    cached_early_net_rc_.erase(net);
    return false;
  }
  const auto scale = spef_scales_.find(net);
  const bool split_spef =
      apply_spef_scale && scale != spef_scales_.end() && scale->second.early.valid;
  const bool need_split_early =
      has_split_early_rc_ || has_split_early_gr_rc_ || split_spef || timing_.hasDualCorner();
  if (need_split_early) {
    ieco::NetRcTree rc_early =
        buildBoundedStarRcTree(net, ieco::CornerMode::kEarly, apply_spef_scale);
    const ieco::NetRcTree& eff_early = rc_early.segments.empty() ? rc_late : rc_early;
    timing_.setNetRcTreeForCorner(ieco::CornerMode::kLate, rc_late);
    timing_.setNetRcTreeForCorner(ieco::CornerMode::kEarly, eff_early);
    cached_early_net_rc_[net] = eff_early;
  } else {
    timing_.setNetRcTree(rc_late);
    cached_early_net_rc_.erase(net);
  }
  cached_net_rc_[net] = std::move(rc_late);
  if (update_gr_source) {
    src_ = ParasiticsSrc::kGlobalRouting;
  } else if (src_ == ParasiticsSrc::kNone) {
    src_ = ParasiticsSrc::kPlacement;
  }
  return true;
}

bool ParasiticEstimator::estimateNetPlacementRc(ieco::NetId net, bool apply_spef_scale) {
  if (!design_.isAttached() || !timing_.isAttached() || !design_.isNetAlive(net)) {
    return false;
  }
  if (!isSpefNet(net) && isUltraHighFanoutNet(net)) {
    return applyBoundedStarRc(net, apply_spef_scale, /*update_gr_source=*/false);
  }
  const ieco::RouteTree3D rt = buildSteinerRoute(net);
  if (!rt.valid()) {
    // Clear BOTH late and early caches on degenerate/coincident-pin routes (P0-C fix).
    timing_.clearNetParasitics(net);
    cached_net_rc_.erase(net);
    cached_early_net_rc_.erase(net);
    return false;
  }

  ieco::NetRcTree rc_late = computeScaledPlacementRc(rt, resolved_layer_rc_, apply_spef_scale);
  if (rc_late.segments.empty()) {
    timing_.clearNetParasitics(net);
    cached_net_rc_.erase(net);
    cached_early_net_rc_.erase(net);
    return false;
  }
  const auto scale = spef_scales_.find(net);
  const bool split_spef = apply_spef_scale && scale != spef_scales_.end() &&
                          scale->second.early.valid;
  const bool split_captbl_early = captbl_model_.isLoaded() || early_captbl_model_.isLoaded();
  if (has_split_early_rc_ || split_spef || split_captbl_early) {
    const auto& early_table = has_split_early_rc_ ? resolved_early_layer_rc_ : resolved_layer_rc_;
    ieco::NetRcTree rc_early =
        computeScaledPlacementRc(rt, early_table, apply_spef_scale, ieco::CornerMode::kEarly);
    if (rc_early.segments.empty() && captbl_model_.isLoaded()) {
      rc_early = buildBoundedStarRcTree(net, ieco::CornerMode::kEarly, apply_spef_scale);
      if (rc_early.segments.empty()) {
        timing_.clearNetParasitics(net);
        cached_net_rc_.erase(net);
        cached_early_net_rc_.erase(net);
        return false;
      }
    }
    const ieco::NetRcTree& eff_early = rc_early.segments.empty() ? rc_late : rc_early;
    timing_.setNetRcTreeForCorner(ieco::CornerMode::kLate, rc_late);
    timing_.setNetRcTreeForCorner(ieco::CornerMode::kEarly, eff_early);
    cached_early_net_rc_[net] = eff_early;
  } else {
    timing_.setNetRcTree(rc_late);
    cached_early_net_rc_.erase(net);
  }
  cached_net_rc_[net] = std::move(rc_late);
  if (src_ == ParasiticsSrc::kNone) setSource(ParasiticsSrc::kPlacement);
  return true;
}

uint32_t ParasiticEstimator::estimateAllPlacementRc(bool include_clocks, bool preserve_backend_only) {
  if (!design_.isAttached() || !timing_.isAttached()) return 0;
  refreshTechnologyAndObstacles();
  if (captbl_model_.isLoaded() || early_captbl_model_.isLoaded()) {
    if (routing_ && routing_->isAttached()) {
      rebuildCapTableUtilGridFromRouting();
    } else {
      rebuildCapTableUtilGridFromPlacement();
    }
  }
  const bool do_clocks = include_clocks || timing_.isPropagatedClock();
  uint32_t count = 0;
  const uint32_t nn = design_.numNetSlots();
  for (ieco::NetId nid = 0; nid < nn; ++nid) {
    if (!design_.isNetAlive(nid)) continue;
    if (!do_clocks && design_.isClockNet(nid)) continue;
    if (preserve_backend_only && hasBackendOnlyRc(nid)) continue;
    if (estimateNetPlacementRc(nid, /*apply_spef_scale=*/true)) {
      ++count;
    }
  }
  setSource(ParasiticsSrc::kPlacement);
  return count;
}

bool ParasiticEstimator::estimateAllFastEgrRc(bool include_clocks,
                                              int num_threads,
                                              int min_route_layer,
                                              int max_route_layer,
                                              FastEgrPlacementSummary* out_summary) {
  if (out_summary) *out_summary = FastEgrPlacementSummary{};
  if (!design_.isAttached() || !timing_.isAttached()) return false;
  const auto t0 = std::chrono::steady_clock::now();
  refreshTechnologyAndObstacles();

  const auto& rlayers = design_.routingLayers();
  const auto die = design_.dieBox();
  const int32_t nl = static_cast<int32_t>(rlayers.size());
  if (nl < 2 || !(die.xh > die.xl && die.yh > die.yl)) return false;

  const int32_t top_l = (max_route_layer >= 0 && max_route_layer < nl) ? max_route_layer : (nl - 1);
  const int32_t default_bot = (nl >= 3 && top_l > 0) ? 1 : 0;
  const int32_t bot_l = (min_route_layer >= 0 && min_route_layer <= top_l) ? min_route_layer : default_bot;

  int32_t h_layer = -1;
  int32_t v_layer = -1;
  for (int32_t l = bot_l; l <= top_l; ++l) {
    if (rlayers[static_cast<size_t>(l)].is_horizontal) {
      if (h_layer < 0) h_layer = l;
    } else {
      if (v_layer < 0) v_layer = l;
    }
  }
  if (h_layer < 0) h_layer = (pref_h_layer_ >= 0 && pref_h_layer_ < nl) ? pref_h_layer_ : bot_l;
  if (v_layer < 0) v_layer = (pref_v_layer_ >= 0 && pref_v_layer_ < nl) ? pref_v_layer_ : bot_l;

  const bool do_clocks = include_clocks || timing_.isPropagatedClock();
  const uint32_t nn = design_.numNetSlots();

  // 1. Pack live eligible nets/pins from DesignView for FastEgrExternalPinNetlistInput.
  std::vector<ieco::NetId> fe_to_net;
  std::vector<float> pin_x;
  std::vector<float> pin_y;
  std::vector<uint8_t> pin_movable;
  std::vector<int32_t> flat_net2pin;
  std::vector<int32_t> flat_net2pin_start;
  flat_net2pin_start.push_back(0);
  fe_to_net.reserve(design_.aliveNetCount());

  uint32_t star_cnt = 0;
  for (ieco::NetId nid = 0; nid < nn; ++nid) {
    if (!design_.isNetAlive(nid)) continue;
    if (!do_clocks && design_.isClockNet(nid)) continue;
    if (isSpefNet(nid)) continue;
    if (isUltraHighFanoutNet(nid)) {
      if (applyBoundedStarRc(nid, /*apply_spef_scale=*/true, /*update_gr_source=*/false)) {
        ++star_cnt;
      }
      continue;
    }
    const auto npins = design_.netPins(nid);
    if (npins.size() < 2) continue;
    const size_t p_start = flat_net2pin.size();
    for (ieco::PinId pid : npins) {
      if (!design_.isPinAlive(pid)) continue;
      const ieco::PointDbu pt = design_.pinLocation(pid);
      const int32_t x = std::clamp(pt.x, die.xl, die.xh);
      const int32_t y = std::clamp(pt.y, die.yl, die.yh);
      const int32_t local_pid = static_cast<int32_t>(pin_x.size());
      pin_x.push_back(static_cast<float>(x));
      pin_y.push_back(static_cast<float>(y));
      const ieco::InstId inst = design_.pinInst(pid);
      const ieco::MasterId mid = (inst != ieco::kInvalidId && design_.isInstAlive(inst))
                                     ? design_.instMaster(inst)
                                     : ieco::kInvalidId;
      const bool mov = (mid != ieco::kInvalidId && design_.isMasterCore(mid) &&
                        !design_.isInstFixed(inst));
      pin_movable.push_back(mov ? 1 : 0);
      flat_net2pin.push_back(local_pid);
    }
    if (flat_net2pin.size() - p_start < 2) {
      const size_t rollback_n = flat_net2pin.size() - p_start;
      flat_net2pin.resize(p_start);
      pin_x.resize(pin_x.size() - rollback_n);
      pin_y.resize(pin_y.size() - rollback_n);
      pin_movable.resize(pin_movable.size() - rollback_n);
      continue;
    }
    fe_to_net.push_back(nid);
    flat_net2pin_start.push_back(static_cast<int32_t>(flat_net2pin.size()));
  }

  if (fe_to_net.empty()) {
    setSource(ParasiticsSrc::kPlacement);
    if (out_summary) {
      out_summary->active = true;
      out_summary->routed_nets = star_cnt;
      out_summary->elapsed_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
    }
    return true;
  }

  // 2. Initialize FastEgrSession (preferring live iDB obstacles/tracks, falling back to synthetic).
  const int32_t gdim = std::clamp<int32_t>(
      static_cast<int32_t>(std::sqrt(std::max<double>(256.0, static_cast<double>(design_.aliveInstCount())))),
      32, 512);
  irt::FastEgrInitConfig init_cfg;
  init_cfg.grid_spec.uniform_mode = true;
  init_cfg.grid_spec.xl = static_cast<double>(die.xl);
  init_cfg.grid_spec.yl = static_cast<double>(die.yl);
  init_cfg.grid_spec.xh = static_cast<double>(die.xh);
  init_cfg.grid_spec.yh = static_cast<double>(die.yh);
  init_cfg.grid_spec.nx = gdim;
  init_cfg.grid_spec.ny = gdim;
  init_cfg.bottom_routing_layer = rlayers[static_cast<size_t>(bot_l)].name;
  init_cfg.top_routing_layer = rlayers[static_cast<size_t>(top_l)].name;
  init_cfg.skip_bottom_layer = (bot_l > 0 && min_route_layer < 0);
  init_cfg.num_threads = std::max(1, num_threads);
  init_cfg.build_netlist_from_idb = false;

  std::unique_ptr<irt::FastEgrSession> session;
  if (ecc_placeopt_native::hasActiveDesign()) {
    try {
      session = irt::FastEgrSession::initFromIdb(init_cfg);
    } catch (const std::exception&) {
      session.reset();
    }
  }
  if (!session) {
    try {
      std::vector<irt::FastEgrStaticLayerSpec> slayers;
      slayers.reserve(static_cast<size_t>(top_l - bot_l + 1));
      const int32_t fallback_pitch = std::max<int32_t>(1, design_.dbuPerMicron() / 5);
      for (int32_t l = bot_l; l <= top_l; ++l) {
        const auto& rl = rlayers[static_cast<size_t>(l)];
        irt::FastEgrStaticLayerSpec sp;
        sp.horizontal = rl.is_horizontal;
        const int32_t lp = rl.is_horizontal
                               ? (rl.pitch_y_dbu > 0 ? rl.pitch_y_dbu : rl.pitch_x_dbu)
                               : (rl.pitch_x_dbu > 0 ? rl.pitch_x_dbu : rl.pitch_y_dbu);
        sp.pitch = static_cast<double>(lp > 0 ? lp : fallback_pitch);
        sp.min_width = static_cast<double>(rl.width_dbu > 0 ? rl.width_dbu : std::max<int32_t>(1, fallback_pitch / 2));
        sp.spacing = std::max(0.0, sp.pitch - sp.min_width);
        slayers.push_back(sp);
      }
      session = irt::FastEgrSession::initSynthetic(init_cfg, slayers, {}, {});
    } catch (const std::exception&) {
      return false;
    }
  }

  irt::FastEgrExternalPinNetlistInput pin_in;
  pin_in.pin_x = pin_x.data();
  pin_in.pin_y = pin_y.data();
  pin_in.num_pins = static_cast<int32_t>(pin_x.size());
  pin_in.flat_net2pin = flat_net2pin.data();
  pin_in.num_net2pin = static_cast<int32_t>(flat_net2pin.size());
  pin_in.flat_net2pin_start = flat_net2pin_start.data();
  pin_in.num_nets = static_cast<int32_t>(fe_to_net.size());
  pin_in.pin_movable = pin_movable.data();

  irt::FastEgrRefreshConfig rcfg;
  rcfg.enable_soft_z = true;
  rcfg.reset_history = true;
  rcfg.update_history = false;
  rcfg.return_topology = true;
  rcfg.return_soft_l_prob = false;
  rcfg.return_hard_l_dir = true;
  rcfg.compute_inflation_map = false;

  irt::FastEgrResult fres;
  try {
    fres = session->refresh(nullptr, nullptr, 0, nullptr, rcfg, &pin_in);
  } catch (const std::exception&) {
    return false;
  }

  // 3. Update CapTable3D utilization grid directly from FastEGR H/V bin utilization.
  const auto& sgrid = session->get_grid();
  const int32_t gnx = sgrid.nx;
  const int32_t gny = sgrid.ny;
  const size_t nbins = static_cast<size_t>(std::max(0, gnx)) * static_cast<size_t>(std::max(0, gny));
  double max_gcell_ovf = 0.0;
  if (gnx > 0 && gny > 0 && sgrid.x_edges.size() == static_cast<size_t>(gnx + 1) &&
      sgrid.y_edges.size() == static_cast<size_t>(gny + 1) &&
      fres.raw_capacity_h.size() == nbins && fres.raw_capacity_v.size() == nbins &&
      fres.wire_demand_h.size() == nbins && fres.wire_demand_v.size() == nbins) {
    std::vector<float> util_h(nbins, 0.0f);
    std::vector<float> util_v(nbins, 0.0f);
    for (size_t i = 0; i < nbins; ++i) {
      if (i < fres.overflow_h.size()) max_gcell_ovf = std::max(max_gcell_ovf, static_cast<double>(fres.overflow_h[i]));
      if (i < fres.overflow_v.size()) max_gcell_ovf = std::max(max_gcell_ovf, static_cast<double>(fres.overflow_v[i]));
      const float ch = fres.raw_capacity_h[i];
      if (ch > 1e-6f) {
        const float fh = i < fres.fix_usage_h.size() ? fres.fix_usage_h[i] : 0.0f;
        const float mh = i < fres.mov_usage_h.size() ? fres.mov_usage_h[i] : 0.0f;
        const float vh = i < fres.via_demand_h.size() ? fres.via_demand_h[i] : 0.0f;
        util_h[i] = std::clamp((fh + mh + fres.wire_demand_h[i] + vh) / ch, 0.0f, 1.5f);
      }
      const float cv = fres.raw_capacity_v[i];
      if (cv > 1e-6f) {
        const float fv = i < fres.fix_usage_v.size() ? fres.fix_usage_v[i] : 0.0f;
        const float mv = i < fres.mov_usage_v.size() ? fres.mov_usage_v[i] : 0.0f;
        const float vv = i < fres.via_demand_v.size() ? fres.via_demand_v[i] : 0.0f;
        util_v[i] = std::clamp((fv + mv + fres.wire_demand_v[i] + vv) / cv, 0.0f, 1.5f);
      }
    }
    if (captbl_model_.isLoaded() || early_captbl_model_.isLoaded()) {
      parasitics::Grid3DUtil ugrid;
      ugrid.num_layers = nl;
      ugrid.nx = gnx;
      ugrid.ny = gny;
      ugrid.x_edges_dbu.resize(static_cast<size_t>(gnx + 1));
      ugrid.y_edges_dbu.resize(static_cast<size_t>(gny + 1));
      for (int32_t i = 0; i <= gnx; ++i) ugrid.x_edges_dbu[static_cast<size_t>(i)] = static_cast<int32_t>(std::llround(sgrid.x_edges[static_cast<size_t>(i)]));
      for (int32_t i = 0; i <= gny; ++i) ugrid.y_edges_dbu[static_cast<size_t>(i)] = static_cast<int32_t>(std::llround(sgrid.y_edges[static_cast<size_t>(i)]));
      ugrid.util.assign(static_cast<size_t>(nl) * nbins, 0.0f);
      for (int32_t fl = 0; fl < nl; ++fl) {
        const auto& src = rlayers[static_cast<size_t>(fl)].is_horizontal ? util_h : util_v;
        float* dst = ugrid.util.data() + static_cast<size_t>(fl) * nbins;
        for (int32_t bx = 0; bx < gnx; ++bx) {
          for (int32_t by = 0; by < gny; ++by) {
            dst[static_cast<size_t>(by) * static_cast<size_t>(gnx) + static_cast<size_t>(bx)] =
                src[static_cast<size_t>(bx) * static_cast<size_t>(gny) + static_cast<size_t>(by)];
          }
        }
      }
      updateCapTableUtilizationGrid(ugrid);
    }
  }

  // 4. Index FastEGR edges per net & Z-detour segment spans in O(E + Z).
  const size_t n_fe_nets = fe_to_net.size();
  const int32_t num_fe_edges = static_cast<int32_t>(fres.edge_net_id.size());
  const int32_t num_fe_verts = static_cast<int32_t>(fres.steiner_x.size());
  const bool has_hard_l = (fres.hard_l_dir.size() == static_cast<size_t>(num_fe_edges));

  std::vector<int32_t> net_edge_count(n_fe_nets, 0);
  for (int32_t e = 0; e < num_fe_edges; ++e) {
    const int32_t fn = fres.edge_net_id[static_cast<size_t>(e)];
    if (fn >= 0 && static_cast<size_t>(fn) < n_fe_nets) ++net_edge_count[static_cast<size_t>(fn)];
  }
  std::vector<int32_t> net_edge_start(n_fe_nets + 1, 0);
  for (size_t i = 0; i < n_fe_nets; ++i) net_edge_start[i + 1] = net_edge_start[i] + net_edge_count[i];
  std::vector<int32_t> net_edge_cursor = net_edge_start;
  std::vector<int32_t> net_edge_ids(static_cast<size_t>(net_edge_start.back()));
  for (int32_t e = 0; e < num_fe_edges; ++e) {
    const int32_t fn = fres.edge_net_id[static_cast<size_t>(e)];
    if (fn >= 0 && static_cast<size_t>(fn) < n_fe_nets) {
      net_edge_ids[static_cast<size_t>(net_edge_cursor[static_cast<size_t>(fn)]++)] = e;
    }
  }

  std::unordered_map<int32_t, std::pair<int32_t, int32_t>> z_seg_spans;
  if (!fres.z_seg_edge_idx.empty()) {
    z_seg_spans.reserve(fres.z_edge_indices.size() * 2 + 1);
    const int32_t nz = static_cast<int32_t>(fres.z_seg_edge_idx.size());
    int32_t i = 0;
    while (i < nz) {
      const int32_t eidx = fres.z_seg_edge_idx[static_cast<size_t>(i)];
      int32_t j = i + 1;
      while (j < nz && fres.z_seg_edge_idx[static_cast<size_t>(j)] == eidx) ++j;
      z_seg_spans.emplace(eidx, std::make_pair(i, j));
      i = j;
    }
  }

  // 5. Convert each FastEGR routed net directly to RouteTree3D and inject late/early RC.
  uint32_t routed_cnt = star_cnt;
  for (size_t fn = 0; fn < n_fe_nets; ++fn) {
    const ieco::NetId nid = fe_to_net[fn];
    ieco::RouteTree3D rt;
    rt.net = nid;
    const int32_t eb = net_edge_start[fn];
    const int32_t ee = net_edge_start[fn + 1];

    auto emit_via = [&](int32_t x, int32_t y) {
      if (h_layer != v_layer) {
        rt.segments.push_back({x, y, h_layer, x, y, v_layer});
      }
    };
    auto emit_l = [&](int32_t x1, int32_t y1, int32_t x2, int32_t y2, bool h_first) {
      if (x1 == x2 && y1 == y2) return;
      if (y1 == y2) {
        rt.segments.push_back({x1, y1, h_layer, x2, y2, h_layer});
      } else if (x1 == x2) {
        rt.segments.push_back({x1, y1, v_layer, x2, y2, v_layer});
      } else if (h_first) {
        rt.segments.push_back({x1, y1, h_layer, x2, y1, h_layer});
        emit_via(x2, y1);
        rt.segments.push_back({x2, y1, v_layer, x2, y2, v_layer});
      } else {
        rt.segments.push_back({x1, y1, v_layer, x1, y2, v_layer});
        emit_via(x1, y2);
        rt.segments.push_back({x1, y2, h_layer, x2, y2, h_layer});
      }
    };

    for (int32_t ei = eb; ei < ee; ++ei) {
      const int32_t e = net_edge_ids[static_cast<size_t>(ei)];
      const int32_t u = fres.edge_from[static_cast<size_t>(e)];
      const int32_t v = fres.edge_to[static_cast<size_t>(e)];
      if (u < 0 || u >= num_fe_verts || v < 0 || v >= num_fe_verts) continue;
      const int32_t ux = static_cast<int32_t>(std::llround(fres.steiner_x[static_cast<size_t>(u)]));
      const int32_t uy = static_cast<int32_t>(std::llround(fres.steiner_y[static_cast<size_t>(u)]));
      const int32_t vx = static_cast<int32_t>(std::llround(fres.steiner_x[static_cast<size_t>(v)]));
      const int32_t vy = static_cast<int32_t>(std::llround(fres.steiner_y[static_cast<size_t>(v)]));
      auto zit = z_seg_spans.find(e);
      if (zit != z_seg_spans.end()) {
        const auto [zb, ze] = zit->second;
        int32_t cx = ux, cy = uy;
        for (int32_t s = zb; s < ze; ++s) {
          const int32_t sx1 = static_cast<int32_t>(std::llround(fres.z_seg_x1[static_cast<size_t>(s)]));
          const int32_t sy1 = static_cast<int32_t>(std::llround(fres.z_seg_y1[static_cast<size_t>(s)]));
          const int32_t sx2 = static_cast<int32_t>(std::llround(fres.z_seg_x2[static_cast<size_t>(s)]));
          const int32_t sy2 = static_cast<int32_t>(std::llround(fres.z_seg_y2[static_cast<size_t>(s)]));
          if (sx1 != cx || sy1 != cy) emit_l(cx, cy, sx1, sy1, true);
          emit_l(sx1, sy1, sx2, sy2, true);
          cx = sx2;
          cy = sy2;
        }
        if (cx != vx || cy != vy) emit_l(cx, cy, vx, vy, true);
      } else {
        const bool h_first = !has_hard_l || (fres.hard_l_dir[static_cast<size_t>(e)] != irt::kFastEgrDirVFirst);
        emit_l(ux, uy, vx, vy, h_first);
      }
    }

    if (rt.valid() && applyGlobalRouteTreeRc(nid, rt, /*update_source=*/false)) {
      ++routed_cnt;
    } else if (estimateNetPlacementRc(nid, /*apply_spef_scale=*/true)) {
      ++routed_cnt;
    }
  }

  setSource(ParasiticsSrc::kPlacement);
  if (out_summary) {
    out_summary->active = true;
    out_summary->routed_nets = routed_cnt;
    out_summary->total_overflow_tracks = fres.est_shorts;
    out_summary->max_gcell_overflow = max_gcell_ovf;
    out_summary->elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
  }
  return true;
}

ParasiticEstimatorOptions ParasiticEstimator::holdCornerSetupOptions(double override_setup_temp_c) const {
  auto alt = opts_;
  const double target_temp_c = std::isfinite(override_setup_temp_c)
                                   ? override_setup_temp_c : opts_.early_temperature_c;
  const bool resistance_only = early_captbl_model_.isLoaded() && opts_.early_captbl_resistance_only;
  // The resolved GR table includes temperature-corrected resistance-only
  // overrides and preserves the hold capacitance before placement scalars.
  alt.layer_rc_override = has_split_early_gr_rc_ ? resolved_early_gr_layer_rc_ : resolved_gr_layer_rc_;
  alt.hold_setup_placement_rc = has_split_early_rc_ ? resolved_early_layer_rc_ : resolved_layer_rc_;
  if (resistance_only && std::isfinite(override_setup_temp_c) &&
      target_temp_c != opts_.early_temperature_c) {
    applyDrawnResistance(early_captbl_model_, target_temp_c, alt.layer_rc_override);
    applyDrawnResistance(early_captbl_model_, target_temp_c, alt.hold_setup_placement_rc);
  }
  // The resistance-only overlay already replaced the placement scalar on
  // each covered layer. Reapplying it would erase the thermal resistance.
  alt.signal_res_ohm_per_m = resistance_only ? 0.0 : alt.early_signal_res_ohm_per_m;
  alt.signal_cap_f_per_m = alt.early_signal_cap_f_per_m;
  alt.late_temperature_c = target_temp_c;
  alt.gr_setup_use_lef_rc = false;
  alt.captbl_file = alt.early_captbl_resistance_only ? std::filesystem::path{} : alt.early_captbl_file;
  return alt;
}

void ParasiticEstimator::configureRoutingRc(ieco::RoutingConfig& config) const {
  config.late_layer_rc_override = resolved_gr_layer_rc_;
  config.early_layer_rc_override = resolved_early_gr_layer_rc_;
  config.skip_timing_rc_extract = true;
}

ieco::NetRcTree ParasiticEstimator::extractRouteTreeRc(const ieco::RouteTree3D& gr_tree,
                                                       ieco::CornerMode corner) const {
  if (!gr_tree.valid()) return {};
  const auto& base_late_tbl =
      resolved_gr_layer_rc_.empty() ? resolved_layer_rc_ : resolved_gr_layer_rc_;
  const bool is_clk = design_.isClockNet(gr_tree.net);
  if (corner == ieco::CornerMode::kEarly) {
    const auto& early_res_tbl =
        has_split_early_gr_rc_ ? resolved_early_gr_layer_rc_ : base_late_tbl;
    const bool early_use_captbl_cap =
        early_captbl_model_.isLoaded() && !opts_.early_captbl_resistance_only;
    return early_use_captbl_cap
               ? extractNetRcWithCapTable3D(design_, gr_tree, early_res_tbl, early_captbl_model_,
                                            is_clk, opts_.early_temperature_c, pref_h_layer_,
                                            pref_v_layer_, &disconnected_island_bridges_)
               : ieco::extractNetRcFromSegments(design_, gr_tree, early_res_tbl);
  }
  const bool late_use_captbl = captbl_model_.isLoaded() && !opts_.gr_setup_use_lef_rc;
  return late_use_captbl
             ? extractNetRcWithCapTable3D(design_, gr_tree, base_late_tbl, captbl_model_, is_clk,
                                          opts_.late_temperature_c, pref_h_layer_, pref_v_layer_,
                                          &disconnected_island_bridges_)
             : ieco::extractNetRcFromSegments(design_, gr_tree, base_late_tbl);
}

void ParasiticEstimator::extractGlobalRouteRc(const ieco::RouteTree3D& gr_tree,
                                              SavedNetRc& out) const {
  if (!gr_tree.valid()) return;
  const auto& base_late_tbl =
      resolved_gr_layer_rc_.empty() ? resolved_layer_rc_ : resolved_gr_layer_rc_;

  // Flow-wide standalone CapTable3DModel path: when a `.captbl` is loaded (and not
  // explicitly forced to Tech LEF via `gr_setup_use_lef_rc`), extract exact GCell-integrated
  // 3D wire capacitance (with clustered signals vs clock u^2) + pure cut-via cap!
  const bool late_use_captbl = captbl_model_.isLoaded() && !opts_.gr_setup_use_lef_rc;
  const bool early_use_captbl_cap =
      early_captbl_model_.isLoaded() && !opts_.early_captbl_resistance_only;
  // Fallback path (no `.captbl` loaded): pure geometry/track-occupancy lateral coupling cap for
  // raw Tech LEF 3D GR extraction: only activates when no explicit layer_rc_override
  // / gr_setup_use_lef_rc is set, scaling ONLY late/setup corner while preserving early/hold cap.
  const bool apply_occ_coupling =
      !late_use_captbl && !early_use_captbl_cap && opts_.enable_occupancy_coupling_cap &&
      opts_.layer_rc_override.empty() &&
      !opts_.gr_setup_use_lef_rc && routing_ && routing_->isAttached() &&
      !design_.isClockNet(gr_tree.net) && !base_late_tbl.empty();
  std::vector<ieco::LayerRcEntry> occ_late_tbl;
  bool late_cap_scaled = false;
  if (apply_occ_coupling) {
    const int64_t total_wl = routing_->totalWirelengthDbu();
    const double chip_occ =
        (total_routing_track_length_dbu_ > 0.0 && total_wl > 0)
            ? (static_cast<double>(total_wl) / total_routing_track_length_dbu_)
            : 0.0;
    double ovf_wsum = 0.0;
    double len_wsum = 0.0;
    for (const auto& seg : gr_tree.segments) {
      if (seg.layer1 != seg.layer2) continue;
      const double len = static_cast<double>(std::abs(static_cast<int64_t>(seg.x2) - seg.x1) +
                                             std::abs(static_cast<int64_t>(seg.y2) - seg.y1));
      if (len <= 0.0) continue;
      const ieco::PointDbu mid{seg.x1 + (seg.x2 - seg.x1) / 2, seg.y1 + (seg.y2 - seg.y1) / 2};
      const float ovf = std::max(0.0f, routing_->congestionOverflowAt(mid));
      ovf_wsum += static_cast<double>(ovf) * len;
      len_wsum += len;
    }
    const double local_ovf = (len_wsum > 0.0) ? (ovf_wsum / len_wsum) : 0.0;
    if (chip_occ > 1e-4 || local_ovf > 1e-4) {
      occ_late_tbl = base_late_tbl;
      for (auto& entry : occ_late_tbl) {
        if (entry.cap_f_per_m <= 0.0) continue;
        const double iso_ratio =
            (eff_sig_c_per_m_ > 0.0) ? std::clamp(eff_sig_c_per_m_ / entry.cap_f_per_m, 1.0, 1.35)
                                     : 1.0;
        const double mult =
            computeOccupancyCouplingCapMultiplier(chip_occ, local_ovf, iso_ratio);
        if (mult > 1.0005) {
          entry.cap_f_per_m *= mult;
          late_cap_scaled = true;
        }
      }
    }
  }
  out.tree = late_cap_scaled ? ieco::extractNetRcFromSegments(design_, gr_tree, occ_late_tbl)
                             : extractRouteTreeRc(gr_tree, ieco::CornerMode::kLate);
  // Even one timing library has min/max parasitics. Never share setup coupling with hold.
  out.has_early_rc = has_split_early_gr_rc_ || early_use_captbl_cap || late_use_captbl || late_cap_scaled;
  if (out.has_early_rc) {
    out.early_tree = extractRouteTreeRc(gr_tree, ieco::CornerMode::kEarly);
    if (out.early_tree.segments.empty()) {
      out.early_tree = (late_use_captbl || late_cap_scaled)
                           ? buildBoundedStarRcTree(gr_tree.net, ieco::CornerMode::kEarly, false)
                           : out.tree;
      if (out.early_tree.segments.empty()) {
        out.has_early_rc = false;
        out.had_rc = false;
        return;
      }
    }
  }
  out.had_rc = !out.tree.segments.empty() || !out.early_tree.segments.empty();
  if (!out.had_rc) out.has_early_rc = false;
}

bool ParasiticEstimator::applyGlobalRouteTreeRc(ieco::NetId net,
                                                const ieco::RouteTree3D& gr_tree,
                                                bool update_source) {
  if (!isSpefNet(net) && isUltraHighFanoutNet(net)) {
    return applyBoundedStarRc(net, /*apply_spef_scale=*/false, update_source);
  }
  if (!gr_tree.valid()) return false;
  SavedNetRc rc;
  extractGlobalRouteRc(gr_tree, rc);
  if (!rc.had_rc) {
    timing_.clearNetParasitics(net);
    cached_net_rc_.erase(net);
    cached_early_net_rc_.erase(net);
    return false;
  }
  if (rc.has_early_rc) {
    timing_.setNetRcTreeForCorner(ieco::CornerMode::kLate, rc.tree);
    timing_.setNetRcTreeForCorner(ieco::CornerMode::kEarly, rc.early_tree);
    cached_early_net_rc_[net] = std::move(rc.early_tree);
  } else {
    timing_.setNetRcTree(rc.tree);
    cached_early_net_rc_.erase(net);
  }
  cached_net_rc_[net] = std::move(rc.tree);
  if (update_source) setSource(ParasiticsSrc::kGlobalRouting);
  return true;
}

bool ParasiticEstimator::estimateNetGlobalRouteRc(ieco::NetId net) {
  if (!design_.isAttached() || !timing_.isAttached() || !design_.isNetAlive(net)) {
    return false;
  }
  if (resolved_gr_layer_rc_.empty()) {
    refreshTechnologyAndObstacles();
  }
  if (!isSpefNet(net) && isUltraHighFanoutNet(net)) {
    return applyBoundedStarRc(net, /*apply_spef_scale=*/false, /*update_gr_source=*/true);
  }
  if (routing_ && routing_->isAttached()) {
    const ieco::RouteTree3D gr_tree = routing_->netRouteTree(net);
    if (gr_tree.valid()) {
      return applyGlobalRouteTreeRc(net, gr_tree, /*update_source=*/true);
    }
  }
  return estimateNetPlacementRc(net, /*apply_spef_scale=*/true);
}

uint32_t ParasiticEstimator::refreshGlobalRouteNetsRc(std::span<const ieco::NetId> nets,
                                                      bool include_clocks,
                                                      bool* refreshed_clock_out) {
  if (refreshed_clock_out) *refreshed_clock_out = false;
  if (!design_.isAttached() || !timing_.isAttached() || nets.empty()) return 0;
  if (resolved_gr_layer_rc_.empty()) {
    refreshTechnologyAndObstacles();
  }
  std::vector<ieco::NetId> uniq(nets.begin(), nets.end());
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
  const bool do_clocks = include_clocks || timing_.isPropagatedClock();
  bool any_clk = false;
  uint32_t refreshed = 0;
  for (ieco::NetId nid : uniq) {
    if (nid == ieco::kInvalidId || !design_.isNetAlive(nid)) continue;
    const bool is_clk = design_.isClockNet(nid);
    if (is_clk && !do_clocks) continue;
    any_clk |= is_clk;
    estimateNetGlobalRouteRc(nid);
    timing_.markDirtyNet(nid);
    ++refreshed;
  }
  if (any_clk && do_clocks) {
    timing_.setPropagatedClock(true);
  }
  if (refreshed_clock_out) *refreshed_clock_out = any_clk;
  return refreshed;
}

bool ParasiticEstimator::buildCurrentNetPinSigs(
    ieco::NetId net, ieco::PinId& out_drv,
    std::vector<trial_gr_detail::TrialGrPinSig>& out_pins) const {
  out_pins.clear();
  out_drv = design_.netDriverPin(net);
  if (!design_.isNetAlive(net)) return false;
  const auto npins = design_.netPins(net);
  if (npins.size() < 2) return false;
  out_pins.reserve(npins.size());
  for (ieco::PinId pid : npins) {
    if (!design_.isPinAlive(pid)) continue;
    const ieco::PointDbu loc = design_.pinLocation(pid);
    uint64_t layer_mask = 0;
    uint64_t high_layer_hash = 0;
    for (const auto& [lidx, box] : design_.pinShapes(pid)) {
      (void)box;
      if (lidx >= 0 && lidx < 64) {
        layer_mask |= (uint64_t{1} << static_cast<uint32_t>(lidx));
      } else if (lidx >= 64) {
        high_layer_hash ^= static_cast<uint64_t>(lidx) * 0x9e3779b97f4a7c15ULL;
      }
    }
    out_pins.push_back({pid, loc.x, loc.y, layer_mask, high_layer_hash});
  }
  if (out_pins.size() < 2) return false;
  std::sort(out_pins.begin(), out_pins.end(),
            [](const trial_gr_detail::TrialGrPinSig& a,
               const trial_gr_detail::TrialGrPinSig& b) {
              return a.pin < b.pin;
            });
  return true;
}

void ParasiticEstimator::recordTrialGrCache(ieco::NetId net, const ieco::RouteTree3D& gr_tree) {
  if (!routing_ || !routing_->isAttached() || !routing_->isUsingExactEgr() || !gr_tree.valid()) {
    return;
  }
  trial_gr_detail::TrialGrNetCacheEntry entry;
  if (!buildCurrentNetPinSigs(net, entry.driver_pin, entry.pins)) return;
  entry.demand_checksum = routing_->edgeDemandChecksum();
  entry.util_grid_epoch = util_grid_epoch_;
  entry.routing_session_epoch = routing_session_epoch_;
  entry.grid_nx = routing_->gridSizeX();
  entry.grid_ny = routing_->gridSizeY();
  entry.route_tree = gr_tree;
  if (auto it = cached_net_rc_.find(net); it != cached_net_rc_.end()) {
    entry.has_cached_rc = true;
    entry.cached_late_rc = it->second;
  }
  if (auto eit = cached_early_net_rc_.find(net); eit != cached_early_net_rc_.end()) {
    entry.has_cached_early_rc = true;
    entry.cached_early_rc = eit->second;
  }
  trial_gr_cache_[net] = std::move(entry);
}

bool ParasiticEstimator::estimateNetTrialGlobalRouteRc(ieco::NetId net) {
  if (!design_.isAttached() || !timing_.isAttached() || !design_.isNetAlive(net)) {
    return false;
  }
  if (resolved_gr_layer_rc_.empty()) {
    refreshTechnologyAndObstacles();
  }
  if (!isSpefNet(net) && isUltraHighFanoutNet(net)) {
    return applyBoundedStarRc(net, /*apply_spef_scale=*/true, /*update_gr_source=*/false);
  }
  if (routing_ && routing_->isAttached() && routing_->isUsingExactEgr()) {
    ieco::PinId cur_drv = ieco::kInvalidId;
    std::vector<trial_gr_detail::TrialGrPinSig> cur_pins;
    const bool have_sigs = buildCurrentNetPinSigs(net, cur_drv, cur_pins);
    if (have_sigs) {
      const auto it = trial_gr_cache_.find(net);
      if (it != trial_gr_cache_.end()) {
        const auto& entry = it->second;
        const uint64_t cur_checksum = routing_->edgeDemandChecksum();
        const uint32_t cur_nx = routing_->gridSizeX();
        const uint32_t cur_ny = routing_->gridSizeY();
        if (entry.demand_checksum == cur_checksum &&
            entry.util_grid_epoch == util_grid_epoch_ &&
            entry.routing_session_epoch == routing_session_epoch_ &&
            entry.grid_nx == cur_nx &&
            entry.grid_ny == cur_ny && entry.driver_pin == cur_drv &&
            entry.pins.size() == cur_pins.size() && entry.route_tree.valid()) {
          bool same_pin_ids_and_layers = true;
          std::vector<std::pair<ieco::PointDbu, ieco::PointDbu>> moved_pts;
          for (size_t i = 0; i < cur_pins.size(); ++i) {
            if (entry.pins[i].pin != cur_pins[i].pin ||
                entry.pins[i].layer_mask != cur_pins[i].layer_mask ||
                entry.pins[i].high_layer_hash != cur_pins[i].high_layer_hash) {
              same_pin_ids_and_layers = false;
              break;
            }
            if (entry.pins[i].x_dbu != cur_pins[i].x_dbu ||
                entry.pins[i].y_dbu != cur_pins[i].y_dbu) {
              moved_pts.push_back(
                  {{entry.pins[i].x_dbu, entry.pins[i].y_dbu},
                   {cur_pins[i].x_dbu, cur_pins[i].y_dbu}});
            }
          }
          if (same_pin_ids_and_layers) {
            if (moved_pts.empty() && entry.has_cached_rc) {
              if (entry.has_cached_early_rc) {
                timing_.setNetRcTreeForCorner(ieco::CornerMode::kLate, entry.cached_late_rc);
                timing_.setNetRcTreeForCorner(ieco::CornerMode::kEarly, entry.cached_early_rc);
                cached_early_net_rc_[net] = entry.cached_early_rc;
              } else {
                timing_.setNetRcTree(entry.cached_late_rc);
                cached_early_net_rc_.erase(net);
              }
              cached_net_rc_[net] = entry.cached_late_rc;
              ++trial_gr_cache_hits_;
              return true;
            }
            if (!moved_pts.empty()) {
              bool ambiguous_old_coord = false;
              for (const auto& [old_pt, _] : moved_pts) {
                int matches = 0;
                for (const auto& p : entry.pins) {
                  if (p.x_dbu == old_pt.x && p.y_dbu == old_pt.y) ++matches;
                }
                if (matches > 1) {
                  ambiguous_old_coord = true;
                  break;
                }
              }
              if (!ambiguous_old_coord) {
                const trial_gr_detail::SameGCellGridBounds bounds{
                    design_.dieBox().valid() ? design_.dieBox() : design_.coreBox(),
                    cur_nx, cur_ny};
                ieco::RouteTree3D patched;
                if (trial_gr_detail::patchSameGCellRouteTree(entry.route_tree, moved_pts, patched,
                                                             &bounds)) {
                  if (applyGlobalRouteTreeRc(net, patched, /*update_source=*/false)) {
                    ++trial_gr_cache_hits_;
                    return true;
                  }
                }
              }
            }
          }
        }
      }
    }
    ++trial_gr_cache_misses_;
    const ieco::RouteTree3D gr_tree = routing_->trialRouteNet(net);
    if (gr_tree.valid()) {
      if (applyGlobalRouteTreeRc(net, gr_tree, /*update_source=*/false)) {
        recordTrialGrCache(net, gr_tree);
        return true;
      }
      return false;
    }
  }
  return estimateNetPlacementRc(net, /*apply_spef_scale=*/true);
}

uint32_t ParasiticEstimator::estimateAllGlobalRouteRc() {
  if (!design_.isAttached() || !timing_.isAttached()) return 0;
  if (resolved_gr_layer_rc_.empty()) {
    refreshTechnologyAndObstacles();
  }
  if ((captbl_model_.isLoaded() || early_captbl_model_.isLoaded()) &&
      routing_ && routing_->isAttached()) {
    rebuildCapTableUtilGridFromRouting();
  }
  const bool do_clocks = timing_.isPropagatedClock();
  uint32_t count = 0;
  const uint32_t nn = design_.numNetSlots();
  for (ieco::NetId nid = 0; nid < nn; ++nid) {
    if (!design_.isNetAlive(nid)) continue;
    if (!do_clocks && design_.isClockNet(nid)) continue;
    if (estimateNetGlobalRouteRc(nid)) ++count;
  }
  if (routing_ && routing_->isAttached()) setSource(ParasiticsSrc::kGlobalRouting);
  return count;
}

void ParasiticEstimator::importSpefNetRc(ieco::NetId net, const ieco::NetRcTree& spef_rc,
                                          const ieco::NetRcTree* early_rc) {
  if (!design_.isAttached() || !timing_.isAttached() || !design_.isNetAlive(net)) return;

  // Calibrate against the same unscaled placement model that an edited
  // net will use. Keep the two calibrations together through ECO rollback.
  const bool ultra_hfn = isUltraHighFanoutNet(net);
  const auto route = ultra_hfn ? ieco::RouteTree3D{} : buildSteinerRoute(net);
  auto calibrate = [&](const ieco::NetRcTree& tree, const auto& table, ieco::CornerMode corner) {
    const auto base_tree = ultra_hfn ? buildBoundedStarRcTree(net, corner, false)
                                     : computeScaledPlacementRc(route, table, false, corner);
    const auto [base_r, base_c] = sumTreeRc(base_tree);
    const auto [spef_r, spef_c] = sumTreeRc(tree);
    NetRcScaleFactor sf;
    sf.valid = true;
    if (base_r > 1e-12 && spef_r > 0.0) {
      sf.r_scale = std::clamp(spef_r / base_r, opts_.min_spef_scale, opts_.max_spef_scale);
    }
    if (base_c > 1e-24 && spef_c > 0.0) {
      sf.c_scale = std::clamp(spef_c / base_c, opts_.min_spef_scale, opts_.max_spef_scale);
    }
    return sf;
  };
  SpefScales scales;
  scales.late = calibrate(spef_rc, resolved_layer_rc_, ieco::CornerMode::kLate);
  auto& late = cached_net_rc_[net];
  late = spef_rc;
  late.net = net;
  if (early_rc) {
    const auto& table = has_split_early_rc_ ? resolved_early_layer_rc_ : resolved_layer_rc_;
    scales.early = calibrate(*early_rc, table, ieco::CornerMode::kEarly);
    auto& early = cached_early_net_rc_[net];
    early = *early_rc;
    early.net = net;
    timing_.setNetRcTreeForCorner(ieco::CornerMode::kLate, late);
    timing_.setNetRcTreeForCorner(ieco::CornerMode::kEarly, early);
  } else {
    timing_.setNetRcTree(late);
    cached_early_net_rc_.erase(net);
  }
  spef_scales_[net] = scales;
  spef_nets_.insert(net);
  setSource(ParasiticsSrc::kSpef);
}

uint32_t ParasiticEstimator::loadSpefFile(const std::filesystem::path& spef_path,
                                          double coupling_cap_scale, bool include_clocks,
                                          const std::filesystem::path& min_spef_path) {
  if (!design_.isAttached() || !timing_.isAttached() || spef_path.empty()) return 0;
  if (!std::filesystem::is_regular_file(spef_path)) return 0;
  if (!min_spef_path.empty() && !std::filesystem::is_regular_file(min_spef_path)) return 0;

  const uint32_t nn = design_.numNetSlots();
  std::map<std::string, int32_t> net_names;
  std::map<std::string, int32_t> pin_names;
  std::vector<ieco::NetId> compact_to_net;
  std::vector<ieco::PinId> compact_to_pin;
  std::vector<int32_t> py_pin_net;
  std::vector<int32_t> drivers;
  std::vector<int32_t> unique_net_ports;
  std::vector<int32_t> eligible;
  compact_to_net.reserve(nn);
  drivers.reserve(nn);
  eligible.reserve(nn);

  for (uint32_t nid = 0; nid < nn; ++nid) {
    if (!design_.isNetAlive(nid)) continue;
    if (!include_clocks && design_.isClockNet(nid)) continue;
    const ieco::PinId drv = design_.netDriverPin(nid);
    if (drv == ieco::kInvalidId || !design_.isPinAlive(drv)) continue;
    const auto npins = design_.netPins(nid);
    if (npins.size() < 2) continue;
    const std::string nname(design_.netName(nid));
    if (nname.empty()) continue;

    const int32_t cnid = static_cast<int32_t>(compact_to_net.size());
    compact_to_net.push_back(static_cast<ieco::NetId>(nid));
    net_names[nname] = cnid;
    drivers.push_back(-1);
    unique_net_ports.push_back(-1);
    eligible.push_back(1);

    for (ieco::PinId pid : npins) {
      if (!design_.isPinAlive(pid)) continue;
      const int32_t cpid = static_cast<int32_t>(compact_to_pin.size());
      compact_to_pin.push_back(pid);
      py_pin_net.push_back(cnid);
      if (pid == drv) drivers[static_cast<size_t>(cnid)] = cpid;
      if (design_.pinIsIoPort(pid)) {
        auto& port = unique_net_ports.back();
        port = (port == -1) ? cpid : -2;
        const std::string pname(design_.pinName(pid));
        if (!pname.empty()) pin_names[pname] = cpid;
      } else {
        const ieco::InstId iid = design_.pinInst(pid);
        if (iid != ieco::kInvalidId && design_.isInstAlive(iid)) {
          const std::string iname(design_.instName(iid));
          const std::string tname(design_.pinTermName(pid));
          if (!iname.empty() && !tname.empty()) {
            pin_names[iname + ":" + tname] = cpid;
          }
        }
      }
    }
  }
  if (compact_to_net.empty() || compact_to_pin.empty()) return 0;

  // Stream shared annotations directly. For distinct files, stage both
  // parses before publishing anything, keyed by design net, never file order.
  auto read = [&](const std::filesystem::path& path,
                  std::vector<ieco::NetRcTree>* trees) -> uint32_t {
    gr_parasitics::SpefTreeResult spef;
    try {
      gr_parasitics::SpefReadOptions read_opts;
      read_opts.unique_net_ports = unique_net_ports;
      read_opts.opensta_units = timing_.activeBackend() == ieco::TimingBackendKind::kOpenSta;
      spef = gr_parasitics::prepareSpefTree(path.string(), pin_names, net_names, py_pin_net,
                                            drivers, eligible, coupling_cap_scale,
                                            /*reconcileLumpedCap=*/false, read_opts);
    } catch (const std::exception& e) {
      std::cerr << "[iECO-SPEF] Warning: failed to parse SPEF '" << path.string()
                << "': " << e.what() << std::endl;
      return 0;
    }

    std::clog << "[iECO-SPEF] net_named_ports=" << spef.net_named_port_count
              << " incomplete=" << spef.incomplete_spef_net_count
              << " unmapped=" << spef.unmapped_spef_net_count
              << " missing=" << spef.missing_spef_net_count << '\n';
    const size_t nv = spef.parent.size();
    std::vector<std::vector<ieco::PinId>> vertex_pins(nv);
    for (size_t cpid = 0; cpid < spef.pin_to_vertex.size() && cpid < compact_to_pin.size(); ++cpid) {
      const int32_t gv = spef.pin_to_vertex[cpid];
      const ieco::PinId pid = compact_to_pin[cpid];
      if (gv >= 0 && static_cast<size_t>(gv) < nv && design_.isPinAlive(pid)) {
        vertex_pins[static_cast<size_t>(gv)].push_back(pid);
      }
    }

    uint32_t imported = 0;
    const size_t num_parsed_nets = spef.net_ids.size();
    std::unordered_map<int32_t, uint32_t> g2l;
    for (size_t k = 0; k < num_parsed_nets; ++k) {
      const int32_t cnid = spef.net_ids[k];
      if (cnid < 0 || static_cast<size_t>(cnid) >= compact_to_net.size()) continue;
      const ieco::NetId nid = compact_to_net[static_cast<size_t>(cnid)];
      if (!design_.isNetAlive(nid)) continue;
      const int32_t t_begin = spef.net_topo_start[k];
      const int32_t t_end = spef.net_topo_start[k + 1];
      if (t_end <= t_begin) continue;

      ieco::NetRcTree rc;
      rc.net = nid;
      g2l.clear();
      g2l.reserve(static_cast<size_t>(t_end - t_begin) * 2);

      for (int32_t ti = t_begin; ti < t_end; ++ti) {
        const int32_t gv = spef.topo_order[static_cast<size_t>(ti)];
        if (gv < 0 || static_cast<size_t>(gv) >= nv) continue;
        const auto& vpins = vertex_pins[static_cast<size_t>(gv)];
        const uint32_t primary_idx = static_cast<uint32_t>(rc.node_pins.size());
        g2l[gv] = primary_idx;
        rc.node_pins.push_back(vpins.empty() ? ieco::kInvalidId : vpins.front());
        const double cap_f = std::max(0.0, spef.wire_cap[static_cast<size_t>(gv)] * 1e-12);
        rc.node_cap_f.push_back(cap_f);
        for (size_t pi = 1; pi < vpins.size(); ++pi) {
          const uint32_t tap_idx = static_cast<uint32_t>(rc.node_pins.size());
          rc.node_pins.push_back(vpins[pi]);
          rc.node_cap_f.push_back(0.0);
          rc.segments.push_back({primary_idx, tap_idx, 0.0, 0.0});
        }
      }
      for (int32_t ti = t_begin; ti < t_end; ++ti) {
        const int32_t gv = spef.topo_order[static_cast<size_t>(ti)];
        if (gv < 0 || static_cast<size_t>(gv) >= nv) continue;
        const int32_t gp = spef.parent[static_cast<size_t>(gv)];
        if (gp < 0) continue;
        auto it_p = g2l.find(gp);
        auto it_v = g2l.find(gv);
        if (it_p == g2l.end() || it_v == g2l.end()) continue;
        const double r_ohm = std::max(0.0, spef.incoming_resistance[static_cast<size_t>(gv)]);
        rc.segments.push_back({it_p->second, it_v->second, r_ohm, 0.0});
      }
      if (!rc.node_pins.empty()) {
        if (trees) {
          (*trees)[cnid] = std::move(rc);
        } else {
          importSpefNetRc(nid, rc);
        }
        ++imported;
      }
    }
    return imported;
  };
  if (min_spef_path.empty() || spef_path == min_spef_path) return read(spef_path, nullptr);

  std::vector<ieco::NetRcTree> late(compact_to_net.size()), early(compact_to_net.size());
  if (!read(spef_path, &late) || !read(min_spef_path, &early)) return 0;
  uint32_t imported = 0, late_missing = 0, early_missing = 0;
  for (size_t i = 0; i < compact_to_net.size(); ++i) {
    if (late[i].net == ieco::kInvalidId && early[i].net == ieco::kInvalidId) continue;
    const auto net = compact_to_net[i];
    // Partial annotation is possible. Estimate only the missing corner
    // and preserve every measured tree, including a zero-wire net.
    if (late[i].net == ieco::kInvalidId) {
      ++late_missing;
      late[i] = isUltraHighFanoutNet(net)
                    ? buildBoundedStarRcTree(net, ieco::CornerMode::kLate, false)
                    : computeScaledPlacementRc(buildSteinerRoute(net), resolved_layer_rc_, false);
    }
    if (early[i].net == ieco::kInvalidId) {
      ++early_missing;
      const auto& table = has_split_early_rc_ ? resolved_early_layer_rc_ : resolved_layer_rc_;
      early[i] = isUltraHighFanoutNet(net)
                     ? buildBoundedStarRcTree(net, ieco::CornerMode::kEarly, false)
                     : computeScaledPlacementRc(buildSteinerRoute(net), table, false,
                                                ieco::CornerMode::kEarly);
    }
    importSpefNetRc(net, late[i], &early[i]);
    ++imported;
  }
  std::clog << "[iECO-SPEF] split corners nets=" << imported
            << " late_placement_fallback=" << late_missing
            << " early_placement_fallback=" << early_missing << '\n';
  return imported;
}

bool ParasiticEstimator::isSpefNet(ieco::NetId net) const {
  return spef_nets_.find(net) != spef_nets_.end();
}

NetRcScaleFactor ParasiticEstimator::spefScaleForNet(ieco::NetId net, ieco::CornerMode corner) const {
  const auto it = spef_scales_.find(net);
  if (it == spef_scales_.end()) return {};
  const auto& scales = it->second;
  return corner == ieco::CornerMode::kEarly && scales.early.valid ? scales.early : scales.late;
}

void ParasiticEstimator::clearParasitics() {
  if (design_.isAttached() && timing_.isAttached()) {
    const uint32_t nn = design_.numNetSlots();
    for (ieco::NetId nid = 0; nid < nn; ++nid) {
      if (timing_.hasNetRcTree(nid)) {
        timing_.clearNetParasitics(nid);
      }
    }
  }
  cached_net_rc_.clear();
  cached_early_net_rc_.clear();
  trial_gr_cache_.clear();
  // Critical fix ported from OpenROAD commit 3a47d12d2b: clear spef_nets_ too!
  spef_nets_.clear();
  spef_scales_.clear();
  setSource(ParasiticsSrc::kNone);
}

bool ParasiticEstimator::refreshNet(ieco::NetId net, bool force_reestimate_spef) {
  if (!design_.isAttached() || !timing_.isAttached()) return false;
  if (!design_.isNetAlive(net)) {
    timing_.clearNetParasitics(net);
    cached_net_rc_.erase(net);
    cached_early_net_rc_.erase(net);
    trial_gr_cache_.erase(net);
    spef_nets_.erase(net);
    spef_scales_.erase(net);
    return false;
  }
  switch (src_) {
    case ParasiticsSrc::kNone:
      return false;
    case ParasiticsSrc::kPlacement:
      return estimateNetPlacementRc(net, /*apply_spef_scale=*/true);
    case ParasiticsSrc::kGlobalRouting:
      if (force_reestimate_spef && routing_ && routing_->isAttached() &&
          routing_->isUsingExactEgr()) {
        return estimateNetTrialGlobalRouteRc(net);
      }
      return estimateNetGlobalRouteRc(net);
    case ParasiticsSrc::kSpef:
      if (!force_reestimate_spef && isSpefNet(net)) {
        // Unmodified SPEF net retains its authoritative SPEF parasitics
        return true;
      }
      // Edited SPEF net falls back to placement Steiner RC scaled by calibrated (r_scale, c_scale)
      spef_nets_.erase(net);
      return estimateNetPlacementRc(net, /*apply_spef_scale=*/true);
  }
  return false;
}

bool ParasiticEstimator::hasBackendOnlyRc(ieco::NetId net) const {
  // Avoid copying cached trees. A cache miss can still be recovered from live GR.
  return !cached_net_rc_.contains(net) && timing_.hasNetRcTree(net) && !snapshotNetRc(net).had_rc;
}

SavedNetRc ParasiticEstimator::snapshotNetRc(ieco::NetId net) const {
  SavedNetRc snap;
  snap.net = net;
  snap.was_spef_net = isSpefNet(net);
  if (auto sit = spef_scales_.find(net); sit != spef_scales_.end()) {
    snap.had_spef_scale = true;
    snap.saved_spef_scale = sit->second.late;
    snap.saved_early_spef_scale = sit->second.early;
  }
  auto it = cached_net_rc_.find(net);
  if (it != cached_net_rc_.end()) {
    snap.had_rc = true;
    snap.tree = it->second;
  }
  auto eit = cached_early_net_rc_.find(net);
  if (eit != cached_early_net_rc_.end()) {
    snap.has_early_rc = true;
    snap.early_tree = eit->second;
  }
  // Safety fallback: if a Post-GR net missed cached_net_rc_ (e.g. newly routed by
  // RoutingView::updateDirtyNets()), reconstruct its exact 3D GR RC tree on demand
  // so restoreNetRc() / applyIncrementalDisplacementRc() NEVER wipe wire RC to zero!
  if (!snap.had_rc && src_ == ParasiticsSrc::kGlobalRouting && routing_ && routing_->isAttached() &&
      design_.isNetAlive(net)) {
    extractGlobalRouteRc(routing_->netRouteTree(net), snap);
  }
  return snap;
}

void ParasiticEstimator::restoreNetRc(const SavedNetRc& saved) {
  if (saved.net == ieco::kInvalidId) return;
  if (saved.was_spef_net) {
    spef_nets_.insert(saved.net);
  } else {
    spef_nets_.erase(saved.net);
  }
  if (saved.had_spef_scale) {
    spef_scales_[saved.net] = {saved.saved_spef_scale, saved.saved_early_spef_scale};
  } else {
    spef_scales_.erase(saved.net);
  }
  if (saved.had_rc && design_.isNetAlive(saved.net)) {
    if (saved.has_early_rc) {
      timing_.setNetRcTreeForCorner(ieco::CornerMode::kLate, saved.tree);
      timing_.setNetRcTreeForCorner(ieco::CornerMode::kEarly, saved.early_tree);
      cached_early_net_rc_[saved.net] = saved.early_tree;
    } else {
      timing_.setNetRcTree(saved.tree);
      cached_early_net_rc_.erase(saved.net);
    }
    cached_net_rc_[saved.net] = saved.tree;
  } else {
    timing_.clearNetParasitics(saved.net);
    cached_net_rc_.erase(saved.net);
    cached_early_net_rc_.erase(saved.net);
  }
}

void ParasiticEstimator::eraseNetRc(ieco::NetId net) {
  if (net == ieco::kInvalidId) return;
  timing_.clearNetParasitics(net);
  cached_net_rc_.erase(net);
  cached_early_net_rc_.erase(net);
  trial_gr_cache_.erase(net);
  spef_nets_.erase(net);
  spef_scales_.erase(net);
}

void ParasiticEstimator::eraseNetsFrom(ieco::NetId high_water_net_id) {
  if (high_water_net_id == ieco::kInvalidId) return;
  std::unordered_set<ieco::NetId> to_erase;
  const uint32_t slots = design_.numNetSlots();
  for (uint32_t nid = high_water_net_id; nid < slots; ++nid) {
    to_erase.insert(static_cast<ieco::NetId>(nid));
  }
  for (const auto& [nid, _] : cached_net_rc_) {
    if (nid >= high_water_net_id) to_erase.insert(nid);
  }
  for (const auto& [nid, _] : cached_early_net_rc_) {
    if (nid >= high_water_net_id) to_erase.insert(nid);
  }
  for (const auto& [nid, _] : trial_gr_cache_) {
    if (nid >= high_water_net_id) to_erase.insert(nid);
  }
  for (ieco::NetId nid : spef_nets_) {
    if (nid >= high_water_net_id) to_erase.insert(nid);
  }
  for (const auto& [nid, _] : spef_scales_) {
    if (nid >= high_water_net_id) to_erase.insert(nid);
  }
  for (ieco::NetId nid : to_erase) {
    eraseNetRc(nid);
  }
}

double ParasiticEstimator::effectiveEarlySignalResOhmPerM() const {
  if (opts_.early_signal_res_ohm_per_m > 0.0) return opts_.early_signal_res_ohm_per_m;
  if (has_split_early_rc_ && !resolved_early_layer_rc_.empty()) {
    double sum = 0.0;
    size_t cnt = 0;
    for (const auto& e : resolved_early_layer_rc_) {
      if (e.res_ohm_per_m > 0.0) {
        sum += e.res_ohm_per_m;
        ++cnt;
      }
    }
    if (cnt > 0) return sum / static_cast<double>(cnt);
  }
  return eff_sig_r_per_m_;
}

double ParasiticEstimator::effectiveEarlySignalCapFPerM() const {
  if (opts_.early_signal_cap_f_per_m > 0.0) return opts_.early_signal_cap_f_per_m;
  if (has_split_early_rc_ && !resolved_early_layer_rc_.empty()) {
    double sum = 0.0;
    size_t cnt = 0;
    for (const auto& e : resolved_early_layer_rc_) {
      if (e.cap_f_per_m > 0.0) {
        sum += e.cap_f_per_m;
        ++cnt;
      }
    }
    if (cnt > 0) return sum / static_cast<double>(cnt);
  }
  return eff_sig_c_per_m_;
}

bool ParasiticEstimator::applyIncrementalDisplacementRc(
    ieco::NetId net, const SavedNetRc& base_snap, int64_t orig_hpwl_dbu, int64_t cur_hpwl_dbu,
    std::span<const std::pair<ieco::PinId, int64_t>> moved_pin_disps_dbu) {
  if (!design_.isAttached() || !timing_.isAttached() || !design_.isNetAlive(net)) return false;
  if (!base_snap.had_rc || base_snap.tree.node_pins.empty()) {
    return estimateNetPlacementRc(net, /*apply_spef_scale=*/true);
  }
  if (moved_pin_disps_dbu.empty()) return true;

  const double dbu = std::max(1.0, static_cast<double>(design_.dbuPerMicron()));
  const double dbu_to_m = 1e-6 / dbu;
  const int64_t shrink_margin = static_cast<int64_t>(std::max(1, design_.siteWidthDbu())) * 2;
  const bool net_shrank = (orig_hpwl_dbu > 0 && cur_hpwl_dbu + shrink_margin < orig_hpwl_dbu);

  auto adjustTree = [&](const ieco::NetRcTree& src, double r_per_m,
                        double c_per_m) -> ieco::NetRcTree {
    ieco::NetRcTree adj = src;
    if (net_shrank) {
      // Conservative damped shrink on 3D GR nets: moving a gate slightly does not erase
      // vias or congestion detours; credit at most 35% of the HPWL reduction (floor 0.8425)
      // to eliminate phantom 2D-vs-3D GateMove speedups.
      const double raw_ratio = std::clamp(
          static_cast<double>(std::max<int64_t>(1, cur_hpwl_dbu)) /
              static_cast<double>(std::max<int64_t>(1, orig_hpwl_dbu)),
          0.55, 1.0);
      const double ratio = 1.0 - 0.35 * (1.0 - raw_ratio);
      for (auto& seg : adj.segments) {
        seg.resistance_ohm *= ratio;
        seg.capacitance_f *= ratio;
      }
      for (double& nc : adj.node_cap_f) {
        nc *= ratio;
      }
      return adj;
    }

    const int64_t delta_hpwl = std::max<int64_t>(0, cur_hpwl_dbu - orig_hpwl_dbu);
    const double per_pin_hpwl =
        static_cast<double>(delta_hpwl) / static_cast<double>(moved_pin_disps_dbu.size());
    for (const auto& [mp, disp_dbu] : moved_pin_disps_dbu) {
      if (disp_dbu <= 0) continue;
      // Use max(pin displacement, equal share of HPWL growth) so large Abacus neighbor shoves
      // accurately incur wire resistance & capacitance right at the displaced pin branch.
      const double stub_m = std::max(static_cast<double>(disp_dbu), per_pin_hpwl) * dbu_to_m;
      if (stub_m <= 0.0) continue;
      for (size_t u = 0; u < adj.node_pins.size(); ++u) {
        if (adj.node_pins[u] == mp) {
          const uint32_t v = static_cast<uint32_t>(adj.node_pins.size());
          adj.node_pins[u] = ieco::kInvalidId;
          adj.node_pins.push_back(mp);
          adj.node_cap_f.push_back(0.0);
          ieco::NetRcSegment seg;
          seg.u = static_cast<uint32_t>(u);
          seg.v = v;
          seg.resistance_ohm = stub_m * r_per_m;
          seg.capacitance_f = stub_m * c_per_m;
          adj.segments.push_back(seg);
          break;
        }
      }
    }
    return adj;
  };

  ieco::NetRcTree adj_late = adjustTree(base_snap.tree, eff_sig_r_per_m_, eff_sig_c_per_m_);
  if (base_snap.has_early_rc) {
    ieco::NetRcTree adj_early = adjustTree(base_snap.early_tree, effectiveEarlySignalResOhmPerM(),
                                           effectiveEarlySignalCapFPerM());
    timing_.setNetRcTreeForCorner(ieco::CornerMode::kLate, adj_late);
    timing_.setNetRcTreeForCorner(ieco::CornerMode::kEarly, adj_early);
    cached_early_net_rc_[net] = std::move(adj_early);
  } else {
    timing_.setNetRcTree(adj_late);
    cached_early_net_rc_.erase(net);
  }
  cached_net_rc_[net] = std::move(adj_late);
  return true;
}

// ============================================================================
// IncrementalParasiticsGuard
// ============================================================================

IncrementalParasiticsGuard::IncrementalParasiticsGuard(ParasiticEstimator& estimator,
                                                       ieco::EventBus& bus)
    : estimator_(estimator), bus_(bus) {
  bus_.subscribe(this);
}

IncrementalParasiticsGuard::~IncrementalParasiticsGuard() { bus_.unsubscribe(this); }

void IncrementalParasiticsGuard::markDirtyNet(ieco::NetId net) {
  if (net != ieco::kInvalidId) dirty_nets_.insert(net);
}

void IncrementalParasiticsGuard::markIncidentNets(ieco::InstId inst) {
  auto& dv = estimator_.design();
  if (!dv.isAttached() || !dv.isInstAlive(inst)) return;
  for (ieco::PinId p : dv.instPins(inst)) {
    const ieco::NetId nid = dv.pinNet(p);
    if (nid != ieco::kInvalidId) dirty_nets_.insert(nid);
  }
}

uint32_t IncrementalParasiticsGuard::update(bool update_timing) {
  uint32_t refreshed = 0;
  for (ieco::NetId nid : dirty_nets_) {
    if (estimator_.refreshNet(nid, /*force_reestimate_spef=*/true)) {
      ++refreshed;
    }
  }
  dirty_nets_.clear();
  if (update_timing && estimator_.timing().isAttached()) {
    estimator_.timing().updateIncremental();
  }
  return refreshed;
}

void IncrementalParasiticsGuard::onInstMoved(ieco::InstId inst, ieco::PointDbu, ieco::Orient,
                                             ieco::PointDbu, ieco::Orient) {
  markIncidentNets(inst);
}

void IncrementalParasiticsGuard::onMasterChanged(ieco::InstId inst, ieco::MasterId,
                                                 ieco::MasterId) {
  markIncidentNets(inst);
}

void IncrementalParasiticsGuard::onPinConnected(ieco::PinId, ieco::NetId net) {
  markDirtyNet(net);
}

void IncrementalParasiticsGuard::onPinDisconnected(ieco::PinId, ieco::NetId net) {
  markDirtyNet(net);
}

void IncrementalParasiticsGuard::onNetDestroyed(ieco::NetId net) { markDirtyNet(net); }

}  // namespace ecc_placeopt::analysis
