// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/buffering/gobi.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <unordered_map>

#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/opt/buffering/buffered_net.hpp"
#include "ecc_placeopt/opt/buffering/gobi_cuda.hpp"
#include "ecc_placeopt/opt/buffering/van_ginneken.hpp"

namespace ecc_placeopt::opt {
namespace {

struct FlatNetMapping {
  ieco::NetId net = ieco::kInvalidId;
  std::unordered_map<int, ieco::PointDbu> new_id_to_loc;
  std::unordered_map<int, ieco::PinId> new_id_to_pin;
};

int collectHostNodesRec(const BufferedNetPtr& node, int depth, int context_id,
                        int& next_old_id, std::vector<gobi::HostNode>& out_nodes,
                        std::unordered_map<int, ieco::PinId>& old_to_pin) {
  if (!node) return 0;
  gobi::HostNode hn;
  hn.old_id = ++next_old_id;
  hn.x = static_cast<double>(node->loc.x);
  hn.y = static_cast<double>(node->loc.y);
  hn.depth = depth;
  hn.context_id = context_id;

  if (node->type == BufferedNetType::kLoad) {
    hn.type = 0;  // SINK
    hn.cap = std::max(0.0, static_cast<double>(node->cap_f));
    hn.rat_or_res = std::isfinite(node->required_s)
                        ? static_cast<double>(node->required_s) * gobi::scale
                        : 0.0;
    old_to_pin[hn.old_id] = node->load_pin;
    out_nodes.push_back(hn);
    return hn.old_id;
  }
  if (node->type == BufferedNetType::kJunction) {
    const int l = collectHostNodesRec(node->left, depth + 1, context_id, next_old_id, out_nodes, old_to_pin);
    const int r = collectHostNodesRec(node->right, depth + 1, context_id, next_old_id, out_nodes, old_to_pin);
    if (l == 0) return r;
    if (r == 0) return l;
    hn.type = 2;  // JUNCTION
    hn.left_old = l;
    hn.right_old = r;
    out_nodes.push_back(hn);
    return hn.old_id;
  }
  const int c = collectHostNodesRec(node->left, depth + 1, context_id, next_old_id, out_nodes, old_to_pin);
  if (c == 0) return 0;
  hn.type = 1;  // WIRE
  hn.left_old = c;
  hn.cap = std::max(0.0, node->wire_cap_f);
  hn.rat_or_res = std::max(0.0, node->wire_res_ohm);
  out_nodes.push_back(hn);
  return hn.old_id;
}

void buildPlanFromGobiResult(int node_id, const gobi::HostGraph& graph,
                             const std::unordered_map<int, int>& buf_at_node,
                             const std::vector<ieco::MasterId>& buf_masters,
                             const FlatNetMapping& mapping,
                             std::vector<ieco::BufferTreeNode>& plan_nodes,
                             std::vector<ieco::PinId>& direct_loads,
                             std::vector<size_t>& child_bufs) {
  if (node_id < 0 || node_id >= graph.num_nodes) return;
  const int t = graph.type[static_cast<size_t>(node_id)];
  if (t == 0) {  // SINK
    auto it = mapping.new_id_to_pin.find(node_id);
    if (it != mapping.new_id_to_pin.end() && it->second != ieco::kInvalidId) {
      direct_loads.push_back(it->second);
    }
    return;
  }
  if (t == 2) {  // JUNCTION
    buildPlanFromGobiResult(graph.left[static_cast<size_t>(node_id)], graph, buf_at_node,
                            buf_masters, mapping, plan_nodes, direct_loads, child_bufs);
    buildPlanFromGobiResult(graph.right[static_cast<size_t>(node_id)], graph, buf_at_node,
                            buf_masters, mapping, plan_nodes, direct_loads, child_bufs);
    return;
  }
  auto bit = buf_at_node.find(node_id);
  if (bit != buf_at_node.end() && bit->second >= 0 &&
      static_cast<size_t>(bit->second) < buf_masters.size()) {
    std::vector<ieco::PinId> sub_loads;
    std::vector<size_t> sub_children;
    buildPlanFromGobiResult(graph.left[static_cast<size_t>(node_id)], graph, buf_at_node,
                            buf_masters, mapping, plan_nodes, sub_loads, sub_children);
    if (!sub_loads.empty() || !sub_children.empty()) {
      ieco::BufferTreeNode bn;
      bn.master = buf_masters[static_cast<size_t>(bit->second)];
      auto lit = mapping.new_id_to_loc.find(node_id);
      if (lit != mapping.new_id_to_loc.end()) bn.location = lit->second;
      bn.loads = std::move(sub_loads);
      bn.children = std::move(sub_children);
      const size_t idx = plan_nodes.size();
      plan_nodes.push_back(std::move(bn));
      child_bufs.push_back(idx);
    }
  } else {
    buildPlanFromGobiResult(graph.left[static_cast<size_t>(node_id)], graph, buf_at_node,
                            buf_masters, mapping, plan_nodes, direct_loads, child_bufs);
  }
}

}  // namespace

GobiSolutions solveGobiForest(
    std::span<const ieco::NetId> nets, const ieco::DesignView& design,
    const ieco::TimingView& timing, const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    const ieco::RoutingView* routing, const GobiOptions& opts) {
  GobiSolutions out;
  if (nets.empty()) return out;

  const auto reps = buildDualPolarityRepeaters(design, timing, candidates, scale,
                                               /*include_inverters=*/false,
                                               opts.max_repeaters_in_lib);
  std::vector<gobi::Buffer> gobi_bufs;
  std::vector<ieco::MasterId> buf_masters;
  for (const auto& r : reps) {
    if (r.is_inverter) continue;
    gobi_bufs.push_back({0.5 * (r.drive_res_rise_ohm + r.drive_res_fall_ohm),
                         r.input_cap_f,
                         0.5 * (r.intrinsic_rise_s + r.intrinsic_fall_s) * gobi::scale});
    buf_masters.push_back(r.master);
  }
  if (gobi_bufs.empty()) return out;

  // Try GPU GOBI path when available and requested.
  if (opts.prefer_cuda && gobi::gobiCudaAvailable()) {
    try {
      auto graph = std::make_shared<gobi::HostGraph>();
      auto buf_lib = std::make_shared<std::vector<gobi::Buffer>>(gobi_bufs);
      std::vector<double> drv_res;
      std::vector<int> root_old_ids;
      std::vector<FlatNetMapping> mappings;
      std::unordered_map<int, ieco::PinId> old_to_pin;
      int next_old_id = 0;

      for (ieco::NetId net : nets) {
        if (abc_bridge::isProtectedOrClockOrTristateNet(design, timing, net)) {
          continue;
        }
        const ieco::PinId dp = design.netDriverPin(net);
        if (dp == ieco::kInvalidId) continue;
        const auto bnet = buildBufferedNetTree(net, design, timing, parasitics, routing,
                                               opts.use_gr_routes);
        if (!bnet) continue;
        const size_t before_sz = graph->all_nodes.size();
        const int ctx_id = static_cast<int>(mappings.size());
        const int root_old = collectHostNodesRec(bnet, 0, ctx_id, next_old_id,
                                                 graph->all_nodes, old_to_pin);
        if (root_old <= 0) {
          graph->all_nodes.resize(before_sz);
          continue;
        }
        int max_d = 0;
        for (size_t k = before_sz; k < graph->all_nodes.size(); ++k) {
          max_d = std::max(max_d, graph->all_nodes[k].depth);
        }
        for (size_t k = before_sz; k < graph->all_nodes.size(); ++k) {
          graph->all_nodes[k].level = max_d - graph->all_nodes[k].depth;
        }
        graph->global_max_level = std::max(graph->global_max_level, max_d);
        root_old_ids.push_back(root_old);
        const ieco::InstId di = design.pinInst(dp);
        const double r_drv =
            (di != ieco::kInvalidId && design.isInstAlive(di))
                ? std::max(1.0, static_cast<double>(
                                    timing.masterDriveResistance(design.instMaster(di))))
                : 50.0;
        drv_res.push_back(r_drv);
        FlatNetMapping fm;
        fm.net = net;
        mappings.push_back(std::move(fm));
      }

      out.nets_collected = static_cast<uint32_t>(mappings.size());
      if (!mappings.empty() && !graph->all_nodes.empty()) {
        std::sort(graph->all_nodes.begin(), graph->all_nodes.end(),
                  [](const gobi::HostNode& a, const gobi::HostNode& b) {
                    if (a.level != b.level) return a.level < b.level;
                    if (a.type != b.type) return a.type < b.type;
                    return a.old_id < b.old_id;
                  });
        const int n = static_cast<int>(graph->all_nodes.size());
        graph->resize(n);
        graph->context_id.resize(static_cast<size_t>(n));
        graph->level_metas.assign(static_cast<size_t>(graph->global_max_level + 1),
                                  gobi::LevelMeta{});

        std::unordered_map<int, int> old_to_new;
        old_to_new.reserve(static_cast<size_t>(n) * 2);
        for (int i = 0; i < n; ++i) {
          auto& hn = graph->all_nodes[static_cast<size_t>(i)];
          hn.new_id = i;
          old_to_new[hn.old_id] = i;
          auto& meta = graph->level_metas[static_cast<size_t>(hn.level)];
          if (meta.start_node < 0) meta.start_node = i;
          meta.end_node = i + 1;
          if (hn.type == 0) ++meta.sink_count;
          else if (hn.type == 1) ++meta.wire_count;
          else if (hn.type == 2) ++meta.junc_count;
        }
        for (int i = 0; i < n; ++i) {
          const auto& hn = graph->all_nodes[static_cast<size_t>(i)];
          graph->type[static_cast<size_t>(i)] = hn.type;
          graph->left[static_cast<size_t>(i)] = hn.left_old > 0 ? old_to_new[hn.left_old] : -1;
          graph->right[static_cast<size_t>(i)] = hn.right_old > 0 ? old_to_new[hn.right_old] : -1;
          graph->cap[static_cast<size_t>(i)] = hn.cap;
          graph->rat_or_res[static_cast<size_t>(i)] = hn.rat_or_res;
          graph->context_id[static_cast<size_t>(i)] = hn.context_id;
          auto& fm = mappings[static_cast<size_t>(hn.context_id)];
          fm.new_id_to_loc[i] = {static_cast<int32_t>(std::llround(hn.x)),
                                 static_cast<int32_t>(std::llround(hn.y))};
          auto pit = old_to_pin.find(hn.old_id);
          if (pit != old_to_pin.end()) fm.new_id_to_pin[i] = pit->second;
        }
        for (int old_r : root_old_ids) {
          const int new_r = old_to_new[old_r];
          graph->root.push_back(new_r);
          graph->root_level.push_back(graph->all_nodes[static_cast<size_t>(new_r)].level);
        }

        gobi::CudaContext ctx;
        ctx.h_graph = graph;
        ctx.buffer_library = buf_lib;
        ctx.h_driver_res = drv_res;
        ctx.results.resize(mappings.size());
        for (auto& r : ctx.results) r = std::make_shared<gobi::Result>();

        gobi::gobiCudaSolve(ctx);
        out.backend_used = "gobi_cuda";
        for (size_t i = 0; i < mappings.size(); ++i) {
          if (!ctx.results[i] || ctx.results[i]->inserted_buffers.empty()) continue;
          std::unordered_map<int, int> buf_map;
          for (const auto& br : ctx.results[i]->inserted_buffers) {
            buf_map[br.node_id] = br.buffer_type;
          }
          ieco::BufferTreePlan plan;
          plan.net = mappings[i].net;
          std::vector<ieco::PinId> direct_loads;
          std::vector<size_t> children;
          buildPlanFromGobiResult(graph->root[i], *graph, buf_map, buf_masters, mappings[i],
                                  plan.nodes, direct_loads, children);
          if (!plan.nodes.empty()) out.plans.push_back(std::move(plan));
        }
        return out;
      }
    } catch (const std::exception& e) {
      out.cuda_fallback = e.what();
    }
  }

  // Fallback to Van Ginneken forest solver (CUDA or bit-exact CPU).
  VgForestOptions vg_opts;
  vg_opts.prefer_cuda = opts.prefer_cuda;
  vg_opts.use_gr_routes = opts.use_gr_routes;
  vg_opts.max_repeaters_in_lib = opts.max_repeaters_in_lib;
  const auto vg = solveVgForest(nets, design, timing, parasitics, scale, candidates, routing,
                                vg_opts);
  out.plans = vg.plans;
  out.nets_collected = vg.nets_collected;
  out.backend_used = vg.backend_used;
  if (out.cuda_fallback.empty()) out.cuda_fallback = vg.cuda_fallback;
  return out;
}

namespace {

uint32_t maxBufferTreeDepth(const ieco::BufferTreePlan& plan) {
  const size_t n = plan.nodes.size();
  if (n == 0) return 0;
  std::vector<uint32_t> memo(n, 0);
  std::function<uint32_t(size_t, uint32_t)> dfs = [&](size_t idx, uint32_t guard) -> uint32_t {
    if (idx >= n || guard > n) return 0;
    if (memo[idx] != 0) return memo[idx];
    uint32_t best = 0;
    for (size_t ch : plan.nodes[idx].children) {
      best = std::max(best, dfs(ch, guard + 1));
    }
    memo[idx] = 1 + best;
    return memo[idx];
  };
  uint32_t max_d = 0;
  for (size_t i = 0; i < n; ++i) max_d = std::max(max_d, dfs(i, 0));
  return max_d;
}

double netHpwlUm(const ieco::DesignView& design, ieco::NetId nid) {
  const auto pins = design.netPins(nid);
  if (pins.size() < 2) return 0.0;
  int32_t min_x = std::numeric_limits<int32_t>::max();
  int32_t max_x = std::numeric_limits<int32_t>::min();
  int32_t min_y = std::numeric_limits<int32_t>::max();
  int32_t max_y = std::numeric_limits<int32_t>::min();
  for (ieco::PinId p : pins) {
    if (!design.isPinAlive(p)) continue;
    const auto loc = design.pinLocation(p);
    min_x = std::min(min_x, loc.x);
    max_x = std::max(max_x, loc.x);
    min_y = std::min(min_y, loc.y);
    max_y = std::max(max_y, loc.y);
  }
  if (min_x > max_x) return 0.0;
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  return (static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y)) / dbu;
}

}  // namespace

GobiRunResult runGobiBuffering(analysis::LocalConeEvaluator& eval,
                               const analysis::TechDesignScale& scale,
                               const CellCandidates& candidates,
                               const GobiOptions& opts) {
  GobiRunResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();
  const auto before_m = timing.globalMetrics();
  res.wns_before_s = before_m.setup_wns;
  res.tns_before_s = before_m.setup_tns;

  // Gather candidate nets: negative-slack or electrically overloaded non-clock nets.
  struct NetCand {
    ieco::NetId net = ieco::kInvalidId;
    float worst_slack = 0.0f;
    bool overloaded = false;
  };
  std::vector<NetCand> cands;
  for (uint32_t nid = 0; nid < design.numNetSlots(); ++nid) {
    if (abc_bridge::isProtectedOrClockOrTristateNet(design, timing, nid)) {
      continue;
    }
    const ieco::PinId dp = design.netDriverPin(nid);
    if (dp == ieco::kInvalidId || timing.isClockPin(dp)) continue;
    const auto pins = design.netPins(nid);
    if (pins.size() < 2) continue;

    const ieco::InstId di = design.pinInst(dp);
    const float max_cap = timing.pinMaxCapLimit(dp);
    const float net_cap = timing.netTotalCap(nid, ieco::CornerMode::kLate);
    const bool has_cap_drv = std::isfinite(max_cap) && max_cap > 0.0f && net_cap > max_cap;
    if (di != ieco::kInvalidId && design.isInstAlive(di)) {
      if (design.isInstDontTouch(di)) continue;
      const ieco::MasterId dm = design.instMaster(di);
      if (timing.isMasterClockGating(dm)) continue;
      // Prevent back-to-back buffer stacking (e.g. 7x gobi_buf chains)!
      if ((timing.isMasterBuffer(dm) || timing.isMasterInverter(dm)) && !has_cap_drv) {
        continue;
      }
    }
    // Skip short 2-pin nets unless they have an active cap DRV.
    if (pins.size() == 2 && !has_cap_drv && netHpwlUm(design, nid) < 150.0) {
      continue;
    }

    const float slack = timing.pinWorstSlack(dp, ieco::CornerMode::kLate);
    bool overloaded = false;
    if (opts.include_electrically_overloaded) {
      const float r_drv = (di != ieco::kInvalidId && design.isInstAlive(di))
                              ? timing.masterDriveResistance(design.instMaster(di))
                              : 50.0f;
      const float slew_r = timing.pinSlew(dp, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float slew_f = timing.pinSlew(dp, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      overloaded = scale.isElectricallyOverloaded(r_drv, net_cap, std::max(slew_r, slew_f));
    }
    if ((std::isfinite(slack) && slack < opts.slack_cutoff_s) || overloaded) {
      cands.push_back({nid, std::isfinite(slack) ? slack : 0.0f, overloaded});
    }
  }
  std::sort(cands.begin(), cands.end(), [](const NetCand& a, const NetCand& b) {
    if (a.overloaded != b.overloaded) return a.overloaded > b.overloaded;
    return a.worst_slack < b.worst_slack;
  });
  if (cands.size() > opts.max_nets) cands.resize(opts.max_nets);

  std::vector<ieco::NetId> selected_nets;
  selected_nets.reserve(cands.size());
  for (const auto& c : cands) selected_nets.push_back(c.net);

  const ieco::RoutingView* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;
  const auto sol = solveGobiForest(selected_nets, design, timing, eval.parasitics(), scale,
                                   candidates, rv, opts);
  res.nets_collected = sol.nets_collected;
  res.plans_generated = static_cast<uint32_t>(sol.plans.size());
  res.backend_used = sol.backend_used;

  for (const auto& plan : sol.plans) {
    if (res.plans_committed >= opts.max_commits) break;
    if (!design.isNetAlive(plan.net) || plan.nodes.empty()) continue;
    const auto npins = design.netPins(plan.net);
    const uint32_t plan_depth = maxBufferTreeDepth(plan);
    const double hpwl = netHpwlUm(design, plan.net);
    // Reject deep serial repeater chains (prevent 5-7 back-to-back gobi_buf stacking!).
    if (plan_depth > 2 || (npins.size() <= 2 && hpwl < 400.0 && plan_depth > 1)) {
      continue;
    }
    const ieco::PinId dp = design.netDriverPin(plan.net);
    const ieco::InstId di = (dp != ieco::kInvalidId) ? design.pinInst(dp) : ieco::kInvalidId;
    std::vector<ieco::InstId> seeds;
    if (di != ieco::kInvalidId && design.isInstAlive(di)) seeds.push_back(di);
    std::vector<ieco::PinId> watched;
    for (ieco::PinId p : npins) {
      if (p != dp) watched.push_back(p);
    }
    const auto base_local = eval.measureCone(watched, {&plan.net, 1});

    analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, {&plan.net, 1});
    ieco::BufferInsertionOptions bio;
    bio.buffer_name_prefix = "gobi_buf";
    bio.net_name_prefix = "gobi_net";
    const auto edits = design.applyBufferTree(plan, bio);
    if (!edits.ok || edits.insertions.empty()) continue;
    std::vector<ieco::NetId> created_nets;
    for (const auto& ins : edits.insertions) {
      if (ins.output_net != ieco::kInvalidId) {
        trial.trackCreatedNet(ins.output_net);
        created_nets.push_back(ins.output_net);
      }
      if (eval.abacus() && ins.buffer != ieco::kInvalidId) {
        const auto loc = design.instLocation(ins.buffer);
        eval.abacus()->insertCell(ins.buffer, loc.x, loc.y);
      }
    }
    if (eval.abacus() && !trial.flushAbacusMoves()) continue;
    const auto trial_m = trial.evaluateTrial(watched, created_nets);
    const bool improved_timing =
        (trial_m.cone_worst_slack > base_local.cone_worst_slack + opts.min_gain_s) ||
        (trial_m.global_wns > base_local.global_wns + opts.min_gain_s);
    const bool drv_improved = trial_m.totalLocalDrv() < base_local.totalLocalDrv();
    const bool no_reg = trial_m.global_wns >= base_local.global_wns - 1e-12f &&
                        trial_m.cone_worst_slack >= base_local.cone_worst_slack - 1e-12f &&
                        trial_m.totalLocalDrv() <= base_local.totalLocalDrv();
    if ((improved_timing && no_reg) || drv_improved) {
      trial.commit();
      ++res.plans_committed;
      res.buffers_inserted += static_cast<uint32_t>(edits.insertions.size());
    }
  }

  if (res.plans_committed > 0) {
    timing.updateIncremental();
  }
  const auto after_m = timing.globalMetrics();
  res.wns_after_s = after_m.setup_wns;
  res.tns_after_s = after_m.setup_tns;
  return res;
}

}  // namespace ecc_placeopt::opt
