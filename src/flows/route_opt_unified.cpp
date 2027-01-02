// SPDX-License-Identifier: MIT
#include "ecc_placeopt/flows/route_opt_unified.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/io/export_sanitizer.h"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/clock/useful_skew.hpp"
#include "ecc_placeopt/flows/ccopt_unified.hpp"
#include "ecc_placeopt/flows/place_opt_unified.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/legalizer/legalize_core.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/candidates/delay_penalty.hpp"
#include "ecc_placeopt/opt/repair/analytical_sizer.hpp"
#include "ecc_placeopt/opt/repair/area_recovery.hpp"
#include "ecc_placeopt/opt/repair/cone_opt.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"

namespace ecc_placeopt::flows {

bool preservesAdditionalSetupHold(const ieco::TrialTimingResult& after,
                                  const ieco::TrialTimingResult& original,
                                  const ieco::TrialTimingResult& latest, float hold_margin_s) {
  constexpr float noise_s = 1e-12f;
  auto rawHold = [](const auto& r) {
    return std::isfinite(r.raw_hold_wns) ? r.raw_hold_wns : r.metrics.hold_wns;
  };
  const float floor_s = opt::detail::computeAchievedHoldFloor(
      std::max(rawHold(original), rawHold(latest)), hold_margin_s);
  return (floor_s <= 0.0f || rawHold(after) >= floor_s - noise_s) &&
         after.metrics.hold_wns >= std::max(original.metrics.hold_wns, latest.metrics.hold_wns) - noise_s &&
         after.metrics.hold_tns >= std::max(original.metrics.hold_tns, latest.metrics.hold_tns) - noise_s;
}

namespace {

bool shouldRunStage(UnifiedStage stage, const UnifiedFlowConfig& cfg) {
  return cfg.resume_from == UnifiedStage::kNone ||
         static_cast<uint8_t>(stage) >= static_cast<uint8_t>(cfg.resume_from);
}

bool shouldStopAfter(UnifiedStage stage, const UnifiedFlowConfig& cfg) {
  return cfg.stop_after != UnifiedStage::kNone && cfg.stop_after == stage;
}

// The early GR reader accepts integer/boolean JSON settings as well as strings.
// The native full-route wrapper accepts strings only, including its override map.
std::map<std::string, std::string> nativeRouteOptions(
    const UnifiedFlowConfig& cfg,
    const std::vector<ieco::RoutingLayerInfo>& routing_layers) {
  std::ifstream input(cfg.rt_config_file);
  if (!input) throw std::runtime_error("cannot open RT config " + cfg.rt_config_file.string());
  const auto config = nlohmann::json::parse(input);
  const auto& rt = config.at("RT");
  if (!rt.is_object()) throw std::invalid_argument("expected an RT object in routing config");
  std::map<std::string, std::string> options;
  for (const char* key : {"-temp_directory_path", "-bottom_routing_layer", "-top_routing_layer",
                          "-thread_number", "-output_inter_result", "-enable_timing", "-output_csv"}) {
    if (!rt.contains(key) || rt.at(key).is_null()) continue;
    const auto& value = rt.at(key);
    if (value.is_string()) {
      options[key] = value.get<std::string>();
    } else if (value.is_boolean()) {
      options[key] = value.get<bool>() ? "1" : "0";
    } else if (value.is_number_integer()) {
      options[key] = value.dump();
    } else {
      throw std::invalid_argument(std::string("unsupported JSON value type for RT option ") + key);
    }
  }
  auto resolveLayerName = [&](int32_t idx) -> std::string {
    for (const auto& rl : routing_layers) {
      if (rl.layer_index == idx) return rl.name;
    }
    if (idx >= 0 && static_cast<size_t>(idx) < routing_layers.size()) {
      return routing_layers[static_cast<size_t>(idx)].name;
    }
    return {};
  };
  if (cfg.min_route_layer > 0) {
    const std::string lname = resolveLayerName(cfg.min_route_layer);
    if (!lname.empty()) options["-bottom_routing_layer"] = lname;
  }
  if (cfg.max_route_layer >= 0) {
    const std::string lname = resolveLayerName(cfg.max_route_layer);
    if (!lname.empty()) options["-top_routing_layer"] = lname;
  }
  for (const auto& [key, value] : cfg.rt_overrides) {
    if (!value.empty()) options[key] = value;
  }
  return options;
}

// Without --checkpoint-dir, keep the intermediate DEF private to this run.
struct TemporaryRouteDef {
  std::filesystem::path path;
  void create() {
    auto dir = (std::filesystem::temp_directory_path() / "ecc-post-gr-XXXXXX").string();
    if (!::mkdtemp(dir.data())) throw std::runtime_error("cannot create Post-GR temporary directory");
    path = std::filesystem::path(dir) / "post_gr.def";
  }
  ~TemporaryRouteDef() {
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove(path.parent_path(), ec);
  }
};

ecc_placeopt_native::NativeRtResult runFreshDetailedRoute(ieco::EcoSession& session,
                                                          const UnifiedFlowConfig& cfg,
                                                          std::filesystem::path def) {
  const std::vector<ieco::RoutingLayerInfo> routing_layers =
      session.design().isAttached() ? session.design().routingLayers()
                                    : std::vector<ieco::RoutingLayerInfo>{};
  const auto options = nativeRouteOptions(cfg, routing_layers);
  // A standalone --resume-from detailed_route already loaded the requested DEF.
  const bool reload = cfg.resume_from != UnifiedStage::kDetailedRoute;
  TemporaryRouteDef tmp;
  if (reload && def.empty()) {
    tmp.create();
    def = tmp.path;
    if (!session.design().flushToIdb() || !ecc_placeopt_native::saveDef(def)) {
      throw std::runtime_error("failed to export Post-GR DEF " + def.string());
    }
  }

  // Detach aborts resident GR without uploading its guides. Release all iDB
  // consumers before readDef replaces the design and resets the DEF grids.
  session.flushAllAndDetach();
  if (reload) {
    ecc_placeopt_native::destroyPlaceTiming();
    std::clog << "[iECO-DR] mode=fresh reload_def=" << def << std::endl;
    if (!std::filesystem::is_regular_file(def) || !std::filesystem::file_size(def) ||
        !ecc_placeopt_native::readDef(def)) {
      throw std::runtime_error("failed to reload Post-GR DEF " + def.string());
    }
    io::pruneEmptyPowerGroundStubNets();
  } else {
    std::clog << "[iECO-DR] mode=fresh source=input_def" << std::endl;
  }
  const auto result = ecc_placeopt_native::runNativeRouting({}, options);
  if (!result.ok) throw std::runtime_error("full iRT failed: " + result.message);
  return result;
}

void extractAllGrParasitics(ieco::RoutingView& routing,
                            analysis::ParasiticEstimator& parasitics) {
  if (!routing.isAttached()) return;
  auto& timing = parasitics.timing();
  const bool include_clocks = timing.isPropagatedClock();
  // Always extract 3D GR RC THROUGH ParasiticEstimator so `cached_net_rc_` and
  // `cached_early_net_rc_` stay 100% synced with TimingView (prevents TrialScope
  // rollbacks & incremental-displacement updates from reverting to stale 2D RC!).
  parasitics.setRoutingView(&routing);
  parasitics.estimateAllGlobalRouteRc();
  parasitics.setSource(analysis::ParasiticsSrc::kGlobalRouting);
  // Critical: re-propagate propagated clock tree latencies using the newly extracted
  // 3D GR clock-net RC trees BEFORE Stage 7 ConeOpt/UsefulSkew!
  if (include_clocks) timing.setPropagatedClock(true);
  timing.updateIncremental();
}

void extractAllGrParasitics(ieco::EcoSession& session,
                            analysis::ParasiticEstimator& parasitics) {
  extractAllGrParasitics(session.routing(), parasitics);
}

struct CornerSnapshot {
  ieco::TrialTimingResult result;
  ieco::MeasuredEndpointPins pins;

  bool valid() const {
    const auto& m = result.metrics;
    return result.valid && result.complete_requireds && result.complete_drv &&
           !pins.setup.empty() && !pins.hold.empty() &&
           std::isfinite(m.setup_wns) && std::isfinite(m.setup_tns) &&
           std::isfinite(m.hold_wns) && std::isfinite(m.hold_tns);
  }

  bool preservesHold(const CornerSnapshot& before, float hold_margin_s = 0.0f,
                     const CornerSnapshot* latest = nullptr) const {
    return preservesAdditionalSetupHold(result, before.result, latest ? latest->result : before.result,
                                        hold_margin_s);
  }

  bool preserves(const CornerSnapshot& before, double setup_wns_tolerance_s,
                 double setup_tns_tolerance_s = 1e-12, float hold_margin_s = 0.0f,
                 const CornerSnapshot* latest = nullptr) const {
    const auto& a = result.metrics;
    const auto& b = before.result.metrics;
    return valid() && pins.setup == before.pins.setup && pins.hold == before.pins.hold &&
           a.setup_wns >= b.setup_wns - setup_wns_tolerance_s &&
           a.setup_tns >= b.setup_tns - setup_tns_tolerance_s &&
           preservesHold(before, hold_margin_s, latest) &&
           a.slew_violations <= b.slew_violations && a.cap_violations <= b.cap_violations &&
           a.fanout_violations <= b.fanout_violations;
  }
};

opt::RepairHoldOptions testHoldOptions(const UnifiedFlowConfig& cfg, double utilization_limit) {
  opt::RepairHoldOptions opts;
  opts.max_utilization = utilization_limit;
  opts.hold_margin_s = cfg.hold_margin_s;
  opts.setup_margin_s = cfg.setup_margin_s;
  opts.include_wider_hold_buffers = true;
  opts.extra_site_radius_rows = 44;
  opts.respect_dont_use = cfg.respect_dont_use;
  opts.respect_dont_touch = cfg.respect_dont_touch;
  return opts;
}

CornerSnapshot measureCorner(ieco::TimingView& timing) {
  return {timing.globalMetricsDetailed(), timing.measuredEndpointPins()};
}

CornerSnapshot refreshCorner(ieco::RoutingView& routing,
                              analysis::ParasiticEstimator& parasitics) {
  // A local trial pauses notifications, including those for the other STA
  // contexts. Reconcile their topology before installing post-route RC.
  parasitics.timing().reconcileReclaimedSlots();
  extractAllGrParasitics(routing, parasitics);
  return measureCorner(parasitics.timing());
}

opt::RepairSetupOptions additionalSetupOptions(
    const UnifiedFlowConfig& cfg, const analysis::TechDesignScale& scale,
    const analysis::PhysicalFieldPort& field, float setup_wns, uint32_t inst_count,
    double utilization_limit) {
  opt::RepairSetupOptions opts;
  opts.max_passes = cfg.post_gr_setup_passes;
  opts.max_paths_per_pass = 100;
  opts.max_commits = std::max(1024u, inst_count / 6u);
  opts.use_gr_routes = true;
  opts.independent_topology_waves = cfg.coneopt_independent_topology_waves;
  opts.per_group_band = cfg.coneopt_per_group_band;
  opts.flow_ranking = cfg.coneopt_flow_ranking;
  opts.max_utilization = std::min(utilization_limit, 0.965);
  const bool unlock_ops = cfg.post_gr_setup_search.ops;
  opts.allow_clone = unlock_ops && !cfg.post_gr_data_only;
  opts.allow_gate_move = unlock_ops;
  opts.allow_logic_restructure = unlock_ops && !cfg.post_gr_data_only;
  opts.allow_endpoint_ff = unlock_ops && !cfg.post_gr_data_only;
  if (cfg.post_gr_setup_search.sched) {
    opts.flow_ranking = true;
  }
  opts.hold_margin_s = cfg.hold_margin_s;
  opts.field_port = &field;
  opts.wns_weight = 0.8;
  opts.tns_weight = 1.4;
  opts.roi_start_mult = 0.25;
  opts.side_slack_floor_s = 0.5f * std::clamp(0.14f * scale.clk_period, 100e-12f, 260e-12f);
  opts.cone_band_s = std::max(2.5f * scale.d_fo4, std::abs(setup_wns));
  if (cfg.coneopt_slack_loss_cones || cfg.post_gr_setup_search.sched) {
    opts.cone_slack_loss_budget_s = std::min(0.85f * scale.d_fo4, 0.35f * opts.cone_band_s);
  }
  opts.max_phase_b_vg_probes = cfg.post_gr_vg_probes;
  opts.vg_policy = cfg.post_gr_vg_policy;
  opts.search = cfg.post_gr_setup_search;
  if (opts.search.needsJointVg() && opts.vg_policy != opt::VgProbePolicy::kJoint) {
    throw std::invalid_argument("VG search extensions require --post-gr-vg-policy joint");
  }
  opts.max_phase_b_iso_probes *= 4;
  opts.max_phase_b_inv2_probes *= 4;
  opts.allow_branch_split = cfg.post_gr_branch_split;
  opts.allow_logic_isolation = cfg.post_gr_logic_isolation;
  return opts;
}

// A GR wave can reroute and resize repeatedly before the outer STA check.
// Snapshot before the first edit, including nets outside the edited cones that
// the router can rip up during overflow repair. Do not reroute restored nets.
class GrRouteCheckpoint {
  class DirtyNetRecorder final : public ieco::DesignEventListener {
   public:
    void attach(ieco::DesignView* design, ieco::EventBus* bus) {
      design_ = design;
      bus_ = bus;
      if (bus_) bus_->subscribe(this);
    }
    void detach() {
      if (bus_) {
        bus_->unsubscribe(this);
        bus_ = nullptr;
      }
      design_ = nullptr;
    }
    ~DirtyNetRecorder() override { detach(); }

    size_t size() const { return touched_.size(); }
    void appendTo(std::vector<ieco::NetId>& out) const {
      out.insert(out.end(), touched_.begin(), touched_.end());
    }

    void onInstMoved(ieco::InstId inst, ieco::PointDbu, ieco::Orient, ieco::PointDbu,
                     ieco::Orient) override {
      recordIncidentNets(inst);
    }
    void onMasterChanged(ieco::InstId inst, ieco::MasterId, ieco::MasterId) override {
      recordIncidentNets(inst);
    }
    void onPinConnected(ieco::PinId, ieco::NetId net) override { recordNet(net); }
    void onPinDisconnected(ieco::PinId, ieco::NetId net) override { recordNet(net); }
    void onNetDestroyed(ieco::NetId net) override { recordNet(net); }

   private:
    void recordNet(ieco::NetId net) {
      if (net != ieco::kInvalidId) touched_.insert(net);
    }
    void recordIncidentNets(ieco::InstId inst) {
      if (!design_ || !design_->isAttached() || !design_->isInstAlive(inst)) return;
      for (ieco::PinId p : design_->instPins(inst)) {
        recordNet(design_->pinNet(p));
      }
    }

    ieco::DesignView* design_ = nullptr;
    ieco::EventBus* bus_ = nullptr;
    std::unordered_set<ieco::NetId> touched_;
  };

 public:
  explicit GrRouteCheckpoint(ieco::EcoSession& session, bool incremental = false,
                             std::span<const ieco::NetId> seed_nets = {})
      : session_(session), slots_(session.design().numNetSlots()), incremental_(incremental) {
    if (incremental_) {
      recorder_.attach(&session_.design(), &session_.eventBus());
    }
    auto& routing = session_.routing();
    if (!routing.isAttached()) return;
    checksum_ = routing.edgeDemandChecksum();
    wirelength_ = routing.totalWirelengthDbu();
    if (incremental_ && routing.isUsingExactEgr()) {
      // ExactEgr automatically journals all mutated/collateral nets into snapshot state,
      // avoiding full-chip route cloning on every bisect trial.
      snapshot_ = routing.snapshotRoutes(seed_nets);
    } else {
      std::vector<ieco::NetId> nets(slots_);
      std::iota(nets.begin(), nets.end(), 0u);
      snapshot_ = routing.snapshotRoutes(nets);
    }
    // The router owns its copy, and restoring uses the snapshot id.
    snapshot_.saved_trees.clear();
  }
  GrRouteCheckpoint(const GrRouteCheckpoint&) = delete;
  GrRouteCheckpoint& operator=(const GrRouteCheckpoint&) = delete;
  ~GrRouteCheckpoint() {
    recorder_.detach();
    if (snapshot_.snapshot_id) session_.routing().releaseSnapshot(snapshot_);
  }

  // Roll the DB back first, then remove routes for synthetic nets created in
  // the failed wave. The router must never see them as valid live nets.
  void rollback(const char* tag, ieco::EcoTransaction& tx,
                legalizer::IncrementalAbacus& abacus,
                analysis::ParasiticEstimator& parasitics) {
    const auto post_slots = session_.design().numNetSlots();
    parasitics.eraseNetsFrom(slots_);
    abacus.rollbackTx();
    tx.rollback();
    auto& routing = session_.routing();
    if (!routing.isAttached()) {
      parasitics.estimateAllPlacementRc(session_.timing().isPropagatedClock());
      session_.timing().updateIncremental();
      return;
    }
    if (!routing.restoreRoutes(snapshot_))
      throw std::runtime_error(std::string("GR checkpoint unavailable for ") + tag);
    for (ieco::NetId net = slots_; net < post_slots; ++net) routing.markDirtyNet(net);
    routing.updateDirtyNets(0);
    const bool match = routing.edgeDemandChecksum() == checksum_ &&
                       routing.totalWirelengthDbu() == wirelength_ && !routing.dirtyNetCount();
    extractAllGrParasitics(session_, parasitics);
    std::clog << "[iECO-GR-RESTORE] " << tag << " demand_wl_match=" << match
              << " ovf=" << routing.totalOverflow()
              << " wns_ps=" << session_.timing().globalMetrics().setup_wns * 1e12 << '\n';
    if (!match) {
      std::clog << "[iECO-GR-RESTORE] WARNING: " << tag
                << " post-rollback demand/WL differed slightly from snapshot; "
                   "running fallback dirty-net GR sync instead of aborting.\n";
      routing.updateDirtyNets(2);
      extractAllGrParasitics(session_, parasitics);
    }
  }

  // Incremental rollback for bisect trials: restores exact routes and refreshes GR
  // parasitics ONLY for dirty/touched nets instead of whole-chip extraction.
  void rollbackIncremental(const char* tag, ieco::EcoTransaction& tx,
                           legalizer::IncrementalAbacus& abacus,
                           analysis::ParasiticEstimator& parasitics,
                           std::span<const ieco::NetId> extra_touched = {}) {
    const auto post_slots = session_.design().numNetSlots();
    parasitics.eraseNetsFrom(slots_);
    abacus.rollbackTx();
    tx.rollback();
    auto& routing = session_.routing();
    if (!routing.isAttached()) {
      std::vector<ieco::NetId> dirty(extra_touched.begin(), extra_touched.end());
      recorder_.appendTo(dirty);
      std::sort(dirty.begin(), dirty.end());
      dirty.erase(std::unique(dirty.begin(), dirty.end()), dirty.end());
      for (ieco::NetId nid : dirty) {
        if (session_.design().isNetAlive(nid)) {
          parasitics.estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
          session_.timing().markDirtyNet(nid);
        }
      }
      session_.timing().updateIncremental();
      return;
    }
    std::vector<ieco::NetId> restored_nets;
    if (!routing.restoreRoutes(snapshot_, &restored_nets))
      throw std::runtime_error(std::string("GR checkpoint unavailable for ") + tag);
    for (ieco::NetId net = slots_; net < post_slots; ++net) routing.markDirtyNet(net);
    std::vector<ieco::NetId> post_rb_touched;
    routing.updateDirtyNets(0, &post_rb_touched);
    const bool match = routing.edgeDemandChecksum() == checksum_ &&
                       routing.totalWirelengthDbu() == wirelength_ && !routing.dirtyNetCount();
    if (match) {
      std::vector<ieco::NetId> dirty;
      dirty.reserve(extra_touched.size() + recorder_.size() + post_rb_touched.size() +
                    (routing.isUsingExactEgr() ? restored_nets.size() : 0u));
      dirty.insert(dirty.end(), extra_touched.begin(), extra_touched.end());
      recorder_.appendTo(dirty);
      dirty.insert(dirty.end(), post_rb_touched.begin(), post_rb_touched.end());
      if (routing.isUsingExactEgr()) {
        dirty.insert(dirty.end(), restored_nets.begin(), restored_nets.end());
      }
      parasitics.setRoutingView(&routing);
      parasitics.refreshGlobalRouteNetsRc(dirty, session_.timing().isPropagatedClock());
      session_.timing().updateIncremental();
    } else {
      std::clog << "[iECO-GR-RESTORE] WARNING: " << tag
                << " post-rollback demand/WL differed slightly from snapshot; "
                   "running fallback dirty-net GR sync instead of aborting.\n";
      routing.updateDirtyNets(2);
      extractAllGrParasitics(session_, parasitics);
    }
  }

 private:
  ieco::EcoSession& session_;
  uint32_t slots_;
  bool incremental_ = false;
  uint64_t checksum_ = 0;
  int64_t wirelength_ = 0;
  ieco::RouteSnapshot snapshot_;
  DirtyNetRecorder recorder_;
};

ieco::RoutingConfig buildRoutingConfig(const UnifiedFlowConfig& cfg, bool propagated_clock,
                                       const analysis::ParasiticEstimator& parasitics) {
  ieco::RoutingConfig rcfg;
  rcfg.max_overflow_iters = cfg.gr_max_overflow_iters;
  rcfg.bottom_layer = cfg.min_route_layer;
  rcfg.top_layer = cfg.max_route_layer;
  rcfg.route_clock_nets = propagated_clock;
  if (cfg.gr_setup_use_lef_rc || !cfg.setup_layer_rc.empty() || !cfg.hold_layer_rc.empty() ||
      cfg.early_captbl_resistance_only) {
    parasitics.configureRoutingRc(rcfg);
  }
  rcfg.rt_overrides = cfg.rt_overrides;
  if (!cfg.rt_config_file.empty()) {
    rcfg.rt_config_file = cfg.rt_config_file.string();
    rcfg.use_exact_egr =
        cfg.use_exact_egr &&
        !(cfg.enable_detailed_route && cfg.dr_mode == DetailedRouteMode::kResident);
  }
  return rcfg;
}

}  // namespace

// Same-drive slower-VT swaps repair violations and build hold margin without displacement.
// Only the mandatory portion of a positive hold margin can spend setup headroom.
uint32_t runZeroDispVtHoldPolish(ieco::EcoSession& session,
                                 analysis::LocalConeEvaluator& eval,
                                 const opt::CellCandidates& candidates,
                                 float hold_margin_s, float d_fo4_s, uint32_t max_swaps,
                                 float setup_margin_s) {
  auto& design = session.design();
  auto& timing = session.timing();
  const float eff_hold_target = std::max(0.0f, hold_margin_s);
  const auto m0_det = timing.globalMetricsDetailed();
  const float raw_h0 =
      std::isfinite(m0_det.raw_hold_wns) ? m0_det.raw_hold_wns : m0_det.metrics.hold_wns;
  if (raw_h0 >= eff_hold_target) return 0;

  const float eff_fo4 = std::max(d_fo4_s, 25e-12f);
  const float init_raw_setup_wns =
      std::isfinite(m0_det.raw_setup_wns) ? m0_det.raw_setup_wns : m0_det.metrics.setup_wns;
  const float init_raw_r2r_wns = opt::detail::computeRawReg2RegSetupWns(design, timing);
  const float eff_init_raw_setup_wns =
      opt::detail::effectiveRawSetupProtectionWns(init_raw_setup_wns, init_raw_r2r_wns);
  const bool has_pos_init_r2r = std::isfinite(init_raw_r2r_wns) && (init_raw_r2r_wns > 0.0f);
  const bool has_r2r_setup_guard =
      opt::detail::hasReg2RegSetupGuard(init_raw_r2r_wns, m0_det.metrics.setup_wns);
  const float vt_safety_floor = opt::detail::computeMandatoryHoldSafetyFloor(
      hold_margin_s, analysis::computePlaceableUtilization(design));
  const opt::detail::HoldCushionSetupFloor mandatory_floor{
      init_raw_setup_wns - opt::detail::holdSafetyFloorSetupAllowance(
                               init_raw_setup_wns, setup_margin_s, true),
      init_raw_r2r_wns - opt::detail::holdSafetyFloorSetupAllowance(
                             init_raw_r2r_wns, setup_margin_s, true)};
  const auto optional_floor = raw_h0 >= vt_safety_floor
                                  ? opt::detail::HoldCushionSetupFloor{init_raw_setup_wns, init_raw_r2r_wns}
                                  : mandatory_floor;
  const float vt_r2r_guard =
      raw_h0 < 0.0f && has_pos_init_r2r
          ? opt::detail::holdCushionProtectedSetupFloor(setup_margin_s, init_raw_r2r_wns)
          : mandatory_floor.r2r;
  const float pre_setup_floor = std::max(setup_margin_s, 0.0f) + 8e-12f;
  const float post_setup_floor = std::max(setup_margin_s, 0.0f) + 2e-12f;

  auto isClockComb = [&](ieco::InstId inst) -> bool {
    const std::string_view iname = design.instName(inst);
    if (iname.rfind("cts_flow_", 0) == 0 || iname.rfind("uskew_", 0) == 0) return true;
    if (timing.isMasterClockGating(design.instMaster(inst))) return true;
    if (design.isInstSequential(inst)) return false;  // Launch FFs are explicitly eligible!
    for (ieco::PinId p : design.instPins(inst)) {
      if (!design.isPinAlive(p)) continue;
      if (timing.isClockPin(p)) return true;
      const ieco::NetId n = design.pinNet(p);
      if (n != ieco::kInvalidId && design.isNetAlive(n) &&
          (design.isClockNet(n) || timing.isClockNet(n))) {
        return true;
      }
    }
    return false;
  };

  uint32_t swapped = 0;
  for (int pass = 0; pass < 2 && swapped < max_swaps; ++pass) {
    uint32_t pass_swaps = 0;
    std::unordered_set<ieco::InstId> tried;
    const auto early_ends = timing.findPathEnds(ieco::CornerMode::kEarly, 512);
    for (const auto& pe : early_ends) {
      if (pe.slack_s >= eff_hold_target || swapped >= max_swaps) break;
      const ieco::InstId cap_inst =
          (!design.pinIsIoPort(pe.endpoint_pin) && design.isPinAlive(pe.endpoint_pin))
              ? design.pinInst(pe.endpoint_pin)
              : ieco::kInvalidId;
      for (ieco::PinId p : pe.path_pins) {
        if (swapped >= max_swaps) break;
        if (p == pe.endpoint_pin || !design.isPinAlive(p) || design.pinIsIoPort(p)) continue;
        const ieco::InstId inst = design.pinInst(p);
        if (inst == ieco::kInvalidId || !design.isInstAlive(inst) ||
            design.isInstProtected(inst) || isClockComb(inst)) {
          continue;
        }
        if (design.isInstSequential(inst) && inst == cap_inst && p != pe.path_pins.front() &&
            design.pinDir(p) != ieco::PinDir::kOutput) {
          continue;
        }
        // A previous swap on this path may already have met the safety floor.
        const float ep_hold_now = timing.pinWorstSlack(pe.endpoint_pin, ieco::CornerMode::kEarly);
        if (!std::isfinite(ep_hold_now) || ep_hold_now >= eff_hold_target) break;
        if (!tried.insert(inst).second) continue;
        const ieco::MasterId cur_m = design.instMaster(inst);
        const auto* cur_info = candidates.info(cur_m);
        if (!cur_info) continue;

        // Only try slower-VT (lower vt_rank) strictly same-drive same-footprint masters!
        const auto vt_cands = candidates.sameDriveVtCandidates(cur_m);
        std::vector<ieco::MasterId> slower;
        for (ieco::MasterId cm : vt_cands) {
          const auto* ci = candidates.info(cm);
          if (ci && ci->vt_rank < cur_info->vt_rank) slower.push_back(cm);
        }
        if (slower.empty()) continue;

        std::vector<ieco::InstId> seeds{inst};
        std::vector<ieco::PinId> watched;
        std::vector<ieco::NetId> local_nets;
        float base_in_d_slack = std::numeric_limits<float>::infinity();
        const bool is_seq = design.isInstSequential(inst);
        for (ieco::PinId ip : design.instPins(inst)) {
          if (!design.isPinAlive(ip) || timing.isClockPin(ip)) continue;
          const ieco::NetId n = design.pinNet(ip);
          if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n) ||
              timing.isClockNet(n)) {
            continue;
          }
          const bool is_out = (design.pinDir(ip) == ieco::PinDir::kOutput);
          if (!is_out && design.netPins(n).size() > 128) continue;
          local_nets.push_back(n);
          if (is_out) {
            watched.push_back(ip);
            for (ieco::PinId np : design.netPins(n)) {
              if (np != ip && design.isPinAlive(np)) watched.push_back(np);
            }
          } else if (is_seq) {
            watched.push_back(ip);
            const float dsl = timing.pinWorstSlack(ip, ieco::CornerMode::kLate);
            if (std::isfinite(dsl)) base_in_d_slack = std::min(base_in_d_slack, dsl);
            const ieco::PinId dp = design.netDriverPin(n);
            if (dp != ieco::kInvalidId && design.isPinAlive(dp) && !design.pinIsIoPort(dp)) {
              const ieco::InstId di = design.pinInst(dp);
              if (di != ieco::kInvalidId && di != inst && design.isInstAlive(di) &&
                  std::find(seeds.begin(), seeds.end(), di) == seeds.end()) {
                seeds.push_back(di);
              }
            }
          }
        }
        const bool cushion_only_ep = !opt::detail::isHoldViolating(ep_hold_now);
        const auto base = cushion_only_ep ? eval.measureAuthoritativeBaseline(watched, local_nets)
                                          : eval.measureCone(watched, local_nets);
        const float cur_raw_h = std::isfinite(base.raw_hold_wns) ? base.raw_hold_wns
                                                                 : base.global_hold_wns;
        const bool ep_below_safety_floor =
            cushion_only_ep && ep_hold_now < vt_safety_floor && cur_raw_h < vt_safety_floor;
        const float ep_setup_allow = opt::detail::holdSafetyFloorSetupAllowance(
            eff_init_raw_setup_wns, setup_margin_s, ep_below_safety_floor);
        const float eff_pre_floor = opt::detail::holdCushionRawSetupFloor(
            pre_setup_floor, eff_init_raw_setup_wns, cushion_only_ep, 15e-12f, ep_setup_allow);
        const float eff_post_floor = opt::detail::holdCushionRawSetupFloor(
            post_setup_floor, eff_init_raw_setup_wns, cushion_only_ep, 2e-12f, ep_setup_allow);
        if (!std::isfinite(base.cone_worst_slack) || base.cone_worst_slack < eff_pre_floor) {
          continue;
        }
        if (is_seq &&
            !opt::detail::captureFfTwoSidedSafe(/*is_capture_promotion=*/false, base_in_d_slack,
                                                std::numeric_limits<float>::infinity(),
                                                std::max(eff_pre_floor, 0.5f * eff_fo4), -1e9f)) {
          continue;
        }
        auto swap_floor = mandatory_floor;
        if (cushion_only_ep && !ep_below_safety_floor) {
          const float pre_swap_raw_setup =
              std::isfinite(base.raw_setup_wns) ? base.raw_setup_wns : base.global_wns;
          const float pre_swap_raw_r2r = opt::detail::computeRawReg2RegSetupWns(design, timing);
          swap_floor = optional_floor.withLiveBaseline(pre_swap_raw_setup, pre_swap_raw_r2r);
        }
        std::vector<float> base_watched_late;
        if (has_r2r_setup_guard) {
          base_watched_late.reserve(watched.size());
          for (ieco::PinId wp : watched) {
            base_watched_late.push_back(timing.pinWorstSlack(wp, ieco::CornerMode::kLate));
          }
        }
        float base_inst_hold = std::numeric_limits<float>::infinity();
        std::vector<ieco::PinId> inst_out_pins;
        for (ieco::PinId ip : design.instPins(inst)) {
          if (design.isPinAlive(ip) && design.pinDir(ip) == ieco::PinDir::kOutput &&
              !timing.isClockPin(ip)) {
            inst_out_pins.push_back(ip);
            const float ih = timing.pinWorstSlack(ip, ieco::CornerMode::kEarly);
            if (std::isfinite(ih)) base_inst_hold = std::min(base_inst_hold, ih);
          }
        }
        auto passesScreen = [&](const analysis::LocalConeMetrics& after) {
          if (after.totalLocalDrv() > base.totalLocalDrv()) return false;
          if (!std::isfinite(after.cone_worst_slack) || after.cone_worst_slack < eff_post_floor) {
            return false;
          }
          if (after.global_wns < std::min(base.global_wns, 0.0f) - 0.5e-12f) return false;
          if (after.global_tns < base.global_tns - 1e-12f) return false;
          if (has_r2r_setup_guard) {
            for (size_t wi = 0; wi < watched.size(); ++wi) {
              const float pin_floor = opt::detail::zaReg2RegLocalSetupFloor(
                  base_watched_late[wi], init_raw_r2r_wns, m0_det.metrics.setup_wns, 1.5e-12f,
                  setup_margin_s);
              if (!std::isfinite(pin_floor)) continue;
              const float after_pin_late = timing.pinWorstSlack(watched[wi], ieco::CornerMode::kLate);
              if (!std::isfinite(after_pin_late) || after_pin_late < pin_floor) return false;
            }
          }
          const float after_ep_hold =
              timing.pinWorstSlack(pe.endpoint_pin, ieco::CornerMode::kEarly);
          float after_inst_hold = std::numeric_limits<float>::infinity();
          for (ieco::PinId op : inst_out_pins) {
            const float ih = timing.pinWorstSlack(op, ieco::CornerMode::kEarly);
            if (std::isfinite(ih)) after_inst_hold = std::min(after_inst_hold, ih);
          }
          const bool inst_branch_gained =
              std::isfinite(base_inst_hold) && (base_inst_hold < eff_hold_target) &&
              std::isfinite(after_inst_hold) && (after_inst_hold > base_inst_hold + 1e-12f);
          return after.global_hold_wns >= base.global_hold_wns - 1e-12f &&
                 (after.global_hold_wns > base.global_hold_wns + 1e-12f ||
                  (std::isfinite(after_ep_hold) && after_ep_hold > ep_hold_now + 1e-12f) ||
                  inst_branch_gained);
        };
        for (ieco::MasterId cand_m : slower) {
          analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
          if (!design.replaceMaster(inst, cand_m)) continue;
          if (!passesScreen(trial.evaluateTrial(watched, local_nets))) continue;
          // Local projection clamps positive WNS. Only a full trial can price the setup spend.
          if (cushion_only_ep || has_r2r_setup_guard) {
            const auto full_after = trial.evaluateFullIncremental(watched, local_nets);
            if (!full_after.validFullHoldTrial() || !passesScreen(full_after)) continue;
            const float after_r2r = opt::detail::computeRawReg2RegSetupWns(design, timing);
            if (has_r2r_setup_guard &&
                (!std::isfinite(after_r2r) || after_r2r < vt_r2r_guard - 1.5e-12f)) continue;
            if (cushion_only_ep && !swap_floor.preserved(full_after.raw_setup_wns, after_r2r)) continue;
          }
          trial.commit();
          ++swapped;
          ++pass_swaps;
          break;
        }
      }
    }
    if (pass_swaps == 0) break;
    timing.updateIncremental();
    const auto post_det = timing.globalMetricsDetailed();
    const float post_raw_h =
        std::isfinite(post_det.raw_hold_wns) ? post_det.raw_hold_wns : post_det.metrics.hold_wns;
    if (post_raw_h >= eff_hold_target) break;
  }
  if (swapped > 0) timing.updateIncremental();
  return swapped;
}

GrWaveGuardDecision evaluateGrWaveGuard(const GrWaveGuardMetrics& before,
                                        const GrWaveGuardMetrics& after,
                                        const GrWaveGuardConfig& cfg) {
  GrWaveGuardDecision d;
  auto finite = [](const GrWaveGuardMetrics& m) {
    return std::isfinite(m.wns_ps) && std::isfinite(m.tns_ps) &&
           std::isfinite(m.hold_wns_ps) && std::isfinite(m.gr_overflow);
  };
  if (!finite(before) || !finite(after)) {
    d.accept = false;
    d.invalid_metrics = true;
    return d;
  }
  const bool neg_hold_pareto_win =
      cfg.allow_hold_pareto && (before.hold_wns_ps < -1.0) &&
      (after.hold_wns_ps > before.hold_wns_ps + 5.0);
  const bool raw_hold_pareto_win =
      cfg.allow_hold_pareto && !neg_hold_pareto_win &&
      std::isfinite(before.raw_hold_wns_ps) && std::isfinite(after.raw_hold_wns_ps) &&
      (after.raw_hold_wns_ps > before.raw_hold_wns_ps + 5.0) &&
      (after.wns_ps >= -cfg.max_hold_pareto_wns_drop_ps);
  const bool hold_pareto_win = neg_hold_pareto_win || raw_hold_pareto_win;
  const double hold_gain_ps =
      neg_hold_pareto_win
          ? (after.hold_wns_ps - before.hold_wns_ps)
          : (raw_hold_pareto_win ? (after.raw_hold_wns_ps - before.raw_hold_wns_ps) : 0.0);
  const bool strong_setup_wns_win = (after.wns_ps > before.wns_ps + 5.0);
  const double eff_tns_drop_frac =
      hold_pareto_win
          ? std::max(cfg.max_tns_drop_fraction, 0.40)
          : (strong_setup_wns_win ? std::max(cfg.max_tns_drop_fraction, 0.045)
                                  : cfg.max_tns_drop_fraction);
  const double eff_tns_noise_ps =
      hold_pareto_win ? std::max(cfg.tns_noise_ps, 2000.0) : cfg.tns_noise_ps;
  const double tns_tol =
      std::max(eff_tns_noise_ps, eff_tns_drop_frac * std::abs(before.tns_ps));
  d.tns_regressed = after.tns_ps < std::min(0.0, before.tns_ps) - tns_tol;
  double allowed_wns_drop =
      (after.tns_ps > before.tns_ps + cfg.tns_gain_relax_threshold_ps)
          ? cfg.max_wns_drop_with_tns_gain_ps
          : cfg.max_wns_drop_ps;
  if (hold_pareto_win) {
    // Allow up to 0.55x of achieved hold-WNS gain (combined setup+hold WNS still strictly
    // improves by >= 0.45x hold_gain_ps, and post_hold_setup runs immediately after!),
    // capped at max_hold_pareto_wns_drop_ps, so genuine hold-cliff fixes are never discarded!
    allowed_wns_drop =
        std::max(allowed_wns_drop, std::min(cfg.max_hold_pareto_wns_drop_ps, 0.55 * hold_gain_ps));
  }
  if (after.wns_ps < 0.0 && after.wns_ps < before.wns_ps - allowed_wns_drop) {
    d.wns_regressed = true;
  }
  const double setup_wns_gain_ps = after.wns_ps - before.wns_ps;
  const bool setup_hold_pareto_win =
      cfg.allow_setup_hold_pareto && (setup_wns_gain_ps > 10.0) &&
      (after.hold_wns_ps >= -10.0);
  const double allowed_hold_drop =
      setup_hold_pareto_win
          ? std::max(cfg.max_hold_wns_drop_ps,
                     std::min(cfg.max_setup_hold_pareto_drop_ps, 0.05 * setup_wns_gain_ps))
          : cfg.max_hold_wns_drop_ps;
  if (after.hold_wns_ps < 0.0 && after.hold_wns_ps < before.hold_wns_ps - allowed_hold_drop) {
    d.hold_regressed = true;
  }
  const double ovf_cap = std::max(before.gr_overflow + cfg.max_ovf_increase,
                                  before.gr_overflow * cfg.max_ovf_ratio);
  if (after.gr_overflow > ovf_cap) {
    d.ovf_exploded = true;
  }
  const bool strong_wns_gain =
      (after.wns_ps > before.wns_ps + cfg.wns_gain_slew_relax_ps);
  const bool hold_drv_relax =
      hold_pareto_win && (cfg.max_new_drv_with_hold_win > 0u);
  const uint32_t allowed_new_cap =
      hold_drv_relax ? std::max(cfg.max_new_drv, cfg.max_new_drv_with_hold_win / 2u)
                     : cfg.max_new_drv;
  const uint32_t allowed_new_drv = std::max(
      strong_wns_gain ? std::max(cfg.max_new_drv, cfg.max_new_slew_with_wns_gain)
                      : cfg.max_new_drv,
      hold_drv_relax ? cfg.max_new_drv_with_hold_win : 0u);
  const uint32_t drv_before = before.drv_slew + before.drv_cap;
  const uint32_t drv_after = after.drv_slew + after.drv_cap;
  if (after.drv_cap > before.drv_cap + allowed_new_cap ||
      drv_after > drv_before + allowed_new_drv) {
    d.drv_exploded = true;
  }
  d.accept = !(d.wns_regressed || d.tns_regressed || d.hold_regressed ||
               d.ovf_exploded || d.drv_exploded);
  return d;
}

PostGrIcgSlewGuardDecision evaluatePostGrIcgSlewGuard(const PostGrIcgSlewGuardMetrics& m) {
  PostGrIcgSlewGuardDecision d;
  d.illegal = !m.legal;
  d.util_exceeded = !analysis::withinUtilizationBudget(m.util_before, m.util_after, m.util_cap);
  const double ovf_mult =
      (m.ovf_before >= 2000.0) ? 1.03 : ((m.ovf_before >= 200.0) ? 1.08 : 1.35);
  const double ovf_cap = std::max(m.ovf_before + 40.0, m.ovf_before * ovf_mult);
  d.ovf_exploded =
      !std::isfinite(m.ovf_after) || (std::isfinite(m.ovf_before) && m.ovf_after > ovf_cap);
  d.setup_regressed = !std::isfinite(m.setup_wns_after_ps) ||
                      (std::isfinite(m.setup_wns_before_ps) &&
                       m.setup_wns_after_ps < m.setup_wns_before_ps - 15.0);
  const bool guard_r2r = std::isfinite(m.raw_r2r_before_ps) &&
                         ((m.raw_r2r_before_ps > 0.0) ||
                          (std::isfinite(m.setup_wns_before_ps) &&
                           m.raw_r2r_before_ps > m.setup_wns_before_ps + 2.0));
  if (guard_r2r) {
    if (!std::isfinite(m.raw_r2r_after_ps)) {
      d.r2r_regressed = true;
    } else if (m.raw_r2r_before_ps > 0.0) {
      d.r2r_regressed = (m.raw_r2r_after_ps < -1.5) ||
                        (m.raw_r2r_after_ps < m.raw_r2r_before_ps - 15.0);
    } else {
      d.r2r_regressed = (m.raw_r2r_after_ps < m.raw_r2r_before_ps - 15.0);
    }
  }
  d.hold_regressed =
      std::isfinite(m.hold_wns_before_ps) &&
      (!std::isfinite(m.hold_wns_after_ps) ||
       (m.hold_wns_after_ps < std::min(m.hold_wns_before_ps, 0.0) - 10.0));
  d.drv_exploded = (m.drv_after > m.drv_before + 4u);
  d.accept = !(d.illegal || d.util_exceeded || d.ovf_exploded || d.setup_regressed ||
               d.r2r_regressed || d.hold_regressed || d.drv_exploded);
  return d;
}

PostGrRisk77cGuardDecision evaluatePostGrRisk77cGuard(const PostGrRisk77cGuardMetrics& m) {
  PostGrRisk77cGuardDecision d;
  d.illegal = !m.legal;
  d.util_exceeded = !analysis::withinUtilizationBudget(m.util_before, m.util_after, m.util_cap);
  const double clamped_ovf = std::isfinite(m.ovf_before) ? std::max(0.0, m.ovf_before) : 0.0;
  const double risk_ovf_cap = std::max(clamped_ovf + 40.0, clamped_ovf * 1.15);
  d.ovf_exploded =
      !std::isfinite(m.ovf_after) || !std::isfinite(m.ovf_before) || (m.ovf_after > risk_ovf_cap);
  d.setup_regressed = !std::isfinite(m.setup_wns_after_s) ||
                      (std::isfinite(m.setup_wns_before_s) &&
                       m.setup_wns_after_s < m.setup_wns_before_s - 15e-12);
  const double hold_floor_s = std::min(m.hold_wns_before_s, 0.0) - 2.0e-12;
  const double target_raw_hold_floor_s =
      (std::isfinite(m.hold_margin_s) && m.hold_margin_s > 0.0 && std::isfinite(m.raw_hold_before_s))
          ? std::min(m.raw_hold_before_s, m.hold_margin_s)
          : 0.0;
  d.hold_regressed =
      !std::isfinite(m.hold_wns_after_s) ||
      (std::isfinite(m.hold_wns_before_s) &&
       ((m.hold_wns_after_s < hold_floor_s) ||
        (m.hold_wns_before_s >= 0.0 && m.hold_wns_after_s < -1.0e-12))) ||
      (std::isfinite(m.hold_margin_s) && m.hold_margin_s > 0.0 &&
       (!std::isfinite(m.raw_hold_after_s) ||
        (m.raw_hold_after_s < target_raw_hold_floor_s - 5.0e-12)));
  d.drv_regressed = (m.drv_after > m.drv_before);
  if (m.guard_r2r) {
    d.r2r_regressed = !std::isfinite(m.raw_r2r_after_s) ||
                      (std::isfinite(m.raw_r2r_before_s) &&
                       ((m.raw_r2r_after_s < m.raw_r2r_before_s - 15e-12) ||
                        (m.raw_r2r_before_s > 0.0 && m.raw_r2r_after_s < -1.5e-12)));
  }
  d.accept = !(d.illegal || d.util_exceeded || d.ovf_exploded || d.setup_regressed ||
               d.hold_regressed || d.drv_regressed || d.r2r_regressed);
  return d;
}

RouteOptUnifiedResult runRouteOptUnified(ieco::EcoSession& session,
                                         analysis::ParasiticEstimator& parasitics,
                                         analysis::TechDesignScale& scale,
                                         analysis::PhysicalFieldPort& field_port,
                                         const UnifiedFlowConfig& cfg,
                                         UnifiedFlowTelemetry& telemetry) {
  RouteOptUnifiedResult res;
  if (!session.design().isAttached() || !session.timing().isAttached()) {
    return res;
  }

  const bool spef_eco = parasitics.source() == analysis::ParasiticsSrc::kSpef &&
                        cfg.enable_post_dr_zero_disp_eco;
  if (spef_eco && cfg.enable_detailed_route) {
    telemetry.ok = false;
    telemetry.completed = false;
    telemetry.terminal_stage = "detailed_route_failed";
    telemetry.failure_reason = "post_dr_spef_eco_conflicts_with_enable_detailed_route";
    return res;
  }

  const bool extra_setup = !cfg.post_gr_setup_sdc_file.empty();
  if (cfg.post_gr_setup_passes == 0) {
    throw std::invalid_argument("additional Post-GR setup needs at least one pass");
  }
  if (cfg.post_gr_setup_repair_test_hold &&
      (!extra_setup || cfg.test_sdc_file.empty() || cfg.test_min_sdc_file.empty() ||
       !cfg.enable_hold_repair)) {
    throw std::invalid_argument("Setup scan Hold repair requires additional Setup, test SDCs and Hold repair");
  }
  if (extra_setup != !cfg.post_gr_setup_lib_paths.empty() ||
      ((cfg.post_gr_setup_only || cfg.post_gr_setup_use_hold_rc ||
        cfg.post_gr_setup_worst_tns || cfg.post_gr_setup_passes != 2 ||
        std::isfinite(cfg.post_gr_setup_temp_c)) && !extra_setup)) {
    throw std::invalid_argument("additional Post-GR setup needs a setup SDC and Liberty files");
  }
  if (extra_setup && (session.timing().activeBackend() != ieco::TimingBackendKind::kOpenSta ||
                      !cfg.enable_post_gr_opt || !shouldRunStage(UnifiedStage::kPostGr, cfg) ||
                      (!session.routing().isAttached() && !cfg.enable_global_route) ||
                      parasitics.source() == analysis::ParasiticsSrc::kSpef)) {
    throw std::invalid_argument("additional setup needs OpenSTA and Post-GR optimization on live GR");
  }
  if (cfg.post_gr_setup_only &&
      ((cfg.resume_from != UnifiedStage::kGlobalRoute && cfg.resume_from != UnifiedStage::kPostGr) ||
       cfg.stop_after != UnifiedStage::kPostGr)) {
    throw std::invalid_argument("Post-GR setup-only repair needs a global_route or post_gr resume "
                                "and stops at post_gr");
  }

  // Post-Route SPEF Zero-Displacement ECO fast-path:
  // When authoritative extracted SPEF parasitics are loaded (`kSpef`), preserve
  // exact SPEF RC and run strictly LEF-pin-identical same-drive VT-only setup/DRV/hold ECO
  // with zero cell displacement and zero DRC risk!
  if (spef_eco) {
    const FlowStageProgress stage_progress{cfg, telemetry, "post_dr_spef_eco"};
    if (!stage_progress.start()) return res;
    const auto t0 = std::chrono::steady_clock::now();
    opt::CellCandidates candidates;
    candidates.build(session.design(), session.timing(), cfg.respect_dont_use);
    analysis::LocalConeEvaluator eval(session, parasitics, nullptr);
    const float over_target_s =
        (scale.clk_period > 0.0f)
            ? std::clamp(0.14f * scale.clk_period, 100e-12f, 260e-12f)
            : 150e-12f;
    const auto zp = opt::runZeroDispSameFootprintPolish(
        eval, candidates, 0.0f, 1024, over_target_s,
        /*vt_only_pin_identical=*/true, /*enforce_local_hold_floor=*/true);
    if (stage_progress.cancelled()) return res;
    const uint32_t hold_vt = cfg.enable_hold_repair
        ? runZeroDispVtHoldPolish(session, eval, candidates, cfg.hold_margin_s, scale.d_fo4, 256,
                                  cfg.setup_margin_s)
        : 0;
    res.zero_disp_swaps = zp.swapped + hold_vt;
    std::clog << "[iECO-POSTDR-SPEF-ECO] vt_setup_drv=" << zp.swapped
              << " vt_hold=" << hold_vt
              << " wns=" << zp.setup_wns_before_s * 1e12f << "->"
              << session.timing().globalMetrics().setup_wns * 1e12f << "ps"
              << " hold=" << zp.hold_wns_before_s * 1e12f << "->"
              << session.timing().globalMetrics().hold_wns * 1e12f << "ps" << std::endl;
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    telemetry.stages.push_back(captureStageTelemetry(session, "post_dr_spef_eco", ms));
    if (!stage_progress.finish()) return res;
    res.ok = true;
    return res;
  }

  // Stage 6: Attach resident irt_inc 3D Global Router & extract 3D GR RC
  if (cfg.enable_global_route && shouldRunStage(UnifiedStage::kGlobalRoute, cfg)) {
    const FlowStageProgress stage_progress{cfg, telemetry, "global_route"};
    if (!stage_progress.start()) return res;
    const auto t0 = std::chrono::steady_clock::now();
    const ieco::RoutingConfig rcfg =
        buildRoutingConfig(cfg, session.timing().isPropagatedClock(), parasitics);
    if (!session.routing().isAttached()) {
      session.routing().attachFromGlobalRoute(rcfg);
    }
    std::clog << "[iECO-GR-CONFIG] router="
              << (session.routing().isUsingExactEgr()
                      ? "exact_egr"
                      : (session.routing().isUsingNativeIrt() ? "irt" : "lightweight"))
              << " clock_nets=" << rcfg.route_clock_nets
              << " setup_rc="
              << (cfg.gr_setup_use_lef_rc ? "lef_metal"
                      : rcfg.late_layer_rc_override.empty() ? "default" : "layer_config")
              << " overflow_iters=" << rcfg.max_overflow_iters << '\n';
    session.routing().updateDirtyNets(cfg.gr_max_overflow_iters);
    parasitics.setRoutingView(&session.routing());
    extractAllGrParasitics(session, parasitics);
    field_port.attachRoutingView(&session.routing());
    field_port.buildFromDesign(session.design(), 32, 32);

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    auto st = captureStageTelemetry(session, "global_route", ms);
    if (!cfg.checkpoint_dir.empty()) {
      saveStageCheckpoint(session, cfg.checkpoint_dir, "global_route", cfg.min_corner_lib_paths,
                          &st);
    }
    telemetry.stages.push_back(std::move(st));
    if (!stage_progress.finish()) return res;
    if (shouldStopAfter(UnifiedStage::kGlobalRoute, cfg)) {
      res.ok = true;
      res.stopped_early = true;
      telemetry.stopped_after = "global_route";
      return res;
    }
  }

  // Stage 7: Post-GR Optimization
  if (cfg.enable_post_gr_opt && shouldRunStage(UnifiedStage::kPostGr, cfg)) {
    const FlowStageProgress stage_progress{cfg, telemetry, "post_gr"};
    if (!stage_progress.start()) return res;
    if (!cfg.test_sdc_file.empty() || !cfg.test_min_sdc_file.empty()) {
      if (cfg.test_sdc_file.empty() || cfg.test_min_sdc_file.empty() ||
          cfg.timing_backend != ieco::TimingBackendKind::kOpenSta ||
          cfg.opensta_config.min_lib_paths.empty() || !cfg.enable_hold_repair) {
        throw std::invalid_argument("test-mode hold repair needs both test SDCs, dual-corner "
                                    "OpenSTA and enabled hold repair");
      }
    }
    if (cfg.post_gr_data_only) {
      // Keep the incoming clock tree and sequential masters intact. Q nets
      // may still be buffered, so do not mark entire registers dont_touch.
      auto& dv = session.design();
      auto& tv = session.timing();
      for (ieco::MasterId mid = 0; mid < dv.numMasters(); ++mid) {
        if (tv.isMasterSequential(mid)) dv.setDontUseMaster(mid, true);
      }
      for (ieco::NetId net = 0; net < dv.numNetSlots(); ++net) {
        if (!dv.isNetAlive(net) || (!dv.isClockNet(net) && !tv.isClockNet(net))) continue;
        dv.setDontTouchNet(net, true);
        const auto driver = dv.netDriverPin(net);
        if (driver == ieco::kInvalidId || !dv.isPinAlive(driver) || dv.pinIsIoPort(driver)) continue;
        const auto inst = dv.pinInst(driver);
        if (dv.isInstAlive(inst) && !dv.isInstSequential(inst)) dv.setDontTouchInst(inst, true);
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!session.routing().isAttached() && cfg.enable_global_route) {
      const ieco::RoutingConfig rcfg =
          buildRoutingConfig(cfg, session.timing().isPropagatedClock(), parasitics);
      session.routing().attachFromGlobalRoute(rcfg);
      session.routing().updateDirtyNets(cfg.gr_max_overflow_iters);
      parasitics.setRoutingView(&session.routing());
      extractAllGrParasitics(session, parasitics);
      field_port.attachRoutingView(&session.routing());
    }

    opt::CellCandidates candidates;
    candidates.build(session.design(), session.timing(), cfg.respect_dont_use);
    const auto dap = opt::DelayPenaltyTable::buildFromIeco(
        session.design(), session.timing(), scale.slew_typ);

    legalizer::IncrementalAbacus abacus;
    abacus.init(session.design());
    analysis::LocalConeEvaluator eval(session, parasitics, &abacus);
    auto curWnsPs = [&]() -> double {
      return static_cast<double>(session.timing().globalMetrics().setup_wns) * 1e12;
    };
    auto syncDirtyGr = [&]() {
      if (!session.routing().isAttached() || session.routing().dirtyNetCount() == 0) return;
      session.routing().updateDirtyNets(cfg.gr_max_overflow_iters);
      extractAllGrParasitics(session, parasitics);
    };
    auto syncDirtyGrIncremental = [&](uint32_t max_ovf_iters,
                                      std::vector<ieco::NetId>* touched_accum = nullptr) {
      auto& routing = session.routing();
      if (!routing.isAttached() || routing.dirtyNetCount() == 0) return;
      std::vector<ieco::NetId> dirty_before = routing.dirtyNets();
      std::vector<ieco::NetId> gr_touched;
      routing.updateDirtyNets(max_ovf_iters, &gr_touched);
      std::vector<ieco::NetId> refresh_nets;
      refresh_nets.reserve(dirty_before.size() + gr_touched.size());
      refresh_nets.insert(refresh_nets.end(), dirty_before.begin(), dirty_before.end());
      refresh_nets.insert(refresh_nets.end(), gr_touched.begin(), gr_touched.end());
      if (touched_accum) {
        touched_accum->insert(touched_accum->end(), refresh_nets.begin(), refresh_nets.end());
      }
      if (!refresh_nets.empty()) {
        parasitics.setRoutingView(&routing);
        parasitics.refreshGlobalRouteNetsRc(refresh_nets, session.timing().isPropagatedClock());
      }
      session.timing().updateIncremental();
    };
    auto postGrElapsedS = [&]() -> double {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    auto remainingPostGrWallS = [&]() -> double {
      if (cfg.post_gr_max_wall_s <= 0.0) return 0.0;
      return std::max(0.0, cfg.post_gr_max_wall_s - postGrElapsedS());
    };
    bool post_gr_budget_logged = false;
    auto postGrBudgetExceeded = [&](const char* next_phase) -> bool {
      if (cfg.post_gr_max_wall_s <= 0.0) return false;
      const double elapsed_s = postGrElapsedS();
      if (elapsed_s < cfg.post_gr_max_wall_s) return false;
      if (!post_gr_budget_logged) {
        post_gr_budget_logged = true;
        std::clog << "[iECO-POSTGR] wall-clock budget reached (" << elapsed_s << "s >= "
                  << cfg.post_gr_max_wall_s << "s); skipping remaining speculative Stage 7 phases"
                  << " starting at " << next_phase << " to finalize cleanly for Stage 8 DR.\n";
      }
      return true;
    };
    auto remainingBisectWallS = [&]() -> double {
      double cap = cfg.post_gr_bisect_wall_s;
      if (cfg.post_gr_max_wall_s > 0.0) {
        const double rem = std::max(1.0, cfg.post_gr_max_wall_s - postGrElapsedS());
        cap = (cap > 0.0) ? std::min(cap, rem) : rem;
      }
      return cap;
    };
    auto computePostGrUtil = [&]() -> double {
      return analysis::computePlaceableUtilization(session.design());
    };
    auto liveGrOverflow = [&]() -> double {
      return session.routing().isAttached() ? session.routing().totalOverflow() : 0.0;
    };
    // Adapt wave overflow tolerance to live design scale & congestion regime:
    // - Already congested (ovf >= 2000 or >= 200): tighten ratio tightly (1.04x / 1.12x)
    //   so floo (65k) & arm9 (5.2k) NEVER compound overflow across waves!
    // - Low-overflow dense designs under ExactEgr (fine 2-row GCells, 0.5-track units):
    //   scale soft absolute allowance modestly with net count (capped at 120) so a
    //   large WNS recovery (even when overflow rises temporarily) is not discarded
    //   when mid_area_recovery readily absorbs minor transient overflow!
    const double alive_nets_d =
        std::max(1.0, static_cast<double>(session.design().aliveNetCount()));
    auto makeCongestionGuard = [&](double ovf_now, GrWaveGuardConfig gcfg = {}) {
      if (ovf_now >= 2000.0) {
        gcfg.max_ovf_ratio = std::min(gcfg.max_ovf_ratio, 1.05);
      } else if (ovf_now >= 200.0) {
        gcfg.max_ovf_ratio = std::min(gcfg.max_ovf_ratio, 1.12);
      } else if (ovf_now >= 60.0) {
        gcfg.max_ovf_ratio = std::min(gcfg.max_ovf_ratio, 1.35);
      } else if (session.routing().isAttached() && session.routing().isUsingExactEgr()) {
        gcfg.max_ovf_increase = std::max(
            gcfg.max_ovf_increase, std::clamp(0.015 * alive_nets_d, 120.0, 180.0));
      }
      return gcfg;
    };
    const double initial_util = computePostGrUtil();
    // Reserve a share of *available* area once. RD may use it immediately
    // for true violations and again at final cleanup. Other waves can spend
    // whitespace recovered by downsizing, but never compound the reserve.
    const double repair_reserve = std::clamp(cfg.post_gr_drv_reserve_share, 0.0, 1.0) *
                                  std::max(0.0, cfg.max_utilization - initial_util);
    const double opt_limit = cfg.max_utilization - repair_reserve;
    std::clog << "[iECO-GR-BUDGET] start=" << initial_util << " opt_limit=" << opt_limit
              << " drv_limit=" << cfg.max_utilization << " share=" << cfg.post_gr_drv_reserve_share
              << " reserved_um2=" << repair_reserve * analysis::computePlaceableAreaUm2(session.design())
              << '\n';
    auto runGuardedGrWave = [&](const char* tag, auto&& fn,
                                const GrWaveGuardConfig& gcfg = {},
                                bool check_qor = true,
                                const std::vector<std::pair<ieco::PinId, float>>* hold_floors = nullptr,
                                const bool* additional_checks = nullptr,
                                double util_cap_override = -1.0) -> bool {
      syncDirtyGr();
      const double util_before = computePostGrUtil();
      const auto m_before_det = session.timing().globalMetricsDetailed();
      const auto& m_before = m_before_det.metrics;
      const double before_raw_hold_ps =
          std::isfinite(m_before_det.raw_hold_wns)
              ? static_cast<double>(m_before_det.raw_hold_wns) * 1e12
              : static_cast<double>(m_before.hold_wns) * 1e12;
      const GrWaveGuardMetrics before_g{
          static_cast<double>(m_before.setup_wns) * 1e12,
          static_cast<double>(m_before.setup_tns) * 1e12,
          static_cast<double>(m_before.hold_wns) * 1e12,
          liveGrOverflow(),
          m_before.slew_violations,
          m_before.cap_violations,
          before_raw_hold_ps,
      };
      GrRouteCheckpoint routes(session);
      ieco::EcoTransaction wave_tx(session.design());
      abacus.beginTx();
      fn();
      syncDirtyGr();
      session.timing().updateIncremental();

      const auto m_after_det = session.timing().globalMetricsDetailed();
      const auto& m_after = m_after_det.metrics;
      const double after_raw_hold_ps =
          std::isfinite(m_after_det.raw_hold_wns)
              ? static_cast<double>(m_after_det.raw_hold_wns) * 1e12
              : static_cast<double>(m_after.hold_wns) * 1e12;
      const GrWaveGuardMetrics after_g{
          static_cast<double>(m_after.setup_wns) * 1e12,
          static_cast<double>(m_after.setup_tns) * 1e12,
          static_cast<double>(m_after.hold_wns) * 1e12,
          liveGrOverflow(),
          m_after.slew_violations,
          m_after.cap_violations,
          after_raw_hold_ps,
      };
      const auto guard = evaluateGrWaveGuard(before_g, after_g, gcfg);
      const double util_after = computePostGrUtil();
      const bool is_hold_tag = (std::string_view(tag) == "hold" ||
                                std::string_view(tag) == "zero_area_hold" ||
                                std::string_view(tag) == "hold_safe" ||
                                std::string_view(tag) == "hold_safe_z1" ||
                                std::string_view(tag) == "hold_safe_cushion_fb" ||
                                std::string_view(tag) == "hold_tradeoff" ||
                                std::string_view(tag) == "pre_skew_hold");
      const double eff_util_cap = computePostGrWaveUtilCap(
          opt_limit, util_before, is_hold_tag, before_g.hold_wns_ps, util_cap_override);
      const bool util_ok =
          analysis::withinUtilizationBudget(util_before, util_after, eff_util_cap);
      bool hold_repaid = true;
      ieco::PinId hold_fail_pin = ieco::kInvalidId;
      float hold_fail_floor_s = 0.0f;
      float hold_fail_after_s = 0.0f;
      if (hold_floors && !hold_floors->empty()) {
        session.timing().ensureRequiredsReady();
        const double setup_wns_gain_ps = after_g.wns_ps - before_g.wns_ps;
        const bool floor_pareto_ok =
            gcfg.allow_setup_hold_pareto && (setup_wns_gain_ps > 10.0) &&
            (after_g.hold_wns_ps >= -10.0);
        const float floor_tol_s =
            floor_pareto_ok
                ? static_cast<float>(
                      std::max(1.0, std::min(gcfg.max_setup_hold_pareto_drop_ps,
                                             0.05 * setup_wns_gain_ps)) *
                      1e-12)
                : 1e-12f;
        for (const auto& [pin, floor] : *hold_floors) {
          const float slack = session.timing().pinWorstSlack(pin, ieco::CornerMode::kEarly);
          if (!std::isfinite(slack) || slack < floor - floor_tol_s) {
            hold_repaid = false;
            hold_fail_pin = pin;
            hold_fail_floor_s = floor;
            hold_fail_after_s = slack;
            break;
          }
        }
      }
      const bool extra_ok = !additional_checks || *additional_checks;
      if (guard.invalid_metrics || (check_qor && !guard.accept) || !util_ok || !hold_repaid ||
          !extra_ok) {
        std::clog << "[iECO-POSTGR] ROLLBACK " << tag << ": ovf " << before_g.gr_overflow << "->"
                  << after_g.gr_overflow << " wns " << before_g.wns_ps << "->" << after_g.wns_ps
                  << "ps tns_ns=" << before_g.tns_ps * 0.001 << "->" << after_g.tns_ps * 0.001
                  << " hold " << before_g.hold_wns_ps << "->" << after_g.hold_wns_ps
                  << "ps drv " << (before_g.drv_slew + before_g.drv_cap) << "->"
                  << (after_g.drv_slew + after_g.drv_cap)
                  << " util=" << util_before << "->" << util_after
                  << " util_cap=" << eff_util_cap << " util_ok=" << util_ok
                  << " hold_repaid=" << hold_repaid << " extra_checks=" << extra_ok;
        if (!hold_repaid && hold_fail_pin != ieco::kInvalidId &&
            session.design().isPinAlive(hold_fail_pin)) {
          std::clog << " hold_fail=" << session.design().pinName(hold_fail_pin)
                    << "(" << (hold_fail_after_s * 1e12f) << "ps<floor="
                    << (hold_fail_floor_s * 1e12f) << "ps)";
        }
        std::clog << "\n";
        routes.rollback(tag, wave_tx, abacus, parasitics);
        return false;
      }
      if (repair_reserve > 0.0) {
        std::clog << "[iECO-GR-BUDGET] " << tag << " util=" << util_before << "->" << util_after
                  << " wns_ps=" << before_g.wns_ps << "->" << after_g.wns_ps
                  << " tns_ns=" << before_g.tns_ps * 0.001 << "->" << after_g.tns_ps * 0.001
                  << " drv=" << after_g.drv_slew << "/" << after_g.drv_cap << '\n';
      }
      abacus.commitTx();
      wave_tx.commit();
      return true;
    };
    auto finalizeGr = [&] {
      if (!session.routing().isAttached()) return;
      session.routing().updateDirtyNets(cfg.gr_max_overflow_iters);
      extractAllGrParasitics(session, parasitics);
      if (session.routing().dirtyNetCount() != 0) {
        throw std::runtime_error("pending GR edits at the Post-GR checkpoint");
      }
      res.final_gr_overflow = session.routing().totalOverflow();
    };
    auto publishPostGr = [&] {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      auto st = captureStageTelemetry(session, "post_gr", ms);
      if (!cfg.checkpoint_dir.empty() &&
          !saveStageCheckpoint(session, cfg.checkpoint_dir, "post_gr", cfg.min_corner_lib_paths, &st)) {
        throw std::runtime_error("could not write Post-GR checkpoint");
      }
      telemetry.stages.push_back(std::move(st));
    };

    auto polishAdditionalSetup = [&] {
      if (!session.routing().isAttached()) {
        throw std::runtime_error("additional setup could not attach a global router");
      }
      auto& design = session.design();
      auto& routing = session.routing();
      auto& primary = session.timing();
      syncDirtyGr();
      const auto primary_before = measureCorner(primary);
      if (!primary_before.valid()) {
        throw std::runtime_error("additional setup needs complete primary setup and hold checks");
      }

      auto alt_cfg = cfg.opensta_config;
      // Keep the primary hold constraints even when they originally shared its SDC.
      if (!alt_cfg.min_lib_paths.empty() && alt_cfg.min_sdc_path.empty()) {
        alt_cfg.min_sdc_path = alt_cfg.sdc_path;
      }
      if (alt_cfg.link_lib_paths.empty()) alt_cfg.link_lib_paths = alt_cfg.max_lib_paths;
      alt_cfg.max_lib_paths = cfg.post_gr_setup_lib_paths;
      alt_cfg.sdc_path = cfg.post_gr_setup_sdc_file.string();
      alt_cfg.propagate_all_clocks = primary.isPropagatedClock();

      ieco::TimingView alt_sta(design, session.eventBus());
      if (!alt_sta.attachFromOpenSta(alt_cfg)) {
        throw std::runtime_error("could not initialize additional Setup STA");
      }
      if (cfg.max_fanout > 0.0f) alt_sta.setDesignMaxFanout(cfg.max_fanout);
      auto alt_opts = cfg.post_gr_setup_use_hold_rc
                          ? parasitics.holdCornerSetupOptions(cfg.post_gr_setup_temp_c)
                          : parasitics.options();
      if (!cfg.post_gr_setup_use_hold_rc && std::isfinite(cfg.post_gr_setup_temp_c)) {
        alt_opts.late_temperature_c = cfg.post_gr_setup_temp_c;
      }
      analysis::ParasiticEstimator alt_rc(design, alt_sta, &routing, alt_opts);
      extractAllGrParasitics(routing, alt_rc);
      const auto alt_before = measureCorner(alt_sta);
      if (!alt_before.valid()) {
        throw std::runtime_error("additional setup or hold checks are missing");
      }
      const auto& p0 = primary_before.result.metrics;
      const auto& m0 = alt_before.result.metrics;
      const bool target_primary = cfg.post_gr_setup_worst_tns && p0.setup_tns < m0.setup_tns;
      const auto& target_before = target_primary ? p0 : m0;
      const char* target_name = target_primary ? "primary" : "additional";
      if (!needsAdditionalSetupCornerPolish(target_before.setup_tns, target_before.slew_violations,
                                            target_before.cap_violations)) {
        std::clog << "[iECO-SETUP-CORNER] skipped=clean target=" << target_name
                  << " sdc=" << alt_cfg.sdc_path << '\n';
        return;
      }

      ieco::TimingView test_sta(design, session.eventBus());
      analysis::ParasiticEstimator test_rc(design, test_sta, &routing, parasitics.options());
      CornerSnapshot test_before;
      if (!cfg.test_sdc_file.empty()) {
        auto test_cfg = cfg.opensta_config;
        test_cfg.sdc_path = cfg.test_sdc_file.string();
        test_cfg.min_sdc_path = cfg.test_min_sdc_file.string();
        test_cfg.propagate_all_clocks = primary.isPropagatedClock();
        if (!test_sta.attachFromOpenSta(test_cfg)) {
          throw std::runtime_error("could not initialize test STA for additional setup");
        }
        if (cfg.max_fanout > 0.0f) test_sta.setDesignMaxFanout(cfg.max_fanout);
        extractAllGrParasitics(routing, test_rc);
        test_before = measureCorner(test_sta);
        if (!test_before.valid()) {
          throw std::runtime_error("test-mode setup or hold checks are missing");
        }
      }

      // Calibrate the search and the local evaluator against the same timing view.
      auto& target_sta = target_primary ? primary : alt_sta;
      auto& target_rc = target_primary ? parasitics : alt_rc;
      opt::CellCandidates target_candidates;
      target_candidates.build(design, target_sta, cfg.respect_dont_use);
      const auto target_scale = analysis::TechDesignScale::calibrate(design, target_sta);
      const auto target_dap = opt::DelayPenaltyTable::buildFromIeco(
          design, target_sta, target_scale.slew_typ);
      abacus.init(design);
      if (cfg.post_gr_setup_search.gcell) abacus.recordOriginLocations();
      analysis::LocalConeEvaluator target_eval(session, target_rc, &abacus);
      const auto opts = additionalSetupOptions(
          cfg, target_scale, field_port, target_before.setup_wns, design.aliveInstCount(), opt_limit);

      constexpr double wns_noise_ps = 3.0;
      constexpr double tns_noise_ps = 1.0;
      const bool additional_tns_dominates = m0.setup_tns < p0.setup_tns;
      GrWaveGuardConfig guard;
      // A healthier primary corner can spend part of its Setup headroom
      // while improving the corner that dominates TNS. Keep the ordinary GR
      // wave budget as an upper bound and protect the worst of both corners.
      guard.max_wns_drop_ps = additional_tns_dominates && p0.setup_wns < 0.0f
          ? std::clamp(static_cast<double>(p0.setup_wns - m0.setup_wns) * 1e12 + wns_noise_ps,
                       wns_noise_ps, guard.max_wns_drop_ps)
          : wns_noise_ps;
      guard.max_wns_drop_with_tns_gain_ps = guard.max_wns_drop_ps;
      if (!additional_tns_dominates || p0.setup_tns >= 0.0f) {
        guard.tns_noise_ps = tns_noise_ps;
        guard.max_tns_drop_fraction = 0.0;
      }
      const double primary_tns_tolerance_s = std::max(
          guard.tns_noise_ps * 1e-12, guard.max_tns_drop_fraction * std::abs(p0.setup_tns));
      guard.max_hold_wns_drop_ps = 1.0;
      if (routing.isUsingExactEgr()) {
        // ExactEgr operates on fine 2-row GCells with 0.90 supply scaling and 0.5-track
        // granularity; allow a bounded soft overflow budget in exchange for 100x+ GR
        // speedup while still blocking genuine congestion explosions.
        guard.max_ovf_increase =
            std::max(16.0, 0.0005 * static_cast<double>(design.aliveNetCount()));
        guard.max_ovf_ratio = 1.50;
      } else {
        guard.max_ovf_increase = 0.0;
        guard.max_ovf_ratio = 1.0;
      }
      guard.max_new_drv = guard.max_new_slew_with_wns_gain = 0;
      const auto original_net_slots = design.numNetSlots();
      bool checks_passed = false, primary_ok = false, alt_ok = false, test_ok = false;
      bool worst_setup_ok = false, target_improved = false, legal = false;
      opt::RepairSetupResult result;
      uint32_t test_hold_buffers = 0;
      CornerSnapshot alt_after, primary_after, test_after;
      CornerSnapshot saved_primary = primary_before, saved_alt = alt_before, saved_test = test_before;
      double best_target_tns = target_before.setup_tns;
      const uint32_t initial_target_drv = target_before.slew_violations + target_before.cap_violations;
      uint32_t best_target_drv = initial_target_drv;
      double best_worst_tns = std::min(p0.setup_tns, m0.setup_tns);
      const auto search_started = std::chrono::steady_clock::now();
      bool rto_ran_in_corner = false;
      const auto drvOnly = [&] { return best_target_tns >= 0.0 && best_target_drv > 0u; };
      const auto attempt = [&](const char* label, const opt::RepairSetupOptions& repair_opts) {
        return runGuardedGrWave(label, [&] {
          // When `rto` search extension is enabled, run upgraded RepeaterTreeOpt
          // (Topology E in-place BUF<->INV DP, Topology D on existing/mixed trees,
          // Topology F hierarchical super-sink VG-DP, post-rebuild NLDM co-sizing)
          // directly on the target setup corner on the first pass!
          if (best_target_tns < 0.0 && repair_opts.search.rto && !rto_ran_in_corner) {
            rto_ran_in_corner = true;
            opt::RepeaterTreeOptOptions rto_opts;
            rto_opts.max_utilization = opt_limit;
            rto_opts.check_hold = true;
            rto_opts.hold_margin_s = cfg.hold_margin_s;
            rto_opts.use_gr_routes = true;
            rto_opts.max_trees = 128;
            rto_opts.max_commits = 32;
            rto_opts.field_port = &field_port;
            rto_opts.enable_in_place_polarity_swap = true;
            rto_opts.enable_vg_on_existing_trees = true;
            rto_opts.enable_hierarchical_vg_ss_dp = true;
            rto_opts.enable_post_rebuild_polish = repair_opts.search.polish;
            rto_opts.climb_multi_fanout_parents = true;
            const auto rto_r =
                opt::runRepeaterTreeOpt(target_eval, target_scale, target_candidates, rto_opts);
            std::clog << "[SETUP-RTO] extracted=" << rto_r.trees_extracted
                      << " committed=" << rto_r.trees_committed
                      << " pol_swap=" << rto_r.in_place_pol_swap_wins
                      << " ss_dp=" << rto_r.ss_dp_wins
                      << " vg2p=" << rto_r.dual_pol_vg_wins
                      << " bypass=" << rto_r.critical_bypass_wins
                      << " ins=" << rto_r.inserted_repeaters
                      << " rem=" << rto_r.removed_repeaters << '\n';
          }
          opt::ForwardSlewResult drv_result;
          if (best_target_drv > 0u) {
            opt::ForwardSlewOptions alt_drv_opts;
            alt_drv_opts.check_hold = true;
            alt_drv_opts.hold_margin_s = cfg.hold_margin_s;
            alt_drv_opts.slew_ratio_thresh = 0.98f;
            alt_drv_opts.cap_ratio_thresh = 0.98f;
            alt_drv_opts.max_passes = additionalSetupDrvPasses(repair_opts.max_passes);
            alt_drv_opts.max_utilization = opt_limit;
            alt_drv_opts.field_port = &field_port;
            if (drvOnly() && opts.search.enabled()) {
              std::clog << "[SETUP-DRV-ONLY] passes=" << alt_drv_opts.max_passes
                        << " wave=" << label << '\n';
            }
            drv_result = opt::runForwardSlewPass(
                target_eval, target_scale, target_candidates, alt_drv_opts);
          }
          result = {};
          if (best_target_tns < 0.0) {
            result = opt::runRepairSetup(target_eval, target_scale, target_candidates,
                                         target_dap.valid() ? &target_dap : nullptr, repair_opts);
          }
          result.upsized_cells += drv_result.driver_upsizes;
          result.load_downsizes += drv_result.load_downsizes;
          if (repair_opts.search.gcell && abacus.active()) {
            const uint32_t rebounded = abacus.reboundTowardOrigin(2);
            if (rebounded > 0) {
              std::vector<ieco::InstId> moved;
              abacus.applyPendingToDb(&moved);
              for (ieco::InstId mi : moved) {
                for (ieco::PinId p : design.instPins(mi)) {
                  const ieco::NetId nn = design.pinNet(p);
                  if (nn != ieco::kInvalidId && design.isNetAlive(nn)) routing.markDirtyNet(nn);
                }
              }
            }
          }
          if (routing.dirtyNetCount()) routing.updateDirtyNets(cfg.gr_max_overflow_iters);
          // RepairSetup can consume the routing queue itself. Refresh primary first so
          // any minor post-route hold jitter (e.g., ExactEgr RC delta on an already-tight
          // hold path) can be repaired inside the same guarded transaction before rejecting.
          primary_after = refreshCorner(routing, parasitics);
          if (routing.isUsingExactEgr() && cfg.enable_hold_repair && primary_after.valid() &&
              primary_after.pins.setup == primary_before.pins.setup &&
              primary_after.pins.hold == primary_before.pins.hold &&
              !primary_after.preservesHold(primary_before, cfg.hold_margin_s, &saved_primary) &&
              primary_after.result.metrics.hold_wns >=
                  primary_before.result.metrics.hold_wns - 5e-12f) {
            const float before_tns_ps = primary_after.result.metrics.hold_tns * 1e12f;
            analysis::LocalConeEvaluator primary_eval(session, parasitics, &abacus);
            opt::CellCandidates primary_cands_storage;
            const opt::CellCandidates* primary_cands = &target_candidates;
            if (!target_primary) {
              primary_cands_storage.build(design, primary, cfg.respect_dont_use);
              primary_cands = &primary_cands_storage;
            }
            const uint32_t vt_swaps = runZeroDispVtHoldPolish(
                session, primary_eval, *primary_cands, cfg.hold_margin_s, scale.d_fo4, 64,
                cfg.setup_margin_s);
            if (vt_swaps > 0) {
              primary_after = refreshCorner(routing, parasitics);
            }
            uint32_t pri_hold_bufs = 0;
            if (!primary_after.preservesHold(primary_before, cfg.hold_margin_s, &saved_primary)) {
              auto pri_hold_opts = testHoldOptions(cfg, opt_limit);
              pri_hold_opts.max_passes = 1;
              pri_hold_opts.max_buffers_per_pass = 64;
              pri_hold_opts.enable_zone23_tradeoff = false;
              const auto repair =
                  opt::runRepairHold(session, parasitics, scale, &abacus, pri_hold_opts);
              pri_hold_bufs = repair.inserted_buffers;
              if (routing.dirtyNetCount()) routing.updateDirtyNets(cfg.gr_max_overflow_iters);
              primary_after = refreshCorner(routing, parasitics);
            }
            std::clog << "[iECO-SETUP-PRIMARY-HOLD] vt_swaps=" << vt_swaps
                      << " bufs=" << pri_hold_bufs
                      << " tns_ps=" << primary_before.result.metrics.hold_tns * 1e12
                      << "->" << before_tns_ps
                      << "->" << primary_after.result.metrics.hold_tns * 1e12 << '\n';
          }
          test_hold_buffers = 0;
          if (test_sta.isAttached()) {
            test_after = refreshCorner(routing, test_rc);
            // Keep the Setup edits and the scan repair in the same transaction.
            // Never try to repair a timing view with missing checks.
            // Also repair substantial pre-existing scan-mode hold violations (>20ps TNS)
            // that stayed inside the 1ps incremental noise band under a fast GR model.
            if (cfg.post_gr_setup_repair_test_hold && test_after.valid() &&
                test_after.pins.setup == test_before.pins.setup &&
                test_after.pins.hold == test_before.pins.hold &&
                (!test_after.preservesHold(test_before, cfg.hold_margin_s, &saved_test) ||
                 test_after.result.metrics.hold_tns < cfg.hold_margin_s - 20e-12f)) {
              auto hold_opts = testHoldOptions(cfg, opt_limit);
              hold_opts.max_passes = 1;
              const auto repair = opt::runRepairHold(session, test_rc, scale, &abacus, hold_opts);
              test_hold_buffers = repair.inserted_buffers;
              if (routing.dirtyNetCount()) routing.updateDirtyNets(cfg.gr_max_overflow_iters);
              test_after = refreshCorner(routing, test_rc);
              std::clog << "[iECO-SETUP-TEST-HOLD] trial_buffers=" << test_hold_buffers
                        << " tns_ps=" << test_before.result.metrics.hold_tns * 1e12
                        << "->" << repair.hold_tns_before_s * 1e12
                        << "->" << test_after.result.metrics.hold_tns * 1e12 << '\n';
            }
            test_ok = test_after.preserves(test_before, wns_noise_ps * 1e-12, 1e-12,
                                           cfg.hold_margin_s, &saved_test);
          } else {
            test_ok = true;
          }
          // Refresh both setup views after any test-hold insertions.
          if (test_hold_buffers > 0) {
            primary_after = refreshCorner(routing, parasitics);
          }
          alt_after = refreshCorner(routing, alt_rc);
          const auto& p1 = primary_after.result.metrics;
          const auto& m1 = alt_after.result.metrics;
          primary_ok = primary_after.preserves(
              primary_before, guard.max_wns_drop_ps * 1e-12, primary_tns_tolerance_s,
              cfg.hold_margin_s, &saved_primary);
          alt_ok = alt_after.preserves(alt_before, wns_noise_ps * 1e-12, 1e-12,
                                        cfg.hold_margin_s, &saved_alt);
          const auto& target_after = target_primary ? p1 : m1;
          target_improved = additionalSetupCornerImproved(
              static_cast<float>(best_target_tns), best_target_drv, target_after.setup_tns,
              target_after.slew_violations + target_after.cap_violations, tns_noise_ps * 1e-12);
          worst_setup_ok =
              std::min(p1.setup_wns, m1.setup_wns) >=
                  std::min(p0.setup_wns, m0.setup_wns) - wns_noise_ps * 1e-12 &&
              std::min(p1.setup_tns, m1.setup_tns) >=
                  std::min(p0.setup_tns, m0.setup_tns) - tns_noise_ps * 1e-12;
          legal = legalizer::checkPlacement(design).legal();
          if (repair_opts.search.checkpoint) {
            // Keep the original absolute guards even after earlier commits.
            // Do not accumulate WNS or Hold tolerance across checkpoints.
            worst_setup_ok = worst_setup_ok && std::min(p1.setup_tns, m1.setup_tns) >= best_worst_tns;
          }
          checks_passed = target_improved && primary_ok && alt_ok && worst_setup_ok && test_ok && legal;
          if (opts.search.enabled()) {
            std::clog << "[SETUP-VIEWS] primary_tns_ps=" << p1.setup_tns * 1e12
                      << " alt_tns_ps=" << m1.setup_tns * 1e12
                      << " primary_wns_ps=" << p1.setup_wns * 1e12
                      << " alt_wns_ps=" << m1.setup_wns * 1e12
                      << " primary_hold_ps=" << p1.hold_wns * 1e12
                      << " alt_hold_ps=" << m1.hold_wns * 1e12
                      << " primary_hold_tns_ps=" << p1.hold_tns * 1e12
                      << " alt_hold_tns_ps=" << m1.hold_tns * 1e12
                      << " scan=" << test_sta.isAttached()
                      << " scan_hold_tns_ps=" << (test_sta.isAttached() ?
                              test_after.result.metrics.hold_tns * 1e12 : 0.0)
                      << " slew=" << p1.slew_violations << " cap=" << p1.cap_violations
                      << " primary_ok=" << primary_ok << " alt_ok=" << alt_ok
                      << " scan_ok=" << test_ok << " legal=" << legal
                      << " checks=" << checks_passed << " sta_trials=" << target_eval.trialEvaluations()
                      << " elapsed_ms=" << std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - search_started).count() << '\n';
          }
        }, guard, true, nullptr, &checks_passed);
      };
      // A successful pass becomes the next rollback boundary. Each pass
      // remains one guarded physical transaction, including scan Hold fixes.
      // Stop at the first unsafe pass, leaving the latest safe design live.
      auto search = opts;
      search.search.checkpoint = false;
      // Fallback and retries share the restored initial design and search policy.
      uint32_t tried_drv_passes_mask = 0u;
      if (opts.search.checkpoint) {
        opt::SetupProgress progress;
        auto segment = opts;
        segment.max_passes = 1;
        segment.progress = &progress;
        uint32_t kept_passes = 0, attempts = 0, total_hold = 0, total_sized = 0, total_buffers = 0;
        uint32_t total_splits = 0, total_isolations = 0;
        for (uint32_t n = 0; n < opts.max_passes && progress.commits < opts.max_commits; ++n) {
          if (stage_progress.cancelled()) return;
          const auto slots = design.numNetSlots();
          ++attempts;
          const bool accepted = attempt("setup_checkpoint", segment);
          std::clog << "[SETUP-CHECKPOINT] pass=" << n + 1 << " kept=" << accepted
                    << " slots=" << slots << " test_hold_buffers=" << test_hold_buffers << '\n';
          if (!accepted) {
            if (n == 0 && drvOnly()) {
              tried_drv_passes_mask |= additionalSetupDrvPassBit(segment.max_passes);
            }
            // The GR transaction has already restored topology, primary
            // parasitics, demand checksum and wirelength. Reconcile the other
            // timing views before returning the surviving checkpoint.
            alt_rc.eraseNetsFrom(slots);
            if (test_sta.isAttached()) test_rc.eraseNetsFrom(slots);
            auto restored = [&](const CornerSnapshot& now, const CornerSnapshot& prior) {
              return now.preserves(prior, 1e-12, 1e-12, cfg.hold_margin_s) &&
                     prior.preserves(now, 1e-12, 1e-12, cfg.hold_margin_s);
            };
            if (design.numNetSlots() != slots || !restored(measureCorner(primary), saved_primary) ||
                !restored(refreshCorner(routing, alt_rc), saved_alt) ||
                (test_sta.isAttached() && !restored(refreshCorner(routing, test_rc), saved_test)))
              throw std::runtime_error("additional Setup checkpoint failed to restore all timing views");
            std::clog << "[SETUP-RESTORED] passes=" << kept_passes << " views_ok=1\n";
            break;
          }
          saved_primary = primary_after;
          saved_alt = alt_after;
          if (test_sta.isAttached()) saved_test = test_after;
          const auto& p = saved_primary.result.metrics;
          const auto& m = saved_alt.result.metrics;
          const auto& accepted_target = target_primary ? p : m;
          best_target_tns = accepted_target.setup_tns;
          best_target_drv = accepted_target.slew_violations + accepted_target.cap_violations;
          best_worst_tns = std::min(p.setup_tns, m.setup_tns);
          ++kept_passes;
          total_hold += test_hold_buffers;
          total_sized += result.upsized_cells;
          total_buffers += result.rebuffered_nets;
          total_splits += result.branch_splits;
          total_isolations += result.logic_isolations;
          res.post_gr_setup_commits += result.upsized_cells + result.pin_swaps +
              result.load_downsizes + result.chain_resizes + result.unbuffered_cells +
              result.rebuffered_nets;
          if (progress.plateau || (best_target_tns >= 0.0 && best_target_drv == 0u)) break;
        }
        if (kept_passes == 0 && opts.max_passes > 1) {
          // A GR rejection after passing all STA checks can recur even in a
          // longer batch with the same topology. Use the original VG policy
          // for that retry. A timing rejection can recover in a longer batch.
          const bool original_policy = checks_passed && opts.search.needsJointVg();
          if (original_policy) {
            const auto prev_search = search.search;
            search.search = {};
            search.search.profile = opts.search.profile;
            if (additionalSetupDrvPolicyChanged(prev_search, search.search, abacus.active())) {
              tried_drv_passes_mask = 0u;
            }
          }
          std::clog << "[SETUP-CHECKPOINT-FALLBACK] restored=1 passes=" << opts.max_passes
                    << " original_policy=" << original_policy << '\n';
        } else {
          res.hold_buffers_inserted += total_hold;
          std::clog << "[iECO-SETUP-CORNER] committed=" << (kept_passes > 0)
                    << " target=" << target_name << " checkpoint=1 requested_passes=" << opts.max_passes
                    << " passes=" << kept_passes << " attempts=" << attempts
                    << " primary_ok=" << saved_primary.preserves(
                        primary_before, guard.max_wns_drop_ps * 1e-12, primary_tns_tolerance_s,
                        cfg.hold_margin_s)
                    << " alt_ok=" << saved_alt.preserves(
                        alt_before, wns_noise_ps * 1e-12, 1e-12, cfg.hold_margin_s)
                    << " test_ok=" << (!test_sta.isAttached() ||
                        saved_test.preserves(test_before, wns_noise_ps * 1e-12, 1e-12, cfg.hold_margin_s))
                    << " worst_setup_ok=" << (best_worst_tns >= std::min(p0.setup_tns, m0.setup_tns) &&
                        std::min(saved_primary.result.metrics.setup_wns, saved_alt.result.metrics.setup_wns)
                            >= std::min(p0.setup_wns, m0.setup_wns) - wns_noise_ps * 1e-12)
                    << " legal=" << legalizer::checkPlacement(design).legal()
                    << " target_improved=" << additionalSetupCornerImproved(
                        target_before.setup_tns, initial_target_drv, static_cast<float>(best_target_tns),
                        best_target_drv, tns_noise_ps * 1e-12)
                    << " test_hold_buffers=" << total_hold << " upsized=" << total_sized
                    << " rebuffered=" << total_buffers
                    << " branch_splits=" << total_splits << " logic_isolation=" << total_isolations
                    << " primary_tns_ns=" << p0.setup_tns * 1e9 << "->"
                    << saved_primary.result.metrics.setup_tns * 1e9
                    << " tns_ns=" << m0.setup_tns * 1e9 << "->"
                    << saved_alt.result.metrics.setup_tns * 1e9 << '\n';
          return;
        }
      }
      const bool drv_only = drvOnly();
      auto claimBudget = [&](uint32_t passes) {
        if (!drv_only) return true;
        const auto bit = additionalSetupDrvPassBit(passes);
        if (tried_drv_passes_mask & bit) return false;
        tried_drv_passes_mask |= bit;
        return true;
      };
      bool kept = claimBudget(search.max_passes) && attempt("setup_corner", search);
      while (!kept && legal && search.max_passes > 1) {
        if (stage_progress.cancelled()) return;
        // In worst-TNS mode a late resize can break Hold in both functional
        // views. Allow a shorter attempt even if the target itself failed
        // that check. The retry still has to pass every original guard.
        const bool retry_for_timing = target_improved && !checks_passed &&
                                      (cfg.post_gr_setup_worst_tns || alt_ok);
        const auto next_passes = nextAdditionalSetupRetryPasses(search.max_passes, drv_only);
        if (!next_passes || (!drv_only && search.max_passes == 2 && !retry_for_timing)) break;
        // One pass is the only shorter DRV budget. A failed checkpoint may have tried it.
        if (!claimBudget(next_passes)) break;
        // Retry a shorter search from the restored route and timing baseline.
        // The other views can still hold RC for net slots reclaimed on undo.
        if (!measureCorner(primary).preserves(primary_before, 1e-12, 1e-12, cfg.hold_margin_s)) {
          throw std::runtime_error("primary STA did not recover after setup rollback");
        }
        alt_rc.eraseNetsFrom(original_net_slots);
        if (!refreshCorner(routing, alt_rc).preserves(alt_before, 1e-12, 1e-12, cfg.hold_margin_s)) {
          throw std::runtime_error("additional Setup STA did not recover after rollback");
        }
        if (test_sta.isAttached()) {
          test_rc.eraseNetsFrom(original_net_slots);
          if (!refreshCorner(routing, test_rc).preserves(test_before, 1e-12, 1e-12, cfg.hold_margin_s)) {
            throw std::runtime_error("test STA did not recover after additional Setup rollback");
          }
        }
        search.max_passes = next_passes;
        std::clog << "[iECO-SETUP-CORNER-RETRY] primary_ok=" << primary_ok
                  << " alt_ok=" << alt_ok << " worst_setup_ok=" << worst_setup_ok
                  << " test_ok=" << test_ok << " target_improved=" << target_improved
                  << " passes=" << search.max_passes << '\n';
        kept = attempt("setup_corner_retry", search);
      }
      if (kept) {
        res.hold_buffers_inserted += test_hold_buffers;
        res.post_gr_setup_commits += result.upsized_cells + result.pin_swaps +
            result.load_downsizes + result.chain_resizes + result.unbuffered_cells +
            result.rebuffered_nets;
      }
      const auto& m1 = alt_after.result.metrics;
      std::clog << "[iECO-SETUP-CORNER] committed=" << kept << " sdc=" << alt_cfg.sdc_path
                << " rc=" << (cfg.post_gr_setup_use_hold_rc ? "hold" : "setup")
                << " target=" << target_name << " target_improved=" << target_improved
                << " requested_passes=" << opts.max_passes << " passes=" << search.max_passes
                << " setup_pins=" << alt_before.pins.setup.size()
                << " alt_ok=" << alt_ok << " primary_ok=" << primary_ok
                << " worst_setup_ok=" << worst_setup_ok
                << " test_ok=" << test_ok << " legal=" << legal
                << " test_hold_buffers=" << (kept ? test_hold_buffers : 0)
                << " wns_ps=" << m0.setup_wns * 1e12 << "->" << m1.setup_wns * 1e12
                << " tns_ns=" << m0.setup_tns * 1e9 << "->" << m1.setup_tns * 1e9
                << " primary_wns_ps=" << p0.setup_wns * 1e12
                << "->" << primary_after.result.metrics.setup_wns * 1e12
                << " primary_tns_ns=" << p0.setup_tns * 1e9
                << "->" << primary_after.result.metrics.setup_tns * 1e9
                << " upsized=" << result.upsized_cells << " rebuffered=" << result.rebuffered_nets
                << " branch_splits=" << result.branch_splits
                << " logic_isolation=" << result.logic_isolations << '\n';
    };

    if (cfg.post_gr_setup_only) {
      polishAdditionalSetup();
      if (stage_progress.cancelled()) return res;
      session.design().reconnectSupplies();
      finalizeGr();
      publishPostGr();
      if (!stage_progress.finish()) return res;
      res.ok = true;
      res.stopped_early = true;
      telemetry.stopped_after = "post_gr";
      return res;
    }
    const double wns_init_ps = curWnsPs();

    // Pre-RepairHold setup hold-floor:
    //   Default: floor global hold at 0.0s (with enforce_local_hold_floor=false).
    //   When --prehold-coneopt-unlock-hold is enabled: allow a bounded -45ps hold budget
    //   (well inside UsefulSkew's -100ps floor so ConeOpt unlocks setup gains without ever
    //   triggering UsefulSkew rollback or RepairHold buffer explosion!).
    const bool bounded_hold_unlock =
        cfg.prehold_coneopt_unlock_hold && cfg.enable_hold_repair;
    const float pre_hold_setup_margin_s = bounded_hold_unlock ? -45e-12f : 0.0f;
    const bool pre_hold_check_hold = true;
    GrWaveGuardConfig pre_hold_gr_guard;
    if (bounded_hold_unlock) {
      pre_hold_gr_guard.max_hold_wns_drop_ps = 55.0;
    }

    // 7.1 Post-GR Stage 3s strict zero-displacement same-footprint polish
    //     (Plan Section 6 item 7: same-width VT/sizing + endpoint FF polish up to over_target_s!)
    const float post_gr_over_target_s =
        (scale.clk_period > 0.0f)
            ? std::clamp(0.14f * scale.clk_period, 100e-12f, 260e-12f)
            : 150e-12f;
    if (cfg.enable_post_gr_zero_disp_polish) {
      const auto zp = opt::runZeroDispSameFootprintPolish(
          eval, candidates, pre_hold_setup_margin_s, 512, post_gr_over_target_s);
      res.zero_disp_swaps = zp.swapped + zp.pin_swapped;
    }

    // 7.1b Pre-RepairDesign forward topological slew/load-cap cleanup on 3D GR RC (zero buffers!)
    {
      opt::ForwardSlewOptions fs_opts;
      fs_opts.check_hold = pre_hold_check_hold;
      fs_opts.hold_margin_s = pre_hold_setup_margin_s;
      fs_opts.slew_ratio_thresh = std::min(0.85f, 1.0f - cfg.slew_margin);
      fs_opts.cap_ratio_thresh = std::min(0.75f, 1.0f - cfg.cap_margin);
      fs_opts.max_utilization = std::min(opt_limit, 0.972);
      fs_opts.field_port = &field_port;
      // A cleaner driver can still slow many endpoints through its input
      // load. Check the whole batch after routing. On rejection the next
      // RepairDesign pass sees the restored design and its actual DRVs.
      runGuardedGrWave("forward_slew", [&] {
        opt::runForwardSlewPass(eval, scale, candidates, fs_opts);
      }, makeCongestionGuard(liveGrOverflow()));
    }

    // 7.1c Pre-RD emergency AreaRecovery when entering Post-GR already pinned at or above
    //      cfg.max_utilization with real DRV or Hold violations (e.g. ultra-dense blocks at ~96%
    //      util + 44k slew DRVs): reclaim whitespace first so 7.2 RepairDesign can insert buffers!
    {
      const auto pre_71c_m = session.timing().globalMetrics();
      const uint32_t pre_71c_drv =
          pre_71c_m.slew_violations + pre_71c_m.cap_violations + pre_71c_m.fanout_violations;
      const double pre_71c_util = computePostGrUtil();
      if (cfg.enable_post_gr_area_recovery &&
          pre_71c_util >= cfg.max_utilization - 0.005 &&
          (pre_71c_drv > 0 || pre_71c_m.hold_wns < -1e-12f)) {
        opt::AreaRecoveryOptions ar_emg;
        ar_emg.zero_displacement_only = false;
        ar_emg.run_delete_buffer = true;
        ar_emg.clk_period_s = scale.clk_period;
        ar_emg.drv_cushion = 0.85f;
        ar_emg.slack_floor_s = std::max(50e-12f, 1.5f * scale.d_fo4);
        ar_emg.hold_margin_s = 0.0f;
        ar_emg.max_edits = std::max<uint32_t>(2048u, session.design().aliveInstCount() / 8u);
        ar_emg.field_port = &field_port;
        auto emg_guard = makeCongestionGuard(liveGrOverflow(), pre_hold_gr_guard);
        emg_guard.max_wns_drop_ps = 50.0;
        opt::AreaRecoveryResult are;
        if (runGuardedGrWave("pre_rd_area_recovery", [&] {
              are = opt::runAreaRecovery(eval, candidates, ar_emg);
            }, emg_guard)) {
          res.area_recovery_edits += are.overdrive_resized + are.area_resized + are.deleted_buffers;
        }
      }
    }

    if (stage_progress.cancelled()) return res;
    // 7.2 Post-GR DRV repair on 3D GR trees (transactional guard + culprit wave bisection)
    {
      const auto pre_72_m = session.timing().globalMetrics();
      const double util_before_72 = computePostGrUtil();
      const double ovf_before_72 = liveGrOverflow();
      const uint32_t pre_72_drv =
          pre_72_m.slew_violations + pre_72_m.cap_violations + pre_72_m.fanout_violations;
      const double drv_util_cap_72 =
          (pre_72_drv > 0)
              ? std::min(0.985, std::max(cfg.max_utilization, util_before_72 + 0.015))
              : std::min(cfg.max_utilization, 0.975);
      const auto rd72_ovf_cfg = defaultRd72OverflowGuardConfig();

      auto evalRd72Accept = [&](const ieco::TimingMetrics& base_m, uint32_t base_drv,
                                const ieco::TimingMetrics& post_m, uint32_t post_drv,
                                double post_ovf, double post_util) -> bool {
        if (!std::isfinite(post_m.setup_wns)) return false;
        const auto ovf_dec = evaluatePostGrDrvOverflowCliff(
            session.routing().isAttached(), ovf_before_72, post_ovf, base_drv, post_drv,
            rd72_ovf_cfg);
        const bool sabotaged =
            (base_drv == 0 && (post_drv > 0 || post_m.setup_wns < base_m.setup_wns - 25e-12f)) ||
            (post_drv >= base_drv && post_m.setup_wns < base_m.setup_wns - 45e-12f) ||
            (post_m.setup_wns < base_m.setup_wns - 150e-12f) ||
            (post_m.setup_wns < pre_72_m.setup_wns - 150e-12f) || ovf_dec.ovf_cliff;
        const bool util_ok =
            analysis::withinUtilizationBudget(util_before_72, post_util, drv_util_cap_72);
        return util_ok && !sabotaged;
      };

      std::vector<ieco::NetId> rd72_edited_nets;
      bool rd72_monolithic_failed = false;
      {
        GrRouteCheckpoint routes(session);
        abacus.init(session.design());
        ieco::EcoTransaction rd72_tx(session.design());
        abacus.beginTx();
        // Exhaust zero-buffer driver upsizing BEFORE inserting DRV buffers so dense
        // dies repair weak drivers at ~1/5th the area cost instead of burning util headroom.
        uint32_t rd72_resized = 0;
        uint32_t rd72_bufs = 0;
        if (pre_72_drv > 0) {
          opt::RepairDesignOptions rd_up_opts;
          rd_up_opts.pre_placement = false;
          rd_up_opts.slew_margin = cfg.slew_margin;
          rd_up_opts.cap_margin = cfg.cap_margin;
          rd_up_opts.allow_buffering = false;
          rd_up_opts.max_passes = 3;
          rd_up_opts.max_utilization = std::max(util_before_72 + 0.001, drv_util_cap_72 - 0.002);
          rd_up_opts.respect_dont_use = cfg.respect_dont_use;
          rd_up_opts.respect_dont_touch = cfg.respect_dont_touch;
          rd_up_opts.use_gr_routes = true;
          rd_up_opts.edited_nets_out = &rd72_edited_nets;
          const auto rd_up = opt::runRepairDesign(session, parasitics, scale, &abacus, rd_up_opts);
          rd72_resized += rd_up.resized_drivers;
          if (rd_up.resized_drivers > 0) {
            syncDirtyGr();
            session.timing().updateIncremental();
          }
        }
        const auto mid_72_m = session.timing().globalMetrics();
        const uint32_t mid_72_drv =
            mid_72_m.slew_violations + mid_72_m.cap_violations + mid_72_m.fanout_violations;
        if (mid_72_drv > 0 || pre_72_drv == 0) {
          opt::RepairDesignOptions rd_opts;
          rd_opts.pre_placement = false;
          rd_opts.slew_margin = cfg.slew_margin;
          rd_opts.cap_margin = cfg.cap_margin;
          rd_opts.max_utilization = std::max(computePostGrUtil() + 0.001, drv_util_cap_72 - 0.002);
          rd_opts.respect_dont_use = cfg.respect_dont_use;
          rd_opts.respect_dont_touch = cfg.respect_dont_touch;
          rd_opts.use_gr_routes = true;
          rd_opts.edited_nets_out = &rd72_edited_nets;
          const auto rd = opt::runRepairDesign(session, parasitics, scale, &abacus, rd_opts);
          rd72_resized += rd.resized_drivers;
          rd72_bufs += rd.inserted_buffers;
          if (rd.inserted_buffers > 0 || rd.resized_drivers > 0) {
            syncDirtyGr();
            session.timing().updateIncremental();
          }
        }
        const auto post_72_m = session.timing().globalMetrics();
        const uint32_t post_72_drv =
            post_72_m.slew_violations + post_72_m.cap_violations + post_72_m.fanout_violations;
        const double ovf_after_72 = liveGrOverflow();
        const double util_after_72 = computePostGrUtil();
        const bool ok_72 = evalRd72Accept(pre_72_m, pre_72_drv, post_72_m, post_72_drv,
                                          ovf_after_72, util_after_72);
        if (!ok_72 && (rd72_bufs > 0 || rd72_resized > 0)) {
          std::clog << "[iECO-POSTGR] ROLLBACK rd_72: ovf " << ovf_before_72 << "->"
                    << ovf_after_72 << " wns " << (pre_72_m.setup_wns * 1e12f) << "->"
                    << (post_72_m.setup_wns * 1e12f) << "ps drv " << pre_72_drv << "->"
                    << post_72_drv << "\n";
          routes.rollback("rd_72", rd72_tx, abacus, parasitics);
          rd72_monolithic_failed = true;
        } else if (!ok_72) {
          abacus.rollbackTx();
          rd72_tx.rollback();
        } else {
          abacus.commitTx();
          rd72_tx.commit();
          res.post_gr_drv_buffers = rd72_bufs;
        }
      }
      // Transactional wave culprit bisection: recover valid DRV fixes if monolithic rd_72 failed.
      if (rd72_monolithic_failed && rd72_edited_nets.size() > 1u) {
        std::unordered_set<ieco::NetId> uniq_seen;
        std::vector<ieco::NetId> uniq_nets;
        uniq_nets.reserve(rd72_edited_nets.size());
        for (ieco::NetId nid : rd72_edited_nets) {
          if (uniq_seen.insert(nid).second) uniq_nets.push_back(nid);
        }
        if (uniq_nets.size() > 1u) {
          uint32_t bis_bufs = 0;
          // Initialize Abacus ONCE across all subset trials instead of rebuilding 24x (R05).
          abacus.init(session.design());
          const auto [bis_ok, bis_skip] = bisectTransactionalNetWave(
              uniq_nets,
              [&](const std::vector<ieco::NetId>& subset) -> bool {
                std::unordered_set<ieco::NetId> allow_set(subset.begin(), subset.end());
                std::vector<ieco::NetId> trial_touched(subset.begin(), subset.end());
                const auto sub_pre_m = session.timing().globalMetrics();
                const uint32_t sub_pre_drv = sub_pre_m.slew_violations +
                                             sub_pre_m.cap_violations +
                                             sub_pre_m.fanout_violations;
                GrRouteCheckpoint sub_routes(session, /*incremental=*/true, subset);
                ieco::EcoTransaction sub_tx(session.design());
                abacus.beginTx();
                uint32_t sub_mut = 0;
                uint32_t sub_bufs = 0;
                if (sub_pre_drv > 0) {
                  opt::RepairDesignOptions uo;
                  uo.pre_placement = false;
                  uo.slew_margin = cfg.slew_margin;
                  uo.cap_margin = cfg.cap_margin;
                  uo.allow_buffering = false;
                  uo.max_passes = 2;
                  uo.max_utilization =
                      std::max(computePostGrUtil() + 0.001, drv_util_cap_72 - 0.002);
                  uo.respect_dont_use = cfg.respect_dont_use;
                  uo.respect_dont_touch = cfg.respect_dont_touch;
                  uo.use_gr_routes = true;
                  uo.allowed_nets = &allow_set;
                  uo.gr_max_overflow_iters = 2;
                  uo.gr_touched_nets_out = &trial_touched;
                  const auto r_u = opt::runRepairDesign(session, parasitics, scale, &abacus, uo);
                  sub_mut += r_u.resized_drivers;
                }
                opt::RepairDesignOptions ro;
                ro.pre_placement = false;
                ro.slew_margin = cfg.slew_margin;
                ro.cap_margin = cfg.cap_margin;
                ro.max_passes = 2;
                ro.max_utilization = std::max(computePostGrUtil() + 0.001, drv_util_cap_72 - 0.002);
                ro.respect_dont_use = cfg.respect_dont_use;
                ro.respect_dont_touch = cfg.respect_dont_touch;
                ro.use_gr_routes = true;
                ro.allowed_nets = &allow_set;
                ro.gr_max_overflow_iters = 2;
                ro.gr_touched_nets_out = &trial_touched;
                const auto r_b = opt::runRepairDesign(session, parasitics, scale, &abacus, ro);
                sub_mut += r_b.resized_drivers + r_b.inserted_buffers;
                sub_bufs += r_b.inserted_buffers;
                if (sub_mut == 0) {
                  abacus.rollbackTx();
                  sub_tx.rollback();
                  return true;
                }
                syncDirtyGrIncremental(/*max_ovf_iters=*/2u, &trial_touched);
                session.timing().updateIncremental();
                const auto sub_post_m = session.timing().globalMetrics();
                const uint32_t sub_post_drv = sub_post_m.slew_violations +
                                              sub_post_m.cap_violations +
                                              sub_post_m.fanout_violations;
                const double sub_post_ovf = liveGrOverflow();
                const double sub_post_util = computePostGrUtil();
                if (evalRd72Accept(sub_pre_m, sub_pre_drv, sub_post_m, sub_post_drv, sub_post_ovf,
                                   sub_post_util)) {
                  abacus.commitTx();
                  sub_tx.commit();
                  bis_bufs += sub_bufs;
                  return true;
                }
                sub_routes.rollbackIncremental("rd_72_bisect", sub_tx, abacus, parasitics,
                                               trial_touched);
                return false;
              },
              /*max_trials=*/24u, /*max_initial_chunk=*/32u, /*min_chunk=*/1u,
              remainingBisectWallS());
          res.post_gr_drv_buffers += bis_bufs;
          if (bis_ok > 0) {
            extractAllGrParasitics(session, parasitics);
            std::clog << "[iECO-POSTGR] rd_72_bisect: committed_nets=" << bis_ok
                      << " skipped_nets=" << bis_skip << " bufs=" << bis_bufs << "\n";
          }
        }
      }
    }
    const double wns_rd_ps = curWnsPs();

    // Compute live core utilization & initial GR overflow so ultra-dense (>= 90%) or
    // congested (ovf >= 80) designs reclaim hotspot whitespace early and avoid
    // area/routing-bloating VG/clone/tree-splitting edits during Post-GR while still
    // running clean sizing, VT, pin-swap, unbuffer, and area-neutral dissolve!
    double post_gr_util = computePostGrUtil();
    const double pre_ar_live_ovf = liveGrOverflow();

    // Demand-driven gate for AreaRecovery on already-passing (WNS >= 0) designs:
    // never erode positive frequency cushion on clean, uncongested passing chips unless
    // physical whitespace is genuinely needed for utilization, congestion, or hold buffers.
    auto needCleanAreaRecovery = [&](double util_now, double ovf_now, float hold_wns_now) -> bool {
      return (util_now >= opt_limit - 0.015) || (ovf_now >= 50.0) || (hold_wns_now < -10e-12f);
    };

    if (stage_progress.cancelled()) return res;
    // 7.2b Pre-ConeOpt AreaRecovery: interleaved whitespace & side-load reclamation BEFORE
    //      ConeOpt on failing designs OR passing designs with real physical demand (util,
    //      congestion, or hold headroom). On severely overflowing dies (ovf >= 2000), keep
    //      zero-displacement same-footprint downsizing to avoid ExactEgr rip-up spikes.
    const auto pre_ar_m = session.timing().globalMetrics();
    const bool pre_ar_setup_clean = (pre_ar_m.setup_wns >= 0.0f);
    const bool run_pre_ar =
        !postGrBudgetExceeded("7.2b_pre_ar") &&
        cfg.enable_post_gr_area_recovery &&
        (pre_ar_setup_clean
             ? needCleanAreaRecovery(post_gr_util, pre_ar_live_ovf, pre_ar_m.hold_wns)
             : (post_gr_util >= 0.80 || pre_ar_live_ovf >= 100.0 ||
                pre_ar_m.setup_wns < -2.0f * scale.d_fo4));
    if (run_pre_ar) {
      const bool setup_clean = pre_ar_setup_clean;
      const bool dense_starved = ((post_gr_util >= 0.88 || pre_ar_live_ovf >= 200.0) && !setup_clean);
      const bool severe_ovf_ar = (pre_ar_live_ovf >= 2000.0);
      opt::AreaRecoveryOptions ar_pre;
      ar_pre.zero_displacement_only = severe_ovf_ar;
      ar_pre.run_delete_buffer = !severe_ovf_ar;
      ar_pre.clk_period_s = scale.clk_period;
      ar_pre.d_fo4_s = scale.d_fo4;
      ar_pre.drv_cushion = dense_starved ? 0.72f : 0.70f;
      ar_pre.slack_floor_s =
          setup_clean
              ? std::max(ar_pre.slack_floor_s, post_gr_over_target_s + 50e-12f)
              : std::max(80e-12f, 2.5f * scale.d_fo4);
      ar_pre.hold_margin_s = 0.0f;
      ar_pre.max_edits = std::max<uint32_t>(1024u, session.design().aliveInstCount() / 16u);
      ar_pre.field_port = &field_port;
      opt::AreaRecoveryResult arp;
      if (runGuardedGrWave("pre_cone_area_recovery", [&] {
            arp = opt::runAreaRecovery(eval, candidates, ar_pre);
          }, makeCongestionGuard(pre_ar_live_ovf, pre_hold_gr_guard))) {
        res.area_recovery_edits += arp.overdrive_resized + arp.area_resized + arp.deleted_buffers;
      }
      post_gr_util = computePostGrUtil();
    }

    const double wns_pre_ar_ps = curWnsPs();

    // 7.2c Pre-ConeOpt redundant buffer-chain dissolve on 3D GR RC (merged from Stage 5.1b:
    //      removes stacked midplace/RD buffers BEFORE 7.3a ConeOpt upsizes them!).
    opt::RepeaterTreeOptResult pre_rto_gr;
    if (!postGrBudgetExceeded("7.2c_pre_rto") && session.timing().globalMetrics().setup_wns < 0.0f) {
      opt::RepeaterTreeOptOptions diss_opts;
      diss_opts.max_utilization = opt_limit;
      diss_opts.check_hold = pre_hold_check_hold;
      diss_opts.hold_margin_s = pre_hold_setup_margin_s;
      diss_opts.use_gr_routes = true;
      diss_opts.enable_dissolve = true;
      diss_opts.enable_parallel_single = false;
      diss_opts.enable_balanced_inv_tree = false;
      diss_opts.enable_balanced_buf_tree = false;
      diss_opts.enable_super_sink_dp = false;
      diss_opts.enable_compact_hfn_tree = false;
      diss_opts.enable_dual_polarity_vg = false;
      diss_opts.enable_critical_branch_bypass = false;
      diss_opts.include_unbuffered_hfn = false;
      diss_opts.max_trees = 128;
      diss_opts.max_commits = 64;
      diss_opts.field_port = &field_port;
      if (!runGuardedGrWave("pre_rto", [&] {
            pre_rto_gr = opt::runRepeaterTreeOpt(eval, scale, candidates, diss_opts);
          }, pre_hold_gr_guard)) {
        // Roll back the edit counts, but keep the time spent evaluating the pass.
        pre_rto_gr = {.elapsed_ms = pre_rto_gr.elapsed_ms};
      }
      if (pre_rto_gr.trees_committed > 0) {
        post_gr_util = computePostGrUtil();
      }
    }
    const double wns_pre_rto_ps = curWnsPs();
    // The post-GR VT prepass can increase leakage. It is opt-in. Use the
    // complete endpoint set to check the rerouted batch before committing.
    if (cfg.post_gr_vt_sweep && candidates.vtGroups().count > 1) {
      syncDirtyGr();
      auto& timing = session.timing();
      const auto before = timing.globalMetricsDetailed();
      const auto& base = before.metrics;
      if (before.valid && base.setup_wns < -2.0f * scale.d_fo4) {
        const auto swaps = opt::criticalVtSwaps(
            session.design(), timing, candidates, 0.35f * base.setup_wns,
            cfg.hold_margin_s + 0.5f * scale.d_fo4);
        if (!swaps.empty()) {
          const auto pins = timing.measuredEndpointPins();
          uint32_t changed = 0;
          bool valid = false;
          GrWaveGuardConfig guard;
          guard.max_wns_drop_ps = guard.max_wns_drop_with_tns_gain_ps = 1.0;
          guard.max_hold_wns_drop_ps = 1.0;
          guard.max_new_drv = guard.max_new_slew_with_wns_gain = 0;
          const bool keep = runGuardedGrWave("critical_vt", [&] {
            for (const auto& [inst, master] : swaps) {
              if (session.design().replaceMaster(inst, master)) ++changed;
            }
            syncDirtyGr();
            timing.updateIncremental();
            const auto after = timing.globalMetricsDetailed();
            const auto observed = timing.measuredEndpointPins();
            const auto& m = after.metrics;
            valid = changed > 0 && after.valid && after.complete_requireds && after.complete_drv &&
                    pins.setup == observed.setup && pins.hold == observed.hold &&
                    m.setup_tns > base.setup_tns && m.fanout_violations <= base.fanout_violations;
          }, guard, true, nullptr, &valid);
          if (keep) res.zero_disp_swaps += changed;
          const auto final = timing.globalMetrics();
          std::clog << "[iECO-POSTGR-VT] groups=" << candidates.vtGroups().count
                    << " tried=" << changed << " committed=" << (keep ? changed : 0)
                    << " wns_ps=" << base.setup_wns * 1e12 << "->" << final.setup_wns * 1e12
                    << " tns_ns=" << base.setup_tns * 1e9 << "->" << final.setup_tns * 1e9 << '\n';
        }
      }
    }
    // Give deep, already buffered trees a chance to shed levels before the
    // first sizing sweep. The regular tree portfolio still runs later.
    if (cfg.post_gr_early_tree && session.timing().globalMetrics().setup_wns < 0.0f) {
      opt::RepeaterTreeOptOptions early;
      early.max_utilization = opt_limit;
      early.check_hold = pre_hold_check_hold;
      early.hold_margin_s = pre_hold_setup_margin_s;
      early.field_port = &field_port;
      early.enable_dissolve = false;
      early.enable_parallel_single = false;
      early.enable_super_sink_dp = false;
      early.enable_compact_hfn_tree = false;
      early.enable_dual_polarity_vg = false;
      early.include_unbuffered_hfn = false;
      early.enable_critical_branch_bypass = false;
      early.min_existing_depth = 4;
      early.min_existing_repeaters = 12;
      early.max_trees = 16;
      early.max_commits = 12;
      opt::RepeaterTreeOptResult result;
      auto guard = pre_hold_gr_guard;
      guard.max_tns_drop_fraction = guard.tns_noise_ps = 0.0;
      guard.max_wns_drop_ps = guard.max_wns_drop_with_tns_gain_ps = 1.0;
      guard.max_new_drv = guard.max_new_slew_with_wns_gain = 0;
      const auto before = session.timing().globalMetrics();
      const bool kept = runGuardedGrWave("early_tree", [&] {
        result = opt::runRepeaterTreeOpt(eval, scale, candidates, early);
      }, guard);
      if (kept) res.post_gr_setup_commits += result.trees_committed;
      const auto after = session.timing().globalMetrics();
      std::clog << "[iECO-EARLY-TREE] tried=" << result.trees_attempted
                << " kept=" << (kept ? result.trees_committed : 0u)
                << " removed=" << (kept ? result.removed_repeaters : 0u)
                << " inserted=" << (kept ? result.inserted_repeaters : 0u)
                << " wns_ps=" << before.setup_wns * 1e12 << "->" << after.setup_wns * 1e12
                << " tns_ns=" << before.setup_tns * 1e9 << "->" << after.setup_tns * 1e9 << '\n';
    }
    const double co1_live_ovf = liveGrOverflow();
    const double alive_net_cnt = alive_nets_d;
    const bool co1_severe_cong = (co1_live_ovf >= std::max(8000.0, 0.10 * alive_net_cnt));
    const bool co1_mod_cong = (co1_live_ovf >= std::max(500.0, 0.02 * alive_net_cnt));
    const bool co1_high_dense = (post_gr_util >= 0.92);
    auto makePreHoldGuard = [&](double ovf) {
      auto g = makeCongestionGuard(ovf, pre_hold_gr_guard);
      const auto cur_m = session.timing().globalMetrics();
      g.max_hold_wns_drop_ps = computePreHoldMaxHoldDropPs(
          g.max_hold_wns_drop_ps, cur_m.setup_wns, session.timing().hasDualCorner(),
          cur_m.hold_wns);
      return g;
    };
    const auto co1_guard = makePreHoldGuard(co1_live_ovf);

    if (stage_progress.cancelled()) return res;
    // 7.3a Post-GR Pass-1 Multi-Operator Setup ConeOpt (congestion & local-feasibility aware:
    //      severely congested dies avoid expanding edits; dense dies keep single-buffer low-Cin
    //      load/logic isolation gated by local free-site + congestion feasibility rather than a
    //      blanket global-util kill-switch; if co1 and co1_safe both roll back, run a WNS-preserving
    //      focused fallback wave so valid WNS recovery is not lost to wide-band TNS churn!)
    opt::ConeOptResult co1;
    if (!postGrBudgetExceeded("7.3a_co1")) {
      auto runCo1Pass = [&](bool allow_expansion, bool allow_iso, bool wns_tight_only = false) {
        opt::ConeOptOptions co_opts;
        if (cfg.post_gr_max_wall_s > 0.0) {
          co_opts.max_wall_s = std::max(30.0, remainingPostGrWallS() * 0.60);
        }
        co_opts.use_slack_loss_cones = cfg.coneopt_slack_loss_cones;
        co_opts.independent_topology_waves = cfg.coneopt_independent_topology_waves;
        co_opts.per_group_band = cfg.coneopt_per_group_band;
        co_opts.flow_ranking = cfg.coneopt_flow_ranking;
        co_opts.check_hold = pre_hold_check_hold;
        co_opts.hold_margin_s = pre_hold_setup_margin_s;
        co_opts.use_gr_routes = true;
        if (wns_tight_only) {
          co_opts.run_zero_disp_prepass = false;
          co_opts.enable_lr_sizing = false;
          co_opts.run_wide_band = false;
          co_opts.run_tns_band = false;
          co_opts.run_wns_focus = true;
          co_opts.run_post_legalize_polish = true;
        }
        co_opts.allow_vg_rebuffer = allow_expansion;
        co_opts.allow_load_isolation = allow_iso;
        co_opts.allow_branch_split = cfg.post_gr_branch_split && allow_iso;
        co_opts.allow_logic_isolation = cfg.post_gr_logic_isolation && allow_iso;
        co_opts.max_phase_b_vg_probes = cfg.post_gr_vg_probes;
        co_opts.vg_policy = cfg.post_gr_vg_policy;
        co_opts.allow_clone = allow_expansion && !cfg.post_gr_data_only;
        if (cfg.post_gr_data_only) {
          co_opts.allow_logic_restructure = false;
          co_opts.allow_endpoint_ff = false;
        }
        co_opts.dense_clone_bottlenecks_only = (co1_mod_cong || co1_high_dense);
        if (co1_severe_cong) {
          co_opts.dap_area_weight_ps_per_um2 = 1.6;
        } else if (co1_mod_cong) {
          co_opts.dap_area_weight_ps_per_um2 = 1.25;
        }
        co_opts.max_utilization = std::min(opt_limit, 0.965);
        co_opts.wns_focus_max_utilization = std::min(opt_limit, 0.972);
        // Gate moves on congested or >=92% dense dies cause Abacus chain-shoving & routing churn.
        co_opts.allow_gate_move = allow_expansion && !co1_mod_cong && !co1_high_dense;
        // Keep embedded tree rebuffer enabled even in safe mode (cone_opt.cpp automatically
        // restricts it to area-neutral dissolve + INV2 when allow_vg_rebuffer == false!).
        co_opts.allow_tree_rebuffer = !wns_tight_only;
        co_opts.guard_tree_pass = [&](const std::function<void()>& run_tree) {
          return runGuardedGrWave("co1_tree", run_tree, makePreHoldGuard(liveGrOverflow()));
        };
        co_opts.max_commits_per_phase =
            wns_tight_only ? std::max<uint32_t>(256u, session.design().aliveInstCount() / 16u)
                           : std::max<uint32_t>(1024u, session.design().aliveInstCount() / 6u);
        co_opts.field_port = &field_port;
        co_opts.search = cfg.post_gr_setup_search;
        co1 = opt::runConeOpt(eval, scale, candidates, dap.valid() ? &dap : nullptr, co_opts);
      };
      const bool co1_allow_iso = !co1_severe_cong;
      const bool skip_expansion_first = co1_severe_cong || (post_gr_util >= 0.95);
      bool co1_kept = false;
      if (skip_expansion_first) {
        co1_kept = runGuardedGrWave(
            "co1_safe", [&] { runCo1Pass(/*allow_expansion=*/false, co1_allow_iso); }, co1_guard);
      } else {
        co1_kept = runGuardedGrWave(
            "co1", [&] { runCo1Pass(/*allow_expansion=*/true, co1_allow_iso); }, co1_guard);
        if (!co1_kept) {
          co1_kept = runGuardedGrWave(
              "co1_safe", [&] { runCo1Pass(/*allow_expansion=*/false, co1_allow_iso); }, co1_guard);
        }
      }
      if (!co1_kept && session.timing().globalMetrics().setup_wns < 0.0f) {
        auto tight_guard = co1_guard;
        tight_guard.max_wns_drop_ps = 1.0;
        tight_guard.max_wns_drop_with_tns_gain_ps = 1.0;
        tight_guard.max_new_drv = 0;
        co1_kept = runGuardedGrWave(
            "co1_wns_tight",
            [&] { runCo1Pass(/*allow_expansion=*/false, co1_allow_iso, /*wns_tight_only=*/true); },
            tight_guard);
      }
      if (!co1_kept) co1 = {};
      res.post_gr_setup_commits += co1.zero_disp_commits + co1.wide_band_commits +
                                  co1.tns_band_commits + co1.wns_focus_commits + co1.polish_commits;
      if (cfg.post_gr_branch_split) {
        std::clog << "[iECO-BRANCH-SPLIT] committed=" << co1.branch_splits << '\n';
      }
    }
    const double wns_co1_ps = curWnsPs();
    post_gr_util = computePostGrUtil();

    if (stage_progress.cancelled()) return res;
    // 7.3b Mid-Pass AreaRecovery (interleaved whitespace & side-load reclamation!) +
    //      Per-Tree GR-Verified RepeaterTreeOpt (dissolve stacked chains & buffer heavy tails!)
    opt::RepeaterTreeOptResult rto_gr;
    uint32_t mid_ar_edits = 0;
    if (!postGrBudgetExceeded("7.3b_mid_ar_rto")) {
      const float over_target_s = post_gr_over_target_s;
      if (cfg.enable_post_gr_area_recovery) {
        const auto mid_ar_det = session.timing().globalMetricsDetailed();
        const auto& mid_ar_m = mid_ar_det.metrics;
        const bool setup_clean = (mid_ar_m.setup_wns >= 0.0f);
        const float mid_raw_wns = std::isfinite(mid_ar_det.raw_setup_wns)
                                      ? mid_ar_det.raw_setup_wns
                                      : mid_ar_m.setup_wns;
        const double mid_ar_ovf = liveGrOverflow();
        const bool run_mid_ar =
            !setup_clean || needCleanAreaRecovery(post_gr_util, mid_ar_ovf, mid_ar_m.hold_wns);
        if (run_mid_ar) {
          const bool severe_ovf_mid = (mid_ar_ovf >= 2000.0);
          opt::AreaRecoveryOptions ar_mid;
          ar_mid.zero_displacement_only = severe_ovf_mid;
          ar_mid.run_delete_buffer = !severe_ovf_mid;
          ar_mid.clk_period_s = scale.clk_period;
          ar_mid.d_fo4_s = scale.d_fo4;
          ar_mid.slack_floor_s =
              setup_clean
                  ? std::max({ar_mid.slack_floor_s, over_target_s + 50e-12f,
                              std::max(0.0f, mid_raw_wns) + 2.0f * scale.d_fo4})
                  : std::max(80e-12f, 2.0f * scale.d_fo4);
          ar_mid.hold_margin_s = 0.0f;
          ar_mid.max_edits = std::max<uint32_t>(1024u, session.design().aliveInstCount() / 16u);
          ar_mid.field_port = &field_port;
          opt::AreaRecoveryResult arm;
          if (runGuardedGrWave("mid_area_recovery", [&] {
                arm = opt::runAreaRecovery(eval, candidates, ar_mid);
              }, makePreHoldGuard(mid_ar_ovf))) {
            mid_ar_edits = arm.overdrive_resized + arm.area_resized + arm.deleted_buffers;
            res.area_recovery_edits += mid_ar_edits;
          }
          post_gr_util = computePostGrUtil();
        }
      }
      if (session.timing().globalMetrics().setup_wns < 0.0f) {
        const double rto_live_ovf = liveGrOverflow();
        const bool rto_congested_or_dense =
            (rto_live_ovf >= std::max(500.0, 0.02 * alive_net_cnt)) || (post_gr_util >= 0.945);
        if (!runGuardedGrWave(
                "rto_gr",
                [&]() {
                  opt::RepeaterTreeOptOptions rto_opts;
                  rto_opts.max_utilization = opt_limit;
                  rto_opts.max_local_utilization =
                      std::min(0.955f, static_cast<float>(opt_limit) - 0.005f);
                  rto_opts.check_hold = pre_hold_check_hold;
                  rto_opts.hold_margin_s = pre_hold_setup_margin_s;
                  rto_opts.use_gr_routes = true;
                  rto_opts.verify_per_tree_gr = true;
                  rto_opts.max_trees =
                      std::clamp<uint32_t>(session.design().aliveNetCount() / 150u, 64u, 128u);
                  rto_opts.max_commits =
                      std::clamp<uint32_t>(session.design().aliveNetCount() / 300u, 24u, 48u);
                  rto_opts.field_port = &field_port;
                  if (rto_congested_or_dense) {
                    rto_opts.max_trees = std::min(rto_opts.max_trees, 48u);
                    rto_opts.max_commits = std::min(rto_opts.max_commits, 24u);
                    rto_opts.only_area_neutral_rebuilds = true;
                    rto_opts.enable_dissolve = true;
                    rto_opts.enable_in_place_polarity_swap = true;
                    rto_opts.enable_balanced_inv_tree = true;
                    rto_opts.enable_critical_branch_bypass = true;
                    rto_opts.enable_parallel_single = false;
                    rto_opts.enable_balanced_buf_tree = false;
                    rto_opts.enable_super_sink_dp = false;
                    rto_opts.enable_compact_hfn_tree = false;
                    rto_opts.enable_dual_polarity_vg = false;
                    rto_opts.include_unbuffered_hfn = false;
                  } else {
                    rto_opts.enable_in_place_polarity_swap = true;
                    rto_opts.enable_vg_on_existing_trees = true;
                    rto_opts.enable_hierarchical_vg_ss_dp = cfg.post_gr_setup_search.rto;
                    rto_opts.enable_post_rebuild_polish = true;
                    rto_opts.climb_multi_fanout_parents = cfg.post_gr_setup_search.rto;
                  }
                  rto_gr = opt::runRepeaterTreeOpt(eval, scale, candidates, rto_opts);
                },
                makePreHoldGuard(rto_live_ovf))) {
          rto_gr = {.elapsed_ms = rto_gr.elapsed_ms};
        }
      }
    }

    syncDirtyGr();
    const double wns_gr1_ps = curWnsPs();

    if (stage_progress.cancelled()) return res;
    // 7.3c The second pass normally polishes gates plus locally-feasible load/logic isolation.
    // Retry pure gate polish on the restored design if the TNS or isolation pass loses quality.
    opt::ConeOptResult co2;
    auto runPolish = [&](bool revisit, bool allow_iso) {
      opt::ConeOptOptions co2_opts;
      if (cfg.post_gr_max_wall_s > 0.0) {
        co2_opts.max_wall_s = std::max(20.0, remainingPostGrWallS() * 0.50);
      }
      co2_opts.use_slack_loss_cones = cfg.coneopt_slack_loss_cones;
      co2_opts.independent_topology_waves = cfg.coneopt_independent_topology_waves;
      co2_opts.per_group_band = cfg.coneopt_per_group_band;
      co2_opts.flow_ranking = cfg.coneopt_flow_ranking;
      co2_opts.check_hold = pre_hold_check_hold;
      co2_opts.hold_margin_s = pre_hold_setup_margin_s;
      co2_opts.use_gr_routes = true;
      co2_opts.run_zero_disp_prepass = false;
      co2_opts.run_wide_band = false;
      co2_opts.run_tns_band = true;
      co2_opts.run_wns_focus = true;
      co2_opts.run_post_legalize_polish = true;
      const double co2_live_ovf = liveGrOverflow();
      const bool co2_severe_cong = (co2_live_ovf >= std::max(8000.0, 0.10 * alive_net_cnt));
      const bool co2_congested_or_dense =
          (co2_live_ovf >= std::max(500.0, 0.02 * alive_net_cnt)) || (post_gr_util >= 0.945);
      const bool co2_sparse_viol =
          !co2_congested_or_dense && (post_gr_util < 0.88) && (co2_live_ovf < 200.0) &&
          (session.timing().globalMetrics().setup_wns < -50e-12f);
      const bool co2_struct = cfg.post_gr_setup_search.ops && !co2_congested_or_dense;
      // Interleaved AreaRecovery/RTO -> ConeOpt: whenever mid_area_recovery freed silicon or
      // rto_gr rebuilt critical trees, run coupled bidirectional KKT LR inside co2 so newly
      // unlocked headroom & rebuilt cones immediately get full X6..X16 co-sizing!
      co2_opts.enable_lr_sizing = (mid_ar_edits >= 8u || rto_gr.trees_committed > 0u);
      co2_opts.search = cfg.post_gr_setup_search;
      co2_opts.allow_vg_rebuffer = co2_struct;
      co2_opts.allow_clone = (co2_struct || co2_sparse_viol) && !cfg.post_gr_data_only;
      if (cfg.post_gr_data_only) co2_opts.allow_endpoint_ff = false;
      co2_opts.allow_gate_move = co2_struct;
      co2_opts.allow_tree_rebuffer = cfg.post_gr_setup_search.rto && !co2_congested_or_dense;
      co2_opts.allow_logic_restructure = co2_struct && !cfg.post_gr_data_only;
      co2_opts.allow_unbuffer = cfg.post_gr_setup_search.ops || co2_congested_or_dense;
      if (co2_congested_or_dense) {
        co2_opts.dap_area_weight_ps_per_um2 = 1.8;
      }
      co2_opts.max_utilization = std::min(opt_limit, 0.972);
      co2_opts.wns_focus_max_utilization = std::min(opt_limit, 0.972);
      co2_opts.max_commits_per_phase =
          std::max<uint32_t>(512u, session.design().aliveInstCount() / 10u);
      co2_opts.field_port = &field_port;
      const bool eff_iso = allow_iso && !co2_severe_cong;
      co2_opts.tns_topology_polish = revisit && !co2_congested_or_dense;
      co2_opts.allow_load_isolation = eff_iso;
      co2_opts.allow_branch_split = cfg.post_gr_branch_split && eff_iso;
      co2_opts.allow_logic_isolation = cfg.post_gr_logic_isolation && eff_iso;
      co2_opts.max_phase_b_vg_probes = cfg.post_gr_vg_probes;
      co2_opts.vg_policy = cfg.post_gr_vg_policy;

      auto guard = makePreHoldGuard(co2_live_ovf);
      if (revisit) {
        guard.max_tns_drop_fraction = guard.tns_noise_ps = 0.0;
        guard.max_wns_drop_ps = guard.max_wns_drop_with_tns_gain_ps = 1.0;
        guard.max_new_drv = guard.max_new_slew_with_wns_gain = 0;
      }
      const auto before = session.timing().globalMetrics();
      const bool kept = runGuardedGrWave(revisit ? "co2_tns" : (eff_iso ? "co2" : "co2_safe"), [&] {
        co2 = opt::runConeOpt(eval, scale, candidates, dap.valid() ? &dap : nullptr, co2_opts);
      }, guard);
      if (revisit) {
        const auto after = session.timing().globalMetrics();
        std::clog << "[iECO-TNS-POLISH] kept=" << kept
                  << " rebuffered=" << (kept ? co2.rebuffered_nets : 0u)
                  << " branches=" << (kept ? co2.branch_splits : 0u)
                  << " wns_ps=" << before.setup_wns * 1e12 << "->" << after.setup_wns * 1e12
                  << " tns_ns=" << before.setup_tns * 1e9 << "->" << after.setup_tns * 1e9 << '\n';
      }
      return kept;
    };
    const bool try_tns = !postGrBudgetExceeded("7.3c_co2") && cfg.post_gr_tns_polish &&
                         session.routing().isAttached() &&
                         session.timing().globalMetrics().setup_tns < 0.0f;
    const bool co2_want_iso = session.timing().globalMetrics().setup_wns < 0.0f;
    bool co2_kept = try_tns && runPolish(/*revisit=*/true, /*allow_iso=*/true);
    if (!co2_kept && !postGrBudgetExceeded("7.3c_co2")) {
      co2_kept = runPolish(/*revisit=*/false, co2_want_iso);
      if (!co2_kept && co2_want_iso && !postGrBudgetExceeded("7.3c_co2_safe")) {
        co2_kept = runPolish(/*revisit=*/false, /*allow_iso=*/false);
      }
    }
    if (!co2_kept) co2 = {};
    res.post_gr_setup_commits += co2.tns_band_commits + co2.wns_focus_commits + co2.polish_commits;
    if (cfg.post_gr_logic_isolation) {
      std::clog << "[iECO-LOGIC-ISOLATION] co1=" << co1.logic_isolations
                << " co2=" << co2.logic_isolations << '\n';
    }
    const double wns_co2_ps = curWnsPs();

    syncDirtyGr();
    const double wns_gr2_ps = curWnsPs();

    post_gr_util = computePostGrUtil();
    std::clog << "[iECO-POSTGR] rd_bufs=" << res.post_gr_drv_buffers
              << " co1_ovf=" << co1_live_ovf
              << " util=" << post_gr_util
              << " cone1[up=" << co1.upsized_cells << "(lr=" << co1.lr_sized_cells << ")"
              << " ff=" << co1.endpoint_ff_swaps
              << " ld=" << co1.load_downsizes << " ch=" << co1.chain_resizes
              << " rest=" << co1.restructures << " ub=" << co1.unbuffered_cells
              << " tr=" << co1.tree_rebuf_commits << " ps=" << co1.pin_swaps
              << " cl=" << co1.cloned_cells << " vg=" << co1.rebuffered_nets
              << "(+" << co1.inserted_buffers << ")] rto[diss="
              << (pre_rto_gr.dissolved_wins + rto_gr.dissolved_wins)
              << "(-" << (pre_rto_gr.removed_repeaters + rto_gr.removed_repeaters)
              << ") par1=" << rto_gr.par1_wins
              << " inv2=" << rto_gr.inv2_wins << " buf2=" << rto_gr.buf2_wins
              << " ss=" << rto_gr.ss_dp_wins << " hfn=" << rto_gr.compact_hfn_wins
              << " vg=" << rto_gr.dual_pol_vg_wins
              << " byp=" << rto_gr.critical_bypass_wins
              << "] cone2[up=" << co2.upsized_cells << "(lr=" << co2.lr_sized_cells << ")"
              << " ff=" << co2.endpoint_ff_swaps
              << " ld=" << co2.load_downsizes << " rest=" << co2.restructures
              << " ps=" << co2.pin_swaps << "] ar=" << res.area_recovery_edits
              << " pre_rto_ms=" << pre_rto_gr.elapsed_ms
              << " rto_ms=" << rto_gr.elapsed_ms << std::endl;

    if (stage_progress.cancelled()) return res;
    // 7.4-7.5 Physical skew may borrow hold slack only within this transaction.
    // If repair cannot return it to the same endpoints, run Two-Phase Hold:
    //   Phase A (`hold_safe_z1`): zero-setup-damage Shared-Upstream-Cut + Zone-1 + Upstream-Iso
    //                             committed independently so it can NEVER be rolled back by tradeoff!
    //   Phase B (`hold_tradeoff`): only for residual negative hold (`hold_wns < -1ps`), guarded
    //                              by unified Hold-vs-Setup Pareto acceptance!
    auto repairHold = [&](bool conservative_zero_margin = false, bool allow_tradeoff = true,
                          bool run_zero_area = true, float margin_override_s = -1.0f) {
      // Hold rollback must start from a synchronized clock tree after skew edits.
      syncDirtyGr();
      const auto pre_rh_m = session.timing().globalMetrics();
      const uint32_t pre_rh_drv = pre_rh_m.slew_violations + pre_rh_m.cap_violations;
      const double util = computePostGrUtil();
      const double hold_ovf = liveGrOverflow();
      const float cur_hold_wns = pre_rh_m.hold_wns;
      const bool severe_cong_hold = (hold_ovf >= 2000.0);
      const float req_margin_s =
          (margin_override_s >= 0.0f) ? margin_override_s : cfg.hold_margin_s;
      opt::RepairHoldOptions opts;
      opts.hold_margin_s =
          (conservative_zero_margin || severe_cong_hold)
              ? 0.0f
              : ((util >= 0.945 || hold_ovf >= 500.0) ? std::min(req_margin_s, 30e-12f)
                                                      : req_margin_s);
      opts.setup_margin_s = cfg.setup_margin_s;
      opts.enable_shared_upstream_cut = true;
      opts.enable_zone23_tradeoff = allow_tradeoff;
      opts.zero_area_first = run_zero_area;
      opts.max_passes = (conservative_zero_margin || severe_cong_hold) ? 4 : 8;
      opts.max_buffers_per_pass =
          (util >= 0.94)
              ? 250u
              : ((conservative_zero_margin || severe_cong_hold || margin_override_s >= 0.0f)
                     ? 450u
                     : 1000u);
      const double hold_util_cap =
          (cur_hold_wns < -1e-12f)
              ? std::min(0.992, std::max(opt_limit, util + 0.025))
              : std::min(opt_limit, std::max(0.945, util + 0.065));
      opts.max_utilization = hold_util_cap;
      // Positive-margin cushion (`hold >= 0`) must never breach `opt_limit` (fixes dense-die bloat!).
      opts.positive_margin_max_utilization = opt_limit;
      // Always expose full Liberty delay/area buffer catalog (no arbitrary -50ps cutoff!).
      opts.include_wider_hold_buffers = !severe_cong_hold;
      opts.extra_site_radius_rows = 12;
      opts.respect_dont_use = cfg.respect_dont_use;
      opts.respect_dont_touch = cfg.respect_dont_touch;
      auto rh_res = opt::runRepairHold(session, parasitics, scale, &abacus, opts);
      // Immediately clean any minor incidental post-reroute DRV ripple inside the hold wave
      // (zero-buffer hold-safe ForwardSlew) so a 2..16-net slew bump never triggers rollback!
      if (rh_res.inserted_buffers > 0) {
        syncDirtyGr();
        session.timing().updateIncremental();
        const auto post_rh_det = session.timing().globalMetricsDetailed();
        const auto& post_rh_m = post_rh_det.metrics;
        const uint32_t post_rh_drv = post_rh_m.slew_violations + post_rh_m.cap_violations;
        if (post_rh_drv > pre_rh_drv && (post_rh_drv - pre_rh_drv) <= 32u) {
          analysis::LocalConeEvaluator hdrv_eval(session, parasitics, &abacus);
          opt::ForwardSlewOptions hdrv_opts;
          hdrv_opts.check_hold = true;
          const float post_rh_raw_hold = std::isfinite(post_rh_det.raw_hold_wns)
                                             ? post_rh_det.raw_hold_wns : post_rh_m.hold_wns;
          hdrv_opts.hold_margin_s =
              opt::detail::computeAchievedHoldFloor(post_rh_raw_hold, cfg.hold_margin_s) - 1.0e-12f;
          hdrv_opts.slew_ratio_thresh = 0.98f;
          hdrv_opts.cap_ratio_thresh = 0.98f;
          hdrv_opts.max_passes = 1;
          hdrv_opts.max_utilization =
              std::min(0.992, std::max(opt_limit, computePostGrUtil() + 0.005));
          hdrv_opts.field_port = &field_port;
          (void)opt::runForwardSlewPass(hdrv_eval, scale, candidates, hdrv_opts);
        }
      }
      return rh_res;
    };
    opt::RepairHoldResult rh;
    const bool try_skew = cfg.enable_useful_skew && !cfg.post_gr_data_only &&
                          session.timing().isPropagatedClock() &&
                          session.timing().globalMetrics().setup_wns < 0.0f;
    std::clog << "[iECO-CLOCK] skew=" << cfg.enable_useful_skew << " eligible=" << try_skew
              << " hold=" << cfg.enable_hold_repair << " dual_corner="
              << session.timing().hasDualCorner() << '\n';
    bool joint_accepted = false;
    uint32_t pre_skew_hold_bufs = 0;
    GrWaveGuardConfig hold_gcfg = makeCongestionGuard(liveGrOverflow());
    hold_gcfg.max_wns_drop_ps = 8.0;
    hold_gcfg.tns_noise_ps = 600.0;
    hold_gcfg.max_tns_drop_fraction = 0.05;
    GrWaveGuardConfig hold_pareto_gcfg = hold_gcfg;
    hold_pareto_gcfg.allow_hold_pareto = true;
    hold_pareto_gcfg.max_hold_pareto_wns_drop_ps =
        (scale.clk_period > 0.0f)
            ? std::clamp(0.025 * static_cast<double>(scale.clk_period) * 1e12, 24.0, 35.0)
            : 25.0;
    hold_pareto_gcfg.max_new_drv_with_hold_win = 16u;
    GrWaveGuardConfig skew_hold_gcfg = makeCongestionGuard(liveGrOverflow());
    skew_hold_gcfg.max_wns_drop_ps = 2.0;
    skew_hold_gcfg.max_wns_drop_with_tns_gain_ps = 3.0;
    skew_hold_gcfg.allow_setup_hold_pareto = true;
    skew_hold_gcfg.max_setup_hold_pareto_drop_ps = 5.0;
    // 7.4z Standalone Zero-Area / Area-Shrinking Hold Closure (comb + launch FFs) committed
    //      independently BEFORE buffered hold waves so zero-area VT/FF fixes are NEVER discarded
    //      if a downstream buffer wave rolls back (and avoids re-running 5x on retries)!
    bool zero_area_hold_exhausted = false;
    if (cfg.enable_hold_repair && session.timing().hasDualCorner()) {
      opt::ZeroAreaHoldResult za_r;
      GrWaveGuardConfig za_gcfg = hold_gcfg;
      za_gcfg.max_wns_drop_ps = 2.0;
      if (runGuardedGrWave("zero_area_hold", [&] {
            syncDirtyGr();
            opt::RepairHoldOptions za_opts;
            za_opts.hold_margin_s = cfg.hold_margin_s;
            za_opts.setup_margin_s = cfg.setup_margin_s;
            za_opts.enable_zone23_tradeoff = false;
            za_opts.respect_dont_use = cfg.respect_dont_use;
            za_opts.respect_dont_touch = cfg.respect_dont_touch;
            za_r = opt::runZeroAreaHoldClosure(session, parasitics, scale, &abacus, za_opts);
          }, za_gcfg)) {
        res.zero_disp_swaps += za_r.swaps;
        const float post_za_hold = session.timing().globalMetrics().hold_wns;
        // Only suppress inline zero-area hold in downstream RepairHold waves when 7.4z
        // genuinely converged (no active negative hold left OR zero remaining ZA candidates);
        // never lock out zero-area FF/VT swaps while active negative hold remains!
        zero_area_hold_exhausted =
            !opt::detail::isHoldViolating(post_za_hold) || za_r.converged;
        if (za_r.swaps > 0 || za_r.culprits_skipped > 0) {
          std::clog << "[iECO-ZA-HOLD] swaps=" << za_r.swaps << "(ff=" << za_r.ff_swaps << ")"
                    << " culprits=" << za_r.culprits_skipped
                    << " converged=" << (za_r.converged ? 1 : 0)
                    << " hold_wns_ps=" << (za_r.hold_wns_before_s * 1e12f) << "->"
                    << (za_r.hold_wns_after_s * 1e12f) << '\n';
        }
      }
    }
    // 7.4a Pre-Skew Hold cleanup: close real negative hold first (0ps margin, setup-safe only!)
    //      to unlock UsefulSkew without spending density on positive-margin cushions.
    if (try_skew && cfg.enable_hold_repair && session.timing().hasDualCorner() &&
        session.timing().globalMetrics().hold_wns < -1e-12f) {
      const float h_before_ps = session.timing().globalMetrics().hold_wns * 1e12f;
      opt::RepairHoldResult rh_pre;
      if (runGuardedGrWave("pre_skew_hold", [&] {
            syncDirtyGr();
            const double util = computePostGrUtil();
            opt::RepairHoldOptions hopts;
            hopts.hold_margin_s = 0.0f;
            hopts.setup_margin_s = cfg.setup_margin_s;
            hopts.enable_shared_upstream_cut = true;
            hopts.enable_zone23_tradeoff = false;
            hopts.zero_area_first = !zero_area_hold_exhausted;
            hopts.max_passes = 2;
            hopts.max_buffers_per_pass = 250;
            hopts.max_utilization =
                std::min(0.992, std::max(opt_limit, util + 0.025));
            hopts.positive_margin_max_utilization = opt_limit;
            hopts.include_wider_hold_buffers = true;
            hopts.extra_site_radius_rows = 12;
            hopts.respect_dont_use = cfg.respect_dont_use;
            hopts.respect_dont_touch = cfg.respect_dont_touch;
            rh_pre = opt::runRepairHold(session, parasitics, scale, &abacus, hopts);
          }, hold_gcfg)) {
        pre_skew_hold_bufs = rh_pre.inserted_buffers;
      }
      const float h_after_ps = session.timing().globalMetrics().hold_wns * 1e12f;
      std::clog << "[iECO-PRESKEW-HOLD] bufs=" << pre_skew_hold_bufs
                << " hold_wns_ps=" << h_before_ps << "->" << h_after_ps << '\n';
    }
    if (try_skew && !postGrBudgetExceeded("7.4_skew_hold")) {
      std::vector<std::pair<ieco::PinId, float>> hold_floors;
      clock::UsefulSkewResult us;
      joint_accepted = runGuardedGrWave("skew_hold", [&] {
        auto& timing = session.timing();
        timing.ensureRequiredsReady();
        for (auto pin : timing.allEndpointPins()) {
          const float slack = timing.pinWorstSlack(pin, ieco::CornerMode::kEarly);
          if (std::isfinite(slack)) hold_floors.emplace_back(pin, std::min(slack, 0.0f));
        }
        clock::UsefulSkewOptions opts;
        opts.physical_buffers = true;
        opts.respect_dont_use = cfg.respect_dont_use;
        opts.hold_margin_s = cfg.hold_margin_s;
        const float cur_setup_wns_sk = session.timing().globalMetrics().setup_wns;
        const double cur_util_sk = computePostGrUtil();
        const double util_headroom_sk = std::clamp((opt_limit - cur_util_sk) / 0.04, 0.25, 1.0);
        const float eff_fo4_sk = std::max(scale.d_fo4, 20e-12f);
        const float base_hold_budget_sk =
            (cur_setup_wns_sk < 0.0f)
                ? std::clamp(0.25f * std::abs(cur_setup_wns_sk), 1.50f * eff_fo4_sk,
                             4.00f * eff_fo4_sk)
                : (1.50f * eff_fo4_sk);
        opts.allow_repairable_hold_deficit_s =
            cfg.enable_hold_repair
                ? static_cast<float>(static_cast<double>(base_hold_budget_sk) * util_headroom_sk)
                : 0.0f;
        opts.max_utilization = opt_limit;
        opts.parasitics = &parasitics;
        opts.abacus = &abacus;
        us = clock::runDualCornerUsefulSkew(session, scale, opts);
        if (us.ffs_pushed == 0) hold_floors.clear();
        // Inner checkpoint discipline: inside `skew_hold`, pay ONLY mandatory 0ps hold debt
        // (`conservative_zero_margin=true`) so optional positive-margin hold cushion never causes
        // TNS/overflow rollback of a verified UsefulSkew WNS win!
        if (cfg.enable_hold_repair) {
          rh = repairHold(/*conservative_zero_margin=*/true, /*allow_tradeoff=*/false,
                          /*run_zero_area=*/(!zero_area_hold_exhausted || us.ffs_pushed > 0));
        }
      }, skew_hold_gcfg, true, &hold_floors);
      if (joint_accepted) {
        res.useful_skew_ffs = us.ffs_pushed;
        // Optional positive-margin hold cushion runs in its OWN independent guarded wave AFTER
        // UsefulSkew + 0ps hold repayment has committed cleanly.
        if (cfg.enable_hold_repair && cfg.hold_margin_s > 0.0f &&
            session.timing().hasDualCorner() && liveGrOverflow() < 2000.0) {
          opt::RepairHoldResult rh_margin;
          // Carry skew_hold's verified per-endpoint `hold_floors` into optional margin wave.
          if (runGuardedGrWave("post_skew_hold_margin",
                               [&] {
                                 rh_margin = repairHold(/*conservative_zero_margin=*/false,
                                                        /*allow_tradeoff=*/false,
                                                        /*run_zero_area=*/false);
                               },
                               hold_gcfg, /*check_qor=*/true,
                               hold_floors.empty() ? nullptr : &hold_floors)) {
            rh.inserted_buffers += rh_margin.inserted_buffers;
            rh.shared_insertions += rh_margin.shared_insertions;
            rh.upstream_isolated += rh_margin.upstream_isolated;
          }
        }
      } else {
        rh = {};
      }
    }
    if (cfg.enable_hold_repair &&
        (!postGrBudgetExceeded("7.5_hold") ||
         (session.timing().globalMetrics().hold_wns < -1e-12f &&
          (cfg.post_gr_max_wall_s <= 0.0 || postGrElapsedS() < 1.15 * cfg.post_gr_max_wall_s)))) {
      uint32_t phase_a_hold_bufs = rh.inserted_buffers;
      uint32_t phase_b_hold_bufs = 0;
      if (!joint_accepted) {
        // Phase A: Zero-setup-damage Shared-Cut + Zone-1 + Upstream-Isolation (committed independently!
        // Uses hold_pareto_gcfg so incidental post-reroute setup jitter smaller than 0.55x of a
        // major hold-WNS gain is preserved for post_hold_setup rather than discarding the entire fix!)
        opt::RepairHoldResult rh_a;
        if (!runGuardedGrWave("hold_safe_z1",
                              [&] { rh_a = repairHold(false, false, !zero_area_hold_exhausted); },
                              hold_pareto_gcfg)) {
          rh_a = {};
          const auto fb_det = session.timing().globalMetricsDetailed();
          const float fb_raw_hold =
              std::isfinite(fb_det.raw_hold_wns) ? fb_det.raw_hold_wns : fb_det.metrics.hold_wns;
          if (fb_det.metrics.hold_wns < -1e-12f) {
            if (!runGuardedGrWave("hold_safe",
                                  [&] { rh_a = repairHold(true, false, !zero_area_hold_exhausted); },
                                  hold_pareto_gcfg)) {
              rh_a = {};
            }
          } else if (cfg.hold_margin_s > 0.0f && fb_raw_hold < cfg.hold_margin_s - 1e-12f) {
            const float half_margin_s = std::max(25e-12f, 0.5f * cfg.hold_margin_s);
            if (!runGuardedGrWave(
                    "hold_safe_cushion_fb",
                    [&] {
                      rh_a = repairHold(false, false, !zero_area_hold_exhausted, half_margin_s);
                    },
                    hold_pareto_gcfg)) {
              rh_a = {};
            }
          }
        }
        phase_a_hold_bufs = rh_a.inserted_buffers;
        rh = rh_a;
      }
      // 7.5a Zero-buffer upstream slower-VT hold polish BEFORE Phase-B tradeoff buffers!
      if (session.timing().globalMetrics().hold_wns < -1e-12f) {
        analysis::LocalConeEvaluator hvt_eval(session, parasitics, nullptr);
        res.zero_disp_swaps += runZeroDispVtHoldPolish(
            session, hvt_eval, candidates, 0.0f, scale.d_fo4, 512, cfg.setup_margin_s);
      }
      // Phase B: Zero-area slower-VT tradeoff + Pareto-guarded Zone-2/3 narrow buffers ONLY for
      // residual negative hold (`hold_wns < -1ps`)!
      if (session.timing().globalMetrics().hold_wns < -1e-12f) {
        opt::RepairHoldResult rh_b;
        if (runGuardedGrWave("hold_tradeoff", [&] { rh_b = repairHold(true, true, true); },
                             hold_pareto_gcfg)) {
          phase_b_hold_bufs = rh_b.inserted_buffers;
        }
      }
      res.hold_buffers_inserted = pre_skew_hold_bufs + phase_a_hold_bufs + phase_b_hold_bufs;
      // 7.5b Post-Hold 0-buffer upstream VT slowdown fallback + anti-detour setup polish
      if (session.timing().globalMetrics().hold_wns < 0.0f) {
        analysis::LocalConeEvaluator hvt_eval(session, parasitics, nullptr);
        res.zero_disp_swaps += runZeroDispVtHoldPolish(
            session, hvt_eval, candidates, 0.0f, scale.d_fo4, 512, cfg.setup_margin_s);
      }
      if (phase_a_hold_bufs + phase_b_hold_bufs > 0) {
        const auto ph_det = session.timing().globalMetricsDetailed();
        const float ph_raw_hold = std::isfinite(ph_det.raw_hold_wns)
                                      ? ph_det.raw_hold_wns
                                      : ph_det.metrics.hold_wns;
        const float ph_hold_floor =
            opt::detail::computeAchievedHoldFloor(ph_raw_hold, cfg.hold_margin_s);
        const auto ph_zp = opt::runZeroDispSameFootprintPolish(
            eval, candidates, ph_hold_floor, 256, post_gr_over_target_s,
            /*vt_only_pin_identical=*/false, /*enforce_local_hold_floor=*/true);
        res.zero_disp_swaps += ph_zp.swapped + ph_zp.pin_swapped;
      }
    }

    // Record authoritative post-Stage-7.5 unclamped hold slack so Stage 7.6 & 7.7 never silently
    // erode committed positive hold cushion without triggering post-7.7 hold re-repair.
    const auto post_75_m_det = session.timing().globalMetricsDetailed();
    const float post_75_raw_hold = std::isfinite(post_75_m_det.raw_hold_wns)
                                       ? post_75_m_det.raw_hold_wns
                                       : post_75_m_det.metrics.hold_wns;

    if (stage_progress.cancelled()) return res;
    // 7.6 Post-GR Zero-displacement Area Recovery polish + interleaved Post-AR2 WNS micro-pass!
    //     Demand-driven on WNS >= 0 chips so clean passing designs never lose positive cushion.
    const double wns_pre_ar2_ps = curWnsPs();
    uint32_t ar2_edits = 0;
    if (cfg.enable_post_gr_area_recovery && !postGrBudgetExceeded("7.6_ar2")) {
      const float over_target_s = post_gr_over_target_s;
      const auto ar2_det = session.timing().globalMetricsDetailed();
      const auto& ar2_m = ar2_det.metrics;
      const float wns_76 = ar2_m.setup_wns;
      const float raw_wns_76 =
          std::isfinite(ar2_det.raw_setup_wns) ? ar2_det.raw_setup_wns : ar2_m.setup_wns;
      const float raw_hold_76 =
          std::isfinite(ar2_det.raw_hold_wns) ? ar2_det.raw_hold_wns : ar2_m.hold_wns;
      const double util_76 = computePostGrUtil();
      const double ovf_76 = liveGrOverflow();
      const bool run_ar2 =
          (wns_76 < 0.0f) || needCleanAreaRecovery(util_76, ovf_76, ar2_m.hold_wns);
      if (run_ar2) {
        ieco::EcoTransaction ar2_tx(session.design());
        opt::AreaRecoveryOptions ar_opts;
        ar_opts.zero_displacement_only = true;
        ar_opts.run_delete_buffer = false;
        ar_opts.clk_period_s = scale.clk_period;
        ar_opts.d_fo4_s = scale.d_fo4;
        ar_opts.slack_floor_s =
            (wns_76 < -1.5f * scale.d_fo4)
                ? std::max(80e-12f, 2.5f * scale.d_fo4)
                : std::max({ar_opts.slack_floor_s, over_target_s + 50e-12f,
                            (wns_76 >= 0.0f ? (std::max(0.0f, raw_wns_76) + 2.0f * scale.d_fo4)
                                            : 0.0f)});
        ar_opts.hold_margin_s = cfg.hold_margin_s;
        ar_opts.max_edits = std::max<uint32_t>(512u, session.design().aliveInstCount() / 24u);
        ar_opts.field_port = &field_port;
        const auto ar = opt::runAreaRecovery(eval, candidates, ar_opts);
        session.timing().updateIncremental();
        const auto ar2_post_det = session.timing().globalMetricsDetailed();
        const auto& ar2_post = ar2_post_det.metrics;
        const float ar2_post_raw_hold = std::isfinite(ar2_post_det.raw_hold_wns)
                                            ? ar2_post_det.raw_hold_wns
                                            : ar2_post.hold_wns;
        const float ar2_hold_floor =
            opt::detail::computeAreaRecoveryHoldFloor(raw_hold_76, cfg.hold_margin_s);
        const bool ar2_hold_ok =
            ((ar2_m.hold_wns < 0.0f) ? (ar2_post.hold_wns >= ar2_m.hold_wns - 1.5e-12f)
                                     : (ar2_post.hold_wns >= 0.0f)) &&
            (ar2_hold_floor <= 0.0f || !session.timing().hasDualCorner() ||
             ar2_post_raw_hold >= ar2_hold_floor - 1.5e-12f);
        const bool ar2_ok =
            (ar2_post.setup_wns >= ar2_m.setup_wns - 1.5e-12f) &&
            ar2_hold_ok &&
            (ar2_post.slew_violations <= ar2_m.slew_violations) &&
            (ar2_post.cap_violations <= ar2_m.cap_violations);
        if (ar2_ok) {
          ar2_tx.commit();
          ar2_edits = ar.overdrive_resized + ar.area_resized + ar.deleted_buffers;
          res.area_recovery_edits += ar2_edits;
        } else {
          ar2_tx.rollback();
          session.timing().updateIncremental();
        }
      }
    }
    const double wns_after_ar2_raw_ps = curWnsPs();
    // If Stage 7.6 ar2 trimmed side-load capacitance / freed drive headroom on a still-failing
    // design, immediately spend that newly unlocked headroom with a fast guarded, hold-safe
    // Post-AR2 bidirectional KKT LR micro-pass!
    if (!postGrBudgetExceeded("7.6_post_ar2_wns") &&
        session.timing().globalMetrics().setup_wns < -std::max(scale.d_fo4, 25e-12f) &&
        (wns_after_ar2_raw_ps > wns_pre_ar2_ps + 3.0 || ar2_edits >= 16u)) {
      const double ovf_post_ar2 = liveGrOverflow();
      GrWaveGuardConfig post_ar2_guard = makeCongestionGuard(ovf_post_ar2);
      post_ar2_guard.max_wns_drop_ps = 1.0;
      post_ar2_guard.max_wns_drop_with_tns_gain_ps = 1.5;
      post_ar2_guard.max_hold_wns_drop_ps = 1.0;
      post_ar2_guard.max_new_drv = 0;
      post_ar2_guard.max_new_slew_with_wns_gain = 0;
      opt::LagrangianSizingResult ar2_lr;
      if (runGuardedGrWave("post_ar2_wns", [&] {
            opt::LagrangianSizingOptions lr_opts;
            lr_opts.zero_displacement_only = (ovf_post_ar2 >= 2000.0);
            lr_opts.check_hold = true;
            lr_opts.hold_margin_s = cfg.hold_margin_s;
            lr_opts.max_utilization = std::min(opt_limit, 0.972);
            lr_opts.max_outer_rounds = 2u;
            lr_opts.max_commits_per_round = 256u;
            lr_opts.max_commits = 512u;
            lr_opts.use_gr_routes = true;
            lr_opts.field_port = &field_port;
            ar2_lr = opt::runLagrangianGateSizing(eval, scale, candidates, lr_opts);
          }, post_ar2_guard)) {
        res.post_gr_setup_commits += ar2_lr.committed_swaps;
      }
    }
    const double wns_ar2_ps = curWnsPs();

    // Skip disruptive full re-legalization when IncrementalAbacus already kept placement
    // 100% legal (matches PR #600 "passed check_placement; skipping full re-legalization"!).
    if (!legalizer::checkPlacement(session.design()).legal()) {
      legalizer::legalizeRepairPlacement(session.design());
    }
    session.design().reconnectSupplies();
    if (session.routing().isAttached() && session.routing().dirtyNetCount() > 0) {
      session.routing().updateDirtyNets(cfg.gr_max_overflow_iters);
      extractAllGrParasitics(session, parasitics);
    }

    if (stage_progress.cancelled()) return res;
    // 7.7 Final DRV cleanup pass (protected by Hold non-regression guard!):
    //   (a) Run ZERO-buffer upsize-only headroom pass FIRST inside an EcoTransaction so
    //       speculative headroom upsizes roll back cleanly if they re-open Hold violations!
    //   (b) Only insert DRV buffers if real slew/cap violations STILL remain; if real DRV
    //       repair degraded Hold, run a surgical post-7.7 Hold recovery micro-pass.
    //   (c) If any DRV buffers were inserted, re-route & run a quick surgical post-DRV setup
    //       polish so any critical-path DRV buffer gets upsized cleanly instead of stalling WNS!
    if (!postGrBudgetExceeded("7.7_final_drv")) {
      const auto pre_77_m_det = session.timing().globalMetricsDetailed();
      const auto& pre_77_m = pre_77_m_det.metrics;
      const float pre_77_raw_hold =
          std::isfinite(pre_77_m_det.raw_hold_wns) ? pre_77_m_det.raw_hold_wns : pre_77_m.hold_wns;
      const float pre_77_target_hold_floor =
          opt::detail::computeAreaRecoveryHoldFloor(pre_77_raw_hold, cfg.hold_margin_s);
      const float pre_77_hold_floor = std::min(pre_77_m.hold_wns, 0.0f) - 2.0e-12f;
      bool any_drv_edit = false;
      bool rd_up_77a_committed = false;
      uint32_t late_drv_bufs = 0;
      const double ovf_before_77_all = liveGrOverflow();
      // Congestion-coupled GR->DR detour & coupling margin.
      // When CapTable3DModel is active, lateral coupling is modeled directly; retain 14-22% cap /
      // 12-18% slew GR->DR wirelength/jog headroom so marginal weak drivers never slip into PT.
      const bool has_captbl_77 = parasitics.hasCapTableModel();
      const float ovf_log_77 =
          std::log1p(std::max(0.0f, static_cast<float>(ovf_before_77_all)));
      const float eff_cap_margin_77 =
          has_captbl_77
              ? std::min(0.25f, std::max(cfg.cap_margin, 0.14f + std::clamp(0.025f * ovf_log_77, 0.0f, 0.08f)))
              : std::min(0.45f, std::max(cfg.cap_margin, 0.22f + std::clamp(0.06f * ovf_log_77, 0.0f, 0.24f)));
      const float eff_slew_margin_77 =
          has_captbl_77
              ? std::min(0.20f, std::max(cfg.slew_margin, 0.12f + std::clamp(0.02f * ovf_log_77, 0.0f, 0.06f)))
              : std::min(0.35f, std::max(cfg.slew_margin, 0.18f + 0.70f * std::clamp(0.06f * ovf_log_77, 0.0f, 0.24f)));
      {
        const double ovf_before_77a = ovf_before_77_all;
        const double util_before_77a = computePostGrUtil();
        const uint32_t pre_77_drv = pre_77_m.slew_violations + pre_77_m.cap_violations;
        const double drv_util_cap_77a =
            (pre_77_drv > 0)
                ? std::min(0.985, std::max(cfg.max_utilization, util_before_77a + 0.012))
                : std::min(cfg.max_utilization, 0.98);
        const double up_ovf_cap = std::max(
            ovf_before_77a + 60.0,
            ovf_before_77a * (ovf_before_77a >= 2000.0 ? 1.04 : (ovf_before_77a >= 200.0 ? 1.12 : 1.5)));
        auto evalUp77aAccept = [&](const ieco::TrialTimingResult& post_det, double post_ovf,
                                   double post_util) -> bool {
          const auto& post_m = post_det.metrics;
          const float post_raw_hold =
              std::isfinite(post_det.raw_hold_wns) ? post_det.raw_hold_wns : post_m.hold_wns;
          const bool up_broke_hold =
              (post_m.hold_wns < pre_77_hold_floor) ||
              (pre_77_m.hold_wns >= 0.0f && post_m.hold_wns < -1.0e-12f) ||
              (cfg.hold_margin_s > 0.0f && post_raw_hold < pre_77_target_hold_floor - 5.0e-12f);
          const bool up_broke_setup = (post_m.setup_wns < pre_77_m.setup_wns - 35e-12f);
          const bool up_broke_ovf = !std::isfinite(post_ovf) || (post_ovf > up_ovf_cap);
          const bool up_util_ok =
              analysis::withinUtilizationBudget(util_before_77a, post_util, drv_util_cap_77a);
          return !up_broke_hold && !up_broke_setup && !up_broke_ovf && up_util_ok;
        };

        std::vector<ieco::NetId> up_edited_nets;
        bool up_monolithic_failed = false;
        {
          GrRouteCheckpoint routes(session);
          abacus.init(session.design());
          ieco::EcoTransaction up_tx(session.design());
          abacus.beginTx();
          opt::RepairDesignOptions up_opts;
          up_opts.pre_placement = false;
          up_opts.slew_margin = eff_slew_margin_77;
          up_opts.cap_margin = eff_cap_margin_77;
          up_opts.max_fanout_override = 1e6f;
          up_opts.allow_buffering = false;  // Zero-buffer upsize-only headroom against post-route cap!
          up_opts.check_hold = true;
          up_opts.hold_floor_s =
              std::max(pre_77_target_hold_floor, std::min(pre_77_m.hold_wns, 0.0f)) +
              std::max(scale.d_fo4, 20e-12f);
          up_opts.max_passes = 3;
          up_opts.max_utilization = drv_util_cap_77a;
          up_opts.respect_dont_use = cfg.respect_dont_use;
          up_opts.respect_dont_touch = cfg.respect_dont_touch;
          up_opts.use_gr_routes = true;
          up_opts.edited_nets_out = &up_edited_nets;
          const auto rd_up = opt::runRepairDesign(session, parasitics, scale, &abacus, up_opts);
          // Verify speculative headroom upsizes on AUTHORITATIVE 3D GR RC (after dirty-net
          // re-route!) BEFORE committing so routing detours can never cause a WNS cliff!
          if (rd_up.resized_drivers > 0) {
            if (!legalizer::checkPlacement(session.design()).legal()) {
              legalizer::legalizeRepairPlacement(session.design());
            }
            session.design().reconnectSupplies();
            syncDirtyGr();
            session.timing().updateIncremental();
          }
          const auto post_up_det = session.timing().globalMetricsDetailed();
          const auto& post_up_m = post_up_det.metrics;
          const double ovf_after_77a = liveGrOverflow();
          if (rd_up.resized_drivers > 0 &&
              evalUp77aAccept(post_up_det, ovf_after_77a, computePostGrUtil())) {
            abacus.commitTx();
            up_tx.commit();
            any_drv_edit = true;
            rd_up_77a_committed = true;
          } else {
            if (rd_up.resized_drivers > 0) {
              const float post_up_raw_hold = std::isfinite(post_up_det.raw_hold_wns)
                                                 ? post_up_det.raw_hold_wns
                                                 : post_up_m.hold_wns;
              std::clog << "[iECO-POSTGR] ROLLBACK rd_up_77a: ovf " << ovf_before_77a << "->"
                        << ovf_after_77a << " wns " << (pre_77_m.setup_wns * 1e12f) << "->"
                        << (post_up_m.setup_wns * 1e12f) << "ps hold "
                        << (pre_77_raw_hold * 1e12f) << "->" << (post_up_raw_hold * 1e12f)
                        << "ps\n";
              routes.rollback("rd_up_77a", up_tx, abacus, parasitics);
              up_monolithic_failed = true;
            } else {
              abacus.rollbackTx();
              up_tx.rollback();
            }
          }
        }
        if (up_monolithic_failed && up_edited_nets.size() > 1u &&
            !postGrBudgetExceeded("7.7a_bisect")) {
          uint32_t bis_resized = 0;
          abacus.init(session.design());
          const auto [bis_ok, bis_skip] = bisectTransactionalNetWave(
              up_edited_nets,
              [&](const std::vector<ieco::NetId>& subset) -> bool {
                std::unordered_set<ieco::NetId> allow_set(subset.begin(), subset.end());
                std::vector<ieco::NetId> trial_touched(subset.begin(), subset.end());
                GrRouteCheckpoint sub_routes(session, /*incremental=*/true, subset);
                ieco::EcoTransaction sub_tx(session.design());
                abacus.beginTx();
                opt::RepairDesignOptions uo;
                uo.pre_placement = false;
                uo.slew_margin = eff_slew_margin_77;
                uo.cap_margin = eff_cap_margin_77;
                uo.max_fanout_override = 1e6f;
                uo.allow_buffering = false;
                uo.check_hold = true;
                uo.hold_floor_s =
                    std::max(pre_77_target_hold_floor, std::min(pre_77_m.hold_wns, 0.0f)) +
                    std::max(scale.d_fo4, 20e-12f);
                uo.max_passes = 2;
                uo.max_utilization = drv_util_cap_77a;
                uo.respect_dont_use = cfg.respect_dont_use;
                uo.respect_dont_touch = cfg.respect_dont_touch;
                uo.use_gr_routes = true;
                uo.allowed_nets = &allow_set;
                uo.gr_max_overflow_iters = 2;
                uo.gr_touched_nets_out = &trial_touched;
                const auto r_u = opt::runRepairDesign(session, parasitics, scale, &abacus, uo);
                if (r_u.resized_drivers == 0) {
                  abacus.rollbackTx();
                  sub_tx.rollback();
                  return true;
                }
                bool ran_fallback_leg = false;
                if (!legalizer::checkPlacement(session.design()).legal()) {
                  legalizer::legalizeRepairPlacement(session.design());
                  ran_fallback_leg = true;
                }
                const bool sub_legal = legalizer::checkPlacement(session.design()).legal();
                if (sub_legal) {
                  session.design().reconnectSupplies();
                  syncDirtyGrIncremental(/*max_ovf_iters=*/2u, &trial_touched);
                  session.timing().updateIncremental();
                }
                const auto sub_det = session.timing().globalMetricsDetailed();
                if (sub_legal && evalUp77aAccept(sub_det, liveGrOverflow(), computePostGrUtil())) {
                  abacus.commitTx();
                  sub_tx.commit();
                  if (ran_fallback_leg) abacus.init(session.design());
                  bis_resized += r_u.resized_drivers;
                  return true;
                }
                sub_routes.rollbackIncremental("rd_up_77a_bisect", sub_tx, abacus, parasitics,
                                               trial_touched);
                if (ran_fallback_leg) abacus.init(session.design());
                return false;
              },
              /*max_trials=*/24u, /*max_initial_chunk=*/32u, /*min_chunk=*/1u,
              remainingBisectWallS());
          if (bis_resized > 0) {
            extractAllGrParasitics(session, parasitics);
            any_drv_edit = true;
            rd_up_77a_committed = true;
            std::clog << "[iECO-POSTGR] rd_up_77a_bisect: committed_nets=" << bis_ok
                      << " skipped_nets=" << bis_skip << " resized=" << bis_resized << "\n";
          }
        }
      }
      // 7.7a2 Hold-safe zero-buffer ForwardSlew electrical-risk cleanup (runs BOTH on residual
      //       GR DRVs AND whenever 7.7a headroom upsize rolled back, repairing near-limit
      //       slew/cap >= 85%/84% nets with per-driver early-hold filtering so signoff DRVs
      //       are closed cleanly even when GR telemetry reports 0/0!):
      {
        const auto pre_fs77_det = session.timing().globalMetricsDetailed();
        const auto& pre_fs77 = pre_fs77_det.metrics;
        const float pre_fs77_raw_hold = std::isfinite(pre_fs77_det.raw_hold_wns)
                                            ? pre_fs77_det.raw_hold_wns
                                            : pre_fs77.hold_wns;
        if (pre_fs77.slew_violations > 0 || pre_fs77.cap_violations > 0 || !rd_up_77a_committed) {
          abacus.init(session.design());
          analysis::LocalConeEvaluator fs77_eval(session, parasitics, &abacus);
          opt::ForwardSlewOptions fs77_opts;
          fs77_opts.check_hold = true;
          fs77_opts.hold_margin_s =
              std::max(opt::detail::computeAreaRecoveryHoldFloor(pre_fs77_raw_hold,
                                                                 cfg.hold_margin_s),
                       std::min(pre_fs77.hold_wns, 0.0f)) -
              1.0e-12f;
          fs77_opts.slew_ratio_thresh = std::min(0.85f, 1.0f - eff_slew_margin_77);
          fs77_opts.cap_ratio_thresh = std::min(0.84f, 1.0f - eff_cap_margin_77);
          fs77_opts.max_passes = 2;
          const double fs77_util_cap =
              std::min(0.985, std::max(cfg.max_utilization, computePostGrUtil() + 0.01));
          fs77_opts.max_utilization = fs77_util_cap;
          fs77_opts.field_port = &field_port;
          auto fs77_guard = makeCongestionGuard(liveGrOverflow());
          fs77_guard.max_hold_wns_drop_ps = 2.0;
          fs77_guard.max_new_drv = 0;
          opt::ForwardSlewResult fs77_res;
          if (runGuardedGrWave("forward_slew_77", [&] {
                fs77_res = opt::runForwardSlewPass(fs77_eval, scale, candidates, fs77_opts);
              }, fs77_guard, /*check_qor=*/true, nullptr, nullptr, fs77_util_cap)) {
            if (fs77_res.driver_upsizes > 0 || fs77_res.load_downsizes > 0) {
              any_drv_edit = true;
              std::clog << "[iECO-POSTGR-DRV77A2] up=" << fs77_res.driver_upsizes
                        << " ld=" << fs77_res.load_downsizes
                        << " waves=" << fs77_res.waves_committed << '\n';
            }
          }
        }
      }
      const auto dm = session.timing().globalMetrics();
      if (dm.slew_violations > 0 || dm.cap_violations > 0) {
        const double ovf_before_77b = liveGrOverflow();
        const double util_before_77b = computePostGrUtil();
        const uint32_t pre_vios = dm.slew_violations + dm.cap_violations;
        const double drv_util_cap_77b =
            std::min(0.985, std::max(cfg.max_utilization, util_before_77b + 0.015));
        const auto rd77b_ovf_cfg = defaultRd77bOverflowGuardConfig();
        auto evalRd77bAccept = [&](bool legal, uint32_t base_vios,
                                   const ieco::TimingMetrics& post_m, double post_ovf,
                                   double post_util) -> bool {
          if (!legal) return false;
          if (!std::isfinite(post_m.setup_wns) || !std::isfinite(post_m.hold_wns) ||
              !std::isfinite(post_ovf)) {
            return false;
          }
          const uint32_t post_vios = post_m.slew_violations + post_m.cap_violations;
          const bool rd_wns_cliff = (post_m.setup_wns < dm.setup_wns - 150e-12f);
          // Unconditional catastrophic setup/hold/overflow bounds even on >=50% DRV wins.
          const bool rd_catastrophic_wns = (post_m.setup_wns < dm.setup_wns - 300e-12f);
          const bool rd_hold_cliff =
              session.timing().hasDualCorner() &&
              (post_m.hold_wns < std::min(pre_77_m.hold_wns, 0.0f) - 10e-12f);
          const auto rd_ovf_dec = evaluatePostGrDrvOverflowCliff(
              session.routing().isAttached(), ovf_before_77b, post_ovf, base_vios, post_vios,
              rd77b_ovf_cfg);
          const bool rd_helped_drv = (post_vios < base_vios);
          const bool rd_util_ok =
              analysis::withinUtilizationBudget(util_before_77b, post_util, drv_util_cap_77b);
          const bool reject_cliff =
              rd_catastrophic_wns || rd_hold_cliff || rd_ovf_dec.ovf_cliff ||
              (rd_wns_cliff && post_vios * 2u > base_vios);
          return rd_helped_drv && rd_util_ok && !reject_cliff;
        };

        std::vector<ieco::NetId> rd77b_edited_nets;
        bool rd77b_monolithic_failed = false;
        {
          GrRouteCheckpoint routes(session);
          abacus.init(session.design());
          ieco::EcoTransaction rd_tx(session.design());
          abacus.beginTx();
          opt::RepairDesignOptions rd_opts;
          rd_opts.pre_placement = false;
          rd_opts.slew_margin = cfg.slew_margin;
          rd_opts.cap_margin = cfg.cap_margin;
          rd_opts.max_fanout_override = 1e6f;  // slew & cap DRVs only in final pass
          rd_opts.max_utilization = std::max(util_before_77b + 0.001, drv_util_cap_77b - 0.002);
          rd_opts.respect_dont_use = cfg.respect_dont_use;
          rd_opts.respect_dont_touch = cfg.respect_dont_touch;
          rd_opts.use_gr_routes = true;
          rd_opts.edited_nets_out = &rd77b_edited_nets;
          const auto rd = opt::runRepairDesign(session, parasitics, scale, &abacus, rd_opts);
          const bool rd_mutated = (rd.inserted_buffers > 0 || rd.resized_drivers > 0);
          bool rd_legal = true;
          if (rd_mutated) {
            if (!legalizer::checkPlacement(session.design()).legal()) {
              legalizer::legalizeRepairPlacement(session.design());
            }
            rd_legal = legalizer::checkPlacement(session.design()).legal();
            if (rd_legal) {
              session.design().reconnectSupplies();
              syncDirtyGr();
              session.timing().updateIncremental();
            }
          }
          const auto post_rd_m = session.timing().globalMetrics();
          const uint32_t post_vios = post_rd_m.slew_violations + post_rd_m.cap_violations;
          const double ovf_after_77b = liveGrOverflow();
          if (rd_mutated &&
              evalRd77bAccept(rd_legal, pre_vios, post_rd_m, ovf_after_77b, computePostGrUtil())) {
            abacus.commitTx();
            rd_tx.commit();
            res.post_gr_drv_buffers += rd.inserted_buffers;
            late_drv_bufs = rd.inserted_buffers;
            any_drv_edit = true;
          } else {
            if (rd_mutated) {
              std::clog << "[iECO-POSTGR] ROLLBACK rd_77b: vios " << pre_vios << "->" << post_vios
                        << " ovf " << ovf_before_77b << "->" << ovf_after_77b << " wns "
                        << (dm.setup_wns * 1e12f) << "->" << (post_rd_m.setup_wns * 1e12f) << "ps\n";
              routes.rollback("rd_77b", rd_tx, abacus, parasitics);
              rd77b_monolithic_failed = true;
            } else {
              abacus.rollbackTx();
              rd_tx.rollback();
            }
          }
        }
        if (rd77b_monolithic_failed && rd77b_edited_nets.size() > 1u &&
            !postGrBudgetExceeded("7.7b_bisect")) {
          uint32_t bis_bufs = 0;
          abacus.init(session.design());
          const auto [bis_ok, bis_skip] = bisectTransactionalNetWave(
              rd77b_edited_nets,
              [&](const std::vector<ieco::NetId>& subset) -> bool {
                std::unordered_set<ieco::NetId> allow_set(subset.begin(), subset.end());
                std::vector<ieco::NetId> trial_touched(subset.begin(), subset.end());
                const auto sub_pre_m = session.timing().globalMetrics();
                const uint32_t sub_pre_vios = sub_pre_m.slew_violations + sub_pre_m.cap_violations;
                GrRouteCheckpoint sub_routes(session, /*incremental=*/true, subset);
                ieco::EcoTransaction sub_tx(session.design());
                abacus.beginTx();
                opt::RepairDesignOptions ro;
                ro.pre_placement = false;
                ro.slew_margin = cfg.slew_margin;
                ro.cap_margin = cfg.cap_margin;
                ro.max_fanout_override = 1e6f;
                ro.max_passes = 2;
                ro.max_utilization = std::max(computePostGrUtil() + 0.001, drv_util_cap_77b - 0.002);
                ro.respect_dont_use = cfg.respect_dont_use;
                ro.respect_dont_touch = cfg.respect_dont_touch;
                ro.use_gr_routes = true;
                ro.allowed_nets = &allow_set;
                ro.gr_max_overflow_iters = 2;
                ro.gr_touched_nets_out = &trial_touched;
                const auto r_b = opt::runRepairDesign(session, parasitics, scale, &abacus, ro);
                if (r_b.inserted_buffers == 0 && r_b.resized_drivers == 0) {
                  abacus.rollbackTx();
                  sub_tx.rollback();
                  return true;
                }
                bool ran_fallback_leg = false;
                if (!legalizer::checkPlacement(session.design()).legal()) {
                  legalizer::legalizeRepairPlacement(session.design());
                  ran_fallback_leg = true;
                }
                const bool sub_legal = legalizer::checkPlacement(session.design()).legal();
                if (sub_legal) {
                  session.design().reconnectSupplies();
                  syncDirtyGrIncremental(/*max_ovf_iters=*/2u, &trial_touched);
                  session.timing().updateIncremental();
                }
                const auto sub_post_m = session.timing().globalMetrics();
                if (evalRd77bAccept(sub_legal, sub_pre_vios, sub_post_m, liveGrOverflow(),
                                    computePostGrUtil())) {
                  abacus.commitTx();
                  sub_tx.commit();
                  if (ran_fallback_leg) abacus.init(session.design());
                  bis_bufs += r_b.inserted_buffers;
                  any_drv_edit = true;
                  return true;
                }
                sub_routes.rollbackIncremental("rd_77b_bisect", sub_tx, abacus, parasitics,
                                               trial_touched);
                if (ran_fallback_leg) abacus.init(session.design());
                return false;
              },
              /*max_trials=*/24u, /*max_initial_chunk=*/32u, /*min_chunk=*/1u,
              remainingBisectWallS());
          res.post_gr_drv_buffers += bis_bufs;
          late_drv_bufs += bis_bufs;
          if (bis_ok > 0) {
            extractAllGrParasitics(session, parasitics);
            std::clog << "[iECO-POSTGR] rd_77b_bisect: committed_nets=" << bis_ok
                      << " skipped_nets=" << bis_skip << " bufs=" << bis_bufs << "\n";
          }
        }
      }
      // 7.7c Wire-Fraction Structural Risk Buffering: on non-congested, non-saturated dies,
      //      proactively buffer top wire-dominated GR-clean nets (`f_w >= 0.50`) whose GR cap
      //      exceeds `raw_max_cap / (1 + f_w * (k_w - 1))`, strictly route-verified with culprit
      //      wave bisection fallback so post-route wire-cap surprises are neutralized without bloat!
      {
        const double ovf_before_77c = liveGrOverflow();
        const double util_before_77c = computePostGrUtil();
        const double risk_util_cap = std::min(cfg.max_utilization, 0.945);
        if (ovf_before_77c < 500.0 && util_before_77c < risk_util_cap - 0.005) {
          const auto pre_77c_det = session.timing().globalMetricsDetailed();
          const auto& pre_77c_m = pre_77c_det.metrics;
          const float pre_77c_raw_hold = std::isfinite(pre_77c_det.raw_hold_wns)
                                             ? pre_77c_det.raw_hold_wns
                                             : pre_77c_m.hold_wns;
          const float pre_77c_target_hold_floor =
              opt::detail::computeAreaRecoveryHoldFloor(pre_77c_raw_hold, cfg.hold_margin_s);
          const uint32_t pre_77c_drv = pre_77c_m.slew_violations + pre_77c_m.cap_violations;
          const float pre_77c_r2r =
              opt::detail::computeRawReg2RegSetupWns(session.design(), session.timing());
          const bool guard_77c_r2r =
              opt::detail::hasReg2RegSetupGuard(pre_77c_r2r, pre_77c_m.setup_wns);
          const float risk_k_wire = has_captbl_77 ? 1.40f : 1.75f;
          const float risk_hold_floor_s =
              std::max(pre_77c_target_hold_floor, std::min(pre_77c_m.hold_wns, 0.0f)) +
              std::max(scale.d_fo4, 20e-12f);
          auto evalRisk77cDecision = [&](bool legal, const ieco::TrialTimingResult& post_det,
                                         double post_ovf,
                                         double post_util) -> PostGrRisk77cGuardDecision {
            const auto& post_m = post_det.metrics;
            const float post_raw_hold =
                std::isfinite(post_det.raw_hold_wns) ? post_det.raw_hold_wns : post_m.hold_wns;
            PostGrRisk77cGuardMetrics gm;
            gm.legal = legal;
            gm.util_before = util_before_77c;
            gm.util_after = post_util;
            gm.util_cap = risk_util_cap;
            gm.ovf_before = ovf_before_77c;
            gm.ovf_after = post_ovf;
            gm.setup_wns_before_s = pre_77c_m.setup_wns;
            gm.setup_wns_after_s = post_m.setup_wns;
            gm.hold_wns_before_s = pre_77c_m.hold_wns;
            gm.hold_wns_after_s = post_m.hold_wns;
            gm.raw_hold_before_s = pre_77c_raw_hold;
            gm.raw_hold_after_s = post_raw_hold;
            gm.hold_margin_s = cfg.hold_margin_s;
            gm.drv_before = pre_77c_drv;
            gm.drv_after = post_m.slew_violations + post_m.cap_violations;
            gm.guard_r2r = guard_77c_r2r;
            gm.raw_r2r_before_s = pre_77c_r2r;
            if (guard_77c_r2r && legal) {
              gm.raw_r2r_after_s =
                  opt::detail::computeRawReg2RegSetupWns(session.design(), session.timing());
            }
            return evaluatePostGrRisk77cGuard(gm);
          };

          std::vector<ieco::NetId> risk_edited_nets;
          bool risk_monolithic_failed = false;
          {
            GrRouteCheckpoint routes(session);
            abacus.init(session.design());
            ieco::EcoTransaction risk_tx(session.design());
            abacus.beginTx();
            opt::RepairDesignOptions risk_opts;
            risk_opts.pre_placement = false;
            risk_opts.slew_margin = cfg.slew_margin;
            risk_opts.cap_margin = cfg.cap_margin;
            risk_opts.max_fanout_override = 1e6f;
            risk_opts.allow_buffering = true;
            risk_opts.check_hold = true;
            risk_opts.hold_floor_s = risk_hold_floor_s;
            risk_opts.enable_wire_fraction_risk = true;
            risk_opts.wire_risk_k = risk_k_wire;
            risk_opts.min_wire_fraction = 0.50f;
            risk_opts.max_passes = 1;
            risk_opts.max_nets_to_edit = 64u;
            risk_opts.max_buffers = 64u;
            risk_opts.max_utilization = risk_util_cap;
            risk_opts.respect_dont_use = cfg.respect_dont_use;
            risk_opts.respect_dont_touch = cfg.respect_dont_touch;
            risk_opts.use_gr_routes = true;
            risk_opts.edited_nets_out = &risk_edited_nets;
            const auto rd_risk = opt::runRepairDesign(session, parasitics, scale, &abacus, risk_opts);
            const bool risk_mut = (rd_risk.inserted_buffers > 0 || rd_risk.resized_drivers > 0);
            if (risk_mut) {
              if (!legalizer::checkPlacement(session.design()).legal()) {
                legalizer::legalizeRepairPlacement(session.design());
              }
              const bool legal = legalizer::checkPlacement(session.design()).legal();
              if (legal) {
                session.design().reconnectSupplies();
                syncDirtyGr();
                session.timing().updateIncremental();
              }
              const auto post_det = session.timing().globalMetricsDetailed();
              const double post_ovf = liveGrOverflow();
              const auto risk_dec =
                  evalRisk77cDecision(legal, post_det, post_ovf, computePostGrUtil());
              if (risk_dec.accept) {
                abacus.commitTx();
                risk_tx.commit();
                res.post_gr_drv_buffers += rd_risk.inserted_buffers;
                late_drv_bufs += rd_risk.inserted_buffers;
                any_drv_edit = true;
                std::clog << "[iECO-POSTGR-RISK77C] bufs=" << rd_risk.inserted_buffers
                          << " up=" << rd_risk.resized_drivers
                          << " nets=" << risk_edited_nets.size() << '\n';
              } else {
                const auto& pm = post_det.metrics;
                std::clog << "[iECO-POSTGR] ROLLBACK rd_risk_77c: ovf " << ovf_before_77c << "->"
                          << post_ovf << " wns " << (pre_77c_m.setup_wns * 1e12f) << "->"
                          << (pm.setup_wns * 1e12f) << "ps hold " << (pre_77c_m.hold_wns * 1e12f)
                          << "->" << (pm.hold_wns * 1e12f) << "ps drv " << pre_77c_drv << "->"
                          << (pm.slew_violations + pm.cap_violations)
                          << " flags(leg=" << !risk_dec.illegal
                          << ",util=" << !risk_dec.util_exceeded
                          << ",ovf=" << !risk_dec.ovf_exploded
                          << ",wns=" << !risk_dec.setup_regressed
                          << ",hold=" << !risk_dec.hold_regressed
                          << ",drv=" << !risk_dec.drv_regressed
                          << ",r2r=" << !risk_dec.r2r_regressed << ")\n";
                routes.rollback("rd_risk_77c", risk_tx, abacus, parasitics);
                risk_monolithic_failed = true;
              }
            } else {
              abacus.rollbackTx();
              risk_tx.rollback();
            }
          }
          if (risk_monolithic_failed && risk_edited_nets.size() > 1u &&
              !postGrBudgetExceeded("7.7c_risk_bisect")) {
            uint32_t bis_bufs = 0;
            uint32_t bis_up = 0;
            const auto bisect_budget =
                computePostGrRisk77cBisectBudget(session.design().aliveNetCount());
            abacus.init(session.design());
            const auto [bis_ok, bis_skip] = bisectTransactionalNetWave(
                risk_edited_nets,
                [&](const std::vector<ieco::NetId>& subset) -> bool {
                  if (bis_bufs >= 64u) return true;
                  std::unordered_set<ieco::NetId> allow_set(subset.begin(), subset.end());
                  std::vector<ieco::NetId> trial_touched(subset.begin(), subset.end());
                  GrRouteCheckpoint sub_routes(session, /*incremental=*/true, subset);
                  ieco::EcoTransaction sub_tx(session.design());
                  abacus.beginTx();
                  opt::RepairDesignOptions ro;
                  ro.pre_placement = false;
                  ro.slew_margin = cfg.slew_margin;
                  ro.cap_margin = cfg.cap_margin;
                  ro.max_fanout_override = 1e6f;
                  ro.allow_buffering = true;
                  ro.check_hold = true;
                  ro.hold_floor_s = risk_hold_floor_s;
                  ro.enable_wire_fraction_risk = true;
                  ro.wire_risk_k = risk_k_wire;
                  ro.min_wire_fraction = 0.50f;
                  ro.max_passes = 1;
                  ro.max_buffers = 64u - bis_bufs;
                  ro.max_utilization = risk_util_cap;
                  ro.respect_dont_use = cfg.respect_dont_use;
                  ro.respect_dont_touch = cfg.respect_dont_touch;
                  ro.use_gr_routes = true;
                  ro.allowed_nets = &allow_set;
                  ro.gr_max_overflow_iters = 2;
                  ro.gr_touched_nets_out = &trial_touched;
                  const auto r_sub = opt::runRepairDesign(session, parasitics, scale, &abacus, ro);
                  if (r_sub.inserted_buffers == 0 && r_sub.resized_drivers == 0) {
                    abacus.rollbackTx();
                    sub_tx.rollback();
                    return true;
                  }
                  bool ran_fallback_leg = false;
                  if (!legalizer::checkPlacement(session.design()).legal()) {
                    legalizer::legalizeRepairPlacement(session.design());
                    ran_fallback_leg = true;
                  }
                  const bool legal = legalizer::checkPlacement(session.design()).legal();
                  if (legal) {
                    session.design().reconnectSupplies();
                    syncDirtyGrIncremental(/*max_ovf_iters=*/2u, &trial_touched);
                    session.timing().updateIncremental();
                  }
                  const auto post_det = session.timing().globalMetricsDetailed();
                  if (evalRisk77cDecision(legal, post_det, liveGrOverflow(), computePostGrUtil())
                          .accept) {
                    abacus.commitTx();
                    sub_tx.commit();
                    if (ran_fallback_leg) abacus.init(session.design());
                    bis_bufs += r_sub.inserted_buffers;
                    bis_up += r_sub.resized_drivers;
                    any_drv_edit = true;
                    return true;
                  }
                  sub_routes.rollbackIncremental("rd_risk_77c_bisect", sub_tx, abacus, parasitics,
                                                 trial_touched);
                  if (ran_fallback_leg) abacus.init(session.design());
                  return false;
                },
                bisect_budget.max_trials, bisect_budget.max_initial_chunk, bisect_budget.min_chunk,
                remainingBisectWallS());
            res.post_gr_drv_buffers += bis_bufs;
            late_drv_bufs += bis_bufs;
            if (bis_ok > 0) {
              extractAllGrParasitics(session, parasitics);
              std::clog << "[iECO-POSTGR-RISK77C] bisect: committed_nets=" << bis_ok
                        << " skipped_nets=" << bis_skip << " bufs=" << bis_bufs
                        << " up=" << bis_up << '\n';
            }
          }
        }
      }
      // Unconditional post-7.7 hold re-repair whenever hold is still negative, Stage 7.6/7.7
      // eroded committed Stage-7.5 hold cushion by > 2 ps below min(post_75_raw_hold, hold_margin_s),
      // OR a clean die still sits below requested positive hold_margin_s after 7.6/7.7.
      const auto post_77_m_det = session.timing().globalMetricsDetailed();
      const auto& post_77_m = post_77_m_det.metrics;
      const float post_77_raw_hold = std::isfinite(post_77_m_det.raw_hold_wns)
                                         ? post_77_m_det.raw_hold_wns
                                         : post_77_m.hold_wns;
      const double cur_util_77 = computePostGrUtil();
      const double cur_ovf_77 = liveGrOverflow();
      const bool clean_for_margin_77 = (cur_util_77 < opt_limit && cur_ovf_77 < 500.0);
      const float eff_margin_77 =
          clean_for_margin_77
              ? ((cur_util_77 >= 0.945) ? std::min(cfg.hold_margin_s, 30e-12f)
                                        : cfg.hold_margin_s)
              : 0.0f;
      const bool need_post_77_margin_topup =
          clean_for_margin_77 && session.timing().hasDualCorner() && (eff_margin_77 > 0.0f) &&
          (post_77_raw_hold < eff_margin_77 - 5e-12f);
      if (cfg.enable_hold_repair && session.timing().hasDualCorner() &&
          (needsPost77HoldRecovery(post_77_m.hold_wns, post_77_raw_hold, post_75_raw_hold,
                                   cfg.hold_margin_s) ||
           need_post_77_margin_topup)) {
        abacus.init(session.design());
        opt::RepairHoldOptions rh2_opts;
        rh2_opts.hold_margin_s = eff_margin_77;
        rh2_opts.setup_margin_s = cfg.setup_margin_s;
        rh2_opts.max_passes = 2;
        rh2_opts.max_buffers_per_pass = 128;
        rh2_opts.max_utilization = std::min(cfg.max_utilization, 0.965);
        rh2_opts.positive_margin_max_utilization = opt_limit;
        rh2_opts.include_wider_hold_buffers = (cur_ovf_77 < 2000.0);
        rh2_opts.extra_site_radius_rows = 12;
        rh2_opts.respect_dont_use = cfg.respect_dont_use;
        rh2_opts.respect_dont_touch = cfg.respect_dont_touch;
        opt::RepairHoldResult rh2;
        GrWaveGuardConfig hr_gcfg = hold_pareto_gcfg;
        hr_gcfg.max_hold_wns_drop_ps = 2.0;
        hr_gcfg.max_new_drv = 8u;
        if (runGuardedGrWave("hold_recovery", [&] {
              rh2 = opt::runRepairHold(session, parasitics, scale, &abacus, rh2_opts);
            }, hr_gcfg, /*check_qor=*/true)) {
          res.hold_buffers_inserted += rh2.inserted_buffers;
        }
      }
      if (late_drv_bufs > 0 && session.timing().globalMetrics().setup_wns < 0.0f) {
        abacus.init(session.design());
        analysis::LocalConeEvaluator post_drv_eval(session, parasitics, &abacus);
        opt::RepairSetupOptions pd_opts;
        pd_opts.use_gr_routes = true;
        pd_opts.max_utilization = std::min(cfg.max_utilization, 0.985);
        pd_opts.allow_vg_rebuffer = false;
        pd_opts.allow_clone = false;
        if (cfg.post_gr_data_only) pd_opts.allow_endpoint_ff = false;
        pd_opts.allow_gate_move = false;
        pd_opts.allow_unbuffer = false;
        pd_opts.allow_logic_restructure = false;
        pd_opts.check_hold = true;
        pd_opts.enforce_local_hold_floor = true;
        const auto pd_det = session.timing().globalMetricsDetailed();
        const float pd_raw_hold = std::isfinite(pd_det.raw_hold_wns)
                                      ? pd_det.raw_hold_wns : pd_det.metrics.hold_wns;
        pd_opts.hold_margin_s = opt::detail::computeAchievedHoldFloor(pd_raw_hold, cfg.hold_margin_s);
        pd_opts.slack_margin_s = 0.25f * std::max(scale.d_fo4, 25e-12f);
        pd_opts.max_passes = 2;
        pd_opts.max_paths_per_pass = 32;
        pd_opts.max_commits = 256;
        pd_opts.prioritize_shared_resizes = true;
        pd_opts.field_port = &field_port;
        opt::RepairSetupResult pds;
        GrWaveGuardConfig pds_gcfg = makeCongestionGuard(liveGrOverflow());
        pds_gcfg.max_wns_drop_ps = 2.0;
        pds_gcfg.max_hold_wns_drop_ps = 2.0;
        pds_gcfg.max_new_drv = 4u;
        if (!runGuardedGrWave("post_drv_setup", [&] {
              pds = opt::runRepairSetup(
                  post_drv_eval, scale, candidates, dap.valid() ? &dap : nullptr, pd_opts);
            }, pds_gcfg, /*check_qor=*/true)) {
          pds = {};
        }
        res.post_gr_setup_commits += pds.upsized_cells + pds.pin_swaps + pds.endpoint_ff_swaps;
        if (pds.upsized_cells + pds.pin_swaps + pds.endpoint_ff_swaps > 0) {
          if (!legalizer::checkPlacement(session.design()).legal()) {
            legalizer::legalizeRepairPlacement(session.design());
          }
          session.design().reconnectSupplies();
          if (session.routing().isAttached() && session.routing().dirtyNetCount() > 0) {
            session.routing().updateDirtyNets(cfg.gr_max_overflow_iters);
            extractAllGrParasitics(session, parasitics);
          }
        }
      }
      // 7.7d Post-GR Clock-Gate / ICG Slew & Cap Cleanup on authoritative 3D GR RC.
      //      Guarded by a full GrRouteCheckpoint + EcoTransaction + route-verified
      //      `evaluatePostGrIcgSlewGuard` (legality, util, GR overflow, setup/r2r/hold WNS, DRV)
      //      so dense dies NEVER suffer overflow blowups or timing regressions!
      if (!cfg.post_gr_data_only && session.timing().isPropagatedClock()) {
        const auto pre_icg_m = session.timing().globalMetrics();
        const double pre_icg_util = computePostGrUtil();
        const double pre_icg_ovf = liveGrOverflow();
        const float pre_icg_r2r =
            opt::detail::computeRawReg2RegSetupWns(session.design(), session.timing());
        const double icg_util_cap =
            std::min(0.985, std::max(cfg.max_utilization, pre_icg_util + 0.005));
        GrRouteCheckpoint icg_routes(session);
        abacus.init(session.design());
        ieco::EcoTransaction icg_tx(session.design());
        abacus.beginTx();
        const auto icg_gr = clock::repairClockGateSlews(
            session, parasitics, scale, icg_util_cap, cfg.respect_dont_use);
        if (icg_gr.icgs_upsized > 0 || icg_gr.ck_drivers_upsized > 0) {
          if (!legalizer::checkPlacement(session.design()).legal()) {
            legalizer::legalizeRepairPlacement(session.design());
          }
          const bool icg_legal = legalizer::checkPlacement(session.design()).legal();
          if (icg_legal) {
            session.design().reconnectSupplies();
            syncDirtyGr();
            session.timing().updateIncremental();
          }
          const auto post_icg_m = session.timing().globalMetrics();
          const float post_icg_r2r =
              icg_legal ? opt::detail::computeRawReg2RegSetupWns(session.design(), session.timing())
                        : std::numeric_limits<float>::quiet_NaN();
          PostGrIcgSlewGuardMetrics gm_icg;
          gm_icg.legal = icg_legal;
          gm_icg.util_before = pre_icg_util;
          gm_icg.util_after = computePostGrUtil();
          gm_icg.util_cap = icg_util_cap;
          gm_icg.ovf_before = pre_icg_ovf;
          gm_icg.ovf_after = liveGrOverflow();
          gm_icg.setup_wns_before_ps = static_cast<double>(pre_icg_m.setup_wns) * 1e12;
          gm_icg.setup_wns_after_ps = static_cast<double>(post_icg_m.setup_wns) * 1e12;
          gm_icg.raw_r2r_before_ps = std::isfinite(pre_icg_r2r)
                                         ? (static_cast<double>(pre_icg_r2r) * 1e12)
                                         : std::numeric_limits<double>::infinity();
          gm_icg.raw_r2r_after_ps = std::isfinite(post_icg_r2r)
                                        ? (static_cast<double>(post_icg_r2r) * 1e12)
                                        : std::numeric_limits<double>::quiet_NaN();
          gm_icg.hold_wns_before_ps = static_cast<double>(pre_icg_m.hold_wns) * 1e12;
          gm_icg.hold_wns_after_ps = static_cast<double>(post_icg_m.hold_wns) * 1e12;
          gm_icg.drv_before = pre_icg_m.slew_violations + pre_icg_m.cap_violations;
          gm_icg.drv_after = post_icg_m.slew_violations + post_icg_m.cap_violations;
          const auto icg_dec = evaluatePostGrIcgSlewGuard(gm_icg);
          if (icg_dec.accept) {
            abacus.commitTx();
            icg_tx.commit();
            std::clog << "[iECO-POSTGR-ICG-SLEW] icgs=" << icg_gr.icgs_upsized
                      << " ck_drvs=" << icg_gr.ck_drivers_upsized
                      << " ovf=" << gm_icg.ovf_before << "->" << gm_icg.ovf_after << '\n';
          } else {
            std::clog << "[iECO-POSTGR-ICG-SLEW] ROLLBACK icgs=" << icg_gr.icgs_upsized
                      << " ck_drvs=" << icg_gr.ck_drivers_upsized
                      << " legal=" << (icg_legal ? 1 : 0)
                      << " ovf=" << gm_icg.ovf_before << "->" << gm_icg.ovf_after
                      << " wns=" << gm_icg.setup_wns_before_ps << "->" << gm_icg.setup_wns_after_ps
                      << "ps hold=" << gm_icg.hold_wns_before_ps << "->"
                      << gm_icg.hold_wns_after_ps << "ps drv=" << gm_icg.drv_before << "->"
                      << gm_icg.drv_after << " util=" << gm_icg.util_after << '\n';
            icg_routes.rollback("postgr_icg_slew", icg_tx, abacus, parasitics);
          }
        } else {
          abacus.rollbackTx();
          icg_tx.rollback();
        }
      }
    }

    if (stage_progress.cancelled()) return res;
    // 7.8 Pre-DR strictly LEF-pin-identical same-drive VT-only polish (0 displacement,
    //     0 routing perturbation): harvests any remaining setup/DRV/hold VT swaps after
    //     UsefulSkew + RepairHold + final DRV cleanup!
    if (cfg.enable_post_dr_zero_disp_eco && !postGrBudgetExceeded("7.8_predr_vt")) {
      const auto pre_78_det = session.timing().globalMetricsDetailed();
      const float pre_78_raw_hold = std::isfinite(pre_78_det.raw_hold_wns)
                                        ? pre_78_det.raw_hold_wns
                                        : pre_78_det.metrics.hold_wns;
      const float hold_floor_78 =
          opt::detail::computeAchievedHoldFloor(pre_78_raw_hold, cfg.hold_margin_s);
      analysis::LocalConeEvaluator vt_eval(session, parasitics, nullptr);
      const auto vt_setup = opt::runZeroDispSameFootprintPolish(
          vt_eval, candidates, hold_floor_78, 1024, post_gr_over_target_s,
          /*vt_only_pin_identical=*/true, /*enforce_local_hold_floor=*/true);
      const float vt_hold_target = std::max(0.0f, cfg.hold_margin_s);
      const uint32_t vt_hold = cfg.enable_hold_repair
          ? runZeroDispVtHoldPolish(session, vt_eval, candidates, vt_hold_target, scale.d_fo4, 256,
                                    cfg.setup_margin_s)
          : 0;
      res.zero_disp_swaps += vt_setup.swapped + vt_hold;
      if (vt_setup.swapped > 0 || vt_hold > 0) {
        std::clog << "[iECO-PREDR-VT] setup_drv=" << vt_setup.swapped
                  << " hold=" << vt_hold
                  << " wns=" << (vt_setup.setup_wns_before_s * 1e12f) << "->"
                  << (session.timing().globalMetrics().setup_wns * 1e12f) << "ps"
                  << " hold_wns=" << (vt_setup.hold_wns_before_s * 1e12f) << "->"
                  << (session.timing().globalMetrics().hold_wns * 1e12f) << "ps\n";
      }
    }
    // Test mode may enable an entirely different set of hold endpoints.
    // Share the live netlist and routing only. Keep the two SDC contexts
    // separate and commit the edits only after both views see the final GR.
    if (!cfg.test_sdc_file.empty()) {
      if (!session.routing().isAttached()) {
        throw std::runtime_error("test-mode hold repair needs an attached global router");
      }
      syncDirtyGr();
      auto test_cfg = cfg.opensta_config;
      test_cfg.sdc_path = cfg.test_sdc_file.string();
      test_cfg.min_sdc_path = cfg.test_min_sdc_file.string();
      test_cfg.propagate_all_clocks = session.timing().isPropagatedClock();
      ieco::TimingView test_sta(session.design(), session.eventBus());
      if (!test_sta.attachFromOpenSta(test_cfg)) {
        throw std::runtime_error("could not initialize test-mode STA");
      }
      if (cfg.max_fanout > 0.0f) test_sta.setDesignMaxFanout(cfg.max_fanout);
      analysis::ParasiticEstimator test_rc(session.design(), test_sta, &session.routing(),
                                            parasitics.options());
      auto refresh_test = [&] {
        test_rc.estimateAllGlobalRouteRc();
        if (test_cfg.propagate_all_clocks) test_sta.setPropagatedClock(true);
        test_sta.updateIncremental();
        return test_sta.globalMetricsDetailed();
      };
      const auto before = refresh_test();
      const auto expected = test_sta.measuredEndpointPins();
      if (!before.valid || !before.complete_requireds || !before.complete_drv ||
          expected.setup.empty() || expected.hold.empty()) {
        throw std::runtime_error("test-mode setup or hold checks are missing");
      }
      if (before.metrics.hold_wns < 0.0f) {
        const auto functional = session.timing().globalMetrics();
        const auto endpoints = session.timing().measuredEndpointPins();
        GrWaveGuardConfig guard;
        guard.max_hold_wns_drop_ps = 3.0;
        guard.max_wns_drop_ps = guard.max_wns_drop_with_tns_gain_ps = 5.0;
        guard.max_new_drv = guard.max_new_slew_with_wns_gain = 0;
        bool checks_passed = false;
        opt::RepairHoldResult secondary;
        const bool keep = runGuardedGrWave("test_hold", [&] {
          auto opts = testHoldOptions(cfg, opt_limit);
          // Allow one refresh per batch of violating scan inputs plus
          // follow-up passes when the available delay needs several cells.
          opts.max_passes = 4 + static_cast<uint32_t>(
              (2 * expected.hold.size() + opts.max_buffers_per_pass - 1) /
              opts.max_buffers_per_pass);
          secondary = opt::runRepairHold(session, test_rc, scale, &abacus, opts);
          syncDirtyGr();
          // The nested hold pass may already have drained the routing queue.
          extractAllGrParasitics(session, parasitics);
          const auto after = refresh_test();
          const auto observed = test_sta.measuredEndpointPins();
          const auto func_after = session.timing().globalMetricsDetailed();
          const auto func_pins = session.timing().measuredEndpointPins();
          const auto& m = after.metrics;
          checks_passed = after.valid && after.complete_requireds && after.complete_drv &&
                          func_after.valid && func_after.complete_requireds && func_after.complete_drv &&
                          expected.setup == observed.setup && expected.hold == observed.hold &&
                          endpoints.setup == func_pins.setup && endpoints.hold == func_pins.hold &&
                          m.hold_tns > before.metrics.hold_tns &&
                          m.hold_wns >= before.metrics.hold_wns &&
                          m.setup_wns >= before.metrics.setup_wns - 1e-12f &&
                          m.setup_tns >= before.metrics.setup_tns - 1e-12f &&
                          m.slew_violations <= before.metrics.slew_violations &&
                          m.cap_violations <= before.metrics.cap_violations &&
                          m.fanout_violations <= before.metrics.fanout_violations &&
                          func_after.metrics.fanout_violations <= functional.fanout_violations &&
                          func_after.metrics.hold_tns >= functional.hold_tns - 10e-12f;
        }, guard, true, nullptr, &checks_passed);
        if (keep) res.hold_buffers_inserted += secondary.inserted_buffers;
        const auto final_test = keep ? test_sta.globalMetrics() : refresh_test().metrics;
        std::clog << "[iECO-TEST-HOLD] committed=" << keep
                  << " buffers=" << (keep ? secondary.inserted_buffers : 0)
                  << " wns_ps=" << before.metrics.hold_wns * 1e12 << "->" << final_test.hold_wns * 1e12
                  << " tns_ns=" << before.metrics.hold_tns * 1e9 << "->" << final_test.hold_tns * 1e9
                  << " checks=" << expected.hold.size() << '\n';
      }
    }
    if (stage_progress.cancelled()) return res;
    if (extra_setup) {
      polishAdditionalSetup();
      if (stage_progress.cancelled()) return res;
    }
    // The final VT passes can invalidate routing even without cell displacement.
    // Capture timing and export the DEF only after draining those edits. Rebuild
    // the estimator cache even if a nested repair already consumed the queue.
    finalizeGr();
    const double wns_end_ps = curWnsPs();
    std::clog << "[iECO-POSTGR-TRACE] wns(ps): init=" << wns_init_ps
              << " rd=" << wns_rd_ps << " pre_ar=" << wns_pre_ar_ps
              << " prto=" << wns_pre_rto_ps << " co1=" << wns_co1_ps
              << " gr1=" << wns_gr1_ps << " co2=" << wns_co2_ps
              << " gr2=" << wns_gr2_ps << " ar2=" << wns_ar2_ps
              << " end=" << wns_end_ps << " uskew=" << res.useful_skew_ffs
              << " hold=" << res.hold_buffers_inserted << std::endl;
    std::clog << "[iECO-POSTGR-UTIL] initial=" << initial_util
              << " final=" << computePostGrUtil() << " limit=" << cfg.max_utilization << '\n';

    publishPostGr();
    if (!stage_progress.finish()) return res;
    if (shouldStopAfter(UnifiedStage::kPostGr, cfg)) {
      res.ok = true;
      res.stopped_early = true;
      telemetry.stopped_after = "post_gr";
      return res;
    }
  }

  // Stage 8: keep incremental routing through Post-GR, then start iRT from DEF (fresh),
  // resident native iRT GR (resident), or Pre-TA verified native iRT GR barrier (verified-native-gr).
  if (shouldRunStage(UnifiedStage::kDetailedRoute, cfg)) {
    const bool route = cfg.enable_detailed_route;
    const FlowStageProgress stage_progress{
        cfg, telemetry, route ? "detailed_route" : "detailed_route_handoff"};
    if (!stage_progress.start()) return res;
    // Native routing detaches timing. Record the corner used for these pre-DR metrics.
    telemetry.min_corner_active = session.timing().hasDualCorner();
    const auto t0 = std::chrono::steady_clock::now();
    field_port.attachRoutingView(nullptr);
    parasitics.setRoutingView(nullptr);
    if (session.routing().isAttached()) {
      res.final_gr_overflow = session.routing().totalOverflow();
    }
    session.design().reconnectSupplies();
    auto st = captureStageTelemetry(session, "detailed_route_handoff", 0.0);
    st.gr_overflow = res.final_gr_overflow;
    const bool resident = cfg.dr_mode == DetailedRouteMode::kResident;
    const bool verified_native_gr = cfg.dr_mode == DetailedRouteMode::kVerifiedNativeGr;
    if (route) {
      st.dr_mode = resident ? "resident"
                            : (verified_native_gr ? "verified_native_gr" : "fresh");
    }
    auto recordDrSummary = [&](bool available, uint64_t within_v, uint64_t among_v,
                               uint64_t total_v, uint64_t via_n, uint64_t patch_n, double wl_um) {
      if (!available) return;
      st.dr_summary_available = true;
      st.dr_within_net_violations = within_v;
      st.dr_among_net_violations = among_v;
      st.dr_total_violations = total_v;
      st.dr_via_count = via_n;
      st.dr_patch_count = patch_n;
      st.dr_wirelength_um = wl_um;
      res.dr_summary_available = true;
      res.dr_within_net_violations = within_v;
      res.dr_among_net_violations = among_v;
      res.dr_total_violations = total_v;
      res.dr_via_count = via_n;
      res.dr_patch_count = patch_n;
      res.dr_wirelength_um = wl_um;
      telemetry.dr_summary_available = true;
      telemetry.dr_total_violations = total_v;
      telemetry.dr_drc_clean = (total_v == 0);
      std::clog << "[iECO-DR] summary mode=" << st.dr_mode
                << " drc_total=" << total_v
                << " (within=" << within_v << ", among=" << among_v << ")"
                << " wl_um=" << wl_um
                << " vias=" << via_n
                << " patches=" << patch_n << std::endl;
      if (total_v > 0) {
        std::cerr << "[iECO-DR] WARNING: detailed routing finished with " << total_v
                  << " residual physical DRC violation(s) (within=" << within_v
                  << ", among=" << among_v << ")" << std::endl;
      }
    };
    std::string route_failure;
    try {
      if (cfg.resume_from == UnifiedStage::kDetailedRoute && !route) {
        throw std::invalid_argument(
            "detailed_route resume requires --enable-detailed-route");
      }
      if (route && cfg.rt_config_file.empty()) {
        throw std::invalid_argument("detailed routing requires --rt-config");
      }
      if (!route) {
        if (!cfg.checkpoint_dir.empty() &&
            !saveStageCheckpoint(session, cfg.checkpoint_dir, "final",
                                 cfg.min_corner_lib_paths, &st)) {
          throw std::runtime_error("failed to write checkpoint in " + cfg.checkpoint_dir.string());
        }
        if (session.routing().isAttached()) {
          res.handed_off_to_dr = session.routing().handoffToDetailedRouter(false);
        }
      } else if (verified_native_gr) {
        // Pre-TA Verified Native iRT GR Barrier:
        //   1) Detach fast ExactEgr (if attached) and attach resident native iRT GR.
        //   2) Extract authoritative CapTable3D RC directly on actual native iRT GR guides.
        //   3) Close any ExactEgr->native-iRT-GR timing/DRV/hold discrepancies with strictly
        //      zero-displacement same-footprint edits so native GR guides stay valid.
        //   4) Hand off directly into TA -> DR -> SO via finishDetailedRouteFromResidentGr.
        if (session.routing().isAttached() &&
            (!session.routing().isUsingNativeIrt() || session.routing().isUsingExactEgr())) {
          session.routing().detach();
        }
        if (!session.routing().isAttached()) {
          ieco::RoutingConfig native_rcfg =
              buildRoutingConfig(cfg, session.timing().isPropagatedClock(), parasitics);
          native_rcfg.use_exact_egr = false;
          native_rcfg.rt_overrides.erase("-gr_engine");
          session.design().reconnectSupplies();
          if (!session.routing().attachFromGlobalRoute(native_rcfg) ||
              !session.routing().isUsingNativeIrt() || session.routing().isUsingExactEgr()) {
            throw std::runtime_error(
                "--dr-mode verified-native-gr failed to attach resident native iRT global route");
          }
        }
        extractAllGrParasitics(session, parasitics);
        const auto pre_b_det = session.timing().globalMetricsDetailed();
        const auto& pre_b = pre_b_det.metrics;
        const float pre_b_raw_hold =
            std::isfinite(pre_b_det.raw_hold_wns) ? pre_b_det.raw_hold_wns : pre_b.hold_wns;
        const float hold_floor_b =
            opt::detail::computeAchievedHoldFloor(pre_b_raw_hold, cfg.hold_margin_s);
        const uint32_t pre_b_drv = pre_b.slew_violations + pre_b.cap_violations;
        uint32_t barrier_swaps = 0;
        if (session.design().isAttached() && session.timing().isAttached()) {
          opt::CellCandidates barrier_cands;
          barrier_cands.build(session.design(), session.timing(), cfg.respect_dont_use);
          analysis::LocalConeEvaluator barrier_eval(session, parasitics, nullptr);
          if (pre_b_drv > 0) {
            opt::ForwardSlewOptions fs_b;
            fs_b.zero_displacement_only = true;
            fs_b.check_hold = true;
            fs_b.hold_margin_s = hold_floor_b - 1.0e-12f;
            fs_b.max_passes = 2;
            const auto fs_res = opt::runForwardSlewPass(barrier_eval, scale, barrier_cands, fs_b);
            barrier_swaps += fs_res.driver_upsizes + fs_res.load_downsizes;
          }
          const float over_target_b =
              (scale.clk_period > 0.0f)
                  ? std::clamp(0.14f * scale.clk_period, 100e-12f, 260e-12f)
                  : 150e-12f;
          const auto vt_b = opt::runZeroDispSameFootprintPolish(
              barrier_eval, barrier_cands, hold_floor_b, 1024, over_target_b,
              /*vt_only_pin_identical=*/true, /*enforce_local_hold_floor=*/true);
          barrier_swaps += vt_b.swapped;
          const uint32_t hold_b = cfg.enable_hold_repair
              ? runZeroDispVtHoldPolish(session, barrier_eval, barrier_cands,
                                        std::clamp(cfg.hold_margin_s, 0.0f, 50e-12f),
                                        scale.d_fo4, 256, cfg.setup_margin_s)
              : 0;
          barrier_swaps += hold_b;
          res.zero_disp_swaps += barrier_swaps;
          if (session.routing().dirtyNetCount() > 0) {
            session.routing().updateDirtyNets(cfg.gr_max_overflow_iters);
            extractAllGrParasitics(session, parasitics);
          } else if (barrier_swaps > 0) {
            session.timing().updateIncremental();
          }
        }
        const auto post_b = session.timing().globalMetrics();
        const uint32_t post_b_drv = post_b.slew_violations + post_b.cap_violations;
        res.final_gr_overflow = session.routing().totalOverflow();
        std::clog << "[iECO-NATIVE-GR-BARRIER] native_ovf=" << res.final_gr_overflow
                  << " swaps=" << barrier_swaps
                  << " drv=" << pre_b_drv << "->" << post_b_drv
                  << " wns_ps=" << pre_b.setup_wns * 1e12f << "->" << post_b.setup_wns * 1e12f
                  << " hold_ps=" << pre_b.hold_wns * 1e12f << "->" << post_b.hold_wns * 1e12f
                  << std::endl;
        st = captureStageTelemetry(session, "detailed_route_handoff", 0.0);
        st.gr_overflow = res.final_gr_overflow;
        st.dr_mode = "verified_native_gr";
        if (!cfg.checkpoint_dir.empty() &&
            !saveStageCheckpoint(session, cfg.checkpoint_dir, "pre_dr",
                                 cfg.min_corner_lib_paths, &st)) {
          throw std::runtime_error("failed to write checkpoint in " + cfg.checkpoint_dir.string());
        }
        if (stage_progress.cancelled()) return res;
        parasitics.setRoutingView(nullptr);
        std::clog << "[iECO-DR] mode=verified_native_gr" << std::endl;
        session.timing().detach();
        const bool ok = session.routing().handoffToDetailedRouter(true);
        const auto dr_sum = session.routing().lastDetailedRouteSummary();
        session.design().detach();
        if (!ok) throw std::runtime_error("verified-native-gr iRT handoff failed");
        recordDrSummary(dr_sum.measured, dr_sum.within_net_violations, dr_sum.among_net_violations,
                        dr_sum.total_violations, dr_sum.total_vias, dr_sum.total_patches,
                        dr_sum.total_wirelength_um);
        res.handed_off_to_dr = true;
        if (!cfg.checkpoint_dir.empty() &&
            !saveStageCheckpoint(session, cfg.checkpoint_dir, "final", cfg.min_corner_lib_paths, &st)) {
          throw std::runtime_error("failed to save routed design in " + cfg.checkpoint_dir.string());
        }
        if (cfg.fail_on_dr_drc && st.dr_summary_available && st.dr_total_violations > 0) {
          throw std::runtime_error("detailed routing finished with " +
                                   std::to_string(st.dr_total_violations) +
                                   " residual physical DRC violation(s) (--fail-on-dr-drc)");
        }
        st.stage = "detailed_route";
      } else {
        if (!cfg.checkpoint_dir.empty() &&
            !saveStageCheckpoint(session, cfg.checkpoint_dir, "pre_dr",
                                 cfg.min_corner_lib_paths, &st)) {
          throw std::runtime_error("failed to write checkpoint in " + cfg.checkpoint_dir.string());
        }
        if (stage_progress.cancelled()) return res;
        if (resident) {
          if (!session.routing().isUsingNativeIrt() || session.routing().isUsingExactEgr()) {
            throw std::runtime_error("--dr-mode resident requires an active native iRT global route");
          }
          std::clog << "[iECO-DR] mode=resident" << std::endl;
          session.timing().detach();
          const bool ok = session.routing().handoffToDetailedRouter(true);
          const auto dr_sum = session.routing().lastDetailedRouteSummary();
          session.design().detach();
          if (!ok) throw std::runtime_error("resident iRT handoff failed");
          recordDrSummary(dr_sum.measured, dr_sum.within_net_violations, dr_sum.among_net_violations,
                          dr_sum.total_violations, dr_sum.total_vias, dr_sum.total_patches,
                          dr_sum.total_wirelength_um);
        } else {
          const auto dr_res = runFreshDetailedRoute(session, cfg, st.checkpoint_def);
          recordDrSummary(dr_res.has_dr_summary, dr_res.within_net_violations,
                          dr_res.among_net_violations, dr_res.total_violations,
                          dr_res.total_vias, dr_res.total_patches, dr_res.total_wirelength_um);
        }
        res.handed_off_to_dr = true;
        if (!cfg.checkpoint_dir.empty() &&
            !saveStageCheckpoint(session, cfg.checkpoint_dir, "final", cfg.min_corner_lib_paths, &st)) {
          throw std::runtime_error("failed to save routed design in " + cfg.checkpoint_dir.string());
        }
        if (cfg.fail_on_dr_drc && st.dr_summary_available && st.dr_total_violations > 0) {
          throw std::runtime_error("detailed routing finished with " +
                                   std::to_string(st.dr_total_violations) +
                                   " residual physical DRC violation(s) (--fail-on-dr-drc)");
        }
        st.stage = "detailed_route";
      }
    } catch (const std::exception& ex) {
      parasitics.setRoutingView(nullptr);
      route_failure = ex.what();
      if (route_failure.empty()) route_failure = "detailed_route_failed";
      std::cerr << "[iECO-DR] " << ex.what() << std::endl;
      st.stage = "detailed_route_failed";
    }
    st.wall_ms = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();
    if (st.dr_summary_available) {
      std::clog << "[iECO-STAGE] " << st.stage << " wall=" << (st.wall_ms * 1e-3)
                << "s mode=" << st.dr_mode << " dr_drc=" << st.dr_total_violations
                << " (within=" << st.dr_within_net_violations
                << ", among=" << st.dr_among_net_violations << ")"
                << " dr_wl_um=" << st.dr_wirelength_um
                << " dr_vias=" << st.dr_via_count << std::endl;
    }
    telemetry.metrics_stage = "pre_dr";
    telemetry.stages.push_back(std::move(st));
    if (!stage_progress.finish(route_failure)) return res;
  }

  res.ok = true;
  return res;
}

UnifiedFlowTelemetry runFullUnifiedFlow(ieco::EcoSession& session,
                                        const UnifiedFlowConfig& cfg) {
  emitOpenStaNoticeOnce();
  const auto t_start = std::chrono::steady_clock::now();
  UnifiedFlowTelemetry telemetry;
  telemetry.design_name = cfg.design_name;
  telemetry.rc_provenance = "not_initialized";
  telemetry.sta_backend = cfg.timing_backend == ieco::TimingBackendKind::kOpenSta
                              ? "opensta" : "ista_inc";
  std::optional<analysis::ParasiticEstimator> estimator;
  auto finish = [&](bool ok, bool completed, const std::string& reason = {}) {
    telemetry.ok = ok && !telemetry.cancelled;
    telemetry.completed = telemetry.ok && completed;
    if (!telemetry.ok && telemetry.failure_reason.empty()) telemetry.failure_reason = reason;
    if (estimator) telemetry.rc_provenance = estimator->rcProvenance().summary();
    if (session.timing().isAttached()) {
      telemetry.min_corner_active = session.timing().hasDualCorner();
    }
    if (!telemetry.stages.empty()) {
      const auto& last = telemetry.stages.back();
      if (telemetry.terminal_stage.empty()) telemetry.terminal_stage = last.stage;
      telemetry.legal = last.legal;
      telemetry.legal_violations = last.legal_violations;
      if (telemetry.metrics_stage.empty()) {
        telemetry.metrics_stage = last.dr_mode.empty() ? last.stage : "pre_dr";
      }
    } else if (telemetry.terminal_stage.empty()) {
      telemetry.terminal_stage = "init";
    }
    if (cfg.enable_detailed_route && telemetry.terminal_stage != "detailed_route" &&
        telemetry.stopped_after.empty() && telemetry.ok) {
      telemetry.ok = false;
      telemetry.completed = false;
      telemetry.failure_reason = "detailed_route_not_executed";
    }
    telemetry.total_wall_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_start).count();
    if (!cfg.telemetry_json_path.empty()) telemetry.writeJsonFile(cfg.telemetry_json_path);
    return telemetry;
  };

  const FlowStageProgress init{cfg, telemetry, "init"};
  if (init.cancelled()) return finish(false, false);
  // Apply PDK dont_use patterns and max_fanout constraint before any optimization.
  if (session.design().isAttached() && !cfg.dont_use_patterns.empty()) {
    applyDontUsePatterns(session.design(), cfg.dont_use_patterns);
  }
  if (session.timing().isAttached() && cfg.max_fanout > 0.0f) {
    session.timing().setDesignMaxFanout(cfg.max_fanout);
  }

  if (session.timing().isAttached()) {
    auto& timing = session.timing();
    if (!cfg.min_corner_lib_paths.empty() &&
        (timing.activeBackend() == ieco::TimingBackendKind::kIstaInc || !timing.hasDualCorner()) &&
        (!timing.loadMinCornerLiberty(cfg.min_corner_lib_paths) || !timing.hasDualCorner())) {
      return finish(false, false, "min_corner_liberty_load_failed");
    }
    if (cfg.clock_policy == ClockPolicy::kPropagated) {
      timing.setPropagatedClock(true);
    } else if (cfg.clock_policy == ClockPolicy::kIdeal || cfg.clock_policy == ClockPolicy::kNone) {
      timing.setPropagatedClock(false);
    } else if (static_cast<uint8_t>(cfg.resume_from) >= static_cast<uint8_t>(UnifiedStage::kPostCts)) {
      timing.setPropagatedClock(true);
    }
  }

  try {
    estimator.emplace(session.design(), session.timing(), nullptr, buildParasiticEstimatorOptions(cfg));
  } catch (const std::exception& ex) {
    if (!cfg.strict_captbl || std::string_view(ex.what()).find("strict_captbl:") != 0) throw;
    telemetry.rc_provenance = "captbl_load_failed";
    return finish(false, false, ex.what());
  }
  auto& parasitics = *estimator;
  if (!cfg.min_spef_file.empty() &&
      (cfg.spef_file.empty() || !session.timing().hasDualCorner())) {
    throw std::invalid_argument("Hold SPEF requires a setup SPEF and two timing corners");
  }
  analysis::TechDesignScale scale;
  analysis::PhysicalFieldPort field_port;
  if (session.design().isAttached() && session.timing().isAttached()) {
    if (!cfg.spef_file.empty()) {
      const uint32_t spef_nets = parasitics.loadSpefFile(
          cfg.spef_file, /*coupling_cap_scale=*/1.0,
          /*include_clocks=*/session.timing().isPropagatedClock(), cfg.min_spef_file);
      if (!cfg.min_spef_file.empty() && spef_nets == 0) {
        throw std::runtime_error("failed to load setup/hold SPEF pair " + cfg.spef_file.string() +
                                 " and " + cfg.min_spef_file.string());
      }
      std::clog << "[iECO-SPEF] loaded " << spef_nets << " nets from "
                << cfg.spef_file.string() << std::endl;
      // Report model coverage separately from the SPEF annotation count.
      uint32_t estimated = 0, estimated_clocks = 0, estimated_icg = 0;
      for (uint32_t nid = 0; nid < session.design().numNetSlots(); ++nid) {
        if (nid % 4096 == 0 && init.cancelled()) return finish(false, false);
        if (session.design().isNetAlive(nid) && !parasitics.isSpefNet(nid)) {
          if (session.timing().isPropagatedClock() || !session.design().isClockNet(nid)) {
            if (parasitics.estimateNetPlacementRc(nid, /*apply_spef_scale=*/false)) {
              ++estimated;
              if (session.design().isClockNet(nid) || session.timing().isClockNet(nid))
                ++estimated_clocks;
              for (auto pin : session.design().netPins(nid)) {
                auto& design = session.design();
                if (!design.isPinAlive(pin) || design.pinIsIoPort(pin) ||
                    design.pinDir(pin) != ieco::PinDir::kOutput) continue;
                const auto inst = design.pinInst(pin);
                if (inst != ieco::kInvalidId && design.isInstAlive(inst) &&
                    session.timing().isMasterClockGating(design.instMaster(inst))) {
                  ++estimated_icg;
                  break;
                }
              }
            }
          }
        }
      }
      std::clog << "[iECO-SPEF] placement_fallback=" << estimated
                << " clocks=" << estimated_clocks << " icg_outputs=" << estimated_icg << '\n';
      if (spef_nets > 0) {
        parasitics.setSource(analysis::ParasiticsSrc::kSpef);
      }
      if (session.timing().isPropagatedClock()) {
        session.timing().setPropagatedClock(true);
      }
    } else {
      parasitics.estimateAllPlacementRc(/*include_clocks=*/session.timing().isPropagatedClock());
    }
    session.timing().updateIncremental();
    scale = analysis::TechDesignScale::calibrate(session.design(), session.timing());
  }

  // Phase A: PlaceOpt Unified
  const auto po = runPlaceOptUnified(session, parasitics, scale, field_port, cfg, telemetry);
  if (!po.ok || po.stopped_early) return finish(po.ok, false, "place_opt_unified_failed");

  // Phase B: CCOPT Unified
  const auto cc = runCcoptUnified(session, parasitics, scale, field_port, cfg, telemetry);
  if (!cc.ok || cc.stopped_early) return finish(cc.ok, false, "ccopt_unified_failed");

  // Phase C: RouteOpt Unified. A handoff completes a flow with DR disabled.
  const auto ro = runRouteOptUnified(session, parasitics, scale, field_port, cfg, telemetry);
  if (ro.ok && !ro.stopped_early && cfg.enable_detailed_route &&
      (!ro.handed_off_to_dr || telemetry.terminal_stage != "detailed_route")) {
    telemetry.terminal_stage = "detailed_route_failed";
    return finish(false, false, "detailed_route_not_executed");
  }
  return finish(ro.ok, !ro.stopped_early, "route_opt_unified_failed");
}

}  // namespace ecc_placeopt::flows
