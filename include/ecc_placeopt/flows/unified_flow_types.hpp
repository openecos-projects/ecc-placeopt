// SPDX-License-Identifier: MIT
// Unified single-process flow configuration (PlaceOptConfig v2), stage
// checkpoint helpers (--stop-after / --resume-from), GPU cache release hook,
// and structured JSON telemetry.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/opt/repair/setup_search.hpp"
#include "ecc_placeopt/opt/repair/vg_probe_policy.hpp"
#include "ieco/eco_session.hpp"

namespace ecc_placeopt::flows {

enum class UnifiedStage : uint8_t {
  kNone = 0,
  kPreplace,
  kCoarsePlace,
  kMidplace,
  kLegalize,
  kCts,
  kPostCts,
  kGlobalRoute,
  kPostGr,
  kDetailedRoute,
};

std::string unifiedStageName(UnifiedStage stage);
UnifiedStage parseUnifiedStage(const std::string& name);

enum class ClockPolicy : uint8_t {
  kAuto = 0,
  kIdeal,
  kPropagated,
  kNone,
};

std::string clockPolicyName(ClockPolicy policy);
ClockPolicy parseClockPolicy(const std::string& raw);

enum class DetailedRouteMode { kFresh, kResident, kVerifiedNativeGr };

struct UnifiedFlowConfig {
  std::string design_name;
  // Lifecycle / Checkpoint control (PlaceOptConfig v2)
  UnifiedStage resume_from = UnifiedStage::kNone;
  UnifiedStage stop_after = UnifiedStage::kNone;
  std::filesystem::path checkpoint_dir;
  std::filesystem::path telemetry_json_path;

  // External stage hooks / configs
  std::filesystem::path cts_config_file;
  std::filesystem::path cts_work_dir;
  std::filesystem::path rt_config_file;
  std::filesystem::path spef_file;
  std::filesystem::path min_spef_file;  // Optional Hold RC for dual-corner timing
  std::map<std::string, std::string> rt_overrides;
  std::vector<std::string> min_corner_lib_paths;
  std::vector<std::string> dont_use_patterns;
  ieco::TimingBackendKind timing_backend = ieco::TimingBackendKind::kIstaInc;
  ieco::OpenStaAttachConfig opensta_config;

  // Technology RC & routing layer settings (loaded from sizer_ecc.json / CLI)
  int32_t min_route_layer = 0;
  int32_t max_route_layer = -1;
  float max_fanout = 0.0f;  // > 0 => enforce design max fanout (e.g., 32)
  std::vector<ieco::LayerRcEntry> setup_layer_rc;
  std::vector<ieco::LayerRcEntry> hold_layer_rc;
  std::filesystem::path captbl_file;        // Optional .captbl for 3D congestion-aware RC
  std::filesystem::path early_captbl_file;  // Optional min/hold-corner .captbl
  bool early_captbl_resistance_only = false;
  double late_temperature_c = 25.0;
  double early_temperature_c = -40.0;
  double setup_place_res_ohm_per_m = 0.0;
  double setup_place_cap_f_per_m = 0.0;
  double hold_place_res_ohm_per_m = 0.0;
  double hold_place_cap_f_per_m = 0.0;

  // Stage toggles
  bool enable_preplace_remove_buffers = true;
  bool enable_preplace_lowstack_resyn = false;
  std::string preplace_lowstack_scope = "top30";
  bool preplace_lowstack_min_delay = false;
  bool enable_preplace_drv = false;
  bool enable_coarse_fine_split = true;
  bool enable_midplace_abc_resyn = true;
  bool enable_midplace_lowstack_resyn = false;
  bool trace_phase2 = false;  // Record the physical checkpoints of the explicit engine path.
  std::string midplace_lowstack_scope = "top30";
  bool midplace_lowstack_min_delay = false;
  bool enable_midplace_hfn = true;
  bool enable_two_tier_hfn = false;
  bool deferred_midplace_opt = true;   // Lightweight HFN-only Midplace before cold Fine GP; defer full RD/VT/ConeOpt/tree-rebuf to S5B1 W1
  bool enable_midplace_gobi = true;
  bool enable_midplace_resyn_v2 = false;
  bool enable_midplace_resyn_v2_shadow = false;
  bool enable_midplace_resyn_v2_compact = false;
  bool enable_midplace_resyn_v2_dual_lib = false;
  bool enable_midplace_resyn_v2_wire_load = false;
  bool enable_midplace_resyn_v2_b2b = false;
  bool enable_post_place_cone_opt = true;
  bool coneopt_slack_loss_cones = false;
  bool coneopt_independent_topology_waves = false;
  bool coneopt_per_group_band = false;
  bool coneopt_flow_ranking = false;
  bool enable_post_place_resyn = false;
  bool enable_post_place_resyn_a1 = false;
  bool enable_post_place_resyn_a2 = false;
  bool enable_post_place_area_recovery = true;
  bool enable_cts = true;
  // Post-CTS optimization is merged into Stage 6+7 (3D GR RC unified closure:
  // CTS -> legalize -> Global Route -> Setup/AR/UsefulSkew/Hold/DRV/VT on 3D GR RC),
  // matching PR #600 (-use_gr_rc 1) and avoiding redundant 2D-Steiner Post-CTS & hold bloat.
  bool enable_post_cts_opt = false;
  bool post_cts_coneopt_load_isolation = false;
  bool post_cts_coneopt_inverter_pair = false;
  double post_cts_coneopt_max_area_growth = 0.0;
  bool post_cts_coneopt_only = false;  // Isolated ConeOpt on a legal post-CTS checkpoint.
  bool enable_useful_skew = true;  // Preserve Post-GR default on propagated clocks.
  bool enable_pre_cts_useful_skew = true;  // Pre-CTS bidirectional skew planning fed into iCTS target latencies
  // <= 0.0 derives feasible pull/push bounds directly from the register timing graph & clock period.
  double pre_cts_uskew_max_pull_ps = 0.0;
  double pre_cts_uskew_max_push_ps = 0.0;
  bool enable_hold_repair = true;
  bool enable_global_route = true;
  bool enable_post_gr_zero_disp_polish = true;
  bool enable_post_gr_opt = true;
  bool post_gr_vt_sweep = false;
  bool post_gr_early_tree = false;
  bool post_gr_branch_split = true;
  bool post_gr_logic_isolation = true;
  bool post_gr_tns_polish = false;
  uint32_t post_gr_vg_probes = 20;
  opt::SetupSearch post_gr_setup_search;
  opt::VgProbePolicy post_gr_vg_policy = opt::VgProbePolicy::kLegacy;
  bool post_gr_data_only = false;
  // Optional additional late setup timing context for a bounded Post-GR pass.
  std::filesystem::path post_gr_setup_sdc_file;
  std::vector<std::string> post_gr_setup_lib_paths;
  double post_gr_setup_temp_c = std::numeric_limits<double>::quiet_NaN();
  bool post_gr_setup_use_hold_rc = false;
  bool post_gr_setup_only = false;
  // Select once from measurements on the same routed design. Ties keep the extra view.
  bool post_gr_setup_worst_tns = false;
  uint32_t post_gr_setup_passes = 2;
  bool post_gr_setup_repair_test_hold = false;
  // Optional extra propagated test-mode hold pass at the end of Post-GR.
  std::filesystem::path test_sdc_file;
  std::filesystem::path test_min_sdc_file;
  // Fraction of the incoming free area reserved for DRV repair, never extra area.
  double post_gr_drv_reserve_share = 0.0;
  bool enable_post_gr_area_recovery = true;
  bool prehold_coneopt_unlock_hold = false;
  bool gr_setup_use_lef_rc = false;
  bool enable_post_dr_zero_disp_eco = true;
  bool enable_detailed_route = false;  // Invokes native iRT when rt_config_file is set
  bool fail_on_dr_drc = false;         // Fail Stage 8 when iRT reports residual physical DRC violations
  bool require_cts_config = false;     // Reject missing --cts-config instead of silently skipping iCTS
  DetailedRouteMode dr_mode = DetailedRouteMode::kFresh;
  bool use_exact_egr = true;           // Fast 3D incremental ExactEgr for Post-GR (override via --gr-router)
  bool enable_early_exact_egr = true;  // Use fast 3D ExactEgr RC in Phase 1.2–5 (Midplace/S5B1/Pre-CTS/Post-CTS)

  // Electrical / Timing / Utilization guardrails
  float slew_margin = 0.0f;
  float cap_margin = 0.0f;
  float hold_margin_s = 0.0f;
  float setup_margin_s = 0.0f;
  double max_utilization = 0.96;
  uint32_t gr_max_overflow_iters = 10;
  // Wall-clock guards for Stage 7 post_gr (seconds; <= 0 disables).
  double post_gr_bisect_wall_s = 120.0;
  double post_gr_max_wall_s = 900.0;
  bool prefer_cuda_buffering = true;
  bool respect_dont_use = true;
  bool respect_dont_touch = true;

  /// Optional external GPU cache flush callback (bound by ecc_placeopt_core to
  /// c10::cuda::CUDACachingAllocator::emptyCache() after DP before VG/GOBI).
  std::function<void()> release_gpu_cache_fn;

  ClockPolicy clock_policy = ClockPolicy::kAuto;
  bool strict_captbl = false;
  bool explicit_post_cts_opt = false;
  std::filesystem::path clock_tree_out_dir;
  std::filesystem::path geometry_snapshot_dir;
  std::function<void(const std::string& stage, const std::string& event_kind,
                     const std::string& detail)> progress_fn;
  std::function<bool()> cancel_requested_fn;
};

struct StageTelemetry {
  std::string stage;
  double wall_ms = 0.0;
  float setup_wns_ps = 0.0f;
  float setup_tns_ps = 0.0f;
  float hold_wns_ps = 0.0f;
  float hold_tns_ps = 0.0f;
  uint32_t drv_slew = 0;
  uint32_t drv_cap = 0;
  uint32_t drv_fanout = 0;
  bool legal = true;
  uint32_t legal_violations = 0;
  uint32_t alive_insts = 0;
  double area_um2 = 0.0;
  int64_t wirelength_dbu = 0;
  double gr_overflow = 0.0;
  std::string checkpoint_def;
  std::string checkpoint_verilog;
  std::string dr_mode;  // Only populated when native detailed routing was requested.
  bool dr_summary_available = false;
  uint64_t dr_within_net_violations = 0;
  uint64_t dr_among_net_violations = 0;
  uint64_t dr_total_violations = 0;
  uint64_t dr_via_count = 0;
  uint64_t dr_patch_count = 0;
  double dr_wirelength_um = 0.0;
};

struct UnifiedFlowTelemetry {
  std::string design_name;
  bool ok = true;
  bool completed = false;
  std::string failure_reason;
  std::string stopped_after;
  double total_wall_ms = 0.0;
  bool dr_summary_available = false;
  bool dr_drc_clean = false;
  uint64_t dr_total_violations = 0;
  std::vector<StageTelemetry> stages;
  std::string terminal_stage;
  bool executed_gp = false;
  bool invoked_icts = false;
  bool legal = true;
  uint32_t legal_violations = 0;
  std::string sta_backend;
  std::string rc_provenance;
  std::string metrics_stage;
  bool min_corner_active = false;
  bool cancelled = false;
  bool clock_tree_exported = false;
  std::string clock_tree_out_dir;

  std::string toJsonString(int indent = 2) const;
  bool writeJsonFile(const std::filesystem::path& path) const;
};

/// Emit the optional OpenSTA (GPLv3) runtime notice at most once per process.
void emitOpenStaNoticeOnce();

/// Poll only between operations, so cancellation cannot interrupt an ECO transaction.
struct FlowStageProgress {
  const UnifiedFlowConfig& cfg;
  UnifiedFlowTelemetry& telemetry;
  std::string stage;

  bool start() const;
  bool cancelled() const;
  bool finish(const std::string& failure = {}) const;
};

/// Collect current design + timing + placement legality + routing metrics into
/// a StageTelemetry record.
StageTelemetry captureStageTelemetry(const ieco::EcoSession& session,
                                     const std::string& stage_name, double wall_ms);

/// Apply wildcard (`*`, `?`) dont_use patterns to DesignView masters.
uint32_t applyDontUsePatterns(ieco::DesignView& design,
                              const std::vector<std::string>& patterns);

analysis::ParasiticEstimatorOptions buildParasiticEstimatorOptions(const UnifiedFlowConfig& cfg);

/// Resolve design-independent CapTable settings for native STA and StarTdp.
void applySizerCapTableConfig(const nlohmann::json& json, UnifiedFlowConfig& cfg);

/// Populate setup/hold calibrated layer RC, hold_margin, and dont_use from sizer_ecc.json.
bool loadSizerRcConfigJson(const std::filesystem::path& sizer_json_path,
                           const ieco::DesignView& design,
                           UnifiedFlowConfig& cfg);

/// Flush edits and persist the stage without detaching the live iECO views.
bool saveStageCheckpoint(ieco::EcoSession& session, const std::filesystem::path& dir,
                         const std::string& stage_name,
                         const std::vector<std::string>& min_corner_lib_paths,
                         StageTelemetry* out_telemetry = nullptr);

/// Propagate authoritative SDC clock-net classification from TimingView into DesignView
/// (and on flush, into iDB) so pre-CTS ExactEgr and placement utilities agree on clock vs
/// signal nets without misclassifying unbuffered primary clocks or SDC-clocked ICG outputs
/// as giant signal nets. Leaves non-SDC nets untouched. Returns count of newly marked nets.
uint32_t syncClockNetFlagsFromTiming(ieco::DesignView& design,
                                     const ieco::TimingView& timing);

/// Refresh parasitics using attached 3D GR routes (incrementally updating dirty nets)
/// when RoutingView is active, otherwise fall back to 2D placement Steiner RC.
void syncStageParasitics(ieco::EcoSession& session,
                         analysis::ParasiticEstimator& parasitics,
                         uint32_t max_ovf_iters = 2,
                         bool include_clocks = false);

/// RAII scope attaching fast 3D incremental ExactEgr for pre-GR stages (Phase 1.2 Lens
/// Resyn, Phase 2 Midplace, Phase 3 S5B1, Phase 4 Legalize/Pre-CTS, Phase 5 Post-CTS),
/// extracting 3D GR RC into ParasiticEstimator, and cleanly detaching on scope exit.
/// Automatically no-ops when ExactEgr is disabled, authoritative SPEF is loaded,
/// RoutingView is already attached, or fewer than 3 routing layers exist.
class EarlyExactEgrScope {
 public:
  EarlyExactEgrScope(ieco::EcoSession& session,
                     analysis::ParasiticEstimator& parasitics,
                     const UnifiedFlowConfig& cfg,
                     bool route_clock_nets,
                     const char* stage_tag);
  ~EarlyExactEgrScope();
  EarlyExactEgrScope(const EarlyExactEgrScope&) = delete;
  EarlyExactEgrScope& operator=(const EarlyExactEgrScope&) = delete;

  bool active() const { return owned_ && session_.routing().isAttached(); }
  void sync(uint32_t max_ovf_iters = 2, bool include_clocks = false) const;

 private:
  ieco::EcoSession& session_;
  analysis::ParasiticEstimator& parasitics_;
  bool owned_ = false;
  bool route_clock_nets_ = false;
};

/// RAII scope providing fast congestion-aware placement RC via FastEGR L/Z-shape
/// topology + CapTable3D utilization grid for all Placement stages (Phase 1.2 Lens,
/// Midplace, S5B1 HFN/ConeOpt, Legalize) with zero 3D ExactEgr overhead.
class EarlyFastEgrScope {
 public:
  EarlyFastEgrScope(ieco::EcoSession& session,
                    analysis::ParasiticEstimator& parasitics,
                    const UnifiedFlowConfig& cfg,
                    bool route_clock_nets,
                    const char* stage_tag);
  ~EarlyFastEgrScope() = default;
  EarlyFastEgrScope(const EarlyFastEgrScope&) = delete;
  EarlyFastEgrScope& operator=(const EarlyFastEgrScope&) = delete;

  bool active() const { return summary_.active; }
  double totalOverflow() const { return summary_.total_overflow_tracks; }
  int64_t routedNets() const { return static_cast<int64_t>(summary_.routed_nets); }
  double maxGcellOverflow() const { return summary_.max_gcell_overflow; }
  void sync(uint32_t max_ovf_iters = 2, bool include_clocks = false);

 private:
  ieco::EcoSession& session_;
  analysis::ParasiticEstimator& parasitics_;
  int num_threads_ = 1;
  int min_route_layer_ = -1;
  int max_route_layer_ = -1;
  bool route_clock_nets_ = false;
  analysis::FastEgrPlacementSummary summary_{};
};

}  // namespace ecc_placeopt::flows
