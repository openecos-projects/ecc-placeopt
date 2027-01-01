// SPDX-License-Identifier: MIT
// Native 4-state ParasiticEstimator (kNone, kPlacement, kGlobalRouting, kSpef)
// replacing OpenROAD est::EstimateParasitics:
//   - FLUTE / Prim-Dijkstra Steiner RC builder with macro/blockage detour
//   - LEF default layer RC fallback (lef_layer_rc port)
//   - Per-net SPEF RC scale calibration (OpenROAD patch 6db89e837d port)
//   - clearParasitics() clearing spef_nets_ (OpenROAD patch 3a47d12d2b port)
//   - EventBus-subscribed IncrementalParasiticsGuard
#pragma once

#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ecc_placeopt/parasitics/captbl_3d_model.hpp"
#include "ieco/design_view.hpp"
#include "ieco/event_bus.hpp"
#include "ieco/routing_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::analysis {

namespace trial_gr_detail {

struct TrialGrPinSig {
  ieco::PinId pin = ieco::kInvalidId;
  int32_t x_dbu = 0;
  int32_t y_dbu = 0;
  uint64_t layer_mask = 0;       // Full bitmask of pin routing layers [0..63]
  uint64_t high_layer_hash = 0;  // Commutative hash for any layer index >= 64
  bool operator==(const TrialGrPinSig&) const = default;
};

struct TrialGrNetCacheEntry {
  uint64_t demand_checksum = 0;
  uint64_t util_grid_epoch = 0;
  uint64_t routing_session_epoch = 0;
  uint32_t grid_nx = 0;
  uint32_t grid_ny = 0;
  ieco::PinId driver_pin = ieco::kInvalidId;
  std::vector<TrialGrPinSig> pins;
  ieco::RouteTree3D route_tree;
  bool has_cached_rc = false;
  ieco::NetRcTree cached_late_rc;
  bool has_cached_early_rc = false;
  ieco::NetRcTree cached_early_rc;
};

struct SameGCellGridBounds {
  ieco::BoxDbu die;
  uint32_t nx = 0;
  uint32_t ny = 0;
  bool valid() const { return die.valid() && nx > 0 && ny > 0; }
};

/// Conservative mathematical proof that moving `old_c -> new_c` stays strictly inside the
/// same ExactEgr GCell `[lo, hi)` centered at `av_c = (lo + hi) / 2`, without needing
/// direct access to `ExactEgr`'s private edge array. Returns false near GCell boundaries so
/// callers fall back cleanly to `routing_->trialRouteNet(net)` with zero parity error.
inline bool coordWithinSafeGCellBox(int32_t old_c, int32_t new_c, int32_t av_c,
                                    int32_t die_lo, int32_t die_hi, uint32_t n) {
  if (new_c == old_c) return true;
  if (n == 0 || die_hi <= die_lo) return false;
  if (old_c < die_lo || old_c > die_hi || new_c < die_lo || new_c > die_hi ||
      av_c < die_lo || av_c > die_hi) {
    return false;
  }
  const int64_t dist_old = std::abs(static_cast<int64_t>(old_c) - av_c);
  const int64_t dist_new = std::abs(static_cast<int64_t>(new_c) - av_c);
  const int64_t span = static_cast<int64_t>(die_hi) - die_lo;
  const int64_t step_lo = span / static_cast<int64_t>(n + 1);
  const int64_t step_hi = span / static_cast<int64_t>(std::max<uint32_t>(1, n > 1 ? n - 1 : 1));
  const bool interior = (static_cast<int64_t>(av_c) - die_lo >= 2 * step_hi) &&
                        (static_cast<int64_t>(die_hi) - av_c >= 2 * step_hi);
  const int64_t safe_half = (interior ? (step_lo / 2) : (step_lo / 4)) - 1;
  return safe_half > 0 && dist_old < safe_half && dist_new < safe_half;
}

/// Patch a cached ExactEgr 3D RouteTree3D in-place when moved pins stay inside their exact
/// same `(gx, gy)` GCell (`(old_x, old_y) -> (new_x, new_y)`). Because ExactEgr's 3D trunk
/// depends only on GCell coordinates, patching the terminal pin-access stub(s) produces a
/// bit-exact 3D RouteTree3D without re-running `routing_->trialRouteNet(net)`.
/// Returns false on any degenerate/ambiguous overlap or near-boundary move so callers safely
/// fall back to full trial GR.
inline bool patchSameGCellRouteTree(
    const ieco::RouteTree3D& base_tree,
    std::span<const std::pair<ieco::PointDbu, ieco::PointDbu>> moved_old_to_new,
    ieco::RouteTree3D& out_tree,
    const SameGCellGridBounds* bounds = nullptr) {
  out_tree = base_tree;
  if (moved_old_to_new.empty()) return true;
  auto& segs = out_tree.segments;
  if (bounds != nullptr) {
    if (!bounds->valid()) return false;
    // Require a genuine 3D GCell-anchored route (at least one via segment), never a
    // single-layer 2D local-star fallback whose endpoints are pins rather than GCell centers.
    bool has_via = false;
    for (const auto& s : segs) {
      if (s.layer1 != s.layer2) {
        has_via = true;
        break;
      }
    }
    if (!has_via) return false;
  }
  for (const auto& [old_pt, new_pt] : moved_old_to_new) {
    if (old_pt.x == new_pt.x && old_pt.y == new_pt.y) continue;
    // Reject if old_pt also coincides with any via segment endpoint (ambiguous anchor).
    std::vector<size_t> touching;
    for (size_t i = 0; i < segs.size(); ++i) {
      const auto& s = segs[i];
      const bool m1 = (s.x1 == old_pt.x && s.y1 == old_pt.y);
      const bool m2 = (s.x2 == old_pt.x && s.y2 == old_pt.y);
      if (!m1 && !m2) continue;
      if (s.layer1 != s.layer2) return false;
      touching.push_back(i);
    }
    if (touching.size() != 1u) return false;
    const size_t s1_idx = touching[0];
    auto& s1 = segs[s1_idx];
    const bool old_is_1 = (s1.x1 == old_pt.x && s1.y1 == old_pt.y);
    const int32_t ox = old_is_1 ? s1.x2 : s1.x1;
    const int32_t oy = old_is_1 ? s1.y2 : s1.y1;
    const int32_t lay = s1.layer1;
    if (oy == old_pt.y && ox != old_pt.x) {
      if (new_pt.y == old_pt.y) {
        // Pure horizontal same-row shift (most common Abacus resize/nudge case!).
        if (bounds && !coordWithinSafeGCellBox(old_pt.x, new_pt.x, ox, bounds->die.xl,
                                               bounds->die.xh, bounds->nx)) {
          return false;
        }
        if (old_is_1) s1.x1 = new_pt.x; else s1.x2 = new_pt.x;
        continue;
      }
      // Y also shifted: patch clean 2-segment L-corner `(px, py) -> (ox, py) -> (ox, ay)`.
      std::vector<size_t> corner_segs;
      for (size_t i = 0; i < segs.size(); ++i) {
        if (i == s1_idx) continue;
        const auto& s = segs[i];
        if ((s.x1 == ox && s.y1 == oy && s.layer1 == lay) ||
            (s.x2 == ox && s.y2 == oy && s.layer2 == lay)) {
          corner_segs.push_back(i);
        }
      }
      if (corner_segs.size() == 1u) {
        auto& s2 = segs[corner_segs[0]];
        if (s2.layer1 == lay && s2.layer2 == lay && s2.x1 == ox && s2.x2 == ox) {
          const int32_t av_y = (s2.y1 == oy) ? s2.y2 : s2.y1;
          if (bounds &&
              (!coordWithinSafeGCellBox(old_pt.x, new_pt.x, ox, bounds->die.xl, bounds->die.xh,
                                        bounds->nx) ||
               !coordWithinSafeGCellBox(old_pt.y, new_pt.y, av_y, bounds->die.yl, bounds->die.yh,
                                        bounds->ny))) {
            return false;
          }
          if (old_is_1) {
            s1.x1 = new_pt.x; s1.y1 = new_pt.y; s1.y2 = new_pt.y;
          } else {
            s1.x2 = new_pt.x; s1.y2 = new_pt.y; s1.y1 = new_pt.y;
          }
          if (s2.y1 == oy) s2.y1 = new_pt.y; else s2.y2 = new_pt.y;
          continue;
        }
      }
      return false;
    }
    if (ox == old_pt.x && oy != old_pt.y) {
      if (bounds &&
          (!coordWithinSafeGCellBox(old_pt.x, new_pt.x, ox, bounds->die.xl, bounds->die.xh,
                                    bounds->nx) ||
           !coordWithinSafeGCellBox(old_pt.y, new_pt.y, oy, bounds->die.yl, bounds->die.yh,
                                    bounds->ny))) {
        return false;
      }
      if (new_pt.x == old_pt.x) {
        if (old_is_1) s1.y1 = new_pt.y; else s1.y2 = new_pt.y;
        continue;
      }
      if (old_is_1) s1.y1 = new_pt.y; else s1.y2 = new_pt.y;
      segs.push_back({new_pt.x, new_pt.y, lay, ox, new_pt.y, lay});
      continue;
    }
    return false;
  }
  return true;
}

}  // namespace trial_gr_detail

enum class ParasiticsSrc : uint8_t {
  kNone = 0,
  kPlacement,
  kGlobalRouting,
  kSpef,
};

struct NetRcScaleFactor {
  double r_scale = 1.0;
  double c_scale = 1.0;
  bool valid = false;
};

struct ParasiticEstimatorOptions {
  float pd_alpha = 0.3f;
  int flute_accuracy = 3;
  bool blockage_aware_detour = true;
  double min_spef_scale = 0.2;
  double max_spef_scale = 5.0;
  // Optional overrides; if empty, auto-discovered from runtime share/thirdparty.
  std::string flute_post_lut;
  std::string flute_powv_lut;
  // Optional explicit per-layer RC override (SI Ohm/m, F/m, via Ohm).
  // Zero entries are automatically filled from DesignView's LEF layer RC.
  std::vector<ieco::LayerRcEntry> layer_rc_override;
  // Optional dedicated min/hold corner per-layer RC override (e.g., MIN_m40/Cbest).
  std::vector<ieco::LayerRcEntry> early_layer_rc_override;
  // When true, 3D GR setup extraction falls back to Tech LEF metal R/C (preserving
  // via resistances from layer_rc_override, Pre-GR placement RC, and hold early RC)
  // to avoid double-counting GR wirelength pessimism on top of heavy Cworst overrides.
  bool gr_setup_use_lef_rc = false;
  // Optional `.captbl` files for flow-wide 3D congestion-aware parasitic RC modeling.
  // When non-empty and successfully loaded, overrides LEF capacitance extraction with
  // 3D GCell-utilization-coupled CapTable electrostatics; falls back cleanly to LEF when empty.
  std::filesystem::path captbl_file;
  std::filesystem::path early_captbl_file;
  // When true, `early_captbl_file` supplies ONLY temperature-corrected drawn-width metal
  // resistance + via resistance for the early/hold corner, leaving early wire capacitance
  // untouched from the existing hold RC table (drawn-width temperature-corrected R
  // without Cbest capacitance overestimation).
  bool early_captbl_resistance_only = false;
  double late_temperature_c = 25.0;
  double early_temperature_c = -40.0;
  // When true and extracting raw Tech LEF 3D GR parasitics (no explicit layer_rc_override
  // and !gr_setup_use_lef_rc), scale late-corner wire capacitance by track-occupancy-coupled
  // lateral coupling physics while keeping early/hold wire capacitance un-inflated.
  bool enable_occupancy_coupling_cap = true;
  // Optional scalar placement RC override (if > 0, overrides derived signal RC).
  double signal_res_ohm_per_m = 0.0;
  double signal_cap_f_per_m = 0.0;
  double early_signal_res_ohm_per_m = 0.0;
  double early_signal_cap_f_per_m = 0.0;
  // Set both clock values to override the placement RC of clock nets.
  double clock_res_ohm_per_m = 0.0;
  double clock_cap_f_per_m = 0.0;
  // Nets with alive pin count strictly greater than this threshold (and not SPEF-sourced)
  // use an O(P) depth-2 bounded star/lumped RC network instead of deep Steiner/GR chains
  // (0 = disabled). Nets at or below the threshold take the untouched original path.
  uint32_t max_detailed_rc_fanout = 4096;
  bool strict_captbl = false;
  // holdCornerSetupOptions preserves placement values separately from routed
  // layer_rc_override, including inherited scalars and partial thermal overlays.
  std::vector<ieco::LayerRcEntry> hold_setup_placement_rc;
};

struct RcProvenance {
  std::string late_source = "tech_lef_or_default";
  std::string early_source = "same_as_late";
  bool late_captbl_requested = false;
  bool late_captbl_loaded = false;
  bool early_captbl_requested = false;
  bool early_captbl_loaded = false;
  bool fell_back_to_tech_lef = false;
  std::string summary() const;
};

/// Pure geometry/track-occupancy lateral coupling capacitance multiplier for raw Tech LEF 3D GR
/// late-corner extraction: returns `1.0` on empty routing grids and rises smoothly
/// with global track occupancy, local GCell overflow, and per-layer isolated-cap deficit
/// (`avg_stack_c / layer_c` clamped to `[1.0, 1.35]`), bounded at `[1.0, 1.65]`.
double computeOccupancyCouplingCapMultiplier(double chip_track_occ, double local_ovf,
                                             double layer_iso_cap_ratio = 1.0);

struct SavedNetRc {
  ieco::NetId net = ieco::kInvalidId;
  bool had_rc = false;
  ieco::NetRcTree tree;
  bool has_early_rc = false;
  ieco::NetRcTree early_tree;
  bool was_spef_net = false;
  bool had_spef_scale = false;
  NetRcScaleFactor saved_spef_scale;
  NetRcScaleFactor saved_early_spef_scale;
};

struct FastEgrPlacementSummary {
  bool active = false;
  uint32_t routed_nets = 0;
  double total_overflow_tracks = 0.0;
  double max_gcell_overflow = 0.0;
  double elapsed_ms = 0.0;
};

class ParasiticEstimator {
 public:
  ParasiticEstimator(ieco::DesignView& design, ieco::TimingView& timing,
                     ieco::RoutingView* routing = nullptr,
                     ParasiticEstimatorOptions opts = {});

  ParasiticsSrc source() const { return src_; }
  void setSource(ParasiticsSrc src);
  const RcProvenance& rcProvenance() const { return rc_provenance_; }
  void setRoutingView(ieco::RoutingView* routing) {
    if (routing_ != routing) {
      trial_gr_cache_.clear();
      ++routing_session_epoch_;
    }
    routing_ = routing;
    if (routing_) {
      routing_->setSkipTimingRcExtract(true);
    }
  }

  /// Recompute derived H/V layer RC and fixed-macro obstacle list from DesignView.
  void refreshTechnologyAndObstacles();

  /// Give the incremental router the same resolved per-corner tables used
  /// for full extraction, before placement-only scalar overrides.
  void configureRoutingRc(ieco::RoutingConfig& config) const;

  /// Build a 2.5D/3D Steiner RouteTree3D for a single net (FLUTE / PD + blockage detour).
  ieco::RouteTree3D buildSteinerRoute(ieco::NetId net) const;

  /// Estimate placement Steiner RC for a single net and inject into TimingView.
  /// Respects per-net SPEF scale calibration when present.
  bool estimateNetPlacementRc(ieco::NetId net, bool apply_spef_scale = true);

  /// Estimate placement Steiner RC for all alive signal (and optionally clock) nets.
  uint32_t estimateAllPlacementRc(bool include_clocks = false, bool preserve_backend_only = false);

  /// Estimate congestion-aware placement RC directly from FastEGR L/Z-shape topology
  /// and live H/V bin utilization (zero 3D ExactEgr overhead).
  bool estimateAllFastEgrRc(bool include_clocks = false,
                            int num_threads = 1,
                            int min_route_layer = -1,
                            int max_route_layer = -1,
                            FastEgrPlacementSummary* out_summary = nullptr);

  /// Extract 3D GR parasitics from attached RoutingView for a single net or all nets.
  bool estimateNetGlobalRouteRc(ieco::NetId net);
  /// Refresh 3D GR parasitics in TimingView and estimator caches for a batch of nets
  /// (typically caller dirty nets unioned with RoutingView::lastTouchedNets()).
  /// Skips unpropagated clock nets unless `include_clocks` is true, marks updated nets
  /// dirty in TimingView, and re-propagates clocks if any clock net was refreshed.
  uint32_t refreshGlobalRouteNetsRc(std::span<const ieco::NetId> nets,
                                    bool include_clocks = false,
                                    bool* refreshed_clock_out = nullptr);
  /// Extract 3D trial-routed parasitics on the live congestion grid without mutating grid demand.
  /// Uses RoutingView::trialRouteNet() when ExactEgr is attached; falls back to placement RC.
  bool estimateNetTrialGlobalRouteRc(ieco::NetId net);
  uint32_t estimateAllGlobalRouteRc();

  /// Import an external SPEF NetRcTree for `net`, calibrating per-net (r_scale, c_scale)
  /// against its placement Steiner baseline (OpenROAD 6db89e837d port).
  void importSpefNetRc(ieco::NetId net, const ieco::NetRcTree& spef_rc,
                       const ieco::NetRcTree* early_rc = nullptr);

  /// Parse a `.spef` or `.spef.gz` file directly via `gr_parasitics::prepareSpefTree`
  /// and import every matched net's exact RC tree into TimingView + per-net scale cache.
  /// A separate early file may use a different order and tree topology.
  /// Returns the number of distinct annotated nets across the two files.
  uint32_t loadSpefFile(const std::filesystem::path& spef_path,
                        double coupling_cap_scale = 1.0,
                        bool include_clocks = true,
                        const std::filesystem::path& min_spef_path = {});

  /// Query whether `net` is currently backed by imported SPEF and its scale factor.
  bool isSpefNet(ieco::NetId net) const;
  NetRcScaleFactor spefScaleForNet(
      ieco::NetId net, ieco::CornerMode corner = ieco::CornerMode::kLate) const;
  size_t spefNetCount() const { return spef_nets_.size(); }

  /// Clear all parasitics in TimingView, reset source to kNone, AND clear
  /// `spef_nets_` & `spef_scales_` (OpenROAD 3a47d12d2b bugfix port!).
  void clearParasitics();

  /// Refresh a single net using the currently active ParasiticsSrc.
  bool refreshNet(ieco::NetId net, bool force_reestimate_spef = false);

  /// True when TimingView owns parasitics that snapshotNetRc cannot reconstruct.
  bool hasBackendOnlyRc(ieco::NetId net) const;

  /// Snapshot & restore exact net RC trees (used by LocalConeEvaluator rollbacks).
  SavedNetRc snapshotNetRc(ieco::NetId net) const;
  void restoreNetRc(const SavedNetRc& saved);

  /// Explicitly erase both TimingView parasitics and estimator RC caches for a net
  /// (used when rolling back newly created trial nets so stale cache entries never linger).
  void eraseNetRc(ieco::NetId net);
  /// Purge all TimingView parasitics and estimator RC/SPEF caches for every net ID >=
  /// `high_water_net_id` (used before rolling back a full-chip speculative transaction so
  /// reclaimed tail NetIds never inherit stale late/early RC).
  void eraseNetsFrom(ieco::NetId high_water_net_id);

  /// Incrementally adjust a preserved 3D GR/SPEF NetRcTree for pin displacement during
  /// Post-GR trials: adds physical wire stubs on moved pins when HPWL grows/stays flat, or
  /// scales wire R/C down smoothly when HPWL genuinely shrinks, avoiding 2D-vs-3D RC cliffs.
  bool applyIncrementalDisplacementRc(
      ieco::NetId net, const SavedNetRc& base_snap, int64_t orig_hpwl_dbu, int64_t cur_hpwl_dbu,
      std::span<const std::pair<ieco::PinId, int64_t>> moved_pin_disps_dbu);

  /// Derived effective horizontal/vertical signal wire RC (SI Ohm/m, F/m).
  double effectiveSignalResOhmPerM() const { return eff_sig_r_per_m_; }
  double effectiveSignalCapFPerM() const { return eff_sig_c_per_m_; }
  double effectiveEarlySignalResOhmPerM() const;
  double effectiveEarlySignalCapFPerM() const;

  const ParasiticEstimatorOptions& options() const { return opts_; }
  /// Map the resolved hold corner onto an additional post-GR setup analysis.
  ParasiticEstimatorOptions holdCornerSetupOptions(
      double override_setup_temp_c = std::numeric_limits<double>::quiet_NaN()) const;
  ieco::DesignView& design() { return design_; }
  ieco::TimingView& timing() { return timing_; }
  ieco::RoutingView* routing() { return routing_; }

  /// Flow-wide 3D congestion-aware CapTable model accessors & utilization grid updates.
  bool hasCapTableModel() const { return captbl_model_.isLoaded(); }
  const parasitics::CapTable3DModel* capTableModel() const {
    return captbl_model_.isLoaded() ? &captbl_model_ : nullptr;
  }
  void updateCapTableUtilizationGrid(const parasitics::Grid3DUtil& grid);
  /// Populate 3D GCell track utilization directly from the attached RoutingView (ExactEgr / GR),
  /// including fixed SPECIALNETS PG-stripe/blockage metal occupancy and usable-track normalization.
  bool rebuildCapTableUtilGridFromRouting();
  /// Populate 3D GCell track utilization from live cell/pin/HPWL density + fixed SPECIALNETS PG
  /// stripes so placement/legalize/CTS/Post-CTS stages never evaluate CapTable3D at u=0 vacuum.
  bool rebuildCapTableUtilGridFromPlacement();

  /// Extract a 3D RouteTree3D into a pin-anchored NetRcTree using the active CapTable3D
  /// or fallback layer RC model for the specified corner without mutating TimingView.
  ieco::NetRcTree extractRouteTreeRc(const ieco::RouteTree3D& gr_tree,
                                     ieco::CornerMode corner = ieco::CornerMode::kLate) const;

  uint64_t trialGrCacheHits() const { return trial_gr_cache_hits_; }
  uint64_t trialGrCacheMisses() const { return trial_gr_cache_misses_; }
  uint64_t disconnectedIslandBridges() const { return disconnected_island_bridges_; }

 private:
  void recordTrialGrCache(ieco::NetId net, const ieco::RouteTree3D& gr_tree);
  bool buildCurrentNetPinSigs(ieco::NetId net, ieco::PinId& out_drv,
                              std::vector<trial_gr_detail::TrialGrPinSig>& out_pins) const;
  void accumulateFixedMetalAndPinAccess(const parasitics::Grid3DUtil& grid,
                                        std::vector<double>& pg_track_len,
                                        std::vector<double>& fixed_area_dbu2,
                                        std::vector<double>& pin_access_len) const;
  void extractGlobalRouteRc(const ieco::RouteTree3D& tree, SavedNetRc& out) const;
  bool applyGlobalRouteTreeRc(ieco::NetId net, const ieco::RouteTree3D& gr_tree,
                              bool update_source);
  bool isUltraHighFanoutNet(ieco::NetId net) const;
  ieco::NetRcTree buildBoundedStarRcTree(ieco::NetId net, ieco::CornerMode corner,
                                         bool apply_spef_scale) const;
  bool applyBoundedStarRc(ieco::NetId net, bool apply_spef_scale, bool update_gr_source);
  ieco::NetRcTree computeScaledPlacementRc(const ieco::RouteTree3D& rt,
                                            std::span<const ieco::LayerRcEntry> base_table,
                                          bool apply_spef_scale,
                                          ieco::CornerMode corner = ieco::CornerMode::kLate) const;
  static std::pair<double, double> sumTreeRc(const ieco::NetRcTree& tree);

  ieco::DesignView& design_;
  ieco::TimingView& timing_;
  ieco::RoutingView* routing_ = nullptr;
  ParasiticEstimatorOptions opts_;
  RcProvenance rc_provenance_;
  ParasiticsSrc src_ = ParasiticsSrc::kNone;

  // Derived LEF + override layer RC table and scalar signal defaults
  // - resolved_layer_rc_ / resolved_early_layer_rc_: placement Steiner RC (with scalar overrides)
  // - resolved_gr_layer_rc_ / resolved_early_gr_layer_rc_: 3D GR per-layer RC (matches RoutingView)
  std::vector<ieco::LayerRcEntry> resolved_layer_rc_;
  std::vector<ieco::LayerRcEntry> resolved_early_layer_rc_;
  std::vector<ieco::LayerRcEntry> resolved_gr_layer_rc_;
  std::vector<ieco::LayerRcEntry> resolved_early_gr_layer_rc_;
  bool has_split_early_rc_ = false;
  bool has_split_early_gr_rc_ = false;
  int32_t pref_h_layer_ = 0;
  int32_t pref_v_layer_ = 0;
  mutable uint64_t disconnected_island_bridges_ = 0;
  double eff_sig_r_per_m_ = 2.0e6;
  double eff_sig_c_per_m_ = 2.0e-10;
  double total_routing_track_length_dbu_ = 0.0;

  // Cached fixed macro / blockage obstacles for blockage-aware Steiner detour
  std::vector<ieco::BoxDbu> macro_obstacles_;
  // Cached fixed metal rectangles per routing layer (SPECIALNETS PG stripes + routing blockages)
  // for CapTable3D usable-track normalization & solid-metal vertical shielding.
  std::vector<std::vector<ieco::BoxDbu>> fixed_metal_rects_by_layer_;

  // Per-net cached RC trees (for O(1) snapshot/restore during trials)
  std::unordered_map<ieco::NetId, ieco::NetRcTree> cached_net_rc_;
  std::unordered_map<ieco::NetId, ieco::NetRcTree> cached_early_net_rc_;

  // SPEF tracking & per-net RC calibration
  std::unordered_set<ieco::NetId> spef_nets_;
  struct SpefScales {
    NetRcScaleFactor late;
    NetRcScaleFactor early;  // invalid for a shared SPEF
  };
  std::unordered_map<ieco::NetId, SpefScales> spef_scales_;

  // Resolved FLUTE LUT paths (empty => fall back to Prim-Dijkstra)
  std::string resolved_post_lut_;
  std::string resolved_powv_lut_;

  // Standalone 3D congestion-aware CapTable RC models (loaded when opts_.captbl_file is set)
  parasitics::CapTable3DModel captbl_model_;
  parasitics::CapTable3DModel early_captbl_model_;

  // Per-net ExactEgr GCell-signature cache avoiding redundant `trialRouteNet` when moved pins
  // remain strictly inside the same `(gx, gy)` GCells with unchanged topology & demand checksum.
  std::unordered_map<ieco::NetId, trial_gr_detail::TrialGrNetCacheEntry> trial_gr_cache_;
  uint64_t util_grid_epoch_ = 0;
  uint64_t routing_session_epoch_ = 0;
  uint64_t trial_gr_cache_hits_ = 0;
  uint64_t trial_gr_cache_misses_ = 0;
};

/// EventBus-subscribed RAII guard that automatically tracks dirty nets across
/// DesignView mutations and incrementally updates parasitics + TimingView.
class IncrementalParasiticsGuard final : public ieco::DesignEventListener {
 public:
  IncrementalParasiticsGuard(ParasiticEstimator& estimator, ieco::EventBus& bus);
  ~IncrementalParasiticsGuard() override;

  IncrementalParasiticsGuard(const IncrementalParasiticsGuard&) = delete;
  IncrementalParasiticsGuard& operator=(const IncrementalParasiticsGuard&) = delete;

  void markDirtyNet(ieco::NetId net);
  size_t dirtyNetCount() const { return dirty_nets_.size(); }

  /// Refresh all accumulated dirty nets and trigger incremental STA update.
  uint32_t update(bool update_timing = true);

  // DesignEventListener overrides
  void onInstMoved(ieco::InstId inst, ieco::PointDbu old_loc, ieco::Orient old_orient,
                   ieco::PointDbu new_loc, ieco::Orient new_orient) override;
  void onMasterChanged(ieco::InstId inst, ieco::MasterId old_master,
                       ieco::MasterId new_master) override;
  void onPinConnected(ieco::PinId pin, ieco::NetId net) override;
  void onPinDisconnected(ieco::PinId pin, ieco::NetId net) override;
  void onNetDestroyed(ieco::NetId net) override;

 private:
  void markIncidentNets(ieco::InstId inst);

  ParasiticEstimator& estimator_;
  ieco::EventBus& bus_;
  std::unordered_set<ieco::NetId> dirty_nets_;
};

}  // namespace ecc_placeopt::analysis
