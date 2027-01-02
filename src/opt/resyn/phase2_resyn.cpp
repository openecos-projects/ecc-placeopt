// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/resyn/phase2_resyn.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/phymap/phymap_resyn.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/event_bus.hpp"

namespace ecc_placeopt::opt {

Phase2Engine parsePhase2Engine(std::string_view name) {
  if (name == "skip") return Phase2Engine::kSkip;
  if (name == "abc") return Phase2Engine::kAbc;
  if (name == "physyn") return Phase2Engine::kPhySyn;
  throw std::invalid_argument("--phase2-engine expects skip, abc or physyn");
}

namespace {

using Cone = abc_bridge::ExtractedCone;
using Outcome = phymap::PhyMapConeResynOutcome;
using Guard = phymap::PhyMapConeResynOptions;

struct Window {
  Cone cone;
  std::vector<abc_bridge::AbcWindowCandidate> points;
};

// A reproducibility check on the ordered gates, actual nets and timing values,
// independent of the choice of mapper or the verdict of any earlier trial.
void mix(uint64_t& hash, uint64_t word) {
  hash = (hash ^ word) * 1099511628211ULL;
}

bool captureBoundary(const ieco::DesignView& design, const ieco::TimingView& timing,
                    Cone& cone, uint64_t& manifest) {
  // Selection uses the post-RD lens. Timing for mapping must correspond to
  // the current, unbuffered receivers and today's live driver loads.
  cone.pi_absolute_ps.clear();
  cone.pi_slew_override_ps.clear();
  cone.receiver_required_ps.clear();
  constexpr auto late = ieco::CornerMode::kLate;
  constexpr auto rise = ieco::RiseFall::kRise;
  constexpr auto fall = ieco::RiseFall::kFall;
  auto finite_time = [](float t) { return std::isfinite(t) && std::abs(t) < 1e-3f; };
  uint64_t hash = manifest;
  for (const auto& ids : {&cone.cone_insts, &cone.pi_nets, &cone.po_nets}) {
    mix(hash, ids->size());
    for (auto id : *ids) mix(hash, id);
  }
  auto mix_edges = [&](const std::pair<float, float>& rf) {
    mix(hash, std::bit_cast<uint32_t>(rf.first));
    mix(hash, std::bit_cast<uint32_t>(rf.second));
  };

  const float inf = std::numeric_limits<float>::infinity();
  float earliest = inf;
  for (const auto n : cone.pi_nets) {
    const auto driver = design.netDriverPin(n);
    if (driver == ieco::kInvalidId || !design.isPinAlive(driver)) return false;
    float r = timing.pinArrival(driver, late, rise);
    float f = timing.pinArrival(driver, late, fall);
    if (!finite_time(r) && !finite_time(f)) return false;
    if (!finite_time(r)) r = f;
    if (!finite_time(f)) f = r;
    auto slew = [&](ieco::RiseFall edge) {
      const float v = timing.pinSlew(driver, late, edge);
      return v > 0 && v < 1e-6f ? v * 1e12f : 0.0f;
    };
    auto& arr = cone.pi_absolute_ps.emplace_back(r * 1e12f, f * 1e12f);
    earliest = std::min({earliest, arr.first, arr.second});
    mix_edges(arr);
    mix_edges(cone.pi_slew_override_ps.emplace_back(slew(rise), slew(fall)));
  }
  // ABC uses relative times. PhyMap consumes absolute values with receiver RATs.
  cone.pi_arrival_ps.clear();
  for (auto [r, f] : cone.pi_absolute_ps)
    cone.pi_arrival_ps.emplace_back(r - earliest, f - earliest);
  cone.has_pi_arrivals = true;

  // Use the original external receivers after RD rollback. Their current pin
  // loads reflect the replayed sizes. Do not cap them at a removed BUF's Cin.
  std::unordered_set<ieco::InstId> inside(cone.cone_insts.begin(), cone.cone_insts.end());
  float latest = -inf;
  cone.po_downstream_ps.clear();
  for (const auto n : cone.po_nets) {
    float req = inf;
    for (auto p : design.netPins(n)) {
      if (!design.isPinAlive(p) || p == design.netDriverPin(n) ||
          (!design.pinIsIoPort(p) && inside.count(design.pinInst(p)))) continue;
      auto required = [&](ieco::RiseFall edge) {
        const auto v = timing.pinRequired(p, late, edge);
        return finite_time(v) ? v * 1e12f : inf;
      };
      const auto rat = std::make_pair(required(rise), required(fall));
      cone.receiver_required_ps.emplace(p, rat);
      mix(hash, p);
      mix_edges(rat);
      mix_edges({timing.pinInputCap(p, late, rise), timing.pinInputCap(p, late, fall)});
      req = std::min({req, rat.first, rat.second});
    }
    if (std::isfinite(req)) latest = std::max(latest, req);
    cone.po_downstream_ps.push_back(req);
  }
  for (auto& req : cone.po_downstream_ps)
    req = std::isfinite(req) ? latest - req : 0.0f;
  cone.has_po_downstream = std::isfinite(latest);
  manifest = hash;
  return true;
}

// Residual load-sensitivity score R_g (ps) following docs/resyn-sizing-proposal.md:
// estimates load delay on gate g minus what single-gate same-VT upsizing alone can recover.
double estimateResidualLoadGainPs(const ieco::DesignView& d, const ieco::TimingView& t,
                                  const CellCandidates& cells, ieco::InstId id) {
  constexpr auto late = ieco::CornerMode::kLate;
  const ieco::MasterId orig = d.instMaster(id);
  const auto* ci = cells.info(orig);
  if (!ci || !ci->has_truth_table || ci->output_term.empty() || ci->is_buffer || ci->is_inverter ||
      ci->is_delay_cell)
    return 0.0;
  const ieco::PinId out_p = d.findInstPin(id, ci->output_term);
  if (!d.isPinAlive(out_p)) return 0.0;
  const float load = t.netTotalCap(d.pinNet(out_p), late);
  if (!std::isfinite(load) || load <= 0.0f) return 0.0;

  // Pick worst input pin arrival/slew on this gate.
  ieco::PinId worst_in = ieco::kInvalidId;
  float worst_arr = -std::numeric_limits<float>::infinity();
  float worst_slew = 0.0f;
  for (ieco::PinId p : d.instPins(id)) {
    if (!d.isPinAlive(p) || d.pinDir(p) != ieco::PinDir::kInput) continue;
    const float ar = t.pinArrival(p, late, ieco::RiseFall::kRise);
    const float af = t.pinArrival(p, late, ieco::RiseFall::kFall);
    const float a = std::max(std::isfinite(ar) ? ar : -1e30f, std::isfinite(af) ? af : -1e30f);
    if (a > worst_arr) {
      worst_arr = a;
      worst_in = p;
      const float sr = t.pinSlew(p, late, ieco::RiseFall::kRise);
      const float sf = t.pinSlew(p, late, ieco::RiseFall::kFall);
      worst_slew = std::max(std::isfinite(sr) ? sr : 0.0f, std::isfinite(sf) ? sf : 0.0f);
    }
  }
  if (worst_in == ieco::kInvalidId || !(worst_slew > 0.0f) || worst_slew >= 1e-6f) return 0.0;
  const auto in_term = d.pinTermName(worst_in);
  const float c_ref = std::min(load, std::max(1.5e-15f, ci->input_cap_f * 1.5f));
  const float h = std::max(0.25e-15f, 0.05f * load);
  const float c_lo = std::max(0.0f, load - h);
  const float c_hi = load + h;

  double best_residual_ps = 0.0;
  for (auto rf : {ieco::RiseFall::kRise, ieco::RiseFall::kFall}) {
    const auto base = t.predictCellArc(orig, in_term, ci->output_term, load, worst_slew, late, rf);
    const auto light =
        t.predictCellArc(orig, in_term, ci->output_term, c_ref, worst_slew, late, rf);
    const auto lo = t.predictCellArc(orig, in_term, ci->output_term, c_lo, worst_slew, late, rf);
    const auto hi = t.predictCellArc(orig, in_term, ci->output_term, c_hi, worst_slew, late, rf);
    if (!base.valid || !light.valid || !lo.valid || !hi.valid) continue;
    const double d_load_ps = std::max(0.0, static_cast<double>(base.delay_s - light.delay_s) * 1e12);
    const double slope_ps_per_f =
        std::max(0.0, static_cast<double>(hi.delay_s - lo.delay_s) / std::max(1e-18f, c_hi - c_lo) * 1e12);
    const double load_est_ps = std::min(d_load_ps, slope_ps_per_f * std::max(0.0f, load - c_ref));
    // Subtract B_g: best same-VT equivalent upsize gain on the original gate alone.
    double best_upsize_ps = 0.0;
    for (ieco::MasterId m : cells.equivMasters(orig)) {
      const auto* c = cells.info(m);
      if (m == orig || !c || c->vt_rank != ci->vt_rank || d.isDontUseMaster(m)) continue;
      const auto p2 = t.predictCellArc(m, in_term, c->output_term, load, worst_slew, late, rf);
      if (p2.valid && std::isfinite(p2.delay_s)) {
        best_upsize_ps =
            std::max(best_upsize_ps, static_cast<double>(base.delay_s - p2.delay_s) * 1e12);
      }
    }
    best_residual_ps = std::max(best_residual_ps, std::max(0.0, load_est_ps - best_upsize_ps));
  }
  // High-stack / X4-capped complex gates (k >= 4 or pure-TT XOR3/XNOR3 or 6-in MUX4)
  // unlock wider X8-X16 drive ladders upon low-stack decomposition; prioritize them in seed ranking.
  const bool is_xor3 =
      (ci->num_inputs == 3u && (ci->truth_table == 0x96u || ci->truth_table == 0x69u));
  const bool is_wide_complex = (ci->num_inputs >= 4u);
  double max_fam_area = ci->area_dbu2;
  uint32_t stronger_same_vt = 0;
  for (ieco::MasterId m : cells.equivMasters(orig)) {
    const auto* c = cells.info(m);
    if (!c || c->vt_rank != ci->vt_rank || d.isDontUseMaster(m)) continue;
    if (c->area_dbu2 > max_fam_area) max_fam_area = c->area_dbu2;
    if (c->area_dbu2 > ci->area_dbu2 * 1.15) ++stronger_same_vt;
  }
  const bool drive_capped_high_stack =
      (is_wide_complex || is_xor3) && (stronger_same_vt <= 1u);
  if (is_wide_complex && best_residual_ps > 0.0) {
    best_residual_ps *= (ci->num_inputs >= 5) ? 1.40 : 1.25;
  }
  if (drive_capped_high_stack) {
    best_residual_ps += is_xor3 ? 25.0 : ((ci->num_inputs >= 5) ? 35.0 : 22.0);
  }
  return best_residual_ps;
}

std::vector<Window> collectWindows(ieco::EcoSession& session, const LowStackPhysicalLens& lens,
                                   const CellCandidates& cells, uint32_t limit,
                                   uint32_t max_fanout, Phase2Summary& stats) {
  auto& design = session.design();
  auto& timing = session.timing();
  abc_bridge::NetProtectionCache prot_cache(design.numNetSlots());
  std::unordered_set<ieco::InstId> available;
  struct SeedEntry {
    float slack_s = 0.0f;
    double residual_ps = 0.0;
    ieco::InstId inst = ieco::kInvalidId;
  };
  std::vector<SeedEntry> seeds;
  float min_slack_s = std::numeric_limits<float>::infinity();
  for (const auto i : lens.selected_insts) {
    if (!isLowStackWindowGate(design, timing, i, max_fanout, false, &prot_cache)) continue;
    available.insert(i);
    auto it = lens.seed_slack_s.find(i);
    if (it != lens.seed_slack_s.end() && std::isfinite(it->second)) {
      seeds.push_back({it->second, 0.0, i});
      min_slack_s = std::min(min_slack_s, it->second);
    }
  }
  // Compute residual sensitivity R_g on the critical negative-slack band (deterministic across
  // skip/abc/physyn so all engines keep identical manifest and window plans).
  if (std::isfinite(min_slack_s) && min_slack_s < 0.0f) {
    const float crit_band_s = min_slack_s + std::max(200e-12f, 0.25f * std::abs(min_slack_s));
    for (auto& s : seeds) {
      if (s.slack_s <= crit_band_s) {
        s.residual_ps = estimateResidualLoadGainPs(design, timing, cells, s.inst);
      }
    }
  }
  std::sort(seeds.begin(), seeds.end(), [&](const SeedEntry& a, const SeedEntry& b) {
    if (std::isfinite(min_slack_s) && min_slack_s < 0.0f) {
      const float band = min_slack_s + std::max(200e-12f, 0.25f * std::abs(min_slack_s));
      const bool a_crit = a.slack_s <= band;
      const bool b_crit = b.slack_s <= band;
      if (a_crit != b_crit) return a_crit > b_crit;
      if (a_crit) {
        // Combine slack urgency (weight exp(-(s - s_min)/75ps)) with residual load gain R_g.
        // Map residual_ps <= 1.0 to 0.0 so every element has a single total-order scalar key.
        const double ra = (std::isfinite(a.residual_ps) && a.residual_ps > 1.0) ? a.residual_ps : 0.0;
        const double rb = (std::isfinite(b.residual_ps) && b.residual_ps > 1.0) ? b.residual_ps : 0.0;
        const double wa = std::exp(-static_cast<double>(a.slack_s - min_slack_s) / 75e-12);
        const double wb = std::exp(-static_cast<double>(b.slack_s - min_slack_s) / 75e-12);
        const double pa = std::isfinite(ra * wa) ? (ra * wa) : 0.0;
        const double pb = std::isfinite(rb * wb) ? (rb * wb) : 0.0;
        if (pa != pb) return pa > pb;
      }
    }
    const float sa = std::isfinite(a.slack_s) ? a.slack_s : 1e30f;
    const float sb = std::isfinite(b.slack_s) ? b.slack_s : 1e30f;
    if (sa != sb) return sa < sb;
    return a.inst < b.inst;
  });
  abc_bridge::ConeExtractOptions extract;
  extract.allowed_insts = &available;
  extract.exclude_hfn_buf_trees = true;
  extract.require_convex_boundary = true;
  extract.net_protection_cache = &prot_cache;
  std::vector<Window> windows;
  stats.manifest = design.computeStructureHash();
  for (const auto& entry : seeds) {
    const float slack = entry.slack_s;
    const ieco::InstId seed = entry.inst;
    if (!available.count(seed)) continue;
    auto cone = abc_bridge::collectCombinationalCone(design, timing, {&seed, 1}, extract);
    if (!cone.valid() || cone.cone_insts.size() < 2) continue;
    if (limit && windows.size() >= limit) {
      stats.hit_limit = true;
      break;
    }
    if (!captureBoundary(design, timing, cone, stats.manifest)) {
      ++stats.missing_boundary;
      continue;
    }
    unsigned large = 0;
    for (auto i : cone.cone_insts) {
      available.erase(i);
      unsigned inputs = 0;
      for (auto p : design.instPins(i))
        if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput) ++inputs;
      if (inputs >= 5) ++large;
    }
    std::clog << "[PHASE2-CONE] id=" << windows.size() << " seed=" << seed
              << " slack_ps=" << slack * 1e12f << " rg_ps=" << entry.residual_ps
              << " gates=" << cone.cone_insts.size()
              << " pi=" << cone.pi_nets.size() << " po=" << cone.po_nets.size()
              << " ge5=" << large << " manifest=" << stats.manifest << "\n";
    windows.push_back({std::move(cone), {}});
  }
  stats.windows = windows.size();
  return windows;
}

auto abcGenerator(ieco::EcoSession& session,
                  const Guard& guard, bool respect_dont_use) {
  auto& d = session.design();
  auto& t = session.timing();
  abc_bridge::AbcLibraryOptions mapping;
  mapping.max_inputs = 4;
  mapping.fastest_vt_only = true;
  mapping.respect_dont_use = respect_dont_use;
  abc_bridge::AbcLibraryOptions original;
  original.max_stack_depth = 0;
  original.forbid_complex_gates = false;
  original.exclude_delay_cells = false;
  original.respect_dont_use = false;
  auto genlib = abc_bridge::buildGenlibFromIeco(d, t, mapping);
  auto scl = abc_bridge::buildSclLibFromIeco(d, t, mapping);
  auto extract = abc_bridge::buildSclLibFromIeco(d, t, original);
  if (!genlib.gate_count || !scl || !extract)
    throw std::runtime_error("Phase 2 ABC requires both mapping and extraction libraries");
  abc_bridge::DeepParetoGenOptions sweep;
  sweep.recover_area = true;
  sweep.strict_no_cmd_fallback = true;
  sweep.core_area_um2 = analysis::computePlaceableAreaUm2(d);
  sweep.max_utilization = guard.max_utilization;
  // The generator returns every distinct verified point. Its estimated gate
  // expansion affects ordering only. No candidate is accepted on that estimate.
  return [&d, &t, abacus = guard.abacus, genlib = std::move(genlib), scl = std::move(scl),
          extract = std::move(extract), sweep](Window& w, size_t i) mutable {
    sweep.existing_cell_area_um2 =
        (abacus && abacus->active()) ? abacus->movableAreaUm2()
                                     : analysis::computeMovableStdCellAreaUm2(d);
    w.points = abc_bridge::generateAbcDeepParetoCandidates(
        d, t, genlib, &scl, &extract, w.cone, sweep, "lsr_phase2_" + std::to_string(i));
  };
}

// Pure-Liberty self-funding non-critical overdrive downsize reclaim.
// Frees area from over-driven positive-slack (>= 5*d_fo4) gates with zero setup/hold/DRV
// regression so dense (88-94%) dies self-fund critical-path resynthesis without util stalls.
std::pair<uint32_t, double> reclaimNonCriticalArea(
    ieco::EcoSession& session, analysis::ParasiticEstimator& parasitics,
    legalizer::IncrementalAbacus* abacus, const CellCandidates& candidates,
    const analysis::TechDesignScale& scale, bool respect_dont_use, bool check_hold,
    float hold_margin_s, double target_reclaim_um2,
    std::unordered_set<ieco::InstId>& tried_reclaim) {
  auto& design = session.design();
  auto& timing = session.timing();
  if (target_reclaim_um2 <= 0.0 || !design.isAttached() || !timing.isAttached()) return {0u, 0.0};
  auto* live_abacus = (abacus && abacus->active()) ? abacus : nullptr;

  const double d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));
  const double dbu_per_um = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu_per_um * dbu_per_um);
  const float design_slew_lim = timing.designMaxSlewLimit();
  const float min_slack_s = static_cast<float>(3.0 * d_fo4);
  const float vt_slack_s = static_cast<float>(8.0 * d_fo4);

  struct ReclaimCand {
    ieco::InstId inst = ieco::kInvalidId;
    ieco::MasterId new_master = ieco::kInvalidId;
    double freed_um2 = 0.0;
    double score = 0.0;
    std::vector<ieco::NetId> touched_nets;
  };
  std::vector<ReclaimCand> pool;
  const uint32_t ni = design.numInstSlots();
  for (ieco::InstId id = 0; id < ni; ++id) {
    if (tried_reclaim.count(id)) continue;
    if (!design.isInstAlive(id) || design.isInstFixed(id) || design.isInstProtected(id)) continue;
    const ieco::MasterId orig = design.instMaster(id);
    if (!design.isMasterCore(orig) || timing.isMasterSequential(orig) ||
        timing.isMasterClockGating(orig) || timing.isMasterThreeState(orig)) {
      continue;
    }
    const auto* ci = candidates.info(orig);
    if (!ci || ci->is_delay_cell || ci->output_term.empty()) continue;

    ieco::PinId out_p = ieco::kInvalidId;
    uint32_t out_cnt = 0;
    bool nets_ok = true;
    std::vector<ieco::NetId> touched;
    for (ieco::PinId p : design.instPins(id)) {
      if (!design.isPinAlive(p)) continue;
      const ieco::NetId n = design.pinNet(p);
      if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n) ||
          timing.isClockNet(n) || design.isDontTouchNet(n)) {
        nets_ok = false;
        break;
      }
      touched.push_back(n);
      if (design.pinDir(p) == ieco::PinDir::kOutput) {
        out_p = p;
        ++out_cnt;
      }
    }
    if (!nets_ok || out_cnt != 1u || out_p == ieco::kInvalidId) continue;

    const float slk = timing.pinWorstSlack(out_p, ieco::CornerMode::kLate);
    if (!std::isfinite(slk) || slk < min_slack_s || slk > 1e-3f) continue;

    const ieco::NetId out_net = design.pinNet(out_p);
    const float load = timing.netTotalCap(out_net, ieco::CornerMode::kLate);
    if (!std::isfinite(load) || load <= 0.0f) continue;

    ieco::PinId worst_in = ieco::kInvalidId;
    float worst_slew = 0.0f;
    float worst_arr = -std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.instPins(id)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const float ar = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float af = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float a = std::max(std::isfinite(ar) ? ar : -1e30f, std::isfinite(af) ? af : -1e30f);
      if (a > worst_arr) {
        worst_arr = a;
        worst_in = p;
        const float sr = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float sf = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        worst_slew = std::max(std::isfinite(sr) ? sr : 0.0f, std::isfinite(sf) ? sf : 0.0f);
      }
    }
    if (worst_in == ieco::kInvalidId || !(worst_slew > 0.0f) || worst_slew >= 1e-6f) continue;
    const auto in_term = design.pinTermName(worst_in);
    const auto base_r = timing.predictCellArc(orig, in_term, ci->output_term, load, worst_slew,
                                              ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto base_f = timing.predictCellArc(orig, in_term, ci->output_term, load, worst_slew,
                                              ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    if (!base_r.valid || !base_f.valid) continue;
    const double base_d =
        std::max(static_cast<double>(base_r.delay_s), static_cast<double>(base_f.delay_s));
    const double orig_area_um2 = ci->area_dbu2 * inv_dbu2;
    const int32_t orig_h = design.masterSize(orig).h;

    ieco::MasterId best_m = ieco::kInvalidId;
    double best_freed = 0.0;
    double best_score = 0.0;
    for (ieco::MasterId m : candidates.downsizeCandidates(orig, /*zero_disp=*/false, 8u)) {
      if (m == orig || (respect_dont_use && design.isDontUseMaster(m))) continue;
      if (design.masterSize(m).h != orig_h) continue;
      const auto* cm = candidates.info(m);
      if (!cm || cm->is_delay_cell || cm->output_term.empty()) continue;
      if (cm->vt_rank < ci->vt_rank && slk < vt_slack_s) continue;
      const double cand_area_um2 = cm->area_dbu2 * inv_dbu2;
      if (cand_area_um2 >= orig_area_um2 - 1e-4) continue;
      const float max_c = timing.masterMaxCap(m, cm->output_term);
      if (std::isfinite(max_c) && max_c > 0.0f && load > max_c * 0.72f) continue;
      const auto pr = timing.predictCellArc(m, in_term, cm->output_term, load, worst_slew,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto pf = timing.predictCellArc(m, in_term, cm->output_term, load, worst_slew,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (!pr.valid || !pf.valid) continue;
      const double cand_d =
          std::max(static_cast<double>(pr.delay_s), static_cast<double>(pf.delay_s));
      const double d_inc = std::max(0.0, cand_d - base_d);
      if (d_inc > 0.20 * static_cast<double>(slk)) continue;
      const float cand_slew = std::max(pr.slew_s, pf.slew_s);
      float slew_lim = timing.masterMaxSlew(m, cm->output_term);
      if (std::isfinite(design_slew_lim) && design_slew_lim > 0.0f) {
        slew_lim = (std::isfinite(slew_lim) && slew_lim > 0.0f)
                       ? std::min(slew_lim, design_slew_lim)
                       : design_slew_lim;
      }
      if (std::isfinite(slew_lim) && slew_lim > 0.0f && cand_slew > slew_lim * 0.78f) continue;
      const double freed = orig_area_um2 - cand_area_um2;
      const double sc = freed / std::max(1e-12, d_inc + 2e-12);
      if (freed > best_freed + 1e-6 || (std::abs(freed - best_freed) <= 1e-6 && sc > best_score)) {
        best_m = m;
        best_freed = freed;
        best_score = sc;
      }
    }
    if (best_m != ieco::kInvalidId) {
      pool.push_back({id, best_m, best_freed, best_score, std::move(touched)});
    }
  }
  if (pool.empty()) return {0u, 0.0};

  std::sort(pool.begin(), pool.end(), [](const ReclaimCand& a, const ReclaimCand& b) {
    const double sa = std::isfinite(a.score) ? a.score : -1e30;
    const double sb = std::isfinite(b.score) ? b.score : -1e30;
    if (sa != sb) return sa > sb;
    return a.inst < b.inst;
  });

  std::vector<ReclaimCand> batch;
  std::unordered_set<ieco::NetId> used_nets;
  double est_freed = 0.0;
  for (auto& rc : pool) {
    if (batch.size() >= 64u || est_freed >= target_reclaim_um2) break;
    bool clash = false;
    for (ieco::NetId n : rc.touched_nets) {
      if (used_nets.count(n)) {
        clash = true;
        break;
      }
    }
    if (clash) continue;
    for (ieco::NetId n : rc.touched_nets) used_nets.insert(n);
    est_freed += rc.freed_um2;
    batch.push_back(std::move(rc));
  }
  if (batch.empty()) return {0u, 0.0};
  for (const auto& rc : batch) tried_reclaim.insert(rc.inst);

  auto tryCommitReclaim = [&](const std::vector<ReclaimCand>& sub,
                              auto& self, int depth) -> std::pair<uint32_t, double> {
    if (sub.empty()) return {0u, 0.0};
    std::vector<ieco::InstId> seeds;
    seeds.reserve(sub.size());
    std::unordered_set<ieco::NetId> aff;
    for (const auto& rc : sub) {
      seeds.push_back(rc.inst);
      for (ieco::NetId n : rc.touched_nets) aff.insert(n);
    }
    std::vector<analysis::SavedNetRc> saved;
    saved.reserve(aff.size());
    for (ieco::NetId n : aff) saved.push_back(parasitics.snapshotNetRc(n));

    ieco::DesignView::ScopedSpeculativeNoPublish no_publish(design);
    auto pause_guard = std::make_unique<ieco::ScopedCallbackPause>(session.eventBus());
    ieco::EcoTransaction tx(design);
    if (live_abacus) live_abacus->beginTx();
    auto timing_scope = std::make_unique<ieco::TimingView::TrialScope>(timing, seeds);
    const auto base_d = timing.globalMetricsDetailed();
    if (!base_d.valid) {
      if (live_abacus) live_abacus->rollbackTx();
      tx.rollback();
      timing_scope.reset();
      pause_guard.reset();
      return {0u, 0.0};
    }

    bool ok = true;
    double freed_um2 = 0.0;
    for (const auto& rc : sub) {
      if (!design.isInstAlive(rc.inst)) {
        ok = false;
        break;
      }
      const double old_a = static_cast<double>(design.masterSize(design.instMaster(rc.inst)).area());
      if (!design.replaceMaster(rc.inst, rc.new_master)) {
        ok = false;
        break;
      }
      const auto new_sz = design.masterSize(rc.new_master);
      freed_um2 += (old_a - static_cast<double>(new_sz.area())) * inv_dbu2;
      if (live_abacus && !live_abacus->resizeCell(rc.inst, new_sz.w)) {
        ok = false;
        break;
      }
    }
    if (ok && live_abacus) {
      for (ieco::InstId pi : live_abacus->pendingInsts()) {
        if (!design.isInstAlive(pi)) continue;
        for (ieco::PinId p : design.instPins(pi)) {
          if (design.isPinAlive(p)) {
            const ieco::NetId pn = design.pinNet(p);
            if (aff.insert(pn).second) saved.push_back(parasitics.snapshotNetRc(pn));
          }
        }
      }
      live_abacus->applyPendingToDb();
      if (!live_abacus->verifyTouchedSubrows()) ok = false;
    }
    if (ok) {
      for (ieco::NetId n : aff) {
        if (design.isNetAlive(n)) {
          (void)parasitics.refreshNet(n, true);
          timing.markDirtyNet(n);
        }
      }
      auto evalReclaimOk = [&](const ieco::TrialTimingResult& cur_d, bool screen) -> bool {
        const float w_tol = screen ? 3e-12f : 1e-12f;
        const float t_tol = screen ? 10e-12f : 5e-12f;
        const float h_tol = screen ? 3e-12f : 1e-12f;
        const bool is_local = (cur_d.actual_accuracy == ieco::TrialAccuracy::kLocalProjection);
        const float ref_wns = is_local ? std::min(0.0f, base_d.raw_setup_wns) : base_d.raw_setup_wns;
        const bool setup_ok =
            cur_d.valid && cur_d.raw_setup_wns >= ref_wns - w_tol &&
            cur_d.metrics.setup_tns >= base_d.metrics.setup_tns - t_tol;
        const bool drv_ok =
            cur_d.metrics.slew_violations <= base_d.metrics.slew_violations &&
            cur_d.metrics.cap_violations <= base_d.metrics.cap_violations &&
            cur_d.metrics.fanout_violations <= base_d.metrics.fanout_violations;
        const bool hold_ok =
            !check_hold ||
            (std::isfinite(cur_d.metrics.hold_wns) && std::isfinite(cur_d.metrics.hold_tns) &&
             cur_d.metrics.hold_wns >=
                 std::min(base_d.metrics.hold_wns, hold_margin_s) - h_tol &&
             cur_d.metrics.hold_tns >= base_d.metrics.hold_tns - h_tol);
        return setup_ok && drv_ok && hold_ok;
      };
      // Two-stage exact gate: fast kLocalProjection screen -> authoritative kFullIncremental commit!
      const auto fast_d = timing_scope->evaluateTrialDetailed(ieco::TrialAccuracy::kLocalProjection);
      if (evalReclaimOk(fast_d, /*screen=*/true)) {
        const auto after_d =
            timing_scope->evaluateTrialDetailed(ieco::TrialAccuracy::kFullIncremental);
        if (evalReclaimOk(after_d, /*screen=*/false)) {
          timing_scope.reset();
          if (live_abacus) live_abacus->commitTx();
          if (auto* rv = parasitics.routing(); rv && rv->isAttached()) {
            for (ieco::NetId n : tx.affectedNets()) rv->markDirtyNet(n);
          }
          tx.commit();
          pause_guard.reset();
          return {static_cast<uint32_t>(sub.size()), freed_um2};
        }
      }
    }
    if (live_abacus) live_abacus->rollbackTx();
    tx.rollback();
    for (const auto& s : saved) parasitics.restoreNetRc(s);
    timing_scope.reset();
    pause_guard.reset();
    timing.reconcileReclaimedSlots();

    if (sub.size() >= 4u && depth < 2) {
      const size_t mid = sub.size() / 2u;
      std::vector<ReclaimCand> left(sub.begin(), sub.begin() + static_cast<ptrdiff_t>(mid));
      std::vector<ReclaimCand> right(sub.begin() + static_cast<ptrdiff_t>(mid), sub.end());
      auto rl = self(left, self, depth + 1);
      auto rr = self(right, self, depth + 1);
      return {rl.first + rr.first, rl.second + rr.second};
    }
    return {0u, 0.0};
  };

  return tryCommitReclaim(batch, tryCommitReclaim, 0);
}

// Epoch-keyed seed & cone state cache for dynamic PhySyn: skips unchanged already-optimal
// (`keep_original` / `beaten_by_sized_orig`) cones in O(1) across waves while automatically
// re-enabling retry whenever a neighbor commit alters master, slack, cap, arrival, or density.
struct DynamicSeedStateKey {
  ieco::MasterId master = ieco::kInvalidId;
  int32_t out_slack_q = 0;
  uint32_t out_cap_q = 0u;
  int32_t max_in_arr_q = 0;
  uint32_t dens_q = 0u;
  bool operator==(const DynamicSeedStateKey& o) const = default;
};

struct DynamicWorklistCache {
  std::unordered_map<ieco::InstId, DynamicSeedStateKey> exhausted_seeds;
  std::unordered_set<uint64_t> exhausted_cone_sigs;
};

DynamicSeedStateKey computeSeedStateKey(const ieco::DesignView& design,
                                        const ieco::TimingView& timing,
                                        const analysis::PhysicalFieldPort* field,
                                        ieco::InstId inst) {
  DynamicSeedStateKey key;
  if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) return key;
  key.master = design.instMaster(inst);
  float best_out_slk = std::numeric_limits<float>::infinity();
  float max_out_cap = 0.0f;
  float max_in_arr = -std::numeric_limits<float>::infinity();
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    if (design.pinDir(p) == ieco::PinDir::kOutput) {
      const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(sl) && std::abs(sl) < 1e-3f) best_out_slk = std::min(best_out_slk, sl);
      const ieco::NetId n = design.pinNet(p);
      if (n != ieco::kInvalidId && design.isNetAlive(n)) {
        const float c = timing.netTotalCap(n, ieco::CornerMode::kLate);
        if (std::isfinite(c) && c > max_out_cap) max_out_cap = c;
      }
    } else if (design.pinDir(p) == ieco::PinDir::kInput) {
      const float ar = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float af = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float a = std::max(std::isfinite(ar) ? ar : -1e30f, std::isfinite(af) ? af : -1e30f);
      if (std::isfinite(a) && std::abs(a) < 1e-3f) max_in_arr = std::max(max_in_arr, a);
    }
  }
  if (std::isfinite(best_out_slk)) {
    key.out_slack_q = static_cast<int32_t>(std::llround(static_cast<double>(best_out_slk) / 2e-12));
  }
  key.out_cap_q = static_cast<uint32_t>(std::llround(static_cast<double>(max_out_cap) / 5e-16));
  if (std::isfinite(max_in_arr)) {
    key.max_in_arr_q = static_cast<int32_t>(std::llround(static_cast<double>(max_in_arr) / 2e-12));
  }
  if (field) {
    const float u = field->utilizationAt(design.instLocation(inst));
    key.dens_q = static_cast<uint32_t>(
        std::clamp<long long>(std::llround(static_cast<double>(u) * 100.0), 0LL, 100LL));
  }
  return key;
}

uint64_t computeConeStateSig(const ieco::DesignView& design, const ieco::TimingView& timing,
                             const analysis::PhysicalFieldPort* field, const Cone& cone) {
  uint64_t h = 1469598103934665603ULL;
  std::vector<ieco::InstId> insts = cone.cone_insts;
  std::sort(insts.begin(), insts.end());
  mix(h, insts.size());
  for (ieco::InstId ci : insts) {
    mix(h, ci);
    if (design.isInstAlive(ci)) mix(h, design.instMaster(ci));
  }
  std::vector<ieco::NetId> pis = cone.pi_nets;
  std::sort(pis.begin(), pis.end());
  mix(h, pis.size());
  for (ieco::NetId n : pis) mix(h, n);
  std::vector<ieco::NetId> pos = cone.po_nets;
  std::sort(pos.begin(), pos.end());
  mix(h, pos.size());
  float worst_po_slk = std::numeric_limits<float>::infinity();
  double sum_po_cap = 0.0;
  for (ieco::NetId n : pos) {
    mix(h, n);
    if (design.isNetAlive(n)) {
      const ieco::PinId drv = design.netDriverPin(n);
      if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
        const float sl = timing.pinWorstSlack(drv, ieco::CornerMode::kLate);
        if (std::isfinite(sl) && std::abs(sl) < 1e-3f) worst_po_slk = std::min(worst_po_slk, sl);
      }
      const float c = timing.netTotalCap(n, ieco::CornerMode::kLate);
      if (std::isfinite(c) && c > 0.0f) sum_po_cap += static_cast<double>(c);
    }
  }
  float max_pi_arr = -std::numeric_limits<float>::infinity();
  for (const auto& [r, f] : cone.pi_absolute_ps) {
    if (std::isfinite(r)) max_pi_arr = std::max(max_pi_arr, r);
    if (std::isfinite(f)) max_pi_arr = std::max(max_pi_arr, f);
  }
  if (std::isfinite(worst_po_slk)) {
    mix(h, static_cast<uint64_t>(
               std::llround(static_cast<double>(worst_po_slk) / 2e-12)));
  }
  if (std::isfinite(max_pi_arr)) {
    mix(h, static_cast<uint64_t>(std::llround(static_cast<double>(max_pi_arr) / 2.0)));
  }
  mix(h, static_cast<uint64_t>(std::llround(sum_po_cap / 5e-16)));
  if (field) {
    const float u = field->utilizationAt(cone.centroid_dbu);
    mix(h, static_cast<uint64_t>(
               std::clamp<long long>(std::llround(static_cast<double>(u) * 100.0), 0LL, 100LL)));
  }
  return h;
}

float measureConePoWorstSlackS(const ieco::DesignView& design, const ieco::TimingView& timing,
                               const Cone& cone) {
  float cone_po_wns = std::numeric_limits<float>::infinity();
  for (ieco::NetId po : cone.po_nets) {
    if (!design.isNetAlive(po)) continue;
    const ieco::PinId drv = design.netDriverPin(po);
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      const float sl = timing.pinWorstSlack(drv, ieco::CornerMode::kLate);
      if (std::isfinite(sl) && std::abs(sl) < 1e-3f) cone_po_wns = std::min(cone_po_wns, sl);
    }
  }
  return cone_po_wns;
}

// Cheap structural/electrical lower-bound filter BEFORE paying for PhyMap/ABC/CEC/OpenSTA:
// a 2-gate cone with no repeaters, low stack (<=2), negligible residual load gain, and near-flat
// PI arrivals has zero Boolean restructuring or arrival-balancing leverage beyond local sizing.
bool hasDynamicConePotential(const ieco::DesignView& design, const CellCandidates& cells,
                             const Cone& cone, double seed_rg_ps, double d_fo4_ps) {
  if (cone.cone_insts.size() >= 3u) return true;
  if (seed_rg_ps >= 0.15 * d_fo4_ps) return true;
  for (ieco::InstId ci : cone.cone_insts) {
    if (!design.isInstAlive(ci)) continue;
    const auto* info = cells.info(design.instMaster(ci));
    if (!info) continue;
    if (info->is_buffer || info->is_inverter || info->num_inputs >= 3u) return true;
  }
  float min_pi = std::numeric_limits<float>::infinity();
  float max_pi = -std::numeric_limits<float>::infinity();
  for (const auto& [r, f] : cone.pi_absolute_ps) {
    const float a = std::max(r, f);
    if (std::isfinite(a)) {
      min_pi = std::min(min_pi, a);
      max_pi = std::max(max_pi, a);
    }
  }
  return std::isfinite(min_pi) && std::isfinite(max_pi) &&
         static_cast<double>(max_pi - min_pi) >= 0.35 * d_fo4_ps;
}

// Online diminishing-returns stationarity detector INSIDE a wave (zero wall-clock caps):
// stops evaluating further cones in descending criticality order once a continuous streak of
// evaluated cones produces either zero commits (`max_consec_no_commit`) or zero measurable WNS/TNS
// improvement (`max_consec_no_progress`).
struct InWaveStationarityTracker {
  uint32_t consec_no_commit = 0u;
  uint32_t consec_no_progress = 0u;
  double ref_wns_s = 0.0;
  double ref_tns_s = 0.0;
  double abs_wave_wns_s = 0.0;
  double abs_wave_tns_s = 0.0;
  double d_fo4_s = 25e-12;
  uint32_t max_consec_no_commit = 10u;
  uint32_t max_consec_no_progress = 16u;

  void reset(double cur_wns_s, double cur_tns_s, double fo4_s) {
    consec_no_commit = 0u;
    consec_no_progress = 0u;
    ref_wns_s = cur_wns_s;
    ref_tns_s = cur_tns_s;
    abs_wave_wns_s = std::abs(cur_wns_s);
    abs_wave_tns_s = std::abs(cur_tns_s);
    d_fo4_s = std::max(5e-12, fo4_s);
  }

  bool recordAndShouldStop(bool committed, double cur_wns_s, double cur_tns_s) {
    if (committed) {
      consec_no_commit = 0u;
    } else {
      ++consec_no_commit;
    }
    const double wns_step = std::max(0.002 * abs_wave_wns_s, 0.05 * d_fo4_s);
    const double tns_step = std::max(0.005 * abs_wave_tns_s, 0.25 * d_fo4_s);
    const double dw = cur_wns_s - ref_wns_s;
    const double dt = cur_tns_s - ref_tns_s;
    if (committed && (dw >= wns_step || dt >= tns_step)) {
      ref_wns_s = cur_wns_s;
      ref_tns_s = cur_tns_s;
      consec_no_progress = 0u;
    } else {
      ++consec_no_progress;
    }
    return (consec_no_commit >= max_consec_no_commit) ||
           (consec_no_progress >= max_consec_no_progress);
  }
};

std::vector<Window> collectDynamicCriticalWindows(
    ieco::EcoSession& session, const CellCandidates& cells,
    const analysis::PhysicalFieldPort* field, uint32_t max_cones,
    uint32_t max_fanout, uint32_t max_fanin_hops, uint32_t max_cone_insts, uint32_t max_pi_count,
    DynamicWorklistCache& worklist_cache, Phase2Summary& stats, double d_fo4_s,
    float slack_band_fraction = 0.08f) {
  auto& design = session.design();
  auto& timing = session.timing();
  const auto gm = timing.globalMetrics();
  if (!std::isfinite(gm.setup_wns) || gm.setup_wns >= -15e-12f) return {};
  const double d_fo4_ps = std::max(5.0, d_fo4_s * 1e12);
  const double band_width_s = computeTightPhySynSlackBandS(
      std::abs(static_cast<double>(gm.setup_wns)), d_fo4_s, slack_band_fraction);
  const float crit_band_s =
      std::min(-10e-12f, gm.setup_wns + static_cast<float>(band_width_s));

  std::unordered_set<ieco::InstId> available;
  struct SeedEntry {
    float slack_s = 0.0f;
    double residual_ps = 0.0;
    ieco::InstId inst = ieco::kInvalidId;
    DynamicSeedStateKey seed_key;
  };
  std::vector<SeedEntry> seeds;
  const uint32_t ni = design.numInstSlots();
  for (ieco::InstId i = 0; i < ni; ++i) {
    if (!isLowStackWindowGate(design, timing, i, max_fanout,
                              /*allow_branch_aware_repeaters=*/true)) {
      continue;
    }
    available.insert(i);
    float best_sl = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.instPins(i)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
      const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(sl) && std::abs(sl) < 1e-3f) best_sl = std::min(best_sl, sl);
    }
    if (best_sl <= crit_band_s) {
      const auto skey = computeSeedStateKey(design, timing, field, i);
      auto it = worklist_cache.exhausted_seeds.find(i);
      if (it != worklist_cache.exhausted_seeds.end() && it->second == skey) continue;
      const double rg = estimateResidualLoadGainPs(design, timing, cells, i);
      seeds.push_back({best_sl, rg, i, skey});
    }
  }
  if (seeds.empty()) return {};

  const float min_slack_s = gm.setup_wns;
  const double temp_s = std::max(15e-12, 0.5 * band_width_s);
  std::sort(seeds.begin(), seeds.end(), [&](const SeedEntry& a, const SeedEntry& b) {
    const double wa = std::exp(-static_cast<double>(a.slack_s - min_slack_s) / temp_s);
    const double wb = std::exp(-static_cast<double>(b.slack_s - min_slack_s) / temp_s);
    const double raw_pa = (a.residual_ps + 5.0) * wa;
    const double raw_pb = (b.residual_ps + 5.0) * wb;
    const double pa = std::isfinite(raw_pa) ? raw_pa : -1e30;
    const double pb = std::isfinite(raw_pb) ? raw_pb : -1e30;
    if (pa != pb) return pa > pb;
    const float sa = std::isfinite(a.slack_s) ? a.slack_s : 1e30f;
    const float sb = std::isfinite(b.slack_s) ? b.slack_s : 1e30f;
    if (sa != sb) return sa < sb;
    return a.inst < b.inst;
  });

  abc_bridge::ConeExtractOptions extract;
  extract.allowed_insts = &available;
  extract.max_fanin_hops = max_fanin_hops;
  extract.max_cone_insts = max_cone_insts;
  extract.max_pi_count = max_pi_count;
  extract.allow_multi_output_cone = true;
  // Allow cone extraction to expand across low-fanout (<4) repeaters
  // and inverter pairs (`available` already protects FO>=4 HFN trunks via isLowStackWindowGate).
  extract.exclude_hfn_buf_trees = false;
  extract.exclude_hfn_inv_trees = false;
  extract.require_convex_boundary = true;

  std::vector<Window> windows;
  std::unordered_set<uint64_t> wave_cone_sigs;
  uint64_t dummy_manifest = stats.manifest;
  for (const auto& entry : seeds) {
    if (max_cones && windows.size() >= max_cones) break;
    if (!available.count(entry.inst)) continue;
    auto cone = abc_bridge::collectCombinationalCone(design, timing, {&entry.inst, 1}, extract);
    if (!cone.valid() || cone.cone_insts.size() < 2) continue;
    const float po_wns = measureConePoWorstSlackS(design, timing, cone);
    if (std::isfinite(po_wns) && po_wns > crit_band_s) {
      worklist_cache.exhausted_seeds[entry.inst] = entry.seed_key;
      continue;
    }
    if (!captureBoundary(design, timing, cone, dummy_manifest)) {
      ++stats.missing_boundary;
      continue;
    }
    if (!hasDynamicConePotential(design, cells, cone, entry.residual_ps, d_fo4_ps)) {
      worklist_cache.exhausted_seeds[entry.inst] = entry.seed_key;
      continue;
    }
    const uint64_t csig = computeConeStateSig(design, timing, field, cone);
    if (worklist_cache.exhausted_cone_sigs.count(csig) || !wave_cone_sigs.insert(csig).second) {
      worklist_cache.exhausted_seeds[entry.inst] = entry.seed_key;
      continue;
    }
    for (auto i : cone.cone_insts) available.erase(i);
    windows.push_back({std::move(cone), {}});
  }
  return windows;
}

auto phySynGenerator(ieco::EcoSession& session, Guard guard, const analysis::PhysicalFieldPort& field,
                     bool respect_dont_use, bool enable_abc_choices) {
  phymap::PhyMapLibraryOptions options;
  options.respect_dont_use = respect_dont_use;
  auto lib = phymap::buildPhyMapLibraryFromIeco(session.design(), session.timing(), options);
  if (!lib.valid()) throw std::runtime_error("Phase 2 PhySyn library is empty");

  // Prebuild ABC structural-choice (`resyn2 + if -g -K 6 + dch -f`) SCL libraries ONCE
  // so every multi-gate cone (>= 4 gates) competes BOTH PhyMap NLDM AND ABC dch candidates!
  bool has_abc = false;
  abc_bridge::BuiltGenlib genlib;
  abc_bridge::BuiltSclLib map_scl;
  abc_bridge::BuiltSclLib extract_scl;
  abc_bridge::DeepParetoGenOptions abc_sweep;
  if (enable_abc_choices) {
    abc_bridge::AbcLibraryOptions mapping;
    mapping.max_inputs = 4;
    mapping.fastest_vt_only = true;
    mapping.respect_dont_use = respect_dont_use;
    abc_bridge::AbcLibraryOptions original;
    original.max_stack_depth = 0;
    original.forbid_complex_gates = false;
    original.exclude_delay_cells = false;
    original.respect_dont_use = false;
    genlib = abc_bridge::buildGenlibFromIeco(session.design(), session.timing(), mapping);
    map_scl = abc_bridge::buildSclLibFromIeco(session.design(), session.timing(), mapping);
    extract_scl = abc_bridge::buildSclLibFromIeco(session.design(), session.timing(), original);
    has_abc = (genlib.gate_count > 0 && static_cast<bool>(map_scl) &&
               static_cast<bool>(extract_scl));
    if (has_abc) {
      abc_sweep.include_min_delay = true;
      abc_sweep.scl_relax_ratios = {};  // Single fast dch+map+upsize pass (2x faster; bundled sizer refines!)
      abc_sweep.include_area_only = false;
      abc_sweep.recover_area = true;
      abc_sweep.strict_no_cmd_fallback = false;
      abc_sweep.max_gate_expansion_ratio = 2.0;
      abc_sweep.core_area_um2 = analysis::computePlaceableAreaUm2(session.design());
      abc_sweep.max_utilization = guard.max_utilization;
    }
  }

  const double dbu = std::max(1, session.design().dbuPerMicron());
  return [&session, &field, dbu, lib = std::move(lib), guard, has_abc,
          genlib = std::move(genlib), map_scl = std::move(map_scl),
          extract_scl = std::move(extract_scl), abc_sweep](Window& w, size_t i) mutable {
    // Wire live density + ExactEgr congestion callback into PhyMap Pass 2/3.
    const float local_u = field.utilizationAt(w.cone.centroid_dbu);
    const float local_ovf = field.congestionOverflowAt(w.cone.centroid_dbu);
    const bool congested_or_dense = (local_u > 0.84f || local_ovf > 0.25f);
    phymap::CongestionCostFn cong_fn = [&field, dbu](float x0, float y0, float x1, float y1) -> float {
      auto samplePt = [&](float xu, float yu) -> float {
        const ieco::PointDbu pt{static_cast<int32_t>(std::llround(xu * dbu)),
                                static_cast<int32_t>(std::llround(yu * dbu))};
        const float ovf = field.congestionOverflowAt(pt);
        const float du = std::max(0.0f, field.utilizationAt(pt) - 0.84f) * 4.0f;
        return ovf + du;
      };
      const float dist = std::abs(x1 - x0) + std::abs(y1 - y0);
      const float c_mid = samplePt(0.5f * (x0 + x1), 0.5f * (y0 + y1));
      const float c_end = 0.5f * (samplePt(x0, y0) + samplePt(x1, y1));
      return (0.5f * c_mid + 0.5f * c_end) * (1.0f + 0.05f * dist);
    };

    struct Profile {
      const char* label;
      float relax_ps;
      float alpha_wl;
      bool balance;
      bool late_cofactor;
      uint32_t max_k;
    };
    const Profile profiles[] = {
        {"phymap-lowstack", 0.0f, 0.06f, true, true, 3u},
        {"phymap-fast", 0.0f, 0.06f, true, true, 4u},
        {"phymap-compact", 18.0f, 0.14f, true, false, 4u},
    };
    auto isDuplicate = [&](const ieco::MappedCone& cand) -> bool {
      for (const auto& existing : w.points) {
        const auto& em = existing.mapped_cone;
        if (em.nodes.size() != cand.nodes.size() ||
            em.output_driver_signals != cand.output_driver_signals)
          continue;
        bool same = true;
        for (size_t k = 0; k < em.nodes.size(); ++k) {
          if (em.nodes[k].master != cand.nodes[k].master ||
              em.nodes[k].input_connections != cand.nodes[k].input_connections) {
            same = false;
            break;
          }
        }
        if (same) return true;
      }
      return false;
    };

    const size_t n_profiles = congested_or_dense ? 3u : 2u;
    for (size_t p = 0; p < n_profiles; ++p) {
      Guard g = guard;
      g.name_prefix = "physyn_phase2_" + std::to_string(i) + "_p" + std::to_string(p);
      g.map_opts.timing_relax_ps = profiles[p].relax_ps;
      g.map_opts.alpha_wirelength = profiles[p].alpha_wl;
      g.map_opts.enable_arrival_balance = profiles[p].balance;
      g.map_opts.enable_late_cofactor = profiles[p].late_cofactor;
      g.map_opts.cut_opts.max_k = profiles[p].max_k;
      g.map_opts.exact_refine_rounds = 2;
      g.map_opts.cut_opts.max_cuts_per_node = 16;
      if (congested_or_dense) {
        g.map_opts.alpha_congestion = (local_ovf > 1.0f) ? 0.80f : 0.35f;
        g.map_opts.congestion_fn = cong_fn;
      }
      abc_bridge::AbcWindowCandidate point;
      point.label = profiles[p].label;
      Outcome diag;
      if (phymap::generatePhyMapCandidate(session, lib, w.cone, g, point.mapped_cone, diag)) {
        if (!isDuplicate(point.mapped_cone)) {
          w.points.push_back(std::move(point));
        }
      } else if (p == 0) {
        std::clog << "[PHASE2-MAP] id=" << i << " reason=" << diag.reject_reason << "\n";
      }
    }

    // ABC structural-choice (`resyn2 + if -g -K 6 + dch -f`) candidates for multi-gate cones!
    // Unlocks deep algebraic factoring, Boolean resubstitution, and K-LUT structural choices
    // beyond local AIG cut matching, evaluated under the EXACT same symmetric local sizer!
    if (has_abc && w.cone.cone_insts.size() >= 4u) {
      abc_sweep.existing_cell_area_um2 =
          (guard.abacus && guard.abacus->active())
              ? guard.abacus->movableAreaUm2()
              : analysis::computeMovableStdCellAreaUm2(session.design());
      abc_sweep.max_post_map_gates =
          std::max<uint32_t>(64u, static_cast<uint32_t>(w.cone.cone_insts.size() * 2u + 8u));
      auto abc_cands = abc_bridge::generateAbcDeepParetoCandidates(
          session.design(), session.timing(), genlib, &map_scl, &extract_scl, w.cone, abc_sweep,
          "physyn_dch_" + std::to_string(i));
      uint32_t added = 0;
      for (auto& ac : abc_cands) {
        if (added >= 1u) break;
        // Feed ABC's arrival-aware `if -g -K 6; dch -f` Boolean structure
        // directly into PhyMap's physical NLDM + wire-RC + per-PO RAT + PI-R_drv mapper!
        {
          Guard g = guard;
          g.name_prefix = "physyn_pm_abc_" + std::to_string(i);
          g.map_opts.timing_relax_ps = 0.0f;
          g.map_opts.alpha_wirelength = 0.06f;
          g.map_opts.enable_arrival_balance = false;
          g.map_opts.enable_late_cofactor = false;
          g.map_opts.cut_opts.max_k = 4u;
          g.map_opts.exact_refine_rounds = 2;
          g.map_opts.cut_opts.max_cuts_per_node = 16;
          if (congested_or_dense) {
            g.map_opts.alpha_congestion = (local_ovf > 1.0f) ? 0.80f : 0.35f;
            g.map_opts.congestion_fn = cong_fn;
          }
          abc_bridge::AbcWindowCandidate pm_abc;
          pm_abc.label = "phymap-abc-dch";
          Outcome diag;
          if (phymap::generatePhyMapCandidateFromSeedCone(session, lib, w.cone, ac.mapped_cone, g,
                                                          pm_abc.mapped_cone, diag) &&
              !isDuplicate(pm_abc.mapped_cone)) {
            w.points.push_back(std::move(pm_abc));
          }
        }
        if (!isDuplicate(ac.mapped_cone)) {
          ac.label = "abc-dch-" + ac.label;
          w.points.push_back(std::move(ac));
          ++added;
        }
      }
    }
  };
}

// Compare survivors by global WNS, cone-local PO WNS, double-precision global TNS, then -area.
auto rank(float wns, float cone_po_wns, double tns, double area) {
  return std::tuple{wns, cone_po_wns, tns, -area};
}

void selectAndCommit(ieco::EcoSession& session, const Window& w, size_t id, Guard guard,
                     const CellCandidates& candidates, const analysis::PhysicalFieldPort& field,
                     const analysis::TechDesignScale& scale, bool respect_dont_use,
                     Phase2Summary& stats) {
  if (w.points.empty()) return;
  const bool trial_only = guard.shadow;
  const double chip_util = analysis::computePlaceableUtilization(session.design());
  const float local_u = field.utilizationAt(w.cone.centroid_dbu);
  const float local_ovf = field.congestionOverflowAt(w.cone.centroid_dbu);
  const float area_pen = field.localAreaPenaltyFactor(w.cone.centroid_dbu, 0.80f);
  const bool severe_congestion =
      (chip_util >= 0.80 && local_u >= 0.86f && local_ovf > 1.5f) || local_ovf > 4.0f;

  // Continuous Liberty-calibrated area barrier shadow price (zero step-function sym_mult cliffs!):
  // Scales purely with Liberty FO4 delay per unit cell area (~1.0 ps/um^2 in Midplace whitespace,
  // ~0.6 ps/um^2 at Abacus-legal Legalize/Post-CTS). At Midplace (before GP1 + S5B1 + CTS),
  // reserves ~10% downstream utilization headroom so already-dense (85-90%) dies smoothly tighten
  // their area barrier (preferring area-neutral/compact topologies) while 61-78% logic-deep dies
  // remain unconstrained.
  const bool is_midplace = (guard.abacus == nullptr);
  const double d_fo4_ps = std::max(5.0, static_cast<double>(scale.d_fo4) * 1e12);
  const double dbu_per_um = static_cast<double>(std::max(1, session.design().dbuPerMicron()));
  const double row_um = static_cast<double>(std::max(1, scale.row_h_dbu)) / dbu_per_um;
  const double ref_cell_um2 = std::max(0.25, row_um * row_um);
  const double eff_ceiling =
      is_midplace ? std::max(0.75, guard.max_utilization - 0.10) : guard.max_utilization;
  const double util_headroom = std::max(0.015, eff_ceiling - chip_util);
  const double cong_mult = 1.0 + 0.5 * std::max(0.0, static_cast<double>(local_ovf) - 1.5);
  const double util_scale =
      is_midplace ? std::max(1.0, 0.10 / util_headroom) : std::max(1.0, 0.04 / util_headroom);
  const double base_area_coeff = is_midplace ? 0.022 : 0.012;
  const double lambda_area_ps_per_um2 =
      (base_area_coeff * d_fo4_ps / ref_cell_um2) * util_scale * cong_mult;

  // Configure bundled symmetric local sizing + upstream load & congestion guards.
  // At Midplace (unbuffered pre-GP1/pre-HFN), scale PI-side and TNS guards to FO4/TNS magnitude
  // so genuine multi-gate depth wins aren't killed by 3-5ps pre-HFN noise, while keeping Legalize/
  // Post-CTS guards tight.
  const auto gm_now = session.timing().globalMetrics();
  const double abs_tns_ps =
      std::isfinite(gm_now.setup_tns) ? std::abs(static_cast<double>(gm_now.setup_tns) * 1e12) : 0.0;
  guard.local_sizing_rounds = 2;
  guard.sizing_candidates = &candidates;
  guard.sizing_respect_dont_use = respect_dont_use;
  guard.local_area_penalty = area_pen;
  guard.allow_cone_po_improvement = true;
  guard.min_cone_po_gain_ps = static_cast<float>(std::max(2.0, 0.25 * d_fo4_ps));
  guard.max_pi_side_regression_ps =
      is_midplace ? static_cast<float>(std::clamp(0.18 * d_fo4_ps, 8.0, 20.0)) : 3.0f;
  guard.max_wns_regression_ps = 0.05f;  // tolerate 50fs FP rounding noise without losing real wins
  guard.max_tns_regression_ps =
      is_midplace ? static_cast<float>(std::clamp(0.0015 * abs_tns_ps, 25.0, 400.0)) : 10.0f;
  // Physical utilization ceiling (guard.max_utilization) + continuous barrier price govern area;
  // remove artificial per-cone area-ratio cliff that killed +792ps PO wins on 69%-util chips!
  guard.max_area_ratio = 100.0;

  // Symmetric baseline: evaluate the UNCHANGED original cone under the exact same local sizer
  // (always rolled back) so we only commit topologies that beat sized(O).
  // On large netlists (>= 32k alive insts), keep shadow Osz + candidate ranking strictly on
  // symmetric `kLocalProjection` so whole-chip `kFullIncremental` runs only on winning commit!
  guard.shadow = true;
  guard.shadow_local_only = (session.design().aliveInstCount() >= 32000u);
  const auto orig_sized = phymap::evaluateOriginalConeWithLocalSizing(session, w.cone, guard);
  const auto orig_score = rank(orig_sized.sta_wns_after_ps, orig_sized.cone_po_wns_after_ps,
                               orig_sized.sta_tns_after_ps, orig_sized.mapped_area_um2);

  // Deduplicate exact mapped topologies (master + exact pin/signal wiring + PO drivers)
  // before paying OpenSTA local-sizing cost, preserving distinct topologies with identical
  // master multisets (`astra_physyn.md` P0).
  std::unordered_set<uint64_t> seen_topo_hashes;
  const abc_bridge::AbcWindowCandidate* winner = nullptr;
  Outcome best;
  double best_eff_gain = -std::numeric_limits<double>::infinity();
  for (const auto& point : w.points) {
    uint64_t th = 1469598103934665603ULL;
    mix(th, point.mapped_cone.nodes.size());
    for (const auto& nd : point.mapped_cone.nodes) {
      mix(th, static_cast<uint64_t>(nd.master) + 0x9e3779b97f4a7c15ULL);
      mix(th, nd.input_connections.size());
      for (const auto& ic : nd.input_connections) {
        for (unsigned char ch : ic.first) mix(th, ch);
        mix(th, static_cast<uint64_t>(ic.second) + 1ULL);
      }
    }
    mix(th, point.mapped_cone.output_driver_signals.size());
    for (size_t osig : point.mapped_cone.output_driver_signals) {
      mix(th, static_cast<uint64_t>(osig) + 0x517cc1b727220a95ULL);
    }
    if (!seen_topo_hashes.insert(th).second) continue;

    const auto trial = phymap::evaluateMappedCandidate(session, w.cone, point.mapped_cone, guard);
    ++stats.candidates;
    if (trial.cec_passed) ++stats.cec_passed;

    bool beats_orig_sized = false;
    std::string reject_note = trial.reject_reason;
    double eff_gain = -std::numeric_limits<double>::infinity();
    if (trial.passed_guards) {
      const float d_gwns = trial.sta_wns_after_ps - orig_sized.sta_wns_after_ps;
      const float d_po_wns = (trial.has_cone_po_timing && orig_sized.has_cone_po_timing)
                                 ? (trial.cone_po_wns_after_ps - orig_sized.cone_po_wns_after_ps)
                                 : 0.0f;
      const double d_gtns = trial.sta_tns_after_ps - orig_sized.sta_tns_after_ps;
      const double d_area =
          (trial.mapped_area_um2 - orig_sized.mapped_area_um2) - trial.donor_reclaimed_area_um2;
      const float best_timing_gain = std::max(d_gwns, d_po_wns);
      const double tns_tol_ps = static_cast<double>(guard.max_tns_regression_ps);
      const bool timing_win =
          (d_gwns >= 1.5f && d_gtns >= -tns_tol_ps) ||
          (d_gwns >= -0.5f && d_po_wns >= guard.min_cone_po_gain_ps && d_gtns >= -tns_tol_ps) ||
          (d_gwns >= -0.5f && d_po_wns >= -1.0f && d_gtns >= 10.0 &&
           d_area <= orig_sized.orig_area_um2 * 0.25);
      const bool area_win =
          (d_gwns >= -0.5f && d_po_wns >= -0.5f && d_gtns >= -2.0 && d_area < -1e-4);
      const double net_obj =
          static_cast<double>(best_timing_gain) + 0.005 * std::max(0.0, d_gtns) -
          lambda_area_ps_per_um2 * std::max(0.0, d_area);
      beats_orig_sized = area_win || (timing_win && net_obj > 0.0);
      if (timing_win && !area_win && net_obj <= 0.0) {
        reject_note = "barrier_area_cost";
      } else if (beats_orig_sized && severe_congestion && d_area > 1e-4 &&
                 best_timing_gain < static_cast<float>(d_fo4_ps)) {
        beats_orig_sized = false;
        reject_note = "congestion_area_guard";
      } else if (!beats_orig_sized) {
        reject_note = "beaten_by_sized_orig";
      }
      eff_gain = 1.5 * static_cast<double>(std::max(0.0f, d_gwns)) +
                 static_cast<double>(std::max(0.0f, d_po_wns)) +
                 0.005 * std::max(0.0, d_gtns) -
                 lambda_area_ps_per_um2 * std::max(0.0, d_area);
    }

    const auto score = rank(trial.sta_wns_after_ps, trial.cone_po_wns_after_ps,
                            trial.sta_tns_after_ps, trial.mapped_area_um2);
    std::clog << "[PHASE2-TRIAL] id=" << id << " candidate=" << point.label
              << " cec=" << trial.cec_passed << " resizes=" << trial.local_resizes
              << " orig_sz=" << orig_sized.local_resizes
              << " area=" << trial.orig_area_um2 << "->" << trial.mapped_area_um2
              << "(Osz=" << orig_sized.mapped_area_um2 << ")"
              << " util=" << trial.trial_utilization
              << " wns_ps=" << trial.sta_wns_before_ps << "->" << trial.sta_wns_after_ps
              << "(Osz=" << orig_sized.sta_wns_after_ps << ")"
              << " po_ps=" << trial.cone_po_wns_before_ps << "->" << trial.cone_po_wns_after_ps
              << "(Osz=" << orig_sized.cone_po_wns_after_ps << ")"
              << " tns_ps=" << trial.sta_tns_before_ps << "->" << trial.sta_tns_after_ps
              << " verdict=" << (beats_orig_sized ? "eligible" : reject_note) << "\n";
    if (beats_orig_sized && score > orig_score &&
        (!winner || eff_gain > best_eff_gain + 1e-6 ||
         (std::abs(eff_gain - best_eff_gain) <= 1e-6 &&
          score > rank(best.sta_wns_after_ps, best.cone_po_wns_after_ps,
                       best.sta_tns_after_ps, best.mapped_area_um2)))) {
      winner = &point;
      best = trial;
      best_eff_gain = eff_gain;
      // Early-exit remaining profiles on a decisive clean win so Phase 2 scans more critical cones.
      const float win_po_gain = (trial.has_cone_po_timing && orig_sized.has_cone_po_timing)
                                    ? (trial.cone_po_wns_after_ps - orig_sized.cone_po_wns_after_ps)
                                    : 0.0f;
      const float win_wns_gain = trial.sta_wns_after_ps - orig_sized.sta_wns_after_ps;
      if (win_wns_gain >= static_cast<float>(0.50 * d_fo4_ps) ||
          win_po_gain >= static_cast<float>(1.25 * d_fo4_ps)) {
        break;
      }
    }
  }
  if (!winner) return;
  ++stats.eligible_windows;
  if (trial_only) return;
  guard.shadow = false;
  guard.shadow_local_only = false;
  const auto result = phymap::evaluateMappedCandidate(session, w.cone, winner->mapped_cone, guard);
  if (result.accepted) ++stats.committed;
  std::clog << "[PHASE2-REPLAY] id=" << id << " candidate=" << winner->label
            << " committed=" << result.accepted << " resizes=" << result.local_resizes
            << " po_ps=" << result.cone_po_wns_before_ps << "->" << result.cone_po_wns_after_ps
            << " reason=" << result.reject_reason << "\n";
}

}  // namespace

Phase2Summary runPhase2Resyn(ieco::EcoSession& session, analysis::ParasiticEstimator& parasitics,
                             const LowStackPhysicalLens& lens, const Phase2Options& options,
                             double max_utilization, bool respect_dont_use) {
  if (!lens.valid || !(max_utilization > 0 && max_utilization <= 1) ||
      &parasitics.design() != &session.design() || &parasitics.timing() != &session.timing() ||
      (parasitics.source() != analysis::ParasiticsSrc::kPlacement &&
       parasitics.source() != analysis::ParasiticsSrc::kGlobalRouting) ||
      session.timing().activeBackend() != ieco::TimingBackendKind::kOpenSta)
    throw std::invalid_argument("Phase 2 requires a valid snapshot, chip limit and live OpenSTA placement/GR RC");
  Guard guard;
  guard.parasitics = &parasitics;
  guard.max_utilization = max_utilization;
  guard.max_wns_regression_ps = 0;
  guard.require_improvement = true;
  Phase2Summary stats;
  const auto t_phase2_start = std::chrono::steady_clock::now();
  const auto ts_before = session.timing().trialEvalStats();
  session.timing().updateIncremental();
  session.timing().ensureRequiredsReady();
  const auto wave0_pre_gm = session.timing().globalMetrics();
  stats.utilization_before = analysis::computePlaceableUtilization(session.design());
  CellCandidates candidates;
  candidates.build(session.design(), session.timing(), respect_dont_use);
  analysis::PhysicalFieldPort field;
  field.buildFromDesign(session.design(), 32, 32);
  // Pre-sample live ExactEgr congestion onto a fast 32x32 grid ONCE so inner-loop
  // PhyMap candidate evaluations are O(1) bilinear table lookups instead of ExactEgr calls.
  if (auto* rv = parasitics.routing(); rv && rv->isAttached()) {
    const auto box =
        session.design().coreBox().valid() ? session.design().coreBox() : session.design().dieBox();
    if (box.valid()) {
      constexpr uint32_t kGrid = 32;
      std::vector<float> ovf_grid(static_cast<size_t>(kGrid) * kGrid, 0.0f);
      const double bw = static_cast<double>(box.width()) / kGrid;
      const double bh = static_cast<double>(box.height()) / kGrid;
      for (uint32_t by = 0; by < kGrid; ++by) {
        const int32_t cy = static_cast<int32_t>(box.yl + (by + 0.5) * bh);
        for (uint32_t bx = 0; bx < kGrid; ++bx) {
          const int32_t cx = static_cast<int32_t>(box.xl + (bx + 0.5) * bw);
          ovf_grid[static_cast<size_t>(by) * kGrid + bx] =
              std::max(0.0f, rv->congestionOverflowAt({cx, cy}));
        }
      }
      field.setCongestionGrid(box, kGrid, kGrid, ovf_grid);
    }
  }
  const auto scale = analysis::TechDesignScale::calibrate(session.design(), session.timing());
  auto windows =
      collectWindows(session, lens, candidates, options.max_cones, guard.max_internal_fanout, stats);
  guard.shadow = options.shadow;
  // Generate on demand. Disjoint sets of gates can share nets, so a commit
  // can invalidate even the next window's original arrival and required times.
  // Online diminishing-returns stationarity inside Wave 0 (when live PhySyn
  // scans >10 cones) + epoch-keyed worklist caching so flat-slack walls converge cleanly without
  // wall-clock caps while keeping shadow/contract runs 100% intact.
  const double wave0_d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));
  DynamicWorklistCache worklist_cache;
  bool wave0_stationary = false;
  uint32_t commits_since_field_refresh = 0;
  size_t wave0_visited = 0;
  auto process = [&](auto&& generate, bool enable_online_stationarity) {
    InWaveStationarityTracker wave0_stat;
    if (enable_online_stationarity) {
      const auto init_gm0 = session.timing().globalMetrics();
      const double w0 = std::isfinite(init_gm0.setup_wns) ? static_cast<double>(init_gm0.setup_wns) : 0.0;
      const double t0 = std::isfinite(init_gm0.setup_tns) ? static_cast<double>(init_gm0.setup_tns) : 0.0;
      wave0_stat.reset(w0, t0, wave0_d_fo4);
    }
    for (size_t i = 0; i < windows.size(); ++i) {
      if (!guard.shadow && stats.committed > 0u &&
          analysis::computePlaceableUtilization(session.design()) >= max_utilization) {
        break;
      }
      wave0_visited = i + 1u;
      auto& w = windows[i];
      uint64_t current = 0;
      if (stats.committed) {
        session.timing().ensureRequiredsReady();
        if (!captureBoundary(session.design(), session.timing(), w.cone, current)) {
          ++stats.missing_boundary;
          std::clog << "[PHASE2-STALE] id=" << i << "\n";
          continue;
        }
        ++stats.refreshed;
      }
      const uint64_t pre_csig =
          enable_online_stationarity
              ? computeConeStateSig(session.design(), session.timing(), &field, w.cone)
              : 0ULL;
      const uint32_t prev_committed = stats.committed;
      generate(w, i);
      if (w.points.empty()) std::clog << "[PHASE2-EMPTY] id=" << i << "\n";
      selectAndCommit(session, w, i, guard, candidates, field, scale, respect_dont_use, stats);
      w.points.clear();
      const bool did_commit = (stats.committed > prev_committed);
      if (did_commit) {
        if (++commits_since_field_refresh >= 16u) {
          field.buildFromDesign(session.design(), 32, 32);
          commits_since_field_refresh = 0;
        }
      } else if (enable_online_stationarity) {
        worklist_cache.exhausted_cone_sigs.insert(pre_csig);
        for (ieco::InstId ci : w.cone.cone_insts) {
          if (session.design().isInstAlive(ci)) {
            worklist_cache.exhausted_seeds[ci] =
                computeSeedStateKey(session.design(), session.timing(), &field, ci);
          }
        }
      }
      if (enable_online_stationarity) {
        const auto cur_gm = session.timing().globalMetrics();
        const double cw = std::isfinite(cur_gm.setup_wns) ? static_cast<double>(cur_gm.setup_wns) : 0.0;
        const double ct = std::isfinite(cur_gm.setup_tns) ? static_cast<double>(cur_gm.setup_tns) : 0.0;
        if (wave0_stat.recordAndShouldStop(did_commit, cw, ct)) {
          wave0_stationary = true;
          break;
        }
      }
    }
  };
  std::string_view engine;
  switch (options.engine) {
    case Phase2Engine::kSkip:
      engine = "skip";
      break;
    case Phase2Engine::kAbc:
      engine = "abc";
      process(abcGenerator(session, guard, respect_dont_use), /*enable_online_stationarity=*/false);
      stats.waves = 1u;
      break;
    case Phase2Engine::kPhySyn: {
      engine = "physyn";
      const bool enable_abc_choices =
          !options.shadow && (options.max_cones == 0u || options.max_cones >= 16u);
      auto gen = phySynGenerator(session, guard, field, respect_dont_use, enable_abc_choices);
      const bool enable_wave0_stat =
          !guard.shadow && windows.size() > 10u && stats.utilization_before < max_utilization;
      process(gen, enable_wave0_stat);
      stats.waves = 1u;

      // Dynamic multi-wave cone re-extraction over the tight WNS-binding frontier:
      // skip redundant Wave 1 if Wave 0 already reached zero-commit stationarity on the frontier,
      // or if a large netlist (>= 200k insts) saw negligible Wave 0 global WNS/TNS progress.
      const size_t alive_insts_p2 = session.design().aliveInstCount();
      bool wave0_low_gain_large = false;
      if (alive_insts_p2 >= 200000u && stats.committed > 0u) {
        const auto w0_post_gm = session.timing().globalMetrics();
        const double d_w0 = static_cast<double>(w0_post_gm.setup_wns - wave0_pre_gm.setup_wns);
        const double d_t0 = static_cast<double>(w0_post_gm.setup_tns - wave0_pre_gm.setup_tns);
        const double abs_w0 = std::isfinite(wave0_pre_gm.setup_wns)
                                  ? std::abs(static_cast<double>(wave0_pre_gm.setup_wns))
                                  : 0.0;
        const double abs_t0 = std::isfinite(wave0_pre_gm.setup_tns)
                                  ? std::abs(static_cast<double>(wave0_pre_gm.setup_tns))
                                  : 0.0;
        wave0_low_gain_large =
            isDynamicPhySynWaveLowGain(d_w0, d_t0, abs_w0, abs_t0, wave0_d_fo4);
      }
      const bool run_dynamic_waves =
          !options.shadow && (options.max_cones == 0u || options.max_cones >= 16u) &&
          max_utilization > 0.10 && stats.utilization_before < max_utilization &&
          alive_insts_p2 >= 64u &&
          !(wave0_stationary && stats.committed == 0u) &&
          !wave0_low_gain_large;
      if (run_dynamic_waves) {
        const double d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));
        const double placeable_um2 = analysis::computePlaceableAreaUm2(session.design());
        const uint32_t max_dyn_waves =
            (alive_insts_p2 >= 300000u) ? 1u
                                        : ((alive_insts_p2 >= 100000u)
                                               ? 2u
                                               : std::numeric_limits<uint32_t>::max());
        const uint32_t dyn_cone_cap =
            (alive_insts_p2 >= 100000u)
                ? std::max<uint32_t>(16u, options.max_cones > 0u ? options.max_cones : 32u)
                : 0u;
        std::unordered_set<ieco::InstId> tried_reclaim;
        uint32_t low_gain_waves = 0u;
        uint32_t dyn_wave_idx = 0u;
        size_t global_win_id = wave0_visited;
        for (; dyn_wave_idx < max_dyn_waves; ++dyn_wave_idx) {
          session.timing().updateIncremental();
          session.timing().ensureRequiredsReady();
          const auto pre_gm = session.timing().globalMetrics();
          if (!std::isfinite(pre_gm.setup_wns) || pre_gm.setup_wns >= -25e-12f) break;

          double cur_util = analysis::computePlaceableUtilization(session.design());
          const double pre_cts_headroom =
              std::max(0.0, (max_utilization - 0.10) - stats.utilization_before);
          const double dyn_util_delta_cap =
              std::min(0.035, std::max(0.003, 0.25 * pre_cts_headroom));
          if ((cur_util - stats.utilization_before > dyn_util_delta_cap ||
               cur_util >= max_utilization - 0.015) &&
              placeable_um2 > 1.0) {
            const double target_um2 = std::max(10.0, 0.006 * placeable_um2);
            const auto [r_cnt, r_um2] = reclaimNonCriticalArea(
                session, parasitics, /*abacus=*/nullptr, candidates, scale, respect_dont_use,
                /*check_hold=*/false, 0.0f, target_um2, tried_reclaim);
            stats.reclaimed_insts += r_cnt;
            stats.reclaimed_area_um2 += r_um2;
            cur_util = analysis::computePlaceableUtilization(session.design());
          }
          if (cur_util - stats.utilization_before > dyn_util_delta_cap) break;
          if (cur_util >= max_utilization - 0.003) break;

          field.buildFromDesign(session.design(), 32, 32);
          // Tight d_fo4-anchored WNS frontier + epoch-keyed worklist cache +
          // online in-wave stationarity (zero wall-clock caps, never explodes on flat-slack walls).
          const float mp_band_frac = 0.08f;
          auto dyn_wins = collectDynamicCriticalWindows(
              session, candidates, &field, dyn_cone_cap, guard.max_internal_fanout,
              /*max_fanin_hops=*/5u, /*max_cone_insts=*/32u, /*max_pi_count=*/20u, worklist_cache,
              stats, d_fo4, mp_band_frac);
          if (dyn_wins.empty()) break;

          ++stats.waves;
          const uint32_t commits_before = stats.committed;
          InWaveStationarityTracker wave_stat;
          wave_stat.reset(static_cast<double>(pre_gm.setup_wns),
                          std::isfinite(pre_gm.setup_tns) ? static_cast<double>(pre_gm.setup_tns) : 0.0,
                          d_fo4);
          for (size_t wi = 0; wi < dyn_wins.size(); ++wi) {
            const double live_util = analysis::computePlaceableUtilization(session.design());
            if (live_util >= max_utilization - 0.001 ||
                live_util - stats.utilization_before > dyn_util_delta_cap + 0.005) {
              break;
            }
            auto& w = dyn_wins[wi];
            uint64_t current = 0;
            if (stats.committed > commits_before) {
              session.timing().ensureRequiredsReady();
              if (!captureBoundary(session.design(), session.timing(), w.cone, current)) {
                ++stats.missing_boundary;
                continue;
              }
              ++stats.refreshed;
              const auto live_gm = session.timing().globalMetrics();
              if (std::isfinite(live_gm.setup_wns) && live_gm.setup_wns < -25e-12f) {
                const double live_bw = computeTightPhySynSlackBandS(
                    std::abs(static_cast<double>(live_gm.setup_wns)), d_fo4, mp_band_frac);
                const float live_band =
                    std::min(-10e-12f, live_gm.setup_wns + static_cast<float>(live_bw));
                const float cone_po_wns =
                    measureConePoWorstSlackS(session.design(), session.timing(), w.cone);
                if (std::isfinite(cone_po_wns) && cone_po_wns > live_band) continue;
              }
            }
            const uint64_t pre_csig =
                computeConeStateSig(session.design(), session.timing(), &field, w.cone);
            if (worklist_cache.exhausted_cone_sigs.count(pre_csig)) continue;
            ++stats.windows;
            const uint32_t prev_c = stats.committed;
            gen(w, global_win_id);
            selectAndCommit(session, w, global_win_id, guard, candidates, field, scale,
                            respect_dont_use, stats);
            ++global_win_id;
            w.points.clear();
            const bool did_commit = (stats.committed > prev_c);
            if (!did_commit) {
              worklist_cache.exhausted_cone_sigs.insert(pre_csig);
              for (ieco::InstId ci : w.cone.cone_insts) {
                if (session.design().isInstAlive(ci)) {
                  worklist_cache.exhausted_seeds[ci] =
                      computeSeedStateKey(session.design(), session.timing(), &field, ci);
                }
              }
            }
            const auto cur_gm = session.timing().globalMetrics();
            const double cw = std::isfinite(cur_gm.setup_wns) ? static_cast<double>(cur_gm.setup_wns) : 0.0;
            const double ct = std::isfinite(cur_gm.setup_tns) ? static_cast<double>(cur_gm.setup_tns) : 0.0;
            if (wave_stat.recordAndShouldStop(did_commit, cw, ct)) break;
          }
          if (stats.committed == commits_before) break;

          session.timing().updateIncremental();
          const auto post_gm = session.timing().globalMetrics();
          const double d_wns = static_cast<double>(post_gm.setup_wns - pre_gm.setup_wns);
          const double d_tns = static_cast<double>(post_gm.setup_tns - pre_gm.setup_tns);
          const double abs_pre_wns = std::isfinite(pre_gm.setup_wns)
                                         ? std::abs(static_cast<double>(pre_gm.setup_wns))
                                         : 0.0;
          const double abs_pre_tns = std::isfinite(pre_gm.setup_tns)
                                         ? std::abs(static_cast<double>(pre_gm.setup_tns))
                                         : 0.0;
          if (isDynamicPhySynWaveLowGain(d_wns, d_tns, abs_pre_wns, abs_pre_tns, d_fo4)) {
            if (++low_gain_waves >= 2u) break;
          } else {
            low_gain_waves = 0u;
          }
        }
      }
      break;
    }
    default:
      throw std::invalid_argument("missing Phase 2 engine");
  }
  stats.utilization_after = analysis::computePlaceableUtilization(session.design());
  const double phase2_resyn_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_phase2_start).count();
  const auto ts_after = session.timing().trialEvalStats();
  std::clog << "[PHASE2] engine=" << engine << " manifest=" << stats.manifest
            << " waves=" << stats.waves << " windows=" << stats.windows
            << " missing_boundary=" << stats.missing_boundary
            << " hit_limit=" << stats.hit_limit << " candidates=" << stats.candidates
            << " cec_passed=" << stats.cec_passed << " committed=" << stats.committed
            << " reclaimed=" << stats.reclaimed_insts << "(" << stats.reclaimed_area_um2 << "um2)"
            << " shadow=" << options.shadow << " refreshed=" << stats.refreshed
            << " eligible_windows=" << stats.eligible_windows
            << " util=" << stats.utilization_before << "->" << stats.utilization_after
            << " max_util=" << max_utilization
            << " resyn_s=" << phase2_resyn_s
            << " local_trials=" << (ts_after.local_trials - ts_before.local_trials)
            << " full_trials=" << (ts_after.explicit_full_trials - ts_before.explicit_full_trials)
            << " fb_full=" << (ts_after.fallback_full_trials - ts_before.fallback_full_trials)
            << "\n";
  return stats;
}

double computeTightPhySynSlackBandS(double abs_wns_s, double d_fo4_s,
                                    float requested_band_frac) {
  const double fo4 = std::max(5e-12, d_fo4_s);
  const double wns_mag = std::max(0.0, abs_wns_s);
  const double frac = std::clamp(static_cast<double>(requested_band_frac), 0.04, 0.15);
  // Realizable single-cone improvement is bounded by ~1.25..2.5*d_fo4. Never widen past 30-35%
  // of |WNS| on near-closure designs (so WNS=-130ps with 55ps FO4 does not swallow the whole chip)
  // nor past 2.5*d_fo4 on deep-WNS multipliers, while keeping the binding WNS frontier active.
  const double floor_band = std::max(5e-12, 0.20 * fo4);
  const double tight_min = std::max(floor_band, std::min(1.25 * fo4, 0.28 * wns_mag));
  const double tight_max = std::max(tight_min, std::min(2.50 * fo4, 0.35 * wns_mag));
  return std::clamp(frac * wns_mag, tight_min, tight_max);
}

bool isDynamicPhySynWaveLowGain(double d_wns_s, double d_tns_s, double abs_pre_wns_s,
                                double abs_pre_tns_s, double d_fo4_s) {
  const double fo4 = std::max(5e-12, d_fo4_s);
  const double wns_floor = std::max(0.01 * std::max(0.0, abs_pre_wns_s), 0.10 * fo4);
  const double tns_floor = std::max(0.015 * std::max(0.0, abs_pre_tns_s), 0.10 * fo4);
  return (d_wns_s < wns_floor) && (d_tns_s < tns_floor);
}

Phase2Summary runDynamicMultiGatePhySyn(analysis::LocalConeEvaluator& eval,
                                        const analysis::TechDesignScale& scale,
                                        const CellCandidates& candidates,
                                        const DynamicPhySynOptions& opts) {
  Phase2Summary stats;
  auto& session = eval.session();
  auto& design = eval.design();
  auto& timing = eval.timing();
  auto& parasitics = eval.parasitics();
  if (!design.isAttached() || !timing.isAttached() ||
      timing.activeBackend() != ieco::TimingBackendKind::kOpenSta ||
      !(opts.max_utilization > 0.0 && opts.max_utilization <= 1.0)) {
    return stats;
  }

  timing.updateIncremental();
  timing.ensureRequiredsReady();
  stats.utilization_before = analysis::computePlaceableUtilization(design);
  stats.utilization_after = stats.utilization_before;
  const auto init_gm = timing.globalMetrics();
  if (!std::isfinite(init_gm.setup_wns) || init_gm.setup_wns >= -20e-12f) return stats;

  analysis::PhysicalFieldPort local_field;
  const analysis::PhysicalFieldPort* field_ptr = opts.field_port;
  if (!field_ptr) {
    local_field.buildFromDesign(design, 32, 32);
    if (auto* rv = parasitics.routing(); rv && rv->isAttached()) {
      const auto box = design.coreBox().valid() ? design.coreBox() : design.dieBox();
      if (box.valid()) {
        constexpr uint32_t kGrid = 32;
        std::vector<float> ovf_grid(static_cast<size_t>(kGrid) * kGrid, 0.0f);
        const double bw = static_cast<double>(box.width()) / kGrid;
        const double bh = static_cast<double>(box.height()) / kGrid;
        for (uint32_t by = 0; by < kGrid; ++by) {
          const int32_t cy = static_cast<int32_t>(box.yl + (by + 0.5) * bh);
          for (uint32_t bx = 0; bx < kGrid; ++bx) {
            const int32_t cx = static_cast<int32_t>(box.xl + (bx + 0.5) * bw);
            ovf_grid[static_cast<size_t>(by) * kGrid + bx] =
                std::max(0.0f, rv->congestionOverflowAt({cx, cy}));
          }
        }
        local_field.setCongestionGrid(box, kGrid, kGrid, ovf_grid);
      }
    }
    field_ptr = &local_field;
  }

  Guard guard;
  guard.parasitics = &parasitics;
  guard.max_utilization = opts.max_utilization;
  guard.max_wns_regression_ps = 0.05f;
  guard.require_improvement = true;
  guard.shadow = false;
  guard.abacus = (eval.abacus() && eval.abacus()->active()) ? eval.abacus() : nullptr;
  guard.max_abacus_disp_rows = opts.max_abacus_disp_rows;
  guard.max_local_density = opts.max_local_density;
  guard.check_hold = opts.check_hold;
  guard.hold_margin_s = opts.hold_margin_s;
  guard.enable_paired_local_reclaim = opts.enable_self_funding_reclaim;
  guard.protect_hfn_repeaters = false;
  guard.allow_branch_aware_repeaters = true;

  auto gen = phySynGenerator(session, guard, *field_ptr, opts.respect_dont_use,
                             opts.enable_abc_choices);

  const double d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));
  const double placeable_um2 = analysis::computePlaceableAreaUm2(design);
  const uint32_t eff_max_waves =
      (opts.max_waves == 0u) ? std::numeric_limits<uint32_t>::max() : opts.max_waves;
  DynamicWorklistCache worklist_cache;
  std::unordered_set<ieco::InstId> tried_reclaim;
  size_t global_win_id = 0u;

  for (uint32_t wave = 0u; wave < eff_max_waves; ++wave) {
    timing.updateIncremental();
    timing.ensureRequiredsReady();
    const auto pre_gm = timing.globalMetrics();
    if (!std::isfinite(pre_gm.setup_wns) || pre_gm.setup_wns >= -20e-12f) break;

    double cur_util = analysis::computePlaceableUtilization(design);
    if (opts.enable_self_funding_reclaim && cur_util >= opts.max_utilization - 0.015 &&
        placeable_um2 > 1.0) {
      const double deficit_um2 =
          std::max(0.0, (cur_util - (opts.max_utilization - 0.004)) * placeable_um2);
      const double target_um2 = std::max({10.0, 0.006 * placeable_um2, deficit_um2});
      const auto [r_cnt, r_um2] = reclaimNonCriticalArea(
          session, parasitics, guard.abacus, candidates, scale, opts.respect_dont_use,
          opts.check_hold, opts.hold_margin_s, target_um2, tried_reclaim);
      stats.reclaimed_insts += r_cnt;
      stats.reclaimed_area_um2 += r_um2;
      cur_util = analysis::computePlaceableUtilization(design);
    }
    if (cur_util >= opts.max_utilization - 0.0005) break;

    const uint32_t eff_cones_per_wave = opts.max_cones_per_wave;  // 0 => tight WNS-binding frontier
    const float eff_band_frac = (opts.slack_band_fraction > 0.0f) ? opts.slack_band_fraction : 0.08f;
    auto dyn_wins = collectDynamicCriticalWindows(
        session, candidates, field_ptr, eff_cones_per_wave, guard.max_internal_fanout,
        opts.max_fanin_hops, opts.max_cone_insts, opts.max_pi_count, worklist_cache, stats, d_fo4,
        eff_band_frac);
    if (dyn_wins.empty()) break;

    ++stats.waves;
    const uint32_t commits_before = stats.committed;
    InWaveStationarityTracker wave_stat;
    wave_stat.reset(static_cast<double>(pre_gm.setup_wns),
                    std::isfinite(pre_gm.setup_tns) ? static_cast<double>(pre_gm.setup_tns) : 0.0,
                    d_fo4);
    for (size_t wi = 0; wi < dyn_wins.size(); ++wi) {
      if (analysis::computePlaceableUtilization(design) >= opts.max_utilization - 0.0005) break;
      auto& w = dyn_wins[wi];
      uint64_t current = 0;
      if (stats.committed > commits_before) {
        timing.ensureRequiredsReady();
        if (!captureBoundary(design, timing, w.cone, current)) {
          ++stats.missing_boundary;
          continue;
        }
        ++stats.refreshed;
        // Skip cones whose refreshed worst PO slack has already moved outside the tight live WNS band.
        const auto live_gm = timing.globalMetrics();
        if (std::isfinite(live_gm.setup_wns) && live_gm.setup_wns < -20e-12f) {
          const double live_bw = computeTightPhySynSlackBandS(
              std::abs(static_cast<double>(live_gm.setup_wns)), d_fo4, eff_band_frac);
          const float live_band =
              std::min(-10e-12f, live_gm.setup_wns + static_cast<float>(live_bw));
          const float cone_po_wns = measureConePoWorstSlackS(design, timing, w.cone);
          if (std::isfinite(cone_po_wns) && cone_po_wns > live_band) continue;
        }
      }
      const uint64_t pre_csig = computeConeStateSig(design, timing, field_ptr, w.cone);
      if (worklist_cache.exhausted_cone_sigs.count(pre_csig)) continue;
      ++stats.windows;
      const uint32_t prev_c = stats.committed;
      gen(w, global_win_id);
      selectAndCommit(session, w, global_win_id, guard, candidates, *field_ptr, scale,
                      opts.respect_dont_use, stats);
      ++global_win_id;
      w.points.clear();
      const bool did_commit = (stats.committed > prev_c);
      if (!did_commit) {
        worklist_cache.exhausted_cone_sigs.insert(pre_csig);
        for (ieco::InstId ci : w.cone.cone_insts) {
          if (design.isInstAlive(ci)) {
            worklist_cache.exhausted_seeds[ci] =
                computeSeedStateKey(design, timing, field_ptr, ci);
          }
        }
      }
      const auto cur_gm = timing.globalMetrics();
      const double cw = std::isfinite(cur_gm.setup_wns) ? static_cast<double>(cur_gm.setup_wns) : 0.0;
      const double ct = std::isfinite(cur_gm.setup_tns) ? static_cast<double>(cur_gm.setup_tns) : 0.0;
      if (wave_stat.recordAndShouldStop(did_commit, cw, ct)) break;
    }
    if (stats.committed == commits_before) break;

    timing.updateIncremental();
    const auto post_gm = timing.globalMetrics();
    const double d_wns = static_cast<double>(post_gm.setup_wns - pre_gm.setup_wns);
    const double d_tns = static_cast<double>(post_gm.setup_tns - pre_gm.setup_tns);
    const double abs_pre_wns = std::isfinite(pre_gm.setup_wns)
                                   ? std::abs(static_cast<double>(pre_gm.setup_wns))
                                   : 0.0;
    const double abs_pre_tns = std::isfinite(pre_gm.setup_tns)
                                   ? std::abs(static_cast<double>(pre_gm.setup_tns))
                                   : 0.0;
    // Scale-invariant convergence: stop immediately when a wave's fractional WNS & TNS
    // improvement both drop below the relative noise floor.
    if (isDynamicPhySynWaveLowGain(d_wns, d_tns, abs_pre_wns, abs_pre_tns, d_fo4)) break;
  }

  timing.updateIncremental();
  stats.utilization_after = analysis::computePlaceableUtilization(design);
  const auto fin_gm = timing.globalMetrics();
  std::clog << "[DYNAMIC-PHYSYN] waves=" << stats.waves << " windows=" << stats.windows
            << " cands=" << stats.candidates << " cec=" << stats.cec_passed
            << " committed=" << stats.committed << " reclaimed=" << stats.reclaimed_insts << "("
            << stats.reclaimed_area_um2 << "um2)"
            << " wns=" << (init_gm.setup_wns * 1e12f) << "->" << (fin_gm.setup_wns * 1e12f) << "ps"
            << " tns=" << (init_gm.setup_tns * 1e9f) << "->" << (fin_gm.setup_tns * 1e9f) << "ns"
            << " util=" << (stats.utilization_before * 100.0) << "%->"
            << (stats.utilization_after * 100.0) << "% hold=" << opts.check_hold << "\n";
  return stats;
}

}  // namespace ecc_placeopt::opt
