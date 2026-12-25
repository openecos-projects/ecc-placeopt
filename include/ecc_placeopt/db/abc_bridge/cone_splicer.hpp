// SPDX-License-Identifier: Apache-2.0
// In-memory ABC cone resynthesis, delay-oriented mapping (`map -D`, never `-A`),
// formal equivalence check (`Abc_NtkDarCec`), and transactional splicing back
// into ieco::DesignView via DesignView::replaceCone().
#pragma once

#include <cstdint>
#include <string>

#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::abc_bridge {

struct ConeResynOptions {
  /// Target delay in picoseconds for ABC `map -D <ps>` (<= 0 => auto delay-optimal `map`).
  /// Note: explicitly NEVER uses `map -A` (PR #600 fix).
  double target_delay_ps = 0.0;
  /// Run formal combinational equivalence check (Abc_NtkDarCec) before accepting.
  bool verify_cec = true;
  /// Maximum allowed physical area ratio (new_area / orig_area) for acceptance.
  double max_area_ratio = 1.25;
  /// Name prefix for newly synthesized instances and internal nets.
  std::string name_prefix = "abc_rsyn";
};

struct ConeResynResult {
  bool success = false;
  bool cec_passed = false;
  uint32_t orig_gate_count = 0;
  uint32_t mapped_gate_count = 0;
  double orig_area_um2 = 0.0;
  double mapped_area_um2 = 0.0;
  double orig_delay_ps = 0.0;
  double mapped_delay_ps = 0.0;
  double effective_gain_pct = 0.0;
  double raw_arrival_gain_pct = 0.0;
  double pareto_score = -1e18;
  bool used_scl = false;
  double util_before = 0.0;
  double util_after = 0.0;
  std::string pareto_pick;
  ieco::MappedCone mapped_cone;
  std::string message;
};

struct ConeParetoOptions {
  bool verify_cec = true;
  double max_utilization = 0.88;
  double high_gain_util_ceiling = 0.88;
  double max_util_delta = 0.08;
  double area_delay_weight = 1.5;
  double min_delay_gain_pct = 2.0;
  double max_gate_expansion_ratio = 1.35;
  /// When > 0 together with `chip_alive_insts`, caps whole-chip net added instances to
  /// `max_chip_gate_growth_ratio * chip_alive_insts` (or `area_shrink_chip_gate_growth_ratio`
  /// when the candidate shrinks net physical utilization by at least 1%).
  uint32_t chip_alive_insts = 0;
  double max_chip_gate_growth_ratio = 0.0;
  double area_shrink_chip_gate_growth_ratio = 0.0;
  /// Conservative physical area reserve (um^2) for swallowed HFN/DRV repeaters that
  /// post-resyn midplace will rebuild; included in Pareto `util_after` & `util_delta`.
  double rebuild_area_reserve_um2 = 0.0;
  double existing_cell_area_um2 = 0.0;
  double core_area_um2 = 0.0;
  std::string name_prefix = "abc_rsyn";
  /// Optional native ABC SC_Lib handles (built via buildSclLibFromIeco) for exact PR #600
  /// 2D NLDM resynthesis (`Abc_SclInstallGenlib` + `buffer -c` + `upsize` + `Abc_SclManStart`).
  const BuiltSclLib* extract_scl = nullptr;
  const BuiltSclLib* map_scl = nullptr;
};

/// Run in-memory ABC resynthesis + technology mapping + formal CEC on `cone`
/// using the provided `genlib`. Returns an `ieco::MappedCone` ready for
/// `spliceConeIntoDesign()`.
ConeResynResult resynthesizeCone(const ieco::DesignView& design,
                                 const ieco::TimingView& timing,
                                 const BuiltGenlib& genlib,
                                 const ExtractedCone& cone,
                                 const ConeResynOptions& opts = {});

/// PR #600 whole-cone Pareto ABC resynthesis: deep AIG depth/SOP balancing
/// (`balance/rewrite/refactor/if -g -K 6`) + multi-point delay-area Pareto
/// sweep (`min-delay`, `bal-6%`, `bal-12%`, `bal-22%`, `area-only`, never `-A`)
/// scored by `gain_pct - area_delay_weight * max(0, 100 * dutil)` + formal CEC
/// (`Abc_NtkDarCec`) + spatially coherent fanin-barycenter gate placement.
ConeResynResult resynthesizeConePareto(const ieco::DesignView& design,
                                       const ieco::TimingView& timing,
                                       const BuiltGenlib& genlib,
                                       const ExtractedCone& cone,
                                       const ConeParetoOptions& opts = {});

/// Splice a formally verified `ieco::MappedCone` back into `ieco::DesignView`
/// using `DesignView::replaceCone()`. Participates in any active `EcoTransaction`.
ieco::ConeEdit spliceConeIntoDesign(ieco::DesignView& design,
                                    const ExtractedCone& cone,
                                    const ieco::MappedCone& mapped_cone);

/// Independent post-splice formal equivalence verification (P0-A / Contract S1):
/// Reconstructs an AIG directly from the live `DesignView` subcircuit spanning `live_insts`
/// between the exact original `(pi_nets, po_nets)` boundary and proves equivalence against
/// `golden_aig` (built pre-splice via `extractConeToAbcAigLocked`) on disposable duplicates
/// so neither network can be reordered by `Abc_NtkCompareSignals`.
/// Caller MUST hold `abcGlobalMutex()` when passing a non-null `golden_aig`.
bool verifyLiveSubcircuitEquivalenceLocked(const ieco::DesignView& design,
                                           const ieco::TimingView& timing,
                                           std::span<const ieco::NetId> pi_nets,
                                           std::span<const ieco::NetId> po_nets,
                                           std::span<const ieco::InstId> live_insts,
                                           abc::Abc_Ntk_t* golden_aig,
                                           std::string* err_out = nullptr);

// Scope is internal identity buffers only. Boundary adapters and the
// branches that split four or more loads must survive the physical splice.
constexpr bool stripInternalBuffer(bool interface_input, bool interface_output, size_t sinks) {
  return !interface_input && !interface_output && sinks < 4;
}

struct AbcWindowCandidate {
  std::string label;
  double orig_delay_ps = 0.0;
  double mapper_delay_ps = 0.0;
  double est_delay_gain_pct = 0.0;
  double logic_span_ps = 0.0;
  uint32_t mapped_gate_count = 0;
  uint32_t retained_gate_count = 0;
  double mapped_area_um2 = 0.0;
  ieco::MappedCone mapped_cone;
};

struct DeepParetoGenOptions {
  bool strip_internal_buffers = false;  // Module B only, A2 retains every mapped gate.
  bool recover_area = false;
  double and_gate_delay_ps = 20.0;
  std::vector<double> scl_relax_ratios = {0.06, 0.12, 0.22, 0.35};
  bool include_min_delay = true;
  bool include_area_only = true;
  double max_utilization = 0.88;
  double existing_cell_area_um2 = 0.0;
  double core_area_um2 = 0.0;
  uint32_t max_post_map_gates = 0;  // 0 => unlimited
  double max_gate_expansion_ratio = 1.65;
  /// v2.0 §4.3 / R04: When true, any ABC `topo/buffer/upsize/dnsize` failure rejects the
  /// recipe point cleanly rather than silently restoring `mapped_backup` and pretending success.
  bool strict_no_cmd_fallback = false;
};

/// Generate physical-arrival-biased ABC resynthesis candidates (e.g. win-fast + win-bal,
/// or 6-point Pareto sweep for Module B) using exact mapper-domain `Map_TimeComputeArrivalMax()`,
/// optimizable logic span `D_span = min(D_0, max(0, D_min - A_max))`, immutable fixed-width
/// `BoundaryManifest`, and disposable-duplicate `Abc_NtkDarCec`.
/// When `out_golden_aig` is non-null, stores the pre-splice golden AIG pointer there (caller
/// must delete via `deleteAbcNtkLocked` under `abcGlobalMutex()`).
std::vector<AbcWindowCandidate> generateAbcWindowCandidates(
    const ieco::DesignView& design, const ieco::TimingView& timing, const BuiltGenlib& genlib,
    const ExtractedCone& cone, double and_gate_delay_ps,
    const std::vector<double>& d_span_relax_ratios, bool include_area_only,
    uint32_t max_post_map_gates, const std::string& name_prefix,
    abc::Abc_Ntk_t** out_golden_aig = nullptr);

/// Deep PR #600-grade Pareto candidate generator decoupled from acceptance:
/// Runs `resyn2` + 2x SOP balancing (`if -g -K 6; strash`) + `dch -f` + native 2D NLDM `BuiltSclLib`
/// (`map -D ... -> topo -> buffer -c -> upsize [-D target] -> topo`) across min-delay / bal-6/12/22/35% /
/// area points (falling back to arrival-aware MIO when `map_scl` is unavailable).
/// Deduplicates by exact structural fingerprint, verifies every candidate via disposable-duplicate
/// `Abc_NtkDarCec` + immutable `BoundaryManifest`, and ranks diverse compact balanced winners FIRST!
std::vector<AbcWindowCandidate> generateAbcDeepParetoCandidates(
    const ieco::DesignView& design, const ieco::TimingView& timing, const BuiltGenlib& genlib,
    const BuiltSclLib* map_scl, const BuiltSclLib* extract_scl, const ExtractedCone& cone,
    const DeepParetoGenOptions& opts, const std::string& name_prefix,
    abc::Abc_Ntk_t** out_golden_aig = nullptr);

}  // namespace ecc_placeopt::abc_bridge
