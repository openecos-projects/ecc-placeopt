// SPDX-License-Identifier: Apache-2.0
// 3-Pass Physically-Aware 2D NLDM + Wire RC + Required-Time Standard-Cell Mapper.
//
// Pass 1: NLDM + Elmore wire RC timing pass -> PO-anchored required times.
// Pass 2: Slack-constrained AreaFlow + Wirelength [+ optional Congestion] pass.
// Pass 3: Exact cover materialization + 2-3 rounds of load-coupled sizing/VT &
//         local exact-area cut refinement.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "ecc_placeopt/opt/phymap/phymap_aig.hpp"
#include "ecc_placeopt/opt/phymap/phymap_library.hpp"
#include "ieco/design_view.hpp"

namespace ecc_placeopt::phymap {

/// Optional congestion callback (MVP 2 hook): returns non-negative congestion penalty
/// for a wire segment from (x0_um, y0_um) to (x1_um, y1_um).
using CongestionCostFn = std::function<float(float x0_um, float y0_um, float x1_um, float y1_um)>;

/// Segment wire RC (fF, kOhm) returned by live 3D CapTable or scalar RC fallback.
struct SegmentWireRc {
  float cap_ff = 0.0f;
  float res_kohm = 0.0f;
};
using SegmentWireRcFn =
    std::function<SegmentWireRc(float x0_um, float y0_um, float x1_um, float y1_um)>;

struct PhyMapOptions {
  /// Calibrated wire capacitance per micron (fF/um). Default matches nominal signal RC.
  float wire_cap_ff_per_um = 0.24f;
  /// Calibrated wire resistance per micron (kOhm/um).
  float wire_res_kohm_per_um = 0.002f;
  // One-pole 30%-70% transition slew factor.
  float wire_slew_factor = 1.694596f;
  /// Optional delay relaxation (ps) added on top of Pass 1's PO-anchored required time
  /// to unlock area/wirelength recovery in Pass 2 & Pass 3.
  float timing_relax_ps = 0.0f;
  /// Weight of wirelength flow (um) relative to cell area (um^2) in Pass 2 composite cost.
  float alpha_wirelength = 0.05f;
  /// Weight of congestion cost (MVP 2 hook) relative to cell area in Pass 2 composite cost.
  float alpha_congestion = 0.0f;
  /// Number of Pass 3 exact-load refinement rounds.
  uint32_t exact_refine_rounds = 3;
  /// Enable physical-arrival-aware associative AND-tree balancing before cut enumeration.
  bool enable_arrival_balance = true;
  /// Enable physical-arrival-aware late-input Shannon cofactoring before cut enumeration (MVP 3).
  bool enable_late_cofactor = false;
  /// Cut enumeration parameters.
  CutEnumOptions cut_opts{};
  /// Optional congestion evaluator (nullptr in MVP 1).
  CongestionCostFn congestion_fn = nullptr;
  /// Optional 3D location/utilization-aware wire RC evaluator (wired to CapTable3DModel).
  SegmentWireRcFn segment_wire_rc_fn = nullptr;
};

/// Mapped gate inside the active cover produced by PhyMap.
struct MappedGateInfo {
  uint32_t gate_id = 0;   // 0..num_gates-1 in topological order
  uint32_t cell_idx = 0;  // Index into PhyMapLibrary::cells
  uint32_t aig_node = 0;  // Originating AIG node (0 for helper PO buffer)
  uint8_t aig_phase = 0;  // 0 = positive, 1 = negative
  float x_um = 0.0f;
  float y_um = 0.0f;
  float exact_cap_ff = 0.0f;
  DelaySlewRF arrival{};
  float req_r_ps = 0.0f;
  float req_f_ps = 0.0f;
  uint8_t num_inputs = 0;
  /// Input signal IDs: [0 .. num_pis-1] = PI index, [num_pis ..] = num_pis + gate_id.
  std::array<uint32_t, 4> input_signals{0, 0, 0, 0};
};

struct PhyMapResult {
  bool success = false;
  std::string error;

  std::vector<MappedGateInfo> gates;
  std::vector<uint32_t>
      po_driver_signals;  // Signal ID driving each PO (same indexing as input_signals)
  uint32_t num_pis = 0;

  // White-box summary telemetry
  uint32_t mapped_gate_count = 0;
  double mapped_area_um2 = 0.0;
  double est_hpwl_um = 0.0;
  float pass1_worst_arr_ps = 0.0f;
  float pass1_wns_ps = 0.0f;
  float final_worst_arr_ps = 0.0f;
  float final_wns_ps = 0.0f;
  float final_max_slew_ps = 0.0f;
  std::vector<ieco::NetId> pi_nets;
  std::vector<ieco::NetId> po_nets;
};

/// Run the 3-pass physically-aware NLDM+RC mapper on `aig` using `lib`.
PhyMapResult mapPhyAig(const PhyAig& aig, const PhyMapLibrary& lib, const PhyMapOptions& opts = {});

/// Convert a PhyMapResult into an ieco::MappedCone with real per-gate physical coordinates
/// ready for `abc_bridge::spliceConeIntoDesign()`.
bool buildIecoMappedCone(const ieco::DesignView& design, const abc_bridge::ExtractedCone& cone,
                         const PhyMapLibrary& lib, const PhyMapResult& map_res,
                         const std::string& name_prefix, ieco::MappedCone& out_mc,
                         std::string* err_out = nullptr);

}  // namespace ecc_placeopt::phymap
