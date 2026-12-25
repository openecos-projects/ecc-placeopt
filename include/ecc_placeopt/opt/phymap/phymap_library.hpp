// SPDX-License-Identifier: Apache-2.0
// White-box K<=4 NLDM Standard-Cell Library Index for PhyMap-NLDM.
// Built directly from ieco::DesignView + ieco::TimingView with exact 2D NLDM
// bilinear interpolation and O(1) NP4 truth-table canonicalization.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::phymap {

/// Compact 2D NLDM lookup table storing axes in (ps, fF) and values in ps.
struct NldmLut2D {
  std::vector<float> slew_axis_ps;
  std::vector<float> cap_axis_ff;
  std::vector<float> values_ps;  // row-major [slew_idx * cap_size + cap_idx]

  bool empty() const {
    return slew_axis_ps.empty() || cap_axis_ff.empty() ||
           values_ps.size() < slew_axis_ps.size() * cap_axis_ff.size();
  }

  /// Signed delay. Transition values are clamped by the caller.
  float eval(float slew_ps, float cap_ff) const;
};

struct CellArcTiming {
  int8_t sense = 0;  // +1 pos unate, -1 neg unate, 0 non-unate
  NldmLut2D cell_rise;
  NldmLut2D cell_fall;
  NldmLut2D rise_trans;
  NldmLut2D fall_trans;
};

/// Result of evaluating a cell arc for given input (arr_r, arr_f, slew_r, slew_f) and load.
struct DelaySlewRF {
  float arr_r_ps = 0.0f;
  float arr_f_ps = 0.0f;
  float slew_r_ps = 0.0f;
  float slew_f_ps = 0.0f;

  float worstArr() const { return arr_r_ps > arr_f_ps ? arr_r_ps : arr_f_ps; }
  float worstSlew() const { return slew_r_ps > slew_f_ps ? slew_r_ps : slew_f_ps; }
};

struct PinSymmetry {
  std::array<uint8_t, 4> perm{0, 1, 2, 3};
  uint8_t neg = 0;
};

/// One physical standard cell (specific VT + drive strength) with 1 <= k <= 4 inputs.
struct PhyCell {
  uint32_t cell_idx = 0;
  ieco::MasterId master_id = 0;
  std::string name;
  std::string out_term;
  uint8_t num_inputs = 0;
  uint8_t stack_depth = 1;
  uint16_t truth_table = 0;  // 4-var truth table (vars >= num_inputs are don't-care / repeated)
  uint16_t canon_tt = 0;     // NP4 canonical truth table
  std::array<uint8_t, 4> canon_perm{0, 1, 2, 3};  // orig_var = canon_perm[canon_var]
  uint8_t canon_in_neg = 0;                       // bit j flips canon_var j

  float area_um2 = 0.0f;
  float leakage_w = 0.0f;
  float max_cap_ff = 1e6f;
  float max_slew_ps = 1e6f;
  float avg_pin_cap_ff = 1.0f;
  float nominal_delay_ps = 0.0f;  // Nominal delay at typical slew/load for quick sorting

  std::array<std::string, 4> in_terms;
  std::array<float, 4> pin_cap_r_ff{1.0f, 1.0f, 1.0f, 1.0f};
  std::array<float, 4> pin_cap_f_ff{1.0f, 1.0f, 1.0f, 1.0f};
  std::array<CellArcTiming, 4> arcs;

  std::array<std::vector<CellArcTiming>, 4> conditional_arcs;
  std::vector<PinSymmetry> sym_perms;

  template <class Fn>
  void forEachArc(uint8_t pin, Fn&& visit) const {
    visit(arcs[pin]);
    for (const auto& arc : conditional_arcs[pin]) visit(arc);
  }

  float pinCapAvgFf(uint8_t pin) const { return 0.5f * (pin_cap_r_ff[pin] + pin_cap_f_ff[pin]); }

  float pinCapMaxFf(uint8_t pin) const { return std::max(pin_cap_r_ff[pin], pin_cap_f_ff[pin]); }

  /// Evaluate cell output arrival & slew given per-pin arrival/slew at cell inputs and output load.
  DelaySlewRF eval(const DelaySlewRF* pin_in, float out_cap_ff) const;
};

/// NP4 canonicalization entry for a 16-bit 4-variable truth table.
/// Guarantees: canon_tt(y) == tt(x) where x[perm[j]] = y[j] ^ ((in_neg >> j) & 1).
struct Np4CanonEntry {
  uint16_t canon_tt = 0;
  std::array<uint8_t, 4> perm{0, 1, 2, 3};
  uint8_t in_neg = 0;
};

/// Global singleton O(1) NP4 lookup table (65536 entries, computed once).
const std::array<Np4CanonEntry, 65536>& getNp4CanonTable();

/// Apply an NP4 transform directly: out(y) = tt(x) where x[perm[j]] = y[j] ^ ((in_neg >> j) & 1).
uint16_t applyNp4Transform(uint16_t tt, const std::array<uint8_t, 4>& perm, uint8_t in_neg);

/// Evaluate an RPN formula over ordered input port names into a 4-var truth table.
/// Returns false on malformed RPN or unsupported operator.
bool evalRpnTruthTable4(const std::vector<ieco::LogicTermToken>& rpn,
                        const std::vector<std::string>& in_terms, uint16_t& out_tt);

/// Compute bitmask of variables (bits 0..3) on which `tt` genuinely depends.
uint8_t truthTableSupportMask4(uint16_t tt);

struct PhyMapLibraryOptions {
  bool respect_dont_use = true;
  bool exclude_delay_cells = true;
  uint32_t max_inputs = 4;  // MVP 1 supports up to 4
  bool fastest_vt_only = false;
  /// Optional explicit cap on cell variants per NP4 group (0 = keep all).
  uint32_t max_variants_per_group = 0;
};

/// Indexed physical standard-cell library for PhyMap-NLDM.
struct PhyMapLibrary {
  std::vector<PhyCell> cells;
  /// Map from (num_inputs << 16 | canon_tt) -> indices into `cells` (sorted by area ascending).
  std::unordered_map<uint32_t, std::vector<uint32_t>> groups;

  std::vector<uint32_t> inv_cells;  // Sorted by area ascending
  std::vector<uint32_t> buf_cells;  // Sorted by area ascending

  float default_max_slew_ps = 1000.0f;
  float typical_pin_cap_ff = 2.0f;
  float typical_inv_delay_ps = 20.0f;
  float typical_inv_area_um2 = 1.0f;

  static uint32_t groupKey(uint8_t k, uint16_t canon_tt) {
    return (static_cast<uint32_t>(k) << 16) | static_cast<uint32_t>(canon_tt);
  }

  const std::vector<uint32_t>* findGroup(uint8_t k, uint16_t canon_tt) const {
    auto it = groups.find(groupKey(k, canon_tt));
    return (it != groups.end()) ? &it->second : nullptr;
  }

  /// Register a manually constructed PhyCell (useful for standalone unit tests).
  uint32_t addCell(PhyCell cell);

  /// Finalize group sorting and summary statistics after manual `addCell` calls.
  void finalize();

  bool valid() const { return !cells.empty() && !inv_cells.empty(); }
};

/// Build a PhyMapLibrary directly from live ieco::DesignView + ieco::TimingView.
PhyMapLibrary buildPhyMapLibraryFromIeco(const ieco::DesignView& design,
                                         const ieco::TimingView& timing,
                                         const PhyMapLibraryOptions& opts = {});

}  // namespace ecc_placeopt::phymap
