// SPDX-License-Identifier: MIT
// Native equivalent-cell, VT/drive candidate selector, and compact HFN leaf
// repeater selector backed by ieco::DesignView + ieco::TimingView + VtGroups.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ecc_placeopt/opt/candidates/vt_groups.hpp"
#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

enum class AssociativeOpKind : uint8_t {
  kNone = 0,
  kAnd = 1,
  kOr = 2,
  kXor = 3,
};

struct SymmetricPinGroupPair {
  std::string a1;
  std::string a2;
  std::string b1;
  std::string b2;
};

struct PermutedComplementMaster {
  ieco::MasterId master = ieco::kInvalidId;
  // Maps each input term name of the original cell -> target input term name of `master`.
  std::vector<std::pair<std::string, std::string>> pin_map;
};

struct MasterCandidateInfo {
  ieco::MasterId master = ieco::kInvalidId;
  double area_dbu2 = 0.0;
  int32_t width_dbu = 0;
  double leakage_w = 0.0;
  float drive_res_ohm = 0.0f;
  float input_cap_f = 0.0f;
  float max_cap_f = 0.0f;
  int vt_rank = 0;
  DriveKey drive_key{};
  bool is_buffer = false;
  bool is_inverter = false;
  bool is_three_state = false;
  bool is_delay_cell = false;
  AssociativeOpKind assoc_op = AssociativeOpKind::kNone;
  uint8_t num_inputs = 0;
  uint64_t truth_table = 0;
  bool has_truth_table = false;
  std::string output_term;
  std::vector<std::string> sorted_input_terms;
  uint8_t sym_mask[6] = {0, 0, 0, 0, 0, 0};
};

class CellCandidates {
 public:
  CellCandidates() = default;

  void build(const ieco::DesignView& design, const ieco::TimingView& timing,
             bool respect_dont_use = true);

  const VtGroups& vtGroups() const { return vt_groups_; }
  const MasterCandidateInfo* info(ieco::MasterId mid) const;

  /// Stronger / faster equivalent masters (sorted fastest-first / lowest drive R).
  /// When `zero_displacement_only` is true (Post-GR Stage 3s polish), ONLY returns
  /// same-footprint (`width_dbu == cur.width_dbu`) VT/drive swaps!
  std::vector<ieco::MasterId> upsizeCandidates(ieco::MasterId current,
                                               bool zero_displacement_only = false,
                                               uint32_t max_results = 6) const;

  /// Smaller / higher-VT (lower leakage) equivalent masters for AreaRecovery.
  std::vector<ieco::MasterId> downsizeCandidates(ieco::MasterId current,
                                                 bool zero_displacement_only = false,
                                                 uint32_t max_results = 6) const;

  /// Strictly same-width equivalent masters (different VT or same-footprint drive).
  std::vector<ieco::MasterId> sameFootprintCandidates(ieco::MasterId current) const;

  /// Strictly same-footprint AND same-drive different-VT equivalent masters
  /// (100% LEF-pin-geometry identical — safe even after detailed routing!).
  std::vector<ieco::MasterId> sameDriveVtCandidates(ieco::MasterId current) const;

  /// Stratified resize candidates across downsizes (optional, down to ~0.45x area),
  /// same-footprint faster-VT swaps, and evenly strided upsizes up to max drive.
  /// Avoids starving stronger drives when max_results is small (e.g. CompoundPair, ChainResize, VG).
  std::vector<ieco::MasterId> stratifiedResizeCandidates(ieco::MasterId current,
                                                         bool allow_downsize = true,
                                                         bool zero_displacement_only = false,
                                                         uint32_t max_results = 8) const;

  /// Formally check whether two 2-pin input groups (a1,a2) and (b1,b2) of `mid`
  /// are Boolean-symmetric (swapping a1<->b1 and a2<->b2 simultaneously preserves truth table),
  /// e.g. AOI22/OAI22/AO22/OA22/AOI221.
  std::vector<SymmetricPinGroupPair> symmetricPinGroupPairs(ieco::MasterId mid) const;

  /// Boolean-complement equivalent masters allowing arbitrary input pin permutations
  /// (up to 4 inputs, checking all k! permutations) for Gate+Inverter Fusion.
  std::vector<PermutedComplementMaster> complementMastersPermuted(ieco::MasterId current,
                                                                  uint32_t max_results = 6) const;

  /// All non-delay equivalent masters in the cell family.
  std::vector<ieco::MasterId> equivMasters(ieco::MasterId current) const;

  /// Up to five capture FF variants covering faster VT, lower D-pin cap and stronger drive.
  std::vector<ieco::MasterId> endpointFfCandidates(ieco::MasterId current,
                                                   const ieco::DesignView& design,
                                                   const ieco::TimingView& timing,
                                                   std::string_view data_term,
                                                   bool zero_displacement_only = false,
                                                   uint32_t max_results = 5) const;

  /// Boolean-complement equivalent masters with identical input/output pin names
  /// for Gate+Inverter Fusion (e.g. NAND2+INV -> AND2, AOI21+INV -> AO21).
  std::vector<ieco::MasterId> complementMasters(ieco::MasterId current,
                                                uint32_t max_results = 6) const;

  /// Formally check whether two input terminals of `mid` are Boolean-symmetric
  /// (swapping them preserves the output truth table for all 2^n input combinations).
  bool areInputTermsSymmetric(ieco::MasterId mid, std::string_view term_a,
                              std::string_view term_b) const;

  /// Non-delay repeater candidates (buffers and optionally inverters) sorted by area.
  std::vector<MasterCandidateInfo> repeaterCandidates(bool include_inverters = true) const;

  /// Compact leaf buffer selection for High-Fanout Nets (HFN): selects the smallest
  /// area non-delay buffer capable of driving `required_load_cap_f` within max_cap.
  ieco::MasterId selectCompactLeafBuffer(float required_load_cap_f,
                                         float max_cap_margin = 0.85f) const;

 private:
  VtGroups vt_groups_;
  std::unordered_map<ieco::MasterId, MasterCandidateInfo> info_map_;
  std::unordered_map<ieco::MasterId, std::vector<ieco::MasterId>> equiv_map_;
  std::unordered_map<ieco::MasterId, std::vector<ieco::MasterId>> complement_map_;
  std::vector<MasterCandidateInfo> repeaters_;
};

}  // namespace ecc_placeopt::opt
