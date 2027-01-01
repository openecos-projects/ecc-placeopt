// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <unordered_set>

#include "ecc_placeopt/analysis/tech_design_scale.hpp"

namespace ecc_placeopt::opt {
namespace {

bool isLikelyLatch(std::string_view master_name) {
  std::string name(master_name);
  for (char& c : name) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (name.find("DFF") != std::string::npos) return false;
  for (const char* token : {"LHQ", "TLAT", "DLH", "DLL", "DLAT", "LATCH"}) {
    if (name.find(token) != std::string::npos) return true;
  }
  return false;
}

bool evalRpnTruthTable(const std::vector<ieco::LogicTermToken>& rpn,
                       const std::vector<std::string>& vars, uint64_t mask, uint64_t& out) {
  if (rpn.empty()) return false;
  auto varMask = [&](size_t idx) -> uint64_t {
    uint64_t m = 0;
    const size_t bits = size_t(1) << vars.size();
    for (size_t k = 0; k < bits; ++k) {
      if ((k >> idx) & 1u) m |= (uint64_t(1) << k);
    }
    return m & mask;
  };
  std::vector<uint64_t> stk;
  stk.reserve(rpn.size());
  for (const auto& tok : rpn) {
    switch (tok.op) {
      case ieco::LogicTermToken::Op::kPort: {
        bool found = false;
        for (size_t i = 0; i < vars.size(); ++i) {
          if (vars[i] == tok.port_name) {
            stk.push_back(varMask(i));
            found = true;
            break;
          }
        }
        if (!found) return false;
        break;
      }
      case ieco::LogicTermToken::Op::kOne:
        stk.push_back(mask);
        break;
      case ieco::LogicTermToken::Op::kZero:
        stk.push_back(0);
        break;
      case ieco::LogicTermToken::Op::kNot: {
        if (stk.empty()) return false;
        stk.back() = (~stk.back()) & mask;
        break;
      }
      case ieco::LogicTermToken::Op::kAnd: {
        if (stk.size() < 2) return false;
        const uint64_t b = stk.back();
        stk.pop_back();
        stk.back() = (stk.back() & b) & mask;
        break;
      }
      case ieco::LogicTermToken::Op::kOr: {
        if (stk.size() < 2) return false;
        const uint64_t b = stk.back();
        stk.pop_back();
        stk.back() = (stk.back() | b) & mask;
        break;
      }
      case ieco::LogicTermToken::Op::kXor: {
        if (stk.size() < 2) return false;
        const uint64_t b = stk.back();
        stk.pop_back();
        stk.back() = (stk.back() ^ b) & mask;
        break;
      }
      default:
        return false;
    }
  }
  if (stk.size() != 1) return false;
  out = stk.back() & mask;
  return true;
}

AssociativeOpKind classifyAssociativeOp(uint64_t tt, size_t n_inputs) {
  if (n_inputs < 2 || n_inputs > 6) return AssociativeOpKind::kNone;
  const uint64_t mask = (n_inputs == 6) ? ~uint64_t(0) : ((uint64_t(1) << (1u << n_inputs)) - 1u);
  const uint64_t all_one_bit = uint64_t(1) << ((1u << n_inputs) - 1u);
  if ((tt & mask) == all_one_bit) return AssociativeOpKind::kAnd;
  if ((tt & mask) == (mask & ~uint64_t(1))) return AssociativeOpKind::kOr;
  uint64_t xor_tt = 0;
  const size_t bits = size_t(1) << n_inputs;
  for (size_t k = 0; k < bits; ++k) {
    if (__builtin_popcountll(k) & 1) xor_tt |= (uint64_t(1) << k);
  }
  if ((tt & mask) == (xor_tt & mask)) return AssociativeOpKind::kXor;
  return AssociativeOpKind::kNone;
}

}  // namespace

void CellCandidates::build(const ieco::DesignView& design, const ieco::TimingView& timing,
                           bool respect_dont_use) {
  info_map_.clear();
  equiv_map_.clear();
  complement_map_.clear();
  repeaters_.clear();
  vt_groups_ = {};
  if (!design.isAttached() || !timing.isAttached()) return;

  const uint32_t nm = design.numMasters();
  // Liberty macros can have LEF CLASS CORE and an ordinary Boolean function.
  // Filter before building info_map_, the source of all replacement tables.
  auto eligible = [&](ieco::MasterId mid) {
    return design.isMasterCore(mid) && !timing.isMasterMacro(mid) &&
           !(respect_dont_use && design.isDontUseMaster(mid));
  };
  std::vector<std::pair<std::string, double>> vt_obs;
  vt_obs.reserve(nm);

  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if (!eligible(mid)) continue;
    const double leak = timing.cellLeakagePowerW(mid);
    const std::string libname = timing.masterLibraryName(mid);
    if (!libname.empty() && std::isfinite(leak) && leak > 0.0) {
      vt_obs.emplace_back(libname, leak);
    }
  }
  constexpr int kMaxVtGroups = 4;
  vt_groups_ = deriveVtGroups(vt_obs, kMaxVtGroups);
  if (vt_groups_.rank.size() > kMaxVtGroups) {
    std::vector<std::pair<std::string, std::string>> peers;
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!eligible(mid)) continue;
      const auto name = timing.masterLibraryName(mid);
      if (!vt_groups_.rank.count(name)) continue;
      const auto size = design.masterSize(mid);
      for (auto equiv : timing.equivMasters(mid)) {
        if (equiv >= mid || !eligible(equiv)) continue;
        const auto peer = timing.masterLibraryName(equiv);
        if (peer == name || !vt_groups_.rank.count(peer)) continue;
        const auto other = design.masterSize(equiv);
        if (other.w == size.w && other.h == size.h) peers.emplace_back(name, peer);
      }
    }
    vt_groups_ = deriveSplitVtGroups(vt_obs, peers, kMaxVtGroups);
  }

  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if (!eligible(mid)) continue;

    MasterCandidateInfo info;
    info.master = mid;
    info.width_dbu = design.masterSize(mid).w;
    info.area_dbu2 = static_cast<double>(design.masterSize(mid).area());
    info.leakage_w = timing.cellLeakagePowerW(mid);
    info.drive_res_ohm = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
    info.max_cap_f = timing.masterMaxCap(mid);
    info.vt_rank = vt_groups_.vtOf(timing.masterLibraryName(mid));
    info.is_buffer = timing.isMasterBuffer(mid);
    info.is_inverter = timing.isMasterInverter(mid);
    info.is_three_state = timing.isMasterThreeState(mid);
    info.is_delay_cell = analysis::isDelayCellName(design.masterName(mid));

    float cap_sum = 0.0f;
    int cap_cnt = 0;
    std::vector<std::string> out_terms;
    std::vector<std::string> in_terms;
    for (const auto& t : design.masterTermNames(mid)) {
      const auto fn = timing.masterOutputFunction(mid, t);
      if (!fn.empty()) {
        out_terms.push_back(t);
      } else {
        const float c = timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        if (std::isfinite(c) && c > 0.0f) {
          cap_sum += c;
          ++cap_cnt;
          in_terms.push_back(t);
        }
      }
    }
    info.input_cap_f = (cap_cnt > 0) ? (cap_sum / static_cast<float>(cap_cnt)) : 0.0f;

    if (!timing.isMasterSequential(mid) && !timing.isMasterClockGating(mid) &&
        !info.is_delay_cell && !info.is_three_state && out_terms.size() == 1 &&
        !in_terms.empty() && in_terms.size() <= 6) {
      std::sort(in_terms.begin(), in_terms.end());
      const auto fn = timing.masterOutputFunction(mid, out_terms.front());
      const uint64_t mask = (in_terms.size() == 6)
                                ? ~uint64_t(0)
                                : ((uint64_t(1) << (1u << in_terms.size())) - 1u);
      uint64_t tt = 0;
      if (evalRpnTruthTable(fn, in_terms, mask, tt)) {
        info.num_inputs = static_cast<uint8_t>(in_terms.size());
        info.truth_table = tt;
        info.has_truth_table = true;
        info.assoc_op = classifyAssociativeOp(tt, in_terms.size());
        info.output_term = out_terms.front();
        info.sorted_input_terms = in_terms;
        const size_t n = in_terms.size();
        const size_t bits = size_t(1) << n;
        for (size_t i = 0; i < n; ++i) {
          for (size_t j = i + 1; j < n; ++j) {
            bool sym = true;
            for (size_t k = 0; k < bits; ++k) {
              const size_t bi = (k >> i) & 1u;
              const size_t bj = (k >> j) & 1u;
              if (bi == bj) continue;
              const size_t k_swap = k ^ (size_t(1) << i) ^ (size_t(1) << j);
              if (((tt >> k) & 1u) != ((tt >> k_swap) & 1u)) {
                sym = false;
                break;
              }
            }
            if (sym) {
              info.sym_mask[i] |= static_cast<uint8_t>(1u << j);
              info.sym_mask[j] |= static_cast<uint8_t>(1u << i);
            }
          }
        }
      }
    }

    info_map_[mid] = info;
    if ((info.is_buffer || info.is_inverter) && !info.is_delay_cell && !info.is_three_state) {
      repeaters_.push_back(info);
    }
  }

  std::sort(repeaters_.begin(), repeaters_.end(),
            [](const MasterCandidateInfo& a, const MasterCandidateInfo& b) {
              if (a.area_dbu2 != b.area_dbu2) return a.area_dbu2 < b.area_dbu2;
              return a.drive_res_ohm > b.drive_res_ohm;
            });

  // Populate DriveKey and filtered equivalence groups
  std::unordered_set<ieco::MasterId> visited;
  std::vector<ieco::MasterId> normal_buf_eq;
  for (const auto& [mid, _] : info_map_) {
    if (!visited.insert(mid).second) continue;
    // Keep clock-gating (ICG) equivalence groups out of combinational ConeOpt/AreaRecovery
    // resizing; RepairDesign queries TimingView::equivMasters() directly for ICG DRV upsizing.
    if (timing.isMasterClockGating(mid)) continue;
    std::vector<ieco::MasterId> raw_eq = timing.equivMasters(mid);
    std::vector<ieco::MasterId> eq;
    std::vector<FamilyCell> fcells;
    for (ieco::MasterId em : raw_eq) {
      auto it = info_map_.find(em);
      if (it == info_map_.end() || it->second.is_delay_cell) continue;
      eq.push_back(em);
      visited.insert(em);
      fcells.push_back({timing.masterLibraryName(em), it->second.area_dbu2, it->second.leakage_w});
    }
    if (eq.empty()) continue;
    const auto dkeys = deriveDriveKeys(fcells);
    for (size_t i = 0; i < eq.size(); ++i) {
      info_map_[eq[i]].drive_key = dkeys[i];
      equiv_map_[eq[i]] = eq;
    }
    if (normal_buf_eq.empty() && info_map_[eq.front()].is_buffer &&
        !info_map_[eq.front()].is_delay_cell) {
      normal_buf_eq = eq;
    }
  }
  // Allow an existing delay cell (e.g. DLY* inherited from input netlist) to be upgraded
  // into normal non-delay buffers, while NEVER offering delay cells as resize targets.
  if (!normal_buf_eq.empty()) {
    for (const auto& [mid, ci] : info_map_) {
      if (ci.is_delay_cell && ci.is_buffer && equiv_map_.find(mid) == equiv_map_.end()) {
        equiv_map_[mid] = normal_buf_eq;
      }
    }
  }

  // Build exact Boolean-complement map keyed by (sorted_input_terms, truth_table)
  // for formally-equivalent Gate+Inverter Fusion (NAND2+INV -> AND2, NOR4B/Z+INV -> OR4B/Y, etc.).
  // Single-output pin-name differences (Z <-> Y) are handled transparently by DesignView::replaceMaster.
  struct SigKey {
    std::vector<std::string> in_terms;
    uint64_t tt = 0;
    bool operator<(const SigKey& o) const {
      if (tt != o.tt) return tt < o.tt;
      return in_terms < o.in_terms;
    }
  };
  std::map<SigKey, std::vector<ieco::MasterId>> by_sig;
  std::unordered_map<ieco::MasterId, SigKey> master_sig;
  for (const auto& [mid, ci] : info_map_) {
    if (!ci.has_truth_table || ci.is_buffer || ci.is_inverter || ci.is_delay_cell ||
        ci.is_three_state) {
      continue;
    }
    SigKey sk;
    for (const auto& t : design.masterTermNames(mid)) {
      if (!timing.masterOutputFunction(mid, t).empty()) {
        continue;
      }
      const float c = timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      if (std::isfinite(c) && c > 0.0f) sk.in_terms.push_back(t);
    }
    std::sort(sk.in_terms.begin(), sk.in_terms.end());
    sk.tt = ci.truth_table;
    by_sig[sk].push_back(mid);
    master_sig.emplace(mid, std::move(sk));
  }
  for (const auto& [mid, sk] : master_sig) {
    const auto* ci = info(mid);
    if (!ci) continue;
    const uint64_t mask = (ci->num_inputs == 6)
                              ? ~uint64_t(0)
                              : ((uint64_t(1) << (1u << ci->num_inputs)) - 1u);
    SigKey comp_key = sk;
    comp_key.tt = (~sk.tt) & mask;
    auto it = by_sig.find(comp_key);
    if (it == by_sig.end() || it->second.empty()) continue;
    std::vector<ieco::MasterId> cands = it->second;
    std::sort(cands.begin(), cands.end(), [&](ieco::MasterId a, ieco::MasterId b) {
      const auto* ia = info(a);
      const auto* ib = info(b);
      if (!ia || !ib) return a < b;
      const double da = std::abs(std::log(std::max(1.0f, ia->drive_res_ohm) /
                                          std::max(1.0f, ci->drive_res_ohm)));
      const double db = std::abs(std::log(std::max(1.0f, ib->drive_res_ohm) /
                                          std::max(1.0f, ci->drive_res_ohm)));
      if (std::abs(da - db) > 0.25) return da < db;
      if (ia->vt_rank != ib->vt_rank) return ia->vt_rank > ib->vt_rank;
      return ia->area_dbu2 < ib->area_dbu2;
    });
    complement_map_[mid] = std::move(cands);
  }
}

const MasterCandidateInfo* CellCandidates::info(ieco::MasterId mid) const {
  auto it = info_map_.find(mid);
  return (it != info_map_.end()) ? &it->second : nullptr;
}

bool CellCandidates::areInputTermsSymmetric(ieco::MasterId mid, std::string_view term_a,
                                            std::string_view term_b) const {
  if (term_a == term_b) return true;
  const auto* ci = info(mid);
  if (!ci || !ci->has_truth_table || ci->sorted_input_terms.size() < 2) return false;
  int idx_a = -1, idx_b = -1;
  for (size_t i = 0; i < ci->sorted_input_terms.size(); ++i) {
    if (ci->sorted_input_terms[i] == term_a) idx_a = static_cast<int>(i);
    if (ci->sorted_input_terms[i] == term_b) idx_b = static_cast<int>(i);
  }
  if (idx_a < 0 || idx_b < 0 || idx_a >= 6 || idx_b >= 6) return false;
  return (ci->sym_mask[idx_a] & static_cast<uint8_t>(1u << idx_b)) != 0;
}

std::vector<ieco::MasterId> CellCandidates::upsizeCandidates(ieco::MasterId current,
                                                             bool zero_displacement_only,
                                                             uint32_t max_results) const {
  std::vector<ieco::MasterId> out;
  const auto* cur = info(current);
  auto eq_it = equiv_map_.find(current);
  if (!cur || eq_it == equiv_map_.end()) return out;

  std::vector<const MasterCandidateInfo*> same_w_vt;
  std::vector<const MasterCandidateInfo*> stronger;
  for (ieco::MasterId em : eq_it->second) {
    if (em == current) continue;
    const auto* ci = info(em);
    if (!ci || ci->is_delay_cell) continue;
    if (zero_displacement_only && ci->width_dbu != cur->width_dbu) continue;
    const bool faster =
        cur->is_delay_cell ||
        (ci->drive_res_ohm < cur->drive_res_ohm * 0.99f) ||
        (ci->vt_rank > cur->vt_rank && ci->drive_res_ohm <= cur->drive_res_ohm * 1.05f);
    if (!faster) continue;
    if (ci->width_dbu == cur->width_dbu) {
      same_w_vt.push_back(ci);
    } else {
      stronger.push_back(ci);
    }
  }

  // 1. Always try same-footprint faster-VT (e.g. HVT/RVT -> LVT) FIRST (0 displacement!).
  std::sort(same_w_vt.begin(), same_w_vt.end(),
            [](const MasterCandidateInfo* a, const MasterCandidateInfo* b) {
              if (a->vt_rank != b->vt_rank) return a->vt_rank > b->vt_rank;
              return a->drive_res_ohm < b->drive_res_ohm;
            });
  for (const auto* ci : same_w_vt) {
    out.push_back(ci->master);
    if (out.size() >= max_results) return out;
  }

  if (stronger.empty() || zero_displacement_only) return out;

  // 2. For stronger drives, keep the fastest VT per width/drive step and step UP
  //    smoothly from current drive to maximum drive (never jumping straight to X20
  //    and starving X1/X2/X3/X4/X6/X8!).
  std::sort(stronger.begin(), stronger.end(),
            [](const MasterCandidateInfo* a, const MasterCandidateInfo* b) {
              if (a->width_dbu != b->width_dbu) return a->width_dbu < b->width_dbu;
              if (a->vt_rank != b->vt_rank) return a->vt_rank > b->vt_rank;
              return a->drive_res_ohm < b->drive_res_ohm;
            });
  std::vector<const MasterCandidateInfo*> ladder;
  ladder.reserve(stronger.size());
  for (const auto* ci : stronger) {
    if (!ladder.empty() && ladder.back()->width_dbu == ci->width_dbu &&
        ladder.back()->vt_rank > ci->vt_rank) {
      continue;  // At identical footprint, keep the fastest VT cell!
    }
    ladder.push_back(ci);
  }
  // Order ladder from gentle upsize -> aggressive upsize (descending R_drv)
  std::sort(ladder.begin(), ladder.end(),
            [](const MasterCandidateInfo* a, const MasterCandidateInfo* b) {
              if (a->drive_res_ohm != b->drive_res_ohm) return a->drive_res_ohm > b->drive_res_ohm;
              return a->area_dbu2 < b->area_dbu2;
            });

  const size_t rem = max_results - out.size();
  if (ladder.size() <= rem) {
    for (const auto* ci : ladder) out.push_back(ci->master);
  } else {
    // Always keep the first 3 gentle steps + evenly sampled stronger steps including max drive!
    const size_t head = std::min<size_t>(3, rem);
    for (size_t i = 0; i < head; ++i) out.push_back(ladder[i]->master);
    const size_t tail_need = rem - head;
    const size_t rest = ladder.size() - head;
    for (size_t k = 0; k < tail_need; ++k) {
      const size_t idx =
          head + ((tail_need == 1)
                      ? (rest - 1)
                      : static_cast<size_t>(static_cast<double>(k + 1) * (rest - 1) / tail_need));
      out.push_back(ladder[idx]->master);
    }
  }
  return out;
}

std::vector<ieco::MasterId> CellCandidates::downsizeCandidates(ieco::MasterId current,
                                                               bool zero_displacement_only,
                                                               uint32_t max_results) const {
  std::vector<ieco::MasterId> out;
  const auto* cur = info(current);
  auto eq_it = equiv_map_.find(current);
  if (!cur || eq_it == equiv_map_.end()) return out;

  std::vector<const MasterCandidateInfo*> cands;
  for (ieco::MasterId em : eq_it->second) {
    if (em == current) continue;
    const auto* ci = info(em);
    if (!ci) continue;
    if (zero_displacement_only && ci->width_dbu != cur->width_dbu) continue;
    const bool smaller_or_lower_leak =
        (ci->area_dbu2 < cur->area_dbu2 * 0.99) ||
        (ci->area_dbu2 <= cur->area_dbu2 * 1.01 && ci->leakage_w < cur->leakage_w * 0.95) ||
        (ci->vt_rank < cur->vt_rank && ci->area_dbu2 <= cur->area_dbu2 * 1.01);
    if (smaller_or_lower_leak) cands.push_back(ci);
  }
  std::sort(cands.begin(), cands.end(),
            [](const MasterCandidateInfo* a, const MasterCandidateInfo* b) {
              if (a->area_dbu2 != b->area_dbu2) return a->area_dbu2 < b->area_dbu2;
              return a->leakage_w < b->leakage_w;
            });
  for (const auto* ci : cands) {
    out.push_back(ci->master);
    if (out.size() >= max_results) break;
  }
  return out;
}

std::vector<ieco::MasterId> CellCandidates::sameFootprintCandidates(ieco::MasterId current) const {
  std::vector<ieco::MasterId> out;
  const auto* cur = info(current);
  auto eq_it = equiv_map_.find(current);
  if (!cur || eq_it == equiv_map_.end()) return out;
  for (ieco::MasterId em : eq_it->second) {
    if (em == current) continue;
    const auto* ci = info(em);
    if (ci && ci->width_dbu == cur->width_dbu) out.push_back(em);
  }
  return out;
}

std::vector<ieco::MasterId> CellCandidates::sameDriveVtCandidates(ieco::MasterId current) const {
  std::vector<ieco::MasterId> out;
  const auto* cur = info(current);
  auto eq_it = equiv_map_.find(current);
  if (!cur || eq_it == equiv_map_.end()) return out;
  for (ieco::MasterId em : eq_it->second) {
    if (em == current) continue;
    const auto* ci = info(em);
    if (!ci || ci->is_delay_cell) continue;
    if (ci->width_dbu == cur->width_dbu && ci->vt_rank != cur->vt_rank &&
        ci->drive_key.rank == cur->drive_key.rank) {
      out.push_back(em);
    }
  }
  std::sort(out.begin(), out.end(), [&](ieco::MasterId a, ieco::MasterId b) {
    const auto* ia = info(a);
    const auto* ib = info(b);
    if (!ia || !ib) return a < b;
    if (ia->vt_rank != ib->vt_rank) return ia->vt_rank > ib->vt_rank;
    return ia->drive_res_ohm < ib->drive_res_ohm;
  });
  return out;
}

std::vector<ieco::MasterId> CellCandidates::equivMasters(ieco::MasterId current) const {
  auto eq_it = equiv_map_.find(current);
  if (eq_it == equiv_map_.end()) return {};
  return eq_it->second;
}

std::vector<ieco::MasterId> CellCandidates::endpointFfCandidates(
    ieco::MasterId current, const ieco::DesignView& design, const ieco::TimingView& timing,
    std::string_view data_term, bool zero_displacement_only, uint32_t max_results) const {
  auto eligible = [&](ieco::MasterId m) {
    return m < design.numMasters() && design.isMasterCore(m) && !timing.isMasterMacro(m) &&
           !timing.isMasterClockGating(m);
  };
  if (!max_results || !eligible(current)) return {};
  std::vector<ieco::MasterId> out;
  const auto* cur = info(current);
  auto eq_it = equiv_map_.find(current);
  if (!cur || eq_it == equiv_map_.end()) return out;

  const bool latch = isLikelyLatch(design.masterName(current));
  const uint32_t cap = latch ? 1u : std::min(max_results, 5u);
  const auto cur_sz = design.masterSize(current);
  const float cur_d_cap =
      timing.masterPinCap(current, data_term, ieco::CornerMode::kLate, ieco::RiseFall::kRise);

  struct FfCand {
    ieco::MasterId mid;
    bool same_w;
    int vt_rank;
    float d_cap;
    float drive_res_ohm;
    double area;
  };
  std::vector<FfCand> pool;
  for (ieco::MasterId em : eq_it->second) {
    if (em == current || !eligible(em)) continue;
    const auto* ci = info(em);
    if (!ci || ci->is_delay_cell) continue;
    const auto nsz = design.masterSize(em);
    if (nsz.h != cur_sz.h) continue;
    if (zero_displacement_only && nsz.w > cur_sz.w) continue;
    // Never degrade VT on a setup-critical capture FF (LVT->RVT/HVT worsens real setup time!).
    if (ci->vt_rank < cur->vt_rank) continue;
    const bool better_vt = ci->vt_rank > cur->vt_rank;
    if (latch && (nsz.w != cur_sz.w || !better_vt)) continue;
    const float d_cap =
        timing.masterPinCap(em, data_term, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    // Keep faster-VT variants, lower D-pin cap variants, or stronger-drive same/faster-VT variants
    const bool lower_d_cap =
        std::isfinite(d_cap) && std::isfinite(cur_d_cap) && d_cap < cur_d_cap * 0.98f;
    const bool stronger_drive = ci->drive_res_ohm < cur->drive_res_ohm * 0.98f;
    if (!better_vt && !lower_d_cap && !stronger_drive) continue;
    constexpr float unknown = std::numeric_limits<float>::infinity();
    pool.push_back({em, nsz.w == cur_sz.w, ci->vt_rank, std::isfinite(d_cap) ? d_cap : unknown,
                    std::isfinite(ci->drive_res_ohm) ? ci->drive_res_ohm : unknown, ci->area_dbu2});
  }
  if (pool.empty()) return {};
  std::sort(pool.begin(), pool.end(), [](const FfCand& a, const FfCand& b) {
    if (a.same_w != b.same_w) return a.same_w > b.same_w;
    if (a.vt_rank != b.vt_rank) return a.vt_rank > b.vt_rank;
    if (a.d_cap != b.d_cap) return a.d_cap < b.d_cap;
    if (a.area != b.area) return a.area < b.area;
    return a.mid < b.mid;
  });
  auto addUnique = [&](ieco::MasterId m) {
    if (out.size() < cap && std::find(out.begin(), out.end(), m) == out.end()) out.push_back(m);
  };
  if (pool.front().same_w && pool.front().vt_rank > cur->vt_rank) addUnique(pool.front().mid);
  addUnique(std::ranges::min_element(pool, {}, &FfCand::d_cap)->mid);
  addUnique(std::ranges::min_element(pool, {}, &FfCand::drive_res_ohm)->mid);
  for (const auto& c : pool) {
    if (out.size() >= cap) break;
    addUnique(c.mid);
  }
  return out;
}

std::vector<ieco::MasterId> CellCandidates::stratifiedResizeCandidates(
    ieco::MasterId current, bool allow_downsize, bool zero_displacement_only,
    uint32_t max_results) const {
  std::vector<ieco::MasterId> out;
  if (max_results == 0) return out;
  const auto* cur = info(current);
  auto eq_it = equiv_map_.find(current);
  if (!cur || eq_it == equiv_map_.end()) return out;

  std::vector<const MasterCandidateInfo*> same_w_vt;
  std::vector<const MasterCandidateInfo*> stronger;
  std::vector<const MasterCandidateInfo*> weaker;

  for (ieco::MasterId em : eq_it->second) {
    if (em == current) continue;
    const auto* ci = info(em);
    if (!ci || ci->is_delay_cell) continue;
    if (zero_displacement_only && ci->width_dbu != cur->width_dbu) continue;
    const bool same_w = (ci->width_dbu == cur->width_dbu);
    const bool faster = cur->is_delay_cell ||
                        (ci->drive_res_ohm < cur->drive_res_ohm * 0.99f) ||
                        (ci->vt_rank > cur->vt_rank && ci->drive_res_ohm <= cur->drive_res_ohm * 1.05f);
    if (same_w && faster) {
      same_w_vt.push_back(ci);
    } else if (!same_w && faster && ci->area_dbu2 <= cur->area_dbu2 * 3.55) {
      stronger.push_back(ci);
    } else if (allow_downsize && ci->area_dbu2 >= cur->area_dbu2 * 0.44 &&
               (ci->input_cap_f < cur->input_cap_f * 0.96f ||
                ci->area_dbu2 < cur->area_dbu2 * 0.96)) {
      weaker.push_back(ci);
    }
  }

  auto keepFastestPerWidth = [](std::vector<const MasterCandidateInfo*>& v) {
    std::sort(v.begin(), v.end(), [](const MasterCandidateInfo* a, const MasterCandidateInfo* b) {
      if (a->width_dbu != b->width_dbu) return a->width_dbu < b->width_dbu;
      if (a->vt_rank != b->vt_rank) return a->vt_rank > b->vt_rank;
      return a->drive_res_ohm < b->drive_res_ohm;
    });
    std::vector<const MasterCandidateInfo*> ladder;
    ladder.reserve(v.size());
    for (const auto* ci : v) {
      if (!ladder.empty() && ladder.back()->width_dbu == ci->width_dbu &&
          ladder.back()->vt_rank > ci->vt_rank) {
        continue;
      }
      ladder.push_back(ci);
    }
    v = std::move(ladder);
  };

  std::sort(same_w_vt.begin(), same_w_vt.end(),
            [](const MasterCandidateInfo* a, const MasterCandidateInfo* b) {
              if (a->vt_rank != b->vt_rank) return a->vt_rank > b->vt_rank;
              return a->drive_res_ohm < b->drive_res_ohm;
            });
  keepFastestPerWidth(stronger);
  std::sort(stronger.begin(), stronger.end(),
            [](const MasterCandidateInfo* a, const MasterCandidateInfo* b) {
              if (a->drive_res_ohm != b->drive_res_ohm) return a->drive_res_ohm > b->drive_res_ohm;
              return a->area_dbu2 < b->area_dbu2;
            });
  keepFastestPerWidth(weaker);
  // Order weaker from closest smaller drive down to smallest (~0.45x)
  std::sort(weaker.begin(), weaker.end(),
            [](const MasterCandidateInfo* a, const MasterCandidateInfo* b) {
              if (a->input_cap_f != b->input_cap_f) return a->input_cap_f > b->input_cap_f;
              return a->area_dbu2 > b->area_dbu2;
            });

  auto addUnique = [&](ieco::MasterId m) {
    if (out.size() >= max_results) return;
    if (std::find(out.begin(), out.end(), m) == out.end()) out.push_back(m);
  };

  // 1. Best same-footprint faster-VT (up to 1 when tight budget, else up to 2).
  const size_t vt_quota = (max_results <= 3) ? 1u : 2u;
  for (size_t i = 0; i < std::min(same_w_vt.size(), vt_quota); ++i) {
    addUnique(same_w_vt[i]->master);
  }

  // 2. Reserve 1-2 slots for downsizes when requested & available.
  const size_t down_quota =
      (allow_downsize && !zero_displacement_only && !weaker.empty() && max_results >= 4)
          ? std::min<size_t>(weaker.size(), (max_results >= 6) ? 2u : 1u)
          : 0u;

  // 3. Evenly stratify upsizes across the FULL drive range (gentle -> mid -> max drive!)
  const size_t up_quota =
      (out.size() + down_quota < max_results) ? (max_results - out.size() - down_quota) : 0u;
  if (!stronger.empty() && up_quota > 0) {
    if (stronger.size() <= up_quota) {
      for (const auto* ci : stronger) addUnique(ci->master);
    } else if (up_quota == 1) {
      addUnique(stronger[stronger.size() / 2]->master);
    } else {
      for (size_t k = 0; k < up_quota; ++k) {
        const size_t idx = (k == up_quota - 1)
                               ? (stronger.size() - 1)
                               : static_cast<size_t>(static_cast<double>(k) * (stronger.size() - 1) /
                                                     static_cast<double>(up_quota - 1));
        addUnique(stronger[idx]->master);
      }
    }
  }

  // 4. Add stratified downsizes (closest smaller + smallest).
  if (down_quota > 0) {
    if (weaker.size() <= down_quota) {
      for (const auto* ci : weaker) addUnique(ci->master);
    } else if (down_quota == 1) {
      addUnique(weaker.front()->master);
    } else {
      addUnique(weaker.front()->master);
      addUnique(weaker.back()->master);
    }
  }

  // 5. Fill any remaining quota from same_w_vt / stronger / weaker.
  for (const auto* ci : same_w_vt) addUnique(ci->master);
  for (const auto* ci : stronger) addUnique(ci->master);
  if (allow_downsize && !zero_displacement_only) {
    for (const auto* ci : weaker) addUnique(ci->master);
  }
  return out;
}

std::vector<SymmetricPinGroupPair> CellCandidates::symmetricPinGroupPairs(ieco::MasterId mid) const {
  std::vector<SymmetricPinGroupPair> out;
  const auto* ci = info(mid);
  if (!ci || !ci->has_truth_table || ci->sorted_input_terms.size() < 4 ||
      ci->sorted_input_terms.size() > 6) {
    return out;
  }
  const size_t n = ci->sorted_input_terms.size();
  const size_t bits = size_t(1) << n;
  const uint64_t tt = ci->truth_table;
  // Find all disjoint 2-pin groups (i,j) and (p,q) where swapping i<->p and j<->q simultaneously
  // preserves the truth table (while neither i<->p nor j<->q alone is symmetric — avoids redundant
  // single-pin swaps already handled by areInputTermsSymmetric).
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      // Only consider pairs whose own pins are internally symmetric (e.g. A1,A2 in AOI22)
      if ((ci->sym_mask[i] & static_cast<uint8_t>(1u << j)) == 0) continue;
      for (size_t p = i + 1; p < n; ++p) {
        if (p == j) continue;
        for (size_t q = p + 1; q < n; ++q) {
          if (q == j) continue;
          if ((ci->sym_mask[p] & static_cast<uint8_t>(1u << q)) == 0) continue;
          // Skip if individual pins are already directly symmetric (e.g. 4-input AND/OR).
          if ((ci->sym_mask[i] & static_cast<uint8_t>(1u << p)) != 0) continue;
          bool group_sym = true;
          for (size_t k = 0; k < bits; ++k) {
            const size_t bi = (k >> i) & 1u;
            const size_t bj = (k >> j) & 1u;
            const size_t bp = (k >> p) & 1u;
            const size_t bq = (k >> q) & 1u;
            size_t ks = k;
            if (bi != bp) ks ^= (size_t(1) << i) ^ (size_t(1) << p);
            if (bj != bq) ks ^= (size_t(1) << j) ^ (size_t(1) << q);
            if (((tt >> k) & 1u) != ((tt >> ks) & 1u)) {
              group_sym = false;
              break;
            }
          }
          if (group_sym) {
            out.push_back({ci->sorted_input_terms[i], ci->sorted_input_terms[j],
                           ci->sorted_input_terms[p], ci->sorted_input_terms[q]});
          }
        }
      }
    }
  }
  return out;
}

std::vector<PermutedComplementMaster> CellCandidates::complementMastersPermuted(
    ieco::MasterId current, uint32_t max_results) const {
  std::vector<PermutedComplementMaster> out;
  const auto* cur = info(current);
  if (!cur || !cur->has_truth_table || cur->is_buffer || cur->is_inverter || cur->is_delay_cell ||
      cur->is_three_state || cur->num_inputs == 0 || cur->num_inputs > 4) {
    return out;
  }
  const size_t n = cur->num_inputs;
  const size_t bits = size_t(1) << n;
  const uint64_t mask = (uint64_t(1) << bits) - 1u;
  const uint64_t want_tt = (~cur->truth_table) & mask;

  // Fast path: include exact-pin-name matches first, then permuted matches across all k! orders.
  std::vector<PermutedComplementMaster> pool;
  std::vector<size_t> perm(n);
  for (const auto& [mid, ci] : info_map_) {
    if (mid == current || !ci.has_truth_table || ci.is_buffer || ci.is_inverter ||
        ci.is_delay_cell || ci.is_three_state || ci.num_inputs != n) {
      continue;
    }
    for (size_t i = 0; i < n; ++i) perm[i] = i;
    bool matched = false;
    do {
      // perm[orig_idx] = target_idx: check if target(x_{perm}) == want_tt(x)
      bool ok = true;
      for (size_t k = 0; k < bits; ++k) {
        size_t tk = 0;
        for (size_t i = 0; i < n; ++i) {
          if ((k >> i) & 1u) tk |= (size_t(1) << perm[i]);
        }
        if (((ci.truth_table >> tk) & 1u) != ((want_tt >> k) & 1u)) {
          ok = false;
          break;
        }
      }
      if (ok) {
        PermutedComplementMaster pcm;
        pcm.master = mid;
        pcm.pin_map.reserve(n);
        for (size_t i = 0; i < n; ++i) {
          pcm.pin_map.emplace_back(cur->sorted_input_terms[i], ci.sorted_input_terms[perm[i]]);
        }
        pool.push_back(std::move(pcm));
        matched = true;
        break;
      }
    } while (std::next_permutation(perm.begin(), perm.end()));
    (void)matched;
  }

  std::sort(pool.begin(), pool.end(), [&](const PermutedComplementMaster& a,
                                          const PermutedComplementMaster& b) {
    const auto* ia = info(a.master);
    const auto* ib = info(b.master);
    if (!ia || !ib) return a.master < b.master;
    const double da = std::abs(std::log(std::max(1.0f, ia->drive_res_ohm) /
                                        std::max(1.0f, cur->drive_res_ohm)));
    const double db = std::abs(std::log(std::max(1.0f, ib->drive_res_ohm) /
                                        std::max(1.0f, cur->drive_res_ohm)));
    if (std::abs(da - db) > 0.25) return da < db;
    if (ia->vt_rank != ib->vt_rank) return ia->vt_rank > ib->vt_rank;
    return ia->area_dbu2 < ib->area_dbu2;
  });
  if (pool.size() > max_results) pool.resize(max_results);
  return pool;
}

std::vector<ieco::MasterId> CellCandidates::complementMasters(ieco::MasterId current,
                                                              uint32_t max_results) const {
  auto it = complement_map_.find(current);
  if (it == complement_map_.end()) return {};
  if (it->second.size() <= max_results) return it->second;
  return {it->second.begin(), it->second.begin() + static_cast<std::ptrdiff_t>(max_results)};
}

std::vector<MasterCandidateInfo> CellCandidates::repeaterCandidates(bool include_inverters) const {
  if (include_inverters) return repeaters_;
  std::vector<MasterCandidateInfo> bufs;
  for (const auto& r : repeaters_) {
    if (r.is_buffer) bufs.push_back(r);
  }
  return bufs;
}

ieco::MasterId CellCandidates::selectCompactLeafBuffer(float required_load_cap_f,
                                                       float max_cap_margin) const {
  ieco::MasterId best = ieco::kInvalidId;
  ieco::MasterId strongest_fallback = ieco::kInvalidId;
  float best_max_cap = -1.0f;

  // repeaters_ is already sorted ascending by area_dbu2!
  for (const auto& r : repeaters_) {
    if (!r.is_buffer || r.is_delay_cell) continue;
    if (r.max_cap_f > best_max_cap) {
      best_max_cap = r.max_cap_f;
      strongest_fallback = r.master;
    }
    if (r.max_cap_f * max_cap_margin >= required_load_cap_f) {
      best = r.master;
      break;
    }
  }
  return (best != ieco::kInvalidId) ? best : strongest_fallback;
}

}  // namespace ecc_placeopt::opt
