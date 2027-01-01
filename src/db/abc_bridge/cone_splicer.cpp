// SPDX-License-Identifier: MIT
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <mutex>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if ECC_PLACEOPT_HAS_ABC
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wredundant-decls"
#include "misc/util/abc_namespaces.h"
#include "base/abc/abc.h"
#include "base/main/abcapis.h"
#include "base/main/mainInt.h"
#include "misc/st/st.h"
#include "map/mio/mio.h"
#include "map/mapper/mapper.h"
#include "misc/util/utilNam.h"
#include "map/scl/sclCon.h"
#include "map/scl/sclLib.h"
#include "map/scl/sclSize.h"
#pragma GCC diagnostic pop

namespace abc {
extern int Abc_NtkDarCec(Abc_Ntk_t* pNtk1, Abc_Ntk_t* pNtk2, int nConfLimit,
                         int fPartition, int fVerbose);
extern Mio_Library_t* Mio_LibraryReadBuffer(char* pBuffer, int fExtendedFormat,
                                            st__table* tExcludeGate, int nFaninLimit,
                                            int fVerbose);
extern void Abc_SclInstallGenlib(void* pScl, float Slew, float Gain, int fUseAll, int nGatesMin);
extern Mio_Library_t* Abc_SclDeriveGenlibSimple(void* pScl);
extern SC_Man* Abc_SclManStart(SC_Lib* pLib, Abc_Ntk_t* pNtk, int fUseWireLoads, int fDept,
                               float DUser, int nTreeCRatio);
extern void Abc_SclTimeNode(SC_Man* p, Abc_Obj_t* pObj, int fDept);
extern Map_Man_t* Abc_NtkToMap(Abc_Ntk_t* pNtk, double DelayTarget, int fRecovery,
                               float* pSwitching, int fVerbose);
extern Abc_Ntk_t* Abc_NtkFromMap(Map_Man_t* pMan, Abc_Ntk_t* pNtk, int fUseBuffs);
extern float Map_TimeComputeArrivalMax(Map_Man_t* p);
}  // namespace abc
#endif

namespace ecc_placeopt::abc_bridge {

namespace {

ieco::MasterId findSmallestBuffer(const ieco::DesignView& design,
                                  const ieco::TimingView& timing,
                                  const BuiltGenlib& genlib) {
  ieco::MasterId best = ieco::kInvalidId;
  int64_t best_area = std::numeric_limits<int64_t>::max();
  for (const auto& [name, mid] : genlib.gate_name_to_master) {
    if (timing.isMasterMacro(mid) || !timing.isMasterBuffer(mid)) continue;
    const int64_t a = design.masterSize(mid).area();
    if (a < best_area) {
      best_area = a;
      best = mid;
    }
  }
  return best;
}

#if ECC_PLACEOPT_HAS_ABC

/// Exact Mio delay measurement (in ps) on a mapped ABC network using the
/// genlib's linearized (block_delay + slope * fanout_load_pf) model.
/// `load_mode`: 0 = zero-load block delay (exact match to ABC `map -D` internal arrival!),
///              1 = clamped load <=25 fF (post-HFN apples-to-apples metric),
///              2 = unclamped load.
double measureMappedMioDelayPs(
    abc::Abc_Ntk_t* mapped_ntk, int load_mode = 1,
    const std::vector<std::pair<float, float>>* pi_arr_ps = nullptr,
    const std::vector<float>* po_down_ps = nullptr,
    const std::vector<float>* po_cap_ff = nullptr) {
  if (!mapped_ntk || !abc::Abc_NtkHasMapping(mapped_ntk)) return 0.0;
  abc::Vec_Ptr_t* topo = abc::Abc_NtkDfs(mapped_ntk, 0);
  if (!topo) return 0.0;

  std::unordered_map<abc::Abc_Obj_t*, double> load_pf;
  if (load_mode != 0) {
    load_pf.reserve(static_cast<size_t>(Vec_PtrSize(topo)) + 64u);
    for (int i = 0; i < Vec_PtrSize(topo); ++i) {
      auto* node = static_cast<abc::Abc_Obj_t*>(Vec_PtrEntry(topo, i));
      auto* gate = static_cast<abc::Mio_Gate_t*>(node->pData);
      if (!gate) continue;
      abc::Mio_Pin_t* mpin = abc::Mio_GateReadPins(gate);
      int fi = 0;
      for (; mpin != nullptr && fi < abc::Abc_ObjFaninNum(node);
           mpin = abc::Mio_PinReadNext(mpin), ++fi) {
        abc::Abc_Obj_t* fanin = abc::Abc_ObjFanin(node, fi);
        load_pf[fanin] += std::max(0.0, abc::Mio_PinReadInputLoad(mpin));
      }
    }
    abc::Abc_Obj_t* obj = nullptr;
    int idx = 0;
    Abc_NtkForEachPo(mapped_ntk, obj, idx) {
      // Use real measured PO external capacitance when available (zero 5fF bias!).
      const double real_po_pf =
          (po_cap_ff && static_cast<size_t>(idx) < po_cap_ff->size() &&
           std::isfinite((*po_cap_ff)[static_cast<size_t>(idx)]) &&
           (*po_cap_ff)[static_cast<size_t>(idx)] > 0.0f)
              ? static_cast<double>((*po_cap_ff)[static_cast<size_t>(idx)]) * 1e-3
              : 0.005;
      load_pf[abc::Abc_ObjFanin0(obj)] += real_po_pf;
    }
  }

  std::unordered_map<abc::Abc_Obj_t*, double> arr_ps;
  arr_ps.reserve(static_cast<size_t>(Vec_PtrSize(topo)) + 64u);
  abc::Abc_Obj_t* obj = nullptr;
  int idx = 0;
  Abc_NtkForEachPi(mapped_ntk, obj, idx) {
    double init_arr_ps = 0.0;
    if (pi_arr_ps && static_cast<size_t>(idx) < pi_arr_ps->size()) {
      init_arr_ps = std::max(
          0.0, static_cast<double>(std::max((*pi_arr_ps)[static_cast<size_t>(idx)].first,
                                            (*pi_arr_ps)[static_cast<size_t>(idx)].second)));
    }
    arr_ps[obj] = init_arr_ps;
  }

  for (int i = 0; i < Vec_PtrSize(topo); ++i) {
    auto* node = static_cast<abc::Abc_Obj_t*>(Vec_PtrEntry(topo, i));
    auto* gate = static_cast<abc::Mio_Gate_t*>(node->pData);
    if (!gate) continue;
    // Never artificially clamp real loads to 25 fF when real boundary caps are supplied!
    const double lpf =
        (load_mode == 0) ? 0.0
                         : ((load_mode == 1 && !po_cap_ff) ? std::min(load_pf[node], 0.025)
                                                           : load_pf[node]);
    double out_arr = 0.0;
    abc::Mio_Pin_t* mpin = abc::Mio_GateReadPins(gate);
    int fi = 0;
    for (; mpin != nullptr && fi < abc::Abc_ObjFaninNum(node);
         mpin = abc::Mio_PinReadNext(mpin), ++fi) {
      abc::Abc_Obj_t* fanin = abc::Abc_ObjFanin(node, fi);
      const double in_arr = arr_ps[fanin];
      const double dr = abc::Mio_PinReadDelayBlockRise(mpin) +
                        abc::Mio_PinReadDelayFanoutRise(mpin) * lpf;
      const double df = abc::Mio_PinReadDelayBlockFall(mpin) +
                        abc::Mio_PinReadDelayFanoutFall(mpin) * lpf;
      out_arr = std::max(out_arr, in_arr + std::max(dr, df));
    }
    arr_ps[node] = out_arr;
  }

  double max_delay = 0.0;
  Abc_NtkForEachPo(mapped_ntk, obj, idx) {
    auto it = arr_ps.find(abc::Abc_ObjFanin0(obj));
    if (it != arr_ps.end()) {
      double d = it->second;
      if (po_down_ps && static_cast<size_t>(idx) < po_down_ps->size()) {
        d += std::max(0.0, static_cast<double>((*po_down_ps)[static_cast<size_t>(idx)]));
      }
      max_delay = std::max(max_delay, d);
    }
  }
  abc::Vec_PtrFree(topo);
  return max_delay;
}

/// Pre-indexed same-function drive-strength ladder over the active ABC Mio library,
/// used for PR #600-style post-map critical-path upsizing inside resynthesizeConePareto.
struct MioGateInfo {
  abc::Mio_Gate_t* gate = nullptr;
  double area_um2 = 0.0;
  double avg_slope = 0.0;
  int n_pins = 0;
  double cin[6] = {};
  double r_block[6] = {};
  double r_slope[6] = {};
  double f_block[6] = {};
  double f_slope[6] = {};
};

struct MioDriveLadder {
  std::vector<MioGateInfo> gates;
  std::unordered_map<abc::Mio_Gate_t*, int> gate_to_idx;
  std::vector<std::vector<int>> groups;  // each group sorted weak->strong (area asc, slope desc)
  std::vector<std::pair<int, int>> gate_group_pos;  // gate_idx -> (group_idx, pos_in_group)
};

MioDriveLadder buildMioDriveLadder(const ieco::DesignView& design,
                                   const BuiltGenlib& genlib,
                                   abc::Mio_Library_t* pLib) {
  MioDriveLadder ladder;
  if (!pLib) return ladder;

  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  std::unordered_map<std::string, std::vector<int>> by_func;

  for (const auto& [gname, mid] : genlib.gate_name_to_master) {
    if (gname == "_CONST0_" || gname == "_CONST1_") continue;
    abc::Mio_Gate_t* g =
        abc::Mio_LibraryReadGateByName(pLib, const_cast<char*>(gname.c_str()), nullptr);
    if (!g) continue;
    const int n_pins = abc::Mio_GateReadPinNum(g);
    if (n_pins <= 0 || n_pins > 6) continue;
    if (ladder.gate_to_idx.count(g)) continue;

    MioGateInfo info;
    info.gate = g;
    info.area_um2 = static_cast<double>(design.masterSize(mid).area()) * inv_dbu2;
    info.n_pins = n_pins;
    double slope_sum = 0.0;
    abc::Mio_Pin_t* mpin = abc::Mio_GateReadPins(g);
    int k = 0;
    for (; mpin != nullptr && k < n_pins; mpin = abc::Mio_PinReadNext(mpin), ++k) {
      info.cin[k] = std::max(0.0, abc::Mio_PinReadInputLoad(mpin));
      info.r_block[k] = abc::Mio_PinReadDelayBlockRise(mpin);
      info.r_slope[k] = abc::Mio_PinReadDelayFanoutRise(mpin);
      info.f_block[k] = abc::Mio_PinReadDelayBlockFall(mpin);
      info.f_slope[k] = abc::Mio_PinReadDelayFanoutFall(mpin);
      slope_sum += 0.5 * (info.r_slope[k] + info.f_slope[k]);
    }
    if (k != n_pins) continue;
    info.avg_slope = slope_sum / static_cast<double>(n_pins);

    const int idx = static_cast<int>(ladder.gates.size());
    ladder.gates.push_back(info);
    ladder.gate_to_idx[g] = idx;

    // Exact 6-var truth table over ordered fanins 0..n_pins-1 guarantees pin-for-pin swap safety.
    const uint64_t truth = static_cast<uint64_t>(abc::Mio_GateReadTruth(g));
    const std::string key = std::to_string(n_pins) + ":" + std::to_string(truth);
    by_func[key].push_back(idx);
  }

  ladder.gate_group_pos.assign(ladder.gates.size(), {-1, -1});
  for (auto& [key, raw_members] : by_func) {
    std::sort(raw_members.begin(), raw_members.end(), [&](int a, int b) {
      const auto& ga = ladder.gates[a];
      const auto& gb = ladder.gates[b];
      const double aa = std::isfinite(ga.area_um2) ? ga.area_um2 : 1e30;
      const double ab = std::isfinite(gb.area_um2) ? gb.area_um2 : 1e30;
      if (aa != ab) return aa < ab;
      const double sa = std::isfinite(ga.avg_slope) ? ga.avg_slope : -1e30;
      const double sb = std::isfinite(gb.avg_slope) ? gb.avg_slope : -1e30;
      if (sa != sb) return sa > sb;
      return std::string_view(abc::Mio_GateReadName(ga.gate)) <
             std::string_view(abc::Mio_GateReadName(gb.gate));
    });
    // Build a strictly faster-drive ladder so every upsize step reduces load sensitivity.
    std::vector<int> clean;
    clean.reserve(raw_members.size());
    for (int gi : raw_members) {
      if (clean.empty() || ladder.gates[gi].avg_slope < ladder.gates[clean.back()].avg_slope * 0.97) {
        clean.push_back(gi);
      }
    }
    if (clean.size() < 2) continue;
    const int grp_idx = static_cast<int>(ladder.groups.size());
    for (int pos = 0; pos < static_cast<int>(clean.size()); ++pos) {
      ladder.gate_group_pos[clean[pos]] = {grp_idx, pos};
    }
    // Also map any dominated starting gate to the first faster rung in this group.
    for (int gi : raw_members) {
      if (ladder.gate_group_pos[gi].first >= 0) continue;
      int next_pos = 0;
      while (next_pos + 1 < static_cast<int>(clean.size()) &&
             ladder.gates[clean[next_pos]].avg_slope >= ladder.gates[gi].avg_slope * 0.97) {
        ++next_pos;
      }
      ladder.gate_group_pos[gi] = {grp_idx, std::max(0, next_pos - 1)};
    }
    ladder.groups.push_back(std::move(clean));
  }
  return ladder;
}

/// Fast Mio critical-path gate upsizer (PR #600 `upsize` / `upsize -D <target>` parity).
/// Mutates `node->pData` in-place on `mapped_ntk` using only truth-table-identical gates
/// from `ladder`, optimizing clamped-load (<=25 fF) Mio delay within `max_area_um2`.
void upsizeMappedMioNtk(abc::Abc_Ntk_t* mapped_ntk,
                        const MioDriveLadder& ladder,
                        double target_delay_ps,
                        double max_area_um2,
                        double max_growth_ratio,
                        const std::vector<float>* po_cap_ff = nullptr) {
  if (!mapped_ntk || !abc::Abc_NtkHasMapping(mapped_ntk) || ladder.groups.empty()) return;
  abc::Vec_Ptr_t* topo = abc::Abc_NtkDfs(mapped_ntk, 0);
  if (!topo) return;
  const int n = Vec_PtrSize(topo);
  if (n == 0) {
    abc::Vec_PtrFree(topo);
    return;
  }

  std::vector<abc::Abc_Obj_t*> nodes(n, nullptr);
  std::unordered_map<abc::Abc_Obj_t*, int> obj_to_idx;
  obj_to_idx.reserve(static_cast<size_t>(n) * 2u + 16u);
  for (int i = 0; i < n; ++i) {
    nodes[i] = static_cast<abc::Abc_Obj_t*>(Vec_PtrEntry(topo, i));
    obj_to_idx[nodes[i]] = i;
  }
  abc::Vec_PtrFree(topo);

  std::vector<int> cur_gidx(n, -1);
  std::vector<std::array<int, 6>> fanins(n);
  std::vector<int> fanin_cnt(n, 0);
  std::vector<std::vector<std::pair<int, int>>> fanouts(n);
  double cur_area_um2 = 0.0;

  for (int i = 0; i < n; ++i) {
    fanins[i].fill(-1);
    auto* g = static_cast<abc::Mio_Gate_t*>(nodes[i]->pData);
    auto git = ladder.gate_to_idx.find(g);
    if (git != ladder.gate_to_idx.end()) {
      cur_gidx[i] = git->second;
      cur_area_um2 += ladder.gates[git->second].area_um2;
    }
    const int nf = std::min(6, abc::Abc_ObjFaninNum(nodes[i]));
    fanin_cnt[i] = nf;
    for (int k = 0; k < nf; ++k) {
      abc::Abc_Obj_t* fi_obj = abc::Abc_ObjFanin(nodes[i], k);
      auto fit = obj_to_idx.find(fi_obj);
      if (fit != obj_to_idx.end()) {
        fanins[i][k] = fit->second;
        fanouts[fit->second].emplace_back(i, k);
      }
    }
  }

  const double base_area_um2 = cur_area_um2;
  double eff_area_cap = max_area_um2;
  if (max_growth_ratio > 0.0 && base_area_um2 > 0.0) {
    const double growth_cap = base_area_um2 * (1.0 + max_growth_ratio);
    eff_area_cap = (eff_area_cap > 0.0) ? std::min(eff_area_cap, growth_cap) : growth_cap;
  }

  std::vector<double> po_load_pf(n, 0.0);
  std::vector<uint8_t> is_po(n, 0);
  abc::Abc_Obj_t* po_obj = nullptr;
  int po_idx = 0;
  Abc_NtkForEachPo(mapped_ntk, po_obj, po_idx) {
    auto it = obj_to_idx.find(abc::Abc_ObjFanin0(po_obj));
    if (it != obj_to_idx.end()) {
      is_po[it->second] = 1;
      const double real_po_pf =
          (po_cap_ff && static_cast<size_t>(po_idx) < po_cap_ff->size() &&
           std::isfinite((*po_cap_ff)[static_cast<size_t>(po_idx)]) &&
           (*po_cap_ff)[static_cast<size_t>(po_idx)] > 0.0f)
              ? static_cast<double>((*po_cap_ff)[static_cast<size_t>(po_idx)]) * 1e-3
              : 0.005;
      po_load_pf[it->second] += real_po_pf;
    }
  }

  auto pinDelay = [&](int gidx, int k, double lpf) -> double {
    const auto& gi = ladder.gates[gidx];
    const double dr = gi.r_block[k] + gi.r_slope[k] * lpf;
    const double df = gi.f_block[k] + gi.f_slope[k] * lpf;
    return std::max(dr, df);
  };

  std::vector<double> raw_load(n, 0.0);
  std::vector<double> lpf(n, 0.0);
  std::vector<double> arr(n, 0.0);
  std::vector<double> req(n, 0.0);
  std::vector<double> slack(n, 0.0);

  auto evalForward = [&]() -> double {
    for (int i = 0; i < n; ++i) {
      double ld = po_load_pf[i];
      for (const auto& [v, k] : fanouts[i]) {
        const int vg = cur_gidx[v];
        if (vg >= 0 && k < ladder.gates[vg].n_pins) {
          ld += ladder.gates[vg].cin[k];
        } else {
          auto* g = static_cast<abc::Mio_Gate_t*>(nodes[v]->pData);
          if (g) {
            abc::Mio_Pin_t* mp = abc::Mio_GateReadPins(g);
            for (int p = 0; mp && p < k; ++p) mp = abc::Mio_PinReadNext(mp);
            if (mp) ld += std::max(0.0, abc::Mio_PinReadInputLoad(mp));
          }
        }
      }
      raw_load[i] = ld;
      lpf[i] = po_cap_ff ? ld : std::min(ld, 0.025);
    }

    double max_d = 0.0;
    for (int i = 0; i < n; ++i) {
      double out_a = 0.0;
      const int gi = cur_gidx[i];
      if (gi >= 0) {
        const int nf = std::min(fanin_cnt[i], ladder.gates[gi].n_pins);
        for (int k = 0; k < nf; ++k) {
          const double in_a = (fanins[i][k] >= 0) ? arr[fanins[i][k]] : 0.0;
          out_a = std::max(out_a, in_a + pinDelay(gi, k, lpf[i]));
        }
      } else {
        auto* g = static_cast<abc::Mio_Gate_t*>(nodes[i]->pData);
        if (g) {
          abc::Mio_Pin_t* mp = abc::Mio_GateReadPins(g);
          for (int k = 0; mp && k < fanin_cnt[i]; mp = abc::Mio_PinReadNext(mp), ++k) {
            const double in_a = (fanins[i][k] >= 0) ? arr[fanins[i][k]] : 0.0;
            const double dr = abc::Mio_PinReadDelayBlockRise(mp) +
                              abc::Mio_PinReadDelayFanoutRise(mp) * lpf[i];
            const double df = abc::Mio_PinReadDelayBlockFall(mp) +
                              abc::Mio_PinReadDelayFanoutFall(mp) * lpf[i];
            out_a = std::max(out_a, in_a + std::max(dr, df));
          }
        }
      }
      arr[i] = out_a;
      if (is_po[i]) max_d = std::max(max_d, out_a);
    }
    return max_d;
  };

  double best_delay = evalForward();
  std::vector<int> best_gidx = cur_gidx;
  int stall_iters = 0;

  constexpr int kMaxIters = 24;
  for (int iter = 0; iter < kMaxIters; ++iter) {
    const double cur_delay = (iter == 0) ? best_delay : evalForward();
    if (cur_delay < best_delay - 0.05) {
      best_delay = cur_delay;
      best_gidx = cur_gidx;
      stall_iters = 0;
    } else if (iter > 0) {
      if (++stall_iters >= 2) break;
    }
    if (target_delay_ps > 0.0 && cur_delay <= target_delay_ps + 0.05) break;

    const double eff_target =
        (target_delay_ps > 0.0) ? target_delay_ps : (cur_delay * 0.96);
    std::fill(req.begin(), req.end(), std::numeric_limits<double>::infinity());
    for (int i = 0; i < n; ++i) {
      if (is_po[i]) req[i] = eff_target;
    }
    for (int i = n - 1; i >= 0; --i) {
      if (!std::isfinite(req[i])) continue;
      const int gi = cur_gidx[i];
      if (gi >= 0) {
        const int nf = std::min(fanin_cnt[i], ladder.gates[gi].n_pins);
        for (int k = 0; k < nf; ++k) {
          const int fi = fanins[i][k];
          if (fi >= 0) {
            req[fi] = std::min(req[fi], req[i] - pinDelay(gi, k, lpf[i]));
          }
        }
      } else {
        auto* g = static_cast<abc::Mio_Gate_t*>(nodes[i]->pData);
        if (g) {
          abc::Mio_Pin_t* mp = abc::Mio_GateReadPins(g);
          for (int k = 0; mp && k < fanin_cnt[i]; mp = abc::Mio_PinReadNext(mp), ++k) {
            const int fi = fanins[i][k];
            if (fi >= 0) {
              const double dr = abc::Mio_PinReadDelayBlockRise(mp) +
                                abc::Mio_PinReadDelayFanoutRise(mp) * lpf[i];
              const double df = abc::Mio_PinReadDelayBlockFall(mp) +
                                abc::Mio_PinReadDelayFanoutFall(mp) * lpf[i];
              req[fi] = std::min(req[fi], req[i] - std::max(dr, df));
            }
          }
        }
      }
    }

    struct UpgradeCand {
      int node_idx = -1;
      int new_gidx = -1;
      double delta_area = 0.0;
      double score = 0.0;
    };
    std::vector<UpgradeCand> cands;
    const double crit_slack_ceil = (target_delay_ps > 0.0) ? -1.0 : (0.015 * cur_delay);

    for (int i = 0; i < n; ++i) {
      slack[i] = req[i] - arr[i];
      if (!std::isfinite(slack[i]) || slack[i] >= crit_slack_ceil) continue;
      const int gi = cur_gidx[i];
      if (gi < 0) continue;
      const auto [grp, pos] = ladder.gate_group_pos[gi];
      if (grp < 0 || pos + 1 >= static_cast<int>(ladder.groups[grp].size())) continue;

      const auto& group = ladder.groups[grp];
      const int nf = std::min(fanin_cnt[i], ladder.gates[gi].n_pins);
      double cur_out = 0.0;
      for (int k = 0; k < nf; ++k) {
        const double in_a = (fanins[i][k] >= 0) ? arr[fanins[i][k]] : 0.0;
        cur_out = std::max(cur_out, in_a + pinDelay(gi, k, lpf[i]));
      }

      const int max_step = 4;
      int best_next = -1;
      double best_score = 0.0;
      double best_darea = 0.0;

      for (int step = 1; step <= max_step && pos + step < static_cast<int>(group.size()); ++step) {
        const int ngi = group[pos + step];
        const double d_area = ladder.gates[ngi].area_um2 - ladder.gates[gi].area_um2;
        if (eff_area_cap > 0.0 && d_area > 0.0 && cur_area_um2 + d_area > eff_area_cap) {
          continue;
        }
        double new_out = 0.0;
        for (int k = 0; k < nf; ++k) {
          const int fi = fanins[i][k];
          double in_a = (fi >= 0) ? arr[fi] : 0.0;
          if (fi >= 0 && cur_gidx[fi] >= 0) {
            const double d_cin = ladder.gates[ngi].cin[k] - ladder.gates[gi].cin[k];
            const double new_fi_lpf =
                po_cap_ff ? std::max(0.0, raw_load[fi] + d_cin)
                          : std::min(std::max(0.0, raw_load[fi] + d_cin), 0.025);
            const double fi_pen =
                ladder.gates[cur_gidx[fi]].avg_slope * (new_fi_lpf - lpf[fi]);
            in_a += fi_pen;
          }
          new_out = std::max(new_out, in_a + pinDelay(ngi, k, lpf[i]));
        }
        const double net_gain = cur_out - new_out;
        const bool zero_area_step = (d_area <= 1e-6);
        if (zero_area_step) {
          if (net_gain < 0.25) continue;
        } else {
          if (net_gain < 1.0) continue;
        }
        const double eff_gain_per_um2 =
            zero_area_step ? (net_gain / 0.15) : (net_gain / std::max(0.25, d_area));
        if (!zero_area_step && eff_gain_per_um2 < 1.5) continue;
        const double crit_w =
            1.0 + std::max(0.0, crit_slack_ceil - slack[i]) / std::max(10.0, cur_delay);
        const double sc = eff_gain_per_um2 * crit_w;
        if (best_next < 0 || sc > best_score) {
          best_next = ngi;
          best_score = sc;
          best_darea = d_area;
        }
      }
      if (best_next >= 0) {
        cands.push_back({i, best_next, best_darea, best_score});
      }
    }

    if (cands.empty()) break;
    std::sort(cands.begin(), cands.end(), [](const UpgradeCand& a, const UpgradeCand& b) {
      const double sa = std::isfinite(a.score) ? a.score : -1e30;
      const double sb = std::isfinite(b.score) ? b.score : -1e30;
      if (sa != sb) return sa > sb;
      return a.node_idx < b.node_idx;
    });

    const size_t batch_cap = std::clamp<size_t>(cands.size() / 8u + 4u, 4u, 128u);
    std::vector<uint8_t> touched(n, 0);
    size_t applied = 0;
    for (const auto& c : cands) {
      if (applied >= batch_cap) break;
      if (eff_area_cap > 0.0 && c.delta_area > 0.0 &&
          cur_area_um2 + c.delta_area > eff_area_cap) {
        continue;
      }
      bool adj_touched = false;
      for (int k = 0; k < fanin_cnt[c.node_idx]; ++k) {
        const int fi = fanins[c.node_idx][k];
        if (fi >= 0 && touched[fi]) {
          adj_touched = true;
          break;
        }
      }
      if (adj_touched) continue;
      cur_gidx[c.node_idx] = c.new_gidx;
      cur_area_um2 += c.delta_area;
      touched[c.node_idx] = 1;
      ++applied;
    }
    if (applied == 0) break;
  }

  // Final check & write back best snapshot into mapped_ntk.
  const double final_delay = evalForward();
  if (final_delay < best_delay - 0.05) {
    best_gidx = cur_gidx;
  }
  for (int i = 0; i < n; ++i) {
    if (best_gidx[i] >= 0) {
      nodes[i]->pData = ladder.gates[best_gidx[i]].gate;
    }
  }
}

// IF consumes every entry of pTimesReq when pManTime is present. Zero
// makes every output late, whereas map -D needs zero to use its own target.
// Use a bounded per-PO required offset derived from `cone.po_downstream_ps`
// (clamped so cross-clock/IO outliers never distort reg2reg paths) while
// guiding `if -g -K 6` toward the truly slack-critical PO on multi-output cones!
void prepareIfTiming(abc::Abc_Ntk_t* ntk, const ExtractedCone& cone, float and_ps) {
  if (!ntk) return;
  applyConePiArrivalsToAbcNtkLocked(ntk, cone, and_ps, /*update_ci_levels=*/false);
  if (!ntk->pManTime) return;
  const float bound = (abc::Abc_NtkLevel(ntk) + 1.0f) * ntk->AndGateDelay;
  abc::Abc_NtkTimeSetDefaultRequired(ntk, bound, bound);

  bool use_po_offsets =
      cone.has_po_downstream && cone.po_downstream_ps.size() == cone.po_nets.size() &&
      cone.po_nets.size() > 1u;
  float max_down = 0.0f;
  if (use_po_offsets) {
    bool any_valid = false;
    for (float d : cone.po_downstream_ps) {
      if (std::isfinite(d) && d >= 0.0f && d < 1e6f) {
        max_down = any_valid ? std::max(max_down, d) : d;
        any_valid = true;
      }
    }
    if (!any_valid) use_po_offsets = false;
  }
  const float max_spread = std::max(4.0f * std::max(1.0f, and_ps), 0.5f * bound);

  abc::Abc_Obj_t* po = nullptr;
  int i = 0;
  Abc_NtkForEachCo(ntk, po, i) {
    float req = bound;
    if (use_po_offsets && i >= 0 && static_cast<size_t>(i) < cone.po_downstream_ps.size()) {
      const float d = cone.po_downstream_ps[static_cast<size_t>(i)];
      if (std::isfinite(d) && d >= 0.0f && d < 1e6f) {
        const float rel_slack = std::clamp(max_down - d, 0.0f, max_spread);
        req = bound + rel_slack;
      }
    }
    abc::Abc_NtkTimeSetRequired(ntk, abc::Abc_ObjId(po), req, req);
  }
}

/// Exact physical LEF area (um^2) of a mapped ABC network.
/// Optionally also reports non-buffer logic area & gate count (excluding temporary
/// `buffer -c` BUFs that Midplace `removeRedundantBuffers` immediately strips before
/// spatial HFN synthesis!).
bool measureMappedPhysicalAreaUm2(const ieco::DesignView& design,
                                  const ieco::TimingView& timing,
                                  const BuiltGenlib& genlib,
                                  abc::Abc_Ntk_t* mapped_ntk,
                                  double& out_area_um2,
                                  uint32_t& out_gate_count,
                                  double* out_non_buf_area_um2 = nullptr,
                                  uint32_t* out_non_buf_gates = nullptr) {
  out_area_um2 = 0.0;
  out_gate_count = 0;
  if (out_non_buf_area_um2) *out_non_buf_area_um2 = 0.0;
  if (out_non_buf_gates) *out_non_buf_gates = 0;
  if (!mapped_ntk || !abc::Abc_NtkHasMapping(mapped_ntk)) return false;
  abc::Vec_Ptr_t* topo = abc::Abc_NtkDfs(mapped_ntk, 0);
  if (!topo) return false;
  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  for (int i = 0; i < Vec_PtrSize(topo); ++i) {
    auto* node = static_cast<abc::Abc_Obj_t*>(Vec_PtrEntry(topo, i));
    auto* gate = static_cast<abc::Mio_Gate_t*>(node->pData);
    if (!gate) {
      abc::Vec_PtrFree(topo);
      return false;
    }
    const std::string gname(abc::Mio_GateReadName(gate));
    auto mit = genlib.gate_name_to_master.find(gname);
    if (mit == genlib.gate_name_to_master.end()) {
      abc::Vec_PtrFree(topo);
      return false;
    }
    const double a = static_cast<double>(design.masterSize(mit->second).area()) * inv_dbu2;
    out_area_um2 += a;
    ++out_gate_count;
    if (!timing.isMasterBuffer(mit->second)) {
      if (out_non_buf_area_um2) *out_non_buf_area_um2 += a;
      if (out_non_buf_gates) ++(*out_non_buf_gates);
    }
  }
  abc::Vec_PtrFree(topo);
  return true;
}

/// Compute apples-to-apples baseline Mio delay (ps) on the original cone using
/// the exact same linearized 2 fF / 22 fF NLDM pin-arc model as buildGenlibFromIeco.
double measureOrigConeMioDelayPs(const ieco::DesignView& design,
                                 const ieco::TimingView& timing,
                                 const ExtractedCone& cone,
                                 bool include_po_downstream = false) {
  struct LinArc {
    double r_block = 20.0, r_slope = 1000.0;
    double f_block = 20.0, f_slope = 1000.0;
  };
  std::unordered_map<uint64_t, LinArc> arc_cache;
  auto getArc = [&](ieco::MasterId mid, const std::string& in_t,
                    const std::string& out_t) -> LinArc {
    const uint64_t key = (static_cast<uint64_t>(mid) << 32) ^
                         static_cast<uint64_t>(std::hash<std::string>{}(in_t));
    auto it = arc_cache.find(key);
    if (it != arc_cache.end()) return it->second;
    LinArc la;
    constexpr float c1_f = 0.002e-12f;
    constexpr float c2_f = 0.022e-12f;
    constexpr float probe_slew_s = 20e-12f;
    const auto r1 = timing.predictCellArc(mid, in_t, out_t, c1_f, probe_slew_s,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto r2 = timing.predictCellArc(mid, in_t, out_t, c2_f, probe_slew_s,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto f1 = timing.predictCellArc(mid, in_t, out_t, c1_f, probe_slew_s,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    const auto f2 = timing.predictCellArc(mid, in_t, out_t, c2_f, probe_slew_s,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    if (r1.valid && r2.valid) {
      const double d1 = r1.delay_s * 1e12, d2 = r2.delay_s * 1e12;
      la.r_slope = std::max(1.0, (d2 - d1) / ((c2_f - c1_f) * 1e12));
      la.r_block = std::max(0.5, d1 - la.r_slope * (c1_f * 1e12));
    }
    la.f_slope = la.r_slope;
    la.f_block = la.r_block;
    if (f1.valid && f2.valid) {
      const double d1 = f1.delay_s * 1e12, d2 = f2.delay_s * 1e12;
      la.f_slope = std::max(1.0, (d2 - d1) / ((c2_f - c1_f) * 1e12));
      la.f_block = std::max(0.5, d1 - la.f_slope * (c1_f * 1e12));
    }
    arc_cache.emplace(key, la);
    return la;
  };

  std::unordered_map<ieco::NetId, double> load_pf;
  load_pf.reserve(cone.cone_insts.size() + cone.pi_nets.size() + 16u);
  for (ieco::InstId iid : cone.cone_insts) {
    const ieco::MasterId mid = design.instMaster(iid);
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId) continue;
      const std::string tn(design.pinTermName(p));
      const float cin_f =
          std::max(timing.masterPinCap(mid, tn, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                   timing.masterPinCap(mid, tn, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      const double cin_pf = (std::isfinite(cin_f) && cin_f > 0.0f) ? (cin_f * 1e12) : 0.002;
      load_pf[nid] += cin_pf;
    }
  }
  const std::unordered_set<ieco::InstId> cone_set(cone.cone_insts.begin(), cone.cone_insts.end());
  for (ieco::NetId pon : cone.po_nets) {
    // Use real measured external PO capacitance instead of nominal 5 fF.
    const float tot_f = timing.netTotalCap(pon, ieco::CornerMode::kLate);
    if (std::isfinite(tot_f) && tot_f > 0.0f) {
      const double tot_pf = static_cast<double>(tot_f) * 1e12;
      load_pf[pon] = std::max(load_pf[pon], tot_pf);
    } else {
      load_pf[pon] += 0.005;
    }
  }
  (void)cone_set;

  std::unordered_map<ieco::NetId, double> arr_ps;
  arr_ps.reserve(cone.cone_insts.size() + cone.pi_nets.size() + 16u);
  for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
    double init_arr_ps = 0.0;
    if (cone.has_pi_arrivals && i < cone.pi_arrival_ps.size()) {
      init_arr_ps = std::max(0.0, static_cast<double>(std::max(cone.pi_arrival_ps[i].first,
                                                               cone.pi_arrival_ps[i].second)));
    }
    arr_ps[cone.pi_nets[i]] = init_arr_ps;
  }

  for (ieco::InstId iid : cone.cone_insts) {
    const ieco::MasterId mid = design.instMaster(iid);
    ieco::NetId out_net = ieco::kInvalidId;
    std::string out_term;
    for (ieco::PinId p : design.instPins(iid)) {
      if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
        out_net = design.pinNet(p);
        out_term = std::string(design.pinTermName(p));
        break;
      }
    }
    if (out_net == ieco::kInvalidId || out_term.empty()) continue;
    const double lpf = load_pf[out_net];  // Unclamped physical load
    double out_arr = 0.0;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::NetId in_net = design.pinNet(p);
      const std::string in_term(design.pinTermName(p));
      const LinArc la = getArc(mid, in_term, out_term);
      const double dr = la.r_block + la.r_slope * lpf;
      const double df = la.f_block + la.f_slope * lpf;
      out_arr = std::max(out_arr, arr_ps[in_net] + std::max(dr, df));
    }
    arr_ps[out_net] = out_arr;
  }

  double max_delay = 0.0;
  for (size_t i = 0; i < cone.po_nets.size(); ++i) {
    auto it = arr_ps.find(cone.po_nets[i]);
    if (it != arr_ps.end()) {
      double d = it->second;
      if (include_po_downstream && cone.has_po_downstream && i < cone.po_downstream_ps.size()) {
        d += std::max(0.0, static_cast<double>(cone.po_downstream_ps[i]));
      }
      max_delay = std::max(max_delay, d);
    }
  }
  return max_delay;
}

/// Count exact feedthrough / shared-driver `_po_buf` cells that convertMappedNtkToCone()
/// will materialize for `mapped_ntk`, so Pareto area/util/gate-count matches post-splice 1:1.
uint32_t countRequiredPoBuffers(abc::Abc_Ntk_t* mapped_ntk) {
  if (!mapped_ntk) return 0;
  std::unordered_set<abc::Abc_Obj_t*> used_drvs;
  uint32_t po_bufs = 0;
  abc::Abc_Obj_t* obj = nullptr;
  int idx = 0;
  Abc_NtkForEachPo(mapped_ntk, obj, idx) {
    abc::Abc_Obj_t* drv = abc::Abc_ObjFanin0(obj);
    if (!drv) continue;
    if (abc::Abc_ObjIsCi(drv) || !used_drvs.insert(drv).second) {
      ++po_bufs;
    }
  }
  return po_bufs;
}

/// Convert a mapped ABC network into an ieco::MappedCone with spatially coherent
/// fanin-barycenter gate coordinates (clamped to coreBox).
bool convertMappedNtkToCone(const ieco::DesignView& design,
                            const ieco::TimingView& timing,
                            const BuiltGenlib& genlib,
                            const ExtractedCone& cone,
                            abc::Abc_Ntk_t* mapped_ntk,
                            const std::string& name_prefix,
                            ieco::MappedCone& out_mc,
                            double& out_mapped_area_um2,
                            std::string& out_err) {
  ieco::MappedCone mc;
  mc.input_nets = cone.pi_nets;
  mc.output_nets = cone.po_nets;
  mc.name_prefix = name_prefix;
  const uint32_t num_inputs = static_cast<uint32_t>(mc.input_nets.size());
  const auto core = design.coreBox();

  auto clampToCore = [&](int64_t x, int64_t y) -> ieco::PointDbu {
    if (core.width() <= 0 || core.height() <= 0) return cone.centroid_dbu;
    const int32_t cx = static_cast<int32_t>(
        std::clamp<int64_t>(x, core.xl, std::max<int64_t>(core.xl, core.xh - 1)));
    const int32_t cy = static_cast<int32_t>(
        std::clamp<int64_t>(y, core.yl, std::max<int64_t>(core.yl, core.yh - 1)));
    return {cx, cy};
  };

  std::vector<ieco::PointDbu> sig_loc(num_inputs, cone.centroid_dbu);
  for (uint32_t i = 0; i < num_inputs; ++i) {
    const ieco::PinId drv = design.netDriverPin(cone.pi_nets[i]);
    if (drv != ieco::kInvalidId && design.isPinAlive(drv)) {
      sig_loc[i] = design.pinLocation(drv);
    }
  }

  // P0-A: bind PIs strictly by immutable BoundaryManifest name lookup (never raw index!).
  const BoundaryManifest manifest = buildBoundaryManifest(cone);
  if (static_cast<size_t>(abc::Abc_NtkPiNum(mapped_ntk)) != manifest.pi_nets.size() ||
      static_cast<size_t>(abc::Abc_NtkPoNum(mapped_ntk)) != manifest.po_nets.size()) {
    out_err = "mapped network PI/PO count mismatch against boundary manifest";
    return false;
  }
  std::unordered_map<abc::Abc_Obj_t*, uint32_t> obj_to_sig;
  std::vector<uint8_t> seen_pi(num_inputs, 0);
  abc::Abc_Obj_t* obj = nullptr;
  int idx = 0;
  Abc_NtkForEachPi(mapped_ntk, obj, idx) {
    const char* raw_nm = abc::Abc_ObjName(obj);
    if (!raw_nm) {
      out_err = "mapped network PI missing name";
      return false;
    }
    auto mit = manifest.pi_name_to_idx.find(raw_nm);
    if (mit == manifest.pi_name_to_idx.end() || seen_pi[mit->second]) {
      out_err = std::string("mapped network PI manifest mismatch: ") + raw_nm;
      return false;
    }
    seen_pi[mit->second] = 1;
    obj_to_sig[obj] = mit->second;
  }

  abc::Vec_Ptr_t* topo = abc::Abc_NtkDfs(mapped_ntk, 0);
  if (!topo) {
    out_err = "Abc_NtkDfs returned null";
    return false;
  }

  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  double mapped_area_um2 = 0.0;
  sig_loc.reserve(num_inputs + static_cast<size_t>(Vec_PtrSize(topo)) + mc.output_nets.size());

  for (int i = 0; i < Vec_PtrSize(topo); ++i) {
    auto* node = static_cast<abc::Abc_Obj_t*>(Vec_PtrEntry(topo, i));
    auto* gate = static_cast<abc::Mio_Gate_t*>(node->pData);
    if (!gate) {
      abc::Vec_PtrFree(topo);
      out_err = "mapped node missing Mio_Gate_t";
      return false;
    }
    const std::string gname(abc::Mio_GateReadName(gate));
    auto mit = genlib.gate_name_to_master.find(gname);
    if (mit == genlib.gate_name_to_master.end()) {
      abc::Vec_PtrFree(topo);
      out_err = "mapped gate not in design library: " + gname;
      return false;
    }

    const ieco::MasterId mid = mit->second;
    if (timing.isMasterMacro(mid)) {
      abc::Vec_PtrFree(topo);
      out_err = "mapped gate is a Liberty macro: " + gname;
      return false;
    }
    const auto out_it = genlib.master_output_term.find(mid);
    if (out_it == genlib.master_output_term.end()) {
      abc::Vec_PtrFree(topo);
      out_err = "missing output term for master: " + gname;
      return false;
    }

    ieco::MappedConeNode mnode;
    mnode.master = mid;
    mnode.name_hint = name_prefix + "_g";
    mnode.output_port_name = out_it->second;

    int64_t sx = 0, sy = 0;
    int fanin_cnt = 0;
    abc::Mio_Pin_t* mpin = abc::Mio_GateReadPins(gate);
    int fi = 0;
    for (; mpin != nullptr && fi < abc::Abc_ObjFaninNum(node);
         mpin = abc::Mio_PinReadNext(mpin), ++fi) {
      abc::Abc_Obj_t* fanin = abc::Abc_ObjFanin(node, fi);
      auto sit = obj_to_sig.find(fanin);
      if (sit == obj_to_sig.end()) {
        abc::Vec_PtrFree(topo);
        out_err = "fanin signal not mapped for gate: " + gname;
        return false;
      }
      const uint32_t f_sig = sit->second;
      mnode.input_connections.emplace_back(std::string(abc::Mio_PinReadName(mpin)), f_sig);
      if (f_sig < sig_loc.size()) {
        sx += sig_loc[f_sig].x;
        sy += sig_loc[f_sig].y;
        ++fanin_cnt;
      }
    }
    if (fi != abc::Abc_ObjFaninNum(node)) {
      abc::Vec_PtrFree(topo);
      out_err = "fanin count mismatch for gate: " + gname;
      return false;
    }

    mnode.location = (fanin_cnt > 0) ? clampToCore(sx / fanin_cnt, sy / fanin_cnt) : cone.centroid_dbu;
    const uint32_t sig_id = num_inputs + static_cast<uint32_t>(mc.nodes.size());
    obj_to_sig[node] = sig_id;
    sig_loc.push_back(mnode.location);
    mapped_area_um2 += static_cast<double>(design.masterSize(mid).area()) * inv_dbu2;
    mc.nodes.push_back(std::move(mnode));
  }
  abc::Vec_PtrFree(topo);

  std::unordered_set<uint32_t> used_po_sigs;
  std::vector<uint8_t> seen_po(mc.output_nets.size(), 0);
  const ieco::MasterId buf_mid = findSmallestBuffer(design, timing, genlib);
  mc.output_driver_signals.resize(mc.output_nets.size(), 0);
  Abc_NtkForEachPo(mapped_ntk, obj, idx) {
    const char* raw_nm = abc::Abc_ObjName(obj);
    if (!raw_nm) {
      out_err = "mapped network PO missing name";
      return false;
    }
    auto po_it = manifest.po_name_to_idx.find(raw_nm);
    if (po_it == manifest.po_name_to_idx.end() || seen_po[po_it->second]) {
      out_err = std::string("mapped network PO manifest mismatch: ") + raw_nm;
      return false;
    }
    const size_t po_slot = po_it->second;
    seen_po[po_slot] = 1;
    abc::Abc_Obj_t* drv = abc::Abc_ObjFanin0(obj);
    auto sit = obj_to_sig.find(drv);
    if (sit == obj_to_sig.end()) {
      out_err = "PO driver signal missing";
      return false;
    }
    uint32_t sig = sit->second;
    if (sig < num_inputs || !used_po_sigs.insert(sig).second) {
      if (buf_mid == ieco::kInvalidId) {
        out_err = "feedthrough/shared PO requires a buffer master in genlib";
        return false;
      }
      const auto& buf_ins = genlib.master_input_order.at(buf_mid);
      const auto& buf_out = genlib.master_output_term.at(buf_mid);
      ieco::MappedConeNode bnode;
      bnode.master = buf_mid;
      bnode.location = (sig < sig_loc.size()) ? sig_loc[sig] : cone.centroid_dbu;
      bnode.name_hint = name_prefix + "_po_buf";
      bnode.input_connections.emplace_back(buf_ins.front(), sig);
      bnode.output_port_name = buf_out;
      sig = num_inputs + static_cast<uint32_t>(mc.nodes.size());
      used_po_sigs.insert(sig);
      sig_loc.push_back(bnode.location);
      mapped_area_um2 += static_cast<double>(design.masterSize(buf_mid).area()) * inv_dbu2;
      mc.nodes.push_back(std::move(bnode));
    }
    mc.output_driver_signals[po_slot] = sig;
  }
  for (uint8_t s : seen_po) {
    if (!s) {
      out_err = "mapped network missing manifest PO";
      return false;
    }
  }

  out_mc = std::move(mc);
  out_mapped_area_um2 = mapped_area_um2;
  return true;
}

#endif  // ECC_PLACEOPT_HAS_ABC

}  // namespace

ConeResynResult resynthesizeCone(const ieco::DesignView& design,
                                 const ieco::TimingView& timing,
                                 const BuiltGenlib& genlib,
                                 const ExtractedCone& cone,
                                 const ConeResynOptions& opts) {
  ConeResynResult res;
  res.orig_gate_count = static_cast<uint32_t>(cone.cone_insts.size());
  res.orig_area_um2 = cone.orig_physical_area_um2;

#if !ECC_PLACEOPT_HAS_ABC
  (void)design;
  (void)timing;
  (void)genlib;
  (void)opts;
  res.message = "built without ECC_PLACEOPT_HAS_ABC";
  return res;
#else
  if (!cone.valid() || genlib.gate_count == 0) {
    res.message = "invalid cone or empty genlib";
    return res;
  }

  std::lock_guard<std::mutex> lock(abcGlobalMutex());
  ensureAbcStarted();
  // Install PR #600 Abc_SclProduceGenlibStrSimple-equivalent unit-delay X0P5 genlib for
  // topological mapping, and parse the full multi-drive NLDM timing_lib locally for exact
  // critical-path upsizing and clamped-load delay evaluation.
  const bool use_unit_map = !genlib.map_genlib_text.empty();
  if (use_unit_map) {
    if (!installGenlibTextIntoAbcLocked(genlib.map_genlib_text, "ieco_map.genlib")) {
      res.message = "failed to install unit-delay map genlib into ABC";
      return res;
    }
  } else if (!installGenlibIntoAbcLocked(genlib)) {
    res.message = "failed to install genlib into ABC";
    return res;
  }

  struct OwnedMioLib {
    abc::Mio_Library_t* lib = nullptr;
    ~OwnedMioLib() {
      if (lib) abc::Mio_LibraryDelete(lib);
    }
  } owned_timing_lib;
  abc::Mio_Library_t* timing_mio =
      static_cast<abc::Mio_Library_t*>(abc::Abc_FrameReadLibGen());
  if (use_unit_map) {
    std::vector<char> tbuf(genlib.genlib_text.begin(), genlib.genlib_text.end());
    tbuf.push_back('\0');
    owned_timing_lib.lib = abc::Mio_LibraryReadBuffer(tbuf.data(), 0, nullptr, 0, 0);
    if (!owned_timing_lib.lib) {
      res.message = "failed to parse full NLDM timing genlib in ABC";
      return res;
    }
    timing_mio = owned_timing_lib.lib;
  }

  abc::Abc_Frame_t* frame = abc::Abc_FrameGetGlobalFrame();
  abc::Abc_Ntk_t* orig_aig = extractConeToAbcAigLocked(design, timing, cone);
  if (!orig_aig) {
    res.message = "failed to extract cone to ABC AIG";
    return res;
  }
  const float base_po_ref_ps = 0.0f;

  // Keep a golden AIG duplicate for formal CEC verification
  abc::Abc_Ntk_t* golden_aig = abc::Abc_NtkDup(orig_aig);
  abc::Abc_FrameReplaceCurrentNetwork(frame, orig_aig);

  // Run delay-oriented AIG resynthesis + mapping (explicitly WITHOUT `-A` — PR #600 fix!)
  std::ostringstream map_cmd;
  map_cmd.imbue(std::locale::classic());
  map_cmd << "balance; rewrite -l; refactor -l; balance; ";
  if (opts.target_delay_ps > 0.0 && std::isfinite(opts.target_delay_ps)) {
    map_cmd << "map -D " << std::fixed << std::setprecision(2) << opts.target_delay_ps;
  } else {
    map_cmd << "map";
  }

  if (abc::Cmd_CommandExecute(frame, map_cmd.str().c_str()) != 0) {
    abc::Abc_NtkDelete(golden_aig);
    res.message = "ABC resyn/map command failed";
    return res;
  }

  abc::Abc_Ntk_t* mapped_ntk = abc::Abc_FrameReadNtk(frame);
  if (!mapped_ntk || !abc::Abc_NtkHasMapping(mapped_ntk)) {
    abc::Abc_NtkDelete(golden_aig);
    res.message = "ABC did not produce a mapped network";
    return res;
  }

  // Formal combinational equivalence check via Abc_NtkDarCec (100% formal guarantee!)
  if (opts.verify_cec) {
    abc::Abc_Ntk_t* mapped_copy = abc::Abc_NtkDup(mapped_ntk);
    abc::Abc_Ntk_t* mapped_aig = abc::Abc_NtkStrash(mapped_copy, 0, 1, 0);
    abc::Abc_NtkDelete(mapped_copy);
    if (!mapped_aig) {
      abc::Abc_NtkDelete(golden_aig);
      res.message = "failed to strash mapped network for CEC";
      return res;
    }
    // Run CEC on disposable duplicates of BOTH golden_aig and mapped_aig so
    // Abc_NtkCompareSignals() lexical sorting can never mutate caller-owned networks.
    abc::Abc_Ntk_t* golden_dup = abc::Abc_NtkDup(golden_aig);
    const int cec_ok =
        golden_dup ? abc::Abc_NtkDarCec(golden_dup, mapped_aig, 0, 0, 0) : 0;
    if (golden_dup) abc::Abc_NtkDelete(golden_dup);
    abc::Abc_NtkDelete(mapped_aig);
    if (cec_ok != 1) {
      abc::Abc_NtkDelete(golden_aig);
      res.message = "ABC formal CEC failed";
      return res;
    }
    res.cec_passed = true;
  }
  abc::Abc_NtkDelete(golden_aig);

  // Convert mapped Abc_Ntk_t into ieco::MappedCone via manifest-verified converter.
  ieco::MappedCone mc;
  double mapped_area_um2 = 0.0;
  std::string conv_err;
  if (!convertMappedNtkToCone(design, timing, genlib, cone, mapped_ntk, opts.name_prefix, mc,
                              mapped_area_um2, conv_err)) {
    res.message = conv_err;
    return res;
  }

  res.mapped_gate_count = static_cast<uint32_t>(mc.nodes.size());
  res.mapped_area_um2 = mapped_area_um2;
  if (opts.max_area_ratio > 0.0 && res.orig_area_um2 > 0.0 &&
      mapped_area_um2 > res.orig_area_um2 * opts.max_area_ratio) {
    res.message = "mapped physical area exceeded max_area_ratio budget";
    return res;
  }

  res.mapped_cone = std::move(mc);
  res.success = true;
  return res;
#endif
}

#if ECC_PLACEOPT_HAS_ABC
struct AbcSclFrameGuard {
  abc::Abc_Frame_t* frame = nullptr;
  explicit AbcSclFrameGuard(abc::Abc_Frame_t* f) : frame(f) {}
  ~AbcSclFrameGuard() {
    if (frame) {
      frame->pLibScl = nullptr;
      if (auto* super = static_cast<abc::Map_SuperLib_t*>(abc::Abc_FrameReadLibSuper())) {
        abc::Map_SuperLibFree(super);
      }
      abc::Abc_FrameSetLibSuper(nullptr);
    }
  }
  AbcSclFrameGuard(const AbcSclFrameGuard&) = delete;
  AbcSclFrameGuard& operator=(const AbcSclFrameGuard&) = delete;
};

struct ConeBoundaryLoad {
  std::vector<std::pair<float, float>> po_cap_ff;
  std::vector<std::pair<float, float>> pi_slew_ps;
};

ConeBoundaryLoad measureBoundaryLoad(const ieco::DesignView& design, const ieco::TimingView& timing,
                                     const ExtractedCone& cone) {
  constexpr auto late = ieco::CornerMode::kLate;
  ConeBoundaryLoad result;
  std::unordered_set<ieco::InstId> inside(cone.cone_insts.begin(), cone.cone_insts.end());
  for (size_t idx = 0; idx < cone.po_nets.size(); ++idx) {
    const auto net = cone.po_nets[idx];
    float rise = 0, fall = 0;
    for (auto pin : design.netPins(net)) {
      if (!design.isPinAlive(pin) || pin == design.netDriverPin(net) ||
          (!design.pinIsIoPort(pin) && inside.contains(design.pinInst(pin)))) continue;
      rise += std::max(0.0f, timing.pinInputCap(pin, late, ieco::RiseFall::kRise));
      fall += std::max(0.0f, timing.pinInputCap(pin, late, ieco::RiseFall::kFall));
    }
    float r_ff = rise * 1e15f;
    float f_ff = fall * 1e15f;
    if (cone.po_cap_ceiling_ff.size() == cone.po_nets.size()) {
      const auto [cr, cf] = cone.po_cap_ceiling_ff[idx];
      if (cr > 0.0f) r_ff = std::min(r_ff, cr);
      if (cf > 0.0f) f_ff = std::min(f_ff, cf);
    }
    result.po_cap_ff.emplace_back(r_ff, f_ff);
  }
  if (cone.pi_slew_override_ps.size() == cone.pi_nets.size()) {
    result.pi_slew_ps = cone.pi_slew_override_ps;
  } else {
    for (auto net : cone.pi_nets) {
      const auto pin = design.netDriverPin(net);
      auto slew = [&](ieco::RiseFall rf) {
        const auto s = design.isPinAlive(pin) ? timing.pinSlew(pin, late, rf) : 0.0f;
        return s > 0 && s < 1e-6f ? s * 1e12f : 0.0f;
      };
      result.pi_slew_ps.emplace_back(slew(ieco::RiseFall::kRise), slew(ieco::RiseFall::kFall));
    }
  }
  return result;
}

double measureSclDelayPs(abc::SC_Lib* scl_lib, abc::Abc_Ntk_t* ntk,
                         const std::vector<std::pair<float, float>>* pi_arr_ps = nullptr,
                         const std::vector<float>* po_down_ps = nullptr,
                         double* out_intrinsic_ps = nullptr,
                         double* out_no_po_ps = nullptr,
                         std::vector<double>* out_po_arr_ps = nullptr,
                         const ConeBoundaryLoad* boundary = nullptr) {
  if (out_intrinsic_ps) *out_intrinsic_ps = 0.0;
  if (out_no_po_ps) *out_no_po_ps = 0.0;
  if (out_po_arr_ps) out_po_arr_ps->clear();
  if (!scl_lib || !ntk || !ntk->pManFunc || !abc::Abc_NtkHasMapping(ntk) ||
      abc::Abc_NtkNodeNum(ntk) == 0) {
    return 0.0;
  }
  abc::Abc_Ntk_t* dup = abc::Abc_NtkDupDfs(ntk);
  if (!dup) return 0.0;
  dup->pManFunc = ntk->pManFunc;
  abc::SC_Man* man = abc::Abc_SclManStart(
      scl_lib, dup, scl_lib->default_wire_load != nullptr, 0, 0.0f, 0);
  double delay_ps = 0.0;
  if (man) {
    if (boundary) {
      abc::Abc_Obj_t* port = nullptr;
      int idx = 0;
      Abc_NtkForEachCo(man->pNtk, port, idx) {
        const auto [r, f] = boundary->po_cap_ff.at(idx);
        auto* load = abc::Abc_SclObjLoad(man, port);
        load->rise = r;
        load->fall = f;
      }
      abc::Abc_SclTimeNtkRecompute(man, nullptr, &man->MaxDelay, 0, 0.0f);
    }
    const double intrinsic_ps = static_cast<double>(man->MaxDelay);
    if (out_intrinsic_ps) *out_intrinsic_ps = intrinsic_ps;
    const bool has_pi = (pi_arr_ps && !pi_arr_ps->empty());
    const bool has_po = (po_down_ps && !po_down_ps->empty());
    if (out_po_arr_ps) {
      out_po_arr_ps->reserve(static_cast<size_t>(abc::Abc_NtkCoNum(man->pNtk)));
    }
    if (!has_pi && !has_po && !boundary) {
      delay_ps = intrinsic_ps;
      if (out_no_po_ps) *out_no_po_ps = intrinsic_ps;
      if (out_po_arr_ps) {
        abc::Abc_Obj_t* pObj = nullptr;
        int i = 0;
        Abc_NtkForEachCo(man->pNtk, pObj, i) {
          out_po_arr_ps->push_back(static_cast<double>(abc::Abc_SclObjTimeMax(man, pObj)));
        }
      }
    } else {
      // Exact 2D NLDM + slew forward propagation with per-PI STA arrival times
      // and per-PO critical downstream required-time offsets.
      abc::Abc_SclManCleanTime(man);
      abc::Abc_Obj_t* pObj = nullptr;
      int i = 0;
      Abc_NtkForEachCi(man->pNtk, pObj, i) {
        abc::Abc_SclTimeNode(man, pObj, 0);
        if (boundary) {
          auto* slew = abc::Abc_SclObjSlew(man, pObj);
          const auto [r, f] = boundary->pi_slew_ps.at(i);
          if (r > 0) slew->rise = r;
          if (f > 0) slew->fall = f;
        }
        if (has_pi && static_cast<size_t>(i) < pi_arr_ps->size()) {
          abc::SC_Pair* t = abc::Abc_SclObjTime(man, pObj);
          t->rise += std::max(0.0f, (*pi_arr_ps)[static_cast<size_t>(i)].first);
          t->fall += std::max(0.0f, (*pi_arr_ps)[static_cast<size_t>(i)].second);
        }
      }
      Abc_NtkForEachNode1(man->pNtk, pObj, i) {
        abc::Abc_SclTimeNode(man, pObj, 0);
      }
      double max_no_po = 0.0;
      Abc_NtkForEachCo(man->pNtk, pObj, i) {
        abc::Abc_SclTimeNode(man, pObj, 0);
        const double co_arr = static_cast<double>(abc::Abc_SclObjTimeMax(man, pObj));
        if (out_po_arr_ps) out_po_arr_ps->push_back(co_arr);
        max_no_po = std::max(max_no_po, co_arr);
        double total_arr = co_arr;
        if (has_po && static_cast<size_t>(i) < po_down_ps->size()) {
          total_arr += std::max(0.0, static_cast<double>((*po_down_ps)[static_cast<size_t>(i)]));
        }
        delay_ps = std::max(delay_ps, total_arr);
      }
      if (out_no_po_ps) *out_no_po_ps = max_no_po;
    }
    abc::Abc_SclManFree(man);
  }
  abc::Abc_NtkDelete(dup);
  return delay_ps;
}

abc::Abc_Ntk_t* buildOrigMappedAbcNtkLocked(const ieco::DesignView& design,
                                            const ieco::TimingView& timing,
                                            const ExtractedCone& cone,
                                            abc::Mio_Library_t* extract_mio) {
  if (!extract_mio || !cone.valid()) return nullptr;
  abc::Abc_Ntk_t* ntk = abc::Abc_NtkAlloc(abc::ABC_NTK_LOGIC, abc::ABC_FUNC_MAP, 1);
  if (!ntk) return nullptr;
  ntk->pManFunc = extract_mio;

  std::unordered_map<ieco::NetId, abc::Abc_Obj_t*> net_to_obj;
  net_to_obj.reserve(cone.pi_nets.size() + cone.cone_insts.size() + 16);

  for (size_t i = 0; i < cone.pi_nets.size(); ++i) {
    abc::Abc_Obj_t* pi = abc::Abc_NtkCreatePi(ntk);
    std::string nm = "pi_" + std::to_string(i);
    abc::Abc_ObjAssignName(pi, const_cast<char*>(nm.c_str()), nullptr);
    net_to_obj[cone.pi_nets[i]] = pi;
  }

  std::vector<std::pair<ieco::InstId, abc::Abc_Obj_t*>> inst_nodes;
  inst_nodes.reserve(cone.cone_insts.size());

  for (ieco::InstId iid : cone.cone_insts) {
    const ieco::MasterId mid = design.instMaster(iid);
    if (timing.isMasterMacro(mid)) {
      abc::Abc_NtkDelete(ntk);
      return nullptr;
    }
    const std::string mname(design.masterName(mid));
    abc::Mio_Gate_t* gate =
        abc::Mio_LibraryReadGateByName(extract_mio, const_cast<char*>(mname.c_str()), nullptr);
    if (!gate) {
      // Handle 0-input tie cells cleanly via _const0_ / _const1_.
      for (ieco::PinId p : design.instPins(iid)) {
        if (design.pinDir(p) != ieco::PinDir::kOutput) continue;
        const auto fn = timing.masterOutputFunction(mid, design.pinTermName(p));
        if (fn.size() == 1 && fn[0].op == ieco::LogicTermToken::Op::kZero) {
          gate = abc::Mio_LibraryReadConst0(extract_mio);
        } else if (fn.size() == 1 && fn[0].op == ieco::LogicTermToken::Op::kOne) {
          gate = abc::Mio_LibraryReadConst1(extract_mio);
        }
      }
    }
    if (!gate) {
      abc::Abc_NtkDelete(ntk);
      return nullptr;
    }
    abc::Abc_Obj_t* node = abc::Abc_NtkCreateNode(ntk);
    node->pData = gate;
    inst_nodes.emplace_back(iid, node);
    for (ieco::PinId p : design.instPins(iid)) {
      if (design.pinDir(p) == ieco::PinDir::kOutput) {
        const ieco::NetId out_net = design.pinNet(p);
        if (out_net != ieco::kInvalidId) net_to_obj[out_net] = node;
      }
    }
  }

  for (const auto& [iid, node] : inst_nodes) {
    auto* gate = static_cast<abc::Mio_Gate_t*>(node->pData);
    std::unordered_map<std::string, ieco::NetId> term_to_net;
    for (ieco::PinId p : design.instPins(iid)) {
      if (design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid != ieco::kInvalidId) {
        term_to_net[std::string(design.pinTermName(p))] = nid;
      }
    }
    for (abc::Mio_Pin_t* mpin = abc::Mio_GateReadPins(gate); mpin != nullptr;
         mpin = abc::Mio_PinReadNext(mpin)) {
      const char* pname = abc::Mio_PinReadName(mpin);
      auto tnit = term_to_net.find(pname ? pname : "");
      if (tnit == term_to_net.end()) {
        abc::Abc_NtkDelete(ntk);
        return nullptr;
      }
      auto oit = net_to_obj.find(tnit->second);
      if (oit == net_to_obj.end()) {
        abc::Abc_NtkDelete(ntk);
        return nullptr;
      }
      abc::Abc_ObjAddFanin(node, oit->second);
    }
  }

  for (size_t i = 0; i < cone.po_nets.size(); ++i) {
    auto oit = net_to_obj.find(cone.po_nets[i]);
    if (oit == net_to_obj.end()) {
      abc::Abc_NtkDelete(ntk);
      return nullptr;
    }
    abc::Abc_Obj_t* po = abc::Abc_NtkCreatePo(ntk);
    std::string nm = "po_" + std::to_string(i);
    abc::Abc_ObjAssignName(po, const_cast<char*>(nm.c_str()), nullptr);
    abc::Abc_ObjAddFanin(po, oit->second);
  }
  return ntk;
}
#endif

ConeResynResult resynthesizeConePareto(const ieco::DesignView& design,
                                       const ieco::TimingView& timing,
                                       const BuiltGenlib& genlib,
                                       const ExtractedCone& cone,
                                       const ConeParetoOptions& opts) {
  ConeResynResult res;
  res.orig_gate_count = static_cast<uint32_t>(cone.cone_insts.size());
  res.orig_area_um2 = cone.orig_physical_area_um2;
  if (opts.core_area_um2 > 0.0) {
    res.util_before = opts.existing_cell_area_um2 / opts.core_area_um2;
  }

#if !ECC_PLACEOPT_HAS_ABC
  (void)design;
  (void)timing;
  (void)genlib;
  (void)opts;
  res.message = "built without ECC_PLACEOPT_HAS_ABC";
  return res;
#else
  if (!cone.valid() || genlib.gate_count == 0) {
    res.message = "invalid cone or empty genlib";
    return res;
  }

  std::lock_guard<std::mutex> lock(abcGlobalMutex());
  ensureAbcStarted();
  abc::Abc_Frame_t* frame = abc::Abc_FrameGetGlobalFrame();
  AbcSclFrameGuard scl_guard(frame);

  abc::SC_Lib* extract_scl =
      (opts.extract_scl && *opts.extract_scl)
          ? static_cast<abc::SC_Lib*>(opts.extract_scl->scl_lib)
          : nullptr;
  abc::SC_Lib* map_scl =
      (opts.map_scl && *opts.map_scl)
          ? static_cast<abc::SC_Lib*>(opts.map_scl->scl_lib)
          : nullptr;

  bool use_scl = (extract_scl != nullptr && map_scl != nullptr &&
                  abc::SC_LibCellNum(map_scl) >= 4);

  const std::vector<std::pair<float, float>>* pi_arr_ptr =
      cone.has_pi_arrivals ? &cone.pi_arrival_ps : nullptr;
  // Do NOT inject per-PO required times into ABC `map -D 1.0` (`mapperTime.c:439` relaxes
  // `map -D 1.0` whenever `pOutputRequireds[i] > arrival`), and do not mix external clock-phase
  // PO required spreads into cone delay measurement.
  const std::vector<float>* po_down_ptr = nullptr;

  double orig_intrinsic_ps = 0.0;
  std::vector<double> orig_po_arr_ps;
  double orig_worst_po_slack_proxy_ps = 0.0;
  float max_pi_arr_ps = 0.0f;
  if (cone.has_pi_arrivals) {
    for (const auto& pa : cone.pi_arrival_ps) {
      max_pi_arr_ps = std::max(max_pi_arr_ps, std::max(pa.first, pa.second));
    }
  }
  if (use_scl) {
    // Measure exact arrival-aware 2D NLDM baseline delay on original cone using extract_scl.
    abc::Mio_Library_t* extract_mio = abc::Abc_SclDeriveGenlibSimple(extract_scl);
    abc::Abc_Ntk_t* orig_mapped =
        extract_mio ? buildOrigMappedAbcNtkLocked(design, timing, cone, extract_mio) : nullptr;
    if (orig_mapped) {
      res.orig_delay_ps = measureSclDelayPs(extract_scl, orig_mapped, pi_arr_ptr, po_down_ptr,
                                            &orig_intrinsic_ps, nullptr, &orig_po_arr_ps);
      abc::Abc_NtkDelete(orig_mapped);
    }
    if (extract_mio) {
      abc::Mio_LibraryDelete(extract_mio);
    }
    if (!std::isfinite(res.orig_delay_ps) || res.orig_delay_ps <= 0.0) {
      use_scl = false;
      orig_po_arr_ps.clear();
    } else if (cone.has_po_downstream && orig_po_arr_ps.size() == cone.po_downstream_ps.size()) {
      for (size_t i = 0; i < orig_po_arr_ps.size(); ++i) {
        const double pd = std::max(0.0, static_cast<double>(cone.po_downstream_ps[i]));
        orig_worst_po_slack_proxy_ps = std::max(orig_worst_po_slack_proxy_ps, orig_po_arr_ps[i] + pd);
      }
    }
  }

  struct OwnedMioLib {
    abc::Mio_Library_t* lib = nullptr;
    ~OwnedMioLib() {
      if (lib) abc::Mio_LibraryDelete(lib);
    }
  } owned_timing_lib;
  abc::Mio_Library_t* timing_mio = nullptr;
  const bool use_unit_map = !use_scl && !genlib.map_genlib_text.empty();

  if (use_scl) {
    frame->pLibScl = map_scl;
    abc::Abc_FrameSetLibSuper(nullptr);
    abc::Abc_SclInstallGenlib(frame->pLibScl, 0.0f, 0.0f, 0, 0);
  } else {
    // Match `po_down_ptr` exactly so original and candidate Mio objectives are identical!
    res.orig_delay_ps =
        measureOrigConeMioDelayPs(design, timing, cone, /*include_po_downstream=*/(po_down_ptr != nullptr));
    if (use_unit_map) {
      if (!installGenlibTextIntoAbcLocked(genlib.map_genlib_text, "ieco_map.genlib")) {
        res.message = "failed to install unit-delay map genlib into ABC";
        return res;
      }
      std::vector<char> tbuf(genlib.genlib_text.begin(), genlib.genlib_text.end());
      tbuf.push_back('\0');
      owned_timing_lib.lib = abc::Mio_LibraryReadBuffer(tbuf.data(), 0, nullptr, 0, 0);
      if (!owned_timing_lib.lib) {
        res.message = "failed to parse full NLDM timing genlib in ABC";
        return res;
      }
      timing_mio = owned_timing_lib.lib;
    } else if (!installGenlibIntoAbcLocked(genlib)) {
      res.message = "failed to install genlib into ABC";
      return res;
    } else {
      timing_mio = static_cast<abc::Mio_Library_t*>(abc::Abc_FrameReadLibGen());
    }
  }

  abc::Abc_Ntk_t* orig_aig = extractConeToAbcAigLocked(design, timing, cone);
  if (!orig_aig) {
    res.message = "failed to extract cone to ABC AIG";
    return res;
  }
  const float base_po_ref_ps = 0.0f;

  abc::Abc_Ntk_t* golden_aig = abc::Abc_NtkDup(orig_aig);
  abc::Abc_FrameReplaceCurrentNetwork(frame, orig_aig);

  // Stage A: Technology-independent AIG depth & SOP balancing (PR #600 recipe).
  const char* aig_cmds[] = {
      "balance; rewrite; refactor; balance; rewrite; rewrite -z; "
      "balance; refactor -z; rewrite -z; balance",
      "if -g -K 6",
      "strash",
      "balance",
      "if -g -K 6",
      "strash",
  };
  for (const char* cmd : aig_cmds) {
    if (std::string_view(cmd).starts_with("if -g")) {
      prepareIfTiming(abc::Abc_FrameReadNtk(frame), cone, 0.0f);
    }
    if (abc::Cmd_CommandExecute(frame, cmd) != 0) {
      abc::Abc_NtkDelete(golden_aig);
      res.message = std::string("ABC AIG command failed: ") + cmd;
      return res;
    }
  }

  abc::Abc_Ntk_t* balanced_aig = abc::Abc_NtkDup(abc::Abc_FrameReadNtk(frame));
  if (!balanced_aig) {
    abc::Abc_NtkDelete(golden_aig);
    res.message = "failed to duplicate balanced AIG";
    return res;
  }

  struct ParetoCand {
    std::string label;
    abc::Abc_Ntk_t* ntk = nullptr;
    double delay_ps = 0.0;
    double map_delay_ps = 0.0;
    double intrinsic_delay_ps = 0.0;
    double abc_delay_ps = 0.0;
    double area_um2 = 0.0;
    uint32_t gates = 0;
    double util_after = 0.0;
    double util_delta = 0.0;
    double raw_gain_pct = 0.0;
    double gain_pct = 0.0;
    double score = -1e18;
    bool util_ok = false;
    bool dutil_ok = false;
    bool feasible = false;
    std::string reject_tag;
  };
  std::vector<ParetoCand> cands;
  auto cleanupCands = [&]() {
    for (auto& c : cands) {
      if (c.ntk) {
        abc::Abc_NtkDelete(c.ntk);
        c.ntk = nullptr;
      }
    }
    abc::Abc_NtkDelete(balanced_aig);
    abc::Abc_NtkDelete(golden_aig);
  };

  const double dbu_pareto = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const ieco::MasterId po_buf_mid = findSmallestBuffer(design, timing, genlib);
  const double po_buf_area_um2 =
      (po_buf_mid != ieco::kInvalidId)
          ? (static_cast<double>(design.masterSize(po_buf_mid).area()) / (dbu_pareto * dbu_pareto))
          : 0.0;

  if (use_scl) {
    // Stage B (Native ABC SC_Lib — exact PR #600 parity):
    //   dch -f -> map -D ... -M 0.0 -> topo -> buffer -c -> upsize [-D target] -> topo
    //   evaluated with exact 2D NLDM Abc_SclManStart!
    auto evalSclPoint = [&](const std::string& label, const std::string& map_cmd,
                            const std::string& upsize_cmd, bool restore,
                            float po_ref_ps = 0.0f) {
      if (restore) {
        abc::Abc_FrameReplaceCurrentNetwork(frame, abc::Abc_NtkDup(balanced_aig));
      }
      (void)abc::Cmd_CommandExecute(frame, "dch -f");
      applyConePiArrivalsToAbcNtkLocked(abc::Abc_FrameReadNtk(frame), cone, 0.0f,
                                        /*update_ci_levels=*/false, po_ref_ps);
      if (abc::Cmd_CommandExecute(frame, map_cmd.c_str()) != 0) return;
      abc::Abc_Ntk_t* mapped_cur = abc::Abc_FrameReadNtk(frame);
      if (!mapped_cur || !abc::Abc_NtkHasMapping(mapped_cur)) return;

      abc::Abc_Ntk_t* mapped_backup = abc::Abc_NtkDup(mapped_cur);
      if (mapped_backup) mapped_backup->pManFunc = mapped_cur->pManFunc;

      bool scl_ok = (abc::Cmd_CommandExecute(frame, "topo") == 0) &&
                    (abc::Cmd_CommandExecute(frame, "buffer -c") == 0);
      if (scl_ok && !upsize_cmd.empty()) {
        scl_ok = (abc::Cmd_CommandExecute(frame, upsize_cmd.c_str()) == 0);
      }
      if (scl_ok) {
        scl_ok = (abc::Cmd_CommandExecute(frame, "topo") == 0);
      }
      abc::Abc_Ntk_t* after_scl = abc::Abc_FrameReadNtk(frame);
      if (!scl_ok || !after_scl || !abc::Abc_NtkHasMapping(after_scl)) {
        if (mapped_backup) {
          abc::Abc_FrameReplaceCurrentNetwork(frame, mapped_backup);
          mapped_backup = nullptr;
          (void)abc::Cmd_CommandExecute(frame, "topo");
          after_scl = abc::Abc_FrameReadNtk(frame);
        }
      }
      if (mapped_backup) abc::Abc_NtkDelete(mapped_backup);
      if (!after_scl || !abc::Abc_NtkHasMapping(after_scl)) return;

      ParetoCand c;
      c.label = label;
      c.ntk = abc::Abc_NtkDup(after_scl);
      if (!c.ntk) return;
      c.ntk->pManFunc = after_scl->pManFunc;

      double area_um2 = 0.0;
      uint32_t gates = 0;
      double non_buf_area_um2 = 0.0;
      uint32_t non_buf_gates = 0;
      if (!measureMappedPhysicalAreaUm2(design, timing, genlib, c.ntk, area_um2, gates,
                                        &non_buf_area_um2, &non_buf_gates)) {
        abc::Abc_NtkDelete(c.ntk);
        return;
      }

      // Measure net post-cleanup logic area/gates (excluding temporary `buffer -c` BUFs
      // stripped immediately in resyn_tx before post-splice util verification, while
      // keeping exact `_po_buf` cells so Pareto matches post-splice density 1:1).
      const uint32_t po_buf_cnt = countRequiredPoBuffers(c.ntk);
      const double eff_area_um2 =
          ((non_buf_gates > 0) ? non_buf_area_um2 : area_um2) +
          static_cast<double>(po_buf_cnt) * po_buf_area_um2;
      const uint32_t eff_gates = ((non_buf_gates > 0) ? non_buf_gates : gates) + po_buf_cnt;

      std::vector<double> cand_po_arr_ps;
      c.delay_ps = measureSclDelayPs(map_scl, c.ntk, pi_arr_ptr, po_down_ptr,
                                     &c.intrinsic_delay_ps, &c.map_delay_ps, &cand_po_arr_ps);
      // Reject invalid / failed timing measurements instead of misinterpreting 0 ps as 100% gain.
      if (!std::isfinite(c.delay_ps) || (res.orig_delay_ps > 0.0 && c.delay_ps <= 0.0)) {
        abc::Abc_NtkDelete(c.ntk);
        return;
      }
      c.area_um2 = eff_area_um2;
      c.gates = eff_gates;
      if (opts.core_area_um2 > 0.0) {
        c.util_after =
            std::max(0.0, opts.existing_cell_area_um2 +
                              (eff_area_um2 - cone.orig_physical_area_um2) +
                              std::max(0.0, opts.rebuild_area_reserve_um2)) /
            opts.core_area_um2;
        c.util_delta = c.util_after - res.util_before;
      }
      // Evaluate delay gain on the optimizable in-cone logic span rather than dividing by an
      // un-optimizable frozen `pi_spread` cut offset, while enforcing strict non-regression on
      // arrival-aware PO delay and per-PO critical slack proxy.
      const double raw_arr_gain_pct =
          res.orig_delay_ps > 0.0 ? 100.0 * (res.orig_delay_ps - c.delay_ps) / res.orig_delay_ps
                                  : 0.0;
      c.raw_gain_pct = raw_arr_gain_pct;
      const bool has_large_pi_offset =
          cone.has_pi_arrivals && orig_intrinsic_ps > 0.0 &&
          static_cast<double>(max_pi_arr_ps) > 0.50 * res.orig_delay_ps;
      const double orig_tail_ps =
          has_large_pi_offset
              ? std::max(0.0, res.orig_delay_ps - static_cast<double>(max_pi_arr_ps))
              : res.orig_delay_ps;
      const bool stub_masked = has_large_pi_offset && (orig_tail_ps < 0.25 * orig_intrinsic_ps);
      // Tighter 1.0 ps tolerance in stub-masked mode so intrinsic fallback cannot accept a real
      // arrival regression under the 5 ps tolerance.
      const double arr_tol_ps = stub_masked ? 1.0 : 5.0;
      const bool arr_non_regress = !cone.has_pi_arrivals || (res.orig_delay_ps <= 0.0) ||
                                   (c.delay_ps <= res.orig_delay_ps + arr_tol_ps);
      if (has_large_pi_offset) {
        const double logic_denom_ps =
            std::min(res.orig_delay_ps, std::max(orig_intrinsic_ps, orig_tail_ps));
        const double arr_logic_gain_pct =
            (logic_denom_ps > 1.0) ? (100.0 * (res.orig_delay_ps - c.delay_ps) / logic_denom_ps)
                                   : raw_arr_gain_pct;
        const double intrinsic_gain_pct =
            (orig_intrinsic_ps > 1.0 && c.intrinsic_delay_ps > 0.0)
                ? (100.0 * (orig_intrinsic_ps - c.intrinsic_delay_ps) / orig_intrinsic_ps)
                : 0.0;
        if (!arr_non_regress) {
          c.gain_pct = std::min(raw_arr_gain_pct, arr_logic_gain_pct);
        } else if (stub_masked) {
          c.gain_pct = std::max(arr_logic_gain_pct, 0.5 * intrinsic_gain_pct);
        } else {
          c.gain_pct = arr_logic_gain_pct;
        }
      } else {
        c.gain_pct = raw_arr_gain_pct;
      }

      // Per-PO critical slack proxy non-regression guard: prevents improving a non-critical max
      // arrival PO while degrading a tighter required-time PO by hundreds of ps.
      bool po_slack_ok = true;
      if (cone.has_po_downstream && orig_worst_po_slack_proxy_ps > 0.0 &&
          cand_po_arr_ps.size() == cone.po_downstream_ps.size()) {
        double cand_worst_proxy = 0.0;
        for (size_t i = 0; i < cand_po_arr_ps.size(); ++i) {
          const double pd = std::max(0.0, static_cast<double>(cone.po_downstream_ps[i]));
          cand_worst_proxy = std::max(cand_worst_proxy, cand_po_arr_ps[i] + pd);
        }
        po_slack_ok = (cand_worst_proxy <= orig_worst_po_slack_proxy_ps + 15.0);
      }

      const bool gain_ok =
          (res.orig_delay_ps <= 0.0) || (arr_non_regress && c.gain_pct >= opts.min_delay_gain_pct);
      // On dense >=85% designs, allow a bounded +1.5% util budget (capped at high_gain_util_ceiling)
      // when ABC restructuring delivers a transformative (>=25%) logic delay win.
      const double high_gain_util_cap =
          (c.gain_pct >= 25.0) ? std::min(opts.high_gain_util_ceiling, res.util_before + 0.015)
                               : (res.util_before + 0.005);
      c.util_ok = (opts.core_area_um2 <= 0.0) ||
                  (c.util_after <= opts.max_utilization || c.util_after <= high_gain_util_cap);
      c.dutil_ok = (opts.core_area_um2 <= 0.0) || (c.util_delta <= opts.max_util_delta);
      const bool cone_ratio_ok =
          (cone.cone_insts.empty()) ||
          (c.gates <= static_cast<uint32_t>(
                          std::llround(cone.cone_insts.size() * opts.max_gate_expansion_ratio)));
      const int64_t added_gates =
          static_cast<int64_t>(c.gates) - static_cast<int64_t>(cone.cone_insts.size());
      const double active_chip_ratio =
          (c.util_delta <= -0.01 && opts.area_shrink_chip_gate_growth_ratio > 0.0)
              ? opts.area_shrink_chip_gate_growth_ratio
              : opts.max_chip_gate_growth_ratio;
      const bool chip_growth_ok =
          (opts.chip_alive_insts == 0 || active_chip_ratio <= 0.0) ||
          (added_gates <= static_cast<int64_t>(
                              std::llround(opts.chip_alive_insts * active_chip_ratio)));
      const bool gates_ok = cone_ratio_ok && chip_growth_ok;
      c.feasible = gain_ok && po_slack_ok && c.util_ok && c.dutil_ok && gates_ok;
      if (!c.feasible) {
        if (!gain_ok) c.reject_tag = "gain";
        else if (!po_slack_ok) c.reject_tag = "po";
        else if (!c.util_ok) c.reject_tag = "util";
        else if (!c.dutil_ok) c.reject_tag = "dutil";
        else if (!cone_ratio_ok) c.reject_tag = "ratio";
        else if (!chip_growth_ok) c.reject_tag = "chip";
      }
      const double util_growth_pct = std::max(0.0, 100.0 * c.util_delta);
      c.score = c.gain_pct - opts.area_delay_weight * util_growth_pct;
      cands.push_back(std::move(c));
    };

    evalSclPoint("min-delay", "map -D 1.0 -M 0.0", "upsize", /*restore=*/false, base_po_ref_ps);
    if (cands.empty()) {
      cleanupCands();
      res.message = "ABC SC_Lib min-delay mapping produced no usable candidate";
      return res;
    }

    const double min_delay_ps = cands.front().delay_ps;
    const double min_map_ps =
        (cands.front().map_delay_ps > 0.0) ? cands.front().map_delay_ps : min_delay_ps;
    const double min_intrinsic_ps =
        (cands.front().intrinsic_delay_ps > 0.0) ? cands.front().intrinsic_delay_ps : min_delay_ps;
    if (min_delay_ps > 0.0 && (opts.area_delay_weight > 0.0 || !cands.front().feasible)) {
      struct SclSweepPoint {
        const char* label;
        bool use_min_depth_map;
        double mult;
      };
      auto runSclSweepPoint = [&](const SclSweepPoint& sp) {
        // Relax only the optimizable logic delay above any PI arrival offset — never multiply
        // `pi_spread` by 1.12/1.22 (and never fall back to multiplying full `min_map_ps` when
        // `min_map_ps <= max_pi_arr_ps`).
        const double span_floor_ps = std::min(50.0, 0.25 * min_intrinsic_ps);
        const double min_logic_span_ps =
            (max_pi_arr_ps > 0.0f)
                ? ((min_map_ps > static_cast<double>(max_pi_arr_ps))
                       ? std::max(span_floor_ps,
                                  std::min(min_intrinsic_ps,
                                           min_map_ps - static_cast<double>(max_pi_arr_ps)))
                       : std::min(min_intrinsic_ps, min_map_ps))
                : min_map_ps;
        const double map_target_ps = min_map_ps + (sp.mult - 1.0) * min_logic_span_ps;
        const double upsize_target_ps = min_intrinsic_ps * sp.mult;
        std::string map_cmd;
        if (sp.use_min_depth_map) {
          map_cmd = "map -D 1.0 -M 0.0";
        } else {
          std::ostringstream oss;
          oss.imbue(std::locale::classic());
          oss << "map -D " << std::fixed << std::setprecision(2) << map_target_ps << " -M 0.0";
          map_cmd = oss.str();
        }
        const long target_int = std::lround(upsize_target_ps);
        const std::string upsize_cmd =
            (target_int > 0) ? ("upsize -D " + std::to_string(target_int)) : std::string();
        const float sweep_po_ref_ps = 0.0f;
        evalSclPoint(sp.label, map_cmd, upsize_cmd, /*restore=*/true, sweep_po_ref_ps);
      };
      const SclSweepPoint sweeps[] = {
          {"bal-6%", true, 1.06},
          {"bal-12%", false, 1.12},
          {"bal-22%", false, 1.22},
      };
      for (const auto& sp : sweeps) {
        runSclSweepPoint(sp);
      }
      auto anyFeasible = [&]() {
        return std::any_of(cands.begin(), cands.end(),
                           [](const ParetoCand& c) { return c.feasible; });
      };
      if (!anyFeasible()) {
        runSclSweepPoint({"bal-35%", false, 1.35});
      }
      if (!anyFeasible()) {
        evalSclPoint("area-only", "map -a -M 0.0", "", /*restore=*/true);
      }
    }
  } else {
    // Fallback Mio path (used only by synthetic unit tests lacking 2D Liberty NLDM tables).
    const auto mio_boundary = measureBoundaryLoad(design, timing, cone);
    std::vector<float> mio_po_cap_ff;
    mio_po_cap_ff.reserve(mio_boundary.po_cap_ff.size());
    for (const auto& [cr, cf] : mio_boundary.po_cap_ff) {
      mio_po_cap_ff.push_back(std::max(cr, cf));
    }
    const std::vector<float>* mio_po_cap_ptr = !mio_po_cap_ff.empty() ? &mio_po_cap_ff : nullptr;
    const MioDriveLadder mio_ladder = buildMioDriveLadder(design, genlib, timing_mio);
    double feasible_cone_area_cap = 0.0;
    if (opts.core_area_um2 > 0.0) {
      const double max_util_allow = std::max(
          opts.max_utilization, std::min(opts.high_gain_util_ceiling, res.util_before + 0.015));
      const double area_cap_util =
          cone.orig_physical_area_um2 +
          (max_util_allow * opts.core_area_um2 - opts.existing_cell_area_um2);
      const double area_cap_delta =
          cone.orig_physical_area_um2 + opts.max_util_delta * opts.core_area_um2;
      feasible_cone_area_cap = std::max(0.0, std::min(area_cap_util, area_cap_delta));
    }

    auto evalPoint = [&](const std::string& label, const std::string& map_cmd, bool restore,
                         bool run_upsize, double upsize_target_ps, double upsize_area_cap,
                         double upsize_growth_ratio) {
      if (restore) {
        abc::Abc_FrameReplaceCurrentNetwork(frame, abc::Abc_NtkDup(balanced_aig));
      }
      (void)abc::Cmd_CommandExecute(frame, "dch -f");
      applyConePiArrivalsToAbcNtkLocked(abc::Abc_FrameReadNtk(frame), cone, 0.0f,
                                        /*update_ci_levels=*/false, base_po_ref_ps);
      if (abc::Cmd_CommandExecute(frame, map_cmd.c_str()) != 0) return;
      abc::Abc_Ntk_t* mapped = abc::Abc_FrameReadNtk(frame);
      if (!mapped || !abc::Abc_NtkHasMapping(mapped)) return;

      ParetoCand c;
      c.label = label;
      c.ntk = abc::Abc_NtkDup(mapped);
      if (!c.ntk) return;
      c.abc_delay_ps = measureMappedMioDelayPs(mapped, /*load_mode=*/0, pi_arr_ptr, nullptr);
      if (use_unit_map) {
        abc::Abc_Obj_t* obj = nullptr;
        int idx = 0;
        bool rebind_ok = true;
        Abc_NtkForEachNode(c.ntk, obj, idx) {
          auto* mg = static_cast<abc::Mio_Gate_t*>(obj->pData);
          if (!mg) continue;
          abc::Mio_Gate_t* tg =
              abc::Mio_LibraryReadGateByName(timing_mio, abc::Mio_GateReadName(mg), nullptr);
          if (!tg) {
            rebind_ok = false;
            break;
          }
          obj->pData = tg;
        }
        if (!rebind_ok) {
          abc::Abc_NtkDelete(c.ntk);
          return;
        }
        c.ntk->pManFunc = timing_mio;
      } else {
        c.ntk->pManFunc = mapped->pManFunc;
      }
      if (run_upsize) {
        upsizeMappedMioNtk(c.ntk, mio_ladder, upsize_target_ps, upsize_area_cap,
                           upsize_growth_ratio, mio_po_cap_ptr);
      }

      double area_um2 = 0.0;
      uint32_t gates = 0;
      if (!measureMappedPhysicalAreaUm2(design, timing, genlib, c.ntk, area_um2, gates)) {
        abc::Abc_NtkDelete(c.ntk);
        return;
      }

      const uint32_t po_buf_cnt = countRequiredPoBuffers(c.ntk);
      const double eff_area_um2 = area_um2 + static_cast<double>(po_buf_cnt) * po_buf_area_um2;
      const uint32_t eff_gates = gates + po_buf_cnt;

      c.delay_ps = measureMappedMioDelayPs(c.ntk, /*load_mode=*/2, pi_arr_ptr, po_down_ptr,
                                           mio_po_cap_ptr);
      if (!std::isfinite(c.delay_ps) || (res.orig_delay_ps > 0.0 && c.delay_ps <= 0.0)) {
        abc::Abc_NtkDelete(c.ntk);
        return;
      }
      c.area_um2 = eff_area_um2;
      c.gates = eff_gates;
      if (opts.core_area_um2 > 0.0) {
        c.util_after =
            std::max(0.0, opts.existing_cell_area_um2 +
                              (eff_area_um2 - cone.orig_physical_area_um2) +
                              std::max(0.0, opts.rebuild_area_reserve_um2)) /
            opts.core_area_um2;
        c.util_delta = c.util_after - res.util_before;
      }
      c.raw_gain_pct =
          res.orig_delay_ps > 0.0 ? 100.0 * (res.orig_delay_ps - c.delay_ps) / res.orig_delay_ps
                                  : 0.0;
      c.gain_pct = c.raw_gain_pct;
      const bool gain_ok = (res.orig_delay_ps <= 0.0) || (c.gain_pct >= opts.min_delay_gain_pct);
      // On dense >=85% designs, allow a bounded +1.5% util budget (capped at high_gain_util_ceiling)
      // when ABC restructuring delivers a transformative (>=25%) logic delay win.
      const double high_gain_util_cap =
          (c.gain_pct >= 25.0) ? std::min(opts.high_gain_util_ceiling, res.util_before + 0.015)
                               : (res.util_before + 0.005);
      c.util_ok = (opts.core_area_um2 <= 0.0) ||
                  (c.util_after <= opts.max_utilization || c.util_after <= high_gain_util_cap);
      c.dutil_ok = (opts.core_area_um2 <= 0.0) || (c.util_delta <= opts.max_util_delta);
      const bool cone_ratio_ok =
          (cone.cone_insts.empty()) ||
          (c.gates <= static_cast<uint32_t>(
                          std::llround(cone.cone_insts.size() * opts.max_gate_expansion_ratio)));
      const int64_t added_gates =
          static_cast<int64_t>(c.gates) - static_cast<int64_t>(cone.cone_insts.size());
      const double active_chip_ratio =
          (c.util_delta <= -0.01 && opts.area_shrink_chip_gate_growth_ratio > 0.0)
              ? opts.area_shrink_chip_gate_growth_ratio
              : opts.max_chip_gate_growth_ratio;
      const bool chip_growth_ok =
          (opts.chip_alive_insts == 0 || active_chip_ratio <= 0.0) ||
          (added_gates <= static_cast<int64_t>(
                              std::llround(opts.chip_alive_insts * active_chip_ratio)));
      const bool gates_ok = cone_ratio_ok && chip_growth_ok;
      c.feasible = gain_ok && c.util_ok && c.dutil_ok && gates_ok;
      if (!c.feasible) {
        if (!gain_ok) c.reject_tag = "gain";
        else if (!c.util_ok) c.reject_tag = "util";
        else if (!c.dutil_ok) c.reject_tag = "dutil";
        else if (!cone_ratio_ok) c.reject_tag = "ratio";
        else if (!chip_growth_ok) c.reject_tag = "chip";
      }
      const double util_growth_pct = std::max(0.0, 100.0 * c.util_delta);
      c.score = c.gain_pct - opts.area_delay_weight * util_growth_pct;
      cands.push_back(std::move(c));
    };

    const double min_delay_area_cap =
        (feasible_cone_area_cap > 0.0) ? (feasible_cone_area_cap * 1.10) : 0.0;
    evalPoint("min-delay", "map -D 1.0 -M 0", /*restore=*/false, /*run_upsize=*/true,
              /*upsize_target_ps=*/0.0, min_delay_area_cap, /*upsize_growth_ratio=*/0.25);
    if (cands.empty()) {
      cleanupCands();
      res.message = "ABC min-delay mapping produced no usable candidate";
      return res;
    }

    const double dmin_abc =
        (cands.front().abc_delay_ps > 0.0) ? cands.front().abc_delay_ps : cands.front().delay_ps;
    const double dmin_sized = cands.front().delay_ps;
    if (dmin_abc > 0.0 && dmin_sized > 0.0) {
      struct SweepPoint {
        const char* label;
        bool min_depth_map;
        double mult;
        double growth_ratio;
      };
      const SweepPoint sweeps[] = {
          {"bal-6%", true, 1.06, 0.10},
          {"bal-12%", false, 1.12, 0.05},
          {"bal-22%", false, 1.22, 0.02},
      };
      for (const auto& sp : sweeps) {
        std::string map_cmd;
        if (sp.min_depth_map) {
          map_cmd = "map -D 1.0 -M 0";
        } else {
          std::ostringstream oss;
          oss.imbue(std::locale::classic());
          oss << "map -D " << std::fixed << std::setprecision(2) << (dmin_abc * sp.mult) << " -M 0";
          map_cmd = oss.str();
        }
        evalPoint(sp.label, map_cmd, /*restore=*/true, /*run_upsize=*/true,
                  dmin_sized * sp.mult, feasible_cone_area_cap, sp.growth_ratio);
      }
      evalPoint("area-only", "map -a -M 0", /*restore=*/true, /*run_upsize=*/false, 0.0, 0.0, 0.0);
    }
  }

  int best_idx = -1;
  for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
    if (!cands[i].feasible) continue;
    if (best_idx < 0 || cands[i].score > cands[best_idx].score + 1e-9 ||
        (std::abs(cands[i].score - cands[best_idx].score) <= 1e-9 &&
         cands[i].util_after < cands[best_idx].util_after)) {
      best_idx = i;
    }
  }

  // Log Pareto summary matching PR #600 telemetry + explicit rejection reasons.
  {
    std::ostringstream summary;
    for (size_t i = 0; i < cands.size(); ++i) {
      if (i > 0) summary << " | ";
      char buf[224];
      const std::string rej = cands[i].feasible
                                  ? std::string()
                                  : (cands[i].reject_tag.empty() ? std::string(",X")
                                                                 : (",X:" + cands[i].reject_tag));
      std::snprintf(buf, sizeof(buf),
                    "%s(gain=%+.1f%%,raw=%+.1f%%,dutil=%+.1f%%,util=%.1f%%,g=%u,sc=%+.1f%s)",
                    cands[i].label.c_str(), cands[i].gain_pct, cands[i].raw_gain_pct,
                    100.0 * cands[i].util_delta, 100.0 * cands[i].util_after, cands[i].gates,
                    cands[i].score, rej.c_str());
      summary << buf;
    }
    float max_po_down_ps = 0.0f;
    if (cone.has_po_downstream) {
      for (float pd : cone.po_downstream_ps) max_po_down_ps = std::max(max_po_down_ps, pd);
    }
    std::clog << "[iECO-RESYN-PARETO] mode=" << (use_scl ? "scl-nldm" : "mio-fallback")
              << " orig=" << res.orig_delay_ps << "ps";
    if (orig_intrinsic_ps > 0.0) {
      std::clog << " orig_int=" << orig_intrinsic_ps << "ps";
    }
    std::clog << " pi_spread=" << max_pi_arr_ps
              << "ps po_down=" << max_po_down_ps << "ps pick="
              << (best_idx >= 0 ? cands[best_idx].label : std::string("none"))
              << " [" << summary.str() << "]\n";
  }

  if (best_idx < 0) {
    cleanupCands();
    res.message = "no feasible Pareto candidate met gain/utilization criteria";
    return res;
  }

  ParetoCand& chosen = cands[best_idx];

  // Stage C: Formal combinational equivalence check via Abc_NtkDarCec.
  if (opts.verify_cec) {
    abc::Abc_Ntk_t* dup = abc::Abc_NtkDup(chosen.ntk);
    if (!dup) {
      cleanupCands();
      res.message = "failed to duplicate winning network for CEC";
      return res;
    }
    dup->pManFunc = chosen.ntk->pManFunc;
    void* prev_gen = abc::Abc_FrameReadLibGen();
    if (dup->pManFunc != prev_gen) {
      abc::Abc_FrameSetLibGen(dup->pManFunc);
    }
    abc::Abc_Ntk_t* mapped_aig = abc::Abc_NtkStrash(dup, 0, 1, 0);
    if (dup->pManFunc != prev_gen) {
      abc::Abc_FrameSetLibGen(prev_gen);
    }
    abc::Abc_NtkDelete(dup);
    if (!mapped_aig) {
      cleanupCands();
      res.message = "failed to strash winning network for CEC";
      return res;
    }
    // Run CEC on disposable duplicates of BOTH golden_aig and mapped_aig so
    // Abc_NtkCompareSignals() lexical sorting can never mutate caller-owned networks.
    abc::Abc_Ntk_t* golden_dup = abc::Abc_NtkDup(golden_aig);
    const int cec_ok =
        golden_dup ? abc::Abc_NtkDarCec(golden_dup, mapped_aig, 0, 0, 0) : 0;
    if (golden_dup) abc::Abc_NtkDelete(golden_dup);
    abc::Abc_NtkDelete(mapped_aig);
    if (cec_ok != 1) {
      cleanupCands();
      res.message = "ABC formal CEC failed on Pareto winner";
      return res;
    }
    res.cec_passed = true;
  }

  ieco::MappedCone mc;
  double mapped_area_um2 = 0.0;
  std::string conv_err;
  if (!convertMappedNtkToCone(design, timing, genlib, cone, chosen.ntk, opts.name_prefix, mc,
                              mapped_area_um2, conv_err)) {
    cleanupCands();
    res.message = conv_err;
    return res;
  }

  res.mapped_gate_count = static_cast<uint32_t>(mc.nodes.size());
  res.mapped_area_um2 = mapped_area_um2;
  res.mapped_delay_ps = chosen.delay_ps;
  res.effective_gain_pct = chosen.gain_pct;
  res.raw_arrival_gain_pct = chosen.raw_gain_pct;
  res.pareto_score = chosen.score;
  res.used_scl = use_scl;
  res.util_after = chosen.util_after;
  res.pareto_pick = chosen.label;
  res.mapped_cone = std::move(mc);
  res.success = true;

  cleanupCands();
  return res;
#endif
}

ieco::ConeEdit spliceConeIntoDesign(ieco::DesignView& design,
                                    const ExtractedCone& cone,
                                    const ieco::MappedCone& mapped_cone) {
  return design.replaceCone(cone.cone_insts, mapped_cone);
}

bool verifyLiveSubcircuitEquivalenceLocked(const ieco::DesignView& design,
                                           const ieco::TimingView& timing,
                                           std::span<const ieco::NetId> pi_nets,
                                           std::span<const ieco::NetId> po_nets,
                                           std::span<const ieco::InstId> live_insts,
                                           abc::Abc_Ntk_t* golden_aig,
                                           std::string* err_out) {
#if !ECC_PLACEOPT_HAS_ABC
  (void)design;
  (void)timing;
  (void)pi_nets;
  (void)po_nets;
  (void)live_insts;
  (void)golden_aig;
  if (err_out) *err_out = "built without ECC_PLACEOPT_HAS_ABC";
  return false;
#else
  if (!golden_aig || po_nets.empty()) {
    if (err_out) *err_out = "null golden AIG or empty PO boundary";
    return false;
  }
  std::unordered_set<ieco::InstId> sel;
  sel.reserve(live_insts.size() * 2 + 4);
  for (ieco::InstId iid : live_insts) {
    if (iid == ieco::kInvalidId || !design.isInstAlive(iid)) continue;
    sel.insert(iid);
  }
  // Topological sort of surviving live_insts (fail-closed on self-loop or cycle).
  std::unordered_map<ieco::InstId, uint32_t> indeg;
  std::unordered_map<ieco::InstId, std::vector<ieco::InstId>> adj;
  for (ieco::InstId iid : sel) indeg[iid] = 0u;
  for (ieco::InstId iid : sel) {
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) continue;
      if (countNetDrivers(design, nid) > 1u) {
        if (err_out) *err_out = "multi-driver net inside spliced subcircuit";
        return false;
      }
      const ieco::PinId drv = design.netDriverPin(nid);
      if (drv == ieco::kInvalidId || design.pinIsIoPort(drv)) continue;
      const ieco::InstId di = design.pinInst(drv);
      if (di == iid) {
        if (err_out) *err_out = "self-loop inside spliced subcircuit";
        return false;
      }
      if (sel.count(di) > 0) {
        adj[di].push_back(iid);
        ++indeg[iid];
      }
    }
  }
  ExtractedCone live_cone;
  live_cone.pi_nets.assign(pi_nets.begin(), pi_nets.end());
  live_cone.po_nets.assign(po_nets.begin(), po_nets.end());
  for (size_t i = 0; i < live_cone.pi_nets.size(); ++i) {
    live_cone.pi_net_to_idx[live_cone.pi_nets[i]] = static_cast<uint32_t>(i);
  }
  for (size_t i = 0; i < live_cone.po_nets.size(); ++i) {
    live_cone.po_net_to_idx[live_cone.po_nets[i]] = static_cast<uint32_t>(i);
  }
  std::queue<ieco::InstId> q;
  for (const auto& [iid, deg] : indeg) {
    if (deg == 0u) q.push(iid);
  }
  while (!q.empty()) {
    const ieco::InstId u = q.front();
    q.pop();
    live_cone.cone_insts.push_back(u);
    for (ieco::InstId v : adj[u]) {
      if (--indeg[v] == 0u) q.push(v);
    }
  }
  if (live_cone.cone_insts.size() != sel.size()) {
    if (err_out) *err_out = "combinational cycle in spliced subcircuit";
    return false;
  }
  if (hasExternalCombinationalReentry(design, timing, sel, pi_nets, po_nets)) {
    if (err_out) *err_out = "external combinational reentry in spliced subcircuit";
    return false;
  }

  abc::Abc_Ntk_t* live_aig = extractConeToAbcAigLocked(design, timing, live_cone);
  if (!live_aig) {
    if (err_out) *err_out = "failed to reconstruct AIG from live spliced subcircuit";
    return false;
  }
  abc::Abc_Ntk_t* golden_dup = abc::Abc_NtkDup(golden_aig);
  abc::Abc_Ntk_t* live_dup = abc::Abc_NtkDup(live_aig);
  abc::Abc_NtkDelete(live_aig);
  if (!golden_dup || !live_dup) {
    if (golden_dup) abc::Abc_NtkDelete(golden_dup);
    if (live_dup) abc::Abc_NtkDelete(live_dup);
    if (err_out) *err_out = "failed to duplicate AIGs for post-splice CEC";
    return false;
  }
  const int cec_ok = abc::Abc_NtkDarCec(golden_dup, live_dup, 0, 0, 0);
  abc::Abc_NtkDelete(golden_dup);
  abc::Abc_NtkDelete(live_dup);
  if (cec_ok != 1) {
    if (err_out) *err_out = "post-splice live-DesignView CEC failed (code=" +
                            std::to_string(cec_ok) + ")";
    return false;
  }
  return true;
#endif
}

std::vector<AbcWindowCandidate> generateAbcWindowCandidates(
    const ieco::DesignView& design, const ieco::TimingView& timing, const BuiltGenlib& genlib,
    const ExtractedCone& cone, double and_gate_delay_ps,
    const std::vector<double>& d_span_relax_ratios, bool include_area_only,
    uint32_t max_post_map_gates, const std::string& name_prefix,
    abc::Abc_Ntk_t** out_golden_aig) {
  std::vector<AbcWindowCandidate> out;
  if (out_golden_aig) *out_golden_aig = nullptr;
#if !ECC_PLACEOPT_HAS_ABC
  (void)design;
  (void)timing;
  (void)genlib;
  (void)cone;
  (void)and_gate_delay_ps;
  (void)d_span_relax_ratios;
  (void)include_area_only;
  (void)max_post_map_gates;
  (void)name_prefix;
  return out;
#else
  if (!cone.valid() || genlib.gate_count == 0 || genlib.genlib_text.empty()) return out;

  std::lock_guard<std::mutex> lock(abcGlobalMutex());
  ensureAbcStarted();

  // Always install real picosecond-delay Mio genlib (NOT unit-delay 1.0!) so PI physical arrivals
  // in ps and mapper gate delays in ps live in the exact same picosecond unit domain (A2-02).
  if (!installGenlibTextIntoAbcLocked(genlib.genlib_text, "ieco_win_ps.genlib")) {
    return out;
  }
  abc::Abc_Frame_t* frame = abc::Abc_FrameGetGlobalFrame();
  if (!frame) return out;
  frame->pLibScl = nullptr;
  if (auto* old_super = static_cast<abc::Map_SuperLib_t*>(abc::Abc_FrameReadLibSuper())) {
    abc::Map_SuperLibFree(old_super);
    abc::Abc_FrameSetLibSuper(nullptr);
  }
  auto* pLib = static_cast<abc::Mio_Library_t*>(abc::Abc_FrameReadLibGen());
  if (!pLib) return out;
  if (!abc::Map_SuperLibDeriveFromGenlib(pLib, 0)) {
    return out;
  }

  abc::Abc_Ntk_t* golden_aig = extractConeToAbcAigLocked(design, timing, cone);
  if (!golden_aig) return out;

  abc::Abc_Ntk_t* work_aig = abc::Abc_NtkDup(golden_aig);
  if (!work_aig) {
    abc::Abc_NtkDelete(golden_aig);
    return out;
  }

  const float and_ps = static_cast<float>(std::clamp(and_gate_delay_ps, 2.0, 200.0));
  abc::Abc_FrameReplaceCurrentNetwork(frame, work_aig);
  applyConePiArrivalsToAbcNtkLocked(abc::Abc_FrameReadNtk(frame), cone, and_ps,
                                    /*update_ci_levels=*/true, /*po_ref_target_ps=*/0.0f);

  // Depth-oriented AIG optimization preserving boundary manifest & PI arrivals (checked return!)
  abc::Abc_Ntk_t* pre_aig_backup = abc::Abc_NtkDup(abc::Abc_FrameReadNtk(frame));
  if (abc::Cmd_CommandExecute(frame, "balance; rewrite -l; refactor -l; balance") != 0 ||
      !abc::Abc_FrameReadNtk(frame) || !abc::Abc_NtkIsStrash(abc::Abc_FrameReadNtk(frame))) {
    if (pre_aig_backup) {
      abc::Abc_FrameReplaceCurrentNetwork(frame, pre_aig_backup);
      pre_aig_backup = nullptr;
    }
  }
  if (pre_aig_backup) abc::Abc_NtkDelete(pre_aig_backup);
  abc::Abc_Ntk_t* pre_if_backup = abc::Abc_NtkDup(abc::Abc_FrameReadNtk(frame));
  prepareIfTiming(abc::Abc_FrameReadNtk(frame), cone, and_ps);
  if (abc::Cmd_CommandExecute(frame, "if -g -K 6 -C 8") == 0 &&
      abc::Cmd_CommandExecute(frame, "strash") == 0) {
    abc::Abc_Ntk_t* cur = abc::Abc_FrameReadNtk(frame);
    if (!cur || !abc::Abc_NtkIsStrash(cur) ||
        static_cast<size_t>(abc::Abc_NtkPiNum(cur)) != cone.pi_nets.size() ||
        static_cast<size_t>(abc::Abc_NtkPoNum(cur)) != cone.po_nets.size()) {
      if (pre_if_backup) {
        abc::Abc_FrameReplaceCurrentNetwork(frame, pre_if_backup);
        pre_if_backup = nullptr;
      }
    }
  } else if (pre_if_backup) {
    abc::Abc_FrameReplaceCurrentNetwork(frame, pre_if_backup);
    pre_if_backup = nullptr;
  }
  if (pre_if_backup) abc::Abc_NtkDelete(pre_if_backup);

  abc::Abc_Ntk_t* opt_aig = abc::Abc_NtkDup(abc::Abc_FrameReadNtk(frame));
  if (!opt_aig || !abc::Abc_NtkIsStrash(opt_aig)) {
    if (opt_aig) abc::Abc_NtkDelete(opt_aig);
    abc::Abc_NtkDelete(golden_aig);
    return out;
  }

  // Helper calling ABC's mapper directly so we read exact `Map_TimeComputeArrivalMax(pMan)`
  // right before `Map_ManFree(pMan)` (eliminating post-map delay mismatches!).
  auto runDirectMap = [&](double delay_target, int f_recovery, bool with_pi_arr,
                          double& out_arr_max_ps) -> abc::Abc_Ntk_t* {
    out_arr_max_ps = 0.0;
    abc::Abc_Ntk_t* dup = abc::Abc_NtkDup(opt_aig);
    if (!dup) return nullptr;
    abc::Abc_NtkTimeInitialize(dup, nullptr);
    if (with_pi_arr && cone.has_pi_arrivals) {
      applyConePiArrivalsToAbcNtkLocked(dup, cone, and_ps, /*update_ci_levels=*/false,
                                        /*po_ref_target_ps=*/0.0f);
    }
    abc::Map_Man_t* pMan = abc::Abc_NtkToMap(dup, delay_target, f_recovery, nullptr, 0);
    if (!pMan) {
      abc::Abc_NtkDelete(dup);
      return nullptr;
    }
    if (!abc::Map_Mapping(pMan)) {
      abc::Map_ManFree(pMan);
      abc::Abc_NtkDelete(dup);
      return nullptr;
    }
    out_arr_max_ps = static_cast<double>(abc::Map_TimeComputeArrivalMax(pMan));
    abc::Abc_Ntk_t* mapped = abc::Abc_NtkFromMap(pMan, dup, /*fUseBuffs=*/0);
    abc::Map_ManFree(pMan);
    abc::Abc_NtkDelete(dup);
    if (mapped && !abc::Abc_NtkCheck(mapped)) {
      abc::Abc_NtkDelete(mapped);
      return nullptr;
    }
    return mapped;
  };

  // Compute A_max (maximum relative PI arrival in ps)
  double a_max_ps = 0.0;
  if (cone.has_pi_arrivals) {
    for (const auto& [r, f] : cone.pi_arrival_ps) {
      a_max_ps = std::max(a_max_ps, static_cast<double>(std::max(r, f)));
    }
  }

  // 1) Pure zero-PI probe D_0 (optimizable logic depth delay without PI offsets)
  double d0_ps = 0.0;
  if (abc::Abc_Ntk_t* d0_ntk = runDirectMap(-1.0, 1, /*with_pi_arr=*/false, d0_ps)) {
    abc::Abc_NtkDelete(d0_ntk);
  }

  // 2) Candidate 0: win-fast (arrival-aware min-delay mapping, reading exact D_min)
  double d_min_ps = 0.0;
  abc::Abc_Ntk_t* fast_ntk = runDirectMap(-1.0, 1, /*with_pi_arr=*/true, d_min_ps);
  const double d_span_ps = std::min(d0_ps > 0.0 ? d0_ps : d_min_ps,
                                    std::max(0.0, d_min_ps - a_max_ps));

  struct RawCand {
    std::string label;
    double mapper_delay_ps = 0.0;
    abc::Abc_Ntk_t* ntk = nullptr;
  };
  std::vector<RawCand> raw_cands;
  if (fast_ntk) {
    raw_cands.push_back({"win-fast", d_min_ps, fast_ntk});
  }

  // 3) Relaxed Pareto points on optimizable D_span ONLY: D_target(r) = D_min + r * D_span
  if (d_min_ps > 0.0 && d_span_ps > 1.0) {
    for (double r : d_span_relax_ratios) {
      if (r <= 0.0) continue;
      const double target = d_min_ps + r * d_span_ps;
      double arr_ps = 0.0;
      if (abc::Abc_Ntk_t* ntk = runDirectMap(target, 1, /*with_pi_arr=*/true, arr_ps)) {
        std::ostringstream lbl;
        lbl << "win-bal-" << static_cast<int>(std::lround(r * 100.0)) << "pct";
        raw_cands.push_back({lbl.str(), arr_ps, ntk});
      }
    }
  }
  if (include_area_only) {
    double arr_ps = 0.0;
    if (abc::Abc_Ntk_t* ntk =
            runDirectMap(static_cast<double>(ABC_INFINITY), 1, /*with_pi_arr=*/true, arr_ps)) {
      raw_cands.push_back({"area-only", arr_ps, ntk});
    }
  }

  abc::Abc_NtkDelete(opt_aig);

  auto computeStructuralFingerprint = [](const ieco::MappedCone& mc) -> uint64_t {
    uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&](uint64_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(mc.nodes.size());
    for (const auto& nd : mc.nodes) {
      mix(static_cast<uint64_t>(nd.master));
      mix(nd.input_connections.size());
      for (const auto& [pname, sig] : nd.input_connections) {
        mix(static_cast<uint64_t>(sig));
      }
    }
    for (uint32_t sig : mc.output_driver_signals) mix(sig);
    return h;
  };

  // Verify EVERY candidate via disposable-duplicate CEC + manifest conversion + structural dedup
  std::unordered_set<uint64_t> seen_sig;
  for (auto& rc : raw_cands) {
    if (!rc.ntk) continue;
    // Disposable-duplicate strashed CEC so neither golden_aig nor rc.ntk is reordered!
    abc::Abc_Ntk_t* gdup = abc::Abc_NtkDup(golden_aig);
    abc::Abc_Ntk_t* ccopy = abc::Abc_NtkDup(rc.ntk);
    abc::Abc_Ntk_t* caig = ccopy ? abc::Abc_NtkStrash(ccopy, 0, 1, 0) : nullptr;
    if (ccopy) abc::Abc_NtkDelete(ccopy);
    int cec_ok = 0;
    if (gdup && caig) {
      cec_ok = abc::Abc_NtkDarCec(gdup, caig, 0, 0, 0);
    }
    if (gdup) abc::Abc_NtkDelete(gdup);
    if (caig) abc::Abc_NtkDelete(caig);

    if (cec_ok == 1) {
      ieco::MappedCone mc;
      double area_um2 = 0.0;
      std::string err;
      if (convertMappedNtkToCone(design, timing, genlib, cone, rc.ntk, name_prefix, mc, area_um2,
                                 err)) {
        if (max_post_map_gates == 0 || mc.nodes.size() <= max_post_map_gates) {
          const uint64_t fp = computeStructuralFingerprint(mc);
          if (seen_sig.insert(fp).second) {
            AbcWindowCandidate cand;
            cand.label = rc.label;
            cand.mapper_delay_ps = rc.mapper_delay_ps;
            cand.logic_span_ps = d_span_ps;
            cand.mapped_gate_count = static_cast<uint32_t>(mc.nodes.size());
            cand.retained_gate_count = cand.mapped_gate_count;
            cand.mapped_area_um2 = area_um2;
            cand.mapped_cone = std::move(mc);
            out.push_back(std::move(cand));
          }
        }
      }
    }
    abc::Abc_NtkDelete(rc.ntk);
  }

  if (out_golden_aig && !out.empty()) {
    *out_golden_aig = golden_aig;
  } else {
    abc::Abc_NtkDelete(golden_aig);
  }
  return out;
#endif
}

std::vector<AbcWindowCandidate> generateAbcDeepParetoCandidates(
    const ieco::DesignView& design, const ieco::TimingView& timing, const BuiltGenlib& genlib,
    const BuiltSclLib* map_scl_wrap, const BuiltSclLib* extract_scl_wrap, const ExtractedCone& cone,
    const DeepParetoGenOptions& opts, const std::string& name_prefix,
    abc::Abc_Ntk_t** out_golden_aig) {
  std::vector<AbcWindowCandidate> out;
  if (out_golden_aig) *out_golden_aig = nullptr;
#if !ECC_PLACEOPT_HAS_ABC
  (void)design;
  (void)timing;
  (void)genlib;
  (void)map_scl_wrap;
  (void)extract_scl_wrap;
  (void)cone;
  (void)opts;
  (void)name_prefix;
  return out;
#else
  auto* map_scl =
      (map_scl_wrap && map_scl_wrap->scl_lib) ? static_cast<abc::SC_Lib*>(map_scl_wrap->scl_lib)
                                              : nullptr;
  auto* extract_scl = (extract_scl_wrap && extract_scl_wrap->scl_lib)
                          ? static_cast<abc::SC_Lib*>(extract_scl_wrap->scl_lib)
                          : map_scl;

  if (!cone.valid() || genlib.gate_count == 0) return out;
  if (!map_scl) {
    // Minimal synthetic Liberty without 2D NLDM tables: delegate cleanly to arrival-aware MIO.
    auto fb = generateAbcWindowCandidates(design, timing, genlib, cone, opts.and_gate_delay_ps,
                                          opts.scl_relax_ratios, opts.include_area_only,
                                          opts.max_post_map_gates, name_prefix, out_golden_aig);
    // Reorder fallback so balanced/compact candidates precede extreme gate-bloating win-fast.
    if (fb.size() > 1) {
      const double orig_g = std::max(1.0, static_cast<double>(cone.cone_insts.size()));
      std::stable_sort(fb.begin(), fb.end(), [&](const AbcWindowCandidate& a, const AbcWindowCandidate& b) {
        const bool a_compact = (a.mapped_gate_count <= orig_g * opts.max_gate_expansion_ratio);
        const bool b_compact = (b.mapped_gate_count <= orig_g * opts.max_gate_expansion_ratio);
        if (a_compact != b_compact) return a_compact;
        return a.mapper_delay_ps < b.mapper_delay_ps;
      });
    }
    return fb;
  }

  std::lock_guard<std::mutex> lock(abcGlobalMutex());
  ensureAbcStarted();
  abc::Abc_Frame_t* frame = abc::Abc_FrameGetGlobalFrame();
  if (!frame) return out;

  const auto* pi_arr_ptr =
      (cone.has_pi_arrivals && cone.pi_arrival_ps.size() == cone.pi_nets.size())
          ? &cone.pi_arrival_ps
          : nullptr;
  // Do NOT inject per-PO required times into ABC `if -g` / `map -D 1.0` (`mapperTime.c:439`
  // relaxes `map -D 1.0` whenever `pOutputRequireds[i] > arrival`, and cross-clock / IO PO
  // required spreads up to 4000 ps mask real reg2reg logic gains and divert `if -g` away from
  // critical paths!). Instead keep `po_down_ptr = nullptr` (matching PR #600 `resynthesizeConePareto`)
  // and guard per-PO critical slack proxy separately below.
  const std::vector<float>* po_down_ptr = nullptr;
  float max_pi_arr_ps = 0.0f;
  if (pi_arr_ptr) {
    for (const auto& pa : *pi_arr_ptr) {
      max_pi_arr_ps = std::max(max_pi_arr_ps, std::max(pa.first, pa.second));
    }
  }

  const bool use_wire = map_scl->default_wire_load && extract_scl->default_wire_load;
  // v2.0 §4.3 / R06: ALWAYS measure real physical boundary (PI slew + PO external cap)
  // independently of whether internal WLM (`use_wire`) is enabled!
  const auto boundary = measureBoundaryLoad(design, timing, cone);
  const bool has_boundary = !boundary.pi_slew_ps.empty() || !boundary.po_cap_ff.empty();

  // Measure arrival-aware 2D NLDM baseline delay on original cone via extract_scl
  double orig_delay_ps = 0.0;
  double orig_intrinsic_ps = 0.0;
  std::vector<double> orig_po_arr_ps;
  double orig_worst_po_slack_proxy_ps = 0.0;
  {
    abc::Mio_Library_t* extract_mio = abc::Abc_SclDeriveGenlibSimple(extract_scl);
    abc::Abc_Ntk_t* orig_mapped =
        extract_mio ? buildOrigMappedAbcNtkLocked(design, timing, cone, extract_mio) : nullptr;
    if (orig_mapped) {
      orig_delay_ps = measureSclDelayPs(extract_scl, orig_mapped, pi_arr_ptr, po_down_ptr,
                                        &orig_intrinsic_ps, nullptr, &orig_po_arr_ps,
                                        has_boundary ? &boundary : nullptr);
      abc::Abc_NtkDelete(orig_mapped);
    }
    if (extract_mio) abc::Mio_LibraryDelete(extract_mio);
    if (orig_delay_ps <= 1.0) {
      orig_delay_ps = measureOrigConeMioDelayPs(design, timing, cone,
                                                /*include_po_downstream=*/false);
    }
    if (cone.has_po_downstream && orig_po_arr_ps.size() == cone.po_downstream_ps.size()) {
      for (size_t i = 0; i < orig_po_arr_ps.size(); ++i) {
        const double pd = std::max(0.0, static_cast<double>(cone.po_downstream_ps[i]));
        orig_worst_po_slack_proxy_ps = std::max(orig_worst_po_slack_proxy_ps, orig_po_arr_ps[i] + pd);
      }
    }
  }

  // Install map_scl + unit-delay simple genlib for PR #600 parity (`dch -f -> map -D -> buffer -c -> upsize`)
  AbcSclFrameGuard scl_guard(frame);
  if (auto* old_super = static_cast<abc::Map_SuperLib_t*>(abc::Abc_FrameReadLibSuper())) {
    abc::Map_SuperLibFree(old_super);
  }
  frame->pLibScl = map_scl;
  abc::Abc_FrameSetLibSuper(nullptr);
  abc::Abc_SclInstallGenlib(frame->pLibScl, 0.0f, 0.0f, 0, 0);

  abc::Abc_Ntk_t* golden_aig = extractConeToAbcAigLocked(design, timing, cone);
  if (!golden_aig) return out;

  abc::Abc_Ntk_t* work_aig = abc::Abc_NtkDup(golden_aig);
  if (!work_aig) {
    abc::Abc_NtkDelete(golden_aig);
    return out;
  }
  abc::Abc_FrameReplaceCurrentNetwork(frame, work_aig);

  const float and_ps = static_cast<float>(std::clamp(opts.and_gate_delay_ps, 2.0, 200.0));
  auto applyTimingAndSafeCmd = [&](const char* cmd, bool with_po_req) {
    abc::Abc_Ntk_t* backup = abc::Abc_NtkDup(abc::Abc_FrameReadNtk(frame));
    if (with_po_req) prepareIfTiming(abc::Abc_FrameReadNtk(frame), cone, and_ps);
    bool ok = (abc::Cmd_CommandExecute(frame, cmd) == 0);
    abc::Abc_Ntk_t* cur = abc::Abc_FrameReadNtk(frame);
    if (!ok || !cur || !abc::Abc_NtkIsStrash(cur) ||
        static_cast<size_t>(abc::Abc_NtkPiNum(cur)) != cone.pi_nets.size() ||
        static_cast<size_t>(abc::Abc_NtkPoNum(cur)) != cone.po_nets.size()) {
      if (backup) {
        abc::Abc_FrameReplaceCurrentNetwork(frame, backup);
        backup = nullptr;
      }
    }
    if (backup) abc::Abc_NtkDelete(backup);
  };

  // Stage A: Arrival-preserving Boolean factoring + 2x arrival-aware SOP
  // balancing (`if -g -K 6; strash`)! Do NOT run unit-delay `balance` before `if -g -K 6`
  // (which smashes arrival-skewed critical trees into uniform depth before PI arrivals apply).
  applyTimingAndSafeCmd("rewrite; refactor; rewrite -z; refactor -z", /*with_po_req=*/true);
  applyTimingAndSafeCmd("if -g -K 6; strash", /*with_po_req=*/true);
  applyTimingAndSafeCmd("rewrite -z; if -g -K 6; strash", /*with_po_req=*/true);

  abc::Abc_Ntk_t* balanced_aig = abc::Abc_NtkDup(abc::Abc_FrameReadNtk(frame));
  if (!balanced_aig || !abc::Abc_NtkIsStrash(balanced_aig)) {
    if (balanced_aig) abc::Abc_NtkDelete(balanced_aig);
    abc::Abc_NtkDelete(golden_aig);
    return out;
  }

  struct RawSclCand {
    std::string label;
    abc::Abc_Ntk_t* ntk = nullptr;
    double delay_ps = 0.0;
    double map_delay_ps = 0.0;
    double intrinsic_delay_ps = 0.0;
    double est_gain_pct = 0.0;
  };
  std::vector<RawSclCand> raw_cands;

  auto evalSclPoint = [&](const std::string& label, const std::string& map_cmd,
                          const std::string& upsize_cmd, bool restore) {
    if (restore) {
      abc::Abc_FrameReplaceCurrentNetwork(frame, abc::Abc_NtkDup(balanced_aig));
    }
    (void)abc::Cmd_CommandExecute(frame, "dch -f");
    applyConePiArrivalsToAbcNtkLocked(abc::Abc_FrameReadNtk(frame), cone, 0.0f,
                                      /*update_ci_levels=*/false, 0.0f);
    if (abc::Cmd_CommandExecute(frame, map_cmd.c_str()) != 0) return;
    abc::Abc_Ntk_t* mapped_cur = abc::Abc_FrameReadNtk(frame);
    if (!mapped_cur || !abc::Abc_NtkHasMapping(mapped_cur)) return;

    abc::Abc_Ntk_t* mapped_backup = abc::Abc_NtkDup(mapped_cur);
    if (mapped_backup) mapped_backup->pManFunc = mapped_cur->pManFunc;

    bool scl_ok = (abc::Cmd_CommandExecute(frame, "topo") == 0) &&
                  (abc::Cmd_CommandExecute(frame, use_wire ? "buffer -c" : "buffer") == 0);
    if (scl_ok && !upsize_cmd.empty()) {
      const auto cmd = use_wire ? upsize_cmd + " -c" : upsize_cmd;
      scl_ok = (abc::Cmd_CommandExecute(frame, cmd.c_str()) == 0);
    }
    if (scl_ok && opts.recover_area && label != "scl-min-delay") {
      scl_ok = (abc::Cmd_CommandExecute(frame, use_wire ? "dnsize -c" : "dnsize") == 0);
    }
    if (scl_ok) {
      scl_ok = (abc::Cmd_CommandExecute(frame, "topo") == 0);
    }
    abc::Abc_Ntk_t* after_scl = abc::Abc_FrameReadNtk(frame);
    if (!scl_ok || !after_scl || !abc::Abc_NtkHasMapping(after_scl)) {
      if (opts.strict_no_cmd_fallback) {
        if (mapped_backup) abc::Abc_NtkDelete(mapped_backup);
        return;
      }
      if (mapped_backup) {
        abc::Abc_FrameReplaceCurrentNetwork(frame, mapped_backup);
        mapped_backup = nullptr;
        (void)abc::Cmd_CommandExecute(frame, "topo");
        after_scl = abc::Abc_FrameReadNtk(frame);
      }
    }
    if (mapped_backup) abc::Abc_NtkDelete(mapped_backup);
    if (!after_scl || !abc::Abc_NtkHasMapping(after_scl)) return;

    abc::Abc_Ntk_t* dup = abc::Abc_NtkDup(after_scl);
    if (!dup) return;
    dup->pManFunc = after_scl->pManFunc;

    double intr_ps = 0.0, map_ps = 0.0;
    std::vector<double> cand_po_arr_ps;
    const double d_ps = measureSclDelayPs(map_scl, dup, pi_arr_ptr, po_down_ptr, &intr_ps, &map_ps,
                                          &cand_po_arr_ps, has_boundary ? &boundary : nullptr);
    if (!std::isfinite(d_ps) || (orig_delay_ps > 0.0 && d_ps <= 0.0)) {
      abc::Abc_NtkDelete(dup);
      return;
    }

    RawSclCand rc;
    rc.label = label;
    rc.ntk = dup;
    rc.delay_ps = d_ps;
    rc.map_delay_ps = map_ps;
    rc.intrinsic_delay_ps = intr_ps;
    if (orig_delay_ps > 1.0) {
      const double raw_gain = 100.0 * (orig_delay_ps - d_ps) / orig_delay_ps;
      const bool has_large_pi_off =
          cone.has_pi_arrivals && orig_intrinsic_ps > 0.0 &&
          static_cast<double>(max_pi_arr_ps) > 0.50 * orig_delay_ps;
      if (has_large_pi_off) {
        const double orig_tail_ps =
            std::max(0.0, orig_delay_ps - static_cast<double>(max_pi_arr_ps));
        const double logic_denom_ps =
            std::min(orig_delay_ps, std::max(orig_intrinsic_ps, orig_tail_ps));
        const double arr_logic_gain =
            (logic_denom_ps > 1.0) ? (100.0 * (orig_delay_ps - d_ps) / logic_denom_ps) : raw_gain;
        const bool arr_ok = (d_ps <= orig_delay_ps + 2.0);
        const double intr_gain = (orig_intrinsic_ps > 1.0 && intr_ps > 0.0)
                                     ? (100.0 * (orig_intrinsic_ps - intr_ps) / orig_intrinsic_ps)
                                     : 0.0;
        if (!arr_ok) {
          rc.est_gain_pct = std::min(raw_gain, arr_logic_gain);
        } else if (orig_tail_ps < 0.25 * orig_intrinsic_ps) {
          rc.est_gain_pct = std::max(arr_logic_gain, 0.5 * intr_gain);
        } else {
          rc.est_gain_pct = arr_logic_gain;
        }
      } else {
        rc.est_gain_pct = raw_gain;
      }
      // Penalize candidate ranking if worst per-PO slack proxy regressed materially
      if (orig_worst_po_slack_proxy_ps > 0.0 &&
          cand_po_arr_ps.size() == cone.po_downstream_ps.size()) {
        double cand_worst_proxy = 0.0;
        for (size_t i = 0; i < cand_po_arr_ps.size(); ++i) {
          cand_worst_proxy = std::max(
              cand_worst_proxy,
              cand_po_arr_ps[i] + std::max(0.0, static_cast<double>(cone.po_downstream_ps[i])));
        }
        if (cand_worst_proxy > orig_worst_po_slack_proxy_ps + 15.0) {
          rc.est_gain_pct -=
              100.0 * (cand_worst_proxy - orig_worst_po_slack_proxy_ps) / orig_delay_ps;
        }
      }
    }
    raw_cands.push_back(std::move(rc));
  };

  // Probe min-delay ONLY when min-delay or balanced relaxation points are requested!
  // In compact-only mode (`!include_min_delay && scl_relax_ratios.empty()`), NEVER run or leak
  // a min-delay candidate into the candidate pool (P0-14).
  const bool need_delay_probe = opts.include_min_delay || !opts.scl_relax_ratios.empty();
  bool has_run_any = false;
  if (need_delay_probe) {
    evalSclPoint("scl-min-delay", "map -D 1.0 -M 0.0", "upsize", /*restore=*/false);
    has_run_any = true;
    if (!raw_cands.empty()) {
      const double min_delay_ps = raw_cands.front().delay_ps;
      const double min_map_ps =
          (raw_cands.front().map_delay_ps > 0.0) ? raw_cands.front().map_delay_ps : min_delay_ps;
      const double min_intr_ps = (raw_cands.front().intrinsic_delay_ps > 0.0)
                                     ? raw_cands.front().intrinsic_delay_ps
                                     : min_delay_ps;
      const double span_floor_ps = std::min(50.0, 0.25 * min_intr_ps);
      const double min_logic_span_ps =
          (max_pi_arr_ps > 0.0f)
              ? ((min_map_ps > static_cast<double>(max_pi_arr_ps))
                     ? std::max(span_floor_ps,
                                std::min(min_intr_ps,
                                         min_map_ps - static_cast<double>(max_pi_arr_ps)))
                     : std::min(min_intr_ps, min_map_ps))
              : min_map_ps;

      for (double r : opts.scl_relax_ratios) {
        if (r <= 0.0) continue;
        const double mult = 1.0 + r;
        std::string map_cmd;
        if (r <= 0.07) {
          map_cmd = "map -D 1.0 -M 0.0";
        } else {
          const double map_target_ps = min_map_ps + r * min_logic_span_ps;
          std::ostringstream oss;
          oss.imbue(std::locale::classic());
          oss << "map -D " << std::fixed << std::setprecision(2) << map_target_ps << " -M 0.0";
          map_cmd = oss.str();
        }
        const long up_int = std::lround(min_intr_ps * mult);
        const std::string up_cmd =
            (up_int > 0) ? ("upsize -D " + std::to_string(up_int)) : std::string();
        std::ostringstream lbl;
        lbl << "scl-bal-" << static_cast<int>(std::lround(r * 100.0)) << "pct";
        evalSclPoint(lbl.str(), map_cmd, up_cmd, /*restore=*/true);
      }
      if (!opts.include_min_delay && !raw_cands.empty() &&
          raw_cands.front().label == "scl-min-delay") {
        abc::Abc_NtkDelete(raw_cands.front().ntk);
        raw_cands.erase(raw_cands.begin());
      }
    }
  }
  if (opts.include_area_only) {
    evalSclPoint("scl-area", "map -a -M 0.0", "", /*restore=*/has_run_any);
  }

  abc::Abc_NtkDelete(balanced_aig);

  auto computeStructuralFingerprint = [](const ieco::MappedCone& mc) -> uint64_t {
    uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&](uint64_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(mc.nodes.size());
    for (const auto& nd : mc.nodes) {
      mix(static_cast<uint64_t>(nd.master));
      mix(nd.input_connections.size());
      for (const auto& [pname, sig] : nd.input_connections) mix(static_cast<uint64_t>(sig));
    }
    for (uint32_t sig : mc.output_driver_signals) mix(sig);
    return h;
  };

  struct VerifiedCand {
    AbcWindowCandidate cand;
    double est_util_after = 0.0;
    double est_dutil = 0.0;
    double score = 0.0;
    bool compact_feasible = false;
  };
  std::vector<VerifiedCand> verified;
  std::unordered_set<uint64_t> seen_fp;
  const double orig_g = std::max(1.0, static_cast<double>(cone.cone_insts.size()));

  for (auto& rc : raw_cands) {
    if (!rc.ntk) continue;
    abc::Abc_Ntk_t* gdup = abc::Abc_NtkDup(golden_aig);
    abc::Abc_Ntk_t* ccopy = abc::Abc_NtkDup(rc.ntk);
    abc::Abc_Ntk_t* caig = ccopy ? abc::Abc_NtkStrash(ccopy, 0, 1, 0) : nullptr;
    if (ccopy) abc::Abc_NtkDelete(ccopy);
    int cec_ok = 0;
    if (gdup && caig) cec_ok = abc::Abc_NtkDarCec(gdup, caig, 0, 0, 0);
    if (gdup) abc::Abc_NtkDelete(gdup);
    if (caig) abc::Abc_NtkDelete(caig);

    if (cec_ok == 1) {
      ieco::MappedCone mc;
      double area_um2 = 0.0;
      std::string err;
      if (convertMappedNtkToCone(design, timing, genlib, cone, rc.ntk, name_prefix, mc, area_um2,
                                 err)) {
        // Count the converted network including PO adapters. With B's cleanup
        // policy only low-FO internal BUFs disappear, not every buffer -c node.
        uint32_t eff_g = static_cast<uint32_t>(mc.nodes.size());
        if (opts.strip_internal_buffers) {
          const size_t ni = mc.input_nets.size();
          std::vector<size_t> loads(ni + mc.nodes.size());
          std::unordered_set<uint32_t> outputs(mc.output_driver_signals.begin(),
                                               mc.output_driver_signals.end());
          for (const auto& node : mc.nodes) {
            for (const auto& pin : node.input_connections) ++loads.at(pin.second);
          }
          const double dbu = std::max(1, design.dbuPerMicron());
          for (size_t i = 0; i < mc.nodes.size(); ++i) {
            const auto& node = mc.nodes[i];
            if (node.input_connections.size() != 1 || !timing.isMasterBuffer(node.master)) continue;
            const auto in = node.input_connections.front().second;
            if (stripInternalBuffer(in < ni || outputs.contains(in), outputs.contains(ni + i),
                                    loads[ni + i])) {
              --eff_g;
              area_um2 -= static_cast<double>(design.masterSize(node.master).area()) / (dbu * dbu);
            }
          }
        }
        if (opts.max_post_map_gates == 0 || eff_g <= opts.max_post_map_gates) {
          const uint64_t fp = computeStructuralFingerprint(mc);
          if (seen_fp.insert(fp).second) {
            VerifiedCand vc;
            vc.cand.label = rc.label;
            vc.cand.orig_delay_ps = orig_delay_ps;
            vc.cand.mapper_delay_ps = rc.delay_ps;
            vc.cand.est_delay_gain_pct = rc.est_gain_pct;
            vc.cand.logic_span_ps = rc.intrinsic_delay_ps;
            vc.cand.mapped_gate_count = static_cast<uint32_t>(mc.nodes.size());
            vc.cand.retained_gate_count = eff_g;
            vc.cand.mapped_area_um2 = area_um2;
            vc.cand.mapped_cone = std::move(mc);
            if (opts.core_area_um2 > 0.0) {
              vc.est_dutil = (area_um2 - cone.orig_physical_area_um2) / opts.core_area_um2;
              vc.est_util_after = opts.existing_cell_area_um2 / opts.core_area_um2 + vc.est_dutil;
            }
            const bool util_ok =
                (opts.core_area_um2 <= 0.0) || (vc.est_util_after <= opts.max_utilization + 0.015);
            const bool ratio_ok = (static_cast<double>(eff_g) <= orig_g * opts.max_gate_expansion_ratio);
            vc.compact_feasible = util_ok && ratio_ok;
            const double dutil_pct = std::max(0.0, 100.0 * vc.est_dutil);
            const double bloat_pct = std::max(0.0, 100.0 * (static_cast<double>(eff_g) / orig_g - 1.15));
            vc.score = vc.cand.est_delay_gain_pct - 2.0 * dutil_pct - 0.25 * bloat_pct;
            verified.push_back(std::move(vc));
          }
        }
      }
    }
    abc::Abc_NtkDelete(rc.ntk);
  }

  // Diverse Pareto portfolio ordering (puts compact balanced winners FIRST, then fast, then area!)
  std::vector<uint8_t> picked(verified.size(), 0);
  auto pickIdx = [&](size_t idx) {
    if (idx < verified.size() && !picked[idx]) {
      picked[idx] = 1;
      out.push_back(std::move(verified[idx].cand));
    }
  };
  // Slot 0: Best compact-feasible balanced candidate (highest area-penalized gain!)
  {
    size_t best = verified.size();
    for (size_t i = 0; i < verified.size(); ++i) {
      if (!verified[i].compact_feasible) continue;
      if (best == verified.size() || verified[i].score > verified[best].score) best = i;
    }
    pickIdx(best);
  }
  // Slot 1: Best raw-delay winner among physically plausible candidates (est_util <= max_util + 0.03)
  {
    size_t best = verified.size();
    for (size_t i = 0; i < verified.size(); ++i) {
      if (picked[i]) continue;
      if (opts.core_area_um2 > 0.0 && verified[i].est_util_after > opts.max_utilization + 0.03) continue;
      if (best == verified.size() || verified[i].cand.mapper_delay_ps < verified[best].cand.mapper_delay_ps) {
        best = i;
      }
    }
    pickIdx(best);
  }
  // Slot 2: Smallest-area / gate-reducing candidate (e.g. scl-area or scl-bal-35pct)
  {
    size_t best = verified.size();
    for (size_t i = 0; i < verified.size(); ++i) {
      if (picked[i]) continue;
      if (best == verified.size() || verified[i].cand.mapped_area_um2 < verified[best].cand.mapped_area_um2) {
        best = i;
      }
    }
    pickIdx(best);
  }
  // Slot 3+: Remaining candidates ranked by compact_feasible then score descending
  std::vector<size_t> rem;
  for (size_t i = 0; i < verified.size(); ++i) {
    if (!picked[i]) rem.push_back(i);
  }
  std::sort(rem.begin(), rem.end(), [&](size_t a, size_t b) {
    if (verified[a].compact_feasible != verified[b].compact_feasible) {
      return verified[a].compact_feasible;
    }
    return verified[a].score > verified[b].score;
  });
  for (size_t idx : rem) pickIdx(idx);

  if (out_golden_aig && !out.empty()) {
    *out_golden_aig = golden_aig;
  } else {
    abc::Abc_NtkDelete(golden_aig);
  }
  return out;
#endif
}

}  // namespace ecc_placeopt::abc_bridge
