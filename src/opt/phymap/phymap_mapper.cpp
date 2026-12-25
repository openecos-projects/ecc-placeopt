// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/opt/phymap/phymap_mapper.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace ecc_placeopt::phymap {

namespace {

constexpr float kInf = 1e30f;
constexpr float kEpsPs = 0.05f;

inline float manhattanUm(float x0, float y0, float x1, float y1) {
  return std::abs(x0 - x1) + std::abs(y0 - y1);
}

inline SegmentWireRc evalSegmentWireRc(const PhyMapOptions& opts, float x0_um, float y0_um,
                                       float x1_um, float y1_um) {
  if (opts.segment_wire_rc_fn) {
    return opts.segment_wire_rc_fn(x0_um, y0_um, x1_um, y1_um);
  }
  const float dist = manhattanUm(x0_um, y0_um, x1_um, y1_um);
  return {opts.wire_cap_ff_per_um * dist, opts.wire_res_kohm_per_um * dist};
}

/// Wire Elmore delay (ps) and degraded input slew (ps) for a point-to-point segment.
inline void applyInputWireRC(const DelaySlewRF& drv_arr, float x0_um, float y0_um, float x1_um,
                             float y1_um, float sink_pin_cap_ff, const PhyMapOptions& opts,
                             DelaySlewRF& out_pin_in) {
  const auto wrc = evalSegmentWireRc(opts, x0_um, y0_um, x1_um, y1_um);
  const float cw_ff = wrc.cap_ff;
  const float rw_kohm = wrc.res_kohm;
  // kOhm * fF = 1e3 * 1e-15 s = 1e-12 s = 1 ps!
  const float d_wire_ps = rw_kohm * (0.5f * cw_ff + sink_pin_cap_ff);
  const float slew_wire_ps = opts.wire_slew_factor * d_wire_ps;

  out_pin_in.arr_r_ps = drv_arr.arr_r_ps + d_wire_ps;
  out_pin_in.arr_f_ps = drv_arr.arr_f_ps + d_wire_ps;
  out_pin_in.slew_r_ps =
      std::sqrt(drv_arr.slew_r_ps * drv_arr.slew_r_ps + slew_wire_ps * slew_wire_ps);
  out_pin_in.slew_f_ps =
      std::sqrt(drv_arr.slew_f_ps * drv_arr.slew_f_ps + slew_wire_ps * slew_wire_ps);
}

struct NodePhaseMatch {
  bool valid = false;
  bool is_pi = false;
  bool via_inverter = false;  // True iff driven by INV(same_node, 1 - phase)
  bool via_buffer = false;    // True iff compound 2-stage: inner_cell_idx(leaves) -> cell_idx(BUF/INV)
  uint32_t cut_idx = 0;       // Index into PhyCutSet::node_cuts[node]
  uint32_t cell_idx = 0;      // Index into PhyMapLibrary::cells (output stage if via_buffer)
  uint32_t inner_cell_idx = 0;  // Inner logic gate index when via_buffer == true
  uint8_t num_inputs = 0;
  std::array<uint32_t, 4> leaf_nodes{0, 0, 0, 0};  // Bound to cell pins 0..num_inputs-1
  std::array<uint8_t, 4> leaf_phases{0, 0, 0, 0};

  float x_um = 0.0f;
  float y_um = 0.0f;
  DelaySlewRF arrival{};     // Evaluated at C_lo = est_out_cap_ff
  DelaySlewRF arrival_hi{};  // Evaluated at heavy load C_hi (2-point lower-envelope Pareto!)
  float req_r_ps = kInf;
  float req_f_ps = kInf;
  float area_flow = kInf;
  float wl_flow = kInf;
  float cong_flow = 0.0f;
  float sum_in_cap_ff = 0.0f;
  float max_in_cap_ff = 0.0f;
  float crit_in_cap_ff = 0.0f;  // Pin cap on the latest-arriving input pin
  float max_cap_ff = 0.0f;
  bool electrical_ok = false;

  bool meets(const DelaySlewRF& a) const {
    return a.arr_r_ps <= req_r_ps + kEpsPs && a.arr_f_ps <= req_f_ps + kEpsPs;
  }
};

struct NodeMapState {
  static constexpr size_t kMaxPareto = 10;
  NodePhaseMatch phase[2];
  std::vector<NodePhaseMatch> pareto[2];  // Load-conditioned lower-envelope alternatives per phase
  float est_refs = 1.0f;                  // Estimated fanout reference count (ERef)
  float est_out_cap_ff[2]{6.0f, 6.0f};    // Estimated/exact output load capacitance (fF) per phase
  float hi_probe_cap_ff = 35.0f;          // Heavy-load probe C_hi for 2-point envelope retention
  uint32_t map_refs[2]{0, 0};             // Active cover reference count per phase
};

inline bool paretoDominates(const NodePhaseMatch& a, const NodePhaseMatch& b) {
  if (a.electrical_ok != b.electrical_ok) return a.electrical_ok && !b.electrical_ok;
  // Require dominance at BOTH light load C_lo AND heavy load C_hi + critical-input cap so a
  // low-logical-effort / strong-drive cover that wins after a Liberty load crossover is NEVER
  // pruned at small estimated load!
  return a.arrival.arr_r_ps <= b.arrival.arr_r_ps + 0.1f &&
         a.arrival.arr_f_ps <= b.arrival.arr_f_ps + 0.1f &&
         a.arrival_hi.arr_r_ps <= b.arrival_hi.arr_r_ps + 0.1f &&
         a.arrival_hi.arr_f_ps <= b.arrival_hi.arr_f_ps + 0.1f &&
         a.arrival.slew_r_ps <= b.arrival.slew_r_ps + 0.5f &&
         a.arrival.slew_f_ps <= b.arrival.slew_f_ps + 0.5f &&
         a.sum_in_cap_ff <= b.sum_in_cap_ff + 0.05f &&
         a.max_in_cap_ff <= b.max_in_cap_ff + 0.05f &&
         a.crit_in_cap_ff <= b.crit_in_cap_ff + 0.05f &&
         a.area_flow <= b.area_flow + 1e-4f &&
         a.wl_flow <= b.wl_flow + 0.1f &&
         a.max_cap_ff >= b.max_cap_ff - 0.1f;
}

inline void insertParetoCandidate(std::vector<NodePhaseMatch>& front, const NodePhaseMatch& cand,
                                  size_t max_size = NodeMapState::kMaxPareto) {
  if (!cand.valid) return;
  for (auto& e : front) {
    if (e.cell_idx == cand.cell_idx && e.via_inverter == cand.via_inverter &&
        e.via_buffer == cand.via_buffer && e.inner_cell_idx == cand.inner_cell_idx &&
        e.num_inputs == cand.num_inputs && e.leaf_nodes == cand.leaf_nodes &&
        e.leaf_phases == cand.leaf_phases) {
      if (cand.arrival.worstArr() < e.arrival.worstArr() - 1e-4f ||
          cand.arrival_hi.worstArr() < e.arrival_hi.worstArr() - 1e-4f) {
        e = cand;
      }
      return;
    }
    if (paretoDominates(e, cand)) return;
  }
  front.erase(std::remove_if(front.begin(), front.end(),
                             [&](const NodePhaseMatch& e) { return paretoDominates(cand, e); }),
              front.end());
  front.push_back(cand);
  if (front.size() <= max_size) return;

  // Retain distinct load-conditioned physical anchors: fastest at C_lo, fastest at heavy C_hi,
  // lowest critical-input cap, lowest sum input cap, sharpest slew (C_lo & C_hi), smallest
  // area_flow, highest output max_cap headroom, and balanced arrival+slew.
  std::vector<uint8_t> keep(front.size(), 0);
  auto markBest = [&](auto&& key_fn) {
    size_t best_i = front.size();
    float best_v = kInf;
    for (size_t i = 0; i < front.size(); ++i) {
      const float v = key_fn(front[i]);
      if (best_i == front.size() || v < best_v) {
        best_v = v;
        best_i = i;
      }
    }
    if (best_i < front.size()) keep[best_i] = 1;
  };
  markBest([](const NodePhaseMatch& m) {
    return (m.electrical_ok ? 0.0f : 1e6f) + m.arrival.worstArr();
  });
  markBest([](const NodePhaseMatch& m) {
    return (m.electrical_ok ? 0.0f : 1e6f) + m.arrival_hi.worstArr();
  });
  markBest([](const NodePhaseMatch& m) {
    return (m.electrical_ok ? 0.0f : 1e6f) + m.crit_in_cap_ff;
  });
  markBest([](const NodePhaseMatch& m) {
    return (m.electrical_ok ? 0.0f : 1e6f) + m.sum_in_cap_ff;
  });
  markBest([](const NodePhaseMatch& m) {
    return (m.electrical_ok ? 0.0f : 1e6f) + m.arrival.worstSlew();
  });
  markBest([](const NodePhaseMatch& m) {
    return (m.electrical_ok ? 0.0f : 1e6f) + m.arrival_hi.worstSlew();
  });
  markBest([](const NodePhaseMatch& m) {
    return (m.electrical_ok ? 0.0f : 1e6f) + m.area_flow;
  });
  markBest([](const NodePhaseMatch& m) {
    return (m.electrical_ok ? 0.0f : 1e6f) - m.max_cap_ff;
  });
  markBest([](const NodePhaseMatch& m) {
    return (m.electrical_ok ? 0.0f : 1e6f) + m.arrival.worstArr() + 0.35f * m.arrival.worstSlew();
  });
  markBest([](const NodePhaseMatch& m) {
    return (m.electrical_ok ? 0.0f : 1e6f) + m.arrival_hi.worstArr() + 0.35f * m.arrival_hi.worstSlew();
  });

  std::vector<NodePhaseMatch> pruned;
  pruned.reserve(max_size);
  for (size_t i = 0; i < front.size() && pruned.size() < max_size; ++i) {
    if (keep[i]) pruned.push_back(front[i]);
  }
  for (size_t i = 0; i < front.size() && pruned.size() < max_size; ++i) {
    if (!keep[i]) pruned.push_back(front[i]);
  }
  front = std::move(pruned);
}

struct PinBinding {
  std::array<uint32_t, 4> leaf_nodes{0, 0, 0, 0};
  std::array<uint8_t, 4> leaf_phases{0, 0, 0, 0};
};

/// Compute base pin binding for matching `cut` (target_tt) with `cell` via NP4.
inline PinBinding computeBaseBinding(const PhyCut& cut, const Np4CanonEntry& ce_cut,
                                     const PhyCell& cell) {
  PinBinding b;
  const uint8_t k = cell.num_inputs;
  for (uint8_t j = 0; j < 4; ++j) {
    const uint8_t cpin = cell.canon_perm[j];
    if (cpin < k) {
      const uint8_t lidx = ce_cut.perm[j];
      b.leaf_nodes[cpin] = cut.leaves[lidx];
      b.leaf_phases[cpin] =
          static_cast<uint8_t>(((ce_cut.in_neg >> j) ^ (cell.canon_in_neg >> j)) & 1u);
    }
  }
  return b;
}

inline PinBinding applySymPerm(const PinBinding& base, const PinSymmetry& sp, uint8_t k) {
  PinBinding out;
  for (uint8_t p = 0; p < k; ++p) {
    // cell(x) == cell(y) with x[perm[j]] = y[j] xor neg[j].
    out.leaf_nodes[sp.perm[p]] = base.leaf_nodes[p];
    out.leaf_phases[sp.perm[p]] = base.leaf_phases[p] ^ ((sp.neg >> p) & 1u);
  }
  return out;
}

/// Build node_id -> PI index map (-1 for non-PI nodes).
std::vector<int32_t> buildPiIndexMap(const PhyAig& aig) {
  std::vector<int32_t> map(aig.numNodes(), -1);
  for (uint32_t i = 0; i < aig.numPis(); ++i) {
    if (aig.pis[i].node_id < map.size()) map[aig.pis[i].node_id] = static_cast<int32_t>(i);
  }
  return map;
}

/// Apply upstream PI driver load delta to a PI arrival/slew when mapping directly from a PI.
inline DelaySlewRF adjustPiArrivalForLoad(const DelaySlewRF& base_arr, float drv_res_kohm,
                                          float delta_cap_ff, float wire_slew_factor) {
  DelaySlewRF out = base_arr;
  if (!(drv_res_kohm > 0.0f) || std::abs(delta_cap_ff) < 1e-5f) return out;
  const float d_up_ps = drv_res_kohm * delta_cap_ff;
  out.arr_r_ps += d_up_ps;
  out.arr_f_ps += d_up_ps;
  if (d_up_ps > 0.0f) {
    const float ds = wire_slew_factor * d_up_ps;
    out.slew_r_ps = std::hypot(out.slew_r_ps, ds);
    out.slew_f_ps = std::hypot(out.slew_f_ps, ds);
  }
  return out;
}

/// Evaluate a candidate `(cell, binding)` placed at `(gx, gy)` driving `out_cap_ff` and `hi_cap_ff`.
inline bool evalCandidate(const PhyCell& cell, const PinBinding& bind, float gx, float gy,
                          float out_cap_ff, float hi_cap_ff, const PhyAig& aig,
                          const std::vector<int32_t>& pi_idx_map,
                          const std::vector<NodeMapState>& state, const PhyMapOptions& opts,
                          DelaySlewRF& out_arr, DelaySlewRF& out_arr_hi, float& out_crit_in_cap_ff,
                          float& out_local_wl, float& out_local_cong, bool& out_pi_cap_ok) {
  DelaySlewRF pin_in[4];
  float wl = 0.0f;
  float cong = 0.0f;
  out_pi_cap_ok = true;
  float latest_pin_arr = -kInf;
  out_crit_in_cap_ff = 0.0f;
  for (uint8_t p = 0; p < cell.num_inputs; ++p) {
    const uint32_t ln = bind.leaf_nodes[p];
    const uint8_t lp = bind.leaf_phases[p];
    const auto& lm = state[ln].phase[lp];
    if (!lm.valid) return false;
    const float dist = manhattanUm(lm.x_um, lm.y_um, gx, gy);
    wl += dist;
    if (opts.congestion_fn && opts.alpha_congestion > 0.0f) {
      cong += opts.congestion_fn(lm.x_um, lm.y_um, gx, gy);
    }
    DelaySlewRF src_arr = lm.arrival;
    const float pin_cap = cell.pinCapMaxFf(p);
    if (lm.is_pi && ln < pi_idx_map.size() && pi_idx_map[ln] >= 0) {
      const auto& pi = aig.pis[static_cast<size_t>(pi_idx_map[ln])];
      const float fo = std::max(1.0f, static_cast<float>(aig.nodes[ln].fanout_count));
      const float orig_share = pi.orig_cone_cap_ff / fo;
      const float delta_c = pin_cap - orig_share;
      // Avoid over-crediting load reductions in Pass 1/2 before full cover fanout is known.
      const float eff_delta_c =
          (delta_c < 0.0f) ? std::max(delta_c, -0.5f * orig_share) : delta_c;
      if (pi.drv_res_kohm > 0.0f) {
        // Charge extra upstream load penalty when PI has external side branches to protect.
        const float side_mult = (pi.has_side_branch && eff_delta_c > 0.0f) ? 1.5f : 1.0f;
        src_arr = adjustPiArrivalForLoad(src_arr, pi.drv_res_kohm * side_mult, eff_delta_c,
                                         opts.wire_slew_factor);
      }
      const float eff_pi_cap_lim = std::max(pi.max_cap_ff, pi.ext_cap_ff + pi.orig_cone_cap_ff);
      if (pi.max_cap_ff > 0.0f &&
          pi.ext_cap_ff + pi.orig_cone_cap_ff + delta_c > eff_pi_cap_lim + 1e-3f) {
        out_pi_cap_ok = false;
      }
    }
    applyInputWireRC(src_arr, lm.x_um, lm.y_um, gx, gy, pin_cap, opts, pin_in[p]);
    const float pin_w = pin_in[p].worstArr();
    if (pin_w > latest_pin_arr) {
      latest_pin_arr = pin_w;
      out_crit_in_cap_ff = pin_cap;
    } else if (std::abs(pin_w - latest_pin_arr) <= 1.0f) {
      out_crit_in_cap_ff = std::max(out_crit_in_cap_ff, pin_cap);
    }
  }
  out_arr = cell.eval(pin_in, out_cap_ff);
  out_arr_hi = (hi_cap_ff > out_cap_ff + 0.1f) ? cell.eval(pin_in, hi_cap_ff) : out_arr;
  out_local_wl = wl;
  out_local_cong = cong;
  return true;
}

/// Choose the fastest inverter in `lib.inv_cells` (or smallest timing-legal inverter in Pass 2).
bool tryInverterOption(uint32_t node_id, uint8_t dst_phase, bool timing_only, const PhyAig& aig,
                       const std::vector<int32_t>& pi_idx_map, const PhyMapLibrary& lib,
                       std::vector<NodeMapState>& state, const PhyMapOptions& opts,
                       NodePhaseMatch& cand_out) {
  const uint8_t src_phase = dst_phase ^ 1u;
  const auto& src_m = state[node_id].phase[src_phase];
  if (!src_m.valid || src_m.via_inverter || src_m.via_buffer) return false;
  if (lib.inv_cells.empty()) return false;

  const float out_cap = state[node_id].est_out_cap_ff[dst_phase];
  const float hi_cap = std::max(state[node_id].hi_probe_cap_ff, out_cap);
  const float eref = std::max(1.0f, state[node_id].est_refs);

  bool found = false;
  float best_score = kInf;
  float best_arr_ps = kInf;
  NodePhaseMatch best;

  for (uint32_t inv_idx : lib.inv_cells) {
    const auto& inv = lib.cells[inv_idx];
    DelaySlewRF src_arr = src_m.arrival;
    bool pi_cap_ok = true;
    if (src_m.is_pi && node_id < pi_idx_map.size() && pi_idx_map[node_id] >= 0) {
      const auto& pi = aig.pis[static_cast<size_t>(pi_idx_map[node_id])];
      const float pin_cap = inv.pinCapMaxFf(0);
      const float fo = std::max(1.0f, static_cast<float>(aig.nodes[node_id].fanout_count));
      const float orig_share = pi.orig_cone_cap_ff / fo;
      const float delta_c = pin_cap - orig_share;
      const float eff_delta_c =
          (delta_c < 0.0f) ? std::max(delta_c, -0.5f * orig_share) : delta_c;
      if (pi.drv_res_kohm > 0.0f) {
        const float side_mult = (pi.has_side_branch && eff_delta_c > 0.0f) ? 1.5f : 1.0f;
        src_arr = adjustPiArrivalForLoad(src_arr, pi.drv_res_kohm * side_mult, eff_delta_c,
                                         opts.wire_slew_factor);
      }
      const float eff_pi_cap_lim = std::max(pi.max_cap_ff, pi.ext_cap_ff + pi.orig_cone_cap_ff);
      if (pi.max_cap_ff > 0.0f &&
          pi.ext_cap_ff + pi.orig_cone_cap_ff + delta_c > eff_pi_cap_lim + 1e-3f) {
        pi_cap_ok = false;
      }
    }
    DelaySlewRF pin_in = src_arr;
    // Helper and source use the same virtual coordinate.
    applyInputWireRC(src_arr, src_m.x_um, src_m.y_um, src_m.x_um, src_m.y_um, inv.pinCapMaxFf(0),
                     opts, pin_in);
    const DelaySlewRF arr = inv.eval(&pin_in, out_cap);
    const DelaySlewRF arr_hi = (hi_cap > out_cap + 0.1f) ? inv.eval(&pin_in, hi_cap) : arr;
    const float w_arr = arr.worstArr();
    const bool elec_ok =
        pi_cap_ok && (out_cap <= inv.max_cap_ff) && (arr.worstSlew() <= inv.max_slew_ps);
    const float af = (inv.area_um2 + src_m.area_flow) / eref;
    const float wf = src_m.wl_flow / eref;
    const float cf = src_m.cong_flow / eref;

    NodePhaseMatch cand;
    cand.valid = true;
    cand.is_pi = false;
    cand.via_inverter = true;
    cand.via_buffer = false;
    cand.cell_idx = inv_idx;
    cand.num_inputs = 1;
    cand.leaf_nodes[0] = node_id;
    cand.leaf_phases[0] = src_phase;
    cand.x_um = src_m.x_um;
    cand.y_um = src_m.y_um;
    cand.arrival = arr;
    cand.arrival_hi = arr_hi;
    cand.area_flow = af;
    cand.wl_flow = wf;
    cand.cong_flow = cf;
    cand.sum_in_cap_ff = inv.pinCapMaxFf(0);
    cand.max_in_cap_ff = inv.pinCapMaxFf(0);
    cand.crit_in_cap_ff = inv.pinCapMaxFf(0);
    cand.max_cap_ff = inv.max_cap_ff;
    cand.electrical_ok = elec_ok;
    insertParetoCandidate(state[node_id].pareto[dst_phase], cand);

    if (timing_only) {
      const float score = w_arr;
      if (!found || (elec_ok != best.electrical_ok
                         ? elec_ok
                         : score < best_score - 1e-4f ||
                               (std::abs(score - best_score) <= 1e-4f &&
                                inv.area_um2 < lib.cells[best.cell_idx].area_um2))) {
        best_score = score;
        best_arr_ps = w_arr;
        found = true;
        best = cand;
      }
    } else {
      if (!state[node_id].phase[dst_phase].meets(arr)) continue;
      if (!elec_ok) continue;
      const float score = af + opts.alpha_wirelength * wf + opts.alpha_congestion * cf;
      if (score < best_score - 1e-5f ||
          (std::abs(score - best_score) <= 1e-5f && w_arr < best_arr_ps)) {
        best_score = score;
        best_arr_ps = w_arr;
        found = true;
        best = cand;
      }
    }
  }
  if (found) cand_out = best;
  return found;
}

/// Liberty-crossover 2-stage output-buffer / inverter co-mapping (`{compact inner gate -> strong
/// BUF/INV}`) on loaded PO roots: automatically triggers whenever `d_inner(C_buf) + d_buf(C_po)`
/// beats single-stage direct drive (zero fixed cap threshold!).
bool tryBufferedOutputOption(uint32_t node_id, uint8_t dst_phase, bool timing_only,
                             const PhyAig& aig, const std::vector<int32_t>& pi_idx_map,
                             const PhyMapLibrary& lib, std::vector<NodeMapState>& state,
                             const PhyMapOptions& opts, NodePhaseMatch& cand_out) {
  if (aig.nodes[node_id].is_pi) return false;
  auto& st = state[node_id];
  const float out_cap = st.est_out_cap_ff[dst_phase];
  const float hi_cap = std::max(st.hi_probe_cap_ff, out_cap);
  const float eref = std::max(1.0f, st.est_refs);

  bool found = false;
  float best_score = kInf;
  float best_arr_ps = kInf;
  NodePhaseMatch best;

  auto tryStageSet = [&](const std::vector<uint32_t>& drv_cells, uint8_t inner_phase) {
    if (drv_cells.empty()) return;
    // Collect up to 4 distinct direct inner candidates from `pareto[inner_phase]` (+ active match).
    std::vector<NodePhaseMatch> inners;
    if (st.phase[inner_phase].valid && !st.phase[inner_phase].is_pi &&
        !st.phase[inner_phase].via_inverter && !st.phase[inner_phase].via_buffer) {
      inners.push_back(st.phase[inner_phase]);
    }
    for (const auto& pc : st.pareto[inner_phase]) {
      if (!pc.valid || pc.is_pi || pc.via_inverter || pc.via_buffer) continue;
      bool dup = false;
      for (const auto& ex : inners) {
        if (ex.cell_idx == pc.cell_idx && ex.leaf_nodes == pc.leaf_nodes &&
            ex.leaf_phases == pc.leaf_phases) {
          dup = true;
          break;
        }
      }
      if (!dup) inners.push_back(pc);
      if (inners.size() >= 4u) break;
    }
    if (inners.empty()) return;

    for (const auto& im : inners) {
      const auto& inner_cell = lib.cells[im.cell_idx];
      float leaf_af = 0.0f, leaf_wf = 0.0f, leaf_cf = 0.0f;
      bool leaves_ok = true;
      for (uint8_t p = 0; p < im.num_inputs; ++p) {
        const auto& lm = state[im.leaf_nodes[p]].phase[im.leaf_phases[p]];
        if (!lm.valid) {
          leaves_ok = false;
          break;
        }
        leaf_af += lm.area_flow;
        leaf_wf += lm.wl_flow;
        leaf_cf += lm.cong_flow;
      }
      if (!leaves_ok) continue;

      for (uint32_t drv_idx : drv_cells) {
        const auto& drv = lib.cells[drv_idx];
        const float buf_cin = drv.pinCapMaxFf(0);
        DelaySlewRF inner_arr, inner_arr_dummy;
        float crit_cin = 0.0f, local_wl = 0.0f, local_cong = 0.0f;
        bool pi_cap_ok = true;
        if (!evalCandidate(inner_cell, {im.leaf_nodes, im.leaf_phases}, im.x_um, im.y_um, buf_cin,
                           buf_cin, aig, pi_idx_map, state, opts, inner_arr, inner_arr_dummy,
                           crit_cin, local_wl, local_cong, pi_cap_ok)) {
          continue;
        }
        const bool inner_elec_ok =
            pi_cap_ok && (buf_cin <= inner_cell.max_cap_ff) &&
            (inner_arr.worstSlew() <= inner_cell.max_slew_ps);
        const DelaySlewRF arr = drv.eval(&inner_arr, out_cap);
        const DelaySlewRF arr_hi =
            (hi_cap > out_cap + 0.1f) ? drv.eval(&inner_arr, hi_cap) : arr;
        const bool elec_ok =
            inner_elec_ok && (out_cap <= drv.max_cap_ff) && (arr.worstSlew() <= drv.max_slew_ps);
        const float af = (inner_cell.area_um2 + drv.area_um2 + leaf_af) / eref;
        const float wf = (local_wl + leaf_wf) / eref;
        const float cf = (local_cong + leaf_cf) / eref;

        NodePhaseMatch cand = im;
        cand.valid = true;
        cand.is_pi = false;
        cand.via_inverter = false;
        cand.via_buffer = true;
        cand.inner_cell_idx = im.cell_idx;
        cand.cell_idx = drv_idx;
        cand.arrival = arr;
        cand.arrival_hi = arr_hi;
        cand.area_flow = af;
        cand.wl_flow = wf;
        cand.cong_flow = cf;
        cand.crit_in_cap_ff = crit_cin;
        cand.max_cap_ff = drv.max_cap_ff;
        cand.electrical_ok = elec_ok;
        insertParetoCandidate(st.pareto[dst_phase], cand);

        const float w_arr = arr.worstArr();
        if (timing_only) {
          if (!found || (elec_ok != best.electrical_ok
                             ? elec_ok
                             : w_arr < best_score - 1e-4f ||
                                   (std::abs(w_arr - best_score) <= 1e-4f && af < best.area_flow))) {
            best_score = w_arr;
            best_arr_ps = w_arr;
            found = true;
            best = cand;
          }
        } else {
          if (!st.phase[dst_phase].meets(arr) || !elec_ok) continue;
          const float score = af + opts.alpha_wirelength * wf + opts.alpha_congestion * cf;
          if (score < best_score - 1e-5f ||
              (std::abs(score - best_score) <= 1e-5f && w_arr < best_arr_ps)) {
            best_score = score;
            best_arr_ps = w_arr;
            found = true;
            best = cand;
          }
        }
      }
    }
  };

  tryStageSet(lib.inv_cells, dst_phase ^ 1u);
  tryStageSet(lib.buf_cells, dst_phase);
  if (found) cand_out = best;
  return found;
}

/// Match one `(node_id, phase)` across all cuts and matching cell variants.
bool matchNodePhase(uint32_t node_id, uint8_t phase, bool timing_only, const PhyAig& aig,
                    const std::vector<int32_t>& pi_idx_map, const PhyCutSet& cuts,
                    const PhyMapLibrary& lib, std::vector<NodeMapState>& state,
                    const PhyMapOptions& opts) {
  const auto& np4 = getNp4CanonTable();
  auto& st = state[node_id];
  const float out_cap = st.est_out_cap_ff[phase];
  const float eref = std::max(1.0f, st.est_refs);

  bool found = false;
  float best_score = kInf;
  float best_arr_ps = kInf;
  NodePhaseMatch best;

  const auto& node_cuts = cuts.node_cuts[node_id];
  for (uint32_t cidx = 0; cidx < node_cuts.size(); ++cidx) {
    const auto& cut = node_cuts[cidx];
    if (cut.is_trivial || cut.size == 0) continue;

    const uint16_t target_tt =
        (phase == 0) ? cut.truth_table : static_cast<uint16_t>(~cut.truth_table);
    const auto& ce_cut = np4[target_tt];
    const auto* grp = lib.findGroup(cut.size, ce_cut.canon_tt);
    if (!grp || grp->empty()) continue;

    // Precompute leaf area/wl/cong flow once per cut (independent of cell drive variant!).
    for (uint32_t cell_idx : *grp) {
      const auto& cell = lib.cells[cell_idx];
      const PinBinding base_bind = computeBaseBinding(cut, ce_cut, cell);

      for (const auto& sp : cell.sym_perms) {
        const PinBinding bind = applySymPerm(base_bind, sp, cell.num_inputs);
        float leaf_af = 0.0f;
        float leaf_wf = 0.0f;
        float leaf_cf = 0.0f;
        bool leaves_ok = true;
        for (uint8_t p = 0; p < cell.num_inputs; ++p) {
          const auto& lm = state[bind.leaf_nodes[p]].phase[bind.leaf_phases[p]];
          if (!lm.valid) {
            leaves_ok = false;
            break;
          }
          leaf_af += lm.area_flow;
          leaf_wf += lm.wl_flow;
          leaf_cf += lm.cong_flow;
        }
        if (!leaves_ok) continue;

        const float af = (cell.area_um2 + leaf_af) / eref;

        DelaySlewRF arr, arr_hi;
        float crit_cin = 0.0f;
        float local_wl = 0.0f;
        float local_cong = 0.0f;
        bool pi_cap_ok = true;
        const float hi_cap = std::max(st.hi_probe_cap_ff, out_cap);
        if (!evalCandidate(cell, bind, cut.x_um, cut.y_um, out_cap, hi_cap, aig, pi_idx_map, state,
                           opts, arr, arr_hi, crit_cin, local_wl, local_cong, pi_cap_ok)) {
          continue;
        }
        const float w_arr = arr.worstArr();
        const bool elec_ok =
            pi_cap_ok && (out_cap <= cell.max_cap_ff) && (arr.worstSlew() <= cell.max_slew_ps);
        const float wf = (local_wl + leaf_wf) / eref;
        const float cf = (local_cong + leaf_cf) / eref;
        float sum_cin = 0.0f;
        float max_cin = 0.0f;
        for (uint8_t p = 0; p < cell.num_inputs; ++p) {
          const float pc = cell.pinCapMaxFf(p);
          sum_cin += pc;
          max_cin = std::max(max_cin, pc);
        }

        NodePhaseMatch cand;
        cand.valid = true;
        cand.is_pi = false;
        cand.via_inverter = false;
        cand.via_buffer = false;
        cand.cut_idx = cidx;
        cand.cell_idx = cell_idx;
        cand.num_inputs = cell.num_inputs;
        cand.leaf_nodes = bind.leaf_nodes;
        cand.leaf_phases = bind.leaf_phases;
        cand.x_um = cut.x_um;
        cand.y_um = cut.y_um;
        cand.arrival = arr;
        cand.arrival_hi = arr_hi;
        cand.area_flow = af;
        cand.wl_flow = wf;
        cand.cong_flow = cf;
        cand.sum_in_cap_ff = sum_cin;
        cand.max_in_cap_ff = max_cin;
        cand.crit_in_cap_ff = crit_cin;
        cand.max_cap_ff = cell.max_cap_ff;
        cand.electrical_ok = elec_ok;
        insertParetoCandidate(st.pareto[phase], cand);

        if (timing_only) {
          const float score = w_arr;
          if (!found ||
              (elec_ok != best.electrical_ok
                   ? elec_ok
                   : score < best_score - 1e-4f ||
                         (std::abs(score - best_score) <= 1e-4f && af < best.area_flow))) {
            best_score = score;
            best_arr_ps = w_arr;
            found = true;
            best = cand;
          }
        } else {
          if (!st.phase[phase].meets(arr)) continue;
          if (!elec_ok) continue;
          const float score = af + opts.alpha_wirelength * wf + opts.alpha_congestion * cf;
          if (score < best_score - 1e-5f ||
              (std::abs(score - best_score) <= 1e-5f && w_arr < best_arr_ps)) {
            best_score = score;
            best_arr_ps = w_arr;
            found = true;
            best = cand;
          }
        }
      }
    }
  }

  // Retain a direct match if no new one meets the frozen budget. Refresh
  // its inputs now so fanouts see this pass's actual slew and area flow.
  auto& old = st.phase[phase];
  if (!found && old.valid && !old.via_inverter && !old.via_buffer) {
    float wl = 0, cong = 0, crit_cin = 0;
    bool pi_cap_ok = true;
    const auto& cell = lib.cells[old.cell_idx];
    const float hi_cap = std::max(st.hi_probe_cap_ff, out_cap);
    if (!evalCandidate(cell, {old.leaf_nodes, old.leaf_phases}, old.x_um, old.y_um, out_cap, hi_cap,
                       aig, pi_idx_map, state, opts, old.arrival, old.arrival_hi, crit_cin, wl,
                       cong, pi_cap_ok))
      return false;
    old.crit_in_cap_ff = crit_cin;
    float af = cell.area_um2;
    for (unsigned p = 0; p < old.num_inputs; ++p) {
      const auto& leaf = state[old.leaf_nodes[p]].phase[old.leaf_phases[p]];
      af += leaf.area_flow;
      wl += leaf.wl_flow;
      cong += leaf.cong_flow;
    }
    old.area_flow = af / eref;
    old.wl_flow = wl / eref;
    old.cong_flow = cong / eref;
  }
  if (found) {
    best.req_r_ps = st.phase[phase].req_r_ps;
    best.req_f_ps = st.phase[phase].req_f_ps;
    st.phase[phase] = best;
    return true;
  }
  return st.phase[phase].valid;
}

/// Trace active cover from POs to update `map_refs` and smoothed `est_refs` / `est_out_cap_ff`.
void updateActiveCoverRefsAndLoads(const PhyAig& aig, const PhyMapLibrary& lib,
                                   const PhyMapOptions& opts, std::vector<NodeMapState>& state,
                                   bool update_eref) {
  const uint32_t n_nodes = aig.numNodes();
  for (auto& s : state) {
    s.map_refs[0] = 0;
    s.map_refs[1] = 0;
  }

  // Track active fanout sink pin caps and bounding box per (node, phase).
  struct NetLoadAccum {
    float pin_cap_ff = 0.0f;
    float po_live_wire_ff = 0.0f;
    float po_orig_hpwl_um = 0.0f;
    float xmin = kInf, ymin = kInf, xmax = -kInf, ymax = -kInf;
    uint32_t sinks = 0;
    void addSink(float x, float y, float cap_ff) {
      pin_cap_ff += cap_ff;
      xmin = std::min(xmin, x);
      ymin = std::min(ymin, y);
      xmax = std::max(xmax, x);
      ymax = std::max(ymax, y);
      ++sinks;
    }
  };
  std::vector<std::array<NetLoadAccum, 2>> net_loads(n_nodes);

  // Seed from POs (preserving live 3D CapTable / GR extracted wire capacitance on PO nets!).
  for (const auto& po : aig.pos) {
    if (litIsConst(po.lit)) continue;
    const uint32_t nid = litNode(po.lit);
    const uint8_t ph = litCompl(po.lit) ? 1u : 0u;
    ++state[nid].map_refs[ph];
    net_loads[nid][ph].po_live_wire_ff += po.live_wire_cap_ff;
    net_loads[nid][ph].po_orig_hpwl_um =
        std::max(net_loads[nid][ph].po_orig_hpwl_um, po.orig_hpwl_um);
    po.forEachSink(
        [&](const auto& sink) { net_loads[nid][ph].addSink(sink.x_um, sink.y_um, sink.cap_ff); });
  }

  // Reverse topological sweep: propagate active references and sink caps.
  for (uint32_t id = n_nodes; id-- > 1;) {
    // Visit inverter-driven phase first so it marks its opposite phase in the same node.
    uint8_t order[2] = {0, 1};
    if (state[id].phase[1].via_inverter && !state[id].phase[0].via_inverter) {
      order[0] = 1;
      order[1] = 0;
    }
    for (uint8_t ph : order) {
      if (state[id].map_refs[ph] == 0) continue;
      const auto& m = state[id].phase[ph];
      if (!m.valid || m.is_pi) continue;
      const auto& in_cell = lib.cells[m.via_buffer ? m.inner_cell_idx : m.cell_idx];
      for (uint8_t p = 0; p < m.num_inputs; ++p) {
        const uint32_t ln = m.leaf_nodes[p];
        const uint8_t lp = m.leaf_phases[p];
        ++state[ln].map_refs[lp];
        net_loads[ln][lp].addSink(m.x_um, m.y_um, in_cell.pinCapMaxFf(p));
      }
    }
  }

  // Update est_refs & est_out_cap_ff for next pass using 3D CapTable segment wire RC + live PO wire cap.
  for (uint32_t id = 1; id < n_nodes; ++id) {
    const uint32_t total_refs = state[id].map_refs[0] + state[id].map_refs[1];
    if (update_eref) {
      // Standard priority-cut ERef blending.
      state[id].est_refs =
          std::max(1.0f, 0.5f * state[id].est_refs + 0.5f * static_cast<float>(total_refs));
    }
    for (uint8_t ph = 0; ph < 2; ++ph) {
      auto& acc = net_loads[id][ph];
      if (acc.sinks > 0 && state[id].phase[ph].valid) {
        const auto& m = state[id].phase[ph];
        const float xmin = std::min(acc.xmin, m.x_um);
        const float ymin = std::min(acc.ymin, m.y_um);
        const float xmax = std::max(acc.xmax, m.x_um);
        const float ymax = std::max(acc.ymax, m.y_um);
        const float hpwl = (xmax - xmin) + (ymax - ymin);
        float wire_cap_ff = evalSegmentWireRc(opts, xmin, ymin, xmax, ymax).cap_ff;
        if (acc.po_live_wire_ff > 0.0f) {
          const float scale_f =
              (acc.po_orig_hpwl_um > 1.0f) ? std::clamp(hpwl / acc.po_orig_hpwl_um, 0.35f, 3.0f)
                                           : 1.0f;
          wire_cap_ff = std::max(wire_cap_ff, acc.po_live_wire_ff * scale_f);
        }
        state[id].est_out_cap_ff[ph] = acc.pin_cap_ff + wire_cap_ff;
      }
    }
  }
}

struct TimingBudget {
  // Flattened in aig.pos / po.forEachSink order. Keep arrival and RAT at
  // the receiver, so a later cut move only changes the candidate wire delay.
  std::vector<std::pair<float, float>> limits_ps;
  // Pass-1 anchored ceiling on PI side-branch slowdown (ps), guaranteeing Pass 1 is feasible
  // while blocking Pass 2/3 from introducing new side-branch regressions!
  float pi_side_limit_ps = 2.0f;
};

TimingBudget freezeTimingBudget(const PhyAig& aig, const PhyMapOptions& opts,
                                const std::vector<NodeMapState>& state, float worst_arr_ps,
                                float pass1_pi_side_pen_ps) {
  TimingBudget budget;
  budget.pi_side_limit_ps =
      std::max(2.0f, pass1_pi_side_pen_ps) + std::max(0.0f, opts.timing_relax_ps * 0.25f);
  for (const auto& po : aig.pos) {
    const auto& m = state[litNode(po.lit)].phase[litCompl(po.lit)];
    po.forEachSink([&](const auto& sink) {
      DelaySlewRF a;
      applyInputWireRC(m.arrival, m.x_um, m.y_um, sink.x_um, sink.y_um, sink.cap_ff, opts, a);
      auto limit = [&](float req, float arrival) {
        if (!po.has_req) return worst_arr_ps + opts.timing_relax_ps;
        if (!std::isfinite(req)) return kInf;
        // Spend positive slack, but never transfer one failing edge's
        // violation to a different receiver or transition.
        return std::max(req, arrival) + opts.timing_relax_ps;
      };
      budget.limits_ps.emplace_back(limit(sink.req_r_ps, a.arr_r_ps),
                                    limit(sink.req_f_ps, a.arr_f_ps));
    });
  }
  return budget;
}

struct CoverScore {
  float worst_arr_ps = -kInf;
  float slack_ps = kInf;
  float overrun_ps = 0;
  float pi_side_pen_ps = 0;
  float electrical = 0;
  double area = 0;
  double leak = 0;
  double wire = 0;
  double congestion = 0;
  bool valid = true;

  bool feasible() const { return valid && electrical == 0 && overrun_ps <= kEpsPs; }
  bool betterThan(const CoverScore& other, const PhyMapOptions& opts) const {
    if (!valid) return false;
    if (!other.valid) return true;
    if (feasible() != other.feasible()) return feasible();
    if (electrical != other.electrical) return electrical < other.electrical;
    if (!feasible() && overrun_ps != other.overrun_ps) return overrun_ps < other.overrun_ps;
    // Prefer strictly lower PI side-branch slowdown (ps) before area/wire trade-offs so
    // Pass 3 actively sheds excess PI cap on shared side-branch nets without mixing ps into um^2!
    if (std::abs(pi_side_pen_ps - other.pi_side_pen_ps) > 2.0f) {
      return pi_side_pen_ps < other.pi_side_pen_ps;
    }
    auto cost = [&](const CoverScore& s) {
      return s.area + opts.alpha_wirelength * s.wire + opts.alpha_congestion * s.congestion;
    };
    if (std::abs(cost(*this) - cost(other)) > 1e-5) return cost(*this) < cost(other);
    if (leak != other.leak) return leak < other.leak;
    return slack_ps > other.slack_ps + kEpsPs;
  }
};

// All rounds back-propagate the same PO budgets over the current topology.
void propagateRequiredTimes(const PhyAig& aig, const PhyMapLibrary& lib, const PhyMapOptions& opts,
                            std::vector<NodeMapState>& state, const TimingBudget& budget) {
  const uint32_t n_nodes = aig.numNodes();
  for (auto& st : state)
    for (auto& m : st.phase) m.req_r_ps = m.req_f_ps = kInf;
  size_t receiver = 0;
  for (const auto& po : aig.pos) {
    auto& m = state[litNode(po.lit)].phase[litCompl(po.lit)];
    po.forEachSink([&](const auto& sink) {
      const auto wrc = evalSegmentWireRc(opts, m.x_um, m.y_um, sink.x_um, sink.y_um);
      const float delay = wrc.res_kohm * (0.5f * wrc.cap_ff + sink.cap_ff);
      const auto [rise, fall] = budget.limits_ps[receiver++];
      m.req_r_ps = std::min(m.req_r_ps, rise - delay);
      m.req_f_ps = std::min(m.req_f_ps, fall - delay);
    });
  }

  // Step 3: Reverse topological backward propagation through active matches.
  for (uint32_t id = n_nodes; id-- > 1;) {
    uint8_t order[2] = {0, 1};
    if (state[id].phase[1].via_inverter && !state[id].phase[0].via_inverter) {
      order[0] = 1;
      order[1] = 0;
    }
    for (uint8_t ph : order) {
      const auto& m = state[id].phase[ph];
      if (!m.valid || m.is_pi) continue;
      if (m.req_r_ps > 0.5f * kInf && m.req_f_ps > 0.5f * kInf) continue;

      const auto& out_cell = lib.cells[m.cell_idx];
      const float out_cap = state[id].est_out_cap_ff[ph];
      float stage_req_r = m.req_r_ps;
      float stage_req_f = m.req_f_ps;
      if (m.via_buffer) {
        // Back-propagate through the output BUF/INV stage first.
        const float mid_slew_r = m.arrival.slew_r_ps;
        const float mid_slew_f = m.arrival.slew_f_ps;
        float nr = kInf, nf = kInf;
        out_cell.forEachArc(0, [&](const auto& arc) {
          if (arc.sense > 0) {
            nr = std::min(nr, stage_req_r - arc.cell_rise.eval(mid_slew_r, out_cap));
            nf = std::min(nf, stage_req_f - arc.cell_fall.eval(mid_slew_f, out_cap));
          } else {
            nf = std::min(nf, stage_req_r - arc.cell_rise.eval(mid_slew_f, out_cap));
            nr = std::min(nr, stage_req_f - arc.cell_fall.eval(mid_slew_r, out_cap));
          }
        });
        stage_req_r = nr;
        stage_req_f = nf;
      }
      const auto& cell = lib.cells[m.via_buffer ? m.inner_cell_idx : m.cell_idx];
      const float cell_out_cap = m.via_buffer ? out_cell.pinCapMaxFf(0) : out_cap;

      for (uint8_t p = 0; p < m.num_inputs; ++p) {
        const uint32_t ln = m.leaf_nodes[p];
        const uint8_t lp = m.leaf_phases[p];
        auto& lm = state[ln].phase[lp];
        if (!lm.valid) continue;

        DelaySlewRF pin_in;
        applyInputWireRC(lm.arrival, lm.x_um, lm.y_um, m.x_um, m.y_um, cell.pinCapMaxFf(p), opts,
                         pin_in);
        const float d_wire = pin_in.arr_r_ps - lm.arrival.arr_r_ps;
        cell.forEachArc(p, [&](const auto& arc) {
          if (arc.sense > 0) {
            const float dr = arc.cell_rise.eval(pin_in.slew_r_ps, cell_out_cap);
            const float df = arc.cell_fall.eval(pin_in.slew_f_ps, cell_out_cap);
            lm.req_r_ps = std::min(lm.req_r_ps, stage_req_r - dr - d_wire);
            lm.req_f_ps = std::min(lm.req_f_ps, stage_req_f - df - d_wire);
          } else if (arc.sense < 0) {
            const float dr = arc.cell_rise.eval(pin_in.slew_f_ps, cell_out_cap);
            const float df = arc.cell_fall.eval(pin_in.slew_r_ps, cell_out_cap);
            lm.req_f_ps = std::min(lm.req_f_ps, stage_req_r - dr - d_wire);
            lm.req_r_ps = std::min(lm.req_r_ps, stage_req_f - df - d_wire);
          } else {
            const float dr_r = arc.cell_rise.eval(pin_in.slew_r_ps, cell_out_cap);
            const float dr_f = arc.cell_rise.eval(pin_in.slew_f_ps, cell_out_cap);
            const float df_r = arc.cell_fall.eval(pin_in.slew_r_ps, cell_out_cap);
            const float df_f = arc.cell_fall.eval(pin_in.slew_f_ps, cell_out_cap);
            lm.req_r_ps =
                std::min({lm.req_r_ps, stage_req_r - dr_r - d_wire, stage_req_f - df_r - d_wire});
            lm.req_f_ps =
                std::min({lm.req_f_ps, stage_req_r - dr_f - d_wire, stage_req_f - df_f - d_wire});
          }
        });
      }
    }
  }
}

/// Forward-propagate exact NLDM + wire RC timing on the current active cover using exact net loads,
/// including exact total PI load delta on upstream PI drivers.
void recomputeExactCoverTiming(const PhyAig& aig, const std::vector<int32_t>& pi_idx_map,
                               const PhyMapLibrary& lib, const PhyMapOptions& opts,
                               std::vector<NodeMapState>& state,
                               std::vector<float>& out_pi_cone_cap_ff) {
  const uint32_t n_nodes = aig.numNodes();
  out_pi_cone_cap_ff.assign(aig.numPis(), 0.0f);
  for (uint32_t id = 1; id < n_nodes; ++id) {
    for (uint8_t ph = 0; ph < 2; ++ph) {
      const auto& m = state[id].phase[ph];
      if (!state[id].map_refs[ph] || !m.valid || m.is_pi) continue;
      const auto& in_cell = lib.cells[m.via_buffer ? m.inner_cell_idx : m.cell_idx];
      for (uint8_t p = 0; p < m.num_inputs; ++p) {
        const uint32_t ln = m.leaf_nodes[p];
        const uint8_t lp = m.leaf_phases[p];
        if (lp == 0 && ln < pi_idx_map.size() && pi_idx_map[ln] >= 0) {
          out_pi_cone_cap_ff[static_cast<size_t>(pi_idx_map[ln])] += in_cell.pinCapMaxFf(p);
        }
      }
    }
  }
  std::vector<DelaySlewRF> eff_pi_arr(aig.numPis());
  for (uint32_t i = 0; i < aig.numPis(); ++i) {
    const auto& pi = aig.pis[i];
    eff_pi_arr[i] = adjustPiArrivalForLoad(pi.arrival, pi.drv_res_kohm,
                                           out_pi_cone_cap_ff[i] - pi.orig_cone_cap_ff,
                                           opts.wire_slew_factor);
  }
  for (uint32_t id = 1; id < n_nodes; ++id) {
    // Evaluate non-inverter phase first, then inverter-driven phase.
    uint8_t order[2] = {0, 1};
    if (state[id].phase[0].via_inverter && !state[id].phase[1].via_inverter) {
      order[0] = 1;
      order[1] = 0;
    }
    for (uint8_t ph : order) {
      auto& m = state[id].phase[ph];
      if (!state[id].map_refs[ph] || !m.valid || m.is_pi) continue;
      const auto& out_cell = lib.cells[m.cell_idx];
      const auto& in_cell = lib.cells[m.via_buffer ? m.inner_cell_idx : m.cell_idx];
      const float out_cap = state[id].est_out_cap_ff[ph];
      DelaySlewRF pin_in[4];
      for (uint8_t p = 0; p < m.num_inputs; ++p) {
        const uint32_t ln = m.leaf_nodes[p];
        const uint8_t lp = m.leaf_phases[p];
        const auto& lm = state[ln].phase[lp];
        const DelaySlewRF& drv_arr =
            (lm.is_pi && ln < pi_idx_map.size() && pi_idx_map[ln] >= 0)
                ? eff_pi_arr[static_cast<size_t>(pi_idx_map[ln])]
                : lm.arrival;
        applyInputWireRC(drv_arr, lm.x_um, lm.y_um, m.x_um, m.y_um, in_cell.pinCapMaxFf(p), opts,
                         pin_in[p]);
      }
      if (m.via_buffer) {
        const DelaySlewRF inner_arr = in_cell.eval(pin_in, out_cell.pinCapMaxFf(0));
        m.arrival = out_cell.eval(&inner_arr, out_cap);
      } else {
        m.arrival = out_cell.eval(pin_in, out_cap);
      }
    }
  }
}

// Score the materialized cover. Rebuilding from the POs on every trial keeps
// reconvergence, both phases, and all changed fanout loads in one accounting model.
CoverScore scoreCover(const PhyAig& aig, const std::vector<int32_t>& pi_idx_map,
                      const PhyMapLibrary& lib, const PhyMapOptions& opts,
                      std::vector<NodeMapState>& state, const TimingBudget* budget) {
  updateActiveCoverRefsAndLoads(aig, lib, opts, state, false);
  std::vector<float> pi_cone_cap_ff;
  recomputeExactCoverTiming(aig, pi_idx_map, lib, opts, state, pi_cone_cap_ff);
  CoverScore score;
  float max_pi_side_pen_ps = 0.0f;
  for (uint32_t i = 0; i < aig.numPis(); ++i) {
    const auto& pi = aig.pis[i];
    const float eff_pi_cap_lim = std::max(pi.max_cap_ff, pi.ext_cap_ff + pi.orig_cone_cap_ff);
    if (pi.max_cap_ff > 0.0f && pi.ext_cap_ff + pi_cone_cap_ff[i] > eff_pi_cap_lim + 1e-3f) {
      score.electrical += (pi.ext_cap_ff + pi_cone_cap_ff[i]) / eff_pi_cap_lim - 1.0f;
    }
    if (pi.has_side_branch && pi.drv_res_kohm > 0.0f) {
      const float side_pen_ps = pi.drv_res_kohm * (pi_cone_cap_ff[i] - pi.orig_cone_cap_ff);
      if (side_pen_ps > 1.0f) {
        // Keep units strictly consistent: PI side-branch slowdown is in ps, so price it in
        // timing (`overrun_ps` / `slack_ps`), NEVER adding ps into `score.area` (um^2)!
        max_pi_side_pen_ps = std::max(max_pi_side_pen_ps, side_pen_ps);
      }
    }
  }
  for (uint32_t i = 1; i < aig.numNodes(); ++i) {
    for (unsigned p = 0; p < 2; ++p) {
      if (!state[i].map_refs[p]) continue;
      const auto& m = state[i].phase[p];
      if (!m.valid || !std::isfinite(m.arrival.arr_r_ps) || !std::isfinite(m.arrival.arr_f_ps) ||
          !std::isfinite(m.arrival.slew_r_ps) || !std::isfinite(m.arrival.slew_f_ps)) {
        score.valid = false;
        return score;
      }
      if (m.is_pi) continue;
      const auto& cell = lib.cells[m.cell_idx];
      score.area += cell.area_um2;
      score.leak += cell.leakage_w;
      score.electrical += std::max(0.f, state[i].est_out_cap_ff[p] / cell.max_cap_ff - 1.f) +
                          std::max(0.f, m.arrival.worstSlew() / cell.max_slew_ps - 1.f);
      if (m.via_buffer) {
        const auto& icell = lib.cells[m.inner_cell_idx];
        score.area += icell.area_um2;
        score.leak += icell.leakage_w;
        score.electrical += std::max(0.f, cell.pinCapMaxFf(0) / icell.max_cap_ff - 1.f);
      }
      for (unsigned k = 0; k < m.num_inputs; ++k) {
        const auto& l = state[m.leaf_nodes[k]].phase[m.leaf_phases[k]];
        score.wire += manhattanUm(l.x_um, l.y_um, m.x_um, m.y_um);
        if (opts.congestion_fn && opts.alpha_congestion > 0)
          score.congestion += opts.congestion_fn(l.x_um, l.y_um, m.x_um, m.y_um);
      }
    }
  }
  size_t receiver = 0;
  for (const auto& po : aig.pos) {
    const auto& m = state[litNode(po.lit)].phase[litCompl(po.lit)];
    po.forEachSink([&](const auto& sink) {
      DelaySlewRF a;
      auto dist = manhattanUm(m.x_um, m.y_um, sink.x_um, sink.y_um);
      score.wire += dist;
      applyInputWireRC(m.arrival, m.x_um, m.y_um, sink.x_um, sink.y_um, sink.cap_ff, opts, a);
      score.worst_arr_ps = std::max(score.worst_arr_ps, a.worstArr());
      if (po.has_req)
        score.slack_ps =
            std::min({score.slack_ps, sink.req_r_ps - a.arr_r_ps, sink.req_f_ps - a.arr_f_ps});
      if (budget) {
        const auto [rise, fall] = budget->limits_ps[receiver++];
        score.overrun_ps = std::max({score.overrun_ps, a.arr_r_ps - rise, a.arr_f_ps - fall});
      }
    });
  }
  score.pi_side_pen_ps = max_pi_side_pen_ps;
  if (max_pi_side_pen_ps > 1.0f) {
    if (budget && max_pi_side_pen_ps > budget->pi_side_limit_ps) {
      score.overrun_ps = std::max(score.overrun_ps, max_pi_side_pen_ps - budget->pi_side_limit_ps);
    }
    if (std::isfinite(score.slack_ps)) score.slack_ps -= max_pi_side_pen_ps;
    if (std::isfinite(score.worst_arr_ps)) score.worst_arr_ps += max_pi_side_pen_ps;
  }
  score.valid = std::isfinite(score.worst_arr_ps) && std::isfinite(score.slack_ps) &&
                std::isfinite(score.electrical) && std::isfinite(score.wire) &&
                std::isfinite(score.congestion);
  return score;
}

CoverScore refineCover(const PhyAig& aig, const std::vector<int32_t>& pi_idx_map,
                       const PhyCutSet& cuts, const PhyMapLibrary& lib, const PhyMapOptions& opts,
                       const TimingBudget* budget, uint32_t first_helper,
                       std::vector<NodeMapState>& state) {
  // A null budget is the initial electrical repair. Only accept strict
  // reductions in load/slew violation, breaking ties by delay before area.
  auto current = scoreCover(aig, pi_idx_map, lib, opts, state, budget);
  const auto rounds = budget ? opts.exact_refine_rounds : std::max(1u, opts.exact_refine_rounds);
  const auto& np4 = getNp4CanonTable();
  auto trial = state;
  for (uint32_t r = 0; r < rounds; ++r) {
    bool changed = false;
    for (uint32_t id = 1; id < aig.numNodes(); ++id) {
      for (unsigned ph = 0; ph < 2; ++ph) {
        const auto& m = state[id].phase[ph];
        if (!state[id].map_refs[ph] || !m.valid || m.is_pi) continue;
        auto best = current;
        NodePhaseMatch winner = m;
        auto consider = [&](const NodePhaseMatch& candidate) {
          if (candidate.cell_idx == m.cell_idx && candidate.via_buffer == m.via_buffer &&
              candidate.inner_cell_idx == m.inner_cell_idx &&
              candidate.leaf_nodes == m.leaf_nodes &&
              candidate.leaf_phases == m.leaf_phases && candidate.x_um == m.x_um &&
              candidate.y_um == m.y_um)
            return;
          // Identical incoming signals and position imply identical wire cost,
          // active cone and output load, even when the pin order changes.
          // Still allow lower-C_in / higher-drive candidates when PI side-branch
          // penalty is active so Pareto frontier alternatives can shed upstream load!
          if (!candidate.via_buffer && !m.via_buffer && current.feasible() &&
              current.pi_side_pen_ps <= 1.0f &&
              candidate.num_inputs == m.num_inputs &&
              candidate.x_um == m.x_um && candidate.y_um == m.y_um) {
            bool same_inputs = true;
            for (unsigned k = 0; k < m.num_inputs; ++k) {
              bool found = false;
              for (unsigned j = 0; j < m.num_inputs; ++j)
                found |= m.leaf_nodes[k] == candidate.leaf_nodes[j] &&
                         m.leaf_phases[k] == candidate.leaf_phases[j];
              same_inputs &= found;
            }
            const auto& cell = lib.cells[candidate.cell_idx];
            if (same_inputs && (cell.area_um2 > lib.cells[m.cell_idx].area_um2 + 1e-5f ||
                                cell.max_cap_ff < state[id].est_out_cap_ff[ph]))
              return;
          }
          trial = state;
          trial[id].phase[ph] = candidate;
          auto score = scoreCover(aig, pi_idx_map, lib, opts, trial, budget);
          if (!budget && (!score.valid || score.electrical >= current.electrical)) return;
          const bool timing_tie = !budget && score.electrical == best.electrical &&
                                  score.worst_arr_ps != best.worst_arr_ps;
          if (timing_tie ? score.worst_arr_ps < best.worst_arr_ps : score.betterThan(best, opts)) {
            winner = candidate;
            best = score;
          }
        };
        // Evaluate all retained nondominated Pareto frontier states first!
        for (const auto& pc : state[id].pareto[ph]) {
          if (!pc.valid || pc.is_pi) continue;
          if (pc.via_inverter && (id >= first_helper || !state[id].phase[ph ^ 1u].valid ||
                                  state[id].phase[ph ^ 1u].via_inverter)) {
            continue;
          }
          bool leaves_valid = true;
          for (uint8_t j = 0; j < pc.num_inputs; ++j) {
            if (!state[pc.leaf_nodes[j]].phase[pc.leaf_phases[j]].valid) {
              leaves_valid = false;
              break;
            }
          }
          if (leaves_valid) consider(pc);
        }
        // Direct cuts always point to earlier nodes. An inverter may use the
        // opposite phase at this node only when that phase is direct.
        const auto& opposite = state[id].phase[ph ^ 1u];
        if (id < first_helper && opposite.valid && !opposite.via_inverter) {
          NodePhaseMatch candidate;
          candidate.valid = true;
          candidate.via_inverter = true;
          candidate.num_inputs = 1;
          candidate.leaf_nodes[0] = id;
          candidate.leaf_phases[0] = ph ^ 1u;
          candidate.x_um = opposite.x_um;
          candidate.y_um = opposite.y_um;
          for (auto inv : lib.inv_cells) {
            candidate.cell_idx = inv;
            consider(candidate);
          }
        }
        if (!aig.nodes[id].is_pi) {
          for (uint32_t ci = 0; ci < cuts.node_cuts[id].size(); ++ci) {
            const auto& cut = cuts.node_cuts[id][ci];
            if (cut.is_trivial || !cut.size) continue;
            const auto& ce = np4[ph ? static_cast<uint16_t>(~cut.truth_table) : cut.truth_table];
            const auto* group = lib.findGroup(cut.size, ce.canon_tt);
            if (!group) continue;
            for (auto cid : *group) {
              const auto& cell = lib.cells[cid];
              auto base = computeBaseBinding(cut, ce, cell);
              for (const auto& sp : cell.sym_perms) {
                const auto bind = applySymPerm(base, sp, cut.size);
                bool valid = true;
                for (uint8_t j = 0; j < cut.size; ++j)
                  if (!state[bind.leaf_nodes[j]].phase[bind.leaf_phases[j]].valid) valid = false;
                if (!valid) continue;
                auto candidate = m;
                candidate.via_inverter = false;
                candidate.via_buffer = false;
                candidate.inner_cell_idx = 0;
                candidate.cut_idx = ci;
                candidate.cell_idx = cid;
                candidate.num_inputs = cut.size;
                candidate.leaf_nodes = bind.leaf_nodes;
                candidate.leaf_phases = bind.leaf_phases;
                candidate.x_um = cut.x_um;
                candidate.y_um = cut.y_um;
                consider(candidate);
              }
            }
          }
        }
        if (best.betterThan(current, opts)) {
          state[id].phase[ph] = winner;
          current = scoreCover(aig, pi_idx_map, lib, opts, state, budget);
          if (!budget && current.feasible()) return current;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  return current;
}

}  // namespace

PhyMapResult mapPhyAig(const PhyAig& src_aig, const PhyMapLibrary& lib, const PhyMapOptions& opts) {
  PhyMapResult res;
  if (!lib.valid()) {
    res.error = "PhyMapLibrary is empty or missing inverters";
    return res;
  }
  if (src_aig.numPos() == 0) {
    res.error = "PhyAig has no POs";
    return res;
  }

  const auto finiteNonnegative = [](float x) { return std::isfinite(x) && x >= 0; };
  if (!finiteNonnegative(opts.alpha_wirelength) || !finiteNonnegative(opts.alpha_congestion) ||
      !finiteNonnegative(opts.wire_cap_ff_per_um) ||
      !finiteNonnegative(opts.wire_res_kohm_per_um) || !finiteNonnegative(opts.wire_slew_factor) ||
      !finiteNonnegative(opts.timing_relax_ps) ||
      !finiteNonnegative(opts.cut_opts.root_coord_weight) || opts.cut_opts.max_k < 1 ||
      opts.cut_opts.max_k > 4 || src_aig.nodes.empty() ||
      src_aig.core_xmin_um > src_aig.core_xmax_um || src_aig.core_ymin_um > src_aig.core_ymax_um) {
    res.error = "invalid mapping options or geometry";
    return res;
  }
  std::vector<bool> registered(src_aig.numNodes());
  for (const auto& pi : src_aig.pis) {
    if (!pi.node_id || pi.node_id >= src_aig.numNodes() || registered[pi.node_id] ||
        !src_aig.nodes[pi.node_id].is_pi || !std::isfinite(pi.arrival.arr_r_ps) ||
        !std::isfinite(pi.arrival.arr_f_ps) || !finiteNonnegative(pi.arrival.slew_r_ps) ||
        !finiteNonnegative(pi.arrival.slew_f_ps)) {
      res.error = "invalid AIG PI";
      return res;
    }
    registered[pi.node_id] = true;
    res.pi_nets.push_back(pi.net_id);
  }
  for (uint32_t id = 1; id < src_aig.numNodes(); ++id) {
    const auto& n = src_aig.nodes[id];
    if (!std::isfinite(n.x_um) || !std::isfinite(n.y_um) || n.is_pi != registered[id] ||
        (!n.is_pi && (!litNode(n.fanin0) || !litNode(n.fanin1) || litNode(n.fanin0) >= id ||
                      litNode(n.fanin1) >= id))) {
      res.error = "malformed or cyclic AIG";
      return res;
    }
  }
  for (const auto& po : src_aig.pos) {
    if (litNode(po.lit) >= src_aig.numNodes()) {
      res.error = "invalid AIG PO";
      return res;
    }
    bool ok = true;
    po.forEachSink([&](const auto& sink) {
      for (float t : {sink.req_r_ps, sink.req_f_ps})
        if (!std::isfinite(t) && t != std::numeric_limits<float>::infinity()) ok = false;
      if (!std::isfinite(sink.x_um) || !std::isfinite(sink.y_um) || !finiteNonnegative(sink.cap_ff))
        ok = false;
    });
    if (!ok) {
      res.error = "invalid PO sink";
      return res;
    }
    res.po_nets.push_back(po.net_id);
  }
  // Optional physical-arrival-aware associative AND-tree balancing & late-input Shannon cofactoring.
  PhyAig aig = src_aig;
  aig.recomputeFanouts();
  if (opts.enable_arrival_balance || opts.enable_late_cofactor) {
    const float typical_wire_delay =
        opts.wire_res_kohm_per_um * (lib.typical_pin_cap_ff + 0.5f * opts.wire_cap_ff_per_um * 8.f);
    const float and_delay_ps = lib.typical_inv_delay_ps * 1.2f;
    if (opts.enable_arrival_balance) {
      aig = balancePhyAigByArrival(aig, and_delay_ps, typical_wire_delay);
    }
    if (opts.enable_late_cofactor) {
      aig = restructurePhyAigLateCofactor(aig, and_delay_ps, typical_wire_delay);
    }
  }

  auto cuts = enumeratePhyCuts(aig, opts.cut_opts);
  const uint32_t first_helper = aig.numNodes();
  // Reserve a distinct physical driver for each PO before computing any
  // budgets or loads. Helper nodes have a fixed unary cut and no other cuts.
  std::unordered_set<AigLit> seen;
  for (auto& po : aig.pos) {
    if (litIsConst(po.lit)) {
      res.error = "constant PO requires a technology tie cell";
      return res;
    }
    if (!seen.insert(po.lit).second || (aig.nodes[litNode(po.lit)].is_pi && !litCompl(po.lit))) {
      const unsigned count = lib.buf_cells.empty() ? 2 : 1;
      for (unsigned j = 0; j < count; ++j) {
        const auto src = litNode(po.lit);
        const auto& n = aig.nodes[src];
        auto [x, y] = aig.clampToCore(n.x_um, n.y_um);
        PhyCut cut;
        cut.leaves[0] = src;
        cut.size = 1;
        cut.x_um = x;
        cut.y_um = y;
        cut.truth_table = (litCompl(po.lit) != (count == 2)) ? 0x5555u : 0xAAAAu;
        cuts.node_cuts.push_back({cut});
        AigNode helper;
        helper.x_um = x;
        helper.y_um = y;
        helper.fanout_count = 1;
        helper.fanin0 = po.lit;
        const auto id = aig.numNodes();
        aig.nodes.push_back(helper);
        po.lit = makeLit(id);
      }
    }
  }
  const uint32_t n_nodes = aig.numNodes();
  res.num_pis = aig.numPis();
  const auto pi_idx_map = buildPiIndexMap(aig);

  std::vector<NodeMapState> state(n_nodes);

  // Initialize estimated loads and fanouts from AIG geometry + PO external loads.
  float avg_edge_um = 8.0f;
  {
    double dist_sum = 0.0;
    uint32_t dist_cnt = 0u;
    for (uint32_t id = 1; id < n_nodes; ++id) {
      const auto& n = aig.nodes[id];
      if (n.is_pi) continue;
      for (AigLit fl : {n.fanin0, n.fanin1}) {
        const uint32_t fn = litNode(fl);
        if (fn > 0 && fn < n_nodes) {
          dist_sum += manhattanUm(aig.nodes[fn].x_um, aig.nodes[fn].y_um, n.x_um, n.y_um);
          ++dist_cnt;
        }
      }
    }
    if (dist_cnt > 0u) {
      avg_edge_um = std::clamp(static_cast<float>(dist_sum / dist_cnt), 2.0f, 30.0f);
    }
  }
  std::vector<std::array<float, 2>> po_cap_by_node(n_nodes, {0.0f, 0.0f});
  float max_po_load_ff = 35.0f;
  for (const auto& po : aig.pos) {
    if (!litIsConst(po.lit)) {
      const uint32_t nid = litNode(po.lit);
      float po_pin_c = 0.0f;
      float xmin = aig.nodes[nid].x_um, xmax = aig.nodes[nid].x_um;
      float ymin = aig.nodes[nid].y_um, ymax = aig.nodes[nid].y_um;
      po.forEachSink([&](const auto& s) {
        po_pin_c += s.cap_ff;
        xmin = std::min(xmin, s.x_um);
        xmax = std::max(xmax, s.x_um);
        ymin = std::min(ymin, s.y_um);
        ymax = std::max(ymax, s.y_um);
      });
      const float sink_wire_c = evalSegmentWireRc(opts, xmin, ymin, xmax, ymax).cap_ff;
      const float po_tot_c = po_pin_c + std::max(po.live_wire_cap_ff, sink_wire_c);
      po_cap_by_node[nid][litCompl(po.lit) ? 1u : 0u] += po_tot_c;
      max_po_load_ff = std::max(max_po_load_ff, po_tot_c);
    }
  }
  for (uint32_t id = 1; id < n_nodes; ++id) {
    const uint32_t fo = std::max<uint32_t>(1u, aig.nodes[id].fanout_count);
    state[id].est_refs = static_cast<float>(fo);
    const float base_c =
        static_cast<float>(fo) * (lib.typical_pin_cap_ff + opts.wire_cap_ff_per_um * avg_edge_um);
    state[id].est_out_cap_ff[0] = base_c + po_cap_by_node[id][0];
    state[id].est_out_cap_ff[1] = base_c + po_cap_by_node[id][1];
    state[id].hi_probe_cap_ff = std::max({35.0f, max_po_load_ff,
                                          4.0f * state[id].est_out_cap_ff[0],
                                          4.0f * state[id].est_out_cap_ff[1]});
  }

  // Initialize PI matches: phase 0 = raw PI, phase 1 = inverter from PI.
  for (const auto& pi : aig.pis) {
    auto& m0 = state[pi.node_id].phase[0];
    m0.valid = true;
    m0.is_pi = true;
    m0.via_inverter = false;
    m0.x_um = pi.x_um;
    m0.y_um = pi.y_um;
    m0.arrival = pi.arrival;
    m0.area_flow = 0.0f;
    m0.wl_flow = 0.0f;
    m0.cong_flow = 0.0f;

    NodePhaseMatch inv_m;
    if (tryInverterOption(pi.node_id, 1, /*timing_only=*/true, aig, pi_idx_map, lib, state, opts,
                          inv_m)) {
      state[pi.node_id].phase[1] = inv_m;
    }
  }

  // ==================== PASS 1: Timing Pass (NLDM + Wire RC) ====================
  for (uint32_t id = 1; id < n_nodes; ++id) {
    if (aig.nodes[id].is_pi) continue;
    matchNodePhase(id, 0, /*timing_only=*/true, aig, pi_idx_map, cuts, lib, state, opts);
    matchNodePhase(id, 1, /*timing_only=*/true, aig, pi_idx_map, cuts, lib, state, opts);

    // Check opposite-phase + inverter option AND Liberty-crossover buffered/inverted output stage
    // on PO nodes (automatically beats single-stage complex gates past their Liberty crossover!).
    if (id >= first_helper) continue;
    for (uint8_t ph = 0; ph < 2; ++ph) {
      NodePhaseMatch inv_cand;
      if (tryInverterOption(id, ph, /*timing_only=*/true, aig, pi_idx_map, lib, state, opts,
                            inv_cand)) {
        const auto& direct = state[id].phase[ph];
        if (!direct.valid ||
            (inv_cand.electrical_ok != direct.electrical_ok
                 ? inv_cand.electrical_ok
                 : inv_cand.arrival.worstArr() < direct.arrival.worstArr() - 1e-4f)) {
          state[id].phase[ph] = inv_cand;
        }
      }
      if (po_cap_by_node[id][ph] > 0.0f) {
        NodePhaseMatch buf_cand;
        if (tryBufferedOutputOption(id, ph, /*timing_only=*/true, aig, pi_idx_map, lib, state, opts,
                                    buf_cand)) {
          const auto& cur = state[id].phase[ph];
          if (!cur.valid ||
              (buf_cand.electrical_ok != cur.electrical_ok
                   ? buf_cand.electrical_ok
                   : buf_cand.arrival.worstArr() < cur.arrival.worstArr() - 1e-4f)) {
            state[id].phase[ph] = buf_cand;
          }
        }
      }
    }
  }

  auto first = scoreCover(aig, pi_idx_map, lib, opts, state, nullptr);
  if (!first.valid) {
    res.error = "incomplete Pass 1 cover";
    return res;
  }
  // A fast, overloaded match picked under estimated fanout is not a legal
  // timing reference. Re-evaluate alternatives at materialized loads first.
  if (first.electrical > 0) {
    first = refineCover(aig, pi_idx_map, cuts, lib, opts, nullptr, first_helper, state);
    if (!first.feasible()) {
      res.error = "no electrically feasible Pass 1 cover";
      return res;
    }
  }
  // Physical Pareto Frontier Pass-1 Exact-Cover Selection!
  // Greedy nominal-load Pass 1 can pick a high-C_in or weak-slew gate that looks fast locally
  // yet loses under actual materialized cover loads + upstream PI side-branch loading.
  // Test every active node's nondominated Pareto frontier alternatives under exact `scoreCover`.
  {
    auto trial = state;
    for (uint32_t pr = 0; pr < 2u; ++pr) {
      bool improved = false;
      for (uint32_t id = 1; id < n_nodes; ++id) {
        for (unsigned ph = 0; ph < 2; ++ph) {
          if (!state[id].map_refs[ph] || state[id].phase[ph].is_pi) continue;
          if (state[id].pareto[ph].size() <= 1u) continue;
          const auto cur_m = state[id].phase[ph];
          NodePhaseMatch best_m = cur_m;
          CoverScore best_s = first;
          for (const auto& pc : state[id].pareto[ph]) {
            if (!pc.valid || pc.is_pi) continue;
            if (pc.cell_idx == cur_m.cell_idx && pc.via_inverter == cur_m.via_inverter &&
                pc.leaf_nodes == cur_m.leaf_nodes && pc.leaf_phases == cur_m.leaf_phases) {
              continue;
            }
            if (pc.via_inverter && (id >= first_helper || !state[id].phase[ph ^ 1u].valid ||
                                    state[id].phase[ph ^ 1u].via_inverter)) {
              continue;
            }
            bool leaves_ok = true;
            for (uint8_t j = 0; j < pc.num_inputs; ++j) {
              if (!state[pc.leaf_nodes[j]].phase[pc.leaf_phases[j]].valid) {
                leaves_ok = false;
                break;
              }
            }
            if (!leaves_ok) continue;
            trial = state;
            trial[id].phase[ph] = pc;
            const auto sc = scoreCover(aig, pi_idx_map, lib, opts, trial, nullptr);
            if (!sc.valid || sc.electrical > best_s.electrical + 1e-6f) continue;
            const bool strictly_faster =
                (sc.electrical < best_s.electrical - 1e-6f) ||
                (sc.worst_arr_ps < best_s.worst_arr_ps - 0.15f) ||
                (std::abs(sc.worst_arr_ps - best_s.worst_arr_ps) <= 0.15f &&
                 sc.pi_side_pen_ps < best_s.pi_side_pen_ps - 0.5f);
            if (strictly_faster) {
              best_s = sc;
              best_m = pc;
            }
          }
          if (best_s.worst_arr_ps < first.worst_arr_ps - 0.15f ||
              best_s.electrical < first.electrical - 1e-6f ||
              best_s.pi_side_pen_ps < first.pi_side_pen_ps - 0.5f) {
            state[id].phase[ph] = best_m;
            first = scoreCover(aig, pi_idx_map, lib, opts, state, nullptr);
            improved = true;
          }
        }
      }
      // 1-hop parent+child joint Pareto move so coupled swaps (e.g. weak complex
      // root + strong child -> strong simple root + compact child) escape 1-opt saddles!
      for (uint32_t id = 1; id < n_nodes; ++id) {
        for (unsigned ph = 0; ph < 2; ++ph) {
          if (!state[id].map_refs[ph] || state[id].phase[ph].is_pi) continue;
          if (state[id].pareto[ph].size() <= 1u) continue;
          const auto cur_p = state[id].phase[ph];
          for (uint8_t k = 0; k < cur_p.num_inputs; ++k) {
            const uint32_t ln = cur_p.leaf_nodes[k];
            const uint8_t lp = cur_p.leaf_phases[k];
            if (ln == id || state[ln].phase[lp].is_pi || state[ln].pareto[lp].size() <= 1u) {
              continue;
            }
            const size_t np_try = std::min<size_t>(3u, state[id].pareto[ph].size());
            const size_t nc_try = std::min<size_t>(3u, state[ln].pareto[lp].size());
            NodePhaseMatch best_pm = state[id].phase[ph];
            NodePhaseMatch best_cm = state[ln].phase[lp];
            CoverScore best_joint = first;
            bool found_joint = false;
            for (size_t pi = 0; pi < np_try; ++pi) {
              const auto& pc = state[id].pareto[ph][pi];
              if (!pc.valid || pc.is_pi) continue;
              if (pc.via_inverter && (id >= first_helper || !state[id].phase[ph ^ 1u].valid ||
                                      state[id].phase[ph ^ 1u].via_inverter)) {
                continue;
              }
              bool p_leaves_ok = true;
              for (uint8_t j = 0; j < pc.num_inputs; ++j) {
                if (!state[pc.leaf_nodes[j]].phase[pc.leaf_phases[j]].valid) {
                  p_leaves_ok = false;
                  break;
                }
              }
              if (!p_leaves_ok) continue;
              for (size_t ci = 0; ci < nc_try; ++ci) {
                const auto& cc = state[ln].pareto[lp][ci];
                if (!cc.valid || cc.is_pi) continue;
                if (cc.via_inverter && (ln >= first_helper || !state[ln].phase[lp ^ 1u].valid ||
                                        state[ln].phase[lp ^ 1u].via_inverter)) {
                  continue;
                }
                bool c_leaves_ok = true;
                for (uint8_t j = 0; j < cc.num_inputs; ++j) {
                  if (!state[cc.leaf_nodes[j]].phase[cc.leaf_phases[j]].valid) {
                    c_leaves_ok = false;
                    break;
                  }
                }
                if (!c_leaves_ok) continue;
                trial = state;
                trial[id].phase[ph] = pc;
                trial[ln].phase[lp] = cc;
                const auto sc = scoreCover(aig, pi_idx_map, lib, opts, trial, nullptr);
                if (!sc.valid || sc.electrical > best_joint.electrical + 1e-6f) continue;
                if (sc.electrical < best_joint.electrical - 1e-6f ||
                    sc.worst_arr_ps < best_joint.worst_arr_ps - 0.25f) {
                  best_joint = sc;
                  best_pm = pc;
                  best_cm = cc;
                  found_joint = true;
                }
              }
            }
            if (found_joint) {
              state[id].phase[ph] = best_pm;
              state[ln].phase[lp] = best_cm;
              first = scoreCover(aig, pi_idx_map, lib, opts, state, nullptr);
              improved = true;
            }
          }
        }
      }
      if (!improved) break;
    }
  }
  updateActiveCoverRefsAndLoads(aig, lib, opts, state, true);
  res.pass1_worst_arr_ps = first.worst_arr_ps;
  res.pass1_wns_ps = first.slack_ps == kInf ? 0 : first.slack_ps;
  const auto budget = freezeTimingBudget(aig, opts, state, first.worst_arr_ps, first.pi_side_pen_ps);
  propagateRequiredTimes(aig, lib, opts, state, budget);
  auto pass1 = state;

  // ==================== PASS 2: Slack-Constrained Area + Wirelength (+ Congestion)
  // ==================== Update PI negative-phase inverter under required time.
  for (const auto& pi : aig.pis) {
    NodePhaseMatch inv_m;
    if (tryInverterOption(pi.node_id, 1, /*timing_only=*/false, aig, pi_idx_map, lib, state, opts,
                          inv_m)) {
      inv_m.req_r_ps = state[pi.node_id].phase[1].req_r_ps;
      inv_m.req_f_ps = state[pi.node_id].phase[1].req_f_ps;
      state[pi.node_id].phase[1] = inv_m;
    }
  }

  for (uint32_t id = 1; id < n_nodes; ++id) {
    if (aig.nodes[id].is_pi) continue;
    matchNodePhase(id, 0, /*timing_only=*/false, aig, pi_idx_map, cuts, lib, state, opts);
    matchNodePhase(id, 1, /*timing_only=*/false, aig, pi_idx_map, cuts, lib, state, opts);

    if (id >= first_helper) continue;
    for (uint8_t ph = 0; ph < 2; ++ph) {
      // If kept from Pass 1 as via_inverter, refresh its timing from updated opposite phase first.
      if (state[id].phase[ph].via_inverter) {
        NodePhaseMatch refreshed;
        if (tryInverterOption(id, ph, /*timing_only=*/true, aig, pi_idx_map, lib, state, opts,
                              refreshed)) {
          refreshed.req_r_ps = state[id].phase[ph].req_r_ps;
          refreshed.req_f_ps = state[id].phase[ph].req_f_ps;
          state[id].phase[ph] = refreshed;
        }
      }
      NodePhaseMatch inv_cand;
      if (tryInverterOption(id, ph, /*timing_only=*/false, aig, pi_idx_map, lib, state, opts,
                            inv_cand)) {
        const auto& cur = state[id].phase[ph];
        const float cur_cost = cur.area_flow + opts.alpha_wirelength * cur.wl_flow +
                               opts.alpha_congestion * cur.cong_flow;
        const float inv_cost = inv_cand.area_flow + opts.alpha_wirelength * inv_cand.wl_flow +
                               opts.alpha_congestion * inv_cand.cong_flow;
        if (!cur.valid || cur.via_inverter || inv_cost < cur_cost - 1e-5f) {
          inv_cand.req_r_ps = cur.req_r_ps;
          inv_cand.req_f_ps = cur.req_f_ps;
          state[id].phase[ph] = inv_cand;
        }
      }
    }
  }

  // ==================== PASS 3: Exact Cover Load-Coupled Refinement ====================
  auto second = scoreCover(aig, pi_idx_map, lib, opts, state, &budget);
  if (!second.betterThan(first, opts)) state = std::move(pass1);
  auto final = refineCover(aig, pi_idx_map, cuts, lib, opts, &budget, first_helper, state);
  if (!final.feasible()) {
    res.error = "no electrically and timing feasible cover";
    return res;
  }
  res.final_worst_arr_ps = final.worst_arr_ps;
  res.final_wns_ps = final.slack_ps == kInf ? 0 : final.slack_ps;
  propagateRequiredTimes(aig, lib, opts, state, budget);

  // ==================== Materialize Active Cover into Topological Gate List ====================
  std::unordered_map<uint32_t, uint32_t> pi_node_to_sig;
  for (uint32_t i = 0; i < aig.numPis(); ++i) {
    pi_node_to_sig[aig.pis[i].node_id] = i;
  }

  std::vector<std::array<int32_t, 2>> node_phase_to_sig(n_nodes, {-1, -1});
  for (const auto& pi : aig.pis) {
    node_phase_to_sig[pi.node_id][0] = static_cast<int32_t>(pi_node_to_sig[pi.node_id]);
  }

  auto emitNodePhase = [&](auto&& self, uint32_t nid, uint8_t ph) -> int32_t {
    if (node_phase_to_sig[nid][ph] == -2) return -1;
    if (node_phase_to_sig[nid][ph] >= 0) return node_phase_to_sig[nid][ph];
    const auto& m = state[nid].phase[ph];
    if (!m.valid) return -1;
    if (m.is_pi) {
      node_phase_to_sig[nid][0] = static_cast<int32_t>(pi_node_to_sig[nid]);
      return node_phase_to_sig[nid][0];
    }

    node_phase_to_sig[nid][ph] = -2;
    std::array<uint32_t, 4> in_sigs{0, 0, 0, 0};
    for (uint8_t p = 0; p < m.num_inputs; ++p) {
      const int32_t s = self(self, m.leaf_nodes[p], m.leaf_phases[p]);
      if (s < 0) return -1;
      in_sigs[p] = static_cast<uint32_t>(s);
    }

    if (m.via_buffer) {
      // Emit 2-stage compound `{inner_cell_idx(in_sigs) -> cell_idx(BUF/INV)}` cleanly.
      MappedGateInfo g_in;
      g_in.gate_id = static_cast<uint32_t>(res.gates.size());
      g_in.cell_idx = m.inner_cell_idx;
      g_in.aig_node = nid;
      g_in.aig_phase = ph;
      g_in.x_um = m.x_um;
      g_in.y_um = m.y_um;
      g_in.exact_cap_ff = lib.cells[m.cell_idx].pinCapMaxFf(0);
      g_in.arrival = m.arrival;
      g_in.req_r_ps = m.req_r_ps;
      g_in.req_f_ps = m.req_f_ps;
      g_in.num_inputs = m.num_inputs;
      g_in.input_signals = in_sigs;
      const uint32_t inner_sig = res.num_pis + g_in.gate_id;
      res.gates.push_back(g_in);

      MappedGateInfo g_buf;
      g_buf.gate_id = static_cast<uint32_t>(res.gates.size());
      g_buf.cell_idx = m.cell_idx;
      g_buf.aig_node = nid;
      g_buf.aig_phase = ph;
      g_buf.x_um = m.x_um;
      g_buf.y_um = m.y_um;
      g_buf.exact_cap_ff = state[nid].est_out_cap_ff[ph];
      g_buf.arrival = m.arrival;
      g_buf.req_r_ps = m.req_r_ps;
      g_buf.req_f_ps = m.req_f_ps;
      g_buf.num_inputs = 1;
      g_buf.input_signals = {inner_sig, 0, 0, 0};
      const uint32_t sig = res.num_pis + g_buf.gate_id;
      res.gates.push_back(g_buf);
      node_phase_to_sig[nid][ph] = static_cast<int32_t>(sig);
      return static_cast<int32_t>(sig);
    }

    MappedGateInfo g;
    g.gate_id = static_cast<uint32_t>(res.gates.size());
    g.cell_idx = m.cell_idx;
    g.aig_node = nid;
    g.aig_phase = ph;
    g.x_um = m.x_um;
    g.y_um = m.y_um;
    g.exact_cap_ff = state[nid].est_out_cap_ff[ph];
    g.arrival = m.arrival;
    g.req_r_ps = m.req_r_ps;
    g.req_f_ps = m.req_f_ps;
    g.num_inputs = m.num_inputs;
    g.input_signals = in_sigs;

    const uint32_t sig = res.num_pis + g.gate_id;
    res.gates.push_back(g);
    node_phase_to_sig[nid][ph] = static_cast<int32_t>(sig);
    return static_cast<int32_t>(sig);
  };

  res.po_driver_signals.resize(aig.numPos(), 0);
  for (uint32_t j = 0; j < aig.numPos(); ++j) {
    const auto& po = aig.pos[j];
    const int32_t sig = emitNodePhase(emitNodePhase, litNode(po.lit), litCompl(po.lit));
    if (sig < 0) {
      res.error = "failed to emit active cover for PO " + std::to_string(j);
      return res;
    }
    res.po_driver_signals[j] = static_cast<uint32_t>(sig);
  }

  // Compute summary area, max slew, and estimated HPWL.
  res.mapped_gate_count = static_cast<uint32_t>(res.gates.size());
  res.mapped_area_um2 = 0.0;
  res.final_max_slew_ps = 0.0f;

  // Build per-signal driver coordinate & sink bounding box for HPWL telemetry.
  const uint32_t total_sigs = res.num_pis + res.mapped_gate_count;
  std::vector<float> sig_x(total_sigs, 0.0f), sig_y(total_sigs, 0.0f);
  std::vector<float> bxmin(total_sigs, kInf), bymin(total_sigs, kInf);
  std::vector<float> bxmax(total_sigs, -kInf), bymax(total_sigs, -kInf);
  std::vector<uint8_t> has_sink(total_sigs, 0);

  for (uint32_t i = 0; i < res.num_pis; ++i) {
    sig_x[i] = aig.pis[i].x_um;
    sig_y[i] = aig.pis[i].y_um;
    bxmin[i] = bxmax[i] = sig_x[i];
    bymin[i] = bymax[i] = sig_y[i];
  }
  for (const auto& g : res.gates) {
    const uint32_t s = res.num_pis + g.gate_id;
    sig_x[s] = g.x_um;
    sig_y[s] = g.y_um;
    bxmin[s] = bxmax[s] = g.x_um;
    bymin[s] = bymax[s] = g.y_um;
    res.mapped_area_um2 += lib.cells[g.cell_idx].area_um2;
    res.final_max_slew_ps = std::max(res.final_max_slew_ps, g.arrival.worstSlew());
    for (uint8_t p = 0; p < g.num_inputs; ++p) {
      const uint32_t in_s = g.input_signals[p];
      bxmin[in_s] = std::min(bxmin[in_s], g.x_um);
      bxmax[in_s] = std::max(bxmax[in_s], g.x_um);
      bymin[in_s] = std::min(bymin[in_s], g.y_um);
      bymax[in_s] = std::max(bymax[in_s], g.y_um);
      has_sink[in_s] = 1;
    }
  }
  for (uint32_t j = 0; j < aig.numPos(); ++j) {
    const uint32_t s = res.po_driver_signals[j];
    aig.pos[j].forEachSink([&](const auto& sink) {
      bxmin[s] = std::min(bxmin[s], sink.x_um);
      bxmax[s] = std::max(bxmax[s], sink.x_um);
      bymin[s] = std::min(bymin[s], sink.y_um);
      bymax[s] = std::max(bymax[s], sink.y_um);
      has_sink[s] = 1;
    });
  }
  res.est_hpwl_um = 0.0;
  for (uint32_t s = 0; s < total_sigs; ++s) {
    if (has_sink[s]) {
      res.est_hpwl_um += static_cast<double>((bxmax[s] - bxmin[s]) + (bymax[s] - bymin[s]));
    }
  }

  res.success = true;
  return res;
}

bool buildIecoMappedCone(const ieco::DesignView& design, const abc_bridge::ExtractedCone& cone,
                         const PhyMapLibrary& lib, const PhyMapResult& map_res,
                         const std::string& name_prefix, ieco::MappedCone& out_mc,
                         std::string* err_out) {
  if (!map_res.success) {
    if (err_out) *err_out = "PhyMapResult not successful: " + map_res.error;
    return false;
  }
  if (cone.pi_nets != map_res.pi_nets || cone.po_nets != map_res.po_nets ||
      cone.pi_nets.size() != map_res.num_pis ||
      cone.po_nets.size() != map_res.po_driver_signals.size()) {
    if (err_out) *err_out = "PI/PO identity or order mismatch";
    return false;
  }
  const double dbu = std::max(1, design.dbuPerMicron());
  const auto core = design.coreBox();
  ieco::MappedCone mc;
  mc.name_prefix = name_prefix;
  mc.input_nets = cone.pi_nets;
  mc.output_nets = cone.po_nets;
  mc.nodes.reserve(map_res.gates.size());
  auto reject = [&](const char* error) {
    if (err_out) *err_out = error;
    return false;
  };
  for (const auto& gate : map_res.gates) {
    if (gate.cell_idx >= lib.cells.size() || gate.gate_id != mc.nodes.size() ||
        !std::isfinite(gate.x_um) || !std::isfinite(gate.y_um))
      return reject("invalid mapped gate");
    const auto& cell = lib.cells[gate.cell_idx];
    if (gate.num_inputs != cell.num_inputs || gate.num_inputs > 4 ||
        cell.master_id >= design.numMasters() || design.masterName(cell.master_id) != cell.name)
      return reject("mapped gate master mismatch");
    const auto size = design.masterSize(cell.master_id);
    if (!core.valid() || size.w > core.width() || size.h > core.height())
      return reject("gate outside core");
    auto& n = mc.nodes.emplace_back();
    n.master = cell.master_id;
    n.name_hint = name_prefix + "_g";
    n.output_port_name = cell.out_term;
    n.location = {static_cast<int32_t>(
                      std::llround(std::clamp<double>(gate.x_um * dbu, core.xl, core.xh - size.w))),
                  static_cast<int32_t>(std::llround(
                      std::clamp<double>(gate.y_um * dbu, core.yl, core.yh - size.h)))};
    for (uint8_t p = 0; p < gate.num_inputs; ++p) {
      if (gate.input_signals[p] >= map_res.num_pis + gate.gate_id)
        return reject("non-topological mapped signal");
      n.input_connections.emplace_back(cell.in_terms[p], gate.input_signals[p]);
    }
  }
  std::unordered_set<uint32_t> used;
  for (auto sig : map_res.po_driver_signals) {
    if (sig < map_res.num_pis || sig - map_res.num_pis >= mc.nodes.size() ||
        !used.insert(sig).second)
      return reject("PO driver was not materialized");
    mc.output_driver_signals.push_back(sig);
  }
  out_mc = std::move(mc);
  return true;
}

}  // namespace ecc_placeopt::phymap
