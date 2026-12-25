// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/opt/phymap/phymap_library.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace ecc_placeopt::phymap {

namespace {

bool isSupplyTerm(std::string_view t) {
  std::string up(t);
  for (char& ch : up) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  return up == "VDD" || up == "VSS" || up == "VPWR" || up == "VGND" || up == "VNB" || up == "VPB" ||
         up == "VDDG" || up == "VSSG" || up == "VNW" || up == "VPW" || up == "VDDC" ||
         up == "VSSC" || up == "PWR" || up == "GND";
}

bool isDelayCellName(std::string_view name) {
  std::string up(name);
  for (char& ch : up) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  return up.rfind("DLY", 0) == 0 || up.rfind("DELAY", 0) == 0 || up.rfind("DEL_", 0) == 0 ||
         up.find("_DLY") != std::string::npos || up.find("DLY_") != std::string::npos;
}

bool isPositiveUnateRpn(const std::vector<ieco::LogicTermToken>& rpn) {
  bool has_port = false;
  for (const auto& tok : rpn) {
    if (tok.op == ieco::LogicTermToken::Op::kNot || tok.op == ieco::LogicTermToken::Op::kXor) {
      return false;
    }
    if (tok.op == ieco::LogicTermToken::Op::kPort) has_port = true;
  }
  return has_port;
}

bool validLut(const NldmLut2D& lut) {
  auto ordered = [](const auto& axis) {
    return std::all_of(axis.begin(), axis.end(),
                       [](float v) { return std::isfinite(v) && v >= 0; }) &&
           std::adjacent_find(axis.begin(), axis.end(), std::greater_equal<float>()) == axis.end();
  };
  return !lut.empty() && ordered(lut.slew_axis_ps) && ordered(lut.cap_axis_ff) &&
         lut.values_ps.size() == lut.slew_axis_ps.size() * lut.cap_axis_ff.size() &&
         std::all_of(lut.values_ps.begin(), lut.values_ps.end(),
                     [](float v) { return std::isfinite(v); });
}

bool copyNldmSurface(const ieco::NldmSurface& src, NldmLut2D& dst) {
  const size_t n0 = src.slew_axis_ps.size();
  const size_t n1 = src.cap_axis_pf.size();
  if (n0 == 0 || n1 == 0 || src.values_ps.size() != n0 * n1) return false;
  dst.slew_axis_ps.resize(n0);
  for (size_t i = 0; i < n0; ++i) {
    dst.slew_axis_ps[i] = src.slew_axis_ps[i];
  }
  dst.cap_axis_ff.resize(n1);
  for (size_t j = 0; j < n1; ++j) {
    dst.cap_axis_ff[j] = src.cap_axis_pf[j] * 1000.0f;
  }
  dst.values_ps.assign(src.values_ps.begin(),
                       src.values_ps.begin() + static_cast<ptrdiff_t>(n0 * n1));
  return validLut(dst);
}

size_t findInterval(const std::vector<float>& axis, float val) {
  if (axis.size() <= 2) return 0;
  if (val <= axis.front()) return 0;
  if (val >= axis.back()) return axis.size() - 2;
  auto it = std::upper_bound(axis.begin(), axis.end(), val);
  size_t idx = static_cast<size_t>(it - axis.begin());
  return (idx > 0) ? (idx - 1) : 0;
}

// Precompute all 24 permutations of {0,1,2,3}.
std::array<std::array<uint8_t, 4>, 24> makeAllPerms4() {
  std::array<std::array<uint8_t, 4>, 24> perms{};
  std::array<uint8_t, 4> p{0, 1, 2, 3};
  size_t idx = 0;
  do {
    perms[idx++] = p;
  } while (std::next_permutation(p.begin(), p.end()));
  return perms;
}

}  // namespace

float NldmLut2D::eval(float slew_ps, float cap_ff) const {
  if (empty() || !std::isfinite(slew_ps) || !std::isfinite(cap_ff))
    return std::numeric_limits<float>::infinity();
  const size_t n0 = slew_axis_ps.size();
  const size_t n1 = cap_axis_ff.size();
  if (n0 == 1 && n1 == 1) return values_ps[0];

  const float s = std::max(0.0f, slew_ps);
  const float c = std::max(0.0f, cap_ff);

  size_t i0 = 0, i1 = 0;
  float ts = 0.0f;
  if (n0 >= 2) {
    i0 = findInterval(slew_axis_ps, s);
    i1 = i0 + 1;
    const float ds = slew_axis_ps[i1] - slew_axis_ps[i0];
    ts = (ds > 1e-9f) ? ((s - slew_axis_ps[i0]) / ds) : 0.0f;
  }

  size_t j0 = 0, j1 = 0;
  float tc = 0.0f;
  if (n1 >= 2) {
    j0 = findInterval(cap_axis_ff, c);
    j1 = j0 + 1;
    const float dc = cap_axis_ff[j1] - cap_axis_ff[j0];
    tc = (dc > 1e-9f) ? ((c - cap_axis_ff[j0]) / dc) : 0.0f;
  }

  const float v00 = values_ps[i0 * n1 + j0];
  const float v01 = values_ps[i0 * n1 + j1];
  const float v10 = values_ps[i1 * n1 + j0];
  const float v11 = values_ps[i1 * n1 + j1];

  const float v0 = v00 + tc * (v01 - v00);
  const float v1 = v10 + tc * (v11 - v10);
  return v0 + ts * (v1 - v0);
}

DelaySlewRF PhyCell::eval(const DelaySlewRF* pin_in, float out_cap_ff) const {
  DelaySlewRF out;
  out.arr_r_ps = -std::numeric_limits<float>::infinity();
  out.arr_f_ps = -std::numeric_limits<float>::infinity();
  out.slew_r_ps = 0.0f;
  out.slew_f_ps = 0.0f;

  for (uint8_t p = 0; p < num_inputs; ++p) {
    forEachArc(p, [&](const CellArcTiming& arc) {
      const auto& in = pin_in[p];

      auto updateRise = [&](float in_arr, float in_slew) {
        const float d = arc.cell_rise.eval(in_slew, out_cap_ff);
        const float arr = in_arr + d;
        if (arr > out.arr_r_ps) {
          out.arr_r_ps = arr;
          out.slew_r_ps = std::max(0.0f, arc.rise_trans.eval(in_slew, out_cap_ff));
        }
      };
      auto updateFall = [&](float in_arr, float in_slew) {
        const float d = arc.cell_fall.eval(in_slew, out_cap_ff);
        const float arr = in_arr + d;
        if (arr > out.arr_f_ps) {
          out.arr_f_ps = arr;
          out.slew_f_ps = std::max(0.0f, arc.fall_trans.eval(in_slew, out_cap_ff));
        }
      };

      if (arc.sense > 0) {
        updateRise(in.arr_r_ps, in.slew_r_ps);
        updateFall(in.arr_f_ps, in.slew_f_ps);
      } else if (arc.sense < 0) {
        updateRise(in.arr_f_ps, in.slew_f_ps);
        updateFall(in.arr_r_ps, in.slew_r_ps);
      } else {
        // Non-unate (e.g. XOR/XNOR/MUX select): worst of both polarities.
        updateRise(in.arr_r_ps, in.slew_r_ps);
        updateRise(in.arr_f_ps, in.slew_f_ps);
        updateFall(in.arr_r_ps, in.slew_r_ps);
        updateFall(in.arr_f_ps, in.slew_f_ps);
      }
    });
  }
  return out;
}

uint16_t applyNp4Transform(uint16_t tt, const std::array<uint8_t, 4>& perm, uint8_t in_neg) {
  uint16_t res = 0;
  for (uint32_t y = 0; y < 16; ++y) {
    uint32_t x = 0;
    for (uint32_t j = 0; j < 4; ++j) {
      const uint32_t bit = ((y >> j) ^ (in_neg >> j)) & 1u;
      x |= (bit << perm[j]);
    }
    if ((tt >> x) & 1u) {
      res |= static_cast<uint16_t>(1u << y);
    }
  }
  return res;
}

const std::array<Np4CanonEntry, 65536>& getNp4CanonTable() {
  static const std::array<Np4CanonEntry, 65536> table = []() {
    std::array<Np4CanonEntry, 65536> tbl{};
    const auto perms = makeAllPerms4();

    // Precompute the 16-entry bit-remap table for each of the 384 (perm, in_neg) transforms.
    struct TransformMap {
      std::array<uint8_t, 4> perm;
      uint8_t in_neg;
      std::array<uint8_t, 16> x_of_y;
    };
    std::array<TransformMap, 384> tmaps{};
    size_t tidx = 0;
    for (const auto& p : perms) {
      for (uint8_t neg = 0; neg < 16; ++neg) {
        auto& tm = tmaps[tidx++];
        tm.perm = p;
        tm.in_neg = neg;
        for (uint32_t y = 0; y < 16; ++y) {
          uint8_t x = 0;
          for (uint32_t j = 0; j < 4; ++j) {
            const uint8_t bit = static_cast<uint8_t>(((y >> j) ^ (neg >> j)) & 1u);
            x |= static_cast<uint8_t>(bit << p[j]);
          }
          tm.x_of_y[y] = x;
        }
      }
    }

    // Orbit-filling pass: iterate canonical seeds from 0..65535.
    // The first unvisited truth table encountered is guaranteed to be the
    // exact lexicographically smallest representative of its entire NP4 orbit!
    std::vector<uint8_t> visited(65536, 0);
    for (uint32_t seed = 0; seed < 65536; ++seed) {
      if (visited[seed]) continue;
      // For each transform T, let f(x) = seed(T^{-1}(x)), i.e. applyNp4Transform(f, T) == seed.
      // Specifically, if x = tm.x_of_y[y], then setting f[x] = seed[y] makes
      // applyNp4Transform(f, tm.perm, tm.in_neg)[y] = f[x] = seed[y].
      for (const auto& tm : tmaps) {
        uint16_t f = 0;
        for (uint32_t y = 0; y < 16; ++y) {
          if ((seed >> y) & 1u) {
            f |= static_cast<uint16_t>(1u << tm.x_of_y[y]);
          }
        }
        if (!visited[f]) {
          visited[f] = 1;
          tbl[f].canon_tt = static_cast<uint16_t>(seed);
          tbl[f].perm = tm.perm;
          tbl[f].in_neg = tm.in_neg;
        }
      }
    }
    return tbl;
  }();
  return table;
}

bool evalRpnTruthTable4(const std::vector<ieco::LogicTermToken>& rpn,
                        const std::vector<std::string>& in_terms, uint16_t& out_tt) {
  if (rpn.empty() || in_terms.empty() || in_terms.size() > 4) return false;

  // Elementary variable masks for 4-variable truth table.
  static constexpr std::array<uint16_t, 4> kVarMask{0xAAAAu, 0xCCCCu, 0xF0F0u, 0xFF00u};
  std::unordered_map<std::string, uint16_t> port_mask;
  for (size_t i = 0; i < in_terms.size(); ++i) {
    port_mask[in_terms[i]] = kVarMask[i];
  }

  std::vector<uint16_t> stk;
  stk.reserve(rpn.size());
  for (const auto& tok : rpn) {
    switch (tok.op) {
      case ieco::LogicTermToken::Op::kPort: {
        auto it = port_mask.find(tok.port_name);
        if (it == port_mask.end()) return false;
        stk.push_back(it->second);
        break;
      }
      case ieco::LogicTermToken::Op::kZero:
        stk.push_back(0x0000u);
        break;
      case ieco::LogicTermToken::Op::kOne:
        stk.push_back(0xFFFFu);
        break;
      case ieco::LogicTermToken::Op::kNot:
        if (stk.empty()) return false;
        stk.back() = static_cast<uint16_t>(~stk.back());
        break;
      case ieco::LogicTermToken::Op::kAnd: {
        if (stk.size() < 2) return false;
        const uint16_t b = stk.back();
        stk.pop_back();
        stk.back() = static_cast<uint16_t>(stk.back() & b);
        break;
      }
      case ieco::LogicTermToken::Op::kOr: {
        if (stk.size() < 2) return false;
        const uint16_t b = stk.back();
        stk.pop_back();
        stk.back() = static_cast<uint16_t>(stk.back() | b);
        break;
      }
      case ieco::LogicTermToken::Op::kXor: {
        if (stk.size() < 2) return false;
        const uint16_t b = stk.back();
        stk.pop_back();
        stk.back() = static_cast<uint16_t>(stk.back() ^ b);
        break;
      }
      default:
        return false;
    }
  }
  if (stk.size() != 1) return false;
  out_tt = stk.back();
  return true;
}

uint8_t truthTableSupportMask4(uint16_t tt) {
  uint8_t mask = 0;
  if (((tt & 0x5555u) << 1) != (tt & 0xAAAAu)) mask |= 1u << 0;
  if (((tt & 0x3333u) << 2) != (tt & 0xCCCCu)) mask |= 1u << 1;
  if (((tt & 0x0F0Fu) << 4) != (tt & 0xF0F0u)) mask |= 1u << 2;
  if (((tt & 0x00FFu) << 8) != (tt & 0xFF00u)) mask |= 1u << 3;
  return mask;
}

uint32_t PhyMapLibrary::addCell(PhyCell cell) {
  if (cell.num_inputs == 0 || cell.num_inputs > 4 ||
      truthTableSupportMask4(cell.truth_table) != (1u << cell.num_inputs) - 1u ||
      !std::isfinite(cell.area_um2) || cell.area_um2 < 0 || !(cell.max_cap_ff > 0) ||
      !(cell.max_slew_ps > 0))
    throw std::invalid_argument("invalid PhyMap cell or support");
  for (uint8_t i = 0; i < cell.num_inputs; ++i) {
    if (!std::isfinite(cell.pinCapAvgFf(i)) || cell.pin_cap_r_ff[i] < 0 || cell.pin_cap_f_ff[i] < 0)
      throw std::invalid_argument("invalid PhyMap pin cap");
    cell.forEachArc(i, [](const auto& a) {
      if (!validLut(a.cell_rise) || !validLut(a.cell_fall) || !validLut(a.rise_trans) ||
          !validLut(a.fall_trans))
        throw std::invalid_argument("invalid PhyMap NLDM surface");
    });
  }
  const auto& np4 = getNp4CanonTable();
  const auto& ce = np4[cell.truth_table];
  cell.canon_tt = ce.canon_tt;
  cell.canon_perm = ce.perm;
  cell.canon_in_neg = ce.in_neg;

  // Compute exact input-pin symmetry permutations leaving `truth_table` invariant.
  cell.sym_perms.clear();
  std::array<uint8_t, 4> p{0, 1, 2, 3};
  do {
    // Only permute active inputs 0..num_inputs-1.
    bool valid = true;
    for (uint8_t i = cell.num_inputs; i < 4; ++i) {
      if (p[i] != i) {
        valid = false;
        break;
      }
    }
    if (!valid) continue;
    for (uint8_t neg = 0; neg < (1u << cell.num_inputs); ++neg) {
      if (applyNp4Transform(cell.truth_table, p, neg) == cell.truth_table)
        cell.sym_perms.push_back({p, neg});
    }
  } while (std::next_permutation(p.begin(), p.end()));

  float cap_sum = 0.0f;
  for (uint8_t i = 0; i < cell.num_inputs; ++i) {
    cap_sum += cell.pinCapAvgFf(i);
  }
  cell.avg_pin_cap_ff = (cell.num_inputs > 0) ? (cap_sum / cell.num_inputs) : 1.0f;

  // Nominal delay at typical slew (40 ps) and load (10 fF) for quick tie-breaking.
  DelaySlewRF nom_in[4];
  for (uint8_t i = 0; i < cell.num_inputs; ++i) {
    nom_in[i] = {0.0f, 0.0f, 40.0f, 40.0f};
  }
  cell.nominal_delay_ps = cell.eval(nom_in, 10.0f).worstArr();

  const uint32_t idx = static_cast<uint32_t>(cells.size());
  cell.cell_idx = idx;
  const uint8_t k = cell.num_inputs;
  const uint16_t ctt = cell.canon_tt;
  const uint16_t raw_tt = cell.truth_table;
  cells.push_back(std::move(cell));

  groups[groupKey(k, ctt)].push_back(idx);
  if (k == 1 && raw_tt == 0x5555u) inv_cells.push_back(idx);
  if (k == 1 && raw_tt == 0xAAAAu) buf_cells.push_back(idx);
  return idx;
}

void PhyMapLibrary::finalize() {
  auto areaCmp = [&](uint32_t a, uint32_t b) {
    if (cells[a].area_um2 != cells[b].area_um2) {
      return cells[a].area_um2 < cells[b].area_um2;
    }
    if (cells[a].nominal_delay_ps != cells[b].nominal_delay_ps)
      return cells[a].nominal_delay_ps < cells[b].nominal_delay_ps;
    return a < b;
  };
  for (auto& [k, vec] : groups) {
    std::sort(vec.begin(), vec.end(), areaCmp);
  }
  std::sort(inv_cells.begin(), inv_cells.end(), areaCmp);
  std::sort(buf_cells.begin(), buf_cells.end(), areaCmp);

  if (!cells.empty()) {
    std::vector<float> caps;
    caps.reserve(cells.size());
    for (const auto& c : cells) {
      if (std::isfinite(c.avg_pin_cap_ff) && c.avg_pin_cap_ff > 0.0f) {
        caps.push_back(c.avg_pin_cap_ff);
      }
    }
    if (!caps.empty()) {
      std::sort(caps.begin(), caps.end());
      typical_pin_cap_ff = caps[caps.size() / 2];
    }
  }
  if (!inv_cells.empty()) {
    const auto& inv = cells[inv_cells[std::min<size_t>(1, inv_cells.size() - 1)]];
    typical_inv_delay_ps = std::max(5.0f, inv.nominal_delay_ps);
    typical_inv_area_um2 = std::max(0.1f, inv.area_um2);
  }
}

PhyMapLibrary buildPhyMapLibraryFromIeco(const ieco::DesignView& design,
                                         const ieco::TimingView& timing,
                                         const PhyMapLibraryOptions& opts) {
  PhyMapLibrary lib;
  if (!design.isAttached() || !timing.isAttached()) return lib;

  const uint32_t nm = design.numMasters();
  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const uint32_t max_k = std::min<uint32_t>(4u, opts.max_inputs);

  const float def_slew_s = timing.designMaxSlewLimit();
  if (std::isfinite(def_slew_s) && def_slew_s > 0.0f) {
    lib.default_max_slew_ps = def_slew_s * 1e12f;
  }

  // Optional fastest-VT mask (same PDK-agnostic median-leakage criterion as abc_liberty_builder).
  std::vector<uint8_t> slow_vt_mask(nm, 0);
  if (opts.fastest_vt_only) {
    std::unordered_map<std::string, std::vector<double>> lib_leaks;
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid)) continue;
      if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
      if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
          timing.isMasterThreeState(mid)) {
        continue;
      }
      const double lk = timing.cellLeakagePowerW(mid);
      if (std::isfinite(lk) && lk > 0.0) {
        lib_leaks[timing.masterLibraryName(mid)].push_back(lk);
      }
    }
    if (lib_leaks.size() > 1) {
      double max_med = 0.0;
      std::unordered_map<std::string, double> lib_med;
      for (auto& [lname, vals] : lib_leaks) {
        std::sort(vals.begin(), vals.end());
        const double med = vals[vals.size() / 2];
        lib_med[lname] = med;
        max_med = std::max(max_med, med);
      }
      uint32_t kept = 0;
      for (ieco::MasterId mid = 0; mid < nm; ++mid) {
        auto it = lib_med.find(timing.masterLibraryName(mid));
        if (it != lib_med.end() && it->second < max_med * 0.85) {
          slow_vt_mask[mid] = 1;
        } else if (design.isMasterCore(mid)) {
          ++kept;
        }
      }
      if (kept < 16) std::fill(slow_vt_mask.begin(), slow_vt_mask.end(), 0);
    }
  }

  // PDK-agnostic delay-cell detection: > 2.5x fastest buffer intrinsic delay.
  double min_buf_intrinsic_ps = std::numeric_limits<double>::infinity();
  if (opts.exclude_delay_cells) {
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid) || slow_vt_mask[mid]) continue;
      if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
      if (!timing.isMasterBuffer(mid)) continue;
      if (isDelayCellName(design.masterName(mid))) continue;
      const auto arcs = timing.masterNldmArcs(mid, ieco::CornerMode::kLate);
      if (arcs.size() != 1) continue;
      const auto& a = arcs.front();
      if (a.sense <= 0 || a.cell_rise.values_ps.empty() || a.cell_fall.values_ps.empty()) continue;
      const double intr = 0.5 * (static_cast<double>(a.cell_rise.values_ps.front()) +
                                 static_cast<double>(a.cell_fall.values_ps.front()));
      if (std::isfinite(intr) && intr > 0.0 && intr < min_buf_intrinsic_ps) {
        min_buf_intrinsic_ps = intr;
      }
    }
    if (!std::isfinite(min_buf_intrinsic_ps)) min_buf_intrinsic_ps = 0.0;
  }

  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if (!design.isMasterCore(mid) || slow_vt_mask[mid]) continue;
    if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
    if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
        timing.isMasterThreeState(mid)) {
      continue;
    }
    const std::string mname(design.masterName(mid));
    if (opts.exclude_delay_cells && isDelayCellName(mname)) continue;

    const auto terms = design.masterTermNames(mid);
    if (terms.empty()) continue;

    std::string out_term;
    std::vector<ieco::LogicTermToken> rpn;
    uint32_t out_cnt = 0;
    for (const auto& t : terms) {
      if (isSupplyTerm(t)) continue;
      auto fn = timing.masterOutputFunction(mid, t);
      if (!fn.empty()) {
        ++out_cnt;
        out_term = t;
        rpn = std::move(fn);
      }
    }
    if (out_cnt != 1 || out_term.empty() || rpn.empty()) continue;

    // Reject cells with unreferenced signal pins (e.g. scan-enable, isolation, tri-state).
    std::unordered_set<std::string> ref_ports;
    for (const auto& tok : rpn) {
      if (tok.op == ieco::LogicTermToken::Op::kPort) ref_ports.insert(tok.port_name);
    }
    std::vector<std::string> in_terms;
    bool has_unref = false;
    for (const auto& t : terms) {
      if (t == out_term || isSupplyTerm(t)) continue;
      if (ref_ports.count(t) > 0) {
        in_terms.push_back(t);
      } else {
        has_unref = true;
        break;
      }
    }
    if (has_unref || in_terms.empty() || in_terms.size() > max_k ||
        in_terms.size() != ref_ports.size()) {
      continue;
    }

    uint16_t tt = 0;
    if (!evalRpnTruthTable4(rpn, in_terms, tt)) continue;
    // Skip constant cells or cells with vacuous inputs.
    const uint8_t supp = truthTableSupportMask4(tt);
    const uint8_t expect_supp = static_cast<uint8_t>((1u << in_terms.size()) - 1u);
    if (supp != expect_supp) continue;

    const auto nldm_arcs = timing.masterNldmArcSets(mid, ieco::CornerMode::kLate);
    std::unordered_map<std::string, std::vector<const ieco::CellArcNldm*>> arc_by_in;
    for (const auto& a : nldm_arcs) {
      if (a.out_term == out_term) {
        arc_by_in[a.in_term].push_back(&a);
      }
    }

    bool all_arcs_ok = true;
    PhyCell cell;
    cell.master_id = mid;
    cell.name = mname;
    cell.out_term = out_term;
    cell.num_inputs = static_cast<uint8_t>(in_terms.size());
    cell.stack_depth =
        static_cast<uint8_t>(std::min<uint32_t>(15u, timing.cmosSeriesStackDepth(mid)));
    cell.truth_table = tt;
    cell.area_um2 = static_cast<float>(
        std::max(1e-4, static_cast<double>(design.masterSize(mid).area()) * inv_dbu2));
    cell.leakage_w = static_cast<float>(std::max(0.0, timing.cellLeakagePowerW(mid)));

    const float mcap_f = timing.masterMaxCap(mid, out_term);
    cell.max_cap_ff = (std::isfinite(mcap_f) && mcap_f > 0.0f) ? (mcap_f * 1e15f) : 1e6f;
    const float design_cap = timing.designMaxCapLimit();
    if (std::isfinite(design_cap) && design_cap > 0)
      cell.max_cap_ff = std::min(cell.max_cap_ff, design_cap * 1e15f);
    const float mslew_s = timing.masterMaxSlew(mid, out_term);
    cell.max_slew_ps =
        (std::isfinite(mslew_s) && mslew_s > 0.0f) ? (mslew_s * 1e12f) : lib.default_max_slew_ps;

    cell.max_slew_ps = std::min(cell.max_slew_ps, lib.default_max_slew_ps);
    for (uint8_t i = 0; i < cell.num_inputs; ++i) {
      const std::string& in_t = in_terms[i];
      auto it = arc_by_in.find(in_t);
      if (it == arc_by_in.end()) {
        all_arcs_ok = false;
        break;
      }
      cell.in_terms[i] = in_t;
      const float cr_f =
          timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float cf_f =
          timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float cr_ff = (std::isfinite(cr_f) && cr_f > 0.0f) ? (cr_f * 1e15f) : 1.0f;
      const float cf_ff = (std::isfinite(cf_f) && cf_f > 0.0f) ? (cf_f * 1e15f) : cr_ff;
      cell.pin_cap_r_ff[i] = cr_ff;
      cell.pin_cap_f_ff[i] = cf_ff;

      for (const auto* arc : it->second) {
        auto& dst_arc =
            arc == it->second.front() ? cell.arcs[i] : cell.conditional_arcs[i].emplace_back();
        dst_arc.sense = (arc->sense > 0) ? 1 : (arc->sense < 0 ? -1 : 0);
        if (!copyNldmSurface(arc->cell_rise, dst_arc.cell_rise) ||
            !copyNldmSurface(arc->cell_fall, dst_arc.cell_fall) ||
            !copyNldmSurface(arc->rise_trans, dst_arc.rise_trans) ||
            !copyNldmSurface(arc->fall_trans, dst_arc.fall_trans)) {
          all_arcs_ok = false;
          break;
        }
      }
    }
    if (!all_arcs_ok) continue;

    if (opts.exclude_delay_cells && min_buf_intrinsic_ps > 0.0 && cell.num_inputs == 1 &&
        isPositiveUnateRpn(rpn)) {
      const double intr = 0.5 * (static_cast<double>(cell.arcs[0].cell_rise.values_ps.front()) +
                                 static_cast<double>(cell.arcs[0].cell_fall.values_ps.front()));
      if (intr > 2.5 * min_buf_intrinsic_ps) continue;
    }

    lib.addCell(std::move(cell));
  }

  lib.finalize();

  // Optional Pareto pruning per NP4 group if max_variants_per_group > 0.
  if (opts.max_variants_per_group > 0) {
    for (auto& [k, vec] : lib.groups) {
      if (vec.size() <= opts.max_variants_per_group) continue;
      // Keep Pareto front of (area_um2, nominal_delay_ps) plus evenly spaced drives.
      std::vector<uint32_t> pruned;
      pruned.reserve(opts.max_variants_per_group);
      float best_delay = std::numeric_limits<float>::infinity();
      for (uint32_t cid : vec) {
        if (lib.cells[cid].nominal_delay_ps < best_delay * 0.995f) {
          pruned.push_back(cid);
          best_delay = lib.cells[cid].nominal_delay_ps;
        }
      }
      if (pruned.size() > opts.max_variants_per_group) {
        std::vector<uint32_t> sub;
        sub.reserve(opts.max_variants_per_group);
        for (uint32_t i = 0; i < opts.max_variants_per_group; ++i) {
          const size_t pos =
              (i * (pruned.size() - 1)) / std::max<uint32_t>(1, opts.max_variants_per_group - 1);
          sub.push_back(pruned[pos]);
        }
        pruned = std::move(sub);
      }
      if (!pruned.empty()) vec = std::move(pruned);
    }
  }

  return lib;
}

}  // namespace ecc_placeopt::phymap
