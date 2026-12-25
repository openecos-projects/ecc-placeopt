// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>
#include <unordered_set>

#include "ecc_placeopt/analysis/tech_design_scale.hpp"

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
#include "misc/util/utilNam.h"
#include "map/scl/sclCon.h"
#include "map/scl/sclLib.h"
#pragma GCC diagnostic pop

namespace abc {
extern Mio_Library_t* Mio_LibraryReadBuffer(char* pBuffer, int fExtendedFormat,
                                            st__table* tExcludeGate, int nFaninLimit,
                                            int fVerbose);
extern void Mio_UpdateGenlib(Mio_Library_t* pLib);
extern Vec_Wrd_t* Mio_ParseFormulaTruth(char* pFormInit, char** ppVarNames, int nVars);
}  // namespace abc
#endif

namespace ecc_placeopt::abc_bridge {

namespace {

std::mutex g_abc_mutex;
bool g_abc_started = false;

bool isSupplyTerm(std::string_view t) {
  std::string up(t);
  for (char& ch : up) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  return up == "VDD" || up == "VSS" || up == "VPWR" || up == "VGND" || up == "VNB" ||
         up == "VPB" || up == "VDDG" || up == "VSSG" || up == "VNW" || up == "VPW" ||
         up == "VDDC" || up == "VSSC" || up == "PWR" || up == "GND";
}

bool isPositiveUnateRpn(const std::vector<ieco::LogicTermToken>& rpn) {
  bool has_port = false;
  for (const auto& tok : rpn) {
    if (tok.op == ieco::LogicTermToken::Op::kNot || tok.op == ieco::LogicTermToken::Op::kXor) {
      return false;
    }
    if (tok.op == ieco::LogicTermToken::Op::kPort) {
      has_port = true;
    }
  }
  return has_port;
}

}  // namespace

std::mutex& abcGlobalMutex() { return g_abc_mutex; }

void ensureAbcStarted() {
#if ECC_PLACEOPT_HAS_ABC
  if (!g_abc_started) {
    abc::Abc_Start();
    if (abc::Abc_Frame_t* frame = abc::Abc_FrameGetGlobalFrame()) {
      frame->fBatchMode = 1;  // suppress abc.history in caller cwd
    }
    g_abc_started = true;
  }
#endif
}

std::string rpnToGenlibInfix(const std::vector<ieco::LogicTermToken>& rpn) {
  if (rpn.empty()) return "";
  std::vector<std::string> stk;
  stk.reserve(rpn.size());
  for (const auto& tok : rpn) {
    switch (tok.op) {
      case ieco::LogicTermToken::Op::kPort:
        stk.push_back(tok.port_name);
        break;
      case ieco::LogicTermToken::Op::kOne:
        stk.push_back("CONST1");
        break;
      case ieco::LogicTermToken::Op::kZero:
        stk.push_back("CONST0");
        break;
      case ieco::LogicTermToken::Op::kNot: {
        if (stk.empty()) return "";
        std::string a = std::move(stk.back());
        stk.pop_back();
        if (a == "CONST0") {
          stk.push_back("CONST1");
        } else if (a == "CONST1") {
          stk.push_back("CONST0");
        } else {
          stk.push_back("!(" + a + ")");
        }
        break;
      }
      case ieco::LogicTermToken::Op::kAnd: {
        if (stk.size() < 2) return "";
        std::string b = std::move(stk.back());
        stk.pop_back();
        std::string a = std::move(stk.back());
        stk.pop_back();
        stk.push_back("(" + a + "*" + b + ")");
        break;
      }
      case ieco::LogicTermToken::Op::kOr: {
        if (stk.size() < 2) return "";
        std::string b = std::move(stk.back());
        stk.pop_back();
        std::string a = std::move(stk.back());
        stk.pop_back();
        stk.push_back("(" + a + "+" + b + ")");
        break;
      }
      case ieco::LogicTermToken::Op::kXor: {
        if (stk.size() < 2) return "";
        std::string b = std::move(stk.back());
        stk.pop_back();
        std::string a = std::move(stk.back());
        stk.pop_back();
        stk.push_back("(" + a + "^" + b + ")");
        break;
      }
      default:
        return "";
    }
  }
  return (stk.size() == 1) ? stk.back() : "";
}

BuiltGenlib buildGenlibFromIeco(const ieco::DesignView& design,
                                const ieco::TimingView& timing,
                                const AbcLibraryOptions& opts) {
  BuiltGenlib out;
  if (!design.isAttached() || !timing.isAttached()) return out;

  std::unordered_set<ieco::MasterId> allowed_set(opts.allowed_masters.begin(),
                                                 opts.allowed_masters.end());
  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const double area_scale = (std::isfinite(opts.area_scale) && opts.area_scale > 0.0)
                                ? opts.area_scale
                                : 1.0;

  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::fixed << std::setprecision(6);

  // Constant tie cells required by ABC's Mio mapper; bind them to real physical
  // TIE0/TIE1 masters when present in the library so constant outputs splice cleanly.
  oss << "GATE _CONST0_ 0.0 Y=CONST0;\n";
  oss << "GATE _CONST1_ 0.0 Y=CONST1;\n";

  const uint32_t nm = design.numMasters();
  {
    ieco::MasterId best_tie0 = ieco::kInvalidId;
    ieco::MasterId best_tie1 = ieco::kInvalidId;
    std::string tie0_out, tie1_out;
    int64_t best_tie0_area = std::numeric_limits<int64_t>::max();
    int64_t best_tie1_area = std::numeric_limits<int64_t>::max();
    bool tie0_usable = false, tie1_usable = false;
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if ((opts.restrict_to_allowed_masters || !allowed_set.empty()) &&
          allowed_set.find(mid) == allowed_set.end()) {
        continue;
      }
      if (!design.isMasterCore(mid)) continue;
      if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
      if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
          timing.isMasterThreeState(mid)) {
        continue;
      }
      const auto terms = design.masterTermNames(mid);
      std::string out_term;
      std::vector<ieco::LogicTermToken> rpn;
      int out_cnt = 0;
      int sig_in_cnt = 0;
      for (const auto& t : terms) {
        if (isSupplyTerm(t)) continue;
        auto fn = timing.masterOutputFunction(mid, t);
        if (!fn.empty()) {
          ++out_cnt;
          out_term = t;
          rpn = std::move(fn);
        } else {
          ++sig_in_cnt;
        }
      }
      if (out_cnt != 1 || sig_in_cnt != 0 || rpn.size() != 1) continue;
      const bool usable = !design.isDontUseMaster(mid);
      const int64_t area = design.masterSize(mid).area();
      if (rpn[0].op == ieco::LogicTermToken::Op::kZero) {
        if ((usable && !tie0_usable) || (usable == tie0_usable && area < best_tie0_area)) {
          best_tie0 = mid;
          tie0_out = out_term;
          best_tie0_area = area;
          tie0_usable = usable;
        }
      } else if (rpn[0].op == ieco::LogicTermToken::Op::kOne) {
        if ((usable && !tie1_usable) || (usable == tie1_usable && area < best_tie1_area)) {
          best_tie1 = mid;
          tie1_out = out_term;
          best_tie1_area = area;
          tie1_usable = usable;
        }
      }
    }
    if (best_tie0 != ieco::kInvalidId) {
      out.gate_name_to_master["_CONST0_"] = best_tie0;
      out.gate_name_to_master["_const0_"] = best_tie0;
      out.master_output_term[best_tie0] = tie0_out;
      out.master_input_order[best_tie0] = {};
    }
    if (best_tie1 != ieco::kInvalidId) {
      out.gate_name_to_master["_CONST1_"] = best_tie1;
      out.gate_name_to_master["_const1_"] = best_tie1;
      out.master_output_term[best_tie1] = tie1_out;
      out.master_input_order[best_tie1] = {};
    }
  }

  // PDK-agnostic fastest-VT filter: classify Liberty source libraries by median
  // cell leakage power and keep ALL drive strengths (including compact low-pin-cap
  // drives) in the fastest VT class. Never use same-LEF-area delay dominance, which
  // wrongly deletes low-drive cells sharing a LEF footprint with stronger drives.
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
      const std::string libname = timing.masterLibraryName(mid);
      const double leak = timing.cellLeakagePowerW(mid);
      if (!libname.empty() && std::isfinite(leak) && leak > 0.0) {
        lib_leaks[libname].push_back(leak);
      }
    }
    if (lib_leaks.size() > 1) {
      double max_med = 0.0;
      std::unordered_map<std::string, double> lib_med;
      for (auto& [libname, vals] : lib_leaks) {
        std::sort(vals.begin(), vals.end());
        const double med = vals[vals.size() / 2];
        lib_med[libname] = med;
        max_med = std::max(max_med, med);
      }
      uint32_t fast_kept = 0;
      for (ieco::MasterId mid = 0; mid < nm; ++mid) {
        if (!design.isMasterCore(mid)) continue;
        if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
        if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
          timing.isMasterThreeState(mid)) {
        continue;
      }
        const std::string libname = timing.masterLibraryName(mid);
        auto it = lib_med.find(libname);
        if (it != lib_med.end() && it->second < max_med * 0.85) {
          slow_vt_mask[mid] = 1;
        } else {
          ++fast_kept;
        }
      }
      if (fast_kept < 16) {
        std::fill(slow_vt_mask.begin(), slow_vt_mask.end(), 0);
      }
    }
  }

  struct MapGateRepr {
    std::string mname;
    std::string out_term;
    std::string formula;
    std::vector<std::string> in_terms;
    double phys_area_um2 = 0.0;
    double avg_cin_pf = 0.0;
  };
  std::unordered_map<std::string, MapGateRepr> map_repr_by_func;
  std::vector<std::string> map_repr_order;

  if (opts.restrict_to_allowed_masters && allowed_set.empty()) {
    return out;
  }

  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if ((opts.restrict_to_allowed_masters || !allowed_set.empty()) &&
        allowed_set.find(mid) == allowed_set.end()) {
      continue;
    }
    if (!design.isMasterCore(mid)) continue;
    if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
    if (slow_vt_mask[mid]) continue;
    if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
        timing.isMasterThreeState(mid)) {
      continue;
    }
    const std::string mname(design.masterName(mid));
    if (mname.empty()) continue;
    if (opts.exclude_delay_cells && analysis::isDelayCellName(mname)) continue;

    // Filter complex high-stack cells when forbid_complex_gates is not active; when
    // forbid_complex_gates is enabled, the exact PR #600 rule below handles >=5-in and 4-in gates
    // without accidentally excluding fast 3-input cells.
    if (!opts.forbid_complex_gates && opts.max_stack_depth > 0 &&
        timing.cmosSeriesStackDepth(mid) > opts.max_stack_depth) {
      continue;
    }

    // Identify single output port with valid Boolean function + signal input ports
    const auto terms = design.masterTermNames(mid);
    std::string out_term;
    std::vector<ieco::LogicTermToken> rpn;
    int out_cnt = 0;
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

    const std::string formula = rpnToGenlibInfix(rpn);
    if (formula.empty()) continue;

    // Collect distinct input ports referenced in the formula (in declaration order).
    // CRITICAL: Reject ANY cell with an unreferenced signal pin (e.g. tri-state OE/EN,
    // scan-enable SE, isolation ISO, or second output) so ABC never instantiates cells
    // with floating control pins!
    std::unordered_set<std::string> ref_ports;
    for (const auto& tok : rpn) {
      if (tok.op == ieco::LogicTermToken::Op::kPort) ref_ports.insert(tok.port_name);
    }
    std::vector<std::string> in_terms;
    bool has_unreferenced_sig_pin = false;
    for (const auto& t : terms) {
      if (t == out_term || isSupplyTerm(t)) continue;
      if (ref_ports.count(t) > 0) {
        in_terms.push_back(t);
      } else {
        has_unreferenced_sig_pin = true;
        break;
      }
    }
    if (has_unreferenced_sig_pin || in_terms.empty() || in_terms.size() > std::min(6u, opts.max_inputs) ||
        in_terms.size() != ref_ports.size()) {
      continue;
    }

    // PR #600 complex-gate exclusion: forbid >=5-input cells (AOI221, etc.), 4-input
    // >=3-stack cells (NAND4, NOR4, AOI211, OAI211, AOI31, OAI31, OAOI211), and 4-input
    // non-inverting 2-stage cells (AND4, OR4, AO22, OA22), while keeping fast 2-stack
    // symmetric 4-input inverting cells (AOI22 / OAI22) and 1..3-input gates.
    if (opts.forbid_complex_gates && opts.max_stack_depth > 0) {
      const uint32_t stack = timing.cmosSeriesStackDepth(mid);
      if (in_terms.size() >= 5) continue;
      if (in_terms.size() == 4 &&
          (stack >= opts.max_stack_depth || isPositiveUnateRpn(rpn))) {
        continue;
      }
    }

    // CRITICAL PR #600 FIX: Use physical LEF area (width * height / dbu^2) rather than
    // Liberty scalar area so ABC optimizes real silicon footprint!
    const double phys_area_um2 =
        std::max(1e-4, static_cast<double>(design.masterSize(mid).area()) * inv_dbu2) * area_scale;

    // Linearize NLDM cell arcs into genlib (block_delay_ps, fanout_slope_ps_per_pf)
    const float max_cap_f = timing.masterMaxCap(mid, out_term);
    const double max_cap_pf =
        (std::isfinite(max_cap_f) && max_cap_f > 0.0f) ? (max_cap_f * 1e12) : 1.0;
    const float c1_f = 0.002e-12f;  // 2 fF
    const float c2_f = 0.022e-12f;  // 22 fF
    const float probe_slew_s = 20e-12f;

    oss << "GATE " << mname << " " << phys_area_um2 << " " << out_term << "=" << formula << ";\n";
    double cin_sum_pf = 0.0;
    for (const auto& in_t : in_terms) {
      const float cin_f =
          std::max(timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                   timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      const double cin_pf = (std::isfinite(cin_f) && cin_f > 0.0f) ? (cin_f * 1e12) : 0.002;
      cin_sum_pf += cin_pf;

      const auto r1 = timing.predictCellArc(mid, in_t, out_term, c1_f, probe_slew_s,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto r2 = timing.predictCellArc(mid, in_t, out_term, c2_f, probe_slew_s,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto f1 = timing.predictCellArc(mid, in_t, out_term, c1_f, probe_slew_s,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const auto f2 = timing.predictCellArc(mid, in_t, out_term, c2_f, probe_slew_s,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kFall);

      double r_slope = 1000.0;  // ps / pF
      double r_block = 20.0;    // ps
      if (r1.valid && r2.valid) {
        const double d1_ps = r1.delay_s * 1e12;
        const double d2_ps = r2.delay_s * 1e12;
        r_slope = std::max(1.0, (d2_ps - d1_ps) / ((c2_f - c1_f) * 1e12));
        r_block = std::max(0.5, d1_ps - r_slope * (c1_f * 1e12));
      }

      double f_slope = r_slope;
      double f_block = r_block;
      if (f1.valid && f2.valid) {
        const double d1_ps = f1.delay_s * 1e12;
        const double d2_ps = f2.delay_s * 1e12;
        f_slope = std::max(1.0, (d2_ps - d1_ps) / ((c2_f - c1_f) * 1e12));
        f_block = std::max(0.5, d1_ps - f_slope * (c1_f * 1e12));
      }

      oss << "  PIN " << in_t << " UNKNOWN " << cin_pf << " " << max_cap_pf << " " << r_block
          << " " << r_slope << " " << f_block << " " << f_slope << "\n";
    }

    const double avg_cin_pf = cin_sum_pf / static_cast<double>(in_terms.size());
    std::string func_key = std::to_string(in_terms.size()) + ":" + formula;
    for (const auto& itn : in_terms) {
      func_key += "|";
      func_key += itn;
    }
    auto rit = map_repr_by_func.find(func_key);
    if (rit == map_repr_by_func.end()) {
      map_repr_order.push_back(func_key);
      map_repr_by_func.emplace(
          std::move(func_key),
          MapGateRepr{mname, out_term, formula, in_terms, phys_area_um2, avg_cin_pf});
    } else {
      const auto& cur = rit->second;
      const bool smaller_area = phys_area_um2 < cur.phys_area_um2 - 1e-6;
      const bool same_area = std::abs(phys_area_um2 - cur.phys_area_um2) <= 1e-6;
      const bool smaller_cap = avg_cin_pf < cur.avg_cin_pf - 1e-7;
      const bool same_cap = std::abs(avg_cin_pf - cur.avg_cin_pf) <= 1e-7;
      if (smaller_area || (same_area && (smaller_cap || (same_cap && mname < cur.mname)))) {
        rit->second = MapGateRepr{mname, out_term, formula, in_terms, phys_area_um2, avg_cin_pf};
      }
    }

    out.gate_name_to_master[mname] = mid;
    out.master_input_order[mid] = std::move(in_terms);
    out.master_output_term[mid] = out_term;
    ++out.gate_count;
  }

  out.genlib_text = oss.str();

  // Build PR #600 Abc_SclProduceGenlibStrSimple-equivalent mapping genlib:
  // unit delay (1.00) + exact physical LEF area + single lowest-(area, pin_cap) gate per
  // Boolean function (e.g. NAND2_X0P5, NOR2_X0P5, AOI21_X0P5, OAI21_X0P5, INV_X0P5).
  {
    std::ostringstream moss;
    moss.imbue(std::locale::classic());
    moss << std::fixed << std::setprecision(6);
    moss << "GATE _CONST0_ 0.0 Y=CONST0;\n";
    moss << "GATE _CONST1_ 0.0 Y=CONST1;\n";
    for (const std::string& fk : map_repr_order) {
      const auto& r = map_repr_by_func.at(fk);
      moss << "GATE " << r.mname << " " << r.phys_area_um2 << " " << r.out_term << "=" << r.formula
           << ";\n";
      for (const auto& in_t : r.in_terms) {
        moss << "  PIN " << in_t << " UNKNOWN 1.0 999.0 1.0 0.0 1.0 0.0\n";
      }
    }
    out.map_genlib_text = moss.str();
  }
  return out;
}

bool installGenlibTextIntoAbcLocked(const std::string& genlib_text, const char* lib_name) {
#if !ECC_PLACEOPT_HAS_ABC
  (void)genlib_text;
  (void)lib_name;
  return false;
#else
  if (genlib_text.empty()) return false;
  ensureAbcStarted();
  abc::Abc_Frame_t* frame = abc::Abc_FrameGetGlobalFrame();
  if (!frame) return false;

  // Mio_LibraryReadBuffer mutates the buffer via strtok(); pass a writable copy.
  std::vector<char> buf(genlib_text.begin(), genlib_text.end());
  buf.push_back('\0');
  abc::Mio_Library_t* lib = abc::Mio_LibraryReadBuffer(buf.data(), 0, nullptr, 0, 0);
  if (!lib) return false;

  abc::Mio_LibrarySetName(lib, abc::Abc_UtilStrsav(const_cast<char*>(lib_name ? lib_name : "ieco.genlib")));
  abc::Mio_UpdateGenlib(lib);
  return true;
#endif
}

bool installGenlibIntoAbcLocked(const BuiltGenlib& genlib) {
  if (genlib.gate_count == 0 || genlib.genlib_text.empty()) return false;
  return installGenlibTextIntoAbcLocked(genlib.genlib_text, "ieco.genlib");
}

BuiltSclLib::~BuiltSclLib() {
#if ECC_PLACEOPT_HAS_ABC
  if (scl_lib) {
    abc::Abc_SclLibFree(static_cast<abc::SC_Lib*>(scl_lib));
    scl_lib = nullptr;
  }
#endif
  cell_count = 0;
}

BuiltSclLib::BuiltSclLib(BuiltSclLib&& other) noexcept
    : scl_lib(other.scl_lib), cell_count(other.cell_count) {
  other.scl_lib = nullptr;
  other.cell_count = 0;
}

BuiltSclLib& BuiltSclLib::operator=(BuiltSclLib&& other) noexcept {
  if (this != &other) {
#if ECC_PLACEOPT_HAS_ABC
    if (scl_lib) {
      abc::Abc_SclLibFree(static_cast<abc::SC_Lib*>(scl_lib));
    }
#endif
    scl_lib = other.scl_lib;
    cell_count = other.cell_count;
    other.scl_lib = nullptr;
    other.cell_count = 0;
  }
  return *this;
}

BuiltSclLib buildSclLibFromIeco(const ieco::DesignView& design,
                                const ieco::TimingView& timing,
                                const AbcLibraryOptions& opts) {
  BuiltSclLib out;
#if !ECC_PLACEOPT_HAS_ABC
  (void)design;
  (void)timing;
  (void)opts;
  return out;
#else
  if (!design.isAttached() || !timing.isAttached()) return out;

  std::unordered_set<ieco::MasterId> allowed_set(opts.allowed_masters.begin(),
                                                 opts.allowed_masters.end());
  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const double area_scale = (std::isfinite(opts.area_scale) && opts.area_scale > 0.0)
                                ? opts.area_scale
                                : 1.0;
  const uint32_t nm = design.numMasters();

  // PDK-agnostic fastest-VT classification via median Liberty leakage power (PR #600 parity).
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
      const std::string libname = timing.masterLibraryName(mid);
      const double leak = timing.cellLeakagePowerW(mid);
      if (!libname.empty() && std::isfinite(leak) && leak > 0.0) {
        lib_leaks[libname].push_back(leak);
      }
    }
    if (lib_leaks.size() > 1) {
      double max_med = 0.0;
      std::unordered_map<std::string, double> lib_med;
      for (auto& [libname, vals] : lib_leaks) {
        std::sort(vals.begin(), vals.end());
        const double med = vals[vals.size() / 2];
        lib_med[libname] = med;
        max_med = std::max(max_med, med);
      }
      uint32_t fast_kept = 0;
      for (ieco::MasterId mid = 0; mid < nm; ++mid) {
        if (!design.isMasterCore(mid)) continue;
        if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
        if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
          timing.isMasterThreeState(mid)) {
        continue;
      }
        const std::string libname = timing.masterLibraryName(mid);
        auto it = lib_med.find(libname);
        if (it != lib_med.end() && it->second < max_med * 0.85) {
          slow_vt_mask[mid] = 1;
        } else {
          ++fast_kept;
        }
      }
      if (fast_kept < 16) {
        std::fill(slow_vt_mask.begin(), slow_vt_mask.end(), 0);
      }
    }
  }

  // PDK-agnostic delay-cell detection (PR #600: > 2.5x min fastest-VT buffer intrinsic delay).
  double min_buf_intrinsic_ps = std::numeric_limits<double>::infinity();
  if (opts.exclude_delay_cells) {
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid) || slow_vt_mask[mid]) continue;
      if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
      if (!timing.isMasterBuffer(mid)) continue;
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

  abc::SC_Lib* lib = abc::Abc_SclLibAlloc();
  if (!lib) return out;
  lib->pName = strdup("ieco_scl");
  lib->pFileName = strdup("ieco_scl.lib");
  lib->default_wire_load = nullptr;
  lib->default_wire_load_sel = nullptr;
  if (opts.wire_cap_ff.size() > 1 && opts.wire_cap_ff[1] > 0.0f) {
    auto* model = abc::Abc_SclWireLoadAlloc();
    model->pName = strdup("checkpoint_wire_ff");
    model->cap = 1.0f;  // vLen is already calibrated in fF.
    model->slope = opts.wire_cap_ff.back() / (opts.wire_cap_ff.size() - 1);
    for (size_t fo = 1; fo < opts.wire_cap_ff.size(); ++fo) {
      if (opts.wire_cap_ff[fo] <= 0.0f) continue;
      abc::Vec_IntPush(&model->vFanout, static_cast<int>(fo));
      abc::Vec_FltPush(&model->vLen, opts.wire_cap_ff[fo]);
    }
    abc::Vec_PtrPush(&lib->vWireLoads, model);
    lib->default_wire_load = strdup(model->pName);
  }
  // Store everything directly in ABC's exact normalized (ps, fF) units!
  lib->unit_time = 12;
  lib->unit_cap_fst = 1.0f;
  lib->unit_cap_snd = 15;
  const float def_slew_s = timing.designMaxSlewLimit();
  lib->default_max_out_slew =
      (std::isfinite(def_slew_s) && def_slew_s > 0.0f) ? static_cast<float>(def_slew_s * 1e12)
                                                       : -1.0f;

  auto populateSurface = [](abc::SC_Surface* dst, const ieco::NldmSurface& src) -> bool {
    const size_t n0 = src.slew_axis_ps.size();
    const size_t n1 = src.cap_axis_pf.size();
    if (n0 == 0 || n1 == 0 || src.values_ps.size() < n0 * n1) return false;

    std::vector<float> slew_axis;
    slew_axis.reserve(std::max<size_t>(n0, 2u));
    for (size_t i = 0; i < n0; ++i) {
      if (!std::isfinite(src.slew_axis_ps[i])) return false;
      const float s_ps = std::max(0.0f, src.slew_axis_ps[i]);
      if (!slew_axis.empty() && s_ps <= slew_axis.back()) return false;
      slew_axis.push_back(s_ps);
    }
    std::vector<float> cap_axis;
    cap_axis.reserve(std::max<size_t>(n1, 2u));
    for (size_t j = 0; j < n1; ++j) {
      if (!std::isfinite(src.cap_axis_pf[j])) return false;
      const float c_ff = std::max(0.0f, src.cap_axis_pf[j] * 1000.0f);
      if (!cap_axis.empty() && c_ff <= cap_axis.back()) return false;
      cap_axis.push_back(c_ff);
    }

    // ABC's SC_Surface bilinear interpolation (sclLib.h) indexes pairs (i, i+1) and (j, j+1),
    // requiring at least 2 strictly increasing points on both axes. Pad singleton 1D/constant
    // NLDM tables by duplicating values along a tiny strictly positive step.
    const bool pad0 = (n0 == 1u);
    const bool pad1 = (n1 == 1u);
    if (pad0) {
      slew_axis.push_back(slew_axis[0] + std::max(1.0f, 0.01f * slew_axis[0]));
    }
    if (pad1) {
      cap_axis.push_back(cap_axis[0] + std::max(1.0f, 0.01f * cap_axis[0]));
    }

    const size_t out_n0 = slew_axis.size();
    const size_t out_n1 = cap_axis.size();
    std::vector<float> flat_vals(out_n0 * out_n1, 0.0f);
    for (size_t i = 0; i < out_n0; ++i) {
      const size_t si = pad0 ? 0u : i;
      for (size_t j = 0; j < out_n1; ++j) {
        const size_t sj = pad1 ? 0u : j;
        const float v_ps = src.values_ps[si * n1 + sj];
        if (!std::isfinite(v_ps)) return false;
        flat_vals[i * out_n1 + j] = v_ps;
      }
    }

    for (float s_ps : slew_axis) {
      abc::Vec_FltPush(&dst->vIndex0, s_ps);
      abc::Vec_IntPush(&dst->vIndex0I, abc::Scl_Flt2Int(s_ps));
    }
    for (float c_ff : cap_axis) {
      abc::Vec_FltPush(&dst->vIndex1, c_ff);
      abc::Vec_IntPush(&dst->vIndex1I, abc::Scl_Flt2Int(c_ff));
    }
    for (size_t i = 0; i < out_n0; ++i) {
      abc::Vec_Flt_t* row_f = abc::Vec_FltAlloc(static_cast<int>(out_n1));
      abc::Vec_Int_t* row_i = abc::Vec_IntAlloc(static_cast<int>(out_n1));
      abc::Vec_PtrPush(&dst->vData, row_f);
      abc::Vec_PtrPush(&dst->vDataI, row_i);
      for (size_t j = 0; j < out_n1; ++j) {
        const float v_ps = flat_vals[i * out_n1 + j];
        abc::Vec_FltPush(row_f, v_ps);
        abc::Vec_IntPush(row_i, abc::Scl_Flt2Int(v_ps));
      }
    }
    return true;
  };

  if (opts.restrict_to_allowed_masters && allowed_set.empty()) {
    abc::Abc_SclLibFree(lib);
    return out;
  }

  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if ((opts.restrict_to_allowed_masters || !allowed_set.empty()) &&
        allowed_set.find(mid) == allowed_set.end()) {
      continue;
    }
    if (!design.isMasterCore(mid)) continue;
    if (opts.respect_dont_use && design.isDontUseMaster(mid)) continue;
    if (slow_vt_mask[mid]) continue;
    if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid) ||
        timing.isMasterThreeState(mid)) {
      continue;
    }
    const std::string mname(design.masterName(mid));
    if (mname.empty()) continue;
    if (opts.exclude_delay_cells && analysis::isDelayCellName(mname)) continue;

    if (!opts.forbid_complex_gates && opts.max_stack_depth > 0 &&
        timing.cmosSeriesStackDepth(mid) > opts.max_stack_depth) {
      continue;
    }

    const auto terms = design.masterTermNames(mid);
    std::string out_term;
    std::vector<ieco::LogicTermToken> rpn;
    int out_cnt = 0;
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
    const std::string formula = rpnToGenlibInfix(rpn);
    if (formula.empty()) continue;

    // CRITICAL: Reject ANY cell with an unreferenced signal pin (e.g. tri-state OE/EN,
    // scan-enable SE, isolation ISO) so ABC SC_Lib never instantiates cells with floating pins!
    std::unordered_set<std::string> ref_ports;
    for (const auto& tok : rpn) {
      if (tok.op == ieco::LogicTermToken::Op::kPort) ref_ports.insert(tok.port_name);
    }
    std::vector<std::string> in_terms;
    bool has_unreferenced_sig_pin = false;
    for (const auto& t : terms) {
      if (t == out_term || isSupplyTerm(t)) continue;
      if (ref_ports.count(t) > 0) {
        in_terms.push_back(t);
      } else {
        has_unreferenced_sig_pin = true;
        break;
      }
    }
    if (has_unreferenced_sig_pin || in_terms.empty() || in_terms.size() > std::min(6u, opts.max_inputs) ||
        in_terms.size() != ref_ports.size()) {
      continue;
    }

    if (opts.forbid_complex_gates && opts.max_stack_depth > 0) {
      const uint32_t stack = timing.cmosSeriesStackDepth(mid);
      if (in_terms.size() >= 5) continue;
      if (in_terms.size() == 4 &&
          (stack >= opts.max_stack_depth || isPositiveUnateRpn(rpn))) {
        continue;
      }
    }

    const auto nldm_arcs = timing.masterNldmArcs(mid, ieco::CornerMode::kLate);
    std::unordered_map<std::string, const ieco::CellArcNldm*> arc_by_in;
    for (const auto& a : nldm_arcs) {
      if (a.out_term == out_term && !arc_by_in.count(a.in_term)) {
        arc_by_in[a.in_term] = &a;
      }
    }
    bool all_arcs_ok = true;
    for (const auto& in_t : in_terms) {
      if (!arc_by_in.count(in_t)) {
        all_arcs_ok = false;
        break;
      }
    }
    if (!all_arcs_ok) continue;

    if (opts.exclude_delay_cells && min_buf_intrinsic_ps > 0.0 && in_terms.size() == 1 &&
        isPositiveUnateRpn(rpn)) {
      const auto* a = arc_by_in[in_terms.front()];
      const double intr = 0.5 * (static_cast<double>(a->cell_rise.values_ps.front()) +
                                 static_cast<double>(a->cell_fall.values_ps.front()));
      if (intr > 2.5 * min_buf_intrinsic_ps) continue;
    }

    // Parse Boolean truth table before allocating SC_Cell so malformed formulas skip cleanly.
    std::vector<char*> var_names;
    var_names.reserve(in_terms.size());
    for (const auto& in_t : in_terms) var_names.push_back(const_cast<char*>(in_t.c_str()));
    abc::Vec_Wrd_t* v_func = abc::Mio_ParseFormulaTruth(
        const_cast<char*>(formula.c_str()), var_names.data(), static_cast<int>(in_terms.size()));
    if (!v_func) continue;

    abc::SC_Cell* sc = abc::Abc_SclCellAlloc();
    sc->Id = abc::SC_LibCellNum(lib);
    sc->pName = strdup(mname.c_str());
    const double phys_area_um2 =
        std::max(1e-4, static_cast<double>(design.masterSize(mid).area()) * inv_dbu2) * area_scale;
    sc->area = static_cast<float>(phys_area_um2);
    sc->areaI = abc::Scl_Flt2Int(sc->area);
    sc->leakage = static_cast<float>(std::max(0.0, timing.cellLeakagePowerW(mid)));
    sc->leakageI = abc::Scl_Flt2Int(sc->leakage);
    sc->drive_strength = 0;
    sc->n_inputs = static_cast<int>(in_terms.size());
    sc->n_outputs = 1;

    for (const auto& in_t : in_terms) {
      abc::SC_Pin* ipin = abc::Abc_SclPinAlloc();
      ipin->dir = abc::sc_dir_Input;
      ipin->pName = strdup(in_t.c_str());
      const float cr_f =
          timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float cf_f =
          timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float cr_ff = (std::isfinite(cr_f) && cr_f > 0.0f) ? (cr_f * 1e15f) : 1.0f;
      const float cf_ff = (std::isfinite(cf_f) && cf_f > 0.0f) ? (cf_f * 1e15f) : cr_ff;
      ipin->rise_cap = cr_ff;
      ipin->fall_cap = cf_ff;
      ipin->cap = 0.5f * (cr_ff + cf_ff);
      ipin->rise_capI = abc::Scl_Flt2Int(cr_ff);
      ipin->fall_capI = abc::Scl_Flt2Int(cf_ff);
      abc::Vec_PtrPush(&sc->vPins, ipin);
    }

    abc::SC_Pin* opin = abc::Abc_SclPinAlloc();
    opin->dir = abc::sc_dir_Output;
    opin->pName = strdup(out_term.c_str());
    const float mcap_f = timing.masterMaxCap(mid, out_term);
    if (std::isfinite(mcap_f) && mcap_f > 0.0f) {
      opin->max_out_cap = static_cast<float>(mcap_f * 1e15);
    }
    const float mslew_s = timing.masterMaxSlew(mid, out_term);
    if (std::isfinite(mslew_s) && mslew_s > 0.0f) {
      opin->max_out_slew = static_cast<float>(mslew_s * 1e12);
    }
    opin->func_text = strdup(formula.c_str());
    abc::Vec_WrdErase(&opin->vFunc);
    opin->vFunc = *v_func;
    ABC_FREE(v_func);

    bool surf_ok = true;
    for (const auto& in_t : in_terms) {
      const ieco::CellArcNldm* arc = arc_by_in[in_t];
      abc::SC_Timings* rts = abc::Abc_SclTimingsAlloc();
      rts->pName = strdup(in_t.c_str());
      abc::Vec_PtrPush(&opin->vRTimings, rts);

      abc::SC_Timing* tt = abc::Abc_SclTimingAlloc();
      tt->related_pin = strdup(in_t.c_str());
      if (arc->sense > 0) tt->tsense = abc::sc_ts_Pos;
      else if (arc->sense < 0) tt->tsense = abc::sc_ts_Neg;
      else tt->tsense = abc::sc_ts_Non;
      abc::Vec_PtrPush(&rts->vTimings, tt);

      if (!populateSurface(&tt->pCellRise, arc->cell_rise) ||
          !populateSurface(&tt->pCellFall, arc->cell_fall) ||
          !populateSurface(&tt->pRiseTrans, arc->rise_trans) ||
          !populateSurface(&tt->pFallTrans, arc->fall_trans)) {
        surf_ok = false;
        break;
      }
    }
    abc::Vec_PtrPush(&sc->vPins, opin);
    if (!surf_ok) {
      abc::Abc_SclCellFree(sc);
      continue;
    }
    abc::Vec_PtrPush(&lib->vCells, sc);
  }

  const int n_cells = abc::SC_LibCellNum(lib);
  if (n_cells <= 0) {
    abc::Abc_SclLibFree(lib);
    return out;
  }
  abc::Abc_SclLibNormalize(lib);
  abc::Abc_SclHashCells(lib);
  abc::Abc_SclLinkCells(lib);

  out.scl_lib = lib;
  out.cell_count = static_cast<uint32_t>(n_cells);
  return out;
#endif
}

}  // namespace ecc_placeopt::abc_bridge
