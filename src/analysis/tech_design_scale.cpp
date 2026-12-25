// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/analysis/tech_design_scale.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace ecc_placeopt::analysis {

namespace {

double medianOf(std::vector<double>& vals) {
  if (vals.empty()) return 0.0;
  const size_t mid = vals.size() / 2;
  std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
  return vals[mid];
}

std::string toUpper(std::string_view sv) {
  std::string out(sv);
  for (char& ch : out) {
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  return out;
}

}  // namespace

std::optional<LefLayerRc> lefLayerRc(double width_microns, double resistance_per_square,
                                     double area_cap_pf_per_square_micron,
                                     double edge_cap_pf_per_micron) {
  if (!std::isfinite(width_microns) || width_microns <= 0.0 ||
      !std::isfinite(resistance_per_square) || resistance_per_square < 0.0 ||
      !std::isfinite(area_cap_pf_per_square_micron) || area_cap_pf_per_square_micron < 0.0 ||
      !std::isfinite(edge_cap_pf_per_micron) || edge_cap_pf_per_micron < 0.0) {
    return std::nullopt;
  }
  const double resistance = (resistance_per_square / width_microns) * 1e6;
  const double capacitance =
      (width_microns * area_cap_pf_per_square_micron + 2.0 * edge_cap_pf_per_micron) * 1e-6;
  if (!std::isfinite(resistance) || !std::isfinite(capacitance)) {
    return std::nullopt;
  }
  return LefLayerRc{resistance, capacitance};
}

LefLayerRc fillMissingLayerRc(LefLayerRc configured, LefLayerRc lef) {
  if (configured.resistance_per_meter == 0.0) {
    configured.resistance_per_meter = lef.resistance_per_meter;
  }
  if (configured.capacitance_per_meter == 0.0) {
    configured.capacitance_per_meter = lef.capacitance_per_meter;
  }
  return configured;
}

bool isDelayCellName(std::string_view name) {
  const std::string up = toUpper(name);
  return up.find("DLY") != std::string::npos || up.find("DELAY") != std::string::npos ||
         up.find("DEL_") != std::string::npos || up.rfind("DEL", 0) == 0;
}

TechDesignScale TechDesignScale::calibrate(const ieco::DesignView& design,
                                           const ieco::TimingView& timing) {
  TechDesignScale scale;
  if (!design.isAttached()) return scale;

  scale.dbu_per_micron = std::max(1, design.dbuPerMicron());

  // 1. Standard-cell row height in DBU from placement rows or core masters.
  std::vector<double> row_heights;
  for (const auto& row : design.rows()) {
    if (row.site_h > 0) row_heights.push_back(static_cast<double>(row.site_h));
  }
  if (row_heights.empty()) {
    const uint32_t nm = design.numMasters();
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (design.isMasterCore(mid) && design.masterSize(mid).h > 0) {
        row_heights.push_back(static_cast<double>(design.masterSize(mid).h));
      }
    }
  }
  if (!row_heights.empty()) {
    scale.row_h_dbu = std::max(1, static_cast<int>(std::lround(medianOf(row_heights))));
  } else if (design.rowHeightDbu() > 0) {
    scale.row_h_dbu = design.rowHeightDbu();
  } else {
    scale.row_h_dbu = scale.dbu_per_micron;
  }

  // 2. Minimum positive SDC clock period (seconds).
  if (timing.isAttached()) {
    const float cp = timing.primaryClockPeriod();
    scale.clk_period = (std::isfinite(cp) && cp > 0.0f) ? cp : 0.0f;
  }

  // 3. Electrical anchors & self-consistent FO4 calibration from Liberty.
  std::vector<double> cell_caps;
  std::vector<double> cell_res;
  std::vector<double> cell_mcaps;
  std::vector<double> buf_caps;
  std::vector<double> buf_res;
  std::vector<double> buf_mcaps;
  std::vector<double> fo4_delays;
  std::vector<double> fo4_slews;

  auto findSingleIoTerms = [&](ieco::MasterId mid, std::string& in_term,
                               std::string& out_term) -> bool {
    in_term.clear();
    out_term.clear();
    const auto terms = design.masterTermNames(mid);
    // Use predictCellArc probe across term pairs to identify single-input / single-output
    // signal ports cleanly without needing raw iDB term directions.
    std::vector<std::string> candidates;
    for (const auto& t : terms) {
      const std::string ut = toUpper(t);
      if (ut == "VDD" || ut == "VSS" || ut == "VPWR" || ut == "VGND" || ut == "VNB" ||
          ut == "VPB" || ut == "VDDG" || ut == "VSSG") {
        continue;
      }
      candidates.push_back(t);
    }
    for (const auto& a : candidates) {
      for (const auto& b : candidates) {
        if (a == b) continue;
        const auto p = timing.predictCellArc(mid, a, b, 1e-15f, 10e-12f,
                                             ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        if (p.valid) {
          in_term = a;
          out_term = b;
          return true;
        }
      }
    }
    return false;
  };

  auto measureRepeaterFo4 = [&](ieco::MasterId mid) {
    if (!timing.isAttached() || isDelayCellName(design.masterName(mid))) return;
    std::string in_t, out_t;
    if (!findSingleIoTerms(mid, in_t, out_t)) return;
    const float cin_r = timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float cin_f = timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    const float cin = std::max(cin_r, cin_f);
    if (!std::isfinite(cin) || cin <= 0.0f) return;

    buf_caps.push_back(static_cast<double>(cin));
    const float r = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
    if (std::isfinite(r) && r > 0.0f) buf_res.push_back(static_cast<double>(r));
    const float mcap = timing.masterMaxCap(mid, out_t);
    if (std::isfinite(mcap) && mcap > 0.0f) buf_mcaps.push_back(static_cast<double>(mcap));

    auto evalPair = [&](float cap_f, float in_slew_s) -> std::pair<float, float> {
      const auto pr = timing.predictCellArc(mid, in_t, out_t, cap_f, in_slew_s,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto pf = timing.predictCellArc(mid, in_t, out_t, cap_f, in_slew_s,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      float d = -1.0f;
      float s = -1.0f;
      if (pr.valid) {
        d = std::max(d, pr.delay_s);
        s = std::max(s, pr.slew_s);
      }
      if (pf.valid) {
        d = std::max(d, pf.delay_s);
        s = std::max(s, pf.slew_s);
      }
      return {d, s};
    };

    float in_slew = 0.0f;
    for (int iter = 0; iter < 3; ++iter) {
      const auto [d, ns] = evalPair(4.5f * cin, in_slew);
      (void)d;
      if (!std::isfinite(ns) || ns <= 0.0f) {
        if (iter == 0 && scale.clk_period > 0.0f) {
          in_slew = 0.05f * scale.clk_period;
          continue;
        }
        break;
      }
      in_slew = ns;
    }
    const auto [d_conv, s_conv] = evalPair(4.5f * cin, in_slew);
    if (std::isfinite(d_conv) && d_conv > 0.0f) fo4_delays.push_back(static_cast<double>(d_conv));
    if (std::isfinite(s_conv) && s_conv > 0.0f) fo4_slews.push_back(static_cast<double>(s_conv));
  };

  if (timing.isAttached()) {
    const uint32_t nm = design.numMasters();
    std::vector<ieco::MasterId> buffers;
    std::vector<ieco::MasterId> inverters;
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid) || design.isDontUseMaster(mid)) continue;
      if (isDelayCellName(design.masterName(mid))) continue;
      if (timing.isMasterClockGating(mid)) continue;

      const float r = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
      if (std::isfinite(r) && r > 0.0f) cell_res.push_back(static_cast<double>(r));
      const float mcap = timing.masterMaxCap(mid);
      if (std::isfinite(mcap) && mcap > 0.0f) cell_mcaps.push_back(static_cast<double>(mcap));
      for (const auto& t : design.masterTermNames(mid)) {
        const float c = timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        if (std::isfinite(c) && c > 0.0f) cell_caps.push_back(static_cast<double>(c));
      }
      if (timing.isMasterBuffer(mid)) {
        buffers.push_back(mid);
      } else if (timing.isMasterInverter(mid)) {
        inverters.push_back(mid);
      }
    }

    for (ieco::MasterId mid : buffers) measureRepeaterFo4(mid);
    if (fo4_delays.empty()) {
      for (ieco::MasterId mid : inverters) measureRepeaterFo4(mid);
    }
  }

  scale.c_typ = static_cast<float>(!cell_caps.empty() ? medianOf(cell_caps) : medianOf(buf_caps));
  scale.c_buf_typ =
      static_cast<float>(!buf_caps.empty() ? medianOf(buf_caps) : static_cast<double>(scale.c_typ));
  scale.r_typ = static_cast<float>(!buf_res.empty() ? medianOf(buf_res) : medianOf(cell_res));
  scale.max_cap_typ =
      static_cast<float>(!buf_mcaps.empty() ? medianOf(buf_mcaps) : medianOf(cell_mcaps));

  if (!fo4_delays.empty()) {
    scale.d_fo4 = static_cast<float>(medianOf(fo4_delays));
  } else if (scale.r_typ > 0.0f && scale.c_buf_typ > 0.0f) {
    scale.d_fo4 = 4.0f * scale.r_typ * scale.c_buf_typ;
  } else if (scale.clk_period > 0.0f) {
    scale.d_fo4 = 0.02f * scale.clk_period;
  } else {
    scale.d_fo4 = 1.0e-11f;
  }
  scale.slew_typ = !fo4_slews.empty() ? static_cast<float>(medianOf(fo4_slews)) : scale.d_fo4;

  // 4. Typical movable core cell area (DBU^2) and leakage (W).
  std::vector<double> inst_areas;
  std::vector<double> inst_leaks;
  const uint32_t ni = design.numInstSlots();
  const uint32_t stride = (ni > 4096u) ? (ni / 2048u) : 1u;
  inst_areas.reserve(std::min<uint32_t>(ni, 2048u));
  inst_leaks.reserve(std::min<uint32_t>(ni, 2048u));
  for (uint32_t iid = 0; iid < ni; iid += stride) {
    if (!design.isInstAlive(iid) || design.isInstFixed(iid)) continue;
    const ieco::MasterId mid = design.instMaster(iid);
    if (!design.isMasterCore(mid)) continue;
    const double a = static_cast<double>(design.masterSize(mid).area());
    if (a > 0.0) inst_areas.push_back(a);
    if (timing.isAttached()) {
      const double lk = timing.cellLeakagePowerW(mid);
      if (std::isfinite(lk) && lk > 0.0) inst_leaks.push_back(lk);
    }
  }
  if (inst_areas.empty() || inst_leaks.empty()) {
    const bool need_a = inst_areas.empty();
    const bool need_l = inst_leaks.empty();
    const uint32_t nm = design.numMasters();
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid)) continue;
      if (need_a) {
        const double a = static_cast<double>(design.masterSize(mid).area());
        if (a > 0.0) inst_areas.push_back(a);
      }
      if (need_l && timing.isAttached()) {
        const double lk = timing.cellLeakagePowerW(mid);
        if (std::isfinite(lk) && lk > 0.0) inst_leaks.push_back(lk);
      }
    }
  }
  if (!inst_areas.empty()) scale.a_typ_dbu2 = std::max(1.0, medianOf(inst_areas));
  if (!inst_leaks.empty()) scale.l_typ_w = std::max(1e-18, medianOf(inst_leaks));

  // 5. Reference interconnect RC over 20 * row_h from LEF routing layers.
  double max_c_per_m = 0.0;
  std::vector<double> layer_r_per_m;
  const double dbu_um = static_cast<double>(scale.dbu_per_micron);
  for (const auto& rl : design.routingLayers()) {
    const double w_um = (rl.width_dbu > 0) ? (static_cast<double>(rl.width_dbu) / dbu_um) : 0.0;
    const auto rc = lefLayerRc(w_um, rl.res_per_sq_ohm, rl.area_cap_pf_per_um2,
                               rl.edge_cap_pf_per_um);
    if (rc) {
      if (rc->capacitance_per_meter > 0.0) {
        max_c_per_m = std::max(max_c_per_m, rc->capacitance_per_meter);
      }
      if (rc->resistance_per_meter > 0.0) {
        layer_r_per_m.push_back(rc->resistance_per_meter);
      }
    }
  }
  const double ref_len_m = 20.0 * static_cast<double>(scale.row_h_dbu) * 1.0e-6 / dbu_um;
  if (max_c_per_m > 0.0 && ref_len_m > 0.0) {
    scale.c_wire_base = static_cast<float>(ref_len_m * max_c_per_m);
  } else {
    scale.c_wire_base = 5.0f * scale.c_typ;
  }
  if (!layer_r_per_m.empty() && ref_len_m > 0.0) {
    scale.r_wire_base = static_cast<float>(ref_len_m * medianOf(layer_r_per_m));
  }

  return scale;
}

}  // namespace ecc_placeopt::analysis
