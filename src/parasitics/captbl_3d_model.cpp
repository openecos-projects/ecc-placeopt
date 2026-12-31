// SPDX-License-Identifier: MIT
#include "ecc_placeopt/parasitics/captbl_3d_model.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace ecc_placeopt::parasitics {

namespace {

constexpr double kFfPerUmToFPerM = 1e-9;  // 1 fF / 1 um = 1e-15 F / 1e-6 m = 1e-9 F/m

std::string trim(std::string_view sv) {
  size_t b = 0;
  while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  size_t e = sv.size();
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return std::string(sv.substr(b, e - b));
}

std::string toUpperAscii(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return out;
}

int32_t parseTrailingMetalNumber(std::string_view name) {
  if (name.empty()) return -1;
  size_t i = name.size();
  while (i > 0 && std::isdigit(static_cast<unsigned char>(name[i - 1]))) --i;
  if (i == name.size() || i == 0) return -1;
  // Require a metal-like prefix (M, MET, METAL, etc.) — reject pure punctuation or via tokens.
  const std::string prefix = toUpperAscii(name.substr(0, i));
  if (prefix != "M" && prefix != "MET" && prefix != "METAL" && prefix != "ME" && prefix != "ML") {
    return -1;
  }
  try {
    return std::stoi(std::string(name.substr(i)));
  } catch (...) {
    return -1;
  }
}

std::vector<std::string> splitWhitespace(std::string_view sv) {
  std::vector<std::string> toks;
  size_t i = 0;
  while (i < sv.size()) {
    while (i < sv.size() && std::isspace(static_cast<unsigned char>(sv[i]))) ++i;
    if (i >= sv.size()) break;
    const size_t start = i;
    while (i < sv.size() && !std::isspace(static_cast<unsigned char>(sv[i]))) ++i;
    toks.emplace_back(sv.substr(start, i - start));
  }
  return toks;
}

bool parseDouble(std::string_view s, double& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::string tmp(s);
  out = std::strtod(tmp.c_str(), &end);
  return end != tmp.c_str() && *end == '\0' && std::isfinite(out);
}

bool parseSpaceOrInf(std::string_view s, double& out) {
  const std::string u = toUpperAscii(s);
  if (u == "INF" || u == "+INF" || u == "INFINITY") {
    out = std::numeric_limits<double>::infinity();
    return true;
  }
  return parseDouble(s, out) && out > 0.0;
}

bool parsePlateConfig(std::string_view s, PlateConfig& out) {
  const std::string u = toUpperAscii(s);
  if (u == "OPEN") {
    out = PlateConfig::kOpen;
    return true;
  }
  if (u == "BELOW") {
    out = PlateConfig::kBelow;
    return true;
  }
  if (u == "ABOVE") {
    out = PlateConfig::kAbove;
    return true;
  }
  if (u == "BOTH") {
    out = PlateConfig::kBoth;
    return true;
  }
  return false;
}

// Evaluate total capacitance (fF/um) for an OPEN_CAPTAB plate table at arbitrary (width_um, space_um).
// `rows` must be sorted by (width_um, space_um), with optional +inf row last per width group.
double interpOpenPlateTotalCap(const std::vector<OpenCapRow>& rows, double width_um,
                               double space_um) {
  if (rows.empty()) return 0.0;

  struct WidthSlice {
    double width_um = 0.0;
    size_t begin = 0;
    size_t end = 0;
  };
  std::vector<WidthSlice> slices;
  for (size_t i = 0; i < rows.size();) {
    const double w = rows[i].width_um;
    size_t j = i + 1;
    while (j < rows.size() && std::abs(rows[j].width_um - w) <= 1e-6 * std::max(1.0, w)) {
      ++j;
    }
    slices.push_back({w, i, j});
    i = j;
  }

  auto evalSlice = [&](const WidthSlice& sl, double s_um) -> double {
    if (sl.begin >= sl.end) return 0.0;
    // Separate finite spacing rows from optional trailing +inf row.
    size_t fin_end = sl.end;
    bool has_inf = false;
    double c_inf = 0.0;
    while (fin_end > sl.begin && std::isinf(rows[fin_end - 1].space_um)) {
      has_inf = true;
      c_inf = rows[fin_end - 1].cTotalFfPerUm();
      --fin_end;
    }
    if (std::isinf(s_um)) {
      return has_inf ? c_inf : rows[sl.end - 1].cTotalFfPerUm();
    }
    if (fin_end == sl.begin) return c_inf;
    if (s_um <= rows[sl.begin].space_um) return rows[sl.begin].cTotalFfPerUm();
    if (s_um >= rows[fin_end - 1].space_um) {
      const double c_last = rows[fin_end - 1].cTotalFfPerUm();
      if (!has_inf) return c_last;
      const double s_last = rows[fin_end - 1].space_um;
      // Smooth physical 1/s decay from largest finite spacing s_last toward isolated +inf.
      const double t = std::clamp(1.0 - s_last / std::max(s_um, s_last), 0.0, 1.0);
      return c_last + t * (c_inf - c_last);
    }
    for (size_t k = sl.begin + 1; k < fin_end; ++k) {
      if (s_um <= rows[k].space_um) {
        const double ds = rows[k].space_um - rows[k - 1].space_um;
        const double t = (ds > 1e-12) ? ((s_um - rows[k - 1].space_um) / ds) : 0.0;
        const double c0 = rows[k - 1].cTotalFfPerUm();
        const double c1 = rows[k].cTotalFfPerUm();
        return c0 + t * (c1 - c0);
      }
    }
    return rows[fin_end - 1].cTotalFfPerUm();
  };

  if (slices.size() == 1 || !(width_um > 0.0)) {
    return evalSlice(slices.front(), space_um);
  }
  if (width_um <= slices.front().width_um) {
    const double c0 = evalSlice(slices[0], space_um);
    if (std::abs(width_um - slices[0].width_um) <= 1e-6 * std::max(1.0, slices[0].width_um)) {
      return c0;
    }
    const double c1 = evalSlice(slices[1], space_um);
    const double dw = slices[1].width_um - slices[0].width_um;
    const double slope = (dw > 1e-12) ? std::max(0.0, (c1 - c0) / dw) : 0.0;
    return std::max(0.25 * c0, c0 - slope * (slices[0].width_um - width_um));
  }
  for (size_t k = 1; k < slices.size(); ++k) {
    if (width_um <= slices[k].width_um) {
      const double dw = slices[k].width_um - slices[k - 1].width_um;
      const double t = (dw > 1e-12) ? ((width_um - slices[k - 1].width_um) / dw) : 0.0;
      const double c0 = evalSlice(slices[k - 1], space_um);
      const double c1 = evalSlice(slices[k], space_um);
      return c0 + t * (c1 - c0);
    }
  }
  // Linear area-capacitance extrapolation above the widest tabulated width.
  const auto& s_prev = slices[slices.size() - 2];
  const auto& s_last = slices.back();
  const double c_prev = evalSlice(s_prev, space_um);
  const double c_last = evalSlice(s_last, space_um);
  const double dw = s_last.width_um - s_prev.width_um;
  const double slope = (dw > 1e-12) ? std::max(0.0, (c_last - c_prev) / dw) : 0.0;
  return c_last + slope * (width_um - s_last.width_um);
}

std::string stripComment(std::string_view line) {
  const size_t hash = line.find('#');
  if (hash != std::string_view::npos) line = line.substr(0, hash);
  return trim(line);
}

bool detectOpenCapTabFormat(std::string_view content, std::string* version_out,
                            bool* has_version_token_out = nullptr) {
  size_t pos = 0;
  while (pos < content.size()) {
    size_t nl = content.find('\n', pos);
    if (nl == std::string_view::npos) nl = content.size();
    const std::string line = stripComment(content.substr(pos, nl - pos));
    pos = (nl < content.size()) ? (nl + 1) : content.size();
    if (line.empty()) continue;
    const auto toks = splitWhitespace(line);
    if (toks.empty()) continue;
    const std::string k0 = toUpperAscii(toks[0]);
    if (k0 == "FORMAT" && toks.size() >= 2 && toUpperAscii(toks[1]) == "OPEN_CAPTAB") {
      if (has_version_token_out) *has_version_token_out = (toks.size() >= 3);
      if (version_out && toks.size() >= 3) *version_out = toks[2];
      return true;
    }
    if (k0 == "PROCESS_VARIATION" || k0 == "BASIC_CAP_TABLE" || k0 == "VERSIONNUMBER") {
      return false;
    }
  }
  return false;
}

int32_t locateEdgeBin(const std::vector<int32_t>& edges, int32_t coord) {
  const int32_t n = static_cast<int32_t>(edges.size()) - 1;
  if (n <= 0) return 0;
  auto it = std::upper_bound(edges.begin(), edges.end(), coord);
  int32_t idx = static_cast<int32_t>(it - edges.begin()) - 1;
  return std::clamp(idx, 0, n - 1);
}

}  // namespace

// ============================================================================
// Grid3DUtil
// ============================================================================

int32_t Grid3DUtil::locateX(int32_t x_dbu) const { return locateEdgeBin(x_edges_dbu, x_dbu); }

int32_t Grid3DUtil::locateY(int32_t y_dbu) const { return locateEdgeBin(y_edges_dbu, y_dbu); }

float Grid3DUtil::at(int32_t layer, int32_t gy, int32_t gx) const {
  if (empty()) return 0.0f;
  const int32_t l = std::clamp(layer, 0, num_layers - 1);
  const int32_t y = std::clamp(gy, 0, ny - 1);
  const int32_t x = std::clamp(gx, 0, nx - 1);
  const size_t idx =
      (static_cast<size_t>(l) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
          static_cast<size_t>(nx) +
      static_cast<size_t>(x);
  return util[idx];
}

float& Grid3DUtil::at(int32_t layer, int32_t gy, int32_t gx) {
  const int32_t l = std::clamp(layer, 0, num_layers - 1);
  const int32_t y = std::clamp(gy, 0, ny - 1);
  const int32_t x = std::clamp(gx, 0, nx - 1);
  const size_t idx =
      (static_cast<size_t>(l) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
          static_cast<size_t>(nx) +
      static_cast<size_t>(x);
  return util[idx];
}

Grid3DUtil Grid3DUtil::makeUniform(int32_t num_layers, int32_t x0_dbu, int32_t y0_dbu,
                                   int32_t x1_dbu, int32_t y1_dbu, int32_t nx, int32_t ny,
                                   float fill) {
  Grid3DUtil g;
  if (num_layers <= 0 || nx <= 0 || ny <= 0 || x1_dbu <= x0_dbu || y1_dbu <= y0_dbu) {
    return g;
  }
  g.num_layers = num_layers;
  g.nx = nx;
  g.ny = ny;
  g.x_edges_dbu.resize(static_cast<size_t>(nx) + 1);
  g.y_edges_dbu.resize(static_cast<size_t>(ny) + 1);
  const int64_t dx = static_cast<int64_t>(x1_dbu) - static_cast<int64_t>(x0_dbu);
  const int64_t dy = static_cast<int64_t>(y1_dbu) - static_cast<int64_t>(y0_dbu);
  for (int32_t i = 0; i <= nx; ++i) {
    g.x_edges_dbu[static_cast<size_t>(i)] =
        static_cast<int32_t>(x0_dbu + (dx * static_cast<int64_t>(i)) / nx);
  }
  for (int32_t j = 0; j <= ny; ++j) {
    g.y_edges_dbu[static_cast<size_t>(j)] =
        static_cast<int32_t>(y0_dbu + (dy * static_cast<int64_t>(j)) / ny);
  }
  g.util.assign(static_cast<size_t>(num_layers) * static_cast<size_t>(ny) * static_cast<size_t>(nx),
                fill);
  return g;
}

// ============================================================================
// CapTable3DModel
// ============================================================================

void CapTable3DModel::clear() {
  loaded_ = false;
  format_ = CapTableFormat::kUnknown;
  is_versionless_open_captab_ = false;
  has_strict_nine_col_open_captab_ = false;
  nominal_temperature_c_ = 25.0;
  raw_layers_.clear();
  raw_vias_.clear();
  bound_layers_.clear();
  via_res_step_ohm_.clear();
  via_cap_step_ff_.clear();
  via_step_raw_idx_.clear();
  dual_area_floor_ = 0.13;
  open_area_floor_ = 0.22;
  dual_frg_floor_ = 0.70;
  open_frg_floor_ = 0.84;
  util_grid_ = {};
  c_sig_f_per_m_.clear();
  c_clk_f_per_m_.clear();
}

bool CapTable3DModel::loadFromFile(const std::filesystem::path& captbl_path, std::string* err) {
  std::ifstream ifs(captbl_path);
  if (!ifs.is_open()) {
    if (err) *err = "failed to open captbl file: " + captbl_path.string();
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return parseFromString(oss.str(), err);
}

bool CapTable3DModel::parseFromString(std::string_view content, std::string* err) {
  clear();
  std::string open_ver;
  bool has_ver_token = false;
  if (detectOpenCapTabFormat(content, &open_ver, &has_ver_token)) {
    if (!open_ver.empty()) {
      const size_t dot = open_ver.find('.');
      const std::string major = (dot == std::string::npos) ? open_ver : open_ver.substr(0, dot);
      if (major != "1") {
        if (err) *err = "unsupported OPEN_CAPTAB major version: " + open_ver;
        return false;
      }
    }
    const bool ok = parseOpenCapTab(content, err);
    if (ok) {
      is_versionless_open_captab_ = !has_ver_token;
    }
    return ok;
  }
  return parseLegacyCapTbl(content, err);
}

bool CapTable3DModel::parseOpenCapTab(std::string_view content, std::string* err) {
  enum class Section : uint8_t { kHeader = 0, kLayerRc, kPreRouteCapTable };
  Section sec = Section::kHeader;
  double nom_temp_c = 25.0;
  bool has_process = false;
  size_t parsed_metal_rows = 0;
  bool all_metals_nine_col = true;
  bool all_vias_full_cols = true;
  bool strict_layer_refs = true;
  std::unordered_map<std::string, size_t> declared_metals;

  std::unordered_map<std::string, size_t> name_to_raw_idx;
  auto getOrAddLayer = [&](const std::string& raw_name) -> size_t {
    const std::string key = toUpperAscii(raw_name);
    auto it = name_to_raw_idx.find(key);
    if (it != name_to_raw_idx.end()) return it->second;
    const size_t idx = raw_layers_.size();
    CapTableLayerData ld;
    ld.name = raw_name;
    ld.metal_number = parseTrailingMetalNumber(raw_name);
    ld.sheet_res.nominal_temperature_c = nom_temp_c;
    raw_layers_.push_back(std::move(ld));
    name_to_raw_idx.emplace(key, idx);
    return idx;
  };

  int32_t cur_cap_layer_idx = -1;
  size_t pos = 0;
  while (pos < content.size()) {
    size_t nl = content.find('\n', pos);
    if (nl == std::string_view::npos) nl = content.size();
    const std::string line = stripComment(content.substr(pos, nl - pos));
    pos = (nl < content.size()) ? (nl + 1) : content.size();
    if (line.empty()) continue;

    const auto toks = splitWhitespace(line);
    if (toks.empty()) continue;
    const std::string k0 = toUpperAscii(toks[0]);

    if (k0 == "BEGIN" && toks.size() >= 2) {
      const std::string blk = toUpperAscii(toks[1]);
      if (blk == "LAYER_RC") {
        sec = Section::kLayerRc;
      } else if (blk == "PREROUTE_CAP_TABLE") {
        sec = Section::kPreRouteCapTable;
        cur_cap_layer_idx = -1;
      }
      continue;
    }
    if (k0 == "END") {
      if (toks.size() >= 2) {
        const std::string blk = toUpperAscii(toks[1]);
        if (blk == "LAYER" && sec == Section::kPreRouteCapTable) {
          cur_cap_layer_idx = -1;
          continue;
        }
        if (blk == "LAYER_RC" || blk == "PREROUTE_CAP_TABLE") {
          sec = Section::kHeader;
          cur_cap_layer_idx = -1;
          continue;
        }
      } else if (sec == Section::kPreRouteCapTable && cur_cap_layer_idx >= 0) {
        cur_cap_layer_idx = -1;
        continue;
      }
      continue;
    }

    if (sec == Section::kHeader) {
      double val = 0.0;
      if (k0 == "PROCESS" && toks.size() == 2 && !toks[1].empty()) {
        has_process = true;
      } else if ((k0 == "TEMP_C" || k0 == "NOMINAL_TEMPERATURE" || k0 == "TEMPERATURE_C") &&
                 toks.size() >= 2 && parseDouble(toks[1], val)) {
        nom_temp_c = val;
        nominal_temperature_c_ = val;
        if (k0 != "TEMP_C" || toks.size() != 2) strict_layer_refs = false;
      } else if (k0 != "FORMAT") {
        strict_layer_refs = false;
      }
      continue;
    }

    if (sec == Section::kLayerRc) {
      if (k0 == "METAL" && toks.size() >= 7) {
        // METAL name min_w min_s gap_below gap_above r_sheet [crt1 [crt2 [r_etch_um]]]
        const size_t idx = getOrAddLayer(toks[1]);
        declared_metals.emplace(toUpperAscii(toks[1]), idx);
        ++parsed_metal_rows;
        auto& ld = raw_layers_[idx];
        ld.sheet_res.nominal_temperature_c = nom_temp_c;
        double v = 0.0;
        if (parseDouble(toks[2], v) && v > 0.0) ld.min_width_um = v;
        if (parseDouble(toks[3], v) && v > 0.0) ld.min_space_um = v;
        if (toUpperAscii(toks[4]) != "OPEN" && parseDouble(toks[4], v) && v > 0.0) {
          ld.h_gap_below_um = v;
        }
        if (toUpperAscii(toks[5]) == "OPEN") {
          ld.h_gap_above_um = 0.0;
          ld.is_top_open_plate = true;
        } else if (parseDouble(toks[5], v) && v > 0.0) {
          ld.h_gap_above_um = v;
        }
        if (parseDouble(toks[6], v) && v >= 0.0) {
          ld.sheet_res_ohm_per_sq = v;
          ld.sheet_res.resistance_ohm_per_sq = v;
        }
        if (toks.size() >= 8 && parseDouble(toks[7], v)) {
          ld.sheet_res.thermal_c1_per_c = v;
        }
        if (toks.size() >= 9 && parseDouble(toks[8], v)) {
          ld.sheet_res.thermal_c2_per_c2 = v;
        }
        if (toks.size() == 10) {
          if (!parseDouble(toks[9], v) || !(ld.min_width_um > 0.0) ||
              !(ld.min_width_um - 2.0 * v > 0.0)) {
            if (err) *err = "OPEN_CAPTAB invalid METAL r_etch value on layer " + ld.name;
            clear();
            return false;
          }
          ld.r_etch_um = v;
        } else {
          all_metals_nine_col = false;
        }
      } else if (k0 == "VIA" && toks.size() >= 5) {
        // VIA name from to r_via [c_via [crt1 [crt2]]]
        if (toks.size() != 8) all_vias_full_cols = false;
        CapTableViaData via;
        via.name = toks[1];
        via.bottom_layer = toks[2];
        via.top_layer = toks[3];
        via.nominal_temperature_c = nom_temp_c;
        double v = 0.0;
        if (parseDouble(toks[4], v) && v >= 0.0) via.resistance_ohm = v;
        if (toks.size() >= 6 && parseDouble(toks[5], v) && v >= 0.0) via.capacitance_ff = v;
        if (toks.size() >= 7 && parseDouble(toks[6], v)) via.thermal_c1_per_c = v;
        if (toks.size() >= 8 && parseDouble(toks[7], v)) via.thermal_c2_per_c2 = v;
        raw_vias_.push_back(std::move(via));
      } else {
        strict_layer_refs = false;
      }
      continue;
    }

    if (sec == Section::kPreRouteCapTable) {
      if (k0 == "LAYER" && toks.size() >= 2) {
        if (declared_metals.find(toUpperAscii(toks[1])) == declared_metals.end()) {
          strict_layer_refs = false;
        }
        cur_cap_layer_idx = static_cast<int32_t>(getOrAddLayer(toks[1]));
        continue;
      }
      if (cur_cap_layer_idx < 0) continue;
      PlateConfig pc = PlateConfig::kOpen;
      if (toks.size() >= 7 && parsePlateConfig(toks[0], pc)) {
        if (toks.size() != 7) strict_layer_refs = false;
        OpenCapRow r;
        if (parseDouble(toks[1], r.width_um) && r.width_um > 0.0 &&
            parseSpaceOrInf(toks[2], r.space_um) &&
            parseDouble(toks[3], r.c_ground_ff_per_um) && r.c_ground_ff_per_um >= 0.0 &&
            parseDouble(toks[4], r.c_below_ff_per_um) && r.c_below_ff_per_um >= 0.0 &&
            parseDouble(toks[5], r.c_above_ff_per_um) && r.c_above_ff_per_um >= 0.0 &&
            parseDouble(toks[6], r.c_lateral_ff_per_um) && r.c_lateral_ff_per_um >= 0.0) {
          raw_layers_[static_cast<size_t>(cur_cap_layer_idx)]
              .plate_rows[static_cast<size_t>(pc)]
              .push_back(r);
        }
      }
    }
  }

  // Canonicalize each layer's 4-plate tables and derive standard 5-tier & Carea/Cfrg/Cc summaries.
  size_t layers_with_caps = 0;
  for (auto& ld : raw_layers_) {
    ld.sheet_res.nominal_temperature_c = nom_temp_c;
    bool any_plate = false;
    for (auto& prow : ld.plate_rows) {
      if (prow.empty()) continue;
      any_plate = true;
      std::sort(prow.begin(), prow.end(), [](const OpenCapRow& a, const OpenCapRow& b) {
        if (a.width_um != b.width_um) return a.width_um < b.width_um;
        return a.space_um < b.space_um;
      });
    }
    if (!any_plate) continue;
    ld.has_plate_tables = true;

    const bool has_both = !ld.plate_rows[static_cast<size_t>(PlateConfig::kBoth)].empty();
    const bool has_below = !ld.plate_rows[static_cast<size_t>(PlateConfig::kBelow)].empty();
    const bool has_above = !ld.plate_rows[static_cast<size_t>(PlateConfig::kAbove)].empty();
    if (!has_both && !has_above) {
      ld.is_top_open_plate = true;
    }

    const PlateConfig ref_pc = has_both
                                   ? PlateConfig::kBoth
                                   : (has_below ? PlateConfig::kBelow
                                                : (has_above ? PlateConfig::kAbove
                                                             : PlateConfig::kOpen));
    const auto& ref_rows = ld.plate_rows[static_cast<size_t>(ref_pc)];
    const double min_w = ref_rows.front().width_um;
    if (ld.min_width_um <= 0.0) ld.min_width_um = min_w;

    std::vector<OpenCapRow> mw_rows;
    for (const auto& r : ref_rows) {
      if (std::abs(r.width_um - min_w) <= 1e-6 * std::max(1.0, min_w)) {
        mw_rows.push_back(r);
      }
    }
    if (mw_rows.empty()) continue;

    // Derive parallel-plate area capacitance density d(c_vert)/d(width) from multi-width rows
    // at the tightest spacing (constant fringe across width -> linear slope is exact Carea/um).
    const double s0 = mw_rows.front().space_um;
    const double cvert0 = mw_rows.front().cVertFfPerUm();
    double carea_min_w = 0.5 * cvert0;
    for (const auto& r : ref_rows) {
      if (r.width_um > min_w * (1.0 + 1e-4) &&
          ((std::isinf(s0) && std::isinf(r.space_um)) ||
           (!std::isinf(s0) && !std::isinf(r.space_um) &&
            std::abs(r.space_um - s0) <= 1e-5 * std::max(1.0, s0)))) {
        const double slope = (r.cVertFfPerUm() - cvert0) / (r.width_um - min_w);
        if (std::isfinite(slope) && slope >= 0.0) {
          carea_min_w = std::clamp(slope * min_w, 0.0, cvert0);
          break;
        }
      }
    }
    ld.min_w_carea_ff_per_um = carea_min_w;

    // Determine largest finite spacing so an isolated ("inf") row gets a finite sentinel in min_w_rows.
    double max_fin_space = 0.0;
    double first_fin_space = 0.0;
    for (const auto& r : mw_rows) {
      if (!std::isinf(r.space_um)) {
        if (first_fin_space <= 0.0) first_fin_space = r.space_um;
        max_fin_space = std::max(max_fin_space, r.space_um);
      }
    }
    if (ld.min_space_um <= 0.0) {
      ld.min_space_um = (first_fin_space > 0.0) ? first_fin_space : ld.min_width_um;
    }
    const double iso_sentinel =
        std::max(10.0 * ld.min_space_um, 2.0 * std::max(max_fin_space, ld.min_space_um));

    ld.min_w_rows.clear();
    ld.min_w_rows.reserve(mw_rows.size());
    for (const auto& r : mw_rows) {
      const double sp = std::isinf(r.space_um) ? iso_sentinel : r.space_um;
      const double cfrg = std::max(0.0, 0.5 * (r.cVertFfPerUm() - carea_min_w));
      ld.min_w_rows.push_back({sp, cfrg, r.c_lateral_ff_per_um});
    }

    auto interpMinWRow = [&](double sp, double& out_cfrg, double& out_cc) {
      if (ld.min_w_rows.empty()) {
        out_cfrg = 0.0;
        out_cc = 0.0;
        return;
      }
      if (sp <= ld.min_w_rows.front().space_um) {
        out_cfrg = ld.min_w_rows.front().cfrg_ff_per_um;
        out_cc = ld.min_w_rows.front().cc_ff_per_um;
        return;
      }
      if (sp >= ld.min_w_rows.back().space_um) {
        out_cfrg = ld.min_w_rows.back().cfrg_ff_per_um;
        out_cc = ld.min_w_rows.back().cc_ff_per_um;
        return;
      }
      for (size_t k = 1; k < ld.min_w_rows.size(); ++k) {
        if (sp <= ld.min_w_rows[k].space_um) {
          const double ds = ld.min_w_rows[k].space_um - ld.min_w_rows[k - 1].space_um;
          const double t = (ds > 1e-12) ? ((sp - ld.min_w_rows[k - 1].space_um) / ds) : 0.0;
          out_cfrg = ld.min_w_rows[k - 1].cfrg_ff_per_um +
                     t * (ld.min_w_rows[k].cfrg_ff_per_um - ld.min_w_rows[k - 1].cfrg_ff_per_um);
          out_cc = ld.min_w_rows[k - 1].cc_ff_per_um +
                   t * (ld.min_w_rows[k].cc_ff_per_um - ld.min_w_rows[k - 1].cc_ff_per_um);
          return;
        }
      }
      out_cfrg = ld.min_w_rows.back().cfrg_ff_per_um;
      out_cc = ld.min_w_rows.back().cc_ff_per_um;
    };

    const double base_sp = ld.min_space_um;
    const std::array<double, 5> target_sp = {base_sp, 2.0 * base_sp, 3.0 * base_sp, 4.0 * base_sp,
                                             ld.min_w_rows.back().space_um};
    for (size_t t = 0; t < 5; ++t) {
      ld.tier_space_um[t] = target_sp[t];
      interpMinWRow(target_sp[t], ld.tier_cfrg_ff_per_um[t], ld.tier_cc_ff_per_um[t]);
    }
    ld.has_cap_tiers = true;
    ++layers_with_caps;
  }

  if (layers_with_caps == 0) {
    if (err) *err = "OPEN_CAPTAB contains no valid PREROUTE_CAP_TABLE layer entries";
    clear();
    return false;
  }

  for (const auto& via : raw_vias_) {
    if (declared_metals.find(toUpperAscii(via.bottom_layer)) == declared_metals.end() ||
        declared_metals.find(toUpperAscii(via.top_layer)) == declared_metals.end()) {
      strict_layer_refs = false;
      break;
    }
  }

  // Fill any omitted inter-layer gap symmetrically from the neighboring metal entry.
  for (size_t i = 0; i + 1 < raw_layers_.size(); ++i) {
    auto& lo = raw_layers_[i];
    auto& hi = raw_layers_[i + 1];
    if (lo.h_gap_above_um <= 0.0 && hi.h_gap_below_um > 0.0 && !lo.is_top_open_plate) {
      lo.h_gap_above_um = hi.h_gap_below_um;
    } else if (hi.h_gap_below_um <= 0.0 && lo.h_gap_above_um > 0.0) {
      hi.h_gap_below_um = lo.h_gap_above_um;
    }
  }

  deriveTableShieldingFloors();
  format_ = CapTableFormat::kOpenCapTab;
  has_strict_nine_col_open_captab_ =
      has_process && (parsed_metal_rows > 0) && all_metals_nine_col && all_vias_full_cols &&
      strict_layer_refs && (sec == Section::kHeader) && (cur_cap_layer_idx < 0);
  loaded_ = true;
  bindDefaultFromRaw();
  return true;
}

bool CapTable3DModel::parseLegacyCapTbl(std::string_view content, std::string* err) {

  enum class Section : uint8_t { kNone = 0, kProcVar, kBasicCap };
  enum class PvBlock : uint8_t { kNone = 0, kLayer, kVia };

  Section sec = Section::kNone;
  PvBlock pv_block = PvBlock::kNone;
  CapTableLayerData cur_pv_layer;
  CapTableViaData cur_pv_via;
  double pv_global_nom_temp_c = 25.0;

  std::unordered_map<std::string, size_t> name_to_raw_idx;
  auto getOrAddLayer = [&](const std::string& raw_name) -> size_t {
    const std::string key = toUpperAscii(raw_name);
    auto it = name_to_raw_idx.find(key);
    if (it != name_to_raw_idx.end()) return it->second;
    const size_t idx = raw_layers_.size();
    CapTableLayerData ld;
    ld.name = raw_name;
    ld.metal_number = parseTrailingMetalNumber(raw_name);
    raw_layers_.push_back(std::move(ld));
    name_to_raw_idx.emplace(key, idx);
    return idx;
  };

  struct BasicCapRow {
    double width = 0.0;
    double space = 0.0;
    double ctot = 0.0;
    double cc = 0.0;
    double carea = 0.0;
    double cfrg = 0.0;
  };
  std::unordered_map<size_t, std::vector<BasicCapRow>> basic_rows;
  int32_t cur_basic_layer_idx = -1;

  size_t pos = 0;
  while (pos < content.size()) {
    size_t nl = content.find('\n', pos);
    if (nl == std::string_view::npos) nl = content.size();
    const std::string line = trim(content.substr(pos, nl - pos));
    pos = (nl < content.size()) ? (nl + 1) : content.size();
    if (line.empty()) continue;

    if (line.rfind("PROCESS_VARIATION", 0) == 0) {
      sec = Section::kProcVar;
      pv_block = PvBlock::kNone;
      continue;
    }
    if (line.rfind("END_PROCESS_VARIATION", 0) == 0) {
      sec = Section::kNone;
      pv_block = PvBlock::kNone;
      continue;
    }
    if (line.rfind("BASIC_CAP_TABLE", 0) == 0) {
      sec = Section::kBasicCap;
      cur_basic_layer_idx = -1;
      continue;
    }
    if (line.rfind("END_BASIC_CAP_TABLE", 0) == 0 ||
        line.rfind("EXTENDED_CAP_TABLE", 0) == 0) {
      break;
    }

    if (sec == Section::kProcVar) {
      // Allow commented `# Height <val>` inside LAYER blocks (standard CapTable syntax).
      std::string uncom = line;
      bool was_comment = false;
      if (!uncom.empty() && uncom[0] == '#') {
        was_comment = true;
        uncom = trim(std::string_view(uncom).substr(1));
      }
      const auto toks = splitWhitespace(uncom);
      if (toks.empty()) continue;

      if (!was_comment && toks[0] == "LAYER" && toks.size() >= 2) {
        pv_block = PvBlock::kLayer;
        cur_pv_layer = CapTableLayerData{};
        cur_pv_layer.name = toks[1];
        cur_pv_layer.metal_number = parseTrailingMetalNumber(toks[1]);
        cur_pv_layer.sheet_res.nominal_temperature_c = pv_global_nom_temp_c;
        continue;
      }
      if (!was_comment && toks[0] == "VIA" && toks.size() >= 2) {
        pv_block = PvBlock::kVia;
        cur_pv_via = CapTableViaData{};
        cur_pv_via.name = toks[1];
        continue;
      }
      if (!was_comment && toks[0] == "END") {
        if (pv_block == PvBlock::kLayer && !cur_pv_layer.name.empty()) {
          const size_t idx = getOrAddLayer(cur_pv_layer.name);
          raw_layers_[idx] = cur_pv_layer;
        } else if (pv_block == PvBlock::kVia && !cur_pv_via.name.empty()) {
          raw_vias_.push_back(cur_pv_via);
        }
        pv_block = PvBlock::kNone;
        continue;
      }

      if (pv_block == PvBlock::kNone && !was_comment && toks.size() >= 2) {
        double val = 0.0;
        if ((toks[0] == "NominalTemperature" || toks[0] == "NOMINAL_TEMPERATURE") &&
            parseDouble(toks[1], val)) {
          pv_global_nom_temp_c = val;
        }
      } else if (pv_block == PvBlock::kLayer && toks.size() >= 2) {
        double val = 0.0;
        if (toks[0] == "Height" && parseDouble(toks[1], val)) {
          cur_pv_layer.height_um = val;
        } else if (!was_comment && parseDouble(toks[1], val)) {
          if (toks[0] == "MinWidth") cur_pv_layer.min_width_um = val;
          else if (toks[0] == "MinSpace") cur_pv_layer.min_space_um = val;
          else if (toks[0] == "Thickness") cur_pv_layer.thickness_um = val;
          else if (toks[0] == "Resistance") {
            cur_pv_layer.sheet_res_ohm_per_sq = val;
            cur_pv_layer.sheet_res.resistance_ohm_per_sq = val;
          } else if (toks[0] == "NominalTemperature" || toks[0] == "NOMINAL_TEMPERATURE") {
            cur_pv_layer.sheet_res.nominal_temperature_c = val;
          } else if (toks[0] == "ThermalC1" || toks[0] == "TC1") {
            cur_pv_layer.sheet_res.thermal_c1_per_c = val;
          } else if (toks[0] == "ThermalC2" || toks[0] == "TC2") {
            cur_pv_layer.sheet_res.thermal_c2_per_c2 = val;
          }
        }
      } else if (pv_block == PvBlock::kVia && !was_comment && toks.size() >= 2) {
        if (toks[0] == "TopLayer") {
          cur_pv_via.top_layer = toks[1];
        } else if (toks[0] == "BottomLayer") {
          cur_pv_via.bottom_layer = toks[1];
        } else if (toks[0] == "Resistance") {
          double val = 0.0;
          if (parseDouble(toks[1], val)) cur_pv_via.resistance_ohm = val;
        }
      }
      continue;
    }

    if (sec == Section::kBasicCap) {
      if (line[0] == '#') continue;
      const auto toks = splitWhitespace(line);
      if (toks.empty()) continue;
      if (toks.size() == 1) {
        // Layer header line (e.g. "M1", "MET2", ...)
        const std::string key = toUpperAscii(toks[0]);
        if (name_to_raw_idx.count(key) > 0 || parseTrailingMetalNumber(toks[0]) > 0) {
          cur_basic_layer_idx = static_cast<int32_t>(getOrAddLayer(toks[0]));
        } else {
          cur_basic_layer_idx = -1;
        }
        continue;
      }
      if (cur_basic_layer_idx < 0) continue;
      if (toks[0].rfind("width", 0) == 0 || toks[0].rfind("Width", 0) == 0) continue;
      if (toks.size() >= 6) {
        BasicCapRow r;
        if (parseDouble(toks[0], r.width) && parseDouble(toks[1], r.space) &&
            parseDouble(toks[2], r.ctot) && parseDouble(toks[3], r.cc) &&
            parseDouble(toks[4], r.carea) && parseDouble(toks[5], r.cfrg)) {
          basic_rows[static_cast<size_t>(cur_basic_layer_idx)].push_back(r);
        }
      }
    }
  }

  // Extract the 5 canonical minimum-width spacing tiers [minSp, 2x, 3x, 4x, iso] per layer.
  size_t layers_with_caps = 0;
  for (size_t i = 0; i < raw_layers_.size(); ++i) {
    auto it = basic_rows.find(i);
    if (it == basic_rows.end() || it->second.empty()) continue;

    double min_w = std::numeric_limits<double>::infinity();
    for (const auto& r : it->second) {
      if (r.width > 0.0) min_w = std::min(min_w, r.width);
    }
    if (!std::isfinite(min_w) || min_w <= 0.0) continue;

    std::vector<BasicCapRow> mw_rows;
    for (const auto& r : it->second) {
      if (std::abs(r.width - min_w) <= 1e-6 * std::max(1.0, min_w)) {
        mw_rows.push_back(r);
      }
    }
    if (mw_rows.empty()) continue;
    std::sort(mw_rows.begin(), mw_rows.end(),
              [](const BasicCapRow& a, const BasicCapRow& b) { return a.space < b.space; });

    auto& ld = raw_layers_[i];
    if (ld.min_width_um <= 0.0) ld.min_width_um = min_w;

    // Identify the nominal min-spacing row (skip optional sub-min DRC margin row[0]).
    size_t base_idx = 0;
    if (ld.min_space_um > 0.0) {
      for (size_t r = 0; r < mw_rows.size(); ++r) {
        if (mw_rows[r].space >= 0.95 * ld.min_space_um) {
          base_idx = r;
          break;
        }
      }
    } else if (mw_rows.size() >= 7u && mw_rows[0].space < 0.90 * mw_rows[1].space) {
      base_idx = 1u;
    }

    const size_t n = mw_rows.size();
    const std::array<size_t, 5> pick = {
        std::min(base_idx, n - 1),
        std::min(base_idx + 1, n - 1),
        std::min(base_idx + 2, n - 1),
        std::min(base_idx + 3, n - 1),
        std::min(base_idx + 5, n - 1),
    };
    ld.min_w_carea_ff_per_um = mw_rows[pick[0]].carea;
    ld.min_w_rows.clear();
    ld.min_w_rows.reserve(mw_rows.size());
    for (const auto& r : mw_rows) {
      ld.min_w_rows.push_back({r.space, r.cfrg, r.cc});
    }
    for (size_t t = 0; t < 5; ++t) {
      ld.tier_space_um[t] = mw_rows[pick[t]].space;
      ld.tier_cfrg_ff_per_um[t] = mw_rows[pick[t]].cfrg;
      ld.tier_cc_ff_per_um[t] = mw_rows[pick[t]].cc;
    }
    if (ld.min_space_um <= 0.0) ld.min_space_um = ld.tier_space_um[0];
    ld.has_cap_tiers = true;
    ++layers_with_caps;
  }

  if (layers_with_caps == 0) {
    if (err) *err = "captbl contains no valid BASIC_CAP_TABLE layer entries";
    clear();
    return false;
  }

  // Derive inter-layer vertical dielectric thickness H_gap directly from PROCESS_VARIATION heights.
  for (size_t i = 0; i + 1 < raw_layers_.size(); ++i) {
    const auto& lo = raw_layers_[i];
    const auto& hi = raw_layers_[i + 1];
    double gap = 0.0;
    if (hi.height_um > 0.0 && lo.height_um > 0.0 && lo.thickness_um > 0.0) {
      const double g = hi.height_um - (lo.height_um + lo.thickness_um);
      if (g > 1e-5) gap = g;
    }
    if (gap <= 0.0) {
      const double t_ref = (lo.thickness_um > 0.0) ? lo.thickness_um : hi.thickness_um;
      gap = (t_ref > 0.0) ? (0.30 * t_ref) : 0.066;
    }
    raw_layers_[i].h_gap_above_um = gap;
    raw_layers_[i + 1].h_gap_below_um = gap;
  }

  deriveTableShieldingFloors();
  nominal_temperature_c_ = pv_global_nom_temp_c;
  format_ = CapTableFormat::kLegacyCapTbl;
  loaded_ = true;
  bindDefaultFromRaw();
  return true;
}

void CapTable3DModel::deriveTableShieldingFloors() {
  // Detect open-top vs dual-plate transitions directly from BASIC_CAP_TABLE:
  // an open-top metal layer (no full plate directly above it at the same pitch/dielectric)
  // exhibits a sharp (>15%) drop in area capacitance density (Carea / min_width) relative to
  // the interior dual-plate layer immediately below it.
  double sum_dual_carea_norm = 0.0;
  double sum_dual_cfrg_iso = 0.0;
  int dual_cnt = 0;
  int open_idx = -1;

  for (size_t i = 1; i < raw_layers_.size(); ++i) {
    const auto& cur = raw_layers_[i];
    const auto& prev = raw_layers_[i - 1];
    if (!cur.has_cap_tiers || !prev.has_cap_tiers) continue;
    if (cur.min_width_um <= 0.0 || prev.min_width_um <= 0.0) continue;

    const double cur_dens = cur.min_w_carea_ff_per_um / cur.min_width_um;
    const double prev_dens = prev.min_w_carea_ff_per_um / prev.min_width_um;
    const bool same_class_width =
        std::abs(cur.min_width_um - prev.min_width_um) <= 0.25 * prev.min_width_um;
    if (same_class_width && prev_dens > 0.0 && cur_dens < 0.85 * prev_dens) {
      raw_layers_[i].is_top_open_plate = true;
      if (open_idx < 0) open_idx = static_cast<int>(i);
    } else if (i + 1 < raw_layers_.size() && cur_dens > 0.0) {
      // Interior dual-plate candidate (layers between M1 and the open-top transition)
      if (open_idx < 0) {
        sum_dual_carea_norm += cur_dens;
        sum_dual_cfrg_iso += cur.tier_cfrg_ff_per_um[4];
        ++dual_cnt;
      }
    }
  }
  if (!raw_layers_.empty()) {
    raw_layers_.back().is_top_open_plate = true;
  }

  if (open_idx >= 1 && dual_cnt > 0) {
    const auto& open_l = raw_layers_[static_cast<size_t>(open_idx)];
    const auto& ref_dual = raw_layers_[static_cast<size_t>(open_idx - 1)];
    const double open_a = open_l.min_w_carea_ff_per_um / open_l.min_width_um;
    const double dual_a = ref_dual.min_w_carea_ff_per_um / ref_dual.min_width_um;
    const double r_a = std::clamp(open_a / std::max(1e-12, dual_a), 0.52, 0.72);
    dual_area_floor_ = std::clamp(2.0 * r_a - 1.0, 0.05, 0.40);
    open_area_floor_ = std::clamp(dual_area_floor_ / r_a, 0.10, 0.60);

    const double avg_dual_frg = sum_dual_cfrg_iso / static_cast<double>(dual_cnt);
    const double r_f =
        std::clamp(open_l.tier_cfrg_ff_per_um[4] / std::max(1e-12, avg_dual_frg), 0.75, 0.92);
    dual_frg_floor_ = std::clamp(2.0 * r_f - 1.0, 0.45, 0.85);
    open_frg_floor_ = std::clamp(dual_frg_floor_ / r_f, 0.65, 0.92);
  } else {
    dual_area_floor_ = 0.13;
    open_area_floor_ = 0.22;
    dual_frg_floor_ = 0.70;
    open_frg_floor_ = 0.84;
  }
}

void CapTable3DModel::bindDefaultFromRaw() {
  std::vector<LayerGeometry> defaults;
  defaults.reserve(raw_layers_.size());
  for (const auto& rl : raw_layers_) {
    if (!rl.has_cap_tiers) continue;
    LayerGeometry lg;
    lg.name = rl.name;
    lg.width_um = rl.min_width_um;
    lg.pitch_um = (rl.min_width_um > 0.0 && rl.min_space_um > 0.0)
                      ? (rl.min_width_um + rl.min_space_um)
                      : std::max(0.1, 2.0 * rl.min_width_um);
    defaults.push_back(std::move(lg));
  }
  bindLayerGeometry(defaults);
}

void CapTable3DModel::setParams(const CapTable3DParams& params) {
  params_ = params;
  if (loaded_) {
    // Recompute isolated baselines and precomputed grids.
    for (size_t l = 0; l < bound_layers_.size(); ++l) {
      const auto& bl = bound_layers_[l];
      const double sb =
          (l == 0) ? 1.0 : shieldFactorForGap(static_cast<int32_t>(l) - 1, 0.0, bl.h_gap_below_um);
      const double sa =
          (l + 1 < bound_layers_.size())
              ? shieldFactorForGap(static_cast<int32_t>(l) + 1, 0.0, bl.h_gap_above_um)
              : 0.0;
      bound_layers_[l].iso_sig_f_per_m =
          evalLayerCapFf(static_cast<int32_t>(l), 0.0, sb, sa, false) * kFfPerUmToFPerM;
      bound_layers_[l].iso_clk_f_per_m =
          evalLayerCapFf(static_cast<int32_t>(l), 0.0, sb, sa, true) * kFfPerUmToFPerM;
    }
    if (!util_grid_.empty()) rebuildPrecomputedCapGrids();
  }
}

void CapTable3DModel::bindLayerGeometry(std::span<const LayerGeometry> design_layers) {
  bound_layers_.clear();
  via_res_step_ohm_.clear();
  via_cap_step_ff_.clear();
  via_step_raw_idx_.clear();
  if (!loaded_ || raw_layers_.empty()) return;

  // Build ordered list of CapTable layers that have valid BASIC_CAP_TABLE tiers.
  std::vector<int32_t> valid_raw;
  valid_raw.reserve(raw_layers_.size());
  for (size_t i = 0; i < raw_layers_.size(); ++i) {
    if (raw_layers_[i].has_cap_tiers) valid_raw.push_back(static_cast<int32_t>(i));
  }
  if (valid_raw.empty()) return;

  auto matchRawLayer = [&](const LayerGeometry& lg, size_t pos_idx) -> int32_t {
    const std::string uname = toUpperAscii(lg.name);
    if (!uname.empty()) {
      for (int32_t ri : valid_raw) {
        if (toUpperAscii(raw_layers_[static_cast<size_t>(ri)].name) == uname) return ri;
      }
      const int32_t mnum = parseTrailingMetalNumber(lg.name);
      if (mnum > 0) {
        for (int32_t ri : valid_raw) {
          if (raw_layers_[static_cast<size_t>(ri)].metal_number == mnum) return ri;
        }
      }
    }
    return valid_raw[std::min(pos_idx, valid_raw.size() - 1)];
  };

  bound_layers_.resize(design_layers.size());
  auto interpRow = [](const std::vector<CapTableLayerData::SpacingRow>& rows, double s_um,
                      double& out_cfrg, double& out_cc) {
    if (rows.empty()) {
      out_cfrg = 0.0;
      out_cc = 0.0;
      return;
    }
    if (s_um <= rows.front().space_um) {
      out_cfrg = rows.front().cfrg_ff_per_um;
      out_cc = rows.front().cc_ff_per_um;
      return;
    }
    if (s_um >= rows.back().space_um) {
      out_cfrg = rows.back().cfrg_ff_per_um;
      out_cc = rows.back().cc_ff_per_um;
      return;
    }
    for (size_t k = 1; k < rows.size(); ++k) {
      if (s_um <= rows[k].space_um) {
        const double ds = rows[k].space_um - rows[k - 1].space_um;
        const double t = (ds > 1e-12) ? ((s_um - rows[k - 1].space_um) / ds) : 0.0;
        out_cfrg = rows[k - 1].cfrg_ff_per_um +
                   t * (rows[k].cfrg_ff_per_um - rows[k - 1].cfrg_ff_per_um);
        out_cc = rows[k - 1].cc_ff_per_um +
                 t * (rows[k].cc_ff_per_um - rows[k - 1].cc_ff_per_um);
        return;
      }
    }
    out_cfrg = rows.back().cfrg_ff_per_um;
    out_cc = rows.back().cc_ff_per_um;
  };

  for (size_t l = 0; l < design_layers.size(); ++l) {
    const auto& lg = design_layers[l];
    const int32_t ri = matchRawLayer(lg, l);
    const auto& rl = raw_layers_[static_cast<size_t>(ri)];
    auto& bl = bound_layers_[l];
    bl.raw_idx = ri;
    bl.nom_width_um = (lg.width_um > 0.0) ? lg.width_um : rl.min_width_um;
    bl.pitch_um = (lg.pitch_um > 0.0)
                      ? lg.pitch_um
                      : std::max(bl.nom_width_um * 1.5, rl.min_width_um + rl.min_space_um);
    // Preserve directional inter-layer vertical dielectric gaps H_{l,l-1} and H_{l,l+1}
    // (never collapse thick upper-metal gaps to a single global dielectric thickness).
    const double fallback_gap = (rl.thickness_um > 0.0) ? (0.30 * rl.thickness_um) : 0.066;
    bl.h_gap_below_um = (rl.h_gap_below_um > 0.0) ? rl.h_gap_below_um : fallback_gap;
    bl.h_gap_above_um = (rl.h_gap_above_um > 0.0) ? rl.h_gap_above_um : fallback_gap;

    const double w_scale =
        (rl.min_width_um > 0.0 && bl.nom_width_um > 0.0) ? (bl.nom_width_um / rl.min_width_um) : 1.0;
    bl.carea_scaled_ff_per_um = rl.min_w_carea_ff_per_um * w_scale;

    // Sample exact neighbor-track edge-to-edge spacings s_j = j * P - (w_v + w_a)/2 = j * P - W
    // for j = 1..4 via piecewise-linear interpolation over parsed BASIC_CAP_TABLE rows, plus
    // isolated tier 4 (astra_report_8 §2.6).
    if (!rl.min_w_rows.empty() && bl.pitch_um > 0.0 && bl.nom_width_um > 0.0) {
      const double min_sp = (rl.min_space_um > 0.0) ? rl.min_space_um : rl.tier_space_um[0];
      for (size_t j = 0; j < 4; ++j) {
        const double s_j =
            std::max(min_sp, static_cast<double>(j + 1) * bl.pitch_um - bl.nom_width_um);
        bl.tier_space_um[j] = s_j;
        interpRow(rl.min_w_rows, s_j, bl.tier_cfrg_ff_per_um[j], bl.tier_cc_ff_per_um[j]);
      }
      bl.tier_space_um[4] = rl.tier_space_um[4];
      bl.tier_cfrg_ff_per_um[4] = rl.tier_cfrg_ff_per_um[4];
      bl.tier_cc_ff_per_um[4] = rl.tier_cc_ff_per_um[4];
    } else {
      bl.tier_space_um = rl.tier_space_um;
      bl.tier_cfrg_ff_per_um = rl.tier_cfrg_ff_per_um;
      bl.tier_cc_ff_per_um = rl.tier_cc_ff_per_um;
    }

    if (rl.has_plate_tables) {
      const double min_sp = (rl.min_space_um > 0.0) ? rl.min_space_um : rl.tier_space_um[0];
      std::array<double, 5> query_sp{};
      for (size_t j = 0; j < 4; ++j) {
        query_sp[j] =
            std::max(min_sp, static_cast<double>(j + 1) * bl.pitch_um - bl.nom_width_um);
      }
      query_sp[4] = std::numeric_limits<double>::infinity();
      bl.has_plate_tiers = true;
      for (size_t p = 0; p < 4; ++p) {
        if (rl.plate_rows[p].empty()) {
          bl.has_plate[p] = false;
          continue;
        }
        bl.has_plate[p] = true;
        for (size_t t = 0; t < 5; ++t) {
          bl.plate_tier_ctot_ff_per_um[p][t] =
              interpOpenPlateTotalCap(rl.plate_rows[p], bl.nom_width_um, query_sp[t]);
        }
      }
    }

    if (rl.sheet_res_ohm_per_sq > 0.0 && bl.nom_width_um > 0.0) {
      // Ohm/sq / effective_width_um * 1e6 um/m = Ohm/m (honors optional per-sidewall r_etch_um)
      const double w_eff_um = bl.nom_width_um - 2.0 * rl.r_etch_um;
      const double denom_w = (w_eff_um > 0.0) ? w_eff_um : bl.nom_width_um;
      bl.res_ohm_per_m = (rl.sheet_res_ohm_per_sq / denom_w) * 1e6;
    }
    bl.is_open_top = rl.is_top_open_plate || (l + 1 == design_layers.size());
  }

  // Map inter-layer via resistances and cut capacitances from parsed VIA blocks.
  via_res_step_ohm_.assign(bound_layers_.size(), 0.0);
  via_cap_step_ff_.assign(bound_layers_.size(), 0.0);
  via_step_raw_idx_.assign(bound_layers_.size(), -1);
  auto matchLayerNameToRaw = [&](const std::string& name) -> int32_t {
    const std::string u = toUpperAscii(name);
    for (size_t i = 0; i < raw_layers_.size(); ++i) {
      if (toUpperAscii(raw_layers_[i].name) == u) return static_cast<int32_t>(i);
    }
    const int32_t mn = parseTrailingMetalNumber(name);
    if (mn > 0) {
      for (size_t i = 0; i < raw_layers_.size(); ++i) {
        if (raw_layers_[i].metal_number == mn) return static_cast<int32_t>(i);
      }
    }
    return -1;
  };
  for (size_t l = 0; l + 1 < bound_layers_.size(); ++l) {
    const int32_t r_lo = bound_layers_[l].raw_idx;
    const int32_t r_hi = bound_layers_[l + 1].raw_idx;
    for (size_t vi = 0; vi < raw_vias_.size(); ++vi) {
      const auto& v = raw_vias_[vi];
      if (v.resistance_ohm <= 0.0 && v.capacitance_ff <= 0.0) continue;
      const int32_t vb = matchLayerNameToRaw(v.bottom_layer);
      const int32_t vt = matchLayerNameToRaw(v.top_layer);
      if ((vb == r_lo && vt == r_hi) || (vb == r_hi && vt == r_lo)) {
        via_res_step_ohm_[l] = v.resistance_ohm;
        via_cap_step_ff_[l] = v.capacitance_ff;
        via_step_raw_idx_[l] = static_cast<int32_t>(vi);
        break;
      }
    }
  }

  for (size_t l = 0; l < bound_layers_.size(); ++l) {
    const auto& bl = bound_layers_[l];
    const double sb =
        (l == 0) ? 1.0 : shieldFactorForGap(static_cast<int32_t>(l) - 1, 0.0, bl.h_gap_below_um);
    const double sa =
        (l + 1 < bound_layers_.size())
            ? shieldFactorForGap(static_cast<int32_t>(l) + 1, 0.0, bl.h_gap_above_um)
            : 0.0;
    bound_layers_[l].iso_sig_f_per_m =
        evalLayerCapFf(static_cast<int32_t>(l), 0.0, sb, sa, false) * kFfPerUmToFPerM;
    bound_layers_[l].iso_clk_f_per_m =
        evalLayerCapFf(static_cast<int32_t>(l), 0.0, sb, sa, true) * kFfPerUmToFPerM;
  }

  if (!util_grid_.empty()) rebuildPrecomputedCapGrids();
}

double CapTable3DModel::shieldFactorForGap(int32_t neighbor_layer, double u_val,
                                           double h_gap_um, double fixed_area_frac) const {
  if (neighbor_layer < 0 || neighbor_layer >= static_cast<int32_t>(bound_layers_.size())) {
    return 0.0;
  }
  if (neighbor_layer == 0) return std::clamp(params_.bottom_layer_shield, 0.0, 1.0);
  const auto& nb = bound_layers_[static_cast<size_t>(neighbor_layer)];
  if (nb.pitch_um <= 0.0 || nb.nom_width_um <= 0.0) return 0.0;
  const double u = std::clamp(u_val, 0.0, 1.0);
  const double f_fix = std::clamp(fixed_area_frac, 0.0, 1.0);
  // Solid fixed PG metal contributes metal duty 1.0 across its area fraction `f_fix`,
  // while routed signal tracks contribute wire duty `(W_nom / P)` across remaining occupancy.
  const double d =
      std::clamp(f_fix + (nb.nom_width_um / nb.pitch_um) * std::max(0.0, u - f_fix), 0.0, 1.0);
  const double gap = (h_gap_um > 0.0) ? h_gap_um : nb.h_gap_below_um;
  const double alpha = gap / std::max(1e-9, nb.nom_width_um + gap);
  return d / std::max(1e-9, d + (1.0 - d) * alpha);
}

double CapTable3DModel::evalLayerCapFf(int32_t layer, double u_self, double s_below,
                                       double s_above, bool is_clock) const {
  if (layer < 0 || layer >= static_cast<int32_t>(bound_layers_.size())) return 0.0;
  const auto& bl = bound_layers_[static_cast<size_t>(layer)];
  const double u_raw = std::clamp(u_self, 0.0, 1.0);
  // Exact 4-plate bilinear electrostatic evaluation when loaded from OPEN_CAPTAB 1.0.
  if (bl.has_plate_tiers) {
    const double u_pow = (u_raw > 0.0) ? std::pow(u_raw, params_.open_signal_cluster_gamma) : 0.0;
    const double u_floor = std::clamp(params_.signal_local_cluster_floor, 0.0, 1.0);
    const double u_eff = is_clock ? (u_raw * u_raw) : (u_floor + (1.0 - u_floor) * u_pow);
    const double om = 1.0 - u_eff;
    const double om2 = om * om;
    const std::array<double, 5> p = {
        u_eff, u_eff * om, u_eff * om2, u_eff * om2 * om, om2 * om2};
    std::array<double, 4> c_plate{};
    for (size_t q = 0; q < 4; ++q) {
      if (!bl.has_plate[q]) continue;
      double acc = 0.0;
      for (size_t t = 0; t < 5; ++t) acc += p[t] * bl.plate_tier_ctot_ff_per_um[q][t];
      c_plate[q] = acc;
    }
    constexpr size_t kOpen = static_cast<size_t>(PlateConfig::kOpen);
    constexpr size_t kBelow = static_cast<size_t>(PlateConfig::kBelow);
    constexpr size_t kAbove = static_cast<size_t>(PlateConfig::kAbove);
    constexpr size_t kBoth = static_cast<size_t>(PlateConfig::kBoth);

    const double c_open = bl.has_plate[kOpen]
                              ? c_plate[kOpen]
                              : (bl.has_plate[kBelow] ? c_plate[kBelow]
                                                      : (bl.has_plate[kAbove] ? c_plate[kAbove]
                                                                              : c_plate[kBoth]));
    const double c_below =
        bl.has_plate[kBelow] ? c_plate[kBelow] : (bl.has_plate[kBoth] ? c_plate[kBoth] : c_open);
    const double c_above =
        bl.has_plate[kAbove] ? c_plate[kAbove] : (bl.has_plate[kBoth] ? c_plate[kBoth] : c_open);
    const double c_both =
        bl.has_plate[kBoth] ? c_plate[kBoth]
                            : (bl.has_plate[kBelow] ? c_below : (bl.has_plate[kAbove] ? c_above : c_open));

    // Combine routed and background coverage without double counting their overlap.
    const double sb_raw = std::clamp(s_below, 0.0, 1.0);
    const double bg_below = std::clamp(params_.open_bg_shield_below, 0.0, 1.0);
    const double sb = 1.0 - (1.0 - sb_raw) * (1.0 - bg_below);
    const bool can_shield_above = bl.has_plate[kAbove] || bl.has_plate[kBoth];
    const double sa_raw = can_shield_above ? std::clamp(s_above, 0.0, 1.0) : 0.0;
    const double bg_above = std::clamp(params_.open_bg_shield_above, 0.0, 1.0);
    const double sa = can_shield_above ? (1.0 - (1.0 - sa_raw) * (1.0 - bg_above)) : 0.0;
    return (1.0 - sb) * (1.0 - sa) * c_open + sb * (1.0 - sa) * c_below +
           (1.0 - sb) * sa * c_above + sb * sa * c_both;
  }

  const double u_eff = is_clock ? (u_raw * u_raw)
                                : ((u_raw > 0.0) ? std::pow(u_raw, params_.signal_cluster_gamma)
                                                 : 0.0);
  const double om = 1.0 - u_eff;
  const double om2 = om * om;
  const std::array<double, 5> p = {u_eff, u_eff * om, u_eff * om2, u_eff * om2 * om, om2 * om2};

  double c_frg = 0.0;
  double c_cc = 0.0;
  for (size_t t = 0; t < 5; ++t) {
    c_frg += p[t] * bl.tier_cfrg_ff_per_um[t];
    c_cc += p[t] * bl.tier_cc_ff_per_um[t];
  }

  double f_area = 1.0;
  double f_frg = 1.0;
  if (layer == 0) {
    const double s_avg = 0.5 * (1.0 + s_above);
    f_area = dual_area_floor_ + (1.0 - dual_area_floor_) * s_avg;
    f_frg = dual_frg_floor_ + (1.0 - dual_frg_floor_) * s_avg;
  } else if (bl.is_open_top) {
    f_area = open_area_floor_ + (1.0 - open_area_floor_) * s_below;
    f_frg = open_frg_floor_ + (1.0 - open_frg_floor_) * s_below;
  } else {
    const double s_avg = 0.5 * (s_below + s_above);
    f_area = dual_area_floor_ + (1.0 - dual_area_floor_) * s_avg;
    f_frg = dual_frg_floor_ + (1.0 - dual_frg_floor_) * s_avg;
  }

  return f_area * bl.carea_scaled_ff_per_um + f_frg * (2.0 * c_frg) + 2.0 * c_cc;
}

void CapTable3DModel::updateUtilizationGrid(const Grid3DUtil& grid) {
  util_grid_ = grid;
  if (loaded_ && !util_grid_.empty()) {
    rebuildPrecomputedCapGrids();
  } else {
    c_sig_f_per_m_.clear();
    c_clk_f_per_m_.clear();
  }
}

void CapTable3DModel::rebuildPrecomputedCapGrids() {
  if (!loaded_ || bound_layers_.empty() || util_grid_.empty()) {
    c_sig_f_per_m_.clear();
    c_clk_f_per_m_.clear();
    return;
  }
  const int32_t nl = static_cast<int32_t>(bound_layers_.size());
  const int32_t ny = util_grid_.ny;
  const int32_t nx = util_grid_.nx;
  const size_t plane = static_cast<size_t>(ny) * static_cast<size_t>(nx);
  const size_t total = static_cast<size_t>(nl) * plane;

  // Precompute directional inter-layer shielding fields and C_sig / C_clk (SI F/m) using exact
  // per-pair dielectric gap H_{l,l-1} (below) and H_{l,l+1} (above).
  c_sig_f_per_m_.assign(total, 0.0);
  c_clk_f_per_m_.assign(total, 0.0);
  for (int32_t l = 0; l < nl; ++l) {
    const size_t off = static_cast<size_t>(l) * plane;
    const auto& bl = bound_layers_[static_cast<size_t>(l)];
    const bool has_u_layer = (l < util_grid_.num_layers);
    const float* u_ptr = has_u_layer ? (util_grid_.util.data() + off) : nullptr;
    const float* u_below_ptr =
        (l > 0 && (l - 1) < util_grid_.num_layers)
            ? (util_grid_.util.data() + static_cast<size_t>(l - 1) * plane)
            : nullptr;
    const float* u_above_ptr =
        (l + 1 < nl && (l + 1) < util_grid_.num_layers)
            ? (util_grid_.util.data() + static_cast<size_t>(l + 1) * plane)
            : nullptr;
    const bool has_fix = (util_grid_.fixed_area_frac.size() == util_grid_.util.size());
    const float* f_below_ptr =
        (has_fix && l > 0 && (l - 1) < util_grid_.num_layers)
            ? (util_grid_.fixed_area_frac.data() + static_cast<size_t>(l - 1) * plane)
            : nullptr;
    const float* f_above_ptr =
        (has_fix && l + 1 < nl && (l + 1) < util_grid_.num_layers)
            ? (util_grid_.fixed_area_frac.data() + static_cast<size_t>(l + 1) * plane)
            : nullptr;
    double* cs_ptr = c_sig_f_per_m_.data() + off;
    double* cc_ptr = c_clk_f_per_m_.data() + off;
    for (size_t i = 0; i < plane; ++i) {
      const double u = u_ptr ? static_cast<double>(u_ptr[i]) : 0.0;
      const double sb =
          (l == 0) ? 1.0
                   : shieldFactorForGap(l - 1, u_below_ptr ? static_cast<double>(u_below_ptr[i]) : 0.0,
                                        bl.h_gap_below_um,
                                        f_below_ptr ? static_cast<double>(f_below_ptr[i]) : 0.0);
      const double sa =
          (l + 1 < nl)
              ? shieldFactorForGap(l + 1, u_above_ptr ? static_cast<double>(u_above_ptr[i]) : 0.0,
                                   bl.h_gap_above_um,
                                   f_above_ptr ? static_cast<double>(f_above_ptr[i]) : 0.0)
              : 0.0;
      cs_ptr[i] = evalLayerCapFf(l, u, sb, sa, false) * kFfPerUmToFPerM;
      cc_ptr[i] = evalLayerCapFf(l, u, sb, sa, true) * kFfPerUmToFPerM;
    }
  }
}

double CapTable3DModel::capPerMeterF(int32_t layer, int32_t gy, int32_t gx, bool is_clock) const {
  if (!loaded_ || bound_layers_.empty()) return 0.0;
  const int32_t nl = static_cast<int32_t>(bound_layers_.size());
  const int32_t l = std::clamp(layer, 0, nl - 1);
  if (c_sig_f_per_m_.empty() || util_grid_.empty()) {
    return is_clock ? bound_layers_[static_cast<size_t>(l)].iso_clk_f_per_m
                    : bound_layers_[static_cast<size_t>(l)].iso_sig_f_per_m;
  }
  const int32_t y = std::clamp(gy, 0, util_grid_.ny - 1);
  const int32_t x = std::clamp(gx, 0, util_grid_.nx - 1);
  const size_t idx =
      (static_cast<size_t>(l) * static_cast<size_t>(util_grid_.ny) + static_cast<size_t>(y)) *
          static_cast<size_t>(util_grid_.nx) +
      static_cast<size_t>(x);
  return is_clock ? c_clk_f_per_m_[idx] : c_sig_f_per_m_[idx];
}

double CapTable3DModel::capPerMicronFf(int32_t layer, int32_t gy, int32_t gx, bool is_clock) const {
  return capPerMeterF(layer, gy, gx, is_clock) / kFfPerUmToFPerM;
}

double CapTable3DModel::capPerMicronAtCoordFf(int32_t layer, int32_t x_dbu, int32_t y_dbu,
                                              bool is_clock) const {
  if (util_grid_.empty()) return capPerMicronFf(layer, 0, 0, is_clock);
  return capPerMicronFf(layer, util_grid_.locateY(y_dbu), util_grid_.locateX(x_dbu), is_clock);
}

double CapTable3DModel::capPerMicronForUtilFf(int32_t layer, double u_self, double u_below,
                                              double u_above, bool is_clock) const {
  if (!loaded_ || bound_layers_.empty()) return 0.0;
  const int32_t nl = static_cast<int32_t>(bound_layers_.size());
  const int32_t l = std::clamp(layer, 0, nl - 1);
  const auto& bl = bound_layers_[static_cast<size_t>(l)];
  const double sb = (l == 0) ? 1.0 : shieldFactorForGap(l - 1, u_below, bl.h_gap_below_um);
  const double sa = (l + 1 < nl) ? shieldFactorForGap(l + 1, u_above, bl.h_gap_above_um) : 0.0;
  return evalLayerCapFf(l, u_self, sb, sa, is_clock);
}

double CapTable3DModel::segmentCapF(int32_t layer, int32_t x1_dbu, int32_t y1_dbu, int32_t x2_dbu,
                                    int32_t y2_dbu, double dbu_per_um, bool is_clock) const {
  if (!loaded_ || bound_layers_.empty() || !(dbu_per_um > 0.0)) return 0.0;
  const int64_t dx = std::abs(static_cast<int64_t>(x2_dbu) - static_cast<int64_t>(x1_dbu));
  const int64_t dy = std::abs(static_cast<int64_t>(y2_dbu) - static_cast<int64_t>(y1_dbu));
  if (dx == 0 && dy == 0) return 0.0;

  const double dbu_to_m = 1e-6 / dbu_per_um;
  if (c_sig_f_per_m_.empty() || util_grid_.empty()) {
    return static_cast<double>(dx + dy) * dbu_to_m * capPerMeterF(layer, 0, 0, is_clock);
  }

  auto integrateH = [&](int32_t xa_in, int32_t xb_in, int32_t y_coord) -> double {
    const int32_t xa = std::min(xa_in, xb_in);
    const int32_t xb = std::max(xa_in, xb_in);
    if (xb <= xa) return 0.0;
    const int32_t gy = util_grid_.locateY(y_coord);
    const int32_t ga = util_grid_.locateX(xa);
    const int32_t gb = util_grid_.locateX(xb);
    if (ga == gb) {
      return static_cast<double>(xb - xa) * dbu_to_m * capPerMeterF(layer, gy, ga, is_clock);
    }
    double acc = 0.0;
    for (int32_t gx = ga; gx <= gb; ++gx) {
      const int32_t lo = (gx == ga) ? xa : std::max(xa, util_grid_.x_edges_dbu[static_cast<size_t>(gx)]);
      const int32_t hi = (gx == gb) ? xb : std::min(xb, util_grid_.x_edges_dbu[static_cast<size_t>(gx + 1)]);
      if (hi > lo) {
        acc += static_cast<double>(hi - lo) * dbu_to_m * capPerMeterF(layer, gy, gx, is_clock);
      }
    }
    return acc;
  };

  auto integrateV = [&](int32_t ya_in, int32_t yb_in, int32_t x_coord) -> double {
    const int32_t ya = std::min(ya_in, yb_in);
    const int32_t yb = std::max(ya_in, yb_in);
    if (yb <= ya) return 0.0;
    const int32_t gx = util_grid_.locateX(x_coord);
    const int32_t ga = util_grid_.locateY(ya);
    const int32_t gb = util_grid_.locateY(yb);
    if (ga == gb) {
      return static_cast<double>(yb - ya) * dbu_to_m * capPerMeterF(layer, ga, gx, is_clock);
    }
    double acc = 0.0;
    for (int32_t gy = ga; gy <= gb; ++gy) {
      const int32_t lo = (gy == ga) ? ya : std::max(ya, util_grid_.y_edges_dbu[static_cast<size_t>(gy)]);
      const int32_t hi = (gy == gb) ? yb : std::min(yb, util_grid_.y_edges_dbu[static_cast<size_t>(gy + 1)]);
      if (hi > lo) {
        acc += static_cast<double>(hi - lo) * dbu_to_m * capPerMeterF(layer, gy, gx, is_clock);
      }
    }
    return acc;
  };

  if (dy == 0) return integrateH(x1_dbu, x2_dbu, y1_dbu);
  if (dx == 0) return integrateV(y1_dbu, y2_dbu, x1_dbu);
  // Diagonal / L-split fallback: integrate horizontal leg + vertical leg.
  return integrateH(x1_dbu, x2_dbu, y1_dbu) + integrateV(y1_dbu, y2_dbu, x2_dbu);
}

double CapTable3DModel::viaCapF(int32_t lower_layer, int32_t upper_layer, int32_t cuts) const {
  if (!loaded_ || cuts <= 0) return 0.0;
  const int32_t span = std::abs(upper_layer - lower_layer);
  if (span == 0) return 0.0;
  if (via_cap_step_ff_.empty()) {
    return static_cast<double>(span) * static_cast<double>(cuts) * params_.via_cut_cap_ff * 1e-15;
  }
  const int32_t lo = std::clamp(std::min(lower_layer, upper_layer), 0,
                                static_cast<int32_t>(via_cap_step_ff_.size()) - 1);
  const int32_t hi = std::clamp(std::max(lower_layer, upper_layer), 0,
                                static_cast<int32_t>(via_cap_step_ff_.size()) - 1);
  double total_ff = 0.0;
  for (int32_t l = lo; l < hi; ++l) {
    const double step_ff = via_cap_step_ff_[static_cast<size_t>(l)];
    total_ff += (step_ff > 0.0) ? step_ff : params_.via_cut_cap_ff;
  }
  return total_ff * static_cast<double>(cuts) * 1e-15;
}

double CapTable3DModel::layerResOhmPerM(int32_t layer) const {
  if (!loaded_ || bound_layers_.empty()) return 0.0;
  const int32_t l = std::clamp(layer, 0, static_cast<int32_t>(bound_layers_.size()) - 1);
  const double r = bound_layers_[static_cast<size_t>(l)].res_ohm_per_m;
  return std::isfinite(r) && r > 0.0 ? r : 0.0;
}

double CapTable3DModel::layerResOhmPerM(int32_t layer, double temp_c,
                                        ResistanceWidthConvention width_conv) const {
  if (!loaded_ || bound_layers_.empty()) return 0.0;
  const int32_t l = std::clamp(layer, 0, static_cast<int32_t>(bound_layers_.size()) - 1);
  const auto& bl = bound_layers_[static_cast<size_t>(l)];
  if (bl.raw_idx < 0 || static_cast<size_t>(bl.raw_idx) >= raw_layers_.size()) {
    return layerResOhmPerM(l);
  }
  const auto& rl = raw_layers_[static_cast<size_t>(bl.raw_idx)];
  const double r_sq = rl.sheet_res.atTemperature(temp_c);
  if (!(r_sq > 0.0)) return layerResOhmPerM(l);
  const double width_um =
      (width_conv == ResistanceWidthConvention::kTechnologyEffectiveWidth && rl.min_width_um > 0.0)
          ? rl.min_width_um
          : ((bl.nom_width_um > 0.0) ? bl.nom_width_um : rl.min_width_um);
  if (!(width_um > 0.0)) return layerResOhmPerM(l);
  const double w_eff_um = width_um - 2.0 * rl.r_etch_um;
  const double denom_w = (w_eff_um > 0.0) ? w_eff_um : width_um;
  const double r = (r_sq / denom_w) * 1e6;
  return std::isfinite(r) && r > 0.0 ? r : layerResOhmPerM(l);
}

double CapTable3DModel::viaResOhm(int32_t lower_layer, int32_t upper_layer) const {
  if (!loaded_ || via_res_step_ohm_.empty()) return 0.0;
  const int32_t lo = std::clamp(std::min(lower_layer, upper_layer), 0,
                                static_cast<int32_t>(via_res_step_ohm_.size()) - 1);
  const int32_t hi = std::clamp(std::max(lower_layer, upper_layer), 0,
                                static_cast<int32_t>(via_res_step_ohm_.size()) - 1);
  double r = 0.0;
  for (int32_t l = lo; l < hi; ++l) {
    r += via_res_step_ohm_[static_cast<size_t>(l)];
  }
  return std::isfinite(r) && r > 0.0 ? r : 0.0;
}

double CapTable3DModel::viaResOhm(int32_t lower_layer, int32_t upper_layer, double temp_c) const {
  if (!loaded_ || via_res_step_ohm_.empty()) return 0.0;
  const int32_t lo = std::clamp(std::min(lower_layer, upper_layer), 0,
                                static_cast<int32_t>(via_res_step_ohm_.size()) - 1);
  const int32_t hi = std::clamp(std::max(lower_layer, upper_layer), 0,
                                static_cast<int32_t>(via_res_step_ohm_.size()) - 1);
  double r = 0.0;
  for (int32_t l = lo; l < hi; ++l) {
    const int32_t vi = (static_cast<size_t>(l) < via_step_raw_idx_.size())
                           ? via_step_raw_idx_[static_cast<size_t>(l)]
                           : -1;
    if (vi >= 0 && static_cast<size_t>(vi) < raw_vias_.size()) {
      r += raw_vias_[static_cast<size_t>(vi)].resistanceAtTemperature(temp_c);
    } else {
      r += via_res_step_ohm_[static_cast<size_t>(l)];
    }
  }
  return std::isfinite(r) && r > 0.0 ? r : 0.0;
}

}  // namespace ecc_placeopt::parasitics
