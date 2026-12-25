// SPDX-License-Identifier: Apache-2.0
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
  raw_layers_.clear();
  raw_vias_.clear();
  bound_layers_.clear();
  via_res_step_ohm_.clear();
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

    if (rl.sheet_res_ohm_per_sq > 0.0 && bl.nom_width_um > 0.0) {
      // Ohm/sq / width_um * 1e6 um/m = Ohm/m
      bl.res_ohm_per_m = (rl.sheet_res_ohm_per_sq / bl.nom_width_um) * 1e6;
    }
    bl.is_open_top = rl.is_top_open_plate || (l + 1 == design_layers.size());
  }

  // Map inter-layer via resistances from PROCESS_VARIATION VIA blocks.
  via_res_step_ohm_.assign(bound_layers_.size(), 0.0);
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
    for (const auto& v : raw_vias_) {
      if (v.resistance_ohm <= 0.0) continue;
      const int32_t vb = matchLayerNameToRaw(v.bottom_layer);
      const int32_t vt = matchLayerNameToRaw(v.top_layer);
      if ((vb == r_lo && vt == r_hi) || (vb == r_hi && vt == r_lo)) {
        via_res_step_ohm_[l] = v.resistance_ohm;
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
  return static_cast<double>(span) * static_cast<double>(cuts) * params_.via_cut_cap_ff * 1e-15;
}

double CapTable3DModel::layerResOhmPerM(int32_t layer) const {
  if (!loaded_ || bound_layers_.empty()) return 0.0;
  const int32_t l = std::clamp(layer, 0, static_cast<int32_t>(bound_layers_.size()) - 1);
  return bound_layers_[static_cast<size_t>(l)].res_ohm_per_m;
}

double CapTable3DModel::layerResOhmPerM(int32_t layer, double temp_c,
                                        ResistanceWidthConvention width_conv) const {
  if (!loaded_ || bound_layers_.empty()) return 0.0;
  const int32_t l = std::clamp(layer, 0, static_cast<int32_t>(bound_layers_.size()) - 1);
  const auto& bl = bound_layers_[static_cast<size_t>(l)];
  if (bl.raw_idx < 0 || static_cast<size_t>(bl.raw_idx) >= raw_layers_.size()) {
    return bl.res_ohm_per_m;
  }
  const auto& rl = raw_layers_[static_cast<size_t>(bl.raw_idx)];
  const double r_sq = rl.sheet_res.atTemperature(temp_c);
  if (!(r_sq > 0.0)) return bl.res_ohm_per_m;
  const double width_um =
      (width_conv == ResistanceWidthConvention::kTechnologyEffectiveWidth && rl.min_width_um > 0.0)
          ? rl.min_width_um
          : ((bl.nom_width_um > 0.0) ? bl.nom_width_um : rl.min_width_um);
  if (!(width_um > 0.0)) return bl.res_ohm_per_m;
  return (r_sq / width_um) * 1e6;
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
  return r;
}

}  // namespace ecc_placeopt::parasitics
