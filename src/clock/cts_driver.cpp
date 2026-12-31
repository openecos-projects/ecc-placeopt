// SPDX-License-Identifier: MIT
#include "ecc_placeopt/clock/cts_driver.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <unordered_set>

#include "PlaceoptSession.h"
#include "ecc_placeopt/parasitics/captbl_3d_model.hpp"

namespace ecc_placeopt::clock {

std::vector<std::string> discoverCtsInverterMasters(const ieco::DesignView& design,
                                                    const ieco::TimingView& timing,
                                                    const std::vector<std::string>& configured_buffers,
                                                    bool respect_dont_use) {
  if (!design.isAttached() || !timing.isAttached() || configured_buffers.empty()) return {};

  std::unordered_set<std::string> configured_set(configured_buffers.begin(),
                                                 configured_buffers.end());
  float min_buf_r = std::numeric_limits<float>::infinity();
  float max_buf_r = 0.0f;
  std::string common_vt_suffix;
  bool vt_suffix_init = false;
  bool vt_suffix_uniform = true;

  auto extractVtSuffix = [](std::string_view name) -> std::string {
    // Extract trailing alphabetic/alphanumeric VT suffix after the drive-strength digits
    // (e.g. "BUF_X12_LVT" -> "_LVT", "BUFX4_RVT" -> "_RVT"). Purely structural, zero PDK names.
    size_t i = 0;
    while (i + 1 < name.size()) {
      if ((name[i] == 'X' || name[i] == 'x' || name[i] == 'D' || name[i] == 'd') &&
          std::isdigit(static_cast<unsigned char>(name[i + 1]))) {
        size_t j = i + 1;
        while (j < name.size() &&
               (std::isdigit(static_cast<unsigned char>(name[j])) || name[j] == 'P' ||
                name[j] == 'p')) {
          ++j;
        }
        return std::string(name.substr(j));
      }
      ++i;
    }
    return {};
  };

  for (ieco::MasterId mid = 0; mid < design.numMasters(); ++mid) {
    if (!design.isMasterCore(mid)) continue;
    const std::string mname(design.masterName(mid));
    if (!configured_set.count(mname)) continue;
    if (timing.isMasterInverter(mid)) {
      // Config already includes inverters explicitly; do not mutate.
      return {};
    }
    const float r = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
    if (std::isfinite(r) && r > 0.0f) {
      min_buf_r = std::min(min_buf_r, r);
      max_buf_r = std::max(max_buf_r, r);
    }
    const std::string vt = extractVtSuffix(mname);
    if (!vt_suffix_init) {
      common_vt_suffix = vt;
      vt_suffix_init = true;
    } else if (vt != common_vt_suffix) {
      vt_suffix_uniform = false;
    }
  }
  if (!std::isfinite(min_buf_r) || max_buf_r <= 0.0f) return {};

  struct InvCand {
    std::string name;
    float r_drv = 0.0f;
    double area = 0.0;
    float in_cap = 0.0f;
    bool vt_match = false;
  };
  std::vector<InvCand> cands;
  for (ieco::MasterId mid = 0; mid < design.numMasters(); ++mid) {
    if (!design.isMasterCore(mid) || !timing.isMasterInverter(mid)) continue;
    if (respect_dont_use && design.isDontUseMaster(mid)) continue;
    const auto sz = design.masterSize(mid);
    if (sz.w <= 0 || sz.h <= 0) continue;
    const std::string mname(design.masterName(mid));
    if (configured_set.count(mname)) continue;
    std::string up = mname;
    for (char& ch : up) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    if (up.find("DLY") != std::string::npos || up.rfind("DEL", 0) == 0) continue;
    const float r = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
    if (!std::isfinite(r) || r <= 0.0f) continue;
    if (r < 0.60f * min_buf_r || r > 1.45f * max_buf_r) continue;
    float in_cap = 0.0f;
    for (const auto& t : design.masterTermNames(mid)) {
      if (!timing.masterOutputFunction(mid, t).empty()) continue;
      const float c = timing.masterPinCap(mid, t, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      if (std::isfinite(c) && c > 0.0f) {
        in_cap = c;
        break;
      }
    }
    const bool vt_match =
        !vt_suffix_uniform || common_vt_suffix.empty() || extractVtSuffix(mname) == common_vt_suffix;
    cands.push_back({mname, r, static_cast<double>(sz.area()), in_cap, vt_match});
  }
  if (cands.empty()) return {};
  const bool any_vt_match =
      std::any_of(cands.begin(), cands.end(), [](const InvCand& c) { return c.vt_match; });
  if (any_vt_match) {
    cands.erase(
        std::remove_if(cands.begin(), cands.end(), [](const InvCand& c) { return !c.vt_match; }),
        cands.end());
  }
  std::sort(cands.begin(), cands.end(), [](const InvCand& a, const InvCand& b) {
    if (std::abs(a.r_drv - b.r_drv) > 1e-3f) return a.r_drv > b.r_drv;  // weakest -> strongest
    if (a.area != b.area) return a.area < b.area;
    return a.name < b.name;
  });
  // Expose the full non-dominated Liberty drive ladder (including intermediate drives like X8/X12/X16
  // that share cell width with stronger drives while offering lower input capacitance!).
  // Drop only strictly Pareto-dominated masters in (r_drv, area, in_cap) or near-duplicates within 8%.
  std::vector<InvCand> pareto;
  pareto.reserve(cands.size());
  for (const auto& cand : cands) {
    bool dominated = false;
    for (const auto& other : cands) {
      if (&other == &cand) continue;
      const bool cap_le = (cand.in_cap <= 0.0f || other.in_cap <= 0.0f || other.in_cap <= cand.in_cap * 1.01f);
      const bool cap_lt = (cand.in_cap > 0.0f && other.in_cap > 0.0f && other.in_cap < cand.in_cap * 0.99f);
      if (other.r_drv <= cand.r_drv * 1.01f && other.area <= cand.area * 1.01 && cap_le &&
          (other.r_drv < cand.r_drv * 0.99f || other.area < cand.area * 0.99 || cap_lt)) {
        dominated = true;
        break;
      }
    }
    if (dominated) continue;
    if (!pareto.empty()) {
      const auto& prev = pareto.back();
      const bool near_r = std::abs(cand.r_drv - prev.r_drv) <= 0.08f * std::max(cand.r_drv, prev.r_drv);
      const bool near_a = std::abs(cand.area - prev.area) <= 0.08 * std::max(cand.area, prev.area);
      const bool near_c = (cand.in_cap <= 0.0f || prev.in_cap <= 0.0f ||
                           std::abs(cand.in_cap - prev.in_cap) <= 0.08f * std::max(cand.in_cap, prev.in_cap));
      if (near_r && near_a && near_c) {
        if (cand.r_drv < prev.r_drv) pareto.back() = cand;
        continue;
      }
    }
    pareto.push_back(cand);
  }
  std::vector<std::string> picked;
  picked.reserve(pareto.size());
  for (const auto& c : pareto) picked.push_back(c.name);
  return picked;
}

bool isIctsCompatibleOpenCapTabFile(const std::filesystem::path& path) {
  if (path.empty()) return false;
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) return false;
  std::ifstream probe(path, std::ios::binary);
  if (!probe) return false;
  char magic[16] = {};
  probe.read(magic, sizeof(magic));
  const auto n = probe.gcount();
  if (n <= 0) return false;
  // Reject gzip or binary signoff IRCX_CAPTAB (which require a paired itf_file in iCTS).
  if (static_cast<unsigned char>(magic[0]) == 0x1Fu) return false;
  if (n >= 11 && std::string_view(magic, 11) == "IRCX_CAPTAB") return false;
  parasitics::CapTable3DModel model;
  if (!model.loadFromFile(path)) return false;
  return model.isVersionlessNineColOpenCapTab();
}

CtsDriverResult runCtsWithLifecycle(ieco::EcoSession& session,
                                    analysis::ParasiticEstimator& parasitics,
                                    const CtsDriverOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  CtsDriverResult res;

  if (session.design().isAttached()) {
    res.insts_before = session.design().aliveInstCount();
  }

  if (opts.config_file.empty()) {
    if (!opts.allow_skip_when_no_config) {
      res.ok = false;
      res.message = "CTS config_file is empty";
      return res;
    }
    if (opts.propagate_clocks && session.timing().isAttached()) {
      session.timing().setPropagatedClock(true);
      session.timing().updateIncremental();
    }
    res.ok = true;
    res.invoked_icts = false;
    res.insts_after = res.insts_before;
    res.message = "skipped external iCTS (no config_file)";
    if (opts.propagate_clocks) res.message += "; clocks marked propagated";
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return res;
  }

  // Inspect Liberty BEFORE flushAllAndDetach() so we can auto-discover drive-matched
  // usable core inverters when cts_config.json only lists BUF masters.
  std::vector<std::string> auto_invs;
  if (opts.auto_discover_inverters && session.design().isAttached() &&
      session.timing().isAttached()) {
    std::ifstream in(opts.config_file);
    if (in) {
      try {
        nlohmann::json cfg_json;
        in >> cfg_json;
        if (cfg_json.is_object() && cfg_json.contains("buffer_type") &&
            cfg_json["buffer_type"].is_array()) {
          std::vector<std::string> bufs;
          for (const auto& item : cfg_json["buffer_type"]) {
            if (item.is_string()) bufs.push_back(item.get<std::string>());
          }
          auto_invs = discoverCtsInverterMasters(session.design(), session.timing(), bufs,
                                                 opts.respect_dont_use);
        }
      } catch (const std::exception&) {
      }
    }
  }

  // Iron Law #2 (Exclusive Writer Protocol): flush Tombstones + VDD/VSS and detach
  // all iECO sub-modules before external iCTS mutates iDB directly.
  session.flushAllAndDetach();
  parasitics.clearParasitics();

  const bool can_forward_captab =
      opts.forward_captab_to_icts && !opts.captab_file.empty() &&
      isIctsCompatibleOpenCapTabFile(opts.captab_file);

  std::filesystem::path effective_config_file = opts.config_file;
  if (!opts.sink_latency_file.empty() || !auto_invs.empty() || can_forward_captab) {
    std::ifstream in(opts.config_file);
    if (in) {
      try {
        nlohmann::json cfg_json;
        in >> cfg_json;
        if (cfg_json.is_object()) {
          bool modified = false;
          if (!opts.sink_latency_file.empty()) {
            cfg_json["sink_latency_file"] = opts.sink_latency_file.string();
            modified = true;
          }
          if (!auto_invs.empty() && cfg_json.contains("buffer_type") &&
              cfg_json["buffer_type"].is_array()) {
            for (const auto& inv : auto_invs) cfg_json["buffer_type"].push_back(inv);
            std::clog << "[iECO-CTS-INV] auto_discovered=" << auto_invs.size();
            for (const auto& inv : auto_invs) std::clog << " " << inv;
            std::clog << "\n";
            modified = true;
          }
          if (can_forward_captab && !cfg_json.contains("captab_file") &&
              !cfg_json.contains("itf_file")) {
            cfg_json["captab_file"] = opts.captab_file.string();
            if (std::isfinite(opts.rc_temperature_c) && !cfg_json.contains("rc_temperature_c")) {
              cfg_json["rc_temperature_c"] = opts.rc_temperature_c;
            }
            std::clog << "[iECO-CTS-RC] forwarded calibrated OPEN_CAPTAB to iCTS: "
                      << opts.captab_file.filename().string() << "\n";
            modified = true;
          }
          if (modified) {
            const std::filesystem::path out_dir =
                opts.work_dir.empty() ? opts.config_file.parent_path() : opts.work_dir;
            std::filesystem::create_directories(out_dir);
            const std::filesystem::path aug_cfg = out_dir / "cts_with_uskew.json";
            std::ofstream out(aug_cfg);
            if (out) {
              out << cfg_json.dump(2) << "\n";
              out.close();
              effective_config_file = aug_cfg;
            }
          }
        }
      } catch (const std::exception&) {
        // Fall back cleanly to original config if parsing fails.
      }
    }
  }

  const auto cts_status = ecc_placeopt_native::runNativeCts(effective_config_file, opts.work_dir);
  res.invoked_icts = true;
  res.has_clock_tree = cts_status.has_clock_tree;

  // Always re-attach DesignView & TimingView from current iDM/STA so the session
  // remains usable even if iCTS returned a warning/error.
  const bool d_ok = session.design().attachFromCurrentIdm();
  bool t_ok = false;
  bool min_corner_failed = false;
  if (d_ok) {
    if (opts.timing_backend == ieco::TimingBackendKind::kOpenSta) {
      ieco::OpenStaAttachConfig reattach_cfg = opts.opensta_config;
      if (reattach_cfg.min_lib_paths.empty() && !opts.min_corner_lib_paths.empty()) {
        reattach_cfg.min_lib_paths = opts.min_corner_lib_paths;
      }
      reattach_cfg.propagate_all_clocks = opts.propagate_clocks;
      t_ok = session.timing().attachFromOpenSta(reattach_cfg);
      min_corner_failed = t_ok && !reattach_cfg.min_lib_paths.empty() &&
                          !session.timing().hasDualCorner();
    } else {
      t_ok = session.timing().attachFromCurrentIsta();
      if (t_ok && !opts.min_corner_lib_paths.empty()) {
        min_corner_failed = !session.timing().loadMinCornerLiberty(opts.min_corner_lib_paths) ||
                            !session.timing().hasDualCorner();
      }
    }
  }
  if (min_corner_failed) t_ok = false;
  if (t_ok) {
    session.timing().setPropagatedClock(opts.propagate_clocks);
    session.timing().updateIncremental();
  }
  if (d_ok) {
    res.insts_after = session.design().aliveInstCount();
  }

  res.ok = cts_status.ok && d_ok && t_ok;
  res.message = cts_status.message;
  if (min_corner_failed) {
    res.message = "failed to load min-corner Liberty after iCTS";
  } else if (cts_status.ok && (!d_ok || !t_ok)) {
    res.message = "iCTS succeeded but iECO re-attach failed";
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  return res;
}

}  // namespace ecc_placeopt::clock
