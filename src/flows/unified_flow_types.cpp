// SPDX-License-Identifier: MIT
#include "ecc_placeopt/flows/unified_flow_types.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unistd.h>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/io/export_sanitizer.h"
#include "ecc_placeopt/legalizer/placement_checker.hpp"

namespace ecc_placeopt::flows {
namespace {

double computeCoreAreaUm2(const ieco::DesignView& design) {
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double inv = 1.0 / (dbu * dbu);
  double area = 0.0;
  for (uint32_t id = 0; id < design.numInstSlots(); ++id) {
    if (!design.isInstAlive(id)) continue;
    const ieco::MasterId mid = design.instMaster(id);
    if (!design.isMasterCore(mid) || design.isMasterFiller(mid) ||
        design.isMasterEndcap(mid) || design.isMasterWelltap(mid)) {
      continue;
    }
    const auto sz = design.masterSize(mid);
    area += static_cast<double>(sz.w) * static_cast<double>(sz.h) * inv;
  }
  return area;
}

int64_t computeTotalHpwlDbu(const ieco::DesignView& design) {
  int64_t total = 0;
  for (uint32_t nid = 0; nid < design.numNetSlots(); ++nid) {
    if (!design.isNetAlive(nid) || design.isClockNet(nid)) continue;
    const auto pins = design.netPins(nid);
    if (pins.size() < 2) continue;
    int32_t min_x = std::numeric_limits<int32_t>::max();
    int32_t max_x = std::numeric_limits<int32_t>::min();
    int32_t min_y = std::numeric_limits<int32_t>::max();
    int32_t max_y = std::numeric_limits<int32_t>::min();
    for (ieco::PinId p : pins) {
      if (!design.isPinAlive(p)) continue;
      const auto loc = design.pinLocation(p);
      min_x = std::min(min_x, loc.x);
      max_x = std::max(max_x, loc.x);
      min_y = std::min(min_y, loc.y);
      max_y = std::max(max_y, loc.y);
    }
    if (min_x <= max_x && min_y <= max_y) {
      total += static_cast<int64_t>(max_x - min_x) + static_cast<int64_t>(max_y - min_y);
    }
  }
  return total;
}

bool globMatch(std::string_view pattern, std::string_view text) {
  size_t p = 0, t = 0, star_p = std::string_view::npos, star_t = 0;
  while (t < text.size()) {
    if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t])) {
      ++p;
      ++t;
    } else if (p < pattern.size() && pattern[p] == '*') {
      star_p = p++;
      star_t = t;
    } else if (star_p != std::string_view::npos) {
      p = star_p + 1;
      t = ++star_t;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') ++p;
  return p == pattern.size();
}

}  // namespace

uint32_t applyDontUsePatterns(ieco::DesignView& design,
                              const std::vector<std::string>& patterns) {
  if (!design.isAttached() || patterns.empty()) return 0;
  uint32_t marked = 0;
  const uint32_t nm = design.numMasters();
  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    const std::string_view name = design.masterName(mid);
    for (const auto& pat : patterns) {
      if (!pat.empty() && globMatch(pat, name)) {
        design.setDontUseMaster(mid, true);
        ++marked;
        break;
      }
    }
  }
  return marked;
}

analysis::ParasiticEstimatorOptions buildParasiticEstimatorOptions(const UnifiedFlowConfig& cfg) {
  analysis::ParasiticEstimatorOptions pe_opts;
  pe_opts.layer_rc_override = cfg.setup_layer_rc;
  pe_opts.early_layer_rc_override = cfg.hold_layer_rc;
  pe_opts.strict_captbl = cfg.strict_captbl;
  pe_opts.captbl_file = cfg.captbl_file;
  pe_opts.early_captbl_file = cfg.early_captbl_file;
  pe_opts.early_captbl_resistance_only = cfg.early_captbl_resistance_only;
  pe_opts.late_temperature_c = cfg.late_temperature_c;
  pe_opts.early_temperature_c = cfg.early_temperature_c;
  pe_opts.gr_setup_use_lef_rc = cfg.gr_setup_use_lef_rc;
  pe_opts.signal_res_ohm_per_m = cfg.setup_place_res_ohm_per_m;
  pe_opts.signal_cap_f_per_m = cfg.setup_place_cap_f_per_m;
  pe_opts.early_signal_res_ohm_per_m = cfg.hold_place_res_ohm_per_m;
  pe_opts.early_signal_cap_f_per_m = cfg.hold_place_cap_f_per_m;
  return pe_opts;
}

void applySizerCapTableConfig(const nlohmann::json& j, UnifiedFlowConfig& cfg) {
  if (cfg.captbl_file.empty() && j.contains("captbl") && j["captbl"].is_string()) {
    cfg.captbl_file = j["captbl"].get<std::string>();
  }
  if (cfg.early_captbl_file.empty() && j.contains("early_captbl") && j["early_captbl"].is_string()) {
    cfg.early_captbl_file = j["early_captbl"].get<std::string>();
    cfg.early_captbl_resistance_only = false;
  }
  if (cfg.early_captbl_file.empty() && j.contains("early_res_captbl") &&
      j["early_res_captbl"].is_string()) {
    cfg.early_captbl_file = j["early_res_captbl"].get<std::string>();
    cfg.early_captbl_resistance_only = true;
  }
  auto readTempC = [](const nlohmann::json& obj, const char* k1, const char* k2, double& dst) {
    for (const char* key : {k1, k2}) {
      const auto it = obj.find(key);
      if (it == obj.end() || !it->is_number()) continue;
      const double value = it->get<double>();
      if (std::isfinite(value)) {
        dst = value;
        return;
      }
    }
  };
  readTempC(j, "late_temp_c", "late_temperature_c", cfg.late_temperature_c);
  readTempC(j, "early_temp_c", "early_temperature_c", cfg.early_temperature_c);
  if (j.contains("setup_stage") && j["setup_stage"].is_object()) {
    readTempC(j["setup_stage"], "late_temp_c", "temperature_c", cfg.late_temperature_c);
  }
  if (j.contains("hold_stage") && j["hold_stage"].is_object()) {
    readTempC(j["hold_stage"], "early_temp_c", "temperature_c", cfg.early_temperature_c);
  }
}

bool loadSizerRcConfigJson(const std::filesystem::path& sizer_json_path,
                           const ieco::DesignView& design,
                           UnifiedFlowConfig& cfg) {
  std::ifstream ifs(sizer_json_path);
  if (!ifs.is_open()) return false;
  nlohmann::json j;
  ifs >> j;

  const auto& rlayers = design.routingLayers();
  auto parseStageRc = [&](const nlohmann::json& gr_rc,
                          std::vector<ieco::LayerRcEntry>& out_layers) {
    if (!gr_rc.is_object()) return;
    if (rlayers.empty()) return;
    out_layers.assign(rlayers.size(), ieco::LayerRcEntry{});
    if (gr_rc.contains("layers") && gr_rc["layers"].is_object()) {
      const auto& lobj = gr_rc["layers"];
      for (size_t i = 0; i < rlayers.size(); ++i) {
        auto it = lobj.find(rlayers[i].name);
        if (it != lobj.end() && it->is_object()) {
          if (it->contains("resistance_ohm_per_um")) {
            out_layers[i].res_ohm_per_m = (*it)["resistance_ohm_per_um"].get<double>() * 1e6;
          }
          if (it->contains("capacitance_pf_per_um")) {
            out_layers[i].cap_f_per_m = (*it)["capacitance_pf_per_um"].get<double>() * 1e-6;
          }
        }
      }
    }
    if (gr_rc.contains("vias") && gr_rc["vias"].is_object()) {
      const auto& vobj = gr_rc["vias"];
      // Map VIA1 -> layer 0 (MET1->MET2), VIA2 -> layer 1 (MET2->MET3), etc.
      for (size_t i = 0; i < rlayers.size(); ++i) {
        const std::string vname = "VIA" + std::to_string(i + 1);
        if (vobj.contains(vname) && vobj[vname].contains("resistance_ohm")) {
          out_layers[i].via_res_ohm = vobj[vname]["resistance_ohm"].get<double>();
        }
      }
    }
  };

  auto parsePlacementRc = [](const nlohmann::json& stage, double& r, double& c) {
    const auto it = stage.find("placement_wire_rc");
    if (it == stage.end() || !it->is_object()) return;
    if (it->contains("resistance_ohm_per_um")) {
      r = (*it)["resistance_ohm_per_um"].get<double>() * 1e6;
    }
    if (it->contains("capacitance_pf_per_um")) {
      c = (*it)["capacitance_pf_per_um"].get<double>() * 1e-6;
    }
  };

  if (j.contains("setup_stage") && j["setup_stage"].is_object()) {
    const auto& ss = j["setup_stage"];
    parsePlacementRc(ss, cfg.setup_place_res_ohm_per_m, cfg.setup_place_cap_f_per_m);
    if (ss.contains("global_routing_rc")) {
      parseStageRc(ss["global_routing_rc"], cfg.setup_layer_rc);
    }
    auto parseJsonMargin = [](double v) -> float {
      if (!std::isfinite(v) || v <= 0.0) return 0.0f;
      const double frac = (v > 1.0 && v < 100.0) ? (v / 100.0) : v;
      return static_cast<float>(std::clamp(frac, 0.0, 0.49));
    };
    if (ss.contains("slew_margin") && ss["slew_margin"].is_number() && cfg.slew_margin <= 0.0f) {
      cfg.slew_margin = parseJsonMargin(ss["slew_margin"].get<double>());
    }
    if (ss.contains("cap_margin") && ss["cap_margin"].is_number() && cfg.cap_margin <= 0.0f) {
      cfg.cap_margin = parseJsonMargin(ss["cap_margin"].get<double>());
    }
  }
  if (j.contains("hold_stage") && j["hold_stage"].is_object()) {
    const auto& hs = j["hold_stage"];
    if (hs.contains("hold_margin") && hs["hold_margin"].is_number() && cfg.hold_margin_s <= 0.0f) {
      cfg.hold_margin_s = static_cast<float>(hs["hold_margin"].get<double>() * 1e-9);
    }
    if (hs.contains("global_routing_rc")) {
      parseStageRc(hs["global_routing_rc"], cfg.hold_layer_rc);
    }
    parsePlacementRc(hs, cfg.hold_place_res_ohm_per_m, cfg.hold_place_cap_f_per_m);
  }
  if (j.contains("dont_use") && j["dont_use"].is_array()) {
    for (const auto& item : j["dont_use"]) {
      if (!item.is_string()) continue;
      const auto& pattern = item.get_ref<const std::string&>();
      auto& patterns = cfg.dont_use_patterns;
      if (std::find(patterns.begin(), patterns.end(), pattern) == patterns.end()) {
        patterns.push_back(pattern);
      }
    }
  }
  applySizerCapTableConfig(j, cfg);
  if (cfg.max_fanout <= 0.0f && j.contains("max_fanout") && j["max_fanout"].is_number()) {
    const double mf = j["max_fanout"].get<double>();
    if (std::isfinite(mf) && mf > 0.0 && mf <= std::numeric_limits<float>::max()) {
      cfg.max_fanout = static_cast<float>(mf);
    }
  }
  if (j.contains("max_utilization") && j["max_utilization"].is_number()) {
    const double mu = j["max_utilization"].get<double>();
    if (std::isfinite(mu) && mu > 0.0 && mu <= 1.0) cfg.max_utilization = mu;
  }
  auto resolveJsonLayer = [&](const nlohmann::json& val) -> int32_t {
    if (val.is_number_integer()) {
      const int32_t idx = val.get<int32_t>();
      return (idx >= 0 && static_cast<size_t>(idx) < rlayers.size()) ? idx : -1;
    }
    if (val.is_string()) {
      const std::string name = val.get<std::string>();
      for (const auto& rl : rlayers) {
        if (rl.name == name) return rl.layer_index;
      }
      int32_t idx = -1;
      const auto [end, ec] = std::from_chars(name.data(), name.data() + name.size(), idx);
      if (ec == std::errc{} && end == name.data() + name.size() &&
          idx >= 0 && static_cast<size_t>(idx) < rlayers.size()) return idx;
    }
    return -1;
  };
  if (cfg.min_route_layer <= 0 && j.contains("min_route_layer")) {
    const int32_t idx = resolveJsonLayer(j["min_route_layer"]);
    if (idx >= 0) cfg.min_route_layer = idx;
  }
  if (cfg.max_route_layer < 0 && j.contains("max_route_layer")) {
    const int32_t idx = resolveJsonLayer(j["max_route_layer"]);
    if (idx >= 0) cfg.max_route_layer = idx;
  }
  return true;
}

std::string clockPolicyName(ClockPolicy policy) {
  switch (policy) {
    case ClockPolicy::kAuto: return "auto";
    case ClockPolicy::kIdeal: return "ideal";
    case ClockPolicy::kPropagated: return "propagated";
    case ClockPolicy::kNone: return "none";
  }
  throw std::invalid_argument("invalid clock policy");
}

ClockPolicy parseClockPolicy(const std::string& raw) {
  std::string name = raw;
  for (char& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (name == "auto") return ClockPolicy::kAuto;
  if (name == "ideal") return ClockPolicy::kIdeal;
  if (name == "propagated") return ClockPolicy::kPropagated;
  if (name == "none") return ClockPolicy::kNone;
  throw std::invalid_argument("invalid clock policy: " + raw);
}

bool FlowStageProgress::start() const {
  if (cfg.progress_fn) cfg.progress_fn(stage, "stage_start", "");
  return !cancelled();
}

bool FlowStageProgress::cancelled() const {
  if (telemetry.cancelled) return true;
  if (!cfg.cancel_requested_fn || !cfg.cancel_requested_fn()) return false;
  telemetry.cancelled = true;
  telemetry.ok = false;
  telemetry.completed = false;
  telemetry.failure_reason = "cancelled_by_signal";
  telemetry.terminal_stage = stage == "detailed_route" ? "detailed_route_failed" : stage;
  if (cfg.progress_fn) cfg.progress_fn(stage, "cancelled", telemetry.failure_reason);
  return true;
}

bool FlowStageProgress::finish(const std::string& failure) const {
  const bool dr = stage == "detailed_route" || stage == "detailed_route_handoff";
  if (!failure.empty()) {
    telemetry.ok = false;
    telemetry.completed = false;
    telemetry.failure_reason = failure;
    telemetry.terminal_stage = dr ? "detailed_route_failed" : stage;
  } else {
    telemetry.terminal_stage = stage;
    telemetry.metrics_stage = dr ? "pre_dr" : stage;
  }
  if (cancelled()) return false;
  if (cfg.progress_fn) cfg.progress_fn(stage, "stage_end", failure);
  return !cancelled() && failure.empty();
}

std::string unifiedStageName(UnifiedStage stage) {
  switch (stage) {
    case UnifiedStage::kNone: return "none";
    case UnifiedStage::kPreplace: return "preplace";
    case UnifiedStage::kCoarsePlace: return "coarse_place";
    case UnifiedStage::kMidplace: return "midplace";
    case UnifiedStage::kLegalize: return "legalize";
    case UnifiedStage::kCts: return "cts";
    case UnifiedStage::kPostCts: return "post_cts";
    case UnifiedStage::kGlobalRoute: return "global_route";
    case UnifiedStage::kPostGr: return "post_gr";
    case UnifiedStage::kDetailedRoute: return "detailed_route";
  }
  return "none";
}

UnifiedStage parseUnifiedStage(const std::string& name) {
  std::string s;
  s.reserve(name.size());
  for (unsigned char c : name) {
    if (c == '-') s.push_back('_');
    else s.push_back(static_cast<char>(std::tolower(c)));
  }
  if (s == "preplace") return UnifiedStage::kPreplace;
  if (s == "coarse_place" || s == "coarse_gp" || s == "gp") return UnifiedStage::kCoarsePlace;
  if (s == "midplace") return UnifiedStage::kMidplace;
  if (s == "legalize" || s == "dp" || s == "place_opt") return UnifiedStage::kLegalize;
  if (s == "cts") return UnifiedStage::kCts;
  if (s == "post_cts" || s == "ccopt") return UnifiedStage::kPostCts;
  if (s == "global_route" || s == "gr") return UnifiedStage::kGlobalRoute;
  if (s == "post_gr" || s == "route_opt") return UnifiedStage::kPostGr;
  if (s == "detailed_route" || s == "dr") return UnifiedStage::kDetailedRoute;
  return UnifiedStage::kNone;
}

std::string UnifiedFlowTelemetry::toJsonString(int indent) const {
  nlohmann::json j;
  j["design_name"] = design_name;
  j["ok"] = ok;
  j["completed"] = completed;
  j["terminal_stage"] = terminal_stage;
  j["executed_gp"] = executed_gp;
  j["invoked_icts"] = invoked_icts;
  j["legal"] = legal;
  j["legal_violations"] = legal_violations;
  j["sta_backend"] = sta_backend;
  j["rc_provenance"] = rc_provenance;
  j["metrics_stage"] = metrics_stage;
  j["min_corner_active"] = min_corner_active;
  j["cancelled"] = cancelled;
  j["clock_tree_exported"] = clock_tree_exported;
  if (!clock_tree_out_dir.empty()) j["clock_tree_out_dir"] = clock_tree_out_dir;
  if (!failure_reason.empty()) j["failure_reason"] = failure_reason;
  j["stopped_after"] = stopped_after;
  j["total_wall_ms"] = total_wall_ms;
  if (dr_summary_available) {
    j["dr_drc_clean"] = dr_drc_clean;
    j["dr_total_violations"] = dr_total_violations;
  }
  j["stages"] = nlohmann::json::array();
  for (const auto& st : stages) {
    nlohmann::json sj;
    sj["stage"] = st.stage;
    sj["wall_ms"] = st.wall_ms;
    sj["setup_wns_ps"] = st.setup_wns_ps;
    sj["setup_tns_ps"] = st.setup_tns_ps;
    sj["hold_wns_ps"] = st.hold_wns_ps;
    sj["hold_tns_ps"] = st.hold_tns_ps;
    sj["drv_slew"] = st.drv_slew;
    sj["drv_cap"] = st.drv_cap;
    sj["drv_fanout"] = st.drv_fanout;
    sj["legal"] = st.legal;
    sj["legal_violations"] = st.legal_violations;
    sj["alive_insts"] = st.alive_insts;
    sj["area_um2"] = st.area_um2;
    sj["wirelength_dbu"] = st.wirelength_dbu;
    sj["gr_overflow"] = st.gr_overflow;
    if (!st.dr_mode.empty()) {
      sj["dr_mode"] = st.dr_mode;
      sj["metrics_stage"] = "pre_dr";
    }
    if (st.dr_summary_available) {
      sj["dr_drc_clean"] = (st.dr_total_violations == 0);
      sj["dr_within_net_violations"] = st.dr_within_net_violations;
      sj["dr_among_net_violations"] = st.dr_among_net_violations;
      sj["dr_total_violations"] = st.dr_total_violations;
      sj["dr_via_count"] = st.dr_via_count;
      sj["dr_patch_count"] = st.dr_patch_count;
      sj["dr_wirelength_um"] = st.dr_wirelength_um;
    }
    if (!st.checkpoint_def.empty()) sj["checkpoint_def"] = st.checkpoint_def;
    if (!st.checkpoint_verilog.empty()) sj["checkpoint_verilog"] = st.checkpoint_verilog;
    j["stages"].push_back(std::move(sj));
  }
  return j.dump(indent);
}

void emitOpenStaNoticeOnce() {
  static std::once_flag once;
  std::call_once(once, []() {
    if (ieco::TimingView::isOpenStaAvailable()) {
      std::cout << "[ecc-placeopt] Notice: linked with OpenSTA (GPLv3).\n";
    }
  });
}

bool UnifiedFlowTelemetry::writeJsonFile(const std::filesystem::path& path) const {
  if (path.empty()) return false;
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
  }
  std::ofstream ofs(path);
  if (!ofs) return false;
  ofs << toJsonString(2) << '\n';
  return ofs.good();
}

StageTelemetry captureStageTelemetry(const ieco::EcoSession& session,
                                     const std::string& stage_name, double wall_ms) {
  StageTelemetry st;
  st.stage = stage_name;
  st.wall_ms = wall_ms;
  if (session.timing().isAttached()) {
    const auto m = session.timing().globalMetrics();
    st.setup_wns_ps = m.setup_wns * 1e12f;
    st.setup_tns_ps = m.setup_tns * 1e12f;
    st.hold_wns_ps = m.hold_wns * 1e12f;
    st.hold_tns_ps = m.hold_tns * 1e12f;
    st.drv_slew = m.slew_violations;
    st.drv_cap = m.cap_violations;
    st.drv_fanout = m.fanout_violations;
  }
  if (session.design().isAttached()) {
    st.alive_insts = session.design().aliveInstCount();
    st.area_um2 = computeCoreAreaUm2(session.design());
    const auto rep = legalizer::checkPlacement(session.design());
    st.legal = rep.legal();
    st.legal_violations = rep.unplaced_count + rep.off_row_count + rep.off_site_count +
                          rep.wrong_orient_count + rep.out_of_row_span_count +
                          rep.overlap_count + rep.blockage_overlap_count;
    st.wirelength_dbu = session.routing().isAttached()
                            ? session.routing().totalWirelengthDbu()
                            : computeTotalHpwlDbu(session.design());
  }
  if (session.routing().isAttached()) {
    st.gr_overflow = session.routing().totalOverflow();
  }
  std::clog << "[iECO-STAGE] " << st.stage << " wall=" << (st.wall_ms * 1e-3)
            << "s wns=" << st.setup_wns_ps << "ps tns=" << st.setup_tns_ps
            << "ps hold=" << st.hold_wns_ps << "ps drv=" << st.drv_slew << "/"
            << st.drv_cap << "/" << st.drv_fanout << " insts=" << st.alive_insts
            << " legal=" << (st.legal ? 1 : 0) << "(" << st.legal_violations
            << ") ovf=" << st.gr_overflow << std::endl;
  return st;
}

bool saveStageCheckpoint(ieco::EcoSession& session, const std::filesystem::path& dir,
                         const std::string& stage_name,
                         const std::vector<std::string>& /*min_corner_lib_paths*/,
                         StageTelemetry* out_telemetry) {
  if (dir.empty()) return true;
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) return false;

  const auto norm_dir = dir.lexically_normal();
  const auto def_path = norm_dir / (stage_name + ".def");
  const auto v_path = norm_dir / (stage_name + ".v");

  static std::atomic<uint64_t> tmp_seq{0};
  auto makeTempPath = [&](const std::string& ext) -> std::filesystem::path {
    const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
    return norm_dir / ("." + stage_name + ".tmp." + std::to_string(static_cast<long>(::getpid())) +
                       "." + std::to_string(seq) + ext);
  };

  // Write via a fresh unique temp file in the destination directory and atomically
  // rename into place so an existing hardlinked checkpoint inode is never truncated.
  auto atomicWriteFile = [&](const std::filesystem::path& dst,
                             const std::string& ext,
                             auto&& writer) -> bool {
    const auto tmp_path = makeTempPath(ext);
    std::error_code wec;
    if (!writer(tmp_path)) {
      std::filesystem::remove(tmp_path, wec);
      return false;
    }
    std::filesystem::rename(tmp_path, dst, wec);
    if (wec) {
      std::filesystem::remove(tmp_path, wec);
      return false;
    }
    return true;
  };

  auto linkOrCopyAtomic = [&](const std::filesystem::path& src,
                              const std::filesystem::path& dst,
                              const std::string& ext) -> bool {
    std::error_code lec;
    if (!std::filesystem::is_regular_file(src, lec) || lec) return false;
    if (std::filesystem::exists(dst, lec) && !lec &&
        std::filesystem::equivalent(src, dst, lec) && !lec) {
      return true;
    }
    const auto tmp_path = makeTempPath(ext);
    lec.clear();
    std::filesystem::create_hard_link(src, tmp_path, lec);
    if (lec) {
      lec.clear();
      if (!std::filesystem::copy_file(
              src, tmp_path, std::filesystem::copy_options::overwrite_existing, lec) ||
          lec) {
        std::filesystem::remove(tmp_path, lec);
        return false;
      }
    }
    lec.clear();
    std::filesystem::rename(tmp_path, dst, lec);
    if (lec) {
      std::filesystem::remove(tmp_path, lec);
      return false;
    }
    return true;
  };

  struct CheckpointReuseCache {
    const ieco::EcoSession* session_ptr = nullptr;
    const ieco::DesignView* design_ptr = nullptr;
    const ieco::EventBus* bus_ptr = nullptr;
    std::filesystem::path dir;
    std::string design_name;
    ieco::BoxDbu die_box{};
    ieco::BoxDbu core_box{};
    int32_t dbu_per_micron = 0;
    size_t row_count = 0;
    size_t routing_layer_count = 0;
    size_t blockage_count = 0;
    uint32_t num_inst_slots = 0;
    uint32_t num_net_slots = 0;
    uint64_t structure_hash = 0;
    bool hash_valid = false;
    std::filesystem::path def_path;
    std::filesystem::path v_path;
    uintmax_t def_size = 0;
    uintmax_t v_size = 0;
    std::filesystem::file_time_type def_mtime{};
    std::filesystem::file_time_type v_mtime{};
    std::string stage_name;
  };
  static CheckpointReuseCache reuse_cache;

  const bool design_attached = session.design().isAttached();
  uint64_t cur_hash = 0;
  std::string cur_design_name;
  ieco::BoxDbu cur_die{};
  ieco::BoxDbu cur_core{};
  int32_t cur_dbu = 0;
  size_t cur_rows = 0;
  size_t cur_rlayers = 0;
  size_t cur_blockages = 0;
  uint32_t cur_inst_slots = 0;
  uint32_t cur_net_slots = 0;
  if (design_attached) {
    const auto& dv = session.design();
    cur_hash = dv.computeStructureHash();
    cur_design_name = std::string(dv.designName());
    cur_die = dv.dieBox();
    cur_core = dv.coreBox();
    cur_dbu = dv.dbuPerMicron();
    cur_rows = dv.rows().size();
    cur_rlayers = dv.routingLayers().size();
    cur_blockages = dv.placementBlockages().size();
    cur_inst_slots = dv.numInstSlots();
    cur_net_slots = dv.numNetSlots();
  }

  auto boxEqual = [](const ieco::BoxDbu& a, const ieco::BoxDbu& b) {
    return a.xl == b.xl && a.yl == b.yl && a.xh == b.xh && a.yh == b.yh;
  };
  auto cachedFileFresh = [](const std::filesystem::path& p,
                            uintmax_t expected_size,
                            std::filesystem::file_time_type expected_mtime) -> bool {
    std::error_code fec;
    if (!std::filesystem::is_regular_file(p, fec) || fec) return false;
    const auto sz = std::filesystem::file_size(p, fec);
    if (fec || sz != expected_size) return false;
    const auto mt = std::filesystem::last_write_time(p, fec);
    return !fec && mt == expected_mtime;
  };
  auto isSafeConsecutiveTransition = [](const std::string& prev, const std::string& cur) -> bool {
    return (prev == "legalize" && cur == "cts") ||
           (prev == "cts" && cur == "post_cts") ||
           (prev == "post_cts" && cur == "global_route") ||
           (prev == "post_gr" && cur == "pre_dr");
  };

  // Deduplicate byte-identical DEF/Verilog checkpoints (e.g. post_cts -> global_route,
  // post_gr -> pre_dr) ONLY within the same session, design geometry, directory, safe
  // consecutive stage transition, and unchanged physical/netlist structure hash.
  const bool same_design_identity =
      design_attached && reuse_cache.hash_valid && reuse_cache.session_ptr == &session &&
      reuse_cache.design_ptr == &session.design() &&
      reuse_cache.bus_ptr == &session.eventBus() &&
      reuse_cache.dir == norm_dir && reuse_cache.design_name == cur_design_name &&
      boxEqual(reuse_cache.die_box, cur_die) && boxEqual(reuse_cache.core_box, cur_core) &&
      reuse_cache.dbu_per_micron == cur_dbu && reuse_cache.row_count == cur_rows &&
      reuse_cache.routing_layer_count == cur_rlayers &&
      reuse_cache.blockage_count == cur_blockages &&
      reuse_cache.num_inst_slots == cur_inst_slots &&
      reuse_cache.num_net_slots == cur_net_slots &&
      reuse_cache.structure_hash == cur_hash &&
      isSafeConsecutiveTransition(reuse_cache.stage_name, stage_name) &&
      cachedFileFresh(reuse_cache.def_path, reuse_cache.def_size, reuse_cache.def_mtime) &&
      cachedFileFresh(reuse_cache.v_path, reuse_cache.v_size, reuse_cache.v_mtime);

  if (stage_name != "final" && same_design_identity &&
      linkOrCopyAtomic(reuse_cache.def_path, def_path, ".def") &&
      linkOrCopyAtomic(reuse_cache.v_path, v_path, ".v")) {
    if (out_telemetry) {
      out_telemetry->checkpoint_def = def_path.string();
      out_telemetry->checkpoint_verilog = v_path.string();
    }
    return true;
  }

  // Flush DesignView edits in place to iDB while keeping DesignView, TimingView, and
  // resident iRT GlobalRouter alive in memory (avoiding redundant re-attach & double GR).
  if (design_attached && !session.design().flushToIdb()) return false;
  const bool def_ok = atomicWriteFile(def_path, ".def", [design_attached](const std::filesystem::path& p) {
    return io::exportCleanDef(p, /*allow_prune=*/!design_attached);
  });

  // Detailed routing (iRT) only adds routing geometry and never edits Verilog netlist
  // connectivity; reuse pre_dr.v when saving final.{def,v} if present in the same session/dir.
  bool v_ok = false;
  if (stage_name == "final" && !design_attached && reuse_cache.session_ptr == &session &&
      reuse_cache.design_ptr == &session.design() &&
      reuse_cache.bus_ptr == &session.eventBus() &&
      reuse_cache.dir == norm_dir && reuse_cache.stage_name == "pre_dr" &&
      cachedFileFresh(reuse_cache.v_path, reuse_cache.v_size, reuse_cache.v_mtime)) {
    // Final outputs must stay independent even when replacing an old hard link.
    v_ok = atomicWriteFile(v_path, ".v", [&](const std::filesystem::path& p) {
      std::error_code copy_ec;
      return std::filesystem::copy_file(reuse_cache.v_path, p, copy_ec);
    });
  }
  if (!v_ok) {
    v_ok = atomicWriteFile(v_path, ".v", [design_attached](const std::filesystem::path& p) {
      return io::exportCleanVerilog(p, /*allow_prune=*/!design_attached);
    });
  }

  if (def_ok && v_ok) {
    std::error_code sec;
    reuse_cache.session_ptr = &session;
    reuse_cache.design_ptr = &session.design();
    reuse_cache.bus_ptr = &session.eventBus();
    reuse_cache.dir = norm_dir;
    reuse_cache.design_name = cur_design_name;
    reuse_cache.die_box = cur_die;
    reuse_cache.core_box = cur_core;
    reuse_cache.dbu_per_micron = cur_dbu;
    reuse_cache.row_count = cur_rows;
    reuse_cache.routing_layer_count = cur_rlayers;
    reuse_cache.blockage_count = cur_blockages;
    reuse_cache.num_inst_slots = cur_inst_slots;
    reuse_cache.num_net_slots = cur_net_slots;
    reuse_cache.structure_hash = cur_hash;
    reuse_cache.hash_valid = design_attached;
    reuse_cache.def_path = def_path;
    reuse_cache.v_path = v_path;
    reuse_cache.def_size = std::filesystem::file_size(def_path, sec);
    reuse_cache.def_mtime = std::filesystem::last_write_time(def_path, sec);
    reuse_cache.v_size = std::filesystem::file_size(v_path, sec);
    reuse_cache.v_mtime = std::filesystem::last_write_time(v_path, sec);
    reuse_cache.stage_name = stage_name;
  } else {
    reuse_cache = CheckpointReuseCache{};
  }

  if (out_telemetry) {
    if (def_ok) out_telemetry->checkpoint_def = def_path.string();
    if (v_ok) out_telemetry->checkpoint_verilog = v_path.string();
  }
  return def_ok && v_ok;
}

uint32_t syncClockNetFlagsFromTiming(ieco::DesignView& design,
                                     const ieco::TimingView& timing) {
  if (!design.isAttached() || !timing.isAttached()) return 0u;
  uint32_t marked = 0u;
  const uint32_t nn = design.numNetSlots();
  for (ieco::NetId nid = 0; nid < nn; ++nid) {
    if (!design.isNetAlive(nid) || design.isClockNet(nid)) continue;
    if (timing.isClockNet(nid)) {
      design.setClockNet(nid, true);
      ++marked;
    }
  }
  return marked;
}

void syncStageParasitics(ieco::EcoSession& session,
                         analysis::ParasiticEstimator& parasitics,
                         uint32_t max_ovf_iters,
                         bool include_clocks) {
  if (!session.design().isAttached() || !session.timing().isAttached()) return;
  auto& routing = session.routing();
  auto& timing = session.timing();
  // Extracting clock RC must not change the timing clock policy.
  const bool prop_clk = timing.isPropagatedClock();
  if (routing.isAttached()) {
    if (routing.dirtyNetCount() > 0) {
      routing.updateDirtyNets(max_ovf_iters);
    }
    parasitics.setRoutingView(&routing);
    parasitics.estimateAllGlobalRouteRc();
    parasitics.setSource(analysis::ParasiticsSrc::kGlobalRouting);
    if (prop_clk) timing.setPropagatedClock(true);
    timing.updateIncremental();
    return;
  }
  parasitics.estimateAllPlacementRc(include_clocks || prop_clk);
  timing.updateIncremental();
}

EarlyExactEgrScope::EarlyExactEgrScope(ieco::EcoSession& session,
                                       analysis::ParasiticEstimator& parasitics,
                                       const UnifiedFlowConfig& cfg,
                                       bool route_clock_nets,
                                       const char* stage_tag)
    : session_(session), parasitics_(parasitics), route_clock_nets_(route_clock_nets) {
  if (cfg.clock_policy == ClockPolicy::kPropagated) {
    route_clock_nets_ = true;
  } else if (cfg.clock_policy == ClockPolicy::kIdeal || cfg.clock_policy == ClockPolicy::kNone) {
    route_clock_nets_ = false;
  }
  if (!cfg.use_exact_egr || !cfg.enable_early_exact_egr) return;
  if (!session_.design().isAttached() || !session_.timing().isAttached()) return;
  if (session_.routing().isAttached()) return;
  if (parasitics_.source() == analysis::ParasiticsSrc::kSpef) return;
  // Need at least 3 routing layers (e.g. M1 + active H/V pair) for meaningful 3D GR;
  // synthetic 2-layer unit-test fixtures stay cleanly on 2D placement Steiner RC.
  if (session_.design().routingLayers().size() < 3) return;

  ieco::RoutingConfig rcfg;
  rcfg.use_exact_egr = true;
  rcfg.bottom_layer = cfg.min_route_layer;
  rcfg.top_layer = cfg.max_route_layer;
  rcfg.route_clock_nets = route_clock_nets_;
  rcfg.max_overflow_iters = std::min<uint32_t>(cfg.gr_max_overflow_iters, 3u);
  rcfg.max_routable_signal_fanout = parasitics_.options().max_detailed_rc_fanout;
  if (cfg.gr_setup_use_lef_rc || !cfg.setup_layer_rc.empty() || !cfg.hold_layer_rc.empty() ||
      cfg.early_captbl_resistance_only) {
    parasitics_.configureRoutingRc(rcfg);
  }
  rcfg.rt_overrides = cfg.rt_overrides;
  if (!cfg.rt_config_file.empty()) {
    rcfg.rt_config_file = cfg.rt_config_file.string();
  }
  if (!rcfg.rt_overrides.count("-thread_number") && cfg.opensta_config.thread_count > 0) {
    rcfg.rt_overrides["-thread_number"] = std::to_string(cfg.opensta_config.thread_count);
  }

  // Align authoritative SDC clock-net flags into DesignView/iDB before ExactEgr imports
  // iDB so unbuffered pre-CTS clock trunks and SDC-clocked ICG outputs are never treated
  // as giant FO>100 signal nets when `route_clock_nets == false`.
  (void)syncClockNetFlagsFromTiming(session_.design(), session_.timing());

  if (session_.routing().attachFromGlobalRoute(rcfg) && session_.routing().isUsingExactEgr()) {
    owned_ = true;
    parasitics_.setRoutingView(&session_.routing());
    parasitics_.estimateAllGlobalRouteRc();
    parasitics_.setSource(analysis::ParasiticsSrc::kGlobalRouting);
    if (session_.timing().isPropagatedClock()) {
      session_.timing().setPropagatedClock(true);
    }
    session_.timing().updateIncremental();
    const auto m = session_.timing().globalMetrics();
    std::clog << "[iECO-EARLY-GR] stage=" << (stage_tag ? stage_tag : "unknown")
              << " router=exact_egr clocks=" << (route_clock_nets_ ? 1 : 0)
              << " ovf=" << session_.routing().totalOverflow()
              << " wns=" << (m.setup_wns * 1e12f) << "ps"
              << " tns=" << (m.setup_tns * 1e9f) << "ns\n";
  } else {
    if (session_.routing().isAttached()) {
      session_.routing().detach();
    }
    parasitics_.setRoutingView(nullptr);
  }
}

EarlyExactEgrScope::~EarlyExactEgrScope() {
  if (!owned_) return;
  parasitics_.setRoutingView(nullptr);
  if (session_.routing().isAttached()) {
    session_.routing().detach();
  }
  if (parasitics_.source() == analysis::ParasiticsSrc::kGlobalRouting) {
    parasitics_.setSource(analysis::ParasiticsSrc::kPlacement);
  }
}

void EarlyExactEgrScope::sync(uint32_t max_ovf_iters, bool include_clocks) const {
  syncStageParasitics(session_, parasitics_, max_ovf_iters,
                      include_clocks || route_clock_nets_);
}

EarlyFastEgrScope::EarlyFastEgrScope(ieco::EcoSession& session,
                                     analysis::ParasiticEstimator& parasitics,
                                     const UnifiedFlowConfig& cfg,
                                     bool route_clock_nets,
                                     const char* stage_tag)
    : session_(session),
      parasitics_(parasitics),
      num_threads_(std::max(1, cfg.opensta_config.thread_count)),
      min_route_layer_(cfg.min_route_layer),
      max_route_layer_(cfg.max_route_layer),
      route_clock_nets_(route_clock_nets) {
  if (cfg.clock_policy == ClockPolicy::kPropagated) {
    route_clock_nets_ = true;
  } else if (cfg.clock_policy == ClockPolicy::kIdeal || cfg.clock_policy == ClockPolicy::kNone) {
    route_clock_nets_ = false;
  }
  if (!cfg.use_exact_egr || !cfg.enable_early_exact_egr) return;
  if (!session_.design().isAttached() || !session_.timing().isAttached()) return;
  if (session_.routing().isAttached()) return;
  if (parasitics_.source() == analysis::ParasiticsSrc::kSpef) return;
  if (session_.design().routingLayers().size() < 2) return;

  (void)syncClockNetFlagsFromTiming(session_.design(), session_.timing());

  if (parasitics_.estimateAllFastEgrRc(route_clock_nets_, num_threads_, min_route_layer_,
                                       max_route_layer_, &summary_)) {
    if (session_.timing().isPropagatedClock()) {
      session_.timing().setPropagatedClock(true);
    }
    session_.timing().updateIncremental();
    const auto m = session_.timing().globalMetrics();
    std::clog << "[iECO-EARLY-GR] stage=" << (stage_tag ? stage_tag : "unknown")
              << " router=fast_egr clocks=" << (route_clock_nets_ ? 1 : 0)
              << " ovf=" << summary_.total_overflow_tracks
              << " wns=" << (m.setup_wns * 1e12f) << "ps"
              << " tns=" << (m.setup_tns * 1e9f) << "ns"
              << " elapsed_ms=" << summary_.elapsed_ms << "\n";
  }
}

void EarlyFastEgrScope::sync(uint32_t max_ovf_iters, bool include_clocks) {
  if (session_.routing().isAttached()) {
    syncStageParasitics(session_, parasitics_, max_ovf_iters,
                        include_clocks || route_clock_nets_);
    return;
  }
  if (!session_.design().isAttached() || !session_.timing().isAttached()) return;
  const bool do_clocks = include_clocks || route_clock_nets_ || session_.timing().isPropagatedClock();
  if (parasitics_.estimateAllFastEgrRc(do_clocks, num_threads_, min_route_layer_,
                                       max_route_layer_, &summary_)) {
    if (session_.timing().isPropagatedClock()) {
      session_.timing().setPropagatedClock(true);
    }
    session_.timing().updateIncremental();
    return;
  }
  syncStageParasitics(session_, parasitics_, max_ovf_iters, do_clocks);
}

}  // namespace ecc_placeopt::flows
