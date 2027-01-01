// SPDX-License-Identifier: MIT
// Verifies CLI --help / -h / --version / error exit codes, 100% usage parity
// for key unified-flow and CapTable3D flags, PDK-agnostic buffer defaults, and
// loadSizerRcConfigJson() parsing of RC, CapTable3D, temperature, and margin fields.

#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/flows/detailed_place_timing.h>
#include <ecc_placeopt/flows/place_opt_unified.hpp>
#include <ecc_placeopt/flows/repair_buffering.h>
#include <ecc_placeopt/flows/unified_flow_types.hpp>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_topology.h>
#include <ecc_placeopt/version.h>

#include "PlaceDBTiming.h"
#include "PlaceoptSession.h"
#include "ieco/design_view.hpp"
#include "ieco/eco_session.hpp"
#include "tiny_timing_design.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {
namespace flows = ecc_placeopt::flows;
using test_support::readText;
using test_support::writeText;
using Json = nlohmann::json;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error(msg);
}

struct Workspace {
  fs::path root;

  Workspace() {
    char pattern[] = "placeopt_parity_XXXXXX";
    check(::mkdtemp(pattern) != nullptr, "cannot create test workspace");
    root = fs::absolute(pattern);
  }
  ~Workspace() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
};

struct ScopedCurrentPath {
  fs::path previous = fs::current_path();
  explicit ScopedCurrentPath(const fs::path& path) { fs::current_path(path); }
  ~ScopedCurrentPath() {
    std::error_code ec;
    fs::current_path(previous, ec);
  }
};

struct CmdResult {
  int exit_code = -1;
  std::string output;
};

CmdResult runBinary(const std::string& bin, const std::string& args) {
  const std::string cmd = "\"" + bin + "\" " + args + " 2>&1";
  FILE* pipe = popen(cmd.c_str(), "r");
  check(pipe != nullptr, "popen failed for: " + cmd);
  std::string out;
  char buf[512];
  while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
    out += buf;
  }
  const int raw_rc = pclose(pipe);
  CmdResult res;
  res.exit_code = WIFEXITED(raw_rc) ? WEXITSTATUS(raw_rc) : raw_rc;
  res.output = std::move(out);
  return res;
}

void testCliParity(const std::string& bin) {
  // 1. --version exits 0 and reports the linked library version
  const auto ver = runBinary(bin, "--version");
  check(ver.exit_code == 0, "--version must exit 0, got " + std::to_string(ver.exit_code));
  const std::string expected_prefix = std::string("ecc-placeopt ") + ecc_placeopt::version() + " ";
  check(ver.output.rfind(expected_prefix, 0) == 0,
        "--version output must start with '" + expected_prefix + "', got: " + ver.output);
  check(ver.output.find("ECC-DreamPlace") == std::string::npos,
        "--version output must not contain legacy 'ECC-DreamPlace': " + ver.output);
  check(ver.output.find("OpenSTA (GPLv3)") == std::string::npos,
        "--version output must not emit runtime OpenSTA notice: " + ver.output);

  // 2. --help and -h both exit 0 and advertise all key production flags
  for (const char* flag : {"--help", "-h"}) {
    const auto help = runBinary(bin, flag);
    check(help.exit_code == 0, std::string(flag) + " must exit 0, got " + std::to_string(help.exit_code));
    const std::vector<std::string> required_tokens = {
        "unified_flow",
        "place_opt_unified",
        "ccopt_unified",
        "route_opt_unified",
        "--captbl",
        "--early-captbl",
        "--early-res-captbl",
        "--late-temp-c",
        "--early-temp-c",
        "--post-gr-setup-temp-c",
        "--dr-mode",
        "verified-native-gr",
        "--fail-on-dr-drc",
        "--min-route-layer",
        "--max-route-layer",
        "--sta-backend",
        "--sta-threads",
        "--sizer-config",
        "--cts-config",
        "--rt-config",
        "--enable-two-tier-hfn",
        "--enable-midplace-lowstack-resyn",
        "--cone-opt",
        "--inflation-buffering",
        "--prehold-coneopt-unlock-hold",
        "--telemetry-json",
        "--help",
        "--version",
    };
    for (const auto& tok : required_tokens) {
      check(help.output.find(tok) != std::string::npos,
            std::string(flag) + " output missing required token: " + tok);
    }
    check(help.output.find("S5B1") == std::string::npos &&
              help.output.find("--s5b1-") == std::string::npos,
          std::string(flag) + " output must not expose legacy s5b1 names");
    check(help.output.find("OpenSTA (GPLv3)") == std::string::npos,
          std::string(flag) + " output must not emit runtime OpenSTA notice");
  }

  // 3. Unsupported mode exits 2 with clean message (no legacy "not migrated yet")
  const auto bad = runBinary(bin, "--mode bogus_mode --db-config a --def b --design c --config d");
  check(bad.exit_code == 2, "unsupported mode must exit 2, got " + std::to_string(bad.exit_code));
  check(bad.output.find("unsupported mode") != std::string::npos,
        "unsupported mode stderr missing 'unsupported mode': " + bad.output);
  check(bad.output.find("not migrated yet") == std::string::npos,
        "unsupported mode stderr must not say 'not migrated yet': " + bad.output);

  // 4. Strict stage validation: unknown --resume-from / --stop-after and reversed intervals exit 2
  const auto bad_resume = runBinary(
      bin, "--mode unified_flow --db-config a --def b --design c --resume-from bogus_stage");
  check(bad_resume.exit_code == 2,
        "unknown --resume-from must exit 2, got " + std::to_string(bad_resume.exit_code));
  check(bad_resume.output.find("unknown --resume-from stage") != std::string::npos,
        "unexpected stderr for unknown --resume-from: " + bad_resume.output);

  const auto bad_stop = runBinary(
      bin, "--mode unified_flow --db-config a --def b --design c --stop-after none");
  check(bad_stop.exit_code == 2,
        "unknown --stop-after must exit 2, got " + std::to_string(bad_stop.exit_code));

  const auto rev_interval = runBinary(
      bin, "--mode unified_flow --db-config a --def b --design c --resume-from post_gr --stop-after cts");
  check(rev_interval.exit_code == 2,
        "reversed stage interval must exit 2, got " + std::to_string(rev_interval.exit_code));
  check(rev_interval.output.find("reversed stage interval") != std::string::npos,
        "unexpected stderr for reversed interval: " + rev_interval.output);

  const auto rev_mode_default = runBinary(
      bin, "--mode route_opt_unified --db-config a --def b --design c --stop-after legalize");
  check(rev_mode_default.exit_code == 2,
        "reversed mode-default interval must exit 2, got " + std::to_string(rev_mode_default.exit_code));

  // 5. Explicit CTS request without --cts-config exits 2
  const auto missing_cts_mode = runBinary(
      bin, "--mode ccopt_unified --db-config a --def b --design c");
  check(missing_cts_mode.exit_code == 2,
        "ccopt_unified without --cts-config must exit 2, got " + std::to_string(missing_cts_mode.exit_code));
  check(missing_cts_mode.output.find("--cts-config") != std::string::npos,
        "unexpected stderr for missing --cts-config: " + missing_cts_mode.output);

  const auto missing_cts_resume = runBinary(
      bin, "--mode unified_flow --db-config a --def b --design c --resume-from cts");
  check(missing_cts_resume.exit_code == 2,
        "--resume-from cts without --cts-config must exit 2, got " + std::to_string(missing_cts_resume.exit_code));

  // 6. Missing explicit RC/SPEF files fail loudly with exit 2
  for (const char* flag : {"--captbl", "--early-captbl", "--early-res-captbl", "--spef", "--min-spef"}) {
    const auto missing_rc = runBinary(
        bin, std::string("--mode unified_flow --db-config a --def b --design c ") + flag +
                 " /nonexistent_ecc_placeopt_test_file.rc");
    check(missing_rc.exit_code == 2,
          std::string("missing ") + flag + " must exit 2, got " + std::to_string(missing_rc.exit_code));
    check(missing_rc.output.find("does not exist") != std::string::npos,
          std::string("unexpected stderr for missing ") + flag + ": " + missing_rc.output);
  }

  // 7. Non-finite numeric CLI arguments exit 2
  for (const char* bad_num_args : {
           "--mode unified_flow --db-config a --def b --design c --late-temp-c nan",
           "--mode unified_flow --db-config a --def b --design c --early-temp-c inf",
           "--mode unified_flow --db-config a --def b --design c --hold-margin nan",
           "--mode unified_flow --db-config a --def b --design c --max-fanout -1",
       }) {
    const auto res = runBinary(bin, bad_num_args);
    check(res.exit_code == 2,
          std::string("non-finite/negative numeric CLI must exit 2 for: ") + bad_num_args +
              ", got " + std::to_string(res.exit_code));
  }

  // Temperature and required corner inputs are validated before opening the design.
  const std::string inputs = " --db-config missing_corner_db.json --def b --design c"
                             " --sta-backend opensta --post-gr-setup-temp-c ";
  const std::string route = "--mode route_opt_unified" + inputs;
  const std::string corner = " --post-gr-setup-sdc cold.sdc --post-gr-setup-lib cold.lib";
  for (const char* invalid : {"nan", "abc", "1e999"}) {
    const auto bad_temp = runBinary(bin, route + invalid + corner);
    check(bad_temp.exit_code == 2, "invalid post-GR temperature must fail parsing: " + bad_temp.output);
  }
  const auto wrong_mode = runBinary(bin, "--mode place_opt_unified" + inputs + "-40");
  check(wrong_mode.exit_code == 2 &&
            wrong_mode.output.find("requires unified_flow or route_opt_unified") != std::string::npos,
        "post-GR temperature must require a routing mode: " + wrong_mode.output);
  for (const char* partial : {"", " --post-gr-setup-sdc cold.sdc", " --post-gr-setup-lib cold.lib"}) {
    const auto missing = runBinary(bin, route + "-40" + partial);
    check(missing.exit_code == 2 && missing.output.find("--post-gr-setup-sdc") != std::string::npos &&
              missing.output.find("--post-gr-setup-lib") != std::string::npos,
          "post-GR temperature must require both corner inputs: " + missing.output);
  }
  const auto valid = runBinary(bin, route + "-40" + corner);
  check(valid.exit_code == 1 &&
            valid.output.find("cannot read missing_corner_db.json") != std::string::npos,
        "valid -40 C corner must reach design loading: " + valid.output);
}

void testConfigRobustnessAndTelemetry() {
  // 1. config_loader rejects malformed & non-finite route_num_bins_x / net_weighting_npaths cleanly (no UB)
  for (const char* bad_val : {"not_a_number", "nan", "inf", "1e500"}) {
    ecc_placeopt::Params p;
    p.set("route_num_bins_x", bad_val);
    bool threw = false;
    try {
      (void)ecc_placeopt::parse_placeopt_config(p);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, std::string("parse_placeopt_config must throw std::invalid_argument on route_num_bins_x=") + bad_val);
  }
  for (const char* bad_val : {"not_a_number", "nan", "inf", "1e500"}) {
    ecc_placeopt::Params p;
    p.set("net_weighting_npaths", bad_val);
    bool threw = false;
    try {
      (void)ecc_placeopt::parse_placeopt_config(p);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, std::string("parse_placeopt_config must throw std::invalid_argument on net_weighting_npaths=") + bad_val);
  }
  {
    ecc_placeopt::Params p;
    p.set("route_num_bins_x", "64");
    p.set("net_weighting_npaths", "128");
    const auto cfg = ecc_placeopt::parse_placeopt_config(p);
    check(cfg.routability.route_num_bins_x == 64, "valid route_num_bins_x='64' must parse to 64");
    check(cfg.timing.net_weighting_npaths == 128, "valid net_weighting_npaths='128' must parse to 128");
  }

  // 3. Telemetry JSON serializes metrics_stage="pre_dr", DR summary counts & checkpoint paths
  ecc_placeopt::flows::UnifiedFlowTelemetry tel;
  tel.design_name = "demo_top";
  tel.completed = true;
  tel.dr_summary_available = true;
  tel.dr_total_violations = 5;
  tel.dr_drc_clean = false;
  ecc_placeopt::flows::StageTelemetry st;
  st.stage = "detailed_route";
  st.dr_mode = "verified-native-gr";
  st.dr_summary_available = true;
  st.dr_within_net_violations = 2;
  st.dr_among_net_violations = 3;
  st.dr_total_violations = 5;
  st.dr_via_count = 42;
  st.dr_patch_count = 1;
  st.dr_wirelength_um = 123.5;
  st.checkpoint_def = "/tmp/final.def";
  st.checkpoint_verilog = "/tmp/final.v";
  tel.stages.push_back(st);
  const auto dumped = ecc_placeopt::Params::Json::parse(tel.toJsonString());
  check(dumped["dr_drc_clean"] == false && dumped["dr_total_violations"] == 5,
        "top-level telemetry must surface residual DR DRC violations");
  check(dumped["stages"].size() == 1, "telemetry must serialize 1 stage");
  check(dumped["stages"][0]["metrics_stage"] == "pre_dr",
        "DR stage telemetry must tag metrics_stage='pre_dr'");
  check(dumped["stages"][0]["dr_drc_clean"] == false &&
            dumped["stages"][0]["dr_within_net_violations"] == 2 &&
            dumped["stages"][0]["dr_among_net_violations"] == 3 &&
            dumped["stages"][0]["dr_total_violations"] == 5 &&
            dumped["stages"][0]["dr_via_count"] == 42 &&
            dumped["stages"][0]["dr_patch_count"] == 1 &&
            std::abs(dumped["stages"][0]["dr_wirelength_um"].get<double>() - 123.5) < 1e-6,
        "DR stage telemetry must serialize all post-DR summary fields");
  check(dumped["stages"][0]["checkpoint_def"] == "/tmp/final.def",
        "telemetry must serialize checkpoint_def");
  check(dumped["stages"][0]["checkpoint_verilog"] == "/tmp/final.v",
        "telemetry must serialize checkpoint_verilog");
}

void testCheckpointAtomicAndCacheScope() {
  Workspace workspace;
  const auto& work = workspace.root;
  fs::create_directory(work / "ckpt");

  const fs::path tech_lef = work / "tech.lef";
  const fs::path cell_lef = work / "cells.lef";
  const fs::path def_file = work / "design.def";
  const fs::path db_json = work / "db.json";

  {
    std::ofstream ofs(tech_lef);
    ofs << "VERSION 5.8 ;\n"
        << "UNITS DATABASE MICRONS 1000 ; END UNITS\n"
        << "LAYER M1 TYPE ROUTING ; DIRECTION HORIZONTAL ; PITCH 0.2 ; WIDTH 0.1 ; END M1\n"
        << "SITE CORE CLASS CORE ; SIZE 0.2 BY 2.0 ; END CORE\n"
        << "END LIBRARY\n";
  }
  {
    std::ofstream ofs(cell_lef);
    ofs << "VERSION 5.8 ;\n"
        << "MACRO INV_X1 CLASS CORE ; SIZE 0.4 BY 2.0 ; SITE CORE ;\n"
        << "  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A\n"
        << "  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.3 0.0 0.4 0.1 ; END END Y\n"
        << "END INV_X1\n"
        << "END LIBRARY\n";
  }
  {
    std::ofstream ofs(def_file);
    ofs << "VERSION 5.8 ;\n"
        << "DESIGN ckpt_demo ;\n"
        << "UNITS DISTANCE MICRONS 1000 ;\n"
        << "DIEAREA ( 0 0 ) ( 10000 10000 ) ;\n"
        << "ROW ROW_0 CORE 0 0 N DO 50 BY 1 STEP 200 0 ;\n"
        << "COMPONENTS 1 ;\n"
        << "  - u0 INV_X1 + PLACED ( 200 0 ) N ;\n"
        << "END COMPONENTS\n"
        << "PINS 2 ;\n"
        << "  - in + NET in + DIRECTION INPUT + PLACED ( 0 0 ) N ;\n"
        << "  - out + NET out + DIRECTION OUTPUT + PLACED ( 10000 0 ) N ;\n"
        << "END PINS\n"
        << "NETS 2 ;\n"
        << "  - in ( PIN in ) ( u0 A ) ;\n"
        << "  - out ( u0 Y ) ( PIN out ) ;\n"
        << "END NETS\n"
        << "END DESIGN\n";
  }
  {
    std::ofstream ofs(db_json);
    ofs << "{\"INPUT\":{\"tech_lef_path\":\"" << tech_lef.string()
        << "\",\"lef_paths\":[\"" << cell_lef.string() << "\"],\"def_path\":\""
        << def_file.string() << "\"}}";
  }

  check(ecc_placeopt_native::initConfig({db_json, "", ""}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef failed");
  check(ecc_placeopt_native::initLef({cell_lef}), "initLef failed");
  check(ecc_placeopt_native::readDef(def_file), "readDef failed");

  auto readText = [](const fs::path& p) {
    std::ifstream ifs(p);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
  };

  {
    ieco::EcoSession s1;
    check(s1.design().attachFromCurrentIdm(), "s1 attachFromCurrentIdm failed");
    ecc_placeopt::flows::StageTelemetry t1, t2, t3;
    check(ecc_placeopt::flows::saveStageCheckpoint(s1, work / "ckpt", "post_cts", {}, &t1),
          "saveStageCheckpoint post_cts failed");
    check(ecc_placeopt::flows::saveStageCheckpoint(s1, work / "ckpt", "global_route", {}, &t2),
          "saveStageCheckpoint global_route (dedup) failed");
    check(fs::equivalent(work / "ckpt" / "post_cts.def", work / "ckpt" / "global_route.def"),
          "unchanged stage must hardlink checkpoint DEF");

    const std::string orig_post_cts_def = readText(work / "ckpt" / "post_cts.def");
    check(orig_post_cts_def.find("( 200 0 )") != std::string::npos,
          "expected initial coordinate ( 200 0 ) in post_cts.def");

    // Mutate u0 position and overwrite global_route.def: atomic rename must NOT
    // corrupt the previously hardlinked post_cts.def inode!
    const ieco::InstId u0 = s1.design().findInst("u0");
    check(u0 != ieco::kInvalidId, "u0 not found in DesignView");
    check(s1.design().moveInst(u0, {800, 0}, ieco::Orient::kN), "moveInst u0 failed");
    check(ecc_placeopt::flows::saveStageCheckpoint(s1, work / "ckpt", "global_route", {}, &t3),
          "saveStageCheckpoint global_route (post-move) failed");
    check(!fs::equivalent(work / "ckpt" / "post_cts.def", work / "ckpt" / "global_route.def"),
          "rewritten global_route.def must have a distinct inode from post_cts.def");
    check(readText(work / "ckpt" / "post_cts.def") == orig_post_cts_def,
          "post_cts.def must remain completely intact after overwriting hardlinked sibling");
    check(readText(work / "ckpt" / "global_route.def").find("( 800 0 )") != std::string::npos,
          "rewritten global_route.def must reflect moved coordinate ( 800 0 )");
    s1.flushAllAndDetach();
  }

  // A fresh EcoSession AND a reloaded design with different geometry/name in the same
  // checkpoint dir must never reuse the prior session's hardlink cache.
  {
    ieco::EcoSession s2;
    check(s2.design().attachFromCurrentIdm(), "s2 attachFromCurrentIdm failed");
    ecc_placeopt::flows::StageTelemetry t4;
    check(ecc_placeopt::flows::saveStageCheckpoint(s2, work / "ckpt", "post_gr", {}, &t4),
          "fresh session checkpoint write failed");
    check(!fs::equivalent(work / "ckpt" / "global_route.def", work / "ckpt" / "post_gr.def"),
          "non-consecutive/fresh-session stage must not reuse prior hardlink cache");
    s2.flushAllAndDetach();
  }
  {
    ecc_placeopt_native::resetData();
    const fs::path def_file_b = work / "design_b.def";
    {
      std::ofstream ofs(def_file_b);
      ofs << "VERSION 5.8 ;\n"
          << "DESIGN ckpt_demo_b ;\n"
          << "UNITS DISTANCE MICRONS 1000 ;\n"
          << "DIEAREA ( 0 0 ) ( 20000 20000 ) ;\n"
          << "ROW ROW_0 CORE 0 0 N DO 50 BY 1 STEP 200 0 ;\n"
          << "COMPONENTS 1 ;\n"
          << "  - u0 INV_X1 + PLACED ( 800 0 ) N ;\n"
          << "END COMPONENTS\n"
          << "PINS 2 ;\n"
          << "  - in + NET in + DIRECTION INPUT + PLACED ( 0 0 ) N ;\n"
          << "  - out + NET out + DIRECTION OUTPUT + PLACED ( 20000 0 ) N ;\n"
          << "END PINS\n"
          << "NETS 2 ;\n"
          << "  - in ( PIN in ) ( u0 A ) ;\n"
          << "  - out ( u0 Y ) ( PIN out ) ;\n"
          << "END NETS\n"
          << "END DESIGN\n";
    }
    check(ecc_placeopt_native::initConfig({db_json, "", ""}), "reload initConfig failed");
    check(ecc_placeopt_native::initTechLef(tech_lef), "reload initTechLef failed");
    check(ecc_placeopt_native::initLef({cell_lef}), "reload initLef failed");
    check(ecc_placeopt_native::readDef(def_file_b), "reload readDef failed");
    ieco::EcoSession s3;
    check(s3.design().attachFromCurrentIdm(), "s3 attachFromCurrentIdm failed");
    ecc_placeopt::flows::StageTelemetry t5;
    check(ecc_placeopt::flows::saveStageCheckpoint(s3, work / "ckpt", "pre_dr", {}, &t5),
          "reloaded design checkpoint write failed");
    check(readText(work / "ckpt" / "pre_dr.def").find("DESIGN ckpt_demo_b") != std::string::npos,
          "reloaded design must write fresh DEF (not reuse prior design's cached post_gr.def)");
    s3.flushAllAndDetach();
  }

  ecc_placeopt_native::resetData();
}

void testEstimatorOptions() {
  flows::UnifiedFlowConfig cfg;
  cfg.setup_layer_rc.resize(1);
  cfg.setup_layer_rc[0].res_ohm_per_m = 1.1e6;
  cfg.hold_layer_rc.resize(2);
  cfg.hold_layer_rc[1].cap_f_per_m = 2.2e-10;
  cfg.captbl_file = "late.captab";
  cfg.early_captbl_file = "early.captab";
  cfg.setup_place_res_ohm_per_m = 2.5e6;
  cfg.setup_place_cap_f_per_m = 2.6e-10;
  cfg.hold_place_res_ohm_per_m = 1.7e6;
  cfg.hold_place_cap_f_per_m = 1.8e-10;
  for (int mask = 0; mask < 8; ++mask) {
    cfg.strict_captbl = (mask & 1) != 0;
    cfg.gr_setup_use_lef_rc = (mask & 2) != 0;
    cfg.early_captbl_resistance_only = (mask & 4) != 0;
    cfg.late_temperature_c = cfg.strict_captbl ? 125.0 : 0.0;
    cfg.early_temperature_c = cfg.gr_setup_use_lef_rc ? -40.0 : 0.0;
    const auto o = flows::buildParasiticEstimatorOptions(cfg);
    check(o.layer_rc_override.size() == 1 && o.layer_rc_override[0].res_ohm_per_m == 1.1e6 &&
              o.early_layer_rc_override.size() == 2 && o.early_layer_rc_override[1].cap_f_per_m == 2.2e-10,
          "setup/hold layer RC lost or swapped");
    check(o.signal_res_ohm_per_m == cfg.setup_place_res_ohm_per_m &&
              o.signal_cap_f_per_m == cfg.setup_place_cap_f_per_m &&
              o.early_signal_res_ohm_per_m == cfg.hold_place_res_ohm_per_m &&
              o.early_signal_cap_f_per_m == cfg.hold_place_cap_f_per_m,
          "scalar placement RC lost or swapped");
    check(o.captbl_file == cfg.captbl_file && o.early_captbl_file == cfg.early_captbl_file &&
              o.early_captbl_resistance_only == cfg.early_captbl_resistance_only &&
              o.late_temperature_c == cfg.late_temperature_c &&
              o.early_temperature_c == cfg.early_temperature_c &&
              o.strict_captbl == cfg.strict_captbl && o.gr_setup_use_lef_rc == cfg.gr_setup_use_lef_rc,
          "CapTable options mismatch for mask " + std::to_string(mask));
  }
}

void testDiscreteRcOverrides(const fs::path& path, const ieco::DesignView& design) {
  ecc_placeopt::SizingBufferingConfig d;
  bool loaded = true;
  auto resolve = [&] { return flows::buildDiscreteRcFlowConfig(d, design, &loaded); };
  auto cfg = resolve();
  check(!loaded && cfg.late_temperature_c == 25.0 && cfg.early_temperature_c == -40.0 &&
            !cfg.strict_captbl && !cfg.gr_setup_use_lef_rc, "unexpected discrete RC defaults");

  flows::applySizerCapTableConfig({{"late_temp_c", std::numeric_limits<double>::infinity()},
                                   {"early_temp_c", std::numeric_limits<double>::quiet_NaN()}}, cfg);
  check(cfg.late_temperature_c == 25.0 && cfg.early_temperature_c == -40.0,
        "non-finite temperatures must not replace defaults");
  d.s5b1_cone_opt_sizer_config = path.string();
  cfg = resolve();
  check(loaded && cfg.captbl_file == "/opt/pdk/rc/Cworst.captbl" &&
            cfg.early_captbl_file == "/opt/pdk/rc/Cbest.captbl" && cfg.early_captbl_resistance_only &&
            cfg.late_temperature_c == 125.0 && cfg.early_temperature_c == -40.0,
        "discrete RC must inherit both corners from JSON");
  d.s5b1_cone_opt_captbl_file = "override.late";
  d.s5b1_cone_opt_early_captbl_file = "override.early";
  d.s5b1_cone_opt_early_captbl_resistance_only = false;
  d.s5b1_cone_opt_late_temperature_c = 0.0;
  d.s5b1_cone_opt_early_temperature_c = 0.0;
  d.s5b1_cone_opt_strict_captbl = true;
  d.s5b1_cone_opt_gr_setup_use_lef_rc = true;
  d.s5b1_cone_opt_rt_config = "rt.json";
  d.s5b1_cone_opt_use_exact_egr = false;
  d.s5b1_cone_opt_sta_threads = 3;
  cfg = resolve();
  const auto opts = flows::buildParasiticEstimatorOptions(cfg);
  check(opts.captbl_file == "override.late" && opts.early_captbl_file == "override.early" &&
            !opts.early_captbl_resistance_only && opts.late_temperature_c == 0.0 &&
            opts.early_temperature_c == 0.0 && opts.strict_captbl && opts.gr_setup_use_lef_rc,
        "explicit paths, false and zero must override sizer JSON");
  check(!cfg.use_exact_egr && !cfg.enable_early_exact_egr && cfg.rt_config_file == "rt.json" &&
            cfg.opensta_config.thread_count == 3, "lost GP routing controls");

  writeText(path, R"({"early_captbl":"full","setup_stage":{"temperature_c":0},
                     "hold_stage":{"early_temp_c":0.0}})");
  d.s5b1_cone_opt_early_captbl_resistance_only = true;
  d.s5b1_cone_opt_late_temperature_c.reset();
  d.s5b1_cone_opt_early_temperature_c.reset();
  cfg = resolve();
  check(cfg.early_captbl_file == "override.early" && cfg.early_captbl_resistance_only &&
            cfg.late_temperature_c == 0.0 && cfg.early_temperature_c == 0.0,
        "explicit resistance-only mode or stage JSON zero lost");
  d.s5b1_cone_opt_early_captbl_file.clear();
  cfg = resolve();
  check(cfg.early_captbl_file == "full" && cfg.early_captbl_resistance_only,
        "JSON must not overwrite an explicit mode when inheriting its path");
}

void testConfigAndAutoBufferDefaults() {
  {
    ecc_placeopt::PlaceOptConfig cfg;
    cfg.discrete.s5b1_cone_opt_link_lib_paths = {"reference.lib", "macros.lib"};
    cfg.discrete.s5b1_cone_opt_delay_calc = "arnoldi";
    const auto sta = flows::buildS5b1OpenStaConfig(cfg);
    check(sta.link_lib_paths == cfg.discrete.s5b1_cone_opt_link_lib_paths &&
              sta.delay_calc == "arnoldi", "S5B1 lost link order or delay calculator");
  }
  // 1. PlaceOptConfig must NOT hardcode a PDK-specific buffer master
  ecc_placeopt::PlaceOptConfig def_cfg;
  check(def_cfg.discrete.buffering_fixed_buffer_master.empty(),
        "default buffering_fixed_buffer_master must be empty (auto-discover)");

  // 2. Auto-discovery in build_fixed_buffer_device_values(timing, "")
  python_interface::PlaceDBTiming timing;
  timing.buffer_main_type_index = 7;
  timing.flat_libcell_names = {"INV_X1", "BUF_X2_FAST", "BUF_X1_FAST", "BUF_X1_SLOW"};
  timing.flat_libcell_info = {
      {"INV_X1", 1, 1, 0},
      {"BUF_X2_FAST", 7, 2, 0},
      {"BUF_X1_FAST", 7, 1, 0},
      {"BUF_X1_SLOW", 7, 1, 2},
  };
  timing.cell_id_2_libpin_id_start = {0, 2, 4, 6, 8};
  timing.flat_lib_pin_cap = {0.002, 0.0, 0.004, 0.0, 0.003, 0.0, 0.003, 0.0};
  timing.flat_lib_pin_slew_limit = {-1.0, 0.5, -1.0, 0.5, -1.0, 0.5, -1.0, 0.5};
  timing.flat_lib_pin_cap_limit = {-1.0, 0.2, -1.0, 0.2, -1.0, 0.2, -1.0, 0.2};
  timing.cell_id_2_arc_id_start = {0, 1, 2, 3, 4};
  python_interface::TimingLut lut;
  lut.axis1 = {0.0, 1.0};
  lut.axis2 = {0.0, 1.0};
  lut.dim = {2, 2};
  lut.values = {0.02, 0.04, 0.03, 0.06};
  timing.r_delay_luts.assign(4, lut);
  timing.f_delay_luts.assign(4, lut);
  timing.r_trans_luts.assign(4, lut);
  timing.f_trans_luts.assign(4, lut);

  const auto auto_dev = ecc_placeopt::ops::build_fixed_buffer_device_values(timing, "");
  check(auto_dev.master_name == "BUF_X1_FAST",
        "expected auto-discovered master BUF_X1_FAST, got: " + auto_dev.master_name);
  check(auto_dev.cell_id == 2, "expected auto-discovered cell_id 2");

  // 3. loadSizerRcConfigJson parses captbl, early_res_captbl, temps, margins, max_fanout, max_util, dont_use
  Workspace workspace;
  const auto tmp_json = workspace.root / "sizer.json";
  {
    std::ofstream ofs(tmp_json);
    ofs << R"json({
  "captbl": "/opt/pdk/rc/Cworst.captbl",
  "early_res_captbl": "/opt/pdk/rc/Cbest.captbl",
  "late_temp_c": 125.0,
  "early_temp_c": -40.0,
  "max_fanout": 32,
  "max_utilization": 0.94,
  "dont_use": ["*DLY*", "*CLK*"],
  "setup_stage": {
    "slew_margin": 5.0,
    "cap_margin": 0.03,
    "placement_wire_rc": {
      "resistance_ohm_per_um": 0.85,
      "capacitance_pf_per_um": 0.00018
    }
  },
  "hold_stage": {
    "hold_margin": 0.05,
    "placement_wire_rc": {
      "resistance_ohm_per_um": 0.60,
      "capacitance_pf_per_um": 0.00014
    }
  }
})json";
  }
  ieco::EventBus bus;
  ieco::DesignView empty_design(bus);
  ecc_placeopt::flows::UnifiedFlowConfig ucfg;
  check(ecc_placeopt::flows::loadSizerRcConfigJson(tmp_json, empty_design, ucfg),
        "loadSizerRcConfigJson failed");
  check(flows::loadSizerRcConfigJson(tmp_json, empty_design, ucfg) &&
            ucfg.dont_use_patterns.size() == 2, "reloading JSON duplicated exclusions");
  testDiscreteRcOverrides(tmp_json, empty_design);
  writeText(tmp_json, R"({"max_fanout":1e100})");
  flows::UnifiedFlowConfig overflow;
  check(flows::loadSizerRcConfigJson(tmp_json, empty_design, overflow) && overflow.max_fanout == 0,
        "oversized JSON fanout reached float conversion");

  check(ucfg.captbl_file == "/opt/pdk/rc/Cworst.captbl", "captbl mismatch");
  check(ucfg.early_captbl_file == "/opt/pdk/rc/Cbest.captbl", "early_res_captbl mismatch");
  check(ucfg.early_captbl_resistance_only, "early_captbl_resistance_only must be true");
  check(std::abs(ucfg.late_temperature_c - 125.0) < 1e-6, "late_temp_c mismatch");
  check(std::abs(ucfg.early_temperature_c - (-40.0)) < 1e-6, "early_temp_c mismatch");
  check(std::abs(ucfg.max_fanout - 32.0f) < 1e-4f, "max_fanout mismatch");
  check(std::abs(ucfg.max_utilization - 0.94) < 1e-6, "max_utilization mismatch");
  check(std::abs(ucfg.slew_margin - 0.05f) < 1e-5f, "slew_margin mismatch");
  check(std::abs(ucfg.cap_margin - 0.03f) < 1e-5f, "cap_margin mismatch");
  check(std::abs(ucfg.hold_margin_s - 50e-12f) < 1e-14f, "hold_margin_s mismatch");
  check(std::abs(ucfg.setup_place_res_ohm_per_m - 0.85e6) < 1.0, "setup_place_res mismatch");
  check(std::abs(ucfg.hold_place_cap_f_per_m - 0.00014e-6) < 1e-18, "hold_place_cap mismatch");
  check(ucfg.dont_use_patterns.size() == 2 && ucfg.dont_use_patterns[0] == "*DLY*",
        "dont_use_patterns mismatch");
}

using test_support::kThermalTable;

template <typename Fn>
void expectStrictFailure(Fn run, const std::string& label) {
  try {
    run();
  } catch (const std::runtime_error& e) {
    check(std::string(e.what()).starts_with("strict_captbl:"), label + " failed with " + e.what());
    return;
  }
  check(false, label + " ignored a broken CapTable");
}

void testNativeRc(ieco::EcoSession& session, const fs::path& root) {
  using ecc_placeopt::analysis::ParasiticEstimator;
  auto& design = session.design();
  auto& timing = session.timing();
  const auto net = design.findNet("data");
  check(net != ieco::kInvalidId, "missing test net");
  ecc_placeopt::SizingBufferingConfig d;
  d.s5b1_cone_opt_sizer_config = (root / "sizer.json").string();
  d.s5b1_cone_opt_strict_captbl = true;
  auto resolve = [&] { return flows::buildDiscreteRcFlowConfig(d, design); };
  const auto inherited = resolve();
  check(inherited.min_route_layer == 1 && inherited.max_route_layer == 1,
        "unset discrete bounds erased JSON route layers");
  d.s5b1_cone_opt_min_route_layer = 0;
  check(resolve().min_route_layer == 0 && resolve().rt_overrides.at("-bottom_routing_layer") == "M1", "explicit minimum zero must override JSON M2");
  d.s5b1_cone_opt_dont_use = {"CLI*", "SHARED*", "CLI*"};
  const auto merged = resolve();
  check(merged.dont_use_patterns == std::vector<std::string>{"CLI*", "SHARED*", "JSON*"} &&
            merged.max_fanout == 12.0f && merged.max_utilization == 0.80,
        "S5B1 lost JSON constraints or duplicated exclusions");
  d.s5b1_cone_opt_cli_max_utilization = 0.90;
  d.s5b1_cone_opt_max_fanout = 22.0f;
  check(resolve().max_utilization == 0.90 && resolve().max_fanout == 22.0f,
        "explicit S5B1 limits did not override JSON");
  d.s5b1_cone_opt_max_utilization = 0.85;
  d.s5b1_cone_opt_max_fanout = 0.0f;
  check(resolve().max_utilization == 0.85 && resolve().max_fanout == 0.0f,
        "S5B1 lost tighter stage ceiling or zero CLI fanout");
  d.s5b1_cone_opt_sizer_config = (root / "bounds.json").string();
  writeText(root / "bounds.json", R"({"min_route_layer":0,"max_route_layer":1})");
  d.s5b1_cone_opt_max_route_layer = 0;
  check(resolve().max_route_layer == 0 && resolve().rt_overrides.at("-top_routing_layer") == "M1", "explicit maximum layer zero lost");
  d.s5b1_cone_opt_max_route_layer.reset();
  d.s5b1_cone_opt_min_route_layer = 1;
  check(resolve().min_route_layer == 1, "explicit minimum layer lost");
  d.s5b1_cone_opt_sizer_config = (root / "sizer.json").string();

  ecc_placeopt::opt::Phase2Options phase2;
  phase2.engine = ecc_placeopt::opt::Phase2Engine::kSkip;
  d.s5b1_cone_opt_captbl_file = (root / "broken.captab").string();
  expectStrictFailure([&] {
    ParasiticEstimator pe(design, timing, nullptr, flows::buildParasiticEstimatorOptions(resolve()));
  }, "GP estimator");
  expectStrictFailure([&] {
    flows::runPhysicalLensLowStackResyn(session, resolve(), phase2);
  }, "physical lens");
  expectStrictFailure([&] {
    flows::recoverPreplaceOverUtilization(session, 0.0, 0.95, true, resolve());
  }, "triggered area recovery");
  d.s5b1_cone_opt_captbl_file.clear();

  auto measure = [&](const flows::UnifiedFlowConfig& cfg) {
    ParasiticEstimator pe(design, timing, nullptr, flows::buildParasiticEstimatorOptions(cfg));
    check(pe.estimateNetPlacementRc(net), "cannot estimate data net");
    if (cfg.early_captbl_resistance_only) {
      check(pe.rcProvenance().early_source == "captbl_3d_early_res", "wrong early RC provenance");
    }
    auto snap = pe.snapshotNetRc(net);
    check(snap.had_rc && snap.has_early_rc, "missing corner RC tree");
    return snap;
  };
  auto baseline = inherited;
  baseline.early_captbl_file.clear();
  baseline.early_captbl_resistance_only = false;
  const auto ref = measure(baseline);
  const auto hot = measure(inherited);
  d.s5b1_cone_opt_late_temperature_c = 0.0;
  d.s5b1_cone_opt_early_temperature_c = 0.0;
  const auto zero = measure(resolve());
  auto resistance = [](const ieco::NetRcTree& tree) {
    double r = 0;
    for (const auto& seg : tree.segments) r += seg.resistance_ohm;
    return r;
  };
  // A single vertical cut isolates via temperature dependence from wire resistance.
  ieco::RouteTree3D via;
  via.net = net;
  via.segments.push_back({100, 100, 0, 100, 100, 1});
  for (const auto& [temp, expected] : {std::pair{-40.0, 2.96}, {0.0, 3.6}, {125.0, 5.6}}) {
    auto opts = flows::buildParasiticEstimatorOptions(inherited);
    opts.late_temperature_c = temp;
    opts.early_temperature_c = temp;
    opts.early_captbl_resistance_only = false;
    ParasiticEstimator pe(design, timing, nullptr, opts);
    for (const auto corner : {ieco::CornerMode::kLate, ieco::CornerMode::kEarly}) {
      check(std::abs(resistance(pe.extractRouteTreeRc(via, corner)) - expected) < 1e-6,
            "via-only thermal resistance mismatch at " + std::to_string(temp));
    }
    opts.early_captbl_resistance_only = true;
    opts.gr_setup_use_lef_rc = true;
    opts.early_signal_res_ohm_per_m = 1.5e6;
    ParasiticEstimator res_only(design, timing, nullptr, opts);
    const auto alt = res_only.holdCornerSetupOptions();
    check(alt.captbl_file.empty() && !alt.gr_setup_use_lef_rc &&
              alt.signal_res_ohm_per_m == 0.0 &&
              alt.signal_cap_f_per_m == opts.early_signal_cap_f_per_m &&
              std::abs(alt.layer_rc_override.at(0).via_res_ohm - expected) < 1e-6,
          "alternate setup lost hold capacitance or temperature-corrected via");
    const auto cold = res_only.holdCornerSetupOptions(-40.0);
    const auto hot_setup = res_only.holdCornerSetupOptions(125.0);
    check(cold.late_temperature_c == -40.0 && hot_setup.late_temperature_c == 125.0 &&
              cold.early_temperature_c == temp && hot_setup.early_temperature_c == temp,
          "Setup temperature override changed the hold temperature");
    auto checkOverlay = [](const auto& low, const auto& high, const auto& original) {
      check(low.size() >= 2 && low.size() == high.size() && low.size() == original.size() &&
                std::abs(low[0].via_res_ohm - 2.96) < 1e-6 &&
                std::abs(high[0].via_res_ohm - 5.6) < 1e-6 &&
                low[0].res_ohm_per_m > 0.0 &&
                std::abs(high[0].res_ohm_per_m / low[0].res_ohm_per_m - 1.40 / 0.74) < 1e-6,
            "Alternate setup must recompute metal and via resistance at the requested temperature");
      for (size_t i = 0; i < low.size(); ++i) {
        check(low[i].cap_f_per_m == original[i].cap_f_per_m &&
                  high[i].cap_f_per_m == original[i].cap_f_per_m,
              "Resistance-only setup temperature override changed hold capacitance");
      }
    };
    checkOverlay(cold.layer_rc_override, hot_setup.layer_rc_override, alt.layer_rc_override);
    checkOverlay(cold.hold_setup_placement_rc, hot_setup.hold_setup_placement_rc,
                 alt.hold_setup_placement_rc);
    for (int mode = 0; mode < 3; ++mode) {
      auto corner = opts;
      corner.early_captbl_resistance_only = mode == 1;
      if (mode == 2) {
        corner.early_captbl_file.clear();
        // Without a hold scalar, placement inherits setup C independently of routed C.
        corner.early_signal_cap_f_per_m = 0.0;
        corner.signal_cap_f_per_m = 8.0e-11;
      }
      ParasiticEstimator primary(design, timing, nullptr, corner);
      ParasiticEstimator setup(design, timing, nullptr, primary.holdCornerSetupOptions());
      if (mode == 0) {
        check(primary.hasCapTableModel() && setup.hasCapTableModel() &&
                  primary.capTableModel()->params().open_signal_cluster_gamma == 0.70 &&
                  setup.capTableModel()->params().open_signal_cluster_gamma == 0.90 &&
                  setup.capTableModel()->params().signal_local_cluster_floor == 0.0 &&
                  setup.capTableModel()->params().open_bg_shield_below == 0.0 &&
                  setup.capTableModel()->params().open_bg_shield_above == 0.0,
              "An additional setup view using hold RC must retain the early CapTable parameters");
      }
      check(primary.estimateNetPlacementRc(net) && setup.estimateNetPlacementRc(net),
            "alternate placement extraction failed");
      const auto source = primary.snapshotNetRc(net);
      const auto target = setup.snapshotNetRc(net);
      const auto& early = source.early_tree;
      check(source.has_early_rc && !early.segments.empty() &&
                early.segments.size() == target.tree.segments.size() &&
                early.node_cap_f == target.tree.node_cap_f, "alternate placement topology changed");
      for (size_t i = 0; i < early.segments.size(); ++i) {
        check(early.segments[i].resistance_ohm == target.tree.segments[i].resistance_ohm &&
                  early.segments[i].capacitance_f == target.tree.segments[i].capacitance_f,
              "alternate placement differs from hold at " + std::to_string(temp));
      }
    }
  }
  check(resistance(zero.tree) > 0 && resistance(hot.tree) > 1.5 * resistance(zero.tree),
        "GP setup RC did not change from 0 to 125 C");
  check(resistance(hot.early_tree) > 0 && resistance(zero.early_tree) > 1.15 * resistance(hot.early_tree),
        "GP hold RC did not change from -40 to 0 C");
  for (const auto* tree : {&hot.early_tree, &zero.early_tree}) {
    check(tree->segments.size() == ref.early_tree.segments.size() &&
              tree->node_cap_f == ref.early_tree.node_cap_f, "early RC topology or node caps changed");
    double total_cap = 0.0;
    for (size_t i = 0; i < tree->segments.size(); ++i) {
      total_cap += tree->segments[i].capacitance_f;
      check(std::abs(tree->segments[i].capacitance_f - ref.early_tree.segments[i].capacitance_f) < 1e-22,
            "early resistance-only table changed wire capacitance");
    }
    check(total_cap > 0.0, "empty baseline wire capacitance");
  }

  // Keep hold RC fixed and measure the only register-to-register path after
  // the lens has rolled back temporary repairs and refreshed placement RC.
  const auto endpoint = design.findInstPin(design.findInst("ff1"), "D");
  check(endpoint != ieco::kInvalidId, "missing register endpoint");
  {
    // One micron of new wire. Average the reference layers, including any uncharacterized metal.
    auto opts = flows::buildParasiticEstimatorOptions(inherited);
    opts.early_signal_res_ohm_per_m = 0.0;
    opts.early_temperature_c = -40.0;
    opts.early_captbl_resistance_only = true;
    ParasiticEstimator primary(design, timing, nullptr, opts);
    const auto setup_opts = primary.holdCornerSetupOptions(125.0);
    auto stubOhms = [](const auto& layers) {
      double sum = 0.0;
      for (const auto& layer : layers) sum += layer.res_ohm_per_m;
      return 1e-6 * sum / layers.size();
    };
    const double early_r = stubOhms(primary.holdCornerSetupOptions().hold_setup_placement_rc);
    const double late_r = stubOhms(setup_opts.layer_rc_override);
    check(early_r > 0 && late_r > early_r, "thermal displacement references must differ");
    ParasiticEstimator alternate(design, timing, nullptr, setup_opts);
    check(alternate.estimateNetPlacementRc(net), "alternate displacement baseline");
    const auto base = alternate.snapshotNetRc(net);
    const std::pair<ieco::PinId, int64_t> move{endpoint, design.dbuPerMicron()};
    check(base.has_early_rc && alternate.applyIncrementalDisplacementRc(net, base, 0, 0, {&move, 1}),
          "alternate displacement extraction");
    const auto moved = alternate.snapshotNetRc(net);
    check(moved.has_early_rc && moved.early_tree.segments.size() == base.early_tree.segments.size() + 1 &&
              moved.tree.segments.size() == base.tree.segments.size() + 1 &&
              std::abs(moved.early_tree.segments.back().resistance_ohm - early_r) < 1e-5 &&
              std::abs(moved.tree.segments.back().resistance_ohm - late_r) < 1e-5,
          "Displacement stubs must retain -40 C hold and 125 C alternate setup resistance");
    alternate.restoreNetRc(base);
  }
  auto lensArrival = [&](double temp) {
    auto cfg = inherited;
    cfg.late_temperature_c = temp;
    check(flows::runPhysicalLensLowStackResyn(session, cfg, phase2), "physical lens failed");
    return timing.pinArrival(endpoint, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
  };
  const auto at_zero = lensArrival(0.0);
  const auto at_hot = lensArrival(125.0);
  check(std::isfinite(at_zero) && std::isfinite(at_hot) && at_hot > at_zero + 1e-13,
        "physical lens ignored late temperature");
}

void testStarGrRc(const fs::path& root) {
  using namespace ecc_placeopt;
  DesignInputsConfig design;
  design.tech_lef_path = (root / "tech.lef").string();
  design.lef_paths = {root / "tech.lef", root / "." / "tech.lef", root / "cells.lef"};
  const auto tech = (root / "tech.lef").string();
  const auto duplicate = ops::GRRCParameters::from_lefs({tech, tech}, {"M1", "M3"});
  check(duplicate.drawn_width_um.at(0) == 0.10 && duplicate.drawn_width_um.at(1) == 0.10 &&
            std::isnan(duplicate.capacitance_per_um.at(1)), "duplicate incomplete LEF layer");
  const std::vector<parasitics::LayerGeometry> layers{
      {"M1", 0.08, 0.2, true}, {"M2", 0.08, 0.2, false}};
  parasitics::CapTable3DModel model;
  check(model.loadFromFile(root / "wire.captab"), "cannot load thermal CapTable");
  const auto sizer = Json::parse(R"({"setup_stage":{"global_routing_rc":{
      "layers":{"M1":{"resistance_ohm_per_um":7,"capacitance_pf_per_um":0.001}},
      "vias":{"VIA1":{"resistance_ohm":1.8}}}}})");
  ops::ExactEgrRcInputs inputs;
  auto build = [&](double temp) {
    inputs.late_temp_c = temp;
    return ops::build_star_gr_rc(design, layers, sizer, inputs, model, 0.65, 0.00025);
  };
  const auto cold = build(0);
  check(cold.sources.size() == 2 && cold.drawn_width_um[0] == 0.10, "duplicate technology LEF");
  writeText(root / "bad-rc.lef", "LAYER M4 TYPE ROUTING ; RESISTANCE RPERSQ invalid ; END M4\n");
  design.lef_paths.push_back(root / "bad-rc.lef");
  check(std::abs(build(25).resistance_per_um.at(0) - 30) < 1e-9, "electrical error lost WIDTH");
  design.lef_paths.pop_back();
  const auto nominal = build(25);
  const auto hot = build(125);
  const auto c = model.capPerMicronForUtilFf(0, 0.5, 0.5, 0.5, false) * 1e-3;
  check(c > 0 && std::abs(cold.capacitance_per_um.at(0) - c) < 1e-12 &&
            std::abs(hot.capacitance_per_um.at(0) - c) < 1e-12, "StarTdp nominal layer C");
  check(std::abs(cold.resistance_per_um.at(0) - 27) < 1e-9 &&
            std::abs(nominal.resistance_per_um.at(0) - 30) < 1e-9 &&
            std::abs(hot.resistance_per_um.at(0) - 42) < 1e-9 &&
            std::abs(cold.via_resistance.at(0) - 3.6) < 1e-9 &&
            std::abs(hot.via_resistance.at(0) - 5.6) < 1e-9, "StarTdp thermal metal and via R");

  // Route one micron on M1 followed by a single V1 cut with zero pin stubs.
  ops::XplaceTimingRoutePack pack;
  pack.layer_names = {"M1", "M2"};
  pack.dbu_per_micron = 1000;
  pack.net_names = {"data"};
  pack.net_status = {0};
  pack.vertex_net = {0, 0, 0};
  pack.vertex_layer = {0, 0, 1};
  pack.vertex_x_dbu = {0, 1000, 1000};
  pack.vertex_y_dbu = {0, 0, 0};
  pack.edge_from = {0, 1};
  pack.edge_to = {1, 2};
  pack.edge_kind = {0, 1};
  pack.net_vertex_start = {0, 3};
  pack.net_edge_start = {0, 2};
  pack.pin_names = {"driver", "sink"};
  pack.pin_net = {0, 0};
  pack.pin_is_driver = {1, 0};
  pack.pin_vertex = {0, 2};
  pack.pin_access_layer = pack.pin_physical_layer = {0, 1};
  pack.pin_x_dbu = {0, 1000};
  pack.pin_y_dbu = {0, 0};
  const ops::GRPinMapping mapping{{{"driver", 0}, {"sink", 1}}, {{"data", 0}}, {0, 0}, {0}, {1}};
  auto teacher = [&](const ops::GRRCParameters& rc, double expected) {
    const auto snap = ops::prepare_gr_snapshot(pack, rc, mapping, torch::kFloat64);
    check(std::abs(snap.edge_resistance.sum().item<double>() - expected) < 1e-9 &&
              std::abs(snap.wire_cap.sum().item<double>() - c) < 1e-12, "GR teacher RC mismatch");
  };
  teacher(cold, 30.6);
  teacher(hot, 47.6);

  inputs.gr_setup_use_lef_rc = true;
  const auto lef = build(125);
  check(std::abs(lef.resistance_per_um.at(0) - 5.0) < 1e-9 &&
            std::abs(lef.capacitance_per_um.at(0) - 0.00012) < 1e-12 &&
            lef.via_resistance.at(0) == 1.8, "StarTdp LEF mode lost tech LEF or resolved via");
}

void testRcPropagation(const std::string& bin) {
  Workspace workspace;
  const auto& root = workspace.root;
  test_support::writeTinyTimingDesign(root);
  writeText(root / "wire.captab", kThermalTable);
  writeText(root / "broken.captab", "FORMAT OPEN_CAPTAB 2.0\n");
  // Keep both checks violating so even WNS metrics clipped at zero are sensitive to wire R.
  writeText(root / "design.sdc", "create_clock -name clk -period 0.050 [get_ports clk]\n");
  const auto table = (root / "wire.captab").string();
  const Json sizer = {{"captbl", table}, {"early_res_captbl", table},
                      {"late_temp_c", 125.0}, {"early_temp_c", -40.0},
                      {"min_route_layer", "M2"}, {"max_route_layer", 1},
                      {"dont_use", {"SHARED*", "JSON*", "JSON*"}},
                      {"max_fanout", 12}, {"max_utilization", 0.80},
                      {"hold_stage", {{"placement_wire_rc", {{"capacitance_pf_per_um", 0.00004}}}}}};
  writeText(root / "sizer.json", sizer.dump());


  // A failed non-strict StarTdp probe must never mask a strict retry on the same DB.
  ecc_placeopt::PlaceOptConfig star;
  ecc_placeopt::MacroPlaceDB db;
  writeText(root / "broken.json", Json{{"captbl", (root / "broken.captab").string()}}.dump());
  star.discrete.s5b1_cone_opt_sizer_config = (root / "broken.json").string();
  auto calibrate = [&] {
    (void)ecc_placeopt::ops::compute_exact_egr_star_tdp_calibration(star, db, {}, {}, {});
  };
  calibrate();
  star.discrete.s5b1_cone_opt_strict_captbl = true;
  expectStrictFailure(calibrate, "strict StarTdp");
  expectStrictFailure(calibrate, "repeated strict StarTdp");
  const auto probe = root / "probe.captab";
  // Keep all options identical while replacing first the JSON and then its table.
  auto dpKey = [&] {
    flows::DpExactEgrCacheKey key;
    key.rc_inputs = ecc_placeopt::ops::resolve_exact_egr_rc_inputs(star, db);
    return key;
  };
  const auto old_json = dpKey();
  writeText(probe, kThermalTable);
  writeText(root / "broken.json", Json{{"captbl", probe.string()}, {"min_route_layer", "M2"},
                                       {"max_route_layer", "1"}}.dump());
  const auto valid = dpKey();
  check(valid != old_json && valid.rc_inputs.bottom_layer == "M2" && valid.rc_inputs.top_layer == "1",
        "DP missed same-path JSON change or StarTdp lost JSON layer bounds");
  calibrate();
  const auto json_path = root / "broken.json";
  writeText(json_path, Json{{"captbl", probe.string()}, {"min_route_layer", "M1"},
                            {"max_route_layer", "1"}}.dump());
  fs::last_write_time(json_path, valid.rc_inputs.sizer.modified);
  const auto changed = dpKey();
  check(changed.rc_inputs.sizer.size == valid.rc_inputs.sizer.size &&
            changed.rc_inputs.sizer.modified == valid.rc_inputs.sizer.modified &&
            changed.rc_inputs.bottom_layer == "M1", "same-metadata sizer change was invisible");
  const auto mtime = fs::last_write_time(probe);
  writeText(probe, std::string(fs::file_size(probe), 'x'));
  fs::last_write_time(probe, mtime);
  const auto replaced = dpKey().rc_inputs.captbl;
  check(replaced.size == valid.rc_inputs.captbl.size && replaced.modified == mtime &&
            replaced.content_hash != valid.rc_inputs.captbl.content_hash,
        "same-size, same-mtime replacement was invisible");
  check(changed != dpKey(), "DP reused replaced JSON-selected CapTable");
  expectStrictFailure(calibrate, "StarTdp same-path CapTable replacement");
  writeText(probe, kThermalTable);
  calibrate();
  const auto before = dpKey();
  star.discrete.s5b1_cone_opt_min_route_layer = 0;
  check(before != dpKey() && dpKey().rc_inputs.bottom_layer == "0", "DP ignored explicit layer zero");
  const auto bottom = dpKey();
  star.discrete.s5b1_cone_opt_max_route_layer = 0;
  check(bottom != dpKey(), "DP ignored maximum route layer");
  const auto bounds = dpKey();
  star.discrete.s5b1_cone_opt_late_temperature_c = 0.0;
  check(bounds != dpKey(), "DP ignored temperature");
  star.discrete.s5b1_cone_opt_captbl_file = probe.string();
  star.discrete.s5b1_cone_opt_gr_setup_use_lef_rc = true;
  calibrate();
  writeText(probe, "broken");
  expectStrictFailure(calibrate, "strict LEF-only same-path replacement");

  const bool opensta = ieco::TimingView::isOpenStaAvailable();
  const auto binary = fs::absolute(bin).string();
  ScopedCurrentPath cwd(root);
  std::string args = "--mode place_opt_unified --db-config db.json --def design.def --design v2_top "
                     "--lib cells.lib --sdc design.sdc --strict-captbl 1 --sizer-config sizer.json ";
  if (opensta) args += "--sta-backend opensta --sta-threads 1 --min-lib cells.lib ";
  auto preplace = [&](const std::string& flags, const std::string& report) {
    const auto res = runBinary(binary, args + "--stop-after preplace --telemetry-json " + report + flags);
    check(res.exit_code == 0, "CLI preplace failed: " + res.output);
    const auto tel = Json::parse(readText(report));
    check(tel.at("ok") == true && tel.at("rc_provenance") == "captbl_3d+early_captbl_3d_early_res",
          "unexpected CLI RC report " + tel.dump());
    return tel.at("stages").at(0);
  };
  const auto defaults = preplace("", "inherited.json");
  const auto zero = preplace(" --late-temp-c 0 --early-temp-c 0", "zero.json");
  auto zero_sizer = sizer;
  zero_sizer["late_temp_c"] = 0;
  zero_sizer["early_temp_c"] = 0.0;
  writeText("sizer.json", zero_sizer.dump());
  const auto reference = preplace("", "reference.json");
  writeText("sizer.json", sizer.dump());
  auto checkSlack = [&](const char* metric) {
    const double actual = zero.at(metric).get<double>();
    check(actual > defaults.at(metric).get<double>() + 0.1 &&
              std::abs(actual - reference.at(metric).get<double>()) < 0.01,
          std::string("CLI zero override mismatch for ") + metric + " inherited=" + defaults.dump() +
              " CLI=" + zero.dump() + " reference=" + reference.dump());
  };
  checkSlack("setup_wns_ps");
  if (opensta) checkSlack("hold_wns_ps");

  writeText("place.json", R"({"gpu":0,"num_threads":1,"num_bins_x":8,"num_bins_y":8,
    "global_place_stages":[{"num_bins_x":8,"num_bins_y":8,"iteration":10,"learning_rate":0.01,
    "learning_rate_decay":1.0,"wirelength":"weighted_average","optimizer":"nesterov"}]})");
  preplace(" --config place.json --min-route-layer 0 --max-route-layer 0", "bounded.json");
  const auto full = runBinary(binary, args + "--config place.json --stop-after preplace "
                              "--early-captbl wire.captab --telemetry-json full.json");
  check(full.exit_code == 0 && Json::parse(readText("full.json")).at("rc_provenance") ==
            "captbl_3d+early_captbl_3d", "CLI full early override lost: " + full.output);
  auto strictFailure = [&](const std::string& flags, const std::string& stage) {
    const auto res = runBinary(binary, args + flags +
        " --captbl broken.captab --telemetry-json " + stage + ".json --ppa " + stage + "-ppa.json");
    check(res.exit_code != 0 && res.output.find("strict_captbl:") != std::string::npos,
          "strict " + stage + " did not fail closed: " + res.output);
    for (const auto& report : {stage + ".json", stage + "-ppa.json"}) {
      const auto tel = Json::parse(readText(report));
      check(tel.at("ok") == false && tel.at("rc_provenance") == "captbl_load_failed" &&
                tel.at("failure_reason").get<std::string>().starts_with("strict_captbl:"),
            "missing strict failure telemetry " + tel.dump());
    }
  };
  strictFailure("--config place.json --stop-after preplace", "preplace");
  strictFailure("--config place.json --stop-after coarse_place", "coarse");
  const auto coarse = runBinary(binary, args + "--config place.json --disable-gp-routability 1 "
      "--result-dir results --stop-after coarse_place --telemetry-json coarse-ok.json");
  check(coarse.exit_code == 0 && Json::parse(readText("coarse-ok.json")).at("rc_provenance") ==
            "captbl_3d+early_captbl_3d_early_res", "bounded coarse RC lost: " + coarse.output);
  const auto early = runBinary(binary, args + "--config place.json --stop-after coarse_place "
      "--early-res-captbl broken.captab --telemetry-json coarse-early.json");
  check(early.exit_code != 0 && Json::parse(readText("coarse-early.json")).at("rc_provenance") ==
            "captbl_load_failed", "coarse place skipped early validation");
  for (std::string key : {"captbl", "early-captbl", "early-res-captbl"}) {
    const auto report = key + "-missing.json";
    const auto result = runBinary(binary, args + "--" + key + " absent.tbl --telemetry-json " + report);
    check(result.exit_code == 2 && Json::parse(readText(report)).at("rc_provenance") ==
              "captbl_load_failed", "strict missing table telemetry lost for " + key);
  }
  const auto both = runBinary(binary, args + "--early-captbl wire.captab --early-res-captbl wire.captab");
  check(both.exit_code == 2 && both.output.find("mutually exclusive") != std::string::npos,
        "conflicting early modes accepted");
  if (opensta) strictFailure("--phymap-shadow 1", "phymap-shadow");
  auto missing_args = args;
  missing_args.replace(missing_args.find("sizer.json"), 10, "absent.json");
  const auto missing = runBinary(binary, missing_args + "--config place.json --stop-after preplace");
  check(missing.exit_code != 0 && missing.output.find("cannot read sizer configuration: absent.json") !=
            std::string::npos, "unreadable sizer config was ignored: " + missing.output);

  const auto broken = runBinary(binary, args +
      "--config place.json --result-dir results --stop-after midplace --enable-midplace-lowstack-resyn 1 "
      "--disable-gp-routability 1 --captbl broken.captab --telemetry-json failed.json" +
      (opensta ? " --phase2-engine skip" : ""));
  check(broken.exit_code != 0 && broken.output.find("strict_captbl:") != std::string::npos,
        "broken CLI CapTable did not fail closed: " + broken.output);
  const auto failed = Json::parse(readText("failed.json"));
  check(failed.at("ok") == false && failed.at("terminal_stage") == "physical_lens" &&
            failed.at("rc_provenance") == "captbl_load_failed" &&
            failed.at("failure_reason").get<std::string>().starts_with("strict_captbl:"),
        "missing physical lens failure telemetry " + failed.dump());

  test_support::addThirdRoutingLayer(root);
  testStarGrRc(root);
  check(ecc_placeopt_native::initConfig({root / "db.json", "", ""}) &&
            ecc_placeopt_native::initTechLef(root / "tech.lef") &&
            ecc_placeopt_native::initLef({root / "cells.lef"}) &&
            ecc_placeopt_native::readDef(root / "design.def"), "RC fixture DB load failed");
  {
    // The active technology wins even if a second LEF source has a different WIDTH.
    writeText(root / "stale.lef", "LAYER M1 TYPE ROUTING ; WIDTH 0.20 ; END M1\n");
    ecc_placeopt::DesignInputsConfig stale;
    stale.tech_lef_path = (root / "stale.lef").string();
    ecc_placeopt::parasitics::CapTable3DModel model;
    check(model.loadFromFile(root / "wire.captab"), "technology snapshot CapTable");
    ecc_placeopt::ops::ExactEgrRcInputs inputs;
    inputs.late_temp_c = 25;
    const auto rc = ecc_placeopt::ops::build_star_gr_rc(
        stale, {{"M1", 0.08, 0.2, true}}, Json::object(), inputs, model, 0.65, 0.00025);
    check(rc.drawn_width_um.at(0) == 0.10 && std::abs(rc.resistance_per_um.at(0) - 30) < 1e-9,
          "technology WIDTH lost to stale LEF or MINWIDTH");
  }
  auto prepareIsta = [&] {
    ecc_placeopt_native::PlaceTimingInputs inputs;
    inputs.lib_paths = {root / "cells.lib"};
    inputs.sdc_path = root / "design.sdc";
    inputs.work_dir = root / "sta_work";
    inputs.timing_mode = "complete";
    ecc_placeopt_native::preparePlaceTiming(inputs);
  };
  {
    ieco::EcoSession session;
    check(session.design().attachFromCurrentIdm(), "RC fixture design attach failed");
    if (opensta) {
      ieco::OpenStaAttachConfig cfg;
      cfg.max_lib_paths = {(root / "cells.lib").string()};
      cfg.min_lib_paths = cfg.max_lib_paths;
      cfg.sdc_path = (root / "design.sdc").string();
      cfg.top_module_name = "v2_top";
      cfg.thread_count = 1;
      check(session.timing().attachFromOpenSta(cfg), "RC fixture OpenSTA attach failed");
    } else {
      prepareIsta();
      check(session.timing().attachFromCurrentIsta(), "RC fixture iSTA attach failed");
    }
    testNativeRc(session, root);
    {
      ecc_placeopt::SizingBufferingConfig discrete;
      writeText(root / "rt.json", R"({"RT":{"-bottom_routing_layer":"M2","-top_routing_layer":"M2"}})");
      discrete.s5b1_cone_opt_rt_config = (root / "rt.json").string();
      discrete.s5b1_cone_opt_min_route_layer = 0;
      discrete.s5b1_cone_opt_max_route_layer = 2;
      discrete.s5b1_cone_opt_sizer_config = (root / "sizer.json").string();
      discrete.s5b1_cone_opt_use_exact_egr = true;
      discrete.s5b1_cone_opt_strict_captbl = true;
      const auto cfg = flows::buildDiscreteRcFlowConfig(discrete, session.design());
      check(cfg.rt_overrides.at("-bottom_routing_layer") == "M1" &&
                cfg.rt_overrides.at("-top_routing_layer") == "M3", "RT bounds did not follow CLI");
      ecc_placeopt::analysis::ParasiticEstimator pe(session.design(), session.timing(), nullptr,
                                                    flows::buildParasiticEstimatorOptions(cfg));
      {
        flows::EarlyFastEgrScope fast_scope(session, pe, cfg, false, "parity_fast");
        check(fast_scope.active() && !session.routing().isAttached(),
              "EarlyFastEgrScope must activate without attaching 3D ExactEgr");
        const auto fast_snap = pe.snapshotNetRc(session.design().findNet("data"));
        check(fast_snap.had_rc && fast_snap.has_early_rc, "active EarlyFastEGR lost split RC");
        fast_scope.sync();
        check(fast_scope.active() && !session.routing().isAttached(),
              "EarlyFastEgrScope::sync must stay on FastEGR");
      }
      flows::EarlyExactEgrScope scope(session, pe, cfg, false, "parity");
      check(scope.active(), "three-layer fixture did not activate EarlyExactEGR");
      const auto snapshot = pe.snapshotNetRc(session.design().findNet("data"));
      check(snapshot.had_rc && snapshot.has_early_rc, "active EarlyExactEGR lost split RC");
    }
    session.flushAllAndDetach();
  }
  if (opensta) {
    // Exercise the W1 session attachment and early-model load before any edits.
    auto setup = readText(root / "cells.lib");
    setup.insert(setup.find("max_capacitance"), "max_fanout : 8; ");
    writeText(root / "setup.lib", setup);
    auto reference = readText(root / "cells.lib");
    reference.replace(reference.find("v2"), 2, "reference");
    reference.insert(reference.find("max_capacitance"), "max_fanout : 4; ");
    writeText(root / "reference.lib", reference);
    ecc_placeopt::PlaceOptConfig cfg;
    cfg.io.design_inputs.lib_paths = {root / "setup.lib"};
    cfg.io.design_inputs.sdc_path = (root / "design.sdc").string();
    auto& d = cfg.discrete;
    d.s5b1_cone_opt_use_opensta = true;
    d.s5b1_cone_opt_min_lib_paths = {(root / "setup.lib").string()};
    d.s5b1_cone_opt_delay_calc = "arnoldi";
    d.s5b1_cone_opt_top_module = "v2_top";
    writeText(root / "hold.sdc",
              "create_clock -name clk -period 0.050 [get_ports clk]\n"
              "set_clock_uncertainty -hold 0.120 [get_clocks clk]\n");
    auto measureHold = [&](float expected_fanout) {
      ieco::EcoSession session;
      check(session.design().attachFromCurrentIdm(), "S5B1 hold fixture design attach");
      auto& timing = session.timing();
      check(timing.attachFromOpenSta(flows::buildS5b1OpenStaConfig(cfg)) && timing.hasDualCorner(),
            "S5B1 dual-corner attach");
      timing.updateIncremental();
      const auto driver = session.design().netDriverPin(session.design().findNet("data"));
      check(timing.pinMaxFanoutLimit(driver) == expected_fanout, "S5B1 linked fanout mismatch");
      const auto pin = session.design().findInstPin(session.design().findInst("ff1"), "D");
      const auto slack = timing.pinWorstSlack(pin, ieco::CornerMode::kEarly);
      session.flushAllAndDetach();
      return slack;
    };
    (void)measureHold(8);
    d.s5b1_cone_opt_link_lib_paths = {(root / "reference.lib").string()};
    const auto shared_hold = measureHold(4);
    d.s5b1_cone_opt_min_sdc_path = (root / "hold.sdc").string();
    check(std::abs(shared_hold - measureHold(4) - 120e-12) < 1e-12,
          "S5B1 missed the separate 120ps hold uncertainty");
    d.s5b1_cone_opt_sta_threads = 1;
    d.s5b1_cone_opt_sizer_config = (root / "sizer.json").string();
    d.s5b1_cone_opt_early_captbl_file = (root / "broken.captab").string();
    d.s5b1_cone_opt_strict_captbl = true;
    python_interface::PlaceDB raw;
    std::optional<python_interface::PlaceDBTiming> timing;
    expectStrictFailure([&] {
      flows::run_repair_buffering_stage(cfg, db, raw, timing, "s5b1_cone_opt_w1");
    }, "S5B1 W1 early CapTable");
    prepareIsta();
  }
  {
    ieco::EcoSession session;
    ecc_placeopt::SizingBufferingConfig discrete;
    discrete.s5b1_cone_opt_min_lib_paths = {(root / "cells.lib").string()};
    check(session.design().attachFromCurrentIdm() &&
              flows::attachS5b1Ista(session.timing(), discrete) && session.timing().hasDualCorner(),
          "S5B1 iSTA fallback missed minimum Liberty");
    session.flushAllAndDetach();
  }
  ecc_placeopt_native::destroyPlaceTiming();
  ecc_placeopt_native::resetData();
}

}  // namespace

int main(int argc, char** argv) try {
  check(argc >= 2, "usage: test_cli_and_config_parity <path-to-ecc-placeopt>");
  testCliParity(argv[1]);
  testEstimatorOptions();
  testConfigAndAutoBufferDefaults();
  testConfigRobustnessAndTelemetry();
  testCheckpointAtomicAndCacheScope();
  testRcPropagation(argv[1]);
  std::cout << "PASS: test_cli_and_config_parity\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "FAIL: " << e.what() << '\n';
  return 1;
}
