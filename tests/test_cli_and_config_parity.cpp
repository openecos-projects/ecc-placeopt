// SPDX-License-Identifier: MIT
// Verifies CLI --help / -h / --version / error exit codes, 100% usage parity
// for key unified-flow and CapTable3D flags, PDK-agnostic buffer defaults, and
// loadSizerRcConfigJson() parsing of RC, CapTable3D, temperature, and margin fields.

#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/flows/unified_flow_types.hpp>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_topology.h>
#include <ecc_placeopt/version.h>

#include "PlaceDBTiming.h"
#include "PlaceoptSession.h"
#include "ieco/design_view.hpp"
#include "ieco/eco_session.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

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
  // 1. --version exits 0 and prints 0.1.0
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
  const fs::path work =
      fs::temp_directory_path() / ("test_ecc_placeopt_ckpt_f07_f08_" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(work, ec);
  fs::create_directories(work / "ckpt", ec);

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
  fs::remove_all(work, ec);
}

void testConfigAndAutoBufferDefaults() {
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
  const fs::path tmp_json = fs::temp_directory_path() / "test_ecc_placeopt_sizer_rc.json";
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
  fs::remove(tmp_json);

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

}  // namespace

int main(int argc, char** argv) {
  check(argc >= 2, "usage: test_cli_and_config_parity <path-to-ecc-placeopt>");
  testCliParity(argv[1]);
  testConfigAndAutoBufferDefaults();
  testConfigRobustnessAndTelemetry();
  testCheckpointAtomicAndCacheScope();
  std::cout << "PASS: test_cli_and_config_parity\n";
  return 0;
}
