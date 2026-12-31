// SPDX-License-Identifier: MIT
// Exercise the real CLI with native child processes and a tiny timing design.
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/eval_metrics.h>
#include <ecc_placeopt/flows/route_opt_unified.hpp>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/nesterov_accelerated_gradient_optimizer.h>
#include <ecc_placeopt/runtime/ecos_runtime.hpp>

#include "ieco/eco_session.hpp"
#include "tiny_timing_design.hpp"

#include <nlohmann/json.hpp>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#ifdef __linux__
#include <sys/inotify.h>
#endif
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
namespace flows = ecc_placeopt::flows;
namespace runtime = ecc_placeopt::runtime;
using Json = nlohmann::json;
using Args = std::vector<std::string>;
using Environment = std::vector<std::pair<std::string, std::string>>;

void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

using test_support::readText;
using test_support::writeText;

struct Workspace {
  fs::path root;

  Workspace() {
    auto pattern = (fs::temp_directory_path() / "ecc-placeopt-v2-XXXXXX").string();
    check(::mkdtemp(pattern.data()) != nullptr, "mkdtemp failed");
    root = pattern;
  }
  ~Workspace() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
};

void writeDesign(const fs::path& root) {
  fs::create_directory(root / "ckpt");
  fs::create_directory(root / "resdir");
  writeText(root / "progress.jsonl", "");
  test_support::writeTinyTimingDesign(root);
  writeText(root / "data.spef", R"SPEF(*SPEF "IEEE 1481-1999"
*DESIGN "v2_top"
*DIVIDER /
*DELIMITER :
*BUS_DELIMITER []
*T_UNIT 1 PS
*C_UNIT 1 FF
*R_UNIT 1 OHM
*L_UNIT 1 HENRY
*D_NET data 2
*CONN
*I ff0:Q O *D DFFX1
*I ff1:D I *D DFFX1
*CAP
1 ff0:Q 1
2 ff1:D 1
*RES
1 ff0:Q ff1:D 15
*END
)SPEF");
}

struct Result {
  int code;
  std::string err;

  void expectSuccess(const std::string& label) const {
    check(code == 0, label + " exited " + std::to_string(code) + "\n" + err);
  }

  void expectFailure(const std::string& diagnostic) const {
    check(code != 0 && err.find(diagnostic) != std::string::npos,
          "Expected failure mentioning " + diagnostic + ", exit " + std::to_string(code) + "\n" + err);
  }
};

struct Cli {
  fs::path root;
  std::string binary;

  Result run(Args args, const Environment& env = {}, bool cancel = false) const {
    args.insert(args.begin(), binary);
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    const auto pid = ::fork();
    check(pid >= 0, "fork failed");
    if (pid == 0) {
      if (::chdir(root.c_str()) != 0) ::_exit(126);
      const int log = ::open("stderr.log", O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (log < 0 || ::dup2(log, STDERR_FILENO) < 0) ::_exit(126);
      if (log != STDERR_FILENO) ::close(log);
      for (const char* key : {"ECOS_TOOL_RESULT_DIR_FD", "ECOS_TOOL_RESULT_PATH", "ECOS_ATTEMPT_ID",
                              "ECOS_INVOCATION_ID", "ECOS_PASS_ID", "ECOS_CRASH_PIPE_FD",
                              "ECC_REPLAY_CAPTURE_DIR"}) {
        if (::unsetenv(key) != 0) ::_exit(126);
      }
      for (const auto& [key, value] : env) {
        if (::setenv(key.c_str(), value.c_str(), 1) != 0) ::_exit(126);
      }
      ::execv(binary.c_str(), argv.data());
      ::_exit(127);
    }
    if (cancel) {
      // Opening the FIFO writer succeeds only once the CLI has installed its
      // signal handlers and reached the blocking database config read.
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
      int writer;
      while ((writer = ::open((root / "blocked.json").c_str(), O_WRONLY | O_NONBLOCK)) < 0 &&
             errno == ENXIO && std::chrono::steady_clock::now() < deadline) {
        ::usleep(10000);
      }
      ::kill(pid, writer >= 0 ? SIGTERM : SIGKILL);
      if (writer >= 0) ::close(writer);
    }
    int status = 0;
    pid_t waited;
    do {
      waited = ::waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    check(waited == pid, "waitpid failed");
    const auto err = readText(root / "stderr.log");
    check(WIFEXITED(status), "CLI terminated abnormally, wait status " + std::to_string(status) + "\n" + err);
    const int code = WEXITSTATUS(status);
    check(code != 126 && code != 127, "CLI setup or execv failed");
    return {code, err};
  }

  Result flow(Args args, const Environment& env = {}) const {
    args.insert(args.end(), {"--db-config", "db.json", "--def", "design.def", "--design", "v2_top",
                             "--lib", "cells.lib", "--sdc", "design.sdc", "--checkpoint-dir", "ckpt"});
    return run(std::move(args), env);
  }
};

void testManagedRun(const Cli& cli) {
  const auto& root = cli.root;
  const auto resdir = root / "resdir";
  const int fd = ::open(resdir.c_str(), O_RDONLY | O_DIRECTORY);
  check(fd >= 0, "Cannot open trusted result directory");
  const auto result = cli.flow(
      {"--mode", "place_opt_unified", "--stop-after", "preplace",
       "--output-def", (root / "out.def").string(),
       "--output-verilog", (root / "out.v").string(),
       "--telemetry-json", (root / "tel.json").string(),
       "--progress-jsonl", (root / "progress.jsonl").string(),
       "--geometry-snapshot-dir", (root / "geom").string(),
       "--clock-tree-out-dir", (root / "ct").string()},
      {{"ECOS_TOOL_RESULT_DIR_FD", std::to_string(fd)}, {"ECOS_ATTEMPT_ID", "att-v2-test"},
       {"ECOS_INVOCATION_ID", "inv-v2-test"}, {"ECOS_PASS_ID", "placement"}});
  ::close(fd);
  result.expectSuccess("Managed preplace");

  const auto path = resdir / "tool-result.v1.json";
  check(fs::is_regular_file(path) && fs::file_size(path) <= 256 * 1024, "Missing or oversized tool result");
  const Json report = Json::parse(readText(path));
  const std::set<std::string> allowed = {
      "schema_version", "attempt_id", "invocation_id", "tool_id", "tool_version", "pass_id",
      "backend", "phase", "solver_started", "status", "observations", "artifacts"};
  for (const auto& [key, value] : report.items()) {
    check(allowed.count(key), "Unexpected tool result key " + key);
  }
  check(report.at("schema_version") == 1 && report.at("attempt_id") == "att-v2-test" &&
            report.at("invocation_id") == "inv-v2-test" && report.at("tool_id") == "placeopt" &&
            report.at("pass_id") == "placement" && report.at("status") == "ok",
        "Invalid managed tool result " + report.dump());
  const auto& facts = report.at("observations").at(0).at("facts");
  const auto tel = Json::parse(readText(root / "tel.json"));
  check(tel.at("terminal_stage") == "preplace" && tel.at("sta_backend") == "ista_inc" &&
            tel.at("legal") == true && tel.at("legal_violations") == 0 &&
            !tel.at("rc_provenance").get<std::string>().empty(),
        "Unexpected preplace telemetry " + tel.dump());
  for (const char* key : {"terminal_stage", "executed_gp", "invoked_icts", "legal", "legal_violations",
                          "sta_backend", "rc_provenance"}) {
    check(facts.at(key) == tel.at(key), std::string("Tool result and telemetry disagree on ") + key);
  }

  std::ifstream progress(root / "progress.jsonl");
  std::string line;
  int64_t last = 0;
  while (std::getline(progress, line)) {
    const Json event = Json::parse(line);
    const auto seq = event.at("seq").get<int64_t>();
    check(seq > last && !event.at("stage").get<std::string>().empty() &&
              !event.at("event_kind").get<std::string>().empty() && event.at("attempt_id") == "att-v2-test",
          "Invalid progress event " + line);
    last = seq;
  }
  check(last > 0 && progress.eof(), "Missing or unreadable progress stream");
  for (const char* name : {"out.def", "out.v"}) {
    struct stat st {};
    check(::stat((root / name).c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 && st.st_nlink == 1,
          std::string("Missing, empty or hardlinked export ") + name);
  }
  check(fs::is_regular_file(root / "geom/geometry.manifest"), "Missing geometry manifest");
  for (const char* part : {"meta", "nodes", "edges", "timing", "strings"}) {
    const auto file = root / "ct" / ("geometry.clock_tree." + std::string(part) + ".bin");
    check(fs::is_regular_file(file), "Missing " + file.string());
  }
  for (const auto& art : report.at("artifacts")) {
    const auto rel = art.at("rel_path").get<std::string>();
    check(!rel.empty() && rel.front() != '/' && fs::is_regular_file(root / rel),
          "Artifact must be a regular file inside working dir: " + art.dump());
  }
}

void testShadowProvenance(const std::string& binary) {
  Workspace workspace;
  const Cli cli{workspace.root, binary};
  const auto& root = cli.root;
  writeDesign(root);
  // A negative-slack, two-gate cone is required for a real shadow trial.
  auto cells = readText(root / "cells.lef");
  cells.insert(cells.find("END LIBRARY"), R"LEF(MACRO INVX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END INVX1
)LEF");
  writeText(root / "cells.lef", cells);
  auto lib = readText(root / "cells.lib");
  lib.insert(lib.rfind('}'), R"LIB(
  cell(INVX1) {
    area : 0.60;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output; function : "!A"; max_capacitance : 0.080;
      timing() {
        related_pin : "A"; timing_sense : negative_unate;
        cell_rise(d2x2) { values ("0.025, 0.090", "0.035, 0.105"); }
        cell_fall(d2x2) { values ("0.025, 0.090", "0.035, 0.105"); }
        rise_transition(d2x2) { values ("0.015, 0.055", "0.022, 0.070"); }
        fall_transition(d2x2) { values ("0.015, 0.055", "0.022, 0.070"); }
      }
    }
  }
)LIB");
  writeText(root / "cells.lib", lib);
  auto def = readText(root / "design.def");
  def.replace(def.find("COMPONENTS 2"), 12, "COMPONENTS 4");
  def.insert(def.find("END COMPONENTS"), "- i1 INVX1 + PLACED ( 8000 1000 ) N ;\n"
                                         "- i2 INVX1 + PLACED ( 16000 1000 ) N ;\n");
  def.replace(def.find("NETS 4"), 6, "NETS 6");
  def.replace(def.find("( ff1 D )"), 9, "( i1 A ) ;\n- n1 ( i1 Y ) ( i2 A ) ;\n- n2 ( i2 Y ) ( ff1 D )");
  writeText(root / "design.def", def);
  writeText(root / "design.sdc", "create_clock -name clk -period 0.05 [get_ports clk]\n");
  writeText(root / "wire.captab", test_support::kThermalTable);
  const int fd = ::open((root / "resdir").c_str(), O_RDONLY | O_DIRECTORY);
  check(fd >= 0, "cannot open shadow result directory");
  const auto result = cli.flow({"--mode", "place_opt_unified", "--sta-backend", "opensta",
      "--sta-threads", "1", "--phymap-shadow", "1", "--strict-captbl", "1",
      "--captbl", "wire.captab", "--telemetry-json", "shadow.json"},
      {{"ECOS_TOOL_RESULT_DIR_FD", std::to_string(fd)}, {"ECOS_ATTEMPT_ID", "att-shadow"}});
  ::close(fd);
  result.expectSuccess("PhyMap shadow");
  const auto report = Json::parse(readText(root / "resdir/tool-result.v1.json"));
  const auto shadow = Json::parse(readText(root / "shadow.json"));
  check(shadow.at("ok") && shadow.at("unchanged") && shadow.at("cones_tried") == 1 &&
            shadow.at("rc_provenance") == "captbl_3d" &&
            report.at("observations").at(0).at("facts").at("rc_provenance") == "captbl_3d",
        "shadow provenance disagrees with managed result");
}

void testRejections(const Cli& cli) {
  const auto bad = cli.run({"--mode", "place_opt_unified", "--bogus-unknown-flag", "1",
                            "--db-config", "a", "--def", "b", "--design", "c"});
  bad.expectFailure("unknown option");
  check(bad.code == 2, "Unknown option must exit 2");

  const auto forbidden = cli.root / "forbidden.json";
  cli.flow({"--mode", "place_opt_unified", "--stop-after", "preplace"},
           {{"ECOS_ATTEMPT_ID", "att-no-fd"}, {"ECOS_TOOL_RESULT_PATH", forbidden.string()}})
      .expectFailure("ECOS_TOOL_RESULT_DIR_FD");
  check(!fs::exists(forbidden), "Managed result escaped the trusted directory");

  writeText(cli.root / "malformed.captbl", "malformed capacitance table\n");
  cli.flow({"--mode", "place_opt_unified", "--stop-after", "preplace",
            "--strict-captbl", "1", "--captbl", "malformed.captbl"})
      .expectFailure("strict_captbl");
  cli.flow({"--mode", "place_opt_unified", "--stop-after", "preplace", "--min-lib", "missing.lib"})
      .expectFailure("missing.lib");
}

void testConfig(const Cli& cli) {
  ecc_placeopt::CliConfigLoadRequest req;
  req.mode = "macro_placement";
  req.config_path = cli.root / "config.json";
  req.def_input = cli.root / "design.def";
  req.design_name = "v2_top";
  req.result_dir = (cli.root / "results").string();
  const auto geometry = [&](const Json& input) {
    writeText(req.config_path, input.dump());
    return ecc_placeopt::load_cli_placeopt_config(req).geometry;
  };
  const auto halo = geometry({{"macro_halo_x", 500}, {"macro_halo_y", 750}});
  check(halo.macro_halo_x == 500 && halo.macro_halo_y == 750, "Explicit macro halos overwritten");
  const auto defaults = geometry(Json::object());
  check(defaults.macro_halo_x == 2000 && defaults.macro_halo_y == 2000, "Wrong default macro halos");

  req.mode = "placement";
  const auto cfg = geometry({{"target_density", 0.4}, {"gpu", 0}, {"num_threads", 1},
                             {"global_place_flag", 0}, {"legalize_flag", 0}, {"detailed_place_flag", 0}});
  check(std::abs(cfg.target_density - 0.4) < 1e-9, "Explicit density overwritten by config loader");
  // The S4 policy is applied in the CLI after the typed config has been loaded.
  const auto run = cli.flow({"--mode", "place_opt_unified", "--stop-after", "legalize",
                             "--config", "config.json", "--result-dir", req.result_dir,
                             "--enable-coarse-fine-split", "0", "--disable-gp-routability", "1"});
  run.expectSuccess("Explicit density");
  check(run.err.find("[S4-TDP-MAINLINE] active=1 target_density=0.4 ") != std::string::npos,
        "S4 did not preserve the explicit density\n" + run.err);
}

void testClockAndRouting(const Cli& cli) {
  using flows::ClockPolicy;
  check(flows::parseClockPolicy("ideal") == ClockPolicy::kIdeal &&
            flows::parseClockPolicy("propagated") == ClockPolicy::kPropagated &&
            flows::parseClockPolicy("none") == ClockPolicy::kNone &&
            flows::parseClockPolicy("auto") == ClockPolicy::kAuto,
        "Incorrect clock policy");
  try {
    (void)flows::parseClockPolicy("invalid");
    throw std::runtime_error("Accepted invalid clock policy");
  } catch (const std::invalid_argument&) {
  }
  cli.flow({"--mode", "route_opt_unified", "--resume-from", "post_cts", "--stop-after", "post_cts",
            "--clock-policy", "ideal", "--enable-post-cts-opt", "0"})
      .expectSuccess("Ideal clock resume");
  cli.flow({"--mode", "route_opt_unified", "--resume-from", "global_route", "--stop-after", "detailed_route",
            "--enable-detailed-route", "0", "--telemetry-json", "handoff.json"})
      .expectSuccess("Detailed route handoff");
  const auto handoff = Json::parse(readText(cli.root / "handoff.json"));
  check(handoff.at("terminal_stage") == "detailed_route_handoff", "Incorrect handoff " + handoff.dump());

  const auto conflict = cli.flow({"--mode", "route_opt_unified", "--resume-from", "global_route",
                                  "--stop-after", "detailed_route", "--enable-detailed-route", "1",
                                  "--spef", "data.spef", "--telemetry-json", "conflict.json"});
  conflict.expectFailure("post_dr_spef_eco_conflicts_with_enable_detailed_route");
  const auto failed = Json::parse(readText(cli.root / "conflict.json"));
  check(failed.at("terminal_stage") == "detailed_route_failed", "Incorrect DR failure " + failed.dump());
}

void testCancellation(const Cli& cli) {
  check(::mkfifo((cli.root / "blocked.json").c_str(), 0600) == 0, "mkfifo failed");
  const auto result = cli.run({"--mode", "place_opt_unified", "--db-config", "blocked.json",
                               "--def", "design.def", "--design", "v2_top", "--progress-jsonl", "cancel.jsonl"},
                              {}, true);
  check(result.code == 128 + SIGTERM, "SIGTERM not handled\n" + result.err);
  std::ifstream progress(cli.root / "cancel.jsonl");
  Json last;
  for (std::string line; std::getline(progress, line);) last = Json::parse(line);
  check(last.at("event_kind") == "cancelled", "Missing cancellation event");

  runtime::installCrashAndCancelHandlers();
  check(!runtime::isCancelRequested(), "Unexpected initial cancellation");
  check(std::raise(SIGINT) == 0 && runtime::isCancelRequested(), "SIGINT did not request cancellation");
  flows::UnifiedFlowConfig cfg;
  cfg.cancel_requested_fn = runtime::isCancelRequested;
  ieco::EcoSession session;
  const auto tel = flows::runFullUnifiedFlow(session, cfg);
  runtime::resetCancelForTesting();
  check(!tel.ok && tel.cancelled && tel.failure_reason == "cancelled_by_signal",
        "Unified flow ignored cancellation");
}

void testReplay(const fs::path& root) {
  const auto dir = root / "replay";
  check(::setenv("ECC_REPLAY_CAPTURE_DIR", dir.c_str(), 1) == 0 &&
            ::setenv("ECC_REPLAY_SAMPLE_ITERATIONS", "1", 1) == 0, "Cannot set replay environment");
  ecc_placeopt::MacroPlaceDB db;
  db.num_physical_nodes = 1;
  db.node_names = {"ff0"};
  db.node_size_x = {12};
  db.node_size_y = {10};
  ecc_placeopt::PlaceOptConfig cfg;
  cfg.geometry.scale_factor = 0.5;
  cfg.geometry.shift_factor = {100, 200};
  const auto hook = runtime::makeGpReplayIterationHook(&db, &cfg, "fine_gp");
  check(static_cast<bool>(hook), "Replay hook missing");
  ecc_placeopt::EvalMetrics metrics(1);
  metrics.hpwl = torch::tensor(42.0);
  const auto pos = torch::tensor({3.0, 5.0});
  ecc_placeopt::NesterovAcceleratedGradientOptimizer optimizer(pos, 0.1, {}, {});
#ifdef __linux__
  // A complete file after the call alone would also pass for a direct,
  // non-atomic write. Observe the rename into the capture directory.
  fs::create_directory(dir);
  const int watcher = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
  check(watcher >= 0 && ::inotify_add_watch(watcher, dir.c_str(), IN_MOVED_TO) >= 0,
        "Cannot observe replay publication");
#endif
  hook(metrics, pos, optimizer);

#ifdef __linux__
  alignas(inotify_event) char buffer[4096];
  const auto bytes = ::read(watcher, buffer, sizeof(buffer));
  ::close(watcher);
  check(bytes > static_cast<ssize_t>(sizeof(inotify_event)), "No atomic replay rename");
  const auto* event = reinterpret_cast<const inotify_event*>(buffer);
  check((event->mask & IN_MOVED_TO) && event->len && fs::is_regular_file(dir / event->name),
        "Replay rename did not publish the final file");
#endif
  size_t count = 0;
  for (const auto& entry : fs::directory_iterator(dir)) {
    check(entry.path().extension() == ".json", "Replay left a temporary file");
    const auto frame = Json::parse(readText(entry.path()));
    const auto& instance = frame.at("objects").at("inst:ff0");
    check(frame.at("phase") == "global_placement" && frame.at("state_domain") == "gp_iteration" &&
              instance.at("bbox") == Json::array({106, 210, 130, 230}) &&
              frame.at("metrics").at("iteration") == 1 && frame.at("metrics").at("hpwl") == 42.0,
          "Invalid GP replay frame " + frame.dump());
    ++count;
  }
  check(count == 1, "Expected one atomically published frame");
}
void testStandaloneTelemetry(const Cli& cli) {
  const auto cfg_path = cli.root / "standalone_place.json";
  writeText(cfg_path, Json({{"gpu", 0},
                            {"with_sta", 1},
                            {"timing_eval_flag", 1},
                            {"diff_timing_driven_placement", 1},
                            {"differentiable_timing_obj", 1},
                            {"timing_opt_enabled", 1},
                            {"timing_placement_carrier", "star_pin_pair"},
                            {"global_place_flag", 1},
                            {"legalize_flag", 1},
                            {"detailed_place_flag", 0},
                            {"routability_opt_flag", 0},
                            {"l_shape_routability_flag", 0},
                            {"target_density", 0.5},
                            {"num_bins_x", 8},
                            {"num_bins_y", 8},
                            {"deterministic_flag", 1},
                            {"global_place_stages",
                             Json::array({{{"num_bins_x", 8},
                                           {"num_bins_y", 8},
                                           {"iteration", 10},
                                           {"learning_rate", 0.01},
                                           {"learning_rate_decay", 1.0},
                                           {"wirelength", "weighted_average"},
                                           {"optimizer", "nesterov"}}})}})
                          .dump(2));
  const auto res = cli.run({"--mode", "placement", "--clock-policy", "none",
                            "--config", cfg_path.string(),
                            "--db-config", "db.json", "--def", "design.def", "--design", "v2_top",
                            "--result-dir", "standalone_res",
                            "--output-def", "standalone_out.def",
                            "--output-verilog", "standalone_out.v",
                            "--telemetry-json", "standalone_tel.json",
                            "--ppa", "standalone_ppa.json"});
  res.expectSuccess("Standalone no_clock placement");
  const auto tel = Json::parse(readText(cli.root / "standalone_tel.json"));
  check(tel.at("ok") == true && tel.at("completed") == true &&
            tel.at("mode") == "placement" && tel.at("terminal_stage") == "placement" &&
            tel.at("executed_gp") == true && tel.at("legal") == true &&
            tel.at("legal_violations") == 0,
        "Unexpected standalone placement telemetry " + tel.dump());
  check(fs::is_regular_file(cli.root / "standalone_out.def") &&
            fs::is_regular_file(cli.root / "standalone_out.v"),
        "Missing standalone placement outputs");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 2, "Expected the ecc-placeopt executable path");
    Workspace workspace;
    const Cli cli{workspace.root, fs::absolute(argv[1]).string()};
    writeDesign(cli.root);
    testManagedRun(cli);
    if (ieco::TimingView::isOpenStaAvailable()) testShadowProvenance(cli.binary);
    testRejections(cli);
    testConfig(cli);
    testClockAndRouting(cli);
    testCancellation(cli);
    testReplay(cli.root);
    testStandaloneTelemetry(cli);
    std::cout << "[PASS] placeopt v2 contracts\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
