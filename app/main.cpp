// Native entry point for ECC placement, timing optimization, CTS, and routing.
//
//   ecc-placeopt --mode unified_flow|place_opt_unified|ccopt_unified|route_opt_unified|
//                       placement|legalization|macro_placement|diff_sizing|diff_opt
//                --db-config <db.json> --def <input.def> --design <name>
//                [--config <dreamplace.json>] [--output-def <out.def>] [--output-verilog <out.v>]
//                [--result-dir <dir>] [--ppa <final_ppa.json>] [--set key=<json>]...
//   ecc-placeopt --help | -h | --version
//
// --set assigns a parameter after the mode overrides (repeatable; a key of
// the form global_place_stages.<i>.<field> sets one stage field).
//
// Parameters are built from the JSON config with explicit keys, flow defaults,
// paths, and mode overrides. The design is read through ECC-Tools'
// PlaceoptSession (tech LEF, LEFs, DEF). macro_placement writes the frozen
// macro candidates back and saves the macro Tcl with --macro-tcl.

#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/flows/diff_opt.h>
#include <ecc_placeopt/flows/diff_sizing.h>
#include <ecc_placeopt/io/export_sanitizer.h>
#if ECC_PLACEOPT_HAS_IECO
#include <ecc_placeopt/analysis/utilization_util.hpp>
#include <ecc_placeopt/flows/place_opt_unified.hpp>
#include <ecc_placeopt/flows/repair_buffering.h>
#include <ecc_placeopt/flows/route_opt_unified.hpp>
#include <ecc_placeopt/flows/unified_flow_types.hpp>
#include <ecc_placeopt/legalizer/placement_checker.hpp>
#include <ecc_placeopt/opt/repair/remove_buffers.hpp>
#include <ecc_placeopt/opt/phymap/phymap_resyn.hpp>
#include <ecc_placeopt/opt/resyn/lowstack_cone_resyn.hpp>
#include "ieco/eco_session.hpp"
#endif
#if ECC_PLACEOPT_HAS_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/cuda.h>
#endif
#include <ecc_placeopt/placer.h>
#include <ecc_placeopt/eval_metrics.h>
#include <ecc_placeopt/nesterov_accelerated_gradient_optimizer.h>
#include <ecc_placeopt/version.h>
#include <ecc_placeopt/runtime_profile.h>
#include <ecc_placeopt/runtime/ecos_runtime.hpp>

#include "PlaceoptSession.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace ecc_placeopt;
namespace fs = std::filesystem;

namespace {

int usage(std::ostream& os = std::cerr, int exit_code = 2) {
  os << "usage: ecc-placeopt --mode unified_flow|place_opt_unified|ccopt_unified|route_opt_unified|\n"
        "                           placement|legalization|macro_placement|diff_sizing|diff_opt\n"
        "                    --db-config <db.json> --def <input.def> --design <name>\n"
        "                    [--config <dreamplace.json>] [--diff-sizing-config <diff_sizing.json>]\n"
        "                    [--output-def <out.def>] [--output-verilog <out.v>] [--macro-tcl <out.tcl>]\n"
        "                    [--result-dir <dir>] [--ppa <ppa.json>] [--telemetry-json <telemetry.json>]\n"
        "                    [--stop-after <stage>] [--resume-from <stage>] [--checkpoint-dir <dir>]\n"
        "                    [--progress-jsonl <path>] [--clock-tree-out-dir <dir>]\n"
        "                    [--geometry-snapshot-dir <dir> [--geometry-thumbnail <png>]]\n"
        "                    [--set key=<json>]...\n"
        "\n"
        "Timing, Libraries & 3D CapTable RC:\n"
        "  [--sta-backend <ista_inc|opensta>] [--sta-threads <N>] [--sta-delay-calc <dmp_ceff_elmore|arnoldi>]\n"
        "  [--lib <typ.lib>]... [--link-lib <reference.lib>]... [--min-lib <min.lib>]... [--dont-use <glob>]...\n"
        "  [--sdc <design.sdc>] [--min-sdc <hold.sdc>] [--test-sdc <setup.sdc> --test-min-sdc <hold.sdc>]\n"
        "  [--spef <setup.spef> [--min-spef <hold.spef>]] [--timing-rc-mode <placement|gr|spef>] [--flow-kind <kind>]\n"
        "  [--sizer-config <sizer.json>] [--gr-setup-use-lef-rc <0|1>]\n"
        "  [--captbl <late.captbl>] [--early-captbl <early.captbl>] [--early-res-captbl <early_res.captbl>]\n"
        "  [--strict-captbl <0|1>] [--clock-policy <auto|ideal|propagated|none>]\n"
        "  [--late-temp-c <celsius>] [--early-temp-c <celsius>]\n"
        "  [--hold-margin <ns>] [--slew-margin <frac|pct>] [--cap-margin <frac|pct>]\n"
        "  [--max-fanout <N>] [--max-utilization <ratio>] (default: 0.96)\n"
        "\n"
        "Placement, Resynthesis & Cone Optimization:\n"
        "  [--s4-dmetric-mainline <0|1>] [--enable-fast-egr <0|1>] [--disable-gp-routability <0|1>]\n"
        "  [--l-shape-pr600-align <0|1>] [--enable-coarse-fine-split <0|1>] [--deferred-midplace-opt <0|1>]\n"
        "  [--enable-preplace-drv <0|1>] [--enable-preplace-lowstack-resyn <0|1>]\n"
        "  [--preplace-lowstack-scope <scope>] [--preplace-lowstack-min-delay <0|1>]\n"
        "  [--enable-midplace-resyn <0|1>] [--enable-midplace-abc-resyn <0|1>]\n"
        "  [--enable-midplace-hfn <0|1>] [--enable-two-tier-hfn <0|1>] [--enable-midplace-gobi <0|1>]\n"
        "  [--enable-midplace-lowstack-resyn <0|1>] [--midplace-lowstack-scope <scope>] [--midplace-lowstack-min-delay <0|1>]\n"
        "  [--enable-midplace-resyn-v2 <0|1>] [--enable-midplace-resyn-v2-shadow <0|1>]\n"
        "  [--enable-midplace-resyn-v2-compact <0|1>] [--enable-midplace-resyn-v2-dual-lib <0|1>]\n"
        "  [--enable-midplace-resyn-v2-wire-load <0|1>] [--enable-midplace-resyn-v2-b2b <0|1>]\n"
        "  [--phase2-engine <skip|abc|physyn>] [--phase2-max-cones <N>] [--phase2-shadow <0|1>]\n"
        "  [--phymap-shadow <positive-cone-count>]\n"
        "  [--inflation-buffering <0|1>] [--cone-opt <0|1>] [--cone-opt-windows <N>] [--cone-opt-area-budget <frac>]\n"
        "  [--enable-stage2b-diff-sizing <0|1>] [--enable-post-place-resyn <0|1>]\n"
        "  [--enable-post-place-resyn-a1 <0|1>] [--enable-post-place-resyn-a2 <0|1>]\n"
        "  [--coneopt-slack-loss-cones <0|1>] [--coneopt-per-group-band <0|1>]\n"
        "  [--coneopt-flow-ranking <0|1>] [--coneopt-independent-topology-waves <0|1>]\n"
        "\n"
        "CTS, Post-CTS, Global/Detailed Routing & Post-GR:\n"
        "  [--cts-config <cts.json>] [--cts-work-dir <dir>] [--enable-post-cts-opt <0|1>]\n"
        "  [--post-cts-coneopt-only <0|1>] [--post-cts-coneopt-inverter-pair <0|1>]\n"
        "  [--post-cts-coneopt-load-isolation <0|1>] [--post-cts-coneopt-max-area-growth <fraction>]\n"
        "  [--enable-useful-skew <0|1>] [--enable-pre-cts-useful-skew <0|1>]\n"
        "  [--pre-cts-uskew-max-pull-ps <ps>] [--pre-cts-uskew-max-push-ps <ps>]\n"
        "  [--enable-hold-repair <0|1>] [--prehold-coneopt-unlock-hold <0|1>]\n"
        "  [--gr-router exact_egr|fast_egr|irt] [--early-exact-egr <0|1>]\n"
        "  [--min-route-layer <name|idx>] [--max-route-layer <name|idx>]\n"
        "  [--rt-config <routing.json>] [--rt-threads <N>] [--rt-temp-dir <dir>]\n"
        "  [--enable-detailed-route <0|1>] [--dr-mode fresh|resident|verified-native-gr]\n"
        "  [--fail-on-dr-drc <0|1>]\n"
        "  [--post-gr-data-only <0|1>] [--post-gr-vt-sweep <0|1>] [--post-gr-early-tree <0|1>]\n"
        "  [--post-gr-branch-split <0|1>] [--post-gr-logic-isolation <0|1>] [--post-gr-tns-polish <0|1>]\n"
        "  [--post-gr-vg-probes <count>] [--post-gr-vg-policy legacy|prefilter|per-net|joint]\n"
        "  [--post-gr-setup-search branches,branch-drivers,drivers,frontier,depth,backup,pin-flow,checkpoint,adaptive,profile]\n"
        "  [--post-gr-setup-sdc <setup.sdc> --post-gr-setup-lib <setup.lib>]...\n"
        "  [--post-gr-setup-temp-c <celsius>]\n"
        "  [--post-gr-setup-use-hold-rc <0|1>] [--post-gr-setup-only <0|1>]\n"
        "  [--post-gr-setup-worst-tns <0|1>] [--post-gr-setup-passes <count>]\n"
        "  [--post-gr-setup-repair-test-hold <0|1>] [--post-gr-drv-reserve-share <0..1>]\n"
        "\n"
        "General:\n"
        "  ecc-placeopt --help | -h\n"
        "  ecc-placeopt --version\n";
  return exit_code;
}

void ensure_bundled_tcl_library(const char* argv0) {
  auto has_init_tcl = [](const fs::path& dir) -> bool {
    std::error_code ec;
    return !dir.empty() && fs::is_regular_file(dir / "init.tcl", ec) && !ec;
  };
  if (const char* existing = std::getenv("TCL_LIBRARY");
      existing != nullptr && existing[0] != '\0' && has_init_tcl(fs::path(existing))) {
    return;
  }

  std::vector<fs::path> candidates;
  if (const char* share_env = std::getenv("ECC_PLACEOPT_SHARE_DIR");
      share_env != nullptr && share_env[0] != '\0') {
    candidates.push_back(fs::path(share_env) / "tcl8.6");
  }

  auto push_relative_candidates = [&](const fs::path& exe_path) {
    if (exe_path.empty()) return;
    const fs::path exe_dir = exe_path.parent_path();
    if (exe_dir.empty()) return;
    // Covers bin/ecc-placeopt (1 up), libexec/ecc-placeopt/ecc-placeopt (2 up),
    // and bundled glibc/ld-linux-x86-64.so.2 (3 up when launched via ld-linux).
    fs::path base = exe_dir;
    for (int up = 1; up <= 3; ++up) {
      base = base.parent_path();
      if (base.empty()) break;
      candidates.push_back(base / "share" / "ecc-placeopt" / "tcl8.6");
      candidates.push_back(base / "lib" / "tcl8.6");
      candidates.push_back(base / "lib64" / "tcl8.6");
    }
  };

  std::error_code ec;
  const fs::path self_exe = fs::read_symlink("/proc/self/exe", ec);
  if (!ec && !self_exe.empty()) {
    push_relative_candidates(self_exe);
  }
  if (argv0 != nullptr && argv0[0] != '\0') {
    const fs::path arg_path = fs::weakly_canonical(fs::path(argv0), ec);
    if (!ec && !arg_path.empty()) {
      push_relative_candidates(arg_path);
    }
  }

  for (const auto& dir : candidates) {
    if (has_init_tcl(dir)) {
      const fs::path clean = fs::weakly_canonical(dir, ec);
      const std::string chosen = (!ec && !clean.empty()) ? clean.string() : dir.string();
      setenv("TCL_LIBRARY", chosen.c_str(), 1);
      return;
    }
  }
}

using Args = std::map<std::string, std::string>;

void checkCancellation() {
  if (runtime::isCancelRequested()) throw std::runtime_error("cancelled by signal");
}

struct CliRun {
  runtime::ManagedToolResultBuilder result;
  std::optional<runtime::ProgressJsonlWriter> progress;
  bool database_started = false;

  void event(const std::string& stage, const std::string& kind, const std::string& detail = {}) {
    if (kind == "stage_start" && stage != "run") {
      result.terminal_stage = stage;
#if ECC_PLACEOPT_HAS_IECO
      const auto id = flows::parseUnifiedStage(stage);
      runtime::setCrashStageId(id == flows::UnifiedStage::kNone ? 10 : static_cast<uint32_t>(id));
#else
      runtime::setCrashStageId(10);
#endif
    }
    if (progress) progress->write(stage, kind, detail);
  }

  void startPlacement(const PlaceOptConfig& cfg, const std::string& stage) {
    checkCancellation();
    result.gpu = cfg.device.gpu;
    event(stage, "stage_start");
#if ECC_PLACEOPT_HAS_CUDA
    if (result.gpu && (!torch::cuda::is_available() ||
                       cfg.device.gpu_id >= static_cast<int64_t>(torch::cuda::device_count()))) {
      throw std::runtime_error("CUDA placement device unavailable");
    }
#endif
  }

  void writeReport(const std::string& role, const fs::path& path, const std::string& json) {
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    std::ofstream output(path);
    output << json << '\n';
    output.close();
    if (!output) throw std::runtime_error("cannot write " + path.string());
    result.artifacts.emplace_back(role, path);
  }
};

void configureEngine(PlacementEngine& engine, const std::string& subflow) {
  engine.cancel_requested_fn = runtime::isCancelRequested;
  engine.iteration_hook = runtime::makeGpReplayIterationHook(&engine.placedb, &engine.cfg, subflow);
  if (!runtime_env().gp_state_trace_jsonl.empty()) {
    const std::filesystem::path trace_path = runtime_env().gp_state_trace_jsonl;
    const auto limit = runtime_env().gp_state_trace_steps;
    if (trace_path.has_parent_path()) std::filesystem::create_directories(trace_path.parent_path());
    engine.iteration_hook = [trace_path, limit, replay = std::move(engine.iteration_hook)](
        const EvalMetrics& metric, const torch::Tensor& pos,
        const NesterovAcceleratedGradientOptimizer& optimizer) {
      if (replay) replay(metric, pos, optimizer);
      if (!metric.iteration || *metric.iteration >= limit) return;
      const auto values = [](const torch::Tensor& tensor) -> Params::Json {
        if (!tensor.defined()) return nullptr;
        auto cpu = tensor.detach().to(torch::kCPU, torch::kFloat64).contiguous();
        return std::vector<double>(cpu.data_ptr<double>(), cpu.data_ptr<double>() + cpu.numel());
      };
      Params::Json record{{"iteration", *metric.iteration}, {"pos", values(pos)},
          {"objective", values(metric.objective)}, {"gamma", values(metric.gamma)},
          {"density_weight", values(metric.density_weight)}, {"overflow", values(metric.overflow)},
          {"u_k", values(optimizer.u_k)}, {"v_k", values(optimizer.v_k)},
          {"g_k", values(optimizer.g_k)}, {"g_k_1", values(optimizer.g_k_1)},
          {"a_k", values(optimizer.a_k)}, {"alpha_k", values(optimizer.alpha_k)},
          {"lr", optimizer.lr_tensor.defined() ? values(optimizer.lr_tensor)
              : Params::Json::array({optimizer.lr_value.value_or(0.)})},
          {"obj_eval_count", optimizer.obj_eval_count}};
      std::ofstream stream(trace_path, std::ios::app);
      stream.exceptions(std::ios::failbit | std::ios::badbit);
      stream << record.dump() << '\n';
    };
  }
}

// Both direct serialization and checkpoint reuse replace the directory entry.
// Writing through an existing destination could modify a sealed sibling inode.
void materializeFinalArtifact(const fs::path& src, const fs::path& dst,
                              bool (*direct_save)(const fs::path&, bool)) {
  if (dst.has_parent_path()) fs::create_directories(dst.parent_path());
  const bool copy = !src.empty() && dst.extension() != ".gz" && fs::is_regular_file(src);
  std::error_code ec;
  if (copy && fs::equivalent(src, dst, ec) && !ec && !fs::is_symlink(dst) &&
      fs::hard_link_count(dst, ec) == 1 && !ec) return;

  static std::atomic<uint64_t> seq{0};
  auto tmp = dst.parent_path() / ("." + dst.filename().string() + ".tmp." +
                                 std::to_string(::getpid()) + "." + std::to_string(seq++));
  if (!copy) {
    // Native exporters select compression by suffix.
    tmp += dst.extension();
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (fd < 0) throw std::runtime_error("cannot create " + tmp.string());
    ::close(fd);
  }
  try {
    if (copy) {
      if (!fs::copy_file(src, tmp, fs::copy_options::none, ec) || ec) {
        throw std::runtime_error("failed to copy " + src.string() + " to " + tmp.string());
      }
    } else if (!direct_save(tmp, true)) {
      throw std::runtime_error("failed to write " + dst.string());
    }
    if (!fs::is_regular_file(tmp) || fs::is_symlink(tmp) || fs::hard_link_count(tmp) != 1 ||
        fs::file_size(tmp) == 0 ||
        (copy && fs::file_size(tmp) != fs::file_size(src))) {
      throw std::runtime_error("invalid final artifact " + tmp.string());
    }
    fs::rename(tmp, dst);
  } catch (...) {
    if (!copy || ec != std::errc::file_exists) fs::remove(tmp, ec);
    throw;
  }
}

void exportDesign(CliRun& run, const Args& args, const fs::path& def = {}, const fs::path& verilog = {}) {
  if (args.count("output-def")) {
    materializeFinalArtifact(def, args.at("output-def"), ecc_placeopt::io::exportCleanDef);
    run.result.artifacts.emplace_back("output-def", args.at("output-def"));
  }
  if (args.count("output-verilog")) {
    materializeFinalArtifact(verilog, args.at("output-verilog"), ecc_placeopt::io::exportCleanVerilog);
    run.result.artifacts.emplace_back("output-verilog", args.at("output-verilog"));
  }
}

void exportSnapshots(CliRun& run, const Args& args) {
  auto& result = run.result;
  if (args.count("clock-tree-out-dir")) {
    const auto& dir = args.at("clock-tree-out-dir");
    if (!result.clock_tree_exported) {
      const auto saved = ecc_placeopt_native::saveClockTreeBinary(dir);
      if (!saved.ok) throw std::runtime_error("clock tree export failed: " + saved.message);
      result.clock_tree_exported = true;
    }
    const fs::path base(dir);
    for (const char* part : {"meta", "nodes", "edges", "timing", "strings"}) {
      const fs::path file = base / (std::string("geometry.clock_tree.") + part + ".bin");
      std::error_code ec;
      if (fs::is_regular_file(file, ec) && !ec) {
        result.artifacts.emplace_back(std::string("clock-tree-") + part, file.string());
      }
    }
  }
  if (args.count("geometry-snapshot-dir")) {
    ecc_placeopt_native::GeometrySnapshotOptions options;
    options.output_dir = args.at("geometry-snapshot-dir");
    if (args.count("geometry-thumbnail")) options.thumbnail_path = args.at("geometry-thumbnail");
    if (result.invoked_icts || args.count("clock-tree-out-dir") || result.mode == "ccopt_unified") {
      options.clock_tree_stage = "cts";
    }
    const auto saved = ecc_placeopt_native::saveGeometrySnapshot(options);
    if (!saved.ok) throw std::runtime_error("geometry snapshot failed: " + saved.message);
    result.artifacts.emplace_back("geometry-snapshot", saved.manifest_path);
    if (!options.thumbnail_path.empty()) result.artifacts.emplace_back("geometry-thumbnail", options.thumbnail_path);
  }
}

int runCli(int argc, char** argv, CliRun& run) {
  static const std::unordered_set<std::string> known_options = {
      "cap-margin", "captbl", "checkpoint-dir", "clock-policy", "clock-tree-out-dir", "cone-opt",
      "cone-opt-area-budget", "cone-opt-windows", "coneopt-flow-ranking",
      "coneopt-independent-topology-waves", "coneopt-per-group-band", "coneopt-slack-loss-cones", "config",
      "cts-config", "cts-work-dir", "db-config", "def", "deferred-midplace-opt", "design",
      "diff-sizing-config", "disable-gp-routability", "dont-use", "dr-mode", "early-captbl",
      "early-exact-egr", "early-res-captbl", "early-temp-c", "enable-coarse-fine-split",
      "enable-detailed-route", "enable-fast-egr", "enable-hold-repair", "enable-midplace-abc-resyn",
      "enable-midplace-gobi", "enable-midplace-hfn", "enable-midplace-lowstack-resyn",
      "enable-midplace-resyn", "enable-midplace-resyn-v2", "enable-midplace-resyn-v2-b2b",
      "enable-midplace-resyn-v2-compact", "enable-midplace-resyn-v2-dual-lib",
      "enable-midplace-resyn-v2-shadow", "enable-midplace-resyn-v2-wire-load", "enable-post-cts-opt",
      "enable-post-place-resyn", "enable-post-place-resyn-a1", "enable-post-place-resyn-a2",
      "enable-pre-cts-useful-skew", "enable-preplace-drv", "enable-preplace-lowstack-resyn",
      "enable-stage2b-diff-sizing", "enable-two-tier-hfn", "enable-useful-skew", "fail-on-dr-drc",
      "flow-kind",
      "geometry-snapshot-dir", "geometry-thumbnail", "gr-router", "gr-setup-use-lef-rc", "help",
      "hold-margin", "inflation-buffering", "l-shape-pr600-align", "late-temp-c", "lib", "link-lib",
      "macro-tcl", "max-fanout", "max-route-layer", "max-utilization", "midplace-lowstack-min-delay",
      "midplace-lowstack-scope", "min-lib", "min-route-layer", "min-sdc", "min-spef", "mode", "output-def",
      "output-verilog", "phase2-engine", "phase2-max-cones", "phase2-shadow", "phymap-shadow",
      "post-cts-coneopt-inverter-pair", "post-cts-coneopt-load-isolation",
      "post-cts-coneopt-max-area-growth", "post-cts-coneopt-only", "post-gr-branch-split",
      "post-gr-data-only", "post-gr-drv-reserve-share", "post-gr-early-tree", "post-gr-logic-isolation",
      "post-gr-setup-lib", "post-gr-setup-only", "post-gr-setup-passes", "post-gr-setup-repair-test-hold",
      "post-gr-setup-sdc", "post-gr-setup-search", "post-gr-setup-temp-c",
      "post-gr-setup-use-hold-rc", "post-gr-setup-worst-tns",
      "post-gr-tns-polish", "post-gr-vg-policy", "post-gr-vg-probes", "post-gr-vt-sweep", "ppa",
      "pre-cts-uskew-max-pull-ps", "pre-cts-uskew-max-push-ps", "prehold-coneopt-unlock-hold",
      "preplace-lowstack-min-delay", "preplace-lowstack-scope", "progress-jsonl", "result-dir",
      "resume-from", "rt-config", "rt-temp-dir", "rt-threads", "s4-dmetric-mainline", "s5b1-buffering",
      "s5b1-cone-opt", "s5b1-cone-opt-area-budget", "s5b1-cone-opt-windows", "sdc", "set", "sizer-config",
      "slew-margin", "spef", "sta-backend", "sta-delay-calc", "sta-threads", "stop-after", "strict-captbl",
      "telemetry-json", "test-min-sdc", "test-sdc", "timing-rc-mode", "version",
  };
  bool help = false;
  std::string unknown;
  std::string progress_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) help = true;
    if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) {
      if (std::strcmp(argv[i], "--mode") == 0) run.result.mode = argv[i + 1];
      if (std::strcmp(argv[i], "--progress-jsonl") == 0) progress_path = argv[i + 1];
    }
    if (std::strncmp(argv[i], "--", 2) == 0 && !known_options.count(argv[i] + 2) && unknown.empty()) {
      unknown = argv[i];
    }
  }
  if (unknown.empty() && help) return usage(std::cout, 0);
  if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
    std::cout << "ecc-placeopt " << version() << " (" << git_commit()
              << ", LibTorch " << torch_version() << ", CUDA=" << (cuda_built() ? "on" : "off") << ")\n";
    return 0;
  }
  // Include CLI validation failures in progress, while preserving exit 2 for
  // unknown flags even if the requested progress file is unwritable.
  if (!progress_path.empty()) {
    try {
      run.progress.emplace(progress_path);
      run.result.artifacts.emplace_back("progress-jsonl", progress_path);
      run.event("run", "stage_start", run.result.mode);
    } catch (const std::exception&) {
      if (unknown.empty()) throw;
    }
  }
  if (!unknown.empty()) throw std::invalid_argument("unknown option '" + unknown + "'");
  if (argc % 2 == 0) return usage();
  Args args;
  std::vector<std::string> overrides;
  std::vector<std::string> cli_libs;
  std::vector<std::string> cli_min_libs;
  std::vector<std::string> cli_link_libs;
  std::vector<std::string> cli_post_gr_setup_libs;
  std::vector<std::string> cli_dont_use;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::strncmp(argv[i], "--", 2) != 0 || std::strncmp(argv[i + 1], "--", 2) == 0 ||
        std::strcmp(argv[i], "--version") == 0) return usage();
    if (std::strcmp(argv[i], "--set") == 0) {
      overrides.emplace_back(argv[i + 1]);
    } else if (std::strcmp(argv[i], "--lib") == 0) {
      cli_libs.emplace_back(argv[i + 1]);
    } else if (std::strcmp(argv[i], "--link-lib") == 0) {
      cli_link_libs.emplace_back(argv[i + 1]);
    } else if (std::strcmp(argv[i], "--min-lib") == 0) {
      cli_min_libs.emplace_back(argv[i + 1]);
    } else if (std::strcmp(argv[i], "--post-gr-setup-lib") == 0) {
      cli_post_gr_setup_libs.emplace_back(argv[i + 1]);
    } else if (std::strcmp(argv[i], "--dont-use") == 0) {
      cli_dont_use.emplace_back(argv[i + 1]);
    } else {
      args[argv[i] + 2] = argv[i + 1];
    }
  }
  for (const char* required : {"mode", "db-config", "def", "design"}) {
    if (!args.count(required)) return usage();
  }
  const auto& mode = args["mode"];
  const bool is_unified_mode =
      (mode == "unified_flow" || mode == "place_opt_unified" ||
       mode == "ccopt_unified" || mode == "route_opt_unified");
  if (!is_unified_mode && mode != "placement" && mode != "legalization" &&
      mode != "macro_placement" && mode != "diff_sizing" && mode != "diff_opt") {
    throw std::invalid_argument("unsupported mode '" + mode + "'");
  }
  if (!is_unified_mode && !args.count("config")) return usage();

  if (args.count("geometry-thumbnail") && !args.count("geometry-snapshot-dir")) {
    throw std::invalid_argument("--geometry-thumbnail requires --geometry-snapshot-dir");
  }
  for (const char* key : {"clock-tree-out-dir", "geometry-snapshot-dir", "geometry-thumbnail"}) {
    if (args.count(key) && args.at(key).empty()) {
      throw std::invalid_argument(std::string("--") + key + " requires a nonempty path");
    }
  }
  if (args.count("early-captbl") && args.count("early-res-captbl")) {
    throw std::invalid_argument("--early-captbl and --early-res-captbl are mutually exclusive");
  }
  if (args.count("strict-captbl") && args["strict-captbl"] != "0" && args["strict-captbl"] != "1") {
    throw std::invalid_argument("--strict-captbl expects 0 or 1");
  }
  checkCancellation();
  ensure_bundled_tcl_library(argc > 0 ? argv[0] : nullptr);
  refresh_runtime_env();
  RuntimeProfileSession runtime_profile;
  ECC_PLACEOPT_PROFILE_SCOPE("engine");
  try {
    if (args.count("post-gr-vg-policy") && mode != "unified_flow" && mode != "route_opt_unified") {
      throw std::invalid_argument("--post-gr-vg-policy requires unified_flow or route_opt_unified");
    }
    const bool has_post_gr_setup = args.count("post-gr-setup-sdc") ||
                                   !cli_post_gr_setup_libs.empty() ||
                                   args.count("post-gr-setup-temp-c") ||
                                   args.count("post-gr-setup-only") ||
                                   args.count("post-gr-setup-worst-tns") ||
                                   args.count("post-gr-setup-repair-test-hold") ||
                                   args.count("post-gr-setup-search") ||
                                   args.count("post-gr-setup-passes") ||
                                   args.count("post-gr-setup-use-hold-rc");
    if (has_post_gr_setup && mode != "unified_flow" && mode != "route_opt_unified") {
      throw std::invalid_argument("additional Post-GR setup requires unified_flow or route_opt_unified");
    }
    if (args.count("sta-delay-calc")) {
      if (!is_unified_mode || !args.count("sta-backend") || args.at("sta-backend") != "opensta") {
        throw std::invalid_argument("--sta-delay-calc requires a unified flow with --sta-backend opensta");
      }
      const auto& model = args.at("sta-delay-calc");
      if (model != "dmp_ceff_elmore" && model != "arnoldi") {
        throw std::invalid_argument("--sta-delay-calc expects dmp_ceff_elmore or arnoldi");
      }
    }
    if ((args.count("phase2-engine") || args.count("phase2-max-cones") || args.count("phase2-shadow")) &&
        ((mode != "unified_flow" && mode != "place_opt_unified") || !args.count("config") ||
         !args.count("phase2-engine"))) {
      throw std::invalid_argument("Phase 2 requires unified_flow or place_opt_unified, --config and --phase2-engine");
    }
    if (is_unified_mode) {
#if ECC_PLACEOPT_HAS_IECO
      flows::UnifiedFlowConfig ucfg;
      if (args.count("clock-policy")) ucfg.clock_policy = flows::parseClockPolicy(args.at("clock-policy"));
      if (args.count("clock-tree-out-dir")) ucfg.clock_tree_out_dir = args.at("clock-tree-out-dir");
      if (args.count("geometry-snapshot-dir")) ucfg.geometry_snapshot_dir = args.at("geometry-snapshot-dir");
      ucfg.cancel_requested_fn = runtime::isCancelRequested;
      ucfg.progress_fn = [&](const std::string& stage, const std::string& kind, const std::string& detail) {
        run.event(stage, kind, detail);
      };
      auto parseStrictUnifiedStage = [](const std::string& raw, const char* flag) -> flows::UnifiedStage {
        const auto parsed = flows::parseUnifiedStage(raw);
        if (parsed == flows::UnifiedStage::kNone) {
          throw std::invalid_argument(
              std::string("unknown ") + flag + " stage '" + raw +
              "' (expected preplace, coarse_place, midplace, legalize, cts, post_cts, "
              "global_route, post_gr, or detailed_route)");
        }
        return parsed;
      };
      auto parseStrictFiniteDouble = [](const std::string& raw, const char* flag) -> double {
        const auto invalid = [&]() {
          return std::invalid_argument(std::string(flag) + " must be a finite number, got '" + raw + "'");
        };
        size_t parsed = 0;
        double v;
        try {
          v = std::stod(raw, &parsed);
        } catch (const std::invalid_argument&) {
          throw invalid();
        } catch (const std::out_of_range&) {
          throw invalid();
        }
        if (parsed != raw.size() || !std::isfinite(v)) throw invalid();
        return v;
      };
      auto requireExistingFile = [&](const std::string& raw, const std::string& flag) {
        std::error_code ec;
        if (raw.empty() || !fs::is_regular_file(fs::path(raw), ec) || ec) {
          if (flag.ends_with("captbl") && args.count("strict-captbl") && args.at("strict-captbl") == "1") {
            run.result.failure_rule = "placeopt.rc.captbl_load_error";
            run.result.rc_provenance = "captbl_load_failed";
            flows::UnifiedFlowTelemetry failure;
            failure.design_name = args.at("design");
            failure.ok = false;
            failure.completed = false;
            failure.rc_provenance = run.result.rc_provenance;
            failure.failure_reason = "strict_captbl: " + flag + " file does not exist: '" + raw + "'";
            for (const char* role : {"telemetry-json", "ppa"}) {
              if (args.count(role)) run.writeReport(role, args.at(role), failure.toJsonString(2));
            }
            throw std::invalid_argument(failure.failure_reason);
          }
          throw std::invalid_argument(flag + " file does not exist: '" + raw + "'");
        }
      };

      // Validate stage boundaries, CTS config requirement, explicit RC/SPEF files,
      // and finite numeric options up front so CLI errors exit 2 before DB loading.
      flows::UnifiedStage pre_resume = flows::UnifiedStage::kNone;
      flows::UnifiedStage pre_stop = flows::UnifiedStage::kNone;
      if (args.count("resume-from")) {
        pre_resume = parseStrictUnifiedStage(args["resume-from"], "--resume-from");
      }
      if (args.count("stop-after")) {
        pre_stop = parseStrictUnifiedStage(args["stop-after"], "--stop-after");
      }
      if (mode == "place_opt_unified" && pre_stop == flows::UnifiedStage::kNone) {
        pre_stop = flows::UnifiedStage::kLegalize;
      } else if (mode == "ccopt_unified") {
        if (pre_resume == flows::UnifiedStage::kNone) pre_resume = flows::UnifiedStage::kCts;
        if (pre_stop == flows::UnifiedStage::kNone) pre_stop = flows::UnifiedStage::kPostCts;
      } else if (mode == "route_opt_unified") {
        if (pre_resume == flows::UnifiedStage::kNone) pre_resume = flows::UnifiedStage::kGlobalRoute;
      }
      if (pre_resume != flows::UnifiedStage::kNone && pre_stop != flows::UnifiedStage::kNone &&
          static_cast<uint8_t>(pre_resume) > static_cast<uint8_t>(pre_stop)) {
        throw std::invalid_argument(
            std::string("reversed stage interval: --resume-from '") +
            flows::unifiedStageName(pre_resume) + "' is after --stop-after '" +
            flows::unifiedStageName(pre_stop) + "'");
      }
      const bool explicit_cts_requested =
          (mode == "ccopt_unified" && pre_resume == flows::UnifiedStage::kCts) ||
          (args.count("resume-from") && pre_resume == flows::UnifiedStage::kCts) ||
          (args.count("stop-after") && pre_stop == flows::UnifiedStage::kCts);
      if (explicit_cts_requested && (!args.count("cts-config") || args["cts-config"].empty())) {
        throw std::invalid_argument(
            "CTS stage explicitly requested without --cts-config <cts.json>");
      }
      if (args.count("cts-config") && !args["cts-config"].empty()) {
        requireExistingFile(args["cts-config"], "--cts-config");
      }
      for (const char* key : {"captbl", "early-captbl", "early-res-captbl"}) {
        if (args.count(key)) requireExistingFile(args.at(key), std::string("--") + key);
      }
      if (args.count("spef")) requireExistingFile(args["spef"], "--spef");
      if (args.count("min-spef")) requireExistingFile(args["min-spef"], "--min-spef");
      std::optional<double> cli_late_temp_c, cli_early_temp_c, cli_max_utilization;
      std::optional<float> cli_max_fanout;
      if (has_post_gr_setup) {
        if (args.count("post-gr-setup-temp-c")) {
          ucfg.post_gr_setup_temp_c =
              parseStrictFiniteDouble(args.at("post-gr-setup-temp-c"), "--post-gr-setup-temp-c");
        }
        if (args.count("post-gr-setup-sdc")) {
          ucfg.post_gr_setup_sdc_file = args.at("post-gr-setup-sdc");
        }
        ucfg.post_gr_setup_lib_paths = std::move(cli_post_gr_setup_libs);
        if (ucfg.post_gr_setup_sdc_file.empty() || ucfg.post_gr_setup_lib_paths.empty()) {
          throw std::invalid_argument("additional Post-GR setup requires --post-gr-setup-sdc and "
                                      "--post-gr-setup-lib");
        }
      }
      if (args.count("late-temp-c")) {
        cli_late_temp_c = parseStrictFiniteDouble(args["late-temp-c"], "--late-temp-c");
      }
      if (args.count("early-temp-c")) {
        cli_early_temp_c = parseStrictFiniteDouble(args["early-temp-c"], "--early-temp-c");
      }
      if (args.count("hold-margin")) {
        (void)parseStrictFiniteDouble(args["hold-margin"], "--hold-margin");
      }
      if (args.count("max-fanout")) {
        const double mf = parseStrictFiniteDouble(args["max-fanout"], "--max-fanout");
        if (mf < 0.0 || mf > std::numeric_limits<float>::max()) {
          throw std::invalid_argument("--max-fanout must be a finite nonnegative float");
        }
        cli_max_fanout = static_cast<float>(mf);
      }
      if (args.count("max-utilization")) {
        cli_max_utilization = parseStrictFiniteDouble(args["max-utilization"], "--max-utilization");
        if (*cli_max_utilization <= 0.0 || *cli_max_utilization > 1.0) {
          throw std::invalid_argument("--max-utilization expects a fraction in (0, 1]");
        }
      }
      auto applyCliOverrides = [&](flows::UnifiedFlowConfig& cfg) {
        if (cli_late_temp_c) cfg.late_temperature_c = *cli_late_temp_c;
        if (cli_early_temp_c) cfg.early_temperature_c = *cli_early_temp_c;
        if (cli_max_utilization) cfg.max_utilization = *cli_max_utilization;
        if (cli_max_fanout) cfg.max_fanout = *cli_max_fanout;
      };
      applyCliOverrides(ucfg);
      if (args.count("pre-cts-uskew-max-pull-ps")) {
        (void)parseStrictFiniteDouble(args["pre-cts-uskew-max-pull-ps"],
                                      "--pre-cts-uskew-max-pull-ps");
      }
      if (args.count("pre-cts-uskew-max-push-ps")) {
        (void)parseStrictFiniteDouble(args["pre-cts-uskew-max-push-ps"],
                                      "--pre-cts-uskew-max-push-ps");
      }

      opt::Phase2Options phase2;
      if (args.count("phase2-engine")) {
        phase2.engine = opt::parsePhase2Engine(args.at("phase2-engine"));
        if (args.count("phase2-shadow")) {
          const auto& v = args.at("phase2-shadow");
          if (v != "0" && v != "1") throw std::invalid_argument("--phase2-shadow expects 0 or 1");
          phase2.shadow = v == "1";
        }
        if (args.count("phase2-max-cones")) {
          const auto& n = args.at("phase2-max-cones");
          if (n.empty() || n.find_first_not_of("0123456789") != std::string::npos ||
              std::stoull(n) > UINT32_MAX)
            throw std::invalid_argument("--phase2-max-cones must be a nonnegative integer");
          phase2.max_cones = static_cast<uint32_t>(std::stoull(n));
        }
      }
      for (const auto& lib : cli_min_libs) {
        std::error_code ec;
        if (!fs::is_regular_file(lib, ec)) {
          throw std::runtime_error("cannot load min-corner Liberty: " + lib);
        }
      }
      run.event("load_design", "stage_start");
      flows::emitOpenStaNoticeOnce();
      const fs::path db_config_path = args["db-config"];
      std::ifstream db_stream(db_config_path);
      if (!db_stream) throw std::runtime_error("cannot read " + db_config_path.string());
      auto db_config = Params::Json::parse(db_stream);
      std::vector<fs::path> lefs;
      for (const auto& lef : db_config["INPUT"]["lef_paths"]) lefs.emplace_back(lef.get<std::string>());
      run.database_started = true;
      if (!ecc_placeopt_native::initConfig({db_config_path, "", ""})
          || !ecc_placeopt_native::initTechLef(db_config["INPUT"]["tech_lef_path"].get<std::string>())
          || !ecc_placeopt_native::initLef(lefs) || !ecc_placeopt_native::readDef(args["def"])) {
        throw std::runtime_error("failed to load the design for unified flow");
      }
      ecc_placeopt::io::pruneEmptyPowerGroundStubNets();
      checkCancellation();
      run.event("load_design", "stage_end");

      ecc_placeopt_native::PlaceTimingInputs tin;
      if (!cli_libs.empty()) {
        for (const auto& lp : cli_libs) tin.lib_paths.emplace_back(lp);
      } else if (db_config.contains("INPUT")) {
        const auto& inp = db_config["INPUT"];
        if (inp.contains("lib_paths") && inp["lib_paths"].is_array()) {
          for (const auto& lp : inp["lib_paths"]) tin.lib_paths.emplace_back(lp.get<std::string>());
        } else if (inp.contains("lib_path") && inp["lib_path"].is_array()) {
          for (const auto& lp : inp["lib_path"]) tin.lib_paths.emplace_back(lp.get<std::string>());
        } else if (inp.contains("lib_path") && inp["lib_path"].is_string()) {
          tin.lib_paths.emplace_back(inp["lib_path"].get<std::string>());
        }
      }
      if (args.count("sdc")) {
        tin.sdc_path = args["sdc"];
      } else if (db_config.contains("INPUT") && db_config["INPUT"].contains("sdc_path")) {
        tin.sdc_path = db_config["INPUT"]["sdc_path"].get<std::string>();
      }
      // Note: in unified mode, --spef (.spef or .spef.gz) is parsed natively by
      // ParasiticEstimator::loadSpefFile() via zlib GzLineReader instead of iSTA's plain-text reader.
      tin.timing_mode = "complete";

      ucfg.design_name = args["design"];
      ucfg.stop_after = pre_stop;
      ucfg.resume_from = pre_resume;
      ucfg.require_cts_config = explicit_cts_requested;
      if (args.count("checkpoint-dir")) ucfg.checkpoint_dir = args["checkpoint-dir"];
      if (args.count("telemetry-json")) ucfg.telemetry_json_path = args["telemetry-json"];
      if (args.count("cts-config")) ucfg.cts_config_file = args["cts-config"];
      if (args.count("cts-work-dir")) ucfg.cts_work_dir = args["cts-work-dir"];
      if (args.count("spef")) ucfg.spef_file = args["spef"];
      if (args.count("rt-config")) {
        ucfg.rt_config_file = args["rt-config"];
        ucfg.enable_detailed_route = true;
      }
      if (args.count("rt-threads")) ucfg.rt_overrides["-thread_number"] = args["rt-threads"];
      if (args.count("rt-temp-dir")) ucfg.rt_overrides["-temp_directory_path"] = args["rt-temp-dir"];
      if (args.count("gr-router")) {
        const auto& value = args.at("gr-router");
        if (value == "exact_egr" || value == "fast_egr") {
          ucfg.use_exact_egr = true;
        } else if (value == "irt") {
          ucfg.use_exact_egr = false;
        } else {
          throw std::invalid_argument("--gr-router expects exact_egr, fast_egr, or irt");
        }
      }
      if (args.count("early-exact-egr")) {
        ucfg.enable_early_exact_egr = (args["early-exact-egr"] != "0" &&
                                       args["early-exact-egr"] != "false");
      }
      if (args.count("deferred-midplace-opt")) {
        ucfg.deferred_midplace_opt = (args["deferred-midplace-opt"] != "0" &&
                                      args["deferred-midplace-opt"] != "false");
      }
      if (args.count("dr-mode")) {
        const auto& value = args.at("dr-mode");
        if (value == "resident") {
          ucfg.dr_mode = flows::DetailedRouteMode::kResident;
        } else if (value == "verified-native-gr" || value == "verified_native_gr") {
          ucfg.dr_mode = flows::DetailedRouteMode::kVerifiedNativeGr;
        } else if (value != "fresh") {
          throw std::invalid_argument("--dr-mode expects fresh, resident, or verified-native-gr");
        }
      }
      if (args.count("enable-detailed-route")) {
        ucfg.enable_detailed_route = (args["enable-detailed-route"] != "0" &&
                                      args["enable-detailed-route"] != "false");
      }
      if (args.count("fail-on-dr-drc")) {
        ucfg.fail_on_dr_drc = (args["fail-on-dr-drc"] != "0" &&
                               args["fail-on-dr-drc"] != "false");
      }
      if (args.count("enable-preplace-drv")) {
        ucfg.enable_preplace_drv = (args["enable-preplace-drv"] != "0" &&
                                    args["enable-preplace-drv"] != "false");
      }
      if (args.count("enable-preplace-lowstack-resyn")) {
        ucfg.enable_preplace_lowstack_resyn =
            (args["enable-preplace-lowstack-resyn"] != "0" &&
             args["enable-preplace-lowstack-resyn"] != "false");
      }
      if (args.count("preplace-lowstack-scope")) {
        ucfg.preplace_lowstack_scope = args["preplace-lowstack-scope"];
      }
      if (args.count("preplace-lowstack-min-delay")) {
        ucfg.preplace_lowstack_min_delay =
            (args["preplace-lowstack-min-delay"] != "0" &&
             args["preplace-lowstack-min-delay"] != "false");
      }
      if (args.count("enable-midplace-lowstack-resyn")) {
        ucfg.enable_midplace_lowstack_resyn =
            (args["enable-midplace-lowstack-resyn"] != "0" &&
             args["enable-midplace-lowstack-resyn"] != "false");
      }
      if (args.count("midplace-lowstack-scope")) {
        ucfg.midplace_lowstack_scope = args["midplace-lowstack-scope"];
      }
      if (args.count("midplace-lowstack-min-delay")) {
        ucfg.midplace_lowstack_min_delay =
            (args["midplace-lowstack-min-delay"] != "0" &&
             args["midplace-lowstack-min-delay"] != "false");
      }
      if (args.count("enable-two-tier-hfn")) {
        ucfg.enable_two_tier_hfn =
            (args["enable-two-tier-hfn"] != "0" && args["enable-two-tier-hfn"] != "false");
      }
      auto parseBoolArg = [&](const char* key) -> bool {
        const auto& v = args[key];
        return v != "0" && v != "false" && v != "FALSE" && v != "off" && v != "OFF";
      };
      if (args.count("strict-captbl")) ucfg.strict_captbl = parseBoolArg("strict-captbl");
      if (args.count("enable-midplace-resyn")) {
        const bool en = parseBoolArg("enable-midplace-resyn");
        ucfg.enable_midplace_abc_resyn = en;
        ucfg.enable_midplace_hfn = en;
        ucfg.enable_midplace_gobi = en;
      }
      if (args.count("enable-midplace-abc-resyn")) {
        ucfg.enable_midplace_abc_resyn = parseBoolArg("enable-midplace-abc-resyn");
      }
      if (args.count("enable-midplace-hfn")) {
        ucfg.enable_midplace_hfn = parseBoolArg("enable-midplace-hfn");
      }
      if (args.count("enable-midplace-gobi")) {
        ucfg.enable_midplace_gobi = parseBoolArg("enable-midplace-gobi");
      }
      if (args.count("enable-coarse-fine-split")) {
        ucfg.enable_coarse_fine_split = parseBoolArg("enable-coarse-fine-split");
      }
      if (args.count("enable-midplace-resyn-v2")) {
        ucfg.enable_midplace_resyn_v2 = parseBoolArg("enable-midplace-resyn-v2");
      }
      if (args.count("enable-midplace-resyn-v2-shadow")) {
        ucfg.enable_midplace_resyn_v2_shadow = parseBoolArg("enable-midplace-resyn-v2-shadow");
      }
      if (args.count("enable-midplace-resyn-v2-compact")) {
        ucfg.enable_midplace_resyn_v2_compact = parseBoolArg("enable-midplace-resyn-v2-compact");
      }
      if (args.count("enable-midplace-resyn-v2-dual-lib")) {
        ucfg.enable_midplace_resyn_v2_dual_lib = parseBoolArg("enable-midplace-resyn-v2-dual-lib");
      }
      if (args.count("enable-midplace-resyn-v2-wire-load")) {
        ucfg.enable_midplace_resyn_v2_wire_load = parseBoolArg("enable-midplace-resyn-v2-wire-load");
      }
      if (args.count("enable-midplace-resyn-v2-b2b")) {
        ucfg.enable_midplace_resyn_v2_b2b = parseBoolArg("enable-midplace-resyn-v2-b2b");
      }
      if (args.count("enable-post-place-resyn")) {
        const bool en = parseBoolArg("enable-post-place-resyn");
        ucfg.enable_post_place_resyn = en;
        ucfg.enable_post_place_resyn_a1 = en;
        ucfg.enable_post_place_resyn_a2 = en;
      }
      if (args.count("enable-post-place-resyn-a1")) {
        ucfg.enable_post_place_resyn_a1 = parseBoolArg("enable-post-place-resyn-a1");
        if (ucfg.enable_post_place_resyn_a1) ucfg.enable_post_place_resyn = true;
      }
      if (args.count("enable-post-place-resyn-a2")) {
        ucfg.enable_post_place_resyn_a2 = parseBoolArg("enable-post-place-resyn-a2");
        if (ucfg.enable_post_place_resyn_a2) ucfg.enable_post_place_resyn = true;
      }
      if (args.count("enable-post-cts-opt")) {
        ucfg.explicit_post_cts_opt = true;
        ucfg.enable_post_cts_opt = parseBoolArg("enable-post-cts-opt");
      }
      if (args.count("post-cts-coneopt-only")) {
        const auto& value = args.at("post-cts-coneopt-only");
        if (value != "0" && value != "1")
          throw std::invalid_argument("--post-cts-coneopt-only expects 0 or 1");
        ucfg.post_cts_coneopt_only = value == "1";
      }
      auto parseConeOptSwitch = [&](const char* key) {
        if (!args.count(key)) return false;
        const auto& value = args.at(key);
        if (value != "0" && value != "1")
          throw std::invalid_argument(std::string("--") + key + " expects 0 or 1");
        return value == "1";
      };
      ucfg.post_cts_coneopt_load_isolation = parseConeOptSwitch("post-cts-coneopt-load-isolation");
      ucfg.post_cts_coneopt_inverter_pair = parseConeOptSwitch("post-cts-coneopt-inverter-pair");
      if (args.count("post-cts-coneopt-max-area-growth")) {
        const auto& value = args.at("post-cts-coneopt-max-area-growth");
        size_t parsed = 0;
        ucfg.post_cts_coneopt_max_area_growth = std::stod(value, &parsed);
        if (parsed != value.size() || !(ucfg.post_cts_coneopt_max_area_growth > 0.0 &&
                                       ucfg.post_cts_coneopt_max_area_growth <= 1.0))
          throw std::invalid_argument("--post-cts-coneopt-max-area-growth must be in (0,1]");
      }
      if (args.count("coneopt-slack-loss-cones")) {
        const auto& value = args.at("coneopt-slack-loss-cones");
        if (value != "0" && value != "1")
          throw std::invalid_argument("--coneopt-slack-loss-cones expects 0 or 1");
        ucfg.coneopt_slack_loss_cones = value == "1";
      }
      ucfg.coneopt_per_group_band = parseConeOptSwitch("coneopt-per-group-band");
      ucfg.coneopt_flow_ranking = parseConeOptSwitch("coneopt-flow-ranking");
      ucfg.coneopt_independent_topology_waves = parseConeOptSwitch("coneopt-independent-topology-waves");
      if (args.count("enable-useful-skew"))
        ucfg.enable_useful_skew = parseConeOptSwitch("enable-useful-skew");
      if (args.count("enable-pre-cts-useful-skew"))
        ucfg.enable_pre_cts_useful_skew = parseConeOptSwitch("enable-pre-cts-useful-skew");
      if (args.count("pre-cts-uskew-max-pull-ps"))
        ucfg.pre_cts_uskew_max_pull_ps =
            std::max(0.0, parseStrictFiniteDouble(args["pre-cts-uskew-max-pull-ps"],
                                                  "--pre-cts-uskew-max-pull-ps"));
      if (args.count("pre-cts-uskew-max-push-ps"))
        ucfg.pre_cts_uskew_max_push_ps =
            std::max(0.0, parseStrictFiniteDouble(args["pre-cts-uskew-max-push-ps"],
                                                  "--pre-cts-uskew-max-push-ps"));
      if (args.count("enable-hold-repair"))
        ucfg.enable_hold_repair = parseConeOptSwitch("enable-hold-repair");
      if (args.count("prehold-coneopt-unlock-hold")) {
        ucfg.prehold_coneopt_unlock_hold = parseBoolArg("prehold-coneopt-unlock-hold");
      }
      if (args.count("post-gr-drv-reserve-share")) {
        const auto& value = args.at("post-gr-drv-reserve-share");
        size_t parsed = 0;
        const double share = std::stod(value, &parsed);
        if (parsed != value.size() || !(share >= 0.0 && share <= 1.0))
          throw std::invalid_argument("--post-gr-drv-reserve-share expects a fraction in [0,1]");
        ucfg.post_gr_drv_reserve_share = share;
      }
      if (args.count("gr-setup-use-lef-rc")) {
        ucfg.gr_setup_use_lef_rc = parseBoolArg("gr-setup-use-lef-rc");
      }
      if (args.count("captbl")) {
        ucfg.captbl_file = args["captbl"];
      }
      if (args.count("early-captbl")) {
        ucfg.early_captbl_file = args["early-captbl"];
        ucfg.early_captbl_resistance_only = false;
      }
      if (args.count("early-res-captbl")) {
        ucfg.early_captbl_file = args["early-res-captbl"];
        ucfg.early_captbl_resistance_only = true;
      }
      if (args.count("hold-margin")) {
        ucfg.hold_margin_s =
            static_cast<float>(parseStrictFiniteDouble(args["hold-margin"], "--hold-margin") * 1e-9);
      }
      auto parseMarginFraction = [&](const std::string& raw, const char* flag) -> float {
        const double v = parseStrictFiniteDouble(raw, flag);
        if (v < 0.0) {
          throw std::invalid_argument(std::string(flag) + " must be >= 0");
        }
        const double frac = (v > 1.0 && v < 100.0) ? (v / 100.0) : v;
        if (frac < 0.0 || frac >= 0.50) {
          throw std::invalid_argument(std::string(flag) +
                                      " must be a fraction in [0, 0.5) or percent in [0, 50)");
        }
        return static_cast<float>(frac);
      };
      if (args.count("slew-margin")) {
        ucfg.slew_margin = parseMarginFraction(args["slew-margin"], "--slew-margin");
      }
      if (args.count("cap-margin")) {
        ucfg.cap_margin = parseMarginFraction(args["cap-margin"], "--cap-margin");
      }
      ucfg.min_corner_lib_paths = cli_min_libs;
      ucfg.dont_use_patterns = cli_dont_use;
      if (args.count("sta-backend")) {
        const auto& sb = args["sta-backend"];
        if (sb == "opensta" || sb == "OpenSTA") {
          if (!ieco::TimingView::isOpenStaAvailable()) {
            throw std::runtime_error(
                "ecc-placeopt: --sta-backend opensta requested, but iECO was built with "
                "IECO_ENABLE_OPENSTA=OFF");
          }
          ucfg.timing_backend = ieco::TimingBackendKind::kOpenSta;
        } else if (sb == "ista_inc" || sb == "ista") {
          ucfg.timing_backend = ieco::TimingBackendKind::kIstaInc;
        } else {
          throw std::invalid_argument("unknown --sta-backend '" + sb +
                                      "' (expected ista_inc or opensta)");
        }
      }
      if (!cli_link_libs.empty() && ucfg.timing_backend != ieco::TimingBackendKind::kOpenSta) {
        throw std::invalid_argument("--link-lib requires --sta-backend opensta");
      }
      if (args.count("post-gr-vt-sweep")) {
        ucfg.post_gr_vt_sweep = parseConeOptSwitch("post-gr-vt-sweep");
      }
      ucfg.post_gr_early_tree = parseConeOptSwitch("post-gr-early-tree");
      if (args.count("post-gr-branch-split")) {
        ucfg.post_gr_branch_split = parseConeOptSwitch("post-gr-branch-split");
      }
      if (args.count("post-gr-logic-isolation")) {
        ucfg.post_gr_logic_isolation = parseConeOptSwitch("post-gr-logic-isolation");
      }
      ucfg.post_gr_tns_polish = parseConeOptSwitch("post-gr-tns-polish");
      if (has_post_gr_setup) {
        ucfg.post_gr_setup_only = parseConeOptSwitch("post-gr-setup-only");
        ucfg.post_gr_setup_use_hold_rc = parseConeOptSwitch("post-gr-setup-use-hold-rc");
        ucfg.post_gr_setup_worst_tns = parseConeOptSwitch("post-gr-setup-worst-tns");
        ucfg.post_gr_setup_repair_test_hold = parseConeOptSwitch("post-gr-setup-repair-test-hold");
        if (ucfg.post_gr_setup_repair_test_hold && !args.count("test-sdc")) {
          throw std::invalid_argument("--post-gr-setup-repair-test-hold requires test-mode SDCs");
        }
        if (args.count("post-gr-setup-passes")) {
          const auto& raw = args.at("post-gr-setup-passes");
          const auto* end = raw.data() + raw.size();
          const auto parsed = std::from_chars(raw.data(), end, ucfg.post_gr_setup_passes);
          if (parsed.ec != std::errc{} || parsed.ptr != end || !ucfg.post_gr_setup_passes) {
            throw std::invalid_argument("--post-gr-setup-passes expects a positive 32-bit integer");
          }
        }
        if (ucfg.timing_backend != ieco::TimingBackendKind::kOpenSta) {
          throw std::invalid_argument("additional Post-GR setup requires --sta-backend opensta");
        }
        if (ucfg.post_gr_setup_only) {
          if (ucfg.resume_from == flows::UnifiedStage::kNone) {
            ucfg.resume_from = flows::UnifiedStage::kGlobalRoute;
          }
          if (ucfg.stop_after == flows::UnifiedStage::kNone) {
            ucfg.stop_after = flows::UnifiedStage::kPostGr;
          }
        }
      }
      if (args.count("post-gr-vg-policy")) {
        const auto& policy = args.at("post-gr-vg-policy");
        if (policy == "joint") {
          ucfg.post_gr_vg_policy = opt::VgProbePolicy::kJoint;
        } else if (policy == "per-net") {
          ucfg.post_gr_vg_policy = opt::VgProbePolicy::kPerNet;
        } else if (policy == "prefilter") {
          ucfg.post_gr_vg_policy = opt::VgProbePolicy::kPrefilter;
        } else if (policy != "legacy") {
          throw std::invalid_argument("--post-gr-vg-policy expects legacy, prefilter, per-net or joint");
        }
      }
      if (args.count("post-gr-setup-search")) {
        ucfg.post_gr_setup_search = opt::parseSetupSearch(args.at("post-gr-setup-search"));
        if (ucfg.post_gr_setup_search.needsJointVg() &&
            ucfg.post_gr_vg_policy != opt::VgProbePolicy::kJoint) {
          throw std::invalid_argument("VG search extensions require --post-gr-vg-policy joint");
        }
      }
      if (args.count("post-gr-vg-probes")) {
        const auto& raw = args.at("post-gr-vg-probes");
        const auto* end = raw.data() + raw.size();
        const auto parsed = std::from_chars(raw.data(), end, ucfg.post_gr_vg_probes);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
          throw std::invalid_argument("--post-gr-vg-probes expects a nonnegative 32-bit integer");
        }
      }
      if (args.count("post-gr-data-only")) {
        ucfg.post_gr_data_only = parseConeOptSwitch("post-gr-data-only");
      }
      if (args.count("test-sdc") || args.count("test-min-sdc")) {
        if (args["test-sdc"].empty() || args["test-min-sdc"].empty() ||
            ucfg.timing_backend != ieco::TimingBackendKind::kOpenSta ||
            cli_min_libs.empty() || !ucfg.enable_hold_repair) {
          throw std::invalid_argument("--test-sdc and --test-min-sdc require dual-corner "
                                      "OpenSTA and enabled hold repair");
        }
        ucfg.test_sdc_file = args["test-sdc"];
        ucfg.test_min_sdc_file = args["test-min-sdc"];
      }
      if (args.count("min-sdc")) {
        if (ucfg.timing_backend != ieco::TimingBackendKind::kOpenSta || cli_min_libs.empty() ||
            args["min-sdc"].empty()) {
          throw std::invalid_argument("--min-sdc needs --sta-backend opensta and --min-lib");
        }
        ucfg.opensta_config.min_sdc_path = args["min-sdc"];
      }
      if (args.count("min-spef")) {
        if (ucfg.timing_backend != ieco::TimingBackendKind::kOpenSta || cli_min_libs.empty() ||
            ucfg.spef_file.empty() || args["min-spef"].empty()) {
          throw std::invalid_argument("--min-spef needs --sta-backend opensta, --min-lib and --spef");
        }
        ucfg.min_spef_file = args["min-spef"];
      }
      if (ucfg.timing_backend == ieco::TimingBackendKind::kOpenSta) {
        ucfg.opensta_config.max_lib_paths.clear();
        for (const auto& p : tin.lib_paths) {
          ucfg.opensta_config.max_lib_paths.push_back(p.string());
        }
        ucfg.opensta_config.min_lib_paths = cli_min_libs;
        ucfg.opensta_config.link_lib_paths = cli_link_libs;
        if (args.count("sta-delay-calc")) {
          ucfg.opensta_config.delay_calc = args.at("sta-delay-calc");
        }
        std::clog << "[iECO-OpenSTA] delay_calc=" << ucfg.opensta_config.delay_calc << '\n';
        ucfg.opensta_config.sdc_path = tin.sdc_path.string();
        ucfg.opensta_config.top_module_name = args["design"];
        if (args.count("sta-threads")) {
          ucfg.opensta_config.thread_count = std::stoi(args["sta-threads"]);
        }
      }

      if (phase2.engine != opt::Phase2Engine::kLegacy) {
        if (ucfg.timing_backend != ieco::TimingBackendKind::kOpenSta ||
            !ucfg.enable_coarse_fine_split || ucfg.resume_from != flows::UnifiedStage::kNone ||
            args.count("phymap-shadow") || args.count("spef") ||
            !(ucfg.max_utilization > 0 && ucfg.max_utilization <= 1.0))
          throw std::invalid_argument("Phase 2 needs a fresh split placement with --sta-backend opensta, "
                                      "placement RC and utilization in (0,1], without --phymap-shadow");
        if (ucfg.enable_preplace_lowstack_resyn || ucfg.midplace_lowstack_min_delay ||
            ucfg.enable_midplace_resyn_v2 || ucfg.enable_midplace_resyn_v2_shadow ||
            (args.count("enable-midplace-abc-resyn") && ucfg.enable_midplace_abc_resyn) ||
            (args.count("enable-midplace-lowstack-resyn") && !ucfg.enable_midplace_lowstack_resyn))
          throw std::invalid_argument("conflicting resynthesis flags for --phase2-engine");
        ucfg.enable_midplace_lowstack_resyn = true;
        ucfg.trace_phase2 = true;
        ucfg.enable_midplace_abc_resyn = false;
      }

      run.result.sta_backend = ucfg.timing_backend == ieco::TimingBackendKind::kOpenSta ? "opensta" : "ista_inc";
      auto attachUnifiedTiming = [&](ieco::EcoSession& sess, bool resume_propagated = false) -> bool {
        const bool propagate_clocks = ucfg.clock_policy == flows::ClockPolicy::kPropagated ||
            (ucfg.clock_policy == flows::ClockPolicy::kAuto && resume_propagated);
        if (ucfg.timing_backend == ieco::TimingBackendKind::kOpenSta) {
          ieco::OpenStaAttachConfig ocfg = ucfg.opensta_config;
          ocfg.propagate_all_clocks = propagate_clocks;
          if (!sess.timing().attachFromOpenSta(ocfg)) return false;
          run.result.min_corner_active = sess.timing().hasDualCorner();
          return true;
        }
        ecc_placeopt_native::preparePlaceTiming(tin);
        if (!sess.timing().attachFromCurrentIsta()) return false;
        sess.timing().setPropagatedClock(propagate_clocks);
        return true;
      };
      auto teardownUnifiedTiming = [&]() {
        if (ucfg.timing_backend != ieco::TimingBackendKind::kOpenSta) {
          ecc_placeopt_native::destroyPlaceTiming();
        }
      };
      if (mode == "place_opt_unified" && ucfg.stop_after == flows::UnifiedStage::kNone) {
        ucfg.stop_after = flows::UnifiedStage::kLegalize;
      } else if (mode == "ccopt_unified") {
        if (ucfg.resume_from == flows::UnifiedStage::kNone) ucfg.resume_from = flows::UnifiedStage::kCts;
        if (ucfg.stop_after == flows::UnifiedStage::kNone) ucfg.stop_after = flows::UnifiedStage::kPostCts;
        if (!args.count("enable-post-cts-opt")) ucfg.enable_post_cts_opt = true;
      } else if (mode == "route_opt_unified") {
        if (ucfg.resume_from == flows::UnifiedStage::kNone) ucfg.resume_from = flows::UnifiedStage::kGlobalRoute;
      }
#if ECC_PLACEOPT_HAS_CUDA
      ucfg.release_gpu_cache_fn = []() {
        if (torch::cuda::is_available()) {
          c10::cuda::CUDACachingAllocator::emptyCache();
        }
      };
#endif

      if (ucfg.post_cts_coneopt_load_isolation || ucfg.post_cts_coneopt_inverter_pair) {
        if (!ucfg.post_cts_coneopt_only || ucfg.post_cts_coneopt_max_area_growth <= 0.0 ||
            !(ucfg.max_utilization > 0.0 && ucfg.max_utilization <= 1.0)) {
          throw std::invalid_argument("Post-CTS ConeOpt operator overrides require ConeOpt-only, "
                                      "an area budget and a utilization cap in (0,1]");
        }
      }
      if (ucfg.post_cts_coneopt_only &&
          (ucfg.resume_from != flows::UnifiedStage::kPostCts ||
           ucfg.stop_after != flows::UnifiedStage::kPostCts)) {
        throw std::invalid_argument(
            "--post-cts-coneopt-only requires --resume-from post_cts --stop-after post_cts");
      }

      auto resolveLayerIdx = [](const std::string& val, const ieco::DesignView& dv) -> int32_t {
        if (val.empty()) return -1;
        const auto& rlayers = dv.routingLayers();
        for (size_t i = 0; i < rlayers.size(); ++i) {
          if (rlayers[i].name == val) return rlayers[i].layer_index;
        }
        try {
          size_t end = 0;
          const auto idx = std::stoi(val, &end);
          if (end == val.size() && idx >= 0 && static_cast<size_t>(idx) < rlayers.size()) return idx;
          return -1;
        } catch (...) {
          return -1;
        }
      };

      // The split midplace session runs before the post-placement session.
      // Resolve explicit CLI overrides after each session's sizer RC JSON load so
      // CLI flags always take precedence over JSON defaults.
      std::optional<int32_t> cli_min_layer, cli_max_layer;
      std::string cli_bottom_name, cli_top_name;
      bool session_config_resolved = false;
      auto resolveSessionConfig = [&](const ieco::DesignView& dv, flows::UnifiedFlowConfig& cfg) {
        if (args.count("sizer-config") &&
            !flows::loadSizerRcConfigJson(args["sizer-config"], dv, cfg)) {
          throw std::runtime_error("cannot read sizer configuration: " + args["sizer-config"]);
        }
        auto apply = [&](const char* key, int32_t& layer, std::optional<int32_t>& index,
                         std::string& name) {
          if (!args.count(key)) return;
          const auto idx = resolveLayerIdx(args[key], dv);
          if (idx < 0 || static_cast<size_t>(idx) >= dv.routingLayers().size()) {
            throw std::invalid_argument(std::string("invalid --") + key + " " + args[key]);
          }
          layer = idx;
          index = idx;
          name = dv.routingLayers()[static_cast<size_t>(idx)].name;
        };
        apply("min-route-layer", cfg.min_route_layer, cli_min_layer, cli_bottom_name);
        apply("max-route-layer", cfg.max_route_layer, cli_max_layer, cli_top_name);
        if (cli_min_layer) cfg.rt_overrides.try_emplace("-bottom_routing_layer", cli_bottom_name);
        if (cli_max_layer) cfg.rt_overrides.try_emplace("-top_routing_layer", cli_top_name);
        if (cfg.max_route_layer >= 0 && cfg.max_route_layer < cfg.min_route_layer) {
          throw std::invalid_argument("max-route-layer is below min-route-layer");
        }
        const auto& rlayers = dv.routingLayers();
        auto layerNameForIdx = [&](int32_t idx) -> std::string {
          for (const auto& rl : rlayers) {
            if (rl.layer_index == idx) return rl.name;
          }
          if (idx >= 0 && static_cast<size_t>(idx) < rlayers.size()) {
            return rlayers[static_cast<size_t>(idx)].name;
          }
          return {};
        };
        if (args.count("min-route-layer") || cfg.min_route_layer > 0) {
          const std::string lname = layerNameForIdx(cfg.min_route_layer);
          if (!lname.empty()) cfg.rt_overrides["-bottom_routing_layer"] = lname;
        }
        if (args.count("max-route-layer") || cfg.max_route_layer >= 0) {
          const std::string lname = layerNameForIdx(cfg.max_route_layer);
          if (!lname.empty()) cfg.rt_overrides["-top_routing_layer"] = lname;
        }
        applyCliOverrides(cfg);
        session_config_resolved = true;
      };

      auto runPhyMapShadow = [&] {
        const auto& limit = args.at("phymap-shadow");
        if (limit.empty() || limit.find_first_not_of("0123456789") != std::string::npos ||
            std::stoull(limit) == 0 || std::stoull(limit) > UINT32_MAX ||
            ucfg.timing_backend != ieco::TimingBackendKind::kOpenSta || args.count("spef")) {
          throw std::invalid_argument("phymap-shadow requires a positive count, placed DEF and OpenSTA");
        }
        run.event("phymap-shadow", "stage_start");
        ieco::EcoSession shadow;
        if (!shadow.design().attachFromCurrentIdm() || !attachUnifiedTiming(shadow)) {
          throw std::runtime_error("cannot attach PhyMap shadow session");
        }
        auto& dv = shadow.design();
        auto& tv = shadow.timing();
        resolveSessionConfig(dv, ucfg);
        flows::applyDontUsePatterns(dv, ucfg.dont_use_patterns);
        if (ucfg.max_fanout > 0) tv.setDesignMaxFanout(ucfg.max_fanout);
        analysis::ParasiticEstimator pe(dv, tv, nullptr, flows::buildParasiticEstimatorOptions(ucfg));
        pe.estimateAllPlacementRc();
        run.result.rc_provenance = pe.rcProvenance().summary();
        tv.updateIncremental();
        tv.rebuildAllDrvSets();
        const auto hash = dv.computeStructureHash();
        const auto name_counter = dv.uniqueNameCounter();
        const auto endpoints = tv.measuredEndpointPins();
        const auto before = tv.globalMetrics();
        phymap::PhyMapResynOptions options;
        options.max_cones = static_cast<uint32_t>(std::stoull(limit));
        options.cone_opts.parasitics = &pe;
        options.cone_opts.shadow = true;
        options.cone_opts.verbose = true;
        options.cone_opts.max_utilization = ucfg.max_utilization;
        checkCancellation();
        run.result.solver_started = true;
        const auto summary = phymap::runPhyMapResyn(shadow, options);
        const auto restored = tv.measuredEndpointPins();
        const auto after = tv.globalMetrics();
        const bool unchanged = hash == dv.computeStructureHash() && name_counter == dv.uniqueNameCounter() &&
            summary.utilization_before == summary.utilization_after &&
            endpoints.setup == restored.setup && endpoints.hold == restored.hold &&
            std::abs(after.setup_wns - before.setup_wns) < 1e-12f &&
            std::abs(after.setup_tns - before.setup_tns) < 1e-12f &&
            std::abs(after.hold_wns - before.hold_wns) < 1e-12f &&
            std::abs(after.hold_tns - before.hold_tns) < 1e-12f &&
            before.slew_violations == after.slew_violations &&
            before.cap_violations == after.cap_violations &&
            before.fanout_violations == after.fanout_violations;
        Params::Json result = {{"mode", "phymap-shadow"}, {"design", ucfg.design_name},
          {"rc_provenance", run.result.rc_provenance},
          {"ok", summary.ok}, {"error", summary.error}, {"unchanged", unchanged},
          {"cones_tried", summary.cones_tried}, {"cones_accepted", summary.cones_accepted},
          {"cec_passed", summary.cones_cec_passed}, {"passed_guards", summary.cones_passed_guards},
          {"max_utilization", options.cone_opts.max_utilization},
          {"utilization_before", summary.utilization_before},
          {"utilization_after", summary.utilization_after},
          {"committed_area_delta_um2", summary.total_area_delta_um2},
          {"rejections", summary.rejection_counts}, {"elapsed_ms", summary.elapsed_ms},
          {"sta_wns_before_ps", summary.sta_wns_before_ps},
          {"sta_wns_after_ps", summary.sta_wns_after_ps}};
        std::clog << "[PHYMAP-SHADOW] " << result.dump() << std::endl;
        if (args.count("telemetry-json")) {
          run.writeReport("telemetry-json", args["telemetry-json"], result.dump(2));
        }
        checkCancellation();
        if (!summary.ok || !unchanged || !summary.cones_tried) {
          throw std::runtime_error("PhyMap shadow failed: " + summary.error);
        }
        if (args.count("clock-tree-out-dir") || args.count("geometry-snapshot-dir")) {
          shadow.flushAllAndDetach();
          exportSnapshots(run, args);
        }
        run.event("phymap-shadow", "stage_end");
      };

      // Single-process GP + Midplace Resyn + Fine GP/DP when --config <dreamplace.json>
      // is provided and we start before kLegalize (zero DEF/Verilog file handoffs!).
      const bool run_full_placement =
          args.count("config") &&
          (ucfg.resume_from == flows::UnifiedStage::kNone ||
           static_cast<uint8_t>(ucfg.resume_from) <=
               static_cast<uint8_t>(flows::UnifiedStage::kCoarsePlace));

      using Stage = flows::UnifiedStage;
      const auto flow_start = std::chrono::steady_clock::now();
      auto elapsedMs = [](std::chrono::steady_clock::time_point since) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
      };
      bool executed_gp = false;
      std::vector<flows::StageTelemetry> pre_stages;
      flows::UnifiedFlowTelemetry telemetry;
      telemetry.design_name = ucfg.design_name;
      telemetry.sta_backend = run.result.sta_backend;

      // Bounded GP can finish without any timing-driven optimization or RC extraction.
      auto validateBoundedRc = [&](ieco::EcoSession& session, const flows::UnifiedFlowConfig& cfg) {
        // Midplace always constructs the unified estimator before it can stop.
        if (cfg.stop_after != Stage::kPreplace && cfg.stop_after != Stage::kCoarsePlace) return;
        analysis::ParasiticEstimator pe(session.design(), session.timing(), nullptr,
                                        flows::buildParasiticEstimatorOptions(cfg));
        telemetry.rc_provenance = pe.rcProvenance().summary();
      };

      auto runPlacement = [&]() -> Stage {
        // Phase 0: Preplace remove_buffers + optional Low-Stack Top-30% Resyn on live iDB BEFORE GP
        // (Running low-stack decomposition BEFORE Coarse GP ensures all newly split 1-2in gates
        //  are cleanly spread across the die before HFN and Fine GP ever see them!)
        if ((ucfg.enable_preplace_remove_buffers || ucfg.enable_preplace_lowstack_resyn ||
             ucfg.stop_after == Stage::kPreplace) &&
            (ucfg.resume_from == flows::UnifiedStage::kNone ||
             ucfg.resume_from == flows::UnifiedStage::kPreplace)) {
          checkCancellation();
          run.event("preplace", "stage_start");
          const auto start = std::chrono::steady_clock::now();
          ieco::EcoSession pre_sess;
          if (pre_sess.design().attachFromCurrentIdm() &&
              attachUnifiedTiming(pre_sess, false)) {
            auto pre_cfg = ucfg;
            resolveSessionConfig(pre_sess.design(), pre_cfg);
            validateBoundedRc(pre_sess, pre_cfg);
            if (!pre_cfg.dont_use_patterns.empty()) {
              flows::applyDontUsePatterns(pre_sess.design(), pre_cfg.dont_use_patterns);
            }
            if (ucfg.enable_preplace_lowstack_resyn) {
              // Run BEFORE removeRedundantBuffers so synthesis high-fanout buffer trees stay
              // intact during Top-30% endpoint ranking and ABC mapping (prevents 8-47ns
              // unbuffered-HFN cliffs from polluting cone selection!).
              opt::LowStackConeResynOptions ls_opts;
              ls_opts.scope = ucfg.preplace_lowstack_scope;
              ls_opts.respect_dont_use = ucfg.respect_dont_use;
              ls_opts.protect_arithmetic_atoms = true;
              // Phase 0 runs on the synthesis netlist before Midplace HFN; keep
              // protect_hfn_repeaters=false so normal synthesis INV/BUF (fanout>=4)
              // do not shatter deep cones into tiny fragments (1:1 Oracle parity).
              ls_opts.protect_hfn_repeaters = false;
              ls_opts.pick_min_delay = ucfg.preplace_lowstack_min_delay;
              const double pre_util = analysis::computePlaceableUtilization(pre_sess.design());
              ls_opts.max_utilization =
                  std::min<double>(pre_cfg.max_utilization - 0.06,
                                   std::max<double>(0.84, pre_util + 0.06));
              const auto ls_res = opt::runLowStackConeResyn(pre_sess, ls_opts);
              if (!ls_res.ok) {
                throw std::runtime_error("preplace lowstack resyn failed: " + ls_res.error);
              }
            }
            if (ucfg.enable_preplace_remove_buffers) {
              opt::RemoveBuffersOptions rb_opts;
              rb_opts.respect_dont_touch = ucfg.respect_dont_touch;
              opt::removeRedundantBuffers(pre_sess, nullptr, rb_opts);
            }
            flows::recoverPreplaceOverUtilization(
                pre_sess, 0.96, 0.95, pre_cfg.respect_dont_touch, pre_cfg);
            pre_sess.design().reconnectSupplies();
            if (ucfg.stop_after == Stage::kPreplace) {
              pre_sess.timing().updateIncremental();
              pre_stages.push_back(flows::captureStageTelemetry(pre_sess, "preplace", elapsedMs(start)));
            } else {
              auto& stage = pre_stages.emplace_back();
              stage.stage = "preplace";
              stage.wall_ms = elapsedMs(start);
            }
            pre_sess.flushAllAndDetach();
          } else if (ucfg.stop_after == Stage::kPreplace) {
            throw std::runtime_error("failed to attach preplace iECO session");
          }
          teardownUnifiedTiming();
          checkCancellation();
          run.event("preplace", "stage_end");
        }
        if (ucfg.stop_after == Stage::kPreplace) return Stage::kPreplace;

        // Resuming directly at coarse GP skips the preplace timing session. Resolve
        // numeric CLI layers before either FastEGR or ExactEGR sees a layer name.
        if (!session_config_resolved &&
            (args.count("sizer-config") || args.count("min-route-layer") || args.count("max-route-layer") ||
             ucfg.stop_after == Stage::kCoarsePlace)) {
          ieco::EcoSession probe;
          if (!probe.design().attachFromCurrentIdm()) {
            throw std::runtime_error("failed to attach GP design for sizer configuration");
          }
          auto gp_cfg = ucfg;
          resolveSessionConfig(probe.design(), gp_cfg);
          validateBoundedRc(probe, gp_cfg);
        }

        // Phase 1: Coarse GP on live iDB -> Midplace Resyn/HFN -> Fine GP + Legalize + DP
        CliConfigLoadRequest load_req;
        load_req.mode = "placement";
        load_req.config_path = args["config"];
        load_req.def_input = args["def"];
        load_req.design_name = args["design"];
        load_req.result_dir = args.count("result-dir") ? args["result-dir"] : "";
        if (args.count("spef")) load_req.spef_override = args["spef"];
        if (args.count("timing-rc-mode")) load_req.timing_rc_mode_override = args["timing-rc-mode"];
        if (args.count("flow-kind")) load_req.flow_kind_override = args["flow-kind"];
        load_req.set_overrides = overrides;

        const bool enforce_s4_mainline =
            !args.count("s4-dmetric-mainline") ||
            (args["s4-dmetric-mainline"] != "0" && args["s4-dmetric-mainline"] != "false");
        const bool enable_fast_egr =
            !args.count("enable-fast-egr") ||
            (args["enable-fast-egr"] != "0" && args["enable-fast-egr"] != "false");
        const bool has_inf_buf = args.count("inflation-buffering") || args.count("s5b1-buffering");
        const std::string inf_buf_val = args.count("inflation-buffering")
            ? args["inflation-buffering"]
            : (args.count("s5b1-buffering") ? args["s5b1-buffering"] : "");
        const bool enable_s5b1_buffering =
            has_inf_buf && (inf_buf_val != "0" && inf_buf_val != "false");
        const bool has_cone_opt = args.count("cone-opt") || args.count("s5b1-cone-opt");
        const std::string cone_opt_val = args.count("cone-opt")
            ? args["cone-opt"]
            : (args.count("s5b1-cone-opt") ? args["s5b1-cone-opt"] : "");
        const bool enable_s5b1_cone_opt =
            has_cone_opt
                ? (cone_opt_val != "0" && cone_opt_val != "false")
                : (enforce_s4_mainline && !enable_s5b1_buffering);
        const bool disable_gp_routability =
            args.count("disable-gp-routability") &&
            (args["disable-gp-routability"] != "0" && args["disable-gp-routability"] != "false");

        // The resolved config already contains flow defaults, so check the raw
        // input once before configuring any of the placement engines.
        const bool explicit_td_override = [&] {
          if (!enforce_s4_mainline) return false;
          for (const auto& ov : overrides) {
            if (ov.starts_with("target_density=")) return true;
          }
          std::ifstream config(load_req.config_path);
          if (!config) throw std::runtime_error("cannot read " + load_req.config_path.string());
          return Params::Json::parse(config).contains("target_density");
        }();

        auto applyS4Mainline = [&](PlaceOptConfig& pcfg, bool log_summary, bool allow_cone_opt) {
          if (enforce_s4_mainline) {
            if (!explicit_td_override && pcfg.geometry.target_density < 0.85) {
              pcfg.geometry.target_density = 0.85;
            }
            if (pcfg.geometry.ignore_net_degree < 1000000.0) {
              pcfg.geometry.ignore_net_degree = 1000000.0;
            }
            if (pcfg.geometry.cell_padding_sites > 0 && !pcfg.geometry.single_side_cell_padding_flag) {
              pcfg.geometry.single_side_cell_padding_flag = true;
            }
            // Enforce S4 Coalesced Smooth-Steiner StarTdp + D-metric legalization
            pcfg.timing.with_sta = true;
            pcfg.timing.timing_eval_flag = true;
            pcfg.timing.diff_timing_driven_placement = true;
            pcfg.timing.differentiable_timing_obj = true;
            pcfg.timing.enable_net_weighting = false;
            pcfg.timing.pin2pin_net_weighting = false;
            pcfg.timing.timing_placement_carrier = TimingCarrierMode::StarPinPair;
            {
              auto& star = pcfg.timing.star;
              star.distance = ops::StarDistance::LogSumExp;
              star.surrogate_mode = ops::StarSurrogateMode::CoalescedSteinerElmore;
              star.load_geometry = ops::StarLoadGeometry::CoalescedSteinerLse;
              star.load_sign = ops::StarLoadSign::Clamp;
              if (star.steiner_max_degree < 1000000) star.steiner_max_degree = 1000000;
              if (star.history_reference_interval <= 0.0) star.history_reference_interval = 15.0;
              star.recalibrate_on_restart = false;
              star.d_metric_legalize = true;
              if (star.d_metric_legalize_max_weight < 64.0) star.d_metric_legalize_max_weight = 64.0;
              star.refresh_mode = ops::StarRefreshMode::Dynamic;
            }
            pcfg.gp.detailed_place_timing_weight_mode = DetailedPlaceTimingWeightMode::StarTdp;
            pcfg.discrete.timing_opt_buffering_enabled = enable_s5b1_buffering;
          }
          if (enable_fast_egr && !disable_gp_routability) {
            pcfg.routability.routability_opt_flag = true;
            pcfg.l_shape.l_shape_routability_flag = true;
            pcfg.routability.fast_egr_l_shape_flag = true;
            pcfg.routability.fast_egr_area_adjust_flag = true;
            if (pcfg.routability.fast_egr_area_adjust_bbox_mode.empty()) {
              pcfg.routability.fast_egr_area_adjust_bbox_mode = "die";
            }
            pcfg.routability.fast_egr_clamp_initial_density = true;
            pcfg.routability.fast_egr_area_adjust_exact_track_clearance = true;
            const bool l_shape_pr600_align =
                args.count("l-shape-pr600-align") &&
                (args["l-shape-pr600-align"] != "0" && args["l-shape-pr600-align"] != "false");
            if (l_shape_pr600_align) {
              // PR #600 Params.py L-shape preset alignment + preserve anchor across restarts.
              pcfg.l_shape.l_shape_grad_target_ratio = 0.1;
              pcfg.l_shape.l_shape_grad_target_ratio_max = 0.1;
              pcfg.l_shape.l_shape_keep_during_inflation = true;
              pcfg.l_shape.l_shape_update_interval = 30;
              pcfg.l_shape.l_shape_preserve_weight_anchor = true;
            } else if (pcfg.l_shape.l_shape_update_interval <= 0 ||
                       pcfg.l_shape.l_shape_update_interval > 15) {
              pcfg.l_shape.l_shape_update_interval = 15;
            }
          }
          if (allow_cone_opt && enable_s5b1_cone_opt && !disable_gp_routability &&
              pcfg.routability.routability_opt_flag) {
            pcfg.discrete.s5b1_cone_opt_enabled = true;
            if (args.count("coneopt-per-group-band"))
              pcfg.discrete.s5b1_cone_opt_per_group_band = ucfg.coneopt_per_group_band;
            if (args.count("coneopt-flow-ranking"))
              pcfg.discrete.s5b1_cone_opt_flow_ranking = ucfg.coneopt_flow_ranking;
            if (args.count("coneopt-independent-topology-waves"))
              pcfg.discrete.s5b1_cone_opt_independent_topology_waves =
                  ucfg.coneopt_independent_topology_waves;
            pcfg.discrete.s5b1_cone_opt_slack_loss_cones = ucfg.coneopt_slack_loss_cones;
            if (args.count("cone-opt-windows") || args.count("s5b1-cone-opt-windows")) {
              const std::string& raw_wins = args.count("cone-opt-windows")
                  ? args["cone-opt-windows"] : args["s5b1-cone-opt-windows"];
              const int64_t wins = std::stoll(raw_wins);
              if (wins < 1) {
                throw std::invalid_argument("--cone-opt-windows must be >= 1");
              }
              pcfg.discrete.s5b1_cone_opt_max_windows = wins;
            }
            if (args.count("cone-opt-area-budget") || args.count("s5b1-cone-opt-area-budget")) {
              const std::string& raw_ab = args.count("cone-opt-area-budget")
                  ? args["cone-opt-area-budget"] : args["s5b1-cone-opt-area-budget"];
              const double ab = std::stod(raw_ab);
              if (!std::isfinite(ab) || ab < 0.0 || ab > 0.25) {
                throw std::invalid_argument("--cone-opt-area-budget must be in [0.0, 0.25]");
              }
              pcfg.discrete.s5b1_cone_opt_area_budget_fraction = ab;
            }
            pcfg.discrete.s5b1_cone_opt_use_opensta =
                (ucfg.timing_backend == ieco::TimingBackendKind::kOpenSta);
            pcfg.discrete.s5b1_cone_opt_top_module = ucfg.design_name;
            pcfg.discrete.s5b1_cone_opt_deferred_midplace = ucfg.deferred_midplace_opt;
            if (ucfg.deferred_midplace_opt) {
              pcfg.discrete.s5b1_cone_opt_full_vt_sweep = true;
              pcfg.discrete.s5b1_cone_opt_allow_tree_rebuffer = true;
              pcfg.discrete.s5b1_cone_opt_max_buffer_fraction =
                  std::max(pcfg.discrete.s5b1_cone_opt_max_buffer_fraction, 0.12);
            }
            pcfg.discrete.s5b1_cone_opt_slew_margin = ucfg.slew_margin;
            pcfg.discrete.s5b1_cone_opt_cap_margin = ucfg.cap_margin;
            if (!has_inf_buf) {
              pcfg.discrete.timing_opt_buffering_enabled = false;
            }
          } else if (!allow_cone_opt || disable_gp_routability ||
                     (has_cone_opt && !enable_s5b1_cone_opt)) {
            pcfg.discrete.s5b1_cone_opt_enabled = false;
          }
          // Always wire StarTdp 3D ExactEgr calibration & route-layer metadata for Fine GP.
          pcfg.timing.star.exact_egr_rc_calibration =
              ucfg.use_exact_egr && ucfg.enable_early_exact_egr;
          auto& discrete = pcfg.discrete;
          discrete.s5b1_cone_opt_min_lib_paths = ucfg.min_corner_lib_paths;
          discrete.s5b1_cone_opt_link_lib_paths = ucfg.opensta_config.link_lib_paths;
          discrete.s5b1_cone_opt_delay_calc = ucfg.opensta_config.delay_calc;
          discrete.s5b1_cone_opt_min_sdc_path = ucfg.opensta_config.min_sdc_path;
          discrete.s5b1_cone_opt_dont_use = ucfg.dont_use_patterns;
          discrete.s5b1_cone_opt_max_fanout = cli_max_fanout;
          discrete.s5b1_cone_opt_cli_max_utilization = cli_max_utilization;
          discrete.s5b1_cone_opt_sta_threads = std::max(1, ucfg.opensta_config.thread_count);
          discrete.s5b1_cone_opt_use_exact_egr = pcfg.timing.star.exact_egr_rc_calibration;
          if (args.count("sizer-config")) discrete.s5b1_cone_opt_sizer_config = args["sizer-config"];
          if (!ucfg.rt_config_file.empty()) discrete.s5b1_cone_opt_rt_config = ucfg.rt_config_file.string();
          if (!ucfg.captbl_file.empty()) discrete.s5b1_cone_opt_captbl_file = ucfg.captbl_file.string();
          if (!ucfg.early_captbl_file.empty()) {
            discrete.s5b1_cone_opt_early_captbl_file = ucfg.early_captbl_file.string();
            discrete.s5b1_cone_opt_early_captbl_resistance_only = ucfg.early_captbl_resistance_only;
          }
          discrete.s5b1_cone_opt_late_temperature_c = cli_late_temp_c;
          discrete.s5b1_cone_opt_early_temperature_c = cli_early_temp_c;
          discrete.s5b1_cone_opt_strict_captbl = ucfg.strict_captbl;
          discrete.s5b1_cone_opt_gr_setup_use_lef_rc = ucfg.gr_setup_use_lef_rc;
          if (cli_min_layer) {
            pcfg.routability.fast_egr_bottom_routing_layer = cli_bottom_name;
            discrete.s5b1_cone_opt_min_route_layer = cli_min_layer;
          }
          if (cli_max_layer) {
            pcfg.routability.fast_egr_top_routing_layer = cli_top_name;
            discrete.s5b1_cone_opt_max_route_layer = cli_max_layer;
          }
          if (disable_gp_routability) {
            pcfg.routability.routability_opt_flag = false;
            pcfg.l_shape.l_shape_routability_flag = false;
            pcfg.routability.adjust_gpugr_area_flag = false;
            pcfg.routability.fast_egr_l_shape_flag = false;
            pcfg.routability.fast_egr_area_adjust_flag = false;
            pcfg.geometry.cell_padding_sites = 0;
            pcfg.discrete.s5b1_cone_opt_enabled = false;
          }
          if (log_summary) {
            const auto& st = pcfg.timing.star;
            std::clog << "[S4-TDP-MAINLINE] active=" << (enforce_s4_mainline ? 1 : 0)
                      << " target_density=" << pcfg.geometry.target_density
                      << " surrogate=" << (st.surrogate_mode == ops::StarSurrogateMode::CoalescedSteinerElmore ? "coalesced_steiner" : "star")
                      << " load_geom=" << (st.load_geometry == ops::StarLoadGeometry::CoalescedSteinerLse ? "coalesced_steiner_lse" : "other")
                      << " ignore_deg=" << static_cast<int64_t>(pcfg.geometry.ignore_net_degree)
                      << " steiner_max_deg=" << st.steiner_max_degree
                      << " hist_ref=" << st.history_reference_interval
                      << " recal_restart=" << (st.recalibrate_on_restart ? 1 : 0)
                      << " dmetric=" << (st.d_metric_legalize ? 1 : 0)
                      << "(max=" << st.d_metric_legalize_max_weight
                      << ",boost=" << st.d_metric_legalize_anchor_boost << ")"
                      << " pad=" << pcfg.geometry.cell_padding_sites
                      << "(single_side=" << (pcfg.geometry.single_side_cell_padding_flag ? 1 : 0) << ")"
                      << " lshape=" << (pcfg.l_shape.l_shape_routability_flag ? 1 : 0)
                      << "(int=" << pcfg.l_shape.l_shape_update_interval
                      << ",ratio=" << pcfg.l_shape.l_shape_grad_target_ratio
                      << ",keep=" << (pcfg.l_shape.l_shape_keep_during_inflation ? 1 : 0)
                      << ",anc=" << (pcfg.l_shape.l_shape_preserve_weight_anchor ? 1 : 0) << ")"
                      << " fast_egr=" << (pcfg.routability.fast_egr_l_shape_flag ? 1 : 0) << "/"
                      << (pcfg.routability.fast_egr_area_adjust_flag ? 1 : 0)
                      << " s5b1_buf=" << (pcfg.discrete.timing_opt_buffering_enabled ? 1 : 0)
                      << " s5b1_cone_opt=" << (pcfg.discrete.s5b1_cone_opt_enabled ? 1 : 0)
                      << "(w=" << pcfg.discrete.s5b1_cone_opt_max_windows
                      << ",ab=" << pcfg.discrete.s5b1_cone_opt_area_budget_fraction
                      << ",drv=" << (pcfg.discrete.s5b1_cone_opt_drv_repair ? 1 : 0)
                      << ",ar=" << (pcfg.discrete.s5b1_cone_opt_area_reclaim ? 1 : 0)
                      << ",sta=" << (pcfg.discrete.s5b1_cone_opt_use_opensta ? "opensta" : "ista") << ")"
                      << " gpugr_adj=" << (pcfg.routability.adjust_gpugr_area_flag ? 1 : 0) << "\n";
          }
        };

        auto populateDesignInputs = [&](PlaceOptConfig& pcfg) {
          auto& di = pcfg.io.design_inputs;
          if (di.lib_paths.empty()) di.lib_paths = tin.lib_paths;
          if (di.sdc_path.empty()) di.sdc_path = tin.sdc_path.string();
          if (di.spef_path.empty() && !tin.spef_path.empty()) di.spef_path = tin.spef_path.string();
          if (di.tech_lef_path.empty() && db_config.contains("INPUT") &&
              db_config["INPUT"].contains("tech_lef_path")) {
            di.tech_lef_path = db_config["INPUT"]["tech_lef_path"].get<std::string>();
          }
          if (di.lef_paths.empty()) di.lef_paths = lefs;
        };

        auto runCoarse = [&](const char* detail) {
          const auto start = std::chrono::steady_clock::now();
          PlaceOptConfig coarse_cfg = load_cli_placeopt_config(load_req);
          applyS4Mainline(coarse_cfg, /*log_summary=*/false, /*allow_cone_opt=*/false);
          populateDesignInputs(coarse_cfg);
          run.startPlacement(coarse_cfg, "coarse_place");
          PlacementEngine coarse_eng(coarse_cfg);
          configureEngine(coarse_eng, "coarse_gp");
          checkCancellation();
          run.result.solver_started = true;
          executed_gp = true;
          const auto cppa = coarse_eng.run_coarse_gp(0.1);
          checkCancellation();
          if (cppa.executed && cppa.status != "ok") {
            telemetry.legal = false;
            run.result.failure_rule = "placeopt.placement.infeasible";
            throw std::runtime_error(std::string(detail) + " failed");
          }
          auto& stage = pre_stages.emplace_back();
          stage.stage = "coarse_place";
          stage.wall_ms = elapsedMs(start);
          run.event(stage.stage, "stage_end", detail);
        };

        // Keep HFN, undo temporary RD buffering, then run the chosen Phase 2 engine.
        //   Immediately followed below by Coarse GP #2 (spreads all newly split 1-2in gates!) ->
        //   real Midplace (SpatialHFN + RepairDesign + MidplaceSens) -> Fine GP (StarTdp + S5B1)!
        if (ucfg.enable_midplace_lowstack_resyn) {
          runCoarse("lens coarse GP");
          if (ucfg.stop_after == Stage::kCoarsePlace) return Stage::kCoarsePlace;
#if ECC_PLACEOPT_HAS_CUDA
          if (torch::cuda::is_available()) {
            c10::cuda::CUDACachingAllocator::emptyCache();
          }
#endif
          {
            checkCancellation();
            run.event("physical_lens", "stage_start");
            ieco::EcoSession lens_sess;
            if (lens_sess.design().attachFromCurrentIdm() &&
                attachUnifiedTiming(lens_sess, false)) {
              flows::UnifiedFlowConfig lens_cfg = ucfg;
              resolveSessionConfig(lens_sess.design(), lens_cfg);
              if (!flows::runPhysicalLensLowStackResyn(lens_sess, lens_cfg, phase2))
                throw std::runtime_error("failed to run physical-lens resynthesis");
              flows::recoverPreplaceOverUtilization(
                  lens_sess, 0.96, 0.95, lens_cfg.respect_dont_touch, lens_cfg);
              lens_sess.flushAllAndDetach();
            } else {
              throw std::runtime_error("failed to attach physical-lens lowstack iECO session");
            }
          }
          teardownUnifiedTiming();
          checkCancellation();
          run.event("physical_lens", "stage_end");
        }

        // A bounded run needs a coarse result even when automatic splitting is disabled.
        if (ucfg.stop_after == Stage::kCoarsePlace) {
          runCoarse("coarse GP");
          return Stage::kCoarsePlace;
        }
        const bool split_midplace = ucfg.enable_coarse_fine_split &&
            (ucfg.enable_midplace_abc_resyn || ucfg.enable_midplace_lowstack_resyn ||
             ucfg.enable_midplace_resyn_v2 || ucfg.enable_midplace_resyn_v2_shadow ||
             ucfg.enable_midplace_hfn || ucfg.enable_midplace_gobi);
        if (ucfg.stop_after == Stage::kMidplace || split_midplace) {
          // Under deferred_midplace_opt with LowStack Resyn, Coarse GP #1 already ran
          // and Fine GP will immediately cold-start from center to re-spread the entire
          // post-resyn + HFN netlist, so Coarse GP #2 is redundant.
          const bool skip_coarse_gp2 =
              ucfg.deferred_midplace_opt && ucfg.enable_midplace_lowstack_resyn;
          if (!skip_coarse_gp2) {
            runCoarse("coarse GP");
          } else {
            std::clog << "[iECO-FLOW] deferred_midplace_opt=1: skipping redundant Coarse GP #2 before cold Fine GP\n";
          }
#if ECC_PLACEOPT_HAS_CUDA
          if (torch::cuda::is_available()) {
            c10::cuda::CUDACachingAllocator::emptyCache();
          }
#endif
          // Midplace Resyn + HFN directly on live iDB at coarse GP coordinates!
          {
            checkCancellation();
            ieco::EcoSession mp_sess;
            if (mp_sess.design().attachFromCurrentIdm() &&
                attachUnifiedTiming(mp_sess, false)) {
              flows::UnifiedFlowConfig mp_cfg = ucfg;
              resolveSessionConfig(mp_sess.design(), mp_cfg);
              mp_cfg.resume_from = flows::UnifiedStage::kMidplace;
              mp_cfg.stop_after = flows::UnifiedStage::kMidplace;
              mp_cfg.telemetry_json_path.clear();
              const auto mp_tel = flows::runFullUnifiedFlow(mp_sess, mp_cfg);
              pre_stages.insert(pre_stages.end(), mp_tel.stages.begin(), mp_tel.stages.end());
              if (!mp_tel.ok || ucfg.stop_after == Stage::kMidplace) {
                telemetry = mp_tel;
                telemetry.stages.clear();  // Already in pre_stages.
              }
              if (!mp_tel.ok) {
                throw std::runtime_error("split midplace failed: " + mp_tel.failure_reason);
              }
              checkCancellation();
              flows::recoverPreplaceOverUtilization(
                  mp_sess, 0.96, 0.95, mp_cfg.respect_dont_touch, mp_cfg);
              mp_sess.flushAllAndDetach();
            } else {
              throw std::runtime_error("failed to attach split midplace iECO session");
            }
          }
          teardownUnifiedTiming();
          checkCancellation();
          if (ucfg.stop_after == Stage::kMidplace) return Stage::kMidplace;
        }

        // Fine GP + Routability + Legalization + Detailed Placement directly on live iDB!
        PlaceOptConfig fine_cfg = load_cli_placeopt_config(load_req);
        applyS4Mainline(fine_cfg, /*log_summary=*/true, /*allow_cone_opt=*/true);
        populateDesignInputs(fine_cfg);
        if (fine_cfg.device.deterministic_flag) {
          setenv("CUDA_LAUNCH_BLOCKING", "1", 0);
          setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8", 0);
        }
        {
          const auto start = std::chrono::steady_clock::now();
          run.startPlacement(fine_cfg, "fine_gp");
          PlacementEngine fine_eng(fine_cfg);
          configureEngine(fine_eng, "fine_gp");
          checkCancellation();
          run.result.solver_started = true;
          executed_gp = true;
          const auto fppa = fine_eng.run();
          checkCancellation();
          if (fppa.executed && fppa.status != "ok") {
            telemetry.legal = false;
            run.result.failure_rule = "placeopt.placement.infeasible";
            throw std::runtime_error("unified_flow placement failed");
          }
          auto& stage = pre_stages.emplace_back();
          stage.stage = "fine_gp";
          stage.wall_ms = elapsedMs(start);
          run.event(stage.stage, "stage_end");
        }
        // Destroy any iSTA snapshot cached during fine_eng so Stage 2b diff_sizing
        // always builds a fresh netlist-consistent iSTA graph after S5B1 / midplace edits!
        ecc_placeopt_native::destroyPlaceTiming();
#if ECC_PLACEOPT_HAS_CUDA
        if (torch::cuda::is_available()) {
          c10::cuda::CUDACachingAllocator::emptyCache();
        }
#endif
        // Optional Stage 2b: In-memory Differentiable Sizing on live iDB (matches 06_diff_sizing)
        if (args.count("diff-sizing-config") && !args["diff-sizing-config"].empty()) {
          const bool has_explicit_stage2b = args.count("enable-stage2b-diff-sizing") > 0;
          const bool run_stage2b_diff_sizing =
              has_explicit_stage2b
                  ? (args["enable-stage2b-diff-sizing"] != "0" &&
                     args["enable-stage2b-diff-sizing"] != "false")
                  : !(fine_cfg.discrete.s5b1_cone_opt_enabled &&
                      fine_cfg.discrete.s5b1_cone_opt_use_exact_egr);
          if (!run_stage2b_diff_sizing) {
            std::clog << "[iECO-STAGE] skipping legacy Stage 2b diff_sizing "
                         "(superseded by ExactEgr + OpenSTA S5B1/legalize ConeOpt; "
                         "pass --enable-stage2b-diff-sizing 1 to force)\n";
          } else {
            CliConfigLoadRequest ds_req = load_req;
            ds_req.mode = "diff_sizing";
            ds_req.config_path = args["diff-sizing-config"];
            ds_req.timing_rc_mode_override.reset();
            ds_req.flow_kind_override.reset();
            PlaceOptConfig ds_cfg = load_cli_placeopt_config(ds_req);
            populateDesignInputs(ds_cfg);
            {
              checkCancellation();
              run.event("diff_sizing", "stage_start");
              PlacementEngine ds_eng(ds_cfg);
              ds_eng.cancel_requested_fn = runtime::isCancelRequested;
              const auto dsr = flows::run_diff_sizing(ds_eng);
              checkCancellation();
              run.event("diff_sizing", "stage_end", dsr.status);
              if (dsr.status != "ok") throw std::runtime_error("unified_flow diff_sizing failed");
              std::clog << "[iECO-STAGE] diff_sizing status=" << dsr.status
                        << " iters=" << dsr.iteration << std::endl;
            }
            ecc_placeopt_native::destroyPlaceTiming();
#if ECC_PLACEOPT_HAS_CUDA
            if (torch::cuda::is_available()) {
              c10::cuda::CUDACachingAllocator::emptyCache();
            }
#endif
          }
        }
        // Advance unified flow resume_from to kLegalize (post-placement opt -> CTS -> post-CTS -> GR -> post-GR -> DR)
        ucfg.resume_from = flows::UnifiedStage::kLegalize;
        return Stage::kNone;
      };

      const auto runUnified = [&] {
        const auto stopped = run_full_placement ? runPlacement() : Stage::kNone;
        if (stopped != Stage::kNone) {
          telemetry.ok = true;
          telemetry.completed = false;
          telemetry.stopped_after = flows::unifiedStageName(stopped);
          telemetry.terminal_stage = telemetry.stopped_after;
          telemetry.min_corner_active = run.result.min_corner_active || telemetry.min_corner_active;
          if (stopped == Stage::kPreplace && !pre_stages.empty()) {
            telemetry.legal = pre_stages.back().legal;
            telemetry.legal_violations = pre_stages.back().legal_violations;
            telemetry.metrics_stage = "preplace";
          }
          return;
        }
        checkCancellation();
        ieco::EcoSession session;
        const bool resume_propagated =
            static_cast<uint8_t>(ucfg.resume_from) >=
            static_cast<uint8_t>(flows::UnifiedStage::kPostCts);
        if (!session.design().attachFromCurrentIdm() ||
            !attachUnifiedTiming(session, resume_propagated)) {
          throw std::runtime_error("failed to attach iECO session");
        }
        resolveSessionConfig(session.design(), ucfg);
        checkCancellation();
        run.result.solver_started = true;
        // Only publish the final report with the split stages and export results included.
        auto final_cfg = ucfg;
        final_cfg.telemetry_json_path.clear();
        telemetry = flows::runFullUnifiedFlow(session, final_cfg);
        if (session.design().isAttached() || session.timing().isAttached() ||
            session.routing().isAttached()) {
          session.flushAllAndDetach();
        }
      };

      auto finalizeTelemetry = [&] {
        telemetry.stages.insert(telemetry.stages.begin(), pre_stages.begin(), pre_stages.end());
        telemetry.executed_gp = executed_gp;
        telemetry.total_wall_ms = elapsedMs(flow_start);
        if (telemetry.terminal_stage.empty()) telemetry.terminal_stage = run.result.terminal_stage;
        auto& result = run.result;
        result.terminal_stage = telemetry.terminal_stage;
        result.executed_gp = telemetry.executed_gp;
        result.invoked_icts = telemetry.invoked_icts;
        result.legal = telemetry.legal;
        result.legal_violations = telemetry.legal_violations;
        result.sta_backend = telemetry.sta_backend;
        result.rc_provenance = telemetry.rc_provenance;
        result.metrics_stage = telemetry.metrics_stage;
        result.min_corner_active = telemetry.min_corner_active;
        result.cancelled = telemetry.cancelled;
        result.clock_tree_exported = telemetry.clock_tree_exported;
        if (!telemetry.stages.empty() && !telemetry.metrics_stage.empty()) {
          const auto& last = telemetry.stages.back();
          result.setup_wns_ps = last.setup_wns_ps;
          result.setup_tns_ps = last.setup_tns_ps;
          result.hold_wns_ps = last.hold_wns_ps;
          result.gr_overflow = last.gr_overflow;
        }
        if (!telemetry.ok && telemetry.terminal_stage == "detailed_route_failed") {
          result.failure_rule = "placeopt.routing.incomplete";
        } else if (!telemetry.ok && telemetry.terminal_stage == "legalize" &&
                   telemetry.failure_reason == "place_opt_unified_failed") {
          result.failure_rule = telemetry.legal ? "placeopt.placement.infeasible" : "placeopt.placement.illegal";
        }
      };
      auto writeReports = [&] {
        if (!ucfg.telemetry_json_path.empty()) {
          run.writeReport("telemetry-json", ucfg.telemetry_json_path, telemetry.toJsonString(2));
        }
        if (args.count("ppa")) run.writeReport("ppa", args["ppa"], telemetry.toJsonString(2));
      };

      try {
        if (args.count("phymap-shadow")) {
          runPhyMapShadow();
          return 0;
        }
        runUnified();
        checkCancellation();
      } catch (const std::exception& error) {
        // Preserve the shadow solver's own diagnostic report on non-RC failures.
        if (args.count("phymap-shadow") && !std::string_view(error.what()).starts_with("strict_captbl:")) {
          throw;
        }
        telemetry.ok = false;
        telemetry.completed = false;
        telemetry.cancelled = runtime::isCancelRequested() || telemetry.cancelled;
        if (telemetry.failure_reason.empty()) telemetry.failure_reason = error.what();
        if (telemetry.failure_reason.starts_with("strict_captbl:")) {
          telemetry.rc_provenance = "captbl_load_failed";
        }
        finalizeTelemetry();
        writeReports();
        throw;
      }
      finalizeTelemetry();
      if (!telemetry.ok || (!telemetry.completed && telemetry.stopped_after.empty())) {
        writeReports();
        throw std::runtime_error("unified flow failed: " + telemetry.failure_reason);
      }

      // Split midplace may recover utilization after the checkpoint. Serialize
      // the live database for that stop so the exported design includes those edits.
      std::string final_ckpt_def;
      std::string final_ckpt_verilog;
      if (!telemetry.stages.empty() && !(run_full_placement && telemetry.stopped_after == "midplace")) {
        const auto& last = telemetry.stages.back();
        if (last.stage == "detailed_route" || last.stage == "detailed_route_handoff" ||
            !telemetry.stopped_after.empty()) {
          final_ckpt_def = last.checkpoint_def;
          final_ckpt_verilog = last.checkpoint_verilog;
        }
      }
      try {
        exportDesign(run, args, final_ckpt_def, final_ckpt_verilog);
        checkCancellation();
        exportSnapshots(run, args);
      } catch (const std::exception& error) {
        telemetry.ok = false;
        telemetry.cancelled = runtime::isCancelRequested();
        telemetry.failure_reason = error.what();
        telemetry.clock_tree_exported = run.result.clock_tree_exported;
        writeReports();
        throw;
      }
      telemetry.clock_tree_exported = run.result.clock_tree_exported;
      telemetry.clock_tree_out_dir = ucfg.clock_tree_out_dir.string();
      writeReports();
      return 0;
#else
      throw std::runtime_error("unified_flow requires EccTools::ieco");
#endif
    }

    CliConfigLoadRequest load_req;
    load_req.mode = mode;
    load_req.config_path = args["config"];
    load_req.def_input = args["def"];
    load_req.design_name = args["design"];
    load_req.result_dir = args["result-dir"];
    if (args.count("spef")) load_req.spef_override = args["spef"];
    if (args.count("timing-rc-mode")) load_req.timing_rc_mode_override = args["timing-rc-mode"];
    if (args.count("flow-kind")) load_req.flow_kind_override = args["flow-kind"];
    load_req.set_overrides = overrides;
    if (mode == "placement" && args.count("clock-policy")) {
      std::string policy = args.at("clock-policy");
      std::transform(policy.begin(), policy.end(), policy.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (policy == "none") {
        load_req.clock_policy_none = true;
      }
    }

    const auto standalone_start = std::chrono::steady_clock::now();
    PlaceOptConfig cfg = load_cli_placeopt_config(load_req);
    if (cfg.device.deterministic_flag) {
      setenv("CUDA_LAUNCH_BLOCKING", "1", 0);
      setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8", 0);
    }

    run.result.gpu = cfg.device.gpu;
    run.event("load_design", "stage_start");
    // ECC create_db_engine: config, tech LEF, LEFs, then the DEF input.
#if ECC_PLACEOPT_HAS_IECO
    flows::emitOpenStaNoticeOnce();
#endif
    const fs::path db_config_path = args["db-config"];
    std::ifstream db_stream(db_config_path);
    if (!db_stream) throw std::runtime_error("cannot read " + db_config_path.string());
    auto db_config = Params::Json::parse(db_stream);
    std::vector<fs::path> lefs;
    for (const auto& lef : db_config["INPUT"]["lef_paths"]) lefs.emplace_back(lef.get<std::string>());
    run.database_started = true;
    if (!ecc_placeopt_native::initConfig({db_config_path, "", ""})
        || !ecc_placeopt_native::initTechLef(db_config["INPUT"]["tech_lef_path"].get<std::string>())
        || !ecc_placeopt_native::initLef(lefs) || !ecc_placeopt_native::readDef(args["def"])) {
      throw std::runtime_error("failed to load the design");
    }
    ecc_placeopt::io::pruneEmptyPowerGroundStubNets();

    run.event("load_design", "stage_end");
    run.startPlacement(cfg, mode);
    PlacementEngine engine(cfg);
    configureEngine(engine, "global_place");
    checkCancellation();
    run.result.solver_started = true;
    bool save_design = true;
    bool standalone_executed = true;
    bool standalone_legal = true;
    int64_t standalone_legal_violations = 0;
    if (mode == "diff_sizing") {
      const auto result = flows::run_diff_sizing(engine);
      if (args.count("ppa")) run.writeReport("ppa", args["ppa"], result.to_json().dump(2));
      if (result.status != "ok") throw std::runtime_error("diff_sizing failed");
    } else if (mode == "diff_opt") {
      const auto result = flows::run_diff_opt(engine);
      if (args.count("ppa")) run.writeReport("ppa", args["ppa"], result.dump(2));
      if (result.value("status", std::string("failed")) != "ok") throw std::runtime_error("diff_opt failed");
    } else {
      run.result.executed_gp = engine.cfg.gp.global_place_flag;
      const auto ppa = engine.run();
      standalone_executed = ppa.executed;
      run.result.executed_gp = run.result.executed_gp && ppa.executed;
      checkCancellation();
      if (args.count("ppa")) run.writeReport("ppa", args["ppa"], ppa.to_json().dump(2));
      if (ppa.executed && ppa.status != "ok") {
        run.result.legal = false;
        run.result.failure_rule = mode == "legalization" ? "placeopt.placement.illegal"
                                                        : "placeopt.placement.infeasible";
        throw std::runtime_error(mode + " failed");
      }
      save_design = ppa.executed || args.count("output-def") || args.count("output-verilog");
#if ECC_PLACEOPT_HAS_IECO
      if (mode == "placement" || mode == "legalization") {
        ieco::EcoSession check_sess;
        if (check_sess.design().attachFromCurrentIdm()) {
          const auto rep = legalizer::checkPlacement(check_sess.design());
          standalone_legal = rep.legal();
          standalone_legal_violations =
              rep.unplaced_count + rep.off_row_count + rep.off_site_count +
              rep.wrong_orient_count + rep.out_of_row_span_count +
              rep.overlap_count + rep.blockage_overlap_count;
          check_sess.design().detach();
        }
      }
#endif
      run.result.legal = standalone_legal;
      run.result.legal_violations = standalone_legal_violations;
    }
    checkCancellation();
    if (save_design) exportDesign(run, args);
    if (mode == "macro_placement" && args.count("macro-tcl")) {
      if (!ecc_placeopt_native::saveMacroTcl(args["macro-tcl"])) {
        throw std::runtime_error("failed to write " + args["macro-tcl"]);
      }
      run.result.artifacts.emplace_back("macro-tcl", args["macro-tcl"]);
    }
    exportSnapshots(run, args);
    if (args.count("telemetry-json")) {
      const double wall_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - standalone_start)
                                 .count();
      Params::Json tel = {
          {"design_name", args["design"]},
          {"mode", mode},
          {"ok", true},
          {"completed", true},
          {"executed", standalone_executed},
          {"executed_gp", run.result.executed_gp},
          {"invoked_icts", false},
          {"terminal_stage", mode},
          {"stopped_after", mode},
          {"legal", standalone_legal},
          {"legal_violations", standalone_legal_violations},
          {"sta_backend", "none"},
          {"rc_provenance", ""},
          {"cancelled", false},
          {"clock_tree_exported", run.result.clock_tree_exported},
          {"total_wall_ms", wall_ms},
          {"stages",
           Params::Json::array({{
               {"stage", mode},
               {"wall_ms", wall_ms},
               {"executed_gp", run.result.executed_gp},
               {"legal", standalone_legal},
               {"legal_violations", standalone_legal_violations},
           }})},
      };
      run.writeReport("telemetry-json", args["telemetry-json"], tel.dump(2));
    }
    run.event(mode, "stage_end");
    return 0;
  } catch (const Params::Json::parse_error& e) {
    throw std::invalid_argument(e.what());
  }
}

}  // namespace

int main(int argc, char** argv) {
  runtime::installCrashAndCancelHandlers();
  CliRun run;
  auto& result = run.result;
  try {
    result.exit_code = runCli(argc, argv, run);
    if (result.exit_code == 2) result.failure_reason = "invalid command line";
  } catch (const std::invalid_argument& e) {
    result.failure_reason = e.what();
    result.exit_code = 2;
    std::cerr << "ecc-placeopt: error: " << e.what() << '\n';
  } catch (const std::exception& e) {
    result.failure_reason = e.what();
    result.exit_code = 1;
    std::cerr << "ecc-placeopt: " << e.what() << '\n';
  } catch (...) {
    result.failure_reason = "unknown runtime error";
    result.exit_code = 1;
    std::cerr << "ecc-placeopt: " << result.failure_reason << '\n';
  }
  if (run.database_started) {
    try {
      ecc_placeopt_native::resetData();
    } catch (...) {
      std::cerr << "ecc-placeopt: database cleanup failed\n";
      if (!result.exit_code) {
        result.exit_code = 1;
        result.failure_reason = "database cleanup failed";
      }
    }
  }
  if (const int signal = runtime::cancelSignal()) {
    result.cancelled = true;
    result.failure_reason = "cancelled by signal " + std::to_string(signal);
    result.exit_code = 128 + signal;
  }
  try {
    run.event("run", result.cancelled ? "cancelled" : result.exit_code ? "error" : "stage_end",
              result.failure_reason);
  } catch (const std::exception& e) {
    std::cerr << "ecc-placeopt: " << e.what() << '\n';
    if (!result.exit_code) {
      result.failure_reason = e.what();
      result.exit_code = 1;
    }
  }
  if (!runtime::publishManagedToolResult(result) && !result.exit_code) return 1;
  return result.exit_code;
}
