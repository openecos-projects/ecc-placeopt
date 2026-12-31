#include <ecc_placeopt/runtime/ecos_runtime.hpp>

#include <ecc_placeopt/contracts/CrashSignalHandler.hpp>
#include <ecc_placeopt/contracts/ToolResultWriter.hpp>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/version.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unistd.h>

namespace ecc_placeopt::runtime {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
using ecos::diag::ToolResultWriter;

static_assert(std::atomic<int>::is_always_lock_free);
std::atomic<int> cancellation{0};

void requestCancel(int signal) noexcept {
  cancellation.store(signal, std::memory_order_relaxed);
}

int64_t nonnegativeEnv(const char* key, int64_t fallback) noexcept {
  const char* raw = std::getenv(key);
  if (!raw || *raw < '0' || *raw > '9') return fallback;
  int64_t value = 0;
  const auto* end = raw + std::strlen(raw);
  const auto parsed = std::from_chars(raw, end, value);
  return parsed.ec == std::errc{} && parsed.ptr == end ? value : fallback;
}

int64_t nowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

struct ReplayCapture {
  fs::path directory;
  std::string producer;
  std::string step;
  std::string subflow;
  int64_t start_ns;
  int64_t offset_ns;
  int64_t sample_every;
};

void warnReplayOnce(const char* message) noexcept {
  static std::atomic_flag warned = ATOMIC_FLAG_INIT;
  if (!warned.test_and_set(std::memory_order_relaxed)) {
    std::fprintf(stderr, "ecc-placeopt: warning: GP replay capture failed: %s\n", message);
  }
}

Json replayMetrics(const EvalMetrics& metric) {
  Json metrics = {{"iteration", *metric.iteration}};
  auto add = [&](const char* key, const torch::Tensor& tensor) {
    if (!tensor.defined() || tensor.numel() == 0) return;
    const double value = tensor.detach().flatten()[0].item<double>();
    if (std::isfinite(value)) metrics[key] = value;
  };
  add("hpwl", metric.hpwl);
  add("overflow", metric.overflow);
  add("density", metric.density);
  add("objective", metric.objective);
  return metrics;
}

// Stream the potentially large instance map one entry at a time. The position
// tensor has separate x and y halves, each including terminals and fillers.
void writePositions(std::ostream& out, const MacroPlaceDB& db, const PlaceOptConfig& cfg,
                    const torch::Tensor& pos) {
  const auto& geometry = cfg.geometry;
  const int64_t count = db.num_physical_nodes;
  if (!pos.defined() || pos.numel() % 2 || pos.numel() / 2 < count ||
      !(geometry.scale_factor > 0) || !std::isfinite(geometry.scale_factor)) {
    throw std::runtime_error("invalid placement geometry");
  }
  const auto cpu = pos.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const auto* coords = cpu.data_ptr<double>();
  const auto stride = cpu.numel() / 2;
  const auto movable = db.num_movable_nodes();
  auto dbu = [&](double value, size_t axis) {
    const double v = std::nearbyint(value / geometry.scale_factor + geometry.shift_factor[axis]);
    if (!(v >= -0x1p63 && v < 0x1p63)) throw std::runtime_error("invalid placement coordinate");
    return static_cast<int64_t>(v);
  };
  bool first = true;
  for (int64_t i = 0; i < count; ++i) {
    const auto idx = static_cast<size_t>(i);
    const bool is_macro = idx < db.node_is_hard_macro.size() && db.node_is_hard_macro[idx];
    if (i >= movable && !is_macro) continue;
    const auto& name = db.node_names.at(idx);
    const double x = coords[i], y = coords[i + stride];
    const Json object = {{"kind", is_macro ? "macro" : "instance"}, {"name", name},
                         {"bbox", {dbu(x, 0), dbu(y, 1), dbu(x + db.node_size_x.at(idx), 0),
                                   dbu(y + db.node_size_y.at(idx), 1)}},
                         {"placed", true}};
    if (!first) out << ',';
    first = false;
    out << Json("inst:" + name).dump() << ':' << object.dump();
  }
}

void sampleReplay(const ReplayCapture& capture, const MacroPlaceDB& db, const PlaceOptConfig& cfg,
                  const EvalMetrics& metric, const torch::Tensor& pos) {
  static std::atomic<uint64_t> sequence{0};
  const auto seq = sequence.fetch_add(1, std::memory_order_relaxed);
  const auto delta = std::max<int64_t>(0, nowNs() - capture.start_ns);
  const auto elapsed = delta + std::min(capture.offset_ns, std::numeric_limits<int64_t>::max() - delta);
  const Json frame = {{"sequence", seq}, {"producer", capture.producer}, {"elapsed_ns", elapsed},
                      {"step", capture.step}, {"phase", "global_placement"}, {"subflow", capture.subflow},
                      {"state_domain", "gp_iteration"}, {"scope", "placement_positions"},
                      {"metrics", replayMetrics(metric)}};
  fs::create_directories(capture.directory);
  const auto path = capture.directory / (capture.producer + "-" + std::to_string(seq) + ".json");
  auto temp = path;
  temp += ".tmp." + std::to_string(::getpid());
  try {
    std::ofstream out(temp);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto header = frame.dump();
    header.pop_back();  // Leave the outer object open for the streamed map.
    out << header << ",\"objects\":{";
    writePositions(out, db, cfg, pos);
    out << "}}\n";
    out.close();
    fs::rename(temp, path);
  } catch (...) {
    std::error_code ignored;
    fs::remove(temp, ignored);
    throw;
  }
}

}  // namespace

void installCrashAndCancelHandlers() noexcept {
  const auto fd = nonnegativeEnv("ECOS_CRASH_PIPE_FD", -1);
  const int crash_fd = fd <= 65535 ? static_cast<int>(fd) : -1;
  const bool disable_core = crash_fd >= 0 || std::getenv("ECOS_ATTEMPT_ID") != nullptr;
  if (!ecos::diag::CrashSignalGuard::InstallWithPipeFd(crash_fd, disable_core) &&
      (crash_fd < 0 || !ecos::diag::CrashSignalGuard::InstallWithPipeFd(-1, disable_core))) {
    std::fputs("ecc-placeopt: warning: could not install crash handlers\n", stderr);
  }
  struct sigaction action {};
  action.sa_handler = requestCancel;
  ::sigemptyset(&action.sa_mask);
  action.sa_flags = 0;
  for (int sig : {SIGTERM, SIGINT}) {
    if (::sigaction(sig, &action, nullptr) != 0) {
      std::fprintf(stderr, "ecc-placeopt: warning: could not handle signal %d\n", sig);
    }
  }
}

int cancelSignal() noexcept { return cancellation.load(std::memory_order_relaxed); }
bool isCancelRequested() noexcept { return cancelSignal() != 0; }
void resetCancelForTesting() noexcept { cancellation.store(0, std::memory_order_relaxed); }
void setCrashStageId(uint32_t stage_id) noexcept { ecos::diag::CrashSignalGuard::SetStageId(stage_id); }

ProgressJsonlWriter::ProgressJsonlWriter(const fs::path& path) {
  if (path.empty()) return;
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  if (const char* id = std::getenv("ECOS_ATTEMPT_ID")) attempt_id_ = id;
  stream_.open(path);
  if (!stream_) throw std::runtime_error("cannot open progress JSONL " + path.string());
}

void ProgressJsonlWriter::write(const std::string& stage, const std::string& event_kind,
                                const std::string& detail) {
  std::lock_guard lock(mutex_);
  if (!stream_.is_open()) return;
  if (event_kind != "stage_start" && event_kind != "stage_end" && event_kind != "heartbeat" &&
      event_kind != "cancelled" && event_kind != "error") {
    throw std::invalid_argument("invalid progress event kind " + event_kind);
  }
  const auto wall = std::chrono::system_clock::now().time_since_epoch();
  Json line = {{"seq", ++sequence_}, {"stage", stage}, {"event_kind", event_kind},
               {"timestamp_ms", std::chrono::duration_cast<std::chrono::milliseconds>(wall).count()},
               {"elapsed_ms", std::chrono::duration<double, std::milli>(Clock::now() - start_).count()}};
  if (!attempt_id_.empty()) line["attempt_id"] = attempt_id_;
  if (!detail.empty()) line["detail"] = detail;
  stream_ << line.dump(-1, ' ', false, Json::error_handler_t::replace) << '\n';
  stream_.flush();
  if (!stream_) throw std::runtime_error("failed to write progress JSONL");
}

NonLinearPlace::IterationHook makeGpReplayIterationHook(const MacroPlaceDB* placedb,
                                                       const PlaceOptConfig* cfg,
                                                       std::string subflow) {
  const char* dir = std::getenv("ECC_REPLAY_CAPTURE_DIR");
  if (!dir || !*dir || !placedb || !cfg) return {};
  static const int64_t started = nowNs();
  static const auto wall_start = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
  const int64_t start = nonnegativeEnv("ECC_REPLAY_START_NS", started);
  const auto interval = nonnegativeEnv("ECC_REPLAY_SAMPLE_ITERATIONS", 30);
  const auto* step = std::getenv("ECC_REPLAY_STEP");
  // Anchor wall-clock starts once so subsequent elapsed times use only steady_clock.
  const bool wall_time = start > started && std::abs(wall_start - start) < start - started;
  const int64_t origin = wall_time ? started - std::max<int64_t>(0, wall_start - start) : start;
  ReplayCapture capture{dir, "ecc-placeopt-" + std::to_string(start), step && *step ? step : "placement",
                        std::move(subflow), origin, nonnegativeEnv("ECC_REPLAY_OFFSET_NS", 0),
                        interval > 0 ? interval : 30};
  return [placedb, cfg, capture = std::move(capture)](const EvalMetrics& metric, const torch::Tensor& pos,
                                                      const NesterovAcceleratedGradientOptimizer&) noexcept {
    if (!metric.iteration || *metric.iteration % capture.sample_every != 0) return;
    try {
      sampleReplay(capture, *placedb, *cfg, metric, pos);
    } catch (const std::exception& e) {
      warnReplayOnce(e.what());
    } catch (...) {
      warnReplayOnce("unknown error");
    }
  };
}

namespace {

std::string failureRule(const ManagedToolResultBuilder& result) {
  if (result.cancelled) return "placeopt.runtime.cancelled";
  if (!result.failure_rule.empty()) return result.failure_rule;
  if (result.exit_code == 2) return "placeopt.cli.invalid_argument";

  // Some native backends report errors only through exceptions or failure_reason.
  auto message = result.failure_reason;
  std::transform(message.begin(), message.end(), message.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  auto has = [&](const char* part) { return message.find(part) != std::string::npos; };
  if (!result.solver_started && result.gpu && (has("cuda") || has("gpu"))) {
    return "placeopt.gpu.init_failure";
  }
  if (has("min_corner") || has("min-corner") || has("min corner") || has("min liberty") ||
      has("mincorner") || has("min_lib") || has("min-lib")) {
    return "placeopt.timing.missing_min_corner";
  }
  if (has("captbl") || has("captable") || has("cap table")) return "placeopt.rc.captbl_load_error";
  if (has("infeasible")) return "placeopt.placement.infeasible";
  if (has("illegal placement") || has("legality") || has("legaliz") || has("placement_illegal")) {
    return "placeopt.placement.illegal";
  }
  if (has("detailed_route") || has("detailed route") || has("irt handoff")) {
    return "placeopt.routing.incomplete";
  }
  return "placeopt.runtime.error";
}

bool safeArtifact(const std::string& path) {
  // The schema additionally excludes names ending in two dots and line separators.
  return ToolResultWriter::IsSafeRelPath(path) && ToolResultWriter::IsValidUtf8(path) &&
         path != "." && !path.ends_with("..") && path.find("../") == std::string::npos &&
         path.find_first_of("\r\n") == std::string::npos &&
         path.find("\xe2\x80\xa8") == std::string::npos && path.find("\xe2\x80\xa9") == std::string::npos;
}

ecos::diag::ToolResultPayload buildPayload(const ManagedToolResultBuilder& result) {
  ecos::diag::ToolResultPayload payload;
  if (const auto* id = std::getenv("ECOS_ATTEMPT_ID")) {
    payload.attempt_id = id;
  } else if (std::getenv("ECOS_TOOL_RESULT_PATH")) {
    payload.attempt_id = "standalone";
  }
  const auto* invocation = std::getenv("ECOS_INVOCATION_ID");
  payload.invocation_id = invocation && *invocation ? invocation : "inv-0";
  payload.tool_id = "placeopt";
  payload.tool_version = std::string(ecc_placeopt::version()).substr(0, 128);
  if (const auto* pass = std::getenv("ECOS_PASS_ID")) payload.pass_id = std::string(pass).substr(0, 128);
  payload.backend = result.gpu ? "gpu" : "cpu";
  payload.phase = result.terminal_stage.substr(0, 64);
  payload.solver_started = result.solver_started ? 1 : 0;
  const bool ok = result.exit_code == 0 && !result.cancelled;
  const auto rule = ok ? std::string{} : failureRule(result);
  payload.status = ok ? "ok" : "failed";
  if (rule == "placeopt.placement.infeasible") payload.status = "infeasible";
  if (rule == "placeopt.placement.illegal") payload.status = "violated";

  ecos::diag::Observation summary;
  summary.rule_id = "placeopt.run.summary";
  summary.severity = ok ? "info" : "error";
  summary.summary = "ecc-placeopt " + result.mode.substr(0, 128) + " " + payload.status +
                    " at " + payload.phase;
  summary.facts = {{"mode", result.mode.substr(0, 128)}, {"terminal_stage", payload.phase},
                   {"executed_gp", result.executed_gp}, {"invoked_icts", result.invoked_icts},
                   {"legal", result.legal}, {"legal_violations", int64_t{result.legal_violations}},
                   {"sta_backend", result.sta_backend.substr(0, 128)},
                   {"rc_provenance", result.rc_provenance.substr(0, 512)},
                   {"metrics_stage", result.metrics_stage.substr(0, 128)},
                   {"min_corner_active", result.min_corner_active}, {"cancelled", result.cancelled},
                   {"clock_tree_exported", result.clock_tree_exported}, {"exit_code", int64_t{result.exit_code}}};
  auto metric = [&](const char* name, const std::optional<double>& value) {
    if (value && std::isfinite(*value)) summary.facts.emplace_back(name, *value);
  };
  metric("setup_wns_ps", result.setup_wns_ps);
  metric("setup_tns_ps", result.setup_tns_ps);
  metric("hold_wns_ps", result.hold_wns_ps);
  metric("gr_overflow", result.gr_overflow);
  payload.observations.push_back(std::move(summary));
  if (!ok) {
    ecos::diag::Observation failure;
    failure.rule_id = rule;
    failure.summary = result.failure_reason.empty() ? "ecc-placeopt failed at " + payload.phase
                                                    : result.failure_reason.substr(0, 512);
    payload.observations.push_back(std::move(failure));
  }
  std::error_code cwd_ec;
  const fs::path cwd = fs::weakly_canonical(fs::current_path(cwd_ec), cwd_ec);
  for (const auto& [role, path] : result.artifacts) {
    if (payload.artifacts.size() == ToolResultWriter::kMaxArtifacts) break;
    std::error_code ec;
    const fs::path candidate = path.is_absolute() ? path : (cwd / path);
    const fs::path abs_path = fs::weakly_canonical(candidate, ec);
    if (ec || !fs::is_regular_file(abs_path, ec) || ec) continue;
    const fs::path rel_path = fs::relative(abs_path, cwd, ec);
    if (ec) continue;
    const std::string rel = rel_path.generic_string();
    if (safeArtifact(rel)) payload.artifacts.push_back({role, rel, {}});
  }
  return payload;
}

}  // namespace

bool publishManagedToolResult(const ManagedToolResultBuilder& result) noexcept {
  if (!std::getenv("ECOS_TOOL_RESULT_DIR_FD") && !std::getenv("ECOS_ATTEMPT_ID") &&
      !std::getenv("ECOS_TOOL_RESULT_PATH")) return true;
  try {
    const auto payload = buildPayload(result);
    std::string err;
    if (ToolResultWriter::PublishFromEnv(payload, err)) return true;
    std::cerr << "ecc-placeopt: failed to publish tool-result.v1.json: " << err << '\n';
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ecc-placeopt: failed to publish tool-result.v1.json: %s\n", e.what());
  } catch (...) {
    std::fputs("ecc-placeopt: failed to publish tool-result.v1.json\n", stderr);
  }
  return false;
}

}  // namespace ecc_placeopt::runtime
