#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/runtime_profile.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ecc_placeopt {
namespace {
using Clock = std::chrono::steady_clock;
struct Record {
  std::string name, parent;
  int64_t calls = 0;
  double inclusive_seconds = 0, exclusive_seconds = 0;
};
struct Frame {
  std::string path;
  Record* record;
  Clock::time_point started;
  double children_seconds = 0;
};
struct Collector {
  std::filesystem::path output;
  std::map<std::string, Record> records;
  std::vector<Frame> frames;
};
// The native orchestration runs on its calling thread; OpenMP work is already
// included in those wall intervals. Worker threads have no collector and add
// no locks, atomics, or overlapping worker CPU time to the wall-time sum.
thread_local std::unique_ptr<Collector> collector;
}  // namespace

RuntimeProfileSession::RuntimeProfileSession() {
  const std::string path = RuntimeEnvConfig::from_env().runtime_profile_json;
  if (path.empty()) return;
  collector = std::make_unique<Collector>();
  collector->output = path;
  enabled_ = true;
}

RuntimeProfileSession::~RuntimeProfileSession() {
  if (!enabled_) return;
  try {
    nlohmann::json rows = nlohmann::json::array();
    for (const auto& [path, row] : collector->records) {
      rows.push_back({{"path", path}, {"parent", row.parent}, {"name", row.name},
          {"calls", row.calls}, {"inclusive_seconds", row.inclusive_seconds},
          {"exclusive_seconds", row.exclusive_seconds}});
    }
    if (collector->output.has_parent_path()) std::filesystem::create_directories(collector->output.parent_path());
    const auto temporary = collector->output.string() + ".tmp";
    std::ofstream stream(temporary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream << nlohmann::json{{"schema_version", 1}, {"backend", "cpp"},
        {"clock", "steady_clock"}, {"complete", collector->frames.empty()},
        {"semantics", "Inclusive wall intervals; exclusive removes only nested observed scopes. No tensor snapshots or extra evaluations."},
        {"records", rows}}.dump(2) << '\n';
    stream.close();
    std::filesystem::rename(temporary, collector->output);
  } catch (const std::exception& error) {
    std::cerr << "runtime profile export failed: " << error.what() << '\n';
  }
  collector.reset();
}

ScopedRuntimeProfile::ScopedRuntimeProfile(const char* name) {
  if (!collector) return;
  const std::string parent = collector->frames.empty() ? "" : collector->frames.back().path;
  const auto path = parent.empty() ? std::string(name) : parent + "/" + name;
  auto& row = collector->records[path];
  row.name = name;
  row.parent = parent;
  collector->frames.push_back({path, &row, Clock::now(), 0});
  enabled_ = true;
}

ScopedRuntimeProfile::~ScopedRuntimeProfile() {
  if (!enabled_) return;
  const auto elapsed = std::chrono::duration<double>(Clock::now() - collector->frames.back().started).count();
  const auto frame = std::move(collector->frames.back());
  ++frame.record->calls;
  frame.record->inclusive_seconds += elapsed;
  frame.record->exclusive_seconds += elapsed - frame.children_seconds;
  collector->frames.pop_back();
  if (!collector->frames.empty()) collector->frames.back().children_seconds += elapsed;
}
}  // namespace ecc_placeopt
