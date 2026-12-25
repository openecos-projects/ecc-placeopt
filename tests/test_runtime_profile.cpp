#include <ecc_placeopt/runtime_profile.h>
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

using namespace ecc_placeopt;

int main() {
  const auto path = std::filesystem::temp_directory_path() /
      ("ecc-runtime-profile-test-" + std::to_string(getpid()) + ".json");
  unsetenv("ECC_PLACEOPT_RUNTIME_PROFILE_JSON");
  { RuntimeProfileSession disabled; ECC_PLACEOPT_PROFILE_SCOPE("disabled"); }
  if (std::filesystem::exists(path)) return 1;
  setenv("ECC_PLACEOPT_RUNTIME_PROFILE_JSON", path.c_str(), 1);
  {
    RuntimeProfileSession session;
    ECC_PLACEOPT_PROFILE_SCOPE("root");
    for (int i = 0; i < 3; ++i) { ECC_PLACEOPT_PROFILE_SCOPE("repeated"); }
    try {
      ECC_PLACEOPT_PROFILE_SCOPE("exception");
      throw std::runtime_error("expected");
    } catch (const std::runtime_error&) {}
  }
  std::ifstream input(path);
  const auto result = nlohmann::json::parse(input);
  std::filesystem::remove(path);
  unsetenv("ECC_PLACEOPT_RUNTIME_PROFILE_JSON");
  if (!result.at("complete").get<bool>() || result.at("records").size() != 3) return 2;
  double root_inclusive = 0, root_exclusive = 0, children = 0;
  for (const auto& row : result.at("records")) {
    const auto inclusive = row.at("inclusive_seconds").get<double>();
    const auto exclusive = row.at("exclusive_seconds").get<double>();
    if (!std::isfinite(inclusive) || exclusive < 0 || exclusive > inclusive) return 3;
    if (row.at("path") == "root") { root_inclusive = inclusive; root_exclusive = exclusive; }
    else children += inclusive;
    const int calls = row.at("name") == "repeated" ? 3 : 1;
    if (row.at("calls") != calls) return 4;
  }
  if (std::abs(root_inclusive - root_exclusive - children) > 1e-9) return 5;
  return 0;
}
