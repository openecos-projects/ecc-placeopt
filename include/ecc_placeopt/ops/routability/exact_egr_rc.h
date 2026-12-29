// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace ecc_placeopt {
struct PlaceOptConfig;
class MacroPlaceDB;

namespace ops {

// Both caches must observe changes to a table selected indirectly by sizer JSON.
struct ExactEgrRcInputs {
  struct File {
    std::string path;
    std::uintmax_t size = 0;
    std::filesystem::file_time_type modified{};
    uint64_t content_hash = 0;
    bool operator==(const File&) const = default;
  };
  File sizer;
  File captbl;
  std::string bottom_layer;
  std::string top_layer;
  double late_temp_c = 25.0;
  bool strict_captbl = false;
  bool gr_setup_use_lef_rc = false;
  bool operator==(const ExactEgrRcInputs&) const = default;
};

ExactEgrRcInputs resolve_exact_egr_rc_inputs(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb);

}  // namespace ops
}  // namespace ecc_placeopt
