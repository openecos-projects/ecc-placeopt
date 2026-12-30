// SPDX-License-Identifier: MIT
#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace ecc_placeopt {

/// Cell-level Liberty `dont_use` and `dont_touch` master sets parsed directly
/// from Liberty files so GP sizing, gate projection, and fallback STA paths
/// honor Liberty cell restrictions consistently with OpenSTA.
struct LibertyDontUseSet {
  std::unordered_set<std::string> dont_use_cells;
  std::unordered_set<std::string> dont_touch_cells;
};

/// Scan one or more plain `.lib` or gzip-compressed `.lib.gz` files and collect
/// all cell names carrying cell-level `dont_use : true` or `dont_touch : true`.
/// Results are cached per `(path, file_size, mtime)`.
LibertyDontUseSet scan_liberty_dont_use_cells(const std::vector<std::filesystem::path>& lib_paths);
LibertyDontUseSet scan_liberty_dont_use_cells(const std::vector<std::string>& lib_paths);

/// Wildcard matcher supporting `*` and `?` against a cell master name.
bool wildcard_match_cell_name(std::string_view pattern, std::string_view name);

}  // namespace ecc_placeopt
