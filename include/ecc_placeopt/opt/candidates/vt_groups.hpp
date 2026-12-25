// SPDX-License-Identifier: Apache-2.0
// Threshold-voltage grouping and DriveKey derivation (1:1 port of ecc-sizer
// algorithms/vt_groups.h) based purely on Liberty source library, physical area,
// and leakage power — zero PDK naming heuristics.
#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ecc_placeopt::opt {

struct VtGroups {
  // Source library name -> VT index in [0, count), 0 = slowest/lowest leakage.
  std::map<std::string, int> rank;
  int count = 1;

  int vtOf(const std::string& libname) const;
};

struct DriveKey {
  double area = 0.0;
  int rank = 0;

  bool operator<(const DriveKey& o) const {
    return area != o.area ? area < o.area : rank < o.rank;
  }
  bool operator==(const DriveKey& o) const { return area == o.area && rank == o.rank; }
  bool operator!=(const DriveKey& o) const { return !(*this == o); }
  bool operator<=(const DriveKey& o) const { return !(o < *this); }
  bool operator>(const DriveKey& o) const { return o < *this; }
  bool operator>=(const DriveKey& o) const { return !(*this < o); }
};

struct FamilyCell {
  std::string libname;
  double area = 0.0;
  double leakage = 0.0;
};

/// Compute DriveKey per entry of `family`, positionally.
std::vector<DriveKey> deriveDriveKeys(const std::vector<FamilyCell>& family);

/// Derive VT groups from `(library_name, leakage_w)` observations across cells.
VtGroups deriveVtGroups(const std::vector<std::pair<std::string, double>>& cell_library_leakage,
                        int max_groups = 4);

/// Library shards connected by equal-size equivalent cells are comparable.
/// Inconsistent or unconnected groups disable automatic VT selection.
VtGroups deriveSplitVtGroups(
    const std::vector<std::pair<std::string, double>>& observations,
    const std::vector<std::pair<std::string, std::string>>& equivalent_libraries,
    int max_groups = 4);

}  // namespace ecc_placeopt::opt
