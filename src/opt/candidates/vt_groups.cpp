// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/opt/candidates/vt_groups.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace ecc_placeopt::opt {

int VtGroups::vtOf(const std::string& libname) const {
  auto it = rank.find(libname);
  return (it != rank.end()) ? it->second : 0;
}

std::vector<DriveKey> deriveDriveKeys(const std::vector<FamilyCell>& family) {
  std::vector<DriveKey> keys(family.size());
  if (family.empty()) return keys;

  // Group indices by (libname, quantized area) and rank equal-area cells by ascending leakage.
  std::map<std::pair<std::string, long long>, std::vector<size_t>> buckets;
  for (size_t i = 0; i < family.size(); ++i) {
    const long long qarea = std::llround(family[i].area * 1000.0);
    buckets[{family[i].libname, qarea}].push_back(i);
    keys[i].area = family[i].area;
  }

  for (auto& [_, idxs] : buckets) {
    std::stable_sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
      return family[a].leakage < family[b].leakage;
    });
    for (size_t r = 0; r < idxs.size(); ++r) {
      keys[idxs[r]].rank = static_cast<int>(r);
    }
  }
  return keys;
}

VtGroups deriveVtGroups(const std::vector<std::pair<std::string, double>>& cell_library_leakage,
                        int max_groups) {
  VtGroups out;
  if (cell_library_leakage.empty() || max_groups <= 1) return out;

  std::map<std::string, std::pair<double, size_t>> lib_sum;
  for (const auto& [lib, leak] : cell_library_leakage) {
    if (lib.empty()) continue;
    auto& e = lib_sum[lib];
    if (std::isfinite(leak) && leak > 0.0) {
      e.first += leak;
      e.second += 1;
    }
  }
  if (lib_sum.size() <= 1) {
    if (lib_sum.size() == 1) out.rank[lib_sum.begin()->first] = 0;
    out.count = 1;
    return out;
  }

  std::vector<std::pair<double, std::string>> ordered;
  ordered.reserve(lib_sum.size());
  for (const auto& [lib, sc] : lib_sum) {
    const double mean_l = (sc.second > 0) ? (sc.first / static_cast<double>(sc.second)) : 0.0;
    ordered.emplace_back(mean_l, lib);
  }
  std::sort(ordered.begin(), ordered.end());

  // Cluster libraries whose mean leakage differs by <= 5% into the same VT rank
  // so split-file PDKs with same VT merge gracefully, capping at max_groups.
  int cur_rank = 0;
  double prev_leak = ordered.front().first;
  out.rank[ordered.front().second] = 0;
  for (size_t i = 1; i < ordered.size(); ++i) {
    const double cur_leak = ordered[i].first;
    if (cur_leak > prev_leak * 1.05 && cur_rank + 1 < max_groups) {
      ++cur_rank;
      prev_leak = cur_leak;
    }
    out.rank[ordered[i].second] = cur_rank;
  }
  out.count = cur_rank + 1;
  return out;
}

VtGroups deriveSplitVtGroups(
    const std::vector<std::pair<std::string, double>>& observations,
    const std::vector<std::pair<std::string, std::string>>& equivalent_libraries,
    int max_groups) {
  // For example, inverter and logic shards of the same threshold can have
  // very different average leakage. Rank within each family of libraries,
  // then align their slowest-to-fastest order.
  std::map<std::string, size_t> ids;
  for (const auto& [lib, leak] : observations) {
    if (!lib.empty() && std::isfinite(leak) && leak > 0) ids.try_emplace(lib, ids.size());
  }
  if (max_groups < 2 || ids.size() < 2) return {};
  std::vector<size_t> parent(ids.size());
  std::iota(parent.begin(), parent.end(), 0);
  auto root = [&](size_t i) {
    while (parent[i] != i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  for (const auto& [a, b] : equivalent_libraries) {
    const auto ia = ids.find(a), ib = ids.find(b);
    if (ia != ids.end() && ib != ids.end()) parent[root(ia->second)] = root(ib->second);
  }

  std::map<size_t, std::vector<std::pair<std::string, double>>> families;
  for (const auto& obs : observations) {
    const auto it = ids.find(obs.first);
    if (it != ids.end()) families[root(it->second)].push_back(obs);
  }
  VtGroups split;
  for (const auto& [_, family] : families) {
    const auto ranks = deriveVtGroups(family, max_groups);
    // Never merge the tail of an overfull list into one fastest rank.
    if (ranks.rank.size() > static_cast<size_t>(max_groups) || ranks.count < 2 ||
        (split.count > 1 && split.count != ranks.count)) {
      return {};
    }
    split.count = ranks.count;
    split.rank.insert(ranks.rank.begin(), ranks.rank.end());
  }
  return split;
}

}  // namespace ecc_placeopt::opt
