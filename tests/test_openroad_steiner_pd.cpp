// Ported from tests/ops/rebuffer/test_openroad_steiner.py.

#include "openroad_steiner.hh"

#include <ecc_placeopt/resource_paths.h>
#include <torch/torch.h>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <utility>
#include <vector>

namespace {

using Edge = std::pair<std::pair<int, int>, std::pair<int, int>>;

std::map<Edge, int> canonical_edges(const rebuffer::openroad::Tree& tree) {
  std::map<Edge, int> counts;
  for (int i = 0; i < tree.branchCount(); ++i) {
    const auto& b = tree.branch[i];
    if (b.n < 0 || b.n >= tree.branchCount() || b.n == i) continue;
    const auto& nb = tree.branch[b.n];
    std::pair<int, int> p1{b.x, b.y};
    std::pair<int, int> p2{nb.x, nb.y};
    if (p1 == p2) continue;
    if (p2 < p1) std::swap(p1, p2);
    counts[{p1, p2}] += 1;
  }
  return counts;
}

}  // namespace

int main() {
  try {
    const auto lut_dir = ecc_placeopt::xplace_flute_lut_dir();
    TORCH_CHECK(std::filesystem::is_regular_file(lut_dir / "POST9.dat"));
    TORCH_CHECK(std::filesystem::is_regular_file(lut_dir / "POWV9.dat"));

    // 1. Prim-Dijkstra duplicate-pin case.
    const auto pd_tree = rebuffer::openroad::pdr::primDijkstra(
        {0, 10, 10, 10}, {0, 10, 20, 10}, /*driver_index=*/0, /*alpha=*/0.4f);
    TORCH_CHECK(rebuffer::openroad::checkTree(pd_tree));
    TORCH_CHECK(pd_tree.length == 30);
    std::map<Edge, int> expected_pd{
        {{{0, 0}, {10, 10}}, 1},
        {{{10, 10}, {10, 20}}, 1},
    };
    TORCH_CHECK(canonical_edges(pd_tree) == expected_pd);

    // 2. FLUTE low-degree tree via default LUT resolution.
    const auto flute_tree = rebuffer::openroad::fluteTree({0, 0, 10, 10}, {0, 10, 10, 0}, /*accuracy=*/3);
    TORCH_CHECK(rebuffer::openroad::checkTree(flute_tree));
    TORCH_CHECK(flute_tree.length == 30);
    std::map<Edge, int> expected_flute{
        {{{0, 0}, {0, 10}}, 1},
        {{{0, 0}, {10, 0}}, 1},
        {{{0, 10}, {10, 10}}, 1},
    };
    TORCH_CHECK(canonical_edges(flute_tree) == expected_flute);

    // 3. STT uses FLUTE when alpha == 0, and supports positive alpha with PD candidate comparison.
    bool used_pd = true;
    const auto stt_zero = rebuffer::openroad::sttTree({0, 0, 10, 10}, {0, 10, 10, 0}, 0, 0.0f, &used_pd);
    TORCH_CHECK(!used_pd);
    TORCH_CHECK(stt_zero.length == 30);

    bool used_pd_pos = false;
    const auto stt_pos = rebuffer::openroad::sttTree(
        {0, 20, 40, 60, 80, 20, 40, 60, 80, 100},
        {0, 30, 10, 50, 20, 70, 40, 80, 60, 90},
        /*driver_index=*/0,
        /*alpha=*/0.3f,
        &used_pd_pos);
    TORCH_CHECK(rebuffer::openroad::checkTree(stt_pos));
    TORCH_CHECK(stt_pos.length > 0);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
