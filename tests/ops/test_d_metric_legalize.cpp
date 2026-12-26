#include <ecc_placeopt/ops/abacus_legalize/abacus_legalize.h>
#include <ecc_placeopt/ops/greedy_legalize/greedy_legalize.h>
#include <ecc_placeopt/ops/legality_check/legality_check.h>
#include <ecc_placeopt/ops/macro_exclusion/row_gap_blockage.h>

#include <cmath>
#include <iostream>

namespace {
using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

void check_abacus_weighted_cluster() {
  // 2 movable cells on 1 row [0, 20] x [0, 10], site_width=1, row_height=10.
  // Both cells have width=4, init_x = {4.0, 5.0} (overlapping by 3 units!).
  // Initial greedy placement puts cell 0 at x=3, cell 1 at x=7.
  const auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  const auto sx = torch::tensor({4.f, 4.f}, opts);
  const auto sy = torch::tensor({10.f, 10.f}, opts);
  const auto weights = torch::tensor({64.f, 1.f}, opts);
  const auto region_boxes = torch::empty({0}, opts);
  const auto region_starts = torch::tensor({0}, torch::kInt32);
  const auto fence_map = torch::tensor({2147483647, 2147483647}, torch::kInt32);
  const auto init_pos = torch::tensor({4.f, 5.f, 0.f, 0.f}, opts);
  const auto rough_pos = torch::tensor({3.f, 7.f, 0.f, 0.f}, opts);

  // Legacy mode (use_node_weights=false): ignores `weights`, centers symmetrically around (4 + (5-4))/2
  // x0_opt = (4 + (5 - 4)) / 2 = 2.5 -> site-aligned floor(2.5) = 2.0, x1 = 6.0!
  AbacusLegalize legacy(sx, sy, weights, region_boxes, region_starts, fence_map,
                        0.0, 0.0, 20.0, 10.0, 1.0, 10.0, 1, 1, 2, 0, 0,
                        /*use_node_weights=*/false);
  const auto out_legacy = legacy(init_pos, rough_pos);
  const float disp0_legacy = std::abs(out_legacy[0].item<float>() - 4.f);
  const float disp1_legacy = std::abs(out_legacy[1].item<float>() - 5.f);

  // D-metric weighted mode (use_node_weights=true): w0=64, w1=1 =>
  // x0_opt = (64*4 + 1*(5 - 4)) / 65 = 257 / 65 = 3.9538 -> floor = 3.0 (or near 4.0!)
  // Let's check with init_x = {4.2, 5.0}: (64*4.2 + 1*1.0)/65 = 4.15 -> floor = 4.0 (zero site shift!)
  const auto init_pos2 = torch::tensor({4.2f, 5.0f, 0.f, 0.f}, opts);
  const auto out_leg2 = legacy(init_pos2, rough_pos);
  AbacusLegalize dmetric(sx, sy, weights, region_boxes, region_starts, fence_map,
                         0.0, 0.0, 20.0, 10.0, 1.0, 10.0, 1, 1, 2, 0, 0,
                         /*use_node_weights=*/true);
  const auto out_dm2 = dmetric(init_pos2, rough_pos);

  const float d0_leg = std::abs(out_leg2[0].item<float>() - 4.2f);
  const float d0_dm = std::abs(out_dm2[0].item<float>() - 4.2f);
  const float d1_dm = std::abs(out_dm2[1].item<float>() - 5.0f);
  TORCH_CHECK(d0_dm < d0_leg - 0.5f,
              "Weighted Abacus must displace critical cell strictly less: d0_dm=", d0_dm,
              " vs d0_leg=", d0_leg, " (legacy disp0=", disp0_legacy, ", disp1=", disp1_legacy, ")");
  TORCH_CHECK(d0_dm < d1_dm, "Critical cell must displace less than non-critical neighbor");
  // Non-overlapping & legal check
  TORCH_CHECK(out_dm2[0].item<float>() + 4.f <= out_dm2[1].item<float>() + 1e-5f,
              "Weighted Abacus output must be overlap-free");
}

void check_greedy_tiered_and_anchor_boost() {
  // 4 single-row cells on [0, 40] x [0, 20] (2 rows of height 10, site_width=1).
  // All 4 cells have width=5 and target the exact same interior spot x=15, y=0
  // (away from row-edge dead-space snapping: tolerance = min(4*5, 40/4) = 10).
  // Cell 0 is timing-critical (w=32.0, tier=10); cells 1,2,3 are non-critical (w=1.0, tier=0).
  const auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  const auto sx = torch::tensor({5.f, 5.f, 5.f, 5.f}, opts);
  const auto sy = torch::tensor({10.f, 10.f, 10.f, 10.f}, opts);
  const auto uniform_w = torch::ones({4}, opts);
  const auto dmetric_w = torch::tensor({32.f, 1.f, 1.f, 1.f}, opts);
  const auto region_boxes = torch::empty({0}, opts);
  const auto region_starts = torch::tensor({0}, torch::kInt32);
  const auto fence_map = torch::full({4}, 2147483647, torch::kInt32);
  const auto init_pos = torch::tensor({15.f, 15.f, 15.f, 15.f,
                                       0.f, 0.f, 0.f, 0.f}, opts);

  GreedyLegalize greedy_plain(sx, sy, uniform_w, region_boxes, region_starts, fence_map,
                              0.0, 0.0, 40.0, 20.0, 1.0, 10.0, 1, 2, 4, 0, 0,
                              /*use_node_weights=*/false, /*anchor_boost=*/0.0);
  GreedyLegalize greedy_dm(sx, sy, dmetric_w, region_boxes, region_starts, fence_map,
                           0.0, 0.0, 40.0, 20.0, 1.0, 10.0, 1, 2, 4, 0, 0,
                           /*use_node_weights=*/true, /*anchor_boost=*/0.5);

  const auto out_plain = greedy_plain(init_pos, init_pos);
  const auto out_dm = greedy_dm(init_pos, init_pos);

  const float disp0_plain = std::abs(out_plain[0].item<float>() - 15.f) + std::abs(out_plain[4].item<float>() - 0.f);
  const float disp0_dm = std::abs(out_dm[0].item<float>() - 15.f) + std::abs(out_dm[4].item<float>() - 0.f);
  TORCH_CHECK(disp0_dm == 0.0f && disp0_dm < disp0_plain,
              "Tiered D-metric greedy must reserve critical cell 0's exact target slot (disp0_dm=", disp0_dm,
              ", disp0_plain=", disp0_plain, ")");

  // Verify legality via LegalityCheck
  FloorplanInfo fp{0.0, 0.0, 40.0, 20.0, 1.0, 10.0};
  LegalityCheck checker(sx, sy, region_boxes, region_starts, fence_map, fp, 0, 4);
  TORCH_CHECK(checker(out_dm), "D-metric greedy placement must pass LegalityCheck");
}

void check_row_gap_blockages_with_d_metric() {
  // 2 rows in [0, 20] x [0, 20], site_width=1, row_height=10:
  // row 0: [10, 20] (left 10 sites uncovered -> gap blockage!)
  // row 1: [0, 20]  (full row)
  const std::vector<float> rows = {10.f, 0.f, 20.f, 10.f,
                                   0.f, 10.f, 20.f, 20.f};
  const auto boxes = row_gap_boxes(rows, 0.0, 0.0, 20.0, 20.0, 1.0, 10.0);
  TORCH_CHECK(boxes.size() == 1, "expected 1 row-gap box");

  const auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  const auto sx = torch::tensor({4.f, 4.f}, opts);
  const auto sy = torch::tensor({10.f, 10.f}, opts);
  const auto num_pins = torch::tensor({2.f, 2.f}, opts);
  const auto region_boxes = torch::empty({0}, opts);
  const auto region_starts = torch::tensor({0}, torch::kInt32);
  const auto fence_map = torch::tensor({2147483647, 2147483647}, torch::kInt32);
  const FloorplanInfo fp{0.0, 0.0, 20.0, 20.0, 1.0, 10.0};

  RowGapBlockages gaps(boxes, sx, sy, num_pins, fence_map, /*total_nodes=*/2, /*num_movable=*/2, /*orig_num_terminals=*/0);
  TORCH_CHECK(gaps.count == 1, "expected 1 row-gap blockage");

  // Both cells initially sit inside the uncovered gap [0, 10] x [0, 10]
  const auto pos_in = torch::tensor({2.f, 3.f, 0.f, 0.f}, opts);
  const auto d_w = torch::tensor({32.f, 1.f}, opts);
  const auto ext_pos = gaps.extend(pos_in);
  const auto ext_w = gaps.extend_weights(d_w);

  GreedyLegalize greedy(gaps.node_size_x, gaps.node_size_y, ext_w,
                        region_boxes, region_starts,
                        gaps.node2fence_region_map, 0.0, 0.0, 20.0, 20.0,
                        1.0, 10.0, 1, 2, 2, 0, 0,
                        true, 0.5);
  AbacusLegalize abacus(gaps.node_size_x, gaps.node_size_y, ext_w,
                        region_boxes, region_starts,
                        gaps.node2fence_region_map, 0.0, 0.0, 20.0, 20.0,
                        1.0, 10.0, 1, 2, 2, 0, 0,
                        true);
  LegalityCheck ext_check(gaps.node_size_x, gaps.node_size_y, region_boxes,
                          region_starts, gaps.node2fence_region_map,
                          fp, gaps.num_terminals, 2);

  const auto p2 = greedy(ext_pos, ext_pos);
  TORCH_CHECK(ext_check(p2), "Greedy placement with RowGapBlockages must be legal");
  const auto p3 = abacus(ext_pos, p2);
  TORCH_CHECK(ext_check(p3), "Abacus placement with RowGapBlockages must be legal");

  const auto stripped = gaps.strip(p3);
  TORCH_CHECK(stripped.numel() == 4, "stripped position must match original node count");
  // Neither cell may reside in row 0 at x < 10
  for (int i = 0; i < 2; ++i) {
    const float xi = stripped[i].item<float>();
    const float yi = stripped[2 + i].item<float>();
    TORCH_CHECK(!(yi < 5.f && xi < 10.f - 1e-4f),
                "cell ", i, " illegally placed inside row gap at (", xi, ", ", yi, ")");
  }
}

}  // namespace

int main() {
  try {
    torch::set_num_threads(2);
    check_abacus_weighted_cluster();
    check_greedy_tiered_and_anchor_boost();
    check_row_gap_blockages_with_d_metric();
    std::cout << "D_METRIC_LEGALIZE_PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
