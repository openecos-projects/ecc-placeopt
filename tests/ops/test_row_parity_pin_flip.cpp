#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/flows/detailed_place_timing.h>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/detailed_place/detailed_place_op.h>
#include <ecc_placeopt/ops/legality_check/legality_check.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/place_obj.h>

#include "PlaceoptSession.h"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace ecc_placeopt;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void check_near(double a, double b, double tol, const std::string& msg) {
  if (std::abs(a - b) > tol) {
    throw std::runtime_error("FAIL: " + msg + " (got " + std::to_string(a) + ", expected " + std::to_string(b) + ")");
  }
}

void write_text(const fs::path& path, const std::string& content) {
  std::ofstream out(path);
  check(static_cast<bool>(out), "cannot write " + path.string());
  out << content;
}

int find_index(const std::vector<std::string>& names, const std::string& target) {
  auto it = std::find(names.begin(), names.end(), target);
  check(it != names.end(), "missing name: " + target);
  return static_cast<int>(std::distance(names.begin(), it));
}

ops::DetailedPlaceArgs make_dp_args(
    int64_t num_movable_nodes,
    int64_t num_fixed_nodes,
    const std::vector<float>& node_size_x,
    const std::vector<float>& node_size_y,
    const std::vector<std::vector<int32_t>>& nets,
    const std::vector<int32_t>& pin2node,
    const std::vector<float>& pin_offset_x,
    const std::vector<float>& pin_offset_y,
    double xl, double yl, double xh, double yh,
    double site_width, double row_height,
    int64_t num_bins_x, int64_t num_bins_y,
    const std::vector<uint8_t>& row_is_fs,
    const std::vector<uint8_t>& node_is_fs) {
  const int64_t num_nodes = num_movable_nodes + num_fixed_nodes;
  const int64_t num_pins = static_cast<int64_t>(pin2node.size());
  const int64_t num_nets = static_cast<int64_t>(nets.size());

  std::vector<int32_t> flat_net2pin;
  std::vector<int32_t> flat_net2pin_start = {0};
  std::vector<int32_t> pin2net(num_pins, 0);
  for (int32_t nid = 0; nid < num_nets; ++nid) {
    for (int32_t pid : nets[nid]) {
      flat_net2pin.push_back(pid);
      pin2net[pid] = nid;
    }
    flat_net2pin_start.push_back(static_cast<int32_t>(flat_net2pin.size()));
  }

  std::vector<std::vector<int32_t>> node_pins(num_nodes);
  for (int32_t pid = 0; pid < num_pins; ++pid) {
    node_pins[pin2node[pid]].push_back(pid);
  }
  std::vector<int32_t> flat_node2pin;
  std::vector<int32_t> flat_node2pin_start = {0};
  for (int32_t u = 0; u < num_nodes; ++u) {
    for (int32_t pid : node_pins[u]) flat_node2pin.push_back(pid);
    flat_node2pin_start.push_back(static_cast<int32_t>(flat_node2pin.size()));
  }

  ops::DetailedPlaceArgs args;
  args.node_size_x = torch::tensor(node_size_x, torch::kFloat32);
  args.node_size_y = torch::tensor(node_size_y, torch::kFloat32);
  args.flat_region_boxes = torch::empty({0}, torch::kFloat32);
  args.flat_region_boxes_start = torch::tensor({0}, torch::kInt32);
  args.node2fence_region_map = torch::full({num_nodes}, std::numeric_limits<int32_t>::max(), torch::kInt32);
  args.flat_net2pin_map = torch::tensor(flat_net2pin, torch::kInt32);
  args.flat_net2pin_start_map = torch::tensor(flat_net2pin_start, torch::kInt32);
  args.pin2net_map = torch::tensor(pin2net, torch::kInt32);
  args.flat_node2pin_map = torch::tensor(flat_node2pin, torch::kInt32);
  args.flat_node2pin_start_map = torch::tensor(flat_node2pin_start, torch::kInt32);
  args.pin2node_map = torch::tensor(pin2node, torch::kInt32);
  args.pin_offset_x = torch::tensor(pin_offset_x, torch::kFloat32);
  args.pin_offset_y = torch::tensor(pin_offset_y, torch::kFloat32);
  args.net_mask = torch::ones({num_nets}, torch::kUInt8);
  args.xl = xl;
  args.yl = yl;
  args.xh = xh;
  args.yh = yh;
  args.site_width = site_width;
  args.row_height = row_height;
  args.num_bins_x = num_bins_x;
  args.num_bins_y = num_bins_y;
  args.num_movable_nodes = num_movable_nodes;
  args.num_terminal_NIs = num_fixed_nodes;
  args.num_filler_nodes = 0;
  if (!row_is_fs.empty()) {
    args.row_is_fs = torch::from_blob(
        const_cast<uint8_t*>(row_is_fs.data()), {static_cast<int64_t>(row_is_fs.size())}, torch::kUInt8).clone();
  }
  if (!node_is_fs.empty()) {
    args.node_is_fs = torch::from_blob(
        const_cast<uint8_t*>(node_is_fs.data()), {static_cast<int64_t>(node_is_fs.size())}, torch::kUInt8).clone();
  }
  return args;
}

// -----------------------------------------------------------------------------
// Test 1: GlobalSwap (concurrent) accept & reject under alternating N / FS rows
// plus StarPairCSR row-parity verification and empty-row_is_fs no-op fallback.
// -----------------------------------------------------------------------------
void test_global_swap_row_parity() {
  // Layout: 2 rows of height 10 (Row 0 at y=0 is N, Row 1 at y=10 is FS).
  // Node 0 (movable, 2x10) starts on Row 0 (N) at x=10, y=0.
  // Node 1 (movable, 2x10) starts on Row 1 (FS) at x=10, y=10, with centered pin (py=5)
  // balanced between fixed anchors at y=5 (node 3) and y=15 (node 4) -> neutral HPWL in y.
  // Node 2 (fixed anchor for node 0) at x=10, y=9 (Case A) or y=11 (Case B).

  // Case A (Reject false-improvement swap):
  //   Node 0 pin_offset_y = 1.0 -> abs y = 1.0. Anchor at y = 9.0 -> current |1 - 9| = 8.0.
  //   Unflipped on Row 1 would look like |(10 + 1) - 9| = 2.0 (bogus gain -6.0!).
  //   True FS-flipped on Row 1 has pin_offset_y = 9.0 -> |(10 + 9) - 9| = 10.0 (worse +2.0!).
  {
    auto args_parity = make_dp_args(
        /*num_movable=*/2, /*num_fixed=*/3,
        /*sx=*/{2.0f, 2.0f, 0.0f, 0.0f, 0.0f},
        /*sy=*/{10.0f, 10.0f, 0.0f, 0.0f, 0.0f},
        /*nets=*/{{0, 1}, {2, 3}, {4, 5}},
        /*pin2node=*/{0, 2, 1, 3, 1, 4},
        /*pox=*/{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        /*poy=*/{1.0f, 0.0f, 5.0f, 0.0f, 5.0f, 0.0f},
        /*xl=*/0.0, /*yl=*/0.0, /*xh=*/20.0, /*yh=*/20.0,
        /*sw=*/1.0, /*rh=*/10.0, /*bins=*/2, 2,
        /*row_is_fs=*/{0, 1}, /*node_is_fs=*/{0, 1});
    auto init_pos = torch::tensor(
        {10.0f, 10.0f, 10.0f, 10.0f, 10.0f,
         0.0f,  10.0f, 9.0f,  5.0f,  15.0f},
        torch::kFloat32);

    ops::GlobalSwap gs_parity(args_parity, /*batch_size=*/16, /*max_iters=*/2, "concurrent");
    auto out_p = gs_parity(init_pos.clone(), 1.0, nullptr);
    check_near(out_p[5].item<float>(), 0.0, 1e-4, "GS Case A rejects bogus N->FS swap (node 0 stays on Row 0)");
    check_near(out_p[6].item<float>(), 10.0, 1e-4, "GS Case A keeps node 1 on Row 1");
    check_near(gs_parity.args.pin_offset_y[0].item<float>(), 1.0, 1e-4, "GS Case A pin_offset_y unchanged");
    check(gs_parity.args.node_is_fs[0].item<uint8_t>() == 0, "GS Case A node_is_fs[0] stays 0");

    // Contrast: empty row_is_fs falls back to legacy unflipped scoring (accepts the swap).
    auto args_legacy = make_dp_args(
        2, 3, {2.0f, 2.0f, 0.0f, 0.0f, 0.0f}, {10.0f, 10.0f, 0.0f, 0.0f, 0.0f},
        {{0, 1}, {2, 3}, {4, 5}}, {0, 2, 1, 3, 1, 4},
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 5.0f, 0.0f, 5.0f, 0.0f},
        0.0, 0.0, 20.0, 20.0, 1.0, 10.0, 2, 2, {}, {});
    ops::GlobalSwap gs_legacy(args_legacy, 16, 2, "concurrent");
    auto out_l = gs_legacy(init_pos.clone(), 1.0, nullptr);
    check_near(out_l[5].item<float>(), 10.0, 1e-4, "GS legacy fallback without row_is_fs behaves identically to legacy");
  }

  // Case B (Accept true-improvement swap that looks worse unflipped, and commit flip):
  //   Node 0 pin_offset_y = 9.0 on Row 0 (N) -> abs y = 9.0. Anchor at y = 11.0 -> current |9 - 11| = 2.0.
  //   Unflipped on Row 1 would look like |(10 + 9) - 11| = 8.0 (looks worse +6.0!).
  //   True FS-flipped on Row 1 has pin_offset_y = 1.0 -> |(10 + 1) - 11| = 0.0 (true gain -2.0!).
  {
    auto args_parity = make_dp_args(
        2, 3, {2.0f, 2.0f, 0.0f, 0.0f, 0.0f}, {10.0f, 10.0f, 0.0f, 0.0f, 0.0f},
        {{0, 1}, {2, 3}, {4, 5}}, {0, 2, 1, 3, 1, 4},
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {9.0f, 0.0f, 5.0f, 0.0f, 5.0f, 0.0f},
        0.0, 0.0, 20.0, 20.0, 1.0, 10.0, 2, 2,
        /*row_is_fs=*/{0, 1}, /*node_is_fs=*/{0, 1});
    auto init_pos = torch::tensor(
        {10.0f, 10.0f, 10.0f, 10.0f, 10.0f,
         0.0f,  10.0f, 11.0f, 5.0f,  15.0f},
        torch::kFloat32);

    ops::GlobalSwap gs_parity(args_parity, 16, 2, "concurrent");
    auto out_p = gs_parity(init_pos.clone(), 1.0, nullptr);
    check_near(out_p[5].item<float>(), 10.0, 1e-4, "GS Case B accepts true FS-improving swap (node 0 -> Row 1)");
    check_near(out_p[6].item<float>(), 0.0, 1e-4, "GS Case B moves node 1 -> Row 0");
    check_near(gs_parity.args.pin_offset_y[0].item<float>(), 1.0, 1e-4, "GS Case B commits flipped pin_offset_y (9 -> 1)");
    check(gs_parity.args.node_is_fs[0].item<uint8_t>() == 1, "GS Case B updates node_is_fs[0] -> 1");
    check(gs_parity.args.node_is_fs[1].item<uint8_t>() == 0, "GS Case B updates node_is_fs[1] -> 0");

    // Reusing the same GlobalSwap op on init_pos self-heals pin_offset_y & node_is_fs cleanly!
    auto out_p2 = gs_parity(init_pos.clone(), 1.0, nullptr);
    check_near(out_p2[5].item<float>(), 10.0, 1e-4, "GS Case B repeat call produces identical result");
    check_near(gs_parity.args.pin_offset_y[0].item<float>(), 1.0, 1e-4, "GS Case B repeat call pin_offset_y exact");
  }

  // Case C (StarPairCSR-only scoring with masked nets):
  {
    auto args_star = make_dp_args(
        2, 3, {2.0f, 2.0f, 0.0f, 0.0f, 0.0f}, {10.0f, 10.0f, 0.0f, 0.0f, 0.0f},
        {{0, 1}, {2, 3}, {4, 5}}, {0, 2, 1, 3, 1, 4},
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {9.0f, 0.0f, 5.0f, 0.0f, 5.0f, 0.0f},
        0.0, 0.0, 20.0, 20.0, 1.0, 10.0, 2, 2,
        {0, 1}, {0, 1});
    args_star.net_mask = torch::zeros({3}, torch::kUInt8);  // Driven solely by StarPairCSR!
    ops::StarPairCSR csr;
    csr.node_start = torch::tensor({0, 1, 1}, torch::kInt32);
    csr.self_pin = torch::tensor({0}, torch::kInt32);
    csr.other_pin = torch::tensor({1}, torch::kInt32);
    csr.coeff_a = torch::tensor({5.0f}, torch::kFloat32);
    csr.coeff_b = torch::tensor({0.5f}, torch::kFloat32);
    ops::DetailedPlaceGuidance g;
    g.net_weights = torch::ones({3}, torch::kFloat32);
    g.star_pairs = csr;

    auto init_pos = torch::tensor(
        {10.0f, 10.0f, 10.0f, 10.0f, 10.0f,
         0.0f,  10.0f, 11.0f, 5.0f,  15.0f},
        torch::kFloat32);
    ops::GlobalSwap gs_star(args_star, 16, 2, "concurrent");
    auto out_s = gs_star(init_pos.clone(), 1.0, &g);
    check_near(out_s[5].item<float>(), 10.0, 1e-4, "GS StarPairCSR accepts true FS-improving swap");
    check_near(gs_star.args.pin_offset_y[0].item<float>(), 1.0, 1e-4, "GS StarPairCSR flips pin_offset_y -> 1.0");
  }
}

// -----------------------------------------------------------------------------
// Test 2: IndependentSetMatching (concurrent) accept & reject under alternating N / FS rows
// -----------------------------------------------------------------------------
void test_ism_row_parity() {
  // Two independent clusters so ISM's size>=3 & >=2-sets filter always forms Cluster A:
  //   Cluster A (nodes 0..3): node 0 on Row 0 (N), nodes 1..3 on Row 1 (FS).
  //   Cluster B (nodes 4..6): neutral cells on Row 5 (y=50).
  //   Fixed anchors: node 7 (for node 0), node 8 (y=5), node 9 (y=55).
  //   All cells have size 2x10, rows have height 10 with alternating parity {0,1,0,1,0,1}.
  auto run_ism_case = [](float node0_poy, float anchor_y, const std::vector<uint8_t>& row_fs,
                         const std::vector<uint8_t>& node_fs) {
    auto args = make_dp_args(
        /*num_movable=*/7, /*num_fixed=*/3,
        /*sx=*/{2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 0.0f, 0.0f, 0.0f},
        /*sy=*/{10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 0.0f, 0.0f, 0.0f},
        /*nets=*/{
            {0, 1},                 // node 0 <-> anchor 7
            {2, 3}, {4, 5},         // node 1 balanced between y=5 and y=55
            {6, 7}, {8, 9},         // node 2 balanced
            {10, 11}, {12, 13},     // node 3 balanced
            {14, 15}, {16, 17},     // node 4 balanced
            {18, 19}, {20, 21},     // node 5 balanced
            {22, 23}, {24, 25}},    // node 6 balanced
        /*pin2node=*/{
            0, 7,
            1, 8, 1, 9,
            2, 8, 2, 9,
            3, 8, 3, 9,
            4, 8, 4, 9,
            5, 8, 5, 9,
            6, 8, 6, 9},
        /*pox=*/std::vector<float>(26, 0.0f),
        /*poy=*/{
            node0_poy, 0.0f,
            5.0f, 0.0f, 5.0f, 0.0f,
            5.0f, 0.0f, 5.0f, 0.0f,
            5.0f, 0.0f, 5.0f, 0.0f,
            5.0f, 0.0f, 5.0f, 0.0f,
            5.0f, 0.0f, 5.0f, 0.0f,
            5.0f, 0.0f, 5.0f, 0.0f},
        /*xl=*/0.0, /*yl=*/0.0, /*xh=*/400.0, /*yh=*/400.0,
        /*sw=*/1.0, /*rh=*/10.0, /*bins=*/32, 32,
        row_fs, node_fs);
    // Cluster A nodes at x=100..104 on Row 0 (node 0) and Row 1 (nodes 1,2,3);
    // Cluster B nodes far away at x=300..304 on Row 30 (bin_size = 12.5 >= rh = 10).
    // Fixed anchors 8 (0, 5) and 9 (400, 355) make nodes 1..6 invariant in both x and y!
    auto init_pos = torch::tensor(
        {100.0f, 100.0f, 102.0f, 104.0f, 300.0f, 302.0f, 304.0f, 100.0f, 0.0f, 400.0f,
         0.0f,   10.0f,  10.0f,  10.0f,  300.0f, 300.0f, 300.0f, anchor_y, 5.0f, 355.0f},
        torch::kFloat32);
    ops::IndependentSetMatching ism(args, /*batch_size=*/16, /*set_size=*/4, /*max_iters=*/4, "concurrent");
    auto out = ism(init_pos.clone(), 1.0, nullptr);
    return std::make_tuple(out, ism.args.pin_offset_y.clone(), ism.args.node_is_fs.defined() ? ism.args.node_is_fs.clone() : torch::Tensor());
  };

  std::vector<uint8_t> alt_rows(40, 0);
  for (size_t r = 0; r < alt_rows.size(); ++r) alt_rows[r] = static_cast<uint8_t>(r % 2);
  // Node 0 on Row 0 (N=0), Nodes 1..3 on Row 1 (FS=1), Nodes 4..6 on Row 30 (N=0).
  const std::vector<uint8_t> init_nfs = {0, 1, 1, 1, 0, 0, 0};

  // Case A: node0_poy=1.0 on Row 0 (N), anchor_y=9.0 -> false gain unflipped (8->2), true FS is worse (8->10).
  {
    auto [out, poy, nfs] = run_ism_case(1.0f, 9.0f, alt_rows, init_nfs);
    check_near(out[10].item<float>(), 0.0, 1e-4, "ISM Case A rejects bogus N->FS move (node 0 stays on Row 0)");
    check_near(poy[0].item<float>(), 1.0, 1e-4, "ISM Case A pin_offset_y[0] stays 1.0");
    check(nfs[0].item<uint8_t>() == 0, "ISM Case A node_is_fs[0] stays 0");

    // Contrast: legacy empty row_is_fs takes the bogus move.
    auto [out_leg, poy_leg, nfs_leg] = run_ism_case(1.0f, 9.0f, {}, {});
    (void)poy_leg; (void)nfs_leg;
    check_near(out_leg[10].item<float>(), 10.0, 1e-4, "ISM legacy without row_is_fs takes unflipped move");
  }

  // Case B: node0_poy=9.0 on Row 0 (N), anchor_y=11.0 -> looks worse unflipped (2->8), true FS improves (2->0).
  {
    auto [out, poy, nfs] = run_ism_case(9.0f, 11.0f, alt_rows, init_nfs);
    check_near(out[10].item<float>(), 10.0, 1e-4, "ISM Case B accepts true FS-improving move (node 0 -> Row 1)");
    check_near(poy[0].item<float>(), 1.0, 1e-4, "ISM Case B flips pin_offset_y[0] -> 1.0");
    check(nfs[0].item<uint8_t>() == 1, "ISM Case B updates node_is_fs[0] -> 1");
  }
}

// -----------------------------------------------------------------------------
// Test 3: Real iDB DEF with alternating N/FS rows:
//   - MacroPlaceDB::init_db populates row_is_fs & node_is_fs from DEF/iDB
//   - Post-LG sync flips single-row odd-row cells, preserves even-row cells,
//     and NEVER flips multi-row cells or fixed macros
//   - MacroPlaceDB::apply -> iDB write_placement_back pin Y matches PinPos to 0 DBU
//   - DetailedPlaceTimingGuide evaluates post-flip coordinates accurately
//   - run_detailed_placement + [DP-CRIT-HOP]/[DP-CRIT-CHAIN] keep pin_offset_y &
//     node_is_fs exact on both accepted and rejected waves
// -----------------------------------------------------------------------------
const char* kTechLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
MANUFACTURINGGRID 0.005 ;

SITE core_site
  CLASS CORE ;
  SIZE 0.200 BY 1.400 ;
END core_site

LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  SPACING 0.100 ;
  RESISTANCE RPERSQ 0.5 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M1

LAYER V1
  TYPE CUT ;
END V1

LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  SPACING 0.100 ;
  RESISTANCE RPERSQ 0.4 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M2

LAYER V2
  TYPE CUT ;
END V2

LAYER M3
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  SPACING 0.100 ;
  RESISTANCE RPERSQ 0.3 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M3

END LIBRARY
)LEF";

// Strongly asymmetric vertical pin offsets inside single-row BUFX1 (height 1.400 um):
//   PIN A center y = 0.200 um (flipped FS -> 1.200 um)
//   PIN Y center y = 1.200 um (flipped FS -> 0.200 um)
// Plus DOUBLEH (double-row height 2.800 um, pin A at y=0.300, Y at y=2.500)
// and HARDMAC (CLASS BLOCK fixed macro, height 4.200 um, pin A at y=0.500, Y at y=3.700).
const char* kCellLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;

MACRO BUFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  FOREIGN BUFX1 0 0 ;
  SIZE 0.400 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.150 0.150 0.250 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.250 1.150 0.350 1.250 ;
    END
  END Y
END BUFX1

MACRO DOUBLEH
  CLASS CORE ;
  ORIGIN 0 0 ;
  FOREIGN DOUBLEH 0 0 ;
  SIZE 0.800 BY 2.800 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.250 0.150 0.350 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.650 2.450 0.750 2.550 ;
    END
  END Y
END DOUBLEH

MACRO HARDMAC
  CLASS BLOCK ;
  ORIGIN 0 0 ;
  FOREIGN HARDMAC 0 0 ;
  SIZE 2.000 BY 4.200 ;
  SYMMETRY X Y ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.100 0.450 0.300 0.550 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 1.700 3.650 1.900 3.750 ;
    END
  END Y
END HARDMAC

MACRO DFFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  FOREIGN DFFX1 0 0 ;
  SIZE 1.000 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN CK
    DIRECTION INPUT ;
    USE CLOCK ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.150 0.150 0.250 ;
    END
  END CK
  PIN D
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 1.150 0.150 1.250 ;
    END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.850 0.150 0.950 0.250 ;
    END
  END Q
END DFFX1

END LIBRARY
)LEF";

const char* kLib = R"LIB(library (row_parity_test_lib) {
  delay_model : table_lookup;
  time_unit : "1ps";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, pf);
  leakage_power_unit : "1nW";
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 0.7;
  slew_lower_threshold_pct_rise : 20.0;
  slew_upper_threshold_pct_rise : 80.0;
  slew_lower_threshold_pct_fall : 20.0;
  slew_upper_threshold_pct_fall : 80.0;
  input_threshold_pct_rise : 50.0;
  input_threshold_pct_fall : 50.0;
  output_threshold_pct_rise : 50.0;
  output_threshold_pct_fall : 50.0;

  lu_table_template (lut_2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("10.0, 100.0");
    index_2 ("0.001, 0.050");
  }
  lu_table_template (check_2x2) {
    variable_1 : related_pin_transition;
    variable_2 : constrained_pin_transition;
    index_1 ("10.0, 100.0");
    index_2 ("10.0, 100.0");
  }

  cell (BUFX1) {
    area : 0.56;
    cell_footprint : "buf";
    cell_leakage_power : 1.0;
    pin (A) { direction : input; capacitance : 0.004; max_transition : 500.0; }
    pin (Y) {
      direction : output; function : "A"; max_capacitance : 0.500; max_transition : 500.0;
      timing () {
        related_pin : "A"; timing_sense : positive_unate; timing_type : combinational;
        cell_rise (lut_2x2) { values ("15.0, 45.0", "25.0, 75.0"); }
        cell_fall (lut_2x2) { values ("14.0, 44.0", "24.0, 74.0"); }
        rise_transition (lut_2x2) { values ("12.0, 35.0", "20.0, 55.0"); }
        fall_transition (lut_2x2) { values ("11.0, 34.0", "19.0, 52.0"); }
      }
    }
  }
  cell (DOUBLEH) {
    area : 2.24;
    cell_footprint : "dbl";
    cell_leakage_power : 2.0;
    pin (A) { direction : input; capacitance : 0.004; max_transition : 500.0; }
    pin (Y) {
      direction : output; function : "A"; max_capacitance : 0.500; max_transition : 500.0;
      timing () {
        related_pin : "A"; timing_sense : positive_unate; timing_type : combinational;
        cell_rise (lut_2x2) { values ("15.0, 45.0", "25.0, 75.0"); }
        cell_fall (lut_2x2) { values ("14.0, 44.0", "24.0, 74.0"); }
        rise_transition (lut_2x2) { values ("12.0, 35.0", "20.0, 55.0"); }
        fall_transition (lut_2x2) { values ("11.0, 34.0", "19.0, 52.0"); }
      }
    }
  }
  cell (HARDMAC) {
    area : 8.40;
    cell_footprint : "mac";
    cell_leakage_power : 5.0;
    pin (A) { direction : input; capacitance : 0.004; max_transition : 500.0; }
    pin (Y) {
      direction : output; function : "A"; max_capacitance : 0.500; max_transition : 500.0;
      timing () {
        related_pin : "A"; timing_sense : positive_unate; timing_type : combinational;
        cell_rise (lut_2x2) { values ("15.0, 45.0", "25.0, 75.0"); }
        cell_fall (lut_2x2) { values ("14.0, 44.0", "24.0, 74.0"); }
        rise_transition (lut_2x2) { values ("12.0, 35.0", "20.0, 55.0"); }
        fall_transition (lut_2x2) { values ("11.0, 34.0", "19.0, 52.0"); }
      }
    }
  }
  cell (DFFX1) {
    area : 1.40;
    cell_footprint : "dff";
    cell_leakage_power : 3.0;
    ff (IQ, IQN) { next_state : "D"; clocked_on : "CK"; }
    pin (CK) { direction : input; clock : true; capacitance : 0.003; max_transition : 500.0; }
    pin (D) {
      direction : input; capacitance : 0.002; max_transition : 500.0;
      timing () {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint (check_2x2) { values ("10.0, 15.0", "12.0, 18.0"); }
        fall_constraint (check_2x2) { values ("10.0, 15.0", "12.0, 18.0"); }
      }
    }
    pin (Q) {
      direction : output; function : "IQ"; max_capacitance : 0.500; max_transition : 500.0;
      timing () {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise (lut_2x2) { values ("20.0, 40.0", "30.0, 60.0"); }
        cell_fall (lut_2x2) { values ("19.0, 39.0", "29.0, 59.0"); }
        rise_transition (lut_2x2) { values ("12.0, 28.0", "18.0, 42.0"); }
        fall_transition (lut_2x2) { values ("11.0, 27.0", "17.0, 40.0"); }
      }
    }
  }
}
)LIB";

std::string make_alternating_row_def() {
  std::string def = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN row_parity_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 28000 ) ;

)DEF";
  // 20 alternating rows: ROW_0 (y=0, N), ROW_1 (y=1400, FS), ..., ROW_19 (y=26600, FS)
  for (int r = 0; r < 20; ++r) {
    const int y = r * 1400;
    const char* ori = (r % 2 == 0) ? "N" : "FS";
    def += "ROW ROW_" + std::to_string(r) + " core_site 0 " + std::to_string(y) + " "
         + ori + " DO 100 BY 1 STEP 200 0 ;\n";
  }
  // Components:
  //   u_ff0   : launch FF fixed on Row 18 (y=25200, N)
  //   u_odd   : single-row BUFX1 starting in N orientation near Row 1 (y=1300 -> LG snaps to Row 1 FS!)
  //   u_even  : single-row BUFX1 starting in N orientation near Row 2 (y=2750 -> LG snaps to Row 2 N!)
  //   u_c0    : single-row BUFX1 starting on Row 0 (N) — chain cell 0 far from Row 18 anchors (>10 rows!)
  //   u_c1    : single-row BUFX1 starting on Row 1 (FS) — chain cell 1 far from Row 18 anchors (>10 rows!)
  //   u_ff1   : capture FF fixed on Row 18 (y=25200, N)
  //   u_dbl   : double-row DOUBLEH starting in N on Row 4 (y=5600) — must NEVER flip
  //   u_mac   : fixed HARDMAC block on Row 8..10 (y=11200) in N — must NEVER flip
  def += R"DEF(
COMPONENTS 8 ;
- u_ff0 DFFX1 + FIXED ( 2000 25200 ) N ;
- u_odd BUFX1 + PLACED ( 2000 1300 ) N ;
- u_even BUFX1 + PLACED ( 4000 2750 ) N ;
- u_c0 BUFX1 + PLACED ( 6000 0 ) N ;
- u_c1 BUFX1 + PLACED ( 8000 1400 ) FS ;
- u_ff1 DFFX1 + FIXED ( 10000 25200 ) N ;
- u_dbl DOUBLEH + PLACED ( 12000 5600 ) N ;
- u_mac HARDMAC + FIXED ( 14000 11200 ) N ;
END COMPONENTS

PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( -50 -50 ) ( 50 50 ) + FIXED ( 0 25200 ) N ;
- in0 + NET in0 + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( -50 -50 ) ( 50 50 ) + FIXED ( 0 25200 ) N ;
- out0 + NET out0 + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( -50 -50 ) ( 50 50 ) + FIXED ( 20000 25200 ) N ;
END PINS

NETS 9 ;
- clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) ;
- in0 ( PIN in0 ) ( u_ff0 D ) ;
- n0 ( u_ff0 Q ) ( u_odd A ) ;
- n1 ( u_odd Y ) ( u_even A ) ;
- n2 ( u_even Y ) ( u_c0 A ) ;
- n3 ( u_c0 Y ) ( u_c1 A ) ;
- n4 ( u_c1 Y ) ( u_dbl A ) ;
- n5 ( u_dbl Y ) ( u_mac A ) ;
- out0 ( u_mac Y ) ( u_ff1 D ) ( PIN out0 ) ;
END NETS

END DESIGN
)DEF";
  return def;
}

const char* kSdc = R"SDC(
create_clock -name core_clk -period 40.0 [get_ports clk]
set_input_delay 5.0 -clock core_clk [get_ports in0]
set_output_delay 5.0 -clock core_clk [get_ports out0]
)SDC";

void verify_pin_parity_matches_pos(const MacroPlaceDB& placedb,
                                   const PlaceDataCollection& data,
                                   const torch::Tensor& pos,
                                   const std::vector<float>& upright_poy_by_pin,
                                   const std::string& context) {
  const auto pos_cpu = pos.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const auto poy_cpu = data.geom.pin_offset_y.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const auto sy_cpu = data.geom.node_size_y.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const auto nfs_cpu = data.geom.node_is_fs.detach().to(torch::kCPU, torch::kUInt8).contiguous();
  const int64_t nn = placedb.num_nodes();
  const int64_t nm = placedb.num_movable_nodes();
  const double* py = pos_cpu.data_ptr<double>() + nn;
  const double* poy = poy_cpu.data_ptr<double>();
  const double* sy = sy_cpu.data_ptr<double>();
  const uint8_t* nfs = nfs_cpu.data_ptr<uint8_t>();

  for (int64_t u = 0; u < placedb.num_physical_nodes; ++u) {
    const bool single_row_mov =
        (u < nm)
        && !(static_cast<size_t>(u) < placedb.movable_macro_mask.size() && placedb.movable_macro_mask[u])
        && !(static_cast<size_t>(u) < placedb.node_is_hard_macro.size() && placedb.node_is_hard_macro[u])
        && std::abs(sy[u] - placedb.row_height) <= 1e-3 * placedb.row_height;
    uint8_t exp_fs = 0;
    if (single_row_mov) {
      const int64_t r = std::clamp<int64_t>(
          static_cast<int64_t>(std::llround((py[u] - placedb.yl) / placedb.row_height)),
          0, static_cast<int64_t>(placedb.row_is_fs.size()) - 1);
      exp_fs = placedb.row_is_fs[static_cast<size_t>(r)];
      check(nfs[u] == exp_fs, context + ": node_is_fs mismatch for " + placedb.node_names[u]);
    }
    for (int32_t p : placedb.node2pin_map[static_cast<size_t>(u)]) {
      const double exp_poy = (single_row_mov && exp_fs == 1)
                                 ? (sy[u] - static_cast<double>(upright_poy_by_pin[static_cast<size_t>(p)]))
                                 : static_cast<double>(upright_poy_by_pin[static_cast<size_t>(p)]);
      check_near(poy[p], exp_poy, 1e-3,
                 context + ": pin_offset_y mismatch for pin " + placedb.pin_names[static_cast<size_t>(p)]);
    }
  }
}

void test_sdk_row_origins(const fs::path& work_dir) {
  const auto tech_path = work_dir / "row_origins_tech.lef";
  const auto cell_path = work_dir / "row_origins_cells.lef";
  const auto def_path = work_dir / "row_origins.def";
  std::string tech = kTechLef;
  tech.replace(tech.find("1.400"), 5, "1.000");
  write_text(tech_path, tech);
  write_text(cell_path, R"LEF(VERSION 5.8 ;
MACRO ROWCELL
  CLASS CORE ;
  SIZE 0.200 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
      RECT 0.050 0.150 0.150 0.250 ;
    END
  END A
END ROWCELL
END LIBRARY
)LEF");
  for (bool vertical : {false, true}) {
    std::string def = R"DEF(VERSION 5.8 ;
DESIGN row_origins ;
UNITS DISTANCE MICRONS 1000 ;
)DEF";
    def += vertical ? R"DEF(DIEAREA ( 0 0 ) ( 2000 4000 ) ;
ROW R_BOT core_site 0 0 N DO 10 BY 1 STEP 200 0 ;
ROW R_VERT core_site 0 1000 FS DO 1 BY 2 STEP 0 1000 ;
ROW R_TOP core_site 0 3000 N DO 10 BY 1 STEP 200 0 ;
)DEF" : R"DEF(DIEAREA ( 0 0 ) ( 2000 2000 ) ;
ROW R0 core_site 0 0 N DO 10 BY 1 STEP 200 0 ;
ROW R1 core_site 0 1000 FS ;
)DEF";
    def += R"DEF(COMPONENTS 1 ;
- u0 ROWCELL + PLACED ( 0 0 ) FS ;
END COMPONENTS
PINS 1 ;
- in0 + NET in0 + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( -50 -50 ) ( 50 50 ) + FIXED ( 0 500 ) N ;
END PINS
NETS 1 ;
- in0 ( PIN in0 ) ( u0 A ) ;
END NETS
END DESIGN
)DEF";
    write_text(def_path, def);
    check(ecc_placeopt_native::initConfig({}) && ecc_placeopt_native::initTechLef(tech_path) &&
              ecc_placeopt_native::initLef({cell_path}) && ecc_placeopt_native::readDef(def_path),
          "SDK row-origin fixture load");
    auto snap = ecc_placeopt_native::queryRoutingResourceSnapshot();
    check(snap.rows.size() == (vertical ? 3u : 2u), "expected DEF row origins");
    auto db = ecc_placeopt_native::buildPlaceDB({});
    auto cfg = parse_placeopt_config_json({{"place_io_engine", "ecc"}, {"with_sta", 0},
                                          {"global_place_flag", 0}, {"enable_fillers", 0}});
    MacroPlaceDB placedb;
    placedb.init_db(cfg, db);
    if (!vertical) {
      check(snap.rows[1].num_x == -1 && snap.rows[1].num_y == -1, "implicit single-site counts");
      check(placedb.row_is_fs == std::vector<uint8_t>{0, 1}, "implicit single-site row parity");
      for (int invalid : {0, -2}) {
        snap.rows[1].num_x = invalid;
        check(MacroPlaceDB::validated_row_parity(db, snap).empty(), "invalid horizontal count");
        snap.rows[1].num_x = -1;
        snap.rows[1].num_y = invalid;
        check(MacroPlaceDB::validated_row_parity(db, snap).empty(), "invalid vertical count");
        snap.rows[1].num_y = -1;
      }
    } else {
      check(placedb.num_movable_nodes() == 1 && placedb.node_is_fs[0] == 1,
            "vertical fixture starts with one flipped cell");
      std::vector<float> x{0.0f}, y{2000.0f};
      ecc_placeopt_native::writePlacementBack(x, y);
      const auto written = ecc_placeopt_native::buildPlaceDB({});
      const auto u = find_index(written.node_names, "u0");
      const auto& orient = written.node_orient.at(u);
      check(written.node_y.at(u) == 2000 && (orient == "N" || orient == "N_R0" || orient == "R0"),
            "SDK writeback must select the next N origin inside a vertical FS array");
      check(placedb.row_is_fs == std::vector<uint8_t>{0, 1, 0, 0} &&
                placedb.row_is_fs[2] == MacroPlaceDB::is_vertical_flip_orient(orient),
            "second repeated site parity must match SDK writeback");
    }
    ecc_placeopt_native::resetData();
  }
}

void test_sdk_row_bounds(const fs::path& work_dir) {
  const auto def_path = work_dir / "row_shapes.def";
  auto def = make_alternating_row_def();
  const auto first = def.find("ROW ROW_1 ");
  def.replace(first, def.find("ROW ROW_9 ") - first, R"DEF(ROW single core_site 0 1400 FS DO 1 BY 1 STEP 200 0 ;
ROW west core_site 0 2800 W DO 1 BY 1 STEP 1400 0 ;
ROW east core_site 0 4200 E DO 1 BY 1 STEP 1400 0 ;
ROW fw core_site 0 5600 FW DO 1 BY 1 STEP 1400 0 ;
ROW fe core_site 0 7000 FE DO 1 BY 1 STEP 1400 0 ;
ROW vertical core_site 0 8400 FS DO 1 BY 3 STEP 0 1400 ;
)DEF");
  write_text(def_path, def);
  check(ecc_placeopt_native::initConfig({}) &&
            ecc_placeopt_native::initTechLef(work_dir / "tech.lef") &&
            ecc_placeopt_native::initLef({work_dir / "cells.lef"}) &&
            ecc_placeopt_native::readDef(def_path), "SDK row-shape fixture load");
  auto db = ecc_placeopt_native::buildPlaceDB({});
  auto snap = ecc_placeopt_native::queryRoutingResourceSnapshot();
  const auto parity = MacroPlaceDB::validated_row_parity(db, snap);
  check(parity.size() == 20 && parity[1] == 1 && parity[2] == 0 && parity[3] == 0 &&
            parity[4] == 0 && parity[5] == 0 && parity[6] == 1 && parity[7] == 1 &&
            parity[8] == 1, "SDK single-site, W/E/FW/FE and vertical FS rows");
  check(snap.rows[1].num_x == 1 && snap.rows[1].num_y == 1, "single-site fixture");
  db.site_width += 10;
  db.rows[1][2] += 10;
  check(MacroPlaceDB::validated_row_parity(db, snap).empty(), "stale single-site dimensions with matching origin");
  db.site_width -= 10;
  check(MacroPlaceDB::validated_row_parity(db, snap).empty(), "stale upper bound with correct site width");
  db.rows[1][2] -= 10;
  for (int invalid : {-1, 8}) {
    snap.rows[1].orient_def = invalid;
    check(MacroPlaceDB::validated_row_parity(db, snap).empty(), "unknown DEF orientation must disable row parity");
  }
  ecc_placeopt_native::resetData();
}

void test_idb_post_lg_dp_timing_and_roundtrip() {
  const fs::path work_dir =
      fs::temp_directory_path() / ("ecc_placeopt_row_parity_" + std::to_string(::getpid()));
  fs::remove_all(work_dir);
  fs::create_directories(work_dir);

  try {
    const fs::path tech_lef = work_dir / "tech.lef";
    const fs::path cell_lef = work_dir / "cells.lef";
    const fs::path lib_path = work_dir / "cells.lib";
    const fs::path def_path = work_dir / "design.def";
    const fs::path sdc_path = work_dir / "design.sdc";
    write_text(tech_lef, kTechLef);
    write_text(cell_lef, kCellLef);
    write_text(lib_path, kLib);
    write_text(def_path, make_alternating_row_def());
    write_text(sdc_path, kSdc);
    test_sdk_row_origins(work_dir);
    test_sdk_row_bounds(work_dir);

    check(ecc_placeopt_native::initConfig({}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef failed");
    check(ecc_placeopt_native::initLef({cell_lef}), "initLef failed");
    check(ecc_placeopt_native::readDef(def_path), "readDef failed");

    python_interface::PlaceDB rawdb = ecc_placeopt_native::buildPlaceDB({});
    ecc_placeopt_native::PlaceTimingInputs timing_in;
    timing_in.lib_paths = {lib_path};
    timing_in.sdc_path = sdc_path;
    timing_in.work_dir = work_dir / "sta_work";
    timing_in.timing_mode = "complete";
    ecc_placeopt_native::preparePlaceTiming(timing_in);
    const python_interface::PlaceDBTiming t_export = ecc_placeopt_native::buildPlaceDBTiming(rawdb, false);

    PlaceOptConfig cfg = parse_placeopt_config_json(
        {{"place_io_engine", "ecc"},
         {"dtype", "float32"},
         {"with_sta", 1},
         {"global_place_flag", 0},
         {"legalize_flag", 1},
         {"detailed_place_flag", 0},
         {"enable_fillers", 0},
         {"skip_legalize_if_legal_flag", 0},
         {"detailed_place_timing_weight_flag", 1},
         {"detailed_place_timing_weight_mode", "star_tdp"},
         {"exact_egr_rc_calibration", 0},
         {"num_bins_x", 16},
         {"num_bins_y", 16},
         {"target_density", 0.9}});

    MacroPlaceDB placedb;
    placedb.init_db(cfg, rawdb, &t_export);

    // 1. Verify row_is_fs and initial node_is_fs extracted from iDB/DEF.
    check(placedb.row_is_fs.size() == 20, "expected 20 alternating rows in row_is_fs");
    for (size_t r = 0; r < placedb.row_is_fs.size(); ++r) {
      check(placedb.row_is_fs[r] == static_cast<uint8_t>(r % 2), "row_is_fs alternation matches DEF N/FS");
    }
    const int u_odd_id = find_index(placedb.node_names, "u_odd");
    const int u_even_id = find_index(placedb.node_names, "u_even");
    const int u_c0_id = find_index(placedb.node_names, "u_c0");
    const int u_c1_id = find_index(placedb.node_names, "u_c1");
    const int u_dbl_id = find_index(placedb.node_names, "u_dbl");
    const int u_mac_id = find_index(placedb.node_names, "u_mac");
    check(placedb.node_is_fs[u_odd_id] == 0, "u_odd starts N (node_is_fs=0)");
    check(placedb.node_is_fs[u_even_id] == 0, "u_even starts N (node_is_fs=0)");
    check(placedb.node_is_fs[u_c0_id] == 0, "u_c0 starts N (node_is_fs=0)");
    check(placedb.node_is_fs[u_c1_id] == 1, "u_c1 starts FS (node_is_fs=1)");

    // Record true upright (N) scaled pin_offset_y for every pin as ground truth.
    std::vector<float> upright_poy = placedb.pin_offset_y;
    for (int64_t u = 0; u < placedb.num_movable_nodes(); ++u) {
      if (placedb.node_is_fs[u] == 1 && std::abs(placedb.node_size_y[u] - placedb.row_height) <= 1e-3 * placedb.row_height) {
        for (int32_t p : placedb.node2pin_map[static_cast<size_t>(u)]) {
          upright_poy[static_cast<size_t>(p)] = placedb.node_size_y[u] - upright_poy[static_cast<size_t>(p)];
        }
      }
    }

    // 2. Run PlacementLegalizer (LG only) and verify post-LG row-parity sync!
    PlacementLegalizer leg(cfg, placedb);
    auto res = leg.run(cfg, placedb, /*apply_to_placedb=*/true);
    check(res.legal, "PlacementLegalizer produced legal placement");

    const auto post_lg_pos = leg.pos.detach().clone();
    const int64_t nn = placedb.num_nodes();
    const double u_odd_y = post_lg_pos[nn + u_odd_id].item<double>();
    const int64_t u_odd_row = static_cast<int64_t>(std::llround((u_odd_y - placedb.yl) / placedb.row_height));
    check(u_odd_row == 1, "u_odd snapped to Row 1 (FS)");
    check(leg.data_collections->geom.node_is_fs[u_odd_id].item<uint8_t>() == 1,
          "post-LG sync updated u_odd node_is_fs -> 1");
    check(placedb.node_is_fs[u_odd_id] == 1, "post-LG sync updated placedb.node_is_fs[u_odd] -> 1");

    const double u_even_y = post_lg_pos[nn + u_even_id].item<double>();
    const int64_t u_even_row = static_cast<int64_t>(std::llround((u_even_y - placedb.yl) / placedb.row_height));
    check(u_even_row == 2, "u_even snapped to Row 2 (N)");
    check(leg.data_collections->geom.node_is_fs[u_even_id].item<uint8_t>() == 0,
          "u_even stays unflipped on Row 2 (N)");

    // Verify ALL pins (single-row flipped + even-row + multi-row DOUBLEH + fixed HARDMAC).
    verify_pin_parity_matches_pos(placedb, *leg.data_collections, post_lg_pos, upright_poy, "post-LG");
    // Explicitly check multi-row u_dbl & fixed u_mac pins did NOT flip.
    for (int32_t p : placedb.node2pin_map[static_cast<size_t>(u_dbl_id)]) {
      check_near(leg.data_collections->geom.pin_offset_y[p].item<double>(), upright_poy[p], 1e-4,
                 "multi-row DOUBLEH pin_offset_y untouched");
    }
    for (int32_t p : placedb.node2pin_map[static_cast<size_t>(u_mac_id)]) {
      check_near(leg.data_collections->geom.pin_offset_y[p].item<double>(), upright_poy[p], 1e-4,
                 "fixed macro HARDMAC pin_offset_y untouched");
    }

    // 3. Round-trip proof: compare ecc-placeopt PinPos Y (in DBU) against iDB post-write_placement_back!
    const auto pin_pos_t = (*leg.op_collections.pin_pos_op)(post_lg_pos).detach().to(torch::kCPU, torch::kFloat64);
    const int64_t np = placedb.num_pins();
    const double inv_sf = 1.0 / cfg.geometry.scale_factor;
    const double sy_shift = cfg.geometry.shift_factor[1];
    python_interface::PlaceDB reexported = ecc_placeopt_native::buildPlaceDB({});
    for (int32_t p = 0; p < np; ++p) {
      const int32_t node = placedb.pin2node_map[static_cast<size_t>(p)];
      if (node < 0 || node >= placedb.num_physical_nodes) continue;
      const double po_abs_y_dbu = pin_pos_t[np + p].item<double>() * inv_sf + sy_shift;
      const int re_pin = find_index(reexported.pin_names, placedb.pin_names[static_cast<size_t>(p)]);
      const int re_node = reexported.pin2node_map[static_cast<size_t>(re_pin)];
      const double idb_abs_y_dbu =
          static_cast<double>(reexported.node_y[static_cast<size_t>(re_node)])
          + static_cast<double>(reexported.pin_offset_y[static_cast<size_t>(re_pin)]);
      check_near(po_abs_y_dbu, idb_abs_y_dbu, 1.0,
                 "PinPos vs iDB write_placement_back Y parity for pin " + placedb.pin_names[static_cast<size_t>(p)]);
    }

    // 4. DetailedPlaceTimingGuide sync check: move u_odd manually to Row 0 (N) and invoke
    //    evaluate_detailed_place_guidance directly; verify PinPos/TimingGeometry/pin_offset_y sync!
    const auto stage = GlobalPlaceStageConfig{};
    PlaceObj dp_model(0.0, cfg, placedb, *leg.data_collections, leg.op_collections, stage);
    auto moved_pos = post_lg_pos.clone();
    moved_pos[nn + u_odd_id] = static_cast<float>(placedb.yl);  // Move u_odd from Row 1 (FS) -> Row 0 (N)
    auto [g_direct, summary_direct] = flows::evaluate_detailed_place_guidance(
        &dp_model, cfg, placedb, *leg.data_collections, leg.op_collections, moved_pos, "unit_direct_check", {});
    check(g_direct.has_value() && summary_direct.status == "active", "DetailedPlaceTimingGuide active");
    verify_pin_parity_matches_pos(placedb, *leg.data_collections, moved_pos, upright_poy, "DetailedPlaceTimingGuide(Row0)");
    // Move u_odd back to Row 1 (FS) and verify DetailedPlaceTimingGuide flips it back!
    auto [g_back, summary_back] = flows::evaluate_detailed_place_guidance(
        &dp_model, cfg, placedb, *leg.data_collections, leg.op_collections, post_lg_pos, "unit_back_check", {});
    check(g_back.has_value() && summary_back.status == "active", "DetailedPlaceTimingGuide active on restore");
    verify_pin_parity_matches_pos(placedb, *leg.data_collections, post_lg_pos, upright_poy, "DetailedPlaceTimingGuide(Row1)");

    // 5. Full run_detailed_placement including [DP-CRIT-HOP] and [DP-CRIT-CHAIN] waves:
    //    Enable exact_egr_rc_calibration in a copy of cfg (with spy guidance_fn wrapping
    //    evaluate_detailed_place_guidance) so [DP-CRIT-HOP] and [DP-CRIT-CHAIN] run!
    PlaceOptConfig dp_cfg = cfg;
    dp_cfg.gp.detailed_place_flag = true;
    dp_cfg.gp.detailed_place_iters = 1;
    dp_cfg.timing.star.exact_egr_rc_calibration = true;
    int64_t guidance_calls = 0;
    int64_t crit_hop_wave_calls = 0;
    int64_t crit_chain_wave_calls = 0;
    flows::DetailedPlaceGuidanceFn spy_guidance = [&](const torch::Tensor& cur_pos,
                                                      const std::string& stage_label)
        -> std::optional<ops::DetailedPlaceGuidance> {
      ++guidance_calls;
      if (stage_label == "post_crit_hop_wave") ++crit_hop_wave_calls;
      if (stage_label == "post_crit_chain_wave") ++crit_chain_wave_calls;
      // Verify pin_offset_y & node_is_fs are ALREADY synced to cur_pos on wave verification calls!
      if (stage_label == "post_crit_hop_wave" || stage_label == "post_crit_chain_wave") {
        verify_pin_parity_matches_pos(placedb, *leg.data_collections, cur_pos, upright_poy,
                                      "pre-guidance " + stage_label);
      }
      auto [g, _s] = flows::evaluate_detailed_place_guidance(
          &dp_model, cfg, placedb, *leg.data_collections, leg.op_collections, cur_pos, stage_label, {});
      verify_pin_parity_matches_pos(placedb, *leg.data_collections, cur_pos, upright_poy,
                                    "post-guidance " + stage_label);
      return g;
    };

    auto dp_pos = run_detailed_placement(
        dp_cfg, placedb, *leg.data_collections, *leg.legality_check_op, post_lg_pos.clone(), spy_guidance);
    check((*leg.legality_check_op)(dp_pos), "DP output is legal");
    check(guidance_calls >= 3, "spy_guidance exercised across DP stages");
    check(crit_hop_wave_calls > 0 || crit_chain_wave_calls > 0,
          "exercised [DP-CRIT-HOP] or [DP-CRIT-CHAIN] waves on >10-row critical path");
    // Final pin_offset_y and node_is_fs MUST match final returned dp_pos even if waves were rejected/rolled back!
    verify_pin_parity_matches_pos(placedb, *leg.data_collections, dp_pos, upright_poy, "post-DP final");

    // 6. Explicitly force wave REJECTION in [DP-CRIT-HOP] (starting from post_lg_pos where u_odd/u_c0/u_c1
    //    have >10-row hops) and prove pin_offset_y & node_is_fs roll back with zero corruption!
    int64_t forced_rej_waves = 0;
    flows::DetailedPlaceGuidanceFn reject_wave_guidance = [&](const torch::Tensor& cur_pos,
                                                              const std::string& stage_label)
        -> std::optional<ops::DetailedPlaceGuidance> {
      // Evaluate with original cfg (so WNS is computed cleanly), then check sync on EVERY call.
      if (stage_label == "post_crit_hop_wave" || stage_label == "post_crit_chain_wave") {
        ++forced_rej_waves;
        verify_pin_parity_matches_pos(placedb, *leg.data_collections, cur_pos, upright_poy,
                                      "forced-reject probe " + stage_label);
        // Evaluate on worst-case stretched pos (post_lg_pos) so post_t never beats cur_wns -> wave REJECTED!
        auto [g, _s] = flows::evaluate_detailed_place_guidance(
            &dp_model, cfg, placedb, *leg.data_collections, leg.op_collections, post_lg_pos, stage_label, {});
        return g;
      }
      auto [g, _s] = flows::evaluate_detailed_place_guidance(
          &dp_model, cfg, placedb, *leg.data_collections, leg.op_collections, cur_pos, stage_label, {});
      verify_pin_parity_matches_pos(placedb, *leg.data_collections, cur_pos, upright_poy,
                                    "forced-reject base " + stage_label);
      return g;
    };
    auto dp_pos_rej = run_detailed_placement(
        dp_cfg, placedb, *leg.data_collections, *leg.legality_check_op, post_lg_pos.clone(), reject_wave_guidance);
    check(forced_rej_waves > 0, "forced-reject test exercised at least one rejected crit wave");
    verify_pin_parity_matches_pos(placedb, *leg.data_collections, dp_pos_rej, upright_poy,
                                  "post-DP after forced wave rejections");
  } catch (...) {
    fs::remove_all(work_dir);
    throw;
  }
  fs::remove_all(work_dir);
}

}  // namespace

int main() {
  test_global_swap_row_parity();
  test_ism_row_parity();
  test_idb_post_lg_dp_timing_and_roundtrip();
  std::cout << "test_row_parity_pin_flip PASSED\n";
  return 0;
}
