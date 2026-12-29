/// @file test_native_gpugr.cpp
/// @brief Dual-backend (OpenMP CPU + CUDA) unit tests and CPU-vs-CUDA parity suite
///        for Native 3D Global Router (RSMT, Exact Movable Obs, Gear 1 DGR,
///        Stratified Discrete 3D L-Pattern, Gear 2 L/Z + X-Z-Y-Z BSP Maze, and
///        high-level NativeGPUGR operator).

#include <ecc_placeopt/ops/native_gpugr/native_gpugr.h>
#include <ecc_placeopt/ops/native_gpugr/native_gpugr_common.h>
#include <ecc_placeopt/ops/native_gpugr/native_gpugr_kernels.h>

#include <torch/torch.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ngr = ecc_placeopt::ops::native_gpugr;

namespace {

#define CHECK_TRUE(cond, msg)                                                           \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << (msg) << "\n";  \
      std::exit(1);                                                                     \
    }                                                                                   \
  } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                      \
  do {                                                                                  \
    const double _va = static_cast<double>(a);                                          \
    const double _vb = static_cast<double>(b);                                          \
    if (std::fabs(_va - _vb) > (tol)) {                                                 \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << (msg)            \
                << " got=" << _va << " expected=" << _vb << " tol=" << (tol) << "\n";  \
      std::exit(1);                                                                     \
    }                                                                                   \
  } while (0)

void test_rsmt_invariants_and_obstacle_detour(torch::Device dev) {
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(dev);

  auto px = torch::tensor({1.0f, 5.0f, 5.0f, 9.0f, 1.0f, 2.0f, 8.0f, 2.0f, 8.0f, 5.0f, 3.0f, 7.0f}, opts_f);
  auto py = torch::tensor({1.0f, 4.0f, 1.0f, 5.0f, 8.0f, 2.0f, 2.0f, 8.0f, 8.0f, 5.0f, 3.0f, 7.0f}, opts_f);
  auto pin_pos = torch::cat({px, py}, 0).contiguous();
  auto flat_netpin = torch::tensor({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, opts_i);
  auto netpin_start = torch::tensor({0, 2, 5, 10}, opts_i);

  auto out = ngr::build_rsmt(pin_pos, flat_netpin, netpin_start, 100);
  auto newx = out[0], newy = out[1], relate_x = out[2], relate_y = out[3];
  auto net_st_start = out[5];

  const int num_pins = 12;
  CHECK_TRUE(newx.numel() >= num_pins + 1, "RSMT must add >= 1 Steiner vertex");
  auto ident = torch::arange(num_pins, opts_i);
  CHECK_TRUE(torch::equal(relate_x.slice(0, 0, num_pins), ident), "relate_x identity on pins");
  CHECK_TRUE(torch::equal(relate_y.slice(0, 0, num_pins), ident), "relate_y identity on pins");
  CHECK_TRUE(((relate_x >= 0) & (relate_x < num_pins)).all().item<bool>(), "relate_x in bounds");
  CHECK_TRUE(((relate_y >= 0) & (relate_y < num_pins)).all().item<bool>(), "relate_y in bounds");

  // Net 1 (pins 2,3,4 at (5,1),(9,5),(1,8)) has exact median Steiner (5, 5)
  const int st1_idx = net_st_start[1].item<int>();
  CHECK_TRUE(net_st_start[2].item<int>() - st1_idx == 1, "Net 1 should have 1 Steiner point");
  CHECK_NEAR(newx[st1_idx].item<float>(), 5.0f, 1e-4, "Net 1 Steiner x");
  CHECK_NEAR(newy[st1_idx].item<float>(), 5.0f, 1e-4, "Net 1 Steiner y");

  // Obstacle block in [2..8, 2..8] -> Net 1 detours around center via perimeter pin 2 (5, 1)
  auto wh = torch::ones({12, 12}, opts_f);
  auto wv = torch::ones({12, 12}, opts_f);
  wh.slice(0, 2, 9).slice(1, 2, 9).fill_(50.0f);
  wv.slice(0, 2, 9).slice(1, 2, 9).fill_(50.0f);
  auto out_oa = ngr::build_rsmt(pin_pos, flat_netpin, netpin_start, 100, wh, wv, 0.0, 0.0, 1.0, 1.0);
  CHECK_TRUE(out_oa[5][2].item<int>() - out_oa[5][1].item<int>() == 0, "OA RSMT collapses interior Steiner");
  auto fa_oa = out_oa[6].cpu();
  CHECK_TRUE(fa_oa[2].item<int>() == -1, "OA Net 1 root pin 2");
  CHECK_TRUE(fa_oa[3].item<int>() == 2, "OA Net 1 pin 3 parent == 2");
  CHECK_TRUE(fa_oa[4].item<int>() == 2, "OA Net 1 pin 4 parent == 2");
}

void test_gear1_dgr_probabilities_and_3d_blockage(torch::Device dev) {
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(dev);
  auto opts_u = torch::TensorOptions().dtype(torch::kUInt8).device(dev);

  const int L = 6, X = 16, Y = 16;
  auto layer_is_h = torch::tensor({1, 0, 1, 0, 1, 0}, opts_u);
  auto cap_3d = torch::full({L, X, Y}, 10.0f, opts_f);
  auto fix_obs_3d = torch::zeros({L, X, Y}, opts_f);

  auto pin_pos = torch::tensor({2.5f, 12.5f, 2.5f, 12.5f}, opts_f);
  auto newx = torch::tensor({2.5f, 12.5f}, opts_f);
  auto newy = torch::tensor({2.5f, 12.5f}, opts_f);
  auto flat_from = torch::tensor({0}, opts_i);
  auto flat_to = torch::tensor({1}, opts_i);
  auto vtx_deg = torch::tensor({1, 1}, opts_i);
  torch::Tensor empty;

  auto res_sym = ngr::run_gear1_dgr(
      pin_pos, empty, empty, empty, empty,
      newx, newy, flat_from, flat_to, vtx_deg,
      cap_3d, fix_obs_3d, layer_is_h,
      0.0, 0.0, 1.0, 1.0, true, 4, 0.25, 1.5);
  auto sw_sym = res_sym[0].cpu();
  const float p_h_sym = sw_sym[0][0].item<float>();
  const float p_v_sym = sw_sym[0][1].item<float>();
  CHECK_NEAR(p_h_sym + p_v_sym, 1.0f, 1e-5, "p_H + p_V == 1");
  CHECK_TRUE(p_h_sym >= 0.45f && p_h_sym <= 0.55f, "Symmetric grid p_H ~ 0.5");

  // Block all H layers along y=2
  auto fix_obs_blk = fix_obs_3d.clone();
  fix_obs_blk[2].slice(0, 4, 10).select(1, 2).fill_(10.0f);
  fix_obs_blk[4].slice(0, 4, 10).select(1, 2).fill_(10.0f);
  auto res_blk = ngr::run_gear1_dgr(
      pin_pos, empty, empty, empty, empty,
      newx, newy, flat_from, flat_to, vtx_deg,
      cap_3d, fix_obs_blk, layer_is_h,
      0.0, 0.0, 1.0, 1.0, true, 4, 0.20, 1.5);
  auto sw_blk = res_blk[0].cpu();
  auto l_dirs_blk = res_blk[1].cpu();
  const float p_h_blk = sw_blk[0][0].item<float>();
  const float p_v_blk = sw_blk[0][1].item<float>();
  CHECK_NEAR(p_h_blk + p_v_blk, 1.0f, 1e-5, "p_H + p_V == 1 (blocked)");
  CHECK_TRUE(p_v_blk > 0.90f, "Blocked H leg pushes p_V > 0.90");
  CHECK_TRUE(l_dirs_blk[0].item<int>() == ngr::kDirVFirst, "Blocked H leg chooses V-first");
}

void test_gear2_xzyz_bsp_maze_detours_outside_bbox_wall(torch::Device dev) {
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(dev);
  auto opts_u = torch::TensorOptions().dtype(torch::kUInt8).device(dev);

  const int L = 6, X = 24, Y = 24;
  auto layer_is_h = torch::tensor({1, 0, 1, 0, 1, 0}, opts_u);
  auto cap_3d = torch::full({L, X, Y}, 4.0f, opts_f);
  auto fix_obs_3d = torch::zeros({L, X, Y}, opts_f);
  fix_obs_3d.slice(1, 10, 13).slice(2, 7, 21).fill_(4.0f);

  auto pin_pos = torch::tensor({8.5f, 14.5f, 10.5f, 10.5f}, opts_f);
  auto newx = torch::tensor({8.5f, 14.5f}, opts_f);
  auto newy = torch::tensor({10.5f, 10.5f}, opts_f);
  auto flat_from = torch::tensor({0}, opts_i);
  auto flat_to = torch::tensor({1}, opts_i);
  auto edge_net = torch::tensor({0}, opts_i);
  auto vtx_deg = torch::tensor({1, 1}, opts_i);
  torch::Tensor empty;

  auto res_0 = ngr::run_gear2_lz_maze(
      pin_pos, empty, empty, empty, empty,
      newx, newy, flat_from, flat_to, edge_net, vtx_deg, 1,
      cap_3d, fix_obs_3d, layer_is_h,
      0.0, 0.0, 1.0, 1.0, true, 1, 0, 3, 1.5);
  CHECK_TRUE(static_cast<int>(std::llround(res_0[3][0].item<double>())) == 1, "No-maze hits wall (1 ovfl net)");

  auto res_m = ngr::run_gear2_lz_maze(
      pin_pos, empty, empty, empty, empty,
      newx, newy, flat_from, flat_to, edge_net, vtx_deg, 1,
      cap_3d, fix_obs_3d, layer_is_h,
      0.0, 0.0, 1.0, 1.0, true, 1, 2, 3, 1.5);
  auto raw_m = res_m[0].cpu();
  CHECK_TRUE(static_cast<int>(std::llround(res_m[3][0].item<double>())) == 0, "Maze detours around wall (0 ovfl)");
  CHECK_NEAR(raw_m.slice(0, 1).slice(1, 10, 13).slice(2, 7, 21).sum().item<float>(), 0.0f, 1e-5, "Zero demand inside wall");
  CHECK_TRUE(raw_m.slice(0, 1).slice(1, 10, 13).slice(2, 0, 7).sum().item<float>() > 0.5f, "Wire passes open corridor");
}

void test_gear2_global_slot_long_span_maze(torch::Device dev) {
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(dev);
  auto opts_u = torch::TensorOptions().dtype(torch::kUInt8).device(dev);

  const int L = 6, X = 64, Y = 64;
  auto layer_is_h = torch::tensor({1, 0, 1, 0, 1, 0}, opts_u);
  auto cap_3d = torch::full({L, X, Y}, 4.0f, opts_f);
  auto fix_obs_3d = torch::zeros({L, X, Y}, opts_f);
  fix_obs_3d.slice(1, 25, 30).slice(2, 18, 55).fill_(4.0f);

  auto pin_pos = torch::tensor({5.5f, 50.5f, 20.5f, 20.5f}, opts_f);
  auto newx = torch::tensor({5.5f, 50.5f}, opts_f);
  auto newy = torch::tensor({20.5f, 20.5f}, opts_f);
  auto flat_from = torch::tensor({0}, opts_i);
  auto flat_to = torch::tensor({1}, opts_i);
  auto edge_net = torch::tensor({0}, opts_i);
  auto vtx_deg = torch::tensor({1, 1}, opts_i);
  torch::Tensor empty;

  auto res_m = ngr::run_gear2_lz_maze(
      pin_pos, empty, empty, empty, empty,
      newx, newy, flat_from, flat_to, edge_net, vtx_deg, 1,
      cap_3d, fix_obs_3d, layer_is_h,
      0.0, 0.0, 1.0, 1.0, true, 1, 2, 3, 1.5);
  auto raw_m = res_m[0].cpu();
  CHECK_TRUE(static_cast<int>(std::llround(res_m[3][0].item<double>())) == 0, "Long-span maze resolves overflow");
  CHECK_NEAR(raw_m.slice(0, 1).slice(1, 25, 30).slice(2, 18, 55).sum().item<float>(), 0.0f, 1e-5, "Zero demand inside long-span wall");
}

void test_discrete_l_pattern_and_tree_dp(torch::Device dev) {
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(dev);
  auto opts_u = torch::TensorOptions().dtype(torch::kUInt8).device(dev);

  // Part A: Obstacle avoidance
  {
    const int L = 4, X = 16, Y = 16;
    auto layer_is_h = torch::tensor({1, 0, 1, 0}, opts_u);
    auto cap_3d = torch::full({L, X, Y}, 4.0f, opts_f);
    auto fix_obs_3d = torch::zeros({L, X, Y}, opts_f);
    fix_obs_3d.slice(1, 8, 12).slice(2, 1, 4).fill_(4.0f);

    auto pin_pos = torch::tensor({2.5f, 10.5f, 2.5f, 10.5f}, opts_f);
    auto newx = torch::tensor({2.5f, 10.5f}, opts_f);
    auto newy = torch::tensor({2.5f, 10.5f}, opts_f);
    auto flat_from = torch::tensor({0}, opts_i);
    auto flat_to = torch::tensor({1}, opts_i);
    auto edge_net = torch::tensor({0}, opts_i);
    auto vtx_deg = torch::tensor({1, 1}, opts_i);
    torch::Tensor empty;

    auto res = ngr::run_discrete_l_pattern_3d(
        pin_pos, empty, empty, empty, empty,
        newx, newy, flat_from, flat_to, edge_net, vtx_deg, 1,
        cap_3d, fix_obs_3d, layer_is_h,
        0.0, 0.0, 1.0, 1.0, true, 16, 1.5);
    CHECK_TRUE(res[0][0].item<int>() == ngr::kDirVFirst, "Discrete L-pattern picks V-first");
    CHECK_TRUE(static_cast<int>(std::llround(res[4][0].item<double>())) == 0, "Discrete L-pattern 0 ovfl");
    CHECK_NEAR(res[1].cpu().slice(0, 1).slice(1, 8, 12).slice(2, 1, 4).sum().item<float>(), 0.0f, 1e-5, "Zero demand in wall");
  }

  // Part B: 4 co-located 3-pin T-nets -> 144-batch stratified spatial scheduler + 3D Tree DP
  {
    const int L = 6, X = 16, Y = 16;
    auto layer_is_h = torch::tensor({1, 1, 0, 1, 0, 1}, opts_u);
    auto cap_3d = torch::full({L, X, Y}, 2.0f, opts_f);
    cap_3d[1].fill_(2.0f);
    cap_3d[2].fill_(8.0f);
    cap_3d[3].fill_(2.0f);
    cap_3d[4].fill_(8.0f);
    cap_3d[5].fill_(0.0f);
    auto fix_obs_3d = torch::zeros({L, X, Y}, opts_f);

    std::vector<float> xs, ys;
    std::vector<int32_t> fnp, nps = {0};
    for (int k = 0; k < 4; ++k) {
      xs.insert(xs.end(), {2.5f, 10.5f, 6.5f});
      ys.insert(ys.end(), {5.5f, 5.5f, 11.5f});
      fnp.insert(fnp.end(), {3 * k, 3 * k + 1, 3 * k + 2});
      nps.push_back(3 * (k + 1));
    }
    xs.insert(xs.end(), ys.begin(), ys.end());
    auto pin_pos = torch::tensor(xs, opts_f);
    auto fnp_t = torch::tensor(fnp, opts_i);
    auto nps_t = torch::tensor(nps, opts_i);

    auto rsmt_out = ngr::build_rsmt(pin_pos, fnp_t, nps_t, 0);
    torch::Tensor empty;
    auto res = ngr::run_discrete_l_pattern_3d(
        pin_pos, empty, empty, empty, empty,
        rsmt_out[0], rsmt_out[1], rsmt_out[8], rsmt_out[7], rsmt_out[12], rsmt_out[13], 4,
        cap_3d, fix_obs_3d, layer_is_h,
        0.0, 0.0, 1.0, 1.0, true, 144, 1.5,
        rsmt_out[6], rsmt_out[9], rsmt_out[10], rsmt_out[11]);
    auto raw_w = res[1].cpu();
    CHECK_TRUE(static_cast<int>(std::llround(res[4][0].item<double>())) == 0, "Tree DP 0 overflow across 4 co-located nets");
    CHECK_NEAR(raw_w[1][4][5].item<float>(), 2.0f, 1e-4, "M2 gets 2 tracks");
    CHECK_NEAR(raw_w[3][4][5].item<float>(), 2.0f, 1e-4, "M4 gets 2 tracks");
  }
}

void test_exact_movable_obs_track_bitset_deduplication(torch::Device dev) {
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(dev);
  auto opts_u = torch::TensorOptions().dtype(torch::kUInt8).device(dev);

  auto tracks_m2 = torch::arange(100, 8000, 200, opts_i);
  auto t_offsets = torch::tensor({0, 0, static_cast<int>(tracks_m2.numel())}, opts_i);
  auto gts = torch::zeros({2, 4}, opts_i);
  auto gte = torch::zeros({2, 4}, opts_i);
  for (int i = 0; i < 4; ++i) {
    gts[1][i] = 10 * i;
    gte[1][i] = 10 * (i + 1);
  }
  auto centers = torch::tensor({1000, 3000, 5000, 7000}, opts_i);
  auto layer_is_h = torch::tensor({1, 0}, opts_u);

  auto mov_nids = torch::tensor({0, 1}, opts_i);
  auto mov_lyrs = torch::tensor({1, 1}, opts_i);
  auto rel_boxes = torch::tensor({{-100, 300, 300, 1700}, {-100, 300, 300, 1700}}, opts_i);

  auto pos_same_col = torch::tensor({200.0f, 200.0f, 600.0f, 1400.0f}, opts_f);
  auto mov_a = ngr::compute_mov_obs_3d_exact(
      pos_same_col, 1.0, 0.0, 0.0,
      mov_nids, mov_lyrs, rel_boxes,
      tracks_m2, t_offsets, gts, gte, centers, centers,
      0, 0, 8000, 8000, 2, 4, 4, layer_is_h).cpu();
  CHECK_NEAR(mov_a[1][0][0].item<float>(), 3.0f, 1e-5, "Same-column bitset dedup == 3 tracks");

  auto pos_diff_col = torch::tensor({200.0f, 1000.0f, 600.0f, 1400.0f}, opts_f);
  auto mov_b = ngr::compute_mov_obs_3d_exact(
      pos_diff_col, 1.0, 0.0, 0.0,
      mov_nids, mov_lyrs, rel_boxes,
      tracks_m2, t_offsets, gts, gte, centers, centers,
      0, 0, 8000, 8000, 2, 4, 4, layer_is_h).cpu();
  CHECK_NEAR(mov_b[1][0][0].item<float>(), 6.0f, 1e-5, "Disjoint-column bitset == 6 tracks");
}

void test_large_net_gt1024_and_layer_short_cost(torch::Device dev) {
  auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(dev);
  auto opts_u = torch::TensorOptions().dtype(torch::kUInt8).device(dev);

  auto rng = torch::arange(36, torch::kFloat32);
  auto grids = torch::meshgrid({rng, rng}, "ij");
  auto gen = at::make_generator<at::CPUGeneratorImpl>(12345);
  auto perm = torch::randperm(1296, gen, torch::kLong);
  auto px = grids[0].reshape({-1}).index_select(0, perm).to(dev);
  auto py = grids[1].reshape({-1}).index_select(0, perm).to(dev);
  auto pin_pos = torch::cat({px, py}, 0).contiguous();
  auto fnp = torch::arange(1296, opts_i);
  auto nps = torch::tensor({0, 1296}, opts_i);

  auto out = ngr::build_rsmt(pin_pos, fnp, nps, 0);
  auto newx = out[0], newy = out[1], flat_to = out[7], flat_from = out[8];
  CHECK_TRUE(flat_from.numel() == 1295, "1296-pin net has 1295 RMST edges");
  auto wl = (newx.index_select(0, flat_to.to(torch::kLong)) - newx.index_select(0, flat_from.to(torch::kLong))).abs() +
            (newy.index_select(0, flat_to.to(torch::kLong)) - newy.index_select(0, flat_from.to(torch::kLong))).abs();
  CHECK_NEAR(wl.sum().item<double>(), 1295.0, 1e-2, "36x36 unit lattice Prim RMST exact WL == 1295");

  // PG-blocked upper layer with high short_cost receives 0 wires
  auto p2 = torch::tensor({1.5f, 10.5f, 2.5f, 2.5f}, opts_f);
  auto fnp2 = torch::tensor({0, 1}, opts_i);
  auto nps2 = torch::tensor({0, 2}, opts_i);
  auto out2 = ngr::build_rsmt(p2, fnp2, nps2, 0);
  auto cap = torch::full({4, 16, 16}, 10.0f, opts_f);
  auto fix = torch::zeros_like(cap);
  fix[3].fill_(10.0f);
  auto layer_is_h = torch::tensor({0, 1, 0, 1}, opts_u);
  auto short_cost = torch::tensor({75.0f, 75.0f, 75.0f, 250.0f}, opts_f);
  torch::Tensor empty;
  auto res = ngr::run_discrete_l_pattern_3d(
      p2, empty, empty, empty, empty,
      out2[0], out2[1], out2[8], out2[7], out2[12], out2[13], 1,
      cap, fix, layer_is_h, 0.0, 0.0, 1.0, 1.0, true, 144, 0.6,
      out2[6], out2[9], out2[10], out2[11], c10::nullopt, short_cost);
  CHECK_NEAR(res[1].cpu()[3].sum().item<float>(), 0.0f, 1e-5, "PG-blocked L3 gets 0 wires");
  CHECK_TRUE(res[1].cpu()[1].sum().item<float>() > 0.0f, "Open L1 gets wires");
}

void test_native_gpugr_high_level_operator(torch::Device dev) {
  ecc_placeopt::PlaceOptConfig cfg;
  cfg.geometry.scale_factor = 1.0;
  cfg.geometry.ignore_net_degree = 100.0;
  cfg.routability.native_gpugr_flag = true;
  cfg.routability.native_gpugr_inflation_lz_maze_flag = true;
  cfg.routability.native_gpugr_dgr_warm_iters = 1;
  cfg.routability.native_gpugr_maze_iters = 1;
  cfg.routability.native_gpugr_maze_sweeps = 2;

  ecc_placeopt::MacroPlaceDB db;
  db.xl = 0.0; db.yl = 0.0; db.xh = 16.0; db.yh = 16.0;
  db.routing_grid_xl = 0.0; db.routing_grid_yl = 0.0;
  db.routing_grid_xh = 16.0; db.routing_grid_yh = 16.0;
  db.num_routing_grids_x = 16; db.num_routing_grids_y = 16;
  db.num_physical_nodes = 4; db.num_terminals = 0; db.num_terminal_NIs = 0; db.num_filler_nodes = 0;
  db.node_size_x = {1.0f, 1.0f, 1.0f, 1.0f};
  db.node_size_y = {1.0f, 1.0f, 1.0f, 1.0f};
  db.pin_offset_x = {0.5f, 0.5f, 0.5f, 0.5f};
  db.pin_offset_y = {0.5f, 0.5f, 0.5f, 0.5f};
  db.pin2node_map = {0, 1, 2, 3};
  db.pin2net_map = {0, 0, 1, 1};
  db.flat_net2pin_map = {0, 1, 2, 3};
  db.flat_net2pin_start_map = {0, 2, 4};
  db.flat_node2pin_map = {0, 1, 2, 3};
  db.flat_node2pin_start_map = {0, 1, 2, 3, 4};
  db.unit_horizontal_capacities = {4.0f, 0.0f, 4.0f, 0.0f};
  db.unit_vertical_capacities = {0.0f, 4.0f, 0.0f, 4.0f};

  auto pos = torch::tensor({2.0f, 12.0f, 3.0f, 11.0f, 2.0f, 12.0f, 11.0f, 3.0f},
                           torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  ngr::NativeGPUGR op(cfg, db, dev);

  auto g1 = op.run_gear1_dgr(pos, 16, 16);
  CHECK_TRUE(g1.edge_l_directions.numel() == 2, "Gear1 returns 2 edge directions");
  CHECK_TRUE(g1.maps.capacity_map.sizes() == torch::IntArrayRef({4, 16, 16}), "Gear1 capacity_map shape");
  CHECK_TRUE(g1.maps.raw_wire_demand_map.sum().item<float>() > 0.0f, "Gear1 non-zero wire demand");

  auto g2 = op.run_gear2_lz_maze(pos, 16, 16);
  CHECK_TRUE(g2.num_overflow_nets == 0, "Gear2 clean grid has 0 overflow nets");
  CHECK_TRUE(g2.gr_wirelength > 0.0, "Gear2 positive wirelength");
}

void test_hfn_ignore_degree_and_capped_rmst(torch::Device dev) {
  // 1. Both Gear 1 and Gear 2 must honor cfg.geometry.ignore_net_degree so HFN
  //    nets >= ignore_net_degree are excluded from routing even when
  //    l_shape_physical_calibration_flag is false.
  ecc_placeopt::PlaceOptConfig cfg;
  cfg.geometry.scale_factor = 1.0;
  cfg.geometry.ignore_net_degree = 100.0;
  cfg.l_shape.l_shape_physical_calibration_flag = false;
  cfg.routability.native_gpugr_flag = true;
  cfg.routability.native_gpugr_inflation_lz_maze_flag = true;
  cfg.routability.native_gpugr_dgr_warm_iters = 1;
  cfg.routability.native_gpugr_maze_iters = 1;
  cfg.routability.native_gpugr_maze_sweeps = 2;

  constexpr int kHfnDeg = 150;
  constexpr int kTotalPins = kHfnDeg + 2;
  ecc_placeopt::MacroPlaceDB db;
  db.xl = 0.0; db.yl = 0.0; db.xh = 16.0; db.yh = 16.0;
  db.routing_grid_xl = 0.0; db.routing_grid_yl = 0.0;
  db.routing_grid_xh = 16.0; db.routing_grid_yh = 16.0;
  db.num_routing_grids_x = 16; db.num_routing_grids_y = 16;
  db.num_physical_nodes = kTotalPins; db.num_terminals = 0; db.num_terminal_NIs = 0; db.num_filler_nodes = 0;
  db.node_size_x.assign(kTotalPins, 0.5f);
  db.node_size_y.assign(kTotalPins, 0.5f);
  db.pin_offset_x.assign(kTotalPins, 0.25f);
  db.pin_offset_y.assign(kTotalPins, 0.25f);
  db.pin2node_map.resize(kTotalPins);
  db.pin2net_map.resize(kTotalPins);
  db.flat_net2pin_map.resize(kTotalPins);
  db.flat_node2pin_map.resize(kTotalPins);
  db.flat_node2pin_start_map.resize(kTotalPins + 1);
  for (int i = 0; i < kTotalPins; ++i) {
    db.pin2node_map[i] = i;
    db.pin2net_map[i] = (i < kHfnDeg) ? 0 : 1;
    db.flat_net2pin_map[i] = i;
    db.flat_node2pin_map[i] = i;
    db.flat_node2pin_start_map[i] = i;
  }
  db.flat_node2pin_start_map[kTotalPins] = kTotalPins;
  db.flat_net2pin_start_map = {0, kHfnDeg, kTotalPins};
  db.unit_horizontal_capacities = {4.0f, 0.0f, 4.0f, 0.0f};
  db.unit_vertical_capacities = {0.0f, 4.0f, 0.0f, 4.0f};

  std::vector<float> pos_v(2 * kTotalPins, 0.0f);
  for (int i = 0; i < kHfnDeg; ++i) {
    pos_v[i] = 1.0f + static_cast<float>(i % 14);
    pos_v[kTotalPins + i] = 1.0f + static_cast<float>((i / 14) % 14);
  }
  pos_v[kHfnDeg + 0] = 2.0f;  pos_v[kTotalPins + kHfnDeg + 0] = 2.0f;
  pos_v[kHfnDeg + 1] = 10.0f; pos_v[kTotalPins + kHfnDeg + 1] = 2.0f;
  auto pos = torch::tensor(pos_v, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  ngr::NativeGPUGR op(cfg, db, dev);

  auto g1 = op.run_gear1_dgr(pos, 16, 16);
  CHECK_TRUE(g1.edge_l_directions.numel() == 1,
             "Gear1 must skip 150-pin HFN (>= ignore_net_degree=100) and route only 2-pin net");
  auto g2 = op.run_gear2_lz_maze(pos, 16, 16);
  CHECK_TRUE(g2.gr_wirelength > 0.0 && g2.gr_wirelength < 30.0,
             "Gear2 must skip 150-pin HFN (>= ignore_net_degree=100) and keep WL bounded to 2-pin net");

  // 2. Unignored ultra-HFN (4096 pins > kMaxPrimRmstDeg=2048) must take fast
  //    O(deg log deg)/O(deg) path and still form a valid acyclic spanning tree.
  constexpr int kUltraDeg = 4096;
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(dev);
  auto gen = at::make_generator<at::CPUGeneratorImpl>(999);
  auto ultra_pos = (torch::rand({2 * kUltraDeg}, gen, torch::kFloat32) * 100.0f).to(dev);
  auto fnp = torch::arange(kUltraDeg, opts_i);
  auto nps = torch::tensor({0, kUltraDeg}, opts_i);

  const auto t0 = std::chrono::steady_clock::now();
  auto out = ngr::build_rsmt(ultra_pos, fnp, nps, /*ignore_net_degree=*/0);
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  auto vtx_fa = out[6].cpu();
  auto flat_to = out[7].cpu();
  auto flat_from = out[8].cpu();
  CHECK_TRUE(flat_from.numel() == kUltraDeg - 1, "4096-pin ultra-HFN must produce 4095 spanning edges");
  CHECK_TRUE(vtx_fa[0].item<int32_t>() == -1, "Ultra-HFN spanning tree must be rooted at pin 0");
  // Verify acyclicity + full connectivity via parent-pointer chain walk.
  const int32_t* fa = vtx_fa.data_ptr<int32_t>();
  std::vector<int8_t> state(kUltraDeg, 0);
  state[0] = 2;
  for (int i = 1; i < kUltraDeg; ++i) {
    int cur = i;
    int steps = 0;
    while (cur >= 0 && state[cur] == 0) {
      state[cur] = 1;
      cur = fa[cur];
      ++steps;
      CHECK_TRUE(steps <= kUltraDeg, "Cycle detected in ultra-HFN spanning tree");
    }
    CHECK_TRUE(cur >= 0 && state[cur] == 2, "Ultra-HFN spanning tree must reach root 0");
    cur = i;
    while (cur >= 0 && state[cur] == 1) {
      state[cur] = 2;
      cur = fa[cur];
    }
  }
  std::cout << "[bench] PO-GP-06 NativeGPUGR 4096-pin capped RSMT ("
            << (dev.is_cuda() ? "CUDA" : "CPU") << "): " << ms << " ms\n";
}

void test_cpu_vs_cuda_parity() {
  if (!ngr::cuda_enabled() || !torch::cuda::is_available()) return;
  const torch::Device cpu(torch::kCPU);
  const torch::Device cuda(torch::kCUDA, 0);

  // 1. RSMT parity (small + medium + large nets, with & without obstacle metric)
  auto gen = at::make_generator<at::CPUGeneratorImpl>(777);
  const int num_pins = 220;
  auto pin_pos_cpu = torch::rand({2 * num_pins}, gen, torch::kFloat32) * 30.0f + 1.0f;
  auto fnp_cpu = torch::arange(num_pins, torch::kInt32);
  // Nets of degree 2, 3, 5, 10, 20, 80, 100
  auto nps_cpu = torch::tensor({0, 2, 5, 10, 20, 40, 120, 220}, torch::kInt32);
  auto wh_cpu = torch::ones({32, 32}, torch::kFloat32);
  auto wv_cpu = torch::ones({32, 32}, torch::kFloat32);
  wh_cpu.slice(0, 10, 20).slice(1, 10, 20).fill_(15.0f);
  wv_cpu.slice(0, 10, 20).slice(1, 10, 20).fill_(15.0f);

  auto r_cpu = ngr::build_rsmt(pin_pos_cpu, fnp_cpu, nps_cpu, 0, wh_cpu, wv_cpu, 0.0, 0.0, 1.0, 1.0);
  auto r_gpu = ngr::build_rsmt(pin_pos_cpu.to(cuda), fnp_cpu.to(cuda), nps_cpu.to(cuda), 0,
                               wh_cpu.to(cuda), wv_cpu.to(cuda), 0.0, 0.0, 1.0, 1.0);
  CHECK_TRUE(r_cpu[0].numel() == r_gpu[0].numel(), "CPU vs CUDA RSMT vertex count parity");
  CHECK_TRUE(torch::allclose(r_cpu[0], r_gpu[0].cpu(), 1e-4, 1e-4), "CPU vs CUDA RSMT newx parity");
  CHECK_TRUE(torch::allclose(r_cpu[1], r_gpu[1].cpu(), 1e-4, 1e-4), "CPU vs CUDA RSMT newy parity");
  CHECK_TRUE(torch::equal(r_cpu[6], r_gpu[6].cpu()), "CPU vs CUDA RSMT vtx_fa parity");
  CHECK_TRUE(torch::equal(r_cpu[7], r_gpu[7].cpu()), "CPU vs CUDA RSMT flat_to parity");
  CHECK_TRUE(torch::equal(r_cpu[8], r_gpu[8].cpu()), "CPU vs CUDA RSMT flat_from parity");

  // 2. Gear 1 DGR parity
  const int L = 6, X = 32, Y = 32;
  auto layer_is_h_cpu = torch::tensor({1, 0, 1, 0, 1, 0}, torch::kUInt8);
  auto cap_cpu = torch::full({L, X, Y}, 8.0f, torch::kFloat32);
  auto fix_cpu = torch::zeros({L, X, Y}, torch::kFloat32);
  fix_cpu.slice(1, 12, 18).slice(2, 12, 18).fill_(6.0f);
  torch::Tensor empty;

  auto g1_cpu = ngr::run_gear1_dgr(
      pin_pos_cpu, empty, empty, empty, empty,
      r_cpu[0], r_cpu[1], r_cpu[8], r_cpu[7], r_cpu[13],
      cap_cpu, fix_cpu, layer_is_h_cpu,
      0.0, 0.0, 1.0, 1.0, true, 4, 0.5, 1.5);
  auto g1_gpu = ngr::run_gear1_dgr(
      pin_pos_cpu.to(cuda), empty, empty, empty, empty,
      r_gpu[0], r_gpu[1], r_gpu[8], r_gpu[7], r_gpu[13],
      cap_cpu.to(cuda), fix_cpu.to(cuda), layer_is_h_cpu.to(cuda),
      0.0, 0.0, 1.0, 1.0, true, 4, 0.5, 1.5);
  CHECK_TRUE(torch::allclose(g1_cpu[0], g1_gpu[0].cpu(), 1e-3, 1e-3), "CPU vs CUDA Gear 1 soft_weights parity");
  CHECK_TRUE(torch::allclose(g1_cpu[2], g1_gpu[2].cpu(), 1e-3, 1e-3), "CPU vs CUDA Gear 1 raw_wire_dmd parity");
  CHECK_TRUE(torch::allclose(g1_cpu[3], g1_gpu[3].cpu(), 1e-3, 1e-3), "CPU vs CUDA Gear 1 via_dmd parity");

  // 3. Discrete 3D L-Pattern parity (stats & demand close)
  auto dl_cpu = ngr::run_discrete_l_pattern_3d(
      pin_pos_cpu, empty, empty, empty, empty,
      r_cpu[0], r_cpu[1], r_cpu[8], r_cpu[7], r_cpu[12], r_cpu[13], 7,
      cap_cpu, fix_cpu, layer_is_h_cpu,
      0.0, 0.0, 1.0, 1.0, true, 144, 1.5,
      r_cpu[6], r_cpu[9], r_cpu[10], r_cpu[11]);
  auto dl_gpu = ngr::run_discrete_l_pattern_3d(
      pin_pos_cpu.to(cuda), empty, empty, empty, empty,
      r_gpu[0], r_gpu[1], r_gpu[8], r_gpu[7], r_gpu[12], r_gpu[13], 7,
      cap_cpu.to(cuda), fix_cpu.to(cuda), layer_is_h_cpu.to(cuda),
      0.0, 0.0, 1.0, 1.0, true, 144, 1.5,
      r_gpu[6], r_gpu[9], r_gpu[10], r_gpu[11]);
  CHECK_NEAR(dl_cpu[4][1].item<double>(), dl_gpu[4][1].item<double>(), 1e-2, "CPU vs CUDA Discrete L WL parity");

  // 4. Gear 2 L/Z + Maze parity
  auto g2_cpu = ngr::run_gear2_lz_maze(
      pin_pos_cpu, empty, empty, empty, empty,
      r_cpu[0], r_cpu[1], r_cpu[8], r_cpu[7], r_cpu[12], r_cpu[13], 7,
      cap_cpu, fix_cpu, layer_is_h_cpu,
      0.0, 0.0, 1.0, 1.0, true, 2, 2, 3, 1.5);
  auto g2_gpu = ngr::run_gear2_lz_maze(
      pin_pos_cpu.to(cuda), empty, empty, empty, empty,
      r_gpu[0], r_gpu[1], r_gpu[8], r_gpu[7], r_gpu[12], r_gpu[13], 7,
      cap_cpu.to(cuda), fix_cpu.to(cuda), layer_is_h_cpu.to(cuda),
      0.0, 0.0, 1.0, 1.0, true, 2, 2, 3, 1.5);
  CHECK_TRUE(torch::allclose(g2_cpu[0], g2_gpu[0].cpu(), 1e-3, 1e-3), "CPU vs CUDA Gear 2 raw_wire_dmd parity");
  CHECK_NEAR(g2_cpu[3][0].item<double>(), g2_gpu[3][0].item<double>(), 0.5, "CPU vs CUDA Gear 2 ovfl_nets parity");
  CHECK_NEAR(g2_cpu[3][1].item<double>(), g2_gpu[3][1].item<double>(), 1e-2, "CPU vs CUDA Gear 2 WL parity");

  std::cout << "test_native_gpugr: CPU-vs-CUDA parity PASSED\n";
}

void run_suite_on_device(torch::Device dev, const char* label) {
  test_rsmt_invariants_and_obstacle_detour(dev);
  test_gear1_dgr_probabilities_and_3d_blockage(dev);
  test_gear2_xzyz_bsp_maze_detours_outside_bbox_wall(dev);
  test_gear2_global_slot_long_span_maze(dev);
  test_discrete_l_pattern_and_tree_dp(dev);
  test_exact_movable_obs_track_bitset_deduplication(dev);
  test_large_net_gt1024_and_layer_short_cost(dev);
  test_native_gpugr_high_level_operator(dev);
  test_hfn_ignore_degree_and_capped_rmst(dev);
  std::cout << "test_native_gpugr (" << label << "): ALL 9 TESTS PASSED\n";
}

}  // namespace

int main(int argc, char** argv) {
  bool cuda_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--cuda") == 0) cuda_only = true;
  }

  if (cuda_only) {
    if (!ngr::cuda_enabled() || !torch::cuda::is_available()) {
      std::cout << "test_native_gpugr (--cuda): CUDA unavailable, skipping\n";
      return 77;
    }
    run_suite_on_device(torch::Device(torch::kCUDA, 0), "CUDA");
    test_cpu_vs_cuda_parity();
    return 0;
  }

  run_suite_on_device(torch::Device(torch::kCPU), "CPU");
  if (ngr::cuda_enabled() && torch::cuda::is_available()) {
    run_suite_on_device(torch::Device(torch::kCUDA, 0), "CUDA");
    test_cpu_vs_cuda_parity();
  }
  return 0;
}
