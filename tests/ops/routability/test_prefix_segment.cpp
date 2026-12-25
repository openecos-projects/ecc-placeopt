#include <ecc_placeopt/flows/l_shape_iteration.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/routability/l_shape_routability.h>
#include <ecc_placeopt/ops/routability/prefix_segment.h>
#include <ecc_placeopt/ops/steiner_topo/egr_l_direction.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

struct RefResult {
  torch::Tensor D_h, D_v, Gx, Gy;
};

RefResult reference_scatter_gather(
    int M, int N, double xl, double yl, double dx, double dy,
    const std::vector<double>& X1, const std::vector<double>& X2,
    const std::vector<double>& Y1, const std::vector<double>& Y2,
    const std::vector<double>& ratio, const std::vector<uint8_t>& is_h,
    const torch::Tensor& F_xh, const torch::Tensor& F_yh,
    const torch::Tensor& F_xv, const torch::Tensor& F_yv) {
  auto D_h = torch::zeros({M, N}, torch::kFloat64);
  auto D_v = torch::zeros({M, N}, torch::kFloat64);
  const int S = static_cast<int>(ratio.size());
  auto Gx = torch::zeros({S}, torch::kFloat64);
  auto Gy = torch::zeros({S}, torch::kFloat64);
  auto dh_a = D_h.accessor<double, 2>();
  auto dv_a = D_v.accessor<double, 2>();
  auto fxh_a = F_xh.accessor<double, 2>();
  auto fyh_a = F_yh.accessor<double, 2>();
  auto fxv_a = F_xv.accessor<double, 2>();
  auto fyv_a = F_yv.accessor<double, 2>();
  auto gx_a = Gx.accessor<double, 1>();
  auto gy_a = Gy.accessor<double, 1>();

  for (int e = 0; e < S; ++e) {
    if (X2[e] <= X1[e] || Y2[e] <= Y1[e]) continue;
    const int ka = std::max(static_cast<int>(std::floor((X1[e] - xl) / dx)), 0);
    const int kb = std::min(static_cast<int>(std::ceil((X2[e] - xl) / dx)), M);
    const int la = std::max(static_cast<int>(std::floor((Y1[e] - yl) / dy)), 0);
    const int lb = std::min(static_cast<int>(std::ceil((Y2[e] - yl) / dy)), N);
    if (ka >= kb || la >= lb) continue;
    double sum_gx = 0.0, sum_gy = 0.0;
    for (int k = ka; k < kb; ++k) {
      const double ox = std::max(0.0, std::min(X2[e], xl + (k + 1) * dx) - std::max(X1[e], xl + k * dx));
      if (ox <= 0.0) continue;
      for (int l = la; l < lb; ++l) {
        const double oy = std::max(0.0, std::min(Y2[e], yl + (l + 1) * dy) - std::max(Y1[e], yl + l * dy));
        if (oy <= 0.0) continue;
        const double area = ox * oy;
        if (is_h[e]) {
          dh_a[k][l] += ratio[e] * area;
          sum_gx += area * fxh_a[k][l];
          sum_gy += area * fyh_a[k][l];
        } else {
          dv_a[k][l] += ratio[e] * area;
          sum_gx += area * fxv_a[k][l];
          sum_gy += area * fyv_a[k][l];
        }
      }
    }
    gx_a[e] = sum_gx;
    gy_a[e] = sum_gy;
  }
  return {D_h, D_v, Gx, Gy};
}

void test_exactness_and_adjoint_float64() {
  std::mt19937_64 rng(42);
  struct Grid {
    int M, N;
    double xl, yl, dx, dy;
  };
  const std::vector<Grid> grids = {
      {37, 29, 5.0, -2.0, 1.0, 1.0},
      {64, 48, -10.5, 3.25, 3.0, 1.7},
      {13, 41, 0.0, 0.0, 0.6, 2.3},
  };
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> n01(0.0, 1.0);

  for (const auto& g : grids) {
    const double W = g.M * g.dx, H = g.N * g.dy;
    const int S = 1500;
    std::vector<double> X1(S), X2(S), Y1(S), Y2(S), sx(S), sy(S), ratio(S);
    std::vector<uint8_t> is_h(S);
    for (int i = 0; i < S; ++i) {
      double x1 = g.xl - 0.15 * W + 1.3 * W * u01(rng);
      double x2 = g.xl - 0.15 * W + 1.3 * W * u01(rng);
      double y1 = g.yl - 0.15 * H + 1.3 * H * u01(rng);
      double y2 = g.yl - 0.15 * H + 1.3 * H * u01(rng);
      if (u01(rng) < 0.12) {
        x1 = g.xl + g.dx * std::round((x1 - g.xl) / g.dx);
        y1 = g.yl + g.dy * std::round((y1 - g.yl) / g.dy);
      }
      is_h[i] = u01(rng) < 0.52 ? 1 : 0;
      X1[i] = is_h[i] ? std::min(x1, x2) : (x1 - 0.5 * g.dx);
      X2[i] = is_h[i] ? std::max(x1, x2) : (x1 + 0.5 * g.dx);
      Y1[i] = is_h[i] ? (y1 - 0.5 * g.dy) : std::min(y1, y2);
      Y2[i] = is_h[i] ? (y1 + 0.5 * g.dy) : std::max(y1, y2);
      sx[i] = std::max(X2[i] - X1[i], 0.0);
      sy[i] = std::max(Y2[i] - Y1[i], 0.0);
      ratio[i] = 0.05 + 1.45 * u01(rng);
    }
    auto make_field = [&]() {
      auto t = torch::empty({g.M, g.N}, torch::kFloat64);
      auto* p = t.data_ptr<double>();
      for (int64_t k = 0; k < t.numel(); ++k) p[k] = n01(rng);
      return t;
    };
    auto F_xh = make_field(), F_yh = make_field(), F_xv = make_field(), F_yv = make_field();
    auto ref = reference_scatter_gather(g.M, g.N, g.xl, g.yl, g.dx, g.dy, X1, X2, Y1, Y2, ratio, is_h, F_xh, F_yh, F_xv, F_yv);

    std::vector<double> pos_vec(2 * S);
    for (int i = 0; i < S; ++i) {
      pos_vec[i] = X1[i];
      pos_vec[S + i] = Y1[i];
    }
    auto seg_pos = torch::tensor(pos_vec, torch::kFloat64);
    auto seg_sx = torch::tensor(sx, torch::kFloat64);
    auto seg_sy = torch::tensor(sy, torch::kFloat64);
    auto seg_r = torch::tensor(ratio, torch::kFloat64);
    auto seg_h = torch::tensor(is_h, torch::kUInt8).to(torch::kBool);

    for (auto [det_flag, tol] : {std::pair{false, 1e-11}, std::pair{true, 1e-8}}) {
      auto [D_h, D_v] = prefix_segment::scatter_hv(seg_pos, seg_sx, seg_sy, seg_r, seg_h, g.xl, g.yl, g.dx, g.dy, g.M, g.N, det_flag);
      const double err_h = (D_h - ref.D_h).abs().max().item<double>();
      const double err_v = (D_v - ref.D_v).abs().max().item<double>();
      TORCH_CHECK(err_h <= tol, "scatter_hv D_h err=", err_h, " > ", tol);
      TORCH_CHECK(err_v <= tol, "scatter_hv D_v err=", err_v, " > ", tol);
      if (det_flag) {
        auto [D_h2, D_v2] = prefix_segment::scatter_hv(seg_pos, seg_sx, seg_sy, seg_r, seg_h, g.xl, g.yl, g.dx, g.dy, g.M, g.N, true);
        TORCH_CHECK(torch::equal(D_h, D_h2) && torch::equal(D_v, D_v2), "deterministic scatter_hv must be bitwise identical");
      }
    }

    const double eta = 1.75;
    auto grad_out = torch::tensor(eta, torch::kFloat64);
    auto grad_pos = prefix_segment::gather_hv(grad_out, F_xh, F_yh, F_xv, F_yv, seg_pos, seg_sx, seg_sy, seg_r, seg_h,
                                              g.xl, g.yl, g.dx, g.dy, g.M, g.N);
    auto expected_grad = torch::cat({-eta * seg_r * ref.Gx, -eta * seg_r * ref.Gy});
    const double grad_err = (grad_pos - expected_grad).abs().max().item<double>();
    TORCH_CHECK(grad_err <= 1e-11, "gather_hv err=", grad_err);

    // Adjoint identity: <D_h, F_xh> + <D_v, F_xv> == sum_e r_e Gx_e
    auto [D_h_f64, D_v_f64] = prefix_segment::scatter_hv(seg_pos, seg_sx, seg_sy, seg_r, seg_h, g.xl, g.yl, g.dx, g.dy, g.M, g.N, false);
    const double lhs = ((D_h_f64 * F_xh).sum() + (D_v_f64 * F_xv).sum()).item<double>();
    const double rhs = (-grad_pos.slice(0, 0, S) / eta).sum().item<double>();
    TORCH_CHECK(std::abs(lhs - rhs) < 1e-9, "adjoint mismatch lhs=", lhs, " rhs=", rhs);
  }
}

void test_score_soft_2pin_equivalence() {
  std::mt19937_64 rng(7);
  const int M = 45, N = 33, E = 800;
  const double xl = -3.0, yl = 2.0, dx = 1.5, dy = 2.2;
  const double wh = dy, wv = dx;
  std::uniform_real_distribution<double> ux(xl - 2.0, xl + M * dx + 2.0);
  std::uniform_real_distribution<double> uy(yl - 2.0, yl + N * dy + 2.0);
  std::normal_distribution<double> n01(0.0, 1.0);

  std::vector<double> x1(E), y1(E), x2(E), y2(E);
  for (int i = 0; i < E; ++i) {
    x1[i] = ux(rng);
    y1[i] = uy(rng);
    x2[i] = ux(rng);
    y2[i] = uy(rng);
  }
  auto cost_h = torch::empty({M, N}, torch::kFloat64);
  auto cost_v = torch::empty({M, N}, torch::kFloat64);
  for (int64_t i = 0; i < cost_h.numel(); ++i) {
    cost_h.data_ptr<double>()[i] = std::abs(n01(rng));
    cost_v.data_ptr<double>()[i] = std::abs(n01(rng));
  }

  std::vector<double> xmin(E), xmax_v(E), ymin(E), ymax_v(E), y1l(E), y1u(E), y2l(E), y2u(E), x1l(E), x1u(E), x2l(E), x2u(E);
  std::vector<double> ones(E, 1.0);
  std::vector<uint8_t> all_h(E, 1), all_v(E, 0);
  for (int i = 0; i < E; ++i) {
    xmin[i] = std::min(x1[i], x2[i]);
    const double xm = std::max(x1[i], x2[i]);
    xmax_v[i] = (xm - xmin[i] > 1e-6) ? xm : xmin[i];
    ymin[i] = std::min(y1[i], y2[i]);
    const double ym = std::max(y1[i], y2[i]);
    ymax_v[i] = (ym - ymin[i] > 1e-6) ? ym : ymin[i];
    y1l[i] = y1[i] - 0.5 * wh;
    y1u[i] = y1[i] + 0.5 * wh;
    y2l[i] = y2[i] - 0.5 * wh;
    y2u[i] = y2[i] + 0.5 * wh;
    x1l[i] = x1[i] - 0.5 * wv;
    x1u[i] = x1[i] + 0.5 * wv;
    x2l[i] = x2[i] - 0.5 * wv;
    x2u[i] = x2[i] + 0.5 * wv;
  }
  auto hl1 = reference_scatter_gather(M, N, xl, yl, dx, dy, xmin, xmax_v, y1l, y1u, ones, all_h, cost_h, cost_h, cost_v, cost_v).Gx;
  auto hl2 = reference_scatter_gather(M, N, xl, yl, dx, dy, x2l, x2u, ymin, ymax_v, ones, all_v, cost_h, cost_h, cost_v, cost_v).Gx;
  auto vl1 = reference_scatter_gather(M, N, xl, yl, dx, dy, x1l, x1u, ymin, ymax_v, ones, all_v, cost_h, cost_h, cost_v, cost_v).Gx;
  auto vl2 = reference_scatter_gather(M, N, xl, yl, dx, dy, xmin, xmax_v, y2l, y2u, ones, all_h, cost_h, cost_h, cost_v, cost_v).Gx;
  auto ref_ch = hl1 + hl2;
  auto ref_cv = vl1 + vl2;

  auto [ch, cv] = prefix_segment::score_soft_2pin(
      torch::tensor(x1, torch::kFloat64), torch::tensor(y1, torch::kFloat64),
      torch::tensor(x2, torch::kFloat64), torch::tensor(y2, torch::kFloat64),
      cost_h, cost_v, xl, yl, dx, dy, wh, wv, M, N);
  const double rel_h = (ch - ref_ch).abs().max().item<double>() / std::max(ref_ch.abs().max().item<double>(), 1.0);
  const double rel_v = (cv - ref_cv).abs().max().item<double>() / std::max(ref_cv.abs().max().item<double>(), 1.0);
  TORCH_CHECK(rel_h <= 1e-12 && rel_v <= 1e-12, "score_soft_2pin rel err=", rel_h, ", ", rel_v);
}

void test_l_shape_electric_potential_equivalence_vs_legacy() {
  std::mt19937_64 rng(123);
  const int M = 128, N = 96;
  const double xl = 0.0, yl = 0.0, xh = 256.0, yh = 288.0;
  const double dx = (xh - xl) / M, dy = (yh - yl) / N;
  const int S = 8000;
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> nlen(8.0 * dx, 12.0 * dx);

  std::vector<float> llx(S), lly(S), sx(S), sy(S), weight(S);
  std::vector<uint8_t> is_h(S);
  for (int i = 0; i < S; ++i) {
    is_h[i] = u01(rng) < 0.5 ? 1 : 0;
    llx[i] = static_cast<float>(xl + (xh - xl - 2.0 * dx) * u01(rng));
    lly[i] = static_cast<float>(yl + (yh - yl - 2.0 * dy) * u01(rng));
    const double seg_len = std::abs(nlen(rng)) + 0.1 * dx;
    sx[i] = static_cast<float>(std::min(is_h[i] ? seg_len : dx, xh - llx[i]));
    sy[i] = static_cast<float>(std::min(is_h[i] ? dy : seg_len, yh - lly[i]));
    weight[i] = static_cast<float>(0.1 + 0.9 * u01(rng));
  }

  MacroPlaceDB db;
  db.xl = xl;
  db.yl = yl;
  db.xh = xh;
  db.yh = yh;
  LShapeTargets targets;
  auto rand_map = [&](float lo, float hi) {
    auto t = torch::empty({M, N}, torch::kFloat32);
    auto* p = t.data_ptr<float>();
    for (int64_t i = 0; i < t.numel(); ++i) p[i] = static_cast<float>(lo + (hi - lo) * u01(rng));
    return t;
  };
  targets.supply_original_h = rand_map(4.0f, 12.0f);
  targets.supply_original_v = rand_map(4.0f, 12.0f);
  targets.fix_usage_map_h = rand_map(0.0f, 2.0f);
  targets.fix_usage_map_v = rand_map(0.0f, 2.0f);

  std::vector<float> pos_vec(2 * S);
  for (int i = 0; i < S; ++i) {
    pos_vec[i] = llx[i];
    pos_vec[S + i] = lly[i];
  }
  auto t_sx = torch::tensor(sx, torch::kFloat32);
  auto t_sy = torch::tensor(sy, torch::kFloat32);
  auto t_h = torch::tensor(is_h, torch::kUInt8).to(torch::kBool);
  auto t_w = torch::tensor(weight, torch::kFloat32);

  auto run_mode = [&](bool prefix_flag) {
    LShapeElectricPotential op(db, M, N, targets, /*deterministic=*/true, prefix_flag, /*physical_calibration=*/true);
    auto pos = torch::tensor(pos_vec, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto t0 = std::chrono::steady_clock::now();
    auto energy = op.forward(pos, t_sx, t_sy, t_h, t_w);
    energy.backward();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return std::tuple{energy.detach().clone(), pos.grad().detach().clone(), ms};
  };

  auto [e_ref, g_ref, ms_ref] = run_mode(false);
  auto [e_new, g_new, ms_new] = run_mode(true);
  const double rel_e = (e_new - e_ref).abs().item<double>() / std::max(e_ref.abs().item<double>(), 1e-12);
  const double cos_sim = torch::nn::functional::cosine_similarity(
      g_new.view({1, -1}).to(torch::kFloat64), g_ref.view({1, -1}).to(torch::kFloat64)).item<double>();
  const double rel_g = (g_new.to(torch::kFloat64) - g_ref.to(torch::kFloat64)).norm().item<double>()
                       / std::max(g_ref.to(torch::kFloat64).norm().item<double>(), 1e-12);
  std::clog << "prefix_segment vs legacy (8000 segs, 128x96): legacy=" << ms_ref << "ms prefix=" << ms_new
            << "ms rel_e=" << rel_e << " rel_g=" << rel_g << " cos=" << cos_sim << "\n";
  TORCH_CHECK(rel_e <= 1e-5, "energy mismatch rel_e=", rel_e);
  TORCH_CHECK(cos_sim >= 0.999999, "grad cosine mismatch cos=", cos_sim);
  TORCH_CHECK(rel_g <= 1e-5, "grad norm mismatch rel_g=", rel_g);
}

void test_midpoint_anchor_and_physical_calibration() {
  // B1: midpoint anchor eliminates wire stretching asymmetry
  const int M = 8, N = 8;
  MacroPlaceDB db;
  db.xl = 0.0;
  db.yl = 0.0;
  db.xh = 8.0;
  db.yh = 8.0;
  LShapeTargets targets;
  targets.supply_original_h = torch::full({M, N}, 2.0f);
  targets.supply_original_v = torch::full({M, N}, 2.0f);
  targets.fix_usage_map_h = torch::zeros({M, N});
  targets.fix_usage_map_h.index_put_({6, 4}, 8.0f);  // hotspot at right end
  targets.fix_usage_map_v = torch::zeros({M, N});

  std::array<torch::Tensor, 3> gx, fwd_pos;
  for (int mode : {0, 1, 2}) {
    LShapeSegmentOp seg_op(1.0, 1.0, 1.0, true, true, mode);
    LShapeElectricPotential pot_op(db, M, N, targets, true, true, true);
    auto newx = torch::tensor({2.0f, 6.0f}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto newy = torch::tensor({4.0f, 4.0f}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto flat_from = torch::tensor({0}, torch::kInt32);
    auto flat_to = torch::tensor({1}, torch::kInt32);
    auto l_dirs = torch::tensor({static_cast<int32_t>(H_FIRST)}, torch::kInt32);
    auto segs = seg_op(newx, newy, flat_from, flat_to, l_dirs);
    auto seg_pos = torch::cat({segs.segment_llx, segs.segment_lly});
    fwd_pos[mode] = seg_pos.detach().clone();
    auto energy = pot_op.forward(seg_pos, segs.segment_size_x, segs.segment_size_y, segs.segment_is_horizontal, segs.segment_weight);
    energy.backward();
    gx[mode] = newx.grad().detach().clone();
  }
  TORCH_CHECK(torch::allclose(fwd_pos[0], fwd_pos[1], 1e-6, 1e-6));
  TORCH_CHECK(torch::allclose(fwd_pos[0], fwd_pos[2], 1e-6, 1e-6));
  // Legacy mode 0: right endpoint gets 0 gradient
  TORCH_CHECK(gx[0][1].item<float>() == 0.0f && std::abs(gx[0][0].item<float>()) > 1e-4f);
  // Midpoint mode 1: equal half-gradients, rigid translation away from right hotspot
  TORCH_CHECK(std::abs(gx[1][0].item<float>() - gx[1][1].item<float>()) < 1e-6f);
  TORCH_CHECK(std::abs((gx[1][0] + gx[1][1]).item<float>() - gx[0][0].item<float>()) < 1e-5f);
  TORCH_CHECK(gx[1][0].item<float>() > 0.0f && gx[1][1].item<float>() > 0.0f);
  // Transverse mode 2: zero x-gradient on H-segment
  TORCH_CHECK(gx[2][0].item<float>() == 0.0f && gx[2][1].item<float>() == 0.0f);

  // B4/C1: M1 skip and track-conserving resampling
  MacroPlaceDB layer_db;
  layer_db.unit_horizontal_capacities = {1.0f, 0.0f, 2.0f, 0.0f};
  layer_db.unit_vertical_capacities = {0.0f, 3.0f, 0.0f, 4.0f};
  const int gx_n = 32, gy_n = 48;
  auto cap_layer = torch::ones({4, gx_n, gy_n}, torch::kFloat32);
  cap_layer[0].fill_(100.0f);  // M1 excluded when start_layer=1
  cap_layer[1].fill_(6.0f);    // M2 (V)
  cap_layer[2].fill_(12.0f);   // M3 (H)
  cap_layer[3].fill_(8.0f);    // M4 (V)
  auto dmd_layer = torch::zeros_like(cap_layer);
  auto [sup_h, sup_v, dmd_h, dmd_v] = flows::split_gpugr_maps_by_direction(layer_db, cap_layer, dmd_layer, 1);
  (void)dmd_h;
  (void)dmd_v;
  TORCH_CHECK(torch::allclose(sup_h, torch::full({gx_n, gy_n}, 12.0f)));
  TORCH_CHECK(torch::allclose(sup_v, torch::full({gx_n, gy_n}, 14.0f)));
  const int bx = 64, by = 96;
  auto res_h = flows::resample_xy_map(sup_h, bx, by) * (static_cast<double>(gy_n) / by);
  auto res_v = flows::resample_xy_map(sup_v, bx, by) * (static_cast<double>(gx_n) / bx);
  TORCH_CHECK(std::abs(res_h[0].sum().item<double>() - sup_h[0].sum().item<double>()) < 1e-4);
  TORCH_CHECK(std::abs(res_v.select(1, 0).sum().item<double>() - sup_v.select(1, 0).sum().item<double>()) < 1e-4);

  // B5/C2: zero-cap masking and fixed macro occupancy cap
  auto cap = torch::tensor({{0.0f, 10.0f}, {10.0f, 10.0f}});
  auto fix = torch::tensor({{0.0f, 6.0f}, {6.0f, 2.0f}});
  auto macro = torch::tensor({{1.0f, 1.0f}, {1.0f, 0.0f}});
  auto seg = torch::tensor({{5.0f, 0.0f}, {2.0f, 0.0f}});
  auto comp = compute_track_rho_components(seg, cap, fix, 1.0, macro, /*physical_calibration_flag=*/true);
  TORCH_CHECK(comp.residual_tracks[0][0].item<float>() == 0.0f);
  TORCH_CHECK(comp.overflow_map[0][0].item<float>() == 0.0f);
  TORCH_CHECK(comp.utilization[0][0].item<float>() == 0.0f);
  TORCH_CHECK(std::abs(comp.initial_density_tracks[0][1].item<float>() - 10.0f) < 1e-5f);
  TORCH_CHECK(std::abs(comp.residual_tracks[0][1].item<float>() - 0.0f) < 1e-5f);
  TORCH_CHECK(std::abs(comp.residual_tracks[1][0].item<float>() - 0.2f) < 1e-5f);
}

void test_leibniz_length_grad_modes() {
  // Verify l_shape_length_grad_flag=0 (translation only), 1 (raw Leibniz), 2 (common-mode subtracted).
  const int M = 8, N = 8;
  MacroPlaceDB db;
  db.xl = 0.0;
  db.yl = 0.0;
  db.xh = 8.0;
  db.yh = 8.0;
  db.routing_grid_xl = 0.0;
  db.routing_grid_yl = 0.0;
  db.routing_grid_xh = 8.0;
  db.routing_grid_yh = 8.0;
  db.num_physical_nodes = 2;
  db.node_x = {2.0f, 6.0f};
  db.node_y = {4.0f, 4.0f};
  db.node_size_x = {0.5f, 0.5f};
  db.node_size_y = {0.5f, 0.5f};
  db.flat_net2pin_map = {0, 1};
  db.flat_net2pin_start_map = {0, 2};
  db.pin2node_map = {0, 1};
  db.pin_offset_x = {0.0f, 0.0f};
  db.pin_offset_y = {0.0f, 0.0f};

  // Mirror-symmetric hotspots around x=4.0: bins (2,4) and (5,4) with segment endpoints 2.5 and 5.5
  // -> phi(2.5) == phi(5.5) > 0 strictly by Neumann reflection symmetry:
  // mode 1 pulls endpoints together (gx[0] < 0, gx[1] > 0), while mode 2 cancels common mode to 0!
  LShapeTargets targets;
  targets.supply_original_h = torch::full({M, N}, 2.0f);
  targets.supply_original_v = torch::full({M, N}, 2.0f);
  targets.fix_usage_map_h = torch::zeros({M, N});
  targets.fix_usage_map_h.index_put_({2, 4}, 6.0f);
  targets.fix_usage_map_h.index_put_({5, 4}, 6.0f);
  targets.fix_usage_map_v = torch::zeros({M, N});

  auto pin_off_x = torch::zeros({2}, torch::kFloat32);
  auto pin_off_y = torch::zeros({2}, torch::kFloat32);
  auto pin2node = torch::tensor({0, 1}, torch::kLong);
  auto flat_node2pin = torch::tensor({0, 1}, torch::kInt32);
  auto flat_node2pin_start = torch::tensor({0, 1, 2}, torch::kInt32);
  PinPos pin_pos_op(pin_off_x, pin_off_y, pin2node, flat_node2pin, flat_node2pin_start, 2);

  auto flat_net2pin = torch::tensor({0, 1}, torch::kInt32);
  auto flat_net2pin_start = torch::tensor({0, 2}, torch::kInt32);
  SteinerTopo steiner_op(flat_net2pin, flat_net2pin_start, 100);
  {
    torch::NoGradGuard ng;
    auto init_pin = torch::tensor({2.5f, 5.5f, 4.5f, 4.5f}, torch::kFloat32);
    steiner_op.rebuild_tree(init_pin, false);
  }

  std::array<torch::Tensor, 3> grads;
  for (int mode : {0, 1, 2}) {
    PlaceOptConfig cfg;
    cfg.device.deterministic_flag = true;
    cfg.l_shape.l_shape_prefix_kernel_flag = true;
    cfg.l_shape.l_shape_midpoint_anchor_flag = 1;
    cfg.l_shape.l_shape_length_grad_flag = mode;
    cfg.l_shape.l_shape_physical_calibration_flag = true;
    LShapeRoutabilityOp op(db, cfg, 1.0, M, N, targets);
    auto pos = torch::tensor({2.5f, 5.5f, 4.5f, 4.5f}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto cost = op.forward(pos, steiner_op, pin_pos_op);
    cost.backward();
    grads[mode] = pos.grad().detach().clone();
  }
  // Mode 1 adds opposite shortening forces on x0 and x1 relative to mode 0
  const double d0_m1 = (grads[1][0] - grads[0][0]).item<double>();
  const double d1_m1 = (grads[1][1] - grads[0][1]).item<double>();
  TORCH_CHECK(d0_m1 < -1e-4 && d1_m1 > 1e-4, "mode 1 Leibniz should pull endpoints inward: d0=", d0_m1, " d1=", d1_m1);
  // Mode 2 cancels common-mode when endpoints have identical potential
  const double d0_m2 = std::abs((grads[2][0] - grads[0][0]).item<double>());
  const double d1_m2 = std::abs((grads[2][1] - grads[0][1]).item<double>());
  TORCH_CHECK(d0_m2 < 1e-4 && d1_m2 < 1e-4, "mode 2 common-mode subtraction should cancel symmetric hotspot clumping");
}

}  // namespace

int main() {
  torch::set_num_threads(2);
  test_exactness_and_adjoint_float64();
  test_score_soft_2pin_equivalence();
  test_l_shape_electric_potential_equivalence_vs_legacy();
  test_midpoint_anchor_and_physical_calibration();
  test_leibniz_length_grad_modes();
  std::cout << "test_prefix_segment PASSED\n";
  return 0;
}
