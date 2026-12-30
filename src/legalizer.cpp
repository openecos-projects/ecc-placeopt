#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/flows/star_tdp.h>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/ops/abacus_legalize/abacus_legalize.h>
#include <ecc_placeopt/ops/detailed_place/detailed_place_op.h>
#include <ecc_placeopt/ops/gpugr/gpugr.h>
#include <ecc_placeopt/ops/greedy_legalize/greedy_legalize.h>
#include <ecc_placeopt/ops/legality_check/legality_check.h>
#include <ecc_placeopt/ops/macro_legalize/macro_legalize.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/macro_exclusion/row_gap_blockage.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/runtime_profile.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ecc_placeopt {

namespace {

[[noreturn]] void unsupported(const std::string& what) {
  throw std::runtime_error("ecc-placeopt: " + what + " is not migrated yet");
}

double elapsed(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

std::vector<int64_t> prime_factorization(int64_t num) {
  std::vector<int64_t> factors;
  while (num != 1) {
    for (int64_t i = 2; i <= num; ++i) {
      if (num % i == 0) {
        factors.push_back(i);
        num /= i;
        break;
      }
    }
  }
  return factors;
}

void reject_unsupported_legalize_flags(const PlaceOptConfig& cfg) {
  if (cfg.gp.m2_pg_rail_legalization_blockage_flag) unsupported("M2 PG rail legalization");
  if (cfg.gp.m2_pa_refine_flag) unsupported("M2 PA refine");
  if (cfg.gp.egr_padding_flag) unsupported("EGR padding");
  if (cfg.gp.post_legalization_adaptive_padding_flag
      && cfg.gp.post_legalization_padding_rounds > 1) {
    unsupported("post-legalization adaptive padding");
  }
}

}  // namespace

std::shared_ptr<ops::LegalityCheck> make_legality_check(const MacroPlaceDB& placedb,
                                                        const PlaceDataCollection& data) {
  return std::make_shared<ops::LegalityCheck>(
      data.geom.node_size_x, data.geom.node_size_y, data.geom.flat_region_boxes,
      data.geom.flat_region_boxes_start, data.geom.node2fence_region_map,
      data.fp_info, placedb.num_terminals, placedb.num_movable_nodes());
}

double compute_legalize_effective_utilization(double core_area,
                                              double movable_area,
                                              double fixed_obstacle_area,
                                              double total_space_area) {
  const double safe_core = std::max(1.0, core_area);
  const double safe_fixed = std::max(0.0, fixed_obstacle_area);
  double placeable = safe_core;
  if (total_space_area > 0.0 && total_space_area < safe_core - 1.0e-6) {
    placeable = total_space_area;
  } else if (safe_fixed > 0.0 && safe_fixed < safe_core - 1.0) {
    placeable = safe_core - safe_fixed;
  } else if (total_space_area > 0.0) {
    placeable = total_space_area;
  }
  placeable = std::max(1.0, placeable);
  return std::max(0.0, movable_area) / placeable;
}

std::vector<std::pair<double, double>> solve_connected_chain_targets(
    int k,
    const std::vector<std::pair<double, double>>& init_pos,
    const std::vector<CriticalChainInternalEdge>& internal_edges,
    const std::vector<CriticalChainExternalAnchor>& external_anchors,
    double anchor_damping) {
  if (k < 2 || k > 32 || static_cast<int>(init_pos.size()) != k) {
    return {};
  }
  const int cols = k + 2;
  std::vector<double> mat(static_cast<size_t>(k * cols), 0.0);
  auto M = [&](int r, int c) -> double& { return mat[static_cast<size_t>(r * cols + c)]; };
  double max_diag = 0.0;
  for (const auto& e : internal_edges) {
    if (e.u < 0 || e.u >= k || e.v < 0 || e.v >= k || e.u == e.v) continue;
    if (!std::isfinite(e.weight) || e.weight <= 0.0) continue;
    if (!std::isfinite(e.offset_x) || !std::isfinite(e.offset_y)) continue;
    M(e.u, e.u) += e.weight;
    M(e.v, e.v) += e.weight;
    M(e.u, e.v) -= e.weight;
    M(e.v, e.u) -= e.weight;
    M(e.u, k) -= e.weight * e.offset_x;
    M(e.v, k) += e.weight * e.offset_x;
    M(e.u, k + 1) -= e.weight * e.offset_y;
    M(e.v, k + 1) += e.weight * e.offset_y;
  }
  for (const auto& a : external_anchors) {
    if (a.u < 0 || a.u >= k) continue;
    if (!std::isfinite(a.weight) || a.weight <= 0.0) continue;
    if (!std::isfinite(a.target_x) || !std::isfinite(a.target_y)) continue;
    M(a.u, a.u) += a.weight;
    M(a.u, k) += a.weight * a.target_x;
    M(a.u, k + 1) += a.weight * a.target_y;
  }
  for (int i = 0; i < k; ++i) {
    if (M(i, i) > max_diag) max_diag = M(i, i);
  }
  const double eps = std::max(anchor_damping, 1.0e-9) * std::max(1.0, max_diag);
  for (int i = 0; i < k; ++i) {
    if (!std::isfinite(init_pos[static_cast<size_t>(i)].first) ||
        !std::isfinite(init_pos[static_cast<size_t>(i)].second)) {
      return {};
    }
    M(i, i) += eps;
    M(i, k) += eps * init_pos[static_cast<size_t>(i)].first;
    M(i, k + 1) += eps * init_pos[static_cast<size_t>(i)].second;
  }

  // Exact Gaussian elimination with partial pivoting on dynamic k x (k + 2) system.
  for (int col = 0; col < k; ++col) {
    int piv = col;
    double best = std::abs(M(col, col));
    for (int row = col + 1; row < k; ++row) {
      const double v = std::abs(M(row, col));
      if (v > best) {
        best = v;
        piv = row;
      }
    }
    if (!std::isfinite(best) || best < 1.0e-18) return {};
    if (piv != col) {
      for (int j = col; j < cols; ++j) std::swap(M(col, j), M(piv, j));
    }
    const double diag = M(col, col);
    for (int row = col + 1; row < k; ++row) {
      const double factor = M(row, col) / diag;
      M(row, col) = 0.0;
      for (int j = col + 1; j < cols; ++j) {
        M(row, j) -= factor * M(col, j);
      }
    }
  }

  std::vector<std::pair<double, double>> out(static_cast<size_t>(k));
  for (int i = k - 1; i >= 0; --i) {
    double sx = M(i, k);
    double sy = M(i, k + 1);
    for (int j = i + 1; j < k; ++j) {
      sx -= M(i, j) * out[static_cast<size_t>(j)].first;
      sy -= M(i, j) * out[static_cast<size_t>(j)].second;
    }
    const double xi = sx / M(i, i);
    const double yi = sy / M(i, i);
    if (!std::isfinite(xi) || !std::isfinite(yi)) return {};
    out[static_cast<size_t>(i)] = {xi, yi};
  }
  return out;
}

namespace {

std::vector<double> solve_1d_spd_system(int k, std::vector<double>& mat, const std::vector<double>& rhs) {
  const int cols = k + 1;
  std::vector<double> aug(static_cast<size_t>(k * cols), 0.0);
  auto A = [&](int r, int c) -> double& { return aug[static_cast<size_t>(r * cols + c)]; };
  for (int r = 0; r < k; ++r) {
    for (int c = 0; c < k; ++c) A(r, c) = mat[static_cast<size_t>(r * k + c)];
    A(r, k) = rhs[static_cast<size_t>(r)];
  }
  for (int col = 0; col < k; ++col) {
    int piv = col;
    double best = std::abs(A(col, col));
    for (int row = col + 1; row < k; ++row) {
      const double v = std::abs(A(row, col));
      if (v > best) { best = v; piv = row; }
    }
    if (!std::isfinite(best) || best < 1.0e-18) return {};
    if (piv != col) {
      for (int j = col; j < cols; ++j) std::swap(A(col, j), A(piv, j));
    }
    const double diag = A(col, col);
    for (int row = col + 1; row < k; ++row) {
      const double factor = A(row, col) / diag;
      A(row, col) = 0.0;
      for (int j = col + 1; j < cols; ++j) A(row, j) -= factor * A(col, j);
    }
  }
  std::vector<double> x(static_cast<size_t>(k), 0.0);
  for (int i = k - 1; i >= 0; --i) {
    double s = A(i, k);
    for (int j = i + 1; j < k; ++j) s -= A(i, j) * x[static_cast<size_t>(j)];
    x[static_cast<size_t>(i)] = s / A(i, i);
    if (!std::isfinite(x[static_cast<size_t>(i)])) return {};
  }
  return x;
}

}  // namespace

std::vector<std::pair<double, double>> solve_frontier_subgraph_irls(
    int k,
    const std::vector<std::pair<double, double>>& init_pos,
    const std::vector<std::tuple<int, int, double, double, double, double>>& exact_internal_terms,
    const std::vector<std::tuple<int, double, double, double, double>>& exact_external_terms,
    double row_height,
    int irls_iters,
    double anchor_damping) {
  if (k < 2 || k > 32 || static_cast<int>(init_pos.size()) != k) return {};
  std::vector<std::pair<double, double>> cur = init_pos;
  const double base_eps = std::max(0.25 * std::max(row_height, 1.0e-3), 1.0e-3);
  const int iters = std::clamp(irls_iters, 1, 12);

  for (int it = 0; it < iters; ++it) {
    // Homotopy schedule: iter 0 uses uniform quadratic warm-start so cells starting on an L1
    // kink (dx == 0 or dy == 0) cannot lock onto their initial coordinate; subsequent iterations
    // anneal smooth_eps down to base_eps for exact L1 + quadratic convergence.
    const double smooth_eps = base_eps * std::pow(2.0, std::min(4, std::max(0, iters - 1 - it)));
    std::vector<double> mx(static_cast<size_t>(k * k), 0.0), my(static_cast<size_t>(k * k), 0.0);
    std::vector<double> rx(static_cast<size_t>(k), 0.0), ry(static_cast<size_t>(k), 0.0);
    auto Mx = [&](int r, int c) -> double& { return mx[static_cast<size_t>(r * k + c)]; };
    auto My = [&](int r, int c) -> double& { return my[static_cast<size_t>(r * k + c)]; };

    for (const auto& [u, v, a, b, ox, oy] : exact_internal_terms) {
      if (u < 0 || u >= k || v < 0 || v >= k || u == v) continue;
      if (!(a > 0.0 || b > 0.0)) continue;
      const double dx = (cur[static_cast<size_t>(u)].first + ox) - cur[static_cast<size_t>(v)].first;
      const double dy = (cur[static_cast<size_t>(u)].second + oy) - cur[static_cast<size_t>(v)].second;
      const double d = std::hypot(dx, smooth_eps) + std::hypot(dy, smooth_eps);
      const double slope = std::max(0.0, a) + 2.0 * std::max(0.0, b) * d;
      const double wx = (it == 0 && iters > 1) ? slope : (slope / std::hypot(dx, smooth_eps));
      const double wy = (it == 0 && iters > 1) ? slope : (slope / std::hypot(dy, smooth_eps));
      Mx(u, u) += wx; Mx(v, v) += wx; Mx(u, v) -= wx; Mx(v, u) -= wx;
      rx[static_cast<size_t>(u)] -= wx * ox; rx[static_cast<size_t>(v)] += wx * ox;
      My(u, u) += wy; My(v, v) += wy; My(u, v) -= wy; My(v, u) -= wy;
      ry[static_cast<size_t>(u)] -= wy * oy; ry[static_cast<size_t>(v)] += wy * oy;
    }
    for (const auto& [u, tx, ty, a, b] : exact_external_terms) {
      if (u < 0 || u >= k) continue;
      if (!(a > 0.0 || b > 0.0)) continue;
      const double dx = cur[static_cast<size_t>(u)].first - tx;
      const double dy = cur[static_cast<size_t>(u)].second - ty;
      const double d = std::hypot(dx, smooth_eps) + std::hypot(dy, smooth_eps);
      const double slope = std::max(0.0, a) + 2.0 * std::max(0.0, b) * d;
      const double wx = (it == 0 && iters > 1) ? slope : (slope / std::hypot(dx, smooth_eps));
      const double wy = (it == 0 && iters > 1) ? slope : (slope / std::hypot(dy, smooth_eps));
      Mx(u, u) += wx; rx[static_cast<size_t>(u)] += wx * tx;
      My(u, u) += wy; ry[static_cast<size_t>(u)] += wy * ty;
    }

    double max_dx = 0.0, max_dy = 0.0;
    for (int i = 0; i < k; ++i) {
      max_dx = std::max(max_dx, Mx(i, i));
      max_dy = std::max(max_dy, My(i, i));
    }
    const double ex = std::max(anchor_damping, 1.0e-9) * std::max(1.0, max_dx);
    const double ey = std::max(anchor_damping, 1.0e-9) * std::max(1.0, max_dy);
    for (int i = 0; i < k; ++i) {
      Mx(i, i) += ex; rx[static_cast<size_t>(i)] += ex * init_pos[static_cast<size_t>(i)].first;
      My(i, i) += ey; ry[static_cast<size_t>(i)] += ey * init_pos[static_cast<size_t>(i)].second;
    }
    auto nx = solve_1d_spd_system(k, mx, rx);
    auto ny = solve_1d_spd_system(k, my, ry);
    if (static_cast<int>(nx.size()) != k || static_cast<int>(ny.size()) != k) return {};
    for (int i = 0; i < k; ++i) {
      cur[static_cast<size_t>(i)] = {nx[static_cast<size_t>(i)], ny[static_cast<size_t>(i)]};
    }
  }
  return cur;
}

bool try_ripple_open_row_interval(
    int64_t target_row,
    double target_x,
    double cell_width,
    double xl, double yl, double xh,
    double site_width, double row_height,
    int64_t preferred_evict_row,
    double max_neighbor_disp,
    const std::function<bool(int64_t)>& can_displace_fn,
    std::vector<std::vector<LegalRowInterval>>& rows,
    double& placed_x_out,
    std::vector<std::tuple<int64_t, double, double>>& displaced_out) {
  displaced_out.clear();
  const int64_t nrows = static_cast<int64_t>(rows.size());
  if (target_row < 0 || target_row >= nrows || !can_displace_fn ||
      !(cell_width > 0.0) || !(site_width > 0.0) || !(row_height > 0.0) ||
      xh - xl < cell_width - 1.0e-6) {
    return false;
  }
  const double tx_snap = std::clamp(
      std::round((target_x - xl) / site_width) * site_width + xl,
      xl, std::max(xl, xh - cell_width));
  const double target_y = yl + static_cast<double>(target_row) * row_height;
  auto& rc = rows[static_cast<size_t>(target_row)];

  // Locate cells strictly overlapping [tx_snap, tx_snap + cell_width].
  int64_t ov_lo = -1, ov_hi = -1;
  for (int64_t i = 0; i < static_cast<int64_t>(rc.size()); ++i) {
    if (rc[static_cast<size_t>(i)].r > tx_snap + 1.0e-6 &&
        rc[static_cast<size_t>(i)].l < tx_snap + cell_width - 1.0e-6) {
      if (ov_lo < 0) ov_lo = i;
      ov_hi = i;
    }
  }
  if (ov_lo < 0) {
    placed_x_out = tx_snap;
    return true;
  }

  auto snap_up = [&](double v) {
    return std::ceil((v - xl) / site_width - 1.0e-9) * site_width + xl;
  };
  auto snap_dn = [&](double v) {
    return std::floor((v - xl) / site_width + 1.0e-9) * site_width + xl;
  };

  // Strategy A: Intra-row horizontal ripple of 1..4 contiguous displaceable neighbors.
  {
    double best_score = std::numeric_limits<double>::infinity();
    int64_t best_i0 = -1, best_i1 = -1;
    double best_cx = tx_snap;
    std::vector<double> best_nx;

    const int64_t rc_n = static_cast<int64_t>(rc.size());
    const int64_t min_i0 = std::max<int64_t>(0, ov_lo - 2);
    const int64_t max_i1 = std::min<int64_t>(rc_n - 1, ov_hi + 2);
    for (int64_t i0 = min_i0; i0 <= ov_lo; ++i0) {
      for (int64_t i1 = ov_hi; i1 <= max_i1; ++i1) {
        const int64_t cnt = i1 - i0 + 1;
        if (cnt <= 0 || cnt > 4) continue;
        bool all_disp = true;
        double sum_w = 0.0;
        for (int64_t j = i0; j <= i1; ++j) {
          if (!can_displace_fn(rc[static_cast<size_t>(j)].nid)) {
            all_disp = false;
            break;
          }
          sum_w += (rc[static_cast<size_t>(j)].r - rc[static_cast<size_t>(j)].l);
        }
        if (!all_disp) continue;
        const double bl = snap_up((i0 > 0) ? rc[static_cast<size_t>(i0 - 1)].r : xl);
        const double br = snap_dn((i1 + 1 < rc_n) ? rc[static_cast<size_t>(i1 + 1)].l : xh);
        if (br - bl < sum_w + cell_width - 1.0e-6) continue;

        for (int64_t split = i0; split <= i1 + 1; ++split) {
          std::vector<double> cand_nx(static_cast<size_t>(cnt), 0.0);
          double cur = bl;
          bool ok = true;
          double disp_sum = 0.0;
          for (int64_t j = i0; j < split; ++j) {
            const double wj = rc[static_cast<size_t>(j)].r - rc[static_cast<size_t>(j)].l;
            const double nx = snap_up(cur);
            if (std::abs(nx - rc[static_cast<size_t>(j)].l) > max_neighbor_disp) { ok = false; break; }
            cand_nx[static_cast<size_t>(j - i0)] = nx;
            disp_sum += std::abs(nx - rc[static_cast<size_t>(j)].l);
            cur = nx + wj;
          }
          if (!ok) continue;
          const double left_end = snap_up(cur);

          cur = br;
          for (int64_t j = i1; j >= split; --j) {
            const double wj = rc[static_cast<size_t>(j)].r - rc[static_cast<size_t>(j)].l;
            const double nx = snap_dn(cur - wj);
            if (nx < bl - 1.0e-6 || std::abs(nx - rc[static_cast<size_t>(j)].l) > max_neighbor_disp) {
              ok = false;
              break;
            }
            cand_nx[static_cast<size_t>(j - i0)] = nx;
            disp_sum += std::abs(nx - rc[static_cast<size_t>(j)].l);
            cur = nx;
          }
          if (!ok) continue;
          const double right_beg = snap_dn(cur);
          if (right_beg - left_end < cell_width - 1.0e-6) continue;

          const double cx = std::clamp(tx_snap, left_end, std::max(left_end, right_beg - cell_width));
          const double score = std::abs(cx - target_x) + 0.25 * disp_sum;
          if (score < best_score) {
            best_score = score;
            best_i0 = i0;
            best_i1 = i1;
            best_cx = cx;
            best_nx = std::move(cand_nx);
          }
        }
      }
    }

    if (best_i0 >= 0) {
      for (int64_t j = best_i0; j <= best_i1; ++j) {
        const double wj = rc[static_cast<size_t>(j)].r - rc[static_cast<size_t>(j)].l;
        const double nx = best_nx[static_cast<size_t>(j - best_i0)];
        if (std::abs(nx - rc[static_cast<size_t>(j)].l) > 1.0e-6) {
          rc[static_cast<size_t>(j)].l = nx;
          rc[static_cast<size_t>(j)].r = nx + wj;
          displaced_out.emplace_back(rc[static_cast<size_t>(j)].nid, nx, target_y);
        }
      }
      placed_x_out = best_cx;
      return true;
    }
  }

  // Strategy B: Cross-row eviction of 1..2 contiguous displaceable cells into free gaps in nearby rows
  // (works even when target_row has ZERO free sites!).
  const int64_t ov_cnt = ov_hi - ov_lo + 1;
  if (ov_cnt >= 1 && ov_cnt <= 2) {
    bool all_disp = true;
    for (int64_t j = ov_lo; j <= ov_hi; ++j) {
      if (!can_displace_fn(rc[static_cast<size_t>(j)].nid)) {
        all_disp = false;
        break;
      }
    }
    if (all_disp) {
      const double bl = snap_up((ov_lo > 0) ? rc[static_cast<size_t>(ov_lo - 1)].r : xl);
      const double br = snap_dn((ov_hi + 1 < static_cast<int64_t>(rc.size()))
                                    ? rc[static_cast<size_t>(ov_hi + 1)].l : xh);
      if (br - bl >= cell_width - 1.0e-6) {
        std::vector<int64_t> cand_rows;
        if (preferred_evict_row >= 0 && preferred_evict_row < nrows && preferred_evict_row != target_row) {
          cand_rows.push_back(preferred_evict_row);
        }
        for (int64_t dr = 1; dr <= 4; ++dr) {
          for (int64_t sgn : {-1, 1}) {
            const int64_t r = target_row + sgn * dr;
            if (r >= 0 && r < nrows && r != preferred_evict_row) cand_rows.push_back(r);
          }
        }
        std::vector<std::pair<int64_t, std::vector<LegalRowInterval>>> tmp_rows;
        auto get_tmp_row = [&](int64_t r) -> std::vector<LegalRowInterval>& {
          for (auto& kv : tmp_rows) {
            if (kv.first == r) return kv.second;
          }
          tmp_rows.emplace_back(r, rows[static_cast<size_t>(r)]);
          return tmp_rows.back().second;
        };

        std::vector<std::tuple<int64_t, double, double>> evict_moves;
        bool all_evicted = true;
        for (int64_t j = ov_lo; j <= ov_hi; ++j) {
          const auto& victim = rc[static_cast<size_t>(j)];
          const double vw = victim.r - victim.l;
          int64_t best_er = -1;
          double best_ex = victim.l;
          double best_ed = std::numeric_limits<double>::infinity();
          for (int64_t er : cand_rows) {
            const double ery = yl + static_cast<double>(er) * row_height;
            const auto& erc = get_tmp_row(er);
            double prev_r = xl;
            for (size_t g = 0; g <= erc.size(); ++g) {
              const double next_l = (g < erc.size()) ? erc[g].l : xh;
              if (next_l - prev_r >= vw - 1.0e-6) {
                const double gl = snap_up(prev_r);
                const double gr = snap_dn(next_l);
                if (gr - gl >= vw - 1.0e-6) {
                  const double cx = std::clamp(
                      std::round((victim.l - xl) / site_width) * site_width + xl,
                      gl, std::max(gl, gr - vw));
                  const double d = std::abs(cx - victim.l) + std::abs(ery - target_y);
                  if (d <= max_neighbor_disp && d < best_ed) {
                    best_ed = d;
                    best_er = er;
                    best_ex = cx;
                  }
                }
              }
              if (g < erc.size()) prev_r = std::max(prev_r, erc[g].r);
            }
          }
          if (best_er < 0) {
            all_evicted = false;
            break;
          }
          auto& dst = get_tmp_row(best_er);
          LegalRowInterval velem{best_ex, best_ex + vw, victim.nid};
          auto ins = std::lower_bound(dst.begin(), dst.end(), velem,
                                      [](const LegalRowInterval& a, const LegalRowInterval& b) { return a.l < b.l; });
          dst.insert(ins, velem);
          evict_moves.emplace_back(victim.nid, best_ex, yl + static_cast<double>(best_er) * row_height);
        }
        if (all_evicted) {
          for (auto& kv : tmp_rows) {
            rows[static_cast<size_t>(kv.first)] = std::move(kv.second);
          }
          rc.erase(rc.begin() + static_cast<std::ptrdiff_t>(ov_lo),
                   rc.begin() + static_cast<std::ptrdiff_t>(ov_hi + 1));
          placed_x_out = std::clamp(tx_snap, bl, std::max(bl, br - cell_width));
          displaced_out = std::move(evict_moves);
          return true;
        }
      }
    }
  }
  return false;
}

bool refresh_chain_baseline_if_epoch_stale(
    ChainWaveTimingBaseline& baseline,
    uint64_t current_route_epoch,
    const std::function<std::optional<std::pair<double, double>>()>& eval_fn) {
  if (current_route_epoch == baseline.route_epoch) return false;
  baseline.route_epoch = current_route_epoch;
  if (!eval_fn) return false;
  if (const auto fresh = eval_fn()) {
    baseline.wns = fresh->first;
    baseline.tns = fresh->second;
    return true;
  }
  return false;
}

ConnectedChainRelocateResult try_relocate_connected_chain_whitespace(
    const std::vector<int64_t>& chain_nodes,
    const std::vector<double>& chain_widths,
    const std::vector<std::pair<double, double>>& init_pos,
    const std::vector<CriticalChainInternalEdge>& internal_edges,
    const std::vector<CriticalChainExternalAnchor>& external_anchors,
    const std::vector<std::tuple<int, int, double, double, double, double>>& exact_internal_terms,
    const std::vector<std::tuple<int, double, double, double, double>>& exact_external_terms,
    std::vector<std::vector<LegalRowInterval>>& rows,
    double xl, double yl, double xh, double yh,
    double site_width, double row_height,
    double max_hop_step,
    double min_improve_ratio,
    const std::function<bool(int64_t)>& can_displace_fn,
    std::vector<std::tuple<int64_t, double, double>>* displaced_neighbors_out,
    const std::function<bool(const std::vector<std::tuple<int64_t, double, double>>&)>& validate_ripple_fn) {
  ConnectedChainRelocateResult res;
  if (displaced_neighbors_out) displaced_neighbors_out->clear();
  const int k = static_cast<int>(chain_nodes.size());
  const int64_t nrows = static_cast<int64_t>(rows.size());
  if (k < 2 || k > 32 || static_cast<int>(chain_widths.size()) != k ||
      static_cast<int>(init_pos.size()) != k || nrows <= 0 ||
      site_width <= 0.0 || row_height <= 0.0 ||
      (external_anchors.empty() && exact_external_terms.empty())) {
    return res;
  }

  auto eval_exact_cost = [&](const std::vector<std::pair<double, double>>& p) -> double {
    double cost = 0.0;
    for (const auto& [u, v, a, b, ox, oy] : exact_internal_terms) {
      const double d = std::abs((p[static_cast<size_t>(u)].first + ox) - p[static_cast<size_t>(v)].first) +
                       std::abs((p[static_cast<size_t>(u)].second + oy) - p[static_cast<size_t>(v)].second);
      cost += a * d + b * d * d;
    }
    for (const auto& [u, tx, ty, a, b] : exact_external_terms) {
      const double d = std::abs(p[static_cast<size_t>(u)].first - tx) +
                       std::abs(p[static_cast<size_t>(u)].second - ty);
      cost += a * d + b * d * d;
    }
    return cost;
  };

  res.cost_before = eval_exact_cost(init_pos);
  if (!(res.cost_before > 0.0)) return res;

  // Prefer exact convex IRLS equilibrium over the true Manhattan+quadratic objective.
  auto targets = (!exact_external_terms.empty())
                     ? solve_frontier_subgraph_irls(k, init_pos, exact_internal_terms, exact_external_terms, row_height)
                     : solve_connected_chain_targets(k, init_pos, internal_edges, external_anchors);
  if (static_cast<int>(targets.size()) != k) {
    targets = solve_connected_chain_targets(k, init_pos, internal_edges, external_anchors);
  }
  if (static_cast<int>(targets.size()) != k) return res;

  for (int i = 0; i < k; ++i) {
    const double uw = chain_widths[static_cast<size_t>(i)];
    double tx = std::clamp(targets[static_cast<size_t>(i)].first, xl, std::max(xl, xh - uw));
    double ty = std::clamp(targets[static_cast<size_t>(i)].second, yl, std::max(yl, yh - row_height));
    const double dx = tx - init_pos[static_cast<size_t>(i)].first;
    const double dy = ty - init_pos[static_cast<size_t>(i)].second;
    const double step = std::abs(dx) + std::abs(dy);
    if (max_hop_step > 0.0 && step > max_hop_step && step > 1.0e-12) {
      const double sc = max_hop_step / step;
      tx = std::clamp(init_pos[static_cast<size_t>(i)].first + dx * sc, xl, std::max(xl, xh - uw));
      ty = std::clamp(init_pos[static_cast<size_t>(i)].second + dy * sc, yl, std::max(yl, yh - row_height));
    }
    targets[static_cast<size_t>(i)] = {tx, ty};
  }

  // Save touched rows so failure rolls back in O(k) without copying the whole chip.
  std::vector<std::pair<int64_t, std::vector<LegalRowInterval>>> saved_rows;
  auto save_row = [&](int64_t r) {
    for (const auto& kv : saved_rows) {
      if (kv.first == r) return;
    }
    saved_rows.emplace_back(r, rows[static_cast<size_t>(r)]);
  };
  auto rollback = [&]() {
    for (auto it = saved_rows.rbegin(); it != saved_rows.rend(); ++it) {
      rows[static_cast<size_t>(it->first)] = std::move(it->second);
    }
  };

  std::vector<int64_t> orig_rows(static_cast<size_t>(k), -1);
  // Remove all k subgraph cells from their current rows first so coupled cells never block each other.
  for (int i = 0; i < k; ++i) {
    const int64_t r0 = std::clamp<int64_t>(
        static_cast<int64_t>(std::llround((init_pos[static_cast<size_t>(i)].second - yl) / row_height)),
        0, nrows - 1);
    orig_rows[static_cast<size_t>(i)] = r0;
    save_row(r0);
    auto& rc = rows[static_cast<size_t>(r0)];
    auto it = std::find_if(rc.begin(), rc.end(),
                           [&](const LegalRowInterval& c) { return c.nid == chain_nodes[static_cast<size_t>(i)]; });
    if (it == rc.end()) {
      rollback();
      return res;
    }
    rc.erase(it);
  }

  // Order placement via BFS from the strongest externally-anchored seed so multi-cell chains
  // lay out contiguously along rows instead of placing both opposite endpoints first and
  // walling off the interior of the chain.
  std::vector<double> ext_w(static_cast<size_t>(k), 0.0);
  for (const auto& a : external_anchors) {
    if (a.u >= 0 && a.u < k && a.weight > 0.0) ext_w[static_cast<size_t>(a.u)] += a.weight;
  }
  for (const auto& [u, tx, ty, a, b] : exact_external_terms) {
    (void)tx; (void)ty;
    if (u >= 0 && u < k) ext_w[static_cast<size_t>(u)] += std::max(0.0, a) + std::max(0.0, b);
  }
  std::vector<std::vector<std::pair<int, double>>> int_adj(static_cast<size_t>(k));
  for (const auto& [u, v, a, b, ox, oy] : exact_internal_terms) {
    (void)ox; (void)oy;
    if (u >= 0 && u < k && v >= 0 && v < k && u != v) {
      const double w = std::max(0.0, a) + std::max(0.0, b);
      int_adj[static_cast<size_t>(u)].emplace_back(v, w);
      int_adj[static_cast<size_t>(v)].emplace_back(u, w);
    }
  }
  if (exact_internal_terms.empty()) {
    for (const auto& e : internal_edges) {
      if (e.u >= 0 && e.u < k && e.v >= 0 && e.v < k && e.u != e.v) {
        int_adj[static_cast<size_t>(e.u)].emplace_back(e.v, std::max(0.0, e.weight));
        int_adj[static_cast<size_t>(e.v)].emplace_back(e.u, std::max(0.0, e.weight));
      }
    }
  }
  for (auto& nbrs : int_adj) {
    std::sort(nbrs.begin(), nbrs.end(),
              [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
                return a.second > b.second;
              });
  }
  std::vector<int> order;
  order.reserve(static_cast<size_t>(k));
  std::vector<uint8_t> ord_vis(static_cast<size_t>(k), 0);
  while (static_cast<int>(order.size()) < k) {
    int seed = -1;
    double best_sw = -1.0;
    for (int i = 0; i < k; ++i) {
      if (!ord_vis[static_cast<size_t>(i)] && ext_w[static_cast<size_t>(i)] > best_sw) {
        best_sw = ext_w[static_cast<size_t>(i)];
        seed = i;
      }
    }
    if (seed < 0) break;
    size_t qhead = order.size();
    ord_vis[static_cast<size_t>(seed)] = 1;
    order.push_back(seed);
    while (qhead < order.size()) {
      const int cur = order[qhead++];
      for (const auto& [nb, w] : int_adj[static_cast<size_t>(cur)]) {
        (void)w;
        if (!ord_vis[static_cast<size_t>(nb)]) {
          ord_vis[static_cast<size_t>(nb)] = 1;
          order.push_back(nb);
        }
      }
    }
  }

  std::unordered_set<int64_t> protected_ids(chain_nodes.begin(), chain_nodes.end());
  std::vector<std::tuple<int64_t, double, double>> all_displaced;
  std::vector<std::pair<double, double>> cand_pos = init_pos;
  std::vector<uint8_t> is_placed(static_cast<size_t>(k), 0);
  auto eval_slot_score = [&](int i, double cx, double ry) -> double {
    // Score candidate legal slot by exact incremental pairwise cost against all external
    // anchors AND all already-placed internal neighbors (preventing chains from splitting
    // across obstacles!), plus continuous target guidance for not-yet-placed neighbors.
    double score = 0.0;
    for (const auto& [u, tx_e, ty_e, a, b] : exact_external_terms) {
      if (u != i) continue;
      const double d = std::abs(cx - tx_e) + std::abs(ry - ty_e);
      score += a * d + b * d * d;
    }
    for (const auto& [u, v, a, b, ox, oy] : exact_internal_terms) {
      if (u == i && is_placed[static_cast<size_t>(v)]) {
        const double d = std::abs((cx + ox) - cand_pos[static_cast<size_t>(v)].first) +
                         std::abs((ry + oy) - cand_pos[static_cast<size_t>(v)].second);
        score += a * d + b * d * d;
      } else if (v == i && is_placed[static_cast<size_t>(u)]) {
        const double d = std::abs((cand_pos[static_cast<size_t>(u)].first + ox) - cx) +
                         std::abs((cand_pos[static_cast<size_t>(u)].second + oy) - ry);
        score += a * d + b * d * d;
      } else if (u == i || v == i) {
        const int other = (u == i) ? v : u;
        const double sx = (u == i) ? ox : -ox;
        const double sy = (u == i) ? oy : -oy;
        const double d = std::abs((cx + sx) - targets[static_cast<size_t>(other)].first) +
                         std::abs((ry + sy) - targets[static_cast<size_t>(other)].second);
        score += 0.25 * (a * d + b * d * d);
      }
    }
    // Slight preference (2x) for staying on the target row over horizontal drift on exact
    // Manhattan cost ties keeps coupled subgraph cells co-planar for compact routing and swap polish.
    score += 1.0e-3 * std::abs(cx - targets[static_cast<size_t>(i)].first) +
             2.0e-3 * std::abs(ry - targets[static_cast<size_t>(i)].second);
    return score;
  };
  for (int i : order) {
    const double uw = chain_widths[static_cast<size_t>(i)];
    double tx = targets[static_cast<size_t>(i)].first;
    double ty = targets[static_cast<size_t>(i)].second;
    // Update continuous pull target to account for already-placed strongly coupled neighbors.
    double w_pull = 0.0, px_pull = 0.0, py_pull = 0.0;
    for (const auto& [u, v, a, b, ox, oy] : exact_internal_terms) {
      if (u == i && is_placed[static_cast<size_t>(v)]) {
        const double w = std::max(a, 0.0) + std::max(b, 0.0);
        w_pull += w;
        px_pull += w * (cand_pos[static_cast<size_t>(v)].first - ox);
        py_pull += w * (cand_pos[static_cast<size_t>(v)].second - oy);
      } else if (v == i && is_placed[static_cast<size_t>(u)]) {
        const double w = std::max(a, 0.0) + std::max(b, 0.0);
        w_pull += w;
        px_pull += w * (cand_pos[static_cast<size_t>(u)].first + ox);
        py_pull += w * (cand_pos[static_cast<size_t>(u)].second + oy);
      }
    }
    if (w_pull > 0.0) {
      const double w_ext = std::max(ext_w[static_cast<size_t>(i)], 0.0);
      tx = std::clamp((px_pull + w_ext * tx) / (w_pull + w_ext), xl, std::max(xl, xh - uw));
      ty = std::clamp((py_pull + w_ext * ty) / (w_pull + w_ext), yl, std::max(yl, yh - row_height));
    }
    const double ux0 = init_pos[static_cast<size_t>(i)].first;
    const double uy0 = init_pos[static_cast<size_t>(i)].second;
    const int64_t tr0 = std::clamp<int64_t>(
        static_cast<int64_t>(std::llround((ty - yl) / row_height)), 0, nrows - 1);

    // Precompute exact 1D convex breakpoints (tx, external anchors, placed internal neighbors)
    // so each free gap evaluates the exact minimum of eval_slot_score(i, cx, ry).
    std::vector<double> probe_xs;
    probe_xs.reserve(8);
    probe_xs.push_back(tx);
    for (const auto& [u, tx_e, ty_e, a, b] : exact_external_terms) {
      (void)ty_e; (void)a; (void)b;
      if (u == i) probe_xs.push_back(tx_e);
    }
    for (const auto& [u, v, a, b, ox, oy] : exact_internal_terms) {
      (void)a; (void)b; (void)oy;
      if (u == i && is_placed[static_cast<size_t>(v)]) {
        probe_xs.push_back(cand_pos[static_cast<size_t>(v)].first - ox);
      } else if (v == i && is_placed[static_cast<size_t>(u)]) {
        probe_xs.push_back(cand_pos[static_cast<size_t>(u)].first + ox);
      }
    }

    int64_t best_r = -1;
    double best_cx = ux0;
    double best_score = std::numeric_limits<double>::infinity();
    for (int64_t dr = -12; dr <= 12; ++dr) {
      const int64_t r = tr0 + dr;
      if (r < 0 || r >= nrows) continue;
      const double ry = yl + static_cast<double>(r) * row_height;
      const auto& rc = rows[static_cast<size_t>(r)];
      double prev_r = xl;
      for (size_t g = 0; g <= rc.size(); ++g) {
        const double next_l = (g < rc.size()) ? rc[g].l : xh;
        if (next_l - prev_r >= uw - 1.0e-6) {
          const double gl = std::ceil((prev_r - xl) / site_width - 1.0e-9) * site_width + xl;
          const double gr = std::floor((next_l - xl) / site_width + 1.0e-9) * site_width + xl;
          if (gr - gl >= uw - 1.0e-6) {
            for (double px_ref : probe_xs) {
              const double cx = std::clamp(
                  std::round((px_ref - xl) / site_width) * site_width + xl, gl, std::max(gl, gr - uw));
              const double step_u = std::abs(cx - ux0) + std::abs(ry - uy0);
              if (!(max_hop_step > 0.0) || step_u <= max_hop_step) {
                const double score = eval_slot_score(i, cx, ry);
                if (score < best_score) {
                  best_score = score;
                  best_r = r;
                  best_cx = cx;
                }
              }
            }
          }
        }
        if (g < rc.size()) prev_r = std::max(prev_r, rc[g].r);
      }
    }

    // If no direct gap is within 2*row_height of target and displaceable neighbors exist,
    // attempt dense-row horizontal ripple / cross-row eviction directly at tr0 +/- 2!
    const double best_dist_to_t =
        (best_r >= 0) ? (std::abs(best_cx - tx) + std::abs(yl + static_cast<double>(best_r) * row_height - ty))
                      : std::numeric_limits<double>::infinity();
    if (can_displace_fn && (best_r < 0 || best_dist_to_t > 2.0 * row_height)) {
      auto safe_can_disp = [&](int64_t nid) -> bool {
        return !protected_ids.count(nid) && can_displace_fn(nid);
      };
      for (int64_t dr : {0, -1, 1, -2, 2}) {
        const int64_t r = tr0 + dr;
        if (r < 0 || r >= nrows) continue;
        const double ry = yl + static_cast<double>(r) * row_height;
        if (best_r >= 0 && std::abs(ry - ty) >= best_dist_to_t) continue;
        // Snapshot candidate touched rows before ripple attempt so rejected ripples roll back cleanly.
        std::vector<std::pair<int64_t, std::vector<LegalRowInterval>>> rip_backup;
        auto backup_rip_row = [&](int64_t rr) {
          save_row(rr);
          for (const auto& kv : rip_backup) {
            if (kv.first == rr) return;
          }
          rip_backup.emplace_back(rr, rows[static_cast<size_t>(rr)]);
        };
        backup_rip_row(r);
        for (int64_t er = std::max<int64_t>(0, r - 4); er <= std::min<int64_t>(nrows - 1, r + 4); ++er) {
          backup_rip_row(er);
        }
        backup_rip_row(orig_rows[static_cast<size_t>(i)]);
        double rip_cx = ux0;
        std::vector<std::tuple<int64_t, double, double>> rip_disp;
        if (try_ripple_open_row_interval(
                r, tx, uw, xl, yl, xh, site_width, row_height,
                orig_rows[static_cast<size_t>(i)], 12.0 * row_height,
                safe_can_disp, rows, rip_cx, rip_disp)) {
          const double step_u = std::abs(rip_cx - ux0) + std::abs(ry - uy0);
          const double rip_score = eval_slot_score(i, rip_cx, ry);
          const bool rip_valid = !validate_ripple_fn || validate_ripple_fn(rip_disp);
          if (rip_valid && (!(max_hop_step > 0.0) || step_u <= max_hop_step) &&
              (best_r < 0 || rip_score < best_score)) {
            best_r = r;
            best_cx = rip_cx;
            best_score = rip_score;
            for (const auto& mv : rip_disp) {
              protected_ids.insert(std::get<0>(mv));
              all_displaced.push_back(mv);
            }
            break;
          }
          for (auto& kv : rip_backup) {
            rows[static_cast<size_t>(kv.first)] = std::move(kv.second);
          }
        }
      }
    }

    if (best_r < 0) {
      rollback();
      return res;
    }
    save_row(best_r);
    auto& dst_rc = rows[static_cast<size_t>(best_r)];
    LegalRowInterval elem{best_cx, best_cx + uw, chain_nodes[static_cast<size_t>(i)]};
    auto ins = std::lower_bound(dst_rc.begin(), dst_rc.end(), elem,
                                [](const LegalRowInterval& a, const LegalRowInterval& b) { return a.l < b.l; });
    dst_rc.insert(ins, elem);
    cand_pos[static_cast<size_t>(i)] = {best_cx, yl + static_cast<double>(best_r) * row_height};
    is_placed[static_cast<size_t>(i)] = 1;
  }

  // O(k^2) same-row topological order polish: sequential placement ordered by external anchor weight
  // can invert two subgraph cells in the same row (e.g. placing node 1 left of node 0 against an
  // obstacle). Swapping adjacent (any widths) or same-width subgraph cells strictly preserves
  // legality while eliminating intra-row wirelength inversions.
  double cur_polish_cost = eval_exact_cost(cand_pos);
  for (int pass = 0; pass < 3; ++pass) {
    bool improved_pass = false;
    for (int i = 0; i < k; ++i) {
      const int64_t ri = std::clamp<int64_t>(
          static_cast<int64_t>(std::llround((cand_pos[static_cast<size_t>(i)].second - yl) / row_height)),
          0, nrows - 1);
      for (int j = i + 1; j < k; ++j) {
        const int64_t rj = std::clamp<int64_t>(
            static_cast<int64_t>(std::llround((cand_pos[static_cast<size_t>(j)].second - yl) / row_height)),
            0, nrows - 1);
        if (ri != rj) continue;
        auto& rc = rows[static_cast<size_t>(ri)];
        int64_t idx_i = -1, idx_j = -1;
        for (int64_t s = 0; s < static_cast<int64_t>(rc.size()); ++s) {
          if (rc[static_cast<size_t>(s)].nid == chain_nodes[static_cast<size_t>(i)]) idx_i = s;
          if (rc[static_cast<size_t>(s)].nid == chain_nodes[static_cast<size_t>(j)]) idx_j = s;
        }
        if (idx_i < 0 || idx_j < 0) continue;
        const int left_loc = (idx_i < idx_j) ? i : j;
        const int right_loc = (idx_i < idx_j) ? j : i;
        const int64_t idx_l = std::min(idx_i, idx_j);
        const int64_t idx_r = std::max(idx_i, idx_j);
        const double wl = chain_widths[static_cast<size_t>(left_loc)];
        const double wr = chain_widths[static_cast<size_t>(right_loc)];
        double new_x_for_right = 0.0;
        double new_x_for_left = 0.0;
        bool legal_swap = false;
        if (idx_r == idx_l + 1) {
          // Adjacent in row: swap inside combined span [L, R] for arbitrary widths!
          const double span_l = rc[static_cast<size_t>(idx_l)].l;
          const double span_r = rc[static_cast<size_t>(idx_r)].r;
          new_x_for_right = span_l;
          new_x_for_left = span_r - wl;
          const bool aligned_l = std::abs((new_x_for_left - xl) / site_width -
                                          std::round((new_x_for_left - xl) / site_width)) < 1.0e-4;
          if (aligned_l && new_x_for_right + wr <= new_x_for_left + 1.0e-6) {
            legal_swap = true;
          }
        } else if (std::abs(wl - wr) < 1.0e-6) {
          // Equal width anywhere in the same row
          new_x_for_right = rc[static_cast<size_t>(idx_l)].l;
          new_x_for_left = rc[static_cast<size_t>(idx_r)].l;
          legal_swap = true;
        }
        if (!legal_swap) continue;
        const double ry = yl + static_cast<double>(ri) * row_height;
        const double step_l = std::abs(new_x_for_left - init_pos[static_cast<size_t>(left_loc)].first) +
                              std::abs(ry - init_pos[static_cast<size_t>(left_loc)].second);
        const double step_r = std::abs(new_x_for_right - init_pos[static_cast<size_t>(right_loc)].first) +
                              std::abs(ry - init_pos[static_cast<size_t>(right_loc)].second);
        if (max_hop_step > 0.0 && (step_l > max_hop_step || step_r > max_hop_step)) continue;
        const auto old_pl = cand_pos[static_cast<size_t>(left_loc)];
        const auto old_pr = cand_pos[static_cast<size_t>(right_loc)];
        cand_pos[static_cast<size_t>(left_loc)].first = new_x_for_left;
        cand_pos[static_cast<size_t>(right_loc)].first = new_x_for_right;
        const double trial_cost = eval_exact_cost(cand_pos);
        if (trial_cost < cur_polish_cost - 1.0e-9) {
          cur_polish_cost = trial_cost;
          rc[static_cast<size_t>(idx_l)] = {new_x_for_right, new_x_for_right + wr,
                                            chain_nodes[static_cast<size_t>(right_loc)]};
          rc[static_cast<size_t>(idx_r)] = {new_x_for_left, new_x_for_left + wl,
                                            chain_nodes[static_cast<size_t>(left_loc)]};
          improved_pass = true;
        } else {
          cand_pos[static_cast<size_t>(left_loc)] = old_pl;
          cand_pos[static_cast<size_t>(right_loc)] = old_pr;
        }
      }
    }
    if (!improved_pass) break;
  }

  const double new_cost = cur_polish_cost;
  if (!(new_cost < res.cost_before * (1.0 - std::max(0.0, min_improve_ratio)))) {
    rollback();
    return res;
  }
  res.moved = true;
  res.cost_after = new_cost;
  res.new_pos = std::move(cand_pos);
  if (displaced_neighbors_out) *displaced_neighbors_out = std::move(all_displaced);
  return res;
}

std::optional<DMetricLegalizeOptions> build_d_metric_legalize_options(
    const PlaceOptConfig& cfg, const MacroPlaceDB& db, PlaceObj* model,
    const ops::PinPos* pin_pos_op, const torch::Tensor& pos,
    torch::ScalarType target_dtype) {
  if (!cfg.timing.star.d_metric_legalize || !model || !model->star_tdp || !model->star_tdp->active()
      || !model->precondition || !model->precondition->last_d_metric_base.defined()
      || !model->precondition->last_d_metric_timing_x.defined()
      || !model->precondition->last_d_metric_timing_y.defined()) {
    return std::nullopt;
  }
  torch::NoGradGuard no_grad;
  auto d_base = model->precondition->last_d_metric_base;
  auto d_tx = model->precondition->last_d_metric_timing_x;
  auto d_ty = model->precondition->last_d_metric_timing_y;
  const double alpha_lg = model->last_star_step_alpha();
  const int64_t num_nodes = db.num_nodes();
  const int64_t m_cnt = db.num_movable_nodes();
  if (d_base.numel() < num_nodes || d_tx.numel() < num_nodes || d_ty.numel() < num_nodes) {
    return std::nullopt;
  }
  if (model->star_tdp->config().load_geometry != ops::StarLoadGeometry::Pair
      && alpha_lg > 0.0 && pin_pos_op != nullptr && pos.defined()) {
    const auto sec_hess = model->star_tdp->curvature(
        (*pin_pos_op)(pos.detach()), model->gamma.item<double>(), alpha_lg,
        /*force_pair_load=*/true);
    if (sec_hess.defined() && sec_hess.numel() >= 2 * num_nodes) {
      d_tx = torch::maximum(
          d_tx, (d_base + sec_hess.narrow(0, 0, num_nodes).to(d_base.device(), d_base.scalar_type())).clamp_min(1.0));
      d_ty = torch::maximum(
          d_ty, (d_base + sec_hess.narrow(0, num_nodes, num_nodes).to(d_base.device(), d_base.scalar_type())).clamp_min(1.0));
    }
  }
  const double base_max_w = std::max(cfg.timing.star.d_metric_legalize_max_weight, 1.0);
  const double core_area_leg = std::max(1.0, static_cast<double>(db.xh - db.xl) * static_cast<double>(db.yh - db.yl));
  const double raw_util_leg = compute_legalize_effective_utilization(
      core_area_leg, static_cast<double>(db.total_movable_node_area),
      static_cast<double>(db.total_fixed_node_area), static_cast<double>(db.total_space_area));
  // Continuous whitespace-attenuated D-metric anchoring: strong protection when whitespace is
  // abundant, smoothly relaxing toward neutral on dense dies (eliminating both binary density
  // cliffs and over-anchoring legalization HPWL jumps).
  const double ws_factor = std::clamp((0.95 - raw_util_leg) / 0.20, 0.0, 1.0);
  const double max_w = cfg.timing.star.exact_egr_rc_calibration
                           ? std::max(1.0, base_max_w * (0.5 + ws_factor))
                           : base_max_w;
  const double eff_anchor_boost =
      cfg.timing.star.exact_egr_rc_calibration
          ? (cfg.timing.star.d_metric_legalize_anchor_boost * (0.5 + ws_factor))
          : cfg.timing.star.d_metric_legalize_anchor_boost;
  const auto denom = d_base.detach().to(torch::kFloat32).clamp_min(1.0);
  auto ex = (d_tx.detach().to(torch::kFloat32) / denom).clamp(1.0, max_w);
  auto ey = (d_ty.detach().to(torch::kFloat32) / denom).clamp(1.0, max_w);
  if (m_cnt < num_nodes) {
    ex.narrow(0, m_cnt, num_nodes - m_cnt).fill_(1.0f);
    ey.narrow(0, m_cnt, num_nodes - m_cnt).fill_(1.0f);
  }
  const auto e_iso = torch::maximum(ex, ey).to(torch::kCPU, target_dtype).contiguous();
  const auto emax_m = (m_cnt > 0) ? torch::maximum(ex.narrow(0, 0, m_cnt), ey.narrow(0, 0, m_cnt)) : torch::Tensor();
  const int64_t tier_cnt = (m_cnt > 0) ? (emax_m >= 1.41421356).sum().item<int64_t>() : 0;
  const double max_ex = (m_cnt > 0) ? ex.narrow(0, 0, m_cnt).max().item<double>() : 1.0;
  const double max_ey = (m_cnt > 0) ? ey.narrow(0, 0, m_cnt).max().item<double>() : 1.0;
  std::clog << "D-metric legalization active: tier>=1 movable=" << tier_cnt << "/" << m_cnt
            << ", max_ex=" << max_ex << ", max_ey=" << max_ey
            << ", anchor_boost=" << eff_anchor_boost << "\n";
  return DMetricLegalizeOptions{e_iso, eff_anchor_boost};
}

std::optional<NamedDMetricWeights> capture_named_d_metric_weights(
    const PlaceOptConfig& cfg, const MacroPlaceDB& db, PlaceObj* model,
    const ops::PinPos* pin_pos_op, const torch::Tensor& pos) {
  const auto opts = build_d_metric_legalize_options(cfg, db, model, pin_pos_op, pos, torch::kFloat64);
  if (!opts || !opts->node_weights.defined()) return std::nullopt;
  const auto w_cpu = opts->node_weights.to(torch::kCPU, torch::kFloat64).contiguous();
  const double* w_ptr = w_cpu.data_ptr<double>();
  const int64_t m_cnt = std::min<int64_t>(db.num_movable_nodes(),
                                          std::min<int64_t>(w_cpu.numel(), static_cast<int64_t>(db.node_names.size())));
  NamedDMetricWeights out;
  out.anchor_boost = opts->anchor_boost;
  out.max_weight = std::max(cfg.timing.star.d_metric_legalize_max_weight, 1.0);
  out.movable_weights.reserve(static_cast<std::size_t>(m_cnt));
  for (int64_t i = 0; i < m_cnt; ++i) {
    if (std::isfinite(w_ptr[i]) && w_ptr[i] > 1.0 + 1e-6) {
      out.movable_weights.emplace(db.node_names[static_cast<std::size_t>(i)], w_ptr[i]);
    }
  }
  return out;
}

std::optional<DMetricLegalizeOptions> resolve_named_d_metric_weights(
    const NamedDMetricWeights& named, const MacroPlaceDB& db,
    torch::ScalarType target_dtype) {
  if (named.movable_weights.empty()) return std::nullopt;
  const int64_t num_nodes = db.num_nodes();
  const int64_t m_cnt = std::min<int64_t>(db.num_movable_nodes(), static_cast<int64_t>(db.node_names.size()));
  auto weights = torch::ones({num_nodes}, torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU));
  double* w_ptr = weights.data_ptr<double>();
  int64_t tier_cnt = 0;
  double max_w = 1.0;
  for (int64_t i = 0; i < m_cnt; ++i) {
    const auto it = named.movable_weights.find(db.node_names[static_cast<std::size_t>(i)]);
    if (it != named.movable_weights.end()) {
      const double w = std::clamp(it->second, 1.0, std::max(named.max_weight, 1.0));
      w_ptr[i] = w;
      if (w >= 1.41421356) ++tier_cnt;
      if (w > max_w) max_w = w;
    }
  }
  if (max_w <= 1.0 + 1e-6) return std::nullopt;
  std::clog << "D-metric legalization resolved (terminal): tier>=1 movable=" << tier_cnt << "/" << m_cnt
            << ", max_w=" << max_w << ", anchor_boost=" << named.anchor_boost << "\n";
  return DMetricLegalizeOptions{weights.to(target_dtype).contiguous(), named.anchor_boost};
}

torch::Tensor run_ordinary_legalize(const MacroPlaceDB& placedb, const PlaceDataCollection& data,
                                    const ops::LegalityCheck& check_op, const torch::Tensor& pos_in,
                                    bool row_gap_blockages_enabled,
                                    const DMetricLegalizeOptions* d_metric) {
  ECC_PLACEOPT_PROFILE_SCOPE("legalization");
  std::optional<ops::RowGapBlockages> gaps;
  if (row_gap_blockages_enabled) gaps = ops::RowGapBlockages::build(placedb, data);

  const torch::Tensor& size_x = gaps ? gaps->node_size_x : data.geom.node_size_x;
  const torch::Tensor& size_y = gaps ? gaps->node_size_y : data.geom.node_size_y;
  const torch::Tensor& num_pins = gaps ? gaps->num_pins_in_nodes : data.geom.num_pins_in_nodes;
  const torch::Tensor& fence_map = gaps ? gaps->node2fence_region_map : data.geom.node2fence_region_map;
  const bool use_d_weights = d_metric != nullptr && d_metric->node_weights.defined()
      && d_metric->node_weights.numel() >= placedb.num_nodes();
  const torch::Tensor cell_weights = use_d_weights
      ? (gaps ? gaps->extend_weights(d_metric->node_weights) : d_metric->node_weights)
      : num_pins;
  const double anchor_boost = use_d_weights ? d_metric->anchor_boost : 0.0;
  std::optional<ops::LegalityCheck> ext_check;
  if (gaps) {
    ext_check.emplace(size_x, size_y, data.geom.flat_region_boxes, data.geom.flat_region_boxes_start,
                      fence_map, data.fp_info, gaps->num_terminals, placedb.num_movable_nodes());
  }
  const ops::LegalityCheck& active_check = ext_check ? *ext_check : check_op;
  const torch::Tensor work_pos = gaps ? gaps->extend(pos_in, data) : pos_in;

  auto make_ops_weighted = [&](int64_t greedy_num_bins_x, bool enable_d_weights,
                               const torch::Tensor& custom_w, double custom_ab) {
    const torch::Tensor& w = enable_d_weights ? custom_w : num_pins;
    const double ab = enable_d_weights ? custom_ab : 0.0;
    auto macro_op = std::make_shared<ops::MacroLegalize>(
        size_x, size_y, num_pins, data.geom.flat_region_boxes,
        data.geom.flat_region_boxes_start, fence_map, placedb.xl, placedb.yl, placedb.xh,
        placedb.yh, placedb.site_width, placedb.row_height, placedb.num_bins_x, placedb.num_bins_y,
        placedb.num_movable_nodes(), placedb.num_terminal_NIs, placedb.num_filler_nodes);
    auto greedy_op = std::make_shared<ops::GreedyLegalize>(
        size_x, size_y, w, data.geom.flat_region_boxes,
        data.geom.flat_region_boxes_start, fence_map, placedb.xl, placedb.yl, placedb.xh,
        placedb.yh, placedb.site_width, placedb.row_height, greedy_num_bins_x, 64,
        placedb.num_movable_nodes(), placedb.num_terminal_NIs, placedb.num_filler_nodes,
        enable_d_weights, ab);
    auto abacus_op = std::make_shared<ops::AbacusLegalize>(
        size_x, size_y, w, data.geom.flat_region_boxes,
        data.geom.flat_region_boxes_start, fence_map, placedb.xl, placedb.yl, placedb.xh,
        placedb.yh, placedb.site_width, placedb.row_height, 1, 64,
        placedb.num_movable_nodes(), placedb.num_terminal_NIs, placedb.num_filler_nodes,
        enable_d_weights);
    return std::make_tuple(macro_op, greedy_op, abacus_op);
  };
  auto make_ops = [&](int64_t greedy_num_bins_x, bool enable_d_weights) {
    return make_ops_weighted(greedy_num_bins_x, enable_d_weights, cell_weights, anchor_boost);
  };
  auto finish = [&](const torch::Tensor& out) { return gaps ? gaps->strip(out) : out; };
  std::clog << "Start legalization\n";
  const auto [macro_op, greedy_op, abacus_op] = make_ops(1, use_d_weights);
  auto pos1 = (*macro_op)(work_pos, work_pos);
  auto pos2 = (*greedy_op)(pos1, pos1);
  if (!active_check(pos2)) {
    std::clog << "ERROR: ordinary legality check failed in greedy legalization\n";
    if (use_d_weights) {
      // Retry with 0.5x attenuated D-metric weights & anchor_boost before abandoning
      // row-assignment timing protection on dense dies.
      const auto att_weights = (1.0 + 0.5 * (cell_weights - 1.0)).contiguous();
      const double att_anchor = 0.5 * anchor_boost;
      const auto [att_macro_op, att_greedy_op, att_abacus_op] =
          make_ops_weighted(1, true, att_weights, att_anchor);
      auto att_pos1 = (*att_macro_op)(work_pos, work_pos);
      auto att_pos2 = (*att_greedy_op)(att_pos1, att_pos1);
      if (active_check(att_pos2)) {
        std::clog << "ordinary 0.5x-attenuated D-metric Greedy legalization recovered a legal placement\n";
        auto att_pos3 = (*abacus_op)(att_pos1, att_pos2);
        if (active_check(att_pos3)) return finish(att_pos3);
        auto att_pos3b = (*att_abacus_op)(att_pos1, att_pos2);
        if (active_check(att_pos3b)) return finish(att_pos3b);
        return finish(att_pos2);
      }

      const auto [unw_macro_op, unw_greedy_op, unw_abacus_op] = make_ops(1, false);
      auto unw_pos1 = (*unw_macro_op)(work_pos, work_pos);
      auto unw_pos2 = (*unw_greedy_op)(unw_pos1, unw_pos1);
      if (active_check(unw_pos2)) {
        std::clog << "ordinary unweighted Greedy legalization recovered a legal placement\n";
        auto unw_pos3 = (*abacus_op)(unw_pos1, unw_pos2);
        if (active_check(unw_pos3)) return finish(unw_pos3);
        auto unw_pos3b = (*unw_abacus_op)(unw_pos1, unw_pos2);
        if (active_check(unw_pos3b)) return finish(unw_pos3b);
        return finish(unw_pos2);
      }
    }
    const auto [retry_macro_op, retry_greedy_op, retry_abacus_op] =
        make_ops(std::max<int64_t>(1, std::min<int64_t>(placedb.num_bins_x, 64)), false);
    auto retry_pos1 = (*retry_macro_op)(work_pos, work_pos);
    auto retry_pos2 = (*retry_greedy_op)(retry_pos1, retry_pos1);
    if (active_check(retry_pos2)) {
      std::clog << "ordinary retry Greedy legalization recovered a legal placement\n";
      auto retry_pos3 = (*retry_abacus_op)(retry_pos1, retry_pos2);
      if (active_check(retry_pos3)) return finish(retry_pos3);
      std::clog << "ordinary retry Abacus legalization failed; using retry Greedy result\n";
      return finish(retry_pos2);
    }
    std::clog << "WARNING: ordinary retry Greedy legalization failed; running native row-segment repair\n";
    // Native row-segment greedy fallback: build exact site-aligned free intervals per row
    // (excluding fixed terminals/macros) and pack movable cells into the closest valid slot.
    auto repair_pos = pos1.to(torch::kCPU, torch::kFloat64).contiguous();
    const int64_t num_nodes = repair_pos.numel() / 2;
    const int64_t num_mov = placedb.num_movable_nodes();
    const int64_t num_term = gaps ? gaps->num_terminals : placedb.num_terminals;
    auto sx_cpu = size_x.to(torch::kCPU, torch::kFloat64).contiguous();
    auto sy_cpu = size_y.to(torch::kCPU, torch::kFloat64).contiguous();
    double* px = repair_pos.data_ptr<double>();
    double* py = px + num_nodes;
    const double* wx = sx_cpu.data_ptr<double>();
    const double* wy = sy_cpu.data_ptr<double>();
    const double xl = placedb.xl, yl = placedb.yl, xh = placedb.xh, yh = placedb.yh;
    const double sw = std::max(1e-9, static_cast<double>(placedb.site_width));
    const double rh = std::max(1e-9, static_cast<double>(placedb.row_height));
    const int64_t nrows = std::max<int64_t>(1, static_cast<int64_t>(std::llround((yh - yl) / rh)));

    struct Seg { double l, r; };
    std::vector<std::vector<Seg>> base_rows(static_cast<size_t>(nrows));
    for (int64_t r = 0; r < nrows; ++r) base_rows[static_cast<size_t>(r)].push_back({xl, xh});
    // Subtract fixed terminals / macros from row free segments
    for (int64_t i = num_mov; i < num_mov + num_term && i < num_nodes; ++i) {
      const double fx0 = px[i], fx1 = px[i] + wx[i];
      const double fy0 = py[i], fy1 = py[i] + wy[i];
      if (fx1 <= xl || fx0 >= xh || fy1 <= yl || fy0 >= yh) continue;
      const int64_t r0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor((fy0 - yl) / rh + 1e-9)), 0, nrows - 1);
      const int64_t r1 = std::clamp<int64_t>(static_cast<int64_t>(std::ceil((fy1 - yl) / rh - 1e-9)) - 1, 0, nrows - 1);
      for (int64_t r = r0; r <= r1; ++r) {
        std::vector<Seg> next;
        for (const auto& s : base_rows[static_cast<size_t>(r)]) {
          if (fx1 <= s.l || fx0 >= s.r) {
            next.push_back(s);
          } else {
            const double nl = std::floor((fx0 - xl) / sw) * sw + xl;
            const double nr = std::ceil((fx1 - xl) / sw) * sw + xl;
            if (nl > s.l + 1e-6) next.push_back({s.l, nl});
            if (s.r > nr + 1e-6) next.push_back({nr, s.r});
          }
        }
        base_rows[static_cast<size_t>(r)] = std::move(next);
      }
    }

    // Preserve original preferred coordinates in case zero-fragmentation pass is needed
    std::vector<double> orig_px(px, px + num_mov);
    std::vector<double> orig_py(py, py + num_mov);
    auto rows = base_rows;

    // Pass 1: row-band pref_x placement
    std::vector<int64_t> order(static_cast<size_t>(num_mov));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
      const int64_t ra = std::clamp<int64_t>(static_cast<int64_t>(std::llround((orig_py[static_cast<size_t>(a)] - yl) / rh)), 0, nrows - 1);
      const int64_t rb = std::clamp<int64_t>(static_cast<int64_t>(std::llround((orig_py[static_cast<size_t>(b)] - yl) / rh)), 0, nrows - 1);
      if (ra != rb) return ra < rb;
      return orig_px[static_cast<size_t>(a)] < orig_px[static_cast<size_t>(b)];
    });

    int64_t placed_cnt = 0;
    for (int64_t cid : order) {
      const double cw = std::ceil(wx[cid] / sw - 1e-9) * sw;
      const int64_t pref_r = std::clamp<int64_t>(static_cast<int64_t>(std::llround((orig_py[static_cast<size_t>(cid)] - yl) / rh)), 0, nrows - 1);
      const double pref_x = std::clamp(std::round((orig_px[static_cast<size_t>(cid)] - xl) / sw) * sw + xl, xl, std::max(xl, xh - cw));
      int64_t best_r = -1;
      size_t best_si = 0;
      double best_x = pref_x;
      double best_cost = std::numeric_limits<double>::infinity();
      for (int64_t dr = 0; dr < nrows; ++dr) {
        if (static_cast<double>(dr) * rh >= best_cost) break;
        for (int sgn : {0, -1, 1}) {
          if (dr == 0 && sgn != 0) continue;
          if (dr > 0 && sgn == 0) continue;
          const int64_t r = pref_r + sgn * dr;
          if (r < 0 || r >= nrows) continue;
          const auto& segs = rows[static_cast<size_t>(r)];
          for (size_t si = 0; si < segs.size(); ++si) {
            if (segs[si].r - segs[si].l + 1e-6 < cw) continue;
            const double cx = std::clamp(pref_x, segs[si].l, segs[si].r - cw);
            const double snapped = std::floor((cx - segs[si].l) / sw + 0.5) * sw + segs[si].l;
            const double fx = std::clamp(snapped, segs[si].l, segs[si].r - cw);
            const double cost = std::abs(fx - pref_x) + static_cast<double>(dr) * rh;
            if (cost < best_cost) {
              best_cost = cost;
              best_r = r;
              best_si = si;
              best_x = fx;
            }
          }
        }
      }
      if (best_r >= 0) {
        px[cid] = best_x;
        py[cid] = yl + static_cast<double>(best_r) * rh;
        auto& segs = rows[static_cast<size_t>(best_r)];
        const Seg old = segs[best_si];
        segs.erase(segs.begin() + static_cast<std::ptrdiff_t>(best_si));
        if (best_x > old.l + 1e-6) segs.push_back({old.l, best_x});
        if (old.r > best_x + cw + 1e-6) segs.push_back({best_x + cw, old.r});
        ++placed_cnt;
      }
    }

    // Pass 2 (zero-fragmentation widest-first interval capacity packing):
    // If Pass 1 fragmented narrow gaps on a dense (>=90%) die, assign widest cells
    // first by total unfragmented interval capacity, then compact each interval
    // preserving sorted pref_x order with exact site alignment.
    if (placed_cnt < num_mov) {
      struct IntervalBin {
        double l = 0.0, r = 0.0, rem = 0.0;
        std::vector<int64_t> cells;
      };
      std::vector<std::vector<IntervalBin>> bins(static_cast<size_t>(nrows));
      for (int64_t r = 0; r < nrows; ++r) {
        for (const auto& s : base_rows[static_cast<size_t>(r)]) {
          const double cap = std::floor((s.r - s.l) / sw + 1e-9) * sw;
          if (cap >= sw - 1e-6) bins[static_cast<size_t>(r)].push_back({s.l, s.l + cap, cap, {}});
        }
      }
      std::vector<int64_t> w_order(static_cast<size_t>(num_mov));
      std::iota(w_order.begin(), w_order.end(), 0);
      std::stable_sort(w_order.begin(), w_order.end(), [&](int64_t a, int64_t b) {
        if (wx[a] != wx[b]) return wx[a] > wx[b];
        return orig_py[static_cast<size_t>(a)] < orig_py[static_cast<size_t>(b)];
      });
      placed_cnt = 0;
      for (int64_t cid : w_order) {
        const double cw = std::ceil(wx[cid] / sw - 1e-9) * sw;
        const int64_t pref_r = std::clamp<int64_t>(static_cast<int64_t>(std::llround((orig_py[static_cast<size_t>(cid)] - yl) / rh)), 0, nrows - 1);
        const double pref_x = std::clamp(orig_px[static_cast<size_t>(cid)], xl, std::max(xl, xh - cw));
        int64_t best_r = -1;
        size_t best_bi = 0;
        double best_cost = std::numeric_limits<double>::infinity();
        for (int64_t dr = 0; dr < nrows; ++dr) {
          if (static_cast<double>(dr) * rh >= best_cost) break;
          for (int sgn : {0, -1, 1}) {
            if (dr == 0 && sgn != 0) continue;
            if (dr > 0 && sgn == 0) continue;
            const int64_t r = pref_r + sgn * dr;
            if (r < 0 || r >= nrows) continue;
            const auto& row_bins = bins[static_cast<size_t>(r)];
            for (size_t bi = 0; bi < row_bins.size(); ++bi) {
              if (row_bins[bi].rem + 1e-6 < cw) continue;
              const double cx = std::clamp(pref_x, row_bins[bi].l, row_bins[bi].r - cw);
              const double cost = std::abs(cx - pref_x) + static_cast<double>(dr) * rh;
              if (cost < best_cost) {
                best_cost = cost;
                best_r = r;
                best_bi = bi;
              }
            }
          }
        }
        if (best_r >= 0) {
          auto& b = bins[static_cast<size_t>(best_r)][best_bi];
          b.rem = std::max(0.0, b.rem - cw);
          b.cells.push_back(cid);
          ++placed_cnt;
        }
      }
      for (int64_t r = 0; r < nrows; ++r) {
        const double row_y = yl + static_cast<double>(r) * rh;
        for (auto& b : bins[static_cast<size_t>(r)]) {
          if (b.cells.empty()) continue;
          std::stable_sort(b.cells.begin(), b.cells.end(), [&](int64_t a, int64_t c) {
            return orig_px[static_cast<size_t>(a)] < orig_px[static_cast<size_t>(c)];
          });
          const size_t k = b.cells.size();
          std::vector<double> cws(k), xs(k);
          for (size_t i = 0; i < k; ++i) {
            cws[i] = std::ceil(wx[b.cells[i]] / sw - 1e-9) * sw;
            const double snapped = std::floor((orig_px[static_cast<size_t>(b.cells[i])] - b.l) / sw + 0.5) * sw + b.l;
            xs[i] = std::clamp(snapped, b.l, std::max(b.l, b.r - cws[i]));
          }
          // Forward sweep (eliminate left overlaps)
          double cur = b.l;
          for (size_t i = 0; i < k; ++i) {
            if (xs[i] < cur) xs[i] = cur;
            cur = xs[i] + cws[i];
          }
          // Backward sweep (clamp within right boundary [b.l, b.r])
          double right_lim = b.r;
          for (size_t ii = k; ii-- > 0;) {
            if (xs[ii] + cws[ii] > right_lim) xs[ii] = right_lim - cws[ii];
            right_lim = xs[ii];
          }
          for (size_t i = 0; i < k; ++i) {
            px[b.cells[i]] = xs[i];
            py[b.cells[i]] = row_y;
          }
        }
      }
    }

    auto repaired = repair_pos.to(retry_pos2.options());
    const bool repaired_legal = active_check(repaired);
    std::clog << "native row-segment repair placed " << placed_cnt << "/" << num_mov
              << " cells, legal=" << repaired_legal << "\n";
    if (repaired_legal) {
      auto smoothed = (*retry_abacus_op)(pos1, repaired);
      if (active_check(smoothed)) return finish(smoothed);
    }
    return finish(repaired);
  }
  auto pos3 = (*abacus_op)(pos1, pos2);
  if (!active_check(pos3)) {
    std::clog << "ERROR: ordinary legality check failed in abacus legalization\n";
    std::clog << "ordinary using legal greedy result\n";
    return finish(pos2);
  }
  return finish(pos3);
}

int64_t sync_row_parity_pin_offsets(const MacroPlaceDB& placedb,
                                    PlaceDataCollection& data,
                                    const torch::Tensor& pos,
                                    MacroPlaceDB* mutable_placedb) {
  torch::NoGradGuard no_grad;
  const int64_t num_nodes = placedb.num_nodes();
  const int64_t num_mov = placedb.num_movable_nodes();
  if (num_mov <= 0 || num_nodes <= 0 || placedb.row_height <= 0.0) return 0;
  if (!pos.defined() || pos.numel() < 2 * num_nodes || !data.geom.pin_offset_y.defined()) return 0;

  if (!data.geom.row_is_fs.defined() || data.geom.row_is_fs.numel() == 0) {
    if (placedb.row_is_fs.empty()) return 0;
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(data.geom.pin_offset_y.device());
    data.geom.row_is_fs = torch::from_blob(
        const_cast<uint8_t*>(placedb.row_is_fs.data()),
        {static_cast<int64_t>(placedb.row_is_fs.size())},
        torch::kUInt8).clone().to(opts_u8);
  }
  if (!data.geom.node_is_fs.defined() || data.geom.node_is_fs.numel() < num_mov) {
    std::vector<uint8_t> init_fs(static_cast<size_t>(num_mov), 0);
    const size_t n_copy = std::min(init_fs.size(), placedb.node_is_fs.size());
    for (size_t i = 0; i < n_copy; ++i) init_fs[i] = placedb.node_is_fs[i];
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(data.geom.pin_offset_y.device());
    data.geom.node_is_fs = torch::from_blob(
        init_fs.data(), {num_mov}, torch::kUInt8).clone().to(opts_u8);
  }

  const auto row_fs_cpu = data.geom.row_is_fs.detach().to(torch::kCPU, torch::kUInt8).contiguous();
  const int64_t num_rows = row_fs_cpu.numel();
  if (num_rows <= 0) return 0;

  auto node_fs_cpu = data.geom.node_is_fs.detach().to(torch::kCPU, torch::kUInt8).clone().contiguous();
  const auto pos_cpu = pos.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const auto sy_cpu = data.geom.node_size_y.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  auto poy_cpu = data.geom.pin_offset_y.detach().to(torch::kCPU, torch::kFloat64).clone().contiguous();
  const auto fn2p_cpu = data.conn.flat_node2pin_map.detach().to(torch::kCPU, torch::kInt64).contiguous();
  const auto fn2ps_cpu = data.conn.flat_node2pin_start_map.detach().to(torch::kCPU, torch::kInt64).contiguous();

  const uint8_t* row_fs = row_fs_cpu.data_ptr<uint8_t>();
  uint8_t* node_fs = node_fs_cpu.data_ptr<uint8_t>();
  const double* py = pos_cpu.data_ptr<double>() + num_nodes;
  const double* sy = sy_cpu.data_ptr<double>();
  double* poy = poy_cpu.data_ptr<double>();
  const int64_t* fn2p = fn2p_cpu.data_ptr<int64_t>();
  const int64_t* fn2ps = fn2ps_cpu.data_ptr<int64_t>();
  const int64_t num_pins = poy_cpu.numel();
  const double yl = static_cast<double>(placedb.yl);
  const double rh = static_cast<double>(placedb.row_height);

  int64_t flipped_cells = 0;
  for (int64_t u = 0; u < num_mov; ++u) {
    if (static_cast<size_t>(u) < placedb.movable_macro_mask.size()
        && placedb.movable_macro_mask[static_cast<size_t>(u)]) {
      continue;
    }
    if (static_cast<size_t>(u) < placedb.node_is_hard_macro.size()
        && placedb.node_is_hard_macro[static_cast<size_t>(u)]) {
      continue;
    }
    if (std::abs(sy[u] - rh) > 1e-3 * rh) continue;
    const int64_t r = std::clamp<int64_t>(
        static_cast<int64_t>(std::llround((py[u] - yl) / rh)), 0, num_rows - 1);
    const uint8_t target_fs = row_fs[r];
    if (target_fs != node_fs[u]) {
      const double h = sy[u];
      for (int64_t k = fn2ps[u]; k < fn2ps[u + 1]; ++k) {
        const int64_t p = fn2p[k];
        if (p >= 0 && p < num_pins) {
          poy[p] = h - poy[p];
        }
      }
      node_fs[u] = target_fs;
      ++flipped_cells;
    }
  }

  if (flipped_cells > 0) {
    data.geom.pin_offset_y.copy_(poy_cpu.to(data.geom.pin_offset_y.options()));
    data.geom.node_is_fs.copy_(node_fs_cpu.to(data.geom.node_is_fs.options()));
  }
  if (data.geom.original_pin_offset_y.defined()
      && data.geom.original_pin_offset_y.numel() == data.geom.pin_offset_y.numel()) {
    bool uninflated_y = true;
    if (data.geom.original_node_size_y.defined()
        && data.geom.original_node_size_y.numel() >= num_mov) {
      const double max_dy = (data.geom.node_size_y.slice(0, 0, num_mov)
                             - data.geom.original_node_size_y.slice(0, 0, num_mov))
                                .abs().max().item<double>();
      uninflated_y = (max_dy <= 1e-5 * rh);
    }
    if (uninflated_y) {
      data.geom.original_pin_offset_y.copy_(data.geom.pin_offset_y);
    }
  }
  if (mutable_placedb != nullptr) {
    if (static_cast<int64_t>(mutable_placedb->pin_offset_y.size()) == num_pins) {
      for (int64_t p = 0; p < num_pins; ++p) {
        mutable_placedb->pin_offset_y[static_cast<size_t>(p)] = static_cast<MacroPlaceDB::Real>(poy[p]);
      }
    }
    if (static_cast<int64_t>(mutable_placedb->node_is_fs.size()) < num_mov) {
      mutable_placedb->node_is_fs.resize(static_cast<size_t>(std::max<int64_t>(num_mov, mutable_placedb->num_physical_nodes)), 0);
    }
    for (int64_t u = 0; u < num_mov; ++u) {
      mutable_placedb->node_is_fs[static_cast<size_t>(u)] = node_fs[u];
    }
  }
  return flipped_cells;
}

torch::Tensor run_detailed_placement(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                     PlaceDataCollection& data, const ops::LegalityCheck& check_op,
                                     const torch::Tensor& pos,
                                     const flows::DetailedPlaceGuidanceFn& guidance_fn) {
  sync_row_parity_pin_offsets(placedb, data, pos);
  auto make_args = [&](int64_t num_bins_x, int64_t num_bins_y) {
    return ops::DetailedPlaceArgs{data.geom.node_size_x,
                                  data.geom.node_size_y,
                                  data.geom.flat_region_boxes,
                                  data.geom.flat_region_boxes_start,
                                  data.geom.node2fence_region_map,
                                  data.conn.flat_net2pin_map,
                                  data.conn.flat_net2pin_start_map,
                                  data.conn.pin2net_map,
                                  data.conn.flat_node2pin_map,
                                  data.conn.flat_node2pin_start_map,
                                  data.conn.pin2node_map,
                                  data.geom.pin_offset_x,
                                  data.geom.pin_offset_y,
                                  data.conn.net_mask_ignore_large_degrees,
                                  placedb.xl,
                                  placedb.yl,
                                  placedb.xh,
                                  placedb.yh,
                                  placedb.site_width,
                                  placedb.row_height,
                                  num_bins_x,
                                  num_bins_y,
                                  placedb.num_movable_nodes(),
                                  placedb.num_terminal_NIs,
                                  placedb.num_filler_nodes,
                                  data.geom.row_is_fs,
                                  data.geom.node_is_fs};
  };
  ops::GlobalSwap gs(make_args(placedb.num_bins_x / 2, placedb.num_bins_y / 2), 256, 2, "concurrent");
  ops::KReorder kr(make_args(placedb.num_bins_x, placedb.num_bins_y), 4, 2);
  ops::IndependentSetMatching ism(make_args(placedb.num_bins_x, placedb.num_bins_y), 2048, 128, 50, "concurrent");

  std::clog << "Start ABCDPlace for refinement\n";
  if (placedb.num_movable_nodes() < 2) {
    std::clog << "Too few movable cells, skip detailed placement\n";
    return pos;
  }
  torch::Tensor pos1 = pos;
  bool legal = check_op(pos1);
  std::clog << "ABCDPlace input legal flag = " << legal << "\n";
  if (!legal) return pos1;

  const double system_scale_factor = cfg.geometry.scale_factor;
  double scale_factor = system_scale_factor;
  if (system_scale_factor != 1.0) {
    const auto inv_scale_factor = static_cast<int64_t>(std::nearbyint(1.0 / system_scale_factor));
    int64_t target_inv_scale_factor = 1;
    for (int64_t factor : prime_factorization(inv_scale_factor)) {
      if (factor != 2 && factor != 5) {
        target_inv_scale_factor = inv_scale_factor;
        break;
      }
    }
    scale_factor = 1.0 / static_cast<double>(target_inv_scale_factor);
    std::clog << "Deriving from system scale factor " << system_scale_factor << " (1/" << inv_scale_factor << ")\n";
    std::clog << "Use scale factor " << scale_factor << " (1/" << target_inv_scale_factor << ") for detailed placement\n";
  }

  // Lazy CPU clones of DP ops used seamlessly when pos1 is on CUDA and StarTdp
  // guidance provides active 1st+2nd-order star_pairs (CPU-only kernels).
  std::unique_ptr<ops::KReorder> kr_cpu;
  std::unique_ptr<ops::IndependentSetMatching> ism_cpu;
  std::unique_ptr<ops::GlobalSwap> gs_cpu;
  auto ensure_cpu_ops = [&]() {
    if (!kr_cpu) {
      kr_cpu = std::make_unique<ops::KReorder>(kr.args.clone_to_cpu(), kr.K, kr.max_iters);
      ism_cpu = std::make_unique<ops::IndependentSetMatching>(
          ism.args.clone_to_cpu(), ism.batch_size, ism.set_size, ism.max_iters, ism.algorithm);
      gs_cpu = std::make_unique<ops::GlobalSwap>(
          gs.args.clone_to_cpu(), gs.batch_size, gs.max_iters, gs.algorithm);
    }
  };
  auto run_stage = [&](ops::DetailedPlaceOp& op, ops::DetailedPlaceOp* cpu_op_ptr,
                       const torch::Tensor& cur_pos,
                       const std::optional<ops::DetailedPlaceGuidance>& g) -> torch::Tensor {
    const bool need_cpu_fallback =
        cur_pos.is_cuda() && g && g->star_pairs && g->star_pairs->defined();
    if (!need_cpu_fallback) {
      auto out = op(cur_pos, scale_factor, g ? &*g : nullptr);
      sync_row_parity_pin_offsets(placedb, data, out);
      return out;
    }
    ensure_cpu_ops();
    cpu_op_ptr->args.pin_offset_y.copy_(data.geom.pin_offset_y.detach().to(torch::kCPU));
    if (cpu_op_ptr->args.node_is_fs.defined() && data.geom.node_is_fs.defined()) {
      cpu_op_ptr->args.node_is_fs.copy_(data.geom.node_is_fs.detach().to(torch::kCPU));
    }
    ops::DetailedPlaceGuidance cpu_g;
    if (g->net_weights.defined()) cpu_g.net_weights = g->net_weights.detach().to(torch::kCPU).contiguous();
    if (g->node_max_disp.defined()) cpu_g.node_max_disp = g->node_max_disp.detach().to(torch::kCPU).contiguous();
    if (g->star_pairs && g->star_pairs->defined()) cpu_g.star_pairs = g->star_pairs->to(torch::kCPU);
    auto cpu_pos = cur_pos.detach().to(torch::kCPU).clone().contiguous();
    auto cpu_out = (*cpu_op_ptr)(cpu_pos, scale_factor, &cpu_g);
    auto out = cpu_out.to(cur_pos.device()).contiguous();
    sync_row_parity_pin_offsets(placedb, data, out);
    return out;
  };

  const int64_t num_dp_iters = std::max<int64_t>(1, cfg.gp.detailed_place_iters);
  auto is_timing_regression = [](double base_wns, double base_tns, double cand_wns, double cand_tns) {
    const bool tns_worse = cand_tns < base_tns - std::max(300.0, 0.06 * std::abs(base_tns));
    const bool wns_worse = cand_wns < base_wns - std::max(12.0, 0.025 * std::abs(base_wns));
    return tns_worse || wns_worse;
  };
  bool has_best_timing = false;
  double best_wns = 0.0;
  double best_tns = 0.0;
  torch::Tensor best_pos;

  auto strip_star_pairs = [](const std::optional<ops::DetailedPlaceGuidance>& g)
      -> std::optional<ops::DetailedPlaceGuidance> {
    if (!g) return std::nullopt;
    ops::DetailedPlaceGuidance out = *g;
    out.star_pairs.reset();
    return out;
  };
  auto update_best = [&](const torch::Tensor& cand_pos, double cand_wns, double cand_tns) {
    const bool strictly_better =
        !has_best_timing
        || (cand_wns > best_wns + 1.0)
        || (cand_wns >= best_wns - 1.0 && cand_tns > best_tns + 1.0);
    if (strictly_better) {
      best_pos = cand_pos.detach().clone();
      best_wns = cand_wns;
      best_tns = cand_tns;
      has_best_timing = true;
    }
  };

  for (int64_t dp_iter = 0; dp_iter < num_dp_iters; ++dp_iter) {
    std::optional<ops::DetailedPlaceGuidance> g_kr_ism;
    std::optional<std::pair<double, double>> pre_ism_timing;
    if (guidance_fn) {
      g_kr_ism = guidance_fn(pos1, "iter" + std::to_string(dp_iter) + "_pre_kr_ism");
      pre_ism_timing = flows::last_detailed_place_eval_wns_tns();
      if (pre_ism_timing) {
        update_best(pos1, pre_ism_timing->first, pre_ism_timing->second);
      }
    }
    ops::DetailedPlaceOp* kr_cpu_raw = nullptr;
    ops::DetailedPlaceOp* ism_cpu_raw = nullptr;
    ops::DetailedPlaceOp* gs_cpu_raw = nullptr;

    // K-Reorder uses timing net_weights; ISM now uses full star_pairs with per-move
    // local Elmore slack-envelope guarding (preventing individual critical-cell regressions
    // while allowing all non-critical and timing-improving moves to commit!).
    auto g_kr_ism_nw = strip_star_pairs(g_kr_ism);
    torch::Tensor pos_before_kr1;
    if (pre_ism_timing) pos_before_kr1 = pos1.detach().clone();
    pos1 = run_stage(kr, kr_cpu_raw, pos1, g_kr_ism_nw);
    legal = check_op(pos1);
    std::clog << "K-Reorder legal flag = " << legal << "\n";
    if (!legal) return pos1;

    torch::Tensor pos_after_kr;
    if (pre_ism_timing) pos_after_kr = pos1.detach().clone();

    if (pos1.is_cuda() && g_kr_ism && g_kr_ism->star_pairs && g_kr_ism->star_pairs->defined()) {
      ensure_cpu_ops();
      ism_cpu_raw = ism_cpu.get();
    }
    pos1 = run_stage(ism, ism_cpu_raw, pos1, g_kr_ism);
    legal = check_op(pos1);
    std::clog << "Independent set matching legal flag = " << legal << "\n";
    if (!legal) return pos1;

    std::optional<ops::DetailedPlaceGuidance> g_gs_kr;
    std::optional<std::pair<double, double>> pre_gs_timing;
    if (guidance_fn) {
      g_gs_kr = guidance_fn(pos1, "iter" + std::to_string(dp_iter) + "_pre_gs_kr");
      const auto post_ism_timing = flows::last_detailed_place_eval_wns_tns();
      if (pre_ism_timing && post_ism_timing && pos_after_kr.defined() &&
          is_timing_regression(pre_ism_timing->first, pre_ism_timing->second,
                               post_ism_timing->first, post_ism_timing->second)) {
        std::clog << "[DP-TIMING-GUARD] iter" << dp_iter
                  << " ISM regressed timing (wns " << pre_ism_timing->first << " -> " << post_ism_timing->first
                  << " ps, tns " << pre_ism_timing->second << " -> " << post_ism_timing->second
                  << " ps); rolling back ISM to post-KR\n";
        pos1 = pos_after_kr;
        sync_row_parity_pin_offsets(placedb, data, pos1);
        g_gs_kr = guidance_fn(pos1, "iter" + std::to_string(dp_iter) + "_post_ism_rollback");
        pre_gs_timing = flows::last_detailed_place_eval_wns_tns();
        if (pre_gs_timing && pos_before_kr1.defined() &&
            is_timing_regression(pre_ism_timing->first, pre_ism_timing->second,
                                 pre_gs_timing->first, pre_gs_timing->second)) {
          std::clog << "[DP-TIMING-GUARD] iter" << dp_iter
                    << " KR1 also regressed timing (wns " << pre_ism_timing->first << " -> " << pre_gs_timing->first
                    << " ps); rolling back to pre-KR\n";
          pos1 = pos_before_kr1;
          sync_row_parity_pin_offsets(placedb, data, pos1);
          g_gs_kr = g_kr_ism;
          pre_gs_timing = pre_ism_timing;
        }
        if (pre_gs_timing) update_best(pos1, pre_gs_timing->first, pre_gs_timing->second);
      } else if (post_ism_timing) {
        pre_gs_timing = post_ism_timing;
        update_best(pos1, post_ism_timing->first, post_ism_timing->second);
      }
    }
    if (pos1.is_cuda() && g_gs_kr && g_gs_kr->star_pairs && g_gs_kr->star_pairs->defined()) {
      ensure_cpu_ops();
      gs_cpu_raw = gs_cpu.get();
    }
    torch::Tensor pos_before_gs;
    if (pre_gs_timing) pos_before_gs = pos1.detach().clone();
    pos1 = run_stage(gs, gs_cpu_raw, pos1, g_gs_kr);
    legal = check_op(pos1);
    std::clog << "Global swap legal flag = " << legal << "\n";
    if (!legal) return pos1;

    // If star_pairs GlobalSwap regressed timing, retry GlobalSwap with net_weights +
    // displacement caps only so DP keeps local wirelength gains without timing blowup.
    auto g_kr2_nw = strip_star_pairs(g_gs_kr);
    if (guidance_fn && pre_gs_timing && pos_before_gs.defined() &&
        g_gs_kr && g_gs_kr->star_pairs && g_gs_kr->star_pairs->defined()) {
      (void)guidance_fn(pos1, "iter" + std::to_string(dp_iter) + "_post_gs_check");
      const auto post_gs_timing = flows::last_detailed_place_eval_wns_tns();
      if (post_gs_timing &&
          is_timing_regression(pre_gs_timing->first, pre_gs_timing->second,
                               post_gs_timing->first, post_gs_timing->second)) {
        std::clog << "[DP-TIMING-GUARD] iter" << dp_iter
                  << " GS(star_pairs) regressed timing (wns " << pre_gs_timing->first << " -> " << post_gs_timing->first
                  << " ps, tns " << pre_gs_timing->second << " -> " << post_gs_timing->second
                  << " ps); retrying GS with net_weights only\n";
        sync_row_parity_pin_offsets(placedb, data, pos_before_gs);
        auto cand_pos = run_stage(gs, nullptr, pos_before_gs, g_kr2_nw);
        if (check_op(cand_pos)) {
          (void)guidance_fn(cand_pos, "iter" + std::to_string(dp_iter) + "_post_gs_nw");
          const auto nw_timing = flows::last_detailed_place_eval_wns_tns();
          if (nw_timing && !is_timing_regression(pre_gs_timing->first, pre_gs_timing->second,
                                                 nw_timing->first, nw_timing->second)) {
            pos1 = cand_pos;
            update_best(pos1, nw_timing->first, nw_timing->second);
          } else {
            pos1 = pos_before_gs;
            sync_row_parity_pin_offsets(placedb, data, pos1);
          }
        } else {
          pos1 = pos_before_gs;
          sync_row_parity_pin_offsets(placedb, data, pos1);
        }
      } else if (post_gs_timing) {
        update_best(pos1, post_gs_timing->first, post_gs_timing->second);
      }
    }

    pos1 = run_stage(kr, nullptr, pos1, g_kr2_nw);
    legal = check_op(pos1);
    std::clog << "K-Reorder legal flag = " << legal << "\n";
    if (!legal) return pos1;
  }
  // Critical-hop legal median compaction pass: pulls isolated long critical-path hops
  // legally toward their timing-adjoint weighted median (x*, y*) using exact site gaps or
  // non-critical swap partners, verified by legality check and full timing guard.
  if (guidance_fn && cfg.timing.star.exact_egr_rc_calibration) {
    auto g_hop = guidance_fn(pos1, "pre_crit_hop_compact");
    auto pre_hop_timing = flows::last_detailed_place_eval_wns_tns();
    if (pre_hop_timing && has_best_timing && best_pos.defined() &&
        is_timing_regression(best_wns, best_tns, pre_hop_timing->first, pre_hop_timing->second)) {
      std::clog << "[DP-TIMING-GUARD] restoring best legal placement before [DP-CRIT-HOP]/[DP-CRIT-CHAIN] (wns "
                << pre_hop_timing->first << " -> " << best_wns << " ps, tns "
                << pre_hop_timing->second << " -> " << best_tns << " ps)\n";
      pos1 = best_pos;
      sync_row_parity_pin_offsets(placedb, data, pos1);
      g_hop = guidance_fn(pos1, "pre_crit_hop_compact");
      pre_hop_timing = flows::last_detailed_place_eval_wns_tns();
    }
    if (pre_hop_timing) update_best(pos1, pre_hop_timing->first, pre_hop_timing->second);
    if (g_hop && g_hop->star_pairs && g_hop->star_pairs->defined() &&
        pre_hop_timing && pre_hop_timing->first < -1.0 &&
        placedb.row_height > 0.0 && placedb.site_width > 0.0) {
      const int64_t num_nodes = placedb.num_nodes();
      const int64_t num_mov = placedb.num_movable_nodes();
      const double xl = static_cast<double>(placedb.xl);
      const double yl = static_cast<double>(placedb.yl);
      const double xh = static_cast<double>(placedb.xh);
      const double yh = static_cast<double>(placedb.yh);
      const double sw = static_cast<double>(placedb.site_width);
      const double rh = static_cast<double>(placedb.row_height);
      const int64_t nrows = static_cast<int64_t>(std::floor((yh - yl) / rh + 1e-6));
      if (nrows > 0 && num_mov > 0) {
        sync_row_parity_pin_offsets(placedb, data, pos1);
        auto work = pos1.detach().to(torch::kCPU, torch::kFloat64).clone().contiguous();
        double* wx_pos = work.data_ptr<double>();
        double* wy_pos = wx_pos + num_nodes;
        const auto sz_x_t = data.geom.node_size_x.detach().to(torch::kCPU, torch::kFloat64).contiguous();
        const auto sz_y_t = data.geom.node_size_y.detach().to(torch::kCPU, torch::kFloat64).contiguous();
        const double* sx_ptr = sz_x_t.data_ptr<double>();
        const double* sy_ptr = sz_y_t.data_ptr<double>();
        const auto p2n_t = data.conn.pin2node_map.detach().to(torch::kCPU, torch::kInt64).contiguous();
        const auto fn2p_t = data.conn.flat_node2pin_map.detach().to(torch::kCPU, torch::kInt64).contiguous();
        const auto fn2ps_t = data.conn.flat_node2pin_start_map.detach().to(torch::kCPU, torch::kInt64).contiguous();
        const auto p2net_t = data.conn.pin2net_map.detach().to(torch::kCPU, torch::kInt64).contiguous();
        const auto fnet2p_t = data.conn.flat_net2pin_map.detach().to(torch::kCPU, torch::kInt64).contiguous();
        const auto fnet2ps_t = data.conn.flat_net2pin_start_map.detach().to(torch::kCPU, torch::kInt64).contiguous();
        const auto nw_t = (g_hop->net_weights.defined() && g_hop->net_weights.numel() > 0)
                              ? g_hop->net_weights.detach().to(torch::kCPU, torch::kFloat64).contiguous()
                              : torch::Tensor();
        const auto pox_t = data.geom.pin_offset_x.detach().to(torch::kCPU, torch::kFloat64).contiguous();
        const auto poy_t = data.geom.pin_offset_y.detach().to(torch::kCPU, torch::kFloat64).contiguous();
        const int64_t* p2n = p2n_t.data_ptr<int64_t>();
        const int64_t* fn2p = fn2p_t.data_ptr<int64_t>();
        const int64_t* fn2ps = fn2ps_t.data_ptr<int64_t>();
        const int64_t* p2net = p2net_t.data_ptr<int64_t>();
        const int64_t* fnet2p = fnet2p_t.data_ptr<int64_t>();
        const int64_t* fnet2ps = fnet2ps_t.data_ptr<int64_t>();
        const double* nw_ptr = nw_t.defined() ? nw_t.data_ptr<double>() : nullptr;
        const int64_t nw_len = nw_t.defined() ? nw_t.numel() : 0;
        const int64_t num_nets = fnet2ps_t.numel() - 1;
        const double* pox = pox_t.data_ptr<double>();
        const int64_t num_pins_hop = poy_t.numel();
        std::vector<double> base_poy(poy_t.data_ptr<double>(), poy_t.data_ptr<double>() + num_pins_hop);
        std::vector<uint8_t> row_fs_vec;
        std::vector<uint8_t> base_is_fs(static_cast<size_t>(num_mov), 0);
        if (data.geom.row_is_fs.defined() && data.geom.row_is_fs.numel() > 0) {
          const auto rfs_cpu = data.geom.row_is_fs.detach().to(torch::kCPU, torch::kUInt8).contiguous();
          row_fs_vec.assign(rfs_cpu.data_ptr<uint8_t>(), rfs_cpu.data_ptr<uint8_t>() + rfs_cpu.numel());
          if (data.geom.node_is_fs.defined() && data.geom.node_is_fs.numel() >= num_mov) {
            const auto nfs_cpu = data.geom.node_is_fs.detach().to(torch::kCPU, torch::kUInt8).contiguous();
            std::copy_n(nfs_cpu.data_ptr<uint8_t>(), static_cast<size_t>(num_mov), base_is_fs.begin());
          }
        }
        const bool has_row_parity = !row_fs_vec.empty();
        auto row_flip_of_y = [&](double yy) -> uint8_t {
          if (!has_row_parity) return 0;
          const int64_t r = std::clamp<int64_t>(
              static_cast<int64_t>(std::llround((yy - yl) / rh)),
              0, static_cast<int64_t>(row_fs_vec.size()) - 1);
          return row_fs_vec[static_cast<size_t>(r)];
        };
        auto is_flip_eligible = [&](int64_t u) -> bool {
          if (!has_row_parity || u < 0 || u >= num_mov) return false;
          if (static_cast<size_t>(u) < placedb.movable_macro_mask.size()
              && placedb.movable_macro_mask[static_cast<size_t>(u)]) {
            return false;
          }
          if (static_cast<size_t>(u) < placedb.node_is_hard_macro.size()
              && placedb.node_is_hard_macro[static_cast<size_t>(u)]) {
            return false;
          }
          return std::abs(sy_ptr[u] - rh) <= 1e-3 * rh;
        };
        auto eff_poy = [&](int64_t pin, int64_t node, double cand_y,
                           const std::vector<double>& cur_poy,
                           const std::vector<uint8_t>& cur_fs) -> double {
          const double py = cur_poy[static_cast<size_t>(pin)];
          if (is_flip_eligible(node) && row_flip_of_y(cand_y) != cur_fs[static_cast<size_t>(node)]) {
            return sy_ptr[node] - py;
          }
          return py;
        };
        auto commit_node_parity = [&](int64_t node, double new_y,
                                      std::vector<double>& cur_poy,
                                      std::vector<uint8_t>& cur_fs) {
          if (!is_flip_eligible(node)) return;
          const uint8_t target_fs = row_flip_of_y(new_y);
          if (target_fs != cur_fs[static_cast<size_t>(node)]) {
            const double h = sy_ptr[node];
            for (int64_t k = fn2ps[node]; k < fn2ps[node + 1]; ++k) {
              const int64_t p = fn2p[k];
              if (p >= 0 && p < num_pins_hop) {
                cur_poy[static_cast<size_t>(p)] = h - cur_poy[static_cast<size_t>(p)];
              }
            }
            cur_fs[static_cast<size_t>(node)] = target_fs;
          }
        };

        auto sp_ns_t = g_hop->star_pairs->node_start.detach().to(torch::kCPU, torch::kInt64).contiguous();
        auto sp_sp_t = g_hop->star_pairs->self_pin.detach().to(torch::kCPU, torch::kInt64).contiguous();
        auto sp_op_t = g_hop->star_pairs->other_pin.detach().to(torch::kCPU, torch::kInt64).contiguous();
        auto sp_a_t = g_hop->star_pairs->coeff_a.detach().to(torch::kCPU, torch::kFloat64).contiguous();
        auto sp_b_t = g_hop->star_pairs->coeff_b.detach().to(torch::kCPU, torch::kFloat64).contiguous();
        auto sp_ad_t = (g_hop->star_pairs->coeff_a_direct.defined() &&
                        g_hop->star_pairs->coeff_a_direct.numel() == sp_a_t.numel())
                           ? g_hop->star_pairs->coeff_a_direct.detach().to(torch::kCPU, torch::kFloat64).contiguous()
                           : torch::Tensor();
        const int64_t* sp_ns = sp_ns_t.data_ptr<int64_t>();
        const int64_t* sp_sp = sp_sp_t.data_ptr<int64_t>();
        const int64_t* sp_op = sp_op_t.data_ptr<int64_t>();
        const double* sp_a = sp_a_t.data_ptr<double>();
        const double* sp_b = sp_b_t.data_ptr<double>();
        const double* sp_a_direct = sp_ad_t.defined() ? sp_ad_t.data_ptr<double>() : nullptr;
        int64_t sp_n = std::min<int64_t>(num_mov, sp_ns_t.numel() - 1);

        auto nmd_t = (g_hop->node_max_disp.defined() && g_hop->node_max_disp.numel() >= num_mov)
                         ? g_hop->node_max_disp.detach().to(torch::kCPU, torch::kFloat64).contiguous()
                         : torch::Tensor();
        const double* nmd = nmd_t.defined() ? nmd_t.data_ptr<double>() : nullptr;

        // Build row occupancy lists (movable + fixed single-row/blocking intervals)
        using RowCell = LegalRowInterval;
        std::vector<std::vector<RowCell>> row_cells(static_cast<size_t>(nrows));
        const int64_t num_phys = num_nodes - placedb.num_filler_nodes;
        for (int64_t i = 0; i < num_phys; ++i) {
          if (i >= num_mov && i >= num_nodes - placedb.num_terminal_NIs - placedb.num_filler_nodes) continue;
          const double fx0 = wx_pos[i], fy0 = wy_pos[i];
          const double fx1 = fx0 + sx_ptr[i], fy1 = fy0 + sy_ptr[i];
          if (fx1 <= xl || fx0 >= xh || fy1 <= yl || fy0 >= yh) continue;
          const int64_t r0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor((fy0 - yl) / rh + 1e-6)), 0, nrows - 1);
          const int64_t r1 = std::clamp<int64_t>(static_cast<int64_t>(std::ceil((fy1 - yl) / rh - 1e-6)) - 1, 0, nrows - 1);
          for (int64_t r = r0; r <= r1; ++r) {
            row_cells[static_cast<size_t>(r)].push_back({fx0, fx1, i});
          }
        }
        for (auto& rc : row_cells) {
          std::sort(rc.begin(), rc.end(), [](const RowCell& a, const RowCell& b) { return a.l < b.l; });
        }

        auto has_weighted_net = [&](int64_t v) -> bool {
          if (!nw_ptr) return false;
          for (int64_t i = fn2ps[v]; i < fn2ps[v + 1]; ++i) {
            const int64_t net = p2net[fn2p[i]];
            if (net < 0 || net >= num_nets || net >= nw_len) continue;
            const int64_t deg = fnet2ps[net + 1] - fnet2ps[net];
            if (deg >= 2 && deg <= 64 && nw_ptr[net] > 1.05) return true;
          }
          return false;
        };

        auto ps_t = flows::last_detailed_place_eval_pin_slack();
        const double* ps_ptr = (ps_t.defined() && ps_t.numel() > 0) ? ps_t.data_ptr<double>() : nullptr;
        int64_t ps_len = (ps_t.defined() && ps_t.numel() > 0) ? ps_t.numel() : 0;
        const double clk_period_ps = flows::last_detailed_place_eval_clock_period_ps();
        const double non_crit_slack_floor =
            (std::isfinite(clk_period_ps) && clk_period_ps > 1.0)
                ? std::max(150.0, 0.10 * clk_period_ps)
                : 150.0;

        // Precompute per-net minimum physical pin slack for side-net regression guards.
        std::vector<double> net_min_slack(static_cast<size_t>(std::max<int64_t>(0, num_nets)),
                                          std::numeric_limits<double>::infinity());
        if (ps_ptr) {
          for (int64_t net = 0; net < num_nets; ++net) {
            double ms = std::numeric_limits<double>::infinity();
            for (int64_t j = fnet2ps[net]; j < fnet2ps[net + 1]; ++j) {
              const int64_t q = fnet2p[j];
              if (q < 0 || q >= ps_len) continue;
              const double s = ps_ptr[q];
              if (std::isfinite(s) && std::abs(s) < 1.0e14 && s < ms) ms = s;
            }
            net_min_slack[static_cast<size_t>(net)] = ms;
          }
        }

        auto is_movable_single_row = [&](int64_t u) -> bool {
          if (u < 0 || u >= num_mov) return false;
          if (std::abs(sy_ptr[u] - rh) > 1e-3 * rh) return false;
          if (nmd && nmd[u] == 0.0) return false;  // clock-locked
          return true;
        };

        auto is_non_critical = [&](int64_t v) -> bool {
          if (!is_movable_single_row(v)) return false;
          if (v >= sp_n || sp_ns[v] != sp_ns[v + 1]) return false;
          if (has_weighted_net(v)) return false;
          // Gate on true physical pin slack so cells on secondary failing/near-critical
          // paths are never swapped far away as fake "non-critical" partners.
          if (ps_ptr) {
            for (int64_t i = fn2ps[v]; i < fn2ps[v + 1]; ++i) {
              const int64_t q = fn2p[i];
              if (q < 0 || q >= ps_len) continue;
              const double s = ps_ptr[q];
              if (std::isfinite(s) && std::abs(s) < 1.0e14 && s <= non_crit_slack_floor) {
                return false;
              }
            }
          }
          return true;
        };

        // Rank critical cells by incident StarTdp cost weighted by outlier hop length (> 10*rh).
        // Tier primary critical-path cells (any incident pair with direct critical-path term
        // coeff_a_direct > 0 or quadratic RC term coeff_b > 0) ahead of pure shared-stem
        // off-critical sibling cells so long sibling hops never displace true P1 gates from Wave 0.
        struct CritHopEntry {
          bool primary_crit = false;
          double score = 0.0;
          int64_t nid = -1;
        };
        std::vector<CritHopEntry> crit_rank_entries;
        for (int64_t u = 0; u < sp_n; ++u) {
          if (sp_ns[u] == sp_ns[u + 1] || !is_movable_single_row(u)) continue;
          double max_hop = 0.0, cost_u = 0.0;
          bool has_direct_crit = false;
          for (int64_t idx = sp_ns[u]; idx < sp_ns[u + 1]; ++idx) {
            const int64_t sp = sp_sp[idx], op = sp_op[idx];
            const int64_t on = p2n[op];
            if (on == u || on < 0 || on >= num_nodes) continue;
            const double d = std::abs((wx_pos[u] + pox[sp]) - (wx_pos[on] + pox[op])) +
                             std::abs((wy_pos[u] + base_poy[static_cast<size_t>(sp)]) - (wy_pos[on] + base_poy[static_cast<size_t>(op)]));
            if (d > max_hop) max_hop = d;
            if ((sp_a_direct && sp_a_direct[idx] > 0.0) || sp_b[idx] > 0.0) has_direct_crit = true;
            cost_u += sp_a[idx] * d + sp_b[idx] * d * d;
          }
          if (max_hop > 10.0 * rh && cost_u > 0.0) {
            crit_rank_entries.push_back({has_direct_crit, cost_u * max_hop, u});
          }
        }
        std::sort(crit_rank_entries.begin(), crit_rank_entries.end(),
                  [](const CritHopEntry& a, const CritHopEntry& b) {
                    if (a.primary_crit != b.primary_crit) return a.primary_crit > b.primary_crit;
                    return a.score > b.score;
                  });
        std::vector<std::pair<double, int64_t>> crit_rank;
        crit_rank.reserve(crit_rank_entries.size());
        for (const auto& e : crit_rank_entries) {
          crit_rank.emplace_back(e.score, e.nid);
        }

        const double die_span = (xh - xl) + (yh - yl);
        const double max_hop_step = std::min(0.25 * die_span, 60.0 * rh);
        const auto weighted_median = [](std::vector<std::pair<double, double>>& pts) -> double {
          std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
          double tot = 0.0;
          for (const auto& kv : pts) tot += kv.second;
          double acc = 0.0;
          for (const auto& kv : pts) {
            acc += kv.second;
            if (acc >= 0.5 * tot) return kv.first;
          }
          return pts.back().first;
        };

        auto find_row_slot = [&](const std::vector<std::vector<RowCell>>& rows, int64_t r, int64_t nid) -> int64_t {
          const auto& rc = rows[static_cast<size_t>(r)];
          for (size_t k = 0; k < rc.size(); ++k) {
            if (rc[k].nid == nid) return static_cast<int64_t>(k);
          }
          return -1;
        };

        double cur_wns = pre_hop_timing->first;
        double cur_tns = pre_hop_timing->second;
        int64_t accepted_hops = 0;
        int64_t attempted_hops = 0;
        int64_t accepted_waves = 0;
        int64_t rejected_waves = 0;

        auto run_wave_subset = [&](size_t beg, size_t end,
                                   torch::Tensor& trial_work,
                                   std::vector<std::vector<RowCell>>& trial_rows,
                                   std::vector<double>& trial_poy,
                                   std::vector<uint8_t>& trial_fs) -> int64_t {
          double* twx = trial_work.data_ptr<double>();
          double* twy = twx + num_nodes;
          auto t_eval_star = [&](int64_t u, double ux, double uy) -> double {
            double c = 0.0;
            for (int64_t idx = sp_ns[u]; idx < sp_ns[u + 1]; ++idx) {
              const int64_t sp = sp_sp[idx], op = sp_op[idx];
              const int64_t on = p2n[op];
              if (on == u || on < 0 || on >= num_nodes) continue;
              const double sp_y = eff_poy(sp, u, uy, trial_poy, trial_fs);
              const double op_y = trial_poy[static_cast<size_t>(op)];
              const double dist = std::abs((ux + pox[sp]) - (twx[on] + pox[op])) +
                                  std::abs((uy + sp_y) - (twy[on] + op_y));
              c += sp_a[idx] * dist + sp_b[idx] * dist * dist;
            }
            return c;
          };
          auto t_eval_whpwl = [&](int64_t u, double ux, double uy) -> double {
            double total = 0.0;
            const int64_t pb = fn2ps[u], pe = fn2ps[u + 1];
            for (int64_t i = pb; i < pe; ++i) {
              const int64_t net = p2net[fn2p[i]];
              if (net < 0 || net >= num_nets) continue;
              const int64_t nb = fnet2ps[net], ne = fnet2ps[net + 1];
              const int64_t deg = ne - nb;
              if (deg < 2 || deg > 64) continue;
              double xlo = std::numeric_limits<double>::infinity();
              double xhi = -std::numeric_limits<double>::infinity();
              double ylo = std::numeric_limits<double>::infinity();
              double yhi = -std::numeric_limits<double>::infinity();
              for (int64_t j = nb; j < ne; ++j) {
                const int64_t q = fnet2p[j];
                const int64_t on = p2n[q];
                if (on < 0 || on >= num_nodes) continue;
                const double cand_y = (on == u ? uy : twy[on]);
                const double px = (on == u ? ux : twx[on]) + pox[q];
                const double py = cand_y + eff_poy(q, on, cand_y, trial_poy, trial_fs);
                if (px < xlo) xlo = px;
                if (px > xhi) xhi = px;
                if (py < ylo) ylo = py;
                if (py > yhi) yhi = py;
              }
              if (xhi >= xlo && yhi >= ylo) {
                const double w = (nw_ptr && net < nw_len) ? std::max(1.0, nw_ptr[net]) : 1.0;
                total += w * ((xhi - xlo) + (yhi - ylo));
              }
            }
            return total;
          };

          int64_t moves = 0;
          for (int sweep = 0; sweep < 2; ++sweep) {
            int64_t sweep_moves = 0;
            for (size_t idx_c = beg; idx_c < end; ++idx_c) {
              const int64_t u = crit_rank[idx_c].second;
              const double ux0 = twx[u], uy0 = twy[u], uw = sx_ptr[u];
              const int64_t ru0 = std::clamp<int64_t>(static_cast<int64_t>(std::llround((uy0 - yl) / rh)), 0, nrows - 1);
              const int64_t ku0 = find_row_slot(trial_rows, ru0, u);
              if (ku0 < 0) continue;

              std::vector<std::pair<double, double>> xs_w, ys_w;
              for (int64_t idx = sp_ns[u]; idx < sp_ns[u + 1]; ++idx) {
                const int64_t sp = sp_sp[idx], op = sp_op[idx];
                const int64_t on = p2n[op];
                if (on == u || on < 0 || on >= num_nodes) continue;
                const double tx = twx[on] + pox[op] - pox[sp];
                const double ty = twy[on] + trial_poy[static_cast<size_t>(op)] - trial_poy[static_cast<size_t>(sp)];
                const double d = std::abs(ux0 - tx) + std::abs(uy0 - ty);
                const double w = std::max(1e-9, sp_a[idx] + 2.0 * sp_b[idx] * d);
                xs_w.emplace_back(tx, w);
                ys_w.emplace_back(ty, w);
              }
              if (xs_w.empty()) continue;
              double tx_med = std::clamp(weighted_median(xs_w), xl, std::max(xl, xh - uw));
              double ty_med = std::clamp(weighted_median(ys_w), yl, std::max(yl, yh - rh));
              const double raw_step = std::abs(tx_med - ux0) + std::abs(ty_med - uy0);
              if (raw_step < 2.5 * rh) continue;
              // Note: clock-locked cells (nmd[u] == 0.0) are already excluded by is_movable_single_row(u).
              // Do NOT clamp critical outlier-hop compaction to ISM/GlobalSwap's 4-row HPWL guard
              // (nmd[u] > 0): this pass is StarTdp-directed and directly STA-verified per wave!
              const double eff_cap = max_hop_step;
              if (raw_step > 0.90 * eff_cap) {
                const double sc = (0.90 * eff_cap) / raw_step;
                tx_med = std::clamp(ux0 + (tx_med - ux0) * sc, xl, std::max(xl, xh - uw));
                ty_med = std::clamp(uy0 + (ty_med - uy0) * sc, yl, std::max(yl, yh - rh));
              }

              const double cur_cost = t_eval_star(u, ux0, uy0);
              const double cur_whpwl_u = t_eval_whpwl(u, ux0, uy0);
              const int64_t tr0 = std::clamp<int64_t>(static_cast<int64_t>(std::llround((ty_med - yl) / rh)), 0, nrows - 1);

              // Collect incident negative-slack side nets of u (not in u's StarPairCSR nets)
              // and record their current HPWL so candidate moves never worsen secondary failing paths.
              std::vector<std::pair<int64_t, double>> neg_side_nets;
              if (ps_ptr) {
                std::vector<int64_t> sp_nets;
                for (int64_t idx = sp_ns[u]; idx < sp_ns[u + 1]; ++idx) {
                  const int64_t sn = p2net[sp_sp[idx]];
                  if (sn >= 0 && sn < num_nets) sp_nets.push_back(sn);
                }
                for (int64_t i = fn2ps[u]; i < fn2ps[u + 1]; ++i) {
                  const int64_t net = p2net[fn2p[i]];
                  if (net < 0 || net >= num_nets) continue;
                  const int64_t deg = fnet2ps[net + 1] - fnet2ps[net];
                  if (deg < 2 || deg > 64) continue;
                  if (!(net_min_slack[static_cast<size_t>(net)] < 0.0)) continue;
                  if (std::find(sp_nets.begin(), sp_nets.end(), net) != sp_nets.end()) continue;
                  bool dup = false;
                  for (const auto& kv : neg_side_nets) {
                    if (kv.first == net) { dup = true; break; }
                  }
                  if (dup) continue;
                  double xlo = std::numeric_limits<double>::infinity(), xhi = -std::numeric_limits<double>::infinity();
                  double ylo = std::numeric_limits<double>::infinity(), yhi = -std::numeric_limits<double>::infinity();
                  for (int64_t j = fnet2ps[net]; j < fnet2ps[net + 1]; ++j) {
                    const int64_t q = fnet2p[j];
                    const int64_t on = p2n[q];
                    if (on < 0 || on >= num_nodes) continue;
                    const double px = (on == u ? ux0 : twx[on]) + pox[q];
                    const double py = (on == u ? uy0 : twy[on]) + trial_poy[static_cast<size_t>(q)];
                    if (px < xlo) xlo = px;
                    if (px > xhi) xhi = px;
                    if (py < ylo) ylo = py;
                    if (py > yhi) yhi = py;
                  }
                  if (xhi >= xlo && yhi >= ylo) {
                    neg_side_nets.emplace_back(net, (xhi - xlo) + (yhi - ylo));
                  }
                }
              }
              auto grows_neg_side_net = [&](double cand_x, double cand_y) -> bool {
                for (const auto& [net, old_len] : neg_side_nets) {
                  double xlo = std::numeric_limits<double>::infinity(), xhi = -std::numeric_limits<double>::infinity();
                  double ylo = std::numeric_limits<double>::infinity(), yhi = -std::numeric_limits<double>::infinity();
                  for (int64_t j = fnet2ps[net]; j < fnet2ps[net + 1]; ++j) {
                    const int64_t q = fnet2p[j];
                    const int64_t on = p2n[q];
                    if (on < 0 || on >= num_nodes) continue;
                    const double cy = (on == u ? cand_y : twy[on]);
                    const double px = (on == u ? cand_x : twx[on]) + pox[q];
                    const double py = cy + eff_poy(q, on, cy, trial_poy, trial_fs);
                    if (px < xlo) xlo = px;
                    if (px > xhi) xhi = px;
                    if (py < ylo) ylo = py;
                    if (py > yhi) yhi = py;
                  }
                  if (xhi >= xlo && yhi >= ylo && ((xhi - xlo) + (yhi - ylo)) > old_len + 1.0e-6) {
                    return true;
                  }
                }
                return false;
              };

              const auto& u_row = trial_rows[static_cast<size_t>(ru0)];
              const double u_gap_l = (ku0 > 0) ? u_row[static_cast<size_t>(ku0 - 1)].r : xl;
              const double u_gap_r = (ku0 + 1 < static_cast<int64_t>(u_row.size())) ? u_row[static_cast<size_t>(ku0 + 1)].l : xh;

              double best_cost = cur_cost * 0.97;
              bool best_is_swap = false;
              int64_t best_r = -1;
              int64_t best_v = -1;
              double best_ux = ux0, best_vx = 0.0;

              for (int64_t dr = -8; dr <= 8; ++dr) {
                const int64_t r = tr0 + dr;
                if (r < 0 || r >= nrows) continue;
                const double ry = yl + static_cast<double>(r) * rh;
                const auto& rc = trial_rows[static_cast<size_t>(r)];
                // (a) Check free whitespace gaps near tx_med
                double prev_r = xl;
                for (size_t k = 0; k <= rc.size(); ++k) {
                  const double next_l = (k < rc.size()) ? rc[k].l : xh;
                  if (next_l - prev_r >= uw - 1e-6 &&
                      !(r == ru0 && k < rc.size() && rc[k].nid == u) &&
                      !(r == ru0 && k > 0 && rc[k - 1].nid == u)) {
                    const double gl = std::ceil((prev_r - xl) / sw - 1e-9) * sw + xl;
                    const double gr = std::floor((next_l - xl) / sw + 1e-9) * sw + xl;
                    if (gr - gl >= uw - 1e-6) {
                      const double cx = std::clamp(
                          std::round((tx_med - xl) / sw) * sw + xl, gl, std::max(gl, gr - uw));
                      const double step_u = std::abs(cx - ux0) + std::abs(ry - uy0);
                      if (step_u > eff_cap) {
                        prev_r = (k < rc.size()) ? rc[k].r : xh;
                        continue;
                      }
                      const double nc = t_eval_star(u, cx, ry);
                      const double whpwl_cap =
                          (nc <= cur_cost * 0.92) ? (cur_whpwl_u * 1.15 + 4.0 * rh) : (cur_whpwl_u * 1.04);
                      if (nc < best_cost && t_eval_whpwl(u, cx, ry) <= whpwl_cap && !grows_neg_side_net(cx, ry)) {
                        best_cost = nc;
                        best_is_swap = false;
                        best_r = r;
                        best_v = -1;
                        best_ux = cx;
                      }
                    }
                  }
                  if (k < rc.size()) prev_r = std::max(prev_r, rc[k].r);
                }
                // (b) Check non-critical swap partners near tx_med
                for (size_t k = 0; k < rc.size(); ++k) {
                  const int64_t v = rc[k].nid;
                  if (v == u || !is_non_critical(v)) continue;
                  if (std::abs(rc[k].l - tx_med) > 16.0 * rh) continue;
                  const double vw = sx_ptr[v];
                  const double v_gap_l = (k > 0) ? rc[k - 1].r : xl;
                  const double v_gap_r = (k + 1 < rc.size()) ? rc[k + 1].l : xh;
                  if (r == ru0 && (std::abs(static_cast<int64_t>(k) - ku0) <= 1)) continue;
                  const double vgl = std::ceil((v_gap_l - xl) / sw - 1e-9) * sw + xl;
                  const double vgr = std::floor((v_gap_r - xl) / sw + 1e-9) * sw + xl;
                  const double ugl = std::ceil((u_gap_l - xl) / sw - 1e-9) * sw + xl;
                  const double ugr = std::floor((u_gap_r - xl) / sw + 1e-9) * sw + xl;
                  if (vgr - vgl < uw - 1e-6 || ugr - ugl < vw - 1e-6) continue;
                  const double cand_ux = std::clamp(
                      std::round((rc[k].l - xl) / sw) * sw + xl, vgl, std::max(vgl, vgr - uw));
                  const double cand_vx = std::clamp(
                      std::round((ux0 - xl) / sw) * sw + xl, ugl, std::max(ugl, ugr - vw));
                  const double step_u = std::abs(cand_ux - ux0) + std::abs(ry - uy0);
                  const double step_v = std::abs(cand_vx - rc[k].l) + std::abs(uy0 - ry);
                  if (step_u > eff_cap || step_v > max_hop_step) continue;
                  if (nmd && nmd[v] >= 0.0 && step_v > nmd[v]) continue;
                  const double nc = t_eval_star(u, cand_ux, ry);
                  const double whpwl_cap =
                      (nc <= cur_cost * 0.92) ? (cur_whpwl_u * 1.15 + 4.0 * rh) : (cur_whpwl_u * 1.04);
                  if (nc < best_cost && t_eval_whpwl(u, cand_ux, ry) <= whpwl_cap && !grows_neg_side_net(cand_ux, ry)) {
                    const double old_whpwl_v = t_eval_whpwl(v, rc[k].l, ry);
                    if (t_eval_whpwl(v, cand_vx, uy0) <= old_whpwl_v + 12.0 * rh) {
                      best_cost = nc;
                      best_is_swap = true;
                      best_r = r;
                      best_v = v;
                      best_ux = cand_ux;
                      best_vx = cand_vx;
                    }
                  }
                }
              }

              if (best_r >= 0) {
                const double new_uy = yl + static_cast<double>(best_r) * rh;
                if (!best_is_swap) {
                  auto& old_rc = trial_rows[static_cast<size_t>(ru0)];
                  old_rc.erase(old_rc.begin() + static_cast<std::ptrdiff_t>(ku0));
                  auto& new_rc = trial_rows[static_cast<size_t>(best_r)];
                  RowCell elem{best_ux, best_ux + uw, u};
                  auto it = std::lower_bound(new_rc.begin(), new_rc.end(), elem,
                                             [](const RowCell& a, const RowCell& b) { return a.l < b.l; });
                  new_rc.insert(it, elem);
                  twx[u] = best_ux;
                  twy[u] = new_uy;
                  commit_node_parity(u, new_uy, trial_poy, trial_fs);
                } else {
                  const int64_t kv = find_row_slot(trial_rows, best_r, best_v);
                  if (kv < 0) continue;
                  const double vw = sx_ptr[best_v];
                  trial_rows[static_cast<size_t>(ru0)][static_cast<size_t>(ku0)] = {best_vx, best_vx + vw, best_v};
                  trial_rows[static_cast<size_t>(best_r)][static_cast<size_t>(kv)] = {best_ux, best_ux + uw, u};
                  twx[u] = best_ux;
                  twy[u] = new_uy;
                  twx[best_v] = best_vx;
                  twy[best_v] = uy0;
                  commit_node_parity(u, new_uy, trial_poy, trial_fs);
                  commit_node_parity(best_v, uy0, trial_poy, trial_fs);
                }
                ++sweep_moves;
                ++moves;
              }
            }
            if (sweep_moves == 0) break;
          }
          return moves;
        };

        // Progressive wave-batched verification with bisection on top waves (full singleton
        // bisection on Wave 0, bounded 2-level bisection on Wave 1 regression so 1 noisy move
        // in a 24-cell batch never discards winning critical-hop compactions).
        // Returns +1 accepted, 0 no-op (no moves attempted), -1 rejected.
        auto try_single_range = [&](size_t beg, size_t end) -> int {
          if (beg >= end) return 0;
          auto trial_work = work.clone();
          auto trial_rows = row_cells;
          auto trial_poy = base_poy;
          auto trial_fs = base_is_fs;
          const int64_t w_moves = run_wave_subset(beg, end, trial_work, trial_rows, trial_poy, trial_fs);
          if (w_moves == 0) return 0;
          attempted_hops += w_moves;
          auto cand_pos = trial_work.to(pos1.options());
          if (check_op(cand_pos)) {
            sync_row_parity_pin_offsets(placedb, data, cand_pos);
            (void)guidance_fn(cand_pos, "post_crit_hop_wave");
            const auto post_t = flows::last_detailed_place_eval_wns_tns();
            const double tns_tol = std::max(50.0, 0.02 * std::abs(cur_tns));
            const bool wave_ok =
                post_t &&
                (post_t->first >= cur_wns - 0.15) &&
                (post_t->second >= cur_tns - tns_tol) &&
                (post_t->first > cur_wns + 0.05 || post_t->second > cur_tns + 20.0);
            if (wave_ok) {
              work = std::move(trial_work);
              row_cells = std::move(trial_rows);
              base_poy = std::move(trial_poy);
              base_is_fs = std::move(trial_fs);
              pos1 = cand_pos;
              cur_wns = post_t->first;
              cur_tns = post_t->second;
              update_best(pos1, cur_wns, cur_tns);
              accepted_hops += w_moves;
              ++accepted_waves;
              return 1;
            }
            sync_row_parity_pin_offsets(placedb, data, pos1);
          }
          ++rejected_waves;
          return -1;
        };

        std::function<bool(size_t, size_t, int)> try_range_bisect =
            [&](size_t beg, size_t end, int bisect_depth) -> bool {
          if (beg >= end) return false;
          const int rc = try_single_range(beg, end);
          if (rc > 0) return true;
          if (rc == 0) return false;  // No moves in range; nothing to bisect.
          if (bisect_depth > 0 && (end - beg) >= 2) {
            const size_t mid = beg + (end - beg) / 2;
            const bool left_ok = try_range_bisect(beg, mid, bisect_depth - 1);
            const bool right_ok = try_range_bisect(mid, end, bisect_depth - 1);
            return left_ok || right_ok;
          }
          return false;
        };

        const std::array<size_t, 4> wave_sizes = {8, 24, 64, 192};
        const std::array<int, 4> wave_bisect_depths = {3, 2, 0, 0};
        size_t cursor = 0;
        for (size_t wi = 0; wi < wave_sizes.size() && cursor < crit_rank.size(); ++wi) {
          const size_t wend = std::min(crit_rank.size(), cursor + wave_sizes[wi]);
          (void)try_range_bisect(cursor, wend, wave_bisect_depths[wi]);
          cursor = wend;
        }

        ChainWaveTimingBaseline chain_baseline{
            cur_wns, cur_tns, flows::current_dp_exact_egr_route_epoch()};
        if (accepted_hops > 0) {
          flows::invalidate_dp_exact_egr_cache();
          std::clog << "[DP-CRIT-HOP] compacted " << accepted_hops << "/" << attempted_hops
                    << " critical hops (waves=" << accepted_waves << " ok, " << rejected_waves
                    << " rej): wns " << pre_hop_timing->first << " -> " << cur_wns
                    << " ps, tns " << pre_hop_timing->second << " -> " << cur_tns << " ps\n";
        } else if (attempted_hops > 0) {
          std::clog << "[DP-CRIT-HOP] rejected " << attempted_hops << " hops across "
                    << rejected_waves << " waves (wns " << pre_hop_timing->first << " -> "
                    << cur_wns << " ps)\n";
        }

        // Refresh authoritative timing baseline + StarPairCSR whenever a preceding DP pass
        // invalidated the DP ExactEgr cache, so chain waves are never compared against a stale
        // pre-invalidation baseline.
        auto refresh_chain_guidance_if_stale = [&](const char* tag) {
          chain_baseline.wns = cur_wns;
          chain_baseline.tns = cur_tns;
          decltype(g_hop) g_fresh;
          const bool refreshed = refresh_chain_baseline_if_epoch_stale(
              chain_baseline, flows::current_dp_exact_egr_route_epoch(),
              [&]() -> std::optional<std::pair<double, double>> {
                g_fresh = guidance_fn(pos1, tag);
                return flows::last_detailed_place_eval_wns_tns();
              });
          if (refreshed) {
            cur_wns = chain_baseline.wns;
            cur_tns = chain_baseline.tns;
            update_best(pos1, cur_wns, cur_tns);
            if (g_fresh && g_fresh->star_pairs && g_fresh->star_pairs->defined()) {
              sp_ns_t = g_fresh->star_pairs->node_start.detach().to(torch::kCPU, torch::kInt64).contiguous();
              sp_sp_t = g_fresh->star_pairs->self_pin.detach().to(torch::kCPU, torch::kInt64).contiguous();
              sp_op_t = g_fresh->star_pairs->other_pin.detach().to(torch::kCPU, torch::kInt64).contiguous();
              sp_a_t = g_fresh->star_pairs->coeff_a.detach().to(torch::kCPU, torch::kFloat64).contiguous();
              sp_b_t = g_fresh->star_pairs->coeff_b.detach().to(torch::kCPU, torch::kFloat64).contiguous();
              sp_ad_t = (g_fresh->star_pairs->coeff_a_direct.defined() &&
                         g_fresh->star_pairs->coeff_a_direct.numel() == sp_a_t.numel())
                            ? g_fresh->star_pairs->coeff_a_direct.detach().to(torch::kCPU, torch::kFloat64).contiguous()
                            : torch::Tensor();
              sp_ns = sp_ns_t.data_ptr<int64_t>();
              sp_sp = sp_sp_t.data_ptr<int64_t>();
              sp_op = sp_op_t.data_ptr<int64_t>();
              sp_a = sp_a_t.data_ptr<double>();
              sp_b = sp_b_t.data_ptr<double>();
              sp_a_direct = sp_ad_t.defined() ? sp_ad_t.data_ptr<double>() : nullptr;
              sp_n = std::min<int64_t>(num_mov, sp_ns_t.numel() - 1);
              if (g_fresh->node_max_disp.defined() && g_fresh->node_max_disp.numel() >= num_mov) {
                nmd_t = g_fresh->node_max_disp.detach().to(torch::kCPU, torch::kFloat64).contiguous();
                nmd = nmd_t.data_ptr<double>();
              }
              ps_t = flows::last_detailed_place_eval_pin_slack();
              ps_ptr = (ps_t.defined() && ps_t.numel() > 0) ? ps_t.data_ptr<double>() : nullptr;
              ps_len = (ps_t.defined() && ps_t.numel() > 0) ? ps_t.numel() : 0;
              if (ps_ptr) {
                for (int64_t net = 0; net < num_nets; ++net) {
                  double ms = std::numeric_limits<double>::infinity();
                  for (int64_t j = fnet2ps[net]; j < fnet2ps[net + 1]; ++j) {
                    const int64_t q = fnet2p[j];
                    if (q < 0 || q >= ps_len) continue;
                    const double s = ps_ptr[q];
                    if (std::isfinite(s) && std::abs(s) < 1.0e14 && s < ms) ms = s;
                  }
                  net_min_slack[static_cast<size_t>(net)] = ms;
                }
              }
            }
          }
        };

        // Tiered Multi-Path Frontier + Collective Sibling Subgraph Relocation ([DP-CRIT-CHAIN]):
        //   Tier A: tight direct-critical chains (k <= 4, tighter step) preserving clean single-chain
        //           bisection without bundling unrelated siblings.
        //   Tier B: collective off-path sibling clusters (k <= 8) specifically on shared multi-fanout
        //           critical stems (FO >= 4 / >= 2 distant off-path siblings), guarded against side-net
        //           TNS regressions on both chain cells and ripple-displaced neighbors.
        refresh_chain_guidance_if_stale("post_crit_hop_refresh");
        {
          auto build_ranked_seeds = [&](const double* cwx, const double* cwy) {
            std::vector<CritHopEntry> entries;
            for (int64_t u = 0; u < sp_n; ++u) {
              if (sp_ns[u] == sp_ns[u + 1] || !is_movable_single_row(u)) continue;
              double max_hop = 0.0, cost_u = 0.0;
              bool has_direct_crit = false;
              for (int64_t idx = sp_ns[u]; idx < sp_ns[u + 1]; ++idx) {
                const int64_t sp = sp_sp[idx], op = sp_op[idx];
                const int64_t on = p2n[op];
                if (on == u || on < 0 || on >= num_nodes) continue;
                const double d = std::abs((cwx[u] + pox[sp]) - (cwx[on] + pox[op])) +
                                 std::abs((cwy[u] + base_poy[static_cast<size_t>(sp)]) - (cwy[on] + base_poy[static_cast<size_t>(op)]));
                if (d > max_hop) max_hop = d;
                if ((sp_a_direct && sp_a_direct[idx] > 0.0) || sp_b[idx] > 0.0) has_direct_crit = true;
                cost_u += sp_a[idx] * d + sp_b[idx] * d * d;
              }
              if (max_hop > 2.0 * rh && cost_u > 0.0) {
                entries.push_back({has_direct_crit, cost_u * max_hop, u});
              }
            }
            std::sort(entries.begin(), entries.end(),
                      [](const CritHopEntry& a, const CritHopEntry& b) {
                        if (a.primary_crit != b.primary_crit) return a.primary_crit > b.primary_crit;
                        return a.score > b.score;
                      });
            std::vector<std::pair<double, int64_t>> seeds;
            seeds.reserve(entries.size());
            for (const auto& e : entries) seeds.emplace_back(e.score, e.nid);
            return seeds;
          };

          auto run_subgraph_tier = [&](const char* tier_tag,
                                       const std::vector<std::vector<int64_t>>& chains,
                                       double max_subgraph_step,
                                       double min_star_ratio,
                                       const std::array<size_t, 4>& chain_wave_sizes,
                                       const std::array<int, 4>& chain_bisect_depths) -> int64_t {
            if (chains.empty()) return 0;
            const double pre_chain_wns = cur_wns;
            const double pre_chain_tns = cur_tns;
            int64_t attempted_chains = 0;
            int64_t accepted_chains = 0;
            int64_t accepted_chain_cells = 0;
            int64_t chain_waves_ok = 0;
            int64_t chain_waves_rej = 0;

            auto run_chain_subset = [&](size_t beg, size_t end,
                                        torch::Tensor& trial_work,
                                        std::vector<std::vector<RowCell>>& trial_rows,
                                        std::vector<double>& trial_poy,
                                        std::vector<uint8_t>& trial_fs,
                                        int64_t& cells_moved_out) -> int64_t {
              double* twx = trial_work.data_ptr<double>();
              double* twy = twx + num_nodes;
              int64_t moved_chains = 0;
              cells_moved_out = 0;

              auto eval_node_whpwl = [&](int64_t u, double ux, double uy) -> double {
                double total = 0.0;
                for (int64_t i = fn2ps[u]; i < fn2ps[u + 1]; ++i) {
                  const int64_t net = p2net[fn2p[i]];
                  if (net < 0 || net >= num_nets) continue;
                  const int64_t nb = fnet2ps[net], ne = fnet2ps[net + 1];
                  const int64_t deg = ne - nb;
                  if (deg < 2 || deg > 64) continue;
                  double xlo = std::numeric_limits<double>::infinity();
                  double xhi = -std::numeric_limits<double>::infinity();
                  double ylo = std::numeric_limits<double>::infinity();
                  double yhi = -std::numeric_limits<double>::infinity();
                  for (int64_t j = nb; j < ne; ++j) {
                    const int64_t q = fnet2p[j];
                    const int64_t on = p2n[q];
                    if (on < 0 || on >= num_nodes) continue;
                    const double cy = (on == u ? uy : twy[on]);
                    const double px = (on == u ? ux : twx[on]) + pox[q];
                    const double py = cy + eff_poy(q, on, cy, trial_poy, trial_fs);
                    if (px < xlo) xlo = px;
                    if (px > xhi) xhi = px;
                    if (py < ylo) ylo = py;
                    if (py > yhi) yhi = py;
                  }
                  if (xhi >= xlo && yhi >= ylo) {
                    const double w = (nw_ptr && net < nw_len) ? std::max(1.0, nw_ptr[net]) : 1.0;
                    total += w * ((xhi - xlo) + (yhi - ylo));
                  }
                }
                return total;
              };

              auto eval_net_hpwl_with = [&](int64_t net, int64_t mod_node, double mx, double my) -> double {
                double xlo = std::numeric_limits<double>::infinity();
                double xhi = -std::numeric_limits<double>::infinity();
                double ylo = std::numeric_limits<double>::infinity();
                double yhi = -std::numeric_limits<double>::infinity();
                for (int64_t j = fnet2ps[net]; j < fnet2ps[net + 1]; ++j) {
                  const int64_t q = fnet2p[j];
                  const int64_t on = p2n[q];
                  if (on < 0 || on >= num_nodes) continue;
                  const double cy = (on == mod_node ? my : twy[on]);
                  const double px = (on == mod_node ? mx : twx[on]) + pox[q];
                  const double py = cy + eff_poy(q, on, cy, trial_poy, trial_fs);
                  if (px < xlo) xlo = px;
                  if (px > xhi) xhi = px;
                  if (py < ylo) ylo = py;
                  if (py > yhi) yhi = py;
                }
                return (xhi >= xlo && yhi >= ylo) ? ((xhi - xlo) + (yhi - ylo)) : 0.0;
              };

              for (size_t ci = beg; ci < end; ++ci) {
                const auto& chain = chains[ci];
                const int k = static_cast<int>(chain.size());
                auto local_of = [&](int64_t nid) -> int {
                  for (int i = 0; i < k; ++i) {
                    if (chain[static_cast<size_t>(i)] == nid) return i;
                  }
                  return -1;
                };

                std::vector<std::pair<double, double>> init_p(static_cast<size_t>(k));
                std::vector<int64_t> orig_rows(static_cast<size_t>(k), -1);
                bool rows_valid = true;
                for (int i = 0; i < k; ++i) {
                  const int64_t u = chain[static_cast<size_t>(i)];
                  init_p[static_cast<size_t>(i)] = {twx[u], twy[u]};
                  const int64_t r0 = std::clamp<int64_t>(
                      static_cast<int64_t>(std::llround((twy[u] - yl) / rh)), 0, nrows - 1);
                  if (find_row_slot(trial_rows, r0, u) < 0) {
                    rows_valid = false;
                    break;
                  }
                  orig_rows[static_cast<size_t>(i)] = r0;
                }
                if (!rows_valid) continue;

                // Build exact internal & external StarPair terms + linearized k x k springs.
                struct ChainIntPinTerm { int li, lj; int64_t sp, op; double a, b; };
                struct ChainExtPinTerm { int li; int64_t sp, op, on; double a, b; };
                std::vector<CriticalChainInternalEdge> int_springs;
                std::vector<CriticalChainExternalAnchor> ext_anchors;
                std::vector<std::tuple<int, int, double, double, double, double>> exact_int;
                std::vector<std::tuple<int, double, double, double, double>> exact_ext;
                std::vector<ChainIntPinTerm> exact_int_pins;
                std::vector<ChainExtPinTerm> exact_ext_pins;
                std::vector<int64_t> chain_sp_nets;
                for (int li = 0; li < k; ++li) {
                  const int64_t u = chain[static_cast<size_t>(li)];
                  for (int64_t idx = sp_ns[u]; idx < sp_ns[u + 1]; ++idx) {
                    const int64_t sp = sp_sp[idx], op = sp_op[idx];
                    const int64_t on = p2n[op];
                    if (on == u || on < 0 || on >= num_nodes) continue;
                    const int64_t sn = p2net[sp];
                    if (sn >= 0 && sn < num_nets) chain_sp_nets.push_back(sn);
                    const int lj = local_of(on);
                    const double sp_poy = trial_poy[static_cast<size_t>(sp)];
                    const double op_poy = trial_poy[static_cast<size_t>(op)];
                    const double d0 = std::abs((twx[u] + pox[sp]) - (twx[on] + pox[op])) +
                                      std::abs((twy[u] + sp_poy) - (twy[on] + op_poy));
                    const double stiff = std::max(1.0e-9, sp_a[idx] + 2.0 * sp_b[idx] * d0);
                    if (lj >= 0) {
                      if (li < lj) {
                        const double ox = pox[sp] - pox[op];
                        const double oy = sp_poy - op_poy;
                        int_springs.push_back({li, lj, stiff, ox, oy});
                        exact_int.emplace_back(li, lj, sp_a[idx], sp_b[idx], ox, oy);
                        exact_int_pins.push_back({li, lj, sp, op, sp_a[idx], sp_b[idx]});
                      }
                    } else {
                      const double tx = twx[on] + pox[op] - pox[sp];
                      const double ty = twy[on] + op_poy - sp_poy;
                      ext_anchors.push_back({li, tx, ty, stiff});
                      exact_ext.emplace_back(li, tx, ty, sp_a[idx], sp_b[idx]);
                      exact_ext_pins.push_back({li, sp, op, on, sp_a[idx], sp_b[idx]});
                    }
                  }
                }
                if (exact_int.empty() || ext_anchors.empty()) continue;

                // Collect incident nets and negative-slack external side nets for joint guards.
                std::vector<int64_t> inc_nets;
                for (int li = 0; li < k; ++li) {
                  const int64_t u = chain[static_cast<size_t>(li)];
                  for (int64_t i = fn2ps[u]; i < fn2ps[u + 1]; ++i) {
                    const int64_t net = p2net[fn2p[i]];
                    if (net < 0 || net >= num_nets) continue;
                    const int64_t deg = fnet2ps[net + 1] - fnet2ps[net];
                    if (deg < 2 || deg > 64) continue;
                    if (std::find(inc_nets.begin(), inc_nets.end(), net) == inc_nets.end()) {
                      inc_nets.push_back(net);
                    }
                  }
                }
                auto eval_net_hpwl = [&](int64_t net) -> double {
                  return eval_net_hpwl_with(net, -1, 0.0, 0.0);
                };
                double cur_chain_whpwl = 0.0;
                std::vector<std::pair<int64_t, double>> chain_neg_side;
                for (int64_t net : inc_nets) {
                  const double len = eval_net_hpwl(net);
                  const double w = (nw_ptr && net < nw_len) ? std::max(1.0, nw_ptr[net]) : 1.0;
                  cur_chain_whpwl += w * len;
                  if (ps_ptr && net_min_slack[static_cast<size_t>(net)] < 0.0 &&
                      std::find(chain_sp_nets.begin(), chain_sp_nets.end(), net) == chain_sp_nets.end()) {
                    chain_neg_side.emplace_back(net, len);
                  }
                }

                auto eval_chain_star = [&]() -> double {
                  double cost = 0.0;
                  for (const auto& t : exact_int_pins) {
                    const int64_t u = chain[static_cast<size_t>(t.li)];
                    const int64_t v = chain[static_cast<size_t>(t.lj)];
                    const double d =
                        std::abs((twx[u] + pox[t.sp]) - (twx[v] + pox[t.op])) +
                        std::abs((twy[u] + trial_poy[static_cast<size_t>(t.sp)]) -
                                 (twy[v] + trial_poy[static_cast<size_t>(t.op)]));
                    cost += t.a * d + t.b * d * d;
                  }
                  for (const auto& t : exact_ext_pins) {
                    const int64_t u = chain[static_cast<size_t>(t.li)];
                    const double d =
                        std::abs((twx[u] + pox[t.sp]) - (twx[t.on] + pox[t.op])) +
                        std::abs((twy[u] + trial_poy[static_cast<size_t>(t.sp)]) -
                                 (twy[t.on] + trial_poy[static_cast<size_t>(t.op)]));
                    cost += t.a * d + t.b * d * d;
                  }
                  return cost;
                };
                const double cur_chain_cost = eval_chain_star();
                if (!(cur_chain_cost > 0.0)) continue;

                auto targets = solve_frontier_subgraph_irls(k, init_p, exact_int, exact_ext, rh);
                if (static_cast<int>(targets.size()) != k) {
                  targets = solve_connected_chain_targets(k, init_p, int_springs, ext_anchors);
                }
                if (static_cast<int>(targets.size()) != k) continue;
                double total_disp = 0.0;
                for (int i = 0; i < k; ++i) {
                  const double uw = sx_ptr[chain[static_cast<size_t>(i)]];
                  double tx = std::clamp(targets[static_cast<size_t>(i)].first, xl, std::max(xl, xh - uw));
                  double ty = std::clamp(targets[static_cast<size_t>(i)].second, yl, std::max(yl, yh - rh));
                  const double dx = tx - init_p[static_cast<size_t>(i)].first;
                  const double dy = ty - init_p[static_cast<size_t>(i)].second;
                  const double step = std::abs(dx) + std::abs(dy);
                  if (step > max_subgraph_step && step > 1.0e-12) {
                    const double sc = max_subgraph_step / step;
                    tx = std::clamp(init_p[static_cast<size_t>(i)].first + dx * sc, xl, std::max(xl, xh - uw));
                    ty = std::clamp(init_p[static_cast<size_t>(i)].second + dy * sc, yl, std::max(yl, yh - rh));
                  }
                  targets[static_cast<size_t>(i)] = {tx, ty};
                  total_disp += std::abs(tx - init_p[static_cast<size_t>(i)].first) +
                                std::abs(ty - init_p[static_cast<size_t>(i)].second);
                }
                if (total_disp < sw) continue;

                // Lightweight per-chain O(k) snapshot/rollback for touched rows & moved cells.
                std::vector<std::pair<int64_t, std::vector<RowCell>>> saved_rows;
                std::vector<std::tuple<int64_t, double, double>> saved_pos;
                auto save_row = [&](int64_t r) {
                  for (const auto& kv : saved_rows) {
                    if (kv.first == r) return;
                  }
                  saved_rows.emplace_back(r, trial_rows[static_cast<size_t>(r)]);
                };
                auto save_node_pos = [&](int64_t nid) {
                  for (const auto& tup : saved_pos) {
                    if (std::get<0>(tup) == nid) return;
                  }
                  saved_pos.emplace_back(nid, twx[nid], twy[nid]);
                };
                auto rollback_chain = [&]() {
                  for (auto it = saved_rows.rbegin(); it != saved_rows.rend(); ++it) {
                    trial_rows[static_cast<size_t>(it->first)] = std::move(it->second);
                  }
                  for (const auto& [nid, ox, oy] : saved_pos) {
                    twx[nid] = ox;
                    twy[nid] = oy;
                    commit_node_parity(nid, oy, trial_poy, trial_fs);
                  }
                };

                // Temporarily lift all k chain cells so coupled cells can shift together freely.
                for (int i = 0; i < k; ++i) {
                  const int64_t u = chain[static_cast<size_t>(i)];
                  const int64_t r0 = orig_rows[static_cast<size_t>(i)];
                  save_node_pos(u);
                  save_row(r0);
                  auto& rc = trial_rows[static_cast<size_t>(r0)];
                  const int64_t ku = find_row_slot(trial_rows, r0, u);
                  if (ku >= 0) rc.erase(rc.begin() + static_cast<std::ptrdiff_t>(ku));
                }

                // BFS placement order from strongest externally-anchored seed.
                std::vector<double> ext_w(static_cast<size_t>(k), 0.0);
                for (const auto& a : ext_anchors) {
                  ext_w[static_cast<size_t>(a.u)] += a.weight;
                }
                std::vector<std::vector<std::pair<int, double>>> int_adj(static_cast<size_t>(k));
                for (const auto& [li, lj, a, b, ox, oy] : exact_int) {
                  (void)ox; (void)oy;
                  if (li >= 0 && li < k && lj >= 0 && lj < k && li != lj) {
                    const double w = std::max(0.0, a) + std::max(0.0, b);
                    int_adj[static_cast<size_t>(li)].emplace_back(lj, w);
                    int_adj[static_cast<size_t>(lj)].emplace_back(li, w);
                  }
                }
                for (auto& nbrs : int_adj) {
                  std::sort(nbrs.begin(), nbrs.end(),
                            [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
                              return a.second > b.second;
                            });
                }
                std::vector<int> order;
                order.reserve(static_cast<size_t>(k));
                std::vector<uint8_t> ord_vis(static_cast<size_t>(k), 0);
                while (static_cast<int>(order.size()) < k) {
                  int seed = -1;
                  double best_sw = -1.0;
                  for (int i = 0; i < k; ++i) {
                    if (!ord_vis[static_cast<size_t>(i)] && ext_w[static_cast<size_t>(i)] > best_sw) {
                      best_sw = ext_w[static_cast<size_t>(i)];
                      seed = i;
                    }
                  }
                  if (seed < 0) break;
                  size_t qhead = order.size();
                  ord_vis[static_cast<size_t>(seed)] = 1;
                  order.push_back(seed);
                  while (qhead < order.size()) {
                    const int cur = order[qhead++];
                    for (const auto& [nb, w] : int_adj[static_cast<size_t>(cur)]) {
                      (void)w;
                      if (!ord_vis[static_cast<size_t>(nb)]) {
                        ord_vis[static_cast<size_t>(nb)] = 1;
                        order.push_back(nb);
                      }
                    }
                  }
                }

                // Exact incremental pairwise slot scorer (external anchors + placed internal neighbors),
                // accounting for row-parity vertical pin flip at candidate row `ry`.
                std::vector<uint8_t> is_placed(static_cast<size_t>(k), 0);
                auto eval_slot_score = [&](int li, double cx, double ry) -> double {
                  const int64_t u_nid = chain[static_cast<size_t>(li)];
                  double score = 0.0;
                  for (const auto& t : exact_ext_pins) {
                    if (t.li != li) continue;
                    const double u_py = eff_poy(t.sp, u_nid, ry, trial_poy, trial_fs);
                    const double o_py = trial_poy[static_cast<size_t>(t.op)];
                    const double d = std::abs((cx + pox[t.sp]) - (twx[t.on] + pox[t.op])) +
                                     std::abs((ry + u_py) - (twy[t.on] + o_py));
                    score += t.a * d + t.b * d * d;
                  }
                  for (const auto& t : exact_int_pins) {
                    if (t.li == li && is_placed[static_cast<size_t>(t.lj)]) {
                      const int64_t vn = chain[static_cast<size_t>(t.lj)];
                      const double u_py = eff_poy(t.sp, u_nid, ry, trial_poy, trial_fs);
                      const double v_py = trial_poy[static_cast<size_t>(t.op)];
                      const double d = std::abs((cx + pox[t.sp]) - (twx[vn] + pox[t.op])) +
                                       std::abs((ry + u_py) - (twy[vn] + v_py));
                      score += t.a * d + t.b * d * d;
                    } else if (t.lj == li && is_placed[static_cast<size_t>(t.li)]) {
                      const int64_t un = chain[static_cast<size_t>(t.li)];
                      const double u_py = trial_poy[static_cast<size_t>(t.sp)];
                      const double v_py = eff_poy(t.op, u_nid, ry, trial_poy, trial_fs);
                      const double d = std::abs((twx[un] + pox[t.sp]) - (cx + pox[t.op])) +
                                       std::abs((twy[un] + u_py) - (ry + v_py));
                      score += t.a * d + t.b * d * d;
                    } else if (t.li == li || t.lj == li) {
                      const int other = (t.li == li) ? t.lj : t.li;
                      const int64_t on = chain[static_cast<size_t>(other)];
                      const int64_t self_p = (t.li == li) ? t.sp : t.op;
                      const int64_t other_p = (t.li == li) ? t.op : t.sp;
                      const double other_ty = targets[static_cast<size_t>(other)].second;
                      const double s_py = eff_poy(self_p, u_nid, ry, trial_poy, trial_fs);
                      const double o_py = eff_poy(other_p, on, other_ty, trial_poy, trial_fs);
                      const double d = std::abs((cx + pox[self_p]) - (targets[static_cast<size_t>(other)].first + pox[other_p])) +
                                       std::abs((ry + s_py) - (other_ty + o_py));
                      score += 0.25 * (t.a * d + t.b * d * d);
                    }
                  }
                  score += 1.0e-3 * std::abs(cx - targets[static_cast<size_t>(li)].first) +
                           2.0e-3 * std::abs(ry - targets[static_cast<size_t>(li)].second);
                  return score;
                };

                // Guard every ripple-displaced neighbor against WHPWL bloat & negative-slack side-net regression.
                auto ripple_neighbors_safe = [&](const std::vector<std::tuple<int64_t, double, double>>& disp) -> bool {
                  for (const auto& [vid, vx, vy] : disp) {
                    const double step_v = std::abs(vx - twx[vid]) + std::abs(vy - twy[vid]);
                    if (nmd && nmd[vid] >= 0.0 && step_v > nmd[vid]) return false;
                    const double old_whpwl_v = eval_node_whpwl(vid, twx[vid], twy[vid]);
                    const double new_whpwl_v = eval_node_whpwl(vid, vx, vy);
                    if (new_whpwl_v > old_whpwl_v + 8.0 * rh) return false;
                    if (ps_ptr) {
                      for (int64_t i = fn2ps[vid]; i < fn2ps[vid + 1]; ++i) {
                        const int64_t net = p2net[fn2p[i]];
                        if (net < 0 || net >= num_nets) continue;
                        const int64_t deg = fnet2ps[net + 1] - fnet2ps[net];
                        if (deg < 2 || deg > 64) continue;
                        if (!(net_min_slack[static_cast<size_t>(net)] < 0.0)) continue;
                        if (std::find(chain_sp_nets.begin(), chain_sp_nets.end(), net) != chain_sp_nets.end()) continue;
                        const double old_len = eval_net_hpwl(net);
                        const double new_len = eval_net_hpwl_with(net, vid, vx, vy);
                        if (new_len > old_len + 1.0e-6) return false;
                      }
                    }
                  }
                  return true;
                };

                std::vector<int64_t> swapped_partners;
                bool all_placed = true;
                for (int li : order) {
                  const int64_t u = chain[static_cast<size_t>(li)];
                  const double uw = sx_ptr[u];
                  const double ux0 = init_p[static_cast<size_t>(li)].first;
                  const double uy0 = init_p[static_cast<size_t>(li)].second;
                  const int64_t ru0 = orig_rows[static_cast<size_t>(li)];
                  double tx = targets[static_cast<size_t>(li)].first;
                  double ty = targets[static_cast<size_t>(li)].second;
                  double w_pull = 0.0, px_pull = 0.0, py_pull = 0.0;
                  for (const auto& t : exact_int_pins) {
                    if (t.li == li && is_placed[static_cast<size_t>(t.lj)]) {
                      const int64_t vn = chain[static_cast<size_t>(t.lj)];
                      const double w = std::max(t.a, 0.0) + std::max(t.b, 0.0);
                      const double ox = pox[t.sp] - pox[t.op];
                      const double oy = trial_poy[static_cast<size_t>(t.sp)] - trial_poy[static_cast<size_t>(t.op)];
                      w_pull += w; px_pull += w * (twx[vn] - ox); py_pull += w * (twy[vn] - oy);
                    } else if (t.lj == li && is_placed[static_cast<size_t>(t.li)]) {
                      const int64_t un = chain[static_cast<size_t>(t.li)];
                      const double w = std::max(t.a, 0.0) + std::max(t.b, 0.0);
                      const double ox = pox[t.sp] - pox[t.op];
                      const double oy = trial_poy[static_cast<size_t>(t.sp)] - trial_poy[static_cast<size_t>(t.op)];
                      w_pull += w; px_pull += w * (twx[un] + ox); py_pull += w * (twy[un] + oy);
                    }
                  }
                  if (w_pull > 0.0) {
                    const double we = std::max(ext_w[static_cast<size_t>(li)], 0.0);
                    tx = std::clamp((px_pull + we * tx) / (w_pull + we), xl, std::max(xl, xh - uw));
                    ty = std::clamp((py_pull + we * ty) / (w_pull + we), yl, std::max(yl, yh - rh));
                  }
                  std::vector<double> probe_xs;
                  probe_xs.reserve(8);
                  probe_xs.push_back(tx);
                  for (const auto& [u_loc, tx_e, ty_e, a, b] : exact_ext) {
                    (void)ty_e; (void)a; (void)b;
                    if (u_loc == li) probe_xs.push_back(tx_e);
                  }
                  for (const auto& [u_loc, v_loc, a, b, ox, oy] : exact_int) {
                    (void)a; (void)b; (void)oy;
                    if (u_loc == li && is_placed[static_cast<size_t>(v_loc)]) {
                      probe_xs.push_back(twx[chain[static_cast<size_t>(v_loc)]] - ox);
                    } else if (v_loc == li && is_placed[static_cast<size_t>(u_loc)]) {
                      probe_xs.push_back(twx[chain[static_cast<size_t>(u_loc)]] + ox);
                    }
                  }
                  const int64_t tr0 = std::clamp<int64_t>(
                      static_cast<int64_t>(std::llround((ty - yl) / rh)), 0, nrows - 1);

                  double best_score = std::numeric_limits<double>::infinity();
                  bool best_is_swap = false;
                  int64_t best_r = -1;
                  int64_t best_v = -1;
                  double best_ux = ux0;
                  double best_vx = 0.0;

                  for (int64_t dr = -12; dr <= 12; ++dr) {
                    const int64_t r = tr0 + dr;
                    if (r < 0 || r >= nrows) continue;
                    const double ry = yl + static_cast<double>(r) * rh;
                    const auto& rc = trial_rows[static_cast<size_t>(r)];

                    // (a) Free whitespace gaps near (tx, ty) using exact 1D convex breakpoints
                    double prev_r = xl;
                    for (size_t g = 0; g <= rc.size(); ++g) {
                      const double next_l = (g < rc.size()) ? rc[g].l : xh;
                      if (next_l - prev_r >= uw - 1.0e-6) {
                        const double gl = std::ceil((prev_r - xl) / sw - 1.0e-9) * sw + xl;
                        const double gr = std::floor((next_l - xl) / sw + 1.0e-9) * sw + xl;
                        if (gr - gl >= uw - 1.0e-6) {
                          for (double px_ref : probe_xs) {
                            const double cx = std::clamp(
                                std::round((px_ref - xl) / sw) * sw + xl, gl, std::max(gl, gr - uw));
                            const double step_u = std::abs(cx - ux0) + std::abs(ry - uy0);
                            if (step_u <= max_subgraph_step) {
                              const double score = eval_slot_score(li, cx, ry);
                              if (score < best_score) {
                                best_score = score;
                                best_is_swap = false;
                                best_r = r;
                                best_v = -1;
                                best_ux = cx;
                              }
                            }
                          }
                        }
                      }
                      if (g < rc.size()) prev_r = std::max(prev_r, rc[g].r);
                    }

                    // (b) True-slack-guarded non-critical swap partner near tx
                    for (size_t g = 0; g < rc.size(); ++g) {
                      const int64_t v = rc[g].nid;
                      if (local_of(v) >= 0 || !is_non_critical(v)) continue;
                      if (std::find(swapped_partners.begin(), swapped_partners.end(), v) != swapped_partners.end()) {
                        continue;
                      }
                      if (std::abs(rc[g].l - tx) > 12.0 * rh) continue;
                      const double vw = sx_ptr[v];
                      const double v_gap_l = (g > 0) ? rc[g - 1].r : xl;
                      const double v_gap_r = (g + 1 < rc.size()) ? rc[g + 1].l : xh;
                      const double vgl = std::ceil((v_gap_l - xl) / sw - 1.0e-9) * sw + xl;
                      const double vgr = std::floor((v_gap_r - xl) / sw + 1.0e-9) * sw + xl;
                      if (vgr - vgl < uw - 1.0e-6) continue;
                      const double cand_ux = std::clamp(
                          std::round((rc[g].l - xl) / sw) * sw + xl, vgl, std::max(vgl, vgr - uw));
                      const double step_u = std::abs(cand_ux - ux0) + std::abs(ry - uy0);
                      if (step_u > max_subgraph_step) continue;

                      // Find a live legal gap in u's freed original row ru0 for v.
                      if (r == ru0) continue;
                      const auto& urc = trial_rows[static_cast<size_t>(ru0)];
                      double best_vx_loc = 0.0;
                      double best_v_dist = std::numeric_limits<double>::infinity();
                      double uprev = xl;
                      for (size_t ug = 0; ug <= urc.size(); ++ug) {
                        const double unext = (ug < urc.size()) ? urc[ug].l : xh;
                        if (unext - uprev >= vw - 1.0e-6) {
                          const double ugl = std::ceil((uprev - xl) / sw - 1.0e-9) * sw + xl;
                          const double ugr = std::floor((unext - xl) / sw + 1.0e-9) * sw + xl;
                          if (ugr - ugl >= vw - 1.0e-6) {
                            const double cvx = std::clamp(
                                std::round((ux0 - xl) / sw) * sw + xl, ugl, std::max(ugl, ugr - vw));
                            const double dist_v = std::abs(cvx - ux0);
                            if (dist_v < best_v_dist) {
                              best_v_dist = dist_v;
                              best_vx_loc = cvx;
                            }
                          }
                        }
                        if (ug < urc.size()) uprev = std::max(uprev, urc[ug].r);
                      }
                      if (!std::isfinite(best_v_dist)) continue;
                      const double step_v = std::abs(best_vx_loc - rc[g].l) + std::abs(uy0 - ry);
                      if (step_v > max_hop_step) continue;
                      if (nmd && nmd[v] >= 0.0 && step_v > nmd[v]) continue;
                      const double score = eval_slot_score(li, cand_ux, ry) * 1.02 + 1.0e-2;
                      if (score >= best_score) continue;
                      const double old_whpwl_v = eval_node_whpwl(v, rc[g].l, ry);
                      if (eval_node_whpwl(v, best_vx_loc, uy0) <= old_whpwl_v + 8.0 * rh) {
                        best_score = score;
                        best_is_swap = true;
                        best_r = r;
                        best_v = v;
                        best_ux = cand_ux;
                        best_vx = best_vx_loc;
                      }
                    }
                  }

                  // (c) Dense-region local neighbor-ripple / cross-row eviction fallback, strictly
                  // guarded by WHPWL + negative-slack side-net checks on EVERY displaced neighbor!
                  const double best_dist_to_t =
                      (best_r >= 0) ? (std::abs(best_ux - tx) + std::abs(yl + static_cast<double>(best_r) * rh - ty))
                                    : std::numeric_limits<double>::infinity();
                  if (best_r < 0 || best_dist_to_t > 2.5 * rh) {
                    auto can_disp = [&](int64_t v) -> bool {
                      if (local_of(v) >= 0 || !is_non_critical(v)) return false;
                      if (nmd && nmd[v] >= 0.0 && nmd[v] < 4.0 * rh) return false;
                      return std::find(swapped_partners.begin(), swapped_partners.end(), v) == swapped_partners.end();
                    };
                    for (int64_t dr : {0, -1, 1, -2, 2}) {
                      const int64_t r = tr0 + dr;
                      if (r < 0 || r >= nrows) continue;
                      const double ry = yl + static_cast<double>(r) * rh;
                      if (best_r >= 0 && std::abs(ry - ty) >= best_dist_to_t) continue;
                      std::vector<std::pair<int64_t, std::vector<RowCell>>> rip_backup;
                      auto backup_rip_row = [&](int64_t rr) {
                        save_row(rr);
                        for (const auto& kv : rip_backup) {
                          if (kv.first == rr) return;
                        }
                        rip_backup.emplace_back(rr, trial_rows[static_cast<size_t>(rr)]);
                      };
                      backup_rip_row(r);
                      for (int64_t er = std::max<int64_t>(0, r - 4); er <= std::min<int64_t>(nrows - 1, r + 4); ++er) {
                        backup_rip_row(er);
                      }
                      backup_rip_row(ru0);
                      double rip_cx = ux0;
                      std::vector<std::tuple<int64_t, double, double>> rip_disp;
                      if (try_ripple_open_row_interval(
                              r, tx, uw, xl, yl, xh, sw, rh, ru0, 10.0 * rh, can_disp,
                              trial_rows, rip_cx, rip_disp)) {
                        const double step_u = std::abs(rip_cx - ux0) + std::abs(ry - uy0);
                        const double rip_score = eval_slot_score(li, rip_cx, ry) * 1.02 + 1.0e-2;
                        if (step_u <= max_subgraph_step && (best_r < 0 || rip_score < best_score) &&
                            ripple_neighbors_safe(rip_disp)) {
                          for (const auto& [vid, vx, vy] : rip_disp) {
                            save_node_pos(vid);
                            twx[vid] = vx;
                            twy[vid] = vy;
                            commit_node_parity(vid, vy, trial_poy, trial_fs);
                            swapped_partners.push_back(vid);
                          }
                          best_r = r;
                          best_is_swap = false;
                          best_ux = rip_cx;
                          best_score = rip_score;
                          break;
                        }
                        for (auto& kv : rip_backup) {
                          trial_rows[static_cast<size_t>(kv.first)] = std::move(kv.second);
                        }
                      }
                    }
                  }

                  if (best_r < 0) {
                    all_placed = false;
                    break;
                  }
                  const double new_uy = yl + static_cast<double>(best_r) * rh;
                  save_row(best_r);
                  if (!best_is_swap) {
                    auto& dst_rc = trial_rows[static_cast<size_t>(best_r)];
                    RowCell elem{best_ux, best_ux + uw, u};
                    auto ins = std::lower_bound(dst_rc.begin(), dst_rc.end(), elem,
                                                [](const RowCell& a, const RowCell& b) { return a.l < b.l; });
                    dst_rc.insert(ins, elem);
                    twx[u] = best_ux;
                    twy[u] = new_uy;
                    commit_node_parity(u, new_uy, trial_poy, trial_fs);
                  } else {
                    const int64_t kv = find_row_slot(trial_rows, best_r, best_v);
                    if (kv < 0) {
                      all_placed = false;
                      break;
                    }
                    save_node_pos(best_v);
                    const double vw = sx_ptr[best_v];
                    trial_rows[static_cast<size_t>(best_r)][static_cast<size_t>(kv)] = {best_ux, best_ux + uw, u};
                    auto& urc = trial_rows[static_cast<size_t>(ru0)];
                    RowCell velem{best_vx, best_vx + vw, best_v};
                    auto vins = std::lower_bound(urc.begin(), urc.end(), velem,
                                                 [](const RowCell& a, const RowCell& b) { return a.l < b.l; });
                    urc.insert(vins, velem);
                    twx[u] = best_ux;
                    twy[u] = new_uy;
                    twx[best_v] = best_vx;
                    twy[best_v] = uy0;
                    commit_node_parity(u, new_uy, trial_poy, trial_fs);
                    commit_node_parity(best_v, uy0, trial_poy, trial_fs);
                    swapped_partners.push_back(best_v);
                  }
                  is_placed[static_cast<size_t>(li)] = 1;
                }

                if (!all_placed) {
                  rollback_chain();
                  continue;
                }

                // O(k^2) same-row topological order polish for the placed subgraph cells.
                double cur_polish_star = eval_chain_star();
                for (int pass = 0; pass < 2; ++pass) {
                  bool improved_pass = false;
                  for (int i = 0; i < k; ++i) {
                    const int64_t ui = chain[static_cast<size_t>(i)];
                    const int64_t ri = std::clamp<int64_t>(
                        static_cast<int64_t>(std::llround((twy[ui] - yl) / rh)), 0, nrows - 1);
                    for (int j = i + 1; j < k; ++j) {
                      const int64_t uj = chain[static_cast<size_t>(j)];
                      const int64_t rj = std::clamp<int64_t>(
                          static_cast<int64_t>(std::llround((twy[uj] - yl) / rh)), 0, nrows - 1);
                      if (ri != rj) continue;
                      auto& rc = trial_rows[static_cast<size_t>(ri)];
                      const int64_t idx_i = find_row_slot(trial_rows, ri, ui);
                      const int64_t idx_j = find_row_slot(trial_rows, ri, uj);
                      if (idx_i < 0 || idx_j < 0) continue;
                      const int64_t nl = (idx_i < idx_j) ? ui : uj;
                      const int64_t nr = (idx_i < idx_j) ? uj : ui;
                      const int64_t idx_l = std::min(idx_i, idx_j);
                      const int64_t idx_r = std::max(idx_i, idx_j);
                      const double wl = sx_ptr[nl];
                      const double wr = sx_ptr[nr];
                      double nx_r = 0.0, nx_l = 0.0;
                      bool legal_swap = false;
                      if (idx_r == idx_l + 1) {
                        nx_r = rc[static_cast<size_t>(idx_l)].l;
                        nx_l = rc[static_cast<size_t>(idx_r)].r - wl;
                        const bool aligned_l = std::abs((nx_l - xl) / sw - std::round((nx_l - xl) / sw)) < 1.0e-4;
                        if (aligned_l && nx_r + wr <= nx_l + 1.0e-6) legal_swap = true;
                      } else if (std::abs(wl - wr) < 1.0e-6) {
                        nx_r = rc[static_cast<size_t>(idx_l)].l;
                        nx_l = rc[static_cast<size_t>(idx_r)].l;
                        legal_swap = true;
                      }
                      if (!legal_swap) continue;
                      const double old_xl = twx[nl];
                      const double old_xr = twx[nr];
                      twx[nl] = nx_l;
                      twx[nr] = nx_r;
                      const double trial_star = eval_chain_star();
                      if (trial_star < cur_polish_star - 1.0e-9) {
                        cur_polish_star = trial_star;
                        rc[static_cast<size_t>(idx_l)] = {nx_r, nx_r + wr, nr};
                        rc[static_cast<size_t>(idx_r)] = {nx_l, nx_l + wl, nl};
                        improved_pass = true;
                      } else {
                        twx[nl] = old_xl;
                        twx[nr] = old_xr;
                      }
                    }
                  }
                  if (!improved_pass) break;
                }

                const double new_chain_cost = cur_polish_star;
                if (!(new_chain_cost < cur_chain_cost * min_star_ratio)) {
                  rollback_chain();
                  continue;
                }
                double new_chain_whpwl = 0.0;
                for (int64_t net : inc_nets) {
                  const double w = (nw_ptr && net < nw_len) ? std::max(1.0, nw_ptr[net]) : 1.0;
                  new_chain_whpwl += w * eval_net_hpwl(net);
                }
                if (new_chain_whpwl > cur_chain_whpwl * 1.06 + 2.0 * static_cast<double>(k) * rh) {
                  rollback_chain();
                  continue;
                }
                bool side_regressed = false;
                for (const auto& [net, old_len] : chain_neg_side) {
                  if (eval_net_hpwl(net) > old_len + 1.0e-6) {
                    side_regressed = true;
                    break;
                  }
                }
                if (side_regressed) {
                  rollback_chain();
                  continue;
                }

                ++moved_chains;
                cells_moved_out += k;
              }
              return moved_chains;
            };

            auto try_chain_range = [&](size_t beg, size_t end) -> int {
              if (beg >= end) return 0;
              auto trial_work = work.clone();
              auto trial_rows = row_cells;
              auto trial_poy = base_poy;
              auto trial_fs = base_is_fs;
              int64_t moved_cells = 0;
              const int64_t w_chains = run_chain_subset(beg, end, trial_work, trial_rows, trial_poy, trial_fs, moved_cells);
              if (w_chains == 0) return 0;
              attempted_chains += w_chains;
              auto cand_pos = trial_work.to(pos1.options());
              if (check_op(cand_pos)) {
                sync_row_parity_pin_offsets(placedb, data, cand_pos);
                (void)guidance_fn(cand_pos, "post_crit_chain_wave");
                const auto post_t = flows::last_detailed_place_eval_wns_tns();
                const double tns_tol = std::max(50.0, 0.02 * std::abs(cur_tns));
                const bool wave_ok =
                    post_t &&
                    (post_t->first >= cur_wns - 0.15) &&
                    (post_t->second >= cur_tns - tns_tol) &&
                    (post_t->first > cur_wns + 0.05 || post_t->second > cur_tns + 20.0);
                if (wave_ok) {
                  work = std::move(trial_work);
                  row_cells = std::move(trial_rows);
                  base_poy = std::move(trial_poy);
                  base_is_fs = std::move(trial_fs);
                  pos1 = cand_pos;
                  cur_wns = post_t->first;
                  cur_tns = post_t->second;
                  update_best(pos1, cur_wns, cur_tns);
                  accepted_chains += w_chains;
                  accepted_chain_cells += moved_cells;
                  ++chain_waves_ok;
                  return 1;
                }
                sync_row_parity_pin_offsets(placedb, data, pos1);
              }
              ++chain_waves_rej;
              return -1;
            };

            std::function<bool(size_t, size_t, int)> try_chain_bisect =
                [&](size_t beg, size_t end, int bisect_depth) -> bool {
              if (beg >= end) return false;
              const int rc = try_chain_range(beg, end);
              if (rc > 0) return true;
              if (rc == 0) return false;
              if (bisect_depth > 0 && (end - beg) >= 2) {
                const size_t mid = beg + (end - beg) / 2;
                const bool left_ok = try_chain_bisect(beg, mid, bisect_depth - 1);
                const bool right_ok = try_chain_bisect(mid, end, bisect_depth - 1);
                return left_ok || right_ok;
              }
              return false;
            };

            size_t c_cursor = 0;
            for (size_t wi = 0; wi < chain_wave_sizes.size() && c_cursor < chains.size(); ++wi) {
              const size_t cend = std::min(chains.size(), c_cursor + chain_wave_sizes[wi]);
              (void)try_chain_bisect(c_cursor, cend, chain_bisect_depths[wi]);
              c_cursor = cend;
            }

            if (accepted_chains > 0) {
              flows::invalidate_dp_exact_egr_cache();
              std::clog << "[DP-CRIT-CHAIN:" << tier_tag << "] compacted " << accepted_chains << "/"
                        << attempted_chains << " subgraphs (" << accepted_chain_cells << " cells, waves="
                        << chain_waves_ok << " ok, " << chain_waves_rej << " rej): wns "
                        << pre_chain_wns << " -> " << cur_wns << " ps, tns "
                        << pre_chain_tns << " -> " << cur_tns << " ps\n";
            } else if (attempted_chains > 0) {
              std::clog << "[DP-CRIT-CHAIN:" << tier_tag << "] rejected " << attempted_chains
                        << " subgraphs across " << chain_waves_rej << " waves (wns " << pre_chain_wns
                        << " -> " << cur_wns << " ps)\n";
            }
            return accepted_chains;
          };

          // Tier A: Tight direct-critical chains (k <= 4, step <= min(0.25*die_span, 40*rh))
          {
            const double* cwx = work.data_ptr<double>();
            const double* cwy = cwx + num_nodes;
            const auto seeds_a = build_ranked_seeds(cwx, cwy);
            std::vector<uint8_t> claimed(static_cast<size_t>(num_mov), 0);
            std::vector<std::vector<int64_t>> tight_chains;
            for (const auto& [score, seed] : seeds_a) {
              (void)score;
              if (claimed[static_cast<size_t>(seed)]) continue;
              std::vector<int64_t> chain = {seed};
              claimed[static_cast<size_t>(seed)] = 1;
              while (chain.size() < 4) {
                int64_t best_nb = -1;
                double best_score = 0.0;
                for (int64_t u : chain) {
                  for (int64_t idx = sp_ns[u]; idx < sp_ns[u + 1]; ++idx) {
                    const bool is_direct = (sp_a_direct && sp_a_direct[idx] > 0.0) || (sp_b[idx] > 0.0);
                    if (!is_direct) continue;
                    const int64_t sp = sp_sp[idx], op = sp_op[idx];
                    const int64_t nb = p2n[op];
                    if (nb < 0 || nb >= sp_n || nb >= num_mov) continue;
                    if (claimed[static_cast<size_t>(nb)] || !is_movable_single_row(nb)) continue;
                    const double d = std::abs((cwx[u] + pox[sp]) - (cwx[nb] + pox[op])) +
                                     std::abs((cwy[u] + base_poy[static_cast<size_t>(sp)]) - (cwy[nb] + base_poy[static_cast<size_t>(op)]));
                    const double sc = (sp_a[idx] + 2.0 * sp_b[idx] * d) * std::max(d, rh);
                    if (sc > best_score) {
                      best_score = sc;
                      best_nb = nb;
                    }
                  }
                }
                if (best_nb < 0) break;
                chain.push_back(best_nb);
                claimed[static_cast<size_t>(best_nb)] = 1;
              }
              if (chain.size() >= 2) tight_chains.push_back(std::move(chain));
            }
            const int64_t acc_a = run_subgraph_tier(
                "tight", tight_chains, std::min(0.25 * die_span, 40.0 * rh), 0.985,
                {4, 12, 32, 80}, {3, 2, 0, 0});
            if (acc_a > 0) {
              refresh_chain_guidance_if_stale("post_crit_chain_tight_refresh");
            }
          }

          // Tier B: Collective off-path sibling clusters (k <= 8, step <= min(0.35*die_span, 80*rh))
          // strictly targeting worst multi-fanout (FO >= 4) critical stems with >= 2 distant siblings.
          {
            const double* cwx = work.data_ptr<double>();
            const double* cwy = cwx + num_nodes;
            const auto seeds_b = build_ranked_seeds(cwx, cwy);
            std::vector<uint8_t> claimed(static_cast<size_t>(num_mov), 0);
            std::vector<std::vector<int64_t>> sib_clusters;
            for (const auto& [score, seed] : seeds_b) {
              (void)score;
              if (claimed[static_cast<size_t>(seed)]) continue;
              // Require seed to sit on a shared critical multi-fanout net (deg >= 4) with >= 2 distant siblings.
              bool has_fo4_crit_net = false;
              for (int64_t idx = sp_ns[seed]; idx < sp_ns[seed + 1]; ++idx) {
                const int64_t net = p2net[sp_sp[idx]];
                if (net >= 0 && net < num_nets && (fnet2ps[net + 1] - fnet2ps[net]) >= 4) {
                  has_fo4_crit_net = true;
                  break;
                }
              }
              if (!has_fo4_crit_net) continue;
              std::vector<int64_t> cluster = {seed};
              claimed[static_cast<size_t>(seed)] = 1;
              // Include up to 2 direct-critical neighbors on the stem (<= 3 direct cells).
              while (cluster.size() < 3) {
                int64_t best_nb = -1;
                double best_sc = 0.0;
                for (int64_t u : cluster) {
                  for (int64_t idx = sp_ns[u]; idx < sp_ns[u + 1]; ++idx) {
                    const bool is_direct = (sp_a_direct && sp_a_direct[idx] > 0.0) || (sp_b[idx] > 0.0);
                    if (!is_direct) continue;
                    const int64_t sp = sp_sp[idx], op = sp_op[idx];
                    const int64_t nb = p2n[op];
                    if (nb < 0 || nb >= sp_n || nb >= num_mov) continue;
                    if (claimed[static_cast<size_t>(nb)] || !is_movable_single_row(nb)) continue;
                    const double d = std::abs((cwx[u] + pox[sp]) - (cwx[nb] + pox[op])) +
                                     std::abs((cwy[u] + base_poy[static_cast<size_t>(sp)]) - (cwy[nb] + base_poy[static_cast<size_t>(op)]));
                    const double sc = (sp_a[idx] + 2.0 * sp_b[idx] * d) * std::max(d, rh);
                    if (sc > best_sc) { best_sc = sc; best_nb = nb; }
                  }
                }
                if (best_nb < 0) break;
                cluster.push_back(best_nb);
                claimed[static_cast<size_t>(best_nb)] = 1;
              }
              const size_t direct_cnt = cluster.size();
              size_t sib_added = 0;
              while (cluster.size() < 8) {
                int64_t best_nb = -1;
                double best_sc = 0.0;
                for (size_t ci = 0; ci < direct_cnt; ++ci) {
                  const int64_t u = cluster[ci];
                  for (int64_t idx = sp_ns[u]; idx < sp_ns[u + 1]; ++idx) {
                    const int64_t sp = sp_sp[idx], op = sp_op[idx];
                    const int64_t net = p2net[sp];
                    if (net < 0 || net >= num_nets || (fnet2ps[net + 1] - fnet2ps[net]) < 4) continue;
                    const int64_t nb = p2n[op];
                    if (nb < 0 || nb >= sp_n || nb >= num_mov) continue;
                    if (claimed[static_cast<size_t>(nb)] || !is_movable_single_row(nb)) continue;
                    const double d = std::abs((cwx[u] + pox[sp]) - (cwx[nb] + pox[op])) +
                                     std::abs((cwy[u] + base_poy[static_cast<size_t>(sp)]) - (cwy[nb] + base_poy[static_cast<size_t>(op)]));
                    if (d <= 4.0 * rh) continue;
                    const double sc = (sp_a[idx] + 2.0 * sp_b[idx] * d) * d;
                    if (sc > best_sc) { best_sc = sc; best_nb = nb; }
                  }
                }
                if (best_nb < 0) break;
                cluster.push_back(best_nb);
                claimed[static_cast<size_t>(best_nb)] = 1;
                ++sib_added;
              }
              if (sib_added >= 2) {
                sib_clusters.push_back(std::move(cluster));
              } else {
                for (int64_t u : cluster) claimed[static_cast<size_t>(u)] = 0;
              }
            }
            (void)run_subgraph_tier(
                "sibling", sib_clusters, std::min(0.35 * die_span, 80.0 * rh), 0.98,
                {2, 6, 16, 32}, {2, 2, 0, 0});
          }
        }
      }
    }
  }
  if (guidance_fn && has_best_timing && best_pos.defined()) {
    (void)guidance_fn(pos1, "post_dp_final");
    if (const auto final_timing = flows::last_detailed_place_eval_wns_tns()) {
      if (is_timing_regression(best_wns, best_tns, final_timing->first, final_timing->second)) {
        std::clog << "[DP-TIMING-GUARD] final DP regressed timing (wns " << best_wns << " -> " << final_timing->first
                  << " ps, tns " << best_tns << " -> " << final_timing->second
                  << " ps); restoring best legal placement\n";
        pos1 = best_pos;
        sync_row_parity_pin_offsets(placedb, data, pos1);
      }
    }
  }
  return pos1;
}

torch::Tensor run_legalize_with_padding_fallback(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                                                 PlaceDataCollection& data,
                                                 std::shared_ptr<ops::LegalityCheck>& check_op,
                                                 torch::Tensor& pos,
                                                 const DMetricLegalizeOptions* d_metric) {
  const bool can_degrade = !cfg.gp.egr_padding_flag;
  const double site_w = std::max(placedb.site_width > 0.0 ? placedb.site_width : 1.0, 1e-12);
  while (true) {
    const double cur_pad = cfg.geometry.cell_padding_x;
    torch::Tensor candidate;
    bool is_legal = false;
    try {
      candidate = run_ordinary_legalize(placedb, data, *check_op, pos,
                                        cfg.timing.star.row_gap_blockages_enabled, d_metric);
      is_legal = (can_degrade && cur_pad > 0.0 && check_op) ? (*check_op)(candidate) : true;
    } catch (const std::runtime_error&) {
      if (!can_degrade || cur_pad <= 0.0) throw;
      candidate = torch::Tensor();
      is_legal = false;
    }
    if (is_legal && candidate.defined()) return candidate;
    if (!can_degrade || cur_pad <= 0.0) return candidate;

    double next_pad = 0.0;
    if (cur_pad > site_w + 1e-9) {
      next_pad = site_w * std::floor(std::max(0.0, cur_pad - site_w) / site_w);
    }
    if (next_pad >= cur_pad - 1e-12) next_pad = 0.0;
    std::clog << "WARNING: Padded legalization failed at cell_padding_x=" << cur_pad
              << "; degrading cell_padding_x to " << next_pad << " and retrying\n";
    set_active_cell_padding(cfg, placedb, data, pos, next_pad);
    check_op = make_legality_check(placedb, data);
  }
}

void restore_cell_padding_x(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                            PlaceDataCollection& data, torch::Tensor& pos) {
  recover_active_cell_padding(cfg, placedb, data, pos);
}

void apply_placement_to_placedb(const PlaceOptConfig& cfg, MacroPlaceDB& placedb, const torch::Tensor& pos) {
  const auto cur_pos = pos.detach().cpu().contiguous();
  const int64_t num_nodes = placedb.num_nodes();
  const int64_t num_movable = placedb.num_movable_nodes();
  const float* p = cur_pos.data_ptr<float>();
  placedb.apply(cfg, std::vector<float>(p, p + num_movable),
                std::vector<float>(p + num_nodes, p + num_nodes + num_movable));
}

PlacementLegalizer::PlacementLegalizer(const PlaceOptConfig& cfg, MacroPlaceDB& placedb)
    : BasicPlace(cfg, placedb), legality_check_op(make_legality_check(placedb, *data_collections)) {}

bool PlacementLegalizer::check_legality() const {
  return legality_check_op && (*legality_check_op)(pos);
}

double PlacementLegalizer::compute_hpwl() const {
  torch::NoGradGuard no_grad;
  return op_collections.hpwl_op(pos).item<double>();
}

double PlacementLegalizer::compute_rsmt_wl(const MacroPlaceDB& placedb) {
  torch::NoGradGuard no_grad;
  return (op_collections.rsmt_wl_op(pos) / placedb.dbu).item<double>();
}

PlacementLegalizer::Result PlacementLegalizer::run(PlaceOptConfig& cfg, MacroPlaceDB& placedb, bool apply_to_placedb,
                                                   const DMetricLegalizeOptions* d_metric) {
  reject_unsupported_legalize_flags(cfg);
  auto& d = *data_collections;
  int64_t step = 0;
  std::map<std::string, EvalMetrics::Op> hpwl_ops = {{"hpwl", op_collections.hpwl_op}};

  if (stage_hook) stage_hook("global_place", pos);

  if (cfg.gp.legalize_flag && cfg.gp.macro_place_flag) {
    const auto tt = std::chrono::steady_clock::now();
    std::clog << "Start macro legalization\n";
    ops::MacroLegalize ml(d.geom.node_size_x, d.geom.node_size_y, d.geom.num_pins_in_nodes, d.geom.flat_region_boxes,
                          d.geom.flat_region_boxes_start, d.geom.node2fence_region_map, placedb.xl, placedb.yl,
                          placedb.xh, placedb.yh, placedb.site_width, placedb.row_height, placedb.num_bins_x,
                          placedb.num_bins_y, placedb.num_movable_nodes(), placedb.num_terminal_NIs,
                          placedb.num_filler_nodes);
    {
      auto result = ml(pos.detach().clone(), pos);
      torch::NoGradGuard no_grad;
      pos.detach().copy_(result);
    }
    if ((cfg.routability.fast_egr_l_shape_flag && cfg.l_shape.l_shape_routability_flag)
        || (cfg.routability.fast_egr_area_adjust_flag && cfg.routability.routability_opt_flag)) {
      if (ops::has_active_idb_design()) {
        ops::write_back_movable_lpos(pos, cfg, placedb);
      }
      ops::invalidate_fast_egr_sessions(placedb);
    }
    std::clog << "Macro legalization takes " << elapsed(tt) << " seconds\n";
    EvalMetrics metric(step++);
    metric.evaluate(hpwl_ops, {}, pos, 0);
    std::clog << metric.str() << "\n";
  }

  if (cfg.gp.legalize_flag) {
    const bool skip_when_legal =
        !cfg.gp.global_place_flag && cfg.gp.skip_legalize_if_legal_flag
        && legality_check_op && (*legality_check_op)(pos);
    if (skip_when_legal) {
      std::clog << "Input placement is already legal under active cell widths; skipping redundant legalization\n";
      sync_row_parity_pin_offsets(placedb, d, pos, &placedb);
      EvalMetrics metric(step++);
      metric.evaluate(hpwl_ops, {}, pos, 0);
      std::clog << metric.str() << "\n";
    } else {
      const auto tt = std::chrono::steady_clock::now();
      {
        auto result = run_legalize_with_padding_fallback(cfg, placedb, d, legality_check_op, pos, d_metric);
        torch::NoGradGuard no_grad;
        pos.detach().copy_(result);
      }
      const int64_t flipped = sync_row_parity_pin_offsets(placedb, d, pos, &placedb);
      if (flipped > 0) {
        std::clog << "post-legalization row-parity pin_offset_y sync flipped " << flipped << " cells\n";
      }
      std::clog << "legalization takes " << elapsed(tt) << " seconds\n";
      EvalMetrics metric(step++);
      metric.evaluate(hpwl_ops, {}, pos, 0);
      std::clog << metric.str() << "\n";
    }
  }

  if (stage_hook) stage_hook("legalize", pos);

  const bool keep_padding_in_dp =
      cfg.gp.detailed_place_flag && cfg.gp.detailed_place_with_padding_flag && cfg.geometry.cell_padding_x > 0.0;
  if (!keep_padding_in_dp) {
    restore_cell_padding_x(cfg, placedb, d, pos);
    legality_check_op = make_legality_check(placedb, d);
  }
  if (cfg.gp.plot_flag) plot(cfg, step, pos);

  if (cfg.gp.detailed_place_flag) {
    const auto tt = std::chrono::steady_clock::now();
    struct PaddingRecoveryGuard {
      bool active;
      PlaceOptConfig& cfg;
      MacroPlaceDB& placedb;
      PlaceDataCollection& data;
      torch::Tensor& pos;
      std::shared_ptr<ops::LegalityCheck>& check_op;
      ~PaddingRecoveryGuard() {
        if (active) {
          recover_active_cell_padding(cfg, placedb, data, pos);
          check_op = make_legality_check(placedb, data);
        }
      }
    } guard{keep_padding_in_dp, cfg, placedb, d, pos, legality_check_op};
    {
      flows::DetailedPlaceGuidanceFn guidance_fn;
      std::unique_ptr<PlaceObj> dp_model;
      if (cfg.gp.detailed_place_timing_weight_flag &&
          (op_collections.timing_propagation_op ||
           (cfg.timing.with_sta && placedb.timing.has_value()))) {
        const auto stage = cfg.gp.stages.empty() ? GlobalPlaceStageConfig{} : cfg.gp.stages.front();
        dp_model = std::make_unique<PlaceObj>(0.0, cfg, placedb, d, op_collections, stage);
        if (op_collections.timing_propagation_op) {
          guidance_fn = [&, model_ptr = dp_model.get()](const torch::Tensor& cur_pos,
                                                        const std::string& stage_label)
              -> std::optional<ops::DetailedPlaceGuidance> {
            auto [guidance, _summary] = flows::evaluate_detailed_place_guidance(
                model_ptr, cfg, placedb, d, op_collections, cur_pos, stage_label, {});
            return guidance;
          };
        }
      }
      auto result = run_detailed_placement(cfg, placedb, d, *legality_check_op, pos, guidance_fn);
      torch::NoGradGuard no_grad;
      pos.detach().copy_(result);
    }
    sync_row_parity_pin_offsets(placedb, d, pos, &placedb);
    guard.active = false;
    if (keep_padding_in_dp) {
      recover_active_cell_padding(cfg, placedb, d, pos);
      legality_check_op = make_legality_check(placedb, d);
    }
    std::clog << "detailed placement takes " << elapsed(tt) << " seconds\n";
    EvalMetrics metric(step++);
    metric.evaluate(hpwl_ops, {}, pos, 0);
    std::clog << metric.str() << "\n";
    if (stage_hook) stage_hook("detailed_place", pos);
  }

  if (apply_to_placedb) apply_placement_to_placedb(cfg, placedb, pos);

  torch::NoGradGuard no_grad;
  d.conn.net_weights.fill_(1.0);
  Result out;
  out.hpwl = compute_hpwl();
  out.rsmt_wl = compute_rsmt_wl(placedb);
  out.legal = check_legality();
  out.status = "ok";
  std::clog << "flute rsmt " << out.rsmt_wl << " um\n";
  std::clog << "unweighted hpwl " << out.hpwl << "\n";
  if (stage_hook) stage_hook("final", pos);
  return out;
}

}  // namespace ecc_placeopt
