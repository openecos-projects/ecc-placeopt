#include <ecc_placeopt/flows/star_tdp.h>
#include <ecc_placeopt/ops/macro_exclusion/macro_exclusion_field.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace ecc_placeopt::ops {

#if ECC_PLACEOPT_HAS_CUDA
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> eval_cubic_bspline_2d_cuda_launch(
    const torch::Tensor& grid,
    const torch::Tensor& cx,
    const torch::Tensor& cy,
    double g_xl,
    double g_yl,
    double h_g);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> macro_bspline_obj_forward_cuda_launch(
    const torch::Tensor& pos,
    const torch::Tensor& grid,
    const torch::Tensor& active_idx,
    const torch::Tensor& weights,
    const torch::Tensor& half_w,
    const torch::Tensor& half_h,
    int64_t num_nodes,
    double g_xl,
    double g_yl,
    double h_g);

torch::Tensor macro_bspline_obj_backward_cuda_launch(
    const torch::Tensor& active_idx,
    const torch::Tensor& fgx,
    const torch::Tensor& fgy,
    const torch::Tensor& grad_output,
    int64_t num_nodes,
    int64_t num_total);
#endif

namespace {

inline double smoothstep01(double u) {
  const double x = std::clamp(u, 0.0, 1.0);
  return x * x * (3.0 - 2.0 * x);
}

// Felzenszwalb & Huttenlocher (2012) exact O(n) 1D squared Euclidean distance transform.
void edt_1d_sq(const double* f, double* d, int64_t n,
               std::vector<int64_t>& v, std::vector<double>& z) {
  constexpr double kInfThresh = 1.0e29;
  int64_t first = -1;
  for (int64_t q = 0; q < n; ++q) {
    if (f[q] < kInfThresh) {
      first = q;
      break;
    }
  }
  if (first < 0) {
    for (int64_t p = 0; p < n; ++p) d[p] = 1.0e30;
    return;
  }

  int64_t k = 0;
  v[0] = first;
  z[0] = -std::numeric_limits<double>::infinity();
  z[1] = std::numeric_limits<double>::infinity();
  for (int64_t q = first + 1; q < n; ++q) {
    if (f[q] >= kInfThresh) continue;
    const double fq_qq = f[q] + static_cast<double>(q) * static_cast<double>(q);
    double s = 0.0;
    while (true) {
      const int64_t r = v[static_cast<size_t>(k)];
      const double fr_rr = f[r] + static_cast<double>(r) * static_cast<double>(r);
      s = (fq_qq - fr_rr) / (2.0 * static_cast<double>(q - r));
      if (s > z[static_cast<size_t>(k)]) break;
      --k;
    }
    ++k;
    v[static_cast<size_t>(k)] = q;
    z[static_cast<size_t>(k)] = s;
    z[static_cast<size_t>(k + 1)] = std::numeric_limits<double>::infinity();
  }

  int64_t j = 0;
  for (int64_t p = 0; p < n; ++p) {
    const double pd = static_cast<double>(p);
    while (z[static_cast<size_t>(j + 1)] < pd) ++j;
    const double diff = pd - static_cast<double>(v[static_cast<size_t>(j)]);
    d[p] = diff * diff + f[v[static_cast<size_t>(j)]];
  }
}

std::vector<double> exact_edt_2d_pixels(const std::vector<uint8_t>& foreground,
                                        int64_t ny,
                                        int64_t nx) {
  const size_t total = static_cast<size_t>(ny * nx);
  std::vector<double> tmp(total, 0.0);
  std::vector<double> out(total, 0.0);

  // Pass 1: horizontal (along x)
  #pragma omp parallel
  {
    std::vector<double> f(static_cast<size_t>(nx));
    std::vector<double> d(static_cast<size_t>(nx));
    std::vector<int64_t> v(static_cast<size_t>(nx));
    std::vector<double> z(static_cast<size_t>(nx + 1));
    #pragma omp for schedule(static)
    for (int64_t y = 0; y < ny; ++y) {
      const size_t row = static_cast<size_t>(y * nx);
      for (int64_t x = 0; x < nx; ++x) {
        f[static_cast<size_t>(x)] = foreground[row + static_cast<size_t>(x)] ? 1.0e30 : 0.0;
      }
      edt_1d_sq(f.data(), d.data(), nx, v, z);
      for (int64_t x = 0; x < nx; ++x) {
        tmp[row + static_cast<size_t>(x)] = d[static_cast<size_t>(x)];
      }
    }
  }

  // Pass 2: vertical (along y)
  #pragma omp parallel
  {
    std::vector<double> f(static_cast<size_t>(ny));
    std::vector<double> d(static_cast<size_t>(ny));
    std::vector<int64_t> v(static_cast<size_t>(ny));
    std::vector<double> z(static_cast<size_t>(ny + 1));
    #pragma omp for schedule(static)
    for (int64_t x = 0; x < nx; ++x) {
      for (int64_t y = 0; y < ny; ++y) {
        f[static_cast<size_t>(y)] = tmp[static_cast<size_t>(y * nx + x)];
      }
      edt_1d_sq(f.data(), d.data(), ny, v, z);
      for (int64_t y = 0; y < ny; ++y) {
        out[static_cast<size_t>(y * nx + x)] = std::sqrt(std::max(d[static_cast<size_t>(y)], 0.0));
      }
    }
  }
  return out;
}

std::vector<uint8_t> rasterize_boxes(const std::vector<RowGapBox>& boxes,
                                     double g_xl,
                                     double g_yl,
                                     double h_g,
                                     int64_t nx,
                                     int64_t ny) {
  std::vector<uint8_t> mask(static_cast<size_t>(ny * nx), 0);
  if (boxes.empty() || nx <= 0 || ny <= 0) return mask;

  std::vector<int32_t> diff(static_cast<size_t>((ny + 1) * (nx + 1)), 0);
  const int64_t stride = nx + 1;
  bool any = false;
  for (const auto& b : boxes) {
    int64_t ix0 = static_cast<int64_t>(std::ceil((b.xl - g_xl) / h_g - 0.5 - 1.0e-9));
    int64_t ix1 = static_cast<int64_t>(std::floor((b.xh - g_xl) / h_g - 0.5 + 1.0e-9)) + 1;
    int64_t iy0 = static_cast<int64_t>(std::ceil((b.yl - g_yl) / h_g - 0.5 - 1.0e-9));
    int64_t iy1 = static_cast<int64_t>(std::floor((b.yh - g_yl) / h_g - 0.5 + 1.0e-9)) + 1;
    ix0 = std::clamp<int64_t>(ix0, 0, nx);
    ix1 = std::clamp<int64_t>(ix1, 0, nx);
    iy0 = std::clamp<int64_t>(iy0, 0, ny);
    iy1 = std::clamp<int64_t>(iy1, 0, ny);
    if (ix1 <= ix0 || iy1 <= iy0) continue;
    any = true;
    diff[static_cast<size_t>(iy0 * stride + ix0)] += 1;
    diff[static_cast<size_t>(iy0 * stride + ix1)] -= 1;
    diff[static_cast<size_t>(iy1 * stride + ix0)] -= 1;
    diff[static_cast<size_t>(iy1 * stride + ix1)] += 1;
  }
  if (!any) return mask;

  // Prefix sum along y, then along x
  for (int64_t y = 1; y <= ny; ++y) {
    for (int64_t x = 0; x <= nx; ++x) {
      diff[static_cast<size_t>(y * stride + x)] += diff[static_cast<size_t>((y - 1) * stride + x)];
    }
  }
  for (int64_t y = 0; y < ny; ++y) {
    int32_t acc = 0;
    for (int64_t x = 0; x < nx; ++x) {
      acc += diff[static_cast<size_t>(y * stride + x)];
      mask[static_cast<size_t>(y * nx + x)] = (acc > 0) ? 1 : 0;
    }
  }
  return mask;
}

std::vector<double> gaussian_smooth_2d_nearest(const std::vector<double>& src,
                                               int64_t ny,
                                               int64_t nx,
                                               double sigma) {
  if (sigma <= 0.0 || ny <= 0 || nx <= 0) return src;
  const int64_t radius = std::max<int64_t>(1, static_cast<int64_t>(4.0 * sigma + 0.5));
  std::vector<double> kernel(static_cast<size_t>(2 * radius + 1), 0.0);
  double ksum = 0.0;
  for (int64_t r = -radius; r <= radius; ++r) {
    const double w = std::exp(-0.5 * (static_cast<double>(r) / sigma) * (static_cast<double>(r) / sigma));
    kernel[static_cast<size_t>(r + radius)] = w;
    ksum += w;
  }
  for (double& w : kernel) w /= ksum;

  std::vector<double> tmp(src.size(), 0.0);
  std::vector<double> dst(src.size(), 0.0);
  #pragma omp parallel for schedule(static)
  for (int64_t y = 0; y < ny; ++y) {
    const size_t row = static_cast<size_t>(y * nx);
    for (int64_t x = 0; x < nx; ++x) {
      double acc = 0.0;
      for (int64_t r = -radius; r <= radius; ++r) {
        const int64_t xx = std::clamp<int64_t>(x + r, 0, nx - 1);
        acc += kernel[static_cast<size_t>(r + radius)] * src[row + static_cast<size_t>(xx)];
      }
      tmp[row + static_cast<size_t>(x)] = acc;
    }
  }
  #pragma omp parallel for schedule(static)
  for (int64_t y = 0; y < ny; ++y) {
    const size_t row = static_cast<size_t>(y * nx);
    for (int64_t x = 0; x < nx; ++x) {
      double acc = 0.0;
      for (int64_t r = -radius; r <= radius; ++r) {
        const int64_t yy = std::clamp<int64_t>(y + r, 0, ny - 1);
        acc += kernel[static_cast<size_t>(r + radius)] * tmp[static_cast<size_t>(yy * nx + x)];
      }
      dst[row + static_cast<size_t>(x)] = acc;
    }
  }
  return dst;
}

std::vector<uint8_t> build_bspline_support_mask_5x5(const std::vector<double>& psi,
                                                    int64_t ny,
                                                    int64_t nx) {
  const size_t total = static_cast<size_t>(ny * nx);
  std::vector<uint8_t> tmp(total, 0);
  std::vector<uint8_t> out(total, 0);
  #pragma omp parallel for schedule(static)
  for (int64_t y = 0; y < ny; ++y) {
    const size_t row = static_cast<size_t>(y * nx);
    for (int64_t x = 0; x < nx; ++x) {
      uint8_t hit = 0;
      const int64_t x0 = std::max<int64_t>(0, x - 2);
      const int64_t x1 = std::min<int64_t>(nx - 1, x + 2);
      for (int64_t xx = x0; xx <= x1; ++xx) {
        if (psi[row + static_cast<size_t>(xx)] > 0.0) {
          hit = 1;
          break;
        }
      }
      tmp[row + static_cast<size_t>(x)] = hit;
    }
  }
  #pragma omp parallel for schedule(static)
  for (int64_t y = 0; y < ny; ++y) {
    const int64_t y0 = std::max<int64_t>(0, y - 2);
    const int64_t y1 = std::min<int64_t>(ny - 1, y + 2);
    for (int64_t x = 0; x < nx; ++x) {
      uint8_t hit = 0;
      for (int64_t yy = y0; yy <= y1; ++yy) {
        if (tmp[static_cast<size_t>(yy * nx + x)]) {
          hit = 1;
          break;
        }
      }
      out[static_cast<size_t>(y * nx + x)] = hit;
    }
  }
  return out;
}

torch::Tensor dirichlet_torsion_cg_single(const torch::Tensor& mask_t,
                                          double h_g,
                                          const torch::Tensor& v_init,
                                          int64_t max_iters,
                                          double rtol) {
  torch::NoGradGuard no_grad;
  const int64_t ny = mask_t.size(0);
  const int64_t nx = mask_t.size(1);
  auto b = mask_t * (h_g * h_g);
  const double b_norm_sq = (b * b).sum().item<double>();
  if (b_norm_sq <= 0.0) return torch::zeros_like(b);
  const double tol_sq = (rtol * rtol) * b_norm_sq;

  auto matvec = [&](const torch::Tensor& u) {
    auto out = 4.0 * u;
    if (ny > 1) {
      out.narrow(0, 1, ny - 1).sub_(u.narrow(0, 0, ny - 1));
      out.narrow(0, 0, ny - 1).sub_(u.narrow(0, 1, ny - 1));
    }
    if (nx > 1) {
      out.narrow(1, 1, nx - 1).sub_(u.narrow(1, 0, nx - 1));
      out.narrow(1, 0, nx - 1).sub_(u.narrow(1, 1, nx - 1));
    }
    return out.mul_(mask_t);
  };

  auto v = v_init.defined() ? (v_init * mask_t) : torch::zeros_like(b);
  auto r = v_init.defined() ? ((b - matvec(v)) * mask_t) : b.clone();
  auto p = r.clone();
  double rs_old = (r * r).sum().item<double>();
  if (rs_old > tol_sq) {
    for (int64_t it = 0; it < max_iters; ++it) {
      auto ap = matvec(p);
      const double p_ap = (p * ap).sum().item<double>();
      if (p_ap <= 1.0e-30) break;
      const double alpha = rs_old / p_ap;
      v.add_(p, alpha);
      r.add_(ap, -alpha);
      const double rs_new = (r * r).sum().item<double>();
      if (rs_new <= tol_sq) break;
      p.mul_(rs_new / rs_old).add_(r);
      rs_old = rs_new;
    }
  }
  return v.clamp_min(0.0);
}

std::vector<double> solve_dirichlet_torsion_multilevel_on_device(
    const std::vector<uint8_t>& mask_vec,
    int64_t ny,
    int64_t nx,
    double h_g,
    const torch::Device& device,
    int64_t coarse_stride = 4,
    int64_t coarse_iters = 600,
    int64_t fine_iters = 220,
    double rtol = 1.0e-5) {
  torch::NoGradGuard no_grad;
  auto mask_cpu = torch::tensor(mask_vec, torch::kUInt8).reshape({ny, nx}).to(torch::kFloat64);
  auto mask_t = mask_cpu.to(device);
  torch::Tensor v_sol;
  if (std::min(ny, nx) < 4 * coarse_stride) {
    v_sol = dirichlet_torsion_cg_single(mask_t, h_g, torch::Tensor(),
                                        std::max(coarse_iters, fine_iters), rtol);
  } else {
    namespace F = torch::nn::functional;
    auto pooled = F::avg_pool2d(
        mask_t.unsqueeze(0).unsqueeze(0),
        F::AvgPool2dFuncOptions(coarse_stride).stride(coarse_stride))
                      .squeeze(0)
                      .squeeze(0);
    auto mask_coarse = (pooled > 0.5).to(torch::kFloat64);
    auto v_coarse = dirichlet_torsion_cg_single(
        mask_coarse, h_g * static_cast<double>(coarse_stride), torch::Tensor(),
        coarse_iters, std::min(rtol, 1.0e-6));
    auto v_init = F::interpolate(
        v_coarse.unsqueeze(0).unsqueeze(0),
        F::InterpolateFuncOptions()
            .size(std::vector<int64_t>{ny, nx})
            .mode(torch::kBilinear)
            .align_corners(false))
                      .squeeze(0)
                      .squeeze(0);
    v_sol = dirichlet_torsion_cg_single(mask_t, h_g, v_init, fine_iters, rtol);
  }
  auto v_cpu = v_sol.to(torch::kCPU, torch::kFloat64).contiguous();
  const double* ptr = v_cpu.data_ptr<double>();
  return std::vector<double>(ptr, ptr + ny * nx);
}

std::vector<double> solve_dirichlet_torsion_multilevel(
    const std::vector<uint8_t>& mask_vec,
    int64_t ny,
    int64_t nx,
    double h_g,
    const torch::Device& device) {
  bool any = false;
  for (uint8_t m : mask_vec) {
    if (m) {
      any = true;
      break;
    }
  }
  if (!any) return std::vector<double>(static_cast<size_t>(ny * nx), 0.0);
  try {
    return solve_dirichlet_torsion_multilevel_on_device(mask_vec, ny, nx, h_g, device);
  } catch (const c10::OutOfMemoryError&) {
    if (device.is_cuda()) {
      return solve_dirichlet_torsion_multilevel_on_device(mask_vec, ny, nx, h_g, torch::Device(torch::kCPU));
    }
    throw;
  }
}

void eval_bspline_point_cpu(
    const float* grid,
    int64_t ny,
    int64_t nx,
    double cx,
    double cy,
    double g_xl,
    double g_yl,
    double inv_h,
    double& out_val,
    double& out_gx,
    double& out_gy) {
  const double u_max = static_cast<double>(nx - 2) - 1.0e-5;
  const double v_max = static_cast<double>(ny - 2) - 1.0e-5;
  const double u = std::clamp((cx - g_xl) * inv_h - 0.5, 1.0, u_max);
  const double v = std::clamp((cy - g_yl) * inv_h - 0.5, 1.0, v_max);
  const int64_t ix = static_cast<int64_t>(std::floor(u));
  const int64_t iy = static_cast<int64_t>(std::floor(v));
  const double tx = u - static_cast<double>(ix);
  const double ty = v - static_cast<double>(iy);

  const double omt_x = 1.0 - tx;
  const double tx2 = tx * tx;
  const double tx3 = tx2 * tx;
  const double bx[4] = {
      (1.0 / 6.0) * omt_x * omt_x * omt_x,
      (1.0 / 6.0) * (3.0 * tx3 - 6.0 * tx2 + 4.0),
      (1.0 / 6.0) * (-3.0 * tx3 + 3.0 * tx2 + 3.0 * tx + 1.0),
      (1.0 / 6.0) * tx3,
  };
  const double dbx[4] = {
      -0.5 * omt_x * omt_x,
      0.5 * (3.0 * tx2 - 4.0 * tx),
      0.5 * (-3.0 * tx2 + 2.0 * tx + 1.0),
      0.5 * tx2,
  };

  const double omt_y = 1.0 - ty;
  const double ty2 = ty * ty;
  const double ty3 = ty2 * ty;
  const double by[4] = {
      (1.0 / 6.0) * omt_y * omt_y * omt_y,
      (1.0 / 6.0) * (3.0 * ty3 - 6.0 * ty2 + 4.0),
      (1.0 / 6.0) * (-3.0 * ty3 + 3.0 * ty2 + 3.0 * ty + 1.0),
      (1.0 / 6.0) * ty3,
  };
  const double dby[4] = {
      -0.5 * omt_y * omt_y,
      0.5 * (3.0 * ty2 - 4.0 * ty),
      0.5 * (-3.0 * ty2 + 2.0 * ty + 1.0),
      0.5 * ty2,
  };

  double val = 0.0, gx = 0.0, gy = 0.0;
  for (int a = 0; a < 4; ++a) {
    const int64_t row_base = (iy + (a - 1)) * nx;
    double row_val = 0.0, row_dx = 0.0;
    for (int b = 0; b < 4; ++b) {
      const double g_ab = static_cast<double>(grid[row_base + (ix + (b - 1))]);
      row_val += bx[b] * g_ab;
      row_dx += dbx[b] * g_ab;
    }
    val += by[a] * row_val;
    gx += by[a] * row_dx;
    gy += dby[a] * row_val;
  }
  out_val = val;
  out_gx = gx * inv_h;
  out_gy = gy * inv_h;
}

class MacroExclusionObjectiveFunction : public torch::autograd::Function<MacroExclusionObjectiveFunction> {
 public:
  static torch::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const torch::Tensor& pos,
      const torch::Tensor& grid,
      const torch::Tensor& active_idx,
      const torch::Tensor& weights,
      const torch::Tensor& half_w,
      const torch::Tensor& half_h,
      int64_t num_nodes,
      double g_xl,
      double g_yl,
      double h_g) {
    const int64_t count = active_idx.numel();
    ctx->saved_data["has_active"] = (count > 0);
    ctx->saved_data["num_nodes"] = num_nodes;
    ctx->saved_data["num_total"] = pos.numel();
    if (count <= 0) {
      return torch::zeros({}, pos.options());
    }
#if ECC_PLACEOPT_HAS_CUDA
    if (pos.is_cuda()) {
      auto [obj, fgx, fgy] = macro_bspline_obj_forward_cuda_launch(
          pos, grid, active_idx, weights, half_w, half_h, num_nodes, g_xl, g_yl, h_g);
      ctx->save_for_backward({active_idx, fgx, fgy});
      return obj;
    }
#endif
    const auto pos_c = pos.detach().contiguous();
    const auto grid_c = grid.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    const auto idx_c = active_idx.detach().to(torch::kCPU, torch::kLong).contiguous();
    const auto w_c = weights.detach().to(torch::kCPU, pos.scalar_type()).contiguous();
    const auto hw_c = half_w.detach().to(torch::kCPU, pos.scalar_type()).contiguous();
    const auto hh_c = half_h.detach().to(torch::kCPU, pos.scalar_type()).contiguous();

    auto fgx = torch::empty({count}, pos_c.options());
    auto fgy = torch::empty({count}, pos_c.options());
    double sum_wval = 0.0;
    const int64_t ny = grid_c.size(0);
    const int64_t nx = grid_c.size(1);
    const double inv_h = 1.0 / h_g;
    const float* g_ptr = grid_c.data_ptr<float>();
    const int64_t* idx_ptr = idx_c.data_ptr<int64_t>();

    AT_DISPATCH_FLOATING_TYPES(pos_c.scalar_type(), "macro_bspline_obj_cpu", [&] {
      const scalar_t* p_ptr = pos_c.data_ptr<scalar_t>();
      const scalar_t* w_ptr = w_c.data_ptr<scalar_t>();
      const scalar_t* hw_ptr = hw_c.data_ptr<scalar_t>();
      const scalar_t* hh_ptr = hh_c.data_ptr<scalar_t>();
      scalar_t* fgx_ptr = fgx.data_ptr<scalar_t>();
      scalar_t* fgy_ptr = fgy.data_ptr<scalar_t>();
      for (int64_t k = 0; k < count; ++k) {
        const int64_t nid = idx_ptr[k];
        const double cx = static_cast<double>(p_ptr[nid]) + static_cast<double>(hw_ptr[k]);
        const double cy = static_cast<double>(p_ptr[num_nodes + nid]) + static_cast<double>(hh_ptr[k]);
        double val = 0.0, gx = 0.0, gy = 0.0;
        eval_bspline_point_cpu(g_ptr, ny, nx, cx, cy, g_xl, g_yl, inv_h, val, gx, gy);
        const double w = static_cast<double>(w_ptr[k]);
        sum_wval += w * val;
        fgx_ptr[k] = static_cast<scalar_t>(w * gx);
        fgy_ptr[k] = static_cast<scalar_t>(w * gy);
      }
    });
    ctx->save_for_backward({idx_c, fgx, fgy});
    return torch::scalar_tensor(sum_wval, pos.options());
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const bool has_active = ctx->saved_data["has_active"].toBool();
    const int64_t num_total = ctx->saved_data["num_total"].toInt();
    const int64_t num_nodes = ctx->saved_data["num_nodes"].toInt();
    const auto& grad_out = grad_outputs[0];
    if (!has_active) {
      return {torch::zeros({num_total}, grad_out.options()),
              torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(),
              torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(),
              torch::Tensor()};
    }
    const auto saved = ctx->get_saved_variables();
    const auto& active_idx = saved[0];
    const auto& fgx = saved[1];
    const auto& fgy = saved[2];
#if ECC_PLACEOPT_HAS_CUDA
    if (fgx.is_cuda()) {
      auto grad_pos = macro_bspline_obj_backward_cuda_launch(
          active_idx, fgx, fgy, grad_out, num_nodes, num_total);
      return {grad_pos,
              torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(),
              torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(),
              torch::Tensor()};
    }
#endif
    auto grad_pos = torch::zeros({num_total}, fgx.options());
    const double s = grad_out.reshape({}).item<double>();
    const int64_t count = active_idx.numel();
    const int64_t* idx_ptr = active_idx.data_ptr<int64_t>();
    AT_DISPATCH_FLOATING_TYPES(fgx.scalar_type(), "macro_bspline_backward_cpu", [&] {
      const scalar_t* fgx_ptr = fgx.data_ptr<scalar_t>();
      const scalar_t* fgy_ptr = fgy.data_ptr<scalar_t>();
      scalar_t* gp_ptr = grad_pos.data_ptr<scalar_t>();
      const scalar_t sc = static_cast<scalar_t>(s);
      for (int64_t k = 0; k < count; ++k) {
        const int64_t nid = idx_ptr[k];
        gp_ptr[nid] = sc * fgx_ptr[k];
        gp_ptr[num_nodes + nid] = sc * fgy_ptr[k];
      }
    });
    return {grad_pos,
            torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(),
            torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(),
            torch::Tensor()};
  }
};

}  // namespace

std::vector<double> exact_signed_distance_2d(
    const std::vector<uint8_t>& mask,
    int64_t ny,
    int64_t nx,
    double h_g) {
  const size_t total = static_cast<size_t>(ny * nx);
  std::vector<uint8_t> inv_mask(total, 0);
  for (size_t i = 0; i < total; ++i) inv_mask[i] = mask[i] ? 0 : 1;
  const auto d_in = exact_edt_2d_pixels(mask, ny, nx);
  const auto d_out = exact_edt_2d_pixels(inv_mask, ny, nx);
  std::vector<double> s(total, 0.0);
  for (size_t i = 0; i < total; ++i) {
    s[i] = mask[i] ? (d_in[i] * h_g - 0.5 * h_g) : -(d_out[i] * h_g - 0.5 * h_g);
  }
  return s;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> eval_cubic_bspline_2d(
    const torch::Tensor& grid,
    const torch::Tensor& cx,
    const torch::Tensor& cy,
    double g_xl,
    double g_yl,
    double h_g) {
  const int64_t count = cx.numel();
  if (count <= 0) {
    return {torch::empty_like(cx), torch::empty_like(cx), torch::empty_like(cx)};
  }
#if ECC_PLACEOPT_HAS_CUDA
  if (cx.is_cuda()) {
    return eval_cubic_bspline_2d_cuda_launch(grid, cx, cy, g_xl, g_yl, h_g);
  }
#endif
  const auto grid_c = grid.detach().to(torch::kCPU, torch::kFloat32).contiguous();
  const auto cx_c = cx.detach().to(torch::kCPU).contiguous();
  const auto cy_c = cy.detach().to(torch::kCPU, cx_c.scalar_type()).contiguous();
  auto out_val = torch::empty_like(cx_c);
  auto out_gx = torch::empty_like(cx_c);
  auto out_gy = torch::empty_like(cx_c);
  const int64_t ny = grid_c.size(0);
  const int64_t nx = grid_c.size(1);
  const double inv_h = 1.0 / h_g;
  const float* g_ptr = grid_c.data_ptr<float>();
  AT_DISPATCH_FLOATING_TYPES(cx_c.scalar_type(), "eval_cubic_bspline_2d_cpu", [&] {
    const scalar_t* x_ptr = cx_c.data_ptr<scalar_t>();
    const scalar_t* y_ptr = cy_c.data_ptr<scalar_t>();
    scalar_t* v_ptr = out_val.data_ptr<scalar_t>();
    scalar_t* gx_ptr = out_gx.data_ptr<scalar_t>();
    scalar_t* gy_ptr = out_gy.data_ptr<scalar_t>();
    for (int64_t i = 0; i < count; ++i) {
      double val = 0.0, gx = 0.0, gy = 0.0;
      eval_bspline_point_cpu(g_ptr, ny, nx, static_cast<double>(x_ptr[i]), static_cast<double>(y_ptr[i]),
                             g_xl, g_yl, inv_h, val, gx, gy);
      v_ptr[i] = static_cast<scalar_t>(val);
      gx_ptr[i] = static_cast<scalar_t>(gx);
      gy_ptr[i] = static_cast<scalar_t>(gy);
    }
  });
  return {out_val, out_gx, out_gy};
}

std::pair<std::vector<RowGapBox>, MacroObstacleStats> extract_macro_and_gap_boxes(
    const MacroPlaceDB& placedb,
    const torch::Tensor& pos,
    double min_macro_rows,
    bool include_row_gaps) {
  std::vector<RowGapBox> boxes;
  MacroObstacleStats stats;

  const int64_t n = placedb.num_nodes();
  const int64_t m = placedb.num_movable_nodes();
  const int64_t num_terminals = placedb.num_terminals;
  const double row_height = placedb.row_height;
  const double site_width = placedb.site_width;

  const auto pos_cpu = pos.detach().reshape({-1}).to(torch::kCPU, torch::kFloat64).contiguous();
  const double* flat = pos_cpu.data_ptr<double>();
  const auto& sx = placedb.node_size_x;
  const auto& sy = placedb.node_size_y;

  if (num_terminals > 0 && row_height > 0.0) {
    const int64_t f_start = m;
    const int64_t f_end = std::min<int64_t>({m + num_terminals, n,
                                             static_cast<int64_t>(sx.size()),
                                             static_cast<int64_t>(sy.size())});
    const double threshold = min_macro_rows * row_height;
    const bool has_names = static_cast<int64_t>(placedb.node_names.size()) >= f_end;
    if (has_names) {
      std::unordered_map<std::string, double> span_min;
      std::unordered_map<std::string, double> span_max;
      std::vector<std::string> base_names;
      base_names.reserve(static_cast<size_t>(std::max<int64_t>(0, f_end - f_start)));
      for (int64_t idx = f_start; idx < f_end; ++idx) {
        const std::string& name = placedb.node_names[static_cast<size_t>(idx)];
        const auto split_pos = name.find(".DREAMPlace.Shape");
        std::string base = (split_pos == std::string::npos) ? name : name.substr(0, split_pos);
        const double fw = static_cast<double>(sx[static_cast<size_t>(idx)]);
        const double fh = static_cast<double>(sy[static_cast<size_t>(idx)]);
        if (fw > 1.0e-6 && fh > 1.0e-6) {
          const double yl_i = flat[n + idx];
          const double yh_i = yl_i + fh;
          auto it_min = span_min.find(base);
          if (it_min == span_min.end() || yl_i < it_min->second) span_min[base] = yl_i;
          auto it_max = span_max.find(base);
          if (it_max == span_max.end() || yh_i > it_max->second) span_max[base] = yh_i;
        }
        base_names.push_back(std::move(base));
      }
      std::unordered_set<std::string> tall_bases;
      for (const auto& [base, min_y] : span_min) {
        if ((span_max[base] - min_y) > threshold) tall_bases.insert(base);
      }
      stats.macro_base_instances = static_cast<int64_t>(tall_bases.size());
      for (int64_t idx = f_start; idx < f_end; ++idx) {
        const double fw = static_cast<double>(sx[static_cast<size_t>(idx)]);
        const double fh = static_cast<double>(sy[static_cast<size_t>(idx)]);
        if (fw <= 1.0e-6 || fh <= 1.0e-6) continue;
        if (tall_bases.count(base_names[static_cast<size_t>(idx - f_start)])) {
          boxes.push_back({flat[idx], flat[n + idx], flat[idx] + fw, flat[n + idx] + fh});
        }
      }
    } else {
      for (int64_t idx = f_start; idx < f_end; ++idx) {
        const double fw = static_cast<double>(sx[static_cast<size_t>(idx)]);
        const double fh = static_cast<double>(sy[static_cast<size_t>(idx)]);
        if (fw > 1.0e-6 && fh > threshold) {
          boxes.push_back({flat[idx], flat[n + idx], flat[idx] + fw, flat[n + idx] + fh});
          ++stats.macro_base_instances;
        }
      }
    }
  }
  stats.macro_shape_boxes = static_cast<int64_t>(boxes.size());

  if (include_row_gaps && !placedb.rows.empty()) {
    auto gaps = row_gap_boxes(placedb.rows, placedb.xl, placedb.yl, placedb.xh, placedb.yh,
                              site_width, row_height);
    stats.row_gap_boxes = static_cast<int64_t>(gaps.size());
    boxes.insert(boxes.end(), gaps.begin(), gaps.end());
  }
  stats.total_obstacle_boxes = static_cast<int64_t>(boxes.size());
  return {boxes, stats};
}

MacroExclusionField::MacroExclusionField(const MacroPlaceDB& placedb,
                                         const PlaceDataCollection& data,
                                         const torch::Tensor& pos,
                                         const MacroExclusionConfig& cfg)
    : cfg_(cfg),
      num_nodes_(placedb.num_nodes()),
      num_movable_(placedb.num_movable_nodes()),
      row_height_(std::max(placedb.row_height, 1.0e-6)) {
  auto [boxes, st] = extract_macro_and_gap_boxes(placedb, pos, cfg_.min_macro_rows, true);
  stats_ = st;
  const auto sx = data.geom.node_size_x.narrow(0, 0, num_movable_);
  const auto sy = data.geom.node_size_y.narrow(0, 0, num_movable_);
  init_from_boxes(boxes, placedb.xl, placedb.yl, placedb.xh, placedb.yh, row_height_, sx, sy, pos.device());
}

MacroExclusionField::MacroExclusionField(const std::vector<RowGapBox>& boxes,
                                         double xl,
                                         double yl,
                                         double xh,
                                         double yh,
                                         double row_height,
                                         int64_t num_nodes,
                                         int64_t num_movable,
                                         const torch::Tensor& movable_size_x,
                                         const torch::Tensor& movable_size_y,
                                         const torch::Device& device,
                                         const MacroExclusionConfig& cfg)
    : cfg_(cfg),
      num_nodes_(num_nodes),
      num_movable_(num_movable),
      row_height_(std::max(row_height, 1.0e-6)) {
  stats_.macro_shape_boxes = static_cast<int64_t>(boxes.size());
  stats_.total_obstacle_boxes = static_cast<int64_t>(boxes.size());
  init_from_boxes(boxes, xl, yl, xh, yh, row_height_, movable_size_x, movable_size_y, device);
}

void MacroExclusionField::init_from_boxes(const std::vector<RowGapBox>& boxes,
                                          double xl,
                                          double yl,
                                          double xh,
                                          double yh,
                                          double row_height,
                                          const torch::Tensor& movable_size_x,
                                          const torch::Tensor& movable_size_y,
                                          const torch::Device& device) {
  torch::NoGradGuard no_grad;
  const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  const auto sx = movable_size_x.detach().to(device, torch::kFloat32);
  const auto sy = movable_size_y.detach().to(device, torch::kFloat32);
  movable_half_w_ = 0.5f * sx;
  movable_half_h_ = 0.5f * sy;
  movable_base_pull_ = torch::zeros({num_movable_}, f32_opts);
  movable_time_pull_slope_ = torch::zeros({num_movable_}, f32_opts);
  movable_risk_gate_ = torch::zeros({num_movable_}, f32_opts);

  if (boxes.empty()) {
    has_obstacles_ = false;
    return;
  }

  const double span_x = std::max(xh - xl, row_height);
  const double span_y = std::max(yh - yl, row_height);
  const double max_dim = static_cast<double>(std::max<int64_t>(cfg_.max_grid_dim - 16, 32));
  const double h_g = std::max({cfg_.grid_pitch_rows * row_height, span_x / max_dim, span_y / max_dim});
  const int64_t pad = std::max<int64_t>(
      6, static_cast<int64_t>(std::ceil((1.75 * cfg_.collar_rows * row_height) / h_g)) + 4);
  const double g_xl = xl - static_cast<double>(pad) * h_g;
  const double g_yl = yl - static_cast<double>(pad) * h_g;
  const int64_t nx = static_cast<int64_t>(std::ceil(span_x / h_g)) + 2 * pad;
  const int64_t ny = static_cast<int64_t>(std::ceil(span_y / h_g)) + 2 * pad;

  const auto mask = rasterize_boxes(boxes, g_xl, g_yl, h_g, nx, ny);
  bool any_mask = false;
  for (uint8_t v : mask) {
    if (v) {
      any_mask = true;
      break;
    }
  }
  if (!any_mask) {
    has_obstacles_ = false;
    return;
  }

  const auto s = exact_signed_distance_2d(mask, ny, nx, h_g);
  const double delta = std::max(cfg_.collar_rows * row_height, 0.5 * h_g);
  const double theta = std::clamp(cfg_.distance_blend, 0.0, 1.0);

  // K5a tent_rim constants
  const double ext_shift = 1.60 * delta;
  const double ramp_width = 1.25 * delta;
  const double cut_outer = 1.75 * delta;
  const double cut_span = 0.50 * delta;
  const double pedestal = 0.25 * h_g;
  const double r_ridge = std::max(cfg_.ridge_smooth_rows * row_height, 0.5 * h_g);
  const double r_sq = r_ridge * r_ridge;

  const size_t total = static_cast<size_t>(ny * nx);
  std::vector<uint8_t> mask_collar(total, 0);
  std::vector<float> pen_vec(total, 0.0f);
  for (size_t i = 0; i < total; ++i) {
    mask_collar[i] = (s[i] > -ext_shift) ? 1 : 0;
    pen_vec[i] = static_cast<float>(std::max(s[i] + 0.5 * row_height, 0.0));
  }

  const auto v = solve_dirichlet_torsion_multilevel(mask_collar, ny, nx, h_g, device);
  std::vector<double> psi_raw(total, 0.0);
  const double inv_2h = 1.0 / (2.0 * h_g);
  #pragma omp parallel for schedule(static)
  for (int64_t y = 0; y < ny; ++y) {
    for (int64_t x = 0; x < nx; ++x) {
      const size_t idx = static_cast<size_t>(y * nx + x);
      double vx = 0.0, vy = 0.0;
      if (x > 0 && x + 1 < nx) vx = (v[idx + 1] - v[idx - 1]) * inv_2h;
      if (y > 0 && y + 1 < ny) vy = (v[idx + static_cast<size_t>(nx)] - v[idx - static_cast<size_t>(nx)]) * inv_2h;
      double u_tent = 0.0;
      if (mask_collar[idx]) {
        const double grad_sq = vx * vx + vy * vy;
        const double denom = std::sqrt(std::max(2.0 * v[idx] + grad_sq + r_sq, 1.0e-12))
                           + std::sqrt(std::max(grad_sq + r_sq, 1.0e-12));
        u_tent = std::max((2.0 * v[idx]) / denom - pedestal, 0.0);
      }
      const double s_col = std::max(s[idx] + ext_shift, 0.0);
      const double u_raw = (1.0 - theta) * u_tent + theta * s_col;
      if (u_raw <= 0.0) {
        psi_raw[idx] = 0.0;
      } else if (u_raw < ramp_width) {
        psi_raw[idx] = (u_raw * u_raw) / (2.0 * ramp_width);
      } else {
        psi_raw[idx] = u_raw - 0.5 * ramp_width;
      }
    }
  }

  auto psi_smooth = gaussian_smooth_2d_nearest(psi_raw, ny, nx, cfg_.smooth_sigma_cells);
  double psi_max = 0.0;
  std::vector<float> psi_f32(total, 0.0f);
  for (size_t i = 0; i < total; ++i) {
    if (s[i] <= -cut_outer) {
      psi_smooth[i] = 0.0;
    } else {
      const double u_cut = std::clamp((s[i] + cut_outer) / std::max(cut_span, 1.0e-6), 0.0, 1.0);
      const double cutoff = u_cut * u_cut * (3.0 - 2.0 * u_cut);
      psi_smooth[i] = std::max(psi_smooth[i] * cutoff, 0.0);
    }
    if (psi_smooth[i] > psi_max) psi_max = psi_smooth[i];
    psi_f32[i] = static_cast<float>(psi_smooth[i]);
  }
  const auto support_vec = build_bspline_support_mask_5x5(psi_smooth, ny, nx);

  has_obstacles_ = true;
  nx_ = nx;
  ny_ = ny;
  g_xl_ = g_xl;
  g_yl_ = g_yl;
  h_g_ = h_g;
  delta_ = delta;
  psi_max_ = psi_max;
  grid_ = torch::tensor(psi_f32, torch::kFloat32).reshape({ny, nx}).to(device).contiguous();
  pen_grid_ = torch::tensor(pen_vec, torch::kFloat32).reshape({ny, nx}).to(device).contiguous();
  support_mask_flat_ = torch::tensor(support_vec, torch::kUInt8).to(device, torch::kBool).contiguous();
  std::clog << "MacroExclusionField[K5a/tent_rim]: macros=" << stats_.macro_base_instances
            << " boxes=" << stats_.total_obstacle_boxes
            << " (gaps=" << stats_.row_gap_boxes << ")"
            << " grid=" << nx_ << "x" << ny_
            << " h_g=" << h_g_ << " psi_max=" << psi_max_ << '\n';
}

void MacroExclusionField::reset_history(double decay) {
  torch::NoGradGuard no_grad;
  const double keep = std::clamp(decay, 0.0, 1.0);
  if (movable_risk_gate_.defined()) {
    if (keep <= 0.0) movable_risk_gate_.zero_();
    else movable_risk_gate_.mul_(keep);
  }
  has_cache_key_ = false;
  last_refresh_iter_ = -1;
}

double MacroExclusionField::compute_beta(double overflow, int64_t cur_iter, int64_t first_star_iter) const {
  if (!has_obstacles_ || cfg_.beta_max <= 0.0 || !std::isfinite(overflow)) return 0.0;
  if (overflow >= cfg_.ov_start) return 0.0;
  const double g_ov = (cfg_.ov_start <= cfg_.ov_full)
      ? 1.0
      : smoothstep01((cfg_.ov_start - overflow) / (cfg_.ov_start - cfg_.ov_full));
  double g_iter = 1.0;
  if (cfg_.warmup_iters > 0 && first_star_iter >= 0) {
    const int64_t t_start = first_star_iter + cfg_.warmup_iters;
    if (cur_iter <= t_start) return 0.0;
    if (cfg_.ramp_iters > 0) {
      g_iter = smoothstep01(static_cast<double>(cur_iter - t_start) / static_cast<double>(cfg_.ramp_iters));
    }
  }
  return cfg_.beta_max * g_ov * g_iter;
}

torch::Tensor MacroExclusionField::query_stencil_candidates(const torch::Tensor& pos) const {
  torch::NoGradGuard no_grad;
  const auto long_opts = torch::TensorOptions().dtype(torch::kLong).device(pos.device());
  if (!has_obstacles_ || num_movable_ <= 0) return torch::empty({0}, long_opts);
  const double inv_h = 1.0 / h_g_;
  const auto cx = pos.narrow(0, 0, num_movable_).detach().to(torch::kFloat32) + movable_half_w_;
  const auto cy = pos.narrow(0, num_nodes_, num_movable_).detach().to(torch::kFloat32) + movable_half_h_;
  const double u_max = static_cast<double>(nx_ - 2) - 1.0e-5;
  const double v_max = static_cast<double>(ny_ - 2) - 1.0e-5;
  const auto ix = torch::floor(((cx - g_xl_) * inv_h - 0.5).clamp(1.0, u_max)).to(torch::kLong);
  const auto iy = torch::floor(((cy - g_yl_) * inv_h - 0.5).clamp(1.0, v_max)).to(torch::kLong);
  const auto hit = support_mask_flat_.index_select(0, iy * nx_ + ix);
  return torch::nonzero(hit).reshape({-1});
}

torch::Tensor MacroExclusionField::sample_penetration_depth(const torch::Tensor& cx,
                                                            const torch::Tensor& cy) const {
  torch::NoGradGuard no_grad;
  if (!has_obstacles_ || !pen_grid_.defined() || cx.numel() == 0) return torch::zeros_like(cx);
  const double inv_h = 1.0 / h_g_;
  const auto u = ((cx - g_xl_) * inv_h - 0.5).clamp(0.0, static_cast<double>(nx_ - 1) - 1.0e-5);
  const auto v = ((cy - g_yl_) * inv_h - 0.5).clamp(0.0, static_cast<double>(ny_ - 1) - 1.0e-5);
  const auto ix0 = torch::floor(u).to(torch::kLong).clamp(0, std::max<int64_t>(nx_ - 2, 0));
  const auto iy0 = torch::floor(v).to(torch::kLong).clamp(0, std::max<int64_t>(ny_ - 2, 0));
  const auto tx = (u - ix0.to(torch::kFloat32)).clamp(0.0, 1.0);
  const auto ty = (v - iy0.to(torch::kFloat32)).clamp(0.0, 1.0);
  const auto ix1 = (ix0 + 1).clamp_max(nx_ - 1);
  const auto iy1 = (iy0 + 1).clamp_max(ny_ - 1);
  const auto flat_pen = pen_grid_.reshape({-1});
  const auto p00 = flat_pen.index_select(0, iy0 * nx_ + ix0);
  const auto p01 = flat_pen.index_select(0, iy0 * nx_ + ix1);
  const auto p10 = flat_pen.index_select(0, iy1 * nx_ + ix0);
  const auto p11 = flat_pen.index_select(0, iy1 * nx_ + ix1);
  const auto p0 = p00 + tx * (p01 - p00);
  const auto p1 = p10 + tx * (p11 - p10);
  return (p0 + ty * (p1 - p0)).clamp_min(0.0);
}

torch::Tensor MacroExclusionField::effective_base_pull_for_candidates(const torch::Tensor& cand_idx,
                                                                      double sync_mult) const {
  const auto base_w = movable_base_pull_.index_select(0, cand_idx);
  if (!std::isfinite(sync_mult) || sync_mult == 1.0) return base_w;
  return (base_w + static_cast<float>(sync_mult - 1.0) * movable_time_pull_slope_.index_select(0, cand_idx))
      .clamp_min(0.0);
}

void MacroExclusionField::refresh_criticality_pulls(
    const flows::StarTdp& star,
    const TimingPropagation* timing,
    const torch::Tensor& pos,
    const torch::Tensor& pin_pos,
    const torch::Tensor& p_wl_in,
    const PositionOp& wirelength_op,
    const PositionOp& pin_pos_op,
    double gamma,
    int64_t cur_iter) {
  torch::NoGradGuard no_grad;
  if (!has_obstacles_) return;
  if (star.generation() <= 0 || star.effective_lambda() <= 0.0) {
    movable_base_pull_.zero_();
    movable_time_pull_slope_.zero_();
    return;
  }

  const double sync_mult = std::max(star.sync_multiplier(), 1.0);
  const double base_coeff = star.effective_lambda() / sync_mult;
  const int64_t star_gen = star.generation();
  const int64_t timing_gen = timing ? timing->timing_forward_count : 0;
  const double margin_eff = std::max(star.last_endpoint_margin_eff(), 0.0);

  if (has_cache_key_ && cached_star_gen_ == star_gen && cached_timing_gen_ == timing_gen
      && std::abs(cached_coeff_ - base_coeff) <= 1.0e-12
      && std::abs(cached_margin_ - margin_eff) <= 1.0e-6) {
    return;
  }

  const int64_t m = num_movable_;
  const auto device = pos.device();
  const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
  const auto& pairs = star.pairs();
  const auto pinmap = star.pin_to_node().to(device, torch::kLong).reshape({-1});
  const double pos_per_um = std::max(pairs.units_per_um, 1.0e-6);

  auto f_time = torch::zeros({m}, f32_opts);
  double alpha_load_ps_per_um = 0.0;
  auto alpha_cell = torch::zeros({m}, f32_opts);

  const auto& dw = star.delay_weight();
  const auto& tpl = star.total_pair_load_proxy();
  const auto& gcaps = star.generic_caps();
  if (base_coeff > 0.0 && pairs.pair_count() > 0 && dw.defined() && dw.numel() == pairs.pair_count()) {
    const auto weight = dw.detach().to(device, torch::kFloat32);
    const auto load_pos = (tpl.defined() && tpl.numel() == weight.numel())
        ? tpl.detach().to(device, torch::kFloat32).clamp_min(0.0)
        : torch::zeros_like(weight);
    const auto sink_cap = gcaps.index_select(0, pairs.sinks).detach().to(device, torch::kFloat32);
    const auto length_um = pairs.length(pin_pos, StarDistance::L1, 1.0).detach().to(device, torch::kFloat32);
    const auto wire_slope = (pairs.r_unit * (sink_cap + pairs.c_unit * length_um)).clamp_min(0.0);
    const auto pair_slope = (base_coeff * (weight.abs() * wire_slope + load_pos) / pos_per_um).clamp_min(0.0);

    const auto drv = pinmap.index_select(0, pairs.drivers.to(device, torch::kLong));
    const auto snk = pinmap.index_select(0, pairs.sinks.to(device, torch::kLong));
    const auto distinct = drv != snk;
    const auto drv_mov = distinct & (drv >= 0) & (drv < m);
    const auto snk_mov = distinct & (snk >= 0) & (snk < m);
    if (drv_mov.any().item<bool>()) f_time.scatter_add_(0, drv.index({drv_mov}), pair_slope.index({drv_mov}));
    if (snk_mov.any().item<bool>()) f_time.scatter_add_(0, snk.index({snk_mov}), pair_slope.index({snk_mov}));

    torch::Tensor pair_net_w;
    if (pairs.num_groups() > 0 && pairs.pair_net.defined() && pairs.pair_net.numel() == weight.numel()) {
      const auto net_ids = pairs.pair_net.to(device, torch::kLong);
      auto net_abs_w = torch::zeros({pairs.num_groups()}, f32_opts);
      net_abs_w.scatter_add_(0, net_ids, weight.abs());
      pair_net_w = net_abs_w.index_select(0, net_ids);
    } else {
      pair_net_w = weight.abs();
    }
    const auto act_w = pair_net_w > 1.0e-9;
    const double denom_w = act_w.any().item<bool>()
        ? pair_net_w.index({act_w}).to(torch::kFloat64).sum().item<double>()
        : 0.0;
    if (denom_w > 1.0e-12) {
      alpha_load_ps_per_um = std::max(load_pos.index({act_w}).to(torch::kFloat64).sum().item<double>() / denom_w, 0.0);
    } else if (wire_slope.numel() > 0) {
      alpha_load_ps_per_um = std::max(wire_slope.mean().item<double>(), 0.0);
    }

    auto buf = torch::zeros({m}, f32_opts);
    if (snk_mov.any().item<bool>()) {
      buf.scatter_reduce_(0, snk.index({snk_mov}), wire_slope.index({snk_mov}) + static_cast<float>(alpha_load_ps_per_um),
                          "amax", true);
      alpha_cell.add_(buf);
    }
    if (drv_mov.any().item<bool>()) {
      buf.zero_();
      buf.scatter_reduce_(0, drv.index({drv_mov}), wire_slope.index({drv_mov}), "amax", true);
      alpha_cell.add_(buf);
      buf.zero_();
      const auto d_idx = drv.index({drv_mov});
      buf.scatter_add_(0, d_idx, torch::ones({d_idx.numel()}, f32_opts));
      alpha_cell.add_(buf.sqrt(), alpha_load_ps_per_um);
    }
    alpha_cell.clamp_min_(std::max(alpha_load_ps_per_um, 1.0e-9));

    // Add LCB->FF leaf clock slopes
    const auto* clk = star.clock();
    const auto& cdw = star.clock_delay_weight();
    if (clk != nullptr && cdw.defined() && cdw.numel() == clk->pairs().pair_count() && clk->pairs().pair_count() > 0) {
      const auto compact_p2n = clk->compact_pin_to_node().to(device, torch::kLong);
      const auto compact_pos = clk->gather_compact_pin_pos(pin_pos);
      const auto c_weight = cdw.detach().to(device, torch::kFloat32);
      const auto* c_st = star.clock_steiner();
      torch::Tensor c_weight_rem = c_weight;
      if (c_st != nullptr && star.config().lcb_ff_clock_steiner_enabled
          && star.config().surrogate_mode == StarSurrogateMode::CoalescedSteinerElmore
          && c_st->num_edges() > 0) {
        auto [c_g_raw, _elen] = c_st->edge_delay_slopes(compact_pos, c_weight);
        const auto c_g_edge = (base_coeff * c_g_raw.to(device, torch::kFloat32)).clamp_min(0.0);
        auto scatter_axis = [&](const torch::Tensor& act, const torch::Tensor& pu, const torch::Tensor& pv) {
          const auto nu = compact_p2n.index_select(0, pu.to(device, torch::kLong));
          const auto nv = compact_p2n.index_select(0, pv.to(device, torch::kLong));
          const auto diff = act.to(device, torch::kBool) & (nu != nv) & (c_g_edge > 0.0);
          for (const auto& ep : {nu, nv}) {
            const auto mask = diff & (ep >= 0) & (ep < m);
            if (mask.any().item<bool>()) {
              f_time.scatter_add_(0, ep.index({mask}), 0.5f * c_g_edge.index({mask}));
            }
          }
        };
        scatter_axis(c_st->active_x, c_st->px_u, c_st->px_v);
        scatter_axis(c_st->active_y, c_st->py_u, c_st->py_v);
        c_weight_rem = torch::where(c_st->uncovered_pair_mask.to(device, torch::kBool),
                                    c_weight, torch::zeros_like(c_weight));
      }
      if ((c_weight_rem.abs() > 0.0).any().item<bool>()) {
        const auto& cp = clk->pairs();
        const auto c_drv = compact_p2n.index_select(0, cp.drivers.to(device, torch::kLong));
        const auto c_snk = compact_p2n.index_select(0, cp.sinks.to(device, torch::kLong));
        const auto c_len = cp.length(compact_pos, StarDistance::L1, 1.0).detach().to(device, torch::kFloat32);
        const auto c_scap = star.clock_generic_caps().index_select(0, cp.sinks).detach().to(device, torch::kFloat32);
        const auto c_slope = (base_coeff * c_weight_rem.abs() * cp.r_unit * (c_scap + cp.c_unit * c_len)
                              / std::max(cp.units_per_um, 1.0e-6)).clamp_min(0.0);
        const auto c_dist = c_drv != c_snk;
        for (const auto& ep : {c_drv, c_snk}) {
          const auto mask = c_dist & (ep >= 0) & (ep < m);
          if (mask.any().item<bool>()) f_time.scatter_add_(0, ep.index({mask}), c_slope.index({mask}));
        }
      }
    }
  } else {
    alpha_cell.fill_(std::max(pairs.r_unit * 0.01, 0.1));
  }

  const auto p_wl = p_wl_in.narrow(0, 0, m).detach().to(device, torch::kFloat32);
  const auto chi = f_time / (f_time + p_wl.clamp_min(1.0) + 1.0e-12);

  const auto cand_idx = query_stencil_candidates(pos);
  torch::Tensor psi_cand, nx_cand, ny_cand, grad_norm_cand, d_in_cand;
  if (cand_idx.numel() > 0) {
    const auto cx = pos.index_select(0, cand_idx).detach().to(torch::kFloat32) + movable_half_w_.index_select(0, cand_idx);
    const auto cy = pos.index_select(0, cand_idx + num_nodes_).detach().to(torch::kFloat32)
                  + movable_half_h_.index_select(0, cand_idx);
    torch::Tensor gx_psi, gy_psi;
    std::tie(psi_cand, gx_psi, gy_psi) = eval_cubic_bspline_2d(grid_, cx, cy, g_xl_, g_yl_, h_g_);
    d_in_cand = sample_penetration_depth(cx, cy);
    grad_norm_cand = torch::sqrt(gx_psi * gx_psi + gy_psi * gy_psi);
    const auto denom_n = grad_norm_cand.clamp_min(1.0e-8);
    nx_cand = -gx_psi / denom_n;
    ny_cand = -gy_psi / denom_n;
  }

  auto depth_um = torch::zeros({m}, f32_opts);
  if (cand_idx.numel() > 0 && psi_cand.defined()) {
    depth_um.index_put_({cand_idx}, psi_cand.clamp_min(0.0) / static_cast<float>(pos_per_um));
  }

  double elapsed_scale = 1.0;
  if (cfg_.step_invariant_decay && cur_iter >= 0 && last_refresh_iter_ >= 0) {
    elapsed_scale = (cur_iter > last_refresh_iter_)
        ? static_cast<double>(cur_iter - last_refresh_iter_) / std::max(cfg_.reference_interval, 1.0)
        : 0.0;
  }
  if (cur_iter >= 0) last_refresh_iter_ = cur_iter;

  // Separate WL and base-lambda timing gradients at current pos
  auto gx_wl = torch::zeros({m}, f32_opts);
  auto gy_wl = torch::zeros({m}, f32_opts);
  auto gx_time = torch::zeros({m}, f32_opts);
  auto gy_time = torch::zeros({m}, f32_opts);
  {
    torch::AutoGradMode grad_guard(true);
    if (wirelength_op) {
      auto probe = pos.detach().clone().requires_grad_(true);
      auto wl_e = wirelength_op(probe);
      if (wl_e.defined() && wl_e.requires_grad()) {
        auto gw = torch::autograd::grad({wl_e}, {probe}, {}, false, false, true)[0];
        if (gw.defined()) {
          gx_wl = gw.narrow(0, 0, m).detach().to(device, torch::kFloat32).clone();
          gy_wl = gw.narrow(0, num_nodes_, m).detach().to(device, torch::kFloat32).clone();
        }
      }
    }
    if (pin_pos_op && star.active()) {
      auto probe = pos.detach().clone().requires_grad_(true);
      auto tm_e = star.objective(pin_pos_op(probe), gamma);
      if (tm_e.defined() && tm_e.requires_grad()) {
        auto gt = torch::autograd::grad({tm_e}, {probe}, {}, false, false, true)[0];
        if (gt.defined()) {
          const float inv_sync = static_cast<float>(1.0 / sync_mult);
          gx_time = (inv_sync * gt.narrow(0, 0, m)).detach().to(device, torch::kFloat32).clone();
          gy_time = (inv_sync * gt.narrow(0, num_nodes_, m)).detach().to(device, torch::kFloat32).clone();
        }
      }
    }
  }

  // Extract per-movable-cell worst incident pin slack min(RAT - AAT)
  torch::Tensor node_slack;
  if (timing != nullptr && timing->pin_rAAT.defined() && timing->pin_fAAT.defined()
      && timing->pin_rRAT.defined() && timing->pin_fRAT.defined()) {
    const auto r_aat = timing->pin_rAAT.detach().to(device, torch::kFloat32).reshape({-1});
    const auto f_aat = timing->pin_fAAT.detach().to(device, torch::kFloat32).reshape({-1});
    const auto r_rat = timing->pin_rRAT.detach().to(device, torch::kFloat32).reshape({-1});
    const auto f_rat = timing->pin_fRAT.detach().to(device, torch::kFloat32).reshape({-1});
    const int64_t n_pins = std::min({r_aat.numel(), f_aat.numel(), r_rat.numel(), f_rat.numel(), pinmap.numel()});
    if (n_pins > 0) {
      constexpr float kSentinel = 8.0e7f;
      const auto ra = r_aat.narrow(0, 0, n_pins);
      const auto fa = f_aat.narrow(0, 0, n_pins);
      const auto rr = r_rat.narrow(0, 0, n_pins);
      const auto fr = f_rat.narrow(0, 0, n_pins);
      const auto valid_r = torch::isfinite(ra) & torch::isfinite(rr) & (ra.abs() < kSentinel) & (rr.abs() < kSentinel);
      const auto valid_f = torch::isfinite(fa) & torch::isfinite(fr) & (fa.abs() < kSentinel) & (fr.abs() < kSentinel);
      const auto safe_inf = torch::full({n_pins}, 1.0e9f, f32_opts);
      const auto p_slack = torch::minimum(torch::where(valid_r, rr - ra, safe_inf),
                                          torch::where(valid_f, fr - fa, safe_inf));
      const auto p_nodes = pinmap.narrow(0, 0, n_pins);
      const auto mov_mask = (p_nodes >= 0) & (p_nodes < m);
      node_slack = torch::full({m}, 1.0e9f, f32_opts);
      if (mov_mask.any().item<bool>()) {
        node_slack.scatter_reduce_(0, p_nodes.index({mov_mask}), p_slack.index({mov_mask}), "amin", true);
      }
    }
  }

  torch::Tensor s_th;
  torch::Tensor gamma_slack;
  if (node_slack.defined()) {
    const double row_margin_um = cfg_.row_margin * (row_height_ / pos_per_um);
    const auto disp_um = depth_um + static_cast<float>(row_margin_um);
    const auto dtau_evac_ps = alpha_cell * disp_um;
    s_th = (static_cast<float>(cfg_.kappa_slack) * dtau_evac_ps).clamp_min(1.0e-9);
    if (cfg_.margin_sync > 0.0 && margin_eff > 0.0) {
      const auto g_wl_n = torch::sqrt(gx_wl * gx_wl + gy_wl * gy_wl);
      const auto g_tm_n = torch::sqrt(gx_time * gx_time + gy_time * gy_time);
      const auto rho_time = g_tm_n / (g_wl_n + g_tm_n + 1.0e-12);
      s_th = (s_th + static_cast<float>(cfg_.margin_sync * margin_eff) * rho_time).clamp_min(1.0e-9);
    }
    const auto u_ramp = (1.0f - node_slack / s_th).clamp(0.0, 1.0);
    gamma_slack = u_ramp * u_ramp * (3.0f - 2.0f * u_ramp);
  } else {
    gamma_slack = torch::zeros_like(chi);
  }

  const auto gamma_inst = node_slack.defined() ? gamma_slack : chi;
  const double eff_ratchet_decay = cfg_.step_invariant_decay
      ? std::pow(std::clamp(cfg_.ratchet_decay, 0.0, 1.0), elapsed_scale)
      : std::clamp(cfg_.ratchet_decay, 0.0, 1.0);
  const auto gamma_mem = torch::maximum(static_cast<float>(eff_ratchet_decay) * movable_risk_gate_, gamma_inst);
  movable_risk_gate_.copy_(gamma_mem);

  // K5a timing pull shield + Taylor-KKT barrier at base_lambda + sync_mult slope
  torch::Tensor w_shield_time;
  if (cfg_.timing_pull_shield > 0.0) {
    if (node_slack.defined() && s_th.defined()) {
      const auto s_in = s_th + static_cast<float>(2.0 * margin_eff);
      const auto s_band_sh = (0.5f * s_th).clamp_min(static_cast<float>(margin_eff)).clamp_min(1.0e-6);
      const auto u_sh = ((node_slack - s_in) / s_band_sh).clamp(0.0, 1.0);
      w_shield_time = 1.0f - u_sh * u_sh * (3.0f - 2.0f * u_sh);
    } else {
      w_shield_time = torch::ones_like(gamma_mem);
    }
  }

  const auto gate_mult = static_cast<float>(cfg_.bg_wl_scale) * (1.0f - gamma_mem) + gamma_mem;
  const auto shield_lvl = (cfg_.timing_pull_shield > 0.0)
      ? (static_cast<float>(cfg_.timing_pull_shield) * w_shield_time)
      : torch::zeros_like(gate_mult);
  const auto gate_time = torch::maximum(gate_mult, shield_lvl).clamp(0.0, 1.0);

  // Base-lambda timing curvature diagonal [2 * num_nodes]
  auto h_tx = torch::zeros({m}, f32_opts);
  auto h_ty = torch::zeros({m}, f32_opts);
  const double gamma_pos = std::max(gamma, 1.0e-6);
  if (star.active()) {
    const auto curv = star.curvature(pin_pos, gamma_pos, 1.0);
    if (curv.defined() && curv.numel() >= 2 * num_nodes_) {
      const float inv_sync = static_cast<float>(1.0 / sync_mult);
      h_tx = (inv_sync * curv.narrow(0, 0, m)).detach().to(device, torch::kFloat32);
      h_ty = (inv_sync * curv.narrow(0, num_nodes_, m)).detach().to(device, torch::kFloat32);
    }
  }

  const bool has_cand = cand_idx.numel() > 0 && d_in_cand.defined() && nx_cand.defined()
      && ny_cand.defined() && grad_norm_cand.defined();
  torch::Tensor g_wl_c, g_tm_c, h_wl_cand, h_t_cand, f_time_eff, eff_norm, p_wl_c;
  if (has_cand) {
    g_wl_c = gate_mult.index_select(0, cand_idx);
    g_tm_c = gate_time.index_select(0, cand_idx);
    p_wl_c = p_wl.index_select(0, cand_idx);
    h_wl_cand = (static_cast<float>(cfg_.crit_wl_scale) * p_wl_c) / static_cast<float>(gamma_pos);
    h_t_cand = h_tx.index_select(0, cand_idx) * (nx_cand * nx_cand)
             + h_ty.index_select(0, cand_idx) * (ny_cand * ny_cand);
    const auto gxt_c = gx_time.index_select(0, cand_idx);
    const auto gyt_c = gy_time.index_select(0, cand_idx);
    f_time_eff = torch::maximum(f_time.index_select(0, cand_idx), torch::sqrt(gxt_c * gxt_c + gyt_c * gyt_c));
    const auto t_in = (d_in_cand / static_cast<float>(std::max(1.5 * delta_, 1.0e-6))).clamp(0.0, 1.0);
    const auto u_in = t_in * t_in * (3.0f - 2.0f * t_in);
    eff_norm = (1.0f - u_in) + u_in * grad_norm_cand.clamp_min(0.35f);
  }

  auto eval_shielded_taylor_kkt = [&](float t_scale) -> torch::Tensor {
    const auto t_gate = (t_scale == 1.0f) ? gate_time : (t_scale * gate_time);
    const auto gx_e = gate_mult * gx_wl + t_gate * gx_time;
    const auto gy_e = gate_mult * gy_wl + t_gate * gy_time;
    auto out_p = 0.5f * torch::sqrt(gx_e * gx_e + gy_e * gy_e);
    if (has_cand) {
      const auto g_tm_s = (t_scale == 1.0f) ? g_tm_c : (t_scale * g_tm_c);
      const auto f_in_e = gx_e.index_select(0, cand_idx) * nx_cand + gy_e.index_select(0, cand_idx) * ny_cand;
      const auto h_n_e = g_wl_c * h_wl_cand + g_tm_s * h_t_cand;
      const auto f_cap_e = torch::maximum(
          f_in_e.clamp_min(0.0),
          g_wl_c * static_cast<float>(cfg_.crit_wl_scale) * p_wl_c + g_tm_s * f_time_eff);
      auto f_kkt_e = torch::minimum((f_in_e + h_n_e * d_in_cand).clamp_min(0.0), f_cap_e);
      f_kkt_e = torch::where(grad_norm_cand > 1.0e-8f, f_kkt_e, torch::zeros_like(f_kkt_e));
      out_p.index_put_({cand_idx}, f_kkt_e / eff_norm);
    }
    return out_p;
  };

  const auto base_pull = eval_shielded_taylor_kkt(1.0f);
  const auto time_pull_slope = (eval_shielded_taylor_kkt(2.0f) - base_pull).clamp_min(0.0);
  movable_base_pull_.copy_(base_pull);
  movable_time_pull_slope_.copy_(time_pull_slope);

  has_cache_key_ = true;
  cached_star_gen_ = star_gen;
  cached_timing_gen_ = timing_gen;
  cached_coeff_ = base_coeff;
  cached_margin_ = margin_eff;
  ++refresh_count_;
}

torch::Tensor MacroExclusionField::eval_weighted_objective(const torch::Tensor& pos,
                                                           const torch::Tensor& active_idx,
                                                           const torch::Tensor& weights) const {
  if (!has_obstacles_ || active_idx.numel() <= 0) return torch::zeros({}, pos.options());
  const auto half_w = movable_half_w_.index_select(0, active_idx).to(pos.scalar_type());
  const auto half_h = movable_half_h_.index_select(0, active_idx).to(pos.scalar_type());
  return MacroExclusionObjectiveFunction::apply(
      pos, grid_, active_idx, weights.to(pos.scalar_type()), half_w, half_h,
      num_nodes_, g_xl_, g_yl_, h_g_);
}

torch::Tensor MacroExclusionField::objective(const torch::Tensor& pos,
                                             double overflow,
                                             int64_t cur_iter,
                                             int64_t first_star_iter,
                                             double sync_mult) {
  if (!has_obstacles_) return torch::zeros({}, pos.options());
  const double beta = compute_beta(overflow, cur_iter, first_star_iter);
  if (beta <= 0.0) return torch::zeros({}, pos.options());
  const auto cand_idx = query_stencil_candidates(pos);
  if (cand_idx.numel() <= 0) return torch::zeros({}, pos.options());
  const auto base_w = effective_base_pull_for_candidates(cand_idx, sync_mult);
  const auto nz_mask = base_w > 1.0e-9f;
  if (!nz_mask.any().item<bool>()) return torch::zeros({}, pos.options());
  const auto active = cand_idx.index({nz_mask});
  const auto weights = static_cast<float>(beta) * base_w.index({nz_mask});
  return eval_weighted_objective(pos, active, weights);
}

torch::Tensor MacroExclusionField::diagonal_hessian(const torch::Tensor& pos,
                                                    double overflow,
                                                    int64_t cur_iter,
                                                    int64_t first_star_iter,
                                                    double sync_mult) {
  torch::NoGradGuard no_grad;
  auto out = torch::zeros({2 * num_nodes_}, pos.options());
  if (!has_obstacles_) return out;
  const double beta = compute_beta(overflow, cur_iter, first_star_iter);
  if (beta <= 0.0) return out;
  const auto cand_idx = query_stencil_candidates(pos);
  if (cand_idx.numel() <= 0) return out;

  const auto cx = pos.index_select(0, cand_idx).detach() + movable_half_w_.index_select(0, cand_idx).to(pos.scalar_type());
  const auto cy = pos.index_select(0, cand_idx + num_nodes_).detach()
                + movable_half_h_.index_select(0, cand_idx).to(pos.scalar_type());
  auto [psi, gx, gy] = eval_cubic_bspline_2d(grid_, cx, cy, g_xl_, g_yl_, h_g_);
  const auto grad_norm = torch::sqrt(gx * gx + gy * gy);
  const auto base_w = effective_base_pull_for_candidates(cand_idx, sync_mult);
  const auto inside = (psi > 1.0e-6) & (grad_norm > 1.0e-8) & (base_w > 1.0e-9f);
  if (!inside.any().item<bool>()) return out;

  const auto sub_idx = cand_idx.index({inside});
  const auto w = (static_cast<float>(beta) * base_w.index({inside})).to(pos.scalar_type());
  const auto denom = (psi.index({inside}) + delta_).clamp_min(2.0 * delta_);
  const auto h_val = (w * grad_norm.index({inside})) / denom;
  out.index_put_({sub_idx}, h_val);
  out.index_put_({sub_idx + num_nodes_}, h_val);
  return out;
}

}  // namespace ecc_placeopt::ops
