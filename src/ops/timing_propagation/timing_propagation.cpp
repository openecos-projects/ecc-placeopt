#include <ecc_placeopt/runtime_profile.h>
// ops/timing_propagation/timing_propagation.py (TimingPropagation, LUTS_INFO,
// aggregation, state, DRV violations, scalar runtime and snapshots), plus
// timing_evaluation.py and the CellModeling surrogate batch owner.
//
// Port of timing_propagation.py: LUTS_INFO (478-619), LUT selection policy
// (1450-1471), and scalar/1D/2D queries (3738-4070).

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/flows/hold_timing.h>
#include <ecc_placeopt/ops/star_tdp/star_timing_adjoint.h>
#include <ecc_placeopt/ops/timing_propagation/early_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/action_cell_aat.h>
#include <ecc_placeopt/ops/timing_propagation/discrete_actions.h>
#include <ecc_placeopt/ops/timing_propagation/timing_net_provider.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <torch/cuda.h>
#if ECC_PLACEOPT_HAS_CUDA
#include <c10/cuda/CUDAFunctions.h>
#endif

namespace ecc_placeopt::ops {
namespace {

using torch::indexing::Slice;

std::string trim_lower_str(const std::string& s) {
  auto b = std::find_if_not(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
  auto e = std::find_if_not(s.rbegin(), s.rend(), [](unsigned char c) { return std::isspace(c); }).base();
  std::string out = b < e ? std::string(b, e) : std::string();
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
  return out;
}

}  // namespace

LutsInfo::LutsInfo(torch::Tensor values, torch::Tensor trans_axes, torch::Tensor cap_axes, torch::Tensor dims)
    : flat_luts_values(std::move(values)), flat_luts_trans_table(std::move(trans_axes)),
      flat_luts_cap_table(std::move(cap_axes)), flat_luts_dim(std::move(dims)) {
  trans_dims_actual = flat_luts_dim.index({Slice(), 0}).to(torch::kLong).contiguous();
  cap_dims_actual = flat_luts_dim.index({Slice(), 1}).to(torch::kLong).contiguous();
  valid_arc_mask = (trans_dims_actual > 0) | (cap_dims_actual > 0);
  is_scalar = (trans_dims_actual <= 1) & (cap_dims_actual <= 1);
  is_trans_1d = (trans_dims_actual > 1) & (cap_dims_actual <= 1);
  is_cap_1d = (trans_dims_actual <= 1) & (cap_dims_actual > 1);
  is_2d = (trans_dims_actual > 1) & (cap_dims_actual > 1);
  build_2d_coeff_cache();
}

void LutsInfo::build_2d_coeff_cache() {
  ECC_PLACEOPT_PROFILE_SCOPE("luts.build_2d_coeff_cache");
  if (!flat_luts_values.numel() || flat_luts_trans_table.dim() != 2 || flat_luts_cap_table.dim() != 2
      || flat_luts_trans_table.size(1) < 2 || flat_luts_cap_table.size(1) < 2) return;
  const auto n = flat_luts_values.size(0);
  const auto nt = flat_luts_trans_table.size(1) - 1;
  const auto nc = flat_luts_cap_table.size(1) - 1;
  auto flat = flat_luts_values.reshape({n, -1});
  auto t0 = flat_luts_trans_table.index({Slice(), Slice(0, -1)}).unsqueeze(2);
  auto t1 = flat_luts_trans_table.index({Slice(), Slice(1)}).unsqueeze(2);
  auto c0 = flat_luts_cap_table.index({Slice(), Slice(0, -1)}).unsqueeze(1);
  auto c1 = flat_luts_cap_table.index({Slice(), Slice(1)}).unsqueeze(1);
  auto index_options = torch::TensorOptions().dtype(torch::kLong).device(flat_luts_values.device());
  auto trans_offsets = torch::arange(nt, index_options).view({1, nt, 1});
  auto cap_offsets = torch::arange(nc, index_options).view({1, 1, nc});
  auto stride = cap_dims_actual.view({n, 1, 1});
  auto i00 = trans_offsets * stride + cap_offsets;
  auto i01 = i00 + 1;
  auto i10 = i00 + stride;
  auto i11 = i10 + 1;
  const auto max_index = flat.size(1) - 1;
  auto v00 = flat.gather(1, i00.clamp(0, max_index).reshape({n, -1})).reshape({n, nt, nc});
  auto v01 = flat.gather(1, i01.clamp(0, max_index).reshape({n, -1})).reshape({n, nt, nc});
  auto v10 = flat.gather(1, i10.clamp(0, max_index).reshape({n, -1})).reshape({n, nt, nc});
  auto v11 = flat.gather(1, i11.clamp(0, max_index).reshape({n, -1})).reshape({n, nt, nc});
  auto required = is_2d.view({n, 1, 1})
                  & (trans_offsets < (trans_dims_actual - 1).view({n, 1, 1}))
                  & (cap_offsets < (cap_dims_actual - 1).view({n, 1, 1}));
  auto valid = required & torch::isfinite(t0) & torch::isfinite(t1) & torch::isfinite(c0) & torch::isfinite(c1)
               & torch::isfinite(v00) & torch::isfinite(v01) & torch::isfinite(v10) & torch::isfinite(v11);
  auto denom = (t1 - t0) * (c1 - c0);
  auto eps = torch::tensor(1e-12, flat_luts_values.options());
  valid = valid & (denom.abs() >= eps);
  auto safe = torch::where(valid, denom, torch::ones_like(denom));
  auto a = (v00 - v01 - v10 + v11) / safe;
  auto b = -v00 * c1;
  b = b + v01 * c0;
  b = b + v10 * c1;
  b = (b - v11 * c0) / safe;
  auto c = -v00 * t1;
  c = c + v01 * t1;
  c = c + v10 * t0;
  c = (c - v11 * t0) / safe;
  auto d = v00 * t1 * c1;
  d = d - v01 * t1 * c0;
  d = d - v10 * t0 * c1;
  d = (d + v11 * t0 * c0) / safe;
  coeff_a = torch::where(valid, a, torch::zeros_like(a));
  coeff_b = torch::where(valid, b, torch::zeros_like(b));
  coeff_c = torch::where(valid, c, torch::zeros_like(c));
  coeff_d = torch::where(valid, d, torch::zeros_like(d));
  coeff_valid = valid;
  has_2d_coeff_cache = valid.any().detach().cpu().item<bool>();
  has_full_2d_coeff_cache = ((~required) | valid).all().detach().cpu().item<bool>();
  const auto env = RuntimeEnvConfig::from_env();
  const bool coeff_op_requested = env.use_lut_2d_coeff_op;
  if (has_2d_coeff_cache && coeff_op_requested) {
    coeff_table = build_2d_coefficients(flat_luts_trans_table, flat_luts_cap_table, flat,
                                        trans_dims_actual, cap_dims_actual);
  }
  use_2d_coeff_cache = env.use_lut_2d_coeff_cache && has_2d_coeff_cache && has_full_2d_coeff_cache;
  use_2d_coeff_op = coeff_op_requested && coeff_table.defined() && has_full_2d_coeff_cache;
}

std::string TimingPropagation::resolve_timing_lut_2d_native_op_mode(const std::string& value) const {
  auto mode = trim_lower_str(value.empty() ? "auto" : value);
  if (mode == "1" || mode == "true" || mode == "yes" || mode == "on" || mode == "enable" || mode == "enabled") mode = "on";
  else if (mode == "0" || mode == "false" || mode == "no" || mode == "off" || mode == "disable" || mode == "disabled") mode = "off";
  if (mode != "auto" && mode != "on" && mode != "off") {
    throw std::invalid_argument("timing_lut_2d_native_op must be one of: auto, on, off");
  }
  return mode;
}

bool TimingPropagation::use_lut_2d_native_op_for_tensor(const torch::Tensor& tensor) const {
  if (timing_lut_2d_native_op == "off") return false;
  if (timing_lut_2d_native_op == "on") return true;
  return production_fast_loop && (tensor.scalar_type() == torch::kFloat32 || tensor.scalar_type() == torch::kFloat64);
}

namespace {

torch::Tensor eval_lut_1d(const torch::Tensor& x, const torch::Tensor& axes,
                          const torch::Tensor& values, const torch::Tensor& dims) {
  auto indices = torch::searchsorted(axes, x.unsqueeze(1), false, true).squeeze(1);
  auto high = indices.clamp_min(1).minimum((dims - 1).clamp_min(0));
  auto low = (high - 1).clamp_min(0);
  auto batch = torch::arange(x.size(0), torch::TensorOptions().dtype(torch::kLong).device(x.device()));
  auto x0 = axes.index({batch, low});
  auto x1 = axes.index({batch, high});
  auto y0 = values.index({batch, low});
  auto y1 = values.index({batch, high});
  auto interval = x1 - x0;
  auto eps = torch::tensor(1e-12, x.options());
  auto degenerate = interval.abs() < eps;
  auto clamped = x.clamp(x0, x1);
  auto safe = torch::where(degenerate, eps, interval);
  auto factor = ((clamped - x0) / safe).clamp_min(0.0).clamp_max(1.0);
  return torch::where(degenerate, y0, torch::lerp(y0, y1, factor));
}

torch::Tensor eval_lut_2d(
    const torch::Tensor& trans, const torch::Tensor& caps, const torch::Tensor& trans_axes,
    const torch::Tensor& cap_axes, const torch::Tensor& values, const torch::Tensor& trans_dims,
    const torch::Tensor& cap_dims, const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& c,
    const torch::Tensor& d, const torch::Tensor& valid, const torch::Tensor& table, bool use_2d_native_op) {
  if (table.defined()) return lut_entry_2d_coeff(trans, caps, trans_axes, cap_axes, table, trans_dims, cap_dims);
  if (use_2d_native_op && !a.defined() && !b.defined() && !c.defined()
      && !d.defined() && !valid.defined()) {
    return lut_entry_2d(trans, caps, trans_axes, cap_axes, values, trans_dims, cap_dims);
  }
  auto eps = torch::tensor(1e-12, trans.options());
  auto trans_min = trans_axes.index({Slice(), 0});
  auto cap_min = cap_axes.index({Slice(), 0});
  auto trans_indices = torch::searchsorted(trans_axes.contiguous(), trans.unsqueeze(1), false, true).squeeze(1);
  auto cap_indices = torch::searchsorted(cap_axes.contiguous(), caps.unsqueeze(1), false, true).squeeze(1);
  auto th = trans_indices.clamp_min(1).minimum((trans_dims - 1).clamp_min(0));
  th = torch::where(trans < trans_min, 1, th);
  auto tl = (th - 1).clamp_min(0);
  auto ch = cap_indices.clamp_min(1).minimum((cap_dims - 1).clamp_min(0));
  ch = torch::where(caps < cap_min, 1, ch);
  auto cl = (ch - 1).clamp_min(0);
  auto batch = torch::arange(trans.size(0), torch::TensorOptions().dtype(torch::kLong).device(trans.device()));
  if (a.defined() && b.defined() && c.defined() && d.defined() && valid.defined()) {
    auto result = a.index({batch, tl, cl}) * trans * caps;
    result = result + b.index({batch, tl, cl}) * trans;
    result = result + c.index({batch, tl, cl}) * caps;
    return result + d.index({batch, tl, cl});
  }
  auto t0 = trans_axes.index({batch, tl});
  auto t1 = trans_axes.index({batch, th});
  auto c0 = cap_axes.index({batch, cl});
  auto c1 = cap_axes.index({batch, ch});
  auto i00 = tl * cap_dims + cl;
  auto i01 = tl * cap_dims + ch;
  auto i10 = th * cap_dims + cl;
  auto i11 = th * cap_dims + ch;
  auto corners = values.gather(1, torch::stack({i00, i01, i10, i11}, 1));
  auto v00 = corners.index({Slice(), 0});
  auto v01 = corners.index({Slice(), 1});
  auto v10 = corners.index({Slice(), 2});
  auto v11 = corners.index({Slice(), 3});
  auto ti = t1 - t0;
  auto ci = c1 - c0;
  auto td = ti.abs() < eps;
  auto cd = ci.abs() < eps;
  auto ts = torch::where(td, eps, ti);
  auto cs = torch::where(cd, eps, ci);
  auto denom = ts * cs;
  auto wa = (t1 - trans) * (c1 - caps);
  auto wb = (t1 - trans) * (caps - c0);
  auto wc = (trans - t0) * (c1 - caps);
  auto wd = (trans - t0) * (caps - c0);
  auto bilinear = v00 * wa;
  bilinear = bilinear + v01 * wb;
  bilinear = bilinear + v10 * wc;
  bilinear = (bilinear + v11 * wd) / denom;
  auto c_factor = (caps - c0) / cs;
  auto t_factor = (trans - t0) / ts;
  auto t_degenerate = torch::lerp(v00, v01, c_factor);
  auto c_degenerate = torch::lerp(v00, v10, t_factor);
  auto one_degenerate = torch::where(cd, c_degenerate, bilinear);
  one_degenerate = torch::where(td, t_degenerate, one_degenerate);
  return torch::where(td & cd, v00, one_degenerate);
}

}  // namespace

torch::Tensor TimingPropagation::lut_entry_1d_vectorized(const torch::Tensor& x, const torch::Tensor& axes,
                                                         const torch::Tensor& values, const torch::Tensor& dims) const {
  return eval_lut_1d(x, axes, values, dims);
}

torch::Tensor TimingPropagation::lut_entry_2d_vectorized(
    const torch::Tensor& trans, const torch::Tensor& caps, const torch::Tensor& trans_axes,
    const torch::Tensor& cap_axes, const torch::Tensor& values, const torch::Tensor& trans_dims,
    const torch::Tensor& cap_dims, const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& c,
    const torch::Tensor& d, const torch::Tensor& valid, const torch::Tensor& table) const {
  return eval_lut_2d(trans, caps, trans_axes, cap_axes, values, trans_dims, cap_dims, a, b, c, d, valid, table,
                     use_lut_2d_native_op_for_tensor(trans));
}

torch::Tensor TimingPropagation::eval_lut_entry_vectorized(const torch::Tensor& trans, const torch::Tensor& caps,
                                                             const torch::Tensor& indices, const LutsInfo& info,
                                                             bool use_2d_native_op) {
  if (use_2d_native_op && !info.use_2d_coeff_cache && !info.use_2d_coeff_op
      && !info.flat_luts_values.requires_grad() && !info.flat_luts_trans_table.requires_grad()
      && !info.flat_luts_cap_table.requires_grad()) return lut_entry_indexed(trans, caps, indices, info);
  auto result = torch::zeros({indices.size(0)}, trans.options());
  auto idx_2d = info.is_2d.index({indices}).nonzero().squeeze(-1);
  if (idx_2d.numel()) {
    auto rows = indices.index({idx_2d});
    auto selected = [&](const torch::Tensor& tensor, bool enabled) {
      return enabled ? tensor.index({rows}) : torch::Tensor();
    };
    auto values = eval_lut_2d(trans.index({idx_2d}), caps.index({idx_2d}),
                              info.flat_luts_trans_table.index({rows}), info.flat_luts_cap_table.index({rows}),
                              info.flat_luts_values.index({rows}), info.trans_dims_actual.index({rows}),
                              info.cap_dims_actual.index({rows}), selected(info.coeff_a, info.use_2d_coeff_cache),
                              selected(info.coeff_b, info.use_2d_coeff_cache), selected(info.coeff_c, info.use_2d_coeff_cache),
                              selected(info.coeff_d, info.use_2d_coeff_cache), selected(info.coeff_valid, info.use_2d_coeff_cache),
                              selected(info.coeff_table, info.use_2d_coeff_op), use_2d_native_op);
    result.index_put_({idx_2d}, values);
  }
  auto idx_t = info.is_trans_1d.index({indices}).nonzero().squeeze(-1);
  if (idx_t.numel()) {
    auto rows = indices.index({idx_t});
    auto values = eval_lut_1d(trans.index({idx_t}), info.flat_luts_trans_table.index({rows}),
                              info.flat_luts_values.index({rows}), info.trans_dims_actual.index({rows}));
    result.index_put_({idx_t}, values);
  }
  auto idx_c = info.is_cap_1d.index({indices}).nonzero().squeeze(-1);
  if (idx_c.numel()) {
    auto rows = indices.index({idx_c});
    auto values = eval_lut_1d(caps.index({idx_c}), info.flat_luts_cap_table.index({rows}),
                              info.flat_luts_values.index({rows}), info.cap_dims_actual.index({rows}));
    result.index_put_({idx_c}, values);
  }
  auto idx_scalar = info.is_scalar.index({indices}).nonzero().squeeze(-1);
  if (idx_scalar.numel()) result.index_put_({idx_scalar}, info.flat_luts_values.index({indices.index({idx_scalar}), 0}));
  return torch::where(info.valid_arc_mask.index({indices}) & torch::isfinite(result), result,
                       torch::tensor(0.0, trans.options()));
}

torch::Tensor TimingPropagation::lut_entry_vectorized(const torch::Tensor& /*lib_cell_idxs*/,
                                                       const torch::Tensor& trans, const torch::Tensor& caps,
                                                       const torch::Tensor& indices, const LutsInfo& info) const {
  return eval_lut_entry_vectorized(trans, caps, indices, info, use_lut_2d_native_op_for_tensor(trans));
}


// Port of timing_propagation.py: pairwise maxima and timing scatters
// (82-85, 173-463). AveSmooth retains hard values and near-max adjoints.

bool SMOOTH_MAX_ENABLED = true;

namespace {

struct AveScatterMax : torch::autograd::Function<AveScatterMax> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& dest,
                                const torch::Tensor& index, const torch::Tensor& src, bool include_self, double epsilon) {
    auto idx = index.to(torch::kLong);
    auto values = src;
    if (include_self) {
      idx = torch::cat({idx, torch::arange(dest.numel(), index.options().dtype(torch::kLong))});
      values = torch::cat({src, dest});
    }
    auto maximum = torch::full({dest.numel()}, -std::numeric_limits<double>::infinity(), dest.options());
    if (idx.numel()) maximum = torch::scatter_reduce(maximum, 0, idx, values, "amax", false);
    auto near = values >= (maximum.index({idx}) - epsilon);
    auto count = torch::zeros({dest.numel()}, dest.options());
    if (idx.numel()) count.scatter_add_(0, idx, near.to(dest.scalar_type()));
    ctx->save_for_backward({idx, near, count});
    ctx->saved_data["include_self"] = include_self;
    ctx->saved_data["src_numel"] = src.numel();
    return torch::where(count > 0, maximum, dest);
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                  torch::autograd::variable_list gradients) {
    auto s = ctx->get_saved_variables();
    auto idx = s[0], near = s[1], count = s[2];
    auto safe = count.clamp_min(1.0);
    auto indexed = gradients[0].index({idx});
    auto share = torch::where(count.index({idx}) > 0, indexed / safe.index({idx}), torch::zeros_like(indexed));
    auto grad_values = share * near.to(gradients[0].scalar_type());
    const auto n = ctx->saved_data["src_numel"].toInt();
    auto grad_src = grad_values.slice(0, 0, n);
    auto grad_dest = ctx->saved_data["include_self"].toBool()
                         ? grad_values.slice(0, n)
                         : torch::where(count > 0, torch::zeros_like(gradients[0]), gradients[0]);
    return {grad_dest, {}, grad_src, {}, {}};
  }
};

}  // namespace

void set_smooth_max_enabled(bool enabled) { SMOOTH_MAX_ENABLED = enabled; }

bool force_hard_pairwise_max_enabled() {
  return runtime_env().force_hard_pairwise_max;
}

torch::Tensor smooth_max(const torch::Tensor& a, const torch::Tensor& b, double alpha) {
  if (!SMOOTH_MAX_ENABLED || force_hard_pairwise_max_enabled()) return torch::maximum(a, b);
  return torch::logsumexp(torch::stack({alpha * a, alpha * b}), {0}) / alpha;
}

torch::Tensor smooth_max_reduce(const torch::Tensor& x, std::optional<int64_t> dim, double alpha, bool keepdim) {
  if (!SMOOTH_MAX_ENABLED) {
    if (!dim) return torch::amax(x).reshape(keepdim ? std::vector<int64_t>{1, 1} : std::vector<int64_t>{1});
    return torch::amax(x, {*dim}, keepdim);
  }
  if (!dim) return torch::logsumexp(alpha * x.view({1, -1}), {1}, keepdim) / alpha;
  return torch::logsumexp(alpha * x, {*dim}, keepdim) / alpha;
}

torch::Tensor smooth_scatter_max_tau(const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src,
                                      bool include_self, double tau, double eps) {
  if (tau <= 0) throw std::invalid_argument("tau must be positive for smooth scatter max");
  if ((dest.scalar_type() == torch::kFloat32 || dest.scalar_type() == torch::kFloat64) && eps == 1e-30) {
    return smooth_scatter_max_native(dest, index, src, tau, include_self);
  }
  auto idx = index.to(torch::kLong);
  auto values = src;
  if (include_self) {
    idx = torch::cat({idx, torch::arange(dest.size(0), index.options().dtype(torch::kLong))});
    values = torch::cat({values, dest});
  }
  auto maximum = torch::full({dest.size(0)}, -std::numeric_limits<double>::infinity(), dest.options());
  maximum = torch::scatter_reduce(maximum, 0, idx, values, "amax", false);
  auto stable = maximum.detach();
  auto finite = torch::isfinite(stable);
  auto finite_values = finite.index({idx});
  auto safe = torch::where(finite, stable, torch::zeros_like(stable));
  auto scaled = (values - safe.index({idx})) / tau;
  scaled = torch::where(finite_values, scaled, torch::full_like(scaled, -std::numeric_limits<double>::infinity()));
  auto exponential = scaled.exp();
  auto sum = torch::zeros_like(maximum).scatter_add_(0, idx, exponential);
  auto lse = safe + tau * sum.clamp_min(eps).log();
  auto reduced = torch::where(finite, lse, maximum);
  if (include_self) return reduced;
  auto touched = torch::zeros_like(dest, dest.options().dtype(torch::kBool)).scatter_(0, idx, true);
  return torch::where(touched, reduced, dest);
}

torch::Tensor smooth_scatter_min_tau(const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src,
                                      bool include_self, double tau, double eps) {
  return -smooth_scatter_max_tau(-dest, index, -src, include_self, tau, eps);
}

torch::Tensor smooth_scatter_max(const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src,
                                  bool include_self, double alpha, double eps) {
  if (!SMOOTH_MAX_ENABLED) {
    auto result = dest.clone();
    if (!include_self) result.fill_(-std::numeric_limits<double>::infinity());
    return torch::scatter_reduce(result, 0, index.to(torch::kLong), src, "amax", include_self);
  }
  if (alpha <= 0) throw std::invalid_argument("alpha must be positive for smooth scatter max");
  return smooth_scatter_max_tau(dest, index, src, include_self, 1.0 / alpha, eps);
}

torch::Tensor scatter_timing_max(const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src,
                                  bool include_self, const std::string& mode, double tau) {
  if (mode == "smooth") return smooth_scatter_max_tau(dest, index, src, include_self, tau);
  if (mode == "avesmooth") return AveScatterMax::apply(dest, index, src, include_self, tau);
  return torch::scatter_reduce(dest, 0, index.to(torch::kLong), src, "amax", include_self);
}

torch::Tensor scatter_timing_min(const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src,
                                  bool include_self, const std::string& mode, double tau) {
  if (mode == "smooth") return smooth_scatter_min_tau(dest, index, src, include_self, tau);
  if (mode == "avesmooth") return -AveScatterMax::apply(-dest, index, -src, include_self, tau);
  return torch::scatter_reduce(dest, 0, index.to(torch::kLong), src, "amin", include_self);
}


// timing_propagation.py: sparse initialization, forward, snapshots and state.

TimingPropagation::TimingPropagation() = default;
TimingPropagation::~TimingPropagation() = default;

TimingPropagation::TimingPropagation(const PlaceDataCollection& data, const PlaceOptConfig& cfg) {
  device = data.device;
  const auto requested = cfg.timing.timing_propagation_device;
  if (requested == TimingDeviceMode::Cpu) {
    device = torch::Device(torch::kCPU);
  } else if (requested == TimingDeviceMode::Cuda) {
#if ECC_PLACEOPT_HAS_CUDA
    TORCH_CHECK(torch::cuda::is_available(), "ecc-placeopt: CUDA timing requested but no CUDA device is available");
    auto gpu_id = std::max<int64_t>(0, cfg.device.gpu_id);
    const auto count = torch::cuda::device_count();
    if (gpu_id >= static_cast<int64_t>(count)) {
      TORCH_CHECK(cfg.device.gpu, "ecc-placeopt: CUDA timing requested gpu_id ", gpu_id,
                  ", but only ", count, " CUDA devices are available");
      gpu_id = 0;
    }
    device = torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(gpu_id));
#else
    device = torch::Device(torch::kCUDA, 0);
#endif
  }
#if !ECC_PLACEOPT_HAS_CUDA
  TORCH_CHECK(device.is_cpu(), "ecc-placeopt: CUDA timing requires ECC_PLACEOPT_ENABLE_CUDA=ON");
#else
  if (device.is_cuda()) c10::cuda::set_device(device.index());
#endif
  TORCH_CHECK(!cfg.timing.timing_hold_enabled || data.hold_timing_data, "hold propagation requires qualified min timing data");
  TORCH_CHECK(!cfg.timing.timing_propagation_parity_check, "ecc-placeopt: timing CPU/CUDA parity runtime is not migrated yet");
  TORCH_CHECK(!cfg.timing.timing_propagation_profile, "ecc-placeopt: timing profile artifacts are not migrated yet");
  timing_aggregation_mode = to_string(cfg.timing.timing_aggregation_mode);
  timing_aggregation_tau_ps = cfg.timing.timing_aggregation_tau_ps;
  TORCH_CHECK(std::isfinite(timing_aggregation_tau_ps) && timing_aggregation_tau_ps > 0, "timing_aggregation_tau_ps must be positive");
  timing_setup_margin_ps = 1000.0 * cfg.timing.timing_setup_margin_ns;
  TORCH_CHECK(std::isfinite(timing_setup_margin_ps) && timing_setup_margin_ps >= 0.0, "timing_setup_margin_ns must be finite and nonnegative");
  timing_metric_scope = to_string(cfg.timing.timing_metric_scope);
  TORCH_CHECK(timing_metric_scope == "setup_only" || timing_metric_scope == "setup_plus_recovery",
               "timing_metric_scope must be one of: setup_only, setup_plus_recovery");
  production_fast_loop = cfg.timing.production_fast_loop;
  critical_endpoint_pruning_mode = to_string(cfg.timing.critical_endpoint_pruning_mode);
  critical_endpoint_top_k = cfg.timing.critical_endpoint_top_k;
  critical_endpoint_refresh_interval = cfg.timing.critical_endpoint_refresh_interval;
  critical_endpoint_hysteresis_interval = cfg.timing.critical_endpoint_hysteresis_interval;
  critical_endpoint_full_refresh_interval = cfg.timing.critical_endpoint_full_refresh_interval;
  critical_endpoint_slack_window_ps = cfg.timing.critical_endpoint_slack_window_ps;
  traversal_pruning_refresh_interval = std::max<int64_t>(1, critical_endpoint_refresh_interval ? critical_endpoint_refresh_interval : 10);
  last_critical_endpoint_pruning_stats = {{"mode", critical_endpoint_pruning_mode}, {"applied", false}, {"iteration", nullptr}};
  last_traversal_pruning_stats = empty_traversal_pruning_stats(std::nullopt, "not_run");
  timing_lut_2d_native_op = resolve_timing_lut_2d_native_op_mode(cfg.timing.timing_lut_2d_native_op);
  auto dev = [&](const torch::Tensor& t) { return t.defined() ? t.to(device) : torch::Tensor(); };
  num_pins = data.conn.pin2net_map.numel();
  dtype = data.timing.inrdelays.scalar_type();
  pin_net = dev(data.conn.pin2net_map);
  inrdelays = dev(data.timing.inrdelays);
  pin2node_map = dev(data.conn.pin2node_map);
  start_points = dev(data.timing.start_points);
  end_points = dev(data.timing.end_points);
  flat_pin_to_graph_reverse = dev(data.timing.flat_pin_to_graph_reverse);
  flat_pin_to_graph_start_reverse = dev(data.timing.flat_pin_to_graph_start_reverse);
  pin_pair_arc_keys = dev(data.timing.pin_pair_arc_keys);
  flat_pin_pair_arc_start = dev(data.timing.flat_pin_pair_arc_start);
  flat_pin_pair_arc_indices = dev(data.timing.flat_pin_pair_arc_indices);
  pin_pred_start = dev(data.timing.pin_pred_start);
  pin_pred_pin = dev(data.timing.pin_pred_pin);
  pin_pred_arc_id = dev(data.timing.pin_pred_arc_id);
  flat_inst_arcs_by_level = dev(data.timing.flat_inst_arcs_by_level);
  flat_inst_arcs_by_level_start = dev(data.timing.flat_inst_arcs_by_level_start);
  endpoints_timing_check_arcs = dev(data.timing.endpoints_timing_check_arcs);
  sparse_timing_view = data.sparse_timing_view;
  endpoint_max_valid_by_pin = torch::zeros({num_pins, 2}, torch::TensorOptions().dtype(torch::kBool).device(device));
  endpoint_max_valid_by_pin.index_put_({end_points}, data.timing.endpoints_max_valid.to(device));
  {
    ECC_PLACEOPT_PROFILE_SCOPE("timing_prop.luts");
    auto info = [&](const LutTensors& t) {
      return LutsInfo(t.flat_luts_values.to(device), t.flat_luts_trans_table.to(device),
                      t.flat_luts_cap_table.to(device), t.flat_luts_dim.to(device));
    };
    arcs_info = {info(data.arcs_luts.f_delay), info(data.arcs_luts.r_delay), info(data.arcs_luts.f_trans),
                 info(data.arcs_luts.r_trans), info(data.arcs_luts.f_check), info(data.arcs_luts.r_check)};
  }
  if (!sparse_timing_view) scalar_runtime_ = std::make_unique<ScalarTimingRuntime>(*this, data);
  if (data.hold_timing_data) {
    ECC_PLACEOPT_PROFILE_SCOPE("timing_prop.early");
    early_propagation_ = std::make_unique<EarlyPropagation>(data);
  }
  std::cout << "[INFO   ] TIMING_AGGREGATION_EFFECTIVE "
            << Params::Json{{"mode", timing_aggregation_mode},
                            {"tau_ps", timing_aggregation_tau_ps},
                            {"metric_scope", timing_metric_scope},
                            {"device", device.str()}}
                   .dump()
            << '\n';
}

void TimingPropagation::refresh_runtime_cell_tables(const PlaceDataCollection& data) {
  torch::NoGradGuard guard;
  bool copied = false;
  for (auto [target, source] : {std::pair{&flat_inst_arcs_by_level, &data.timing.flat_inst_arcs_by_level},
                                std::pair{&endpoints_timing_check_arcs, &data.timing.endpoints_timing_check_arcs}}) {
    if (!target->is_same(*source)) {
      target->copy_(source->to(target->options()));
      copied = true;
    }
  }
  if (copied && scalar_runtime_) scalar_runtime_ = std::make_unique<ScalarTimingRuntime>(*this, data);
}

TimingMetrics TimingPropagation::forward(const TimingPair& delays, const TimingPair& impulses, const TimingPair& caps,
                                          const std::string& surrogate_mode, const flows::EarlyRCInputs* early_rc_inputs) {
  ECC_PLACEOPT_PROFILE_SCOPE("timing.propagation");
  last_evaluation.reset();
  TORCH_CHECK(!early_propagation_ || early_rc_inputs, "hold propagation requires min RC from the current forward");
  auto mode = surrogate_mode.empty() ? "mixed" : surrogate_mode;
  std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) { return std::tolower(c); });
  TORCH_CHECK(mode == "mixed" || mode == "auto" || mode == "default" || mode == "lut_only" || mode == "surrogate_only",
               "unsupported surrogate_mode=", surrogate_mode);
  cell_modeling_active = mode != "lut_only" && cell_modeling_timing_owner
      && surrogate_size_var_getter && surrogate_vt_var_getter;
  clk2q_cell_modeling_active = mode == "surrogate_only" && cell_modeling_active;
  if (sparse_timing_view && (!sparse_runtime_ || sparse_runtime_->view != sparse_timing_view ||
      sparse_runtime_->topology_epoch != critical_path_topology_epoch || sparse_runtime_->schedule.device != device)) {
    sparse_runtime_ = std::make_unique<SparseTimingRuntime>(*this);
  }
  const auto return_device = delays[0].device();
  auto prepare = [&](const TimingPair& input) {
    TimingPair result;
    for (int lane = 0; lane < 2; ++lane) {
      result[lane] = input[lane].to(device);
      if (!production_fast_loop) result[lane] = result[lane].clone();
    }
    return result;
  };
  auto prepared_delays = prepare(delays);
  auto prepared_impulses = prepare(impulses);
  auto prepared_caps = prepare(caps);
  virtual_buffer_drv = {};
  if (active_discrete_action_context) {
    std::tie(prepared_caps[0], prepared_caps[1]) =
        active_discrete_action_context->maybe_apply_drive_load(prepared_caps[0], prepared_caps[1]);
  }
  if (candidate_timing_provider) {
    candidate_timing_provider->begin_forward();
    auto overlay = candidate_timing_provider->overlay_driver_caps(prepared_caps);
    prepared_caps[0] = std::move(overlay[0]);
    prepared_caps[1] = std::move(overlay[1]);
  }
  TimingMetrics result;
  if (sparse_timing_view) {
    result = sparse_runtime_->forward(prepared_delays, prepared_impulses, prepared_caps);
  } else {
    TORCH_CHECK(scalar_runtime_, "scalar timing data changed; rebuild the timing operator");
    result = scalar_runtime_->forward(prepared_delays, prepared_impulses, prepared_caps);
  }
  std::shared_ptr<const EarlyTimingResult> hold;
  if (candidate_timing_provider) virtual_buffer_drv = candidate_timing_provider->virtual_buffer_violations();
  if (early_propagation_) {
    torch::AutoGradMode grad(torch::GradMode::is_enabled() && early_rc_inputs->gradients_enabled);
    auto early_delays = prepare(early_rc_inputs->delays), early_impulses = prepare(early_rc_inputs->impulses), early_caps = prepare(early_rc_inputs->caps);
    hold = std::make_shared<EarlyTimingResult>(early_propagation_->forward(*this, early_delays, early_impulses, early_caps));
  }
  ++evaluation_generation;
  last_evaluation = TimingEvaluation{evaluation_generation, result, timing_aggregation_mode, std::move(hold), {}};
  if (result.wns.defined()) result.wns = result.wns.to(return_device);
  if (result.tns.defined()) result.tns = result.tns.to(return_device);
  if (result.worst.defined()) result.worst = result.worst.to(return_device);
  return result;
}

torch::Tensor TimingPropagation::get_pin_slack() const {
  auto slack = pin_slack.defined() ? pin_slack : pin_slack_live_snapshot;
  TORCH_CHECK(slack.defined(), "timing propagation has not run; pin slack is unavailable");
  return slack.detach().cpu();
}

void TimingPropagation::request_critical_path_snapshot() {
  TORCH_CHECK(timing_aggregation_mode == "hard", "critical path extraction requires hard timing aggregation");
  TORCH_CHECK(!critical_path_snapshot_requested_ && !critical_path_snapshot_, "critical path snapshot request is already active");
  critical_path_snapshot_requested_ = true;
}

void TimingPropagation::clear_critical_path_snapshot_request() {
  critical_path_snapshot_requested_ = false; critical_path_snapshot_.reset();
}

TimingSnapshot TimingPropagation::consume_critical_path_snapshot() {
  TORCH_CHECK(critical_path_snapshot_, "critical path snapshot has not been captured");
  auto snapshot = std::move(*critical_path_snapshot_);
  critical_path_snapshot_.reset(); critical_path_snapshot_requested_ = false;
  return snapshot;
}

void TimingPropagation::invalidate_critical_path_topology() {
  ++critical_path_topology_epoch;
  setup_critical_path_extractor_.reset();
  clear_critical_path_snapshot_request();
}

void TimingPropagation::store_forward_state(const TimingPair& arrivals, const TimingPair& required,
                                             const TimingPair& slew, const TimingPair& caps, const TimingPair& delays,
                                             const TimingPair& impulses, const torch::Tensor& slacks, const TimingLanes& cell_delays,
                                             const torch::Tensor& scalar_slack) {
  pin_rtran_live = slew[0]; pin_ftran_live = slew[1];
  pin_net_cap_rise_live = caps[0]; pin_net_cap_fall_live = caps[1];
  pin_net_delay_rise_live = delays[0].detach(); pin_net_delay_fall_live = delays[1].detach();
  pin_net_impulse_rise_live = impulses[0].detach(); pin_net_impulse_fall_live = impulses[1].detach();
  pin_rAAT_live_snapshot = arrivals[0].clone().detach(); pin_fAAT_live_snapshot = arrivals[1].clone().detach();
  pin_rRAT_live_snapshot = required[0].clone().detach(); pin_fRAT_live_snapshot = required[1].clone().detach();
  pin_rslack_live_snapshot = slacks.select(1, 0).clone().detach(); pin_fslack_live_snapshot = slacks.select(1, 1).clone().detach();
  auto slack = scalar_slack.defined() ? scalar_slack : std::get<0>(slacks.min(1));
  pin_slack_live_snapshot = slack.clone().detach();
  if (production_fast_loop) {
    for (auto* value : {&pin_rAAT, &pin_fAAT, &pin_rRAT, &pin_fRAT, &pin_rtran, &pin_ftran,
                        &pin_net_cap_rise, &pin_net_cap_fall, &pin_net_delay_rise, &pin_net_delay_fall,
                        &pin_rslack, &pin_fslack, &pin_slack, &cell_arc_rr_delays, &cell_arc_fr_delays,
                        &cell_arc_rf_delays, &cell_arc_ff_delays}) *value = torch::Tensor();
    return;
  }
  pin_rAAT = arrivals[0].clone().detach(); pin_fAAT = arrivals[1].clone().detach();
  pin_rRAT = required[0].clone().detach(); pin_fRAT = required[1].clone().detach();
  pin_rtran = slew[0].clone().detach(); pin_ftran = slew[1].clone().detach();
  pin_net_cap_rise = caps[0].clone().detach(); pin_net_cap_fall = caps[1].clone().detach();
  pin_net_delay_rise = delays[0].clone().detach(); pin_net_delay_fall = delays[1].clone().detach();
  pin_rslack = slacks.select(1, 0).clone().detach(); pin_fslack = slacks.select(1, 1).clone().detach();
  pin_slack = slack.clone().detach();
  cell_arc_rr_delays = cell_delays[0].clone().detach(); cell_arc_fr_delays = cell_delays[1].clone().detach();
  cell_arc_rf_delays = cell_delays[2].clone().detach(); cell_arc_ff_delays = cell_delays[3].clone().detach();
}


// timing_propagation.py: _prepare_violation_inputs and slew/cap DRV totals.
namespace {
void log_violations(const torch::Tensor& values, const torch::Tensor& valid,
                    const torch::Tensor& rise, const torch::Tensor& fall, const torch::Tensor& limits, bool slew) {
  if (!values.numel()) return;
  auto [top, indices] = torch::topk(values, std::min<int64_t>(20, values.numel()));
  auto pins = torch::nonzero(valid).flatten();
  std::ostringstream text;
  text << "=== Top 20 " << (slew ? "Slew" : "Cap") << " Violations (AutoDMP) ===\n"
       << "Total pins checked: " << valid.sum().item<int64_t>() << ", pins with violation: "
       << (values > 0).sum().item<int64_t>() << '\n'
       << (slew ? "pin_idx, rise_slew_ps, fall_slew_ps, limit_ps, violation_ps\n"
                : "pin_idx, rise_cap_pf, fall_cap_pf, limit_pf, violation_fF\n");
  for (int64_t i = 0; i < top.numel(); ++i) {
    auto pin = pins[indices[i]].item<int64_t>();
    text << pin << ", " << std::fixed << std::setprecision(slew ? 3 : 6)
         << rise[pin].item<double>() << ", " << fall[pin].item<double>() << ", "
         << limits[pin].item<double>() << ", " << std::setprecision(3)
         << top[i].item<double>() * (slew ? 1. : 1000.) << '\n';
  }
  text << "Total " << (slew ? "slew" : "cap") << " violation: "
       << std::fixed << std::setprecision(3) << values.sum().item<double>() * (slew ? .001 : 1000.)
       << (slew ? " ns\n" : " fF\n");
  std::clog << text.str();
}
}  // namespace

std::array<torch::Tensor, 3> TimingPropagation::prepare_violation_inputs(
    const torch::Tensor& input, const torch::Tensor& pin_mask, const torch::Tensor& pin_limits,
    const std::string& name) const {
  auto values = input.reshape({-1});
  auto mask = pin_mask.to(torch::kBool).to(values.device()).reshape({-1});
  auto limits = pin_limits.to(values.options()).reshape({-1});
  TORCH_CHECK(mask.numel() == limits.numel(), name, " mask/limit length mismatch: mask=", mask.numel(),
               " limits=", limits.numel());
  const auto count = mask.numel();
  if (values.numel() == count) return {values, mask, limits};
  if (values.numel() > count) {
    if (log_violation_shape_mismatch) std::clog << name << " length mismatch: values=" << values.numel()
        << " mask=" << mask.numel() << " limits=" << limits.numel()
        << "; trimming Steiner suffix and using design-pin prefix=" << count << '\n';
    return {values.slice(0, 0, count), mask, limits};
  }
  TORCH_CHECK(false, name, " values shorter than design-pin mask: values=", values.numel(),
               " mask=", count, " limits=", limits.numel());
}

double TimingPropagation::get_total_slew_violation(const torch::Tensor& mask, const torch::Tensor& limits) const {
  return get_total_slew_violation_tensor(mask, limits).detach().item<double>();
}

torch::Tensor TimingPropagation::get_total_slew_violation_tensor(const torch::Tensor& pin_mask,
                                                                const torch::Tensor& slew_limits_ps) const {
  auto rise = pin_rtran_live.defined() ? pin_rtran_live : pin_rtran;
  auto fall = pin_ftran_live.defined() ? pin_ftran_live : pin_ftran;
  TORCH_CHECK(rise.defined() && fall.defined(), "timing propagation has not run; slew violation is unavailable");
  auto r = prepare_violation_inputs(rise, pin_mask, slew_limits_ps, "slew violation inputs");
  auto f = prepare_violation_inputs(fall, pin_mask, slew_limits_ps, "slew violation inputs");
  auto valid = r[1] & torch::isfinite(r[2]) & (r[2] > 0);
  if (!valid.any().item<bool>()) return virtual_buffer_drv[0].defined() ? virtual_buffer_drv[0] : torch::zeros({}, r[0].options());
  auto rv = (r[0].index({valid}) - r[2].index({valid})).clamp_min(0.);
  auto fv = (f[0].index({valid}) - r[2].index({valid})).clamp_min(0.);
  auto violations = torch::maximum(rv, fv);
  if (log_top_violations) log_violations(violations, valid, r[0], f[0], r[2], true);
  auto total = violations.sum();
  return virtual_buffer_drv[0].defined() ? total + virtual_buffer_drv[0] : total;
}

double TimingPropagation::get_total_cap_violation(const torch::Tensor& mask, const torch::Tensor& limits) const {
  return get_total_cap_violation_tensor(mask, limits).detach().item<double>();
}

torch::Tensor TimingPropagation::get_total_cap_violation_tensor(const torch::Tensor& pin_mask,
                                                               const torch::Tensor& cap_limits_pf) const {
  auto rise = pin_net_cap_rise_live.defined() ? pin_net_cap_rise_live : pin_net_cap_rise;
  auto fall = pin_net_cap_fall_live.defined() ? pin_net_cap_fall_live : pin_net_cap_fall;
  TORCH_CHECK(rise.defined() && fall.defined(), "timing propagation has not run; cap violation is unavailable");
  auto r = prepare_violation_inputs(rise, pin_mask, cap_limits_pf, "cap violation inputs");
  auto f = prepare_violation_inputs(fall, pin_mask, cap_limits_pf, "cap violation inputs");
  auto valid = r[1] & torch::isfinite(r[2]) & (r[2] > 0);
  if (!valid.any().item<bool>()) return virtual_buffer_drv[1].defined() ? virtual_buffer_drv[1] : torch::zeros({}, r[0].options());
  auto rv = (r[0].index({valid}) - r[2].index({valid})).clamp_min(0.);
  auto fv = (f[0].index({valid}) - r[2].index({valid})).clamp_min(0.);
  auto violations = torch::maximum(rv, fv);
  if (log_top_violations) log_violations(violations, valid, r[0], f[0], r[2], false);
  auto total = violations.sum() * 1000.;
  return virtual_buffer_drv[1].defined() ? total + virtual_buffer_drv[1] : total;
}


// timing_evaluation.py: max/min metrics are published by one successful
// forward; report units remain ns and phase snapshots remain ps.

Params::Json TimingEvaluation::hold_phase_snapshot() const {
  if (!hold) return Params::Json::object();
  const auto& h = *hold;
  return {{"timing_generation", generation}, {"timing_aggregation", aggregation},
    {"hold_wns", h.hold_wns.item<double>()}, {"hold_tns", h.hold_tns.item<double>()},
    {"hold_worst", h.hold_worst.item<double>()}, {"hold_violations", h.hold_violations.item<int64_t>()},
    {"removal_wns", h.removal_wns.item<double>()}, {"removal_tns", h.removal_tns.item<double>()},
    {"removal_violations", h.removal_violations.item<int64_t>()}};
}

Params::Json TimingEvaluation::hold_report() const {
  if (!hold) return nullptr;
  const auto& h = *hold;
  Params::Json result{{"generation", generation}, {"aggregation", aggregation},
    {"wns_ns", h.hold_wns.item<double>() / 1000.}, {"tns_ns", h.hold_tns.item<double>() / 1000.},
    {"worst_ns", h.hold_worst.item<double>() / 1000.}, {"violation_endpoints", h.hold_violations.item<int64_t>()},
    {"qualified_endpoint_count", torch::isfinite(h.endpoint_slack).sum().item<int64_t>()}, {"context_count", h.context_slack.numel()},
    {"removal", {{"wns_ns", h.removal_wns.item<double>() / 1000.}, {"tns_ns", h.removal_tns.item<double>() / 1000.},
                 {"violation_endpoints", h.removal_violations.item<int64_t>()}}}};
  if (!hold_liberty_paths.empty()) result["early_liberty_paths"] = hold_liberty_paths;
  return result;
}


namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(const Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

torch::Tensor vt_scalar(const torch::Tensor& values) {
  if (values.dim() == 1) return values;
  TORCH_CHECK(values.dim() == 2, "vt_var must be a 1D code or 2D probability tensor");
  auto codes = torch::arange(values.size(1), values.options());
  return (values * codes.unsqueeze(0)).sum(1);
}

}  // namespace

Params::Json CellModelingTimingProfile::to_json() const {
  return {
      {"enabled", enabled},
      {"calls", calls},
      {"candidate_count", candidate_count},
      {"supported_count", supported_count},
      {"unsupported_count", unsupported_count},
      {"fixed_non_sizeable_count", fixed_non_sizeable_count},
      {"invalid_main_id_count", invalid_main_id_count},
      {"forward_ms", forward_ms},
      {"scatter_ms", scatter_ms},
      {"total_ms", total_ms},
  };
}

void CellModelingTimingOwner::reset_profile() {
  const bool enabled = profile_.enabled;
  profile_ = CellModelingTimingProfile{};
  profile_.enabled = enabled;
}

CellModelingTimingOwner::CellModelingTimingOwner(std::shared_ptr<CellModeling> model,
    const torch::Tensor& pin2node_map, const torch::Tensor& inst_main_id,
    const torch::Tensor& inst_is_sizeable, const torch::Tensor& inst_size_init,
    const torch::Tensor& inst_vt_init, const torch::Tensor& lib_arc_offsets,
    bool profile_enabled)
    : model_(std::move(model)), profile_{} {
  TORCH_CHECK(model_, "CellModelingTimingOwner requires a CellModeling owner");
  TORCH_CHECK(pin2node_map.defined() && pin2node_map.dim() == 1,
      "pin2node_map must be a defined 1D tensor");
  TORCH_CHECK(inst_main_id.defined() && inst_main_id.dim() == 1,
      "inst_main_id must be a defined 1D tensor");
  if (pin2node_map.numel()) {
    TORCH_CHECK(pin2node_map.to(torch::kLong).min().item<int64_t>() >= 0
        && pin2node_map.to(torch::kLong).max().item<int64_t>() < inst_main_id.numel(),
        "pin2node_map contains an out-of-range node id");
  }
  if (inst_is_sizeable.defined()) {
    TORCH_CHECK(inst_is_sizeable.numel() == inst_main_id.numel(),
        "inst_is_sizeable length mismatch");
  }
  if (inst_size_init.defined()) {
    TORCH_CHECK(inst_size_init.numel() == inst_main_id.numel(),
        "inst_size_init length mismatch");
  }
  if (inst_vt_init.defined()) {
    TORCH_CHECK(inst_vt_init.size(0) == inst_main_id.numel(),
        "inst_vt_init row count mismatch");
  }
  profile_.enabled = profile_enabled;
  const auto device = pin2node_map.device();
  pin2node_map_ = pin2node_map.to(device).to(torch::kLong).contiguous();
  inst_main_id_ = inst_main_id.to(device).to(torch::kLong).contiguous();
  inst_is_sizeable_ = inst_is_sizeable.defined()
      ? inst_is_sizeable.to(device).to(torch::kBool).contiguous() : torch::Tensor();
  inst_size_init_ = inst_size_init.defined() ? inst_size_init.to(device).contiguous() : torch::Tensor();
  inst_vt_init_ = inst_vt_init.defined() ? inst_vt_init.to(device).contiguous() : torch::Tensor();
  lib_arc_offsets_ = lib_arc_offsets.defined() ? lib_arc_offsets.to(device).to(torch::kLong).contiguous() : torch::Tensor();
}

CellModelingTimingResult CellModelingTimingOwner::forward(const torch::Tensor& pin_ids,
    const torch::Tensor& pin_slew, const torch::Tensor& pin_net_caps,
    const torch::Tensor& lib_arc_idxs, const torch::Tensor& arc_types,
    const torch::Tensor& size_var, const torch::Tensor& vt_var) {
  TORCH_CHECK(pin_slew.defined() && pin_slew.dim() == 1 && pin_net_caps.defined()
      && pin_net_caps.dim() == 1 && lib_arc_idxs.defined() && lib_arc_idxs.dim() == 1
      && arc_types.defined() && arc_types.dim() == 1,
      "surrogate batch inputs must be defined 1D tensors");
  TORCH_CHECK(pin_slew.numel() == pin_net_caps.numel() && pin_slew.numel() == lib_arc_idxs.numel()
      && pin_slew.numel() == arc_types.numel(), "surrogate batch input length mismatch");
  TORCH_CHECK(size_var.defined() && vt_var.defined(), "surrogate size/VT state is unavailable");
  if (pin2node_map_.device() != pin_slew.device()) {
    for (auto* t : {&pin2node_map_, &inst_main_id_, &inst_is_sizeable_, &inst_size_init_, &inst_vt_init_, &lib_arc_offsets_})
      if (t->defined()) *t = t->to(pin_slew.device());
  }
  auto arc_type_values = arc_types.to(pin2node_map_.device()).to(torch::kLong).contiguous();

  const auto total_start = Clock::now();
  if (profile_.enabled) {
    ++profile_.calls;
    profile_.candidate_count += pin_slew.numel();
  }
  auto pins = pin_ids.to(pin2node_map_.device()).to(torch::kLong).contiguous();
  TORCH_CHECK(pins.numel() == pin_slew.numel(), "pin id length mismatch");
  TORCH_CHECK(!pins.numel() || (pins.min().item<int64_t>() >= 0 && pins.max().item<int64_t>() < pin2node_map_.numel()),
      "pin_ids contains an out-of-range pin id");
  auto nodes = pin2node_map_.index_select(0, pins);
  auto main_ids = inst_main_id_.index_select(0, nodes);
  auto sizeable = torch::ones_like(main_ids, main_ids.options().dtype(torch::kBool));
  if (inst_is_sizeable_.defined()) sizeable = inst_is_sizeable_.index_select(0, nodes);
  auto valid_main = main_ids >= 0;
  auto fixed = valid_main & ~sizeable;
  if (!inst_size_init_.defined() || !inst_vt_init_.defined()) fixed = torch::zeros_like(valid_main);
  auto supported_types = (arc_type_values >= 0) & (arc_type_values <= 3);
  auto valid = valid_main & (sizeable | fixed) & supported_types;
  if (profile_.enabled) {
    profile_.invalid_main_id_count += torch::count_nonzero(~valid_main).item<int64_t>();
    profile_.fixed_non_sizeable_count += torch::count_nonzero(fixed).item<int64_t>();
  }
  if (!valid.any().item<bool>()) {
    if (profile_.enabled) {
      profile_.unsupported_count += pin_slew.numel();
      profile_.total_ms += elapsed_ms(total_start);
    }
    return {valid, torch::zeros_like(pin_slew)};
  }

  auto size_values = size_var.to(pin2node_map_.device()).index_select(0, nodes);
  auto vt_values = vt_var.to(pin2node_map_.device()).index_select(0, nodes);
  if (fixed.any().item<bool>()) {
    size_values = size_values.clone();
    vt_values = vt_values.clone();
    size_values.index_put_({fixed}, inst_size_init_.index_select(0, nodes).detach().index({fixed}));
    vt_values.index_put_({fixed}, inst_vt_init_.index_select(0, nodes).detach().index({fixed}));
  }
  auto valid_indices = valid.all().item<bool>() ? torch::Tensor() : torch::nonzero(valid).squeeze(1);
  auto active_main = valid_indices.defined() ? main_ids.index_select(0, valid_indices) : main_ids;
  auto active_arc = valid_indices.defined() ? lib_arc_idxs.index_select(0, valid_indices) : lib_arc_idxs;
  auto active_types = valid_indices.defined() ? arc_type_values.index_select(0, valid_indices) : arc_type_values;
  auto active_size = valid_indices.defined() ? size_values.index_select(0, valid_indices) : size_values;
  auto active_vt = valid_indices.defined() ? vt_values.index_select(0, valid_indices) : vt_values;
  auto active_slew = valid_indices.defined() ? pin_slew.index_select(0, valid_indices) : pin_slew;
  auto active_cap = valid_indices.defined() ? pin_net_caps.index_select(0, valid_indices) : pin_net_caps;
  if (lib_arc_offsets_.defined()) {
    auto arc_ids = active_arc.to(torch::kLong);
    TORCH_CHECK(!arc_ids.numel() || (arc_ids.min().item<int64_t>() >= 0
        && arc_ids.max().item<int64_t>() < lib_arc_offsets_.numel()),
        "lib_arc_idxs contains an out-of-range arc id");
    active_arc = lib_arc_offsets_.index_select(0, arc_ids);
  }
  // CellModeling can be deliberately sparse: a fitted regression group may
  // have insufficient samples and a piecewise dataset may lack a VT/arc row.
  // Keep those rows on the original Liberty LUT path.  Calling the public
  // model for an unsupported row would return zero and silently corrupt the
  // timing result.
  auto support = model_->supports_arc_types(active_main, active_arc, active_types);
  if (!support.all().item<bool>()) {
    auto supported_local = torch::nonzero(support).squeeze(1);
    auto supported_original = valid_indices.defined()
        ? valid_indices.index_select(0, supported_local) : supported_local;
    valid = torch::zeros_like(valid);
    if (supported_original.numel()) valid.index_fill_(0, supported_original, true);
    valid_indices = supported_original;
    active_main = active_main.index_select(0, supported_local);
    active_arc = active_arc.index_select(0, supported_local);
    active_types = active_types.index_select(0, supported_local);
    active_size = active_size.index_select(0, supported_local);
    active_vt = active_vt.index_select(0, supported_local);
    active_slew = active_slew.index_select(0, supported_local);
    active_cap = active_cap.index_select(0, supported_local);
    if (!valid_indices.numel()) {
      if (profile_.enabled) {
        profile_.unsupported_count += pin_slew.numel();
        profile_.total_ms += elapsed_ms(total_start);
      }
      return {valid, torch::zeros_like(pin_slew)};
    }
  }
  auto active_vt_scalar = vt_scalar(active_vt);
  const auto model_start = Clock::now();
  auto model_values = model_->forward(active_main, active_arc, active_vt_scalar,
      active_size, active_slew, active_cap, active_types);
  if (profile_.enabled) {
    profile_.forward_ms += elapsed_ms(model_start);
    profile_.supported_count += model_values.numel();
    profile_.unsupported_count += pin_slew.numel() - model_values.numel();
  }
  auto result = torch::zeros_like(pin_slew);
  const auto scatter_start = Clock::now();
  if (valid_indices.defined()) result.index_copy_(0, valid_indices, model_values);
  else result = model_values;
  if (profile_.enabled) {
    profile_.scatter_ms += elapsed_ms(scatter_start);
    profile_.total_ms += elapsed_ms(total_start);
  }
  return {valid, result};
}


// timing_propagation.py: physical-pin LUT forward (4990-5414), cell/net AAT
// (4182-4665), cell/net/setup RAT (4667-4889), plus recovery_checks.py.
// Sparse state propagation remains in sparse_runtime.cpp. These are distinct
// exported graph contracts; no state projection is used for the scalar path.
namespace {

torch::Tensor unique(const torch::Tensor& tensor) {
  return std::get<0>(torch::_unique2(tensor.flatten(), true, false, false));
}

TimingPair qualify(const TimingPair& values, const torch::Tensor& valid) {
  if (!valid.defined()) return values;
  return {torch::where(valid.select(1, 0), values[0], torch::full_like(values[0], INFINITY)),
          torch::where(valid.select(1, 1), values[1], torch::full_like(values[1], INFINITY))};
}

}  // namespace

namespace {

ScalarTimingData scalar_inputs(TimingPropagation& timing, const PlaceDataCollection& data) {
  ScalarTimingData result;
  auto value = [&](const torch::Tensor& t) { return t.to(timing.device); };
  result.input_delays = {value(data.timing.inrdelays), value(data.timing.infdelays)};
  result.input_slew = {value(data.timing.inrtrans), value(data.timing.inftrans)};
  result.clock_slew = {value(data.timing.clk_pin_rtran), value(data.timing.clk_pin_ftran)};
  result.endpoint_required = {data.endpoints_rRAT.to(timing.device, timing.dtype), data.endpoints_fRAT.to(timing.device, timing.dtype)};
  result.backend_endpoint_slew = {data.backend_endpoint_rSlew.to(timing.device, timing.dtype), data.backend_endpoint_fSlew.to(timing.device, timing.dtype)};
  result.start_points = value(data.timing.start_points); result.end_points = value(data.timing.end_points); result.clock_pins = value(data.timing.clock_pins);
  result.net_arcs = value(data.timing.net_flat_arcs); result.net_arcs_start = value(data.timing.net_flat_arcs_start);
  result.net_driver = value(data.timing.net2driver_pin_map); result.constraints = value(data.timing.endpoints_constraint_arcs);
  result.constraint_valid = value(data.timing.endpoints_constraint_max_valid); result.check_valid = value(data.timing.endpoints_timing_check_max_valid);
  result.ff_ids = value(data.timing.FF_ids);
  result.flat_pin_to_graph = value(data.timing.flat_pin_to_graph);
  result.flat_pin_to_graph_reverse = value(data.timing.flat_pin_to_graph_reverse);
  return result;
}

}  // namespace

ScalarTimingRuntime::ScalarTimingRuntime(TimingPropagation& timing, const PlaceDataCollection& data)
    : ScalarTimingRuntime(timing, scalar_inputs(timing, data)) {}

ScalarTimingRuntime::ScalarTimingRuntime(TimingPropagation& timing, ScalarTimingData data)
    : timing_(timing), data_(std::move(data)) {}

TimingLanes ScalarTimingRuntime::aggregate(const torch::Tensor& outputs, const TimingLanes& pins,
    const TimingLanes& updates, bool native_lanes) const {
  if (native_lanes && timing_.timing_aggregation_mode != "avesmooth") {
    return timing_lanes_native(outputs, pins, updates, timing_.timing_aggregation_mode == "smooth", timing_.timing_aggregation_tau_ps);
  }
  TimingLanes result;
  for (int i = 0; i < 2; ++i) result[i] = scatter_timing_max(pins[i], outputs, updates[i], true,
    timing_.timing_aggregation_mode, timing_.timing_aggregation_tau_ps);
  for (int i = 2; i < 4; ++i) {
    result[i] = native_lanes ? scatter_slew_max(pins[i], outputs, updates[i])
      : torch::scatter_reduce(pins[i], 0, outputs.to(torch::kLong), updates[i], "amax", true);
  }
  return result;
}

TimingLanes ScalarTimingRuntime::calculate_clk2q_aat(const TimingLanes& pins, const TimingPair& caps) {
  const auto& starts = timing_.flat_inst_arcs_by_level_start;
  const int64_t start = starts[0].item<int64_t>(), end = starts[1].item<int64_t>();
  auto arcs = timing_.flat_inst_arcs_by_level.slice(0, start, end);
  const auto in = arcs.select(1, 0), out = arcs.select(1, 1), cells = arcs.select(1, 2), rows = arcs.select(1, 3);
  const auto sense = arcs.select(1, 4), type = arcs.select(1, 5);
  auto rs = data_.clock_slew[0].index({in}), fs = data_.clock_slew[1].index({in});
  auto aat_r = torch::zeros({arcs.size(0)}, pins[0].options());
  auto aat_f = torch::zeros({arcs.size(0)}, pins[0].options());
  if (auto* clk = timing_.star_clock_override; clk && clk->clk_pins.defined() && clk->clk_pins.numel() > 0) {
    const auto leaf = clk->leaf_row_mask.to(in.device(), torch::kBool).index({in});
    const auto delta_r = (clk->clk_r_aat.to(pins[0].device(), pins[0].scalar_type())
                          - clk->base_r_aat.to(pins[0].device(), pins[0].scalar_type())).index({in});
    const auto delta_f = (clk->clk_f_aat.to(pins[0].device(), pins[0].scalar_type())
                          - clk->base_f_aat.to(pins[0].device(), pins[0].scalar_type())).index({in});
    aat_r = torch::where(leaf, delta_r, aat_r);
    aat_f = torch::where(leaf, delta_f, aat_f);
    rs = torch::where(leaf, clk->clk_r_slew.detach().to(rs.device(), rs.scalar_type()).index({in}), rs);
    fs = torch::where(leaf, clk->clk_f_slew.detach().to(fs.device(), fs.scalar_type()).index({in}), fs);
  }
  const bool use_surrogate = timing_.clk2q_cell_modeling_active && timing_.cell_modeling_timing_owner
      && timing_.surrogate_size_var_getter && timing_.surrogate_vt_var_getter;
  if (timing_.active_discrete_action_context) {
    return apply_action_clk2q_aat(timing_, arcs, start, end, pins, {aat_r, aat_f, rs, fs}, caps, data_.clock_pins,
                                  use_surrogate);
  }
  const auto rc = caps[0].index({out}), fc = caps[1].index({out});
  auto raat = torch::full({arcs.size(0)}, -INFINITY, pins[0].options()), faat = torch::full_like(raat, -INFINITY);
  auto rtran = torch::zeros_like(raat), ftran = torch::zeros_like(raat);
  const auto pos = sense == 1, neg = sense == -1, non = ~(pos | neg);
  const auto rising = (type == 1) | (type == 0), falling = (type == -1) | (type == 0);
  const auto& info = timing_.arcs_info;
  torch::Tensor size_var, vt_var;
  if (use_surrogate) {
    size_var = timing_.surrogate_size_var_getter();
    vt_var = timing_.surrogate_vt_var_getter();
  }
  auto query = [&](const torch::Tensor& mask, const torch::Tensor& slew, const torch::Tensor& cap,
                   const LutsInfo& lut, int64_t arc_type) {
    auto local_cells = cells.index({mask}), local_slew = slew.index({mask}), local_cap = cap.index({mask});
    auto local_rows = rows.index({mask});
    auto value = timing_.lut_entry_vectorized(local_cells, local_slew, local_cap, local_rows, lut);
    if (use_surrogate && local_rows.numel()) {
      auto local_pins = out.index({mask});
      auto local_types = torch::full({local_rows.numel()}, arc_type, local_rows.options().dtype(torch::kLong));
      auto surrogate = timing_.cell_modeling_timing_owner->forward(
          local_pins, local_slew, local_cap, local_rows, local_types, size_var, vt_var);
      if (surrogate.valid_mask.defined() && surrogate.valid_mask.any().item<bool>()) {
        value = torch::where(surrogate.valid_mask, surrogate.values, value);
      }
    }
    return value;
  };
  auto update = [&](const torch::Tensor& mask, bool input_rise, bool output_rise) {
    if (!mask.any().item<bool>()) return;
    auto delay = query(mask, input_rise ? rs : fs, output_rise ? rc : fc,
      output_rise ? info.r_delay_luts : info.f_delay_luts, output_rise ? 1 : 0);
    auto slew = query(mask, input_rise ? rs : fs, output_rise ? rc : fc,
      output_rise ? info.r_trans_luts : info.f_trans_luts, output_rise ? 3 : 2);
    auto launch_at = (input_rise ? aat_r : aat_f).index({mask});
    (output_rise ? raat : faat).index_put_({mask}, launch_at + delay);
    (output_rise ? rtran : ftran).index_put_({mask}, slew);
  };
  if (pos.any().item<bool>()) { update(pos & rising, true, true); update(pos & falling, false, false); }
  if (neg.any().item<bool>()) { update(neg & rising, true, false); update(neg & falling, false, true); }
  if (non.any().item<bool>()) {
    auto rr = torch::full_like(raat, -INFINITY), rf = torch::full_like(raat, -INFINITY);
    auto fr = torch::full_like(raat, -INFINITY), ff = torch::full_like(raat, -INFINITY);
    auto rr_s = torch::full_like(raat, -INFINITY), rf_s = torch::full_like(raat, -INFINITY);
    auto fr_s = torch::full_like(raat, -INFINITY), ff_s = torch::full_like(raat, -INFINITY);
    const auto re = non & rising, fe = non & falling;
    if (re.any().item<bool>()) {
      auto delay_rr = query(re, rs, rc, info.r_delay_luts, 1);
      auto delay_rf = query(re, rs, fc, info.f_delay_luts, 0);
      auto launch_r = aat_r.index({re});
      rr.index_put_({re}, launch_r + delay_rr); rf.index_put_({re}, launch_r + delay_rf);
      rr_s.index_put_({re}, query(re, rs, rc, info.r_trans_luts, 3));
      rf_s.index_put_({re}, query(re, rs, fc, info.f_trans_luts, 2));
    }
    if (fe.any().item<bool>()) {
      auto delay_fr = query(fe, fs, rc, info.r_delay_luts, 1);
      auto delay_ff = query(fe, fs, fc, info.f_delay_luts, 0);
      auto launch_f = aat_f.index({fe});
      fr.index_put_({fe}, launch_f + delay_fr); ff.index_put_({fe}, launch_f + delay_ff);
      fr_s.index_put_({fe}, query(fe, fs, rc, info.r_trans_luts, 3));
      ff_s.index_put_({fe}, query(fe, fs, fc, info.f_trans_luts, 2));
    }
    raat.index_put_({non}, smooth_max(rr.index({non}), fr.index({non})));
    faat.index_put_({non}, smooth_max(rf.index({non}), ff.index({non})));
    auto rt_merged = smooth_max(rr_s.index({non}), fr_s.index({non}));
    rtran.index_put_({non}, torch::where(torch::isfinite(rt_merged), rt_merged, torch::zeros_like(rt_merged)));
    auto ft_merged = smooth_max(rf_s.index({non}), ff_s.index({non}));
    ftran.index_put_({non}, torch::where(torch::isfinite(ft_merged), ft_merged, torch::zeros_like(ft_merged)));
  }
  return {scatter_timing_max(pins[0], out, raat, false, timing_.timing_aggregation_mode, timing_.timing_aggregation_tau_ps),
          scatter_timing_max(pins[1], out, faat, false, timing_.timing_aggregation_mode, timing_.timing_aggregation_tau_ps),
          scatter_slew_max(pins[2], out, rtran, false), scatter_slew_max(pins[3], out, ftran, false)};
}

std::pair<TimingLanes, TimingLanes> ScalarTimingRuntime::calculate_cell_aat(const torch::Tensor& arcs,
    const TimingLanes& pins, const TimingPair& caps, bool need_delays) {
  const auto tables = cell_lut_tables(timing_.arcs_info);
  const bool native = !timing_.cell_modeling_active
      && timing_.use_lut_2d_native_op_for_tensor(pins[0]) && tables.has_value();
  torch::Tensor updates;
  if (native) {
    updates = cell_aat_native(arcs, {pins[0], pins[1], pins[2], pins[3], caps[0].slice(0, 0, timing_.num_pins),
      caps[1].slice(0, 0, timing_.num_pins)}, *tables, SMOOTH_MAX_ENABLED && !force_hard_pairwise_max_enabled(), SMOOTH_MAX_ALPHA);
  } else {
    updates = query_cell_aat_updates(timing_, arcs, pins, caps, need_delays);
  }
  TimingLanes lanes{updates.select(1, 0), updates.select(1, 1), updates.select(1, 2), updates.select(1, 3)}, delays;
  if (need_delays) for (int i = 0; i < 4; ++i) delays[i] = updates.select(1, i + 4);
  return {aggregate(arcs.select(1, 1), pins, lanes, native), delays};
}

TimingLanes ScalarTimingRuntime::calculate_net_aat(const torch::Tensor& nets, const TimingLanes& pins,
    const TimingPair& delays, const TimingPair& impulses) {
  auto starts = data_.net_arcs_start.index({nets}), ends = data_.net_arcs_start.index({nets + 1});
  auto counts = ends - starts;
  if (!counts.numel()) return pins;
  auto packed = counts.cumsum(0) - counts;
  auto indices = torch::repeat_interleave(starts - packed, counts);
  indices = indices + torch::arange(indices.numel(), pins[0].options().dtype(torch::kLong));
  auto arcs = data_.net_arcs.index({indices});
  const auto n = timing_.num_pins;
  auto updates = net_aat_native(arcs, {pins[0], pins[1], pins[2], pins[3], delays[0].slice(0, 0, n),
    delays[1].slice(0, 0, n), impulses[0].slice(0, 0, n), impulses[1].slice(0, 0, n)}, SLEW_SQRT_EPS);
  return aggregate(arcs.select(1, 1), pins, updates, true);
}

TimingPair ScalarTimingRuntime::calculate_setup_rat(TimingPair required, const TimingPair& slew) {
  if (timing_.critical_path_snapshot_requested_) constraint_pins_ = torch::Tensor();
  if (!data_.constraints.numel()) return required;
  const auto in = data_.constraints.select(1, 0), out = data_.constraints.select(1, 1), cells = data_.constraints.select(1, 2);
  const auto rows = data_.constraints.select(1, 3), sense = data_.constraints.select(1, 4);
  auto cr = data_.clock_slew[0].index({in}), cf = data_.clock_slew[1].index({in});
  auto delta_r = torch::zeros({in.numel()}, required[0].options());
  auto delta_f = torch::zeros({in.numel()}, required[0].options());
  if (auto* clk = timing_.star_clock_override; clk && clk->clk_pins.defined() && clk->clk_pins.numel() > 0) {
    const auto leaf = clk->leaf_row_mask.to(in.device(), torch::kBool).index({in});
    const auto dr = (clk->clk_r_aat.to(required[0].device(), required[0].scalar_type())
                     - clk->base_r_aat.to(required[0].device(), required[0].scalar_type())).index({in});
    const auto df = (clk->clk_f_aat.to(required[0].device(), required[0].scalar_type())
                     - clk->base_f_aat.to(required[0].device(), required[0].scalar_type())).index({in});
    delta_r = torch::where(leaf, dr, delta_r);
    delta_f = torch::where(leaf, df, delta_f);
    cr = torch::where(leaf, clk->clk_r_slew.detach().to(cr.device(), cr.scalar_type()).index({in}), cr);
    cf = torch::where(leaf, clk->clk_f_slew.detach().to(cf.device(), cf.scalar_type()).index({in}), cf);
  }
  auto rs = slew[0].index({out}), fs = slew[1].index({out});
  const auto& info = timing_.arcs_info;
  auto rr = timing_.lut_entry_vectorized(cells, cr, rs, rows, info.r_delay_luts) - delta_r;
  auto ff = timing_.lut_entry_vectorized(cells, cf, fs, rows, info.f_delay_luts) - delta_f;
  auto fr = timing_.lut_entry_vectorized(cells, cf, rs, rows, info.r_delay_luts) - delta_f;
  auto rf = timing_.lut_entry_vectorized(cells, cr, fs, rows, info.f_delay_luts) - delta_r;
  auto non_r = smooth_max(rr, fr), non_f = smooth_max(ff, rf);
  auto r_check = torch::where(sense == 1, rr, torch::where(sense == -1, fr, non_r));
  auto f_check = torch::where(sense == 1, ff, torch::where(sense == -1, rf, non_f));
  auto candidates = qualify({required[0].index({out}) - r_check, required[1].index({out}) - f_check}, data_.constraint_valid);
  if (timing_.critical_path_snapshot_requested_) {
    auto valid = data_.constraint_valid.defined() ? data_.constraint_valid.any(1) : torch::ones_like(out, out.options().dtype(torch::kBool));
    constraint_pins_ = out.index({valid}).detach();
    constraint_test_ids_ = torch::arange(out.numel(), out.options().dtype(torch::kLong)).index({valid});
    constraint_required_ = {candidates[0].index({valid}).detach(), candidates[1].index({valid}).detach()};
  }
  for (int i = 0; i < 2; ++i) required[i] = scatter_timing_min(required[i], out, candidates[i], true,
    timing_.timing_aggregation_mode, timing_.timing_aggregation_tau_ps);
  return required;
}

TimingPair ScalarTimingRuntime::calculate_recovery_rat(TimingPair required, const TimingPair& slew) {
  const auto& arcs = timing_.endpoints_timing_check_arcs;
  if (!arcs.numel() || arcs.dim() != 2 || arcs.size(1) <= 6) return required;
  auto recovery = arcs.select(1, 6) == 3;
  if (data_.check_valid.defined()) recovery = recovery & data_.check_valid.any(1);
  if (!recovery.any().item<bool>()) return required;
  if (timing_.timing_metric_scope == "setup_plus_recovery") {
    for (const auto& value : data_.backend_endpoint_slew) TORCH_CHECK(value.dim() == 1 && value.numel() == data_.end_points.numel(),
      "setup_plus_recovery requires one native rise/fall slew per end_point");
  }
  auto rows = arcs.index({recovery});
  auto clocks = rows.select(1, 0).to(torch::kLong), pins = rows.select(1, 1).to(torch::kLong);
  auto cells = rows.select(1, 2).to(torch::kLong), lib_arcs = rows.select(1, 3).to(torch::kLong);
  auto type = rows.select(1, 5);
  auto cr = torch::zeros({timing_.num_pins}, slew[0].options()), cf = torch::zeros_like(cr);
  cr.index_put_({data_.clock_pins.to(torch::kLong)}, data_.clock_slew[0]);
  cf.index_put_({data_.clock_pins.to(torch::kLong)}, data_.clock_slew[1]);
  auto clock_r = torch::where(type < 0, cf.index({clocks}), cr.index({clocks}));
  auto clock_f = torch::where(type < 0, cf.index({clocks}), cr.index({clocks}));
  TimingPair native{slew[0].index({pins}), slew[1].index({pins})};
  if (timing_.timing_metric_scope == "setup_plus_recovery") {
    auto nr = torch::zeros({timing_.num_pins}, slew[0].options()), nf = torch::zeros_like(nr);
    nr.index_put_({data_.end_points.to(torch::kLong)}, data_.backend_endpoint_slew[0]);
    nf.index_put_({data_.end_points.to(torch::kLong)}, data_.backend_endpoint_slew[1]);
    native = {nr.index({pins}), nf.index({pins})};
  }
  const auto& info = timing_.arcs_info;
  auto nr = timing_.lut_entry_vectorized(cells, clock_r, native[0], lib_arcs, info.r_check_luts);
  auto nf = timing_.lut_entry_vectorized(cells, clock_f, native[1], lib_arcs, info.f_check_luts);
  auto capture_r = required[0].index({pins}) + nr, capture_f = required[1].index({pins}) + nf;
  // action_check_values evaluates both tables before selecting the requested
  // edge, including in the fixed-master branch.
  auto rr = timing_.lut_entry_vectorized(cells, clock_r, slew[0].index({pins}), lib_arcs, info.r_check_luts);
  auto rf = timing_.lut_entry_vectorized(cells, clock_r, slew[0].index({pins}), lib_arcs, info.f_check_luts);
  auto fr = timing_.lut_entry_vectorized(cells, clock_f, slew[1].index({pins}), lib_arcs, info.r_check_luts);
  auto ff = timing_.lut_entry_vectorized(cells, clock_f, slew[1].index({pins}), lib_arcs, info.f_check_luts);
  auto live_r = torch::where(torch::zeros_like(pins) == 0, rr, rf);
  auto live_f = torch::where(torch::ones_like(pins) == 0, fr, ff);
  TimingPair candidates{capture_r - live_r, capture_f - live_f};
  auto valid = data_.check_valid.defined() ? data_.check_valid.index({recovery})
    : torch::ones({rows.size(0), 2}, rows.options().dtype(torch::kBool));
  for (int i = 0; i < 2; ++i) {
    auto mask = valid.select(1, i);
    required[i] = scatter_timing_min(required[i], pins.index({mask}), candidates[i].index({mask}), false,
      timing_.timing_aggregation_mode, timing_.timing_aggregation_tau_ps);
  }
  return required;
}

TimingPair ScalarTimingRuntime::calculate_cell_rat(const torch::Tensor& arcs, const TimingPair& required,
    const TimingLanes& delays) {
  const auto in = arcs.select(1, 0), out = arcs.select(1, 1), sense = arcs.select(1, 4);
  auto r = torch::full_like(delays[0], INFINITY), f = torch::full_like(r, INFINITY);
  const auto pos = sense == 1, neg = sense == -1, non = ~(pos | neg);
  if (pos.any().item<bool>()) {
    r.index_put_({pos}, required[0].index({out.index({pos})}) - delays[0].index({pos}));
    f.index_put_({pos}, required[1].index({out.index({pos})}) - delays[3].index({pos}));
  }
  if (neg.any().item<bool>()) {
    r.index_put_({neg}, required[1].index({out.index({neg})}) - delays[2].index({neg}));
    f.index_put_({neg}, required[0].index({out.index({neg})}) - delays[1].index({neg}));
  }
  if (non.any().item<bool>()) {
    auto outputs = out.index({non});
    r.index_put_({non}, torch::minimum(required[0].index({outputs}) - delays[0].index({non}),
      required[1].index({outputs}) - delays[2].index({non})));
    f.index_put_({non}, torch::minimum(required[0].index({outputs}) - delays[1].index({non}),
      required[1].index({outputs}) - delays[3].index({non})));
  }
  return {scatter_timing_min(required[0], in, r, true, timing_.timing_aggregation_mode, timing_.timing_aggregation_tau_ps),
          scatter_timing_min(required[1], in, f, true, timing_.timing_aggregation_mode, timing_.timing_aggregation_tau_ps)};
}

TimingPair ScalarTimingRuntime::calculate_net_rat(const torch::Tensor& endpoints, const TimingPair& required,
    const TimingPair& delays) {
  auto nets = timing_.pin_net.index({endpoints});
  auto drivers = data_.net_driver.index({nets}), mask = drivers != -1;
  auto pins = endpoints.index({mask}); drivers = drivers.index({mask});
  TimingPair result;
  for (int i = 0; i < 2; ++i) {
    auto updates = required[i].index({pins}) - delays[i].index({pins});
    result[i] = scatter_timing_min(required[i], drivers, updates, true, timing_.timing_aggregation_mode, timing_.timing_aggregation_tau_ps);
  }
  return result;
}

torch::Tensor ScalarTimingRuntime::timing_metric_endpoint_mask() const {
  auto mask = torch::ones({data_.end_points.numel()}, data_.end_points.options().dtype(torch::kBool));
  if (timing_.timing_metric_scope == "setup_plus_recovery") return mask;
  const auto& checks = timing_.endpoints_timing_check_arcs;
  if (!checks.numel() || checks.dim() != 2 || checks.size(1) <= 6) return mask;
  auto recovery = checks.select(1, 6) == 3;
  if (data_.check_valid.defined()) recovery = recovery & data_.check_valid.any(1);
  auto recovery_pins = unique(checks.index({recovery, 1}).to(torch::kLong));
  if (!recovery_pins.numel()) return mask;
  auto setup_pins = unique(checks.index({checks.select(1, 6) == 1, 1}).to(torch::kLong));
  if (data_.constraints.numel() && data_.constraints.dim() == 2 && data_.constraints.size(1) > 1) {
    setup_pins = unique(torch::cat({setup_pins, data_.constraints.select(1, 1).to(torch::kLong)}));
  }
  auto endpoints = data_.end_points.to(torch::kLong);
  return ~(torch::isin(endpoints, recovery_pins) & ~torch::isin(endpoints, setup_pins));
}

void ScalarTimingRuntime::validate_runtime_indices() const {
  auto check = [](const char* name, const torch::Tensor& values, int64_t upper) {
    if (!values.defined() || !values.numel() || upper <= 0) return;
    const auto low = values.detach().min().item<int64_t>(), high = values.detach().max().item<int64_t>();
    TORCH_CHECK(low >= 0 && high < upper, "TimingPropagation invalid index range for ", name,
      ": min=", low, ", max=", high, ", upper_bound=", upper);
  };
  const auto n = timing_.num_pins;
  check("start_points", data_.start_points, n); check("end_points", data_.end_points, n);
  check("clock_pins", data_.clock_pins, n); check("FF_ids", data_.ff_ids, n);
  check("pin_net", timing_.pin_net, data_.net_driver.numel());
  check("net2driver_pin_map", data_.net_driver.index({data_.net_driver != -1}), n);
  check("flat_pin_to_graph", data_.flat_pin_to_graph, n);
  check("flat_pin_to_graph_reverse", data_.flat_pin_to_graph_reverse, n);
  if (data_.constraints.numel()) check("endpoints_constraint_arcs.pin_cols", data_.constraints.slice(1, 0, 2), n);
  if (timing_.flat_inst_arcs_by_level.numel()) check("flat_inst_arcs_by_level.pin_cols", timing_.flat_inst_arcs_by_level.slice(1, 0, 2), n);
}

TimingMetrics ScalarTimingRuntime::forward(const TimingPair& delays, const TimingPair& impulses, const TimingPair& caps) {
  validate_runtime_indices();
  auto& t = timing_;
  const auto options = delays[0].options();
  TimingLanes pins{torch::full({t.num_pins}, -2e8, options), torch::full({t.num_pins}, -2e8, options),
                   torch::zeros({t.num_pins}, options), torch::zeros({t.num_pins}, options)};
  TimingPair required{torch::full({t.num_pins}, 2e8, options), torch::full({t.num_pins}, 2e8, options)};
  for (int i = 0; i < 2; ++i) {
    required[i].index_put_({data_.end_points}, data_.endpoint_required[i]);
    pins[i].index_put_({data_.start_points}, data_.input_delays[i]);
    pins[i+2].index_put_({data_.start_points}, data_.input_slew[i]);
  }
  const bool full_rat = !t.production_fast_loop;
  const bool need_delays = full_rat || t.critical_path_snapshot_requested_;
  TimingLanes cell_delays;
  if (need_delays) for (auto& value : cell_delays) value = torch::zeros({t.flat_inst_arcs_by_level.size(0)}, options);
  pins = calculate_clk2q_aat(pins, caps);
  pins = calculate_net_aat(unique(t.pin_net.index({data_.start_points})), pins, delays, impulses);
  auto offsets = t.flat_inst_arcs_by_level_start, working_arcs = t.flat_inst_arcs_by_level;
  auto working_indices = torch::arange(working_arcs.size(0), working_arcs.options().dtype(torch::kLong));
  const bool pruning_active = t.critical_endpoint_pruning_mode == "dynamic" && bool(t.last_traversal_pruning_result);
  if (pruning_active) {
    const auto& pruned = *t.last_traversal_pruning_result;
    working_indices = pruned.kept_flat_arc_indices.to(t.device, torch::kLong);
    offsets = pruned.kept_level_offsets.to(t.device, torch::kLong);
    working_arcs = working_arcs.index_select(0, working_indices);
  }
  for (int64_t level = 1; level < offsets.numel() - 1; ++level) {
    const auto start = offsets[level].item<int64_t>(), end = offsets[level+1].item<int64_t>();
    if (start >= end) continue;
    auto arcs = working_arcs.slice(0, start, end);
    auto [lanes, arc_delays] = calculate_cell_aat(arcs, pins, caps, need_delays);
    pins = std::move(lanes);
    if (need_delays) {
      auto rows = working_indices.slice(0, start, end);
      for (int i = 0; i < 4; ++i) cell_delays[i].scatter_(0, rows, arc_delays[i]);
    }
    pins = calculate_net_aat(unique(t.pin_net.index({arcs.select(1, 1)})), pins, delays, impulses);
  }
  t.virtual_buffer_drv = {};
  required = calculate_setup_rat(required, {pins[2], pins[3]});
  required = calculate_recovery_rat(required, {pins[2], pins[3]});
  required = calculate_net_rat(data_.end_points, required, delays);
  t.last_fast_loop_skipped_full_rat = !full_rat;
  if (full_rat) for (int64_t level = offsets.numel() - 2; level >= 1; --level) {
    const auto start = offsets[level].item<int64_t>(), end = offsets[level+1].item<int64_t>();
    if (start >= end) continue;
    auto arcs = working_arcs.slice(0, start, end);
    TimingLanes local;
    for (int i = 0; i < 4; ++i) local[i] = pruning_active ? cell_delays[i].index({working_indices.slice(0, start, end)}) : cell_delays[i].slice(0, start, end);
    required = calculate_cell_rat(arcs, required, local);
    required = calculate_net_rat(unique(arcs.select(1, 0)), required, delays);
  }
  TimingPair slacks{required[0] - pins[0], required[1] - pins[1]};
  const auto mask = timing_metric_endpoint_mask();
  auto endpoints = data_.end_points.index({mask});
  auto endpoint_slacks = qualify({slacks[0].index({endpoints}), slacks[1].index({endpoints})},
    t.endpoint_max_valid_by_pin.index({endpoints.to(torch::kLong)}));
  torch::Tensor slack;
  if (t.timing_aggregation_mode == "smooth") {
    slack = -t.timing_aggregation_tau_ps * torch::logsumexp(torch::stack({-endpoint_slacks[0] / t.timing_aggregation_tau_ps,
      -endpoint_slacks[1] / t.timing_aggregation_tau_ps}, 0), 0);
  } else {
    slack = torch::minimum(endpoint_slacks[0], endpoint_slacks[1]);
  }
  if (auto* star = t.star_snapshot_adjoint; star && endpoint_slacks[0].numel() > 0) {
    const double tau = star->forward_tau;
    const auto soft_slack = -tau * torch::logsumexp(
        torch::stack({-endpoint_slacks[0] / tau, -endpoint_slacks[1] / tau}, 0), 0);
    const auto eff_soft_slack = t.timing_setup_margin_ps > 0.0
        ? (soft_slack - t.timing_setup_margin_ps) : soft_slack;
    star->soft_tns = star->compute_soft_tns(eff_soft_slack);
  }
  t.last_endpoint_slack_tensor = slack;
  t.last_endpoint_ids_tensor = endpoints.detach().clone();
  t.update_critical_endpoint_pruning_state(t.timing_forward_count);
  t.refresh_traversal_pruning_state(t.timing_forward_count);
  ++t.timing_forward_count;
  auto zero = caps[0].sum() * 0.;
  TimingMetrics result{zero, zero, zero, 0};
  if (slack.numel()) {
    auto negative = slack.clamp_max(0);
    auto worst = slack.min();
    result = {negative.min() + zero, negative.sum() + zero, torch::where(torch::isfinite(worst), worst, zero), 0};
  }
  auto physical_slack = torch::minimum(slacks[0], slacks[1]);
  if (t.critical_path_snapshot_requested_) capture_critical_path_snapshot(pins, required, delays, cell_delays);
  t.store_forward_state({pins[0], pins[1]}, required, {pins[2], pins[3]}, caps, delays, impulses,
    torch::stack({slacks[0], slacks[1]}, 1), cell_delays, physical_slack);
  return result;
}


// timing_propagation.py: physical-pin packed snapshot, setup rows and recovery.
namespace {
torch::Tensor unique_values(const torch::Tensor& value) { return std::get<0>(torch::_unique2(value, true, false, false)); }
}  // namespace

void ScalarTimingRuntime::capture_critical_path_snapshot(const TimingLanes& pins, const TimingPair& required,
    const TimingPair& net_delays, const TimingLanes& cell_delays) {
  auto& t = timing_;
  TORCH_CHECK(!t.critical_path_snapshot_, "critical path snapshot was captured more than once");
  for (const auto& delay : cell_delays) TORCH_CHECK(delay.defined(), "critical path snapshot requires cell arc delay tensors");
  auto endpoints = data_.end_points.to(torch::kLong);
  endpoints = endpoints.index({t.endpoint_max_valid_by_pin.index({endpoints}).any(1)});
  auto tests = torch::full_like(endpoints, -1), test_pins = endpoints;
  TimingPair slack;
  if (!constraint_pins_.defined()) {
    slack = {required[0].index({endpoints}) - pins[0].index({endpoints}), required[1].index({endpoints}) - pins[1].index({endpoints})};
  } else {
    auto check_pins = t.endpoints_timing_check_arcs.numel() ? t.endpoints_timing_check_arcs.select(1, 1).to(torch::kLong) : constraint_pins_;
    auto fallback = endpoints.index({~torch::isin(endpoints, check_pins)});
    test_pins = torch::cat({constraint_pins_.to(torch::kLong), fallback});
    tests = torch::cat({constraint_test_ids_, torch::full_like(fallback, -1)});
    for (int i = 0; i < 2; ++i) slack[i] = torch::cat({constraint_required_[i] - pins[i].index({constraint_pins_}),
      required[i].index({fallback}) - pins[i].index({fallback})});
  }
  auto qualify = [&](TimingPair values, const torch::Tensor& ids) {
    auto valid = t.endpoint_max_valid_by_pin.index({ids});
    for (int i = 0; i < 2; ++i) values[i] = torch::where(valid.select(1, i), values[i], torch::full_like(values[i], INFINITY));
    return values;
  };
  slack = qualify(slack, test_pins);
  auto recovery_pins = torch::empty({0}, endpoints.options());
  const auto& checks = t.endpoints_timing_check_arcs;
  if (checks.numel() && checks.dim() == 2 && checks.size(1) > 6) {
    auto recovery = checks.select(1, 6) == 3;
    if (data_.check_valid.defined()) recovery = recovery & data_.check_valid.any(1);
    recovery_pins = unique_values(checks.index({recovery, 1}).to(endpoints.scalar_type()));
    recovery_pins = recovery_pins.index({torch::isin(recovery_pins, endpoints) & ~torch::isin(recovery_pins, test_pins)});
  }
  TimingPair recovery_slack;
  for (int i = 0; i < 2; ++i) recovery_slack[i] = required[i].index({recovery_pins}) - pins[i].index({recovery_pins});
  recovery_slack = qualify(recovery_slack, recovery_pins);
  if (recovery_pins.numel()) {
    auto rising = recovery_slack[0] <= recovery_slack[1];
    auto inactive = torch::full_like(recovery_slack[0], INFINITY);
    recovery_slack = {torch::where(rising, recovery_slack[0], inactive), torch::where(rising, inactive, recovery_slack[1])};
  }
  std::vector<torch::Tensor> parts{pins[0], pins[1], slack[0], slack[1], recovery_slack[0], recovery_slack[1],
    net_delays[0].slice(0, 0, t.num_pins), net_delays[1].slice(0, 0, t.num_pins),
    cell_delays[0], cell_delays[1], cell_delays[2], cell_delays[3]};
  auto started = std::chrono::steady_clock::now();
  std::vector<torch::Tensor> detached;
  for (const auto& part : parts) detached.push_back(part.detach().reshape({-1}));
  ScalarTimingSnapshot snapshot;
  snapshot.packed = torch::cat(detached).cpu().contiguous();
  snapshot.transfer_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  snapshot.endpoint_pins = test_pins.detach().cpu().to(torch::kInt32).contiguous();
  snapshot.endpoint_test_ids = tests.detach().cpu().to(torch::kLong).contiguous();
  snapshot.recovery_endpoint_pins = recovery_pins.detach().cpu().to(torch::kInt32).contiguous();
  snapshot.topology_epoch = t.critical_path_topology_epoch; snapshot.aggregation_mode = t.timing_aggregation_mode;
  snapshot.bytes = snapshot.packed.numel() * snapshot.packed.element_size();
  std::array<torch::Tensor*, 12> fields{&snapshot.arrivals[0], &snapshot.arrivals[1], &snapshot.endpoint_slack[0], &snapshot.endpoint_slack[1],
    &snapshot.recovery_slack[0], &snapshot.recovery_slack[1], &snapshot.net_delays[0], &snapshot.net_delays[1],
    &snapshot.cell_delays[0], &snapshot.cell_delays[1], &snapshot.cell_delays[2], &snapshot.cell_delays[3]};
  int64_t offset = 0;
  for (size_t i = 0; i < fields.size(); ++i) {
    *fields[i] = snapshot.packed.narrow(0, offset, parts[i].numel()); offset += parts[i].numel();
  }
  t.critical_path_snapshot_ = std::move(snapshot);
}

}  // namespace ecc_placeopt::ops
