// Native timing primitives of ops/timing_propagation: scatter_groups.py,
// hard/smooth_scatter_native.py, timing_lanes_native.py, net/cell_aat_native.py,
// lut_entry_2d_op.py, lut_entry_indexed.py and cell_aat_queries.py.
//
// Port of scatter_groups.py. Python tensor attributes become a thread-local
// registry with weak root-view owners; cached groups cannot retain topology.

#include <ecc_placeopt/ops/timing_propagation/timing_native.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include "timing_propagation/src/timing_cpu_bindings.h"
#include <ecc_placeopt/device_dispatch.h>
#include <ecc_placeopt/ops/timing_propagation/cuda_native.h>

#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <unordered_map>

namespace ecc_placeopt::ops {
namespace {

using Key = std::tuple<int64_t, std::vector<int64_t>, std::vector<int64_t>, torch::ScalarType, int64_t>;
struct GroupCache {
  GroupCache(const at::TensorBase& tensor, uint32_t version) : owner(tensor.getIntrusivePtr()), version(version) {}
  c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl> owner;
  uint32_t version;
  std::map<Key, ScatterGroups> views;
};
thread_local std::unordered_map<c10::TensorImpl*, std::unique_ptr<GroupCache>> caches;

ScatterGroups build(const torch::Tensor& input, int64_t destinations) {
  auto index = input.to(torch::kLong).contiguous();
  auto order = torch::argsort(index, true, -1, false);
  auto counts = torch::bincount(index, {}, destinations);
  return {order, torch::cat({torch::zeros({1}, counts.options()), counts.cumsum(0)})};
}

}  // namespace

ScatterGroups scatter_groups(const torch::Tensor& index, int64_t destinations) {
  if (index.is_inference()) return build(index, destinations);
  const at::TensorBase* owner = &index;
  while (owner->is_view()) owner = &owner->_base();
  const auto version = index.unsafeGetTensorImpl()->version_counter().current_version();
  for (auto it = caches.begin(); it != caches.end();) {
    if (it->second->owner.expired()) it = caches.erase(it);
    else ++it;
  }
  auto& cache = caches[owner->unsafeGetTensorImpl()];
  if (!cache || cache->version != version) cache = std::make_unique<GroupCache>(*owner, version);
  Key key{index.storage_offset(), index.sizes().vec(), index.strides().vec(),
          index.scalar_type(), destinations};
  auto found = cache->views.find(key);
  if (found == cache->views.end()) found = cache->views.emplace(std::move(key), build(index, destinations)).first;
  return found->second;
}


// Port of hard_scatter_native.py: original max/tie gradients and version checks.
namespace {

struct HardScatterMax : torch::autograd::Function<HardScatterMax> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& dest,
                                const torch::Tensor& index, const torch::Tensor& src, bool include_self) {
    auto d = dest.contiguous(), i = index.to(torch::kLong).contiguous(), s = src.contiguous();
    auto result = ECC_PLACEOPT_NATIVE_DISPATCH(d, hard_scatter_forward_cpu, hard_scatter_forward_cuda, d, i, s, include_self);
    ctx->save_for_backward({dest, index, src, d, i, s, result[0], result[1], result[2]});
    ctx->saved_data["include_self"] = include_self;
    return result[0];
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                  torch::autograd::variable_list gradients) {
    auto s = ctx->get_saved_variables();
    auto grad = ECC_PLACEOPT_NATIVE_DISPATCH(s[3], hard_scatter_backward_cpu, hard_scatter_backward_cuda, s[3], s[4], s[5], s[6], s[7], s[8], gradients[0].contiguous(),
                                             ctx->saved_data["include_self"].toBool());
    return {grad[0], {}, grad[1], {}};
  }
};

}  // namespace

torch::Tensor scatter_slew_max(const torch::Tensor& dest, const torch::Tensor& index,
                                const torch::Tensor& src, bool include_self) {
  if (torch::GradMode::is_enabled() && (dest.requires_grad() || src.requires_grad())) {
    return HardScatterMax::apply(dest, index, src, include_self);
  }
  return torch::scatter_reduce(dest, 0, index.to(torch::kLong), src, "amax", include_self);
}


// Port of smooth_scatter_native.py: first-order LSE derivatives.
namespace {

struct SmoothScatterMax : torch::autograd::Function<SmoothScatterMax> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& dest,
                                const torch::Tensor& index, const torch::Tensor& src, double tau, bool include_self) {
    std::vector<torch::Tensor> groups;
    if (at::globalContext().deterministicAlgorithms()) groups = scatter_groups(index, dest.numel()).tensors();
    auto i = index.to(torch::kLong).contiguous();
    auto result = ECC_PLACEOPT_NATIVE_DISPATCH(dest, smooth_scatter_cpu, smooth_scatter_cuda, dest.contiguous(), i, src.contiguous(), tau, include_self, groups);
    ctx->save_for_backward({dest, index, src, i, result[1], result[2]});
    return result[0];
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                  torch::autograd::variable_list gradients) {
    auto s = ctx->get_saved_variables();
    return {gradients[0] * s[4], {}, gradients[0].index({s[3]}) * s[5], {}, {}};
  }
};

}  // namespace

torch::Tensor smooth_scatter_max_native(const torch::Tensor& dest, const torch::Tensor& index,
                                        const torch::Tensor& src, double tau, bool include_self) {
  return SmoothScatterMax::apply(dest, index, src, tau, include_self);
}


// Port of timing_lanes_native.py: four lane updates and absent adjoints.
namespace {

struct TimingLanesFunction : torch::autograd::Function<TimingLanesFunction> {
  static torch::autograd::variable_list forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& index,
                                                 bool smooth, double tau, at::TensorList values) {
    auto groups = scatter_groups(index, values[0].numel());
    auto i = index.to(torch::kLong).contiguous();
    auto result = ECC_PLACEOPT_NATIVE_DISPATCH(values[0], timing_lanes_forward_cpu, timing_lanes_forward_cuda, i, {values.begin(), values.begin() + 4},
                                             {values.begin() + 4, values.end()}, smooth, tau, groups.tensors());
    std::vector<torch::Tensor> saved{index};
    saved.insert(saved.end(), values.begin(), values.end());
    saved.insert(saved.end(), result.begin(), result.begin() + 4);
    saved.push_back(i);
    saved.insert(saved.end(), result.begin() + 4, result.end());
    ctx->save_for_backward(saved);
    ctx->saved_data["smooth"] = smooth;
    ctx->set_materialize_grads(false);
    return {result.begin(), result.begin() + 4};
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                  torch::autograd::variable_list gradients) {
    auto s = ctx->get_saved_variables();
    auto empty = torch::empty({0}, s[14].options());
    auto given = gradients;
    for (auto& value : given) if (!value.defined()) value = empty;
    auto grad = ECC_PLACEOPT_NATIVE_DISPATCH(s[14], timing_lanes_backward_cpu, timing_lanes_backward_cuda, s[13], s[14], s[15], s[16], given, ctx->saved_data["smooth"].toBool());
    torch::autograd::variable_list result{{}, {}, {}};
    for (size_t lane = 0; lane < grad.size(); ++lane) result.push_back(gradients[lane % 4].defined() ? grad[lane] : torch::Tensor());
    return result;
  }
};

}  // namespace

TimingLanes timing_lanes_native(const torch::Tensor& index, const TimingLanes& dest,
                                 const TimingLanes& src, bool smooth, double tau) {
  std::vector<torch::Tensor> values(dest.begin(), dest.end());
  values.insert(values.end(), src.begin(), src.end());
  auto result = TimingLanesFunction::apply(index, smooth, tau, at::TensorList(values));
  return {result[0], result[1], result[2], result[3]};
}


// Port of net_aat_native.py: _NetAat. None slew adjoints stay absent so the
// raw backward does not evaluate irrelevant square-root derivatives.
namespace {

struct NetAatFunction : torch::autograd::Function<NetAatFunction> {
  static torch::autograd::variable_list forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& arcs,
                                                 const torch::Tensor& ra, const torch::Tensor& fa,
                                                 const torch::Tensor& rs, const torch::Tensor& fs,
                                                 const torch::Tensor& rd, const torch::Tensor& fd,
                                                 const torch::Tensor& ri, const torch::Tensor& fi, double eps) {
    auto inputs = scatter_groups(arcs.index({torch::indexing::Slice(), 0}), ra.numel()).tensors();
    auto outputs = scatter_groups(arcs.index({torch::indexing::Slice(), 1}), ra.numel()).tensors();
    auto rows = arcs.to(torch::kLong).contiguous();
    auto result = ECC_PLACEOPT_NATIVE_DISPATCH(ra, net_aat_forward_cpu, net_aat_forward_cuda, rows, ra.contiguous(), fa.contiguous(), rs.contiguous(), fs.contiguous(),
                                        rd.contiguous(), fd.contiguous(), ri.contiguous(), fi.contiguous(), eps);
    ctx->save_for_backward({rows, result[1], inputs[0], inputs[1], outputs[0], outputs[1], arcs, rs, fs});
    ctx->saved_data["pins"] = ra.numel();
    ctx->set_materialize_grads(false);
    return {result[0].index({torch::indexing::Slice(), 0}), result[0].index({torch::indexing::Slice(), 1}),
            result[0].index({torch::indexing::Slice(), 2}), result[0].index({torch::indexing::Slice(), 3})};
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                  torch::autograd::variable_list gradients) {
    auto s = ctx->get_saved_variables();
    std::vector<torch::Tensor> values;
    for (const auto& value : gradients) values.push_back(value.defined() ? value : torch::zeros({s[1].size(0)}, s[1].options()));
    auto gradient = torch::stack(values, 1);
    auto grad = ECC_PLACEOPT_NATIVE_DISPATCH(s[1], net_aat_backward_cpu, net_aat_backward_cuda, s[0], s[1], gradient.contiguous(), ctx->saved_data["pins"].toInt(),
                                        {s[2], s[3], s[4], s[5]}, gradients[2].defined(), gradients[3].defined());
    return {{}, grad[0], grad[1], grad[2], grad[3], grad[4], grad[5], grad[6], grad[7], {}};
  }
};

}  // namespace

TimingLanes net_aat_native(const torch::Tensor& arcs, const std::array<torch::Tensor, 8>& pins, double eps) {
  auto result = NetAatFunction::apply(arcs, pins[0], pins[1], pins[2], pins[3], pins[4], pins[5], pins[6], pins[7], eps);
  return {result[0], result[1], result[2], result[3]};
}


// Port of cell_aat_native.py: _CellAat and _tables. Dispatch/aggregation is
// owned by TimingPropagation and the sparse execution schedule.
namespace {

struct CellAatFunction : torch::autograd::Function<CellAatFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& arcs,
                                const torch::Tensor& ra, const torch::Tensor& fa,
                                const torch::Tensor& rs, const torch::Tensor& fs,
                                const torch::Tensor& rc, const torch::Tensor& fc,
                                const std::vector<torch::Tensor>& tables, bool smooth, double alpha, bool early) {
    auto inputs = scatter_groups(arcs.index({torch::indexing::Slice(), 0}), ra.numel()).tensors();
    auto outputs = scatter_groups(arcs.index({torch::indexing::Slice(), 1}), ra.numel()).tensors();
    auto rows = arcs.to(torch::kLong).contiguous();
    auto result = ECC_PLACEOPT_NATIVE_DISPATCH(ra, cell_aat_forward_cpu, cell_aat_forward_cuda, rows, ra.contiguous(), fa.contiguous(), rs.contiguous(), fs.contiguous(),
                                         rc.contiguous(), fc.contiguous(), tables, smooth, alpha, early);
    std::vector<torch::Tensor> saved{rows, result[1], inputs[0], inputs[1], outputs[0], outputs[1],
                                    arcs, ra, fa, rs, fs, rc, fc};
    saved.insert(saved.end(), tables.begin(), tables.end());
    ctx->save_for_backward(saved);
    ctx->saved_data["pins"] = ra.numel();
    return result[0];
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                  torch::autograd::variable_list gradients) {
    auto s = ctx->get_saved_variables();
    auto grad = ECC_PLACEOPT_NATIVE_DISPATCH(s[1], cell_aat_backward_cpu, cell_aat_backward_cuda, s[0], s[1], gradients[0].contiguous(), ctx->saved_data["pins"].toInt(),
                                         {s[2], s[3], s[4], s[5]});
    return {{}, grad[0], grad[1], grad[2], grad[3], grad[4], grad[5], {}, {}, {}, {}};
  }
};

}  // namespace

std::optional<std::vector<torch::Tensor>> cell_lut_tables(const ArcsInfo& arcs) {
  std::vector<torch::Tensor> tables;
  for (const auto* info : {&arcs.r_delay_luts, &arcs.f_delay_luts, &arcs.r_trans_luts, &arcs.f_trans_luts}) {
    if (info->use_2d_coeff_cache || info->use_2d_coeff_op) return std::nullopt;
    for (const auto& value : {info->flat_luts_values, info->flat_luts_trans_table, info->flat_luts_cap_table,
                              info->trans_dims_actual, info->cap_dims_actual}) {
      if (value.requires_grad()) return std::nullopt;
      tables.push_back(value.contiguous());
    }
  }
  return tables;
}

torch::Tensor cell_aat_native(const torch::Tensor& arcs, const std::array<torch::Tensor, 6>& pins,
                               const std::vector<torch::Tensor>& tables, bool smooth, double alpha, bool early) {
  return CellAatFunction::apply(arcs, pins[0], pins[1], pins[2], pins[3], pins[4], pins[5], tables, smooth, alpha, early);
}

}  // namespace ecc_placeopt::ops

// Port of lut_entry_2d_op.py: tensor normalization, CPU calls and saved-tensor
// autograd. The two native 2D variants share their C++ context plumbing.
at::Tensor lut_2d_forward_cpp(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> lut_2d_backward_cpp(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                           at::Tensor, at::Tensor, at::Tensor, at::Tensor);
at::Tensor lut_2d_build_coefficients_cpp(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
at::Tensor lut_2d_coeff_forward_cpp(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> lut_2d_coeff_backward_cpp(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                                 at::Tensor, at::Tensor, at::Tensor, at::Tensor);

namespace ecc_placeopt::ops {
namespace {

struct LutEntry2DFunction : torch::autograd::Function<LutEntry2DFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& trans,
                                const torch::Tensor& caps, const torch::Tensor& trans_axes,
                                const torch::Tensor& cap_axes, const torch::Tensor& values,
                                const torch::Tensor& trans_dims, const torch::Tensor& cap_dims,
                                bool coefficients) {
    auto t = trans.contiguous();
    auto c = caps.contiguous();
    auto ta = trans_axes.contiguous();
    auto ca = cap_axes.contiguous();
    auto v = values.contiguous();
    auto nt = trans_dims.to(torch::kInt).contiguous();
    auto nc = cap_dims.to(torch::kInt).contiguous();
    auto result = coefficients ? ECC_PLACEOPT_NATIVE_DISPATCH(t, lut_2d_coeff_forward_cpp, lut_2d_coeff_forward_cuda, t, c, ta, ca, v, nt, nc)
                               : ECC_PLACEOPT_NATIVE_DISPATCH(t, lut_2d_forward_cpp, lut_2d_forward_cuda, t, c, ta, ca, v, nt, nc);
    ctx->save_for_backward({t, c, ta, ca, v, nt, nc});
    ctx->saved_data["coefficients"] = coefficients;
    return result;
  }

  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                  torch::autograd::variable_list gradients) {
    auto s = ctx->get_saved_variables();
    auto grad = ctx->saved_data["coefficients"].toBool()
                    ? ECC_PLACEOPT_NATIVE_DISPATCH(s[0], lut_2d_coeff_backward_cpp, lut_2d_coeff_backward_cuda, gradients[0].contiguous(), s[0], s[1], s[2], s[3], s[4], s[5], s[6])
                    : ECC_PLACEOPT_NATIVE_DISPATCH(s[0], lut_2d_backward_cpp, lut_2d_backward_cuda, gradients[0].contiguous(), s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
    grad.emplace_back();
    return grad;
  }
};

}  // namespace

torch::Tensor lut_entry_2d(const torch::Tensor& trans, const torch::Tensor& caps,
                           const torch::Tensor& trans_axes, const torch::Tensor& cap_axes,
                           const torch::Tensor& values, const torch::Tensor& trans_dims, const torch::Tensor& cap_dims) {
  return LutEntry2DFunction::apply(trans, caps, trans_axes, cap_axes, values, trans_dims, cap_dims, false);
}

torch::Tensor build_2d_coefficients(const torch::Tensor& trans_axes, const torch::Tensor& cap_axes,
                                    const torch::Tensor& values, const torch::Tensor& trans_dims,
                                    const torch::Tensor& cap_dims) {
  return ECC_PLACEOPT_NATIVE_DISPATCH(trans_axes, lut_2d_build_coefficients_cpp, lut_2d_build_coefficients_cuda, trans_axes.contiguous(), cap_axes.contiguous(), values.contiguous(),
                                         trans_dims.to(torch::kInt).contiguous(), cap_dims.to(torch::kInt).contiguous());
}

torch::Tensor lut_entry_2d_coeff(const torch::Tensor& trans, const torch::Tensor& caps,
                                 const torch::Tensor& trans_axes, const torch::Tensor& cap_axes,
                                 const torch::Tensor& coefficients, const torch::Tensor& trans_dims,
                                 const torch::Tensor& cap_dims) {
  return LutEntry2DFunction::apply(trans, caps, trans_axes, cap_axes, coefficients, trans_dims, cap_dims, true);
}


// Port of lut_entry_indexed.py. Table values/axes are immutable; only query
// transition and capacitance receive the cached native derivatives.
namespace {

struct IndexedLutFunction : torch::autograd::Function<IndexedLutFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& trans,
                                const torch::Tensor& caps, const torch::Tensor& indices,
                                const torch::Tensor& trans_axes, const torch::Tensor& cap_axes,
                                const torch::Tensor& values, const torch::Tensor& trans_dims,
                                const torch::Tensor& cap_dims) {
    auto result = ECC_PLACEOPT_NATIVE_DISPATCH(trans, lut_indexed_cpu, lut_indexed_cuda, trans.contiguous(), caps.contiguous(), indices.to(torch::kLong).contiguous(),
                                     trans_axes, cap_axes, values, trans_dims, cap_dims);
    ctx->save_for_backward({trans, caps, indices, trans_axes, cap_axes, values, trans_dims, cap_dims, result[1], result[2]});
    return result[0];
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                  torch::autograd::variable_list gradients) {
    auto s = ctx->get_saved_variables();
    return {gradients[0] * s[8], gradients[0] * s[9], {}, {}, {}, {}, {}, {}};
  }
};

}  // namespace

torch::Tensor lut_entry_indexed(const torch::Tensor& trans, const torch::Tensor& caps,
                                const torch::Tensor& indices, const LutsInfo& info) {
  return IndexedLutFunction::apply(trans, caps, indices, info.flat_luts_trans_table, info.flat_luts_cap_table,
                                   info.flat_luts_values, info.trans_dims_actual, info.cap_dims_actual);
}


// cell_aat_queries.py, fixed-master LUT branch, including coefficient caches.

torch::Tensor query_cell_aat_updates(TimingPropagation& timing, const torch::Tensor& arcs,
                                      const TimingLanes& lanes, const TimingPair& caps, bool need_delays,
                                      const torch::Tensor& surrogate_mask, const torch::Tensor& owner_pin_ids) {
  TORCH_CHECK(!surrogate_mask.defined() || (surrogate_mask.dim() == 1
      && surrogate_mask.numel() == arcs.size(0)),
      "surrogate_mask must be a 1D tensor matching cell arc rows");
  TORCH_CHECK(!owner_pin_ids.defined() || (owner_pin_ids.dim() == 1
      && owner_pin_ids.numel() == arcs.size(0)),
      "owner_pin_ids must be a 1D tensor matching cell arc rows");
  const auto in = arcs.select(1, 0), out = arcs.select(1, 1), cells = arcs.select(1, 2), rows = arcs.select(1, 3);
  const auto sense = arcs.select(1, 4);
  const auto rs = lanes[2].index({in}), fs = lanes[3].index({in});
  const auto rc = caps[0].index({out}), fc = caps[1].index({out});
  std::array<torch::Tensor, 3> masks{sense == 1, sense == -1, (sense != 1) & (sense != -1)};
  std::array<bool, 3> present;
  for (int i = 0; i < 3; ++i) present[i] = masks[i].any().item<bool>();
  auto rtran = torch::zeros({arcs.size(0)}, lanes[0].options()), ftran = torch::zeros_like(rtran);
  auto raat = torch::full_like(rtran, -std::numeric_limits<double>::infinity()), faat = torch::full_like(raat, -std::numeric_limits<double>::infinity());
  TimingLanes delays;
  if (need_delays) for (auto& value : delays) value = torch::full_like(raat, -std::numeric_limits<double>::infinity());
  struct Query {
    int group, slot, arc_type;
    torch::Tensor slew, cap, mask, value;
    const LutsInfo* info;
  };
  std::vector<Query> queries;
  const auto& a = timing.arcs_info;
  if (present[0]) {
    queries.push_back({0, 0, 1, rs, rc, masks[0], {}, &a.r_delay_luts}); queries.push_back({0, 4, 3, rs, rc, masks[0], {}, &a.r_trans_luts});
    queries.push_back({0, 3, 0, fs, fc, masks[0], {}, &a.f_delay_luts}); queries.push_back({0, 7, 2, fs, fc, masks[0], {}, &a.f_trans_luts});
  }
  if (present[1]) {
    queries.push_back({1, 1, 1, fs, rc, masks[1], {}, &a.r_delay_luts}); queries.push_back({1, 5, 3, fs, rc, masks[1], {}, &a.r_trans_luts});
    queries.push_back({1, 2, 0, rs, fc, masks[1], {}, &a.f_delay_luts}); queries.push_back({1, 6, 2, rs, fc, masks[1], {}, &a.f_trans_luts});
  }
  if (present[2]) {
    queries.push_back({2, 0, 1, rs, rc, masks[2], {}, &a.r_delay_luts}); queries.push_back({2, 1, 1, fs, rc, masks[2], {}, &a.r_delay_luts});
    queries.push_back({2, 4, 3, rs, rc, masks[2], {}, &a.r_trans_luts}); queries.push_back({2, 5, 3, fs, rc, masks[2], {}, &a.r_trans_luts});
    queries.push_back({2, 3, 0, fs, fc, masks[2], {}, &a.f_delay_luts}); queries.push_back({2, 2, 0, rs, fc, masks[2], {}, &a.f_delay_luts});
    queries.push_back({2, 7, 2, fs, fc, masks[2], {}, &a.f_trans_luts}); queries.push_back({2, 6, 2, rs, fc, masks[2], {}, &a.f_trans_luts});
  }
  std::array<std::array<torch::Tensor, 8>, 3> results;
  const bool use_surrogate = timing.cell_modeling_active && timing.cell_modeling_timing_owner
      && timing.surrogate_size_var_getter && timing.surrogate_vt_var_getter;
  torch::Tensor size_var, vt_var;
  if (use_surrogate) {
    size_var = timing.surrogate_size_var_getter();
    vt_var = timing.surrogate_vt_var_getter();
  }
  for (auto& q : queries) {
    auto mask = q.mask;
    auto local_cells = cells.index({mask});
    auto local_slew = q.slew.index({mask});
    auto local_cap = q.cap.index({mask});
    auto local_rows = rows.index({mask});
    q.value = timing.lut_entry_vectorized(local_cells, local_slew, local_cap, local_rows, *q.info);
  }

  // Match Python's _entry_queries_with_optional_surrogate: collect every
  // unate query on the level in query-list order and make one owner call.
  // Keeping the batch boundary identical matters for sparse surrogate timing;
  // the public CellModeling values are row-wise, but the surrounding tensor
  // graph and reduction order are level-wise.
  if (use_surrogate) {
    std::vector<torch::Tensor> batch_pins, batch_slew, batch_caps, batch_rows, batch_types;
    std::vector<size_t> batch_queries;
    std::vector<int64_t> batch_lengths;
    for (size_t query_index = 0; query_index < queries.size(); ++query_index) {
      auto& q = queries[query_index];
      auto local_slew = q.slew.index({q.mask});
      if (!local_slew.numel()) continue;
      auto local_rows = rows.index({q.mask});
      batch_pins.push_back(owner_pin_ids.defined() ? owner_pin_ids.index({q.mask}) : out.index({q.mask}));
      batch_slew.push_back(local_slew);
      batch_caps.push_back(q.cap.index({q.mask}));
      batch_rows.push_back(local_rows);
      batch_types.push_back(torch::full({local_rows.numel()}, q.arc_type,
          local_rows.options().dtype(torch::kLong)));
      batch_queries.push_back(query_index);
      batch_lengths.push_back(local_rows.numel());
    }
    if (!batch_queries.empty()) {
      auto surrogate = timing.cell_modeling_timing_owner->forward(
          torch::cat(batch_pins), torch::cat(batch_slew), torch::cat(batch_caps),
          torch::cat(batch_rows), torch::cat(batch_types), size_var, vt_var);
      TORCH_CHECK(surrogate.valid_mask.defined() && surrogate.values.defined(),
                  "cell modeling timing owner returned an undefined batched result");
      int64_t offset = 0;
      for (size_t batch_index = 0; batch_index < batch_queries.size(); ++batch_index) {
        auto& q = queries[batch_queries[batch_index]];
        const auto length = batch_lengths[batch_index];
        auto valid = surrogate.valid_mask.narrow(0, offset, length);
        auto values = surrogate.values.narrow(0, offset, length);
        auto allowed = surrogate_mask.defined() ? surrogate_mask.index({q.mask}).to(torch::kBool)
                                                : torch::ones_like(valid);
        q.value = torch::where(allowed & valid, values, q.value);
        offset += length;
      }
    }
  }
  for (auto& q : queries) {
    results[q.group][q.slot] = std::move(q.value);
  }
  if (present[0]) {
    const auto mask = masks[0]; const auto& q = results[0];
    if (need_delays) { delays[0].index_put_({mask}, q[0]); delays[3].index_put_({mask}, q[3]); }
    rtran.index_put_({mask}, q[4]); ftran.index_put_({mask}, q[7]);
    raat.index_put_({mask}, lanes[0].index({in.index({mask})}) + q[0]);
    faat.index_put_({mask}, lanes[1].index({in.index({mask})}) + q[3]);
  }
  if (present[1]) {
    const auto mask = masks[1]; const auto& q = results[1];
    if (need_delays) { delays[1].index_put_({mask}, q[1]); delays[2].index_put_({mask}, q[2]); }
    rtran.index_put_({mask}, q[5]); ftran.index_put_({mask}, q[6]);
    raat.index_put_({mask}, lanes[1].index({in.index({mask})}) + q[1]);
    faat.index_put_({mask}, lanes[0].index({in.index({mask})}) + q[2]);
  }
  if (present[2]) {
    const auto mask = masks[2]; const auto& q = results[2];
    if (need_delays) { delays[1].index_put_({mask}, q[1]); delays[0].index_put_({mask}, q[0]); }
    rtran.index_put_({mask}, smooth_max(q[4], q[5]));
    auto rr = lanes[0].index({in.index({mask})}) + q[0], fr = lanes[1].index({in.index({mask})}) + q[1];
    torch::Tensor transitions;
    if (arcs.size(1) > 8) {
      transitions = arcs.index({mask, 8});
      rr = torch::where(transitions.bitwise_and(1) != 0, rr, -2e8);
      fr = torch::where(transitions.bitwise_and(4) != 0, fr, -2e8);
    }
    raat.index_put_({mask}, smooth_max(rr, fr));
    ftran.index_put_({mask}, smooth_max(q[7], q[6]));
    if (need_delays) { delays[3].index_put_({mask}, q[3]); delays[2].index_put_({mask}, q[2]); }
    auto ff = lanes[1].index({in.index({mask})}) + q[3], rf = lanes[0].index({in.index({mask})}) + q[2];
    if (arcs.size(1) > 8) {
      ff = torch::where(transitions.bitwise_and(8) != 0, ff, -2e8);
      rf = torch::where(transitions.bitwise_and(2) != 0, rf, -2e8);
    }
    faat.index_put_({mask}, smooth_max(ff, rf));
  }
  if (arcs.size(1) > 8) {
    raat = torch::where(arcs.select(1, 8).bitwise_and(5) != 0, raat, -2e8);
    faat = torch::where(arcs.select(1, 8).bitwise_and(10) != 0, faat, -2e8);
  }
  std::vector<torch::Tensor> columns{raat, faat, rtran, ftran};
  if (need_delays) columns.insert(columns.end(), delays.begin(), delays.end());
  return torch::stack(columns, 1);
}

}  // namespace ecc_placeopt::ops
