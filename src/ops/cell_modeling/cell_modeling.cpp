#include <ecc_placeopt/sha256.h>
// ops/cell_modeling/cell_modeling.py: CellModeling, piecewise model and disk
// cache.

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/ops/cell_modeling/cell_modeling.h>
#include <ecc_placeopt/ops/cell_modeling/cell_modeling_op.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>

#include <ATen/ops/linalg_lstsq.h>
#include <torch/serialize.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string_view>
#include <tuple>

namespace ecc_placeopt::ops {
namespace {
using torch::indexing::Slice;

constexpr std::array<CellDatasetId, kPrimaryCellDatasetCount> kPrimaryDatasets = {
    CellDatasetId::kFDelay,
    CellDatasetId::kRDelay,
    CellDatasetId::kFTrans,
    CellDatasetId::kRTrans,
};

constexpr size_t slot(CellDatasetId id) { return static_cast<size_t>(id); }

std::string trim_lower_str(const std::string& s) {
  auto b = std::find_if_not(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
  auto e = std::find_if_not(s.rbegin(), s.rend(), [](unsigned char c) { return std::isspace(c); }).base();
  std::string out = b < e ? std::string(b, e) : std::string();
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
  return out;
}

std::vector<int64_t> sorted_unique(const torch::Tensor& tensor) {
  auto host = tensor.detach().to(torch::kCPU, torch::kLong).contiguous();
  std::set<int64_t> values;
  for (int64_t i = 0; i < host.numel(); ++i) values.insert(host.const_data_ptr<int64_t>()[i]);
  return {values.begin(), values.end()};
}

bool has_lut(const LutTensors& t) {
  return t.flat_luts_dim.defined() && t.flat_luts_values.defined();
}

}  // namespace

std::string_view cell_dataset_name(CellDatasetId id) {
  switch (id) {
    case CellDatasetId::kFDelay: return "f_delay";
    case CellDatasetId::kRDelay: return "r_delay";
    case CellDatasetId::kFTrans: return "f_trans";
    case CellDatasetId::kRTrans: return "r_trans";
    case CellDatasetId::kFCheck: return "f_check";
    case CellDatasetId::kRCheck: return "r_check";
    case CellDatasetId::kFMinCheck: return "f_min_check";
    case CellDatasetId::kRMinCheck: return "r_min_check";
    case CellDatasetId::kCount: break;
  }
  TORCH_CHECK(false, "invalid CellDatasetId: ", static_cast<size_t>(id));
}

CellDatasetId parse_cell_dataset_id(std::string_view name) {
  if (name == "f_delay") return CellDatasetId::kFDelay;
  if (name == "r_delay") return CellDatasetId::kRDelay;
  if (name == "f_trans") return CellDatasetId::kFTrans;
  if (name == "r_trans") return CellDatasetId::kRTrans;
  if (name == "f_check") return CellDatasetId::kFCheck;
  if (name == "r_check") return CellDatasetId::kRCheck;
  if (name == "f_min_check") return CellDatasetId::kFMinCheck;
  if (name == "r_min_check") return CellDatasetId::kRMinCheck;
  TORCH_CHECK(false, "unknown cell-model dataset: ", name);
}

void PiecewiseState::finalize() {
  size_table_flat = size_table.reshape({-1, size_table.size(-1)});
  arc_index_table_flat = arc_index_table.reshape({-1, arc_index_table.size(-1)});
  size_count_flat = size_count.reshape({-1});
  vt_available_flat = vt_available.reshape({-1, vt_available.size(-1)});
  num_arc_offsets = size_table.size(1);
  num_vt_slots = size_table.size(2);
}

void CellModeling::register_piecewise_lut_dataset(CellDatasetId dataset, LutTensors luts,
    const torch::Tensor& arc_indices, const torch::Tensor& main_ids, const torch::Tensor& arc_offsets,
    const torch::Tensor& sizes, const torch::Tensor& vts, int64_t main_count, int64_t arc_count,
    const std::vector<int64_t>& vt_order) {
  const auto idx = slot(dataset);
  const auto name = cell_dataset_name(dataset);
  TORCH_CHECK(cell_model_schema == "main_id_arc_offset_piecewise_linear",
      "ecc-placeopt: additional LUT datasets require the piecewise cell model");
  TORCH_CHECK(!piecewise_state[idx].has_value(), "cell-model dataset is already registered: ", name);
  TORCH_CHECK(arc_indices.numel() == main_ids.numel() && main_ids.numel() == arc_offsets.numel()
      && main_ids.numel() == sizes.numel() && main_ids.numel() == vts.numel(),
      "additional LUT dataset metadata length mismatch: ", name);
  auto state = build_piecewise_state(main_ids, arc_offsets, sizes, vts, main_count, arc_count, vt_order);
  auto valid = state.arc_index_table >= 0;
  if (valid.any().item<bool>()) {
    auto local = state.arc_index_table.index({valid});
    auto global = arc_indices.to(torch::kLong).index_select(0, local);
    state.arc_index_table.index_put_({valid}, global);
    state.arc_index_table_flat = state.arc_index_table.reshape({-1, state.arc_index_table.size(-1)});
  }
  luts_[idx] = std::move(luts);
  lookup_cache_[idx].reset();
  piecewise_state[idx] = std::move(state);
  query_device_.reset();
}

torch::Tensor PiecewiseState::base_indices(const torch::Tensor& main, const torch::Tensor& arc) const {
  return (main.to(torch::kLong) * num_arc_offsets + arc.to(torch::kLong)) * num_vt_slots;
}

CellModeling::CellModeling(torch::Tensor cells, torch::Tensor arcs, const ArcLutBank& luts, const PlaceOptConfig& cfg) {
  TORCH_CHECK(cells.device().is_cpu(), "ecc-placeopt: CUDA CellModeling is not migrated yet");
  luts_[slot(CellDatasetId::kFDelay)] = luts.f_delay;
  luts_[slot(CellDatasetId::kRDelay)] = luts.r_delay;
  luts_[slot(CellDatasetId::kFTrans)] = luts.f_trans;
  luts_[slot(CellDatasetId::kRTrans)] = luts.r_trans;
  if (has_lut(luts.f_check)) luts_[slot(CellDatasetId::kFCheck)] = luts.f_check;
  if (has_lut(luts.r_check)) luts_[slot(CellDatasetId::kRCheck)] = luts.r_check;

  const auto env = RuntimeEnvConfig::from_env();
  use_lut_2d_op_ = env.use_lut_2d_op;
  use_lut_2d_coeff_op_ = env.use_lut_2d_coeff_op;
  cell_model_schema = cfg.cell_model.cell_model_schema.empty() ? "main_id_arc_offset_piecewise_linear" : cfg.cell_model.cell_model_schema;
  piecewise_gradient_mode = cfg.cell_model.piecewise_gradient_mode.empty() ? "native_piecewise" : cfg.cell_model.piecewise_gradient_mode;
  cache_root_ = cfg.cell_model.surrogate_cache_root;
  TORCH_CHECK(cell_model_schema == "main_id_arc_offset_piecewise_linear" || cell_model_schema == "main_id_arc_offset_linear6"
    || cell_model_schema == "main_id_arc_offset_poly12", "ecc-placeopt: CellModeling schema is not migrated yet: ", cell_model_schema);
  TORCH_CHECK(piecewise_gradient_mode == "native_piecewise", "ecc-placeopt: CellModeling gradient mode is not migrated yet: ", piecewise_gradient_mode);
  const std::string profile_raw = cfg.cell_model.cell_model_forward_profile.value_or(env.cell_model_forward_profile);
  const auto text = trim_lower_str(profile_raw);
  TORCH_CHECK(text.empty() || text == "0" || text == "false" || text == "no" || text == "off", "ecc-placeopt: CellModeling forward profiling is not migrated yet");
  const std::string boundary_raw = cfg.cell_model.cell_model_lut_boundary_mode.value_or(env.cell_model_lut_boundary_mode);
  cell_model_lut_boundary_mode = trim_lower_str(boundary_raw.empty() ? "extrapolate" : boundary_raw);
  TORCH_CHECK(cell_model_lut_boundary_mode == "clamp" || cell_model_lut_boundary_mode == "extrapolate", "unsupported cell_model_lut_boundary_mode: ", cell_model_lut_boundary_mode);
  auto libcell_ids = arcs.index({Slice(), 2}).to(torch::kLong);
  auto all_main = cells.index({libcell_ids, 1}).to(torch::kLong);
  num_libcell_main_ids = all_main.max().item<int64_t>() + 1;
  auto all_offsets = arcs.index({Slice(), 3}).to(torch::kLong);
  max_arc_offset = all_offsets.max().item<int64_t>() + 1;
  auto vt_order = sorted_unique(cells.index({Slice(), 3}));
  vt_order_tensor = torch::tensor(vt_order, torch::kFloat32);
  cache_metadata_ = make_cache_metadata(cells, arcs);
  if (try_load_cache(cache_metadata_)) return;
  if (is_regression_schema()) {
    const int fit_threads = std::max(1, cfg.cell_model.cell_modeling_num_threads);
    const int previous_threads = torch::get_num_threads();
    if (previous_threads != fit_threads) torch::set_num_threads(fit_threads);
    try {
      for (const auto dataset : kPrimaryDatasets) {
        regression_coeffs_[slot(dataset)] = fit_regression_dataset(dataset, cells, arcs);
      }
    } catch (...) {
      if (previous_threads != fit_threads) torch::set_num_threads(previous_threads);
      throw;
    }
    if (previous_threads != fit_threads) torch::set_num_threads(previous_threads);
    save_cache(cache_metadata_);
    return;
  }
  for (const auto dataset : kPrimaryDatasets) {
    const auto idx = slot(dataset);
    TORCH_CHECK(luts_[idx].has_value(), "missing CellModeling primary LUT dataset: ", cell_dataset_name(dataset));
    const auto count = luts_[idx]->flat_luts_dim.size(0);
    TORCH_CHECK(count <= arcs.size(0), cell_dataset_name(dataset), " LUT rows exceed flat_libarc_info rows");
    auto local = arcs.slice(0, 0, count);
    auto ids = local.index({Slice(), 2}).to(torch::kLong);
    auto offsets = local.index({Slice(), 3}).to(torch::kLong);
    auto main = cells.index({ids, 1}).to(torch::kLong);
    auto sizes = cells.index({ids, 2}).to(torch::kFloat32);
    auto vts = cells.index({ids, 3}).to(torch::kFloat32);
    piecewise_state[idx] = build_piecewise_state(main, offsets, sizes, vts, num_libcell_main_ids, max_arc_offset, vt_order);
  }
  if (cache_metadata_.enabled) {
    const int previous_threads = torch::get_num_threads();
    constexpr int fit_threads = 1;
    if (previous_threads != fit_threads) torch::set_num_threads(fit_threads);
    try {
      for (const auto dataset : kPrimaryDatasets) {
        piecewise_linear_coeffs_[slot(dataset)] = fit_regression_dataset(dataset, cells, arcs, "main_id_arc_offset_linear6");
      }
    } catch (...) {
      if (previous_threads != fit_threads) torch::set_num_threads(previous_threads);
      throw;
    }
    if (previous_threads != fit_threads) torch::set_num_threads(previous_threads);
  }
  save_cache(cache_metadata_);
}

bool CellModeling::is_regression_schema() const {
  return cell_model_schema == "main_id_arc_offset_linear6" || cell_model_schema == "main_id_arc_offset_poly12";
}

int64_t CellModeling::regression_feature_width(const std::string& schema) const {
  const auto& active = schema.empty() ? cell_model_schema : schema;
  return active == "main_id_arc_offset_linear6" ? 6 : 12;
}

double CellModeling::regression_ridge_lambda(const std::string& schema) const {
  const auto& active = schema.empty() ? cell_model_schema : schema;
  return active == "main_id_arc_offset_linear6" ? 1e-3 : 5e-3;
}

torch::Tensor CellModeling::regression_features(const torch::Tensor& vt, const torch::Tensor& size,
    const torch::Tensor& input_slew, const torch::Tensor& out_cap, const std::string& schema) const {
  const auto& active = schema.empty() ? cell_model_schema : schema;
  auto v = vt.to(torch::kFloat32), s = size.to(torch::kFloat32), slew = input_slew.to(torch::kFloat32), cap = out_cap.to(torch::kFloat32);
  auto size_safe = s + 1e-9, inv = 1. / size_safe, cap_over_size = cap / size_safe,
       ones = torch::ones_like(slew);
  if (active == "main_id_arc_offset_linear6") return torch::stack({slew, cap, inv, cap_over_size, v, ones}, 1);
  auto slew_cap = slew * cap, slew_inv = slew * inv, slew_vt = slew * v, cap_vt = cap * v, inv_vt = inv * v;
  return torch::stack({slew, cap, inv, cap_over_size, v, slew_cap, slew_inv, slew_vt, cap_vt, inv_vt, inv.square(), ones}, 1);
}

torch::Tensor CellModeling::fit_regression_dataset(CellDatasetId dataset, const torch::Tensor& cells,
    const torch::Tensor& arcs, const std::string& schema) {
  const auto idx = slot(dataset);
  TORCH_CHECK(luts_[idx].has_value(), "missing LUT dataset: ", cell_dataset_name(dataset));
  const auto& lut = *luts_[idx];
  const auto row_count = lut.flat_luts_dim.size(0);
  TORCH_CHECK(row_count <= arcs.size(0), cell_dataset_name(dataset), " LUT rows exceed flat_libarc_info rows");
  auto dims = lut.flat_luts_dim.index({Slice(0, row_count), Slice(0, 2)}).to(torch::kLong);
  auto values = expand_lut_values(lut.flat_luts_values.index({Slice(0, row_count)}), dims);
  const auto max_t = values.size(1), max_c = values.size(2);
  auto rows = torch::arange(max_t, torch::kLong).reshape({1, max_t, 1});
  auto cols = torch::arange(max_c, torch::kLong).reshape({1, 1, max_c});
  auto valid = (rows < dims.index({Slice(), 0}).reshape({-1, 1, 1})) & (cols < dims.index({Slice(), 1}).reshape({-1, 1, 1}));
  auto coordinates = valid.nonzero();
  auto arc_idx = coordinates.index({Slice(), 0}), row_idx = coordinates.index({Slice(), 1}), col_idx = coordinates.index({Slice(), 2});
  auto y = values.index({arc_idx, row_idx, col_idx});
  auto slew = lut.flat_luts_trans_table.index({arc_idx, row_idx});
  auto cap = lut.flat_luts_cap_table.index({arc_idx, col_idx});
  auto local_arcs = arcs.index({Slice(0, row_count)}), lib_ids = local_arcs.index({arc_idx, 2}).to(torch::kLong);
  auto main = cells.index({lib_ids, 1}).to(torch::kLong), offset = local_arcs.index({arc_idx, 3}).to(torch::kLong);
  auto vt = cells.index({lib_ids, 3}), size = cells.index({lib_ids, 2});
  const auto& active = schema.empty() ? cell_model_schema : schema;
  auto features = regression_features(vt, size, slew, cap, active);
  const auto feature_width = regression_feature_width(active);
  const auto coeff_main_ids = main.numel() ? main.max().item<int64_t>() + 1 : 1;
  const auto coeff_arc_offsets = offset.numel() ? offset.max().item<int64_t>() + 1 : 1;
  auto coeff = torch::zeros({coeff_main_ids, coeff_arc_offsets, feature_width}, torch::kFloat32);
  std::set<int64_t> groups;
  for (int64_t i = 0; i < main.numel(); ++i) groups.insert(main[i].item<int64_t>() * 1000 + offset[i].item<int64_t>());
  for (auto group : groups) {
    auto group_mask = (main * 1000 + offset) == group;
    auto x = features.index({group_mask}), target = y.index({group_mask});
    const auto mt = group / 1000, ao = group % 1000;
    if (x.size(0) < feature_width) continue;
    auto x64 = x.to(torch::kFloat64), y64 = target.to(torch::kFloat64);
    auto identity = torch::eye(feature_width, torch::TensorOptions().dtype(torch::kFloat64));
    auto ridge_scale = torch::sqrt(torch::tensor(regression_ridge_lambda(active), torch::TensorOptions().dtype(torch::kFloat64)));
    auto augmented_x = torch::cat({x64, ridge_scale * identity}, 0);
    auto augmented_y = torch::cat({y64, torch::zeros({feature_width}, torch::kFloat64)}, 0);
    auto solution = std::get<0>(at::linalg_lstsq(augmented_x, augmented_y, std::nullopt, std::nullopt)).to(torch::kFloat32);
    coeff.index_put_({mt, ao}, solution);
  }
  return coeff;
}

PiecewiseState CellModeling::build_piecewise_state(const torch::Tensor& main, const torch::Tensor& arcs,
    const torch::Tensor& sizes, const torch::Tensor& vts, int64_t main_count, int64_t arc_count, const std::vector<int64_t>& vt_order) {
  std::map<int64_t, int64_t> slots;
  for (size_t i = 0; i < vt_order.size(); ++i) slots[vt_order[i]] = i;
  std::map<std::tuple<int64_t, int64_t, int64_t>, std::map<double, int64_t>> grouped;
  for (int64_t i = 0; i < main.numel(); ++i) {
    auto key = std::make_tuple(main[i].item<int64_t>(), arcs[i].item<int64_t>(), slots.at(static_cast<int64_t>(vts[i].item<double>())));
    grouped[key][sizes[i].item<double>()] = i;
  }
  int64_t max_sizes = 1;
  for (const auto& [key, values] : grouped) max_sizes = std::max<int64_t>(max_sizes, values.size());
  const auto nvt = static_cast<int64_t>(vt_order.size());
  PiecewiseState state;
  state.size_table = torch::full({main_count, arc_count, nvt, max_sizes}, INFINITY, torch::kFloat32);
  state.arc_index_table = torch::full({main_count, arc_count, nvt, max_sizes}, -1, torch::kLong);
  state.size_count = torch::zeros({main_count, arc_count, nvt}, torch::kLong);
  state.vt_available = torch::zeros({main_count, arc_count, nvt}, torch::kBool);
  for (const auto& [key, values] : grouped) {
    const auto [mt, ao, vt_slot] = key;
    state.vt_available.index_put_({mt, ao, vt_slot}, true);
    state.size_count.index_put_({mt, ao, vt_slot}, static_cast<int64_t>(values.size()));
    std::vector<float> coords;
    std::vector<int64_t> ids;
    for (const auto& [size, id] : values) {
      coords.push_back(size);
      ids.push_back(id);
    }
    state.size_table.index_put_({mt, ao, vt_slot, Slice(0, ids.size())}, torch::tensor(coords, torch::kFloat32));
    state.arc_index_table.index_put_({mt, ao, vt_slot, Slice(0, ids.size())}, torch::tensor(ids, torch::kLong));
  }
  state.finalize();
  return state;
}

torch::Tensor CellModeling::expand_lut_values(const torch::Tensor& values, const torch::Tensor& dims) {
  if (values.dim() == 3) return values;
  if (!dims.numel()) return values.reshape({0, 1, 1});
  auto td = dims.index({Slice(), 0}).to(torch::kLong), cd = dims.index({Slice(), 1}).to(torch::kLong);
  auto result = torch::zeros({values.size(0), std::max<int64_t>(1, td.max().item<int64_t>()), std::max<int64_t>(1, cd.max().item<int64_t>())}, values.options());
  if (values.dim() == 1) { result.index_put_({Slice(), 0, 0}, values); return result; }
  TORCH_CHECK(values.dim() == 2, "unsupported LUT value rank: ", values.dim());
  for (int64_t i = 0; i < values.size(0); ++i) {
    const auto t = std::max<int64_t>(1, td[i].item<int64_t>()), c = std::max<int64_t>(1, cd[i].item<int64_t>());
    if (t > 1 && c > 1) result.index_put_({i, Slice(0, t), Slice(0, c)}, values.index({i, Slice(0, t*c)}).reshape({t, c}));
    else if (t > 1) result.index_put_({i, Slice(0, t), 0}, values.index({i, Slice(0, t)}));
    else if (c > 1) result.index_put_({i, 0, Slice(0, c)}, values.index({i, Slice(0, c)}));
    else result.index_put_({i, 0, 0}, values.index({i, 0}));
  }
  return result;
}

LutRuntimeLookup& CellModeling::ensure_lut_runtime_lookup_cache(CellDatasetId dataset) {
  const auto idx = slot(dataset);
  if (lookup_cache_[idx].has_value()) return *lookup_cache_[idx];
  TORCH_CHECK(luts_[idx].has_value(), "missing LUT dataset: ", cell_dataset_name(dataset));
  const auto& lut = *luts_[idx];
  auto dims = lut.flat_luts_dim.index({Slice(), Slice(0, 2)}).to(torch::kLong);
  LutRuntimeLookup state{dims.index({Slice(), 0}), dims.index({Slice(), 1}), expand_lut_values(lut.flat_luts_values, dims),
    lut.flat_luts_trans_table, lut.flat_luts_cap_table, {}};
  if (use_lut_2d_coeff_op_ && state.values_3d.numel() > 0 && state.trans_tables.dim() == 2 && state.cap_tables.dim() == 2
      && state.trans_tables.size(1) >= 2 && state.cap_tables.size(1) >= 2 && ((state.trans_dims > 1) & (state.cap_dims > 1)).any().item<bool>()) {
    state.coeff_table = build_2d_coefficients(state.trans_tables, state.cap_tables, state.values_3d.reshape({state.values_3d.size(0), -1}), state.trans_dims, state.cap_dims);
  }
  lookup_cache_[idx] = std::move(state);
  return *lookup_cache_[idx];
}

torch::Tensor CellModeling::lut_entry_1d_vectorized(const torch::Tensor& x, const torch::Tensor& table,
    const torch::Tensor& values, const torch::Tensor& dims) const {
  auto max_index = (dims - 1).clamp_min(0), batch = torch::arange(x.size(0), x.options().dtype(torch::kLong));
  auto minimum = table.index({Slice(), 0}), maximum = table.index({batch, max_index});
  auto query = cell_model_lut_boundary_mode == "clamp" ? torch::minimum(torch::maximum(x, minimum), maximum) : x;
  auto index = torch::searchsorted(table, query.unsqueeze(1), false, true).squeeze(1);
  auto high = index.clamp_min(1).minimum(max_index);
  high = torch::where(query < minimum, torch::ones_like(high), high);
  high = torch::where(query >= maximum, max_index, high);
  auto low = (high - 1).clamp_min(0);
  auto x0 = table.index({batch, low}), x1 = table.index({batch, high});
  auto y0 = values.index({batch, low}), y1 = values.index({batch, high});
  auto denom = x1 - x0, safe = torch::where(denom.abs() < 1e-12, torch::ones_like(denom), denom);
  auto factor = (query - x0) / safe;
  return torch::where(denom.abs() < 1e-12, y0, torch::lerp(y0, y1, factor));
}

torch::Tensor CellModeling::lut_entry_2d_vectorized(const torch::Tensor& trans, const torch::Tensor& cap,
    const torch::Tensor& trans_table, const torch::Tensor& cap_table, const torch::Tensor& values,
    const torch::Tensor& td, const torch::Tensor& cd, const torch::Tensor& coefficients) const {
  const bool extrapolate = cell_model_lut_boundary_mode == "extrapolate";
  if (extrapolate && coefficients.defined()) return lut_entry_2d_coeff(trans, cap, trans_table, cap_table, coefficients, td, cd);
  if (extrapolate && use_lut_2d_op_) return lut_entry_2d(trans, cap, trans_table, cap_table, values, td, cd);
  auto eps = torch::tensor(1e-12, trans.options());
  auto tmin = trans_table.index({Slice(), 0}), tmax = trans_table.gather(1, (td - 1).clamp_min(0).unsqueeze(1)).squeeze(1);
  auto cmin = cap_table.index({Slice(), 0}), cmax = cap_table.gather(1, (cd - 1).clamp_min(0).unsqueeze(1)).squeeze(1);
  auto x = extrapolate ? trans : torch::minimum(torch::maximum(trans, tmin), tmax);
  auto y = extrapolate ? cap : torch::minimum(torch::maximum(cap, cmin), cmax);
  auto th = torch::searchsorted(trans_table, x.unsqueeze(1), false, true).squeeze(1).clamp_min(1).minimum((td - 1).clamp_min(0));
  auto ch = torch::searchsorted(cap_table, y.unsqueeze(1), false, true).squeeze(1).clamp_min(1).minimum((cd - 1).clamp_min(0));
  th = torch::where(x < tmin, torch::ones_like(th), th); ch = torch::where(y < cmin, torch::ones_like(ch), ch);
  auto tl = (th - 1).clamp_min(0), cl = (ch - 1).clamp_min(0), batch = torch::arange(trans.size(0), trans.options().dtype(torch::kLong));
  auto t0 = trans_table.index({batch, tl}), t1 = trans_table.index({batch, th});
  auto c0 = cap_table.index({batch, cl}), c1 = cap_table.index({batch, ch});
  auto corners = torch::stack({tl * cd + cl, tl * cd + ch, th * cd + cl, th * cd + ch}, 1);
  auto gathered = values.gather(1, corners);
  auto v00 = gathered.index({Slice(), 0}), v01 = gathered.index({Slice(), 1}), v10 = gathered.index({Slice(), 2}), v11 = gathered.index({Slice(), 3});
  auto ti = t1 - t0, ci = c1 - c0;
  auto tdeg = ti.abs() < eps, cdeg = ci.abs() < eps;
  auto tsafe = torch::where(tdeg, eps, ti), csafe = torch::where(cdeg, eps, ci), denom = tsafe * csafe;
  auto wa = (t1 - x) * (c1 - y), wb = (t1 - x) * (y - c0), wc = (x - t0) * (c1 - y), wd = (x - t0) * (y - c0);
  auto bilinear = (v00 * wa + v01 * wb + v10 * wc + v11 * wd) / denom;
  auto cfactor = (y - c0) / csafe, tfactor = (x - t0) / tsafe;
  auto tvalue = torch::lerp(v00, v01, cfactor), cvalue = torch::lerp(v00, v10, tfactor);
  return torch::where(tdeg & cdeg, v00, torch::where(tdeg, tvalue, torch::where(cdeg, cvalue, bilinear)));
}

torch::Tensor CellModeling::lut_lookup(CellDatasetId dataset, const torch::Tensor& arcs, const torch::Tensor& slew, const torch::Tensor& cap) {
  auto& lookup = ensure_lut_runtime_lookup_cache(dataset);
  auto result = torch::zeros_like(slew), valid = arcs >= 0;
  if (!valid.any().item<bool>()) return result;
  auto ids = arcs.index({valid}).to(torch::kLong);
  auto values = lookup.values_3d.index({ids}), trans = lookup.trans_tables.index({ids}), caps = lookup.cap_tables.index({ids});
  auto td = lookup.trans_dims.index({ids}), cd = lookup.cap_dims.index({ids});
  auto local_slew = slew.index({valid}), local_cap = cap.index({valid}), local_result = torch::zeros_like(local_slew);
  auto scalar = (td <= 1) & (cd <= 1), trans1d = (td > 1) & (cd <= 1), cap1d = (td <= 1) & (cd > 1), both = (td > 1) & (cd > 1);
  if (both.any().item<bool>()) {
    auto idx = both.nonzero().squeeze(1);
    auto s = local_slew.index({idx}), c = local_cap.index({idx}), ta = trans.index({idx}), ca = caps.index({idx});
    auto v = values.index({idx}).reshape({idx.numel(), -1}), t = td.index({idx}), d = cd.index({idx});
    auto coeff = lookup.coeff_table.defined() && use_lut_2d_coeff_op_ ? lookup.coeff_table.index({ids.index({idx})}) : torch::Tensor();
    local_result.index_put_({idx}, lut_entry_2d_vectorized(s, c, ta, ca, v, t, d, coeff));
  }
  if (trans1d.any().item<bool>()) {
    auto idx = trans1d.nonzero().squeeze(1), s = local_slew.index({idx}), axes = trans.index({idx}), v = values.index({idx, Slice(), 0}), d = td.index({idx});
    local_result.index_put_({idx}, lut_entry_1d_vectorized(s, axes, v, d));
  }
  if (cap1d.any().item<bool>()) {
    auto idx = cap1d.nonzero().squeeze(1), c = local_cap.index({idx}), axes = caps.index({idx}), v = values.index({idx, 0, Slice()}), d = cd.index({idx});
    local_result.index_put_({idx}, lut_entry_1d_vectorized(c, axes, v, d));
  }
  if (scalar.any().item<bool>()) { auto idx = scalar.nonzero().squeeze(1); local_result.index_put_({idx}, values.index({idx, 0, 0})); }
  result.index_put_({valid}, local_result);
  return result;
}

torch::Tensor CellModeling::regression_forward_dataset(CellDatasetId dataset, const torch::Tensor& main,
    const torch::Tensor& arc, const torch::Tensor& vt, const torch::Tensor& size, const torch::Tensor& slew,
    const torch::Tensor& cap) const {
  const auto idx = slot(dataset);
  TORCH_CHECK(idx < kPrimaryCellDatasetCount && regression_coeffs_[idx].defined(),
      "missing regression coefficients for dataset: ", cell_dataset_name(dataset));
  const auto& coeff = regression_coeffs_[idx];
  auto mt = main.to(torch::kLong).clamp_max(coeff.size(0) - 1), ao = arc.to(torch::kLong).clamp_max(coeff.size(1) - 1);
  auto features = regression_features(vt, size, slew, cap);
  return torch::bmm(coeff.index({mt, ao}).unsqueeze(1), features.unsqueeze(2)).squeeze(2).squeeze(1);
}

std::pair<torch::Tensor, torch::Tensor> CellModeling::piecewise_vt_slots(const PiecewiseState& /*state*/,
    const torch::Tensor& /*main*/, const torch::Tensor& /*arc*/, const torch::Tensor& vt, const torch::Tensor& available) const {
  const auto slots = available.size(1);
  auto low = torch::full({vt.size(0)}, -1, vt.options().dtype(torch::kLong)), high = torch::full({vt.size(0)}, slots, vt.options().dtype(torch::kLong));
  for (int64_t vt_slot = 0; vt_slot < slots; ++vt_slot) {
    low = torch::where(available.index({Slice(), vt_slot}) & (vt_order_tensor[vt_slot] <= vt), vt_slot, low);
    const auto other = slots - 1 - vt_slot;
    high = torch::where(available.index({Slice(), other}) & (vt_order_tensor[other] >= vt), other, high);
  }
  high = torch::where(high >= slots, low, high);
  low = torch::where(low < 0, high, low);
  return {low.clamp_min(0), high.clamp(0, std::max<int64_t>(0, slots - 1))};
}

torch::Tensor CellModeling::piecewise_size_interp(CellDatasetId dataset, PiecewiseState& state,
    const torch::Tensor& main, const torch::Tensor& arc, const torch::Tensor& vt_slot,
    const torch::Tensor& raw_size, const torch::Tensor& slew, const torch::Tensor& cap) {
  auto size = raw_size.to(slew.options());
  auto indices = state.base_indices(main, arc) + vt_slot.to(torch::kLong);
  auto sizes = state.size_table_flat.to(size.options()).index_select(0, indices);
  auto arcs = state.arc_index_table_flat.index_select(0, indices), counts = state.size_count_flat.index_select(0, indices);
  auto& lookup = ensure_lut_runtime_lookup_cache(dataset);
  if (!state.all_luts_2d_only) state.all_luts_2d_only = ((lookup.trans_dims > 1) & (lookup.cap_dims > 1)).all().item<bool>();
  auto fused = *state.all_luts_2d_only;
  if (!fused) {
    auto valid = arcs.index({arcs >= 0});
    fused = !valid.numel() || ((lookup.trans_dims.index({valid}) > 1) & (lookup.cap_dims.index({valid}) > 1)).all().item<bool>();
  }
  if (fused) return piecewise_size_forward(sizes, arcs, counts, lookup.trans_tables, lookup.cap_tables,
    lookup.values_3d.reshape({lookup.values_3d.size(0), -1}), lookup.trans_dims, lookup.cap_dims, size, slew, cap, cell_model_lut_boundary_mode);
  auto candidates = counts > 0, result = torch::zeros_like(size);
  auto single = candidates & (counts <= 1);
  if (single.any().item<bool>()) {
    auto ids = arcs.index({single, 0}), s = slew.index({single}), c = cap.index({single});
    result.index_put_({single}, lut_lookup(dataset, ids, s, c));
  }
  auto multiple = candidates & (counts > 1);
  if (!multiple.any().item<bool>()) return result;
  auto msizes = sizes.index({multiple}), marcs = arcs.index({multiple}), mcounts = counts.index({multiple});
  auto msize = size.index({multiple}), mslew = slew.index({multiple}), mcap = cap.index({multiple});
  auto max_index = (mcounts - 1).clamp_min(0), batch = torch::arange(msize.size(0), mcounts.options().dtype(torch::kLong));
  auto minimum = msizes.index({Slice(), 0}), maximum = msizes.index({batch, max_index});
  auto clamped = torch::minimum(torch::maximum(msize, minimum), maximum);
  auto high = torch::searchsorted(msizes, clamped.unsqueeze(1), false, true).squeeze(1).clamp_min(1).minimum(max_index);
  auto low = (high - 1).clamp_min(0), x0 = msizes.index({batch, low}), x1 = msizes.index({batch, high});
  auto arc_low = marcs.index({batch, low}), arc_high = marcs.index({batch, high});
  auto value_low = lut_lookup(dataset, arc_low, mslew, mcap);
  auto same = arc_low == arc_high;
  torch::Tensor value_high;
  if (same.all().item<bool>()) value_high = value_low;
  else {
    value_high = value_low.clone(); auto different = ~same;
    auto ids = arc_high.index({different}), s = mslew.index({different}), c = mcap.index({different});
    value_high.index_put_({different}, lut_lookup(dataset, ids, s, c));
  }
  auto denom = x1 - x0, finite = torch::isfinite(x0) & torch::isfinite(x1) & torch::isfinite(denom);
  auto safe = torch::where(denom.abs() < 1e-12, torch::ones_like(denom), denom), factor = (clamped - x0) / safe;
  result.index_put_({multiple}, torch::where((~finite) | (denom.abs() < 1e-12), value_low, torch::lerp(value_low, value_high, factor)));
  return result;
}

torch::Tensor CellModeling::piecewise_forward_dataset(CellDatasetId dataset, const torch::Tensor& main,
    const torch::Tensor& arc, const torch::Tensor& raw_vt, const torch::Tensor& raw_size,
    const torch::Tensor& slew, const torch::Tensor& raw_cap) {
  const auto idx = slot(dataset);
  TORCH_CHECK(piecewise_state[idx].has_value(), "missing piecewise state for dataset: ", cell_dataset_name(dataset));
  auto& state = *piecewise_state[idx];
  auto mt = main.clamp_max(state.size_table.size(0) - 1), ao = arc.clamp_max(state.size_table.size(1) - 1);
  auto vt = raw_vt.to(slew.options()), size = raw_size.to(slew.options()), cap = raw_cap.to(slew.options());
  auto available = state.vt_available_flat.index_select(0, mt.to(torch::kLong) * state.num_arc_offsets + ao.to(torch::kLong));
  auto candidates = available.any(1);
  auto [low, high] = piecewise_vt_slots(state, mt, ao, vt, available);
  auto same = low == high;
  if (same.all().item<bool>()) {
    auto value = piecewise_size_interp(dataset, state, mt, ao, low, size, slew, cap);
    return torch::where(candidates, torch::nan_to_num(value), torch::zeros_like(value));
  }
  auto different = ~same; const bool all_different = different.all().item<bool>();
  auto diff_idx = all_different ? torch::Tensor() : different.nonzero().squeeze(1);
  auto high_mt = all_different ? mt : mt.index_select(0, diff_idx), high_ao = all_different ? ao : ao.index_select(0, diff_idx);
  auto high_vt = all_different ? high : high.index_select(0, diff_idx), high_size = all_different ? size : size.index_select(0, diff_idx);
  auto high_slew = all_different ? slew : slew.index_select(0, diff_idx), high_cap = all_different ? cap : cap.index_select(0, diff_idx);
  auto joined_mt = torch::cat({mt, high_mt}), joined_ao = torch::cat({ao, high_ao}), joined_vt = torch::cat({low, high_vt});
  auto joined_size = torch::cat({size, high_size}), joined_slew = torch::cat({slew, high_slew}), joined_cap = torch::cat({cap, high_cap});
  auto combined = piecewise_size_interp(dataset, state, joined_mt, joined_ao, joined_vt, joined_size, joined_slew, joined_cap);
  auto value_low = combined.slice(0, 0, size.numel());
  torch::Tensor value_high;
  if (all_different) value_high = combined.slice(0, size.numel());
  else { value_high = value_low.clone(); value_high.index_put_({different}, combined.slice(0, size.numel())); }
  auto vt_low = vt_order_tensor.index({low}), vt_high = vt_order_tensor.index({high}), denom = vt_high - vt_low;
  auto safe = torch::where(denom.abs() < 1e-12, torch::ones_like(denom), denom);
  auto clamped = torch::minimum(torch::maximum(vt, vt_low), vt_high), factor = (clamped - vt_low) / safe;
  auto interpolated = torch::where(denom.abs() < 1e-12, value_low, torch::lerp(value_low, value_high, factor));
  return torch::where(candidates, torch::nan_to_num(interpolated), torch::zeros_like(interpolated));
}

void CellModeling::ensure_query_device(torch::Device device) {
  if (query_device_ && *query_device_ == device) return;
  for (size_t i = 0; i < kDatasetSlotCount; ++i) {
    if (luts_[i].has_value()) ensure_lut_runtime_lookup_cache(static_cast<CellDatasetId>(i));
  }
  for (auto& luts : luts_) {
    if (luts.has_value()) luts->to_device_(device);
  }
  for (auto& state : piecewise_state) {
    if (!state.has_value()) continue;
    for (auto* t : {&state->size_table, &state->arc_index_table, &state->size_count, &state->vt_available})
      *t = t->to(device);
    state->finalize();
  }
  for (auto* tables : {&regression_coeffs_, &piecewise_linear_coeffs_}) {
    for (auto& tensor : *tables) {
      if (tensor.defined()) tensor = tensor.to(device);
    }
  }
  if (vt_order_tensor.defined()) vt_order_tensor = vt_order_tensor.to(device);
  for (auto& lookup : lookup_cache_) {
    if (!lookup.has_value()) continue;
    for (auto* t : {&lookup->trans_dims, &lookup->cap_dims, &lookup->values_3d,
                    &lookup->trans_tables, &lookup->cap_tables, &lookup->coeff_table})
      if (t->defined()) *t = t->to(device);
  }
  query_device_ = device;
}

torch::Tensor CellModeling::forward_dataset(CellDatasetId dataset, const torch::Tensor& main, const torch::Tensor& arc,
    const torch::Tensor& vt, const torch::Tensor& size, const torch::Tensor& slew, const torch::Tensor& cap) {
  ensure_query_device(slew.device());
  if (is_regression_schema()) return regression_forward_dataset(dataset, main, arc, vt, size, slew, cap);
  return torch::nan_to_num(piecewise_forward_dataset(dataset, main.to(torch::kLong), arc.to(torch::kLong), vt, size, slew, cap));
}

torch::Tensor CellModeling::supports_arc_types(const torch::Tensor& main, const torch::Tensor& arc,
    const torch::Tensor& arc_types) {
  TORCH_CHECK(main.defined() && arc.defined() && arc_types.defined()
      && main.dim() == 1 && arc.dim() == 1 && arc_types.dim() == 1,
      "CellModeling support query expects defined 1D tensors");
  TORCH_CHECK(main.numel() == arc.numel() && main.numel() == arc_types.numel(),
      "CellModeling support query length mismatch");
  ensure_query_device(main.device());
  auto result = torch::zeros_like(main.to(torch::kLong), main.options().dtype(torch::kBool));
  if (!main.numel()) return result;
  auto mt = main.to(torch::kLong), ao = arc.to(torch::kLong), types = arc_types.to(torch::kLong);
  for (size_t type = 0; type < kPrimaryDatasets.size(); ++type) {
    auto mask = types == static_cast<int64_t>(type);
    if (!mask.any().item<bool>()) continue;
    auto local_mt = mt.index({mask}), local_ao = ao.index({mask});
    torch::Tensor supported;
    if (is_regression_schema()) {
      const auto& coeff = regression_coeffs_[type];
      if (!coeff.defined() || coeff.dim() != 3 || !coeff.numel()) continue;
      auto in_range = (local_mt >= 0) & (local_mt < coeff.size(0))
          & (local_ao >= 0) & (local_ao < coeff.size(1));
      auto safe_mt = local_mt.clamp(0, std::max<int64_t>(0, coeff.size(0) - 1));
      auto safe_ao = local_ao.clamp(0, std::max<int64_t>(0, coeff.size(1) - 1));
      auto support_table = coeff.abs().sum(-1) > 0;
      supported = support_table.index({safe_mt, safe_ao}) & in_range;
    } else {
      const auto& state = piecewise_state[type];
      if (!state.has_value() || !state->vt_available.defined()
          || state->vt_available.dim() != 3 || !state->vt_available.numel()) continue;
      const auto& available = state->vt_available;
      auto in_range = (local_mt >= 0) & (local_mt < available.size(0))
          & (local_ao >= 0) & (local_ao < available.size(1));
      auto safe_mt = local_mt.clamp(0, std::max<int64_t>(0, available.size(0) - 1));
      auto safe_ao = local_ao.clamp(0, std::max<int64_t>(0, available.size(1) - 1));
      supported = available.index({safe_mt, safe_ao}).any(1) & in_range;
    }
    result.index_put_({mask}, supported);
  }
  return result;
}

CellModelOutputs CellModeling::forward(const torch::Tensor& main, const torch::Tensor& arc, const torch::Tensor& vt,
    const torch::Tensor& size, const torch::Tensor& slew, const torch::Tensor& cap) {
  return {
      forward_dataset(CellDatasetId::kFDelay, main, arc, vt, size, slew, cap),
      forward_dataset(CellDatasetId::kRDelay, main, arc, vt, size, slew, cap),
      forward_dataset(CellDatasetId::kFTrans, main, arc, vt, size, slew, cap),
      forward_dataset(CellDatasetId::kRTrans, main, arc, vt, size, slew, cap),
  };
}

torch::Tensor CellModeling::forward(const torch::Tensor& main, const torch::Tensor& arc, const torch::Tensor& vt,
    const torch::Tensor& size, const torch::Tensor& slew, const torch::Tensor& cap, const torch::Tensor& arc_types) {
  ensure_query_device(slew.device());
  if (!arc_types.numel()) return torch::zeros_like(slew);
  auto types = arc_types.to(torch::kLong).contiguous();
  auto unique_values = sorted_unique(types);
  std::set<int64_t> unique(unique_values.begin(), unique_values.end());
  if (unique.size() == 1) {
    auto type = *unique.begin();
    return type < 0 || type > 3
        ? torch::zeros_like(slew)
        : forward_dataset(kPrimaryDatasets[static_cast<size_t>(type)], main, arc, vt, size, slew, cap);
  }
  auto result = torch::zeros_like(slew);
  for (auto type : unique) {
    if (type < 0 || type > 3) continue;
    auto mask = types == type, mt = main.index({mask}), ao = arc.index({mask});
    auto v = vt.index({mask}), s = size.index({mask}), t = slew.index({mask}), c = cap.index({mask});
    result.index_put_({mask}, forward_dataset(kPrimaryDatasets[static_cast<size_t>(type)], mt, ao, v, s, t, c));
  }
  return result;
}

namespace {

std::string scalar_type_name(torch::ScalarType type) {
  switch (type) {
    case torch::kBool: return "torch.bool";
    case torch::kUInt8: return "torch.uint8";
    case torch::kInt8: return "torch.int8";
    case torch::kInt16: return "torch.int16";
    case torch::kInt32: return "torch.int32";
    case torch::kInt64: return "torch.int64";
    case torch::kFloat16: return "torch.float16";
    case torch::kFloat32: return "torch.float32";
    case torch::kFloat64: return "torch.float64";
    case torch::kComplexFloat: return "torch.complex64";
    case torch::kComplexDouble: return "torch.complex128";
    default: return "torch.unknown";
  }
}

std::string shape_string(const torch::Tensor& tensor) {
  std::ostringstream result;
  result << '(';
  for (int64_t index = 0; index < tensor.dim(); ++index) {
    if (index) result << ", ";
    result << tensor.size(index);
  }
  if (tensor.dim() == 1) result << ',';
  result << ')';
  return result.str();
}

void hash_tensor(Sha256& digest, const torch::Tensor& tensor) {
  const auto cpu = tensor.detach().to(torch::kCPU).contiguous();
  digest.update(shape_string(cpu));
  digest.update(scalar_type_name(cpu.scalar_type()));
  if (cpu.numel()) digest.update(cpu.data_ptr(), static_cast<size_t>(cpu.nbytes()));
}

std::string hash_tensors(const std::vector<torch::Tensor>& tensors) {
  Sha256 digest;
  for (const auto& tensor : tensors) hash_tensor(digest, tensor);
  return digest.digest();
}

std::string hash_vt_order(const std::vector<int64_t>& order) {
  std::ostringstream text;
  text << '[';
  for (size_t index = 0; index < order.size(); ++index) {
    if (index) text << ", ";
    text << order[index];
  }
  text << ']';
  Sha256 digest;
  digest.update(text.str());
  return digest.digest();
}

std::string utc_now() {
  const auto now = std::chrono::system_clock::now();
  const auto time = std::chrono::system_clock::to_time_t(now);
  std::tm value{};
#if defined(_WIN32)
  gmtime_s(&value, &time);
#else
  gmtime_r(&time, &value);
#endif
  std::ostringstream result;
  result << std::put_time(&value, "%Y-%m-%dT%H:%M:%S") << ".000000+00:00";
  return result.str();
}

using TensorMap = std::map<std::string, torch::Tensor>;

TensorMap read_tensor_map(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  TORCH_CHECK(stream, "cannot open CellModeling cache weights: ", path.string());
  std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
  const auto dict = torch::pickle_load(bytes).toGenericDict();
  TensorMap result;
  for (const auto& entry : dict) result.emplace(entry.key().toStringRef(), entry.value().toTensor());
  return result;
}

Params::Json shape_json(const torch::Tensor& tensor) {
  auto shape = Params::Json::array();
  for (const auto size : tensor.sizes()) shape.push_back(size);
  return shape;
}

std::string manifest_mismatch_key(const Params::Json& manifest, const CellModeling::CacheMetadata& metadata,
    const std::string& schema) {
  Params::Json vt_order = Params::Json::array();
  for (const auto value : metadata.vt_order) vt_order.push_back(value);
  const std::vector<std::pair<std::string, Params::Json>> checks = {
      {"lib_hash", metadata.lib_hash}, {"model_version", metadata.model_version},
      {"feature_version", metadata.feature_version}, {"vt_order_hash", metadata.vt_order_hash},
      {"vt_order", vt_order}, {"cell_model_schema", schema},
      {"num_main_ids", metadata.num_main_ids}, {"num_vt_types", metadata.num_vt_types},
      {"num_libcells", metadata.num_libcells}, {"num_arcs", metadata.num_arcs}};
  for (const auto& [key, expected] : checks) {
    if (!manifest.contains(key) || manifest.at(key) != expected) return key;
  }
  return {};
}

bool weight_shapes_match(const Params::Json& manifest, const TensorMap& state) {
  if (!manifest.contains("weight_shapes") || !manifest.at("weight_shapes").is_object()) return false;
  for (const auto& [name, shape] : manifest.at("weight_shapes").items()) {
    const auto found = state.find(name);
    if (found == state.end() || !shape.is_array() || shape.size() != static_cast<size_t>(found->second.dim())) return false;
    for (size_t index = 0; index < shape.size(); ++index) {
      if (shape[index].get<int64_t>() != found->second.size(static_cast<int64_t>(index))) return false;
    }
  }
  return true;
}

}  // namespace

CellModeling::CacheMetadata CellModeling::make_cache_metadata(const torch::Tensor& cells,
    const torch::Tensor& arcs) const {
  CacheMetadata metadata;
  metadata.enabled = !cache_root_.empty();
  auto host_vts = cells.index({torch::indexing::Slice(), 3}).to(torch::kCPU, torch::kLong).contiguous();
  std::set<int64_t> unique_vts;
  for (int64_t index = 0; index < host_vts.numel(); ++index) unique_vts.insert(host_vts[index].item<int64_t>());
  metadata.vt_order.assign(unique_vts.begin(), unique_vts.end());
  metadata.vt_order_hash = hash_vt_order(metadata.vt_order);
  metadata.num_main_ids = cells.numel() ? cells.index({torch::indexing::Slice(), 1}).max().item<int64_t>() + 1 : 0;
  metadata.num_vt_types = static_cast<int64_t>(metadata.vt_order.size());
  metadata.num_libcells = cells.size(0);
  metadata.num_arcs = arcs.size(0);
  std::vector<torch::Tensor> tensors{cells, arcs};
  for (const auto dataset : kPrimaryDatasets) {
    const auto idx = slot(dataset);
    TORCH_CHECK(luts_[idx].has_value(), "missing LUT dataset: ", cell_dataset_name(dataset));
    const auto& lut = *luts_[idx];
    tensors.push_back(lut.flat_luts_values);
    tensors.push_back(lut.flat_luts_trans_table);
    tensors.push_back(lut.flat_luts_cap_table);
    tensors.push_back(lut.flat_luts_dim);
  }
  metadata.lib_hash = hash_tensors(tensors);
  if (metadata.enabled) {
    std::filesystem::path directory = std::filesystem::path(cache_root_) / metadata.lib_hash;
    if (cell_model_schema != "main_id_arc_offset_linear6") directory /= cell_model_schema;
    metadata.cache_dir = directory.string();
    metadata.manifest_path = (directory / "manifest.json").string();
    metadata.weights_path = (directory / "weights.pt").string();
  }
  return metadata;
}

void CellModeling::record_cache_event(const std::string& event, const std::string& cache_dir,
    const std::string& reason) {
  cache_event_ = event;
  cache_reason_ = reason;
  Params::Json entry = Params::Json::object();
  entry["event"] = event;
  entry["reason"] = reason.empty() ? Params::Json(nullptr) : Params::Json(reason);
  entry["cache_dir"] = cache_dir.empty() ? Params::Json(nullptr) : Params::Json(cache_dir);
  cache_history_.push_back(std::move(entry));
}

bool CellModeling::try_load_cache(const CacheMetadata& metadata) {
  if (!metadata.enabled) {
    record_cache_event("disabled", {}, "cache_root_unset");
    return false;
  }
  const std::filesystem::path directory(metadata.cache_dir);
  const std::filesystem::path manifest_path(metadata.manifest_path);
  const std::filesystem::path weights_path(metadata.weights_path);
  std::error_code error;
  if (!std::filesystem::is_directory(directory, error)) {
    record_cache_event("miss", metadata.cache_dir, "cache_dir_missing");
    return false;
  }
  if (!std::filesystem::is_regular_file(manifest_path, error) || !std::filesystem::is_regular_file(weights_path, error)) {
    record_cache_event("miss", metadata.cache_dir,
        !std::filesystem::is_regular_file(manifest_path, error) ? "manifest_missing" : "weights_missing");
    return false;
  }
  try {
    std::ifstream manifest_stream(manifest_path);
    Params::Json manifest;
    manifest_stream >> manifest;
    const auto mismatch_key = manifest_mismatch_key(manifest, metadata, cell_model_schema);
    if (!mismatch_key.empty()) {
      record_cache_event("miss", metadata.cache_dir, "manifest_mismatch:" + mismatch_key);
      return false;
    }
    const auto state = read_tensor_map(weights_path);
    if (!weight_shapes_match(manifest, state)) {
      record_cache_event("miss", metadata.cache_dir, "weight_shape_mismatch");
      return false;
    }
    auto require = [&](const std::string& key) -> torch::Tensor {
      const auto found = state.find(key);
      TORCH_CHECK(found != state.end(), "missing CellModeling cache weight: ", key);
      return found->second.to(torch::kCPU);
    };
    num_libcell_main_ids = metadata.num_main_ids;
    vt_order_tensor = torch::tensor(metadata.vt_order, torch::kFloat32);
    if (is_regression_schema()) {
      regression_coeffs_.fill(torch::Tensor());
      for (const auto dataset : kPrimaryDatasets) {
        regression_coeffs_[slot(dataset)] = require("coeff_" + std::string(cell_dataset_name(dataset)));
      }
      max_arc_offset = regression_coeffs_[slot(CellDatasetId::kFDelay)].size(1);
    } else {
      for (auto& s : piecewise_state) s.reset();
      piecewise_linear_coeffs_.fill(torch::Tensor());
      for (const auto dataset : kPrimaryDatasets) {
        const auto idx = slot(dataset);
        const auto prefix = "piecewise_" + std::string(cell_dataset_name(dataset));
        PiecewiseState state_value;
        state_value.size_table = require(prefix + "_size_table");
        state_value.arc_index_table = require(prefix + "_arc_index_table");
        state_value.size_count = require(prefix + "_size_count");
        state_value.vt_available = require(prefix + "_vt_available");
        state_value.finalize();
        piecewise_state[idx] = std::move(state_value);
        piecewise_linear_coeffs_[idx] = require(prefix + "_coeff");
      }
      max_arc_offset = piecewise_state[slot(CellDatasetId::kFDelay)]->size_table.size(1);
    }
    record_cache_event("hit", metadata.cache_dir);
    return true;
  } catch (const std::exception& error) {
    record_cache_event("miss", metadata.cache_dir, std::string("load_error:") + error.what());
    regression_coeffs_.fill(torch::Tensor());
    for (auto& s : piecewise_state) s.reset();
    piecewise_linear_coeffs_.fill(torch::Tensor());
    return false;
  }
}

void CellModeling::save_cache(const CacheMetadata& metadata) {
  if (!metadata.enabled) {
    record_cache_event("disabled", {}, "cache_root_unset");
    return;
  }
  try {
    std::filesystem::create_directories(metadata.cache_dir);
    c10::Dict<std::string, torch::Tensor> state;
    if (is_regression_schema()) {
      for (const auto dataset : kPrimaryDatasets) {
        const auto name = std::string(cell_dataset_name(dataset));
        const auto& coeff = regression_coeffs_[slot(dataset)];
        state.insert("coeff_" + name, coeff.detach().to(torch::kCPU));
        state.insert("support_" + name, (coeff.abs().sum(-1) > 0).to(torch::kCPU));
      }
    } else {
      for (const auto dataset : kPrimaryDatasets) {
        const auto idx = slot(dataset);
        const auto prefix = "piecewise_" + std::string(cell_dataset_name(dataset));
        const auto& model_state = *piecewise_state[idx];
        state.insert(prefix + "_coeff", piecewise_linear_coeffs_[idx].detach().to(torch::kCPU));
        state.insert(prefix + "_size_table", model_state.size_table.detach().to(torch::kCPU));
        state.insert(prefix + "_arc_index_table", model_state.arc_index_table.detach().to(torch::kCPU));
        state.insert(prefix + "_size_count", model_state.size_count.detach().to(torch::kCPU));
        state.insert(prefix + "_vt_available", model_state.vt_available.detach().to(torch::kCPU));
      }
    }
    const auto bytes = torch::pickle_save(state);
    std::ofstream weights(metadata.weights_path, std::ios::binary);
    TORCH_CHECK(weights, "cannot write CellModeling cache weights: ", metadata.weights_path);
    weights.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    TORCH_CHECK(weights, "cannot finish CellModeling cache weights: ", metadata.weights_path);
    Params::Json manifest = Params::Json::object();
    manifest["lib_hash"] = metadata.lib_hash;
    manifest["model_version"] = metadata.model_version;
    manifest["feature_version"] = metadata.feature_version;
    manifest["vt_order"] = Params::Json::array();
    for (const auto value : metadata.vt_order) manifest["vt_order"].push_back(value);
    manifest["vt_order_hash"] = metadata.vt_order_hash;
    manifest["num_main_ids"] = metadata.num_main_ids;
    manifest["num_vt_types"] = metadata.num_vt_types;
    manifest["num_libcells"] = metadata.num_libcells;
    manifest["num_arcs"] = metadata.num_arcs;
    manifest["created_at"] = utc_now();
    manifest["cell_model_schema"] = cell_model_schema;
    manifest["log_leakage_coord_stats"] = Params::Json::object();
    manifest["weight_shapes"] = Params::Json::object();
    for (const auto& entry : state) manifest["weight_shapes"][entry.key()] = shape_json(entry.value());
    std::ofstream manifest_stream(metadata.manifest_path);
    TORCH_CHECK(manifest_stream, "cannot write CellModeling cache manifest: ", metadata.manifest_path);
    manifest_stream << manifest.dump(2) << '\n';
    TORCH_CHECK(manifest_stream, "cannot finish CellModeling cache manifest: ", metadata.manifest_path);
    record_cache_event("write", metadata.cache_dir);
  } catch (const std::exception&) {
    // Unwritable cache is treated as a warning and continues with the fitted model.
  }
}

Params::Json CellModeling::cache_summary() const {
  Params::Json result = Params::Json::object();
  result["cache_event"] = cache_event_.empty() ? Params::Json(nullptr) : Params::Json(cache_event_);
  result["cache_reason"] = cache_reason_.empty() ? Params::Json(nullptr) : Params::Json(cache_reason_);
  result["cache_history"] = cache_history_;
  result["cache_dir"] = cache_metadata_.cache_dir.empty() ? Params::Json(nullptr) : Params::Json(cache_metadata_.cache_dir);
  result["manifest_path"] = cache_metadata_.manifest_path.empty() ? Params::Json(nullptr) : Params::Json(cache_metadata_.manifest_path);
  result["weights_path"] = cache_metadata_.weights_path.empty() ? Params::Json(nullptr) : Params::Json(cache_metadata_.weights_path);
  std::error_code error;
  result["manifest_exists"] = !cache_metadata_.manifest_path.empty() && std::filesystem::is_regular_file(cache_metadata_.manifest_path, error);
  error.clear();
  result["weights_exists"] = !cache_metadata_.weights_path.empty() && std::filesystem::is_regular_file(cache_metadata_.weights_path, error);
  error.clear();
  result["cache_dir_exists"] = !cache_metadata_.cache_dir.empty() && std::filesystem::is_directory(cache_metadata_.cache_dir, error);
  result["lib_hash"] = cache_metadata_.lib_hash.empty() ? Params::Json(nullptr) : Params::Json(cache_metadata_.lib_hash);
  result["model_version"] = cache_metadata_.model_version;
  result["feature_version"] = cache_metadata_.feature_version;
  result["vt_order_hash"] = cache_metadata_.vt_order_hash;
  result["num_main_ids"] = cache_metadata_.num_main_ids;
  result["num_vt_types"] = cache_metadata_.num_vt_types;
  result["num_libcells"] = cache_metadata_.num_libcells;
  result["num_arcs"] = cache_metadata_.num_arcs;
  result["cell_model_schema"] = cell_model_schema;
  result["log_leakage_coord_stats"] = Params::Json::object();
  return result;
}

}  // namespace ecc_placeopt::ops
