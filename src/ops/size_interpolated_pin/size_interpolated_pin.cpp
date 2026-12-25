// ops/size_interpolated_pin: size_interpolated_pin_op.py, candidate_weights.py
// and sizing_limit_utils.py.
//
// size_interpolated_pin_op.py: original native CPU Function/Module contract.

#include <ecc_placeopt/ops/size_interpolated_pin/size_interpolated_pin.h>

#include <ecc_placeopt/device_dispatch.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <set>
#include <utility>
#include <vector>

at::Tensor size_interpolated_pin_forward_cpp(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> size_interpolated_pin_backward_cpp(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor);

#if ECC_PLACEOPT_HAS_CUDA
at::Tensor size_interpolated_pin_forward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> size_interpolated_pin_backward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor);

#endif

namespace ecc_placeopt::ops {
namespace {
class SizeInterpolatedPinFunction : public torch::autograd::Function<SizeInterpolatedPinFunction> {
 public:
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, torch::Tensor local_sizes, torch::Tensor vt_probs,
      torch::Tensor candidate_sizes, torch::Tensor candidate_ids, torch::Tensor dims, torch::Tensor pin_values, torch::Tensor current_values) {
    local_sizes = local_sizes.contiguous(); vt_probs = vt_probs.contiguous(); candidate_sizes = candidate_sizes.contiguous();
    candidate_ids = candidate_ids.to(torch::kLong).contiguous(); dims = dims.to(torch::kInt32).contiguous();
    pin_values = pin_values.contiguous(); current_values = current_values.contiguous();
    auto output = ECC_PLACEOPT_NATIVE_DISPATCH(local_sizes, size_interpolated_pin_forward_cpp, size_interpolated_pin_forward_cuda, local_sizes, vt_probs, candidate_sizes, candidate_ids, dims, pin_values, current_values);
    ctx->save_for_backward({local_sizes, vt_probs, candidate_sizes, candidate_ids, dims, pin_values, current_values});
    return output;
  }
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list gradients) {
    auto s = ctx->get_saved_variables();
    return ECC_PLACEOPT_NATIVE_DISPATCH(s[0], size_interpolated_pin_backward_cpp, size_interpolated_pin_backward_cuda, gradients[0].contiguous(), s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
  }
};
}  // namespace

torch::Tensor size_interpolated_pin(torch::Tensor local_sizes, torch::Tensor vt_probs, torch::Tensor candidate_sizes,
    torch::Tensor candidate_ids, torch::Tensor dims, torch::Tensor pin_values, torch::Tensor current_values) {
  return SizeInterpolatedPinFunction::apply(local_sizes, vt_probs, candidate_sizes, candidate_ids, dims, pin_values, current_values);
}


torch::Tensor sizing_pin_candidate_weights(const torch::Tensor& sizes, const torch::Tensor& vt,
    const torch::Tensor& candidate_sizes, const torch::Tensor& candidate_vts, double temperature) {
  auto vt_scores = vt.index_select(1, candidate_vts.to(torch::kLong)).clamp_min(1e-9);
  auto size_scores = -temperature * torch::abs(sizes.unsqueeze(1) - candidate_sizes.unsqueeze(0));
  return torch::softmax(torch::log(vt_scores) + size_scores, 1);
}


namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(const Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void add_profile_ms(bool enabled, double* field, const Clock::time_point start) {
  if (enabled) *field += elapsed_ms(start);
}

torch::Tensor vt_probability_rows(const torch::Tensor& vt_var, const torch::Tensor& node_ids,
    int64_t num_vt_classes, torch::Device device, torch::ScalarType dtype) {
  if (!vt_var.defined()) return {};
  auto values = vt_var.to(device).contiguous();
  if (values.dim() == 2) {
    auto rows = values.index_select(0, node_ids).to(dtype);
    if (rows.size(1) < num_vt_classes) {
      auto padded = torch::zeros({rows.size(0), num_vt_classes}, rows.options());
      padded.index_put_({torch::indexing::Slice(), torch::indexing::Slice(0, rows.size(1))}, rows);
      return padded;
    }
    return rows.index({torch::indexing::Slice(), torch::indexing::Slice(0, num_vt_classes)});
  }
  if (values.dim() != 1) return {};
  auto result = torch::zeros({node_ids.numel(), num_vt_classes},
      torch::TensorOptions().dtype(dtype).device(device));
  auto indices = values.index_select(0, node_ids).to(torch::kLong);
  auto good = (indices >= 0) & (indices < num_vt_classes);
  if (good.any().item<bool>()) {
    auto positions = torch::nonzero(good).squeeze(1);
    result.index_put_({positions, indices.index_select(0, positions)}, 1.0);
  }
  return result;
}

}  // namespace

Params::Json SizingLimitProfile::to_json() const {
  return {
      {"enabled", enabled},
      {"calls", calls},
      {"properties", properties},
      {"active_pins", active_pins},
      {"cache_builds", cache_builds},
      {"payload_builds", payload_builds},
      {"total_ms", total_ms},
      {"current_values_ms", current_values_ms},
      {"vt_probs_ms", vt_probs_ms},
      {"pack_ms", pack_ms},
      {"op_ms", op_ms},
      {"scatter_ms", scatter_ms},
  };
}

void SizingLimitCache::reset_profile() {
  const bool enabled = profile_.enabled;
  const auto cache_builds = profile_.cache_builds;
  const auto payload_builds = profile_.payload_builds;
  profile_ = SizingLimitProfile{};
  profile_.enabled = enabled;
  profile_.cache_builds = cache_builds;
  profile_.payload_builds = payload_builds;
}

SizingLimitCache::SizingLimitCache(const torch::Tensor& pin2node_map, const torch::Tensor& inst_main_id,
    const torch::Tensor& inst_libcell_offset, const torch::Tensor& inst_is_sizeable,
    const torch::Tensor& pin_2_libpin_offset, const torch::Tensor& main_id_2_cell_id_start,
    const torch::Tensor& cell_id_2_libpin_id_start, const torch::Tensor& flat_libcell_info,
    bool profile_enabled) {
  TORCH_CHECK(pin2node_map.defined() && pin2node_map.dim() == 1,
      "invalid pin/node mapping tensors");
  TORCH_CHECK(inst_main_id.defined() && inst_main_id.dim() == 1 && inst_libcell_offset.defined()
      && inst_libcell_offset.dim() == 1, "invalid instance mapping tensors");
  TORCH_CHECK(pin_2_libpin_offset.defined() && pin_2_libpin_offset.numel() == pin2node_map.numel(),
      "pin offset length mismatch");
  TORCH_CHECK(main_id_2_cell_id_start.defined() && main_id_2_cell_id_start.dim() == 1
      && cell_id_2_libpin_id_start.defined() && cell_id_2_libpin_id_start.dim() == 1,
      "invalid sizing-limit index tensor rank");
  TORCH_CHECK(flat_libcell_info.defined() && flat_libcell_info.dim() == 2 && flat_libcell_info.size(1) >= 4,
      "flat_libcell_info must have four columns");
  TORCH_CHECK(inst_main_id.numel() == inst_libcell_offset.numel(), "instance mapping length mismatch");
  if (inst_is_sizeable.defined()) {
    TORCH_CHECK(inst_is_sizeable.numel() == inst_main_id.numel(), "inst_is_sizeable length mismatch");
  }

  profile_.enabled = profile_enabled;
  const auto device = pin2node_map.device();
  pin_nodes_ = pin2node_map.to(device).to(torch::kLong).contiguous();
  auto main_ids = inst_main_id.to(device).to(torch::kLong).contiguous();
  auto offsets = pin_2_libpin_offset.to(device).to(torch::kLong).contiguous();
  auto instance_offsets = inst_libcell_offset.to(device).to(torch::kLong).contiguous();
  auto main_starts = main_id_2_cell_id_start.to(device).to(torch::kLong).contiguous();
  auto cell_starts = cell_id_2_libpin_id_start.to(device).to(torch::kLong).contiguous();
  auto pin_main_ids = main_ids.index_select(0, pin_nodes_);

  auto mapped_inst = (pin_main_ids >= 0) & (offsets >= 0)
      & (pin_main_ids + 1 < main_starts.numel());
  inst_pins_mask_ = mapped_inst;
  has_inst_pins_ = mapped_inst.any().item<bool>();
  pin2libpin_flat_ids_ = torch::zeros({pin_nodes_.numel()},
      torch::TensorOptions().dtype(torch::kLong).device(device));
  auto valid_ids = torch::nonzero(mapped_inst).squeeze(1);
  if (valid_ids.numel()) {
    auto valid_nodes = pin_nodes_.index_select(0, valid_ids);
    auto valid_main = pin_main_ids.index_select(0, valid_ids);
    auto valid_cells = main_starts.index_select(0, valid_main)
        + instance_offsets.index_select(0, valid_nodes);
    TORCH_CHECK(valid_cells.min().item<int64_t>() >= 0 && valid_cells.max().item<int64_t>() < cell_starts.numel(),
        "cell mapping is out of range");
    auto valid_libpins = cell_starts.index_select(0, valid_cells)
        + offsets.index_select(0, valid_ids);
    pin2libpin_flat_ids_.index_put_({valid_ids}, valid_libpins);
  }

  sizeable_mask_ = mapped_inst;
  if (inst_is_sizeable.defined()) {
    sizeable_mask_ = sizeable_mask_ & inst_is_sizeable.to(device).to(torch::kBool).index_select(0, pin_nodes_);
  }
  local_pin_ids_ = torch::nonzero(sizeable_mask_).squeeze(1);
  local_pin_nodes_ = pin_nodes_.index_select(0, local_pin_ids_);
  has_sizeable_ = local_pin_ids_.numel() > 0;

  auto cells = flat_libcell_info.to(torch::kCPU).to(torch::kFloat64).contiguous();
  const int64_t num_cells = cells.size(0);
  if (num_cells > 0) {
    num_vt_classes_ = std::max<int64_t>(0, cells.index({torch::indexing::Slice(), 3}).max().item<int64_t>() + 1);
  }
  if (!has_sizeable_ || num_vt_classes_ <= 0) {
    candidate_sizes_ = torch::empty({0, num_vt_classes_, 0},
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
    candidate_libpin_ids_ = torch::empty({0, num_vt_classes_, 0},
        torch::TensorOptions().dtype(torch::kLong).device(device));
    actual_dims_ = torch::empty({0, num_vt_classes_},
        torch::TensorOptions().dtype(torch::kInt32).device(device));
    if (profile_.enabled) profile_.cache_builds = 1;
    return;
  }

  auto starts_cpu = main_starts.to(torch::kCPU).contiguous();
  auto cell_starts_cpu = cell_starts.to(torch::kCPU).contiguous();
  auto local_main_cpu = pin_main_ids.index_select(0, local_pin_ids_).to(torch::kCPU).contiguous();
  auto local_offsets_cpu = offsets.index_select(0, local_pin_ids_).to(torch::kCPU).contiguous();

  const int64_t rows = local_pin_ids_.numel();
  const int64_t num_mains = std::max<int64_t>(0, starts_cpu.numel() - 1);
  const auto* starts_ptr = starts_cpu.data_ptr<int64_t>();
  const auto* cell_starts_ptr = cell_starts_cpu.data_ptr<int64_t>();
  const auto* local_main_ptr = local_main_cpu.data_ptr<int64_t>();
  const auto* local_offsets_ptr = local_offsets_cpu.data_ptr<int64_t>();
  const auto cells_acc = cells.accessor<double, 2>();

  std::vector<char> main_seen(static_cast<size_t>(num_mains), 0);
  std::vector<int64_t> unique_main_ids;
  unique_main_ids.reserve(static_cast<size_t>(std::min<int64_t>(num_mains, rows)));
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t mid = local_main_ptr[row];
    if (!main_seen[static_cast<size_t>(mid)]) {
      main_seen[static_cast<size_t>(mid)] = 1;
      unique_main_ids.push_back(mid);
    }
  }

  struct CandidateGroup {
    int64_t vt = 0;
    std::vector<std::pair<double, int64_t>> entries;
  };
  std::vector<CandidateGroup> groups;
  std::vector<std::pair<size_t, size_t>> group_ranges(static_cast<size_t>(num_mains), {0, 0});
  int64_t kmax = 0;
  for (const auto main_id : unique_main_ids) {
    const auto begin = starts_ptr[main_id];
    const auto end = starts_ptr[main_id + 1];
    const size_t group_begin = groups.size();
    for (int64_t vt = 0; vt < num_vt_classes_; ++vt) {
      CandidateGroup group{vt, {}};
      for (int64_t cell = begin; cell < end; ++cell) {
        if (static_cast<int64_t>(cells_acc[cell][3]) != vt) continue;
        group.entries.emplace_back(cells_acc[cell][2], cell_starts_ptr[cell]);
      }
      std::sort(group.entries.begin(), group.entries.end(), [](const auto& left, const auto& right) {
        if (left.first != right.first) return left.first < right.first;
        return left.second < right.second;
      });
      kmax = std::max<int64_t>(kmax, group.entries.size());
      if (!group.entries.empty()) groups.push_back(std::move(group));
    }
    group_ranges[static_cast<size_t>(main_id)] = {group_begin, groups.size()};
  }

  std::vector<float> size_values(static_cast<size_t>(rows * num_vt_classes_ * kmax), 0.f);
  std::vector<int64_t> libpin_values(static_cast<size_t>(rows * num_vt_classes_ * kmax), -1);
  std::vector<int32_t> dim_values(static_cast<size_t>(rows * num_vt_classes_), 0);
  for (int64_t row = 0; row < rows; ++row) {
    const auto [gb, ge] = group_ranges[static_cast<size_t>(local_main_ptr[row])];
    const auto offset = local_offsets_ptr[row];
    for (size_t gi = gb; gi < ge; ++gi) {
      const auto& group = groups[gi];
      const auto dim = static_cast<int32_t>(group.entries.size());
      dim_values[static_cast<size_t>(row * num_vt_classes_ + group.vt)] = dim;
      const auto base_flat = (row * num_vt_classes_ + group.vt) * kmax;
      for (int64_t index = 0; index < dim; ++index) {
        const auto flat = static_cast<size_t>(base_flat + index);
        size_values[flat] = static_cast<float>(group.entries[index].first);
        libpin_values[flat] = group.entries[index].second + offset;
      }
    }
  }
  candidate_sizes_ = torch::from_blob(size_values.data(), {rows, num_vt_classes_, kmax}, torch::kFloat32).clone().to(device);
  candidate_libpin_ids_ = torch::from_blob(libpin_values.data(), {rows, num_vt_classes_, kmax}, torch::kInt64).clone().to(device);
  actual_dims_ = torch::from_blob(dim_values.data(), {rows, num_vt_classes_}, torch::kInt32).clone().to(device);
  if (profile_.enabled) {
    profile_.cache_builds = 1;
    profile_.payload_builds = 1;
  }
}

void SizingLimitCache::warmup() const {
  // The constructor materializes the complete native payload.  Keeping this
  // method explicit mirrors the Python warm-up hook and leaves room for lazy
  // construction without changing callers.
}

std::vector<torch::Tensor> SizingLimitCache::compute(const std::vector<torch::Tensor>& flat_pin_values_list,
    const torch::Tensor& size_var, const torch::Tensor& vt_var, const torch::Tensor& pin_mask) {
  if (flat_pin_values_list.empty()) return {};
  const auto total_start = Clock::now();
  if (profile_.enabled) {
    ++profile_.calls;
    profile_.properties += static_cast<int64_t>(flat_pin_values_list.size());
  }
  const auto pin_count = pin_nodes_.numel();
  std::vector<torch::Tensor> outputs;
  outputs.reserve(flat_pin_values_list.size());
  const auto current_start = Clock::now();
  for (const auto& property : flat_pin_values_list) {
    TORCH_CHECK(property.defined() && property.dim() == 1, "flat pin properties must be 1D tensors");
    const auto dtype = property.is_floating_point() ? property.scalar_type() : torch::kFloat32;
    auto options = property.options().device(pin_nodes_.device()).dtype(dtype);
    auto current = torch::zeros({pin_count}, options);
    if (has_inst_pins_) {
      auto source = property.to(options).contiguous();
      auto libpin_ids = pin2libpin_flat_ids_.index({inst_pins_mask_});
      current.index_put_({inst_pins_mask_}, source.index_select(0, libpin_ids));
    }
    outputs.push_back(std::move(current));
  }
  add_profile_ms(profile_.enabled, &profile_.current_values_ms, current_start);
  if (!size_var.defined() || !vt_var.defined() || !has_sizeable_ || num_vt_classes_ <= 0) {
    if (profile_.enabled) profile_.total_ms += elapsed_ms(total_start);
    return outputs;
  }

  auto local_pin_ids = local_pin_ids_;
  auto local_pin_nodes = local_pin_nodes_;
  auto candidate_sizes = candidate_sizes_;
  auto candidate_libpin_ids = candidate_libpin_ids_;
  auto actual_dims = actual_dims_;
  if (pin_mask.defined()) {
    auto active = pin_mask.to(pin_nodes_.device()).to(torch::kBool).reshape({-1});
    TORCH_CHECK(active.numel() == pin_count, "pin_mask length must match the design pin count");
    auto active_local = active.index_select(0, local_pin_ids_);
    if (!active_local.any().item<bool>()) {
      if (profile_.enabled) profile_.total_ms += elapsed_ms(total_start);
      return outputs;
    }
    auto positions = torch::nonzero(active_local).squeeze(1);
    local_pin_ids = local_pin_ids_.index_select(0, positions);
    local_pin_nodes = local_pin_nodes_.index_select(0, positions);
    candidate_sizes = candidate_sizes_.index_select(0, positions);
    candidate_libpin_ids = candidate_libpin_ids_.index_select(0, positions);
    actual_dims = actual_dims_.index_select(0, positions);
  }
  if (profile_.enabled) profile_.active_pins += local_pin_ids.numel();

  auto size_values = size_var.to(pin_nodes_.device()).contiguous();
  auto vt_values = vt_var.to(pin_nodes_.device()).contiguous();
  TORCH_CHECK(size_values.dim() == 1 && size_values.numel() > local_pin_nodes.max().item<int64_t>(),
      "size_var must contain one value per node");
  for (std::size_t property_index = 0; property_index < flat_pin_values_list.size(); ++property_index) {
    const auto probability_start = Clock::now();
    auto& output = outputs[property_index];
    auto probabilities = vt_probability_rows(vt_values, local_pin_nodes, num_vt_classes_,
        pin_nodes_.device(), output.scalar_type());
    add_profile_ms(profile_.enabled, &profile_.vt_probs_ms, probability_start);
    if (!probabilities.defined()) continue;
    const auto pack_start = Clock::now();
    auto local_sizes = size_values.index_select(0, local_pin_nodes).to(output.scalar_type());
    auto values = flat_pin_values_list[property_index].to(output.options()).reshape({1, -1});
    auto current_active = output.index_select(0, local_pin_ids).reshape({1, -1});
    auto typed_sizes = candidate_sizes.to(output.scalar_type());
    add_profile_ms(profile_.enabled, &profile_.pack_ms, pack_start);
    const auto op_start = Clock::now();
    auto interpolated = size_interpolated_pin(local_sizes, probabilities, typed_sizes,
        candidate_libpin_ids, actual_dims, values, current_active).squeeze(0);
    add_profile_ms(profile_.enabled, &profile_.op_ms, op_start);
    const auto scatter_start = Clock::now();
    output.index_put_({local_pin_ids}, interpolated);
    add_profile_ms(profile_.enabled, &profile_.scatter_ms, scatter_start);
  }
  if (profile_.enabled) profile_.total_ms += elapsed_ms(total_start);
  return outputs;
}

std::vector<torch::Tensor> SizingLimitCache::compute_candidate_properties(
    const std::vector<torch::Tensor>& flat_pin_values_list, const torch::Tensor& size_var,
    const torch::Tensor& vt_var, const torch::Tensor& pin_mask) {
  if (flat_pin_values_list.empty()) return {};
  const auto pin_count = pin_nodes_.numel();
  std::vector<torch::Tensor> outputs;
  outputs.reserve(flat_pin_values_list.size());
  for (const auto& property : flat_pin_values_list) {
    TORCH_CHECK(property.defined() && property.dim() == 1, "flat pin properties must be 1D tensors");
    const auto dtype = property.is_floating_point() ? property.scalar_type() : torch::kFloat32;
    auto options = property.options().device(pin_nodes_.device()).dtype(dtype);
    auto current = torch::zeros({pin_count}, options);
    if (has_inst_pins_) {
      auto source = property.to(options).contiguous();
      auto libpin_ids = pin2libpin_flat_ids_.index({inst_pins_mask_});
      current.index_put_({inst_pins_mask_}, source.index_select(0, libpin_ids));
    }
    outputs.push_back(std::move(current));
  }
  if (!size_var.defined() || !vt_var.defined() || !has_sizeable_ || num_vt_classes_ <= 0
      || candidate_sizes_.numel() == 0) return outputs;

  auto local_pin_ids = local_pin_ids_;
  auto local_pin_nodes = local_pin_nodes_;
  auto candidate_sizes = candidate_sizes_;
  auto candidate_libpin_ids = candidate_libpin_ids_;
  auto actual_dims = actual_dims_;
  if (pin_mask.defined()) {
    auto active = pin_mask.to(pin_nodes_.device()).to(torch::kBool).reshape({-1});
    TORCH_CHECK(active.numel() == pin_count, "pin_mask length must match the design pin count");
    auto active_local = active.index_select(0, local_pin_ids_);
    if (!active_local.any().item<bool>()) return outputs;
    auto positions = torch::nonzero(active_local).squeeze(1);
    local_pin_ids = local_pin_ids_.index_select(0, positions);
    local_pin_nodes = local_pin_nodes_.index_select(0, positions);
    candidate_sizes = candidate_sizes_.index_select(0, positions);
    candidate_libpin_ids = candidate_libpin_ids_.index_select(0, positions);
    actual_dims = actual_dims_.index_select(0, positions);
  }

  auto size_values = size_var.to(pin_nodes_.device()).contiguous();
  auto vt_values = vt_var.to(pin_nodes_.device()).contiguous();
  TORCH_CHECK(size_values.dim() == 1 && size_values.numel() > local_pin_nodes.max().item<int64_t>(),
      "size_var must contain one value per node");
  auto probabilities = vt_probability_rows(vt_values, local_pin_nodes, num_vt_classes_,
      pin_nodes_.device(), outputs.front().scalar_type());
  if (!probabilities.defined()) return outputs;

  const auto rows = local_pin_nodes.numel(), width = candidate_sizes.size(2);
  auto options = outputs.front().options();
  auto sizes = candidate_sizes.to(options).reshape({rows, num_vt_classes_ * width});
  auto ids = candidate_libpin_ids.reshape({rows, num_vt_classes_ * width});
  auto dims = actual_dims.to(torch::kLong).unsqueeze(2);
  auto slot = torch::arange(width, dims.options()).reshape({1, 1, width});
  auto valid = (slot < dims).expand({rows, num_vt_classes_, width}).reshape({rows, num_vt_classes_ * width});
  auto vt_codes = torch::arange(num_vt_classes_, options.dtype(torch::kLong)).reshape({1, num_vt_classes_, 1})
      .expand({rows, num_vt_classes_, width}).reshape({rows, num_vt_classes_ * width});
  auto vt_scores = probabilities.to(options).gather(1, vt_codes);
  auto local_size = size_values.index_select(0, local_pin_nodes).to(options).unsqueeze(1);
  auto logits = torch::log(vt_scores.clamp_min(1e-9)) - 4.0 * torch::abs(local_size - sizes);
  logits = torch::where(valid, logits, torch::full_like(logits, -INFINITY));
  auto weights = torch::softmax(logits, 1);
  auto safe_ids = ids.clamp_min(0);
  for (std::size_t property_index = 0; property_index < flat_pin_values_list.size(); ++property_index) {
    auto values = flat_pin_values_list[property_index].to(options).index_select(0, safe_ids.reshape(-1))
        .reshape({rows, num_vt_classes_ * width});
    auto weighted = (weights * values).sum(1);
    outputs[property_index].index_put_({local_pin_ids}, weighted);
  }
  return outputs;
}

torch::Tensor pin_property_at_size(const torch::Tensor& flat_pin_values,
    const torch::Tensor& flat_libcell_info, const torch::Tensor& main_id_2_cell_id_start,
    const torch::Tensor& cell_id_2_libpin_id_start, int64_t main_id, int64_t pin_offset,
    const torch::Tensor& size_value, const torch::Tensor& vt_probs) {
  TORCH_CHECK(flat_pin_values.dim() == 2 && flat_libcell_info.dim() == 2 && flat_libcell_info.size(1) >= 4,
      "invalid sizing-limit tensor rank/shape");
  TORCH_CHECK(main_id_2_cell_id_start.dim() == 1 && cell_id_2_libpin_id_start.dim() == 1,
      "invalid sizing-limit index tensor rank");
  TORCH_CHECK(vt_probs.dim() == 1, "vt_probs must be 1D");
  TORCH_CHECK(size_value.numel() == 1, "size_value must be scalar");
  TORCH_CHECK(main_id >= 0 && main_id + 1 < main_id_2_cell_id_start.numel(), "main_id out of range");
  auto starts = main_id_2_cell_id_start.to(torch::kLong).contiguous();
  const auto begin = starts[main_id].item<int64_t>(), end = starts[main_id + 1].item<int64_t>();
  if (end <= begin) return torch::empty({0}, flat_pin_values.options());
  const auto num_vts = vt_probs.numel();
  TORCH_CHECK(num_vts > 0, "vt_probs must contain at least one class");
  const auto dtype = flat_pin_values.options();
  auto cells = flat_libcell_info.to(torch::kCPU).contiguous();
  auto offsets = cell_id_2_libpin_id_start.to(torch::kLong).contiguous();
  std::vector<std::vector<std::pair<double, int64_t>>> candidates(static_cast<size_t>(num_vts));
  for (int64_t cell = begin; cell < end; ++cell) {
    const auto vt = static_cast<int64_t>(cells[cell][3].item<double>());
    if (vt < 0 || vt >= num_vts) continue;
    const auto size = cells[cell][2].item<double>();
    const auto libpin = offsets[cell].item<int64_t>() + pin_offset;
    candidates[static_cast<size_t>(vt)].emplace_back(size, libpin);
  }
  int64_t kmax = 0;
  for (auto& group : candidates) {
    std::sort(group.begin(), group.end(), [](const auto& left, const auto& right) {
      if (left.first != right.first) return left.first < right.first;
      return left.second < right.second;
    });
    kmax = std::max<int64_t>(kmax, group.size());
  }
  if (kmax == 0) return torch::empty({0}, flat_pin_values.options());
  auto local_size = size_value.to(dtype).reshape({1});
  auto probabilities = vt_probs.to(dtype).reshape({1, num_vts});
  auto candidate_sizes = torch::zeros({1, num_vts, kmax}, dtype);
  auto candidate_ids = torch::full({1, num_vts, kmax}, -1, torch::TensorOptions().dtype(torch::kLong));
  auto actual_dims = torch::zeros({1, num_vts}, torch::TensorOptions().dtype(torch::kInt32));
  for (int64_t vt = 0; vt < num_vts; ++vt) {
    const auto& group = candidates[static_cast<size_t>(vt)];
    actual_dims[0][vt] = static_cast<int32_t>(group.size());
    for (int64_t index = 0; index < static_cast<int64_t>(group.size()); ++index) {
      candidate_sizes[0][vt][index] = group[static_cast<size_t>(index)].first;
      candidate_ids[0][vt][index] = group[static_cast<size_t>(index)].second;
    }
  }
  auto current = torch::zeros({flat_pin_values.size(0), 1}, dtype);
  return size_interpolated_pin(local_size, probabilities, candidate_sizes, candidate_ids,
      actual_dims, flat_pin_values.to(dtype), current).squeeze(1);
}

std::vector<torch::Tensor> compute_size_interpolated_pin_properties(
    const std::vector<torch::Tensor>& flat_pin_values_list, const torch::Tensor& pin2node_map,
    const torch::Tensor& inst_main_id, const torch::Tensor& inst_libcell_offset,
    const torch::Tensor& inst_is_sizeable, const torch::Tensor& pin_2_libpin_offset,
    const torch::Tensor& main_id_2_cell_id_start, const torch::Tensor& cell_id_2_libpin_id_start,
    const torch::Tensor& flat_libcell_info, const torch::Tensor& size_var, const torch::Tensor& vt_var,
    const torch::Tensor& pin_mask) {
  if (flat_pin_values_list.empty()) return {};
  SizingLimitCache cache(pin2node_map, inst_main_id, inst_libcell_offset, inst_is_sizeable,
      pin_2_libpin_offset, main_id_2_cell_id_start, cell_id_2_libpin_id_start, flat_libcell_info);
  return cache.compute(flat_pin_values_list, size_var, vt_var, pin_mask);
}

}  // namespace ecc_placeopt::ops
