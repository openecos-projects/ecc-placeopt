// Native core of dreamplace/ops/gate_projection/gate_projection.py.

#include <ecc_placeopt/ops/gate_projection/gate_projection.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace ecc_placeopt::ops {
namespace {

void validate_data(const GateProjectionData& data) {
  TORCH_CHECK(data.inst_main_id.defined() && data.inst_main_id.dim() == 1,
              "gate projection requires inst_main_id");
  const auto instances = data.inst_main_id.numel();
  for (const auto& [name, value] : std::initializer_list<std::pair<const char*, torch::Tensor>>{
           {"inst_cell_id", data.inst_cell_id}, {"inst_libcell_offset", data.inst_libcell_offset},
           {"inst_is_sizeable", data.inst_is_sizeable}, {"inst_size_lower", data.inst_size_lower},
           {"inst_size_upper", data.inst_size_upper}, {"inst_vt_mask", data.inst_vt_mask}}) {
    TORCH_CHECK(value.defined() && value.dim() >= 1 && value.size(0) == instances,
                "gate projection ", name, " must have one row per instance");
  }
  TORCH_CHECK(data.inst_cell_id.dim() == 1 && data.inst_libcell_offset.dim() == 1
                  && data.inst_is_sizeable.dim() == 1 && data.inst_size_lower.dim() == 1
                  && data.inst_size_upper.dim() == 1,
              "gate projection instance metadata must be one-dimensional");
  TORCH_CHECK(data.inst_vt_mask.dim() == 2,
              "gate projection inst_vt_mask must be two-dimensional");
  TORCH_CHECK(data.main_id_2_cell_id_start.defined() && data.main_id_2_cell_id_start.dim() == 1,
              "gate projection requires main_id_2_cell_id_start");
  TORCH_CHECK(data.flat_libcell_info.defined() && data.flat_libcell_info.dim() == 2
                  && data.flat_libcell_info.size(1) >= 4,
              "gate projection requires flat_libcell_info with four columns");
  if (data.flat_libcell_leakage.defined()) {
    TORCH_CHECK(data.flat_libcell_leakage.dim() == 1
                    && data.flat_libcell_leakage.numel() == data.flat_libcell_info.size(0),
                "gate projection flat_libcell_leakage length mismatch");
  }
  if (data.flat_libcell_dont_use.defined() && data.flat_libcell_dont_use.numel() > 0) {
    TORCH_CHECK(data.flat_libcell_dont_use.dim() == 1
                    && data.flat_libcell_dont_use.numel() == data.flat_libcell_info.size(0),
                "gate projection flat_libcell_dont_use length mismatch");
  }
}

torch::Tensor select_inst_ids(const GateProjectionData& data, const torch::Tensor& inst_ids) {
  if (inst_ids.defined()) {
    TORCH_CHECK(inst_ids.dim() == 1, "gate projection inst_ids must be one-dimensional");
    auto ids = inst_ids.to(data.inst_main_id.device(), torch::kLong).contiguous();
    if (ids.numel()) {
      TORCH_CHECK(ids.min().item<int64_t>() >= 0 && ids.max().item<int64_t>() < data.inst_main_id.numel(),
                  "gate projection inst_ids are out of range");
    }
    return ids;
  }
  return torch::arange(data.inst_main_id.numel(),
                       data.inst_main_id.options().dtype(torch::kLong));
}

torch::Tensor gather_current_leakage(const GateProjectionData& data,
                                     const torch::Tensor& current_cells,
                                     const torch::Tensor& reference) {
  auto result = torch::zeros_like(reference);
  if (!data.flat_libcell_leakage.defined() || !current_cells.numel()) return result;
  auto valid = current_cells >= 0;
  if (!valid.any().item<bool>()) return result;
  auto cells = current_cells.clamp(0, data.flat_libcell_leakage.numel() - 1);
  auto values = data.flat_libcell_leakage.to(reference).index_select(0, cells);
  return result.index_copy(0, torch::nonzero(valid).flatten(),
                           values.index_select(0, torch::nonzero(valid).flatten()));
}

torch::Tensor cpu_long(const torch::Tensor& value) {
  return value.detach().to(torch::kCPU, torch::kLong).contiguous();
}

torch::Tensor cpu_float(const torch::Tensor& value) {
  return value.detach().to(torch::kCPU, torch::kFloat32).contiguous();
}

Params::Json json_number(double value) {
  return std::isfinite(value) ? Params::Json(value) : Params::Json(nullptr);
}

Params::Json json_scalar(const torch::Tensor& value, int64_t index) {
  const auto scalar = value.detach().to(torch::kCPU).contiguous().index({index});
  if (scalar.scalar_type() == torch::kBool) return scalar.item<bool>();
  if (scalar.is_floating_point()) return json_number(scalar.item<double>());
  return scalar.item<int64_t>();
}

void require_pin_tensor(const torch::Tensor& value, const char* name) {
  TORCH_CHECK(value.defined() && value.dim() == 1, "gate projection pin artifact requires 1-D ", name);
}

double finite_mean(const std::vector<double>& values) {
  if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
  double sum = 0.0;
  for (const auto value : values) sum += value;
  return sum / static_cast<double>(values.size());
}

Params::Json score_term_subset(const torch::Tensor& values, const torch::Tensor& subset,
                               double weight) {
  auto v = cpu_float(values);
  auto mask = subset.to(torch::kCPU, torch::kBool).contiguous();
  std::vector<double> finite;
  for (int64_t i = 0; i < v.numel(); ++i) {
    if (!mask[i].item<bool>()) continue;
    const double x = v[i].item<double>();
    if (std::isfinite(x)) finite.push_back(x);
  }
  Params::Json out = {{"weight", weight}, {"sum", nullptr}, {"mean", nullptr}, {"max", nullptr},
                      {"weighted_sum", nullptr}, {"weighted_mean", nullptr}, {"weighted_max", nullptr}};
  if (!finite.empty()) {
    const auto max_it = std::max_element(finite.begin(), finite.end());
    const double sum = std::accumulate(finite.begin(), finite.end(), 0.0);
    out["sum"] = sum;
    out["mean"] = sum / static_cast<double>(finite.size());
    out["max"] = *max_it;
    out["weighted_sum"] = weight * sum;
    out["weighted_mean"] = weight * sum / static_cast<double>(finite.size());
    out["weighted_max"] = weight * *max_it;
  }
  return out;
}

}  // namespace

GateProjectionCandidates enumerate_gate_projection_candidates(const GateProjectionData& data,
                                                              const torch::Tensor& inst_ids_in) {
  validate_data(data);
  const auto inst_ids = select_inst_ids(data, inst_ids_in);
  const auto device = inst_ids.device();
  const auto n = inst_ids.numel();
  auto main_ids = data.inst_main_id.index_select(0, inst_ids).to(torch::kLong);
  auto current_cells = data.inst_cell_id.index_select(0, inst_ids).to(torch::kLong);
  auto current_offsets = data.inst_libcell_offset.index_select(0, inst_ids).to(torch::kLong);
  auto sizeable = data.inst_is_sizeable.index_select(0, inst_ids).to(torch::kBool);
  auto lower = data.inst_size_lower.index_select(0, inst_ids).to(torch::kFloat32);
  auto upper = data.inst_size_upper.index_select(0, inst_ids).to(torch::kFloat32);
  auto vt_mask = data.inst_vt_mask.index_select(0, inst_ids).to(torch::kBool);

  const int64_t cell_count = data.flat_libcell_info.size(0);
  auto invalid_current = (current_cells >= cell_count) & (current_cells >= 0);
  TORCH_CHECK(!invalid_current.any().item<bool>(),
              "gate projection current cell ids are out of range");

  const auto starts = data.main_id_2_cell_id_start.to(device, torch::kLong).contiguous();
  const int64_t main_count = std::max<int64_t>(starts.numel() - 1, 0);
  // Match VectorizedMainIdCandidateProvider: a sizeable row with a negative
  // main id falls back to its current fixed cell, while a non-negative id
  // outside the table is malformed.
  auto invalid_main = sizeable & (main_ids >= main_count);
  TORCH_CHECK(!invalid_main.any().item<bool>(),
              "sizeable instances contain invalid main_id rows");
  auto begin = torch::zeros_like(main_ids);
  auto end = torch::zeros_like(main_ids);
  if (main_count > 0 && main_ids.numel() > 0) {
    auto safe_main = main_ids.clamp(0, main_count - 1);
    begin = starts.index_select(0, safe_main);
    end = starts.index_select(0, safe_main + 1);
  }
  auto sizeable_count = (end - begin).clamp_min(0);
  auto sizeable_rows = sizeable & (main_ids >= 0);
  auto fixed_count = ((~sizeable_rows) & (current_cells >= 0)).to(torch::kLong);
  auto counts = torch::where(sizeable_rows, sizeable_count, fixed_count);
  const int64_t width = std::max<int64_t>(1, n ? counts.max().item<int64_t>() : 1);
  auto slots = torch::arange(width, torch::TensorOptions().dtype(torch::kLong).device(device));
  auto row_has = slots.unsqueeze(0) < counts.unsqueeze(1);
  auto sizeable_rows_2d = sizeable_rows.unsqueeze(1) & row_has;
  auto fixed_rows_2d = (~sizeable_rows.unsqueeze(1)) & row_has;

  auto candidate_cells = torch::full({n, width}, -1, torch::TensorOptions().dtype(torch::kLong).device(device));
  candidate_cells = torch::where(sizeable_rows_2d, begin.unsqueeze(1) + slots.unsqueeze(0), candidate_cells);
  candidate_cells = torch::where(fixed_rows_2d, current_cells.unsqueeze(1).expand({n, width}), candidate_cells);
  auto candidate_offsets = torch::zeros_like(candidate_cells);
  candidate_offsets = torch::where(sizeable_rows_2d, slots.unsqueeze(0).expand({n, width}), candidate_offsets);
  candidate_offsets = torch::where(fixed_rows_2d, current_offsets.unsqueeze(1).expand({n, width}), candidate_offsets);
  auto candidate_mask = row_has;
  auto safe_cells = candidate_cells.clamp_min(0);
  auto info = data.flat_libcell_info.to(device);
  auto candidate_names = info.index({safe_cells, 0}).to(torch::kLong).masked_fill(~candidate_mask, -1);
  auto candidate_sizes = info.index({safe_cells, 2}).to(torch::kFloat32).masked_fill(~candidate_mask, 0.0);
  auto candidate_vts = info.index({safe_cells, 3}).to(torch::kLong).masked_fill(~candidate_mask, 0);
  auto candidate_leakage = torch::zeros({n, width}, candidate_sizes.options());
  if (data.flat_libcell_leakage.defined()) {
    candidate_leakage = data.flat_libcell_leakage.to(candidate_sizes).index_select(0, safe_cells.flatten())
                             .reshape({n, width}).masked_fill(~candidate_mask, 0.0);
  }

  auto legal = candidate_mask.clone();
  legal &= ~sizeable_rows_2d | ((candidate_sizes >= lower.unsqueeze(1)) & (candidate_sizes <= upper.unsqueeze(1)));
  if (vt_mask.size(1) == 0) {
    legal &= ~sizeable_rows_2d;
  } else {
    auto invalid_vt = sizeable_rows_2d & (candidate_vts >= vt_mask.size(1));
    TORCH_CHECK(!invalid_vt.any().item<bool>(),
                "candidate VT index exceeds vt_mask width");
    auto safe_vts = candidate_vts.clamp(0, vt_mask.size(1) - 1);
    auto vt_legal = vt_mask.gather(1, safe_vts);
    legal &= ~sizeable_rows_2d | vt_legal;
  }
  if (data.flat_libcell_dont_use.defined() && data.flat_libcell_dont_use.numel() > 0) {
    auto dont_use = data.flat_libcell_dont_use.to(device, torch::kBool);
    auto cand_dont_use = dont_use.index({safe_cells});
    auto is_current = (candidate_cells == current_cells.unsqueeze(1));
    legal &= ~sizeable_rows_2d | (~cand_dont_use) | is_current;
  }
  return {inst_ids, main_ids, current_cells, current_offsets, candidate_cells, candidate_offsets,
          candidate_names, candidate_sizes, candidate_vts, candidate_leakage, candidate_mask, legal};
}

torch::Tensor aggregate_pin_violation_per_instance(
    const torch::Tensor& rise_values, const torch::Tensor& fall_values,
    const torch::Tensor& pin_mask, const torch::Tensor& limits,
    const torch::Tensor& pin2node_map, const torch::Tensor& inst_ids,
    int64_t num_instances) {
  TORCH_CHECK(num_instances >= 0, "gate projection instance count must be non-negative");
  TORCH_CHECK(inst_ids.defined() && inst_ids.dim() == 1,
              "gate projection instance ids must be one-dimensional");
  auto output = torch::zeros({num_instances}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  if (!rise_values.defined() || !fall_values.defined() || !pin_mask.defined() || !limits.defined()
      || !pin2node_map.defined() || num_instances == 0) {
    return output.index_select(0, inst_ids.detach().to(torch::kCPU, torch::kLong));
  }
  auto rise = cpu_float(rise_values);
  auto fall = cpu_float(fall_values);
  auto mask = pin_mask.detach().to(torch::kCPU, torch::kBool).contiguous();
  auto limit = cpu_float(limits);
  auto nodes = cpu_long(pin2node_map);
  const auto count = std::min<int64_t>({rise.numel(), fall.numel(), mask.numel(), limit.numel(), nodes.numel()});
  auto* output_ptr = output.data_ptr<float>();
  for (int64_t pin = 0; pin < count; ++pin) {
    if (!mask[pin].item<bool>()) continue;
    const auto limit_value = limit[pin].item<float>();
    const auto rise_value = rise[pin].item<float>();
    const auto fall_value = fall[pin].item<float>();
    if (!std::isfinite(limit_value) || limit_value <= 0.0f
        || !std::isfinite(rise_value) || !std::isfinite(fall_value)) continue;
    const auto node = nodes[pin].item<int64_t>();
    if (node < 0 || node >= num_instances) continue;
    output_ptr[node] += std::max(0.0f, std::max(rise_value, fall_value) - limit_value);
  }
  auto selected = output.index_select(0, inst_ids.detach().to(torch::kCPU, torch::kLong));
  auto positive = selected.index({selected > 0});
  if (positive.numel()) selected = selected / std::max(positive.mean().item<double>(), 1e-6);
  return selected;
}

GateProjectionResult project_gate_projection(const GateProjectionData& data, const torch::Tensor& size_var,
                                             const torch::Tensor& vt_var, const torch::Tensor& inst_ids_in,
                                             const std::string& resolver, double size_weight, double vt_weight,
                                             double offset_weight, double tie_epsilon,
                                             const GateProjectionScoringContext* context) {
  TORCH_CHECK(size_var.defined() && size_var.dim() == 1, "gate projection size_var must be one-dimensional");
  TORCH_CHECK(vt_var.defined() && vt_var.dim() == 2, "gate projection vt_var must be two-dimensional");
  TORCH_CHECK(size_var.size(0) == data.inst_main_id.numel(),
              "gate projection size_var must have one row per instance");
  TORCH_CHECK(vt_var.size(0) == data.inst_main_id.numel(),
              "gate projection vt_var must have one row per instance");
  const auto candidates = enumerate_gate_projection_candidates(data, inst_ids_in);
  const auto ids = candidates.inst_ids;
  auto continuous = size_var.index_select(0, ids).to(torch::kFloat32);
  auto vt_distribution = vt_var.index_select(0, ids).to(torch::kFloat32);
  TORCH_CHECK(vt_distribution.size(1) > 0, "gate projection vt_var must have at least one column");
  auto vt_indices = candidates.candidate_vts.clamp(0, vt_distribution.size(1) - 1);
  auto vt_probability = vt_distribution.gather(1, vt_indices);
  auto size_distance = torch::abs(continuous.unsqueeze(1) - candidates.candidate_sizes);
  auto vt_mismatch = 1.0 - vt_probability;
  auto offset_distance = torch::abs(candidates.current_offsets.to(torch::kFloat32).unsqueeze(1)
                                    - candidates.candidate_libcell_offsets.to(torch::kFloat32));
  auto cost = size_weight * size_distance + vt_weight * vt_mismatch + offset_weight * offset_distance;
  std::map<std::string, torch::Tensor> terms{{"size_distance", size_distance},
                                             {"vt_mismatch", vt_mismatch},
                                             {"offset_distance", offset_distance}};
  if (context) {
    for (const auto& [name, raw_term] : context->candidate_terms) {
      TORCH_CHECK(raw_term.defined() && raw_term.sizes() == cost.sizes(),
                  "gate projection candidate term ", name, " must match score shape");
      auto term = raw_term.to(cost.options());
      const auto weight_it = context->term_weights.find(name);
      const double weight = weight_it == context->term_weights.end() ? 1.0 : weight_it->second;
      TORCH_CHECK(std::isfinite(weight), "gate projection candidate term weight must be finite: ", name);
      terms[name] = term;
      cost = cost + weight * term;
    }
  }
  cost = cost.masked_fill(~candidates.candidate_legal_mask, std::numeric_limits<float>::infinity());

  torch::Tensor selected;
  if (resolver == "nearest_size_round") {
    auto nearest = size_distance.masked_fill(~candidates.candidate_legal_mask, std::numeric_limits<float>::infinity());
    selected = std::get<1>(nearest.min(1));
    auto min_distance = nearest.gather(1, selected.unsqueeze(1)).squeeze(1);
    auto current = candidates.candidate_legal_mask
        & (candidates.candidate_cell_ids == candidates.current_cell_ids.unsqueeze(1))
        & (candidates.candidate_libcell_offsets == candidates.current_offsets.unsqueeze(1));
    auto tied = torch::abs(nearest - min_distance.unsqueeze(1)) <= tie_epsilon;
    auto current_tie = current & tied;
    selected = torch::where(current_tie.any(1), std::get<1>(current_tie.to(torch::kInt).max(1)), selected);
  } else {
    selected = std::get<1>(cost.min(1));
    if (resolver == "stable_current_cell") {
      auto min_cost = cost.gather(1, selected.unsqueeze(1)).squeeze(1);
      auto current = candidates.candidate_legal_mask
          & (candidates.candidate_cell_ids == candidates.current_cell_ids.unsqueeze(1))
          & (candidates.candidate_libcell_offsets == candidates.current_offsets.unsqueeze(1));
      auto tied = torch::abs(cost - min_cost.unsqueeze(1)) <= tie_epsilon;
      auto current_tie = current & tied;
      selected = torch::where(current_tie.any(1), std::get<1>(current_tie.to(torch::kInt).max(1)), selected);
    } else {
      TORCH_CHECK(resolver == "argmin", "unsupported gate projection resolver: ", resolver);
    }
  }
  auto has_candidate = candidates.candidate_mask.any(1);
  auto has_legal = candidates.candidate_legal_mask.any(1);
  auto gather = selected.unsqueeze(1);
  auto projected_cells = candidates.candidate_cell_ids.gather(1, gather).squeeze(1);
  auto projected_offsets = candidates.candidate_libcell_offsets.gather(1, gather).squeeze(1);
  auto projected_sizes = candidates.candidate_sizes.gather(1, gather).squeeze(1);
  auto projected_vts = candidates.candidate_vts.gather(1, gather).squeeze(1);
  auto projected_leakage = candidates.candidate_leakages.gather(1, gather).squeeze(1);
  auto projection_cost = cost.gather(1, gather).squeeze(1);
  projected_cells = projected_cells.masked_fill(~has_legal, -1);
  projected_offsets = projected_offsets.masked_fill(~has_legal, -1);
  projected_sizes = projected_sizes.masked_fill(~has_legal, -1.0);
  projected_vts = projected_vts.masked_fill(~has_legal, -1);
  projected_leakage = projected_leakage.masked_fill(~has_legal, -1.0);
  projection_cost = projection_cost.masked_fill(~has_legal, std::numeric_limits<float>::infinity());
  auto current_leakage = gather_current_leakage(data, candidates.current_cell_ids, continuous);
  auto vt_codes = torch::arange(vt_distribution.size(1), vt_distribution.options());
  auto vt_expectation = (vt_distribution * vt_codes.unsqueeze(0)).sum(1);
  auto leakage_delta = (projected_leakage - current_leakage).masked_fill(~has_legal,
                                                                          std::numeric_limits<float>::quiet_NaN());

  auto info = data.flat_libcell_info.to(ids.device());
  auto current_name_ids = torch::full_like(candidates.current_cell_ids, -1);
  auto current_sizes = torch::zeros_like(continuous);
  auto current_vts = torch::full_like(candidates.current_cell_ids, -1);
  auto current_valid = (candidates.current_cell_ids >= 0)
                       & (candidates.current_cell_ids < data.flat_libcell_info.size(0));
  if (current_valid.any().item<bool>()) {
    auto rows = torch::nonzero(current_valid).flatten();
    auto cells = candidates.current_cell_ids.index_select(0, rows);
    current_name_ids.index_put_({rows}, info.index({cells, 0}).to(torch::kLong));
    current_sizes.index_put_({rows}, info.index({cells, 2}).to(current_sizes.scalar_type()));
    current_vts.index_put_({rows}, info.index({cells, 3}).to(torch::kLong));
  }

  std::map<std::string, torch::Tensor> selected_terms;
  for (const auto& [name, term] : terms) {
    selected_terms[name] = term.gather(1, gather).squeeze(1).masked_fill(
        ~has_legal, std::numeric_limits<float>::infinity());
  }

  auto current_candidate = candidates.candidate_mask
      & (candidates.candidate_cell_ids == candidates.current_cell_ids.unsqueeze(1))
      & (candidates.candidate_libcell_offsets == candidates.current_offsets.unsqueeze(1));
  auto current_present = current_candidate.any(1);
  auto current_index = std::get<1>(current_candidate.to(torch::kInt).max(1));
  auto current_gather = current_index.unsqueeze(1);
  auto current_legal = candidates.candidate_legal_mask.gather(1, current_gather).squeeze(1)
                       & current_present;
  auto current_score = cost.gather(1, current_gather).squeeze(1)
                           .masked_fill(~current_present, std::numeric_limits<float>::infinity());
  auto current_delta = (current_score - projection_cost)
                           .masked_fill(~current_present, std::numeric_limits<float>::infinity());

  GateProjectionResult result;
  result.inst_ids = ids;
  result.main_ids = candidates.main_ids;
  result.current_cell_ids = candidates.current_cell_ids;
  result.current_offsets = candidates.current_offsets;
  result.current_leakage = current_leakage;
  result.continuous_sizes = continuous;
  result.continuous_vt_expectation = vt_expectation;
  result.projected_cell_ids = projected_cells;
  result.projected_offsets = projected_offsets;
  result.projected_sizes = projected_sizes;
  result.projected_vts = projected_vts;
  result.projected_leakages = projected_leakage;
  result.leakage_delta = leakage_delta;
  result.has_candidate = has_candidate;
  result.has_legal_candidate = has_legal;
  result.selected_candidate_index = selected;
  result.projection_cost = projection_cost;
  result.current_name_ids = current_name_ids;
  result.current_sizes = current_sizes;
  result.current_vts = current_vts;
  result.score_terms = std::move(selected_terms);
  result.resolution_tensors = {{"current_candidate_present", current_present},
                               {"current_candidate_legal", current_legal},
                               {"current_candidate_total_score", current_score},
                               {"current_candidate_total_score_delta_vs_selected", current_delta}};
  for (const auto& [name, term] : terms) {
    result.resolution_tensors["current_candidate_term_" + name] =
        term.gather(1, current_gather).squeeze(1)
            .masked_fill(~current_present, std::numeric_limits<float>::infinity());
  }
  result.resolver = resolver;
  return result;
}

GateProjectionPinOffsetArtifact build_gate_projection_pin_offset_artifact(
    const GateProjectionData& data, const GateProjectionResult& result,
    const GateProjectionPinOffsetData& pin_data) {
  (void)data;
  for (const auto& [name, value] : std::initializer_list<std::pair<const char*, torch::Tensor>>{
           {"pin_offset_x", pin_data.pin_offset_x}, {"pin_offset_y", pin_data.pin_offset_y},
           {"flat_node2pin_map", pin_data.flat_node2pin_map},
           {"flat_node2pin_start_map", pin_data.flat_node2pin_start_map},
           {"pin_2_libpin_offset", pin_data.pin_2_libpin_offset},
           {"cell_id_2_libpin_id_start", pin_data.cell_id_2_libpin_id_start},
           {"flat_lib_pin_offset_x", pin_data.flat_lib_pin_offset_x},
           {"flat_lib_pin_offset_y", pin_data.flat_lib_pin_offset_y}}) {
    require_pin_tensor(value, name);
  }
  auto ids = cpu_long(result.inst_ids);
  auto current_cells = cpu_long(result.current_cell_ids);
  auto projected_cells = cpu_long(result.projected_cell_ids);
  auto legal = result.has_legal_candidate.detach().to(torch::kCPU, torch::kBool).contiguous();
  auto node2pin = cpu_long(pin_data.flat_node2pin_map);
  auto node2pin_start = cpu_long(pin_data.flat_node2pin_start_map);
  auto pin_to_libpin = cpu_long(pin_data.pin_2_libpin_offset);
  auto cell_to_libpin = cpu_long(pin_data.cell_id_2_libpin_id_start);
  auto current_x = cpu_float(pin_data.pin_offset_x);
  auto current_y = cpu_float(pin_data.pin_offset_y);
  auto lib_x = cpu_float(pin_data.flat_lib_pin_offset_x);
  auto lib_y = cpu_float(pin_data.flat_lib_pin_offset_y);

  GateProjectionPinOffsetArtifact artifact;
  artifact.fieldnames = Params::Json::array({"inst_id", "pin_id", "current_cell_id", "projected_cell_id",
                                              "has_legal_candidate", "libpin_offset", "current_pin_offset_x",
                                              "current_pin_offset_y", "projected_pin_offset_x",
                                              "projected_pin_offset_y", "has_projected_pin_offset",
                                              "changed_pin_offset"});
  int64_t projected_count = 0, invalid_projected_count = 0, changed_count = 0;
  std::set<int64_t> changed_instances;
  std::vector<double> abs_dx, abs_dy;
  for (int64_t row = 0; row < ids.numel(); ++row) {
    const auto inst = ids[row].item<int64_t>();
    TORCH_CHECK(inst >= 0 && inst + 1 < node2pin_start.numel(),
                "projection instance IDs are outside node2pin metadata");
    const auto begin = node2pin_start[inst].item<int64_t>();
    const auto end = node2pin_start[inst + 1].item<int64_t>();
    TORCH_CHECK(begin >= 0 && begin <= end && end <= node2pin.numel(),
                "node2pin metadata contains an invalid pin range");
    for (int64_t flat = begin; flat < end; ++flat) {
      const auto pin = node2pin[flat].item<int64_t>();
      TORCH_CHECK(pin >= 0 && pin < pin_to_libpin.numel() && pin < current_x.numel() && pin < current_y.numel(),
                  "node2pin metadata contains an invalid pin id");
      const auto libpin_offset = pin_to_libpin[pin].item<int64_t>();
      const auto current_cell = current_cells[row].item<int64_t>();
      const auto projected_cell = projected_cells[row].item<int64_t>();
      const bool has_legal = legal[row].item<bool>();
      bool has_projected = false;
      int64_t projected_libpin = -1;
      if (has_legal && projected_cell >= 0) {
        TORCH_CHECK(projected_cell + 1 < cell_to_libpin.numel(),
                    "projected cell ID is outside libpin metadata");
        TORCH_CHECK(libpin_offset >= 0, "projected pin has an invalid libpin offset");
        projected_libpin = cell_to_libpin[projected_cell].item<int64_t>() + libpin_offset;
        TORCH_CHECK(projected_libpin >= 0 && projected_libpin < lib_x.numel() && projected_libpin < lib_y.numel(),
                    "projected libpin ID is outside pin-offset metadata");
        has_projected = true;
      }
      if (has_legal && !has_projected) ++invalid_projected_count;
      if (has_projected) ++projected_count;
      const double px = has_projected ? lib_x[projected_libpin].item<double>() : 0.0;
      const double py = has_projected ? lib_y[projected_libpin].item<double>() : 0.0;
      const double cx = current_x[pin].item<double>();
      const double cy = current_y[pin].item<double>();
      const bool changed = has_projected && (std::abs(px - cx) > 1e-6 || std::abs(py - cy) > 1e-6);
      if (has_projected) {
        abs_dx.push_back(std::abs(px - cx));
        abs_dy.push_back(std::abs(py - cy));
      }
      if (changed) {
        ++changed_count;
        changed_instances.insert(inst);
      }
      artifact.records.push_back({{"inst_id", inst},
                                  {"pin_id", pin},
                                  {"current_cell_id", current_cell},
                                  {"projected_cell_id", projected_cell},
                                  {"has_legal_candidate", has_legal},
                                  {"libpin_offset", libpin_offset},
                                  {"current_pin_offset_x", cx},
                                  {"current_pin_offset_y", cy},
                                  {"projected_pin_offset_x", has_projected ? json_number(px) : Params::Json(nullptr)},
                                  {"projected_pin_offset_y", has_projected ? json_number(py) : Params::Json(nullptr)},
                                  {"has_projected_pin_offset", has_projected},
                                  {"changed_pin_offset", changed}});
    }
  }
  artifact.summary = {{"artifact_version", 1},
                      {"num_instances", ids.numel()},
                      {"num_pin_records", artifact.records.size()},
                      {"num_pins_with_projected_offset", projected_count},
                      {"num_invalid_projected_pins", invalid_projected_count},
                      {"num_changed_pin_offsets", changed_count},
                      {"num_instances_with_changed_pin_offsets", changed_instances.size()},
                      {"mean_abs_pin_offset_dx", json_number(finite_mean(abs_dx))},
                      {"mean_abs_pin_offset_dy", json_number(finite_mean(abs_dy))}};
  return artifact;
}

GateProjectionArtifact build_gate_projection_artifact(
    const GateProjectionData& data, const GateProjectionResult& result,
    const GateProjectionScoringContext* context,
    const GateProjectionPinOffsetArtifact* pin_offsets) {
  (void)data;
  auto ids = cpu_long(result.inst_ids);
  auto main_ids = cpu_long(result.main_ids);
  auto current_cells = cpu_long(result.current_cell_ids);
  auto current_offsets = cpu_long(result.current_offsets);
  auto current_names = cpu_long(result.current_name_ids);
  auto current_sizes = cpu_float(result.current_sizes);
  auto current_vts = cpu_long(result.current_vts);
  auto current_leakage = cpu_float(result.current_leakage);
  auto continuous = cpu_float(result.continuous_sizes);
  auto continuous_vt = cpu_float(result.continuous_vt_expectation);
  auto projected_cells = cpu_long(result.projected_cell_ids);
  auto projected_offsets = cpu_long(result.projected_offsets);
  auto projected_sizes = cpu_float(result.projected_sizes);
  auto projected_vts = cpu_long(result.projected_vts);
  auto projected_leakage = cpu_float(result.projected_leakages);
  auto leakage_delta = cpu_float(result.leakage_delta);
  auto has_candidate = result.has_candidate.detach().to(torch::kCPU, torch::kBool).contiguous();
  auto legal = result.has_legal_candidate.detach().to(torch::kCPU, torch::kBool).contiguous();

  GateProjectionArtifact artifact;
  artifact.fieldnames = Params::Json::array({"inst_id", "main_id", "current_cell_id", "current_libcell_offset",
                                              "current_name_id", "current_size", "current_vt", "current_leakage",
                                              "continuous_size", "continuous_vt_expectation", "projected_cell_id",
                                              "projected_libcell_offset", "projected_size", "projected_vt",
                                              "projected_leakage", "leakage_delta", "projection_cost",
                                              "has_legal_candidate", "changed_cell", "changed_size", "changed_vt"});
  for (const auto& [name, term] : result.score_terms) artifact.fieldnames.push_back("term_" + name);
  for (const auto& [name, term] : result.resolution_tensors) artifact.fieldnames.push_back("metadata_" + name);

  std::vector<bool> changed_cell(ids.numel()), changed_size(ids.numel()), changed_vt(ids.numel());
  for (int64_t i = 0; i < ids.numel(); ++i) {
    changed_cell[i] = legal[i].item<bool>()
                      && (projected_cells[i].item<int64_t>() != current_cells[i].item<int64_t>()
                          || projected_offsets[i].item<int64_t>() != current_offsets[i].item<int64_t>());
    changed_size[i] = legal[i].item<bool>() && projected_sizes[i].item<double>() != current_sizes[i].item<double>();
    changed_vt[i] = legal[i].item<bool>() && projected_vts[i].item<int64_t>() != current_vts[i].item<int64_t>();
    Params::Json record = Params::Json::object();
    record["inst_id"] = ids[i].item<int64_t>();
    record["main_id"] = main_ids[i].item<int64_t>();
    record["current_cell_id"] = current_cells[i].item<int64_t>();
    record["current_libcell_offset"] = current_offsets[i].item<int64_t>();
    record["current_name_id"] = current_names[i].item<int64_t>();
    record["current_size"] = json_number(current_sizes[i].item<double>());
    record["current_vt"] = current_vts[i].item<int64_t>();
    record["current_leakage"] = json_number(current_leakage[i].item<double>());
    record["continuous_size"] = json_number(continuous[i].item<double>());
    record["continuous_vt_expectation"] = json_number(continuous_vt[i].item<double>());
    record["projected_cell_id"] = projected_cells[i].item<int64_t>();
    record["projected_libcell_offset"] = projected_offsets[i].item<int64_t>();
    record["projected_size"] = json_number(projected_sizes[i].item<double>());
    record["projected_vt"] = projected_vts[i].item<int64_t>();
    record["projected_leakage"] = json_number(projected_leakage[i].item<double>());
    record["leakage_delta"] = json_number(leakage_delta[i].item<double>());
    record["projection_cost"] = json_number(result.projection_cost[i].item<double>());
    record["has_legal_candidate"] = legal[i].item<bool>();
    record["changed_cell"] = static_cast<bool>(changed_cell[i]);
    record["changed_size"] = static_cast<bool>(changed_size[i]);
    record["changed_vt"] = static_cast<bool>(changed_vt[i]);
    for (const auto& [name, term] : result.score_terms) record["term_" + name] = json_scalar(term, i);
    for (const auto& [name, term] : result.resolution_tensors) record["metadata_" + name] = json_scalar(term, i);
    artifact.records.push_back(std::move(record));
  }

  const auto legal_count = legal.sum().item<int64_t>();
  const auto candidate_count = has_candidate.sum().item<int64_t>();
  std::vector<double> costs, size_gaps;
  double current_total_leakage = 0.0, projected_total_leakage = 0.0;
  int64_t improved_leakage = 0;
  for (int64_t i = 0; i < ids.numel(); ++i) {
    const double current_l = std::max(0.0, current_leakage[i].item<double>());
    current_total_leakage += current_l;
    if (!legal[i].item<bool>()) continue;
    const double cost = result.projection_cost[i].item<double>();
    if (std::isfinite(cost)) costs.push_back(cost);
    size_gaps.push_back(std::abs(continuous[i].item<double>() - projected_sizes[i].item<double>()));
    projected_total_leakage += std::max(0.0, projected_leakage[i].item<double>());
    if (leakage_delta[i].item<double>() < -1e-12) ++improved_leakage;
  }
  auto avg_or_null = [](const std::vector<double>& values) -> Params::Json {
    return values.empty() ? Params::Json(nullptr) : json_number(finite_mean(values));
  };
  auto max_or_null = [](const std::vector<double>& values) -> Params::Json {
    if (values.empty()) return nullptr;
    return json_number(*std::max_element(values.begin(), values.end()));
  };
  Params::Json terms = Params::Json::object();
  Params::Json term_names = Params::Json::array();
  std::map<std::string, double> weights{{"size_distance", 1.0}, {"vt_mismatch", 1.0}, {"offset_distance", 1e-3}};
  if (context) {
    for (const auto& [name, weight] : context->term_weights) weights[name] = weight;
  }
  for (const auto& [name, value] : result.score_terms) {
    term_names.push_back(name);
    terms[name] = score_term_subset(value, legal, weights.count(name) ? weights[name] : 1.0);
  }
  Params::Json metadata = context ? context->metadata : Params::Json::object();
  artifact.summary = {{"artifact_version", 1},
                      {"num_instances", ids.numel()},
                      {"num_instances_with_candidates", candidate_count},
                      {"num_legal_projections", legal_count},
                      {"num_changed_cells", std::count(changed_cell.begin(), changed_cell.end(), true)},
                      {"num_changed_sizes", std::count(changed_size.begin(), changed_size.end(), true)},
                      {"num_changed_vts", std::count(changed_vt.begin(), changed_vt.end(), true)},
                      {"avg_projection_cost", avg_or_null(costs)},
                      {"max_projection_cost", max_or_null(costs)},
                      {"mean_abs_continuous_discrete_size_gap", avg_or_null(size_gaps)},
                      {"total_current_leakage", current_total_leakage},
                      {"total_projected_leakage", projected_total_leakage},
                      {"total_leakage_delta", projected_total_leakage - current_total_leakage},
                      {"num_leakage_improved_cells", improved_leakage},
                      {"score_term_names", term_names},
                      {"objective_terms", terms},
                      {"resolver", result.resolver},
                      {"validation", {{"is_valid", legal_count == ids.numel()},
                                       {"issues", Params::Json::array()},
                                       {"metrics", {{"num_instances", ids.numel()},
                                                     {"num_instances_with_candidates", candidate_count},
                                                     {"num_instances_with_legal_candidates", legal_count}}}}},
                      {"metadata", metadata}};
  if (pin_offsets) artifact.summary["pin_offset_consistency"] = pin_offsets->summary;
  return artifact;
}

}  // namespace ecc_placeopt::ops
