// ops/discrete_gradient_topk: quad_gradient_topk.build_quad_candidate_table
// (quad_gradient_topk.py:39-102) and action_arcs.build_action_arc_table with
// _pair_mapping and its library cache (action_arcs.py:29-611). Timing and
// buffer-reuse diagnostics of the summary are not kept; output buffers are
// allocated per call (the Python output cache only reuses storage).
// apply_quad_gradient_from_action_scores with _select_quad_actions,
// _native_quad_selection and _action_score_stats (quad_gradient_topk.py:
// 162-292, 660-940); selection uses the native CPU op or CUDA Tensor fallback.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/ops/discrete_gradient_topk/action_tables.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>

std::vector<at::Tensor> select_quad_actions(at::Tensor scores, at::Tensor valid, at::Tensor sizeable, at::Tensor blocked,
                                            double shared_budget_percent, double size_up_percent,
                                            double size_down_percent, double vt_percent);

namespace ecc_placeopt::ops {

QuadCandidateTable QuadCandidateTable::with_action_mask(const std::array<bool, 4>& mask) const {
  auto keep = torch::zeros({4}, torch::kBool);
  for (int i = 0; i < 4; ++i) keep[i] = mask[i];
  keep = keep.to(target_cell_ids.device());
  return {target_cell_ids.masked_fill(~keep.unsqueeze(0), -1)};
}

static bool isDelayCellLibName(std::string_view name) {
  std::string up;
  up.reserve(name.size());
  for (unsigned char ch : name) up.push_back(static_cast<char>(std::toupper(ch)));
  return up.find("DLY") != std::string::npos || up.find("DELAY") != std::string::npos ||
         up.find("DEL_") != std::string::npos || up.rfind("DEL", 0) == 0;
}

QuadCandidateTable build_quad_candidate_table(const torch::Tensor& flat_libcell_info,
                                              const torch::Tensor& flat_libcell_leakage,
                                              const std::vector<std::string>& flat_libcell_names,
                                              const torch::Tensor& flat_libcell_dont_use) {
  auto info = flat_libcell_info.detach().cpu().to(torch::kFloat64).contiguous();
  const auto* row = info.data_ptr<double>();
  const int64_t cols = info.size(1);
  std::optional<torch::Tensor> leakage;
  if (flat_libcell_leakage.defined()) leakage = flat_libcell_leakage.detach().cpu().to(torch::kFloat64).contiguous();
  const int64_t num_cells = info.size(0);
  torch::Tensor dont_use_cpu;
  const bool* dont_use_ptr = nullptr;
  if (flat_libcell_dont_use.defined() && flat_libcell_dont_use.numel() > 0) {
    TORCH_CHECK(flat_libcell_dont_use.numel() == num_cells,
                "flat_libcell_dont_use length must match flat_libcell_info rows");
    dont_use_cpu = flat_libcell_dont_use.detach().cpu().to(torch::kBool).contiguous();
    dont_use_ptr = dont_use_cpu.data_ptr<bool>();
  }
  auto target = torch::full({num_cells, 4}, -1, torch::kLong);
  auto* out = target.data_ptr<int64_t>();
  // defaultdict(list) keyed by main_id, in first-seen order
  std::vector<int64_t> family_order;
  std::map<int64_t, std::vector<std::tuple<double, int64_t, int64_t>>> families;
  for (int64_t c = 0; c < num_cells; ++c) {
    if (dont_use_ptr != nullptr && dont_use_ptr[c]) {
      continue;
    }
    if (static_cast<std::size_t>(c) < flat_libcell_names.size() &&
        isDelayCellLibName(flat_libcell_names[static_cast<std::size_t>(c)])) {
      continue;
    }
    const auto main_id = static_cast<int64_t>(std::nearbyint(row[c * cols + 1]));
    const double size = static_cast<float>(row[c * cols + 2]);
    const auto vt = static_cast<int64_t>(std::nearbyint(row[c * cols + 3]));
    if (!families.count(main_id)) family_order.push_back(main_id);
    families[main_id].emplace_back(size, vt, c);
  }
  for (const int64_t main_id : family_order) {
    const auto& rows = families[main_id];
    std::map<std::pair<double, int64_t>, int64_t> pair_to_cell;
    for (const auto& [size, vt, cell] : rows) {
      if (!pair_to_cell.emplace(std::make_pair(size, vt), cell).second) {
        throw std::invalid_argument("quad-gradient candidate lattice has duplicate (timing_coordinate, vt) entries for main_id="
                                    + std::to_string(main_id));
      }
    }
    std::map<int64_t, std::vector<std::pair<double, int64_t>>> by_vt;
    std::map<double, std::vector<std::pair<int64_t, int64_t>>> by_size;
    for (const auto& [size, vt, cell] : rows) {
      by_vt[vt].emplace_back(size, cell);
      by_size[size].emplace_back(vt, cell);
    }
    for (auto& [vt, size_rows] : by_vt) {
      std::sort(size_rows.begin(), size_rows.end());
      for (std::size_t i = 0; i < size_rows.size(); ++i) {
        const int64_t cell = size_rows[i].second;
        if (i + 1 < size_rows.size()) out[cell * 4 + kSizeUp] = size_rows[i + 1].second;
        if (i > 0) out[cell * 4 + kSizeDown] = size_rows[i - 1].second;
      }
    }
    for (auto& [size, vt_rows] : by_size) {
      if (!leakage) {
        std::sort(vt_rows.begin(), vt_rows.end());
      } else {
        const auto* leak = leakage->data_ptr<double>();
        std::sort(vt_rows.begin(), vt_rows.end(), [&](const auto& a, const auto& b) {
          return std::make_tuple(leak[a.second], a.first, a.second) < std::make_tuple(leak[b.second], b.first, b.second);
        });
      }
      for (std::size_t i = 0; i < vt_rows.size(); ++i) {
        const int64_t cell = vt_rows[i].second;
        if (i > 0) out[cell * 4 + kVtSlowdown] = vt_rows[i - 1].second;
        if (i + 1 < vt_rows.size()) out[cell * 4 + kVtSpeedup] = vt_rows[i + 1].second;
      }
    }
  }
  return {target};
}

namespace {

using Signature = std::vector<int64_t>;

struct PairMapping {
  std::optional<std::vector<int64_t>> mapping;  ///< nullopt: structural failure
  std::string reason;
};

/// _pair_mapping
PairMapping pair_mapping(int64_t source_cell, int64_t target_cell, const int64_t* arc_start, int64_t cell_count,
                         const int64_t* pin_start, const std::vector<std::string>* pin_names,
                         const std::vector<Signature>& signatures) {
  if (!(0 <= source_cell && source_cell < cell_count && 0 <= target_cell && target_cell < cell_count)) {
    return {std::nullopt, "target_cell"};
  }
  const int64_t sb = arc_start[source_cell], se = arc_start[source_cell + 1];
  const int64_t tb = arc_start[target_cell], te = arc_start[target_cell + 1];
  if (sb == se) return {std::vector<int64_t>{}, ""};
  const int64_t source_pins = pin_start[source_cell + 1] - pin_start[source_cell];
  const int64_t target_pins = pin_start[target_cell + 1] - pin_start[target_cell];
  if (source_pins != target_pins) return {std::nullopt, "pin_count"};
  if (pin_names) {
    for (int64_t i = 0; i < source_pins; ++i) {
      if ((*pin_names)[pin_start[source_cell] + i] != (*pin_names)[pin_start[target_cell] + i]) return {std::nullopt, "pin_identity"};
    }
  }
  const std::vector<Signature> source(signatures.begin() + sb, signatures.begin() + se);
  const std::vector<Signature> target(signatures.begin() + tb, signatures.begin() + te);
  if (source == target) {
    std::vector<int64_t> ids(te - tb);
    for (int64_t i = 0; i < te - tb; ++i) ids[i] = tb + i;
    return {ids, ""};
  }
  std::map<Signature, std::vector<int64_t>> source_groups, target_groups;
  for (std::size_t i = 0; i < source.size(); ++i) source_groups[source[i]].push_back(sb + static_cast<int64_t>(i));
  for (std::size_t i = 0; i < target.size(); ++i) target_groups[target[i]].push_back(tb + static_cast<int64_t>(i));
  if (source_groups.size() != target_groups.size()) return {std::nullopt, "arc_schema"};
  for (const auto& [signature, ids] : source_groups) {
    const auto it = target_groups.find(signature);
    if (it == target_groups.end() || it->second.size() != ids.size()) return {std::nullopt, "arc_schema"};
  }
  std::vector<int64_t> mapping(se - sb);
  for (const auto& [signature, ids] : source_groups) {
    const auto& targets = target_groups.at(signature);
    for (std::size_t i = 0; i < ids.size(); ++i) mapping[ids[i] - sb] = targets[i];
  }
  return {mapping, ""};
}

torch::Tensor cpu_long(const torch::Tensor& value) { return value.detach().to(torch::kCPU, torch::kLong).contiguous(); }

}  // namespace

ActionArcTable build_action_arc_table(const PlaceDataCollection& data, const QuadCandidateTable& candidates,
                                      const std::vector<std::string>& pin_names_in, ActionArcCache& cache,
                                      const torch::Tensor& runtime_arcs) {
  for (const auto& [name, tensor] : std::initializer_list<std::pair<const char*, const torch::Tensor*>>{
           {"flat_inst_arcs_by_level", &data.timing.flat_inst_arcs_by_level},
           {"inst_cell_id", &data.sizing.inst_cell_id},
           {"pin2node_map", &data.conn.pin2node_map},
           {"cell_id_2_arc_id_start", &data.sizing.cell_id_2_arc_id_start},
           {"flat_libarc_info", &data.sizing.flat_libarc_info},
           {"cell_id_2_libpin_id_start", &data.sizing.cell_id_2_libpin_id_start},
           {"inst_is_sizeable", &data.sizing.inst_is_sizeable},
           {"inst_vt_mask", &data.sizing.inst_vt_mask},
           {"flat_libcell_info", &data.sizing.flat_libcell_info}}) {
    TORCH_CHECK(tensor->defined(), "lut_action requires missing runtime tensors: ", name);
  }
  const auto device = data.sizing.inst_cell_id.device();
  constexpr int64_t num_actions = 4;
  const int64_t num_instances = data.sizing.inst_cell_id.numel();
  auto arcs = (runtime_arcs.defined() ? runtime_arcs : data.timing.flat_inst_arcs_by_level).to(device, torch::kLong);
  TORCH_CHECK(arcs.dim() == 2 && arcs.size(1) >= 5, "flat_inst_arcs_by_level must have at least five columns");
  const int64_t num_arcs = arcs.size(0);

  auto current_cells = data.sizing.inst_cell_id.to(device, torch::kLong);
  const int64_t candidate_count = candidates.target_cell_ids.size(0);
  auto safe_current = current_cells.clamp(0, std::max<int64_t>(candidate_count - 1, 0));
  auto valid_current = (current_cells >= 0) & (current_cells < candidate_count);
  auto targets = candidates.target_cell_ids.to(device, torch::kLong).index({safe_current});
  auto target_cells = torch::where(valid_current.unsqueeze(1), targets, torch::full_like(targets, -1));
  auto sizeable = data.sizing.inst_is_sizeable.to(device).to(torch::kBool);
  auto target_valid = (target_cells >= 0) & sizeable.unsqueeze(1);
  const auto& info = data.sizing.flat_libcell_info;
  target_valid &= (valid_current & (safe_current < info.size(0))).unsqueeze(1);
  auto vt_mask = data.sizing.inst_vt_mask.to(device).to(torch::kBool);
  for (int64_t action = 2; action < num_actions; ++action) {
    auto valid = target_valid.select(1, action);
    if (!valid.any().item<bool>()) continue;
    auto rows = torch::nonzero(valid).flatten();
    auto target_vts = info.index({target_cells.index({rows, action}).clamp_min(0).to(info.device()), 3}).to(device, torch::kLong);
    auto allowed = (target_vts >= 0) & (target_vts < vt_mask.size(1));
    target_valid.index_put_({rows, action}, target_valid.index({rows, action}) & allowed);
    if (allowed.any().item<bool>()) {
      auto checked = rows.index({allowed});
      target_valid.index_put_({checked, action}, target_valid.index({checked, action}) & vt_mask.index({checked, target_vts.index({allowed})}));
    }
  }

  auto pin2node = data.conn.pin2node_map.to(device, torch::kLong);
  auto output_pins = arcs.select(1, 1);
  auto safe_output = output_pins.clamp(0, std::max<int64_t>(pin2node.numel() - 1, 0));
  auto inst_ids = torch::full({num_arcs}, -1, torch::TensorOptions().dtype(torch::kLong).device(device));
  auto valid_output = (output_pins >= 0) & (output_pins < pin2node.numel());
  if (valid_output.any().item<bool>()) {
    auto mapped = pin2node.index({safe_output});
    auto rows = valid_output & (mapped >= 0) & (mapped < num_instances);
    inst_ids.index_put_({rows}, mapped.index({rows}));
  }

  auto arc_start_t = cpu_long(data.sizing.cell_id_2_arc_id_start);
  auto flat_arc_info = cpu_long(data.sizing.flat_libarc_info);
  auto pin_start_t = cpu_long(data.sizing.cell_id_2_libpin_id_start);
  const auto* arc_start = arc_start_t.data_ptr<int64_t>();
  const auto* pin_start = pin_start_t.data_ptr<int64_t>();
  torch::Tensor check_types;
  if (data.timing.flat_libarc_check_types.defined()) {
    check_types = cpu_long(data.timing.flat_libarc_check_types);
    TORCH_CHECK(check_types.dim() == 1 && check_types.size(0) == flat_arc_info.size(0),
                "lut_action library check classes do not align with library arcs");
  }
  std::vector<TensorIdentity> library_tensors;
  library_tensors.reserve(4);
  for (const auto* t : {&data.sizing.cell_id_2_arc_id_start, &data.sizing.flat_libarc_info,
                        &data.sizing.cell_id_2_libpin_id_start, &data.timing.flat_libarc_check_types}) {
    library_tensors.push_back(TensorIdentity::capture(*t));
  }
  const int64_t pin_names_hash = static_cast<int64_t>(std::hash<std::string>{}(
      [&] { std::string joined; for (const auto& name : pin_names_in) joined += name + '\0'; return joined; }()));

  ActionArcTable table;
  const std::vector<std::string>* pin_names = &pin_names_in;
  {
    const int64_t expected = pin_start_t.numel() ? pin_start[pin_start_t.numel() - 1] : 0;
    if (pin_names_in.empty()) {
      pin_names = nullptr;
      table.pin_identity_unavailable_reason = "missing_flat_lib_pin_names";
    } else if (static_cast<int64_t>(pin_names_in.size()) != expected) {
      table.pin_identity_unavailable_reason = "flat_lib_pin_names_length_mismatch:names=" + std::to_string(pin_names_in.size())
                                              + ":expected=" + std::to_string(expected);
      pin_names = nullptr;
    }
  }
  auto arc_cells = arcs.select(1, 2).detach().cpu();
  auto arc_ids = arcs.select(1, 3).detach().cpu();

  auto target_arc_ids = torch::full({num_arcs, num_actions}, -1, torch::TensorOptions().dtype(torch::kLong).device(device));
  auto target_senses = torch::zeros({num_arcs, num_actions}, torch::TensorOptions().dtype(torch::kLong).device(device));
  auto valid_arcs = torch::zeros({num_arcs, num_actions}, torch::TensorOptions().dtype(torch::kBool).device(device));
  const std::array<const char*, 6> failure_names{"target_cell_missing", "pin_count", "arc_schema", "stale_instance_master",
                                                 "invalid_runtime_arc", "pin_identity"};

  auto instance_master = current_cells.detach().cpu();
  auto candidate_targets = candidates.target_cell_ids.detach().to(torch::kCPU, torch::kLong);
  auto target_valid_cpu = target_valid.detach().cpu();
  auto inst_ids_cpu = inst_ids.detach().cpu();
  const int64_t cell_count = arc_start_t.numel() - 1;
  const int64_t flat_arc_count = flat_arc_info.size(0);
  auto valid_inst_rows = (inst_ids_cpu >= 0) & (inst_ids_cpu < num_instances);
  auto safe_inst = inst_ids_cpu.clamp(0, std::max<int64_t>(num_instances - 1, 0));
  auto valid_source = (arc_cells >= 0) & (arc_cells < cell_count);
  auto valid_runtime = (arc_ids >= 0) & (arc_ids < flat_arc_count);
  auto stale_rows = valid_inst_rows & valid_source & (instance_master.index({safe_inst}) != arc_cells);
  auto invalid_runtime_rows = ~(valid_inst_rows & valid_source & valid_runtime);
  auto valid_runtime_rows = valid_inst_rows & valid_source & valid_runtime & ~stale_rows;
  auto target_valid_rows = target_valid_cpu.index({safe_inst}) & valid_inst_rows.unsqueeze(1);
  auto safe_arc_ids = arc_ids.clamp(0, std::max<int64_t>(flat_arc_count - 1, 0));
  auto safe_source_cells = arc_cells.clamp(0, std::max<int64_t>(cell_count - 1, 0));
  auto used = std::get<0>(torch::_unique2(instance_master, true, false, false));
  used = used.index({(used >= 0) & (used < cell_count)});

  if (cache.library_tensors != library_tensors || cache.pin_names_hash != pin_names_hash
      || cache.action_count != num_actions || cache.flat_arc_count != flat_arc_count
      || cache.cell_count != cell_count) {
    cache.library_tensors = std::move(library_tensors);
    cache.pin_names_hash = pin_names_hash;
    cache.action_count = num_actions;
    cache.flat_arc_count = flat_arc_count;
    cache.cell_count = cell_count;
    cache.mapped_arc_ids.assign(num_actions, std::vector<int64_t>(flat_arc_count, -1));
    cache.mapping_target.assign(num_actions, std::vector<int64_t>(cell_count, -2));  // -2: never resolved
    cache.bad_reason.assign(num_actions, {});
    for (auto& reasons : cache.bad_reason) {
      for (const char* reason : {"pin_count", "arc_schema", "pin_identity"}) reasons[reason].assign(cell_count, false);
    }
  }
  std::vector<Signature> signatures;
  const auto* info_rows = flat_arc_info.data_ptr<int64_t>();
  const int64_t info_cols = flat_arc_info.size(1);
  const auto used_cells = std::vector<int64_t>(used.data_ptr<int64_t>(), used.data_ptr<int64_t>() + used.numel());
  for (int64_t action = 0; action < num_actions; ++action) {
    auto& mapped = cache.mapped_arc_ids[action];
    auto& mapping_target = cache.mapping_target[action];
    auto& bad = cache.bad_reason[action];
    std::vector<int64_t> target_for_cells(cell_count, -1);
    for (int64_t c = 0; c < std::min<int64_t>(cell_count, candidate_targets.size(0)); ++c) {
      const int64_t t = candidate_targets[c][action].item<int64_t>();
      target_for_cells[c] = (t < 0 || t >= cell_count) ? -1 : t;
    }
    std::vector<int64_t> changed;
    for (int64_t c : used_cells) {
      if (target_for_cells[c] != mapping_target[c]) changed.push_back(c);
    }
    if (!changed.empty() && signatures.empty()) {
      signatures.reserve(flat_arc_count);
      for (int64_t a = 0; a < flat_arc_count; ++a) {
        const auto* r = info_rows + a * info_cols;
        Signature s{r[0], r[1], r[4], r[5]};
        if (check_types.defined()) s.push_back(check_types[a].item<int64_t>());
        signatures.push_back(std::move(s));
      }
    }
    for (int64_t source_cell : changed) {
      const int64_t sb = arc_start[source_cell], se = arc_start[source_cell + 1];
      std::fill(mapped.begin() + sb, mapped.begin() + se, -1);
      for (auto& [reason, cells] : bad) cells[source_cell] = false;
      const int64_t target_cell = target_for_cells[source_cell];
      mapping_target[source_cell] = target_cell;
      if (target_cell < 0) continue;
      auto result = pair_mapping(source_cell, target_cell, arc_start, cell_count, pin_start, pin_names, signatures);
      if (!result.mapping) {
        if (bad.count(result.reason)) bad[result.reason][source_cell] = true;
        continue;
      }
      std::copy(result.mapping->begin(), result.mapping->end(), mapped.begin() + sb);
    }

    auto mapped_t = torch::tensor(mapped, torch::kLong);
    auto target_for_rows = mapped_t.index({safe_arc_ids});
    auto valid = valid_runtime_rows & target_valid_rows.select(1, action) & (target_for_rows >= 0);
    target_arc_ids.select(1, action).copy_(torch::where(valid, target_for_rows, torch::full_like(target_for_rows, -1)));
    target_senses.select(1, action).copy_(
        torch::where(valid, flat_arc_info.index({target_for_rows.clamp_min(0), 4}), torch::zeros_like(target_for_rows)));
    valid_arcs.select(1, action).copy_(valid);

    auto& summary = table.actions[kActionNames[action]];
    for (const char* name : failure_names) summary.failures[name] = 0;
    auto column = target_valid_rows.select(1, action);
    summary.failures["target_cell_missing"] = (valid_inst_rows & ~column).sum().item<int64_t>();
    summary.failures["stale_instance_master"] = (stale_rows & column).sum().item<int64_t>();
    summary.failures["invalid_runtime_arc"] = (invalid_runtime_rows & column).sum().item<int64_t>();
    for (const auto& [reason, cells] : bad) {
      if (std::none_of(cells.begin(), cells.end(), [](bool b) { return b; })) continue;
      auto bad_t = torch::tensor(std::vector<uint8_t>(cells.begin(), cells.end()), torch::kUInt8).to(torch::kBool);
      summary.failures[reason] = (valid_runtime_rows & column & bad_t.index({safe_source_cells}) & (target_for_rows < 0)).sum().item<int64_t>();
    }
  }

  auto counts = torch::zeros({num_instances, num_actions}, torch::TensorOptions().dtype(torch::kLong).device(device));
  auto bad_counts = torch::zeros_like(counts);
  auto has_inst = inst_ids >= 0;
  if (has_inst.any().item<bool>()) {
    auto rows = inst_ids.index({has_inst});
    for (int64_t action = 0; action < num_actions; ++action) {
      counts.select(1, action).scatter_add_(0, rows, torch::ones_like(rows));
      bad_counts.select(1, action).scatter_add_(0, rows, (~valid_arcs.index({has_inst, action})).to(torch::kLong));
    }
  }
  auto valid_instances = target_valid & (counts > 0) & (bad_counts == 0);
  const int64_t sizeable_count = sizeable.sum().item<int64_t>();
  for (int64_t action = 0; action < num_actions; ++action) {
    auto& summary = table.actions[kActionNames[action]];
    summary.valid_arc_count = valid_arcs.select(1, action).sum().item<int64_t>();
    summary.active_arc_count = num_arcs;
    summary.valid_instance_count = valid_instances.select(1, action).sum().item<int64_t>();
    summary.mapped_arc_count = has_inst.sum().item<int64_t>();
    summary.sizeable_instance_count = sizeable_count;
  }
  table.target_arc_ids = target_arc_ids;
  table.target_senses = target_senses;
  table.valid_arcs = valid_arcs;
  table.inst_ids = inst_ids;
  table.target_cell_ids = target_cells;
  table.valid_instances = valid_instances;
  table.num_instances = num_instances;
  table.num_arcs = num_arcs;
  table.pin_identity_checked = pin_names != nullptr;
  return table;
}

namespace {

using Json = Params::Json;

/// _action_score_stats
Json action_score_stats(const torch::Tensor& scores, const torch::Tensor& valid) {
  Json stats = Json::object();
  auto finite = valid & torch::isfinite(scores);
  for (int64_t action = 0; action < 4; ++action) {
    auto values = scores.select(1, action).index({finite.select(1, action)});
    if (values.numel() == 0) {
      stats[kActionNames[action]] = {{"valid_count", 0}, {"negative_count", 0}, {"min", nullptr},
                                     {"median", nullptr}, {"max", nullptr}, {"mean", nullptr}};
      continue;
    }
    stats[kActionNames[action]] = {{"valid_count", values.numel()},
                                   {"negative_count", (values < 0.0).sum().item<int64_t>()},
                                   {"min", values.min().item<double>()},
                                   {"median", values.median().item<double>()},
                                   {"max", values.max().item<double>()},
                                   {"mean", values.mean().item<double>()}};
  }
  return stats;
}

}  // namespace

/// _target_vt_logits
torch::Tensor target_vt_logits(const torch::Tensor& vt_ids, int64_t num_vts, torch::ScalarType dtype,
                               torch::Device device, double eps) {
  auto logits = torch::full({vt_ids.numel(), num_vts}, std::log(eps), torch::TensorOptions().dtype(dtype).device(device));
  logits.scatter_(1, vt_ids.reshape({-1, 1}), 0.0);
  return logits;
}

namespace {

template <typename T>
std::vector<T> to_vector(const torch::Tensor& tensor) {
  auto values = tensor.detach().cpu().contiguous();
  return std::vector<T>(values.data_ptr<T>(), values.data_ptr<T>() + values.numel());
}

std::vector<double> to_doubles(const torch::Tensor& tensor) { return to_vector<double>(tensor.to(torch::kFloat64)); }

int64_t percent_count(int64_t candidates, double percent) {
  TORCH_CHECK(std::isfinite(percent), "selection percentage must be finite");
  if (candidates <= 0 || percent <= 0) return 0;
  return std::min(candidates, std::max<int64_t>(1, static_cast<int64_t>(std::ceil(candidates * percent / 100.))));
}

// quad_gradient_topk.py's CUDA fallback. Stable ordering retains the original
// instance order at equal scores, including blocked-cell budget backfill.
std::vector<torch::Tensor> select_quad_tensor(const torch::Tensor& scores, const torch::Tensor& valid,
    const torch::Tensor& sizeable, const torch::Tensor& blocked, double shared_percent,
    double up_percent, double down_percent, double vt_percent) {
  auto selected = torch::zeros_like(valid), baseline = torch::zeros_like(valid);
  const auto inf = std::numeric_limits<double>::infinity();
  if (shared_percent >= 0.) {
    TORCH_CHECK(std::isfinite(shared_percent) && shared_percent <= 100., "shared budget percentage must be in [0, 100]");
    const auto budget = percent_count(torch::count_nonzero(sizeable).item<int64_t>(), shared_percent);
    auto choose = [&](const torch::Tensor& legal) {
      auto improving = legal & torch::isfinite(scores) & (scores < 0.);
      auto [values, actions] = torch::min(torch::where(improving, scores, torch::full_like(scores, inf)), 1);
      auto rows = torch::argsort(values, true, 0, false).slice(0, 0, budget);
      rows = rows.index({torch::isfinite(values.index({rows}))});
      auto result = torch::zeros_like(legal);
      result.index_put_({rows, actions.index({rows})}, true);
      return result;
    };
    if (blocked.numel()) {
      baseline = choose(valid);
      selected = choose(valid & ~blocked.unsqueeze(1));
    } else selected = choose(valid);
    return {selected, baseline, torch::tensor(budget, torch::kLong)};
  }
  for (auto [action, percent] : {std::pair<int, double>{kSizeUp, up_percent}, {kSizeDown, down_percent}}) {
    auto improving = valid.select(1, action) & (scores.select(1, action) < 0.);
    auto count = percent_count(torch::count_nonzero(improving).item<int64_t>(), percent);
    auto values = torch::where(improving, scores.select(1, action), torch::full_like(scores.select(1, action), inf));
    auto rows = torch::argsort(values, true, 0, false).slice(0, 0, count);
    selected.index_put_({rows, action}, true);
  }
  auto vt_scores = torch::where(valid.slice(1, kVtSlowdown, kVtSpeedup + 1), scores.slice(1, kVtSlowdown, kVtSpeedup + 1),
                                torch::full_like(scores.slice(1, kVtSlowdown, kVtSpeedup + 1), inf));
  auto [values, actions] = vt_scores.min(1);
  auto improving = torch::isfinite(values) & (values < 0.);
  auto count = percent_count(torch::count_nonzero(improving).item<int64_t>(), vt_percent);
  auto rows = torch::argsort(torch::where(improving, values, torch::full_like(values, inf)), true, 0, false).slice(0, 0, count);
  selected.index_put_({rows, actions.index({rows}) + kVtSlowdown}, true);
  return {selected, baseline, torch::tensor(-1, torch::kLong)};
}

}  // namespace

QuadActionUpdate apply_quad_gradient_from_action_scores(
    const torch::Tensor& action_scores, const torch::Tensor& valid_instances, const PlaceDataCollection& data,
    const torch::Tensor& size_logits, const torch::Tensor& vt_logits, const QuadCandidateTable& candidates,
    std::optional<double> shared_budget_percent, const torch::Tensor& blocked_instances, double size_up_percent,
    double size_down_percent, double vt_percent, double eps, const std::string& size_parameterization) {
  for (const auto& [name, tensor] : std::initializer_list<std::pair<const char*, const torch::Tensor*>>{
           {"inst_cell_id", &data.sizing.inst_cell_id},
           {"inst_is_sizeable", &data.sizing.inst_is_sizeable},
           {"flat_libcell_info", &data.sizing.flat_libcell_info}}) {
    if (!tensor->defined()) throw std::runtime_error(std::string("lut_action top-k requires missing tensors: ") + name);
  }
  if (action_scores.sizes() != valid_instances.sizes()) throw std::invalid_argument("action_scores must match valid_instances");
  if (action_scores.size(1) != 4) throw std::invalid_argument("action_scores must have four columns");
  if (size_parameterization != "real_size") {
    throw std::runtime_error("apply_quad_gradient_from_action_scores: only real_size is ported");
  }
  const auto device = action_scores.device();
  const auto& info = data.sizing.flat_libcell_info;
  const int64_t num_instances = action_scores.size(0);
  auto current_cells = data.sizing.inst_cell_id.to(device).to(torch::kLong);
  auto sizeable = data.sizing.inst_is_sizeable.to(device).to(torch::kBool);
  auto valid_current = (current_cells >= 0) & (current_cells < info.size(0));
  if ((sizeable & ~valid_current).any().item<bool>()) {
    throw std::invalid_argument("lut_action top-k requires a valid current cell id for every sizeable instance");
  }
  auto safe_current = current_cells.clamp_min(0);
  auto targets = candidates.target_cell_ids.to(device).index({safe_current});
  // Selection filters, including cooldown, must not change graph legality.
  auto valid = valid_instances.to(device, torch::kBool).clone();
  valid &= sizeable.unsqueeze(1);
  valid &= valid_current.unsqueeze(1);
  valid &= targets >= 0;
  auto scores = torch::where(valid & torch::isfinite(action_scores), action_scores,
                             torch::full_like(action_scores, std::numeric_limits<double>::infinity()));

  auto selection_valid = valid.clone();
  torch::Tensor blocked;
  int64_t num_blocked = 0, num_prevented_moves = 0;
  if (shared_budget_percent && blocked_instances.defined()) {
    blocked = blocked_instances.to(valid.device(), torch::kBool);
    if (blocked.sizes() != sizeable.sizes()) throw std::invalid_argument("blocked_instances must match instance shape");
    num_blocked = blocked.sum().item<int64_t>();
    num_prevented_moves =
        (valid.index({blocked}) & (scores.index({blocked}) < 0)).any(1).sum().item<int64_t>();
    valid &= ~blocked.unsqueeze(1);
  }
  // _select_quad_actions -> _native_quad_selection
  const bool native_cpu = scores.is_cpu();
  auto blocked_arg = blocked.defined() ? blocked : torch::empty({0}, torch::TensorOptions().dtype(torch::kBool).device(device));
  auto native = native_cpu ? ::select_quad_actions(scores.contiguous(), selection_valid.contiguous(), sizeable.contiguous(),
                                      blocked_arg.contiguous(), shared_budget_percent ? *shared_budget_percent : -1.0,
                                      size_up_percent, size_down_percent, vt_percent)
                          : select_quad_tensor(scores.contiguous(), selection_valid.contiguous(), sizeable.contiguous(),
                                      blocked_arg.contiguous(), shared_budget_percent ? *shared_budget_percent : -1.0,
                                      size_up_percent, size_down_percent, vt_percent);
  auto selected = native[0], baseline_selected = native[1];
  std::optional<int64_t> budget;
  if (shared_budget_percent) budget = native[2].item<int64_t>();
  const int64_t num_replacement_actions =
      shared_budget_percent && blocked.defined()
          ? (selected.any(1) & ~baseline_selected.any(1)).sum().item<int64_t>()
          : 0;

  auto selected_scores = torch::where(selected, scores, torch::full_like(scores, std::numeric_limits<double>::infinity()));
  auto [best_scores, best_actions] = torch::min(selected_scores, 1);
  auto changed = torch::isfinite(best_scores);
  auto changed_rows = torch::nonzero(changed).flatten();
  auto changed_actions = best_actions.index({changed_rows});
  auto changed_targets = targets.index({changed_rows, changed_actions});
  auto target_lookup_rows = changed_targets.to(info.device(), torch::kLong);
  auto changed_sizes = info.index({target_lookup_rows, 2}).to(size_logits.device(), size_logits.scalar_type());
  auto changed_vts = info.index({target_lookup_rows, 3}).to(vt_logits.device(), torch::kLong);

  auto next_size = size_logits.detach().clone();
  auto next_vt = vt_logits.detach().clone();
  if (changed_rows.numel() > 0) {
    next_size.index_put_({changed_rows.to(next_size.device())}, changed_sizes);
    next_vt.index_put_({changed_rows.to(next_vt.device())}, target_vt_logits(changed_vts, vt_logits.size(1), vt_logits.scalar_type(),
                                                        vt_logits.device(), eps));
  }

  QuadActionUpdate update;
  update.applied_instance_ids = to_vector<int64_t>(changed_rows);
  update.applied_cell_ids = to_vector<int64_t>(changed_targets.to(torch::kLong));
  const auto actions = to_vector<int64_t>(changed_actions);
  const auto applied_sizes = to_doubles(changed_sizes);
  const auto applied_vts = to_vector<int64_t>(changed_vts);
  const auto applied_scores = to_doubles(best_scores.index({changed}));
  Json action_names = Json::array(), selected_items = Json::array(), legal_deltas = Json::array();
  std::map<std::string, int64_t> counts;
  for (const auto& name : kActionNames) counts[name] = 0;
  for (std::size_t i = 0; i < actions.size(); ++i) {
    const auto& action = kActionNames[actions[i]];
    action_names.push_back(action);
    ++counts[action];
    legal_deltas.push_back(action == "size_up" || action == "vt_speedup" ? 1 : -1);
    selected_items.push_back({{"instance_id", update.applied_instance_ids[i]},
                              {"target_cell_id", update.applied_cell_ids[i]},
                              {"target_size", applied_sizes[i]},
                              {"target_vt", applied_vts[i]},
                              {"action", action},
                              {"predicted_delta_obj", applied_scores[i]},
                              {"predicted_improvement", -applied_scores[i]}});
  }
  Json action_counts = Json::object();
  for (const auto& name : kActionNames) action_counts[name] = counts[name];
  auto finite_candidates = valid & torch::isfinite(scores);
  auto improving_candidates = finite_candidates & (scores < 0.0);
  const int64_t num_candidate_moves = torch::count_nonzero(finite_candidates).item<int64_t>();
  const int64_t num_improving = torch::count_nonzero(improving_candidates).item<int64_t>();
  const int64_t num_changed = changed_rows.numel();
  const bool any_finite = finite_candidates.any().item<bool>();
  auto finite_scores = scores.index({finite_candidates});
  auto optional_value = [&](auto fn) -> Json { return any_finite ? Json(fn().template item<double>()) : Json(nullptr); };
  const int64_t vt_applied = counts["vt_slowdown"] + counts["vt_speedup"];

  Json& summary = update.summary;
  summary["enabled"] = true;
  summary["mode"] = "lut_action_gradient_topk";
  summary["ranking_mode"] = "lut_action_delta";
  summary["preserve_vt"] = false;
  summary["step_mode"] = "direct_one_step";
  summary["up_percent"] = size_up_percent;
  summary["down_percent"] = size_down_percent;
  summary["vt_percent"] = vt_percent;
  summary["selection_policy"] = budget ? "shared_cell_budget" : "per_direction_percent";
  summary["shared_budget_percent"] = budget ? Json(*shared_budget_percent) : Json(nullptr);
  summary["shared_budget_cells"] = budget ? Json(*budget) : Json(nullptr);
  summary["num_blocked_instances"] = num_blocked;
  summary["num_prevented_moves"] = num_prevented_moves;
  summary["num_replacement_actions"] = num_replacement_actions;
  summary["num_sizeable_instances"] = torch::count_nonzero(sizeable).item<int64_t>();
  summary["num_up_selected"] = counts["size_up"];
  summary["num_down_selected"] = counts["size_down"];
  summary["num_up_applied"] = counts["size_up"];
  summary["num_down_applied"] = counts["size_down"];
  summary["num_vt_selected"] = vt_applied;
  summary["num_vt_applied"] = vt_applied;
  summary["num_vt_slowdown_applied"] = counts["vt_slowdown"];
  summary["num_vt_speedup_applied"] = counts["vt_speedup"];
  summary["action_counts"] = action_counts;
  summary["num_changed_instances"] = num_changed;
  summary["num_candidate_moves"] = num_candidate_moves;
  summary["num_improving_candidates"] = num_improving;
  summary["action_score_stats"] = action_score_stats(scores, valid);
  summary["applied_instance_ids"] = update.applied_instance_ids;
  summary["applied_cell_ids"] = update.applied_cell_ids;
  summary["applied_sizes"] = applied_sizes;
  summary["applied_vts"] = applied_vts;
  summary["applied_actions"] = action_names;
  summary["applied_legal_index_deltas"] = legal_deltas;
  summary["selected_scores"] = selected_items;
  summary["candidate_table_cache_mode"] = "cached";
  summary["ranking"] = {{"mode", "lut_action_delta"},
                        {"selection_backend", native_cpu ? "cpp" : "tensor"},
                        {"score_coordinate", "loss_delta"},
                        {"delta_value_name", "beta_predicted_loss_delta"},
                        {"direction_coordinate", "size_and_vt_axes"},
                        {"num_candidate_moves", num_candidate_moves},
                        {"num_improving_candidates", num_improving},
                        {"num_non_improving_selected", 0},
                        {"predicted_delta_obj_min", optional_value([&] { return finite_scores.min(); })},
                        {"predicted_delta_obj_mean", optional_value([&] { return finite_scores.mean(); })},
                        {"predicted_delta_obj_max", optional_value([&] { return finite_scores.max(); })}};
  summary["step"] = {{"direct_step_num_instances", num_changed},
                     {"mean_abs_legal_index_delta", num_changed ? 1.0 : 0.0},
                     {"max_abs_legal_index_delta", num_changed ? 1 : 0}};
  summary["size"] = {{"mean_after", num_instances ? Json(next_size.to(torch::kFloat64).mean().item<double>()) : Json(nullptr)}};
  update.next_size = next_size;
  update.next_vt = next_vt;
  return update;
}

}  // namespace ecc_placeopt::ops
