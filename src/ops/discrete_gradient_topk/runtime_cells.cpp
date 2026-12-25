// ops/discrete_gradient_topk: runtime_cells.sync_runtime_cells
// (runtime_cells.py:10-445) for the non-joint flows, vt_commit.DiscreteVtCommit
// (vt_commit.py), runtime_timing_arcs (map_liberty_arc_transition,
// _build_arc_row_index, _changed_arc_rows, sync_timing_arc_lut_rows) and
// routability/cooptimization_area.SizingWindowGeometry.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/macro_place_db_timing.h>
#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/ops/discrete_gradient_topk/runtime_cells.h>
#include <ecc_placeopt/place_obj.h>

#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace ecc_placeopt::ops {

SizingWindowGeometry::SizingWindowGeometry(PlaceDataCollection& data_, const MacroPlaceDB& placedb, const torch::Tensor& pos_)
    : data(data_), pos(pos_), num_nodes(data_.geom.node_size_x.numel()) {
  torch::NoGradGuard no_grad;
  // Routability normally creates these snapshots; without it the input
  // geometry is the preserved baseline.
  if (!data.geom.original_node_size_x.defined()) data.geom.original_node_size_x = data.geom.node_size_x.detach().clone();
  if (!data.geom.original_node_size_y.defined()) data.geom.original_node_size_y = data.geom.node_size_y.detach().clone();
  const int64_t count = placedb.num_movable_nodes();
  width = data.geom.node_size_x.slice(0, 0, count).detach().clone();
  height = data.geom.node_size_y.slice(0, 0, count).detach().clone();
  inflated = (width > data.geom.original_node_size_x.slice(0, 0, count)) | (height > data.geom.original_node_size_y.slice(0, 0, count));
  center_x = pos.slice(0, 0, count).detach().clone() + width * 0.5;
  center_y = pos.slice(0, num_nodes, num_nodes + count).detach().clone() + height * 0.5;
}

void SizingWindowGeometry::apply_sizes(const torch::Tensor& node_ids, const torch::Tensor& w, const torch::Tensor& h) {
  torch::NoGradGuard no_grad;
  data.geom.original_node_size_x.index_put_({node_ids}, w);
  data.geom.original_node_size_y.index_put_({node_ids}, h);
  auto inflated_rows = inflated.index({node_ids});
  data.geom.node_size_x.index_put_({node_ids}, torch::where(inflated_rows, torch::maximum(width.index({node_ids}), w), w));
  data.geom.node_size_y.index_put_({node_ids}, torch::where(inflated_rows, torch::maximum(height.index({node_ids}), h), h));
  auto p = pos.detach();
  p.index_put_({node_ids}, center_x.index({node_ids}) - data.geom.node_size_x.index({node_ids}) * 0.5);
  p.index_put_({num_nodes + node_ids}, center_y.index({node_ids}) - data.geom.node_size_y.index({node_ids}) * 0.5);
  data.geom.node_areas.index_put_({node_ids}, data.geom.node_size_x.index({node_ids}) * data.geom.node_size_y.index({node_ids}));
}

namespace {

using Json = Params::Json;

std::vector<int64_t> long_vector(const torch::Tensor& t) {
  auto v = t.detach().cpu().to(torch::kLong).contiguous();
  return std::vector<int64_t>(v.data_ptr<int64_t>(), v.data_ptr<int64_t>() + v.numel());
}

/// map_liberty_arc_transition
std::pair<torch::Tensor, Json> map_liberty_arc_transition(int64_t source_cell, int64_t target_cell, const torch::Tensor& arc_start,
                                                         const torch::Tensor& flat_arc_info,
                                                         const torch::Tensor& check_types = {}) {
  auto starts = arc_start.detach().cpu().to(torch::kLong).contiguous();
  auto info = flat_arc_info.detach().cpu().to(torch::kLong).contiguous();
  const auto* s = starts.data_ptr<int64_t>();
  const auto* row = info.data_ptr<int64_t>();
  const int64_t cols = info.size(1);
  const int64_t cell_count = starts.numel() - 1;
  torch::Tensor checks_cpu;
  const int64_t* check_ptr = nullptr;
  int64_t check_count = 0;
  if (check_types.defined() && check_types.numel() == info.size(0)) {
    checks_cpu = check_types.detach().cpu().to(torch::kLong).contiguous();
    check_ptr = checks_cpu.data_ptr<int64_t>();
    check_count = checks_cpu.numel();
  }
  auto [indices, collapsed] = map_liberty_arc_transition_indices<int64_t>(
      source_cell, target_cell, s, cell_count, row, cols, check_ptr, check_count);
  auto mapping = torch::empty({static_cast<int64_t>(indices.size())}, torch::kLong);
  std::copy(indices.begin(), indices.end(), mapping.data_ptr<int64_t>());
  Json summary = {{"source_cell", source_cell}, {"target_cell", target_cell}, {"source_arc_count", s[source_cell + 1] - s[source_cell]},
                  {"target_arc_count", s[target_cell + 1] - s[target_cell]}, {"collapsed_source_arc_count", collapsed}};
  return {mapping, summary};
}

/// _build_arc_row_index
std::pair<torch::Tensor, torch::Tensor> build_arc_row_index(const torch::Tensor& arcs, const torch::Tensor& pin2node, int64_t num_instances) {
  auto output_pin = arcs.select(1, 1).detach().cpu().to(torch::kLong);
  auto nodes_of_pin = pin2node.detach().cpu().to(torch::kLong);
  auto empty = [&] { return std::make_pair(torch::empty({0}, torch::kLong), torch::zeros({num_instances + 1}, torch::kLong)); };
  auto valid_rows = torch::nonzero((output_pin >= 0) & (output_pin < nodes_of_pin.numel())).flatten();
  if (!valid_rows.numel()) return empty();
  auto node_ids = nodes_of_pin.index({output_pin.index({valid_rows})});
  auto valid_node = (node_ids >= 0) & (node_ids < num_instances);
  valid_rows = valid_rows.index({valid_node});
  node_ids = node_ids.index({valid_node});
  if (!valid_rows.numel()) return empty();
  auto order = std::get<1>(torch::sort(node_ids, /*stable=*/true, /*dim=*/0, /*descending=*/false));
  auto row_ids = valid_rows.index({order});
  auto counts = torch::bincount(node_ids.index({order}), {}, num_instances);
  auto offsets = torch::zeros({num_instances + 1}, torch::kLong);
  offsets.slice(0, 1).copy_(torch::cumsum(counts, 0));
  return {row_ids, offsets};
}

/// _changed_arc_rows
torch::Tensor changed_arc_rows(const torch::Tensor& row_ids, const torch::Tensor& offsets, const torch::Tensor& changed_inst_ids) {
  if (!row_ids.numel()) return row_ids;
  auto changed = std::get<0>(torch::_unique2(changed_inst_ids.cpu().to(torch::kLong).reshape({-1}), true, false, false));
  changed = changed.index({(changed >= 0) & (changed + 1 < offsets.numel())});
  const auto* off = offsets.data_ptr<int64_t>();
  std::vector<torch::Tensor> pieces;
  for (auto node : long_vector(changed)) {
    if (off[node + 1] > off[node]) pieces.push_back(row_ids.slice(0, off[node], off[node + 1]));
  }
  return pieces.empty() ? row_ids.slice(0, 0, 0) : torch::cat(pieces);
}

}  // namespace

/// sync_timing_arc_lut_rows
Json sync_timing_arc_lut_rows(PlaceDataCollection& data, const torch::Tensor& changed_inst_ids, RuntimeArcCache& cache) {
  torch::NoGradGuard no_grad;
  const auto& pin2node = data.conn.pin2node_map;
  const auto& inst_cell_id = data.sizing.inst_cell_id;
  const auto& arc_start = data.sizing.cell_id_2_arc_id_start;
  const auto& flat_arc_info = data.sizing.flat_libarc_info;
  const auto& check_types = data.timing.flat_libarc_check_types;
  const bool has_check_types = check_types.defined() && check_types.numel() == flat_arc_info.size(0);
  const int64_t cell_count = arc_start.numel() - 1;
  Json tables = Json::object();
  int64_t total_updated = 0;
  for (auto [name, arcs_ptr] : {std::pair{"flat_inst_arcs_by_level", &data.timing.flat_inst_arcs_by_level},
                                std::pair{"endpoints_constraint_arcs", &data.timing.endpoints_constraint_arcs},
                                std::pair{"endpoints_timing_check_arcs", &data.timing.endpoints_timing_check_arcs}}) {
    Json table_summary = {{"row_count", 0}, {"selected_row_count", 0}, {"updated_row_count", 0}, {"semantic_remap_row_count", 0}};
    if (!arcs_ptr->defined() || !arcs_ptr->numel()) {
      tables[name] = table_summary;
      continue;
    }
    auto& arcs = *arcs_ptr;
    if (arcs.dim() != 2 || arcs.size(1) < 4) throw std::runtime_error(std::string(name) + " must contain at least four columns");
    table_summary["row_count"] = arcs.size(0);
    auto& index = cache.row_index[name];
    if (!index.signature[0].matches(arcs) || !index.signature[1].matches(pin2node)) {
      std::tie(index.row_ids, index.offsets) = build_arc_row_index(arcs, pin2node, inst_cell_id.numel());
      index.signature = {TensorIdentity::capture(arcs), TensorIdentity::capture(pin2node)};
    }
    auto rows = changed_arc_rows(index.row_ids, index.offsets, changed_inst_ids);
    table_summary["selected_row_count"] = rows.numel();
    if (!rows.numel()) {
      tables[name] = table_summary;
      continue;
    }
    auto output_pin = arcs.index({rows, 1}).to(torch::kLong);
    auto node_id = pin2node.index({output_pin.clamp(0, std::max<int64_t>(pin2node.numel() - 1, 0))}).to(torch::kLong);
    if (!((node_id >= 0) & (node_id < inst_cell_id.numel())).all().item<bool>()) {
      throw std::runtime_error(std::string(name) + " index contains an invalid instance node");
    }
    auto old_arc_id = arcs.index({rows, 3}).to(torch::kLong);
    if (!((old_arc_id >= 0) & (old_arc_id < flat_arc_info.size(0))).all().item<bool>()) {
      throw std::runtime_error(std::string(name) + " contains an invalid Liberty arc id");
    }
    auto old_info = flat_arc_info.index({old_arc_id}).to(torch::kLong);
    auto source_cell = old_info.select(1, 2);
    auto current_cell = inst_cell_id.index({node_id}).to(torch::kLong);
    if (!((source_cell >= 0) & (source_cell + 1 < arc_start.numel()) & (current_cell >= 0) & (current_cell + 1 < arc_start.numel()))
             .all().item<bool>()) {
      throw std::runtime_error(std::string(name) + " maps to an invalid runtime Liberty cell");
    }
    auto pair_code = source_cell * cell_count + current_cell;
    auto current_arc_id = torch::empty_like(current_cell);
    auto starts = arc_start.to(torch::kLong);
    for (auto code : long_vector(std::get<0>(torch::_unique2(pair_code, true, false, false)))) {
      const std::pair<int64_t, int64_t> pair{code / cell_count, code % cell_count};
      if (!cache.transitions.count(pair)) {
        auto [mapping, summary] = map_liberty_arc_transition(
            pair.first, pair.second, arc_start, flat_arc_info, has_check_types ? check_types : torch::Tensor());
        cache.transitions[pair] = mapping;
        cache.transition_summaries[pair] = summary;
      }
      auto mask = pair_code == code;
      auto offset = old_arc_id.index({mask}) - starts[pair.first].item<int64_t>();
      current_arc_id.index_put_({mask}, cache.transitions[pair].to(offset.device()).index({offset}));
    }
    auto current_start = starts.index({current_cell});
    table_summary["semantic_remap_row_count"] = (current_arc_id != current_start + old_info.select(1, 3)).sum().item<int64_t>();
    auto current_end = starts.index({current_cell + 1});
    auto valid = (current_arc_id >= current_start) & (current_arc_id < current_end) & (current_arc_id >= 0)
                 & (current_arc_id < flat_arc_info.size(0));
    auto mapped = flat_arc_info.index({current_arc_id.clamp(0, flat_arc_info.size(0) - 1)}).to(torch::kLong);
    auto cols = torch::tensor({0, 1, 4, 5}, torch::TensorOptions().dtype(torch::kLong).device(mapped.device()));
    valid = valid & (mapped.select(1, 2) == current_cell)
            & (mapped.index_select(1, cols) == old_info.index_select(1, cols)).all(1);
    if (has_check_types) {
      auto ct = check_types.to(mapped.device(), torch::kLong);
      valid = valid & (ct.index({current_arc_id.clamp(0, flat_arc_info.size(0) - 1)}) == ct.index({old_arc_id}));
    }
    if (!valid.all().item<bool>()) {
      throw std::runtime_error(std::string(name) + " cannot map a resized instance arc by semantic identity");
    }
    arcs.index_put_({rows, 2}, current_cell.to(arcs.scalar_type()));
    arcs.index_put_({rows, 3}, current_arc_id.to(arcs.scalar_type()));
    if (arcs.size(1) >= 5 && mapped.size(1) >= 5) arcs.index_put_({rows, 4}, mapped.select(1, 4).to(arcs.scalar_type()));
    if (arcs.size(1) >= 6 && mapped.size(1) >= 6) arcs.index_put_({rows, 5}, mapped.select(1, 5).to(arcs.scalar_type()));
    const auto local_arc_id = (current_arc_id - current_start).to(arcs.scalar_type());
    if (std::string_view(name) == "flat_inst_arcs_by_level") {
      if (arcs.size(1) >= 7) arcs.index_put_({rows, 6}, local_arc_id);
    } else {
      if (arcs.size(1) >= 8) arcs.index_put_({rows, 7}, local_arc_id);
    }
    table_summary["updated_row_count"] = rows.numel();
    total_updated += rows.numel();
    tables[name] = table_summary;
  }
  Json transitions = Json::array();
  for (const auto& [pair, summary] : cache.transition_summaries) transitions.push_back(summary);
  return {{"status", "ok"}, {"updated_row_count", total_updated}, {"tables", tables},
          {"transition_count", cache.transition_summaries.size()}, {"transitions", transitions},
          {"timing_static_cache_invalidated", true}};
}

Params::Json sync_runtime_cells(const PlaceOptConfig& cfg, const std::vector<int64_t>& inst_ids, const std::vector<int64_t>& cell_ids,
                                const std::vector<int64_t>& applied_vts, const std::vector<double>& applied_sizes,
                                PlaceDataCollection& data, const MacroPlaceDB& /*placedb*/, TimingPropagation* timing_op,
                                PlaceObj* model, SizingWindowGeometry* geometry_window, const std::string& pin_offset_mode,
                                RuntimeArcCache& arc_cache) {
  if (inst_ids.empty() || cell_ids.empty() || inst_ids.size() != cell_ids.size()) {
    return {{"runtime_cell_state_synced", false}, {"runtime_synced_instances", 0}, {"runtime_sync_reason", "no_applied_cells"}};
  }
  if (!geometry_window) throw std::runtime_error("ecc-placeopt: sync_runtime_cells without a geometry window is not migrated yet");
  torch::NoGradGuard no_grad;
  const auto device = data.sizing.inst_cell_id.device();
  auto inst = torch::tensor(inst_ids, torch::kLong).to(device);
  auto cells = torch::tensor(cell_ids, torch::kLong).to(device);
  if (std::set<int64_t>(inst_ids.begin(), inst_ids.end()).size() != inst_ids.size()) {
    throw std::runtime_error("discrete sizing selected an instance more than once");
  }
  const auto& info = data.sizing.flat_libcell_info;
  // DiscreteVtCommit.from_summary
  auto target_vts = info.index({cells, 3}).to(torch::kLong);
  if (!applied_vts.empty()) {
    if (applied_vts.size() != cell_ids.size()) throw std::runtime_error("discrete sizing applied_vts must align with applied cells");
    if (!torch::equal(torch::tensor(applied_vts, torch::kLong), target_vts.cpu())) {
      throw std::runtime_error("discrete sizing target VT does not match the selected library cell");
    }
  }
  auto old_cell_ids = data.sizing.inst_cell_id.index({inst}).clone();
  data.sizing.inst_cell_id.index_put_({inst}, cells.to(data.sizing.inst_cell_id.scalar_type()));
  // DiscreteVtCommit.apply_data_collections
  if (data.sizing.inst_vt_init.defined()) {
    auto& vt_init = data.sizing.inst_vt_init;
    vt_init.index_put_({inst}, 0.0);
    vt_init.index_put_({inst, target_vts}, 1.0);
  }
  if (data.sizing.inst_leakage_init.defined() && data.sizing.flat_libcell_leakage.defined()) {
    data.sizing.inst_leakage_init.index_put_(
        {inst}, data.sizing.flat_libcell_leakage.index({cells}).to(data.sizing.inst_leakage_init.scalar_type()));
  }
  {
    auto main_ids = info.index({cells, 1}).to(torch::kLong);
    auto starts = data.sizing.main_id_2_cell_id_start.index({main_ids}).to(torch::kLong);
    data.sizing.inst_libcell_offset.index_put_({inst}, (cells - starts).to(data.sizing.inst_libcell_offset.scalar_type()));
  }
  // geometry
  auto& node_size_x = data.geom.node_size_x;
  auto& node_size_y = data.geom.node_size_y;
  auto width = data.sizing.flat_libcell_width.index({cells}).to(node_size_x.scalar_type());
  auto height = data.sizing.flat_libcell_height.index({cells}).to(node_size_y.scalar_type());
  const double total_pad = total_cell_padding_width(cfg);
  if (total_pad > 0.0) width = width + total_pad;
  node_size_x.index_put_({inst}, width);
  node_size_y.index_put_({inst}, height);
  data.geom.node_areas.index_put_({inst}, width * height);
  geometry_window->apply_sizes(inst, width, height);
  data.sizing.inst_size_init.index_put_({inst}, info.index({cells, 2}).to(data.sizing.inst_size_init.scalar_type()));
  int64_t changed_pin_count = 0;
  {
    auto pin_nodes = data.conn.pin2node_map.to(torch::kLong);
    auto pin_lib_offset = data.sizing.pin_2_libpin_offset.to(torch::kLong);
    const int64_t n = data.sizing.inst_cell_id.numel();
    auto valid_node = (pin_nodes >= 0) & (pin_nodes < n);
    auto safe_nodes = pin_nodes.clamp(0, std::max<int64_t>(n - 1, 0));
    auto selected = torch::zeros({n}, inst.options().dtype(torch::kBool));
    selected.index_put_({inst}, true);
    auto changed_pins = torch::nonzero(valid_node & selected.index({safe_nodes}) & (pin_lib_offset >= 0)).flatten();
    changed_pin_count = changed_pins.numel();
    if (changed_pin_count > 0) {
      auto changed_nodes = pin_nodes.index({changed_pins});
      auto lib_start = data.sizing.cell_id_2_libpin_id_start.to(torch::kLong);
      auto offsets = pin_lib_offset.index({changed_pins});
      auto libpin = lib_start.index({data.sizing.inst_cell_id.index({changed_nodes}).to(torch::kLong)}) + offsets;
      const auto& flat_x = data.sizing.flat_lib_pin_offset_x;
      const auto& flat_y = data.sizing.flat_lib_pin_offset_y;
      if (!((libpin >= 0) & (libpin < flat_x.numel()) & (libpin < flat_y.numel())).all().item<bool>()) {
        throw std::runtime_error("resized instance pin maps outside library pin geometry");
      }
      auto pin_x = flat_x.index({libpin}).to(data.geom.pin_offset_x.scalar_type());
      auto pin_y = flat_y.index({libpin}).to(data.geom.pin_offset_y.scalar_type());
      if (pin_offset_mode != "delta") throw std::runtime_error("ecc-placeopt: library pin_offset_mode is not migrated yet");
      auto old_lookup = torch::full({n}, -1, inst.options());
      old_lookup.index_put_({inst}, old_cell_ids.to(torch::kLong));
      auto old_cells = old_lookup.index({changed_nodes});
      auto old_libpin = lib_start.index({old_cells.clamp_min(0)}) + offsets;
      auto valid_old = (old_cells >= 0) & (old_libpin >= 0) & (old_libpin < flat_x.numel()) & (old_libpin < flat_y.numel());
      auto old_x = flat_x.index({old_libpin.clamp_min(0)}).to(pin_x.scalar_type());
      auto old_y = flat_y.index({old_libpin.clamp_min(0)}).to(pin_y.scalar_type());
      // Padding is a static per-cell term and cancels in the library delta.
      pin_x = torch::where(valid_old, pin_x - old_x, pin_x);
      pin_y = torch::where(valid_old, pin_y - old_y, pin_y);
      data.geom.pin_offset_x.index_put_({changed_pins}, data.geom.pin_offset_x.index({changed_pins}) + pin_x);
      data.geom.pin_offset_y.index_put_({changed_pins}, data.geom.pin_offset_y.index({changed_pins}) + pin_y);
    }
  }
  auto timing_arc_sync = sync_timing_arc_lut_rows(data, inst, arc_cache);
  // sparse runtimes bind the master columns by tensor version; no static
  // cell-AAT cache exists natively.
  if (timing_op) timing_op->refresh_runtime_cell_tables(data);
  double size_gap = 0.0;
  if (!applied_sizes.empty()) {
    auto size_var = data.get_size_var();
    if (size_var.defined()) {
      auto expected = torch::tensor(applied_sizes, torch::kFloat64).to(size_var.options());
      size_gap = (size_var.index({inst}) - expected).abs().max().item<double>();
      if (size_gap > 1.0e-4) throw std::runtime_error("discrete sizing logits do not match selected legal sizes");
    }
  }
  double vt_gap = 0.0;
  if (!applied_vts.empty()) {
    auto vt_var = data.get_vt_var();
    if (vt_var.defined()) {
      auto expected = torch::zeros({inst.numel(), vt_var.size(1)}, vt_var.options());
      expected.scatter_(1, target_vts.reshape({-1, 1}), 1.0);
      vt_gap = (vt_var.index({inst}) - expected).abs().max().item<double>();
      if (vt_gap > 1.0e-4) throw std::runtime_error("discrete sizing VT logits do not match selected legal VTs");
    }
  }
  if (model) model->clear_timing_geometry_cache();
  return {{"runtime_cell_state_synced", true}, {"runtime_synced_instances", inst.numel()}, {"runtime_sync_reason", "applied"},
          {"runtime_geometry_synced", true}, {"runtime_pin_geometry_synced", changed_pin_count},
          {"runtime_timing_arc_lut_sync", timing_arc_sync}, {"legal_size_max_abs_gap", size_gap},
          {"legal_vt_max_abs_gap", vt_gap}, {"timing_cache_invalidated", model != nullptr}};
}

}  // namespace ecc_placeopt::ops
