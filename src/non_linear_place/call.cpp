// Port of dreamplace/NonLinearPlace.py __call__ for place_only, the glue
// around the stages and the final stage:
//   macro-only stop_overflow                           NonLinearPlace.py:3914-3928
//   processed_metrics, significant-overflow check      NonLinearPlace.py:6318-6457
//   global_place_flag == 0 branch                      :6297-6303
//   placedb.apply, net weight reset, final RSMT/HPWL   :6986-7205
// The stages themselves are in global_place.cpp and
// legalize_detailed_place.cpp. Artifact writers (_write_*_artifact),
// timing refresh and fixed-master output summaries are in timing.cpp and
// timing_outputs.cpp; the remaining sizing/report paths follow their owners.

#include <ecc_placeopt/flows/repair_buffering.h>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/gate_projection/gate_projection.h>
#include <ecc_placeopt/flows/projection_runtime_refresh.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ecc_placeopt {

namespace {

[[noreturn]] void unsupported(const std::string& what) {
  throw std::runtime_error("ecc-placeopt: " + what + " is not migrated yet");
}

bool all_defined(std::initializer_list<const torch::Tensor*> tensors) {
  for (const auto* t : tensors) {
    if (!t->defined()) return false;
  }
  return true;
}

void write_projection_artifact_files(const PlaceOptConfig& cfg,
                                     const ops::GateProjectionArtifact& artifact,
                                     const std::optional<ops::GateProjectionPinOffsetArtifact>& pin_offsets) {
  if (cfg.io.result_dir.empty()) return;
  const auto directory = std::filesystem::path(cfg.io.result_dir);
  std::filesystem::create_directories(directory);
  const std::string design = cfg.io.base_design_name.empty() ? "design" : cfg.io.base_design_name;
  const auto write_json = [](const std::filesystem::path& path, const Params::Json& value) {
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot write projection artifact: " + path.string());
    stream << value.dump(2) << '\n';
  };
  const auto write_jsonl = [&](const std::filesystem::path& path, const Params::Json& rows) {
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot write projection artifact: " + path.string());
    for (const auto& row : rows) stream << row.dump() << '\n';
  };
  const auto write_csv = [&](const std::filesystem::path& path,
                             const Params::Json& fields, const Params::Json& rows) {
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot write projection artifact: " + path.string());
    for (std::size_t i = 0; i < fields.size(); ++i) {
      if (i) stream << ',';
      stream << fields[i].get<std::string>();
    }
    stream << '\n';
    for (const auto& row : rows) {
      for (std::size_t i = 0; i < fields.size(); ++i) {
        if (i) stream << ',';
        const auto it = row.find(fields[i].get<std::string>());
        stream << (it == row.end() ? Params::Json(nullptr).dump() : it->dump());
      }
      stream << '\n';
    }
  };
  const auto stem = directory / (design + "_projection");
  write_jsonl(stem.string() + ".jsonl", artifact.records);
  write_csv(stem.string() + ".csv", artifact.fieldnames, artifact.records);
  write_json(directory / (design + "_projection_summary.json"), artifact.summary);
  if (pin_offsets) {
    const auto pin_stem = directory / (design + "_projection_pin_offsets");
    write_jsonl(pin_stem.string() + ".jsonl", pin_offsets->records);
    write_csv(pin_stem.string() + ".csv", pin_offsets->fieldnames, pin_offsets->records);
    write_json(directory / (design + "_projection_pin_offsets_summary.json"), pin_offsets->summary);
  }
}

struct EndpointFocusContext {
  torch::Tensor penalty;
  int64_t instance_count = 0;
  std::string source;
};

struct EndpointArtifactSeeds {
  bool available = false;
  std::vector<int64_t> pin_ids;
  std::string source;
};

std::vector<std::string> parse_csv_record(const std::string& line) {
  std::vector<std::string> fields;
  std::string field;
  bool quoted = false;
  for (std::size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (quoted) {
      if (c == '"') {
        if (i + 1 < line.size() && line[i + 1] == '"') {
          field.push_back('"');
          ++i;
        } else {
          quoted = false;
        }
      } else {
        field.push_back(c);
      }
    } else if (c == '"') {
      quoted = true;
    } else if (c == ',') {
      fields.push_back(std::move(field));
      field.clear();
    } else {
      field.push_back(c);
    }
  }
  fields.push_back(std::move(field));
  if (!fields.empty() && !fields.back().empty() && fields.back().back() == '\r') {
    fields.back().pop_back();
  }
  return fields;
}

std::optional<double> artifact_float(const std::string& value) {
  if (value.empty()) return std::nullopt;
  try {
    std::size_t consumed = 0;
    const double result = std::stod(value, &consumed);
    if (consumed != value.size()) return std::nullopt;
    return result;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

EndpointArtifactSeeds load_endpoint_artifact_seeds(const PlaceOptConfig& cfg,
                                                   const PlaceDataCollection& data) {
  if (cfg.io.result_dir.empty()) return {};
  const auto design = cfg.io.base_design_name.empty() ? std::string("design") : cfg.io.base_design_name;
  const auto path = std::filesystem::path(cfg.io.result_dir) /
                    (design + "_place_stage_endpoint_timing_compare.csv");
  std::ifstream stream(path);
  if (!stream) return {};

  const auto header_line = [&] {
    std::string line;
    if (!std::getline(stream, line)) return std::vector<std::string>{};
    return parse_csv_record(line);
  }();
  std::unordered_map<std::string, std::size_t> columns;
  for (std::size_t i = 0; i < header_line.size(); ++i) columns.emplace(header_line[i], i);
  const auto pin_it = columns.find("pin_name");
  if (pin_it == columns.end()) {
    return {true, {}, "artifact_top_endpoints_empty"};
  }
  const auto cpp_it = columns.find("cpp_slack");
  const auto py_it = columns.find("py_slack");
  struct Row {
    std::string pin_name;
    double ranking_slack = std::numeric_limits<double>::infinity();
  };
  std::vector<Row> rows;
  std::string line;
  while (std::getline(stream, line)) {
    const auto fields = parse_csv_record(line);
    if (pin_it->second >= fields.size()) continue;
    Row row{fields[pin_it->second], std::numeric_limits<double>::infinity()};
    auto value_at = [&](const std::unordered_map<std::string, std::size_t>::const_iterator& it)
        -> std::optional<double> {
      if (it == columns.end() || it->second >= fields.size()) return std::nullopt;
      return artifact_float(fields[it->second]);
    };
    const auto cpp = value_at(cpp_it);
    const auto py = value_at(py_it);
    if (cpp && std::isfinite(*cpp)) row.ranking_slack = *cpp;
    else if (py && std::isfinite(*py)) row.ranking_slack = *py;
    rows.push_back(std::move(row));
  }
  std::stable_sort(rows.begin(), rows.end(), [](const Row& left, const Row& right) {
    return left.ranking_slack < right.ranking_slack;
  });
  if (rows.size() > 10) rows.resize(10);

  std::unordered_map<std::string, int64_t> pin_by_name;
  pin_by_name.reserve(data.pin_names.size());
  for (std::size_t pin = 0; pin < data.pin_names.size(); ++pin) {
    pin_by_name.emplace(data.pin_names[pin], static_cast<int64_t>(pin));
  }
  std::vector<int64_t> pin_ids;
  for (const auto& row : rows) {
    const auto it = pin_by_name.find(row.pin_name);
    if (it != pin_by_name.end()) pin_ids.push_back(it->second);
  }
  return {true, std::move(pin_ids), rows.empty() ? "artifact_top_endpoints_empty" : "artifact_top_endpoints"};
}

EndpointFocusContext build_endpoint_focus_context(
    const ops::GateProjectionCandidates& candidates,
    const torch::Tensor& local_timing, const torch::Tensor& downsize,
    const PlaceOptConfig& cfg, const PlaceDataCollection& data,
    const PlaceOpCollection* op_collections) {
  TORCH_CHECK(op_collections && op_collections->timing_propagation_op,
              "projection_objective_profile=setup_endpoint_focused requires TimingPropagation");
  const auto& timing = *op_collections->timing_propagation_op;
  TORCH_CHECK(timing.pin2node_map.defined() && timing.flat_pin_to_graph_reverse.defined()
                  && timing.flat_pin_to_graph_start_reverse.defined(),
              "projection_objective_profile=setup_endpoint_focused requires endpoint reverse graph");

  std::vector<int64_t> seeds;
  std::string source;
  const auto artifact = load_endpoint_artifact_seeds(cfg, data);
  if (artifact.available) {
    seeds = artifact.pin_ids;
    source = artifact.source;
  } else if (!timing.last_active_endpoint_ids.empty()) {
    seeds = timing.last_active_endpoint_ids;
    source = "active_endpoint_ids";
  } else if (timing.last_endpoint_ids_tensor.defined() && timing.last_endpoint_slack_tensor.defined()
             && timing.last_endpoint_ids_tensor.numel() == timing.last_endpoint_slack_tensor.numel()) {
    auto ids = timing.last_endpoint_ids_tensor.detach().cpu().to(torch::kLong).reshape({-1}).contiguous();
    auto slack = timing.last_endpoint_slack_tensor.detach().cpu().to(torch::kFloat64).reshape({-1}).contiguous();
    const auto* id_ptr = ids.const_data_ptr<int64_t>();
    const auto* slack_ptr = slack.const_data_ptr<double>();
    double worst = std::numeric_limits<double>::infinity();
    int64_t worst_id = -1;
    for (int64_t i = 0; i < ids.numel(); ++i) {
      if (!std::isfinite(slack_ptr[i])) continue;
      if (slack_ptr[i] < 0.) seeds.push_back(id_ptr[i]);
      if (slack_ptr[i] < worst) {
        worst = slack_ptr[i];
        worst_id = id_ptr[i];
      }
    }
    if (!seeds.empty()) source = "negative_endpoint_ids";
    else if (worst_id >= 0) {
      seeds.push_back(worst_id);
      source = "worst_endpoint_id";
    }
  }
  if (seeds.empty() && timing.end_points.defined()) {
    auto endpoints = timing.end_points.detach().cpu().to(torch::kLong).reshape({-1}).contiguous();
    const auto* endpoint_ptr = endpoints.const_data_ptr<int64_t>();
    seeds.assign(endpoint_ptr, endpoint_ptr + endpoints.numel());
    source = "all_end_points";
  }
  TORCH_CHECK(!seeds.empty(),
              "projection_objective_profile=setup_endpoint_focused has no endpoint seed state");

  auto pin_to_node = timing.pin2node_map.detach().cpu().to(torch::kLong).reshape({-1}).contiguous();
  auto reverse_offsets = timing.flat_pin_to_graph_start_reverse.detach().cpu().to(torch::kLong)
                             .reshape({-1}).contiguous();
  auto reverse_edges = timing.flat_pin_to_graph_reverse.detach().cpu().to(torch::kLong)
                           .reshape({-1}).contiguous();
  TORCH_CHECK(reverse_offsets.numel() >= 2,
              "projection endpoint reverse graph must contain pin offsets");
  const int64_t num_pins = std::min<int64_t>(pin_to_node.numel(), reverse_offsets.numel() - 1);
  const auto* offset_ptr = reverse_offsets.const_data_ptr<int64_t>();
  const auto* edge_ptr = reverse_edges.const_data_ptr<int64_t>();
  const auto* node_ptr = pin_to_node.const_data_ptr<int64_t>();
  std::vector<uint8_t> visited(static_cast<size_t>(num_pins), 0);
  std::queue<int64_t> work;
  for (const auto pin : seeds) {
    if (pin >= 0 && pin < num_pins && !visited[static_cast<size_t>(pin)]) {
      visited[static_cast<size_t>(pin)] = 1;
      work.push(pin);
    }
  }
  std::unordered_set<int64_t> cone_nodes;
  while (!work.empty()) {
    const auto pin = work.front();
    work.pop();
    const auto node = node_ptr[pin];
    if (node >= 0) cone_nodes.insert(node);
    const auto begin = std::max<int64_t>(0, offset_ptr[pin]);
    const auto end = std::min<int64_t>(reverse_edges.numel(), offset_ptr[pin + 1]);
    for (int64_t edge = begin; edge < end; ++edge) {
      const auto predecessor = edge_ptr[edge];
      if (predecessor >= 0 && predecessor < num_pins && !visited[static_cast<size_t>(predecessor)]) {
        visited[static_cast<size_t>(predecessor)] = 1;
        work.push(predecessor);
      }
    }
  }

  auto candidate_ids = candidates.inst_ids.detach().cpu().to(torch::kLong).reshape({-1}).contiguous();
  auto focus = torch::zeros({candidate_ids.numel()}, torch::TensorOptions().dtype(torch::kFloat32));
  auto* focus_ptr = focus.data_ptr<float>();
  const auto* candidate_ptr = candidate_ids.const_data_ptr<int64_t>();
  int64_t instance_count = 0;
  for (int64_t i = 0; i < candidate_ids.numel(); ++i) {
    if (cone_nodes.count(candidate_ptr[i])) {
      focus_ptr[i] = 1.0f;
      ++instance_count;
    }
  }
  focus = focus.to(local_timing.device());
  auto focus_score = torch::where(focus > 0, local_timing + 1.0, torch::zeros_like(local_timing));
  return {focus_score.unsqueeze(1) * downsize, instance_count, std::move(source)};
}

ops::GateProjectionScoringContext build_projection_scoring_context(
    const PlaceOptConfig& cfg, const PlaceDataCollection& data,
    const ops::GateProjectionCandidates& candidates,
    const torch::Tensor& continuous_size, const PlaceOpCollection* op_collections) {
  const auto profile = cfg.discrete.projection_objective_profile.empty()
                           ? std::string("current")
                           : cfg.discrete.projection_objective_profile;
  if (profile != "current" && profile != "slew_cap_heavy" && profile != "setup_endpoint_focused") {
    throw std::runtime_error("ecc-placeopt: projection_objective_profile=" + profile
                             + " timing-aware context is not migrated yet");
  }

  auto continuous = continuous_size.index_select(0, candidates.inst_ids).to(torch::kFloat32);
  auto downsize = torch::clamp_min(continuous.unsqueeze(1) - candidates.candidate_sizes, 0.0);
  auto area = torch::clamp_min(candidates.candidate_sizes - continuous.unsqueeze(1), 0.0);
  const double total_size = std::max(continuous.clamp_min(0.0).sum().item<double>(), 1.0);
  auto density = area / total_size;

  torch::Tensor current_leakage = torch::zeros_like(continuous);
  if (data.sizing.flat_libcell_leakage.defined()) {
    auto valid = candidates.current_cell_ids >= 0;
    if (valid.any().item<bool>()) {
      auto rows = torch::nonzero(valid).flatten();
      auto cells = candidates.current_cell_ids.index_select(0, rows);
      current_leakage.index_put_({rows}, data.sizing.flat_libcell_leakage.to(continuous.options()).index_select(0, cells));
    }
  }
  const double leakage_reference = std::max(current_leakage.clamp_min(0.0).mean().item<double>(), 1.0);
  auto leakage = candidates.candidate_leakages.clamp_min(0.0) / leakage_reference;

  auto local_timing = torch::zeros_like(continuous);
  const bool has_pin_slack = data.timing.pin_slack.defined();
  if (has_pin_slack && data.conn.pin2node_map.defined()) {
    auto slack = data.timing.pin_slack.detach().cpu().to(torch::kFloat32).contiguous();
    auto nodes = data.conn.pin2node_map.detach().cpu().to(torch::kLong).contiguous();
    auto node_slack = torch::full({data.sizing.inst_main_id.numel()}, std::numeric_limits<float>::infinity(), torch::kFloat32);
    auto* node_values = node_slack.data_ptr<float>();
    const auto* slack_values = slack.data_ptr<float>();
    const auto* node_ids = nodes.data_ptr<int64_t>();
    for (int64_t pin = 0; pin < std::min<int64_t>(slack.numel(), nodes.numel()); ++pin) {
      const auto node = node_ids[pin];
      if (node < 0 || node >= node_slack.numel() || !std::isfinite(slack_values[pin])) continue;
      node_values[node] = std::min(node_values[node], slack_values[pin]);
    }
    auto local_cpu = torch::clamp_min(-node_slack, 0.0);
    local_cpu = torch::where(torch::isfinite(local_cpu), local_cpu, torch::zeros_like(local_cpu));
    local_timing = local_cpu.to(continuous.device()).index_select(0, candidates.inst_ids);
  }

  torch::Tensor slew_overflow = torch::zeros_like(continuous);
  torch::Tensor cap_overflow = torch::zeros_like(continuous);
  bool slew_cap_available = false;
  EndpointFocusContext endpoint_focus;
  if (profile == "slew_cap_heavy") {
    TORCH_CHECK(op_collections && op_collections->timing_propagation_op,
                "projection_objective_profile=slew_cap_heavy requires TimingPropagation");
    TORCH_CHECK(all_defined({&data.conn.pin2node_map, &data.sizing.inst_main_id, &data.sizing.inst_libcell_offset,
                             &data.sizing.inst_is_sizeable, &data.sizing.pin_2_libpin_offset,
                             &data.sizing.main_id_2_cell_id_start, &data.sizing.cell_id_2_libpin_id_start,
                             &data.sizing.flat_libcell_info, &data.sizing.flat_lib_pin_slew_limit,
                             &data.sizing.flat_lib_pin_cap_limit, &data.sizing.flat_lib_pin_cap}),
                "projection_objective_profile=slew_cap_heavy requires pin-limit metadata");
    const auto& timing = *op_collections->timing_propagation_op;
    const bool fixed_pin_arrays = timing.pin_rtran.defined() && timing.pin_ftran.defined()
                                  && timing.pin_net_cap_rise.defined() && timing.pin_net_cap_fall.defined();
    const bool live_pin_arrays = timing.pin_rtran_live.defined() && timing.pin_ftran_live.defined()
                                 && timing.pin_net_cap_rise_live.defined() && timing.pin_net_cap_fall_live.defined();
    TORCH_CHECK(fixed_pin_arrays || live_pin_arrays,
                "projection_objective_profile=slew_cap_heavy requires fixed-master or live pin timing arrays");

    auto [inst_pins_mask, active_pin_ids] = PlaceObj::pin_2_libpin_ids(data.sizing.inst_libcell_offset, data);
    auto pin2lib = torch::zeros({data.conn.pin2node_map.numel()}, active_pin_ids.options());
    pin2lib.index_put_({inst_pins_mask}, active_pin_ids);
    inst_pins_mask = inst_pins_mask.to(torch::kBool);
    auto cap_base = torch::zeros_like(pin2lib, torch::TensorOptions().dtype(torch::kFloat32));
    auto valid_pin_ids = inst_pins_mask & (pin2lib >= 0)
                         & (pin2lib < data.sizing.flat_lib_pin_cap.numel());
    if (valid_pin_ids.any().item<bool>()) {
      auto pins = torch::nonzero(valid_pin_ids).flatten();
      cap_base.index_put_({pins}, data.sizing.flat_lib_pin_cap.to(cap_base.options()).index_select(0, pin2lib.index_select(0, pins)));
    }
    auto output_pin_mask = inst_pins_mask & (cap_base == 0.0);
    auto limits = ops::compute_size_interpolated_pin_properties(
        {data.sizing.flat_lib_pin_slew_limit, data.sizing.flat_lib_pin_cap_limit},
        data.conn.pin2node_map, data.sizing.inst_main_id, data.sizing.inst_libcell_offset, data.sizing.inst_is_sizeable,
        data.sizing.pin_2_libpin_offset, data.sizing.main_id_2_cell_id_start, data.sizing.cell_id_2_libpin_id_start,
        data.sizing.flat_libcell_info, data.get_size_var(), data.get_vt_var(), inst_pins_mask);
    auto rise_slew = fixed_pin_arrays ? timing.pin_rtran : timing.pin_rtran_live;
    auto fall_slew = fixed_pin_arrays ? timing.pin_ftran : timing.pin_ftran_live;
    auto rise_cap = fixed_pin_arrays ? timing.pin_net_cap_rise : timing.pin_net_cap_rise_live;
    auto fall_cap = fixed_pin_arrays ? timing.pin_net_cap_fall : timing.pin_net_cap_fall_live;
    slew_overflow = ops::aggregate_pin_violation_per_instance(
        rise_slew, fall_slew, inst_pins_mask, limits[0], data.conn.pin2node_map, candidates.inst_ids,
        data.sizing.inst_main_id.numel()).to(continuous.device());
    cap_overflow = ops::aggregate_pin_violation_per_instance(
        rise_cap, fall_cap, output_pin_mask, limits[1], data.conn.pin2node_map, candidates.inst_ids,
        data.sizing.inst_main_id.numel()).to(continuous.device());
    slew_cap_available = true;
  }
  if (profile == "setup_endpoint_focused") {
    endpoint_focus = build_endpoint_focus_context(candidates, local_timing, downsize, cfg, data, op_collections);
  }

  ops::GateProjectionScoringContext context;
  context.candidate_terms["timing_penalty"] = local_timing.unsqueeze(1) * downsize;
  context.candidate_terms["area_penalty"] = area;
  context.candidate_terms["density_penalty"] = density;
  context.candidate_terms["leakage_penalty"] = leakage;
  if (profile == "slew_cap_heavy") {
    context.candidate_terms["slew_penalty"] = slew_overflow.unsqueeze(1) * downsize;
    context.candidate_terms["cap_penalty"] = cap_overflow.unsqueeze(1) * downsize;
    context.term_weights = {{"timing_penalty", 1.0}, {"slew_penalty", 2.0}, {"cap_penalty", 2.0},
                            {"area_penalty", 0.02}, {"density_penalty", 0.02}, {"leakage_penalty", 0.05}};
  } else if (profile == "setup_endpoint_focused") {
    context.candidate_terms["endpoint_focus_penalty"] = endpoint_focus.penalty;
    context.term_weights = {{"timing_penalty", 1.0}, {"area_penalty", 0.03}, {"density_penalty", 0.03},
                            {"leakage_penalty", 0.08}, {"endpoint_focus_penalty", 2.0}};
  } else {
    context.term_weights = {{"timing_penalty", 1.0}, {"area_penalty", 0.05},
                            {"density_penalty", 0.05}, {"leakage_penalty", 0.1}};
  }
  context.metadata = {{"projection_objective_profile", profile},
                      {"continuous_total_size", total_size},
                      {"current_total_leakage", current_leakage.clamp_min(0.0).sum().item<double>()},
                      {"mean_current_leakage", current_leakage.clamp_min(0.0).mean().item<double>()},
                      {"timing_score_source", has_pin_slack ? "pin_slack" : "zero_fallback"},
                      {"slew_cap_score_source", profile != "slew_cap_heavy" ? "disabled"
                          : (slew_cap_available ? (op_collections && op_collections->timing_propagation_op
                              && op_collections->timing_propagation_op->pin_rtran.defined()
                              ? "fixed_pin_arrays" : "live_pin_arrays_fallback") : "unavailable")},
                      {"endpoint_focus_source", profile == "setup_endpoint_focused" ? endpoint_focus.source : "disabled"},
                      {"endpoint_focus_instance_count", profile == "setup_endpoint_focused"
                          ? endpoint_focus.instance_count : 0}};
  return context;
}

}  // namespace

Params::Json NonLinearPlace::sync_projected_real_size(const PlaceOptConfig& cfg) {
  auto& d = *data_collections;
  last_projection_result.reset();
  if (!d.get_size_var().defined() || !d.get_vt_var().defined()) return {{"applied", false}};
  const auto& resolver = cfg.discrete.projection_resolver;
  torch::NoGradGuard no_grad;
  auto inst_ids = torch::nonzero(d.sizing.inst_is_sizeable).flatten();
  if (!inst_ids.numel()) return {{"applied", false}};
  ops::GateProjectionData projection_data{
      d.sizing.inst_main_id, d.sizing.inst_cell_id, d.sizing.inst_libcell_offset, d.sizing.inst_is_sizeable,
      d.sizing.inst_size_lower, d.sizing.inst_size_upper, d.sizing.inst_vt_mask,
      d.sizing.main_id_2_cell_id_start, d.sizing.flat_libcell_info,
      d.sizing.flat_libcell_leakage, d.sizing.flat_libcell_dont_use};
  const auto candidates = ops::enumerate_gate_projection_candidates(projection_data, inst_ids);
  auto scoring_context = build_projection_scoring_context(cfg, d, candidates, d.get_size_var(), &op_collections);
  const auto projection = ops::project_gate_projection(
      projection_data, d.get_size_var(), d.get_vt_var(), inst_ids, resolver, 1.0, 1.0, 1e-3, 1e-9,
      &scoring_context);
  const auto has_legal = projection.has_legal_candidate;
  if (!has_legal.any().item<bool>()) return {{"applied", false}, {"reason", "no_legal_projection"}};

  std::optional<ops::GateProjectionPinOffsetArtifact> pin_offsets;
  if (all_defined({&d.geom.pin_offset_x, &d.geom.pin_offset_y, &d.conn.flat_node2pin_map,
                   &d.conn.flat_node2pin_start_map, &d.sizing.pin_2_libpin_offset,
                   &d.sizing.cell_id_2_libpin_id_start, &d.sizing.flat_lib_pin_offset_x,
                   &d.sizing.flat_lib_pin_offset_y})) {
    ops::GateProjectionPinOffsetData pin_data{
        d.geom.pin_offset_x, d.geom.pin_offset_y, d.conn.flat_node2pin_map, d.conn.flat_node2pin_start_map,
        d.sizing.pin_2_libpin_offset, d.sizing.cell_id_2_libpin_id_start, d.sizing.flat_lib_pin_offset_x,
        d.sizing.flat_lib_pin_offset_y};
    pin_offsets = ops::build_gate_projection_pin_offset_artifact(projection_data, projection, pin_data);
  }
  const auto artifact = ops::build_gate_projection_artifact(projection_data, projection, &scoring_context,
                                                             pin_offsets ? &*pin_offsets : nullptr);
  write_projection_artifact_files(cfg, artifact, pin_offsets);
  last_projection_result = projection;
  return {{"applied", true}, {"reason", "legal_projection"}, {"updated_instances", inst_ids.numel()}};
}

Params::Json NonLinearPlace::apply_projection_runtime_refresh(const PlaceOptConfig& cfg, MacroPlaceDB& placedb) {
  if (!last_projection_result) return {{"runtime_refresh_applied", false}, {"num_changed_instances", 0}};
  auto& d = *data_collections;
  flows::ProjectionRuntimeView view{
      d.sizing.inst_cell_id, d.sizing.inst_libcell_offset, d.sizing.inst_size_init,
      d.sizing.real_size, d.sizing.vt_logits, d.geom.node_size_x, d.geom.node_size_y, d.geom.node_areas,
      d.geom.original_node_size_x, d.geom.original_node_size_y,
      d.sizing.flat_libcell_width, d.sizing.flat_libcell_height,
      {d.geom.pin_offset_x, d.geom.pin_offset_y, d.conn.flat_node2pin_map, d.conn.flat_node2pin_start_map,
       d.sizing.pin_2_libpin_offset, d.sizing.cell_id_2_libpin_id_start, d.sizing.flat_lib_pin_offset_x, d.sizing.flat_lib_pin_offset_y},
      d.geom.original_pin_offset_x, d.geom.original_pin_offset_y};
  auto update = flows::apply_projected_runtime_refresh(
      *last_projection_result, view, cfg.geometry.cell_padding_x, cfg.geometry.single_side_cell_padding_flag);
  auto summary = update.summary;
  const auto indices = update.changed_inst_ids.to(torch::kCPU).contiguous();
  const auto cells = d.sizing.inst_cell_id.to(torch::kCPU, torch::kInt32).contiguous();
  const auto offsets = d.sizing.inst_libcell_offset.to(torch::kCPU, torch::kInt32).contiguous();
  const auto sizes = d.sizing.inst_size_init.to(torch::kCPU, torch::kFloat32).contiguous();
  const auto widths = d.geom.node_size_x.to(torch::kCPU, torch::kFloat32).contiguous();
  const auto heights = d.geom.node_size_y.to(torch::kCPU, torch::kFloat32).contiguous();
  for (int64_t row = 0; row < indices.numel(); ++row) {
    const auto id = indices[row].item<int64_t>();
    placedb.timing->inst_cell_id.data[id] = cells[id].item<int32_t>();
    placedb.timing->inst_libcell_offset.data[id] = offsets[id].item<int32_t>();
    placedb.timing->inst_size_init.data[id] = sizes[id].item<float>();
    placedb.node_size_x[id] = widths[id].item<float>();
    placedb.node_size_y[id] = heights[id].item<float>();
    if (id >= 0 && static_cast<std::size_t>(id) < placedb.node_is_fs.size()) {
      placedb.node_is_fs[static_cast<std::size_t>(id)] = 0;
    }
    if (d.geom.node_is_fs.defined() && id >= 0 && id < d.geom.node_is_fs.numel()) {
      d.geom.node_is_fs[id] = 0;
    }
  }
  for (int64_t row = 0; row < update.changed_pin_ids.numel(); ++row) {
    const auto id = update.changed_pin_ids[row].item<int64_t>();
    placedb.pin_offset_x[id] = d.geom.pin_offset_x[id].item<float>();
    placedb.pin_offset_y[id] = d.geom.pin_offset_y[id].item<float>();
  }
  if (indices.numel()) {
    if (model) model->clear_timing_geometry_cache();
    const auto& topology = refresh_live_timing_topology(cfg, placedb, pos);
    summary["runtime_topology_rebuilt"] = topology.topology_update_kind == "topology_rebuild";
  } else summary["runtime_topology_rebuilt"] = false;
  summary["timing_cache_invalidated"] = model != nullptr && indices.numel() != 0;
  const auto directory = std::filesystem::path(cfg.io.result_dir.empty() ? "." : cfg.io.result_dir);
  const std::string design = cfg.io.base_design_name.empty() ? "design" : cfg.io.base_design_name;
  std::ofstream stream(directory / (design + "_projection_runtime_refresh_summary.json"));
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream << summary.dump(2) << '\n';
  return summary;
}

Params::Json NonLinearPlace::project_real_size_after_optimizer_step(const PlaceOptConfig& cfg) {
  auto& d = *data_collections;
  if (d.sizing_parameterization != SizingParameterization::RealSize || !d.sizing.real_size.defined()) return Params::Json();
  auto& parameter = d.sizing.real_size;
  if (!torch::isfinite(parameter.detach()).all().item<bool>()) throw std::invalid_argument("real_size parameter must contain only finite values");
  auto lower = d.sizing.inst_size_lower.to(parameter.options().requires_grad(false));
  auto upper = d.sizing.inst_size_upper.to(parameter.options().requires_grad(false));
  if (torch::any(upper < lower).item<bool>()) throw std::invalid_argument("inst_size_upper must be greater than or equal to inst_size_lower");
  auto before = parameter.detach().clone();
  auto projected = torch::minimum(torch::maximum(before, lower), upper);
  int64_t fixed_count = 0;
  if (d.sizing.continuous_size_trainable_mask.defined()) {
    auto fixed_mask = ~d.sizing.continuous_size_trainable_mask.to(torch::kBool);
    fixed_count = fixed_mask.sum().item<int64_t>();
    auto fixed_values = torch::minimum(torch::maximum(d.sizing.inst_size_init.to(parameter.options().requires_grad(false)), lower), upper);
    projected = torch::where(fixed_mask, fixed_values, projected);
  }
  const auto lower_clamped = ((before < lower) & (projected == lower)).sum().item<int64_t>();
  const auto upper_clamped = ((before > upper) & (projected == upper)).sum().item<int64_t>();
  const double max_delta = projected.numel() > 0 ? (projected - before).abs().max().item<double>() : 0.0;
  {
    torch::NoGradGuard no_grad;
    parameter.copy_(projected);
  }
  return {{"applied", true}, {"reason", "post_step_projection"}, {"lower_clamped_count", lower_clamped},
          {"upper_clamped_count", upper_clamped}, {"fixed_instance_count", fixed_count}, {"max_projection_delta", max_delta},
          {"parameterization", "real_size"},
          {"learning_rate", cfg.discrete.real_size_learning_rate}};
}

NonLinearPlace::Result NonLinearPlace::operator()(PlaceOptConfig& cfg, MacroPlaceDB& placedb) {
  // P4 supports the CPU fixed-master timing path; unmigrated owners reject
  // their own modes before any placement output is committed.
  reset_timing_schedule(cfg);
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<std::shared_ptr<EvalMetrics>> all_metrics;
  int64_t iteration = 0;
  Result result{inf, inf, {{-1}, {-1}, {-1}, {-1}}, "failed"};
  const double original_stop_overflow = cfg.gp.stop_overflow;
  struct CleanupGuard {
    NonLinearPlace& self;
    PlaceOptConfig& cfg;
    double original_stop_overflow;
    ~CleanupGuard() {
      self.release_size_only_frozen_topology(cfg);
      cfg.gp.stop_overflow = original_stop_overflow;
    }
  } cleanup_guard{*this, cfg, original_stop_overflow};
  if (cfg.gp.macro_only && cfg.gp.macro_place_flag) {
    // total_movable_cell_area is np.float32, total_movable_node_area a float
    const double stop_overflow = std::min(
        0.1, static_cast<double>(placedb.total_movable_cell_area) * 0.2 / placedb.total_movable_node_area);
    cfg.gp.stop_overflow = stop_overflow;
    std::clog << "macro-only stop_overflow = " << stop_overflow << "\n";
  }
  const bool global_place_flag = cfg.gp.global_place_flag;
  const bool is_place_only = cfg.discrete.placement_sizing_mode == PlacementSizingMode::PlaceOnly;
  if (global_place_flag) {
    all_metrics = global_place(cfg, placedb);
    if (last_gp_outcome != flows::GpRunOutcome::kCompleted) {
      result.outcome = last_gp_outcome;
      result.status = last_gp_outcome == flows::GpRunOutcome::kBoundedStop ? "ok" : "restart";
      return result;
    }
    iteration = static_cast<int64_t>(all_metrics.size());
    // _processed_global_place_metrics
    result.processed_metrics = {};
    for (const auto& m : all_metrics) {
      if (!m->objective.defined() || !m->hpwl.defined() || !m->overflow.defined() || !m->max_density.defined()) {
        continue;
      }
      auto objective = m->objective.item<double>();
      // The size-only Python metric retains the objective evaluated before
      // Adam's parameter update. Reconstruct its timing-only scalar from the
      // same WNS/TNS snapshot so a post-projection refresh cannot replace the
      // final PPA objective with a different float result.
      if (!is_place_only
          && cfg.timing.timing_objective_lane == TimingObjectiveLane::TimingOnly
          && m->timing.wns && m->timing.tns
          && (*m->timing.wns != 0. || *m->timing.tns != 0.)) {
        const double wns_coeff = cfg.timing.timing_wns_coeff;
        const double tns_coeff = cfg.timing.timing_tns_coeff;
        objective = static_cast<double>(-
            (static_cast<float>(wns_coeff) * static_cast<float>(*m->timing.wns)
             + static_cast<float>(tns_coeff) * static_cast<float>(*m->timing.tns)));
      }
      result.processed_metrics.objective.push_back(objective);
      result.processed_metrics.hpwl.push_back(m->hpwl.item<double>());
      result.processed_metrics.overflow.push_back(m->overflow.item<double>());
      result.processed_metrics.density.push_back(m->max_density.item<double>());
    }
    // the post-GP timing refresh is skipped under a cooptimization owner
    if (!inflation_s5b1) refresh_timing_metrics(cfg, placedb, pos.detach());
    // A zero-iteration stage (size_only timing model) records no metric.
    const bool has_metric = !all_metrics.empty();
    if (!has_metric) {
      auto cur_metric = std::make_shared<EvalMetrics>(iteration);
      all_metrics.push_back(cur_metric);
      cur_metric->evaluate({{"hpwl", op_collections.hpwl_op}}, {}, pos, 0);
    }
    // in case of significant divergence, no need to run legalizer
    // (_overflow_blocks_placement_success: place_only only)
    const auto& last = all_metrics.back();
    const bool overflow_blocks = is_place_only;
    const double tolerance = std::max(0.0, cfg.gp.placement_overflow_tolerance);
    const double stop_overflow = cfg.gp.stop_overflow;
    if (cfg.gp.plot_flag) {
      plot(cfg, 9999, pos);
      plot(cfg, iteration, pos);
    }
    const bool last_ov_high = has_metric && (last->overflow[-1] > stop_overflow + tolerance).item<bool>();
    const bool last_hpwl_finite =
        !has_metric || !last->hpwl.defined() || torch::isfinite(last->hpwl).all().item<bool>();
    const bool last_ov_finite =
        !has_metric || !last->overflow.defined() || torch::isfinite(last->overflow[-1]).item<bool>();
    const double last_ov_val = (has_metric && last->overflow.defined()) ? last->overflow[-1].item<double>() : inf;
    const double movable_util =
        placedb.total_space_area > 0.0 ? (placedb.total_movable_node_area / placedb.total_space_area) : 1.0;
    const bool sparse_movable_fallback =
        last_hpwl_finite && last_ov_finite && last_ov_val <= 0.5 &&
        placedb.num_movable_nodes() > 0 && placedb.num_movable_nodes() <= 1024 &&
        movable_util < 0.05;
    if (has_metric && overflow_blocks && (last_ov_high || !last_hpwl_finite || !last_ov_finite)) {
      if (inflation_s5b1 && last_hpwl_finite && last_ov_finite) {
        std::clog << "WARNING: overflow is above stop threshold (" << last_ov_val
                  << " > " << stop_overflow << " + " << tolerance
                  << "), proceeding to S5B1 terminal materialization & legalization instead of aborting\n";
      } else if (sparse_movable_fallback) {
        std::clog << "WARNING: sparse design (" << placedb.num_movable_nodes()
                  << " movable cells, util=" << (100.0 * movable_util)
                  << "%) ended GP with bounded finite overflow " << last_ov_val
                  << " > " << stop_overflow << " + " << tolerance
                  << "; proceeding with best GP coordinates instead of aborting\n";
      } else {
        std::clog << "WARNING: overflow is significant " << last_ov_val << " (threshold "
                  << stop_overflow << " + tolerance " << tolerance
                  << ") or hpwl is infinity or nan, skip legalization and detail placement steps\n";
        if (cfg.gp.plot_flag) plot(cfg, 9999, pos);
        if (cfg.timing.with_sta) write_timing_output_artifacts(cfg, result, iteration, *last,
          false, "skip_legalization_significant_overflow");
        cfg.gp.stop_overflow = original_stop_overflow;
        return result;
      }
    }
    if (inflation_s5b1) {
      // cooptimization.prepare_terminal_request, then
      // _safe_stop_after_joint_buffer_request: PlacementEngine owns the commit
      inflation_s5b1->prepare_terminal_request(*model, pos, iteration);
      std::clog << "joint buffer commit request is ready; stop the inner window before physical mutation so "
                   "PlacementEngine can own commit and rebuild\n";
      s5b1_safe_stopped = true;
      result.rsmt_wl = result.hpwl = std::numeric_limits<double>::quiet_NaN();
      result.status = "ok";
      cfg.gp.stop_overflow = original_stop_overflow;
      return result;
    }
  } else {
    auto cur_metric = std::make_shared<EvalMetrics>(iteration);
    all_metrics.push_back(cur_metric);
    cur_metric->evaluate({{"hpwl", op_collections.hpwl_op}}, {}, pos, 0);
    std::clog << cur_metric->str() << "\n";
    if (cfg.gp.plot_flag) plot(cfg, 9999, pos);
  }
  if (stage_hook) stage_hook("global_place", pos);

  if (global_place_flag && cfg.repair.repair_buffering_enable && !s5b1_safe_stopped
      && rawdb_ref && rawdb_timing_ref) {
    std::unique_ptr<PlacementLegalizer> terminal_legalizer;
    const auto rb_stage = flows::reenter_after_repair_buffering(
        *this, cfg, placedb, *rawdb_ref, *rawdb_timing_ref, &terminal_legalizer);
    cfg.gp.stop_overflow = original_stop_overflow;
    if (rb_stage.legalize_result) {
      result.rsmt_wl = rb_stage.legalize_result->rsmt_wl;
      result.hpwl = rb_stage.legalize_result->hpwl;
      result.status = rb_stage.legalize_result->status;
    }
    if (terminal_legalizer) {
      pos = terminal_legalizer->pos;
      data_collections = std::move(terminal_legalizer->data_collections);
      legality_check_op = std::move(terminal_legalizer->legality_check_op);
    }
    if (stage_hook) stage_hook("final", pos);
    return result;
  }

  legalize_and_detailed_place(cfg, placedb, all_metrics, iteration);

  // placedb.apply(cfg, movable x, movable y)
  if (!skip_idb_writeback) {
    const auto cur_pos = pos.detach().cpu().contiguous();
    if (cfg.gp.plot_flag) plot(cfg, iteration, cur_pos);
    const int64_t num_nodes = placedb.num_nodes();
    const int64_t num_movable = placedb.num_movable_nodes();
    const float* p = cur_pos.data_ptr<float>();
    placedb.apply(cfg, std::vector<float>(p, p + num_movable),
                  std::vector<float>(p + num_nodes, p + num_nodes + num_movable));
  }
  torch::NoGradGuard no_grad;
  data_collections->conn.net_weights.fill_(1.0);
  // Python writes the size-only timing artifacts from the last GP objective
  // before the final real-size projection.  Capture both values before the
  // projected-state timing check below can overwrite the live owners.
  if (!is_place_only && model) {
    pre_projection_timing_objective_terms = model->last_timing_objective_terms;
  }
  if (cfg.timing.with_sta && !placedb.gr_sizing && model && op_collections.steiner_topo_op) {
    const bool previous_fast_loop = cfg.timing.production_fast_loop;
    const bool previous_timing_fast_loop = op_collections.timing_propagation_op
                                               ? op_collections.timing_propagation_op->production_fast_loop
                                               : false;
    // Sizing projection consumes the slack publication policy of the GP
    // state. The full-RAT final check follows projection; running it here
    // would create pin_slack and change an otherwise zero timing penalty.
    // Place-only has no projection and can finish its full report now.
    if (is_place_only) {
      cfg.timing.production_fast_loop = false;
      if (op_collections.timing_propagation_op) op_collections.timing_propagation_op->production_fast_loop = false;
    }
    refresh_live_timing_topology(cfg, placedb, pos);
    write_flute_lengths(cfg, placedb);
    record_timing_metrics(model->timing_obj(pos));
    cfg.timing.production_fast_loop = previous_fast_loop;
    if (op_collections.timing_propagation_op) op_collections.timing_propagation_op->production_fast_loop = previous_timing_fast_loop;
  }
  // without the live timing stack: an extra RSMT evaluation when global
  // placement ran, then the final RSMT and HPWL
  if (global_place_flag && !placedb.gr_sizing) {
    const double rsmt_wl = (op_collections.rsmt_wl_op(pos) / placedb.dbu).item<double>();
    std::clog << "flute rsmt " << rsmt_wl << " um\n";
  }
  result.hpwl = op_collections.hpwl_op(pos).item<double>();
  result.rsmt_wl = (op_collections.rsmt_wl_op(pos) / placedb.dbu).item<double>();
  std::clog << "flute rsmt " << result.rsmt_wl << " um\n";
  std::clog << "unweighted hpwl " << result.hpwl << "\n";
  result.status = "ok";
  if (cfg.timing.with_sta) write_timing_output_artifacts(cfg, result, iteration, *all_metrics.back(),
    cfg.gp.legalize_flag);
  // Projection artifacts describe the continuous state. Apply the same
  // selected frame to runtime and IDB before the caller's terminal STA.
  if (!is_place_only) {
    last_projection_sync = sync_projected_real_size(cfg);
    const auto refresh = apply_projection_runtime_refresh(cfg, placedb);
    if (refresh.value("num_changed_instances", int64_t{0}) > 0) {
      const auto cur_pos = pos.detach().cpu().contiguous();
      const auto* p = cur_pos.data_ptr<float>();
      const auto movable = placedb.num_movable_nodes(), nodes = placedb.num_nodes();
      placedb.apply(cfg, {p, p + movable}, {p + nodes, p + nodes + movable});
      std::clog << "projection runtime refresh committed " << refresh["num_changed_instances"] << " projected masters\n";
    }
    if (cfg.timing.with_sta && !placedb.gr_sizing && model && op_collections.steiner_topo_op) {
      const bool previous_fast_loop = cfg.timing.production_fast_loop;
      const bool previous_timing_fast_loop = op_collections.timing_propagation_op
          && op_collections.timing_propagation_op->production_fast_loop;
      cfg.timing.production_fast_loop = false;
      if (op_collections.timing_propagation_op) op_collections.timing_propagation_op->production_fast_loop = false;
      refresh_live_timing_topology(cfg, placedb, pos);
      record_timing_metrics(model->timing_obj(pos));
      cfg.timing.production_fast_loop = previous_fast_loop;
      if (op_collections.timing_propagation_op)
        op_collections.timing_propagation_op->production_fast_loop = previous_timing_fast_loop;
    }
  }
  release_size_only_frozen_topology(cfg);
  cfg.gp.stop_overflow = original_stop_overflow;
  if (stage_hook) stage_hook("final", pos);
  return result;
}

}  // namespace ecc_placeopt
