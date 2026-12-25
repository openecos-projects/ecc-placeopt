// Sparse graph helper QA over real captured CPU timing states.

#include "workspace.h"
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/critical_paths.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>
#include <limits>

int main(int argc, char** argv) {
  const bool scalar = argc == 6 && std::string(argv[5]) == "--scalar";
  if (argc != 5 && !scalar) {
    std::cerr << "usage: eval_sparse_paths <workspace> <case> <inputs.pt> <outputs.pt> [--scalar]\n";
    return 2;
  }
  try {
    using namespace ecc_placeopt;
    using namespace ecc_placeopt::ops;
    std::ifstream stream(argv[3], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(input.at("num_threads").toInt());
    at::globalContext().setDeterministicAlgorithms(input.at("deterministic").toBool(), false);
    auto ws = tools::load_workspace(argv[1], argv[2]);
    c10::Dict<std::string, torch::Tensor> output;
    Params::Json metadata = Params::Json::object();
    auto put = [&](const std::string& name, const torch::Tensor& value) { output.insert(name, value.detach()); };
    std::set<std::string> tags;
    for (const auto& item : input) {
      std::string name = item.key().toStringRef();
      if (name.size() > 11 && name.substr(name.size()-11) == ".delay_rise") tags.insert(name.substr(0, name.size()-11));
    }
    for (const auto& tag : tags) {
      auto data = *ws->data;
      if (scalar) data.sparse_timing_view.reset();
      const auto dtype = input.at(tag + ".delay_rise").toTensor().scalar_type();
      data.cast_floating_point_(dtype);
      auto cfg = ws->cfg;
      cfg.timing.timing_aggregation_mode = AggregationMode::Hard;
      cfg.timing.production_fast_loop = !scalar;
      TimingPropagation timing(data, cfg);
      std::array<torch::Tensor, 6> x;
      int index = 0;
      for (const std::string name : {"delay_rise", "delay_fall", "impulse_rise", "impulse_fall", "cap_rise", "cap_fall"}) x[index++] = input.at(tag + "." + name).toTensor();
      timing.request_critical_path_snapshot();
      timing.forward({x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]}, "lut_only");
      auto snapshot = timing.consume_critical_path_snapshot();
      SparseTopology* topology = scalar ? nullptr : &timing.sparse_runtime()->topology();
      std::unique_ptr<CriticalEndpointTraversalPruner> scalar_pruner;
      if (scalar) {
        scalar_pruner = std::make_unique<CriticalEndpointTraversalPruner>(timing.flat_inst_arcs_by_level,
          timing.flat_inst_arcs_by_level_start, timing.pin_pred_start, timing.pin_pred_pin, timing.pin_pred_arc_id,
          timing.start_points, timing.pin2node_map);
        const auto& state = std::get<ScalarTimingSnapshot>(snapshot);
        const auto prefix = tag + ".snapshot.";
        put(prefix + "packed", state.packed); put(prefix + "endpoint_pins", state.endpoint_pins);
        put(prefix + "endpoint_test_ids", state.endpoint_test_ids); put(prefix + "recovery_endpoint_pins", state.recovery_endpoint_pins);
        std::array<std::string, 12> fields{"pin_rise_aat", "pin_fall_aat", "endpoint_rise_slack", "endpoint_fall_slack",
          "recovery_endpoint_rise_slack", "recovery_endpoint_fall_slack", "pin_net_delay_rise", "pin_net_delay_fall",
          "cell_delay_rr", "cell_delay_fr", "cell_delay_rf", "cell_delay_ff"};
        std::array<torch::Tensor, 12> values{state.arrivals[0], state.arrivals[1], state.endpoint_slack[0], state.endpoint_slack[1],
          state.recovery_slack[0], state.recovery_slack[1], state.net_delays[0], state.net_delays[1],
          state.cell_delays[0], state.cell_delays[1], state.cell_delays[2], state.cell_delays[3]};
        for (size_t i = 0; i < fields.size(); ++i) put(prefix + fields[i], values[i]);
        metadata[prefix] = {state.topology_epoch, state.aggregation_mode, state.bytes};
      } else {
        put(tag + ".state_pin", topology->state_pin); put(tag + ".base_cells", topology->base_cells); put(tag + ".legal_states", topology->legal_states);
      }
      for (bool recovery : {false, true}) for (int64_t top : {0, 5}) for (int64_t depth : {0, 4}) {
        auto batch = timing.extract_critical_paths_from_snapshot(snapshot, top, depth, 1e-3, recovery);
        const auto prefix = tag + ".path." + std::to_string(recovery) + "." + std::to_string(top) + "." + std::to_string(depth);
#define PUT_PATH(name) put(prefix + "." #name, batch.name)
        PUT_PATH(path_offsets); PUT_PATH(path_pins); PUT_PATH(path_transitions); PUT_PATH(path_arc_ids); PUT_PATH(endpoint_pins); PUT_PATH(endpoint_test_ids);
        PUT_PATH(endpoint_transitions); PUT_PATH(endpoint_slacks); PUT_PATH(path_valid); PUT_PATH(invalid_reason); PUT_PATH(max_residual_ps);
        if (!scalar) { PUT_PATH(path_state_ids); PUT_PATH(endpoint_state_ids); PUT_PATH(endpoint_check_rows); PUT_PATH(path_arrivals); PUT_PATH(path_delays); }
#undef PUT_PATH
        metadata[prefix] = {batch.failing_state_count, batch.selected_state_count, batch.valid_path_count, batch.invalid_path_count, batch.topology_epoch};
        if (top == 5 && depth == 0 && batch.path_pins.numel()) {
          std::vector<std::string> names;
          for (int64_t i = 0; i < timing.num_pins; ++i) names.push_back("pin:" + std::to_string(i));
          std::vector<std::string> cells;
          for (int64_t i = 0; i <= timing.flat_inst_arcs_by_level.select(1, 2).max().item<int64_t>(); ++i) cells.push_back("cell:" + std::to_string(i));
          std::vector<std::array<std::string, 2>> ports(timing.flat_inst_arcs_by_level.select(1, 3).max().item<int64_t>() + 1, {"A", "Y"});
          auto rows = build_critical_path_rows(batch, timing, names, timing.flat_inst_arcs_by_level, cells, ports);
          auto summary = critical_path_summary(batch, rows); summary.erase("extraction_runtime_ms");
          metadata[prefix + ".report"] = {{"rows", rows}, {"summary", summary}};
        }
      }
      auto endpoints = timing.last_endpoint_ids_tensor.cpu();
      for (int64_t count : {1, 7, 0}) {
        auto selected = count ? endpoints.slice(0, 0, count) : endpoints;
        const auto prefix = tag + ".cone." + std::to_string(count);
        SparseTraversalResult cone;
        if (topology) cone = topology->refresh(selected);
        else {
          auto native = scalar_pruner->refresh(selected);
          cone = {native.kept_flat_arc_indices, native.kept_level_offsets, native.kept_counts_by_level,
            native.kept_pin_indices, native.active_inst_count, native.active_arc_count, native.dropped_arc_count,
            native.parallel_task_count, native.preparation_runtime_ms};
        }
        put(prefix + ".kept_flat_arc_indices", cone.kept_flat_arc_indices); put(prefix + ".kept_level_offsets", cone.kept_level_offsets);
        put(prefix + ".kept_counts_by_level", cone.kept_counts_by_level); put(prefix + ".kept_state_indices", cone.kept_state_indices);
        metadata[prefix] = {cone.active_inst_count, cone.active_arc_count, cone.dropped_arc_count, cone.parallel_task_count};
        auto incidence = timing.compute_active_endpoint_incidence(selected).value();
        put(prefix + ".pin_incidence", incidence.pin_endpoint_incidence_count); put(prefix + ".arc_incidence", incidence.arc_endpoint_incidence_count);
        metadata[prefix + ".incidence"] = {incidence.active_endpoint_count, incidence.pin_incidence_nonzero_count, incidence.arc_incidence_nonzero_count};
      }
      auto criticality = build_criticality_maps_from_timing_op(timing, endpoints.slice(0, 0, 7));
      std::vector<double> sink_slack;
      std::vector<int64_t> incidence_counts;
      for (const auto& [pin, value] : criticality.sink_slack_by_pin) sink_slack.push_back(value);
      for (const auto& [pin, value] : criticality.npath_by_pin) incidence_counts.push_back(value);
      put(tag + ".criticality.slack", torch::tensor(sink_slack, torch::kFloat64));
      put(tag + ".criticality.incidence", torch::tensor(incidence_counts, torch::kLong));
      metadata[tag + ".criticality"] = criticality.summary;
      DynamicCriticalEndpointSelector selector(7, 100., 2, 3, 5);
      for (int64_t iteration : {0, 1, 2, 4, 5, 7, 10}) {
        auto slack = timing.last_endpoint_slack_tensor + torch::arange(endpoints.numel(), timing.last_endpoint_slack_tensor.options()) * double(iteration % 3);
        if (iteration == 4) slack = torch::full_like(slack, std::numeric_limits<double>::infinity());
        auto [active, stats] = selector.refresh(iteration, endpoints, slack);
        auto prefix = tag + ".selector." + std::to_string(iteration);
        put(prefix, torch::tensor(std::vector<int64_t>(active.begin(), active.end()), torch::kLong));
        metadata[prefix] = stats;
      }
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
    std::ofstream(std::string(argv[4]) + ".json") << metadata.dump(2) << '\n';
  } catch (const std::exception& e) { std::cerr << "eval_sparse_paths: " << e.what() << '\n'; return 1; }
  return 0;
}
