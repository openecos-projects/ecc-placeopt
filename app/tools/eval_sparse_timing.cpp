// Compare real native database import, level schedules, timing and RC adjoints.

#include "workspace.h"

#include <ecc_placeopt/ops/timing_propagation/timing_native.h>
#include <ecc_placeopt/ops/timing_propagation/sparse_timing.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: eval_sparse_timing <workspace> <case> <inputs.pt> <outputs.pt>\n";
    return 2;
  }
  try {
    using namespace ecc_placeopt::ops;
    std::ifstream stream(argv[3], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    torch::set_num_threads(input.at("num_threads").toInt());
    at::globalContext().setDeterministicAlgorithms(input.at("deterministic").toBool(), false);
    auto ws = ecc_placeopt::tools::load_workspace(argv[1], argv[2]);
    const auto& data = *ws->data;
    TORCH_CHECK(data.sparse_timing_view, "native database did not import a sparse timing view");
    c10::Dict<std::string, torch::Tensor> output;
    auto put = [&](const std::string& name, const torch::Tensor& value) { if (value.defined()) output.insert(name, value.detach()); };
    data.sparse_timing_view->for_each_named_tensor(
        [&](const char* name, const torch::Tensor& value) { put(std::string("view.") + name, value); });
    std::set<std::string> tags;
    for (const auto& item : input) {
      std::string name = item.key().toStringRef();
      if (name.size() > 11 && name.substr(name.size()-11) == ".delay_rise") tags.insert(name.substr(0, name.size()-11));
    }
    for (const auto& tag : tags) {
      auto dtype = input.at(tag + ".delay_rise").toTensor().scalar_type();
      TimingPropagation timing;
      timing.production_fast_loop = true;
      auto to_info = [&](const ecc_placeopt::LutTensors& tables) {
        return LutsInfo(tables.flat_luts_values.to(dtype), tables.flat_luts_trans_table.to(dtype),
                        tables.flat_luts_cap_table.to(dtype), tables.flat_luts_dim);
      };
      ArcsInfo arcs{to_info(data.arcs_luts.f_delay), to_info(data.arcs_luts.r_delay),
                    to_info(data.arcs_luts.f_trans), to_info(data.arcs_luts.r_trans),
                    to_info(data.arcs_luts.f_check), to_info(data.arcs_luts.r_check)};
      auto tables = cell_lut_tables(arcs);
      TORCH_CHECK(tables, "eval_sparse_timing needs raw native cell tables");
      const auto scope = input.at(tag + ".scope").toStringRef();
      auto check_mask = torch::ones({data.sparse_timing_view->check_index.size(0)}, torch::kBool);
      if (scope == "setup_only") {
        const auto& checks = data.sparse_timing_view->check_index;
        auto dynamic = checks.select(1, 2) >= 0;
        check_mask.index_put_({dynamic}, data.timing.endpoints_timing_check_arcs.index({checks.index({dynamic, 2}), 6}) != 3);
      }
      SparseTimingSchedule model(data.sparse_timing_view, data.timing.flat_inst_arcs_by_level, torch::kCPU, dtype,
                                  check_mask, input.at(tag + ".mode").toStringRef(), input.at(tag + ".tau").toDouble());
#define PUT_MODEL(field) put(tag + ".model." #field, model.field)
      PUT_MODEL(state_pin); PUT_MODEL(state_slew_group); PUT_MODEL(valid); PUT_MODEL(seed); PUT_MODEL(reference);
      PUT_MODEL(check_index); PUT_MODEL(check_values); PUT_MODEL(legal); PUT_MODEL(check_state);
      PUT_MODEL(check_transition); PUT_MODEL(endpoint_pins); PUT_MODEL(check_to_endpoint);
#undef PUT_MODEL
      for (size_t i = 0; i < model.levels.size(); ++i) {
        const auto& level = model.levels[i];
        const std::string prefix = tag + ".level." + std::to_string(i);
#define PUT_LEVEL(field) put(prefix + "." #field, level.field)
        PUT_LEVEL(states); PUT_LEVEL(pins); PUT_LEVEL(slew_groups); PUT_LEVEL(cell); PUT_LEVEL(base_cells);
        PUT_LEVEL(net); PUT_LEVEL(net_transition_mask); PUT_LEVEL(arrival_destinations); PUT_LEVEL(arrival_states);
        PUT_LEVEL(slew_index); PUT_LEVEL(slew_destinations); PUT_LEVEL(adjustment);
#undef PUT_LEVEL
        put(prefix + ".arrival_cell_count", torch::tensor(level.arrival_cell_count, torch::kLong));
      }
      std::vector<torch::Tensor> variables;
      for (const std::string field : {"delay_rise", "delay_fall", "impulse_rise", "impulse_fall", "cap_rise", "cap_fall"}) {
        variables.push_back(input.at(tag + "." + field).toTensor().clone().requires_grad_(true));
      }
      SparseCellUpdates cell_updates = [&](const SparseTimingLevel& level, const TimingLanes& lanes, const TimingPair& caps) {
        return cell_aat_native(level.cell, {lanes[0], lanes[1], lanes[2], lanes[3], caps[0], caps[1]}, *tables,
                               SMOOTH_MAX_ENABLED && !force_hard_pairwise_max_enabled(), SMOOTH_MAX_ALPHA);
      };
      std::vector<SparseTimingTrace> trace;
      auto lanes = model.propagate({}, {variables[4], variables[5]}, {variables[0], variables[1]}, {variables[2], variables[3]},
                                    model.aggregation_mode == "smooth", model.aggregation_tau_ps, cell_updates, {}, &trace);
      auto dynamic = torch::nonzero(model.legal & (model.check_index.select(1, 2) >= 0)).flatten();
      auto checks = torch::zeros({model.check_values.size(0)}, model.check_values.options());
      if (dynamic.numel()) {
        auto indices = model.check_index.index({dynamic});
        auto slew = torch::stack({lanes[2], lanes[3]}, 1).index({indices.select(1, 0), indices.select(1, 3)});
        auto clock = model.check_values.index({dynamic, 2});
        auto rows = data.timing.endpoints_timing_check_arcs.index({indices.select(1, 2)});
        auto r = timing.lut_entry_vectorized(rows.select(1, 2), clock, slew, rows.select(1, 3), arcs.r_check_luts);
        auto f = timing.lut_entry_vectorized(rows.select(1, 2), clock, slew, rows.select(1, 3), arcs.f_check_luts);
        checks.index_put_({dynamic}, torch::where(indices.select(1, 3) == 0, r, f));
      }
      auto result = model.reduce_endpoints(lanes, checks);
      put(tag + ".check_lut", checks);
      for (int lane = 0; lane < 4; ++lane) put(tag + ".lane." + std::to_string(lane), lanes[lane]);
#define PUT_RESULT(field) put(tag + ".result." #field, result.field)
      PUT_RESULT(required); PUT_RESULT(check_slack); PUT_RESULT(endpoint_pins); PUT_RESULT(endpoint_slack); PUT_RESULT(wns); PUT_RESULT(tns);
#undef PUT_RESULT
      auto state_required = propagate_required(model, result, trace);
      put(tag + ".state_required", state_required);
      for (bool full : {false, true}) {
        auto projection = physical_projection(model, result, full ? state_required : torch::Tensor());
        const std::string prefix = tag + (full ? ".full" : ".fast");
        put(prefix + ".arrival", torch::stack({projection.arrivals[0], projection.arrivals[1]}));
        put(prefix + ".required", torch::stack({projection.required[0], projection.required[1]}));
        put(prefix + ".slack", projection.slack);
      }
      auto slews = physical_slew(model, lanes, model.num_pins);
      put(tag + ".physical_slew", torch::stack({slews[0], slews[1]}));
      auto cell_delays = physical_cell_delays(model, trace, data.timing.flat_inst_arcs_by_level.size(0));
      put(tag + ".physical_cell_delays", torch::stack({cell_delays.begin(), cell_delays.end()}));
      for (const auto& entry : trace) {
        auto prefix = tag + ".trace." + std::to_string(entry.level_index);
        put(prefix + ".cell", entry.cell_delays);
        put(prefix + ".net", entry.net_delays);
      }
      auto loss = result.wns + result.tns + result.endpoint_slack.sum() * 0.01 + (slews[0].sum() + slews[1].sum()) * 0.001;
      auto gradients = torch::autograd::grad({loss}, variables, {}, false, false, true);
      for (size_t i = 0; i < gradients.size(); ++i) put(tag + ".gradient." + std::to_string(i), gradients[i]);
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
  } catch (const std::exception& e) { std::cerr << "eval_sparse_timing: " << e.what() << '\n'; return 1; }
  return 0;
}
