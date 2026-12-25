// Native production PlaceObj timing objective, balance and topology QA.

#include "workspace.h"
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/placer.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: eval_timing_objective <workspace> <case> <inputs.pt> <outputs.pt>\n";
    return 2;
  }
  try {
    using namespace ecc_placeopt;
    std::ifstream in(argv[3], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    seed_all(input.at("seed").toInt(), input.at("deterministic").toBool());
    torch::set_num_threads(input.at("num_threads").toInt());
    auto ws = tools::load_workspace(argv[1], argv[2]);
    c10::Dict<std::string, torch::Tensor> output;
    Params::Json metadata = Params::Json::object();
    std::set<std::string> tags;
    for (const auto& entry : input) {
      std::string name = entry.key().toStringRef();
      if (name.size() > 4 && name.substr(name.size()-4) == ".pos") tags.insert(name.substr(0, name.size()-4));
    }
    for (const auto& tag : tags) {
      auto cfg = ws->cfg;
      cfg.timing.timing_objective_lane = parse_timing_objective_lane(std::string(input.at(tag + ".lane").toStringRef()));
      cfg.timing.production_fast_loop = input.at(tag + ".fast").toBool();
      cfg.timing.timing_aggregation_mode = parse_aggregation_mode(std::string(input.at(tag + ".mode").toStringRef()));
      cfg.timing.timing_artifact_write_interval = 0;
      cfg.timing.pin_violation_detail_interval = 0;
      BasicPlace basic(cfg, ws->db);
      auto& data = *basic.data_collections;
      auto pos = input.at(tag + ".pos").toTensor().clone().requires_grad_(true);
      auto dtype = pos.scalar_type();
      data.cast_floating_point_(dtype);
      data.pos = pos;
      std::vector<torch::Tensor> variables{pos};
      auto track = [&](torch::Tensor& field, bool clamp_slew = false) {
        auto value = field.clone();
        if (clamp_slew && cfg.timing.timing_objective_lane == TimingObjectiveLane::TimingOnly) value.fill_(1e9);
        value.requires_grad_(true);
        field = value;
        variables.push_back(value);
      };
      track(data.sizing.flat_lib_pin_cap);
      track(data.sizing.flat_lib_pin_rcap);
      track(data.sizing.flat_lib_pin_fcap);
      track(data.sizing.flat_lib_pin_slew_limit, true);
      track(data.sizing.flat_lib_pin_cap_limit);
      track(data.timing.outcaps);
      // PinPos holds the original tensor handles; rebuild after the QA cast.
      basic.op_collections.pin_pos_op = std::make_shared<ops::PinPos>(
        data.geom.pin_offset_x, data.geom.pin_offset_y, data.conn.pin2node_map,
        data.conn.flat_node2pin_map, data.conn.flat_node2pin_start_map, ws->db.num_physical_nodes);
      PlaceObj model(0., cfg, ws->db, data, basic.op_collections, cfg.gp.stages.at(0));
      model.gamma.detach().copy_(input.at(tag + ".gamma").toTensor());
      model.density_weight = input.at(tag + ".density_weight").toTensor().clone();
      auto& ops = basic.op_collections;
      flows::TimingTopologyContext context{data, ops, ws->db, cfg, false, {}};
      context.refresh_callback = [&](const torch::Tensor& p) { flows::refresh_live_timing_topology(context, p); };
      Params::Json meta{{"initial_balance", model.timing_grad_balance_summary.to_json()}};
      auto put = [&](const std::string& name, const torch::Tensor& value) {
        if (value.defined()) output.insert(tag + "." + name, value.detach().clone());
      };
      auto save_topology = [&](const std::string& name) {
        const auto& state = *data.buffering_timing_topology;
        meta[name] = {{"topology_source", state.topology_source}, {"topology_update_kind", state.topology_update_kind},
          {"topology_generation", state.topology_generation}, {"topology_frozen", state.topology_frozen},
          {"frozen_topology_generation", state.frozen_topology_generation ? Params::Json(*state.frozen_topology_generation) : Params::Json(nullptr)},
          {"dbu", state.dbu}};
        put(name + ".net_flat_topo_sort", state.net_flat_topo_sort);
        put(name + ".net_flat_topo_sort_start", state.net_flat_topo_sort_start);
        put(name + ".pin_fa", state.pin_fa); put(name + ".flat_pin_to", state.flat_pin_to);
        put(name + ".flat_pin_from", state.flat_pin_from); put(name + ".flat_pin_to_start", data.conn.flat_pin_to_start);
        put(name + ".node_x", state.node_x); put(name + ".node_y", state.node_y);
        put(name + ".node_x_dbu", state.node_x_dbu); put(name + ".node_y_dbu", state.node_y_dbu);
      };
      flows::refresh_live_timing_topology(context, pos);
      save_topology("topology");
      torch::Tensor loss;
      for (int repeat = 0; repeat < 2; ++repeat) {
        auto metrics = model.timing_obj(pos); loss = model.timing_loss(metrics);
        const auto prefix = "timing" + std::to_string(repeat);
        put(prefix + ".wns", metrics.wns); put(prefix + ".tns", metrics.tns); put(prefix + ".ws", metrics.worst);
        put(prefix + ".loss", loss);
        auto& timing = *ops.timing_propagation_op;
        put(prefix + ".last_total_slew_violation_tensor", timing.last_total_slew_violation_tensor);
        put(prefix + ".last_total_cap_violation_tensor", timing.last_total_cap_violation_tensor);
        put(prefix + ".last_total_leakage_tensor", timing.last_total_leakage_tensor);
        meta[prefix] = model.last_timing_objective_terms.to_json();
        Params::Json requires_grad = Params::Json::object();
        model.last_timing_objective_component_tensors.for_each([&](const char* name, const torch::Tensor& value) {
          if (!value.defined()) return;
          put(prefix + ".component." + name, value);
          requires_grad[name] = value.requires_grad();
        });
        meta[prefix + ".requires_grad"] = requires_grad;
      }
      auto grads = torch::autograd::grad({loss}, variables, {}, false, false, true);
      for (size_t i = 0; i < grads.size(); ++i) put("timing.gradient." + std::to_string(i), grads[i]);
      model.clear_timing_geometry_cache();
      meta["balance"] = model.initialize_timing_grad_balance(pos, 37, torch::tensor(.25)).to_json();
      if (dtype == torch::kFloat32) {
        model.use_timing_obj = true;
        for (int repeat = 0; repeat < 2; ++repeat) {
          auto [obj, grad] = model.obj_and_grad_fn(pos);
          const auto prefix = "objective" + std::to_string(repeat);
          put(prefix + ".value", obj); put(prefix + ".gradient", grad);
          meta[prefix] = model.last_timing_objective_terms.to_json();
          const auto before = ops.steiner_topo_op->forward_count;
          // A forward after backward must build a new graph.
          model.timing_geometry_for_pos(pos);
          meta[prefix + ".cache_cleared"] = ops.steiner_topo_op->forward_count == before + 1;
          model.clear_timing_geometry_cache();
        }
      }
      model.advance_timing_coeff_growth(1.25); model.advance_timing_coeff_growth(1.25);
      meta["coefficients"] = {model.timing_wns_coeff, model.timing_tns_coeff};
      model.clear_timing_geometry_cache();
      std::vector<int64_t> counts;
      for (const auto& value : {pos, pos, pos.clone()}) {
        model.timing_geometry_for_pos(value); counts.push_back(ops.steiner_topo_op->forward_count);
      }
      { torch::NoGradGuard no_grad; pos.add_(.001); }
      model.timing_geometry_for_pos(pos); counts.push_back(ops.steiner_topo_op->forward_count);
      flows::refresh_live_timing_topology(context, pos);
      model.timing_geometry_for_pos(pos); counts.push_back(ops.steiner_topo_op->forward_count);
      meta["geometry_forward_counts"] = counts;
      flows::freeze_live_timing_topology(context, pos); save_topology("frozen");
      flows::refresh_live_timing_topology(context, pos); save_topology("frozen_refresh");
      meta["counters"] = {model.invoke_timing_count, ops.timing_propagation_op->evaluation_generation,
                           ops.steiner_topo_op->forward_count, ops.steiner_topo_op->rebuild_count};
      meta["reset"] = model.reset_timing_grad_balance("qa").to_json();
      TimingGradBalanceSummary inherited;
      inherited.initialized = true;
      inherited.weight_applied = .125;
      inherited.status = "inherited";
      meta["inherited"] = model.apply_timing_grad_balance_state(inherited).to_json();
      metadata[tag] = std::move(meta);
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
    std::ofstream(std::string(argv[4]) + ".json") << metadata.dump(2) << '\n';
  } catch (const std::exception& e) { std::cerr << "eval_timing_objective: " << e.what() << '\n'; return 1; }
  return 0;
}
