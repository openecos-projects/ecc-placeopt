// Production gradient-carrier transaction and caller-state restoration.

#include "workspace.h"
#include <ecc_placeopt/flows/timing_net_weighting.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/placer.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 5) { std::cerr << "usage: eval_gradient_projection <workspace> <case> <inputs.pt> <outputs.pt>\n"; return 2; }
  try {
    using namespace ecc_placeopt;
    std::ifstream stream(argv[3], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    seed_all(input.at("seed").toInt(), input.at("deterministic").toBool());
    torch::set_num_threads(input.at("num_threads").toInt());
    auto ws = tools::load_workspace(argv[1], argv[2]);
    c10::Dict<std::string, torch::Tensor> output;
    Params::Json metadata = Params::Json::object();
    const auto initial_weights = ws->db.net_weights;
    std::set<std::string> tags;
    for (const auto& entry : input) {
      std::string key = entry.key().toStringRef();
      if (key.size() > 4 && key.substr(key.size()-4) == ".pos") tags.insert(key.substr(0, key.size()-4));
    }
    for (const auto& tag : tags) {
      ws->db.net_weights = initial_weights;
      auto cfg = ws->cfg;
      const bool fast = input.at(tag + ".fast").toBool();
      const bool fail = input.at(tag + ".fail_after_install").toBool();
      cfg.timing.timing_objective_lane = parse_timing_objective_lane(std::string(input.at(tag + ".lane").toStringRef()));
      cfg.timing.production_fast_loop = fast;
      cfg.timing.timing_aggregation_mode = parse_aggregation_mode(std::string(input.at(tag + ".mode").toStringRef()));
      cfg.timing.timing_artifact_write_interval = 0;
      cfg.timing.pin_violation_detail_interval = 0;
      BasicPlace basic(cfg, ws->db);
      auto& d = *basic.data_collections;
      auto pos = input.at(tag + ".pos").toTensor().clone().requires_grad_(true);
      const auto dtype = pos.scalar_type();
      d.cast_floating_point_(dtype);
      d.pos = pos;
      if (cfg.timing.timing_objective_lane == TimingObjectiveLane::TimingOnly) d.sizing.flat_lib_pin_slew_limit.fill_(1e9);
      auto& ops = basic.op_collections;
      ops.pin_pos_op = std::make_shared<ops::PinPos>(d.geom.pin_offset_x, d.geom.pin_offset_y, d.conn.pin2node_map,
        d.conn.flat_node2pin_map, d.conn.flat_node2pin_start_map, ws->db.num_physical_nodes);
      PlaceObj model(0., cfg, ws->db, d, ops, cfg.gp.stages.at(0));
      model.use_timing_obj = fast;
      if (fast) pos.mutable_grad() = torch::arange(pos.numel(), pos.options().requires_grad(false)) * .001;
      if (fast) {
        torch::NoGradGuard guard;
        flows::TimingTopologyContext topology{d, ops, ws->db, cfg, false, {}};
        flows::refresh_live_timing_topology(topology, pos);
      }
      Params::Json payload, metrics, projected = nullptr;
      flows::TimingGradientProjectionContext context{cfg, ws->db, model, pos, d, ops, 7,
        {{"enabled", true}, {"overflow", .1}}, "gradient_net_weight",
        [&](const ops::TimingMetrics& value) { metrics = {value.wns.item<double>(), value.tns.item<double>(), value.worst.item<double>(), value.total}; },
        [&](const Params::Json& value) { payload = value; if (fail) throw std::runtime_error("qa artifact write failure"); }, fast};
      bool failed = false;
      try { projected = flows::project_timing_gradient_to_net_weights(context).projected; }
      catch (const std::runtime_error& error) { if (std::string(error.what()) != "qa artifact write failure") throw; failed = true; }
      TORCH_CHECK(failed == fail, "unexpected gradient projection failure boundary");
      for (const auto name : {"steiner_update_ms", "timing_forward_ms", "timing_backward_ms"}) payload.erase(name);
      metadata[tag] = {{"payload", payload}, {"metrics", metrics}, {"projected", projected}, {"failed", failed},
        {"use_timing_obj", model.use_timing_obj}, {"has_grad", pos.grad().defined()}};
      auto put = [&](const std::string& name, const torch::Tensor& value) { if (value.defined()) output.insert(tag + "." + name, value.detach().clone()); };
      put("grad", pos.grad()); put("net_weights", d.conn.net_weights);
      put("db_weights", torch::tensor(ws->db.net_weights, torch::kFloat32));
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
    std::ofstream(std::string(argv[4]) + ".json") << metadata.dump(2) << '\n';
  } catch (const std::exception& e) { std::cerr << "eval_gradient_projection: " << e.what() << '\n'; return 1; }
  return 0;
}
