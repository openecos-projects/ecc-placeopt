// Production rebuild/report callbacks, repeated reset/install and failure exit.

#include "workspace.h"
#include <ecc_placeopt/flows/timing_net_weighting.h>
#include <ecc_placeopt/flows/timing_net_weighting.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/timing_net_weighting/net_weighting.h>
#include <ecc_placeopt/placer.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

namespace {
using Json = ecc_placeopt::Params::Json;
Json without_times(Json value) {
  if (value.is_object()) {
    for (const auto key : {"update_ms", "extraction_runtime_ms", "aggregation_runtime_ms", "snapshot_transfer_ms",
      "timing_obj_ms", "pair_weight_update_ms", "pin2pin_attraction_ms", "total_ms"}) value.erase(key);
    for (auto& item : value.items()) item.value() = without_times(item.value());
  } else if (value.is_array()) for (auto& item : value) item = without_times(item);
  return value;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) { std::cerr << "usage: eval_pin2pin_transaction <workspace> <case> <inputs.pt> <outputs.pt>\n"; return 2; }
  try {
    using namespace ecc_placeopt;
    std::ifstream stream(argv[3], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    seed_all(input.at("seed").toInt(), input.at("deterministic").toBool());
    torch::set_num_threads(input.at("num_threads").toInt());
    auto ws = tools::load_workspace(argv[1], argv[2]);
    c10::Dict<std::string, torch::Tensor> output;
    Json metadata = Json::object();
    std::set<std::string> tags;
    for (const auto& entry : input) {
      std::string key = entry.key().toStringRef();
      if (key.size() > 4 && key.substr(key.size()-4) == ".pos") tags.insert(key.substr(0, key.size()-4));
    }
    for (const auto& tag : tags) {
      auto cfg = ws->cfg;
      cfg.timing.timing_objective_lane = parse_timing_objective_lane(std::string(input.at(tag + ".lane").toStringRef()));
      cfg.timing.production_fast_loop = input.at(tag + ".fast").toBool();
      cfg.timing.timing_aggregation_mode = AggregationMode::Hard;
      cfg.timing.timing_artifact_write_interval = 0;
      cfg.timing.pin_violation_detail_interval = 0;
      ws->db.pin2pin_weights = std::make_shared<ops::PinPairWeights>();
      auto& state = *ws->db.pin2pin_weights;
      state.pair_keys = torch::tensor({{0, 1}}, torch::kLong); state.pair_weights = torch::tensor({10.}, torch::kFloat64); state.length = 1;
      BasicPlace basic(cfg, ws->db);
      auto& d = *basic.data_collections;
      auto pos = input.at(tag + ".pos").toTensor().clone().requires_grad_(true);
      const auto dtype = pos.scalar_type();
      d.cast_floating_point_(dtype);
      d.pos = pos;
      auto& ops = basic.op_collections;
      ops.pin_pos_op = std::make_shared<ops::PinPos>(d.geom.pin_offset_x, d.geom.pin_offset_y, d.conn.pin2node_map,
        d.conn.flat_node2pin_map, d.conn.flat_node2pin_start_map, ws->db.num_physical_nodes);
      PlaceObj model(0., cfg, ws->db, d, ops, cfg.gp.stages.at(0));
      auto gate_summary = flows::reset_legacy_net_weight_gate_summary(cfg);
      bool open = false;
      int64_t count = 0;
      flows::TimingTopologyContext topology{d, ops, ws->db, cfg, false, {}};
      for (int64_t iteration = 1; iteration <= 8; ++iteration) {
        const bool fail = iteration == 8;
        auto gate = flows::legacy_net_weight_gate_status(cfg, iteration, torch::tensor(.1, torch::kFloat64), gate_summary, open);
        Json written, recorded;
        flows::TimingNetWeightingContext context{cfg, ws->db, model, pos, d, ops, iteration, gate, "qa_rebuild", iteration == 5, iteration == 2,
          [&](const torch::Tensor& p) { flows::prepare_legacy_net_weight_timing_topology(topology, p); },
          [&](const ops::TimingMetrics& value) { recorded = {value.wns.item<double>(), value.tns.item<double>(), value.worst.item<double>(), value.total}; },
          [&](int64_t next, const std::string& reason) { flows::clear_pin2pin_pair_accumulation(ws->db, gate_summary, next, reason); },
          [&](int64_t next) { return flows::maybe_reset_pin2pin_pair_accumulation(ws->db, gate_summary, next); },
          [&](const flows::NetWeightUpdate& update) {
            ++count;
            flows::LegacyWeightReportContext report{count, gate_summary, [&](const PlaceOptConfig&, const Json& value) {
              written = value; if (fail) throw std::runtime_error("qa artifact write failure");
            }};
            return flows::record_legacy_net_weight_update(report, cfg, ws->db, update);
          }, [&](const Json& value) { written = value; },
          [&] { return flows::net_weighting_nendpoints(cfg, ws->db.num_nets()); }, [&] { return count + 1; }};
        Json payload = nullptr;
        bool failed = false;
        try { payload = flows::rebuild_pin2pin_pair_weights(context).payload; }
        catch (const std::runtime_error& error) { if (std::string(error.what()) != "qa artifact write failure") throw; failed = true; }
        TORCH_CHECK(failed == fail);
        ops.timing_propagation_op->request_critical_path_snapshot(); ops.timing_propagation_op->clear_critical_path_snapshot_request();
        auto prefix = tag + "." + std::to_string(iteration);
        metadata[prefix] = without_times({{"payload", payload}, {"written", written}, {"metrics", recorded}, {"failed", failed},
          {"gate_summary", gate_summary.to_json()}, {"native_summary", state.last_native_summary}, {"length", state.length}});
        auto put = [&](const std::string& name, const torch::Tensor& value) { output.insert(prefix + "." + name, value.detach().clone()); };
        put("keys", state.pair_keys); put("weights", state.pair_weights);
        put("buffer_head_pairs", d.conn.pairs.slice(0, 0, 16)); put("buffer_head_weights", d.conn.weights.slice(0, 0, 8));
        auto loss = ops.pin2pin_net_weight_op(pos); put("attraction", loss);
        put("gradient", torch::autograd::grad({loss * 1.25}, {pos})[0]);
      }
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[4], std::ios::binary).write(saved.data(), saved.size());
    std::ofstream(std::string(argv[4]) + ".json") << metadata.dump(2) << '\n';
  } catch (const std::exception& e) { std::cerr << "eval_pin2pin_transaction: " << e.what() << '\n'; return 1; }
  return 0;
}
