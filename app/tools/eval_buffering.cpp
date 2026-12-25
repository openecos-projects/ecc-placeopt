// eval_buffering <workspace> <case> <diff_opt config> <out.pt>
//
// Builds the diff_opt timing model on a diff_opt baseline workspace the way
// flows/diff_opt.run_diff_opt does (a zero-iteration placement GP with the
// size-only frozen topology, then a refresh-and-freeze of the live timing
// topology) and writes the candidate set of the buffering lane for
// tools/baseline/compare_buffering.py:
//   candidate.{net_id,parent_node_id,child_node_id,split_index,tree_depth,
//              x_dbu,y_dbu,synthetic_node_id,downstream_start,downstream_pins}
//   net.{net_id,driver_pin_id}
//   packed.<field>   the candidate-expanded RC forest
//   drive.{cell_id,input_cap,delay,output_slew}, device_lut.<field>

#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/buffer_insertion/buffer_state.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_set.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/placer.h>

#include "workspace.h"

#include <torch/serialize.h>

#include <fstream>
#include <iostream>

using namespace ecc_placeopt;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: eval_buffering <workspace> <case> <diff_opt config> <out.pt>\n";
    return 2;
  }
  try {
    auto ws = tools::load_workspace(argv[1], argv[2], /*with_gp_entry=*/false, argv[3]);
    auto& cfg = ws->cfg;
    cfg.io.result_dir = (fs::temp_directory_path() / "ecc-placeopt-eval-buffering").string();
    seed_all(cfg.device.random_seed, cfg.device.deterministic_flag);
    torch::set_num_threads(cfg.device.num_threads);
    // run_diff_opt: the model is built on the ordinary placement path.
    cfg.gp.flow_kind = flows::FlowKind::PLACEMENT;
    cfg.gp.global_place_flag = true;
    cfg.gp.legalize_flag = false;
    cfg.gp.detailed_place_flag = false;
    NonLinearPlace placer(cfg, ws->db);
    placer(cfg, ws->db);
    auto& data = *placer.data_collections;
    auto& topo = *placer.op_collections.steiner_topo_op;
    if (!topo.topology_frozen()) {
      placer.refresh_live_timing_topology(cfg, ws->db, placer.pos);
      topo.freeze_topology();
    }
    // prepare_candidate_owner -> refresh_topology_if_needed(force=True): the
    // frozen forward recomputes Steiner coordinates from their pin relations.
    placer.refresh_live_timing_topology(cfg, ws->db, placer.pos);
    const auto& live = *data.buffering_timing_topology;
    const auto& timing = *ws->db.timing;
    auto caps = placer.model->pin_caps_op(data.sizing.inst_libcell_offset, data);
    std::vector<int32_t> net2driver(timing.net2driver_pin_map.data.begin(), timing.net2driver_pin_map.data.end());
    std::vector<int32_t> clock_pins(timing.clock_pins.data.begin(), timing.clock_pins.data.end());
    ops::CandidateSetInputs in;
    in.flat_net2pin = &ws->db.flat_net2pin_map;
    in.flat_net2pin_start = &ws->db.flat_net2pin_start_map;
    in.net2driver = &net2driver;
    in.pin2node = &ws->db.pin2node_map;
    in.pin2net = &ws->db.pin2net_map;
    in.net_names = &ws->db.net_names;
    in.pin_names = &ws->raw.pin_names;
    in.clock_net_names = &ws->db.clock_net_names;
    in.clock_pins = &clock_pins;
    in.num_movable_nodes = ws->db.num_movable_nodes();
    in.num_terminals = ws->db.num_terminals;
    in.net_flat_topo_sort = live.net_flat_topo_sort;
    in.net_flat_topo_sort_start = live.net_flat_topo_sort_start;
    in.pin_fa = live.pin_fa;
    in.node_x = live.node_x;
    in.node_y = live.node_y;
    in.node_x_dbu = live.node_x_dbu;
    in.node_y_dbu = live.node_y_dbu;
    in.pin_capacitance = caps[1].detach();
    in.dbu = data.buffering_timing_topology_dbu;
    in.scale_factor = data.buffering_timing_topology_scale_factor;
    in.r_unit = data.buffering_timing_topology_r_unit;
    in.c_unit = data.buffering_timing_topology_c_unit;
    in.max_candidates_per_segment = cfg.discrete.buffering_max_repeaters_per_segment;
    const auto set = ops::build_candidate_set(in);

    c10::Dict<std::string, torch::Tensor> out;
    std::vector<int64_t> net_id, parent, child, split, depth, x, y, synthetic, downstream_start{0}, downstream;
    for (const auto& c : set.candidates) {
      net_id.push_back(c.net_id); parent.push_back(c.parent_node_id); child.push_back(c.child_node_id);
      split.push_back(c.split_index); depth.push_back(c.tree_depth); x.push_back(c.x_dbu); y.push_back(c.y_dbu);
      synthetic.push_back(c.synthetic_node_id);
      downstream.insert(downstream.end(), c.downstream_pin_ids.begin(), c.downstream_pin_ids.end());
      downstream_start.push_back(static_cast<int64_t>(downstream.size()));
    }
    auto put = [&](const std::string& name, const std::vector<int64_t>& v) { out.insert(name, torch::tensor(v, torch::kLong)); };
    put("candidate.net_id", net_id); put("candidate.parent_node_id", parent); put("candidate.child_node_id", child);
    put("candidate.split_index", split); put("candidate.tree_depth", depth); put("candidate.x_dbu", x); put("candidate.y_dbu", y);
    put("candidate.synthetic_node_id", synthetic); put("candidate.downstream_start", downstream_start);
    put("candidate.downstream_pins", downstream);
    out.insert("candidate.net_index", set.candidate_net_index);
    std::vector<int64_t> nets, drivers;
    for (const auto& n : set.nets) { nets.push_back(n.net_id); drivers.push_back(n.driver_pin_id); }
    put("net.net_id", nets); put("net.driver_pin_id", drivers);
    const auto& p = set.packed;
    for (const auto& [name, t] : std::initializer_list<std::pair<const char*, const torch::Tensor*>>{
             {"net_ids", &p.net_ids}, {"net_topo_start", &p.net_topo_start}, {"net_edge_start", &p.net_edge_start},
             {"net_sink_start", &p.net_sink_start}, {"flat_topo_node_id", &p.flat_topo_node_id}, {"edge_start", &p.edge_start},
             {"net_flat_topo_sort", &p.net_flat_topo_sort}, {"pin_fa", &p.pin_fa}, {"flat_pin_to", &p.flat_pin_to},
             {"edge_resistance", &p.edge_resistance}, {"edge_capacitance", &p.edge_capacitance},
             {"node_capacitance", &p.node_capacitance}, {"driver_arrival", &p.driver_arrival}, {"driver_slew", &p.driver_slew},
             {"sink_node_id", &p.sink_node_id}, {"sink_net_index", &p.sink_net_index}, {"sink_pin_id", &p.sink_pin_id},
             {"candidate_node_id", &p.candidate_node_id}, {"candidate_net_id", &p.candidate_net_id},
             {"net_candidate_start", &p.net_candidate_start}, {"flat_candidate_by_net", &p.flat_candidate_by_net}}) {
      out.insert(std::string("packed.") + name, *t);
    }
    const auto library = ops::build_drive_library(*ws->raw_timing,
        cfg.discrete.buffering_candidate_drive_strength_table);
    std::vector<int64_t> cell_ids;
    std::vector<double> input_cap, delay, output_slew;
    for (const auto& d : library.drives) {
      cell_ids.push_back(d.cell_id); input_cap.push_back(d.input_cap); delay.push_back(d.delay); output_slew.push_back(d.output_slew);
    }
    put("drive.cell_id", cell_ids);
    out.insert("drive.input_cap", torch::tensor(input_cap, torch::kDouble));
    out.insert("drive.delay", torch::tensor(delay, torch::kDouble));
    out.insert("drive.output_slew", torch::tensor(output_slew, torch::kDouble));
    const auto& lut = library.device_lut;
    out.insert("device_lut.input_cap_by_size", lut.input_cap_by_size);
    out.insert("device_lut.input_slew_axis", lut.input_slew_axis);
    out.insert("device_lut.output_load_axis", lut.output_load_axis);
    out.insert("device_lut.delay_lut", lut.delay_lut);
    out.insert("device_lut.output_slew_lut", lut.output_slew_lut);
    auto bytes = torch::pickle_save(c10::IValue(out));
    std::ofstream(argv[4], std::ios::binary).write(bytes.data(), bytes.size());
  } catch (const std::exception& e) {
    std::cerr << "eval_buffering: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
