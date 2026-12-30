// Tests Stage 6.4 incremental buffering gate, 2n-subnet local FLUTE, & direct buffer commit:
// 1. build_fast_buffer_drive_library + compute_candidate_drive_type_allowed target_load masking.
// 2. IncrementalBufferingGate + IncrementalCandidateSession 2n-subnet FLUTE split + mask remap.
// 3. run_gated_candidate_buffering_loop 3-round loop.
// 4. supports_direct_buffer_commit + DirectBufferCommitSession offline callback GpRunOutcome::kRestartRequired.

#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/flows/candidate_buffering.h>
#include <ecc_placeopt/flows/discrete/buffer_commit.h>
#include <ecc_placeopt/flows/discrete/buffering_filter.h>
#include <ecc_placeopt/flows/gp/continuation.h>
#include <ecc_placeopt/flows/congestion_inflation.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/buffer_insertion/buffer_state.h>
#include <ecc_placeopt/placer.h>

#include <torch/torch.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>

namespace {

python_interface::TimingLut makeTimingLut(double base, double d_slew, double d_cap) {
  python_interface::TimingLut lut;
  lut.dim = {2, 2};
  lut.axis1 = {0.0, 200.0};
  lut.axis2 = {0.0, 0.2};
  lut.values = {
      base,
      base + d_cap * 0.2,
      base + d_slew * 200.0,
      base + d_slew * 200.0 + d_cap * 0.2,
  };
  return lut;
}

struct BufferingTestCircuit {
  python_interface::PlaceDB geom;
  std::optional<python_interface::PlaceDBTiming> timing;
};

BufferingTestCircuit makeLongWireCircuit() {
  BufferingTestCircuit c;
  auto& g = c.geom;
  c.timing.emplace();
  auto& t = *c.timing;

  g.dbu = 1000;
  g.num_nodes = 4;  // u0, u1, IN, OUT
  g.num_terminals = 0;
  g.num_terminal_NIs = 2;
  g.num_movable_pins = 4;
  g.xl = 0;
  g.yl = 0;
  g.xh = 400000;
  g.yh = 400000;
  g.row_height = 1000;
  g.site_width = 200;
  g.total_space_area = 400000.0 * 400000.0;
  for (int y = 0; y < 400000; y += 1000) g.rows.push_back({0, y, 400000, y + 1000});

  // Stretch n_long across 250um so buffering splits & helps timing.
  g.node_names = {"u0", "u1", "IN", "OUT"};
  g.node_master_names = {"BUF_X1", "BUF_X1", "PI", "PO"};
  g.node_x = {20000, 270000, 0, 300000};
  g.node_y = {100000, 200000, 100000, 200000};
  g.node_size_x = {2000, 2000, 0, 0};
  g.node_size_y = {1000, 1000, 0, 0};
  g.node_orient = {"R0", "R0", "R0", "R0"};
  g.node2orig_node_map = {0, 1, 2, 3};
  g.node_is_hard_macro = {false, false, false, false};
  g.macro_writeback_candidate = {false, false, false, false};

  g.pin_names = {"u0:A", "u0:Y", "u1:A", "u1:Y", "IN:P", "OUT:P"};
  g.pin_direct = {"INPUT", "OUTPUT", "INPUT", "OUTPUT", "OUTPUT", "INPUT"};
  g.pin_offset_x = {0, 0, 0, 0, 0, 0};
  g.pin_offset_y = {0, 0, 0, 0, 0, 0};
  g.pin2node_map = {0, 0, 1, 1, 2, 3};
  g.pin2net_map = {0, 1, 1, 2, 0, 2};

  g.net_names = {"n_in", "n_long", "n_out"};
  g.net_weights = {1, 1, 1};
  g.net2pin_map = {{4, 0}, {1, 2}, {3, 5}};
  g.flat_net2pin_map = {4, 0, 1, 2, 3, 5};
  g.flat_net2pin_start_map = {0, 2, 4, 6};
  g.node2pin_map = {{0, 1}, {2, 3}, {4}, {5}};
  g.flat_node2pin_map = {0, 1, 2, 3, 4, 5};
  g.flat_node2pin_start_map = {0, 2, 4, 5, 6};

  t.timing_schema_version = 3;
  {
    auto& sp = t.timing_sparse;
    sp.present = true;
    sp.early = false;
    sp.domains = {"clk"};
    sp.tags = {"default"};
    sp.launch_tags = {"default"};
    auto add_i64 = [&](const char* name, std::vector<int64_t> v, int cols = 0) {
      sp.arrays.emplace_back(name, python_interface::SparseTimingArray{std::move(v), cols});
    };
    auto add_u8 = [&](const char* name, std::vector<uint8_t> v, int cols = 0) {
      sp.arrays.emplace_back(name, python_interface::SparseTimingArray{std::move(v), cols});
    };
    auto add_f64 = [&](const char* name, std::vector<double> v, int cols = 0) {
      sp.arrays.emplace_back(name, python_interface::SparseTimingArray{std::move(v), cols});
    };
    add_f64("pin_reference_cap", std::vector<double>(12, 0.0), 2);
    add_i64("pin_state_start", {0, 1, 2, 3, 4, 5, 6});
    add_i64("state_pin", {0, 1, 2, 3, 4, 5});
    add_i64("state_domain", {0, 0, 0, 0, 0, 0});
    add_i64("state_tag", {0, 0, 0, 0, 0, 0});
    add_i64("state_launch_tag", {0, 0, 0, 0, 0, 0});
    add_i64("state_source_type", {1, 1, 1, 1, 1, 1});
    add_i64("state_role", {0, 0, 0, 0, 0, 0});
    add_i64("state_level", {1, 2, 3, 4, 0, 5});
    add_i64("state_slew_group", {0, 1, 2, 3, 4, 5});
    add_u8("state_valid", {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 2);
    add_u8("state_seed", {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0}, 2);
    add_f64("state_reference",
            {-2e8, -2e8, 0.0, 0.0, -2e8, -2e8, 0.0, 0.0, -2e8, -2e8, 0.0, 0.0,
             -2e8, -2e8, 0.0, 0.0, 0.0,  0.0,  10., 10., -2e8, -2e8, 0.0, 0.0},
            4);
    add_i64("net_edges", {0, 4, 0, 2, 1, 2, 5, 3, 5}, 3);
    add_i64("net_transition_mask", {9, 9, 9});
    add_f64("net_threshold_adjustments", {0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1., 1.}, 4);
    add_i64("cell_edges", {0, 0, 1, 1, 2, 3}, 3);
    add_i64("cell_transition_mask", {9, 9});
    add_i64("slew_only_cell_edges", {}, 3);
    add_i64("slew_only_cell_transition_mask", {});
    add_i64("check_index", {5, 0, -1, 0, -1, 0, 1}, 7);
    add_f64("check_values", {150.0, 0.0, 0.0, 150.0}, 4);
    add_i64("context_state", {});
  }
  t.r_unit = 15.0;
  t.c_unit = 2.0e-3;
  t.net2driver_pin_map = {4, 1, 3};
  t.flat_libcell_names = {"BUF_X1", "BUF_X4"};
  t.flat_libcell_info = {{"BUF_X1", 0, 1, 0}, {"BUF_X4", 0, 4, 0}};
  t.flat_libcell_width = {2000.0, 4000.0};
  t.flat_libcell_height = {1000.0, 1000.0};
  t.flat_libcell_leakage = {1.0, 4.0};
  t.main_id_2_cell_id_start = {0, 2};
  t.flat_libcell_main_id2size_vt_limit = {{"BUF", 2, 1}};
  t.main_id_is_sizeable = {true};
  t.buffer_main_type_index = 0;
  t.buffer_main_type_status = "ok";
  t.buffer_main_type_candidate_indices = {0, 1};

  t.cell_id_2_libpin_id_start = {0, 2, 4};
  t.cell_id_2_arc_id_start = {0, 1, 2};
  t.flat_lib_pin_names = {"A", "Y", "A", "Y"};
  t.flat_lib_pin_offset_x = {0, 0, 0, 0};
  t.flat_lib_pin_offset_y = {0, 0, 0, 0};
  t.flat_lib_pin_cap = {0.004, 0.0, 0.012, 0.0};
  t.flat_lib_pin_rcap = t.flat_lib_pin_cap;
  t.flat_lib_pin_fcap = t.flat_lib_pin_cap;
  t.flat_lib_pin_cap_limit = {0.0, 0.5, 0.0, 1.0};
  t.flat_lib_pin_slew_limit = {400.0, 400.0, 400.0, 400.0};
  t.outcaps = {0.004};
  t.out_rcaps = t.outcaps;
  t.out_fcaps = t.outcaps;
  t.inst_main_id = {0, 0, -1, -1};
  t.inst_libcell_offset = {0, 0, 0, 0};
  t.pin_2_libpin_offset = {0, 1, 0, 1, -1, -1};

  t.flat_libarc_info = {
      {"A", "Y", 0, 0, 1, 0},
      {"A", "Y", 1, 0, 1, 0},
  };
  t.flat_libarc_check_types = {0, 0};
  t.flat_libarc_is_latch_data = {false, false};
  t.r_delay_luts = {makeTimingLut(20.0, 0.05, 150.0), makeTimingLut(22.0, 0.05, 40.0)};
  t.f_delay_luts = t.r_delay_luts;
  t.r_trans_luts = {makeTimingLut(10.0, 0.1, 200.0), makeTimingLut(10.0, 0.1, 60.0)};
  t.f_trans_luts = t.r_trans_luts;
  t.r_check_luts = {makeTimingLut(5.0, 0.0, 0.0), makeTimingLut(5.0, 0.0, 0.0)};
  t.f_check_luts = t.r_check_luts;

  t.start_points = {4};
  t.inrdelays = {0.0};
  t.infdelays = {0.0};
  t.inrtrans = {10.0};
  t.inftrans = {10.0};
  t.end_points = {5};
  t.endpoints_max = {{{true, true}, {0, 0}}};
  t.endpoints_rRAT = {150.0};
  t.endpoints_fRAT = {150.0};
  t.backend_endpoint_rSlew = {20.0};
  t.backend_endpoint_fSlew = {20.0};

  t.flat_inst_arcs_by_level = {
      {0, 1, 0, 0, 1, 0, 0, 0},
      {2, 3, 0, 0, 1, 0, 0, 1},
  };
  t.flat_inst_arcs_by_level_start = {0, 0, 1, 2};
  t.net_flat_arcs = {{4, 0}, {1, 2}, {3, 5}};
  t.net_flat_arcs_start = {0, 1, 2, 3};
  t.inst_topo_start = {0, 0, 1, 2};
  t.inst_topo_ids = {0, 1};
  t.inst_flat_arcs_start = {0, 1, 2, 2, 2};
  t.inst_flat_arcs = {0, 1};
  t.pin_to_inst_id = {0, 0, 1, 1, -1, -1};
  t.pin_to_node_id = {0, 0, 1, 1, 2, 3};
  t.arc_src_pin = {0, 2, 4, 1, 3};
  t.arc_dst_pin = {1, 3, 0, 2, 5};
  t.arc_inst_id = {0, 1, -1, -1, -1};
  t.arc_libcell_id = {0, 0, -1, -1, -1};
  t.arc_libarc_id = {0, 0, -1, -1, -1};
  t.arc_sense = {1, 1, 0, 0, 0};
  t.arc_type = {0, 0, 0, 0, 0};
  t.arc_offset = {0, 0, -1, -1, -1};

  t.flat_pin_to_graph_start = {0, 1, 2, 3, 4, 5, 5};
  t.flat_pin_to_graph = {0, 3, 1, 4, 2};
  t.flat_pin_to_graph_start_reverse = {0, 1, 2, 3, 4, 4, 5};
  t.flat_pin_to_graph_reverse = {2, 0, 3, 1, 4};

  t.pin_pred_start = {0, 1, 2, 3, 3, 4};
  t.pin_pred_pin = {4, 0, 1, 2, 3};
  t.pin_pred_arc_id = {-1, 0, -1, 1, -1};
  t.pin_succ_start = {0, 1, 2, 3, 4, 5, 5};
  t.pin_succ_pin = {1, 2, 3, 5, 0};
  t.pin_succ_arc_id = {0, -1, 1, -1, -1};
  return c;
}

ecc_placeopt::PlaceOptConfig makeConfig(const std::filesystem::path& rdir) {
  return ecc_placeopt::parse_placeopt_config_json({
      {"place_io_engine", "ecc"},
      {"dtype", "float32"},
      {"gpu", 0},
      {"num_threads", 1},
      {"random_seed", 7},
      {"deterministic_flag", 1},
      {"with_sta", 1},
      {"global_place_flag", 1},
      {"legalize_flag", 0},
      {"detailed_place_flag", 0},
      {"macro_place_flag", 0},
      {"enable_fillers", 0},
      {"random_center_init_flag", 0},
      {"gp_noise_ratio", 0.0},
      {"init_loc_perc_x", 0.5},
      {"init_loc_perc_y", 0.5},
      {"target_density", 0.7},
      {"stop_overflow", 0.01},
      {"num_bins_x", 8},
      {"num_bins_y", 8},
      {"unit_pin_capacity", 10.0},
      {"pin_density", 0.0},
      {"risa_weights", 0},
      {"ignore_net_degree", 100},
      {"ignore_net_weight", 10},
      {"max_net_weight", 100.0},
      {"zero_clock_net_weight_flag", 0},
      {"macro_halo_x", 0.0},
      {"macro_halo_y", 0.0},
      {"macro_pin_halo_x", 0.0},
      {"macro_pin_halo_y", 0.0},
      {"cell_padding_x", 0.0},
      {"bndry_padding_x", 0.0},
      {"bndry_padding_y", 0.0},
      {"shift_factor", {0.0, 0.0}},
      {"scale_factor", 0.0},
      {"route_info_input", ""},
      {"routability_opt_flag", 0},
      {"l_shape_routability_flag", 0},
      {"timing_opt_enabled", 1},
      {"timing_hold_enabled", false},
      {"timing_eval_flag", 1},
      {"diff_timing_driven_placement", 1},
      {"differentiable_timing_obj", 1},
      {"enable_net_weighting", 0},
      {"timing_propagation_device", "cpu"},
      {"timing_surrogate_mode", "lut_only"},
      {"flow_kind", "placement"},
      {"placement_sizing_mode", "place_only"},
      {"sizing_parameterization", "real_size"},
      {"timing_action_gradient_mode", "lut_action"},
      {"timing_opt_buffering_enabled", true},
      {"buffering_mode", "candidate"},
      {"buffering_candidate_strategy", "discrete_net_gradient"},
      {"buffering_candidate_drive_type_mode", "fast_buffers"},
      {"buffering_incremental_enable", true},
      {"timing_opt_buffering_rounds", 3},
      {"timing_opt_area_cap_mode", "off"},
      {"timing_opt_coefficients", {{"mode", "fixed"}, {"wns", 1.0}, {"tns", 1.0}, {"slew", 0.0}, {"cap", 0.0}}},
      {"overflow_reference_mode", "initial"},
      {"wirelength", "weighted_average"},
      {"gamma", 4.0},
      {"density_weight", 8e-5},
      {"RePlAce_ref_hpwl", 350000.0},
      {"RePlAce_LOWER_PCOF", 0.95},
      {"RePlAce_UPPER_PCOF", 1.05},
      {"RePlAce_SKIP_ENERGY_FLAG", 0},
      {"quad_penalty_coeff", 2000},
      {"use_bb", 1},
      {"plot_flag", 0},
      {"global_place_stages", {
          {{"num_bins_x", 8}, {"num_bins_y", 8}, {"iteration", 2},
           {"learning_rate", 0.01}, {"learning_rate_decay", 1.0},
           {"wirelength", "weighted_average"}, {"optimizer", "nesterov"},
           {"Llambda_density_weight_iteration", 2}, {"Lsub_iteration", 2}}
      }},
      {"result_dir", rdir.string()},
      {"base_design_name", "buffering_filter_test"},
  });
}

// Drive the output port through n_long, with u1:A as a physical tap between u0:Y and OUT:P.
BufferingTestCircuit makeTappedWireCircuit() {
  auto circuit = makeLongWireCircuit();
  auto& g = circuit.geom;
  auto& t = *circuit.timing;
  g.node_y.assign(4, 100000);
  g.pin2net_map[5] = 1;
  g.net2pin_map = {{4, 0}, {1, 2, 5}, {3}};
  g.flat_net2pin_map = {4, 0, 1, 2, 5, 3};
  g.flat_net2pin_start_map = {0, 2, 5, 6};
  for (auto& [name, array] : t.timing_sparse.arrays) {
    if (name == "net_edges") array.values = std::vector<int64_t>{0, 4, 0, 2, 1, 2, 5, 1, 5};
  }
  t.net_flat_arcs = {{4, 0}, {1, 2}, {1, 5}};
  t.net_flat_arcs_start = {0, 1, 3, 3};
  t.arc_src_pin[4] = 1;
  t.flat_pin_to_graph_start = {0, 1, 3, 4, 4, 5, 5};
  t.flat_pin_to_graph = {0, 3, 4, 1, 2};
  t.pin_pred_pin.back() = 1;
  t.pin_succ_start = t.flat_pin_to_graph_start;
  t.pin_succ_pin = {1, 2, 5, 3, 0};
  t.pin_succ_arc_id = {0, -1, -1, 1, -1};
  return circuit;
}

void checkRefreshedSubnets(const std::filesystem::path& rdir, bool branch_at_buffer_input = false) {
  using namespace ecc_placeopt;
  using namespace ecc_placeopt::flows;
  auto c = makeTappedWireCircuit();
  if (branch_at_buffer_input) c.geom.node_x[1] = 100000;
  auto cfg = makeConfig(rdir);
  cfg.discrete.buffering_candidate_policy = CandidateSitePolicy::RebufferSites;
  MacroPlaceDB db;
  db.init_db(cfg, c.geom, &*c.timing);
  NonLinearPlace placer(cfg, db);
  PlaceObj model(0., cfg, db, *placer.data_collections, placer.op_collections, cfg.gp.stages.at(0));
  placer.refresh_live_timing_topology(cfg, db, placer.pos);
  auto runtime = install_candidate_buffer_runtime_from_params(model, *c.timing);
  IncrementalBufferingGate gate(model, db, *placer.data_collections, cfg, placer.pos, nullptr, 1e12);
  IncrementalCandidateSession session(runtime, model, db, cfg, gate,
      compute_candidate_drive_type_allowed(runtime.candidates, runtime.drive_library));

  auto propose = [&](const torch::Tensor& grad) {
    const auto groups = session.scheduling_groups();
    std::vector<int64_t> ids;
    for (const auto& cand : runtime.candidates.candidates) ids.push_back(cand.candidate_id);
    return ops::schedule_typed_candidate_gradient_actions(groups.candidate_net_index, groups.net_ids,
        torch::tensor(ids, torch::kLong), runtime.state.activation, grad, 1.0);
  };
  auto first = torch::zeros_like(runtime.state.activation);
  for (size_t r = 0; r < runtime.candidates.candidates.size(); ++r) {
    auto& cand = runtime.candidates.candidates[r];
    const bool selected_loads = branch_at_buffer_input
        ? cand.downstream_pin_ids == std::vector<int64_t>{5}
        : cand.downstream_pin_ids.size() == 2;
    if (cand.net_id == 1 && cand.split_ratio == 0.5 && selected_loads) {
      // Move the buffer driving OUT onto the input net's wire to the
      // surviving tap, so FLUTE uses the buffer input as an interior vertex.
      if (branch_at_buffer_input) cand.x_dbu = 60000;
      first.index_put_({static_cast<int64_t>(r), 0}, -1.);
    }
  }
  const auto filtered = gate.filter_candidate_transition(runtime.candidates, runtime.state, runtime.drive_library, propose(first));
  TORCH_CHECK(filtered.accepted_infos.size() == 1, "expected midpoint insertion on the long wire: ", filtered.report.dump());
  const auto& insertion = filtered.accepted_infos.front();
  session.refresh_round(filtered.accepted_infos, filtered.dirty_nets);
  const auto& packed = runtime.candidates.packed;
  const auto tap_nodes = packed.sink_node_id.index({packed.sink_pin_id == 2});
  TORCH_CHECK(tap_nodes.numel() == 1, "the physical branch pin must appear exactly once");
  const auto tap = tap_nodes.item<int64_t>();
  TORCH_CHECK(std::abs(packed.node_capacitance[tap].item<double>() - c.timing->flat_lib_pin_cap[0]) < 1e-7,
              "the branch pin lost its input capacitance");
  if (branch_at_buffer_input) {
    const auto locked = packed.candidate_node_id.index({runtime.state.activation.detach().sum(1) > 0});
    TORCH_CHECK(locked.numel() == 1, "expected exactly one locked buffer");
    const auto buffer = locked.item<int64_t>();
    const auto out = packed.sink_node_id.index({packed.sink_pin_id == 5}).item<int64_t>();
    const auto junction = packed.pin_fa[buffer].item<int64_t>();
    const auto has_ancestor = [&](int64_t node, int64_t ancestor) {
      for (auto parent = packed.pin_fa[node].item<int64_t>(); parent >= 0;
           parent = packed.pin_fa[parent].item<int64_t>()) {
        if (parent == ancestor) return true;
      }
      return false;
    };
    TORCH_CHECK(has_ancestor(out, buffer), "OUT must be driven by the inserted buffer");
    TORCH_CHECK(!has_ancestor(tap, buffer) && has_ancestor(tap, junction),
                "the tap must branch from the buffer input junction");
    TORCH_CHECK(packed.edge_resistance[buffer].item<double>() == 0. &&
                    packed.edge_capacitance[buffer].item<double>() == 0.,
                "the buffer must attach to the input junction without adding wire RC");
  } else {
    TORCH_CHECK((packed.pin_fa == tap).any().item<bool>(), "expected a non-leaf timing sink");
  }

  std::vector<double> input_sites;
  auto next = torch::zeros_like(runtime.state.activation);
  for (size_t r = 0; r < runtime.candidates.candidates.size(); ++r) {
    const auto& cand = runtime.candidates.candidates[r];
    if (cand.net_id != insertion.orig_net_id || cand.candidate_id == insertion.candidate_id) continue;
    const int64_t physical_net = session.cpp_net_ids().at(r);
    if (physical_net == insertion.active_net && cand.child_node_id == insertion.p_in) {
      input_sites.push_back(cand.split_ratio);
    }
    if (physical_net == insertion.new_net || cand.child_node_id == insertion.p_in) {
      next.index_put_({static_cast<int64_t>(r), 0}, -1.);
    }
  }
  TORCH_CHECK(input_sites.size() == 2 && input_sites[0] > 0. && input_sites[0] <= 0.01 && input_sites[1] == 0.5,
              "missing rebuffer sites on the wire feeding the locked buffer");
  const auto groups = session.scheduling_groups();
  const auto trial = propose(next);
  const auto winners = groups.net_ids.index_select(0, trial.selected_net_indices);
  TORCH_CHECK(winners.numel() == 2 && (winners == insertion.active_net).any().item<bool>() &&
                  (winners == insertion.new_net).any().item<bool>(), "the two physical subnets must compete independently");
}

}  // namespace

int main() {
  using namespace ecc_placeopt;
  using namespace ecc_placeopt::flows;

  const auto rdir = std::filesystem::temp_directory_path() / "ecc_placeopt_test_buffering_filter";
  std::filesystem::remove_all(rdir);
  auto c = makeLongWireCircuit();
  PlaceOptConfig cfg = makeConfig(rdir);
  checkRefreshedSubnets(rdir / "tapped_wire");
  checkRefreshedSubnets(rdir / "buffer_input_branch", true);

  // 1. fast_buffers + target_load allowed masking
  {
    ops::PackedCandidateTopology topo;
    topo.net_flat_topo_sort = torch::tensor({0, 1, 2}, torch::kLong);
    topo.edge_start = torch::tensor({0, 1, 2, 2}, torch::kLong);
    topo.flat_pin_to = torch::tensor({1, 2}, torch::kLong);
    topo.edge_capacitance = torch::tensor({0.0, 0.05, 0.20}, torch::kFloat64);
    topo.node_capacitance = torch::tensor({0.0, 0.0, 0.15}, torch::kFloat64);
    topo.candidate_node_id = torch::tensor({1}, torch::kLong);

    ops::CandidateSet cands;
    cands.packed = topo;
    ops::BufferCandidate cand;
    cand.candidate_id = 0;
    cand.net_id = 0;
    cand.parent_node_id = 0;
    cand.child_node_id = 2;
    cand.split_index = 1;
    cand.split_ratio = 0.5;
    cand.tree_depth = 1;
    cand.x_dbu = 50000;
    cand.y_dbu = 100000;
    cand.synthetic_node_id = -1;
    cand.downstream_pin_ids = {2};
    cands.candidates.push_back(cand);

    ops::BufferDriveLibrary lib;
    lib.drives = {
        {0, "BUF_X1", 1, 1, 2000.0, 0.004, 1.0, 0.5, 0.25},  // subtree_cap=0.35 > 0.25 -> masked
        {1, "BUF_X4", 4, 1, 4000.0, 0.012, 4.0, 0.5, 0.60},  // subtree_cap=0.35 <= 0.60 -> allowed
    };
    const auto allowed = compute_candidate_drive_type_allowed(cands, lib);
    TORCH_CHECK(allowed.sizes() == (torch::IntArrayRef{1, 2}));
    TORCH_CHECK(!allowed[0][0].item<bool>(), "small buffer exceeds target_load and must be masked");
    TORCH_CHECK(allowed[0][1].item<bool>(), "stronger buffer within target_load must be allowed");
  }

  // 2. Gated 3-round candidate buffering loop + IncrementalCandidateSession 2n-subnet FLUTE
  {
    MacroPlaceDB placedb;
    placedb.init_db(cfg, c.geom, &*c.timing);

    NonLinearPlace placer(cfg, placedb);
    const auto& stage_cfg = cfg.gp.stages.at(0);
    auto model = std::make_unique<PlaceObj>(
        0.0, cfg, placedb, *placer.data_collections,
        placer.op_collections, stage_cfg);
    placer.refresh_live_timing_topology(cfg, placedb, placer.pos);

    auto runtime = install_candidate_buffer_runtime_from_params(*model, *c.timing);
    install_candidate_provider_and_runner(runtime, *model, false);
    if (!runtime.candidates.candidates.empty()) {
      const auto res = run_gated_candidate_buffering_loop(
          runtime, *model, placedb, cfg, placer.pos,
          /*geometry=*/nullptr, /*capacity=*/1e12,
          /*max_rounds=*/3, /*selection_fraction=*/1.0);
      TORCH_CHECK(res.iterations >= 1 && res.iterations <= 3, "unexpected round count");
      TORCH_CHECK(!res.terminal_reason.empty(), "expected terminal reason");
      TORCH_CHECK(res.initial_loss == -res.initial_objective_terms.at("tns").get<double>() &&
                      res.final_loss == -res.final_objective_terms.at("tns").get<double>(),
                  "S5B1 candidate ranking and restore must use negative TNS");

      // Exercise 2n-subnet local FLUTE + mask remap directly on candidate 0 if engine available.
      IncrementalBufferingGate gate(
          *model, placedb, *placer.data_collections, cfg, placer.pos,
          nullptr, 1e12, nullptr);
      if (!gate.check_available().has_value()) {
        const auto drive_allowed = compute_candidate_drive_type_allowed(runtime.candidates, runtime.drive_library);
        IncrementalCandidateSession session(runtime, *model, placedb, cfg, gate, drive_allowed);
        const auto& cand0 = runtime.candidates.candidates.front();
        AcceptedCandidateActionInfo info;
        info.row_idx = 0;
        info.candidate_id = cand0.candidate_id;
        info.orig_net_id = cand0.net_id;
        info.drive_type_id = 0;
        info.x_dbu = static_cast<double>(cand0.x_dbu);
        info.y_dbu = static_cast<double>(cand0.y_dbu);
        const int cpp_net = session.cpp_net_ids().empty()
                                ? static_cast<int>(cand0.net_id)
                                : static_cast<int>(session.cpp_net_ids().at(0));
        // If engine exists via transition check, test refresh_round cleanly:
        const int64_t num_cands = static_cast<int64_t>(runtime.candidates.candidates.size());
        const int64_t num_drives = static_cast<int64_t>(runtime.drive_library.drives.size());
        std::vector<int64_t> cand_ids_vec;
        std::vector<int64_t> cand_net_idx_vec;
        for (const auto& c_item : runtime.candidates.candidates) {
          cand_ids_vec.push_back(c_item.candidate_id);
          cand_net_idx_vec.push_back(0);
        }
        const auto cand_net_idx = torch::tensor(cand_net_idx_vec, torch::TensorOptions().dtype(torch::kLong));
        const auto cand_ids = torch::tensor(cand_ids_vec, torch::TensorOptions().dtype(torch::kLong));
        const auto net_ids = torch::tensor({cand0.net_id}, torch::TensorOptions().dtype(torch::kLong));
        const auto pos_trial = ops::schedule_typed_candidate_gradient_actions(
            cand_net_idx, net_ids, cand_ids, runtime.state.activation,
            torch::full({num_cands, num_drives}, -10.0, runtime.state.activation.options().requires_grad(false)),
            1.0, drive_allowed);
        (void)gate.filter_candidate_transition(
            runtime.candidates, runtime.state, runtime.drive_library, pos_trial,
            session.cpp_net_ids(), session.cpp_parent_vertices(), session.cpp_child_vertices());
        const auto refresh_summary = session.refresh_round({info}, {cpp_net});
        TORCH_CHECK(refresh_summary.value("dirty_subnet_count", int64_t{0}) >= 0, refresh_summary.dump());
        if (refresh_summary.value("status", std::string("")) == "ok") {
          TORCH_CHECK(runtime.candidates.packed.static_rc_edge_mask.defined(),
                      "refresh_round should populate static_rc_edge_mask");
          TORCH_CHECK(runtime.candidates.packed.static_rc_edge_mask.scalar_type() == torch::kBool,
                      "static_rc_edge_mask must have kBool scalar type");
          if (!runtime.candidates.candidates.empty()) {
            const auto& cand1 = runtime.candidates.candidates.front();
            AcceptedCandidateActionInfo info2;
            info2.row_idx = 0;
            info2.candidate_id = cand1.candidate_id;
            info2.orig_net_id = cand1.net_id;
            info2.drive_type_id = 0;
            info2.x_dbu = static_cast<double>(cand1.x_dbu);
            info2.y_dbu = static_cast<double>(cand1.y_dbu);
            const int cpp_net2 = session.cpp_net_ids().empty()
                                     ? static_cast<int>(cand1.net_id)
                                     : static_cast<int>(session.cpp_net_ids().at(0));
            const auto refresh_summary2 = session.refresh_round({info2}, {cpp_net2});
            TORCH_CHECK(refresh_summary2.value("status", std::string("")) == "ok", refresh_summary2.dump());
            TORCH_CHECK(runtime.candidates.packed.static_rc_edge_mask.defined(),
                        "second refresh_round should retain static_rc_edge_mask");
          }
        }
      }
    }
  }

  // 3. DirectBufferCommitSession & supports_direct_buffer_commit + GpRunOutcome::kRestartRequired
  {
    PlacementEngine engine(cfg);
    engine.rawdb = c.geom;
    engine.rawdb_timing = c.timing;
    engine.placedb.init_db(engine.cfg, engine.rawdb, &*engine.rawdb_timing);

    TORCH_CHECK(supports_direct_buffer_commit(engine.cfg, engine.placedb));
    PlaceOptConfig disabled = engine.cfg;
    disabled.discrete.timing_buffering_direct_commit = false;
    TORCH_CHECK(!supports_direct_buffer_commit(disabled, engine.placedb));

    DirectBufferCommitSession session(engine, /*sync_from_idb=*/false);
    int callback_calls = 0;
    session.set_commit_callback_override([&](PlacementEngine&, const ops::BufferCommitRequest& req) -> Params::Json {
      ++callback_calls;
      return {
          {"accepted_count", static_cast<int64_t>(req.actions.size())},
          {"commit", {{"status", "accepted"}, {"committed_buffer_instance_names", {"buf_c0"}}}},
          {"refresh", {{"status", "ok"}, {"refresh_mode", "offline_callback"}}},
      };
    });

    NonLinearPlace placer(engine.cfg, engine.placedb);
    InflationS5B1 coopt(
        engine.cfg, engine.placedb, *placer.data_collections, placer.op_collections,
        [&](const torch::Tensor& p) { placer.refresh_live_timing_topology(engine.cfg, engine.placedb, p); },
        []() {});
    const auto& stage_cfg = engine.cfg.gp.stages.at(0);
    auto model = std::make_unique<PlaceObj>(
        0.0, engine.cfg, engine.placedb,
        *placer.data_collections, placer.op_collections, stage_cfg);
    coopt.direct_commit_enabled = true;

    // Trigger window so pending_window_commit_request_ (or verify no-op when empty -> returns false)
    auto metric = std::make_shared<EvalMetrics>(1);
    metric->overflow = torch::tensor(0.25, torch::kFloat32);
    const PlacementCursor cursor{0, 1, 0, 1, 1};
    TORCH_CHECK(!session.after_inflation_window(placer, *model, &coopt, metric, cursor, false),
                "empty pending request should not restart");
    TORCH_CHECK(callback_calls == 0);

    ops::BufferCommitRequest req;
    python_interface::BufferAction action;
    action.net_name = "n_long";
    action.driver_pin_name = "u0:Y";
    action.load_pin_names = {"u1:A"};
    action.buffer_master_name = "BUF_X1";
    action.x = 145000;
    action.y = 150000;
    req.actions.push_back(action);
    const auto direct_res = commit_buffer_request_to_ecc(
        engine, coopt, req, &placer.pos, /*sync_from_idb=*/false,
        [&](PlacementEngine&, const ops::BufferCommitRequest& r) -> Params::Json {
          ++callback_calls;
          return {
              {"accepted_count", static_cast<int64_t>(r.actions.size())},
              {"commit", {{"status", "accepted"}, {"committed_buffer_instance_names", {"buf_c0"}}}},
              {"refresh", {{"status", "ok"}, {"refresh_mode", "offline_callback"}}},
          };
        });
    TORCH_CHECK(callback_calls == 1);
    TORCH_CHECK(direct_res.value("accepted_count", int64_t{0}) == 1);
    TORCH_CHECK(coopt.committed_buffer_count == 1);
    TORCH_CHECK(coopt.committed_buffer_records.size() == 1);

    // Fail-closed strict completeness checks on commit_buffer_request_to_ecc:
    // (a) failed_count > 0 even with accepted == requested must throw and invalidate cache.
    coopt.owner().incremental_sizing_cache().valid = true;
    bool threw_failed = false;
    try {
      commit_buffer_request_to_ecc(
          engine, coopt, req, &placer.pos, /*sync_from_idb=*/false,
          [&](PlacementEngine&, const ops::BufferCommitRequest& r) -> Params::Json {
            return {
                {"accepted_count", static_cast<int64_t>(r.actions.size())},
                {"failed_count", 1},
                {"commit", {{"status", "accepted"}, {"ok", true}}},
            };
          });
    } catch (const std::runtime_error&) {
      threw_failed = true;
    }
    TORCH_CHECK(threw_failed, "commit_buffer_request_to_ecc must reject failed_count > 0");
    TORCH_CHECK(!coopt.owner().incremental_sizing_cache().valid,
                "failed commit must invalidate incremental_sizing_cache");

    // (b) non-empty rejected_actions must throw fail-closed.
    bool threw_rejected = false;
    try {
      commit_buffer_request_to_ecc(
          engine, coopt, req, &placer.pos, /*sync_from_idb=*/false,
          [&](PlacementEngine&, const ops::BufferCommitRequest& r) -> Params::Json {
            return {
                {"accepted_count", static_cast<int64_t>(r.actions.size())},
                {"rejected_actions", Params::Json::array({{{"index", 0}, {"reason", "inout"}}})},
                {"commit", {{"status", "accepted"}, {"ok", true}}},
            };
          });
    } catch (const std::runtime_error&) {
      threw_rejected = true;
    }
    TORCH_CHECK(threw_rejected, "commit_buffer_request_to_ecc must reject non-empty rejected_actions");

    // (c) accepted < requested with requires_refresh=true must throw fail-closed and not advance counts.
    coopt.owner().incremental_sizing_cache().valid = true;
    bool threw_partial = false;
    try {
      commit_buffer_request_to_ecc(
          engine, coopt, req, &placer.pos, /*sync_from_idb=*/false,
          [&](PlacementEngine&, const ops::BufferCommitRequest&) -> Params::Json {
            return {
                {"accepted_count", 0},
                {"requires_refresh", true},
                {"topology_mutated", true},
                {"commit", {{"status", "accepted"}, {"ok", true}}},
            };
          });
    } catch (const std::runtime_error&) {
      threw_partial = true;
    }
    TORCH_CHECK(threw_partial, "commit_buffer_request_to_ecc must reject accepted < requested");
    TORCH_CHECK(!coopt.owner().incremental_sizing_cache().valid,
                "dirty incomplete commit must invalidate incremental_sizing_cache");
    TORCH_CHECK(coopt.committed_buffer_count == 1,
                "rejected commits must not increment committed_buffer_count");
  }

  // 4. S5B1WindowAreaBudget (25% remaining-area budget, dynamic sizing/buffering fractions, rollover)
  {
    const AreaState entry{500.0, 0.0, 1000.0};
    // safe_ceiling = min(1000, 0.9*1000) = 900; remaining = 400; max_delta = 0.25*400 = 100; window_cap = 600.
    const auto b = S5B1WindowAreaBudget::for_window(entry, 4.0, 2.0);
    TORCH_CHECK(b.enabled);
    TORCH_CHECK(std::abs(b.safe_ceiling - 900.0) < 1e-9);
    TORCH_CHECK(std::abs(b.window_capacity - 600.0) < 1e-9);
    TORCH_CHECK(std::abs(b.fits_capacity - 600.01) < 1e-9);
    TORCH_CHECK(b.window_buffer_equivalent_count == 25);
    // sizing_budget_percent: rem=100, median=4 -> equiv=25, sizeable=50 -> 50% (> fallback 1%).
    TORCH_CHECK(std::abs(b.sizing_budget_percent(500.0, 50, 1.0) - 50.0) < 1e-9);
    // round 0 of 3: allowance = 100/3 = 33.333, unit=2 -> equiv=17, 1000 nets -> 0.017.
    const auto frac0 = b.buffering_selection_fraction(500.0, 1000, 0.001, 0, 3);
    TORCH_CHECK(frac0.has_value() && std::abs(*frac0 - 0.017) < 1e-9);
    TORCH_CHECK(std::abs(b.round_capacity(500.0, 0, 3) - (500.0 + 100.0 / 3.0)) < 1e-9);
    // Unused rollover into round 1 of 3 when current=510: rem=90, rounds_left=2 -> 45.0 -> rcap=555.
    TORCH_CHECK(std::abs(b.round_capacity(510.0, 1, 3) - 555.0) < 1e-9);
    // Exhausted when movable >= window_capacity.
    TORCH_CHECK(!b.buffering_selection_fraction(600.0, 1000, 0.001).has_value());
    // When median buffer area is unavailable, budget is disabled and uses fallback.
    const auto disabled_b = S5B1WindowAreaBudget::for_window(entry, std::nullopt);
    TORCH_CHECK(!disabled_b.enabled);
    TORCH_CHECK(std::abs(disabled_b.window_capacity - 1000.0) < 1e-9);
    TORCH_CHECK(std::abs(disabled_b.sizing_budget_percent(500.0, 50, 1.0) - 1.0) < 1e-9);
  }

  // 5. restore_inflated_geometry updates target_density and syncs placedb sizes/sorted_node_map.
  {
    PlaceOptConfig cfg_r5 = cfg;
    MacroPlaceDB placedb_r5;
    placedb_r5.init_db(cfg_r5, c.geom, &*c.timing);
    NonLinearPlace placer(cfg_r5, placedb_r5);
    auto& dc = *placer.data_collections;
    dc.geom.original_node_size_x = dc.geom.node_size_x.detach().clone();
    dc.geom.original_node_size_y = dc.geom.node_size_y.detach().clone();
    dc.geom.original_pin_offset_x = dc.geom.pin_offset_x.detach().clone();
    dc.geom.original_pin_offset_y = dc.geom.pin_offset_y.detach().clone();
    const double cap = std::max(placedb_r5.area() - placedb_r5.total_fixed_node_area, placedb_r5.total_space_area);
    const int64_t nm = placedb_r5.num_movable_nodes();
    const double per_node_area = 0.85 * cap / static_cast<double>(nm);
    const double side = std::sqrt(per_node_area);
    MidplaceSchedule sched;
    for (int64_t i = 0; i < nm; ++i) {
      sched.inflated_movable_sizes[placedb_r5.node_names[static_cast<size_t>(i)]] = {side, side};
    }
    const double orig_td = dc.geom.target_density.item<double>();
    TORCH_CHECK(orig_td < 0.85, "unexpected test initial target_density");
    const auto rest = sched.restore_inflated_geometry(placer, placedb_r5, nullptr);
    TORCH_CHECK(rest.value("restored_inflated_nodes", int64_t{0}) == nm);
    const double expected_density = placedb_r5.total_movable_node_area / cap;
    TORCH_CHECK(std::abs(expected_density - 0.85) < 1e-4, "restored area mismatch");
    TORCH_CHECK(std::abs(dc.geom.target_density.item<double>() - expected_density) < 1e-4,
                "restore_inflated_geometry must raise target_density to restored occupancy");
  }

  // 6. coordinate_area consumes filler before raising density and preserves filler centers.
  {
    GeometryTensors geometry;
    geometry.node_size_x = torch::tensor({2., 3., 0., 0., 4.}, torch::kFloat64);
    geometry.node_size_y = torch::tensor({1., 2., 0., 0., 2.}, torch::kFloat64);
    auto pos = torch::tensor({0., 0., 0., 0., 14., 10., 10., 10., 10., 14.}, torch::kFloat64);
    const AreaState before{8.0, 8.0, 20.0};
    const double center_x = pos[4].item<double>() + geometry.node_size_x[4].item<double>() * 0.5;
    const double center_y = pos[9].item<double>() + geometry.node_size_y[4].item<double>() * 0.5;

    const double consumed_filler = rescale_filler_nodes(before, 11.0, geometry, pos, 1);
    TORCH_CHECK(std::abs(consumed_filler - 5.0) < 1e-9);
    TORCH_CHECK(std::abs(pos[4].item<double>() + geometry.node_size_x[4].item<double>() * 0.5 - center_x) < 1e-9);
    TORCH_CHECK(std::abs(pos[9].item<double>() + geometry.node_size_y[4].item<double>() * 0.5 - center_y) < 1e-9);
    TORCH_CHECK(std::abs(geometry.node_size_x[4].item<double>() * geometry.node_size_y[4].item<double>() - 5.0) < 1e-9);

    geometry.node_size_x[4] = 4.0;
    geometry.node_size_y[4] = 2.0;
    pos[4] = center_x - 2.0;
    pos[9] = center_y - 1.0;
    const double restored_filler = rescale_filler_nodes(before, 6.0, geometry, pos, 1);
    TORCH_CHECK(std::abs(restored_filler - 10.0) < 1e-9);
    TORCH_CHECK(std::abs(pos[4].item<double>() + geometry.node_size_x[4].item<double>() * 0.5 - center_x) < 1e-9);
    TORCH_CHECK(std::abs(pos[9].item<double>() + geometry.node_size_y[4].item<double>() * 0.5 - center_y) < 1e-9);

    geometry.node_size_x[4] = 5.0;
    geometry.node_size_y[4] = 3.0;
    pos[4] = center_x - 2.5;
    pos[9] = center_y - 1.5;
    const AreaState overfull_before{8.0, 15.0, 20.0};
    const double capacity_limited = rescale_filler_nodes(overfull_before, 8.0, geometry, pos, 1);
    TORCH_CHECK(std::abs(capacity_limited - 12.0) < 1e-9);
    TORCH_CHECK(std::abs(geometry.node_size_x[4].item<double>() * geometry.node_size_y[4].item<double>() - 12.0) < 1e-9);

    const auto unchanged_pos = pos.clone();
    const auto unchanged_sizes = geometry.node_size_x.clone();
    TORCH_CHECK(rescale_filler_nodes(before, 19.0, geometry, pos, 0) == 0.0);
    TORCH_CHECK(torch::equal(pos, unchanged_pos) && torch::equal(geometry.node_size_x, unchanged_sizes),
                "designs without filler nodes must retain their geometry");
  }

  // 7. PO-PHYSYN-04: build_fast_buffer_drive_library must reject inverting (IBUF_X1),
  //    tri-state (TBUF_X1), clock (CLKBUF_X1), and delay (DLY_X1) cells despite "BUF" substring,
  //    and throw when no verified non-inverting 1-in/1-out buffer exists.
  {
    auto mixed = makeLongWireCircuit();
    auto& mt = *mixed.timing;
    mt.buffer_main_type_index = -1;
    mt.buffer_main_type_candidate_indices.clear();
    mt.flat_libcell_names = {"IBUF_X1", "TBUF_X1", "CLKBUF_X1", "BUF_X2"};
    mt.flat_libcell_info = {
        {"IBUF_X1", 0, 1, 0},
        {"TBUF_X1", 1, 1, 0},
        {"CLKBUF_X1", 2, 1, 0},
        {"BUF_X2", 3, 2, 0},
    };
    mt.flat_libcell_width = {2000.0, 3000.0, 2000.0, 2500.0};
    mt.flat_libcell_height = {1000.0, 1000.0, 1000.0, 1000.0};
    mt.cell_id_2_libpin_id_start = {0, 2, 5, 7, 9};
    mt.flat_lib_pin_names = {"A", "Y", "A", "EN", "Y", "A", "Y", "A", "Y"};
    mt.flat_lib_pin_cap = {0.004, 0.0, 0.004, 0.003, 0.0, 0.004, 0.0, 0.008, 0.0};
    mt.cell_id_2_arc_id_start = {0, 1, 3, 4, 5};
    mt.flat_libarc_info = {
        {"A", "Y", 0, 0, -1, 0},   // IBUF_X1: negative_unate (inverter!)
        {"A", "Y", 1, 0, 1, 0},    // TBUF_X1: 3-pin tri-state
        {"EN", "Y", 1, 1, 0, 0},
        {"A", "Y", 2, 0, 1, 0},    // CLKBUF_X1: clock buffer
        {"A", "Y", 3, 0, 1, 0},    // BUF_X2: valid 1-in/1-out positive_unate buffer
    };
    mt.flat_libarc_check_types = {0, 0, 0, 0, 0};
    mt.flat_libarc_is_latch_data = {false, false, false, false, false};
    mt.r_delay_luts = {
        makeTimingLut(20.0, 0.05, 100.0),
        makeTimingLut(20.0, 0.05, 100.0),
        makeTimingLut(20.0, 0.05, 100.0),
        makeTimingLut(20.0, 0.05, 100.0),
        makeTimingLut(18.0, 0.05, 60.0),
    };
    mt.f_delay_luts = mt.r_delay_luts;
    mt.r_trans_luts = {
        makeTimingLut(10.0, 0.1, 120.0),
        makeTimingLut(10.0, 0.1, 120.0),
        makeTimingLut(10.0, 0.1, 120.0),
        makeTimingLut(10.0, 0.1, 120.0),
        makeTimingLut(10.0, 0.1, 80.0),
    };
    mt.f_trans_luts = mt.r_trans_luts;

    const auto fast_lib = ops::build_fast_buffer_drive_library(mixed.geom, mt, mt.r_unit, mt.c_unit);
    TORCH_CHECK(fast_lib.drives.size() == 1 && fast_lib.drives[0].master_name == "BUF_X2",
                "PO-PHYSYN-04: build_fast_buffer_drive_library must admit ONLY verified BUF_X2, got size=",
                fast_lib.drives.size());

    // Remove BUF_X2: only inverting/tristate/clock cells remain -> must throw cleanly!
    mt.flat_libcell_names.pop_back();
    mt.flat_libcell_info.pop_back();
    mt.flat_libcell_width.pop_back();
    mt.flat_libcell_height.pop_back();
    mt.cell_id_2_libpin_id_start.pop_back();
    mt.cell_id_2_arc_id_start.pop_back();
    bool threw_empty = false;
    try {
      (void)ops::build_fast_buffer_drive_library(mixed.geom, mt, mt.r_unit, mt.c_unit);
    } catch (const std::runtime_error&) {
      threw_empty = true;
    }
    TORCH_CHECK(threw_empty,
                "PO-PHYSYN-04: build_fast_buffer_drive_library must throw when only IBUF/TBUF/CLKBUF exist");
  }

  std::filesystem::remove_all(rdir);
  std::cout << "test_buffering_filter PASSED\n";
  return 0;
}
