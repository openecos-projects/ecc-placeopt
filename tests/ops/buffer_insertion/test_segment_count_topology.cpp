#include <ecc_placeopt/ops/buffer_insertion/segment_count_topology.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_commit.h>
#include <ecc_placeopt/macro_place_db_timing.h>

#include "PlaceDBTiming.h"

#include <cmath>
#include <iostream>

using namespace ecc_placeopt::ops;

namespace {

struct Fixture {
  std::vector<int32_t> flat_net2pin{0, 1, 2, 3, 4};
  std::vector<int32_t> flat_net2pin_start{0, 3, 5};
  std::vector<int32_t> net2driver{0, 3};
  std::vector<int32_t> pin2node{0, 1, 2, 3, 4};
  std::vector<int32_t> pin2net{0, 0, 0, 1, 1};
  std::vector<std::string> net_names{"data", "clk"};
  std::vector<std::string> pin_names{"driver", "sink1", "sink2", "clk_drv", "clk_sink"};
  std::vector<std::string> clock_net_names{"clk"};
  std::vector<int32_t> clock_pins{3};
  torch::Tensor topo = torch::tensor({0, 5, 1, 2, 3, 6, 4}, torch::kLong);
  torch::Tensor topo_start = torch::tensor({0, 4, 7}, torch::kLong);
  torch::Tensor pin_fa = torch::tensor({-1, 5, 5, -1, 6, 0, 3}, torch::kLong);
  torch::Tensor node_x = torch::tensor({0., 10., 20., 100., 110., 10., 110.}, torch::kDouble);
  torch::Tensor node_y = torch::tensor({0., 0., 10., 0., 0., 0., 0.}, torch::kDouble);
  torch::Tensor node_x_dbu = node_x.clone();
  torch::Tensor node_y_dbu = node_y.clone();
  torch::Tensor pin_cap = torch::tensor({0., .2, .3, 0., .4, 0., 0.}, torch::kDouble);

  CandidateSetInputs inputs() {
    CandidateSetInputs in;
    in.flat_net2pin = &flat_net2pin;
    in.flat_net2pin_start = &flat_net2pin_start;
    in.net2driver = &net2driver;
    in.pin2node = &pin2node;
    in.pin2net = &pin2net;
    in.net_names = &net_names;
    in.pin_names = &pin_names;
    in.clock_net_names = &clock_net_names;
    in.clock_pins = &clock_pins;
    in.num_movable_nodes = 5;
    in.num_terminals = 0;
    in.net_flat_topo_sort = topo;
    in.net_flat_topo_sort_start = topo_start;
    in.pin_fa = pin_fa;
    in.node_x = node_x;
    in.node_y = node_y;
    in.node_x_dbu = node_x_dbu;
    in.node_y_dbu = node_y_dbu;
    in.pin_capacitance = pin_cap;
    in.dbu = 1.0;
    in.scale_factor = 1.0;
    in.r_unit = 1.0;
    in.c_unit = .1;
    return in;
  }
};

python_interface::TimingLut lut(std::initializer_list<double> values) {
  python_interface::TimingLut result;
  result.values.assign(values);
  result.axis1 = {0.0, 1.0};
  result.axis2 = {0.0, 1.0};
  result.dim = {2, 2};
  return result;
}

}  // namespace

int main() {
  try {
    Fixture fixture;
    auto inputs = fixture.inputs();
    auto arrival = torch::tensor({1.5, 0., 0., 4., 0., 0., 0.}, torch::kDouble);
    auto slew = torch::tensor({.2, 0., 0., .4, 0., 0., 0.}, torch::kDouble);
    auto topology = build_segment_count_topology(inputs, 2, arrival, slew);
    TORCH_CHECK(topology.net_ids.equal(torch::tensor({0}, torch::kLong)), "clock net was not excluded");
    TORCH_CHECK(topology.net_topo_start.equal(torch::tensor({0, 4}, torch::kLong)), "wrong compact net topology");
    TORCH_CHECK(topology.edge_parent_compact_id.numel() == 3 && topology.segment_ids.numel() == 2,
                "wrong edge/segment count edges=", topology.edge_parent_compact_id.numel(),
                " segments=", topology.segment_ids.numel());
    TORCH_CHECK(topology.driver_arrival.item<double>() == 1.5 && topology.driver_slew.item<double>() == .2,
                "driver defaults were not gathered by physical pin id");
    TORCH_CHECK(topology.net_sink_start.equal(torch::tensor({0, 2}, torch::kLong)),
                "net sink CSR partition mismatch");
    TORCH_CHECK(std::abs(topology.parent_cap_fraction.index({0, 1}).item<double>() - .5) < 1e-12,
                "count-one parent fraction mismatch");
    TORCH_CHECK(std::abs(topology.segment_sub_resistance_fraction.index({0, 2, 1}).item<double>() - .4) < 1e-12,
                "count-two subedge fraction mismatch value=", topology.segment_sub_resistance_fraction.index({0, 2, 1}).item<double>());

    // Both branches at the Steiner vertex can share its DBU coordinate
    // while driving distinct sink partitions.
    auto rebuffer_inputs = fixture.inputs();
    rebuffer_inputs.node_x_dbu = torch::tensor({0., 20., 20., 100., 110., 10., 110.}, torch::kDouble);
    rebuffer_inputs.candidate_site_policy = ecc_placeopt::CandidateSitePolicy::RebufferSites;
    const auto candidates = build_candidate_set(rebuffer_inputs);
    TORCH_CHECK(candidates.candidates.size() == 7, "expected three Steiner sites and two per sink branch");
    TORCH_CHECK(candidates.candidates[3].x_dbu == 10 && candidates.candidates[3].y_dbu == 0 &&
                candidates.candidates[4].x_dbu == 10 && candidates.candidates[4].y_dbu == 0 &&
                candidates.candidates[3].downstream_pin_ids == std::vector<int64_t>{1} &&
                candidates.candidates[4].downstream_pin_ids == std::vector<int64_t>{2},
                "coincident branch sites must preserve both sink partitions");

    // Python filters zero-length rows after rounding the placement
    // coordinates to placement units; DBU projection coordinates do not
    // participate in this predicate.
    auto rounded_inputs = fixture.inputs();
    rounded_inputs.node_x = fixture.node_x.clone();
    rounded_inputs.node_y = fixture.node_y.clone();
    rounded_inputs.node_x_dbu = fixture.node_x_dbu.clone();
    rounded_inputs.node_y_dbu = fixture.node_y_dbu.clone();
    rounded_inputs.node_x.index_put_({5}, 10.40);
    rounded_inputs.node_x.index_put_({1}, 10.49);
    rounded_inputs.node_x_dbu.index_put_({5}, 100.0);
    rounded_inputs.node_x_dbu.index_put_({1}, 101.0);
    auto rounded_topology = build_segment_count_topology(rounded_inputs, 2, arrival, slew);
    TORCH_CHECK(rounded_topology.segment_ids.numel() == 2,
                "placement-coordinate rounding must filter the zero-length edge; segments=",
                rounded_topology.segment_ids.numel());

    // A non-clock net with no eligible segment is outside Python's compact
    // Route-B net domain (`net_to_segment_rows`), even though its static tree
    // is otherwise valid.
    auto zero_only_inputs = fixture.inputs();
    zero_only_inputs.node_x.zero_();
    zero_only_inputs.node_y.zero_();
    zero_only_inputs.node_x_dbu.zero_();
    zero_only_inputs.node_y_dbu.zero_();
    auto zero_only_topology = build_segment_count_topology(zero_only_inputs, 2, arrival, slew);
    TORCH_CHECK(zero_only_topology.net_ids.numel() == 0
                    && zero_only_topology.segment_ids.numel() == 0,
                "zero-segment net leaked into the compact Route-B domain");

    // A frozen accepted edge remains in Python's state even when its refreshed
    // rounded geometry becomes zero length.  The native builder receives that
    // identity explicitly and must retain just the requested edge while still
    // excluding unrelated zero-only nets.
    auto retained_zero_inputs = zero_only_inputs;
    const std::vector<std::string> no_clock_names;
    const std::vector<int32_t> no_clock_pins;
    retained_zero_inputs.clock_net_names = &no_clock_names;
    retained_zero_inputs.clock_pins = &no_clock_pins;
    const std::vector<SegmentIdentity> retained_zero_edges{{0, 0, 5}};
    auto retained_zero_topology = build_segment_count_topology(
        retained_zero_inputs, 2, arrival, slew, 0.0, 0.0, retained_zero_edges);
    TORCH_CHECK(retained_zero_topology.net_ids.equal(torch::tensor({0}, torch::kLong))
                    && retained_zero_topology.segment_ids.numel() == 1
                    && retained_zero_topology.segment_parent_node_id.item<int64_t>() == 0
                    && retained_zero_topology.segment_child_node_id.item<int64_t>() == 5,
                "retained zero-length Route-B edge was dropped");

    python_interface::PlaceDBTiming timing;
    timing.flat_libcell_names = {"BUF_X1"};
    timing.cell_id_2_libpin_id_start = {0, 1};
    timing.flat_lib_pin_cap = {.4};
    timing.cell_id_2_arc_id_start = {0, 1};
    timing.f_delay_luts = {lut({1., 2., 3., 4.})};
    timing.r_delay_luts = {lut({2., 3., 4., 5.})};
    timing.f_trans_luts = {lut({.5, 1.5, 2.5, 3.5})};
    timing.r_trans_luts = {lut({1., 2., 3., 4.})};
    auto device = build_fixed_buffer_device_values(timing, "BUF_X1");
    TORCH_CHECK(std::abs(device.input_cap - .4) < 1e-12, "fixed buffer input cap mismatch");
    TORCH_CHECK(std::abs(device.delay - 1.9) < 1e-12, "fixed buffer delay mismatch: ", device.delay);
    TORCH_CHECK(std::abs(device.output_slew - 1.15) < 1e-12,
                "fixed buffer output slew mismatch: ", device.output_slew);

    // The live metadata contract carries the whole legal family.  The fixed
    // master must retain its family-local row rather than collapsing the LUT
    // to one arbitrary cell.
    python_interface::PlaceDBTiming multi_timing;
    multi_timing.flat_libcell_names = {"BUF_X0P5", "BUF_X1", "OTHER"};
    multi_timing.flat_libcell_info = {
        {"BUF_X0P5", 25, 1, 2},
        {"BUF_X1", 25, 2, 2},
        {"OTHER", 26, 1, 2},
    };
    multi_timing.buffer_main_type_index = 25;
    multi_timing.cell_id_2_libpin_id_start = {0, 1, 2, 3};
    multi_timing.flat_lib_pin_cap = {.4, .6, 1.0};
    multi_timing.cell_id_2_arc_id_start = {0, 1, 2, 3};
    for (int i = 0; i < 3; ++i) {
      multi_timing.f_delay_luts.push_back(lut({1., 2., 3., 4.}));
      multi_timing.r_delay_luts.push_back(lut({2., 3., 4., 5.}));
      multi_timing.f_trans_luts.push_back(lut({.5, 1.5, 2.5, 3.5}));
      multi_timing.r_trans_luts.push_back(lut({1., 2., 3., 4.}));
    }
    auto multi_device = build_fixed_buffer_device_values(multi_timing, "BUF_X1");
    TORCH_CHECK(multi_device.fixed_bsu_index == 1
                    && multi_device.device_lut.input_cap_by_size.numel() == 2
                    && multi_device.device_lut.delay_lut.size(0) == 2
                    && multi_device.rise_device_lut.delay_lut.size(0) == 2
                    && multi_device.fall_device_lut.delay_lut.size(0) == 2,
                "fixed legal buffer family was not preserved");

    ecc_placeopt::MacroPlaceDBTiming macro_timing;
    macro_timing.flat_libcell_names = {"BUF_X1"};
    macro_timing.cell_id_2_libpin_id_start = ecc_placeopt::NdArray<int32_t>({0, 1}, {2});
    macro_timing.flat_lib_pin_cap = ecc_placeopt::NdArray<float>({.4f}, {1});
    macro_timing.cell_id_2_arc_id_start = ecc_placeopt::NdArray<int32_t>({0, 1}, {2});
    auto macro_luts = [](std::initializer_list<float> values) {
      ecc_placeopt::MacroPlaceDBLuts family;
      family.values = ecc_placeopt::NdArray<float>(std::vector<float>(values), {1, 4});
      family.trans_table = ecc_placeopt::NdArray<float>({0.f, 1.f}, {1, 2});
      family.cap_table = ecc_placeopt::NdArray<float>({0.f, 1.f}, {1, 2});
      family.dim = ecc_placeopt::NdArray<int32_t>({2, 2}, {1, 2});
      return family;
    };
    macro_timing.f_delay = macro_luts({1.f, 2.f, 3.f, 4.f});
    macro_timing.r_delay = macro_luts({2.f, 3.f, 4.f, 5.f});
    macro_timing.f_trans = macro_luts({.5f, 1.5f, 2.5f, 3.5f});
    macro_timing.r_trans = macro_luts({1.f, 2.f, 3.f, 4.f});
    auto macro_device = build_fixed_buffer_device_values(macro_timing, "BUF_X1");
    TORCH_CHECK(std::abs(macro_device.delay - 1.9) < 1e-6 && std::abs(macro_device.output_slew - 1.15) < 1e-6,
                "MacroPlaceDBTiming fixed-device extraction mismatch");

    auto state = build_fixed_segment_count_state(topology, 2, device, 0.0, torch::kFloat64);
    {
      torch::NoGradGuard guard;
      state.z.index_put_({0}, 1.2);
    }
    SegmentCountCommitContext projection;
    projection.topology = &topology;
    projection.state = &state;
    projection.net_names = {"data"};
    projection.pin_names = {"drv", "sink1", "sink2"};
    projection.fixed_buffer_master = "BUF_X1";
    projection.min_z_to_insert = .5;
    auto request = build_segment_count_commit_request(projection, 7, "test_projection", true);
    TORCH_CHECK(request.actions.size() == 1, "segment-count projection action count mismatch");
    TORCH_CHECK(request.actions[0].x && *request.actions[0].x == 5 && request.actions[0].y && *request.actions[0].y == 0,
                "segment-count projection coordinate mismatch");
    TORCH_CHECK(request.actions[0].load_pin_names == std::vector<std::string>({"sink1", "sink2"}),
                "segment-count projection downstream partition mismatch");
    TORCH_CHECK(!request.action_digest.empty() && request.commit_enabled && request.iteration == 7,
                "segment-count projection request metadata mismatch");

    // Terminal projection follows Python's x-then-y rectilinear path.  Keep
    // the rounded integer geometry fields for retention, but use raw live DBU
    // endpoints when they are available for the action coordinate.
    auto rectilinear_topology = topology;
    rectilinear_topology.segment_parent_x_dbu_real = torch::tensor({0.0, 10.0}, torch::kDouble);
    rectilinear_topology.segment_parent_y_dbu_real = torch::tensor({0.0, 10.0}, torch::kDouble);
    rectilinear_topology.segment_child_x_dbu_real = torch::tensor({10.0, 20.0}, torch::kDouble);
    rectilinear_topology.segment_child_y_dbu_real = torch::tensor({10.0, 20.0}, torch::kDouble);
    auto rectilinear_state = build_fixed_segment_count_state(rectilinear_topology, 2, device, 0.0, torch::kFloat64);
    {
      torch::NoGradGuard guard;
      rectilinear_state.z.index_put_({0}, 1.0);
    }
    projection.topology = &rectilinear_topology;
    projection.state = &rectilinear_state;
    auto rectilinear_request = build_segment_count_commit_request(projection, 8, "test_rectilinear_projection", true);
    TORCH_CHECK(rectilinear_request.actions.size() == 1
                    && rectilinear_request.actions[0].x && *rectilinear_request.actions[0].x == 10
                    && rectilinear_request.actions[0].y && *rectilinear_request.actions[0].y == 0,
                "segment-count projection did not follow Python rectilinear spacing");
    // Rounding the endpoints first would place this midpoint at (11, 0).
    // Terminal projection rounds only the final point on the live path.
    rectilinear_topology.segment_parent_x_dbu_real = torch::tensor({.4, 10.0}, torch::kDouble);
    rectilinear_topology.segment_parent_y_dbu_real = torch::tensor({.4, 10.0}, torch::kDouble);
    rectilinear_topology.segment_child_x_dbu_real = torch::tensor({10.6, 20.0}, torch::kDouble);
    rectilinear_topology.segment_child_y_dbu_real = torch::tensor({11.4, 20.0}, torch::kDouble);
    auto fractional_request = build_segment_count_commit_request(projection, 8, "test_fractional_projection", true);
    TORCH_CHECK(fractional_request.actions.size() == 1
                    && *fractional_request.actions[0].x == 11 && *fractional_request.actions[0].y == 1,
                "segment-count terminal projection rounded endpoints before the insertion point");
    projection.topology = &topology;
    projection.state = &state;
    auto retained_topology = topology;
    auto retained_state = build_fixed_segment_count_state(retained_topology, 2, device, 0.0, torch::kFloat64);
    TORCH_CHECK(transfer_segment_count_state(topology, state, retained_topology, retained_state) == 2,
                "segment-count retention did not match stable identities");
    TORCH_CHECK(retained_state.z.equal(state.z), "segment-count retention changed the projected counts");

    // A live Flute refresh can assign new transient ids to the same Steiner
    // endpoints.  DBU segment geometry is the frozen-net fallback identity.
    auto geometry_topology = topology;
    geometry_topology.segment_parent_node_id = topology.segment_parent_node_id + 1000;
    geometry_topology.segment_child_node_id = topology.segment_child_node_id + 2000;
    auto geometry_state = build_fixed_segment_count_state(geometry_topology, 2, device, 0.0, torch::kFloat64);
    TORCH_CHECK(transfer_segment_count_state(topology, state, geometry_topology, geometry_state) == 2,
                "segment-count retention did not use DBU geometry after node-id refresh");
    TORCH_CHECK(geometry_state.z.equal(state.z), "geometry retention changed the projected counts");
    auto pin_net = torch::zeros({5}, torch::kLong);
    pin_net.index_put_({0}, 0);
    pin_net.index_put_({1}, 0);
    pin_net.index_put_({2}, 0);
    auto state_pin = torch::tensor({0, 1, 2}, torch::kLong);
    SegmentCountTimingProvider provider(std::move(topology), state, state_pin, pin_net);
    auto forward = provider.forward(torch::tensor({1.5}, torch::kFloat64), torch::tensor({.2}, torch::kFloat64));
    TORCH_CHECK(forward.sink_pin_id.equal(torch::tensor({1, 2}, torch::kLong)), "sink pins were not retained");
    auto objective = forward.sink_arrival.sum() + forward.sink_slew.sum();
    auto gradient = torch::autograd::grad({objective}, {state.z})[0];
    TORCH_CHECK(torch::isfinite(gradient).all().item<bool>() && gradient.abs().sum().item<double>() > 0.0,
                "live-built segment state has no finite z gradient");

    // PO-PHYSYN-01: dont_touch and bidirectional INOUT / multi-driver nets must be excluded
    // by both build_candidate_set and build_segment_count_topology.
    {
      auto dt_inputs = fixture.inputs();
      const std::vector<std::string> dt_names{"data"};
      dt_inputs.dont_touch_net_names = &dt_names;
      const auto dt_cands = build_candidate_set(dt_inputs);
      const auto dt_topo = build_segment_count_topology(dt_inputs, 2, arrival, slew);
      TORCH_CHECK(dt_cands.nets.empty() && dt_topo.net_ids.numel() == 0,
                  "PO-PHYSYN-01: dont_touch_net_names must exclude protected nets");

      auto inout_inputs = fixture.inputs();
      const std::vector<std::string> pin_dirs{"OUTPUT", "INOUT", "INPUT", "OUTPUT", "INPUT"};
      inout_inputs.pin_direct = &pin_dirs;
      const auto io_cands = build_candidate_set(inout_inputs);
      const auto io_topo = build_segment_count_topology(inout_inputs, 2, arrival, slew);
      TORCH_CHECK(io_cands.nets.empty() && io_topo.net_ids.numel() == 0,
                  "PO-PHYSYN-01: bidirectional INOUT nets must be excluded from buffering");

      auto multidrv_inputs = fixture.inputs();
      const std::vector<std::string> multi_dirs{"OUTPUT", "OUTPUT", "INPUT", "OUTPUT", "INPUT"};
      multidrv_inputs.pin_direct = &multi_dirs;
      const auto md_cands = build_candidate_set(multidrv_inputs);
      const auto md_topo = build_segment_count_topology(multidrv_inputs, 2, arrival, slew);
      TORCH_CHECK(md_cands.nets.empty() && md_topo.net_ids.numel() == 0,
                  "PO-PHYSYN-01: multi-driver nets must be excluded from buffering");
    }

    // PO-PHYSYN-04: legal_buffer_cells must NEVER fall back to index 0 when buffer_main_type_index < 0,
    // and must reject inverting cells (sense == -1) even when named explicitly.
    {
      python_interface::PlaceDBTiming no_buf_timing;
      no_buf_timing.flat_libcell_names = {"INV_X1"};
      no_buf_timing.flat_libcell_info = {{"INV_X1", 0, 1, 0}};
      no_buf_timing.buffer_main_type_index = -1;
      no_buf_timing.cell_id_2_libpin_id_start = {0, 2};
      no_buf_timing.flat_lib_pin_cap = {.4, 0.0};
      no_buf_timing.cell_id_2_arc_id_start = {0, 1};
      no_buf_timing.flat_libarc_info = {{"A", "Y", 0, 0, -1, 0}};
      no_buf_timing.f_delay_luts = {lut({1., 2., 3., 4.})};
      no_buf_timing.r_delay_luts = {lut({2., 3., 4., 5.})};
      no_buf_timing.f_trans_luts = {lut({.5, 1.5, 2.5, 3.5})};
      no_buf_timing.r_trans_luts = {lut({1., 2., 3., 4.})};

      bool threw_auto = false;
      try {
        (void)build_fixed_buffer_device_values(no_buf_timing, "auto");
      } catch (const std::invalid_argument&) {
        threw_auto = true;
      }
      TORCH_CHECK(threw_auto, "PO-PHYSYN-04: PlaceDBTiming auto discovery must throw instead of index-0 fallback");

      bool threw_inv = false;
      try {
        (void)build_fixed_buffer_device_values(no_buf_timing, "INV_X1");
      } catch (const std::invalid_argument&) {
        threw_inv = true;
      }
      TORCH_CHECK(threw_inv, "PO-PHYSYN-04: PlaceDBTiming explicit inverter master must be rejected");

      ecc_placeopt::MacroPlaceDBTiming no_buf_macro;
      no_buf_macro.flat_libcell_names = {"INV_X1"};
      no_buf_macro.flat_libcell_info = ecc_placeopt::NdArray<float>({0.f, 0.f, 1.f, 0.f}, {1, 4});
      no_buf_macro.buffer_main_type_index = -1;
      no_buf_macro.cell_id_2_libpin_id_start = ecc_placeopt::NdArray<int32_t>({0, 2}, {2});
      no_buf_macro.flat_lib_pin_cap = ecc_placeopt::NdArray<float>({.4f, 0.f}, {2});
      no_buf_macro.cell_id_2_arc_id_start = ecc_placeopt::NdArray<int32_t>({0, 1}, {2});
      no_buf_macro.flat_libarc_info = ecc_placeopt::NdArray<int32_t>({0, 1, 0, 0, -1, 0}, {1, 6});
      no_buf_macro.f_delay = macro_luts({1.f, 2.f, 3.f, 4.f});
      no_buf_macro.r_delay = macro_luts({2.f, 3.f, 4.f, 5.f});
      no_buf_macro.f_trans = macro_luts({.5f, 1.5f, 2.5f, 3.5f});
      no_buf_macro.r_trans = macro_luts({1.f, 2.f, 3.f, 4.f});

      bool macro_threw_auto = false;
      try {
        (void)build_fixed_buffer_device_values(no_buf_macro, "");
      } catch (const std::invalid_argument&) {
        macro_threw_auto = true;
      }
      TORCH_CHECK(macro_threw_auto, "PO-PHYSYN-04: MacroPlaceDBTiming auto discovery must throw instead of index-0 fallback");

      bool macro_threw_inv = false;
      try {
        (void)build_fixed_buffer_device_values(no_buf_macro, "INV_X1");
      } catch (const std::invalid_argument&) {
        macro_threw_inv = true;
      }
      TORCH_CHECK(macro_threw_inv, "PO-PHYSYN-04: MacroPlaceDBTiming explicit inverter master must be rejected");
    }

    std::cout << "segment count topology: ok\n";
  } catch (const std::exception& error) {
    std::cerr << "segment count topology: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
