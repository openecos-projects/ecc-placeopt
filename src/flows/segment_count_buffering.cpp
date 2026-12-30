// Live PlaceObj installation boundary for the native S5B1 segment lane.

#include <ecc_placeopt/flows/segment_count_buffering.h>

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <utility>
#include <vector>

namespace ecc_placeopt::flows {
namespace {

struct InputStorage {
  std::vector<int32_t> net2driver;
  std::vector<int32_t> clock_pins;
  std::vector<int32_t> dont_touch_net_ids;
};

ops::CandidateSetInputs live_inputs(PlaceObj& model, const MacroPlaceDBTiming& timing,
                                    InputStorage& storage, const torch::Tensor& pin_capacitance,
                                    const torch::Tensor& pin_capacitance_fall) {
  auto& data = model.data_collections();
  const auto& db = model.placedb();
  TORCH_CHECK(data.buffering_timing_topology, "segment-count buffering needs a live timing topology");
  storage.net2driver = timing.net2driver_pin_map.data;
  storage.clock_pins = timing.clock_pins.data;
  storage.dont_touch_net_ids = db.bidirectional_port_net_ids();
  const auto pad_nets = db.external_pad_net_ids();
  storage.dont_touch_net_ids.insert(storage.dont_touch_net_ids.end(), pad_nets.begin(), pad_nets.end());
  std::sort(storage.dont_touch_net_ids.begin(), storage.dont_touch_net_ids.end());
  storage.dont_touch_net_ids.erase(
      std::unique(storage.dont_touch_net_ids.begin(), storage.dont_touch_net_ids.end()),
      storage.dont_touch_net_ids.end());
  const auto& live = *data.buffering_timing_topology;
  ops::CandidateSetInputs input;
  input.flat_net2pin = &db.flat_net2pin_map;
  input.flat_net2pin_start = &db.flat_net2pin_start_map;
  input.net2driver = &storage.net2driver;
  input.pin2node = &db.pin2node_map;
  input.pin2net = &db.pin2net_map;
  input.net_names = &db.net_names;
  input.clock_net_names = &db.clock_net_names;
  input.clock_pins = &storage.clock_pins;
  if (!db.pin_direct.empty()) {
    input.pin_direct = &db.pin_direct;
  } else if (db.rawdb() && !db.rawdb()->pin_direct.empty()) {
    input.pin_direct = &db.rawdb()->pin_direct;
  }
  if (!storage.dont_touch_net_ids.empty()) {
    input.dont_touch_net_ids = &storage.dont_touch_net_ids;
  }
  input.num_movable_nodes = db.num_movable_nodes();
  input.num_terminals = db.num_terminals;
  input.net_flat_topo_sort = live.net_flat_topo_sort;
  input.net_flat_topo_sort_start = live.net_flat_topo_sort_start;
  input.pin_fa = live.pin_fa;
  input.node_x = live.node_x;
  input.node_y = live.node_y;
  input.node_x_dbu = live.node_x_dbu;
  input.node_y_dbu = live.node_y_dbu;
  input.pin_capacitance = pin_capacitance.detach();
  input.pin_capacitance_fall = pin_capacitance_fall.detach();
  input.dbu = data.buffering_timing_topology_dbu;
  input.scale_factor = data.buffering_timing_topology_scale_factor;
  input.r_unit = data.buffering_timing_topology_r_unit;
  input.c_unit = data.buffering_timing_topology_c_unit;
  return input;
}

}  // namespace

SegmentCountRuntime install_segment_count_runtime(
    PlaceObj& model, const MacroPlaceDBTiming& timing, const std::string& fixed_buffer_master,
    int64_t max_repeater_count, double initial_z, const torch::Tensor& driver_arrival,
    const torch::Tensor& driver_slew) {
  return install_segment_count_runtime(model, timing, fixed_buffer_master, max_repeater_count, initial_z,
                                       driver_arrival, driver_slew, {});
}

SegmentCountRuntime install_segment_count_runtime(
    PlaceObj& model, const MacroPlaceDBTiming& timing, const std::string& fixed_buffer_master,
    int64_t max_repeater_count, double initial_z, const torch::Tensor& driver_arrival,
    const torch::Tensor& driver_slew,
    const std::vector<ops::SegmentIdentity>& retained_segments) {
  auto& data = model.data_collections();
  auto& ops_collection = model.op_collections();
  TORCH_CHECK(ops_collection.timing_propagation_op, "segment-count buffering needs TimingPropagation");
  auto& timing_op = *ops_collection.timing_propagation_op;
  TORCH_CHECK(timing_op.sparse_timing_view, "segment-count buffering needs a sparse timing view");

  auto caps = model.pin_caps_op(data.sizing.inst_libcell_offset, data);
  InputStorage storage;
  auto inputs = live_inputs(model, timing, storage, caps[1], caps[2]);
  // In the production fast loop TimingPropagation deliberately drops the
  // detached full arrays (`pin_rtran`/`pin_rAAT`) after publishing its state.
  // The sparse Route-B provider still needs the current physical driver slew
  // values for each live net.  Prefer the live snapshots retained by
  // `store_forward_state`; explicit values supplied by a caller remain the
  // highest-priority override.  Arrival defaults intentionally retain the
  // sparse timing contract (zero when the detached AAT array is absent).
  const auto& live_driver_slew = timing_op.pin_rtran_live.defined()
      ? timing_op.pin_rtran_live : timing_op.pin_rtran;
  const auto& live_driver_fall_slew = timing_op.pin_ftran_live.defined()
      ? timing_op.pin_ftran_live : timing_op.pin_ftran;
  auto topology = ops::build_segment_count_topology(
      inputs, max_repeater_count,
      driver_arrival.defined() ? driver_arrival : timing_op.pin_rAAT,
      driver_slew.defined() ? driver_slew : live_driver_slew,
      0.0, 0.0, retained_segments, timing_op.pin_fAAT, live_driver_fall_slew, true);
  topology.topology_generation = ops_collection.steiner_topo_op->topology_generation;
  auto device = ops::build_fixed_buffer_device_values(timing, fixed_buffer_master);
  auto state = ops::build_fixed_segment_count_state(topology, max_repeater_count, device,
                                                    initial_z, caps[1].scalar_type());
  state = state.to(timing_op.device);
  state.z = state.z.detach().requires_grad_(true);
  auto state_pin = timing_op.sparse_timing_view->state_pin.to(torch::kCPU);
  auto pin_net = timing_op.pin_net.to(torch::kCPU);
  auto provider = std::make_shared<ops::SegmentCountTimingProvider>(
      topology, state, state_pin, pin_net,
      timing_op.timing_aggregation_mode == "smooth", timing_op.timing_aggregation_tau_ps);
  timing_op.candidate_timing_provider = provider;
  SegmentCountRuntime runtime{std::move(topology), std::move(state), std::move(provider)};
  runtime.net_names = model.placedb().net_names;
  TORCH_CHECK(model.placedb().rawdb(), "segment-count buffering needs the ECC PlaceDB name snapshot");
  runtime.pin_names = model.placedb().rawdb()->pin_names;
  runtime.fixed_buffer_master = fixed_buffer_master;
  const auto cell = device.cell_id;
  TORCH_CHECK(cell >= 0 && cell < static_cast<int64_t>(timing.flat_libcell_width.data.size())
                  && cell < static_cast<int64_t>(timing.flat_libcell_height.data.size()),
              "segment-count buffering fixed master has no cell dimensions");
  runtime.virtual_buffer_width = static_cast<double>(timing.flat_libcell_width.data[cell])
                                 + total_cell_padding_width(model.placedb().cell_padding_x,
                                                            is_single_side_cell_padding(model.cfg()));
  runtime.virtual_buffer_height = static_cast<double>(timing.flat_libcell_height.data[cell]);
  TORCH_CHECK(std::isfinite(runtime.virtual_buffer_width) && std::isfinite(runtime.virtual_buffer_height)
                  && runtime.virtual_buffer_width > 0.0 && runtime.virtual_buffer_height > 0.0,
              "segment-count buffering fixed master dimensions must be finite and positive");
  return runtime;
}

}  // namespace ecc_placeopt::flows
