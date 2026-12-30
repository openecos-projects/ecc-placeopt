// Live PlaceObj installation boundary for the native P7 candidate lane.

#include <ecc_placeopt/flows/candidate_buffering.h>

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <vector>

namespace ecc_placeopt::flows {

namespace {

struct CandidateInputStorage {
  std::vector<int32_t> net2driver;
  std::vector<int32_t> clock_pins;
  std::vector<int32_t> dont_touch_net_ids;
};

ops::CandidateSetInputs candidate_set_inputs(
    PlaceObj& model, const python_interface::PlaceDBTiming& timing,
    CandidateInputStorage& storage, const torch::Tensor& pin_capacitance) {
  auto& data = model.data_collections();
  const auto& db = model.placedb();
  TORCH_CHECK(data.buffering_timing_topology, "candidate buffering needs a live timing topology");
  TORCH_CHECK(model.placedb().rawdb(), "candidate buffering needs the ECC PlaceDB name snapshot");
  const auto& live = *data.buffering_timing_topology;
  storage.net2driver.assign(timing.net2driver_pin_map.begin(), timing.net2driver_pin_map.end());
  storage.clock_pins.assign(timing.clock_pins.begin(), timing.clock_pins.end());
  storage.dont_touch_net_ids = db.bidirectional_port_net_ids();
  const auto pad_nets = db.external_pad_net_ids();
  storage.dont_touch_net_ids.insert(storage.dont_touch_net_ids.end(), pad_nets.begin(), pad_nets.end());
  std::sort(storage.dont_touch_net_ids.begin(), storage.dont_touch_net_ids.end());
  storage.dont_touch_net_ids.erase(
      std::unique(storage.dont_touch_net_ids.begin(), storage.dont_touch_net_ids.end()),
      storage.dont_touch_net_ids.end());
  const auto* rawdb = db.rawdb();
  ops::CandidateSetInputs input;
  input.flat_net2pin = &db.flat_net2pin_map;
  input.flat_net2pin_start = &db.flat_net2pin_start_map;
  input.net2driver = &storage.net2driver;
  input.pin2node = &db.pin2node_map;
  input.pin2net = &db.pin2net_map;
  input.net_names = &db.net_names;
  input.pin_names = &rawdb->pin_names;
  input.clock_net_names = &db.clock_net_names;
  input.clock_pins = &storage.clock_pins;
  input.pin_direct = !db.pin_direct.empty() ? &db.pin_direct : &rawdb->pin_direct;
  if (!storage.dont_touch_net_ids.empty()) {
    input.dont_touch_net_ids = &storage.dont_touch_net_ids;
  }
  input.num_movable_nodes = db.num_movable_nodes();
  input.num_terminals = db.num_terminals;
  input.net_flat_topo_sort = live.net_flat_topo_sort;
  input.net_flat_topo_sort_start = live.net_flat_topo_sort_start;
  input.pin_fa = live.pin_fa;
  // The frozen topology owns identities, not pin coordinates after sizing.
  // Match candidate_state_refresh._refresh_candidate_records_native: use
  // current pin offsets/positions, then round each original DBU endpoint.
  {
    torch::NoGradGuard no_grad;
    TORCH_CHECK(data.pos.defined(), "candidate geometry needs the live placement");
    const auto geometry = model.timing_geometry_for_pos(data.pos);
    input.node_x = geometry.new_x.detach().cpu();
    input.node_y = geometry.new_y.detach().cpu();
    const double scale = model.cfg().geometry.scale_factor != 0.0 ? model.cfg().geometry.scale_factor : 1.0;
    const auto& shift = model.cfg().geometry.shift_factor;
    input.node_x_dbu = (input.node_x.to(torch::kFloat64) / scale + shift[0]).round();
    input.node_y_dbu = (input.node_y.to(torch::kFloat64) / scale + shift[1]).round();
  }
  input.pin_capacitance = pin_capacitance.detach();
  input.dbu = data.buffering_timing_topology_dbu;
  input.scale_factor = data.buffering_timing_topology_scale_factor;
  input.r_unit = data.buffering_timing_topology_r_unit;
  input.c_unit = data.buffering_timing_topology_c_unit;
  input.topology_generation = model.op_collections().steiner_topo_op->topology_generation;
  input.max_candidates_per_segment = model.cfg().discrete.buffering_max_repeaters_per_segment;
  input.candidate_site_policy = model.cfg().discrete.buffering_candidate_policy;
  return input;
}

void install_provider_and_runner(CandidateBufferRuntime& runtime, PlaceObj& model, bool timing_active_only = true) {
  auto& timing_op = *model.op_collections().timing_propagation_op;
  TORCH_CHECK(timing_op.sparse_timing_view, "candidate buffering needs a sparse timing view");
  auto state_pin = timing_op.sparse_timing_view->state_pin.to(torch::kCPU);
  auto provider = std::make_shared<ops::CandidateTimingProvider>(
      runtime.candidates.packed, runtime.state, runtime.drive_library, state_pin,
      timing_op.pin_net.to(torch::kCPU));
  provider->set_timing_active_only(timing_active_only);
  timing_op.candidate_timing_provider = provider;
  auto runner = std::make_shared<ops::CandidateBufferRunner>(
      provider, runtime.state, runtime.candidates.candidate_net_index.cpu(),
      runtime.candidates.packed.net_ids.cpu(),
      torch::arange(static_cast<int64_t>(runtime.candidates.candidates.size()),
                    torch::TensorOptions().dtype(torch::kLong)));
  runtime.provider = std::move(provider);
  runtime.runner = std::move(runner);
}

ops::BufferDriveLibrary build_drive_library_from_params(
    PlaceObj& model, const python_interface::PlaceDBTiming& timing) {
  const auto& cfg = model.cfg();
  const auto mode = cfg.discrete.buffering_candidate_drive_type_mode;
  if (mode == CandidateDriveTypeMode::FastBuffers) {
    TORCH_CHECK(model.placedb().rawdb(), "fast_buffers requires the ECC PlaceDB geometry snapshot");
    return ops::build_fast_buffer_drive_library(
        *model.placedb().rawdb(), timing, model.placedb().r_unit, model.placedb().c_unit);
  }
  if (mode == CandidateDriveTypeMode::FourStrengthTable) {
    const auto table = std::filesystem::path(cfg.discrete.buffering_candidate_drive_strength_table);
    return ops::build_drive_library(timing, table);
  }
  throw std::invalid_argument(std::string("unsupported buffering_candidate_drive_type_mode for native runtime: ") + to_string(mode));
}

CandidateBufferRuntime install_runtime_with_library(
    PlaceObj& model, const python_interface::PlaceDBTiming& timing, ops::BufferDriveLibrary library) {
  auto& data = model.data_collections();
  TORCH_CHECK(data.buffering_timing_topology, "candidate buffering needs a live timing topology");
  TORCH_CHECK(model.op_collections().timing_propagation_op,
              "candidate buffering needs TimingPropagation");
  TORCH_CHECK(model.op_collections().timing_propagation_op->sparse_timing_view,
              "candidate buffering needs a sparse timing view");
  TORCH_CHECK(model.placedb().rawdb(), "candidate buffering needs the ECC PlaceDB name snapshot");

  auto caps = model.pin_caps_op(data.sizing.inst_libcell_offset, data);
  CandidateInputStorage storage;
  auto input = candidate_set_inputs(model, timing, storage, caps[1]);
  auto candidates = ops::build_candidate_set(input);
  auto options = caps[1].options().device(model.op_collections().timing_propagation_op->device).requires_grad(true);
  auto activation = torch::zeros({static_cast<int64_t>(candidates.candidates.size()),
                                  static_cast<int64_t>(library.drives.size())}, options);
  ops::BufferState state{activation};
  return CandidateBufferRuntime{std::move(candidates), std::move(library), std::move(state), {}, {}};
}

}  // namespace

void install_candidate_provider_and_runner(CandidateBufferRuntime& runtime, PlaceObj& model, bool timing_active_only) {
  runtime.provider.reset();
  runtime.runner.reset();
  install_provider_and_runner(runtime, model, timing_active_only);
}

std::pair<double, double> candidate_objective_electrical_metrics(
    const TimingObjectiveTerms& objective_terms, std::optional<double> report_slew,
    std::optional<double> report_cap) {
  const auto metric = [](const std::optional<double>& value, std::optional<double> fallback) {
    if (value.has_value()) return *value;
    return fallback.value_or(std::numeric_limits<double>::quiet_NaN());
  };
  return {
      metric(objective_terms.raw_slew_ns(), report_slew),
      metric(objective_terms.raw_cap_pf(), report_cap),
  };
}

CandidateBufferRuntime install_candidate_buffer_runtime(
    PlaceObj& model, const python_interface::PlaceDBTiming& timing,
    const std::filesystem::path& drive_strength_table) {
  auto library = ops::build_drive_library(timing, drive_strength_table);
  return install_runtime_with_library(model, timing, std::move(library));
}

CandidateBufferRuntime install_candidate_buffer_runtime_from_params(
    PlaceObj& model, const python_interface::PlaceDBTiming& timing) {
  auto library = build_drive_library_from_params(model, timing);
  return install_runtime_with_library(model, timing, std::move(library));
}

void activate_candidate_buffer_runtime(CandidateBufferRuntime& runtime, PlaceObj& model) {
  TORCH_CHECK(!runtime.provider && !runtime.runner,
              "candidate buffering runtime is already active");
  install_provider_and_runner(runtime, model);
}

void refresh_candidate_buffer_runtime(
    CandidateBufferRuntime& runtime, PlaceObj& model,
    const python_interface::PlaceDBTiming& timing,
    const std::filesystem::path& drive_strength_table) {
  auto& data = model.data_collections();
  TORCH_CHECK(model.op_collections().timing_propagation_op,
              "candidate buffering needs TimingPropagation");
  auto caps = model.pin_caps_op(data.sizing.inst_libcell_offset, data);
  CandidateInputStorage storage;
  auto input = candidate_set_inputs(model, timing, storage, caps[1]);
  auto retained = std::move(runtime.candidates);
  const auto previous = runtime.state.activation.detach().clone();
  ops::refresh_candidate_set(retained, input);
  TORCH_CHECK(previous.sizes() == torch::IntArrayRef({static_cast<int64_t>(retained.candidates.size()),
                                                       runtime.state.activation.size(1)}),
              "candidate refresh changed the retained activation shape");
  auto activation = torch::zeros({static_cast<int64_t>(retained.candidates.size()),
                                  runtime.state.activation.size(1)},
                                 caps[1].options().device(model.op_collections().timing_propagation_op->device).requires_grad(true));
  {
    torch::NoGradGuard guard;
    activation.copy_(previous);
  }
  runtime.candidates = std::move(retained);
  runtime.state = ops::BufferState{std::move(activation)};
  (void)drive_strength_table;  // the retained library is immutable across sizing
  if (runtime.provider || runtime.runner) {
    runtime.provider.reset();
    runtime.runner.reset();
    install_provider_and_runner(runtime, model);
  }
}

}  // namespace ecc_placeopt::flows
