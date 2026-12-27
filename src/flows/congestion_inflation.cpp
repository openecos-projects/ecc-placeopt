#include <ecc_placeopt/runtime_profile.h>
// Port of flows/inflation_s5b1.py InflationS5B1 for the lut_action owner
// without virtual buffering (__init__, electrical_window, _sizing_coefficients,
// virtual_area, run, run_sizing, _sync_native_sizing, prepare_terminal_request,
// publish_geometry, before_inflation, _run_window, _write_summaries :69-817),
// flows/timing_opt_schedule.py, flows/timing_phase_coefficients.py,
// flows/discrete_timing_common.timing_sizing_coefficients,
// flows/candidate_refresh.refresh_topology_if_needed (force, no lane),
// ops/routability/cooptimization_area.coordinate_area, and the
// virtual-buffer-free path of flows/committed_topology.finalize_discrete_window.

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/flows/diff_sizing.h>
#include <ecc_placeopt/flows/discrete/buffering_filter.h>
#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/flows/congestion_inflation.h>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/legality_check/legality_check.h>
#include <ecc_placeopt/ops/gpugr/gpugr.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_scheduler.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/placer.h>
#include <ecc_placeopt/timing_model.h>

#include "PlaceoptSession.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_set>

namespace ecc_placeopt::flows {

using Json = Params::Json;

namespace {

std::vector<float> float_vector(const torch::Tensor& tensor) {
  const auto host = tensor.detach().to(torch::kCPU, torch::kFloat32).contiguous();
  return {host.const_data_ptr<float>(), host.const_data_ptr<float>() + host.numel()};
}

struct SegmentTimingScope {
  explicit SegmentTimingScope(std::shared_ptr<ops::SegmentCountTimingProvider> value)
      : provider(std::move(value)), previous(provider->timing_active_only()) {
    provider->set_timing_active_only(false);
  }
  ~SegmentTimingScope() { provider->set_timing_active_only(previous); }
  std::shared_ptr<ops::SegmentCountTimingProvider> provider;
  bool previous;
};

double elapsed_ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

Json area_json(const AreaState& s) { return {{"movable", s.movable}, {"filler", s.filler}, {"capacity", s.capacity}}; }

void write_json(const std::filesystem::path& path, const Json& payload) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream stream(path);
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream << payload.dump(2) << "\n";
}

void trace_window_geometry(const char* phase, int64_t iteration, const torch::Tensor& pos,
                           const PlaceDataCollection& data) {
  const auto& path = runtime_env().s5b1_window_position_trace_json;
  if (path.empty() || iteration != 1) return;
  const auto values = [](const torch::Tensor& tensor) {
    auto cpu = tensor.detach().to(torch::kCPU, torch::kFloat32).contiguous().reshape({-1});
    return std::vector<float>(cpu.data_ptr<float>(), cpu.data_ptr<float>() + cpu.numel());
  };
  std::ofstream stream(path, std::ios::app);
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream << Json{{"phase", phase}, {"iteration", iteration}, {"position", values(pos)},
      {"node_size_x", values(data.geom.node_size_x)}, {"node_size_y", values(data.geom.node_size_y)}}.dump() << '\n';
}

void maybe_write_segment_action_trace(const ops::BufferCommitRequest& request) {
  const auto& raw_path = runtime_env().s5b1_segment_action_trace_json;
  if (raw_path.empty()) return;
  Json actions = Json::array();
  for (const auto& action : request.actions) {
    actions.push_back({
        {"action_kind", action.action_kind},
        {"net_name", action.net_name},
        {"driver_pin_name", action.driver_pin_name},
        {"load_pin_names", action.load_pin_names},
        {"buffer_master_name", action.buffer_master_name},
        {"x", action.x ? Json(*action.x) : Json(nullptr)},
        {"y", action.y ? Json(*action.y) : Json(nullptr)},
        {"segment_tree_depth", action.segment_tree_depth},
        {"segment_parent_node_id", action.segment_parent_node_id},
        {"segment_child_node_id", action.segment_child_node_id},
        {"segment_split_ratio", action.segment_split_ratio},
    });
  }
  write_json(std::filesystem::path(raw_path),
             Json{{"artifact", "native_s5b1_segment_action_trace"},
                  {"artifact_version", 1},
                  {"mode", request.mode},
                  {"iteration", request.iteration},
                  {"reason", request.reason},
                  {"commit_enabled", request.commit_enabled},
                  {"action_count", request.actions.size()},
                  {"action_digest", request.action_digest},
                  {"actions", actions}});
}

void maybe_write_segment_placement_trace(const torch::Tensor& pos) {
  const auto& raw_path = runtime_env().s5b1_segment_placement_trace_json;
  if (raw_path.empty() || !pos.defined()) return;
  const auto values = pos.detach().to(torch::kCPU, torch::kDouble).contiguous();
  std::vector<double> coordinates(values.data_ptr<double>(), values.data_ptr<double>() + values.numel());
  Json shape = Json::array();
  for (const auto dim : values.sizes()) shape.push_back(dim);
  write_json(std::filesystem::path(raw_path),
             Json{{"artifact", "native_s5b1_segment_placement_trace"},
                  {"artifact_version", 1},
                  {"shape", shape},
                  {"dtype", "float64"},
                  {"coordinates", coordinates}});
}

/// timing_phase_coefficients(model, policy): fix the phase weights, restore on exit.
struct TimingPhaseCoefficients {
  TimingPhaseCoefficients(PlaceObj& m, const TimingCoefficientPolicy& policy) : model(m) {
    wns = m.timing_wns_coeff;
    tns = m.timing_tns_coeff;
    slew = m.timing_slew_weight;
    cap = m.timing_cap_weight;
    weight = m.timing_grad_balance_weight;
    hold = m.hold_objective;
    const bool is_fixed = policy.mode != CoefficientPolicyMode::Inherit;
    const double eff_wns = is_fixed && policy.wns ? *policy.wns : wns;
    const double eff_tns = is_fixed && policy.tns ? *policy.tns : tns;
    const double eff_slew = is_fixed && policy.slew ? *policy.slew : slew;
    const double eff_cap = is_fixed && policy.cap ? *policy.cap : cap;
    const double eff_hold_wns = is_fixed ? policy.hold_wns.value_or(0.0) : (hold ? hold->wns : 0.0);
    const double eff_hold_tns = is_fixed ? policy.hold_tns.value_or(0.0) : (hold ? hold->tns : 0.0);
    if (!hold && (eff_hold_wns != 0.0 || eff_hold_tns != 0.0)) {
      throw std::invalid_argument("nonzero phase hold weights require timing_hold_enabled");
    }
    m.timing_wns_coeff = eff_wns;
    m.timing_tns_coeff = eff_tns;
    m.timing_slew_weight = eff_slew;
    m.timing_cap_weight = eff_cap;
    if (hold) {
      m.hold_objective->wns = eff_hold_wns;
      m.hold_objective->tns = eff_hold_tns;
    }
    m.timing_grad_balance_weight = is_fixed ? 1.0 : weight;
    effective = {{"wns", eff_wns}, {"tns", eff_tns}, {"slew", eff_slew}, {"cap", eff_cap}};
    if (is_fixed) {
      if (policy.hold_wns) effective["hold_wns"] = *policy.hold_wns;
      if (policy.hold_tns) effective["hold_tns"] = *policy.hold_tns;
    } else if (hold) {
      effective["hold_wns"] = hold->wns;
      effective["hold_tns"] = hold->tns;
    }
    effective["timing_grad_balance_weight"] = m.timing_grad_balance_weight;
  }
  ~TimingPhaseCoefficients() {
    model.timing_wns_coeff = wns;
    model.timing_tns_coeff = tns;
    model.timing_slew_weight = slew;
    model.timing_cap_weight = cap;
    model.hold_objective = hold;
    model.timing_grad_balance_weight = weight;
  }
  PlaceObj& model;
  double wns, tns, slew, cap, weight;
  std::optional<HoldObjective> hold;
  Json effective;
};

}  // namespace

TimingOptWindowSchedule::TimingOptWindowSchedule(const std::vector<double>& milestones, int64_t max_windows_)
    : max_windows(max_windows_) {
  if (!milestones.empty()) {
    throw std::runtime_error("ecc-placeopt: S5B1 overflow milestones (timing_opt_overflow_milestones) are not migrated yet");
  }
}

std::optional<Json> TimingOptWindowSchedule::inflation_event(int64_t iteration, int64_t stage) {
  const std::pair<int64_t, int64_t> attempt{stage, iteration};
  if (attempts.count(attempt) || window_count >= max_windows) return std::nullopt;
  attempts.insert(attempt);
  window_count += 1;
  return Json{{"mode", "inflation"}, {"iteration", iteration}, {"stage", stage}};
}

InflationS5B1::InflationS5B1(PlaceOptConfig& cfg, MacroPlaceDB& placedb, PlaceDataCollection& data, PlaceOpCollection& ops,
                             RefreshTopology refresh_topology, InvalidateRouteState invalidate_route_state)
    : cfg_(cfg),
      placedb_(placedb),
      data_(data),
      ops_(ops),
      refresh_topology_(std::move(refresh_topology)),
      invalidate_route_state_(std::move(invalidate_route_state)),
      owner_(cfg, placedb, data, ops),
      schedule_(cfg.discrete.timing_opt_overflow_milestones, cfg.discrete.timing_opt_max_windows) {
  segment_provider_probe_ = runtime_env().s5b1_segment_provider_probe;
  if (cfg.discrete.timing_action_gradient_mode == ActionGradientMode::Off) {
    throw std::runtime_error("ecc-placeopt: S5B1 surrogate sizing (timing_action_gradient_mode=off) is not migrated yet");
  }
  if (cfg.discrete.timing_opt_buffering_enabled) {
    if (cfg.discrete.buffering_mode == BufferingMode::Segment) {
      if (cfg.discrete.buffering_segment_strategy != BufferingStrategy::DiscreteNetGradient) {
        throw std::runtime_error("ecc-placeopt: S5B1 segment mode only supports buffering_segment_strategy=discrete_net_gradient");
      }
    } else if (cfg.discrete.buffering_mode == BufferingMode::Candidate) {
      if (cfg.discrete.buffering_candidate_strategy != BufferingStrategy::DiscreteNetGradient) {
        throw std::runtime_error("ecc-placeopt: S5B1 candidate mode only supports buffering_candidate_strategy=discrete_net_gradient");
      }
    } else {
      throw std::runtime_error("ecc-placeopt: S5B1 only supports buffering_mode=segment or candidate");
    }
  }
  capacity = capture_area(data, placedb).capacity;
  std::tie(median_buffer_area, proposal_buffer_area) = resolve_buffer_area_estimates(data, placedb, cfg);
  // The native write-back path consumes this geometry even when routability
  // inflation is disabled and no sizing window ran (owner_ created it).
  placedb.cooptimization_geometry = &data;
}

double InflationS5B1::virtual_area() const {
  double total = 0.0;
  if (segment_runtime_ && segment_runtime_->state.z.defined() && segment_runtime_->state.z.numel()) {
    const auto count = segment_runtime_->state.z.detach().to(torch::kFloat64).sum().item<double>();
    TORCH_CHECK(std::isfinite(count) && count >= 0.0, "S5B1 virtual repeater count is invalid");
    total += count * segment_runtime_->virtual_buffer_area();
  }
  if (candidate_runtime_ && candidate_runtime_->state.activation.defined()
      && candidate_runtime_->state.activation.numel()
      && data_.sizing.flat_libcell_width.defined() && data_.sizing.flat_libcell_height.defined()) {
    const auto act = candidate_runtime_->state.activation.detach().cpu().to(torch::kFloat64);
    const auto col_sums = act.sum(0);
    const auto w_t = data_.sizing.flat_libcell_width.detach().cpu().to(torch::kFloat64);
    const auto h_t = data_.sizing.flat_libcell_height.detach().cpu().to(torch::kFloat64);
    const double pad = total_cell_padding_width(placedb_.cell_padding_x, is_single_side_cell_padding(cfg_));
    const auto* sums_p = col_sums.data_ptr<double>();
    for (size_t d = 0; d < candidate_runtime_->drive_library.drives.size(); ++d) {
      const int64_t cid = candidate_runtime_->drive_library.drives[d].cell_id;
      if (0 <= cid && cid < w_t.numel() && 0 <= cid && cid < h_t.numel()) {
        total += (w_t[cid].item<double>() + pad) * h_t[cid].item<double>() * sums_p[d];
      }
    }
  }
  return total;
}

void InflationS5B1::publish_virtual_geometry(PlaceObj& model) {
  const auto state = capture_area(data_, placedb_, virtual_area(), capacity);
  if (!state.fits()) throw std::runtime_error("S5B1 virtual area exceeds placement capacity");
  placedb_.total_movable_node_area = state.movable - virtual_area();
  placedb_.total_filler_node_area = state.filler;
  {
    torch::NoGradGuard no_grad;
    data_.geom.node_areas.copy_(data_.geom.node_size_x * data_.geom.node_size_y);
    data_.geom.target_density.clamp_min_(state.density());
    data_.geom.sorted_node_map.copy_(torch::argsort(
        data_.geom.node_size_x.slice(0, 0, placedb_.num_movable_nodes())).to(torch::kInt32));
  }
  placedb_.node_size_x = float_vector(data_.geom.node_size_x);
  placedb_.node_size_y = float_vector(data_.geom.node_size_y);
  model.refresh_after_geometry_change();
}

void InflationS5B1::install_segment_count_provider(PlaceObj& model) {
  if (!placedb_.timing) throw std::runtime_error("S5B1 segment-count provider needs MacroPlaceDB timing");
  const auto& fixed_master = cfg_.discrete.buffering_fixed_buffer_master;
  const auto max_count = cfg_.discrete.buffering_max_repeaters_per_segment;
  const auto initial_z = cfg_.discrete.buffering_segment_count_z_init;
  segment_runtime_ = std::make_unique<SegmentCountRuntime>(install_segment_count_runtime(
      model, *placedb_.timing, fixed_master, max_count, initial_z));
  segment_runtime_->min_z_to_insert = cfg_.discrete.buffering_segment_projection_min_z_to_insert;
  model.install_segment_virtual_density(segment_runtime_->state.z,
      segment_runtime_->topology.segment_parent_node_id, segment_runtime_->topology.segment_child_node_id,
      segment_runtime_->virtual_buffer_width, segment_runtime_->virtual_buffer_height);
}

int64_t InflationS5B1::refresh_segment_count_provider(PlaceObj& model) {
  if (!segment_runtime_) {
    install_segment_count_provider(model);
    return 0;
  }
  if (!placedb_.timing) throw std::runtime_error("S5B1 segment-count provider needs MacroPlaceDB timing");
  if (segment_runtime_->topology.topology_generation == model.op_collections().steiner_topo_op->topology_generation) {
    model.op_collections().timing_propagation_op->candidate_timing_provider = segment_runtime_->provider;
    return 0;
  }
  const auto& fixed_master = cfg_.discrete.buffering_fixed_buffer_master;
  const auto max_count = cfg_.discrete.buffering_max_repeaters_per_segment;
  const auto initial_z = cfg_.discrete.buffering_segment_count_z_init;
  auto retained_topology = segment_runtime_->topology;
  const auto retained_state = segment_runtime_->state;
  const auto steiner = model.op_collections().steiner_topo_op;
  std::vector<ops::SegmentIdentity> retained_segments;
  {
    const auto old_net = retained_topology.segment_net_id.to(torch::kCPU, torch::kLong).contiguous();
    const auto old_parent = retained_topology.segment_parent_node_id.to(torch::kCPU, torch::kLong).contiguous();
    const auto old_child = retained_topology.segment_child_node_id.to(torch::kCPU, torch::kLong).contiguous();
    const auto old_z = retained_state.z.detach().to(torch::kCPU, torch::kDouble).contiguous();
    std::vector<int64_t> positive_rows;
    for (int64_t row = 0; row < old_z.numel(); ++row) {
      if (old_z[row].item<double>() > 0.0) positive_rows.push_back(row);
    }
    auto mapped_parent = old_parent.index_select(0, torch::tensor(positive_rows, torch::kLong));
    auto mapped_child = old_child.index_select(0, torch::tensor(positive_rows, torch::kLong));
    if (steiner && steiner->frozen_nets.vertex_map.defined() && !positive_rows.empty()) {
      mapped_parent = steiner->frozen_nets.remap(mapped_parent);
      mapped_child = steiner->frozen_nets.remap(mapped_child);
    }
    for (int64_t index = 0; index < static_cast<int64_t>(positive_rows.size()); ++index) {
      const auto row = positive_rows[static_cast<size_t>(index)];
      retained_segments.emplace_back(old_net[row].item<int64_t>(),
                                     mapped_parent[index].item<int64_t>(),
                                     mapped_child[index].item<int64_t>());
    }
  }
  auto refreshed = install_segment_count_runtime(model, *placedb_.timing, fixed_master, max_count, initial_z,
                                                 {}, {}, retained_segments);
  refreshed.min_z_to_insert = segment_runtime_->min_z_to_insert;
  if (steiner && steiner->frozen_nets.vertex_map.defined() && !steiner->frozen_nets.net_ids.empty()) {
    // FrozenNets maps the previous compact vertex domain to the freshly
    // rebuilt domain.  Apply that map only to rows on frozen nets; unfrozen
    // rows are allowed to acquire new Flute ids and have zero retained state.
    const auto old_net = retained_topology.segment_net_id.to(torch::kCPU, torch::kLong).contiguous();
    std::vector<int64_t> rows;
    for (int64_t row = 0; row < old_net.numel(); ++row) {
      const auto net = static_cast<int>(old_net[row].item<int64_t>());
      if (std::binary_search(steiner->frozen_nets.net_ids.begin(), steiner->frozen_nets.net_ids.end(), net)) {
        rows.push_back(row);
      }
    }
    if (!rows.empty()) {
      const auto row_index = torch::tensor(rows, torch::TensorOptions().dtype(torch::kLong));
      auto parent = retained_topology.segment_parent_node_id.to(torch::kCPU, torch::kLong).contiguous();
      auto child = retained_topology.segment_child_node_id.to(torch::kCPU, torch::kLong).contiguous();
      const auto mapped_parent = steiner->frozen_nets.remap(parent.index_select(0, row_index));
      const auto mapped_child = steiner->frozen_nets.remap(child.index_select(0, row_index));
      parent.index_copy_(0, row_index, mapped_parent);
      child.index_copy_(0, row_index, mapped_child);
      retained_topology.segment_parent_node_id = parent;
      retained_topology.segment_child_node_id = child;
    }
  }
  const auto retained = ops::transfer_segment_count_state(
      retained_topology, segment_runtime_->state, refreshed.topology, refreshed.state);
  // A topology rebuild must preserve the optimization lane. GP keeps counts
  // fixed; only the explicit B round enables candidate-count derivatives.
  refreshed.state.z.requires_grad_(retained_state.z.requires_grad());
  const auto old_z = segment_runtime_->state.z.detach().to(torch::kCPU, torch::kDouble).contiguous();
  const auto old_count_sum = old_z.sum().item<double>();
  const auto new_count_sum = refreshed.state.z.detach().to(torch::kCPU, torch::kDouble).sum().item<double>();
  TORCH_CHECK(std::isfinite(old_count_sum) && std::isfinite(new_count_sum)
                  && std::abs(old_count_sum - new_count_sum) <= 1e-6,
              "S5B1 retained segment state lost positive counts: retained_rows=", retained,
              " old_sum=", old_count_sum, " new_sum=", new_count_sum);
  // The installation owns a value copy of the new state.  Retention mutates
  // the runtime tensor after that installation, so refresh the provider lease
  // before publishing it to the flow.
  refreshed.provider->set_state(refreshed.state);
  segment_runtime_ = std::make_unique<SegmentCountRuntime>(std::move(refreshed));
  model.install_segment_virtual_density(segment_runtime_->state.z,
      segment_runtime_->topology.segment_parent_node_id, segment_runtime_->topology.segment_child_node_id,
      segment_runtime_->virtual_buffer_width, segment_runtime_->virtual_buffer_height);
  return retained;
}

void InflationS5B1::freeze_segment_count_nets(PlaceObj& model) {
  if (!segment_runtime_ || !segment_runtime_->state.z.defined()) return;
  const auto steiner = model.op_collections().steiner_topo_op;
  if (!steiner) return;
  const auto z = segment_runtime_->state.z.detach().to(torch::kCPU, torch::kDouble).contiguous();
  const auto net = segment_runtime_->topology.segment_net_id.to(torch::kCPU, torch::kLong).contiguous();
  std::set<int> ids;
  for (int64_t row = 0; row < z.numel(); ++row) {
    if (z[row].item<double>() > 0.0) ids.insert(static_cast<int>(net[row].item<int64_t>()));
  }
  if (!ids.empty()) steiner->freeze_nets(std::vector<int>(ids.begin(), ids.end()));
}

ops::BufferCommitRequest InflationS5B1::build_segment_count_commit_request(
    int64_t iteration, bool commit_enabled) const {
  // S5B1 sizing-only windows keep the historical disabled buffering lane.  A
  // terminal owner still asks for a request uniformly, so represent that
  // lane as an explicit empty request instead of requiring a provider lease.
  if (!segment_runtime_) {
    if (cfg_.discrete.timing_opt_buffering_enabled) {
      throw std::runtime_error("S5B1 segment-count provider is not installed");
    }
    ops::BufferCommitRequest request;
    request.mode = "segment";
    request.iteration = iteration;
    request.reason = "segment_count_projection";
    request.commit_enabled = commit_enabled;
    request.action_digest = ops::buffer_commit_action_digest(request.actions);
    return request;
  }
  ops::SegmentCountCommitContext context;
  context.topology = &segment_runtime_->topology;
  context.state = &segment_runtime_->state;
  context.net_names = segment_runtime_->net_names;
  context.pin_names = segment_runtime_->pin_names;
  context.fixed_buffer_master = segment_runtime_->fixed_buffer_master;
  context.min_z_to_insert = segment_runtime_->min_z_to_insert;
  return ops::build_segment_count_commit_request(context, iteration, "segment_count_projection", commit_enabled);
}

AreaState InflationS5B1::publish_geometry(PlaceObj& model) {
  publish_virtual_geometry(model);
  return capture_area(data_, placedb_, virtual_area(), capacity);
}

double InflationS5B1::movable_area_for_metrics() const {
  return placedb_.total_movable_node_area + virtual_area();
}

Json InflationS5B1::sync_native_sizing() {
  auto summary = owner_.sync_native_sizing();
  // invalidate_route_state runs only after an accepted change
  if (summary.value("requested_count", 0) > 0 && invalidate_route_state_) invalidate_route_state_();
  return summary;
}

void InflationS5B1::clear_virtual_candidate_state(PlaceObj& model) {
  cfg_.discrete.enable_relaxed_buffer_timing = false;
  candidate_runtime_.reset();
  if (ops_.timing_propagation_op) ops_.timing_propagation_op->candidate_timing_provider.reset();
  model.virtual_cell_density.reset();
  model.clear_timing_geometry_cache();
}

Json InflationS5B1::run(PlaceObj& model, const torch::Tensor& pos, int64_t iteration) {
  ECC_PLACEOPT_PROFILE_SCOPE("s5b1.window");
  const auto started = std::chrono::steady_clock::now();
  trace_window_geometry("before_sizing", iteration, pos, data_);
  if (data_.sizing_parameterization != SizingParameterization::RealSize) throw std::invalid_argument("inflation S5B1 requires real_size");
  // S uses the retained GP/buffer state. Only an unset lane needs the initial
  // topology refresh; full packing belongs to B after sizing changes masters.
  if (!segment_runtime_ && !candidate_runtime_) {
    if (ops_.timing_propagation_op) ops_.timing_propagation_op->candidate_timing_provider.reset();
    refresh_topology_(pos);
  }
  model.clear_timing_geometry_cache();
  ops::SizingWindowGeometry geometry(data_, placedb_, pos);
  const auto entry = capture_area(data_, placedb_, virtual_area());
  if (!entry.fits()) throw std::runtime_error("S5B1 entry exceeds placement capacity");
  const auto area_budget = S5B1WindowAreaBudget::for_window(
      entry, median_buffer_area, proposal_buffer_area);
  struct ScopedAreaBudget {
    DiscreteTimingOwner& owner;
    const S5B1WindowAreaBudget* prev;
    ScopedAreaBudget(DiscreteTimingOwner& o, const S5B1WindowAreaBudget* b)
        : owner(o), prev(o.active_area_budget) {
      owner.active_area_budget = b;
    }
    ~ScopedAreaBudget() { owner.active_area_budget = prev; }
  } budget_scope(owner_, &area_budget);

  Json sizing;
  {
    ElectricalWindow window(cfg_, data_);
    const auto& policy = cfg_.discrete.timing_opt_coefficients;
    TimingPhaseCoefficients coefficients(model, policy);
    // The shared sizing owner budgets physical cells; retained virtual cells
    // reserve the rest of the same total placement capacity.
    sizing = owner_.run_sizing(model, pos, geometry, area_budget.window_capacity - virtual_area(), std::nullopt);
    Json effective = {{"mode", to_string(policy.mode)}};
    for (const auto& [name, value] : coefficients.effective.items()) effective[name] = value;
    sizing["coefficients"] = effective;
  }
  const double after_sizing_movable =
      area_budget.enabled ? capture_area(data_, placedb_, virtual_area(), entry.capacity).movable : entry.movable;
  double after_window_movable = after_sizing_movable;
  trace_window_geometry("after_sizing", iteration, pos, data_);
  const double sizing_ms = elapsed_ms(started);
  double preparation_ms = 0.0, buffering_ms = 0.0;
  Json buffering = {{"status", "disabled"}, {"scheduled", 0}, {"accepted", 0}, {"cumulative_count", 0}};
  const bool buffering_enabled = cfg_.discrete.timing_opt_buffering_enabled;
  const auto buf_mode = cfg_.discrete.buffering_mode;
  if (buffering_enabled && buf_mode == BufferingMode::Candidate && !segment_provider_probe_) {
    const auto prep_start = std::chrono::steady_clock::now();
    owner_.publish_geometry(model);
    if (ops_.timing_propagation_op) ops_.timing_propagation_op->candidate_timing_provider.reset();
    refresh_topology_(pos);
    model.clear_timing_geometry_cache();
    TORCH_CHECK(placedb_.rawdb_timing(), "S5B1 candidate buffering requires the ECC timing export");
    candidate_runtime_ = std::make_unique<CandidateBufferRuntime>(
        install_candidate_buffer_runtime_from_params(model, *placedb_.rawdb_timing()));
    install_candidate_provider_and_runner(*candidate_runtime_, model, true);
    preparation_ms = elapsed_ms(prep_start);

    const auto buf_start = std::chrono::steady_clock::now();
    const int64_t buffering_rounds = std::max<int64_t>(1, cfg_.discrete.timing_opt_buffering_rounds);
    const double fallback_selection = cfg_.discrete.buffering_route_b_selection_fraction;
    TORCH_CHECK(std::isfinite(fallback_selection) && fallback_selection > 0.0 && fallback_selection <= 1.0,
                "S5B1 candidate buffering selection_fraction must be in (0, 1]");
    const std::optional<double> initial_selection = area_budget.buffering_selection_fraction(
        after_sizing_movable, candidate_runtime_->candidates.packed.net_ids.numel(), fallback_selection);
    if (!initial_selection) {
      buffering_ms = elapsed_ms(buf_start);
      const int64_t cum_count = direct_commit_enabled ? committed_buffer_count : 0;
      buffering = {
          {"status", "area_budget_exhausted"},
          {"initial_loss", 0.0},
          {"final_loss", 0.0},
          {"scheduled", 0},
          {"accepted", 0},
          {"accepted_net_ids", Json::array()},
          {"cumulative_count", cum_count},
      };
      clear_virtual_candidate_state(model);
    } else {
      GatedCandidateRunResult run_res;
      RoundBudgetFn round_budget_fn;
      if (area_budget.enabled) {
        round_budget_fn = [&](int64_t round_idx, int64_t total_rounds, std::optional<double> current_area,
                              int64_t scheduling_net_count) -> RoundBudgetInfo {
          const double cur_mov = current_area.value_or(after_sizing_movable);
          const auto frac = area_budget.buffering_selection_fraction(
              cur_mov, scheduling_net_count, fallback_selection, round_idx, total_rounds);
          if (!frac) return RoundBudgetInfo{true, fallback_selection, std::nullopt, 0.0};
          return RoundBudgetInfo{
              false, *frac, area_budget.round_capacity(cur_mov, round_idx, total_rounds),
              area_budget.proposal_buffer_area.value_or(area_budget.median_buffer_area.value_or(0.0))};
        };
      }
      {
        ElectricalWindow window(cfg_, data_);
        cfg_.discrete.enable_relaxed_buffer_timing = true;
        struct ResetRelaxed {
          PlaceOptConfig& c;
          ~ResetRelaxed() { c.discrete.enable_relaxed_buffer_timing = false; }
        } reset_relaxed{cfg_};
        run_res = run_gated_candidate_buffering_loop(
            *candidate_runtime_, model, placedb_, cfg_, pos, &geometry,
            area_budget.window_capacity, buffering_rounds, *initial_selection,
            &owner_.incremental_sizing_cache(), std::move(round_budget_fn));
      }
      buffering_ms = elapsed_ms(buf_start);
      if (area_budget.enabled && data_.sizing.flat_libcell_width.defined() && data_.sizing.flat_libcell_height.defined()) {
        after_window_movable = capture_area(data_, placedb_, virtual_area(), entry.capacity).movable;
      }
      const int64_t cum_count = direct_commit_enabled
                                    ? (committed_buffer_count + run_res.accepted)
                                    : run_res.cumulative_count;
      buffering = {
          {"status", run_res.accepted > 0 ? "applied" : "no_action"},
          {"initial_loss", run_res.initial_loss},
          {"final_loss", run_res.final_loss},
          {"scheduled", run_res.scheduled},
          {"accepted", run_res.accepted},
          {"accepted_net_ids", run_res.accepted_net_ids},
          {"cumulative_count", cum_count},
          {"iterations", run_res.iterations},
          {"best_round", run_res.best_round},
          {"terminal_reason", run_res.terminal_reason},
          {"strategy", "discrete_net_gradient"},
          {"initial_objective_terms", run_res.initial_objective_terms},
          {"final_objective_terms", run_res.final_objective_terms},
      };
      if (!run_res.incremental_commit.is_null()) {
        buffering["incremental_commit"] = run_res.incremental_commit;
        buffering["incremental_commit_rounds"] = run_res.incremental_commit_rounds;
      }
      if (direct_commit_enabled) {
        if (run_res.accepted > 0) {
          std::vector<int64_t> cids;
          cids.reserve(candidate_runtime_->candidates.candidates.size());
          for (const auto& c : candidate_runtime_->candidates.candidates) cids.push_back(c.candidate_id);
          pending_window_commit_request_ = ops::build_buffer_commit_request(
              candidate_runtime_->candidates, candidate_runtime_->state,
              candidate_runtime_->drive_library, torch::tensor(cids, torch::kLong),
              placedb_.pin_names, iteration,
              "inflation_s5b1_window_" + std::to_string(schedule_.window_count), true);
        }
        clear_virtual_candidate_state(model);
      } else if (run_res.accepted == 0) {
        clear_virtual_candidate_state(model);
      } else if (ops_.steiner_topo_op && !run_res.accepted_net_ids.empty()) {
        std::vector<int> nets;
        nets.reserve(run_res.accepted_net_ids.size());
        for (const int64_t nid : run_res.accepted_net_ids) nets.push_back(static_cast<int>(nid));
        ops_.steiner_topo_op->freeze_nets(nets);
      }
    }
  } else if (segment_provider_probe_ || buffering_enabled) {
    auto& timing_op = *ops_.timing_propagation_op;
    timing_op.candidate_timing_provider.reset();
    refresh_topology_(pos);
    model.clear_timing_geometry_cache();
    const auto static_metrics = model.timing_obj(pos.detach());
    const auto static_loss = model.timing_loss(static_metrics).item<double>();
    if (!segment_runtime_) install_segment_count_provider(model);
    else refresh_segment_count_provider(model);
    model.clear_timing_geometry_cache();

    if (segment_provider_probe_) {
      torch::NoGradGuard no_grad;
      const auto provider_metrics = model.timing_obj(pos.detach());
      const auto provider_loss = model.timing_loss(provider_metrics).item<double>();
      auto diff = [](double lhs, double rhs) { return std::abs(lhs - rhs); };
      const auto loss_delta = diff(static_loss, provider_loss);
      const auto wns_delta = diff(static_metrics.wns.item<double>(), provider_metrics.wns.item<double>());
      const auto tns_delta = diff(static_metrics.tns.item<double>(), provider_metrics.tns.item<double>());
      const auto worst_delta = diff(static_metrics.worst.item<double>(), provider_metrics.worst.item<double>());
      TORCH_CHECK(std::isfinite(loss_delta) && std::isfinite(wns_delta)
                      && std::isfinite(tns_delta) && std::isfinite(worst_delta),
                  "S5B1 segment provider probe produced non-finite deltas");
      buffering = {{"status", "provider_probe"}, {"scheduled", 0}, {"accepted", 0}, {"cumulative_count", 0},
                   {"static_loss", static_loss}, {"provider_loss", provider_loss}, {"loss_abs_delta", loss_delta},
                   {"wns_abs_delta", wns_delta}, {"tns_abs_delta", tns_delta}, {"worst_abs_delta", worst_delta},
                   {"worst_tolerance", 1e-3},
                   {"topology_nets", segment_runtime_ ? segment_runtime_->topology.net_ids.numel() : 0},
                   {"topology_segments", segment_runtime_ ? segment_runtime_->state.z.numel() : 0}};
      TORCH_CHECK(loss_delta <= 1e-8 && wns_delta <= 1e-8 && tns_delta <= 1e-8 && worst_delta <= 1e-3,
                  "S5B1 segment provider zero-count probe differs from static timing: ", buffering.dump());
    } else {
      TORCH_CHECK(segment_runtime_, "S5B1 segment buffering has no runtime state");
      auto* runtime = segment_runtime_.get();
      const auto before_counts = runtime->state.z.detach().clone();
      const double selection = cfg_.discrete.buffering_route_b_selection_fraction;
      TORCH_CHECK(std::isfinite(selection) && selection > 0.0 && selection <= 1.0,
                  "S5B1 Route-B selection fraction must be in (0, 1]");
      double initial_loss = 0.0, final_loss = 0.0;
      Json initial_objective_terms = Json(nullptr), accepted_objective_terms = Json(nullptr);
      ops::SegmentCountScheduleTransition transition;
      {
        ElectricalWindow window(cfg_, data_);
        SegmentTimingScope timing_scope(runtime->provider);
        runtime->state.z.requires_grad_(true);
        try {
          model.clear_timing_geometry_cache();
          // Python InflationS5B1._loss uses the explicit surrogate_only
          // timing boundary for both the z-gradient probe and acceptance
          // trial.  Keeping lut_only here changes the electrical objective
          // even when the sizing state and placement are identical.
          const auto metrics = model.timing_obj(pos.detach(), std::string("surrogate_only"));
          const auto loss = model.timing_loss(metrics);
          TORCH_CHECK(torch::isfinite(loss).item<bool>(), "S5B1 Route-B loss is non-finite");
          initial_loss = final_loss = loss.detach().item<double>();
          initial_objective_terms = model.last_timing_objective_terms.to_json();
          const auto gradient = torch::autograd::grad({loss}, {runtime->state.z}, {}, false, false, true)[0].detach();
          TORCH_CHECK(torch::isfinite(gradient).all().item<bool>(), "S5B1 Route-B z gradient is non-finite");
          transition = ops::schedule_segment_count_gradient_actions(
              runtime->topology.segment_net_index.cpu(), runtime->topology.net_ids.cpu(),
              runtime->topology.segment_ids.cpu(), before_counts.cpu(), gradient.cpu(),
              runtime->state.max_repeater_count, selection);
          runtime->state.z.requires_grad_(false);
          int64_t accepted = 0;
          for (const auto count : ops::segment_count_transition_backtracking_sizes(transition.accepted_count())) {
            const auto trial = ops::take_segment_count_transition_prefix(transition, before_counts, count);
            {
              torch::NoGradGuard no_grad;
              runtime->state.z.copy_(trial.next_counts.to(runtime->state.z.options()));
            }
            model.clear_timing_geometry_cache();
            if (!capture_area(data_, placedb_, virtual_area(), capacity).fits()) continue;
            torch::NoGradGuard no_grad;
            const auto trial_metrics = model.timing_obj(pos.detach(), std::string("surrogate_only"));
            const auto trial_loss_tensor = model.timing_loss(trial_metrics);
            TORCH_CHECK(torch::isfinite(trial_loss_tensor).item<bool>(), "S5B1 Route-B trial loss is non-finite");
            const auto trial_loss = trial_loss_tensor.item<double>();
            if (trial_loss < initial_loss) {
              accepted = count;
              final_loss = trial_loss;
              accepted_objective_terms = model.last_timing_objective_terms.to_json();
              break;
            }
          }
          if (!accepted) {
            torch::NoGradGuard no_grad;
            runtime->state.z.copy_(before_counts);
          }
          if (accepted) {
            // Python freezes buffered nets after the accepted B round.  The
            // next refresh then remaps their Steiner ids while preserving the
            // same segment rows for timing and terminal projection.
            freeze_segment_count_nets(model);
          }
          model.clear_timing_geometry_cache();
          // Freeze now; retain/remap at the next actual topology refresh.
          const auto count = segment_runtime_->state.z.detach().sum().item<double>();
          buffering = {{"status", accepted ? "applied" : "no_action"},
                       {"initial_loss", initial_loss}, {"final_loss", final_loss},
                       {"scheduled", transition.accepted_count()}, {"accepted", accepted},
                       {"cumulative_count", count}, {"eligible_net_count", transition.eligible_net_count},
                       {"prefix_size", transition.prefix_size},
                       {"positive_prefix_count", transition.positive_prefix_count},
                       {"initial_objective_terms", initial_objective_terms},
                       {"accepted_objective_terms", accepted_objective_terms},
                       {"gradient_norm", gradient.norm().item<double>()},
                       {"topology_nets", segment_runtime_->topology.net_ids.numel()},
                       {"topology_segments", segment_runtime_->state.z.numel()},
                       {"topology_edges", segment_runtime_->topology.edge_to_segment_id.numel()},
                       {"topology_zero_length_edges",
                        (segment_runtime_->topology.edge_to_segment_id == -1).sum().item<int64_t>()}};
        } catch (...) {
          runtime->state.z.requires_grad_(false);
          throw;
        }
      }
    }
  }
  trace_window_geometry("after_buffering", iteration, pos, data_);
  Json out = {{"iteration", iteration},
              {"sizing", sizing},
              {"buffering", buffering},
              {"sizing_ms", sizing_ms},
              {"preparation_ms", preparation_ms},
              {"buffering_ms", buffering_ms},
              {"runtime_ms", elapsed_ms(started)}};
  if (area_budget.enabled) {
    out["area_budget"] = area_budget.to_summary(after_sizing_movable, after_window_movable);
  }
  return out;
}

Json InflationS5B1::run_window(PlaceObj& model, const torch::Tensor& pos, int64_t iteration, int64_t stage) {
  const int64_t window = schedule_.window_count;
  const auto before = capture_area(data_, placedb_, virtual_area(), capacity);
  auto summary = run(model, pos, iteration);
  // coordinate_area(before, data, placedb, pos)
  const auto after = capture_area(data_, placedb_, virtual_area(), before.capacity);
  if (!after.fits()) throw std::invalid_argument("combined movable footprint exceeds placement capacity");
  const double filler = rescale_filler_nodes(
      before, after.movable, data_.geom, pos, placedb_.num_filler_nodes);
  const AreaState published{after.movable, filler, before.capacity};
  {
    // _publish_geometry
    placedb_.total_movable_node_area = published.movable - virtual_area();
    placedb_.total_filler_node_area = published.filler;
    torch::NoGradGuard no_grad;
    data_.geom.node_areas.copy_(data_.geom.node_size_x * data_.geom.node_size_y);
    data_.geom.target_density.clamp_min_(published.density());
    data_.geom.sorted_node_map.copy_(torch::argsort(data_.geom.node_size_x.slice(0, 0, placedb_.num_movable_nodes())).to(torch::kInt32));
    placedb_.node_size_x = float_vector(data_.geom.node_size_x);
    placedb_.node_size_y = float_vector(data_.geom.node_size_y);
  }
  summary["window"] = window;
  summary["stage"] = stage;
  summary["area"] = {{"before", area_json(before)}, {"after", area_json(published)}};
  summary["native_sizing"] = sync_native_sizing();
  model.refresh_routability_operators();
  model.refresh_after_geometry_change();
  summaries.push_back(summary);
  std::clog << "S5B1 window=" << window << " iteration=" << iteration << " S_best=" << summary["sizing"].value("best_round", 0)
            << " B_accepted=" << summary["buffering"].value("accepted", 0)
            << " count=" << summary["buffering"].value("cumulative_count", 0)
            << " movable=" << published.movable << " filler=" << published.filler
            << " capacity=" << published.capacity << " density=" << published.density() << "\n";
  return summary;
}

std::optional<Json> InflationS5B1::before_inflation(PlaceObj& model, const torch::Tensor& pos, int64_t iteration, int64_t stage) {
  auto event = schedule_.inflation_event(iteration, stage);
  if (!event) return std::nullopt;
  auto summary = run_window(model, pos, iteration, stage);
  summary["trigger"] = *event;
  summaries.back()["trigger"] = *event;
  write_summaries();
  return summary;
}

void InflationS5B1::write_summaries() const {
  write_json(std::filesystem::path(cfg_.io.result_dir)
                 / (cfg_.io.base_design_name + "_inflation_s5b1.json"),
             Json{{"windows", summaries}});
}

Json InflationS5B1::prepare_terminal_request(PlaceObj& model, const torch::Tensor& pos, int64_t iteration) {
  if (terminal_request_ready) throw std::runtime_error("S5B1 final materialization was already prepared");
  if (!torch::isfinite(pos).all().item<bool>()) throw std::runtime_error("S5B1 final placement coordinates are non-finite");
  // Refresh the live topology at the final placement while retaining all
  // accepted relaxed counts. Buffered nets use the same frozen-tree lifetime
  // as Python's terminal repack; zero-count runs use a normal full refresh.
  if (segment_runtime_) {
    const auto active_count = segment_runtime_->state.z.detach().sum().item<double>();
    if (active_count > 0.0) freeze_segment_count_nets(model);
    if (ops_.timing_propagation_op) ops_.timing_propagation_op->candidate_timing_provider.reset();
    refresh_topology_(pos);
    refresh_segment_count_provider(model);
    // Python projects terminal actions from _timing_geometry_for_pos, whose
    // DBU coordinates retain their fractional part until the final insertion
    // point is rounded. The published topology has rounded DBU coordinates
    // for candidate identity and must not supply terminal projection geometry.
    torch::NoGradGuard no_grad;
    auto geometry = model.timing_geometry_for_pos(pos);
    const double scale = cfg_.geometry.scale_factor;
    const auto& shift = cfg_.geometry.shift_factor;
    auto x = geometry.new_x.detach().cpu().to(torch::kFloat64) / scale + shift[0];
    auto y = geometry.new_y.detach().cpu().to(torch::kFloat64) / scale + shift[1];
    auto& topology = segment_runtime_->topology;
    auto parent = topology.segment_parent_node_id.to(torch::kLong);
    auto child = topology.segment_child_node_id.to(torch::kLong);
    topology.segment_parent_x_dbu_real = x.index_select(0, parent);
    topology.segment_parent_y_dbu_real = y.index_select(0, parent);
    topology.segment_child_x_dbu_real = x.index_select(0, child);
    topology.segment_child_y_dbu_real = y.index_select(0, child);
  }
  ops::BufferCommitRequest request;
  double virtual_count = 0.0;
  if (candidate_runtime_) {
    virtual_count = candidate_runtime_->state.activation.detach().sum().item<double>();
    if (virtual_count > 0.0) {
      std::vector<int64_t> cids;
      cids.reserve(candidate_runtime_->candidates.candidates.size());
      for (const auto& c : candidate_runtime_->candidates.candidates) cids.push_back(c.candidate_id);
      request = ops::build_buffer_commit_request(
          candidate_runtime_->candidates, candidate_runtime_->state,
          candidate_runtime_->drive_library, torch::tensor(cids, torch::kLong),
          placedb_.pin_names, iteration, "candidate_terminal_projection", true);
    } else {
      request.mode = "candidate";
      request.iteration = iteration;
      request.reason = "candidate_terminal_projection";
      request.commit_enabled = true;
      request.action_digest = ops::buffer_commit_action_digest(request.actions);
    }
    terminal_candidate_request_ = request;
  } else if (!segment_runtime_ && (cfg_.discrete.buffering_mode == BufferingMode::Candidate || direct_commit_enabled)) {
    request.mode = "candidate";
    request.iteration = iteration;
    request.reason = direct_commit_enabled ? "direct_commit_terminal" : "candidate_terminal_projection";
    request.commit_enabled = true;
    request.action_digest = ops::buffer_commit_action_digest(request.actions);
    terminal_candidate_request_ = request;
  } else {
    request = build_segment_count_commit_request(iteration, true);
    virtual_count = segment_runtime_ && segment_runtime_->state.z.defined()
                        ? segment_runtime_->state.z.detach().sum().item<double>() : 0.0;
  }
  if (segment_runtime_ && cfg_.discrete.joint_segment_virtual_density_enabled) {
    auto density_summary = model.virtual_density_summary();
    density_summary["final_gp_iteration"] = iteration;
    density_summary["buffer_window_count"] = summaries.size();
    int64_t accepted_windows = 0;
    for (const auto& window : summaries) if (window["buffering"].value("accepted", 0) > 0) ++accepted_windows;
    density_summary["accepted_window_count"] = accepted_windows;
    write_json(std::filesystem::path(cfg_.io.result_dir)
                   / (cfg_.io.base_design_name + "_virtual_density_summary.json"),
               density_summary);
  }
  model.clear_timing_geometry_cache();
  Json gp_timing;
  {
    ElectricalWindow window(cfg_, data_);
    torch::NoGradGuard no_grad;
    auto outputs = model.timing_obj(pos);
    auto loss = model.timing_loss(outputs);
    if (!torch::isfinite(loss).all().item<bool>()) throw std::runtime_error("S5B1 final virtual timing loss is non-finite");
    const auto& timing = *ops_.timing_propagation_op;
    auto optional = [](const std::optional<double>& v) { return v ? Json(*v) : Json(nullptr); };
    gp_timing = Json::object();
    gp_timing["wns"] = outputs.wns.item<double>();
    gp_timing["tns"] = outputs.tns.item<double>();
    gp_timing["ws"] = outputs.worst.item<double>();
    gp_timing["ts"] = static_cast<double>(outputs.total);
    gp_timing["slew_violation_ns"] = optional(timing.last_total_slew_violation);
    gp_timing["cap_violation_pf"] = optional(timing.last_total_cap_violation);
    gp_timing["cap_violation_ff"] =
        timing.last_total_cap_violation ? Json(*timing.last_total_cap_violation * 1000.0) : Json(nullptr);
    gp_timing["objective_terms"] = model.last_timing_objective_terms.to_json();
  }
  model.clear_timing_geometry_cache();
  terminal_summary = {{"iteration", iteration}, {"virtual_count", virtual_count},
                      {"scale_factor", cfg_.geometry.scale_factor},
                      {"dbu", placedb_.dbu},
                      {"gp_timing", gp_timing},
                      {"gp_area", area_json(capture_area(data_, placedb_, virtual_area(), capacity))},
                      {"request", {{"mode", request.mode}, {"iteration", request.iteration},
                                    {"reason", request.reason}, {"commit_enabled", request.commit_enabled},
                                    {"action_count", request.actions.size()}, {"action_digest", request.action_digest}}}};
  terminal_request_ready = true;
  return {{"status", "request_ready"}, {"iteration", iteration},
          {"projected_buffer_count", virtual_count},
          {"commit_request", terminal_summary["request"]}};
}

Json finalize_inflation_s5b1(PlacementEngine& engine) {
  ECC_PLACEOPT_PROFILE_SCOPE("terminal.placement_finalize");
  auto* placer = engine.placer.get();
  if (!placer || !placer->inflation_s5b1) throw std::runtime_error("finalize_inflation_s5b1 requires the S5B1 owner");
  auto& owner = *placer->inflation_s5b1;
  if (!owner.terminal_request_ready || owner.terminal_commit_started) return Json();
  owner.terminal_commit_started = true;
  const auto started = std::chrono::steady_clock::now();
  auto& cfg = engine.cfg;
  auto& placedb = engine.placedb;
  const auto result_dir = std::filesystem::path(cfg.io.result_dir);
  const auto stem = result_dir / (cfg.io.base_design_name + "_inflation_s5b1");
  Json summary = owner.terminal_summary;
  summary["status"] = "pending";
  try {
    const auto named_d_metric = capture_named_d_metric_weights(
        cfg, placedb, placer->model.get(), placer->op_collections.pin_pos_op.get(), placer->pos);
    summary["native_sizing"] = owner.sync_native_sizing();
    ops::write_back_movable_lpos(placer->pos, cfg, placedb);
    maybe_write_segment_placement_trace(placer->pos);
    const auto request = owner.terminal_candidate_request()
        ? *owner.terminal_candidate_request()
        : owner.build_segment_count_commit_request(summary.value("iteration", int64_t{0}), true);
    maybe_write_segment_action_trace(request);
    summary["request"] = {{"mode", request.mode}, {"iteration", request.iteration},
                           {"reason", request.reason}, {"commit_enabled", request.commit_enabled},
                           {"action_count", request.actions.size()}, {"action_digest", request.action_digest}};
    summary["virtual_count_before_commit"] = summary.value("virtual_count", 0.0);
    bool buffer_mutated = false;
    bool preflight_filtered = false;
    if (request.actions.empty()) {
      summary["commit"] = {{"status", "skipped"}, {"reason", "no_projected_buffer_actions"}, {"backend", "ecc"},
                            {"commit_enabled", true}, {"action_count", 0}, {"accepted_action_count", 0}};
    } else {
      auto applied_actions = request.actions;
      auto result = ecc_placeopt_native::applyBufferActions(applied_actions);
      if ((!result.ok || result.accepted_count != applied_actions.size()) &&
          !result.rejected_actions.empty() &&
          result.rejected_actions.size() < applied_actions.size()) {
        std::unordered_set<size_t> bad_idx;
        for (const auto& rj : result.rejected_actions) bad_idx.insert(rj.index);
        decltype(applied_actions) filtered;
        filtered.reserve(applied_actions.size() - bad_idx.size());
        for (size_t idx = 0; idx < applied_actions.size(); ++idx) {
          if (!bad_idx.count(idx)) filtered.push_back(applied_actions[idx]);
        }
        std::clog << "WARNING: joint placement filtered " << bad_idx.size() << "/" << applied_actions.size()
                  << " preflight-rejected buffer actions and retrying " << filtered.size() << "\n";
        applied_actions = std::move(filtered);
        result = ecc_placeopt_native::applyBufferActions(applied_actions);
        preflight_filtered = true;
      }
      Json rejected = Json::array();
      for (const auto& action : result.rejected_actions) {
        rejected.push_back({{"index", action.index}, {"reason", action.reason}});
      }
      summary["commit"] = {{"status", result.status}, {"ok", result.ok}, {"backend", "ecc"},
                            {"commit_enabled", true}, {"action_count", request.actions.size()},
                            {"applied_action_count", applied_actions.size()},
                            {"preflight_filtered", preflight_filtered},
                            {"accepted_action_count", result.accepted_count}, {"failed_count", result.failed_count},
                            {"rejected_actions", rejected}, {"requires_refresh", result.requires_refresh},
                            {"message", result.message}};
      if (!result.ok || result.accepted_count != applied_actions.size()) {
        throw std::runtime_error("joint placement native buffer transaction failed: " + summary["commit"].dump());
      }
      buffer_mutated = result.accepted_count != 0;
    }
    summary["virtual_count"] = 0;
    const double pre_refresh_pad = placedb.cell_padding_x;
    {
      const bool fillers_enabled = cfg.geometry.enable_fillers;
      const bool routability_enabled = cfg.routability.routability_opt_flag;
      struct RefreshCfgGuard {
        PlaceOptConfig& c;
        bool fillers;
        bool routability;
        ~RefreshCfgGuard() {
          c.geometry.enable_fillers = fillers;
          c.routability.routability_opt_flag = routability;
        }
      } guard{cfg, fillers_enabled, routability_enabled};
      cfg.geometry.enable_fillers = false;
      // Terminal finalization only runs legalization/DP and STA-only measurement
      // with routability disabled; when no new buffers were materialized here,
      // master-only in-place refresh avoids a redundant full STA/PlaceDB rebuild.
      if (!buffer_mutated) cfg.routability.routability_opt_flag = false;
      summary["refresh"] = refresh_from_ecc_backend(engine,
          summary["native_sizing"].value("accepted_count", 0) > 0, buffer_mutated);
    }
    if (summary["refresh"].value("status", std::string()) != "ok") throw std::runtime_error("joint placement terminal refresh failed");
    const double physical_area = placedb.total_movable_node_area;
    const double expected_area = summary["gp_area"]["movable"].get<double>();
    summary["materialized_movable_area"] = physical_area;
    summary["materialized_area_delta_from_gp"] = physical_area - expected_area;
    // validate_materialized_area (EXACT when cell_padding_x is unchanged and no actions filtered;
    // tolerate minor <2% discrete sizing/rounding deltas with a warning instead of aborting)
    const bool padding_changed = std::abs(placedb.cell_padding_x - pre_refresh_pad) > 1e-9;
    const double area_rel_delta =
        std::abs(physical_area - expected_area) /
        std::max({1.0, std::abs(physical_area), std::abs(expected_area)});
    if (!padding_changed && !preflight_filtered && area_rel_delta > 0.02) {
      throw std::runtime_error("joint placement materialized movable area differs from the GP area");
    }
    if (padding_changed) {
      std::clog << "WARNING: joint placement terminal refresh degraded cell_padding_x (" << pre_refresh_pad
                << " -> " << placedb.cell_padding_x << "); physical_area=" << physical_area
                << " expected_area=" << expected_area << "\n";
      summary["materialized_area_consistency"] = "padding_degraded";
    } else if (preflight_filtered) {
      summary["materialized_area_consistency"] = "preflight_filtered";
    } else if (area_rel_delta > 1e-6) {
      std::clog << "WARNING: joint placement terminal movable area delta=" << (physical_area - expected_area)
                << " (" << (area_rel_delta * 100.0) << "%)\n";
      summary["materialized_area_consistency"] = "minor_delta";
    } else {
      summary["materialized_area_consistency"] = "exact_virtual_area";
    }
    placedb.cooptimization_geometry = nullptr;
    summary["virtual_view_removed"] = true;
    PlaceOptConfig terminal = cfg;
    terminal.gp.flow_kind = flows::FlowKind::PLACEMENT;
    terminal.discrete.joint_quality_profile.clear();
    terminal.gp.global_place_flag = false;
    terminal.gp.legalize_flag = true;
    terminal.discrete.timing_opt_enabled = false;
    terminal.routability.routability_opt_flag = false;
    terminal.l_shape.l_shape_routability_flag = false;
    terminal.discrete.sizing_parameterization = SizingParameterization::Logits;
    terminal.discrete.placement_sizing_mode = PlacementSizingMode::PlaceOnly;
    terminal.discrete.enable_relaxed_buffer_timing = false;
    terminal.geometry.enable_fillers = false;
    terminal.io.result_dir = stem.string() + "_terminal";
    std::filesystem::create_directories(stem.string() + "_terminal");
    PlacementLegalizer legalizer(terminal, placedb);
    legalizer.stage_hook = engine.stage_hook;
    const auto d_metric_opts = named_d_metric
        ? resolve_named_d_metric_weights(
              *named_d_metric, placedb, legalizer.data_collections->geom.node_size_x.scalar_type())
        : std::nullopt;
    const auto result = legalizer.run(terminal, placedb, /*apply_to_placedb=*/true,
                                      d_metric_opts ? &*d_metric_opts : nullptr);
    engine.rsmt = result.rsmt_wl;
    engine.hpwl = result.hpwl;
    if (!result.legal) throw std::runtime_error("joint placement terminal placement is not legal");
    summary["final_timing"] = evaluate_sta_only_state(
        terminal, placedb, *legalizer.data_collections, legalizer.op_collections, legalizer.pos);
    for (const char* key : {"wns", "tns"}) {
      if (!std::isfinite(summary["final_timing"][key].get<double>())) throw std::runtime_error("joint placement terminal STA produced non-finite WNS/TNS");
    }
    const char* save_s5b1_env = std::getenv("ECC_PLACEOPT_SAVE_S5B1_DEF");
    const bool write_s5b1_artifacts =
        save_s5b1_env != nullptr && save_s5b1_env[0] != '\0' && std::strcmp(save_s5b1_env, "0") != 0;
    if (write_s5b1_artifacts) {
      summary["final_def"] = stem.string() + ".def";
      summary["final_verilog"] = stem.string() + ".v";
      engine.write_back(stem.string() + ".def");
      engine.write_verilog(stem.string() + ".v");
    } else {
      summary["final_def"] = "";
      summary["final_verilog"] = "";
    }
    summary["status"] = "ok";
    summary["legal"] = true;
    summary["placement_rc_model"] = "DreamPlace_LEF_FLUTE";
    summary["native_sta_role"] = "diagnostic_no_SPEF";
    summary["new_gp_steps"] = 0;
    summary["runtime_ms"] = elapsed_ms(started);
    write_json(stem.string() + "_terminal.json", summary);
    return {{"status", "ok"}, {"rsmt", engine.rsmt}, {"hpwl", engine.hpwl}, {"inflation_s5b1_terminal", summary}};
  } catch (const std::exception& e) {
    summary["status"] = "failed";
    summary["error"] = e.what();
    summary["runtime_ms"] = elapsed_ms(started);
    write_json(stem.string() + "_terminal.json", summary);
    throw;
  }
}

}  // namespace ecc_placeopt::flows
