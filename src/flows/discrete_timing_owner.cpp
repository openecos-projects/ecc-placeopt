#include <ecc_placeopt/runtime_profile.h>
// flows/discrete_timing_owner.py DiscreteTimingOwner for lut_action sizing:
//   __init__, electrical_window (discrete_timing_common.py), _sync,
//   restore_sizing_state, _loss, _action_loss, _fits, run_sizing,
//   sync_native_sizing, publish_geometry               :65-1926
// with discrete_sizing_state.SizingState, discrete_gradient_topk/
// oscillation.CellOscillationState, discrete_timing_diagnostics
// (objective_snapshot, phase_metrics) and cooptimization_area
// (capture_area, publish_area). Wall-clock fields of the summaries are
// reported but not compared.

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/flows/discrete_timing_owner.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/buffer_insertion/buffer_state.h>
#include <ecc_placeopt/ops/timing_propagation/action_cell_aat.h>
#include <ecc_placeopt/ops/gr_parasitics/gr_parasitics.h>

#include "PlaceoptSession.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <stdexcept>

namespace ecc_placeopt::flows {

using Json = Params::Json;

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

Json optional_json(const std::optional<double>& value) { return value ? Json(*value) : Json(nullptr); }

/// _term_delta
Json term_delta(const Json& after, const Json& before) {
  if (after.is_null() || before.is_null()) return nullptr;
  return after.get<double>() - before.get<double>();
}

std::vector<int64_t> long_vector(const torch::Tensor& t) {
  auto v = t.detach().cpu().to(torch::kLong).contiguous();
  return std::vector<int64_t>(v.data_ptr<int64_t>(), v.data_ptr<int64_t>() + v.numel());
}

}  // namespace

ElectricalWindow::ElectricalWindow(PlaceOptConfig& cfg_, PlaceDataCollection& data_) : cfg(cfg_), data(data_) {
  mode = cfg.discrete.placement_sizing_mode;
  lane = cfg.timing.timing_objective_lane;
  timing_objective = cfg.timing.differentiable_timing_obj;
  size = data.get_continuous_size_parameter();
  if (data.sizing.vt_logits.defined()) vt = data.sizing.vt_logits;
  size_requires_grad = size.defined() && size.requires_grad();
  vt_requires_grad = vt.defined() && vt.requires_grad();
  cfg.discrete.placement_sizing_mode = PlacementSizingMode::SizeOnly;
  cfg.timing.timing_objective_lane = TimingObjectiveLane::TimingSlewCap;
  cfg.timing.differentiable_timing_obj = true;
  if (size.defined()) size.requires_grad_(true);
  if (vt.defined()) vt.requires_grad_(true);
}

ElectricalWindow::~ElectricalWindow() {
  cfg.discrete.placement_sizing_mode = mode;
  cfg.timing.timing_objective_lane = lane;
  cfg.timing.differentiable_timing_obj = timing_objective;
  if (size.defined()) {
    size.requires_grad_(size_requires_grad);
    size.mutable_grad() = torch::Tensor();
  }
  if (vt.defined()) {
    vt.requires_grad_(vt_requires_grad);
    vt.mutable_grad() = torch::Tensor();
  }
}

void CellOscillationState::begin_phase(const std::string& phase) {
  if (state.phase != phase) {
    state.phase = phase;
    state.history.clear();
    state.frozen_until.clear();
  }
}

torch::Tensor CellOscillationState::blocked(const std::string& phase, int64_t iteration, int64_t count) {
  begin_phase(phase);
  auto mask = torch::zeros({count}, torch::kBool);
  auto* m = mask.data_ptr<bool>();
  for (const auto& [instance, until] : state.frozen_until) {
    if (iteration <= until) m[instance] = true;
  }
  return mask;
}

void CellOscillationState::record(const std::string& phase, int64_t iteration, const std::vector<int64_t>& instance_ids,
                                  const std::vector<int64_t>& previous_ids, const std::vector<int64_t>& target_ids) {
  begin_phase(phase);
  for (std::size_t i = 0; i < instance_ids.size(); ++i) {
    const auto instance = instance_ids[i], previous = previous_ids[i], target = target_ids[i];
    auto it = state.history.find(instance);
    std::vector<int64_t> history = it == state.history.end() ? std::vector<int64_t>{previous} : it->second;
    if (history.back() != previous) history = {previous};
    history.push_back(target);
    if (history.size() > 4) history.erase(history.begin(), history.end() - 4);
    const auto n = history.size();
    if (n >= 3 && history[n - 1] == history[n - 3]) ++state.reversals;
    if (n == 4 && history[0] == history[2] && history[1] == history[3]) {
      ++state.repeated_reversals;
      state.frozen_until[instance] = iteration + cooldown_rounds;
    }
    state.history[instance] = history;
  }
}

AreaState capture_area(const PlaceDataCollection& data, const MacroPlaceDB& placedb, double virtual_area,
                       std::optional<double> capacity) {
  double cap = capacity ? *capacity : std::max(placedb.area() - placedb.total_fixed_node_area, placedb.total_space_area);
  if (!std::isfinite(cap) || cap <= 0) throw std::invalid_argument("cooptimization requires positive placement capacity");
  const int64_t count = placedb.num_movable_nodes();
  const auto& x = data.geom.node_size_x;
  const auto& y = data.geom.node_size_y;
  const double movable = (x.slice(0, 0, count).to(torch::kFloat64) * y.slice(0, 0, count).to(torch::kFloat64)).sum().item<double>();
  const int64_t fillers = placedb.num_filler_nodes;
  const double filler = fillers ? (x.slice(0, -fillers).to(torch::kFloat64) * y.slice(0, -fillers).to(torch::kFloat64)).sum().item<double>() : 0.0;
  return {movable + virtual_area, filler, cap};
}

double rescale_filler_nodes(const AreaState& before, double after_movable,
                            GeometryTensors& geometry, const torch::Tensor& pos,
                            int64_t num_filler_nodes) {
  if (!std::isfinite(before.movable) || before.movable < 0.0
      || !std::isfinite(before.filler) || before.filler < 0.0
      || !std::isfinite(after_movable) || after_movable < 0.0
      || !std::isfinite(before.capacity) || before.capacity <= 0.0
      || after_movable > before.capacity) {
    throw std::invalid_argument("combined movable footprint exceeds placement capacity");
  }
  if (num_filler_nodes < 0) {
    throw std::invalid_argument("filler node count must be nonnegative");
  }
  if (num_filler_nodes == 0 || before.filler <= 0.0) return 0.0;

  const int64_t nodes = geometry.node_size_x.numel();
  if (geometry.node_size_y.numel() != nodes || num_filler_nodes > nodes
      || pos.numel() < 2 * nodes) {
    throw std::invalid_argument("filler geometry and placement position sizes do not match");
  }
  const double filler_area = std::clamp(
      before.filler - (after_movable - before.movable), 0.0, before.capacity - after_movable);
  const double scale = std::sqrt(filler_area / before.filler);
  torch::NoGradGuard no_grad;
  auto width = geometry.node_size_x.slice(0, nodes - num_filler_nodes, nodes);
  auto height = geometry.node_size_y.slice(0, nodes - num_filler_nodes, nodes);
  auto x = pos.slice(0, nodes - num_filler_nodes, nodes);
  auto y = pos.slice(0, 2 * nodes - num_filler_nodes, 2 * nodes);
  x.add_(width * 0.5);
  y.add_(height * 0.5);
  width.mul_(scale);
  height.mul_(scale);
  x.sub_(width * 0.5);
  y.sub_(height * 0.5);
  return filler_area;
}

S5B1WindowAreaBudget S5B1WindowAreaBudget::for_window(
    const AreaState& entry,
    std::optional<double> median_buffer_area,
    std::optional<double> proposal_buffer_area,
    double max_density_ratio,
    double max_remaining_fraction) {
  S5B1WindowAreaBudget b;
  const double cap = entry.capacity;
  const double mov = entry.movable;
  b.entry_movable = mov;
  b.placement_capacity = cap;
  b.max_density_ratio = max_density_ratio;
  b.max_remaining_fraction = max_remaining_fraction;
  if (!median_buffer_area || !std::isfinite(*median_buffer_area) || *median_buffer_area <= 0.0) {
    b.enabled = false;
    b.safe_ceiling = cap;
    b.remaining_area = std::max(0.0, cap - mov);
    b.max_window_area_delta = b.remaining_area;
    b.window_capacity = cap;
    b.fits_capacity = cap;
    b.median_buffer_area = std::nullopt;
    b.window_buffer_equivalent_count = 0;
    b.proposal_buffer_area = std::nullopt;
    return b;
  }
  b.enabled = true;
  b.safe_ceiling = std::min(cap, max_density_ratio * cap);
  b.remaining_area = std::max(0.0, b.safe_ceiling - mov);
  b.max_window_area_delta = max_remaining_fraction * b.remaining_area;
  b.window_capacity = std::min(cap, mov + b.max_window_area_delta);
  b.fits_capacity = std::min(cap, b.window_capacity + kFitsFloatTolerance);
  b.median_buffer_area = *median_buffer_area;
  b.window_buffer_equivalent_count =
      b.max_window_area_delta > 0.0
          ? static_cast<int64_t>(std::ceil(b.max_window_area_delta / *median_buffer_area))
          : 0;
  b.proposal_buffer_area =
      (proposal_buffer_area && std::isfinite(*proposal_buffer_area) && *proposal_buffer_area > 0.0)
          ? *proposal_buffer_area
          : *median_buffer_area;
  return b;
}

double S5B1WindowAreaBudget::remaining_window_allowance(double current_movable) const {
  return std::max(0.0, window_capacity - current_movable);
}

double S5B1WindowAreaBudget::round_allowance(double current_movable, int64_t round_idx, int64_t total_rounds) const {
  const double rem = remaining_window_allowance(current_movable);
  const int64_t rounds_left = std::max<int64_t>(1, total_rounds - round_idx);
  return rem / static_cast<double>(rounds_left);
}

double S5B1WindowAreaBudget::round_capacity(double current_movable, int64_t round_idx, int64_t total_rounds) const {
  if (!enabled) return window_capacity;
  const double allowance = round_allowance(current_movable, round_idx, total_rounds);
  return std::min(window_capacity, current_movable + allowance);
}

double S5B1WindowAreaBudget::sizing_budget_percent(
    double current_movable, int64_t sizeable_count, double fallback_percent) const {
  if (!enabled || sizeable_count <= 0 || !median_buffer_area) return fallback_percent;
  const double allowance = remaining_window_allowance(current_movable);
  if (allowance <= 0.0) return fallback_percent;
  const int64_t equiv_count = std::max<int64_t>(
      1, static_cast<int64_t>(std::ceil(allowance / *median_buffer_area)));
  const double dynamic_percent = 100.0 * static_cast<double>(equiv_count) / static_cast<double>(sizeable_count);
  return std::min(100.0, std::max(fallback_percent, dynamic_percent));
}

std::optional<double> S5B1WindowAreaBudget::buffering_selection_fraction(
    double current_movable, int64_t affected_net_count, double fallback_fraction,
    std::optional<int64_t> round_idx, std::optional<int64_t> total_rounds) const {
  const std::optional<double> unit_opt = proposal_buffer_area ? proposal_buffer_area : median_buffer_area;
  if (!enabled || !unit_opt) return fallback_fraction;
  const double allowance = (round_idx && total_rounds)
                               ? round_allowance(current_movable, *round_idx, *total_rounds)
                               : remaining_window_allowance(current_movable);
  if (allowance <= 0.0) return std::nullopt;
  if (affected_net_count <= 0) return fallback_fraction;
  const int64_t equiv_count = std::max<int64_t>(
      1, static_cast<int64_t>(std::ceil(allowance / *unit_opt)));
  return std::min(1.0, static_cast<double>(equiv_count) / static_cast<double>(affected_net_count));
}

Json S5B1WindowAreaBudget::to_summary(double after_sizing_movable, double after_window_movable) const {
  return {
      {"enabled", enabled},
      {"entry_movable", entry_movable},
      {"placement_capacity", placement_capacity},
      {"max_density_ratio", max_density_ratio},
      {"max_remaining_fraction", max_remaining_fraction},
      {"safe_ceiling", safe_ceiling},
      {"remaining_area", remaining_area},
      {"max_window_area_delta", max_window_area_delta},
      {"window_capacity", window_capacity},
      {"median_buffer_area", optional_json(median_buffer_area)},
      {"window_buffer_equivalent_count", window_buffer_equivalent_count},
      {"after_sizing_movable", after_sizing_movable},
      {"sizing_consumed_area", after_sizing_movable - entry_movable},
      {"buffering_remaining_allowance", remaining_window_allowance(after_sizing_movable)},
      {"after_window_movable", after_window_movable},
      {"window_consumed_area", after_window_movable - entry_movable},
  };
}

std::pair<std::optional<double>, std::optional<double>> resolve_buffer_area_estimates(
    const PlaceDataCollection& data, const MacroPlaceDB& placedb, const PlaceOptConfig& cfg) {
  std::vector<int64_t> cell_ids;
  const auto* timing = placedb.rawdb_timing();
  const auto mode = cfg.discrete.buffering_candidate_drive_type_mode;
  if (timing && mode == CandidateDriveTypeMode::FastBuffers && placedb.rawdb()) {
    try {
      const auto lib = ops::build_fast_buffer_drive_library(
          *placedb.rawdb(), *timing, placedb.r_unit, placedb.c_unit);
      for (const auto& d : lib.drives) {
        if (d.cell_id >= 0) cell_ids.push_back(d.cell_id);
      }
    } catch (...) {
      cell_ids.clear();
    }
  } else if (timing && mode == CandidateDriveTypeMode::FourStrengthTable) {
    const auto table = std::filesystem::path(cfg.discrete.buffering_candidate_drive_strength_table);
    if (!table.empty()) {
      try {
        const auto lib = ops::build_drive_library(*timing, table);
        for (const auto& d : lib.drives) {
          if (d.cell_id >= 0) cell_ids.push_back(d.cell_id);
        }
      } catch (...) {
        cell_ids.clear();
      }
    }
  }
  if (cell_ids.empty() && timing && data.sizing.flat_libcell_info.defined()) {
    std::set<int64_t> main_ids;
    for (int32_t v : timing->buffer_main_type_candidate_indices) {
      if (v >= 0) main_ids.insert(v);
    }
    if (timing->buffer_main_type_index >= 0) main_ids.insert(timing->buffer_main_type_index);
    if (!main_ids.empty()) {
      const auto info_t = data.sizing.flat_libcell_info.detach().cpu().to(torch::kFloat64).contiguous();
      if (info_t.dim() == 2 && info_t.size(1) >= 2) {
        const auto acc = info_t.accessor<double, 2>();
        for (int64_t idx = 0; idx < info_t.size(0); ++idx) {
          if (main_ids.count(static_cast<int64_t>(std::llround(acc[idx][1])))) {
            cell_ids.push_back(idx);
          }
        }
      }
    }
  }
  if (cell_ids.empty() || !data.sizing.flat_libcell_width.defined() || !data.sizing.flat_libcell_height.defined()) {
    return {std::nullopt, std::nullopt};
  }
  const auto widths_t = data.sizing.flat_libcell_width.detach().cpu().to(torch::kFloat64).contiguous();
  const auto heights_t = data.sizing.flat_libcell_height.detach().cpu().to(torch::kFloat64).contiguous();
  const int64_t num_w = widths_t.numel(), num_h = heights_t.numel();
  const auto* widths = widths_t.data_ptr<double>();
  const auto* heights = heights_t.data_ptr<double>();
  const double total_pad = total_cell_padding_width(cfg);
  std::vector<double> areas;
  areas.reserve(cell_ids.size());
  for (const int64_t cid : cell_ids) {
    if (cid < 0 || cid >= num_w || cid >= num_h) return {std::nullopt, std::nullopt};
    const double area = (widths[cid] + total_pad) * heights[cid];
    if (std::isfinite(area) && area > 0.0) areas.push_back(area);
  }
  if (areas.empty()) return {std::nullopt, std::nullopt};
  std::sort(areas.begin(), areas.end());
  const size_t n = areas.size();
  const double median = (n % 2 == 1) ? areas[n / 2] : 0.5 * (areas[n / 2 - 1] + areas[n / 2]);
  const double proposal = areas[n / 4];
  return {median, proposal};
}

SizingState SizingState::capture(const PlaceDataCollection& data, const CellOscillationState& oscillation) {
  auto clone_if = [](const torch::Tensor& t) { return t.defined() ? t.detach().clone() : torch::Tensor(); };
  PinGeometrySnapshot geom{clone_if(data.geom.pin_offset_x), clone_if(data.geom.pin_offset_y),
                           clone_if(data.geom.original_pin_offset_x), clone_if(data.geom.original_pin_offset_y)};
  return SizingState{data.get_continuous_size_parameter().detach().clone(), data.sizing.vt_logits.detach().clone(),
                     data.sizing.inst_cell_id.detach().clone(), oscillation.state, std::move(geom)};
}

torch::Tensor SizingState::restore_parameters(PlaceDataCollection& data) const {
  auto changed = torch::nonzero(data.sizing.inst_cell_id != masters).flatten();
  torch::NoGradGuard no_grad;
  data.get_continuous_size_parameter().copy_(size);
  data.sizing.vt_logits.copy_(vt);
  return changed;
}

bool SizingState::restore_pin_geometry(PlaceDataCollection& data) const {
  torch::NoGradGuard no_grad;
  bool changed = false;
  auto sync_field = [&](torch::Tensor& dst, const torch::Tensor& src, bool reset_if_absent) {
    if (src.defined()) {
      changed |= (!dst.defined() || !torch::equal(dst, src));
      if (dst.defined() && dst.sizes() == src.sizes()) dst.copy_(src);
      else dst = src.detach().clone();
    } else if (reset_if_absent) {
      dst = torch::Tensor();
    }
  };
  sync_field(data.geom.pin_offset_x, pin_geometry.pin_offset_x, false);
  sync_field(data.geom.pin_offset_y, pin_geometry.pin_offset_y, false);
  sync_field(data.geom.original_pin_offset_x, pin_geometry.original_pin_offset_x, true);
  sync_field(data.geom.original_pin_offset_y, pin_geometry.original_pin_offset_y, true);
  return changed;
}

Json objective_snapshot(const PlaceObj& model, const ops::TimingPropagation* timing, const torch::Tensor& loss,
                        const DiscreteTimingMetricsSnapshot& timing_metrics) {
  const auto& terms = model.last_timing_objective_terms;
  const Json terms_json = terms.valid ? terms.to_json() : Json::object();
  const Json raw = terms_json.value("raw_terms", Json::object());
  const Json weighted = terms_json.value("weighted_terms", Json::object());
  const Json report_aligned = terms_json.value("report_aligned_terms", Json::object());
  Json slew = report_aligned.value("slew_violation_ns", Json());
  if (slew.is_null() && !raw.value("slew", Json()).is_null()) {
    slew = raw["slew"].get<double>() / 1000.0;
  }
  if (slew.is_null() && timing) slew = optional_json(timing->last_total_slew_violation);
  Json cap = report_aligned.value("cap_violation_pF", Json());
  if (cap.is_null() && !raw.value("cap", Json()).is_null()) {
    cap = raw["cap"].get<double>() / 1000.0;
  }
  if (cap.is_null() && timing) cap = optional_json(timing->last_total_cap_violation);
  return {{"score", terms_json.contains("total_loss") ? terms_json["total_loss"] : Json(loss.detach().item<double>())},
          {"wns", timing_metrics.valid ? Json(timing_metrics.wns) : Json()},
          {"tns", timing_metrics.valid ? Json(timing_metrics.tns) : Json()},
          {"slew_violation", slew},
          {"cap_violation", cap},
          {"total_slew_violation", timing ? optional_json(timing->last_total_slew_violation) : Json()},
          {"total_cap_violation", timing ? optional_json(timing->last_total_cap_violation) : Json()},
          {"raw_terms", raw},
          {"weighted_terms", weighted}};
}

Json phase_metrics(const Json& snapshot) {
  auto get = [&](const char* name) { return snapshot.is_object() ? snapshot.value(name, Json()) : Json(); };
  auto ns = [](const Json& v) { return v.is_null() ? v : Json(v.get<double>() / 1000.0); };
  Json cap = get("total_cap_violation");
  if (cap.is_null() && !get("cap_violation").is_null()) cap = get("cap_violation").get<double>();
  const Json slew = get("total_slew_violation").is_null() ? get("slew_violation") : get("total_slew_violation");
  return {{"wns_ns", ns(get("wns"))},
          {"tns_ns", ns(get("tns"))},
          {"total_slew_violation_ns", slew},
          {"total_cap_violation_pf", cap},
          {"total_cap_violation_ff", cap.is_null() ? cap : Json(cap.get<double>() * 1000.0)}};
}

std::array<bool, 4> diff_sizing_action_mask(const std::string& action) {
  if (action == "quad") return {true, true, true, true};
  if (action == "up") return {true, false, false, true};
  if (action == "down") return {false, true, true, false};
  if (action == "vt") return {false, false, true, true};
  if (action == "vt_fast") return {false, false, false, true};
  if (action == "vt_slow") return {false, false, true, false};
  throw std::invalid_argument("timing_sizing_action must be one of: up, down, quad, vt, vt_fast, vt_slow");
}

DiscreteTimingOwner::DiscreteTimingOwner(PlaceOptConfig& cfg, MacroPlaceDB& placedb, PlaceDataCollection& data, PlaceOpCollection& ops)
    : cfg_(cfg), placedb_(placedb), data_(data), ops_(ops) {
  static const std::vector<std::string> kEmptyNames;
  const auto& libcell_names = placedb.timing ? placedb.timing->flat_libcell_names : kEmptyNames;
  candidates_ = ops::build_quad_candidate_table(
      data.sizing.flat_libcell_info, data.sizing.flat_libcell_leakage, libcell_names,
      data.sizing.flat_libcell_dont_use);
  if (cfg.discrete.timing_action_gradient_mode != ActionGradientMode::LutAction) {
    throw std::runtime_error(std::string("ecc-placeopt: timing_action_gradient_mode ")
                             + to_string(cfg.discrete.timing_action_gradient_mode) + " sizing is not migrated yet");
  }
  capacity = capture_area(data, placedb).capacity;
  native_cell_ids_ = data.sizing.inst_cell_id.detach().cpu().clone();
  torch::NoGradGuard no_grad;
  if (!data.geom.original_node_size_x.defined()) data.geom.original_node_size_x = data.geom.node_size_x.detach().clone();
  if (!data.geom.original_node_size_y.defined()) data.geom.original_node_size_y = data.geom.node_size_y.detach().clone();
}

Json DiscreteTimingOwner::sync(PlaceObj& model, const std::vector<int64_t>& inst_ids, const std::vector<int64_t>& cell_ids,
                               const std::vector<int64_t>& vts, const std::vector<double>& sizes, ops::SizingWindowGeometry& geometry) {
  ECC_PLACEOPT_PROFILE_SCOPE("sizing.runtime_sync");
  return ops::sync_runtime_cells(cfg_, inst_ids, cell_ids, vts, sizes, data_, placedb_, ops_.timing_propagation_op.get(), &model,
                                 &geometry, "delta", arc_cache_);
}

void DiscreteTimingOwner::restore_sizing_state(PlaceObj& model, const SizingState& best, ops::SizingWindowGeometry& geometry) {
  auto changed = best.restore_parameters(data_);
  if (changed.numel()) sync(model, long_vector(changed), long_vector(best.masters.index({changed})), {}, {}, geometry);
  best.restore_pin_geometry(data_);
  oscillation_.state = best.oscillation;
  model.clear_timing_geometry_cache();
}

torch::Tensor DiscreteTimingOwner::loss(PlaceObj& model, const torch::Tensor& pos, ops::DiscreteActionContext* context) {
  // Both gradient and acceptance use the same model, lane and weights.
  auto metrics = model.timing_obj(pos.detach(), std::string("lut_only"), context);
  last_timing_metrics_ = {true, metrics.wns.detach().item<double>(), metrics.tns.detach().item<double>()};
  if (context) {
    const double setup_margin_ps = 1000.0 * cfg_.timing.timing_setup_margin_ns;
    const auto& slack = ops_.timing_propagation_op->last_endpoint_slack_tensor;
    tns_score_loss_ = -metrics.tns;
    wns_score_loss_ = -metrics.wns;
    const auto& objective = cfg_.discrete.timing_action_score_objective;
    if (objective == "tns") {
      const double margin = std::max(cfg_.discrete.timing_action_tns_margin_ps, setup_margin_ps);
      score_loss_ = margin > 0.0 && slack.defined() ? -torch::clamp_max(slack - margin, 0.0).sum() : tns_score_loss_;
    } else if (objective == "wns") {
      score_loss_ = setup_margin_ps > 0.0 && slack.defined() && slack.numel() > 0
          ? -torch::clamp_max(slack - setup_margin_ps, 0.0).min()
          : wns_score_loss_;
    } else {
      score_loss_ = torch::Tensor();
    }
  }
  auto result = model.timing_loss(metrics);
  if (!torch::isfinite(result).item<bool>()) throw std::runtime_error("S5B1 electrical loss is non-finite");
  return result;
}

std::pair<torch::Tensor, std::shared_ptr<ops::DiscreteActionContext>> DiscreteTimingOwner::action_loss(PlaceObj& model,
                                                                                                    const torch::Tensor& pos) {
  const auto& timing = *ops_.timing_propagation_op;
  const bool drive_load = cfg_.discrete.timing_action_drive_load_feedback
                          && cfg_.discrete.timing_action_pin_cap_gradient;
  if (cfg_.discrete.timing_action_load_delta) {
    throw std::runtime_error("ecc-placeopt: timing_action_load_delta is not migrated yet");
  }
  if (data_.flat_lib_pin_names.empty()) {
    throw std::runtime_error("lut_action requires Liberty pin names in cap-table order; rebuild the active placeio/ECC-Tools exporter");
  }
  auto context = ops::build_discrete_action_context(data_, candidates_, data_.flat_lib_pin_names, timing.device, pos.scalar_type(),
                                                    true, drive_load, &action_context_cache_);
  auto value = loss(model, pos, context.get());
  last_context_ = context;
  return {value, context};
}

bool DiscreteTimingOwner::fits(double cap) const {
  return capture_area(data_, placedb_, 0.0, effective_fits_capacity(cap)).fits();
}

Json DiscreteTimingOwner::run_sizing(PlaceObj& model, const torch::Tensor& pos, ops::SizingWindowGeometry& geometry, double cap,
                                     const std::optional<std::array<bool, 4>>& action_mask_in) {
  ECC_PLACEOPT_PROFILE_SCOPE("sizing.window");
  if (cfg_.discrete.timing_action_trial_record_only) {
    throw std::runtime_error("ecc-placeopt: timing_action_trial_record_only diagnostics are not migrated yet");
  }
  const auto action_mask = action_mask_in ? *action_mask_in
                                          : diff_sizing_action_mask(cfg_.discrete.timing_sizing_action);
  const auto candidates = candidates_.with_action_mask(action_mask);
  auto size = data_.get_continuous_size_parameter();
  auto vt = data_.sizing.vt_logits;
  const auto sizing_started_at = std::chrono::steady_clock::now();
  const bool include_round_action_trace = runtime_env().sizing_round_action_trace;
  std::ofstream progress;
  if (runtime_env().sizing_progress) {
    const auto path = std::filesystem::path(cfg_.io.result_dir) / "sizing_progress.jsonl";
    std::filesystem::create_directories(path.parent_path());
    progress.open(path, std::ios::app);
    progress.exceptions(std::ios::failbit | std::ios::badbit);
  }
  auto report_progress = [&](const char* stage, int64_t round, double stage_ms) {
    if (!progress.is_open()) return;
    Json value = {{"stage", stage}, {"round", round}, {"stage_ms", stage_ms}, {"elapsed_ms", elapsed_ms(sizing_started_at)}};
    if (ops_.elmore_delay_op && ops_.elmore_delay_op->frozen_gr) {
      const auto& gr = *ops_.elmore_delay_op->frozen_gr;
      value["gr_calls"] = gr.forward_calls; value["gr_forward_seconds"] = gr.forward_seconds;
    }
    progress << value.dump() << '\n'; progress.flush();
  };
  auto best = SizingState::capture(data_, oscillation_);
  const auto* timing = ops_.timing_propagation_op.get();
  auto started_at = std::chrono::steady_clock::now();
  auto [loss_value, context] = action_loss(model, pos);
  const double initial_forward_ms = elapsed_ms(started_at);
  report_progress("initial_forward", 0, initial_forward_ms);
  // The initial mapping shares its "actions" dict with the first context,
  // whose round-1 refresh still updates it; read it after the loop.
  const auto initial_context = context;
  Json initial_action_mapping = {{"artifact", "lut_action_arc_mapping"}, {"num_instances", context->table.num_instances},
                                 {"num_arcs", context->table.num_arcs}, {"pin_identity_checked", context->table.pin_identity_checked},
                                 {"pin_identity_unavailable_reason", context->table.pin_identity_unavailable_reason.empty()
                                      ? Json(nullptr) : Json(context->table.pin_identity_unavailable_reason)},
                                 {"pin_identity_fallback", context->table.pin_identity_checked ? Json(nullptr) : Json("arc_signature")},
                                 {"cache_mode", context->cache_hit ? "hit" : "miss"}, {"cache_hit", context->cache_hit},
                                 {"native_values_used", context->native_values_used},
                                 {"native_action_values_used", context->native_action_values_used},
                                 {"action_cell_aat_calls", context->action_cell_aat_calls},
                                 {"pin_cap_gradient", cfg_.discrete.timing_action_pin_cap_gradient},
                                 {"drive_load_feedback", cfg_.discrete.timing_action_drive_load_feedback}};
  IncrementalSizingGate incremental_gate(*this, model, &geometry, cap);
  auto hard_objective_snapshot = [&](const dreamplace::IncrementalSizingEngine::PolicyMetrics& hm,
                                     const Json& smooth_fallback) -> Json {
    Json snap = smooth_fallback;
    const auto enabled = model.timing_objective_lane_enabled_terms();
    auto term_w = [&](const std::string& name, double weight) {
      if (std::find(enabled.begin(), enabled.end(), name) == enabled.end()) return 0.0;
      return model.timing_grad_balance_scales_term(name) ? weight * model.timing_grad_balance_weight : weight;
    };
    const double raw_timing = -(model.timing_wns_coeff * hm.wns_ps + model.timing_tns_coeff * hm.tns_ps);
    const double raw_slew = hm.slew_violation_ps;
    const double raw_cap = hm.cap_violation_pf * 1000.0;
    const double raw_leak = hm.leakage;
    const double w_timing = term_w("timing", 1.0);
    const double w_slew = term_w("slew", model.timing_slew_weight);
    const double w_cap = term_w("cap", model.timing_cap_weight);
    const double w_leak = term_w("leakage", model.timing_leakage_weight);
    snap["score"] = hm.loss;
    snap["wns"] = hm.wns_ps;
    snap["tns"] = hm.tns_ps;
    snap["slew_violation"] = hm.slew_violation_ps / 1000.0;
    snap["cap_violation"] = hm.cap_violation_pf;
    snap["total_slew_violation"] = hm.slew_violation_ps / 1000.0;
    snap["total_cap_violation"] = hm.cap_violation_pf;
    snap["raw_terms"] = {
        {"timing", raw_timing},
        {"slew", raw_slew},
        {"cap", raw_cap},
        {"leakage", raw_leak},
    };
    snap["weighted_terms"] = {
        {"timing", raw_timing * w_timing},
        {"slew", raw_slew * w_slew},
        {"cap", raw_cap * w_cap},
        {"leakage", raw_leak * w_leak},
    };
    snap["timing_mode"] = "hard";
    return snap;
  };
  const auto initial_hard_opt = incremental_gate.evaluate_hard_metrics(pos);
  const bool use_hard_objective = initial_hard_opt.has_value();
  const double initial_loss = use_hard_objective ? initial_hard_opt->loss : loss_value.detach().item<double>();
  double best_loss = initial_loss;
  const Json initial_smooth_obj = objective_snapshot(model, timing, loss_value, last_timing_metrics_);
  const Json initial_objective =
      use_hard_objective ? hard_objective_snapshot(*initial_hard_opt, initial_smooth_obj) : initial_smooth_obj;
  Json best_objective = initial_objective;
  Json rounds = Json::array();
  int64_t best_round = 0;
  bool best_round_committed = false, native_action_backward_used = false;
  std::vector<double> forward_ms, backward_ms, select_ms, sync_ms;
  const int64_t total_rounds = cfg_.discrete.timing_opt_sizing_rounds;
  const double fallback_shared_budget = cfg_.discrete.discrete_gradient_topk_shared_budget_percent;
  const int64_t sizeable_count = data_.sizing.inst_is_sizeable.defined()
                                     ? data_.sizing.inst_is_sizeable.detach().sum().cpu().item<int64_t>()
                                     : data_.sizing.inst_cell_id.numel();
  const std::string size_param = to_string(cfg_.discrete.sizing_parameterization);
  auto mask_tensor = torch::tensor(std::vector<int64_t>{action_mask[0], action_mask[1], action_mask[2], action_mask[3]}).to(torch::kBool);
  std::string stop_reason = "max_rounds";
  torch::Tensor cached_action_scores;
  Json cached_gradient_norms;
  for (int64_t round_id = 1; round_id <= total_rounds; ++round_id) {
    ++round_index;
    auto blocked = oscillation_.blocked("timing", round_index, data_.sizing.inst_cell_id.numel());
    blocked = incremental_gate.mask_blocked_instances(blocked);
    torch::Tensor action_scores;
    Json gradient_norms;
    if (cached_action_scores.defined()) {
      action_scores = cached_action_scores;
      gradient_norms = cached_gradient_norms;
      backward_ms.push_back(0.0);
    } else {
      started_at = std::chrono::steady_clock::now();
      const auto& score_loss = score_loss_.defined() ? score_loss_ : loss_value;
      auto grads = torch::autograd::grad({score_loss}, {context->beta}, {}, false, false, true);
      auto action_grad = grads[0];
      gradient_norms = {{"score", action_grad.defined() ? Json(action_grad.detach().abs().max().item<double>()) : Json()},
                        {"tns", score_loss_.defined() && score_loss_.is_same(tns_score_loss_) && action_grad.defined()
                                    ? Json(action_grad.detach().abs().max().item<double>()) : Json()},
                        {"wns", score_loss_.defined() && score_loss_.is_same(wns_score_loss_) && action_grad.defined()
                                    ? Json(action_grad.detach().abs().max().item<double>()) : Json()}};
      backward_ms.push_back(elapsed_ms(started_at));
      report_progress("backward", round_id, backward_ms.back());
      native_action_backward_used = native_action_backward_used || context->native_action_backward_used;
      if (context->native_action_backward_used) ops::refresh_action_valid_instances(*context);
      action_scores = context->action_scores(action_grad);
      if (!torch::isfinite(action_scores).all().item<bool>()) throw std::runtime_error("lut_action beta gradient is non-finite");
      cached_action_scores = action_scores;
      cached_gradient_norms = gradient_norms;
    }
    auto selection_valid = incremental_gate.mask_valid_actions(context->valid_instances)
                           & mask_tensor.to(context->valid_instances.device()).unsqueeze(0);
    double shared_budget = fallback_shared_budget;
    if (active_area_budget && active_area_budget->enabled) {
      const double cur_mov = capture_area(data_, placedb_, 0.0, active_area_budget->placement_capacity).movable;
      shared_budget = active_area_budget->sizing_budget_percent(cur_mov, sizeable_count, fallback_shared_budget);
    }
    started_at = std::chrono::steady_clock::now();
    auto update = ops::apply_quad_gradient_from_action_scores(action_scores, selection_valid, data_, size, vt, candidates, shared_budget,
                                                              blocked, 0.0, 0.0, 0.0, 1.0e-6, size_param);
    incremental_gate.filter_round(pos, size, vt, update, size_param);
    select_ms.push_back(elapsed_ms(started_at));
    report_progress("select", round_id, select_ms.back());
    auto& summary = update.summary;
    model.clear_timing_geometry_cache();
    double predicted_sum = 0.0;
    for (const auto& item : summary["selected_scores"]) predicted_sum += item.value("predicted_delta_obj", 0.0);
    if (summary["num_changed_instances"].get<int64_t>() == 0) {
      const double cur_loss_val =
          rounds.empty() ? initial_loss : rounds.back()["loss"].get<double>();
      const Json cur_obj_val =
          rounds.empty() ? initial_objective : rounds.back()["objective_terms"];
      Json round_record = {{"round", round_id},
                           {"loss", cur_loss_val},
                           // The next round compares against this entry's terms.
                           {"objective_terms", cur_obj_val},
                           {"fits", fits(cap)},
                           {"action_counts", summary["action_counts"]},
                           {"action_score_stats", summary["action_score_stats"]},
                           {"trial_tns", nullptr},
                           {"predicted_delta_sum", predicted_sum},
                           {"action_digest", nullptr},
                           {"input_state_digest", nullptr},
                           {"output_state_digest", nullptr},
                           {"changed_instance_count", 0},
                           {"no_action", true},
                           {"incremental_commit", summary.value("incremental_commit", Json(nullptr))}};
      if (include_round_action_trace) {
        round_record["actions"] = summary["selected_scores"];
      }
      const bool probe_deeper = incremental_gate.last_round_added_rejections() && round_id < total_rounds;
      round_record["continued_after_reject"] = probe_deeper;
      rounds.push_back(std::move(round_record));
      if (probe_deeper) {
        continue;
      }
      stop_reason = "no_accepted_action";
      break;
    }
    cached_action_scores = torch::Tensor();
    cached_gradient_norms = Json();
    const auto& rows = update.applied_instance_ids;
    const auto previous = long_vector(data_.sizing.inst_cell_id.index({torch::tensor(rows, torch::kLong)}));
    {
      torch::NoGradGuard no_grad;
      size.copy_(update.next_size);
      vt.copy_(update.next_vt);
    }
    started_at = std::chrono::steady_clock::now();
    sync(model, rows, update.applied_cell_ids, summary["applied_vts"].get<std::vector<int64_t>>(),
         summary["applied_sizes"].get<std::vector<double>>(), geometry);
    sync_ms.push_back(elapsed_ms(started_at));
    report_progress("sync", round_id, sync_ms.back());
    oscillation_.record("timing", round_index, rows, previous, update.applied_cell_ids);
    // The committed state is evaluated once; this forward supplies the next round's smooth beta graph.
    started_at = std::chrono::steady_clock::now();
    std::tie(loss_value, context) = action_loss(model, pos);
    forward_ms.push_back(elapsed_ms(started_at));
    report_progress("forward", round_id, forward_ms.back());
    const bool round_fits = fits(cap);
    const Json smooth_terms = objective_snapshot(model, timing, loss_value, last_timing_metrics_);
    const auto hard_step_opt = use_hard_objective ? incremental_gate.evaluate_hard_metrics(pos) : std::nullopt;
    const double actual = hard_step_opt ? hard_step_opt->loss : loss_value.detach().item<double>();
    const Json step_terms = hard_step_opt ? hard_objective_snapshot(*hard_step_opt, smooth_terms) : smooth_terms;
    const Json& previous_terms = rounds.empty() ? initial_objective : rounds.back()["objective_terms"];
    const double previous_loss = rounds.empty() ? initial_loss : rounds.back()["loss"].get<double>();
    Json round_record = {{"round", round_id},
                         {"loss", actual},
                         {"objective_terms", step_terms},
                         {"predicted_delta_tns", nullptr},
                         {"predicted_delta_tns_raw", nullptr},
                         {"first_order_sum_tns", nullptr},
                         {"step_tns_calibration", 1.0},
                         {"predicted_delta_wns", nullptr},
                         {"actual_delta_tns", term_delta(step_terms["tns"], previous_terms["tns"])},
                         {"actual_delta_wns", term_delta(step_terms["wns"], previous_terms["wns"])},
                         {"fits", round_fits},
                         {"action_counts", summary["action_counts"]},
                         {"action_score_stats", summary["action_score_stats"]},
                         {"gradient_norms", gradient_norms},
                         {"trial_tns", nullptr},
                         {"predicted_delta_sum", predicted_sum},
                         {"actual_delta", actual - previous_loss},
                         {"action_digest", nullptr},
                         {"input_state_digest", nullptr},
                         {"output_state_digest", nullptr},
                         {"changed_instance_count", summary["num_changed_instances"]},
                         {"incremental_commit", summary.value("incremental_commit", Json(nullptr))},
                         {"runtime_cell_state_generation", nullptr},
                         {"timing_cache_generation", nullptr}};
    if (include_round_action_trace) {
      round_record["actions"] = summary["selected_scores"];
      round_record["applied_instance_ids"] = summary["applied_instance_ids"];
      round_record["applied_cell_ids"] = summary["applied_cell_ids"];
    }
    rounds.push_back(std::move(round_record));
    if (round_fits && actual < best_loss) {
      best = SizingState::capture(data_, oscillation_);
      best_loss = actual;
      best_round = round_id;
      best_objective = step_terms;
      best_round_committed = true;
    }
  }
  // When the accepted best is already loaded, the restore is a no-op and
  // the last forward is the exact restored value.
  const bool current_is_best = best_round_committed && !rounds.empty() && best_round == rounds.back()["round"].get<int64_t>()
                               && !rounds.back().value("no_action", false);
  restore_sizing_state(model, best, geometry);
  torch::Tensor restored_loss;
  {
    torch::NoGradGuard no_grad;
    restored_loss = current_is_best ? loss_value.detach() : loss(model, pos, nullptr);
  }
  const auto restored_hard_opt = use_hard_objective ? incremental_gate.evaluate_hard_metrics(pos) : std::nullopt;
  const double restored = restored_hard_opt ? restored_hard_opt->loss : restored_loss.item<double>();
  dreamplace::IncrementalSizingEngine::EarlyStopConfig cached_early_stop;
  const dreamplace::IncrementalSizingEngine::EarlyStopConfig* active_early_stop = nullptr;
  if (restored_hard_opt && incremental_sizing_cache_.valid && incremental_sizing_cache_.engine) {
    cached_early_stop = incremental_sizing_cache_.engine->earlyStopConfig();
    active_early_stop = &cached_early_stop;
  }
  const double restore_rel_tol = sizing_restore_relative_tolerance(active_early_stop);
  if (std::abs(restored - best_loss) > std::max(restore_rel_tol * std::max(std::abs(restored), std::abs(best_loss)), 1e-4)) {
    throw std::runtime_error("sizing restore did not reproduce the phase best objective: best=" + std::to_string(best_loss)
                             + " restored=" + std::to_string(restored));
  }
  const Json restored_smooth_obj = objective_snapshot(model, timing, restored_loss, last_timing_metrics_);
  const Json restored_objective =
      restored_hard_opt ? hard_objective_snapshot(*restored_hard_opt, restored_smooth_obj) : restored_smooth_obj;
  initial_action_mapping["actions"] = initial_context->mapping_actions;
  if (initial_context->check_arc_count >= 0) initial_action_mapping["check_arc_count"] = initial_context->check_arc_count;
  if (initial_context->constraint_arc_count >= 0) initial_action_mapping["constraint_arc_count"] = initial_context->constraint_arc_count;
  initial_action_mapping["native_action_backward_used"] = native_action_backward_used;
  last_context_.reset();
  return {{"initial_loss", initial_loss},
          {"best_loss", best_loss},
          {"best_round", best_round},
          {"stop_reason", stop_reason},
          {"initial_objective", initial_objective},
          {"best_objective", best_objective},
          {"timing_action_gradient_mode", "lut_action"},
          {"run_sizing_ms", elapsed_ms(sizing_started_at)},
          {"action_mapping", initial_action_mapping},
          {"runtime_profile", {{"initial_forward_ms", initial_forward_ms}, {"round_forward_ms", forward_ms},
                               {"backward_ms", backward_ms}, {"select_ms", select_ms}, {"sync_ms", sync_ms}}},
          {"restore", {{"status", "restored"}, {"best_round", best_round}, {"best_score", best_loss},
                       {"objective", best_objective}, {"restored_objective", restored_objective}}},
          {"phase_metrics", {{"before", phase_metrics(initial_objective)}, {"after", phase_metrics(restored_objective)}}},
          {"rounds", rounds}};
}

Json DiscreteTimingOwner::sync_native_sizing() {
  ECC_PLACEOPT_PROFILE_SCOPE("commit.sizing");
  if (cfg_.io.place_io_engine != PlaceIoEngine::Ecc) throw std::invalid_argument("inflation S5B1 requires the ECC native backend");
  auto targets = data_.sizing.inst_cell_id.detach().cpu().to(torch::kLong);
  auto current = native_cell_ids_.to(torch::kLong);
  const int64_t changed = (targets != current).sum().item<int64_t>();
  if (!changed) return {{"ok", true}, {"accepted_count", 0}, {"requested_count", 0}};
  // PlaceIOFunction.apply_sizing: changed nodes in node order, checked
  // against their Liberty family.
  const auto& t = *placedb_.timing;
  const auto& names = t.flat_libcell_names;
  std::vector<int> node_ids;
  std::vector<std::string> target_names;
  const auto* tp = targets.data_ptr<int64_t>();
  const auto* cp = current.data_ptr<int64_t>();
  for (int64_t node = 0; node < targets.numel(); ++node) {
    const int64_t target = tp[node];
    const int32_t main_id = t.inst_main_id.data[node];
    if (main_id < 0) {
      if (target >= 0) throw std::invalid_argument("node " + std::to_string(node) + " has no Liberty family");
      continue;
    }
    if (target == cp[node]) continue;
    const int64_t start = t.main_id_2_cell_id_start.data[main_id], end = t.main_id_2_cell_id_start.data[main_id + 1];
    if (!(start <= target && target < end) || target >= static_cast<int64_t>(names.size())) {
      throw std::invalid_argument("node " + std::to_string(node) + " sizing target is outside its Liberty family");
    }
    node_ids.push_back(static_cast<int>(node));
    target_names.push_back(names[target]);
  }
  const auto result = placedb_.mutable_rawdb()
                          ? ecc_placeopt_native::applySizing(*placedb_.mutable_rawdb(), node_ids, target_names)
                          : ecc_placeopt_native::applySizing(*placedb_.rawdb(), node_ids, target_names);
  Json rejected = Json::array();
  for (const auto& r : result.rejected_actions) rejected.push_back({{"index", r.index}, {"reason", r.reason}});
  Json summary = {{"ok", result.ok}, {"accepted_count", result.accepted_count}, {"rejected_count", rejected.size()},
                  {"failed_count", result.failed_count}, {"committed_instance_names", result.committed_instance_names},
                  {"rejected_actions", rejected}, {"requires_refresh", result.requires_refresh}, {"message", result.message},
                  {"requested_count", node_ids.size()}};
  if (!result.ok || static_cast<int64_t>(result.accepted_count) != changed) {
    throw std::runtime_error("S5B1 native sizing transaction failed: " + summary.dump());
  }
  native_cell_ids_.copy_(targets.to(native_cell_ids_.scalar_type()));
  return summary;
}

AreaState DiscreteTimingOwner::publish_geometry(PlaceObj& model) {
  auto state = capture_area(data_, placedb_, 0.0, capacity);
  // _publish_geometry
  placedb_.total_movable_node_area = state.movable;
  placedb_.total_filler_node_area = state.filler;
  {
    torch::NoGradGuard no_grad;
    data_.geom.node_areas.copy_(data_.geom.node_size_x * data_.geom.node_size_y);
    // Occupancy is a lower bound on the density target.
    data_.geom.target_density.clamp_min_(state.density());
    data_.geom.sorted_node_map.copy_(
        torch::argsort(data_.geom.node_size_x.slice(0, 0, placedb_.num_movable_nodes())).to(torch::kInt32));
  }
  const auto host_x = data_.geom.node_size_x.detach().cpu().contiguous();
  const auto host_y = data_.geom.node_size_y.detach().cpu().contiguous();
  placedb_.node_size_x = std::vector<float>(host_x.data_ptr<float>(), host_x.data_ptr<float>() + host_x.numel());
  placedb_.node_size_y = std::vector<float>(host_y.data_ptr<float>(), host_y.data_ptr<float>() + host_y.numel());
  model.refresh_after_geometry_change();
  return state;
}

double sizing_restore_relative_tolerance(
    const dreamplace::IncrementalSizingEngine::EarlyStopConfig* early_stop) {
  constexpr double kExactRelTol = 1.0e-5;
  if (!early_stop) return kExactRelTol;
  const double arc_tol =
      std::isfinite(early_stop->relative_arc_delay_tolerance) ? early_stop->relative_arc_delay_tolerance : 0.0;
  const double slew_tol =
      std::isfinite(early_stop->relative_slew_tolerance) ? early_stop->relative_slew_tolerance : 0.0;
  const double arr_tol =
      std::isfinite(early_stop->relative_arrival_tolerance) ? early_stop->relative_arrival_tolerance : 0.0;
  const double max_early_stop_rel_tol = std::max({0.0, arc_tol, slew_tol, arr_tol});
  return std::max(kExactRelTol, 5.0 * max_early_stop_rel_tol);
}

}  // namespace ecc_placeopt::flows
