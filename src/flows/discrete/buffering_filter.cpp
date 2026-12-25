#include <ecc_placeopt/runtime_profile.h>
// Port of dreamplace/flows/discrete/buffering_filter.py and
// ops/buffer_insertion/incremental_candidate_refresh.py.

#include <ecc_placeopt/flows/discrete/buffering_filter.h>
#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/place_obj.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace ecc_placeopt::flows {

using Json = Params::Json;

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

int64_t py_round(double value) {
  return static_cast<int64_t>(std::nearbyint(value));
}

template <typename T>
std::vector<T> to_vec(const torch::Tensor& t, torch::ScalarType dtype) {
  if (!t.defined() || t.numel() == 0) return {};
  auto c = t.detach().cpu().to(dtype).contiguous();
  return std::vector<T>(c.data_ptr<T>(), c.data_ptr<T>() + c.numel());
}

Json snapshot_objective_terms(PlaceObj& model, const ops::TimingMetrics& metrics,
                              double candidate_loss) {
  torch::NoGradGuard guard;
  // The PlaceObj terms explain the electrical metrics and gate policy. The
  // candidate objective is -TNS, independent of those coefficients.
  model.timing_loss(metrics);
  const auto& terms = model.last_timing_objective_terms;
  double slew = 0.0, cap = 0.0;
  std::tie(slew, cap) = candidate_objective_electrical_metrics(
      terms,
      model.op_collections().timing_propagation_op->last_total_slew_violation,
      model.op_collections().timing_propagation_op->last_total_cap_violation);
  return {{"objective", "negative_tns_ps"},
          {"total_loss", candidate_loss},
          {"wns", metrics.wns.detach().item<double>()},
          {"tns", metrics.tns.detach().item<double>()},
          {"slew", slew},
          {"cap", cap},
          {"terms", terms.to_json()}};
}

std::tuple<double, double, double, int64_t> restore_key(
    double loss, double slew, double cap, double wns, int64_t round) {
  auto fin = [](double v) { return std::isfinite(v) ? v : 0.0; };
  return {loss, fin(slew) + fin(cap), -fin(wns), round};
}

}  // namespace

torch::Tensor compute_candidate_drive_type_allowed(
    const ops::CandidateSet& candidates, const ops::BufferDriveLibrary& drive_library) {
  const int64_t num_candidates = static_cast<int64_t>(candidates.candidates.size());
  const int64_t num_drives = static_cast<int64_t>(drive_library.drives.size());
  auto allowed = torch::ones({num_candidates, num_drives}, torch::kBool);
  if (num_candidates == 0 || num_drives == 0) return allowed;

  bool all_inf = true;
  for (const auto& d : drive_library.drives) {
    if (std::isfinite(d.target_load)) {
      all_inf = false;
      break;
    }
  }
  if (all_inf) return allowed;

  const auto& packed = candidates.packed;
  const auto topo = to_vec<int64_t>(packed.net_flat_topo_sort, torch::kLong);
  const auto edge_start = to_vec<int64_t>(packed.edge_start, torch::kLong);
  const auto flat_to = to_vec<int64_t>(packed.flat_pin_to, torch::kLong);
  const auto edge_cap = to_vec<double>(packed.edge_capacitance, torch::kFloat64);
  const auto node_cap = to_vec<double>(packed.node_capacitance, torch::kFloat64);
  const auto cand_node = to_vec<int64_t>(packed.candidate_node_id, torch::kLong);

  const size_t num_nodes = node_cap.size();
  std::vector<double> subtree_cap(num_nodes, 0.0);
  for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
    const int64_t u = *it;
    if (u < 0 || static_cast<size_t>(u) >= num_nodes) continue;
    double cap = node_cap[static_cast<size_t>(u)];
    const int64_t e0 = edge_start[static_cast<size_t>(u)];
    const int64_t e1 = edge_start[static_cast<size_t>(u) + 1];
    for (int64_t e = e0; e < e1; ++e) {
      const int64_t c = flat_to[static_cast<size_t>(e)];
      if (c >= 0 && static_cast<size_t>(c) < num_nodes) {
        cap += edge_cap[static_cast<size_t>(c)] + subtree_cap[static_cast<size_t>(c)];
      }
    }
    subtree_cap[static_cast<size_t>(u)] = cap;
  }

  auto acc = allowed.accessor<bool, 2>();
  for (int64_t r = 0; r < num_candidates; ++r) {
    const int64_t u = cand_node[static_cast<size_t>(r)];
    if (u < 0 || static_cast<size_t>(u) >= num_nodes) continue;
    const double load = std::max(0.0, subtree_cap[static_cast<size_t>(u)] - node_cap[static_cast<size_t>(u)]);
    for (int64_t d = 0; d < num_drives; ++d) {
      acc[r][d] = (load <= drive_library.drives[static_cast<size_t>(d)].target_load);
    }
  }
  return allowed;
}

IncrementalBufferingGate::IncrementalBufferingGate(
    PlaceObj& model, const MacroPlaceDB& placedb, PlaceDataCollection& data,
    const PlaceOptConfig& cfg, const torch::Tensor& pos,
    const ops::SizingWindowGeometry* geometry, double capacity,
    IncrementalSizingCache* owner_cache)
    : model_(model),
      placedb_(placedb),
      data_(data),
      cfg_(cfg),
      pos_(pos),
      geometry_(geometry),
      capacity_(capacity),
      owner_cache_(owner_cache) {}

std::optional<std::string> IncrementalBufferingGate::check_available(int64_t preexisting_virtual_count) {
  if (!static_check_done_) {
    static_check_done_ = true;
    if (!cfg_.discrete.timing_buffering_incremental_commit) {
      static_skip_reason_ = "disabled";
    } else if (placedb_.gr_sizing != nullptr) {
      static_skip_reason_ = "gr_route_snapshot_active";
    } else {
      static_skip_reason_ = common_incremental_sta_skip_reason(cfg_, model_);
    }
  }
  if (static_skip_reason_) return static_skip_reason_;
  if (preexisting_virtual_count > 0) return "preexisting_virtual_buffers";
  return std::nullopt;
}

std::shared_ptr<dreamplace::IncrementalSizingEngine> IncrementalBufferingGate::ensure_engine(double& build_ms) {
  if (engine_) {
    build_ms = 0.0;
    return engine_;
  }
  const auto started = std::chrono::steady_clock::now();
  engine_ = build_fresh_incremental_sizing_engine(model_, placedb_, data_, cfg_, pos_);
  build_ms = elapsed_ms(started);
  return engine_;
}

dreamplace::IncrementalSizingEngine::EvalPolicy IncrementalBufferingGate::build_policy(
    std::optional<double> capacity_override) const {
  const auto& timing = *model_.op_collections().timing_propagation_op;
  const int num_pins = static_cast<int>(timing.num_pins);
  const int num_cells = static_cast<int>(data_.sizing.cell_id_2_arc_id_start.numel()) - 1;
  const double cap = capacity_override ? *capacity_override : capacity_;
  if (!cached_policy_.has_value()
      || static_cast<int>(cached_policy_->slew_pin_mask.size()) != num_pins
      || static_cast<int>(cached_policy_->cell_width.size()) != num_cells) {
    cached_policy_.emplace();
    fill_sizing_eval_policy_for_model(
        model_, placedb_, data_, cfg_, geometry_, cap, num_pins, num_cells, *cached_policy_);
    cached_policy_->virtual_area = 0.0;
    return *cached_policy_;
  }
  const auto enabled = model_.timing_objective_lane_enabled_terms();
  auto term_weight = [&](const std::string& name, double weight) {
    if (std::find(enabled.begin(), enabled.end(), name) == enabled.end()) return 0.0;
    return model_.timing_grad_balance_scales_term(name) ? weight * model_.timing_grad_balance_weight : weight;
  };
  cached_policy_->wns_coeff = model_.timing_wns_coeff;
  cached_policy_->tns_coeff = model_.timing_tns_coeff;
  cached_policy_->timing_weight = term_weight("timing", 1.0);
  cached_policy_->slew_weight = term_weight("slew", model_.timing_slew_weight);
  cached_policy_->cap_weight = term_weight("cap", model_.timing_cap_weight);
  cached_policy_->leakage_weight = term_weight("leakage", model_.timing_leakage_weight);
  cached_policy_->loss_tolerance = 0.0;
  cached_policy_->setup_margin_ps = 1000.0 * cfg_.timing.timing_setup_margin_ns;
  cached_policy_->capacity = cap;
  cached_policy_->virtual_area = 0.0;
  return *cached_policy_;
}

torch::Tensor IncrementalBufferingGate::allowed_typed_actions(
    const ops::BufferState& state, const torch::Tensor& base_allowed) const {
  if (!rejected_typed_actions_.defined()) return base_allowed;
  auto rej = rejected_typed_actions_.to(state.activation.device(), torch::kBool);
  if (!base_allowed.defined()) return ~rej;
  return base_allowed.to(rej.device(), torch::kBool) & ~rej;
}

FilteredCandidateTransition IncrementalBufferingGate::filter_candidate_transition(
    const ops::CandidateSet& candidates, const ops::BufferState& state,
    const ops::BufferDriveLibrary& drive_library,
    const ops::CandidateScheduleTransition& transition,
    const std::vector<int64_t>& cpp_net_ids,
    const std::vector<int64_t>& cpp_parent_vertices,
    const std::vector<std::vector<int64_t>>& cpp_child_vertices,
    std::optional<double> capacity_override) {
  ECC_PLACEOPT_PROFILE_SCOPE("buffering.incremental_gate");
  FilteredCandidateTransition out;
  out.transition = transition;

  if (const auto reason = check_available()) {
    if (*reason != "disabled") {
      out.report = {{"status", "skipped"}, {"reason", *reason}};
    }
    return out;
  }

  const int64_t n_sel = transition.accepted_count();
  if (n_sel == 0) {
    out.report = {
        {"status", "ok"},
        {"input_count", 0},
        {"evaluated_count", 0},
        {"accepted_count", 0},
        {"rejected_area_count", 0},
        {"rejected_area_indices", Json::array()},
        {"rejected_loss_count", 0},
        {"elapsed_ms", 0.0},
    };
    return out;
  }

  const auto started = std::chrono::steady_clock::now();
  const auto rows = to_vec<int64_t>(transition.selected_candidate_indices, torch::kLong);
  const auto dtypes = to_vec<int64_t>(transition.selected_drive_type_ids, torch::kLong);

  std::vector<dreamplace::IncrementalSizingEngine::BufferActionSpec> specs;
  specs.reserve(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    const int64_t r = rows[i];
    const int64_t dt = dtypes[i];
    const auto& cand = candidates.candidates.at(static_cast<size_t>(r));
    dreamplace::IncrementalSizingEngine::BufferActionSpec spec;
    spec.net_id = (!cpp_net_ids.empty() && static_cast<size_t>(r) < cpp_net_ids.size())
                      ? static_cast<int>(cpp_net_ids[static_cast<size_t>(r)])
                      : static_cast<int>(cand.net_id);
    spec.parent_vertex = (!cpp_parent_vertices.empty() && static_cast<size_t>(r) < cpp_parent_vertices.size())
                             ? static_cast<int>(cpp_parent_vertices[static_cast<size_t>(r)])
                             : static_cast<int>(cand.parent_node_id);
    if (!cpp_child_vertices.empty() && static_cast<size_t>(r) < cpp_child_vertices.size()) {
      for (const int64_t cv : cpp_child_vertices[static_cast<size_t>(r)]) {
        spec.child_vertices.push_back(static_cast<int>(cv));
      }
    } else if (cand.child_node_id >= 0) {
      spec.child_vertices.push_back(static_cast<int>(cand.child_node_id));
    }
    spec.split_ratio = cand.split_ratio;
    spec.target_cell_id = static_cast<int>(drive_library.drives.at(static_cast<size_t>(dt)).cell_id);
    spec.has_xy_dbu = true;
    spec.x_dbu = static_cast<double>(cand.x_dbu);
    spec.y_dbu = static_cast<double>(cand.y_dbu);
    specs.push_back(std::move(spec));
  }

  double build_ms = 0.0;
  auto engine = ensure_engine(build_ms);
  const auto eval = engine->evaluateRankedBufferCandidates(specs, build_policy(capacity_override));
  last_area_ = eval.final_area;

  std::vector<uint8_t> accepted_flags(rows.size(), 0);
  std::vector<uint8_t> rejected_area_flags(rows.size(), 0);
  for (int idx : eval.accepted_indices) {
    if (idx >= 0 && static_cast<size_t>(idx) < rows.size()) accepted_flags[static_cast<size_t>(idx)] = 1;
  }
  for (int idx : eval.rejected_area_indices) {
    if (idx >= 0 && static_cast<size_t>(idx) < rows.size()) rejected_area_flags[static_cast<size_t>(idx)] = 1;
  }
  std::unordered_map<int, dreamplace::IncrementalSizingEngine::AcceptedBufferAction> action_by_spec;
  action_by_spec.reserve(eval.accepted_actions.size() * 2 + 1);
  for (const auto& act : eval.accepted_actions) action_by_spec[act.spec_index] = act;

  std::vector<int64_t> keep_vec;
  keep_vec.reserve(eval.accepted_indices.size());
  for (const int spec_i : eval.accepted_indices) {
    keep_vec.push_back(spec_i);
    const int64_t r = rows[static_cast<size_t>(spec_i)];
    const int64_t dt = dtypes[static_cast<size_t>(spec_i)];
    const auto& cand = candidates.candidates.at(static_cast<size_t>(r));
    AcceptedCandidateActionInfo info;
    info.row_idx = r;
    info.candidate_id = cand.candidate_id;
    info.orig_net_id = cand.net_id;
    info.drive_type_id = dt;
    info.spec_index = spec_i;
    auto it = action_by_spec.find(spec_i);
    if (it != action_by_spec.end()) {
      info.buf_node = it->second.buf_node;
      info.p_in = it->second.p_in;
      info.p_out = it->second.p_out;
      info.v_in = it->second.v_in;
      info.v_out = it->second.v_out;
      info.active_net = it->second.active_net;
      info.new_net = it->second.new_net;
      info.target_cell_id = it->second.target_cell_id;
      info.x_dbu = it->second.x_dbu;
      info.y_dbu = it->second.y_dbu;
    }
    out.accepted_infos.push_back(std::move(info));
  }
  out.dirty_nets = eval.dirty_nets;

  auto keep = torch::tensor(keep_vec, torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU));
  auto next_activations = transition.next_activations.detach().clone();
  std::vector<int64_t> zero_rows, zero_dtypes;
  zero_rows.reserve(rows.size() - eval.accepted_indices.size());
  zero_dtypes.reserve(rows.size() - eval.accepted_indices.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    if (!accepted_flags[i]) {
      zero_rows.push_back(rows[i]);
      zero_dtypes.push_back(dtypes[i]);
    }
  }
  if (!zero_rows.empty()) {
    auto idx_opts = torch::TensorOptions().dtype(torch::kLong).device(next_activations.device());
    auto zr = torch::tensor(zero_rows, torch::kLong).to(idx_opts);
    auto zd = torch::tensor(zero_dtypes, torch::kLong).to(idx_opts);
    next_activations.index_put_({zr, zd}, 0.0);
  }
  auto sel_rows = transition.selected_candidate_indices.to(torch::kCPU).index_select(0, keep);
  auto sel_types = transition.selected_drive_type_ids.to(torch::kCPU).index_select(0, keep);
  out.transition = {
      next_activations,
      sel_rows.to(transition.selected_candidate_indices.device()),
      sel_types.to(transition.selected_drive_type_ids.device()),
      transition.selected_net_indices.to(torch::kCPU).index_select(0, keep).to(transition.selected_net_indices.device()),
      transition.selected_candidate_ids.to(torch::kCPU).index_select(0, keep).to(transition.selected_candidate_ids.device()),
      transition.selected_raw_grads.to(torch::kCPU).index_select(0, keep).to(transition.selected_raw_grads.device()),
      transition.selected_predicted_improvements.to(torch::kCPU).index_select(0, keep).to(transition.selected_predicted_improvements.device()),
      transition.affected_net_count,
      transition.eligible_net_count,
      transition.prefix_size,
      transition.positive_prefix_count,
  };

  if (!eval.accepted_indices.empty() && owner_cache_) {
    owner_cache_->valid = false;
    owner_cache_->engine.reset();
  }

  for (size_t i = 0; i < rows.size(); ++i) {
    if (!accepted_flags[i] && !rejected_area_flags[i]) {
      if (!rejected_typed_actions_.defined()) {
        rejected_typed_actions_ = torch::zeros(state.activation.sizes(), torch::kBool);
      }
      rejected_typed_actions_.accessor<bool, 2>()[rows[i]][dtypes[i]] = true;
    }
  }

  out.report = {
      {"status", eval.status},
      {"input_count", eval.input_count},
      {"evaluated_count", eval.evaluated_count},
      {"accepted_count", eval.accepted_count},
      {"rejected_area_count", eval.rejected_area_count},
      {"rejected_area_indices", eval.rejected_area_indices},
      {"rejected_loss_count", eval.rejected_loss_count},
      {"skipped_invalid_count", eval.skipped_invalid_count},
      {"initial_loss", eval.initial_loss},
      {"final_loss", eval.final_loss},
      {"initial_wns_ps", eval.initial_wns_ps},
      {"final_wns_ps", eval.final_wns_ps},
      {"initial_tns_ps", eval.initial_tns_ps},
      {"final_tns_ps", eval.final_tns_ps},
      {"initial_area", eval.initial_area},
      {"final_area", eval.final_area},
      {"capacity", eval.capacity},
      {"dirty_nets", eval.dirty_nets},
      {"elapsed_ms", eval.elapsed_ms},
      {"cache_hit", false},
      {"engine_build_ms", build_ms},
      {"total_filter_ms", elapsed_ms(started)},
  };
  return out;
}

std::vector<dreamplace::IncrementalSizingEngine::RebuiltSubnetTree>
IncrementalBufferingGate::refresh_dirty_subnets(const std::vector<int>& dirty_nets) {
  if (dirty_nets.empty() || !engine_) return {};
  return engine_->refreshDirtySubnetSteinerTrees(dirty_nets);
}

void IncrementalBufferingGate::remap_rejection_masks(
    int64_t num_candidates, int64_t num_drives,
    const std::unordered_map<int64_t, int64_t>& old_to_new_rows,
    const std::set<int64_t>& dirty_orig_nets,
    const std::vector<int64_t>& new_candidate_orig_nets) {
  if (!rejected_typed_actions_.defined()) return;
  auto new_mask = torch::zeros({num_candidates, num_drives}, torch::kBool);
  auto old_acc = rejected_typed_actions_.accessor<bool, 2>();
  auto new_acc = new_mask.accessor<bool, 2>();
  for (const auto& [old_row, new_row] : old_to_new_rows) {
    if (dirty_orig_nets.count(new_candidate_orig_nets.at(static_cast<size_t>(new_row)))) continue;
    for (int64_t d = 0; d < num_drives && d < rejected_typed_actions_.size(1); ++d) {
      new_acc[new_row][d] = old_acc[old_row][d];
    }
  }
  rejected_typed_actions_ = std::move(new_mask);
}

IncrementalCandidateSession::IncrementalCandidateSession(
    CandidateBufferRuntime& runtime, PlaceObj& model, const MacroPlaceDB& placedb,
    const PlaceOptConfig& cfg, IncrementalBufferingGate& gate, torch::Tensor drive_type_allowed)
    : runtime_(runtime),
      model_(model),
      placedb_(placedb),
      cfg_(cfg),
      gate_(gate),
      drive_type_allowed_(std::move(drive_type_allowed)) {
  max_per_segment_ = std::max<int64_t>(1, cfg_.discrete.buffering_max_repeaters_per_segment);
  dbu_ = placedb_.dbu > 0.0 ? placedb_.dbu : 1000.0;
  for (const auto& cand : runtime_.candidates.candidates) {
    next_candidate_id_ = std::max(next_candidate_id_, cand.candidate_id + 1);
  }
  const auto sinks = to_vec<int64_t>(runtime_.candidates.packed.sink_pin_id, torch::kLong);
  const auto sink_nodes = to_vec<int64_t>(runtime_.candidates.packed.sink_node_id, torch::kLong);
  const auto node_caps = to_vec<double>(runtime_.candidates.packed.node_capacitance, torch::kFloat64);
  for (size_t i = 0; i < sinks.size(); ++i) {
    orig_pin_cap_[sinks[i]] = node_caps.at(static_cast<size_t>(sink_nodes[i]));
  }
}

IncrementalCandidateSession::SchedulingGroups IncrementalCandidateSession::scheduling_groups() const {
  if (cpp_net_id_by_candidate_.empty()) {
    return {runtime_.candidates.packed.net_ids.cpu(), runtime_.candidates.candidate_net_index.cpu()};
  }
  auto [net_ids, row_groups, counts] = torch::_unique2(
      torch::tensor(cpp_net_id_by_candidate_, torch::kLong), /*sorted=*/true, /*return_inverse=*/true);
  return {net_ids, row_groups};
}

IncrementalCandidateSession::DirtyNetPack IncrementalCandidateSession::build_dirty_net_pack(
    int64_t orig_net_id,
    const std::unordered_map<int64_t, OrigNetLookupEntry>& orig_net_lookup) {
  DirtyNetPack pack;
  pack.orig_net_id = orig_net_id;
  const int64_t num_dtypes = static_cast<int64_t>(runtime_.drive_library.drives.size());
  std::vector<double> target_loads;
  target_loads.reserve(static_cast<size_t>(num_dtypes));
  for (const auto& d : runtime_.drive_library.drives) target_loads.push_back(d.target_load);

  // Locate original net metadata and preserved driver arrival/slew in O(1).
  if (auto it = orig_net_lookup.find(orig_net_id); it != orig_net_lookup.end()) {
    pack.driver_pin_id = it->second.driver_pin_id;
    pack.driver_arrival = it->second.driver_arrival;
    pack.driver_slew = it->second.driver_slew;
  }

  const auto& cid_map = subnets_by_orig_.at(orig_net_id);
  auto& locked_list = locked_buffers_by_orig_[orig_net_id];
  std::unordered_map<int64_t, LockedBufferInfo*> buf_by_pin_in;
  std::unordered_map<int64_t, int64_t> subnet_by_p_out;
  for (auto& lb : locked_list) {
    buf_by_pin_in[lb.p_in] = &lb;
    subnet_by_p_out[lb.p_out] = lb.downstream_subnet;
  }
  for (const auto& [cid, tree] : cid_map) {
    if (tree.driver_pin_id >= 0) subnet_by_p_out[tree.driver_pin_id] = cid;
  }

  int64_t root_cid = orig_net_id;
  if (!cid_map.count(root_cid)) {
    for (const auto& [cid, tree] : cid_map) {
      if (tree.driver_pin_id == pack.driver_pin_id) {
        root_cid = cid;
        break;
      }
    }
  }

  auto add_compact = [&](int64_t parent, double er, double ec, double ncap, int64_t orig_pin) -> int64_t {
    const int64_t idx = static_cast<int64_t>(pack.local_parent.size());
    pack.local_parent.push_back(parent);
    pack.edge_r.push_back(er);
    pack.edge_c.push_back(ec);
    pack.node_cap.push_back(ncap);
    pack.flat_topo_node_id.push_back(orig_pin);
    return idx;
  };

  struct SubnetAnalysis {
    std::unordered_map<int, size_t> k_of_gv;
    std::unordered_map<int, std::vector<int>> children_gv;
    std::unordered_map<int, std::vector<int64_t>> direct_sinks;
    std::unordered_map<int, double> direct_edge_load;
  };
  std::unordered_map<int64_t, SubnetAnalysis> subnet_analysis;
  std::unordered_set<int64_t> visited_subnets;
  // Refresh downstream sinks and topological depth bottom-up across locked buffers so
  // ancestor buffers retain the full leaf load partition when downstream subnets split.
  std::function<std::pair<std::vector<int64_t>, double>(int64_t, int64_t)> visit_subnet =
      [&](int64_t cid, int64_t buf_depth) -> std::pair<std::vector<int64_t>, double> {
    if (!visited_subnets.insert(cid).second || !cid_map.count(cid)) return {{}, 0.0};
    const auto& tree = cid_map.at(cid);
    auto& sa = subnet_analysis[cid];
    const size_t n_vtx = tree.topo.size();
    for (size_t k = 0; k < n_vtx; ++k) sa.k_of_gv[tree.topo[k]] = k;
    for (size_t k = 0; k < n_vtx; ++k) {
      const int gv = tree.topo[k];
      const int p_gv = tree.parent[k];
      sa.children_gv.try_emplace(gv);
      if (p_gv >= 0 && sa.k_of_gv.count(p_gv)) sa.children_gv[p_gv].push_back(gv);
    }

    for (auto it = tree.topo.rbegin(); it != tree.topo.rend(); ++it) {
      const int gv = *it;
      const size_t k = sa.k_of_gv.at(gv);
      const int vp = tree.vertex_pin_id[k];
      std::vector<int64_t> pins;
      double load = 0.0;
      if (vp >= 0 && vp != tree.driver_pin_id) {
        if (auto bit = buf_by_pin_in.find(vp); bit != buf_by_pin_in.end()) {
          LockedBufferInfo* lb = bit->second;
          auto sit = subnet_by_p_out.find(lb->p_out);
          if (sit != subnet_by_p_out.end()) {
            auto [child_sinks, child_load] = visit_subnet(sit->second, buf_depth + 1);
            (void)child_load;
            lb->record.tree_depth = buf_depth;
            if (!child_sinks.empty()) lb->record.downstream_pin_ids = std::move(child_sinks);
          } else {
            lb->record.tree_depth = buf_depth;
          }
          pins = lb->record.downstream_pin_ids;
          load += runtime_.drive_library.drives.at(static_cast<size_t>(lb->drive_type_id)).input_cap;
        } else if (vp < placedb_.num_pins()) {
          pins.push_back(vp);
          auto cp = orig_pin_cap_.find(vp);
          if (cp != orig_pin_cap_.end()) load += cp->second;
        }
      }
      for (const int ch : sa.children_gv[gv]) {
        const size_t ck = sa.k_of_gv.at(ch);
        load += tree.edge_c[ck] + sa.direct_edge_load[ch];
        const auto& cp = sa.direct_sinks[ch];
        pins.insert(pins.end(), cp.begin(), cp.end());
      }
      std::sort(pins.begin(), pins.end());
      pins.erase(std::unique(pins.begin(), pins.end()), pins.end());
      sa.direct_sinks[gv] = std::move(pins);
      sa.direct_edge_load[gv] = load;
    }

    const int root_gv = tree.topo.empty() ? tree.root_vertex : tree.topo[0];
    return {sa.direct_sinks.count(root_gv) ? sa.direct_sinks.at(root_gv) : std::vector<int64_t>{},
            sa.direct_edge_load.count(root_gv) ? sa.direct_edge_load.at(root_gv) : 0.0};
  };
  if (cid_map.count(root_cid)) visit_subnet(root_cid, 0);

  std::unordered_set<int64_t> stitched_subnets;
  std::function<void(int64_t, int64_t, int64_t)> stitch_subnet = [&](int64_t cid, int64_t parent_compact_for_root, int64_t buf_depth) {
    if (!stitched_subnets.insert(cid).second || !subnet_analysis.count(cid)) return;
    const auto& tree = cid_map.at(cid);
    auto& sa = subnet_analysis.at(cid);
    auto& k_of_gv = sa.k_of_gv;
    auto& children_gv = sa.children_gv;
    auto& direct_sinks = sa.direct_sinks;
    auto& direct_edge_load = sa.direct_edge_load;

    const int root_gv = tree.topo.empty() ? tree.root_vertex : tree.topo[0];
    std::unordered_map<int, int64_t> local_compact_of_gv;
    int64_t root_compact = parent_compact_for_root;
    if (root_compact < 0) {
      const int root_vp = tree.vertex_pin_id.at(k_of_gv.at(root_gv));
      root_compact = add_compact(-1, 0.0, 0.0, 0.0, (root_vp >= 0 && root_vp < placedb_.num_pins()) ? root_vp : -1);
    }
    local_compact_of_gv[root_gv] = root_compact;

    std::deque<int> queue;
    queue.push_back(root_gv);
    while (!queue.empty()) {
      const int u_gv = queue.front();
      queue.pop_front();
      const int64_t u_compact = local_compact_of_gv.at(u_gv);
      const size_t uk = k_of_gv.at(u_gv);
      for (const int v_gv : children_gv[u_gv]) {
        const size_t vk = k_of_gv.at(v_gv);
        const double total_r = tree.edge_r[vk];
        const double total_c = tree.edge_c[vk];
        const int vp = tree.vertex_pin_id[vk];

        int64_t curr_parent = u_compact;
        double prev_ratio = 0.0;
        // A locked buffer occupies its endpoint; the wire feeding its input is still available.
        if (total_r > 0.0 || total_c > 0.0) {
          const auto& down_pins = direct_sinks[v_gv];
          if (!down_pins.empty()) {
            const int64_t p_orig = tree.vertex_pin_id[uk];
            const int64_t c_orig = vp;
            const bool rebuffer = cfg_.discrete.buffering_candidate_policy == CandidateSitePolicy::RebufferSites;
            const double x0 = tree.vertex_x_dbu[uk], y0 = tree.vertex_y_dbu[uk];
            const double x1 = tree.vertex_x_dbu[vk], y1 = tree.vertex_y_dbu[vk];
            const auto ratios = rebuffer ? ops::rebuffer_site_ratios(std::hypot(x1 - x0, y1 - y0), vp >= 0)
                                         : std::vector<double>{};
            const auto count = rebuffer ? static_cast<int64_t>(ratios.size()) : max_per_segment_;
            for (int64_t split_idx = 1; split_idx <= count; ++split_idx) {
              const double ratio = rebuffer ? ratios[split_idx - 1]
                  : static_cast<double>(split_idx) / static_cast<double>(max_per_segment_ + 1);
              const double delta = std::max(0.0, ratio - prev_ratio);
              const int64_t split_compact = add_compact(curr_parent, total_r * delta, total_c * delta, 0.0, -1);

              ops::BufferCandidate cand;
              cand.candidate_id = next_candidate_id_++;
              cand.net_id = orig_net_id;
              cand.parent_node_id = p_orig;
              cand.child_node_id = c_orig;
              cand.split_index = split_idx;
              cand.split_ratio = ratio;
              cand.tree_depth = buf_depth;
              cand.x_dbu = py_round(rebuffer ? x0 + (x1 - x0) * ratio : (1.0 - ratio) * x0 + ratio * x1);
              cand.y_dbu = py_round(rebuffer ? y0 + (y1 - y0) * ratio : (1.0 - ratio) * y0 + ratio * y1);
              cand.synthetic_node_id = -1 - cand.candidate_id;
              cand.downstream_pin_ids = down_pins;

              const double down_load = total_c * (1.0 - ratio) + direct_edge_load[v_gv];
              std::vector<uint8_t> allowed_row(static_cast<size_t>(num_dtypes), 1);
              for (int64_t dt = 0; dt < num_dtypes; ++dt) {
                allowed_row[static_cast<size_t>(dt)] = (down_load <= target_loads[static_cast<size_t>(dt)]) ? 1 : 0;
              }
              pack.candidates.push_back(std::move(cand));
              pack.candidate_local_node.push_back(split_compact);
              pack.candidate_cpp_net_id.push_back(cid);
              pack.candidate_cpp_parent.push_back(u_gv);
              pack.candidate_cpp_children.push_back({v_gv});
              pack.locked_drive_type.push_back(-1);
              pack.allowed.push_back(std::move(allowed_row));

              curr_parent = split_compact;
              prev_ratio = ratio;
            }
          }
        }

        const double rem_ratio = std::max(0.0, 1.0 - prev_ratio);
        if (auto bit = buf_by_pin_in.find(vp); bit != buf_by_pin_in.end()) {
          const LockedBufferInfo* lb = bit->second;
          // If FLUTE branches at the buffer input, only the output subnet crosses the buffer.
          const bool branches_at_input = !children_gv[v_gv].empty();
          const int64_t junction = add_compact(curr_parent, total_r * rem_ratio, total_c * rem_ratio, 0.0, -1);
          const int64_t buf_compact = branches_at_input ? add_compact(junction, 0.0, 0.0, 0.0, -1) : junction;
          local_compact_of_gv[v_gv] = junction;
          std::vector<uint8_t> allowed_row(static_cast<size_t>(num_dtypes), 0);
          if (0 <= lb->drive_type_id && lb->drive_type_id < num_dtypes) {
            allowed_row[static_cast<size_t>(lb->drive_type_id)] = 1;
          }
          pack.candidates.push_back(lb->record);
          pack.candidate_local_node.push_back(buf_compact);
          pack.candidate_cpp_net_id.push_back(cid);
          pack.candidate_cpp_parent.push_back(-1);
          pack.candidate_cpp_children.push_back({});
          pack.locked_drive_type.push_back(lb->drive_type_id);
          pack.allowed.push_back(std::move(allowed_row));
          if (auto sit = subnet_by_p_out.find(lb->p_out); sit != subnet_by_p_out.end()) {
            stitch_subnet(sit->second, buf_compact, buf_depth + 1);
          }
          if (branches_at_input) queue.push_back(v_gv);
        } else {
          const bool is_orig = (0 <= vp && vp < placedb_.num_pins());
          // A physical input can have Steiner children and still contributes its own load.
          const bool is_sink = is_orig && vp != tree.driver_pin_id;
          const double ncap = is_sink ? (orig_pin_cap_.count(vp) ? orig_pin_cap_.at(vp) : 0.0) : 0.0;
          const int64_t v_compact = add_compact(curr_parent, total_r * rem_ratio, total_c * rem_ratio, ncap, is_orig ? vp : -1);
          local_compact_of_gv[v_gv] = v_compact;
          if (is_sink) {
            pack.sink_local_id.push_back(v_compact);
            pack.sink_pin_id.push_back(vp);
          }
          queue.push_back(v_gv);
        }
      }
    }
  };

  stitch_subnet(root_cid, -1, 0);
  return pack;
}

Json IncrementalCandidateSession::refresh_round(
    const std::vector<AcceptedCandidateActionInfo>& accepted_infos,
    const std::vector<int>& dirty_nets) {
  ECC_PLACEOPT_PROFILE_SCOPE("buffering.incremental_refresh_round");
  if (dirty_nets.empty() || accepted_infos.empty()) {
    return {{"status", "skipped"}, {"reason", "no_dirty_subnets"}};
  }

  std::unordered_map<int64_t, size_t> old_row_by_cid;
  for (size_t r = 0; r < runtime_.candidates.candidates.size(); ++r) {
    old_row_by_cid[runtime_.candidates.candidates[r].candidate_id] = r;
  }

  for (const auto& info : accepted_infos) {
    if (info.orig_net_id < 0) continue;
    cpp_to_orig_net_[info.orig_net_id] = info.orig_net_id;
    if (info.active_net >= 0) cpp_to_orig_net_[info.active_net] = info.orig_net_id;
    if (info.new_net >= 0) cpp_to_orig_net_[info.new_net] = info.orig_net_id;
    const size_t old_r = old_row_by_cid.count(info.candidate_id)
                             ? old_row_by_cid.at(info.candidate_id)
                             : static_cast<size_t>(info.row_idx);
    ops::BufferCandidate base_rec = runtime_.candidates.candidates.at(old_r);
    base_rec.x_dbu = py_round(info.x_dbu);
    base_rec.y_dbu = py_round(info.y_dbu);
    locked_buffers_by_orig_[info.orig_net_id].push_back({
        info.candidate_id, info.drive_type_id, info.p_in, info.p_out,
        info.new_net, info.buf_node, std::move(base_rec)});
  }

  const auto rebuilt_trees = gate_.refresh_dirty_subnets(dirty_nets);
  std::set<int64_t> dirty_orig_nets;
  for (const auto& tree : rebuilt_trees) {
    const int64_t cid = tree.net_id;
    const int64_t orig_nid = cpp_to_orig_net_.count(cid) ? cpp_to_orig_net_.at(cid) : cid;
    subnets_by_orig_[orig_nid][cid] = tree;
    dirty_orig_nets.insert(orig_nid);
  }
  if (dirty_orig_nets.empty()) {
    return {{"status", "skipped"}, {"reason", "no_dirty_orig_nets"}};
  }

  // Splice untouched slices from old CandidateSet/PackedCandidateTopology with rebuilt dirty_packs.
  const auto& old_set = runtime_.candidates;
  const auto& old_p = old_set.packed;
  const auto old_net_ids = to_vec<int64_t>(old_p.net_ids, torch::kLong);
  const auto old_drv_arr = to_vec<double>(old_p.driver_arrival, torch::kFloat64);
  const auto old_drv_slew = to_vec<double>(old_p.driver_slew, torch::kFloat64);

  std::unordered_map<int64_t, OrigNetLookupEntry> orig_net_lookup;
  orig_net_lookup.reserve(old_set.nets.size() * 2 + 1);
  for (const auto& n : old_set.nets) {
    auto [it, inserted] = orig_net_lookup.try_emplace(n.net_id);
    if (inserted) it->second.driver_pin_id = n.driver_pin_id;
  }
  for (size_t i = 0; i < old_net_ids.size(); ++i) {
    auto& entry = orig_net_lookup[old_net_ids[i]];
    entry.driver_arrival = old_drv_arr[i];
    entry.driver_slew = old_drv_slew[i];
  }

  std::unordered_map<int64_t, DirtyNetPack> dirty_packs;
  dirty_packs.reserve(dirty_orig_nets.size() * 2 + 1);
  for (const int64_t orig_nid : dirty_orig_nets) {
    dirty_packs[orig_nid] = build_dirty_net_pack(orig_nid, orig_net_lookup);
  }

  const auto dtype = old_p.edge_resistance.scalar_type();
  const int64_t num_dtypes = static_cast<int64_t>(runtime_.drive_library.drives.size());
  const auto old_act_f64 = runtime_.state.activation.detach().cpu().to(torch::kFloat64).contiguous();
  const auto old_allowed_u8 = drive_type_allowed_.detach().cpu().to(torch::kUInt8).contiguous();
  const double* old_act_ptr = old_act_f64.numel() > 0 ? old_act_f64.data_ptr<double>() : nullptr;
  const uint8_t* old_allowed_ptr = old_allowed_u8.numel() > 0 ? old_allowed_u8.data_ptr<uint8_t>() : nullptr;

  const auto old_net_topo_start = to_vec<int64_t>(old_p.net_topo_start, torch::kLong);
  const auto old_net_edge_start = to_vec<int64_t>(old_p.net_edge_start, torch::kLong);
  const auto old_net_sink_start = to_vec<int64_t>(old_p.net_sink_start, torch::kLong);
  const auto old_net_cand_start = to_vec<int64_t>(old_p.net_candidate_start, torch::kLong);
  const auto old_flat_cand = to_vec<int64_t>(old_p.flat_candidate_by_net, torch::kLong);
  const auto old_topo_all = to_vec<int64_t>(old_p.net_flat_topo_sort, torch::kLong);

  const auto old_flat_topo_nid = to_vec<int64_t>(old_p.flat_topo_node_id, torch::kLong);
  const auto old_pin_fa = to_vec<int64_t>(old_p.pin_fa, torch::kLong);
  const auto old_edge_start_all = to_vec<int64_t>(old_p.edge_start, torch::kLong);
  const auto old_flat_pin_to = to_vec<int64_t>(old_p.flat_pin_to, torch::kLong);
  const auto old_node_level = to_vec<int64_t>(old_p.node_level, torch::kLong);
  const auto old_edge_p_orig = to_vec<int64_t>(old_p.edge_parent_node_id, torch::kLong);
  const auto old_edge_c_orig = to_vec<int64_t>(old_p.edge_child_node_id, torch::kLong);
  const auto old_edge_p_comp = to_vec<int64_t>(old_p.edge_parent_compact_id, torch::kLong);
  const auto old_edge_c_comp = to_vec<int64_t>(old_p.edge_child_compact_id, torch::kLong);
  const auto old_edge_r = to_vec<double>(old_p.edge_resistance, torch::kFloat64);
  const auto old_edge_c = to_vec<double>(old_p.edge_capacitance, torch::kFloat64);
  const auto old_node_c = to_vec<double>(old_p.node_capacitance, torch::kFloat64);
  const std::vector<uint8_t> old_static_mask =
      (old_p.static_rc_edge_mask.defined() && old_p.static_rc_edge_mask.numel() == old_p.node_capacitance.numel())
          ? to_vec<uint8_t>(old_p.static_rc_edge_mask, torch::kUInt8)
          : std::vector<uint8_t>(static_cast<size_t>(old_p.node_capacitance.numel()), 0);
  const auto old_drv_pin = to_vec<int64_t>(old_p.driver_pin_id, torch::kLong);
  const auto old_sink_node = to_vec<int64_t>(old_p.sink_node_id, torch::kLong);
  const auto old_sink_pin = to_vec<int64_t>(old_p.sink_pin_id, torch::kLong);
  const auto old_cand_node = to_vec<int64_t>(old_p.candidate_node_id, torch::kLong);

  const bool can_fast_copy_edges =
      old_edge_start_all.size() == old_pin_fa.size() + 1
      && old_node_level.size() == old_pin_fa.size()
      && old_edge_p_orig.size() == old_flat_pin_to.size()
      && old_edge_c_orig.size() == old_flat_pin_to.size()
      && old_edge_p_comp.size() == old_flat_pin_to.size()
      && old_edge_c_comp.size() == old_flat_pin_to.size();

  ops::CandidateSet new_set;
  new_set.nets = old_set.nets;
  auto& np = new_set.packed;
  np.topology_generation = old_p.topology_generation;

  // Pre-compute exact output sizes so all vectors allocate once (zero reallocations).
  const size_t num_nets = old_net_ids.size();
  size_t total_nodes = 0, total_edges = 0, total_sinks = 0, total_cands = 0;
  for (size_t n = 0; n < num_nets; ++n) {
    const int64_t nid = old_net_ids[n];
    const auto dit = dirty_packs.find(nid);
    if (dit != dirty_packs.end()) {
      const auto& dp = dit->second;
      const size_t ln = dp.local_parent.size();
      total_nodes += ln;
      total_edges += ln > 0 ? ln - 1 : 0;
      total_sinks += dp.sink_local_id.size();
      total_cands += dp.candidates.size();
    } else {
      total_nodes += static_cast<size_t>(old_net_topo_start[n + 1] - old_net_topo_start[n]);
      total_edges += static_cast<size_t>(old_net_edge_start[n + 1] - old_net_edge_start[n]);
      total_sinks += static_cast<size_t>(old_net_sink_start[n + 1] - old_net_sink_start[n]);
      total_cands += static_cast<size_t>(old_net_cand_start[n + 1] - old_net_cand_start[n]);
    }
  }

  std::vector<int64_t> net_ids, net_topo_start, net_edge_start, net_sink_start, net_cand_start;
  std::vector<int64_t> flat_topo_nid, edge_start, topo_sort, pin_fa, flat_pin_to, node_level, node_net_idx;
  std::vector<int64_t> edge_p_orig, edge_c_orig, edge_p_comp, edge_c_comp, edge_net_idx;
  std::vector<int64_t> sink_node, sink_net, sink_pin, drv_pin, flat_cand_by_net, cand_node, cand_net;
  std::vector<int64_t> cand_p_nid, cand_c_nid, new_cand_net_index, new_cand_orig_nets;
  std::vector<double> edge_r, edge_c, node_c, drv_arr, drv_slew, cand_ratio;
  std::vector<uint8_t> static_rc_mask;
  std::vector<int64_t> new_cpp_nets, new_cpp_parents;
  std::vector<std::vector<int64_t>> new_cpp_children;
  std::vector<double> new_act_flat;
  std::vector<uint8_t> new_allowed_flat;
  std::unordered_map<int64_t, int64_t> old_to_new_rows;

  net_ids.reserve(num_nets);
  net_topo_start.reserve(num_nets + 1); net_topo_start.push_back(0);
  net_edge_start.reserve(num_nets + 1); net_edge_start.push_back(0);
  net_sink_start.reserve(num_nets + 1); net_sink_start.push_back(0);
  net_cand_start.reserve(num_nets + 1); net_cand_start.push_back(0);
  drv_pin.reserve(num_nets); drv_arr.reserve(num_nets); drv_slew.reserve(num_nets);

  flat_topo_nid.reserve(total_nodes); edge_start.reserve(total_nodes + 1);
  topo_sort.reserve(total_nodes); pin_fa.reserve(total_nodes);
  node_level.reserve(total_nodes); node_net_idx.reserve(total_nodes);
  edge_r.reserve(total_nodes); edge_c.reserve(total_nodes);
  node_c.reserve(total_nodes); static_rc_mask.reserve(total_nodes);

  flat_pin_to.reserve(total_edges); edge_p_orig.reserve(total_edges);
  edge_c_orig.reserve(total_edges); edge_p_comp.reserve(total_edges);
  edge_c_comp.reserve(total_edges); edge_net_idx.reserve(total_edges);

  sink_node.reserve(total_sinks); sink_net.reserve(total_sinks); sink_pin.reserve(total_sinks);

  new_set.candidates.reserve(total_cands);
  flat_cand_by_net.reserve(total_cands); cand_node.reserve(total_cands); cand_net.reserve(total_cands);
  cand_p_nid.reserve(total_cands); cand_c_nid.reserve(total_cands); cand_ratio.reserve(total_cands);
  new_cand_net_index.reserve(total_cands); new_cand_orig_nets.reserve(total_cands);
  new_cpp_nets.reserve(total_cands); new_cpp_parents.reserve(total_cands); new_cpp_children.reserve(total_cands);
  new_act_flat.reserve(total_cands * static_cast<size_t>(num_dtypes));
  new_allowed_flat.reserve(total_cands * static_cast<size_t>(num_dtypes));
  old_to_new_rows.reserve(total_cands * 2 + 1);

  int64_t node_base = 0, edge_base = 0;
  for (size_t n = 0; n < num_nets; ++n) {
    const int64_t nid = old_net_ids[n];
    net_ids.push_back(nid);
    const auto dit = dirty_packs.find(nid);
    if (dit != dirty_packs.end()) {
      const auto& dp = dit->second;
      drv_pin.push_back(dp.driver_pin_id);
      drv_arr.push_back(dp.driver_arrival);
      drv_slew.push_back(dp.driver_slew);

      const int64_t local_nodes = static_cast<int64_t>(dp.local_parent.size());
      std::vector<std::vector<int64_t>> children(static_cast<size_t>(local_nodes));
      std::vector<int64_t> levels(static_cast<size_t>(local_nodes), 0);
      for (int64_t l = 0; l < local_nodes; ++l) {
        const int64_t p = dp.local_parent[static_cast<size_t>(l)];
        if (p >= 0) {
          children[static_cast<size_t>(p)].push_back(l);
          levels[static_cast<size_t>(l)] = levels[static_cast<size_t>(p)] + 1;
        }
      }
      // DFS preorder matches CandidateSet's compact order.
      std::vector<int64_t> stack{0};
      while (!stack.empty()) {
        const int64_t l = stack.back();
        stack.pop_back();
        topo_sort.push_back(node_base + l);
        for (auto it = children[static_cast<size_t>(l)].rbegin(); it != children[static_cast<size_t>(l)].rend(); ++it) {
          stack.push_back(*it);
        }
      }
      for (int64_t l = 0; l < local_nodes; ++l) {
        flat_topo_nid.push_back(dp.flat_topo_node_id[static_cast<size_t>(l)]);
        pin_fa.push_back(dp.local_parent[static_cast<size_t>(l)] < 0 ? -1 : node_base + dp.local_parent[static_cast<size_t>(l)]);
        edge_start.push_back(edge_base);
        for (const int64_t ch : children[static_cast<size_t>(l)]) {
          flat_pin_to.push_back(node_base + ch);
          edge_p_orig.push_back(dp.flat_topo_node_id[static_cast<size_t>(l)]);
          edge_c_orig.push_back(dp.flat_topo_node_id[static_cast<size_t>(ch)]);
          edge_p_comp.push_back(node_base + l);
          edge_c_comp.push_back(node_base + ch);
          edge_net_idx.push_back(static_cast<int64_t>(n));
          ++edge_base;
        }
        node_level.push_back(levels[static_cast<size_t>(l)]);
        node_net_idx.push_back(static_cast<int64_t>(n));
        edge_r.push_back(dp.edge_r[static_cast<size_t>(l)]);
        edge_c.push_back(dp.edge_c[static_cast<size_t>(l)]);
        node_c.push_back(dp.node_cap[static_cast<size_t>(l)]);
        static_rc_mask.push_back(1);
      }
      for (size_t s = 0; s < dp.sink_local_id.size(); ++s) {
        sink_node.push_back(node_base + dp.sink_local_id[s]);
        sink_net.push_back(nid);
        sink_pin.push_back(dp.sink_pin_id[s]);
      }
      for (size_t c = 0; c < dp.candidates.size(); ++c) {
        const int64_t new_row = static_cast<int64_t>(new_set.candidates.size());
        const auto old_it = old_row_by_cid.find(dp.candidates[c].candidate_id);
        if (old_it != old_row_by_cid.end()) {
          old_to_new_rows[static_cast<int64_t>(old_it->second)] = new_row;
        }
        new_set.candidates.push_back(dp.candidates[c]);
        new_cand_net_index.push_back(static_cast<int64_t>(n));
        new_cand_orig_nets.push_back(nid);
        flat_cand_by_net.push_back(dp.candidates[c].candidate_id);
        cand_node.push_back(node_base + dp.candidate_local_node[c]);
        cand_net.push_back(nid);
        cand_p_nid.push_back(dp.candidates[c].parent_node_id);
        cand_c_nid.push_back(dp.candidates[c].child_node_id);
        cand_ratio.push_back(dp.candidates[c].split_ratio);
        new_cpp_nets.push_back(dp.candidate_cpp_net_id[c]);
        new_cpp_parents.push_back(dp.candidate_cpp_parent[c]);
        new_cpp_children.push_back(dp.candidate_cpp_children[c]);
        const size_t act_base = new_act_flat.size();
        new_act_flat.resize(act_base + static_cast<size_t>(num_dtypes), 0.0);
        if (dp.locked_drive_type[c] >= 0 && dp.locked_drive_type[c] < num_dtypes) {
          new_act_flat[act_base + static_cast<size_t>(dp.locked_drive_type[c])] = 1.0;
        }
        for (int64_t d = 0; d < num_dtypes; ++d) {
          new_allowed_flat.push_back(dp.allowed[c][static_cast<size_t>(d)] != 0 ? uint8_t{1} : uint8_t{0});
        }
      }
      node_base += local_nodes;
    } else {
      const int64_t t0 = old_net_topo_start[n], t1 = old_net_topo_start[n + 1];
      const int64_t e0 = old_net_edge_start[n], e1 = old_net_edge_start[n + 1];
      const int64_t s0 = old_net_sink_start[n], s1 = old_net_sink_start[n + 1];
      const int64_t c0 = old_net_cand_start[n], c1 = old_net_cand_start[n + 1];
      drv_pin.push_back(old_drv_pin[n]);
      drv_arr.push_back(old_drv_arr[n]);
      drv_slew.push_back(old_drv_slew[n]);

      const int64_t shift = node_base - t0;
      const int64_t local_nodes = t1 - t0;
      // Preserve untouched topo slice shifted cleanly without per-net Tensor slicing.
      for (int64_t ti = t0; ti < t1; ++ti) {
        topo_sort.push_back(old_topo_all[static_cast<size_t>(ti)] + shift);
      }
      if (can_fast_copy_edges && old_edge_start_all[static_cast<size_t>(t0)] == e0
          && old_edge_start_all[static_cast<size_t>(t1)] == e1) {
        const int64_t edge_shift = edge_base - e0;
        flat_topo_nid.insert(flat_topo_nid.end(),
                             old_flat_topo_nid.begin() + t0, old_flat_topo_nid.begin() + t1);
        for (int64_t ov = t0; ov < t1; ++ov) {
          const int64_t op = old_pin_fa[static_cast<size_t>(ov)];
          pin_fa.push_back(op < 0 ? -1 : op + shift);
          edge_start.push_back(old_edge_start_all[static_cast<size_t>(ov)] + edge_shift);
        }
        node_level.insert(node_level.end(),
                          old_node_level.begin() + t0, old_node_level.begin() + t1);
        node_net_idx.insert(node_net_idx.end(), static_cast<size_t>(local_nodes), static_cast<int64_t>(n));
        edge_r.insert(edge_r.end(), old_edge_r.begin() + t0, old_edge_r.begin() + t1);
        edge_c.insert(edge_c.end(), old_edge_c.begin() + t0, old_edge_c.begin() + t1);
        node_c.insert(node_c.end(), old_node_c.begin() + t0, old_node_c.begin() + t1);
        static_rc_mask.insert(static_rc_mask.end(),
                              old_static_mask.begin() + t0, old_static_mask.begin() + t1);
        edge_p_orig.insert(edge_p_orig.end(),
                           old_edge_p_orig.begin() + e0, old_edge_p_orig.begin() + e1);
        edge_c_orig.insert(edge_c_orig.end(),
                           old_edge_c_orig.begin() + e0, old_edge_c_orig.begin() + e1);
        for (int64_t ei = e0; ei < e1; ++ei) {
          flat_pin_to.push_back(old_flat_pin_to[static_cast<size_t>(ei)] + shift);
          edge_p_comp.push_back(old_edge_p_comp[static_cast<size_t>(ei)] + shift);
          edge_c_comp.push_back(old_edge_c_comp[static_cast<size_t>(ei)] + shift);
        }
        edge_net_idx.insert(edge_net_idx.end(), static_cast<size_t>(e1 - e0), static_cast<int64_t>(n));
        edge_base += (e1 - e0);
      } else {
        std::vector<std::vector<int64_t>> children(static_cast<size_t>(local_nodes));
        std::vector<int64_t> levels(static_cast<size_t>(local_nodes), 0);
        for (int64_t l = 0; l < local_nodes; ++l) {
          const int64_t old_p = old_pin_fa[static_cast<size_t>(t0 + l)];
          if (old_p >= t0 && old_p < t1) {
            children[static_cast<size_t>(old_p - t0)].push_back(l);
            levels[static_cast<size_t>(l)] = levels[static_cast<size_t>(old_p - t0)] + 1;
          }
        }
        for (int64_t l = 0; l < local_nodes; ++l) {
          const int64_t ov = t0 + l;
          flat_topo_nid.push_back(old_flat_topo_nid[static_cast<size_t>(ov)]);
          const int64_t op = old_pin_fa[static_cast<size_t>(ov)];
          pin_fa.push_back(op < 0 ? -1 : op + shift);
          edge_start.push_back(edge_base);
          for (const int64_t ch : children[static_cast<size_t>(l)]) {
            flat_pin_to.push_back(node_base + ch);
            edge_p_orig.push_back(old_flat_topo_nid[static_cast<size_t>(ov)]);
            edge_c_orig.push_back(old_flat_topo_nid[static_cast<size_t>(t0 + ch)]);
            edge_p_comp.push_back(node_base + l);
            edge_c_comp.push_back(node_base + ch);
            edge_net_idx.push_back(static_cast<int64_t>(n));
            ++edge_base;
          }
          node_level.push_back(levels[static_cast<size_t>(l)]);
          node_net_idx.push_back(static_cast<int64_t>(n));
          edge_r.push_back(old_edge_r[static_cast<size_t>(ov)]);
          edge_c.push_back(old_edge_c[static_cast<size_t>(ov)]);
          node_c.push_back(old_node_c[static_cast<size_t>(ov)]);
          static_rc_mask.push_back(old_static_mask[static_cast<size_t>(ov)]);
        }
      }
      for (int64_t s = s0; s < s1; ++s) {
        sink_node.push_back(old_sink_node[static_cast<size_t>(s)] + shift);
        sink_net.push_back(nid);
        sink_pin.push_back(old_sink_pin[static_cast<size_t>(s)]);
      }
      const size_t stride = static_cast<size_t>(num_dtypes);
      for (int64_t ci = c0; ci < c1; ++ci) {
        const int64_t old_cid = old_flat_cand[static_cast<size_t>(ci)];
        const size_t old_r = old_row_by_cid.at(old_cid);
        const int64_t new_r = static_cast<int64_t>(new_set.candidates.size());
        old_to_new_rows[static_cast<int64_t>(old_r)] = new_r;
        const auto& rec = old_set.candidates[old_r];
        new_set.candidates.push_back(rec);
        new_cand_net_index.push_back(static_cast<int64_t>(n));
        new_cand_orig_nets.push_back(nid);
        flat_cand_by_net.push_back(rec.candidate_id);
        cand_node.push_back(old_cand_node[old_r] + shift);
        cand_net.push_back(nid);
        cand_p_nid.push_back(rec.parent_node_id);
        cand_c_nid.push_back(rec.child_node_id);
        cand_ratio.push_back(rec.split_ratio);
        new_cpp_nets.push_back(cpp_net_id_by_candidate_.empty() ? rec.net_id : cpp_net_id_by_candidate_.at(old_r));
        new_cpp_parents.push_back(cpp_parent_vertex_by_candidate_.empty() ? rec.parent_node_id : cpp_parent_vertex_by_candidate_.at(old_r));
        new_cpp_children.push_back(cpp_child_vertices_by_candidate_.empty()
                                       ? std::vector<int64_t>{rec.child_node_id}
                                       : cpp_child_vertices_by_candidate_.at(old_r));
        if (old_act_ptr != nullptr && stride > 0) {
          new_act_flat.insert(new_act_flat.end(), old_act_ptr + old_r * stride, old_act_ptr + (old_r + 1) * stride);
        }
        if (old_allowed_ptr != nullptr && stride > 0) {
          new_allowed_flat.insert(new_allowed_flat.end(), old_allowed_ptr + old_r * stride, old_allowed_ptr + (old_r + 1) * stride);
        }
      }
      node_base += local_nodes;
    }
    net_topo_start.push_back(node_base);
    net_edge_start.push_back(edge_base);
    net_sink_start.push_back(static_cast<int64_t>(sink_node.size()));
    net_cand_start.push_back(static_cast<int64_t>(new_set.candidates.size()));
  }
  edge_start.push_back(edge_base);

  auto tl = [](const std::vector<int64_t>& v) { return torch::tensor(v, torch::kLong); };
  auto tf = [&](const std::vector<double>& v) { return torch::tensor(v, torch::kFloat64).to(dtype); };
  np.net_ids = tl(net_ids);
  np.net_topo_start = tl(net_topo_start);
  np.net_edge_start = tl(net_edge_start);
  np.net_sink_start = tl(net_sink_start);
  np.net_candidate_start = tl(net_cand_start);
  np.flat_topo_node_id = tl(flat_topo_nid);
  np.edge_start = tl(edge_start);
  np.net_flat_topo_sort = tl(topo_sort);
  np.pin_fa = tl(pin_fa);
  np.flat_pin_to = tl(flat_pin_to);
  np.node_level = tl(node_level);
  np.node_net_index = tl(node_net_idx);
  np.edge_parent_node_id = tl(edge_p_orig);
  np.edge_child_node_id = tl(edge_c_orig);
  np.edge_parent_compact_id = tl(edge_p_comp);
  np.edge_child_compact_id = tl(edge_c_comp);
  np.edge_net_index = tl(edge_net_idx);
  np.edge_resistance = tf(edge_r);
  np.edge_capacitance = tf(edge_c);
  np.node_capacitance = tf(node_c);
  np.static_rc_edge_mask =
      torch::tensor(static_rc_mask, torch::TensorOptions().dtype(torch::kUInt8))
          .to(torch::kBool)
          .to(runtime_.state.activation.device());
  np.driver_arrival = tf(drv_arr);
  np.driver_slew = tf(drv_slew);
  np.sink_node_id = tl(sink_node);
  np.sink_net_index = tl(sink_net);
  np.sink_pin_id = tl(sink_pin);
  np.driver_pin_id = tl(drv_pin);
  np.candidate_node_id = tl(cand_node);
  np.candidate_net_id = tl(cand_net);
  np.flat_candidate_by_net = tl(flat_cand_by_net);
  np.candidate_parent_node_id = tl(cand_p_nid);
  np.candidate_child_node_id = tl(cand_c_nid);
  np.candidate_split_ratio = torch::tensor(cand_ratio, torch::kFloat64);
  new_set.candidate_net_index = tl(new_cand_net_index);

  const int64_t new_num_cands = static_cast<int64_t>(new_set.candidates.size());
  auto act_target_opts = torch::TensorOptions()
                             .dtype(runtime_.state.activation.scalar_type())
                             .device(runtime_.state.activation.device());
  auto new_act_tensor =
      (new_num_cands == 0 || num_dtypes == 0)
          ? torch::zeros({new_num_cands, num_dtypes}, act_target_opts).set_requires_grad(true)
          : torch::from_blob(new_act_flat.data(), {new_num_cands, num_dtypes}, torch::kFloat64)
                .clone()
                .to(runtime_.state.activation.device(), runtime_.state.activation.scalar_type())
                .set_requires_grad(true);
  drive_type_allowed_ =
      (new_num_cands == 0 || num_dtypes == 0)
          ? torch::ones({new_num_cands, num_dtypes}, torch::kBool)
          : torch::from_blob(new_allowed_flat.data(), {new_num_cands, num_dtypes}, torch::kUInt8)
                .to(torch::kBool)
                .clone();

  gate_.remap_rejection_masks(
      static_cast<int64_t>(new_set.candidates.size()), num_dtypes,
      old_to_new_rows, dirty_orig_nets, new_cand_orig_nets);

  runtime_.candidates = std::move(new_set);
  runtime_.state = ops::BufferState{std::move(new_act_tensor)};
  cpp_net_id_by_candidate_ = std::move(new_cpp_nets);
  cpp_parent_vertex_by_candidate_ = std::move(new_cpp_parents);
  cpp_child_vertices_by_candidate_ = std::move(new_cpp_children);

  install_candidate_provider_and_runner(runtime_, model_, true);
  model_.virtual_cell_density.reset();
  model_.clear_timing_geometry_cache();

  return {
      {"status", "ok"},
      {"dirty_subnet_count", rebuilt_trees.size()},
      {"dirty_orig_net_count", dirty_packs.size()},
      {"candidate_count", runtime_.candidates.candidates.size()},
  };
}

GatedCandidateRunResult run_gated_candidate_buffering_loop(
    CandidateBufferRuntime& runtime, PlaceObj& model, const MacroPlaceDB& placedb,
    const PlaceOptConfig& cfg, const torch::Tensor& pos,
    const ops::SizingWindowGeometry* geometry, double capacity,
    int64_t max_rounds, double selection_fraction,
    IncrementalSizingCache* owner_cache,
    RoundBudgetFn round_budget_fn,
    int64_t max_tier_attempts) {
  ECC_PLACEOPT_PROFILE_SCOPE("buffering.candidate_gated_loop");
  TORCH_CHECK(max_rounds > 0, "candidate buffering loop requires positive max_rounds");
  max_tier_attempts = std::max<int64_t>(1, max_tier_attempts);
  if (!runtime.provider) {
    install_candidate_provider_and_runner(runtime, model, false);
  }
  GatedCandidateRunResult result;

  IncrementalBufferingGate gate(
      model, placedb, model.data_collections(), cfg, pos, geometry, capacity, owner_cache);
  auto initial_allowed = compute_candidate_drive_type_allowed(runtime.candidates, runtime.drive_library);
  IncrementalCandidateSession session(runtime, model, placedb, cfg, gate, std::move(initial_allowed));
  const bool gate_active = !gate.check_available().has_value();

  const double setup_margin_ps = 1000.0 * cfg.timing.timing_setup_margin_ns;
  auto compute_buf_loss = [&](const ops::TimingMetrics& metrics) {
    if (setup_margin_ps > 0.0 && model.op_collections().timing_propagation_op) {
      const auto& slack = model.op_collections().timing_propagation_op->last_endpoint_slack_tensor;
      if (slack.defined() && slack.numel() > 0) {
        return -torch::clamp_max(slack - setup_margin_ps, 0.0).sum();
      }
    }
    return -metrics.tns;
  };
  auto eval_snapshot = [&](bool no_grad) {
    runtime.provider->set_state(runtime.state);
    if (no_grad) {
      torch::NoGradGuard guard;
      auto metrics = model.timing_obj(pos.detach(), std::string("lut_only"));
      auto loss = compute_buf_loss(metrics);
      TORCH_CHECK(torch::isfinite(loss).all().item<bool>(), "candidate buffering loss is non-finite");
      return std::pair{loss, metrics};
    }
    auto metrics = model.timing_obj(pos.detach(), std::string("lut_only"));
    auto loss = compute_buf_loss(metrics);
    TORCH_CHECK(torch::isfinite(loss).all().item<bool>(), "candidate buffering loss is non-finite");
    return std::pair{loss, metrics};
  };

  auto merge_tier_reports = [](const std::vector<Params::Json>& reps, int64_t total_acc,
                               const std::set<int>& dirty_set) -> Json {
    if (reps.size() == 1) return reps.front();
    Json merged = reps.back();
    for (const char* k : {"initial_loss", "initial_wns_ps", "initial_tns_ps", "initial_area", "cache_hit"}) {
      if (reps.front().contains(k)) merged[k] = reps.front()[k];
    }
    for (const char* k : {"input_count", "evaluated_count", "rejected_area_count",
                          "rejected_loss_count", "skipped_invalid_count"}) {
      int64_t s = 0;
      for (const auto& r : reps) s += r.value(k, int64_t{0});
      merged[k] = s;
    }
    for (const char* k : {"elapsed_ms", "engine_build_ms", "total_filter_ms"}) {
      double s = 0.0;
      for (const auto& r : reps) s += r.value(k, 0.0);
      merged[k] = s;
    }
    merged["tier_attempts"] = static_cast<int64_t>(reps.size());
    merged["accepted_count"] = total_acc;
    merged["dirty_nets"] = std::vector<int>(dirty_set.begin(), dirty_set.end());
    std::vector<int> merged_rej_area;
    int offset = 0;
    for (const auto& r : reps) {
      if (r.contains("rejected_area_indices")) {
        for (int idx : r["rejected_area_indices"].get<std::vector<int>>()) {
          merged_rej_area.push_back(offset + idx);
        }
      }
      offset += static_cast<int>(r.value("input_count", int64_t{0}));
    }
    merged["rejected_area_indices"] = merged_rej_area;
    return merged;
  };

  auto best_activation = runtime.state.activation.detach().clone();
  auto best_candidates = runtime.candidates;
  double best_loss = 0.0, best_slew = 0.0, best_cap = 0.0, best_wns = 0.0;
  bool have_best = false;
  int64_t total_scheduled = 0, total_accepted = 0;

  for (int64_t round = 0; round < max_rounds; ++round) {
    const auto groups = session.scheduling_groups();
    double round_sel_fraction = selection_fraction;
    std::optional<double> round_cap;
    double min_buf_area = 0.0;
    if (round_budget_fn) {
      const RoundBudgetInfo binfo = round_budget_fn(round, max_rounds, gate.last_area(), groups.net_ids.numel());
      if (binfo.exhausted) {
        result.terminal_reason = "area_budget_exhausted";
        break;
      }
      round_sel_fraction = binfo.selection_fraction;
      round_cap = binfo.round_capacity;
      min_buf_area = binfo.min_buffer_area;
    }
    const std::optional<double> cap_override =
        round_cap ? round_cap
                  : (gate.last_area().has_value() ? std::optional<double>(capacity) : std::nullopt);

    auto activation_before = runtime.state.activation.detach().clone();
    torch::Tensor gradient;
    ops::TimingMetrics metrics;
    torch::Tensor loss;
    try {
      runtime.provider->set_shared_gradient_probe();
      std::tie(loss, metrics) = eval_snapshot(false);
      gradient = torch::autograd::grad({loss}, {runtime.state.activation})[0].detach();
    } catch (...) {
      runtime.provider->clear_gradient_drive_type();
      runtime.provider->clear_shared_gradient_probe();
      throw;
    }
    runtime.provider->clear_gradient_drive_type();
    runtime.provider->clear_shared_gradient_probe();

    const double cur_loss = loss.detach().item<double>();
    const Json snap = snapshot_objective_terms(model, metrics, cur_loss);
    const double cur_slew = snap["slew"].get<double>();
    const double cur_cap = snap["cap"].get<double>();
    const double cur_wns = snap["wns"].get<double>();
    if (round == 0) {
      result.initial_loss = cur_loss;
      result.initial_objective_terms = snap;
    }
    if (!have_best || restore_key(cur_loss, cur_slew, cur_cap, cur_wns, round)
                          < restore_key(best_loss, best_slew, best_cap, best_wns, result.best_round)) {
      best_loss = cur_loss;
      best_slew = cur_slew;
      best_cap = cur_cap;
      best_wns = cur_wns;
      result.best_round = round;
      best_activation = activation_before;
      best_candidates = runtime.candidates;
      have_best = true;
    }

    std::vector<int64_t> cand_ids_vec;
    cand_ids_vec.reserve(runtime.candidates.candidates.size());
    for (const auto& c : runtime.candidates.candidates) cand_ids_vec.push_back(c.candidate_id);
    auto cand_ids_tensor = torch::tensor(cand_ids_vec, torch::kLong);

    std::set<int64_t> round_accepted_orig_nets;
    torch::Tensor round_area_blocked;
    std::vector<Params::Json> tier_reports;
    std::vector<AcceptedCandidateActionInfo> round_action_infos;
    std::set<int> round_dirty_nets_set;
    int64_t round_accepted = 0;

    auto allowed_for_tier = [&]() {
      auto mask = gate.allowed_typed_actions(runtime.state, session.drive_type_allowed());
      if (round_area_blocked.defined()) {
        mask = mask.to(torch::kBool) & ~round_area_blocked.to(mask.device(), torch::kBool);
      }
      if (!round_accepted_orig_nets.empty()) {
        const size_t n_cands = runtime.candidates.candidates.size();
        auto net_ok = torch::ones({static_cast<int64_t>(n_cands)}, torch::kBool);
        auto* net_ptr = net_ok.data_ptr<bool>();
        for (size_t idx = 0; idx < n_cands; ++idx) {
          if (round_accepted_orig_nets.count(runtime.candidates.candidates[idx].net_id)) {
            net_ptr[idx] = false;
          }
        }
        mask = mask & net_ok.to(mask.device()).unsqueeze(1);
      }
      return mask;
    };

    auto record_area_blocks = [&](const ops::CandidateScheduleTransition& prop, const Json& rep) {
      if (!rep.contains("rejected_area_indices")) return;
      const auto rej = rep["rejected_area_indices"].get<std::vector<int>>();
      if (rej.empty()) return;
      if (!round_area_blocked.defined()) {
        round_area_blocked = torch::zeros(
            runtime.state.activation.sizes(),
            torch::TensorOptions().dtype(torch::kBool).device(runtime.state.activation.device()));
      }
      const auto rows = to_vec<int64_t>(prop.selected_candidate_indices, torch::kLong);
      const auto dtypes = to_vec<int64_t>(prop.selected_drive_type_ids, torch::kLong);
      for (int spec_i : rej) {
        if (0 <= spec_i && static_cast<size_t>(spec_i) < rows.size()) {
          round_area_blocked.index_put_({rows[static_cast<size_t>(spec_i)], dtypes[static_cast<size_t>(spec_i)]}, true);
        }
      }
    };

    int64_t last_proposed = 0, last_accepted = 0;
    int64_t first_proposed = 0, first_eligible_nets = 0;
    Json last_rep = Json::object();

    auto run_tier = [&](bool is_first) {
      auto trial = ops::schedule_typed_candidate_gradient_actions(
          groups.candidate_net_index, groups.net_ids, cand_ids_tensor,
          runtime.state.activation.detach(), gradient, round_sel_fraction, allowed_for_tier());
      total_scheduled += trial.accepted_count();
      if (is_first) {
        first_proposed = trial.accepted_count();
        first_eligible_nets = trial.eligible_net_count;
      }
      last_proposed = trial.accepted_count();
      if (!is_first && last_proposed == 0) {
        last_accepted = 0;
        return false;
      }
      auto filtered = gate.filter_candidate_transition(
          runtime.candidates, runtime.state, runtime.drive_library, trial,
          session.cpp_net_ids(), session.cpp_parent_vertices(), session.cpp_child_vertices(),
          cap_override);
      last_rep = filtered.report;
      last_accepted = filtered.transition.accepted_count();
      const bool gate_ok = gate_active && last_rep.value("status", std::string("")) == "ok";
      tier_reports.push_back(last_rep);
      if (gate_ok) record_area_blocks(trial, last_rep);
      if (last_accepted > 0) {
        {
          torch::NoGradGuard guard;
          runtime.state.activation.copy_(filtered.transition.next_activations);
        }
        round_accepted += last_accepted;
        for (auto& info : filtered.accepted_infos) {
          if (gate_ok && info.orig_net_id >= 0) round_accepted_orig_nets.insert(info.orig_net_id);
          round_action_infos.push_back(std::move(info));
        }
        for (int dn : filtered.dirty_nets) round_dirty_nets_set.insert(dn);
      }
      return gate_ok;
    };

    if (run_tier(true)) {
      while (static_cast<int64_t>(tier_reports.size()) < max_tier_attempts && last_proposed > 0) {
        const bool rejected_any =
            (last_accepted < last_proposed) || (last_rep.value("rejected_loss_count", int64_t{0}) > 0);
        if (!rejected_any) break;
        if (cap_override && gate.last_area().has_value()
            && (*gate.last_area() + min_buf_area > *cap_override + 1e-6)) {
          break;
        }
        if (!run_tier(false)) break;
      }
    }

    Json merged_report =
        tier_reports.empty() ? Json::object() : merge_tier_reports(tier_reports, round_accepted, round_dirty_nets_set);
    if (runtime_env().buffering_round_action_trace) {
      auto& actions = merged_report["accepted_actions"] = Json::array();
      for (const auto& info : round_action_infos) {
        actions.push_back({{"orig_net_id", info.orig_net_id}, {"active_net_id", info.active_net},
                           {"cell_id", info.target_cell_id}, {"x_dbu", info.x_dbu}, {"y_dbu", info.y_dbu},
                           {"tier_proposal_index", info.spec_index}});
      }
      merged_report["candidate_count"] = runtime.candidates.candidates.size();
      merged_report["sink_count"] = runtime.candidates.packed.sink_pin_id.numel();
      merged_report["scheduling_net_count"] = groups.net_ids.numel();
      merged_report["ranking_tns_ps"] = snap.at("tns");
    }
    result.incremental_commit = merged_report;
    result.incremental_commit_rounds.push_back(merged_report);
    result.iterations = round + 1;

    total_accepted += round_accepted;
    if (round_accepted == 0) {
      result.terminal_reason = first_proposed == 0
                                   ? (first_eligible_nets == 0 ? "all_candidates_active" : "no_positive_action")
                                   : "incremental_gate_no_improving_action";
      break;
    }
    for (const auto& info : round_action_infos) {
      if (info.orig_net_id >= 0) result.accepted_net_ids.push_back(info.orig_net_id);
    }
    // Always refresh after any round with accepted actions (including the final round) so
    // locked buffer tree_depth and downstream partitions reflect all splits before IDB commit.
    if (!round_dirty_nets_set.empty()) {
      std::vector<int> round_dirty_nets(round_dirty_nets_set.begin(), round_dirty_nets_set.end());
      session.refresh_round(round_action_infos, round_dirty_nets);
    }
  }
  if (result.terminal_reason.empty()) result.terminal_reason = "max_rounds";

  auto [term_loss, term_metrics] = eval_snapshot(true);
  const double tl = term_loss.detach().item<double>();
  const Json term_snap = snapshot_objective_terms(model, term_metrics, tl);
  if (gate_active || !have_best ||
      restore_key(tl, term_snap["slew"].get<double>(), term_snap["cap"].get<double>(),
                  term_snap["wns"].get<double>(), result.iterations)
          < restore_key(best_loss, best_slew, best_cap, best_wns, result.best_round)) {
    best_loss = tl;
    result.best_round = result.iterations;
    best_activation = runtime.state.activation.detach().clone();
    best_candidates = runtime.candidates;
  }

  if (runtime.candidates.candidates.size() != best_candidates.candidates.size()
      || !torch::equal(runtime.state.activation.detach(), best_activation)) {
    runtime.candidates = std::move(best_candidates);
    auto restored_act = best_activation.detach().clone().set_requires_grad(true);
    runtime.state = ops::BufferState{std::move(restored_act)};
    install_candidate_provider_and_runner(runtime, model, true);
    auto [rloss, rmetrics] = eval_snapshot(true);
    result.final_loss = rloss.detach().item<double>();
    result.final_objective_terms = snapshot_objective_terms(model, rmetrics, result.final_loss);
  } else {
    result.final_loss = tl;
    result.final_objective_terms = term_snap;
  }

  std::sort(result.accepted_net_ids.begin(), result.accepted_net_ids.end());
  result.accepted_net_ids.erase(
      std::unique(result.accepted_net_ids.begin(), result.accepted_net_ids.end()),
      result.accepted_net_ids.end());
  result.scheduled = total_scheduled;
  result.accepted = static_cast<int64_t>(runtime.state.activation.detach().sum().item<double>());
  result.cumulative_count = result.accepted;
  return result;
}

}  // namespace ecc_placeopt::flows
