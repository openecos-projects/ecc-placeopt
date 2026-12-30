#include <ecc_placeopt/runtime_profile.h>
// Port of dreamplace/flows/discrete/sizing_filter.py:
// sequential C++ incremental-STA gate for gradient-ranked discrete sizing.

#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/flows/discrete/sizing_filter.h>
#include <ecc_placeopt/flows/discrete_timing_owner.h>
#include <ecc_placeopt/flows/gr_sizing.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/net_subgraph_timing/segment_count_live_geometry.h>
#include <ecc_placeopt/ops/placeio_ecc/timing_schema.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/resource_paths.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ecc_placeopt::flows {

using Json = Params::Json;

namespace {

template <typename T>
std::vector<T> to_contiguous_vec(const torch::Tensor& tensor, torch::ScalarType dtype) {
  if (!tensor.defined()) return {};
  auto t = tensor.detach().cpu().to(dtype).contiguous();
  return std::vector<T>(t.data_ptr<T>(), t.data_ptr<T>() + t.numel());
}

std::vector<int> to_int_vec(const torch::Tensor& tensor) {
  if (!tensor.defined()) return {};
  auto t = tensor.detach().cpu().to(torch::kInt32).contiguous();
  return std::vector<int>(t.data_ptr<int>(), t.data_ptr<int>() + t.numel());
}

std::vector<uint8_t> to_u8_vec(const torch::Tensor& tensor) {
  if (!tensor.defined()) return {};
  auto t = tensor.detach().cpu().to(torch::kUInt8).contiguous();
  return std::vector<uint8_t>(t.data_ptr<uint8_t>(), t.data_ptr<uint8_t>() + t.numel());
}

std::vector<std::array<uint8_t, 2>> to_u8_pair_vec(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.numel() == 0) return {};
  auto t = tensor.detach().cpu().to(torch::kUInt8).contiguous();
  TORCH_CHECK(t.dim() == 2 && t.size(1) == 2, "expected [N, 2] bool/uint8 tensor");
  std::vector<std::array<uint8_t, 2>> out(static_cast<size_t>(t.size(0)));
  std::memcpy(out.data(), t.data_ptr<uint8_t>(), out.size() * sizeof(std::array<uint8_t, 2>));
  return out;
}

template <size_t N>
std::vector<std::array<int64_t, N>> to_i64_array_vec(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.numel() == 0) return {};
  auto t = tensor.detach().cpu().to(torch::kInt64).contiguous();
  TORCH_CHECK(t.dim() == 2 && t.size(1) == static_cast<int64_t>(N), "unexpected 2D int64 tensor columns");
  std::vector<std::array<int64_t, N>> out(static_cast<size_t>(t.size(0)));
  std::memcpy(out.data(), t.data_ptr<int64_t>(), out.size() * sizeof(std::array<int64_t, N>));
  return out;
}

std::vector<std::array<double, 4>> to_f64_4_vec(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.numel() == 0) return {};
  auto t = tensor.detach().cpu().to(torch::kFloat64).contiguous();
  TORCH_CHECK(t.dim() == 2 && t.size(1) == 4, "expected [N, 4] float64 tensor");
  std::vector<std::array<double, 4>> out(static_cast<size_t>(t.size(0)));
  std::memcpy(out.data(), t.data_ptr<double>(), out.size() * sizeof(std::array<double, 4>));
  return out;
}

std::vector<std::array<double, 3>> to_f64_3_vec(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.numel() == 0) return {};
  auto t = tensor.detach().cpu().to(torch::kFloat64).contiguous();
  TORCH_CHECK(t.dim() == 2 && t.size(1) == 3, "expected [N, 3] float64 tensor");
  std::vector<std::array<double, 3>> out(static_cast<size_t>(t.size(0)));
  std::memcpy(out.data(), t.data_ptr<double>(), out.size() * sizeof(std::array<double, 3>));
  return out;
}

dreamplace::IncrementalSizingEngine::LutConfig convert_lut(const ops::LutsInfo& info) {
  dreamplace::IncrementalSizingEngine::LutConfig cfg;
  if (!info.flat_luts_values.defined() || info.flat_luts_values.numel() == 0) return cfg;
  cfg.rows = static_cast<int>(info.flat_luts_values.size(0));
  cfg.value_stride = info.flat_luts_values.dim() >= 2 ? static_cast<int>(info.flat_luts_values.numel() / std::max<int64_t>(cfg.rows, 1)) : 1;
  cfg.transition_stride = info.flat_luts_trans_table.dim() >= 2 ? static_cast<int>(info.flat_luts_trans_table.size(1)) : 1;
  cfg.capacitance_stride = info.flat_luts_cap_table.dim() >= 2 ? static_cast<int>(info.flat_luts_cap_table.size(1)) : 1;
  cfg.values = to_contiguous_vec<double>(info.flat_luts_values.reshape({-1}), torch::kFloat64);
  cfg.transitions = to_contiguous_vec<double>(info.flat_luts_trans_table.reshape({-1}), torch::kFloat64);
  cfg.capacitances = to_contiguous_vec<double>(info.flat_luts_cap_table.reshape({-1}), torch::kFloat64);
  cfg.transition_dims = to_contiguous_vec<int64_t>(info.trans_dims_actual, torch::kInt64);
  cfg.capacitance_dims = to_contiguous_vec<int64_t>(info.cap_dims_actual, torch::kInt64);
  return cfg;
}

std::vector<std::array<int, 2>> compute_lib_arc_pin_offsets(const MacroPlaceDB& placedb, const PlaceDataCollection& data) {
  if (!placedb.timing || placedb.timing->flat_libarc_names.empty() || data.flat_lib_pin_names.empty()) return {};
  const auto& arc_names = placedb.timing->flat_libarc_names;
  const auto& pin_names = data.flat_lib_pin_names;
  auto arc_start = to_contiguous_vec<int64_t>(data.sizing.cell_id_2_arc_id_start, torch::kInt64);
  auto pin_start = to_contiguous_vec<int64_t>(data.sizing.cell_id_2_libpin_id_start, torch::kInt64);
  const size_t num_cells = arc_start.empty() ? 0 : arc_start.size() - 1;
  std::vector<std::array<int, 2>> offsets(arc_names.size(), {-1, -1});
  for (size_t cell = 0; cell < num_cells; ++cell) {
    const int64_t a0 = arc_start[cell], a1 = arc_start[cell + 1];
    if (a0 >= a1) continue;
    const int64_t p0 = pin_start[cell], p1 = pin_start[cell + 1];
    std::unordered_map<std::string, int> pin_map;
    for (int64_t p = p0; p < p1 && static_cast<size_t>(p) < pin_names.size(); ++p) {
      pin_map.emplace(pin_names[p], static_cast<int>(p - p0));
    }
    for (int64_t a = a0; a < a1 && static_cast<size_t>(a) < arc_names.size(); ++a) {
      auto it0 = pin_map.find(arc_names[a][0]);
      auto it1 = pin_map.find(arc_names[a][1]);
      offsets[a][0] = it0 != pin_map.end() ? it0->second : -1;
      offsets[a][1] = it1 != pin_map.end() ? it1->second : -1;
    }
  }
  return offsets;
}

void compute_rc_forest_key(
    const MacroPlaceDB& placedb, const PlaceDataCollection& data, PlaceObj& model,
    int num_pins, int num_nets, IncrementalSizingCache::Key& key) {
  const auto gr_session = placedb.gr_sizing;
  if (gr_session != nullptr) {
    key.rc_mode = gr_session->report.value("timing_rc_mode", "gr");
    key.rc_sha_input = gr_session->report.value("input_sha256", "");
    key.rc_sha_geom = gr_session->report.value("geometry_sha256", "");
    key.gr_session_epoch = gr_session->epoch;
    key.num_pins = num_pins;
    key.num_nets = num_nets;
    return;
  }
  const auto& topo_op = model.op_collections().steiner_topo_op;
  const int64_t topo_gen = topo_op ? topo_op->topology_generation : 0;
  const auto& pin_fa = data.conn.pin_fa;
  key.rc_mode = "placement";
  key.topo_generation = topo_gen;
  key.pin_fa_id = TensorIdentity::capture(pin_fa);
  key.num_vertices = pin_fa.numel();
  key.num_pins = num_pins;
  key.num_nets = num_nets;
}

void compute_placement_wire_rc(
    PlaceDataCollection& data, const PlaceOptConfig& cfg,
    PlaceObj& model, const torch::Tensor& pos,
    std::vector<double>& wire_cap,
    std::vector<double>& incoming_resistance,
    std::vector<double>* incoming_wire_cap = nullptr,
    std::vector<double>* vertex_x_dbu_out = nullptr,
    std::vector<double>* vertex_y_dbu_out = nullptr) {
  const auto& rc_op = model.op_collections().elmore_delay_op;
  torch::NoGradGuard no_grad;
  const auto tgeom = model.timing_geometry_for_pos(pos.detach());
  const auto& new_x = tgeom.new_x;
  const auto& new_y = tgeom.new_y;
  const auto& pin_from = data.conn.flat_pin_from;
  const auto& pin_to = data.conn.flat_pin_to;
  const auto geom = ops::build_live_edge_geometry(
      new_x, new_y, pin_from, pin_to, rc_op->r_unit, rc_op->c_unit, rc_op->scale_factor, rc_op->dbu);
  auto edge_cap = geom.edge_capacitance.to(torch::kFloat64);
  auto net_caps = torch::zeros({new_x.numel()}, edge_cap.options());
  auto from_idx = pin_from.to(edge_cap.device(), torch::kLong);
  auto to_idx = pin_to.to(edge_cap.device(), torch::kLong);
  net_caps.scatter_add_(0, from_idx, edge_cap * 0.5);
  net_caps.scatter_add_(0, to_idx, edge_cap * 0.5);
  auto edge_res = geom.edge_resistance.to(torch::kFloat64);
  auto flat_res = torch::zeros({new_x.numel()}, edge_res.options());
  flat_res.scatter_(0, to_idx, edge_res);

  wire_cap = to_contiguous_vec<double>(net_caps, torch::kFloat64);
  incoming_resistance = to_contiguous_vec<double>(flat_res, torch::kFloat64);

  if (incoming_wire_cap != nullptr) {
    auto flat_edge_cap = torch::zeros({new_x.numel()}, edge_cap.options());
    flat_edge_cap.scatter_(0, to_idx, edge_cap);
    *incoming_wire_cap = to_contiguous_vec<double>(flat_edge_cap, torch::kFloat64);
  }
  if (vertex_x_dbu_out != nullptr && vertex_y_dbu_out != nullptr) {
    const double scale = cfg.geometry.scale_factor != 0.0 ? cfg.geometry.scale_factor : 1.0;
    const double shift_x = cfg.geometry.shift_factor[0];
    const double shift_y = cfg.geometry.shift_factor[1];
    auto vx = torch::round(new_x.detach().to(torch::kFloat64) / scale + shift_x);
    auto vy = torch::round(new_y.detach().to(torch::kFloat64) / scale + shift_y);
    *vertex_x_dbu_out = to_contiguous_vec<double>(vx, torch::kFloat64);
    *vertex_y_dbu_out = to_contiguous_vec<double>(vy, torch::kFloat64);
  }
}

void build_rc_forest_payload(
    const MacroPlaceDB& placedb, PlaceDataCollection& data, const PlaceOptConfig& cfg,
    PlaceObj& model, const torch::Tensor& pos, int num_pins, int num_nets,
    IncrementalSizingCache::Key& key, dreamplace::IncrementalSizingEngine::RcForestConfig& payload) {
  compute_rc_forest_key(placedb, data, model, num_pins, num_nets, key);
  const auto gr_session = placedb.gr_sizing;
  if (gr_session != nullptr) {
    const auto& snap = gr_session->op->snapshot;
    auto net_ids = to_int_vec(snap.net_ids);
    payload.tree_by_net.assign(num_nets, -1);
    for (size_t idx = 0; idx < net_ids.size(); ++idx) {
      const int nid = net_ids[idx];
      if (nid >= 0 && nid < num_nets) payload.tree_by_net[nid] = static_cast<int>(idx);
    }
    payload.wire_cap = to_contiguous_vec<double>(snap.wire_cap, torch::kFloat64);
    payload.incoming_resistance = to_contiguous_vec<double>(snap.incoming_resistance, torch::kFloat64);
    payload.parent = to_int_vec(snap.parent);
    payload.child_start = to_int_vec(snap.child_start);
    payload.children = to_int_vec(snap.child_vertex);
    payload.topo = to_int_vec(snap.topo_order);
    payload.topo_start = to_int_vec(snap.net_topo_start);
    payload.pin_to_vertex = to_int_vec(snap.pin_to_vertex);
    return;
  }

  const auto& rc_op = model.op_collections().elmore_delay_op;
  compute_placement_wire_rc(
      data, cfg, model, pos,
      payload.wire_cap, payload.incoming_resistance,
      &payload.incoming_wire_cap, &payload.vertex_x_dbu, &payload.vertex_y_dbu);

  const auto& pin_fa = data.conn.pin_fa;
  const auto& pin_to = data.conn.flat_pin_to;
  key.num_vertices = static_cast<int64_t>(payload.wire_cap.size());
  payload.parent = to_int_vec(pin_fa);
  payload.child_start = to_int_vec(data.conn.flat_pin_to_start);
  payload.children = to_int_vec(pin_to);
  payload.topo = to_int_vec(data.conn.net_flat_topo_sort);
  payload.topo_start = to_int_vec(data.conn.net_flat_topo_sort_start);
  payload.tree_by_net.resize(num_nets);
  std::iota(payload.tree_by_net.begin(), payload.tree_by_net.end(), 0);
  payload.pin_to_vertex.resize(num_pins);
  std::iota(payload.pin_to_vertex.begin(), payload.pin_to_vertex.end(), 0);
  payload.dbu = rc_op->dbu;
  payload.r_unit = rc_op->r_unit;
  payload.c_unit = rc_op->c_unit;
  const auto lut_dir = flute_lut_dir();
  payload.flute_powv_file = (lut_dir / "POWV9.dat").string();
  payload.flute_post_file = (lut_dir / "POST9.dat").string();
}

dreamplace::IncrementalSizingEngine::Config build_engine_config(
    const MacroPlaceDB& placedb, PlaceDataCollection& data, PlaceObj& model,
    const dreamplace::IncrementalSizingEngine::RcForestConfig& rc_payload) {
  const auto& timing = *model.op_collections().timing_propagation_op;
  const int num_pins = static_cast<int>(timing.num_pins);
  const int num_nets = static_cast<int>(data.timing.net2driver_pin_map.numel());
  const int num_instances = static_cast<int>(data.sizing.inst_cell_id.numel());
  const int num_cells = static_cast<int>(data.sizing.cell_id_2_arc_id_start.numel()) - 1;

  torch::Tensor pin_cap_base, pin_rcap_base, pin_fcap_base, slew_limits, cap_limits;
  {
    torch::NoGradGuard no_grad;
    auto pc = PlaceObj::pin_caps_from_offsets(data.sizing.inst_libcell_offset, data);
    pin_cap_base = pc.pin_cap_base;
    pin_rcap_base = pc.pin_rcap_base;
    pin_fcap_base = pc.pin_fcap_base;
    if (data.timing.end_points.defined() && data.timing.outcaps.defined()) {
      const auto& ep = data.timing.end_points;
      const auto& oc = data.timing.outcaps;
      if (ep.defined() && oc.defined() && ep.numel() > 0) {
        auto ep_idx = ep.to(pin_cap_base.device(), torch::kLong);
        auto oc_val = oc.to(pin_cap_base.device(), pin_cap_base.scalar_type());
        pin_cap_base = pin_cap_base.clone();
        pin_rcap_base = pin_rcap_base.clone();
        pin_fcap_base = pin_fcap_base.clone();
        pin_cap_base.index_put_({ep_idx}, pin_cap_base.index({ep_idx}) + oc_val);
        pin_rcap_base.index_put_({ep_idx}, pin_rcap_base.index({ep_idx}) + oc_val);
        pin_fcap_base.index_put_({ep_idx}, pin_fcap_base.index({ep_idx}) + oc_val);
      }
    }
    model.pin2libpin_flat_ids = pc.pin2libpin_flat_ids;
    model.inst_pins_mask = pc.inst_pins_mask;
    slew_limits = data.sizing.flat_lib_pin_slew_limit.index({pc.pin2libpin_flat_ids.to(data.sizing.flat_lib_pin_slew_limit.device())});
    cap_limits = data.sizing.flat_lib_pin_cap_limit.index({pc.pin2libpin_flat_ids.to(data.sizing.flat_lib_pin_cap_limit.device())});
  }

  dreamplace::IncrementalSizingEngine::Config cfg;
  cfg.num_pins = num_pins;
  cfg.num_nets = num_nets;
  cfg.num_instances = num_instances;
  cfg.num_cells = num_cells;
  // Incremental STA always runs in exact hard max/min mode; smooth aggregation
  // is used only during differentiable gradient computation.
  cfg.aggregation_mode = "hard";
  cfg.aggregation_tau_ps = 0.0;
  cfg.pairwise_smooth = false;
  cfg.pairwise_alpha = ops::SMOOTH_MAX_ALPHA;
  cfg.slew_epsilon = ops::SLEW_SQRT_EPS;

  cfg.pin2node_map = to_int_vec(data.conn.pin2node_map);
  cfg.pin2net_map = to_int_vec(data.conn.pin2net_map.defined() ? data.conn.pin2net_map : timing.pin_net);
  cfg.pin_2_libpin_offset = to_int_vec(data.sizing.pin_2_libpin_offset);
  cfg.inst_cell_id = to_int_vec(data.sizing.inst_cell_id);
  cfg.cell_id_2_arc_id_start = to_contiguous_vec<int64_t>(data.sizing.cell_id_2_arc_id_start, torch::kInt64);
  cfg.cell_id_2_libpin_id_start = to_contiguous_vec<int64_t>(data.sizing.cell_id_2_libpin_id_start, torch::kInt64);
  cfg.flat_libarc_info = to_i64_array_vec<6>(data.sizing.flat_libarc_info);
  if (data.timing.flat_libarc_check_types.defined()) {
    cfg.flat_libarc_check_types = to_contiguous_vec<int64_t>(data.timing.flat_libarc_check_types, torch::kInt64);
  }
  cfg.lib_arc_pin_offsets = compute_lib_arc_pin_offsets(placedb, data);
  cfg.net_driver_pin = to_int_vec(data.timing.net2driver_pin_map);

  cfg.flat_lib_pin_cap = to_contiguous_vec<double>(data.sizing.flat_lib_pin_cap, torch::kFloat64);
  cfg.flat_lib_pin_rcap = to_contiguous_vec<double>(data.sizing.flat_lib_pin_rcap, torch::kFloat64);
  cfg.flat_lib_pin_fcap = to_contiguous_vec<double>(data.sizing.flat_lib_pin_fcap, torch::kFloat64);
  cfg.flat_lib_pin_slew_limit = to_contiguous_vec<double>(data.sizing.flat_lib_pin_slew_limit, torch::kFloat64);
  cfg.flat_lib_pin_cap_limit = to_contiguous_vec<double>(data.sizing.flat_lib_pin_cap_limit, torch::kFloat64);

  cfg.pin_cap_base = to_contiguous_vec<double>(pin_cap_base, torch::kFloat64);
  cfg.pin_rcap_base = to_contiguous_vec<double>(pin_rcap_base, torch::kFloat64);
  cfg.pin_fcap_base = to_contiguous_vec<double>(pin_fcap_base, torch::kFloat64);
  cfg.pin_slew_limit = to_contiguous_vec<double>(slew_limits, torch::kFloat64);
  cfg.pin_cap_limit = to_contiguous_vec<double>(cap_limits, torch::kFloat64);

  cfg.luts[0] = convert_lut(timing.arcs_info.r_delay_luts);
  cfg.luts[1] = convert_lut(timing.arcs_info.f_delay_luts);
  cfg.luts[2] = convert_lut(timing.arcs_info.r_trans_luts);
  cfg.luts[3] = convert_lut(timing.arcs_info.f_trans_luts);
  cfg.luts[4] = convert_lut(timing.arcs_info.r_check_luts);
  cfg.luts[5] = convert_lut(timing.arcs_info.f_check_luts);

  cfg.cell_arcs = to_i64_array_vec<8>(timing.flat_inst_arcs_by_level);
  cfg.cell_level_start = to_contiguous_vec<int64_t>(timing.flat_inst_arcs_by_level_start, torch::kInt64);
  if (data.timing.endpoints_constraint_arcs.defined()) {
    cfg.setup_arcs = to_i64_array_vec<8>(data.timing.endpoints_constraint_arcs);
  }
  if (timing.endpoints_timing_check_arcs.defined() && timing.endpoints_timing_check_arcs.numel() > 0) {
    cfg.check_arcs = to_i64_array_vec<8>(timing.endpoints_timing_check_arcs);
  }
  cfg.rc_forest = rc_payload;

  const auto sparse_view = timing.sparse_timing_view;
  cfg.sparse_mode = (sparse_view != nullptr);
  if (cfg.sparse_mode) {
    const auto& checks = sparse_view->check_index;
    auto legal = (checks.select(1, 6).to(torch::kBool)).clone();
    if (timing.timing_metric_scope == "setup_only" && !cfg.check_arcs.empty()) {
      auto checks_cpu = checks.detach().cpu();
      auto check_ids = checks_cpu.select(1, 2);
      auto dynamic = check_ids >= 0;
      auto* legal_ptr = legal.data_ptr<bool>();
      const auto* id_ptr = check_ids.data_ptr<int64_t>();
      const auto* dyn_ptr = dynamic.data_ptr<bool>();
      for (int64_t r = 0; r < checks_cpu.size(0); ++r) {
        if (dyn_ptr[r] && cfg.check_arcs[id_ptr[r]][6] == 3 /* TIMING_CHECK_CLASS_RECOVERY */) {
          legal_ptr[r] = false;
        }
      }
    }
    cfg.sparse.state_pin = to_int_vec(sparse_view->state_pin);
    cfg.sparse.state_slew_group = to_int_vec(sparse_view->state_slew_group);
    cfg.sparse.state_level = to_int_vec(sparse_view->state_level);
    cfg.sparse.state_valid = to_u8_pair_vec(sparse_view->state_valid);
    cfg.sparse.state_seed = to_u8_pair_vec(sparse_view->state_seed);
    cfg.sparse.state_reference = to_f64_4_vec(sparse_view->state_reference);
    if (sparse_view->state_source_type.defined()) cfg.sparse.state_source_type = to_int_vec(sparse_view->state_source_type);
    if (sparse_view->state_role.defined()) cfg.sparse.state_role = to_int_vec(sparse_view->state_role);
    cfg.sparse.cell_edges = to_i64_array_vec<3>(sparse_view->cell_edges);
    cfg.sparse.cell_transition_mask = to_contiguous_vec<int64_t>(sparse_view->cell_transition_mask, torch::kInt64);
    cfg.sparse.slew_only_cell_edges = to_i64_array_vec<3>(sparse_view->slew_only_cell_edges);
    cfg.sparse.slew_only_cell_transition_mask = to_contiguous_vec<int64_t>(sparse_view->slew_only_cell_transition_mask, torch::kInt64);
    cfg.sparse.net_edges = to_i64_array_vec<3>(sparse_view->net_edges);
    cfg.sparse.net_transition_mask = to_contiguous_vec<int64_t>(sparse_view->net_transition_mask, torch::kInt64);
    cfg.sparse.net_threshold_adjustments = to_f64_4_vec(sparse_view->net_threshold_adjustments);
    cfg.sparse.check_index = to_i64_array_vec<7>(checks);
    const auto& cv = sparse_view->check_values;
    cfg.sparse.check_values = to_f64_3_vec(cv.dim() == 2 && cv.size(1) > 3 ? cv.slice(1, 0, 3) : cv);
    cfg.sparse.legal_checks = to_u8_vec(legal);
  } else {
    const auto* sr = timing.scalar_runtime();
    TORCH_CHECK(sr != nullptr, "IncrementalSizingEngine requires ScalarTimingRuntime when sparse_mode is false");
    const auto& sd = sr->data();
    cfg.start_pins = to_contiguous_vec<int64_t>(sd.start_points, torch::kInt64);
    cfg.start_rAAT = to_contiguous_vec<double>(sd.input_delays[0], torch::kFloat64);
    cfg.start_fAAT = to_contiguous_vec<double>(sd.input_delays[1], torch::kFloat64);
    cfg.start_rtran = to_contiguous_vec<double>(sd.input_slew[0], torch::kFloat64);
    cfg.start_ftran = to_contiguous_vec<double>(sd.input_slew[1], torch::kFloat64);
    cfg.clock_pins = to_contiguous_vec<int64_t>(sd.clock_pins, torch::kInt64);
    cfg.clock_rtran = to_contiguous_vec<double>(sd.clock_slew[0], torch::kFloat64);
    cfg.clock_ftran = to_contiguous_vec<double>(sd.clock_slew[1], torch::kFloat64);
    if (sd.net_arcs.defined() && sd.net_arcs.numel() > 0) {
      cfg.net_arcs = to_i64_array_vec<2>(sd.net_arcs);
    }
    cfg.endpoint_pins = to_contiguous_vec<int64_t>(sd.end_points, torch::kInt64);
    cfg.endpoint_rRAT = to_contiguous_vec<double>(sd.endpoint_required[0], torch::kFloat64);
    cfg.endpoint_fRAT = to_contiguous_vec<double>(sd.endpoint_required[1], torch::kFloat64);
    if (timing.endpoint_max_valid_by_pin.defined() && timing.endpoint_max_valid_by_pin.numel() > 0) {
      cfg.endpoint_valid = to_u8_pair_vec(timing.endpoint_max_valid_by_pin);
    }
    if (sd.constraint_valid.defined() && sd.constraint_valid.numel() > 0) {
      cfg.setup_valid = to_u8_pair_vec(sd.constraint_valid);
    }
    if (sd.check_valid.defined() && sd.check_valid.numel() > 0) {
      cfg.check_valid = to_u8_pair_vec(sd.check_valid);
    }
    cfg.metric_scope = timing.timing_metric_scope;
    cfg.recovery_uses_live_slew = true;
    cfg.recovery_rat_is_capture_deadline = false;
    if (sd.backend_endpoint_slew[0].defined() && sd.backend_endpoint_slew[0].numel() > 0) {
      cfg.backend_rSlew = to_contiguous_vec<double>(sd.backend_endpoint_slew[0], torch::kFloat64);
    }
    if (sd.backend_endpoint_slew[1].defined() && sd.backend_endpoint_slew[1].numel() > 0) {
      cfg.backend_fSlew = to_contiguous_vec<double>(sd.backend_endpoint_slew[1], torch::kFloat64);
    }
  }
  return cfg;
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

std::optional<std::string> skip_reason(const DiscreteTimingOwner& owner, const PlaceObj& model) {
  if (!owner.cfg().discrete.timing_sizing_incremental_commit) return "disabled";
  if (owner.cfg().discrete.enable_relaxed_buffer_timing) return "relaxed_buffer_timing_active";
  return common_incremental_sta_skip_reason(owner.cfg(), model);
}

void update_sizing_eval_policy_scalars(
    const PlaceObj& model, double capacity,
    dreamplace::IncrementalSizingEngine::EvalPolicy& policy) {
  const auto enabled = model.timing_objective_lane_enabled_terms();
  auto term_weight = [&](const std::string& name, double weight) {
    if (std::find(enabled.begin(), enabled.end(), name) == enabled.end()) return 0.0;
    return model.timing_grad_balance_scales_term(name) ? weight * model.timing_grad_balance_weight : weight;
  };
  policy.wns_coeff = model.timing_wns_coeff;
  policy.tns_coeff = model.timing_tns_coeff;
  policy.timing_weight = term_weight("timing", 1.0);
  policy.slew_weight = term_weight("slew", model.timing_slew_weight);
  policy.cap_weight = term_weight("cap", model.timing_cap_weight);
  policy.leakage_weight = term_weight("leakage", model.timing_leakage_weight);
  policy.loss_tolerance = 0.0;
  policy.capacity = capacity;
}

void rebuild_filtered_outputs(
    const PlaceDataCollection& data, const torch::Tensor& base_size, const torch::Tensor& base_vt,
    const std::vector<int>& accepted_instance_ids, const std::vector<int>& accepted_cell_ids,
    const Json& eval_report, ops::QuadActionUpdate& update,
    const std::string& size_parameterization, double eps = 1.0e-6) {
  auto pack_key = [](int64_t inst, int64_t cell) -> uint64_t {
    return (static_cast<uint64_t>(static_cast<uint32_t>(inst)) << 32)
           | static_cast<uint64_t>(static_cast<uint32_t>(cell));
  };
  std::unordered_set<uint64_t> accepted;
  accepted.reserve(accepted_instance_ids.size() * 2 + 1);
  for (size_t i = 0; i < accepted_instance_ids.size() && i < accepted_cell_ids.size(); ++i) {
    accepted.insert(pack_key(accepted_instance_ids[i], accepted_cell_ids[i]));
  }
  const auto sel_it = update.summary.find("selected_scores");
  std::vector<std::pair<int64_t, const Json*>> kept_ptrs;
  if (sel_it != update.summary.end() && sel_it->is_array()) {
    kept_ptrs.reserve(accepted_instance_ids.size());
    for (const auto& item : *sel_it) {
      const int64_t inst = item.at("instance_id").get<int64_t>();
      const int64_t cell = item.at("target_cell_id").get<int64_t>();
      if (accepted.count(pack_key(inst, cell))) {
        kept_ptrs.emplace_back(inst, &item);
      }
    }
  }
  std::sort(kept_ptrs.begin(), kept_ptrs.end(), [](const auto& a, const auto& b) {
    return a.first < b.first;
  });
  std::vector<Json> kept_items;
  kept_items.reserve(kept_ptrs.size());
  for (const auto& [_, ptr] : kept_ptrs) kept_items.push_back(*ptr);

  const std::size_t n_kept = kept_items.size();
  std::vector<int64_t> applied_instance_ids, applied_cell_ids, applied_vts, applied_deltas;
  std::vector<double> applied_sizes;
  std::vector<std::string> applied_actions;
  applied_instance_ids.reserve(n_kept);
  applied_cell_ids.reserve(n_kept);
  applied_vts.reserve(n_kept);
  applied_deltas.reserve(n_kept);
  applied_sizes.reserve(n_kept);
  applied_actions.reserve(n_kept);
  std::map<std::string, int64_t> action_counts;
  for (const auto& name : ops::kActionNames) action_counts[name] = 0;

  for (const auto& item : kept_items) {
    const auto inst = item.at("instance_id").get<int64_t>();
    const auto cell = item.at("target_cell_id").get<int64_t>();
    const auto sz = item.at("target_size").get<double>();
    const auto vt = item.at("target_vt").get<int64_t>();
    const auto act = item.at("action").get<std::string>();
    applied_instance_ids.push_back(inst);
    applied_cell_ids.push_back(cell);
    applied_sizes.push_back(sz);
    applied_vts.push_back(vt);
    applied_actions.push_back(act);
    applied_deltas.push_back((act == "size_up" || act == "vt_speedup") ? 1 : -1);
    ++action_counts[act];
  }

  auto next_size = base_size.detach().clone();
  auto next_vt = base_vt.detach().clone();
  if (!applied_instance_ids.empty()) {
    auto rows = torch::tensor(applied_instance_ids, torch::TensorOptions().dtype(torch::kLong).device(next_size.device()));
    auto sizes_tensor = torch::tensor(applied_sizes, torch::TensorOptions().dtype(next_size.scalar_type()).device(next_size.device()));
    if (size_parameterization == "real_size") {
      next_size.index_put_({rows}, sizes_tensor);
    } else {
      auto lower = data.sizing.inst_size_lower.index({rows.to(data.sizing.inst_size_lower.device())}).to(next_size.device(), next_size.scalar_type());
      auto upper = data.sizing.inst_size_upper.index({rows.to(data.sizing.inst_size_upper.device())}).to(next_size.device(), next_size.scalar_type());
      auto span = torch::clamp_min(upper - lower, 1.0e-12);
      auto norm = torch::clamp((sizes_tensor - lower) / span, eps, 1.0 - eps);
      next_size.index_put_({rows}, torch::log(norm / (1.0 - norm)));
    }
    auto vt_rows = rows.to(next_vt.device());
    auto vts_tensor = torch::tensor(applied_vts, torch::TensorOptions().dtype(torch::kLong).device(next_vt.device()));
    next_vt.index_put_({vt_rows}, ops::target_vt_logits(vts_tensor, next_vt.size(1), next_vt.scalar_type(), next_vt.device(), eps));
  }

  update.next_size = std::move(next_size);
  update.next_vt = std::move(next_vt);
  update.applied_instance_ids = applied_instance_ids;
  update.applied_cell_ids = applied_cell_ids;

  update.summary["proposed_action_counts"] = update.summary.value("action_counts", Json::object());
  update.summary["num_proposed_instances"] = update.summary.value("num_changed_instances", int64_t{0});
  update.summary["num_up_applied"] = action_counts["size_up"];
  update.summary["num_down_applied"] = action_counts["size_down"];
  update.summary["num_vt_applied"] = action_counts["vt_slowdown"] + action_counts["vt_speedup"];
  update.summary["num_vt_slowdown_applied"] = action_counts["vt_slowdown"];
  update.summary["num_vt_speedup_applied"] = action_counts["vt_speedup"];
  update.summary["action_counts"] = action_counts;
  update.summary["num_changed_instances"] = static_cast<int64_t>(applied_instance_ids.size());
  update.summary["applied_instance_ids"] = applied_instance_ids;
  update.summary["applied_cell_ids"] = applied_cell_ids;
  update.summary["applied_sizes"] = applied_sizes;
  update.summary["applied_vts"] = applied_vts;
  update.summary["applied_actions"] = applied_actions;
  update.summary["applied_legal_index_deltas"] = applied_deltas;
  update.summary["selected_scores"] = kept_items;
  update.summary["incremental_commit"] = eval_report;
  if (update.summary.contains("step") && update.summary["step"].is_object()) {
    update.summary["step"]["direct_step_num_instances"] = static_cast<int64_t>(applied_instance_ids.size());
    update.summary["step"]["mean_abs_legal_index_delta"] = applied_instance_ids.empty() ? 0.0 : 1.0;
    update.summary["step"]["max_abs_legal_index_delta"] = applied_instance_ids.empty() ? 0 : 1;
  }
}

}  // namespace

std::optional<std::string> common_incremental_sta_skip_reason(const PlaceOptConfig& cfg, const PlaceObj& model) {
  if (model.hold_objective && (model.hold_objective->wns > 0.0 || model.hold_objective->tns > 0.0)) {
    return "hold_objective_active";
  }
  if (cfg.timing.critical_endpoint_pruning_mode != PruningMode::Off) {
    return "critical_endpoint_pruning_active";
  }
  const auto& timing_op = model.op_collections().timing_propagation_op;
  if (!timing_op) return "timing_propagation_unavailable";
  return std::nullopt;
}

std::shared_ptr<dreamplace::IncrementalSizingEngine> acquire_incremental_sizing_engine(
    DiscreteTimingOwner& owner, PlaceObj& model, const torch::Tensor& pos,
    bool& cache_hit, double& build_ms, double& sync_ms) {
  const auto& timing = *owner.ops().timing_propagation_op;
  const int num_pins = static_cast<int>(timing.num_pins);
  const int num_nets = static_cast<int>(owner.data().timing.net2driver_pin_map.numel());

  IncrementalSizingCache::Key key;
  compute_rc_forest_key(owner.placedb(), owner.data(), model, num_pins, num_nets, key);
  key.aggregation_mode = "hard";
  key.aggregation_tau_ps = 0.0;
  key.metric_scope = timing.timing_metric_scope;
  key.critical_path_topology_epoch = timing.critical_path_topology_epoch;

  auto& cache = owner.incremental_sizing_cache();
  cache_hit = cache.valid && cache.engine != nullptr && cache.key == key;
  build_ms = 0.0;
  sync_ms = 0.0;
  if (!cache_hit) {
    const auto build_started = std::chrono::steady_clock::now();
    dreamplace::IncrementalSizingEngine::RcForestConfig rc_payload;
    build_rc_forest_payload(owner.placedb(), owner.data(), owner.cfg(), model, pos, num_pins, num_nets, key, rc_payload);
    const auto cfg = build_engine_config(owner.placedb(), owner.data(), model, rc_payload);
    cache.engine = std::make_shared<dreamplace::IncrementalSizingEngine>(cfg);
    cache.key = key;
    cache.last_pos_id = TensorIdentity::capture(pos);
    cache.last_pin_ox_id = TensorIdentity::capture(owner.data().geom.pin_offset_x);
    cache.last_pin_oy_id = TensorIdentity::capture(owner.data().geom.pin_offset_y);
    cache.valid = true;
    build_ms = elapsed_ms(build_started);
  } else {
    const auto sync_started = std::chrono::steady_clock::now();
    const auto inst_cells = to_contiguous_vec<int64_t>(owner.data().sizing.inst_cell_id, torch::kInt64);
    const bool geom_unchanged =
        cache.last_pos_id.matches(pos)
        && cache.last_pin_ox_id.matches(owner.data().geom.pin_offset_x)
        && cache.last_pin_oy_id.matches(owner.data().geom.pin_offset_y);
    if (key.rc_mode != "placement" || geom_unchanged) {
      cache.engine->syncState(inst_cells);
    } else {
      std::vector<double> wire_cap, incoming_resistance;
      compute_placement_wire_rc(
          owner.data(), owner.cfg(), model, pos, wire_cap, incoming_resistance);
      cache.engine->syncState(inst_cells, &wire_cap, &incoming_resistance);
      cache.last_pos_id = TensorIdentity::capture(pos);
      cache.last_pin_ox_id = TensorIdentity::capture(owner.data().geom.pin_offset_x);
      cache.last_pin_oy_id = TensorIdentity::capture(owner.data().geom.pin_offset_y);
    }
    sync_ms = elapsed_ms(sync_started);
  }
  return cache.engine;
}

std::shared_ptr<dreamplace::IncrementalSizingEngine> build_fresh_incremental_sizing_engine(
    PlaceObj& model, const MacroPlaceDB& placedb, PlaceDataCollection& data,
    const PlaceOptConfig& cfg, const torch::Tensor& pos) {
  const auto& timing = *model.op_collections().timing_propagation_op;
  const int num_pins = static_cast<int>(timing.num_pins);
  const int num_nets = static_cast<int>(data.timing.net2driver_pin_map.numel());
  IncrementalSizingCache::Key key;
  dreamplace::IncrementalSizingEngine::RcForestConfig rc_payload;
  build_rc_forest_payload(placedb, data, cfg, model, pos, num_pins, num_nets, key, rc_payload);
  const auto engine_cfg = build_engine_config(placedb, data, model, rc_payload);
  return std::make_shared<dreamplace::IncrementalSizingEngine>(engine_cfg);
}

void fill_sizing_eval_policy_for_model(
    PlaceObj& model, const MacroPlaceDB& placedb, PlaceDataCollection& data,
    const PlaceOptConfig& cfg, const ops::SizingWindowGeometry* geometry,
    double capacity, int num_pins, int num_cells,
    dreamplace::IncrementalSizingEngine::EvalPolicy& policy) {
  update_sizing_eval_policy_scalars(model, capacity, policy);

  if (model.inst_pins_mask.defined()) {
    policy.slew_pin_mask = to_u8_vec(model.inst_pins_mask);
  } else {
    policy.slew_pin_mask.assign(num_pins, 1);
  }
  if (model.output_pin_mask.defined()) {
    policy.cap_pin_mask = to_u8_vec(model.output_pin_mask);
  } else {
    policy.cap_pin_mask.assign(num_pins, 0);
  }

  policy.cell_width = to_contiguous_vec<double>(data.sizing.flat_libcell_width, torch::kFloat64);
  policy.cell_height = to_contiguous_vec<double>(data.sizing.flat_libcell_height, torch::kFloat64);
  if (data.sizing.flat_libcell_leakage.defined()) {
    policy.cell_leakage = to_contiguous_vec<double>(data.sizing.flat_libcell_leakage, torch::kFloat64);
  } else {
    policy.cell_leakage.assign(num_cells, 0.0);
  }
  policy.padding_x = 0.5 * total_cell_padding_width(cfg);
  policy.setup_margin_ps = 1000.0 * cfg.timing.timing_setup_margin_ns;
  policy.num_threads = std::max(1, cfg.device.num_threads);
  const int64_t num_movable = placedb.num_movable_nodes();
  policy.num_movable_nodes = static_cast<int>(num_movable);
  policy.virtual_area = 0.0;
  policy.capacity = capacity;
  if (geometry && geometry->inflated.defined() && geometry->inflated.numel() >= num_movable) {
    policy.inflated_mask = to_u8_vec(geometry->inflated.slice(0, 0, num_movable));
    policy.inflated_width = to_contiguous_vec<double>(geometry->width.slice(0, 0, num_movable), torch::kFloat64);
    policy.inflated_height = to_contiguous_vec<double>(geometry->height.slice(0, 0, num_movable), torch::kFloat64);
  } else {
    policy.inflated_mask.assign(static_cast<size_t>(num_movable), 0);
    policy.inflated_width.assign(static_cast<size_t>(num_movable), 0.0);
    policy.inflated_height.assign(static_cast<size_t>(num_movable), 0.0);
  }
}

void fill_sizing_eval_policy(DiscreteTimingOwner& owner, PlaceObj& model,
                             const ops::SizingWindowGeometry* geometry, double capacity,
                             int num_pins, int num_cells,
                             dreamplace::IncrementalSizingEngine::EvalPolicy& policy) {
  fill_sizing_eval_policy_for_model(
      model, owner.placedb(), owner.data(), owner.cfg(), geometry, capacity, num_pins, num_cells, policy);
}

namespace {

void filter_sizing_candidates_with_policy(
    DiscreteTimingOwner& owner, PlaceObj& model, const torch::Tensor& pos,
    const ops::SizingWindowGeometry* geometry, double capacity,
    const torch::Tensor& base_size, const torch::Tensor& base_vt,
    ops::QuadActionUpdate& update, const std::string& size_parameterization,
    std::optional<dreamplace::IncrementalSizingEngine::EvalPolicy>* policy_cache,
    dreamplace::IncrementalSizingEngine::SizingEvalReport* out_report = nullptr) {
  ECC_PLACEOPT_PROFILE_SCOPE("sizing.incremental_gate");
  if (const auto reason = skip_reason(owner, model)) {
    if (*reason != "disabled") {
      update.summary["incremental_commit"] = {{"status", "skipped"}, {"reason", *reason}};
    }
    return;
  }

  const auto sel_it = update.summary.find("selected_scores");
  if (sel_it == update.summary.end() || !sel_it->is_array() || sel_it->empty()) {
    update.summary["incremental_commit"] = {
        {"status", "ok"},
        {"input_count", 0},
        {"evaluated_count", 0},
        {"accepted_count", 0},
        {"rejected_area_count", 0},
        {"rejected_loss_count", 0},
        {"elapsed_ms", 0.0},
    };
    return;
  }
  const Json& selected_scores = *sel_it;

  const auto started_at = std::chrono::steady_clock::now();
  const auto& timing = *owner.ops().timing_propagation_op;
  const int num_pins = static_cast<int>(timing.num_pins);
  const int num_cells = static_cast<int>(owner.data().sizing.cell_id_2_arc_id_start.numel()) - 1;

  bool cache_hit = false;
  double build_ms = 0.0, sync_ms = 0.0;
  auto engine = acquire_incremental_sizing_engine(owner, model, pos, cache_hit, build_ms, sync_ms);

  struct RankedEntry {
    double delta;
    int64_t inst_id;
    int target_cell_id;
  };
  torch::Tensor dont_use_cpu;
  const bool* dont_use_ptr = nullptr;
  int64_t dont_use_len = 0;
  if (owner.data().sizing.flat_libcell_dont_use.defined() &&
      owner.data().sizing.flat_libcell_dont_use.numel() > 0) {
    dont_use_cpu = owner.data().sizing.flat_libcell_dont_use.detach().cpu().to(torch::kBool).contiguous();
    dont_use_ptr = dont_use_cpu.data_ptr<bool>();
    dont_use_len = dont_use_cpu.numel();
  }
  std::vector<RankedEntry> ranked;
  ranked.reserve(selected_scores.size());
  for (const auto& item : selected_scores) {
    const int target_cell = item.at("target_cell_id").get<int>();
    if (dont_use_ptr != nullptr && target_cell >= 0 && target_cell < dont_use_len &&
        dont_use_ptr[target_cell]) {
      continue;
    }
    const auto pred_it = item.find("predicted_delta_obj");
    const double d = (pred_it != item.end() && !pred_it->is_null())
                         ? pred_it->get<double>()
                         : std::numeric_limits<double>::infinity();
    ranked.push_back({d, item.at("instance_id").get<int64_t>(), target_cell});
  }
  std::sort(ranked.begin(), ranked.end(), [](const RankedEntry& a, const RankedEntry& b) {
    if (a.delta != b.delta) return a.delta < b.delta;
    return a.inst_id < b.inst_id;
  });

  std::vector<int> ranked_inst_ids, ranked_cell_ids;
  ranked_inst_ids.reserve(ranked.size());
  ranked_cell_ids.reserve(ranked.size());
  for (const auto& item : ranked) {
    ranked_inst_ids.push_back(static_cast<int>(item.inst_id));
    ranked_cell_ids.push_back(item.target_cell_id);
  }

  dreamplace::IncrementalSizingEngine::EvalPolicy local_policy;
  dreamplace::IncrementalSizingEngine::EvalPolicy* policy_ptr = &local_policy;
  if (policy_cache != nullptr) {
    if (!policy_cache->has_value()
        || static_cast<int>((*policy_cache)->slew_pin_mask.size()) != num_pins
        || static_cast<int>((*policy_cache)->cell_width.size()) != num_cells) {
      policy_cache->emplace();
      fill_sizing_eval_policy(owner, model, geometry, capacity, num_pins, num_cells, **policy_cache);
    } else {
      update_sizing_eval_policy_scalars(model, capacity, **policy_cache);
    }
    policy_ptr = &**policy_cache;
  } else {
    fill_sizing_eval_policy(owner, model, geometry, capacity, num_pins, num_cells, local_policy);
  }
  const auto stats_before = engine->propagationStats();
  const auto report = engine->evaluateRankedCandidates(ranked_inst_ids, ranked_cell_ids, *policy_ptr);
  const auto stats_after = engine->propagationStats();

  Json eval_json = {
      {"status", report.status},
      {"input_count", report.input_count},
      {"evaluated_count", report.evaluated_count},
      {"accepted_count", report.accepted_count},
      {"rejected_area_count", report.rejected_area_count},
      {"rejected_loss_count", report.rejected_loss_count},
      {"skipped_noop_count", report.skipped_noop_count},
      {"initial_loss", report.initial_loss},
      {"final_loss", report.final_loss},
      {"initial_wns_ps", report.initial_wns_ps},
      {"final_wns_ps", report.final_wns_ps},
      {"initial_tns_ps", report.initial_tns_ps},
      {"final_tns_ps", report.final_tns_ps},
      {"initial_slew_violation_ps", report.initial_slew_violation_ps},
      {"final_slew_violation_ps", report.final_slew_violation_ps},
      {"initial_cap_violation_pf", report.initial_cap_violation_pf},
      {"final_cap_violation_pf", report.final_cap_violation_pf},
      {"initial_area", report.initial_area},
      {"final_area", report.final_area},
      {"capacity", report.capacity},
      {"elapsed_ms", report.elapsed_ms},
      {"cache_hit", cache_hit},
      {"engine_build_ms", build_ms},
      {"engine_sync_ms", sync_ms},
      {"total_filter_ms", elapsed_ms(started_at)},
      {"rc_recomputes", stats_after.rc_recomputes - stats_before.rc_recomputes},
      {"rc_early_stopped_pins", stats_after.rc_early_stopped_pins - stats_before.rc_early_stopped_pins},
      {"state_recomputes", stats_after.state_recomputes - stats_before.state_recomputes},
      {"dcalc_state_recomputes", stats_after.dcalc_state_recomputes - stats_before.dcalc_state_recomputes},
      {"arr_only_state_recomputes", stats_after.arr_only_state_recomputes - stats_before.arr_only_state_recomputes},
      {"state_early_stopped", stats_after.state_early_stopped - stats_before.state_early_stopped},
      {"rat_pruned_states", stats_after.rat_pruned_states - stats_before.rat_pruned_states},
      {"slew_group_recomputes", stats_after.slew_group_recomputes - stats_before.slew_group_recomputes},
      {"slew_group_early_stopped", stats_after.slew_group_early_stopped - stats_before.slew_group_early_stopped},
      {"zero_loss_pin_speedup_accepts", stats_after.zero_loss_pin_speedup_accepts - stats_before.zero_loss_pin_speedup_accepts},
      {"rat_full_passes", stats_after.rat_full_passes - stats_before.rat_full_passes},
      {"rat_inc_passes", stats_after.rat_incremental_passes - stats_before.rat_incremental_passes},
      {"rat_state_recomputes", stats_after.rat_state_recomputes - stats_before.rat_state_recomputes},
      {"rat_state_early_stopped", stats_after.rat_state_early_stopped - stats_before.rat_state_early_stopped},
  };
  if (const char* verify_rat = std::getenv("ECC_PLACEOPT_VERIFY_INC_RAT");
      verify_rat != nullptr && verify_rat[0] == '1') {
    const auto rat_t0 = std::chrono::steady_clock::now();
    const int rat_changed = engine->updateRequiredsIncremental();
    const double rat_ms = elapsed_ms(rat_t0);
    const auto ver = engine->verifyRequiredsAgainstFull();
    eval_json["rat_update_ms"] = rat_ms;
    eval_json["rat_changed_states"] = rat_changed;
    eval_json["rat_verify_max_arr_err_ps"] = ver.max_state_arr_abs_err_ps;
    eval_json["rat_verify_max_slew_err_ps"] = ver.max_pin_slew_abs_err_ps;
    eval_json["rat_verify_max_rr_err_ps"] = ver.max_state_rr_abs_err_ps;
    eval_json["rat_verify_max_fr_err_ps"] = ver.max_state_fr_abs_err_ps;
    eval_json["rat_verify_max_pin_slack_err_ps"] = ver.max_pin_slack_abs_err_ps;
    eval_json["rat_verify_max_ep_mismatch_ps"] = ver.max_endpoint_slack_mismatch_ps;
  }

  rebuild_filtered_outputs(owner.data(), base_size, base_vt,
                           report.accepted_instance_ids, report.accepted_cell_ids,
                           eval_json, update, size_parameterization);
  if (out_report != nullptr) {
    *out_report = report;
  }
}

}  // namespace

void filter_sizing_candidates_incrementally(
    DiscreteTimingOwner& owner, PlaceObj& model, const torch::Tensor& pos,
    const ops::SizingWindowGeometry* geometry, double capacity,
    const torch::Tensor& base_size, const torch::Tensor& base_vt,
    ops::QuadActionUpdate& update, const std::string& size_parameterization) {
  filter_sizing_candidates_with_policy(
      owner, model, pos, geometry, capacity, base_size, base_vt, update, size_parameterization, nullptr);
}

IncrementalSizingGate::IncrementalSizingGate(
    DiscreteTimingOwner& owner, PlaceObj& model,
    const ops::SizingWindowGeometry* geometry, double capacity)
    : owner_(owner), model_(model), geometry_(geometry), capacity_(capacity) {}

torch::Tensor IncrementalSizingGate::mask_valid_actions(const torch::Tensor& selection_valid) const {
  auto out = selection_valid;
  if (rejected_actions_.defined()) {
    out = out & ~rejected_actions_.to(selection_valid.device());
  }
  if (rejected_area_actions_.defined()) {
    out = out & ~rejected_area_actions_.to(selection_valid.device());
  }
  return out;
}

torch::Tensor IncrementalSizingGate::mask_blocked_instances(const torch::Tensor& blocked) const {
  if (!rejected_instances_.defined()) return blocked;
  return blocked | rejected_instances_.to(blocked.device());
}

int64_t IncrementalSizingGate::total_masked_actions() const {
  int64_t total = 0;
  if (rejected_actions_.defined() && rejected_area_actions_.defined()) {
    total = (rejected_actions_ | rejected_area_actions_).sum().item<int64_t>();
  } else if (rejected_actions_.defined()) {
    total = rejected_actions_.sum().item<int64_t>();
  } else if (rejected_area_actions_.defined()) {
    total = rejected_area_actions_.sum().item<int64_t>();
  }
  return total;
}

void IncrementalSizingGate::filter_round(
    const torch::Tensor& pos, const torch::Tensor& base_size, const torch::Tensor& base_vt,
    ops::QuadActionUpdate& update, const std::string& size_parameterization) {
  last_round_added_rejections_ = false;
  last_round_newly_masked_actions_ = 0;
  std::vector<std::pair<int64_t, int>> proposed;
  std::unordered_map<int64_t, int> proposed_action_by_inst;
  const auto sel_it = update.summary.find("selected_scores");
  if (sel_it != update.summary.end() && sel_it->is_array()) {
    proposed.reserve(sel_it->size());
    for (const auto& item : *sel_it) {
      const int64_t inst = item.value("instance_id", int64_t{-1});
      const std::string action = item.value("action", std::string());
      int act_idx = -1;
      for (size_t a = 0; a < ops::kActionNames.size(); ++a) {
        if (ops::kActionNames[a] == action) {
          act_idx = static_cast<int>(a);
          break;
        }
      }
      proposed.emplace_back(inst, act_idx);
      if (inst >= 0 && act_idx >= 0) {
        proposed_action_by_inst[inst] = act_idx;
      }
    }
  }
  dreamplace::IncrementalSizingEngine::SizingEvalReport report;
  filter_sizing_candidates_with_policy(
      owner_, model_, pos, geometry_, capacity_, base_size, base_vt, update, size_parameterization,
      &cached_policy_, &report);
  const auto rep_it = update.summary.find("incremental_commit");
  if (rep_it == update.summary.end() || !rep_it->is_object() || rep_it->value("status", "") != "ok") return;

  const int64_t num_inst = owner_.data().sizing.inst_cell_id.numel();
  const int64_t num_actions = static_cast<int64_t>(ops::kActionNames.size());
  auto ensure_masks = [&]() {
    if (!rejected_actions_.defined() || rejected_actions_.size(0) != num_inst) {
      rejected_actions_ = torch::zeros({num_inst, num_actions}, torch::kBool);
    }
    if (!rejected_area_actions_.defined() || rejected_area_actions_.size(0) != num_inst) {
      rejected_area_actions_ = torch::zeros({num_inst, num_actions}, torch::kBool);
    }
  };

  int64_t newly_masked = 0;
  int64_t invalidated_insts = 0;
  if (update.summary.value("num_changed_instances", int64_t{0}) > 0) {
    ensure_masks();
    auto act_acc = rejected_actions_.accessor<bool, 2>();
    auto area_acc = rejected_area_actions_.accessor<bool, 2>();
    // 1. Selectively invalidate prior rejection cache ONLY for instances whose timing cone
    //    was affected by accepted commits (plus committed instances themselves).
    for (int inst : report.affected_instance_ids) {
      if (0 <= inst && inst < num_inst) {
        bool cleared = false;
        for (int a = 0; a < num_actions; ++a) {
          if (act_acc[inst][a]) {
            act_acc[inst][a] = false;
            cleared = true;
          }
        }
        if (cleared) ++invalidated_insts;
      }
    }
    for (int inst : report.accepted_instance_ids) {
      if (0 <= inst && inst < num_inst) {
        for (int a = 0; a < num_actions; ++a) {
          act_acc[inst][a] = false;
          area_acc[inst][a] = false;
        }
      }
    }
    // 2. Record loss-rejected (inst, action) from this round:
    //    - Any rejection NOT in affected_instance_ids was untouched by all commits in this round.
    //    - Any rejection in tail_rejected_loss_instance_ids happened AFTER the final accept,
    //      so it already observed the final round state and must stay masked!
    std::unordered_set<int> affected_set(
        report.affected_instance_ids.begin(), report.affected_instance_ids.end());
    for (int inst : report.rejected_loss_instance_ids) {
      if (0 <= inst && inst < num_inst && !affected_set.count(inst)) {
        if (auto it = proposed_action_by_inst.find(inst); it != proposed_action_by_inst.end()) {
          if (!act_acc[inst][it->second]) {
            act_acc[inst][it->second] = true;
            ++newly_masked;
          }
        }
      }
    }
    for (int inst : report.tail_rejected_loss_instance_ids) {
      if (0 <= inst && inst < num_inst) {
        if (auto it = proposed_action_by_inst.find(inst); it != proposed_action_by_inst.end()) {
          if (!act_acc[inst][it->second]) {
            act_acc[inst][it->second] = true;
            ++newly_masked;
          }
        }
      }
    }
    // 3. If accepted commits freed area, clear area-rejected action mask.
    if (report.final_area < report.initial_area) {
      rejected_area_actions_.zero_();
    }
    rejected_instances_ = torch::Tensor();
  } else if (!proposed.empty()) {
    ensure_masks();
    auto act_acc = rejected_actions_.accessor<bool, 2>();
    auto area_acc = rejected_area_actions_.accessor<bool, 2>();
    std::unordered_set<int64_t> loss_rej_set(
        report.rejected_loss_instance_ids.begin(), report.rejected_loss_instance_ids.end());
    for (const auto& [inst, act_idx] : proposed) {
      if (0 <= inst && inst < num_inst && 0 <= act_idx && act_idx < num_actions) {
        if (loss_rej_set.count(inst)) {
          if (!act_acc[inst][act_idx]) {
            act_acc[inst][act_idx] = true;
            ++newly_masked;
          }
        } else {
          // Area-rejected or noop in unchanged state: mask until area drops.
          if (!area_acc[inst][act_idx]) {
            area_acc[inst][act_idx] = true;
            ++newly_masked;
          }
        }
      }
    }
    last_round_added_rejections_ = (newly_masked > 0);
  }
  last_round_newly_masked_actions_ = newly_masked;
  (*rep_it)["newly_masked_actions"] = newly_masked;
  (*rep_it)["invalidated_rejected_instances"] = invalidated_insts;
  (*rep_it)["affected_instance_count"] = static_cast<int64_t>(report.affected_instance_ids.size());
  (*rep_it)["total_masked_actions"] = total_masked_actions();
}

std::vector<dreamplace::IncrementalSizingEngine::SingleProbeResult>
IncrementalSizingGate::probe_single_candidates(
    const torch::Tensor& pos, const std::vector<int>& inst_ids, const std::vector<int>& target_cell_ids) {
  if (inst_ids.empty() || skip_reason(owner_, model_).has_value()) return {};
  const auto& timing = *owner_.ops().timing_propagation_op;
  const int num_pins = static_cast<int>(timing.num_pins);
  const int num_cells = static_cast<int>(owner_.data().sizing.cell_id_2_arc_id_start.numel()) - 1;
  bool cache_hit = false;
  double build_ms = 0.0, sync_ms = 0.0;
  auto engine = acquire_incremental_sizing_engine(owner_, model_, pos, cache_hit, build_ms, sync_ms);
  if (!cached_policy_.has_value()
      || static_cast<int>(cached_policy_->slew_pin_mask.size()) != num_pins
      || static_cast<int>(cached_policy_->cell_width.size()) != num_cells) {
    cached_policy_.emplace();
    fill_sizing_eval_policy(owner_, model_, geometry_, capacity_, num_pins, num_cells, *cached_policy_);
  } else {
    update_sizing_eval_policy_scalars(model_, capacity_, *cached_policy_);
  }
  return engine->probeSingleCandidates(inst_ids, target_cell_ids, *cached_policy_);
}

std::optional<dreamplace::IncrementalSizingEngine::PolicyMetrics>
IncrementalSizingGate::evaluate_hard_metrics(const torch::Tensor& pos) {
  if (skip_reason(owner_, model_).has_value()) return std::nullopt;
  const auto& timing = *owner_.ops().timing_propagation_op;
  const int num_pins = static_cast<int>(timing.num_pins);
  const int num_cells = static_cast<int>(owner_.data().sizing.cell_id_2_arc_id_start.numel()) - 1;
  bool cache_hit = false;
  double build_ms = 0.0, sync_ms = 0.0;
  auto engine = acquire_incremental_sizing_engine(owner_, model_, pos, cache_hit, build_ms, sync_ms);
  if (!cached_policy_.has_value()
      || static_cast<int>(cached_policy_->slew_pin_mask.size()) != num_pins
      || static_cast<int>(cached_policy_->cell_width.size()) != num_cells) {
    cached_policy_.emplace();
    fill_sizing_eval_policy(owner_, model_, geometry_, capacity_, num_pins, num_cells, *cached_policy_);
  } else {
    update_sizing_eval_policy_scalars(model_, capacity_, *cached_policy_);
  }
  return engine->evaluatePolicyMetrics(*cached_policy_);
}

}  // namespace ecc_placeopt::flows
