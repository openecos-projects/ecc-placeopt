#include <ecc_placeopt/ops/star_tdp/lcb_ff_clock.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ecc_placeopt::ops {
namespace {

bool pin_is_known_dir_str(const std::string& raw) {
  std::string token;
  token.reserve(raw.size());
  for (unsigned char c : raw) {
    if (!std::isspace(c)) token.push_back(static_cast<char>(std::toupper(c)));
  }
  return token == "INPUT" || token == "I" || token == "IN" ||
         token == "OUTPUT" || token == "O" || token == "OUT" || token == "OUTPUT_TRISTATE" ||
         token == "INOUT" || token == "IO" || token == "FEEDTHRU";
}

bool pin_is_output_str(const std::string& raw) {
  std::string token;
  token.reserve(raw.size());
  for (unsigned char c : raw) {
    if (!std::isspace(c)) token.push_back(static_cast<char>(std::toupper(c)));
  }
  return token == "OUTPUT" || token == "O" || token == "OUT" || token == "OUTPUT_TRISTATE";
}

bool pin_is_output_from_timing(const MacroPlaceDB& placedb, int32_t pin) {
  if (!placedb.timing || pin < 0 || static_cast<size_t>(pin) >= placedb.pin2node_map.size()) {
    return false;
  }
  const auto& t = *placedb.timing;
  const int32_t node = placedb.pin2node_map[static_cast<size_t>(pin)];
  if (node < 0 || node >= placedb.num_movable_nodes()) return false;

  int32_t cid = -1;
  if (static_cast<size_t>(node) < t.inst_cell_id.data.size() &&
      t.inst_cell_id.data[static_cast<size_t>(node)] >= 0) {
    cid = t.inst_cell_id.data[static_cast<size_t>(node)];
  } else if (static_cast<size_t>(node) < t.inst_main_id.data.size() &&
             static_cast<size_t>(node) < t.inst_libcell_offset.data.size()) {
    const int32_t mid = t.inst_main_id.data[static_cast<size_t>(node)];
    const int32_t off = t.inst_libcell_offset.data[static_cast<size_t>(node)];
    if (mid >= 0 && off >= 0 &&
        static_cast<size_t>(mid + 1) < t.main_id_2_cell_id_start.data.size()) {
      const int32_t cand = t.main_id_2_cell_id_start.data[static_cast<size_t>(mid)] + off;
      if (cand >= t.main_id_2_cell_id_start.data[static_cast<size_t>(mid)] &&
          cand < t.main_id_2_cell_id_start.data[static_cast<size_t>(mid + 1)]) {
        cid = cand;
      }
    }
  }
  if (cid >= 0 && static_cast<size_t>(cid + 1) < t.cell_id_2_arc_id_start.data.size() &&
      !t.flat_libarc_names.empty()) {
    std::string port_name;
    if (static_cast<size_t>(pin) < t.pin_2_libpin_offset.data.size() &&
        t.pin_2_libpin_offset.data[static_cast<size_t>(pin)] >= 0 &&
        static_cast<size_t>(cid + 1) < t.cell_id_2_libpin_id_start.data.size()) {
      const int32_t lidx = t.cell_id_2_libpin_id_start.data[static_cast<size_t>(cid)] +
                           t.pin_2_libpin_offset.data[static_cast<size_t>(pin)];
      if (lidx >= 0 && static_cast<size_t>(lidx) < t.flat_lib_pin_names.size()) {
        port_name = t.flat_lib_pin_names[static_cast<size_t>(lidx)];
      }
    }
    if (port_name.empty() && static_cast<size_t>(pin) < placedb.pin_names.size()) {
      const std::string& full = placedb.pin_names[static_cast<size_t>(pin)];
      const auto sep = full.find_last_of(":/");
      port_name = (sep != std::string::npos) ? full.substr(sep + 1) : full;
    }
    if (!port_name.empty()) {
      const bool has_checks = (t.flat_libarc_check_types.data.size() == t.flat_libarc_names.size());
      const int32_t ab = t.cell_id_2_arc_id_start.data[static_cast<size_t>(cid)];
      const int32_t ae = t.cell_id_2_arc_id_start.data[static_cast<size_t>(cid + 1)];
      for (int32_t a = ab; a < ae; ++a) {
        if (a < 0 || static_cast<size_t>(a) >= t.flat_libarc_names.size()) continue;
        if (has_checks && t.flat_libarc_check_types.data[static_cast<size_t>(a)] != 0) continue;
        if (t.flat_libarc_names[static_cast<size_t>(a)][1] == port_name) return true;
      }
    }
  }
  if (static_cast<size_t>(pin) < placedb.pin2net_map.size()) {
    const int32_t nid = placedb.pin2net_map[static_cast<size_t>(pin)];
    if (nid >= 0 && static_cast<size_t>(nid) < t.net2driver_pin_map.data.size() &&
        t.net2driver_pin_map.data[static_cast<size_t>(nid)] == pin) {
      return true;
    }
  }
  return false;
}

struct ClassifiedNet {
  bool is_leaf = false;
  int32_t driver_pin = -1;
};

ClassifiedNet classify_clock_net(const MacroPlaceDB& placedb, int32_t net_id, int64_t ignore_net_degree) {
  ClassifiedNet out;
  if (net_id < 0 || net_id + 1 >= static_cast<int32_t>(placedb.flat_net2pin_start_map.size())) return out;
  const bool has_pin_direct = (placedb.pin_direct.size() == placedb.pin2node_map.size());
  if (!has_pin_direct && !placedb.timing) return out;
  const int32_t beg = placedb.flat_net2pin_start_map[static_cast<size_t>(net_id)];
  const int32_t end = placedb.flat_net2pin_start_map[static_cast<size_t>(net_id + 1)];
  const int64_t degree = static_cast<int64_t>(end - beg);
  if (degree <= 1 || degree > ignore_net_degree) return out;

  int32_t driver = -1;
  int32_t output_count = 0;
  for (int32_t i = beg; i < end; ++i) {
    const int32_t pin = placedb.flat_net2pin_map[static_cast<size_t>(i)];
    if (pin < 0 || static_cast<size_t>(pin) >= placedb.pin2node_map.size()) return out;
    bool is_out = false;
    if (has_pin_direct && pin_is_known_dir_str(placedb.pin_direct[static_cast<size_t>(pin)])) {
      is_out = pin_is_output_str(placedb.pin_direct[static_cast<size_t>(pin)]);
    } else {
      is_out = pin_is_output_from_timing(placedb, pin);
    }
    if (is_out) {
      driver = pin;
      ++output_count;
    }
  }
  if (output_count != 1 || driver < 0) return out;
  const int32_t drv_node = placedb.pin2node_map[static_cast<size_t>(driver)];
  // Strict movable-LCB auto-guard: fixed clock buffers/trees & IO ports remain root/fixed.
  if (drv_node < 0 || drv_node >= placedb.num_movable_nodes()) return out;
  out.is_leaf = true;
  out.driver_pin = driver;
  return out;
}

torch::Tensor pairwise_lse_max(const torch::Tensor& lhs, const torch::Tensor& rhs, double tau) {
  TORCH_CHECK(tau > 0.0 && std::isfinite(tau), "LCB pairwise LSE tau must be positive");
  return tau * torch::logsumexp(torch::stack({lhs, rhs}, 0) / tau, 0);
}

}  // namespace

std::vector<int32_t> LcbFfClock::root_clock_net_ids(const MacroPlaceDB& placedb,
                                                    int64_t ignore_net_degree) {
  const auto all_clock_nets = placedb.clock_net_ids();
  if (!placedb.timing || placedb.timing->clock_pins.data.empty()) {
    return all_clock_nets;
  }
  std::unordered_set<int32_t> ck_pin_set(placedb.timing->clock_pins.data.begin(),
                                         placedb.timing->clock_pins.data.end());
  std::unordered_set<int32_t> leaf_nets;
  std::unordered_map<int32_t, ClassifiedNet> cache;
  for (int32_t ck_pin : placedb.timing->clock_pins.data) {
    if (ck_pin < 0 || static_cast<size_t>(ck_pin) >= placedb.pin2net_map.size()) continue;
    const int32_t net_id = placedb.pin2net_map[static_cast<size_t>(ck_pin)];
    auto it = cache.find(net_id);
    if (it == cache.end()) {
      it = cache.emplace(net_id, classify_clock_net(placedb, net_id, ignore_net_degree)).first;
    }
    if (it->second.is_leaf && ck_pin != it->second.driver_pin) {
      leaf_nets.insert(net_id);
    }
  }
  std::vector<int32_t> roots;
  roots.reserve(all_clock_nets.size());
  for (int32_t nid : all_clock_nets) {
    if (!leaf_nets.count(nid)) roots.push_back(nid);
  }
  return roots;
}

LcbFfClock LcbFfClock::build(const MacroPlaceDB& placedb,
                             const PlaceDataCollection& data,
                             int64_t ignore_net_degree,
                             double r_unit,
                             double c_unit,
                             double units_per_um) {
  return build(placedb, ignore_net_degree, r_unit, c_unit, units_per_um,
               data.timing.clk_pin_r_aat, data.timing.clk_pin_f_aat);
}

LcbFfClock LcbFfClock::build(const MacroPlaceDB& placedb,
                             int64_t ignore_net_degree,
                             double r_unit,
                             double c_unit,
                             double units_per_um,
                             const torch::Tensor& base_clk_r_aat,
                             const torch::Tensor& base_clk_f_aat) {
  LcbFfClock out;
  out.native_pin_count_ = placedb.num_pins();
  if (!placedb.timing || placedb.timing->clock_pins.data.empty()) {
    return out;
  }
  const auto& timing = *placedb.timing;
  const auto& ck_pins = timing.clock_pins.data;
  out.num_clock_pins_ = static_cast<int64_t>(ck_pins.size());

  std::unordered_map<int32_t, int64_t> row_by_native;
  row_by_native.reserve(ck_pins.size() * 2);
  for (size_t r = 0; r < ck_pins.size(); ++r) {
    row_by_native[ck_pins[r]] = static_cast<int64_t>(r);
  }

  // Validate Liberty metadata availability for movable LCB drivers
  const auto& inst_main = timing.inst_main_id.data;
  const auto& inst_off = timing.inst_libcell_offset.data;
  const auto& main_start = timing.main_id_2_cell_id_start.data;
  const auto& cell_arc_start = timing.cell_id_2_arc_id_start.data;
  auto lookup_lcb_cell_arc = [&](int32_t drv_pin, int64_t& cell_id_out, int64_t& arc_id_out) -> bool {
    if (drv_pin < 0 || static_cast<size_t>(drv_pin) >= placedb.pin2node_map.size()) return false;
    const int32_t node = placedb.pin2node_map[static_cast<size_t>(drv_pin)];
    if (node < 0 || static_cast<size_t>(node) >= inst_main.size()
        || static_cast<size_t>(node) >= inst_off.size()) return false;
    const int32_t mid = inst_main[static_cast<size_t>(node)];
    const int32_t off = inst_off[static_cast<size_t>(node)];
    if (mid < 0 || off < 0 || static_cast<size_t>(mid + 1) >= main_start.size()) return false;
    const int64_t cid = static_cast<int64_t>(main_start[static_cast<size_t>(mid)]) + off;
    if (cid < main_start[static_cast<size_t>(mid)]
        || cid >= main_start[static_cast<size_t>(mid + 1)]
        || static_cast<size_t>(cid + 1) >= cell_arc_start.size()) return false;
    const int64_t aid = cell_arc_start[static_cast<size_t>(cid)];
    if (aid >= cell_arc_start[static_cast<size_t>(cid + 1)]) return false;
    cell_id_out = cid;
    arc_id_out = aid;
    return true;
  };

  std::set<int32_t> root_nets, leaf_nets;
  std::unordered_map<int32_t, ClassifiedNet> net_cache;
  std::vector<uint8_t> leaf_row_vec(ck_pins.size(), 0);
  int64_t root_sinks = 0;

  for (size_t r = 0; r < ck_pins.size(); ++r) {
    const int32_t ck_pin = ck_pins[r];
    if (ck_pin < 0 || static_cast<size_t>(ck_pin) >= placedb.pin2net_map.size()) {
      ++root_sinks;
      continue;
    }
    const int32_t net_id = placedb.pin2net_map[static_cast<size_t>(ck_pin)];
    auto it = net_cache.find(net_id);
    if (it == net_cache.end()) {
      auto cls = classify_clock_net(placedb, net_id, ignore_net_degree);
      if (cls.is_leaf) {
        int64_t cid = -1, aid = -1;
        if (!lookup_lcb_cell_arc(cls.driver_pin, cid, aid)) cls.is_leaf = false;
      }
      it = net_cache.emplace(net_id, cls).first;
    }
    if (!it->second.is_leaf || ck_pin == it->second.driver_pin) {
      ++root_sinks;
      if (net_id >= 0) root_nets.insert(net_id);
    } else {
      leaf_nets.insert(net_id);
      leaf_row_vec[r] = 1;
    }
  }
  out.root_sink_count_ = root_sinks;
  out.root_net_ids_.assign(root_nets.begin(), root_nets.end());
  out.leaf_net_ids_.assign(leaf_nets.begin(), leaf_nets.end());
  if (leaf_nets.empty()) return out;

  // Build compact clock namespace
  std::unordered_map<int32_t, int64_t> compact_by_native;
  std::vector<int64_t> compact_to_native;
  auto get_compact = [&](int32_t native_pin) -> int64_t {
    auto it = compact_by_native.find(native_pin);
    if (it != compact_by_native.end()) return it->second;
    const int64_t id = static_cast<int64_t>(compact_to_native.size());
    compact_by_native.emplace(native_pin, id);
    compact_to_native.push_back(native_pin);
    return id;
  };

  std::vector<int64_t> net_arcs_flat, net_starts{0}, net_drivers_compact, timing_net_to_pnet;
  std::vector<int64_t> leaf_drv_c, leaf_snk_c, leaf_rows, leaf_cells, leaf_arcs;
  std::unordered_set<int32_t> seen_drivers, seen_sinks;

  for (int32_t nid : out.leaf_net_ids_) {
    const auto& cls = net_cache.at(nid);
    const int32_t drv = cls.driver_pin;
    if (seen_drivers.count(drv)) continue;
    int64_t cid = -1, aid = -1;
    if (!lookup_lcb_cell_arc(drv, cid, aid)) continue;

    const int32_t beg = placedb.flat_net2pin_start_map[static_cast<size_t>(nid)];
    const int32_t end = placedb.flat_net2pin_start_map[static_cast<size_t>(nid + 1)];
    std::vector<int32_t> snks;
    for (int32_t i = beg; i < end; ++i) {
      const int32_t pin = placedb.flat_net2pin_map[static_cast<size_t>(i)];
      if (pin == drv) continue;
      if (row_by_native.count(pin) && !seen_sinks.count(pin)) {
        snks.push_back(pin);
      }
    }
    if (snks.empty()) continue;
    seen_drivers.insert(drv);
    const int64_t drv_c = get_compact(drv);
    net_drivers_compact.push_back(drv_c);
    timing_net_to_pnet.push_back(nid);
    for (int32_t snk : snks) {
      seen_sinks.insert(snk);
      const int64_t snk_c = get_compact(snk);
      net_arcs_flat.push_back(drv_c);
      net_arcs_flat.push_back(snk_c);
      leaf_drv_c.push_back(drv_c);
      leaf_snk_c.push_back(snk_c);
      leaf_rows.push_back(row_by_native.at(snk));
      leaf_cells.push_back(cid);
      leaf_arcs.push_back(aid);
    }
    net_starts.push_back(static_cast<int64_t>(net_arcs_flat.size() / 2));
  }

  if (leaf_snk_c.empty()) return out;

  const auto arcs_t = torch::tensor(net_arcs_flat, torch::kLong).reshape({-1, 2});
  const auto starts_t = torch::tensor(net_starts, torch::kLong);
  const auto drv_t = torch::tensor(net_drivers_compact, torch::kLong);
  out.pairs_.emplace(StarPinPair::from_compact_domain(
      arcs_t, starts_t, drv_t, static_cast<int64_t>(compact_to_native.size()),
      timing_net_to_pnet, r_unit, c_unit, units_per_um));

  // Build compact_pin_to_node
  std::vector<int64_t> compact_p2n(compact_to_native.size(), 0);
  for (size_t c = 0; c < compact_to_native.size(); ++c) {
    compact_p2n[c] = placedb.pin2node_map[static_cast<size_t>(compact_to_native[c])];
  }
  std::vector<int64_t> ck_pins_i64(ck_pins.begin(), ck_pins.end());
  out.compact_to_native_cpu_ = std::move(compact_to_native);
  out.clock_pins_native_ = torch::tensor(ck_pins_i64, torch::kLong);
  out.leaf_row_mask_ = torch::tensor(leaf_row_vec, torch::kUInt8).to(torch::kBool);
  out.base_clk_r_aat_ = base_clk_r_aat.defined()
      ? base_clk_r_aat.detach().to(torch::kCPU, torch::kFloat32).clone()
      : torch::zeros({out.num_clock_pins_}, torch::kFloat32);
  out.base_clk_f_aat_ = base_clk_f_aat.defined()
      ? base_clk_f_aat.detach().to(torch::kCPU, torch::kFloat32).clone()
      : torch::zeros({out.num_clock_pins_}, torch::kFloat32);
  out.compact_to_native_ = torch::tensor(out.compact_to_native_cpu_, torch::kLong);
  out.compact_pin_to_node_ = torch::tensor(compact_p2n, torch::kLong);
  out.leaf_driver_compact_ = torch::tensor(leaf_drv_c, torch::kLong);
  out.leaf_sink_compact_ = torch::tensor(leaf_snk_c, torch::kLong);
  out.leaf_sink_rows_ = torch::tensor(leaf_rows, torch::kLong);
  out.pair_rows_ = out.leaf_sink_rows_.clone();
  out.leaf_libcell_ids_ = torch::tensor(leaf_cells, torch::kLong);
  out.leaf_libarc_ids_ = torch::tensor(leaf_arcs, torch::kLong);
  return out;
}

void LcbFfClock::to(const torch::Device& device) {
  if (!has_leaf_clocks()) return;
  pairs_->to(device);
  for (auto* t : {&clock_pins_native_, &leaf_row_mask_, &base_clk_r_aat_, &base_clk_f_aat_,
                  &compact_to_native_, &compact_pin_to_node_, &leaf_driver_compact_,
                  &leaf_sink_compact_, &leaf_sink_rows_, &pair_rows_,
                  &leaf_libcell_ids_, &leaf_libarc_ids_}) {
    if (t->defined()) *t = t->to(device);
  }
}

torch::Tensor LcbFfClock::gather_compact_pin_pos(const torch::Tensor& native_pin_pos) const {
  const auto x = native_pin_pos.narrow(0, 0, native_pin_count_);
  const auto y = native_pin_pos.narrow(0, native_pin_count_, native_pin_count_);
  const auto idx = compact_to_native_.to(native_pin_pos.device());
  return torch::cat({x.index_select(0, idx), y.index_select(0, idx)}, 0);
}

RCModes LcbFfClock::gather_compact_caps(const RCModes& native_caps) const {
  const auto idx = compact_to_native_.to(native_caps[0].device());
  RCModes out;
  for (size_t m = 0; m < native_caps.size(); ++m) {
    out[m] = native_caps[m].index_select(0, idx);
  }
  return out;
}

LcbClockState LcbFfClock::evaluate(const torch::Tensor& native_pin_pos,
                                   const RCModes& native_caps,
                                   const RCValues* native_teacher,
                                   const TimingPropagation& timing,
                                   bool smooth_extremum,
                                   double extremum_tau_ps,
                                   bool rc_calibration) const {
  torch::NoGradGuard no_grad;
  const auto device = native_pin_pos.device();
  const auto dtype = native_pin_pos.scalar_type();
  const auto opts = torch::TensorOptions().device(device).dtype(dtype);
  LcbClockState state;
  state.late_rise_arrival_ps = torch::zeros({num_clock_pins_}, opts);
  state.late_fall_arrival_ps = torch::zeros({num_clock_pins_}, opts);
  state.late_rise_slew_ps = torch::zeros({num_clock_pins_}, opts);
  state.late_fall_slew_ps = torch::zeros({num_clock_pins_}, opts);
  state.root_sink_count = root_sink_count_;
  if (!has_leaf_clocks()) return state;

  const auto compact_pos = gather_compact_pin_pos(native_pin_pos);
  const auto compact_caps = gather_compact_caps(native_caps);
  const auto length_um = pairs_->length(compact_pos, StarDistance::L1, 1.0);
  auto rc = pairs_->rc(length_um, compact_caps);

  if (rc_calibration && native_teacher != nullptr) {
    const auto idx = compact_to_native_.to(device);
    for (size_t m = 0; m < 3; ++m) {
      const auto t_load = native_teacher->loads[m].to(device, dtype).index_select(0, idx);
      const auto t_delay = native_teacher->delays[m].to(device, dtype).index_select(0, idx);
      const auto t_imp = native_teacher->impulses[m].to(device, dtype).index_select(0, idx);
      const auto roots = rc.loads[m].index_select(0, pairs_->root_pins);
      const auto target_roots = t_load.index_select(0, pairs_->root_pins);
      const auto nz = roots.abs() > 1e-12;
      const auto rscale = torch::where(nz, target_roots / roots.clamp_min(1e-30), torch::ones_like(roots));
      rc.loads[m] = rc.loads[m].index_copy(0, pairs_->root_pins, roots * rscale);
      const auto d_delta = (t_delay.index_select(0, pairs_->sinks)
                            - rc.delays[m].index_select(0, pairs_->sinks)).clamp_min(0.0);
      rc.delays[m] = rc.delays[m].index_add(0, pairs_->sinks, d_delta);
      rc.impulses[m] = rc.impulses[m].index_copy(0, pairs_->sinks, t_imp.index_select(0, pairs_->sinks));
    }
  }

  const auto net_delay_r = rc.delays[1].index_select(0, leaf_sink_compact_);
  const auto net_delay_f = rc.delays[2].index_select(0, leaf_sink_compact_);
  const auto net_imp_r = rc.impulses[1].index_select(0, leaf_sink_compact_);
  const auto net_imp_f = rc.impulses[2].index_select(0, leaf_sink_compact_);
  const auto driver_load = rc.loads[0].index_select(0, leaf_driver_compact_);

  // LCB combinational Liberty lookup on timing.device / timing.dtype
  const auto t_opts = torch::TensorOptions().device(timing.device).dtype(timing.dtype);
  const auto cells_t = leaf_libcell_ids_.to(timing.device);
  const auto arcs_t = leaf_libarc_ids_.to(timing.device);
  const auto in_slew = torch::zeros({leaf_pair_count()}, t_opts);
  const auto load_t = driver_load.to(timing.device, timing.dtype);
  const auto d_r = timing.lut_entry_vectorized(cells_t, in_slew, load_t, arcs_t, timing.arcs_info.r_delay_luts);
  const auto d_f = timing.lut_entry_vectorized(cells_t, in_slew, load_t, arcs_t, timing.arcs_info.f_delay_luts);
  const auto s_r = timing.lut_entry_vectorized(cells_t, in_slew, load_t, arcs_t, timing.arcs_info.r_trans_luts);
  const auto s_f = timing.lut_entry_vectorized(cells_t, in_slew, load_t, arcs_t, timing.arcs_info.f_trans_luts);

  torch::Tensor cell_delay, cell_slew;
  if (smooth_extremum) {
    cell_delay = pairwise_lse_max(d_r, d_f, extremum_tau_ps).to(device, dtype);
    cell_slew = pairwise_lse_max(s_r, s_f, extremum_tau_ps).clamp_min(0.0).to(device, dtype);
  } else {
    cell_delay = torch::maximum(d_r, d_f).to(device, dtype);
    cell_slew = torch::maximum(s_r, s_f).clamp_min(0.0).to(device, dtype);
  }

  state.late_rise_arrival_ps.index_copy_(0, leaf_sink_rows_, (net_delay_r + cell_delay).clamp_min(0.0));
  state.late_fall_arrival_ps.index_copy_(0, leaf_sink_rows_, (net_delay_f + cell_delay).clamp_min(0.0));
  state.late_rise_slew_ps.index_copy_(0, leaf_sink_rows_, (cell_slew.square() + net_imp_r.clamp_min(0.0)).sqrt());
  state.late_fall_slew_ps.index_copy_(0, leaf_sink_rows_, (cell_slew.square() + net_imp_f.clamp_min(0.0)).sqrt());
  state.leaf_pair_count = leaf_pair_count();
  return state;
}

torch::Tensor LcbFfClock::launch_capture_pair_adjoint(const torch::Tensor& grad_r_aat,
                                                      const torch::Tensor& grad_f_aat) const {
  if (!has_leaf_clocks()) return grad_r_aat.new_zeros({0});
  const auto sum_grad = (grad_r_aat + grad_f_aat).index_select(0, pair_rows_.to(grad_r_aat.device()));
  TORCH_CHECK(torch::isfinite(sum_grad).all().item<bool>(), "non-finite LCB->FF clock arrival adjoint");
  return sum_grad.clamp_min(0.0);
}

}  // namespace ecc_placeopt::ops
