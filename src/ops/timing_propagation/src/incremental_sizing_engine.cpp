// SPDX-License-Identifier: BSD-3-Clause
// Incremental event-driven STA and exact phase-loss gate for discrete sizing.
#include "incremental_sizing_engine.h"
#include "incremental_trial_workspace.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "cell_aat_math.h"
#include "net_aat_math.h"
#include "timing_hard_math.h"

namespace dreamplace {
namespace {

void require(bool cond, const std::string& msg)
{
  if (!cond) throw std::invalid_argument(msg);
}

bool bitsChanged(double a, double b)
{
  return std::isnan(a) || std::isnan(b) || std::memcmp(&a, &b, sizeof(double)) != 0;
}

constexpr double kUnreachableAat = -2.0e8;
constexpr double kUnreachableAatGuard = -1.0e8;
constexpr double kUnconstrainedRat = 2.0e8;
constexpr double kUnconstrainedRatGuard = 1.0e8;

inline bool valueChanged(double old_v, double new_v, double abs_tol, double rel_tol) noexcept
{
  if (abs_tol <= 0.0 && rel_tol <= 0.0) {
    return bitsChanged(old_v, new_v);
  }
  if (std::isnan(old_v) || std::isnan(new_v)
      || std::isinf(old_v) || std::isinf(new_v)) {
    return bitsChanged(old_v, new_v);
  }
  const bool old_sentinel = (old_v <= kUnreachableAatGuard || old_v >= kUnconstrainedRatGuard);
  const bool new_sentinel = (new_v <= kUnreachableAatGuard || new_v >= kUnconstrainedRatGuard);
  if (old_sentinel != new_sentinel) return true;
  if (old_sentinel && new_sentinel) return bitsChanged(old_v, new_v);
  const double diff = std::abs(new_v - old_v);
  const double scale = std::max(std::abs(old_v), std::abs(new_v));
  const double tol = std::max(abs_tol, rel_tol * scale);
  return diff > tol;
}

bool parseNonNegEnvDouble(const char* name, double& out)
{
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return false;
  char* end = nullptr;
  const double val = std::strtod(raw, &end);
  if (end == raw || !std::isfinite(val) || val < 0.0) return false;
  out = val;
  return true;
}

void applyEarlyStopEnvOverrides(IncrementalSizingEngine::EarlyStopConfig& cfg)
{
  double v = 0.0;
  if (parseNonNegEnvDouble("ECC_PLACEOPT_INC_EXACT", v) && v > 0.0) {
    cfg.relative_arc_delay_tolerance = 0.0;
    cfg.absolute_arc_delay_eps_ps = 0.0;
    cfg.relative_slew_tolerance = 0.0;
    cfg.absolute_slew_eps_ps = 0.0;
    cfg.relative_arrival_tolerance = 0.0;
    cfg.absolute_arrival_eps_ps = 0.0;
  } else {
    if (parseNonNegEnvDouble("ECC_PLACEOPT_INC_ARC_REL_TOL", v)) {
      cfg.relative_arc_delay_tolerance = v;
    }
    if (parseNonNegEnvDouble("ECC_PLACEOPT_INC_ARC_ABS_PS", v)) {
      cfg.absolute_arc_delay_eps_ps = v;
    }
    if (parseNonNegEnvDouble("ECC_PLACEOPT_INC_ARR_REL_TOL", v)
        || parseNonNegEnvDouble("ECC_PLACEOPT_INC_REL_TOL", v)) {
      cfg.relative_arrival_tolerance = v;
    }
    if (parseNonNegEnvDouble("ECC_PLACEOPT_INC_ARR_ABS_PS", v)) {
      cfg.absolute_arrival_eps_ps = v;
    }
    if (parseNonNegEnvDouble("ECC_PLACEOPT_INC_SLEW_REL_TOL", v)) {
      cfg.relative_slew_tolerance = v;
    }
    if (parseNonNegEnvDouble("ECC_PLACEOPT_INC_SLEW_ABS_PS", v)) {
      cfg.absolute_slew_eps_ps = v;
    }
  }
  if (parseNonNegEnvDouble("ECC_PLACEOPT_INC_RAT_PRUNE", v)) {
    cfg.enable_rat_slack_pruning = (v > 0.0);
  }
  if (parseNonNegEnvDouble("ECC_PLACEOPT_INC_RAT_TIEBREAK", v)) {
    cfg.accept_zero_loss_failing_pin_speedup = (v > 0.0);
  }
}

inline bool edgeDelayBitsChanged(
    const detail::CachedEdgeDelay& a, const detail::CachedEdgeDelay& b) noexcept
{
  if (a.active_mask != b.active_mask) return true;
  if (bitsChanged(a.rs, b.rs) || bitsChanged(a.fs, b.fs)) return true;
  for (int k = 0; k < 4; ++k) {
    if ((b.active_mask & (1 << k)) && bitsChanged(a.d[k], b.d[k])) return true;
  }
  return false;
}

inline bool edgeDelaySignificantChanged(
    const detail::CachedEdgeDelay& prev, const detail::CachedEdgeDelay& next,
    double abs_tol, double rel_tol) noexcept
{
  if (prev.active_mask != next.active_mask) return true;
  for (int k = 0; k < 4; ++k) {
    if ((next.active_mask & (1 << k))
        && valueChanged(prev.d[k], next.d[k], abs_tol, rel_tol)) {
      return true;
    }
  }
  return false;
}

inline void applyEdgeDelayToArrival(
    bool is_clk2q,
    const detail::CachedEdgeDelay& cd,
    double src_ra,
    double src_fa,
    double& out_ra,
    double& out_fa,
    bool pairwise_smooth = false,
    double pairwise_alpha = 20.0) noexcept
{
  if (is_clk2q) {
    out_ra = (cd.active_mask & 1) ? cd.d[0] : kUnreachableAat;
    out_fa = (cd.active_mask & 8) ? cd.d[3] : kUnreachableAat;
    return;
  }
  out_ra = kUnreachableAat;
  out_fa = kUnreachableAat;
  const uint8_t m = cd.active_mask;
  if (m == 0) return;
  const bool has_rr = (m & 1) && src_ra > kUnreachableAatGuard;
  const bool has_fr = (m & 4) && src_fa > kUnreachableAatGuard;
  const bool has_rf = (m & 2) && src_ra > kUnreachableAatGuard;
  const bool has_ff = (m & 8) && src_fa > kUnreachableAatGuard;
  if (!pairwise_smooth) {
    if (has_rr) timing::hardMaximum(out_ra, src_ra + cd.d[0]);
    if (has_fr) timing::hardMaximum(out_ra, src_fa + cd.d[2]);
    if (has_rf) timing::hardMaximum(out_fa, src_ra + cd.d[1]);
    if (has_ff) timing::hardMaximum(out_fa, src_fa + cd.d[3]);
    return;
  }
  double wa = 0.0, wb = 0.0;
  if (has_rr && has_fr) {
    out_ra = pairMaximum(src_ra + cd.d[0], src_fa + cd.d[2], true, pairwise_alpha, wa, wb);
  } else if (has_rr) {
    out_ra = src_ra + cd.d[0];
  } else if (has_fr) {
    out_ra = src_fa + cd.d[2];
  }
  if (has_ff && has_rf) {
    out_fa = pairMaximum(src_fa + cd.d[3], src_ra + cd.d[1], true, pairwise_alpha, wa, wb);
  } else if (has_ff) {
    out_fa = src_fa + cd.d[3];
  } else if (has_rf) {
    out_fa = src_ra + cd.d[1];
  }
}

std::vector<std::array<uint8_t, 2>> copyBoolPairs(
    const std::vector<std::array<uint8_t, 2>>& src, std::size_t expected_rows, const std::string& name)
{
  if (src.empty()) return std::vector<std::array<uint8_t, 2>>(expected_rows, {1, 1});
  require(src.size() == expected_rows, name + " must have shape [rows, 2]");
  return src;
}

void clk2qSingleRow(
    const std::array<int64_t, 8>& arc, double cap_r, double cap_f,
    const std::vector<double>& clk_r, const std::vector<double>& clk_f,
    TimingLutTable<double> delay_rise, TimingLutTable<double> delay_fall,
    TimingLutTable<double> tran_rise, TimingLutTable<double> tran_fall,
    bool smooth_pairwise, double alpha, double out[4])
{
  const int64_t clock_pin = arc[0];
  const int64_t row = arc[3];
  const bool rising_edge = arc[5] == 1 || arc[5] == 0;
  const bool falling_edge = arc[5] == -1 || arc[5] == 0;
  const double neg_inf = -std::numeric_limits<double>::infinity();
  double rise_update = neg_inf, fall_update = neg_inf;
  double rise_tran = 0.0, fall_tran = 0.0;
  if (arc[4] == 1) {
    if (rising_edge) {
      timingLutQueryPairValue(delay_rise, tran_rise, row, clk_r[clock_pin], cap_r, rise_update, rise_tran);
    }
    if (falling_edge) {
      timingLutQueryPairValue(delay_fall, tran_fall, row, clk_f[clock_pin], cap_f, fall_update, fall_tran);
    }
  } else if (arc[4] == -1) {
    if (rising_edge) {
      timingLutQueryPairValue(delay_fall, tran_fall, row, clk_r[clock_pin], cap_f, fall_update, fall_tran);
    }
    if (falling_edge) {
      timingLutQueryPairValue(delay_rise, tran_rise, row, clk_f[clock_pin], cap_r, rise_update, rise_tran);
    }
  } else {
    double rr = neg_inf, rf = neg_inf, fr = neg_inf, ff = neg_inf;
    double rr_t = neg_inf, rf_t = neg_inf, fr_t = neg_inf, ff_t = neg_inf;
    if (rising_edge) {
      timingLutQueryPairValue(delay_rise, tran_rise, row, clk_r[clock_pin], cap_r, rr, rr_t);
      timingLutQueryPairValue(delay_fall, tran_fall, row, clk_r[clock_pin], cap_f, rf, rf_t);
    }
    if (falling_edge) {
      timingLutQueryPairValue(delay_rise, tran_rise, row, clk_f[clock_pin], cap_r, fr, fr_t);
      timingLutQueryPairValue(delay_fall, tran_fall, row, clk_f[clock_pin], cap_f, ff, ff_t);
    }
    double wa = 0.0, wb = 0.0;
    rise_update = pairMaximum(rr, fr, smooth_pairwise, alpha, wa, wb);
    fall_update = pairMaximum(rf, ff, smooth_pairwise, alpha, wa, wb);
    const double rt_val = pairMaximum(rr_t, fr_t, smooth_pairwise, alpha, wa, wb);
    const double ft_val = pairMaximum(rf_t, ff_t, smooth_pairwise, alpha, wa, wb);
    rise_tran = std::isfinite(rt_val) ? rt_val : 0.0;
    fall_tran = std::isfinite(ft_val) ? ft_val : 0.0;
  }
  out[0] = rise_update;
  out[1] = fall_update;
  out[2] = rise_tran;
  out[3] = fall_tran;
}

double smoothMergeValues(
    double initial, const double* contribs, std::size_t count, double tau)
{
  if (count == 1 && tau > 0.0) {
    const double v0 = contribs[0];
    if (std::isfinite(v0) && std::isfinite(initial) && v0 > initial
        && (initial - v0) <= -40.0 * tau) {
      return v0 + 0.0;
    }
  }
  double maximum = initial;
  for (std::size_t i = 0; i < count; ++i) {
    const double v = contribs[i];
    maximum = std::isnan(maximum) ? maximum : (std::isnan(v) ? v : std::max(maximum, v));
  }
  if (!std::isfinite(maximum)) return maximum;
  if (tau > 0.0) {
    // exp(-40) ~= 4.25e-18 < 0.02 * DBL_EPSILON; since sum >= 1.0, terms <= -40*tau
    // cannot alter a single bit of sum in IEEE 754 double precision.
    const double underflow_cutoff = -40.0 * tau;
    const double inv_tau = 1.0 / tau;
    const double d_init = initial - maximum;
    double sum = (d_init == 0.0) ? 1.0
                                 : ((d_init <= underflow_cutoff) ? 0.0 : std::exp(d_init * inv_tau));
    for (std::size_t i = 0; i < count; ++i) {
      const double d = contribs[i] - maximum;
      if (d == 0.0) {
        sum += 1.0;
      } else if (d > underflow_cutoff) {
        sum += std::exp(d * inv_tau);
      }
    }
    if (sum == 1.0) return maximum;
    return maximum + tau * std::log(std::max(sum, 1.0e-30));
  }
  double sum = std::exp((initial - maximum) / tau);
  for (std::size_t i = 0; i < count; ++i) {
    sum += std::exp((contribs[i] - maximum) / tau);
  }
  return maximum + tau * std::log(std::max(sum, 1.0e-30));
}

}  // namespace

TimingLutTable<double> IncrementalSizingEngine::LutStorage::view() const
{
  return {values.data(), transitions.data(), capacitances.data(),
          transition_dims.data(), capacitance_dims.data(),
          rows, value_stride, transition_stride, capacitance_stride};
}

IncrementalSizingEngine::IncrementalSizingEngine(const Config& config)
{
  num_pins_ = config.num_pins;
  num_nets_ = config.num_nets;
  num_instances_ = config.num_instances;
  num_cells_ = config.num_cells;
  initial_num_pins_ = num_pins_;
  initial_num_instances_ = num_instances_;
  require(num_pins_ > 0 && num_nets_ >= 0 && num_instances_ >= 0 && num_cells_ > 0,
          "invalid IncrementalSizingEngine dimensions");

  smooth_aggregation_ = config.aggregation_mode == "smooth";
  aggregation_tau_ps_ = config.aggregation_tau_ps;
  pairwise_smooth_ = config.pairwise_smooth;
  pairwise_alpha_ = config.pairwise_alpha;
  slew_epsilon_ = config.slew_epsilon;
  early_stop_ = config.early_stop;
  applyEarlyStopEnvOverrides(early_stop_);

  pin_owner_ = config.pin2node_map;
  pin_net_ = config.pin2net_map;
  pin_lib_offset_ = config.pin_2_libpin_offset;
  inst_cell_id_ = config.inst_cell_id;
  cell_arc_start_ = config.cell_id_2_arc_id_start;
  cell_pin_start_ = config.cell_id_2_libpin_id_start;
  require(static_cast<int>(pin_owner_.size()) == num_pins_
              && static_cast<int>(pin_net_.size()) == num_pins_
              && static_cast<int>(pin_lib_offset_.size()) == num_pins_,
          "pin metadata lengths must equal num_pins");
  require(static_cast<int>(inst_cell_id_.size()) == num_instances_,
          "inst_cell_id length must equal num_instances");
  require(static_cast<int>(cell_arc_start_.size()) == num_cells_ + 1
              && static_cast<int>(cell_pin_start_.size()) == num_cells_ + 1,
          "cell start offset lengths must equal num_cells + 1");

  const auto& raw_lib_arcs = config.flat_libarc_info;
  std::vector<int64_t> raw_check_types(raw_lib_arcs.size(), 0);
  if (!config.flat_libarc_check_types.empty()) {
    raw_check_types = config.flat_libarc_check_types;
    require(raw_check_types.size() == raw_lib_arcs.size(),
            "flat_libarc_check_types length must equal flat_libarc_info rows");
  }
  lib_arc_sigs_.resize(raw_lib_arcs.size());
  for (std::size_t i = 0; i < raw_lib_arcs.size(); ++i) {
    lib_arc_sigs_[i] = {raw_lib_arcs[i][0], raw_lib_arcs[i][1],
                        raw_lib_arcs[i][4], raw_lib_arcs[i][5], raw_check_types[i]};
  }

  lib_pin_values_[0] = config.flat_lib_pin_cap;
  lib_pin_values_[1] = config.flat_lib_pin_rcap;
  lib_pin_values_[2] = config.flat_lib_pin_fcap;
  lib_pin_values_[3] = config.flat_lib_pin_slew_limit;
  lib_pin_values_[4] = config.flat_lib_pin_cap_limit;

  pin_values_[0] = config.pin_cap_base;
  pin_values_[1] = config.pin_rcap_base;
  pin_values_[2] = config.pin_fcap_base;
  pin_values_[3] = config.pin_slew_limit;
  pin_values_[4] = config.pin_cap_limit;
  constexpr std::array<const char*, 5> base_pin_keys{
      "pin_cap_base", "pin_rcap_base", "pin_fcap_base",
      "pin_slew_limit", "pin_cap_limit"};
  for (int lane = 0; lane < 5; ++lane) {
    require(static_cast<int>(pin_values_[lane].size()) == num_pins_,
            std::string(base_pin_keys[lane]) + " length mismatch");
  }

  lib_arc_pin_offsets_.assign(raw_lib_arcs.size(), {-1, -1});
  if (!config.lib_arc_pin_offsets.empty()) {
    require(config.lib_arc_pin_offsets.size() == raw_lib_arcs.size(),
            "lib_arc_pin_offsets length must equal flat_libarc_info rows");
    lib_arc_pin_offsets_ = config.lib_arc_pin_offsets;
  } else {
    for (int cell = 0; cell < num_cells_; ++cell) {
      const int64_t p_start = cell_pin_start_[cell];
      const int64_t p_end = cell_pin_start_[cell + 1];
      if (p_end - p_start != 2) continue;
      int in_off = 0, out_off = 1;
      if (lib_pin_values_[0][p_start + 1] > 0.0 && lib_pin_values_[0][p_start] == 0.0) {
        in_off = 1;
        out_off = 0;
      }
      for (int64_t a = cell_arc_start_[cell]; a < cell_arc_start_[cell + 1]; ++a) {
        if (raw_lib_arcs[a][0] != raw_lib_arcs[a][1] && raw_check_types[a] == 0) {
          lib_arc_pin_offsets_[a] = {in_off, out_off};
        }
      }
    }
  }

  net_pins_.resize(num_nets_);
  node_pins_.resize(num_instances_);
  for (int pin = 0; pin < num_pins_; ++pin) {
    const int net = pin_net_[pin];
    if (net >= 0 && net < num_nets_) net_pins_[net].push_back(pin);
    const int owner = pin_owner_[pin];
    if (owner >= 0 && owner < num_instances_ && pin_lib_offset_[pin] >= 0) {
      node_pins_[owner].push_back(pin);
    }
  }

  // Parse 6 LUT tables: r_delay, f_delay, r_trans, f_trans, r_check, f_check.
  for (int idx = 0; idx < 6; ++idx) {
    const auto& src = config.luts[idx];
    require(src.rows > 0 && src.value_stride > 0
                && src.transition_stride > 0 && src.capacitance_stride > 0,
            "LUT matrices must have positive dimensions");
    auto& dst = luts_[idx];
    dst.rows = src.rows;
    dst.value_stride = src.value_stride;
    dst.transition_stride = src.transition_stride;
    dst.capacitance_stride = src.capacitance_stride;
    dst.values = src.values;
    dst.transitions = src.transitions;
    dst.capacitances = src.capacitances;
    dst.transition_dims = src.transition_dims;
    dst.capacitance_dims = src.capacitance_dims;
  }

  cell_arcs_ = config.cell_arcs;
  const auto& level_start = config.cell_level_start;
  require(level_start.size() >= 2, "cell_level_start must have at least 2 entries");
  clock_end_ = static_cast<int>(level_start[1]);
  setup_arcs_ = config.setup_arcs;
  check_arcs_ = config.check_arcs;

  auto index_node_arcs = [&](const std::vector<ArcRow>& arcs,
                             std::vector<std::vector<int>>& out) {
    out.resize(num_instances_);
    for (int i = 0; i < static_cast<int>(arcs.size()); ++i) {
      const int out_pin = static_cast<int>(arcs[i][1]);
      if (out_pin >= 0 && out_pin < num_pins_) {
        const int owner = pin_owner_[out_pin];
        if (owner >= 0 && owner < num_instances_ && arcs[i][3] >= 0) {
          out[owner].push_back(i);
        }
      }
    }
  };
  index_node_arcs(cell_arcs_, node_cell_arcs_);
  index_node_arcs(setup_arcs_, node_setup_arcs_);
  index_node_arcs(check_arcs_, node_check_arcs_);

  // Parse StaticRcForest (unified across placement FLUTE RC and GR RouteSnapshot).
  const auto& rc_cfg = config.rc_forest;
  rc_forest_.wire_cap = rc_cfg.wire_cap;
  rc_forest_.incoming_resistance = rc_cfg.incoming_resistance;
  rc_forest_.parent = rc_cfg.parent;
  rc_forest_.child_start = rc_cfg.child_start;
  rc_forest_.children = rc_cfg.children;
  rc_forest_.topo = rc_cfg.topo;
  rc_forest_.topo_start = rc_cfg.topo_start;
  rc_forest_.tree_by_net = rc_cfg.tree_by_net;
  rc_forest_.pin_to_vertex = rc_cfg.pin_to_vertex;
  rc_forest_.vertex_count = static_cast<int>(rc_forest_.wire_cap.size());
  require(static_cast<int>(rc_forest_.incoming_resistance.size()) == rc_forest_.vertex_count
              && static_cast<int>(rc_forest_.parent.size()) == rc_forest_.vertex_count
              && static_cast<int>(rc_forest_.child_start.size()) == rc_forest_.vertex_count + 1
              && static_cast<int>(rc_forest_.tree_by_net.size()) == num_nets_
              && static_cast<int>(rc_forest_.pin_to_vertex.size()) == num_pins_,
          "rc_forest array dimensions do not align");

  rc_forest_.adj_children.resize(rc_forest_.vertex_count);
  for (int v = 0; v < rc_forest_.vertex_count; ++v) {
    const int cs = rc_forest_.child_start[v];
    const int ce = rc_forest_.child_start[v + 1];
    rc_forest_.adj_children[v].assign(
        rc_forest_.children.begin() + cs, rc_forest_.children.begin() + ce);
  }
  const int num_rc_trees =
      rc_forest_.topo_start.empty() ? 0 : static_cast<int>(rc_forest_.topo_start.size()) - 1;
  rc_forest_.net_topo.resize(num_rc_trees);
  for (int t = 0; t < num_rc_trees; ++t) {
    const int tb = rc_forest_.topo_start[t];
    const int te = rc_forest_.topo_start[t + 1];
    if (te > tb) {
      rc_forest_.net_topo[t].assign(
          rc_forest_.topo.begin() + tb, rc_forest_.topo.begin() + te);
    }
  }
  rc_forest_.vertex_net.assign(rc_forest_.vertex_count, -1);
  for (int net = 0; net < num_nets_; ++net) {
    const int t = rc_forest_.tree_by_net[net];
    if (t >= 0 && t < num_rc_trees) {
      for (int v : rc_forest_.net_topo[t]) rc_forest_.vertex_net[v] = net;
    }
  }
  if (!rc_cfg.incoming_wire_cap.empty()) {
    rc_forest_.incoming_wire_cap = rc_cfg.incoming_wire_cap;
    require(static_cast<int>(rc_forest_.incoming_wire_cap.size()) == rc_forest_.vertex_count,
            "incoming_wire_cap length mismatch");
  } else {
    rc_forest_.incoming_wire_cap.assign(rc_forest_.vertex_count, 0.0);
    for (int t = 0; t < num_rc_trees; ++t) {
      const auto& topo = rc_forest_.net_topo[t];
      for (int k = static_cast<int>(topo.size()) - 1; k >= 1; --k) {
        const int v = topo[k];
        double child_half = 0.0;
        for (int ch : rc_forest_.adj_children[v]) {
          child_half += 0.5 * rc_forest_.incoming_wire_cap[ch];
        }
        rc_forest_.incoming_wire_cap[v] =
            std::max(0.0, 2.0 * (rc_forest_.wire_cap[v] - child_half));
      }
    }
  }

  rc_forest_.scratch_cap_r.assign(rc_forest_.vertex_count, 0.0);
  rc_forest_.scratch_cap_f.assign(rc_forest_.vertex_count, 0.0);
  rc_forest_.scratch_load_r.assign(rc_forest_.vertex_count, 0.0);
  rc_forest_.scratch_load_f.assign(rc_forest_.vertex_count, 0.0);
  rc_forest_.scratch_delay_r.assign(rc_forest_.vertex_count, 0.0);
  rc_forest_.scratch_delay_f.assign(rc_forest_.vertex_count, 0.0);
  rc_forest_.scratch_ldelay_r.assign(rc_forest_.vertex_count, 0.0);
  rc_forest_.scratch_ldelay_f.assign(rc_forest_.vertex_count, 0.0);
  rc_forest_.scratch_beta_r.assign(rc_forest_.vertex_count, 0.0);
  rc_forest_.scratch_beta_f.assign(rc_forest_.vertex_count, 0.0);

  if (!rc_cfg.vertex_x_dbu.empty() && !rc_cfg.vertex_y_dbu.empty()) {
    vertex_x_dbu_ = rc_cfg.vertex_x_dbu;
    vertex_y_dbu_ = rc_cfg.vertex_y_dbu;
    require(static_cast<int>(vertex_x_dbu_.size()) == rc_forest_.vertex_count
                && static_cast<int>(vertex_y_dbu_.size()) == rc_forest_.vertex_count,
            "rc_forest vertex_x_dbu/vertex_y_dbu length mismatch");
  }
  rc_dbu_ = rc_cfg.dbu;
  rc_r_unit_ = rc_cfg.r_unit;
  rc_c_unit_ = rc_cfg.c_unit;
  flute_powv_file_ = rc_cfg.flute_powv_file;
  flute_post_file_ = rc_cfg.flute_post_file;

  pin_load_r_.assign(num_pins_, 0.0);
  pin_load_f_.assign(num_pins_, 0.0);
  pin_delay_r_.assign(num_pins_, 0.0);
  pin_delay_f_.assign(num_pins_, 0.0);
  pin_impulse_r_.assign(num_pins_, 0.0);
  pin_impulse_f_.assign(num_pins_, 0.0);
  for (int net = 0; net < num_nets_; ++net) {
    recomputeNetRc(net, false, nullptr);
  }

  sparse_mode_ = config.sparse_mode;
  cell_arc_dst_states_.resize(cell_arcs_.size());
  setup_arc_endpoints_.resize(setup_arcs_.size());
  check_arc_endpoints_.resize(check_arcs_.size());
  pin_states_.resize(num_pins_);
  pin_net_sink_states_.resize(num_pins_);

  if (sparse_mode_) {
    const auto& sp = config.sparse;
    state_pin_ = sp.state_pin;
    state_slew_group_ = sp.state_slew_group;
    state_level_ = sp.state_level;
    num_states_ = static_cast<int>(state_pin_.size());
    require(static_cast<int>(state_slew_group_.size()) == num_states_
                && static_cast<int>(state_level_.size()) == num_states_,
            "sparse state arrays do not align");
    if (!sp.state_source_type.empty()) {
      state_source_type_ = sp.state_source_type;
      require(static_cast<int>(state_source_type_.size()) == num_states_,
              "state_source_type length mismatch");
    } else {
      state_source_type_.assign(num_states_, 1);
    }
    if (!sp.state_role.empty()) {
      state_role_ = sp.state_role;
      require(static_cast<int>(state_role_.size()) == num_states_,
              "state_role length mismatch");
    } else {
      state_role_.assign(num_states_, 0);
    }
    num_slew_groups_ = 0;
    max_level_ = 0;
    for (int s = 0; s < num_states_; ++s) {
      num_slew_groups_ = std::max(num_slew_groups_, state_slew_group_[s] + 1);
      max_level_ = std::max(max_level_, state_level_[s]);
      pin_states_[state_pin_[s]].push_back(s);
    }
    state_valid_ = copyBoolPairs(sp.state_valid, num_states_, "state_valid");
    state_seed_ = copyBoolPairs(sp.state_seed, num_states_, "state_seed");
    require(static_cast<int>(sp.state_reference.size()) == num_states_,
            "state_reference shape mismatch");
    state_reference_ = sp.state_reference;

    state_in_edges_.resize(num_states_);
    state_out_states_.resize(num_states_);
    group_states_.resize(num_slew_groups_);
    group_out_states_.resize(num_slew_groups_);
    for (int s = 0; s < num_states_; ++s) {
      group_states_[state_slew_group_[s]].push_back(s);
    }

    auto add_cell_edges = [&](const std::vector<std::array<int64_t, 3>>& edges,
                              const std::vector<int64_t>& masks,
                              const char* edge_key,
                              IncomingEdge::Kind kind) {
      require(edges.size() == masks.size(), std::string(edge_key) + " mask length mismatch");
      // Sort by destination level preserving original row order within each level,
      // matching SparseTimingSchedule._levels().
      std::vector<std::size_t> order(edges.size());
      for (std::size_t i = 0; i < edges.size(); ++i) order[i] = i;
      std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return state_level_[edges[a][2]] < state_level_[edges[b][2]];
      });
      for (std::size_t idx : order) {
        const int arc_id = static_cast<int>(edges[idx][0]);
        const int src = static_cast<int>(edges[idx][1]);
        const int dst = static_cast<int>(edges[idx][2]);
        const int mask = static_cast<int>(masks[idx]);
        state_in_edges_[dst].push_back({kind, arc_id, src, dst, mask, {0.0, 0.0, 1.0, 1.0}});
        if (kind == IncomingEdge::Kind::kCell) {
          state_out_states_[src].push_back(dst);
        }
        group_out_states_[state_slew_group_[src]].push_back(dst);
        cell_arc_dst_states_[arc_id].push_back(dst);
      }
    };
    add_cell_edges(sp.cell_edges, sp.cell_transition_mask, "cell_edges", IncomingEdge::Kind::kCell);
    add_cell_edges(sp.slew_only_cell_edges, sp.slew_only_cell_transition_mask,
                   "slew_only_cell_edges", IncomingEdge::Kind::kSlewOnlyCell);

    {
      const auto& net_edges = sp.net_edges;
      const auto& net_masks = sp.net_transition_mask;
      const auto& adj_arr = sp.net_threshold_adjustments;
      require(net_edges.size() == net_masks.size() && adj_arr.size() == net_edges.size(),
              "net_edges arrays do not align");
      std::vector<std::size_t> order(net_edges.size());
      for (std::size_t i = 0; i < net_edges.size(); ++i) order[i] = i;
      std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return state_level_[net_edges[a][2]] < state_level_[net_edges[b][2]];
      });
      for (std::size_t idx : order) {
        const int src = static_cast<int>(net_edges[idx][1]);
        const int dst = static_cast<int>(net_edges[idx][2]);
        const int mask = static_cast<int>(net_masks[idx]);
        state_in_edges_[dst].push_back(
            {IncomingEdge::Kind::kNet, -1, src, dst, mask, adj_arr[idx]});
        state_out_states_[src].push_back(dst);
        group_out_states_[state_slew_group_[src]].push_back(dst);
        pin_net_sink_states_[state_pin_[dst]].push_back(dst);
      }
    }

    const auto& check_index = sp.check_index;
    const auto& check_vals = sp.check_values;
    const auto& legal_mask = sp.legal_checks;
    require(check_index.size() == legal_mask.size()
                && check_vals.size() == check_index.size(),
            "sparse check arrays do not align");

    std::map<int, int> pin_to_ep;
    for (std::size_t c = 0; c < check_index.size(); ++c) {
      if (!legal_mask[c]) continue;
      const int st = static_cast<int>(check_index[c][0]);
      const int pin = state_pin_[st];
      auto [it, inserted] = pin_to_ep.emplace(pin, static_cast<int>(endpoint_pins_.size()));
      if (inserted) endpoint_pins_.push_back(pin);
    }
    // Match np.unique(endpoint_pin) sorted endpoint ordering.
    std::sort(endpoint_pins_.begin(), endpoint_pins_.end());
    pin_to_ep.clear();
    for (int e = 0; e < static_cast<int>(endpoint_pins_.size()); ++e) {
      pin_to_ep[endpoint_pins_[e]] = e;
    }
    num_endpoints_ = static_cast<int>(endpoint_pins_.size());
    endpoint_sparse_checks_.resize(num_endpoints_);
    state_endpoint_indices_.resize(num_states_);
    state_sparse_checks_.resize(num_states_);
    group_endpoint_indices_.resize(num_slew_groups_);

    for (std::size_t c = 0; c < check_index.size(); ++c) {
      if (!legal_mask[c]) continue;
      const int st = static_cast<int>(check_index[c][0]);
      const int check_row = static_cast<int>(check_index[c][2]);
      const int transition = static_cast<int>(check_index[c][3]);
      const int ep = pin_to_ep.at(state_pin_[st]);
      const int id = static_cast<int>(sparse_checks_.size());
      sparse_checks_.push_back(
          {st, check_row, transition, ep,
           check_vals[c][0], check_vals[c][1], check_vals[c][2]});
      endpoint_sparse_checks_[ep].push_back(id);
      state_sparse_checks_[st].push_back(id);
      state_endpoint_indices_[st].push_back(ep);
      if (check_row >= 0) {
        require(check_row < static_cast<int>(check_arcs_.size()),
                "sparse check_index references out-of-range check_arcs row");
        group_endpoint_indices_[state_slew_group_[st]].push_back(ep);
        check_arc_endpoints_[check_row].push_back(ep);
      }
    }
  } else {
    // Schema 2 flat pin schedule.
    num_states_ = num_pins_;
    num_slew_groups_ = num_pins_;
    state_pin_.resize(num_pins_);
    state_slew_group_.resize(num_pins_);
    for (int p = 0; p < num_pins_; ++p) {
      state_pin_[p] = p;
      state_slew_group_[p] = p;
      pin_states_[p].push_back(p);
    }
    state_valid_.assign(num_pins_, {1, 1});
    state_seed_.assign(num_pins_, {0, 0});
    state_reference_.assign(num_pins_, {-2e8, -2e8, 0.0, 0.0});

    const auto& start_pins = config.start_pins;
    const auto& start_ra = config.start_rAAT;
    const auto& start_fa = config.start_fAAT;
    const auto& start_rs = config.start_rtran;
    const auto& start_fs = config.start_ftran;
    for (std::size_t i = 0; i < start_pins.size(); ++i) {
      const int p = static_cast<int>(start_pins[i]);
      state_seed_[p] = {1, 1};
      state_reference_[p] = {start_ra[i], start_fa[i], start_rs[i], start_fs[i]};
    }

    const auto& clock_pins = config.clock_pins;
    clock_rtran_ = config.clock_rtran;
    clock_ftran_ = config.clock_ftran;

    state_in_edges_.resize(num_pins_);
    state_out_states_.resize(num_pins_);
    group_states_.resize(num_pins_);
    group_out_states_.resize(num_pins_);
    for (int p = 0; p < num_pins_; ++p) group_states_[p].push_back(p);

    for (int i = 0; i < clock_end_; ++i) {
      const int dst = static_cast<int>(cell_arcs_[i][1]);
      state_in_edges_[dst].push_back(
          {IncomingEdge::Kind::kClk2q, i, -1, dst, 15, {0.0, 0.0, 1.0, 1.0}});
      cell_arc_dst_states_[i].push_back(dst);
    }
    const auto& net_arcs = config.net_arcs;
    for (int i = clock_end_; i < static_cast<int>(cell_arcs_.size()); ++i) {
      const int src = static_cast<int>(cell_arcs_[i][0]);
      const int dst = static_cast<int>(cell_arcs_[i][1]);
      state_in_edges_[dst].push_back(
          {IncomingEdge::Kind::kCell, i, src, dst, 15, {0.0, 0.0, 1.0, 1.0}});
      if (src != dst) {
        state_out_states_[src].push_back(dst);
        group_out_states_[src].push_back(dst);
      }
      cell_arc_dst_states_[i].push_back(dst);
    }
    for (const auto& na : net_arcs) {
      const int src = static_cast<int>(na[0]);
      const int dst = static_cast<int>(na[1]);
      state_in_edges_[dst].push_back(
          {IncomingEdge::Kind::kNet, -1, src, dst, 9, {0.0, 0.0, 1.0, 1.0}});
      if (src != dst) {
        state_out_states_[src].push_back(dst);
        group_out_states_[src].push_back(dst);
      }
      pin_net_sink_states_[dst].push_back(dst);
    }

    // Topological level assignment over the pin DAG.
    std::vector<int> indeg(num_pins_, 0);
    for (int u = 0; u < num_pins_; ++u) {
      for (int v : state_out_states_[u]) ++indeg[v];
    }
    state_level_.assign(num_pins_, 0);
    std::vector<int> queue;
    queue.reserve(num_pins_);
    for (int u = 0; u < num_pins_; ++u) {
      if (indeg[u] == 0) queue.push_back(u);
    }
    for (std::size_t head = 0; head < queue.size(); ++head) {
      const int u = queue[head];
      for (int v : state_out_states_[u]) {
        state_level_[v] = std::max(state_level_[v], state_level_[u] + 1);
        if (--indeg[v] == 0) queue.push_back(v);
      }
    }
    max_level_ = 0;
    for (int l : state_level_) max_level_ = std::max(max_level_, l);

    // Flat endpoint setup + recovery structures matching PersistentTimingGraph.
    const auto& ep_pins = config.endpoint_pins;
    const auto& ep_rr = config.endpoint_rRAT;
    const auto& ep_fr = config.endpoint_fRAT;
    flat_endpoint_rRAT_.assign(num_pins_, 2e8);
    flat_endpoint_fRAT_.assign(num_pins_, 2e8);
    for (std::size_t i = 0; i < ep_pins.size(); ++i) {
      const int p = static_cast<int>(ep_pins[i]);
      flat_endpoint_rRAT_[p] = ep_rr[i];
      flat_endpoint_fRAT_[p] = ep_fr[i];
    }
    flat_endpoint_valid_ = copyBoolPairs(config.endpoint_valid, num_pins_, "endpoint_valid");
    setup_valid_ = copyBoolPairs(config.setup_valid, setup_arcs_.size(), "setup_valid");

    const std::string& scope = config.metric_scope;
    recovery_uses_live_slew_ =
        config.recovery_uses_live_slew || scope != "setup_plus_recovery";
    recovery_rat_is_capture_deadline_ = config.recovery_rat_is_capture_deadline;

    std::vector<uint8_t> has_setup(num_pins_, 0), has_recovery(num_pins_, 0);
    for (const auto& arc : setup_arcs_) has_setup[arc[1]] = 1;

    std::vector<double> clk_r_by_pin(num_pins_, 0.0), clk_f_by_pin(num_pins_, 0.0);
    for (std::size_t i = 0; i < clock_pins.size(); ++i) {
      clk_r_by_pin[clock_pins[i]] = clock_rtran_[i];
      clk_f_by_pin[clock_pins[i]] = clock_ftran_[i];
    }
    if (recovery_rat_is_capture_deadline_) {
      recovery_deadline_r_ = flat_endpoint_rRAT_;
      recovery_deadline_f_ = flat_endpoint_fRAT_;
      recovery_keep_setup_.assign(num_pins_, {0, 0});
      for (std::size_t i = 0; i < setup_arcs_.size(); ++i) {
        const int p = static_cast<int>(setup_arcs_[i][1]);
        recovery_keep_setup_[p][0] |= setup_valid_[i][0];
        recovery_keep_setup_[p][1] |= setup_valid_[i][1];
      }
    }
    const auto check_valid = copyBoolPairs(config.check_valid, check_arcs_.size(), "check_valid");
    std::vector<double> backend_ref_r(num_pins_, 0.0), backend_ref_f(num_pins_, 0.0);
    if (!recovery_uses_live_slew_ && !recovery_rat_is_capture_deadline_
        && !config.backend_rSlew.empty() && !config.backend_fSlew.empty()) {
      const auto& br = config.backend_rSlew;
      const auto& bf = config.backend_fSlew;
      for (std::size_t i = 0; i < ep_pins.size() && i < br.size(); ++i) {
        backend_ref_r[ep_pins[i]] = br[i];
        backend_ref_f[ep_pins[i]] = bf[i];
      }
    }
    for (std::size_t i = 0; i < check_arcs_.size(); ++i) {
      const auto& arc = check_arcs_[i];
      if (arc[6] == 1) has_setup[arc[1]] = 1;
      if (arc[6] != 3 || !(check_valid[i][0] || check_valid[i][1])) continue;
      has_recovery[arc[1]] = 1;
      const double cslew = arc[5] < 0 ? clk_f_by_pin[arc[0]] : clk_r_by_pin[arc[0]];
      recovery_clock_rtran_.push_back(cslew);
      recovery_clock_ftran_.push_back(cslew);
      recovery_ref_rtran_.push_back(backend_ref_r[arc[1]]);
      recovery_ref_ftran_.push_back(backend_ref_f[arc[1]]);
      recovery_check_rows_.push_back(static_cast<int>(i));
      recovery_valid_.push_back(check_valid[i]);
    }

    pin_to_flat_endpoint_.assign(num_pins_, -1);
    for (int64_t id : ep_pins) {
      const int p = static_cast<int>(id);
      if (scope == "setup_plus_recovery" || !has_recovery[p] || has_setup[p]) {
        if (pin_to_flat_endpoint_[p] < 0) {
          pin_to_flat_endpoint_[p] = static_cast<int>(endpoint_pins_.size());
          endpoint_pins_.push_back(p);
        }
      }
    }
    num_endpoints_ = static_cast<int>(endpoint_pins_.size());
    endpoint_setup_rows_.resize(num_endpoints_);
    endpoint_recovery_rows_.resize(num_endpoints_);
    state_endpoint_indices_.resize(num_states_);
    group_endpoint_indices_.resize(num_slew_groups_);
    for (int row = 0; row < static_cast<int>(setup_arcs_.size()); ++row) {
      const int ep = pin_to_flat_endpoint_[setup_arcs_[row][1]];
      if (ep >= 0) {
        endpoint_setup_rows_[ep].push_back(row);
        setup_arc_endpoints_[row].push_back(ep);
      }
    }
    for (int row = 0; row < static_cast<int>(recovery_check_rows_.size()); ++row) {
      const int check_row = recovery_check_rows_[row];
      const int ep = pin_to_flat_endpoint_[check_arcs_[check_row][1]];
      if (ep >= 0) {
        endpoint_recovery_rows_[ep].push_back(row);
        check_arc_endpoints_[check_row].push_back(ep);
      }
    }
    for (int e = 0; e < num_endpoints_; ++e) {
      const int p = endpoint_pins_[e];
      state_endpoint_indices_[p].push_back(e);
      group_endpoint_indices_[p].push_back(e);
    }
    state_source_type_.assign(num_states_, 1);
    state_role_.assign(num_states_, 0);
  }

  if (!config.net_driver_pin.empty()) {
    net_driver_pin_ = config.net_driver_pin;
    require(static_cast<int>(net_driver_pin_.size()) == num_nets_,
            "net_driver_pin length mismatch");
  } else {
    net_driver_pin_.assign(num_nets_, -1);
  }
  for (int s = 0; s < num_states_; ++s) {
    for (const auto& edge : state_in_edges_[s]) {
      if (edge.kind == IncomingEdge::Kind::kNet && edge.src_state >= 0) {
        const int drv_pin = state_pin_[edge.src_state];
        const int net = pin_net_[drv_pin];
        if (net >= 0 && net < num_nets_ && net_driver_pin_[net] < 0) {
          net_driver_pin_[net] = drv_pin;
        }
      }
    }
  }
  for (int net = 0; net < num_nets_; ++net) {
    if (net_driver_pin_[net] >= 0) continue;
    const int t = rc_forest_.tree_by_net[net];
    if (t >= 0 && t < static_cast<int>(rc_forest_.net_topo.size())
        && !rc_forest_.net_topo[t].empty()) {
      const int root_v = rc_forest_.net_topo[t][0];
      for (int pin : net_pins_[net]) {
        if (rc_forest_.pin_to_vertex[pin] == root_v) {
          net_driver_pin_[net] = pin;
          if (pin_values_[0][pin] == 0.0) break;
        }
      }
    }
  }

  auto dedup = [](std::vector<std::vector<int>>& lists) {
    for (auto& v : lists) {
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
    }
  };
  dedup(state_out_states_);
  dedup(group_out_states_);
  dedup(cell_arc_dst_states_);
  dedup(setup_arc_endpoints_);
  dedup(check_arc_endpoints_);
  dedup(pin_net_sink_states_);
  dedup(state_endpoint_indices_);
  dedup(group_endpoint_indices_);

  constexpr int kLevelScale = 65536;
  const int max_unit_level = max_level_;
  for (int& lvl : state_level_) lvl *= kLevelScale;
  max_level_ *= kLevelScale;
  levels_are_unit_grid_ = true;
  const int num_buckets = std::max(1, max_unit_level + 1);
  level_buckets_.resize(static_cast<std::size_t>(num_buckets));
  bucket_nonempty_words_.assign(static_cast<std::size_t>((num_buckets + 63) / 64), 0ULL);

  group_causal_.assign(num_slew_groups_, 1);
  for (int g = 0; g < num_slew_groups_; ++g) {
    int max_in = -1;
    for (int u : group_states_[g]) max_in = std::max(max_in, state_level_[u]);
    for (int v : group_out_states_[g]) {
      if (max_in >= state_level_[v]) {
        group_causal_[g] = 0;
        break;
      }
    }
  }

  dirty_state_mask_.assign(num_states_, 0);
  dirty_dcalc_state_mask_.assign(num_states_, 0);
  dirty_group_mask_.assign(num_slew_groups_, 0);
  touched_endpoint_mask_.assign(num_endpoints_, 0);
  rebuildEdgeIndexAndReverseGraph();
  propagateFull();
}

const std::vector<int>& IncrementalSizingEngine::getArcTransitionMap(
    int source_cell, int target_cell) const
{
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(source_cell)) << 32)
      | static_cast<uint64_t>(static_cast<uint32_t>(target_cell));
  auto it = arc_transition_cache_.find(key);
  if (it != arc_transition_cache_.end()) return it->second;

  require(source_cell >= 0 && source_cell < num_cells_
              && target_cell >= 0 && target_cell < num_cells_,
          "mapLibertyArc cell out of range");
  const int64_t src_begin = cell_arc_start_[source_cell];
  const int64_t src_end = cell_arc_start_[source_cell + 1];
  const int64_t dst_begin = cell_arc_start_[target_cell];
  const int64_t dst_end = cell_arc_start_[target_cell + 1];
  std::vector<int> mapping(static_cast<std::size_t>(src_end - src_begin), -1);
  for (int64_t a = src_begin; a < src_end; ++a) {
    const auto& sig = lib_arc_sigs_[a];
    int rank = 0;
    for (int64_t prev = src_begin; prev < a; ++prev) {
      if (lib_arc_sigs_[prev] == sig) ++rank;
    }
    int match_count = 0;
    int last_match = -1;
    for (int64_t da = dst_begin; da < dst_end; ++da) {
      if (lib_arc_sigs_[da] == sig) {
        last_match = static_cast<int>(da);
        if (match_count == rank) break;
        ++match_count;
      }
    }
    mapping[static_cast<std::size_t>(a - src_begin)] = last_match;
  }
  return arc_transition_cache_.emplace(key, std::move(mapping)).first->second;
}

int IncrementalSizingEngine::mapLibertyArc(
    int source_cell, int target_cell, int old_arc_id) const
{
  if (source_cell == target_cell) return old_arc_id;
  require(source_cell >= 0 && source_cell < num_cells_
              && target_cell >= 0 && target_cell < num_cells_,
          "mapLibertyArc cell out of range");
  const int64_t src_begin = cell_arc_start_[source_cell];
  const int64_t src_end = cell_arc_start_[source_cell + 1];
  require(old_arc_id >= src_begin && old_arc_id < src_end,
          "runtime arc does not belong to source cell");
  const auto& mapping = getArcTransitionMap(source_cell, target_cell);
  const int dst = mapping[static_cast<std::size_t>(old_arc_id - src_begin)];
  require(dst >= 0, "target Liberty cell is missing timing arc signature");
  return dst;
}

void IncrementalSizingEngine::recomputeNetRc(
    int net_id, bool record_undo, std::vector<int>* changed_rc_pins)
{
  if (net_id < 0 || net_id >= num_nets_) return;
  const auto& pins = net_pins_[net_id];
  if (pins.empty()) return;
  ++prop_stats_.rc_recomputes;
  const int tree_idx = rc_forest_.tree_by_net[net_id];

  auto write_pin_rc = [&](int pin, double lr, double lf, double dr, double df,
                          double ir, double jf) {
    const std::array<double, 6> prev{
        pin_load_r_[pin], pin_load_f_[pin], pin_delay_r_[pin],
        pin_delay_f_[pin], pin_impulse_r_[pin], pin_impulse_f_[pin]};
    const std::array<double, 6> next{lr, lf, dr, df, ir, jf};
    bool any_changed = false;
    for (int k = 0; k < 6; ++k) {
      if (bitsChanged(prev[k], next[k])) {
        any_changed = true;
        break;
      }
    }
    if (!any_changed) {
      ++prop_stats_.rc_early_stopped_pins;
      return;
    }
    if (record_undo) undo_pin_rc_.emplace_back(pin, prev);
    pin_load_r_[pin] = lr;
    pin_load_f_[pin] = lf;
    pin_delay_r_[pin] = dr;
    pin_delay_f_[pin] = df;
    pin_impulse_r_[pin] = ir;
    pin_impulse_f_[pin] = jf;
    if (changed_rc_pins != nullptr) changed_rc_pins->push_back(pin);
  };

  if (tree_idx < 0 || tree_idx >= static_cast<int>(rc_forest_.net_topo.size())
      || rc_forest_.net_topo[tree_idx].empty()) {
    for (int pin : pins) {
      write_pin_rc(pin, pin_values_[1][pin], pin_values_[2][pin], 0.0, 0.0, 0.0, 0.0);
    }
    return;
  }

  const auto& topo = rc_forest_.net_topo[tree_idx];
  const int n_topo = static_cast<int>(topo.size());
  if (static_cast<int>(rc_forest_.scratch_cap_r.size()) < rc_forest_.vertex_count) {
    rc_forest_.scratch_cap_r.resize(rc_forest_.vertex_count, 0.0);
    rc_forest_.scratch_cap_f.resize(rc_forest_.vertex_count, 0.0);
    rc_forest_.scratch_load_r.resize(rc_forest_.vertex_count, 0.0);
    rc_forest_.scratch_load_f.resize(rc_forest_.vertex_count, 0.0);
    rc_forest_.scratch_delay_r.resize(rc_forest_.vertex_count, 0.0);
    rc_forest_.scratch_delay_f.resize(rc_forest_.vertex_count, 0.0);
    rc_forest_.scratch_ldelay_r.resize(rc_forest_.vertex_count, 0.0);
    rc_forest_.scratch_ldelay_f.resize(rc_forest_.vertex_count, 0.0);
    rc_forest_.scratch_beta_r.resize(rc_forest_.vertex_count, 0.0);
    rc_forest_.scratch_beta_f.resize(rc_forest_.vertex_count, 0.0);
  }
  double* __restrict__ cap_r = rc_forest_.scratch_cap_r.data();
  double* __restrict__ cap_f = rc_forest_.scratch_cap_f.data();
  double* __restrict__ load_r = rc_forest_.scratch_load_r.data();
  double* __restrict__ load_f = rc_forest_.scratch_load_f.data();
  double* __restrict__ delay_r = rc_forest_.scratch_delay_r.data();
  double* __restrict__ delay_f = rc_forest_.scratch_delay_f.data();
  double* __restrict__ ldelay_r = rc_forest_.scratch_ldelay_r.data();
  double* __restrict__ ldelay_f = rc_forest_.scratch_ldelay_f.data();
  double* __restrict__ beta_r = rc_forest_.scratch_beta_r.data();
  double* __restrict__ beta_f = rc_forest_.scratch_beta_f.data();
  const double* __restrict__ wire_cap = rc_forest_.wire_cap.data();
  const double* __restrict__ in_res = rc_forest_.incoming_resistance.data();
  const int* __restrict__ parent = rc_forest_.parent.data();
  const int* __restrict__ pin_to_v = rc_forest_.pin_to_vertex.data();
  const double* __restrict__ pin_cap_r = pin_values_[1].data();
  const double* __restrict__ pin_cap_f = pin_values_[2].data();
  const int* __restrict__ topo_ptr = topo.data();
  const int root = topo_ptr[0];

  for (int k = 0; k < n_topo; ++k) {
    const int v = topo_ptr[k];
    const double wc = wire_cap[v];
    cap_r[v] = wc;
    cap_f[v] = wc;
  }
  for (int pin : pins) {
    const int v = pin_to_v[pin];
    if (v >= 0) {
      cap_r[v] += pin_cap_r[pin];
      cap_f[v] += pin_cap_f[pin];
    }
  }
  for (int k = n_topo - 1; k >= 0; --k) {
    const int v = topo_ptr[k];
    double sr = cap_r[v];
    double sf = cap_f[v];
    for (int ch : rc_forest_.adj_children[v]) {
      sr += load_r[ch];
      sf += load_f[ch];
    }
    load_r[v] = sr;
    load_f[v] = sf;
  }
  delay_r[root] = 0.0;
  delay_f[root] = 0.0;
  for (int k = 1; k < n_topo; ++k) {
    const int v = topo_ptr[k];
    const int p = parent[v];
    const double r = in_res[v];
    const bool has_p = (p >= 0 && p != v);
    delay_r[v] = (has_p ? delay_r[p] : 0.0) + r * load_r[v];
    delay_f[v] = (has_p ? delay_f[p] : 0.0) + r * load_f[v];
  }
  for (int k = n_topo - 1; k >= 0; --k) {
    const int v = topo_ptr[k];
    double sr = cap_r[v] * delay_r[v];
    double sf = cap_f[v] * delay_f[v];
    for (int ch : rc_forest_.adj_children[v]) {
      sr += ldelay_r[ch];
      sf += ldelay_f[ch];
    }
    ldelay_r[v] = sr;
    ldelay_f[v] = sf;
  }
  beta_r[root] = 0.0;
  beta_f[root] = 0.0;
  for (int k = 1; k < n_topo; ++k) {
    const int v = topo_ptr[k];
    const int p = parent[v];
    const double r = in_res[v];
    const bool has_p = (p >= 0 && p != v);
    beta_r[v] = (has_p ? beta_r[p] : 0.0) + r * ldelay_r[v];
    beta_f[v] = (has_p ? beta_f[p] : 0.0) + r * ldelay_f[v];
  }

  for (int pin : pins) {
    const int v = pin_to_v[pin];
    if (v >= 0) {
      const double dr = delay_r[v];
      const double df = delay_f[v];
      write_pin_rc(pin, load_r[v], load_f[v], dr, df,
                   std::max(0.0, 2.0 * beta_r[v] - dr * dr),
                   std::max(0.0, 2.0 * beta_f[v] - df * df));
    } else {
      write_pin_rc(pin, pin_cap_r[pin], pin_cap_f[pin], 0.0, 0.0, 0.0, 0.0);
    }
  }
}

std::pair<double, double> IncrementalSizingEngine::sourceSlewForEdge(
    int src_state, int dst_level) const
{
  const int g = state_slew_group_[src_state];
  if (group_causal_[g]) return {group_rs_[g], group_fs_[g]};
  double rs = 0.0, fs = 0.0;
  for (int u : group_states_[g]) {
    if (state_level_[u] < dst_level) {
      timing::hardMaximum(rs, state_local_rs_[u]);
      timing::hardMaximum(fs, state_local_fs_[u]);
    }
  }
  return {rs, fs};
}

detail::CachedEdgeDelay IncrementalSizingEngine::computeSingleEdgeDelayAndSlew(
    int dst_state, const IncomingEdge& edge,
    double out_load_r, double out_load_f,
    double out_delay_r, double out_delay_f,
    double out_imp_r, double out_imp_f,
    double in_rs, double in_fs,
    const ArcRow* arc_override) const
{
  detail::CachedEdgeDelay out;
  const auto rd = luts_[0].view(), fd = luts_[1].view();
  const auto rt = luts_[2].view(), ft = luts_[3].view();

  if (edge.kind == IncomingEdge::Kind::kClk2q) {
    const ArcRow& arc = arc_override ? *arc_override : cell_arcs_[edge.arc_row];
    double v[4] = {kUnreachableAat, kUnreachableAat, 0.0, 0.0};
    clk2qSingleRow(arc, out_load_r, out_load_f,
                   clock_rtran_, clock_ftran_, rd, fd, rt, ft,
                   pairwise_smooth_, pairwise_alpha_, v);
    out.d[0] = v[0];
    out.d[3] = v[1];
    out.rs = v[2];
    out.fs = v[3];
    out.active_mask = 9;
    return out;
  }

  if (edge.kind == IncomingEdge::Kind::kCell
      || edge.kind == IncomingEdge::Kind::kSlewOnlyCell) {
    const ArcRow& arc = arc_override ? *arc_override : cell_arcs_[edge.arc_row];
    const double zero_arr[1] = {0.0};
    const double in_rs_arr[1] = {in_rs};
    const double in_fs_arr[1] = {in_fs};
    double all[8];
    cellValueRowAtLoad<double>(
        0, 0, arc[3], arc[4], 1, zero_arr, zero_arr, in_rs_arr, in_fs_arr,
        out_load_r, out_load_f, rd, fd, rt, ft,
        all, pairwise_smooth_, pairwise_alpha_, edge.mask, arc[5]);
    out.rs = all[2];
    out.fs = all[3];
    if (edge.kind == IncomingEdge::Kind::kSlewOnlyCell) {
      out.active_mask = 0;
      return out;
    }
    const int trig_mask = (arc[5] == 1) ? 3 : ((arc[5] == -1) ? 12 : 15);
    const int eff_mask = edge.mask & trig_mask;
    const bool ok_r = state_valid_[dst_state][0] && ((eff_mask & 5) != 0);
    const bool ok_f = state_valid_[dst_state][1] && ((eff_mask & 10) != 0);
    const int64_t sense = arc[4];
    if (sense == 1) {
      if (ok_r && (eff_mask & 1)) {
        out.d[0] = all[4];
        out.active_mask |= 1;
      }
      if (ok_f && (eff_mask & 8)) {
        out.d[3] = all[7];
        out.active_mask |= 8;
      }
    } else if (sense == -1) {
      if (ok_f && (eff_mask & 2)) {
        out.d[1] = all[6];
        out.active_mask |= 2;
      }
      if (ok_r && (eff_mask & 4)) {
        out.d[2] = all[5];
        out.active_mask |= 4;
      }
    } else {
      if (ok_r && (eff_mask & 1)) {
        out.d[0] = all[4];
        out.active_mask |= 1;
      }
      if (ok_f && (eff_mask & 2)) {
        out.d[1] = all[6];
        out.active_mask |= 2;
      }
      if (ok_r && (eff_mask & 4)) {
        out.d[2] = all[5];
        out.active_mask |= 4;
      }
      if (ok_f && (eff_mask & 8)) {
        out.d[3] = all[7];
        out.active_mask |= 8;
      }
    }
    return out;
  }

  // IncomingEdge::Kind::kNet
  const double r_sq = in_rs * in_rs + out_imp_r;
  const double f_sq = in_fs * in_fs + out_imp_f;
  const double raw_rs = std::sqrt(std::isnan(r_sq) ? r_sq : std::max(r_sq, slew_epsilon_));
  const double raw_fs = std::sqrt(std::isnan(f_sq) ? f_sq : std::max(f_sq, slew_epsilon_));
  out.rs = raw_rs * edge.net_adj[2];
  out.fs = raw_fs * edge.net_adj[3];
  const bool ok_r = state_valid_[dst_state][0] && ((edge.mask & 1) != 0);
  const bool ok_f = state_valid_[dst_state][1] && ((edge.mask & 8) != 0);
  if (ok_r) {
    out.d[0] = out_delay_r + raw_rs * edge.net_adj[0];
    out.active_mask |= 1;
  }
  if (ok_f) {
    out.d[3] = out_delay_f + raw_fs * edge.net_adj[1];
    out.active_mask |= 8;
  }
  return out;
}

bool IncrementalSizingEngine::recomputeState(
    int state_id, bool record_undo, bool do_dcalc, bool* local_slew_changed, bool use_early_stop)
{
  ++prop_stats_.state_recomputes;
  const int dst_level = state_level_[state_id];
  const int out_pin = state_pin_[state_id];
  const double init_ra = state_seed_[state_id][0] ? state_reference_[state_id][0] : kUnreachableAat;
  const double init_fa = state_seed_[state_id][1] ? state_reference_[state_id][1] : kUnreachableAat;
  double new_ra = init_ra;
  double new_fa = init_fa;
  const auto& in_edges = state_in_edges_[state_id];
  const bool fast_single_edge_smooth = smooth_aggregation_ && in_edges.size() == 1;
  if (smooth_aggregation_ && !fast_single_edge_smooth) {
    smooth_ra_scratch_.clear();
    smooth_fa_scratch_.clear();
    smooth_ra_scratch_.reserve(in_edges.size());
    smooth_fa_scratch_.reserve(in_edges.size());
  }

  bool slew_changed = false;
  if (!do_dcalc) {
    // Fast arrival-only path: ZERO NLDM LUT queries, ZERO sqrt, read cached edge_delays_!
    ++prop_stats_.arr_only_state_recomputes;
    for (const auto& edge : in_edges) {
      if (edge.kind == IncomingEdge::Kind::kSlewOnlyCell) continue;
      const auto& cd = edge_delays_[static_cast<std::size_t>(edge.flat_edge_id)];
      double era = kUnreachableAat, efa = kUnreachableAat;
      const double sra = (edge.src_state >= 0) ? state_ra_[edge.src_state] : kUnreachableAat;
      const double sfa = (edge.src_state >= 0) ? state_fa_[edge.src_state] : kUnreachableAat;
      applyEdgeDelayToArrival(
          edge.kind == IncomingEdge::Kind::kClk2q, cd, sra, sfa, era, efa,
          pairwise_smooth_, pairwise_alpha_);
      if (fast_single_edge_smooth) {
        new_ra = smoothMergeValues(init_ra, &era, 1, aggregation_tau_ps_);
        new_fa = smoothMergeValues(init_fa, &efa, 1, aggregation_tau_ps_);
      } else if (smooth_aggregation_) {
        smooth_ra_scratch_.push_back(era);
        smooth_fa_scratch_.push_back(efa);
      } else {
        timing::hardMaximum(new_ra, era);
        timing::hardMaximum(new_fa, efa);
      }
    }
  } else {
    ++prop_stats_.dcalc_state_recomputes;
    double new_rs = state_seed_[state_id][0] ? state_reference_[state_id][2] : 0.0;
    double new_fs = state_seed_[state_id][1] ? state_reference_[state_id][3] : 0.0;
    const double out_lr = pin_load_r_[out_pin], out_lf = pin_load_f_[out_pin];
    const double out_dr = pin_delay_r_[out_pin], out_df = pin_delay_f_[out_pin];
    const double out_ir = pin_impulse_r_[out_pin], out_if = pin_impulse_f_[out_pin];

    for (const auto& edge : in_edges) {
      double in_rs = 0.0, in_fs = 0.0;
      if (edge.src_state >= 0) {
        std::tie(in_rs, in_fs) = sourceSlewForEdge(edge.src_state, dst_level);
      }
      const detail::CachedEdgeDelay next = computeSingleEdgeDelayAndSlew(
          state_id, edge, out_lr, out_lf, out_dr, out_df, out_ir, out_if, in_rs, in_fs);
      const int eid = edge.flat_edge_id;
      const detail::CachedEdgeDelay& prev = edge_delays_[static_cast<std::size_t>(eid)];
      if (edgeDelayBitsChanged(prev, next)) {
        if (record_undo) undo_edge_delays_.emplace_back(eid, prev);
        edge_delays_[static_cast<std::size_t>(eid)] = next;
      }
      if (edge.kind != IncomingEdge::Kind::kSlewOnlyCell) {
        double era = kUnreachableAat, efa = kUnreachableAat;
        const double sra = (edge.src_state >= 0) ? state_ra_[edge.src_state] : kUnreachableAat;
        const double sfa = (edge.src_state >= 0) ? state_fa_[edge.src_state] : kUnreachableAat;
        applyEdgeDelayToArrival(
            edge.kind == IncomingEdge::Kind::kClk2q, next, sra, sfa, era, efa,
            pairwise_smooth_, pairwise_alpha_);
        if (fast_single_edge_smooth) {
          new_ra = smoothMergeValues(init_ra, &era, 1, aggregation_tau_ps_);
          new_fa = smoothMergeValues(init_fa, &efa, 1, aggregation_tau_ps_);
        } else if (smooth_aggregation_) {
          smooth_ra_scratch_.push_back(era);
          smooth_fa_scratch_.push_back(efa);
        } else {
          timing::hardMaximum(new_ra, era);
          timing::hardMaximum(new_fa, efa);
        }
      }
      timing::hardMaximum(new_rs, next.rs);
      timing::hardMaximum(new_fs, next.fs);
    }

    // OpenSTA write-back semantics: always write exact local slew (never leave stale DRV slew),
    // and let recomputeSlewGroup apply the single loadSlewChanged tolerance check.
    if (bitsChanged(state_local_rs_[state_id], new_rs)
        || bitsChanged(state_local_fs_[state_id], new_fs)) {
      if (record_undo) {
        undo_state_slew_.push_back(
            {state_id, {state_local_rs_[state_id], state_local_fs_[state_id]}});
      }
      state_local_rs_[state_id] = new_rs;
      state_local_fs_[state_id] = new_fs;
      slew_changed = true;
    }
  }

  if (smooth_aggregation_ && !fast_single_edge_smooth && !smooth_ra_scratch_.empty()) {
    new_ra = smoothMergeValues(
        init_ra, smooth_ra_scratch_.data(), smooth_ra_scratch_.size(), aggregation_tau_ps_);
    new_fa = smoothMergeValues(
        init_fa, smooth_fa_scratch_.data(), smooth_fa_scratch_.size(), aggregation_tau_ps_);
  }

  const double arr_abs = use_early_stop
      ? (smooth_aggregation_ ? std::max(1.0e-4, early_stop_.absolute_arrival_eps_ps)
                             : early_stop_.absolute_arrival_eps_ps)
      : 0.0;
  const double arr_rel = use_early_stop ? early_stop_.relative_arrival_tolerance : 0.0;

  const bool arr_bits =
      bitsChanged(state_ra_[state_id], new_ra) || bitsChanged(state_fa_[state_id], new_fa);
  const bool arr_sig = arr_bits
      && (valueChanged(state_ra_[state_id], new_ra, arr_abs, arr_rel)
          || valueChanged(state_fa_[state_id], new_fa, arr_abs, arr_rel));
  if (arr_bits) {
    if (record_undo) {
      undo_state_arr_.push_back({state_id, {state_ra_[state_id], state_fa_[state_id]}});
    }
    state_ra_[state_id] = new_ra;
    state_fa_[state_id] = new_fa;
  }
  if (!arr_sig && !slew_changed) {
    ++prop_stats_.state_early_stopped;
  }
  if (local_slew_changed != nullptr) *local_slew_changed = slew_changed;
  return arr_sig;
}

bool IncrementalSizingEngine::recomputeSlewGroup(
    int group_id, bool record_undo, std::vector<int>* changed_slew_pins, bool use_early_stop)
{
  ++prop_stats_.slew_group_recomputes;
  const auto& gstates = group_states_[group_id];
  double new_rs = 0.0, new_fs = 0.0;
  if (gstates.size() == 1) {
    const int u = gstates[0];
    new_rs = state_local_rs_[u];
    new_fs = state_local_fs_[u];
  } else {
    for (int u : gstates) {
      timing::hardMaximum(new_rs, state_local_rs_[u]);
      timing::hardMaximum(new_fs, state_local_fs_[u]);
    }
  }
  const double old_grs = group_rs_[group_id];
  const double old_gfs = group_fs_[group_id];
  const bool grp_bits = bitsChanged(old_grs, new_rs) || bitsChanged(old_gfs, new_fs);
  if (!grp_bits) {
    ++prop_stats_.slew_group_early_stopped;
    return false;
  }
  const double slew_abs = use_early_stop ? early_stop_.absolute_slew_eps_ps : 0.0;
  const double slew_rel = use_early_stop ? early_stop_.relative_slew_tolerance : 0.0;
  const bool grp_sig =
      valueChanged(old_grs, new_rs, slew_abs, slew_rel)
      || valueChanged(old_gfs, new_fs, slew_abs, slew_rel);

  // OpenSTA semantics: always write exact group slew & physical pin slew (DRV exact!),
  // and return grp_sig to gate downstream fanout delay-calc enqueueing.
  if (record_undo) {
    undo_group_slew_.push_back({group_id, {old_grs, old_gfs}});
  }
  group_rs_[group_id] = new_rs;
  group_fs_[group_id] = new_fs;

  if (gstates.size() == 1) {
    const int pin = state_pin_[gstates[0]];
    const auto& pstates = pin_states_[pin];
    double prs = new_rs, pfs = new_fs;
    if (pstates.size() > 1) {
      prs = 0.0;
      pfs = 0.0;
      for (int s : pstates) {
        timing::hardMaximum(prs, group_rs_[state_slew_group_[s]]);
        timing::hardMaximum(pfs, group_fs_[state_slew_group_[s]]);
      }
    }
    if (bitsChanged(pin_rs_[pin], prs) || bitsChanged(pin_fs_[pin], pfs)) {
      if (record_undo) {
        undo_pin_slew_.push_back({pin, {pin_rs_[pin], pin_fs_[pin]}});
      }
      pin_rs_[pin] = prs;
      pin_fs_[pin] = pfs;
      if (changed_slew_pins != nullptr) changed_slew_pins->push_back(pin);
    }
  } else {
    int last_pin = -1;
    for (int u : gstates) {
      const int pin = state_pin_[u];
      if (pin == last_pin) continue;
      last_pin = pin;
      double prs = 0.0, pfs = 0.0;
      for (int s : pin_states_[pin]) {
        timing::hardMaximum(prs, group_rs_[state_slew_group_[s]]);
        timing::hardMaximum(pfs, group_fs_[state_slew_group_[s]]);
      }
      if (bitsChanged(pin_rs_[pin], prs) || bitsChanged(pin_fs_[pin], pfs)) {
        if (record_undo) {
          undo_pin_slew_.push_back({pin, {pin_rs_[pin], pin_fs_[pin]}});
        }
        pin_rs_[pin] = prs;
        pin_fs_[pin] = pfs;
        if (changed_slew_pins != nullptr) changed_slew_pins->push_back(pin);
      }
    }
  }
  if (!grp_sig) {
    ++prop_stats_.slew_group_early_stopped;
  }
  return grp_sig;
}

std::pair<double, double> IncrementalSizingEngine::computeFlatEndpointRequired(
    int endpoint_idx) const
{
  const int pin = endpoint_pins_[endpoint_idx];
  double rr = flat_endpoint_rRAT_[pin];
  double fr = flat_endpoint_fRAT_[pin];
  const double seed_rr = rr, seed_fr = fr;
  const auto rd = luts_[0].view(), fd = luts_[1].view();
  for (int srow : endpoint_setup_rows_[endpoint_idx]) {
    const auto cand = timing::setupRatRow<double>(
        setup_arcs_[srow].data(), seed_rr, seed_fr,
        clock_rtran_.data(), clock_ftran_.data(),
        pin_rs_.data(), pin_fs_.data(), rd, fd, pairwise_smooth_, pairwise_alpha_);
    if (setup_valid_[srow][0]) rr = timing::hardMinimum(rr, cand.first);
    if (setup_valid_[srow][1]) fr = timing::hardMinimum(fr, cand.second);
  }
  const auto& rec_rows = endpoint_recovery_rows_[endpoint_idx];
  if (!rec_rows.empty()) {
    const auto rc_lut = luts_[4].view(), fc_lut = luts_[5].view();
    bool touched_r = false, touched_f = false;
    const double base_rr = rr, base_fr = fr;
    for (int rrow : rec_rows) {
      const int64_t lrow = check_arcs_[recovery_check_rows_[rrow]][3];
      const double ref_r = recovery_uses_live_slew_ ? pin_rs_[pin] : recovery_ref_rtran_[rrow];
      const double ref_f = recovery_uses_live_slew_ ? pin_fs_[pin] : recovery_ref_ftran_[rrow];
      const double cap_r = recovery_rat_is_capture_deadline_
                               ? 0.0
                               : timingLutQuery(rc_lut, lrow, recovery_clock_rtran_[rrow], ref_r).value;
      const double cap_f = recovery_rat_is_capture_deadline_
                               ? 0.0
                               : timingLutQuery(fc_lut, lrow, recovery_clock_ftran_[rrow], ref_f).value;
      const double anc_r = recovery_rat_is_capture_deadline_ ? recovery_deadline_r_[pin] : base_rr;
      const double anc_f = recovery_rat_is_capture_deadline_ ? recovery_deadline_f_[pin] : base_fr;
      const double live_r =
          timingLutQuery(rc_lut, lrow, recovery_clock_rtran_[rrow], pin_rs_[pin]).value;
      const double live_f =
          timingLutQuery(fc_lut, lrow, recovery_clock_ftran_[rrow], pin_fs_[pin]).value;
      if (recovery_valid_[rrow][0]) {
        const double cand = anc_r + cap_r - live_r;
        if (!touched_r && !(recovery_rat_is_capture_deadline_ && recovery_keep_setup_[pin][0])) {
          rr = cand;
          touched_r = true;
        } else {
          rr = timing::hardMinimum(rr, cand);
        }
      }
      if (recovery_valid_[rrow][1]) {
        const double cand = anc_f + cap_f - live_f;
        if (!touched_f && !(recovery_rat_is_capture_deadline_ && recovery_keep_setup_[pin][1])) {
          fr = cand;
          touched_f = true;
        } else {
          fr = timing::hardMinimum(fr, cand);
        }
      }
    }
  }
  return {flat_endpoint_valid_[pin][0] ? rr : kUnconstrainedRat,
          flat_endpoint_valid_[pin][1] ? fr : kUnconstrainedRat};
}

std::pair<double, double> IncrementalSizingEngine::computeEndpointRequiredSeedForState(
    int state_id) const
{
  if (sparse_mode_) {
    if (state_id < 0 || state_id >= static_cast<int>(state_sparse_checks_.size())) {
      return {kUnconstrainedRat, kUnconstrainedRat};
    }
    const auto& rows = state_sparse_checks_[state_id];
    if (rows.empty()) return {kUnconstrainedRat, kUnconstrainedRat};
    const auto r_check = luts_[4].view();
    const auto f_check = luts_[5].view();
    double rr = kUnconstrainedRat;
    double fr = kUnconstrainedRat;
    for (int id : rows) {
      const auto& c = sparse_checks_[id];
      double lut_val = 0.0;
      if (c.check_arc_row >= 0) {
        const int64_t lut_row = check_arcs_[c.check_arc_row][3];
        const int g = state_slew_group_[c.state];
        const double data_slew = c.transition == 0 ? group_rs_[g] : group_fs_[g];
        lut_val = timingLutQueryValue(
            c.transition == 0 ? r_check : f_check,
            lut_row, c.clock_slew, data_slew);
      }
      const double req = c.rule_offset + c.rule_sign * lut_val;
      if (c.transition == 0) {
        rr = timing::hardMinimum(rr, req);
      } else {
        fr = timing::hardMinimum(fr, req);
      }
    }
    return {rr, fr};
  }
  if (state_id < 0 || state_id >= static_cast<int>(pin_to_flat_endpoint_.size())) {
    return {kUnconstrainedRat, kUnconstrainedRat};
  }
  const int ep = pin_to_flat_endpoint_[state_id];
  if (ep < 0) return {kUnconstrainedRat, kUnconstrainedRat};
  return computeFlatEndpointRequired(ep);
}

double IncrementalSizingEngine::computeEndpointSlack(int endpoint_idx) const
{
  if (sparse_mode_) {
    const auto& rows = endpoint_sparse_checks_[endpoint_idx];
    const auto r_check = luts_[4].view();
    const auto f_check = luts_[5].view();
    if (!smooth_aggregation_) {
      double max_viol = -2e8;
      for (int id : rows) {
        const auto& c = sparse_checks_[id];
        double lut_val = 0.0;
        if (c.check_arc_row >= 0) {
          const int64_t lut_row = check_arcs_[c.check_arc_row][3];
          const int g = state_slew_group_[c.state];
          const double data_slew = c.transition == 0 ? group_rs_[g] : group_fs_[g];
          lut_val = timingLutQueryValue(
              c.transition == 0 ? r_check : f_check,
              lut_row, c.clock_slew, data_slew);
        }
        const double req = c.rule_offset + c.rule_sign * lut_val;
        const double arr = c.transition == 0 ? state_ra_[c.state] : state_fa_[c.state];
        const double slack = req - arr;
        timing::hardMaximum(max_viol, -slack);
      }
      return -max_viol;
    }
    double max_viol = -std::numeric_limits<double>::infinity();
    smooth_ep_scratch_.resize(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& c = sparse_checks_[rows[i]];
      double lut_val = 0.0;
      if (c.check_arc_row >= 0) {
        const int64_t lut_row = check_arcs_[c.check_arc_row][3];
        const int g = state_slew_group_[c.state];
        const double data_slew = c.transition == 0 ? group_rs_[g] : group_fs_[g];
        lut_val = timingLutQueryValue(
            c.transition == 0 ? r_check : f_check,
            lut_row, c.clock_slew, data_slew);
      }
      const double req = c.rule_offset + c.rule_sign * lut_val;
      const double arr = c.transition == 0 ? state_ra_[c.state] : state_fa_[c.state];
      const double ns = -(req - arr);
      smooth_ep_scratch_[i] = ns;
      max_viol = std::isnan(max_viol) ? max_viol : (std::isnan(ns) ? ns : std::max(max_viol, ns));
    }
    if (!std::isfinite(max_viol)) return -max_viol;
    if (rows.size() == 1 && aggregation_tau_ps_ > 0.0) {
      return -(max_viol + 0.0);
    }
    double total = 0.0;
    if (aggregation_tau_ps_ > 0.0) {
      const double underflow_cutoff = -40.0 * aggregation_tau_ps_;
      const double inv_tau = 1.0 / aggregation_tau_ps_;
      for (double ns : smooth_ep_scratch_) {
        const double d = ns - max_viol;
        if (d == 0.0) {
          total += 1.0;
        } else if (d > underflow_cutoff) {
          total += std::exp(d * inv_tau);
        }
      }
      if (total == 1.0) return -max_viol;
    } else {
      for (double ns : smooth_ep_scratch_) {
        total += std::exp((ns - max_viol) / aggregation_tau_ps_);
      }
    }
    return -(max_viol + aggregation_tau_ps_ * std::log(std::max(total, 1.0e-30)));
  }

  // Schema 2 flat endpoint reduction.
  const int pin = endpoint_pins_[endpoint_idx];
  const auto [rr, fr] = computeFlatEndpointRequired(endpoint_idx);
  const double inf = std::numeric_limits<double>::infinity();
  return timing::hardMinimum(
      flat_endpoint_valid_[pin][0] ? rr - state_ra_[pin] : inf,
      flat_endpoint_valid_[pin][1] ? fr - state_fa_[pin] : inf);
}

void IncrementalSizingEngine::ensureTopoStateOrder()
{
  if (!topo_state_order_dirty_ && static_cast<int>(topo_state_order_.size()) == num_states_) {
    return;
  }
  topo_state_order_.resize(num_states_);
  for (int s = 0; s < num_states_; ++s) topo_state_order_[s] = s;
  std::stable_sort(topo_state_order_.begin(), topo_state_order_.end(), [&](int a, int b) {
    return state_level_[a] < state_level_[b];
  });
  topo_state_order_dirty_ = false;
}

void IncrementalSizingEngine::propagateFull()
{
  if (edge_index_dirty_ || static_cast<int>(edge_delays_.size()) != total_edges_) {
    rebuildEdgeIndexAndReverseGraph();
  }
  state_ra_.assign(num_states_, -2e8);
  state_fa_.assign(num_states_, -2e8);
  state_local_rs_.assign(num_states_, 0.0);
  state_local_fs_.assign(num_states_, 0.0);
  group_rs_.assign(num_slew_groups_, 0.0);
  group_fs_.assign(num_slew_groups_, 0.0);
  pin_rs_.assign(num_pins_, 0.0);
  pin_fs_.assign(num_pins_, 0.0);

  ensureTopoStateOrder();
  std::vector<int> dirty_groups;
  std::size_t idx = 0;
  while (idx < topo_state_order_.size()) {
    const int lvl = state_level_[topo_state_order_[idx]];
    dirty_groups.clear();
    while (idx < topo_state_order_.size() && state_level_[topo_state_order_[idx]] == lvl) {
      const int s = topo_state_order_[idx++];
      bool slew_ch = false;
      recomputeState(s, false, /*do_dcalc=*/true, &slew_ch, /*use_early_stop=*/false);
      const int g = state_slew_group_[s];
      if (!dirty_group_mask_[g]) {
        dirty_group_mask_[g] = 1;
        dirty_groups.push_back(g);
      }
    }
    for (int g : dirty_groups) {
      dirty_group_mask_[g] = 0;
      recomputeSlewGroup(g, false, nullptr, /*use_early_stop=*/false);
    }
  }

  endpoint_slacks_.resize(num_endpoints_);
  for (int e = 0; e < num_endpoints_; ++e) {
    endpoint_slacks_[e] = computeEndpointSlack(e);
  }
  cached_drv_valid_ = false;
  cached_drv_rounds_since_sync_ = 0;
  invalidateRatAll(/*topology_changed=*/false);
  clearUndo();
}

void IncrementalSizingEngine::syncSmoothArrivalsAndEndpoints(RankingEvalState& eval)
{
  ensureTopoStateOrder();
  std::vector<int> dirty_groups;
  std::vector<int> changed_slew_pins;
  std::size_t idx = 0;
  while (idx < topo_state_order_.size()) {
    const int lvl = state_level_[topo_state_order_[idx]];
    dirty_groups.clear();
    while (idx < topo_state_order_.size() && state_level_[topo_state_order_[idx]] == lvl) {
      const int s = topo_state_order_[idx++];
      bool slew_ch = false;
      recomputeState(s, false, /*do_dcalc=*/true, &slew_ch, /*use_early_stop=*/false);
      if (slew_ch) {
        const int g = state_slew_group_[s];
        if (!dirty_group_mask_[g]) {
          dirty_group_mask_[g] = 1;
          dirty_groups.push_back(g);
        }
      }
    }
    for (int g : dirty_groups) {
      dirty_group_mask_[g] = 0;
      const bool group_changed =
          recomputeSlewGroup(g, false, &changed_slew_pins, /*use_early_stop=*/false);
      if (rat_initialized_ && group_changed) {
        for (int ep : group_endpoint_indices_[g]) markRatDirtyEndpoint(ep);
      }
    }
  }
  if (!changed_slew_pins.empty()) {
    if (static_cast<int>(drv_seen_scratch_.size()) < num_pins_) {
      drv_seen_scratch_.assign(num_pins_, 0);
    }
    for (int p : changed_slew_pins) {
      if (p < 0 || p >= num_pins_ || drv_seen_scratch_[p]) continue;
      drv_seen_scratch_[p] = 1;
      const double new_sv = pinSlewViolationPs(eval.slew_mask, p);
      eval.total_slew_ps += (new_sv - eval.slew_viol[p]);
      eval.slew_viol[p] = new_sv;
    }
    for (int p : changed_slew_pins) {
      if (p >= 0 && p < num_pins_) drv_seen_scratch_[p] = 0;
    }
    eval.total_slew_ps = std::max(0.0, eval.total_slew_ps);
  }
  endpoint_slacks_.resize(num_endpoints_);
  for (int e = 0; e < num_endpoints_; ++e) {
    endpoint_slacks_[e] = computeEndpointSlack(e);
  }
  if (rat_initialized_) {
    invalidateRatAll(/*topology_changed=*/false);
  }
  refreshWnsTnsStats(eval);
}

void IncrementalSizingEngine::propagateEvents(
    const std::vector<int>& seed_states,
    std::vector<int>* changed_slew_pins,
    std::vector<int>* touched_endpoints,
    bool use_early_stop)
{
  if (seed_states.empty()) return;
  auto mark_endpoint = [&](int ep) {
    if (touched_endpoints != nullptr && !touched_endpoint_mask_[ep]) {
      touched_endpoint_mask_[ep] = 1;
      touched_endpoints->push_back(ep);
    }
  };

  constexpr int kLevelShift = 16;  // kLevelScale = 65536
  const int req_buckets = std::max(1, (max_level_ >> kLevelShift) + 1);
  if (static_cast<int>(level_buckets_.size()) < req_buckets) {
    level_buckets_.resize(static_cast<std::size_t>(req_buckets));
    bucket_nonempty_words_.resize(static_cast<std::size_t>((req_buckets + 63) / 64), 0ULL);
  }
  if (static_cast<int>(dirty_dcalc_state_mask_.size()) < num_states_) {
    dirty_dcalc_state_mask_.assign(static_cast<std::size_t>(num_states_), 0);
  }
  const std::size_t num_words = bucket_nonempty_words_.size();
  std::size_t min_word = num_words;
  auto enqueue_bucket = [&](int s, bool need_dcalc) {
    if (need_dcalc) dirty_dcalc_state_mask_[s] = 1;
    if (!dirty_state_mask_[s]) {
      dirty_state_mask_[s] = 1;
      const int b = std::max(0, state_level_[s] >> kLevelShift);
      level_buckets_[static_cast<std::size_t>(b)].push_back(s);
      const std::size_t w = static_cast<std::size_t>(b) >> 6;
      bucket_nonempty_words_[w] |= (1ULL << (b & 63));
      if (w < min_word) min_word = w;
    }
  };

  // Seed states originate from remapped cell arcs or RC-changed pins -> require delay calc!
  for (int s : seed_states) enqueue_bucket(s, /*need_dcalc=*/true);

  if (levels_are_unit_grid_) {
    while (min_word < num_words) {
      uint64_t word = bucket_nonempty_words_[min_word];
      if (word == 0) {
        ++min_word;
        continue;
      }
      const int bit = __builtin_ctzll(word);
      const int cur_bucket = static_cast<int>((min_word << 6) | static_cast<std::size_t>(bit));
      const int cur_level = cur_bucket << kLevelShift;
      bucket_nonempty_words_[min_word] = word & (word - 1);

      level_states_scratch_.swap(level_buckets_[static_cast<std::size_t>(cur_bucket)]);
      level_buckets_[static_cast<std::size_t>(cur_bucket)].clear();
      level_groups_scratch_.clear();

      for (int s : level_states_scratch_) {
        dirty_state_mask_[s] = 0;
        const bool do_dcalc = (dirty_dcalc_state_mask_[s] != 0);
        dirty_dcalc_state_mask_[s] = 0;
        bool local_slew_changed = false;
        const bool arr_changed = recomputeState(s, true, do_dcalc, &local_slew_changed, use_early_stop);
        if (arr_changed) {
          for (int dst : state_out_states_[s]) enqueue_bucket(dst, /*need_dcalc=*/false);
          for (int ep : state_endpoint_indices_[s]) mark_endpoint(ep);
        }
        if (local_slew_changed) {
          const int g = state_slew_group_[s];
          if (!dirty_group_mask_[g]) {
            dirty_group_mask_[g] = 1;
            level_groups_scratch_.push_back(g);
          }
        }
      }
      for (int g : level_groups_scratch_) {
        dirty_group_mask_[g] = 0;
        const bool group_slew_changed =
            recomputeSlewGroup(g, true, changed_slew_pins, use_early_stop);
        if (group_slew_changed || !group_causal_[g]) {
          for (int dst : group_out_states_[g]) {
            if (state_level_[dst] > cur_level) enqueue_bucket(dst, /*need_dcalc=*/true);
          }
        }
        if (group_slew_changed) {
          for (int ep : group_endpoint_indices_[g]) mark_endpoint(ep);
        }
      }
    }
    return;
  }

  while (min_word < num_words) {
    uint64_t word = bucket_nonempty_words_[min_word];
    if (word == 0) {
      ++min_word;
      continue;
    }
    const int bit = __builtin_ctzll(word);
    const int cur_bucket = static_cast<int>((min_word << 6) | static_cast<std::size_t>(bit));
    bucket_nonempty_words_[min_word] = word & (word - 1);

    auto& bucket_vec = level_buckets_[static_cast<std::size_t>(cur_bucket)];
    while (!bucket_vec.empty()) {
      int cur_level = state_level_[bucket_vec[0]];
      bool uniform = true;
      for (std::size_t i = 1; i < bucket_vec.size(); ++i) {
        const int lv = state_level_[bucket_vec[i]];
        if (lv != cur_level) {
          uniform = false;
          if (lv < cur_level) cur_level = lv;
        }
      }
      if (uniform) {
        level_states_scratch_.swap(bucket_vec);
        bucket_vec.clear();
      } else {
        level_states_scratch_.clear();
        std::size_t write_pos = 0;
        for (std::size_t i = 0; i < bucket_vec.size(); ++i) {
          const int s = bucket_vec[i];
          if (state_level_[s] == cur_level) {
            level_states_scratch_.push_back(s);
          } else {
            bucket_vec[write_pos++] = s;
          }
        }
        bucket_vec.resize(write_pos);
      }

      level_groups_scratch_.clear();
      for (int s : level_states_scratch_) {
        dirty_state_mask_[s] = 0;
        const bool do_dcalc = (dirty_dcalc_state_mask_[s] != 0);
        dirty_dcalc_state_mask_[s] = 0;
        bool local_slew_changed = false;
        const bool arr_changed = recomputeState(s, true, do_dcalc, &local_slew_changed, use_early_stop);
        if (arr_changed) {
          for (int dst : state_out_states_[s]) enqueue_bucket(dst, /*need_dcalc=*/false);
          for (int ep : state_endpoint_indices_[s]) mark_endpoint(ep);
        }
        if (local_slew_changed) {
          const int g = state_slew_group_[s];
          if (!dirty_group_mask_[g]) {
            dirty_group_mask_[g] = 1;
            level_groups_scratch_.push_back(g);
          }
        }
      }
      for (int g : level_groups_scratch_) {
        dirty_group_mask_[g] = 0;
        const bool group_slew_changed =
            recomputeSlewGroup(g, true, changed_slew_pins, use_early_stop);
        if (group_slew_changed || !group_causal_[g]) {
          for (int dst : group_out_states_[g]) {
            if (state_level_[dst] > cur_level) enqueue_bucket(dst, /*need_dcalc=*/true);
          }
        }
        if (group_slew_changed) {
          for (int ep : group_endpoint_indices_[g]) mark_endpoint(ep);
        }
      }
      if (bucket_vec.empty()) {
        bucket_nonempty_words_[min_word] &= ~(1ULL << (cur_bucket & 63));
      }
    }
  }
}

IncrementalSizingEngine::UndoCheckpoint IncrementalSizingEngine::captureUndo() const
{
  return {undo_cells_.size(),
          undo_cell_arcs_.size(),
          undo_setup_arcs_.size(),
          undo_check_arcs_.size(),
          undo_pin_vals_.size(),
          undo_pin_rc_.size(),
          undo_edge_delays_.size(),
          undo_state_arr_.size(),
          undo_state_slew_.size(),
          undo_group_slew_.size(),
          undo_pin_slew_.size(),
          undo_endpoints_.size()};
}

void IncrementalSizingEngine::restoreUndo(const UndoCheckpoint& cp)
{
  while (undo_endpoints_.size() > cp.endpoint_pos) {
    const auto& [ep, val] = undo_endpoints_.back();
    endpoint_slacks_[ep] = val;
    undo_endpoints_.pop_back();
  }
  while (undo_pin_slew_.size() > cp.pin_slew_pos) {
    const auto& [p, val] = undo_pin_slew_.back();
    pin_rs_[p] = val[0];
    pin_fs_[p] = val[1];
    undo_pin_slew_.pop_back();
  }
  while (undo_group_slew_.size() > cp.group_slew_pos) {
    const auto& [g, val] = undo_group_slew_.back();
    group_rs_[g] = val[0];
    group_fs_[g] = val[1];
    undo_group_slew_.pop_back();
  }
  while (undo_state_slew_.size() > cp.state_slew_pos) {
    const auto& [s, val] = undo_state_slew_.back();
    state_local_rs_[s] = val[0];
    state_local_fs_[s] = val[1];
    undo_state_slew_.pop_back();
  }
  while (undo_state_arr_.size() > cp.state_arr_pos) {
    const auto& [s, val] = undo_state_arr_.back();
    state_ra_[s] = val[0];
    state_fa_[s] = val[1];
    undo_state_arr_.pop_back();
  }
  while (undo_edge_delays_.size() > cp.edge_delay_pos) {
    const auto& [eid, cd] = undo_edge_delays_.back();
    edge_delays_[static_cast<std::size_t>(eid)] = cd;
    undo_edge_delays_.pop_back();
  }
  while (undo_pin_rc_.size() > cp.pin_rc_pos) {
    const auto& [p, val] = undo_pin_rc_.back();
    pin_load_r_[p] = val[0];
    pin_load_f_[p] = val[1];
    pin_delay_r_[p] = val[2];
    pin_delay_f_[p] = val[3];
    pin_impulse_r_[p] = val[4];
    pin_impulse_f_[p] = val[5];
    undo_pin_rc_.pop_back();
  }
  while (undo_pin_vals_.size() > cp.pin_val_pos) {
    const auto& [p, val] = undo_pin_vals_.back();
    for (int lane = 0; lane < 5; ++lane) pin_values_[lane][p] = val[lane];
    undo_pin_vals_.pop_back();
  }
  while (undo_check_arcs_.size() > cp.check_arc_pos) {
    const auto& [id, row] = undo_check_arcs_.back();
    check_arcs_[id] = row;
    undo_check_arcs_.pop_back();
  }
  while (undo_setup_arcs_.size() > cp.setup_arc_pos) {
    const auto& [id, row] = undo_setup_arcs_.back();
    setup_arcs_[id] = row;
    undo_setup_arcs_.pop_back();
  }
  while (undo_cell_arcs_.size() > cp.cell_arc_pos) {
    const auto& [id, row] = undo_cell_arcs_.back();
    cell_arcs_[id] = row;
    undo_cell_arcs_.pop_back();
  }
  while (undo_cells_.size() > cp.cell_pos) {
    const auto& [node, cell] = undo_cells_.back();
    inst_cell_id_[node] = cell;
    undo_cells_.pop_back();
  }
}

void IncrementalSizingEngine::clearUndo()
{
  undo_cells_.clear();
  undo_cell_arcs_.clear();
  undo_setup_arcs_.clear();
  undo_check_arcs_.clear();
  undo_pin_vals_.clear();
  undo_pin_rc_.clear();
  undo_edge_delays_.clear();
  undo_state_arr_.clear();
  undo_state_slew_.clear();
  undo_group_slew_.clear();
  undo_pin_slew_.clear();
  undo_endpoints_.clear();
}

void IncrementalSizingEngine::remapNodeArcs(
    int node, int target, bool record_undo,
    std::vector<int>* seed_states,
    std::vector<int>* touched_endpoints)
{
  const int64_t cell_base = cell_arc_start_[target];
  auto mark_endpoint = [&](int ep) {
    if (touched_endpoints != nullptr && !touched_endpoint_mask_[ep]) {
      touched_endpoint_mask_[ep] = 1;
      touched_endpoints->push_back(ep);
    }
  };
  int last_src_cell = -1;
  const std::vector<int>* cached_map = nullptr;
  int64_t cached_src_begin = 0;
  auto remap_row = [&](ArcRow& row, int offset_col) {
    const int src_cell = static_cast<int>(row[2]);
    int lut = static_cast<int>(row[3]);
    if (src_cell != target) {
      if (src_cell != last_src_cell) {
        cached_map = &getArcTransitionMap(src_cell, target);
        cached_src_begin = cell_arc_start_[src_cell];
        last_src_cell = src_cell;
      }
      const int64_t local_idx = static_cast<int64_t>(lut) - cached_src_begin;
      require(local_idx >= 0 && static_cast<std::size_t>(local_idx) < cached_map->size(),
              "runtime arc does not belong to source cell");
      lut = (*cached_map)[static_cast<std::size_t>(local_idx)];
      require(lut >= 0, "target Liberty cell is missing timing arc signature");
    }
    row[2] = target;
    row[3] = lut;
    row[4] = lib_arc_sigs_[lut][2];
    row[5] = lib_arc_sigs_[lut][3];
    row[offset_col] = lut - cell_base;
  };

  for (int id : node_cell_arcs_[node]) {
    auto& row = cell_arcs_[id];
    const ArcRow prev = row;
    remap_row(row, 6);
    if (record_undo) undo_cell_arcs_.emplace_back(id, prev);
    if (seed_states != nullptr) {
      for (int s : cell_arc_dst_states_[id]) seed_states->push_back(s);
    }
  }
  for (int id : node_setup_arcs_[node]) {
    auto& row = setup_arcs_[id];
    const ArcRow prev = row;
    remap_row(row, 7);
    if (record_undo) undo_setup_arcs_.emplace_back(id, prev);
    for (int ep : setup_arc_endpoints_[id]) mark_endpoint(ep);
  }
  for (int id : node_check_arcs_[node]) {
    auto& row = check_arcs_[id];
    const ArcRow prev = row;
    remap_row(row, 7);
    if (record_undo) undo_check_arcs_.emplace_back(id, prev);
    for (int ep : check_arc_endpoints_[id]) mark_endpoint(ep);
  }
}

void IncrementalSizingEngine::syncState(
    const std::vector<int64_t>& inst_cell_ids,
    const std::vector<double>* wire_cap,
    const std::vector<double>* incoming_resistance,
    bool use_early_stop)
{
  require(static_cast<int>(inst_cell_ids.size()) == num_instances_,
          "syncState inst_cell_ids length mismatch");
  const int64_t* new_cells = inst_cell_ids.data();

  std::vector<int> wire_dirty_nets;
  if (wire_cap != nullptr && incoming_resistance != nullptr) {
    require(static_cast<int>(wire_cap->size()) == rc_forest_.vertex_count
                && static_cast<int>(incoming_resistance->size()) == rc_forest_.vertex_count,
            "syncState wire RC length mismatch");
    const double* wc_ptr = wire_cap->data();
    const double* ir_ptr = incoming_resistance->data();
    int last_pushed_net = -1;
    for (int v = 0; v < rc_forest_.vertex_count; ++v) {
      const bool wc_ch = bitsChanged(rc_forest_.wire_cap[v], wc_ptr[v]);
      const bool ir_ch = bitsChanged(rc_forest_.incoming_resistance[v], ir_ptr[v]);
      if (wc_ch || ir_ch) {
        rc_forest_.wire_cap[v] = wc_ptr[v];
        rc_forest_.incoming_resistance[v] = ir_ptr[v];
        const int net = rc_forest_.vertex_net[v];
        if (net >= 0 && net != last_pushed_net) {
          wire_dirty_nets.push_back(net);
          last_pushed_net = net;
        }
      }
    }
    if (!wire_dirty_nets.empty()) {
      std::sort(wire_dirty_nets.begin(), wire_dirty_nets.end());
      wire_dirty_nets.erase(
          std::unique(wire_dirty_nets.begin(), wire_dirty_nets.end()),
          wire_dirty_nets.end());
    }
  }

  std::vector<int> seed_states;
  std::vector<int> touched_endpoints;
  std::vector<int> dirty_nets = wire_dirty_nets;
  std::vector<int> changed_drv_pins;
  bool any_node_changed = false;

  for (int node = 0; node < num_instances_; ++node) {
    const int target = static_cast<int>(new_cells[node]);
    const int prev = inst_cell_id_[node];
    if (target == prev) continue;
    require(target >= 0 && target < num_cells_, "syncState target cell out of range");
    any_node_changed = true;
    inst_cell_id_[node] = target;
    remapNodeArcs(node, target, false, &seed_states, &touched_endpoints);
    for (int pin : node_pins_[node]) {
      const int64_t lib_pin = cell_pin_start_[target] + pin_lib_offset_[pin];
      for (int lane = 0; lane < 5; ++lane) {
        const double val = lib_pin_values_[lane][lib_pin];
        if (lane < 3 && bitsChanged(pin_values_[lane][pin], val) && pin_net_[pin] >= 0) {
          dirty_nets.push_back(pin_net_[pin]);
        }
        pin_values_[lane][pin] = val;
      }
      if (cached_drv_valid_) changed_drv_pins.push_back(pin);
    }
  }
  if (any_node_changed) {
    cached_area_valid_ = false;
  }

  if (wire_dirty_nets.empty() && dirty_nets.empty() && seed_states.empty()
      && touched_endpoints.empty() && changed_drv_pins.empty()) {
    return;
  }

  if (!wire_dirty_nets.empty()) {
    for (int net : wire_dirty_nets) {
      const int t = rc_forest_.tree_by_net[net];
      if (t < 0 || t >= static_cast<int>(rc_forest_.net_topo.size())) continue;
      const auto& topo = rc_forest_.net_topo[t];
      if (!topo.empty()) rc_forest_.incoming_wire_cap[topo[0]] = 0.0;
      for (int k = static_cast<int>(topo.size()) - 1; k >= 1; --k) {
        const int v = topo[k];
        double child_half = 0.0;
        for (int ch : rc_forest_.adj_children[v]) {
          child_half += 0.5 * rc_forest_.incoming_wire_cap[ch];
        }
        rc_forest_.incoming_wire_cap[v] =
            std::max(0.0, 2.0 * (rc_forest_.wire_cap[v] - child_half));
      }
    }
    if (static_cast<int>(wire_dirty_nets.size()) * 4 > num_nets_) {
      for (int net : wire_dirty_nets) recomputeNetRc(net, false, nullptr);
      for (int net : dirty_nets) recomputeNetRc(net, false, nullptr);
      for (int ep : touched_endpoints) touched_endpoint_mask_[ep] = 0;
      propagateFull();
      return;
    }
  }

  std::sort(dirty_nets.begin(), dirty_nets.end());
  dirty_nets.erase(std::unique(dirty_nets.begin(), dirty_nets.end()), dirty_nets.end());
  std::vector<int> changed_rc_pins;
  for (int net : dirty_nets) {
    recomputeNetRc(net, false, &changed_rc_pins);
  }
  for (int pin : changed_rc_pins) {
    for (int s : pin_states_[pin]) seed_states.push_back(s);
    if (cached_drv_valid_) changed_drv_pins.push_back(pin);
  }
  std::vector<int> changed_slew_pins;
  const std::size_t ed_start = undo_edge_delays_.size();
  propagateEvents(
      seed_states,
      cached_drv_valid_ ? &changed_slew_pins : nullptr,
      &touched_endpoints,
      use_early_stop);
  if (cached_drv_valid_) {
    changed_drv_pins.insert(
        changed_drv_pins.end(), changed_slew_pins.begin(), changed_slew_pins.end());
    updateCachedDrvForPins(changed_drv_pins);
  }
  for (int ep : touched_endpoints) {
    touched_endpoint_mask_[ep] = 0;
    endpoint_slacks_[ep] = computeEndpointSlack(ep);
  }
  if (rat_initialized_) {
    markRatDirtyFromUndoCommit(ed_start, touched_endpoints);
  }
  clearUndo();
}

IncrementalSizingEngine::MetricsSummary IncrementalSizingEngine::currentMetrics() const
{
  double wns = 0.0, tns = 0.0;
  for (double s : endpoint_slacks_) {
    const double neg = timing::hardMinimum(s, 0.0);
    wns = timing::hardMinimum(wns, neg);
    tns += neg;
  }
  return {wns, tns, num_endpoints_};
}

IncrementalSizingEngine::PolicyMetrics IncrementalSizingEngine::evaluatePolicyMetrics(
    const EvalPolicy& policy)
{
  const RankingPolicy pol = parseRankingPolicy(policy, /*allow_expanded_pins=*/false);
  RankingEvalState eval = initRankingEvalState(pol, policy, /*fill_new_pin_masks=*/false);
  PolicyMetrics m;
  m.loss = eval.current_loss;
  m.wns_ps = eval.cur_wns;
  m.tns_ps = eval.cur_tns;
  m.slew_violation_ps = eval.total_slew_ps;
  m.cap_violation_pf = eval.total_cap_pf;
  m.area = eval.current_area;
  m.leakage = eval.current_leakage;
  saveRankingEvalCache(std::move(eval));
  return m;
}

void IncrementalSizingEngine::setEarlyStopConfig(const EarlyStopConfig& cfg)
{
  early_stop_ = cfg;
}

void IncrementalSizingEngine::invalidateRatAll(bool topology_changed)
{
  rat_initialized_ = false;
  rat_has_pending_lower_levels_ = false;
  rat_valid_from_scaled_level_ = 0;
  if (topology_changed) {
    edge_index_dirty_ = true;
  }
  for (int s : rat_dirty_seed_states_) {
    if (s >= 0 && s < static_cast<int>(rat_dirty_seed_mask_.size())) {
      rat_dirty_seed_mask_[s] = 0;
    }
  }
  rat_dirty_seed_states_.clear();
  for (int ep : rat_dirty_endpoints_) {
    if (ep >= 0 && ep < static_cast<int>(rat_dirty_endpoint_mask_.size())) {
      rat_dirty_endpoint_mask_[ep] = 0;
    }
  }
  rat_dirty_endpoints_.clear();
  for (std::size_t w = 0; w < req_bucket_nonempty_words_.size(); ++w) {
    uint64_t word = req_bucket_nonempty_words_[w];
    req_bucket_nonempty_words_[w] = 0;
    while (word != 0) {
      const int bit = __builtin_ctzll(word);
      word &= (word - 1);
      const std::size_t b = (w << 6) | static_cast<std::size_t>(bit);
      if (b < req_level_buckets_.size()) {
        for (int s : req_level_buckets_[b]) {
          if (s >= 0 && s < static_cast<int>(dirty_req_state_mask_.size())) {
            dirty_req_state_mask_[s] = 0;
          }
        }
        req_level_buckets_[b].clear();
      }
    }
  }
}

void IncrementalSizingEngine::rebuildEdgeIndexAndReverseGraph()
{
  state_out_edges_.assign(static_cast<std::size_t>(num_states_), {});
  edge_src_state_.clear();
  int next_eid = 0;
  for (int dst = 0; dst < num_states_; ++dst) {
    for (auto& edge : state_in_edges_[dst]) {
      const int eid = next_eid++;
      edge.flat_edge_id = eid;
      if (edge.src_state >= 0 && edge.src_state < num_states_
          && edge.kind != IncomingEdge::Kind::kSlewOnlyCell
          && edge.kind != IncomingEdge::Kind::kClk2q) {
        edge_src_state_.push_back(edge.src_state);
        state_out_edges_[edge.src_state].push_back({dst, eid});
      } else {
        edge_src_state_.push_back(-1);
      }
    }
  }
  total_edges_ = next_eid;
  edge_delays_.resize(static_cast<std::size_t>(total_edges_));
  if (sparse_mode_ && static_cast<int>(state_sparse_checks_.size()) < num_states_) {
    state_sparse_checks_.resize(static_cast<std::size_t>(num_states_));
  }
  rat_dirty_seed_mask_.assign(static_cast<std::size_t>(num_states_), 0);
  rat_dirty_seed_states_.clear();
  rat_dirty_endpoint_mask_.assign(static_cast<std::size_t>(num_endpoints_), 0);
  rat_dirty_endpoints_.clear();
  dirty_req_state_mask_.assign(static_cast<std::size_t>(num_states_), 0);
  edge_index_dirty_ = false;
  rat_initialized_ = false;
  rat_has_pending_lower_levels_ = false;
  rat_valid_from_scaled_level_ = 0;
}

void IncrementalSizingEngine::markRatDirtySeedState(int state_id)
{
  if (!rat_initialized_ || edge_index_dirty_) return;
  if (state_id < 0 || state_id >= num_states_) return;
  if (!rat_dirty_seed_mask_[state_id]) {
    rat_dirty_seed_mask_[state_id] = 1;
    rat_dirty_seed_states_.push_back(state_id);
  }
}

void IncrementalSizingEngine::markRatDirtyEdge(int flat_edge_id)
{
  if (!rat_initialized_ || edge_index_dirty_) return;
  if (flat_edge_id < 0 || flat_edge_id >= total_edges_) return;
  const int src = edge_src_state_[static_cast<std::size_t>(flat_edge_id)];
  if (src >= 0) markRatDirtySeedState(src);
}

void IncrementalSizingEngine::markRatDirtyEndpoint(int ep)
{
  if (!rat_initialized_ || edge_index_dirty_) return;
  if (ep < 0 || ep >= num_endpoints_) return;
  if (!rat_dirty_endpoint_mask_[ep]) {
    rat_dirty_endpoint_mask_[ep] = 1;
    rat_dirty_endpoints_.push_back(ep);
  }
}

void IncrementalSizingEngine::markRatDirtyFromUndoCommit(
    std::size_t edge_delay_start,
    const std::vector<int>& touched_endpoints)
{
  if (!rat_initialized_ || edge_index_dirty_) return;
  const double d_abs = early_stop_.absolute_arc_delay_eps_ps;
  const double d_rel = early_stop_.relative_arc_delay_tolerance;
  for (std::size_t i = edge_delay_start; i < undo_edge_delays_.size(); ++i) {
    const int eid = undo_edge_delays_[i].first;
    if (eid >= 0 && eid < total_edges_
        && edgeDelaySignificantChanged(
            undo_edge_delays_[i].second, edge_delays_[static_cast<std::size_t>(eid)], d_abs, d_rel)) {
      markRatDirtyEdge(eid);
    }
  }
  for (int ep : touched_endpoints) markRatDirtyEndpoint(ep);
}

void IncrementalSizingEngine::markRatDirtyFromWorkspaceCommit(const detail::TrialWorkspace& ws)
{
  if (!rat_initialized_ || edge_index_dirty_) return;
  // Note: edge_delays_[eid] already updated in commit_from_workspace before or during this call;
  // caller marks changed edges directly, here we mark touched endpoints.
  for (int ep : ws.touched_endpoints) markRatDirtyEndpoint(ep);
}

bool IncrementalSizingEngine::recomputeRequiredState(int state_id, bool use_early_stop)
{
  ++prop_stats_.rat_state_recomputes;
  auto [new_rr, new_fr] = computeEndpointRequiredSeedForState(state_id);

  for (const auto& ref : state_out_edges_[state_id]) {
    const double dst_rr = state_rr_[ref.dst_state];
    const double dst_fr = state_fr_[ref.dst_state];
    const auto& cd = edge_delays_[static_cast<std::size_t>(ref.flat_edge_id)];
    const uint8_t m = cd.active_mask;
    if (m == 0) continue;
    if ((m & 1) && dst_rr < kUnconstrainedRatGuard) {
      new_rr = timing::hardMinimum(new_rr, dst_rr - cd.d[0]);
    }
    if ((m & 2) && dst_fr < kUnconstrainedRatGuard) {
      new_rr = timing::hardMinimum(new_rr, dst_fr - cd.d[1]);
    }
    if ((m & 4) && dst_rr < kUnconstrainedRatGuard) {
      new_fr = timing::hardMinimum(new_fr, dst_rr - cd.d[2]);
    }
    if ((m & 8) && dst_fr < kUnconstrainedRatGuard) {
      new_fr = timing::hardMinimum(new_fr, dst_fr - cd.d[3]);
    }
  }
  if (!state_valid_[state_id][0]) new_rr = kUnconstrainedRat;
  if (!state_valid_[state_id][1]) new_fr = kUnconstrainedRat;

  const double rat_abs = use_early_stop ? early_stop_.absolute_arrival_eps_ps : 0.0;
  const double rat_rel = use_early_stop ? early_stop_.relative_arrival_tolerance : 0.0;
  const bool bits_ch = bitsChanged(state_rr_[state_id], new_rr) || bitsChanged(state_fr_[state_id], new_fr);
  const bool sig_ch = bits_ch
      && (valueChanged(state_rr_[state_id], new_rr, rat_abs, rat_rel)
          || valueChanged(state_fr_[state_id], new_fr, rat_abs, rat_rel));
  if (bits_ch) {
    state_rr_[state_id] = new_rr;
    state_fr_[state_id] = new_fr;
  }
  if (!sig_ch) {
    ++prop_stats_.rat_state_early_stopped;
  }
  return sig_ch;
}

void IncrementalSizingEngine::propagateRequiredsFull()
{
  if (edge_index_dirty_ || static_cast<int>(state_out_edges_.size()) != num_states_) {
    rebuildEdgeIndexAndReverseGraph();
    // Ensure edge_delays_ are populated if topology was rebuilt after buffer mutations.
    for (int dst = 0; dst < num_states_; ++dst) {
      const int out_pin = state_pin_[dst];
      const int dst_level = state_level_[dst];
      const double out_lr = pin_load_r_[out_pin], out_lf = pin_load_f_[out_pin];
      const double out_dr = pin_delay_r_[out_pin], out_df = pin_delay_f_[out_pin];
      const double out_ir = pin_impulse_r_[out_pin], out_if = pin_impulse_f_[out_pin];
      for (const auto& edge : state_in_edges_[dst]) {
        double in_rs = 0.0, in_fs = 0.0;
        if (edge.src_state >= 0) std::tie(in_rs, in_fs) = sourceSlewForEdge(edge.src_state, dst_level);
        edge_delays_[static_cast<std::size_t>(edge.flat_edge_id)] = computeSingleEdgeDelayAndSlew(
            dst, edge, out_lr, out_lf, out_dr, out_df, out_ir, out_if, in_rs, in_fs);
      }
    }
  }
  ensureTopoStateOrder();
  for (int s : rat_dirty_seed_states_) rat_dirty_seed_mask_[s] = 0;
  rat_dirty_seed_states_.clear();
  for (int ep : rat_dirty_endpoints_) rat_dirty_endpoint_mask_[ep] = 0;
  rat_dirty_endpoints_.clear();
  for (std::size_t w = 0; w < req_bucket_nonempty_words_.size(); ++w) {
    uint64_t word = req_bucket_nonempty_words_[w];
    req_bucket_nonempty_words_[w] = 0;
    while (word != 0) {
      const int bit = __builtin_ctzll(word);
      word &= (word - 1);
      const std::size_t b = (w << 6) | static_cast<std::size_t>(bit);
      if (b < req_level_buckets_.size()) {
        for (int s : req_level_buckets_[b]) dirty_req_state_mask_[s] = 0;
        req_level_buckets_[b].clear();
      }
    }
  }
  rat_has_pending_lower_levels_ = false;
  rat_valid_from_scaled_level_ = 0;

  state_rr_.assign(static_cast<std::size_t>(num_states_), kUnconstrainedRat);
  state_fr_.assign(static_cast<std::size_t>(num_states_), kUnconstrainedRat);

  // Reverse topological sweep (high level -> low level) using shared cached edge_delays_ (ZERO LUT queries!).
  for (int i = static_cast<int>(topo_state_order_.size()) - 1; i >= 0; --i) {
    const int s = topo_state_order_[static_cast<std::size_t>(i)];
    recomputeRequiredState(s, /*use_early_stop=*/false);
  }
  rat_initialized_ = true;
  ++prop_stats_.rat_full_passes;
}

int IncrementalSizingEngine::propagateRequiredsIncrementalInternal(
    const std::vector<int>& seed_states,
    int min_scaled_level,
    bool use_early_stop,
    std::vector<int>* changed_states)
{
  constexpr int kLevelShift = 16;
  const int req_buckets = std::max(1, (max_level_ >> kLevelShift) + 1);
  if (static_cast<int>(req_level_buckets_.size()) < req_buckets) {
    req_level_buckets_.resize(static_cast<std::size_t>(req_buckets));
    req_bucket_nonempty_words_.resize(static_cast<std::size_t>((req_buckets + 63) / 64), 0ULL);
  }
  if (static_cast<int>(dirty_req_state_mask_.size()) < num_states_) {
    dirty_req_state_mask_.assign(static_cast<std::size_t>(num_states_), 0);
  }

  int max_word = -1;
  auto enqueue_bucket = [&](int s) {
    if (s < 0 || s >= num_states_ || dirty_req_state_mask_[s]) return;
    dirty_req_state_mask_[s] = 1;
    const int b = std::max(0, state_level_[s] >> kLevelShift);
    req_level_buckets_[static_cast<std::size_t>(b)].push_back(s);
    const int w = b >> 6;
    req_bucket_nonempty_words_[static_cast<std::size_t>(w)] |= (1ULL << (b & 63));
    if (w > max_word) max_word = w;
  };

  for (int s : seed_states) enqueue_bucket(s);
  // Also include any pending lower-level buckets preserved from earlier partial findRequireds(level)!
  for (int w = static_cast<int>(req_bucket_nonempty_words_.size()) - 1; w >= 0; --w) {
    if (req_bucket_nonempty_words_[static_cast<std::size_t>(w)] != 0) {
      if (w > max_word) max_word = w;
      break;
    }
  }
  if (max_word < 0) {
    rat_has_pending_lower_levels_ = false;
    rat_valid_from_scaled_level_ = 0;
    return 0;
  }

  const int min_bucket = std::max(0, min_scaled_level >> kLevelShift);
  int num_changed = 0;

  if (levels_are_unit_grid_) {
    while (max_word >= 0) {
      uint64_t word = req_bucket_nonempty_words_[static_cast<std::size_t>(max_word)];
      if (word == 0) {
        --max_word;
        continue;
      }
      const int bit = 63 - __builtin_clzll(word);
      const int cur_bucket = (max_word << 6) | bit;
      if (cur_bucket < min_bucket) {
        rat_has_pending_lower_levels_ = true;
        rat_valid_from_scaled_level_ = min_scaled_level;
        return num_changed;
      }
      req_bucket_nonempty_words_[static_cast<std::size_t>(max_word)] = word & ~(1ULL << bit);

      req_level_states_scratch_.swap(req_level_buckets_[static_cast<std::size_t>(cur_bucket)]);
      req_level_buckets_[static_cast<std::size_t>(cur_bucket)].clear();

      for (int s : req_level_states_scratch_) {
        dirty_req_state_mask_[s] = 0;
        if (recomputeRequiredState(s, use_early_stop)) {
          ++num_changed;
          if (changed_states != nullptr) changed_states->push_back(s);
          for (const auto& edge : state_in_edges_[s]) {
            if (edge.src_state >= 0
                && edge.kind != IncomingEdge::Kind::kClk2q
                && edge.kind != IncomingEdge::Kind::kSlewOnlyCell) {
              enqueue_bucket(edge.src_state);
            }
          }
        }
      }
    }
    rat_has_pending_lower_levels_ = false;
    rat_valid_from_scaled_level_ = 0;
    return num_changed;
  }

  while (max_word >= 0) {
    uint64_t word = req_bucket_nonempty_words_[static_cast<std::size_t>(max_word)];
    if (word == 0) {
      --max_word;
      continue;
    }
    const int bit = 63 - __builtin_clzll(word);
    const int cur_bucket = (max_word << 6) | bit;
    if (cur_bucket < min_bucket) {
      rat_has_pending_lower_levels_ = true;
      rat_valid_from_scaled_level_ = min_scaled_level;
      return num_changed;
    }
    req_bucket_nonempty_words_[static_cast<std::size_t>(max_word)] = word & ~(1ULL << bit);

    auto& bucket_vec = req_level_buckets_[static_cast<std::size_t>(cur_bucket)];
    while (!bucket_vec.empty()) {
      int cur_level = state_level_[bucket_vec[0]];
      bool uniform = true;
      for (std::size_t i = 1; i < bucket_vec.size(); ++i) {
        const int lv = state_level_[bucket_vec[i]];
        if (lv != cur_level) {
          uniform = false;
          if (lv > cur_level) cur_level = lv;
        }
      }
      if (cur_level < min_scaled_level) {
        req_bucket_nonempty_words_[static_cast<std::size_t>(max_word)] |= (1ULL << bit);
        rat_has_pending_lower_levels_ = true;
        rat_valid_from_scaled_level_ = min_scaled_level;
        return num_changed;
      }
      if (uniform) {
        req_level_states_scratch_.swap(bucket_vec);
        bucket_vec.clear();
      } else {
        req_level_states_scratch_.clear();
        std::size_t write_pos = 0;
        for (std::size_t i = 0; i < bucket_vec.size(); ++i) {
          const int s = bucket_vec[i];
          if (state_level_[s] == cur_level) {
            req_level_states_scratch_.push_back(s);
          } else {
            bucket_vec[write_pos++] = s;
          }
        }
        bucket_vec.resize(write_pos);
      }

      for (int s : req_level_states_scratch_) {
        dirty_req_state_mask_[s] = 0;
        if (recomputeRequiredState(s, use_early_stop)) {
          ++num_changed;
          if (changed_states != nullptr) changed_states->push_back(s);
          for (const auto& edge : state_in_edges_[s]) {
            if (edge.src_state >= 0
                && edge.kind != IncomingEdge::Kind::kClk2q
                && edge.kind != IncomingEdge::Kind::kSlewOnlyCell) {
              enqueue_bucket(edge.src_state);
            }
          }
        }
      }
      if (bucket_vec.empty()) {
        req_bucket_nonempty_words_[static_cast<std::size_t>(max_word)] &= ~(1ULL << bit);
      }
    }
  }
  rat_has_pending_lower_levels_ = false;
  rat_valid_from_scaled_level_ = 0;
  return num_changed;
}

int IncrementalSizingEngine::updateRequiredsIncremental(
    std::vector<int>* changed_states, int min_level_unit)
{
  if (!rat_initialized_ || edge_index_dirty_) {
    propagateRequiredsFull();
    if (changed_states != nullptr) {
      changed_states->resize(static_cast<std::size_t>(num_states_));
      for (int s = 0; s < num_states_; ++s) changed_states->at(static_cast<std::size_t>(s)) = s;
    }
    return num_states_;
  }
  const int min_scaled = std::max(0, min_level_unit) << 16;
  const bool has_new_dirty = !rat_dirty_seed_states_.empty() || !rat_dirty_endpoints_.empty();
  const bool need_drain_lower = rat_has_pending_lower_levels_ && (min_scaled < rat_valid_from_scaled_level_);
  if (!has_new_dirty && !need_drain_lower) {
    return 0;
  }

  std::vector<int> seeds;
  seeds.reserve(rat_dirty_seed_states_.size() + rat_dirty_endpoints_.size() * 2);
  for (int s : rat_dirty_seed_states_) {
    rat_dirty_seed_mask_[s] = 0;
    seeds.push_back(s);
  }
  rat_dirty_seed_states_.clear();

  for (int ep : rat_dirty_endpoints_) {
    rat_dirty_endpoint_mask_[ep] = 0;
    if (sparse_mode_) {
      for (int cid : endpoint_sparse_checks_[ep]) {
        seeds.push_back(sparse_checks_[cid].state);
      }
    } else {
      const int pin = endpoint_pins_[ep];
      if (pin >= 0 && pin < num_states_) seeds.push_back(pin);
    }
  }
  rat_dirty_endpoints_.clear();

  if (seeds.empty() && !need_drain_lower) return 0;
  ++prop_stats_.rat_incremental_passes;
  return propagateRequiredsIncrementalInternal(seeds, min_scaled, /*use_early_stop=*/true, changed_states);
}

void IncrementalSizingEngine::ensureRequiredsUpToLevel(
    int min_scaled_level, std::vector<int>* changed_states)
{
  const int min_unit = std::max(0, min_scaled_level >> 16);
  const int target_scaled = min_unit << 16;
  if (!rat_initialized_ || edge_index_dirty_
      || !rat_dirty_seed_states_.empty() || !rat_dirty_endpoints_.empty()
      || (rat_has_pending_lower_levels_ && target_scaled < rat_valid_from_scaled_level_)) {
    (void)updateRequiredsIncremental(changed_states, min_unit);
  }
}

std::pair<double, double> IncrementalSizingEngine::stateArrival(int state_id) const
{
  require(state_id >= 0 && state_id < num_states_, "stateArrival state_id out of range");
  return {state_ra_[state_id], state_fa_[state_id]};
}

std::pair<double, double> IncrementalSizingEngine::stateRequired(int state_id)
{
  require(state_id >= 0 && state_id < num_states_, "stateRequired state_id out of range");
  ensureRequiredsUpToLevel(state_level_[state_id]);
  return {state_rr_[state_id], state_fr_[state_id]};
}

double IncrementalSizingEngine::stateSlackUnchecked(int state_id) const
{
  const double inf = std::numeric_limits<double>::infinity();
  double sr = inf;
  double sf = inf;
  if (state_valid_[state_id][0]
      && state_ra_[state_id] > kUnreachableAatGuard
      && state_rr_[state_id] < kUnconstrainedRatGuard) {
    sr = state_rr_[state_id] - state_ra_[state_id];
  }
  if (state_valid_[state_id][1]
      && state_fa_[state_id] > kUnreachableAatGuard
      && state_fr_[state_id] < kUnconstrainedRatGuard) {
    sf = state_fr_[state_id] - state_fa_[state_id];
  }
  return timing::hardMinimum(sr, sf);
}

double IncrementalSizingEngine::stateSlack(int state_id)
{
  require(state_id >= 0 && state_id < num_states_, "stateSlack state_id out of range");
  ensureRequiredsUpToLevel(state_level_[state_id]);
  return stateSlackUnchecked(state_id);
}

std::pair<double, double> IncrementalSizingEngine::pinArrival(int pin_id) const
{
  require(pin_id >= 0 && pin_id < num_pins_, "pinArrival pin_id out of range");
  double ra = kUnreachableAat;
  double fa = kUnreachableAat;
  for (int s : pin_states_[pin_id]) {
    if (state_valid_[s][0] && state_ra_[s] > kUnreachableAatGuard) {
      timing::hardMaximum(ra, state_ra_[s]);
    }
    if (state_valid_[s][1] && state_fa_[s] > kUnreachableAatGuard) {
      timing::hardMaximum(fa, state_fa_[s]);
    }
  }
  return {ra, fa};
}

std::pair<double, double> IncrementalSizingEngine::pinRequired(int pin_id)
{
  require(pin_id >= 0 && pin_id < num_pins_, "pinRequired pin_id out of range");
  int min_lvl = max_level_;
  for (int s : pin_states_[pin_id]) min_lvl = std::min(min_lvl, state_level_[s]);
  ensureRequiredsUpToLevel(min_lvl);
  double rr = kUnconstrainedRat;
  double fr = kUnconstrainedRat;
  for (int s : pin_states_[pin_id]) {
    if (state_valid_[s][0] && state_rr_[s] < kUnconstrainedRatGuard) {
      rr = timing::hardMinimum(rr, state_rr_[s]);
    }
    if (state_valid_[s][1] && state_fr_[s] < kUnconstrainedRatGuard) {
      fr = timing::hardMinimum(fr, state_fr_[s]);
    }
  }
  return {rr, fr};
}

double IncrementalSizingEngine::pinSlack(int pin_id)
{
  require(pin_id >= 0 && pin_id < num_pins_, "pinSlack pin_id out of range");
  int min_lvl = max_level_;
  for (int s : pin_states_[pin_id]) min_lvl = std::min(min_lvl, state_level_[s]);
  ensureRequiredsUpToLevel(min_lvl);
  double best = std::numeric_limits<double>::infinity();
  for (int s : pin_states_[pin_id]) {
    best = timing::hardMinimum(best, stateSlackUnchecked(s));
  }
  return best;
}

std::vector<double> IncrementalSizingEngine::allPinSlacks()
{
  ensureRequiredsUpToDate();
  std::vector<double> out(static_cast<std::size_t>(num_pins_),
                          std::numeric_limits<double>::infinity());
  for (int p = 0; p < num_pins_; ++p) {
    double best = std::numeric_limits<double>::infinity();
    for (int s : pin_states_[p]) {
      best = timing::hardMinimum(best, stateSlackUnchecked(s));
    }
    out[static_cast<std::size_t>(p)] = best;
  }
  return out;
}

double IncrementalSizingEngine::instanceSlack(int inst_id)
{
  require(inst_id >= 0 && inst_id < num_instances_, "instanceSlack inst_id out of range");
  int min_lvl = max_level_;
  for (int p : node_pins_[inst_id]) {
    for (int s : pin_states_[p]) min_lvl = std::min(min_lvl, state_level_[s]);
  }
  ensureRequiredsUpToLevel(min_lvl);
  double best = std::numeric_limits<double>::infinity();
  for (int p : node_pins_[inst_id]) {
    for (int s : pin_states_[p]) {
      best = timing::hardMinimum(best, stateSlackUnchecked(s));
    }
  }
  return best;
}

std::vector<double> IncrementalSizingEngine::allInstanceSlacks()
{
  ensureRequiredsUpToDate();
  std::vector<double> out(static_cast<std::size_t>(num_instances_),
                          std::numeric_limits<double>::infinity());
  for (int inst = 0; inst < num_instances_; ++inst) {
    double best = std::numeric_limits<double>::infinity();
    for (int p : node_pins_[inst]) {
      for (int s : pin_states_[p]) {
        best = timing::hardMinimum(best, stateSlackUnchecked(s));
      }
    }
    out[static_cast<std::size_t>(inst)] = best;
  }
  return out;
}

IncrementalSizingEngine::RatVerificationReport IncrementalSizingEngine::verifyRequiredsAgainstFull()
{
  // End-to-end scratch verification: compare live incremental forward AAT/slew + backward RAT/pinSlack
  // against a completely fresh propagateFull() + propagateRequiredsFull(), then restore live state!
  ensureRequiredsUpToDate();
  const std::vector<double> inc_ra = state_ra_;
  const std::vector<double> inc_fa = state_fa_;
  const std::vector<double> inc_lrs = state_local_rs_;
  const std::vector<double> inc_lfs = state_local_fs_;
  const std::vector<double> inc_grs = group_rs_;
  const std::vector<double> inc_gfs = group_fs_;
  const std::vector<double> inc_prs = pin_rs_;
  const std::vector<double> inc_pfs = pin_fs_;
  const std::vector<double> inc_ep_slacks = endpoint_slacks_;
  const std::vector<double> inc_rr = state_rr_;
  const std::vector<double> inc_fr = state_fr_;
  const std::vector<double> inc_pin_slacks = allPinSlacks();
  const auto saved_edge_delays = edge_delays_;
  const bool saved_drv_valid = cached_drv_valid_;
  const int saved_drv_rounds = cached_drv_rounds_since_sync_;
  const PropagationStats saved_stats = prop_stats_;

  propagateFull();
  propagateRequiredsFull();
  const std::vector<double> full_ra = state_ra_;
  const std::vector<double> full_fa = state_fa_;
  const std::vector<double> full_prs = pin_rs_;
  const std::vector<double> full_pfs = pin_fs_;
  const std::vector<double> full_rr = state_rr_;
  const std::vector<double> full_fr = state_fr_;
  const std::vector<double> full_pin_slacks = allPinSlacks();

  // Restore exact live incremental state & stats so verification has zero side effects.
  state_ra_ = inc_ra;
  state_fa_ = inc_fa;
  state_local_rs_ = inc_lrs;
  state_local_fs_ = inc_lfs;
  group_rs_ = inc_grs;
  group_fs_ = inc_gfs;
  pin_rs_ = inc_prs;
  pin_fs_ = inc_pfs;
  endpoint_slacks_ = inc_ep_slacks;
  state_rr_ = inc_rr;
  state_fr_ = inc_fr;
  edge_delays_ = saved_edge_delays;
  cached_drv_valid_ = saved_drv_valid;
  cached_drv_rounds_since_sync_ = saved_drv_rounds;
  rat_initialized_ = true;
  rat_has_pending_lower_levels_ = false;
  rat_valid_from_scaled_level_ = 0;
  prop_stats_ = saved_stats;

  RatVerificationReport rep;
  for (int s = 0; s < num_states_; ++s) {
    if (inc_ra[s] > kUnreachableAatGuard || full_ra[s] > kUnreachableAatGuard) {
      rep.max_state_arr_abs_err_ps =
          std::max(rep.max_state_arr_abs_err_ps, std::abs(inc_ra[s] - full_ra[s]));
    }
    if (inc_fa[s] > kUnreachableAatGuard || full_fa[s] > kUnreachableAatGuard) {
      rep.max_state_arr_abs_err_ps =
          std::max(rep.max_state_arr_abs_err_ps, std::abs(inc_fa[s] - full_fa[s]));
    }
    const bool r_fin = (inc_rr[s] < kUnconstrainedRatGuard) || (full_rr[s] < kUnconstrainedRatGuard);
    const bool f_fin = (inc_fr[s] < kUnconstrainedRatGuard) || (full_fr[s] < kUnconstrainedRatGuard);
    if (r_fin || f_fin) ++rep.num_states_checked;
    if (r_fin) {
      const double err = std::abs(inc_rr[s] - full_rr[s]);
      if (err > rep.max_state_rr_abs_err_ps) {
        rep.max_state_rr_abs_err_ps = err;
        rep.worst_state_id = s;
      }
    }
    if (f_fin) {
      const double err = std::abs(inc_fr[s] - full_fr[s]);
      if (err > rep.max_state_fr_abs_err_ps) {
        rep.max_state_fr_abs_err_ps = err;
        rep.worst_state_id = s;
      }
    }
  }
  for (int p = 0; p < num_pins_; ++p) {
    rep.max_pin_slew_abs_err_ps = std::max(
        rep.max_pin_slew_abs_err_ps,
        std::max(std::abs(inc_prs[p] - full_prs[p]), std::abs(inc_pfs[p] - full_pfs[p])));
    const double a = inc_pin_slacks[static_cast<std::size_t>(p)];
    const double b = full_pin_slacks[static_cast<std::size_t>(p)];
    if (std::isfinite(a) || std::isfinite(b)) {
      ++rep.num_pins_checked;
      const double err = (std::isfinite(a) && std::isfinite(b)) ? std::abs(a - b)
                                                                : std::numeric_limits<double>::infinity();
      if (err > rep.max_pin_slack_abs_err_ps) {
        rep.max_pin_slack_abs_err_ps = err;
        rep.worst_pin_id = p;
      }
    }
  }
  if (!smooth_aggregation_) {
    for (int ep = 0; ep < num_endpoints_; ++ep) {
      const int pin = endpoint_pins_[ep];
      const double ep_s = endpoint_slacks_[ep];
      const double ps = inc_pin_slacks[static_cast<std::size_t>(pin)];
      if (std::isfinite(ep_s) && std::abs(ep_s) < kUnconstrainedRatGuard && std::isfinite(ps)) {
        const double err = std::abs(ps - ep_s);
        bool has_fanout = false;
        for (int st : pin_states_[pin]) {
          if (!state_out_edges_[st].empty()) {
            has_fanout = true;
            break;
          }
        }
        if (!has_fanout && err > rep.max_endpoint_slack_mismatch_ps) {
          rep.max_endpoint_slack_mismatch_ps = err;
        }
      }
    }
  }
  return rep;
}

int IncrementalSizingEngine::minLevelUnitForNode(int node) const
{
  if (node < 0 || node >= num_instances_) return 0;
  int min_scaled = max_level_;
  bool found = false;
  for (int pin : node_pins_[node]) {
    for (int s : pin_states_[pin]) {
      min_scaled = std::min(min_scaled, state_level_[s]);
      found = true;
    }
  }
  if (!found) return 0;
  return std::max(0, min_scaled >> 16);
}

int IncrementalSizingEngine::minLevelUnitForCandidates(
    const std::vector<int>& instance_ids, std::size_t start, std::size_t end) const
{
  int min_unit = std::max(0, max_level_ >> 16);
  bool found = false;
  for (std::size_t i = start; i < end && i < instance_ids.size(); ++i) {
    const int node = instance_ids[i];
    if (node < 0 || node >= num_instances_) continue;
    min_unit = std::min(min_unit, minLevelUnitForNode(node));
    found = true;
    if (min_unit == 0) return 0;
  }
  return found ? min_unit : 0;
}

std::pair<double, double> IncrementalSizingEngine::computePostMoveRequired2Hop(
    int state_id, const detail::TrialWorkspace* ws) const
{
  auto get_ed = [&](int eid) -> const detail::CachedEdgeDelay& {
    if (ws != nullptr) {
      if (const auto* ov = ws->findEdgeDelay(eid)) return *ov;
    }
    return edge_delays_[static_cast<std::size_t>(eid)];
  };
  auto pull_edge = [](double dst_rr, double dst_fr, const detail::CachedEdgeDelay& cd,
                      double& rr, double& fr) {
    const uint8_t m = cd.active_mask;
    if (m == 0) return;
    if ((m & 1) && dst_rr < kUnconstrainedRatGuard) rr = timing::hardMinimum(rr, dst_rr - cd.d[0]);
    if ((m & 2) && dst_fr < kUnconstrainedRatGuard) rr = timing::hardMinimum(rr, dst_fr - cd.d[1]);
    if ((m & 4) && dst_rr < kUnconstrainedRatGuard) fr = timing::hardMinimum(fr, dst_rr - cd.d[2]);
    if ((m & 8) && dst_fr < kUnconstrainedRatGuard) fr = timing::hardMinimum(fr, dst_fr - cd.d[3]);
  };

  auto [rr, fr] = computeEndpointRequiredSeedForState(state_id);
  for (const auto& ref1 : state_out_edges_[state_id]) {
    const int mid = ref1.dst_state;
    auto [mid_rr, mid_fr] = computeEndpointRequiredSeedForState(mid);
    for (const auto& ref2 : state_out_edges_[mid]) {
      pull_edge(state_rr_[ref2.dst_state], state_fr_[ref2.dst_state],
                get_ed(ref2.flat_edge_id), mid_rr, mid_fr);
    }
    if (!state_valid_[mid][0]) mid_rr = kUnconstrainedRat;
    if (!state_valid_[mid][1]) mid_fr = kUnconstrainedRat;
    pull_edge(mid_rr, mid_fr, get_ed(ref1.flat_edge_id), rr, fr);
  }
  if (!state_valid_[state_id][0]) rr = kUnconstrainedRat;
  if (!state_valid_[state_id][1]) fr = kUnconstrainedRat;
  return {rr, fr};
}

bool IncrementalSizingEngine::checkZeroLossFailingPinSpeedup(
    int node, double setup_margin_ps) const
{
  if (!early_stop_.accept_zero_loss_failing_pin_speedup || smooth_aggregation_
      || !rat_initialized_ || edge_index_dirty_
      || !rat_dirty_seed_states_.empty() || !rat_dirty_endpoints_.empty()
      || node < 0 || node >= num_instances_) {
    return false;
  }
  // Collect true topological output states of `node` (works even for PO pins with outcaps).
  std::vector<int> out_states;
  for (int aid : node_cell_arcs_[node]) {
    for (int s : cell_arc_dst_states_[aid]) out_states.push_back(s);
  }
  if (out_states.empty()) return false;
  std::sort(out_states.begin(), out_states.end());
  out_states.erase(std::unique(out_states.begin(), out_states.end()), out_states.end());

  const double inf = std::numeric_limits<double>::infinity();
  auto calc_slk = [&](int s, double ra, double fa, double rr, double fr) {
    const double sr = (state_valid_[s][0] && ra > kUnreachableAatGuard && rr < kUnconstrainedRatGuard)
                          ? (rr - ra) : inf;
    const double sf = (state_valid_[s][1] && fa > kUnreachableAatGuard && fr < kUnconstrainedRatGuard)
                          ? (fr - fa) : inf;
    return timing::hardMinimum(sr, sf);
  };

  bool any_failing_improved = false;
  double worst_improved_out_slk = inf;
  double best_out_gain = 0.0;
  for (int s : out_states) {
    if (state_level_[s] < rat_valid_from_scaled_level_) return false;
    double old_ra = state_ra_[s], old_fa = state_fa_[s];
    for (const auto& [us, val] : undo_state_arr_) {
      if (us == s) {
        old_ra = val[0];
        old_fa = val[1];
        break;
      }
    }
    const double new_ra = state_ra_[s], new_fa = state_fa_[s];
    const double old_slk = calc_slk(s, old_ra, old_fa, state_rr_[s], state_fr_[s]);
    // Account for 2-hop post-move required time (net RC + fanout gate slew-delay change!).
    const auto [post_rr, post_fr] = computePostMoveRequired2Hop(s, nullptr);
    const double new_slk = calc_slk(s, new_ra, new_fa, post_rr, post_fr);
    if (old_slk < setup_margin_ps || new_slk < setup_margin_ps) {
      if (new_slk < old_slk - 1.0e-6) return false;
      if (old_slk < setup_margin_ps && new_slk > old_slk + 1.0e-3) {
        any_failing_improved = true;
        worst_improved_out_slk = timing::hardMinimum(worst_improved_out_slk, old_slk);
        best_out_gain = std::max(best_out_gain, new_slk - old_slk);
      }
    }
  }
  if (!any_failing_improved) return false;

  // Reject if any modified non-self state at or downstream of node's input level (i.e. input-net
  // siblings or downstream fanout — EXCLUDING upstream input-net driver whose true RAT improves
  // through `node`'s own speedup!) either crosses from passing into failing, or degrades on an
  // equally/more-critical failing path by more than half our output pin gain (preventing net-negative moves
  // while still allowing valid size_up moves with tiny input-cap sibling delta << self speedup).
  int min_node_level = max_level_;
  for (int pin : node_pins_[node]) {
    for (int s : pin_states_[pin]) min_node_level = std::min(min_node_level, state_level_[s]);
  }
  const double max_allowed_sibling_harm = 0.5 * best_out_gain;
  for (const auto& [u, old_val] : undo_state_arr_) {
    if (pin_owner_[state_pin_[u]] == node) continue;
    if (state_level_[u] < min_node_level) continue;  // upstream driver of node's input net
    if (state_level_[u] < rat_valid_from_scaled_level_) return false;
    const double old_slk = calc_slk(u, old_val[0], old_val[1], state_rr_[u], state_fr_[u]);
    const double new_slk = calc_slk(u, state_ra_[u], state_fa_[u], state_rr_[u], state_fr_[u]);
    if (new_slk < setup_margin_ps && new_slk < old_slk - 1.0e-3) {
      const double harm = old_slk - new_slk;
      if (old_slk >= setup_margin_ps
          || (new_slk <= worst_improved_out_slk + 1.0e-3 && harm > max_allowed_sibling_harm)) {
        return false;
      }
    }
  }
  return true;
}

bool IncrementalSizingEngine::checkZeroLossFailingPinSpeedupReadOnly(
    int node, double setup_margin_ps, const detail::TrialWorkspace& ws) const
{
  if (!early_stop_.accept_zero_loss_failing_pin_speedup || smooth_aggregation_
      || !rat_initialized_ || edge_index_dirty_
      || !rat_dirty_seed_states_.empty() || !rat_dirty_endpoints_.empty()
      || node < 0 || node >= num_instances_) {
    return false;
  }
  std::vector<int> out_states;
  for (int aid : node_cell_arcs_[node]) {
    for (int s : cell_arc_dst_states_[aid]) out_states.push_back(s);
  }
  if (out_states.empty()) return false;
  std::sort(out_states.begin(), out_states.end());
  out_states.erase(std::unique(out_states.begin(), out_states.end()), out_states.end());

  const double inf = std::numeric_limits<double>::infinity();
  auto calc_slk = [&](int s, double ra, double fa, double rr, double fr) {
    const double sr = (state_valid_[s][0] && ra > kUnreachableAatGuard && rr < kUnconstrainedRatGuard)
                          ? (rr - ra) : inf;
    const double sf = (state_valid_[s][1] && fa > kUnreachableAatGuard && fr < kUnconstrainedRatGuard)
                          ? (fr - fa) : inf;
    return timing::hardMinimum(sr, sf);
  };

  bool any_failing_improved = false;
  double worst_improved_out_slk = inf;
  double best_out_gain = 0.0;
  for (int s : out_states) {
    if (state_level_[s] < rat_valid_from_scaled_level_) return false;
    const auto* ov = ws.findStateArr(s);
    const double old_ra = state_ra_[s], old_fa = state_fa_[s];
    const double new_ra = ov ? (*ov)[0] : old_ra;
    const double new_fa = ov ? (*ov)[1] : old_fa;
    const double old_slk = calc_slk(s, old_ra, old_fa, state_rr_[s], state_fr_[s]);
    const auto [post_rr, post_fr] = computePostMoveRequired2Hop(s, &ws);
    const double new_slk = calc_slk(s, new_ra, new_fa, post_rr, post_fr);
    if (old_slk < setup_margin_ps || new_slk < setup_margin_ps) {
      if (new_slk < old_slk - 1.0e-6) return false;
      if (old_slk < setup_margin_ps && new_slk > old_slk + 1.0e-3) {
        any_failing_improved = true;
        worst_improved_out_slk = timing::hardMinimum(worst_improved_out_slk, old_slk);
        best_out_gain = std::max(best_out_gain, new_slk - old_slk);
      }
    }
  }
  if (!any_failing_improved) return false;

  int min_node_level = max_level_;
  for (int pin : node_pins_[node]) {
    for (int s : pin_states_[pin]) min_node_level = std::min(min_node_level, state_level_[s]);
  }
  const double max_allowed_sibling_harm = 0.5 * best_out_gain;
  bool degraded_other = false;
  ws.state_arr_ov.forEach([&](int u, const std::array<double, 2>& new_val) {
    if (degraded_other || pin_owner_[state_pin_[u]] == node) return;
    if (state_level_[u] < min_node_level) return;  // upstream driver of node's input net
    if (state_level_[u] < rat_valid_from_scaled_level_) {
      degraded_other = true;
      return;
    }
    const double old_slk = calc_slk(u, state_ra_[u], state_fa_[u], state_rr_[u], state_fr_[u]);
    const double new_slk = calc_slk(u, new_val[0], new_val[1], state_rr_[u], state_fr_[u]);
    if (new_slk < setup_margin_ps && new_slk < old_slk - 1.0e-3) {
      const double harm = old_slk - new_slk;
      if (old_slk >= setup_margin_ps
          || (new_slk <= worst_improved_out_slk + 1.0e-3 && harm > max_allowed_sibling_harm)) {
        degraded_other = true;
      }
    }
  });
  return !degraded_other;
}

double IncrementalSizingEngine::RankingPolicy::movableNodeArea(int node, int cell) const
{
  if (node < 0 || node >= num_movable) return 0.0;
  double w = raw_policy->cell_width[cell] + 2.0 * padding_x;
  double h = raw_policy->cell_height[cell];
  if (raw_policy->inflated_mask[node]) {
    w = std::max(raw_policy->inflated_width[node], w);
    h = std::max(raw_policy->inflated_height[node], h);
  }
  return w * h;
}

double IncrementalSizingEngine::RankingPolicy::rawCellArea(int cell) const
{
  return (raw_policy->cell_width[cell] + 2.0 * padding_x) * raw_policy->cell_height[cell];
}

double IncrementalSizingEngine::RankingPolicy::computeLoss(
    double wns_ps, double tns_ps, double slew_ps, double cap_pf, double leak_mw) const
{
  const double timing_term = -(wns_coeff * wns_ps + tns_coeff * tns_ps) * timing_weight;
  const double slew_term = slew_ps * slew_weight;
  const double cap_term = (cap_pf * 1000.0) * cap_weight;
  const double leak_term = leak_mw * leakage_weight;
  return timing_term + slew_term + cap_term + leak_term;
}

IncrementalSizingEngine::RankingPolicy IncrementalSizingEngine::parseRankingPolicy(
    const EvalPolicy& policy, bool /*allow_expanded_pins*/) const
{
  RankingPolicy pol;
  pol.wns_coeff = policy.wns_coeff;
  pol.tns_coeff = policy.tns_coeff;
  pol.timing_weight = policy.timing_weight;
  pol.slew_weight = policy.slew_weight;
  pol.cap_weight = policy.cap_weight;
  pol.leakage_weight = policy.leakage_weight;
  pol.loss_tolerance = policy.loss_tolerance;
  require(std::isfinite(policy.setup_margin_ps) && policy.setup_margin_ps >= 0.0,
          "setup_margin_ps must be finite and nonnegative");
  pol.setup_margin_ps = policy.setup_margin_ps;
  pol.raw_policy = &policy;

  require(static_cast<int>(policy.cell_width.size()) == num_cells_
              && static_cast<int>(policy.cell_height.size()) == num_cells_
              && static_cast<int>(policy.cell_leakage.size()) == num_cells_,
          "cell physical table length mismatch");

  pol.padding_x = policy.padding_x;
  pol.num_movable = policy.num_movable_nodes;
  pol.virtual_area = policy.virtual_area;
  pol.capacity = policy.capacity;
  require(static_cast<int>(policy.inflated_mask.size()) == pol.num_movable
              && static_cast<int>(policy.inflated_width.size()) == pol.num_movable
              && static_cast<int>(policy.inflated_height.size()) == pol.num_movable,
          "inflated geometry length mismatch");
  return pol;
}

double IncrementalSizingEngine::pinSlewViolationPs(
    const std::vector<uint8_t>& slew_mask, int pin) const
{
  if (!slew_mask[pin]) return 0.0;
  const double lim = pin_values_[3][pin];
  if (!std::isfinite(lim) || !(lim > 0.0)) return 0.0;
  return std::max(0.0, std::max(pin_rs_[pin], pin_fs_[pin]) - lim);
}

double IncrementalSizingEngine::pinCapViolationPf(
    const std::vector<uint8_t>& cap_mask, int pin) const
{
  if (!cap_mask[pin]) return 0.0;
  const double lim = pin_values_[4][pin];
  if (!std::isfinite(lim) || !(lim > 0.0)) return 0.0;
  return std::max(0.0, std::max(pin_load_r_[pin], pin_load_f_[pin]) - lim);
}

std::pair<double, double> IncrementalSizingEngine::computeWnsTns(double setup_margin_ps) const
{
  double wns = 0.0, tns = 0.0;
  for (double s : endpoint_slacks_) {
    const double neg = timing::hardMinimum(s - setup_margin_ps, 0.0);
    wns = timing::hardMinimum(wns, neg);
    tns += neg;
  }
  return {wns, tns};
}

void IncrementalSizingEngine::EndpointMinHeap::siftUp(int pos)
{
  const int ep = heap_ep[pos];
  const double val = heap_val[pos];
  while (pos > 0) {
    const int parent = (pos - 1) >> 1;
    if (heap_val[parent] <= val) break;
    heap_ep[pos] = heap_ep[parent];
    heap_val[pos] = heap_val[parent];
    ep_pos[heap_ep[pos]] = pos;
    pos = parent;
  }
  heap_ep[pos] = ep;
  heap_val[pos] = val;
  ep_pos[ep] = pos;
}

void IncrementalSizingEngine::EndpointMinHeap::siftDown(int pos)
{
  const int n = static_cast<int>(heap_ep.size());
  const int ep = heap_ep[pos];
  const double val = heap_val[pos];
  while (true) {
    int left = (pos << 1) + 1;
    if (left >= n) break;
    int smallest = left;
    const int right = left + 1;
    if (right < n && heap_val[right] < heap_val[left]) smallest = right;
    if (val <= heap_val[smallest]) break;
    heap_ep[pos] = heap_ep[smallest];
    heap_val[pos] = heap_val[smallest];
    ep_pos[heap_ep[pos]] = pos;
    pos = smallest;
  }
  heap_ep[pos] = ep;
  heap_val[pos] = val;
  ep_pos[ep] = pos;
}

void IncrementalSizingEngine::EndpointMinHeap::build(
    const std::vector<double>& endpoint_slacks, double setup_margin_ps)
{
  const int n = static_cast<int>(endpoint_slacks.size());
  heap_ep.resize(n);
  heap_val.resize(n);
  ep_pos.resize(n);
  nan_count = 0;
  for (int e = 0; e < n; ++e) {
    const double neg = timing::hardMinimum(endpoint_slacks[e] - setup_margin_ps, 0.0);
    heap_ep[e] = e;
    ep_pos[e] = e;
    if (std::isnan(neg)) {
      ++nan_count;
      heap_val[e] = 0.0;
    } else {
      heap_val[e] = neg;
    }
  }
  for (int i = (n >> 1) - 1; i >= 0; --i) {
    siftDown(i);
  }
}

void IncrementalSizingEngine::EndpointMinHeap::update(int ep, double new_neg_slack)
{
  const int pos = ep_pos[ep];
  const double old_val = heap_val[pos];
  if (new_neg_slack == old_val) return;
  heap_val[pos] = new_neg_slack;
  if (new_neg_slack < old_val) siftUp(pos);
  else siftDown(pos);
}

void IncrementalSizingEngine::refreshWnsTnsStats(RankingEvalState& eval) const
{
  double wns = 0.0, tns_hi = 0.0, tns_lo = 0.0;
  const double margin = eval.setup_margin_ps;
  for (double s : endpoint_slacks_) {
    const double neg = timing::hardMinimum(s - margin, 0.0);
    wns = timing::hardMinimum(wns, neg);
    const double t = tns_hi + neg;
    if (std::abs(tns_hi) >= std::abs(neg)) {
      tns_lo += (tns_hi - t) + neg;
    } else {
      tns_lo += (neg - t) + tns_hi;
    }
    tns_hi = t;
  }
  eval.ep_heap.build(endpoint_slacks_, margin);
  if (eval.trial_moved_up_mask.size() != endpoint_slacks_.size()) {
    eval.trial_moved_up_mask.assign(endpoint_slacks_.size(), 0);
  }
  eval.cur_wns = wns;
  eval.tns_hi = tns_hi;
  eval.tns_lo = tns_lo;
  eval.cur_tns = tns_hi + tns_lo;
  eval.accepted_since_tns_sync = 0;
}

IncrementalSizingEngine::RankingEvalState IncrementalSizingEngine::initRankingEvalState(
    const RankingPolicy& pol,
    const EvalPolicy& policy,
    bool fill_new_pin_masks)
{
  if (fill_new_pin_masks) {
    require((static_cast<int>(policy.slew_pin_mask.size()) == initial_num_pins_
             || static_cast<int>(policy.slew_pin_mask.size()) == num_pins_)
                && policy.slew_pin_mask.size() == policy.cap_pin_mask.size(),
            "DRV pin mask length mismatch");
  } else {
    require(static_cast<int>(policy.slew_pin_mask.size()) == num_pins_
                && static_cast<int>(policy.cap_pin_mask.size()) == num_pins_,
            "DRV pin mask length mismatch");
  }

  RankingEvalState eval;
  eval.setup_margin_ps = pol.setup_margin_ps;
  const bool area_cache_hit =
      cached_area_valid_
      && static_cast<int>(cached_movable_node_area_.size()) == pol.num_movable
      && cached_area_padding_x_ == pol.padding_x
      && cached_inflated_mask_ == policy.inflated_mask
      && cached_inflated_width_ == policy.inflated_width
      && cached_inflated_height_ == policy.inflated_height;
  if (!area_cache_hit) {
    cached_area_padding_x_ = pol.padding_x;
    cached_inflated_mask_ = policy.inflated_mask;
    cached_inflated_width_ = policy.inflated_width;
    cached_inflated_height_ = policy.inflated_height;
    cached_movable_node_area_.assign(pol.num_movable, 0.0);
    double area_sum = 0.0;
    for (int node = 0; node < pol.num_movable && node < initial_num_instances_; ++node) {
      const int cell = inst_cell_id_[node];
      if (cell >= 0 && cell < num_cells_) {
        const double a = pol.movableNodeArea(node, cell);
        cached_movable_node_area_[node] = a;
        area_sum += a;
      }
    }
    cached_movable_area_sum_ = area_sum;
    cached_area_valid_ = true;
  }
  eval.current_area = pol.virtual_area + cached_movable_area_sum_;
  for (int node = initial_num_instances_; node < num_instances_; ++node) {
    const int cell = inst_cell_id_[node];
    if (cell >= 0 && cell < num_cells_) {
      eval.current_area += pol.rawCellArea(cell);
    }
  }

  eval.current_leakage = 0.0;
  if (pol.leakage_weight != 0.0) {
    for (int node = 0; node < num_instances_; ++node) {
      const int cell = inst_cell_id_[node];
      if (cell >= 0 && cell < num_cells_) {
        eval.current_leakage += std::max(0.0, pol.raw_policy->cell_leakage[cell]);
      }
    }
  }

  const std::size_t mask_prefix = policy.slew_pin_mask.size();
  const bool drv_cache_hit =
      cached_drv_valid_
      && cached_drv_rounds_since_sync_ < 16
      && static_cast<int>(cached_slew_viol_.size()) == num_pins_
      && static_cast<int>(cached_cap_viol_.size()) == num_pins_
      && cached_slew_mask_.size() == static_cast<std::size_t>(num_pins_)
      && cached_cap_mask_.size() == static_cast<std::size_t>(num_pins_)
      && (mask_prefix == 0
          || (std::memcmp(cached_slew_mask_.data(), policy.slew_pin_mask.data(), mask_prefix) == 0
              && std::memcmp(cached_cap_mask_.data(), policy.cap_pin_mask.data(), mask_prefix)
                     == 0));
  if (drv_cache_hit) {
    cached_drv_valid_ = false;
    eval.slew_mask = std::move(cached_slew_mask_);
    eval.cap_mask = std::move(cached_cap_mask_);
    eval.slew_viol = std::move(cached_slew_viol_);
    eval.cap_viol = std::move(cached_cap_viol_);
    eval.total_slew_ps = cached_total_slew_ps_;
    eval.total_cap_pf = cached_total_cap_pf_;
  } else {
    cached_drv_valid_ = false;
    cached_drv_rounds_since_sync_ = 0;
    eval.slew_mask = policy.slew_pin_mask;
    eval.cap_mask = policy.cap_pin_mask;
    if (fill_new_pin_masks && static_cast<int>(eval.slew_mask.size()) < num_pins_) {
      const int old_sz = static_cast<int>(eval.slew_mask.size());
      eval.slew_mask.resize(num_pins_, 1);
      eval.cap_mask.resize(num_pins_, 0);
      for (int p = old_sz; p < num_pins_; ++p) {
        eval.cap_mask[p] = (pin_values_[0][p] == 0.0) ? 1 : 0;
      }
    }
    eval.slew_viol.assign(num_pins_, 0.0);
    eval.cap_viol.assign(num_pins_, 0.0);
    eval.total_slew_ps = 0.0;
    eval.total_cap_pf = 0.0;
    for (int pin = 0; pin < num_pins_; ++pin) {
      eval.slew_viol[pin] = pinSlewViolationPs(eval.slew_mask, pin);
      eval.cap_viol[pin] = pinCapViolationPf(eval.cap_mask, pin);
      eval.total_slew_ps += eval.slew_viol[pin];
      eval.total_cap_pf += eval.cap_viol[pin];
    }
  }

  refreshWnsTnsStats(eval);
  const double wns = eval.cur_wns;
  const double tns = eval.cur_tns;
  eval.current_loss = pol.computeLoss(
      wns, tns, eval.total_slew_ps, eval.total_cap_pf, eval.current_leakage);
  eval.initial_loss = eval.current_loss;
  eval.initial_wns = wns;
  eval.initial_tns = tns;
  eval.initial_slew_ps = eval.total_slew_ps;
  eval.initial_cap_pf = eval.total_cap_pf;
  eval.initial_area = eval.current_area;
  return eval;
}

void IncrementalSizingEngine::saveRankingEvalCache(RankingEvalState&& eval)
{
  if (static_cast<int>(eval.slew_viol.size()) == num_pins_
      && static_cast<int>(eval.cap_viol.size()) == num_pins_
      && static_cast<int>(eval.slew_mask.size()) == num_pins_
      && static_cast<int>(eval.cap_mask.size()) == num_pins_) {
    cached_slew_mask_ = std::move(eval.slew_mask);
    cached_cap_mask_ = std::move(eval.cap_mask);
    cached_slew_viol_ = std::move(eval.slew_viol);
    cached_cap_viol_ = std::move(eval.cap_viol);
    cached_total_slew_ps_ = eval.total_slew_ps;
    cached_total_cap_pf_ = eval.total_cap_pf;
    ++cached_drv_rounds_since_sync_;
    cached_drv_valid_ = true;
  } else {
    cached_drv_valid_ = false;
  }
}

void IncrementalSizingEngine::updateCachedDrvForPins(const std::vector<int>& pins)
{
  if (!cached_drv_valid_ || pins.empty()) return;
  if (static_cast<int>(cached_slew_viol_.size()) != num_pins_
      || static_cast<int>(cached_cap_viol_.size()) != num_pins_) {
    cached_drv_valid_ = false;
    return;
  }
  if (static_cast<int>(drv_seen_scratch_.size()) < num_pins_) {
    drv_seen_scratch_.assign(num_pins_, 0);
  }
  for (int p : pins) {
    if (p < 0 || p >= num_pins_ || drv_seen_scratch_[p]) continue;
    drv_seen_scratch_[p] = 1;
    const double new_sv = pinSlewViolationPs(cached_slew_mask_, p);
    const double new_cv = pinCapViolationPf(cached_cap_mask_, p);
    cached_total_slew_ps_ += (new_sv - cached_slew_viol_[p]);
    cached_total_cap_pf_ += (new_cv - cached_cap_viol_[p]);
    cached_slew_viol_[p] = new_sv;
    cached_cap_viol_[p] = new_cv;
  }
  for (int p : pins) {
    if (p >= 0 && p < num_pins_) drv_seen_scratch_[p] = 0;
  }
  cached_total_slew_ps_ = std::max(0.0, cached_total_slew_ps_);
  cached_total_cap_pf_ = std::max(0.0, cached_total_cap_pf_);
}

bool IncrementalSizingEngine::evaluateTrialPropagationAndLoss(
    const RankingPolicy& pol,
    RankingEvalState& eval,
    double proposed_area,
    double delta_leakage,
    std::vector<int>& dirty_nets,
    std::vector<int>& changed_rc_pins,
    std::vector<int>& changed_slew_pins,
    std::vector<int>& seed_states,
    std::vector<int>& touched_endpoints,
    std::vector<int>& drv_pins,
    std::vector<uint8_t>& drv_seen,
    std::vector<std::tuple<int, double, double>>& drv_undo,
    int trial_node,
    bool* need_rat_refresh_retry)
{
  const std::size_t dn_sz = dirty_nets.size();
  if (dn_sz == 2) {
    if (dirty_nets[0] == dirty_nets[1]) dirty_nets.pop_back();
  } else if (dn_sz > 2) {
    std::sort(dirty_nets.begin(), dirty_nets.end());
    dirty_nets.erase(std::unique(dirty_nets.begin(), dirty_nets.end()), dirty_nets.end());
  }
  for (int net : dirty_nets) {
    recomputeNetRc(net, true, &changed_rc_pins);
  }
  auto mark_drv_pin = [&](int p) {
    if (!drv_seen[p]) {
      drv_seen[p] = 1;
      drv_pins.push_back(p);
    }
  };
  for (int pin : changed_rc_pins) {
    for (int s : pin_states_[pin]) seed_states.push_back(s);
    mark_drv_pin(pin);
  }

  propagateEvents(seed_states, &changed_slew_pins, &touched_endpoints, /*use_early_stop=*/true);
  for (int pin : changed_slew_pins) mark_drv_pin(pin);

  const std::size_t ep_undo_start = undo_endpoints_.size();
  double delta_tns = 0.0;
  double min_changed_neg = 0.0;
  bool saw_wns_move_up = false;
  bool any_neg_changed = false;
  bool saw_nan = std::isnan(eval.cur_wns) || std::isnan(eval.cur_tns) || eval.ep_heap.nan_count > 0;
  eval.trial_moved_up_eps.clear();
  for (int ep : touched_endpoints) {
    touched_endpoint_mask_[ep] = 0;
    const double old_slack = endpoint_slacks_[ep];
    const double new_slack = computeEndpointSlack(ep);
    if (bitsChanged(old_slack, new_slack)) {
      undo_endpoints_.emplace_back(ep, old_slack);
      endpoint_slacks_[ep] = new_slack;
      if (std::isnan(old_slack) || std::isnan(new_slack)) {
        saw_nan = true;
        continue;
      }
      const double old_neg = timing::hardMinimum(old_slack - eval.setup_margin_ps, 0.0);
      const double new_neg = timing::hardMinimum(new_slack - eval.setup_margin_ps, 0.0);
      if (bitsChanged(old_neg, new_neg)) {
        any_neg_changed = true;
        delta_tns += (new_neg - old_neg);
        min_changed_neg = timing::hardMinimum(min_changed_neg, new_neg);
        if (new_neg > old_neg) {
          eval.trial_moved_up_mask[ep] = 1;
          eval.trial_moved_up_eps.push_back(ep);
          if (old_neg == eval.cur_wns) saw_wns_move_up = true;
        }
      }
    }
  }

  double proposed_slew_ps = eval.total_slew_ps;
  double proposed_cap_pf = eval.total_cap_pf;
  for (int p : drv_pins) {
    drv_seen[p] = 0;
    const double old_sv = eval.slew_viol[p];
    const double old_cv = eval.cap_viol[p];
    const double new_sv = pinSlewViolationPs(eval.slew_mask, p);
    const double new_cv = pinCapViolationPf(eval.cap_mask, p);
    if (bitsChanged(old_sv, new_sv) || bitsChanged(old_cv, new_cv)) {
      drv_undo.emplace_back(p, old_sv, old_cv);
      eval.slew_viol[p] = new_sv;
      eval.cap_viol[p] = new_cv;
      proposed_slew_ps += (new_sv - old_sv);
      proposed_cap_pf += (new_cv - old_cv);
    }
  }
  proposed_slew_ps = std::max(0.0, proposed_slew_ps);
  proposed_cap_pf = std::max(0.0, proposed_cap_pf);
  const double proposed_leakage = eval.current_leakage + delta_leakage;

  double prop_wns = eval.cur_wns;
  double prop_tns = eval.cur_tns;
  bool used_full_scan = false;
  if (saw_nan) {
    std::tie(prop_wns, prop_tns) = computeWnsTns(eval.setup_margin_ps);
    used_full_scan = true;
  } else if (any_neg_changed) {
    const double t_sum = eval.tns_hi + delta_tns;
    const double t_lo = eval.tns_lo
        + (std::abs(eval.tns_hi) >= std::abs(delta_tns)
               ? (eval.tns_hi - t_sum) + delta_tns
               : (delta_tns - t_sum) + eval.tns_hi);
    prop_tns = t_sum + t_lo;
    if (min_changed_neg < eval.cur_wns) {
      prop_wns = min_changed_neg;
    } else if (!saw_wns_move_up) {
      prop_wns = eval.cur_wns;
    } else {
      double untouched_min = 0.0;
      if (!eval.ep_heap.empty()) {
        auto& peek = eval.heap_peek_scratch;
        peek.clear();
        auto peek_gt = [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
          return a.first > b.first;
        };
        const int hsz = static_cast<int>(eval.ep_heap.heap_ep.size());
        if (eval.ep_heap.heap_val[0] < min_changed_neg) {
          peek.emplace_back(eval.ep_heap.heap_val[0], 0);
        } else {
          untouched_min = min_changed_neg;
        }
        while (!peek.empty()) {
          std::pop_heap(peek.begin(), peek.end(), peek_gt);
          const auto [val, idx] = peek.back();
          peek.pop_back();
          if (val >= min_changed_neg) {
            untouched_min = min_changed_neg;
            break;
          }
          const int ep = eval.ep_heap.heap_ep[idx];
          if (!eval.trial_moved_up_mask[ep]) {
            untouched_min = val;
            break;
          }
          const int l = (idx << 1) + 1;
          const int r = l + 1;
          if (l < hsz && eval.ep_heap.heap_val[l] < min_changed_neg) {
            peek.emplace_back(eval.ep_heap.heap_val[l], l);
            std::push_heap(peek.begin(), peek.end(), peek_gt);
          }
          if (r < hsz && eval.ep_heap.heap_val[r] < min_changed_neg) {
            peek.emplace_back(eval.ep_heap.heap_val[r], r);
            std::push_heap(peek.begin(), peek.end(), peek_gt);
          }
        }
      }
      prop_wns = timing::hardMinimum(untouched_min, min_changed_neg);
    }
  }
  for (int ep : eval.trial_moved_up_eps) eval.trial_moved_up_mask[ep] = 0;
  eval.trial_moved_up_eps.clear();

  const double threshold = eval.current_loss - pol.loss_tolerance;
  double proposed_loss = pol.computeLoss(
      prop_wns, prop_tns, proposed_slew_ps, proposed_cap_pf, proposed_leakage);

  if (!used_full_scan && any_neg_changed && std::isfinite(proposed_loss)) {
    const double tns_err_bound =
        128.0 * std::numeric_limits<double>::epsilon()
        * (std::abs(eval.cur_tns) + std::abs(delta_tns) + 1.0)
        * std::abs(pol.tns_coeff * pol.timing_weight);
    if (std::abs(proposed_loss - threshold) <= tns_err_bound) {
      std::tie(prop_wns, prop_tns) = computeWnsTns(eval.setup_margin_ps);
      proposed_loss = pol.computeLoss(
          prop_wns, prop_tns, proposed_slew_ps, proposed_cap_pf, proposed_leakage);
      used_full_scan = true;
    }
  }

  bool accepted = std::isfinite(proposed_loss) && proposed_loss < threshold;
  if (!accepted && std::isfinite(proposed_loss) && proposed_loss <= threshold + 1.0e-12
      && trial_node >= 0 && early_stop_.accept_zero_loss_failing_pin_speedup && !smooth_aggregation_) {
    const int req_scaled = minLevelUnitForNode(trial_node) << 16;
    const bool rat_stale_for_node =
        !rat_initialized_ || edge_index_dirty_
        || !rat_dirty_seed_states_.empty() || !rat_dirty_endpoints_.empty()
        || (rat_has_pending_lower_levels_ && req_scaled < rat_valid_from_scaled_level_);
    if (rat_stale_for_node && need_rat_refresh_retry != nullptr) {
      *need_rat_refresh_retry = true;
    } else if (checkZeroLossFailingPinSpeedup(trial_node, eval.setup_margin_ps)) {
      accepted = true;
      ++prop_stats_.zero_loss_pin_speedup_accepts;
    }
  }
  if (accepted) {
    eval.total_slew_ps = proposed_slew_ps;
    eval.total_cap_pf = proposed_cap_pf;
    eval.current_leakage = proposed_leakage;
    eval.current_area = proposed_area;
    if (saw_nan || ++eval.accepted_since_tns_sync >= 4096) {
      refreshWnsTnsStats(eval);
    } else if (any_neg_changed) {
      for (std::size_t i = ep_undo_start; i < undo_endpoints_.size(); ++i) {
        const int ep = undo_endpoints_[i].first;
        const double new_neg = timing::hardMinimum(endpoint_slacks_[ep] - eval.setup_margin_ps, 0.0);
        eval.ep_heap.update(ep, new_neg);
      }
      eval.cur_wns = eval.ep_heap.empty() ? 0.0 : eval.ep_heap.minVal();
      const double t_sum = eval.tns_hi + delta_tns;
      if (std::abs(eval.tns_hi) >= std::abs(delta_tns)) {
        eval.tns_lo += (eval.tns_hi - t_sum) + delta_tns;
      } else {
        eval.tns_lo += (delta_tns - t_sum) + eval.tns_hi;
      }
      eval.tns_hi = t_sum;
      eval.cur_tns = eval.tns_hi + eval.tns_lo;
    }
    eval.current_loss = pol.computeLoss(
        eval.cur_wns, eval.cur_tns, eval.total_slew_ps, eval.total_cap_pf, eval.current_leakage);
    return true;
  }
  return false;
}

void IncrementalSizingEngine::restoreDrvUndo(
    RankingEvalState& eval,
    const std::vector<std::tuple<int, double, double>>& drv_undo)
{
  for (auto it = drv_undo.rbegin(); it != drv_undo.rend(); ++it) {
    const auto& [p, sv, cv] = *it;
    if (p < static_cast<int>(eval.slew_viol.size())) {
      eval.slew_viol[p] = sv;
      eval.cap_viol[p] = cv;
    }
  }
}

void IncrementalSizingEngine::cleanupTrialMasks(
    const std::vector<int>& drv_pins,
    std::vector<uint8_t>& drv_seen,
    const std::vector<int>& touched_endpoints)
{
  for (int p : drv_pins) {
    if (p < static_cast<int>(drv_seen.size())) drv_seen[p] = 0;
  }
  for (int ep : touched_endpoints) touched_endpoint_mask_[ep] = 0;
  for (const auto& item : event_heap_) {
    if (item.state >= 0 && item.state < static_cast<int>(dirty_state_mask_.size())) {
      dirty_state_mask_[item.state] = 0;
    }
  }
  event_heap_.clear();
  for (std::size_t w = 0; w < bucket_nonempty_words_.size(); ++w) {
    uint64_t word = bucket_nonempty_words_[w];
    bucket_nonempty_words_[w] = 0;
    while (word != 0) {
      const int bit = __builtin_ctzll(word);
      word &= (word - 1);
      const std::size_t b = (w << 6) | static_cast<std::size_t>(bit);
      if (b < level_buckets_.size()) {
        for (int s : level_buckets_[b]) {
          if (s >= 0 && s < static_cast<int>(dirty_state_mask_.size())) {
            dirty_state_mask_[s] = 0;
            if (s < static_cast<int>(dirty_dcalc_state_mask_.size())) dirty_dcalc_state_mask_[s] = 0;
          }
        }
        level_buckets_[b].clear();
      }
    }
  }
  for (int s : level_states_scratch_) {
    if (s >= 0 && s < static_cast<int>(dirty_state_mask_.size())) {
      dirty_state_mask_[s] = 0;
      if (s < static_cast<int>(dirty_dcalc_state_mask_.size())) dirty_dcalc_state_mask_[s] = 0;
    }
  }
  level_states_scratch_.clear();
  for (int g : level_groups_scratch_) {
    if (g >= 0 && g < static_cast<int>(dirty_group_mask_.size())) dirty_group_mask_[g] = 0;
  }
  level_groups_scratch_.clear();
}

IncrementalSizingEngine::EvalReportBase IncrementalSizingEngine::makeEvalReport(
    const RankingPolicy& pol,
    const RankingEvalState& eval,
    int input_count,
    int evaluated_count,
    int accepted_count,
    int rejected_area_count,
    int rejected_loss_count,
    const std::chrono::steady_clock::time_point& started) const
{
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
          .count();
  EvalReportBase result;
  result.status = "ok";
  result.input_count = input_count;
  result.evaluated_count = evaluated_count;
  result.accepted_count = accepted_count;
  result.rejected_area_count = rejected_area_count;
  result.rejected_loss_count = rejected_loss_count;
  result.initial_loss = eval.initial_loss;
  result.final_loss = eval.current_loss;
  result.initial_wns_ps = eval.initial_wns;
  result.final_wns_ps = eval.cur_wns;
  result.initial_tns_ps = eval.initial_tns;
  result.final_tns_ps = eval.cur_tns;
  result.initial_slew_violation_ps = eval.initial_slew_ps;
  result.final_slew_violation_ps = eval.total_slew_ps;
  result.initial_cap_violation_pf = eval.initial_cap_pf;
  result.final_cap_violation_pf = eval.total_cap_pf;
  result.initial_area = eval.initial_area;
  result.final_area = eval.current_area;
  result.capacity = pol.capacity;
  result.elapsed_ms = elapsed_ms;
  return result;
}

IncrementalSizingEngine::~IncrementalSizingEngine() = default;
IncrementalSizingEngine::IncrementalSizingEngine(IncrementalSizingEngine&&) noexcept = default;
IncrementalSizingEngine& IncrementalSizingEngine::operator=(IncrementalSizingEngine&&) noexcept = default;

std::vector<detail::TrialWorkspace>& IncrementalSizingEngine::acquireParallelWorkspaces(int num_threads)
{
  if (!parallel_workspaces_) {
    parallel_workspaces_ = std::make_unique<std::vector<detail::TrialWorkspace>>();
  }
  if (static_cast<int>(parallel_workspaces_->size()) < num_threads) {
    parallel_workspaces_->resize(static_cast<std::size_t>(num_threads));
  }
  return *parallel_workspaces_;
}

int IncrementalSizingEngine::resolveNumThreads(int requested)
{
#ifdef _OPENMP
  const int max_t = std::max(1, omp_get_max_threads());
  if (requested <= 0) return std::min(max_t, 32);
  return std::min(std::max(1, requested), max_t);
#else
  (void)requested;
  return 1;
#endif
}

std::vector<int> IncrementalSizingEngine::computeAffectedInstances(
    const std::vector<int>& changed_pins,
    const std::vector<int>& changed_states,
    const std::vector<int>& changed_rat_states,
    const std::vector<int>& changed_endpoints,
    bool wns_changed,
    double initial_wns,
    double final_wns,
    double setup_margin_ps)
{
  std::vector<uint8_t> visited_inst(static_cast<std::size_t>(num_instances_), 0);
  auto mark_inst = [&](int inst) {
    if (inst >= 0 && inst < num_instances_) visited_inst[static_cast<std::size_t>(inst)] = 1;
  };
  auto mark_state_inst = [&](int s) {
    if (s >= 0 && s < num_states_) {
      const int pin = state_pin_[s];
      if (pin >= 0 && pin < num_pins_) mark_inst(pin_owner_[pin]);
    }
  };

  // 1. Pins whose RC/slew/cell values changed + all pins sharing those nets.
  // Guard with visited_net so high-fanout nets with many changed pins are expanded
  // once in O(F) instead of O(K * F^2).
  std::vector<uint8_t> visited_net(static_cast<std::size_t>(num_nets_), 0);
  for (int p : changed_pins) {
    if (p < 0 || p >= num_pins_) continue;
    mark_inst(pin_owner_[p]);
    const int net = pin_net_[p];
    if (net >= 0 && net < num_nets_ && !visited_net[static_cast<std::size_t>(net)]) {
      visited_net[static_cast<std::size_t>(net)] = 1;
      for (int np : net_pins_[net]) mark_inst(pin_owner_[np]);
    }
  }
  // 2. Forward AAT/slew-changed states.
  for (int s : changed_states) mark_state_inst(s);

  // 3. Backward RAT-changed states (exact incremental RAT cone instead of blind full-chip BFS!).
  if (rat_initialized_) {
    for (int s : changed_rat_states) mark_state_inst(s);
    for (int ep : changed_endpoints) {
      if (ep >= 0 && ep < num_endpoints_) {
        const int pin = endpoint_pins_[ep];
        if (pin >= 0 && pin < num_pins_) mark_inst(pin_owner_[pin]);
      }
    }
    // 4. If WNS shifted, invalidate only pins on the near-WNS critical cone using exact internal pinSlack!
    if (wns_changed) {
      ensureRequiredsUpToDate();
      const double wns_cutoff = std::max(initial_wns, final_wns) + setup_margin_ps + 1.0;
      for (int s = 0; s < num_states_; ++s) {
        if (stateSlackUnchecked(s) <= wns_cutoff) {
          mark_state_inst(s);
        }
      }
    }
  } else {
    // Fallback conservative reverse BFS only if RAT is uninitialized.
    std::vector<uint8_t> visited_state(static_cast<std::size_t>(num_states_), 0);
    std::vector<int> rev_queue;
    auto push_rev_state = [&](int s) {
      if (s >= 0 && s < num_states_ && !visited_state[static_cast<std::size_t>(s)]) {
        visited_state[static_cast<std::size_t>(s)] = 1;
        rev_queue.push_back(s);
      }
    };
    for (int s : changed_states) push_rev_state(s);
    for (int ep : changed_endpoints) {
      if (ep < 0 || ep >= num_endpoints_) continue;
      if (sparse_mode_) {
        for (int id : endpoint_sparse_checks_[ep]) push_rev_state(sparse_checks_[id].state);
      } else {
        const int pin = endpoint_pins_[ep];
        if (pin >= 0 && pin < num_pins_) {
          for (int st : pin_states_[pin]) push_rev_state(st);
        }
      }
    }
    for (std::size_t head = 0; head < rev_queue.size(); ++head) {
      const int s = rev_queue[head];
      mark_state_inst(s);
      for (const auto& edge : state_in_edges_[s]) {
        if (edge.src_state >= 0) push_rev_state(edge.src_state);
      }
    }
  }

  std::vector<int> affected;
  affected.reserve(changed_states.size() + changed_rat_states.size() + 64);
  for (int inst = 0; inst < num_instances_; ++inst) {
    if (visited_inst[static_cast<std::size_t>(inst)]) affected.push_back(inst);
  }
  return affected;
}

void IncrementalSizingEngine::recomputeNetRcReadOnly(
    int net_id, detail::TrialWorkspace& ws) const
{
  if (net_id < 0 || net_id >= num_nets_) return;
  const auto& pins = net_pins_[net_id];
  if (pins.empty()) return;
  ++ws.prop_stats.rc_recomputes;
  const int tree_idx = rc_forest_.tree_by_net[net_id];

  auto get_pin_val = [&](int lane, int pin) -> double {
    if (const auto* ov = ws.pin_vals_ov.find(pin)) return (*ov)[lane];
    return pin_values_[lane][pin];
  };
  auto write_pin_rc = [&](int pin, double lr, double lf, double dr, double df,
                          double ir, double jf) {
    std::array<double, 6> prev;
    if (const auto* ov = ws.findPinRc(pin)) {
      prev = *ov;
    } else {
      prev = {pin_load_r_[pin], pin_load_f_[pin], pin_delay_r_[pin],
              pin_delay_f_[pin], pin_impulse_r_[pin], pin_impulse_f_[pin]};
    }
    const std::array<double, 6> next{lr, lf, dr, df, ir, jf};
    bool any_changed = false;
    for (int k = 0; k < 6; ++k) {
      if (bitsChanged(prev[k], next[k])) {
        any_changed = true;
        break;
      }
    }
    if (!any_changed) {
      ++ws.prop_stats.rc_early_stopped_pins;
      return;
    }
    ws.setPinRc(pin, next);
    ws.changed_rc_pins.push_back(pin);
  };

  if (tree_idx < 0 || tree_idx >= static_cast<int>(rc_forest_.net_topo.size())
      || rc_forest_.net_topo[tree_idx].empty()) {
    for (int pin : pins) {
      write_pin_rc(pin, get_pin_val(1, pin), get_pin_val(2, pin), 0.0, 0.0, 0.0, 0.0);
    }
    return;
  }

  const auto& topo = rc_forest_.net_topo[tree_idx];
  const int n_topo = static_cast<int>(topo.size());
  if (static_cast<int>(ws.rc_cap_r.size()) < n_topo) {
    ws.rc_cap_r.resize(static_cast<std::size_t>(n_topo));
    ws.rc_cap_f.resize(static_cast<std::size_t>(n_topo));
    ws.rc_load_r.resize(static_cast<std::size_t>(n_topo));
    ws.rc_load_f.resize(static_cast<std::size_t>(n_topo));
    ws.rc_delay_r.resize(static_cast<std::size_t>(n_topo));
    ws.rc_delay_f.resize(static_cast<std::size_t>(n_topo));
    ws.rc_ldelay_r.resize(static_cast<std::size_t>(n_topo));
    ws.rc_ldelay_f.resize(static_cast<std::size_t>(n_topo));
    ws.rc_beta_r.resize(static_cast<std::size_t>(n_topo));
    ws.rc_beta_f.resize(static_cast<std::size_t>(n_topo));
  }
  ws.rc_v_to_local.reset();
  for (int k = 0; k < n_topo; ++k) {
    const int v = topo[static_cast<std::size_t>(k)];
    ws.rc_v_to_local.set(v, k);
    const double wc = rc_forest_.wire_cap[v];
    ws.rc_cap_r[k] = wc;
    ws.rc_cap_f[k] = wc;
  }
  for (int pin : pins) {
    const int v = rc_forest_.pin_to_vertex[pin];
    if (v >= 0) {
      const int lk = ws.rc_v_to_local.findOrNeg1(v);
      if (lk >= 0) {
        ws.rc_cap_r[lk] += get_pin_val(1, pin);
        ws.rc_cap_f[lk] += get_pin_val(2, pin);
      }
    }
  }
  for (int k = n_topo - 1; k >= 0; --k) {
    const int v = topo[static_cast<std::size_t>(k)];
    double sr = ws.rc_cap_r[k];
    double sf = ws.rc_cap_f[k];
    for (int ch : rc_forest_.adj_children[v]) {
      const int lk = ws.rc_v_to_local.findOrNeg1(ch);
      if (lk >= 0) {
        sr += ws.rc_load_r[lk];
        sf += ws.rc_load_f[lk];
      }
    }
    ws.rc_load_r[k] = sr;
    ws.rc_load_f[k] = sf;
  }
  ws.rc_delay_r[0] = 0.0;
  ws.rc_delay_f[0] = 0.0;
  for (int k = 1; k < n_topo; ++k) {
    const int v = topo[static_cast<std::size_t>(k)];
    const int p = rc_forest_.parent[v];
    const double r = rc_forest_.incoming_resistance[v];
    double pd_r = 0.0, pd_f = 0.0;
    if (p >= 0 && p != v) {
      const int lp = ws.rc_v_to_local.findOrNeg1(p);
      if (lp >= 0) {
        pd_r = ws.rc_delay_r[lp];
        pd_f = ws.rc_delay_f[lp];
      }
    }
    ws.rc_delay_r[k] = pd_r + r * ws.rc_load_r[k];
    ws.rc_delay_f[k] = pd_f + r * ws.rc_load_f[k];
  }
  for (int k = n_topo - 1; k >= 0; --k) {
    const int v = topo[static_cast<std::size_t>(k)];
    double sr = ws.rc_cap_r[k] * ws.rc_delay_r[k];
    double sf = ws.rc_cap_f[k] * ws.rc_delay_f[k];
    for (int ch : rc_forest_.adj_children[v]) {
      const int lk = ws.rc_v_to_local.findOrNeg1(ch);
      if (lk >= 0) {
        sr += ws.rc_ldelay_r[lk];
        sf += ws.rc_ldelay_f[lk];
      }
    }
    ws.rc_ldelay_r[k] = sr;
    ws.rc_ldelay_f[k] = sf;
  }
  ws.rc_beta_r[0] = 0.0;
  ws.rc_beta_f[0] = 0.0;
  for (int k = 1; k < n_topo; ++k) {
    const int v = topo[static_cast<std::size_t>(k)];
    const int p = rc_forest_.parent[v];
    const double r = rc_forest_.incoming_resistance[v];
    double pb_r = 0.0, pb_f = 0.0;
    if (p >= 0 && p != v) {
      const int lp = ws.rc_v_to_local.findOrNeg1(p);
      if (lp >= 0) {
        pb_r = ws.rc_beta_r[lp];
        pb_f = ws.rc_beta_f[lp];
      }
    }
    ws.rc_beta_r[k] = pb_r + r * ws.rc_ldelay_r[k];
    ws.rc_beta_f[k] = pb_f + r * ws.rc_ldelay_f[k];
  }
  for (int pin : pins) {
    const int v = rc_forest_.pin_to_vertex[pin];
    if (v >= 0) {
      const int lk = ws.rc_v_to_local.findOrNeg1(v);
      if (lk >= 0) {
        const double dr = ws.rc_delay_r[lk];
        const double df = ws.rc_delay_f[lk];
        write_pin_rc(pin, ws.rc_load_r[lk], ws.rc_load_f[lk], dr, df,
                     std::max(0.0, 2.0 * ws.rc_beta_r[lk] - dr * dr),
                     std::max(0.0, 2.0 * ws.rc_beta_f[lk] - df * df));
      }
    } else {
      write_pin_rc(pin, get_pin_val(1, pin), get_pin_val(2, pin), 0.0, 0.0, 0.0, 0.0);
    }
  }
}

std::pair<double, double> IncrementalSizingEngine::sourceSlewForEdgeReadOnly(
    int src_state, int dst_level, const detail::TrialWorkspace& ws) const
{
  const int g = state_slew_group_[src_state];
  if (group_causal_[g]) {
    if (const auto* ov = ws.findGroupSlew(g)) return {(*ov)[0], (*ov)[1]};
    return {group_rs_[g], group_fs_[g]};
  }
  double rs = 0.0, fs = 0.0;
  for (int u : group_states_[g]) {
    if (state_level_[u] < dst_level) {
      if (const auto* ov = ws.findStateSlew(u)) {
        timing::hardMaximum(rs, (*ov)[0]);
        timing::hardMaximum(fs, (*ov)[1]);
      } else {
        timing::hardMaximum(rs, state_local_rs_[u]);
        timing::hardMaximum(fs, state_local_fs_[u]);
      }
    }
  }
  return {rs, fs};
}

void IncrementalSizingEngine::evaluateVirtualBufferStatesReadOnly(
    detail::TrialWorkspace& ws) const
{
  auto& vb = ws.vbuf;
  if (!vb.active || vb.evaluated) return;
  vb.evaluated = true;

  const double unreachable = -2e8;
  const auto rd = luts_[0].view(), fd = luts_[1].view();
  const auto rt = luts_[2].view(), ft = luts_[3].view();

  struct InStateVal {
    int st_u = -1;
    double ra = -2e8;
    double fa = -2e8;
    std::array<uint8_t, 2> up_valid{0, 0};
    int src_type = 1;
  };
  std::vector<InStateVal> in_vals;
  in_vals.reserve(vb.upstream_states.size());

  double sg_in_rs = 0.0, sg_in_fs = 0.0;
  for (int st_u : vb.upstream_states) {
    double u_ra = state_ra_[st_u], u_fa = state_fa_[st_u];
    if (const auto* ov = ws.findStateArr(st_u)) {
      u_ra = (*ov)[0];
      u_fa = (*ov)[1];
    }
    const auto [in_rs, in_fs] = sourceSlewForEdgeReadOnly(st_u, vb.max_drv_level + 1, ws);
    const auto up_valid = state_valid_[st_u];
    const int src_type = state_source_type_[st_u];
    const int in_mask =
        !sparse_mode_
            ? 9
            : ((src_type == 0) ? 0
                               : ((up_valid[0] ? 1 : 0) | (up_valid[1] ? 8 : 0)));
    double raw[4];
    netForwardValue<double>(
        u_ra, u_fa, in_rs, in_fs,
        vb.pin_in_rc[2], vb.pin_in_rc[3], vb.pin_in_rc[4], vb.pin_in_rc[5],
        raw, slew_epsilon_);
    double ra = raw[0] + raw[2] * vb.in_adj[0];
    double fa = raw[1] + raw[3] * vb.in_adj[1];
    const double rs = raw[2] * vb.in_adj[2];
    const double fs = raw[3] * vb.in_adj[3];
    const bool ok_r = up_valid[0] && ((in_mask & 1) != 0);
    const bool ok_f = up_valid[1] && ((in_mask & 8) != 0);
    if (!ok_r) ra = unreachable;
    if (!ok_f) fa = unreachable;
    if (smooth_aggregation_) {
      const double c_ra[1] = {ra};
      const double c_fa[1] = {fa};
      ra = smoothMergeValues(unreachable, c_ra, 1, aggregation_tau_ps_);
      fa = smoothMergeValues(unreachable, c_fa, 1, aggregation_tau_ps_);
    } else {
      timing::hardMaximum(ra, unreachable);
      timing::hardMaximum(fa, unreachable);
    }
    timing::hardMaximum(sg_in_rs, rs);
    timing::hardMaximum(sg_in_fs, fs);
    in_vals.push_back({st_u, ra, fa, up_valid, src_type});
  }
  vb.in_pin_rs = sg_in_rs;
  vb.in_pin_fs = sg_in_fs;

  double sg_out_rs = 0.0, sg_out_fs = 0.0;
  for (const auto& iv : in_vals) {
    if (sparse_mode_ && iv.src_type == 0) {
      double lrs = 0.0, lfs = 0.0;
      for (std::size_t ai = 0; ai < vb.buf_luts.size(); ++ai) {
        if (vb.arc_legals[ai] == 0) continue;
        const int lut = vb.buf_luts[ai];
        double v[4] = {unreachable, unreachable, 0.0, 0.0};
        const double in_ra[1] = {iv.ra}, in_fa[1] = {iv.fa};
        const double in_rs_a[1] = {sg_in_rs}, in_fs_a[1] = {sg_in_fs};
        cellValueRow4AtLoad<double>(
            0, 0, lut, lib_arc_sigs_[lut][2], 1, in_ra, in_fa, in_rs_a, in_fs_a,
            vb.pin_out_rc[0], vb.pin_out_rc[1], rd, fd, rt, ft,
            v, pairwise_smooth_, pairwise_alpha_, vb.arc_legals[ai]);
        timing::hardMaximum(lrs, v[2]);
        timing::hardMaximum(lfs, v[3]);
      }
      timing::hardMaximum(sg_out_rs, lrs);
      timing::hardMaximum(sg_out_fs, lfs);
      vb.drv_to_out.set(iv.st_u, {unreachable, unreachable, {0, 0}, true});
    } else if (!sparse_mode_) {
      double new_ra = unreachable, new_fa = unreachable;
      double lrs = 0.0, lfs = 0.0;
      ws.smooth_ra_scratch.clear();
      ws.smooth_fa_scratch.clear();
      for (std::size_t ai = 0; ai < vb.buf_luts.size(); ++ai) {
        const int lut = vb.buf_luts[ai];
        double v[4] = {unreachable, unreachable, 0.0, 0.0};
        const double in_ra[1] = {iv.ra}, in_fa[1] = {iv.fa};
        const double in_rs_a[1] = {sg_in_rs}, in_fs_a[1] = {sg_in_fs};
        cellValueRow4AtLoad<double>(
            0, 0, lut, lib_arc_sigs_[lut][2], 1, in_ra, in_fa, in_rs_a, in_fs_a,
            vb.pin_out_rc[0], vb.pin_out_rc[1], rd, fd, rt, ft,
            v, pairwise_smooth_, pairwise_alpha_, 15);
        if (smooth_aggregation_) {
          ws.smooth_ra_scratch.push_back(v[0]);
          ws.smooth_fa_scratch.push_back(v[1]);
        } else {
          timing::hardMaximum(new_ra, v[0]);
          timing::hardMaximum(new_fa, v[1]);
        }
        timing::hardMaximum(lrs, v[2]);
        timing::hardMaximum(lfs, v[3]);
      }
      if (smooth_aggregation_ && !ws.smooth_ra_scratch.empty()) {
        new_ra = smoothMergeValues(unreachable, ws.smooth_ra_scratch.data(),
                                   ws.smooth_ra_scratch.size(), aggregation_tau_ps_);
        new_fa = smoothMergeValues(unreachable, ws.smooth_fa_scratch.data(),
                                   ws.smooth_fa_scratch.size(), aggregation_tau_ps_);
      }
      timing::hardMaximum(sg_out_rs, lrs);
      timing::hardMaximum(sg_out_fs, lfs);
      vb.drv_to_out.set(iv.st_u, {new_ra, new_fa, {1, 1}, true});
    } else {
      int combined_legal = 0;
      for (int l : vb.arc_legals) combined_legal |= l;
      const uint8_t out_r = static_cast<uint8_t>(
          (iv.up_valid[0] && (combined_legal & 1) != 0)
          || (iv.up_valid[1] && (combined_legal & 4) != 0));
      const uint8_t out_f = static_cast<uint8_t>(
          (iv.up_valid[0] && (combined_legal & 2) != 0)
          || (iv.up_valid[1] && (combined_legal & 8) != 0));
      if (!out_r && !out_f) continue;
      const std::array<uint8_t, 2> out_valid{out_r, out_f};
      double new_ra = unreachable, new_fa = unreachable;
      double lrs = 0.0, lfs = 0.0;
      ws.smooth_ra_scratch.clear();
      ws.smooth_fa_scratch.clear();
      for (std::size_t ai = 0; ai < vb.buf_luts.size(); ++ai) {
        int cmask = 0;
        for (int ie = 0; ie < 2; ++ie) {
          if (!iv.up_valid[ie]) continue;
          for (int oe = 0; oe < 2; ++oe) {
            const int bit = 1 << (2 * ie + oe);
            if ((vb.arc_legals[ai] & bit) && out_valid[oe]) cmask |= bit;
          }
        }
        if (cmask == 0) continue;
        const int lut = vb.buf_luts[ai];
        double v[4] = {unreachable, unreachable, 0.0, 0.0};
        const double in_ra[1] = {iv.ra}, in_fa[1] = {iv.fa};
        const double in_rs_a[1] = {sg_in_rs}, in_fs_a[1] = {sg_in_fs};
        cellValueRow4AtLoad<double>(
            0, 0, lut, lib_arc_sigs_[lut][2], 1, in_ra, in_fa, in_rs_a, in_fs_a,
            vb.pin_out_rc[0], vb.pin_out_rc[1], rd, fd, rt, ft,
            v, pairwise_smooth_, pairwise_alpha_, cmask);
        const bool ok_r = out_valid[0] && ((cmask & 5) != 0);
        const bool ok_f = out_valid[1] && ((cmask & 10) != 0);
        if (!ok_r) v[0] = unreachable;
        if (!ok_f) v[1] = unreachable;
        if (smooth_aggregation_) {
          ws.smooth_ra_scratch.push_back(v[0]);
          ws.smooth_fa_scratch.push_back(v[1]);
        } else {
          timing::hardMaximum(new_ra, v[0]);
          timing::hardMaximum(new_fa, v[1]);
        }
        timing::hardMaximum(lrs, v[2]);
        timing::hardMaximum(lfs, v[3]);
      }
      if (smooth_aggregation_ && !ws.smooth_ra_scratch.empty()) {
        new_ra = smoothMergeValues(unreachable, ws.smooth_ra_scratch.data(),
                                   ws.smooth_ra_scratch.size(), aggregation_tau_ps_);
        new_fa = smoothMergeValues(unreachable, ws.smooth_fa_scratch.data(),
                                   ws.smooth_fa_scratch.size(), aggregation_tau_ps_);
      }
      timing::hardMaximum(sg_out_rs, lrs);
      timing::hardMaximum(sg_out_fs, lfs);
      vb.drv_to_out.set(iv.st_u, {new_ra, new_fa, out_valid, true});
    }
  }
  vb.out_group_rs = sg_out_rs;
  vb.out_group_fs = sg_out_fs;
  vb.out_pin_rs = sg_out_rs;
  vb.out_pin_fs = sg_out_fs;
}

bool IncrementalSizingEngine::recomputeStateReadOnly(
    int state_id, detail::TrialWorkspace& ws, bool do_dcalc, bool* local_slew_changed,
    bool use_early_stop) const
{
  ++ws.prop_stats.state_recomputes;
  const int dst_level = state_level_[state_id];
  const int out_pin = state_pin_[state_id];
  const double init_ra = state_seed_[state_id][0] ? state_reference_[state_id][0] : kUnreachableAat;
  const double init_fa = state_seed_[state_id][1] ? state_reference_[state_id][1] : kUnreachableAat;
  double new_ra = init_ra;
  double new_fa = init_fa;
  const auto& in_edges = state_in_edges_[state_id];
  const bool fast_single_edge_smooth = smooth_aggregation_ && in_edges.size() == 1;
  if (smooth_aggregation_ && !fast_single_edge_smooth) {
    ws.smooth_ra_scratch.clear();
    ws.smooth_fa_scratch.clear();
  }

  const bool is_vbuf_moved_sink =
      ws.vbuf.active && ws.vbuf.moved_sink_pin_set.contains(out_pin);
  bool slew_changed = false;

  if (!do_dcalc && !is_vbuf_moved_sink) {
    // Fast arrival-only path: ZERO LUT queries, ZERO sqrt, read cached edge_delays_ / ws.edge_delay_ov!
    ++ws.prop_stats.arr_only_state_recomputes;
    for (const auto& edge : in_edges) {
      if (edge.kind == IncomingEdge::Kind::kSlewOnlyCell) continue;
      const int eid = edge.flat_edge_id;
      const auto* cd_ov = ws.findEdgeDelay(eid);
      const detail::CachedEdgeDelay& cd =
          cd_ov ? *cd_ov : edge_delays_[static_cast<std::size_t>(eid)];
      double sra = kUnreachableAat, sfa = kUnreachableAat;
      if (edge.src_state >= 0) {
        if (const auto* ov = ws.findStateArr(edge.src_state)) {
          sra = (*ov)[0];
          sfa = (*ov)[1];
        } else {
          sra = state_ra_[edge.src_state];
          sfa = state_fa_[edge.src_state];
        }
      }
      double era = kUnreachableAat, efa = kUnreachableAat;
      applyEdgeDelayToArrival(
          edge.kind == IncomingEdge::Kind::kClk2q, cd, sra, sfa, era, efa,
          pairwise_smooth_, pairwise_alpha_);
      if (fast_single_edge_smooth) {
        new_ra = smoothMergeValues(init_ra, &era, 1, aggregation_tau_ps_);
        new_fa = smoothMergeValues(init_fa, &efa, 1, aggregation_tau_ps_);
      } else if (smooth_aggregation_) {
        ws.smooth_ra_scratch.push_back(era);
        ws.smooth_fa_scratch.push_back(efa);
      } else {
        timing::hardMaximum(new_ra, era);
        timing::hardMaximum(new_fa, efa);
      }
    }
  } else {
    ++ws.prop_stats.dcalc_state_recomputes;
    double new_rs = state_seed_[state_id][0] ? state_reference_[state_id][2] : 0.0;
    double new_fs = state_seed_[state_id][1] ? state_reference_[state_id][3] : 0.0;
    double out_load_r = pin_load_r_[out_pin], out_load_f = pin_load_f_[out_pin];
    double out_delay_r = pin_delay_r_[out_pin], out_delay_f = pin_delay_f_[out_pin];
    double out_imp_r = pin_impulse_r_[out_pin], out_imp_f = pin_impulse_f_[out_pin];
    if (const auto* ov = ws.findPinRc(out_pin)) {
      out_load_r = (*ov)[0]; out_load_f = (*ov)[1];
      out_delay_r = (*ov)[2]; out_delay_f = (*ov)[3];
      out_imp_r = (*ov)[4]; out_imp_f = (*ov)[5];
    }

    for (const auto& edge : in_edges) {
      if (edge.kind == IncomingEdge::Kind::kNet && is_vbuf_moved_sink
          && state_pin_[edge.src_state] == ws.vbuf.drv_pin) {
        const auto* vo = ws.vbuf.drv_to_out.find(edge.src_state);
        if (vo == nullptr || !vo->present) continue;
        int new_mask = edge.mask;
        if (sparse_mode_ && edge.mask != 0) {
          const int avail = (vo->valid[0] ? 1 : 0) | (vo->valid[1] ? 8 : 0);
          new_mask = edge.mask & avail;
          if (new_mask == 0) continue;
        }
        const std::array<double, 4> adj =
            (out_pin >= initial_num_pins_) ? std::array<double, 4>{0.0, 0.0, 1.0, 1.0} : edge.net_adj;
        double raw[4];
        netForwardValue<double>(
            vo->ra, vo->fa, ws.vbuf.out_group_rs, ws.vbuf.out_group_fs,
            out_delay_r, out_delay_f, out_imp_r, out_imp_f,
            raw, slew_epsilon_);
        double era = raw[0] + raw[2] * adj[0];
        double efa = raw[1] + raw[3] * adj[1];
        const bool ok_r = state_valid_[state_id][0] && ((new_mask & 1) != 0);
        const bool ok_f = state_valid_[state_id][1] && ((new_mask & 8) != 0);
        if (!ok_r) era = kUnreachableAat;
        if (!ok_f) efa = kUnreachableAat;
        if (fast_single_edge_smooth) {
          new_ra = smoothMergeValues(init_ra, &era, 1, aggregation_tau_ps_);
          new_fa = smoothMergeValues(init_fa, &efa, 1, aggregation_tau_ps_);
        } else if (smooth_aggregation_) {
          ws.smooth_ra_scratch.push_back(era);
          ws.smooth_fa_scratch.push_back(efa);
        } else {
          timing::hardMaximum(new_ra, era);
          timing::hardMaximum(new_fa, efa);
        }
        timing::hardMaximum(new_rs, raw[2] * adj[2]);
        timing::hardMaximum(new_fs, raw[3] * adj[3]);
        continue;
      }

      double in_rs = 0.0, in_fs = 0.0;
      if (edge.src_state >= 0) {
        std::tie(in_rs, in_fs) = sourceSlewForEdgeReadOnly(edge.src_state, dst_level, ws);
      }
      const ArcRow* arc_ptr =
          (edge.arc_row >= 0) ? ws.cell_arc_ov.find(edge.arc_row) : nullptr;
      const detail::CachedEdgeDelay next = computeSingleEdgeDelayAndSlew(
          state_id, edge, out_load_r, out_load_f, out_delay_r, out_delay_f,
          out_imp_r, out_imp_f, in_rs, in_fs, arc_ptr);
      const int eid = edge.flat_edge_id;
      const auto* prev_ov = ws.findEdgeDelay(eid);
      const detail::CachedEdgeDelay& prev =
          prev_ov ? *prev_ov : edge_delays_[static_cast<std::size_t>(eid)];
      if (edgeDelayBitsChanged(prev, next)) {
        ws.setEdgeDelay(eid, next);
      }
      if (edge.kind != IncomingEdge::Kind::kSlewOnlyCell) {
        double sra = kUnreachableAat, sfa = kUnreachableAat;
        if (edge.src_state >= 0) {
          if (const auto* ov = ws.findStateArr(edge.src_state)) {
            sra = (*ov)[0];
            sfa = (*ov)[1];
          } else {
            sra = state_ra_[edge.src_state];
            sfa = state_fa_[edge.src_state];
          }
        }
        double era = kUnreachableAat, efa = kUnreachableAat;
        applyEdgeDelayToArrival(
            edge.kind == IncomingEdge::Kind::kClk2q, next, sra, sfa, era, efa,
            pairwise_smooth_, pairwise_alpha_);
        if (fast_single_edge_smooth) {
          new_ra = smoothMergeValues(init_ra, &era, 1, aggregation_tau_ps_);
          new_fa = smoothMergeValues(init_fa, &efa, 1, aggregation_tau_ps_);
        } else if (smooth_aggregation_) {
          ws.smooth_ra_scratch.push_back(era);
          ws.smooth_fa_scratch.push_back(efa);
        } else {
          timing::hardMaximum(new_ra, era);
          timing::hardMaximum(new_fa, efa);
        }
      }
      timing::hardMaximum(new_rs, next.rs);
      timing::hardMaximum(new_fs, next.fs);
    }

    double cur_rs = state_local_rs_[state_id], cur_fs = state_local_fs_[state_id];
    if (const auto* ov = ws.findStateSlew(state_id)) {
      cur_rs = (*ov)[0]; cur_fs = (*ov)[1];
    }
    if (bitsChanged(cur_rs, new_rs) || bitsChanged(cur_fs, new_fs)) {
      ws.setStateSlew(state_id, {new_rs, new_fs});
      slew_changed = true;
    }
  }

  if (smooth_aggregation_ && !fast_single_edge_smooth && !ws.smooth_ra_scratch.empty()) {
    new_ra = smoothMergeValues(
        init_ra, ws.smooth_ra_scratch.data(), ws.smooth_ra_scratch.size(), aggregation_tau_ps_);
    new_fa = smoothMergeValues(
        init_fa, ws.smooth_fa_scratch.data(), ws.smooth_fa_scratch.size(), aggregation_tau_ps_);
  }

  const double arr_abs = use_early_stop
      ? (smooth_aggregation_ ? std::max(1.0e-4, early_stop_.absolute_arrival_eps_ps)
                             : early_stop_.absolute_arrival_eps_ps)
      : 0.0;
  const double arr_rel = use_early_stop ? early_stop_.relative_arrival_tolerance : 0.0;

  double cur_ra = state_ra_[state_id], cur_fa = state_fa_[state_id];
  if (const auto* ov = ws.findStateArr(state_id)) {
    cur_ra = (*ov)[0]; cur_fa = (*ov)[1];
  }
  const bool arr_bits = bitsChanged(cur_ra, new_ra) || bitsChanged(cur_fa, new_fa);
  const bool arr_sig = arr_bits
      && (valueChanged(cur_ra, new_ra, arr_abs, arr_rel)
          || valueChanged(cur_fa, new_fa, arr_abs, arr_rel));
  if (arr_bits) ws.setStateArr(state_id, {new_ra, new_fa});
  if (!arr_sig && !slew_changed) {
    ++ws.prop_stats.state_early_stopped;
  }
  if (local_slew_changed != nullptr) *local_slew_changed = slew_changed;
  return arr_sig;
}

bool IncrementalSizingEngine::recomputeSlewGroupReadOnly(
    int group_id, detail::TrialWorkspace& ws) const
{
  ++ws.prop_stats.slew_group_recomputes;
  const auto& gstates = group_states_[group_id];
  double new_rs = 0.0, new_fs = 0.0;
  if (gstates.size() == 1) {
    const int u = gstates[0];
    if (const auto* ov = ws.findStateSlew(u)) {
      new_rs = (*ov)[0]; new_fs = (*ov)[1];
    } else {
      new_rs = state_local_rs_[u]; new_fs = state_local_fs_[u];
    }
  } else {
    for (int u : gstates) {
      if (const auto* ov = ws.findStateSlew(u)) {
        timing::hardMaximum(new_rs, (*ov)[0]);
        timing::hardMaximum(new_fs, (*ov)[1]);
      } else {
        timing::hardMaximum(new_rs, state_local_rs_[u]);
        timing::hardMaximum(new_fs, state_local_fs_[u]);
      }
    }
  }
  double cur_rs = group_rs_[group_id], cur_fs = group_fs_[group_id];
  if (const auto* ov = ws.findGroupSlew(group_id)) {
    cur_rs = (*ov)[0]; cur_fs = (*ov)[1];
  }
  if (!bitsChanged(cur_rs, new_rs) && !bitsChanged(cur_fs, new_fs)) {
    ++ws.prop_stats.slew_group_early_stopped;
    return false;
  }
  const double slew_abs = early_stop_.absolute_slew_eps_ps;
  const double slew_rel = early_stop_.relative_slew_tolerance;
  const bool grp_sig =
      valueChanged(cur_rs, new_rs, slew_abs, slew_rel)
      || valueChanged(cur_fs, new_fs, slew_abs, slew_rel);

  // OpenSTA semantics: always write exact group slew & physical pin slew (DRV exact!),
  // and return grp_sig to gate downstream fanout delay-calc enqueueing.
  ws.setGroupSlew(group_id, {new_rs, new_fs});

  auto update_pin_slew = [&](int pin) {
    const auto& pstates = pin_states_[pin];
    double prs = new_rs, pfs = new_fs;
    if (pstates.size() > 1) {
      prs = 0.0;
      pfs = 0.0;
      for (int s : pstates) {
        const int g = state_slew_group_[s];
        if (const auto* ov = ws.findGroupSlew(g)) {
          timing::hardMaximum(prs, (*ov)[0]);
          timing::hardMaximum(pfs, (*ov)[1]);
        } else {
          timing::hardMaximum(prs, group_rs_[g]);
          timing::hardMaximum(pfs, group_fs_[g]);
        }
      }
    }
    double cprs = pin_rs_[pin], cpfs = pin_fs_[pin];
    if (const auto* ov = ws.findPinSlew(pin)) {
      cprs = (*ov)[0]; cpfs = (*ov)[1];
    }
    if (bitsChanged(cprs, prs) || bitsChanged(cpfs, pfs)) {
      ws.setPinSlew(pin, {prs, pfs});
      ws.changed_slew_pins.push_back(pin);
    }
  };

  if (gstates.size() == 1) {
    update_pin_slew(state_pin_[gstates[0]]);
  } else {
    int last_pin = -1;
    for (int u : gstates) {
      const int pin = state_pin_[u];
      if (pin == last_pin) continue;
      last_pin = pin;
      update_pin_slew(pin);
    }
  }
  if (!grp_sig) {
    ++ws.prop_stats.slew_group_early_stopped;
  }
  return grp_sig;
}

double IncrementalSizingEngine::computeEndpointSlackReadOnly(
    int endpoint_idx, detail::TrialWorkspace& ws) const
{
  auto get_state_arr = [&](int st, int trans) -> double {
    if (const auto* ov = ws.findStateArr(st)) return (*ov)[trans];
    return trans == 0 ? state_ra_[st] : state_fa_[st];
  };
  auto get_group_slew = [&](int g, int trans) -> double {
    if (const auto* ov = ws.findGroupSlew(g)) return (*ov)[trans];
    return trans == 0 ? group_rs_[g] : group_fs_[g];
  };
  if (sparse_mode_) {
    const auto& rows = endpoint_sparse_checks_[endpoint_idx];
    const auto r_check = luts_[4].view();
    const auto f_check = luts_[5].view();
    if (!smooth_aggregation_) {
      double max_viol = -2e8;
      for (int id : rows) {
        const auto& c = sparse_checks_[id];
        double lut_val = 0.0;
        if (c.check_arc_row >= 0) {
          const ArcRow* arc_ptr = ws.check_arc_ov.find(c.check_arc_row);
          const int64_t lut_row = arc_ptr ? (*arc_ptr)[3] : check_arcs_[c.check_arc_row][3];
          const int g = state_slew_group_[c.state];
          const double data_slew = get_group_slew(g, c.transition);
          lut_val = timingLutQueryValue(
              c.transition == 0 ? r_check : f_check,
              lut_row, c.clock_slew, data_slew);
        }
        const double req = c.rule_offset + c.rule_sign * lut_val;
        const double arr = get_state_arr(c.state, c.transition);
        timing::hardMaximum(max_viol, -(req - arr));
      }
      return -max_viol;
    }
    double max_viol = -std::numeric_limits<double>::infinity();
    ws.smooth_ep_scratch.resize(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& c = sparse_checks_[rows[i]];
      double lut_val = 0.0;
      if (c.check_arc_row >= 0) {
        const ArcRow* arc_ptr = ws.check_arc_ov.find(c.check_arc_row);
        const int64_t lut_row = arc_ptr ? (*arc_ptr)[3] : check_arcs_[c.check_arc_row][3];
        const int g = state_slew_group_[c.state];
        const double data_slew = get_group_slew(g, c.transition);
        lut_val = timingLutQueryValue(
            c.transition == 0 ? r_check : f_check,
            lut_row, c.clock_slew, data_slew);
      }
      const double req = c.rule_offset + c.rule_sign * lut_val;
      const double arr = get_state_arr(c.state, c.transition);
      const double ns = -(req - arr);
      ws.smooth_ep_scratch[i] = ns;
      max_viol = std::isnan(max_viol) ? max_viol : (std::isnan(ns) ? ns : std::max(max_viol, ns));
    }
    if (!std::isfinite(max_viol)) return -max_viol;
    if (rows.size() == 1 && aggregation_tau_ps_ > 0.0) return -(max_viol + 0.0);
    double total = 0.0;
    if (aggregation_tau_ps_ > 0.0) {
      const double underflow_cutoff = -40.0 * aggregation_tau_ps_;
      const double inv_tau = 1.0 / aggregation_tau_ps_;
      for (double ns : ws.smooth_ep_scratch) {
        const double d = ns - max_viol;
        if (d == 0.0) total += 1.0;
        else if (d > underflow_cutoff) total += std::exp(d * inv_tau);
      }
      if (total == 1.0) return -max_viol;
    } else {
      for (double ns : ws.smooth_ep_scratch) total += std::exp((ns - max_viol) / aggregation_tau_ps_);
    }
    return -(max_viol + aggregation_tau_ps_ * std::log(std::max(total, 1.0e-30)));
  }

  // Schema 2 flat endpoint reduction.
  const int pin = endpoint_pins_[endpoint_idx];
  double prs = pin_rs_[pin], pfs = pin_fs_[pin];
  if (const auto* ov = ws.findPinSlew(pin)) { prs = (*ov)[0]; pfs = (*ov)[1]; }
  double rr = flat_endpoint_rRAT_[pin];
  double fr = flat_endpoint_fRAT_[pin];
  const double seed_rr = rr, seed_fr = fr;
  const auto rd = luts_[0].view(), fd = luts_[1].view();
  for (int srow : endpoint_setup_rows_[endpoint_idx]) {
    const ArcRow* arc_ptr = ws.setup_arc_ov.find(srow);
    ArcRow local_arc = arc_ptr ? *arc_ptr : setup_arcs_[srow];
    const int64_t orig_dst = local_arc[1];
    local_arc[1] = 0;
    const double prs_arr[1] = {prs}, pfs_arr[1] = {pfs};
    const auto cand = timing::setupRatRow<double>(
        local_arc.data(), seed_rr, seed_fr,
        clock_rtran_.data(), clock_ftran_.data(),
        prs_arr, pfs_arr, rd, fd, pairwise_smooth_, pairwise_alpha_);
    (void)orig_dst;
    if (setup_valid_[srow][0]) rr = timing::hardMinimum(rr, cand.first);
    if (setup_valid_[srow][1]) fr = timing::hardMinimum(fr, cand.second);
  }
  const auto& rec_rows = endpoint_recovery_rows_[endpoint_idx];
  if (!rec_rows.empty()) {
    const auto rc_lut = luts_[4].view(), fc_lut = luts_[5].view();
    bool touched_r = false, touched_f = false;
    const double base_rr = rr, base_fr = fr;
    for (int rrow : rec_rows) {
      const int crow = recovery_check_rows_[rrow];
      const ArcRow* arc_ptr = ws.check_arc_ov.find(crow);
      const int64_t lrow = arc_ptr ? (*arc_ptr)[3] : check_arcs_[crow][3];
      const double ref_r = recovery_uses_live_slew_ ? prs : recovery_ref_rtran_[rrow];
      const double ref_f = recovery_uses_live_slew_ ? pfs : recovery_ref_ftran_[rrow];
      const double cap_r = recovery_rat_is_capture_deadline_
                               ? 0.0
                               : timingLutQuery(rc_lut, lrow, recovery_clock_rtran_[rrow], ref_r).value;
      const double cap_f = recovery_rat_is_capture_deadline_
                               ? 0.0
                               : timingLutQuery(fc_lut, lrow, recovery_clock_ftran_[rrow], ref_f).value;
      const double anc_r = recovery_rat_is_capture_deadline_ ? recovery_deadline_r_[pin] : base_rr;
      const double anc_f = recovery_rat_is_capture_deadline_ ? recovery_deadline_f_[pin] : base_fr;
      const double live_r = timingLutQuery(rc_lut, lrow, recovery_clock_rtran_[rrow], prs).value;
      const double live_f = timingLutQuery(fc_lut, lrow, recovery_clock_ftran_[rrow], pfs).value;
      if (recovery_valid_[rrow][0]) {
        const double cand = anc_r + cap_r - live_r;
        if (!touched_r && !(recovery_rat_is_capture_deadline_ && recovery_keep_setup_[pin][0])) {
          rr = cand; touched_r = true;
        } else {
          rr = timing::hardMinimum(rr, cand);
        }
      }
      if (recovery_valid_[rrow][1]) {
        const double cand = anc_f + cap_f - live_f;
        if (!touched_f && !(recovery_rat_is_capture_deadline_ && recovery_keep_setup_[pin][1])) {
          fr = cand; touched_f = true;
        } else {
          fr = timing::hardMinimum(fr, cand);
        }
      }
    }
  }
  const double inf = std::numeric_limits<double>::infinity();
  return timing::hardMinimum(
      flat_endpoint_valid_[pin][0] ? rr - get_state_arr(pin, 0) : inf,
      flat_endpoint_valid_[pin][1] ? fr - get_state_arr(pin, 1) : inf);
}

void IncrementalSizingEngine::propagateEventsReadOnly(
    detail::TrialWorkspace& ws, double setup_margin_ps) const
{
  if (ws.seed_states.empty() && !ws.vbuf.active) return;
  constexpr int kLevelShift = 16;
  const std::size_t num_words = ws.bucket_nonempty_words.size();
  std::size_t min_word = num_words;

  auto mark_endpoint = [&](int ep) {
    if (ws.markEndpointTouched(ep)) ws.touched_endpoints.push_back(ep);
  };
  auto enqueue_bucket = [&](int s, bool need_dcalc) {
    if (need_dcalc) {
      ws.markStateDcalc(s);
      if (state_level_[s] > ws.max_dcalc_level) ws.max_dcalc_level = state_level_[s];
    }
    if (ws.markStateDirty(s)) {
      const int b = std::max(0, state_level_[s] >> kLevelShift);
      ws.level_buckets[static_cast<std::size_t>(b)].push_back(s);
      const std::size_t w = static_cast<std::size_t>(b) >> 6;
      ws.bucket_nonempty_words[w] |= (1ULL << (b & 63));
      if (w < min_word) min_word = w;
    }
  };

  for (int s : ws.seed_states) enqueue_bucket(s, /*need_dcalc=*/true);
  if (ws.vbuf.active) {
    for (int s : ws.vbuf.moved_sink_states) enqueue_bucket(s, /*need_dcalc=*/true);
  }

  const bool can_rat_prune =
      early_stop_.enable_rat_slack_pruning
      && !smooth_aggregation_
      && rat_initialized_
      && !edge_index_dirty_
      && rat_dirty_seed_states_.empty()
      && rat_dirty_endpoints_.empty()
      && !ws.vbuf.active;
  const bool is_exact_tol =
      (early_stop_.relative_arc_delay_tolerance <= 0.0
       && early_stop_.absolute_arc_delay_eps_ps <= 0.0
       && early_stop_.relative_slew_tolerance <= 0.0
       && early_stop_.absolute_slew_eps_ps <= 0.0
       && early_stop_.relative_arrival_tolerance <= 0.0
       && early_stop_.absolute_arrival_eps_ps <= 0.0);
  // In exact mode (tol=0), state_rr_/fr_ have 0.0 ps drift -> 1e-6 ps guard is exact.
  // In tolerance mode, use a conservative 1.0 ps guard (>50x observed ~0.018 ps RAT drift)
  // so near-zero-slack failing endpoints can never be falsely pruned.
  const double rat_prune_guard = is_exact_tol ? 1.0e-6 : 1.0;

  while (min_word < num_words) {
    uint64_t word = ws.bucket_nonempty_words[min_word];
    if (word == 0) {
      ++min_word;
      continue;
    }
    const int bit = __builtin_ctzll(word);
    const int cur_bucket = static_cast<int>((min_word << 6) | static_cast<std::size_t>(bit));
    ws.bucket_nonempty_words[min_word] = word & (word - 1);

    auto& bucket_vec = ws.level_buckets[static_cast<std::size_t>(cur_bucket)];
    while (!bucket_vec.empty()) {
      int cur_level = state_level_[bucket_vec[0]];
      bool uniform = true;
      for (std::size_t i = 1; i < bucket_vec.size(); ++i) {
        const int lv = state_level_[bucket_vec[i]];
        if (lv != cur_level) {
          uniform = false;
          if (lv < cur_level) cur_level = lv;
        }
      }
      if (ws.vbuf.active && !ws.vbuf.evaluated && cur_level > ws.vbuf.max_drv_level) {
        evaluateVirtualBufferStatesReadOnly(ws);
      }

      if (uniform) {
        ws.level_states_scratch.swap(bucket_vec);
        bucket_vec.clear();
      } else {
        ws.level_states_scratch.clear();
        std::size_t write_pos = 0;
        for (std::size_t i = 0; i < bucket_vec.size(); ++i) {
          const int s = bucket_vec[i];
          if (state_level_[s] == cur_level) {
            ws.level_states_scratch.push_back(s);
          } else {
            bucket_vec[write_pos++] = s;
          }
        }
        bucket_vec.resize(write_pos);
      }

      ws.level_groups_scratch.clear();
      for (int s : ws.level_states_scratch) {
        ws.clearStateDirty(s);
        const bool do_dcalc = ws.isStateDcalc(s);
        ws.clearStateDcalc(s);
        bool local_slew_changed = false;
        const bool arr_changed =
            recomputeStateReadOnly(s, ws, do_dcalc, &local_slew_changed, /*use_early_stop=*/true);
        if (arr_changed) {
          bool pruned_by_rat = false;
          // Exact Zero-TNS-Impact RAT Pruning Theorem:
          // Once cur_level > ws.max_dcalc_level, all downstream edge delays are 100% invariant.
          // If both old and new arrival stay strictly below (state_rr/fr - setup_margin_ps),
          // no reachable endpoint can have its negative slack altered!
          if (can_rat_prune && !do_dcalc && cur_level > ws.max_dcalc_level
              && cur_level >= rat_valid_from_scaled_level_
              && state_endpoint_indices_[s].empty()) {
            const auto* ov = ws.findStateArr(s);
            const double new_ra = ov ? (*ov)[0] : state_ra_[s];
            const double new_fa = ov ? (*ov)[1] : state_fa_[s];
            const double old_ra = state_ra_[s];
            const double old_fa = state_fa_[s];
            const bool r_ch = bitsChanged(old_ra, new_ra);
            const bool f_ch = bitsChanged(old_fa, new_fa);
            const double rr_lim = state_rr_[s] - setup_margin_ps - rat_prune_guard;
            const double fr_lim = state_fr_[s] - setup_margin_ps - rat_prune_guard;
            // Unconstrained transitions (>= kUnconstrainedRatGuard) reach no setup endpoint -> always safe to prune!
            const bool r_safe = !r_ch
                || (state_rr_[s] >= kUnconstrainedRatGuard)
                || (old_ra < rr_lim && new_ra < rr_lim);
            const bool f_safe = !f_ch
                || (state_fr_[s] >= kUnconstrainedRatGuard)
                || (old_fa < fr_lim && new_fa < fr_lim);
            if (r_safe && f_safe) {
              pruned_by_rat = true;
              ws.rat_pruned_any = true;
              ++ws.prop_stats.rat_pruned_states;
            }
          }
          if (!pruned_by_rat) {
            for (int dst : state_out_states_[s]) enqueue_bucket(dst, /*need_dcalc=*/false);
            for (int ep : state_endpoint_indices_[s]) mark_endpoint(ep);
          }
        }
        if (local_slew_changed) {
          const int g = state_slew_group_[s];
          if (ws.markGroupDirty(g)) ws.level_groups_scratch.push_back(g);
        }
      }
      for (int g : ws.level_groups_scratch) {
        ws.clearGroupDirty(g);
        const bool group_slew_changed = recomputeSlewGroupReadOnly(g, ws);
        if (group_slew_changed || !group_causal_[g]) {
          for (int dst : group_out_states_[g]) {
            if (state_level_[dst] > cur_level) enqueue_bucket(dst, /*need_dcalc=*/true);
          }
        }
        if (group_slew_changed) {
          for (int ep : group_endpoint_indices_[g]) mark_endpoint(ep);
        }
      }
      if (bucket_vec.empty()) {
        ws.bucket_nonempty_words[min_word] &= ~(1ULL << (cur_bucket & 63));
      }
    }
  }
  if (ws.vbuf.active && !ws.vbuf.evaluated) {
    evaluateVirtualBufferStatesReadOnly(ws);
  }
}

detail::ReadOnlyTrialResult IncrementalSizingEngine::evaluateTrialPropagationAndLossReadOnly(
    const RankingPolicy& pol,
    const RankingEvalState& eval,
    double delta_leakage,
    detail::TrialWorkspace& ws) const
{
  detail::ReadOnlyTrialResult res;
  const std::size_t dn_sz = ws.dirty_nets.size();
  if (dn_sz == 2) {
    if (ws.dirty_nets[0] == ws.dirty_nets[1]) ws.dirty_nets.pop_back();
  } else if (dn_sz > 2) {
    std::sort(ws.dirty_nets.begin(), ws.dirty_nets.end());
    ws.dirty_nets.erase(std::unique(ws.dirty_nets.begin(), ws.dirty_nets.end()), ws.dirty_nets.end());
  }
  for (int net : ws.dirty_nets) {
    recomputeNetRcReadOnly(net, ws);
  }
  auto mark_drv_pin = [&](int p) {
    if (ws.markDrvPin(p)) ws.drv_pins.push_back(p);
  };
  for (int pin : ws.changed_rc_pins) {
    for (int s : pin_states_[pin]) ws.seed_states.push_back(s);
    mark_drv_pin(pin);
  }

  propagateEventsReadOnly(ws, eval.setup_margin_ps);
  for (int pin : ws.changed_slew_pins) mark_drv_pin(pin);

  double delta_tns = 0.0;
  double min_changed_neg = 0.0;
  bool saw_wns_move_up = false;
  bool any_neg_changed = false;
  bool saw_nan = std::isnan(eval.cur_wns) || std::isnan(eval.cur_tns) || eval.ep_heap.nan_count > 0;
  for (int ep : ws.touched_endpoints) {
    const double old_slack = endpoint_slacks_[ep];
    const double new_slack = computeEndpointSlackReadOnly(ep, ws);
    if (bitsChanged(old_slack, new_slack)) {
      ws.ep_new_slacks.emplace_back(ep, new_slack);
      if (std::isnan(old_slack) || std::isnan(new_slack)) {
        saw_nan = true;
        continue;
      }
      const double old_neg = timing::hardMinimum(old_slack - eval.setup_margin_ps, 0.0);
      const double new_neg = timing::hardMinimum(new_slack - eval.setup_margin_ps, 0.0);
      if (bitsChanged(old_neg, new_neg)) {
        any_neg_changed = true;
        delta_tns += (new_neg - old_neg);
        min_changed_neg = timing::hardMinimum(min_changed_neg, new_neg);
        if (new_neg > old_neg) {
          ws.markEndpointMovedUp(ep);
          if (old_neg == eval.cur_wns) saw_wns_move_up = true;
        }
      }
    }
  }
  if (saw_nan) {
    res.valid = false;
    return res;
  }

  double proposed_slew_ps = eval.total_slew_ps;
  double proposed_cap_pf = eval.total_cap_pf;
  for (int p : ws.drv_pins) {
    const double old_sv = eval.slew_viol[p];
    const double old_cv = eval.cap_viol[p];
    double new_sv = 0.0;
    if (eval.slew_mask[p]) {
      const auto* pv = ws.pin_vals_ov.find(p);
      const double lim = pv ? (*pv)[3] : pin_values_[3][p];
      if (std::isfinite(lim) && lim > 0.0) {
        const auto* ps = ws.findPinSlew(p);
        const double prs = ps ? (*ps)[0] : pin_rs_[p];
        const double pfs = ps ? (*ps)[1] : pin_fs_[p];
        new_sv = std::max(0.0, std::max(prs, pfs) - lim);
      }
    }
    double new_cv = 0.0;
    if (eval.cap_mask[p]) {
      const auto* pv = ws.pin_vals_ov.find(p);
      const double lim = pv ? (*pv)[4] : pin_values_[4][p];
      if (std::isfinite(lim) && lim > 0.0) {
        const auto* prc = ws.findPinRc(p);
        const double lr = prc ? (*prc)[0] : pin_load_r_[p];
        const double lf = prc ? (*prc)[1] : pin_load_f_[p];
        new_cv = std::max(0.0, std::max(lr, lf) - lim);
      }
    }
    if (bitsChanged(old_sv, new_sv) || bitsChanged(old_cv, new_cv)) {
      ws.drv_new_viols.emplace_back(p, new_sv, new_cv);
      proposed_slew_ps += (new_sv - old_sv);
      proposed_cap_pf += (new_cv - old_cv);
    }
  }
  if (ws.vbuf.active) {
    auto add_vpin_drv = [&](const std::array<double, 5>& pvals,
                            const std::array<double, 6>& prc,
                            double prs, double pfs) {
      const double slim = pvals[3];
      if (std::isfinite(slim) && slim > 0.0) {
        proposed_slew_ps += std::max(0.0, std::max(prs, pfs) - slim);
      }
      if (pvals[0] == 0.0) {
        const double clim = pvals[4];
        if (std::isfinite(clim) && clim > 0.0) {
          proposed_cap_pf += std::max(0.0, std::max(prc[0], prc[1]) - clim);
        }
      }
    };
    add_vpin_drv(ws.vbuf.pin_in_vals, ws.vbuf.pin_in_rc, ws.vbuf.in_pin_rs, ws.vbuf.in_pin_fs);
    add_vpin_drv(ws.vbuf.pin_out_vals, ws.vbuf.pin_out_rc, ws.vbuf.out_pin_rs, ws.vbuf.out_pin_fs);
  }
  proposed_slew_ps = std::max(0.0, proposed_slew_ps);
  proposed_cap_pf = std::max(0.0, proposed_cap_pf);
  const double proposed_leakage = eval.current_leakage + delta_leakage;

  double prop_wns = eval.cur_wns;
  double prop_tns = eval.cur_tns;
  if (any_neg_changed) {
    const double t_sum = eval.tns_hi + delta_tns;
    const double t_lo = eval.tns_lo
        + (std::abs(eval.tns_hi) >= std::abs(delta_tns)
               ? (eval.tns_hi - t_sum) + delta_tns
               : (delta_tns - t_sum) + eval.tns_hi);
    prop_tns = t_sum + t_lo;
    if (min_changed_neg < eval.cur_wns) {
      prop_wns = min_changed_neg;
    } else if (!saw_wns_move_up) {
      prop_wns = eval.cur_wns;
    } else {
      double untouched_min = 0.0;
      if (!eval.ep_heap.empty()) {
        auto& peek = ws.heap_peek_scratch;
        peek.clear();
        auto peek_gt = [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
          return a.first > b.first;
        };
        const int hsz = static_cast<int>(eval.ep_heap.heap_ep.size());
        if (eval.ep_heap.heap_val[0] < min_changed_neg) {
          peek.emplace_back(eval.ep_heap.heap_val[0], 0);
        } else {
          untouched_min = min_changed_neg;
        }
        while (!peek.empty()) {
          std::pop_heap(peek.begin(), peek.end(), peek_gt);
          const auto [val, idx] = peek.back();
          peek.pop_back();
          if (val >= min_changed_neg) {
            untouched_min = min_changed_neg;
            break;
          }
          const int ep = eval.ep_heap.heap_ep[idx];
          if (!ws.isEndpointMovedUp(ep)) {
            untouched_min = val;
            break;
          }
          const int l = (idx << 1) + 1;
          const int r = l + 1;
          if (l < hsz && eval.ep_heap.heap_val[l] < min_changed_neg) {
            peek.emplace_back(eval.ep_heap.heap_val[l], l);
            std::push_heap(peek.begin(), peek.end(), peek_gt);
          }
          if (r < hsz && eval.ep_heap.heap_val[r] < min_changed_neg) {
            peek.emplace_back(eval.ep_heap.heap_val[r], r);
            std::push_heap(peek.begin(), peek.end(), peek_gt);
          }
        }
      }
      prop_wns = timing::hardMinimum(untouched_min, min_changed_neg);
    }
  }

  const double threshold = eval.current_loss - pol.loss_tolerance;
  const double proposed_loss = pol.computeLoss(
      prop_wns, prop_tns, proposed_slew_ps, proposed_cap_pf, proposed_leakage);

  if (any_neg_changed && std::isfinite(proposed_loss)) {
    const double tns_err_bound =
        128.0 * std::numeric_limits<double>::epsilon()
        * (std::abs(eval.cur_tns) + std::abs(delta_tns) + 1.0)
        * std::abs(pol.tns_coeff * pol.timing_weight);
    if (std::abs(proposed_loss - threshold) <= tns_err_bound) {
      res.valid = false;
      return res;
    }
  }

  res.valid = true;
  res.accepted = std::isfinite(proposed_loss) && proposed_loss < threshold;
  res.accepted_via_rat_tiebreak = false;
  if (!res.accepted && std::isfinite(proposed_loss) && proposed_loss <= threshold + 1.0e-12
      && ws.trial_node >= 0
      && checkZeroLossFailingPinSpeedupReadOnly(ws.trial_node, eval.setup_margin_ps, ws)) {
    res.accepted = true;
    res.accepted_via_rat_tiebreak = true;
  }
  res.rat_pruned_any = ws.rat_pruned_any;
  res.any_neg_changed = any_neg_changed;
  res.delta_tns = delta_tns;
  res.delta_wns = prop_wns - eval.cur_wns;
  res.delta_loss = proposed_loss - eval.current_loss;
  res.proposed_loss = proposed_loss;
  res.proposed_slew_ps = proposed_slew_ps;
  res.proposed_cap_pf = proposed_cap_pf;
  res.proposed_leakage = proposed_leakage;
  return res;
}

detail::ReadOnlyTrialResult IncrementalSizingEngine::evaluateSizingCandidateReadOnly(
    int node, int target, const RankingPolicy& pol, const RankingEvalState& eval,
    detail::TrialWorkspace& ws) const
{
  detail::ReadOnlyTrialResult res;
  if (node < 0 || node >= num_instances_ || target < 0 || target >= num_cells_) {
    res.valid = false;
    return res;
  }
  const int prev = inst_cell_id_[node];
  if (prev == target) {
    res.valid = true;
    res.noop = true;
    return res;
  }
  const double old_node_area =
      (node < pol.num_movable && node < initial_num_instances_)
          ? cached_movable_node_area_[node]
          : (node >= initial_num_instances_ ? pol.rawCellArea(prev) : 0.0);
  const double new_node_area =
      (node < pol.num_movable && node < initial_num_instances_)
          ? pol.movableNodeArea(node, target)
          : (node >= initial_num_instances_ ? pol.rawCellArea(target) : 0.0);
  const double proposed_area = eval.current_area + (new_node_area - old_node_area);
  if (proposed_area > pol.capacity) {
    res.valid = true;
    res.rejected_area = true;
    return res;
  }

  const int req_buckets = std::max(1, (max_level_ >> 16) + 1);
  ws.resetForTrial(num_pins_, num_states_, num_slew_groups_,
                   num_endpoints_, rc_forest_.vertex_count, req_buckets, total_edges_);
  ws.trial_node = node;

  const int64_t cell_base = cell_arc_start_[target];
  int last_src_cell = -1;
  const std::vector<int>* cached_map = nullptr;
  int64_t cached_src_begin = 0;
  auto lookup_map = [&](int src_cell) -> const std::vector<int>* {
    const uint64_t key =
        (static_cast<uint64_t>(static_cast<uint32_t>(src_cell)) << 32)
        | static_cast<uint64_t>(static_cast<uint32_t>(target));
    auto it = arc_transition_cache_.find(key);
    return it == arc_transition_cache_.end() ? nullptr : &it->second;
  };
  auto remap_row = [&](ArcRow row, int offset_col, bool& ok) -> ArcRow {
    const int src_cell = static_cast<int>(row[2]);
    int lut = static_cast<int>(row[3]);
    if (src_cell != target) {
      if (src_cell != last_src_cell) {
        cached_map = lookup_map(src_cell);
        cached_src_begin = cell_arc_start_[src_cell];
        last_src_cell = src_cell;
      }
      if (cached_map == nullptr) { ok = false; return row; }
      const int64_t local_idx = static_cast<int64_t>(lut) - cached_src_begin;
      if (local_idx < 0 || static_cast<std::size_t>(local_idx) >= cached_map->size()) {
        ok = false; return row;
      }
      lut = (*cached_map)[static_cast<std::size_t>(local_idx)];
      if (lut < 0) { ok = false; return row; }
    }
    row[2] = target;
    row[3] = lut;
    row[4] = lib_arc_sigs_[lut][2];
    row[5] = lib_arc_sigs_[lut][3];
    row[offset_col] = lut - cell_base;
    return row;
  };

  bool ok = true;
  for (int id : node_cell_arcs_[node]) {
    ArcRow row = remap_row(cell_arcs_[id], 6, ok);
    if (!ok) { res.valid = false; return res; }
    ws.cell_arc_ov.set(id, row);
    for (int s : cell_arc_dst_states_[id]) ws.seed_states.push_back(s);
  }
  for (int id : node_setup_arcs_[node]) {
    ArcRow row = remap_row(setup_arcs_[id], 7, ok);
    if (!ok) { res.valid = false; return res; }
    ws.setup_arc_ov.set(id, row);
    for (int ep : setup_arc_endpoints_[id]) {
      if (ws.markEndpointTouched(ep)) ws.touched_endpoints.push_back(ep);
    }
  }
  for (int id : node_check_arcs_[node]) {
    ArcRow row = remap_row(check_arcs_[id], 7, ok);
    if (!ok) { res.valid = false; return res; }
    ws.check_arc_ov.set(id, row);
    for (int ep : check_arc_endpoints_[id]) {
      if (ws.markEndpointTouched(ep)) ws.touched_endpoints.push_back(ep);
    }
  }

  for (int pin : node_pins_[node]) {
    std::array<double, 5> new_v;
    const int64_t lib_pin = cell_pin_start_[target] + pin_lib_offset_[pin];
    for (int lane = 0; lane < 5; ++lane) {
      const double old_val = pin_values_[lane][pin];
      const double val = lib_pin_values_[lane][lib_pin];
      if (lane < 3 && bitsChanged(old_val, val) && pin_net_[pin] >= 0) {
        ws.dirty_nets.push_back(pin_net_[pin]);
      }
      new_v[lane] = val;
    }
    ws.pin_vals_ov.set(pin, new_v);
    if (ws.markDrvPin(pin)) ws.drv_pins.push_back(pin);
  }

  const double delta_leakage =
      (pol.leakage_weight != 0.0)
          ? std::max(0.0, pol.raw_policy->cell_leakage[target])
                - std::max(0.0, pol.raw_policy->cell_leakage[prev])
          : 0.0;

  auto out = evaluateTrialPropagationAndLossReadOnly(pol, eval, delta_leakage, ws);
  out.proposed_area = proposed_area;
  out.old_node_area = old_node_area;
  out.new_node_area = new_node_area;
  return out;
}

std::vector<IncrementalSizingEngine::SingleProbeResult>
IncrementalSizingEngine::probeSingleCandidates(
    const std::vector<int>& instance_ids,
    const std::vector<int>& target_cell_ids,
    const EvalPolicy& policy)
{
  require(instance_ids.size() == target_cell_ids.size(),
          "probeSingleCandidates: lengths must match");
  const RankingPolicy pol = parseRankingPolicy(policy, /*allow_expanded_pins=*/false);
  RankingEvalState eval = initRankingEvalState(pol, policy, /*fill_new_pin_masks=*/false);
  detail::TrialWorkspace ws;
  const int init_buckets = std::max(1, (max_level_ >> 16) + 1);
  ws.ensureCapacities(num_pins_, num_states_, num_slew_groups_,
                      num_endpoints_, rc_forest_.vertex_count, init_buckets, total_edges_);
  if (!smooth_aggregation_
      && (early_stop_.enable_rat_slack_pruning || early_stop_.accept_zero_loss_failing_pin_speedup)) {
    ensureRequiredsUpToDate();
  }
  std::vector<SingleProbeResult> out;
  out.reserve(instance_ids.size());
  for (std::size_t k = 0; k < instance_ids.size(); ++k) {
    const int node = instance_ids[k];
    const int target = target_cell_ids[k];
    if (node >= 0 && node < num_instances_ && target >= 0 && target < num_cells_ && inst_cell_id_[node] != target) {
      for (int id : node_cell_arcs_[node]) {
        const int src = static_cast<int>(cell_arcs_[id][2]);
        if (src != target) (void)getArcTransitionMap(src, target);
      }
      for (int id : node_setup_arcs_[node]) {
        const int src = static_cast<int>(setup_arcs_[id][2]);
        if (src != target) (void)getArcTransitionMap(src, target);
      }
      for (int id : node_check_arcs_[node]) {
        const int src = static_cast<int>(check_arcs_[id][2]);
        if (src != target) (void)getArcTransitionMap(src, target);
      }
    }
    auto r = evaluateSizingCandidateReadOnly(node, target, pol, eval, ws);
    SingleProbeResult p;
    p.valid = r.valid;
    p.noop = r.noop;
    p.rejected_area = r.rejected_area;
    p.accepted = r.accepted;
    p.base_wns_ps = eval.cur_wns;
    p.base_tns_ps = eval.cur_tns;
    p.base_loss = eval.current_loss;
    p.delta_wns_ps = r.delta_wns;
    p.delta_tns_ps = r.delta_tns;
    p.delta_loss = r.delta_loss;
    out.push_back(p);
  }
  saveRankingEvalCache(std::move(eval));
  return out;
}

IncrementalSizingEngine::SizingEvalReport IncrementalSizingEngine::evaluateRankedCandidates(
    const std::vector<int>& instance_ids,
    const std::vector<int>& target_cell_ids,
    const EvalPolicy& policy)
{
  const auto started = std::chrono::steady_clock::now();
  require(instance_ids.size() == target_cell_ids.size(),
          "instance_ids and target_cell_ids lengths must match");

  const RankingPolicy pol = parseRankingPolicy(policy, /*allow_expanded_pins=*/false);
  RankingEvalState eval = initRankingEvalState(pol, policy, /*fill_new_pin_masks=*/false);

  clearUndo();
  std::vector<int> accepted_instances;
  std::vector<int> accepted_cells;
  std::vector<int> rejected_loss_instances;
  std::vector<int> tail_rejected_loss_instances;
  accepted_instances.reserve(instance_ids.size());
  accepted_cells.reserve(instance_ids.size());
  rejected_loss_instances.reserve(instance_ids.size());
  tail_rejected_loss_instances.reserve(instance_ids.size());

  // Track exact round-level modified pins/states/endpoints across accepted commits
  // for RAT-driven dirty-cone selective rejection cache invalidation.
  std::vector<int> round_changed_pins;
  std::vector<int> round_changed_states;
  std::vector<int> round_changed_rat_states;
  std::vector<int> round_changed_endpoints;

  const bool want_live_rat =
      !smooth_aggregation_
      && (early_stop_.enable_rat_slack_pruning || early_stop_.accept_zero_loss_failing_pin_speedup);
  auto ensure_rat_for_unit_level = [&](int min_unit) {
    if (!want_live_rat) return;
    ensureRequiredsUpToLevel(std::max(0, min_unit) << 16, &round_changed_rat_states);
  };

  int evaluated_count = 0;
  int rejected_area_count = 0;
  int rejected_loss_count = 0;
  int skipped_noop_count = 0;

  if (static_cast<int>(drv_seen_scratch_.size()) < num_pins_) {
    drv_seen_scratch_.assign(num_pins_, 0);
  }
  auto& drv_seen = drv_seen_scratch_;
  std::vector<int> drv_pins;
  std::vector<std::tuple<int, double, double>> drv_undo;
  std::vector<int> dirty_nets;
  std::vector<int> changed_rc_pins;
  std::vector<int> changed_slew_pins;
  std::vector<int> seed_states;
  std::vector<int> touched_endpoints;

  const int num_threads = resolveNumThreads(policy.num_threads);
  const bool use_parallel = (num_threads > 1 && instance_ids.size() >= 16);

  auto record_commit_affected = [&](int node) {
    for (int p : node_pins_[node]) round_changed_pins.push_back(p);
    for (int id : node_setup_arcs_[node]) {
      for (int ep : setup_arc_endpoints_[id]) round_changed_endpoints.push_back(ep);
    }
    for (int id : node_check_arcs_[node]) {
      for (int ep : check_arc_endpoints_[id]) round_changed_endpoints.push_back(ep);
    }
    for (const auto& [p, _] : undo_pin_rc_) round_changed_pins.push_back(p);
    for (const auto& [p, _] : undo_pin_slew_) round_changed_pins.push_back(p);
    for (const auto& [s, _] : undo_state_arr_) round_changed_states.push_back(s);
    for (const auto& [s, _] : undo_state_slew_) round_changed_states.push_back(s);
    for (const auto& [ep, _] : undo_endpoints_) round_changed_endpoints.push_back(ep);
  };

  auto run_sequential_one = [&](int node, int target) -> bool {
    if (node < 0 || node >= num_instances_ || target < 0 || target >= num_cells_) {
      return false;
    }
    const int prev = inst_cell_id_[node];
    if (prev == target) {
      ++skipped_noop_count;
      return false;
    }

    const double old_node_area =
        (node < pol.num_movable && node < initial_num_instances_)
            ? cached_movable_node_area_[node]
            : (node >= initial_num_instances_ ? pol.rawCellArea(prev) : 0.0);
    const double new_node_area =
        (node < pol.num_movable && node < initial_num_instances_)
            ? pol.movableNodeArea(node, target)
            : (node >= initial_num_instances_ ? pol.rawCellArea(target) : 0.0);
    const double proposed_area = eval.current_area + (new_node_area - old_node_area);
    if (proposed_area > pol.capacity) {
      ++rejected_area_count;
      return false;
    }

    for (int attempt = 0; attempt < 2; ++attempt) {
      ++evaluated_count;
      const auto cp = captureUndo();
      dirty_nets.clear();
      changed_rc_pins.clear();
      changed_slew_pins.clear();
      seed_states.clear();
      touched_endpoints.clear();
      drv_pins.clear();
      drv_undo.clear();
      bool need_rat_refresh = false;

      try {
        undo_cells_.emplace_back(node, prev);
        inst_cell_id_[node] = target;
        remapNodeArcs(node, target, true, &seed_states, &touched_endpoints);
        for (int pin : node_pins_[node]) {
          std::array<double, 5> old_v;
          for (int lane = 0; lane < 5; ++lane) old_v[lane] = pin_values_[lane][pin];
          undo_pin_vals_.emplace_back(pin, old_v);
          const int64_t lib_pin = cell_pin_start_[target] + pin_lib_offset_[pin];
          for (int lane = 0; lane < 5; ++lane) {
            const double val = lib_pin_values_[lane][lib_pin];
            if (lane < 3 && bitsChanged(old_v[lane], val) && pin_net_[pin] >= 0) {
              dirty_nets.push_back(pin_net_[pin]);
            }
            pin_values_[lane][pin] = val;
          }
          if (!drv_seen[pin]) {
            drv_seen[pin] = 1;
            drv_pins.push_back(pin);
          }
        }

        const double delta_leakage =
            (pol.leakage_weight != 0.0)
                ? std::max(0.0, pol.raw_policy->cell_leakage[target])
                      - std::max(0.0, pol.raw_policy->cell_leakage[prev])
                : 0.0;

        if (evaluateTrialPropagationAndLoss(pol, eval, proposed_area, delta_leakage,
                                            dirty_nets, changed_rc_pins, changed_slew_pins,
                                            seed_states, touched_endpoints, drv_pins, drv_seen,
                                            drv_undo, node,
                                            attempt == 0 ? &need_rat_refresh : nullptr)) {
          if (node < pol.num_movable && node < initial_num_instances_) {
            cached_movable_area_sum_ += (new_node_area - old_node_area);
            cached_movable_node_area_[node] = new_node_area;
          }
          record_commit_affected(node);
          if (rat_initialized_) {
            markRatDirtyFromUndoCommit(cp.edge_delay_pos, touched_endpoints);
          }
          accepted_instances.push_back(node);
          accepted_cells.push_back(target);
          tail_rejected_loss_instances.clear();
          clearUndo();
          return true;
        } else {
          restoreDrvUndo(eval, drv_undo);
          restoreUndo(cp);
          if (need_rat_refresh && attempt == 0) {
            --evaluated_count;
            ensure_rat_for_unit_level(minLevelUnitForNode(node));
            continue;
          }
          ++rejected_loss_count;
          rejected_loss_instances.push_back(node);
          tail_rejected_loss_instances.push_back(node);
          return false;
        }
      } catch (...) {
        cleanupTrialMasks(drv_pins, drv_seen, touched_endpoints);
        restoreDrvUndo(eval, drv_undo);
        restoreUndo(cp);
        throw;
      }
    }
    return false;
  };

  if (!use_parallel) {
    for (std::size_t idx = 0; idx < instance_ids.size(); ++idx) {
      run_sequential_one(instance_ids[idx], target_cell_ids[idx]);
    }
  } else {
    const std::size_t max_wave = static_cast<std::size_t>(std::clamp(num_threads * 16, 64, 256));
    auto& workspaces = acquireParallelWorkspaces(num_threads);
    const int init_buckets = std::max(1, (max_level_ >> 16) + 1);
    for (int t = 0; t < num_threads; ++t) {
      workspaces[static_cast<std::size_t>(t)].ensureCapacities(
          num_pins_, num_states_, num_slew_groups_,
          num_endpoints_, rc_forest_.vertex_count, init_buckets, total_edges_);
    }
    std::vector<detail::ReadOnlyTrialResult> wave_results(max_wave);

    // Direct O(|touched|) commit from winning worker's intact workspace (zero re-propagation!).
    auto commit_from_workspace = [&](int node, int target,
                                     const detail::ReadOnlyTrialResult& r,
                                     const detail::TrialWorkspace& ws) {
      ++evaluated_count;
      if (r.accepted_via_rat_tiebreak) {
        ++prop_stats_.zero_loss_pin_speedup_accepts;
      }
      inst_cell_id_[node] = target;
      for (const auto& [id, row] : ws.cell_arc_ov.entries) cell_arcs_[id] = row;
      for (const auto& [id, row] : ws.setup_arc_ov.entries) setup_arcs_[id] = row;
      for (const auto& [id, row] : ws.check_arc_ov.entries) check_arcs_[id] = row;
      for (const auto& [pin, vals] : ws.pin_vals_ov.entries) {
        for (int lane = 0; lane < 5; ++lane) pin_values_[lane][pin] = vals[lane];
      }
      ws.pin_rc_ov.forEach([&](int p, const std::array<double, 6>& v) {
        pin_load_r_[p] = v[0];
        pin_load_f_[p] = v[1];
        pin_delay_r_[p] = v[2];
        pin_delay_f_[p] = v[3];
        pin_impulse_r_[p] = v[4];
        pin_impulse_f_[p] = v[5];
        round_changed_pins.push_back(p);
      });
      const double d_abs = early_stop_.absolute_arc_delay_eps_ps;
      const double d_rel = early_stop_.relative_arc_delay_tolerance;
      ws.edge_delay_ov.forEach([&](int eid, const detail::CachedEdgeDelay& cd) {
        if (rat_initialized_
            && edgeDelaySignificantChanged(edge_delays_[static_cast<std::size_t>(eid)], cd, d_abs, d_rel)) {
          markRatDirtyEdge(eid);
        }
        edge_delays_[static_cast<std::size_t>(eid)] = cd;
      });
      ws.state_arr_ov.forEach([&](int s, const std::array<double, 2>& v) {
        state_ra_[s] = v[0];
        state_fa_[s] = v[1];
        round_changed_states.push_back(s);
      });
      ws.state_slew_ov.forEach([&](int s, const std::array<double, 2>& v) {
        state_local_rs_[s] = v[0];
        state_local_fs_[s] = v[1];
        round_changed_states.push_back(s);
      });
      ws.group_slew_ov.forEach([&](int g, const std::array<double, 2>& v) {
        group_rs_[g] = v[0];
        group_fs_[g] = v[1];
      });
      ws.pin_slew_ov.forEach([&](int p, const std::array<double, 2>& v) {
        pin_rs_[p] = v[0];
        pin_fs_[p] = v[1];
        round_changed_pins.push_back(p);
      });
      for (const auto& [ep, slk] : ws.ep_new_slacks) {
        endpoint_slacks_[ep] = slk;
        round_changed_endpoints.push_back(ep);
      }
      for (const auto& [p, sv, cv] : ws.drv_new_viols) {
        eval.slew_viol[p] = sv;
        eval.cap_viol[p] = cv;
      }
      for (int p : node_pins_[node]) round_changed_pins.push_back(p);
      for (int id : node_setup_arcs_[node]) {
        for (int ep : setup_arc_endpoints_[id]) round_changed_endpoints.push_back(ep);
      }
      for (int id : node_check_arcs_[node]) {
        for (int ep : check_arc_endpoints_[id]) round_changed_endpoints.push_back(ep);
      }

      eval.total_slew_ps = r.proposed_slew_ps;
      eval.total_cap_pf = r.proposed_cap_pf;
      eval.current_leakage = r.proposed_leakage;
      eval.current_area = r.proposed_area;
      if (++eval.accepted_since_tns_sync >= 4096) {
        refreshWnsTnsStats(eval);
      } else if (r.any_neg_changed) {
        for (const auto& [ep, slk] : ws.ep_new_slacks) {
          eval.ep_heap.update(ep, timing::hardMinimum(slk - eval.setup_margin_ps, 0.0));
        }
        eval.cur_wns = eval.ep_heap.empty() ? 0.0 : eval.ep_heap.minVal();
        const double t_sum = eval.tns_hi + r.delta_tns;
        if (std::abs(eval.tns_hi) >= std::abs(r.delta_tns)) {
          eval.tns_lo += (eval.tns_hi - t_sum) + r.delta_tns;
        } else {
          eval.tns_lo += (r.delta_tns - t_sum) + eval.tns_hi;
        }
        eval.tns_hi = t_sum;
        eval.cur_tns = eval.tns_hi + eval.tns_lo;
      }
      eval.current_loss = pol.computeLoss(
          eval.cur_wns, eval.cur_tns, eval.total_slew_ps, eval.total_cap_pf, eval.current_leakage);
      if (node < pol.num_movable && node < initial_num_instances_) {
        cached_movable_area_sum_ += (r.new_node_area - r.old_node_area);
        cached_movable_node_area_[node] = r.new_node_area;
      }
      if (rat_initialized_) {
        markRatDirtyFromWorkspaceCommit(ws);
      }
      accepted_instances.push_back(node);
      accepted_cells.push_back(target);
      tail_rejected_loss_instances.clear();
    };

    // Break-at-first-accept speculative parallel wave with direct workspace commit:
    // Every skipped candidate ran against the exact unmodified base state S ->
    // 100% bit-exact equivalence, zero read-set tracking, zero re-propagation on accept.
    double acc_ewma = 0.08;
    const std::size_t total = instance_ids.size();
    for (std::size_t pos = 0; pos < total; ) {
      if (acc_ewma > 0.20 && (total - pos) >= 24) {
        const std::size_t seq_end = std::min(total, pos + 24);
        int seq_acc = 0;
        for (std::size_t idx = pos; idx < seq_end; ++idx) {
          if (run_sequential_one(instance_ids[idx], target_cell_ids[idx])) ++seq_acc;
        }
        const double rate = static_cast<double>(seq_acc) / static_cast<double>(seq_end - pos);
        acc_ewma = 0.6 * acc_ewma + 0.4 * rate;
        pos = seq_end;
        continue;
      }

      // Keep num_threads constant across waves so OpenMP reuses its hot thread team without resizing.
      const int raw_k = static_cast<int>(std::ceil(0.7 / std::max(acc_ewma, 0.005)));
      const int clamped_k = std::clamp(raw_k, num_threads, static_cast<int>(max_wave));
      const int aligned_k = ((clamped_k + num_threads - 1) / num_threads) * num_threads;
      const std::size_t count = std::min(total - pos, static_cast<std::size_t>(aligned_k));

      // Partial-level incremental RAT drain down to this wave's minimum candidate level
      // (mirrors OpenSTA Search::findRequireds(level); avoids unnecessary work below wave!).
      ensure_rat_for_unit_level(minLevelUnitForCandidates(instance_ids, pos, pos + count));

      // Pre-populate arc_transition_cache_ on main thread so parallel workers are 100% read-only.
      for (std::size_t k = 0; k < count; ++k) {
        const int node = instance_ids[pos + k];
        const int target = target_cell_ids[pos + k];
        if (node < 0 || node >= num_instances_ || target < 0 || target >= num_cells_) continue;
        if (inst_cell_id_[node] == target) continue;
        for (int id : node_cell_arcs_[node]) {
          const int src = static_cast<int>(cell_arcs_[id][2]);
          if (src != target) (void)getArcTransitionMap(src, target);
        }
        for (int id : node_setup_arcs_[node]) {
          const int src = static_cast<int>(setup_arcs_[id][2]);
          if (src != target) (void)getArcTransitionMap(src, target);
        }
        for (int id : node_check_arcs_[node]) {
          const int src = static_cast<int>(check_arcs_[id][2]);
          if (src != target) (void)getArcTransitionMap(src, target);
        }
      }

      std::atomic<std::size_t> earliest_stop{count};
#ifdef _OPENMP
      #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads)
#endif
      for (std::size_t k = 0; k < count; ++k) {
        if (k >= earliest_stop.load(std::memory_order_relaxed)) continue;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        auto& ws = workspaces[static_cast<std::size_t>(tid)];
        auto r = evaluateSizingCandidateReadOnly(
            instance_ids[pos + k], target_cell_ids[pos + k], pol, eval, ws);
        r.tid = tid;
        ws.last_k = k;
        wave_results[k] = r;
        if (r.accepted || !r.valid) {
          std::size_t cur = earliest_stop.load(std::memory_order_relaxed);
          while (k < cur && !earliest_stop.compare_exchange_weak(cur, k, std::memory_order_relaxed)) {}
        }
      }

      const std::size_t stop_at = earliest_stop.load(std::memory_order_relaxed);
      const std::size_t scan_limit = std::min(count, stop_at + 1);
      std::size_t k = 0;
      bool committed = false;
      for (; k < scan_limit; ++k) {
        const int node = instance_ids[pos + k];
        const int target = target_cell_ids[pos + k];
        const auto& r = wave_results[k];
        if (r.valid && r.noop) {
          ++skipped_noop_count;
          continue;
        }
        if (r.valid && r.rejected_area) {
          ++rejected_area_count;
          continue;
        }
        if (r.valid && !r.accepted) {
          ++evaluated_count;
          ++rejected_loss_count;
          rejected_loss_instances.push_back(node);
          tail_rejected_loss_instances.push_back(node);
          continue;
        }
        if (r.valid && r.accepted && !r.rat_pruned_any && r.tid >= 0
            && workspaces[static_cast<std::size_t>(r.tid)].last_k == k) {
          commit_from_workspace(node, target, r, workspaces[static_cast<std::size_t>(r.tid)]);
          committed = true;
        } else {
          committed = run_sequential_one(node, target);
        }
        ++k;
        break;
      }
      const double rate = committed ? (1.0 / static_cast<double>(std::max<std::size_t>(k, 1))) : 0.0;
      acc_ewma = 0.7 * acc_ewma + 0.3 * rate;
      pos += k;
    }
    for (int t = 0; t < num_threads; ++t) {
      auto& ts = workspaces[static_cast<std::size_t>(t)].prop_stats;
      prop_stats_.rc_recomputes += ts.rc_recomputes;
      prop_stats_.rc_early_stopped_pins += ts.rc_early_stopped_pins;
      prop_stats_.state_recomputes += ts.state_recomputes;
      prop_stats_.dcalc_state_recomputes += ts.dcalc_state_recomputes;
      prop_stats_.arr_only_state_recomputes += ts.arr_only_state_recomputes;
      prop_stats_.state_early_stopped += ts.state_early_stopped;
      prop_stats_.rat_pruned_states += ts.rat_pruned_states;
      prop_stats_.slew_group_recomputes += ts.slew_group_recomputes;
      prop_stats_.slew_group_early_stopped += ts.slew_group_early_stopped;
      ts.reset();
    }
  }

  if (smooth_aggregation_ && !accepted_instances.empty()) {
    syncSmoothArrivalsAndEndpoints(eval);
    eval.current_loss = pol.computeLoss(
        eval.cur_wns, eval.cur_tns, eval.total_slew_ps, eval.total_cap_pf, eval.current_leakage);
  } else if (eval.accepted_since_tns_sync > 0) {
    refreshWnsTnsStats(eval);
    eval.current_loss = pol.computeLoss(
        eval.cur_wns, eval.cur_tns, eval.total_slew_ps, eval.total_cap_pf, eval.current_leakage);
  }
  clearUndo();

  SizingEvalReport result;
  static_cast<EvalReportBase&>(result) = makeEvalReport(
      pol, eval, static_cast<int>(instance_ids.size()), evaluated_count,
      static_cast<int>(accepted_instances.size()), rejected_area_count, rejected_loss_count,
      started);
  const bool wns_changed = bitsChanged(eval.initial_wns, eval.cur_wns);
  result.wns_changed = wns_changed;
  if (!accepted_instances.empty()) {
    if (rat_initialized_) {
      (void)updateRequiredsIncremental(&round_changed_rat_states, /*min_level_unit=*/0);
    }
    result.affected_instance_ids = computeAffectedInstances(
        round_changed_pins, round_changed_states, round_changed_rat_states, round_changed_endpoints,
        wns_changed, eval.initial_wns, eval.cur_wns, eval.setup_margin_ps);
  }
  saveRankingEvalCache(std::move(eval));
  result.accepted_instance_ids = std::move(accepted_instances);
  result.accepted_cell_ids = std::move(accepted_cells);
  result.rejected_loss_instance_ids = std::move(rejected_loss_instances);
  result.tail_rejected_loss_instance_ids = std::move(tail_rejected_loss_instances);
  result.skipped_noop_count = skipped_noop_count;
  return result;
}

}  // namespace dreamplace
