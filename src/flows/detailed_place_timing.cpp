#include <ecc_placeopt/flows/detailed_place_timing.h>

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/flows/hold_timing.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/rc_timing/rc_timing.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>
#include <ecc_placeopt/ops/star_tdp/star_timing_adjoint.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/place_obj.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace ecc_placeopt::flows {
namespace {

constexpr double kUnconstrainedSlackAbs = 1.0e15;
thread_local std::optional<std::pair<double, double>> g_last_dp_eval_wns_tns;
thread_local torch::Tensor g_last_dp_eval_pin_slack;
thread_local double g_last_dp_eval_clock_period_ps = 0.0;

struct DpExactEgrScaleCache {
  DpExactEgrCacheKey key;
  torch::Tensor ref_pos_cpu;
  std::array<torch::Tensor, 3> load_scale;
  std::array<torch::Tensor, 3> delay_scale;
  std::array<torch::Tensor, 3> impulse_scale;
  double mean_r_scale = 1.0;
  double mean_c_scale = 1.0;
  bool valid = false;
};
thread_local DpExactEgrScaleCache g_dp_exact_egr_cache;
std::atomic<uint64_t> g_dp_exact_egr_route_epoch{1};

uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v) {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

uint64_t fnv1a_mix_double(uint64_t h, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return fnv1a_mix_u64(h, bits);
}

uint64_t compute_dp_sizing_signature(const torch::Tensor& inst_libcell_offset,
                                     const torch::Tensor& c_base) {
  uint64_t h = 14695981039346656037ULL;
  if (inst_libcell_offset.defined() && inst_libcell_offset.numel() > 0) {
    auto off = inst_libcell_offset.detach().to(torch::kCPU, torch::kInt64).contiguous();
    const int64_t n = off.numel();
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(n));
    const int64_t* ptr = off.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i) {
      h = fnv1a_mix_u64(h, static_cast<uint64_t>(ptr[i]));
    }
  }
  if (c_base.defined() && c_base.numel() > 0) {
    auto cap = c_base.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    const int64_t n = cap.numel();
    h = fnv1a_mix_u64(h, static_cast<uint64_t>(n));
    const double* ptr = cap.data_ptr<double>();
    const int64_t step = std::max<int64_t>(1, n / 4096);
    for (int64_t i = 0; i < n; i += step) {
      const double q = std::isfinite(ptr[i]) ? std::round(ptr[i] * 1.0e6) : 0.0;
      h = fnv1a_mix_double(h, q);
    }
  }
  return h;
}

uint64_t compute_dp_rc_model_signature(const PlaceOptConfig& cfg,
                                       const MacroPlaceDB& placedb,
                                       double r_unit,
                                       double c_unit) {
  uint64_t h = 14695981039346656037ULL;
  h = fnv1a_mix_double(h, r_unit);
  h = fnv1a_mix_double(h, c_unit);
  h = fnv1a_mix_u64(h, placedb.gr_sizing ? 1ULL : 0ULL);
  h = fnv1a_mix_u64(h, cfg.timing.star.exact_egr_rc_calibration ? 1ULL : 0ULL);
  h = fnv1a_mix_double(h, placedb.r_unit);
  h = fnv1a_mix_double(h, placedb.c_unit);
  return h;
}

struct DpSetupMarginGuard {
  ops::TimingPropagation& timing;
  double prev;
  DpSetupMarginGuard(ops::TimingPropagation& t, double margin_ps)
      : timing(t), prev(t.timing_setup_margin_ps) {
    timing.timing_setup_margin_ps = margin_ps;
  }
  ~DpSetupMarginGuard() { timing.timing_setup_margin_ps = prev; }
};

struct DpQuietTimingGuard {
  ops::TimingPropagation& op;
  bool top;
  bool shape;
  bool stages;
  bool fast_loop;
  DpQuietTimingGuard(ops::TimingPropagation& timing, bool need_full_slack)
      : op(timing),
        top(timing.log_top_violations),
        shape(timing.log_violation_shape_mismatch),
        stages(timing.log_stage_progress),
        fast_loop(timing.production_fast_loop) {
    op.log_top_violations = false;
    op.log_violation_shape_mismatch = false;
    op.log_stage_progress = false;
    if (need_full_slack) op.production_fast_loop = false;
  }
  ~DpQuietTimingGuard() {
    op.log_top_violations = top;
    op.log_violation_shape_mismatch = shape;
    op.log_stage_progress = stages;
    op.production_fast_loop = fast_loop;
  }
};

struct DpSnapshotAdjointGuard {
  ops::TimingPropagation& timing;
  ops::StarTimingAdjoint* prev;
  DpSnapshotAdjointGuard(ops::TimingPropagation& t, ops::StarTimingAdjoint* adj)
      : timing(t), prev(t.star_snapshot_adjoint) {
    timing.star_snapshot_adjoint = adj;
  }
  ~DpSnapshotAdjointGuard() { timing.star_snapshot_adjoint = prev; }
};

std::tuple<std::optional<ops::StarPairCSR>, int64_t, double, double> build_star_pair_csr(
    const torch::Tensor& flat_pins_slice,
    const torch::Tensor& net_ids_per_entry,
    const torch::Tensor& eligible,
    const torch::Tensor& degrees,
    const torch::Tensor& net2driver_pin_map,
    const torch::Tensor& pin2node_map,
    int64_t num_nets,
    int64_t num_pins,
    int64_t num_movable_nodes,
    const torch::Tensor& kd,
    const torch::Tensor& res_sens_pin,
    const torch::Tensor& cap_sens_pin,
    double scale_um,
    double extra_cap,
    double r_u,
    double c_u,
    double um_per_pos,
    double row_height,
    torch::ScalarType dtype,
    torch::Device target_device) {
  auto drv_map = net2driver_pin_map.detach().to(torch::kCPU, torch::kLong).reshape({-1});
  auto p2node = pin2node_map.detach().to(torch::kCPU, torch::kLong).reshape({-1});
  const int64_t num_real_pins = std::min(num_pins, p2node.numel());
  if (drv_map.numel() < num_nets || num_real_pins <= 0) {
    return {std::nullopt, 0, 0.0, 0.0};
  }

  auto entry_drv = drv_map.index_select(0, net_ids_per_entry);
  auto pair_mask = eligible.index_select(0, net_ids_per_entry)
      & (flat_pins_slice >= 0) & (flat_pins_slice < num_real_pins)
      & (entry_drv >= 0) & (entry_drv < num_real_pins)
      & (flat_pins_slice != entry_drv);
  if (!pair_mask.any().item<bool>()) {
    return {std::nullopt, 0, 0.0, 0.0};
  }

  auto s_pins = flat_pins_slice.index({pair_mask});
  auto d_pins = entry_drv.index({pair_mask});
  auto p_nets = net_ids_per_entry.index({pair_mask});
  auto s_nodes = p2node.index_select(0, s_pins);
  auto d_nodes = p2node.index_select(0, d_pins);
  auto kd_s = kd.index_select(0, s_pins);

  // Price off-critical sibling branches on shared critical stems (3 <= deg <= 32):
  // conserve driver capacitive sensitivity + shared-trunk Elmore RC sensitivity
  // across all `fo = deg - 1` sinks so DP ops & [DP-CRIT-HOP] pull dispersed
  // off-critical siblings inward toward their critical driver without dragging
  // the critical driver off its critical path.
  auto net_crit_kd = torch::zeros({num_nets}, torch::kFloat64);
  net_crit_kd.scatter_add_(0, p_nets, kd_s);
  auto valid_drv = (drv_map.slice(0, 0, num_nets) >= 0) & (drv_map.slice(0, 0, num_nets) < num_real_pins);
  auto safe_drv = drv_map.slice(0, 0, num_nets).clamp(0, std::max<int64_t>(0, num_real_pins - 1));
  auto net_drv_cap = torch::where(valid_drv, cap_sens_pin.index_select(0, safe_drv), torch::zeros({num_nets}, torch::kFloat64));
  const double l_trunk_um = std::max(4.0 * std::max(row_height, 1.0) * um_per_pos, 5.0);
  auto net_fo = (degrees - 1).clamp_min(1).to(torch::kFloat64);
  auto shared_stem = eligible & (degrees >= 3) & (degrees <= 32)
      & (net_crit_kd > 0.0);
  auto net_sib_cap_per_sink = torch::where(
      shared_stem,
      (net_drv_cap + (r_u * c_u * l_trunk_um) * net_crit_kd) / net_fo,
      torch::zeros({num_nets}, torch::kFloat64));
  auto sib_cap_s = net_sib_cap_per_sink.index_select(0, p_nets);

  auto valid_pair = (s_nodes != d_nodes) & ((kd_s > 0.0) | (sib_cap_s > 0.0))
      & ((s_nodes < num_movable_nodes) | (d_nodes < num_movable_nodes));
  if (!valid_pair.any().item<bool>()) {
    return {std::nullopt, 0, 0.0, 0.0};
  }

  s_pins = s_pins.index({valid_pair});
  d_pins = d_pins.index({valid_pair});
  s_nodes = s_nodes.index({valid_pair});
  d_nodes = d_nodes.index({valid_pair});
  kd_s = kd_s.index({valid_pair});
  sib_cap_s = sib_cap_s.index({valid_pair});

  auto a_direct_raw = scale_um * res_sens_pin.index_select(0, s_pins);
  auto a_shared_raw = scale_um * sib_cap_s;
  auto a_raw = a_direct_raw + a_shared_raw;
  auto b_raw = scale_um * 0.5 * r_u * c_u * kd_s * um_per_pos;
  auto clamp_ratio = torch::where(a_raw > extra_cap, extra_cap / a_raw.clamp_min(1.0e-30), torch::ones_like(a_raw));
  auto a_direct_val = (a_direct_raw * clamp_ratio).clamp(0.0, extra_cap);
  auto a_shared_val = (a_shared_raw * clamp_ratio).clamp(0.0, extra_cap);
  auto a_val = (a_direct_val + a_shared_val).clamp(0.0, extra_cap);
  const double max_b_cap = extra_cap / std::max(row_height > 0.0 ? row_height : 1.0, 1.0);
  auto b_val = (b_raw * clamp_ratio).clamp(0.0, max_b_cap);
  a_direct_val = torch::where(torch::isfinite(a_direct_val), a_direct_val, torch::zeros_like(a_direct_val));
  a_shared_val = torch::where(torch::isfinite(a_shared_val), a_shared_val, torch::zeros_like(a_shared_val));
  a_val = torch::where(torch::isfinite(a_val), a_val, torch::zeros_like(a_val));
  b_val = torch::where(torch::isfinite(b_val), b_val, torch::zeros_like(b_val));

  auto nz = (a_val > 1.0e-12) | (b_val > 1.0e-15);
  if (!nz.any().item<bool>()) {
    return {std::nullopt, 0, 0.0, 0.0};
  }

  s_pins = s_pins.index({nz});
  d_pins = d_pins.index({nz});
  s_nodes = s_nodes.index({nz});
  d_nodes = d_nodes.index({nz});
  a_direct_val = a_direct_val.index({nz});
  a_shared_val = a_shared_val.index({nz});
  a_val = a_val.index({nz});
  b_val = b_val.index({nz});
  const int64_t num_unique_pairs = s_pins.numel();
  const double max_a = a_val.max().item<double>();
  const double max_b = b_val.max().item<double>();

  auto d_mov = (d_nodes >= 0) & (d_nodes < num_movable_nodes);
  auto s_mov = (s_nodes >= 0) & (s_nodes < num_movable_nodes);
  auto owners = torch::cat({d_nodes.index({d_mov}), s_nodes.index({s_mov})}, 0);
  auto self_pins = torch::cat({d_pins.index({d_mov}), s_pins.index({s_mov})}, 0);
  auto other_pins = torch::cat({s_pins.index({d_mov}), d_pins.index({s_mov})}, 0);
  auto pair_a = torch::cat({a_val.index({d_mov}), a_val.index({s_mov})}, 0);
  auto pair_b = torch::cat({b_val.index({d_mov}), b_val.index({s_mov})}, 0);
  auto pair_a_direct = torch::cat({a_direct_val.index({d_mov}), a_direct_val.index({s_mov})}, 0);
  auto pair_a_shared = torch::cat({a_shared_val.index({d_mov}), a_shared_val.index({s_mov})}, 0);
  if (owners.numel() == 0) {
    return {std::nullopt, 0, 0.0, 0.0};
  }

  auto order = torch::argsort(owners, /*stable=*/true, /*dim=*/0, /*descending=*/false);
  auto sorted_owners = owners.index_select(0, order);
  auto counts = torch::bincount(sorted_owners, {}, num_movable_nodes);
  auto csr_start = torch::zeros({num_movable_nodes + 1}, torch::kInt32);
  csr_start.slice(0, 1).copy_(counts.cumsum(0).to(torch::kInt32));
  ops::StarPairCSR csr{
      csr_start.to(target_device).contiguous(),
      self_pins.index_select(0, order).to(target_device, torch::kInt32).contiguous(),
      other_pins.index_select(0, order).to(target_device, torch::kInt32).contiguous(),
      pair_a.index_select(0, order).to(target_device, dtype).contiguous(),
      pair_b.index_select(0, order).to(target_device, dtype).contiguous(),
      pair_a_direct.index_select(0, order).to(target_device, dtype).contiguous(),
      pair_a_shared.index_select(0, order).to(target_device, dtype).contiguous(),
  };
  return {std::move(csr), num_unique_pairs, max_a, max_b};
}

}  // namespace

std::pair<torch::Tensor, DetailedPlaceGuidanceSummary> compute_detailed_place_net_weights(
    const torch::Tensor& pin_slack,
    const torch::Tensor& flat_net2pin_map,
    const torch::Tensor& flat_net2pin_start_map,
    std::optional<double> wns,
    double max_weight,
    double exponent,
    double slack_margin_ratio,
    std::optional<int64_t> ignore_net_degree,
    const std::vector<int32_t>* clock_net_ids,
    bool zero_clock_net_weight,
    torch::ScalarType dtype,
    torch::Device device,
    double slack_margin_ps) {
  torch::NoGradGuard no_grad;
  auto starts_cpu = flat_net2pin_start_map.detach().to(torch::kCPU, torch::kLong).reshape({-1});
  const int64_t num_nets = std::max<int64_t>(0, starts_cpu.numel() - 1);
  DetailedPlaceGuidanceSummary summary;
  summary.mode = "slack";
  summary.num_nets = num_nets;
  if (num_nets == 0) {
    summary.status = "empty";
    return {torch::empty({0}, torch::TensorOptions().dtype(dtype).device(device)), summary};
  }

  auto net_weights = torch::ones({num_nets}, torch::kFloat64);
  const double max_w = std::max(1.0, max_weight);
  const double exp = std::max(1.0e-6, exponent);
  const double margin_ratio = std::max(0.0, slack_margin_ratio);

  auto slack_cpu = pin_slack.defined()
      ? pin_slack.detach().to(torch::kCPU, torch::kFloat64).reshape({-1})
      : torch::empty({0}, torch::kFloat64);
  auto flat_pins = flat_net2pin_map.detach().to(torch::kCPU, torch::kLong).reshape({-1});

  auto degrees = starts_cpu.slice(0, 1, num_nets + 1) - starts_cpu.slice(0, 0, num_nets);
  auto eligible = degrees >= 2;
  if (ignore_net_degree && *ignore_net_degree > 0) {
    eligible = eligible & (degrees < *ignore_net_degree);
  }

  const int64_t total_entries = starts_cpu[num_nets].item<int64_t>();
  auto net_slack = torch::full({num_nets}, std::numeric_limits<double>::infinity(), torch::kFloat64);
  if (total_entries > 0 && slack_cpu.numel() > 0) {
    auto flat_pins_slice = flat_pins.slice(0, 0, total_entries);
    auto net_ids = torch::repeat_interleave(torch::arange(num_nets, torch::kLong), degrees);
    auto valid_pin = (flat_pins_slice >= 0) & (flat_pins_slice < slack_cpu.numel());
    if (valid_pin.any().item<bool>()) {
      auto pin_vals = slack_cpu.index_select(0, flat_pins_slice.index({valid_pin}));
      auto finite_pin = torch::isfinite(pin_vals) & (pin_vals.abs() < kUnconstrainedSlackAbs);
      if (finite_pin.any().item<bool>()) {
        auto v_nets = net_ids.index({valid_pin}).index({finite_pin});
        auto v_slacks = pin_vals.index({finite_pin});
        net_slack.scatter_reduce_(0, v_nets, v_slacks, "amin", /*include_self=*/true);
      }
    }
  }

  auto finite_net = eligible & torch::isfinite(net_slack);
  double ref_wns = 0.0;
  if (wns && std::isfinite(*wns)) {
    ref_wns = *wns;
  } else if (finite_net.any().item<bool>()) {
    ref_wns = net_slack.index({finite_net}).min().item<double>();
  }

  const int64_t num_negative_nets = (finite_net & (net_slack < 0.0)).sum().item<int64_t>();
  if (ref_wns < 0.0 && max_w > 1.0 && finite_net.any().item<bool>()) {
    const double margin = margin_ratio * std::abs(ref_wns);
    const double denom = ref_wns - margin;  // strictly negative
    auto crit = torch::zeros({num_nets}, torch::kFloat64);
    auto crit_vals = ((net_slack.index({finite_net}) - margin) / denom).clamp(0.0, 1.0);
    crit.index_put_({finite_net}, crit_vals);
    net_weights = 1.0 + (max_w - 1.0) * torch::pow(crit, exp);
    net_weights = torch::where(eligible, net_weights, torch::ones_like(net_weights));
  }

  if (zero_clock_net_weight && clock_net_ids != nullptr && !clock_net_ids->empty()) {
    std::vector<int64_t> clk_idx;
    clk_idx.reserve(clock_net_ids->size());
    for (int32_t nid : *clock_net_ids) {
      if (nid >= 0 && nid < num_nets) clk_idx.push_back(nid);
    }
    if (!clk_idx.empty()) {
      auto idx = torch::tensor(clk_idx, torch::kLong);
      net_weights.index_fill_(0, idx, 0.0);
    }
  }

  auto weighted_mask = net_weights > (1.0 + 1.0e-6);
  summary.status = weighted_mask.any().item<bool>() ? "active" : "unit";
  summary.num_negative_nets = num_negative_nets;
  summary.num_weighted_nets = weighted_mask.sum().item<int64_t>();
  summary.wns = ref_wns;
  summary.max_weight_actual = net_weights.max().item<double>();
  summary.mean_weight = net_weights.mean().item<double>();
  return {net_weights.to(device, dtype).contiguous(), summary};
}

std::vector<int64_t> find_movable_clock_tree_nodes(
    const std::vector<int32_t>& clock_net_ids,
    const torch::Tensor& net2driver_pin_map,
    const torch::Tensor& pin2node_map,
    const torch::Tensor& flat_node2pin_map,
    const torch::Tensor& flat_node2pin_start_map,
    const torch::Tensor& pin2net_map,
    int64_t num_movable_nodes) {
  torch::NoGradGuard no_grad;
  if (clock_net_ids.empty() || num_movable_nodes <= 0) return {};

  auto p2net_cpu = pin2net_map.detach().to(torch::kCPU, torch::kLong).reshape({-1}).contiguous();
  auto node_pins_cpu = flat_node2pin_map.detach().to(torch::kCPU, torch::kLong).reshape({-1}).contiguous();
  auto node_starts_cpu = flat_node2pin_start_map.detach().to(torch::kCPU, torch::kLong).reshape({-1}).contiguous();
  const int64_t n_mov = std::min(num_movable_nodes, std::max<int64_t>(0, node_starts_cpu.numel() - 1));
  if (n_mov == 0 || p2net_cpu.numel() == 0) return {};

  const int64_t max_net_from_pins = p2net_cpu.max().item<int64_t>() + 1;
  auto drv_cpu = net2driver_pin_map.defined()
      ? net2driver_pin_map.detach().to(torch::kCPU, torch::kLong).reshape({-1}).contiguous()
      : torch::Tensor();
  auto p2node_cpu = pin2node_map.defined()
      ? pin2node_map.detach().to(torch::kCPU, torch::kLong).reshape({-1}).contiguous()
      : torch::Tensor();
  const int64_t num_nets = std::max(max_net_from_pins, drv_cpu.defined() ? drv_cpu.numel() : int64_t{0});
  if (num_nets <= 0) return {};

  std::unordered_set<int64_t> seen_nets;
  for (int32_t nid : clock_net_ids) {
    if (nid >= 0 && nid < num_nets) seen_nets.insert(nid);
  }
  if (seen_nets.empty()) return {};

  std::set<int64_t> locked_nodes;
  const int64_t* p2net_p = p2net_cpu.data_ptr<int64_t>();
  const int64_t* npins_p = node_pins_cpu.data_ptr<int64_t>();
  const int64_t* nstarts_p = node_starts_cpu.data_ptr<int64_t>();
  const int64_t total_mov_pins = nstarts_p[n_mov];

  // 1. Topology rule: movable cell touching >= 2 distinct clock nets OR all its pins on clock nets.
  if (total_mov_pins > 0 && total_mov_pins <= node_pins_cpu.numel()) {
    for (int64_t node_id = 0; node_id < n_mov; ++node_id) {
      const int64_t beg = nstarts_p[node_id];
      const int64_t end = nstarts_p[node_id + 1];
      if (beg >= end) continue;
      int64_t total_valid = 0;
      int64_t clk_pins = 0;
      int64_t first_clk = -1;
      bool two_distinct_clk = false;
      for (int64_t idx = beg; idx < end; ++idx) {
        const int64_t pid = npins_p[idx];
        if (pid < 0 || pid >= p2net_cpu.numel()) continue;
        const int64_t nid = p2net_p[pid];
        if (nid < 0 || nid >= num_nets) continue;
        ++total_valid;
        if (seen_nets.count(nid)) {
          ++clk_pins;
          if (first_clk < 0) first_clk = nid;
          else if (nid != first_clk) two_distinct_clk = true;
        }
      }
      if (two_distinct_clk || (total_valid > 0 && clk_pins == total_valid)) {
        locked_nodes.insert(node_id);
      }
    }
  }

  // 2. Driver-map walk through 2-pin buffer/inverter chains when net2driver_pin_map >= 0.
  if (drv_cpu.defined() && p2node_cpu.defined() && p2node_cpu.numel() > 0) {
    const int64_t num_pins = p2node_cpu.numel();
    const int64_t* drv_p = drv_cpu.data_ptr<int64_t>();
    const int64_t* p2node_p = p2node_cpu.data_ptr<int64_t>();
    std::vector<int64_t> frontier;
    for (int64_t nid : seen_nets) {
      if (nid < drv_cpu.numel()) frontier.push_back(nid);
    }
    while (!frontier.empty()) {
      std::vector<int64_t> next_frontier;
      for (int64_t nid : frontier) {
        const int64_t drv_pin = drv_p[nid];
        if (drv_pin < 0 || drv_pin >= num_pins) continue;
        const int64_t node_id = p2node_p[drv_pin];
        if (node_id < 0 || node_id >= n_mov) continue;
        locked_nodes.insert(node_id);
        const int64_t p_beg = nstarts_p[node_id];
        const int64_t p_end = nstarts_p[node_id + 1];
        if (p_end - p_beg == 2 && p_end <= node_pins_cpu.numel()) {
          for (int64_t idx = p_beg; idx < p_end; ++idx) {
            const int64_t pin_id = npins_p[idx];
            if (pin_id >= 0 && pin_id < p2net_cpu.numel()) {
              const int64_t up_net = p2net_p[pin_id];
              if (up_net >= 0 && up_net < drv_cpu.numel() && seen_nets.insert(up_net).second) {
                next_frontier.push_back(up_net);
              }
            }
          }
        }
      }
      frontier = std::move(next_frontier);
    }
  }

  return std::vector<int64_t>(locked_nodes.begin(), locked_nodes.end());
}

std::vector<int64_t> find_movable_clock_sink_nodes(
    const std::vector<int32_t>& clock_net_ids,
    const torch::Tensor& flat_node2pin_map,
    const torch::Tensor& flat_node2pin_start_map,
    const torch::Tensor& pin2net_map,
    int64_t num_movable_nodes,
    const std::vector<int64_t>* excluded_node_ids) {
  torch::NoGradGuard no_grad;
  if (clock_net_ids.empty() || num_movable_nodes <= 0) return {};

  auto p2net_cpu = pin2net_map.detach().to(torch::kCPU, torch::kLong).reshape({-1}).contiguous();
  auto node_pins_cpu = flat_node2pin_map.detach().to(torch::kCPU, torch::kLong).reshape({-1}).contiguous();
  auto node_starts_cpu = flat_node2pin_start_map.detach().to(torch::kCPU, torch::kLong).reshape({-1}).contiguous();
  const int64_t n_mov = std::min(num_movable_nodes, std::max<int64_t>(0, node_starts_cpu.numel() - 1));
  if (n_mov == 0 || p2net_cpu.numel() == 0) return {};

  const int64_t num_nets = p2net_cpu.max().item<int64_t>() + 1;
  if (num_nets <= 0) return {};
  std::unordered_set<int64_t> seen_nets;
  for (int32_t nid : clock_net_ids) {
    if (nid >= 0 && nid < num_nets) seen_nets.insert(nid);
  }
  if (seen_nets.empty()) return {};

  std::unordered_set<int64_t> excluded;
  if (excluded_node_ids) excluded.insert(excluded_node_ids->begin(), excluded_node_ids->end());

  const int64_t* p2net_p = p2net_cpu.data_ptr<int64_t>();
  const int64_t* npins_p = node_pins_cpu.data_ptr<int64_t>();
  const int64_t* nstarts_p = node_starts_cpu.data_ptr<int64_t>();
  const int64_t total_mov_pins = nstarts_p[n_mov];
  if (total_mov_pins <= 0 || total_mov_pins > node_pins_cpu.numel()) return {};

  std::vector<int64_t> result;
  for (int64_t node_id = 0; node_id < n_mov; ++node_id) {
    if (excluded.count(node_id)) continue;
    const int64_t beg = nstarts_p[node_id];
    const int64_t end = nstarts_p[node_id + 1];
    for (int64_t idx = beg; idx < end; ++idx) {
      const int64_t pid = npins_p[idx];
      if (pid >= 0 && pid < p2net_cpu.numel() && seen_nets.count(p2net_p[pid])) {
        result.push_back(node_id);
        break;
      }
    }
  }
  return result;
}

std::pair<torch::Tensor, int64_t> compute_detailed_place_node_max_disp(
    const torch::Tensor& net_weights,
    const torch::Tensor& flat_node2pin_map,
    const torch::Tensor& flat_node2pin_start_map,
    const torch::Tensor& pin2net_map,
    int64_t num_movable_nodes,
    double row_height,
    double critical_max_disp_rows,
    const std::vector<int64_t>* sequential_node_ids,
    double sequential_max_disp_rows,
    const std::vector<int64_t>* locked_node_ids,
    torch::ScalarType dtype,
    torch::Device device) {
  torch::NoGradGuard no_grad;
  if (num_movable_nodes <= 0) return {torch::Tensor(), 0};

  auto starts_cpu = flat_node2pin_start_map.detach().to(torch::kCPU, torch::kLong).reshape({-1}).contiguous();
  const int64_t n_mov = std::min(num_movable_nodes, std::max<int64_t>(0, starts_cpu.numel() - 1));
  if (n_mov == 0) return {torch::Tensor(), 0};

  std::vector<int64_t> locked_idx;
  if (locked_node_ids) {
    for (int64_t nid : *locked_node_ids) {
      if (nid >= 0 && nid < n_mov) locked_idx.push_back(nid);
    }
  }
  std::vector<int64_t> seq_idx;
  if (sequential_node_ids && sequential_max_disp_rows >= 0.0) {
    for (int64_t nid : *sequential_node_ids) {
      if (nid >= 0 && nid < n_mov) seq_idx.push_back(nid);
    }
  }
  const bool has_weights = net_weights.defined() && net_weights.numel() > 0 && critical_max_disp_rows >= 0.0;
  if (!has_weights && seq_idx.empty() && locked_idx.empty()) {
    return {torch::Tensor(), 0};
  }

  const double row_h = std::max(0.0, row_height);
  auto node_max_disp = torch::full({n_mov}, -1.0, torch::kFloat64);
  const int64_t total_entries = starts_cpu[n_mov].item<int64_t>();
  if (has_weights && total_entries > 0) {
    auto nw_cpu = net_weights.detach().to(torch::kCPU, torch::kFloat64).reshape({-1});
    auto degrees = starts_cpu.slice(0, 1, n_mov + 1) - starts_cpu.slice(0, 0, n_mov);
    auto node_ids = torch::repeat_interleave(torch::arange(n_mov, torch::kLong), degrees);
    auto pins = flat_node2pin_map.detach().to(torch::kCPU, torch::kLong).reshape({-1}).slice(0, 0, total_entries);
    auto pin2net = pin2net_map.detach().to(torch::kCPU, torch::kLong).reshape({-1});
    auto valid_pin = (pins >= 0) & (pins < pin2net.numel());
    if (valid_pin.any().item<bool>()) {
      auto nets = pin2net.index_select(0, pins.index({valid_pin}));
      auto valid_net = (nets >= 0) & (nets < nw_cpu.numel());
      if (valid_net.any().item<bool>()) {
        auto crit_edge = nw_cpu.index_select(0, nets.index({valid_net})) > (1.0 + 1.0e-6);
        if (crit_edge.any().item<bool>()) {
          auto crit_nodes = std::get<0>(torch::_unique(
              node_ids.index({valid_pin}).index({valid_net}).index({crit_edge})));
          node_max_disp.index_fill_(0, crit_nodes, std::max(0.0, critical_max_disp_rows) * row_h);
        }
      }
    }
  }

  if (!seq_idx.empty()) {
    auto seq_tensor = torch::tensor(seq_idx, torch::kLong);
    const double seq_limit = std::max(0.0, sequential_max_disp_rows) * row_h;
    auto existing = node_max_disp.index_select(0, seq_tensor);
    auto updated = torch::where(existing >= 0.0, existing.clamp_max(seq_limit), torch::full_like(existing, seq_limit));
    node_max_disp.index_put_({seq_tensor}, updated);
  }

  if (!locked_idx.empty()) {
    auto lock_tensor = torch::tensor(locked_idx, torch::kLong);
    node_max_disp.index_fill_(0, lock_tensor, 0.0);
  }

  const int64_t num_limited = (node_max_disp >= 0.0).sum().item<int64_t>();
  if (num_limited == 0) return {torch::Tensor(), 0};
  return {node_max_disp.to(device, dtype).contiguous(), num_limited};
}

std::tuple<torch::Tensor, std::optional<ops::StarPairCSR>, DetailedPlaceGuidanceSummary>
compute_detailed_place_star_tdp_guidance(
    const torch::Tensor& grad_delay_pin,
    const torch::Tensor& grad_load_pin,
    const torch::Tensor& flat_net2pin_map,
    const torch::Tensor& flat_net2pin_start_map,
    const torch::Tensor& net2driver_pin_map,
    const torch::Tensor& pin2node_map,
    int64_t num_movable_nodes,
    const torch::Tensor& pin_caps,
    const torch::Tensor& grad_delay_cap_pin,
    double r_unit,
    double c_unit,
    double coordinate_to_um,
    double row_height,
    std::optional<double> wns,
    double max_weight,
    double quantile,
    std::optional<int64_t> ignore_net_degree,
    const std::vector<int32_t>* clock_net_ids,
    bool zero_clock_net_weight,
    torch::ScalarType dtype,
    torch::Device device,
    double slack_margin_ps) {
  torch::NoGradGuard no_grad;
  auto starts = flat_net2pin_start_map.detach().to(torch::kCPU, torch::kLong).reshape({-1});
  const int64_t num_nets = std::max<int64_t>(0, starts.numel() - 1);
  const bool use_star_pairs = net2driver_pin_map.defined() && net2driver_pin_map.numel() > 0
      && pin2node_map.defined() && pin2node_map.numel() > 0 && num_movable_nodes > 0;

  DetailedPlaceGuidanceSummary summary;
  summary.mode = "star_tdp";
  summary.num_nets = num_nets;
  if (num_nets == 0) {
    summary.status = "empty";
    return {torch::empty({0}, torch::TensorOptions().dtype(dtype).device(device)), std::nullopt, summary};
  }

  auto net_weights = torch::ones({num_nets}, torch::kFloat64);
  const double max_w = std::max(1.0, max_weight);
  const double extra_cap = max_w - 1.0;
  const double q = std::clamp(quantile, 0.5, 1.0);
  double r_u = std::max(0.0, r_unit);
  double c_u = std::max(0.0, c_unit);
  if (r_u == 0.0 && c_u == 0.0) {
    r_u = 1.0;
    c_u = 1.0;
  }
  double pos_per_um = coordinate_to_um;
  if (!std::isfinite(pos_per_um) || pos_per_um <= 1.0e-12) pos_per_um = 1.0;
  const double um_per_pos = 1.0 / pos_per_um;

  auto kd = grad_delay_pin.detach().to(torch::kCPU, torch::kFloat64).reshape({-1}).clamp_min(0.0);
  auto bl = grad_load_pin.detach().to(torch::kCPU, torch::kFloat64).reshape({-1}).clamp_min(0.0);
  int64_t num_pins = std::min(kd.numel(), bl.numel());

  torch::Tensor res_sens_pin;
  if (grad_delay_cap_pin.defined() && grad_delay_cap_pin.numel() > 0) {
    auto kd_cap = grad_delay_cap_pin.detach().to(torch::kCPU, torch::kFloat64).reshape({-1}).clamp_min(0.0);
    num_pins = std::min(num_pins, kd_cap.numel());
    res_sens_pin = r_u * kd_cap.slice(0, 0, num_pins);
  } else if (pin_caps.defined() && pin_caps.numel() > 0) {
    auto caps = pin_caps.detach().to(torch::kCPU, torch::kFloat64).reshape({-1}).clamp_min(0.0);
    num_pins = std::min(num_pins, caps.numel());
    res_sens_pin = r_u * caps.slice(0, 0, num_pins) * kd.slice(0, 0, num_pins);
  } else {
    res_sens_pin = r_u * kd.slice(0, 0, num_pins);
  }
  auto cap_sens_pin = c_u * bl.slice(0, 0, num_pins);
  cap_sens_pin = torch::where(torch::isfinite(cap_sens_pin), cap_sens_pin, torch::zeros_like(cap_sens_pin));
  res_sens_pin = torch::where(torch::isfinite(res_sens_pin), res_sens_pin, torch::zeros_like(res_sens_pin));

  auto flat_pins = flat_net2pin_map.detach().to(torch::kCPU, torch::kLong).reshape({-1});
  auto degrees = starts.slice(0, 1, num_nets + 1) - starts.slice(0, 0, num_nets);
  auto eligible = degrees >= 2;
  if (ignore_net_degree && *ignore_net_degree > 0) {
    eligible = eligible & (degrees < *ignore_net_degree);
  }

  const int64_t total_entries = starts[num_nets].item<int64_t>();
  auto net_cap_sens = torch::zeros({num_nets}, torch::kFloat64);
  auto net_total_sens = torch::zeros({num_nets}, torch::kFloat64);
  torch::Tensor net_ids_per_entry;
  torch::Tensor flat_pins_slice;
  if (total_entries > 0 && num_pins > 0) {
    flat_pins_slice = flat_pins.slice(0, 0, total_entries);
    net_ids_per_entry = torch::repeat_interleave(torch::arange(num_nets, torch::kLong), degrees);
    auto valid_pin = (flat_pins_slice >= 0) & (flat_pins_slice < num_pins);
    if (valid_pin.any().item<bool>()) {
      auto vp_nets = net_ids_per_entry.index({valid_pin});
      auto vp_pins = flat_pins_slice.index({valid_pin});
      net_cap_sens.scatter_add_(0, vp_nets, cap_sens_pin.index_select(0, vp_pins));
      net_total_sens.scatter_add_(0, vp_nets,
                                  cap_sens_pin.index_select(0, vp_pins) + res_sens_pin.index_select(0, vp_pins));
    }
  }

  std::vector<int64_t> clk_idx;
  if (zero_clock_net_weight && clock_net_ids != nullptr && !clock_net_ids->empty()) {
    for (int32_t nid : *clock_net_ids) {
      if (nid >= 0 && nid < num_nets) clk_idx.push_back(nid);
    }
    if (!clk_idx.empty()) {
      auto idx = torch::tensor(clk_idx, torch::kLong);
      net_cap_sens.index_fill_(0, idx, 0.0);
      net_total_sens.index_fill_(0, idx, 0.0);
      eligible.index_fill_(0, idx, false);
    }
  }

  const double ref_wns = (wns && std::isfinite(*wns)) ? *wns : -1.0;
  const double eff_margin = (std::isfinite(slack_margin_ps) && slack_margin_ps > 0.0) ? slack_margin_ps : 0.0;
  auto pos_mask = eligible & (net_total_sens > 0.0);
  const int64_t num_pos_nets = pos_mask.sum().item<int64_t>();
  double sens_ref = 0.0;
  std::optional<ops::StarPairCSR> star_pairs;
  int64_t num_unique_pairs = 0;
  double max_a_actual = 0.0;
  double max_b_actual = 0.0;

  if (ref_wns < eff_margin && extra_cap > 0.0 && num_pos_nets > 0) {
    auto pos_vals = net_total_sens.index({pos_mask});
    sens_ref = (num_pos_nets >= 4) ? torch::quantile(pos_vals, q).item<double>()
                                   : pos_vals.max().item<double>();
    if (sens_ref > 1.0e-30) {
      const double scale_um = extra_cap / sens_ref;
      // Preserve resistive + capacitive sensitivity in net_weights (especially on
      // medium/high-fanout deg >= 4 critical nets) so ISM, KReorder, and net_weights
      // GlobalSwap tighten high-cap subnets without quadratic star_pairs blowups.
      torch::Tensor net_sens_for_weights;
      if (use_star_pairs) {
        const auto shared_fo = degrees >= 3;
        const auto blended = net_cap_sens + 0.5 * (net_total_sens - net_cap_sens);
        net_sens_for_weights = torch::where(shared_fo, net_total_sens, blended);
      } else {
        net_sens_for_weights = net_total_sens;
      }
      auto extra_w = (scale_um * net_sens_for_weights).clamp(0.0, extra_cap);
      net_weights = torch::where(eligible, 1.0 + extra_w, torch::ones_like(net_weights));

      if (use_star_pairs && flat_pins_slice.defined() && net_ids_per_entry.defined()) {
        std::tie(star_pairs, num_unique_pairs, max_a_actual, max_b_actual) = build_star_pair_csr(
            flat_pins_slice, net_ids_per_entry, eligible, degrees, net2driver_pin_map, pin2node_map,
            num_nets, num_pins, num_movable_nodes, kd, res_sens_pin, cap_sens_pin, scale_um, extra_cap,
            r_u, c_u, um_per_pos, row_height, dtype, device);
      }
    }
  }

  if (!clk_idx.empty()) {
    net_weights.index_fill_(0, torch::tensor(clk_idx, torch::kLong), 0.0);
  }

  auto weighted_mask = net_weights > (1.0 + 1.0e-6);
  summary.status = (weighted_mask.any().item<bool>() || num_unique_pairs > 0) ? "active" : "unit";
  summary.num_negative_nets = num_pos_nets;
  summary.num_weighted_nets = weighted_mask.sum().item<int64_t>();
  summary.num_star_pairs = num_unique_pairs;
  summary.max_star_pair_a = max_a_actual;
  summary.max_star_pair_b = max_b_actual;
  summary.wns = ref_wns;
  summary.sens_ref = sens_ref;
  summary.max_weight_actual = net_weights.max().item<double>();
  summary.mean_weight = net_weights.mean().item<double>();
  return {net_weights.to(device, dtype).contiguous(), std::move(star_pairs), summary};
}

std::pair<torch::Tensor, DetailedPlaceGuidanceSummary> compute_detailed_place_star_tdp_net_weights(
    const torch::Tensor& grad_delay_pin,
    const torch::Tensor& grad_load_pin,
    const torch::Tensor& flat_net2pin_map,
    const torch::Tensor& flat_net2pin_start_map,
    const torch::Tensor& pin_caps,
    double r_unit,
    double c_unit,
    std::optional<double> wns,
    double max_weight,
    double quantile,
    std::optional<int64_t> ignore_net_degree,
    const std::vector<int32_t>* clock_net_ids,
    bool zero_clock_net_weight,
    torch::ScalarType dtype,
    torch::Device device,
    double slack_margin_ps) {
  auto [weights, _, summary] = compute_detailed_place_star_tdp_guidance(
      grad_delay_pin, grad_load_pin, flat_net2pin_map, flat_net2pin_start_map,
      /*net2driver_pin_map=*/{}, /*pin2node_map=*/{}, /*num_movable_nodes=*/0,
      pin_caps, /*grad_delay_cap_pin=*/{}, r_unit, c_unit, /*coordinate_to_um=*/1.0,
      /*row_height=*/1.0, wns, max_weight, quantile, ignore_net_degree, clock_net_ids,
      zero_clock_net_weight, dtype, device);
  return {std::move(weights), std::move(summary)};
}

double compute_dp_adaptive_tau_ps(double wns_ps) {
  const double neg_mag = (std::isfinite(wns_ps) && wns_ps < 0.0) ? std::abs(wns_ps) : 0.0;
  return std::clamp(0.10 * neg_mag, 10.0, 80.0);
}

double compute_dp_slack_margin_ps(double clock_period_ps) {
  if (std::isfinite(clock_period_ps) && clock_period_ps > 1.0) {
    return std::max(200.0, 0.10 * clock_period_ps);
  }
  return 200.0;
}

void invalidate_dp_exact_egr_cache() {
  g_dp_exact_egr_route_epoch.fetch_add(1, std::memory_order_acq_rel);
  g_dp_exact_egr_cache.valid = false;
  g_dp_exact_egr_cache.ref_pos_cpu = torch::Tensor();
}

uint64_t current_dp_exact_egr_route_epoch() {
  return g_dp_exact_egr_route_epoch.load(std::memory_order_acquire);
}

bool is_dp_exact_egr_cache_compatible(
    const DpExactEgrCacheKey& cached_key,
    const DpExactEgrCacheKey& live_key,
    const torch::Tensor& cached_pos_cpu,
    const torch::Tensor& live_pos,
    int64_t num_movable,
    double row_height,
    double max_mean_disp_rows,
    double max_moved_frac) {
  if (!(cached_key == live_key)) return false;
  if (!cached_pos_cpu.defined() || !live_pos.defined()) return false;
  if (cached_pos_cpu.numel() != live_pos.numel() || (cached_pos_cpu.numel() % 2) != 0) return false;
  const int64_t total_nodes = cached_pos_cpu.numel() / 2;
  const int64_t check_n = std::min(std::max<int64_t>(0, num_movable), total_nodes);
  if (check_n == 0) return true;
  auto live_cpu = live_pos.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  auto ref_cpu = cached_pos_cpu.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const double* lx = live_cpu.data_ptr<double>();
  const double* ly = lx + total_nodes;
  const double* rx = ref_cpu.data_ptr<double>();
  const double* ry = rx + total_nodes;
  const double rh = (std::isfinite(row_height) && row_height > 1.0e-9) ? row_height : 1.0;
  const double move_eps = 0.25 * rh;
  double sum_disp = 0.0;
  int64_t moved_cnt = 0;
  for (int64_t i = 0; i < check_n; ++i) {
    const double d = std::abs(lx[i] - rx[i]) + std::abs(ly[i] - ry[i]);
    if (!std::isfinite(d)) return false;
    sum_disp += d;
    if (d > move_eps) ++moved_cnt;
  }
  const double mean_disp = sum_disp / static_cast<double>(check_n);
  const double moved_frac = static_cast<double>(moved_cnt) / static_cast<double>(check_n);
  return (mean_disp <= max_mean_disp_rows * rh) && (moved_frac <= max_moved_frac);
}

StarTdpAdjointOutputs evaluate_star_tdp_adjoints(
    PlaceObj& model,
    const PlaceOptConfig& cfg,
    const MacroPlaceDB& placedb,
    PlaceDataCollection& data,
    PlaceOpCollection& ops,
    const torch::Tensor& pos,
    const std::string& stage_label) {
  TORCH_CHECK(ops.timing_propagation_op && ops.elmore_delay_op,
              "star_tdp DP weighting requires timing_propagation_op and elmore_delay_op");
  auto& timing_op = *ops.timing_propagation_op;
  auto& elmore_op = *ops.elmore_delay_op;

  ops::RCValues rc_vals;
  torch::Tensor c_base, c_rise, c_fall;
  TimingGeometry geom;
  bool egr_calibrated = false;
  bool egr_cache_hit = false;
  double egr_r_scale = 1.0;
  double egr_c_scale = 1.0;
  {
    torch::NoGradGuard no_grad;
    geom = model.timing_geometry_for_pos(pos.detach());
    auto pin_caps = model.pin_caps_op(data.sizing.inst_libcell_offset, data);
    const auto elmore_dev = geom.new_x.device();
    c_base = pin_caps[0].detach().to(elmore_dev);
    c_rise = pin_caps[1].detach().to(elmore_dev);
    c_fall = pin_caps[2].detach().to(elmore_dev);
    if (placedb.gr_sizing) {
      rc_vals = elmore_op.forward(c_base, c_rise, c_fall);
    } else {
      rc_vals = elmore_op.forward(
          geom.new_x, geom.new_y,
          data.conn.net_flat_topo_sort, data.conn.net_flat_topo_sort_start,
          data.conn.pin_fa, data.conn.flat_pin_to_start,
          data.conn.flat_pin_to, data.conn.flat_pin_from,
          c_base, c_rise, c_fall);

      if (cfg.timing.star.exact_egr_rc_calibration && ops.pin_pos_op) {
        const int64_t np = rc_vals.delays[1].numel();
        const DpExactEgrCacheKey live_key{
            &placedb,
            placedb.topology_generation,
            np,
            static_cast<int64_t>(placedb.num_nets()),
            compute_dp_sizing_signature(data.sizing.inst_libcell_offset, c_base),
            compute_dp_rc_model_signature(cfg, placedb, elmore_op.r_unit, elmore_op.c_unit),
            current_dp_exact_egr_route_epoch(),
            ops::resolve_exact_egr_rc_inputs(cfg, placedb)};
        const bool reuse_wave_cache =
            (stage_label == "post_crit_hop_wave" || stage_label == "post_crit_chain_wave")
            && g_dp_exact_egr_cache.valid
            && is_dp_exact_egr_cache_compatible(
                g_dp_exact_egr_cache.key, live_key, g_dp_exact_egr_cache.ref_pos_cpu,
                pos, placedb.num_movable_nodes(), placedb.row_height);
        if (reuse_wave_cache) {
          egr_cache_hit = true;
          for (size_t m = 1; m <= 2; ++m) {
            rc_vals.loads[m] = rc_vals.loads[m] * g_dp_exact_egr_cache.load_scale[m].to(rc_vals.loads[m].device(), rc_vals.loads[m].scalar_type());
            rc_vals.delays[m] = rc_vals.delays[m] * g_dp_exact_egr_cache.delay_scale[m].to(rc_vals.delays[m].device(), rc_vals.delays[m].scalar_type());
            rc_vals.impulses[m] = rc_vals.impulses[m] * g_dp_exact_egr_cache.impulse_scale[m].to(rc_vals.impulses[m].device(), rc_vals.impulses[m].scalar_type());
          }
          egr_r_scale = g_dp_exact_egr_cache.mean_r_scale;
          egr_c_scale = g_dp_exact_egr_cache.mean_c_scale;
          egr_calibrated = true;
        } else {
          const auto pin_pos = (*ops.pin_pos_op)(pos.detach());
          ops::RCModes caps_cal{
              c_base.detach().to(pin_pos.device(), pin_pos.scalar_type()),
              c_rise.detach().to(pin_pos.device(), pin_pos.scalar_type()),
              c_fall.detach().to(pin_pos.device(), pin_pos.scalar_type())};
          auto cal = ops::compute_exact_egr_star_tdp_calibration(cfg, placedb, pin_pos, caps_cal, rc_vals);
          if (cal.active) {
            // Compute mean 3D layer R/C scale factors vs 2D Steiner unit R/C.
            double r_sum = 0.0, c_sum = 0.0;
            int64_t rc_cnt = 0;
            const auto& sc = cal.seg_rc_cal;
            const double base_r = std::max(elmore_op.r_unit, 1.0e-12);
            const double base_c = std::max(elmore_op.c_unit, 1.0e-12);
            const size_t n_valid = sc.net_valid.size();
            for (size_t i = 0; i < n_valid; ++i) {
              if (!sc.net_valid[i]) continue;
              if (i < sc.net_r_x.size() && i < sc.net_r_y.size() && i < sc.net_c_x.size() && i < sc.net_c_y.size()) {
                const double r_net = 0.5 * (sc.net_r_x[i] + sc.net_r_y[i]);
                const double c_net = 0.5 * (sc.net_c_x[i] + sc.net_c_y[i]);
                if (std::isfinite(r_net) && r_net > 0.0 && std::isfinite(c_net) && c_net > 0.0) {
                  r_sum += std::clamp(r_net / base_r, 0.5, 4.0);
                  c_sum += std::clamp(c_net / base_c, 0.5, 4.0);
                  ++rc_cnt;
                }
              }
            }
            if (rc_cnt > 0) {
              egr_r_scale = std::clamp(r_sum / static_cast<double>(rc_cnt), 0.5, 4.0);
              egr_c_scale = std::clamp(c_sum / static_cast<double>(rc_cnt), 0.5, 4.0);
            }
            auto ratio_tensor = [](const torch::Tensor& num, const torch::Tensor& den) {
              const auto n_f = num.detach().to(torch::kCPU, torch::kFloat32);
              const auto d_f = den.detach().to(torch::kCPU, torch::kFloat32);
              const auto valid = (d_f.abs() > 1.0e-12f) & torch::isfinite(n_f) & torch::isfinite(d_f);
              const auto safe_d = torch::where(valid, d_f, torch::ones_like(d_f));
              const auto r = (n_f / safe_d).clamp(0.5f, 4.0f);
              return torch::where(valid, r, torch::ones_like(r)).contiguous();
            };
            g_dp_exact_egr_cache.key = live_key;
            g_dp_exact_egr_cache.ref_pos_cpu = pos.detach().to(torch::kCPU, torch::kFloat64).clone().contiguous();
            for (size_t m = 1; m <= 2; ++m) {
              g_dp_exact_egr_cache.load_scale[m] = ratio_tensor(cal.teacher_rc.loads[m], rc_vals.loads[m]);
              g_dp_exact_egr_cache.delay_scale[m] = ratio_tensor(cal.teacher_rc.delays[m], rc_vals.delays[m]);
              g_dp_exact_egr_cache.impulse_scale[m] = ratio_tensor(cal.teacher_rc.impulses[m], rc_vals.impulses[m]);
            }
            g_dp_exact_egr_cache.mean_r_scale = egr_r_scale;
            g_dp_exact_egr_cache.mean_c_scale = egr_c_scale;
            g_dp_exact_egr_cache.valid = true;
            rc_vals = std::move(cal.teacher_rc);
            egr_calibrated = true;
          }
        }
      }
    }
  }

  auto make_leaf = [&](const torch::Tensor& t) {
    return t.detach().to(timing_op.device, timing_op.dtype).clone().requires_grad_(true);
  };
  const ops::TimingPair impulses_probe{
      rc_vals.impulses[1].detach().to(timing_op.device, timing_op.dtype),
      rc_vals.impulses[2].detach().to(timing_op.device, timing_op.dtype)};

  // Probe live WNS on calibrated 3D RC to derive adaptive tau_ps and T_clk-proportional margin.
  double wns_probe = 0.0;
  double t_clk_ps = 0.0;
  {
    torch::NoGradGuard no_grad;
    const ops::TimingPair delays_probe{
        rc_vals.delays[1].detach().to(timing_op.device, timing_op.dtype),
        rc_vals.delays[2].detach().to(timing_op.device, timing_op.dtype)};
    const ops::TimingPair loads_probe{
        rc_vals.loads[1].detach().to(timing_op.device, timing_op.dtype),
        rc_vals.loads[2].detach().to(timing_op.device, timing_op.dtype)};
    std::optional<EarlyRCInputs> early_rc;
    if (timing_op.hold_rc) {
      early_rc = timing_op.hold_rc->evaluate(model, geom.new_x, geom.new_y, c_base);
    }
    const auto probe_m = timing_op.forward(delays_probe, impulses_probe, loads_probe,
                                           to_string(cfg.timing.timing_surrogate_mode),
                                           early_rc ? &*early_rc : nullptr);
    wns_probe = probe_m.wns.defined() ? probe_m.wns.detach().cpu().item<double>() : 0.0;
    if (const auto t_ref = ops::estimate_timer_period_scale(timing_op.pin_rRAT, timing_op.pin_fRAT)) {
      if (std::isfinite(*t_ref) && *t_ref > 1.0) t_clk_ps = *t_ref;
    }
  }

  const double forward_tau_ps =
      (cfg.timing.timing_aggregation_tau_ps > 0.0) ? cfg.timing.timing_aggregation_tau_ps : 2.0;
  const double tau_ps = compute_dp_adaptive_tau_ps(wns_probe);
  const double base_margin_ps = compute_dp_slack_margin_ps(t_clk_ps);
  // Continuously taper the positive setup-margin shift to 0 as WNS deepens below -base_margin_ps:
  // at WNS==0 (unit-blind cases) full margin protects [0, +base_margin_ps] paths; on deep-WNS
  // dies (e.g. -1155ps), adaptive tau_ps already covers 100% of failing nets without lighting up
  // >90% of the chip as disp_limited.
  const double eff_setup_margin_ps = std::max(0.0, base_margin_ps + std::min(0.0, wns_probe));
  const ops::TimingPair delays_leaf{make_leaf(rc_vals.delays[1]), make_leaf(rc_vals.delays[2])};
  const ops::TimingPair loads_leaf{make_leaf(rc_vals.loads[1]), make_leaf(rc_vals.loads[2])};
  const ops::TimingPair impulses_leaf{make_leaf(rc_vals.impulses[1]), make_leaf(rc_vals.impulses[2])};

  // Straight-through VJP temperature: keep forward arrival merges at physical forward_tau_ps
  // (~2ps, eliminating ~27ps/level smooth-max bias on WNS/TNS/pin_slack) while running the
  // backward VJP merge at full adaptive tau_ps so 100% of failing branches receive adjoints.
  ops::StarTimingAdjoint dp_adjoint(forward_tau_ps, /*drift_temperature=*/true, /*step_normalize=*/false,
                                    /*reference_interval=*/15.0, /*endpoint_boundary_margin=*/false);
  dp_adjoint.restore_tau(tau_ps);
  dp_adjoint.begin();

  ops::TimingMetrics metrics;
  torch::autograd::variable_list grads(6);
  {
    torch::AutoGradMode grad_guard(true);
    DpSetupMarginGuard margin_guard(timing_op, std::max(timing_op.timing_setup_margin_ps, eff_setup_margin_ps));
    DpSnapshotAdjointGuard adj_guard(timing_op, &dp_adjoint);
    std::optional<EarlyRCInputs> early_rc;
    if (timing_op.hold_rc) {
      early_rc = timing_op.hold_rc->evaluate(model, geom.new_x, geom.new_y, c_base);
    }
    metrics = timing_op.forward(delays_leaf, impulses_leaf, loads_leaf,
                                to_string(cfg.timing.timing_surrogate_mode),
                                early_rc ? &*early_rc : nullptr);
    auto loss = (dp_adjoint.soft_tns.defined() && dp_adjoint.soft_tns.requires_grad())
        ? dp_adjoint.soft_tns
        : -metrics.tns;
    if (loss.defined() && loss.requires_grad()) {
      grads = torch::autograd::grad(
          {loss},
          {delays_leaf[0], delays_leaf[1], loads_leaf[0], loads_leaf[1], impulses_leaf[0], impulses_leaf[1]},
          {}, /*retain_graph=*/false, /*create_graph=*/false, /*allow_unused=*/true);
    }
  }
  dp_adjoint.finish();

  auto pos_grad = [](const torch::Tensor& g, const torch::Tensor& ref) {
    if (!g.defined()) return torch::zeros_like(ref, torch::kFloat64);
    auto f = g.detach().to(torch::kFloat64);
    return torch::where(torch::isfinite(f), f, torch::zeros_like(f)).clamp_min(0.0);
  };
  auto g_dr = pos_grad(grads[0], delays_leaf[0]);
  auto g_df = pos_grad(grads[1], delays_leaf[1]);
  auto g_lr = pos_grad(grads[2], loads_leaf[0]);
  auto g_lf = pos_grad(grads[3], loads_leaf[1]);
  // Fold second-moment impulse-through-slew sensitivity (dI/dD = 2*D for resistive branches)
  // into per-pin delay adjoints so loaded resistive nets receive full slew-propagation pull.
  if (cfg.timing.star.exact_egr_rc_calibration && grads.size() >= 6) {
    auto g_ir = pos_grad(grads[4], impulses_leaf[0]);
    auto g_if = pos_grad(grads[5], impulses_leaf[1]);
    auto d_r = rc_vals.delays[1].detach().to(g_dr.device(), torch::kFloat64).clamp_min(0.0);
    auto d_f = rc_vals.delays[2].detach().to(g_df.device(), torch::kFloat64).clamp_min(0.0);
    g_dr = g_dr + (2.0 * d_r * g_ir);
    g_df = g_df + (2.0 * d_f * g_if);
  }

  StarTdpAdjointOutputs out;
  out.wns = metrics.wns.defined() ? metrics.wns.detach().cpu().item<double>() : 0.0;
  out.tns = metrics.tns.defined() ? metrics.tns.detach().cpu().item<double>() : 0.0;
  out.grad_delay_pin = g_dr + g_df;
  out.grad_load_pin = g_lr + g_lf;
  {
    auto ps = timing_op.get_pin_slack();
    if (ps.defined() && ps.numel() > 0) {
      out.pin_slack = ps.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    }
  }

  auto c_r_f64 = c_rise.detach().to(g_dr.device(), torch::kFloat64).clamp_min(0.0);
  auto c_f_f64 = c_fall.detach().to(g_df.device(), torch::kFloat64).clamp_min(0.0);
  const int64_t n_cap = std::min({g_dr.numel(), c_r_f64.numel(), c_f_f64.numel()});
  out.grad_delay_cap_pin = torch::zeros_like(out.grad_delay_pin);
  if (n_cap > 0) {
    out.grad_delay_cap_pin.slice(0, 0, n_cap).copy_(
        g_dr.slice(0, 0, n_cap) * c_r_f64.slice(0, 0, n_cap)
        + g_df.slice(0, 0, n_cap) * c_f_f64.slice(0, 0, n_cap));
  }
  out.r_unit = elmore_op.r_unit * egr_r_scale;
  out.c_unit = elmore_op.c_unit * egr_c_scale;
  const double sf = elmore_op.scale_factor > 0.0 ? elmore_op.scale_factor : cfg.geometry.scale_factor;
  const double dbu = elmore_op.dbu > 0.0 ? elmore_op.dbu : placedb.dbu;
  out.coordinate_to_um = sf * dbu;
  out.clock_period_ps = t_clk_ps;
  out.tau_ps = tau_ps;
  out.slack_margin_ps = base_margin_ps;
  out.egr_calibrated = egr_calibrated;
  out.egr_cache_hit = egr_cache_hit;
  out.egr_c_scale = egr_c_scale;
  return out;
}

std::pair<std::optional<ops::DetailedPlaceGuidance>, DetailedPlaceGuidanceSummary>
evaluate_detailed_place_guidance(
    PlaceObj* model,
    const PlaceOptConfig& cfg,
    const MacroPlaceDB& placedb,
    PlaceDataCollection& data,
    PlaceOpCollection& ops,
    const torch::Tensor& pos,
    const std::string& stage_label,
    const std::function<void(const torch::Tensor&)>& refresh_topology_fn) {
  g_last_dp_eval_wns_tns.reset();
  g_last_dp_eval_pin_slack = torch::Tensor();
  g_last_dp_eval_clock_period_ps = 0.0;
  DetailedPlaceGuidanceSummary summary;
  summary.mode = to_string(cfg.gp.detailed_place_timing_weight_mode);
  if (!cfg.gp.detailed_place_timing_weight_flag) {
    summary.status = "disabled";
    return {std::nullopt, summary};
  }
  if (!ops.timing_propagation_op || !model) {
    summary.status = "no_timing_op";
    return {std::nullopt, summary};
  }

  const auto started = std::chrono::steady_clock::now();
  const bool star_mode = cfg.gp.detailed_place_timing_weight_mode == DetailedPlaceTimingWeightMode::StarTdp;
  const bool prev_use_timing_obj = model->use_timing_obj;
  DpQuietTimingGuard quiet(*ops.timing_propagation_op, /*need_full_slack=*/true);

  double wns_val = 0.0;
  double tns_val = 0.0;
  double eval_clk_period_ps = 0.0;
  double eval_slack_margin_ps = 200.0;
  torch::Tensor pin_slack;
  std::optional<StarTdpAdjointOutputs> star_adjoints;

  try {
    {
      torch::NoGradGuard no_grad;
      // Ensure single-row movable pin_offset_y matches the row vertical-flip parity of `pos`
      // before PinPos, SteinerTopo, ElmoreDelay, ExactEgr RC, and StarTdp adjoints evaluate it.
      sync_row_parity_pin_offsets(placedb, data, pos);
      if (refresh_topology_fn) {
        refresh_topology_fn(pos.detach());
      } else if (ops.steiner_topo_op && ops.pin_pos_op) {
        auto pin_pos_cpu = (*ops.pin_pos_op)(pos).detach().to(torch::kCPU).contiguous();
        ops.steiner_topo_op->rebuild_tree(pin_pos_cpu);
        data.conn.net_flat_topo_sort = ops.steiner_topo_op->net_flat_topo_sort;
        data.conn.net_flat_topo_sort_start = ops.steiner_topo_op->net_flat_topo_sort_start;
        data.conn.pin_fa = ops.steiner_topo_op->pin_fa;
        data.conn.flat_pin_to = ops.steiner_topo_op->flat_pin_to;
        data.conn.flat_pin_to_start = ops.steiner_topo_op->flat_pin_to_start;
        data.conn.flat_pin_from = ops.steiner_topo_op->flat_pin_from;
      }
      model->clear_timing_geometry_cache();
    }

    model->use_timing_obj = false;
    if (star_mode) {
      star_adjoints = evaluate_star_tdp_adjoints(*model, cfg, placedb, data, ops, pos, stage_label);
      wns_val = star_adjoints->wns;
      tns_val = star_adjoints->tns;
      pin_slack = star_adjoints->pin_slack;
      eval_clk_period_ps = star_adjoints->clock_period_ps;
      eval_slack_margin_ps = star_adjoints->slack_margin_ps;
    } else {
      torch::NoGradGuard no_grad;
      auto m = model->timing_obj(pos.detach());
      wns_val = m.wns.defined() ? m.wns.detach().cpu().item<double>() : 0.0;
      tns_val = m.tns.defined() ? m.tns.detach().cpu().item<double>() : 0.0;
      pin_slack = ops.timing_propagation_op->get_pin_slack();
      if (const auto t_ref = ops::estimate_timer_period_scale(ops.timing_propagation_op->pin_rRAT,
                                                              ops.timing_propagation_op->pin_fRAT)) {
        if (std::isfinite(*t_ref) && *t_ref > 1.0) eval_clk_period_ps = *t_ref;
      }
      eval_slack_margin_ps = compute_dp_slack_margin_ps(eval_clk_period_ps);
    }
    model->use_timing_obj = prev_use_timing_obj;
  } catch (const std::exception& exc) {
    model->use_timing_obj = prev_use_timing_obj;
    const std::string_view message(exc.what());
    if (message.starts_with("strict_captbl:") || message.starts_with("cannot read sizer configuration:")) throw;
    std::clog << "WARNING: DetailedPlace timing weight evaluation (" << stage_label
              << ", mode=" << summary.mode << ") failed; falling back to unweighted DP: "
              << exc.what() << "\n";
    summary.status = "error";
    summary.error = exc.what();
    return {std::nullopt, summary};
  }

  const bool zero_clk = cfg.gp.detailed_place_zero_clock_net_weight_flag;
  const bool lock_clk = cfg.gp.detailed_place_lock_clock_tree_flag;
  const double seq_max_disp_rows = cfg.gp.detailed_place_sequential_max_disp_rows;
  std::vector<int32_t> clk_ids;
  if (zero_clk || lock_clk || seq_max_disp_rows >= 0.0) {
    clk_ids = placedb.clock_net_ids();
  }

  const auto& net2driver = data.timing.net2driver_pin_map;
  const auto& pin2node = data.conn.pin2node_map;
  const int64_t num_movable = placedb.num_movable_nodes();
  const auto ignore_deg = cfg.geometry.ignore_net_degree > 0.0
      ? std::optional<int64_t>(static_cast<int64_t>(cfg.geometry.ignore_net_degree))
      : std::nullopt;

  ops::DetailedPlaceGuidance guidance;
  if (star_mode && star_adjoints) {
    const double eff_max_weight =
        (cfg.timing.star.exact_egr_rc_calibration && std::isfinite(wns_val) && wns_val < -100.0)
            ? std::max(cfg.gp.detailed_place_net_weight_max, 8.0)
            : cfg.gp.detailed_place_net_weight_max;
    std::tie(guidance.net_weights, guidance.star_pairs, summary) =
        compute_detailed_place_star_tdp_guidance(
            star_adjoints->grad_delay_pin, star_adjoints->grad_load_pin,
            data.conn.flat_net2pin_map, data.conn.flat_net2pin_start_map,
            net2driver, pin2node, num_movable,
            /*pin_caps=*/{}, star_adjoints->grad_delay_cap_pin,
            star_adjoints->r_unit, star_adjoints->c_unit, star_adjoints->coordinate_to_um,
            static_cast<double>(placedb.row_height), wns_val,
            eff_max_weight, /*quantile=*/0.95,
            ignore_deg, &clk_ids, zero_clk, pos.scalar_type(), pos.device(),
            eval_slack_margin_ps);
  } else {
    std::tie(guidance.net_weights, summary) = compute_detailed_place_net_weights(
        pin_slack, data.conn.flat_net2pin_map, data.conn.flat_net2pin_start_map,
        wns_val, cfg.gp.detailed_place_net_weight_max,
        cfg.gp.detailed_place_net_weight_exponent,
        cfg.gp.detailed_place_net_weight_slack_margin_ratio,
        ignore_deg, &clk_ids, zero_clk, pos.scalar_type(), pos.device());
  }

  std::vector<int64_t> locked_clock_nodes;
  if (lock_clk) {
    locked_clock_nodes = find_movable_clock_tree_nodes(
        clk_ids, net2driver, pin2node,
        data.conn.flat_node2pin_map, data.conn.flat_node2pin_start_map,
        data.conn.pin2net_map, num_movable);
  }
  std::vector<int64_t> sequential_clock_nodes;
  if (seq_max_disp_rows >= 0.0) {
    sequential_clock_nodes = find_movable_clock_sink_nodes(
        clk_ids, data.conn.flat_node2pin_map, data.conn.flat_node2pin_start_map,
        data.conn.pin2net_map, num_movable, &locked_clock_nodes);
  }
  // When ExactEgr StarTdp is active and no explicit critical displacement limit is set,
  // bound weighted timing-critical cells to a 4-row local envelope so ISM/GlobalSwap
  // cannot fling near-critical negative-slack cells outside the sparse star_pairs subset
  // across the die (eliminating full-pass DP rollbacks while leaving non-critical cells free).
  const double crit_max_disp_rows =
      (cfg.timing.star.exact_egr_rc_calibration &&
       cfg.gp.detailed_place_critical_max_disp_rows < 0.0 &&
       summary.num_weighted_nets > 0 &&
       std::isfinite(wns_val) && wns_val < eval_slack_margin_ps)
          ? 4.0
          : cfg.gp.detailed_place_critical_max_disp_rows;
  int64_t num_disp_limited = 0;
  std::tie(guidance.node_max_disp, num_disp_limited) = compute_detailed_place_node_max_disp(
      guidance.net_weights, data.conn.flat_node2pin_map, data.conn.flat_node2pin_start_map,
      data.conn.pin2net_map, num_movable, static_cast<double>(placedb.row_height),
      crit_max_disp_rows, &sequential_clock_nodes, seq_max_disp_rows,
      &locked_clock_nodes, pos.scalar_type(), pos.device());

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  summary.tns = tns_val;
  summary.num_disp_limited_nodes = num_disp_limited;
  summary.num_clock_locked_nodes = static_cast<int64_t>(locked_clock_nodes.size());
  summary.num_sequential_limited_nodes = static_cast<int64_t>(sequential_clock_nodes.size());
  summary.critical_max_disp_rows = crit_max_disp_rows;
  summary.sequential_max_disp_rows = seq_max_disp_rows;
  summary.elapsed_ms = elapsed_ms;

  std::clog << "DetailedPlace timing weights (" << stage_label << "): mode=" << summary.mode
            << " status=" << summary.status << " wns=" << wns_val << " tns=" << tns_val;
  if (star_adjoints) {
    std::clog << " tau=" << star_adjoints->tau_ps << " margin=" << star_adjoints->slack_margin_ps
              << " egr3d=" << (star_adjoints->egr_calibrated ? 1 : 0);
    if (star_adjoints->egr_calibrated) std::clog << " c_sc=" << star_adjoints->egr_c_scale;
  }
  std::clog << " neg_nets=" << summary.num_negative_nets
            << " weighted_nets=" << summary.num_weighted_nets << "/" << summary.num_nets
            << " star_pairs=" << summary.num_star_pairs
            << " max_w=" << summary.max_weight_actual << " mean_w=" << summary.mean_weight
            << " disp_limited=" << num_disp_limited << "/" << num_movable
            << " (clock_locked=" << locked_clock_nodes.size()
            << ", seq_limited=" << sequential_clock_nodes.size() << "@" << seq_max_disp_rows << "r"
            << ", crit_rows=" << crit_max_disp_rows << ") (" << elapsed_ms << " ms)\n";
  // Record latest evaluated timing metrics on this thread for DP timing-regression guard & crit-hop.
  g_last_dp_eval_wns_tns = std::pair<double, double>{wns_val, tns_val};
  if (pin_slack.defined() && pin_slack.numel() > 0) {
    g_last_dp_eval_pin_slack = pin_slack.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  }
  g_last_dp_eval_clock_period_ps = eval_clk_period_ps;
  return {std::move(guidance), summary};
}

std::optional<std::pair<double, double>> last_detailed_place_eval_wns_tns() {
  return g_last_dp_eval_wns_tns;
}

torch::Tensor last_detailed_place_eval_pin_slack() {
  return g_last_dp_eval_pin_slack;
}

double last_detailed_place_eval_clock_period_ps() {
  return g_last_dp_eval_clock_period_ps;
}

DetailedPlaceGuidanceFn build_detailed_place_guidance_fn(
    NonLinearPlace& placer,
    const PlaceOptConfig& cfg,
    const MacroPlaceDB& placedb,
    PlaceObj* model) {
  if (!cfg.gp.detailed_place_timing_weight_flag) return {};
  if (!placer.op_collections.timing_propagation_op && !cfg.timing.with_sta) return {};

  PlaceObj* dp_model = model ? model : placer.model.get();
  if (!dp_model) {
    const auto stage = cfg.gp.stages.empty() ? GlobalPlaceStageConfig{} : cfg.gp.stages.front();
    placer.model = std::make_unique<PlaceObj>(
        0.0, cfg, placedb, *placer.data_collections, placer.op_collections, stage);
    dp_model = placer.model.get();
  }
  if (!placer.op_collections.timing_propagation_op) return {};

  return [&placer, &cfg, &placedb, dp_model](const torch::Tensor& cur_pos,
                                             const std::string& stage_label)
      -> std::optional<ops::DetailedPlaceGuidance> {
    auto refresh_fn = [&](const torch::Tensor& p) {
      placer.refresh_live_timing_topology(cfg, placedb, p);
    };
    auto [guidance, _summary] = evaluate_detailed_place_guidance(
        dp_model, cfg, placedb, *placer.data_collections, placer.op_collections,
        cur_pos, stage_label, refresh_fn);
    return guidance;
  };
}

}  // namespace ecc_placeopt::flows
