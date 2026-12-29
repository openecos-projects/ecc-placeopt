#include <ecc_placeopt/ops/star_tdp/dynamic_refresh.h>

#include <algorithm>
#include <cmath>

namespace ecc_placeopt::ops {

DynamicRefreshController::DynamicRefreshController(int64_t min_interval,
                                                   int64_t max_interval,
                                                   double geom_rows)
    : min_interval_(std::max<int64_t>(1, min_interval)),
      max_interval_(std::max<int64_t>(std::max<int64_t>(1, min_interval), max_interval)),
      geom_rows_(geom_rows) {
  TORCH_CHECK(std::isfinite(geom_rows_) && geom_rows_ >= 0.0,
              "DynamicRefreshController geom_rows must be finite and non-negative");
}

void DynamicRefreshController::reset() {
  anchor_iteration_.reset();
  snapshot_generation_ = 0;
  num_movable_ = 0;
  num_nodes_ = 0;
  inv_pos_per_um_sq_ = 1.0;
  row_h_um_ = 1.0;
  mean_char_len_um_ = 1.0;
  l_drv_mean_um_ = 0.0;
  alpha_load_ps_per_um_ = 0.0;
  anchor_x_ = torch::Tensor();
  anchor_y_ = torch::Tensor();
  anchor_w2_ = torch::Tensor();
  last_check_ = DynamicRefreshDecision{};
}

void DynamicRefreshController::on_snapshot_published(
    int64_t iteration,
    int64_t generation,
    const torch::Tensor& pos,
    const torch::Tensor& pin_pos,
    const StarPinPair& pairs,
    const torch::Tensor& delay_weight,
    const torch::Tensor& total_pair_load,
    const torch::Tensor& generic_caps,
    const torch::Tensor& pin_to_node,
    int64_t num_nodes,
    int64_t num_movable,
    double row_height,
    double coeff,
    const LcbFfClock* clock,
    const CoalescedSteiner* clock_steiner,
    bool clock_steiner_enabled,
    StarSurrogateMode surrogate_mode,
    const torch::Tensor& clock_delay_weight,
    const torch::Tensor& clock_generic_caps,
    const CoalescedSteiner* steiner) {
  torch::NoGradGuard no_grad;
  const int64_t m = std::max<int64_t>(0, num_movable);
  const int64_t n = std::max<int64_t>(m, num_nodes);
  const double row_h = std::max(row_height, 1.0e-6);
  const auto device = pos.device();
  const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

  num_movable_ = m;
  num_nodes_ = n;
  anchor_iteration_ = iteration;
  snapshot_generation_ = generation;

  if (m <= 0) {
    anchor_x_ = torch::empty({0}, f32_opts);
    anchor_y_ = torch::empty({0}, f32_opts);
    anchor_w2_ = torch::zeros({2, 0}, f32_opts);
    return;
  }

  anchor_x_ = pos.narrow(0, 0, m).detach().to(torch::kFloat32).clone();
  anchor_y_ = pos.narrow(0, n, m).detach().to(torch::kFloat32).clone();
  const double pos_per_um = std::max(pairs.units_per_um, 1.0e-6);
  const double row_h_um = std::max(row_h / pos_per_um, 1.0e-6);
  inv_pos_per_um_sq_ = 1.0 / (pos_per_um * pos_per_um);
  row_h_um_ = row_h_um;

  auto f_time = torch::zeros({m}, f32_opts);
  auto f_time_len = torch::zeros({m}, f32_opts);
  auto conn_len_sum = torch::zeros({m}, f32_opts);
  auto conn_deg = torch::zeros({m}, f32_opts);

  double alpha_load_ps_per_um = 0.0;
  double l_drv_mean_um = 0.0;
  double fallback_branch_um = row_h_um;

  const auto pinmap = pin_to_node.to(device, torch::kLong).reshape({-1});

  if (coeff > 0.0 && pairs.pair_count() > 0 && delay_weight.defined()
      && delay_weight.numel() == pairs.pair_count()) {
    const auto weight = delay_weight.detach().to(device, torch::kFloat32);
    const auto load_pos_raw = (total_pair_load.defined() && total_pair_load.numel() == weight.numel())
        ? total_pair_load.detach().to(device, torch::kFloat32).clamp_min(0.0)
        : torch::zeros_like(weight);
    const auto sink_cap = generic_caps.index_select(0, pairs.sinks).detach().to(device, torch::kFloat32);
    const auto length_um = pairs.length(pin_pos, StarDistance::L1, 1.0).detach().to(device, torch::kFloat32);
    const double c_unit = std::max(pairs.c_unit, 1.0e-9);
    const double r_unit = std::max(pairs.r_unit, 0.0);
    const auto wire_slope = (r_unit * (sink_cap + c_unit * length_um)).clamp_min(0.0);

    // Normalize per-pair root load sensitivity by per-group fanout so high-fanout
    // nets do not incur FO-fold driver load inflation from Star pair replication.
    const bool has_group_ids =
        pairs.num_groups() > 0 && pairs.pair_net.defined() && pairs.pair_net.numel() == weight.numel();
    torch::Tensor net_ids;
    torch::Tensor pair_fo;
    torch::Tensor load_pos = load_pos_raw;
    torch::Tensor group_load_sens;
    torch::Tensor pair_net_w;
    if (has_group_ids) {
      net_ids = pairs.pair_net.to(device, torch::kLong);
      auto group_fo = torch::zeros({pairs.num_groups()}, f32_opts);
      group_fo.scatter_add_(0, net_ids, torch::ones_like(weight));
      pair_fo = group_fo.index_select(0, net_ids).clamp_min(1.0);
      load_pos = load_pos_raw / pair_fo;
      group_load_sens = torch::zeros({pairs.num_groups()}, f32_opts);
      group_load_sens.scatter_add_(0, net_ids, load_pos);
      auto net_abs_w = torch::zeros({pairs.num_groups()}, f32_opts);
      net_abs_w.scatter_add_(0, net_ids, weight.abs());
      pair_net_w = net_abs_w.index_select(0, net_ids) / pair_fo;
    } else {
      pair_net_w = weight.abs();
    }
    const auto act_w = pair_net_w > 1.0e-9;
    const double denom_w = act_w.any().item<bool>()
        ? pair_net_w.index({act_w}).to(torch::kFloat64).sum().item<double>()
        : 0.0;
    if (denom_w > 1.0e-12) {
      const double numer_b = load_pos.index({act_w}).to(torch::kFloat64).sum().item<double>();
      alpha_load_ps_per_um = std::max(numer_b / denom_w, 0.0);
    } else if (wire_slope.numel() > 0) {
      alpha_load_ps_per_um = std::max(wire_slope.mean().item<double>(), 0.0);
    }

    const double rc_prod = r_unit * c_unit;
    if (rc_prod > 1.0e-18) {
      l_drv_mean_um = std::max(alpha_load_ps_per_um / rc_prod, 0.0);
    }

    const auto branch_char_um = (l_drv_mean_um + sink_cap / c_unit + length_um).clamp_min(row_h_um);
    if (branch_char_um.numel() > 0) {
      fallback_branch_um = std::max(branch_char_um.mean().item<double>(), row_h_um);
    }

    const bool use_data_steiner = steiner != nullptr
        && surrogate_mode == StarSurrogateMode::CoalescedSteinerElmore
        && steiner->num_edges() > 0;
    torch::Tensor weight_rem = weight;
    torch::Tensor load_rem = load_pos;
    if (use_data_steiner) {
      auto [d_g_edge_raw, d_elen_um] = steiner->edge_delay_slopes(pin_pos, weight);
      auto d_g_edge = d_g_edge_raw.to(device, torch::kFloat32).clamp_min(0.0);
      if (group_load_sens.defined() && steiner->edge_group.defined()
          && steiner->edge_group.numel() == steiner->num_edges()) {
        const auto eg = steiner->edge_group.to(device, torch::kLong);
        const auto edge_c_scale = (steiner->edge_c.defined() && steiner->edge_c.numel() == steiner->num_edges())
            ? (steiner->edge_c.to(device, torch::kFloat32) / static_cast<float>(c_unit))
            : torch::ones_like(d_g_edge);
        const auto edge_load_slope =
            (group_load_sens.index_select(0, eg) * edge_c_scale / static_cast<float>(pos_per_um)).clamp_min(0.0);
        d_g_edge = d_g_edge + edge_load_slope;
      }
      d_g_edge = (coeff * d_g_edge).clamp_min(0.0);
      const auto d_elen = d_elen_um.to(device, torch::kFloat32);
      const auto d_desc_len_um = steiner->bottom_up_descendant_sum(d_elen);
      const auto d_edge_char_um = (l_drv_mean_um
          + steiner->subtree_base_cap.to(device, torch::kFloat32) / static_cast<float>(c_unit)
          + d_elen + d_desc_len_um).clamp_min(row_h_um);
      const auto d_edge_ones = torch::ones_like(d_edge_char_um);
      const auto act_x_b = steiner->active_x.to(device, torch::kBool);
      const auto act_y_b = steiner->active_y.to(device, torch::kBool);
      const auto axis_share = torch::where(act_x_b & act_y_b,
                                           torch::full_like(d_g_edge, 0.5f),
                                           torch::ones_like(d_g_edge));

      auto scatter_data_axis = [&](const torch::Tensor& act_mask, const torch::Tensor& pu, const torch::Tensor& pv) {
        const auto nu = pinmap.index_select(0, pu.to(device, torch::kLong));
        const auto nv = pinmap.index_select(0, pv.to(device, torch::kLong));
        const auto diff = act_mask & (nu != nv) & (d_g_edge > 0.0);
        for (const auto& ep : {nu, nv}) {
          const auto mask = diff & (ep >= 0) & (ep < m);
          if (mask.any().item<bool>()) {
            const auto ep_idx = ep.index({mask});
            const auto share = axis_share.index({mask});
            const auto eg_w = share * d_g_edge.index({mask});
            const auto ec = d_edge_char_um.index({mask});
            f_time.scatter_add_(0, ep_idx, eg_w);
            f_time_len.scatter_add_(0, ep_idx, eg_w * ec);
            conn_len_sum.scatter_add_(0, ep_idx, share * ec);
            conn_deg.scatter_add_(0, ep_idx, share * d_edge_ones.index({mask}));
          }
        }
      };
      scatter_data_axis(act_x_b, steiner->px_u, steiner->px_v);
      scatter_data_axis(act_y_b, steiner->py_u, steiner->py_v);

      const auto uncov = steiner->uncovered_pair_mask.to(device, torch::kBool);
      weight_rem = torch::where(uncov, weight, torch::zeros_like(weight));
      load_rem = torch::where(uncov, load_pos, torch::zeros_like(load_pos));
    }

    const auto pair_slope = (coeff * (weight_rem.abs() * wire_slope + load_rem) / pos_per_um).clamp_min(0.0);
    if ((pair_slope > 0.0).any().item<bool>()) {
      const auto pair_slope_len = pair_slope * branch_char_um;
      const auto drv = pinmap.index_select(0, pairs.drivers.to(device, torch::kLong));
      const auto snk = pinmap.index_select(0, pairs.sinks.to(device, torch::kLong));
      const auto distinct = (drv != snk) & (pair_slope > 0.0);
      const auto drv_mov = distinct & (drv >= 0) & (drv < m);
      const auto snk_mov = distinct & (snk >= 0) & (snk < m);
      const auto ones_pair = torch::ones_like(branch_char_um);
      if (drv_mov.any().item<bool>()) {
        const auto d_idx = drv.index({drv_mov});
        f_time.scatter_add_(0, d_idx, pair_slope.index({drv_mov}));
        f_time_len.scatter_add_(0, d_idx, pair_slope_len.index({drv_mov}));
        conn_len_sum.scatter_add_(0, d_idx, branch_char_um.index({drv_mov}));
        conn_deg.scatter_add_(0, d_idx, ones_pair.index({drv_mov}));
      }
      if (snk_mov.any().item<bool>()) {
        const auto s_idx = snk.index({snk_mov});
        f_time.scatter_add_(0, s_idx, pair_slope.index({snk_mov}));
        f_time_len.scatter_add_(0, s_idx, pair_slope_len.index({snk_mov}));
        conn_len_sum.scatter_add_(0, s_idx, branch_char_um.index({snk_mov}));
        conn_deg.scatter_add_(0, s_idx, ones_pair.index({snk_mov}));
      }
    }

    // LCB->FF leaf clock domain contribution (Steiner edges + uncovered / Star fallback)
    if (clock != nullptr && clock->has_leaf_clocks() && clock_delay_weight.defined()
        && clock_delay_weight.numel() == clock->pairs().pair_count()
        && clock->pairs().pair_count() > 0) {
      const auto& cp = clock->pairs();
      const auto compact_p2n = clock->compact_pin_to_node().to(device, torch::kLong);
      const auto compact_pos = clock->gather_compact_pin_pos(pin_pos);
      const auto c_weight = clock_delay_weight.detach().to(device, torch::kFloat32);
      const auto c_sink_cap = clock_generic_caps.index_select(0, cp.sinks).detach().to(device, torch::kFloat32);
      const auto c_len_um = cp.length(compact_pos, StarDistance::L1, 1.0).detach().to(device, torch::kFloat32);
      const double c_pos_per_um = std::max(cp.units_per_um > 0.0 ? cp.units_per_um : pos_per_um, 1.0e-6);
      const double c_c_unit = std::max(cp.c_unit, 1.0e-9);
      const double c_r_unit = std::max(cp.r_unit, 0.0);
      const double c_rc_prod = c_r_unit * c_c_unit;
      const double c_l_drv_mean = (c_rc_prod > 1.0e-18) ? l_drv_mean_um : 0.0;
      const auto c_branch_char_um = (c_l_drv_mean + c_sink_cap / c_c_unit + c_len_um).clamp_min(row_h_um);
      const auto c_wire_slope = (c_r_unit * (c_sink_cap + c_c_unit * c_len_um)).clamp_min(0.0);

      const bool use_clk_steiner = clock_steiner_enabled
          && clock_steiner != nullptr
          && surrogate_mode == StarSurrogateMode::CoalescedSteinerElmore
          && clock_steiner->num_edges() > 0;
      torch::Tensor c_weight_rem = c_weight;
      if (use_clk_steiner) {
        auto [c_g_edge_raw, c_elen_um] = clock_steiner->edge_delay_slopes(compact_pos, c_weight);
        const auto c_g_edge = (coeff * c_g_edge_raw.to(device, torch::kFloat32)).clamp_min(0.0);
        const auto c_elen = c_elen_um.to(device, torch::kFloat32);
        const auto c_desc_len_um = clock_steiner->bottom_up_descendant_sum(c_elen);
        const auto c_edge_char_um = (c_l_drv_mean
            + clock_steiner->subtree_base_cap.to(device, torch::kFloat32) / c_c_unit
            + c_elen + c_desc_len_um).clamp_min(row_h_um);
        const auto c_edge_ones = torch::ones_like(c_edge_char_um);

        auto scatter_axis = [&](const torch::Tensor& act_mask, const torch::Tensor& pu, const torch::Tensor& pv) {
          const auto nu = compact_p2n.index_select(0, pu.to(device, torch::kLong));
          const auto nv = compact_p2n.index_select(0, pv.to(device, torch::kLong));
          const auto diff = act_mask.to(device, torch::kBool) & (nu != nv) & (c_g_edge > 0.0);
          for (const auto& ep : {nu, nv}) {
            const auto mask = diff & (ep >= 0) & (ep < m);
            if (mask.any().item<bool>()) {
              const auto ep_idx = ep.index({mask});
              const auto half_g = 0.5 * c_g_edge.index({mask});
              const auto ec = c_edge_char_um.index({mask});
              f_time.scatter_add_(0, ep_idx, half_g);
              f_time_len.scatter_add_(0, ep_idx, half_g * ec);
              conn_len_sum.scatter_add_(0, ep_idx, 0.5 * ec);
              conn_deg.scatter_add_(0, ep_idx, 0.5 * c_edge_ones.index({mask}));
            }
          }
        };
        scatter_axis(clock_steiner->active_x, clock_steiner->px_u, clock_steiner->px_v);
        scatter_axis(clock_steiner->active_y, clock_steiner->py_u, clock_steiner->py_v);
        c_weight_rem = torch::where(clock_steiner->uncovered_pair_mask.to(device, torch::kBool),
                                    c_weight, torch::zeros_like(c_weight));
      }

      const auto c_slope = (coeff * (c_weight_rem.abs() * c_wire_slope) / c_pos_per_um).clamp_min(0.0);
      if ((c_slope > 0.0).any().item<bool>()) {
        const auto c_slope_len = c_slope * c_branch_char_um;
        const auto c_drv = compact_p2n.index_select(0, cp.drivers.to(device, torch::kLong));
        const auto c_snk = compact_p2n.index_select(0, cp.sinks.to(device, torch::kLong));
        const auto c_distinct = (c_drv != c_snk) & (c_slope > 0.0);
        const auto c_ones = torch::ones_like(c_branch_char_um);
        for (const auto& ep : {c_drv, c_snk}) {
          const auto mask = c_distinct & (ep >= 0) & (ep < m);
          if (mask.any().item<bool>()) {
            const auto ep_idx = ep.index({mask});
            f_time.scatter_add_(0, ep_idx, c_slope.index({mask}));
            f_time_len.scatter_add_(0, ep_idx, c_slope_len.index({mask}));
            conn_len_sum.scatter_add_(0, ep_idx, c_branch_char_um.index({mask}));
            conn_deg.scatter_add_(0, ep_idx, c_ones.index({mask}));
          }
        }
      }
    }
  }

  alpha_load_ps_per_um_ = alpha_load_ps_per_um;
  l_drv_mean_um_ = l_drv_mean_um;

  const double f_time_sum = f_time.to(torch::kFloat64).sum().item<double>();
  const double mean_char_um = (f_time_sum > 1.0e-30)
      ? std::max(f_time_len.to(torch::kFloat64).sum().item<double>() / f_time_sum, row_h_um)
      : std::max(fallback_branch_um, row_h_um);
  mean_char_len_um_ = mean_char_um;
  const double char_floor_um = std::max(0.5 * mean_char_um, row_h_um);
  const double char_ceil_um = std::max(4.0 * mean_char_um, char_floor_um);

  auto char_um = torch::full({m}, mean_char_um, f32_opts);
  const auto has_conn = conn_deg > 0.0;
  if (has_conn.any().item<bool>()) {
    char_um.index_put_({has_conn}, (conn_len_sum.index({has_conn}) / conn_deg.index({has_conn}))
        .clamp(char_floor_um, char_ceil_um));
  }
  const auto has_ftime = f_time > 0.0;
  if (has_ftime.any().item<bool>()) {
    char_um.index_put_({has_ftime}, (f_time_len.index({has_ftime}) / f_time.index({has_ftime}))
        .clamp(char_floor_um, char_ceil_um));
  }

  const auto p_crit = (f_time_sum > 1.0e-30)
      ? (f_time / static_cast<float>(f_time_sum))
      : torch::full({m}, 1.0 / static_cast<double>(m), f32_opts);

  auto row0 = torch::zeros({m}, f32_opts);
  if (geom_rows_ > 0.0) {
    const double inv_geom_sq = 1.0 / (geom_rows_ * geom_rows_);
    row0.copy_(p_crit).div_(char_um * char_um).mul_(inv_geom_sq);
  }
  anchor_w2_ = torch::stack({row0, p_crit}, 0).contiguous();
}

DynamicRefreshDecision DynamicRefreshController::check_due(const torch::Tensor& pos,
                                                           int64_t iteration,
                                                           double sync_mult,
                                                           double intra_sync_ratio) {
  torch::NoGradGuard no_grad;
  DynamicRefreshDecision dec;
  dec.iteration = iteration;
  dec.sync_mult = (std::isfinite(sync_mult) && sync_mult >= 1.0) ? sync_mult : 1.0;
  dec.intra_sync_ratio = (std::isfinite(intra_sync_ratio) && intra_sync_ratio >= 1.0) ? intra_sync_ratio : 1.0;

  if (!anchor_iteration_.has_value() || !anchor_w2_.defined()) {
    dec.due = true;
    dec.reason = "dynamic_initial";
    last_check_ = dec;
    return dec;
  }

  const int64_t elapsed = iteration - *anchor_iteration_;
  dec.elapsed = elapsed;
  if (elapsed <= 0) {
    dec.due = false;
    dec.reason = "dynamic_same_iteration";
    last_check_ = dec;
    return dec;
  }

  ++step_check_count_;
  if (elapsed < min_interval_) {
    dec.due = false;
    dec.reason = "dynamic_cooldown";
    last_check_ = dec;
    return dec;
  }

  double r_geom = 0.0;
  double disp_rms_um = 0.0;
  if (pos.defined() && num_movable_ > 0 && anchor_x_.defined() && anchor_y_.defined()) {
    const auto dx = pos.narrow(0, 0, num_movable_).detach().to(anchor_x_.device(), torch::kFloat32) - anchor_x_;
    const auto dy = pos.narrow(0, num_nodes_, num_movable_).detach().to(anchor_y_.device(), torch::kFloat32) - anchor_y_;
    const auto d2_um = (dx * dx + dy * dy) * static_cast<float>(inv_pos_per_um_sq_);
    const auto vals = torch::mv(anchor_w2_, d2_um).clamp_min(0.0).sqrt().to(torch::kCPU, torch::kFloat64);
    const double* vp = vals.data_ptr<double>();
    r_geom = vp[0];
    disp_rms_um = vp[1];
  }

  const double r_coupled = dec.intra_sync_ratio * r_geom;
  dec.r_geom = r_geom;
  dec.r_coupled = r_coupled;
  dec.crit_disp_rms_um = disp_rms_um;
  dec.crit_disp_rms_rows = disp_rms_um / std::max(row_h_um_, 1.0e-6);

  if (r_coupled >= 1.0) {
    dec.due = true;
    dec.reason = "dynamic_stiffness_geom";
  } else if (elapsed >= max_interval_) {
    dec.due = true;
    dec.reason = "dynamic_max_interval";
  } else {
    dec.due = false;
    dec.reason = "dynamic_hold";
  }

  last_check_ = dec;
  return dec;
}

}  // namespace ecc_placeopt::ops
