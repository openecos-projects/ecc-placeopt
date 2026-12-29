#include <ecc_placeopt/ops/star_tdp/coalesced_steiner.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ecc_placeopt::ops {

#if ECC_PLACEOPT_HAS_CUDA
std::pair<at::Tensor, at::Tensor> coalesced_steiner_elmore_cuda_launch(
    const at::Tensor& pin_pos,
    const at::Tensor& delay_weight,
    const at::Tensor& group_steiner_load,
    const at::Tensor& edge_group,
    const at::Tensor& px_u,
    const at::Tensor& px_v,
    const at::Tensor& py_u,
    const at::Tensor& py_v,
    const at::Tensor& active_x,
    const at::Tensor& active_y,
    const at::Tensor& subtree_base_cap,
    const at::Tensor& edge_r,
    const at::Tensor& edge_c,
    const at::Tensor& sink_edge_idx,
    const at::Tensor& level_edges,
    const at::Tensor& level_parents,
    const std::vector<int64_t>& level_offsets,
    double c_unit,
    double units_per_um,
    int distance_mode,
    double gamma,
    bool need_grad);

at::Tensor coalesced_steiner_rowsum_cuda_launch(
    const at::Tensor& pin_pos,
    const at::Tensor& delay_weight,
    const at::Tensor& group_steiner_load,
    const at::Tensor& pin_to_node,
    const at::Tensor& edge_group,
    const at::Tensor& px_u,
    const at::Tensor& px_v,
    const at::Tensor& py_u,
    const at::Tensor& py_v,
    const at::Tensor& active_x,
    const at::Tensor& active_y,
    const at::Tensor& subtree_base_cap,
    const at::Tensor& desc_active_cap,
    const at::Tensor& edge_r,
    const at::Tensor& edge_c,
    const at::Tensor& sink_edge_idx,
    const at::Tensor& level_edges,
    const at::Tensor& level_parents,
    const std::vector<int64_t>& level_offsets,
    int64_t num_nodes,
    int64_t num_movable,
    double c_unit,
    double units_per_um,
    int distance_mode,
    double gamma,
    int elmore_axes);

std::pair<at::Tensor, at::Tensor> coalesced_steiner_edge_slopes_cuda_launch(
    const at::Tensor& pin_pos,
    const at::Tensor& delay_weight,
    const at::Tensor& px_u,
    const at::Tensor& px_v,
    const at::Tensor& py_u,
    const at::Tensor& py_v,
    const at::Tensor& active_x,
    const at::Tensor& active_y,
    const at::Tensor& subtree_base_cap,
    const at::Tensor& edge_r,
    const at::Tensor& edge_c,
    const at::Tensor& sink_edge_idx,
    const at::Tensor& level_edges,
    const at::Tensor& level_parents,
    const std::vector<int64_t>& level_offsets,
    double units_per_um,
    int distance_mode,
    double gamma);
#endif

namespace {

inline void steiner_axis_dist_grad_cpu(double d, StarDistance distance, double gamma, double inv_2g,
                                       double& val, double& grad) {
  if (distance == StarDistance::L1) {
    val = std::abs(d);
    grad = d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0);
    return;
  }
  const double z = d * inv_2g;
  const double t = std::tanh(z);
  if (distance == StarDistance::WeightedAverage) {
    val = d * t;
    grad = t + z * (1.0 - t * t);
    return;
  }
  const double az = std::abs(z);
  val = (2.0 * gamma) * (az + std::log1p(std::exp(-2.0 * az)) - 0.693147180559945309417232121458176568);
  grad = t;
}

void reroot_net_edges(const int64_t* verts, int64_t k, const int64_t* fa, int64_t target_root,
                      int64_t* out_u, int64_t* out_v) {
  std::unordered_map<int64_t, int64_t> local_of;
  local_of.reserve(static_cast<size_t>(k * 2));
  for (int64_t i = 0; i < k; ++i) local_of[verts[i]] = i;
  auto root_it = local_of.find(target_root);
  TORCH_CHECK(root_it != local_of.end(), "target_root absent from Steiner net vertices");
  std::vector<std::vector<int64_t>> adj(static_cast<size_t>(k));
  for (int64_t i = 0; i < k; ++i) {
    const int64_t u_glob = fa[verts[i]];
    if (u_glob != -1) {
      auto it = local_of.find(u_glob);
      TORCH_CHECK(it != local_of.end(), "Steiner parent vertex outside net vertex set");
      adj[static_cast<size_t>(i)].push_back(it->second);
      adj[static_cast<size_t>(it->second)].push_back(i);
    }
  }
  std::vector<uint8_t> visited(static_cast<size_t>(k), 0);
  std::vector<int64_t> queue;
  queue.reserve(static_cast<size_t>(k));
  visited[static_cast<size_t>(root_it->second)] = 1;
  queue.push_back(root_it->second);
  int64_t out_idx = 0;
  for (size_t head = 0; head < queue.size(); ++head) {
    const int64_t u_loc = queue[head];
    const int64_t u_glob = verts[u_loc];
    for (int64_t v_loc : adj[static_cast<size_t>(u_loc)]) {
      if (!visited[static_cast<size_t>(v_loc)]) {
        visited[static_cast<size_t>(v_loc)] = 1;
        queue.push_back(v_loc);
        out_u[out_idx] = u_glob;
        out_v[out_idx] = verts[v_loc];
        ++out_idx;
      }
    }
  }
  TORCH_CHECK(out_idx == k - 1, "disconnected Steiner tree during driver re-rooting");
}

template <typename scalar_t>
void coalesced_steiner_elmore_cpu_kernel(
    const scalar_t* px, const scalar_t* py,
    const scalar_t* delay_w, const scalar_t* group_steiner_load,
    const scalar_t* impulse_w,
    const CoalescedSteiner* owner,
    StarDistance distance, double gamma, bool need_grad,
    scalar_t* gx, scalar_t* gy, double& total_obj_out) {
  const int64_t E = owner->num_edges();
  const int64_t P = static_cast<int64_t>(owner->sink_edge_idx_cpu().size());
  if (E == 0) {
    total_obj_out = 0.0;
    return;
  }
  const auto& edge_group = owner->edge_group_cpu();
  const auto& parent_edge = owner->parent_edge_cpu();
  const auto& px_u = owner->px_u_cpu();
  const auto& px_v = owner->px_v_cpu();
  const auto& py_u = owner->py_u_cpu();
  const auto& py_v = owner->py_v_cpu();
  const auto& act_x = owner->active_x_cpu();
  const auto& act_y = owner->active_y_cpu();
  const auto& sink_e = owner->sink_edge_idx_cpu();
  const auto& lev_e = owner->level_edges_cpu();
  const auto& lev_p = owner->level_parents_cpu();
  const auto& lev_off = owner->level_offsets_cpu();
  const auto& base_cap = owner->subtree_base_cap_cpu();
  const auto& own_cap = owner->own_pin_cap_cpu();
  const auto& edge_r = owner->edge_r_cpu();
  const auto& edge_c = owner->edge_c_cpu();

  const double inv_u = 1.0 / owner->units_per_um;
  const double inv_2g = (distance != StarDistance::L1) ? (1.0 / (2.0 * gamma)) : 0.0;
  const double c_unit = owner->c_unit;
  const double inv_c_unit = (c_unit > 0.0) ? (1.0 / c_unit) : 0.0;

  std::vector<double> k_sub(static_cast<size_t>(E), 0.0);
  for (int64_t p = 0; p < P; ++p) {
    const int64_t e = sink_e[static_cast<size_t>(p)];
    if (e >= 0) k_sub[static_cast<size_t>(e)] += static_cast<double>(delay_w[p]);
  }
  std::vector<double> eta_e;
  bool any_impulse = false;
  if (impulse_w != nullptr) {
    eta_e.assign(static_cast<size_t>(E), 0.0);
    for (int64_t p = 0; p < P; ++p) {
      const int64_t e = sink_e[static_cast<size_t>(p)];
      if (e >= 0) {
        const double w = static_cast<double>(impulse_w[p]);
        if (w != 0.0 && std::isfinite(w)) {
          eta_e[static_cast<size_t>(e)] += w;
          any_impulse = true;
        }
      }
    }
  }

  std::vector<double> elen(static_cast<size_t>(E), 0.0);
  std::vector<double> gxd(need_grad ? static_cast<size_t>(E) : 0, 0.0);
  std::vector<double> gyd(need_grad ? static_cast<size_t>(E) : 0, 0.0);

#pragma omp parallel for schedule(static) if (E > 1024)
  for (int64_t e = 0; e < E; ++e) {
    double fx = 0.0, gxv = 0.0, fy = 0.0, gyv = 0.0;
    if (act_x[static_cast<size_t>(e)]) {
      const double dx = static_cast<double>(px[px_u[static_cast<size_t>(e)]])
          - static_cast<double>(px[px_v[static_cast<size_t>(e)]]);
      steiner_axis_dist_grad_cpu(dx, distance, gamma, inv_2g, fx, gxv);
    }
    if (act_y[static_cast<size_t>(e)]) {
      const double dy = static_cast<double>(py[py_u[static_cast<size_t>(e)]])
          - static_cast<double>(py[py_v[static_cast<size_t>(e)]]);
      steiner_axis_dist_grad_cpu(dy, distance, gamma, inv_2g, fy, gyv);
    }
    elen[static_cast<size_t>(e)] = (fx + fy) * inv_u;
    if (need_grad) {
      gxd[static_cast<size_t>(e)] = gxv;
      gyd[static_cast<size_t>(e)] = gyv;
    }
  }

  std::vector<double> desc_cap(static_cast<size_t>(E), 0.0);
  const int64_t max_depth = owner->max_depth();
  for (int64_t d = max_depth - 1; d >= 1; --d) {
    const int64_t beg = lev_off[static_cast<size_t>(d)];
    const int64_t end = lev_off[static_cast<size_t>(d + 1)];
    for (int64_t i = beg; i < end; ++i) {
      const size_t e = static_cast<size_t>(lev_e[static_cast<size_t>(i)]);
      const size_t p = static_cast<size_t>(lev_p[static_cast<size_t>(i)]);
      k_sub[p] += k_sub[e];
      desc_cap[p] += edge_c[e] * elen[e] + desc_cap[e];
    }
  }

  std::vector<double> anc_k_r_len;
  if (need_grad) {
    anc_k_r_len.assign(static_cast<size_t>(E), 0.0);
    for (int64_t d = 1; d < max_depth; ++d) {
      const int64_t beg = lev_off[static_cast<size_t>(d)];
      const int64_t end = lev_off[static_cast<size_t>(d + 1)];
      for (int64_t i = beg; i < end; ++i) {
        const size_t e = static_cast<size_t>(lev_e[static_cast<size_t>(i)]);
        const size_t p = static_cast<size_t>(lev_p[static_cast<size_t>(i)]);
        anc_k_r_len[e] = anc_k_r_len[p] + k_sub[p] * edge_r[p] * elen[p];
      }
    }
  }

  // Exact linear-time second-moment impulse (I_v = 2*B_v - D_v^2) forward & reverse traversal.
  double total_imp = 0.0;
  std::vector<double> g_imp;
  if (any_impulse) {
    std::vector<double> q_node(static_cast<size_t>(E), 0.0);
    std::vector<double> Q_sub(static_cast<size_t>(E), 0.0);
    std::vector<double> D_node(static_cast<size_t>(E), 0.0);
    std::vector<double> K_sub(static_cast<size_t>(E), 0.0);
    std::vector<double> B_node(static_cast<size_t>(E), 0.0);
    for (int64_t e = 0; e < E; ++e) {
      const size_t idx = static_cast<size_t>(e);
      const double half_ce = 0.5 * edge_c[idx] * elen[idx];
      q_node[idx] += own_cap[idx] + half_ce;
      const int64_t pe = parent_edge[idx];
      if (pe >= 0) q_node[static_cast<size_t>(pe)] += half_ce;
      Q_sub[idx] = base_cap[idx] + half_ce + desc_cap[idx];
    }
    for (int64_t d = 0; d < max_depth; ++d) {
      const int64_t beg = lev_off[static_cast<size_t>(d)];
      const int64_t end = lev_off[static_cast<size_t>(d + 1)];
      for (int64_t i = beg; i < end; ++i) {
        const size_t e = static_cast<size_t>(lev_e[static_cast<size_t>(i)]);
        const int64_t p = lev_p[static_cast<size_t>(i)];
        const double d_par = (p >= 0) ? D_node[static_cast<size_t>(p)] : 0.0;
        D_node[e] = d_par + (edge_r[e] * elen[e]) * Q_sub[e];
      }
    }
    for (int64_t e = 0; e < E; ++e) {
      const size_t idx = static_cast<size_t>(e);
      K_sub[idx] = q_node[idx] * D_node[idx];
    }
    for (int64_t d = max_depth - 1; d >= 1; --d) {
      const int64_t beg = lev_off[static_cast<size_t>(d)];
      const int64_t end = lev_off[static_cast<size_t>(d + 1)];
      for (int64_t i = beg; i < end; ++i) {
        const size_t e = static_cast<size_t>(lev_e[static_cast<size_t>(i)]);
        const size_t p = static_cast<size_t>(lev_p[static_cast<size_t>(i)]);
        K_sub[p] += K_sub[e];
      }
    }
    for (int64_t d = 0; d < max_depth; ++d) {
      const int64_t beg = lev_off[static_cast<size_t>(d)];
      const int64_t end = lev_off[static_cast<size_t>(d + 1)];
      for (int64_t i = beg; i < end; ++i) {
        const size_t e = static_cast<size_t>(lev_e[static_cast<size_t>(i)]);
        const int64_t p = lev_p[static_cast<size_t>(i)];
        const double b_par = (p >= 0) ? B_node[static_cast<size_t>(p)] : 0.0;
        B_node[e] = b_par + (edge_r[e] * elen[e]) * K_sub[e];
      }
    }
    for (int64_t e = 0; e < E; ++e) {
      const size_t idx = static_cast<size_t>(e);
      if (eta_e[idx] != 0.0) {
        const double I_e = 2.0 * B_node[idx] - D_node[idx] * D_node[idx];
        total_imp += eta_e[idx] * I_e;
      }
    }
    if (need_grad) {
      std::vector<double> bar_B(static_cast<size_t>(E), 0.0);
      std::vector<double> bar_D(static_cast<size_t>(E), 0.0);
      std::vector<double> bar_K(static_cast<size_t>(E), 0.0);
      std::vector<double> bar_Q(static_cast<size_t>(E), 0.0);
      std::vector<double> bar_q(static_cast<size_t>(E), 0.0);
      std::vector<double> bar_R(static_cast<size_t>(E), 0.0);
      for (int64_t e = 0; e < E; ++e) {
        const size_t idx = static_cast<size_t>(e);
        bar_B[idx] = 2.0 * eta_e[idx];
        bar_D[idx] = -2.0 * D_node[idx] * eta_e[idx];
      }
      for (int64_t d = max_depth - 1; d >= 0; --d) {
        const int64_t beg = lev_off[static_cast<size_t>(d)];
        const int64_t end = lev_off[static_cast<size_t>(d + 1)];
        for (int64_t i = beg; i < end; ++i) {
          const size_t e = static_cast<size_t>(lev_e[static_cast<size_t>(i)]);
          const int64_t p = lev_p[static_cast<size_t>(i)];
          const double Re = edge_r[e] * elen[e];
          bar_R[e] += bar_B[e] * K_sub[e];
          bar_K[e] += bar_B[e] * Re;
          if (p >= 0) bar_B[static_cast<size_t>(p)] += bar_B[e];
        }
      }
      for (int64_t d = 0; d < max_depth; ++d) {
        const int64_t beg = lev_off[static_cast<size_t>(d)];
        const int64_t end = lev_off[static_cast<size_t>(d + 1)];
        for (int64_t i = beg; i < end; ++i) {
          const size_t e = static_cast<size_t>(lev_e[static_cast<size_t>(i)]);
          const int64_t p = lev_p[static_cast<size_t>(i)];
          if (p >= 0) bar_K[e] += bar_K[static_cast<size_t>(p)];
          bar_q[e] += bar_K[e] * D_node[e];
          bar_D[e] += bar_K[e] * q_node[e];
        }
      }
      for (int64_t d = max_depth - 1; d >= 0; --d) {
        const int64_t beg = lev_off[static_cast<size_t>(d)];
        const int64_t end = lev_off[static_cast<size_t>(d + 1)];
        for (int64_t i = beg; i < end; ++i) {
          const size_t e = static_cast<size_t>(lev_e[static_cast<size_t>(i)]);
          const int64_t p = lev_p[static_cast<size_t>(i)];
          const double Re = edge_r[e] * elen[e];
          bar_R[e] += bar_D[e] * Q_sub[e];
          bar_Q[e] += bar_D[e] * Re;
          if (p >= 0) bar_D[static_cast<size_t>(p)] += bar_D[e];
        }
      }
      for (int64_t d = 0; d < max_depth; ++d) {
        const int64_t beg = lev_off[static_cast<size_t>(d)];
        const int64_t end = lev_off[static_cast<size_t>(d + 1)];
        for (int64_t i = beg; i < end; ++i) {
          const size_t e = static_cast<size_t>(lev_e[static_cast<size_t>(i)]);
          const int64_t p = lev_p[static_cast<size_t>(i)];
          if (p >= 0) bar_Q[e] += bar_Q[static_cast<size_t>(p)];
          bar_q[e] += bar_Q[e];
        }
      }
      g_imp.resize(static_cast<size_t>(E), 0.0);
      for (int64_t e = 0; e < E; ++e) {
        const size_t idx = static_cast<size_t>(e);
        const int64_t pe = parent_edge[idx];
        const double bq_par = (pe >= 0) ? bar_q[static_cast<size_t>(pe)] : 0.0;
        g_imp[idx] = edge_r[idx] * bar_R[idx] + 0.5 * edge_c[idx] * (bar_q[idx] + bq_par);
      }
    }
  }

  double total = total_imp;
  for (int64_t e = 0; e < E; ++e) {
    const size_t idx = static_cast<size_t>(e);
    const double l = elen[idx];
    const double ks = k_sub[idx];
    const double cb = base_cap[idx];
    const double r_e = edge_r[idx];
    const double c_e = edge_c[idx];
    const double dc = desc_cap[idx];
    const double b_raw = group_steiner_load ? static_cast<double>(group_steiner_load[edge_group[idx]]) : 0.0;
    const double b = (inv_c_unit > 0.0) ? (b_raw * (c_e * inv_c_unit)) : b_raw;
    const double c_sub = cb + 0.5 * c_e * l + dc;
    total += ks * (r_e * l * c_sub) + b * l;
    if (need_grad) {
      const double g_e = b + ks * r_e * (cb + c_e * l + dc) + c_e * anc_k_r_len[idx]
          + (any_impulse ? g_imp[idx] : 0.0);
      if (g_e != 0.0) {
        if (act_x[idx]) {
          const scalar_t fx = static_cast<scalar_t>(g_e * gxd[idx] * inv_u);
          gx[px_u[idx]] += fx;
          gx[px_v[idx]] -= fx;
        }
        if (act_y[idx]) {
          const scalar_t fy = static_cast<scalar_t>(g_e * gyd[idx] * inv_u);
          gy[py_u[idx]] += fy;
          gy[py_v[idx]] -= fy;
        }
      }
    }
  }
  total_obj_out = total;
}

class CoalescedSteinerElmoreCpuFunction
    : public torch::autograd::Function<CoalescedSteinerElmoreCpuFunction> {
 public:
  static torch::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const torch::Tensor& pin_pos,
      const torch::Tensor& delay_weight,
      const torch::Tensor& group_steiner_load,
      const torch::Tensor& impulse_weight,
      const CoalescedSteiner* owner,
      int64_t distance_i,
      double gamma) {
    const auto pp_c = pin_pos.contiguous();
    const auto dw_c = delay_weight.detach().to(pp_c.scalar_type()).contiguous();
    const auto gl_c = (group_steiner_load.defined() && group_steiner_load.numel() > 0)
        ? group_steiner_load.detach().to(pp_c.scalar_type()).contiguous() : torch::Tensor();
    const auto iw_c = (impulse_weight.defined() && impulse_weight.numel() > 0)
        ? impulse_weight.detach().to(pp_c.scalar_type()).contiguous() : torch::Tensor();
    const bool need_grad = pin_pos.requires_grad();
    torch::Tensor grad_pin = need_grad ? torch::zeros_like(pp_c) : torch::Tensor();
    const int64_t num_pins = pp_c.numel() / 2;
    const auto distance = static_cast<StarDistance>(distance_i);
    double total_obj = 0.0;
    AT_DISPATCH_FLOATING_TYPES(pp_c.scalar_type(), "CoalescedSteinerElmoreCpu", [&] {
      const scalar_t* px = pp_c.data_ptr<scalar_t>();
      const scalar_t* py = px + num_pins;
      scalar_t* gx = need_grad ? grad_pin.data_ptr<scalar_t>() : nullptr;
      scalar_t* gy = need_grad ? (gx + num_pins) : nullptr;
      const scalar_t* gl_ptr = gl_c.defined() ? gl_c.data_ptr<scalar_t>() : nullptr;
      const scalar_t* iw_ptr = iw_c.defined() ? iw_c.data_ptr<scalar_t>() : nullptr;
      coalesced_steiner_elmore_cpu_kernel<scalar_t>(
          px, py, dw_c.data_ptr<scalar_t>(), gl_ptr, iw_ptr, owner, distance, gamma,
          need_grad, gx, gy, total_obj);
    });
    if (need_grad) ctx->save_for_backward({grad_pin});
    return torch::scalar_tensor(total_obj, pp_c.options());
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const auto saved = ctx->get_saved_variables();
    torch::Tensor grad_pin;
    if (!saved.empty() && saved[0].defined()) {
      grad_pin = saved[0] * grad_outputs[0].to(saved[0].options());
    }
    return {grad_pin, torch::Tensor(), torch::Tensor(), torch::Tensor(),
            torch::Tensor(), torch::Tensor(), torch::Tensor()};
  }
};

#if ECC_PLACEOPT_HAS_CUDA
class CoalescedSteinerElmoreCudaFunction
    : public torch::autograd::Function<CoalescedSteinerElmoreCudaFunction> {
 public:
  static torch::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const torch::Tensor& pin_pos,
      const torch::Tensor& delay_weight,
      const torch::Tensor& group_steiner_load,
      const CoalescedSteiner* owner,
      int64_t distance_i,
      double gamma) {
    const bool need_grad = pin_pos.requires_grad();
    auto [obj, grad_pin] = coalesced_steiner_elmore_cuda_launch(
        pin_pos, delay_weight, group_steiner_load,
        owner->edge_group, owner->px_u, owner->px_v, owner->py_u, owner->py_v,
        owner->active_x, owner->active_y, owner->subtree_base_cap,
        owner->edge_r, owner->edge_c, owner->sink_edge_idx,
        owner->level_edges, owner->level_parents, owner->level_offsets_cpu(),
        owner->c_unit, owner->units_per_um,
        static_cast<int>(distance_i), gamma, need_grad);
    if (need_grad) ctx->save_for_backward({grad_pin});
    return obj;
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const auto saved = ctx->get_saved_variables();
    torch::Tensor grad_pin;
    if (!saved.empty() && saved[0].defined()) {
      grad_pin = saved[0] * grad_outputs[0].to(saved[0].options());
    }
    return {grad_pin, torch::Tensor(), torch::Tensor(),
            torch::Tensor(), torch::Tensor(), torch::Tensor()};
  }
};
#endif

}  // namespace

CoalescedSteiner CoalescedSteiner::build(
    const StarPinPair& star,
    const SteinerTopo& topo,
    const torch::Tensor& pin_pos,
    const torch::Tensor& generic_caps,
    int64_t max_degree,
    double coalesce_tau_coord,
    const std::vector<int64_t>* compact_to_native_pin_ids,
    int64_t native_pin_count,
    const SteinerSegmentRcCalibration* seg_rc_cal) {
  return build_from_tensors(
      star, topo.net_flat_topo_sort, topo.net_flat_topo_sort_start,
      topo.pin_fa, topo.pin_relate_x, topo.pin_relate_y, topo.flat_net2pin_start_map,
      pin_pos, generic_caps, max_degree, coalesce_tau_coord, topo.topology_generation,
      compact_to_native_pin_ids, native_pin_count, seg_rc_cal);
}

CoalescedSteiner CoalescedSteiner::build_from_tensors(
    const StarPinPair& star,
    const torch::Tensor& net_flat_topo_sort_t,
    const torch::Tensor& net_flat_topo_sort_start_t,
    const torch::Tensor& pin_fa_t,
    const torch::Tensor& pin_relate_x_t,
    const torch::Tensor& pin_relate_y_t,
    const torch::Tensor& flat_net2pin_start_map_t,
    const torch::Tensor& pin_pos,
    const torch::Tensor& generic_caps,
    int64_t max_degree,
    double coalesce_tau_coord,
    int64_t topology_generation,
    const std::vector<int64_t>* compact_to_native_pin_ids,
    int64_t native_pin_count,
    const SteinerSegmentRcCalibration* seg_rc_cal) {
  torch::NoGradGuard no_grad;
  CoalescedSteiner st;
  const auto device = pin_pos.device();
  const auto dtype = pin_pos.scalar_type();
  st.num_pins_ = star.num_pins();
  st.num_groups_ = star.num_groups();
  st.max_degree_ = max_degree;
  st.topology_generation_ = topology_generation;
  st.coalesce_tau_coord_ = std::max(coalesce_tau_coord, 0.0);
  st.r_unit = star.r_unit;
  st.c_unit = star.c_unit;
  st.units_per_um = star.units_per_um;

  const int64_t G = st.num_groups_;
  const int64_t P = star.pair_count();

  const auto topo_cpu = net_flat_topo_sort_t.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto topo_start_cpu = net_flat_topo_sort_start_t.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto fa_cpu = pin_fa_t.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto rel_x_cpu = pin_relate_x_t.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto rel_y_cpu = pin_relate_y_t.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto nat_pstart_cpu = flat_net2pin_start_map_t.defined()
      ? flat_net2pin_start_map_t.detach().to(torch::kCPU, torch::kLong).contiguous() : torch::Tensor();

  const int64_t* topo = topo_cpu.data_ptr<int64_t>();
  const int64_t* topo_start = topo_start_cpu.data_ptr<int64_t>();
  const int64_t num_topo_nets = std::max<int64_t>(0, topo_start_cpu.numel() - 1);
  const int64_t* fa = fa_cpu.data_ptr<int64_t>();
  const int64_t* rel_x = rel_x_cpu.data_ptr<int64_t>();
  const int64_t* rel_y = rel_y_cpu.data_ptr<int64_t>();
  const int64_t total_vtx = fa_cpu.numel();
  const int64_t* nat_pstart = nat_pstart_cpu.defined() ? nat_pstart_cpu.data_ptr<int64_t>() : nullptr;
  const int64_t num_nat_pnets = nat_pstart_cpu.defined() ? std::max<int64_t>(0, nat_pstart_cpu.numel() - 1) : 0;

  const bool is_compact = (compact_to_native_pin_ids != nullptr);
  int64_t real_pin_limit = st.num_pins_;
  std::vector<int64_t> native_to_compact;
  if (is_compact) {
    TORCH_CHECK(static_cast<int64_t>(compact_to_native_pin_ids->size()) == st.num_pins_,
                "compact_to_native_pin_ids length must match star.num_pins()");
    if (native_pin_count >= 0) {
      real_pin_limit = native_pin_count;
    } else {
      int64_t mx = -1;
      for (int64_t p : *compact_to_native_pin_ids) mx = std::max(mx, p);
      real_pin_limit = mx + 1;
    }
    native_to_compact.assign(static_cast<size_t>(std::max<int64_t>(real_pin_limit, 0)), -1);
    for (int64_t c = 0; c < st.num_pins_; ++c) {
      const int64_t nat = (*compact_to_native_pin_ids)[static_cast<size_t>(c)];
      TORCH_CHECK(nat >= 0 && nat < real_pin_limit, "compact_to_native_pin_ids out of range");
      native_to_compact[static_cast<size_t>(nat)] = c;
    }
  }

  const auto& g_pnets = star.group_placement_nets();
  const auto& g_pstart = *star.group_pair_start_ptr();
  const auto roots_cpu = star.root_pins.detach().to(torch::kCPU, torch::kLong).contiguous();
  const int64_t* roots = roots_cpu.data_ptr<int64_t>();
  const auto& sinks_cpu = *star.sinks_cpu_ptr();
  const auto pair_net_cpu = star.pair_net.detach().to(torch::kCPU, torch::kLong).contiguous();
  const int64_t* pair_nets = pair_net_cpu.data_ptr<int64_t>();

  std::vector<uint8_t> covered_vec(static_cast<size_t>(G), 0);
  std::vector<uint8_t> deg_le3_vec(static_cast<size_t>(G), 0);
  std::vector<int64_t> covered_groups;
  covered_groups.reserve(static_cast<size_t>(G));
  int64_t total_edges = 0;

  for (int64_t g = 0; g < G; ++g) {
    const int64_t fanout = g_pstart[static_cast<size_t>(g + 1)] - g_pstart[static_cast<size_t>(g)];
    const int64_t nid = g_pnets[static_cast<size_t>(g)];
    const bool valid_t2n = (nid >= 0 && nid < num_topo_nets);
    const int64_t full_v_cnt = valid_t2n ? (topo_start[nid + 1] - topo_start[nid]) : 999999;
    int64_t nat_pcnt = fanout + 1;
    if (nat_pstart && nid >= 0 && nid < num_nat_pnets) {
      nat_pcnt = nat_pstart[nid + 1] - nat_pstart[nid];
    } else if (nat_pstart) {
      nat_pcnt = 999999;
    }
    const bool is_le3 = (fanout <= 2) && (nat_pcnt == fanout + 1) && (full_v_cnt <= 4);
    deg_le3_vec[static_cast<size_t>(g)] = is_le3 ? 1 : 0;

    bool cov = (fanout > 0) && (fanout < max_degree) && (nat_pcnt <= max_degree) && valid_t2n && (full_v_cnt >= 2);
    if (cov && is_compact) {
      const int64_t s0 = topo_start[nid];
      const int64_t e0 = topo_start[nid + 1];
      const int64_t drv_nat = (*compact_to_native_pin_ids)[static_cast<size_t>(roots[g])];
      bool has_drv = false;
      for (int64_t idx = s0; idx < e0; ++idx) {
        const int64_t v = topo[idx];
        if (v == drv_nat) has_drv = true;
        if (v < 0 || v >= total_vtx) { cov = false; break; }
        if (v < real_pin_limit && native_to_compact[static_cast<size_t>(v)] < 0) { cov = false; break; }
        const int64_t rx = rel_x[v];
        const int64_t ry = rel_y[v];
        if (rx < 0 || rx >= real_pin_limit || ry < 0 || ry >= real_pin_limit ||
            native_to_compact[static_cast<size_t>(rx)] < 0 ||
            native_to_compact[static_cast<size_t>(ry)] < 0) {
          cov = false;
          break;
        }
      }
      if (!has_drv) cov = false;
    }
    if (cov) {
      covered_vec[static_cast<size_t>(g)] = 1;
      covered_groups.push_back(g);
      total_edges += (full_v_cnt - 1);
    }
  }

  st.num_edges_ = total_edges;
  st.sink_edge_idx_cpu_.assign(static_cast<size_t>(P), -1);

  auto finalize_empty = [&]() {
    std::vector<uint8_t> uncov_pairs(static_cast<size_t>(P), 1);
    st.has_uncovered_pairs_ = (P > 0);
    st.has_covered_nets_ = false;
    st.has_rem_lse_nets_ = (G > 0);
    st.covered_net_mask = torch::tensor(covered_vec, torch::kUInt8).to(device, torch::kBool);
    st.is_deg_le3_net = torch::tensor(deg_le3_vec, torch::kUInt8).to(device, torch::kBool);
    st.uncovered_pair_mask = torch::tensor(uncov_pairs, torch::kUInt8).to(device, torch::kBool);
    st.sink_edge_idx = torch::full({P}, -1, torch::TensorOptions().dtype(torch::kLong).device(device));
    st.edge_group = torch::empty({0}, torch::TensorOptions().dtype(torch::kLong).device(device));
    st.parent_edge = st.edge_group;
    st.px_u = st.px_v = st.py_u = st.py_v = st.edge_group;
    st.active_x = st.active_y = torch::empty({0}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
    st.desc_count = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat64).device(device));
    st.desc_active_cap = st.desc_count;
    st.edge_r = st.desc_count;
    st.edge_c = st.desc_count;
    st.group_c_scale_cpu_.assign(static_cast<size_t>(G), 1.0);
    st.group_c_scale = torch::ones({G}, torch::TensorOptions().dtype(torch::kFloat64).device(device));
    st.subtree_base_cap = torch::empty({0}, torch::TensorOptions().dtype(dtype).device(device));
    st.level_edges = st.level_parents = st.edge_group;
    st.level_offsets_cpu_ = {0};
    st.max_depth_ = 0;
  };

  if (total_edges == 0) {
    finalize_empty();
    return st;
  }

  // Extract edges & re-root if native root != timing driver
  std::vector<int64_t> edge_u(static_cast<size_t>(total_edges));
  std::vector<int64_t> edge_v(static_cast<size_t>(total_edges));
  st.edge_group_cpu_.resize(static_cast<size_t>(total_edges));
  int64_t cursor = 0;
  for (int64_t g : covered_groups) {
    const int64_t nid = g_pnets[static_cast<size_t>(g)];
    const int64_t s0 = topo_start[nid];
    const int64_t e0 = topo_start[nid + 1];
    const int64_t k = e0 - s0;
    const int64_t ec = k - 1;
    const int64_t expected_drv = is_compact
        ? (*compact_to_native_pin_ids)[static_cast<size_t>(roots[g])] : roots[g];
    if (topo[s0] == expected_drv) {
      for (int64_t i = 0; i < ec; ++i) {
        const int64_t v = topo[s0 + 1 + i];
        edge_v[static_cast<size_t>(cursor + i)] = v;
        edge_u[static_cast<size_t>(cursor + i)] = fa[v];
        st.edge_group_cpu_[static_cast<size_t>(cursor + i)] = g;
      }
    } else {
      reroot_net_edges(topo + s0, k, fa, expected_drv,
                       edge_u.data() + cursor, edge_v.data() + cursor);
      for (int64_t i = 0; i < ec; ++i) {
        st.edge_group_cpu_[static_cast<size_t>(cursor + i)] = g;
      }
    }
    cursor += ec;
  }

  // Map vertex -> incoming edge index & parent edge pointers
  std::vector<int64_t> vtx_to_edge(static_cast<size_t>(total_vtx), -1);
  for (int64_t e = 0; e < total_edges; ++e) {
    vtx_to_edge[static_cast<size_t>(edge_v[static_cast<size_t>(e)])] = e;
  }
  st.parent_edge_cpu_.resize(static_cast<size_t>(total_edges));
  for (int64_t e = 0; e < total_edges; ++e) {
    st.parent_edge_cpu_[static_cast<size_t>(e)] = vtx_to_edge[static_cast<size_t>(edge_u[static_cast<size_t>(e)])];
  }

  // Compute depths via memoized recursion / path walk (O(E) total!)
  std::vector<int32_t> depth(static_cast<size_t>(total_edges), -1);
  int32_t max_d = 0;
  std::vector<int64_t> chain;
  for (int64_t e = 0; e < total_edges; ++e) {
    if (depth[static_cast<size_t>(e)] >= 0) continue;
    chain.clear();
    int64_t cur = e;
    while (cur >= 0 && depth[static_cast<size_t>(cur)] < 0) {
      chain.push_back(cur);
      cur = st.parent_edge_cpu_[static_cast<size_t>(cur)];
      TORCH_CHECK(static_cast<int64_t>(chain.size()) <= 2 * max_degree + 32,
                  "cycle detected in Steiner edge parent pointers");
    }
    int32_t base_d = (cur >= 0) ? depth[static_cast<size_t>(cur)] : -1;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
      base_d += 1;
      depth[static_cast<size_t>(*it)] = base_d;
      if (base_d > max_d) max_d = base_d;
    }
  }
  st.max_depth_ = static_cast<int64_t>(max_d) + 1;

  // Group edges by depth into flat CSR level_offsets / level_edges / level_parents
  std::vector<int64_t> level_counts(static_cast<size_t>(st.max_depth_), 0);
  for (int64_t e = 0; e < total_edges; ++e) {
    level_counts[static_cast<size_t>(depth[static_cast<size_t>(e)])] += 1;
  }
  st.level_offsets_cpu_.assign(static_cast<size_t>(st.max_depth_ + 1), 0);
  for (int64_t d = 0; d < st.max_depth_; ++d) {
    st.level_offsets_cpu_[static_cast<size_t>(d + 1)] =
        st.level_offsets_cpu_[static_cast<size_t>(d)] + level_counts[static_cast<size_t>(d)];
  }
  st.level_edges_cpu_.resize(static_cast<size_t>(total_edges));
  st.level_parents_cpu_.resize(static_cast<size_t>(total_edges));
  std::vector<int64_t> level_pos(st.level_offsets_cpu_.begin(), st.level_offsets_cpu_.begin() + st.max_depth_);
  for (int64_t e = 0; e < total_edges; ++e) {
    const int64_t d = depth[static_cast<size_t>(e)];
    const int64_t slot = level_pos[static_cast<size_t>(d)]++;
    st.level_edges_cpu_[static_cast<size_t>(slot)] = e;
    st.level_parents_cpu_[static_cast<size_t>(slot)] = st.parent_edge_cpu_[static_cast<size_t>(e)];
  }

  // Build c_rel_x / c_rel_y in compact (or native) pin namespace & perform top-down 2*gamma coalescing
  std::vector<int64_t> c_rel_x(static_cast<size_t>(total_vtx), -1);
  std::vector<int64_t> c_rel_y(static_cast<size_t>(total_vtx), -1);
  const int64_t pin_limit = std::min<int64_t>(real_pin_limit, total_vtx);
  if (is_compact) {
    for (int64_t v = 0; v < pin_limit; ++v) {
      c_rel_x[static_cast<size_t>(v)] = native_to_compact[static_cast<size_t>(v)];
      c_rel_y[static_cast<size_t>(v)] = native_to_compact[static_cast<size_t>(v)];
    }
    for (int64_t v = pin_limit; v < total_vtx; ++v) {
      const int64_t rx = rel_x[v];
      const int64_t ry = rel_y[v];
      if (rx >= 0 && rx < real_pin_limit) c_rel_x[static_cast<size_t>(v)] = native_to_compact[static_cast<size_t>(rx)];
      if (ry >= 0 && ry < real_pin_limit) c_rel_y[static_cast<size_t>(v)] = native_to_compact[static_cast<size_t>(ry)];
    }
  } else {
    for (int64_t v = 0; v < pin_limit; ++v) {
      c_rel_x[static_cast<size_t>(v)] = v;
      c_rel_y[static_cast<size_t>(v)] = v;
    }
    for (int64_t v = pin_limit; v < total_vtx; ++v) {
      c_rel_x[static_cast<size_t>(v)] = rel_x[v];
      c_rel_y[static_cast<size_t>(v)] = rel_y[v];
    }
  }

  const auto pos_cpu_f64 = pin_pos.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const double* x0 = pos_cpu_f64.data_ptr<double>();
  const double* y0 = x0 + st.num_pins_;

  std::vector<int64_t> tilde_rel_x = c_rel_x;
  std::vector<int64_t> tilde_rel_y = c_rel_y;
  int64_t merges = 0;
  for (int64_t d = 0; d < st.max_depth_; ++d) {
    const int64_t beg = st.level_offsets_cpu_[static_cast<size_t>(d)];
    const int64_t end = st.level_offsets_cpu_[static_cast<size_t>(d + 1)];
    for (int64_t i = beg; i < end; ++i) {
      const size_t e = static_cast<size_t>(st.level_edges_cpu_[static_cast<size_t>(i)]);
      const int64_t v = edge_v[e];
      if (v < real_pin_limit) continue;
      const int64_t u = edge_u[e];
      const int64_t pu_x = tilde_rel_x[static_cast<size_t>(u)];
      const int64_t pv0_x = c_rel_x[static_cast<size_t>(v)];
      if (std::abs(x0[pu_x] - x0[pv0_x]) <= st.coalesce_tau_coord_) {
        tilde_rel_x[static_cast<size_t>(v)] = pu_x;
        if (pu_x != pv0_x) ++merges;
      } else {
        tilde_rel_x[static_cast<size_t>(v)] = pv0_x;
      }
      const int64_t pu_y = tilde_rel_y[static_cast<size_t>(u)];
      const int64_t pv0_y = c_rel_y[static_cast<size_t>(v)];
      if (std::abs(y0[pu_y] - y0[pv0_y]) <= st.coalesce_tau_coord_) {
        tilde_rel_y[static_cast<size_t>(v)] = pu_y;
        if (pu_y != pv0_y) ++merges;
      } else {
        tilde_rel_y[static_cast<size_t>(v)] = pv0_y;
      }
    }
  }
  st.coalesced_axis_merges_ = merges;

  st.px_u_cpu_.resize(static_cast<size_t>(total_edges));
  st.px_v_cpu_.resize(static_cast<size_t>(total_edges));
  st.py_u_cpu_.resize(static_cast<size_t>(total_edges));
  st.py_v_cpu_.resize(static_cast<size_t>(total_edges));
  st.active_x_cpu_.resize(static_cast<size_t>(total_edges));
  st.active_y_cpu_.resize(static_cast<size_t>(total_edges));
  for (int64_t e = 0; e < total_edges; ++e) {
    const size_t idx = static_cast<size_t>(e);
    const size_t u = static_cast<size_t>(edge_u[idx]);
    const size_t v = static_cast<size_t>(edge_v[idx]);
    st.px_u_cpu_[idx] = tilde_rel_x[u];
    st.px_v_cpu_[idx] = tilde_rel_x[v];
    st.py_u_cpu_[idx] = tilde_rel_y[u];
    st.py_v_cpu_[idx] = tilde_rel_y[v];
    st.active_x_cpu_[idx] = (st.px_u_cpu_[idx] != st.px_v_cpu_[idx]) ? 1 : 0;
    st.active_y_cpu_[idx] = (st.py_u_cpu_[idx] != st.py_v_cpu_[idx]) ? 1 : 0;
  }

  // Per-segment calibrated (r_e, c_e) and per-group wire-cap scale (for LSE/star load)
  st.edge_r_cpu_.assign(static_cast<size_t>(total_edges), st.r_unit);
  st.edge_c_cpu_.assign(static_cast<size_t>(total_edges), st.c_unit);
  st.group_c_scale_cpu_.assign(static_cast<size_t>(G), 1.0);
  if (seg_rc_cal != nullptr && seg_rc_cal->num_placement_nets > 0 && !is_compact) {
    const double inv_u = 1.0 / std::max(st.units_per_um, 1e-6);
    const double r_lo = (seg_rc_cal->min_r_bound > 0.0) ? seg_rc_cal->min_r_bound : (0.25 * st.r_unit);
    const double r_hi = (seg_rc_cal->max_r_bound > r_lo) ? seg_rc_cal->max_r_bound : (3.0 * st.r_unit);
    const double c_lo = (seg_rc_cal->min_c_bound > 0.0) ? seg_rc_cal->min_c_bound : (0.25 * st.c_unit);
    const double c_hi = (seg_rc_cal->max_c_bound > c_lo) ? seg_rc_cal->max_c_bound : (3.0 * st.c_unit);

    // 1. Compute per-group Steiner directional lengths (um) for detour ratio calibration
    std::vector<double> st_len_x(static_cast<size_t>(G), 0.0);
    std::vector<double> st_len_y(static_cast<size_t>(G), 0.0);
    for (int64_t e = 0; e < total_edges; ++e) {
      const size_t idx = static_cast<size_t>(e);
      const size_t g = static_cast<size_t>(st.edge_group_cpu_[idx]);
      if (st.active_x_cpu_[idx]) {
        st_len_x[g] += std::abs(x0[st.px_u_cpu_[idx]] - x0[st.px_v_cpu_[idx]]) * inv_u;
      }
      if (st.active_y_cpu_[idx]) {
        st_len_y[g] += std::abs(y0[st.py_u_cpu_[idx]] - y0[st.py_v_cpu_[idx]]) * inv_u;
      }
    }

    // 2. Per-group directional detour ratios (clamped to [1.0, 2.0]) & LSE/star cap scale
    std::vector<double> alpha_x(static_cast<size_t>(G), 1.0);
    std::vector<double> alpha_y(static_cast<size_t>(G), 1.0);
    for (int64_t g = 0; g < G; ++g) {
      const int64_t nid = g_pnets[static_cast<size_t>(g)];
      if (nid < 0 || nid >= seg_rc_cal->num_placement_nets ||
          !seg_rc_cal->net_valid[static_cast<size_t>(nid)]) {
        continue;
      }
      const size_t nu = static_cast<size_t>(nid);
      const double gr_lx = seg_rc_cal->net_gr_len_x_um[nu];
      const double gr_ly = seg_rc_cal->net_gr_len_y_um[nu];
      const double gr_lt = gr_lx + gr_ly;
      const double slx = st_len_x[static_cast<size_t>(g)];
      const double sly = st_len_y[static_cast<size_t>(g)];
      const double slt = slx + sly;
      const double a_tot = (slt > 0.5 && gr_lt > 0.0) ? std::clamp(gr_lt / slt, 1.0, 2.0) : 1.0;
      alpha_x[static_cast<size_t>(g)] =
          (slx > 1.0 && gr_lx > 0.0) ? std::clamp(gr_lx / slx, 1.0, 2.0) : a_tot;
      alpha_y[static_cast<size_t>(g)] =
          (sly > 1.0 && gr_ly > 0.0) ? std::clamp(gr_ly / sly, 1.0, 2.0) : a_tot;

      // Net-level effective cap ratio for deg<=3 LSE and star load terms
      double net_c_avg = st.c_unit;
      if (gr_lt > 1e-6) {
        net_c_avg = (gr_lx * seg_rc_cal->net_c_x[nu] + gr_ly * seg_rc_cal->net_c_y[nu]) / gr_lt;
      } else if (seg_rc_cal->net_c_x[nu] > 0.0 && seg_rc_cal->net_c_y[nu] > 0.0) {
        net_c_avg = 0.5 * (seg_rc_cal->net_c_x[nu] + seg_rc_cal->net_c_y[nu]);
      }
      const double eff_c = std::clamp(a_tot * net_c_avg, c_lo, c_hi);
      if (st.c_unit > 0.0) {
        st.group_c_scale_cpu_[static_cast<size_t>(g)] = std::clamp(eff_c / st.c_unit, 0.25, 3.0);
      }
    }

    // 3. Per-segment local 3D layer RC matching + directional detour inflation
    const double unscale = seg_rc_cal->coord_unscale;
    const double shx = seg_rc_cal->shift_x_dbu;
    const double shy = seg_rc_cal->shift_y_dbu;
    const int64_t pad = std::max<int64_t>(1, seg_rc_cal->gcell_pitch_dbu);
    const bool has_segs = !seg_rc_cal->segs.empty() &&
        static_cast<int64_t>(seg_rc_cal->net_seg_start.size()) == seg_rc_cal->num_placement_nets + 1;
    // Cap exact linear per-segment bbox matching to bounded-degree nets so
    // high-fanout nets avoid O(K^2) matching and use their net-level directional
    // 3D layer RC averages in O(1) per edge.
    constexpr int64_t kMaxLinearSegMatch = 128;
    double sum_rs = 0.0, sum_cs = 0.0;
    int64_t cal_cnt = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : sum_rs, sum_cs, cal_cnt) if (total_edges >= 256)
#endif
    for (int64_t e = 0; e < total_edges; ++e) {
      const size_t idx = static_cast<size_t>(e);
      const size_t g = static_cast<size_t>(st.edge_group_cpu_[idx]);
      const int64_t nid = g_pnets[g];
      if (nid < 0 || nid >= seg_rc_cal->num_placement_nets ||
          !seg_rc_cal->net_valid[static_cast<size_t>(nid)]) {
        continue;
      }
      const size_t nu = static_cast<size_t>(nid);
      const double dx = st.active_x_cpu_[idx]
          ? std::abs(x0[st.px_u_cpu_[idx]] - x0[st.px_v_cpu_[idx]]) : 0.0;
      const double dy = st.active_y_cpu_[idx]
          ? std::abs(y0[st.py_u_cpu_[idx]] - y0[st.py_v_cpu_[idx]]) : 0.0;
      const double dt = dx + dy;
      const double wx = (dt > 1e-9) ? (dx / dt) : (st.active_x_cpu_[idx] ? 1.0 : 0.5);
      const double wy = 1.0 - wx;

      double rx = seg_rc_cal->net_r_x[nu] > 0.0 ? seg_rc_cal->net_r_x[nu] : st.r_unit;
      double cx = seg_rc_cal->net_c_x[nu] > 0.0 ? seg_rc_cal->net_c_x[nu] : st.c_unit;
      double ry = seg_rc_cal->net_r_y[nu] > 0.0 ? seg_rc_cal->net_r_y[nu] : st.r_unit;
      double cy = seg_rc_cal->net_c_y[nu] > 0.0 ? seg_rc_cal->net_c_y[nu] : st.c_unit;

      if (has_segs && dt > 1e-9) {
        const int64_t sb = seg_rc_cal->net_seg_start[nu];
        const int64_t se = seg_rc_cal->net_seg_start[nu + 1];
        const int64_t seg_cnt = se - sb;
        if (seg_cnt > 0 && seg_cnt <= kMaxLinearSegMatch) {
          const int64_t ux_d = static_cast<int64_t>(std::llround(x0[st.px_u_cpu_[idx]] * unscale + shx));
          const int64_t vx_d = static_cast<int64_t>(std::llround(x0[st.px_v_cpu_[idx]] * unscale + shx));
          const int64_t uy_d = static_cast<int64_t>(std::llround(y0[st.py_u_cpu_[idx]] * unscale + shy));
          const int64_t vy_d = static_cast<int64_t>(std::llround(y0[st.py_v_cpu_[idx]] * unscale + shy));
          const int64_t bxl = std::min(ux_d, vx_d) - pad;
          const int64_t bxh = std::max(ux_d, vx_d) + pad;
          const int64_t byl = std::min(uy_d, vy_d) - pad;
          const int64_t byh = std::max(uy_d, vy_d) + pad;

          double lrx = 0.0, lcx = 0.0, llx = 0.0;
          double lry = 0.0, lcy = 0.0, lly = 0.0;
          for (int64_t si = sb; si < se; ++si) {
            const auto& ws = seg_rc_cal->segs[static_cast<size_t>(si)];
            const int64_t sx1 = static_cast<int64_t>(ws.x1_dbu);
            const int64_t sx2 = static_cast<int64_t>(ws.x2_dbu);
            const int64_t sy1 = static_cast<int64_t>(ws.y1_dbu);
            const int64_t sy2 = static_cast<int64_t>(ws.y2_dbu);
            const int64_t sxl = std::min(sx1, sx2);
            const int64_t sxh = std::max(sx1, sx2);
            const int64_t syl = std::min(sy1, sy2);
            const int64_t syh = std::max(sy1, sy2);
            if (sxh < bxl || sxl > bxh || syh < byl || syl > byh) continue;
            const double slen = static_cast<double>(std::abs(sx2 - sx1) + std::abs(sy2 - sy1));
            if (slen <= 0.0) continue;
            if (ws.is_horiz) {
              lrx += static_cast<double>(ws.r_per_um) * slen;
              lcx += static_cast<double>(ws.c_per_um) * slen;
              llx += slen;
            } else {
              lry += static_cast<double>(ws.r_per_um) * slen;
              lcy += static_cast<double>(ws.c_per_um) * slen;
              lly += slen;
            }
          }
          if (llx > 0.0) { rx = lrx / llx; cx = lcx / llx; }
          if (lly > 0.0) { ry = lry / lly; cy = lcy / lly; }
        }
      }

      const double re = std::clamp(wx * alpha_x[g] * rx + wy * alpha_y[g] * ry, r_lo, r_hi);
      const double ce = std::clamp(wx * alpha_x[g] * cx + wy * alpha_y[g] * cy, c_lo, c_hi);
      st.edge_r_cpu_[idx] = re;
      st.edge_c_cpu_[idx] = ce;
      if (st.r_unit > 0.0) sum_rs += re / st.r_unit;
      if (st.c_unit > 0.0) sum_cs += ce / st.c_unit;
      ++cal_cnt;
    }
    if (cal_cnt > 0) {
      st.has_seg_rc_cal_ = true;
      st.calibrated_edge_count_ = cal_cnt;
      st.mean_r_scale_ = sum_rs / static_cast<double>(cal_cnt);
      st.mean_c_scale_ = sum_cs / static_cast<double>(cal_cnt);
      st.egr_congestion_ratio_ = seg_rc_cal->egr_congestion_ratio;
    }
  }

  // Bottom-up subtree_base_cap, own_pin_cap, active desc_count, & active desc_active_cap
  const auto caps_cpu_f64 = generic_caps.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const double* caps_ptr = caps_cpu_f64.data_ptr<double>();
  st.own_pin_cap_cpu_.assign(static_cast<size_t>(total_edges), 0.0);
  st.subtree_base_cap_cpu_.assign(static_cast<size_t>(total_edges), 0.0);
  st.desc_count_cpu_.assign(static_cast<size_t>(total_edges), 0.0);
  st.desc_active_cap_cpu_.assign(static_cast<size_t>(total_edges), 0.0);
  for (int64_t e = 0; e < total_edges; ++e) {
    const size_t idx = static_cast<size_t>(e);
    const int64_t v = edge_v[idx];
    if (v < real_pin_limit) {
      const int64_t cpin = is_compact ? native_to_compact[static_cast<size_t>(v)] : v;
      if (cpin >= 0 && cpin < st.num_pins_) {
        st.own_pin_cap_cpu_[idx] = caps_ptr[cpin];
        st.subtree_base_cap_cpu_[idx] = caps_ptr[cpin];
      }
    }
  }
  for (int64_t d = st.max_depth_ - 1; d >= 1; --d) {
    const int64_t beg = st.level_offsets_cpu_[static_cast<size_t>(d)];
    const int64_t end = st.level_offsets_cpu_[static_cast<size_t>(d + 1)];
    for (int64_t i = beg; i < end; ++i) {
      const size_t e = static_cast<size_t>(st.level_edges_cpu_[static_cast<size_t>(i)]);
      const size_t p = static_cast<size_t>(st.level_parents_cpu_[static_cast<size_t>(i)]);
      st.subtree_base_cap_cpu_[p] += st.subtree_base_cap_cpu_[e];
      const bool act = (st.active_x_cpu_[e] || st.active_y_cpu_[e]);
      st.desc_count_cpu_[p] += (act ? 1.0 : 0.0) + st.desc_count_cpu_[e];
      st.desc_active_cap_cpu_[p] += (act ? st.edge_c_cpu_[e] : 0.0) + st.desc_active_cap_cpu_[e];
    }
  }

  // Map Star pair p -> incoming edge index of sink_pin_ids[p]
  std::vector<uint8_t> uncov_pairs(static_cast<size_t>(P), 0);
  bool any_uncov = false;
  for (int64_t p = 0; p < P; ++p) {
    const int64_t g = pair_nets[p];
    if (!covered_vec[static_cast<size_t>(g)]) {
      uncov_pairs[static_cast<size_t>(p)] = 1;
      any_uncov = true;
      continue;
    }
    const int64_t snk_compact = sinks_cpu[static_cast<size_t>(p)];
    const int64_t snk_vtx = is_compact ? (*compact_to_native_pin_ids)[static_cast<size_t>(snk_compact)] : snk_compact;
    const int64_t se = (snk_vtx >= 0 && snk_vtx < total_vtx) ? vtx_to_edge[static_cast<size_t>(snk_vtx)] : -1;
    st.sink_edge_idx_cpu_[static_cast<size_t>(p)] = se;
    if (se < 0) {
      uncov_pairs[static_cast<size_t>(p)] = 1;
      any_uncov = true;
    }
  }
  st.has_uncovered_pairs_ = any_uncov;
  st.has_covered_nets_ = false;
  st.has_rem_lse_nets_ = false;
  for (int64_t g = 0; g < G; ++g) {
    const bool cov = covered_vec[static_cast<size_t>(g)] != 0;
    if (cov) st.has_covered_nets_ = true;
    else st.has_rem_lse_nets_ = true;
  }

  // Upload device tensors
  st.covered_net_mask = torch::tensor(covered_vec, torch::kUInt8).to(device, torch::kBool);
  st.is_deg_le3_net = torch::tensor(deg_le3_vec, torch::kUInt8).to(device, torch::kBool);
  st.uncovered_pair_mask = torch::tensor(uncov_pairs, torch::kUInt8).to(device, torch::kBool);
  st.edge_group = torch::tensor(st.edge_group_cpu_, torch::kLong).to(device);
  st.parent_edge = torch::tensor(st.parent_edge_cpu_, torch::kLong).to(device);
  st.px_u = torch::tensor(st.px_u_cpu_, torch::kLong).to(device);
  st.px_v = torch::tensor(st.px_v_cpu_, torch::kLong).to(device);
  st.py_u = torch::tensor(st.py_u_cpu_, torch::kLong).to(device);
  st.py_v = torch::tensor(st.py_v_cpu_, torch::kLong).to(device);
  st.active_x = torch::tensor(st.active_x_cpu_, torch::kUInt8).to(device);
  st.active_y = torch::tensor(st.active_y_cpu_, torch::kUInt8).to(device);
  st.desc_count = torch::tensor(st.desc_count_cpu_, torch::kFloat64).to(device);
  st.desc_active_cap = torch::tensor(st.desc_active_cap_cpu_, torch::kFloat64).to(device);
  st.edge_r = torch::tensor(st.edge_r_cpu_, torch::kFloat64).to(device);
  st.edge_c = torch::tensor(st.edge_c_cpu_, torch::kFloat64).to(device);
  st.group_c_scale = torch::tensor(st.group_c_scale_cpu_, torch::kFloat64).to(device);
  st.subtree_base_cap = torch::tensor(st.subtree_base_cap_cpu_, torch::kFloat64).to(device, dtype);
  st.sink_edge_idx = torch::tensor(st.sink_edge_idx_cpu_, torch::kLong).to(device);
  st.level_edges = torch::tensor(st.level_edges_cpu_, torch::kLong).to(device);
  st.level_parents = torch::tensor(st.level_parents_cpu_, torch::kLong).to(device);
  return st;
}

torch::Tensor CoalescedSteiner::objective(
    const StarPinPair& star,
    const torch::Tensor& pin_pos,
    const torch::Tensor& generic_caps,
    const torch::Tensor& delay_weight,
    const torch::Tensor& star_load_weight,
    const torch::Tensor& group_env_load,
    StarDistance distance,
    StarLoadGeometry load_geometry,
    double gamma,
    const torch::Tensor& impulse_weight) const {
  auto total = torch::zeros({}, pin_pos.options());
  const bool use_steiner_load = (load_geometry == StarLoadGeometry::CoalescedSteinerLse) && group_env_load.defined();
  const bool use_net_lse_load = (load_geometry == StarLoadGeometry::NetLogSumExp) && group_env_load.defined();

  torch::Tensor group_steiner_load;
  torch::Tensor group_rem_lse_load;
  if (use_steiner_load) {
    if (has_covered_nets_) {
      group_steiner_load = torch::where(covered_net_mask, group_env_load, torch::zeros_like(group_env_load));
    }
    if (has_rem_lse_nets_) {
      group_rem_lse_load = torch::where(~covered_net_mask, group_env_load, torch::zeros_like(group_env_load));
    }
  } else if (use_net_lse_load) {
    group_rem_lse_load = group_env_load;
  }

  // 1. Covered (< max_degree) nets: fused rooted Steiner Elmore + load + optional impulse
  if (num_edges_ > 0) {
    const auto gl_arg = group_steiner_load.defined() ? group_steiner_load : torch::empty({0}, pin_pos.options());
    const auto iw_arg = (impulse_weight.defined() && impulse_weight.numel() > 0)
                            ? impulse_weight
                            : torch::empty({0}, pin_pos.options());
    if (pin_pos.is_cpu()) {
      total = total + CoalescedSteinerElmoreCpuFunction::apply(
          pin_pos, delay_weight, gl_arg, iw_arg, this, static_cast<int64_t>(distance), gamma);
    }
#if ECC_PLACEOPT_HAS_CUDA
    else if (pin_pos.is_cuda()) {
      if (iw_arg.numel() > 0) {
        auto pp_cpu = pin_pos.to(torch::kCPU).requires_grad_(pin_pos.requires_grad());
        auto o_cpu = CoalescedSteinerElmoreCpuFunction::apply(
            pp_cpu, delay_weight.to(torch::kCPU), gl_arg.to(torch::kCPU), iw_arg.to(torch::kCPU),
            this, static_cast<int64_t>(distance), gamma);
        total = total + o_cpu.to(pin_pos.device());
      } else {
        total = total + CoalescedSteinerElmoreCudaFunction::apply(
            pin_pos, delay_weight, gl_arg, this, static_cast<int64_t>(distance), gamma);
      }
    }
#endif
    else {
      TORCH_CHECK(false, "CoalescedSteiner::objective unsupported device");
    }
  }

  // 2. Uncovered pairs (Star Elmore delay) + Star pair-load part
  const bool has_star_load = star_load_weight.defined() && star_load_weight.numel() > 0;
  if (has_uncovered_pairs_ || has_star_load) {
    const auto w_uncov = has_uncovered_pairs_
        ? torch::where(uncovered_pair_mask, delay_weight.detach(), torch::zeros_like(delay_weight))
        : torch::zeros_like(delay_weight);
    auto sl = has_star_load ? star_load_weight.detach() : torch::zeros_like(delay_weight);
    if (has_star_load && has_seg_rc_cal_ && group_c_scale.defined() && group_c_scale.numel() == num_groups_) {
      sl = sl * group_c_scale.to(sl.options()).index_select(0, star.pair_net);
    }
    total = total + star.objective(pin_pos, generic_caps, w_uncov, sl, distance, StarLoadGeometry::Pair, gamma);
  }

  // 3. Remaining nets (deg <= 3 or uncovered, or all nets in NetLogSumExp mode): NetLogSumExp load
  if (group_rem_lse_load.defined() && group_rem_lse_load.numel() > 0) {
    auto rem_lse = group_rem_lse_load;
    if (has_seg_rc_cal_ && group_c_scale.defined() && group_c_scale.numel() == num_groups_) {
      rem_lse = rem_lse * group_c_scale.to(rem_lse.options());
    }
    total = total + star.net_lse_objective(pin_pos, rem_lse, gamma);
  }
  return total;
}

torch::Tensor CoalescedSteiner::rowsum(
    const StarPinPair& star,
    const torch::Tensor& pin_pos,
    const torch::Tensor& generic_caps,
    const torch::Tensor& delay_weight,
    const torch::Tensor& star_load_weight,
    const torch::Tensor& group_env_load,
    const torch::Tensor& pin_to_node,
    int64_t num_nodes,
    int64_t num_movable,
    StarDistance distance,
    StarLoadGeometry load_geometry,
    double gamma,
    int elmore_axes,
    bool full_linear_slope,
    const torch::Tensor& impulse_weight) const {
  torch::NoGradGuard no_grad;
  auto total = pin_pos.new_zeros({2 * num_nodes});
  if (num_movable <= 0) return total;

  const bool use_steiner_load = (load_geometry == StarLoadGeometry::CoalescedSteinerLse) && group_env_load.defined();
  const bool use_net_lse_load = (load_geometry == StarLoadGeometry::NetLogSumExp) && group_env_load.defined();

  torch::Tensor group_steiner_load;
  torch::Tensor group_rem_lse_load;
  if (use_steiner_load) {
    if (has_covered_nets_) {
      group_steiner_load = torch::where(covered_net_mask, group_env_load.clamp_min(0.0), torch::zeros_like(group_env_load));
    }
    if (has_rem_lse_nets_) {
      group_rem_lse_load = torch::where(~covered_net_mask, group_env_load.clamp_min(0.0), torch::zeros_like(group_env_load));
    }
  } else if (use_net_lse_load) {
    group_rem_lse_load = group_env_load.clamp_min(0.0);
  }

  // 1. Covered Steiner Elmore + Steiner load + optional impulse 2-axis Gershgorin majorizer
  if (num_edges_ > 0) {
    if (pin_pos.is_cpu()) {
      const auto pp_c = pin_pos.contiguous();
      const auto dw_c = delay_weight.detach().to(pp_c.scalar_type()).contiguous();
      const auto gl_c = group_steiner_load.defined()
          ? group_steiner_load.detach().to(pp_c.scalar_type()).contiguous() : torch::Tensor();
      const auto iw_c = (impulse_weight.defined() && impulse_weight.numel() > 0)
          ? impulse_weight.detach().to(pp_c.scalar_type()).contiguous() : torch::Tensor();
      const auto p2n_c = pin_to_node.detach().to(torch::kCPU, torch::kLong).contiguous();
      const int64_t* p2n = p2n_c.data_ptr<int64_t>();
      const double inv_u = 1.0 / units_per_um;
      const double inv_u2 = inv_u * inv_u;
      const double inv_2g = (distance != StarDistance::L1) ? (1.0 / (2.0 * gamma)) : 0.0;
      const double curv_gamma = std::max(distance == StarDistance::LogSumExp ? 2.0 * gamma : gamma, 1.0e-12);
      const double inv_c_unit = (c_unit > 0.0) ? (1.0 / c_unit) : 0.0;

      std::vector<double> k_sub(static_cast<size_t>(num_edges_), 0.0);
      std::vector<double> elen(static_cast<size_t>(num_edges_), 0.0);
      std::vector<double> abs_dx(static_cast<size_t>(num_edges_), 0.0);
      std::vector<double> abs_dy(static_cast<size_t>(num_edges_), 0.0);
      std::vector<double> desc_cap(static_cast<size_t>(num_edges_), 0.0);
      std::vector<double> anc_k_r_len(static_cast<size_t>(num_edges_), 0.0);
      std::vector<double> anc_k_r(static_cast<size_t>(num_edges_), 0.0);
      std::vector<double> out_x(static_cast<size_t>(num_movable), 0.0);
      std::vector<double> out_y(static_cast<size_t>(num_movable), 0.0);

      AT_DISPATCH_FLOATING_TYPES(pp_c.scalar_type(), "CoalescedSteinerRowsumCpu", [&] {
        const scalar_t* px = pp_c.data_ptr<scalar_t>();
        const scalar_t* py = px + num_pins_;
        const scalar_t* dw = dw_c.data_ptr<scalar_t>();
        const scalar_t* gl = gl_c.defined() ? gl_c.data_ptr<scalar_t>() : nullptr;
        const scalar_t* iw = iw_c.defined() ? iw_c.data_ptr<scalar_t>() : nullptr;

        const int64_t P = static_cast<int64_t>(sink_edge_idx_cpu_.size());
        for (int64_t p = 0; p < P; ++p) {
          const int64_t e = sink_edge_idx_cpu_[static_cast<size_t>(p)];
          if (e >= 0) {
            const double w = static_cast<double>(dw[p]);
            if (w > 0.0) k_sub[static_cast<size_t>(e)] += w;
          }
        }
        std::vector<double> eta_e;
        bool any_imp = false;
        if (iw != nullptr) {
          eta_e.assign(static_cast<size_t>(num_edges_), 0.0);
          for (int64_t p = 0; p < P; ++p) {
            const int64_t e = sink_edge_idx_cpu_[static_cast<size_t>(p)];
            if (e >= 0) {
              const double w = static_cast<double>(iw[p]);
              if (w > 0.0 && std::isfinite(w)) {
                eta_e[static_cast<size_t>(e)] += w;
                any_imp = true;
              }
            }
          }
        }
        for (int64_t e = 0; e < num_edges_; ++e) {
          const size_t idx = static_cast<size_t>(e);
          double fx = 0.0, gxv = 0.0, fy = 0.0, gyv = 0.0;
          if (active_x_cpu_[idx]) {
            const double dx = static_cast<double>(px[px_u_cpu_[idx]]) - static_cast<double>(px[px_v_cpu_[idx]]);
            abs_dx[idx] = std::abs(dx);
            steiner_axis_dist_grad_cpu(dx, distance, gamma, inv_2g, fx, gxv);
          }
          if (active_y_cpu_[idx]) {
            const double dy = static_cast<double>(py[py_u_cpu_[idx]]) - static_cast<double>(py[py_v_cpu_[idx]]);
            abs_dy[idx] = std::abs(dy);
            steiner_axis_dist_grad_cpu(dy, distance, gamma, inv_2g, fy, gyv);
          }
          elen[idx] = (fx + fy) * inv_u;
        }
        for (int64_t d = max_depth_ - 1; d >= 1; --d) {
          const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
          const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
          for (int64_t i = beg; i < end; ++i) {
            const size_t e = static_cast<size_t>(level_edges_cpu_[static_cast<size_t>(i)]);
            const size_t p = static_cast<size_t>(level_parents_cpu_[static_cast<size_t>(i)]);
            k_sub[p] += k_sub[e];
            desc_cap[p] += edge_c_cpu_[e] * elen[e] + desc_cap[e];
          }
        }
        for (int64_t d = 1; d < max_depth_; ++d) {
          const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
          const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
          for (int64_t i = beg; i < end; ++i) {
            const size_t e = static_cast<size_t>(level_edges_cpu_[static_cast<size_t>(i)]);
            const size_t p = static_cast<size_t>(level_parents_cpu_[static_cast<size_t>(i)]);
            const double k_r_p = k_sub[p] * edge_r_cpu_[p];
            anc_k_r_len[e] = anc_k_r_len[p] + k_r_p * elen[p];
            anc_k_r[e] = anc_k_r[p] + ((active_x_cpu_[p] || active_y_cpu_[p]) ? k_r_p : 0.0);
          }
        }
        std::vector<double> g_imp_abs;
        if (any_imp) {
          std::vector<double> q_node(static_cast<size_t>(num_edges_), 0.0);
          std::vector<double> Q_sub(static_cast<size_t>(num_edges_), 0.0);
          std::vector<double> D_node(static_cast<size_t>(num_edges_), 0.0);
          std::vector<double> K_sub(static_cast<size_t>(num_edges_), 0.0);
          for (int64_t e = 0; e < num_edges_; ++e) {
            const size_t idx = static_cast<size_t>(e);
            const double half_ce = 0.5 * edge_c_cpu_[idx] * elen[idx];
            q_node[idx] += own_pin_cap_cpu_[idx] + half_ce;
            const int64_t pe = parent_edge_cpu_[idx];
            if (pe >= 0) q_node[static_cast<size_t>(pe)] += half_ce;
            Q_sub[idx] = subtree_base_cap_cpu_[idx] + half_ce + desc_cap[idx];
          }
          for (int64_t d = 0; d < max_depth_; ++d) {
            const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
            const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
            for (int64_t i = beg; i < end; ++i) {
              const size_t e = static_cast<size_t>(level_edges_cpu_[static_cast<size_t>(i)]);
              const int64_t p = level_parents_cpu_[static_cast<size_t>(i)];
              D_node[e] = ((p >= 0) ? D_node[static_cast<size_t>(p)] : 0.0) + (edge_r_cpu_[e] * elen[e]) * Q_sub[e];
            }
          }
          for (int64_t e = 0; e < num_edges_; ++e) K_sub[static_cast<size_t>(e)] = q_node[static_cast<size_t>(e)] * D_node[static_cast<size_t>(e)];
          for (int64_t d = max_depth_ - 1; d >= 1; --d) {
            const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
            const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
            for (int64_t i = beg; i < end; ++i) {
              const size_t e = static_cast<size_t>(level_edges_cpu_[static_cast<size_t>(i)]);
              const size_t p = static_cast<size_t>(level_parents_cpu_[static_cast<size_t>(i)]);
              K_sub[p] += K_sub[e];
            }
          }
          std::vector<double> bar_B(static_cast<size_t>(num_edges_), 0.0), bar_D(static_cast<size_t>(num_edges_), 0.0);
          std::vector<double> bar_K(static_cast<size_t>(num_edges_), 0.0), bar_Q(static_cast<size_t>(num_edges_), 0.0);
          std::vector<double> bar_q(static_cast<size_t>(num_edges_), 0.0), bar_R(static_cast<size_t>(num_edges_), 0.0);
          for (int64_t e = 0; e < num_edges_; ++e) {
            const size_t idx = static_cast<size_t>(e);
            bar_B[idx] = 2.0 * eta_e[idx];
            bar_D[idx] = -2.0 * D_node[idx] * eta_e[idx];
          }
          for (int64_t d = max_depth_ - 1; d >= 0; --d) {
            const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
            const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
            for (int64_t i = beg; i < end; ++i) {
              const size_t e = static_cast<size_t>(level_edges_cpu_[static_cast<size_t>(i)]);
              const int64_t p = level_parents_cpu_[static_cast<size_t>(i)];
              bar_R[e] += bar_B[e] * K_sub[e];
              bar_K[e] += bar_B[e] * (edge_r_cpu_[e] * elen[e]);
              if (p >= 0) bar_B[static_cast<size_t>(p)] += bar_B[e];
            }
          }
          for (int64_t d = 0; d < max_depth_; ++d) {
            const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
            const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
            for (int64_t i = beg; i < end; ++i) {
              const size_t e = static_cast<size_t>(level_edges_cpu_[static_cast<size_t>(i)]);
              const int64_t p = level_parents_cpu_[static_cast<size_t>(i)];
              if (p >= 0) bar_K[e] += bar_K[static_cast<size_t>(p)];
              bar_q[e] += bar_K[e] * D_node[e];
              bar_D[e] += bar_K[e] * q_node[e];
            }
          }
          for (int64_t d = max_depth_ - 1; d >= 0; --d) {
            const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
            const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
            for (int64_t i = beg; i < end; ++i) {
              const size_t e = static_cast<size_t>(level_edges_cpu_[static_cast<size_t>(i)]);
              const int64_t p = level_parents_cpu_[static_cast<size_t>(i)];
              bar_R[e] += bar_D[e] * Q_sub[e];
              bar_Q[e] += bar_D[e] * (edge_r_cpu_[e] * elen[e]);
              if (p >= 0) bar_D[static_cast<size_t>(p)] += bar_D[e];
            }
          }
          for (int64_t d = 0; d < max_depth_; ++d) {
            const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
            const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
            for (int64_t i = beg; i < end; ++i) {
              const size_t e = static_cast<size_t>(level_edges_cpu_[static_cast<size_t>(i)]);
              const int64_t p = level_parents_cpu_[static_cast<size_t>(i)];
              if (p >= 0) bar_Q[e] += bar_Q[static_cast<size_t>(p)];
              bar_q[e] += bar_Q[e];
            }
          }
          g_imp_abs.resize(static_cast<size_t>(num_edges_), 0.0);
          for (int64_t e = 0; e < num_edges_; ++e) {
            const size_t idx = static_cast<size_t>(e);
            const int64_t pe = parent_edge_cpu_[idx];
            const double bq_par = (pe >= 0) ? bar_q[static_cast<size_t>(pe)] : 0.0;
            g_imp_abs[idx] = std::abs(edge_r_cpu_[idx] * bar_R[idx] + 0.5 * edge_c_cpu_[idx] * (bar_q[idx] + bq_par));
          }
        }
        for (int64_t e = 0; e < num_edges_; ++e) {
          const size_t idx = static_cast<size_t>(e);
          const int64_t nx_u = p2n[px_u_cpu_[idx]];
          const int64_t nx_v = p2n[px_v_cpu_[idx]];
          const int64_t ny_u = p2n[py_u_cpu_[idx]];
          const int64_t ny_v = p2n[py_v_cpu_[idx]];
          const bool diff_x = active_x_cpu_[idx] && (nx_u != nx_v);
          const bool diff_y = active_y_cpu_[idx] && (ny_u != ny_v);
          if (!diff_x && !diff_y) continue;
          const double ks = k_sub[idx];
          const double r_e = edge_r_cpu_[idx];
          const double c_e = edge_c_cpu_[idx];
          const double g_im = any_imp ? g_imp_abs[idx] : 0.0;
          const double lambda_e = ks * r_e * (c_e + desc_active_cap_cpu_[idx]) + c_e * anc_k_r[idx]
              + ((g_im > 0.0) ? (3.0 * g_im / std::max(elen[idx], curv_gamma * inv_u)) : 0.0);
          const double b_raw = gl ? static_cast<double>(gl[edge_group_cpu_[idx]]) : 0.0;
          const double b = std::max(0.0, (inv_c_unit > 0.0) ? (b_raw * (c_e * inv_c_unit)) : b_raw);
          const double g_e = std::max(
              0.0, b + ks * r_e * (subtree_base_cap_cpu_[idx] + c_e * elen[idx] + desc_cap[idx])
                  + c_e * anc_k_r_len[idx]) + g_im;
          const double axis_mult = (elmore_axes >= 2 && diff_x && diff_y) ? 2.0 : 1.0;
          if (diff_x) {
            const bool um = nx_u < num_movable;
            const bool vm = nx_v < num_movable;
            if (um || vm) {
              const double mult = (um && vm) ? 2.0 : 1.0;
              const double hx = mult * (axis_mult * lambda_e * inv_u2
                  + (g_e * inv_u) / std::max(abs_dx[idx], curv_gamma));
              if (um) out_x[static_cast<size_t>(nx_u)] += hx;
              if (vm) out_x[static_cast<size_t>(nx_v)] += hx;
            }
          }
          if (diff_y) {
            const bool um = ny_u < num_movable;
            const bool vm = ny_v < num_movable;
            if (um || vm) {
              const double mult = (um && vm) ? 2.0 : 1.0;
              const double hy = mult * (axis_mult * lambda_e * inv_u2
                  + (g_e * inv_u) / std::max(abs_dy[idx], curv_gamma));
              if (um) out_y[static_cast<size_t>(ny_u)] += hy;
              if (vm) out_y[static_cast<size_t>(ny_v)] += hy;
            }
          }
        }
        scalar_t* dst_x = total.data_ptr<scalar_t>();
        scalar_t* dst_y = dst_x + num_nodes;
        for (int64_t i = 0; i < num_movable; ++i) {
          dst_x[i] = static_cast<scalar_t>(out_x[static_cast<size_t>(i)]);
          dst_y[i] = static_cast<scalar_t>(out_y[static_cast<size_t>(i)]);
        }
      });
    }
#if ECC_PLACEOPT_HAS_CUDA
    else if (pin_pos.is_cuda()) {
      total = total + coalesced_steiner_rowsum_cuda_launch(
          pin_pos, delay_weight, group_steiner_load, pin_to_node,
          edge_group, px_u, px_v, py_u, py_v, active_x, active_y,
          subtree_base_cap, desc_active_cap, edge_r, edge_c, sink_edge_idx,
          level_edges, level_parents, level_offsets_cpu_,
          num_nodes, num_movable, c_unit, units_per_um,
          static_cast<int>(distance), gamma, elmore_axes);
    }
#endif
    else {
      TORCH_CHECK(false, "CoalescedSteiner::rowsum unsupported device");
    }
  }

  // 2. Uncovered Star pairs + Star pair-load part
  const bool has_star_load = star_load_weight.defined() && star_load_weight.numel() > 0;
  if (has_uncovered_pairs_ || has_star_load) {
    const auto w_uncov = has_uncovered_pairs_
        ? torch::where(uncovered_pair_mask, delay_weight.detach(), torch::zeros_like(delay_weight))
        : torch::zeros_like(delay_weight);
    auto sl = has_star_load ? star_load_weight.detach() : torch::zeros_like(delay_weight);
    if (has_star_load && has_seg_rc_cal_ && group_c_scale.defined() && group_c_scale.numel() == num_groups_) {
      sl = sl * group_c_scale.to(sl.options()).index_select(0, star.pair_net);
    }
    total = total + star.rowsum(pin_pos, generic_caps, w_uncov, sl, pin_to_node, num_nodes, num_movable,
                                distance, StarLoadGeometry::Pair, gamma, elmore_axes, full_linear_slope);
  }

  // 3. Remaining nets (deg <= 3 or uncovered, or all nets in NetLogSumExp mode): NetLogSumExp rowsum
  if (group_rem_lse_load.defined() && group_rem_lse_load.numel() > 0) {
    auto rem_lse = group_rem_lse_load;
    if (has_seg_rc_cal_ && group_c_scale.defined() && group_c_scale.numel() == num_groups_) {
      rem_lse = rem_lse * group_c_scale.to(rem_lse.options());
    }
    total = total + star.net_lse_rowsum(pin_pos, rem_lse, pin_to_node,
                                        num_nodes, num_movable, gamma);
  }
  return total;
}

std::pair<torch::Tensor, torch::Tensor> CoalescedSteiner::edge_delay_slopes(
    const torch::Tensor& pin_pos,
    const torch::Tensor& delay_weight,
    StarDistance distance,
    double gamma) const {
  torch::NoGradGuard no_grad;
  const auto f32_opts = pin_pos.options().dtype(torch::kFloat32);
  if (num_edges_ <= 0) {
    return {torch::zeros({0}, f32_opts), torch::zeros({0}, f32_opts)};
  }
#if ECC_PLACEOPT_HAS_CUDA
  if (pin_pos.is_cuda()) {
    return coalesced_steiner_edge_slopes_cuda_launch(
        pin_pos, delay_weight, px_u, px_v, py_u, py_v, active_x, active_y,
        subtree_base_cap, edge_r, edge_c, sink_edge_idx, level_edges, level_parents,
        level_offsets_cpu_, units_per_um, static_cast<int>(distance), gamma);
  }
#endif
  const auto pp_c = pin_pos.contiguous();
  const auto dw_c = delay_weight.detach().abs().to(pp_c.scalar_type()).contiguous();
  const double inv_u = 1.0 / std::max(units_per_um, 1.0e-6);
  const double inv_2g = (distance != StarDistance::L1) ? (1.0 / (2.0 * gamma)) : 0.0;

  std::vector<double> k_sub(static_cast<size_t>(num_edges_), 0.0);
  std::vector<double> elen(static_cast<size_t>(num_edges_), 0.0);
  std::vector<double> desc_cap(static_cast<size_t>(num_edges_), 0.0);
  std::vector<double> anc_k_r_len(static_cast<size_t>(num_edges_), 0.0);
  auto slopes_t = torch::zeros({num_edges_}, f32_opts);
  auto elen_t = torch::zeros({num_edges_}, f32_opts);

  AT_DISPATCH_FLOATING_TYPES(pp_c.scalar_type(), "CoalescedSteinerEdgeSlopesCpu", [&] {
    const scalar_t* px = pp_c.data_ptr<scalar_t>();
    const scalar_t* py = px + num_pins_;
    const scalar_t* dw = dw_c.data_ptr<scalar_t>();
    const int64_t P = static_cast<int64_t>(sink_edge_idx_cpu_.size());
    for (int64_t p = 0; p < P; ++p) {
      const int64_t e = sink_edge_idx_cpu_[static_cast<size_t>(p)];
      if (e >= 0) k_sub[static_cast<size_t>(e)] += static_cast<double>(dw[p]);
    }
    for (int64_t e = 0; e < num_edges_; ++e) {
      const size_t idx = static_cast<size_t>(e);
      double fx = 0.0, gxv = 0.0, fy = 0.0, gyv = 0.0;
      if (active_x_cpu_[idx]) {
        const double dx = static_cast<double>(px[px_u_cpu_[idx]]) - static_cast<double>(px[px_v_cpu_[idx]]);
        steiner_axis_dist_grad_cpu(dx, distance, gamma, inv_2g, fx, gxv);
      }
      if (active_y_cpu_[idx]) {
        const double dy = static_cast<double>(py[py_u_cpu_[idx]]) - static_cast<double>(py[py_v_cpu_[idx]]);
        steiner_axis_dist_grad_cpu(dy, distance, gamma, inv_2g, fy, gyv);
      }
      elen[idx] = (fx + fy) / units_per_um;
    }
    for (int64_t d = max_depth_ - 1; d >= 1; --d) {
      const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
      const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
      for (int64_t i = beg; i < end; ++i) {
        const size_t e = static_cast<size_t>(level_edges_cpu_[static_cast<size_t>(i)]);
        const size_t p = static_cast<size_t>(level_parents_cpu_[static_cast<size_t>(i)]);
        k_sub[p] += k_sub[e];
        desc_cap[p] += edge_c_cpu_[e] * elen[e] + desc_cap[e];
      }
    }
    for (int64_t d = 1; d < max_depth_; ++d) {
      const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
      const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
      for (int64_t i = beg; i < end; ++i) {
        const size_t e = static_cast<size_t>(level_edges_cpu_[static_cast<size_t>(i)]);
        const size_t p = static_cast<size_t>(level_parents_cpu_[static_cast<size_t>(i)]);
        anc_k_r_len[e] = anc_k_r_len[p] + k_sub[p] * edge_r_cpu_[p] * elen[p];
      }
    }
    float* s_ptr = slopes_t.data_ptr<float>();
    float* l_ptr = elen_t.data_ptr<float>();
    for (int64_t e = 0; e < num_edges_; ++e) {
      const size_t idx = static_cast<size_t>(e);
      const double r_e = edge_r_cpu_[idx];
      const double c_e = edge_c_cpu_[idx];
      const double g = std::max(
          0.0, k_sub[idx] * r_e * (subtree_base_cap_cpu_[idx] + c_e * elen[idx] + desc_cap[idx])
              + c_e * anc_k_r_len[idx]);
      s_ptr[idx] = static_cast<float>(g * inv_u);
      l_ptr[idx] = static_cast<float>(elen[idx]);
    }
  });
  return {slopes_t, elen_t};
}

torch::Tensor CoalescedSteiner::bottom_up_descendant_sum(const torch::Tensor& edge_vals) const {
  torch::NoGradGuard no_grad;
  TORCH_CHECK(edge_vals.defined() && edge_vals.numel() == num_edges_,
              "bottom_up_descendant_sum expects tensor of length num_edges=", num_edges_);
  auto vals = edge_vals.detach().reshape({num_edges_});
  auto desc = torch::zeros_like(vals);
  if (num_edges_ <= 0 || max_depth_ <= 1) return desc;
  const auto le = level_edges.device() == vals.device() ? level_edges : level_edges.to(vals.device());
  const auto lp = level_parents.device() == vals.device() ? level_parents : level_parents.to(vals.device());
  for (int64_t d = max_depth_ - 1; d >= 1; --d) {
    const int64_t beg = level_offsets_cpu_[static_cast<size_t>(d)];
    const int64_t end = level_offsets_cpu_[static_cast<size_t>(d + 1)];
    if (beg >= end) continue;
    const auto edges = le.narrow(0, beg, end - beg);
    const auto parents = lp.narrow(0, beg, end - beg);
    const auto contrib = vals.index_select(0, edges) + desc.index_select(0, edges);
    desc.index_add_(0, parents, contrib);
  }
  return desc;
}

}  // namespace ecc_placeopt::ops
