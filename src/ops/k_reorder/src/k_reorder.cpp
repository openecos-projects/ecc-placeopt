/**
 * @file   global_swap.cpp
 * @author Yibo Lin
 * @date   Jan 2019
 */
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>
#include "utility/src/torch.h"
#include "utility/src/utils.h"
// database dependency
#include "utility/src/detailed_place_db.h"
#include "utility/src/make_placedb.h"
// local dependency
#include "k_reorder/src/compute_independent_rows.h"
#include "k_reorder/src/compute_reorder_instances.h"
#include "k_reorder/src/quick_perm.h"

DREAMPLACE_BEGIN_NAMESPACE

#define MAX_NUM_THREADS 128
//#define DEBUG

template <typename T>
struct KReorderState {
  std::vector<std::vector<int> > row2node_map;
  std::vector<std::vector<int> > permutations;
  std::vector<unsigned char> net_markers;
  std::vector<T> node_space_x;  ///< cell size with spaces
  std::vector<T> target_x[MAX_NUM_THREADS];
  std::vector<T> target_sizes[MAX_NUM_THREADS];
  std::vector<int> target_nodes[MAX_NUM_THREADS];

  std::vector<unsigned char>
      adjacency_matrix;                      ///< adjacency matrix for row graph
  std::vector<std::vector<int> > row_graph;  ///< adjacency list for row graph
  std::vector<std::vector<int> > independent_rows;
  std::vector<std::vector<KReorderInstance> > reorder_instances;

  int K;
  int num_moved;
  int num_threads;
};

template <typename T>
void compute_position(const DetailedPlaceDB<T>& db, KReorderState<T>& state,
                      int row_id, int idx_bgn, int idx_end, int permute_id) {
  auto row2nodes = state.row2node_map.at(row_id).data() + idx_bgn;
  auto const& permutation = state.permutations.at(permute_id);
  int K = idx_end - idx_bgn;

  int tid = omp_get_thread_num();
  auto& target_x = state.target_x[tid];
  auto& target_sizes = state.target_sizes[tid];

  target_x.resize(idx_end - idx_bgn);
  target_sizes.resize(idx_end - idx_bgn);

  // find left boundary
  if (K) {
    int node_id = row2nodes[0];
    target_x.at(0) = db.x[node_id];
  }
  // record sizes, and pack to left
  for (int i = 0; i < K; ++i) {
    int node_id = row2nodes[i];
    dreamplaceAssert(node_id < db.num_movable_nodes);
    target_sizes[permutation.at(i)] = state.node_space_x[node_id];
  }
  for (int i = 1; i < K; ++i) {
    target_x[i] = target_x[i - 1] + target_sizes[i - 1];
  }
}

template <typename T>
T compute_reorder_hpwl(const DetailedPlaceDB<T>& db, KReorderState<T>& state,
                       int row_id, int idx_bgn, int idx_end, int permute_id) {
  auto const& row2nodes = state.row2node_map.at(row_id);
  auto const& permutation = state.permutations.at(permute_id);

#ifdef DEBUG
  for (int i = idx_bgn; i < idx_end; ++i) {
    int node_id = row2nodes.at(i);
    dreamplaceAssert(node_id < db.num_movable_nodes);
  }
#endif

  for (int i = 0; i < idx_end - idx_bgn; ++i) {
    if (permutation.at(i) >= idx_end - idx_bgn) {
      return std::numeric_limits<T>::max();
    }
  }

  compute_position(db, state, row_id, idx_bgn, idx_end, permute_id);

  int tid = omp_get_thread_num();
  auto& target_x = state.target_x[tid];

  // consider FENCE region
  if (db.num_regions) {
    for (int i = idx_bgn; i < idx_end; ++i) {
      int node_id = row2nodes.at(i);
      int permuted_offset = permutation.at(i - idx_bgn);
      T node_xl = target_x.at(permuted_offset);
      T node_yl = db.y[node_id];
      if (!db.inside_fence(node_id, node_xl, node_yl)) {
        return std::numeric_limits<T>::max();
      }
    }
  }
  if (db.node_max_disp != nullptr) {
    for (int i = idx_bgn; i < idx_end; ++i) {
      int node_id = row2nodes.at(i);
      int permuted_offset = permutation.at(i - idx_bgn);
      T node_xl = target_x.at(permuted_offset);
      T node_yl = db.y[node_id];
      if (!db.within_displacement(node_id, node_xl, node_yl)) {
        return std::numeric_limits<T>::max();
      }
    }
  }

  T cost = 0;
  for (int i = idx_bgn; i < idx_end; ++i) {
    int node_id = row2nodes.at(i);
    for (int node2pin_id = db.flat_node2pin_start_map[node_id];
         node2pin_id < db.flat_node2pin_start_map[node_id + 1]; ++node2pin_id) {
      int node_pin_id = db.flat_node2pin_map[node2pin_id];
      int net_id = db.pin2net_map[node_pin_id];
      if (db.active_net(net_id) && !state.net_markers[net_id]) {
        T bxl = db.xh;
        T bxh = db.xl;
        for (int net2pin_id = db.flat_net2pin_start_map[net_id];
             net2pin_id < db.flat_net2pin_start_map[net_id + 1]; ++net2pin_id) {
          int net_pin_id = db.flat_net2pin_map[net2pin_id];
          int other_node_id = db.pin2node_map[net_pin_id];
          T other_node_xl;
          auto found = std::find(row2nodes.begin() + idx_bgn,
                                 row2nodes.begin() + idx_end, other_node_id);
          if (found != row2nodes.begin() + idx_end) {
            int distance = std::distance(row2nodes.begin() + idx_bgn, found);
            int permuted_offset = permutation.at(distance);
            // int permute_node_id = row2nodes.at(idx_bgn + permuted_offset);
            other_node_xl = target_x.at(permuted_offset);
          } else {
            other_node_xl = db.x[other_node_id];
          }
          other_node_xl += db.pin_offset_x[net_pin_id];
          bxl = std::min(bxl, other_node_xl);
          bxh = std::max(bxh, other_node_xl);
        }
        cost += db.net_weight(net_id) * (bxh - bxl);
        state.net_markers[net_id] = 1;
      }
    }
  }
  for (int i = idx_bgn; i < idx_end; ++i) {
    int node_id = row2nodes.at(i);
    for (int node2pin_id = db.flat_node2pin_start_map[node_id];
         node2pin_id < db.flat_node2pin_start_map[node_id + 1]; ++node2pin_id) {
      int node_pin_id = db.flat_node2pin_map[node2pin_id];
      int net_id = db.pin2net_map[node_pin_id];
      state.net_markers[net_id] = 0;
    }
  }
  if (db.has_star_pairs()) {
    for (int i = idx_bgn; i < idx_end; ++i) {
      int node_id = row2nodes.at(i);
      if (node_id < 0 || node_id >= db.num_movable_nodes) {
        continue;
      }
      int self_perm = permutation.at(i - idx_bgn);
      double self_xl = (double)target_x.at(self_perm);
      double self_yl = (double)db.y[node_id];
      int bgn = db.flat_node2star_pair_start[node_id];
      int end = db.flat_node2star_pair_start[node_id + 1];
      for (int idx = bgn; idx < end; ++idx) {
        int self_pin = db.star_pair_self_pin[idx];
        int other_pin = db.star_pair_other_pin[idx];
        int other_node_id = db.pin2node_map[other_pin];
        if (other_node_id == node_id) {
          continue;
        }
        double other_xl;
        auto found = std::find(row2nodes.begin() + idx_bgn,
                               row2nodes.begin() + idx_end, other_node_id);
        if (found != row2nodes.begin() + idx_end) {
          if (other_node_id < node_id) {
            continue;
          }
          int distance = std::distance(row2nodes.begin() + idx_bgn, found);
          other_xl = (double)target_x.at(permutation.at(distance));
        } else {
          other_xl = (double)db.x[other_node_id];
        }
        double sx = self_xl + (double)db.pin_offset_x[self_pin];
        double sy = self_yl + (double)db.pin_offset_y[self_pin];
        double ox = other_xl + (double)db.pin_offset_x[other_pin];
        double oy = (double)db.y[other_node_id] + (double)db.pin_offset_y[other_pin];
        double dist = std::abs(sx - ox) + std::abs(sy - oy);
        cost += (T)((double)db.star_pair_a[idx] * dist +
                    (double)db.star_pair_b[idx] * dist * dist);
      }
    }
  }
#ifdef DEBUG
  if (MAX_NUM_THREADS == 1) {
    dreamplaceAssert(
        std::count(state.net_markers.begin(), state.net_markers.end(), 1) == 0);
  }
#endif
  return cost;
}

template <typename T>
void apply_reorder(DetailedPlaceDB<T>& db, KReorderState<T>& state, int row_id,
                   int idx_bgn, int idx_end,
                   const std::vector<int>& permutation,
                   const std::vector<T>& target_x) {
  auto row2nodes = state.row2node_map.at(row_id).data() + idx_bgn;
  int K = idx_end - idx_bgn;

  int tid = omp_get_thread_num();
  auto& target_nodes = state.target_nodes[tid];
  target_nodes.resize(K);

  for (int i = 0; i < K; ++i) {
    int node_id = row2nodes[i];
    target_nodes.at(i) = node_id;
  }

  for (int i = 0; i < K; ++i) {
    int node_id = row2nodes[i];
    T xx = target_x.at(permutation.at(i));
    if (db.x[node_id] != xx) {
      state.num_moved += 1;
    }
    db.x[node_id] = xx;
  }

  for (int i = 0; i < K; ++i) {
    row2nodes[permutation.at(i)] = target_nodes.at(i);
  }
}

/// @brief global swap algorithm for detailed placement
template <typename T>
int kreorderCPULauncher(DetailedPlaceDB<T>& db, int K, int max_iters,
                        int num_threads) {
  dreamplacePrint(kDEBUG, "%d-reorder\n", K);
  T stop_threshold = 0.1 / 100;

  // profiling variables
  CPUTimer::hr_clock_rep timer_start[MAX_NUM_THREADS],
      timer_stop[MAX_NUM_THREADS];
  CPUTimer::hr_clock_rep compute_reorder_hpwl_time[MAX_NUM_THREADS] = {0};
  int compute_reorder_hpwl_runs[MAX_NUM_THREADS] = {0};
  CPUTimer::hr_clock_rep apply_reorder_time[MAX_NUM_THREADS] = {0};
  int apply_reorder_runs[MAX_NUM_THREADS] = {0};
  CPUTimer::hr_clock_rep iter_time_start, iter_time_stop;

  KReorderState<T> state;
  state.K = K;
  state.num_threads = std::min(std::max(num_threads, 1), MAX_NUM_THREADS);

  // divide layout into rows
  // distribute cells into them
  state.row2node_map.resize(db.num_sites_y);
  // map node index to its location in row2node_map
  // we can compute the rows, so only the index within a row of row2node_map is
  // stored
  // state.node2row_map.resize(db.num_nodes);

  // distribute cells to rows
  db.make_row2node_map(db.x, db.y, state.row2node_map, state.num_threads);

  state.node_space_x.resize(db.num_movable_nodes);
  for (int i = 0; i < db.num_sites_y; ++i) {
    for (unsigned int j = 0; j < state.row2node_map.at(i).size(); ++j) {
      int node_id = state.row2node_map[i][j];
      if (node_id < db.num_movable_nodes) {
        auto& space = state.node_space_x[node_id];
        T space_xl = db.x[node_id];
        T space_xh = db.xh;
        if (j + 1 < state.row2node_map[i].size()) {
          int right_node_id = state.row2node_map[i][j + 1];
          space_xh = std::min(space_xh, db.x[right_node_id]);
        }
        space = space_xh - space_xl;
        // align space to sites, as I assume space_xl aligns to sites
        // I also assume node width should be integral numbers of sites
        space = floorDiv(space, db.site_width) * db.site_width;
        dreamplaceAssertMsg(space >= db.node_size_x[node_id],
                            "space %g, node_size_x[%d] %g, original space (%g, "
                            "%g), site_width %g",
                            space, node_id, db.node_size_x[node_id], space_xl,
                            space_xh, db.site_width);
      }
#ifdef DEBUG
      if (node_id < db.num_movable_nodes) {
        if (!(space >= db.node_size_x[node_id])) {
          dreamplacePrint(
              kNONE, "space (%g, %g), node %d (%g, %g), layout (%g, %g)\n",
              space_xl, space_xh, node_id, db.x[node_id],
              db.x[node_id] + db.node_size_x[node_id], db.xl, db.xh);
          if (j + 1 < state.row2node_map[i].size()) {
            int right_node_id = state.row2node_map[i][j + 1];
            dreamplacePrint(
                kNONE, "right node %d (%g, %g)\n", right_node_id,
                db.x[right_node_id],
                db.x[right_node_id] + db.node_size_x[right_node_id]);
          }
        }
        dreamplaceAssert(space >= db.node_size_x[node_id]);
      }
#endif
    }
  }

  state.permutations = quick_perm(K);
  state.net_markers.assign(db.num_nets, 0);

  timer_start[0] = CPUTimer::getGlobaltime();
  compute_row_conflict_graph(db, state);
  compute_independent_rows(db, state);
  timer_stop[0] = CPUTimer::getGlobaltime();
  dreamplacePrint(
      kDEBUG, "compute_independent_rows takes %g ms\n",
      CPUTimer::getTimerPeriod() * (timer_stop[0] - timer_start[0]));

  // fix random seed
  std::srand(1000);

  std::vector<T> best_target_x[MAX_NUM_THREADS];

  // count number of movement
  state.num_moved = 0;
  T hpwls[max_iters + 1];
  hpwls[0] = db.compute_total_objective();
  dreamplacePrint(kINFO, "initial hpwl = %.3f\n", hpwls[0]);

  for (int iter = 0; iter < max_iters; ++iter) {
    iter_time_start = CPUTimer::getGlobaltime();

    for (unsigned int group_id = 0; group_id < state.independent_rows.size();
         ++group_id) {
      auto const& independent_rows = state.independent_rows[group_id];
      unsigned int num_independent_rows = independent_rows.size();
#pragma omp parallel num_threads(state.num_threads)
      {
        struct WindowNet {
          int net_id;
          T weight;
          T ext_xl;
          T ext_xh;
          int pin_begin;
          int pin_end;
        };
        struct InternalPin {
          int local_slot;
          T pin_offset_x;
        };
        struct WindowStarPair {
          int self_slot;
          int other_slot;
          double self_ox;
          double other_x_or_ox;
          double abs_dy;
          double a;
          double b;
        };
        std::vector<WindowNet> win_nets;
        std::vector<InternalPin> win_int_pins;
        std::vector<WindowStarPair> win_star_pairs;
        win_nets.reserve(32);
        win_int_pins.reserve(64);
        win_star_pairs.reserve(32);
        int tid = omp_get_thread_num();
        auto& target_x = state.target_x[tid];
        auto& best_target_x_tid = best_target_x[tid];

#pragma omp for schedule(dynamic, 1)
        for (unsigned int group_row_id = 0; group_row_id < num_independent_rows;
             ++group_row_id) {
          int row_id = independent_rows.at(group_row_id);
          auto const& row2nodes = state.row2node_map.at(row_id);
          for (int sub_id = 0; sub_id < (int)row2nodes.size(); sub_id += K / 2) {
            int idx_bgn = sub_id;
            int idx_end = std::min(sub_id + K, (int)row2nodes.size());
            // stop at fixed cells and multi-row height cells
            for (int i = idx_bgn; i < idx_end; ++i) {
              int node_id = row2nodes.at(i);
              if (node_id >= db.num_movable_nodes ||
                  db.node_size_y[node_id] > db.row_height) {
                idx_end = i;
                break;
              }
            }
            const int win_k = idx_end - idx_bgn;
            if (win_k < 2) {
              continue;
            }

            // Precompute external pin bounding boxes and internal pins ONCE per window
            // instead of rescanning all net pins across all K! permutations.
            win_nets.clear();
            win_int_pins.clear();
            win_star_pairs.clear();
            const int* win_nodes = row2nodes.data() + idx_bgn;
            for (int li = 0; li < win_k; ++li) {
              const int node_id = win_nodes[li];
              for (int n2p = db.flat_node2pin_start_map[node_id];
                   n2p < db.flat_node2pin_start_map[node_id + 1]; ++n2p) {
                const int net_id = db.pin2net_map[db.flat_node2pin_map[n2p]];
                if (!db.active_net(net_id)) continue;
                bool seen = false;
                for (const auto& wn : win_nets) {
                  if (wn.net_id == net_id) {
                    seen = true;
                    break;
                  }
                }
                if (seen) continue;
                T ext_xl = db.xh;
                T ext_xh = db.xl;
                const int p_beg = static_cast<int>(win_int_pins.size());
                for (int net2pin_id = db.flat_net2pin_start_map[net_id];
                     net2pin_id < db.flat_net2pin_start_map[net_id + 1]; ++net2pin_id) {
                  const int net_pin_id = db.flat_net2pin_map[net2pin_id];
                  const int other_node_id = db.pin2node_map[net_pin_id];
                  int local_slot = -1;
                  for (int s = 0; s < win_k; ++s) {
                    if (win_nodes[s] == other_node_id) {
                      local_slot = s;
                      break;
                    }
                  }
                  const T pox = db.pin_offset_x[net_pin_id];
                  if (local_slot >= 0) {
                    win_int_pins.push_back({local_slot, pox});
                  } else {
                    const T px = db.x[other_node_id] + pox;
                    if (px < ext_xl) ext_xl = px;
                    if (px > ext_xh) ext_xh = px;
                  }
                }
                win_nets.push_back({net_id, db.net_weight(net_id), ext_xl, ext_xh, p_beg,
                                    static_cast<int>(win_int_pins.size())});
              }
              if (db.has_star_pairs() && node_id >= 0 && node_id < db.num_movable_nodes) {
                const double self_yl = (double)db.y[node_id];
                const int sp_bgn = db.flat_node2star_pair_start[node_id];
                const int sp_end = db.flat_node2star_pair_start[node_id + 1];
                for (int idx = sp_bgn; idx < sp_end; ++idx) {
                  const int self_pin = db.star_pair_self_pin[idx];
                  const int other_pin = db.star_pair_other_pin[idx];
                  const int other_node_id = db.pin2node_map[other_pin];
                  if (other_node_id == node_id) continue;
                  int other_slot = -1;
                  for (int s = 0; s < win_k; ++s) {
                    if (win_nodes[s] == other_node_id) {
                      other_slot = s;
                      break;
                    }
                  }
                  if (other_slot >= 0 && other_node_id < node_id) continue;
                  const double sy = self_yl + (double)db.pin_offset_y[self_pin];
                  const double oy = (double)db.y[other_node_id] + (double)db.pin_offset_y[other_pin];
                  const double other_x_or_ox = (other_slot >= 0)
                      ? (double)db.pin_offset_x[other_pin]
                      : ((double)db.x[other_node_id] + (double)db.pin_offset_x[other_pin]);
                  win_star_pairs.push_back({li, other_slot, (double)db.pin_offset_x[self_pin],
                                            other_x_or_ox, std::abs(sy - oy),
                                            (double)db.star_pair_a[idx], (double)db.star_pair_b[idx]});
                }
              }
            }

            T best_cost = std::numeric_limits<T>::max();
            int best_pi = std::numeric_limits<int>::max();
            timer_start[tid] = CPUTimer::getGlobaltime();
            for (unsigned int pi = 0; pi < state.permutations.size(); ++pi) {
              const auto& permutation = state.permutations[pi];
              bool perm_valid = true;
              for (int i = 0; i < win_k; ++i) {
                if (permutation[i] >= win_k) {
                  perm_valid = false;
                  break;
                }
              }
              T cost = std::numeric_limits<T>::max();
              if (perm_valid) {
                compute_position(db, state, row_id, idx_bgn, idx_end, pi);
                bool feasible = true;
                if (db.num_regions) {
                  for (int i = 0; i < win_k; ++i) {
                    const int node_id = win_nodes[i];
                    const T node_xl = target_x[permutation[i]];
                    const T node_yl = db.y[node_id];
                    if (!db.inside_fence(node_id, node_xl, node_yl)) {
                      feasible = false;
                      break;
                    }
                  }
                }
                if (feasible && db.node_max_disp != nullptr) {
                  for (int i = 0; i < win_k; ++i) {
                    const int node_id = win_nodes[i];
                    const T node_xl = target_x[permutation[i]];
                    const T node_yl = db.y[node_id];
                    if (!db.within_displacement(node_id, node_xl, node_yl)) {
                      feasible = false;
                      break;
                    }
                  }
                }
                if (feasible) {
                  cost = 0;
                  for (const auto& wn : win_nets) {
                    T bxl = wn.ext_xl;
                    T bxh = wn.ext_xh;
                    for (int p = wn.pin_begin; p < wn.pin_end; ++p) {
                      const auto& ip = win_int_pins[p];
                      const T px = target_x[permutation[ip.local_slot]] + ip.pin_offset_x;
                      if (px < bxl) bxl = px;
                      if (px > bxh) bxh = px;
                    }
                    cost += wn.weight * (bxh - bxl);
                  }
                  for (const auto& sp : win_star_pairs) {
                    const double sx = (double)target_x[permutation[sp.self_slot]] + sp.self_ox;
                    const double ox = (sp.other_slot >= 0)
                        ? ((double)target_x[permutation[sp.other_slot]] + sp.other_x_or_ox)
                        : sp.other_x_or_ox;
                    const double dist = std::abs(sx - ox) + sp.abs_dy;
                    cost += (T)(sp.a * dist + sp.b * dist * dist);
                  }
                }
              }
              if (cost < best_cost) {
                best_cost = cost;
                best_pi = pi;
                best_target_x_tid = target_x;
              }
            }
            timer_stop[tid] = CPUTimer::getGlobaltime();
            compute_reorder_hpwl_time[tid] += timer_stop[tid] - timer_start[tid];
            compute_reorder_hpwl_runs[tid] += state.permutations.size();

            if (best_pi < (int)state.permutations.size()) {
              timer_start[tid] = CPUTimer::getGlobaltime();
              apply_reorder(db, state, row_id, idx_bgn, idx_end,
                            state.permutations.at(best_pi), best_target_x_tid);
              timer_stop[tid] = CPUTimer::getGlobaltime();
              apply_reorder_time[tid] += timer_stop[tid] - timer_start[tid];
              apply_reorder_runs[tid] += 1;
            }
          }
        }
      }
    }

    iter_time_stop = CPUTimer::getGlobaltime();
    dreamplacePrint(
        kINFO, "Iter %d time (ms) \t %g\n", iter,
        CPUTimer::getTimerPeriod() * (iter_time_stop - iter_time_start));

    hpwls[iter + 1] = db.compute_total_objective();
    dreamplacePrint(kINFO, "iteration %d: hpwl %.3f => %.3f (imp. %g%%)\n",
                    iter, hpwls[0], hpwls[iter + 1],
                    (1.0 - hpwls[iter + 1] / (double)hpwls[0]) * 100);

    if ((iter & 1) &&
        hpwls[iter] - hpwls[iter - 1] > -stop_threshold * hpwls[0]) {
      break;
    }
  }

  dreamplacePrint(kINFO, "kernel \t time (ms) \t runs\n");

  {
    auto time =
        std::accumulate(compute_reorder_hpwl_time,
                        compute_reorder_hpwl_time + MAX_NUM_THREADS, (T)0);
    auto runs = std::accumulate(compute_reorder_hpwl_runs,
                                compute_reorder_hpwl_runs + MAX_NUM_THREADS, 0);
    dreamplacePrint(kINFO, "compute_reorder_hpwl \t %g \t %d \t %g\n",
                    CPUTimer::getTimerPeriod() * time, runs,
                    CPUTimer::getTimerPeriod() * time / runs);
  }
  {
    auto time = std::accumulate(apply_reorder_time,
                                apply_reorder_time + MAX_NUM_THREADS, (T)0);
    auto runs = std::accumulate(apply_reorder_runs,
                                apply_reorder_runs + MAX_NUM_THREADS, 0);
    dreamplacePrint(kINFO, "apply_reorder \t %g \t %d \t %g\n",
                    CPUTimer::getTimerPeriod() * time, runs,
                    CPUTimer::getTimerPeriod() * time / runs);
  }


  return 0;
}

at::Tensor k_reorder_forward(
    at::Tensor init_pos, at::Tensor node_size_x, at::Tensor node_size_y,
    at::Tensor flat_region_boxes, at::Tensor flat_region_boxes_start,
    at::Tensor node2fence_region_map, at::Tensor flat_net2pin_map,
    at::Tensor flat_net2pin_start_map, at::Tensor pin2net_map,
    at::Tensor flat_node2pin_map, at::Tensor flat_node2pin_start_map,
    at::Tensor pin2node_map, at::Tensor pin_offset_x, at::Tensor pin_offset_y,
    at::Tensor net_mask, double xl, double yl, double xh, double yh,
    double site_width, double row_height, int num_bins_x, int num_bins_y,
    int num_movable_nodes, int num_terminal_NIs, int num_filler_nodes, int K,
    int max_iters, at::Tensor net_weights, at::Tensor node_max_disp,
    at::Tensor flat_node2star_pair_start, at::Tensor star_pair_self_pin,
    at::Tensor star_pair_other_pin, at::Tensor star_pair_a,
    at::Tensor star_pair_b) {
  CHECK_FLAT_CPU(init_pos);
  CHECK_EVEN(init_pos);
  CHECK_CONTIGUOUS(init_pos);

  auto pos = init_pos.clone();

  CPUTimer::hr_clock_rep total_time_start, total_time_stop;
  total_time_start = CPUTimer::getGlobaltime();

  // Call the cuda kernel launcher
  DREAMPLACE_DISPATCH_FLOATING_TYPES(pos, "kreorderCPULauncher", [&] {
    auto db = make_placedb<scalar_t>(
        init_pos, pos, node_size_x, node_size_y, flat_region_boxes,
        flat_region_boxes_start, node2fence_region_map, flat_net2pin_map,
        flat_net2pin_start_map, pin2net_map, flat_node2pin_map,
        flat_node2pin_start_map, pin2node_map, pin_offset_x, pin_offset_y,
        net_mask, net_weights, xl, yl, xh, yh, site_width, row_height,
        num_bins_x, num_bins_y, num_movable_nodes, num_terminal_NIs,
        num_filler_nodes, node_max_disp, flat_node2star_pair_start,
        star_pair_self_pin, star_pair_other_pin, star_pair_a, star_pair_b);
    kreorderCPULauncher(db, K, max_iters, at::get_num_threads());
  });
  total_time_stop = CPUTimer::getGlobaltime();
  dreamplacePrint(
      kINFO, "K-reorder time: %g ms\n",
      CPUTimer::getTimerPeriod() * (total_time_stop - total_time_start));

  return pos;
}

DREAMPLACE_END_NAMESPACE

