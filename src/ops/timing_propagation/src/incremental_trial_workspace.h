// SPDX-License-Identifier: BSD-3-Clause
// Thread-local bitset-guarded L1-resident read-only workspace
// for parallel speculative break-at-first-accept trial evaluation.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include "incremental_sizing_engine.h"

namespace dreamplace {
namespace detail {

// O(1) 1-bit-per-entity bitset with O(|touched|) reset (62.5 KB per 500k IDs -> L2-resident!).
struct BitSetFlag
{
  std::vector<uint64_t> bits;
  std::vector<int> touched;

  void ensureSize(int n)
  {
    const std::size_t words = static_cast<std::size_t>((std::max(n, 0) + 63) >> 6);
    if (bits.size() < words) {
      bits.resize(words + 64, 0ULL);
    }
  }

  void reset() noexcept
  {
    for (int k : touched) {
      bits[static_cast<std::size_t>(k) >> 6] &= ~(1ULL << (k & 63));
    }
    touched.clear();
  }

  inline bool contains(int k) const noexcept
  {
    return ((bits[static_cast<std::size_t>(k) >> 6] >> (k & 63)) & 1ULL) != 0ULL;
  }

  inline bool insert(int k)
  {
    uint64_t& w = bits[static_cast<std::size_t>(k) >> 6];
    const uint64_t m = 1ULL << (k & 63);
    if (w & m) return false;
    w |= m;
    touched.push_back(k);
    return true;
  }

  inline void clearBit(int k) noexcept
  {
    bits[static_cast<std::size_t>(k) >> 6] &= ~(1ULL << (k & 63));
  }
};

// Bitset-guarded L1-resident open-addressed flat hash map:
// - 90%+ unmodified lookups short-circuit on the 1-bit L2-resident bitset (zero DRAM misses!).
// - Modified lookups hit a compact L1-resident flat table (zero O(N) index arrays!).
// - Reset clears only touched entries in O(|touched|).
template <typename V, std::size_t kInitCap = 2048>
struct BitGuardedFlatMap
{
  std::vector<uint64_t> bits;
  std::vector<int> keys;
  std::vector<V> vals;
  std::vector<int> touched_keys;
  std::vector<uint32_t> touched_slots;
  uint32_t mask = static_cast<uint32_t>(kInitCap - 1);

  BitGuardedFlatMap()
      : keys(kInitCap, -1), vals(kInitCap)
  {
    touched_keys.reserve(256);
    touched_slots.reserve(256);
  }

  void ensureSize(int n)
  {
    const std::size_t words = static_cast<std::size_t>((std::max(n, 0) + 63) >> 6);
    if (bits.size() < words) {
      bits.resize(words + 64, 0ULL);
    }
  }

  void reset() noexcept
  {
    for (int k : touched_keys) {
      bits[static_cast<std::size_t>(k) >> 6] &= ~(1ULL << (k & 63));
    }
    for (uint32_t sl : touched_slots) {
      keys[sl] = -1;
    }
    touched_keys.clear();
    touched_slots.clear();
  }

  inline const V* find(int k) const noexcept
  {
    if (((bits[static_cast<std::size_t>(k) >> 6] >> (k & 63)) & 1ULL) == 0ULL) {
      return nullptr;
    }
    uint32_t h = (static_cast<uint32_t>(k) * 2654435761u) & mask;
    while (keys[h] != k) {
      h = (h + 1u) & mask;
    }
    return &vals[h];
  }

  inline void set(int k, const V& v)
  {
    uint64_t& w = bits[static_cast<std::size_t>(k) >> 6];
    const uint64_t m = 1ULL << (k & 63);
    if (w & m) {
      uint32_t h = (static_cast<uint32_t>(k) * 2654435761u) & mask;
      while (keys[h] != k) {
        h = (h + 1u) & mask;
      }
      vals[h] = v;
      return;
    }
    if ((touched_keys.size() + 1) * 2 >= keys.size()) {
      grow();
    }
    w |= m;
    uint32_t h = (static_cast<uint32_t>(k) * 2654435761u) & mask;
    while (keys[h] >= 0) {
      h = (h + 1u) & mask;
    }
    keys[h] = k;
    vals[h] = v;
    touched_keys.push_back(k);
    touched_slots.push_back(h);
  }

  template <typename Fn>
  void forEach(Fn&& fn) const
  {
    const std::size_t n = touched_keys.size();
    for (std::size_t i = 0; i < n; ++i) {
      fn(touched_keys[i], vals[touched_slots[i]]);
    }
  }

private:
  void grow()
  {
    const std::size_t new_cap = keys.size() * 2;
    const uint32_t new_mask = static_cast<uint32_t>(new_cap - 1);
    std::vector<int> new_keys(new_cap, -1);
    std::vector<V> new_vals(new_cap);
    const std::size_t n = touched_keys.size();
    for (std::size_t i = 0; i < n; ++i) {
      const int k = touched_keys[i];
      const uint32_t old_sl = touched_slots[i];
      uint32_t h = (static_cast<uint32_t>(k) * 2654435761u) & new_mask;
      while (new_keys[h] >= 0) {
        h = (h + 1u) & new_mask;
      }
      new_keys[h] = k;
      new_vals[h] = vals[old_sl];
      touched_slots[i] = h;
    }
    keys.swap(new_keys);
    vals.swap(new_vals);
    mask = new_mask;
  }
};

// Bitset-guarded int->int map for per-net RC vertex -> local index (1 bit/vertex + 8 KB L1 table).
struct BitGuardedIntMap
{
  BitGuardedFlatMap<int, 1024> map;

  void ensureSize(int n) { map.ensureSize(n); }
  void reset() noexcept { map.reset(); }

  inline int findOrNeg1(int k) const noexcept
  {
    const int* p = map.find(k);
    return p ? *p : -1;
  }

  inline void set(int k, int v) { map.set(k, v); }
};

template <typename V>
struct SmallOverlay
{
  std::vector<std::pair<int, V>> entries;

  void clear() noexcept { entries.clear(); }

  const V* find(int k) const noexcept
  {
    for (const auto& kv : entries) {
      if (kv.first == k) return &kv.second;
    }
    return nullptr;
  }

  void set(int k, const V& v)
  {
    for (auto& kv : entries) {
      if (kv.first == k) {
        kv.second = v;
        return;
      }
    }
    entries.emplace_back(k, v);
  }
};

struct ReadOnlyTrialResult
{
  bool valid = false;
  bool accepted = false;
  bool accepted_via_rat_tiebreak = false;
  bool rat_pruned_any = false;
  bool noop = false;
  bool rejected_area = false;
  bool any_neg_changed = false;
  int tid = -1;
  double delta_tns = 0.0;
  double delta_wns = 0.0;
  double delta_loss = 0.0;
  double proposed_loss = 0.0;
  double proposed_area = 0.0;
  double proposed_slew_ps = 0.0;
  double proposed_cap_pf = 0.0;
  double proposed_leakage = 0.0;
  double old_node_area = 0.0;
  double new_node_area = 0.0;
};

struct VirtualBufferState
{
  bool active = false;
  bool evaluated = false;
  int drv_pin = -1;
  int max_drv_level = -1;
  std::vector<int> upstream_states;
  std::array<double, 4> in_adj{0.0, 0.0, 1.0, 1.0};
  std::array<double, 6> pin_in_rc{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  std::array<double, 6> pin_out_rc{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  std::array<double, 5> pin_in_vals{0.0, 0.0, 0.0, 0.0, 0.0};
  std::array<double, 5> pin_out_vals{0.0, 0.0, 0.0, 0.0, 0.0};
  std::vector<int> buf_luts;
  std::vector<int> arc_legals;
  std::vector<int> moved_sink_pins;
  std::vector<int> moved_sink_states;
  BitSetFlag moved_sink_pin_set;

  struct OutState
  {
    double ra = -2e8;
    double fa = -2e8;
    std::array<uint8_t, 2> valid{0, 0};
    bool present = false;
  };
  SmallOverlay<OutState> drv_to_out;
  double out_group_rs = 0.0;
  double out_group_fs = 0.0;
  double in_pin_rs = 0.0;
  double in_pin_fs = 0.0;
  double out_pin_rs = 0.0;
  double out_pin_fs = 0.0;

  void reset(int num_pins) noexcept
  {
    active = false;
    evaluated = false;
    drv_pin = -1;
    max_drv_level = -1;
    upstream_states.clear();
    in_adj = {0.0, 0.0, 1.0, 1.0};
    buf_luts.clear();
    arc_legals.clear();
    moved_sink_pins.clear();
    moved_sink_states.clear();
    moved_sink_pin_set.ensureSize(num_pins);
    moved_sink_pin_set.reset();
    drv_to_out.clear();
    out_group_rs = 0.0;
    out_group_fs = 0.0;
    in_pin_rs = 0.0;
    in_pin_fs = 0.0;
    out_pin_rs = 0.0;
    out_pin_fs = 0.0;
  }
};

struct TrialWorkspace
{
  std::size_t last_k = std::numeric_limits<std::size_t>::max();

  SmallOverlay<std::array<double, 5>> pin_vals_ov;
  SmallOverlay<std::array<int64_t, 8>> cell_arc_ov;
  SmallOverlay<std::array<int64_t, 8>> setup_arc_ov;
  SmallOverlay<std::array<int64_t, 8>> check_arc_ov;

  // Bitset-guarded L1-resident overlays (~1.1 MB/thread total at 500k pins/states!).
  BitGuardedFlatMap<std::array<double, 2>, 2048> state_arr_ov;
  BitGuardedFlatMap<std::array<double, 2>, 2048> state_slew_ov;
  BitGuardedFlatMap<CachedEdgeDelay, 2048> edge_delay_ov;
  BitGuardedFlatMap<std::array<double, 6>, 1024> pin_rc_ov;
  BitGuardedFlatMap<std::array<double, 2>, 2048> pin_slew_ov;
  BitGuardedFlatMap<std::array<double, 2>, 2048> group_slew_ov;

  BitSetFlag state_dirty_set;
  BitSetFlag state_dcalc_set;
  BitSetFlag group_dirty_set;
  BitSetFlag pin_drv_set;
  BitSetFlag ep_touched_set;
  BitSetFlag ep_moved_up_set;

  int max_dcalc_level = -1;
  bool rat_pruned_any = false;
  int trial_node = -1;

  std::vector<std::vector<int>> level_buckets;
  std::vector<uint64_t> bucket_nonempty_words;

  std::vector<int> dirty_nets;
  std::vector<int> changed_rc_pins;
  std::vector<int> changed_slew_pins;
  std::vector<int> seed_states;
  std::vector<int> touched_endpoints;
  std::vector<int> drv_pins;
  std::vector<std::pair<int, double>> ep_new_slacks;
  std::vector<std::tuple<int, double, double>> drv_new_viols;
  std::vector<int> level_states_scratch;
  std::vector<int> level_groups_scratch;
  std::vector<double> smooth_ra_scratch;
  std::vector<double> smooth_fa_scratch;
  std::vector<double> smooth_ep_scratch;
  std::vector<std::pair<double, int>> heap_peek_scratch;

  // Per-net local RC scratch (L1-resident bitset-guarded vertex->local mapping).
  BitGuardedIntMap rc_v_to_local;
  std::vector<double> rc_cap_r, rc_cap_f, rc_load_r, rc_load_f;
  std::vector<double> rc_delay_r, rc_delay_f, rc_ldelay_r, rc_ldelay_f;
  std::vector<double> rc_beta_r, rc_beta_f;

  // Zero-allocation flat linked-list tree representation for virtual buffer RC splits.
  std::vector<int> vbuf_local_topo;
  std::vector<int> vbuf_local_parent;
  std::vector<int> vbuf_first_child;
  std::vector<int> vbuf_next_sibling;
  std::vector<double> vbuf_local_wcap;
  std::vector<double> vbuf_local_inres;
  BitSetFlag vbuf_subtree_set;

  // Per-thread propagation counters accumulated into engine stats after wave completion.
  struct TrialPropStats
  {
    uint64_t rc_recomputes = 0;
    uint64_t rc_early_stopped_pins = 0;
    uint64_t state_recomputes = 0;
    uint64_t dcalc_state_recomputes = 0;
    uint64_t arr_only_state_recomputes = 0;
    uint64_t state_early_stopped = 0;
    uint64_t rat_pruned_states = 0;
    uint64_t slew_group_recomputes = 0;
    uint64_t slew_group_early_stopped = 0;

    void reset() noexcept
    {
      rc_recomputes = 0;
      rc_early_stopped_pins = 0;
      state_recomputes = 0;
      dcalc_state_recomputes = 0;
      arr_only_state_recomputes = 0;
      state_early_stopped = 0;
      rat_pruned_states = 0;
      slew_group_recomputes = 0;
      slew_group_early_stopped = 0;
    }
  };
  TrialPropStats prop_stats;

  VirtualBufferState vbuf;

  // Compact inline accessors.
  inline const std::array<double, 2>* findStateArr(int s) const noexcept
  {
    return state_arr_ov.find(s);
  }
  inline void setStateArr(int s, const std::array<double, 2>& v)
  {
    state_arr_ov.set(s, v);
  }
  inline const std::array<double, 2>* findStateSlew(int s) const noexcept
  {
    return state_slew_ov.find(s);
  }
  inline void setStateSlew(int s, const std::array<double, 2>& v)
  {
    state_slew_ov.set(s, v);
  }
  inline bool markStateDirty(int s)
  {
    return state_dirty_set.insert(s);
  }
  inline void clearStateDirty(int s) noexcept
  {
    state_dirty_set.clearBit(s);
  }
  inline bool markStateDcalc(int s)
  {
    return state_dcalc_set.insert(s);
  }
  inline bool isStateDcalc(int s) const noexcept
  {
    return state_dcalc_set.contains(s);
  }
  inline void clearStateDcalc(int s) noexcept
  {
    state_dcalc_set.clearBit(s);
  }
  inline const CachedEdgeDelay* findEdgeDelay(int eid) const noexcept
  {
    return edge_delay_ov.find(eid);
  }
  inline void setEdgeDelay(int eid, const CachedEdgeDelay& cd)
  {
    edge_delay_ov.set(eid, cd);
  }

  inline const std::array<double, 6>* findPinRc(int p) const noexcept
  {
    return pin_rc_ov.find(p);
  }
  inline void setPinRc(int p, const std::array<double, 6>& v)
  {
    pin_rc_ov.set(p, v);
  }
  inline const std::array<double, 2>* findPinSlew(int p) const noexcept
  {
    return pin_slew_ov.find(p);
  }
  inline void setPinSlew(int p, const std::array<double, 2>& v)
  {
    pin_slew_ov.set(p, v);
  }
  inline bool markDrvPin(int p)
  {
    return pin_drv_set.insert(p);
  }

  inline const std::array<double, 2>* findGroupSlew(int g) const noexcept
  {
    return group_slew_ov.find(g);
  }
  inline void setGroupSlew(int g, const std::array<double, 2>& v)
  {
    group_slew_ov.set(g, v);
  }
  inline bool markGroupDirty(int g)
  {
    return group_dirty_set.insert(g);
  }
  inline void clearGroupDirty(int g) noexcept
  {
    group_dirty_set.clearBit(g);
  }

  inline bool markEndpointTouched(int ep)
  {
    return ep_touched_set.insert(ep);
  }
  inline void markEndpointMovedUp(int ep)
  {
    ep_moved_up_set.insert(ep);
  }
  inline bool isEndpointMovedUp(int ep) const noexcept
  {
    return ep_moved_up_set.contains(ep);
  }

  void ensureCapacities(int num_pins, int num_states,
                        int num_groups, int num_endpoints, int num_vertices,
                        int num_buckets, int num_edges)
  {
    state_arr_ov.ensureSize(num_states);
    state_slew_ov.ensureSize(num_states);
    edge_delay_ov.ensureSize(std::max(num_edges, num_states * 2));
    state_dirty_set.ensureSize(num_states);
    state_dcalc_set.ensureSize(num_states);
    pin_rc_ov.ensureSize(num_pins);
    pin_slew_ov.ensureSize(num_pins);
    pin_drv_set.ensureSize(num_pins);
    group_slew_ov.ensureSize(num_groups);
    group_dirty_set.ensureSize(num_groups);
    ep_touched_set.ensureSize(num_endpoints);
    ep_moved_up_set.ensureSize(num_endpoints);

    rc_v_to_local.ensureSize(num_vertices + 1024);
    vbuf_subtree_set.ensureSize(num_vertices + 1024);
    vbuf.moved_sink_pin_set.ensureSize(num_pins + 1024);

    if (static_cast<int>(level_buckets.size()) < num_buckets) {
      level_buckets.resize(static_cast<std::size_t>(num_buckets));
      bucket_nonempty_words.resize(
          static_cast<std::size_t>((num_buckets + 63) / 64), 0ULL);
    }
  }

  void resetForTrial(int num_pins, int num_states,
                     int num_groups, int num_endpoints, int num_vertices,
                     int num_buckets, int num_edges)
  {
    ensureCapacities(num_pins, num_states, num_groups,
                     num_endpoints, num_vertices, num_buckets, num_edges);
    last_k = std::numeric_limits<std::size_t>::max();
    max_dcalc_level = -1;
    rat_pruned_any = false;
    trial_node = -1;
    pin_vals_ov.clear();
    cell_arc_ov.clear();
    setup_arc_ov.clear();
    check_arc_ov.clear();
    state_arr_ov.reset();
    state_slew_ov.reset();
    edge_delay_ov.reset();
    state_dirty_set.reset();
    state_dcalc_set.reset();
    pin_rc_ov.reset();
    pin_slew_ov.reset();
    pin_drv_set.reset();
    group_slew_ov.reset();
    group_dirty_set.reset();
    ep_touched_set.reset();
    ep_moved_up_set.reset();
    dirty_nets.clear();
    changed_rc_pins.clear();
    changed_slew_pins.clear();
    seed_states.clear();
    touched_endpoints.clear();
    drv_pins.clear();
    ep_new_slacks.clear();
    drv_new_viols.clear();
    level_states_scratch.clear();
    level_groups_scratch.clear();
    smooth_ra_scratch.clear();
    smooth_fa_scratch.clear();
    smooth_ep_scratch.clear();
    heap_peek_scratch.clear();
    for (std::size_t w = 0; w < bucket_nonempty_words.size(); ++w) {
      uint64_t word = bucket_nonempty_words[w];
      if (word == 0) continue;
      bucket_nonempty_words[w] = 0;
      while (word != 0) {
        const int bit = __builtin_ctzll(word);
        word &= (word - 1);
        const std::size_t b = (w << 6) | static_cast<std::size_t>(bit);
        if (b < level_buckets.size()) level_buckets[b].clear();
      }
    }
    vbuf.reset(num_pins);
  }
};

}  // namespace detail
}  // namespace dreamplace
