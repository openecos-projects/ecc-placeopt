#pragma once

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/rc_timing/rc_timing.h>
#include <ecc_placeopt/ops/star_tdp/star_pin_pair.h>

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace ecc_placeopt::ops {

class TimingPropagation;

struct LcbClockState {
  torch::Tensor late_rise_arrival_ps;  // [num_clock_pins]
  torch::Tensor late_fall_arrival_ps;  // [num_clock_pins]
  torch::Tensor late_rise_slew_ps;     // [num_clock_pins]
  torch::Tensor late_fall_slew_ps;     // [num_clock_pins]
  int64_t leaf_pair_count = 0;
  int64_t root_sink_count = 0;
};

/// LCB -> FF leaf clock classifier, compact Star/Steiner domain, Liberty cell
/// delay/slew evaluator, and launch-capture adjoint projector.
///
/// Strict auto-guard: only clock nets driven by a single OUTPUT pin on a
/// MOVABLE cell (node_id < num_movable_nodes) with degree <= ignore_net_degree
/// are classified as leaf clock nets. Ideal root clocks and Post-CTS fixed
/// clock trees yield `has_leaf_clocks() == false` and become a zero-cost no-op.
class LcbFfClock {
 public:
  /// Return only the ROOT clock net IDs (excluding movable-LCB leaf clock nets)
  /// so FLUTE builds Steiner trees for leaf clock nets in the same pass as data nets.
  static std::vector<int32_t> root_clock_net_ids(const MacroPlaceDB& placedb,
                                                 int64_t ignore_net_degree);

  /// Build compact LCB->FF clock domain. Returns a valid object with
  /// `has_leaf_clocks() == false` if no movable-LCB leaf nets exist.
  static LcbFfClock build(const MacroPlaceDB& placedb,
                          const PlaceDataCollection& data,
                          int64_t ignore_net_degree,
                          double r_unit,
                          double c_unit,
                          double units_per_um);

  static LcbFfClock build(const MacroPlaceDB& placedb,
                          int64_t ignore_net_degree,
                          double r_unit,
                          double c_unit,
                          double units_per_um,
                          const torch::Tensor& base_clk_r_aat = {},
                          const torch::Tensor& base_clk_f_aat = {});

  bool has_leaf_clocks() const { return pairs_ && pairs_->pair_count() > 0; }
  int64_t leaf_pair_count() const { return pairs_ ? pairs_->pair_count() : 0; }
  int64_t num_clock_pins() const { return num_clock_pins_; }
  int64_t num_compact_pins() const { return static_cast<int64_t>(compact_to_native_cpu_.size()); }
  int64_t native_pin_count() const { return native_pin_count_; }

  void to(const torch::Device& device);

  const StarPinPair& pairs() const { return *pairs_; }
  const std::vector<int64_t>& compact_to_native_cpu() const { return compact_to_native_cpu_; }
  const torch::Tensor& compact_to_native() const { return compact_to_native_; }
  const torch::Tensor& compact_pin_to_node() const { return compact_pin_to_node_; }
  const torch::Tensor& clock_pins_native() const { return clock_pins_native_; }
  const torch::Tensor& leaf_row_mask() const { return leaf_row_mask_; }
  const torch::Tensor& base_clk_r_aat() const { return base_clk_r_aat_; }
  const torch::Tensor& base_clk_f_aat() const { return base_clk_f_aat_; }
  const std::vector<int32_t>& root_net_ids() const { return root_net_ids_; }
  const std::vector<int32_t>& leaf_net_ids() const { return leaf_net_ids_; }

  /// Gather compact [2 * num_compact_pins] pin coordinates from native pin_pos.
  torch::Tensor gather_compact_pin_pos(const torch::Tensor& native_pin_pos) const;

  /// Gather compact base caps {generic, rise, fall} from native base caps.
  RCModes gather_compact_caps(const RCModes& native_caps) const;

  /// Evaluate leaf FF.CK arrival & slew from compact Star RC (optionally
  /// teacher-calibrated from the shared Steiner RCValues) + LCB Liberty LUTs.
  LcbClockState evaluate(const torch::Tensor& native_pin_pos,
                         const RCModes& native_caps,
                         const RCValues* native_teacher,
                         const TimingPropagation& timing,
                         bool smooth_extremum,
                         double extremum_tau_ps,
                         bool rc_calibration) const;

  /// Project setup-loss clock-arrival adjoints dL/d(clk_r_aat), dL/d(clk_f_aat)
  /// onto compact leaf pairs: max(0, grad_r + grad_f).
  torch::Tensor launch_capture_pair_adjoint(const torch::Tensor& grad_r_aat,
                                            const torch::Tensor& grad_f_aat) const;

 private:
  std::optional<StarPinPair> pairs_;
  int64_t num_clock_pins_ = 0;
  int64_t native_pin_count_ = 0;
  int64_t root_sink_count_ = 0;
  std::vector<int32_t> root_net_ids_, leaf_net_ids_;
  std::vector<int64_t> compact_to_native_cpu_;

  torch::Tensor clock_pins_native_;      // [C] int64
  torch::Tensor leaf_row_mask_;          // [C] bool
  torch::Tensor base_clk_r_aat_;         // [C] float
  torch::Tensor base_clk_f_aat_;         // [C] float
  torch::Tensor compact_to_native_;      // [Pc] int64
  torch::Tensor compact_pin_to_node_;    // [Pc] int64
  torch::Tensor leaf_driver_compact_;    // [P_clk] int64
  torch::Tensor leaf_sink_compact_;      // [P_clk] int64
  torch::Tensor leaf_sink_rows_;         // [P_clk] int64 (index into [0, C))
  torch::Tensor pair_rows_;              // [P_clk] int64 (aligned with pairs_->sinks)
  torch::Tensor leaf_libcell_ids_;       // [P_clk] int64
  torch::Tensor leaf_libarc_ids_;        // [P_clk] int64
};

}  // namespace ecc_placeopt::ops
