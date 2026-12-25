#pragma once

#include <ecc_placeopt/config/star_tdp_config.h>
#include <ecc_placeopt/ops/rc_timing/rc_timing.h>

#include <utility>
#include <vector>

namespace ecc_placeopt::ops {

/// Drop non-authoritative multi-driver / bidirectional INOUT timing arcs whose
/// source does not match net2driver_pin_map, plus self-loops and duplicate
/// (net_id, sink) pairs, so StarPinPair sees one driver per net.
std::pair<torch::Tensor, torch::Tensor> filter_non_authoritative_timing_arcs(
    const torch::Tensor& net2driver,
    const torch::Tensor& net_arcs,
    const torch::Tensor& net_arcs_start);

/// Depth-one RC trees in a physical or compact pin domain. The CSR uses timing
/// net order; pin_to_net and placement_net_starts use placement net order.
class StarPinPair {
 public:
  StarPinPair(const torch::Tensor& timing_arcs, const torch::Tensor& timing_starts,
              const torch::Tensor& timing_drivers, const torch::Tensor& pin_to_net,
              const torch::Tensor& placement_net_starts, double ignore_net_degree,
              double resistance_per_um, double capacitance_per_um,
              double coordinate_units_per_um, const std::vector<int32_t>& excluded_placement_nets = {});

  /// Compact-domain constructor (e.g., LCB->FF leaf clock trees) where
  /// timing_arcs/timing_drivers already live in [0, num_compact_pins) and
  /// group_placement_nets maps each non-empty timing net to its native
  /// placement net ID for Steiner topology lookup.
  static StarPinPair from_compact_domain(const torch::Tensor& timing_arcs,
                                         const torch::Tensor& timing_starts,
                                         const torch::Tensor& timing_drivers,
                                         int64_t num_compact_pins,
                                         const std::vector<int64_t>& timing_net_to_placement_net,
                                         double resistance_per_um, double capacitance_per_um,
                                         double coordinate_units_per_um);

  void to(const torch::Device& device);
  int64_t pair_count() const { return sinks.numel(); }
  int64_t num_groups() const { return root_pins.numel(); }
  int64_t num_pins() const { return num_pins_; }

  torch::Tensor length(const torch::Tensor& pin_pos, StarDistance distance, double gamma) const;
  RCValues rc(const torch::Tensor& length_um, const RCModes& base_caps) const;

  /// Project rise/fall pin-load adjoints onto pair load weights.
  torch::Tensor load_adjoint(const torch::Tensor& pin_load_adjoint, const torch::Tensor& root_scale,
                             StarLoadGeometry geometry) const;

  /// Split rise+fall pin-load adjoints into (star_pair_load, net_env_load_per_group)
  /// for NetLogSumExp / CoalescedSteinerLse modes (no root_scale distortion).
  std::pair<torch::Tensor, torch::Tensor> load_adjoint_split(
      const torch::Tensor& rise_load_adjoint, const torch::Tensor& fall_load_adjoint,
      StarLoadSign sign_mode) const;

  torch::Tensor objective(const torch::Tensor& pin_pos, const torch::Tensor& generic_caps,
                          const torch::Tensor& delay_weight, const torch::Tensor& load_weight,
                          StarDistance distance, StarLoadGeometry geometry, double gamma) const;

  /// Pure zero-normalized strictly convex net-level LSE objective weighted by
  /// per-group load coefficients `group_load_weight` (shape [num_groups]).
  torch::Tensor net_lse_objective(const torch::Tensor& pin_pos,
                                  const torch::Tensor& group_load_weight,
                                  double gamma) const;

  torch::Tensor rowsum(const torch::Tensor& pin_pos, const torch::Tensor& generic_caps,
                       const torch::Tensor& delay_weight, const torch::Tensor& load_weight,
                       const torch::Tensor& pin_to_node, int64_t num_nodes, int64_t num_movable,
                       StarDistance distance, StarLoadGeometry geometry, double gamma,
                       int elmore_axes = 2, bool full_linear_slope = true) const;

  /// Pure zero-normalized net-level LSE MM secant + Gershgorin rowsum diagonal
  /// (shape [2 * num_nodes]) weighted by per-group `group_load_weight`.
  torch::Tensor net_lse_rowsum(const torch::Tensor& pin_pos,
                               const torch::Tensor& group_load_weight,
                               const torch::Tensor& pin_to_node,
                               int64_t num_nodes, int64_t num_movable,
                               double gamma) const;

  torch::Tensor drivers, sinks, root_pins, pair_net;
  double r_unit, c_unit, units_per_um;

  const std::vector<int64_t>* drivers_cpu_ptr() const { return &drivers_cpu_; }
  const std::vector<int64_t>* sinks_cpu_ptr() const { return &sinks_cpu_; }
  const std::vector<int64_t>* net_pins_cpu_ptr() const { return &net_pins_cpu_; }
  const std::vector<int64_t>* group_pair_start_ptr() const { return &group_pair_start_; }
  const std::vector<int64_t>* group_pin_start_ptr() const { return &group_pin_start_; }
  const std::vector<int64_t>& group_placement_nets() const { return group_placement_nets_; }
  const torch::Tensor& net_pins_tensor() const { return net_pins_; }
  const torch::Tensor& group_pair_start_tensor() const { return group_pair_start_dev_; }
  const torch::Tensor& group_pin_start_tensor() const { return group_pin_start_dev_; }
  int64_t max_group_pins() const { return max_group_pins_; }

 private:
  StarPinPair(int64_t num_pins, double resistance_per_um, double capacitance_per_um,
              double coordinate_units_per_um);
  void finalize_cpu_vectors(std::vector<int64_t> driver, std::vector<int64_t> sink,
                            std::vector<int64_t> roots_by_group, std::vector<int64_t> groups,
                            std::vector<int64_t> degree, std::vector<int64_t> pins_by_group,
                            std::vector<int64_t> pin_groups,
                            std::vector<int64_t> group_placement_nets);

  std::pair<torch::Tensor, torch::Tensor> deltas(const torch::Tensor& pin_pos) const;
  torch::Tensor net_lse_wirelength(const torch::Tensor& pin_pos, double gamma) const;
  torch::Tensor net_lse_rowsum_fallback(const torch::Tensor& pin_pos,
                                        const torch::Tensor& group_load_weight,
                                        const torch::Tensor& pin_to_node, int64_t num_nodes,
                                        int64_t num_movable, double gamma) const;

  int64_t num_pins_ = 0;
  int64_t max_group_pins_ = 0;
  torch::Tensor pin_net_, net_pins_, degree_;
  torch::Tensor group_pair_start_dev_, group_pin_start_dev_;
  std::vector<int64_t> drivers_cpu_, sinks_cpu_, net_pins_cpu_;
  std::vector<int64_t> group_pair_start_, group_pin_start_, group_placement_nets_;
  mutable std::vector<double> rowsum_scratch_;
};

}  // namespace ecc_placeopt::ops
