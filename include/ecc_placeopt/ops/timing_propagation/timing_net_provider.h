#pragma once

/// Common sparse-net provider boundary shared by P7 candidate and S5B1
/// segment-count timing owners.

#include <ecc_placeopt/ops/timing_propagation/sparse_timing.h>

namespace ecc_placeopt::ops {

/// Inputs owned by one timing forward. Coordinates include Steiner nodes;
/// pin caps remain differentiable and are zero-padded by the provider.
struct TimingNetGeometry {
  torch::Tensor x, y;
  TimingPair pin_caps;
  double r_unit, c_unit, scale_factor, dbu;
  int64_t topology_generation = -1;
};

class TimingNetProvider {
 public:
  virtual ~TimingNetProvider() = default;

  virtual void bind_live_geometry(const TimingNetGeometry&) {}
  virtual void clear_live_geometry() noexcept {}
  virtual void begin_forward() {}
  /// Summed virtual-repeater slew excess (ns) and cap excess (pF).
  virtual TimingPair virtual_buffer_violations() const { return {}; }

  virtual TimingPair overlay_driver_caps(const TimingPair& base_caps) const = 0;
  virtual TimingLanes update_level(const SparseTimingLevel& level, const TimingLanes& lanes,
                                   const TimingPair& delays, const TimingPair& impulses,
                                   const TimingLanes& base) const = 0;
};

}  // namespace ecc_placeopt::ops
