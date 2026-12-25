// SPDX-License-Identifier: Apache-2.0
// LibTorch-free read-only physical field query port (density potential phi(x,y),
// bin utilization, and 3D routing congestion overflow) consumed by src/opt/
// (AbcResyn, BufferTree, RepeaterTreeOpt, RepairSetup, AreaRecovery).
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "ieco/design_view.hpp"
#include "ieco/routing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::analysis {

class PhysicalFieldPort {
 public:
  PhysicalFieldPort() = default;

  /// Populate density/potential grids directly from GP's exported row-major
  /// float arrays (LibTorch-free interface so src/opt/ never depends on torch).
  void setDensityGrid(ieco::BoxDbu region, uint32_t num_bins_x, uint32_t num_bins_y,
                      std::span<const float> bin_utilization,
                      std::span<const float> density_potential = {});

  /// Populate a routing congestion overflow grid directly from GPUGR / iRT.
  void setCongestionGrid(ieco::BoxDbu region, uint32_t num_bins_x, uint32_t num_bins_y,
                         std::span<const float> overflow_grid);

  /// Build a fast CPU bin-utilization & smoothed density-potential grid directly
  /// from an attached ieco::DesignView (usable standalone outside GP).
  void buildFromDesign(const ieco::DesignView& design, uint32_t num_bins_x = 32,
                       uint32_t num_bins_y = 32);

  /// Attach a live ieco::RoutingView for real-time congestion queries.
  void attachRoutingView(const ieco::RoutingView* routing) { routing_ = routing; }

  /// Query local area utilization in [0, +inf) around `loc` (bilinearly sampled).
  float utilizationAt(ieco::PointDbu loc) const;

  /// Query local density potential phi(x, y) around `loc` (higher => denser).
  float densityPotentialAt(ieco::PointDbu loc) const;

  /// Query routing congestion overflow at `loc` (uses attached RoutingView if
  /// active, falling back to uploaded congestion grid).
  float congestionOverflowAt(ieco::PointDbu loc) const;

  /// Compute an adaptive local area-cost multiplier >= 1.0 for AbcResyn /
  /// Buffering / Sizing based on utilization and congestion at `loc`.
  float localAreaPenaltyFactor(ieco::PointDbu loc, float target_util = 0.75f) const;

  bool hasDensityGrid() const { return d_nx_ > 0 && d_ny_ > 0 && !bin_util_.empty(); }
  bool hasCongestionGrid() const { return c_nx_ > 0 && c_ny_ > 0 && !cong_grid_.empty(); }
  float averageUtilization() const { return avg_util_; }
  float peakUtilization() const { return peak_util_; }

 private:
  static float sampleGrid(ieco::BoxDbu box, uint32_t nx, uint32_t ny,
                          const std::vector<float>& grid, ieco::PointDbu loc);

  ieco::BoxDbu d_region_{};
  uint32_t d_nx_ = 0;
  uint32_t d_ny_ = 0;
  std::vector<float> bin_util_;
  std::vector<float> potential_;
  float avg_util_ = 0.0f;
  float peak_util_ = 0.0f;

  ieco::BoxDbu c_region_{};
  uint32_t c_nx_ = 0;
  uint32_t c_ny_ = 0;
  std::vector<float> cong_grid_;
  const ieco::RoutingView* routing_ = nullptr;
};

}  // namespace ecc_placeopt::analysis
