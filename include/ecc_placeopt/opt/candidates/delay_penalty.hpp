// SPDX-License-Identifier: Apache-2.0
// Precomputed discrete buffer-chain Delay Penalty D(C_L) (Alpert/Chu/Hu 2002)
// with slew propagation and (delay, output_slew) Pareto pruning, natively built
// from ieco::DesignView + ieco::TimingView.
#pragma once

#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::opt {

struct DapBufferModel {
  std::string name;
  double input_cap = 0.0;
  double area_um2 = 0.0;
  double max_cap = std::numeric_limits<double>::infinity();
  std::function<std::pair<double, double>(double, double)> evaluate;
};

struct DapState {
  double delay = 0.0;        // Seconds
  double output_slew = 0.0;  // Seconds
};

class DelayPenaltyTable {
 public:
  static constexpr std::size_t kDefaultTableSize = 1024;

  DelayPenaltyTable() = default;

  static DelayPenaltyTable build(std::vector<DapBufferModel> buffers, double nominal_slew = 0.0,
                                 double c_max = 0.0,
                                 std::size_t table_size = kDefaultTableSize);

  static DelayPenaltyTable buildFromIeco(const ieco::DesignView& design,
                                         const ieco::TimingView& timing,
                                         double nominal_slew = 0.0, double c_max = 0.0,
                                         std::size_t table_size = kDefaultTableSize);

  bool valid() const { return !lut_.empty(); }
  double cMin() const { return c_min_; }
  double cMax() const { return c_max_; }
  double nominalSlew() const { return nominal_slew_; }
  std::size_t tableSize() const { return lut_.size(); }
  std::size_t bufferCount() const { return buffers_.size(); }

  double evaluateExact(double load_cap) const;
  double query(double load_cap) const;

  double penaltyDelta(double c_p, double c_p0, double area_p_um2, double area_p0_um2,
                      double alpha_ps_per_um2) const;

  double jointPenaltyDelta(double c_p, double c_p0, double area_p_um2, double area_p0_um2,
                           double extra_buffer_area_um2, double alpha_ps_per_um2) const;

  static void prunePareto(std::vector<DapState>& states);

 private:
  double rawChainDelay(double load_cap) const;

  std::vector<DapBufferModel> buffers_;
  std::vector<std::vector<DapState>> frontiers_;
  std::vector<double> lut_;
  double c_min_ = 0.0;
  double c_max_ = 0.0;
  double inv_log_ratio_ = 0.0;
  double top_slope_ = 0.0;
  double nominal_slew_ = 0.0;
  double base_delay_ = 0.0;
};

}  // namespace ecc_placeopt::opt
