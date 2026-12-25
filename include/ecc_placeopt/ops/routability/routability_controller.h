#pragma once

/// @file routability_controller.h
/// @brief ops/routability/routability_controller.py (RoutabilityController)
/// and the trigger helpers of ops/routability/inflation_legalization.py.
///
/// The event sink only records lifecycle events for tests and is not
/// ported. Physical legalization before each inflation round
/// (legalize_before_each_inflation_flag) and modularity inflation are
/// rejected by NonLinearPlace.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/ops/routability/enhanced_inflation_controller.h>

#include <optional>
#include <string>
#include <utility>

namespace ecc_placeopt::ops::routability {

/// inflation_legalization.is_enabled / legacy_trigger_threshold /
/// should_trigger_legacy_inflation
bool inflation_legalization_enabled(const PlaceOptConfig& cfg);
double legacy_trigger_threshold(const PlaceOptConfig& cfg);
bool should_trigger_legacy_inflation(const PlaceOptConfig& cfg, int64_t num_area_adjust, int64_t max_area_adjust_rounds,
                                     double overflow, bool trigger_enhanced_inflation = false);

class RoutabilityController {
 public:
  explicit RoutabilityController(const PlaceOptConfig& cfg);

  /// "gpugr", "irt_egr" or "rudy"
  static std::string resolve_route_map_source(const PlaceOptConfig& cfg);
  static bool should_defer_stop_for_legacy_inflation(const PlaceOptConfig& cfg, int64_t num_area_adjust,
                                                     int64_t max_area_adjust_rounds, double overflow);
  /// (enhanced, legacy)
  std::pair<bool, bool> inflation_triggers(const PlaceOptConfig& cfg, int64_t num_area_adjust, int64_t max_area_adjust_rounds,
                                           double overflow) const;
  /// Start the interval only after an actual area change.
  void record_inflation();
  static AreaAdjustFlags area_adjust_flags(const PlaceOptConfig& cfg, bool use_enhanced, const AreaAdjustFlags& default_flags);
  void after_iteration();
  int64_t gp_steps() const { return gp_steps_; }
  std::optional<int64_t> last_inflation_step() const { return last_inflation_step_; }
  void restore_steps(int64_t gp_steps, std::optional<int64_t> last_inflation_step) {
    gp_steps_ = gp_steps;
    last_inflation_step_ = last_inflation_step;
  }

  bool enabled;
  int64_t inflation_min_interval;

 private:
  int64_t gp_steps_ = 0;
  std::optional<int64_t> last_inflation_step_;
};

}  // namespace ecc_placeopt::ops::routability
