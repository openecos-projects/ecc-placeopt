// Port of ops/routability/routability_controller.py (RoutabilityController
// :13-267 without the test event sink) and the trigger part of
// ops/routability/inflation_legalization.py (_is_enabled, is_enabled,
// legacy_trigger_threshold, should_trigger_legacy_inflation :14-63).

#include <ecc_placeopt/ops/routability/routability_controller.h>

#include <iostream>
#include <stdexcept>

namespace ecc_placeopt::ops::routability {

bool inflation_legalization_enabled(const PlaceOptConfig& cfg) {
  return cfg.routability.legalize_before_each_inflation_flag;
}

double legacy_trigger_threshold(const PlaceOptConfig& cfg) {
  if (inflation_legalization_enabled(cfg)) return cfg.gp.stop_overflow;
  return cfg.routability.node_area_adjust_overflow;
}

bool should_trigger_legacy_inflation(const PlaceOptConfig& cfg, int64_t num_area_adjust, int64_t max_area_adjust_rounds,
                                     double overflow, bool trigger_enhanced_inflation) {
  if (trigger_enhanced_inflation) return false;
  if (num_area_adjust >= max_area_adjust_rounds) return false;
  return overflow < legacy_trigger_threshold(cfg);
}

RoutabilityController::RoutabilityController(const PlaceOptConfig& cfg)
    : enabled(cfg.routability.routability_opt_flag),
      inflation_min_interval(cfg.routability.inflation_min_interval) {
  if (inflation_min_interval < 0) throw std::invalid_argument("inflation_min_interval must be non-negative");
}

std::string RoutabilityController::resolve_route_map_source(const PlaceOptConfig& cfg) {
  if (cfg.routability.fast_egr_area_adjust_flag) return "fast_egr";
  if (cfg.routability.adjust_gpugr_area_flag) return "gpugr";
  if (cfg.routability.adjust_nctugr_area_flag) {
    std::clog << "adjust_nctugr_area_flag is a legacy compatibility key; using ECC/iRT EGR route map for area adjustment "
                 "(NCTUgr is not invoked)\n";
    return "irt_egr";
  }
  return "rudy";
}

bool RoutabilityController::should_defer_stop_for_legacy_inflation(const PlaceOptConfig& cfg, int64_t num_area_adjust,
                                                                   int64_t max_area_adjust_rounds, double overflow) {
  return cfg.routability.routability_opt_flag && inflation_legalization_enabled(cfg)
         && should_trigger_legacy_inflation(cfg, num_area_adjust, max_area_adjust_rounds, overflow);
}

std::pair<bool, bool> RoutabilityController::inflation_triggers(const PlaceOptConfig& cfg, int64_t num_area_adjust,
                                                                int64_t max_area_adjust_rounds, double overflow) const {
  if (last_inflation_step_ && gp_steps_ - *last_inflation_step_ < inflation_min_interval) return {false, false};
  const bool enhanced = should_trigger_enhanced_inflation(cfg, num_area_adjust, overflow);
  const bool legacy = should_trigger_legacy_inflation(cfg, num_area_adjust, max_area_adjust_rounds, overflow, enhanced);
  return {enhanced, legacy};
}

void RoutabilityController::record_inflation() {
  last_inflation_step_ = gp_steps_;
  std::clog << "Inflation applied after GP step " << gp_steps_ << "; next round requires at least " << inflation_min_interval
            << " more GP steps\n";
}

AreaAdjustFlags RoutabilityController::area_adjust_flags(const PlaceOptConfig& cfg, bool use_enhanced,
                                                         const AreaAdjustFlags& default_flags) {
  return use_enhanced ? get_area_adjust_flags(cfg) : default_flags;
}

void RoutabilityController::after_iteration() {
  if (enabled) gp_steps_ += 1;
}

}  // namespace ecc_placeopt::ops::routability
