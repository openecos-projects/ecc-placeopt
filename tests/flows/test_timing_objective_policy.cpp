#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/place_obj.h>

#include <limits>
#include <iostream>

int main() {
  try {
    using namespace ecc_placeopt;
    using namespace ecc_placeopt::flows;
    PlaceOptConfig cfg;
    cfg.timing.with_sta = true;
    cfg.timing.differentiable_timing_obj = true;
    cfg.timing.diff_timing_driven_placement = true;
    cfg.discrete.placement_sizing_mode = PlacementSizingMode::PlaceOnly;
    cfg.timing.timing_topology_refresh_interval = 15;
    cfg.timing.timing_topology_enable_overflow_threshold = .35;
    cfg.timing.timing_placement_carrier = TimingCarrierMode::DirectLoss;
    auto summary = new_diff_tdp_gate_summary(&cfg);
    TimingGateStatus previous;
    struct Sample { int64_t iteration; double overflow; const char* reason; bool active, due; };
    for (const auto& sample : {Sample{0, .1, "warmup_iteration", false, false},
         Sample{1, .35, "overflow_gate", false, false}, Sample{2, .3, "activation_topology", true, true},
         Sample{3, .3, "interval", true, false}, Sample{15, .3, "ok", true, true},
         Sample{16, .4, "overflow_gate", false, false}, Sample{17, .3, "activation_topology", true, true}}) {
      auto status = freeze_diff_tdp_step_status(cfg, sample.iteration, torch::tensor(sample.overflow, torch::kFloat64), previous, true);
      TORCH_CHECK(status.reason == sample.reason && status.timing_objective_active == sample.active
                  && status.topology_refresh_due == sample.due, status.to_json().dump());
      record_diff_tdp_gate_status(summary, status); previous = status;
    }
    TORCH_CHECK(summary.timing_active_step_count == 4 && summary.topology_refresh_count == 3
                 && summary.first_timing_active_iteration == 2 && summary.closed_count == 2, summary.to_json().dump());

    const auto activates_on_overflow_crossing = [&](TimingCarrierMode carrier) {
      cfg.timing.timing_placement_carrier = carrier;
      auto previous = freeze_diff_tdp_step_status(cfg, 6, torch::tensor(.36), {}, true);
      TORCH_CHECK(previous.reason == "overflow_gate" && !previous.timing_objective_active);
      return freeze_diff_tdp_step_status(cfg, 7, torch::tensor(.349), previous, true);
    };
    const auto direct_activation = activates_on_overflow_crossing(TimingCarrierMode::DirectLoss);
    const auto star_activation = activates_on_overflow_crossing(TimingCarrierMode::StarPinPair);
    TORCH_CHECK(direct_activation.to_json() == star_activation.to_json(),
                "Star and direct_loss must use the same timing activation gate");
    TORCH_CHECK(star_activation.timing_objective_active && star_activation.topology_refresh_due
                && star_activation.iteration == 7 && star_activation.reason == "activation_topology",
                "the overflow crossing must activate Star immediately, independent of refresh-step alignment");

    cfg.timing.timing_keep_during_inflation = true;
    auto before_activation = freeze_diff_tdp_step_status(cfg, 1, torch::tensor(.4), {}, false);
    TORCH_CHECK(before_activation.reason == "overflow_gate" && !before_activation.timing_objective_active);
    auto active = freeze_diff_tdp_step_status(cfg, 2, torch::tensor(.3), before_activation, false);
    auto latched = freeze_diff_tdp_step_status(cfg, 3, torch::tensor(.4), active, true);
    TORCH_CHECK(latched.timing_objective_active && !latched.topology_refresh_due);
    auto restarted = freeze_diff_tdp_step_status(cfg, 4, torch::tensor(.4), {}, false, true);
    TORCH_CHECK(restarted.timing_objective_active && restarted.topology_refresh_due
                && restarted.reason == "activation_topology");
    cfg.timing.timing_keep_during_inflation = false;
    auto unlatched = freeze_diff_tdp_step_status(cfg, 4, torch::tensor(.4), {}, false, true);
    TORCH_CHECK(unlatched.reason == "overflow_gate" && !unlatched.timing_objective_active);
    cfg.timing.timing_topology_refresh_interval = 0;
    auto disabled_interval = diff_tdp_gate_status(cfg, 1, torch::tensor(.1));
    TORCH_CHECK(disabled_interval.reason == "disabled_interval" && disabled_interval.timing_objective_active);
    auto first = freeze_diff_tdp_step_status(cfg, 1, torch::tensor(.1), {}, false);
    TORCH_CHECK(first.topology_refresh_due && first.reason == "activation_topology");
    TORCH_CHECK(diff_tdp_gate_status(cfg, 1, torch::ones({2})).reason == "invalid_overflow");
    TORCH_CHECK(diff_tdp_gate_status(cfg, 1, torch::tensor(std::numeric_limits<double>::quiet_NaN())).reason == "overflow_gate");
    cfg.timing.with_sta = false;
    TORCH_CHECK(diff_tdp_gate_status(cfg, 1, torch::tensor(.1)).reason == "disabled_tdp");

    cfg.timing.with_sta = true;
    cfg.timing.enable_net_weighting = true;
    cfg.timing.diff_timing_driven_placement = false;
    cfg.timing.net_weighting_scheme = "pin2pin";
    cfg.timing.net_weighting_update_interval = 15;
    auto legacy = reset_legacy_net_weight_gate_summary(cfg);
    bool open = false;
    Params::Json legacy_status;
    for (const auto sample : {std::pair<int64_t, double>{0, .4}, {1, .1}, {2, .1}, {15, .1}, {16, .4}, {17, .1}})
      legacy_status = legacy_net_weight_gate_status(cfg, sample.first, torch::tensor(sample.second, torch::kFloat64), legacy, open).to_json();
    const Params::Json legacy_expected{{"enabled", true}, {"update_due", true}, {"iteration", 17}, {"overflow", .1},
      {"threshold", .35}, {"update_interval", 15}, {"reason", "activation"}};
    TORCH_CHECK(legacy_status == legacy_expected && open && legacy.active_step_count == 4 && legacy.closed_step_count == 2);
    TORCH_CHECK(legacy.first_active_iteration == 1 && legacy.first_active_overflow == .1);
    cfg.timing.net_weighting_npaths = 3.;
    cfg.timing.net_weighting_nendpoints = 7;
    cfg.timing.net_weighting_nendpoints_explicit = false;
    TORCH_CHECK(net_weighting_nendpoints(cfg, 100) == 3 && net_weighting_npaths_budget(cfg, 10) == 1);
    cfg.timing.net_weighting_nendpoints_explicit = true;
    TORCH_CHECK(net_weighting_nendpoints(cfg, 100) == 7);
    bool invalid_budget = false;
    try { (void)parse_placeopt_config_json({{"net_weighting_nendpoints", "3.0"}}); } catch (const std::exception&) { invalid_budget = true; }
    TORCH_CHECK(invalid_budget);

    auto result = PlaceObj::timing_grad_balance_from_norms(20., 100., .1);
    Params::Json expected{{"artifact", "timing_grad_balance"}, {"artifact_version", 1}, {"initialized", true},
      {"target_ratio", .1}, {"norm", "l1"}, {"wirelength_grad_norm", 20.}, {"timing_grad_norm", 100.},
      {"timing_to_wirelength_grad_ratio", 5.}, {"weight_raw", .02}, {"weight_applied", .02},
      {"weight_clamped", false}, {"weighted_timing_to_wirelength_grad_ratio", .1}, {"status", "initialized"}};
    TORCH_CHECK(result.to_json() == expected, result.to_json().dump());
    TORCH_CHECK(PlaceObj::timing_grad_balance_from_norms(20., 100., 0.).status == "disabled");
    TORCH_CHECK(PlaceObj::timing_grad_balance_from_norms(0., 100., .1).status == "deferred_zero_wirelength_grad");
    TORCH_CHECK(PlaceObj::timing_grad_balance_from_norms(20., 0., .1).status == "deferred_zero_timing_grad");
    TORCH_CHECK(PlaceObj::timing_grad_balance_from_norms(std::numeric_limits<double>::infinity(), 1., .1).status == "deferred_nonfinite_grad");
    auto clamped = PlaceObj::timing_grad_balance_from_norms(1e12, 1., .1);
    TORCH_CHECK(clamped.weight_applied == 1e6 && clamped.weight_clamped == true);
    auto small = PlaceObj::timing_grad_balance_from_norms(1., 1e12, .1);
    TORCH_CHECK(small.weight_applied == 1e-6 && small.weight_clamped == true);
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
  return 0;
}
