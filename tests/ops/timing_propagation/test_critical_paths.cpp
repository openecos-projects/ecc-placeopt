#include <ecc_placeopt/ops/timing_propagation/critical_paths.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <iostream>
#include <limits>

// Native transition-aware backtrace through cell/net/cell arcs. Reuses the
// original computation unit with no Python registration or runtime.
namespace test_timing_paths {
namespace {
using namespace ecc_placeopt::ops;

void check_backtrace(int64_t top_k, bool duplicate) {
  SetupCriticalPathExtractor extractor(torch::tensor({{0, 1, 0, 0, 1, 0, 0}, {2, 3, 0, 1, -1, 1, 1}}, torch::kInt32),
    torch::tensor({0, 0, 1, 2, 3}, torch::kInt32), torch::tensor({0, 1, 2}, torch::kInt32),
    torch::tensor({0, -1, 1}, torch::kInt32), torch::tensor({0}, torch::kInt32), 7);
  auto endpoints = duplicate ? torch::tensor({3, 3}) : torch::tensor({3});
  auto tests = duplicate ? torch::tensor({10, 11}) : torch::tensor({0});
  auto rise = duplicate ? torch::tensor({-5., -4.}) : torch::tensor({-5.});
  auto fall = duplicate ? torch::tensor({1., 1.}) : torch::tensor({-2.});
  auto result = extractor.extract(endpoints, tests, rise, fall,
    torch::tensor({10., 15., 18., 42.}), torch::tensor({20., 27., 31., 31.}),
    torch::tensor({0., 0., 3., 0.}), torch::tensor({0., 0., 4., 0.}),
    torch::tensor({5., 0.}), torch::tensor({0., 11.}), torch::tensor({0., 13.}), torch::tensor({7., 0.}), top_k, 32, 1e-4);
  TORCH_CHECK(result.failing_state_count == 2 && result.topology_epoch == 7);
  TORCH_CHECK(result.selected_state_count == (top_k == 1 ? 1 : 2));
  TORCH_CHECK(torch::equal(result.path_pins.slice(0, 0, 4), torch::tensor({0, 1, 2, 3}, torch::kInt32)));
  TORCH_CHECK(torch::equal(result.path_transitions.slice(0, 0, 4), torch::tensor({1, 1, 1, 0}, torch::kInt32)));
  TORCH_CHECK(torch::equal(result.path_arc_ids.slice(0, 0, 3), torch::tensor({0, -1, 1}, torch::kInt32)));
  TORCH_CHECK(result.path_valid.all().item<bool>() && result.max_residual_ps.max().item<double>() == 0.);
  if (duplicate) TORCH_CHECK(torch::equal(result.endpoint_test_ids, torch::tensor({10, 11}, torch::kLong)));
}

void check_declared_start(bool explained) {
  SetupCriticalPathExtractor extractor(torch::tensor({{0, 1, 0, 0, 1, 0, 0}, {1, 2, 0, 1, 1, 0, 1}}, torch::kInt32),
    torch::tensor({0, 0, 1, 2}, torch::kInt32), torch::tensor({0, 1}, torch::kInt32),
    torch::tensor({0, 1}, torch::kInt32), torch::tensor({0, 1}, torch::kInt32), 11);
  auto aat = explained ? torch::tensor({1., 3., 6.}) : torch::tensor({1., 20., 23.});
  auto result = extractor.extract(torch::tensor({2}), torch::tensor({0}), torch::tensor({-1.}), torch::tensor({1.}),
    aat, aat, torch::zeros({3}), torch::zeros({3}), torch::tensor({2., 3.}), torch::zeros({2}), torch::zeros({2}),
    torch::tensor({2., 3.}), 0, 8, 1e-4);
  auto expected = explained ? torch::tensor({0, 1, 2}, torch::kInt32) : torch::tensor({1, 2}, torch::kInt32);
  TORCH_CHECK(torch::equal(result.path_pins, expected) && result.path_valid.all().item<bool>());
}

}  // namespace

int run() {
  try {
    torch::set_num_threads(2);
    for (auto top_k : {0, 1, 100}) check_backtrace(top_k, false);
    check_backtrace(0, true); check_declared_start(false); check_declared_start(true);
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
}  // namespace test_timing_paths

// Endpoint selection is a stateful policy: tie order, slack-window union,
// hysteresis, periodic full refresh and missing/returning finite endpoints.
namespace test_critical_endpoints {
namespace {
using ecc_placeopt::ops::DynamicCriticalEndpointSelector;
using Json = ecc_placeopt::Params::Json;

void check_history() {
  DynamicCriticalEndpointSelector selector(2, 3., 2, 1, 5);
  const std::vector<int64_t> pins{40, 41, 42, 43};
  auto first = selector.refresh(1, pins, {-10., -8., -7., -1.});
  TORCH_CHECK(first.first == std::set<int64_t>({40, 41, 42}));
  Json expected{{"iteration", 1}, {"active_endpoint_count", 3}, {"previous_active_endpoint_count", 0},
    {"active_overlap_count", 0}, {"active_overlap_fraction", nullptr}, {"selected_by_top_k_count", 2},
    {"selected_by_slack_window_count", 3}, {"selected_by_hysteresis_count", 0}, {"selected_by_full_refresh_count", 0},
    {"full_endpoint_count", 4}, {"full_endpoint_wns_ps", -10.}, {"full_endpoint_tns_ps", -26.}};
  TORCH_CHECK(first.second == expected);
  TORCH_CHECK(!selector.should_refresh(1) && selector.should_refresh(2));
  auto second = selector.refresh(2, pins, {-9., -2., -8., -1.});
  TORCH_CHECK(second.first == first.first && second.second["selected_by_hysteresis_count"] == 1);
  auto expired = selector.refresh(4, pins, {-9., -2., -8., -1.});
  TORCH_CHECK(expired.first == std::set<int64_t>({40, 42}));
  TORCH_CHECK(expired.second["active_overlap_fraction"] == 2. / 3.);
  auto full = selector.refresh(5, pins, {-9., -2., -8., -1.});
  TORCH_CHECK(full.first == std::set<int64_t>({40, 41, 42, 43}) && full.second["selected_by_full_refresh_count"] == 4);
}

void check_finite_and_ties() {
  DynamicCriticalEndpointSelector selector(1, 0., 2, 3, 0);
  const std::vector<int64_t> pins{10, 11};
  selector.refresh(1, pins, {-10., -2.});
  auto missing = selector.refresh(2, pins, {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()});
  TORCH_CHECK(missing.first.empty() && missing.second["full_endpoint_wns_ps"].is_null());
  auto returned = selector.refresh(3, pins, {-1., -9.});
  TORCH_CHECK(returned.first == std::set<int64_t>({10, 11}) && returned.second["selected_by_hysteresis_count"] == 1);
  DynamicCriticalEndpointSelector tie(1, 0., 1, 0, 0);
  auto result = tie.refresh(1, torch::tensor({7, 4, 9}), torch::tensor({-1., -1., 2.}));
  // Top-k's equal-slack tie goes to pin 4; the zero-width window includes both.
  TORCH_CHECK(result.first == std::set<int64_t>({4, 7}));
  TORCH_CHECK(result.second["selected_by_top_k_count"] == 1 && result.second["selected_by_slack_window_count"] == 2);
}

}  // namespace

int run() {
  try { check_history(); check_finite_and_ties(); }
  catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
}  // namespace test_critical_endpoints

// Report reconstruction is independent of path extraction: a known falling
// cell/net path ends in a negative-unate cell and a rising endpoint.
namespace test_timing_reporting {
namespace {
using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

void check_report(bool tagged) {
  TimingPathBatch batch;
  batch.path_offsets = torch::tensor({0, 4}); batch.path_pins = torch::tensor({0, 1, 2, 3});
  batch.path_transitions = torch::tensor({1, 1, 1, 0}); batch.path_arc_ids = torch::tensor({0, -1, 1});
  batch.endpoint_pins = torch::tensor({3}); batch.endpoint_transitions = torch::tensor({0});
  batch.endpoint_slacks = torch::tensor({-5.}); batch.path_valid = torch::tensor({true});
  batch.invalid_reason = torch::tensor({0}); batch.max_residual_ps = torch::tensor({0.});
  batch.failing_state_count = 2; batch.selected_state_count = batch.valid_path_count = 1;
  batch.invalid_path_count = 0; batch.topology_epoch = 7; batch.extraction_runtime_ms = .25;
  TimingPropagation timing;
  timing.pin_rAAT_live_snapshot = torch::tensor({10., 15., 18., 42.});
  timing.pin_fAAT_live_snapshot = torch::tensor({20., 27., 31., 31.});
  timing.pin_rtran_live = torch::tensor({1., 2., 3., 4.}); timing.pin_ftran_live = torch::tensor({5., 6., 7., 8.});
  timing.pin_net_cap_rise_live = torch::tensor({.1, .2, .3, .4}); timing.pin_net_cap_fall_live = torch::tensor({.5, .6, .7, .8});
  timing.pin_net_delay_rise_live = torch::tensor({0., 0., 3., 0.}); timing.pin_net_delay_fall_live = torch::tensor({0., 0., 4., 0.});
  timing.cell_arc_rr_delays = torch::tensor({5., 0.}); timing.cell_arc_fr_delays = torch::tensor({0., 11.});
  timing.cell_arc_rf_delays = torch::tensor({0., 13.}); timing.cell_arc_ff_delays = torch::tensor({7., 0.});
  if (tagged) {
    batch.path_arrivals = torch::tensor({20., 27., 31., 42.}); batch.path_delays = torch::tensor({7., 4., 11.});
    timing.pin_rAAT_live_snapshot.fill_(999.); timing.pin_fAAT_live_snapshot.fill_(999.);
    timing.cell_arc_rr_delays = timing.cell_arc_fr_delays = timing.cell_arc_rf_delays = timing.cell_arc_ff_delays = torch::Tensor();
  }
  auto arcs = torch::tensor({{0, 1, 0, 0, 1, 0}, {2, 3, 1, 1, -1, 0}});
  auto rows = build_critical_path_rows(batch, timing, {"start", "cell0_out", "cell1_in", "endpoint"}, arcs,
    {"BUF", "INV"}, {{{"A", "Y"}}, {{"A", "Y"}}});
  Params::Json incoming = Params::Json::array(), delays = Params::Json::array(), arrivals = Params::Json::array();
  for (const auto& row : rows) {
    incoming.push_back(row.at("incoming_arc_kind")); arrivals.push_back(row.at("cumulative_arrival_ps"));
    if (row.at("step_index") != 0) {
      delays.push_back(row.at("incoming_delay_ps")); TORCH_CHECK(row.at("incoming_residual_ps") == 0.);
    }
  }
  TORCH_CHECK(incoming == Params::Json({"startpoint", "cell", "net", "cell"}));
  TORCH_CHECK(arrivals == Params::Json({20., 27., 31., 42.}) && delays == Params::Json({7., 4., 11.}));
  TORCH_CHECK(rows[3].at("lib_cell_name") == "INV" && rows[3].at("incoming_source_slew_ps") == 7.);
  const Params::Json summary{{"status", "ok"}, {"failing_state_count", 2}, {"selected_state_count", 1}, {"valid_path_count", 1},
    {"invalid_path_count", 0}, {"row_count", 4}, {"max_recomputed_edge_residual_ps", 0.}, {"topology_epoch", 7}, {"extraction_runtime_ms", .25}};
  TORCH_CHECK(critical_path_summary(batch, rows) == summary);
}

void check_criticality() {
  auto result = build_criticality_maps_from_timing_outputs(torch::tensor({0., -4.5, 2.}),
    EndpointIncidenceResult{torch::tensor({0, 3, 1}), {}, 2, 2, 0, 0.});
  const std::map<int64_t, double> slack{{0, 0.}, {1, -4.5}, {2, 2.}};
  const std::map<int64_t, int64_t> counts{{0, 0}, {1, 3}, {2, 1}};
  const Params::Json summary{{"criticality_source", "timing_propagation"}, {"sink_slack_map_entry_count", 3},
    {"npath_map_entry_count", 3}, {"active_endpoint_count", 2}};
  TORCH_CHECK(result.sink_slack_by_pin == slack && result.npath_by_pin == counts && result.summary == summary);
  TimingPropagation timing;
  timing.pin_slack_live_snapshot = torch::tensor({1., 2., 3.});
  timing.last_endpoint_ids_tensor = torch::tensor({1, 2});
  timing.last_endpoint_slack_tensor = torch::full({2}, INFINITY);
  auto unavailable = build_criticality_maps_from_timing_op(timing);
  TORCH_CHECK(unavailable.npath_by_pin.empty() && unavailable.summary.at("active_endpoint_count") == 0);
  timing.flat_inst_arcs_by_level = torch::empty({0, 6}, torch::kLong);
  timing.flat_inst_arcs_by_level_start = torch::tensor({0, 0}, torch::kLong);
  timing.pin_pred_start = torch::tensor({0, 0, 1, 2}, torch::kLong);
  timing.pin_pred_pin = torch::tensor({0, 0}, torch::kLong);
  timing.pin_pred_arc_id = torch::tensor({-1, -1}, torch::kLong);
  timing.start_points = torch::tensor({0}, torch::kLong); timing.pin2node_map = torch::arange(3, torch::kLong);
  timing.last_endpoint_ids_tensor = torch::tensor({2, 1}); timing.last_endpoint_slack_tensor = torch::tensor({2., 2.});
  const std::map<int64_t, int64_t> tied{{0, 1}, {1, 1}, {2, 0}};
  TORCH_CHECK(build_criticality_maps_from_timing_op(timing).npath_by_pin == tied);
  timing.last_endpoint_slack_tensor = torch::tensor({-2., -1.});
  const std::map<int64_t, int64_t> both{{0, 2}, {1, 1}, {2, 1}};
  TORCH_CHECK(build_criticality_maps_from_timing_op(timing).npath_by_pin == both);
  timing.last_active_endpoint_ids = {2};
  const std::map<int64_t, int64_t> explicit_active{{0, 1}, {1, 0}, {2, 1}};
  TORCH_CHECK(build_criticality_maps_from_timing_op(timing).npath_by_pin == explicit_active);
  TORCH_CHECK(build_criticality_maps_from_timing_op(timing, torch::empty({0}, torch::kLong)).npath_by_pin.empty());
}
}  // namespace

int run() {
  try { check_report(false); check_report(true); check_criticality(); }
  catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
}  // namespace test_timing_reporting

int main() {
  if (int status = test_timing_paths::run()) return status;
  if (int status = test_critical_endpoints::run()) return status;
  if (int status = test_timing_reporting::run()) return status;
  return 0;
}
