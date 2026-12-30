// Native min producer/consumer boundary: retain signed checks and distinct
// capture contexts; reject stale, unsupported or unpaired min payloads.

#include <ecc_placeopt/ops/placeio_ecc/timing_schema.h>

#include <functional>
#include <iostream>
#include <limits>

namespace {
using namespace ecc_placeopt::ops;

struct Fixture {
  python_interface::PlaceDB geometry;
  python_interface::PlaceDBTiming timing;
};

Fixture fixture() {
  Fixture f;
  f.geometry.pin_names = {"clk", "q", "d"};
  auto& t = f.timing;
  t.timing_schema_version = t.hold_schema_version = 2;
  t.timing_clock_names = {"clk"}; t.clock_pins = {0}; t.start_points = {1}; t.end_points = {2};
  t.endpoints_max = t.endpoints_timing_check_max = {{{false, false}, {4, 4}}};
  t.endpoints_min = t.endpoints_timing_check_min = {{{true, false}, {0, 3}}};
  t.flat_lib_pin_cap = {.002}; t.flat_lib_pin_min_rcap = {.0018}; t.flat_lib_pin_min_fcap = {.0017};
  t.min_outcaps_rise = {.01}; t.min_outcaps_fall = {.02};
  t.flat_libarc_info = {{"clk", "d", 0, 0, 1, 1}};
  t.flat_libarc_check_types = {2}; t.flat_libarc_is_latch_data = {false};
  t.endpoints_timing_check_arcs = {{0, 2, 0, 0, 1, 1, 2, 0}};
  t.startpoints_min_valid = {{true, true}};
  t.min_inrdelays = {5}; t.min_infdelays = {6}; t.min_inrtrans = {2}; t.min_inftrans = {3};
  HoldContext c{};
  c.start_pin = 1; c.native_start_pin = c.launch_pin = c.capture_pin = 0; c.endpoint_pin = 2;
  c.launch_clock = c.capture_clock = c.path_tag = "clk";
  c.source_type = 2; c.check_type = 2;
  c.data_transition = c.launch_transition = c.capture_transition = c.capture_pin_transition = 1;
  c.arrival_ps = 10; c.required_ps = 19; c.data_slew_ps = 2;
  c.launch_clock_slew_ps = 1; c.capture_arrival_ps = 20; c.capture_slew_ps = 3;
  c.check_time_ps = -2; c.uncertainty_ps = 4; c.cppr_ps = 3;
  t.hold_contexts = {c};
  HoldLaunch s{};
  s.start_pin = 1; s.launch_pin = 0; s.launch_clock = s.path_tag = "clk";
  s.source_type = 2; s.data_transition = s.launch_transition = 1; s.slew_ps = s.launch_slew_ps = 1;
  t.hold_launches = {s};
  return f;
}

void check_independent_min() {
  auto f = fixture();
  auto data = read_hold_timing_schema(f.geometry, f.timing, nullptr);
  TORCH_CHECK(data->contexts.size() == 1 && data->contexts[0].check_time_ps == -2);
  TORCH_CHECK(data->contexts[0].required_ps - data->contexts[0].check_time_ps == 21);
  TORCH_CHECK(torch::equal(data->input_arrival, torch::tensor({{5., 6.}}, torch::kFloat64)));
  TORCH_CHECK(torch::equal(torch::stack({data->min_pin_caps[0], data->min_pin_caps[1]}), torch::tensor({{.0018}, {.0017}}, torch::kFloat64)));
  auto second = f.timing.hold_contexts[0];
  second.arrival_ps = 20; second.required_ps = 29; second.capture_arrival_ps = 30;
  f.timing.hold_contexts.push_back(second);
  auto paired = read_hold_timing_schema(f.geometry, f.timing, nullptr);
  TORCH_CHECK(paired->contexts.size() == 2 && paired->contexts[0].arrival_ps == 10 && paired->contexts[1].arrival_ps == 20);
  // Imported arrays own their values even when the producer changes.
  f.timing.min_inrdelays[0] = 500;
  TORCH_CHECK(paired->input_arrival[0][0].item<double>() == 5);
}

void check_invalid_payloads() {
  std::vector<std::function<void(Fixture&)>> changes{
    [](auto& f) { f.timing.hold_schema_version = 0; },
    [](auto& f) { f.timing.endpoints_min[0].valid[1] = true; },
    [](auto& f) { f.timing.endpoints_min[0].reason[1] = 7; },
    [](auto& f) { f.timing.endpoints_timing_check_min[0].reason[1] = 6; },
    [](auto& f) { f.timing.min_inrdelays.clear(); },
    [](auto& f) { f.timing.hold_contexts[0].required_ps = 17; },
    [](auto& f) { f.timing.hold_contexts[0].capture_pin = 1; },
    [](auto& f) { f.timing.hold_contexts[0].endpoint_pin = 3; },
    [](auto& f) { f.timing.hold_contexts[0].capture_clock = "unknown"; },
    [](auto& f) { f.timing.hold_contexts[0].data_transition = -1; },
    [](auto& f) { f.timing.hold_contexts[0].arrival_ps = std::numeric_limits<double>::quiet_NaN(); },
    [](auto& f) { f.timing.hold_contexts[0].check_type = 1; },
    [](auto& f) { f.timing.flat_lib_pin_min_rcap[0] = -.01; },
    [](auto& f) { f.timing.min_outcaps_rise.clear(); },
    [](auto& f) { f.timing.flat_libarc_is_latch_data.clear(); },
    [](auto& f) { f.timing.endpoints_max[0].reason[0] = 6; },
    [](auto& f) { f.timing.endpoints_timing_check_max[0] = {{true, false}, {0, 4}}; },
    [](auto& f) { f.timing.flat_libarc_check_types[0] = 4; },
    [](auto& f) { f.timing.hold_launches.clear(); },
  };
  for (size_t i = 0; i < changes.size(); ++i) {
    auto f = fixture(); changes[i](f);
    bool failed = false;
    try { read_hold_timing_schema(f.geometry, f.timing, nullptr); }
    catch (const c10::Error&) { failed = true; }
    TORCH_CHECK(failed, "invalid hold payload was accepted: ", i);
  }
}

void check_inferred_clock_gating_hold() {
  auto f = fixture();
  // Inferred clock-gating hold (check_type == 8) has no Liberty check LUT row,
  // carries its decomposition on normal_required_ps, and permits multicycle/
  // path-delay overrides on required_ps.
  f.timing.endpoints_timing_check_arcs.clear();
  f.timing.endpoints_timing_check_min.clear();
  f.timing.endpoints_timing_check_max.clear();
  auto& c = f.timing.hold_contexts[0];
  c.check_type = kTimingCheckClassClockGatingHold;
  c.capture_pin = 0;
  c.capture_edge_ps = 0.0;
  c.capture_arrival_ps = 20.0;
  c.uncertainty_ps = 4.0;
  c.cppr_ps = 3.0;
  c.check_time_ps = 5.0;
  c.normal_required_ps = 26.0;  // 0 + 20 + 4 - 3 + 5
  c.required_ps = 16.0;         // overridden by path-delay/multicycle exception
  auto data = read_hold_timing_schema(f.geometry, f.timing, nullptr);
  TORCH_CHECK(data->contexts.size() == 1);
  TORCH_CHECK(data->contexts[0].check_type == kTimingCheckClassClockGatingHold);
  TORCH_CHECK(!hold_context_has_liberty_check(data->contexts[0].check_type));
  TORCH_CHECK(data->contexts[0].required_ps == 16.0);
  TORCH_CHECK(data->contexts[0].normal_required_ps == 26.0);

  // Corrupted normal_required_ps must still fail closed.
  auto bad_normal = f;
  bad_normal.timing.hold_contexts[0].normal_required_ps = 30.0;
  bool failed_normal = false;
  try { read_hold_timing_schema(bad_normal.geometry, bad_normal.timing, nullptr); }
  catch (const c10::Error&) { failed_normal = true; }
  TORCH_CHECK(failed_normal, "clock-gating hold with bad normal_required_ps was accepted");

  // Missing capture_pin on check_type == 8 must fail closed.
  auto bad_cap = f;
  bad_cap.timing.hold_contexts[0].capture_pin = -1;
  bool failed_cap = false;
  try { read_hold_timing_schema(bad_cap.geometry, bad_cap.timing, nullptr); }
  catch (const c10::Error&) { failed_cap = true; }
  TORCH_CHECK(failed_cap, "clock-gating hold with missing capture_pin was accepted");
}

}  // namespace

int main() {
  try {
    torch::set_num_threads(2);
    check_independent_min(); check_invalid_payloads(); check_inferred_clock_gating_hold();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
