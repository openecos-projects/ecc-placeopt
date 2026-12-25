#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>

#include <cmath>
#include <iostream>
#include <limits>

// Independent physical chain: two wires and an affine Liberty cell. Check
// endpoint timing, full RAT, electrical derivatives and clock/check indexing.
namespace test_scalar_runtime {
namespace {
using namespace ecc_placeopt::ops;

LutsInfo polynomial(torch::ScalarType dtype, double offset, double slew, double cap) {
  return LutsInfo(torch::tensor({{offset, offset + 10 * cap,
                                offset + 10 * slew, offset + 10 * slew + 10 * cap}}, dtype),
                  torch::tensor({{0., 10.}}, dtype), torch::tensor({{0., 10.}}, dtype),
                  torch::tensor({{2, 2}}, torch::kLong));
}

ScalarTimingData chain(TimingPropagation& t, torch::ScalarType dtype, bool fast, const std::string& native) {
  t.num_pins = 4; t.dtype = dtype; t.production_fast_loop = fast;
  t.timing_aggregation_mode = "hard"; t.timing_lut_2d_native_op = native;
  t.pin_net = torch::tensor({0, 0, 1, 1}, torch::kLong);
  t.flat_inst_arcs_by_level = torch::tensor({{1, 2, 0, 0, 1, 0}}, torch::kLong);
  t.flat_inst_arcs_by_level_start = torch::tensor({0, 0, 1}, torch::kLong);
  t.endpoints_timing_check_arcs = torch::empty({0, 7}, torch::kLong);
  t.endpoint_max_valid_by_pin = torch::ones({4, 2}, torch::kBool);
  auto delay = polynomial(dtype, 2, .5, 3), slew = polynomial(dtype, 1, 2, 1);
  t.arcs_info = {delay, delay, slew, slew, delay, delay};
  ScalarTimingData data;
  data.start_points = torch::tensor({0}, torch::kLong);
  data.end_points = torch::tensor({3}, torch::kLong);
  data.clock_pins = torch::empty({0}, torch::kLong);
  data.input_delays = {torch::zeros({1}, dtype), torch::zeros({1}, dtype)};
  data.input_slew = {torch::full({1}, 2, dtype), torch::full({1}, 2, dtype)};
  data.clock_slew = {torch::empty({0}, dtype), torch::empty({0}, dtype)};
  data.endpoint_required = {torch::full({1}, 7, dtype), torch::full({1}, 7, dtype)};
  data.backend_endpoint_slew = {torch::ones({1}, dtype), torch::ones({1}, dtype)};
  data.net_arcs = torch::tensor({{0, 1}, {2, 3}}, torch::kLong);
  data.net_arcs_start = torch::tensor({0, 1, 2}, torch::kLong);
  data.net_driver = torch::tensor({0, 2}, torch::kLong);
  data.constraints = torch::empty({0, 6}, torch::kLong);
  return data;
}

void check_close(const torch::Tensor& actual, const torch::Tensor& expected) {
  TORCH_CHECK(torch::allclose(actual, expected, 1e-6, 1e-6), "actual: ", actual, " expected: ", expected);
}

void check_chain(torch::ScalarType dtype, bool fast, const std::string& native, bool driverless) {
  TimingPropagation t;
  auto data = chain(t, dtype, fast, native);
  if (driverless) data.net_driver[1] = -1;
  ScalarTimingRuntime runtime(t, data);
  std::vector<torch::Tensor> x;
  for (int i = 0; i < 2; ++i) x.push_back(torch::tensor({0., 1., 0., 1.}, dtype).requires_grad_(true));
  for (int i = 0; i < 2; ++i) x.push_back(torch::zeros({4}, dtype).requires_grad_(true));
  for (int i = 0; i < 2; ++i) x.push_back(torch::tensor({0., 0., 1., 0.}, dtype).requires_grad_(true));
  auto metrics = runtime.forward({x[0], x[1]}, {x[2], x[3]}, {x[4], x[5]});
  check_close(torch::stack({metrics.wns, metrics.tns, metrics.worst}), torch::full({3}, -1, dtype));
  check_close(t.pin_rAAT_live_snapshot, torch::tensor({0., 1., 7., 8.}, dtype));
  check_close(t.pin_fAAT_live_snapshot, t.pin_rAAT_live_snapshot);
  check_close(t.pin_rtran_live, torch::tensor({2., 2., 6., 6.}, dtype));
  check_close(t.pin_ftran_live, t.pin_rtran_live);
  if (driverless) {
    TORCH_CHECK(t.pin_rRAT_live_snapshot[2].item<double>() == 2e8);
    TORCH_CHECK(t.pin_fRAT_live_snapshot[2].item<double>() == 2e8);
  } else if (!fast) {
    check_close(t.pin_rRAT, torch::tensor({-1., 0., 6., 7.}, dtype));
    check_close(t.pin_fRAT, t.pin_rRAT);
    check_close(t.get_pin_slack(), torch::full({4}, -1, dtype));
  }
  TORCH_CHECK(t.pin_rtran_live.requires_grad() && !t.pin_rAAT_live_snapshot.requires_grad());
  TORCH_CHECK(t.pin_rAAT.defined() == !fast && t.last_fast_loop_skipped_full_rat == fast);
  auto gradients = torch::autograd::grad({metrics.wns + metrics.tns + metrics.worst}, x);
  for (int i = 0; i < 2; ++i) {
    check_close(gradients[i], torch::tensor({0., -1.5, 0., -1.5}, dtype));
    check_close(gradients[i+2], torch::tensor({0., -.1875, 0., 0.}, dtype));
    check_close(gradients[i+4], torch::tensor({0., 0., -4.5, 0.}, dtype));
  }
}

void check_constraints(torch::ScalarType dtype, bool recovery, const std::string& scope) {
  TimingPropagation t;
  auto data = chain(t, dtype, false, "on");
  t.timing_metric_scope = scope;
  data.clock_pins = torch::tensor({0}, torch::kLong);
  data.clock_slew = {torch::ones({1}, dtype), torch::ones({1}, dtype)};
  if (recovery) {
    t.endpoints_timing_check_arcs = torch::tensor({{0, 3, 0, 0, 1, 1, 3}}, torch::kLong);
    data.check_valid = torch::ones({1, 2}, torch::kBool);
  } else {
    data.constraints = torch::tensor({{0, 3, 0, 0, 1, 1}}, torch::kLong);
    data.constraint_valid = torch::ones({1, 2}, torch::kBool);
    // Legacy setup uses delay LUTs, even when check LUTs differ.
    t.arcs_info.r_check_luts = t.arcs_info.f_check_luts = polynomial(dtype, 200, 0, 0);
  }
  ScalarTimingRuntime runtime(t, data);
  auto delay = torch::tensor({0., 1., 0., 1.}, dtype);
  auto impulse = torch::zeros({4}, dtype), cap = torch::tensor({0., 0., 1., 0.}, dtype);
  auto metrics = runtime.forward({delay, delay}, {impulse, impulse}, {cap, cap});
  const double required = recovery && scope == "setup_plus_recovery" ? -8 : recovery ? 7 : -13.5;
  check_close(t.pin_rRAT[3], torch::tensor(required, dtype));
  check_close(t.pin_fRAT[3], torch::tensor(required, dtype));
  if (recovery && scope == "setup_only") {
    TORCH_CHECK(!t.last_endpoint_ids_tensor.numel());
    check_close(torch::stack({metrics.wns, metrics.tns, metrics.worst}), torch::zeros({3}, dtype));
  } else {
    check_close(torch::stack({metrics.wns, metrics.tns, metrics.worst}), torch::full({3}, required - 8, dtype));
  }
}

void check_clock_local_index(torch::ScalarType dtype, const std::string& native) {
  TimingPropagation t;
  auto data = chain(t, dtype, false, native);
  t.num_pins = 3;
  t.pin_net = torch::tensor({0, 0, 1}, torch::kLong);
  t.flat_inst_arcs_by_level = torch::tensor({{0, 0, 0, 0, -1, 0}}, torch::kLong);
  t.flat_inst_arcs_by_level_start = torch::tensor({0, 1}, torch::kLong);
  t.endpoint_max_valid_by_pin = torch::ones({3, 2}, torch::kBool);
  data.end_points = torch::tensor({1}, torch::kLong);
  data.clock_pins = torch::tensor({2}, torch::kLong);
  data.clock_slew = {torch::full({1}, 2, dtype), torch::full({1}, 2, dtype)};
  data.endpoint_required = {torch::full({1}, 6, dtype), torch::full({1}, 6, dtype)};
  data.net_arcs = torch::tensor({{0, 1}}, torch::kLong);
  data.net_arcs_start = torch::tensor({0, 1, 1}, torch::kLong);
  data.net_driver = torch::tensor({0, -1}, torch::kLong);
  ScalarTimingRuntime runtime(t, data);
  auto delay = torch::tensor({0., 1., 0.}, dtype);
  auto impulse = torch::zeros({3}, dtype), cap = torch::tensor({1., 0., 0.}, dtype);
  auto metrics = runtime.forward({delay, delay}, {impulse, impulse}, {cap, cap});
  check_close(t.pin_rAAT, torch::tensor({6., 7., -2e8}, dtype));
  check_close(t.pin_fAAT, t.pin_rAAT);
  check_close(torch::stack({metrics.wns, metrics.tns, metrics.worst}), torch::full({3}, -1, dtype));
}

void check_stale_clock_seed(torch::ScalarType dtype, const std::string& mode, double stale) {
  TimingPropagation t;
  auto data = chain(t, dtype, false, "on");
  t.num_pins = 5; t.timing_aggregation_mode = mode;
  t.pin_net = torch::tensor({0, 0, 1, 1, 1}, torch::kLong);
  t.flat_inst_arcs_by_level = torch::tensor({{0, 0, 0, 0, 1, 0}, {1, 0, 0, 0, 1, 0}}, torch::kLong);
  t.flat_inst_arcs_by_level_start = torch::tensor({0, 2}, torch::kLong);
  t.endpoint_max_valid_by_pin = torch::ones({5, 2}, torch::kBool);
  data.start_points = torch::tensor({0, 4}, torch::kLong); data.end_points = torch::tensor({1}, torch::kLong);
  data.clock_pins = torch::tensor({2, 3}, torch::kLong);
  auto old = torch::tensor({stale, 42.}, dtype).requires_grad_(true);
  data.input_delays = {old, old};
  data.input_slew = {torch::tensor({stale, 43.}, dtype), torch::tensor({stale, 43.}, dtype)};
  data.clock_slew = {torch::tensor({1., 2.}, dtype), torch::tensor({3., 4.}, dtype)};
  data.endpoint_required = {torch::full({1}, 6, dtype), torch::full({1}, 6, dtype)};
  data.net_arcs = torch::tensor({{0, 1}}, torch::kLong);
  data.net_arcs_start = torch::tensor({0, 1, 1}, torch::kLong); data.net_driver = torch::tensor({0, -1}, torch::kLong);
  ScalarTimingRuntime runtime(t, data);
  auto delay = torch::tensor({0., 1., 0., 0., 0.}, dtype), impulse = torch::zeros({5}, dtype);
  auto cap = torch::tensor({1., 0., 0., 0., 0.}, dtype).requires_grad_(true);
  auto metrics = runtime.forward({delay, delay}, {impulse, impulse}, {cap, cap});
  auto r = torch::tensor({5.5, 6.}, dtype), f = torch::tensor({6.5, 7.}, dtype);
  auto rise = mode == "smooth" ? 2 * torch::logsumexp(r / 2, 0) : r.max();
  auto fall = mode == "smooth" ? 2 * torch::logsumexp(f / 2, 0) : f.max();
  check_close(t.pin_rAAT[0], rise); check_close(t.pin_fAAT[0], fall);
  check_close(torch::stack({t.pin_rAAT[4], t.pin_fAAT[4], t.pin_rtran[4], t.pin_ftran[4]}), torch::tensor({42., 42., 43., 43.}, dtype));
  auto gradients = torch::autograd::grad({metrics.wns + metrics.tns}, {cap, old});
  check_close(gradients[0], torch::tensor({-6., 0., 0., 0., 0.}, dtype));
  check_close(gradients[1], torch::zeros({2}, dtype));
}

void check_driver_bounds() {
  for (int invalid : {-2, 4}) {
    TimingPropagation t;
    auto data = chain(t, torch::kFloat32, false, "on");
    data.net_driver[1] = invalid;
    ScalarTimingRuntime runtime(t, data);
    auto zero = torch::zeros({4});
    bool failed = false;
    try { runtime.forward({zero, zero}, {zero, zero}, {zero, zero}); }
    catch (const c10::Error& error) { failed = std::string(error.what()).find("net2driver_pin_map") != std::string::npos; }
    TORCH_CHECK(failed, "invalid net driver must fail before indexing");
  }
}

void check_snapshot(bool setup) {
  TimingPropagation t;
  auto data = chain(t, torch::kFloat64, true, "on");
  t.start_points = data.start_points;
  t.pin_pred_start = torch::tensor({0, 0, 1, 2, 3}, torch::kLong);
  t.pin_pred_pin = torch::tensor({0, 1, 2}, torch::kLong);
  t.pin_pred_arc_id = torch::tensor({-1, 0, -1}, torch::kLong);
  if (setup) {
    data.clock_pins = torch::tensor({0}, torch::kLong);
    data.clock_slew = {torch::ones({1}, torch::kFloat64), torch::ones({1}, torch::kFloat64)};
    data.constraints = torch::tensor({{0, 3, 0, 0, 1, 1}, {0, 3, 0, 0, 1, 1}}, torch::kLong);
    data.constraint_valid = torch::tensor({{true, false}, {false, true}}, torch::kBool);
  }
  ScalarTimingRuntime runtime(t, data);
  auto delay = torch::tensor({0., 1., 0., 1.}, torch::kFloat64).requires_grad_(true);
  auto impulse = torch::zeros({4}, torch::kFloat64), cap = torch::tensor({0., 0., 1., 0.}, torch::kFloat64);
  t.request_critical_path_snapshot();
  runtime.forward({delay, delay}, {impulse, impulse}, {cap, cap});
  auto snapshot = t.consume_critical_path_snapshot();
  const auto& state = std::get<ScalarTimingSnapshot>(snapshot);
  TORCH_CHECK(!state.packed.requires_grad() && !t.cell_arc_rr_delays.defined());
  TORCH_CHECK(state.arrivals[0].data_ptr() == state.packed.data_ptr());
  if (setup) {
    TORCH_CHECK(torch::equal(state.endpoint_test_ids, torch::tensor({0, 1}, torch::kLong)));
    TORCH_CHECK(std::isinf(state.endpoint_slack[1][0].item<double>()) && std::isinf(state.endpoint_slack[0][1].item<double>()));
  }
  auto paths = t.extract_critical_paths_from_snapshot(snapshot, 0, 0, 1e-9, false);
  TORCH_CHECK(paths.valid_path_count == 2 && paths.invalid_path_count == 0);
  TORCH_CHECK(torch::equal(paths.path_pins, torch::tensor({0, 1, 2, 3, 0, 1, 2, 3}, torch::kLong)));
  t.invalidate_critical_path_topology();
  bool stale = false;
  try { t.extract_critical_paths_from_snapshot(snapshot, 0, 0, 1e-9, false); }
  catch (const c10::Error& error) { stale = std::string(error.what()).find("topology epoch is stale") != std::string::npos; }
  TORCH_CHECK(stale);
}

void check_recovery_snapshot() {
  TimingPropagation t;
  auto data = chain(t, torch::kFloat64, true, "on");
  t.start_points = data.start_points;
  t.pin_pred_start = torch::tensor({0, 0, 1, 2, 3}, torch::kLong);
  t.pin_pred_pin = torch::tensor({0, 1, 2}, torch::kLong);
  t.pin_pred_arc_id = torch::tensor({-1, 0, -1}, torch::kLong);
  data.end_points = torch::tensor({2, 3}, torch::kLong);
  data.endpoint_required = {torch::full({2}, 7., torch::kFloat64), torch::full({2}, 7., torch::kFloat64)};
  data.backend_endpoint_slew = {torch::ones({2}, torch::kFloat64), torch::ones({2}, torch::kFloat64)};
  data.clock_pins = torch::tensor({0}, torch::kLong);
  data.clock_slew = {torch::ones({1}, torch::kFloat64), torch::ones({1}, torch::kFloat64)};
  data.constraints = torch::tensor({{0, 2, 0, 0, 1, 1}}, torch::kLong);
  data.constraint_valid = torch::ones({1, 2}, torch::kBool);
  t.endpoints_timing_check_arcs = torch::tensor({{0, 2, 0, 0, 1, 1, 1}, {0, 3, 0, 0, 1, 1, 3}}, torch::kLong);
  data.check_valid = torch::ones({2, 2}, torch::kBool);
  ScalarTimingRuntime runtime(t, data);
  auto delay = torch::tensor({0., 1., 0., 1.}, torch::kFloat64);
  auto impulse = torch::zeros({4}, torch::kFloat64), cap = torch::tensor({0., 0., 1., 0.}, torch::kFloat64);
  t.request_critical_path_snapshot(); runtime.forward({delay, delay}, {impulse, impulse}, {cap, cap});
  auto snapshot = t.consume_critical_path_snapshot();
  const auto& state = std::get<ScalarTimingSnapshot>(snapshot);
  TORCH_CHECK(torch::equal(state.endpoint_pins, torch::tensor({2}, torch::kInt32)));
  TORCH_CHECK(torch::equal(state.recovery_endpoint_pins, torch::tensor({3}, torch::kInt32)));
  TORCH_CHECK(state.recovery_slack[0][0].item<double>() == -16. && std::isinf(state.recovery_slack[1][0].item<double>()));
  TORCH_CHECK(t.extract_critical_paths_from_snapshot(snapshot, 0, 0, 1e-9, false).valid_path_count == 2);
  TORCH_CHECK(t.extract_critical_paths_from_snapshot(snapshot, 0, 0, 1e-9, true).valid_path_count == 3);
}

}  // namespace

int run() {
  try {
    torch::set_num_threads(2);
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
      for (const std::string native : {"on", "off"}) {
        for (bool fast : {false, true}) for (bool driverless : {false, true}) check_chain(dtype, fast, native, driverless);
        check_clock_local_index(dtype, native);
      }
      check_constraints(dtype, false, "setup_plus_recovery");
      for (const std::string scope : {"setup_only", "setup_plus_recovery"}) check_constraints(dtype, true, scope);
      for (const std::string mode : {"hard", "smooth"}) for (double stale : {99., -100.}) check_stale_clock_seed(dtype, mode, stale);
    }
    check_driver_bounds();
    check_snapshot(false); check_snapshot(true);
    check_recovery_snapshot();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
}  // namespace test_scalar_runtime

// DRV units, validity, rise/fall ownership and Steiner suffix gradients.
namespace test_violations {
namespace {
using ecc_placeopt::ops::TimingPropagation;

void check_slew(torch::ScalarType dtype) {
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  TimingPropagation model;
  model.log_top_violations = model.log_violation_shape_mismatch = false;
  auto rise = torch::tensor({300., 150., 400., 0., 20., 999.}, dtype).requires_grad_(true);
  auto fall = torch::tensor({250., 200., 1000., 0., 20., 999.}, dtype).requires_grad_(true);
  auto limits = torch::tensor({100., 100., inf, 0., nan}, dtype).requires_grad_(true);
  auto mask = torch::ones({5}, torch::kUInt8);
  model.pin_rtran_live = rise; model.pin_ftran_live = fall;
  model.pin_rtran = torch::zeros_like(rise); model.pin_ftran = torch::zeros_like(fall);
  auto value = model.get_total_slew_violation_tensor(mask, limits);
  TORCH_CHECK(std::abs(value.item<double>() - 300.) < 1e-3);
  TORCH_CHECK(std::abs(model.get_total_slew_violation(mask, limits) - 300.) < 1e-3);
  auto grads = torch::autograd::grad({value}, {rise, fall, limits});
  TORCH_CHECK(torch::allclose(grads[0], torch::tensor({1., 0., 0., 0., 0., 0.}, dtype)));
  TORCH_CHECK(torch::allclose(grads[1], torch::tensor({0., 1., 0., 0., 0., 0.}, dtype)));
  TORCH_CHECK(torch::allclose(grads[2], torch::tensor({-1., -1., 0., 0., 0.}, dtype)));
}

void check_cap(torch::ScalarType dtype) {
  TimingPropagation model;
  model.log_top_violations = model.log_violation_shape_mismatch = false;
  auto rise = torch::tensor({.2, .4, .9, .1, 999.}, dtype).requires_grad_(true);
  auto fall = torch::tensor({.3, .2, .7, .1, 999.}, dtype).requires_grad_(true);
  auto limits = torch::tensor({.1, .2, std::numeric_limits<double>::infinity(), -1.}, dtype).requires_grad_(true);
  auto mask = torch::ones({4}, torch::kBool);
  model.pin_net_cap_rise_live = rise; model.pin_net_cap_fall_live = fall;
  auto value = model.get_total_cap_violation_tensor(mask, limits);
  TORCH_CHECK(std::abs(value.item<double>() - 400.) < 1e-3);
  TORCH_CHECK(std::abs(model.get_total_cap_violation(mask, limits) - 400.) < 1e-3);
  auto grads = torch::autograd::grad({value}, {rise, fall, limits});
  TORCH_CHECK(torch::equal(grads[0], torch::tensor({0., 1000., 0., 0., 0.}, dtype)));
  TORCH_CHECK(torch::equal(grads[1], torch::tensor({1000., 0., 0., 0., 0.}, dtype)));
  TORCH_CHECK(torch::equal(grads[2], torch::tensor({-1000., -1000., 0., 0.}, dtype)));
  auto r = torch::tensor({.3}, dtype).requires_grad_(true), f = r.detach().clone().requires_grad_(true);
  model.pin_net_cap_rise_live = r; model.pin_net_cap_fall_live = f;
  auto tied = model.get_total_cap_violation_tensor(torch::ones({1}, torch::kBool), torch::tensor({.1}, dtype));
  auto ties = torch::autograd::grad({tied}, {r, f});
  TORCH_CHECK(torch::equal(torch::stack(ties), torch::full({2, 1}, 500., r.options())));
}

void check_empty_and_virtual() {
  TimingPropagation model;
  model.log_top_violations = model.log_violation_shape_mismatch = false;
  model.pin_rtran = model.pin_ftran = torch::ones({2}, torch::kFloat64).requires_grad_(true);
  model.pin_net_cap_rise = model.pin_net_cap_fall = model.pin_rtran;
  auto mask = torch::ones({2}, torch::kBool), limits = torch::zeros({2}, torch::kFloat64);
  TORCH_CHECK(model.get_total_slew_violation_tensor(mask, limits).item<double>() == 0.);
  TORCH_CHECK(!model.get_total_slew_violation_tensor(mask, limits).requires_grad());
  model.virtual_buffer_drv = {torch::tensor(70., torch::requires_grad()), torch::tensor(4., torch::requires_grad())};
  TORCH_CHECK(model.get_total_slew_violation_tensor(mask, limits).is_same(model.virtual_buffer_drv[0]));
  TORCH_CHECK(model.get_total_cap_violation_tensor(mask, limits).is_same(model.virtual_buffer_drv[1]));
  auto active = torch::full({2}, .5, torch::kFloat64);
  TORCH_CHECK(std::abs(model.get_total_slew_violation(mask, active) - 71.) < 1e-6);
  TORCH_CHECK(std::abs(model.get_total_cap_violation(mask, active) - 1004.) < 1e-3);
  for (bool short_values : {false, true}) {
    bool rejected = false;
    try {
      model.get_total_cap_violation_tensor(torch::ones({short_values ? 3 : 2}, torch::kBool),
                                            torch::ones({3}, torch::kFloat64));
    } catch (const c10::Error&) { rejected = true; }
    TORCH_CHECK(rejected);
  }
}
}  // namespace

int run() {
  try {
    torch::set_num_threads(2);
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) { check_slew(dtype); check_cap(dtype); }
    check_empty_and_virtual();
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
}  // namespace test_violations

namespace test_cell_modeling_timing_owner {
namespace {

using ecc_placeopt::LutTensors;
using ecc_placeopt::PlaceOptConfig;
using ecc_placeopt::ops::CellModeling;
using ecc_placeopt::ops::CellModelingTimingOwner;
using ecc_placeopt::ops::LutsInfo;
using ecc_placeopt::ops::ScalarTimingData;
using ecc_placeopt::ops::ScalarTimingRuntime;
using ecc_placeopt::ops::TimingPropagation;
using ecc_placeopt::ops::TimingLanes;
using ecc_placeopt::ops::TimingPair;
using ecc_placeopt::ops::query_cell_aat_updates;

ecc_placeopt::ArcLutBank tables() {
  LutTensors value;
  value.flat_luts_values = torch::tensor({{10., 13., 12., 15.}, {30., 33., 32., 35.},
                                           {16., 19., 18., 21.}, {36., 39., 38., 41.}});
  value.flat_luts_trans_table = torch::tensor({{0., 1.}, {0., 1.}, {0., 1.}, {0., 1.}});
  value.flat_luts_cap_table = value.flat_luts_trans_table;
  value.flat_luts_dim = torch::full({4, 2}, 2, torch::kLong);
  return ecc_placeopt::ArcLutBank{value, value, value, value};
}

ecc_placeopt::ArcLutBank tables_missing_f_delay_row() {
  auto result = tables();
  auto& value = result.f_delay;
  value.flat_luts_values = value.flat_luts_values.slice(0, 0, 1).contiguous();
  value.flat_luts_trans_table = value.flat_luts_trans_table.slice(0, 0, 1).contiguous();
  value.flat_luts_cap_table = value.flat_luts_cap_table.slice(0, 0, 1).contiguous();
  value.flat_luts_dim = value.flat_luts_dim.slice(0, 0, 1).contiguous();
  return result;
}

}  // namespace

int run() {
  try {
    const auto cells = torch::tensor({{0., 0., 1., 0.}, {1., 0., 2., 0.},
                                      {2., 0., 1., 1.}, {3., 0., 2., 1.}});
    const auto arcs = torch::tensor({{0, 1, 0, 0}, {0, 1, 1, 0}, {0, 1, 2, 0}, {0, 1, 3, 0}}, torch::kLong);
    PlaceOptConfig cfg;
    auto model = std::make_shared<CellModeling>(cells, arcs, tables(), cfg);
    CellModelingTimingOwner owner(model,
        torch::tensor({0, 1, 2}, torch::kLong), torch::tensor({0, 0, -1}, torch::kLong),
        torch::tensor({true, true, false}), torch::Tensor(), torch::Tensor(),
        torch::zeros({4}, torch::kLong), true);
    auto result = owner.forward(
        torch::tensor({0, 1, 2}, torch::kLong), torch::full({3}, .25), torch::full({3}, .5),
        torch::zeros({3}, torch::kLong), torch::tensor({0, 3, 2}, torch::kLong),
        torch::tensor({1.5, 1.5, 1.5}), torch::tensor({{.5, .5}, {.5, .5}, {.5, .5}}));
    TORCH_CHECK(torch::equal(result.valid_mask, torch::tensor({true, true, false})), result.valid_mask);
    TORCH_CHECK(torch::allclose(result.values, torch::tensor({25., 25., 0.}), 1e-6, 1e-6), result.values);

    auto profile = owner.profile();
    TORCH_CHECK(profile["enabled"] && profile["calls"] == 1
        && profile["candidate_count"] == 3 && profile["supported_count"] == 2
        && profile["invalid_main_id_count"] == 1, profile.dump());

    // A non-sizeable instance can use a fixed size/VT state when present.
    CellModelingTimingOwner fixed_owner(model,
        torch::tensor({0, 1}, torch::kLong), torch::tensor({0, 0}, torch::kLong),
        torch::tensor({true, false}), torch::tensor({1., 2.}),
        torch::tensor({{1., 0.}, {0., 1.}}), torch::zeros({4}, torch::kLong));
    auto fixed = fixed_owner.forward(
        torch::tensor({0, 1}, torch::kLong), torch::full({2}, .25), torch::full({2}, .5),
        torch::zeros({2}, torch::kLong), torch::tensor({0, 0}, torch::kLong),
        torch::tensor({1.5, 1.5}), torch::tensor({{.5, .5}, {.5, .5}}));
    TORCH_CHECK(fixed.valid_mask.all().item<bool>(), fixed.valid_mask);
    TORCH_CHECK(torch::isfinite(fixed.values).all().item<bool>(), fixed.values);

    // Production cell_aat dispatch uses the same owner through the native
    // query boundary.  Keep a one-edge synthetic chain here so the test does
    // not only validate the standalone owner contract.
    TimingPropagation timing;
    timing.cell_modeling_timing_owner = std::make_shared<CellModelingTimingOwner>(
        model, torch::tensor({0, 1, 2}, torch::kLong), torch::tensor({0, 0, -1}, torch::kLong),
        torch::tensor({true, true, false}), torch::Tensor(), torch::Tensor(), torch::zeros({4}, torch::kLong));
    auto size_state = torch::tensor({1.5, 1.5, 1.5});
    auto vt_state = torch::tensor({{.5, .5}, {.5, .5}, {.5, .5}});
    timing.surrogate_size_var_getter = [size_state] { return size_state; };
    timing.surrogate_vt_var_getter = [vt_state] { return vt_state; };
    timing.cell_modeling_active = true;
    auto lut = tables().r_delay;
    auto info = LutsInfo(lut.flat_luts_values, lut.flat_luts_trans_table,
                         lut.flat_luts_cap_table, lut.flat_luts_dim);
    timing.arcs_info = {info, info, info, info, info, info};
    const auto one_arc = torch::tensor({{0, 1, 0, 0, 1}}, torch::kLong);
    TimingLanes lanes{torch::zeros({2}), torch::zeros({2}), torch::full({2}, .25), torch::full({2}, .25)};
    TimingPair caps{torch::full({2}, .5), torch::full({2}, .5)};
    auto dispatched = query_cell_aat_updates(timing, one_arc, lanes, caps, true);
    auto direct = timing.cell_modeling_timing_owner->forward(
        torch::tensor({1}, torch::kLong), torch::full({1}, .25), torch::full({1}, .5),
        torch::zeros({1}, torch::kLong), torch::tensor({1}, torch::kLong), size_state, vt_state);
    TORCH_CHECK(direct.valid_mask.item<bool>() && torch::allclose(
        dispatched.select(1, 0).index({0}), direct.values.index({0}), 1e-6, 1e-6),
        dispatched, direct.values);

    // A missing CellModeling dataset row must be reported as unsupported so
    // the production query boundary keeps the Liberty value.  The model
    // itself returns zero for an absent piecewise row; accepting that zero
    // would silently change clk/cell timing.
    auto missing_tables = tables_missing_f_delay_row();
    auto missing_model = std::make_shared<CellModeling>(cells, arcs, missing_tables, cfg);
    CellModelingTimingOwner missing_owner(missing_model,
        torch::tensor({0, 1, 2}, torch::kLong), torch::tensor({0, 0, 1}, torch::kLong),
        torch::tensor({true, true, true}), torch::Tensor(), torch::Tensor(), torch::zeros({4}, torch::kLong));
    auto missing = missing_owner.forward(
        torch::tensor({0, 2}, torch::kLong), torch::full({2}, .25), torch::full({2}, .5),
        torch::zeros({2}, torch::kLong), torch::zeros({2}, torch::kLong),
        torch::tensor({1.5, 1.5, 1.5}), torch::tensor({{.5, .5}, {.5, .5}, {.5, .5}}));
    TORCH_CHECK(torch::equal(missing.valid_mask, torch::tensor({true, false})), missing.valid_mask);
    TimingPropagation fallback_timing;
    fallback_timing.cell_modeling_timing_owner = std::make_shared<CellModelingTimingOwner>(
        missing_model, torch::tensor({0, 1, 2}, torch::kLong), torch::tensor({0, 0, 1}, torch::kLong),
        torch::tensor({true, true, true}), torch::Tensor(), torch::Tensor(), torch::zeros({4}, torch::kLong));
    fallback_timing.surrogate_size_var_getter = [] { return torch::tensor({1.5, 1.5, 1.5}); };
    fallback_timing.surrogate_vt_var_getter = [] { return torch::tensor({{.5, .5}, {.5, .5}, {.5, .5}}); };
    fallback_timing.cell_modeling_active = true;
    auto fdelay = missing_tables.f_delay;
    auto fdelay_info = LutsInfo(fdelay.flat_luts_values, fdelay.flat_luts_trans_table,
                                fdelay.flat_luts_cap_table, fdelay.flat_luts_dim);
    auto all_info = LutsInfo(tables().r_delay.flat_luts_values,
                             tables().r_delay.flat_luts_trans_table,
                             tables().r_delay.flat_luts_cap_table,
                             tables().r_delay.flat_luts_dim);
    fallback_timing.arcs_info = {fdelay_info, all_info, all_info, all_info, all_info, all_info};
    auto unsupported_arc = torch::tensor({{0, 2, 2, 0, 1}}, torch::kLong);
    auto fallback_lanes = TimingLanes{torch::zeros({3}), torch::zeros({3}), torch::full({3}, .25), torch::full({3}, .25)};
    auto fallback_caps = TimingPair{torch::full({3}, .5), torch::full({3}, .5)};
    auto fallback_updates = query_cell_aat_updates(fallback_timing, unsupported_arc, fallback_lanes, fallback_caps, true);
    auto expected_fallback = fallback_timing.lut_entry_vectorized(
        torch::tensor({2}, torch::kLong), torch::tensor({.25}), torch::tensor({.5}),
        torch::tensor({0}, torch::kLong), fdelay_info);
    TORCH_CHECK(torch::allclose(fallback_updates.select(1, 1), expected_fallback, 1e-6, 1e-6),
        fallback_updates, expected_fallback);

    // Scalar clk2q uses the same owner only for explicit surrogate_only;
    // mixed/auto keeps the accurate LUT clock path.
    TimingPropagation scalar_timing;
    scalar_timing.num_pins = 2;
    scalar_timing.dtype = torch::kFloat32;
    scalar_timing.timing_aggregation_mode = "hard";
    scalar_timing.timing_aggregation_tau_ps = 2.;
    scalar_timing.pin_net = torch::tensor({0, 1}, torch::kLong);
    scalar_timing.flat_inst_arcs_by_level = torch::tensor({{0, 1, 0, 0, 1, 1}}, torch::kLong);
    scalar_timing.flat_inst_arcs_by_level_start = torch::tensor({0, 1}, torch::kLong);
    scalar_timing.endpoints_timing_check_arcs = torch::empty({0, 7}, torch::kLong);
    scalar_timing.endpoint_max_valid_by_pin = torch::ones({2, 2}, torch::kBool);
    auto scalar_lut = tables().r_delay;
    auto scalar_info = LutsInfo(scalar_lut.flat_luts_values, scalar_lut.flat_luts_trans_table,
                                scalar_lut.flat_luts_cap_table, scalar_lut.flat_luts_dim);
    scalar_timing.arcs_info = {scalar_info, scalar_info, scalar_info, scalar_info, scalar_info, scalar_info};
    auto scalar_model = std::make_shared<CellModeling>(cells, arcs, tables(), cfg);
    auto scalar_owner = std::make_shared<CellModelingTimingOwner>(scalar_model,
        torch::tensor({0, 1}, torch::kLong), torch::tensor({0, 0}, torch::kLong),
        torch::tensor({true, true}), torch::Tensor(), torch::Tensor(), torch::zeros({4}, torch::kLong));
    scalar_timing.cell_modeling_timing_owner = scalar_owner;
    auto scalar_size = torch::tensor({1.5, 1.5}).requires_grad_(true);
    auto scalar_vt = torch::tensor({{.5, .5}, {.5, .5}}).requires_grad_(true);
    scalar_timing.surrogate_size_var_getter = [scalar_size] { return scalar_size; };
    scalar_timing.surrogate_vt_var_getter = [scalar_vt] { return scalar_vt; };
    scalar_timing.cell_modeling_active = true;
    scalar_timing.clk2q_cell_modeling_active = true;
    ScalarTimingData scalar_data;
    scalar_data.start_points = torch::tensor({0}, torch::kLong);
    scalar_data.end_points = torch::tensor({1}, torch::kLong);
    scalar_data.clock_pins = torch::tensor({0}, torch::kLong);
    scalar_data.input_delays = {torch::zeros({1}), torch::zeros({1})};
    scalar_data.input_slew = {torch::zeros({1}), torch::zeros({1})};
    scalar_data.clock_slew = {torch::full({1}, .25), torch::full({1}, .25)};
    scalar_data.endpoint_required = {torch::zeros({1}), torch::zeros({1})};
    scalar_data.backend_endpoint_slew = {torch::ones({1}), torch::ones({1})};
    scalar_data.net_arcs = torch::empty({0, 2}, torch::kLong);
    scalar_data.net_arcs_start = torch::zeros({3}, torch::kLong);
    scalar_data.net_driver = torch::tensor({0, 1}, torch::kLong);
    scalar_data.constraints = torch::empty({0, 6}, torch::kLong);
    ScalarTimingRuntime scalar_runtime(scalar_timing, scalar_data);
    auto scalar_caps = TimingPair{torch::full({2}, .5), torch::full({2}, .5)};
    auto scalar_zero = TimingPair{torch::zeros({2}), torch::zeros({2})};
    auto surrogate_metrics = scalar_runtime.forward(scalar_zero, scalar_zero, scalar_caps);
    auto surrogate_arrival = scalar_timing.pin_rAAT_live_snapshot.index({1}).item<float>();
    scalar_timing.clk2q_cell_modeling_active = false;
    auto lut_metrics = scalar_runtime.forward(scalar_zero, scalar_zero, scalar_caps);
    auto lut_arrival = scalar_timing.pin_rAAT_live_snapshot.index({1}).item<float>();
    TORCH_CHECK(surrogate_arrival > lut_arrival + 1e-3f, surrogate_arrival, lut_arrival,
        surrogate_metrics.wns, lut_metrics.wns);

    // Setup margin: raw forward metrics stay 0 on positive-slack endpoint, while
    // effective_setup_wns_tns / select_critical_endpoint_timing produce margined deficit + gradient.
    scalar_data.endpoint_required = {torch::full({1}, 50.0), torch::full({1}, 50.0)};
    ScalarTimingRuntime margin_runtime(scalar_timing, scalar_data);
    auto d_in = torch::zeros({2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto m_caps = TimingPair{torch::full({2}, .5), torch::full({2}, .5)};
    auto m_zero = TimingPair{d_in, d_in};
    auto raw_m = margin_runtime.forward(m_zero, TimingPair{torch::zeros({2}), torch::zeros({2})}, m_caps);
    TORCH_CHECK(std::abs(raw_m.wns.item<double>()) < 1e-9 && std::abs(raw_m.tns.item<double>()) < 1e-9,
                "positive-slack raw metrics must stay 0");
    scalar_timing.timing_setup_margin_ps = 100.0;
    auto [eff_wns, eff_tns, _pruning] = scalar_timing.select_critical_endpoint_timing(raw_m.wns, raw_m.tns);
    TORCH_CHECK(eff_wns.item<double>() < -1.0 && eff_tns.item<double>() < -1.0,
                "setup_margin_ps above positive slack must yield negative deficit");
    auto g = torch::autograd::grad({-eff_tns}, {d_in})[0];
    TORCH_CHECK(g.defined() && torch::isfinite(g).all().item<bool>() && g.abs().sum().item<double>() > 0.0,
                "margined setup loss must propagate finite nonzero gradient");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
}  // namespace test_cell_modeling_timing_owner

int main() {
  if (int status = test_scalar_runtime::run()) return status;
  if (int status = test_violations::run()) return status;
  if (int status = test_cell_modeling_timing_owner::run()) return status;
  return 0;
}
