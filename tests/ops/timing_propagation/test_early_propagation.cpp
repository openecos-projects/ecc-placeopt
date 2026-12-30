// CK -> Q -> wire -> BUF -> wire -> D. Independently specified delays and
// live checks exercise min launch identity, slew, gradients and removal scope.

#include <ecc_placeopt/ops/timing_propagation/early_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/flows/hold_timing.h>

#include <iostream>

namespace {
using namespace ecc_placeopt::ops;

LutsInfo tables(torch::ScalarType dtype, double offset, double arc_scale, double slew_scale, double cap_scale) {
  std::vector<double> values;
  for (int arc = 0; arc < 3; ++arc) for (double slew : {0., 10.}) for (double cap : {0., 10.}) {
    values.push_back(offset + arc_scale * arc + slew_scale * slew + cap_scale * cap);
  }
  return LutsInfo(torch::tensor(values, dtype).reshape({3, 4}), torch::tensor({{0., 10.}}, dtype).repeat({3, 1}),
    torch::tensor({{0., 10.}}, dtype).repeat({3, 1}), torch::full({3, 2}, 2, torch::kLong));
}

std::shared_ptr<HoldTimingData> fixture(TimingPropagation& t, torch::ScalarType dtype) {
  t.num_pins = 5; t.dtype = dtype; t.timing_aggregation_mode = "hard"; t.timing_lut_2d_native_op = "on";
  t.flat_inst_arcs_by_level = torch::tensor({{0, 1, 0, 0, 0, 1, 0, 0}, {2, 3, 0, 1, 1, 0, 1, 0}}, torch::kLong);
  t.flat_inst_arcs_by_level_start = torch::tensor({0, 1, 2}, torch::kLong);
  t.pin_net = torch::tensor({0, 0, 0, 1, 1}, torch::kLong);
  t.endpoints_timing_check_arcs = torch::tensor({{0, 4, 0, 2, 1, 1, 2, 2}}, torch::kLong);
  t.arcs_info.r_delay_luts = tables(dtype, 10, 10, 0, 2);
  t.arcs_info.f_delay_luts = tables(dtype, 12, 8, 0, 3);
  t.arcs_info.r_trans_luts = tables(dtype, 2, 0, .5, 1);
  t.arcs_info.f_trans_luts = tables(dtype, 3, 0, .5, 1);
  t.arcs_info.r_check_luts = t.arcs_info.f_check_luts = tables(dtype, 40, 0, 0, .1);
  auto data = std::make_shared<HoldTimingData>();
  data->input_slew = torch::tensor({{2., 3.}}, torch::kFloat64);
  data->check_valid = torch::ones({1, 2}, torch::kBool);
  data->lib_arc_is_latch_data = torch::zeros({3}, torch::kBool);
  HoldContext c{};
  c.start_pin = c.native_start_pin = 1; c.launch_pin = c.capture_pin = 0; c.endpoint_pin = 4;
  c.launch_clock = c.capture_clock = c.path_tag = "clk";
  c.source_type = 2; c.check_type = 2;
  c.data_transition = c.launch_transition = c.capture_transition = c.capture_pin_transition = 1;
  c.arrival_ps = 30; c.required_ps = c.check_time_ps = 40; c.capture_slew_ps = 2;
  data->contexts = {c};
  c.data_transition = -1; data->contexts.push_back(c);
  HoldLaunch seed{};
  seed.start_pin = 1; seed.launch_pin = 0; seed.launch_clock = seed.path_tag = "clk";
  seed.source_type = 2; seed.data_transition = seed.launch_transition = 1;
  seed.slew_ps = seed.launch_slew_ps = 2;
  data->launches = {seed};
  return data;
}

EarlyTimingGraph graph() {
  return {torch::tensor({1}, torch::kLong), torch::tensor({4}, torch::kLong), torch::tensor({0}, torch::kLong),
    torch::tensor({{1, 2}, {3, 4}}, torch::kLong), torch::tensor({0, 1, 2}, torch::kLong)};
}

void check_close(const torch::Tensor& actual, const torch::Tensor& expected) {
  TORCH_CHECK(torch::allclose(actual, expected, 1e-6, 1e-6), "actual: ", actual, " expected: ", expected);
}

void check_chain(torch::ScalarType dtype, bool native) {
  TimingPropagation t;
  auto data = fixture(t, dtype);
  EarlyPropagation early(data, graph(), native);
  auto caps = torch::zeros({5}, dtype).requires_grad_(true);
  auto delays = torch::zeros({5}, dtype).requires_grad_(true);
  auto impulses = torch::zeros({5}, dtype).requires_grad_(true);
  auto result = early.forward(t, {delays, delays}, {impulses, impulses}, {caps, caps});
  check_close(result.context_slack, torch::tensor({-10.35, -8.5}, dtype));
  check_close(torch::stack({result.hold_wns, result.hold_tns, result.hold_worst}), torch::full({3}, -10.35, dtype));
  TORCH_CHECK(result.hold_violations.item<int64_t>() == 1 && result.removal_violations.item<int64_t>() == 0);
  check_close(torch::stack({result.slews[0][4], result.slews[1][4]}), torch::tensor({3.5, 5.}, dtype));
  auto gradients = torch::autograd::grad({result.hold_tns}, {caps, delays, impulses}, {}, true);
  check_close(gradients[0], torch::tensor({0., 1.95, 0., 1.9, 0.}, dtype));
  check_close(gradients[1], torch::tensor({0., 0., 1., 0., 1.}, dtype));
  check_close(gradients[2], torch::tensor({0., 0., -1./120, 0., -1./70}, dtype));
  auto zero = caps.sum() * 0;
  std::optional<TimingEvaluation> evaluation = TimingEvaluation{7, {zero, zero, zero, 0}, "hard", std::make_shared<EarlyTimingResult>(result), {}};
  ecc_placeopt::flows::HoldObjective objective{.5, .25, 5.};
  check_close(objective.loss(evaluation), torch::tensor(11.5125, dtype));
  ecc_placeopt::flows::HoldObjective passive{0, 0, 0};
  auto passive_loss = passive.loss(evaluation);
  TORCH_CHECK(!passive_loss.requires_grad() && passive_loss.item<double>() == 0);
  bool missing = false;
  try { passive.loss(std::nullopt); } catch (const c10::Error&) { missing = true; }
  TORCH_CHECK(missing, "passive hold reports also require the current evaluation");
  auto report = evaluation->hold_report();
  TORCH_CHECK(report["generation"] == 7 && report["qualified_endpoint_count"] == 1 && report["context_count"] == 2);
  auto shifted = early.forward(t, {delays, delays}, {impulses, impulses}, {caps + 1, caps + 1});
  // Rise remains critical: +4 ps delay, -0.15 ps check from two live caps.
  check_close(shifted.hold_tns, torch::tensor(-6.5, dtype));
}

void check_domains(torch::ScalarType dtype, bool native) {
  TimingPropagation t;
  auto data = fixture(t, dtype);
  HoldLaunch seed{};
  seed.start_pin = 1; seed.launch_pin = -1; seed.launch_clock = seed.path_tag = "pi";
  seed.source_type = 1; seed.data_transition = seed.launch_transition = 1; seed.arrival_ps = 50; seed.slew_ps = 2;
  data->launches.push_back(seed);
  auto context = data->contexts[0];
  context.launch_clock = context.path_tag = "pi"; context.source_type = 1; context.launch_pin = -1;
  context.check_type = 0; context.required_ps = 80; context.check_time_ps = 0;
  data->contexts.push_back(context);
  EarlyPropagation early(data, graph(), native);
  auto zero = torch::zeros({5}, dtype);
  auto result = early.forward(t, {zero, zero}, {zero, zero}, {zero, zero});
  // The PI's required time must be paired with its own 70 ps arrival.
  check_close(result.context_slack, torch::tensor({-10.3, -8.5, -10.}, dtype));
}

void check_removal(torch::ScalarType dtype) {
  TimingPropagation t;
  auto data = fixture(t, dtype);
  for (auto& c : data->contexts) c.check_type = 4;
  t.endpoints_timing_check_arcs[0][6] = 4;
  EarlyPropagation early(data, graph());
  auto zero = torch::zeros({5}, dtype);
  auto result = early.forward(t, {zero, zero}, {zero, zero}, {zero, zero});
  check_close(result.hold_tns, torch::tensor(0., dtype));
  check_close(result.removal_tns, torch::tensor(-10.35, dtype));
  check_close(result.deficits(5)[1], torch::tensor(0., dtype));
}

void check_latch_slew(torch::ScalarType dtype, bool native) {
  TimingPropagation t;
  auto data = fixture(t, dtype);
  // Cut the faster D->Q arrival while retaining its electrical min slew.
  t.flat_inst_arcs_by_level = torch::cat({t.flat_inst_arcs_by_level, torch::tensor({{2, 3, 0, 2, 1, 0, 2, 0}}, torch::kLong)});
  t.flat_inst_arcs_by_level_start = torch::tensor({0, 1, 3}, torch::kLong);
  t.arcs_info.r_trans_luts = tables(dtype, 2, 5, .5, 1);
  t.arcs_info.f_trans_luts = tables(dtype, 3, 5, .5, 1);
  data->lib_arc_is_latch_data[1] = true;
  EarlyPropagation early(data, graph(), native);
  auto zero = torch::zeros({5}, dtype);
  auto result = early.forward(t, {zero, zero}, {zero, zero}, {zero, zero});
  check_close(result.context_slack, torch::tensor({-.85, -1.}, dtype));
  check_close(torch::stack({result.slews[0][4], result.slews[1][4]}), torch::tensor({8.5, 10.}, dtype));
}

void check_clock_gating_hold(torch::ScalarType dtype, bool native) {
  TimingPropagation t;
  auto data = fixture(t, dtype);
  // Remove all Liberty check rows to verify check_type == 8 never queries Liberty check LUTs.
  t.endpoints_timing_check_arcs = torch::empty({0, 8}, torch::kLong);
  data->check_valid = torch::empty({0, 2}, torch::kBool);
  // Replace contexts with inferred clock-gating hold windows (check_type == 8):
  // required_ps must be used directly (not required_ps - check_time_ps), and live_check = 0.
  data->contexts.resize(1);
  auto& cg = data->contexts[0];
  cg.check_type = kTimingCheckClassClockGatingHold;
  cg.capture_pin = 0;
  cg.check_time_ps = 7.5;          // non-zero nominal margin: must NOT be subtracted from required_ps
  cg.normal_required_ps = 45.0;
  cg.required_ps = 35.0;           // path-delay/multicycle override honored directly
  EarlyPropagation early(data, graph(), native);
  auto caps = torch::zeros({5}, dtype).requires_grad_(true);
  auto delays = torch::zeros({5}, dtype).requires_grad_(true);
  auto impulses = torch::zeros({5}, dtype).requires_grad_(true);
  auto result = early.forward(t, {delays, delays}, {impulses, impulses}, {caps, caps});
  // Arrival on pin 4 (rise) = 10 (CK->Q) + 20 (BUF) = 30.0 ps; required = 35.0 ps -> slack = -5.0 ps.
  check_close(result.context_slack, torch::tensor({-5.0}, dtype));
  check_close(torch::stack({result.hold_wns, result.hold_tns, result.hold_worst}),
              torch::full({3}, -5.0, dtype));
  TORCH_CHECK(result.hold_violations.item<int64_t>() == 1);
  TORCH_CHECK(result.removal_violations.item<int64_t>() == 0);
  // Gradients still flow to data-path caps/delays while capture check LUT has zero sensitivity.
  auto gradients = torch::autograd::grad({result.hold_tns}, {caps, delays}, {}, true);
  check_close(gradients[0], torch::tensor({0., 2., 0., 2., 0.}, dtype));
  check_close(gradients[1], torch::tensor({0., 0., 1., 0., 1.}, dtype));
}

}  // namespace

int main() {
  try {
    torch::set_num_threads(2);
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
      for (bool native : {false, true}) {
        check_chain(dtype, native);
        check_domains(dtype, native);
        check_latch_slew(dtype, native);
        check_clock_gating_hold(dtype, native);
      }
      check_removal(dtype);
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
