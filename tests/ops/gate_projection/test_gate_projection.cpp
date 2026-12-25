#include <ecc_placeopt/ops/gate_projection/gate_projection.h>

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {
using namespace ecc_placeopt::ops;

GateProjectionData data() {
  GateProjectionData d;
  d.inst_main_id = torch::tensor({0, 1, 0}, torch::kLong);
  d.inst_cell_id = torch::tensor({1, 3, 0}, torch::kLong);
  d.inst_libcell_offset = torch::tensor({1, 0, 0}, torch::kLong);
  d.inst_is_sizeable = torch::tensor({true, false, true}, torch::kBool);
  d.inst_size_lower = torch::tensor({1., 8., 1.});
  d.inst_size_upper = torch::tensor({4., 8., 2.});
  d.inst_vt_mask = torch::tensor({{true, true, true}, {false, true, false}, {true, true, false}}, torch::kBool);
  d.main_id_2_cell_id_start = torch::tensor({0, 3, 5}, torch::kLong);
  d.flat_libcell_info = torch::tensor({
      {10., 0., 1., 0.}, {11., 0., 2., 1.}, {12., 0., 4., 2.},
      {20., 1., 8., 1.}, {21., 1., 16., 2.}});
  d.flat_libcell_leakage = torch::tensor({3., 2., .5, 4., 5.});
  return d;
}

void check_equal(const torch::Tensor& actual, const torch::Tensor& expected, const char* name) {
  TORCH_CHECK(torch::equal(actual, expected), name, " actual=", actual, " expected=", expected);
}

void check_candidates() {
  const auto d = data();
  auto c = enumerate_gate_projection_candidates(d);
  check_equal(c.candidate_cell_ids.index({0}), torch::tensor({0, 1, 2}, torch::kLong), "candidate cells");
  check_equal(c.candidate_legal_mask.index({0}), torch::tensor({true, true, true}, torch::kBool), "candidate legal");
  check_equal(c.candidate_cell_ids.index({1}), torch::tensor({3, -1, -1}, torch::kLong), "fixed candidate");
  TORCH_CHECK(c.candidate_legal_mask.index({1, 0}).item<bool>(), "fixed current cell must be legal");
}

void check_fixed_fallback_and_empty_main_table() {
  auto d = data();
  // The Python vectorized provider treats a negative main id as a fixed row,
  // even when the row is marked sizeable.  This is used for unmapped/fixed
  // instances and must not be rejected as an invalid family id.
  d.inst_main_id = torch::tensor({-1}, torch::kLong);
  d.inst_cell_id = torch::tensor({2}, torch::kLong);
  d.inst_libcell_offset = torch::tensor({2}, torch::kLong);
  d.inst_is_sizeable = torch::tensor({true}, torch::kBool);
  d.inst_size_lower = torch::tensor({1.});
  d.inst_size_upper = torch::tensor({4.});
  d.inst_vt_mask = torch::tensor({{true, true, true}}, torch::kBool);
  auto c = enumerate_gate_projection_candidates(d);
  check_equal(c.candidate_cell_ids, torch::tensor({{2}}, torch::kLong), "negative main fixed fallback");
  check_equal(c.candidate_mask, torch::tensor({{true}}, torch::kBool), "negative main candidate mask");
  check_equal(c.candidate_legal_mask, torch::tensor({{true}}, torch::kBool), "negative main legal mask");

  // With no sizeable families, the boundary table can contain only its empty
  // sentinel.  Fixed rows still need to enumerate their current cell.
  d.inst_main_id = torch::tensor({-1}, torch::kLong);
  d.inst_cell_id = torch::tensor({0}, torch::kLong);
  d.inst_libcell_offset = torch::tensor({0}, torch::kLong);
  d.inst_is_sizeable = torch::tensor({false}, torch::kBool);
  d.main_id_2_cell_id_start = torch::tensor({0}, torch::kLong);
  d.flat_libcell_info = torch::tensor({{10., 0., 1., 0.}});
  d.flat_libcell_leakage = torch::tensor({3.});
  d.inst_vt_mask = torch::empty({1, 0}, torch::kBool);
  c = enumerate_gate_projection_candidates(d);
  check_equal(c.candidate_cell_ids, torch::tensor({{0}}, torch::kLong), "empty main fixed candidate");
  check_equal(c.candidate_legal_mask, torch::tensor({{true}}, torch::kBool), "empty main fixed legal");
}

void check_invalid_vt() {
  auto d = data();
  d.flat_libcell_info.index_put_({2, 3}, 9.0);
  bool failed = false;
  try {
    (void)enumerate_gate_projection_candidates(d, torch::tensor({0}, torch::kLong));
  } catch (const c10::Error&) {
    failed = true;
  }
  TORCH_CHECK(failed, "candidate VT index beyond vt_mask width must fail");
}

void check_resolvers() {
  const auto d = data();
  auto size = torch::tensor({2.2, 7.8, 1.1});
  auto vt = torch::tensor({{.05, .9, .05}, {0., 1., 0.}, {.9, .1, 0.}});
  auto nearest = project_gate_projection(d, size, vt, {}, "nearest_size_round");
  check_equal(nearest.projected_cell_ids, torch::tensor({1, 3, 0}, torch::kLong), "nearest cells");
  check_equal(nearest.projected_offsets, torch::tensor({1, 0, 0}, torch::kLong), "nearest offsets");
  auto stable = project_gate_projection(d, size, vt, torch::tensor({0}, torch::kLong), "stable_current_cell");
  check_equal(stable.projected_cell_ids, torch::tensor({1}, torch::kLong), "stable current");
  auto argmin = project_gate_projection(d, size, vt, torch::tensor({0}, torch::kLong), "argmin");
  check_equal(argmin.projected_cell_ids, torch::tensor({1}, torch::kLong), "argmin cells");
  TORCH_CHECK(std::abs(nearest.projected_leakages[0].item<double>() - 2.) < 1e-7,
              "leakage gather mismatch");
}

void check_context_and_artifacts() {
  const auto d = data();
  auto size = torch::tensor({2.2, 7.8, 1.1});
  auto vt = torch::tensor({{.05, .9, .05}, {0., 1., 0.}, {.9, .1, 0.}});

  GateProjectionScoringContext context;
  context.candidate_terms["timing_penalty"] = torch::zeros({3, 3});
  context.candidate_terms["timing_penalty"].index_put_({0, 1}, 100.0);
  context.term_weights["timing_penalty"] = 1.0;
  context.metadata["context_kind"] = "synthetic_timing";
  auto timing = project_gate_projection(d, size, vt, {}, "argmin", 1.0, 1.0, 1e-3, 1e-9, &context);
  TORCH_CHECK(timing.score_terms.count("timing_penalty") == 1,
              "timing-aware context term was not retained");
  TORCH_CHECK(timing.projected_cell_ids.index({0}).item<int64_t>() == 0,
              "timing context did not affect argmin projection");

  auto artifact = build_gate_projection_artifact(d, timing, &context);
  TORCH_CHECK(artifact.records.size() == 3, "projection artifact record count mismatch");
  TORCH_CHECK(std::find(artifact.summary["score_term_names"].begin(),
                        artifact.summary["score_term_names"].end(), "timing_penalty")
                  != artifact.summary["score_term_names"].end(),
              "projection artifact omitted timing term");
  TORCH_CHECK(artifact.summary["metadata"]["context_kind"] == "synthetic_timing",
              "projection artifact omitted context metadata");
  TORCH_CHECK(artifact.summary["objective_terms"].contains("timing_penalty"),
              "projection artifact omitted objective term summary");

  GateProjectionPinOffsetData pin_data;
  pin_data.pin_offset_x = torch::zeros({4});
  pin_data.pin_offset_y = torch::zeros({4});
  pin_data.flat_node2pin_map = torch::tensor({0, 1, 2, 3}, torch::kLong);
  pin_data.flat_node2pin_start_map = torch::tensor({0, 2, 3, 4}, torch::kLong);
  pin_data.pin_2_libpin_offset = torch::tensor({0, 1, 0, 0}, torch::kLong);
  pin_data.cell_id_2_libpin_id_start = torch::tensor({0, 1, 2, 3, 4, 5}, torch::kLong);
  pin_data.flat_lib_pin_offset_x = torch::tensor({10., 11., 12., 13., 14.});
  pin_data.flat_lib_pin_offset_y = torch::tensor({20., 21., 22., 23., 24.});
  auto pin_artifact = build_gate_projection_pin_offset_artifact(d, timing, pin_data);
  TORCH_CHECK(pin_artifact.records.size() == 4, "pin-offset artifact record count mismatch");
  TORCH_CHECK(pin_artifact.summary["num_pins_with_projected_offset"] == 4,
              "pin-offset artifact projected count mismatch");
  TORCH_CHECK(pin_artifact.summary["num_changed_pin_offsets"] == 4,
              "pin-offset artifact changed count mismatch");
  auto artifact_with_pin = build_gate_projection_artifact(d, timing, &context, &pin_artifact);
  TORCH_CHECK(artifact_with_pin.summary.contains("pin_offset_consistency"),
              "projection artifact omitted pin-offset summary");
}

void check_nonzero_pin_overflow_aggregation() {
  const auto ids = torch::tensor({0, 1}, torch::kLong);
  const auto rise = torch::tensor({180., 110., 118.});
  const auto fall = torch::tensor({150., 90., 105.});
  const auto node = torch::tensor({0, 0, 1}, torch::kLong);
  const auto slew = aggregate_pin_violation_per_instance(
      rise, fall, torch::tensor({true, true, true}), torch::tensor({100., 100., 120.}), node, ids, 2);
  check_equal(slew, torch::tensor({1., 0.}), "nonzero slew overflow aggregation");

  const auto cap = aggregate_pin_violation_per_instance(
      torch::tensor({.020, .090, .030}), torch::tensor({.018, .080, .020}),
      torch::tensor({false, true, false}), torch::tensor({.050, .050, .060}), node, ids, 2);
  check_equal(cap, torch::tensor({1., 0.}), "nonzero cap overflow aggregation");
}

void check_invalid_main() {
  auto d = data();
  d.inst_main_id = torch::tensor({99}, torch::kLong);
  d.inst_cell_id = torch::tensor({0}, torch::kLong);
  d.inst_libcell_offset = torch::tensor({0}, torch::kLong);
  d.inst_is_sizeable = torch::tensor({true}, torch::kBool);
  d.inst_size_lower = torch::tensor({1.});
  d.inst_size_upper = torch::tensor({2.});
  d.inst_vt_mask = torch::tensor({{true, true}}, torch::kBool);
  bool failed = false;
  try { (void)enumerate_gate_projection_candidates(d); }
  catch (const c10::Error&) { failed = true; }
  TORCH_CHECK(failed, "invalid sizeable main id must fail");
}
}  // namespace

int main() {
  try {
    torch::set_num_threads(2);
    check_candidates();
    check_fixed_fallback_and_empty_main_table();
    check_invalid_vt();
    check_resolvers();
    check_context_and_artifacts();
    check_nonzero_pin_overflow_aggregation();
    check_invalid_main();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
