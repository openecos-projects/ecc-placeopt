#include <ecc_placeopt/flows/projection_runtime_refresh.h>

#include <iostream>

using namespace ecc_placeopt;

void check_refresh(torch::ScalarType dtype, bool illegal_second, bool single_side) {
  using namespace ecc_placeopt::ops;
  GateProjectionData data;
  data.inst_main_id = torch::zeros({3}, torch::kLong);
  data.inst_cell_id = torch::tensor({2, 0, 2}, torch::kInt32);
  data.inst_libcell_offset = data.inst_cell_id.clone();
  data.inst_is_sizeable = torch::tensor({true, true, false});
  data.inst_size_lower = torch::ones({3}, dtype);
  data.inst_size_upper = torch::full({3}, 3., dtype);
  data.inst_vt_mask = torch::ones({3, 2}, torch::kBool);
  data.main_id_2_cell_id_start = torch::tensor({0, 3}, torch::kInt32);
  data.flat_libcell_info = torch::tensor({{0., 0., 1., 0.}, {1., 0., 3., 0.}, {2., 0., 3., 1.}}, dtype);
  data.flat_libcell_leakage = torch::tensor({3., .1, 15.}, dtype);

  flows::ProjectionRuntimeView view;
  view.inst_cell_id = data.inst_cell_id;
  view.inst_libcell_offset = data.inst_libcell_offset;
  view.inst_size_init = torch::tensor({3., 1., 3.}, dtype);
  view.real_size = torch::tensor({2.999, 2.8, 3.}, dtype);
  view.vt_logits = torch::log(torch::tensor({{1e-6, 1.}, {1., 1e-6}, {1e-6, 1.}}, dtype));
  view.node_size_x = torch::tensor({2.4, 1.4, 2.4}, dtype);
  view.node_size_y = torch::ones({3}, dtype);
  view.node_areas = view.node_size_x.clone();
  view.original_node_size_x = view.node_size_x.clone();
  view.original_node_size_y = view.node_size_y.clone();
  view.flat_libcell_width = torch::tensor({1., 2., 2.}, dtype);
  view.flat_libcell_height = torch::ones({3}, dtype);
  view.pins = {torch::tensor({1.5, 2.5, .1, .2, 1.5, 2.5}, dtype),
      torch::tensor({3.5, 4.5, .3, .4, 3.5, 4.5}, dtype),
      torch::arange(6, torch::kInt32), torch::tensor({0, 2, 4, 6}, torch::kInt32),
      torch::tensor({0, 1, 0, 1, 0, 1}, torch::kInt32), torch::tensor({0, 2, 4, 6}, torch::kInt32),
      torch::tensor({.1, .2, 1., 2., 1.5, 2.5}, dtype),
      torch::tensor({.3, .4, 3., 4., 3.5, 4.5}, dtype)};
  view.original_pin_offset_x = view.pins.pin_offset_x.clone();
  view.original_pin_offset_y = view.pins.pin_offset_y.clone();

  const auto ids = torch::tensor({0, 1}, torch::kLong);
  GateProjectionScoringContext context;
  context.candidate_terms["leakage_penalty"] = data.flat_libcell_leakage.repeat({2, 1}).to(torch::kFloat32);
  context.term_weights["leakage_penalty"] = .1;
  const auto project = [&] {
    return project_gate_projection(data, view.real_size, torch::softmax(view.vt_logits, 1), ids,
        "argmin", 1., 1., 1e-3, 1e-9, &context);
  };
  auto result = project();
  TORCH_CHECK(torch::equal(result.projected_cell_ids, torch::tensor({1, 1}, torch::kLong)),
              "fixture did not exercise VT and size-changing projections");
  if (illegal_second) result.has_legal_candidate[1] = false;
  const double pad = .2;
  const double total_pad = single_side ? pad : 2. * pad;
  const double left_pad = single_side ? 0. : pad;
  const auto update = flows::apply_projected_runtime_refresh(result, view, pad, single_side);
  TORCH_CHECK(update.summary["num_changed_instances"] == (illegal_second ? 1 : 2));
  TORCH_CHECK(torch::equal(view.inst_cell_id, torch::tensor({1, illegal_second ? 0 : 1, 2}, torch::kInt32)));
  TORCH_CHECK(torch::equal(view.inst_libcell_offset, view.inst_cell_id));
  TORCH_CHECK(torch::allclose(view.real_size,
      torch::tensor({3., illegal_second ? 2.8 : 3., 3.}, dtype)));
  TORCH_CHECK(torch::allclose(view.inst_size_init,
      torch::tensor({3., illegal_second ? 1. : 3., 3.}, dtype)));
  TORCH_CHECK(torch::allclose(view.node_size_x,
      torch::tensor({2. + total_pad, illegal_second ? 1.4 : (2. + total_pad), 2.4}, dtype)));
  TORCH_CHECK(torch::equal(view.node_size_x, view.original_node_size_x)
                  && torch::equal(view.node_areas, view.node_size_x));
  TORCH_CHECK(torch::allclose(view.vt_logits[0], torch::log(torch::tensor({1., 1e-6}, dtype))));
  TORCH_CHECK(torch::allclose(view.pins.pin_offset_x,
      torch::tensor({1. + left_pad, 2. + left_pad,
                     illegal_second ? .1 : (1. + left_pad),
                     illegal_second ? .2 : (2. + left_pad), 1.5, 2.5}, dtype)));
  TORCH_CHECK(torch::equal(view.pins.pin_offset_x, view.original_pin_offset_x));
  TORCH_CHECK(torch::equal(update.changed_pin_ids,
      torch::arange(illegal_second ? 2 : 4, torch::kLong)));

  const auto saved_size = view.real_size.clone();
  bool stale_rejected = false;
  try { (void)flows::apply_projected_runtime_refresh(result, view, pad, single_side); }
  catch (const c10::Error&) { stale_rejected = true; }
  TORCH_CHECK(stale_rejected && torch::equal(saved_size, view.real_size), "stale frame changed runtime state");
  if (!illegal_second) {
    const auto unchanged = flows::apply_projected_runtime_refresh(project(), view, pad, single_side);
    TORCH_CHECK(unchanged.changed_inst_ids.numel() == 0 && unchanged.changed_pin_ids.numel() == 0,
                "applying the newly projected current state is not a no-op");
  }
}

int main() {
  try {
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
      for (bool illegal : {false, true}) {
        for (bool single_side : {false, true}) check_refresh(dtype, illegal, single_side);
      }
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
