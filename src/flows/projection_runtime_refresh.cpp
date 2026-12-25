// flows/projection_runtime_refresh.py and projected_pin_refresh.py:
// materialize the selected frame, then apply its cell/VT and pin geometry.
#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/flows/projection_runtime_refresh.h>

#include <vector>

namespace ecc_placeopt::flows {

ProjectionRuntimeUpdate apply_projected_runtime_refresh(
    const ops::GateProjectionResult& p, const ProjectionRuntimeView& v,
    double cell_padding_x, bool single_side_cell_padding) {
  torch::NoGradGuard no_grad;
  auto ids = p.inst_ids.to(torch::kLong);
  auto legal = p.has_legal_candidate.to(torch::kBool);
  TORCH_CHECK(ids.dim() == 1 && legal.sizes() == ids.sizes(), "projection frame row shape mismatch");
  for (const auto& value : {p.current_cell_ids, p.current_offsets, p.current_vts, p.current_sizes,
                           p.projected_cell_ids, p.projected_offsets, p.projected_vts, p.projected_sizes}) {
    TORCH_CHECK(value.defined() && value.sizes() == ids.sizes(), "projection frame field shape mismatch");
  }
  if (ids.numel()) {
    TORCH_CHECK(ids.min().item<int64_t>() >= 0 && ids.max().item<int64_t>() < v.inst_cell_id.numel(),
                "projection frame instance is outside runtime state");
    const auto sorted = std::get<0>(ids.sort());
    TORCH_CHECK(ids.numel() == 1 || !(sorted.slice(0, 1) == sorted.slice(0, 0, -1)).any().item<bool>(),
                "projection frame contains duplicate instance ids");
    TORCH_CHECK(torch::equal(v.inst_cell_id.index({ids}).to(torch::kLong), p.current_cell_ids.to(torch::kLong))
                    && torch::equal(v.inst_libcell_offset.index({ids}).to(torch::kLong), p.current_offsets.to(torch::kLong)),
                "projection frame does not describe the current runtime masters");
  }
  const auto changed = legal & ((p.current_cell_ids != p.projected_cell_ids)
      | (p.current_offsets != p.projected_offsets) | (p.current_vts != p.projected_vts)
      | ~torch::isclose(p.current_sizes.to(torch::kFloat32), p.projected_sizes.to(torch::kFloat32), 1e-6, 1e-6));
  const auto changed_ids = ids.index({changed});
  const auto cells = p.projected_cell_ids.index({changed}).to(torch::kLong);
  const auto vts = p.projected_vts.index({changed}).to(torch::kLong);
  if (cells.numel()) {
    TORCH_CHECK(cells.min().item<int64_t>() >= 0
                    && cells.max().item<int64_t>() < v.flat_libcell_width.numel()
                    && cells.max().item<int64_t>() < v.flat_libcell_height.numel(),
                "projected cell is outside library geometry");
    TORCH_CHECK(!v.vt_logits.defined() || (vts.min().item<int64_t>() >= 0
                    && vts.max().item<int64_t>() < v.vt_logits.size(1)),
                "projected VT is outside runtime logits");
  }

  // The frame uses absolute library offsets, including pins whose numerical
  // offset is unchanged. Select pins by changed instance, not offset delta.
  auto pin_projection = p;
  pin_projection.has_legal_candidate = changed;
  const auto pin_frame = ops::build_gate_projection_pin_offset_artifact({}, pin_projection, v.pins);
  std::vector<int64_t> pin_ids;
  std::vector<double> pin_x, pin_y;
  for (const auto& row : pin_frame.records) if (row.at("has_projected_pin_offset").get<bool>()) {
    pin_ids.push_back(row.at("pin_id").get<int64_t>());
    pin_x.push_back(row.at("projected_pin_offset_x").get<double>());
    pin_y.push_back(row.at("projected_pin_offset_y").get<double>());
  }
  auto pins = torch::tensor(pin_ids, ids.options());
  auto width = v.flat_libcell_width.index({cells}).to(v.node_size_x.options());
  auto height = v.flat_libcell_height.index({cells}).to(v.node_size_y.options());
  const double total_pad = total_cell_padding_width(cell_padding_x, single_side_cell_padding);
  const double left_pad = left_cell_padding_offset(cell_padding_x, single_side_cell_padding);
  if (total_pad > 0.) width = width + total_pad;
  if (left_pad > 0.) {
    for (auto& px : pin_x) px += left_pad;
  }
  auto projected_logits = v.vt_logits.defined()
      ? torch::zeros({changed_ids.numel(), v.vt_logits.size(1)}, v.vt_logits.options()) : torch::Tensor();
  if (projected_logits.defined()) projected_logits.scatter_(1, vts.unsqueeze(1), 1.);

  Params::Json size_sync = {{"applied", false}, {"reason", "not_real_size"}};
  if (v.real_size.defined()) {
    const auto legal_ids = ids.index({legal});
    const auto sizes = p.projected_sizes.index({legal}).to(v.real_size.options());
    const double gap = legal_ids.numel()
        ? (v.real_size.index({legal_ids}) - sizes).abs().max().item<double>() : 0.;
    v.real_size.index_put_({legal_ids}, sizes);
    size_sync = {{"applied", legal_ids.numel() != 0}, {"reason", "legal_projection"},
                 {"updated_instances", legal_ids.numel()}, {"max_gap_before", gap}};
  }
  if (changed_ids.numel()) {
    v.inst_cell_id.index_put_({changed_ids}, cells.to(v.inst_cell_id.options()));
    v.inst_libcell_offset.index_put_({changed_ids}, p.projected_offsets.index({changed}).to(v.inst_libcell_offset.options()));
    if (v.inst_size_init.defined())
      v.inst_size_init.index_put_({changed_ids}, p.projected_sizes.index({changed}).to(v.inst_size_init.options()));
    if (projected_logits.defined()) v.vt_logits.index_put_({changed_ids}, torch::log(projected_logits.clamp_min(1e-6)));
    v.node_size_x.index_put_({changed_ids}, width);
    v.node_size_y.index_put_({changed_ids}, height);
    v.node_areas.index_put_({changed_ids}, (width * height).to(v.node_areas.options()));
    if (v.original_node_size_x.defined()) v.original_node_size_x.index_put_({changed_ids}, width.to(v.original_node_size_x.options()));
    if (v.original_node_size_y.defined()) v.original_node_size_y.index_put_({changed_ids}, height.to(v.original_node_size_y.options()));
    const auto x = torch::tensor(pin_x, v.pins.pin_offset_x.options());
    const auto y = torch::tensor(pin_y, v.pins.pin_offset_y.options());
    v.pins.pin_offset_x.index_put_({pins}, x);
    v.pins.pin_offset_y.index_put_({pins}, y);
    if (v.original_pin_offset_x.defined()) v.original_pin_offset_x.index_put_({pins}, x.to(v.original_pin_offset_x.options()));
    if (v.original_pin_offset_y.defined()) v.original_pin_offset_y.index_put_({pins}, y.to(v.original_pin_offset_y.options()));
  }
  return {changed_ids, pins, {{"runtime_refresh_applied", changed_ids.numel() != 0},
      {"num_candidate_instances", ids.numel()}, {"num_changed_instances", changed_ids.numel()},
      {"num_runtime_updated_instances", changed_ids.numel()}, {"num_runtime_updated_node_geometries", changed_ids.numel()},
      {"num_runtime_updated_vt_instances", projected_logits.defined() ? changed_ids.numel() : 0},
      {"num_runtime_updated_pins", pins.numel()}, {"runtime_geometry_refresh_applied", changed_ids.numel() != 0},
      {"runtime_pin_offset_consistency_applied", pins.numel() != 0}, {"continuous_size_sync", size_sync}}};
}

}  // namespace ecc_placeopt::flows
