// ops/timing_propagation/discrete_actions.py: DiscreteActionContext
// (validate, action_scores, apply_drive_load), _drive_load_tables and
// build_discrete_action_context (discrete_actions.py:1-446).

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/ops/timing_propagation/discrete_actions.h>

#include <stdexcept>

namespace ecc_placeopt::ops {

namespace {

ActionArcTable on_device(ActionArcTable table, torch::Device device) {
  for (auto* tensor : {&table.target_arc_ids, &table.target_senses, &table.valid_arcs,
                      &table.inst_ids, &table.target_cell_ids, &table.valid_instances})
    *tensor = tensor->to(device);
  return table;
}

/// _drive_load_tables: per input pin cap delta for each of the four actions.
std::pair<torch::Tensor, torch::Tensor> drive_load_tables(const PlaceDataCollection& data, const ActionArcTable& table,
                                                          torch::Device device, torch::ScalarType dtype) {
  auto nodes = data.conn.pin2node_map.to(device, torch::kLong);
  auto current = data.sizing.inst_cell_id.to(device, torch::kLong);
  auto safe_inst = nodes.clamp(0, current.numel() - 1);
  auto targets = table.target_cell_ids.to(device).index({safe_inst}).to(torch::kLong);
  auto starts = data.sizing.cell_id_2_libpin_id_start.to(device, torch::kLong);
  auto offsets = data.sizing.pin_2_libpin_offset.to(device, torch::kLong);
  auto cells = current.index({safe_inst});
  auto safe_cells = cells.clamp(0, starts.numel() - 2);
  auto safe_targets = targets.clamp(0, starts.numel() - 2);
  auto target_pins = starts.index({safe_targets}) + offsets.unsqueeze(1);
  auto current_pins = (starts.index({safe_cells}) + offsets).unsqueeze(1);
  auto valid_pin = (nodes >= 0) & (nodes < current.numel()) & (offsets >= 0);
  valid_pin &= (cells >= 0) & (cells + 1 < starts.numel());
  valid_pin &= current_pins.select(1, 0) < starts.index({safe_cells + 1});
  auto valid = table.valid_instances.to(device).index({safe_inst}) & valid_pin.unsqueeze(1);
  valid &= (targets >= 0) & (targets + 1 < starts.numel());
  valid &= target_pins < starts.index({safe_targets + 1});
  auto one = [&](const torch::Tensor& pin_table) {
    const int64_t max_pin = std::max<int64_t>(pin_table.numel() - 1, 0);
    auto in_bounds = (target_pins >= 0) & (target_pins <= max_pin) & (current_pins >= 0) & (current_pins <= max_pin);
    auto target = pin_table.index({target_pins.clamp(0, max_pin)});
    auto cur = pin_table.index({current_pins.clamp(0, max_pin)});
    return torch::where(valid & in_bounds, target - cur, torch::zeros_like(target));
  };
  return {one(data.sizing.flat_lib_pin_rcap.to(device, dtype)), one(data.sizing.flat_lib_pin_fcap.to(device, dtype))};
}

}  // namespace

void DiscreteActionContext::validate(torch::Device device, torch::ScalarType dtype) const {
  TORCH_CHECK(beta.dim() == 2 && beta.size(1) == 4, "discrete action beta must have shape [N, 4]");
  TORCH_CHECK(beta.device() == device && beta.scalar_type() == dtype, "discrete action beta device/dtype mismatch");
  auto check = [&](const torch::Tensor& value, const char* name, std::optional<torch::ScalarType> expected, bool required) {
    if (!value.defined()) {
      TORCH_CHECK(!required, "discrete action ", name, " is required");
      return;
    }
    TORCH_CHECK(value.device() == device, "discrete action ", name, " device mismatch");
    TORCH_CHECK(!expected || value.scalar_type() == *expected, "discrete action ", name, " dtype mismatch");
  };
  check(valid_instances, "valid_instances", torch::kBool, true);
  check(target_cell_ids, "target_cell_ids", torch::kLong, true);
  check(target_arc_ids, "target_arc_ids", torch::kLong, true);
  check(valid_arcs, "valid_arcs", torch::kBool, true);
  check(target_senses, "target_senses", torch::kLong, true);
  check(inst_ids, "inst_ids", torch::kLong, true);
  check(check_target_arc_ids, "check_target_arc_ids", torch::kLong, false);
  check(check_inst_ids, "check_inst_ids", torch::kLong, false);
  check(constraint_target_arc_ids, "constraint_target_arc_ids", torch::kLong, false);
  check(constraint_inst_ids, "constraint_inst_ids", torch::kLong, false);
  check(current_cell_ids, "current_cell_ids", torch::kLong, false);
  check(drive_load_node, "drive_load_node", torch::kLong, false);
  check(drive_load_pin_net, "drive_load_pin_net", torch::kLong, false);
  check(drive_load_driver_mask, "drive_load_driver_mask", torch::kBool, false);
  check(output_rcap_delta, "output_rcap_delta", dtype, false);
  check(output_fcap_delta, "output_fcap_delta", dtype, false);
  check(drive_load_rcap, "drive_load_rcap", dtype, false);
  check(drive_load_fcap, "drive_load_fcap", dtype, false);
  TORCH_CHECK(valid_instances.sizes() == beta.sizes(), "valid_instances shape must match beta");
  TORCH_CHECK(target_arc_ids.sizes() == valid_arcs.sizes(), "target_arc_ids shape must match valid_arcs");
  TORCH_CHECK(target_arc_ids.size(0) == inst_ids.numel(), "inst_ids must have one entry per runtime arc");
}

torch::Tensor DiscreteActionContext::action_scores(const torch::Tensor& gradient) const {
  if (!gradient.defined()) return torch::zeros_like(beta);
  auto scores = gradient.detach().to(beta.device(), beta.scalar_type());
  scores = torch::where(valid_instances, scores, torch::zeros_like(scores));
  TORCH_CHECK(torch::isfinite(scores).all().item<bool>(), "lut_action produced a non-finite valid action gradient");
  return scores;
}

std::pair<torch::Tensor, torch::Tensor> DiscreteActionContext::apply_drive_load(const torch::Tensor& cap_rise,
                                                                                const torch::Tensor& cap_fall) const {
  if (!drive_load_rcap.defined()) return {cap_rise, cap_fall};
  auto weights = beta.index_select(0, drive_load_node);
  auto rise = (drive_load_rcap * weights).sum(1);
  auto fall = (drive_load_fcap * weights).sum(1);
  auto net_rise = rise.new_zeros(drive_load_net_count);
  auto net_fall = fall.new_zeros(drive_load_net_count);
  net_rise.index_add_(0, drive_load_pin_net, rise);
  net_fall.index_add_(0, drive_load_pin_net, fall);
  auto pin_rise = net_rise.index_select(0, drive_load_pin_net);
  auto pin_fall = net_fall.index_select(0, drive_load_pin_net);
  pin_rise = torch::where(drive_load_driver_mask, pin_rise, torch::zeros_like(pin_rise));
  pin_fall = torch::where(drive_load_driver_mask, pin_fall, torch::zeros_like(pin_fall));
  const int64_t num_pins = cap_rise.size(0);
  if (pin_rise.size(0) < num_pins) {
    auto pad = pin_rise.new_zeros(num_pins - pin_rise.size(0));
    pin_rise = torch::cat({pin_rise, pad});
    pin_fall = torch::cat({pin_fall, pad.to(pin_fall.scalar_type())});
  } else if (pin_rise.size(0) > num_pins) {
    pin_rise = pin_rise.slice(0, 0, num_pins);
    pin_fall = pin_fall.slice(0, 0, num_pins);
  }
  return {cap_rise + pin_rise.to(cap_rise.scalar_type()), cap_fall + pin_fall.to(cap_fall.scalar_type())};
}

std::pair<torch::Tensor, torch::Tensor> DiscreteActionContext::maybe_apply_drive_load(const torch::Tensor& cap_rise,
                                                                                      const torch::Tensor& cap_fall) const {
  if (rc_includes_action_cap) return {cap_rise, cap_fall};
  return apply_drive_load(cap_rise, cap_fall);
}

std::shared_ptr<DiscreteActionContext> build_discrete_action_context(
    const PlaceDataCollection& data, const QuadCandidateTable& candidates, const std::vector<std::string>& pin_names,
    torch::Device device, torch::ScalarType dtype, bool requires_grad, bool drive_load_feedback, DiscreteActionCache* cache) {
  std::vector<TensorIdentity> tensor_keys;
  tensor_keys.reserve(17);
  for (const auto* t : {&data.timing.flat_inst_arcs_by_level, &data.sizing.inst_cell_id, &data.sizing.inst_is_sizeable,
                        &data.sizing.inst_vt_mask, &data.sizing.flat_lib_pin_rcap, &data.sizing.flat_lib_pin_fcap,
                        &data.sizing.cell_id_2_arc_id_start, &data.sizing.flat_libarc_info,
                        &data.timing.flat_libarc_check_types, &data.sizing.cell_id_2_libpin_id_start,
                        &data.sizing.pin_2_libpin_offset, &data.conn.pin2node_map, &data.conn.pin2net_map,
                        &data.timing.net2driver_pin_map, &data.timing.endpoints_timing_check_arcs,
                        &data.timing.endpoints_constraint_arcs, &candidates.target_cell_ids}) {
    tensor_keys.push_back(TensorIdentity::capture(*t));
  }
  std::vector<int64_t> key{
      static_cast<int64_t>(std::hash<std::string>{}([&] {
        std::string joined;
        for (const auto& name : pin_names) joined += name + '\0';
        return joined;
      }())),
      static_cast<int64_t>(device.type()), static_cast<int64_t>(device.index()), static_cast<int64_t>(dtype),
      drive_load_feedback};
  DiscreteActionCache local;
  DiscreteActionCache& c = cache ? *cache : local;
  const bool hit = c.table && c.key == key && c.tensor_keys == tensor_keys;
  if (!hit) {
    c.tensor_keys = std::move(tensor_keys);
    c.key = key;
    c.table = on_device(build_action_arc_table(data, candidates, pin_names, c.arc_cache), device);
    c.endpoint_tables.clear();
    for (const auto& [kind, tensor] : std::initializer_list<std::pair<const char*, const torch::Tensor*>>{
             {"check", &data.timing.endpoints_timing_check_arcs},
             {"constraint", &data.timing.endpoints_constraint_arcs}}) {
      if (!tensor->defined() || !tensor->numel()) continue;
      auto endpoint = on_device(build_action_arc_table(data, candidates, pin_names, c.arc_cache, *tensor), device);
      auto has_checks = torch::zeros({c.table->valid_instances.size(0)}, torch::TensorOptions().dtype(torch::kBool).device(device));
      auto owners = endpoint.inst_ids;
      has_checks.index_put_({owners.index({owners >= 0})}, true);
      c.table->valid_instances.logical_and_(~has_checks.unsqueeze(1) | endpoint.valid_instances);
      c.endpoint_tables[kind] = std::move(endpoint);
    }
    c.drive_ready = false;
  }
  const auto& table = *c.table;
  auto context = std::make_shared<DiscreteActionContext>();
  context->beta = torch::zeros({data.sizing.inst_cell_id.numel(), 4}, torch::TensorOptions().dtype(dtype).device(device))
                      .requires_grad_(requires_grad);
  if (drive_load_feedback) {
    if (!c.drive_ready) {
      std::tie(c.drive_rcap, c.drive_fcap) = drive_load_tables(data, table, device, dtype);
      c.drive_node = data.conn.pin2node_map.to(device, torch::kLong);
      c.drive_pin_net = data.conn.pin2net_map.to(device, torch::kLong).clamp_min(0);
      c.drive_net_count = std::max<int64_t>(c.drive_pin_net.max().item<int64_t>() + 1, 1);
      auto driver_of_pin = data.timing.net2driver_pin_map.to(device, torch::kLong).index({c.drive_pin_net});
      c.drive_driver_mask = driver_of_pin == torch::arange(c.drive_pin_net.numel(), driver_of_pin.options());
      c.drive_ready = true;
    }
    context->drive_load_rcap = c.drive_rcap;
    context->drive_load_fcap = c.drive_fcap;
    context->drive_load_node = c.drive_node;
    context->drive_load_pin_net = c.drive_pin_net;
    context->drive_load_net_count = c.drive_net_count;
    context->drive_load_driver_mask = c.drive_driver_mask;
  }
  context->valid_instances = table.valid_instances.clone();
  context->target_cell_ids = table.target_cell_ids;
  context->target_arc_ids = table.target_arc_ids;
  context->target_senses = table.target_senses;
  context->valid_arcs = table.valid_arcs.clone();
  context->inst_ids = table.inst_ids;
  context->current_cell_ids = data.sizing.inst_cell_id.detach().to(device, torch::kLong).clone();
  context->table = table;
  for (const auto& [name, a] : table.actions) {
    context->mapping_actions[name] = {
        {"valid_arc_count", a.valid_arc_count}, {"active_arc_count", a.active_arc_count},
        {"valid_instance_count", a.valid_instance_count}, {"mapped_arc_count", a.mapped_arc_count},
        {"sizeable_instance_count", a.sizeable_instance_count},
        {"arc_valid_rate", a.active_arc_count ? static_cast<double>(a.valid_arc_count) / a.active_arc_count : 0.0},
        {"instance_valid_rate", a.sizeable_instance_count ? static_cast<double>(a.valid_instance_count) / a.sizeable_instance_count : 0.0},
        {"failures", a.failures}};
  }
  if (data.timing.endpoints_timing_check_arcs.defined() && data.timing.endpoints_timing_check_arcs.numel()) {
    context->check_arc_count = data.timing.endpoints_timing_check_arcs.size(0);
  }
  if (data.timing.endpoints_constraint_arcs.defined() && data.timing.endpoints_constraint_arcs.numel()) {
    context->constraint_arc_count = data.timing.endpoints_constraint_arcs.size(0);
  }
  for (const auto& [kind, endpoint] : c.endpoint_tables) {
    if (kind == "check") {
      context->check_target_arc_ids = endpoint.target_arc_ids;
      context->check_inst_ids = endpoint.inst_ids;
    } else {
      context->constraint_target_arc_ids = endpoint.target_arc_ids;
      context->constraint_inst_ids = endpoint.inst_ids;
    }
  }
  context->validate(device, dtype);
  context->cache_hit = hit;
  return context;
}

}  // namespace ecc_placeopt::ops
