// ops/placeio_ecc timing schemas: sparse_timing_schema.py, timing_schema.py
// and hold_schema.py.
//
// Native counterpart of sparse_timing_schema.py. In-process immutable owners
// replace Python serialized-object digests; structural validation is retained.

#include <ecc_placeopt/ops/placeio_ecc/timing_schema.h>

#include "PlaceDBTiming.h"

#include <array>
#include <cmath>
#include <set>
#include <sstream>
#include <tuple>
#include <type_traits>

namespace ecc_placeopt::ops {
namespace {
using torch::indexing::Slice;

void require(bool condition, const std::string& message) {
  TORCH_CHECK(condition, "ecc-placeopt sparse timing: ", message);
}

void range(const torch::Tensor& value, int64_t end, const std::string& name, int64_t minimum = 0) {
  require(((value >= minimum) & (value < end)).all().item<bool>(), name + " out of range");
}

template <typename T>
torch::Tensor tensor(const std::vector<T>& values, int columns = 0) {
  auto result = torch::tensor(values, torch::TensorOptions().dtype(c10::CppTypeToScalarType<T>::value));
  return columns ? result.reshape({-1, columns}) : result;
}

template <typename T, size_t N>
torch::Tensor rows(const std::vector<std::array<T, N>>& values) {
  std::vector<T> flat;
  flat.reserve(values.size() * N);
  for (const auto& row : values) flat.insert(flat.end(), row.begin(), row.end());
  return tensor(flat, N).to(torch::kLong);
}
}  // namespace

bool SparseTimingView::set_field_by_name(const std::string& name, torch::Tensor value) {
  if (name == "pin_state_start") { pin_state_start = std::move(value); return true; }
  if (name == "state_pin") { state_pin = std::move(value); return true; }
  if (name == "state_domain") { state_domain = std::move(value); return true; }
  if (name == "state_tag") { state_tag = std::move(value); return true; }
  if (name == "state_launch_tag") { state_launch_tag = std::move(value); return true; }
  if (name == "state_source_type") { state_source_type = std::move(value); return true; }
  if (name == "state_role") { state_role = std::move(value); return true; }
  if (name == "state_level") { state_level = std::move(value); return true; }
  if (name == "state_slew_group") { state_slew_group = std::move(value); return true; }
  if (name == "cell_edges") { cell_edges = std::move(value); return true; }
  if (name == "slew_only_cell_edges") { slew_only_cell_edges = std::move(value); return true; }
  if (name == "net_edges") { net_edges = std::move(value); return true; }
  if (name == "cell_transition_mask") { cell_transition_mask = std::move(value); return true; }
  if (name == "slew_only_cell_transition_mask") { slew_only_cell_transition_mask = std::move(value); return true; }
  if (name == "net_transition_mask") { net_transition_mask = std::move(value); return true; }
  if (name == "check_index") { check_index = std::move(value); return true; }
  if (name == "context_state") { context_state = std::move(value); return true; }
  if (name == "net_threshold_adjustments") { net_threshold_adjustments = std::move(value); return true; }
  if (name == "pin_reference_cap") { pin_reference_cap = std::move(value); return true; }
  if (name == "state_valid") { state_valid = std::move(value); return true; }
  if (name == "state_seed") { state_seed = std::move(value); return true; }
  if (name == "state_reference") { state_reference = std::move(value); return true; }
  if (name == "check_values") { check_values = std::move(value); return true; }
  return false;
}

void SparseTimingView::for_each_named_tensor(const std::function<void(const char*, const torch::Tensor&)>& fn) const {
  fn("pin_state_start", pin_state_start);
  fn("state_pin", state_pin);
  fn("state_domain", state_domain);
  fn("state_tag", state_tag);
  fn("state_launch_tag", state_launch_tag);
  fn("state_source_type", state_source_type);
  fn("state_role", state_role);
  fn("state_level", state_level);
  fn("state_slew_group", state_slew_group);
  fn("cell_edges", cell_edges);
  fn("slew_only_cell_edges", slew_only_cell_edges);
  fn("net_edges", net_edges);
  fn("cell_transition_mask", cell_transition_mask);
  fn("slew_only_cell_transition_mask", slew_only_cell_transition_mask);
  fn("net_transition_mask", net_transition_mask);
  fn("check_index", check_index);
  fn("context_state", context_state);
  fn("net_threshold_adjustments", net_threshold_adjustments);
  fn("pin_reference_cap", pin_reference_cap);
  fn("state_valid", state_valid);
  fn("state_seed", state_seed);
  fn("state_reference", state_reference);
  fn("check_values", check_values);
}

void SparseTimingView::require_supported() const {
  std::ostringstream message;
  for (const auto& item : unsupported) message << item << "; ";
  require(unsupported.empty(), message.str());
}

void SparseTimingView::validate(const SparseTimingBase& b) const {
  require(format_version == 2 || format_version == 3, "unsupported view format");
  auto shape = [](const char* name, const torch::Tensor& value, torch::ScalarType dtype, int columns) {
    require(value.defined(), std::string("missing ") + name);
    require(value.is_cpu() && value.is_contiguous(), std::string(name) + " must be contiguous CPU data");
    require(value.scalar_type() == dtype && value.dim() == (columns ? 2 : 1), std::string("invalid ") + name + " dtype/rank");
    if (columns) require(value.size(1) == columns, std::string("invalid ") + name + " columns");
  };
  shape("pin_state_start", pin_state_start, torch::kLong, 0);
  shape("state_pin", state_pin, torch::kLong, 0);
  shape("state_domain", state_domain, torch::kLong, 0);
  shape("state_tag", state_tag, torch::kLong, 0);
  shape("state_launch_tag", state_launch_tag, torch::kLong, 0);
  shape("state_source_type", state_source_type, torch::kLong, 0);
  shape("state_role", state_role, torch::kLong, 0);
  shape("state_level", state_level, torch::kLong, 0);
  shape("state_slew_group", state_slew_group, torch::kLong, 0);
  shape("cell_edges", cell_edges, torch::kLong, 3);
  shape("slew_only_cell_edges", slew_only_cell_edges, torch::kLong, 3);
  shape("net_edges", net_edges, torch::kLong, 3);
  shape("cell_transition_mask", cell_transition_mask, torch::kLong, 0);
  shape("slew_only_cell_transition_mask", slew_only_cell_transition_mask, torch::kLong, 0);
  shape("net_transition_mask", net_transition_mask, torch::kLong, 0);
  shape("check_index", check_index, torch::kLong, 7);
  shape("context_state", context_state, torch::kLong, 0);

  auto check_other = [&](const char* name, const torch::Tensor& value, torch::ScalarType dtype, int columns) {
    shape(name, value, dtype, columns);
    require(torch::isfinite(value).all().item<bool>(), std::string("nonfinite ") + name);
  };
  check_other("net_threshold_adjustments", net_threshold_adjustments, torch::kFloat64, 4);
  check_other("pin_reference_cap", pin_reference_cap, torch::kFloat64, 2);
  check_other("state_valid", state_valid, torch::kUInt8, 2);
  check_other("state_seed", state_seed, torch::kUInt8, 2);
  check_other("state_reference", state_reference, torch::kFloat64, 4);
  check_other("check_values", check_values, torch::kFloat64, 4);

  for (const auto* names : {&domains, &tags, &launch_tags}) {
    require(std::set<std::string>(names->begin(), names->end()).size() == names->size(), "duplicate domain/tag");
  }
  const auto& pins = state_pin;
  const int64_t states = pins.numel();
  const auto& offsets = pin_state_start;
  require(pin_reference_cap.size(0) == b.num_pins, "pin capacitance rows mismatch");
  require(offsets.numel() == b.num_pins + 1, "pin CSR size mismatch");
  require(offsets[0].item<int64_t>() == 0 && offsets[-1].item<int64_t>() == states &&
          (offsets.slice(0, 1) >= offsets.slice(0, 0, -1)).all().item<bool>(), "invalid pin CSR offsets");
  range(pins, b.num_pins, "state pin");
  auto expected = torch::repeat_interleave(torch::arange(b.num_pins, pins.options()), offsets.diff());
  require(torch::equal(pins, expected), "pin CSR ownership mismatch");
  for (const auto& [name, field] : std::initializer_list<std::pair<const char*, const torch::Tensor*>>{
           {"state_domain", &state_domain}, {"state_tag", &state_tag}, {"state_launch_tag", &state_launch_tag},
           {"state_source_type", &state_source_type}, {"state_role", &state_role}, {"state_level", &state_level},
           {"state_slew_group", &state_slew_group}, {"state_valid", &state_valid}, {"state_seed", &state_seed},
           {"state_reference", &state_reference}}) {
    require(field->size(0) == states, std::string(name) + " row mismatch");
  }
  range(state_domain, domains.size(), "domain");
  range(state_tag, tags.size(), "tag");
  range(state_launch_tag, launch_tags.size(), "launch tag");
  range(state_source_type, 3, "source type", format_version >= 3 ? 0 : 1);
  auto electrical = state_source_type == 0;
  require(!state_valid.index({electrical}).any().item<bool>() &&
          !state_seed.index({electrical}).any().item<bool>(), "electrical-only state has an arrival transition or seed");
  range(state_role, 2, "pin role");
  require((state_level >= 0).all().item<bool>(), "negative state level");
  require((state_slew_group >= 0).all().item<bool>(), "negative slew group");
  require((state_valid <= 1).all().item<bool>() &&
          (state_seed <= state_valid).all().item<bool>(), "invalid state/seed mask");
  auto keys = torch::stack({pins, state_domain, state_tag, state_source_type}, 1).contiguous();
  auto identities = keys.accessor<int64_t, 2>();
  for (int64_t i = 1; i < states; ++i) {
    std::array<int64_t, 4> before{}, after{};
    for (int j = 0; j < 4; ++j) { before[j] = identities[i-1][j]; after[j] = identities[i][j]; }
    require(before < after, before == after ? "duplicate state identity" : "unsorted state identities");
  }
  const auto& adjustment = net_threshold_adjustments;
  require(adjustment.size(0) == net_edges.size(0) &&
          (adjustment.slice(1, 2) > 0).all().item<bool>(), "invalid net threshold adjustments");
  auto cell = b.cell.to(torch::kLong).reshape({-1, 8});
  auto net = b.net.to(torch::kLong).reshape({-1, 2});
  std::set<std::pair<int64_t, int64_t>> net_keys;
  auto net_rows = net.accessor<int64_t, 2>();
  for (int64_t i = 0; i < net.size(0); ++i) net_keys.emplace(net_rows[i][0], net_rows[i][1]);
  struct EdgeSpec { const char* name; const torch::Tensor* edges; const torch::Tensor* masks; bool is_net; bool is_slew_only; };
  for (const auto& spec : {EdgeSpec{"cell_edges", &cell_edges, &cell_transition_mask, false, false},
                           EdgeSpec{"slew_only_cell_edges", &slew_only_cell_edges, &slew_only_cell_transition_mask, false, true},
                           EdgeSpec{"net_edges", &net_edges, &net_transition_mask, true, false}}) {
    const auto& edges = *spec.edges;
    const auto& masks = *spec.masks;
    require(masks.numel() == edges.size(0), std::string(spec.name) + " transition rows mismatch");
    range(masks, 16, std::string(spec.name) + " transition mask", format_version >= 3 && spec.is_net ? 0 : 1);
    range(edges.select(1, 0), spec.is_net ? b.num_pins : cell.size(0), std::string(spec.name) + " base");
    range(edges.slice(1, 1), states, std::string(spec.name) + " state");
    auto src = edges.select(1, 1), dst = edges.select(1, 2), active = masks != 0;
    if (!spec.is_slew_only) {
      for (const auto& [field_name, field] : std::initializer_list<std::pair<const char*, const torch::Tensor*>>{
               {"state_domain", &state_domain}, {"state_source_type", &state_source_type}, {"state_launch_tag", &state_launch_tag}}) {
        require(torch::equal(field->index({src.index({active})}), field->index({dst.index({active})})),
                std::string(spec.name) + " changes " + field_name);
      }
      require(!electrical.index({src.index({active})}).any().item<bool>() &&
              !electrical.index({dst.index({active})}).any().item<bool>(), "electrical-only state transports an arrival");
    }
    for (int input = 0; input < 2; ++input) for (int output = 0; output < 2; ++output) {
      auto used = masks.bitwise_and(1 << (2 * input + output)) != 0;
      auto valid = state_valid.index({src, input}).to(torch::kBool) & state_valid.index({dst, output}).to(torch::kBool);
      require(spec.is_slew_only || ((~used) | valid).all().item<bool>(), std::string(spec.name) + " transition uses an invalid state lane");
    }
    if (spec.is_net) {
      require((masks.bitwise_and(~9) == 0).all().item<bool>(), "net edge changes transition");
      require(torch::equal(edges.select(1, 0), pins.index({dst})), "net base sink mismatch");
      auto sources = pins.index({src}).contiguous(), sinks = pins.index({dst}).contiguous();
      for (int64_t i = 0; i < src.numel(); ++i) require(net_keys.count({sources[i].item<int64_t>(), sinks[i].item<int64_t>()}), "net edge has no base arc");
    } else {
      auto base = cell.index({edges.select(1, 0)});
      auto sense = base.select(1, 4), trigger = base.select(1, 5);
      auto legal = torch::where(sense == 1, 9, torch::where(sense == -1, 6, 15));
      auto triggers = torch::where(trigger == 1, 3, torch::where(trigger == -1, 12, 15));
      require((masks.bitwise_and(~legal.bitwise_and(triggers)) == 0).all().item<bool>(), "cell transition contradicts sense/trigger");
      auto sources = base.select(1, 0).clone();
      auto clocks = edges.select(1, 0) < b.cell_start[1].item<int64_t>();
      sources.index_put_({clocks}, b.clock_pins.to(torch::kLong).index({sources.index({clocks})}));
      require(torch::equal(sources, pins.index({src})) && torch::equal(base.select(1, 1), pins.index({dst})), "cell base/state pin mismatch");
    }
  }
  const auto& checks = check_index;
  range(context_state, states, "context state");
  require(!electrical.index({context_state}).any().item<bool>(), "hold context uses an electrical-only state");
  require(context_state.numel() == (early ? b.hold_context_count : 0), "context rows mismatch");
  require(checks.size(0) == check_values.size(0), "check value rows mismatch");
  range(checks.select(1, 0), states, "check launch state");
  require(!electrical.index({checks.select(1, 0)}).any().item<bool>(), "check uses an electrical-only state");
  range(checks.select(1, 1), domains.size(), "check capture domain");
  range(checks.select(1, 2), b.endpoint_checks.size(0), "endpoint arc", -1);
  range(checks.select(1, 3), 2, "check transition");
  range(checks.select(1, 5), 4, "rule kind");
  range(checks.select(1, 6), 2, "check legal mask");
  require(torch::equal(checks.select(1, 5) == 3, checks.select(1, 6) == 0), "false path legality mismatch");
  require(state_valid.index({checks.select(1, 0), checks.select(1, 3)}).all().item<bool>(), "check uses invalid transition");
  require(torch::isin(pins.index({checks.select(1, 0)}), b.endpoints).all().item<bool>(), "check pin is not an endpoint");
}

std::shared_ptr<const SparseTimingView> read_sparse_timing_view(const python_interface::PlaceDB& g,
                                                               const python_interface::PlaceDBTiming& t, bool early) {
  const auto& raw = early ? t.timing_min_sparse : t.timing_sparse;
  if (!raw.present) return {};
  auto view = std::make_shared<SparseTimingView>();
  view->early = raw.early;
  require(view->early == early, "wrong analysis domain");
  view->domains = raw.domains; view->tags = raw.tags; view->launch_tags = raw.launch_tags; view->unsupported = raw.unsupported;
  require(raw.arrays.size() == 23, "array field mismatch");
  std::set<std::string> seen;
  for (const auto& [name, values] : raw.arrays) {
    require(seen.insert(name).second, "duplicate sparse timing array: " + name);
    auto parsed = std::visit([&](const auto& data) { return tensor(data, values.columns); }, values.values);
    require(view->set_field_by_name(name, std::move(parsed)), "array field mismatch: " + name);
  }
  SparseTimingBase base;
  base.num_pins = g.pin_names.size(); base.hold_context_count = t.hold_contexts.size();
  base.cell = rows(t.flat_inst_arcs_by_level); base.cell_start = tensor(t.flat_inst_arcs_by_level_start).to(torch::kLong);
  base.clock_pins = tensor(t.clock_pins).to(torch::kLong); base.net = rows(t.net_flat_arcs);
  base.endpoints = tensor(t.end_points).to(torch::kLong); base.endpoint_checks = rows(t.endpoints_timing_check_arcs);
  view->validate(base);
  view->require_supported();
  return view;
}

}  // namespace ecc_placeopt::ops

// timing_schema.py: native typed rows remove Python shape/dtype checks;
// qualification reasons, pin domains and endpoint ownership remain checked.
namespace ecc_placeopt::ops {

std::shared_ptr<const SparseTimingView> validate_timing_schema(const python_interface::PlaceDB& g,
    const python_interface::PlaceDBTiming& t) {
  if (t.timing_schema_version == 3) return read_sparse_timing_view(g, t);
  TORCH_CHECK(t.timing_schema_version == 2, "ECC timing requires schema 2, got ", t.timing_schema_version, "; rebuild/reinstall ecc-tools");
  auto qualification = [](const auto& rows, size_t count, const char* name) {
    TORCH_CHECK(rows.size() == count, "ECC timing qualification rows do not align: ", name);
    for (const auto& row : rows) for (int edge = 0; edge < 2; ++edge) {
      const auto reason = row.reason[edge];
      TORCH_CHECK(reason >= 0 && reason <= 6 && row.valid[edge] == (reason == 0),
                  "ECC timing qualification has inconsistent reason codes: ", name);
      TORCH_CHECK(reason != 6, "ECC max timing qualification cannot represent a path-specific constraint: ", name);
    }
  };
  qualification(t.endpoints_max, t.end_points.size(), "endpoints_max");
  qualification(t.endpoints_constraint_max, t.endpoints_constraint_arcs.size(), "endpoints_constraint_max");
  qualification(t.endpoints_timing_check_max, t.endpoints_timing_check_arcs.size(), "endpoints_timing_check_max");
  const int64_t n = g.pin_names.size();
  std::set<int32_t> endpoints;
  std::vector<std::array<bool, 2>> valid(n, {false, false});
  for (size_t i = 0; i < t.end_points.size(); ++i) {
    const auto pin = t.end_points[i];
    TORCH_CHECK(pin >= 0 && pin < n && endpoints.insert(pin).second, "ECC timing endpoint identities are invalid");
    valid[pin] = t.endpoints_max[i].valid;
  }
  auto checks = [&](const auto& arcs, const auto& rows, int64_t sources, const char* name) {
    for (size_t i = 0; i < arcs.size(); ++i) {
      const auto& arc = arcs[i];
      TORCH_CHECK(arc[0] >= 0 && arc[0] < sources && arc[1] >= 0 && arc[1] < n,
                  "ECC timing check identities/index domain are invalid: ", name);
      for (int edge = 0; edge < 2; ++edge) TORCH_CHECK(!rows[i].valid[edge] || valid[arc[1]][edge],
        "ECC timing check qualifies an absent/unconstrained endpoint: ", name);
    }
  };
  checks(t.endpoints_constraint_arcs, t.endpoints_constraint_max, t.clock_pins.size(), "endpoints_constraint_max");
  checks(t.endpoints_timing_check_arcs, t.endpoints_timing_check_max, n, "endpoints_timing_check_max");
  return nullptr;
}

}  // namespace ecc_placeopt::ops

// hold_schema.py: min qualification, real context/seed identities, Liberty
// classes/latch roles and independent cap/load contracts. Native producer types
// replace Python field/dtype checks; semantic validation remains at this boundary.
namespace ecc_placeopt::ops {
namespace {
using python_interface::TimingQualification;

void qualification(const std::vector<TimingQualification>& rows, int64_t count, const char* name,
                   torch::Tensor& valid, torch::Tensor& reason) {
  TORCH_CHECK(static_cast<int64_t>(rows.size()) == count, "ECC min timing qualification rows do not align: ", name);
  valid = torch::empty({count, 2}, torch::kBool);
  reason = torch::empty({count, 2}, torch::kInt32);
  for (int64_t i = 0; i < count; ++i) for (int edge = 0; edge < 2; ++edge) {
    const auto why = rows[i].reason[edge];
    TORCH_CHECK(why >= 0 && why <= 8 && rows[i].valid[edge] == (why == 0),
                "ECC min timing qualification has inconsistent reason codes: ", name);
    TORCH_CHECK(why != 6, "ECC hold analysis cannot represent a path-specific constraint: ", name);
    TORCH_CHECK(why != 7, "ECC hold analysis is missing a real min path state: ", name);
    valid[i][edge] = rows[i].valid[edge]; reason[i][edge] = why;
  }
}

void finite(double value, const char* name) {
  TORCH_CHECK(std::isfinite(value), "ECC hold has a nonfinite ", name);
}

void pin(int64_t id, int64_t count, const char* name, bool missing = false) {
  TORCH_CHECK((missing && id == -1) || (id >= 0 && id < count), "ECC hold ", name, " is outside the design pin domain");
}

torch::Tensor caps(const std::vector<double>& values, size_t count, const char* name) {
  TORCH_CHECK(values.size() == count, "ECC min capacitances do not align: ", name);
  for (auto v : values) TORCH_CHECK(std::isfinite(v) && v >= 0, "ECC min capacitances are malformed: ", name);
  return torch::tensor(values, torch::kFloat64);
}

using LaunchKey = std::tuple<std::string, std::string, int32_t, int32_t>;
template <typename T> LaunchKey launch_key(const T& row) {
  return {row.launch_clock, row.path_tag, row.launch_transition, row.source_type};
}

}  // namespace

std::shared_ptr<const HoldTimingData> read_hold_timing_schema(const python_interface::PlaceDB& geometry,
    const python_interface::PlaceDBTiming& t, std::shared_ptr<const SparseTimingView> sparse_view) {
  validate_timing_schema(geometry, t);
  TORCH_CHECK(t.hold_schema_version == 2, "ECC hold requires hold schema v2; rebuild/reinstall ecc-tools");
  const auto n = geometry.pin_names.size();
  auto data = std::make_shared<HoldTimingData>();
  qualification(t.endpoints_min, t.end_points.size(), "endpoints_min", data->endpoint_valid, data->endpoint_reason);
  qualification(t.endpoints_timing_check_min, t.endpoints_timing_check_arcs.size(), "endpoints_timing_check_min",
                data->check_valid, data->check_reason);
  TORCH_CHECK(t.flat_libarc_check_types.size() == t.flat_libarc_info.size(), "ECC library check-class identities are misaligned");
  TORCH_CHECK(t.flat_libarc_is_latch_data.size() == t.flat_libarc_info.size(), "ECC library latch arc roles are misaligned");
  data->lib_arc_check_types = torch::tensor(t.flat_libarc_check_types, torch::kLong);
  data->lib_arc_is_latch_data = torch::empty({static_cast<int64_t>(t.flat_libarc_is_latch_data.size())}, torch::kBool);
  for (size_t i = 0; i < t.flat_libarc_is_latch_data.size(); ++i) data->lib_arc_is_latch_data[i] = t.flat_libarc_is_latch_data[i];
  auto valid_by_pin = torch::zeros({static_cast<int64_t>(n), 2}, torch::kBool), covered = torch::zeros_like(valid_by_pin);
  for (size_t i = 0; i < t.end_points.size(); ++i) {
    pin(t.end_points[i], n, "endpoint");
    valid_by_pin[t.end_points[i]].copy_(data->endpoint_valid[i]);
  }
  using CheckKey = std::tuple<int32_t, int32_t, int32_t, int>;
  std::set<CheckKey> qualified_checks;
  for (size_t i = 0; i < t.endpoints_timing_check_arcs.size(); ++i) {
    const auto& arc = t.endpoints_timing_check_arcs[i];
    TORCH_CHECK(arc[3] >= 0 && static_cast<size_t>(arc[3]) < t.flat_libarc_check_types.size(),
                "ECC min check references an invalid library arc identity");
    TORCH_CHECK(t.flat_libarc_check_types[arc[3]] == arc[6], "ECC check rows disagree with their library check class");
    pin(arc[1], n, "min check endpoint");
    for (int edge = 0; edge < 2; ++edge) if (t.endpoints_timing_check_min[i].valid[edge]) {
      TORCH_CHECK(valid_by_pin[arc[1]][edge].item<bool>() && (arc[6] == 2 || arc[6] == 4),
                  "ECC min check qualifies an absent endpoint or a max-only check class: row=", i);
      qualified_checks.emplace(arc[0], arc[1], arc[6], edge);
    }
  }
  const std::set<std::string> clocks(t.timing_clock_names.begin(), t.timing_clock_names.end());
  using ContextCheck = std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t>;
  std::set<ContextCheck> context_checks;
  data->contexts = t.hold_contexts;
  for (const auto& c : data->contexts) {
    const bool has_lib_check = hold_context_has_liberty_check(c.check_type);
    pin(c.start_pin, n, "context start_pin"); pin(c.native_start_pin, n, "context native_start_pin");
    pin(c.launch_pin, n, "context launch_pin", c.source_type == 1);
    pin(c.endpoint_pin, n, "context endpoint_pin"); pin(c.capture_pin, n, "context capture_pin", c.check_type == 0);
    TORCH_CHECK((c.source_type == 1 || c.source_type == 2) &&
                (c.check_type == 0 || has_lib_check || c.check_type == kTimingCheckClassClockGatingHold),
                "ECC hold context has an invalid source/check class");
    for (int edge : {c.data_transition, c.launch_transition, c.capture_transition}) {
      TORCH_CHECK(edge == -1 || edge == 1, "ECC hold context has an invalid transition");
    }
    TORCH_CHECK(clocks.count(c.launch_clock) && clocks.count(c.capture_clock), "ECC hold context uses an undeclared launch/capture clock");
    for (double v : {c.arrival_ps, c.required_ps, c.normal_required_ps, c.data_slew_ps, c.launch_time_ps,
                     c.launch_clock_arrival_ps, c.launch_clock_slew_ps, c.capture_edge_ps, c.capture_arrival_ps,
                     c.capture_slew_ps, c.check_time_ps, c.uncertainty_ps, c.cppr_ps}) finite(v, "context time");
    const auto required = c.capture_edge_ps + c.capture_arrival_ps + c.uncertainty_ps - c.cppr_ps + c.check_time_ps;
    // Inferred clock-gating hold windows can carry path-delay/multicycle overrides on
    // required_ps while normal_required_ps preserves the capture/check/uncertainty/CPPR sum.
    const double expected_required =
        (c.check_type == kTimingCheckClassClockGatingHold) ? c.normal_required_ps : c.required_ps;
    TORCH_CHECK(!c.check_type || std::abs(expected_required - required) <= std::max(.01, 1e-9 * std::max(std::abs(expected_required), std::abs(required))),
                "ECC hold required time disagrees with capture/check/uncertainty/CPPR components");
    const int edge = c.data_transition == 1 ? 0 : 1;
    TORCH_CHECK(valid_by_pin[c.endpoint_pin][edge].item<bool>(), "ECC hold context refers to an unqualified endpoint/edge");
    TORCH_CHECK(!has_lib_check || qualified_checks.count({c.capture_pin, c.endpoint_pin, c.check_type, edge}),
                "ECC hold context has no matching qualified min check");
    covered[c.endpoint_pin][edge] = true;
    if (has_lib_check) context_checks.emplace(c.capture_pin, c.endpoint_pin, c.check_type, c.data_transition, c.capture_transition);
  }
  for (size_t i = 0; i < t.end_points.size(); ++i) {
    TORCH_CHECK(torch::equal(covered[t.end_points[i]], data->endpoint_valid[i]),
                "ECC hold contexts do not cover the qualified endpoint/edge domain: endpoint=", t.end_points[i]);
  }
  for (size_t i = 0; i < t.endpoints_timing_check_arcs.size(); ++i) {
    const auto& arc = t.endpoints_timing_check_arcs[i];
    for (int edge = 0; edge < 2; ++edge) if (t.endpoints_timing_check_min[i].valid[edge]) {
      bool matched = false;
      for (int capture : {-1, 1}) if (arc[5] == 0 || arc[5] == capture) {
        matched |= context_checks.count({arc[0], arc[1], arc[6], edge == 0 ? 1 : -1, capture}) != 0;
      }
      TORCH_CHECK(matched, "qualified min check group has no matching capture context");
    }
  }
  data->launches = t.hold_launches;
  std::set<LaunchKey> launch_keys;
  for (const auto& s : data->launches) {
    TORCH_CHECK((s.source_type == 1 || s.source_type == 2) && (s.launch_transition == -1 || s.launch_transition == 1),
                "ECC hold launch has an invalid source/clock edge");
    TORCH_CHECK((s.data_transition == -1 || s.data_transition == 1) && clocks.count(s.launch_clock),
                "ECC hold launch has an invalid data edge/clock");
    pin(s.start_pin, n, "launch start_pin"); pin(s.launch_pin, n, "launch launch_pin", s.source_type == 1);
    for (double v : {s.arrival_ps, s.slew_ps, s.launch_time_ps, s.launch_slew_ps}) finite(v, "launch seed");
    launch_keys.insert(launch_key(s));
  }
  data->sparse_view = std::move(sparse_view);
  if (data->sparse_view) {
    data->sparse_view->require_supported();
    const auto& v = *data->sparse_view;
    TORCH_CHECK(v.early && v.context_state.numel() == static_cast<int64_t>(data->contexts.size()), "ECC min sparse contexts are misaligned");
    for (size_t i = 0; i < data->contexts.size(); ++i) {
      const auto& c = data->contexts[i];
      const auto state = v.context_state[i].item<int64_t>();
      TORCH_CHECK(v.state_pin[state].item<int64_t>() == c.endpoint_pin &&
        v.domains.at(v.state_domain[state].item<int64_t>()) == c.launch_clock &&
        v.state_source_type[state].item<int64_t>() == c.source_type &&
        v.state_valid[state][c.data_transition == 1 ? 0 : 1].item<bool>(),
        "ECC hold context disagrees with its native sparse arrival state");
    }
  } else {
    for (const auto& c : data->contexts) TORCH_CHECK(launch_keys.count(launch_key(c)), "ECC hold context has no matching min launch domain");
  }
  const auto starts = static_cast<int64_t>(t.start_points.size());
  TORCH_CHECK(t.startpoints_min_valid.size() == static_cast<size_t>(starts) && t.min_inrdelays.size() == static_cast<size_t>(starts) &&
    t.min_infdelays.size() == static_cast<size_t>(starts) && t.min_inrtrans.size() == static_cast<size_t>(starts) && t.min_inftrans.size() == static_cast<size_t>(starts),
    "ECC min input seeds do not align with start_points");
  data->startpoint_valid = torch::empty({starts, 2}, torch::kBool);
  data->input_arrival = torch::empty({starts, 2}, torch::kFloat64); data->input_slew = torch::empty({starts, 2}, torch::kFloat64);
  for (int64_t i = 0; i < starts; ++i) for (int edge = 0; edge < 2; ++edge) {
    const auto arrival = edge ? t.min_infdelays[i] : t.min_inrdelays[i], slew = edge ? t.min_inftrans[i] : t.min_inrtrans[i];
    if (t.startpoints_min_valid[i][edge]) { finite(arrival, "min input arrival"); finite(slew, "min input slew"); }
    data->startpoint_valid[i][edge] = t.startpoints_min_valid[i][edge];
    data->input_arrival[i][edge] = arrival; data->input_slew[i][edge] = slew;
  }
  data->min_pin_caps = {caps(t.flat_lib_pin_min_rcap, t.flat_lib_pin_cap.size(), "flat_lib_pin_min_rcap"),
                        caps(t.flat_lib_pin_min_fcap, t.flat_lib_pin_cap.size(), "flat_lib_pin_min_fcap")};
  data->output_caps = {caps(t.min_outcaps_rise, t.end_points.size(), "min_outcaps_rise"), caps(t.min_outcaps_fall, t.end_points.size(), "min_outcaps_fall")};
  return data;
}

}  // namespace ecc_placeopt::ops
