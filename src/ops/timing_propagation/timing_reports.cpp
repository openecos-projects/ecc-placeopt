#include <ecc_placeopt/ops/timing_propagation/timing_reports.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace ecc_placeopt::ops {
namespace {
using Json = Params::Json;

torch::Tensor cpu(const torch::Tensor& value, torch::ScalarType dtype) {
  return value.defined() ? value.detach().to(torch::kCPU, dtype).contiguous() : value;
}

Json finite_value(const torch::Tensor& value, int64_t index) {
  if (!value.defined() || index < 0 || index >= value.numel()) return "";
  const double number = value.const_data_ptr<float>()[index];
  return std::isfinite(number) ? Json(number) : Json("");
}

std::string normalized_name(const std::string& name) {
  std::string result;
  for (size_t i = 0; i < name.size(); ++i) {
    if (name[i] == '\\' && i + 1 < name.size() && (name[i+1] == '[' || name[i+1] == ']')) ++i;
    result += name[i] == '/' ? ':' : name[i];
  }
  return result;
}

const std::vector<std::string> pin_columns{
  "pin_name", "check_type", "is_output_pin", "limit", "rise_value", "fall_value",
  "rise_violation", "fall_violation", "total_violation", "unit"};
const std::vector<std::string> endpoint_columns{
  "pin_id", "pin_name", "normalized_pin_name", "py_r_aat_ps", "py_f_aat_ps", "py_r_rat_ps", "py_f_rat_ps",
  "py_r_slack_ps", "py_f_slack_ps", "py_min_slack_ps", "max_rise_constrained", "max_fall_constrained",
  "max_rise_reason", "max_fall_reason", "python_arrival_sentinel", "python_required_sentinel",
  "python_nonfinite", "python_negative_slack", "iteration"};
}  // namespace

Json build_pin_violation_detail_rows(const std::vector<std::string>& pin_names,
                                     const PinViolationReportInput& input) {
  auto mask = cpu(input.pin_mask, torch::kBool);
  auto rise = cpu(input.rise_values, torch::kFloat32), fall = cpu(input.fall_values, torch::kFloat32);
  auto limits = cpu(input.limits, torch::kFloat32);
  auto output = input.output_pin_mask.defined() ? cpu(input.output_pin_mask, torch::kBool) : torch::zeros_like(mask);
  TORCH_CHECK(mask.defined() && rise.defined() && fall.defined() && limits.defined(),
              "pin detail report requires mask, values and limits");
  const auto count = std::min({static_cast<int64_t>(pin_names.size()), mask.numel(), rise.numel(),
                               fall.numel(), limits.numel(), output.numel()});
  Json rows = Json::array();
  for (int64_t pin = 0; pin < count; ++pin) {
    const double limit = limits.const_data_ptr<float>()[pin];
    if (!mask.const_data_ptr<bool>()[pin] || !std::isfinite(limit) || limit <= 0) continue;
    const double r = rise.const_data_ptr<float>()[pin], f = fall.const_data_ptr<float>()[pin];
    const double rv = std::max(0., r-limit), fv = std::max(0., f-limit);
    rows.push_back({{"pin_name", pin_names[pin]}, {"check_type", input.check_type},
      {"is_output_pin", static_cast<int>(output.const_data_ptr<bool>()[pin])}, {"limit", limit},
      {"rise_value", r}, {"fall_value", f}, {"rise_violation", rv}, {"fall_violation", fv},
      {"total_violation", rv+fv}, {"unit", input.unit}});
  }
  return rows;
}

Json build_endpoint_slack_rows(const std::vector<std::string>& pin_names,
                               const EndpointSlackReportInput& input) {
  Json rows = Json::array();
  if (!input.end_points.defined()) return rows;
  TimingPair arrivals{cpu(input.arrivals[0], torch::kFloat32), cpu(input.arrivals[1], torch::kFloat32)};
  TimingPair required{cpu(input.required[0], torch::kFloat32), cpu(input.required[1], torch::kFloat32)};
  for (const auto* value : {&arrivals[0], &arrivals[1], &required[0], &required[1]}) {
    if (!value->defined()) return rows;
  }
  auto endpoints = cpu(input.end_points, torch::kLong);
  auto valid = cpu(input.max_valid, torch::kBool), reasons = cpu(input.max_reason, torch::kLong);
  for (const auto* value : {&valid, &reasons}) if (value->defined()) {
    TORCH_CHECK(value->dim() == 2 && value->size(0) == endpoints.numel() && value->size(1) == 2,
                "endpoint report qualification/reasons must have shape [endpoints, 2]");
  }
  for (int64_t row = 0; row < endpoints.numel(); ++row) {
    const auto pin = endpoints.const_data_ptr<int64_t>()[row];
    const auto name = pin >= 0 && static_cast<size_t>(pin) < pin_names.size() ? pin_names[pin] : "";
    bool arrival_sentinel = false, required_sentinel = false, constrained = false;
    std::vector<double> finite_slacks;
    Json a[2], r[2], slack[2], reason[2];
    bool qualified[2];
    for (int lane = 0; lane < 2; ++lane) {
      a[lane] = finite_value(arrivals[lane], pin); r[lane] = finite_value(required[lane], pin);
      qualified[lane] = !valid.defined() || valid.const_data_ptr<bool>()[2*row+lane];
      reason[lane] = reasons.defined() ? Json(reasons.const_data_ptr<int64_t>()[2*row+lane]) : Json("");
      constrained |= qualified[lane];
      slack[lane] = "";
      if (qualified[lane] && a[lane].is_number() && r[lane].is_number()) {
        const double value = r[lane].get<double>() - a[lane].get<double>();
        slack[lane] = value;
        if (std::isfinite(value)) finite_slacks.push_back(value);
      }
      if (a[lane].is_number()) arrival_sentinel |= a[lane].get<double>() <= -5e7;
      if (r[lane].is_number()) required_sentinel |= r[lane].get<double>() >= 5e7;
    }
    Json minimum = finite_slacks.empty() ? Json("") : Json(*std::min_element(finite_slacks.begin(), finite_slacks.end()));
    rows.push_back({{"pin_id", pin}, {"pin_name", name}, {"normalized_pin_name", normalized_name(name)},
      {"py_r_aat_ps", a[0]}, {"py_f_aat_ps", a[1]}, {"py_r_rat_ps", r[0]}, {"py_f_rat_ps", r[1]},
      {"py_r_slack_ps", slack[0]}, {"py_f_slack_ps", slack[1]}, {"py_min_slack_ps", minimum},
      {"max_rise_constrained", int(qualified[0])}, {"max_fall_constrained", int(qualified[1])},
      {"max_rise_reason", reason[0]}, {"max_fall_reason", reason[1]},
      {"python_arrival_sentinel", int(arrival_sentinel)}, {"python_required_sentinel", int(required_sentinel)},
      {"python_nonfinite", int(constrained && finite_slacks.empty())},
      {"python_negative_slack", int(minimum.is_number() && minimum.get<double>() < 0.)}, {"iteration", input.iteration}});
  }
  std::stable_sort(rows.begin(), rows.end(), [](const Json& a, const Json& b) {
    const auto key = [](const Json& row) {
      const auto& value = row.at("py_min_slack_ps");
      return std::make_pair(value.is_number() ? value.get<double>() : std::numeric_limits<double>::infinity(),
                             row.at("normalized_pin_name").get<std::string>());
    };
    return key(a) < key(b);
  });
  return rows;
}

void write_pin_violation_detail_csv(const std::filesystem::path& path, const Json& rows) {
  write_timing_report_csv(path, pin_columns, rows);
}

void write_endpoint_slack_csv(const std::filesystem::path& path, const Json& rows) {
  write_timing_report_csv(path, endpoint_columns, rows);
}

}  // namespace ecc_placeopt::ops
