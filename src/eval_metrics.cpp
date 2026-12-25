// Port of dreamplace/EvalMetrics.py, placement-only part:
//   EvalMetrics.__init__ / __str__ / evaluate   :52-484
// movable_area_for_metrics (ops/routability/cooptimization_area.py) is
// computed by the caller.

#include <ecc_placeopt/eval_metrics.h>

#include <chrono>
#include <cstdio>

namespace ecc_placeopt {

namespace {

std::string format(const char* fmt, double value) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), fmt, value);
  return buf;
}

/// "%.3E"-style scalar or "[a, b]" list, as __str__ prints 1- and n-element tensors.
std::string format_tensor(const char* fmt, const torch::Tensor& value) {
  if (value.numel() == 1) return format(fmt, value.item<double>());
  std::string out = "[";
  auto flat = value.reshape(-1);
  for (int64_t i = 0; i < flat.numel(); ++i) {
    if (i) out += ", ";
    out += format("%.3E", flat[i].item<double>());
  }
  return out + "]";
}

}  // namespace

Params::Json TimingMetricSnapshot::to_json() const {
  Params::Json result = Params::Json::object();
  for (const auto& [name, value] : std::initializer_list<std::pair<const char*, const std::optional<double>*>>{
       {"wns", &wns}, {"tns", &tns}, {"ws", &ws}, {"ts", &ts}, {"max_slew_violation", &max_slew_violation},
       {"max_load_cap_violation", &max_load_cap_violation}, {"timing_grad_ratio", &timing_grad_ratio},
       {"timing_grad_raw_ratio", &timing_grad_raw_ratio}, {"timing_grad_weight", &timing_grad_weight},
       {"timing_grad_target_ratio", &timing_grad_target_ratio}, {"timing_objective", &timing_objective},
       {"slew_violation", &slew_violation}, {"cap_violation", &cap_violation}, {"leakage", &leakage}}) {
    result[name] = *value ? Params::Json(**value) : Params::Json(nullptr);
  }
  if (!hold_timing.is_null()) result["hold_timing"] = hold_timing;
  return result;
}

void TimingMetricSnapshot::update(const TimingMetricSnapshot& snapshot) {
  if (!snapshot.hold_timing.is_null()) hold_timing = snapshot.hold_timing;
  for (auto member : {&TimingMetricSnapshot::wns, &TimingMetricSnapshot::tns, &TimingMetricSnapshot::ws,
        &TimingMetricSnapshot::ts, &TimingMetricSnapshot::max_slew_violation, &TimingMetricSnapshot::max_load_cap_violation,
        &TimingMetricSnapshot::timing_grad_ratio, &TimingMetricSnapshot::timing_grad_raw_ratio,
        &TimingMetricSnapshot::timing_grad_weight, &TimingMetricSnapshot::timing_grad_target_ratio,
        &TimingMetricSnapshot::timing_objective, &TimingMetricSnapshot::slew_violation,
        &TimingMetricSnapshot::cap_violation, &TimingMetricSnapshot::leakage}) {
    if (snapshot.*member) this->*member = snapshot.*member;
  }
}

void EvalMetrics::evaluate(const std::map<std::string, Op>& ops, const OverflowOp& overflow_op,
                           const torch::Tensor& var, double movable_area) {
  const auto start = std::chrono::steady_clock::now();
  {
    torch::NoGradGuard no_grad;
    if (auto it = ops.find("objective"); it != ops.end()) objective = it->second(var).detach();
    if (auto it = ops.find("wirelength"); it != ops.end()) wirelength = it->second(var).detach();
    if (auto it = ops.find("density"); it != ops.end()) density = it->second(var).detach();
    if (auto it = ops.find("hpwl"); it != ops.end()) hpwl = it->second(var).detach();
    if (overflow_op) {
      auto [value, max_value] = overflow_op(var);
      // fence-region overflow (numel > 1) is not migrated
      overflow = value.detach() / movable_area;
      max_density = max_value.detach();
    }
  }
  eval_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::string EvalMetrics::str() const {
  std::string content;
  if (iteration) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "iteration %4ld", static_cast<long>(*iteration));
    content = buf;
  }
  if (detailed_step) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), ", (%4ld, %2ld, %2ld)", static_cast<long>((*detailed_step)[0]),
                  static_cast<long>((*detailed_step)[1]), static_cast<long>((*detailed_step)[2]));
    content += buf;
  }
  if (objective.defined()) content += ", Obj " + format("%.6E", objective.item<double>());
  if (wirelength.defined()) content += ", WL " + format("%.3E", wirelength.item<double>());
  if (density.defined()) content += ", Density " + format_tensor("%.3E", density);
  if (density_weight.defined()) content += ", DensityWeight " + format_tensor("%.6E", density_weight);
  if (hpwl.defined()) content += ", HPWL " + format("%.6E", hpwl.item<double>());
  if (overflow.defined()) content += ", Overflow " + format_tensor("%.6E", overflow);
  if (max_density.defined()) content += ", MaxDensity " + format_tensor("%.3E", max_density);
  if (gamma.defined()) content += ", gamma " + format("%.6E", gamma.item<double>());
  if (timing.wns) content += ", WNS " + format("%.6E", *timing.wns);
  if (timing.tns) content += ", TNS " + format("%.6E", *timing.tns);
  if (timing.timing_objective) content += ", TimingObj " + format("%.6E", *timing.timing_objective);
  if (timing.timing_grad_ratio) content += ", TGradRatio " + format("%.4f", *timing.timing_grad_ratio);
  if (timing.timing_grad_raw_ratio) content += ", TGradRawRatio " + format("%.4f", *timing.timing_grad_raw_ratio);
  if (timing.timing_grad_weight) content += ", TGradWeight " + format("%.4E", *timing.timing_grad_weight);
  if (timing.timing_grad_target_ratio) content += ", TGradTargetRatio " + format("%.4f", *timing.timing_grad_target_ratio);
  if (timing.slew_violation) content += ", SlewVio " + format("%.6E", *timing.slew_violation);
  if (timing.cap_violation) content += ", CapVio " + format("%.6E", *timing.cap_violation);
  if (timing.leakage) content += ", Leakage " + format("%.6E", *timing.leakage);
  if (timing.ws) content += ", WS " + format("%.6E", *timing.ws);
  if (timing.ts) content += ", TS " + format("%.6E", *timing.ts);
  if (timing.max_slew_violation) content += ", MaxSlewViolation " + format("%.6E", *timing.max_slew_violation);
  if (timing.max_load_cap_violation) content += ", MaxLoadCapViolation " + format("%.6E", *timing.max_load_cap_violation);
  content += ", time " + format("%.3fms", eval_time * 1000);
  return content;
}

}  // namespace ecc_placeopt
