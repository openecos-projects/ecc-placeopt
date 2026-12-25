#include <ecc_placeopt/runtime_profile.h>
// Discrete candidate scheduling for the P7.4 candidate lane.

#include <ecc_placeopt/ops/buffer_insertion/candidate_scheduler.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ecc_placeopt::ops {
namespace {

struct Action {
  int64_t candidate_index = -1;
  int64_t drive_type = -1;
  int64_t net_index = -1;
  int64_t candidate_id = -1;
  double score = -std::numeric_limits<double>::infinity();
};

std::vector<int64_t> long_values(const torch::Tensor& tensor) {
  auto value = tensor.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto* data = value.data_ptr<int64_t>();
  return std::vector<int64_t>(data, data + value.numel());
}

void validate_common(const torch::Tensor& candidate_net_index, const torch::Tensor& net_ids,
                     const torch::Tensor& candidate_ids, const torch::Tensor& activations,
                     const torch::Tensor& raw_grad, double selection_fraction, bool typed) {
  TORCH_CHECK(activations.device() == raw_grad.device(), "candidate scheduler activation/gradient device mismatch");
  TORCH_CHECK(candidate_net_index.scalar_type() == torch::kLong && net_ids.scalar_type() == torch::kLong &&
                  candidate_ids.scalar_type() == torch::kLong,
              "candidate scheduler index tensors must be int64");
  TORCH_CHECK(activations.scalar_type() == torch::kFloat32 || activations.scalar_type() == torch::kFloat64,
              "candidate scheduler activations must be float32 or float64");
  TORCH_CHECK(raw_grad.scalar_type() == activations.scalar_type(),
              "candidate scheduler raw_grad dtype must match activations");
  if (typed) {
    TORCH_CHECK(activations.dim() == 2 && raw_grad.sizes() == activations.sizes(),
                "typed raw_grad must match typed activation shape");
    TORCH_CHECK(activations.size(1) > 0, "typed candidate state needs at least one drive type");
    TORCH_CHECK((activations.sum(1) <= 1.).all().item<bool>(),
                "typed activations violate position one-hot");
  } else {
    TORCH_CHECK(activations.dim() == 1 && raw_grad.sizes() == activations.sizes(),
                "candidate raw_grad must match activation shape");
  }
  TORCH_CHECK(candidate_net_index.dim() == 1 && candidate_ids.dim() == 1 &&
                  candidate_net_index.numel() == candidate_ids.numel() &&
                  activations.size(0) == candidate_ids.numel(),
              "candidate scheduler candidate vectors have inconsistent sizes");
  TORCH_CHECK(net_ids.dim() == 1, "candidate scheduler net_ids must be one-dimensional");
  TORCH_CHECK(torch::isfinite(activations).all().item<bool>() &&
                  torch::isfinite(raw_grad).all().item<bool>(),
              "candidate scheduler inputs must be finite");
  TORCH_CHECK(((activations == 0.) | (activations == 1.)).all().item<bool>(),
              "candidate scheduler activations must be binary");
  TORCH_CHECK((candidate_ids >= 0).all().item<bool>(), "candidate scheduler candidate ids must be nonnegative");
  const auto net_count = net_ids.numel();
  if (net_count) {
    TORCH_CHECK(((candidate_net_index >= 0) & (candidate_net_index < net_count)).all().item<bool>(),
                "candidate scheduler net index is out of range");
  } else {
    TORCH_CHECK(candidate_ids.numel() == 0, "empty net_ids requires an empty candidate state");
  }
  TORCH_CHECK(std::isfinite(selection_fraction) && selection_fraction > 0. && selection_fraction <= 1.,
              "selection_fraction must lie within (0, 1]");
}

CandidateScheduleTransition empty_transition(const torch::Tensor& activations, const torch::Tensor& raw_grad,
                                             int64_t net_count) {
  auto options = torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
  auto empty_long = torch::empty({0}, options);
  auto empty_value = torch::empty({0}, raw_grad.options());
  return {activations.detach().clone(), empty_long, empty_long, empty_long, empty_long, empty_value, empty_value,
          net_count, 0, 0, 0};
}

CandidateScheduleTransition schedule_impl(const torch::Tensor& candidate_net_index, const torch::Tensor& net_ids,
                                          const torch::Tensor& candidate_ids, const torch::Tensor& activations,
                                          const torch::Tensor& raw_grad, double selection_fraction, bool typed,
                                          const torch::Tensor& allowed_mask = {}) {
  ECC_PLACEOPT_PROFILE_SCOPE("buffering.schedule");
  validate_common(candidate_net_index, net_ids, candidate_ids, activations, raw_grad, selection_fraction, typed);
  const auto net_count = net_ids.numel();
  if (!net_count) return empty_transition(activations, raw_grad, 0);
  const auto drive_count = typed ? activations.size(1) : 1;
  const auto net_index = long_values(candidate_net_index);
  const auto net_ids_cpu = long_values(net_ids);
  const auto candidate_ids_cpu = long_values(candidate_ids);
  auto activation_cpu = activations.detach().to(torch::kCPU).contiguous();
  auto gradient_cpu = raw_grad.detach().to(torch::kCPU).contiguous();
  torch::Tensor allowed_cpu;
  const bool* allowed_values = nullptr;
  if (allowed_mask.defined()) {
    allowed_cpu = allowed_mask.detach().to(torch::kCPU, torch::kBool).contiguous();
    TORCH_CHECK(allowed_cpu.sizes() == activation_cpu.sizes(), "candidate scheduler allowed_mask shape mismatch");
    allowed_values = allowed_cpu.data_ptr<bool>();
  }

  std::vector<Action> best(static_cast<size_t>(net_count));
  std::vector<bool> eligible(static_cast<size_t>(net_count), false);
  AT_DISPATCH_FLOATING_TYPES(activation_cpu.scalar_type(), "candidate_scheduler_cpu", [&] {
    const auto* activation_values = activation_cpu.data_ptr<scalar_t>();
    const auto* gradient_values = gradient_cpu.data_ptr<scalar_t>();
    for (int64_t candidate = 0; candidate < candidate_ids.numel(); ++candidate) {
      const auto net = net_index[static_cast<size_t>(candidate)];
      const auto offset = candidate * drive_count;
      bool active = false;
      for (int64_t drive = 0; drive < drive_count; ++drive) {
        if (activation_values[offset + drive] > 0.) { active = true; break; }
      }
      if (active) continue;
      for (int64_t drive = 0; drive < drive_count; ++drive) {
        if (allowed_values && !allowed_values[offset + drive]) continue;
        const double raw = gradient_values[offset + drive];
        const auto score = -raw;
        Action candidate_action{candidate, drive, net, candidate_ids_cpu[static_cast<size_t>(candidate)], score};
        auto& current = best[static_cast<size_t>(net)];
        bool better = !eligible[static_cast<size_t>(net)] || candidate_action.score > current.score;
        if (!better && eligible[static_cast<size_t>(net)] && candidate_action.score == current.score) {
          better = candidate_action.candidate_id < current.candidate_id ||
                   (candidate_action.candidate_id == current.candidate_id &&
                    candidate_action.drive_type < current.drive_type);
        }
        if (better) {
          current = candidate_action;
          eligible[static_cast<size_t>(net)] = true;
        }
      }
    }
  });
  std::vector<Action> selected;
  for (int64_t net = 0; net < net_count; ++net) {
    if (eligible[static_cast<size_t>(net)]) selected.push_back(best[static_cast<size_t>(net)]);
  }
  std::stable_sort(selected.begin(), selected.end(), [&](const Action& a, const Action& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.drive_type != b.drive_type) return a.drive_type < b.drive_type;
    if (a.candidate_id != b.candidate_id) return a.candidate_id < b.candidate_id;
    return net_ids_cpu[static_cast<size_t>(a.net_index)] < net_ids_cpu[static_cast<size_t>(b.net_index)];
  });
  const auto prefix_size = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(net_count * selection_fraction)));
  const auto prefix_end = std::min<int64_t>(prefix_size, selected.size());
  std::vector<Action> accepted;
  int64_t positive_prefix_count = 0;
  for (int64_t i = 0; i < prefix_end; ++i) {
    if (selected[static_cast<size_t>(i)].score > 0.) {
      accepted.push_back(selected[static_cast<size_t>(i)]);
      ++positive_prefix_count;
    }
  }
  auto next = activations.detach().clone();
  for (const auto& action : accepted) {
    if (typed) next.index_put_({action.candidate_index, action.drive_type}, 1.);
    else next.index_put_({action.candidate_index}, 1.);
  }

  std::vector<int64_t> selected_candidates, selected_types, selected_nets, selected_ids;
  std::vector<double> selected_raw, selected_improvements;
  for (const auto& action : accepted) {
    selected_candidates.push_back(action.candidate_index);
    selected_types.push_back(action.drive_type);
    selected_nets.push_back(action.net_index);
    selected_ids.push_back(action.candidate_id);
    selected_raw.push_back(-action.score);
    selected_improvements.push_back(action.score);
  }
  auto long_tensor = [](const std::vector<int64_t>& values) { return torch::tensor(values, torch::kLong); };
  auto value_tensor = [&](const std::vector<double>& values) { return torch::tensor(values, raw_grad.options()); };
  return {next, long_tensor(selected_candidates), long_tensor(selected_types), long_tensor(selected_nets),
          long_tensor(selected_ids), value_tensor(selected_raw), value_tensor(selected_improvements), net_count,
          static_cast<int64_t>(selected.size()), prefix_size, positive_prefix_count};
}

}  // namespace

CandidateScheduleTransition schedule_typed_candidate_gradient_actions(
    const torch::Tensor& candidate_net_index, const torch::Tensor& net_ids,
    const torch::Tensor& candidate_ids, const torch::Tensor& activations,
    const torch::Tensor& raw_grad, double selection_fraction,
    const torch::Tensor& allowed_mask) {
  return schedule_impl(candidate_net_index, net_ids, candidate_ids, activations, raw_grad, selection_fraction, true,
                       allowed_mask);
}

CandidateScheduleTransition schedule_candidate_gradient_actions(
    const torch::Tensor& candidate_net_index, const torch::Tensor& net_ids,
    const torch::Tensor& candidate_ids, const torch::Tensor& activations,
    const torch::Tensor& raw_grad, double selection_fraction) {
  return schedule_impl(candidate_net_index, net_ids, candidate_ids, activations, raw_grad, selection_fraction, false);
}

}  // namespace ecc_placeopt::ops
