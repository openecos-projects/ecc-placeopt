// Native Route-B one-step segment-count scheduler.

#include <ecc_placeopt/ops/buffer_insertion/segment_count_scheduler.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ecc_placeopt::ops {
namespace {

void validate(const torch::Tensor& segment_net_index, const torch::Tensor& net_ids,
             const torch::Tensor& segment_ids, const torch::Tensor& counts,
             const torch::Tensor& raw_grad, int64_t max_count, double selection_fraction) {
  TORCH_CHECK(segment_net_index.defined() && net_ids.defined() && segment_ids.defined()
                  && counts.defined() && raw_grad.defined(),
              "segment-count scheduler inputs must be defined");
  TORCH_CHECK(counts.device() == raw_grad.device(), "segment counts and gradients must share a device");
  TORCH_CHECK(segment_net_index.dim() == 1 && segment_ids.dim() == 1 && counts.dim() == 1
                  && raw_grad.dim() == 1 && net_ids.dim() == 1,
              "segment-count scheduler inputs must be one-dimensional");
  TORCH_CHECK(segment_net_index.numel() == counts.numel()
                  && segment_ids.numel() == counts.numel() && raw_grad.numel() == counts.numel(),
              "segment-count scheduler segment vectors have inconsistent lengths");
  TORCH_CHECK(segment_net_index.scalar_type() == torch::kLong && segment_ids.scalar_type() == torch::kLong
                  && net_ids.scalar_type() == torch::kLong,
              "segment-count scheduler indices must use int64");
  TORCH_CHECK(max_count >= 1, "segment-count scheduler max_count must be positive");
  TORCH_CHECK(std::isfinite(selection_fraction) && selection_fraction > 0.0 && selection_fraction <= 1.0,
              "segment-count scheduler selection_fraction must lie in (0, 1]");
  TORCH_CHECK(torch::isfinite(counts).all().item<bool>() && torch::isfinite(raw_grad).all().item<bool>(),
              "segment-count scheduler inputs must be finite");
  TORCH_CHECK((counts == torch::round(counts)).all().item<bool>(),
              "segment-count scheduler counts must be integer-valued");
  TORCH_CHECK(((counts >= 0.0) & (counts <= static_cast<double>(max_count))).all().item<bool>(),
              "segment-count scheduler counts must lie within [0, max_count]");
  TORCH_CHECK((segment_ids >= 0).all().item<bool>(), "segment-count scheduler segment ids must be nonnegative");
  if (net_ids.numel()) {
    TORCH_CHECK(((segment_net_index >= 0) & (segment_net_index < net_ids.numel())).all().item<bool>(),
                "segment-count scheduler net indices are out of range");
  } else {
    TORCH_CHECK(segment_net_index.numel() == 0, "empty net ids require an empty segment state");
  }
}

torch::Tensor long_values(const std::vector<int64_t>& values) {
  return torch::tensor(values, torch::TensorOptions().dtype(torch::kLong));
}

torch::Tensor real_values(const std::vector<double>& values, const torch::Tensor& like) {
  return torch::tensor(values, like.options());
}

SegmentCountScheduleTransition empty_transition(const torch::Tensor& counts, const torch::Tensor& raw_grad,
                                                int64_t net_count) {
  SegmentCountScheduleTransition result;
  result.next_counts = counts.detach().clone();
  result.selected_segment_indices = torch::empty({0}, torch::TensorOptions().dtype(torch::kLong));
  result.selected_net_indices = result.selected_segment_indices.clone();
  result.selected_segment_ids = result.selected_segment_indices.clone();
  result.selected_raw_grads = torch::empty({0}, raw_grad.options());
  result.selected_predicted_improvements = torch::empty({0}, raw_grad.options());
  result.affected_net_count = net_count;
  return result;
}

}  // namespace

SegmentCountScheduleTransition schedule_segment_count_gradient_actions(
    const torch::Tensor& segment_net_index, const torch::Tensor& net_ids,
    const torch::Tensor& segment_ids, const torch::Tensor& counts,
    const torch::Tensor& raw_grad, int64_t max_count, double selection_fraction) {
  validate(segment_net_index, net_ids, segment_ids, counts, raw_grad, max_count, selection_fraction);
  const auto net_count = net_ids.numel();
  if (!net_count) return empty_transition(counts, raw_grad, 0);

  auto net_index = segment_net_index.detach().cpu().contiguous();
  auto stable_segment_ids = segment_ids.detach().cpu().contiguous();
  auto count_values = counts.detach().to(torch::kCPU, torch::kDouble).contiguous();
  auto grad_values = raw_grad.detach().to(torch::kCPU, torch::kDouble).contiguous();
  const auto* net_ptr = net_index.data_ptr<int64_t>();
  const auto* id_ptr = stable_segment_ids.data_ptr<int64_t>();
  const auto* count_ptr = count_values.data_ptr<double>();
  const auto* grad_ptr = grad_values.data_ptr<double>();
  const auto net_ids_cpu = net_ids.cpu().contiguous();
  const auto* net_id_ptr = net_ids_cpu.data_ptr<int64_t>();

  // Use double views for deterministic comparison.  Float32 inputs are
  // promoted only for the CPU ranking; output tensors retain raw_grad dtype.
  std::vector<int64_t> best_rows(static_cast<size_t>(net_count), -1);
  std::vector<double> best_score(static_cast<size_t>(net_count), -std::numeric_limits<double>::infinity());
  for (int64_t row = 0; row < segment_net_index.numel(); ++row) {
    const auto net = net_ptr[row];
    if (count_ptr[row] >= static_cast<double>(max_count)) continue;
    const auto score = -grad_ptr[row];
    const auto best = best_rows[static_cast<size_t>(net)];
    if (best < 0 || score > best_score[static_cast<size_t>(net)]
        || (score == best_score[static_cast<size_t>(net)] && id_ptr[row] < id_ptr[best])) {
      best_rows[static_cast<size_t>(net)] = row;
      best_score[static_cast<size_t>(net)] = score;
    }
  }
  std::vector<int64_t> selected;
  for (const auto row : best_rows) if (row >= 0) selected.push_back(row);
  std::sort(selected.begin(), selected.end(), [&](int64_t lhs, int64_t rhs) {
    const auto lhs_net = net_id_ptr[net_ptr[lhs]], rhs_net = net_id_ptr[net_ptr[rhs]];
    const auto lhs_score = best_score[static_cast<size_t>(net_ptr[lhs])];
    const auto rhs_score = best_score[static_cast<size_t>(net_ptr[rhs])];
    if (lhs_score != rhs_score) return lhs_score > rhs_score;
    if (id_ptr[lhs] != id_ptr[rhs]) return id_ptr[lhs] < id_ptr[rhs];
    if (lhs_net != rhs_net) return lhs_net < rhs_net;
    return lhs < rhs;
  });
  const auto prefix = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(net_count * selection_fraction)));
  const auto prefix_end = std::min<int64_t>(prefix, selected.size());
  std::vector<int64_t> accepted, selected_nets, selected_ids;
  std::vector<double> selected_grads, selected_improvements;
  int64_t positive_prefix_count = 0;
  for (int64_t index = 0; index < prefix_end; ++index) {
    const auto row = selected[static_cast<size_t>(index)];
    const auto improvement = best_score[static_cast<size_t>(net_ptr[row])];
    if (improvement > 0.0) {
      ++positive_prefix_count;
      accepted.push_back(row);
      selected_nets.push_back(net_ptr[row]);
      selected_ids.push_back(id_ptr[row]);
      selected_grads.push_back(grad_ptr[row]);
      selected_improvements.push_back(improvement);
    }
  }
  auto next = counts.detach().clone();
  for (const auto row : accepted) next.index_put_({row}, next.index({row}) + 1.0);
  SegmentCountScheduleTransition result;
  result.next_counts = std::move(next);
  result.selected_segment_indices = long_values(accepted);
  result.selected_net_indices = long_values(selected_nets);
  result.selected_segment_ids = long_values(selected_ids);
  result.selected_raw_grads = real_values(selected_grads, raw_grad);
  result.selected_predicted_improvements = real_values(selected_improvements, raw_grad);
  result.affected_net_count = net_count;
  result.eligible_net_count = selected.size();
  result.prefix_size = prefix;
  result.positive_prefix_count = positive_prefix_count;
  return result;
}

SegmentCountScheduleTransition take_segment_count_transition_prefix(
    const SegmentCountScheduleTransition& transition, const torch::Tensor& counts, int64_t selected_count) {
  TORCH_CHECK(selected_count >= 0 && selected_count <= transition.accepted_count(),
              "segment-count transition prefix exceeds accepted count");
  auto result = transition;
  result.next_counts = counts.detach().clone();
  result.selected_segment_indices = transition.selected_segment_indices.slice(0, 0, selected_count).clone();
  result.selected_net_indices = transition.selected_net_indices.slice(0, 0, selected_count).clone();
  result.selected_segment_ids = transition.selected_segment_ids.slice(0, 0, selected_count).clone();
  result.selected_raw_grads = transition.selected_raw_grads.slice(0, 0, selected_count).clone();
  result.selected_predicted_improvements = transition.selected_predicted_improvements.slice(0, 0, selected_count).clone();
  for (int64_t index = 0; index < selected_count; ++index) {
    const auto row = result.selected_segment_indices[index].item<int64_t>();
    result.next_counts.index_put_({row}, result.next_counts.index({row}) + 1.0);
  }
  return result;
}

std::vector<int64_t> segment_count_transition_backtracking_sizes(int64_t selected_count) {
  if (selected_count < 0) throw std::invalid_argument("selected_count must be nonnegative");
  std::vector<int64_t> sizes;
  while (selected_count > 0) {
    sizes.push_back(selected_count);
    if (selected_count == 1) break;
    selected_count = (selected_count + 1) / 2;
  }
  return sizes;
}

}  // namespace ecc_placeopt::ops
