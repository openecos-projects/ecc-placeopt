#include <ecc_placeopt/runtime_profile.h>
// Native virtual candidate-buffering phase owner (P7.4).

#include <ecc_placeopt/ops/buffer_insertion/candidate_buffer_runner.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <tuple>

namespace ecc_placeopt::ops {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point started) {
  return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
}

double finite_or(double value, double fallback) {
  return std::isfinite(value) ? value : fallback;
}

double restore_score(const CandidateObjectiveSnapshot& snapshot) {
  if (std::isfinite(snapshot.restore_score)) return snapshot.restore_score;
  TORCH_CHECK(snapshot.loss.defined() && snapshot.loss.numel() == 1,
              "candidate objective needs a scalar loss when restore_score is absent");
  return snapshot.loss.detach().item<double>();
}

std::tuple<double, double, double, int64_t> restore_key(const CandidateObjectiveSnapshot& snapshot,
                                                         int64_t round) {
  return {restore_score(snapshot),
          finite_or(snapshot.slew_violation, 0.0) + finite_or(snapshot.cap_violation, 0.0),
          -finite_or(snapshot.wns, 0.0), round};
}

CandidateObjectiveSnapshot detached_snapshot(const CandidateObjectiveSnapshot& snapshot) {
  auto result = snapshot;
  if (snapshot.loss.defined()) result.loss = snapshot.loss.detach().clone();
  return result;
}

}  // namespace

CandidateBufferRunner::CandidateBufferRunner(std::shared_ptr<CandidateTimingProvider> provider,
                                             BufferState state, torch::Tensor candidate_net_index,
                                             torch::Tensor net_ids, torch::Tensor candidate_ids)
    : provider_(std::move(provider)), state_(std::move(state)),
      candidate_net_index_(std::move(candidate_net_index)), net_ids_(std::move(net_ids)),
      candidate_ids_(std::move(candidate_ids)) {
  validate();
  // Keep the provider's state lease tied to the runner's activation storage.
  provider_->set_state(state_);
}

void CandidateBufferRunner::validate() const {
  TORCH_CHECK(provider_, "candidate buffer runner needs a timing provider");
  TORCH_CHECK(state_.activation.defined(), "candidate buffer runner needs activation");
  TORCH_CHECK(state_.activation.dim() == 2 && state_.activation.size(1) > 0,
              "candidate buffer runner needs [candidate, drive] activation");
  TORCH_CHECK(candidate_net_index_.dim() == 1 && candidate_ids_.dim() == 1 && net_ids_.dim() == 1,
              "candidate buffer runner index tensors must be one-dimensional");
  TORCH_CHECK(candidate_net_index_.scalar_type() == torch::kLong && candidate_ids_.scalar_type() == torch::kLong
                  && net_ids_.scalar_type() == torch::kLong,
              "candidate buffer runner index tensors must be int64");
  TORCH_CHECK(candidate_net_index_.numel() == state_.activation.size(0)
                  && candidate_ids_.numel() == state_.activation.size(0),
              "candidate buffer runner candidate vectors do not match activation rows");
  TORCH_CHECK((candidate_net_index_ >= 0).all().item<bool>()
                  && (candidate_net_index_ < net_ids_.numel()).all().item<bool>(),
              "candidate buffer runner compact net index is out of range");
  TORCH_CHECK(torch::isfinite(state_.activation).all().item<bool>(),
              "candidate buffer runner activation must be finite");
  TORCH_CHECK(((state_.activation == 0.) | (state_.activation == 1.)).all().item<bool>(),
              "candidate buffer runner activation must be binary");
  TORCH_CHECK((state_.activation.sum(1) <= 1.).all().item<bool>(),
              "candidate buffer runner activation violates one-hot rows");
}

CandidateObjectiveSnapshot CandidateBufferRunner::evaluate(const Objective& objective, bool no_grad) const {
  TORCH_CHECK(objective, "candidate buffer runner needs an objective callback");
  // CandidateTimingProvider stores a Tensor handle, so this refresh is cheap
  // and makes the lifetime/state boundary explicit for real timing owners.
  provider_->set_state(state_);
  if (no_grad) {
    torch::NoGradGuard guard;
    auto snapshot = objective();
    TORCH_CHECK(snapshot.loss.defined() && snapshot.loss.numel() == 1,
                "candidate objective must return a scalar loss");
    return snapshot;
  }
  auto snapshot = objective();
  TORCH_CHECK(snapshot.loss.defined() && snapshot.loss.numel() == 1,
              "candidate objective must return a scalar loss");
  TORCH_CHECK(snapshot.loss.requires_grad(), "candidate objective loss must require grad");
  return snapshot;
}

bool CandidateBufferRunner::better(const CandidateObjectiveSnapshot& candidate, int64_t round,
                                   const CandidateObjectiveSnapshot& best, int64_t best_round) {
  return restore_key(candidate, round) < restore_key(best, best_round);
}

CandidateBufferRunResult CandidateBufferRunner::run(int64_t max_rounds, double selection_fraction,
                                                     const Objective& objective) {
  ECC_PLACEOPT_PROFILE_SCOPE("buffering.window");
  const auto started = Clock::now();
  TORCH_CHECK(max_rounds > 0, "candidate buffer runner requires positive max_rounds");
  TORCH_CHECK(std::isfinite(selection_fraction) && selection_fraction > 0. && selection_fraction <= 1.,
              "candidate buffer runner selection_fraction must be in (0, 1]");
  validate();

  CandidateBufferRunResult result;
  result.best_activation = state_.activation.detach().clone();
  CandidateObjectiveSnapshot best_snapshot;
  bool have_best = false;

  for (int64_t round = 0; round < max_rounds; ++round) {
    validate();
    auto activation_before = state_.activation.detach().clone();
    // Match Python's CPU native typed_candidate_gradient path.  The reference
    // extension makes one shared forward pass at the inactive type-0 state,
    // then its custom backward exposes each drive type's cap/delay/slew
    // tangent around that same adjoint point.  CandidateTimingProvider builds
    // the equivalent tangent graph for ordinary LibTorch autograd.
    CandidateObjectiveSnapshot snapshot;
    torch::Tensor gradient = torch::zeros_like(state_.activation);
    double objective_forward_ms = 0.0, objective_grad_ms = 0.0;
    try {
      provider_->set_shared_gradient_probe();
      const auto forward_started = Clock::now();
      snapshot = evaluate(objective, false);
      objective_forward_ms = elapsed_ms(forward_started);
      const auto gradient_started = Clock::now();
      gradient = torch::autograd::grad({snapshot.loss}, {state_.activation})[0].detach();
      objective_grad_ms = elapsed_ms(gradient_started);
    } catch (...) {
      provider_->clear_gradient_drive_type();
      provider_->clear_shared_gradient_probe();
      throw;
    }
    provider_->clear_gradient_drive_type();
    provider_->clear_shared_gradient_probe();
    auto scalar_snapshot = detached_snapshot(snapshot);
    if (!have_best || better(scalar_snapshot, round, best_snapshot, result.best_round)) {
      best_snapshot = scalar_snapshot;
      result.best_round = round;
      result.best_activation = activation_before.clone();
      have_best = true;
    }
    TORCH_CHECK(gradient.sizes() == state_.activation.sizes(),
                "candidate objective gradient shape differs from activation");
    TORCH_CHECK(torch::isfinite(gradient).all().item<bool>(),
                "candidate objective gradient must be finite");
    const auto scheduler_started = Clock::now();
    const auto transition = schedule_typed_candidate_gradient_actions(
        candidate_net_index_, net_ids_, candidate_ids_, state_.activation.detach(),
        gradient.detach(), selection_fraction);
    const auto scheduler_wall_ms = elapsed_ms(scheduler_started);
    result.rounds.push_back({round, activation_before, gradient.detach().clone(), scalar_snapshot, transition,
                             objective_forward_ms, objective_grad_ms, scheduler_wall_ms});
    result.iterations = round + 1;
    if (transition.accepted_count() == 0) {
      result.terminal_reason = transition.eligible_net_count == 0 ? "all_candidates_active" : "no_positive_action";
      break;
    }
    {
      torch::NoGradGuard guard;
      state_.activation.copy_(transition.next_activations);
    }
  }
  if (result.terminal_reason.empty()) result.terminal_reason = "max_rounds";

  validate();
  const auto terminal_started = Clock::now();
  auto terminal_snapshot = evaluate(objective, true);
  result.terminal_forward_ms = elapsed_ms(terminal_started);
  auto terminal_scalar_snapshot = detached_snapshot(terminal_snapshot);
  const auto terminal_round = result.iterations;
  if (!have_best || better(terminal_scalar_snapshot, terminal_round, best_snapshot, result.best_round)) {
    best_snapshot = terminal_scalar_snapshot;
    result.best_round = terminal_round;
    result.best_activation = state_.activation.detach().clone();
    have_best = true;
  }
  result.restore_needed = !torch::equal(state_.activation.detach(), result.best_activation);
  {
    torch::NoGradGuard guard;
    state_.activation.copy_(result.best_activation);
  }
  result.best_snapshot = best_snapshot;
  if (result.restore_needed) {
    const auto restored_started = Clock::now();
    result.terminal = detached_snapshot(evaluate(objective, true));
    result.restored_forward_ms = elapsed_ms(restored_started);
  } else {
    result.terminal = terminal_scalar_snapshot;
  }
  validate();
  result.runtime_ms = elapsed_ms(started);
  return result;
}

}  // namespace ecc_placeopt::ops
