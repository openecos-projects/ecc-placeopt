#pragma once

/// @file candidate_buffer_runner.h
/// @brief Native owner for one discrete candidate-buffering phase (P7.4).
///
/// The runner deliberately owns the virtual phase only.  It evaluates a
/// caller-supplied objective while the candidate activation is the only
/// differentiable state, applies CandidateScheduler transitions, keeps the
/// best activation, and evaluates the restored terminal state.  Physical
/// mutation is represented by BufferCommitRequest and remains a separate
/// transaction boundary.

#include <ecc_placeopt/ops/buffer_insertion/candidate_scheduler.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_timing_provider.h>

#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {

/// Scalar objective and electrical metrics observed at one virtual round.
/// `loss` is the only value used for autograd; the remaining fields are used
/// for the Python restore-key order (loss, electrical excess, WNS, round).
struct CandidateObjectiveSnapshot {
  torch::Tensor loss;
  double restore_score = std::numeric_limits<double>::quiet_NaN();
  double wns = std::numeric_limits<double>::quiet_NaN();
  double tns = std::numeric_limits<double>::quiet_NaN();
  double slew_violation = std::numeric_limits<double>::quiet_NaN();
  double cap_violation = std::numeric_limits<double>::quiet_NaN();
};

struct CandidateRoundRecord {
  int64_t round = 0;
  torch::Tensor activation_before;
  torch::Tensor raw_grad;
  CandidateObjectiveSnapshot snapshot;
  CandidateScheduleTransition transition;
  double objective_forward_ms = 0.0;
  double objective_grad_ms = 0.0;
  double scheduler_wall_ms = 0.0;
};

struct CandidateBufferRunResult {
  std::vector<CandidateRoundRecord> rounds;
  CandidateObjectiveSnapshot terminal;
  CandidateObjectiveSnapshot best_snapshot;
  torch::Tensor best_activation;
  int64_t best_round = 0;
  int64_t iterations = 0;
  std::string terminal_reason;
  bool restore_needed = false;
  double terminal_forward_ms = 0.0;
  double restored_forward_ms = 0.0;
  double runtime_ms = 0.0;
};

/// One native discrete candidate phase.  The provider and runner share the
/// activation TensorImpl; set_state is refreshed before every objective call
/// so a provider installed in a timing owner observes the runner's lease.
class CandidateBufferRunner {
 public:
  using Objective = std::function<CandidateObjectiveSnapshot()>;

  CandidateBufferRunner(std::shared_ptr<CandidateTimingProvider> provider,
                        BufferState state, torch::Tensor candidate_net_index,
                        torch::Tensor net_ids, torch::Tensor candidate_ids);

  CandidateBufferRunResult run(int64_t max_rounds, double selection_fraction,
                               const Objective& objective);

  BufferState& state() { return state_; }
  const BufferState& state() const { return state_; }
  const std::shared_ptr<CandidateTimingProvider>& provider() const { return provider_; }

 private:
  void validate() const;
  CandidateObjectiveSnapshot evaluate(const Objective& objective, bool no_grad) const;
  static bool better(const CandidateObjectiveSnapshot& candidate, int64_t round,
                     const CandidateObjectiveSnapshot& best, int64_t best_round);

  std::shared_ptr<CandidateTimingProvider> provider_;
  BufferState state_;
  torch::Tensor candidate_net_index_, net_ids_, candidate_ids_;
};

}  // namespace ecc_placeopt::ops
