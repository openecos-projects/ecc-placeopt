#pragma once

/// @file buffer_commit.h
/// @brief Projection of a recovered candidate state to ECC-Tools actions.

#include <ecc_placeopt/ops/buffer_insertion/buffer_state.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_set.h>

#include "PlaceDBMutation.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {

/// The request is still virtual until the caller passes `actions` to the
/// ECC-Tools PlaceoptSession.  The digest covers the native action payload and
/// is used to make the projection/commit boundary auditable.
struct BufferCommitRequest {
  int version = 1;
  std::string mode = "candidate";
  std::vector<python_interface::BufferAction> actions;
  std::string action_digest;
  int64_t iteration = -1;
  std::string reason = "candidate_projection";
  bool commit_enabled = false;
};

/// Build one action for every active candidate row.  Candidate rows are
/// ordered by candidate_ids, while CandidateSet owns the net/candidate
/// geometry and downstream partition.
BufferCommitRequest build_buffer_commit_request(
    const CandidateSet& candidates, const BufferState& state,
    const BufferDriveLibrary& drive_library, const torch::Tensor& candidate_ids,
    const std::vector<std::string>& pin_names, int64_t iteration = -1,
    const std::string& reason = "candidate_projection", bool commit_enabled = false);

/// Stable SHA-256 over the canonical native action JSON.  This is intentionally
/// separate from ECC-Tools' Python dict digest because the native session API
/// accepts typed BufferAction records directly.
std::string buffer_commit_action_digest(const std::vector<python_interface::BufferAction>& actions);

}  // namespace ecc_placeopt::ops
