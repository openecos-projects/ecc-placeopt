// SPDX-License-Identifier: Apache-2.0
// Native RemoveBuffers pass backed by ieco::DesignView::removeBuffer() and
// ieco::TimingView::isMasterBuffer() (replaces OpenROAD remove_buffers).
#pragma once

#include <cstdint>
#include <unordered_set>

#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ieco/eco_session.hpp"

namespace ecc_placeopt::opt {

struct RemoveBuffersOptions {
  bool respect_dont_touch = true;
  bool skip_clock_nets = true;
  bool skip_io_connected = false;
  /// Also collapse back-to-back single-fanout `abc_*` INV->INV pairs introduced by
  /// ABC `buffer -c` (strictly leaving spatially clustered `midhfn_*` INV trees intact!).
  bool remove_abc_inv_pairs = false;
  uint32_t max_removals = 0;  // 0 => unlimited
  /// Restrict cleanup to these instance IDs, including both members of an
  /// optional INV pair. nullptr scans the design. An empty set removes nothing.
  const std::unordered_set<ieco::InstId>* allowed_insts = nullptr;
};

struct RemoveBuffersResult {
  uint32_t removed_count = 0;
  uint32_t removed_inv_pairs = 0;
  uint32_t skipped_protected = 0;
  uint32_t skipped_clock = 0;
  uint32_t skipped_io = 0;
};

/// Remove redundant combinational single-input buffers across the design using
/// `DesignView::removeBuffer` (preserving IO port survivor semantics).
RemoveBuffersResult removeRedundantBuffers(ieco::EcoSession& session,
                                           legalizer::IncrementalAbacus* abacus = nullptr,
                                           const RemoveBuffersOptions& opts = {});

}  // namespace ecc_placeopt::opt
