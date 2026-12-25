#pragma once

/// @file segment_count_commit.h
/// @brief Project integer Route-B counts into typed BufferAction records.

#include <ecc_placeopt/ops/buffer_insertion/buffer_commit.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_timing_provider.h>

#include <cstdint>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {

/// Metadata needed at the virtual-to-physical Route-B boundary.  The timing
/// topology carries stable segment ids and DBU geometry; names stay in the
/// flow owner because they belong to the current PlaceDB snapshot.
struct SegmentCountCommitContext {
  const SegmentCountTopology* topology = nullptr;
  const SegmentCountState* state = nullptr;
  std::vector<std::string> net_names;
  std::vector<std::string> pin_names;
  std::string fixed_buffer_master;
  double min_z_to_insert = 0.5;
};

/// Convert each projected integer repeater on a segment to one
/// ancestor-first BufferAction.  No ECC-Tools mutation happens here.
BufferCommitRequest build_segment_count_commit_request(
    const SegmentCountCommitContext& context, int64_t iteration = -1,
    const std::string& reason = "segment_count_projection", bool commit_enabled = false);

/// Transfer relaxed counts across a rebuilt live topology by stable original
/// segment identity.  Returns the number of new rows that received a retained
/// count; unmatched rows keep their current value.
int64_t transfer_segment_count_state(
    const SegmentCountTopology& old_topology, const SegmentCountState& old_state,
    SegmentCountTopology& new_topology, SegmentCountState& new_state);

}  // namespace ecc_placeopt::ops
