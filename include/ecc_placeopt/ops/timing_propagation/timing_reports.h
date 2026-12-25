#pragma once

/// Pin detail helpers from timing_propagation.py and the endpoint slack
/// report from PlaceObj.py. Report arithmetic intentionally uses detached
/// float32 snapshots followed by Python float (double) arithmetic.

#include <ecc_placeopt/params.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>

#include <filesystem>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {

struct PinViolationReportInput {
  torch::Tensor pin_mask, rise_values, fall_values, limits, output_pin_mask;
  std::string check_type, unit;
};

struct EndpointSlackReportInput {
  torch::Tensor end_points;
  TimingPair arrivals, required;
  /// Already resolved physical qualification (sparse legal checks take
  /// priority over the exported fallback), in endpoint order.
  torch::Tensor max_valid, max_reason;
  int64_t iteration = 0;
};

Params::Json build_pin_violation_detail_rows(const std::vector<std::string>& pin_names,
                                            const PinViolationReportInput& input);
Params::Json build_endpoint_slack_rows(const std::vector<std::string>& pin_names,
                                      const EndpointSlackReportInput& input);
void write_pin_violation_detail_csv(const std::filesystem::path& path, const Params::Json& rows);
void write_endpoint_slack_csv(const std::filesystem::path& path, const Params::Json& rows);

/// Shared with the already qualified critical-path report writer, including
/// Python float spelling, CSV quoting and CRLF line endings.
void write_timing_report_csv(const std::filesystem::path& path, const std::vector<std::string>& columns,
                             const Params::Json& rows);

}  // namespace ecc_placeopt::ops
