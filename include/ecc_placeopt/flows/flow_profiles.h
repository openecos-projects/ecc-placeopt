#pragma once

/// @file flow_profiles.h
/// @brief dreamplace/flows/flow_profiles.py and buffering_profiles.py.
///
/// Each table is the ordered (name, value) sequence of the Python tuple,
/// duplicates included; flow resolution applies entries in order.

#include <nlohmann/json.hpp>

#include <string>
#include <utility>
#include <vector>

namespace ecc_placeopt::flows {

using Json = nlohmann::ordered_json;
using DefaultTable = std::vector<std::pair<std::string, Json>>;

enum class FlowKind { PLACEMENT, STA, SIZING, BUFFERING, JOINT, PHYSICAL_ECO };

/// FlowKind(value).value
const char* flowKindValue(FlowKind kind);
/// FlowKind(str(value)); throws std::invalid_argument("'x' is not a valid FlowKind").
FlowKind parseFlowKind(const std::string& value);

const DefaultTable& PLACEMENT_DEFAULTS();
const DefaultTable& PLACEMENT_RECIPE_DEFAULTS();
const DefaultTable& COARSE_GP_DEFAULTS();
const DefaultTable& TIMING_OBJECTIVE_DEFAULTS();
const DefaultTable& TIMING_DRIVEN_PLACEMENT_DEFAULTS();
const DefaultTable& INFLATION_S5B1_DEFAULTS();
const DefaultTable& PIN2PIN_TIMING_PLACEMENT_DEFAULTS();
const DefaultTable& SIZING_DEFAULTS();
const DefaultTable& JOINT_DEFAULTS();
const DefaultTable& PROXIMAL_ALTERNATING_JOINT_DEFAULTS();
const DefaultTable& STAGED_SMOKE_JOINT_DEFAULTS();
const DefaultTable& SEGMENT_COUNT_DIRECT_JOINT_DEFAULTS();
const DefaultTable& DISCRETE_ALTERNATING_SIZING_BUFFERING_DEFAULTS();
const DefaultTable& STA_DEFAULTS();
const DefaultTable& BUFFERING_DEFAULTS();
const DefaultTable& SEGMENT_BUFFERING_DEFAULTS();
const DefaultTable& CANDIDATE_BUFFERING_DEFAULTS();

extern const char* const DISCRETE_ALTERNATING_SIZING_BUFFERING_PROFILE;
extern const char* const SEGMENT_JOINT_OVERFLOW_MILESTONE_SCHEDULE;
extern const char* const SEGMENT_JOINT_FIXED_WINDOW_SCHEDULE;

}  // namespace ecc_placeopt::flows
