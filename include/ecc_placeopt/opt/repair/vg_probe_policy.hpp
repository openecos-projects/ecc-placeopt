// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ecc_placeopt::opt {

// Selects the VG queue and plan search. Outer timing and legality checks
// remain the same for all policies.
enum class VgProbePolicy { kLegacy, kPrefilter, kPerNet, kJoint };

}  // namespace ecc_placeopt::opt
