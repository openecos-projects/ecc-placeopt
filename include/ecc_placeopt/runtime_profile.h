#pragma once

#include <cstdint>

namespace ecc_placeopt {

// Opt-in, CPU wall-clock observation. Scopes never inspect tensors or alter
// execution. Each JSON row records a call path, inclusive time, and time with
// nested observed scopes removed. Unobserved work remains in its parent.
class RuntimeProfileSession {
 public:
  RuntimeProfileSession();
  ~RuntimeProfileSession();
  RuntimeProfileSession(const RuntimeProfileSession&) = delete;
  RuntimeProfileSession& operator=(const RuntimeProfileSession&) = delete;
 private:
  bool enabled_ = false;
};

class ScopedRuntimeProfile {
 public:
  explicit ScopedRuntimeProfile(const char* name);
  ~ScopedRuntimeProfile();
  ScopedRuntimeProfile(const ScopedRuntimeProfile&) = delete;
  ScopedRuntimeProfile& operator=(const ScopedRuntimeProfile&) = delete;
 private:
  bool enabled_ = false;
};

}  // namespace ecc_placeopt

#define ECC_PLACEOPT_PROFILE_JOIN_(a, b) a##b
#define ECC_PLACEOPT_PROFILE_JOIN(a, b) ECC_PLACEOPT_PROFILE_JOIN_(a, b)
#define ECC_PLACEOPT_PROFILE_SCOPE(name) \
  ::ecc_placeopt::ScopedRuntimeProfile ECC_PLACEOPT_PROFILE_JOIN(ecc_profile_scope_, __LINE__)(name)
