#pragma once

/// @file numpy_compat.h
/// @brief Bit-exact reproductions of the NumPy primitives the placement setup
/// depends on, so C++ initial state equals the Python baseline exactly.
///
/// - LegacyRandom: numpy.random.seed + numpy.random.normal/uniform (legacy
///   RandomState: MT19937, 53-bit doubles, polar Box-Muller with the second
///   deviate cached).
/// - pairwise_sum: numpy's add.reduce for contiguous float arrays (8-way
///   unrolled pairwise summation, block 128), accumulating in T.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ecc_placeopt::numpy {

class LegacyRandom {
 public:
  explicit LegacyRandom(uint32_t seed) { this->seed(seed); }

  /// numpy.random.seed(seed)
  void seed(uint32_t seed);
  /// random_sample(): [0, 1) with 53 bits
  double random_double();
  /// standard_normal() (legacy gauss with cached deviate)
  double gauss();
  /// normal(loc, scale) = loc + scale * gauss()
  double normal(double loc, double scale) { return loc + scale * gauss(); }
  /// uniform(low, high) = low + (high - low) * random_sample()
  double uniform(double low, double high) { return low + (high - low) * random_double(); }

 private:
  uint32_t next_u32();
  void twist();

  uint32_t state_[624];
  int index_ = 624;
  bool has_gauss_ = false;
  double gauss_ = 0.0;
};

/// numpy.add.reduce over a contiguous array of T, result in T.
template <typename T>
T pairwise_sum(const T* data, std::size_t n);

template <typename T>
T pairwise_sum(const std::vector<T>& values) {
  return pairwise_sum(values.data(), values.size());
}

/// NumPy 2.4 default argsort, including its CPU-dependent ordering of ties.
std::vector<std::size_t> argsort(const std::vector<float>& values);
std::vector<std::size_t> argsort(const std::vector<double>& values);

}  // namespace ecc_placeopt::numpy
