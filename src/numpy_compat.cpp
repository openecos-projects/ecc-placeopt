// Bit-exact NumPy primitives. MT19937 and the legacy gauss follow numpy's
// randomkit/legacy distributions; pairwise_sum follows numpy's
// pairwise_sum (loops_utils.h.src) for contiguous input.

#include <ecc_placeopt/numpy_compat.h>

#include <cmath>

namespace ecc_placeopt::numpy {

void LegacyRandom::seed(uint32_t seed) {
  state_[0] = seed;
  for (int i = 1; i < 624; ++i) {
    state_[i] = 1812433253u * (state_[i - 1] ^ (state_[i - 1] >> 30)) + static_cast<uint32_t>(i);
  }
  index_ = 624;
  has_gauss_ = false;
  gauss_ = 0.0;
}

void LegacyRandom::twist() {
  for (int k = 0; k < 624; ++k) {
    uint32_t y = (state_[k] & 0x80000000u) | (state_[(k + 1) % 624] & 0x7fffffffu);
    state_[k] = state_[(k + 397) % 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
  }
  index_ = 0;
}

uint32_t LegacyRandom::next_u32() {
  if (index_ >= 624) {
    twist();
  }
  uint32_t y = state_[index_++];
  y ^= y >> 11;
  y ^= (y << 7) & 0x9d2c5680u;
  y ^= (y << 15) & 0xefc60000u;
  y ^= y >> 18;
  return y;
}

double LegacyRandom::random_double() {
  uint32_t a = next_u32() >> 5;
  uint32_t b = next_u32() >> 6;
  return (a * 67108864.0 + b) / 9007199254740992.0;
}

double LegacyRandom::gauss() {
  if (has_gauss_) {
    has_gauss_ = false;
    return gauss_;
  }
  double x1, x2, r2;
  do {
    x1 = 2.0 * random_double() - 1.0;
    x2 = 2.0 * random_double() - 1.0;
    r2 = x1 * x1 + x2 * x2;
  } while (r2 >= 1.0 || r2 == 0.0);
  double f = std::sqrt(-2.0 * std::log(r2) / r2);
  gauss_ = f * x1;
  has_gauss_ = true;
  return f * x2;
}

namespace {

constexpr std::size_t kBlock = 128;

template <typename T>
T pairwise(const T* a, std::size_t n) {
  if (n < 8) {
    T res = T(0);
    for (std::size_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= kBlock) {
    T r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    std::size_t i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    }
    T res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  std::size_t n2 = n / 2;
  n2 -= n2 % 8;
  return pairwise(a, n2) + pairwise(a + n2, n - n2);
}

}  // namespace

template <typename T>
T pairwise_sum(const T* data, std::size_t n) {
  // numpy reduces with an initial 0 identity only for n == 0.
  return n == 0 ? T(0) : pairwise(data, n);
}

template float pairwise_sum<float>(const float*, std::size_t);
template double pairwise_sum<double>(const double*, std::size_t);

}  // namespace ecc_placeopt::numpy
