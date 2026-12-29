// Reference values produced by the reference Python environment
// (numpy 2.4.0): np.random.seed(3000); np.random.normal(105.5, 0.211, 3) and
// sums of float32 arange data.

#include <ecc_placeopt/numpy_compat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

template <typename T>
int check_argsort(const std::vector<T>& values, const char* label) {
  const auto order = ecc_placeopt::numpy::argsort(values);
  if (order.size() != values.size()) {
    std::fprintf(stderr, "argsort(%s): size mismatch %zu vs %zu\n", label, order.size(), values.size());
    return 1;
  }
  std::vector<uint8_t> seen(values.size(), 0);
  for (std::size_t idx : order) {
    if (idx >= values.size() || seen[idx]) {
      std::fprintf(stderr, "argsort(%s): invalid permutation index %zu\n", label, idx);
      return 1;
    }
    seen[idx] = 1;
  }
  bool seen_nan = false;
  for (std::size_t i = 0; i < order.size(); ++i) {
    const T v = values[order[i]];
    if (std::isnan(v)) {
      seen_nan = true;
      continue;
    }
    if (seen_nan) {
      std::fprintf(stderr, "argsort(%s): non-NaN appeared after NaN at %zu\n", label, i);
      return 1;
    }
    if (i > 0) {
      const T prev = values[order[i - 1]];
      if (v < prev) {
        std::fprintf(stderr, "argsort(%s): out of order at %zu\n", label, i);
        return 1;
      }
    }
  }
  return 0;
}

}  // namespace

int main() {
  int failures = 0;
  ecc_placeopt::numpy::LegacyRandom rng(3000);
  const double expected[3] = {106.05497328641263, 105.56997502339912, 105.29162910606193};
  for (double value : expected) {
    double got = rng.normal(105.5, 0.211);
    if (got != value) {
      std::fprintf(stderr, "normal: got %.17g expected %.17g\n", got, value);
      ++failures;
    }
  }
  // np.sum(np.arange(n, dtype=np.float32) * np.float32(0.1)) for n = 1000, 20000
  for (auto [n, value] : {std::pair<int, float>{1000, 49950.0f}, std::pair<int, float>{20000, 19999000.0f}}) {
    std::vector<float> data(n);
    for (int i = 0; i < n; ++i) data[i] = static_cast<float>(i) * 0.1f;
    float got = ecc_placeopt::numpy::pairwise_sum(data);
    if (got != value) {
      std::fprintf(stderr, "sum(%d): got %.9g expected %.9g\n", n, got, value);
      ++failures;
    }
  }

  // PO-FLOWS P0-6: verify dispatched argsort (AVX-512 / AVX2 / scalar) across sizes, ties, and NaNs.
  failures += check_argsort(std::vector<float>{}, "f32_empty");
  failures += check_argsort(std::vector<double>{}, "f64_empty");
  failures += check_argsort(std::vector<float>{3.5f}, "f32_single");
  failures += check_argsort(std::vector<double>{-0.0, 0.0, std::numeric_limits<double>::quiet_NaN(),
                                                -std::numeric_limits<double>::infinity(),
                                                std::numeric_limits<double>::infinity(), 1.0, 1.0},
                            "f64_special");
  for (std::size_t n : {std::size_t{7}, std::size_t{64}, std::size_t{1024}, std::size_t{4096}}) {
    std::vector<float> vf(n);
    std::vector<double> vd(n);
    for (std::size_t i = 0; i < n; ++i) {
      const double val = rng.normal(0.0, 10.0);
      vf[i] = static_cast<float>(i % 13 == 0 ? 0.0 : val);
      vd[i] = (i % 17 == 0) ? -1.5 : val;
    }
    if (n >= 64) {
      vf[n / 3] = std::numeric_limits<float>::quiet_NaN();
      vd[n / 2] = std::numeric_limits<double>::quiet_NaN();
    }
    failures += check_argsort(vf, "f32_random");
    failures += check_argsort(vd, "f64_random");
  }
  return failures == 0 ? 0 : 1;
}
