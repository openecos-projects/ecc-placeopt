// Reference values produced by the reference Python environment
// (numpy 2.4.0): np.random.seed(3000); np.random.normal(105.5, 0.211, 3) and
// sums of float32 arange data.

#include <ecc_placeopt/numpy_compat.h>

#include <cstdio>
#include <vector>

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
  return failures == 0 ? 0 : 1;
}
