#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "utility/src/torch.h"
#include "utility/src/utils.h"
#include "independent_set_matching/src/hungarian_cpu.h"

namespace {

int fail(const char* message) {
  std::fprintf(stderr, "test_hungarian failed: %s\n", message);
  return 1;
}

template <typename T>
bool verify_assignment(const std::vector<T>& cost, int n, double expected_cost) {
  std::vector<int> sol(n, -1);
  DreamPlace::HungarianAlgorithmCPULauncher<T> solver;
  const T total = solver.run(cost.data(), sol.data(), n);
  std::vector<bool> seen(n, false);
  for (int r = 0; r < n; ++r) {
    if (sol[r] < 0 || sol[r] >= n || seen[sol[r]]) {
      return false;
    }
    seen[sol[r]] = true;
  }
  return std::abs(static_cast<double>(total) - expected_cost) < 1e-6;
}

}  // namespace

int main() {
  // 1x1 matrix.
  if (!verify_assignment<double>({42.5}, 1, 42.5)) {
    return fail("1x1 case");
  }
  // Standard 4x4 assignment: optimal choices (0,1)=1, (1,0)=2, (2,2)=1, (3,3)=3 -> 7.
  const std::vector<double> cost4 = {
      9.0, 1.0, 7.0, 5.0,
      2.0, 8.0, 6.0, 4.0,
      5.0, 7.0, 1.0, 9.0,
      6.0, 5.0, 8.0, 3.0,
  };
  if (!verify_assignment<double>(cost4, 4, 7.0)) {
    return fail("4x4 double case");
  }
  // Negative & floating-point costs (float).
  const std::vector<float> cost3 = {
      -1.5f, 2.0f, 3.0f,
      4.0f, -2.5f, 1.0f,
      3.0f, 5.0f, -3.5f,
  };
  if (!verify_assignment<float>(cost3, 3, -7.5)) {
    return fail("3x3 negative float case");
  }
  // Infinity / large edge handling.
  constexpr double kInf = std::numeric_limits<double>::infinity();
  const std::vector<double> cost_inf = {
      kInf, 2.0, 9.0,
      1.0, kInf, 8.0,
      7.0, 6.0, 3.0,
  };
  if (!verify_assignment<double>(cost_inf, 3, 6.0)) {
    return fail("3x3 infinity edge case");
  }
  return 0;
}
