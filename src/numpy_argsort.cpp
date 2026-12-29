// NumPy 2.4 npysort/quicksort.cpp:aquicksort_ and
// npysort_heapsort.h:aheapsort_, with its x86-simd-sort dispatch.
// NumPy copyright/license: thirdparty/numpy/LICENSE.txt.
#include <ecc_placeopt/numpy_compat.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace ecc_placeopt::numpy {
namespace detail {
#ifdef ECC_PLACEOPT_X86_ARGSORT
void argsort_avx512(float*, std::size_t*, std::size_t);
void argsort_avx512(double*, std::size_t*, std::size_t);
void argsort_avx2(float*, std::size_t*, std::size_t);
void argsort_avx2(double*, std::size_t*, std::size_t);
#endif
}  // namespace detail
namespace {
template <class T> bool less(T a, T b) { return a < b || (std::isnan(b) && !std::isnan(a)); }

template <class T> void heapsort(const T* values, std::size_t* order, std::ptrdiff_t count) {
  // Retain NumPy's one-based heap comparisons with an explicit index
  // translation, without forming a pointer before the allocation.
  auto at = [&](std::ptrdiff_t i) -> std::size_t& { return order[i - 1]; };
  auto sift = [&](std::ptrdiff_t root, std::ptrdiff_t size, std::size_t value) {
    auto i = root, j = root * 2;
    while (j <= size) {
      if (j < size && less(values[at(j)], values[at(j + 1)])) ++j;
      if (!less(values[value], values[at(j)])) break;
      at(i) = at(j); i = j; j += j;
    }
    at(i) = value;
  };
  for (auto root = count >> 1; root > 0; --root) sift(root, count, at(root));
  for (; count > 1;) {
    auto value = at(count); at(count) = at(1); --count;
    sift(1, count, value);
  }
}

template <class T> void scalar_argsort(const T* values, std::size_t* order, std::size_t count) {
  if (count < 2) return;
  auto* left = order;
  auto* right = order + count - 1;
  std::array<std::size_t*, sizeof(std::size_t) * 8 * 2> stack;
  std::array<int, sizeof(std::size_t) * 8 * 2> depths;
  std::size_t sp = 0, dp = 0;
  int depth = 0;
  for (auto size = count; size >>= 1;) depth += 2;
  for (;;) {
    if (depth < 0) heapsort(values, left, right - left + 1);
    else {
      while (right - left > 15) {
        auto* middle = left + ((right - left) >> 1);
        if (less(values[*middle], values[*left])) std::swap(*middle, *left);
        if (less(values[*right], values[*middle])) std::swap(*right, *middle);
        if (less(values[*middle], values[*left])) std::swap(*middle, *left);
        auto pivot = values[*middle];
        auto* i = left; auto* j = right - 1;
        std::swap(*middle, *j);
        for (;;) {
          do { ++i; } while (less(values[*i], pivot));
          do { --j; } while (less(pivot, values[*j]));
          if (i >= j) break;
          std::swap(*i, *j);
        }
        std::swap(*i, *(right - 1));
        if (i - left < right - i) { stack[sp++] = i + 1; stack[sp++] = right; right = i - 1; }
        else { stack[sp++] = left; stack[sp++] = i - 1; left = i + 1; }
        depths[dp++] = --depth;
      }
      for (auto* i = left + 1; i <= right; ++i) {
        const auto index = *i;
        const auto value = values[index];
        auto* j = i;
        while (j > left && less(value, values[*(j - 1)])) { *j = *(j - 1); --j; }
        *j = index;
      }
    }
    if (!sp) break;
    right = stack[--sp]; left = stack[--sp]; depth = depths[--dp];
  }
}

template <class T> std::vector<std::size_t> sort(const std::vector<T>& input) {
  std::vector<std::size_t> order(input.size());
  std::iota(order.begin(), order.end(), 0);
  if (input.size() < 2) return order;
#ifdef ECC_PLACEOPT_X86_ARGSORT
  static const int cpu_init = (__builtin_cpu_init(), 0);
  (void)cpu_init;
  auto values = input;
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
      __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("popcnt")) {
    detail::argsort_avx512(values.data(), order.data(), order.size());
    return order;
  }
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")) {
    detail::argsort_avx2(values.data(), order.data(), order.size());
    return order;
  }
#endif
  scalar_argsort(input.data(), order.data(), order.size());
  return order;
}
}  // namespace

std::vector<std::size_t> argsort(const std::vector<float>& values) { return sort(values); }
std::vector<std::size_t> argsort(const std::vector<double>& values) { return sort(values); }
}  // namespace ecc_placeopt::numpy
