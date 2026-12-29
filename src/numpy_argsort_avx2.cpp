// NumPy 2.4 x86_simd_argsort.dispatch.cpp's AVX2 specialization.
// Compiled with -mavx2 -mpopcnt -fvisibility=hidden -fvisibility-inlines-hidden
// and wrapped in an anonymous namespace so zero AVX2 instructions leak into
// global/weak COMDAT symbols shared with baseline x86-64 translation units.
#include <ecc_placeopt/numpy_compat.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
#include "x86simdsort-static-incl.h"
}  // namespace

namespace ecc_placeopt::numpy::detail {
__attribute__((visibility("default")))
void argsort_avx2(float* values, std::size_t* order, std::size_t count) {
  x86simdsortStatic::argsort(values, order, count, true);
}
__attribute__((visibility("default")))
void argsort_avx2(double* values, std::size_t* order, std::size_t count) {
  x86simdsortStatic::argsort(values, order, count, true);
}
}  // namespace ecc_placeopt::numpy::detail
