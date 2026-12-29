// NumPy 2.4 x86_simd_argsort.dispatch.cpp's AVX512_SKX specialization.
// Include all standard headers BEFORE enabling AVX-512 target options and wrap
// x86-simd-sort in an anonymous namespace so zero EVEX/VEX instructions leak
// into global/weak COMDAT symbols shared with baseline x86-64 translation units.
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

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,avx512f,avx512dq,avx512vl,popcnt")
#endif

namespace {
#include "x86simdsort-static-incl.h"
}  // namespace

namespace ecc_placeopt::numpy::detail {
__attribute__((visibility("default")))
void argsort_avx512(float* values, std::size_t* order, std::size_t count) {
  x86simdsortStatic::argsort(values, order, count, true);
}
__attribute__((visibility("default")))
void argsort_avx512(double* values, std::size_t* order, std::size_t count) {
  x86simdsortStatic::argsort(values, order, count, true);
}
}  // namespace ecc_placeopt::numpy::detail

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
