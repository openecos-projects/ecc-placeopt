// NumPy 2.4 x86_simd_argsort.dispatch.cpp's AVX2 specialization.
#include <ecc_placeopt/numpy_compat.h>
#include "x86simdsort-static-incl.h"

namespace ecc_placeopt::numpy::detail {
void argsort_avx2(float* values, std::size_t* order, std::size_t count) {
  x86simdsortStatic::argsort(values, order, count, true);
}
void argsort_avx2(double* values, std::size_t* order, std::size_t count) {
  x86simdsortStatic::argsort(values, order, count, true);
}
}  // namespace ecc_placeopt::numpy::detail
