// Compatibility shim for CUDA 12.x + glibc >= 2.41:
// glibc 2.41+ declares C23 cospi/sinpi/rsqrt with noexcept(true) in
// <bits/mathcalls.h>, conflicting with CUDA 12.x <crt/math_functions.h>.
// Suppress only the C23 IEC 60559 ext block during nvcc (__CUDACC__) passes.
#ifdef __CUDACC__
#  pragma push_macro("__GLIBC_USE_IEC_60559_FUNCS_EXT_C23")
#  undef __GLIBC_USE_IEC_60559_FUNCS_EXT_C23
#  define __GLIBC_USE_IEC_60559_FUNCS_EXT_C23 0
#  include_next <bits/mathcalls.h>
#  pragma pop_macro("__GLIBC_USE_IEC_60559_FUNCS_EXT_C23")
#else
#  include_next <bits/mathcalls.h>
#endif
