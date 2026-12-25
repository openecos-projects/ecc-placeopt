// Port of dreamplace/ops/dct/dct2_fft2.py: DCT2, IDCT2, IDCT_IDXST and
// IDXST_IDCT (CPU).

#include <ecc_placeopt/ops/dct/dct2_fft2.h>
#include <ecc_placeopt/ops/dct/discrete_spectral_transform.h>

#include "utility/src/namespace.h"

DREAMPLACE_BEGIN_NAMESPACE
void dct2_fft2_forward(at::Tensor x, at::Tensor expkM, at::Tensor expkN, at::Tensor out, at::Tensor buf,
                       int num_threads);
void idct2_fft2_forward(at::Tensor x, at::Tensor expkM, at::Tensor expkN, at::Tensor out, at::Tensor buf,
                        int num_threads);
void idct_idxst_forward(at::Tensor x, at::Tensor expkM, at::Tensor expkN, at::Tensor out, at::Tensor buf,
                        int num_threads);
void idxst_idct_forward(at::Tensor x, at::Tensor expkM, at::Tensor expkN, at::Tensor out, at::Tensor buf,
                        int num_threads);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
void dct2_fft2_forward(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
void idct2_fft2_forward(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
void idct_idxst_forward(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
void idxst_idct_forward(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
}
#endif

namespace ecc_placeopt::ops::dct {

void Dct2Fft2Module::prepare(const torch::Tensor& x) {
  const int64_t M = x.size(-2);
  const int64_t N = x.size(-1);
  if (!expkM.defined() || expkM.size(-2) != M || expkM.scalar_type() != x.scalar_type() || expkM.device() != x.device()) {
    expkM = get_exact_expk(M, x.scalar_type(), x.device());
  }
  if (!expkN.defined() || expkN.size(-2) != N || expkN.scalar_type() != x.scalar_type() || expkN.device() != x.device()) {
    expkN = get_exact_expk(N, x.scalar_type(), x.device());
  }
  if (!out.defined() || out.device() != x.device() || out.scalar_type() != x.scalar_type()) {
    out = torch::empty({M, N}, x.options());
    buf = torch::empty({M, N / 2 + 1, 2}, x.options());
  }
}

torch::Tensor DCT2::forward(const torch::Tensor& x) {
  prepare(x);
#if ECC_PLACEOPT_HAS_CUDA
  if (x.is_cuda()) { DreamPlaceCuda::dct2_fft2_forward(x, expkM, expkN, out, buf); return out; }
#endif
  DREAMPLACE_NAMESPACE::dct2_fft2_forward(x, expkM, expkN, out, buf, torch::get_num_threads());
  return out;
}

torch::Tensor IDCT2::forward(const torch::Tensor& x) {
  prepare(x);
#if ECC_PLACEOPT_HAS_CUDA
  if (x.is_cuda()) { DreamPlaceCuda::idct2_fft2_forward(x, expkM, expkN, out, buf); return out; }
#endif
  DREAMPLACE_NAMESPACE::idct2_fft2_forward(x, expkM, expkN, out, buf, torch::get_num_threads());
  return out;
}

torch::Tensor IDCT_IDXST::forward(const torch::Tensor& x) {
  prepare(x);
#if ECC_PLACEOPT_HAS_CUDA
  if (x.is_cuda()) { DreamPlaceCuda::idct_idxst_forward(x, expkM, expkN, out, buf); return out; }
#endif
  DREAMPLACE_NAMESPACE::idct_idxst_forward(x, expkM, expkN, out, buf, torch::get_num_threads());
  return out;
}

torch::Tensor IDXST_IDCT::forward(const torch::Tensor& x) {
  prepare(x);
#if ECC_PLACEOPT_HAS_CUDA
  if (x.is_cuda()) { DreamPlaceCuda::idxst_idct_forward(x, expkM, expkN, out, buf); return out; }
#endif
  DREAMPLACE_NAMESPACE::idxst_idct_forward(x, expkM, expkN, out, buf, torch::get_num_threads());
  return out;
}

}  // namespace ecc_placeopt::ops::dct
