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
  TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(1) > 0,
              "Dct2Fft2Module expects a non-empty 2D tensor, got shape ", x.sizes());
  const int64_t M = x.size(0);
  const int64_t N = x.size(1);
  if (!expkM.defined() || expkM.dim() != 2 || expkM.size(0) != M || expkM.size(1) != 2
      || expkM.scalar_type() != x.scalar_type() || expkM.device() != x.device() || !expkM.is_contiguous()) {
    expkM = get_exact_expk(M, x.scalar_type(), x.device());
  }
  if (!expkN.defined() || expkN.dim() != 2 || expkN.size(0) != N || expkN.size(1) != 2
      || expkN.scalar_type() != x.scalar_type() || expkN.device() != x.device() || !expkN.is_contiguous()) {
    expkN = get_exact_expk(N, x.scalar_type(), x.device());
  }
  const int64_t buf_cols = N / 2 + 1;
  if (!out.defined() || out.dim() != 2 || out.size(0) != M || out.size(1) != N
      || out.device() != x.device() || out.scalar_type() != x.scalar_type() || !out.is_contiguous()) {
    out = torch::zeros({M, N}, x.options());
  }
  if (!buf.defined() || buf.dim() != 3 || buf.size(0) != M || buf.size(1) != buf_cols || buf.size(2) != 2
      || buf.device() != x.device() || buf.scalar_type() != x.scalar_type() || !buf.is_contiguous()) {
    buf = torch::zeros({M, buf_cols, 2}, x.options());
  }
}

torch::Tensor DCT2::forward(const torch::Tensor& x) {
  auto xc = x.contiguous();
  prepare(xc);
#if ECC_PLACEOPT_HAS_CUDA
  if (xc.is_cuda()) { DreamPlaceCuda::dct2_fft2_forward(xc, expkM, expkN, out, buf); return out; }
#endif
  DREAMPLACE_NAMESPACE::dct2_fft2_forward(xc, expkM, expkN, out, buf, torch::get_num_threads());
  return out;
}

torch::Tensor IDCT2::forward(const torch::Tensor& x) {
  auto xc = x.contiguous();
  prepare(xc);
#if ECC_PLACEOPT_HAS_CUDA
  if (xc.is_cuda()) { DreamPlaceCuda::idct2_fft2_forward(xc, expkM, expkN, out, buf); return out; }
#endif
  DREAMPLACE_NAMESPACE::idct2_fft2_forward(xc, expkM, expkN, out, buf, torch::get_num_threads());
  return out;
}

torch::Tensor IDCT_IDXST::forward(const torch::Tensor& x) {
  auto xc = x.contiguous();
  prepare(xc);
#if ECC_PLACEOPT_HAS_CUDA
  if (xc.is_cuda()) { DreamPlaceCuda::idct_idxst_forward(xc, expkM, expkN, out, buf); return out; }
#endif
  DREAMPLACE_NAMESPACE::idct_idxst_forward(xc, expkM, expkN, out, buf, torch::get_num_threads());
  return out;
}

torch::Tensor IDXST_IDCT::forward(const torch::Tensor& x) {
  auto xc = x.contiguous();
  prepare(xc);
#if ECC_PLACEOPT_HAS_CUDA
  if (xc.is_cuda()) { DreamPlaceCuda::idxst_idct_forward(xc, expkM, expkN, out, buf); return out; }
#endif
  DREAMPLACE_NAMESPACE::idxst_idct_forward(xc, expkM, expkN, out, buf, torch::get_num_threads());
  return out;
}

}  // namespace ecc_placeopt::ops::dct
