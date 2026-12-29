/**
 * @file   dct2_fft2_cuda.cpp
 * @author Zixuan Jiang, Jiaqi Gu
 * @date   Apr 2019
 * @brief  All the transforms in this file are implemented based on 2D FFT.
 *      Each transfrom has three steps, 1) preprocess, 2) 2d fft or 2d ifft, 3)
 * postprocess.
 */

#include "dct2_fft2_cuda.h"
#include "dct2_fft2_odd.h"

DREAMPLACE_BEGIN_NAMESPACE

void dct2_fft2_forward(at::Tensor x, at::Tensor expkM, at::Tensor expkN,
                       at::Tensor out, at::Tensor buf) {
  CHECK_CUDA(x);
  CHECK_CUDA(expkM);
  CHECK_CUDA(expkN);
  CHECK_CUDA(out);
  CHECK_CUDA(buf);

  CHECK_CONTIGUOUS(x);
  CHECK_CONTIGUOUS(expkM);
  CHECK_CONTIGUOUS(expkN);
  CHECK_CONTIGUOUS(out);
  CHECK_CONTIGUOUS(buf);

  detail::validate_dct2_fft2_inputs(x, expkM, expkN, out, buf);
  auto M = x.size(0);
  auto N = x.size(1);
  if ((M & 1) != 0 || (N & 1) != 0) {
    out.copy_(detail::dct2_separable_2n(x, expkM, expkN));
    return;
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "dct2_fft2_forward", [&] {
    dct2dPreprocessCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t), M, N);

    buf = at::rfft(out, 2, false, true);

    dct2dPostprocessCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(buf, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t), M, N,
        DREAMPLACE_TENSOR_DATA_PTR(expkM, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(expkN, scalar_t));
  });
}

void idct2_fft2_forward(at::Tensor x, at::Tensor expkM, at::Tensor expkN,
                        at::Tensor out, at::Tensor buf) {
  CHECK_CUDA(x);
  CHECK_CUDA(expkM);
  CHECK_CUDA(expkN);
  CHECK_CUDA(out);
  CHECK_CUDA(buf);

  CHECK_CONTIGUOUS(x);
  CHECK_CONTIGUOUS(expkM);
  CHECK_CONTIGUOUS(expkN);
  CHECK_CONTIGUOUS(out);
  CHECK_CONTIGUOUS(buf);

  detail::validate_dct2_fft2_inputs(x, expkM, expkN, out, buf);
  auto M = x.size(0);
  auto N = x.size(1);
  if ((M & 1) != 0 || (N & 1) != 0) {
    out.copy_(detail::idct2_separable_2n(x, expkM, expkN));
    return;
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "idct2_fft2_forward", [&] {
    idct2_fft2PreprocessCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(buf, scalar_t), M, N,
        DREAMPLACE_TENSOR_DATA_PTR(expkM, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(expkN, scalar_t));

    auto y = at::irfft(buf, 2, false, true, {{M, N}});

    idct2_fft2PostprocessCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(y, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t), M, N);
  });
}

void idct_idxst_forward(at::Tensor x, at::Tensor expkM, at::Tensor expkN,
                        at::Tensor out, at::Tensor buf) {
  CHECK_CUDA(x);
  CHECK_CUDA(expkM);
  CHECK_CUDA(expkN);
  CHECK_CUDA(out);
  CHECK_CUDA(buf);

  CHECK_CONTIGUOUS(x);
  CHECK_CONTIGUOUS(expkM);
  CHECK_CONTIGUOUS(expkN);
  CHECK_CONTIGUOUS(out);
  CHECK_CONTIGUOUS(buf);

  detail::validate_dct2_fft2_inputs(x, expkM, expkN, out, buf);
  auto M = x.size(0);
  auto N = x.size(1);
  if ((M & 1) != 0 || (N & 1) != 0) {
    out.copy_(detail::idct_idxst_separable_2n(x, expkM, expkN));
    return;
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "idct_idxst_forward", [&] {
    idct_idxstPreprocessCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(buf, scalar_t), M, N,
        DREAMPLACE_TENSOR_DATA_PTR(expkM, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(expkN, scalar_t));

    auto y = at::irfft(buf, 2, false, true, {{M, N}});

    idct_idxstPostprocessCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(y, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t), M, N);
  });
}

void idxst_idct_forward(at::Tensor x, at::Tensor expkM, at::Tensor expkN,
                        at::Tensor out, at::Tensor buf) {
  CHECK_CUDA(x);
  CHECK_CUDA(expkM);
  CHECK_CUDA(expkN);
  CHECK_CUDA(out);
  CHECK_CUDA(buf);

  CHECK_CONTIGUOUS(x);
  CHECK_CONTIGUOUS(expkM);
  CHECK_CONTIGUOUS(expkN);
  CHECK_CONTIGUOUS(out);
  CHECK_CONTIGUOUS(buf);

  detail::validate_dct2_fft2_inputs(x, expkM, expkN, out, buf);
  auto M = x.size(0);
  auto N = x.size(1);
  if ((M & 1) != 0 || (N & 1) != 0) {
    out.copy_(detail::idxst_idct_separable_2n(x, expkM, expkN));
    return;
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "idxst_idct_forward", [&] {
    idxst_idctPreprocessCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(buf, scalar_t), M, N,
        DREAMPLACE_TENSOR_DATA_PTR(expkM, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(expkN, scalar_t));

    auto y = at::irfft(buf, 2, false, true, {{M, N}});

    idxst_idctPostprocessCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(y, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t), M, N);
  });
}

DREAMPLACE_END_NAMESPACE

