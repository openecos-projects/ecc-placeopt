#ifndef DREAMPLACE_DCT2_FFT2_ODD_H
#define DREAMPLACE_DCT2_FFT2_ODD_H

#include "utility/src/torch.h"

DREAMPLACE_BEGIN_NAMESPACE

namespace detail {

inline void validate_dct2_fft2_inputs(const at::Tensor& x,
                                      const at::Tensor& expkM,
                                      const at::Tensor& expkN,
                                      const at::Tensor& out,
                                      const at::Tensor& buf) {
  TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(1) > 0,
              "dct2_fft2 expects a non-empty 2D tensor, got shape ", x.sizes());
  const int64_t M = x.size(0);
  const int64_t N = x.size(1);
  TORCH_CHECK(expkM.dim() == 2 && expkM.size(0) == M && expkM.size(1) == 2,
              "dct2_fft2 expkM shape mismatch: expected [", M, ", 2], got ", expkM.sizes());
  TORCH_CHECK(expkN.dim() == 2 && expkN.size(0) == N && expkN.size(1) == 2,
              "dct2_fft2 expkN shape mismatch: expected [", N, ", 2], got ", expkN.sizes());
  TORCH_CHECK(out.dim() == 2 && out.size(0) == M && out.size(1) == N,
              "dct2_fft2 out shape mismatch: expected [", M, ", ", N, "], got ", out.sizes());
  TORCH_CHECK(buf.dim() == 3 && buf.size(0) == M && buf.size(1) == N / 2 + 1 && buf.size(2) == 2,
              "dct2_fft2 buf shape mismatch: expected [", M, ", ", N / 2 + 1, ", 2], got ", buf.sizes());
}

// 1D DCT-II along last dim with scaling 2/N matching dct2_fft2:
//   Y[m, k] = (2/N) * sum_{n=0}^{N-1} X[m, n] * cos(pi * k * (n + 0.5) / N)
// Works deterministically and race-free for any positive N (odd or even) on CPU and CUDA.
inline at::Tensor dct1d_last_dim_2n(const at::Tensor& x, const at::Tensor& expk) {
  const int64_t M = x.size(0);
  const int64_t N = x.size(1);
  auto x_pad = at::zeros({M, 2 * N}, x.options());
  x_pad.slice(1, 0, N).copy_(x);
  auto spec = at::view_as_real(at::fft_rfft(x_pad, c10::nullopt, -1, "backward")).slice(1, 0, N);
  auto re = spec.select(-1, 0);
  auto im = spec.select(-1, 1);
  auto c = expk.select(-1, 0).unsqueeze(0);  // cos(pi * k / (2N))
  auto s = expk.select(-1, 1).unsqueeze(0);  // -sin(pi * k / (2N))
  return (re * c - im * s).mul(2.0 / static_cast<double>(N));
}

// 1D IDCT-II along last dim with scaling matching idct2_fft2:
//   Z[m, n] = X[m, 0] + 2 * sum_{k=1}^{N-1} X[m, k] * cos(pi * k * (n + 0.5) / N)
// Works deterministically and race-free for any positive N (odd or even) on CPU and CUDA.
inline at::Tensor idct1d_last_dim_2n(const at::Tensor& x, const at::Tensor& expk) {
  const int64_t M = x.size(0);
  const int64_t N = x.size(1);
  auto spectrum = at::zeros({M, N + 1, 2}, x.options());
  auto c = expk.select(-1, 0).unsqueeze(0);  // cos(pi * k / (2N))
  auto s = expk.select(-1, 1).unsqueeze(0);  // -sin(pi * k / (2N))
  spectrum.slice(1, 0, N).select(-1, 0).copy_(x * c);
  spectrum.slice(1, 0, N).select(-1, 1).copy_(x * (-s));
  auto y = at::fft_irfft(at::view_as_complex(spectrum), 2 * N, -1, "backward");
  return y.slice(1, 0, N).mul(2.0 * static_cast<double>(N));
}

// 1D IDXST along last dim with scaling matching idct_idxst / idxst_idct:
//   Z[m, n] = 2 * sum_{k=1}^{N-1} X[m, k] * sin(pi * k * (n + 0.5) / N)
// Works deterministically and race-free for any positive N (odd or even) on CPU and CUDA.
inline at::Tensor idxst1d_last_dim_2n(const at::Tensor& x, const at::Tensor& expk) {
  const int64_t M = x.size(0);
  const int64_t N = x.size(1);
  auto spectrum = at::zeros({M, N + 1, 2}, x.options());
  if (N > 1) {
    auto x1 = x.slice(1, 1, N);
    auto c1 = expk.slice(0, 1, N).select(-1, 0).unsqueeze(0);  // cos(pi * k / (2N))
    auto s1 = expk.slice(0, 1, N).select(-1, 1).unsqueeze(0);  // -sin(pi * k / (2N))
    // (-j) * exp(+j * pi * k / (2N)) = sin(theta) - j * cos(theta) = (-s) + j * (-c)
    spectrum.slice(1, 1, N).select(-1, 0).copy_(x1 * (-s1));
    spectrum.slice(1, 1, N).select(-1, 1).copy_(x1 * (-c1));
  }
  auto y = at::fft_irfft(at::view_as_complex(spectrum), 2 * N, -1, "backward");
  return y.slice(1, 0, N).mul(2.0 * static_cast<double>(N));
}

inline at::Tensor dct2_separable_2n(const at::Tensor& x, const at::Tensor& expkM, const at::Tensor& expkN) {
  auto tmp = dct1d_last_dim_2n(x, expkN);
  return dct1d_last_dim_2n(tmp.transpose(0, 1).contiguous(), expkM).transpose(0, 1).contiguous();
}

inline at::Tensor idct2_separable_2n(const at::Tensor& x, const at::Tensor& expkM, const at::Tensor& expkN) {
  auto tmp = idct1d_last_dim_2n(x, expkN);
  return idct1d_last_dim_2n(tmp.transpose(0, 1).contiguous(), expkM).transpose(0, 1).contiguous();
}

inline at::Tensor idct_idxst_separable_2n(const at::Tensor& x, const at::Tensor& expkM, const at::Tensor& expkN) {
  auto tmp = idxst1d_last_dim_2n(x, expkN);
  return idct1d_last_dim_2n(tmp.transpose(0, 1).contiguous(), expkM).transpose(0, 1).contiguous();
}

inline at::Tensor idxst_idct_separable_2n(const at::Tensor& x, const at::Tensor& expkM, const at::Tensor& expkN) {
  auto tmp = idct1d_last_dim_2n(x, expkN);
  return idxst1d_last_dim_2n(tmp.transpose(0, 1).contiguous(), expkM).transpose(0, 1).contiguous();
}

}  // namespace detail

DREAMPLACE_END_NAMESPACE

#endif
