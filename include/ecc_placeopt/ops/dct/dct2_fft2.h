#pragma once

/// @file dct2_fft2.h
/// @brief dreamplace/ops/dct/dct2_fft2.py: 2D DCT, IDCT, IDCT(IDXST) and
/// IDXST(IDCT) based on 2D FFT. CPU links dct2_fft2_cpp.
///
/// The Python Functions define no backward and are only called inside other
/// ops' forward, so the modules call the kernels directly. Each module keeps
/// its output buffer and returns it on every call, as Python does: a result
/// is overwritten by the next call of the same module.

#include <torch/torch.h>

namespace ecc_placeopt::ops::dct {

/// Shared state of DCT2, IDCT2, IDCT_IDXST and IDXST_IDCT.
class Dct2Fft2Module {
 public:
  explicit Dct2Fft2Module(torch::Tensor expkM = {}, torch::Tensor expkN = {})
      : expkM(std::move(expkM)), expkN(std::move(expkN)) {}

  torch::Tensor expkM, expkN, out, buf;

 protected:
  /// Recompute expk on size or dtype change and allocate out/buf once.
  void prepare(const torch::Tensor& x);
};

class DCT2 : public Dct2Fft2Module {
 public:
  using Dct2Fft2Module::Dct2Fft2Module;
  torch::Tensor forward(const torch::Tensor& x);
};

class IDCT2 : public Dct2Fft2Module {
 public:
  using Dct2Fft2Module::Dct2Fft2Module;
  torch::Tensor forward(const torch::Tensor& x);
};

class IDCT_IDXST : public Dct2Fft2Module {
 public:
  using Dct2Fft2Module::Dct2Fft2Module;
  torch::Tensor forward(const torch::Tensor& x);
};

class IDXST_IDCT : public Dct2Fft2Module {
 public:
  using Dct2Fft2Module::Dct2Fft2Module;
  torch::Tensor forward(const torch::Tensor& x);
};

}  // namespace ecc_placeopt::ops::dct
