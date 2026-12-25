/**
 * @file   dct_cuda.cpp
 * @author Yibo Lin
 * @date   Jun 2018
 */
#include "dct_cuda.h"

DREAMPLACE_BEGIN_NAMESPACE

at::Tensor dct_forward(at::Tensor x, at::Tensor expk) {
  CHECK_CUDA(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CUDA(expk);
  CHECK_CONTIGUOUS(expk);

  auto N = x.size(-1);
  auto M = x.numel() / N;

  // std::cout << "x\n" << x << "\n";
  // auto x_reorder = at::empty_like(x);
  auto x_reorder = at::empty({M, N}, x.options());

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "dct_forward", [&] {
    computeReorderCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t), M, N,
        DREAMPLACE_TENSOR_DATA_PTR(x_reorder, scalar_t));
    // std::cout << "x_reorder\n" << x_reorder << "\n";

    auto y = at::rfft(x_reorder, 1, false, true);
    y.mul_(1.0 / N);
    // std::cout << "y\n" << y << "\n";

    // re-use x_reorder as output
    computeMulExpkCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(y, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(expk, scalar_t), M, N,
        DREAMPLACE_TENSOR_DATA_PTR(x_reorder, scalar_t));
    // std::cout << "z\n" << z << "\n";
  });

  return x_reorder;
}

at::Tensor idct_forward(at::Tensor x, at::Tensor expk) {
  CHECK_CUDA(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CUDA(expk);
  CHECK_CONTIGUOUS(expk);

  auto N = x.size(-1);
  auto M = x.numel() / N;

  // std::cout << "x\n" << x << "\n";
  // vk = 0.5*W_{4N}^{k} (c[k] - c[N-k])
  // vk is hermitian symmetric, only fill in half
  auto v = at::empty({M * N + std::max(M, N)}, x.options())
               .resize_({M, N / 2 + 1, 2});

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "idct_forward", [&] {
    computeVkCudaLauncher<scalar_t>(DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t),
                                    DREAMPLACE_TENSOR_DATA_PTR(expk, scalar_t),
                                    M, N,
                                    DREAMPLACE_TENSOR_DATA_PTR(v, scalar_t));

    // std::cout << "x_reorder\n" << x_reorder << "\n";

    // y is real now
    auto y = at::irfft(v, 1, false, true, {N});

    // std::cout << "y\n" << y << "\n";

    // std::cout << "expk\n" << expk << "\n";
    // auto z = at::empty_like(x);
    // auto z = at::empty({M, N}, x.options());
    // reuse v
    v.resize_({M, N});
    computeReorderReverseCudaLauncher(DREAMPLACE_TENSOR_DATA_PTR(y, scalar_t),
                                      M, N,
                                      DREAMPLACE_TENSOR_DATA_PTR(v, scalar_t));
    // std::cout << "z\n" << z << "\n";
    // this is to match python implementation
    // normal way should be multiply by 0.25*N
    v.mul_(0.5 * N);
  });

  return v;
}

at::Tensor dct2_forward(at::Tensor x, at::Tensor expk0, at::Tensor expk1) {
  CHECK_CUDA(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CUDA(expk0);
  CHECK_CONTIGUOUS(expk0);
  CHECK_CUDA(expk1);
  CHECK_CONTIGUOUS(expk1);

  // 1D DCT to columns

  // std::cout << "x\n" << x << "\n";
  auto N = x.size(-1);
  auto M = x.numel() / N;
  auto x_reorder = at::empty({M, N}, x.options());

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "dct2_forward", [&] {
    computeReorderCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t), M, N,
        DREAMPLACE_TENSOR_DATA_PTR(x_reorder, scalar_t));

    // std::cout << "x_reorder\n" << x_reorder << "\n";

    auto y = at::rfft(x_reorder, 1, false, true);
    // y.mul_(1.0/N);
    // std::cout << "y\n" << y << "\n";

    // re-use x_reorder as output
    // std::cout << "expk1\n" << expk1 << "\n";
    computeMulExpkCudaLauncher(DREAMPLACE_TENSOR_DATA_PTR(y, scalar_t),
                               DREAMPLACE_TENSOR_DATA_PTR(expk1, scalar_t), M,
                               N,
                               DREAMPLACE_TENSOR_DATA_PTR(x_reorder, scalar_t));
    // std::cout << "z\n" << x_reorder << "\n";

    // 1D DCT to rows
    auto xt = x_reorder.transpose(-2, -1).contiguous();
    // std::cout << "xt\n" << xt << "\n";
    // I do not want to allocate memory another time
    // x_reorder = at::empty_like(xt);
    x_reorder = x_reorder.view_as(xt);
    computeReorderCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(xt, scalar_t), N, M,
        DREAMPLACE_TENSOR_DATA_PTR(x_reorder, scalar_t));

    // std::cout << "x_reorder\n" << x_reorder << "\n";

    y = at::rfft(x_reorder, 1, false, true);
    // y.mul_(1.0/M);
    // std::cout << "y\n" << y << "\n";

    // re-use x_reorder as output
    // std::cout << "expk0\n" << expk0 << "\n";
    computeMulExpkCudaLauncher(DREAMPLACE_TENSOR_DATA_PTR(y, scalar_t),
                               DREAMPLACE_TENSOR_DATA_PTR(expk0, scalar_t), N,
                               M,
                               DREAMPLACE_TENSOR_DATA_PTR(x_reorder, scalar_t));

    x_reorder.mul_(1.0 / (M * N));
    x_reorder.transpose_(-2, -1);
  });

  return x_reorder.contiguous();
}

at::Tensor idct2_forward(at::Tensor x, at::Tensor expk0, at::Tensor expk1) {
  CHECK_CUDA(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CUDA(expk0);
  CHECK_CONTIGUOUS(expk0);
  CHECK_CUDA(expk1);
  CHECK_CONTIGUOUS(expk1);

  auto N = x.size(-1);
  auto M = x.numel() / N;

  // 1D DCT to columns

  // std::cout << "x\n" << x << "\n";
  // vk = 0.5*W_{4N}^{k} (c[k] - c[N-k])
  // vk is hermitian symmetric, only fill in half
  auto v = at::empty({M * N + std::max(M, N)}, x.options())
               .resize_({M, N / 2 + 1, 2});

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "idct2_forward", [&] {
    computeVkCudaLauncher<scalar_t>(DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t),
                                    DREAMPLACE_TENSOR_DATA_PTR(expk1, scalar_t),
                                    M, N,
                                    DREAMPLACE_TENSOR_DATA_PTR(v, scalar_t));

    // std::cout << "expk1\n" << expk1 << "\n";

    auto y = at::irfft(v, 1, false, true, {N});
    // y.mul_(0.25*N);

    // std::cout << "y\n" << y << "\n";

    // std::cout << "expk\n" << expk << "\n";
    // auto z = at::empty_like(x);
    // auto z = at::empty({M, N}, x.options());
    // reuse v
    v.resize_({M, N});
    computeReorderReverseCudaLauncher(DREAMPLACE_TENSOR_DATA_PTR(y, scalar_t),
                                      M, N,
                                      DREAMPLACE_TENSOR_DATA_PTR(v, scalar_t));
    // std::cout << "z\n" << z << "\n";

    // 1D DCT to rows
    auto xt = v.transpose(-2, -1).contiguous();
    // std::cout << "xt\n" << xt << "\n";
    // vk = 0.5*W_{4N}^{k} (c[k] - c[N-k])
    // reuse v
    v.resize_({N, M / 2 + 1, 2});
    computeVkCudaLauncher<scalar_t>(DREAMPLACE_TENSOR_DATA_PTR(xt, scalar_t),
                                    DREAMPLACE_TENSOR_DATA_PTR(expk0, scalar_t),
                                    N, M,
                                    DREAMPLACE_TENSOR_DATA_PTR(v, scalar_t));

    // std::cout << "expk0\n" << expk0 << "\n";
    // std::cout << "v\n" << v << "\n";

    y = at::irfft(v, 1, false, true, {M});
    // y.mul_(0.25*M);

    // std::cout << "y\n" << y << "\n";

    // I do not want to allocate memory another time
    v.resize_({N, M});
    computeReorderReverseCudaLauncher(DREAMPLACE_TENSOR_DATA_PTR(y, scalar_t),
                                      N, M,
                                      DREAMPLACE_TENSOR_DATA_PTR(v, scalar_t));
    // std::cout << "z\n" << z << "\n";

    // this is to match python implementation
    // normal way should be multiply by 0.25*0.25*M*N
    v.mul_(0.25 * M * N);
    v.transpose_(-2, -1);
  });

  return v.contiguous();
}

DREAMPLACE_END_NAMESPACE

