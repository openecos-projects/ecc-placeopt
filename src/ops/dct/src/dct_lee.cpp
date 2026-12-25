/**
 * @file   dct_lee.cpp
 * @author Yibo Lin
 * @date   Oct 2018
 */

#include "dct.h"
#include "dct_lee_cpu.h"

DREAMPLACE_BEGIN_NAMESPACE

void dct_lee_precompute_dct_cos(int N, at::Tensor out) {
  out.resize_(N);

  DREAMPLACE_DISPATCH_FLOATING_TYPES(
      out, "dct_lee_precompute_dct_cos", [&] {
        lee::precompute_dct_cos<scalar_t>(
            DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t), N);
      });
}

void dct_lee_precompute_idct_cos(int N, at::Tensor out) {
  out.resize_(N);

  DREAMPLACE_DISPATCH_FLOATING_TYPES(
      out, "dct_lee_precompute_idct_cos", [&] {
        lee::precompute_idct_cos<scalar_t>(
            DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t), N);
      });
}

void dct_lee_forward(at::Tensor x, at::Tensor cos, at::Tensor buf,
                     at::Tensor out, int num_threads = at::get_num_threads()) {
  CHECK_CPU(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CPU(cos);
  CHECK_CONTIGUOUS(cos);

  auto N = x.size(-1);
  auto M = x.numel() / N;

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "dct_lee_forward", [&] {
    lee::dct(DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t),
             DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t),
             DREAMPLACE_TENSOR_DATA_PTR(buf, scalar_t),
             DREAMPLACE_TENSOR_DATA_PTR(cos, scalar_t), M, N, num_threads);
  });

  out.mul_(2.0 / N);
}

void idct_lee_forward(at::Tensor x, at::Tensor cos, at::Tensor buf,
                      at::Tensor out, int num_threads = at::get_num_threads()) {
  CHECK_CPU(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CPU(cos);
  CHECK_CONTIGUOUS(cos);

  auto N = x.size(-1);
  auto M = x.numel() / N;

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "idct_lee_forward", [&] {
    lee::idct(DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t),
              DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t),
              DREAMPLACE_TENSOR_DATA_PTR(buf, scalar_t),
              DREAMPLACE_TENSOR_DATA_PTR(cos, scalar_t), M, N, num_threads);
  });

  out.mul_(2);
}

void dst_lee_forward(at::Tensor x, at::Tensor expk, at::Tensor buf,
                     at::Tensor out, int num_threads = at::get_num_threads()) {
  auto N = x.size(-1);
  auto M = x.numel() / N;

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "dst_lee_forward", [&] {
    // std::cout << "x\n" << x << "\n";
    buf.copy_(x);
    negateOddEntries<scalar_t>(DREAMPLACE_TENSOR_DATA_PTR(buf, scalar_t), M, N,
                               num_threads);

    dct_lee_forward(buf, expk, buf, out, num_threads);
    // std::cout << "y\n" << y << "\n";

    computeFlip<scalar_t>(DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t), M, N,
                          DREAMPLACE_TENSOR_DATA_PTR(buf, scalar_t),
                          num_threads);
  });

  out.copy_(buf);
}

void idst_lee_forward(at::Tensor x, at::Tensor expk, at::Tensor buf,
                      at::Tensor out, int num_threads = at::get_num_threads()) {
  auto N = x.size(-1);
  auto M = x.numel() / N;

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "idst_lee_forward", [&] {
    // std::cout << "x\n" << x << "\n";
    computeFlip<scalar_t>(DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t), M, N,
                          DREAMPLACE_TENSOR_DATA_PTR(buf, scalar_t),
                          num_threads);

    idct_lee_forward(buf, expk, buf, out, num_threads);
    // std::cout << "y\n" << y << "\n";

    negateOddEntries<scalar_t>(DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t), M, N,
                               num_threads);
    // std::cout << "z\n" << y << "\n";
  });
}

void dct2_lee_forward(at::Tensor x, at::Tensor cos0, at::Tensor cos1,
                      at::Tensor buf, at::Tensor out,
                      int num_threads = at::get_num_threads()) {
  CHECK_CPU(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CPU(cos0);
  CHECK_CONTIGUOUS(cos0);
  CHECK_CPU(cos1);
  CHECK_CONTIGUOUS(cos1);

  // 1D DCT to columns

  // std::cout << "x\n" << x << "\n";
  auto N = x.size(-1);
  auto M = x.numel() / N;

  out.resize_({M, N});
  buf.resize_({M, N});

  dct_lee_forward(x, cos1, out, buf, num_threads);

  // 1D DCT to rows
  out.resize_({N, M});
  out.copy_(buf.transpose(-2, -1));
  buf.resize_({N, M});

  dct_lee_forward(out, cos0, out, buf, num_threads);

  out.resize_({M, N});
  out.copy_(buf.transpose_(-2, -1));
}

void idct2_lee_forward(at::Tensor x, at::Tensor cos0, at::Tensor cos1,
                       at::Tensor buf, at::Tensor out,
                       int num_threads = at::get_num_threads()) {
  CHECK_CPU(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CPU(cos0);
  CHECK_CONTIGUOUS(cos0);
  CHECK_CPU(cos1);
  CHECK_CONTIGUOUS(cos1);

  // 1D DCT to columns

  // std::cout << "x\n" << x << "\n";
  auto N = x.size(-1);
  auto M = x.numel() / N;

  out.resize_({M, N});
  buf.resize_({M, N});

  idct_lee_forward(x, cos1, out, buf, num_threads);

  // 1D DCT to rows
  out.resize_({N, M});
  out.copy_(buf.transpose(-2, -1));
  buf.resize_({N, M});

  idct_lee_forward(out, cos0, out, buf, num_threads);

  out.resize_({M, N});
  out.copy_(buf.transpose(-2, -1));
}

void idxct_lee_forward(at::Tensor x, at::Tensor cos, at::Tensor buf,
                       at::Tensor out,
                       int num_threads = at::get_num_threads()) {
  auto N = x.size(-1);
  auto M = x.numel() / N;

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "idxct_lee_forward", [&] {
    idct_lee_forward(x, cos, buf, out, num_threads);

    // std::cout << __func__ << " z\n" << z << "\n";

    addX0AndScale<scalar_t>(DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t), M, N,
                            DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t),
                            num_threads);
  });
}

void idxst_lee_forward(at::Tensor x, at::Tensor cos, at::Tensor buf,
                       at::Tensor out,
                       int num_threads = at::get_num_threads()) {
  auto N = x.size(-1);
  auto M = x.numel() / N;

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x, "idxst_lee_forward", [&] {
    // std::cout << "x\n" << x << "\n";
    computeFlipAndShift<scalar_t>(DREAMPLACE_TENSOR_DATA_PTR(x, scalar_t), M, N,
                                  DREAMPLACE_TENSOR_DATA_PTR(buf, scalar_t),
                                  num_threads);

    idct_lee_forward(buf, cos, buf, out, num_threads);
    out.mul_(0.5);
    // std::cout << "y\n" << y << "\n";

    negateOddEntries<scalar_t>(DREAMPLACE_TENSOR_DATA_PTR(out, scalar_t), M, N,
                               num_threads);
    // std::cout << "z\n" << y << "\n";
  });
}

void idcct2_lee_forward(at::Tensor x, at::Tensor cos0, at::Tensor cos1,
                        at::Tensor buf0, at::Tensor buf1, at::Tensor out,
                        int num_threads = at::get_num_threads()) {
  CHECK_CPU(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CPU(cos0);
  CHECK_CONTIGUOUS(cos0);
  CHECK_CPU(cos1);
  CHECK_CONTIGUOUS(cos1);

  auto N = x.size(-1);
  auto M = x.numel() / N;

  // two buffers are required to keep make sure no additional allocation of
  // memory

  // idxct for rows

  idxct_lee_forward(x, cos1, buf0, out, num_threads);

  // idxct for columns

  buf0.resize_({N, M});
  buf0.copy_(out.transpose(-2, -1));
  buf1.resize_({N, M});
  out.resize_({N, M});

  idxct_lee_forward(buf0, cos0, out, buf1, num_threads);

  out.resize_({M, N});
  out.copy_(buf1.transpose(-2, -1));
}

void idcst2_lee_forward(at::Tensor x, at::Tensor cos0, at::Tensor cos1,
                        at::Tensor buf0, at::Tensor buf1, at::Tensor out,
                        int num_threads = at::get_num_threads()) {
  CHECK_CPU(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CPU(cos0);
  CHECK_CONTIGUOUS(cos0);
  CHECK_CPU(cos1);
  CHECK_CONTIGUOUS(cos1);

  auto N = x.size(-1);
  auto M = x.numel() / N;

  // two buffers are required to keep make sure no additional allocation of
  // memory

  // idxst for rows

  idxst_lee_forward(x, cos1, buf0, out, num_threads);

  // idxct for columns

  buf0.resize_({N, M});
  buf0.copy_(out.transpose(-2, -1));
  buf1.resize_({N, M});
  out.resize_({N, M});

  idxct_lee_forward(buf0, cos0, out, buf1, num_threads);

  out.resize_({M, N});
  out.copy_(buf1.transpose(-2, -1));
}

void idsct2_lee_forward(at::Tensor x, at::Tensor cos0, at::Tensor cos1,
                        at::Tensor buf0, at::Tensor buf1, at::Tensor out,
                        int num_threads = at::get_num_threads()) {
  CHECK_CPU(x);
  CHECK_CONTIGUOUS(x);
  CHECK_CPU(cos0);
  CHECK_CONTIGUOUS(cos0);
  CHECK_CPU(cos1);
  CHECK_CONTIGUOUS(cos1);

  auto N = x.size(-1);
  auto M = x.numel() / N;

  // two buffers are required to keep make sure no additional allocation of
  // memory

  // idxst for rows

  idxct_lee_forward(x, cos1, buf0, out, num_threads);

  // idxct for columns

  buf0.resize_({N, M});
  buf0.copy_(out.transpose(-2, -1));
  buf1.resize_({N, M});
  out.resize_({N, M});

  idxst_lee_forward(buf0, cos0, out, buf1, num_threads);

  out.resize_({M, N});
  out.copy_(buf1.transpose(-2, -1));
}

DREAMPLACE_END_NAMESPACE

