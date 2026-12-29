/**
 * File              : rmst_wl.cpp
 * Author            : Yibo Lin <yibolin@pku.edu.cn>
 * Date              : 06.20.2018
 * Last Modified Date: 07.20.2023
 * Last Modified By  : Yibo Lin <yibolin@pku.edu.cn>
 */
#include "utility/src/torch.h"
#include "utility/src/utils.h"

#include <flute.hpp>

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
int computeRMSTWLLauncher(const T* x, const T* y, const int* flat_netpin,
                          const int* netpin_start, const int ignore_net_degree,
                          int num_nets, int read_lut_flag, const char* POWVFILE,
                          const char* POSTFILE, T* rmst_wl);

int rmst_wl_forward(at::Tensor pos, at::Tensor flat_netpin,
                    at::Tensor netpin_start, int ignore_net_degree,
                    int read_lut_flag, const char* POWVFILE,
                    const char* POSTFILE, at::Tensor rmst_wl) {
  CHECK_FLAT_CPU(pos);
  CHECK_EVEN(pos);
  CHECK_CONTIGUOUS(pos);
  CHECK_FLAT_CPU(flat_netpin);
  CHECK_CONTIGUOUS(flat_netpin);
  CHECK_FLAT_CPU(netpin_start);
  CHECK_CONTIGUOUS(netpin_start);
  CHECK_FLAT_CPU(rmst_wl);
  CHECK_CONTIGUOUS(rmst_wl);

  int ret = 0;
  DREAMPLACE_DISPATCH_FLOATING_TYPES(pos, "computeRMSTWLLauncher", [&] {
    computeRMSTWLLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t) + pos.numel() / 2,
        DREAMPLACE_TENSOR_DATA_PTR(flat_netpin, int),
        DREAMPLACE_TENSOR_DATA_PTR(netpin_start, int), ignore_net_degree,
        netpin_start.numel() - 1, read_lut_flag, POWVFILE, POSTFILE,
        DREAMPLACE_TENSOR_DATA_PTR(rmst_wl, scalar_t));
  });
  return ret;
}

template <typename T>
int computeRMSTWLLauncher(const T* x, const T* y, const int* flat_netpin,
                          const int* netpin_start, const int ignore_net_degree,
                          int num_nets, int read_lut_flag, const char* POWVFILE,
                          const char* POSTFILE, T* rmst_wl) {
  // read look-up table for flute
  if (read_lut_flag) {
    ::flute::readLUT(POWVFILE, POSTFILE);
  }
  // temporary store x and y positions
  std::vector<::flute::DType> vx(ignore_net_degree, 0);
  std::vector<::flute::DType> vy(ignore_net_degree, 0);
  constexpr double scale = 1000.0;  // scale factor, flute only supports integer
  for (int i = 0; i < num_nets; ++i) {
    int degree = netpin_start[i + 1] - netpin_start[i];
    // ignore large degree nets
    if (degree >= ignore_net_degree) {
      rmst_wl[i] = 0;
      continue;
    }

    std::fill(vx.begin(), vx.begin() + degree, 0);
    std::fill(vy.begin(), vy.begin() + degree, 0);
    ::flute::DType min_x = std::numeric_limits<::flute::DType>::max();
    ::flute::DType min_y = std::numeric_limits<::flute::DType>::max();
    for (int j = netpin_start[i], k = 0; j < netpin_start[i + 1]; ++j, ++k) {
      vx[k] = static_cast<::flute::DType>(std::llround(static_cast<double>(x[flat_netpin[j]]) * scale));
      vy[k] = static_cast<::flute::DType>(std::llround(static_cast<double>(y[flat_netpin[j]]) * scale));
      if (vx[k] < min_x) min_x = vx[k];
      if (vy[k] < min_y) min_y = vy[k];
    }
    for (int k = 0; k < degree; ++k) {
      vx[k] -= min_x;
      vy[k] -= min_y;
    }
    // printf("net %d degree %d\n", i, degree);
    ::flute::DType wl = ::flute::flute_wl(degree, vx.data(), vy.data(), ACCURACY);
    // printf("net %d wl %g\n", i, wl/(double)scale);
    rmst_wl[i] = static_cast<T>(static_cast<double>(wl) / scale);
  }

  return 0;
}

DREAMPLACE_END_NAMESPACE

