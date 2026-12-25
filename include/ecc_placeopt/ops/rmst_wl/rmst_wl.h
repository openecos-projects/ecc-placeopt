#pragma once

/// @file rmst_wl.h
/// @brief dreamplace/ops/rmst_wl/rmst_wl.py: rectilinear Steiner tree
/// wirelength per net with FLUTE. CPU links rmst_wl_cpp. The Function has no
/// backward; the kernel is called directly.

#include <torch/torch.h>

#include <string>

namespace ecc_placeopt::ops {

class RmstWL {
 public:
  /// ignore_net_degree < 0 stands for Python None (flat_netpin.numel()).
  RmstWL(torch::Tensor flat_netpin, torch::Tensor netpin_start, int64_t ignore_net_degree, std::string POWVFILE,
         std::string POSTFILE);

  /// Wirelength of each net from pin locations (x array, then y array).
  /// read_lut_flag makes the kernel load the FLUTE tables.
  torch::Tensor forward(const torch::Tensor& pos, bool read_lut_flag) const;

  torch::Tensor flat_netpin, netpin_start;
  int64_t ignore_net_degree;
  std::string POWVFILE, POSTFILE;
};

/// The FLUTE lookup tables shipped with the build (thirdparty/flute/lut.ICCAD2015).
std::string flute_powv_file();
std::string flute_post_file();

}  // namespace ecc_placeopt::ops
