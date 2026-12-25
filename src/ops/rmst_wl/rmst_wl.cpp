// Port of dreamplace/ops/rmst_wl/rmst_wl.py: RmstWLFunction and RmstWL (CPU).

#include <ecc_placeopt/ops/rmst_wl/rmst_wl.h>
#include <ecc_placeopt/resource_paths.h>

#include "utility/src/namespace.h"

DREAMPLACE_BEGIN_NAMESPACE
int rmst_wl_forward(at::Tensor pos, at::Tensor flat_netpin, at::Tensor netpin_start, int ignore_net_degree,
                    int read_lut_flag, const char* POWVFILE, const char* POSTFILE, at::Tensor rmst_wl);
DREAMPLACE_END_NAMESPACE

namespace ecc_placeopt::ops {

RmstWL::RmstWL(torch::Tensor flat_netpin_, torch::Tensor netpin_start_, int64_t ignore_net_degree_,
               std::string POWVFILE_, std::string POSTFILE_)
    : flat_netpin(std::move(flat_netpin_)),
      netpin_start(std::move(netpin_start_)),
      ignore_net_degree(ignore_net_degree_ < 0 ? flat_netpin.numel() : ignore_net_degree_),
      POWVFILE(std::move(POWVFILE_)),
      POSTFILE(std::move(POSTFILE_)) {}

torch::Tensor RmstWL::forward(const torch::Tensor& pos, bool read_lut_flag) const {
  auto host_pos = pos.detach().cpu().contiguous().view(pos.numel());
  auto output = host_pos.new_empty({netpin_start.numel() - 1});
  DREAMPLACE_NAMESPACE::rmst_wl_forward(host_pos, flat_netpin.cpu(), netpin_start.cpu(),
                                        static_cast<int>(ignore_net_degree), read_lut_flag, POWVFILE.c_str(),
                                        POSTFILE.c_str(), output);
  return output.to(pos.device());
}

std::string flute_powv_file() { return (flute_lut_dir() / "POWV9.dat").string(); }
std::string flute_post_file() { return (flute_lut_dir() / "POST9.dat").string(); }

}  // namespace ecc_placeopt::ops
