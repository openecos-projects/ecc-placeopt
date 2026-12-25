#pragma once

#include <ecc_placeopt/params.h>
#include <torch/torch.h>

namespace ecc_placeopt::ops {
torch::Tensor poly12_forward(torch::Tensor coeff, torch::Tensor libcell_main_id, torch::Tensor arc_offset,
    torch::Tensor vt, torch::Tensor size, torch::Tensor input_slew, torch::Tensor out_cap);

torch::Tensor piecewise_size_forward(torch::Tensor size_table, torch::Tensor arc_table, torch::Tensor size_count,
    torch::Tensor trans_tables, torch::Tensor cap_tables, torch::Tensor lut_values,
    torch::Tensor trans_dims, torch::Tensor cap_dims, torch::Tensor size, torch::Tensor input_slew,
    torch::Tensor out_cap, const std::string& boundary_mode = "extrapolate");
void reset_piecewise_size_backend_profile();
Params::Json get_piecewise_size_backend_profile();
}  // namespace ecc_placeopt::ops
