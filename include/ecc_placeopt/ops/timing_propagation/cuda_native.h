#pragma once

#include <torch/types.h>
#include <vector>

#if ECC_PLACEOPT_HAS_CUDA
std::vector<at::Tensor> lut_indexed_cuda(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> buffer_lut_indexed_cuda(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> smooth_scatter_cuda(at::Tensor, at::Tensor, at::Tensor, double, bool,
                                        std::vector<at::Tensor>);
std::vector<at::Tensor> hard_scatter_forward_cuda(at::Tensor, at::Tensor, at::Tensor, bool);
std::vector<at::Tensor> hard_scatter_backward_cuda(at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, bool);
std::vector<at::Tensor> cell_aat_forward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, std::vector<at::Tensor>, bool, double, bool);
at::Tensor cell_aat_values_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, std::vector<at::Tensor>, bool, double);
std::vector<at::Tensor> cell_aat_backward_cuda(at::Tensor, at::Tensor, at::Tensor, int64_t,
                                           std::vector<at::Tensor>);
std::vector<at::Tensor> net_aat_forward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, double);
std::vector<at::Tensor> net_aat_backward_cuda(at::Tensor, at::Tensor, at::Tensor, int64_t,
    std::vector<at::Tensor>, bool, bool);
std::vector<at::Tensor> buffer_interpolate_forward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> buffer_interpolate_backward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> timing_lanes_forward_cuda(at::Tensor, std::vector<at::Tensor>,
    std::vector<at::Tensor>, bool, double, std::vector<at::Tensor>);
std::vector<at::Tensor> timing_lanes_backward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    std::vector<at::Tensor>, bool);
at::Tensor lut_2d_forward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> lut_2d_backward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                           at::Tensor, at::Tensor, at::Tensor, at::Tensor);
at::Tensor lut_2d_build_coefficients_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
at::Tensor lut_2d_coeff_forward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> lut_2d_coeff_backward_cuda(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                                 at::Tensor, at::Tensor, at::Tensor, at::Tensor);
#endif
