#pragma once

#include "utility/src/torch.h"

std::vector<at::Tensor> lut_indexed_cpu(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> buffer_lut_indexed_cpu(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor);

std::vector<at::Tensor> smooth_scatter_cpu(at::Tensor, at::Tensor, at::Tensor, double, bool,
                                        std::vector<at::Tensor>);
std::vector<at::Tensor> hard_scatter_forward_cpu(at::Tensor, at::Tensor, at::Tensor, bool);
std::vector<at::Tensor> hard_scatter_backward_cpu(at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, bool);
std::vector<at::Tensor> cell_aat_forward_cpu(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, std::vector<at::Tensor>, bool, double, bool);
at::Tensor cell_aat_values_cpu(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, std::vector<at::Tensor>, bool, double);
std::vector<at::Tensor> cell_aat_action_values_cpu(at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, std::vector<at::Tensor>, bool, bool, double);
std::vector<at::Tensor> cell_aat_action_backward_cpu(at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    std::vector<at::Tensor>, int64_t, bool, double);
std::vector<at::Tensor> cell_aat_backward_cpu(at::Tensor, at::Tensor, at::Tensor, int64_t,
                                           std::vector<at::Tensor>);
std::vector<at::Tensor> net_aat_forward_cpu(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, double);
std::vector<at::Tensor> net_aat_backward_cpu(at::Tensor, at::Tensor, at::Tensor, int64_t,
    std::vector<at::Tensor>, bool, bool);
std::vector<at::Tensor> buffer_interpolate_forward_cpu(at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> buffer_interpolate_backward_cpu(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor);
std::vector<at::Tensor> timing_lanes_forward_cpu(at::Tensor, std::vector<at::Tensor>,
    std::vector<at::Tensor>, bool, double, std::vector<at::Tensor>);
std::vector<at::Tensor> timing_lanes_backward_cpu(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    std::vector<at::Tensor>, bool);

