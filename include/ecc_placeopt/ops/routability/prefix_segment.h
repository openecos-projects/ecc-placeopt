#pragma once

/// @file prefix_segment.h
/// @brief Exact 1D row/col prefix-sum scatter, suffix-sum force gather, and
///        Soft-L 2-pin candidate path scoring for H/V routing segments.

#include <torch/torch.h>

#include <utility>

namespace ecc_placeopt::ops::prefix_segment {

/// Whether a compiled prefix_segment backend is available for the given device.
bool has_backend(const torch::Device& device);

/// Exact 1D prefix-sum demand scatter into (density_h, density_v) of shape [num_bins_x, num_bins_y].
std::pair<torch::Tensor, torch::Tensor> scatter_hv(
    const torch::Tensor& segment_pos, const torch::Tensor& segment_size_x,
    const torch::Tensor& segment_size_y, const torch::Tensor& ratio,
    const torch::Tensor& segment_is_horizontal, double xl, double yl,
    double bin_size_x, double bin_size_y, int64_t num_bins_x, int64_t num_bins_y,
    bool deterministic_flag = true, const torch::Tensor& offset_x = {},
    const torch::Tensor& offset_y = {});

/// Exact 1D suffix-sum force gather returning grad_pos of same shape as segment_pos.
torch::Tensor gather_hv(
    const torch::Tensor& grad_output, const torch::Tensor& field_map_x_h,
    const torch::Tensor& field_map_y_h, const torch::Tensor& field_map_x_v,
    const torch::Tensor& field_map_y_v, const torch::Tensor& segment_pos,
    const torch::Tensor& segment_size_x, const torch::Tensor& segment_size_y,
    const torch::Tensor& ratio, const torch::Tensor& segment_is_horizontal,
    double xl, double yl, double bin_size_x, double bin_size_y,
    int64_t num_bins_x, int64_t num_bins_y, const torch::Tensor& offset_x = {},
    const torch::Tensor& offset_y = {});

/// Exact 1D suffix-sum Soft-L 2-pin candidate path integrals (cost_h_first, cost_v_first).
std::pair<torch::Tensor, torch::Tensor> score_soft_2pin(
    const torch::Tensor& x1, const torch::Tensor& y1,
    const torch::Tensor& x2, const torch::Tensor& y2,
    const torch::Tensor& cost_map_h, const torch::Tensor& cost_map_v,
    double xl, double yl, double bin_size_x, double bin_size_y,
    double wire_width_h, double wire_width_v, int64_t num_bins_x,
    int64_t num_bins_y);

}  // namespace ecc_placeopt::ops::prefix_segment
