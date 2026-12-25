// Port of net_subgraph_timing/src/net_subgraph_timing.cpp's CPU segment-count
// transfer forward/backward, using the same scalar arithmetic and traversal.
// Only binding return types changed; the copied kernel files stay unmodified.
#include <ecc_placeopt/ops/net_subgraph_timing/segment_count_transfer.h>

#include <torch/csrc/autograd/custom_function.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {
namespace {

void check_cpu_1d_contiguous(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.device().is_cpu(), name, " must be a CPU tensor");
  TORCH_CHECK(tensor.dim() == 1, name, " must be 1-D");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

std::vector<int64_t> tensor_to_i64_vector(const at::Tensor& tensor, const char* name) {
  check_cpu_1d_contiguous(tensor, name);
  std::vector<int64_t> values(static_cast<size_t>(tensor.numel()));
  if (tensor.scalar_type() == at::kInt) {
    const int32_t* data = tensor.data_ptr<int32_t>();
    for (int64_t i = 0; i < tensor.numel(); ++i) {
      values[static_cast<size_t>(i)] = static_cast<int64_t>(data[i]);
    }
  } else if (tensor.scalar_type() == at::kLong) {
    const int64_t* data = tensor.data_ptr<int64_t>();
    for (int64_t i = 0; i < tensor.numel(); ++i) {
      values[static_cast<size_t>(i)] = data[i];
    }
  } else {
    TORCH_CHECK(false, name, " must be int32 or int64");
  }
  return values;
}

void check_float_like(
    const at::Tensor& tensor,
    const char* name,
    at::ScalarType scalar_type) {
  check_cpu_1d_contiguous(tensor, name);
  TORCH_CHECK(tensor.scalar_type() == scalar_type, name, " dtype mismatch");
}

void check_cpu_2d_contiguous(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.device().is_cpu(), name, " must be a CPU tensor");
  TORCH_CHECK(tensor.dim() == 2, name, " must be 2-D");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_float_2d_like(
    const at::Tensor& tensor,
    const char* name,
    at::ScalarType scalar_type) {
  check_cpu_2d_contiguous(tensor, name);
  TORCH_CHECK(tensor.scalar_type() == scalar_type, name, " dtype mismatch");
}

void check_cpu_3d_contiguous(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.device().is_cpu(), name, " must be a CPU tensor");
  TORCH_CHECK(tensor.dim() == 3, name, " must be 3-D");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_float_3d_like(
    const at::Tensor& tensor,
    const char* name,
    at::ScalarType scalar_type) {
  check_cpu_3d_contiguous(tensor, name);
  TORCH_CHECK(tensor.scalar_type() == scalar_type, name, " dtype mismatch");
}

void check_integer_1d_contiguous(const at::Tensor& tensor, const char* name) {
  check_cpu_1d_contiguous(tensor, name);
  TORCH_CHECK(
      tensor.scalar_type() == at::kLong || tensor.scalar_type() == at::kInt,
      name,
      " must be int32 or int64");
}

template <typename scalar_t>
int64_t find_axis_hi(
    const scalar_t* axis,
    const int64_t count,
    const scalar_t point) {
  if (count <= 1) {
    return 0;
  }
  if (point < axis[0]) {
    return 1;
  }
  if (point >= axis[count - 1]) {
    return count - 1;
  }
  int64_t lo = 0;
  int64_t hi = count;
  while (hi - lo > 1) {
    const int64_t mid = (hi + lo) / 2;
    if (point >= axis[mid]) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

template <typename scalar_t>
scalar_t interp_size_1d(
    const scalar_t* values,
    const int64_t size_count,
    const scalar_t bsu) {
  if (size_count <= 1) {
    return values[0];
  }
  const scalar_t clipped = std::min(
      std::max(bsu, static_cast<scalar_t>(0)),
      static_cast<scalar_t>(size_count - 1));
  const int64_t lo = static_cast<int64_t>(std::floor(clipped));
  const int64_t hi = std::min<int64_t>(lo + 1, size_count - 1);
  const scalar_t alpha = clipped - static_cast<scalar_t>(lo);
  return (static_cast<scalar_t>(1) - alpha) * values[lo] + alpha * values[hi];
}

template <typename scalar_t>
scalar_t interp_size_1d_slope(
    const scalar_t* values,
    const int64_t size_count,
    const scalar_t bsu) {
  if (size_count <= 1) {
    return static_cast<scalar_t>(0);
  }
  if (bsu < static_cast<scalar_t>(0) ||
      bsu > static_cast<scalar_t>(size_count - 1)) {
    return static_cast<scalar_t>(0);
  }
  const scalar_t clipped = std::min(
      std::max(bsu, static_cast<scalar_t>(0)),
      static_cast<scalar_t>(size_count - 1));
  const int64_t lo = static_cast<int64_t>(std::floor(clipped));
  const int64_t hi = std::min<int64_t>(lo + 1, size_count - 1);
  return values[hi] - values[lo];
}

template <typename scalar_t>
scalar_t lookup_lut_3d(
    const scalar_t* table,
    const int64_t size_count,
    const int64_t slew_count,
    const int64_t load_count,
    const scalar_t* slew_axis,
    const scalar_t* load_axis,
    const scalar_t bsu,
    const scalar_t input_slew,
    const scalar_t output_load) {
  TORCH_CHECK(size_count > 0, "LUT size axis must be non-empty");
  TORCH_CHECK(slew_count > 0, "LUT slew axis must be non-empty");
  TORCH_CHECK(load_count > 0, "LUT load axis must be non-empty");
  const int64_t slew_hi = find_axis_hi(slew_axis, slew_count, input_slew);
  const int64_t slew_lo = slew_count <= 1 ? 0 : slew_hi - 1;
  const int64_t load_hi = find_axis_hi(load_axis, load_count, output_load);
  const int64_t load_lo = load_count <= 1 ? 0 : load_hi - 1;
  const scalar_t slew_alpha =
      slew_count <= 1
          ? static_cast<scalar_t>(0)
          : (input_slew - slew_axis[slew_lo]) /
                (slew_axis[slew_hi] - slew_axis[slew_lo]);
  const scalar_t load_alpha =
      load_count <= 1
          ? static_cast<scalar_t>(0)
          : (output_load - load_axis[load_lo]) /
                (load_axis[load_hi] - load_axis[load_lo]);

  const scalar_t clipped_bsu = std::min(
      std::max(bsu, static_cast<scalar_t>(0)),
      static_cast<scalar_t>(size_count - 1));
  const int64_t size_lo = static_cast<int64_t>(std::floor(clipped_bsu));
  const int64_t size_hi = std::min<int64_t>(size_lo + 1, size_count - 1);
  const scalar_t size_alpha = clipped_bsu - static_cast<scalar_t>(size_lo);

  auto at = [&](const int64_t size, const int64_t slew, const int64_t load) {
    return table[(size * slew_count + slew) * load_count + load];
  };
  auto interp_size = [&](const int64_t size) {
    const scalar_t v00 = at(size, slew_lo, load_lo);
    const scalar_t v01 = at(size, slew_lo, load_hi);
    const scalar_t v10 = at(size, slew_hi, load_lo);
    const scalar_t v11 = at(size, slew_hi, load_hi);
    const scalar_t v0 =
        (static_cast<scalar_t>(1) - load_alpha) * v00 + load_alpha * v01;
    const scalar_t v1 =
        (static_cast<scalar_t>(1) - load_alpha) * v10 + load_alpha * v11;
    return (static_cast<scalar_t>(1) - slew_alpha) * v0 + slew_alpha * v1;
  };

  const scalar_t lo_value = interp_size(size_lo);
  const scalar_t hi_value = interp_size(size_hi);
  return (static_cast<scalar_t>(1) - size_alpha) * lo_value +
         size_alpha * hi_value;
}

template <typename scalar_t>
struct LutValueAndGrad {
  scalar_t value;
  scalar_t grad_bsu;
  scalar_t grad_slew;
  scalar_t grad_load;
};

template <typename scalar_t>
LutValueAndGrad<scalar_t> lookup_lut_3d_with_grad(
    const scalar_t* table,
    const int64_t size_count,
    const int64_t slew_count,
    const int64_t load_count,
    const scalar_t* slew_axis,
    const scalar_t* load_axis,
    const scalar_t bsu,
    const scalar_t input_slew,
    const scalar_t output_load) {
  TORCH_CHECK(size_count > 0, "LUT size axis must be non-empty");
  TORCH_CHECK(slew_count > 0, "LUT slew axis must be non-empty");
  TORCH_CHECK(load_count > 0, "LUT load axis must be non-empty");
  const int64_t slew_hi = find_axis_hi(slew_axis, slew_count, input_slew);
  const int64_t slew_lo = slew_count <= 1 ? 0 : slew_hi - 1;
  const int64_t load_hi = find_axis_hi(load_axis, load_count, output_load);
  const int64_t load_lo = load_count <= 1 ? 0 : load_hi - 1;
  const scalar_t slew_den =
      slew_count <= 1 ? static_cast<scalar_t>(1) : slew_axis[slew_hi] - slew_axis[slew_lo];
  const scalar_t load_den =
      load_count <= 1 ? static_cast<scalar_t>(1) : load_axis[load_hi] - load_axis[load_lo];
  const scalar_t slew_alpha =
      slew_count <= 1 ? static_cast<scalar_t>(0) : (input_slew - slew_axis[slew_lo]) / slew_den;
  const scalar_t load_alpha =
      load_count <= 1 ? static_cast<scalar_t>(0) : (output_load - load_axis[load_lo]) / load_den;

  const scalar_t clipped_bsu = std::min(
      std::max(bsu, static_cast<scalar_t>(0)),
      static_cast<scalar_t>(size_count - 1));
  const int64_t size_lo = static_cast<int64_t>(std::floor(clipped_bsu));
  const int64_t size_hi = std::min<int64_t>(size_lo + 1, size_count - 1);
  const scalar_t size_alpha = clipped_bsu - static_cast<scalar_t>(size_lo);

  auto at = [&](const int64_t size, const int64_t slew, const int64_t load) {
    return table[(size * slew_count + slew) * load_count + load];
  };
  auto interp_size = [&](const int64_t size) {
    const scalar_t v00 = at(size, slew_lo, load_lo);
    const scalar_t v01 = at(size, slew_lo, load_hi);
    const scalar_t v10 = at(size, slew_hi, load_lo);
    const scalar_t v11 = at(size, slew_hi, load_hi);
    const scalar_t v0 =
        (static_cast<scalar_t>(1) - load_alpha) * v00 + load_alpha * v01;
    const scalar_t v1 =
        (static_cast<scalar_t>(1) - load_alpha) * v10 + load_alpha * v11;
    return (static_cast<scalar_t>(1) - slew_alpha) * v0 + slew_alpha * v1;
  };
  auto interp_size_grad_slew = [&](const int64_t size) {
    if (slew_count <= 1) {
      return static_cast<scalar_t>(0);
    }
    const scalar_t v00 = at(size, slew_lo, load_lo);
    const scalar_t v01 = at(size, slew_lo, load_hi);
    const scalar_t v10 = at(size, slew_hi, load_lo);
    const scalar_t v11 = at(size, slew_hi, load_hi);
    const scalar_t lo_load =
        (static_cast<scalar_t>(1) - load_alpha) * v00 + load_alpha * v01;
    const scalar_t hi_load =
        (static_cast<scalar_t>(1) - load_alpha) * v10 + load_alpha * v11;
    return (hi_load - lo_load) / slew_den;
  };
  auto interp_size_grad_load = [&](const int64_t size) {
    if (load_count <= 1) {
      return static_cast<scalar_t>(0);
    }
    const scalar_t v00 = at(size, slew_lo, load_lo);
    const scalar_t v01 = at(size, slew_lo, load_hi);
    const scalar_t v10 = at(size, slew_hi, load_lo);
    const scalar_t v11 = at(size, slew_hi, load_hi);
    const scalar_t lo_slew =
        (static_cast<scalar_t>(1) - slew_alpha) * v00 + slew_alpha * v10;
    const scalar_t hi_slew =
        (static_cast<scalar_t>(1) - slew_alpha) * v01 + slew_alpha * v11;
    return (hi_slew - lo_slew) / load_den;
  };

  const scalar_t lo_value = interp_size(size_lo);
  const scalar_t hi_value = interp_size(size_hi);
  const scalar_t value =
      (static_cast<scalar_t>(1) - size_alpha) * lo_value + size_alpha * hi_value;
  const scalar_t grad_bsu =
      (bsu < static_cast<scalar_t>(0) || bsu > static_cast<scalar_t>(size_count - 1))
          ? static_cast<scalar_t>(0)
          : hi_value - lo_value;
  const scalar_t grad_slew =
      (static_cast<scalar_t>(1) - size_alpha) * interp_size_grad_slew(size_lo) +
      size_alpha * interp_size_grad_slew(size_hi);
  const scalar_t grad_load =
      (static_cast<scalar_t>(1) - size_alpha) * interp_size_grad_load(size_lo) +
      size_alpha * interp_size_grad_load(size_hi);
  return {value, grad_bsu, grad_slew, grad_load};
}

template <typename scalar_t>
scalar_t interpolate_count_value(
    const scalar_t* values,
    int64_t row_stride,
    scalar_t z,
    int64_t max_count) {
  if (z < static_cast<scalar_t>(0)) {
    z = static_cast<scalar_t>(0);
  }
  if (z > static_cast<scalar_t>(max_count)) {
    z = static_cast<scalar_t>(max_count);
  }
  const int64_t lo = static_cast<int64_t>(std::floor(static_cast<double>(z)));
  const int64_t hi = std::min<int64_t>(lo + 1, max_count);
  const scalar_t alpha = z - static_cast<scalar_t>(lo);
  return (static_cast<scalar_t>(1) - alpha) * values[lo * row_stride] +
         alpha * values[hi * row_stride];
}

#include "src/segment_transfer_chain.h"

template <typename scalar_t>
SegmentTransferResult segment_count_transfer_forward_impl(
    const std::vector<int64_t>& net_topo_start,
    const std::vector<int64_t>& edge_start,
    const std::vector<int64_t>& edge_parent_compact_id,
    const std::vector<int64_t>& edge_child_compact_id,
    const at::Tensor& edge_resistance,
    const at::Tensor& edge_capacitance,
    const at::Tensor& node_capacitance,
    const std::vector<int64_t>& edge_to_segment_id,
    const at::Tensor& driver_arrival,
    const at::Tensor& driver_slew,
    const at::Tensor& z_value,
    const at::Tensor& bsu_index,
    const at::Tensor& load_input_cap,
    const at::Tensor& buffer_input_cap_by_size,
    const at::Tensor& buffer_slew_axis,
    const at::Tensor& buffer_load_axis,
    const at::Tensor& buffer_delay_lut,
    const at::Tensor& buffer_output_slew_lut,
    const at::Tensor& parent_cap_fraction,
    const at::Tensor& child_cap_fraction,
    const at::Tensor& segment_sub_resistance_fraction,
    const at::Tensor& segment_retained_upstream_cap,
    const std::vector<int64_t>& sink_node_id,
    const at::Tensor& sink_net_index,
    const std::vector<int64_t>& sink_node_compact_id,
    const at::Tensor& buffer_slew_limits,
    const at::Tensor& buffer_cap_limits,
    const bool count_gradient_enabled) {
  const int64_t num_nodes = node_capacitance.numel();
  const int64_t num_edges = edge_resistance.numel();
  const int64_t num_segments = z_value.numel();
  const int64_t max_count = parent_cap_fraction.size(1) - 1;
  const int64_t sub_stride_count = max_count + 1;
  const int64_t sub_stride_segment = sub_stride_count * sub_stride_count;
  const int64_t size_count = buffer_input_cap_by_size.numel();
  const int64_t slew_count = buffer_slew_axis.numel();
  const int64_t load_count = buffer_load_axis.numel();

  auto effective_node_cap = node_capacitance.clone();
  auto node_load = at::zeros_like(node_capacitance);
  auto node_arrival = at::zeros_like(node_capacitance);
  auto node_slew = at::zeros_like(node_capacitance);
  auto segment_delay = at::zeros_like(z_value);
  auto segment_output_slew = at::zeros_like(z_value);
  auto segment_upstream_cap = at::zeros_like(z_value);
  auto buffer_slew_violation = at::zeros({num_segments, max_count}, z_value.options());
  auto buffer_cap_violation = at::zeros_like(buffer_slew_violation);

  scalar_t* effective_ptr = effective_node_cap.data_ptr<scalar_t>();
  scalar_t* load_ptr = node_load.data_ptr<scalar_t>();
  scalar_t* arrival_ptr = node_arrival.data_ptr<scalar_t>();
  scalar_t* slew_ptr = node_slew.data_ptr<scalar_t>();
  scalar_t* segment_delay_ptr = segment_delay.data_ptr<scalar_t>();
  scalar_t* segment_slew_ptr = segment_output_slew.data_ptr<scalar_t>();
  scalar_t* segment_upstream_ptr = segment_upstream_cap.data_ptr<scalar_t>();
  scalar_t* segment_buffer_slew_ptr = buffer_slew_violation.data_ptr<scalar_t>();
  scalar_t* segment_buffer_cap_ptr = buffer_cap_violation.data_ptr<scalar_t>();
  const scalar_t* slew_limit_ptr = buffer_slew_limits.data_ptr<scalar_t>();
  const scalar_t* cap_limit_ptr = buffer_cap_limits.data_ptr<scalar_t>();

  const scalar_t* edge_res_ptr = edge_resistance.data_ptr<scalar_t>();
  const scalar_t* edge_cap_ptr = edge_capacitance.data_ptr<scalar_t>();
  const scalar_t* driver_arrival_ptr = driver_arrival.data_ptr<scalar_t>();
  const scalar_t* driver_slew_ptr = driver_slew.data_ptr<scalar_t>();
  const scalar_t* z_ptr = z_value.data_ptr<scalar_t>();
  const scalar_t* bsu_ptr = bsu_index.data_ptr<scalar_t>();
  const scalar_t* load_input_cap_ptr = load_input_cap.data_ptr<scalar_t>();
  const scalar_t* cap_by_size_ptr = buffer_input_cap_by_size.data_ptr<scalar_t>();
  const scalar_t* slew_axis_ptr = buffer_slew_axis.data_ptr<scalar_t>();
  const scalar_t* load_axis_ptr = buffer_load_axis.data_ptr<scalar_t>();
  const scalar_t* delay_lut_ptr = buffer_delay_lut.data_ptr<scalar_t>();
  const scalar_t* output_slew_lut_ptr = buffer_output_slew_lut.data_ptr<scalar_t>();
  const scalar_t* parent_frac_ptr = parent_cap_fraction.data_ptr<scalar_t>();
  const scalar_t* child_frac_ptr = child_cap_fraction.data_ptr<scalar_t>();
  const scalar_t* sub_frac_ptr = segment_sub_resistance_fraction.data_ptr<scalar_t>();
  const scalar_t* retained_ptr = segment_retained_upstream_cap.data_ptr<scalar_t>();
  std::vector<scalar_t> delay_states(static_cast<size_t>(max_count + 1));
  std::vector<scalar_t> slew_states(static_cast<size_t>(max_count + 1));
  std::vector<std::vector<scalar_t>> slew_violation_states(static_cast<size_t>(max_count + 1));
  std::vector<std::vector<scalar_t>> cap_violation_states(static_cast<size_t>(max_count + 1));

  for (int64_t edge = 0; edge < num_edges; ++edge) {
    const int64_t parent = edge_parent_compact_id[static_cast<size_t>(edge)];
    const int64_t child = edge_child_compact_id[static_cast<size_t>(edge)];
    TORCH_CHECK(parent >= 0 && parent < num_nodes, "edge parent compact id out of range");
    TORCH_CHECK(child >= 0 && child < num_nodes, "edge child compact id out of range");
    const int64_t seg = edge_to_segment_id[static_cast<size_t>(edge)];
    scalar_t parent_fraction = static_cast<scalar_t>(1);
    scalar_t child_fraction = static_cast<scalar_t>(1);
    if (seg >= 0) {
      TORCH_CHECK(seg < num_segments, "edge segment id out of range");
      const scalar_t z = z_ptr[seg];
      parent_fraction = interpolate_count_value<scalar_t>(
          parent_frac_ptr + seg * (max_count + 1), 1, z, max_count);
      child_fraction = interpolate_count_value<scalar_t>(
          child_frac_ptr + seg * (max_count + 1), 1, z, max_count);
    }
    effective_ptr[parent] += static_cast<scalar_t>(0.5) * edge_cap_ptr[edge] * parent_fraction;
    effective_ptr[child] += static_cast<scalar_t>(0.5) * edge_cap_ptr[edge] * child_fraction;
  }

  const int64_t num_nets = static_cast<int64_t>(net_topo_start.size()) - 1;
  for (int64_t net = 0; net < num_nets; ++net) {
    const int64_t begin = net_topo_start[static_cast<size_t>(net)];
    const int64_t end = net_topo_start[static_cast<size_t>(net + 1)];
    for (int64_t compact = end - 1; compact >= begin; --compact) {
      scalar_t children_load = static_cast<scalar_t>(0);
      for (int64_t edge = edge_start[static_cast<size_t>(compact)];
           edge < edge_start[static_cast<size_t>(compact + 1)];
           ++edge) {
        const int64_t child = edge_child_compact_id[static_cast<size_t>(edge)];
        const int64_t seg = edge_to_segment_id[static_cast<size_t>(edge)];
        scalar_t edge_input = load_ptr[child];
        if (seg >= 0) {
          const scalar_t z = std::max(
              static_cast<scalar_t>(0),
              std::min(z_ptr[seg], static_cast<scalar_t>(max_count)));
          const int64_t lo = static_cast<int64_t>(std::floor(static_cast<double>(z)));
          const int64_t hi = std::min<int64_t>(lo + 1, max_count);
          const scalar_t alpha = z - static_cast<scalar_t>(lo);
          const scalar_t cap = load_input_cap_ptr[seg];
          // The root already owns the first pi section's parent half. The
          // buffer input owns its other half, in addition to the Liberty cap.
          const scalar_t lo_value = (lo == 0) ? load_ptr[child] : cap +
              static_cast<scalar_t>(0.5) * edge_cap_ptr[edge] * parent_frac_ptr[seg * (max_count + 1) + lo];
          const scalar_t hi_value = (hi == 0) ? load_ptr[child] : cap +
              static_cast<scalar_t>(0.5) * edge_cap_ptr[edge] * parent_frac_ptr[seg * (max_count + 1) + hi];
          edge_input = (static_cast<scalar_t>(1) - alpha) * lo_value + alpha * hi_value;
          segment_upstream_ptr[seg] = edge_input;
        }
        children_load += edge_input;
      }
      load_ptr[compact] = effective_ptr[compact] + children_load;
    }
  }

  const scalar_t log10 = static_cast<scalar_t>(std::log(10.0));
  auto wire_slew = [&](const scalar_t slew, const scalar_t delay) {
    const scalar_t delta = log10 * delay;
    return std::sqrt(slew * slew + delta * delta);
  };
  for (int64_t net = 0; net < num_nets; ++net) {
    const int64_t begin = net_topo_start[static_cast<size_t>(net)];
    const int64_t end = net_topo_start[static_cast<size_t>(net + 1)];
    if (begin == end) {
      continue;
    }
    arrival_ptr[begin] = driver_arrival_ptr[net];
    slew_ptr[begin] = driver_slew_ptr[net];
    for (int64_t compact = begin; compact < end; ++compact) {
      for (int64_t edge = edge_start[static_cast<size_t>(compact)];
           edge < edge_start[static_cast<size_t>(compact + 1)];
           ++edge) {
        const int64_t child = edge_child_compact_id[static_cast<size_t>(edge)];
        const int64_t seg = edge_to_segment_id[static_cast<size_t>(edge)];
        scalar_t edge_delay = static_cast<scalar_t>(0);
        scalar_t child_slew = slew_ptr[compact];
        const scalar_t resistance = edge_res_ptr[edge];
        const scalar_t capacitance = edge_cap_ptr[edge];
        if (seg < 0) {
          const scalar_t wire_delta = resistance * load_ptr[child];
          edge_delay = wire_delta;
          child_slew = wire_slew(slew_ptr[compact], wire_delta);
        } else {
          const scalar_t bsu = bsu_ptr[seg];
          const scalar_t buffer_input_cap =
              interp_size_1d(cap_by_size_ptr, size_count, bsu);
          const scalar_t z = std::max(
              static_cast<scalar_t>(0),
              std::min(z_ptr[seg], static_cast<scalar_t>(max_count)));
          const scalar_t child_fraction = interpolate_count_value<scalar_t>(
              child_frac_ptr + seg * (max_count + 1), 1, z, max_count);
          const scalar_t downstream_load =
              load_ptr[child] -
              static_cast<scalar_t>(0.5) * capacitance * child_fraction;
          const int64_t lo = static_cast<int64_t>(std::floor(static_cast<double>(z)));
          const int64_t hi = !count_gradient_enabled && z == static_cast<scalar_t>(lo) ?
              lo : std::min<int64_t>(lo + 1, max_count);
          const scalar_t alpha = z - static_cast<scalar_t>(lo);
          const scalar_t slew_limit = interp_size_1d(slew_limit_ptr, size_count, bsu);
          const scalar_t cap_limit = interp_size_1d(cap_limit_ptr, size_count, bsu);
          // Only B needs adjacent circuits; fixed-count integer GP uses one.
          for (int64_t count = lo; count <= hi; ++count) {
            const int64_t sub_base = seg * sub_stride_segment + count * sub_stride_count;
            const auto state = transfer_state_value_and_grad<scalar_t>(
                slew_ptr[compact], downstream_load, resistance, capacitance,
                count, sub_frac_ptr + sub_base, bsu, cap_by_size_ptr, size_count,
                slew_axis_ptr, slew_count, load_axis_ptr, load_count,
                delay_lut_ptr, output_slew_lut_ptr, 0, 0, slew_limit, cap_limit);
            delay_states[static_cast<size_t>(count)] = state.delay;
            slew_states[static_cast<size_t>(count)] = state.output_slew;
            slew_violation_states[static_cast<size_t>(count)] = state.buffer_slew_violation;
            cap_violation_states[static_cast<size_t>(count)] = state.buffer_cap_violation;
          }
          for (int64_t step = 0; step < max_count; ++step) {
            const scalar_t lo_slew = step < lo ? slew_violation_states[lo][step] : 0;
            const scalar_t hi_slew = step < hi ? slew_violation_states[hi][step] : 0;
            const scalar_t lo_cap = step < lo ? cap_violation_states[lo][step] : 0;
            const scalar_t hi_cap = step < hi ? cap_violation_states[hi][step] : 0;
            segment_buffer_slew_ptr[seg * max_count + step] =
                (static_cast<scalar_t>(1) - alpha) * lo_slew + alpha * hi_slew;
            segment_buffer_cap_ptr[seg * max_count + step] =
                (static_cast<scalar_t>(1) - alpha) * lo_cap + alpha * hi_cap;
          }
          edge_delay = (static_cast<scalar_t>(1) - alpha) * delay_states[static_cast<size_t>(lo)] +
                       alpha * delay_states[static_cast<size_t>(hi)];
          child_slew = (static_cast<scalar_t>(1) - alpha) * slew_states[static_cast<size_t>(lo)] +
                       alpha * slew_states[static_cast<size_t>(hi)];
          segment_delay_ptr[seg] = edge_delay;
          segment_slew_ptr[seg] = child_slew;
        }
        arrival_ptr[child] = arrival_ptr[compact] + edge_delay;
        slew_ptr[child] = child_slew;
      }
    }
  }

  SegmentTransferResult result;
  result.segment_delay = segment_delay;
  result.segment_output_slew = segment_output_slew;
  result.segment_upstream_visible_input_cap = segment_upstream_cap;
  result.buffer_slew_violation = buffer_slew_violation;
  result.buffer_cap_violation = buffer_cap_violation;
  if (!sink_node_compact_id.empty()) {
    auto sink_index = at::empty({static_cast<int64_t>(sink_node_compact_id.size())}, at::TensorOptions().dtype(at::kLong));
    int64_t* sink_index_ptr = sink_index.data_ptr<int64_t>();
    for (int64_t i = 0; i < static_cast<int64_t>(sink_node_compact_id.size()); ++i) {
      sink_index_ptr[i] = sink_node_compact_id[static_cast<size_t>(i)];
    }
    result.sink_arrival = node_arrival.index_select(0, sink_index);
    result.sink_slew = node_slew.index_select(0, sink_index);
    result.sink_load = node_load.index_select(0, sink_index);
    result.sink_node_id = at::empty({static_cast<int64_t>(sink_node_id.size())}, at::TensorOptions().dtype(at::kLong));
    result.sink_net_index = sink_net_index;
  }
  result.node_load = node_load;
  result.node_arrival = node_arrival;
  result.node_slew = node_slew;
  result.effective_node_cap = effective_node_cap;
  return result;
}

template <typename scalar_t>
SegmentTransferGradients segment_count_transfer_backward_impl(
    const std::vector<int64_t>& net_topo_start,
    const std::vector<int64_t>& edge_start,
    const std::vector<int64_t>& edge_parent_compact_id,
    const std::vector<int64_t>& edge_child_compact_id,
    const at::Tensor& edge_resistance,
    const at::Tensor& edge_capacitance,
    const std::vector<int64_t>& edge_to_segment_id,
    const at::Tensor& driver_arrival,
    const at::Tensor& driver_slew,
    const at::Tensor& z_value,
    const at::Tensor& bsu_index,
    const at::Tensor& load_input_cap,
    const at::Tensor& buffer_input_cap_by_size,
    const at::Tensor& buffer_slew_axis,
    const at::Tensor& buffer_load_axis,
    const at::Tensor& buffer_delay_lut,
    const at::Tensor& buffer_output_slew_lut,
    const at::Tensor& parent_cap_fraction,
    const at::Tensor& child_cap_fraction,
    const at::Tensor& segment_sub_resistance_fraction,
    const std::vector<int64_t>& sink_node_compact_id,
    const at::Tensor& node_load,
    const at::Tensor& node_slew,
    const at::Tensor& effective_node_cap,
    const at::Tensor& grad_segment_delay,
    const at::Tensor& grad_segment_output_slew,
    const at::Tensor& grad_segment_upstream_cap,
    const at::Tensor& grad_sink_arrival,
    const at::Tensor& grad_sink_slew,
    const at::Tensor& grad_sink_load,
    const at::Tensor& buffer_slew_limits,
    const at::Tensor& buffer_cap_limits,
    const at::Tensor& grad_buffer_slew_violation,
    const at::Tensor& grad_buffer_cap_violation,
    const bool count_gradient_enabled) {
  const int64_t num_nodes = node_load.numel();
  const int64_t num_segments = z_value.numel();
  const int64_t max_count = parent_cap_fraction.size(1) - 1;
  const int64_t size_count = buffer_input_cap_by_size.numel();
  const int64_t slew_count = buffer_slew_axis.numel();
  const int64_t load_count = buffer_load_axis.numel();
  const int64_t sub_stride_count = max_count + 1;
  const int64_t sub_stride_segment = sub_stride_count * sub_stride_count;

  auto grad_load = at::zeros_like(node_load);
  auto grad_arrival = at::zeros_like(node_load);
  auto grad_slew = at::zeros_like(node_load);
  auto grad_eff_cap = at::zeros_like(node_load);
  auto grad_z = at::zeros_like(z_value);
  auto grad_input_cap = at::zeros_like(z_value);
  auto grad_bsu = at::zeros_like(z_value);
  auto grad_driver_arrival = at::zeros_like(driver_arrival);
  auto grad_driver_slew = at::zeros_like(driver_slew);
  auto grad_edge_resistance = at::zeros_like(edge_resistance);
  auto grad_edge_capacitance = at::zeros_like(edge_capacitance);

  scalar_t* grad_load_ptr = grad_load.data_ptr<scalar_t>();
  scalar_t* grad_arrival_ptr = grad_arrival.data_ptr<scalar_t>();
  scalar_t* grad_slew_ptr = grad_slew.data_ptr<scalar_t>();
  scalar_t* grad_eff_cap_ptr = grad_eff_cap.data_ptr<scalar_t>();
  scalar_t* grad_z_ptr = grad_z.data_ptr<scalar_t>();
  scalar_t* grad_input_cap_ptr = grad_input_cap.data_ptr<scalar_t>();
  scalar_t* grad_bsu_ptr = grad_bsu.data_ptr<scalar_t>();
  scalar_t* grad_driver_arrival_ptr = grad_driver_arrival.data_ptr<scalar_t>();
  scalar_t* grad_driver_slew_ptr = grad_driver_slew.data_ptr<scalar_t>();
  scalar_t* grad_edge_res_ptr = grad_edge_resistance.data_ptr<scalar_t>();
  scalar_t* grad_edge_cap_ptr = grad_edge_capacitance.data_ptr<scalar_t>();

  const scalar_t* edge_res_ptr = edge_resistance.data_ptr<scalar_t>();
  const scalar_t* edge_cap_ptr = edge_capacitance.data_ptr<scalar_t>();
  const scalar_t* z_ptr = z_value.data_ptr<scalar_t>();
  const scalar_t* bsu_ptr = bsu_index.data_ptr<scalar_t>();
  const scalar_t* load_input_cap_ptr = load_input_cap.data_ptr<scalar_t>();
  const scalar_t* cap_by_size_ptr = buffer_input_cap_by_size.data_ptr<scalar_t>();
  const scalar_t* slew_axis_ptr = buffer_slew_axis.data_ptr<scalar_t>();
  const scalar_t* load_axis_ptr = buffer_load_axis.data_ptr<scalar_t>();
  const scalar_t* delay_lut_ptr = buffer_delay_lut.data_ptr<scalar_t>();
  const scalar_t* output_slew_lut_ptr = buffer_output_slew_lut.data_ptr<scalar_t>();
  const scalar_t* parent_frac_ptr = parent_cap_fraction.data_ptr<scalar_t>();
  const scalar_t* child_frac_ptr = child_cap_fraction.data_ptr<scalar_t>();
  const scalar_t* sub_frac_ptr = segment_sub_resistance_fraction.data_ptr<scalar_t>();
  const scalar_t* load_ptr = node_load.data_ptr<scalar_t>();
  const scalar_t* slew_ptr = node_slew.data_ptr<scalar_t>();
  const scalar_t* grad_seg_delay_ptr = grad_segment_delay.data_ptr<scalar_t>();
  const scalar_t* grad_seg_slew_ptr = grad_segment_output_slew.data_ptr<scalar_t>();
  const scalar_t* grad_seg_upstream_ptr = grad_segment_upstream_cap.data_ptr<scalar_t>();
  const scalar_t* grad_sink_arrival_ptr = grad_sink_arrival.data_ptr<scalar_t>();
  const scalar_t* grad_sink_slew_ptr = grad_sink_slew.data_ptr<scalar_t>();
  const scalar_t* grad_sink_load_ptr = grad_sink_load.data_ptr<scalar_t>();
  const scalar_t* slew_limit_ptr = buffer_slew_limits.data_ptr<scalar_t>();
  const scalar_t* cap_limit_ptr = buffer_cap_limits.data_ptr<scalar_t>();
  const scalar_t* grad_buffer_slew_ptr = grad_buffer_slew_violation.data_ptr<scalar_t>();
  const scalar_t* grad_buffer_cap_ptr = grad_buffer_cap_violation.data_ptr<scalar_t>();
  std::vector<scalar_t> delay_states(static_cast<size_t>(max_count + 1));
  std::vector<scalar_t> slew_states(static_cast<size_t>(max_count + 1));
  std::vector<std::vector<scalar_t>> slew_violation_states(static_cast<size_t>(max_count + 1));
  std::vector<std::vector<scalar_t>> cap_violation_states(static_cast<size_t>(max_count + 1));

  for (int64_t offset = 0; offset < static_cast<int64_t>(sink_node_compact_id.size()); ++offset) {
    const int64_t compact = sink_node_compact_id[static_cast<size_t>(offset)];
    TORCH_CHECK(compact >= 0 && compact < num_nodes, "sink compact id out of range");
    grad_arrival_ptr[compact] += grad_sink_arrival_ptr[offset];
    grad_slew_ptr[compact] += grad_sink_slew_ptr[offset];
    grad_load_ptr[compact] += grad_sink_load_ptr[offset];
  }

  const scalar_t log10 = static_cast<scalar_t>(std::log(10.0));
  const scalar_t epsilon = static_cast<scalar_t>(1e-30);
  auto wire_slew = [&](const scalar_t slew, const scalar_t delay) {
    const scalar_t delta = log10 * delay;
    return std::sqrt(slew * slew + delta * delta);
  };

  for (int64_t net = 0; net < static_cast<int64_t>(net_topo_start.size()) - 1; ++net) {
    const int64_t begin = net_topo_start[static_cast<size_t>(net)];
    const int64_t end = net_topo_start[static_cast<size_t>(net + 1)];
    if (begin == end) {
      continue;
    }
    for (int64_t compact = end - 1; compact >= begin; --compact) {
      for (int64_t edge = edge_start[static_cast<size_t>(compact)];
           edge < edge_start[static_cast<size_t>(compact + 1)];
           ++edge) {
        const int64_t child = edge_child_compact_id[static_cast<size_t>(edge)];
        const int64_t seg = edge_to_segment_id[static_cast<size_t>(edge)];
        scalar_t grad_edge_delay = grad_arrival_ptr[child];
        scalar_t grad_child_slew = grad_slew_ptr[child];
        grad_arrival_ptr[compact] += grad_arrival_ptr[child];
        if (seg >= 0) {
          grad_edge_delay += grad_seg_delay_ptr[seg];
          grad_child_slew += grad_seg_slew_ptr[seg];
        }
        const scalar_t resistance = edge_res_ptr[edge];
        const scalar_t child_load = load_ptr[child];
        const scalar_t parent_slew = slew_ptr[compact];
        if (seg < 0) {
          const scalar_t wire_delta = resistance * child_load;
          const scalar_t child_slew_value = std::max(slew_ptr[child], epsilon);
          scalar_t grad_wire_delay = grad_edge_delay;
          grad_slew_ptr[compact] += grad_child_slew * parent_slew / child_slew_value;
          grad_wire_delay +=
              grad_child_slew * (log10 * log10) * wire_delta / child_slew_value;
          grad_load_ptr[child] += grad_wire_delay * resistance;
          grad_edge_res_ptr[edge] += grad_wire_delay * child_load;
          continue;
        }

        const scalar_t z = std::max(
            static_cast<scalar_t>(0),
            std::min(z_ptr[seg], static_cast<scalar_t>(max_count)));
        const int64_t lo = static_cast<int64_t>(std::floor(static_cast<double>(z)));
        const int64_t hi = !count_gradient_enabled && z == static_cast<scalar_t>(lo) ?
            lo : std::min<int64_t>(lo + 1, max_count);
        const scalar_t alpha = z - static_cast<scalar_t>(lo);
        const scalar_t child_lo =
            child_frac_ptr[seg * (max_count + 1) + lo];
        const scalar_t child_hi =
            child_frac_ptr[seg * (max_count + 1) + hi];
        const scalar_t child_fraction =
            (static_cast<scalar_t>(1) - alpha) * child_lo + alpha * child_hi;
        const scalar_t downstream_load =
            child_load - static_cast<scalar_t>(0.5) * edge_cap_ptr[edge] *
                             child_fraction;
        const scalar_t bsu = bsu_ptr[seg];
        const scalar_t slew_limit = interp_size_1d(slew_limit_ptr, size_count, bsu);
        const scalar_t cap_limit = interp_size_1d(cap_limit_ptr, size_count, bsu);
        const int64_t sub_base_zero = seg * sub_stride_segment;
        for (int64_t count = lo; count <= hi; ++count) {
          const int64_t sub_base = sub_base_zero + count * sub_stride_count;
          auto state = transfer_state_value_and_grad<scalar_t>(
              parent_slew,
              downstream_load,
              resistance,
              edge_cap_ptr[edge],
              count,
              sub_frac_ptr + sub_base,
              bsu,
              cap_by_size_ptr,
              size_count,
              slew_axis_ptr,
              slew_count,
              load_axis_ptr,
              load_count,
              delay_lut_ptr,
              output_slew_lut_ptr,
              static_cast<scalar_t>(0),
              static_cast<scalar_t>(0), slew_limit, cap_limit);
          delay_states[static_cast<size_t>(count)] = state.delay;
          slew_states[static_cast<size_t>(count)] = state.output_slew;
          slew_violation_states[static_cast<size_t>(count)] = state.buffer_slew_violation;
          cap_violation_states[static_cast<size_t>(count)] = state.buffer_cap_violation;
        }

        grad_z_ptr[seg] += grad_edge_delay *
                           (delay_states[static_cast<size_t>(hi)] -
                            delay_states[static_cast<size_t>(lo)]);
        grad_z_ptr[seg] += grad_child_slew *
                           (slew_states[static_cast<size_t>(hi)] -
                            slew_states[static_cast<size_t>(lo)]);

        for (int64_t step = 0; step < max_count; ++step) {
          const scalar_t lo_slew = step < lo ? slew_violation_states[lo][step] : 0;
          const scalar_t hi_slew = step < hi ? slew_violation_states[hi][step] : 0;
          const scalar_t lo_cap = step < lo ? cap_violation_states[lo][step] : 0;
          const scalar_t hi_cap = step < hi ? cap_violation_states[hi][step] : 0;
          grad_z_ptr[seg] += grad_buffer_slew_ptr[seg * max_count + step] * (hi_slew - lo_slew);
          grad_z_ptr[seg] += grad_buffer_cap_ptr[seg * max_count + step] * (hi_cap - lo_cap);
        }

        scalar_t grad_downstream_load = static_cast<scalar_t>(0);
        for (int64_t count_index = 0; count_index < 2; ++count_index) {
          const int64_t count = (count_index == 0) ? lo : hi;
          const scalar_t weight =
              (count_index == 0) ? (static_cast<scalar_t>(1) - alpha) : alpha;
          if (weight == static_cast<scalar_t>(0)) {
            continue;
          }
          const int64_t sub_base = sub_base_zero + count * sub_stride_count;
          auto vjp = transfer_state_value_and_grad<scalar_t>(
              parent_slew,
              downstream_load,
              resistance,
              edge_cap_ptr[edge],
              count,
              sub_frac_ptr + sub_base,
              bsu,
              cap_by_size_ptr,
              size_count,
              slew_axis_ptr,
              slew_count,
              load_axis_ptr,
              load_count,
              delay_lut_ptr,
              output_slew_lut_ptr,
              grad_edge_delay * weight,
              grad_child_slew * weight, slew_limit, cap_limit,
              grad_buffer_slew_ptr + seg * max_count,
              grad_buffer_cap_ptr + seg * max_count, weight);
          grad_slew_ptr[compact] += vjp.grad_input_slew;
          grad_downstream_load += vjp.grad_downstream_load;
          grad_bsu_ptr[seg] += vjp.grad_bsu;
          grad_edge_res_ptr[edge] += vjp.grad_resistance;
          grad_edge_cap_ptr[edge] += vjp.grad_capacitance;
        }
        grad_load_ptr[child] += grad_downstream_load;
        grad_edge_cap_ptr[edge] -= static_cast<scalar_t>(0.5) *
                                   child_fraction * grad_downstream_load;
        grad_z_ptr[seg] -= static_cast<scalar_t>(0.5) * edge_cap_ptr[edge] *
                           (child_hi - child_lo) * grad_downstream_load;
      }
    }
    grad_driver_arrival_ptr[net] += grad_arrival_ptr[begin];
    grad_driver_slew_ptr[net] += grad_slew_ptr[begin];
  }

  for (int64_t net = 0; net < static_cast<int64_t>(net_topo_start.size()) - 1; ++net) {
    const int64_t begin = net_topo_start[static_cast<size_t>(net)];
    const int64_t end = net_topo_start[static_cast<size_t>(net + 1)];
    for (int64_t compact = begin; compact < end; ++compact) {
      grad_eff_cap_ptr[compact] += grad_load_ptr[compact];
      for (int64_t edge = edge_start[static_cast<size_t>(compact)];
           edge < edge_start[static_cast<size_t>(compact + 1)];
           ++edge) {
        const int64_t child = edge_child_compact_id[static_cast<size_t>(edge)];
        const int64_t seg = edge_to_segment_id[static_cast<size_t>(edge)];
        scalar_t grad_edge_input = grad_load_ptr[compact];
        if (seg >= 0) {
          grad_edge_input += grad_seg_upstream_ptr[seg];
        }
        if (seg < 0) {
          grad_load_ptr[child] += grad_edge_input;
          continue;
        }
        const scalar_t z = std::max(
            static_cast<scalar_t>(0),
            std::min(z_ptr[seg], static_cast<scalar_t>(max_count)));
        const int64_t lo = static_cast<int64_t>(std::floor(static_cast<double>(z)));
        const int64_t hi = std::min<int64_t>(lo + 1, max_count);
        const scalar_t alpha = z - static_cast<scalar_t>(lo);
        const scalar_t input_cap = load_input_cap_ptr[seg];
        const scalar_t child_load = load_ptr[child];
        const scalar_t lo_fraction = (lo == 0) ? static_cast<scalar_t>(0) :
            parent_frac_ptr[seg * (max_count + 1) + lo];
        const scalar_t hi_fraction = (hi == 0) ? static_cast<scalar_t>(0) :
            parent_frac_ptr[seg * (max_count + 1) + hi];
        const scalar_t lo_value = (lo == 0) ? child_load : input_cap +
            static_cast<scalar_t>(0.5) * edge_cap_ptr[edge] * lo_fraction;
        const scalar_t hi_value = (hi == 0) ? child_load : input_cap +
            static_cast<scalar_t>(0.5) * edge_cap_ptr[edge] * hi_fraction;
        grad_edge_cap_ptr[edge] += grad_edge_input * static_cast<scalar_t>(0.5) *
            ((static_cast<scalar_t>(1) - alpha) * lo_fraction + alpha * hi_fraction);
        grad_z_ptr[seg] += grad_edge_input * (hi_value - lo_value);
        if (lo == 0) {
          grad_load_ptr[child] +=
              grad_edge_input * (static_cast<scalar_t>(1) - alpha);
        } else {
          grad_input_cap_ptr[seg] +=
              grad_edge_input * (static_cast<scalar_t>(1) - alpha);
        }
        if (hi == 0) {
          grad_load_ptr[child] += grad_edge_input * alpha;
        } else {
          grad_input_cap_ptr[seg] += grad_edge_input * alpha;
        }
      }
    }
  }

  for (int64_t edge = 0; edge < static_cast<int64_t>(edge_to_segment_id.size()); ++edge) {
    const int64_t seg = edge_to_segment_id[static_cast<size_t>(edge)];
    const int64_t parent = edge_parent_compact_id[static_cast<size_t>(edge)];
    const int64_t child = edge_child_compact_id[static_cast<size_t>(edge)];
    if (seg < 0) {
      grad_edge_cap_ptr[edge] += static_cast<scalar_t>(0.5) *
          (grad_eff_cap_ptr[parent] + grad_eff_cap_ptr[child]);
      continue;
    }
    const scalar_t z = std::max(
        static_cast<scalar_t>(0),
        std::min(z_ptr[seg], static_cast<scalar_t>(max_count)));
    const int64_t lo = static_cast<int64_t>(std::floor(static_cast<double>(z)));
    const int64_t hi = std::min<int64_t>(lo + 1, max_count);
    const scalar_t alpha = z - static_cast<scalar_t>(lo);
    const scalar_t parent_lo = parent_frac_ptr[seg * (max_count + 1) + lo];
    const scalar_t parent_hi = parent_frac_ptr[seg * (max_count + 1) + hi];
    const scalar_t child_lo = child_frac_ptr[seg * (max_count + 1) + lo];
    const scalar_t child_hi = child_frac_ptr[seg * (max_count + 1) + hi];
    const scalar_t cap = edge_cap_ptr[edge];
    const scalar_t parent_fraction =
        (static_cast<scalar_t>(1) - alpha) * parent_lo + alpha * parent_hi;
    const scalar_t child_fraction =
        (static_cast<scalar_t>(1) - alpha) * child_lo + alpha * child_hi;
    grad_edge_cap_ptr[edge] += static_cast<scalar_t>(0.5) *
        (grad_eff_cap_ptr[parent] * parent_fraction +
         grad_eff_cap_ptr[child] * child_fraction);
    grad_z_ptr[seg] += grad_eff_cap_ptr[parent] * static_cast<scalar_t>(0.5) * cap *
                       (parent_hi - parent_lo);
    grad_z_ptr[seg] += grad_eff_cap_ptr[child] * static_cast<scalar_t>(0.5) * cap *
                       (child_hi - child_lo);
  }

  for (int64_t seg = 0; seg < num_segments; ++seg) {
    if (z_ptr[seg] < static_cast<scalar_t>(0) ||
        z_ptr[seg] > static_cast<scalar_t>(max_count)) {
      grad_z_ptr[seg] = static_cast<scalar_t>(0);
    }
    if (bsu_ptr[seg] < static_cast<scalar_t>(0) ||
        bsu_ptr[seg] > static_cast<scalar_t>(size_count - 1)) {
      grad_bsu_ptr[seg] = static_cast<scalar_t>(0);
    }
  }

  SegmentTransferGradients result;
  result.grad_z = grad_z;
  result.grad_bsu = grad_bsu;
  result.grad_load_input_cap = grad_input_cap;
  result.grad_driver_arrival = grad_driver_arrival;
  result.grad_driver_slew = grad_driver_slew;
  result.grad_edge_resistance = grad_edge_resistance;
  result.grad_edge_capacitance = grad_edge_capacitance;
  result.grad_node_capacitance = grad_eff_cap;
  return result;
}

SegmentTransferGradients raw_backward(
    at::Tensor net_topo_start,
    at::Tensor edge_start,
    at::Tensor edge_parent_compact_id,
    at::Tensor edge_child_compact_id,
    at::Tensor edge_resistance,
    at::Tensor edge_capacitance,
    at::Tensor edge_to_segment_id,
    at::Tensor driver_arrival,
    at::Tensor driver_slew,
    at::Tensor z_value,
    at::Tensor bsu_index,
    at::Tensor load_input_cap,
    at::Tensor buffer_input_cap_by_size,
    at::Tensor buffer_slew_axis,
    at::Tensor buffer_load_axis,
    at::Tensor buffer_delay_lut,
    at::Tensor buffer_output_slew_lut,
    at::Tensor parent_cap_fraction,
    at::Tensor child_cap_fraction,
    at::Tensor segment_sub_resistance_fraction,
    at::Tensor sink_node_compact_id,
    at::Tensor node_load,
    at::Tensor node_slew,
    at::Tensor effective_node_cap,
    at::Tensor grad_segment_delay,
    at::Tensor grad_segment_output_slew,
    at::Tensor grad_segment_upstream_cap,
    at::Tensor grad_sink_arrival,
    at::Tensor grad_sink_slew,
    at::Tensor grad_sink_load,
    at::Tensor buffer_slew_limits,
    at::Tensor buffer_cap_limits,
    at::Tensor grad_buffer_slew_violation,
    at::Tensor grad_buffer_cap_violation,
    bool count_gradient_enabled) {
  const auto scalar_type = node_load.scalar_type();
  check_float_like(buffer_slew_limits, "buffer_slew_limits", scalar_type);
  check_float_like(buffer_cap_limits, "buffer_cap_limits", scalar_type);
  check_float_2d_like(grad_buffer_slew_violation, "grad_buffer_slew_violation", scalar_type);
  check_float_2d_like(grad_buffer_cap_violation, "grad_buffer_cap_violation", scalar_type);
  TORCH_CHECK(buffer_slew_limits.numel() == buffer_input_cap_by_size.numel() &&
              buffer_cap_limits.numel() == buffer_input_cap_by_size.numel(),
              "buffer limits must match legal size count");
  TORCH_CHECK(grad_buffer_slew_violation.size(0) == z_value.numel() &&
              grad_buffer_slew_violation.size(1) == parent_cap_fraction.size(1) - 1 &&
              grad_buffer_cap_violation.sizes() == grad_buffer_slew_violation.sizes(),
              "buffer violation gradients must match segment count");
  check_float_like(edge_resistance, "edge_resistance", scalar_type);
  check_float_like(edge_capacitance, "edge_capacitance", scalar_type);
  check_float_like(driver_arrival, "driver_arrival", scalar_type);
  check_float_like(driver_slew, "driver_slew", scalar_type);
  check_float_like(z_value, "z_value", scalar_type);
  check_float_like(bsu_index, "bsu_index", scalar_type);
  check_float_like(load_input_cap, "load_input_cap", scalar_type);
  check_float_like(buffer_input_cap_by_size, "buffer_input_cap_by_size", scalar_type);
  check_float_like(buffer_slew_axis, "buffer_slew_axis", scalar_type);
  check_float_like(buffer_load_axis, "buffer_load_axis", scalar_type);
  check_float_3d_like(buffer_delay_lut, "buffer_delay_lut", scalar_type);
  check_float_3d_like(buffer_output_slew_lut, "buffer_output_slew_lut", scalar_type);
  TORCH_CHECK(parent_cap_fraction.device().is_cpu(), "parent_cap_fraction must be CPU");
  TORCH_CHECK(child_cap_fraction.device().is_cpu(), "child_cap_fraction must be CPU");
  TORCH_CHECK(segment_sub_resistance_fraction.device().is_cpu(),
              "segment_sub_resistance_fraction must be CPU");
  TORCH_CHECK(parent_cap_fraction.scalar_type() == scalar_type,
              "parent_cap_fraction dtype mismatch");
  TORCH_CHECK(child_cap_fraction.scalar_type() == scalar_type,
              "child_cap_fraction dtype mismatch");
  TORCH_CHECK(segment_sub_resistance_fraction.scalar_type() == scalar_type,
              "segment_sub_resistance_fraction dtype mismatch");
  check_float_like(node_load, "node_load", scalar_type);
  check_float_like(node_slew, "node_slew", scalar_type);
  check_float_like(effective_node_cap, "effective_node_cap", scalar_type);
  check_float_like(grad_segment_delay, "grad_segment_delay", scalar_type);
  check_float_like(grad_segment_output_slew, "grad_segment_output_slew", scalar_type);
  check_float_like(grad_segment_upstream_cap, "grad_segment_upstream_cap", scalar_type);
  check_float_like(grad_sink_arrival, "grad_sink_arrival", scalar_type);
  check_float_like(grad_sink_slew, "grad_sink_slew", scalar_type);
  check_float_like(grad_sink_load, "grad_sink_load", scalar_type);

  const std::vector<int64_t> topo_start = tensor_to_i64_vector(net_topo_start, "net_topo_start");
  const std::vector<int64_t> child_start = tensor_to_i64_vector(edge_start, "edge_start");
  const std::vector<int64_t> parents =
      tensor_to_i64_vector(edge_parent_compact_id, "edge_parent_compact_id");
  const std::vector<int64_t> children =
      tensor_to_i64_vector(edge_child_compact_id, "edge_child_compact_id");
  const std::vector<int64_t> edge_segment =
      tensor_to_i64_vector(edge_to_segment_id, "edge_to_segment_id");
  const std::vector<int64_t> sink_compact =
      tensor_to_i64_vector(sink_node_compact_id, "sink_node_compact_id");

  SegmentTransferGradients result;
  AT_DISPATCH_FLOATING_TYPES(scalar_type, "segment_count_transfer_backward", [&] {
    result = segment_count_transfer_backward_impl<scalar_t>(
        topo_start,
        child_start,
        parents,
        children,
        edge_resistance,
        edge_capacitance,
        edge_segment,
        driver_arrival,
        driver_slew,
        z_value,
        bsu_index,
        load_input_cap,
        buffer_input_cap_by_size,
        buffer_slew_axis,
        buffer_load_axis,
        buffer_delay_lut,
        buffer_output_slew_lut,
        parent_cap_fraction,
        child_cap_fraction,
        segment_sub_resistance_fraction,
        sink_compact,
        node_load,
        node_slew,
        effective_node_cap,
        grad_segment_delay,
        grad_segment_output_slew,
        grad_segment_upstream_cap,
        grad_sink_arrival,
        grad_sink_slew,
        grad_sink_load,
        buffer_slew_limits,
        buffer_cap_limits,
        grad_buffer_slew_violation,
        grad_buffer_cap_violation,
        count_gradient_enabled);
  });
  return result;
}

SegmentTransferResult raw_forward(
    at::Tensor net_topo_start,
    at::Tensor flat_topo_node_id,
    at::Tensor edge_start,
    at::Tensor edge_parent_compact_id,
    at::Tensor edge_child_compact_id,
    at::Tensor edge_resistance,
    at::Tensor edge_capacitance,
    at::Tensor node_capacitance,
    at::Tensor edge_to_segment_id,
    at::Tensor driver_arrival,
    at::Tensor driver_slew,
    at::Tensor z_value,
    at::Tensor bsu_index,
    at::Tensor load_input_cap,
    at::Tensor buffer_input_cap_by_size,
    at::Tensor buffer_slew_axis,
    at::Tensor buffer_load_axis,
    at::Tensor buffer_delay_lut,
    at::Tensor buffer_output_slew_lut,
    at::Tensor parent_cap_fraction,
    at::Tensor child_cap_fraction,
    at::Tensor segment_sub_resistance_fraction,
    at::Tensor segment_retained_upstream_cap,
    at::Tensor sink_node_id,
    at::Tensor sink_net_index,
    at::Tensor sink_node_compact_id,
    at::Tensor buffer_slew_limits,
    at::Tensor buffer_cap_limits,
    bool count_gradient_enabled) {
  const auto scalar_type = node_capacitance.scalar_type();
  check_float_like(buffer_slew_limits, "buffer_slew_limits", scalar_type);
  check_float_like(buffer_cap_limits, "buffer_cap_limits", scalar_type);
  TORCH_CHECK(buffer_slew_limits.numel() == buffer_input_cap_by_size.numel() &&
              buffer_cap_limits.numel() == buffer_input_cap_by_size.numel(),
              "buffer limits must match legal size count");
  check_float_like(edge_resistance, "edge_resistance", scalar_type);
  check_float_like(edge_capacitance, "edge_capacitance", scalar_type);
  check_float_like(node_capacitance, "node_capacitance", scalar_type);
  check_float_like(driver_arrival, "driver_arrival", scalar_type);
  check_float_like(driver_slew, "driver_slew", scalar_type);
  check_float_like(z_value, "z_value", scalar_type);
  check_float_like(bsu_index, "bsu_index", scalar_type);
  check_float_like(load_input_cap, "load_input_cap", scalar_type);
  check_float_like(buffer_input_cap_by_size, "buffer_input_cap_by_size", scalar_type);
  check_float_like(buffer_slew_axis, "buffer_slew_axis", scalar_type);
  check_float_like(buffer_load_axis, "buffer_load_axis", scalar_type);
  check_float_3d_like(buffer_delay_lut, "buffer_delay_lut", scalar_type);
  check_float_3d_like(buffer_output_slew_lut, "buffer_output_slew_lut", scalar_type);
  TORCH_CHECK(parent_cap_fraction.device().is_cpu(), "parent_cap_fraction must be CPU");
  TORCH_CHECK(child_cap_fraction.device().is_cpu(), "child_cap_fraction must be CPU");
  TORCH_CHECK(segment_sub_resistance_fraction.device().is_cpu(),
              "segment_sub_resistance_fraction must be CPU");
  TORCH_CHECK(parent_cap_fraction.scalar_type() == scalar_type,
              "parent_cap_fraction dtype mismatch");
  TORCH_CHECK(child_cap_fraction.scalar_type() == scalar_type,
              "child_cap_fraction dtype mismatch");
  TORCH_CHECK(segment_sub_resistance_fraction.scalar_type() == scalar_type,
              "segment_sub_resistance_fraction dtype mismatch");
  check_float_like(
      segment_retained_upstream_cap,
      "segment_retained_upstream_cap",
      scalar_type);
  TORCH_CHECK(buffer_input_cap_by_size.numel() >= 1, "buffer_input_cap_by_size must be non-empty");
  TORCH_CHECK(buffer_slew_axis.numel() >= 1, "buffer_slew_axis must be non-empty");
  TORCH_CHECK(buffer_load_axis.numel() >= 1, "buffer_load_axis must be non-empty");
  TORCH_CHECK(
      buffer_delay_lut.size(0) == buffer_input_cap_by_size.numel() &&
          buffer_delay_lut.size(1) == buffer_slew_axis.numel() &&
          buffer_delay_lut.size(2) == buffer_load_axis.numel(),
      "buffer_delay_lut shape mismatch");
  TORCH_CHECK(
      buffer_output_slew_lut.sizes() == buffer_delay_lut.sizes(),
      "buffer_output_slew_lut shape mismatch");

  const std::vector<int64_t> topo_start = tensor_to_i64_vector(net_topo_start, "net_topo_start");
  tensor_to_i64_vector(flat_topo_node_id, "flat_topo_node_id");
  const std::vector<int64_t> child_start = tensor_to_i64_vector(edge_start, "edge_start");
  const std::vector<int64_t> parents =
      tensor_to_i64_vector(edge_parent_compact_id, "edge_parent_compact_id");
  const std::vector<int64_t> children =
      tensor_to_i64_vector(edge_child_compact_id, "edge_child_compact_id");
  const std::vector<int64_t> edge_segment =
      tensor_to_i64_vector(edge_to_segment_id, "edge_to_segment_id");
  const std::vector<int64_t> sinks = tensor_to_i64_vector(sink_node_id, "sink_node_id");
  tensor_to_i64_vector(sink_net_index, "sink_net_index");
  const std::vector<int64_t> sink_compact =
      tensor_to_i64_vector(sink_node_compact_id, "sink_node_compact_id");

  SegmentTransferResult result;
  AT_DISPATCH_FLOATING_TYPES(scalar_type, "segment_count_transfer_forward", [&] {
    result = segment_count_transfer_forward_impl<scalar_t>(
        topo_start,
        child_start,
        parents,
        children,
        edge_resistance,
        edge_capacitance,
        node_capacitance,
        edge_segment,
        driver_arrival,
        driver_slew,
        z_value,
        bsu_index,
        load_input_cap,
        buffer_input_cap_by_size,
        buffer_slew_axis,
        buffer_load_axis,
        buffer_delay_lut,
        buffer_output_slew_lut,
        parent_cap_fraction,
        child_cap_fraction,
        segment_sub_resistance_fraction,
        segment_retained_upstream_cap,
        sinks,
        sink_net_index,
        sink_compact,
        buffer_slew_limits,
        buffer_cap_limits,
        count_gradient_enabled);
  });
  result.sink_node_id = sink_node_id;
  return result;
}

}  // namespace

SegmentTransferResult segment_count_transfer_forward(const SegmentTransferInput& input) {
  torch::NoGradGuard no_grad;
  return raw_forward(
      input.net_topo_start,
      input.flat_topo_node_id,
      input.edge_start,
      input.edge_parent_compact_id,
      input.edge_child_compact_id,
      input.edge_resistance,
      input.edge_capacitance,
      input.node_capacitance,
      input.edge_to_segment_id,
      input.driver_arrival,
      input.driver_slew,
      input.z_value,
      input.bsu_index,
      input.load_input_cap,
      input.buffer_input_cap_by_size,
      input.buffer_slew_axis,
      input.buffer_load_axis,
      input.buffer_delay_lut,
      input.buffer_output_slew_lut,
      input.parent_cap_fraction,
      input.child_cap_fraction,
      input.segment_sub_resistance_fraction,
      input.segment_retained_upstream_cap,
      input.sink_node_id,
      input.sink_net_index,
      input.sink_node_compact_id,
      input.buffer_slew_limits,
      input.buffer_cap_limits,
      input.count_gradient_enabled);
}

SegmentTransferGradients segment_count_transfer_backward(const SegmentTransferInput& input,
    const SegmentTransferResult& state, const SegmentTransferAdjoints& adjoints) {
  torch::NoGradGuard no_grad;
  return raw_backward(
      input.net_topo_start,
      input.edge_start,
      input.edge_parent_compact_id,
      input.edge_child_compact_id,
      input.edge_resistance,
      input.edge_capacitance,
      input.edge_to_segment_id,
      input.driver_arrival,
      input.driver_slew,
      input.z_value,
      input.bsu_index,
      input.load_input_cap,
      input.buffer_input_cap_by_size,
      input.buffer_slew_axis,
      input.buffer_load_axis,
      input.buffer_delay_lut,
      input.buffer_output_slew_lut,
      input.parent_cap_fraction,
      input.child_cap_fraction,
      input.segment_sub_resistance_fraction,
      input.sink_node_compact_id,
      state.node_load,
      state.node_slew,
      state.effective_node_cap,
      adjoints.grad_segment_delay,
      adjoints.grad_segment_output_slew,
      adjoints.grad_segment_upstream_cap,
      adjoints.grad_sink_arrival,
      adjoints.grad_sink_slew,
      adjoints.grad_sink_load,
      input.buffer_slew_limits,
      input.buffer_cap_limits,
      adjoints.grad_buffer_slew_violation,
      adjoints.grad_buffer_cap_violation,
      input.count_gradient_enabled);
}

namespace {

template <typename scalar_t>
SegmentTransferBufferState buffer_state(const SegmentTransferInput& input, const SegmentTransferResult& state) {
  auto values = torch::zeros({4, input.z_value.numel()}, input.z_value.options());
  auto* output = values.data_ptr<scalar_t>();
  const auto segments = input.z_value.numel();
  const auto counts = input.parent_cap_fraction.size(1);
  const auto* z = input.z_value.data_ptr<scalar_t>();
  const auto* bsu = input.bsu_index.data_ptr<scalar_t>();
  const auto* r = input.edge_resistance.data_ptr<scalar_t>();
  const auto* c = input.edge_capacitance.data_ptr<scalar_t>();
  const auto* load = state.node_load.data_ptr<scalar_t>();
  const auto* slew = state.node_slew.data_ptr<scalar_t>();
  const auto* fractions = input.segment_sub_resistance_fraction.data_ptr<scalar_t>();
  const auto* child_fractions = input.child_cap_fraction.data_ptr<scalar_t>();
  const auto parents = tensor_to_i64_vector(input.edge_parent_compact_id, "parents");
  const auto children = tensor_to_i64_vector(input.edge_child_compact_id, "children");
  const auto edge_segments = tensor_to_i64_vector(input.edge_to_segment_id, "segments");
  const auto* cap_by_size = input.buffer_input_cap_by_size.data_ptr<scalar_t>();
  const auto size_count = input.buffer_input_cap_by_size.numel();
  const auto slew_count = input.buffer_slew_axis.numel();
  const auto load_count = input.buffer_load_axis.numel();
  const auto* slew_axis = input.buffer_slew_axis.data_ptr<scalar_t>();
  const auto* load_axis = input.buffer_load_axis.data_ptr<scalar_t>();
  const auto* delay_lut = input.buffer_delay_lut.data_ptr<scalar_t>();
  const auto* slew_lut = input.buffer_output_slew_lut.data_ptr<scalar_t>();
  const auto log10 = static_cast<scalar_t>(std::log(10.));
  for (int64_t edge = 0; edge < static_cast<int64_t>(edge_segments.size()); ++edge) {
    const auto segment = edge_segments[edge];
    if (segment < 0) continue;
    const auto clipped = std::clamp(z[segment], scalar_t{0}, static_cast<scalar_t>(counts - 1));
    const auto lo = static_cast<int64_t>(std::floor(clipped));
    const auto hi = std::min(lo + 1, counts - 1);
    const auto alpha = clipped - static_cast<scalar_t>(lo);
    const auto child_fraction = interpolate_count_value(child_fractions + segment * counts, 1, clipped, counts - 1);
    const auto downstream = load[children[edge]] - static_cast<scalar_t>(.5) * c[edge] * child_fraction;
    const auto cap = interp_size_1d(cap_by_size, size_count, bsu[segment]);
    for (int selector = 0; selector < 2; ++selector) {
      const auto count = selector == 0 ? lo : hi;
      const auto weight = selector == 0 ? scalar_t{1} - alpha : alpha;
      if (!count || weight == 0) continue;
      auto current_slew = slew[parents[edge]];
      scalar_t last_input = 0, last_load = 0, last_delay = 0;
      const auto* row = fractions + (segment * counts + count) * counts;
      for (int64_t step = 0; step < count; ++step) {
        const auto wire = r[edge] * row[step] * (cap + static_cast<scalar_t>(.5) * c[edge] * row[step]);
        const auto delta = log10 * wire;
        current_slew = std::sqrt(current_slew * current_slew + delta * delta);
        last_input = current_slew;
        last_load = (step + 1 < count ? cap : downstream) + c[edge] * row[step + 1];
        last_delay = lookup_lut_3d(delay_lut, size_count, slew_count, load_count,
            slew_axis, load_axis, bsu[segment], current_slew, last_load);
        current_slew = lookup_lut_3d(slew_lut, size_count, slew_count, load_count,
            slew_axis, load_axis, bsu[segment], current_slew, last_load);
      }
      output[segment] += weight * last_input;
      output[segments + segment] += weight * last_load;
      output[2 * segments + segment] += weight * last_delay;
      output[3 * segments + segment] += weight * current_slew;
    }
  }
  return {values[0], values[1], values[2], values[3]};
}

class SegmentTransferFunction : public torch::autograd::Function<SegmentTransferFunction> {
 public:
  static torch::autograd::variable_list forward(torch::autograd::AutogradContext* context,
      torch::Tensor net_topo_start,
      torch::Tensor flat_topo_node_id,
      torch::Tensor edge_start,
      torch::Tensor edge_parent_compact_id,
      torch::Tensor edge_child_compact_id,
      torch::Tensor edge_resistance,
      torch::Tensor edge_capacitance,
      torch::Tensor node_capacitance,
      torch::Tensor edge_to_segment_id,
      torch::Tensor driver_arrival,
      torch::Tensor driver_slew,
      torch::Tensor z_value,
      torch::Tensor bsu_index,
      torch::Tensor load_input_cap,
      torch::Tensor buffer_input_cap_by_size,
      torch::Tensor buffer_slew_axis,
      torch::Tensor buffer_load_axis,
      torch::Tensor buffer_delay_lut,
      torch::Tensor buffer_output_slew_lut,
      torch::Tensor parent_cap_fraction,
      torch::Tensor child_cap_fraction,
      torch::Tensor segment_sub_resistance_fraction,
      torch::Tensor segment_retained_upstream_cap,
      torch::Tensor sink_node_id,
      torch::Tensor sink_net_index,
      torch::Tensor sink_node_compact_id,
      torch::Tensor buffer_slew_limits,
      torch::Tensor buffer_cap_limits,
      bool count_gradient_enabled) {
    SegmentTransferInput input;
    input.net_topo_start = net_topo_start;
    input.flat_topo_node_id = flat_topo_node_id;
    input.edge_start = edge_start;
    input.edge_parent_compact_id = edge_parent_compact_id;
    input.edge_child_compact_id = edge_child_compact_id;
    input.edge_resistance = edge_resistance;
    input.edge_capacitance = edge_capacitance;
    input.node_capacitance = node_capacitance;
    input.edge_to_segment_id = edge_to_segment_id;
    input.driver_arrival = driver_arrival;
    input.driver_slew = driver_slew;
    input.z_value = z_value;
    input.bsu_index = bsu_index;
    input.load_input_cap = load_input_cap;
    input.buffer_input_cap_by_size = buffer_input_cap_by_size;
    input.buffer_slew_axis = buffer_slew_axis;
    input.buffer_load_axis = buffer_load_axis;
    input.buffer_delay_lut = buffer_delay_lut;
    input.buffer_output_slew_lut = buffer_output_slew_lut;
    input.parent_cap_fraction = parent_cap_fraction;
    input.child_cap_fraction = child_cap_fraction;
    input.segment_sub_resistance_fraction = segment_sub_resistance_fraction;
    input.segment_retained_upstream_cap = segment_retained_upstream_cap;
    input.sink_node_id = sink_node_id;
    input.sink_net_index = sink_net_index;
    input.sink_node_compact_id = sink_node_compact_id;
    input.buffer_slew_limits = buffer_slew_limits;
    input.buffer_cap_limits = buffer_cap_limits;
    input.count_gradient_enabled = count_gradient_enabled;
    input.z_value = z_value.clamp(0., parent_cap_fraction.size(1) - 1.);
    input.bsu_index = bsu_index.clamp(0., buffer_input_cap_by_size.numel() - 1.);
    auto values = segment_count_transfer_forward(input);
    const auto empty = torch::zeros({0}, node_capacitance.options());
    if (!values.sink_arrival.defined()) values.sink_arrival = empty;
    if (!values.sink_slew.defined()) values.sink_slew = empty;
    if (!values.sink_load.defined()) values.sink_load = empty;
    if (!values.sink_net_index.defined()) values.sink_net_index = sink_net_index;
    auto roots = net_topo_start.slice(0, 0, net_topo_start.numel() - 1).to(torch::kLong);
    auto driver_net_cap = values.node_load.index_select(0, roots);
    context->saved_data["count_gradient_enabled"] = count_gradient_enabled;
    context->save_for_backward({
        net_topo_start,
        flat_topo_node_id,
        edge_start,
        edge_parent_compact_id,
        edge_child_compact_id,
        edge_resistance,
        edge_capacitance,
        node_capacitance,
        edge_to_segment_id,
        driver_arrival,
        driver_slew,
        z_value,
        bsu_index,
        load_input_cap,
        buffer_input_cap_by_size,
        buffer_slew_axis,
        buffer_load_axis,
        buffer_delay_lut,
        buffer_output_slew_lut,
        parent_cap_fraction,
        child_cap_fraction,
        segment_sub_resistance_fraction,
        segment_retained_upstream_cap,
        sink_node_id,
        sink_net_index,
        sink_node_compact_id,
        buffer_slew_limits,
        buffer_cap_limits,
        values.node_load, values.node_slew, values.effective_node_cap});
    context->mark_non_differentiable({values.node_load, values.node_arrival,
        values.node_slew, values.effective_node_cap, values.sink_node_id, values.sink_net_index});
    return {
        values.buffer_cap_violation,
        values.buffer_slew_violation,
        values.effective_node_cap,
        values.node_arrival,
        values.node_load,
        values.node_slew,
        values.segment_delay,
        values.segment_output_slew,
        values.segment_upstream_visible_input_cap,
        values.sink_arrival,
        values.sink_load,
        values.sink_net_index,
        values.sink_node_id,
        values.sink_slew,
        driver_net_cap};
  }

  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* context,
      torch::autograd::variable_list gradients) {
    torch::NoGradGuard no_grad;
    const auto saved = context->get_saved_variables();
    SegmentTransferInput input;
    input.net_topo_start = saved[0];
    input.flat_topo_node_id = saved[1];
    input.edge_start = saved[2];
    input.edge_parent_compact_id = saved[3];
    input.edge_child_compact_id = saved[4];
    input.edge_resistance = saved[5];
    input.edge_capacitance = saved[6];
    input.node_capacitance = saved[7];
    input.edge_to_segment_id = saved[8];
    input.driver_arrival = saved[9];
    input.driver_slew = saved[10];
    input.z_value = saved[11];
    input.bsu_index = saved[12];
    input.load_input_cap = saved[13];
    input.buffer_input_cap_by_size = saved[14];
    input.buffer_slew_axis = saved[15];
    input.buffer_load_axis = saved[16];
    input.buffer_delay_lut = saved[17];
    input.buffer_output_slew_lut = saved[18];
    input.parent_cap_fraction = saved[19];
    input.child_cap_fraction = saved[20];
    input.segment_sub_resistance_fraction = saved[21];
    input.segment_retained_upstream_cap = saved[22];
    input.sink_node_id = saved[23];
    input.sink_net_index = saved[24];
    input.sink_node_compact_id = saved[25];
    input.buffer_slew_limits = saved[26];
    input.buffer_cap_limits = saved[27];
    input.count_gradient_enabled = context->saved_data["count_gradient_enabled"].toBool();
    const auto original_z = input.z_value;
    const auto original_bsu = input.bsu_index;
    input.z_value = original_z.clamp(0., input.parent_cap_fraction.size(1) - 1.);
    input.bsu_index = original_bsu.clamp(0., input.buffer_input_cap_by_size.numel() - 1.);
    SegmentTransferResult state;
    state.node_load = saved[28];
    state.node_slew = saved[29];
    state.effective_node_cap = saved[30];
    const auto gradient = [&](int index, const torch::Tensor& reference) {
      return gradients[index].defined() ? gradients[index].to(reference.options()).contiguous()
                                        : torch::zeros_like(reference);
    };
    SegmentTransferAdjoints adjoints;
    adjoints.grad_segment_delay = gradient(6, input.z_value);
    adjoints.grad_segment_output_slew = gradient(7, input.z_value);
    adjoints.grad_segment_upstream_cap = gradient(8, input.z_value);
    const auto sinks = input.sink_node_compact_id.numel();
    const auto zero_sinks = torch::zeros({sinks}, input.z_value.options());
    adjoints.grad_sink_arrival = gradient(9, zero_sinks);
    adjoints.grad_sink_slew = gradient(13, zero_sinks);
    adjoints.grad_sink_load = gradient(10, zero_sinks);
    auto roots = input.net_topo_start.slice(0, 0, input.net_topo_start.numel() - 1).to(torch::kLong);
    auto root_gradient = gradient(14, torch::zeros({roots.numel()}, input.z_value.options()));
    const auto root_zeros = torch::zeros_like(root_gradient);
    input.sink_node_compact_id = torch::cat({input.sink_node_compact_id.to(torch::kLong), roots});
    adjoints.grad_sink_load = torch::cat({adjoints.grad_sink_load, root_gradient});
    adjoints.grad_sink_arrival = torch::cat({adjoints.grad_sink_arrival, root_zeros});
    adjoints.grad_sink_slew = torch::cat({adjoints.grad_sink_slew, root_zeros});
    auto zero_violations = torch::zeros({input.z_value.numel(), input.parent_cap_fraction.size(1) - 1},
        input.z_value.options());
    adjoints.grad_buffer_slew_violation = gradient(1, zero_violations);
    adjoints.grad_buffer_cap_violation = gradient(0, zero_violations);
    auto vjp = segment_count_transfer_backward(input, state, adjoints);
    vjp.grad_z *= (original_z >= 0.) & (original_z <= input.parent_cap_fraction.size(1) - 1.);
    vjp.grad_bsu *= (original_bsu >= 0.) & (original_bsu <= input.buffer_input_cap_by_size.numel() - 1.);
    return {
        {},
        {},
        {},
        {},
        {},
        vjp.grad_edge_resistance,
        vjp.grad_edge_capacitance,
        vjp.grad_node_capacitance,
        {},
        vjp.grad_driver_arrival,
        vjp.grad_driver_slew,
        vjp.grad_z,
        vjp.grad_bsu,
        vjp.grad_load_input_cap,
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {}};
  }
};

}  // namespace

SegmentTransferAutogradResult segment_count_transfer_apply(const SegmentTransferInput& input) {
  const auto outputs = SegmentTransferFunction::apply(
      input.net_topo_start,
      input.flat_topo_node_id,
      input.edge_start,
      input.edge_parent_compact_id,
      input.edge_child_compact_id,
      input.edge_resistance,
      input.edge_capacitance,
      input.node_capacitance,
      input.edge_to_segment_id,
      input.driver_arrival,
      input.driver_slew,
      input.z_value,
      input.bsu_index,
      input.load_input_cap,
      input.buffer_input_cap_by_size,
      input.buffer_slew_axis,
      input.buffer_load_axis,
      input.buffer_delay_lut,
      input.buffer_output_slew_lut,
      input.parent_cap_fraction,
      input.child_cap_fraction,
      input.segment_sub_resistance_fraction,
      input.segment_retained_upstream_cap,
      input.sink_node_id,
      input.sink_net_index,
      input.sink_node_compact_id,
      input.buffer_slew_limits,
      input.buffer_cap_limits,
      input.count_gradient_enabled);
  SegmentTransferAutogradResult result;
  result.values.buffer_cap_violation = outputs[0];
  result.values.buffer_slew_violation = outputs[1];
  result.values.effective_node_cap = outputs[2];
  result.values.node_arrival = outputs[3];
  result.values.node_load = outputs[4];
  result.values.node_slew = outputs[5];
  result.values.segment_delay = outputs[6];
  result.values.segment_output_slew = outputs[7];
  result.values.segment_upstream_visible_input_cap = outputs[8];
  result.values.sink_arrival = outputs[9];
  result.values.sink_load = outputs[10];
  result.values.sink_net_index = outputs[11];
  result.values.sink_node_id = outputs[12];
  result.values.sink_slew = outputs[13];
  result.driver_net_cap = outputs[14];
  {
    torch::NoGradGuard no_grad;
    AT_DISPATCH_FLOATING_TYPES(input.z_value.scalar_type(), "segment_transfer_buffer_state", [&] {
      result.buffers = buffer_state<scalar_t>(input, result.values);
    });
  }
  return result;
}

}  // namespace ecc_placeopt::ops
