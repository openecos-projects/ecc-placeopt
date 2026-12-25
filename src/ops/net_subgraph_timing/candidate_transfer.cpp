// CPU candidate traversal and reverse pass from net_subgraph_timing.cpp and
// candidate_backward_cpu.cpp. Keep scalar arithmetic and traversal unchanged;
// typed payloads replace Python dictionaries and the autograd wrapper.
#include <ecc_placeopt/ops/net_subgraph_timing/candidate_transfer.h>
#include "src/candidate_backward_math.h"
#include "candidate_transfer_cuda.h"
#include <torch/csrc/autograd/custom_function.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace ecc_placeopt::ops {
namespace {

void checkIndex(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.device().is_cpu() && t.dim() == 1 && t.is_contiguous() && t.scalar_type() == at::kLong,
              name, " must be a contiguous CPU int64 vector");
}
void checkFloat(const at::Tensor& t, const char* name, at::ScalarType dtype) {
  TORCH_CHECK(t.device().is_cpu() && t.dim() == 1 && t.is_contiguous() && t.scalar_type() == dtype,
              name, " must be a contiguous CPU vector of the timing dtype");
}
std::vector<int64_t> indices(const torch::Tensor& t, const char* name) {
  checkIndex(t, name);
  const auto* data = t.data_ptr<int64_t>();
  return t.numel() ? std::vector<int64_t>(data, data + t.numel()) : std::vector<int64_t>{};
}


template <typename scalar_t>
CandidateTransferResult forward_impl(
    const std::vector<int64_t>& topo,
    const std::vector<int64_t>& topo_start,
    const std::vector<int64_t>& parents,
    const std::vector<int64_t>& child_start,
    const std::vector<int64_t>& children,
    const at::Tensor& edge_resistance,
    const at::Tensor& node_capacitance,
    const at::Tensor& edge_capacitance,
    const at::Tensor& driver_arrival,
    const at::Tensor& driver_slew,
    const std::vector<int64_t>& candidate_node_id,
    const at::Tensor& candidate_bu,
    const at::Tensor& buffer_input_cap,
    const at::Tensor& buffer_delay,
    const at::Tensor& buffer_output_slew,
    const std::vector<int64_t>& sink_node_id,
    const at::Tensor& sink_net_index) {
  const int64_t num_nodes = node_capacitance.numel();
  const bool has_edge_cap = edge_capacitance.numel() > 0;
  const bool has_sinks = !sink_node_id.empty();
  const bool has_sink_net_index = sink_net_index.numel() > 0;

  auto effective_node_cap = node_capacitance.clone();
  auto bu_by_node = at::zeros_like(node_capacitance);
  auto buffer_input_cap_by_node = at::zeros_like(node_capacitance);
  auto buffer_delay_by_node = at::zeros_like(node_capacitance);
  auto buffer_output_slew_by_node = at::zeros_like(node_capacitance);

  scalar_t* effective_ptr = effective_node_cap.data_ptr<scalar_t>();
  scalar_t* bu_by_node_ptr = bu_by_node.data_ptr<scalar_t>();
  scalar_t* buffer_input_cap_by_node_ptr = buffer_input_cap_by_node.data_ptr<scalar_t>();
  scalar_t* buffer_delay_by_node_ptr = buffer_delay_by_node.data_ptr<scalar_t>();
  scalar_t* buffer_output_slew_by_node_ptr = buffer_output_slew_by_node.data_ptr<scalar_t>();

  const scalar_t* edge_cap_ptr = has_edge_cap ? edge_capacitance.data_ptr<scalar_t>() : nullptr;
  if (has_edge_cap) {
    for (int64_t child = 0; child < num_nodes; ++child) {
      const int64_t parent = parents[static_cast<size_t>(child)];
      if (parent < 0) {
        continue;
      }
      TORCH_CHECK(parent < num_nodes, "pin_fa parent is out of range");
      const scalar_t half_cap = static_cast<scalar_t>(0.5) * edge_cap_ptr[child];
      effective_ptr[parent] += half_cap;
      effective_ptr[child] += half_cap;
    }
  }

  const scalar_t* candidate_bu_ptr = candidate_bu.data_ptr<scalar_t>();
  const scalar_t* buffer_input_cap_ptr = buffer_input_cap.data_ptr<scalar_t>();
  const scalar_t* buffer_delay_ptr = buffer_delay.data_ptr<scalar_t>();
  const scalar_t* buffer_output_slew_ptr = buffer_output_slew.data_ptr<scalar_t>();
  for (int64_t index = 0; index < static_cast<int64_t>(candidate_node_id.size()); ++index) {
    const int64_t node = candidate_node_id[static_cast<size_t>(index)];
    TORCH_CHECK(node >= 0 && node < num_nodes, "candidate_node_id is out of range");
    bu_by_node_ptr[node] = candidate_bu_ptr[index];
    buffer_input_cap_by_node_ptr[node] = buffer_input_cap_ptr[index];
    buffer_delay_by_node_ptr[node] = buffer_delay_ptr[index];
    buffer_output_slew_by_node_ptr[node] = buffer_output_slew_ptr[index];
  }

  auto lout = effective_node_cap.clone();
  auto lin = effective_node_cap.clone();
  scalar_t* lout_ptr = lout.data_ptr<scalar_t>();
  scalar_t* lin_ptr = lin.data_ptr<scalar_t>();

  const int64_t num_nets = static_cast<int64_t>(topo_start.size()) - 1;
  for (int64_t net_idx = 0; net_idx < num_nets; ++net_idx) {
    const int64_t begin = topo_start[static_cast<size_t>(net_idx)];
    const int64_t end = topo_start[static_cast<size_t>(net_idx + 1)];
    for (int64_t pos = end - 1; pos >= begin; --pos) {
      const int64_t node = topo[static_cast<size_t>(pos)];
      TORCH_CHECK(node >= 0 && node < num_nodes, "topology node is out of range");
      scalar_t children_load = static_cast<scalar_t>(0);
      for (int64_t edge_idx = child_start[static_cast<size_t>(node)];
           edge_idx < child_start[static_cast<size_t>(node + 1)];
           ++edge_idx) {
        const int64_t child = children[static_cast<size_t>(edge_idx)];
        TORCH_CHECK(child >= 0 && child < num_nodes, "child node is out of range");
        children_load += lin_ptr[child];
      }
      const scalar_t node_lout = effective_ptr[node] + children_load;
      const scalar_t bu = bu_by_node_ptr[node];
      lout_ptr[node] = node_lout;
      lin_ptr[node] =
          (static_cast<scalar_t>(1) - bu) * node_lout + bu * buffer_input_cap_by_node_ptr[node];
    }
  }

  auto arrival_in = at::zeros_like(node_capacitance);
  auto arrival_out = at::zeros_like(node_capacitance);
  auto slew_in = at::zeros_like(node_capacitance);
  auto slew_out = at::zeros_like(node_capacitance);

  scalar_t* arrival_in_ptr = arrival_in.data_ptr<scalar_t>();
  scalar_t* arrival_out_ptr = arrival_out.data_ptr<scalar_t>();
  scalar_t* slew_in_ptr = slew_in.data_ptr<scalar_t>();
  scalar_t* slew_out_ptr = slew_out.data_ptr<scalar_t>();

  const scalar_t* edge_res_ptr = edge_resistance.data_ptr<scalar_t>();
  const scalar_t* driver_arrival_ptr = driver_arrival.data_ptr<scalar_t>();
  const scalar_t* driver_slew_ptr = driver_slew.data_ptr<scalar_t>();
  const scalar_t log10 = static_cast<scalar_t>(std::log(10.0));

  for (int64_t net_idx = 0; net_idx < num_nets; ++net_idx) {
    const int64_t begin = topo_start[static_cast<size_t>(net_idx)];
    const int64_t end = topo_start[static_cast<size_t>(net_idx + 1)];
    if (begin == end) {
      continue;
    }
    const int64_t root = topo[static_cast<size_t>(begin)];
    TORCH_CHECK(root >= 0 && root < num_nodes, "root node is out of range");
    arrival_in_ptr[root] = driver_arrival_ptr[net_idx];
    arrival_out_ptr[root] = arrival_in_ptr[root];
    slew_in_ptr[root] = driver_slew_ptr[net_idx];
    slew_out_ptr[root] = slew_in_ptr[root];

    for (int64_t pos = begin; pos < end; ++pos) {
      const int64_t node = topo[static_cast<size_t>(pos)];
      const int64_t parent = parents[static_cast<size_t>(node)];
      if (parent >= 0) {
        TORCH_CHECK(parent < num_nodes, "pin_fa parent is out of range");
        const scalar_t wire_delta = edge_res_ptr[node] * lin_ptr[node];
        arrival_in_ptr[node] = arrival_out_ptr[parent] + wire_delta;
        const scalar_t slew_delta = log10 * wire_delta;
        slew_in_ptr[node] = std::sqrt(
            slew_out_ptr[parent] * slew_out_ptr[parent] + slew_delta * slew_delta);
      }

      const scalar_t bu = bu_by_node_ptr[node];
      arrival_out_ptr[node] = arrival_in_ptr[node] + bu * buffer_delay_by_node_ptr[node];
      slew_out_ptr[node] =
          (static_cast<scalar_t>(1) - bu) * slew_in_ptr[node] +
          bu * buffer_output_slew_by_node_ptr[node];
    }
  }

  CandidateTransferResult result;
  result.lout = lout;
  result.lin = lin;
  result.effective_node_cap = effective_node_cap;
  result.arrival_in = arrival_in;
  result.arrival_out = arrival_out;
  result.slew_in = slew_in;
  result.slew_out = slew_out;

  if (has_sinks) {
    auto sink_index = at::empty({static_cast<int64_t>(sink_node_id.size())}, at::TensorOptions().dtype(at::kLong));
    int64_t* sink_index_ptr = sink_index.data_ptr<int64_t>();
    for (int64_t i = 0; i < static_cast<int64_t>(sink_node_id.size()); ++i) {
      const int64_t node = sink_node_id[static_cast<size_t>(i)];
      TORCH_CHECK(node >= 0 && node < num_nodes, "sink_node_id is out of range");
      sink_index_ptr[i] = node;
    }
    result.sink_arrival = arrival_out.index_select(0, sink_index);
    result.sink_slew = slew_out.index_select(0, sink_index);
    result.sink_load = lin.index_select(0, sink_index);
    result.sink_cap = effective_node_cap.index_select(0, sink_index);
    if (has_sink_net_index) {
      // Physical sink-net identity belongs to the typed input.
    }
  }

  return result;
}


CandidateAdjoints raw_backward(
    at::Tensor net_flat_topo_sort,
    at::Tensor net_flat_topo_sort_start,
    at::Tensor pin_fa,
    at::Tensor flat_pin_to_start,
    at::Tensor flat_pin_to,
    at::Tensor edge_resistance,
    at::Tensor candidate_index_by_node,
    at::Tensor candidate_bu,
    at::Tensor buffer_input_cap,
    at::Tensor buffer_delay,
    at::Tensor buffer_output_slew,
    at::Tensor sink_node_id,
    at::Tensor sink_net_index,
    at::Tensor lin,
    at::Tensor lout,
    at::Tensor slew_in,
    at::Tensor slew_out,
    at::Tensor grad_lout_input,
    at::Tensor grad_lin_input,
    at::Tensor grad_arrival_in_input,
    at::Tensor grad_arrival_out_input,
    at::Tensor grad_slew_in_input,
    at::Tensor grad_slew_out_input,
    at::Tensor grad_sink_arrival,
    at::Tensor grad_sink_slew,
    at::Tensor grad_sink_load,
    at::Tensor grad_sink_net_delay,
    at::Tensor grad_sink_net_impulse) {
#if ECC_PLACEOPT_HAS_CUDA
  if (lin.is_cuda()) return candidate_cuda_backward(net_flat_topo_sort, net_flat_topo_sort_start, pin_fa, flat_pin_to_start, flat_pin_to, edge_resistance, candidate_index_by_node, candidate_bu, buffer_input_cap, buffer_delay, buffer_output_slew, sink_node_id, sink_net_index, lin, lout, slew_in, slew_out, grad_lout_input, grad_lin_input, grad_arrival_in_input, grad_arrival_out_input, grad_slew_in_input, grad_slew_out_input, grad_sink_arrival, grad_sink_slew, grad_sink_load, grad_sink_net_delay, grad_sink_net_impulse);
#endif
  const auto scalar_type = lin.scalar_type();
  for (const auto& entry : {
           std::pair<const at::Tensor*, const char*>{&net_flat_topo_sort, "net_flat_topo_sort"},
           {&net_flat_topo_sort_start, "net_flat_topo_sort_start"},
           {&pin_fa, "pin_fa"},
           {&flat_pin_to_start, "flat_pin_to_start"},
           {&flat_pin_to, "flat_pin_to"},
           {&candidate_index_by_node, "candidate_index_by_node"},
           {&sink_node_id, "sink_node_id"},
           {&sink_net_index, "sink_net_index"}}) {
    checkIndex(*entry.first, entry.second);
  }
  for (const auto& entry : {
           std::pair<const at::Tensor*, const char*>{&edge_resistance, "edge_resistance"},
           {&candidate_bu, "candidate_bu"},
           {&buffer_input_cap, "buffer_input_cap"},
           {&buffer_delay, "buffer_delay"},
           {&buffer_output_slew, "buffer_output_slew"},
           {&lin, "lin"},
           {&lout, "lout"},
           {&slew_in, "slew_in"},
           {&slew_out, "slew_out"},
           {&grad_lout_input, "grad_lout"},
           {&grad_lin_input, "grad_lin"},
           {&grad_arrival_in_input, "grad_arrival_in"},
           {&grad_arrival_out_input, "grad_arrival_out"},
           {&grad_slew_in_input, "grad_slew_in"},
           {&grad_slew_out_input, "grad_slew_out"},
           {&grad_sink_arrival, "grad_sink_arrival"},
           {&grad_sink_slew, "grad_sink_slew"},
           {&grad_sink_load, "grad_sink_load"},
           {&grad_sink_net_delay, "grad_sink_net_delay"},
           {&grad_sink_net_impulse, "grad_sink_net_impulse"}}) {
    checkFloat(*entry.first, entry.second, scalar_type);
  }
  const auto nodes = lin.numel(), candidates = candidate_bu.numel();
  TORCH_CHECK(net_flat_topo_sort_start.numel() >= 1 && pin_fa.numel() == nodes &&
              flat_pin_to_start.numel() == nodes + 1 && candidate_index_by_node.numel() == nodes,
              "candidate backward forest shape mismatch");
  for (const auto& value : {edge_resistance, lout, slew_in, slew_out, grad_lout_input,
                            grad_lin_input, grad_arrival_in_input, grad_arrival_out_input,
                            grad_slew_in_input, grad_slew_out_input}) {
    TORCH_CHECK(value.numel() == nodes, "candidate backward node shape mismatch");
  }
  for (const auto& value : {buffer_input_cap, buffer_delay, buffer_output_slew}) {
    TORCH_CHECK(value.numel() == candidates, "candidate backward buffer shape mismatch");
  }
  for (const auto& value : {sink_net_index, grad_sink_arrival, grad_sink_slew, grad_sink_load,
                            grad_sink_net_delay, grad_sink_net_impulse}) {
    TORCH_CHECK(value.numel() == sink_node_id.numel(), "candidate backward sink shape mismatch");
  }
  const auto nets = net_flat_topo_sort_start.numel() - 1;
  const auto* starts = net_flat_topo_sort_start.data_ptr<int64_t>();
  const auto* topo = net_flat_topo_sort.data_ptr<int64_t>();
  const auto* parents = pin_fa.data_ptr<int64_t>();
  const auto* child_starts = flat_pin_to_start.data_ptr<int64_t>();
  const auto* children = flat_pin_to.data_ptr<int64_t>();
  TORCH_CHECK(starts[0] == 0 && starts[nets] == net_flat_topo_sort.numel() &&
              child_starts[0] == 0 && child_starts[nodes] == flat_pin_to.numel(),
              "candidate backward CSR range mismatch");
  std::vector<int64_t> owner(nodes, -1);
  for (int64_t net = 0; net < nets; ++net) {
    TORCH_CHECK(starts[net] <= starts[net + 1] && starts[net + 1] <= net_flat_topo_sort.numel(), "candidate backward net offsets not ordered");
    for (int64_t row = starts[net]; row < starts[net + 1]; ++row) {
      const auto node = topo[row];
      TORCH_CHECK(node >= 0 && node < nodes && owner[node] == -1,
                  "candidate backward needs disjoint net trees");
      owner[node] = net;
    }
  }
  for (int64_t node = 0; node < nodes; ++node) {
    const auto candidate = candidate_index_by_node.data_ptr<int64_t>()[node];
    TORCH_CHECK(candidate >= -1 && candidate < candidates && parents[node] >= -1 && parents[node] < nodes,
                "candidate backward node index out of range");
    TORCH_CHECK(child_starts[node] <= child_starts[node + 1] && child_starts[node + 1] <= flat_pin_to.numel(), "candidate backward child offsets not ordered");
    if (owner[node] < 0) continue;
    TORCH_CHECK(parents[node] < 0 || owner[parents[node]] == owner[node],
                "candidate backward parent crosses net tree");
    for (int64_t row = child_starts[node]; row < child_starts[node + 1]; ++row) {
      const auto child = children[row];
      TORCH_CHECK(child >= 0 && child < nodes && owner[child] == owner[node],
                  "candidate backward child crosses net tree");
    }
  }
  for (int64_t row = 0; row < sink_node_id.numel(); ++row) {
    const auto node = sink_node_id.data_ptr<int64_t>()[row];
    TORCH_CHECK(node >= 0 && node < nodes, "candidate backward sink node out of range");
  }
  auto grad_lout = grad_lout_input.clone();
  auto grad_lin = grad_lin_input.clone();
  auto grad_arrival_in = grad_arrival_in_input.clone();
  auto grad_arrival_out = grad_arrival_out_input.clone();
  auto grad_slew_in = grad_slew_in_input.clone();
  auto grad_slew_out = grad_slew_out_input.clone();
  // Keep independent tensors; only their clearing is combined by the launcher.
  auto grad_driver_arrival = at::zeros(
      {net_flat_topo_sort_start.numel() - 1}, lin.options());
  auto grad_driver_slew = at::zeros(grad_driver_arrival.sizes(), grad_driver_arrival.options());
  auto grad_candidate_bu = at::zeros(candidate_bu.sizes(), candidate_bu.options());
  auto grad_buffer_input_cap = at::zeros(buffer_input_cap.sizes(), buffer_input_cap.options());
  auto grad_buffer_delay = at::zeros(buffer_delay.sizes(), buffer_delay.options());
  auto grad_buffer_output_slew = at::zeros(buffer_output_slew.sizes(), buffer_output_slew.options());
  const int32_t net_count = static_cast<int32_t>(net_flat_topo_sort_start.numel() - 1);
  const auto compute = [&](auto sample) {
    using scalar_t = decltype(sample);
    const auto* sinks = sink_node_id.data_ptr<int64_t>();
    const auto* nets = sink_net_index.data_ptr<int64_t>();
    const auto* starts = net_flat_topo_sort_start.data_ptr<int64_t>();
    const auto* topo = net_flat_topo_sort.data_ptr<int64_t>();
    auto* ga = grad_arrival_out.data_ptr<scalar_t>(); auto* gs = grad_slew_out.data_ptr<scalar_t>();
    auto* gl = grad_lin.data_ptr<scalar_t>(); const auto* slew = slew_out.data_ptr<scalar_t>();
    for (int64_t i = 0; i < sink_node_id.numel(); ++i) {
      const auto node = sinks[i], net = nets[i];
      ga[node] += grad_sink_arrival.data_ptr<scalar_t>()[i];
      gs[node] += grad_sink_slew.data_ptr<scalar_t>()[i];
      gl[node] += grad_sink_load.data_ptr<scalar_t>()[i];
      const auto delay = grad_sink_net_delay.data_ptr<scalar_t>()[i];
      const auto impulse = grad_sink_net_impulse.data_ptr<scalar_t>()[i];
      ga[node] += delay;
      gs[node] += scalar_t(2) * slew[node] * impulse;
      if (net >= 0 && net < net_count && owner[node] >= 0 && starts[net] != starts[net + 1]) {
        const auto root = topo[starts[net]];
        if (candidate_index_by_node.data_ptr<int64_t>()[root] >= 0) {
          // CPU sink-relative outputs subtract the input driver timing, before
          // any candidate at the root. Preserve that boundary in its adjoint.
          grad_driver_arrival.data_ptr<scalar_t>()[net] -= delay;
          grad_driver_slew.data_ptr<scalar_t>()[net] -=
              scalar_t(2) * slew_in.data_ptr<scalar_t>()[root] * impulse;
        } else {
          ga[root] -= delay; gs[root] -= scalar_t(2) * slew[root] * impulse;
        }
      }
    }
    #pragma omp parallel for if(net_count >= 64) num_threads(at::get_num_threads()) schedule(static)
    for (int32_t net = 0; net < net_count; ++net) {
    candidateBackwardNet<scalar_t>(net,
        net_flat_topo_sort.data_ptr<int64_t>(),
        net_flat_topo_sort_start.data_ptr<int64_t>(),
        pin_fa.data_ptr<int64_t>(),
        flat_pin_to_start.data_ptr<int64_t>(),
        flat_pin_to.data_ptr<int64_t>(),
        edge_resistance.data_ptr<scalar_t>(),
        candidate_index_by_node.data_ptr<int64_t>(),
        candidate_bu.data_ptr<scalar_t>(),
        buffer_input_cap.data_ptr<scalar_t>(),
        buffer_delay.data_ptr<scalar_t>(),
        buffer_output_slew.data_ptr<scalar_t>(),
        lin.data_ptr<scalar_t>(),
        lout.data_ptr<scalar_t>(),
        slew_in.data_ptr<scalar_t>(),
        slew_out.data_ptr<scalar_t>(),
        grad_lout.data_ptr<scalar_t>(),
        grad_lin.data_ptr<scalar_t>(),
        grad_arrival_in.data_ptr<scalar_t>(),
        grad_arrival_out.data_ptr<scalar_t>(),
        grad_slew_in.data_ptr<scalar_t>(),
        grad_slew_out.data_ptr<scalar_t>(),
        grad_driver_arrival.data_ptr<scalar_t>(),
        grad_driver_slew.data_ptr<scalar_t>(),
        grad_candidate_bu.data_ptr<scalar_t>(),
        grad_buffer_input_cap.data_ptr<scalar_t>(),
        grad_buffer_delay.data_ptr<scalar_t>(),
        grad_buffer_output_slew.data_ptr<scalar_t>(),
        net_count);
    }
  };
  AT_DISPATCH_FLOATING_TYPES(scalar_type, "candidateNetSubgraphBackwardCpu", [&] { compute(scalar_t(0)); });
  CandidateAdjoints result;
  result.grad_driver_arrival = grad_driver_arrival;
  result.grad_driver_slew = grad_driver_slew;
  result.grad_candidate_bu = grad_candidate_bu;
  result.grad_buffer_input_cap = grad_buffer_input_cap;
  result.grad_buffer_delay = grad_buffer_delay;
  result.grad_buffer_output_slew = grad_buffer_output_slew;
  result.grad_lout = grad_lout;
  result.grad_arrival_in = grad_arrival_in;
  result.grad_slew_in = grad_slew_in;
  result.grad_lin = grad_lin;
  result.grad_arrival_out = grad_arrival_out;
  result.grad_slew_out = grad_slew_out;
  return result;
}


CandidateTransferResult raw_forward(const CandidateTransferInput& input) {
#if ECC_PLACEOPT_HAS_CUDA
  if (input.node_cap.is_cuda()) return candidate_cuda_forward(input);
#endif
  const auto dtype = input.node_cap.scalar_type();
  for (const auto& value : {input.resistance, input.node_cap, input.edge_cap, input.driver_arrival,
                           input.driver_slew, input.activation, input.input_cap, input.delay, input.output_slew})
    checkFloat(value, "candidate timing value", dtype);
  const auto topo = indices(input.topo, "topo"), starts = indices(input.starts, "starts");
  const auto parents = indices(input.parents, "parents"), child_starts = indices(input.child_starts, "child_starts");
  const auto children = indices(input.children, "children"), candidates = indices(input.candidate_nodes, "candidate_nodes");
  const auto sinks = indices(input.sinks, "sinks");
  checkIndex(input.sink_nets, "sink_nets");
  const auto nodes = input.node_cap.numel();
  TORCH_CHECK(!starts.empty() && input.driver_arrival.numel() == static_cast<int64_t>(starts.size()) - 1
      && input.driver_slew.sizes() == input.driver_arrival.sizes(), "candidate driver shape mismatch");
  TORCH_CHECK(input.resistance.numel() == nodes && input.parents.numel() == nodes
      && input.child_starts.numel() == nodes + 1
      && (input.edge_cap.numel() == 0 || input.edge_cap.numel() == nodes), "candidate node shape mismatch");
  TORCH_CHECK(input.activation.numel() == static_cast<int64_t>(candidates.size())
      && input.input_cap.sizes() == input.activation.sizes() && input.delay.sizes() == input.activation.sizes()
      && input.output_slew.sizes() == input.activation.sizes(), "candidate device shape mismatch");
  TORCH_CHECK(input.sink_nets.numel() == input.sinks.numel(), "candidate sink net shape mismatch");
  TORCH_CHECK(starts.front() == 0 && starts.back() == static_cast<int64_t>(topo.size())
      && std::is_sorted(starts.begin(), starts.end()) && child_starts.front() == 0
      && child_starts.back() == static_cast<int64_t>(children.size())
      && std::is_sorted(child_starts.begin(), child_starts.end()), "candidate CSR offsets mismatch");
  for (const auto parent : parents) TORCH_CHECK(parent >= -1 && parent < nodes, "candidate parent out of range");
  CandidateTransferResult result;
  AT_DISPATCH_FLOATING_TYPES(dtype, "candidate_transfer_forward", [&] {
    result = forward_impl<scalar_t>(topo, starts, parents, child_starts, children,
        input.resistance, input.node_cap, input.edge_cap, input.driver_arrival, input.driver_slew,
        candidates, input.activation, input.input_cap, input.delay, input.output_slew, sinks, input.sink_nets);
  });
  // The reference attaches sink-relative outputs using topology ownership,
  // including zero driver values at nodes omitted from a padded forest.
  const auto empty = torch::zeros({0}, input.node_cap.options());
  if (!result.sink_arrival.defined()) {
    result.sink_arrival = empty; result.sink_slew = empty; result.sink_load = empty; result.sink_cap = empty;
    result.sink_net_delay = empty; result.sink_net_impulse = empty;
  } else {
    auto repeats = input.starts.slice(0, 1) - input.starts.slice(0, 0, input.starts.numel() - 1);
    const auto root_values = [&](const torch::Tensor& drivers) {
      return torch::zeros_like(input.node_cap).index_copy(0, input.topo,
          torch::repeat_interleave(drivers, repeats, 0, input.topo.numel()));
    };
    auto root_arrival = root_values(input.driver_arrival).index_select(0, input.sinks);
    auto root_slew = root_values(input.driver_slew).index_select(0, input.sinks);
    result.sink_net_delay = result.sink_arrival - root_arrival;
    result.sink_net_impulse = result.sink_slew * result.sink_slew - root_slew * root_slew;
  }
  return result;
}

class CandidateTransferFunction : public torch::autograd::Function<CandidateTransferFunction> {
 public:
  static torch::autograd::variable_list forward(torch::autograd::AutogradContext* context,
      torch::Tensor topo,
      torch::Tensor starts,
      torch::Tensor parents,
      torch::Tensor child_starts,
      torch::Tensor children,
      torch::Tensor resistance,
      torch::Tensor node_cap,
      torch::Tensor edge_cap,
      torch::Tensor driver_arrival,
      torch::Tensor driver_slew,
      torch::Tensor candidate_nodes,
      torch::Tensor activation,
      torch::Tensor input_cap,
      torch::Tensor delay,
      torch::Tensor output_slew,
      torch::Tensor sinks,
      torch::Tensor sink_nets) {
    CandidateTransferInput input{topo, starts, parents, child_starts, children, resistance, node_cap, edge_cap, driver_arrival, driver_slew, candidate_nodes, activation, input_cap, delay, output_slew, sinks, sink_nets};
    const bool typed = activation.dim() == 2;
    TORCH_CHECK(activation.dim() == 1 || typed, "candidate activation must be a vector or matrix");
    context->saved_data["typed"] = typed;
    context->set_materialize_grads(false);
    torch::Tensor selected;
    if (typed) {
      TORCH_CHECK(input_cap.sizes() == activation.sizes() && delay.sizes() == activation.sizes()
          && output_slew.sizes() == activation.sizes(), "typed candidate device shape mismatch");
      selected = activation.argmax(1, true);
      input.activation = activation.sum(1);
      input.input_cap = input_cap.gather(1, selected).squeeze(1).contiguous();
      input.delay = delay.gather(1, selected).squeeze(1).contiguous();
      input.output_slew = output_slew.gather(1, selected).squeeze(1).contiguous();
    } else selected = candidate_nodes;
    auto result = raw_forward(input);
    context->save_for_backward({topo, starts, parents, child_starts, children, resistance, node_cap, edge_cap, driver_arrival, driver_slew, candidate_nodes, activation, input_cap, delay, output_slew, sinks, sink_nets, selected, input.activation,
        input.input_cap, input.delay, input.output_slew, result.lout, result.lin, result.slew_in, result.slew_out});
    return {result.lout, result.lin, result.effective_node_cap, result.arrival_in, result.arrival_out, result.slew_in, result.slew_out, result.sink_arrival, result.sink_slew, result.sink_load, result.sink_cap, result.sink_net_delay, result.sink_net_impulse};
  }

  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* context,
      torch::autograd::variable_list gradients) {
    torch::NoGradGuard no_grad;
    const auto saved = context->get_saved_variables();
    CandidateTransferInput input{saved[0], saved[1], saved[2], saved[3], saved[4], saved[5], saved[6], saved[7], saved[8], saved[9], saved[10], saved[11], saved[12], saved[13], saved[14], saved[15], saved[16]};
    const auto& selected = saved[17];
    const auto& bu = saved[18];
    const auto& cap = saved[19];
    const auto& delay_value = saved[20];
    const auto& slew_value = saved[21];
    const auto& lout = saved[22];
    const auto& lin = saved[23];
    const auto& slew_in = saved[24];
    const auto& slew_out = saved[25];
    const auto sinks = torch::zeros({input.sinks.numel()}, lin.options());
    const auto grad = [&](int index, const torch::Tensor& reference) {
      return gradients[index].defined() ? gradients[index].contiguous() : torch::zeros_like(reference);
    };
    auto candidate_index = torch::full_like(input.parents, -1);
    candidate_index.index_copy_(0, input.candidate_nodes, torch::arange(input.candidate_nodes.numel(), input.parents.options()));
    auto adjoints = raw_backward(input.topo, input.starts, input.parents, input.child_starts, input.children,
        input.resistance, candidate_index, bu, cap, delay_value, slew_value, input.sinks, input.sink_nets,
        lin, lout, slew_in, slew_out, grad(0, lin), grad(1, lin), grad(3, lin), grad(4, lin),
        grad(5, lin), grad(6, lin), grad(7, sinks), grad(8, sinks), grad(9, sinks), grad(11, sinks), grad(12, sinks));
    if (input.topo.numel() != lin.numel()) {
      auto covered = torch::zeros_like(input.parents, input.parents.options().dtype(torch::kBool))
          .index_fill(0, input.topo, true);
      const auto unvisited_load = adjoints.grad_lout + adjoints.grad_lin;
      for (auto* value : {&adjoints.grad_lout, &adjoints.grad_lin, &adjoints.grad_arrival_in,
                         &adjoints.grad_arrival_out, &adjoints.grad_slew_in, &adjoints.grad_slew_out})
        *value = torch::where(covered, *value, torch::zeros_like(*value));
      if (input.node_cap.is_cpu()) adjoints.grad_lout = torch::where(covered, adjoints.grad_lout, unvisited_load);
    }
    const auto nonroot = input.parents >= 0;
    const auto denominator = torch::where(slew_in != 0., slew_in, torch::ones_like(slew_in));
    const auto slew_gradient = adjoints.grad_slew_in * (std::log(10.) * std::log(10.))
        * input.resistance * lin.square() / denominator;
    const auto resistance_gradient = torch::where(nonroot,
        adjoints.grad_arrival_in * lin + slew_gradient, torch::zeros_like(lin));
    auto node_gradient = adjoints.grad_lout + grad(2, lin);
    if (gradients[10].defined()) node_gradient = node_gradient.index_add(0, input.sinks, gradients[10]);
    if (input.node_cap.is_cuda() && input.topo.numel() != lin.numel()) {
      const auto covered = torch::zeros_like(input.parents, input.parents.options().dtype(torch::kBool))
          .index_fill(0, input.topo, true);
      node_gradient = torch::where(covered, node_gradient, torch::zeros_like(node_gradient));
    }
    const auto edge_gradient = input.edge_cap.numel()
        ? torch::where(nonroot, .5 * (node_gradient + node_gradient.index_select(0, input.parents.clamp_min(0))),
                       torch::zeros_like(node_gradient)) : torch::zeros_like(input.edge_cap);
    auto activation_gradient = adjoints.grad_candidate_bu;
    auto cap_gradient = adjoints.grad_buffer_input_cap;
    auto delay_gradient = adjoints.grad_buffer_delay;
    auto output_slew_gradient = adjoints.grad_buffer_output_slew;
    if (context->saved_data["typed"].toBool()) {
      const auto& nodes = input.candidate_nodes;
      activation_gradient = adjoints.grad_lin.index_select(0, nodes).unsqueeze(1)
              * (input.input_cap - lout.index_select(0, nodes).unsqueeze(1))
          + adjoints.grad_arrival_out.index_select(0, nodes).unsqueeze(1) * input.delay
          + adjoints.grad_slew_out.index_select(0, nodes).unsqueeze(1)
              * (input.output_slew - slew_in.index_select(0, nodes).unsqueeze(1));
      activation_gradient = torch::where((bu > 0.).unsqueeze(1),
          adjoints.grad_candidate_bu.unsqueeze(1), activation_gradient);
      cap_gradient = torch::zeros_like(input.input_cap).scatter(1, selected, cap_gradient.unsqueeze(1));
      delay_gradient = torch::zeros_like(input.delay).scatter(1, selected, delay_gradient.unsqueeze(1));
      output_slew_gradient = torch::zeros_like(input.output_slew).scatter(1, selected, output_slew_gradient.unsqueeze(1));
    }
    return {{}, {}, {}, {}, {}, resistance_gradient, node_gradient, edge_gradient,
        adjoints.grad_driver_arrival, adjoints.grad_driver_slew, {}, activation_gradient,
        cap_gradient, delay_gradient, output_slew_gradient, {}, {}};
  }
};

}  // namespace

CandidateTransferResult candidate_transfer_apply(const CandidateTransferInput& input) {
  const auto outputs = CandidateTransferFunction::apply(input.topo, input.starts, input.parents, input.child_starts, input.children, input.resistance, input.node_cap, input.edge_cap, input.driver_arrival, input.driver_slew, input.candidate_nodes, input.activation, input.input_cap, input.delay, input.output_slew, input.sinks, input.sink_nets);
  return {outputs[0], outputs[1], outputs[2], outputs[3], outputs[4], outputs[5], outputs[6], outputs[7], outputs[8], outputs[9], outputs[10], outputs[11], outputs[12]};
}

}  // namespace ecc_placeopt::ops
