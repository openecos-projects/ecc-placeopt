// Typed CUDA adapter for the original candidate forest forward/reverse kernels.
// Port of segment_transfer_cuda.cpp's candidate wrappers; no Python binding.
#include "candidate_transfer_cuda.h"
#include "utility/src/cuda_tensor.h"
#include "utility/src/utils.h"
#include "src/candidate_sink_gradients.h"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <initializer_list>
#include <utility>

template <typename scalar_t>
void candidateNetSubgraphForwardCudaLauncher(
    const int64_t* net_flat_topo_sort,
    const int64_t* net_flat_topo_sort_start,
    const int64_t* pin_fa,
    const int64_t* flat_pin_to_start,
    const int64_t* flat_pin_to,
    const scalar_t* edge_resistance,
    const scalar_t* node_capacitance,
    const scalar_t* edge_capacitance,
    const scalar_t* driver_arrival,
    const scalar_t* driver_slew,
    const int64_t* candidate_node_id,
    const scalar_t* candidate_bu,
    const scalar_t* buffer_input_cap,
    const scalar_t* buffer_delay,
    const scalar_t* buffer_output_slew,
    const int64_t* sink_node_id,
    const int64_t* sink_net_index,
    int64_t* candidate_index_by_node,
    scalar_t* effective_node_cap,
    scalar_t* lout,
    scalar_t* lin,
    scalar_t* arrival_in,
    scalar_t* arrival_out,
    scalar_t* slew_in,
    scalar_t* slew_out,
    scalar_t* sink_arrival,
    scalar_t* sink_slew,
    scalar_t* sink_load,
    scalar_t* sink_cap,
    scalar_t* sink_net_delay,
    scalar_t* sink_net_impulse,
    int32_t net_count,
    int32_t node_count,
    int32_t candidate_count,
    int32_t sink_count,
    cudaStream_t stream);

template <typename scalar_t>
void candidateNetSubgraphBackwardCudaLauncher(
    const int64_t* net_flat_topo_sort,
    const int64_t* net_flat_topo_sort_start,
    const int64_t* pin_fa,
    const int64_t* flat_pin_to_start,
    const int64_t* flat_pin_to,
    const scalar_t* edge_resistance,
    const int64_t* candidate_index_by_node,
    const scalar_t* candidate_bu,
    const scalar_t* buffer_input_cap,
    const scalar_t* buffer_delay,
    const scalar_t* buffer_output_slew,
    const int64_t* sink_node_id,
    const int64_t* sink_net_index,
    const scalar_t* lin,
    const scalar_t* lout,
    const scalar_t* slew_in,
    const scalar_t* slew_out,
    const scalar_t* grad_sink_arrival,
    const scalar_t* grad_sink_slew,
    const scalar_t* grad_sink_load,
    const scalar_t* grad_sink_net_delay,
    const scalar_t* grad_sink_net_impulse,
    scalar_t* grad_lout,
    scalar_t* grad_lin,
    scalar_t* grad_arrival_in,
    scalar_t* grad_arrival_out,
    scalar_t* grad_slew_in,
    scalar_t* grad_slew_out,
    scalar_t* grad_driver_arrival,
    scalar_t* grad_driver_slew,
    scalar_t* grad_candidate_bu,
    scalar_t* grad_buffer_input_cap,
    scalar_t* grad_buffer_delay,
    scalar_t* grad_buffer_output_slew,
    int32_t net_count,
    int32_t candidate_count,
    int32_t sink_count,
    cudaStream_t stream);

namespace {
void check_int64_cuda_1d(const at::Tensor& tensor, const char* name) {
  CHECK_FLAT_CUDA(tensor);
  CHECK_CONTIGUOUS(tensor);
  TORCH_CHECK(tensor.scalar_type() == at::kLong, name, " must be int64");
}

void check_float_cuda_1d_like(
    const at::Tensor& tensor,
    const char* name,
    at::ScalarType scalar_type) {
  CHECK_FLAT_CUDA(tensor);
  CHECK_CONTIGUOUS(tensor);
  TORCH_CHECK(tensor.scalar_type() == scalar_type, name, " dtype mismatch");
}

void check_same_cuda_device(
    const at::Tensor& reference,
    std::initializer_list<std::pair<const at::Tensor*, const char*>> tensors) {
  for (const auto& entry : tensors) {
    TORCH_CHECK(
        entry.first->device() == reference.device(),
        entry.second,
        " must be on ",
        reference.device(),
        ", got ",
        entry.first->device());
  }
}
}

namespace ecc_placeopt::ops {
CandidateTransferResult candidate_cuda_forward(const CandidateTransferInput& input) {
  const auto& net_flat_topo_sort = input.topo;
  const auto& net_flat_topo_sort_start = input.starts;
  const auto& pin_fa = input.parents;
  const auto& flat_pin_to_start = input.child_starts;
  const auto& flat_pin_to = input.children;
  const auto& edge_resistance = input.resistance;
  const auto& node_capacitance = input.node_cap;
  const auto edge_capacitance = input.edge_cap.numel() ? input.edge_cap : torch::zeros_like(input.node_cap);
  const auto& driver_arrival = input.driver_arrival;
  const auto& driver_slew = input.driver_slew;
  const auto& candidate_node_id = input.candidate_nodes;
  const auto& candidate_bu = input.activation;
  const auto& buffer_input_cap = input.input_cap;
  const auto& buffer_delay = input.delay;
  const auto& buffer_output_slew = input.output_slew;
  const auto& sink_node_id = input.sinks;
  const auto& sink_net_index = input.sink_nets;
  const auto scalar_type = node_capacitance.scalar_type();
  for (const auto& entry : {
           std::pair<const at::Tensor*, const char*>{&net_flat_topo_sort, "net_flat_topo_sort"},
           {&net_flat_topo_sort_start, "net_flat_topo_sort_start"},
           {&pin_fa, "pin_fa"},
           {&flat_pin_to_start, "flat_pin_to_start"},
           {&flat_pin_to, "flat_pin_to"},
           {&candidate_node_id, "candidate_node_id"},
           {&sink_node_id, "sink_node_id"},
           {&sink_net_index, "sink_net_index"}}) {
    check_int64_cuda_1d(*entry.first, entry.second);
  }
  for (const auto& entry : {
           std::pair<const at::Tensor*, const char*>{&edge_resistance, "edge_resistance"},
           {&node_capacitance, "node_capacitance"},
           {&edge_capacitance, "edge_capacitance"},
           {&driver_arrival, "driver_arrival"},
           {&driver_slew, "driver_slew"},
           {&candidate_bu, "candidate_bu"},
           {&buffer_input_cap, "buffer_input_cap"},
           {&buffer_delay, "buffer_delay"},
           {&buffer_output_slew, "buffer_output_slew"}}) {
    check_float_cuda_1d_like(*entry.first, entry.second, scalar_type);
  }
  const int64_t node_count = node_capacitance.numel();
  const int64_t net_count = net_flat_topo_sort_start.numel() - 1;
  const int64_t candidate_count = candidate_node_id.numel();
  const int64_t sink_count = sink_node_id.numel();
  TORCH_CHECK(pin_fa.numel() == node_count, "pin_fa size mismatch");
  TORCH_CHECK(flat_pin_to_start.numel() == node_count + 1, "flat_pin_to_start size mismatch");
  TORCH_CHECK(edge_resistance.numel() == node_count, "edge_resistance size mismatch");
  TORCH_CHECK(edge_capacitance.numel() == node_count, "edge_capacitance size mismatch");
  TORCH_CHECK(driver_arrival.numel() == net_count, "driver_arrival size mismatch");
  TORCH_CHECK(driver_slew.numel() == net_count, "driver_slew size mismatch");
  TORCH_CHECK(candidate_bu.numel() == candidate_count, "candidate_bu size mismatch");
  TORCH_CHECK(buffer_input_cap.numel() == candidate_count, "buffer_input_cap size mismatch");
  TORCH_CHECK(buffer_delay.numel() == candidate_count, "buffer_delay size mismatch");
  TORCH_CHECK(buffer_output_slew.numel() == candidate_count, "buffer_output_slew size mismatch");
  TORCH_CHECK(sink_net_index.numel() == sink_count, "sink_net_index size mismatch");
  check_same_cuda_device(
      node_capacitance,
      {{&net_flat_topo_sort, "net_flat_topo_sort"},
       {&net_flat_topo_sort_start, "net_flat_topo_sort_start"},
       {&pin_fa, "pin_fa"},
       {&flat_pin_to_start, "flat_pin_to_start"},
       {&flat_pin_to, "flat_pin_to"},
       {&edge_resistance, "edge_resistance"},
       {&edge_capacitance, "edge_capacitance"},
       {&driver_arrival, "driver_arrival"},
       {&driver_slew, "driver_slew"},
       {&candidate_node_id, "candidate_node_id"},
       {&candidate_bu, "candidate_bu"},
       {&buffer_input_cap, "buffer_input_cap"},
       {&buffer_delay, "buffer_delay"},
       {&buffer_output_slew, "buffer_output_slew"},
       {&sink_node_id, "sink_node_id"},
       {&sink_net_index, "sink_net_index"}});
  const c10::cuda::CUDAGuard device_guard(node_capacitance.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(node_capacitance.get_device()).stream();

  auto index_options = node_capacitance.options().dtype(at::kLong);
  // The launcher initializes every output in one kernel before propagation.
  auto candidate_index_by_node = fullyWrittenCudaTensor({node_count}, index_options);
  auto effective_node_cap = fullyWrittenCudaTensor(node_capacitance.sizes(), node_capacitance.options());
  auto lout = fullyWrittenCudaTensor(node_capacitance.sizes(), node_capacitance.options());
  auto lin = fullyWrittenCudaTensor(node_capacitance.sizes(), node_capacitance.options());
  auto arrival_in = fullyWrittenCudaTensor(node_capacitance.sizes(), node_capacitance.options());
  auto arrival_out = fullyWrittenCudaTensor(node_capacitance.sizes(), node_capacitance.options());
  auto slew_in = fullyWrittenCudaTensor(node_capacitance.sizes(), node_capacitance.options());
  auto slew_out = fullyWrittenCudaTensor(node_capacitance.sizes(), node_capacitance.options());
  auto sink_arrival = fullyWrittenCudaTensor({sink_count}, node_capacitance.options());
  auto sink_slew = fullyWrittenCudaTensor({sink_count}, node_capacitance.options());
  auto sink_load = fullyWrittenCudaTensor({sink_count}, node_capacitance.options());
  auto sink_cap = fullyWrittenCudaTensor({sink_count}, node_capacitance.options());
  auto sink_net_delay = fullyWrittenCudaTensor({sink_count}, node_capacitance.options());
  auto sink_net_impulse = fullyWrittenCudaTensor({sink_count}, node_capacitance.options());

  AT_DISPATCH_FLOATING_TYPES(scalar_type, "candidateNetSubgraphForwardCuda", [&] {
    candidateNetSubgraphForwardCudaLauncher<scalar_t>(
        net_flat_topo_sort.data_ptr<int64_t>(),
        net_flat_topo_sort_start.data_ptr<int64_t>(),
        pin_fa.data_ptr<int64_t>(),
        flat_pin_to_start.data_ptr<int64_t>(),
        flat_pin_to.data_ptr<int64_t>(),
        edge_resistance.data_ptr<scalar_t>(),
        node_capacitance.data_ptr<scalar_t>(),
        edge_capacitance.data_ptr<scalar_t>(),
        driver_arrival.data_ptr<scalar_t>(),
        driver_slew.data_ptr<scalar_t>(),
        candidate_node_id.data_ptr<int64_t>(),
        candidate_bu.data_ptr<scalar_t>(),
        buffer_input_cap.data_ptr<scalar_t>(),
        buffer_delay.data_ptr<scalar_t>(),
        buffer_output_slew.data_ptr<scalar_t>(),
        sink_node_id.data_ptr<int64_t>(),
        sink_net_index.data_ptr<int64_t>(),
        candidate_index_by_node.data_ptr<int64_t>(),
        effective_node_cap.data_ptr<scalar_t>(),
        lout.data_ptr<scalar_t>(),
        lin.data_ptr<scalar_t>(),
        arrival_in.data_ptr<scalar_t>(),
        arrival_out.data_ptr<scalar_t>(),
        slew_in.data_ptr<scalar_t>(),
        slew_out.data_ptr<scalar_t>(),
        sink_arrival.data_ptr<scalar_t>(),
        sink_slew.data_ptr<scalar_t>(),
        sink_load.data_ptr<scalar_t>(),
        sink_cap.data_ptr<scalar_t>(),
        sink_net_delay.data_ptr<scalar_t>(),
        sink_net_impulse.data_ptr<scalar_t>(),
        static_cast<int32_t>(net_count),
        static_cast<int32_t>(node_count),
        static_cast<int32_t>(candidate_count),
        static_cast<int32_t>(sink_count),
        stream);
  });
  CandidateTransferResult result;
  result.effective_node_cap = effective_node_cap;
  result.lout = lout;
  result.lin = lin;
  result.arrival_in = arrival_in;
  result.arrival_out = arrival_out;
  result.slew_in = slew_in;
  result.slew_out = slew_out;
  result.sink_arrival = sink_arrival;
  result.sink_slew = sink_slew;
  result.sink_load = sink_load;
  result.sink_cap = sink_cap;
  result.sink_net_delay = sink_net_delay;
  result.sink_net_impulse = sink_net_impulse;
  return result;
}

CandidateAdjoints candidate_cuda_backward(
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
    check_int64_cuda_1d(*entry.first, entry.second);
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
    check_float_cuda_1d_like(*entry.first, entry.second, scalar_type);
  }
  check_same_cuda_device(
      lin,
      {{&net_flat_topo_sort, "net_flat_topo_sort"},
       {&net_flat_topo_sort_start, "net_flat_topo_sort_start"},
       {&pin_fa, "pin_fa"},
       {&flat_pin_to_start, "flat_pin_to_start"},
       {&flat_pin_to, "flat_pin_to"},
       {&edge_resistance, "edge_resistance"},
       {&candidate_index_by_node, "candidate_index_by_node"},
       {&candidate_bu, "candidate_bu"},
       {&buffer_input_cap, "buffer_input_cap"},
       {&buffer_delay, "buffer_delay"},
       {&buffer_output_slew, "buffer_output_slew"},
       {&sink_node_id, "sink_node_id"},
       {&sink_net_index, "sink_net_index"},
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
       {&grad_sink_net_impulse, "grad_sink_net_impulse"}});
  const c10::cuda::CUDAGuard device_guard(lin.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(lin.get_device()).stream();
  auto grad_lout = grad_lout_input.clone();
  auto grad_lin = grad_lin_input.clone();
  auto grad_arrival_in = grad_arrival_in_input.clone();
  auto grad_arrival_out = grad_arrival_out_input.clone();
  auto grad_slew_in = grad_slew_in_input.clone();
  auto grad_slew_out = grad_slew_out_input.clone();
  // Keep independent tensors; only their clearing is combined by the launcher.
  auto grad_driver_arrival = fullyWrittenCudaTensor(
      {net_flat_topo_sort_start.numel() - 1}, lin.options());
  auto grad_driver_slew = fullyWrittenCudaTensor(grad_driver_arrival.sizes(), grad_driver_arrival.options());
  auto grad_candidate_bu = fullyWrittenCudaTensor(candidate_bu.sizes(), candidate_bu.options());
  auto grad_buffer_input_cap = fullyWrittenCudaTensor(buffer_input_cap.sizes(), buffer_input_cap.options());
  auto grad_buffer_delay = fullyWrittenCudaTensor(buffer_delay.sizes(), buffer_delay.options());
  auto grad_buffer_output_slew = fullyWrittenCudaTensor(buffer_output_slew.sizes(), buffer_output_slew.options());
  const int32_t net_count = static_cast<int32_t>(net_flat_topo_sort_start.numel() - 1);
  const bool deterministic = at::globalContext().deterministicAlgorithms();
  if (deterministic) {
    seedCandidateSinkGradients(net_flat_topo_sort, net_flat_topo_sort_start, sink_node_id,
        sink_net_index, slew_out, grad_sink_arrival, grad_sink_slew, grad_sink_load,
        grad_sink_net_delay, grad_sink_net_impulse, grad_lin, grad_arrival_out, grad_slew_out);
  }
  const int32_t sink_count = deterministic ? 0 : static_cast<int32_t>(sink_node_id.numel());
  AT_DISPATCH_FLOATING_TYPES(scalar_type, "candidateNetSubgraphBackwardCuda", [&] {
    candidateNetSubgraphBackwardCudaLauncher<scalar_t>(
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
        sink_node_id.data_ptr<int64_t>(),
        sink_net_index.data_ptr<int64_t>(),
        lin.data_ptr<scalar_t>(),
        lout.data_ptr<scalar_t>(),
        slew_in.data_ptr<scalar_t>(),
        slew_out.data_ptr<scalar_t>(),
        grad_sink_arrival.data_ptr<scalar_t>(),
        grad_sink_slew.data_ptr<scalar_t>(),
        grad_sink_load.data_ptr<scalar_t>(),
        grad_sink_net_delay.data_ptr<scalar_t>(),
        grad_sink_net_impulse.data_ptr<scalar_t>(),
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
        net_count,
        static_cast<int32_t>(candidate_bu.numel()),
        sink_count,
        stream);
  });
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
}
