#include "rc_timing.hh"
#include "rc_timing_cuda.h"

#include <ecc_placeopt/tensor_identity.h>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace {

constexpr int32_t kSmallNetThreshold = 64;
constexpr size_t kMaxPlanCacheEntries = 32;

struct RcCudaPlan {
  int device_index = -1;
  bool uses_parent = false;
  ecc_placeopt::TensorIdentity topo_id;
  ecc_placeopt::TensorIdentity topo_start_id;
  ecc_placeopt::TensorIdentity struct_id;
  ecc_placeopt::TensorIdentity pin_to_id;
  int32_t num_nodes = 0;
  int32_t num_small_nets = 0;
  at::Tensor small_nets_dev;       // int32 [num_small_nets]
  at::Tensor large_level_nodes_dev; // int32 [num_large_nodes]
  at::Tensor large_parent_dev;     // int32 [num_nodes] (valid when !uses_parent && !large_level_offsets.empty())
  std::vector<int32_t> large_level_offsets; // size max_depth + 2 when large nets exist
};

RcCudaPlan build_rc_cuda_plan(
    const at::Tensor& topo_tensor,
    const at::Tensor& topo_start_tensor,
    const at::Tensor& struct_tensor,
    const at::Tensor& pin_to_tensor,
    int32_t num_nodes,
    bool uses_parent) {
  RcCudaPlan plan;
  plan.device_index = topo_tensor.device().index();
  plan.uses_parent = uses_parent;
  plan.topo_id = ecc_placeopt::TensorIdentity::capture(topo_tensor);
  plan.topo_start_id = ecc_placeopt::TensorIdentity::capture(topo_start_tensor);
  plan.struct_id = ecc_placeopt::TensorIdentity::capture(struct_tensor);
  if (!uses_parent) {
    plan.pin_to_id = ecc_placeopt::TensorIdentity::capture(pin_to_tensor);
  }
  plan.num_nodes = num_nodes;

  const auto dev = topo_tensor.device();
  const auto int_opts = topo_tensor.options().dtype(at::kInt);

  auto topo_cpu = topo_tensor.detach().cpu().to(at::kInt).contiguous();
  auto topo_start_cpu = topo_start_tensor.detach().cpu().to(at::kInt).contiguous();
  const int32_t topo_len = static_cast<int32_t>(topo_cpu.numel());
  const int32_t num_nets =
      topo_start_cpu.numel() > 0 ? static_cast<int32_t>(topo_start_cpu.numel() - 1) : 0;

  const int32_t* topo_ptr = topo_cpu.data_ptr<int32_t>();
  const int32_t* start_ptr = topo_start_cpu.data_ptr<int32_t>();

  std::vector<int32_t> small_nets;
  std::vector<int32_t> large_nets;
  small_nets.reserve(num_nets);
  for (int32_t net = 0; net < num_nets; ++net) {
    const int32_t s0 = start_ptr[net];
    const int32_t s1 = start_ptr[net + 1];
    TORCH_CHECK(0 <= s0 && s0 <= s1 && s1 <= topo_len, "net_flat_topo_start range out of bounds");
    const int32_t len = s1 - s0;
    if (len <= kSmallNetThreshold) {
      small_nets.push_back(net);
    } else {
      large_nets.push_back(net);
    }
  }
  plan.num_small_nets = static_cast<int32_t>(small_nets.size());
  if (!small_nets.empty()) {
    auto cpu_small = at::from_blob(
        small_nets.data(), {static_cast<int64_t>(small_nets.size())},
        at::TensorOptions().dtype(at::kInt).device(at::kCPU));
    plan.small_nets_dev = cpu_small.to(dev).contiguous();
  } else {
    plan.small_nets_dev = at::empty({0}, int_opts);
  }

  if (!large_nets.empty()) {
    auto struct_cpu = struct_tensor.detach().cpu().to(at::kInt).contiguous();
    const int32_t* struct_ptr = struct_cpu.data_ptr<int32_t>();
    at::Tensor pin_to_cpu;
    const int32_t* pin_to_ptr = nullptr;
    if (!uses_parent) {
      pin_to_cpu = pin_to_tensor.detach().cpu().to(at::kInt).contiguous();
      pin_to_ptr = pin_to_cpu.data_ptr<int32_t>();
    }

    std::vector<int32_t> derived_parent;
    const int32_t* parent_ptr = nullptr;
    if (uses_parent) {
      parent_ptr = struct_ptr;
    } else {
      derived_parent.assign(num_nodes, -1);
      parent_ptr = derived_parent.data();
    }

    const int32_t pin_to_len = uses_parent ? 0 : static_cast<int32_t>(pin_to_cpu.numel());
    std::vector<int32_t> depth(num_nodes, -1);
    std::vector<std::vector<int32_t>> buckets;
    for (int32_t net : large_nets) {
      const int32_t s0 = start_ptr[net];
      const int32_t s1 = start_ptr[net + 1];
      for (int32_t i = s0; i < s1; ++i) {
        const int32_t u = topo_ptr[i];
        if (u < 0 || u >= num_nodes) continue;
        if (!uses_parent) {
          const int32_t e0 = std::max<int32_t>(0, struct_ptr[u]);
          const int32_t e1 = std::min<int32_t>(pin_to_len, struct_ptr[u + 1]);
          for (int32_t e = e0; e < e1; ++e) {
            const int32_t v = pin_to_ptr[e];
            if (v >= 0 && v < num_nodes) {
              derived_parent[v] = u;
            }
          }
        }
        const int32_t p = parent_ptr[u];
        const int32_t d = (p >= 0 && p < num_nodes && depth[p] >= 0) ? (depth[p] + 1) : 0;
        depth[u] = d;
        if (static_cast<size_t>(d) >= buckets.size()) {
          buckets.resize(static_cast<size_t>(d) + 1);
        }
        buckets[d].push_back(u);
      }
    }

    if (!buckets.empty()) {
      plan.large_level_offsets.resize(buckets.size() + 1, 0);
      int32_t total_large_nodes = 0;
      for (size_t d = 0; d < buckets.size(); ++d) {
        total_large_nodes += static_cast<int32_t>(buckets[d].size());
        plan.large_level_offsets[d + 1] = total_large_nodes;
      }
      std::vector<int32_t> flat_nodes;
      flat_nodes.reserve(total_large_nodes);
      for (const auto& bucket : buckets) {
        flat_nodes.insert(flat_nodes.end(), bucket.begin(), bucket.end());
      }
      auto cpu_nodes = at::from_blob(
          flat_nodes.data(), {static_cast<int64_t>(flat_nodes.size())},
          at::TensorOptions().dtype(at::kInt).device(at::kCPU));
      plan.large_level_nodes_dev = cpu_nodes.to(dev).contiguous();
      if (!uses_parent) {
        auto cpu_parent = at::from_blob(
            derived_parent.data(), {static_cast<int64_t>(derived_parent.size())},
            at::TensorOptions().dtype(at::kInt).device(at::kCPU));
        plan.large_parent_dev = cpu_parent.to(dev).contiguous();
      }
    }
  }
  return plan;
}

std::shared_ptr<const RcCudaPlan> get_rc_cuda_plan(
    const at::Tensor& topo_tensor,
    const at::Tensor& topo_start_tensor,
    const at::Tensor& struct_tensor,
    const at::Tensor& pin_to_tensor,
    int32_t num_nodes,
    bool uses_parent) {
  static std::mutex cache_mutex;
  static std::vector<std::shared_ptr<const RcCudaPlan>> cache;

  const int device_index = topo_tensor.device().index();
  const auto topo_id = ecc_placeopt::TensorIdentity::capture(topo_tensor);
  const auto topo_start_id = ecc_placeopt::TensorIdentity::capture(topo_start_tensor);
  const auto struct_id = ecc_placeopt::TensorIdentity::capture(struct_tensor);
  const auto pin_to_id = uses_parent ? ecc_placeopt::TensorIdentity{} : ecc_placeopt::TensorIdentity::capture(pin_to_tensor);

  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    for (auto it = cache.begin(); it != cache.end(); ++it) {
      const auto& entry = *it;
      if (entry->device_index == device_index && entry->uses_parent == uses_parent
          && entry->num_nodes == num_nodes && entry->topo_id == topo_id
          && entry->topo_start_id == topo_start_id && entry->struct_id == struct_id
          && (uses_parent || entry->pin_to_id == pin_to_id)) {
        auto hit = entry;
        if (it + 1 != cache.end()) {
          cache.erase(it);
          cache.push_back(hit);
        }
        return hit;
      }
    }
  }

  auto built = std::make_shared<const RcCudaPlan>(
      build_rc_cuda_plan(topo_tensor, topo_start_tensor, struct_tensor, pin_to_tensor, num_nodes, uses_parent));

  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (cache.size() >= kMaxPlanCacheEntries) {
      cache.erase(cache.begin());
    }
    cache.push_back(built);
  }
  return built;
}

void check_cuda_int32_1d(const at::Tensor& t, const at::Tensor& ref, const char* name) {
  TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == ref.device(), name, " device mismatch");
  TORCH_CHECK(t.dim() == 1 && t.is_contiguous() && t.scalar_type() == at::kInt,
              name, " must be contiguous 1-D int32 on CUDA");
}

void check_cuda_float_1d(const at::Tensor& t, const at::Tensor& ref, const char* name) {
  TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == ref.device(), name, " device mismatch");
  TORCH_CHECK(t.dim() == 1 && t.is_contiguous() && t.scalar_type() == ref.scalar_type(),
              name, " must match CUDA float/double dtype and shape");
}

template <typename scalar_t>
void run_load_forward_cuda(const RcCudaPlan& plan, int32_t num_nodes, int32_t num_edges, int32_t topo_len,
                           const int32_t* pin_start_ptr, const int32_t* pin_to_ptr,
                           const int32_t* topo_ptr, const int32_t* topo_start_ptr, scalar_t* load_ptr,
                           cudaStream_t stream) {
  rcLoadForwardSmallNetsLauncher<scalar_t>(
      plan.small_nets_dev.data_ptr<int32_t>(), plan.num_small_nets,
      pin_start_ptr, pin_to_ptr, topo_ptr, topo_start_ptr, num_nodes, num_edges, topo_len, load_ptr, stream);
  if (plan.large_level_offsets.size() >= 2) {
    const int32_t* level_nodes = plan.large_level_nodes_dev.data_ptr<int32_t>();
    const int32_t* parent_ptr = plan.large_parent_dev.data_ptr<int32_t>();
    const int max_depth = static_cast<int>(plan.large_level_offsets.size()) - 2;
    for (int d = max_depth; d >= 1; --d) {
      const int32_t start = plan.large_level_offsets[d];
      const int32_t count = plan.large_level_offsets[d + 1] - start;
      rcTreePushUpLevelLauncher<scalar_t>(level_nodes + start, count, parent_ptr, num_nodes, load_ptr, stream);
    }
  }
}

template <typename scalar_t>
void run_load_backward_cuda(const RcCudaPlan& plan, int32_t num_nodes, int32_t num_edges, int32_t topo_len,
                            const int32_t* pin_start_ptr, const int32_t* pin_to_ptr,
                            const int32_t* topo_ptr, const int32_t* topo_start_ptr, scalar_t* accum_ptr,
                            cudaStream_t stream) {
  rcLoadBackwardSmallNetsLauncher<scalar_t>(
      plan.small_nets_dev.data_ptr<int32_t>(), plan.num_small_nets,
      pin_start_ptr, pin_to_ptr, topo_ptr, topo_start_ptr, num_nodes, num_edges, topo_len, accum_ptr, stream);
  if (plan.large_level_offsets.size() >= 2) {
    const int32_t* level_nodes = plan.large_level_nodes_dev.data_ptr<int32_t>();
    const int32_t* parent_ptr = plan.large_parent_dev.data_ptr<int32_t>();
    const int max_depth = static_cast<int>(plan.large_level_offsets.size()) - 2;
    for (int d = 1; d <= max_depth; ++d) {
      const int32_t start = plan.large_level_offsets[d];
      const int32_t count = plan.large_level_offsets[d + 1] - start;
      rcTreePushDownAccumLauncher<scalar_t>(level_nodes + start, count, parent_ptr, num_nodes, accum_ptr, stream);
    }
  }
}

template <typename scalar_t>
void run_tree_affine_forward_cuda(
    const RcCudaPlan& plan, int32_t num_nodes, int32_t topo_len,
    const scalar_t* res_ptr, const scalar_t* weight_ptr,
    const int32_t* pin_fa_ptr, const int32_t* topo_ptr, const int32_t* topo_start_ptr,
    scalar_t* out_ptr, cudaStream_t stream) {
  rcTreeAffineForwardSmallNetsLauncher<scalar_t>(
      plan.small_nets_dev.data_ptr<int32_t>(), plan.num_small_nets,
      res_ptr, weight_ptr, pin_fa_ptr, topo_ptr, topo_start_ptr, num_nodes, topo_len, out_ptr, stream);
  if (plan.large_level_offsets.size() >= 2) {
    const int32_t* level_nodes = plan.large_level_nodes_dev.data_ptr<int32_t>();
    const int max_depth = static_cast<int>(plan.large_level_offsets.size()) - 2;
    for (int d = 1; d <= max_depth; ++d) {
      const int32_t start = plan.large_level_offsets[d];
      const int32_t count = plan.large_level_offsets[d + 1] - start;
      rcTreeAffineForwardLevelLauncher<scalar_t>(
          level_nodes + start, count, res_ptr, weight_ptr, pin_fa_ptr, num_nodes, out_ptr, stream);
    }
  }
}

template <typename scalar_t>
void run_tree_affine_backward_cuda(
    const RcCudaPlan& plan, int32_t num_nodes, int32_t topo_len,
    const scalar_t* res_ptr, const scalar_t* weight_ptr,
    const int32_t* pin_fa_ptr, const int32_t* topo_ptr, const int32_t* topo_start_ptr,
    scalar_t* accum_ptr, scalar_t* grad_res_ptr, scalar_t* grad_weight_ptr,
    cudaStream_t stream) {
  rcTreeAffineBackwardSmallNetsLauncher<scalar_t>(
      plan.small_nets_dev.data_ptr<int32_t>(), plan.num_small_nets,
      pin_fa_ptr, topo_ptr, topo_start_ptr, num_nodes, topo_len, accum_ptr, stream);
  if (plan.large_level_offsets.size() >= 2) {
    const int32_t* level_nodes = plan.large_level_nodes_dev.data_ptr<int32_t>();
    const int max_depth = static_cast<int>(plan.large_level_offsets.size()) - 2;
    for (int d = max_depth; d >= 1; --d) {
      const int32_t start = plan.large_level_offsets[d];
      const int32_t count = plan.large_level_offsets[d + 1] - start;
      rcTreePushUpLevelLauncher<scalar_t>(level_nodes + start, count, pin_fa_ptr, num_nodes, accum_ptr, stream);
    }
  }
  rcTreeAffineBackwardGradsLauncher<scalar_t>(
      num_nodes, accum_ptr, res_ptr, weight_ptr, pin_fa_ptr, grad_res_ptr, grad_weight_ptr, stream);
}

}  // namespace

at::Tensor load_forward_cuda(
    at::Tensor cap_tensor,
    at::Tensor pin_start_tensor,
    at::Tensor pin_to_tensor,
    at::Tensor net_flat_topo,
    at::Tensor net_flat_topo_start) {
  TORCH_CHECK(cap_tensor.defined() && cap_tensor.is_cuda() && cap_tensor.dim() == 1 && cap_tensor.is_contiguous(),
              "cap_tensor must be contiguous 1-D CUDA tensor");
  check_cuda_int32_1d(pin_start_tensor, cap_tensor, "pin_start_tensor");
  check_cuda_int32_1d(pin_to_tensor, cap_tensor, "pin_to_tensor");
  check_cuda_int32_1d(net_flat_topo, cap_tensor, "net_flat_topo");
  check_cuda_int32_1d(net_flat_topo_start, cap_tensor, "net_flat_topo_start");
  const int32_t num_nodes = static_cast<int32_t>(cap_tensor.numel());
  const int32_t num_edges = static_cast<int32_t>(pin_to_tensor.numel());
  const int32_t topo_len = static_cast<int32_t>(net_flat_topo.numel());
  TORCH_CHECK(pin_start_tensor.numel() == num_nodes + 1, "pin_start_tensor size mismatch");

  const c10::cuda::CUDAGuard guard(cap_tensor.device());
  auto plan = get_rc_cuda_plan(net_flat_topo, net_flat_topo_start, pin_start_tensor, pin_to_tensor, num_nodes, false);
  at::Tensor load_tensor = cap_tensor.clone();
  const auto stream = c10::cuda::getCurrentCUDAStream(cap_tensor.get_device()).stream();
  AT_DISPATCH_FLOATING_TYPES(load_tensor.scalar_type(), "loadForwardCuda", [&] {
    run_load_forward_cuda<scalar_t>(
        *plan, num_nodes, num_edges, topo_len,
        pin_start_tensor.data_ptr<int32_t>(), pin_to_tensor.data_ptr<int32_t>(),
        net_flat_topo.data_ptr<int32_t>(), net_flat_topo_start.data_ptr<int32_t>(),
        load_tensor.data_ptr<scalar_t>(), stream);
  });
  return load_tensor;
}

at::Tensor load_backward_cuda(
    at::Tensor grad_output,
    at::Tensor pin_start_tensor,
    at::Tensor pin_to_tensor,
    at::Tensor net_flat_topo,
    at::Tensor net_flat_topo_start) {
  TORCH_CHECK(grad_output.defined() && grad_output.is_cuda() && grad_output.dim() == 1 && grad_output.is_contiguous(),
              "grad_output must be contiguous 1-D CUDA tensor");
  check_cuda_int32_1d(pin_start_tensor, grad_output, "pin_start_tensor");
  check_cuda_int32_1d(pin_to_tensor, grad_output, "pin_to_tensor");
  check_cuda_int32_1d(net_flat_topo, grad_output, "net_flat_topo");
  check_cuda_int32_1d(net_flat_topo_start, grad_output, "net_flat_topo_start");
  const int32_t num_nodes = static_cast<int32_t>(grad_output.numel());
  const int32_t num_edges = static_cast<int32_t>(pin_to_tensor.numel());
  const int32_t topo_len = static_cast<int32_t>(net_flat_topo.numel());
  TORCH_CHECK(pin_start_tensor.numel() == num_nodes + 1, "pin_start_tensor size mismatch");

  const c10::cuda::CUDAGuard guard(grad_output.device());
  auto plan = get_rc_cuda_plan(net_flat_topo, net_flat_topo_start, pin_start_tensor, pin_to_tensor, num_nodes, false);
  at::Tensor grad_input_cap = grad_output.clone();
  const auto stream = c10::cuda::getCurrentCUDAStream(grad_output.get_device()).stream();
  AT_DISPATCH_FLOATING_TYPES(grad_input_cap.scalar_type(), "loadBackwardCuda", [&] {
    run_load_backward_cuda<scalar_t>(
        *plan, num_nodes, num_edges, topo_len,
        pin_start_tensor.data_ptr<int32_t>(), pin_to_tensor.data_ptr<int32_t>(),
        net_flat_topo.data_ptr<int32_t>(), net_flat_topo_start.data_ptr<int32_t>(),
        grad_input_cap.data_ptr<scalar_t>(), stream);
  });
  return grad_input_cap;
}

at::Tensor delay_forward_cuda(
    at::Tensor resistance_tensor,
    at::Tensor load_tensor,
    at::Tensor pin_fa_tensor,
    at::Tensor net_flat_topo,
    at::Tensor net_flat_topo_start) {
  TORCH_CHECK(load_tensor.defined() && load_tensor.is_cuda() && load_tensor.dim() == 1 && load_tensor.is_contiguous(),
              "load_tensor must be contiguous 1-D CUDA tensor");
  check_cuda_float_1d(resistance_tensor, load_tensor, "resistance_tensor");
  check_cuda_int32_1d(pin_fa_tensor, load_tensor, "pin_fa_tensor");
  check_cuda_int32_1d(net_flat_topo, load_tensor, "net_flat_topo");
  check_cuda_int32_1d(net_flat_topo_start, load_tensor, "net_flat_topo_start");
  const int32_t num_nodes = static_cast<int32_t>(load_tensor.numel());
  const int32_t topo_len = static_cast<int32_t>(net_flat_topo.numel());
  TORCH_CHECK(pin_fa_tensor.numel() == num_nodes && resistance_tensor.numel() == num_nodes,
              "delay_forward_cuda size mismatch");

  const c10::cuda::CUDAGuard guard(load_tensor.device());
  auto plan = get_rc_cuda_plan(net_flat_topo, net_flat_topo_start, pin_fa_tensor, {}, num_nodes, true);
  at::Tensor delay_tensor = at::zeros({num_nodes}, resistance_tensor.options());
  const auto stream = c10::cuda::getCurrentCUDAStream(load_tensor.get_device()).stream();
  AT_DISPATCH_FLOATING_TYPES(load_tensor.scalar_type(), "delayForwardCuda", [&] {
    run_tree_affine_forward_cuda<scalar_t>(
        *plan, num_nodes, topo_len,
        resistance_tensor.data_ptr<scalar_t>(), load_tensor.data_ptr<scalar_t>(),
        pin_fa_tensor.data_ptr<int32_t>(), net_flat_topo.data_ptr<int32_t>(),
        net_flat_topo_start.data_ptr<int32_t>(), delay_tensor.data_ptr<scalar_t>(), stream);
  });
  return delay_tensor;
}

std::vector<at::Tensor> delay_backward_cuda(
    at::Tensor grad_output_delay,
    at::Tensor resistance_tensor,
    at::Tensor load_tensor,
    at::Tensor pin_fa_tensor,
    at::Tensor net_flat_topo,
    at::Tensor net_flat_topo_start) {
  TORCH_CHECK(grad_output_delay.defined() && grad_output_delay.is_cuda()
                  && grad_output_delay.dim() == 1 && grad_output_delay.is_contiguous(),
              "grad_output_delay must be contiguous 1-D CUDA tensor");
  check_cuda_float_1d(resistance_tensor, grad_output_delay, "resistance_tensor");
  check_cuda_float_1d(load_tensor, grad_output_delay, "load_tensor");
  check_cuda_int32_1d(pin_fa_tensor, grad_output_delay, "pin_fa_tensor");
  check_cuda_int32_1d(net_flat_topo, grad_output_delay, "net_flat_topo");
  check_cuda_int32_1d(net_flat_topo_start, grad_output_delay, "net_flat_topo_start");
  const int32_t num_nodes = static_cast<int32_t>(load_tensor.numel());
  const int32_t topo_len = static_cast<int32_t>(net_flat_topo.numel());
  TORCH_CHECK(grad_output_delay.numel() == num_nodes && resistance_tensor.numel() == num_nodes
                  && pin_fa_tensor.numel() == num_nodes,
              "delay_backward_cuda size mismatch");

  const c10::cuda::CUDAGuard guard(grad_output_delay.device());
  auto plan = get_rc_cuda_plan(net_flat_topo, net_flat_topo_start, pin_fa_tensor, {}, num_nodes, true);
  at::Tensor accum_grad = grad_output_delay.clone();
  at::Tensor grad_input_res = at::empty({num_nodes}, resistance_tensor.options());
  at::Tensor grad_input_load = at::empty({num_nodes}, load_tensor.options());
  const auto stream = c10::cuda::getCurrentCUDAStream(grad_output_delay.get_device()).stream();
  AT_DISPATCH_FLOATING_TYPES(grad_output_delay.scalar_type(), "delayBackwardCuda", [&] {
    run_tree_affine_backward_cuda<scalar_t>(
        *plan, num_nodes, topo_len, resistance_tensor.data_ptr<scalar_t>(), load_tensor.data_ptr<scalar_t>(),
        pin_fa_tensor.data_ptr<int32_t>(), net_flat_topo.data_ptr<int32_t>(),
        net_flat_topo_start.data_ptr<int32_t>(), accum_grad.data_ptr<scalar_t>(),
        grad_input_res.data_ptr<scalar_t>(), grad_input_load.data_ptr<scalar_t>(), stream);
  });
  return {grad_input_res, grad_input_load};
}

at::Tensor ldelay_forward_cuda(
    at::Tensor cap_tensor,
    at::Tensor delay_tensor,
    at::Tensor pin_start_tensor,
    at::Tensor pin_to_tensor,
    at::Tensor net_flat_topo,
    at::Tensor net_flat_topo_start) {
  TORCH_CHECK(cap_tensor.defined() && cap_tensor.is_cuda() && cap_tensor.dim() == 1 && cap_tensor.is_contiguous(),
              "cap_tensor must be contiguous 1-D CUDA tensor");
  check_cuda_float_1d(delay_tensor, cap_tensor, "delay_tensor");
  check_cuda_int32_1d(pin_start_tensor, cap_tensor, "pin_start_tensor");
  check_cuda_int32_1d(pin_to_tensor, cap_tensor, "pin_to_tensor");
  check_cuda_int32_1d(net_flat_topo, cap_tensor, "net_flat_topo");
  check_cuda_int32_1d(net_flat_topo_start, cap_tensor, "net_flat_topo_start");
  const int32_t num_nodes = static_cast<int32_t>(cap_tensor.numel());
  const int32_t num_edges = static_cast<int32_t>(pin_to_tensor.numel());
  const int32_t topo_len = static_cast<int32_t>(net_flat_topo.numel());
  TORCH_CHECK(delay_tensor.numel() == num_nodes && pin_start_tensor.numel() == num_nodes + 1,
              "ldelay_forward_cuda size mismatch");

  const c10::cuda::CUDAGuard guard(cap_tensor.device());
  auto plan = get_rc_cuda_plan(net_flat_topo, net_flat_topo_start, pin_start_tensor, pin_to_tensor, num_nodes, false);
  at::Tensor ldelay_tensor = at::zeros({num_nodes}, cap_tensor.options());
  const auto stream = c10::cuda::getCurrentCUDAStream(cap_tensor.get_device()).stream();
  AT_DISPATCH_FLOATING_TYPES(cap_tensor.scalar_type(), "ldelayForwardCuda", [&] {
    rcMulVecTopoLauncher<scalar_t>(
        topo_len, net_flat_topo.data_ptr<int32_t>(), num_nodes,
        cap_tensor.data_ptr<scalar_t>(), delay_tensor.data_ptr<scalar_t>(),
        ldelay_tensor.data_ptr<scalar_t>(), stream);
    run_load_forward_cuda<scalar_t>(
        *plan, num_nodes, num_edges, topo_len,
        pin_start_tensor.data_ptr<int32_t>(), pin_to_tensor.data_ptr<int32_t>(),
        net_flat_topo.data_ptr<int32_t>(), net_flat_topo_start.data_ptr<int32_t>(),
        ldelay_tensor.data_ptr<scalar_t>(), stream);
  });
  return ldelay_tensor;
}

std::vector<at::Tensor> ldelay_backward_cuda(
    at::Tensor grad_output_ldelay,
    at::Tensor cap_tensor,
    at::Tensor delay_tensor,
    at::Tensor pin_start_tensor,
    at::Tensor pin_to_tensor,
    at::Tensor net_flat_topo,
    at::Tensor net_flat_topo_start) {
  TORCH_CHECK(grad_output_ldelay.defined() && grad_output_ldelay.is_cuda()
                  && grad_output_ldelay.dim() == 1 && grad_output_ldelay.is_contiguous(),
              "grad_output_ldelay must be contiguous 1-D CUDA tensor");
  check_cuda_float_1d(cap_tensor, grad_output_ldelay, "cap_tensor");
  check_cuda_float_1d(delay_tensor, grad_output_ldelay, "delay_tensor");
  check_cuda_int32_1d(pin_start_tensor, grad_output_ldelay, "pin_start_tensor");
  check_cuda_int32_1d(pin_to_tensor, grad_output_ldelay, "pin_to_tensor");
  check_cuda_int32_1d(net_flat_topo, grad_output_ldelay, "net_flat_topo");
  check_cuda_int32_1d(net_flat_topo_start, grad_output_ldelay, "net_flat_topo_start");
  const int32_t num_nodes = static_cast<int32_t>(cap_tensor.numel());
  const int32_t num_edges = static_cast<int32_t>(pin_to_tensor.numel());
  const int32_t topo_len = static_cast<int32_t>(net_flat_topo.numel());
  TORCH_CHECK(grad_output_ldelay.numel() == num_nodes && delay_tensor.numel() == num_nodes
                  && pin_start_tensor.numel() == num_nodes + 1,
              "ldelay_backward_cuda size mismatch");

  const c10::cuda::CUDAGuard guard(grad_output_ldelay.device());
  auto plan = get_rc_cuda_plan(net_flat_topo, net_flat_topo_start, pin_start_tensor, pin_to_tensor, num_nodes, false);
  at::Tensor accum_grad = grad_output_ldelay.clone();
  at::Tensor grad_input_cap = at::empty({num_nodes}, cap_tensor.options());
  at::Tensor grad_input_delay = at::empty({num_nodes}, delay_tensor.options());
  const auto stream = c10::cuda::getCurrentCUDAStream(grad_output_ldelay.get_device()).stream();
  AT_DISPATCH_FLOATING_TYPES(grad_output_ldelay.scalar_type(), "ldelayBackwardCuda", [&] {
    run_load_backward_cuda<scalar_t>(
        *plan, num_nodes, num_edges, topo_len,
        pin_start_tensor.data_ptr<int32_t>(), pin_to_tensor.data_ptr<int32_t>(),
        net_flat_topo.data_ptr<int32_t>(), net_flat_topo_start.data_ptr<int32_t>(),
        accum_grad.data_ptr<scalar_t>(), stream);
    rcLdelayBackwardGradsLauncher<scalar_t>(
        num_nodes, accum_grad.data_ptr<scalar_t>(), cap_tensor.data_ptr<scalar_t>(),
        delay_tensor.data_ptr<scalar_t>(), grad_input_cap.data_ptr<scalar_t>(),
        grad_input_delay.data_ptr<scalar_t>(), stream);
  });
  return {grad_input_cap, grad_input_delay};
}

at::Tensor beta_forward_cuda(
    at::Tensor resistance_tensor,
    at::Tensor ldelay_tensor,
    at::Tensor pin_fa_tensor,
    at::Tensor net_flat_topo,
    at::Tensor net_flat_topo_start) {
  return delay_forward_cuda(resistance_tensor, ldelay_tensor, pin_fa_tensor, net_flat_topo, net_flat_topo_start);
}

std::vector<at::Tensor> beta_backward_cuda(
    at::Tensor grad_output_beta,
    at::Tensor resistance_tensor,
    at::Tensor ldelay_tensor,
    at::Tensor pin_fa_tensor,
    at::Tensor net_flat_topo,
    at::Tensor net_flat_topo_start) {
  return delay_backward_cuda(grad_output_beta, resistance_tensor, ldelay_tensor, pin_fa_tensor,
                             net_flat_topo, net_flat_topo_start);
}
